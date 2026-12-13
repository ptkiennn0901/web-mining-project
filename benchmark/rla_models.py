"""Proposed models: RLA-GNN (Relation-aware, Label-Augmented GNN), RLA-XGB and their rank ensemble RLA-Ens.

Protocol identical to the GADBench runs: official DGL seed-717 70/10/20 split, 10 seeds (3407, 3417, ...),
checkpoint picked by validation AP, Macro-F1 threshold picked on validation and applied unchanged to test.

  RLA-GNN          two relation-wise gated layers (R-U-R, R-T-R, R-S-R kept separate), ego term, jumping
                   knowledge; 15 label-aware features (training labels only) join at the classifier head
  RLA-GNN-noLabel  the same network without the label-aware features (ablation)
  RLA-XGB          X, per-relation 1- and 2-hop mean aggregates and the same label features -> XGBoost
  RLA-Ens          rank average w*rank(RLA-GNN) + (1-w)*rank(RLA-XGB), w on a 0.1 grid picked by validation AP
                   (needs the per-seed scores of RLA-GNN and RLA-XGB in results/benchmark/preds/)

Usage: python rla_models.py [orig|fe|sel] MODEL [MODEL ...]     (env TRIALS = number of seeds, default 10)
"""
import os, sys, time, json, random, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from scipy import io as sio, sparse as sp
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import common
warnings.filterwarnings('ignore')
RES = str(common.RES); os.makedirs(os.path.join(RES, 'preds'), exist_ok=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
SEEDS = common.SEEDS[:int(os.environ.get('TRIALS', 10))]
RELS = common.RELS
BEST_EPOCH = [0]   # epoch picked by validation AP in the last GNN run


# ------------------------------------------------------------------ data
def load(fs):
    mat = sio.loadmat(common.MAT)
    y = mat['label'].ravel().astype(int)
    X = common.feature_matrix(fs)                 # sel: drops the SVD embedding, linguistic and sentiment families
    X = ((X - X.mean(0)) / (X.std(0) + 1e-8)).astype(np.float32)
    tr, va, te = common.split(len(y))
    adjs = []
    for r in RELS:
        A = mat[r].tocsr().astype(np.float32)
        A.setdiag(0); A.eliminate_zeros(); A.data[:] = 1
        adjs.append(A)
    return X, y, tr, va, te, adjs


def row_norm(A):
    d = np.asarray(A.sum(1)).ravel(); d[d == 0] = 1
    return sp.diags(1 / d) @ A


def label_feats(adjs, y, tr):
    """GAGA-style label information from TRAINING labels only (own label never used: self-loops removed)."""
    N = len(y)
    pos = np.zeros(N, np.float32); neg = np.zeros(N, np.float32)
    pos[tr] = y[tr] == 1; neg[tr] = y[tr] == 0
    out = []
    for A in adjs:
        npos, nneg, deg = A @ pos, A @ neg, np.asarray(A.sum(1)).ravel()
        out += [np.log1p(npos), np.log1p(nneg), (npos + 0.15) / (npos + nneg + 1.0), np.log1p(deg),
                (npos > 0).astype(np.float32)]
    L = np.vstack(out).T.astype(np.float32)
    return (L - L.mean(0)) / (L.std(0) + 1e-8)


def to_torch_sparse(A):
    A = row_norm(A).tocoo()
    i = torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(i, torch.tensor(A.data, dtype=torch.float32), A.shape).coalesce().to(DEV).to_sparse_csr()   # CSR: 2.4x faster spmm


# ------------------------------------------------------------------ metrics (same as patched GADBench)
def best_macro_f1_threshold(labels, scores):
    order = np.argsort(-scores, kind='mergesort'); s, yy = scores[order], labels[order]
    P = yy.sum(); Nn = len(yy) - P
    tp = np.cumsum(yy); fp = np.arange(1, len(yy) + 1) - tp
    last = np.r_[s[1:] != s[:-1], True]; tp, fp, thr = tp[last], fp[last], s[last]
    fn = P - tp; tn = Nn - fp
    f1p = 2 * tp / np.maximum(2 * tp + fp + fn, 1); f1n = 2 * tn / np.maximum(2 * tn + fp + fn, 1)
    m = (f1p + f1n) / 2; i = int(np.argmax(m))
    return float(thr[i]), float(m[i])


def evaluate(y, p, va, te):
    thr, _ = best_macro_f1_threshold(y[va], p[va])
    return {'AUC-ROC': roc_auc_score(y[te], p[te]), 'AP': average_precision_score(y[te], p[te]),
            'Macro-F1': f1_score(y[te], (p[te] >= thr).astype(int), average='macro'),
            'val AP': average_precision_score(y[va], p[va])}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ------------------------------------------------------------------ RLA-GNN
class RLALayer(nn.Module):
    """h' = act(BN(W_0 h || W_1 mean_{R-U-R}(h) || W_2 mean_{R-T-R}(h) || W_3 mean_{R-S-R}(h)) projected),
    with a learned relation gate per node (semantic attention) on the neighbour messages."""
    def __init__(self, din, dout, n_rel, drop):
        super().__init__()
        self.self_lin = nn.Linear(din, dout)
        self.rel_lin = nn.ModuleList([nn.Linear(din, dout) for _ in range(n_rel)])
        self.gate = nn.Linear(din + dout, 1)
        self.proj = nn.Linear(dout * (n_rel + 1), dout)
        self.bn = nn.BatchNorm1d(dout); self.drop = nn.Dropout(drop)

    def forward(self, h, As):
        parts = [self.self_lin(h)]
        for A, lin in zip(As, self.rel_lin):
            m = lin(torch.sparse.mm(A, h))
            g = torch.sigmoid(self.gate(torch.cat([h, m], 1)))   # how much to trust this relation for this node
            parts.append(g * m)
        return self.drop(Fn.relu(self.bn(self.proj(torch.cat(parts, 1)))))


class RLAGNN(nn.Module):
    def __init__(self, din, hid=128, layers=2, n_rel=3, drop=0.2, dhead=0, in_drop=0.0):
        super().__init__()
        self.dhead = dhead
        self.in_drop = nn.Dropout(in_drop)
        self.inp = nn.Sequential(nn.Linear(din, hid), nn.BatchNorm1d(hid), nn.ReLU(), nn.Dropout(drop))
        self.layers = nn.ModuleList([RLALayer(hid, hid, n_rel, drop) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(hid * (layers + 1) + dhead, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, 1))

    def forward(self, x, As, head=None):
        h = self.inp(self.in_drop(x)); hs = [h]
        for l in self.layers:
            h = l(h, As); hs.append(h)
        if head is not None:            # label-aware inputs join only at the head, never message-passed:
            hs.append(head)             # a neighbour's label statistics contain the centre node's own label
        return self.out(torch.cat(hs, 1)).squeeze(-1)       # jumping knowledge over all layers


def quantile_normal(X):
    from sklearn.preprocessing import QuantileTransformer
    return QuantileTransformer(output_distribution='normal', n_quantiles=1000, random_state=0).fit_transform(X).astype(np.float32)


def train_rlagnn(X, y, tr, va, te, adjs, seed, use_labels=True, epochs=1200, patience=200, lr=0.01, hid=256,
                 drop=0.4, in_drop=0.2, wd=1e-3, eval_every=2):
    set_seed(seed)
    x = torch.tensor(quantile_normal(X), device=DEV); yt = torch.tensor(y, dtype=torch.float32, device=DEV)
    head = torch.tensor(label_feats(adjs, y, tr), device=DEV) if use_labels else None
    As = [to_torch_sparse(A) for A in adjs]
    model = RLAGNN(x.shape[1], hid=hid, dhead=0 if head is None else head.shape[1], drop=drop, in_drop=in_drop).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    pw = torch.tensor((y[tr] == 0).sum() / (y[tr] == 1).sum(), device=DEV) ** 0.5
    trt = torch.tensor(tr, device=DEV)
    best, best_p, bad = -1, None, 0
    BEST_EPOCH[0] = 0
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        logit = model(x, As, head)
        loss = Fn.binary_cross_entropy_with_logits(logit[trt], yt[trt], pos_weight=pw)
        loss.backward(); opt.step()
        if (ep + 1) % eval_every:
            continue
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(x, As, head)).cpu().numpy()
        ap = average_precision_score(y[va], p[va])
        if ap > best:
            best, best_p, bad = ap, p, 0
            BEST_EPOCH[0] = ep + 1
        else:
            bad += eval_every
            if bad >= patience:
                break
    return best_p


# ------------------------------------------------------------------ RLA-XGB: relation-aware aggregates + gradient boosting
def rla_tabular(X, y, tr, adjs):
    """Per-relation 1- and 2-hop mean aggregates of the features + label-aware features (same inputs as RLA-GNN)."""
    parts = [X]
    for A in adjs:
        An = row_norm(A)
        h1 = An @ X; parts += [h1, An @ h1]
    parts.append(label_feats(adjs, y, tr))
    return np.hstack(parts).astype(np.float32)


def train_xgb_rla(Z, y, tr, va, seed):
    import xgboost as xgb
    m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=7, subsample=0.8, colsample_bytree=0.5,
                          min_child_weight=2, tree_method='hist', device=DEV, eval_metric='aucpr',
                          early_stopping_rounds=150, random_state=seed)
    m.fit(Z[tr], y[tr], eval_set=[(Z[va], y[va])], verbose=False)
    return m.predict_proba(Z)[:, 1]


def rank01(p):
    return pd.Series(p).rank(pct=True).values


# ------------------------------------------------------------------ main
def get_pred(fs, model, seed, fn):
    """Cache each model's scores per (features, seed) so the ensemble reuses them without retraining."""
    path = os.path.join(RES, 'preds', f'{fs}_{model}_{seed}.npy'); os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.isfile(path):
        return np.load(path)
    p = fn(); np.save(path, p.astype(np.float32)); return p


if __name__ == '__main__':
    fs, models = sys.argv[1], sys.argv[2:]
    X, y, tr, va, te, adjs = load(fs)
    print(f'[{fs}] X {X.shape}, device {DEV}', flush=True)
    out_csv = os.path.join(RES, f'trials_new_{fs}.csv')
    rows = pd.read_csv(out_csv).to_dict('records') if os.path.isfile(out_csv) else []
    Z = None
    def tab():
        global Z
        if Z is None:
            Z = rla_tabular(X, y, tr, adjs)
        return Z
    for model in models:
        rows = [r for r in rows if r['model'] != model]
        st = time.time(); res = []
        for t, seed in enumerate(SEEDS):
            s0 = time.time()
            if model == 'RLA-GNN':             # end-to-end relation-aware GNN, label-aware head
                p = get_pred(fs, model, seed, lambda: train_rlagnn(X, y, tr, va, te, adjs, seed))
            elif model == 'RLA-GNN-noLabel':
                p = get_pred(fs, model, seed, lambda: train_rlagnn(X, y, tr, va, te, adjs, seed, use_labels=False))
            elif model == 'RLA-XGB':           # decoupled: parameter-free per-relation propagation + GBDT
                p = get_pred(fs, model, seed, lambda: train_xgb_rla(tab(), y, tr, va, seed))
            elif model == 'RLA-Ens':           # rank-average of RLA-GNN and RLA-XGB, weight on a 0.1 grid picked by val AP
                P = [rank01(np.load(os.path.join(RES, 'preds', f'{fs}_{m}_{seed}.npy'))) for m in ('RLA-GNN', 'RLA-XGB')]
                grid = [(a / 10, 1 - a / 10) for a in range(11)]
                w = max(grid, key=lambda w: average_precision_score(y[va], sum(wi * pi for wi, pi in zip(w, P))[va]))
                p = sum(wi * pi for wi, pi in zip(w, P))
                np.save(os.path.join(RES, 'preds', f'{fs}_RLA-Ens_{seed}.npy'), p.astype(np.float32))
                print(f'    weights (RLA-GNN, RLA-XGB) = {w}', flush=True)
            sc = evaluate(y, p, va, te)
            sc.update(model=model, features=fs, trial=t, seed=seed, time_s=time.time() - s0)
            res.append(sc)
            print(f'  {model} trial {t}: AUC {sc["AUC-ROC"]:.4f} AP {sc["AP"]:.4f} F1 {sc["Macro-F1"]:.4f}', flush=True)
        r = pd.DataFrame(res)
        print(f'[{fs}] {model}: {time.time()-st:.0f}s  AUC-ROC {100*r["AUC-ROC"].mean():.2f}+-{100*r["AUC-ROC"].std():.2f}  '
              f'AP {100*r["AP"].mean():.2f}+-{100*r["AP"].std():.2f}  Macro-F1 {100*r["Macro-F1"].mean():.2f}', flush=True)
        rows += res
        pd.DataFrame(rows).to_csv(out_csv, index=False)
