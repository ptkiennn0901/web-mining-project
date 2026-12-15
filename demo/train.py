"""Step 2: train the candidate models on the raw-corpus graph and keep the best one for the demo.

Same protocol as the report (seed-717 70/10/20 split, model selection and Macro-F1 threshold on
validation), on all 67,395 raw reviews with the raw-file labels and the 61 kept engineered features:
    XGBoost        the 61 features only (no graph)
    RLA-XGB        61 features + per-relation 1- and 2-hop means + 15 label features
    RLA-GNN        relation-aware GNN with gated relations, label features at the head
    RLA-Ens        rank average of RLA-GNN and RLA-XGB, weight chosen on validation AP
The model with the highest mean validation AP is the demo model; its seed-3407 version is saved to models/.

    python train.py xgb   [seeds]     XGBoost and RLA-XGB (CPU, minutes)
    python train.py gnn   [seeds]     RLA-GNN (GPU if available; about 2 h per seed on a laptop CPU)
    python train.py select [seeds]    RLA-Ens from the saved scores, summary, demo model -> models/state.pkl
Seeds default to 3407,3417,3427. Scores per model and seed go to cache/preds/.
"""
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import QuantileTransformer

import core

STAGE = sys.argv[1]
SEEDS = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else '3407,3417,3427').split(',')]
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
PRED = core.CACHE / 'preds'; PRED.mkdir(parents=True, exist_ok=True); core.MODELS.mkdir(exist_ok=True)
torch.set_num_threads(10)
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)

df = core.load_corpus()
y = df['label'].values.astype(int)
N = len(y)
X = np.load(core.CACHE / 'X.npy')
mu, sd = X.mean(0), X.std(0) + 1e-8
Xz = ((X - mu) / sd).astype(np.float32)
gids, _ = core.group_ids(df)
tr, va, te = core.split(N)
train_mask = np.zeros(N, bool); train_mask[tr] = True
L = core.label_features(gids, y, train_mask)
Lm, Ls = L.mean(0), L.std(0) + 1e-8
Ln = (L - Lm) / Ls
has_hist = np.bincount(gids[0])[gids[0]] > 1          # reviewer has other reviews in the corpus
qt = QuantileTransformer(output_distribution='normal', n_quantiles=1000, random_state=0).fit(Xz)
log('data ready: nodes', N, 'fake', int(y.sum()), '| test reviews with reviewer history', int(has_hist[te].sum()))


def evaluate(p):
    thr = core.best_threshold(y[va], p[va])
    ht, nt = te[has_hist[te]], te[~has_hist[te]]
    return {'val AP': average_precision_score(y[va], p[va]), 'AUC-ROC': roc_auc_score(y[te], p[te]),
            'AP': average_precision_score(y[te], p[te]),
            'Macro-F1': f1_score(y[te], (p[te] >= thr).astype(int), average='macro'),
            'AP reviewer with history': average_precision_score(y[ht], p[ht]),
            'AP single-review reviewer': average_precision_score(y[nt], p[nt]), 'threshold': thr}


def fit_xgb(Z, seed, **kw):
    params = dict(n_estimators=1500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.6)
    params.update(kw)
    m = xgb.XGBClassifier(**params, tree_method='hist', eval_metric='aucpr', early_stopping_rounds=150,
                          random_state=seed, n_jobs=10)
    m.fit(Z[tr], y[tr], eval_set=[(Z[va], y[va])], verbose=False)
    return m, m.predict_proba(Z)[:, 1]


def fit_gnn(seed, epochs=1200, patience=200, lr=0.01, wd=1e-3, eval_every=2):
    RLAGNN, make_groups = core.torch_modules()
    torch.manual_seed(seed); np.random.seed(seed)
    xq = np.load(core.CACHE / 'Xq.npy') if (core.CACHE / 'Xq.npy').exists() else qt.transform(Xz).astype(np.float32)
    x = torch.tensor(xq, device=DEV); head = torch.tensor(Ln, device=DEV)
    yt = torch.tensor(y, dtype=torch.float32, device=DEV); trt = torch.tensor(tr, device=DEV)
    groups = [tuple(t.to(DEV) for t in g) for g in make_groups(gids)]
    model = RLAGNN(x.shape[1], dhead=head.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    pw = torch.tensor((y[tr] == 0).sum() / (y[tr] == 1).sum(), device=DEV) ** 0.5
    best, best_p, best_state, bad = -1, None, None, 0
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        loss = Fn.binary_cross_entropy_with_logits(model(x, groups, head)[trt], yt[trt], pos_weight=pw)
        loss.backward(); opt.step()
        if (ep + 1) % eval_every:
            continue
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(x, groups, head)).cpu().numpy()
        ap = average_precision_score(y[va], p[va])
        if ap > best:
            best, best_p, bad = ap, p, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += eval_every
            if bad >= patience:
                break
        if (ep + 1) % 100 == 0:
            log(f'  RLA-GNN seed {seed} epoch {ep + 1}: best val AP {best:.4f}')
    return best_state, best_p


def rank01(p):
    return pd.Series(p).rank(pct=True).values


if STAGE == 'xgb':
    Z = core.rla_tabular(Xz, gids, Ln)
    log('RLA-XGB input', Z.shape)
    for seed in SEEDS:
        for name, kw, inp in (('XGBoost', {}, Xz),
                              ('RLA-XGB', dict(n_estimators=2000, learning_rate=0.03, max_depth=7, colsample_bytree=0.5,
                                               min_child_weight=2), Z)):
            s = time.time(); m, p = fit_xgb(inp, seed, **kw)
            np.save(PRED / f'{name}_{seed}.npy', p.astype(np.float32))
            if seed == SEEDS[0]:
                m.save_model(core.MODELS / ('xgb.json' if name == 'XGBoost' else 'rla_xgb.json'))
            log(f'{name} seed {seed}: {time.time() - s:.0f}s, val AP {100 * average_precision_score(y[va], p[va]):.2f}')

elif STAGE == 'gnn':
    log('device', DEV)
    for seed in SEEDS:
        s = time.time(); st, p = fit_gnn(seed)
        np.save(PRED / f'RLA-GNN_{seed}.npy', p.astype(np.float32))
        if seed == SEEDS[0]:
            torch.save(st, core.MODELS / 'rla_gnn.pt')
        log(f'RLA-GNN seed {seed}: {time.time() - s:.0f}s, val AP {100 * average_precision_score(y[va], p[va]):.2f}')

elif STAGE == 'select':
    rows, first = [], {}
    for seed in SEEDS:
        P = {n: np.load(PRED / f'{n}_{seed}.npy') for n in ('XGBoost', 'RLA-XGB', 'RLA-GNN')
             if (PRED / f'{n}_{seed}.npy').exists()}
        if 'RLA-GNN' in P:
            R = [rank01(P['RLA-GNN']), rank01(P['RLA-XGB'])]
            w = max([a / 10 for a in range(11)],
                    key=lambda w: average_precision_score(y[va], (w * R[0] + (1 - w) * R[1])[va]))
            P['RLA-Ens'] = w * R[0] + (1 - w) * R[1]
            if seed == SEEDS[0]: first['ens_weight'] = w
            log(f'RLA-Ens seed {seed}: weight on RLA-GNN {w}')
        for name, p in P.items():
            r = evaluate(p); r.update(model=name, seed=seed); rows.append(r)
            if seed == SEEDS[0]: first[name] = (p.astype(np.float32), r['threshold'])
    res = pd.DataFrame(rows)
    metrics = ['val AP', 'AUC-ROC', 'AP', 'Macro-F1', 'AP reviewer with history', 'AP single-review reviewer']
    summary = {m: {k: f'{100 * g[k].mean():.2f} ± {100 * g[k].std(ddof=0):.2f}' for k in metrics}
               for m, g in res.groupby('model', sort=False)}
    best = max(summary, key=lambda m: res[res.model == m]['val AP'].mean())
    print(json.dumps(summary, indent=1)); print('demo model (highest validation AP):', best)
    res.to_csv(core.MODELS / 'trials.csv', index=False)
    json.dump({'seeds': SEEDS, 'summary': summary, 'demo_model': best}, open(core.MODELS / 'results.json', 'w'), indent=1)
    pickle.dump({'mu': mu, 'sd': sd, 'Lm': Lm, 'Ls': Ls, 'qt': qt, 'ens_weight': first.get('ens_weight'),
                 'demo_model': best, 'seed': SEEDS[0], 'summary': summary,
                 'scores': {k: v[0] for k, v in first.items() if k != 'ens_weight'},
                 'thresholds': {k: v[1] for k, v in first.items() if k != 'ens_weight'}},
                open(core.MODELS / 'state.pkl', 'wb'))
    np.save(core.CACHE / 'Xq.npy', qt.transform(Xz).astype(np.float32))      # GNN input, also used on a GPU server
    log('saved models/state.pkl')
