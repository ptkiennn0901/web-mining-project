"""Architecture ablation of RLA-GNN (same split/protocol as rla_models.py).
Usage: python ablate.py FEATURESET VARIANT [VARIANT ...]          (env ABL_SEEDS, default the 3 seeds 3407,3417,3427)
Variants: full, no_gate, no_ego, no_ego_jk, merged, no_jk, only_rur, only_rtr, only_rsr, hid64, hid128
The "without label-aware features" row of the ablation table is RLA-GNN-noLabel from rla_models.py.
Writes results/benchmark/ablation_{fs}.csv and, for 'full', results/benchmark/gates_{fs}.json
(mean relation gate per layer/relation/test group, taken at the epoch with the best validation AP)."""
import os, sys, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from scipy import sparse as sp
import rla_models as nm

SEEDS = [int(s) for s in os.environ.get('ABL_SEEDS', '3407,3417,3427').split(',')]
CFG = {'gate': True, 'ego': True, 'jk': True, 'n_rel': 3}
LAST, BESTG, BEST = {}, {}, [-1.0]


def fwd(self, h, As):
    parts = [self.self_lin(h) if CFG['ego'] else torch.zeros(h.shape[0], self.self_lin.out_features, device=h.device)]
    for i, (A, lin) in enumerate(zip(As, self.rel_lin)):
        m = lin(torch.sparse.mm(A, h))
        if CFG['gate']:
            g = torch.sigmoid(self.gate(torch.cat([h, m], 1)))
            if not self.training:
                LAST[(self.lid, i)] = g.detach().squeeze(-1).cpu().numpy()
            m = g * m
        parts.append(m)
    return self.drop(Fn.relu(self.bn(self.proj(torch.cat(parts, 1)))))


nm.RLALayer.forward = fwd
Base = nm.RLAGNN


class Variant(Base):
    def __init__(self, *a, **k):
        k['n_rel'] = CFG['n_rel']
        super().__init__(*a, **k)
        for i, l in enumerate(self.layers):
            l.lid = i
        if not CFG['jk']:
            hid = self.inp[0].out_features
            self.out[0] = nn.Linear(hid + self.dhead, hid)

    def forward(self, x, As, head=None):
        if CFG['jk']:
            return super().forward(x, As, head)
        h = self.inp(self.in_drop(x))
        for l in self.layers:
            h = l(h, As)
        hs = [h] + ([head] if head is not None else [])
        return self.out(torch.cat(hs, 1)).squeeze(-1)


nm.RLAGNN = Variant
_label_feats = nm.label_feats
LABEL_ADJ = [None]          # label statistics always come from self-loop-free adjacency (never the node's own label)
nm.label_feats = lambda adjs_, y, tr: _label_feats(LABEL_ADJ[0] if LABEL_ADJ[0] is not None else adjs_, y, tr)
_ap = nm.average_precision_score


def ap_track(y, p):                       # called on validation once per evaluation inside train_rlagnn
    v = _ap(y, p)
    if v > BEST[0]:
        BEST[0] = v; BESTG.clear(); BESTG.update(LAST)
    return v


if __name__ == '__main__':
    fs, variants = sys.argv[1], sys.argv[2:]
    X, y, tr, va, te, adjs = nm.load(fs)
    out_csv = os.path.join(nm.RES, f'ablation_{fs}.csv')
    rows = pd.read_csv(out_csv).to_dict('records') if os.path.isfile(out_csv) else []
    for var in variants:
        CFG.update(gate=True, ego=True, jk=True, n_rel=3)
        A_use, hid = adjs, 256; LABEL_ADJ[0] = None
        if var == 'no_gate': CFG['gate'] = False
        elif var in ('no_ego', 'no_ego_jk'):   # GCN-style: node averaged together with its neighbours, no separate self term
            CFG['ego'] = False; CFG['jk'] = var == 'no_ego'
            A_use = [(A + sp.eye(A.shape[0], format='csr')).tocsr() for A in adjs]; LABEL_ADJ[0] = adjs
        elif var == 'merged':
            U = (adjs[0] + adjs[1] + adjs[2]).tocsr(); U.data[:] = 1
            A_use = [U]; CFG['n_rel'] = 1
        elif var == 'no_jk': CFG['jk'] = False
        elif var.startswith('only_'):
            A_use = [adjs[['only_rur', 'only_rtr', 'only_rsr'].index(var)]]; CFG['n_rel'] = 1
        elif var.startswith('hid'): hid = int(var[3:])
        elif var != 'full': raise ValueError(var)
        rows = [r for r in rows if r['variant'] != var]
        gates = []
        for seed in SEEDS:
            s0 = time.time(); BEST[0] = -1.0; BESTG.clear(); LAST.clear()
            nm.average_precision_score = ap_track
            p = nm.train_rlagnn(X, y, tr, va, te, A_use, seed, hid=hid)
            nm.average_precision_score = _ap
            sc = nm.evaluate(y, p, va, te)
            sc.update(variant=var, features=fs, seed=seed, best_epoch=nm.BEST_EPOCH[0], time_s=time.time() - s0)
            rows.append(sc)
            print(f'{var} seed {seed}: AUC {sc["AUC-ROC"]:.4f} AP {sc["AP"]:.4f} F1 {sc["Macro-F1"]:.4f} ({sc["time_s"]:.0f}s)', flush=True)
            if var == 'full' and BESTG:
                g = {}
                for (lid, r), v in BESTG.items():
                    for grp, idx in (('test_fake', te[y[te] == 1]), ('test_benign', te[y[te] == 0])):
                        g[f'L{lid + 1}_{nm.RELS[r]}_{grp}'] = float(v[idx].mean())
                    deg = np.asarray(adjs[r].sum(1)).ravel()
                    g[f'L{lid + 1}_{nm.RELS[r]}_isolated'] = float(v[te[deg[te] == 0]].mean()) if (deg[te] == 0).any() else None
                    g[f'L{lid + 1}_{nm.RELS[r]}_all'] = float(v.mean())
                gates.append(g)
            pd.DataFrame(rows).to_csv(out_csv, index=False)
        if gates:
            json.dump(gates, open(os.path.join(nm.RES, f'gates_{fs}.json'), 'w'), indent=1)
        r = pd.DataFrame([x for x in rows if x['variant'] == var])
        print(f'== {var}: AUC {100*r["AUC-ROC"].mean():.2f} AP {100*r["AP"].mean():.2f}+-{100*r["AP"].std():.2f} F1 {100*r["Macro-F1"].mean():.2f}', flush=True)
