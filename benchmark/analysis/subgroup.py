"""Test AP / AUC-ROC by reviewer activity: reviews isolated in R-U-R (single-review accounts) vs the rest.
XGBoost on node features (3 seeds) and the RLA models (saved per-seed scores). -> results/benchmark/subgroup.csv"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import common
import glob, json, numpy as np, pandas as pd, xgboost as xgb
from scipy import io as sio
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
mat = sio.loadmat(common.MAT); y = mat['label'].ravel().astype(int); N = len(y)
tr, va, te = common.split(N)
A = mat['net_rur'].tocsr(); A.setdiag(0); A.eliminate_zeros(); deg = np.asarray((A > 0).sum(1)).ravel()
print('split sizes', len(tr), len(va), len(te), 'test pos', y[te].sum())
fe = np.load(common.FEATURES, allow_pickle=True)
X = {fs: common.feature_matrix(fs, fe) for fs in ('orig', 'sel')}
groups = {'isolated in R-U-R (single-review)': te[deg[te] == 0], 'has R-U-R neighbours': te[deg[te] > 0]}
for g, ix in groups.items(): print(g, len(ix), 'fake rate %.3f' % y[ix].mean())
out = []
def rec(model, fs, P):
    for g, ix in groups.items():
        out.append(dict(model=model, features=fs, group=g, n=len(ix), fake_rate=y[ix].mean(),
                        AP=100*np.mean([ap(y[ix], p[ix]) for p in P]), AUC=100*np.mean([auc(y[ix], p[ix]) for p in P])))
for fs in ('orig', 'sel'):
    P = []
    for s in (3407, 3417, 3427):
        m = xgb.XGBClassifier(n_estimators=1500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.6, tree_method='hist',
                              eval_metric='aucpr', early_stopping_rounds=100, random_state=s, n_jobs=8)
        m.fit(X[fs][tr], y[tr], eval_set=[(X[fs][va], y[va])], verbose=False); P.append(m.predict_proba(X[fs])[:, 1])
    rec('XGBoost (node features)', fs, P)
    for mdl in ('RLA-GNN', 'RLA-XGB', 'RLA-Ens'):
        fl = sorted(glob.glob(str(common.PREDS / f'{fs}_{mdl}_*.npy')))
        if fl: rec(mdl, fs, [np.load(f) for f in fl])
d = pd.DataFrame(out); print(d.round(2).to_string()); d.to_csv(common.RES / 'subgroup.csv', index=False)
