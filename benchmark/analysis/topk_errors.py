"""Precision/recall among the top-k test reviews (XGBoost vs RLA-Ens), error profile of RLA-Ens at the
validation threshold, and the PR-curve figure. -> results/benchmark/topk.csv, figures/benchmark/pr_curves.png"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import common
import glob, json, numpy as np, pandas as pd, xgboost as xgb
from scipy import io as sio
from sklearn.metrics import average_precision_score as ap, precision_recall_curve, f1_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
mat = sio.loadmat(common.MAT); y = mat['label'].ravel().astype(int); N = len(y)
tr, va, te = common.split(N)
A = mat['net_rur'].tocsr(); A.setdiag(0); A.eliminate_zeros(); deg = np.asarray((A > 0).sum(1)).ravel()
mp = pd.read_csv(common.MAPPING); rating = mp['rating'].values; hotel = (mp['domain'] == 'hotel').values
fe = np.load(common.FEATURES, allow_pickle=True); names = [str(n) for n in fe['names_new']]
fam = np.array([n.split('_')[0] for n in names])
X = {fs: common.feature_matrix(fs, fe) for fs in ('orig', 'sel')}
wlen = fe['X_new'][:, names.index('t_len_words')]
rank = lambda p: pd.Series(p).rank(pct=True).values
def ens(fs, seed):
    P = [rank(np.load(common.PREDS / f'{fs}_{m}_{seed}.npy')) for m in ('RLA-GNN', 'RLA-XGB')]
    grid = [(a/10, 1-a/10) for a in range(11)]
    w = max(grid, key=lambda w: ap(y[va], sum(wi*pi for wi, pi in zip(w, P))[va])); return sum(wi*pi for wi, pi in zip(w, P)), w
seeds = [3407 + 10*i for i in range(10)]
res, curves, W = [], {}, {}
for fs in ('orig', 'sel'):
    m = xgb.XGBClassifier(n_estimators=1500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.6, tree_method='hist',
                          eval_metric='aucpr', early_stopping_rounds=100, random_state=3407, n_jobs=8)
    m.fit(X[fs][tr], y[tr], eval_set=[(X[fs][va], y[va])], verbose=False); px = m.predict_proba(X[fs])[:, 1]
    E = [ens(fs, s) for s in seeds]; W[fs] = np.mean([e[1] for e in E], 0).round(2).tolist()
    pe = E[0][0]
    for name, p in (('XGBoost', px), ('RLA-Ens', pe)):
        o = te[np.argsort(-p[te], kind='mergesort')]
        for frac in (0.01, 0.05, 0.1, 0.1414):
            k = int(round(frac*len(te))); res.append(dict(features=fs, model=name, top=f'{frac:.2%}', k=k, precision=100*y[o[:k]].mean(), recall=100*y[o[:k]].sum()/y[te].sum()))
        pr, rc, _ = precision_recall_curve(y[te], p[te]); curves[(fs, name)] = (rc, pr, ap(y[te], p[te]))
    # error analysis for RLA-Ens seed 0 at validation threshold
    from itertools import product
    s = pe; cand = np.unique(np.quantile(s[va], np.linspace(0.5, 0.99, 300)))
    thr = max(cand, key=lambda t: f1_score(y[va], s[va] >= t, average='macro'))
    pred = s >= thr; tp = te[(pred[te]) & (y[te] == 1)]; fn = te[(~pred[te]) & (y[te] == 1)]; fp = te[(pred[te]) & (y[te] == 0)]; tn = te[(~pred[te]) & (y[te] == 0)]
    def prof(ix): return dict(n=len(ix), isolated=100*(deg[ix] == 0).mean(), extreme=100*np.isin(rating[ix], [1, 5]).mean(), med_words=float(np.median(np.expm1(wlen[ix]))), hotel=100*hotel[ix].mean(), mean_rating=rating[ix].mean())
    print(fs, 'threshold', round(float(thr), 4), {k: {kk: round(vv, 1) for kk, vv in prof(v).items()} for k, v in (('TP', tp), ('FN', fn), ('FP', fp), ('TN', tn))})
print('mean ensemble weights (GNN, XGB):', W)
d = pd.DataFrame(res); print(d.round(1).to_string()); d.to_csv(common.RES / 'topk.csv', index=False)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for ax, fs, title in zip(axs, ('orig', 'sel'), ('Original features (32)', 'Engineered features (93)')):
    for name, c in (('XGBoost', '#8a8a8a'), ('RLA-Ens', '#c0392b')):
        rc, pr, a = curves[(fs, name)]; ax.plot(rc, pr, color=c, lw=1.6, label=f'{name} (AP {100*a:.1f})')
    ax.set_title(title, fontsize=9); ax.set_xlabel('Recall', fontsize=8.5); ax.grid(color='#e6e6e6', lw=0.8); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.tick_params(labelsize=7.5); ax.legend(fontsize=7.5, frameon=False, loc='lower left')
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
axs[0].set_ylabel('Precision', fontsize=8.5)
fig.tight_layout(); common.FIG.mkdir(parents=True, exist_ok=True); fig.savefig(common.FIG / 'pr_curves.png', dpi=220)
