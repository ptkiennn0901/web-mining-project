"""Feature analysis: families, single-feature AUC, XGBoost gain importance, family ablation (3 seeds each).
Same split/protocol as everything else (official seed-717 split, threshold on validation).
Writes results/benchmark/feature_analysis.json."""
import json, numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score
import common
import rla_models as nm

FAM = {'t': 'Review text / linguistic', 's': 'Sentiment (VADER)', 'b': 'Review behaviour (rating, time, rank)',
       'd': 'Content similarity / duplicates', 'u': 'Reviewer-level aggregates', 'p': 'Product-level aggregates',
       'e': 'TF-IDF + SVD text embedding'}
fe = np.load(common.FEATURES, allow_pickle=True)
Xo, Xn, y, names = fe['X_orig'], fe['X_new'], fe['y'], [str(n) for n in fe['names_new']]
fam = np.array([n.split('_')[0] for n in names])
_, _, tr, va, te, _ = nm.load('orig')
out = {'families': {FAM[k]: int((fam == k).sum()) for k in FAM}, 'n_new': len(names)}

auc = []
for i, n in enumerate(names):
    a = roc_auc_score(y, Xn[:, i]); auc.append((n, FAM[n.split('_')[0]], round(max(a, 1 - a), 4), '+' if a >= .5 else '-'))
out['single_auc_top'] = sorted(auc, key=lambda r: -r[2])[:15]

def fit(X, seed):
    m = xgb.XGBClassifier(n_estimators=1500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.6,
                          tree_method='hist', device=nm.DEV, eval_metric='aucpr', early_stopping_rounds=100, random_state=seed)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    return m, m.predict_proba(X)[:, 1]

def score(X, seeds=(3407, 3417, 3427)):
    r = [nm.evaluate(y, fit(X, s)[1], va, te) for s in seeds]
    return {k: round(100 * float(np.mean([d[k] for d in r])), 2) for k in ('AUC-ROC', 'AP', 'Macro-F1')}

Xall = np.hstack([Xo, Xn])
abl = [{'setting': 'Original 32 features', **score(Xo)}]
for k in FAM:
    abl.append({'setting': f'Original + {FAM[k]}', **score(np.hstack([Xo, Xn[:, fam == k]]))})
abl.append({'setting': 'Engineered features only (no original)', **score(Xn)})
for k in FAM:
    abl.append({'setting': f'All minus {FAM[k]}', **score(np.hstack([Xo, Xn[:, fam != k]]))})
abl.append({'setting': 'All 180 features', **score(Xall)})
out['ablation'] = abl
for a in abl: print(a, flush=True)

m, _ = fit(Xall, 3407)
allnames = [f'orig_f{i}' for i in range(32)] + names
g = m.get_booster().get_score(importance_type='gain')
imp = sorted(((allnames[int(k[1:])], v) for k, v in g.items()), key=lambda r: -r[1])
tot = sum(v for _, v in imp)
out['gain_top'] = [(n, round(100 * v / tot, 2)) for n, v in imp[:20]]
out['gain_share_new'] = round(100 * sum(v for n, v in imp if not n.startswith('orig_')) / tot, 1)
json.dump(out, open(common.RES / 'feature_analysis.json', 'w'), indent=1)
print(json.dumps({k: out[k] for k in ('families', 'gain_top', 'gain_share_new')}, indent=1))
