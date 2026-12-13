"""Robustness to the hotel labeling quirk (every hotel node has label 0): 5-fold XGBoost AP on all nodes and on
restaurant nodes only, with and without the two engineered hotel flags."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import common
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
fe = np.load(common.FEATURES, allow_pickle=True)
names = np.array([str(n) for n in fe['names_new']]); fam = np.array([n.split('_')[0] for n in names])
Xo, Xn, y = fe['X_orig'], fe['X_new'], fe['y']
hot = (pd.read_csv(common.MAPPING)['domain'] == 'hotel').values
keep = ~np.isin(fam, ['e', 't', 's']); nohot = keep & ~np.isin(names, ['b_is_hotel', 'u_hotel_ratio'])
sets = {'orig32': Xo, 'sel93': np.hstack([Xo, Xn[:, keep]]), 'sel91_no_hotel_flags': np.hstack([Xo, Xn[:, nohot]]),
        'orig+hotel_flags': np.hstack([Xo, Xn[:, np.isin(names, ['b_is_hotel', 'u_hotel_ratio'])]]),
        'new61_only': Xn[:, keep]}
# domain predictability by the original features
skf = StratifiedKFold(5, shuffle=True, random_state=0)
for k, X in sets.items():
    p = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        m = xgb.XGBClassifier(n_estimators=800, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method='hist', n_jobs=8)
        m.fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
    r = ~hot
    print(f'{k:24s} AP {100*ap(y,p):.2f} AUC {100*auc(y,p):.2f} | restaurant-only AP {100*ap(y[r],p[r]):.2f} AUC {100*auc(y[r],p[r]):.2f}', flush=True)
