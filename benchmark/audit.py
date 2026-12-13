"""Benchmark-graph statistics and data audit (report sections 3.3 and 3.4).

  * graph table: edges, mean degree and fake share among a fake review's neighbours per relation
  * vote columns: no filtered review has a useful/funny/cool vote
  * node mapping: exact vs aligned matches, and where the .mat labels disagree with the raw Y/N labels
  * hotel quirk: every hotel node has label 0; the 32 original features predict the domain almost perfectly

Writes results/benchmark/audit.json.   Usage: python audit.py
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import common

sys.path.insert(0, str(common.ROOT / "src"))
from load_data import load_processed  # noqa: E402

out = {}
m = loadmat(common.MAT)
y = m["label"].ravel().astype(int)
X = np.asarray(m["features"].todense())
out["nodes"], out["fake"] = len(y), int(y.sum())

# ---- graph table
g = {}
union = None
for r in common.RELS:
    A = m[r].tocsr().astype(bool).astype(np.float32)
    A.setdiag(0); A.eliminate_zeros()
    deg = np.asarray(A.sum(1)).ravel()
    fake_nb = A @ y
    has = (y == 1) & (deg > 0)
    g[r] = {"edges_undirected": int(A.nnz // 2), "mean_degree": round(float(deg.mean()), 1),
            "fake_share_of_fake_neighbours": round(float(fake_nb[has].sum() / deg[has].sum()), 3)}
    union = A if union is None else union + A
union.data[:] = 1
g["union_edges_undirected"] = int(union.nnz // 2)
out["graph"] = g

# ---- vote leak on the raw corpus
df = load_processed()
votes = df[["useful", "funny", "cool"]].sum(axis=1) > 0
out["votes"] = {"filtered_with_vote": int(votes[df.label == 1].sum()), "filtered": int((df.label == 1).sum()),
                "genuine_with_vote": int(votes[df.label == 0].sum()), "genuine": int((df.label == 0).sum())}

# ---- node mapping and label agreement
mp = pd.read_csv(common.MAPPING, keep_default_na=False)
assert (mp.node.values == np.arange(len(y))).all() and (mp.mat_label.values == y).all()
raw = (mp.raw_label == "Y").astype(int).values
dis = raw != y
hot = (mp.domain == "hotel").values
out["mapping"] = {
    "match_type": mp.old_match_type.value_counts().to_dict(),
    "label_disagreements": int(dis.sum()),
    "disagreements_by_match_type": mp.loc[dis, "old_match_type"].value_counts().to_dict(),
    "hotel_nodes": int(hot.sum()), "hotel_nodes_label1": int(y[hot].sum()),
    "hotel_raw_filtered": int(raw[hot].sum()),
    "restaurant_raw_Y_mat_0": int(((raw == 1) & (y == 0) & ~hot).sum()),
    "restaurant_raw_N_mat_1": int(((raw == 0) & (y == 1) & ~hot).sum()),
}

# ---- how well the 32 original features identify hotel reviews (5-fold XGBoost)
import xgboost as xgb  # noqa: E402
p = np.zeros(len(y))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, hot):
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist", n_jobs=8)
    clf.fit(X[tr], hot[tr]); p[te] = clf.predict_proba(X[te])[:, 1]
out["domain_auc_from_original_features"] = round(float(roc_auc_score(hot, p)), 4)

common.RES.mkdir(parents=True, exist_ok=True)
json.dump(out, open(common.RES / "audit.json", "w"), indent=1)
print(json.dumps(out, indent=1))
