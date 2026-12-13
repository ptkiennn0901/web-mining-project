"""Paths, split and feature sets shared by every script of the final (benchmark-graph) pipeline.

Everything in the final report runs on the CARE-GNN / DGL benchmark graph `YelpChi.mat`
(45,954 reviews, 32 SpEagle features) with the official seed-717 70/10/20 split.

Feature sets
    orig : the 32 original CARE-GNN features
    fe   : 32 original + 148 engineered candidates (180)
    sel  : 32 original + 61 selected engineered features (93) -- the "engineered" set of the report.
           Selection (on validation AP) drops the TF-IDF/SVD embedding (e_), linguistic (t_) and
           sentiment (s_) families and keeps behaviour (b_), similarity (d_), reviewer (u_), product (p_).
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "benchmark"
MAT = DATA / "YelpChi.mat"                              # benchmark graph, fetched by benchmark/download.py
FEATURES = DATA / "features_fe.npz"                     # built by benchmark/fe.py
MAPPING = DATA / "yelpchi_node_to_merged_row.csv"       # node -> row_id of data/processed/reviews.parquet (committed)
RES = ROOT / "results" / "benchmark"
PREDS = RES / "preds"
LOGS = RES / "logs"
TABLES = RES / "tables"
FIG = ROOT / "figures" / "benchmark"
GAD_DIR = ROOT / "GADBench"                             # GADBench clone (setup_env.sh), not committed

RELS = ["net_rur", "net_rtr", "net_rsr"]
SEEDS = list(range(3407, 10000, 10))                    # GADBench seed list: 3407, 3417, ...
DROP_FAMILIES = ("e", "t", "s")                         # families removed by the selection step


def split(n):
    """Official DGL FraudYelpDataset split: seed-717 permutation, 70% train / 20% test / 10% validation."""
    idx = np.random.RandomState(717).permutation(n)
    tr, va, te = idx[:int(.7 * n)], idx[n - int(.1 * n):], idx[int(.7 * n):n - int(.1 * n)]
    return tr, va, te


def families(names):
    return np.array([str(n).split("_")[0] for n in names])


def feature_matrix(fs, fe=None):
    """Raw (unscaled) node features for feature set fs in {orig, fe, sel}."""
    fe = np.load(FEATURES, allow_pickle=True) if fe is None else fe
    keep = ~np.isin(families(fe["names_new"]), DROP_FAMILIES)
    return {"orig": fe["X_orig"],
            "fe": np.hstack([fe["X_orig"], fe["X_new"]]),
            "sel": np.hstack([fe["X_orig"], fe["X_new"][:, keep]])}[fs]


def feature_names(fs, fe=None):
    fe = np.load(FEATURES, allow_pickle=True) if fe is None else fe
    names = [str(n) for n in fe["names_new"]]
    keep = ~np.isin(families(names), DROP_FAMILIES)
    orig = [f"orig_f{i}" for i in range(fe["X_orig"].shape[1])]
    return {"orig": orig, "fe": orig + names, "sel": orig + [n for n, k in zip(names, keep) if k]}[fs]
