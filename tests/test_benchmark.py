"""Checks for the final (benchmark-graph) pipeline: split, feature sets, node mapping, label-feature leakage,
and that the committed results cover every reported run.

    python -m pytest tests/ -q
Tests that need data/benchmark/YelpChi.mat (benchmark/download.py) or torch are skipped when they are missing.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "benchmark"))
sys.path.insert(0, str(ROOT_DIR / "src"))
import common  # noqa: E402

N = 45954
need_mat = pytest.mark.skipif(not common.MAT.exists(), reason="run benchmark/download.py first")


def test_split_sizes_and_disjoint():
    tr, va, te = common.split(N)
    assert (len(tr), len(va), len(te)) == (32167, 4595, 9192)
    assert len(set(tr) | set(va) | set(te)) == N


def test_feature_sets():
    fe = np.load(common.FEATURES, allow_pickle=True)
    assert {fs: common.feature_matrix(fs, fe).shape[1] for fs in ("orig", "fe", "sel")} == \
        {"orig": 32, "fe": 180, "sel": 93}
    assert len(common.feature_names("sel", fe)) == 93
    names = " ".join(str(n) for n in fe["names_new"]).lower()
    for leak in ("useful", "funny", "cool", "vote", "c6", "c7", "c8", "label"):
        assert leak not in names, f"feature name mentions {leak}"
    assert np.isfinite(fe["X_new"]).all()


def test_mapping_points_at_the_same_review():
    mp = pd.read_csv(common.MAPPING, keep_default_na=False)
    assert len(mp) == N and (mp.node.values == np.arange(N)).all()
    assert mp.merged_row.is_monotonic_increasing and mp.merged_row.is_unique
    parquet = ROOT_DIR / "data/processed/reviews.parquet"
    if not parquet.exists():
        pytest.skip("run src/load_data.py first")
    df = pd.read_parquet(parquet).set_index("row_id").loc[mp.merged_row]
    assert (df.review_id.values == mp.review_id.values).all()
    assert (df.star.values == mp.rating.values).all()
    assert (df.domain.values == mp.domain.values).all()


@need_mat
def test_label_features_use_training_labels_only():
    pytest.importorskip("torch")
    import rla_models as nm
    X, y, tr, va, te, adjs = nm.load("orig")
    L = nm.label_feats(adjs, y, tr)
    y2 = y.copy()
    y2[np.r_[va, te]] = 1 - y2[np.r_[va, te]]           # flip every non-training label
    assert np.allclose(L, nm.label_feats(adjs, y2, tr))
    for A in adjs:                                       # no self-loops: a node never sees its own label
        assert A.diagonal().sum() == 0


@pytest.mark.parametrize("fs", ["orig", "sel"])
def test_committed_results_are_complete(fs):
    new = pd.read_csv(common.RES / f"trials_new_{fs}.csv")
    assert new.groupby("model").size().to_dict() == {"RLA-GNN": 10, "RLA-XGB": 10, "RLA-Ens": 10, "RLA-GNN-noLabel": 5}
    for m in ("RLA-GNN", "RLA-XGB", "RLA-Ens"):
        assert len(list(common.PREDS.glob(f"{fs}_{m}_*.npy"))) == 10
    base = pd.read_csv(common.RES / f"trials_baselines_{fs}.csv", keep_default_na=False, na_values=[""])
    assert base.model.nunique() == 27          # HGT: out of GPU memory, no rows


@need_mat
def test_ensemble_scores_reproduce_from_saved_predictions():
    from scipy.io import loadmat
    from sklearn.metrics import average_precision_score as ap
    y = loadmat(common.MAT)["label"].ravel()
    tr, va, te = common.split(len(y))
    trials = pd.read_csv(common.RES / "trials_new_sel.csv")
    for seed in common.SEEDS[:3]:
        p = np.load(common.PREDS / f"sel_RLA-Ens_{seed}.npy")
        want = trials.query("model == 'RLA-Ens' and seed == @seed")["AP"].item()
        assert abs(ap(y[te], p[te]) - want) < 1e-6
