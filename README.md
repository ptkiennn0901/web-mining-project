# Detecting Fake Reviews by Combining Text, Behavior and Graph Signals

IT4868E Web Mining — capstone, **Method** project, **Group 07**.

**Task.** Review-level binary classification on YelpChi (67,395 Chicago hotel and restaurant
reviews; `label = 1` if Yelp's filter flagged the review). Each review is a node of a graph with
three relations: same reviewer (R-U-R), same product and month (R-T-R), same product and star
rating (R-S-R). The `useful`, `funny`, `cool` votes are **never** inputs: they leak the label.

## Final results

All final experiments run on the standard YelpChi benchmark graph (CARE-GNN's `YelpChi.mat`:
45,954 reviews, 14.5% fake), with GADBench's protocol: official seed-717 70/10/20 split, 10 runs
(seeds 3407, 3417, ...), model selection on validation AP, Macro-F1 at the threshold picked on
validation. Test set, %, mean ± std:

| Model | AUC-ROC (32) | AP (32) | Macro-F1 (32) | AUC-ROC (93) | AP (93) | Macro-F1 (93) |
|---|---|---|---|---|---|---|
| XGBoost | 95.24 ± 0.00 | 82.66 ± 0.00 | 85.49 ± 0.00 | 97.76 ± 0.00 | 91.63 ± 0.00 | 90.47 ± 0.00 |
| XGBGraph (best baseline) | 96.12 ± 0.14 | 86.77 ± 0.36 | 87.42 ± 0.22 | 98.37 ± 0.07 | 94.21 ± 0.28 | 92.59 ± 0.34 |
| R-GCN (best GNN baseline, 10 runs) | 87.97 ± 0.67 | 58.16 ± 1.83 | 74.24 ± 0.79 | 95.37 ± 0.31 | 82.01 ± 1.43 | 84.95 ± 0.91 |
| **RLA-GNN** (ours) | 96.92 ± 0.20 | 88.94 ± 0.63 | 88.43 ± 0.45 | 99.28 ± 0.09 | 97.51 ± 0.23 | 95.92 ± 0.28 |
| **RLA-XGB** (ours) | 98.49 ± 0.02 | 93.63 ± 0.10 | 91.48 ± 0.11 | 99.39 ± 0.01 | 97.86 ± 0.05 | 96.00 ± 0.12 |
| **RLA-Ens** (ours) | **98.54 ± 0.04** | **93.91 ± 0.24** | **91.90 ± 0.36** | **99.46 ± 0.02** | **98.18 ± 0.07** | **96.55 ± 0.13** |

(32) = the 32 original features of `YelpChi.mat`; (93) = 32 original + 61 engineered features.
All 28 baselines: [`results/benchmark/summary.md`](results/benchmark/summary.md).

- **Feature engineering** (148 candidates, 61 kept) raises the AP of 26 of the 27 baselines run on both
  feature sets; XGBGraph goes from 86.77 to 94.21.
- **RLA-GNN** keeps the three relations as separate channels, gates each relation per node, keeps
  an ego term and jumping knowledge, and feeds 15 statistics of the neighbors' **training** labels to
  the classifier head (never message-passed; self-loops removed, so no review sees its own label).
- **RLA-XGB** gives XGBoost the same relation-wise inputs: X, per-relation 1- and 2-hop means, and the
  15 label features (666 columns with the 93 features).
- **RLA-Ens** rank-averages RLA-GNN and RLA-XGB with one weight chosen on a 0.1 grid by validation AP
  (mean weight on RLA-GNN: 0.07 with the original features, 0.11 with the engineered ones).

## Repository layout

| Path | What |
|---|---|
| `benchmark/` | **Final pipeline** (every experiment of the final report) |
| `benchmark/common.py` | paths, the seed-717 split, feature sets `orig` / `fe` / `sel` |
| `benchmark/download.py` | fetches and checks `YelpChi.mat` → `data/benchmark/` |
| `benchmark/audit.py` | benchmark-graph table and data audit (votes, node mapping, hotel labels) → `results/benchmark/audit.json` |
| `benchmark/fe.py` | 148 engineered features from `reviews.parquet`, mapped to graph nodes → `data/benchmark/features_fe.npz` |
| `benchmark/prepare_graphs.py` | patches GADBench and builds its graphs for the three feature sets |
| `benchmark/run_baselines.py` | GADBench baselines, 10 runs → `results/benchmark/trials_baselines_*.csv` |
| `benchmark/rla_models.py` | RLA-GNN, RLA-GNN-noLabel, RLA-XGB, RLA-Ens → `trials_new_*.csv`, per-seed scores in `preds/` |
| `benchmark/ablate.py` | architecture ablation of RLA-GNN, relation gates → `ablation_sel.csv`, `gates_sel.json` |
| `benchmark/feature_analysis.py` | feature families, single-feature AUC, XGBoost gain, family ablation |
| `benchmark/analysis/` | tables (LaTeX + markdown), figures, subgroup / top-k / error analysis, hotel check |
| `benchmark/scripts/run_all.sh` | the whole final pipeline in order |
| `src/download.py`, `src/load_data.py` | fetch the 4 raw YelpChi files → `data/processed/reviews.parquet` (its `row_id` is what the node mapping points to) |
| `src/eda.py` | EDA of the raw corpus → `figures/eda/`, `results/eda.txt` |
| `tests/` | `test_data.py` (raw corpus, vote leak), `test_benchmark.py` (final pipeline) |
| `docs/experiments.md` | input → model → output of every experiment |
| `demo/` | interactive fake-review detector (Streamlit); see [Demo](#demo) |

`data/benchmark/features_fe.npz` (the exact features behind every result) and
`data/benchmark/yelpchi_node_to_merged_row.csv` (node → `row_id` of `reviews.parquet`) are committed;
`YelpChi.mat` (200 MB) is downloaded.

## Reproduce

**Tables, figures and analyses from the committed results** (CPU, a few minutes):

```bash
pip install -r requirements.txt
python src/download.py && python src/load_data.py && python src/eda.py
python benchmark/download.py && python benchmark/audit.py
cd benchmark/analysis && for s in tables ablation_table fig_architecture fig_importance subgroup topk_errors hotel_check; do python $s.py; done
```

**Everything, including training** (Linux, one CUDA GPU; the report's runs used 16 GB):

```bash
bash benchmark/setup_env.sh            # Python 3.11, torch 2.4 cu124, DGL 2.4, GADBench @ f9aa021, pinned versions
CUDA_VISIBLE_DEVICES=0 bash benchmark/scripts/run_all.sh
```

Single steps, e.g. the proposed models on the engineered features:

```bash
cd benchmark && python rla_models.py sel RLA-XGB RLA-GNN RLA-Ens
```

`rla_models.py` reuses saved per-seed scores in `results/benchmark/preds/`; delete them to retrain.
Everything computed from saved scores (all RLA rows, ensemble weights, error profiles) reproduces exactly.
The XGBoost reference rows of `subgroup.py`, `topk_errors.py` and `hotel_check.py` are retrained on CPU,
and their AP moves by up to about 0.6 points between machines; the committed `subgroup.csv`, `topk.csv`
and figures are the ones from the run the report was written from.
`fe.py` reproduces the committed features exactly only with scikit-learn 1.9.1 (pinned in
`requirements.txt`): other versions break ties at the TF-IDF vocabulary cut differently and
shift the similarity (`d_*`) features slightly.

```bash
python -m pytest tests/ -q
```

## Results files (`results/benchmark/`)

| File | Contents |
|---|---|
| `summary.md` | every model, both feature sets, mean ± std |
| `trials_baselines_{orig,sel,fe}.csv`, `summary_baselines_*.csv` | one row per baseline run; `fe` = the 180-feature set, 6 models |
| `trials_new_{orig,sel}.csv` | one row per run of the proposed models |
| `preds/{orig,sel}_{model}_{seed}.npy` | scores of RLA-GNN, RLA-GNN-noLabel, RLA-XGB, RLA-Ens for all 45,954 nodes |
| `ablation_sel.csv`, `gates_sel.json` | ablation (3 runs per variant) and relation gates of the full model |
| `feature_analysis.json` | feature families, single-feature AUC, gain importance, family ablation |
| `subgroup.csv`, `topk.csv` | AP by reviewer activity; precision/recall in the top-k |
| `audit.json` | graph statistics and data-audit counts |
| `tables/` | LaTeX tables generated from the CSVs |
| `logs/` | per-baseline training logs; `failures_*.json`: models that crashed (HGT: out of GPU memory) |

## Demo

`demo/` is a Streamlit app: a reviewer logs in (an existing YelpChi reviewer or a new account), picks a hotel
or restaurant, gives a star rating and writes a review; the review is added to the review graph as a new node
and the demo model predicts whether Yelp's filter would flag it. "Try an example" loads ready-made reviews
that the model labels genuine or fake. YelpChi only has anonymous ids, so reviewers and businesses get
made-up names (`demo/names.py`).

**Why it is not the benchmark model.** A new review cannot get the 32 original `YelpChi.mat` features, so the
demo rebuilds the graph from the raw corpus (all 67,395 reviews; the same three relations, each a set of
groups: reviewer, product-month, product-star) and uses only the 61 kept engineered features, computed
with the formulas of `benchmark/fe.py`. Models are trained on the raw-file labels with the report's
protocol (seed-717 70/10/20 split, validation AP for model choice, Macro-F1 threshold on validation).
Test set, %, mean ± std over 3 runs (`demo/models/results.json`):

| Model | AP | AUC-ROC | Macro-F1 | AP, reviewers with history | AP, single-review reviewers |
|---|---|---|---|---|---|
| XGBoost (features only) | 44.39 ± 0.09 | 85.16 ± 0.05 | 67.60 ± 0.10 | 43.02 ± 1.36 | 44.54 ± 0.26 |
| RLA-XGB | 57.17 ± 0.56 | 89.10 ± 0.12 | 70.57 ± 0.09 | 89.55 ± 0.65 | 38.88 ± 0.97 |
| RLA-GNN | 58.54 ± 0.60 | 89.24 ± 0.09 | 71.42 ± 0.13 | 86.36 ± 0.50 | 43.31 ± 0.59 |
| **RLA-Ens** (demo model, highest validation AP) | **60.23 ± 0.34** | **89.68 ± 0.07** | **71.65 ± 0.25** | 88.88 ± 0.42 | 44.04 ± 0.36 |

The verdict rests mostly on the reviewer's history: for reviewers with earlier reviews AP is about 89, for
new reviewers about 44, and the app says so. A new review's features are computed against the frozen corpus
(existing reviews keep theirs); RLA-XGB's inputs for the new node are exact group-sum formulas.

| File | What |
|---|---|
| `demo/app.py` | the Streamlit app |
| `demo/core.py` | corpus loading, the 61 features (whole corpus and one new review), groups, label features, RLA-GNN |
| `demo/predict.py` | attaches a new review to the graph and scores it with every model |
| `demo/build.py` | features of the corpus and names → `demo/cache/` (about 7 min, not committed) |
| `demo/train.py` | `xgb` / `gnn` / `select` stages: XGBoost, RLA-XGB, RLA-GNN, RLA-Ens → `demo/models/` |
| `demo/names.py`, `demo/make_examples.py` | made-up names; example reviews checked against the model → `demo/examples.json` |
| `demo/models/` | trained models (first seed) and `results.json` |

Run it (own environment: `demo/models/state.pkl` and the TF-IDF vocabulary depend on scikit-learn 1.6.1,
while the benchmark pins 1.9.1):

```bash
pip install -r demo/requirements.txt
python src/download.py && python src/load_data.py     # data/processed/reviews.parquet
cd demo && python build.py                             # demo/cache/
streamlit run app.py
```

To retrain: `python train.py xgb && python train.py gnn && python train.py select` (RLA-GNN takes about
4 min per run on a GPU, hours on a laptop CPU), then `python make_examples.py`.

## Data facts the design rests on

- 67,395 reviews · 8,919 filtered (13.2%) · 38,063 reviewers · 201 products (72 hotels, 129 restaurants),
  Oct 2004 – Oct 2012. 76.0% of filtered reviews come from single-review accounts.
- **Votes leak the label**: 0 of 8,919 filtered reviews have a vote, against 29,200 of 58,476 genuine ones.
  No feature uses them; `tests/` assert it.
- **Benchmark graph**: R-U-R 49,315 / R-T-R 573,616 / R-S-R 3,402,743 edges. Among a fake review's
  neighbors, 90.9% are fake on R-U-R but only 17.6% / 18.6% on R-T-R / R-S-R, so merging the relations
  dilutes the informative one.
- **Hotel labels**: all 5,316 hotel nodes of `YelpChi.mat` have label 0 (707 of them are filtered in the
  raw data). `.mat` and raw labels disagree on 1,820 nodes, all among the 1,830 nodes aligned to raw
  rows by nearest match rather than exactly. Labels always come from `YelpChi.mat`.

## Leakage safeguards

- Engineered features are unsupervised aggregates; the label and vote columns are dropped on load.
- Label-aware features use training labels only, from adjacency matrices without self-loops, and enter
  only at the classifier head. `tests/test_benchmark.py` checks that flipping every validation/test
  label leaves them unchanged.
- An earlier stacked variant (RLA-GNN-B, a GNN on top of cross-fitted XGBoost scores) was removed: its
  label features were not recomputed per fold, so a held-out review's label could reach its training
  neighbor. RLA-Ens averages the ranks of two independently trained models and has no such path.
- The setting is transductive (as in GADBench): all nodes and their features are visible during
  training; only training labels are used.
