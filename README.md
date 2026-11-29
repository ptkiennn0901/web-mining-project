# Detecting Fake Reviews by Combining Text, Behavior and Graph Signals

IT4868E Web Mining — capstone, **Method** project, **Group 07**.
Checkpoint report: [`report/Group07_ProgressReport.pdf`](report/Group07_ProgressReport.pdf).

**Task.** One review is one example. `label = 1` if Yelp's filter flagged it.
Inputs: text, reviewer ID, product ID, star, date. The `useful`, `funny`,
`cool` votes are **never** inputs — they leak the label (see below).

## Two graphs, two sets of numbers — read this first

The checkpoint report and this pipeline work on **different graphs**, and their
numbers must not be put in one table:

| | report section 3 (`results/gadbench_yelpchi.md`) | this pipeline (`results/summary.md`) |
|---|---|---|
| Graph | 45,954 reviews, 14.5% filtered — products with >800 reviews removed, per Dou et al. (2020) | all 67,395 reviews, 13.2% filtered |
| Features | 32 handcrafted, each mapped to its empirical-CDF score | 19 behavior + 11 text stats + TF-IDF |
| Split | one fixed review-level 70/10/20, 10 seeds | **user-disjoint** 60/20/20 by reviewer, 5 seeds |
| Built by | `notebooks/gadbench_yelpchi.ipynb` (GADBench, external) | `src/` + `scripts/` (this repo) |

The report's experimental table is the benchmark of 22 published models on the first
graph. The experiments in `results/summary.md` and `docs/experiments.md` are this
repo's own pipeline on the second; they are not in the checkpoint report, and the
user-disjoint comparison the report defers to the final report is what connects them.

**`src/` does not build the 45,954-review graph.** It applies no >800-review filter and
no eCDF transform; the notebook gets that graph from the GADBench authors' preprocessed
file or rebuilds it from `YelpChi.mat`. If the final report needs the two settings on
one graph, that preprocessing has to be added to `src/` first.

## Quick start

```bash
pip install -r requirements.txt
```

```bash
python src/download.py
```

```bash
python src/load_data.py && python src/splits.py
```

```bash
python src/features/behavior.py && python src/features/text.py && python src/graph/build_edges.py
```

```bash
python src/eda.py
```

```bash
python scripts/run_baselines.py --seeds 42 43 44 45 46 && python scripts/summarize.py
```

```bash
python -m pytest tests/ -q
```

A single-seed smoke run, if you just want numbers quickly:

```bash
python scripts/run_baselines.py --seeds 42 --only E2-TREE Leak-1 Leak-2
```

## What the pipeline produces

| Artifact | Built by | Contents |
|---|---|---|
| `data/processed/reviews.parquet` | `src/load_data.py` | 67,395 reviews, one row per review, `row_id` 0..67394 |
| `splits/*.json` | `src/splits.py` | `row_id` lists per split, committed; nobody re-splits in a notebook |
| `data/processed/behavior.parquet` | `src/features/behavior.py` | 19 behavior features |
| `data/processed/text_stats.parquet` | `src/features/text.py` | 11 style features |
| `data/processed/edges.npz` | `src/graph/build_edges.py` | R-U-R / R-T-R / R-S-R edge lists |
| `results/eda_report.md` + `figures/*.png` | `src/eda.py` | every EDA number in report section 2.2, three figures |
| `results/runs.csv` | `scripts/run_baselines.py` | one row per (run, seed) |
| `results/summary.md` | `scripts/summarize.py` | this pipeline's results table, mean ± std, hypothesis read-out |
| `results/gadbench_yelpchi.md` | `notebooks/gadbench_yelpchi.ipynb` | the report's Table 4 — 22 published models on the 45,954-review graph |
| `docs/experiments.md` | — | this pipeline's own experiments: input → initialisation → output |

## Verified data facts

All reproduced by `pytest` and `src/eda.py`:

- 67,395 reviews · 8,919 fake (13.2%) · 38,063 reviewers · 201 products
  (72 hotels / 5,854 reviews, 129 restaurants / 61,541 reviews) · Oct 2004 – Oct 2012.
- Every meta line has exactly 9 fields and every review file line parses; text
  and meta are aligned by line number, so blank lines are **not** dropped.
- Edge counts: R-U-R 110,112 · R-T-R 466,352 · R-S-R 8,166,840.

## The two leaks, and what we do about them

1. **Votes leak the label.** 0 of 8,919 flagged reviews carry any
   useful/funny/cool vote, against 49.9% of genuine reviews. Dropping them is
   enforced by an assert inside every feature builder, and `Leak-1` measures
   what including them would buy.
2. **Labels are nearly per-reviewer.** Only 135 of 38,063 reviewers carry both
   labels, and two reviews by the same reviewer share a label 99.7% of the
   time. A random split therefore lets reviewer features carry the label from
   train to test. The main split is **user-disjoint** (60/20/20 by reviewer);
   `Leak-2` measures the inflation a random split gives.

## Splits

| Split | Design | Sizes (train/val/test) | Used for |
|---|---|---|---|
| `user_disjoint` | 60/20/20 by **reviewer**, stratified on whether the reviewer ever wrote a fake | 40,258 / 13,667 / 13,470 | main result |
| `random` | 40/20/40 by review, as in the papers | 26,958 / 13,479 / 26,958 | H3 comparison |
| `time` | train ≤ 2010, test ≥ 2011 | 32,663 / 5,765 / 28,967 | robustness |
| `domain` | restaurants → hotels, hotel reviewers seen in training removed | 52,309 / 9,232 / 4,506 | RQ4 early check |

Seeds 42–46 of the user-disjoint split are committed as
`splits/user_disjoint_seed4*.json`.

## Metrics

AUC-ROC, average precision, macro-F1 (threshold tuned on **validation**), and
precision@top-1%. Not accuracy — predicting all-genuine already scores ~86.8%.
Every metric is also reported separately for one-review and repeat reviewers,
because 76% of fakes come from one-review accounts.

## Notes on the implementation

- Seed 42 everywhere; `--seeds` controls the repeats.
- TF-IDF, the scaler and the F1 threshold are fitted on the **train split
  only**. For the stacked run E4 the train-split text score is
  **out-of-fold** (5-fold, vectorizers refitted per fold), so the tree never
  sees a text score fitted on its own label.
- The tree model is XGBoost (3.4.1) when it is installed, otherwise
  scikit-learn's `HistGradientBoostingClassifier`. `scripts/summarize.py`
  prints which one produced the numbers, so the table never claims XGBoost
  when it did not run. The two agree closely (0.787 vs 0.784 AUC on E2).
- TF-IDF scores are cached per (split, seed) under
  `data/processed/text_cache/`, keyed to a fingerprint of the split file.
  E1a and E4 fit the identical text model and E4's out-of-fold pass is five
  more fits, so a re-run that only changes the tree takes about a minute
  instead of half an hour. Editing a split file invalidates the cache.

## The report's benchmark (section 3)

`notebooks/gadbench_yelpchi.ipynb` runs the official GADBench code (NeurIPS 2023,
commit `f9aa021`). It builds its own Python 3.11 environment with `uv` because DGL has
no 3.13 wheels, so **it needs nothing from `requirements.txt`** and nothing in `src/`
imports torch or dgl. Run it on Kaggle (GPU T4, Internet on) or Colab.

Headline, from `results/gadbench_yelpchi.md`: **XGBoost (0.811 AUC / 0.545 AP) beats
every one of the 22 models**, and no GNN comes within 0.064 AUC of it. GCN and SGC land
near chance (0.555, 0.526) while GraphSAGE and GT do not (0.731, 0.742) — the two that
collapse are the two that average a node together with its neighbors. That contrast is
the stated motivation for ego separation and per-relation weights in the proposed
method.

The notebook is committed **with its outputs cleared**. A later re-run (27 Nov)
produced different figures — GADBench's published ones rather than Table 4's — and has
not been adopted, so its stale output was removed rather than shipped next to numbers
it contradicts. Those figures are kept in the appendix of
`results/gadbench_yelpchi.md`. Reconciling the two runs is a prerequisite for the final
report.

## Next steps (report section 4)

Contextual text embeddings (DistilRoBERTa / RoBERTa) alongside TF-IDF and transfer to
the Ott corpus · the remaining signal ablations (text+graph, behavior+graph, all three)
under the user-disjoint split · the proposed relation-aware GNN with ego separation,
per-relation weights and filtered product neighbors, compared against XGBoost as well
as GHRN / BWGNN / GT · published fraud-GNN and unsupervised link-analysis methods under
**both** the random and the user-disjoint split · the six benchmark models still
unrun (PCGNN, RFGraph, XGBGraph, RGCN, HGT, CAREGNN).
