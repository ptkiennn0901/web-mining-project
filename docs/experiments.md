# Experiments of the final report — data flow from input to output

This document describes the pipeline in `benchmark/`: what goes in, how each model is set up, and what
comes out. Every number here is taken from `results/benchmark/` and matches the final report.

---

## 1. Overall flow

```
 4 raw .txt files ──► src/load_data.py ──► data/processed/reviews.parquet   (67,395 rows, row_id = file order)
                                              │
                                              ├─► src/eda.py ──► figures/eda/*.png, results/eda.txt
                                              │
 YelpChi.mat (benchmark/download.py)          │
   45,954 nodes · 32 features · 3 relations   │
   graph labels (always used)                 │
         │                                    ▼
         │      data/benchmark/yelpchi_node_to_merged_row.csv   node → row_id
         │                                    │
         │                         benchmark/fe.py  (148 features, no labels, no votes)
         │                                    ▼
         └──────────────► data/benchmark/features_fe.npz   X_orig 45,954×32 · X_new 45,954×148
                                              │
              ┌───────────────────────────────┼──────────────────────────────┐
              ▼                               ▼                              ▼
   prepare_graphs.py + run_baselines.py   rla_models.py               ablate.py, feature_analysis.py
   (28 GADBench baselines)                (RLA-GNN / XGB / Ens)        analysis/*.py
              │                               │                              │
              └──────────────► results/benchmark/*.csv, preds/*.npy, tables/, figures/benchmark/
```

**Common rules**

1. Official DGL split: seed-717 permutation, 70% train (32,167) / 20% test (9,192) / 10% validation (4,595).
2. 10 runs with seeds 3407, 3417, …; the checkpoint is chosen by **validation AP**.
3. Macro-F1: threshold optimized on validation, applied unchanged to test.
4. Metrics: AUC-ROC, AP (main metric) and Macro-F1, all on test.

## 2. Three feature sets

| Name | Columns | Content |
|---|---|---|
| `orig` | 32 | original SpEagle features of `YelpChi.mat` (eCDF values in [0,1]) |
| `fe` | 180 | 32 original + 148 candidates |
| `sel` | 93 | 32 original + 61 kept features — the report's "engineered" set |

The 148 candidates form 7 families: `b_` review behavior (rating, deviation, time rank, bursts), `d_`
content similarity (TF-IDF cosine to reviews by the same reviewer / of the same product), `u_` reviewer
aggregates, `p_` product aggregates, `t_` linguistic, `s_` VADER sentiment, `e_` 64-dimensional
TF-IDF+SVD embedding. Selection on validation AP drops `e_`, `t_`, `s_` and keeps `b_ d_ u_ p_` (61 columns).

All features are computed over all 67,395 reviews, without labels and without `useful/funny/cool`.

## 3. Baselines (GADBench @ f9aa021)

```
INPUT    homogeneous DGL graph (union of the 3 relations + self-loops) or heterogeneous (RGCN, HGT, CARE-GNN)
SETUP    GADBench defaults: 200 epochs, patience 50, lr 0.01, dropout 0
         compatibility patches: XGBoost ≥ 2 (tree_method='hist'), CPU fallback, Macro-F1 added
OUTPUT   results/benchmark/trials_baselines_{orig,sel,fe}.csv
```

28 models × 2 feature sets. HGT runs out of GPU memory (16 GB); CARE-GNN has a single run. Best:
XGBGraph, AP 86.77 → 94.21 with the engineered features; 26 of 27 baselines gain AP.

## 4. RLA-GNN

```
INPUT    X (orig or sel), z-score then QuantileTransformer → normal distribution
         3 binary adjacency matrices, self-loops removed, row-normalized  Â_r
         15 label features (TRAIN labels only), 5 per relation:
             log(1+n⁺), log(1+n⁻), (n⁺+0.15)/(n⁺+n⁻+1), log(1+deg), [n⁺>0]

ARCHITECTURE  input MLP: Linear d→256, BN, ReLU, dropout 0.4  (input dropout 0.2)
              2 RLA layers:  h' = Drop(ReLU(BN(P[W₀h ‖ g₁·W₁Â₁h ‖ g₂·W₂Â₂h ‖ g₃·W₃Â₃h])))
                             g_r = σ(w_rᵀ[h ‖ W_rÂ_rh] + b_r)   — one gate per node and relation
              jumping knowledge: [h⁰ ‖ h¹ ‖ h²] (768)  ‖ 15 label features  → 256 → ReLU → 1

TRAINING  AdamW lr 0.01, weight decay 1e-3, at most 1200 epochs, full batch
          BCE with pos_weight = sqrt(#negative / #positive) on train
          validation every 2 epochs, early stopping after 200 epochs without a validation-AP gain

OUTPUT   P(fake) for all 45,954 nodes → results/benchmark/preds/{fs}_RLA-GNN_{seed}.npy
```

The label features are **not** message-passed: a neighbor's label statistics include the label of the
center node itself, so they enter only at the head.

## 5. RLA-XGB and RLA-Ens

```
RLA-XGB  Z = [X ‖ Â_r X ‖ Â_r² X (r = 1..3) ‖ 15 label features]   (666 columns with sel)
         XGBClassifier(2000 trees, depth 7, lr 0.03, subsample 0.8, colsample 0.5,
                       min_child_weight 2, early stopping 150 on validation aucpr)

RLA-Ens  p = ω·rank(RLA-GNN) + (1−ω)·rank(RLA-XGB),  ω ∈ {0, 0.1, …, 1} chosen by validation AP per seed
         mean ω: 0.07 (orig), 0.11 (sel)
```

| | AUC-ROC | AP | Macro-F1 |
|---|---|---|---|
| RLA-Ens, orig | 98.54 ± 0.04 | 93.91 ± 0.24 | 91.90 ± 0.36 |
| RLA-Ens, sel | 99.46 ± 0.02 | 98.18 ± 0.07 | 96.55 ± 0.13 |

> **RLA-GNN-B was removed** (a GNN stacked on cross-fitted XGBoost scores). Its label features were not
> recomputed per fold, so a held-out review's label still reached its same-reviewer neighbors in train.
> Check (seed 3407): recomputing them per fold lowers the out-of-fold train AP from 96.25 to 92.31 (orig).

## 6. Ablation and analysis

| Script | What it does | Output |
|---|---|---|
| `ablate.py sel …` | removes one component at a time: gates, ego term, JK, merged relations, each relation, hidden 64/128 (3 seeds) | `ablation_sel.csv`, `gates_sel.json` |
| `feature_analysis.py` | single-feature AUC, XGBoost gain, adding/removing each family (3 seeds) | `feature_analysis.json` |
| `analysis/subgroup.py` | AP by group: reviews without R-U-R neighbors (4,415 test reviews) and with (4,777) | `subgroup.csv` |
| `analysis/topk_errors.py` | top-k precision/recall, RLA-Ens error profile, PR curves | `topk.csv`, `pr_curves.png` |
| `analysis/hotel_check.py` | AP on restaurants only, with/without the hotel flag | stdout |
| `audit.py` | graph statistics, vote leak, the 1,820 mislabeled nodes | `audit.json` |

Main findings: merging the three relations lowers AP by 6.23 points; removing the label features lowers it
by 1.16; for reviews with R-U-R neighbors, AP rises from 70.06 (XGBoost, orig) to 94.01 (RLA-XGB).

## 7. Rerun

```bash
bash benchmark/setup_env.sh                       # GPU environment, pinned versions
CUDA_VISIBLE_DEVICES=0 bash benchmark/scripts/run_all.sh
python -m pytest tests/ -q
```

To regenerate only the tables and figures from the committed results (CPU), see the README, *Reproduce*.
