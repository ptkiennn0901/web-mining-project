# Benchmark baselines on the preprocessed YelpChi graph

These are the numbers in **Table 4 of `report/Group07_ProgressReport.pdf`** (section 3),
the checkpoint report's only experimental table. They come from the official GADBench
code (Tang et al., NeurIPS 2023; `squareRoot3/GADBench`, commit `f9aa021`) driven by
`notebooks/gadbench_yelpchi.ipynb`.

> ### Note on the notebook's saved output
>
> The notebook was re-run on 27 Nov, after the report was written, and that run produced
> different figures — close to GADBench's own published ones rather than to Table 4.
> That run has **not** been adopted: Table 4 is the reference for this checkpoint, so
> the notebook's stale outputs were cleared and it is committed with code only. The
> unadopted numbers are kept in the appendix at the bottom of this file so nothing is
> lost.
>
> The cause of the gap is unresolved. Both runs printed the same graph (45,954 nodes,
> 14.5% filtered) and the same split sizes (32,167 / 4,595 / 9,192), so nothing in
> either log explains it. **Re-running the notebook end to end and comparing against
> Table 4 is a prerequisite for the final report** — if the later run turns out to be
> the correct one, every absolute number in Table 4 changes, though the ordering the
> report argues from does not.

## The graph these numbers sit on

Report section 2.3. Following Liu et al. (2020) and Dou et al. (2020), products with
more than 800 reviews are removed, leaving **45,954 reviews, 14.5% filtered**. Node
features are handcrafted at review, reviewer and product level and each is mapped to
its empirical-CDF score, so all features share a $[0,1]$ scale. Relations are R-U-R,
R-T-R and R-S-R; homogeneous models use the union of the three.

**This is not the graph `src/` builds.** The pipeline in `src/` parses all 67,395
reviews and writes its own features and edge lists; it applies no >800 filter and no
eCDF transform. The benchmark graph is obtained inside the notebook, either from the
GADBench authors' preprocessed file or rebuilt from `YelpChi.mat`. Nothing in
`results/summary.md` is comparable to the table below.

## Protocol

Fully supervised, default hyperparameters, learning rate 0.01, dropout 0, up to 200
epochs with patience 50, the checkpoint selected by validation AP. Each value is the
mean of **10 runs** on one **fixed review-level split** of 32,167 / 4,595 / 9,192
(~70/10/20), so the spread across runs reflects initialisation, not the choice of
training data. Macro-F1 uses a threshold tuned on validation (GADBench reports no
macro-F1; this follows the BWGNN / GHRN protocol, so test labels never set the
threshold). Accuracy is omitted — an all-genuine classifier already reaches 85.5% on
this graph.

## Results (Table 4, best per group in bold)

### Classic models

| Metric | MLP | KNN | SVM | RF | XGBoost | NA |
|---|---|---|---|---|---|---|
| AUC-ROC | 0.734 | 0.668 | 0.715 | 0.806 | **0.811** | 0.808 |
| AP | 0.358 | 0.254 | 0.331 | 0.518 | **0.545** | 0.513 |
| Macro-F1 | 0.625 | 0.599 | 0.611 | 0.698 | **0.715** | 0.706 |

### Standard GNNs

| Metric | GCN | SGC | GIN | GraphSAGE | GAT | GT | PNA | BGNN | ChebNet |
|---|---|---|---|---|---|---|---|---|---|
| AUC-ROC | 0.555 | 0.526 | 0.707 | 0.731 | 0.726 | 0.742 | 0.656 | 0.587 | **0.743** |
| AP | 0.194 | 0.164 | 0.305 | 0.381 | 0.344 | **0.395** | 0.244 | 0.220 | 0.372 |
| Macro-F1 | 0.536 | 0.517 | 0.608 | 0.633 | 0.616 | **0.640** | 0.562 | 0.532 | 0.626 |

### Specialized fraud / anomaly GNNs

| Metric | GAS | DCI | GATSep | BernNet | AMNet | BWGNN | GHRN |
|---|---|---|---|---|---|---|---|
| AUC-ROC | 0.708 | 0.715 | 0.744 | 0.735 | 0.734 | 0.744 | **0.747** |
| AP | 0.300 | 0.325 | 0.390 | 0.366 | 0.362 | 0.394 | **0.405** |
| Macro-F1 | 0.604 | 0.612 | 0.636 | 0.627 | 0.625 | 0.642 | **0.644** |

## What the report concludes from this

1. **Tree ensembles are the strongest overall.** XGBoost (0.811 AUC / 0.545 AP) leads,
   with NA and RF close behind, while MLP, SVM and KNN sit at 0.668–0.734 on the same
   features — so the result depends on the classifier, not on the features alone.
2. **Every GNN stays at least 0.064 AUC and 0.140 AP below XGBoost.** Message passing
   over this graph does not beat a tree on the node features.
3. **GCN and SGC are near chance (0.555, 0.526), while GraphSAGE and GT are not
   (0.731, 0.742).** The two that collapse are the two that average a node together
   with its neighbors; the two that hold up keep the node's own representation
   separate. This is the direct motivation for ego separation and per-relation weights
   in the proposed method — though the experiments do not isolate the cause.
4. Specialized fraud GNNs buy very little over the best standard GNNs: GHRN's margin is
   at most 0.004 AUC / 0.010 AP, and GAS and DCI fall below them.

So the proposed relation-aware GNN has to be compared against **XGBoost** as well as
against GHRN, BWGNN and GT.

## Not yet run

Six models from the notebook's list are absent from the report's table: PCGNN,
RFGraph, XGBGraph, RGCN, HGT and CAREGNN. `XGBOD` and `H2FD` sit in the notebook's
`SKIP_MODELS` because they are the slowest; remove them from that list to include them.
The notebook writes results after each model and skips finished ones on a rerun.

The comparison the report defers to the final report is running these models under a
**user-disjoint** split instead of the fixed random one — the split this repo's own
pipeline uses, and the only way to separate reviewer leakage from the other
differences between the two settings.

---

## Appendix — the unadopted 27 Nov run

Recorded here only so it is not lost; **these are not the checkpoint's numbers.** This
run covered 9 of the 28 models before it stopped, and matched the GADBench paper almost
exactly (last column), which is what makes the disagreement with Table 4 worth
resolving.

| Model | AUC-ROC | AP | Macro-F1 | paper AUC | Table 4 AUC |
|---|---|---|---|---|---|
| XGBoost | 0.952 | 0.827 | 0.855 | 0.952 | 0.811 |
| NA | 0.940 | 0.762 | 0.839 | 0.940 | 0.808 |
| RF | 0.933 | 0.761 | 0.820 | 0.933 | 0.806 |
| MLP | 0.818 | 0.473 | 0.689 | 0.820 | 0.734 |
| SVM | 0.772 | 0.406 | 0.661 | 0.772 | 0.715 |
| GIN | 0.771 | 0.365 | 0.645 | 0.770 | 0.707 |
| KNN | 0.733 | 0.315 | 0.647 | 0.733 | 0.668 |
| GCN | 0.578 | 0.211 | 0.553 | 0.578 | 0.555 |
| SGC | 0.541 | 0.169 | 0.531 | 0.541 | 0.526 |

Same protocol as above (10 trials, fully supervised, Kaggle T4). The original notebook
with these outputs embedded is not in the repository; it was the file supplied on
27 Nov.
