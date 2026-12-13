#!/usr/bin/env bash
# Full final pipeline, in order. Run from the repository root after `bash benchmark/setup_env.sh`.
# GPU: set CUDA_VISIBLE_DEVICES to the card to use (the report's runs used one 16 GB GPU).
# Every step skips work already saved: run_baselines.py skips finished models, rla_models.py reuses
# the per-seed scores in results/benchmark/preds/ (delete them to retrain).
set -e
cd "$(dirname "$0")/../.."
PY=${PY:-.venv-gpu/bin/python}
export DGLBACKEND=pytorch PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 1. raw corpus -> reviews.parquet
$PY src/download.py && $PY src/load_data.py
$PY src/eda.py                                   # figures/eda/, results/eda.txt

# 2. benchmark graph, audit, engineered features, GADBench graphs
cd benchmark
$PY download.py                                        # data/benchmark/YelpChi.mat
$PY audit.py                                           # results/benchmark/audit.json
# $PY fe.py                                            # rebuilds data/benchmark/features_fe.npz (committed;
#                                                      #   needs the pinned scikit-learn 1.9.1 to match exactly)
$PY prepare_graphs.py                                  # GADBench/datasets/{,hetero/}yelp{,_fe,_sel}

# 3. baselines: 28 GADBench models x {original 32, engineered 93} (HGT runs out of 16 GB GPU memory);
#    the 180-feature set only for the 6 models used during feature selection
M="MLP KNN SVM RF XGBoost NA RFGraph XGBGraph GCN SGC GIN GraphSAGE GAT GT PNA BGNN ChebNet GAS DCI PCGNN GATSep BernNet AMNet BWGNN GHRN RGCN HGT"
$PY run_baselines.py orig $M
$PY run_baselines.py sel  $M
TRIALS=1 $PY run_baselines.py orig CAREGNN
TRIALS=1 $PY run_baselines.py sel  CAREGNN
$PY run_baselines.py fe XGBoost RF RFGraph XGBGraph GraphSAGE BWGNN

# 4. proposed models (RLA-Ens last: it reads the RLA-GNN and RLA-XGB scores)
for fs in orig sel; do
  $PY rla_models.py $fs RLA-XGB RLA-GNN RLA-Ens
  TRIALS=5 $PY rla_models.py $fs RLA-GNN-noLabel
done

# 5. ablation (3 seeds), feature analysis
$PY ablate.py sel full no_gate no_ego no_jk merged only_rur only_rtr only_rsr hid64 hid128
$PY feature_analysis.py

# 6. tables, figures and the analyses of section 5.6
cd analysis
for s in tables ablation_table fig_architecture fig_importance subgroup topk_errors hotel_check; do $PY $s.py; done
echo ALL_DONE
