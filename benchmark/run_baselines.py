"""GADBench baselines on the benchmark YelpChi graph, original vs engineered features.

Usage: python run_baselines.py [orig|fe|sel] MODEL [MODEL ...]      (env TRIALS, default 10)
Needs the patched GADBench clone and the graphs from prepare_graphs.py. Fully-supervised setting,
GADBench's default config (200 epochs, patience 50, lr 0.01), selection on validation AP.
Writes results/benchmark/{trials,summary}_baselines_{fs}.csv and logs/{MODEL}_{fs}.log."""
import os, sys, json, time, gc, random, contextlib, traceback, warnings
warnings.filterwarnings('ignore')
import common
RESULTS_DIR = str(common.RES); os.makedirs(os.path.join(RESULTS_DIR, 'logs'), exist_ok=True)
SUFFIX = '' if sys.argv[1] == 'orig' else '_' + sys.argv[1]
MODELS = sys.argv[2:]
TRIALS, SEMI = int(os.environ.get('TRIALS', 10)), False
GAD_DIR = str(common.GAD_DIR); os.chdir(GAD_DIR); sys.path.insert(0, GAD_DIR)
import numpy as np, pandas as pd, torch, dgl
# ---------------- models ----------------
from utils import Dataset, model_detector_dict
from models.detector import BaseGNNDetector
model_detector_dict.setdefault('ChebNet', BaseGNNDetector)   # in models/gnn.py but not registered upstream

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEVICE, torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '', flush=True)
SEED_LIST = common.SEEDS   # same as GADBench benchmark.py
SETTING = 'semi' if SEMI else 'full'
os.makedirs(os.path.join(RESULTS_DIR, 'logs'), exist_ok=True)
SUMMARY_CSV = os.path.join(RESULTS_DIR, f'summary_baselines{SUFFIX or "_orig"}.csv')
TRIALS_CSV = os.path.join(RESULTS_DIR, f'trials_baselines{SUFFIX or "_orig"}.csv')
FAIL_JSON = os.path.join(RESULTS_DIR, f'failures{SUFFIX or "_orig"}.json')
HETERO = {'RGCN','HGT','CAREGNN','H2FD'}

def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

def run_model(model):
    dataset_name = ('hetero/yelp' if model in HETERO else 'yelp') + SUFFIX
    rows, data = [], None
    for t in range(TRIALS):
        # On GPU each detector works on a CUDA copy of the graph. On CPU some detectors (BGNN, XGBGraph, RFGraph)
        # overwrite node features in place, so reload the graph every trial.
        if data is None or DEVICE == 'cpu':
            data = Dataset(dataset_name)
        data.split(SEMI, t)
        seed = SEED_LIST[t]
        set_seed(seed)
        train_config = {'device': DEVICE, 'epochs': 200, 'patience': 50, 'metric': 'AUPRC',
                        'inductive': False, 'seed': seed}
        model_config = {'model': model, 'lr': 0.01, 'drop_rate': 0}
        st = time.time()
        detector = model_detector_dict[model](train_config, model_config, data)
        score = detector.train()
        rows.append({'model': model, 'dataset': dataset_name, 'trial': t, 'seed': seed,
                     'AUC-ROC': score['AUROC'], 'AP': score['AUPRC'], 'Macro-F1': score['MacroF1'],
                     'time_s': time.time() - st})
        del detector
        gc.collect()
        if DEVICE == 'cuda':
            torch.cuda.empty_cache()
    return rows

def summarize(trials_df):
    g = trials_df.groupby(['model', 'dataset'], sort=False)
    out = g[['AUC-ROC', 'AP', 'Macro-F1']].agg(['mean', 'std']) * 100
    out.columns = [f'{m} {s}' for m, s in out.columns]
    out['time per trial (s)'] = g['time_s'].mean()
    out['trials'] = g.size()
    return out.reset_index()


read = lambda p: pd.read_csv(p, keep_default_na=False, na_values=[''])
trials_df = read(TRIALS_CSV) if os.path.isfile(TRIALS_CSV) else pd.DataFrame()
failures = {}
for model in MODELS:
    if len(trials_df) and (trials_df['model'] == model).sum() >= TRIALS:
        print(f'{model}: already done, skipping', flush=True); continue
    log_path = os.path.join(RESULTS_DIR, 'logs', f'{model}{SUFFIX or "_orig"}.log')
    print(f'[{SUFFIX or "orig"}] {model}: running {TRIALS} trial(s) ...', end=' ', flush=True)
    st = time.time()
    try:
        with open(log_path, 'w', buffering=1) as log, contextlib.redirect_stdout(log):
            rows = run_model(model)
        if len(trials_df):
            trials_df = trials_df[trials_df['model'] != model]
        trials_df = pd.concat([trials_df, pd.DataFrame(rows)], ignore_index=True)
        trials_df.to_csv(TRIALS_CSV, index=False); summarize(trials_df).to_csv(SUMMARY_CSV, index=False)
        r = pd.DataFrame(rows)
        print(f"done in {time.time() - st:.0f}s  AUC-ROC {100 * r['AUC-ROC'].mean():.2f}  AP {100 * r['AP'].mean():.2f}  Macro-F1 {100 * r['Macro-F1'].mean():.2f}", flush=True)
    except Exception as e:
        failures[model] = traceback.format_exc()
        print(f'FAILED: {type(e).__name__}: {str(e)[:200]}', flush=True)
        gc.collect(); torch.cuda.empty_cache()
json.dump(failures, open(FAIL_JSON, 'w'), indent=1)
