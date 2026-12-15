"""Step 1: engineered features of the whole raw corpus and made-up names -> demo/cache/ (used by train.py and app.py).

Also checks them against the report's feature file (data/benchmark/features_fe.npz of the repo) on the
45,954 reviews that are graph nodes there.
"""
import json
import pickle
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

import core
import names

t0 = time.time()
def log(*a): print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)

df = core.load_corpus()
log('corpus', df.shape)
X, c = core.corpus_features(df, log)
core.CACHE.mkdir(exist_ok=True)
np.save(core.CACHE / 'X.npy', X.values)
sp.save_npz(core.CACHE / 'tfidf_T.npz', c['T'])
pickle.dump(dict(tfidf=c['tfidf'], per_row=c['per_row'], day=c['day'], day0=c['day0'], day_max=c['day_max']),
            open(core.CACHE / 'feature_cache.pkl', 'wb'))
json.dump(names.build(df), open(core.CACHE / 'names.json', 'w', encoding='utf-8'), ensure_ascii=False)
log('saved cache')

# compare with the report's features on the benchmark nodes
repo = core.HERE.parent / 'data' / 'benchmark'
ref = np.load(repo / 'features_fe.npz', allow_pickle=True)
names = [str(n) for n in ref['names_new']]
mp = pd.read_csv(repo / 'yelpchi_node_to_merged_row.csv')
R = ref['X_new'][:, [names.index(k) for k in core.KEEP]]
M = X.values[mp['merged_row'].values]
diff = np.abs(R - M).max(0)
print('max |difference| per feature vs the report (non-zero only):')
for k, d in zip(core.KEEP, diff):
    if d > 1e-4:
        print(f'  {k:24s} {d:.4f}')
print('all other features identical')
