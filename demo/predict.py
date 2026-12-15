"""Score one new review: attach it to the raw-corpus graph as node N, compute its features, run the models.

The new node joins three groups: its reviewer (R-U-R), its product and month (R-T-R), its product and
star rating (R-S-R). Existing reviews keep their stored features; only training labels feed the label
features, exactly as during training.
"""
import pickle
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb

import core


class Predictor:
    def __init__(self):
        self.df = core.load_corpus()
        self.N = len(self.df)
        self.X = np.load(core.CACHE / 'X.npy')
        c = pickle.load(open(core.CACHE / 'feature_cache.pkl', 'rb'))
        c['T'] = sp.load_npz(core.CACHE / 'tfidf_T.npz').tocsr()
        self.cache = c
        self.state = pickle.load(open(core.MODELS / 'state.pkl', 'rb'))
        st = self.state
        self.Xz = ((self.X - st['mu']) / st['sd']).astype(np.float32)
        self.gids, keys = core.group_ids(self.df)
        self.key_index = [dict(zip(k.values, g)) for k, g in zip(keys, self.gids)]
        tr, _, _ = core.split(self.N)
        self.train_mask = np.zeros(self.N, bool); self.train_mask[tr] = True
        self.y = self.df['label'].values.astype(int)
        # per relation: sum of the standardized features over each group, and group sizes (for the new node's
        # 1- and 2-hop means in closed form)
        self.gsum, self.gcnt = [], []
        for g in self.gids:
            S = np.zeros((g.max() + 1, self.Xz.shape[1])); np.add.at(S, g, self.Xz)
            self.gsum.append(S); self.gcnt.append(np.bincount(g))
        self.models = {}
        if (core.MODELS / 'xgb.json').exists():
            self.models['XGBoost'] = xgb.XGBClassifier(); self.models['XGBoost'].load_model(core.MODELS / 'xgb.json')
        if (core.MODELS / 'rla_xgb.json').exists():
            self.models['RLA-XGB'] = xgb.XGBClassifier(); self.models['RLA-XGB'].load_model(core.MODELS / 'rla_xgb.json')
        if (core.MODELS / 'rla_gnn.pt').exists() and 'RLA-GNN' in st['scores']:
            import torch
            RLAGNN, self._make_groups = core.torch_modules()
            sd = torch.load(core.MODELS / 'rla_gnn.pt', map_location='cpu')
            hid = sd['inp.0.weight'].shape[0]
            self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.gnn = RLAGNN(self.X.shape[1], hid=hid, dhead=15); self.gnn.load_state_dict(sd)
            self.gnn = self.gnn.to(self.dev).eval()
            self.Xq = st['qt'].transform(self.Xz).astype(np.float32)
            self.models['RLA-GNN'] = self.gnn
        self.sorted_scores = {k: np.sort(v) for k, v in st['scores'].items()}
        self.demo_model = st['demo_model']

    # -------------------------------------------------------------- corpus lookups for the app
    def products(self):
        d = self.df
        g = d.groupby('product_id').agg(domain=('domain', 'first'), n=('rating', 'size'), avg=('rating', 'mean'))
        return g.sort_values(['domain', 'n'], ascending=[False, False])

    def user_reviews(self, reviewer_id):
        d = self.df[self.df['reviewer_id'] == reviewer_id]
        return d.assign(in_training=self.train_mask[d.index])

    def date_range(self):
        return self.df['date'].min().date(), self.df['date'].max().date()

    # -------------------------------------------------------------- prediction
    def _percentile(self, name, s):
        a = self.sorted_scores[name]
        return (np.searchsorted(a, s, 'left') + np.searchsorted(a, s, 'right')) / 2 / len(a)

    def rla_row(self, xz, gids, l):
        """RLA-XGB input of the new node. Its group has n existing members with feature sum S:
        1-hop mean S/n; each member's 1-hop mean becomes (S + x - x_j)/n, so the 2-hop mean is ((n-1)S + n x)/n^2."""
        parts = [xz]
        for g, S, cnt in zip(gids, self.gsum, self.gcnt):
            k = g[-1]; n = cnt[k] if k < len(cnt) else 0
            if n == 0:
                parts += [np.zeros_like(xz), np.zeros_like(xz)]
            else:
                parts += [S[k] / n, ((n - 1) * S[k] + n * xz) / n ** 2]
        parts.append(l)
        return np.hstack(parts).astype(np.float32)

    def predict(self, reviewer_id, product_id, rating, date, text):
        t0 = time.time()
        st = self.state
        x = core.new_review_features(self.df, self.cache, reviewer_id, product_id, rating, date, text)
        xz = ((x - st['mu']) / st['sd']).astype(np.float32)
        date = pd.Timestamp(date)
        new_keys = [str(reviewer_id), f'{product_id}|{date.year * 12 + date.month}', f'{product_id}|{rating}']
        gids = []
        for g, idx, k in zip(self.gids, self.key_index, new_keys):
            gids.append(np.r_[g, idx.get(k, g.max() + 1)])
        mask = np.r_[self.train_mask, False]
        y = np.r_[self.y, 0]
        L = ((core.label_features(gids, y, mask) - st['Lm']) / st['Ls']).astype(np.float32)
        Xz = np.vstack([self.Xz, xz])
        scores = {}
        if 'XGBoost' in self.models:
            scores['XGBoost'] = float(self.models['XGBoost'].predict_proba(xz[None])[0, 1])
        if 'RLA-XGB' in self.models:
            scores['RLA-XGB'] = float(self.models['RLA-XGB'].predict_proba(self.rla_row(xz, gids, L[-1])[None])[0, 1])
        if 'RLA-GNN' in self.models:
            import torch
            xq = np.vstack([self.Xq, st['qt'].transform(xz[None]).astype(np.float32)])
            with torch.no_grad():
                groups = [tuple(t.to(self.dev) for t in g) for g in self._make_groups(gids)]
                logit = self.gnn(torch.tensor(xq, device=self.dev), groups, torch.tensor(L, device=self.dev))[-1]
            scores['RLA-GNN'] = float(torch.sigmoid(logit))
            w = st['ens_weight']
            scores['RLA-Ens'] = w * self._percentile('RLA-GNN', scores['RLA-GNN']) + \
                (1 - w) * self._percentile('RLA-XGB', scores['RLA-XGB'])
        # neighbourhood of the new node, per relation
        context = []
        for name, g in zip(core.RELATIONS, gids):
            nb = np.flatnonzero(g[:-1] == g[-1])
            known = nb[self.train_mask[nb]]
            context.append({'relation': name, 'neighbours': len(nb), 'with a training label': len(known),
                            'of which fake': int(self.y[known].sum())})
        m = self.demo_model
        return {'model': m, 'score': scores[m], 'threshold': st['thresholds'][m], 'fake': scores[m] >= st['thresholds'][m],
                'scores': scores, 'thresholds': st['thresholds'], 'context': pd.DataFrame(context),
                'features': pd.Series(x, index=core.KEEP), 'seconds': time.time() - t0}
