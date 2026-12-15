"""Demo core: the raw-corpus review graph, the 61 kept engineered features, and the models.

Graph. Every one of the 67,395 raw YelpChi reviews is a node. The three YelpChi relations are rebuilt
from the raw data, so a new review can be attached exactly like any other node:
    R-U-R  same reviewer
    R-T-R  same product, same month
    R-S-R  same product, same star rating
Each relation is a union of cliques (one per reviewer / product-month / product-star group), so the
row-normalized adjacency without self-loops used by RLA-GNN reduces to a leave-one-out group mean.

Features. The 61 engineered features kept by the report (families b, d, u, p), computed with the same
formulas as benchmark/fe.py. `corpus_features` does the whole corpus;
`new_review_features` does one new review against the frozen corpus (existing reviews keep their
features; the new review's groups include it).
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / "data" / "processed" / "reviews.parquet"      # built by src/load_data.py
CACHE = HERE / "cache"
MODELS = HERE / "models"

KEEP = ['b_rating', 'b_extreme', 'b_pos', 'b_neg', 'b_is_hotel', 'b_rating_dev', 'b_abs_rating_dev', 'b_rank_prod',
        'b_rank_prod_abs', 'b_days_since_prod_first', 'b_days_since_user_first', 'b_rank_user', 'b_weekday',
        'b_weekend', 'b_month', 'b_year', 'b_prod_same_day', 'b_user_same_day', 'b_prod_burst7',
        'b_prod_burst7_ratio', 'd_user_max_sim', 'd_user_mean_sim', 'd_prod_max_sim', 'd_prod_mean_sim',
        'd_prod_centroid_sim', 'u_n_reviews', 'u_single', 'u_mnr', 'u_pos_ratio', 'u_neg_ratio', 'u_extreme_ratio',
        'u_avg_rating', 'u_std_rating', 'u_rating_entropy', 'u_avg_abs_dev', 'u_span_days', 'u_avg_len',
        'u_avg_sent', 'u_avg_first_sing', 'u_avg_excl', 'u_avg_rank', 'u_n_products', 'u_first_day', 'u_max_sim',
        'u_hotel_ratio', 'p_n_reviews', 'p_single', 'p_mnr', 'p_pos_ratio', 'p_neg_ratio', 'p_extreme_ratio',
        'p_avg_rating', 'p_std_rating', 'p_rating_entropy', 'p_avg_abs_dev', 'p_span_days', 'p_avg_len',
        'p_avg_sent', 'p_avg_first_sing', 'p_avg_excl', 'p_avg_rank']
RELATIONS = ['R-U-R (same reviewer)', 'R-T-R (same product, same month)', 'R-S-R (same product, same stars)']
FIRST_SING = {'i', 'me', 'my', 'mine', 'myself', "i'm", "i've", "i'd", "i'll"}
WORD = re.compile(r"[A-Za-z']+")
_SIA = None


def load_corpus(path=CORPUS):
    """reviews.parquet without the vote columns (they leak the label)."""
    df = pd.read_parquet(path).drop(columns=['useful', 'funny', 'cool'])
    df = df.rename(columns={'user_id': 'reviewer_id', 'star': 'rating'})
    df['text'] = df['text'].fillna('').astype(str)
    df['date'] = pd.to_datetime(df['date'])
    return df.reset_index(drop=True)


# ------------------------------------------------------------------ per-review text values (no other review needed)
def sentiment(texts):
    global _SIA
    if _SIA is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _SIA = SentimentIntensityAnalyzer()
    return np.array([_SIA.polarity_scores(t[:5000])['compound'] for t in texts])


def text_values(text):
    """t_len_words, t_first_sing, t_excl exactly as fe.py computes them."""
    w = WORD.findall(text)
    nw = max(len(w), 1)
    return np.log1p(len(w)), sum(1 for x in w if x.lower() in FIRST_SING) / nw, text.count('!') / nw


# ------------------------------------------------------------------ whole corpus (port of fe.py, kept features only)
def corpus_features(df, log=print):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    N = len(df)
    day0 = df['date'].min()
    df = df.copy()
    df['day'] = (df['date'] - day0).dt.days.astype(float)
    F = pd.DataFrame(index=df.index)
    tv = np.array([text_values(t) for t in df['text']])
    F['t_len_words'], F['t_first_sing'], F['t_excl'] = tv.T
    F['s_compound'] = sentiment(df['text'])
    log('text values done')

    F['b_rating'] = df['rating']
    F['b_extreme'] = df['rating'].isin([1, 5]).astype(float)
    F['b_pos'] = (df['rating'] >= 4).astype(float)
    F['b_neg'] = (df['rating'] <= 2).astype(float)
    F['b_is_hotel'] = (df['domain'] == 'hotel').astype(float)
    g_p = df.groupby('product_id')
    p_sum, p_cnt = g_p['rating'].transform('sum'), g_p['rating'].transform('count')
    loo = (p_sum - df['rating']) / (p_cnt - 1).clip(lower=1)
    F['b_rating_dev'] = df['rating'] - loo
    F['b_abs_rating_dev'] = F['b_rating_dev'].abs()
    F['b_rank_prod'] = g_p['day'].rank(method='average', pct=True)
    F['b_rank_prod_abs'] = np.log1p(g_p['day'].rank(method='min'))
    F['b_days_since_prod_first'] = np.log1p(df['day'] - g_p['day'].transform('min'))
    g_u = df.groupby('reviewer_id')
    F['b_days_since_user_first'] = np.log1p(df['day'] - g_u['day'].transform('min'))
    F['b_rank_user'] = g_u['day'].rank(method='average', pct=True)
    F['b_weekday'] = df['date'].dt.weekday
    F['b_weekend'] = (df['date'].dt.weekday >= 5).astype(float)
    F['b_month'] = df['date'].dt.month
    F['b_year'] = df['date'].dt.year - 2004
    F['b_prod_same_day'] = np.log1p(df.groupby(['product_id', 'day'])['rating'].transform('count'))
    F['b_user_same_day'] = np.log1p(df.groupby(['reviewer_id', 'day'])['rating'].transform('count'))
    win = []
    for _, sub in g_p:
        d = np.sort(sub['day'].values)
        lo = np.searchsorted(d, sub['day'].values - 3, 'left'); hi = np.searchsorted(d, sub['day'].values + 3, 'right')
        win.append(pd.Series(hi - lo, index=sub.index))
    w = pd.concat(win).reindex(df.index)
    F['b_prod_burst7'] = np.log1p(w)
    F['b_prod_burst7_ratio'] = w / p_cnt
    log('behavioural done')

    tf = TfidfVectorizer(min_df=3, max_df=0.5, ngram_range=(1, 2), sublinear_tf=True, max_features=200000,
                         stop_words='english')
    T = normalize(tf.fit_transform(df['text'])).tocsr()

    def group_sims(groups):
        mx = np.zeros(N); mean = np.zeros(N)
        for _, idx in groups.indices.items():
            if len(idx) < 2:
                continue
            S = (T[idx] @ T[idx].T).toarray()
            np.fill_diagonal(S, 0)
            mx[idx] = S.max(1); mean[idx] = S.sum(1) / (len(idx) - 1)
        return mx, mean
    F['d_user_max_sim'], F['d_user_mean_sim'] = group_sims(g_u)
    F['d_prod_max_sim'], F['d_prod_mean_sim'] = group_sims(g_p)
    csim = np.zeros(N)
    for _, idx in g_p.indices.items():
        c = np.asarray(T[idx].mean(0)).ravel(); c = c / (np.linalg.norm(c) + 1e-12)
        csim[idx] = T[idx] @ c
    F['d_prod_centroid_sim'] = csim
    log('similarity done')

    def entity_feats(g, key, prefix):
        out = pd.DataFrame(index=df.index)
        cnt = g['rating'].transform('count')
        out[f'{prefix}_n_reviews'] = np.log1p(cnt)
        out[f'{prefix}_single'] = (cnt == 1).astype(float)
        out[f'{prefix}_mnr'] = np.log1p(df.groupby([key, 'day'])['rating'].transform('count').groupby(df[key]).transform('max'))
        out[f'{prefix}_pos_ratio'] = g['rating'].transform(lambda s: (s >= 4).mean())
        out[f'{prefix}_neg_ratio'] = g['rating'].transform(lambda s: (s <= 2).mean())
        out[f'{prefix}_extreme_ratio'] = F['b_extreme'].groupby(df[key]).transform('mean')
        out[f'{prefix}_avg_rating'] = g['rating'].transform('mean')
        out[f'{prefix}_std_rating'] = g['rating'].transform('std').fillna(0)

        def ent(s):
            p = s.value_counts(normalize=True).values; return float(-(p * np.log(p)).sum())
        out[f'{prefix}_rating_entropy'] = g['rating'].transform(ent)
        out[f'{prefix}_avg_abs_dev'] = F['b_abs_rating_dev'].groupby(df[key]).transform('mean')
        out[f'{prefix}_span_days'] = np.log1p(g['day'].transform('max') - g['day'].transform('min'))
        out[f'{prefix}_avg_len'] = F['t_len_words'].groupby(df[key]).transform('mean')
        out[f'{prefix}_avg_sent'] = F['s_compound'].groupby(df[key]).transform('mean')
        out[f'{prefix}_avg_first_sing'] = F['t_first_sing'].groupby(df[key]).transform('mean')
        out[f'{prefix}_avg_excl'] = F['t_excl'].groupby(df[key]).transform('mean')
        out[f'{prefix}_avg_rank'] = F['b_rank_prod'].groupby(df[key]).transform('mean')
        return out
    U = entity_feats(g_u, 'reviewer_id', 'u')
    U['u_n_products'] = np.log1p(g_u['product_id'].transform('nunique'))
    U['u_first_day'] = g_u['day'].transform('min') / df['day'].max()
    U['u_max_sim'] = F['d_user_max_sim'].groupby(df['reviewer_id']).transform('max')
    U['u_hotel_ratio'] = F['b_is_hotel'].groupby(df['reviewer_id']).transform('mean')
    P = entity_feats(g_p, 'product_id', 'p')
    log('entity features done')
    X = pd.concat([F, U, P], axis=1)[KEEP].astype(np.float32).fillna(0)
    per_row = F[['t_len_words', 't_first_sing', 't_excl', 's_compound', 'b_abs_rating_dev', 'b_rank_prod',
                 'd_user_max_sim']].astype(np.float64)
    return X, dict(T=T, tfidf=tf, per_row=per_row, day=df['day'].values, day0=day0, day_max=float(df['day'].max()))


# ------------------------------------------------------------------ one new review against the frozen corpus
def _entity(prefix, r, day, extreme, abs_dev, length, sent, first_sing, excl, rank):
    """fe.py's entity_feats for one group (arrays include the new review)."""
    n = len(r)
    _, per_day = np.unique(day, return_counts=True)
    p = np.unique(r, return_counts=True)[1] / n
    return {f'{prefix}_n_reviews': np.log1p(n), f'{prefix}_single': float(n == 1), f'{prefix}_mnr': np.log1p(per_day.max()),
            f'{prefix}_pos_ratio': np.mean(r >= 4), f'{prefix}_neg_ratio': np.mean(r <= 2),
            f'{prefix}_extreme_ratio': np.mean(extreme), f'{prefix}_avg_rating': np.mean(r),
            f'{prefix}_std_rating': float(np.std(r, ddof=1)) if n > 1 else 0.0,
            f'{prefix}_rating_entropy': float(-(p * np.log(p)).sum()), f'{prefix}_avg_abs_dev': np.mean(abs_dev),
            f'{prefix}_span_days': np.log1p(day.max() - day.min()), f'{prefix}_avg_len': np.mean(length),
            f'{prefix}_avg_sent': np.mean(sent), f'{prefix}_avg_first_sing': np.mean(first_sing),
            f'{prefix}_avg_excl': np.mean(excl), f'{prefix}_avg_rank': np.mean(rank)}


def _pct_rank(values, i):
    """pandas rank(method='average', pct=True) of element i."""
    v = values[i]
    return ((values < v).sum() + ((values == v).sum() + 1) / 2) / len(values)


def new_review_features(df, cache, reviewer_id, product_id, rating, date, text):
    """The 61 kept features of one new review. df/cache: the frozen corpus and corpus_features' cache."""
    from sklearn.preprocessing import normalize
    pr = cache['per_row']
    day_all = cache['day']
    date = pd.Timestamp(date)
    day = float((date - cache['day0']).days)
    ip = np.flatnonzero(df['product_id'].values == product_id)
    iu = np.flatnonzero(df['reviewer_id'].values == reviewer_id)
    domain = df['domain'].values[ip[0]]
    length, first_sing, excl = text_values(text)
    sent = float(sentiment([text])[0])
    t = normalize(cache['tfidf'].transform([text])).tocsr()
    f = {}
    # behaviour
    f['b_rating'] = rating; f['b_extreme'] = float(rating in (1, 5)); f['b_pos'] = float(rating >= 4)
    f['b_neg'] = float(rating <= 2); f['b_is_hotel'] = float(domain == 'hotel')
    pr_r = np.r_[df['rating'].values[ip], rating].astype(float)        # product group, new review last
    pr_d = np.r_[day_all[ip], day]
    n_p = len(pr_r)
    loo = (pr_r.sum() - pr_r) / max(n_p - 1, 1) if n_p > 1 else np.zeros(n_p)
    dev_p = np.abs(pr_r - loo)                                         # LOO deviation of every product review
    f['b_rating_dev'] = rating - loo[-1]; f['b_abs_rating_dev'] = dev_p[-1]
    rank_p = np.array([_pct_rank(pr_d, i) for i in range(n_p)])        # product ranks with the new review
    f['b_rank_prod'] = rank_p[-1]
    f['b_rank_prod_abs'] = np.log1p((pr_d < day).sum() + 1)
    f['b_days_since_prod_first'] = np.log1p(day - pr_d.min())
    us_d = np.r_[day_all[iu], day]
    f['b_days_since_user_first'] = np.log1p(day - us_d.min())
    f['b_rank_user'] = _pct_rank(us_d, len(us_d) - 1)
    f['b_weekday'] = date.weekday(); f['b_weekend'] = float(date.weekday() >= 5)
    f['b_month'] = date.month; f['b_year'] = date.year - 2004
    f['b_prod_same_day'] = np.log1p((pr_d == day).sum())
    f['b_user_same_day'] = np.log1p((us_d == day).sum())
    burst = ((pr_d >= day - 3) & (pr_d <= day + 3)).sum()
    f['b_prod_burst7'] = np.log1p(burst); f['b_prod_burst7_ratio'] = burst / n_p
    # similarity
    T = cache['T']
    su = (T[iu] @ t.T).toarray().ravel() if len(iu) else np.zeros(0)
    sp_ = (T[ip] @ t.T).toarray().ravel()
    f['d_user_max_sim'] = su.max() if len(su) else 0.0
    f['d_user_mean_sim'] = su.mean() if len(su) else 0.0
    f['d_prod_max_sim'] = sp_.max() if len(sp_) else 0.0
    f['d_prod_mean_sim'] = sp_.mean() if len(sp_) else 0.0
    c = np.asarray(T[ip].sum(0)).ravel() + t.toarray().ravel()
    c = c / (np.linalg.norm(c) + 1e-12)
    f['d_prod_centroid_sim'] = float(t.toarray().ravel() @ c)
    # reviewer: the user's reviews of this product take the recomputed product values
    in_p = {j: k for k, j in enumerate(ip)}
    u_dev = np.array([dev_p[in_p[j]] if j in in_p else pr['b_abs_rating_dev'].values[j] for j in iu] + [dev_p[-1]])
    u_rank = np.array([rank_p[in_p[j]] if j in in_p else pr['b_rank_prod'].values[j] for j in iu] + [rank_p[-1]])
    u_r = np.r_[df['rating'].values[iu], rating].astype(float)
    f.update(_entity('u', u_r, us_d, np.isin(u_r, (1, 5)), u_dev, np.r_[pr['t_len_words'].values[iu], length],
                     np.r_[pr['s_compound'].values[iu], sent], np.r_[pr['t_first_sing'].values[iu], first_sing],
                     np.r_[pr['t_excl'].values[iu], excl], u_rank))
    f['u_n_products'] = np.log1p(len(set(df['product_id'].values[iu]) | {product_id}))
    f['u_first_day'] = us_d.min() / max(cache['day_max'], day)
    f['u_max_sim'] = max(pr['d_user_max_sim'].values[iu].max() if len(iu) else 0.0, f['d_user_max_sim'])
    f['u_hotel_ratio'] = np.mean(np.r_[(df['domain'].values[iu] == 'hotel'), domain == 'hotel'])
    # product
    f.update(_entity('p', pr_r, pr_d, np.isin(pr_r, (1, 5)), dev_p, np.r_[pr['t_len_words'].values[ip], length],
                     np.r_[pr['s_compound'].values[ip], sent], np.r_[pr['t_first_sing'].values[ip], first_sing],
                     np.r_[pr['t_excl'].values[ip], excl], rank_p))
    return np.array([f[k] for k in KEEP], dtype=np.float32)


# ------------------------------------------------------------------ graph: three relations as clique groups
def group_ids(df):
    """Integer group id per review for each relation (reviewer / product-month / product-star)."""
    ym = df['date'].dt.year * 12 + df['date'].dt.month
    keys = [df['reviewer_id'].astype(str),
            df['product_id'].astype(str) + '|' + ym.astype(str),
            df['product_id'].astype(str) + '|' + df['rating'].astype(str)]
    return [pd.factorize(k)[0] for k in keys], keys


def loo_mean(H, gid):
    """Mean of H over the other members of each node's group = row-normalized adjacency without self-loops."""
    G = gid.max() + 1
    S = np.zeros((G,) + H.shape[1:], dtype=np.float64)
    np.add.at(S, gid, H)
    cnt = np.bincount(gid, minlength=G)
    return ((S[gid] - H) / np.maximum(cnt[gid] - 1, 1)[:, None]).astype(np.float32)


def label_features(gids, y, train_mask):
    """5 statistics per relation of the neighbours' TRAINING labels (own label never used)."""
    pos = (train_mask & (y == 1)).astype(np.float64); neg = (train_mask & (y == 0)).astype(np.float64)
    out = []
    for gid in gids:
        G = gid.max() + 1
        P = np.bincount(gid, pos, G); Nn = np.bincount(gid, neg, G); cnt = np.bincount(gid, minlength=G)
        npos, nneg, deg = P[gid] - pos, Nn[gid] - neg, cnt[gid] - 1
        out += [np.log1p(npos), np.log1p(nneg), (npos + 0.15) / (npos + nneg + 1.0), np.log1p(deg),
                (npos > 0).astype(float)]
    return np.vstack(out).T.astype(np.float32)


def rla_tabular(Xz, gids, L):
    """RLA-XGB input: X, per-relation 1- and 2-hop means, label features."""
    parts = [Xz]
    for gid in gids:
        h1 = loo_mean(Xz, gid); parts += [h1, loo_mean(h1, gid)]
    parts.append(L)
    return np.hstack(parts).astype(np.float32)


def split(n):
    """Seed-717 permutation, 70% train / 10% validation / 20% test (as the report's common.split)."""
    idx = np.random.RandomState(717).permutation(n)
    return idx[:int(.7 * n)], idx[n - int(.1 * n):], idx[int(.7 * n):n - int(.1 * n)]


def best_threshold(labels, scores):
    """Threshold that maximizes Macro-F1 (applied unchanged to test / the demo)."""
    order = np.argsort(-scores, kind='mergesort'); s, yy = scores[order], labels[order]
    P = yy.sum(); Nn = len(yy) - P
    tp = np.cumsum(yy); fp = np.arange(1, len(yy) + 1) - tp
    last = np.r_[s[1:] != s[:-1], True]; tp, fp, thr = tp[last], fp[last], s[last]
    fn = P - tp; tn = Nn - fp
    m = (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fp + fn, 1)) / 2
    return float(thr[int(np.argmax(m))])


# ------------------------------------------------------------------ RLA-GNN with group-mean aggregation
def torch_modules():
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn

    def agg(h, M, MT, deg):
        """leave-one-out group mean: (sum over the node's group - own value) / (group size - 1)"""
        return (torch.sparse.mm(M, torch.sparse.mm(MT, h)) - h) / deg

    class RLALayer(nn.Module):
        def __init__(self, din, dout, n_rel, drop):
            super().__init__()
            self.self_lin = nn.Linear(din, dout)
            self.rel_lin = nn.ModuleList([nn.Linear(din, dout) for _ in range(n_rel)])
            self.gate = nn.Linear(din + dout, 1)
            self.proj = nn.Linear(dout * (n_rel + 1), dout)
            self.bn = nn.BatchNorm1d(dout); self.drop = nn.Dropout(drop)

        def forward(self, h, groups):
            parts = [self.self_lin(h)]
            for (M, MT, deg), lin in zip(groups, self.rel_lin):
                m = lin(agg(h, M, MT, deg))
                parts.append(torch.sigmoid(self.gate(torch.cat([h, m], 1))) * m)
            return self.drop(Fn.relu(self.bn(self.proj(torch.cat(parts, 1)))))

    class RLAGNN(nn.Module):
        def __init__(self, din, hid=256, layers=2, n_rel=3, drop=0.4, dhead=15, in_drop=0.2):
            super().__init__()
            self.in_drop = nn.Dropout(in_drop)
            self.inp = nn.Sequential(nn.Linear(din, hid), nn.BatchNorm1d(hid), nn.ReLU(), nn.Dropout(drop))
            self.layers = nn.ModuleList([RLALayer(hid, hid, n_rel, drop) for _ in range(layers)])
            self.out = nn.Sequential(nn.Linear(hid * (layers + 1) + dhead, hid), nn.ReLU(), nn.Dropout(drop),
                                     nn.Linear(hid, 1))

        def forward(self, x, groups, head):
            h = self.inp(self.in_drop(x)); hs = [h]
            for layer in self.layers:
                h = layer(h, groups); hs.append(h)
            hs.append(head)              # label features join only at the head, never message-passed
            return self.out(torch.cat(hs, 1)).squeeze(-1)

    def make_groups(gids):
        """Per relation: node-to-group membership matrix M (N x G), its transpose, and max(group size - 1, 1)."""
        out = []
        for g in gids:
            n, G = len(g), int(g.max()) + 1
            M = torch.sparse_coo_tensor(torch.stack([torch.arange(n), torch.tensor(g, dtype=torch.long)]),
                                        torch.ones(n), (n, G)).coalesce()
            deg = torch.tensor(np.maximum(np.bincount(g)[g] - 1, 1), dtype=torch.float32).unsqueeze(1)
            out.append((M.to_sparse_csr(), M.t().coalesce().to_sparse_csr(), deg))
        return out
    return RLAGNN, make_groups
