"""Feature engineering for YelpChi (CARE-GNN / GADBench graph, 45,954 review nodes).

Builds new node features from the raw review corpus (data/processed/reviews.parquet from src/load_data.py,
67,395 reviews), following the
review / reviewer / product feature families of Rayana & Akoglu (KDD'15, "Collective Opinion Spam Detection"),
plus text-representation features.

Leakage rules:
  * the label / is_fake columns are never used;
  * useful / funny / cool vote counts (c6, c7, c8 of the raw meta file) are EXCLUDED: they are exactly 0 for every filtered (fake)
    review because Yelp hides filtered reviews, so they encode the label;
  * review_id is not used.
All aggregates are unsupervised (no labels), computed over the full 67k-review corpus.

Output: data/benchmark/features_fe.npz with
  X_orig (45954x32), X_new (45954xK engineered), names_new, X_all = [X_orig | X_new] (standardised later by models)
"""
import sys, time, numpy as np, pandas as pd
from scipy.io import loadmat
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from common import ROOT, MAT, FEATURES, MAPPING
sys.path.insert(0, str(ROOT / 'src'))
from load_data import load_processed

t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.0f}s]', *a, flush=True)

# reviews.parquet keeps the raw-file order (hotels, then restaurants), so its row_id is the merged-row index
# used by the node mapping. Vote columns are dropped right away.
df = load_processed().drop(columns=['useful', 'funny', 'cool', 'label'])
df = df.rename(columns={'user_id': 'reviewer_id', 'star': 'rating'})
assert (df['row_id'].values == np.arange(len(df))).all()
df['text'] = df['text'].fillna('').astype(str)
df['date'] = pd.to_datetime(df['date'])
df['day'] = (df['date'] - df['date'].min()).dt.days.astype(float)
N_ALL = len(df)
log('corpus', df.shape)

F = pd.DataFrame(index=df.index)

# ------------------------------------------------------------------ 1. review text (linguistic) features
txt = df['text']
words = txt.str.findall(r"[A-Za-z']+")
nw = words.str.len().clip(lower=1)
F['t_len_chars'] = np.log1p(txt.str.len())
F['t_len_words'] = np.log1p(words.str.len())
F['t_n_sent'] = np.log1p(txt.str.count(r'[.!?]+'))
F['t_avg_word_len'] = words.apply(lambda w: np.mean([len(x) for x in w]) if w else 0)
F['t_lex_div'] = words.apply(lambda w: len(set(x.lower() for x in w)) / max(len(w), 1))
F['t_caps_ratio'] = txt.str.count(r'[A-Z]') / txt.str.len().clip(lower=1)
F['t_allcaps_words'] = words.apply(lambda w: sum(1 for x in w if len(x) > 1 and x.isupper())) / nw
F['t_excl'] = txt.str.count('!') / nw
F['t_quest'] = txt.str.count(r'\?') / nw
F['t_digits'] = txt.str.count(r'\d') / txt.str.len().clip(lower=1)
F['t_dollar'] = txt.str.count(r'\$') / nw
lw = words.apply(lambda w: [x.lower() for x in w])
def ratio(vocab):
    vocab = set(vocab)
    return lw.apply(lambda w: sum(1 for x in w if x in vocab)) / nw
F['t_first_sing'] = ratio(['i', 'me', 'my', 'mine', 'myself', "i'm", "i've", "i'd", "i'll"])
F['t_first_plur'] = ratio(['we', 'us', 'our', 'ours', 'ourselves', "we're", "we've"])
F['t_second'] = ratio(['you', 'your', 'yours', "you're", "you'll"])
F['t_superlative'] = ratio(['best', 'amazing', 'awesome', 'excellent', 'perfect', 'great', 'fantastic', 'love',
                            'delicious', 'wonderful', 'favorite', 'incredible', 'outstanding'])
F['t_negative_w'] = ratio(['worst', 'terrible', 'horrible', 'awful', 'rude', 'disgusting', 'never', 'bad',
                           'dirty', 'cold', 'slow', 'overpriced', 'bland'])
F['t_hedge'] = ratio(['maybe', 'perhaps', 'somewhat', 'probably', 'though', 'although', 'however', 'but'])
F['t_paragraphs'] = np.log1p(txt.str.count('\n'))
# VADER is required: u_avg_sent / p_avg_sent (selected features) average s_compound, so a silent fallback
# to 0 would change the 93-feature set.
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
sia = SentimentIntensityAnalyzer()
sent = np.array([[s['compound'], s['pos'], s['neg'], s['neu']] for s in (sia.polarity_scores(t[:5000]) for t in txt)])
F['s_compound'], F['s_pos'], F['s_neg'], F['s_neu'] = sent.T
log('vader done')
# sentiment vs. star rating inconsistency
F['s_rating_gap'] = np.abs((df['rating'] - 3) / 2 - F['s_compound'])

# ------------------------------------------------------------------ 2. review behavioural features
F['b_rating'] = df['rating']
F['b_extreme'] = df['rating'].isin([1, 5]).astype(float)
F['b_pos'] = (df['rating'] >= 4).astype(float)
F['b_neg'] = (df['rating'] <= 2).astype(float)
F['b_is_hotel'] = (df['domain'] == 'hotel').astype(float)
g_p = df.groupby('product_id')
p_sum, p_cnt = g_p['rating'].transform('sum'), g_p['rating'].transform('count')
loo = (p_sum - df['rating']) / (p_cnt - 1).clip(lower=1)                   # leave-one-out product mean
F['b_rating_dev'] = df['rating'] - loo
F['b_abs_rating_dev'] = F['b_rating_dev'].abs()
# rank order of the review within its product (by date) and early time frame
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
# reviews of the same product on the same day / same user on the same day
F['b_prod_same_day'] = np.log1p(df.groupby(['product_id', 'day'])['rating'].transform('count'))
F['b_user_same_day'] = np.log1p(df.groupby(['reviewer_id', 'day'])['rating'].transform('count'))
# product's activity in a +-3 day window (burst around the review)
win = []
for pid, sub in g_p:
    d = np.sort(sub['day'].values)
    lo = np.searchsorted(d, sub['day'].values - 3, 'left'); hi = np.searchsorted(d, sub['day'].values + 3, 'right')
    win.append(pd.Series(hi - lo, index=sub.index))
F['b_prod_burst7'] = np.log1p(pd.concat(win).reindex(df.index))
F['b_prod_burst7_ratio'] = pd.concat(win).reindex(df.index) / p_cnt
log('behavioural done')

# ------------------------------------------------------------------ 3. text representation (TF-IDF + SVD) and duplicate scores
tf = TfidfVectorizer(min_df=3, max_df=0.5, ngram_range=(1, 2), sublinear_tf=True, max_features=200000, stop_words='english')
T = tf.fit_transform(txt)
T = normalize(T)
svd = TruncatedSVD(64, random_state=0)
E = svd.fit_transform(T)
log('tfidf', T.shape, 'svd var', svd.explained_variance_ratio_.sum().round(3))

def group_sims(groups):
    """max / mean cosine similarity of each review to the other reviews of the same group"""
    mx = np.zeros(N_ALL); mean = np.zeros(N_ALL)
    for _, idx in groups.indices.items():
        if len(idx) < 2:
            continue
        S = (T[idx] @ T[idx].T).toarray()
        np.fill_diagonal(S, 0)
        mx[idx] = S.max(1); mean[idx] = S.sum(1) / (len(idx) - 1)
    return mx, mean
F['d_user_max_sim'], F['d_user_mean_sim'] = group_sims(g_u)
F['d_prod_max_sim'], F['d_prod_mean_sim'] = group_sims(g_p)
log('duplicates done')
# similarity of the review to its product's centroid (on-topic-ness)
csim = np.zeros(N_ALL)
for pid, idx in g_p.indices.items():
    c = np.asarray(T[idx].mean(0)).ravel(); c = c / (np.linalg.norm(c) + 1e-12)
    csim[idx] = T[idx] @ c
F['d_prod_centroid_sim'] = csim

# ------------------------------------------------------------------ 4. reviewer-level features (Rayana & Akoglu user features)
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
log('entity done')

X = pd.concat([F, U, P], axis=1)
E_df = pd.DataFrame(E, columns=[f'e_svd{i}' for i in range(E.shape[1])])
X = pd.concat([X, E_df], axis=1).astype(np.float32).fillna(0)

# ------------------------------------------------------------------ map to graph node order
mp = pd.read_csv(MAPPING)
assert (mp['node'].values == np.arange(len(mp))).all()
Xn = X.iloc[mp['merged_row'].values].reset_index(drop=True)
mat = loadmat(MAT)
X_orig = np.asarray(mat['features'].todense(), dtype=np.float32)
y = mat['label'].ravel().astype(int)
print('nodes', len(Xn), 'orig feats', X_orig.shape[1], 'new feats', Xn.shape[1])
np.savez_compressed(FEATURES, X_orig=X_orig, X_new=Xn.values.astype(np.float32),
                    names_new=np.array(Xn.columns), y=y)
log('saved', FEATURES)
