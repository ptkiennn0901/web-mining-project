"""EDA of the raw YelpChi corpus for the final report (section 3.2): 13 figures and the numbers quoted in the text.

Reads data/processed/reviews.parquet (src/load_data.py). Writes figures/eda/*.png and results/eda.txt.
The useful/funny/cool vote columns (c6, c7, c8) are only described here (figure 08); no model uses them.

    python src/eda.py
"""
import os, re, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import ROOT, load_processed

OUT = str(ROOT / "figures" / "eda")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
LBL_COL = {"Genuine (N)": BLUE, "Fake (Y)": ORANGE}
DOM_COL = {"hotel": AQUA, "restaurant": VIOLET}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.edgecolor": "#999999", "font.size": 10, "axes.titleweight": "bold",
    "legend.frameon": False})

def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), bbox_inches="tight"); plt.close(fig)

# ---------------- LOAD ----------------
df = load_processed().rename(columns={"user_id": "reviewer_id", "star": "rating",
                                      "useful": "c6", "funny": "c7", "cool": "c8"})
df["is_fake"] = df.pop("label").astype(int)
df["label"] = np.where(df["is_fake"] == 1, "Y", "N")
df["label_name"] = df["is_fake"].map({0: "Genuine (N)", 1: "Fake (Y)"})
cols_out = ["domain", "date", "review_id", "reviewer_id", "product_id", "label", "is_fake", "c6", "c7", "c8", "rating", "text"]

# ---------------- FEATURES ----------------
df["n_chars"] = df["text"].str.len()
df["n_words"] = df["text"].str.split().str.len()
df["n_sent"] = df["text"].str.count(r"[.!?]+") .clip(lower=1)
df["n_excl"] = df["text"].str.count("!")
df["caps_ratio"] = df["text"].str.count(r"[A-Z]") / df["n_chars"].clip(lower=1)
df["first_person"] = df["text"].str.lower().str.count(r"\b(?:i|me|my|mine|we|our|us)\b") / df["n_words"].clip(lower=1)
df["year"] = df["date"].dt.year
prod_mean = df.groupby("product_id")["rating"].transform("mean")
df["rating_dev"] = (df["rating"] - prod_mean).abs()
df["extreme"] = df["rating"].isin([1, 5]).astype(int)
rv = df.groupby("reviewer_id").agg(r_n=("review_id", "size"), r_fake=("is_fake", "mean"),
        r_products=("product_id", "nunique"))
mpd = df.groupby(["reviewer_id", "date"]).size().groupby("reviewer_id").max().rename("r_max_per_day")
rv = rv.join(mpd)
df = df.join(rv, on="reviewer_id")

R = {}  # numbers for the report
R["n"] = len(df); R["by_dom"] = df.groupby("domain").size().to_dict()
R["fake_by_dom"] = df.groupby("domain")["is_fake"].agg(["sum", "mean"]).round(4).to_dict("index")
R["fake_all"] = df["is_fake"].mean()
R["n_rev"] = df["reviewer_id"].nunique(); R["n_prod"] = df["product_id"].nunique()
R["prod_by_dom"] = df.groupby("domain")["product_id"].nunique().to_dict()
R["rev_by_dom"] = df.groupby("domain")["reviewer_id"].nunique().to_dict()
R["date_rng"] = (df["date"].min().date(), df["date"].max().date())
R["dup_id"] = int(df["review_id"].duplicated().sum())
R["dup_text"] = int(df["text"].duplicated().sum())
R["dup_text_fake"] = df.loc[df["text"].duplicated(keep=False), "is_fake"].mean()
R["empty"] = int((df["n_words"] == 0).sum())
R["na"] = df[cols_out].isna().sum().sum()
R["cross_dom_reviewers"] = int((df.groupby("reviewer_id")["domain"].nunique() > 1).sum())
R["short_id"] = int((df["review_id"].str.len() != 22).sum())

# ---------------- FIGURES ----------------
# 1 label distribution
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ct = df.groupby(["domain", "label_name"]).size().unstack()[["Genuine (N)", "Fake (Y)"]]
x = np.arange(len(ct)); w = 0.38
for i, l in enumerate(ct.columns):
    b = axes[0].bar(x + (i - .5) * w, ct[l], w - 0.02, color=LBL_COL[l], label=l)
    axes[0].bar_label(b, fmt="{:,.0f}", fontsize=8, padding=2)
axes[0].set_xticks(x, ct.index); axes[0].set_ylabel("Reviews"); axes[0].set_title("Review count by domain and label"); axes[0].legend()
fr = df.groupby("domain")["is_fake"].mean() * 100
b = axes[1].bar(fr.index, fr.values, 0.5, color=[DOM_COL[d] for d in fr.index])
axes[1].bar_label(b, fmt="%.1f%%", padding=2); axes[1].set_ylabel("% fake"); axes[1].set_title("Fake-review rate by domain")
save(fig, "01_label_distribution.png")

# 2 ratings
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, dom in zip(axes, ["hotel", "restaurant"]):
    sub = df[df.domain == dom]
    p = sub.groupby("label_name")["rating"].value_counts(normalize=True).unstack().T * 100
    for i, l in enumerate(["Genuine (N)", "Fake (Y)"]):
        ax.bar(p.index + (i - .5) * w, p[l], w - 0.02, color=LBL_COL[l], label=l)
    ax.set_title(f"Star rating distribution — {dom}"); ax.set_xlabel("Stars"); ax.set_xticks([1, 2, 3, 4, 5])
axes[0].set_ylabel("% of reviews within label"); axes[0].legend()
save(fig, "02_rating_distribution.png")
R["rating_mean"] = df.groupby(["domain", "label_name"])["rating"].mean().round(2).unstack().to_dict("index")
R["rating_pct"] = (df.groupby(["domain", "label_name"])["rating"].value_counts(normalize=True) * 100).round(1).unstack().to_dict("index")

# 3 review length
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
bins = np.unique(np.round(np.logspace(0, np.log10(df.n_words.max() + 1), 45))) + 0.5
for l, c in LBL_COL.items():
    axes[0].hist(df.loc[df.label_name == l, "n_words"].clip(lower=1), bins=bins, density=True, histtype="step", lw=2, color=c, label=l)
axes[0].set_xscale("log"); axes[0].set_xlabel("Words per review (log scale)"); axes[0].set_ylabel("Density"); axes[0].set_title("Review length distribution"); axes[0].legend()
data, pos, cols = [], [], []
for j, dom in enumerate(["hotel", "restaurant"]):
    for i, l in enumerate(LBL_COL):
        data.append(df.loc[(df.domain == dom) & (df.label_name == l), "n_words"]); pos.append(j * 3 + i); cols.append(LBL_COL[l])
bp = axes[1].boxplot(data, positions=pos, widths=0.7, showfliers=False, patch_artist=True, medianprops=dict(color="#191919"))
for patch, c in zip(bp["boxes"], cols): patch.set_facecolor(c); patch.set_alpha(0.8)
axes[1].set_xticks([0.5, 3.5], ["hotel", "restaurant"]); axes[1].set_ylabel("Words per review"); axes[1].set_title("Length by domain × label (outliers hidden)")
axes[1].legend([bp["boxes"][0], bp["boxes"][1]], list(LBL_COL))
save(fig, "03_review_length.png")
R["len"] = df.groupby(["domain", "label_name"])["n_words"].median().unstack().to_dict("index")
R["len_mean"] = df.groupby("label_name")["n_words"].agg(["mean", "median"]).round(1).to_dict("index")

# 4 time
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
m = df.set_index("date").groupby([pd.Grouper(freq="QS"), "label_name"]).size().unstack(fill_value=0)
for l, c in LBL_COL.items(): axes[0].plot(m.index, m[l], color=c, lw=2, label=l)
axes[0].set_ylabel("Reviews per quarter"); axes[0].set_title("Review volume over time"); axes[0].legend()
for dom, c in DOM_COL.items():
    q = df[df.domain == dom].set_index("date").resample("QS")["is_fake"].agg(["mean", "size"])
    q = q[q["size"] >= 30]
    axes[1].plot(q.index, q["mean"] * 100, color=c, lw=2, label=dom, marker="o", ms=3)
axes[1].set_ylabel("% fake"); axes[1].set_title("Fake rate per quarter (quarters with ≥30 reviews)"); axes[1].legend()
save(fig, "04_time_trends.png")
R["year_tab"] = df.groupby("year").agg(n=("is_fake", "size"), fake_pct=("is_fake", "mean"))
R["year_tab"]["fake_pct"] = (R["year_tab"]["fake_pct"] * 100).round(1)

# 5 weekday
fig, ax = plt.subplots(figsize=(8, 3.6))
wd = df.groupby(df.date.dt.dayofweek)["is_fake"].mean() * 100
ax.bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], wd.values, 0.6, color=BLUE)
ax.set_ylabel("% fake"); ax.set_title("Fake rate by day of week")
save(fig, "05_weekday.png")

# 6 reviewer behaviour
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
cnt = rv["r_n"].value_counts().sort_index()
axes[0].bar(cnt.index[:20], cnt.values[:20], color=BLUE, width=0.8)
axes[0].set_yscale("log"); axes[0].set_xlabel("Reviews per reviewer (≤20)"); axes[0].set_ylabel("Reviewers (log)"); axes[0].set_title("Reviewer activity")
g = df.groupby(df["r_n"].clip(upper=10))["is_fake"].mean() * 100
axes[1].bar(g.index, g.values, color=ORANGE, width=0.8)
axes[1].set_xticks(range(1, 11), [str(i) for i in range(1, 10)] + ["10+"]); axes[1].set_xlabel("Reviewer's total reviews in dataset"); axes[1].set_ylabel("% fake"); axes[1].set_title("Fake rate vs reviewer activity")
multi = rv[rv.r_n >= 2]["r_fake"]
axes[2].hist(multi, bins=20, color=VIOLET, rwidth=0.9); axes[2].set_yscale("log")
axes[2].set_xlabel("Share of the reviewer's reviews labelled fake"); axes[2].set_ylabel("Reviewers (log)"); axes[2].set_title("Label purity (reviewers with ≥2 reviews)")
save(fig, "06_reviewer_behaviour.png")
R["single_rev_share"] = (rv.r_n == 1).mean()
R["multi_n"] = len(multi); R["multi_pure"] = ((multi == 0) | (multi == 1)).mean(); R["multi_mixed"] = int(((multi > 0) & (multi < 1)).sum())
R["fake_by_rn"] = g.round(1).to_dict()
R["max_reviews"] = int(rv.r_n.max())

# 7 product
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
pp = df.groupby(["product_id", "domain"]).agg(n=("is_fake", "size"), fr=("is_fake", "mean"), rating=("rating", "mean")).reset_index()
for dom, c in DOM_COL.items():
    s = pp[pp.domain == dom]
    axes[0].scatter(s.n, s.fr * 100, s=18, color=c, alpha=0.7, label=dom, edgecolor="white", linewidth=0.5)
axes[0].set_xscale("log"); axes[0].set_xlabel("Reviews per product (log)"); axes[0].set_ylabel("% fake"); axes[0].set_title("Products: volume vs fake rate"); axes[0].legend()
for dom, c in DOM_COL.items():
    axes[1].hist(pp.loc[pp.domain == dom, "fr"] * 100, bins=25, color=c, alpha=0.6, label=dom)
axes[1].set_xlabel("% fake reviews in product"); axes[1].set_ylabel("Products"); axes[1].set_title("Distribution of product-level fake rate"); axes[1].legend()
save(fig, "07_product_level.png")
R["pp"] = pp.groupby("domain")["n"].describe().round(1)
R["pp_fr"] = pp.groupby("domain")["fr"].describe().round(3)
R["pp_corr"] = pp[["n", "fr", "rating"]].corr(method="spearman").round(3)

# 8 unknown count columns
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for ax, c in zip(axes, ["c6", "c7", "c8"]):
    t = df.groupby("label_name")[c].apply(lambda s: s.clip(upper=5).value_counts(normalize=True)).unstack().T * 100
    for i, l in enumerate(LBL_COL):
        ax.bar(t.index + (i - .5) * w, t[l], w - 0.02, color=LBL_COL[l], label=l)
    ax.set_xticks(range(6), ["0", "1", "2", "3", "4", "5+"]); ax.set_title(f"Column {c[1]}"); ax.set_xlabel("Value")
axes[0].set_ylabel("% of reviews within label"); axes[0].legend()
save(fig, "08_count_columns_6_7_8.png")
R["cnt"] = df.groupby("label_name")[["c6", "c7", "c8"]].agg(["mean", lambda s: (s > 0).mean()]).round(3)

# 9 text style features
feats = [("n_excl", "Exclamation marks"), ("caps_ratio", "Uppercase char ratio"), ("first_person", "1st-person pronoun ratio"), ("rating_dev", "|rating − product mean|")]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, (f, t) in zip(axes, feats):
    d = [df.loc[df.label_name == l, f] for l in LBL_COL]
    bp = ax.boxplot(d, widths=0.6, showfliers=False, patch_artist=True, medianprops=dict(color="#191919"))
    for patch, c in zip(bp["boxes"], LBL_COL.values()): patch.set_facecolor(c); patch.set_alpha(0.8)
    ax.set_xticks([1, 2], ["Genuine", "Fake"]); ax.set_title(t)
save(fig, "09_text_style_features.png")
R["style"] = df.groupby("label_name")[[f for f, _ in feats] + ["extreme"]].mean().round(4)

# 10 correlation
num = ["is_fake", "rating", "c6", "c7", "c8", "n_words", "n_excl", "caps_ratio", "first_person", "rating_dev", "extreme", "r_n", "r_products", "r_max_per_day"]
corr = df[num].corr(method="spearman")
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(len(num)), num, rotation=45, ha="right"); ax.set_yticks(range(len(num)), num)
for i in range(len(num)):
    for j in range(len(num)):
        ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(corr.iat[i, j]) > 0.5 else "#191919")
fig.colorbar(im, shrink=0.8, label="Spearman ρ"); ax.set_title("Spearman correlation of numeric features")
save(fig, "10_correlation_heatmap.png")
R["corr_fake"] = corr["is_fake"].drop("is_fake").sort_values(key=abs, ascending=False).round(3)

# 11 top words
STOP = set("""a an the and or but if then so of to in on at for with by from as is was were be been are am it its it's this that these those i me my we our us you your he she they them their his her
not no nor too very can could would should will just do did does done have has had having there here what which who whom when where why how all any both each few more most other some such only own same than s t
don't didn't i'm i've we're they're isn't wasn't also get got go went one out up about into over after again really""".split())
def top_words(texts, k=20):
    c = Counter()
    for t in texts:
        c.update(w for w in re.findall(r"[a-z']+", t.lower()) if w not in STOP and len(w) > 2)
    return c
cg, cf = top_words(df.loc[df.is_fake == 0, "text"]), top_words(df.loc[df.is_fake == 1, "text"])
tg, tf = sum(cg.values()), sum(cf.values())
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
for ax, (cc, tot, l) in zip(axes, [(cg, tg, "Genuine (N)"), (cf, tf, "Fake (Y)")]):
    items = cc.most_common(20)[::-1]
    ax.barh([w for w, _ in items], [n / tot * 1000 for _, n in items], color=LBL_COL[l], height=0.7)
    ax.set_xlabel("Occurrences per 1,000 tokens"); ax.set_title(f"Top 20 words — {l}")
save(fig, "11_top_words.png")
# distinctive words by log-odds (min count 50)
vocab = [w for w in set(cg) | set(cf) if cg[w] + cf[w] >= 50]
lo = pd.Series({w: np.log((cf[w] + 1) / (tf + len(vocab))) - np.log((cg[w] + 1) / (tg + len(vocab))) for w in vocab}).sort_values()
sel = pd.concat([lo.head(15), lo.tail(15)])
fig, ax = plt.subplots(figsize=(8, 8))
ax.barh(sel.index, sel.values, color=[BLUE if v < 0 else ORANGE for v in sel.values], height=0.7)
ax.axvline(0, color="#666666", lw=1); ax.set_xlabel("log-odds ratio (← genuine | fake →)"); ax.set_title("Most distinctive words by label (min 50 occurrences)")
save(fig, "12_distinctive_words.png")
R["lo_fake"] = list(lo.tail(15).index[::-1]); R["lo_gen"] = list(lo.head(15).index)

# 13 reviewer burstiness
fig, ax = plt.subplots(figsize=(8, 3.8))
g2 = df.groupby(df["r_max_per_day"].clip(upper=4))["is_fake"].agg(["mean", "size"])
b = ax.bar(g2.index.astype(int).astype(str).str.replace("4", "4+"), g2["mean"] * 100, 0.6, color=VIOLET)
ax.bar_label(b, labels=[f"n={n:,}" for n in g2["size"]], fontsize=8, padding=2)
ax.set_xlabel("Reviewer's max reviews posted on a single day"); ax.set_ylabel("% fake"); ax.set_title("Fake rate vs reviewer burstiness")
save(fig, "13_reviewer_burstiness.png")
R["burst"] = g2

report = "\n".join(f"\n### {k}\n{v}" for k, v in R.items())
print(report)
(ROOT / "results" / "eda.txt").write_text(report, encoding="utf-8")
