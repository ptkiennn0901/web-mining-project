import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import common
"""Ablation table (LaTeX) and relation-gate figure.
usage: python ablation_table.py   -> results/benchmark/tables/{table_ablation.tex,gates_mean.json}, figures/benchmark/gates.png"""
import os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R, T, FIG = str(common.RES), str(common.TABLES), str(common.FIG)
os.makedirs(T, exist_ok=True); os.makedirs(FIG, exist_ok=True)
d = pd.read_csv(f'{R}/ablation_sel.csv')
g = d.groupby('variant')[['AUC-ROC', 'AP', 'Macro-F1']].agg(['mean', 'std']) * 100
n = d.groupby('variant').size()
new = pd.read_csv(f'{R}/trials_new_sel.csv'); nol = new[new.model == 'RLA-GNN-noLabel']
ROWS = [('full', 'Full RLA-GNN', ''),
        ('no_gate', 'without relation gates ($g_{v,r}=1$)', 'gate'),
        ('no_ego', 'without ego separation (GCN-style mean over $A_r+I$)', 'ego'),
        ('no_jk', 'without jumping knowledge (head sees $h^{(2)}$ only)', 'jk'),
        ('nolabel', 'without label-aware features', 'label'),
        ('merged', 'relations merged into one graph', 'rel'),
        ('only_rur', 'R-U-R only', 'rel'),
        ('only_rtr', 'R-T-R only', 'rel'),
        ('only_rsr', 'R-S-R only', 'rel'),
        ('hid64', 'hidden size 64', 'hid'),
        ('hid128', 'hidden size 128', 'hid')]
full = g.loc['full']
lines, prev = [], None
for key, label, grp in ROWS:
    if key == 'nolabel':
        m = {k: (100 * nol[k].mean(), 100 * nol[k].std()) for k in ['AUC-ROC', 'AP', 'Macro-F1']}; nn = len(nol)
    elif key in g.index:
        m = {k: (g.loc[key][(k, 'mean')], g.loc[key][(k, 'std')]) for k in ['AUC-ROC', 'AP', 'Macro-F1']}; nn = n[key]
    else:
        continue
    if prev is not None and grp != prev:
        lines.append('\\addlinespace[2pt]')
    prev = grp
    dap = m['AP'][0] - full[('AP', 'mean')]
    cells = ' & '.join(f'{m[k][0]:.2f}\\pmsd{{{m[k][1]:.2f}}}' for k in ['AUC-ROC', 'AP', 'Macro-F1'])
    lines.append(f'{label} & {nn} & {cells} & {"" if key == "full" else f"{dap:+.2f}"} \\\\')
tab = r"""\begin{table}[htbp]
\centering
\small
\setlength{\tabcolsep}{4pt}
\caption{Ablation of RLA-GNN with the engineered features (test \%, mean $\pm$ standard deviation over $n$ runs; the
full model and all variants are trained with the same settings). $\Delta$AP is relative to the full model of this table.}
\label{tab:ablation}
\begin{tabular}{@{}lccccr@{}}
\toprule
Variant & $n$ & AUC-ROC & AP & Macro-F1 & $\Delta$AP \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(f'{T}/table_ablation.tex', 'w', encoding='utf8').write(tab)
print(g.round(2).to_string()); print(n.to_string())
print('noLabel', nol[['AUC-ROC', 'AP', 'Macro-F1']].mean().round(4).to_dict(), len(nol))

# gates
G = json.load(open(f'{R}/gates_sel.json'))
keys = G[0].keys(); M = {k: np.nanmean([x[k] if x[k] is not None else np.nan for x in G]) for k in keys}
json.dump(M, open(f'{T}/gates_mean.json', 'w'), indent=1)
for k, v_ in M.items(): print(k, round(v_, 3))
rels = [('net_rur', 'R-U-R'), ('net_rtr', 'R-T-R'), ('net_rsr', 'R-S-R')]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
for li, ax in enumerate(axs):
    L = f'L{li + 1}'; x = np.arange(3); w = 0.26
    fk = [M[f'{L}_{r}_test_fake'] for r, _ in rels]; bn = [M[f'{L}_{r}_test_benign'] for r, _ in rels]
    iso = [M.get(f'{L}_{r}_isolated', np.nan) for r, _ in rels]
    b1 = ax.bar(x - w, fk, w, color='#c0392b', label='fake test reviews')
    b2 = ax.bar(x, bn, w, color='#1f5fbf', label='genuine test reviews')
    b3 = ax.bar(x + w, iso, w, color='#9a9a9a', label='no neighbor in this relation')
    for bars in (b1, b2, b3):
        for b in bars:
            if not np.isnan(b.get_height()):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f'{b.get_height():.2f}', ha='center', fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels([n_ for _, n_ in rels], fontsize=8); ax.set_title(f'RLA layer {li + 1}', fontsize=9)
    ax.set_ylim(0, 1.08); ax.tick_params(axis='y', labelsize=7.5); ax.grid(axis='y', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
axs[0].set_ylabel('mean gate $g_{v,r}$', fontsize=8.5)
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc='lower center', ncol=3, fontsize=7.5, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f'{FIG}/gates.png', dpi=220)
