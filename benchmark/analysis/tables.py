import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import common
"""Result tables (LaTeX) and the AP figure from the trial CSVs.
usage: python tables.py   -> results/benchmark/tables/{table_baselines,table_main}.tex, summary.json
                             figures/benchmark/ap_orig_vs_eng.png"""
import os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R, T, FIG = str(common.RES), str(common.TABLES), str(common.FIG)
os.makedirs(T, exist_ok=True); os.makedirs(FIG, exist_ok=True)
GROUPS = [('Classic', ['MLP', 'KNN', 'SVM', 'RF', 'XGBoost', 'NA']),
          ('Tree + aggregation', ['RFGraph', 'XGBGraph']),
          ('Standard GNN', ['GCN', 'SGC', 'GIN', 'GraphSAGE', 'GAT', 'GT', 'PNA', 'BGNN', 'ChebNet']),
          ('Specialized GNN', ['GAS', 'DCI', 'PCGNN', 'GATSep', 'BernNet', 'AMNet', 'BWGNN', 'GHRN']),
          ('Heterogeneous', ['RGCN', 'HGT', 'CAREGNN'])]
NAMES = {'PCGNN': 'PC-GNN', 'RGCN': 'R-GCN', 'CAREGNN': 'CARE-GNN'}
MET = ['AUC-ROC', 'AP', 'Macro-F1']


def load_trials(kind, fs):
    p = f'{R}/trials_{kind}_{fs}.csv'
    return pd.read_csv(p, keep_default_na=False, na_values=['']) if os.path.isfile(p) else pd.DataFrame()


S = {}
for fs in ('orig', 'sel'):
    for kind in ('baselines', 'new'):
        t = load_trials(kind, fs)
        if not len(t):
            continue
        for m, g in t.groupby('model'):
            S[(m, fs)] = {k: (100 * g[k].mean(), 100 * g[k].std() if len(g) > 1 else np.nan) for k in MET} | {'n': len(g)}


def v(m, fs, k):
    return S[(m, fs)][k][0] if (m, fs) in S else np.nan


def f(x, bold=False):
    if np.isnan(x):
        return '--'
    s = f'{x:.2f}'
    return f'\\textbf{{{s}}}' if bold else s


rows = []
for gname, ms in GROUPS:
    present = [m for m in ms if (m, 'orig') in S or (m, 'sel') in S or m == 'HGT']
    best = {(fs, k): np.nanmax([v(m, fs, k) for m in present] + [-1]) for fs in ('orig', 'sel') for k in MET}
    for i, m in enumerate(present):
        cells = []
        for fs in ('orig', 'sel'):
            for k in MET:
                x = v(m, fs, k); cells.append(f(x, abs(x - best[(fs, k)]) < 1e-9))
        d = v(m, 'sel', 'AP') - v(m, 'orig', 'AP')
        name = NAMES.get(m, m) + ('$^{\\dagger}$' if (m, 'orig') in S and S[(m, 'orig')]['n'] == 1 else '')
        if m == 'HGT':
            name = 'HGT$^{\\ddagger}$'
        lead = f'\\multirow{{{len(present)}}}{{*}}{{{gname}}}' if i == 0 else ''
        rows.append(f' {lead} & {name} & ' + ' & '.join(cells) + f' & {"--" if np.isnan(d) else f"{d:+.2f}"} \\\\')
    rows.append('\\midrule')
rows = rows[:-1]
tab = r"""\begin{table}[htbp]
\centering
\small
\setlength{\tabcolsep}{4.2pt}
\caption{Baseline results on the benchmark YelpChi graph (\%, mean of 10 runs, fixed split), with the 32 original
features and with the 93 engineered features. Best value per group and feature set in bold. $\Delta$AP: change in AP
from adding the engineered features. $^{\dagger}$One run. $^{\ddagger}$Out of GPU memory (16 GB).}
\label{tab:baselines}
\begin{tabular}{@{}llccc@{\hspace{10pt}}cccr@{}}
\toprule
 & & \multicolumn{3}{c}{Original features (32)} & \multicolumn{3}{c}{Engineered features (93)} & \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Group & Model & AUC-ROC & AP & Macro-F1 & AUC-ROC & AP & Macro-F1 & $\Delta$AP \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(f'{T}/table_baselines.tex', 'w', encoding='utf8').write(tab)

# ---- main comparison table
base_models = [m for _, ms in GROUPS for m in ms if (m, 'orig') in S]
best_gnn = max([m for g, ms in GROUPS if 'GNN' in g or g == 'Heterogeneous' for m in ms if (m, 'orig') in S and S[(m, 'orig')]['n'] > 1],
               key=lambda m: v(m, 'orig', 'AP'))
best_gnn_sel = max([m for g, ms in GROUPS if 'GNN' in g or g == 'Heterogeneous' for m in ms if (m, 'sel') in S and S[(m, 'sel')]['n'] > 1],
                   key=lambda m: v(m, 'sel', 'AP'))
sel_rows = ['XGBoost', 'NA', 'XGBGraph'] + sorted({best_gnn, best_gnn_sel}, key=lambda m: -v(m, 'orig', 'AP')) + ['CAREGNN']
NEW = ['RLA-GNN-noLabel', 'RLA-GNN', 'RLA-XGB', 'RLA-Ens']
best = {(fs, k): max(v(m, fs, k) for m in base_models + NEW if not np.isnan(v(m, fs, k))) for fs in ('orig', 'sel') for k in MET}
bestb = {(fs, k): max(v(m, fs, k) for m in base_models if not np.isnan(v(m, fs, k))) for fs in ('orig', 'sel') for k in MET}


def cell(m, fs, k):
    x = v(m, fs, k)
    if np.isnan(x):
        return '--'
    sd = S[(m, fs)][k][1]
    s = f'{x:.2f}'
    if abs(x - best[(fs, k)]) < 1e-9:
        s = f'\\textbf{{{s}}}'
    elif m not in NEW and abs(x - bestb[(fs, k)]) < 1e-9:
        s = f'\\underline{{{s}}}'
    return s + ('' if np.isnan(sd) else f'\\pmsd{{{sd:.2f}}}')


lines = []
for m in sel_rows:
    lines.append(f'{NAMES.get(m, m)} & ' + ' & '.join(cell(m, fs, k) for fs in ('orig', 'sel') for k in MET) + ' \\\\')
lines.append('\\midrule')
for m in NEW:
    n = S[(m, 'sel')]['n'] if (m, 'sel') in S else 0
    lines.append(f'{m}{"$^{*}$" if n == 5 else ""} & ' + ' & '.join(cell(m, fs, k) for fs in ('orig', 'sel') for k in MET) + ' \\\\')
main = r"""\begin{table}[htbp]
\centering
\small
\setlength{\tabcolsep}{3.4pt}
\caption{Proposed models against the strongest baselines (\%, mean $\pm$ standard deviation over 10 runs;
$^{*}$5 runs; CARE-GNN: 1 run). Bold: best overall; underlined: best baseline.}
\label{tab:main}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{3}{c}{Original features (32)} & \multicolumn{3}{c}{Engineered features (93)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Model & AUC-ROC & AP & Macro-F1 & AUC-ROC & AP & Macro-F1 \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(f'{T}/table_main.tex', 'w', encoding='utf8').write(main)

# ---- figure: AP original vs engineered for every model
ms = [m for m in base_models + NEW if (m, 'orig') in S and (m, 'sel') in S]
ms.sort(key=lambda m: v(m, 'sel', 'AP'))
fig, ax = plt.subplots(figsize=(7.2, 0.215 * len(ms) + 0.9))
for i, m in enumerate(ms):
    a, b = v(m, 'orig', 'AP'), v(m, 'sel', 'AP')
    ax.plot([a, b], [i, i], color='#b8c4d6', lw=2, zorder=1)
    ax.scatter([a], [i], color='#8a8a8a', s=22, zorder=2)
    ax.scatter([b], [i], color='#1f5fbf' if m not in NEW else '#c0392b', s=26, zorder=3)
    ax.text(max(a, b) + 1.0, i, f'{b:.1f}', va='center', fontsize=7.5, color='#333333')
ax.set_yticks(range(len(ms))); ax.set_yticklabels([NAMES.get(m, m) + ('*' if S[(m, 'orig')]['n'] == 1 else '') for m in ms], fontsize=8)
for t, m in zip(ax.get_yticklabels(), ms):
    if m in NEW: t.set_fontweight('bold')
ax.set_xlabel('Test AP (%)', fontsize=8.5); ax.tick_params(axis='x', labelsize=8)
ax.set_xlim(0, 108); ax.grid(axis='x', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
for sp_ in ('top', 'right'): ax.spines[sp_].set_visible(False)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker='o', ls='', color='#8a8a8a', label='original features (32)'),
                   Line2D([], [], marker='o', ls='', color='#1f5fbf', label='engineered features (93), baseline'),
                   Line2D([], [], marker='o', ls='', color='#c0392b', label='engineered features (93), ours')],
          loc='lower right', fontsize=7.5, frameon=False)
fig.tight_layout(); fig.savefig(f'{FIG}/ap_orig_vs_eng.png', dpi=220); plt.close(fig)

# ---- summary for the prose
summ = {f'{m}|{fs}': {k: round(S[(m, fs)][k][0], 2) for k in MET} | {'n': S[(m, fs)]['n']} for (m, fs) in S}
json.dump({'best_gnn_orig': best_gnn, 'best_gnn_sel': best_gnn_sel, 'n_baselines_run': len(base_models), 'stats': summ},
          open(f'{T}/summary.json', 'w'), indent=1)
both = [m for m in base_models if (m, 'sel') in S]
print('baselines with orig:', len(base_models), 'both:', len(both), 'improved AP:', sum(v(m, 'sel', 'AP') > v(m, 'orig', 'AP') for m in both))
print('best GNN orig', best_gnn, v(best_gnn, 'orig', 'AUC-ROC'), v(best_gnn, 'orig', 'AP'), '| sel', best_gnn_sel)
for m in base_models + NEW:
    print(f'{m:16s}', ' '.join(f'{v(m, fs, k):6.2f}' for fs in ('orig', 'sel') for k in MET))

# ---- markdown summary (results/benchmark/summary.md)
def md_cell(m, fs, k):
    if (m, fs) not in S:
        return '--'
    x, sd = S[(m, fs)][k]
    return f'{x:.2f}' + ('' if np.isnan(sd) else f' ± {sd:.2f}')


hdr = '| Model | n | AUC-ROC (32) | AP (32) | Macro-F1 (32) | AUC-ROC (93) | AP (93) | Macro-F1 (93) |\n|---|---|---|---|---|---|---|---|\n'
row = lambda m: f'| {NAMES.get(m, m)} | {S[(m, "sel")]["n"] if (m, "sel") in S else S[(m, "orig")]["n"]} | ' + \
    ' | '.join(md_cell(m, fs, k) for fs in ('orig', 'sel') for k in MET) + ' |\n'
md = ['# Results on the benchmark YelpChi graph\n\n',
      'Generated by `benchmark/analysis/tables.py` from the trial CSVs in this folder. Test-set %, mean ± std over\n',
      'the runs in column n (seeds 3407, 3417, ...); official seed-717 70/10/20 split; Macro-F1 at the threshold\n',
      'picked on validation. (32) = the 32 original features, (93) = 32 original + 61 selected engineered features.\n\n',
      '## Proposed models\n\n', hdr] + [row(m) for m in NEW if (m, 'orig') in S] + \
     ['\n## Baselines (GADBench)\n\n', hdr] + [row(m) for _, ms in GROUPS for m in ms if (m, 'orig') in S] + \
     ['\nHGT ran out of GPU memory (16 GB) with both feature sets. CARE-GNN: one run.\n']
open(os.path.join(R, 'summary.md'), 'w', encoding='utf8').write(''.join(md))
