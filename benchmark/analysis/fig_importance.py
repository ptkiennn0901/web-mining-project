"""Top-20 XGBoost gain importance (from feature_analysis.json) -> figures/benchmark/importance.png"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import common
import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = json.load(open(common.RES / 'feature_analysis.json'))
g = d['gain_top'][::-1]
col = lambda n: '#8a8a8a' if n.startswith('orig') else ('#c0392b' if 'hotel' in n else '#1f5fbf')
fig, ax = plt.subplots(figsize=(7.0, 3.6))
ax.barh(range(len(g)), [x[1] for x in g], color=[col(x[0]) for x in g], height=0.7)
ax.set_yticks(range(len(g))); ax.set_yticklabels([x[0].replace('orig_f', 'original #') for x in g], fontsize=7.5, family='monospace')
for i, x in enumerate(g): ax.text(x[1] + 0.15, i, f'{x[1]:.1f}', va='center', fontsize=7)
ax.set_xlabel('share of total XGBoost split gain (%)', fontsize=8.5); ax.tick_params(axis='x', labelsize=7.5)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.grid(axis='x', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color='#1f5fbf', label='engineered feature'), Patch(color='#c0392b', label='engineered hotel proxy'), Patch(color='#8a8a8a', label='original feature')], fontsize=7.5, frameon=False, loc='lower right')
fig.tight_layout(); common.FIG.mkdir(parents=True, exist_ok=True); fig.savefig(common.FIG / 'importance.png', dpi=220)
print(sum(x[1] for x in d['gain_top']))
