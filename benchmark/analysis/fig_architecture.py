"""RLA-GNN architecture diagram -> figures/benchmark/rla_architecture.png"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import common
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
common.FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
fig, ax = plt.subplots(figsize=(10, 6.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.axis('off')
EDGE, ACC, ACCF, TINT = '#555555', '#1f5fbf', '#e3ecfa', '#f2f2f2'
def box(x, y, w, h, title, body=None, acc=False, fc='white', fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.8', fc=ACCF if acc else fc,
                                ec=ACC if acc else EDGE, lw=1.6 if acc else 1.0))
    if body:
        ax.text(x + w/2, y + h*0.63, title, ha='center', va='center', fontweight='bold', fontsize=fs)
        ax.text(x + w/2, y + h*0.28, body, ha='center', va='center', fontsize=7.6, color='#333333')
    else:
        ax.text(x + w/2, y + h/2, title, ha='center', va='center', fontsize=fs)
def arr(x1, y1, x2, y2, ls='-'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=9, color=EDGE, lw=1.0, linestyle=ls))
# left column
L, W, H = 6, 36, 5.6
rows = [(56, 'Node features $X$', '45,954 $\\times$ d (d = 32 or 93), quantile-normalised'),
        (48, 'Input MLP  $\\rightarrow h^{(0)}$', 'Linear d$\\rightarrow$256, BatchNorm, ReLU, dropout'),
        (40, 'RLA layer 1  $\\rightarrow h^{(1)}$', '256$\\rightarrow$256, three gated relations'),
        (32, 'RLA layer 2  $\\rightarrow h^{(2)}$', '256$\\rightarrow$256, three gated relations'),
        (24, 'Jumping knowledge', 'concatenate $h^{(0)}, h^{(1)}, h^{(2)}$ $\\rightarrow$ 768'),
        (16, 'Classifier head', '[768 $\\|$ 15 label features] $\\rightarrow$ 256 $\\rightarrow$ ReLU $\\rightarrow$ 1'),
        (8, '$\\hat p_v=\\sigma(o_v)$', 'probability that review $v$ is fake')]
for y, t, b in rows: box(L, y, W, H, t, b)
for (y1, *_), (y2, *_) in zip(rows[:-1], rows[1:]): arr(L + W/2, y1, L + W/2, y2 + H)
ax.plot([L, 2.5, 2.5], [50.8, 50.8, 26.8], color=EDGE, lw=1.0); arr(2.5, 26.8, L, 26.8)
ax.plot([L, 4.0, 4.0], [42.8, 42.8, 25.4], color=EDGE, lw=1.0); arr(4.0, 25.4, L, 25.4)
# right: relation graphs + layer detail + label features
R, RW = 50, 46
box(R, 56, RW, H, 'Three relation graphs', 'R-U-R, R-T-R, R-S-R kept separate; row-normalised $\\hat A_r$')
arr(R + RW/2, 56, R + RW/2, 52.4)
ax.add_patch(FancyBboxPatch((R, 22.5), RW, 29.9, boxstyle='round,pad=0,rounding_size=0.8', fc=TINT, ec=EDGE, lw=1.0))
ax.text(R + 1.5, 50.6, 'Inside an RLA layer (node $v$)', fontweight='bold', va='center')
cw, gap, cy = 10, 1.2, 42.5
cx = [R + 1.5 + i*(cw + gap) for i in range(4)]
labels = [('Self', '$W_0 h_v$'), ('R-U-R', '$W_1\\hat A_1 h$'), ('R-T-R', '$W_2\\hat A_2 h$'), ('R-S-R', '$W_3\\hat A_3 h$')]
for x, (t, b) in zip(cx, labels): box(x, cy, cw, 5.4, t, b, fs=9)
for i, x in enumerate(cx[1:], 1):
    box(x, 36.6, cw, 3.4, f'$\\times\\, g_{{v,{i}}}$', acc=True, fs=9)
    arr(x + cw/2, cy, x + cw/2, 40.0); arr(x + cw/2, 36.6, x + cw/2, 34.0)
arr(cx[0] + cw/2, cy, cx[0] + cw/2, 34.0)
box(R + 1.5, 30.6, 4*cw + 3*gap, 3.4, 'concatenate $\\rightarrow$ Linear 1024$\\rightarrow$256', fs=9)
arr(R + RW/2, 30.6, R + RW/2, 29.0)
box(R + 1.5, 25.6, 4*cw + 3*gap, 3.4, 'BatchNorm $\\rightarrow$ ReLU $\\rightarrow$ dropout 0.4', fs=9)
ax.text(R + 1.5, 23.6, '$g_{v,r}=\\sigma(w_r^\\top[h_v \\| W_r\\hat A_r h_v]+b_r)$: one gate per node and relation', fontsize=8, va='center', color='#333333')
ax.plot([L + W, R], [42.8, 42.8], ls='--', color=EDGE, lw=0.9); ax.plot([L + W, R], [34.8, 34.8], ls='--', color=EDGE, lw=0.9)
box(R, 16, RW, H, 'Label-aware features (15)', 'per relation, training labels only: $n^+$, $n^-$, frac, deg, has$^+$', acc=True)
arr(R, 18.8, L + W, 18.8)
ax.text(50, 3.5, 'Highlighted: components introduced by RLA-GNN.  Dashed lines: the detail panel shows one RLA layer.', ha='center', fontsize=8, color='#555555')
fig.savefig(common.FIG / 'rla_architecture.png', dpi=220, bbox_inches='tight'); print('ok')
