"""Plot Chamfer distance against the marching-cubes density threshold for each model.

Reads the table written by eval_cd.py for meshes named sweep/<model>_N<grid>_s<threshold>_largest.ply.

Usage: python plot_threshold_sweep.py results_cd/lego_threshold_sweep.txt figures/chamfer_vs_threshold.png
"""
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = {
    'nerf_orig': ('NeRF, clean images', '#555555', 'o'),
    'nerf_all': ('NeRF, corrupted images', '#b5121b', 's'),
    'nerfw_all': ('NeRF-W, corrupted images', '#1f4e9c', '^'),
    'nerfa_all': ('NeRF-A, corrupted images', '#d98c1f', 'D'),
    'nerfu_all': ('NeRF-U, corrupted images', '#2e8b57', 'v'),
}

src, out = sys.argv[1], sys.argv[2]
data = defaultdict(list)
for line in open(src):
    m = re.match(r'\s*(?:meshes/)?sweep/(\w+?)_N\d+_s([\d.]+)_largest\.ply\s+\S+\s+\S+\s+(\S+)', line)
    if m:
        data[m.group(1)].append((float(m.group(2)), float(m.group(3)) * 1e3))

YMAX = 36.0    # values above this are drawn at the top edge and labelled with their number:
               # there the largest connected component is only a fragment of the model
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
n_offscale = defaultdict(int)   # off-scale labels already placed at each threshold, to stack them
for name, pts in data.items():
    pts.sort()
    label, color, marker = LABELS.get(name, (name, None, 'o'))
    line, = ax.plot([p[0] for p in pts], [min(p[1], YMAX) for p in pts], marker=marker, color=color,
                    label=label, lw=1.8, ms=5)
    for t, c in pts:
        if c > YMAX:
            ax.annotate(f'{c:.0f}', (t, YMAX), textcoords='offset points',
                        xytext=(0, -14 - 11 * n_offscale[t]),
                        ha='center', fontsize=8, color=line.get_color(), zorder=5,
                        bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.85))
            n_offscale[t] += 1
    print(name, ' '.join(f'{t:g}:{c:.2f}' for t, c in pts))
ax.set_ylim(0, YMAX * 1.03)
ax.set_xlabel('Marching-cubes density threshold')
ax.set_ylabel(r'Chamfer distance to ground truth ($\times 10^{-3}$)')
ax.set_title('Lego: mesh error against the density threshold (lower is better)', fontsize=10.5)
ax.grid(alpha=0.3)
# legend below the axes, where it cannot cover a line
ax.legend(frameon=False, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.14),
          ncol=3 if len(data) > 3 else len(data))
fig.tight_layout()
fig.savefig(out, bbox_inches='tight')
print('wrote', out)
