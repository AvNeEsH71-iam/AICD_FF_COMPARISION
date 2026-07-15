"""
Conformational Ensemble of AICD
ACS publication-quality figure
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict
matplotlib.rcParams.update({'font.family': 'Arial', 'font.size': 15, 'axes.labelsize': 15, 'axes.titlesize': 15, 'axes.linewidth': 0.8, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.major.size': 3.5, 'ytick.major.size': 3.5, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'xtick.minor.size': 2.0, 'ytick.minor.size': 2.0, 'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'xtick.minor.visible': True, 'ytick.minor.visible': True, 'legend.frameon': False, 'legend.fontsize': 15, 'legend.handlelength': 1.5, 'legend.handleheight': 0.8, 'legend.labelspacing': 0.35, 'legend.columnspacing': 0.8, 'figure.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42})
DSSP_CLASSES = {'Alpha Helices': 'H', 'Beta Bridges': 'B', 'Beta Strands': 'E', '3₁₀ Helices': 'G', 'π Helices': 'I', 'Turns': 'T', 'Bends': 'S', 'PP Helices': 'P', 'Loops / IRO': '~'}
STACK_ORDER = ['Loops / IRO', 'Bends', 'Turns', 'PP Helices', 'π Helices', '3₁₀ Helices', 'Beta Strands', 'Beta Bridges', 'Alpha Helices']
COLORS = {'Loops / IRO': '#AAAAAA', 'Bends': '#E69F00', 'Turns': '#56B4E9', 'PP Helices': '#009E73', 'π Helices': '#F0E442', '3₁₀ Helices': '#0072B2', 'Beta Strands': '#D55E00', 'Beta Bridges': '#CC79A7', 'Alpha Helices': '#222222'}
with open('dssp.dat') as fh:
    dssp_lines = [ln.strip() for ln in fh if ln.strip()]
n_frames = len(dssp_lines)
n_res = len(dssp_lines[0])
print(f'Frames   : {n_frames}')
print(f'Residues : {n_res}')
residue_prob = {}
for label, code in DSSP_CLASSES.items():
    residue_prob[label] = np.array([100.0 * sum((ln[r] == code for ln in dssp_lines)) / n_frames for r in range(n_res)])
rg = []
with open('rg.xvg') as fh:
    for ln in fh:
        if ln.startswith(('#', '@')):
            continue
        rg.append(float(ln.split()[1]))
rg_ang = np.array(rg) * 10.0
print(f'Rg range (Å): {rg_ang.min():.2f} – {rg_ang.max():.2f}')
n = min(len(rg_ang), n_frames)
rg_ang = rg_ang[:n]
dssp_lines = dssp_lines[:n]
bins = np.arange(9, 25, 1)
bin_centers = 0.5 * (bins[:-1] + bins[1:])
composition = defaultdict(list)
for lo, hi in zip(bins[:-1], bins[1:]):
    idx = np.where((rg_ang >= lo) & (rg_ang < hi))[0]
    if idx.size == 0:
        for cls in STACK_ORDER:
            composition[cls].append(0.0)
        continue
    total = idx.size * n_res
    for cls in STACK_ORDER:
        code = DSSP_CLASSES[cls]
        count = sum((dssp_lines[f].count(code) for f in idx))
        composition[cls].append(100.0 * count / total)
FIG_W = 9.0
FIG_H = 5.6
fig = plt.figure(figsize=(FIG_W, FIG_H))
gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1], top=0.91, bottom=0.1, left=0.09, right=0.76, hspace=0.38)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])
residues = np.arange(1, n_res + 1)
for cls in STACK_ORDER:
    ax1.plot(residues, residue_prob[cls], lw=1.4, color=COLORS[cls], label=cls, solid_capstyle='round')
ax1.set_xlim(1, n_res)
ax1.set_ylim(0, 100)
ax1.set_xlabel('Residue Number', labelpad=3, fontsize=15)
ax1.set_ylabel('Secondary Structure\nProbability (%)', labelpad=4, fontsize=15)
ax1.text(-0.155, 1.04, '(A)', transform=ax1.transAxes, fontsize=15, fontweight='bold', va='top')
bottom = np.zeros(len(bin_centers))
for cls in STACK_ORDER:
    vals = np.array(composition[cls])
    ax2.bar(bin_centers, vals, bottom=bottom, width=0.82, color=COLORS[cls], label=cls, linewidth=0)
    bottom += vals
ax2.set_xlim(8.5, 24.5)
ax2.set_ylim(0, 100)
ax2.set_xlabel('Radius of Gyration (Å)', labelpad=3, fontsize=15)
ax2.set_ylabel('Composition (%)', labelpad=4, fontsize=15)
ax2.text(-0.155, 1.04, '(B)', transform=ax2.transAxes, fontsize=15, fontweight='bold', va='top')
from matplotlib.lines import Line2D
legend_handles = [Line2D([0], [0], color=COLORS[cls], lw=2.0, label=cls) for cls in reversed(STACK_ORDER)]
fig.legend(handles=legend_handles, loc='center left', bbox_to_anchor=(0.785, 0.5), ncol=1, fontsize=15, title='Secondary Structure', title_fontsize=8.5, frameon=True, fancybox=False, edgecolor='#CCCCCC', facecolor='white', handlelength=1.6, handleheight=1.0, labelspacing=0.45, borderpad=0.6)
pass
for fmt in ('png', 'pdf'):
    fig.savefig(f'conformational_ensemble_AICD.{fmt}', dpi=600 if fmt == 'png' else None, bbox_inches='tight')
    print(f'Saved → conformational_ensemble_AICD.{fmt}')
plt.show()