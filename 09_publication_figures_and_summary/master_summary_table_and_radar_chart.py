"""
Script 09 — Master Summary Table + Publication Comparison Figure
=================================================================
Reads all .xvg files directly to generate:
  1. The master statistics table (for LaTeX)
  2. A single publication-quality 6-panel comparison figure
  3. A radar/spider chart of all metrics

Run from:  /media/avneesh_singh/LaCie/Avneesh/
Output:    ./output_analysis/09_summary/
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import gaussian_kde
import os
OUTDIR = os.path.join('.', 'output_analysis', '09_summary')
os.makedirs(OUTDIR, exist_ok=True)
COLORS = {'ILDN': '#E63946', 'DISP': '#457B9D', 'CHARMM36m': '#2A9D8F'}
LABELS = {'ILDN': 'Amber99SB-ILDN', 'DISP': 'Amber99SB-DISP', 'CHARMM36m': 'CHARMM36m'}

def read_xvg(path, col=1):
    t, v = ([], [])
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            cols = line.split()
            if len(cols) > col:
                try:
                    t.append(float(cols[0]) / 1000.0)
                    v.append(float(cols[col]))
                except ValueError:
                    pass
    return (np.array(t), np.array(v))
FF_XVG = {'ILDN': {'rg': 'Amber99SB-ILDN/rg.xvg', 'ree': 'Amber99SB-ILDN/ree.xvg', 'rmsd': 'Amber99SB-ILDN/plots/rmsd.xvg', 'rmsf': 'Amber99SB-ILDN/plots/rmsf.xvg', 'sasa': 'Amber99SB-ILDN/plots/sasa.xvg'}, 'DISP': {'rg': 'Amber99-DISP/rg.xvg', 'ree': 'Amber99-DISP/ree.xvg', 'rmsd': 'Amber99-DISP/plots/rmsd.xvg', 'rmsf': 'Amber99-DISP/plots/rmsf.xvg', 'sasa': 'Amber99-DISP/plots/sasa.xvg'}, 'CHARMM36m': {'rg': 'Charmm36/rg.xvg', 'ree': 'Charmm36/ree.xvg', 'rmsd': 'Charmm36/Analysis/combined/rmsd.xvg', 'rmsf': 'Charmm36/Analysis/combined/rmsf.xvg', 'sasa': 'Charmm36/Analysis/combined/sasa.xvg'}}
data = {name: {} for name in FF_XVG}
for name, paths in FF_XVG.items():
    for key, path in paths.items():
        if os.path.exists(path):
            t, v = read_xvg(path)
            data[name][key] = v
            print(f'  {name:12s} {key:5s}: {len(v)} frames  mean={v.mean():.4f}  std={v.std():.4f}')
        else:
            print(f'  WARNING: {path} not found')
METRICS = ['rg', 'ree', 'rmsd', 'rmsf', 'sasa']
UNITS = {'rg': 'nm', 'ree': 'nm', 'rmsd': 'nm', 'rmsf': 'nm', 'sasa': 'nm²'}
lines = []
lines.append('\\begin{table}[H]')
lines.append('  \\centering')
lines.append('  \\caption{Ensemble-averaged structural parameters for AICD simulated with three force fields and TIP4P water.}')
lines.append('  \\label{tab:summary}')
lines.append('  \\begin{tabular}{lcccc}')
lines.append('    \\toprule')
lines.append('    Parameter & Unit & Amber99SB-ILDN & Amber99SB-DISP & CHARMM36m \\\\')
lines.append('    \\midrule')
metric_labels = {'rg': '$\\langle R_g \\rangle$', 'ree': '$\\langle R_{ee} \\rangle$', 'rmsd': '$\\langle \\mathrm{RMSD} \\rangle$', 'rmsf': 'Mean RMSF', 'sasa': '$\\langle \\mathrm{SASA} \\rangle$'}
for m in METRICS:
    vals = []
    for name in ['ILDN', 'DISP', 'CHARMM36m']:
        if m in data[name] and len(data[name][m]) > 0:
            v = data[name][m]
            vals.append(f'${v.mean():.3f} \\pm {v.std():.3f}$')
        else:
            vals.append('---')
    lines.append(f'    {metric_labels[m]} & {UNITS[m]} & {vals[0]} & {vals[1]} & {vals[2]} \\\\')
lines.append('    \\bottomrule')
lines.append('  \\end{tabular}')
lines.append('\\end{table}')
latex_table = '\n'.join(lines)
with open(os.path.join(OUTDIR, 'summary_table.tex'), 'w') as f:
    f.write(latex_table)
print('\nSaved summary_table.tex  — paste directly into your LaTeX paper')
print(latex_table)
fig = plt.figure(figsize=(14, 10))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
panel_keys = ['rg', 'ree', 'rmsd', 'rmsf', 'sasa']
xlabels = {'rg': '$R_g$ (nm)', 'ree': '$R_{ee}$ (nm)', 'rmsd': 'RMSD (nm)', 'rmsf': 'RMSF (nm)', 'sasa': 'SASA (nm²)'}
titles = {'rg': 'Radius of Gyration $R_g$', 'ree': 'End-to-End Distance $R_{ee}$', 'rmsd': 'Backbone RMSD', 'rmsf': 'Per-Residue RMSF', 'sasa': 'Solvent-Accessible Surface Area'}
axes = [fig.add_subplot(gs[i // 3, i % 3]) for i in range(5)]
for ax, key in zip(axes, panel_keys):
    for name in ['ILDN', 'DISP', 'CHARMM36m']:
        if key not in data[name] or len(data[name][key]) == 0:
            continue
        arr = data[name][key]
        c = COLORS[name]
        if key == 'rmsf':
            ax.plot(arr, color=c, lw=1.8, label=LABELS[name], alpha=0.85)
        else:
            kde = gaussian_kde(arr, bw_method=0.15)
            xs = np.linspace(arr.min() - arr.std() * 0.5, arr.max() + arr.std() * 0.5, 400)
            ax.plot(xs, kde(xs), color=c, lw=2.2, label=LABELS[name])
            ax.axvline(arr.mean(), color=c, ls='--', lw=1, alpha=0.7)
    ax.set_xlabel(xlabels[key], fontsize=15)
    ax.set_ylabel('Prob. density' if key != 'rmsf' else 'RMSF (nm)', fontsize=15)
    pass
    ax.legend(fontsize=9)
ax6 = fig.add_subplot(gs[1, 2])
from matplotlib.patches import Ellipse

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

for name in ['ILDN', 'DISP', 'CHARMM36m']:
    rg = data[name].get('rg', np.array([]))
    ree = data[name].get('ree', np.array([]))
    if len(rg) == 0 or len(ree) == 0:
        continue
    n = min(len(rg), len(ree))
    ax6.scatter(rg[:n], ree[:n], s=0.5, alpha=0.1, color=COLORS[name])
    ellipse = Ellipse(xy=(rg.mean(), ree.mean()), width=2 * rg.std(), height=2 * ree.std(), edgecolor=COLORS[name], fc='none', lw=2, label=LABELS[name])
    ax6.add_patch(ellipse)
ax6.autoscale()
ax6.set_xlabel('$R_g$ (nm)', fontsize=15)
ax6.set_ylabel('$R_{ee}$ (nm)', fontsize=15)
pass
ax6.legend(fontsize=9)
pass
plt.savefig(os.path.join(OUTDIR, 'publication_6panel.png'), dpi=300, bbox_inches='tight')
plt.close()
print('Saved publication_6panel.png  ← KEY figure for paper')
metric_means = {}
for m in ['rg', 'ree', 'rmsd', 'sasa']:
    vals = {}
    for name in ['ILDN', 'DISP', 'CHARMM36m']:
        if m in data[name] and len(data[name][m]) > 0:
            vals[name] = data[name][m].mean()
    if vals:
        metric_means[m] = vals
if len(metric_means) >= 3:
    categories = list(metric_means.keys())
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for name in ['ILDN', 'DISP', 'CHARMM36m']:
        raw = [metric_means[m].get(name, np.nan) for m in categories]
        all_vals = [[v for v in metric_means[m].values()] for m in categories]
        norms = [(v - min(a)) / (max(a) - min(a) + 1e-10) for v, a in zip(raw, all_vals)]
        norms += norms[:1]
        ax.plot(angles, norms, 'o-', lw=2, color=COLORS[name], label=LABELS[name])
        ax.fill(angles, norms, alpha=0.1, color=COLORS[name])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([xlabels.get(c, c) for c in categories], fontsize=12)
    pass
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'radar_chart.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('Saved radar_chart.png')
print('\nAll summary outputs in:', OUTDIR)