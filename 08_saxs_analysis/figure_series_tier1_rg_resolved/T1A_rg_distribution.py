"""
Tier 1 — Figure 4A: Rg Distribution
Plots P(Rg) for each force field with full statistics and experimental reference.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from scipy.stats import gaussian_kde, skew, kurtosis
import os
OUT = 'saxs_results'
os.makedirs(OUT, exist_ok=True)
FF_CONFIG = {'CHARMM36m': {'rg_file': 'charmm36m/rg.xvg', 'color': '#e41a1c'}, 'Amber99SB-ILDN': {'rg_file': 'amber99sb_ildn/rg.xvg', 'color': '#377eb8'}, 'Amber99SB-DISP': {'rg_file': 'amber99sb_disp/rg.xvg', 'color': '#4daf4a'}}
RG_EXP = None
STRIDE = 10

def read_rg(path, stride=10):
    rg = []
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            cols = line.split()
            if len(cols) >= 2:
                rg.append(float(cols[1]))
    rg = np.array(rg) * 10.0
    return rg[::stride]

def rg_stats(rg):
    kde = gaussian_kde(rg, bw_method='scott')
    x = np.linspace(rg.min(), rg.max(), 1000)
    mode = x[np.argmax(kde(x))]
    return {'mean': np.mean(rg), 'median': np.median(rg), 'mode': mode, 'skewness': skew(rg), 'kurtosis': kurtosis(rg), 'std': np.std(rg)}
fig, axes = plt.subplots(1, len(FF_CONFIG), figsize=(6 * len(FF_CONFIG), 5), sharey=False)
if len(FF_CONFIG) == 1:
    axes = [axes]
summary_rows = []
for ax, (ff_name, cfg) in zip(axes, FF_CONFIG.items()):
    rg = read_rg(cfg['rg_file'])
    stats = rg_stats(rg)
    c = cfg['color']
    kde = gaussian_kde(rg, bw_method='scott')
    x = np.linspace(rg.min() - 1, rg.max() + 1, 1000)
    ax.fill_between(x, kde(x), alpha=0.25, color=c)
    ax.plot(x, kde(x), color=c, lw=2.5)
    ax.axvline(stats['mode'], color=c, ls='--', lw=1.8, label=f'Mode  {stats['mode']:.1f} Å')
    ax.axvline(stats['mean'], color='black', ls='-.', lw=1.5, label=f'Mean  {stats['mean']:.1f} Å')
    ax.axvline(stats['median'], color='gray', ls=':', lw=1.5, label=f'Median {stats['median']:.1f} Å')
    if RG_EXP is not None:
        ax.axvline(RG_EXP, color='gold', ls='-', lw=2.2, label=f'Exp   {RG_EXP:.1f} Å')
    pass
    ax.set_xlabel('$R_g$ (Å)', fontsize=15)
    ax.set_ylabel('Probability density', fontsize=15)
    ax.legend(fontsize=9, framealpha=0.7)
    ax.tick_params(labelsize=11, fontsize=15)
    txt = f'Skew = {stats['skewness']:.3f}\nKurt = {stats['kurtosis']:.3f}\nσ = {stats['std']:.2f} Å'
    ax.text(0.97, 0.97, txt, transform=ax.transAxes, ha='right', va='top', fontsize=15, bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7))
    summary_rows.append([ff_name, f'{stats['mean']:.2f}', f'{stats['median']:.2f}', f'{stats['mode']:.2f}', f'{stats['skewness']:.3f}', f'{stats['kurtosis']:.3f}', f'{stats['std']:.2f}'])
for i, ax in enumerate(axes):
    ax.text(-0.13, 1.03, chr(65 + i), transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
out = os.path.join(OUT, 'T1_Fig4A_Rg_distribution.png')
plt.savefig(out, dpi=600, bbox_inches='tight')
print(f'Saved: {out}')
import csv

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

with open(os.path.join(OUT, 'T1_Fig4A_Rg_stats.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['ForceField', 'Mean_A', 'Median_A', 'Mode_A', 'Skewness', 'Kurtosis', 'Std_A'])
    w.writerows(summary_rows)
print('Saved stats CSV.')