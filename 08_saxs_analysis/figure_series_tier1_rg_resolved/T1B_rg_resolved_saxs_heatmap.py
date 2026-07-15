"""
Tier 1 — Figure 4B: Rg-Resolved SAXS Heatmap
For each 1 Å Rg bin, averages SAXS profiles and plots as a 2D heatmap (Rg vs q).
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import glob
from tqdm import tqdm
import os

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUT = 'saxs_results'
os.makedirs(OUT, exist_ok=True)
FF_CONFIG = {'CHARMM36m': {'rg_file': 'charmm36m/rg.xvg', 'saxs_dir': 'charmm36m/crysol_outputs'}, 'Amber99SB-ILDN': {'rg_file': 'amber99sb_ildn/rg.xvg', 'saxs_dir': 'amber99sb_ildn/crysol_outputs'}, 'Amber99SB-DISP': {'rg_file': 'amber99sb_disp/rg.xvg', 'saxs_dir': 'amber99sb_disp/crysol_outputs'}}
RG_BINS = np.arange(10, 32, 1)
STRIDE = 10
NORMALIZE = True

def read_rg(path, stride=10):
    rg = []
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            cols = line.split()
            if len(cols) >= 2:
                rg.append(float(cols[1]))
    return np.array(rg) * 10.0

def load_saxs_files(saxs_dir):
    files = sorted(glob.glob(os.path.join(saxs_dir, 'frame*.int')), key=lambda x: int(x.split('frame')[1].split('.int')[0]))
    return files

def read_q_grid(path):
    d = np.loadtxt(path, skiprows=1)
    return d[:, 0]
fig, axes = plt.subplots(1, len(FF_CONFIG), figsize=(7 * len(FF_CONFIG), 5))
if len(FF_CONFIG) == 1:
    axes = [axes]
for ax, (ff_name, cfg) in zip(axes, FF_CONFIG.items()):
    rg_all = read_rg(cfg['rg_file'])
    rg = rg_all[::STRIDE]
    files = load_saxs_files(cfg['saxs_dir'])
    assert len(files) == len(rg), f'{ff_name}: SAXS files ({len(files)}) ≠ Rg values ({len(rg)})'
    q = read_q_grid(files[0])
    nq = len(q)
    heatmap = np.full((len(RG_BINS) - 1, nq), np.nan)
    pop_counts = []
    for b, (lo, hi) in enumerate(zip(RG_BINS[:-1], RG_BINS[1:])):
        idx = np.where((rg >= lo) & (rg < hi))[0]
        pop_counts.append(len(idx))
        if len(idx) == 0:
            continue
        acc = np.zeros(nq)
        for i in tqdm(idx, desc=f'{ff_name} bin {lo:.0f}-{hi:.0f} Å', leave=False):
            d = np.loadtxt(files[i], skiprows=1)
            acc += d[:, 1]
        I_avg = acc / len(idx)
        if NORMALIZE and I_avg[0] > 0:
            I_avg /= I_avg[0]
        heatmap[b] = I_avg
    hm_plot = np.log10(np.where(heatmap > 0, heatmap, np.nan))
    bin_centers = 0.5 * (RG_BINS[:-1] + RG_BINS[1:])
    im = ax.pcolormesh(q, bin_centers, hm_plot, cmap='RdYlBu_r', shading='auto')
    plt.colorbar(im, ax=ax, label='$\\log_{10}[I(q)/I(0)]$', fontsize=15)
    ax.set_xlabel('q (Å$^{-1}$)', fontsize=15)
    ax.set_ylabel('$R_g$ (Å)', fontsize=15)
    pass
    ax.tick_params(labelsize=11, fontsize=15)
    np.save(os.path.join(OUT, f'T1_Fig4B_heatmap_{ff_name.replace(' ', '_')}.npy'), heatmap)
    np.save(os.path.join(OUT, f'T1_Fig4B_qgrid_{ff_name.replace(' ', '_')}.npy'), q)
for i, ax in enumerate(axes):
    ax.text(-0.13, 1.03, chr(65 + i), transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
out = os.path.join(OUT, 'T1_Fig4B_Rg_SAXS_heatmap.png')
plt.savefig(out, dpi=600, bbox_inches='tight')
print(f'Saved: {out}')