"""
Tier 1 — Figure 4C: Rg-Resolved Kratky Heatmap
Plots (qRg)^2 * I(q)/I(0) as a heatmap over Rg bins.
Loads pre-computed heatmaps from Fig4B if available, else re-reads from disk.
"""
import numpy as np
import matplotlib.pyplot as plt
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
    return sorted(glob.glob(os.path.join(saxs_dir, 'frame*.int')), key=lambda x: int(x.split('frame')[1].split('.int')[0]))
fig, axes = plt.subplots(1, len(FF_CONFIG), figsize=(7 * len(FF_CONFIG), 5))
if len(FF_CONFIG) == 1:
    axes = [axes]
for ax, (ff_name, cfg) in zip(axes, FF_CONFIG.items()):
    tag = ff_name.replace(' ', '_')
    hm_path = os.path.join(OUT, f'T1_Fig4B_heatmap_{tag}.npy')
    q_path = os.path.join(OUT, f'T1_Fig4B_qgrid_{tag}.npy')
    if os.path.exists(hm_path) and os.path.exists(q_path):
        print(f'[{ff_name}] Loading cached heatmap from Fig4B ...')
        heatmap = np.load(hm_path)
        q = np.load(q_path)
    else:
        print(f'[{ff_name}] No cache found — computing from scratch ...')
        rg_all = read_rg(cfg['rg_file'])
        rg = rg_all[::STRIDE]
        files = load_saxs_files(cfg['saxs_dir'])
        assert len(files) == len(rg)
        q = np.loadtxt(files[0], skiprows=1)[:, 0]
        nq = len(q)
        heatmap = np.full((len(RG_BINS) - 1, nq), np.nan)
        for b, (lo, hi) in enumerate(zip(RG_BINS[:-1], RG_BINS[1:])):
            idx = np.where((rg >= lo) & (rg < hi))[0]
            if len(idx) == 0:
                continue
            acc = np.zeros(nq)
            for i in tqdm(idx, desc=f'bin {lo:.0f}–{hi:.0f}', leave=False):
                d = np.loadtxt(files[i], skiprows=1)
                acc += d[:, 1]
            I_avg = acc / len(idx)
            if I_avg[0] > 0:
                I_avg /= I_avg[0]
            heatmap[b] = I_avg
    bin_centers = 0.5 * (RG_BINS[:-1] + RG_BINS[1:])
    kratky = np.full_like(heatmap, np.nan)
    for b, rg_c in enumerate(bin_centers):
        row = heatmap[b]
        valid = np.isfinite(row) & (row > 0)
        if valid.any():
            kratky[b, valid] = (q[valid] * rg_c) ** 2 * row[valid]
    qRg_grid = q[np.newaxis, :] * bin_centers[:, np.newaxis]
    im = ax.pcolormesh(q, bin_centers, kratky, cmap='viridis', shading='auto', vmin=np.nanpercentile(kratky, 2), vmax=np.nanpercentile(kratky, 98))
    plt.colorbar(im, ax=ax, label='$(qR_g)^2\\ I(q)/I(0)$', fontsize=15)
    ax.set_xlabel('q (Å$^{-1}$)', fontsize=15)
    ax.set_ylabel('$R_g$ (Å)', fontsize=15)
    pass
    ax.tick_params(labelsize=11, fontsize=15)
    np.save(os.path.join(OUT, f'T1_Fig4C_kratky_{tag}.npy'), kratky)
for i, ax in enumerate(axes):
    ax.text(-0.13, 1.03, chr(65 + i), transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
out = os.path.join(OUT, 'T1_Fig4C_Rg_Kratky_heatmap.png')
plt.savefig(out, dpi=600, bbox_inches='tight')
print(f'Saved: {out}')