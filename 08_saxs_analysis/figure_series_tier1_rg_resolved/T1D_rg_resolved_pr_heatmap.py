"""
Tier 1 — Figure 4D: Rg-Resolved P(r) Heatmap
For each Rg bin, computes P(r) via indirect Fourier transform (Moore method,
no GNOM needed). Plots as heatmap Rg vs r.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import lstsq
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
N_TERMS = 20
R_POINTS = 200
DMAX_FACTOR = 3.5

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

def moore_ift(q, I, dmax, n_terms=20, r_points=200):
    """
    Moore (1980) indirect Fourier transform.
    Returns r, p(r) normalized so max(p) = 1.
    """
    r = np.linspace(0, dmax, r_points)
    n_arr = np.arange(1, n_terms + 1)
    A = np.zeros((len(q), n_terms))
    for j, n in enumerate(n_arr):
        qd_pi = q * dmax / np.pi
        denom = n ** 2 - qd_pi ** 2
        safe = np.abs(denom) > 1e-06
        A[safe, j] = dmax * (-1) ** (n + 1) * np.sin(q[safe] * dmax) / (np.pi * denom[safe])
    c, _, _, _ = lstsq(A, I / I[0])
    pr = np.zeros(r_points)
    for j, n in enumerate(n_arr):
        pr += c[j] * np.sin(n * np.pi * r / dmax)
    pr = np.where(pr > 0, pr, 0.0)
    if pr.max() > 0:
        pr /= pr.max()
    return (r, pr)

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
fig, axes = plt.subplots(1, len(FF_CONFIG), figsize=(7 * len(FF_CONFIG), 5))
if len(FF_CONFIG) == 1:
    axes = [axes]
r_common = np.linspace(0, DMAX_FACTOR * RG_BINS[-1], R_POINTS)
for ax, (ff_name, cfg) in zip(axes, FF_CONFIG.items()):
    tag = ff_name.replace(' ', '_')
    hm_path = os.path.join(OUT, f'T1_Fig4B_heatmap_{tag}.npy')
    q_path = os.path.join(OUT, f'T1_Fig4B_qgrid_{tag}.npy')
    if os.path.exists(hm_path) and os.path.exists(q_path):
        print(f'[{ff_name}] Loading cached heatmap from Fig4B ...')
        heatmap = np.load(hm_path)
        q = np.load(q_path)
    else:
        print(f'[{ff_name}] Computing heatmap from scratch ...')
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
            for i in tqdm(idx, leave=False):
                d = np.loadtxt(files[i], skiprows=1)
                acc += d[:, 1]
            I_avg = acc / len(idx)
            if I_avg[0] > 0:
                I_avg /= I_avg[0]
            heatmap[b] = I_avg
    bin_centers = 0.5 * (RG_BINS[:-1] + RG_BINS[1:])
    pr_heatmap = np.full((len(bin_centers), R_POINTS), np.nan)
    for b, (rg_c, row) in enumerate(zip(bin_centers, heatmap)):
        if not np.isfinite(row).all():
            continue
        dmax = DMAX_FACTOR * rg_c
        r_local, pr = moore_ift(q, row, dmax, N_TERMS, R_POINTS)
        from scipy.interpolate import interp1d
        f = interp1d(r_local, pr, bounds_error=False, fill_value=0.0)
        pr_heatmap[b] = f(r_common)
    im = ax.pcolormesh(r_common, bin_centers, pr_heatmap, cmap='YlOrRd', shading='auto')
    plt.colorbar(im, ax=ax, label='P(r) [normalized]', fontsize=15)
    ax.set_xlabel('r (Å)', fontsize=15)
    ax.set_ylabel('$R_g$ (Å)', fontsize=15)
    pass
    ax.tick_params(labelsize=11, fontsize=15)
    np.save(os.path.join(OUT, f'T1_Fig4D_pr_{tag}.npy'), pr_heatmap)
for i, ax in enumerate(axes):
    ax.text(-0.13, 1.03, chr(65 + i), transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
out = os.path.join(OUT, 'T1_Fig4D_Rg_Pr_heatmap.png')
plt.savefig(out, dpi=600, bbox_inches='tight')
print(f'Saved: {out}')