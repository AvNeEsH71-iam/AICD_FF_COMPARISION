"""
Tier 3 — Supplementary Figures S1–S8

S1: Pearson correlation  corr(Rg, I(q))  vs q
S2: Mutual Information   MI(Rg, I(q))    vs q
S3: SAXS sensitivity heatmap  ΔI(q, Rg) = I(q,Rg) - I_ensemble(q)
S4: PCA on SAXS curves (coloured by Rg)
S5: UMAP of SAXS ensemble
S6: dI/dRg vs q (linear sensitivity)
S7: Shannon entropy of P(Rg) per force field
S8: Representative conformations SAXS + P(r) per Rg target

All outputs saved to saxs_results/
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import glob
from tqdm import tqdm
import os
import warnings
warnings.filterwarnings('ignore')
OUT = 'saxs_results'
os.makedirs(OUT, exist_ok=True)
FF_CONFIG = {'CHARMM36m': {'rg_file': 'charmm36m/rg.xvg', 'saxs_dir': 'charmm36m/crysol_outputs', 'color': '#e41a1c'}, 'Amber99SB-ILDN': {'rg_file': 'amber99sb_ildn/rg.xvg', 'saxs_dir': 'amber99sb_ildn/crysol_outputs', 'color': '#377eb8'}, 'Amber99SB-DISP': {'rg_file': 'amber99sb_disp/rg.xvg', 'saxs_dir': 'amber99sb_disp/crysol_outputs', 'color': '#4daf4a'}}
RG_BINS = np.arange(10, 32, 1)
STRIDE = 10
RG_TARGETS_S8 = [12, 14, 16, 18, 20, 22, 24, 26, 28, 30]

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

def load_all_profiles(files, q_ref, max_frames=None):
    """Returns array (N_frames, N_q) of I(q)/I(0)."""
    if max_frames:
        files = files[:max_frames]
    mat = []
    for f in tqdm(files, desc='Loading SAXS', leave=False):
        d = np.loadtxt(f, skiprows=1)
        I = d[:, 1]
        if I[0] > 0:
            I /= I[0]
        mat.append(I)
    return np.array(mat)

def mutual_information_1d(x, y, bins=20):
    """Discretized MI between two 1D arrays."""
    c_xy = np.histogram2d(x, y, bins=bins)[0]
    c_xy += 1e-10
    c_xy /= c_xy.sum()
    c_x = c_xy.sum(axis=1, keepdims=True)
    c_y = c_xy.sum(axis=0, keepdims=True)
    return np.sum(c_xy * np.log(c_xy / (c_x * c_y)))

def moore_ift_simple(q, I, dmax, n_terms=15, r_points=150):
    from scipy.linalg import lstsq
    r = np.linspace(0, dmax, r_points)
    A = np.zeros((len(q), n_terms))
    for j in range(n_terms):
        n = j + 1
        qd_pi = q * dmax / np.pi
        denom = n ** 2 - qd_pi ** 2
        safe = np.abs(denom) > 1e-06
        A[safe, j] = dmax * (-1) ** (n + 1) * np.sin(q[safe] * dmax) / (np.pi * denom[safe])
    c, _, _, _ = lstsq(A, I / I[0])
    pr = sum((c[j] * np.sin((j + 1) * np.pi * r / dmax) for j in range(n_terms)))
    pr = np.where(pr > 0, pr, 0.0)
    if pr.max() > 0:
        pr /= pr.max()
    return (r, pr)
ff_data = {}
for ff_name, cfg in FF_CONFIG.items():
    tag = ff_name.replace(' ', '_')
    hm_path = os.path.join(OUT, f'T1_Fig4B_heatmap_{tag}.npy')
    q_path = os.path.join(OUT, f'T1_Fig4B_qgrid_{tag}.npy')
    rg = read_rg(cfg['rg_file'])[::STRIDE]
    files = load_saxs_files(cfg['saxs_dir'])
    assert len(files) == len(rg), f'{ff_name}: mismatch {len(files)} vs {len(rg)}'
    q = np.loadtxt(files[0], skiprows=1)[:, 0]
    if os.path.exists(hm_path) and os.path.exists(q_path):
        heatmap = np.load(hm_path)
    else:
        nq = len(q)
        n_bins = len(RG_BINS) - 1
        heatmap = np.full((n_bins, nq), np.nan)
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
    ff_data[ff_name] = {'rg': rg, 'q': q, 'files': files, 'heatmap': heatmap, 'color': cfg['color']}
print('S1: Pearson correlation map ...')
fig, axes = plt.subplots(1, len(FF_CONFIG), figsize=(7 * len(FF_CONFIG), 4))
if len(FF_CONFIG) == 1:
    axes = [axes]
for ax, (ff_name, dat) in zip(axes, ff_data.items()):
    I_mat = load_all_profiles(dat['files'], dat['q'])
    corr = np.array([np.corrcoef(dat['rg'][:len(I_mat)], I_mat[:, j])[0, 1] for j in range(len(dat['q']))])
    ax.plot(dat['q'], corr, lw=2, color=dat['color'])
    ax.axhline(0, color='black', lw=0.8, ls='--')
    ax.set_xlabel('q (Å$^{-1}$)', fontsize=15)
    ax.set_ylabel('Pearson $r(R_g,\\, I(q))$', fontsize=15)
    pass
    ax.set_ylim(-1, 1)
    ax.tick_params(labelsize=10, fontsize=15)
for i, ax in enumerate(axes):
    ax.text(-0.12, 1.03, chr(65 + i), transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'T3_S1_correlation_map.png'), dpi=600, bbox_inches='tight')
plt.close()
print('  → Saved S1')
print('S2: Mutual Information ...')
fig, axes = plt.subplots(1, len(FF_CONFIG), figsize=(7 * len(FF_CONFIG), 4))
if len(FF_CONFIG) == 1:
    axes = [axes]
for ax, (ff_name, dat) in zip(axes, ff_data.items()):
    I_mat = load_all_profiles(dat['files'], dat['q'])
    rg_s = dat['rg'][:len(I_mat)]
    mi = np.array([mutual_information_1d(rg_s, I_mat[:, j]) for j in tqdm(range(len(dat['q'])), desc=ff_name, leave=False)])
    ax.plot(dat['q'], mi, lw=2, color=dat['color'])
    ax.set_xlabel('q (Å$^{-1}$)', fontsize=15)
    ax.set_ylabel('MI($R_g$, $I(q)$) (nats)', fontsize=15)
    pass
    ax.tick_params(labelsize=10, fontsize=15)
for i, ax in enumerate(axes):
    ax.text(-0.12, 1.03, chr(65 + i), transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'T3_S2_mutual_information.png'), dpi=600, bbox_inches='tight')
plt.close()
print('  → Saved S2')
print('S3: SAXS sensitivity heatmap ...')
fig, axes = plt.subplots(1, len(FF_CONFIG), figsize=(7 * len(FF_CONFIG), 5))
if len(FF_CONFIG) == 1:
    axes = [axes]
bin_centers = 0.5 * (RG_BINS[:-1] + RG_BINS[1:])
for ax, (ff_name, dat) in zip(axes, ff_data.items()):
    hm = dat['heatmap']
    rg = dat['rg']
    pop = np.array([np.sum((rg >= lo) & (rg < hi)) for lo, hi in zip(RG_BINS[:-1], RG_BINS[1:])], dtype=float)
    pop /= pop.sum()
    I_ens = np.nansum(hm * pop[:, None], axis=0)
    delta = hm - I_ens[None, :]
    vmax = np.nanpercentile(np.abs(delta), 95)
    im = ax.pcolormesh(dat['q'], bin_centers, delta, cmap='RdBu_r', shading='auto', vmin=-vmax, vmax=vmax)
    plt.colorbar(im, ax=ax, label='$\\Delta I(q, R_g)$', fontsize=15)
    ax.set_xlabel('q (Å$^{-1}$)', fontsize=15)
    ax.set_ylabel('$R_g$ (Å)', fontsize=15)
    pass
    ax.tick_params(labelsize=10, fontsize=15)
for i, ax in enumerate(axes):
    ax.text(-0.12, 1.03, chr(65 + i), transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'T3_S3_SAXS_sensitivity_heatmap.png'), dpi=600, bbox_inches='tight')
plt.close()
print('  → Saved S3')
print('S4: PCA on SAXS curves ...')
from sklearn.decomposition import PCA

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

fig, axes = plt.subplots(1, len(FF_CONFIG), figsize=(6 * len(FF_CONFIG), 5))
if len(FF_CONFIG) == 1:
    axes = [axes]
for ax, (ff_name, dat) in zip(axes, ff_data.items()):
    I_mat = load_all_profiles(dat['files'], dat['q'])
    rg_s = dat['rg'][:len(I_mat)]
    I_mat_clean = np.nan_to_num(I_mat)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(I_mat_clean)
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=rg_s, cmap='plasma', alpha=0.3, s=8, rasterized=True)
    plt.colorbar(sc, ax=ax, label='$R_g$ (Å)', fontsize=15)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)', fontsize=15)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)', fontsize=15)
    pass
    ax.tick_params(labelsize=10, fontsize=15)
for i, ax in enumerate(axes):
    ax.text(-0.12, 1.03, chr(65 + i), transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'T3_S4_PCA_SAXS.png'), dpi=600, bbox_inches='tight')
plt.close()
print('  → Saved S4')
print('S5: UMAP ...')
try:
    import umap
    HAS_UMAP = True
except ImportError:
    print('  ⚠  umap-learn not installed — skipping S5. Run: pip install umap-learn')
    HAS_UMAP = False
if HAS_UMAP:
    fig, axes = plt.subplots(1, len(FF_CONFIG), figsize=(6 * len(FF_CONFIG), 5))
    if len(FF_CONFIG) == 1:
        axes = [axes]
    for ax, (ff_name, dat) in zip(axes, ff_data.items()):
        I_mat = load_all_profiles(dat['files'], dat['q'])
        rg_s = dat['rg'][:len(I_mat)]
        I_mat_clean = np.nan_to_num(I_mat)
        reducer = umap.UMAP(n_components=2, random_state=42, n_jobs=1)
        emb = reducer.fit_transform(I_mat_clean)
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=rg_s, cmap='plasma', alpha=0.3, s=8, rasterized=True)
        plt.colorbar(sc, ax=ax, label='$R_g$ (Å)', fontsize=15)
        ax.set_xlabel('UMAP 1', fontsize=15)
        ax.set_ylabel('UMAP 2', fontsize=15)
        pass
        ax.tick_params(labelsize=10, fontsize=15)
    for i, ax in enumerate(axes):
        ax.text(-0.12, 1.03, chr(65 + i), transform=ax.transAxes, fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'T3_S5_UMAP_SAXS.png'), dpi=600, bbox_inches='tight')
    plt.close()
    print('  → Saved S5')
print('S6: dI/dRg sensitivity ...')
fig, ax = plt.subplots(figsize=(8, 4))
for ff_name, dat in ff_data.items():
    I_mat = load_all_profiles(dat['files'], dat['q'])
    rg_s = dat['rg'][:len(I_mat)]
    slopes = np.array([np.polyfit(rg_s, I_mat[:, j], 1)[0] for j in range(I_mat.shape[1])])
    ax.plot(dat['q'], slopes, lw=2, color=dat['color'], label=ff_name)
ax.axhline(0, color='black', lw=0.8, ls='--')
ax.set_xlabel('q (Å$^{-1}$)', fontsize=15)
ax.set_ylabel('$dI/dR_g$ (Å$^{-1}$)', fontsize=15)
pass
ax.legend(fontsize=9)
ax.tick_params(labelsize=11, fontsize=15)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'T3_S6_dI_dRg_sensitivity.png'), dpi=600, bbox_inches='tight')
plt.close()
print('  → Saved S6')
print('S7: Shannon entropy ...')
ff_names_list = list(ff_data.keys())
entropies = []
for ff_name, dat in ff_data.items():
    rg = dat['rg']
    pop = np.array([np.sum((rg >= lo) & (rg < hi)) for lo, hi in zip(RG_BINS[:-1], RG_BINS[1:])], dtype=float)
    pop /= pop.sum()
    p = pop[pop > 0]
    S = -np.sum(p * np.log(p))
    entropies.append(S)
    print(f'  {ff_name}: S = {S:.4f} nats')
fig, ax = plt.subplots(figsize=(6, 4))
colors_list = [ff_data[n]['color'] for n in ff_names_list]
bars = ax.bar(ff_names_list, entropies, color=colors_list, edgecolor='black', width=0.5)
for bar, val in zip(bars, entropies):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f'{val:.3f}', ha='center', va='bottom', fontsize=15)
ax.set_ylabel('Shannon Entropy (nats)', fontsize=15)
pass
ax.tick_params(labelsize=11, fontsize=15)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'T3_S7_Shannon_entropy.png'), dpi=600, bbox_inches='tight')
plt.close()
print('  → Saved S7')
print('S8: Representative structure atlas ...')
for ff_name, dat in ff_data.items():
    tag = ff_name.replace(' ', '_')
    rg = dat['rg']
    files = dat['files']
    q = dat['q']
    n_t = len(RG_TARGETS_S8)
    n_cols = 5
    n_rows = (n_t + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows * 2, n_cols, figsize=(4 * n_cols, 3 * n_rows * 2))
    axes = axes.reshape(n_rows * 2, n_cols)
    pass
    for ti, rg_target in enumerate(RG_TARGETS_S8):
        row_saxs = ti // n_cols * 2
        row_pr = row_saxs + 1
        col = ti % n_cols
        ax_saxs = axes[row_saxs, col]
        ax_pr = axes[row_pr, col]
        idx = np.argmin(np.abs(rg - rg_target))
        actual_rg = rg[idx]
        d = np.loadtxt(files[idx], skiprows=1)
        I = d[:, 1]
        if I[0] > 0:
            I /= I[0]
        ax_saxs.semilogy(q, I, color=dat['color'], lw=1.8)
        pass
        ax_saxs.set_xlabel('q (Å$^{-1}$)', fontsize=15)
        ax_saxs.set_ylabel('I(q)/I(0)', fontsize=15)
        ax_saxs.tick_params(labelsize=7, fontsize=15)
        dmax = 3.5 * actual_rg
        try:
            r_pr, pr = moore_ift_simple(q, I * I[0], dmax)
            ax_pr.plot(r_pr, pr, color=dat['color'], lw=1.8)
        except Exception:
            ax_pr.text(0.5, 0.5, 'IFT failed', ha='center', va='center', transform=ax_pr.transAxes, fontsize=15)
        ax_pr.set_xlabel('r (Å)', fontsize=15)
        ax_pr.set_ylabel('P(r)', fontsize=15)
        ax_pr.tick_params(labelsize=7, fontsize=15)
    for ti in range(len(RG_TARGETS_S8), n_rows * n_cols):
        row_saxs = ti // n_cols * 2
        col = ti % n_cols
        axes[row_saxs, col].set_visible(False)
        axes[row_saxs + 1, col].set_visible(False)
    plt.tight_layout()
    out = os.path.join(OUT, f'T3_S8_representative_atlas_{tag}.png')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  → Saved S8 for {ff_name}')
print('\nAll Tier 3 supplementary figures complete.')