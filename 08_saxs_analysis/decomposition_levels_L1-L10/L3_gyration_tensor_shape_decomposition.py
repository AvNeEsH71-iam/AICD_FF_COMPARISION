"""
Level 3 — Shape Decomposition via Gyration Tensor
===================================================
Computes per-frame:
  b   = asphericity
  c   = acylindricity
  κ²  = relative shape anisotropy

from the Cα gyration tensor using MDAnalysis.

States:
  Spherical  κ² < 0.1
  Prolate    κ² ≥ 0.1 & b > 0 (rod-like)
  Oblate     κ² ≥ 0.1 & b < 0 (disk-like)  [rare in IDPs]

Panels produced
---------------
A  κ² distribution per FF
B  Asphericity b distribution per FF
C  2D density (Rg, κ²) — free-energy landscape
D  SAXS per shape state
E  Kratky per shape state
F  Population fractions
G  PCA coloured by κ²
H  PCA coloured by b
I  Shape state centroids on PCA
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import MDAnalysis as mda
from MDAnalysis.analysis import rms
import glob, os
from tqdm import tqdm
from scipy.stats import gaussian_kde

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUT = 'saxs_results'
os.makedirs(OUT, exist_ok=True)
FF_CONFIG = {'CHARMM36m': {'top': 'charmm36m/protein_only.gro', 'traj': 'charmm36m/protein_only.xtc', 'rg_file': 'charmm36m/rg.xvg', 'saxs_dir': 'charmm36m/crysol_outputs', 'color': '#e41a1c'}, 'Amber99SB-ILDN': {'top': 'amber99sb_ildn/protein_only.gro', 'traj': 'amber99sb_ildn/protein_only.xtc', 'rg_file': 'amber99sb_ildn/rg.xvg', 'saxs_dir': 'amber99sb_ildn/crysol_outputs', 'color': '#377eb8'}, 'Amber99SB-DISP': {'top': 'amber99sb_disp/protein_only.gro', 'traj': 'amber99sb_disp/protein_only.xtc', 'rg_file': 'amber99sb_disp/rg.xvg', 'saxs_dir': 'amber99sb_disp/crysol_outputs', 'color': '#4daf4a'}}
STRIDE = 10
KBT = 2.479
SHAPE_COLORS = {'Spherical': '#4393c3', 'Prolate': '#d73027', 'Oblate': '#fc8d59'}
KAPPA2_THRESH = 0.1

def read_rg(path, stride=1):
    vals = []
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            c = line.split()
            if len(c) >= 2:
                vals.append(float(c[1]))
    return np.array(vals) * 10.0

def load_saxs_files(saxs_dir, stride=1):
    files = sorted(glob.glob(os.path.join(saxs_dir, 'frame*.int')), key=lambda x: int(x.split('frame')[1].split('.int')[0]))
    return files[::stride]

def gyration_tensor_shape(positions):
    """
    Compute asphericity b, acylindricity c, shape anisotropy κ²
    from a (N_atoms, 3) Cα position array.

    Returns b, c, kappa2
    """
    com = positions.mean(axis=0)
    r = positions - com
    S = r.T @ r / len(positions)
    eigvals = np.linalg.eigvalsh(S)
    l1, l2, l3 = sorted(eigvals)
    lmean = (l1 + l2 + l3) / 3.0
    b = l3 - 0.5 * (l1 + l2)
    c = l2 - l1
    Rg2 = l1 + l2 + l3
    if Rg2 > 0:
        kappa2 = (b ** 2 + 0.75 * c ** 2) / Rg2 ** 2
    else:
        kappa2 = 0.0
    return (float(b), float(c), float(kappa2))

def compute_shape_params(top, traj, stride=10):
    u = mda.Universe(top, traj)
    ca = u.select_atoms('name CA')
    b_arr, c_arr, k2_arr = ([], [], [])
    for ts in tqdm(u.trajectory[::stride], desc='Gyration tensor', total=len(u.trajectory) // stride):
        b, c, k2 = gyration_tensor_shape(ca.positions)
        b_arr.append(b)
        c_arr.append(c)
        k2_arr.append(k2)
    return (np.array(b_arr), np.array(c_arr), np.array(k2_arr))

def load_all_saxs(files, desc='SAXS'):
    q = np.loadtxt(files[0], skiprows=1)[:, 0]
    mat = np.zeros((len(files), len(q)))
    for i, f in enumerate(tqdm(files, desc=desc, leave=False)):
        d = np.loadtxt(f, skiprows=1)
        I = d[:, 1]
        mat[i] = I / I[0] if I[0] > 0 else I
    return (q, mat)
ff_shape = {}
for ff_name, cfg in FF_CONFIG.items():
    print(f'\n{'=' * 55}\n  {ff_name}\n{'=' * 55}')
    cache = os.path.join(OUT, f'L3_shape_{ff_name.replace(' ', '_')}.npz')
    if os.path.exists(cache):
        print('  Loading cached shape params ...')
        npz = np.load(cache)
        b_arr, c_arr, k2_arr = (npz['b'], npz['c'], npz['k2'])
    else:
        b_arr, c_arr, k2_arr = compute_shape_params(cfg['top'], cfg['traj'], stride=STRIDE)
        np.savez(cache, b=b_arr, c=c_arr, k2=k2_arr)
    rg = read_rg(cfg['rg_file'], stride=STRIDE)
    files = load_saxs_files(cfg['saxs_dir'])
    N = min(len(b_arr), len(rg), len(files))
    b_arr = b_arr[:N]
    c_arr = c_arr[:N]
    k2_arr = k2_arr[:N]
    rg = rg[:N]
    files = files[:N]
    q, I_mat = load_all_saxs(files, desc=f'{ff_name}')
    mask_sphere = k2_arr < KAPPA2_THRESH
    mask_prolate = (k2_arr >= KAPPA2_THRESH) & (b_arr >= 0)
    mask_oblate = (k2_arr >= KAPPA2_THRESH) & (b_arr < 0)
    masks = {'Spherical': mask_sphere, 'Prolate': mask_prolate, 'Oblate': mask_oblate}
    pops = {s: m.sum() / N * 100 for s, m in masks.items()}
    state_I = {}
    for state, mask in masks.items():
        state_I[state] = I_mat[mask].mean(axis=0) if mask.sum() > 0 else np.zeros(len(q))
    from sklearn.decomposition import PCA
    pca = PCA(n_components=5)
    coords = pca.fit_transform(I_mat)
    var = pca.explained_variance_ratio_ * 100
    ff_shape[ff_name] = {'b': b_arr, 'c': c_arr, 'k2': k2_arr, 'rg': rg, 'q': q, 'I_mat': I_mat, 'masks': masks, 'pops': pops, 'state_I': state_I, 'pca_coords': coords, 'pca_var': var, 'color': cfg['color'], 'N': N}
    print(f'  Spherical: {pops['Spherical']:.1f}%  Prolate: {pops['Prolate']:.1f}%  Oblate: {pops['Oblate']:.1f}%')
ff_names = list(FF_CONFIG.keys())
n_ff = len(ff_names)
panel_labels = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
fig1, axes1 = plt.subplots(6, n_ff, figsize=(7 * n_ff, 28))
pass
for ci, ff_name in enumerate(ff_names):
    R = ff_shape[ff_name]
    q = R['q']
    ax = axes1[0, ci]
    for state, mask in R['masks'].items():
        if mask.sum() > 0:
            ax.hist(R['k2'][mask], bins=50, density=True, color=SHAPE_COLORS[state], alpha=0.7, label=f'{state} ({R['pops'][state]:.1f}%)', edgecolor='white', lw=0.3)
    ax.axvline(KAPPA2_THRESH, color='black', ls='--', lw=1.5, label=f'κ²={KAPPA2_THRESH}')
    ax.set_xlabel('$\\kappa^2$ (shape anisotropy)', fontsize=15)
    ax.set_ylabel('Density', fontsize=15)
    pass
    ax.legend(fontsize=9)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = axes1[1, ci]
    ax.hist(R['b'], bins=60, density=True, color=R['color'], alpha=0.75, edgecolor='white')
    ax.axvline(0, color='black', ls='--', lw=1.2, label='b=0 (sphere)')
    ax.set_xlabel('Asphericity $b$ (Å²)', fontsize=15)
    ax.set_ylabel('Density', fontsize=15)
    pass
    ax.legend(fontsize=9)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = axes1[2, ci]
    rg_v = R['rg']
    k2_v = R['k2']
    from scipy.stats import gaussian_kde
    grid_x = np.linspace(rg_v.min(), rg_v.max(), 100)
    grid_y = np.linspace(k2_v.min(), k2_v.max(), 100)
    XX, YY = np.meshgrid(grid_x, grid_y)
    kde = gaussian_kde(np.vstack([rg_v, k2_v]), bw_method=0.08)
    ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(100, 100)
    F_2D = -KBT * np.log(np.where(ZZ > 0, ZZ, np.nan))
    F_2D -= np.nanmin(F_2D)
    cf = ax.contourf(XX, YY, F_2D, levels=15, cmap='coolwarm_r')
    plt.colorbar(cf, ax=ax, label='F (kJ/mol)', fontsize=15)
    ax.axhline(KAPPA2_THRESH, color='black', ls='--', lw=1.2)
    ax.set_xlabel('$R_g$ (Å)', fontsize=15)
    ax.set_ylabel('$\\kappa^2$', fontsize=15)
    pass
    ax.tick_params(labelsize=9, fontsize=15)
    ax = axes1[3, ci]
    for state, I in R['state_I'].items():
        if I.any():
            ax.semilogy(q, I, color=SHAPE_COLORS[state], lw=2.5, label=state)
    ax.set_xlabel('q (Å$^{-1}$)', fontsize=15)
    ax.set_ylabel('I(q)/I(0)', fontsize=15)
    pass
    ax.legend(fontsize=9)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = axes1[4, ci]
    for state, mask in R['masks'].items():
        rg_s = R['rg'][mask].mean() if mask.sum() > 0 else R['rg'].mean()
        I = R['state_I'][state]
        if I.any():
            x = q * rg_s
            ax.plot(x, x ** 2 * I, color=SHAPE_COLORS[state], lw=2.5, label=state)
    ax.set_xlabel('$qR_g$', fontsize=15)
    ax.set_ylabel('$(qR_g)^2 I/I_0$', fontsize=15)
    pass
    ax.legend(fontsize=9)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = axes1[5, ci]
    states = list(R['pops'].keys())
    vals = [R['pops'][s] for s in states]
    bars = ax.bar(states, vals, color=[SHAPE_COLORS[s] for s in states], edgecolor='black', lw=0.9, width=0.55)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f'{v:.1f}%', ha='center', va='bottom', fontsize=15, fontweight='bold')
    ax.set_ylabel('Population (%)', fontsize=15)
    pass
    ax.set_ylim(0, max(vals) * 1.2)
    ax.tick_params(labelsize=9, fontsize=15)
for i, ax in enumerate(axes1.flat):
    ax.text(-0.14, 1.04, panel_labels[i], transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
out1 = os.path.join(OUT, 'L3_shape_decomposition_main.png')
fig1.savefig(out1, dpi=600, bbox_inches='tight')
print(f'\nSaved: {out1}')
plt.close(fig1)
fig2, axes2 = plt.subplots(n_ff, 3, figsize=(18, 6 * n_ff))
pass
col_defs = [('k2', '$\\kappa^2$', 'plasma', None), ('b', 'Asphericity $b$', 'RdBu_r', None), ('rg', '$R_g$ (Å)', 'viridis', None)]
for ri, ff_name in enumerate(ff_names):
    R = ff_shape[ff_name]
    for ci, (key, label, cmap, _) in enumerate(col_defs):
        ax = axes2[ri, ci]
        coords = R['pca_coords']
        c_vals = R[key]
        vmin, vmax_c = np.percentile(c_vals, [2, 98])
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=c_vals, cmap=cmap, alpha=0.35, s=10, rasterized=True, vmin=vmin, vmax=vmax_c)
        cb = plt.colorbar(sc, ax=ax, pad=0.02)
        cb.set_label(label, fontsize=10)
        cb.ax.tick_params(labelsize=8, fontsize=15)
        ax.set_xlabel(f'PC1 ({R['pca_var'][0]:.1f}%)', fontsize=15)
        ax.set_ylabel(f'PC2 ({R['pca_var'][1]:.1f}%)', fontsize=15)
        if ri == 0:
            pass
        if ci == 0:
            ax.set_ylabel(f'{ff_name}\nPC2 ({R['pca_var'][1]:.1f}%)', fontsize=15)
        for state, mask in R['masks'].items():
            if mask.sum() > 5:
                ax.scatter(coords[mask, 0].mean(), coords[mask, 1].mean(), marker='*', s=240, color=SHAPE_COLORS[state], edgecolors='black', lw=0.8, zorder=6, label=state)
        if ri == 0 and ci == 2:
            ax.legend(fontsize=9, framealpha=0.8, title='Shape state', title_fontsize=7, markerscale=0.7)
for i, ax in enumerate(axes2.flat):
    ax.text(-0.14, 1.04, panel_labels[i], transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
out2 = os.path.join(OUT, 'L3_shape_PCA.png')
fig2.savefig(out2, dpi=600, bbox_inches='tight')
print(f'Saved: {out2}')
plt.close(fig2)
print('\nLevel 3 complete.')