"""
Levels 7, 8, 9 — MD-PCA + Contact Maps + Force-Field Ensemble Overlap
=======================================================================

Level 7: PCA on Cα coordinates
  • PC1–PC2 free-energy landscape
  • PC1–PC2 coloured by SS types (helix/sheet/coil/ppii)
  • SAXS of each PC cluster
  • PC loading vectors (first 3 PCs)

Level 8: Contact map decomposition
  • Mean contact map per state (compact/expanded, helix-rich/coil-rich)
  • Difference map ΔC
  • Residue-level contact propensity

Level 9: Force-field ensemble overlap
  • Rg, Re, κ² distributions compared pairwise
  • Jensen–Shannon divergence matrix
  • Wasserstein (Earth-Mover) distance matrix
  • Overlap coefficient

All outputs → saxs_results/
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
import MDAnalysis as mda
from scipy.stats import gaussian_kde, wasserstein_distance, entropy
from scipy.spatial.distance import jensenshannon
from sklearn.decomposition import PCA
import glob, os
from tqdm import tqdm
OUT = 'saxs_results'
os.makedirs(OUT, exist_ok=True)
FF_CONFIG = {'CHARMM36m': {'top': 'charmm36m/protein_only.gro', 'traj': 'charmm36m/protein_only.xtc', 'rg_file': 'charmm36m/rg.xvg', 're_file': 'charmm36m/re.xvg', 'ss_file': 'charmm36m/ss_fraction.xvg', 'saxs_dir': 'charmm36m/crysol_outputs', 'color': '#e41a1c'}, 'Amber99SB-ILDN': {'top': 'amber99sb_ildn/protein_only.gro', 'traj': 'amber99sb_ildn/protein_only.xtc', 'rg_file': 'amber99sb_ildn/rg.xvg', 're_file': 'amber99sb_ildn/re.xvg', 'ss_file': 'amber99sb_ildn/ss_fraction.xvg', 'saxs_dir': 'amber99sb_ildn/crysol_outputs', 'color': '#377eb8'}, 'Amber99SB-DISP': {'top': 'amber99sb_disp/protein_only.gro', 'traj': 'amber99sb_disp/protein_only.xtc', 'rg_file': 'amber99sb_disp/rg.xvg', 're_file': 'amber99sb_disp/re.xvg', 'ss_file': 'amber99sb_disp/ss_fraction.xvg', 'saxs_dir': 'amber99sb_disp/crysol_outputs', 'color': '#4daf4a'}}
STRIDE = 10
KBT = 2.479
CONTACT_DIST = 8.0
SS_COLORS = {'helix': '#d62728', 'sheet': '#1f77b4', 'coil': '#2ca02c', 'ppii': '#9467bd'}
ff_names = list(FF_CONFIG.keys())
panel_labels = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')

def read_xvg_col(path, col=1, stride=1):
    vals = []
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            c = line.split()
            if len(c) > col:
                vals.append(float(c[col]))
    return np.array(vals)[::stride] * 10.0

def parse_ss_xvg(path, stride=1):
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            c = line.split()
            if len(c) >= 2:
                rows.append([float(x) for x in c[1:]])
    arr = np.array(rows)[::stride]
    lbls = ['helix', 'sheet', 'coil', 'ppii', 'turn', 'bend']
    return {lbls[i]: arr[:, i] for i in range(min(len(lbls), arr.shape[1]))}

def load_saxs_files(saxs_dir):
    return sorted(glob.glob(os.path.join(saxs_dir, 'frame*.int')), key=lambda x: int(x.split('frame')[1].split('.int')[0]))

def load_all_saxs(files, desc=''):
    q = np.loadtxt(files[0], skiprows=1)[:, 0]
    mat = np.zeros((len(files), len(q)))
    for i, f in enumerate(tqdm(files, desc=desc, leave=False)):
        d = np.loadtxt(f, skiprows=1)
        I = d[:, 1]
        mat[i] = I / I[0] if I[0] > 0 else I
    return (q, mat)

def histogram_overlap(a, b, bins=100):
    """Overlap coefficient between two 1D distributions."""
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    edges = np.linspace(lo, hi, bins + 1)
    ha = np.histogram(a, bins=edges, density=True)[0]
    hb = np.histogram(b, bins=edges, density=True)[0]
    return np.minimum(ha, hb).sum() * (edges[1] - edges[0])

def js_divergence(a, b, bins=100):
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    edges = np.linspace(lo, hi, bins + 1)
    ha = np.histogram(a, bins=edges, density=True)[0] + 1e-10
    hb = np.histogram(b, bins=edges, density=True)[0] + 1e-10
    ha /= ha.sum()
    hb /= hb.sum()
    return jensenshannon(ha, hb)
print('\n' + '=' * 60 + '\nLEVEL 7 — MD Coordinate PCA\n' + '=' * 60)
for ff_name, cfg in FF_CONFIG.items():
    tag = ff_name.replace(' ', '_')
    print(f'\n  {ff_name}')
    ca_cache = os.path.join(OUT, f'L7_ca_coords_{tag}.npy')
    if os.path.exists(ca_cache):
        ca_mat = np.load(ca_cache)
        print(f'  Loaded Cα matrix {ca_mat.shape}')
    else:
        u = mda.Universe(cfg['top'], cfg['traj'])
        ca = u.select_atoms('name CA')
        frames = []
        for ts in tqdm(u.trajectory[::STRIDE], desc='Cα coords', total=len(u.trajectory) // STRIDE):
            frames.append(ca.positions.copy().ravel())
        ca_mat = np.array(frames)
        np.save(ca_cache, ca_mat)
    ca_mean = ca_mat.mean(axis=0)
    ca_cent = ca_mat - ca_mean
    pca = PCA(n_components=10)
    proj = pca.fit_transform(ca_cent)
    var = pca.explained_variance_ratio_ * 100
    rg = read_xvg_col(cfg['rg_file'], stride=STRIDE)
    ss = parse_ss_xvg(cfg['ss_file'], stride=STRIDE)
    N = min(len(rg), proj.shape[0])
    rg = rg[:N]
    proj = proj[:N]
    for k in ss:
        ss[k] = ss[k][:N]
    xg = np.linspace(proj[:, 0].min(), proj[:, 0].max(), 100)
    yg = np.linspace(proj[:, 1].min(), proj[:, 1].max(), 100)
    XX, YY = np.meshgrid(xg, yg)
    kde = gaussian_kde(proj[:, :2].T, bw_method=0.08)
    ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(100, 100)
    F_PC = -KBT * np.log(np.where(ZZ > 0, ZZ, np.nan))
    F_PC -= np.nanmin(F_PC)
    color_vars = [('FEL', 'FEL (kJ/mol)', 'coolwarm_r'), ('helix', 'Helix fraction', 'Reds'), ('sheet', 'Sheet fraction', 'Blues'), ('coil', 'Coil fraction', 'Greens'), ('ppii', 'PPII fraction', 'Purples'), ('rg', '$R_g$ (Å)', 'viridis')]
    ncols = 3
    nrows = (len(color_vars) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 5.5 * nrows))
    axes = axes.flatten()
    pass
    for pi, (key, label, cmap) in enumerate(color_vars):
        ax = axes[pi]
        if key == 'FEL':
            cf = ax.contourf(XX, YY, F_PC, levels=16, cmap=cmap)
            ax.contour(XX, YY, F_PC, levels=8, colors='black', lw=0.4, alpha=0.5)
            plt.colorbar(cf, ax=ax, label='F (kJ/mol)', fontsize=15)
        else:
            c_vals = rg if key == 'rg' else ss.get(key, np.zeros(N))[:N]
            vmin, vmax_c = np.percentile(c_vals, [2, 98])
            sc = ax.scatter(proj[:, 0], proj[:, 1], c=c_vals, cmap=cmap, alpha=0.35, s=8, rasterized=True, vmin=vmin, vmax=vmax_c)
            cb = plt.colorbar(sc, ax=ax, pad=0.02)
            cb.set_label(label, fontsize=9)
            cb.ax.tick_params(labelsize=8, fontsize=15)
        ax.set_xlabel(f'PC1 ({var[0]:.1f}%)', fontsize=15)
        ax.set_ylabel(f'PC2 ({var[1]:.1f}%)', fontsize=15)
        pass
        ax.tick_params(labelsize=9, fontsize=15)
        ax.text(-0.14, 1.04, panel_labels[pi], transform=ax.transAxes, fontsize=15, fontweight='bold')
    for pi in range(len(color_vars), len(axes)):
        axes[pi].set_visible(False)
    plt.tight_layout()
    out = os.path.join(OUT, f'L7_MD_PCA_{tag}.png')
    fig.savefig(out, dpi=600, bbox_inches='tight')
    print(f'  Saved: {out}')
    plt.close(fig)
    fig2, ax2 = plt.subplots(figsize=(7, 3.5))
    pcs = np.arange(1, len(var) + 1)
    ax2.bar(pcs, var, color=cfg['color'], edgecolor='black', lw=0.7)
    ax2.plot(pcs, np.cumsum(var), 'k--o', ms=5, lw=1.5, label='Cumulative')
    ax2.set_xlabel('PC', fontsize=15)
    ax2.set_ylabel('Variance (%)', fontsize=15)
    pass
    ax2.legend(fontsize=9)
    ax2.tick_params(labelsize=9, fontsize=15)
    fig2.tight_layout()
    out2 = os.path.join(OUT, f'L7_MD_PCA_variance_{tag}.png')
    fig2.savefig(out2, dpi=600, bbox_inches='tight')
    plt.close(fig2)
print('\n' + '=' * 60 + '\nLEVEL 8 — Contact Map Decomposition\n' + '=' * 60)

def compute_contact_map(top, traj, stride=10, cutoff=CONTACT_DIST):
    u = mda.Universe(top, traj)
    ca = u.select_atoms('name CA')
    n = len(ca)
    acc = np.zeros((n, n))
    count = 0
    for ts in tqdm(u.trajectory[::stride], desc='Contact map', leave=False):
        pos = ca.positions
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        acc += (dist < cutoff).astype(float)
        count += 1
    return (acc / count, n)
for ff_name, cfg in FF_CONFIG.items():
    tag = ff_name.replace(' ', '_')
    print(f'\n  {ff_name}')
    cache_cm = os.path.join(OUT, f'L8_contact_full_{tag}.npy')
    if os.path.exists(cache_cm):
        cm_full = np.load(cache_cm)
        u = mda.Universe(cfg['top'], cfg['traj'])
        n_ca = len(u.select_atoms('name CA'))
    else:
        cm_full, n_ca = compute_contact_map(cfg['top'], cfg['traj'], STRIDE)
        np.save(cache_cm, cm_full)
    rg = read_xvg_col(cfg['rg_file'], stride=STRIDE)
    ss = parse_ss_xvg(cfg['ss_file'], stride=STRIDE)
    N = min(len(rg), len(ss.get('helix', rg)))
    mu_rg, sig_rg = (rg[:N].mean(), rg[:N].std())
    masks_rg = {'Compact': rg[:N] < mu_rg - sig_rg, 'Intermediate': (rg[:N] >= mu_rg - sig_rg) & (rg[:N] <= mu_rg + sig_rg), 'Expanded': rg[:N] > mu_rg + sig_rg}
    state_colors_cm = {'Compact': '#2166ac', 'Intermediate': '#f4a582', 'Expanded': '#d6604d'}
    u = mda.Universe(cfg['top'], cfg['traj'])
    ca = u.select_atoms('name CA')
    n = len(ca)
    cms = {s: np.zeros((n, n)) for s in masks_rg}
    cnts = {s: 0 for s in masks_rg}
    for fi, ts in enumerate(tqdm(u.trajectory[::STRIDE], desc='State CMs', leave=False)):
        if fi >= N:
            break
        pos = ca.positions
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        cmat = (dist < CONTACT_DIST).astype(float)
        for s, mask in masks_rg.items():
            if fi < len(mask) and mask[fi]:
                cms[s] += cmat
                cnts[s] += 1
    for s in cms:
        if cnts[s] > 0:
            cms[s] /= cnts[s]
    n_states = len(masks_rg)
    fig, axes = plt.subplots(2, n_states + 1, figsize=(5 * (n_states + 1), 9))
    pass
    states = list(masks_rg.keys())
    vmax_cm = 1.0
    for ci, state in enumerate(states):
        ax = axes[0, ci]
        im = ax.imshow(cms[state], vmin=0, vmax=vmax_cm, cmap='hot_r', origin='lower', aspect='auto')
        plt.colorbar(im, ax=ax, label='Contact prob.', fontsize=15)
        pass
        ax.set_xlabel('Residue', fontsize=15)
        ax.set_ylabel('Residue', fontsize=15)
        ax.tick_params(labelsize=8, fontsize=15)
    ax = axes[0, n_states]
    for state in states:
        prop = cms[state].mean(axis=1)
        ax.plot(prop, label=state, color=state_colors_cm[state], lw=2.0)
    ax.set_xlabel('Residue index', fontsize=15)
    ax.set_ylabel('Mean contact probability', fontsize=15)
    pass
    ax.legend(fontsize=9)
    ax.tick_params(labelsize=8, fontsize=15)
    ref = cms['Intermediate']
    diff_states = ['Compact', 'Expanded']
    for ci, state in enumerate(diff_states):
        ax = axes[1, ci]
        delta = cms[state] - ref
        vmax_d = np.abs(delta).max()
        im2 = ax.imshow(delta, vmin=-vmax_d, vmax=vmax_d, cmap='RdBu_r', origin='lower', aspect='auto')
        plt.colorbar(im2, ax=ax, label='ΔContact', fontsize=15)
        pass
        ax.set_xlabel('Residue', fontsize=15)
        ax.set_ylabel('Residue', fontsize=15)
        ax.tick_params(labelsize=8, fontsize=15)
    ax = axes[1, 2]
    im3 = ax.imshow(cm_full, vmin=0, vmax=vmax_cm, cmap='hot_r', origin='lower', aspect='auto')
    plt.colorbar(im3, ax=ax, label='Contact prob.', fontsize=15)
    pass
    ax.set_xlabel('Residue', fontsize=15)
    ax.set_ylabel('Residue', fontsize=15)
    ax.tick_params(labelsize=8, fontsize=15)
    for ci in range(n_states, axes.shape[1]):
        if ci not in [n_states] + list(range(n_states + 1)):
            axes[1, ci].set_visible(False)
    for i, ax in enumerate(axes.flat):
        ax.text(-0.12, 1.04, panel_labels[i], transform=ax.transAxes, fontsize=15, fontweight='bold')
    plt.tight_layout()
    out = os.path.join(OUT, f'L8_contact_maps_{tag}.png')
    fig.savefig(out, dpi=600, bbox_inches='tight')
    print(f'  Saved: {out}')
    plt.close(fig)
print('\n' + '=' * 60 + '\nLEVEL 9 — Force-Field Ensemble Overlap\n' + '=' * 60)
ff_data = {}
for ff_name, cfg in FF_CONFIG.items():
    rg = read_xvg_col(cfg['rg_file'], stride=STRIDE)
    re = read_xvg_col(cfg['re_file'], stride=STRIDE)
    cache = os.path.join(OUT, f'L3_shape_{ff_name.replace(' ', '_')}.npz')
    k2 = np.load(cache)['k2'] if os.path.exists(cache) else np.zeros_like(rg)
    ss = parse_ss_xvg(cfg['ss_file'], stride=STRIDE)
    N = min(len(rg), len(re), len(k2))
    ff_data[ff_name] = {'rg': rg[:N], 're': re[:N], 'k2': k2[:N], 'helix': ss.get('helix', np.zeros(N))[:N], 'coil': ss.get('coil', np.ones(N))[:N], 'color': cfg['color']}
OBSERVABLES = ['rg', 're', 'k2', 'helix', 'coil']
OBS_LABELS = ['$R_g$ (Å)', '$R_e$ (Å)', '$\\kappa^2$', 'Helix frac.', 'Coil frac.']
n_ff = len(ff_names)
n_obs = len(OBSERVABLES)
JSD_matrices = {obs: np.zeros((n_ff, n_ff)) for obs in OBSERVABLES}
WD_matrices = {obs: np.zeros((n_ff, n_ff)) for obs in OBSERVABLES}
OVL_matrices = {obs: np.zeros((n_ff, n_ff)) for obs in OBSERVABLES}
for obs in OBSERVABLES:
    for i, ff_i in enumerate(ff_names):
        for j, ff_j in enumerate(ff_names):
            a = ff_data[ff_i][obs]
            b = ff_data[ff_j][obs]
            JSD_matrices[obs][i, j] = js_divergence(a, b)
            WD_matrices[obs][i, j] = wasserstein_distance(a, b)
            OVL_matrices[obs][i, j] = histogram_overlap(a, b)
fig1, axes1 = plt.subplots(2, n_obs, figsize=(5 * n_obs, 8))
pass
for oi, (obs, lbl) in enumerate(zip(OBSERVABLES, OBS_LABELS)):
    ax_top = axes1[0, oi]
    ax_bot = axes1[1, oi]
    for ff_name in ff_names:
        vals = ff_data[ff_name][obs]
        kde = gaussian_kde(vals, bw_method='scott')
        x = np.linspace(vals.min() - 0.01, vals.max() + 0.01, 500)
        ax_top.fill_between(x, kde(x), alpha=0.3, color=ff_data[ff_name]['color'])
        ax_top.plot(x, kde(x), color=ff_data[ff_name]['color'], lw=2.2, label=ff_name)
    ax_top.set_xlabel(lbl, fontsize=15)
    ax_top.set_ylabel('Density', fontsize=15)
    if oi == 0:
        ax_top.legend(fontsize=9, framealpha=0.7)
    ax_top.tick_params(labelsize=9, fontsize=15)
    pass
    im = ax_bot.imshow(JSD_matrices[obs], vmin=0, vmax=1, cmap='YlOrRd', aspect='auto')
    plt.colorbar(im, ax=ax_bot, label='JSD', fontsize=15)
    ax_bot.set_xticks(range(n_ff))
    ax_bot.set_yticks(range(n_ff))
    ax_bot.set_xticklabels([f.split(' ')[0][:6] for f in ff_names], rotation=30, fontsize=8)
    ax_bot.set_yticklabels([f.split(' ')[0][:6] for f in ff_names], fontsize=8)
    for i in range(n_ff):
        for j in range(n_ff):
            ax_bot.text(j, i, f'{JSD_matrices[obs][i, j]:.3f}', ha='center', va='center', fontsize=15, color='white' if JSD_matrices[obs][i, j] > 0.5 else 'black')
    pass
for i, ax in enumerate(axes1.flat):
    ax.text(-0.14, 1.04, panel_labels[i], transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
out9a = os.path.join(OUT, 'L9_FF_distributions_JSD.png')
fig1.savefig(out9a, dpi=600, bbox_inches='tight')
print(f'Saved: {out9a}')
plt.close(fig1)
fig2, axes2 = plt.subplots(2, n_obs, figsize=(5 * n_obs, 7))
pass
for oi, (obs, lbl) in enumerate(zip(OBSERVABLES, OBS_LABELS)):
    ax = axes2[0, oi]
    im = ax.imshow(WD_matrices[obs], cmap='Blues', aspect='auto')
    plt.colorbar(im, ax=ax, label='Wasserstein', fontsize=15)
    ax.set_xticks(range(n_ff))
    ax.set_yticks(range(n_ff))
    ax.set_xticklabels([f.split(' ')[0][:6] for f in ff_names], rotation=30, fontsize=8)
    ax.set_yticklabels([f.split(' ')[0][:6] for f in ff_names], fontsize=8)
    for i in range(n_ff):
        for j in range(n_ff):
            ax.text(j, i, f'{WD_matrices[obs][i, j]:.2f}', ha='center', va='center', fontsize=15)
    pass
    ax = axes2[1, oi]
    im2 = ax.imshow(OVL_matrices[obs], vmin=0, vmax=1, cmap='RdYlGn', aspect='auto')
    plt.colorbar(im2, ax=ax, label='Overlap', fontsize=15)
    ax.set_xticks(range(n_ff))
    ax.set_yticks(range(n_ff))
    ax.set_xticklabels([f.split(' ')[0][:6] for f in ff_names], rotation=30, fontsize=8)
    ax.set_yticklabels([f.split(' ')[0][:6] for f in ff_names], fontsize=8)
    for i in range(n_ff):
        for j in range(n_ff):
            ax.text(j, i, f'{OVL_matrices[obs][i, j]:.2f}', ha='center', va='center', fontsize=15, color='white' if OVL_matrices[obs][i, j] < 0.3 else 'black')
    pass
for i, ax in enumerate(axes2.flat):
    ax.text(-0.14, 1.04, panel_labels[i], transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
out9b = os.path.join(OUT, 'L9_FF_Wasserstein_Overlap.png')
fig2.savefig(out9b, dpi=600, bbox_inches='tight')
print(f'Saved: {out9b}')
plt.close(fig2)
import csv

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

with open(os.path.join(OUT, 'L9_ensemble_overlap_summary.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['Observable', 'FF_i', 'FF_j', 'JSD', 'Wasserstein', 'Overlap'])
    for obs in OBSERVABLES:
        for i, ffi in enumerate(ff_names):
            for j, ffj in enumerate(ff_names):
                if i < j:
                    w.writerow([obs, ffi, ffj, f'{JSD_matrices[obs][i, j]:.4f}', f'{WD_matrices[obs][i, j]:.4f}', f'{OVL_matrices[obs][i, j]:.4f}'])
print(f'Saved: L9_ensemble_overlap_summary.csv')
print('\nLevels 7, 8, 9 complete.')