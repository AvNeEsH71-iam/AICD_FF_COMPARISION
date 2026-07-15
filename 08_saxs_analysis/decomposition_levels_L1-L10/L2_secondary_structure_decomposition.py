"""
Level 2 — Secondary Structure Decomposition
============================================
Reads DSSP output (from gmx dssp or do_dssp), classifies frames by dominant
secondary structure content, computes SAXS for each class, and performs PCA
of the full SAXS matrix coloured by every secondary structure type.

Expected DSSP input: one of
  (a) <ff>/ss_fraction.xvg   — columns: time helix sheet coil (fractions, 0-1)
  (b) <ff>/secondary_structure.xvg  — same layout
  (c) <ff>/dssp.dat           — raw DSSP character matrix (N_frames × N_residues)

All outputs → saxs_results/

Panels produced
---------------
A  Helix/sheet/coil per-frame time series (one per FF)
B  Ternary density plot (helix–sheet–coil)
C  SAXS decomposed by helix-rich / mixed / coil-rich states
D  Kratky decomposed by same states
E  Population fractions (helix-rich / mixed / coil-rich)
F  Mean Rg per SS state
G  PCA of SAXS matrix — coloured by helix fraction
H  PCA — coloured by sheet fraction
I  PCA — coloured by coil fraction
J  PCA — coloured by PPII fraction (if available)
K  PCA — coloured by Rg
L  Variance explained by PC1–PC10
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import glob, os
from tqdm import tqdm

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUT = 'saxs_results'
os.makedirs(OUT, exist_ok=True)
FF_CONFIG = {'CHARMM36m': {'rg_file': 'charmm36m/rg.xvg', 'ss_file': 'charmm36m/ss_fraction.xvg', 'saxs_dir': 'charmm36m/crysol_outputs', 'color': '#e41a1c'}, 'Amber99SB-ILDN': {'rg_file': 'amber99sb_ildn/rg.xvg', 'ss_file': 'amber99sb_ildn/ss_fraction.xvg', 'saxs_dir': 'amber99sb_ildn/crysol_outputs', 'color': '#377eb8'}, 'Amber99SB-DISP': {'rg_file': 'amber99sb_disp/rg.xvg', 'ss_file': 'amber99sb_disp/ss_fraction.xvg', 'saxs_dir': 'amber99sb_disp/crysol_outputs', 'color': '#4daf4a'}}
STRIDE = 10
HELIX_RICH_THRESH = 0.15
COIL_RICH_THRESH = 0.8
SS_COLORS = {'helix': '#d62728', 'sheet': '#1f77b4', 'coil': '#2ca02c', 'ppii': '#9467bd', 'turn': '#ff7f0e', 'bend': '#8c564b'}
STATE_COLORS = {'Helix-rich': '#d62728', 'Mixed': '#ff7f0e', 'Coil-rich': '#2ca02c'}

def read_xvg(path, stride=1):
    """Return (time, data_matrix) from .xvg. All numeric cols after time."""
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            cols = line.split()
            if len(cols) >= 2:
                rows.append([float(x) for x in cols])
    arr = np.array(rows)
    return (arr[::stride, 0], arr[::stride, 1:])

def read_rg(path, stride=1):
    _, data = read_xvg(path, stride=stride)
    return data[:, 0] * 10.0

def load_saxs_files(saxs_dir, stride=1):
    files = sorted(glob.glob(os.path.join(saxs_dir, 'frame*.int')), key=lambda x: int(x.split('frame')[1].split('.int')[0]))
    return files[::stride]

def load_all_saxs(files, desc=''):
    """Load all SAXS profiles into matrix (N, Nq), normalised to I(0)=1."""
    q = np.loadtxt(files[0], skiprows=1)[:, 0]
    mat = np.zeros((len(files), len(q)))
    for i, f in enumerate(tqdm(files, desc=desc, leave=False)):
        d = np.loadtxt(f, skiprows=1)
        I = d[:, 1]
        mat[i] = I / I[0] if I[0] > 0 else I
    return (q, mat)

def parse_ss_xvg(path, stride=1):
    """
    Parse ss_fraction.xvg.
    Expected column order: time  helix  sheet  coil  [ppii]  [turn]  [bend]
    Returns dict of arrays, length = N_frames.
    """
    t, data = read_xvg(path, stride=stride)
    n_cols = data.shape[1]
    labels = ['helix', 'sheet', 'coil', 'ppii', 'turn', 'bend']
    out = {'time': t}
    for i, lbl in enumerate(labels):
        if i < n_cols:
            out[lbl] = data[:, i]
    if 'coil' not in out and n_cols >= 1:
        helix = out.get('helix', np.zeros(len(t)))
        sheet = out.get('sheet', np.zeros(len(t)))
        out['coil'] = np.clip(1.0 - helix - sheet, 0, 1)
    return out
ff_results = {}
for ff_name, cfg in FF_CONFIG.items():
    print(f'\n{'=' * 55}')
    print(f'  Processing: {ff_name}')
    print(f'{'=' * 55}')
    rg = read_rg(cfg['rg_file'], stride=STRIDE)
    ss = parse_ss_xvg(cfg['ss_file'], stride=STRIDE)
    files = load_saxs_files(cfg['saxs_dir'], stride=1)
    N = min(len(rg), len(ss['time']), len(files))
    rg = rg[:N]
    for k in ss:
        ss[k] = ss[k][:N]
    files = files[:N]
    print(f'  Frames: {N}')
    q, I_mat = load_all_saxs(files, desc=f'{ff_name} SAXS')
    helix = ss.get('helix', np.zeros(N))
    sheet = ss.get('sheet', np.zeros(N))
    coil = ss.get('coil', np.ones(N))
    ppii = ss.get('ppii', np.zeros(N))
    mask_helix = helix > HELIX_RICH_THRESH
    mask_coil = (coil > COIL_RICH_THRESH) & ~mask_helix
    mask_mixed = ~mask_helix & ~mask_coil
    masks = {'Helix-rich': mask_helix, 'Mixed': mask_mixed, 'Coil-rich': mask_coil}
    pops = {s: m.sum() / N * 100 for s, m in masks.items()}
    state_I = {}
    for state, mask in masks.items():
        if mask.sum() > 0:
            state_I[state] = I_mat[mask].mean(axis=0)
        else:
            state_I[state] = np.zeros(len(q))
    print(f'  Running PCA ...')
    pca = PCA(n_components=10)
    coords = pca.fit_transform(I_mat)
    var = pca.explained_variance_ratio_ * 100
    ff_results[ff_name] = {'rg': rg, 'q': q, 'I_mat': I_mat, 'ss': ss, 'helix': helix, 'sheet': sheet, 'coil': coil, 'ppii': ppii, 'masks': masks, 'pops': pops, 'state_I': state_I, 'pca_coords': coords, 'pca_var': var, 'color': cfg['color'], 'N': N}
    print(f'  PC1={var[0]:.1f}%  PC2={var[1]:.1f}%  PC3={var[2]:.1f}%')
n_ff = len(FF_CONFIG)
ff_names = list(FF_CONFIG.keys())
fig1, axes1 = plt.subplots(6, n_ff, figsize=(7 * n_ff, 28))
pass
panel_labels = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
for ci, ff_name in enumerate(ff_names):
    R = ff_results[ff_name]
    q = R['q']
    t_frames = np.arange(R['N']) * STRIDE
    ax = axes1[0, ci]
    ss_plot = {'helix': (R['helix'], SS_COLORS['helix']), 'sheet': (R['sheet'], SS_COLORS['sheet']), 'coil': (R['coil'], SS_COLORS['coil'])}
    if R['ppii'].any():
        ss_plot['ppii'] = (R['ppii'], SS_COLORS['ppii'])
    for lbl, (arr, c) in ss_plot.items():
        ax.plot(t_frames, arr, color=c, lw=0.8, alpha=0.85, label=lbl.capitalize())
    ax.set_xlabel('Frame index', fontsize=15)
    ax.set_ylabel('Fraction', fontsize=15)
    pass
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9, loc='upper right', framealpha=0.7)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = axes1[1, ci]
    h, s, c_frac = (R['helix'], R['sheet'], R['coil'])
    tot = h + s + c_frac + 1e-09
    h, s, c_frac = (h / tot, s / tot, c_frac / tot)
    x_tern = 0.5 * (2 * s + c_frac)
    y_tern = np.sqrt(3) / 2 * c_frac
    hb = ax.hexbin(x_tern, y_tern, gridsize=35, cmap='YlOrRd', mincnt=1, linewidths=0.2)
    plt.colorbar(hb, ax=ax, label='Count', fontsize=15)
    import matplotlib.patches as mpatches
    triangle = plt.Polygon([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]], fill=False, edgecolor='black', lw=1.5)
    ax.add_patch(triangle)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, np.sqrt(3) / 2 + 0.05)
    ax.text(-0.03, -0.04, 'Helix', fontsize=15, ha='left', color=SS_COLORS['helix'])
    ax.text(1.01, -0.04, 'Sheet', fontsize=15, ha='right', color=SS_COLORS['sheet'])
    ax.text(0.5, np.sqrt(3) / 2 + 0.02, 'Coil', fontsize=15, ha='center', color=SS_COLORS['coil'])
    ax.set_axis_off()
    pass
    ax = axes1[2, ci]
    for state, I in R['state_I'].items():
        if I.any():
            ax.semilogy(q, I, color=STATE_COLORS[state], lw=2.5, label=state)
    ax.set_xlabel('q (Å$^{-1}$)', fontsize=15)
    ax.set_ylabel('I(q)/I(0)', fontsize=15)
    pass
    ax.legend(fontsize=9, framealpha=0.7)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = axes1[3, ci]
    for state, mask in R['masks'].items():
        rg_s = R['rg'][mask].mean() if mask.sum() > 0 else R['rg'].mean()
        I = R['state_I'][state]
        if I.any():
            x = q * rg_s
            ax.plot(x, x ** 2 * I, color=STATE_COLORS[state], lw=2.5, label=state)
    ax.set_xlabel('$qR_g$', fontsize=15)
    ax.set_ylabel('$(qR_g)^2 I/I_0$', fontsize=15)
    pass
    ax.legend(fontsize=9, framealpha=0.7)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = axes1[4, ci]
    states = list(R['pops'].keys())
    vals = [R['pops'][s] for s in states]
    bars = ax.bar(states, vals, color=[STATE_COLORS[s] for s in states], edgecolor='black', linewidth=0.9, width=0.55)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f'{v:.1f}%', ha='center', va='bottom', fontsize=15, fontweight='bold')
    ax.set_ylabel('Population (%)', fontsize=15)
    pass
    ax.set_ylim(0, max(vals) * 1.2)
    ax.tick_params(labelsize=9, fontsize=15)
    ax.set_xticklabels(states, rotation=12)
    ax = axes1[5, ci]
    rg_means = [R['rg'][R['masks'][s]].mean() if R['masks'][s].sum() > 0 else 0 for s in states]
    rg_stds = [R['rg'][R['masks'][s]].std() if R['masks'][s].sum() > 0 else 0 for s in states]
    ax.bar(states, rg_means, yerr=rg_stds, capsize=5, color=[STATE_COLORS[s] for s in states], edgecolor='black', linewidth=0.9, width=0.55)
    ax.set_ylabel('$\\langle R_g \\rangle$ (Å)', fontsize=15)
    pass
    ax.tick_params(labelsize=9, fontsize=15)
    ax.set_xticklabels(states, rotation=12)
for i, ax in enumerate(axes1.flat):
    ax.text(-0.13, 1.04, panel_labels[i], transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
out1 = os.path.join(OUT, 'L2_SS_decomposition_main.png')
fig1.savefig(out1, dpi=600, bbox_inches='tight')
print(f'\nSaved: {out1}')
plt.close(fig1)
COLOR_VARS = [('helix', 'Helix fraction', SS_COLORS['helix'], 'Reds'), ('sheet', 'Sheet fraction', SS_COLORS['sheet'], 'Blues'), ('coil', 'Coil fraction', SS_COLORS['coil'], 'Greens'), ('ppii', 'PPII fraction', SS_COLORS['ppii'], 'Purples'), ('rg', '$R_g$ (Å)', '#555555', 'viridis')]
n_cvars = len(COLOR_VARS)
n_ff = len(ff_names)
fig2, axes2 = plt.subplots(n_ff, n_cvars, figsize=(5 * n_cvars, 4.5 * n_ff))
pass
for ri, ff_name in enumerate(ff_names):
    R = ff_results[ff_name]
    coords = R['pca_coords']
    var = R['pca_var']
    N = R['N']
    for ci, (var_key, var_label, line_color, cmap) in enumerate(COLOR_VARS):
        ax = axes2[ri, ci]
        if var_key == 'rg':
            c_vals = R['rg']
        else:
            c_vals = R['ss'].get(var_key, np.zeros(N))[:N]
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=c_vals, cmap=cmap, alpha=0.35, s=10, rasterized=True, vmin=np.percentile(c_vals, 2), vmax=np.percentile(c_vals, 98))
        cbar = plt.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label(var_label, fontsize=9)
        cbar.ax.tick_params(labelsize=8, fontsize=15)
        ax.set_xlabel(f'PC1 ({var[0]:.1f}%)', fontsize=15)
        ax.set_ylabel(f'PC2 ({var[1]:.1f}%)', fontsize=15)
        ax.tick_params(labelsize=8, fontsize=15)
        if ri == 0:
            pass
        if ci == 0:
            ax.set_ylabel(f'PC2 ({var[1]:.1f}%)\n\n{ff_name}', fontsize=15, fontweight='bold')
        for state, mask in R['masks'].items():
            if mask.sum() > 5:
                cx = coords[mask, 0].mean()
                cy = coords[mask, 1].mean()
                ax.scatter(cx, cy, marker='*', s=200, color=STATE_COLORS[state], edgecolors='black', linewidths=0.8, zorder=5, label=state)
        if ci == n_cvars - 1 and ri == 0:
            ax.legend(fontsize=9, loc='lower right', title='SS state', title_fontsize=7, framealpha=0.8, markerscale=0.7)
for i, ax in enumerate(axes2.flat):
    ax.text(-0.16, 1.04, panel_labels[i], transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
out2 = os.path.join(OUT, 'L2_SS_PCA_coloured.png')
fig2.savefig(out2, dpi=600, bbox_inches='tight')
print(f'Saved: {out2}')
plt.close(fig2)
fig3, axes3 = plt.subplots(1, n_ff, figsize=(5 * n_ff, 4))
pass
for ci, ff_name in enumerate(ff_names):
    R = ff_results[ff_name]
    var = R['pca_var']
    ax = axes3[ci]
    pcs = np.arange(1, len(var) + 1)
    bars = ax.bar(pcs, var, color=R['color'], edgecolor='black', linewidth=0.7)
    ax.plot(pcs, np.cumsum(var), 'k--o', ms=5, lw=1.5, label='Cumulative')
    for bar, v in zip(bars, var):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f'{v:.1f}', ha='center', va='bottom', fontsize=15)
    ax.set_xlabel('Principal Component', fontsize=15)
    ax.set_ylabel('Variance explained (%)', fontsize=15)
    pass
    ax.legend(fontsize=9)
    ax.set_xticks(pcs)
    ax.tick_params(labelsize=9, fontsize=15)
for i, ax in enumerate(axes3):
    ax.text(-0.12, 1.03, panel_labels[i], transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
out3 = os.path.join(OUT, 'L2_SS_PCA_variance.png')
fig3.savefig(out3, dpi=600, bbox_inches='tight')
print(f'Saved: {out3}')
plt.close(fig3)
fig4, axes4 = plt.subplots(1, 3, figsize=(18, 5))
linestyles = {'Helix-rich': '-', 'Mixed': '--', 'Coil-rich': ':'}
for ci, ff_name in enumerate(ff_names):
    R = ff_results[ff_name]
    ax = axes4[ci]
    q = R['q']
    for state, I in R['state_I'].items():
        if I.any():
            ax.semilogy(q, I, color=STATE_COLORS[state], lw=2.5, ls=linestyles[state], label=state)
    ax.set_xlabel('q (Å$^{-1}$)', fontsize=15)
    ax.set_ylabel('I(q)/I(0)', fontsize=15)
    pass
    ax.legend(fontsize=9, framealpha=0.8)
    ax.tick_params(labelsize=10, fontsize=15)
    ax.text(-0.12, 1.03, panel_labels[ci], transform=ax.transAxes, fontsize=15, fontweight='bold')
pass
plt.tight_layout()
out4 = os.path.join(OUT, 'L2_SS_SAXS_comparison.png')
fig4.savefig(out4, dpi=600, bbox_inches='tight')
print(f'Saved: {out4}')
plt.close(fig4)
for ff_name in ff_names:
    R = ff_results[ff_name]
    coords = R['pca_coords']
    var = R['pca_var']
    N = R['N']
    tag = ff_name.replace(' ', '_')
    color_defs = [('helix', 'Helix fraction', 'Reds', (0, 0.5)), ('sheet', 'Sheet fraction', 'Blues', (0, 0.3)), ('coil', 'Coil fraction', 'Greens', (0.3, 1.0)), ('ppii', 'PPII fraction', 'Purples', (0, 0.3))]
    color_defs_all = color_defs + [('rg', '$R_g$ (Å)', 'viridis', None)]
    n_panels = len(color_defs_all)
    ncols = 3
    nrows = (n_panels + ncols - 1) // ncols
    fig5, axes5 = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 5.5 * nrows))
    axes5 = axes5.flatten()
    pass
    for pi, (var_key, label, cmap, clim) in enumerate(color_defs_all):
        ax = axes5[pi]
        if var_key == 'rg':
            c_vals = R['rg']
            vmin, vmax_c = np.percentile(c_vals, [2, 98])
        else:
            c_vals = R['ss'].get(var_key, np.zeros(N))[:N]
            if clim:
                vmin, vmax_c = clim
            else:
                vmin, vmax_c = (c_vals.min(), c_vals.max())
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=c_vals, cmap=cmap, alpha=0.4, s=15, rasterized=True, vmin=vmin, vmax=vmax_c)
        cbar = fig5.colorbar(sc, ax=ax, fraction=0.045, pad=0.04)
        cbar.set_label(label, fontsize=10)
        cbar.ax.tick_params(labelsize=9, fontsize=15)
        ax.set_xlabel(f'PC1 ({var[0]:.1f}% variance)', fontsize=15)
        ax.set_ylabel(f'PC2 ({var[1]:.1f}% variance)', fontsize=15)
        pass
        ax.tick_params(labelsize=9, fontsize=15)
        for state, mask in R['masks'].items():
            if mask.sum() > 5:
                cx = coords[mask, 0].mean()
                cy = coords[mask, 1].mean()
                ax.scatter(cx, cy, marker='*', s=280, color=STATE_COLORS[state], edgecolors='black', linewidths=1.0, zorder=6)
                ax.annotate(state, xy=(cx, cy), xytext=(cx + 0.02 * (coords[:, 0].max() - coords[:, 0].min()), cy + 0.02 * (coords[:, 1].max() - coords[:, 1].min())), fontsize=15, fontweight='bold', color=STATE_COLORS[state], arrowprops=dict(arrowstyle='-', lw=0.8, color=STATE_COLORS[state]))
        ax.text(-0.14, 1.04, panel_labels[pi], transform=ax.transAxes, fontsize=15, fontweight='bold')
    for pi in range(n_panels, len(axes5)):
        axes5[pi].set_visible(False)
    plt.tight_layout()
    out5 = os.path.join(OUT, f'L2_SS_PCA_full_{tag}.png')
    fig5.savefig(out5, dpi=600, bbox_inches='tight')
    print(f'Saved: {out5}')
    plt.close(fig5)
print('\nLevel 2 complete — all figures saved to saxs_results/')