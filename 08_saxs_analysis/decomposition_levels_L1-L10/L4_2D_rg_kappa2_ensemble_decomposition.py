"""
Level 4 — 2D Ensemble Decomposition (Rg × κ²)
===============================================
Partitions conformational space into four quadrants:
  Q1: compact  + spherical  (low Rg,  low κ²)
  Q2: compact  + anisotropic(low Rg,  high κ²)
  Q3: expanded + spherical  (high Rg, low κ²)
  Q4: expanded + anisotropic(high Rg, high κ²)

Loads pre-computed κ² from Level 3 cache.

Panels
------
A  2D scatter (Rg, κ²) coloured by quadrant
B  2D KDE density map
C  2D FEL F(Rg, κ²)
D  Population pie chart per quadrant
E  Mean SAXS per quadrant (log scale)
F  Mean Kratky per quadrant
G  Mean Rg per quadrant (bar)
H  Cross-FF population comparison (grouped bar)
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy.stats import gaussian_kde
import glob, os
from tqdm import tqdm

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUT = 'saxs_results'
os.makedirs(OUT, exist_ok=True)
FF_CONFIG = {'CHARMM36m': {'rg_file': 'charmm36m/rg.xvg', 'saxs_dir': 'charmm36m/crysol_outputs', 'color': '#e41a1c'}, 'Amber99SB-ILDN': {'rg_file': 'amber99sb_ildn/rg.xvg', 'saxs_dir': 'amber99sb_ildn/crysol_outputs', 'color': '#377eb8'}, 'Amber99SB-DISP': {'rg_file': 'amber99sb_disp/rg.xvg', 'saxs_dir': 'amber99sb_disp/crysol_outputs', 'color': '#4daf4a'}}
STRIDE = 10
KBT = 2.479
KAPPA2_THRE = 0.1
QUAD_COLORS = {'Compact+Spherical': '#4575b4', 'Compact+Anisotropic': '#74add1', 'Expanded+Spherical': '#f46d43', 'Expanded+Anisotropic': '#d73027'}
QUAD_LABELS = list(QUAD_COLORS.keys())
QUAD_SHORT = ['C+S', 'C+A', 'E+S', 'E+A']

def read_rg(path, stride=1):
    vals = []
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            c = line.split()
            if len(c) >= 2:
                vals.append(float(c[1]))
    return np.array(vals)[::stride] * 10.0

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

def build_quadrant_masks(rg, k2):
    rg_med = np.median(rg)
    mask_Q1 = (rg <= rg_med) & (k2 < KAPPA2_THRE)
    mask_Q2 = (rg <= rg_med) & (k2 >= KAPPA2_THRE)
    mask_Q3 = (rg > rg_med) & (k2 < KAPPA2_THRE)
    mask_Q4 = (rg > rg_med) & (k2 >= KAPPA2_THRE)
    return ({'Compact+Spherical': mask_Q1, 'Compact+Anisotropic': mask_Q2, 'Expanded+Spherical': mask_Q3, 'Expanded+Anisotropic': mask_Q4}, rg_med)
ff_results = {}
for ff_name, cfg in FF_CONFIG.items():
    print(f'\n{'=' * 50}\n  {ff_name}\n{'=' * 50}')
    rg = read_rg(cfg['rg_file'], stride=STRIDE)
    files = load_saxs_files(cfg['saxs_dir'])
    cache = os.path.join(OUT, f'L3_shape_{ff_name.replace(' ', '_')}.npz')
    if os.path.exists(cache):
        k2 = np.load(cache)['k2']
        print('  Loaded κ² from Level 3 cache.')
    else:
        raise FileNotFoundError(f'Level 3 cache not found for {ff_name}. Run l3_shape_decomposition.py first.\nExpected: {cache}')
    N = min(len(rg), len(k2), len(files))
    rg = rg[:N]
    k2 = k2[:N]
    files = files[:N]
    q, I_mat = load_all_saxs(files, desc=ff_name)
    masks, rg_med = build_quadrant_masks(rg, k2)
    pops = {s: m.sum() / N * 100 for s, m in masks.items()}
    state_I = {s: I_mat[m].mean(axis=0) if m.sum() > 0 else np.zeros(len(q)) for s, m in masks.items()}
    print('  Populations:')
    for s, p in pops.items():
        print(f'    {s:30s}: {p:.1f}%')
    ff_results[ff_name] = {'rg': rg, 'k2': k2, 'q': q, 'I_mat': I_mat, 'masks': masks, 'pops': pops, 'state_I': state_I, 'rg_med': rg_med, 'color': cfg['color'], 'N': N}
panel_labels = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
ff_names = list(FF_CONFIG.keys())
for ff_name in ff_names:
    R = ff_results[ff_name]
    tag = ff_name.replace(' ', '_')
    rg = R['rg']
    k2 = R['k2']
    q = R['q']
    rg_med = R['rg_med']
    fig = plt.figure(figsize=(22, 18))
    gs = GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.38)
    pass
    ax = fig.add_subplot(gs[0, 0])
    for state, mask in R['masks'].items():
        if mask.sum() > 0:
            ax.scatter(rg[mask], k2[mask], color=QUAD_COLORS[state], alpha=0.25, s=4, label=f'{state} ({R['pops'][state]:.0f}%)', rasterized=True)
    ax.axvline(rg_med, color='black', ls='--', lw=1.2, label=f'Rg median={rg_med:.1f} Å')
    ax.axhline(KAPPA2_THRE, color='gray', ls=':', lw=1.2, label=f'κ²={KAPPA2_THRE}')
    ax.set_xlabel('$R_g$ (Å)', fontsize=15)
    ax.set_ylabel('$\\kappa^2$', fontsize=15)
    pass
    ax.legend(fontsize=9, markerscale=3, framealpha=0.7)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[0, 1])
    xg = np.linspace(rg.min(), rg.max(), 120)
    yg = np.linspace(k2.min(), k2.max(), 120)
    XX, YY = np.meshgrid(xg, yg)
    kde = gaussian_kde(np.vstack([rg, k2]), bw_method=0.08)
    ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(120, 120)
    cf = ax.contourf(XX, YY, ZZ, levels=18, cmap='Blues')
    ax.contour(XX, YY, ZZ, levels=8, colors='black', linewidths=0.4, alpha=0.5)
    plt.colorbar(cf, ax=ax, label='Density', fontsize=15)
    ax.axvline(rg_med, color='red', ls='--', lw=1.4)
    ax.axhline(KAPPA2_THRE, color='black', ls=':', lw=1.2)
    ax.set_xlabel('$R_g$ (Å)', fontsize=15)
    ax.set_ylabel('$\\kappa^2$', fontsize=15)
    pass
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[0, 2])
    F_2D = -KBT * np.log(np.where(ZZ > 0, ZZ, np.nan))
    F_2D -= np.nanmin(F_2D)
    cf2 = ax.contourf(XX, YY, F_2D, levels=15, cmap='coolwarm_r')
    ax.contour(XX, YY, F_2D, levels=8, colors='black', linewidths=0.35, alpha=0.5)
    plt.colorbar(cf2, ax=ax, label='F (kJ/mol)', fontsize=15)
    ax.axvline(rg_med, color='white', ls='--', lw=1.4)
    ax.axhline(KAPPA2_THRE, color='white', ls=':', lw=1.2)
    for (qlab, qshort), x_pos, y_pos in zip(zip(QUAD_LABELS, QUAD_SHORT), [rg.min() + 1, rg.min() + 1, rg_med + 1, rg_med + 1], [KAPPA2_THRE + 0.02, k2.min() + 0.005, KAPPA2_THRE + 0.02, k2.min() + 0.005]):
        ax.text(x_pos, y_pos, qshort, fontsize=15, fontweight='bold', color='white', bbox=dict(boxstyle='round,pad=0.2', fc=QUAD_COLORS[qlab], alpha=0.7))
    ax.set_xlabel('$R_g$ (Å)', fontsize=15)
    ax.set_ylabel('$\\kappa^2$', fontsize=15)
    pass
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[1, 0])
    labels_pie = [f'{QUAD_SHORT[i]}\n{R['pops'][s]:.1f}%' for i, s in enumerate(QUAD_LABELS)]
    wedge_colors = [QUAD_COLORS[s] for s in QUAD_LABELS]
    wedges, texts = ax.pie([R['pops'][s] for s in QUAD_LABELS], labels=labels_pie, colors=wedge_colors, startangle=90, textprops={'fontsize': 9}, wedgeprops={'edgecolor': 'white', 'linewidth': 1.2})
    pass
    ax = fig.add_subplot(gs[1, 1])
    for state, I in R['state_I'].items():
        if I.any():
            ax.semilogy(q, I, color=QUAD_COLORS[state], lw=2.5, label=QUAD_SHORT[QUAD_LABELS.index(state)])
    ax.set_xlabel('q (Å$^{-1}$)', fontsize=15)
    ax.set_ylabel('I(q)/I(0)', fontsize=15)
    pass
    ax.legend(fontsize=9, title='Quadrant', title_fontsize=8, framealpha=0.7)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[1, 2])
    for state, mask in R['masks'].items():
        rg_s = rg[mask].mean() if mask.sum() > 0 else rg.mean()
        I = R['state_I'][state]
        if I.any():
            x = q * rg_s
            ax.plot(x, x ** 2 * I, color=QUAD_COLORS[state], lw=2.5, label=QUAD_SHORT[QUAD_LABELS.index(state)])
    ax.set_xlabel('$qR_g$', fontsize=15)
    ax.set_ylabel('$(qR_g)^2 I/I_0$', fontsize=15)
    pass
    ax.legend(fontsize=9, framealpha=0.7)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[2, 0])
    rg_means = [rg[R['masks'][s]].mean() if R['masks'][s].sum() > 0 else 0 for s in QUAD_LABELS]
    rg_stds = [rg[R['masks'][s]].std() if R['masks'][s].sum() > 0 else 0 for s in QUAD_LABELS]
    bars = ax.bar(QUAD_SHORT, rg_means, yerr=rg_stds, capsize=5, color=[QUAD_COLORS[s] for s in QUAD_LABELS], edgecolor='black', lw=0.9, width=0.55)
    for bar, v in zip(bars, rg_means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2, f'{v:.1f}', ha='center', va='bottom', fontsize=15, fontweight='bold')
    ax.set_ylabel('$\\langle R_g \\rangle$ (Å)', fontsize=15)
    pass
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[2, 1])
    k2_means = [k2[R['masks'][s]].mean() if R['masks'][s].sum() > 0 else 0 for s in QUAD_LABELS]
    k2_stds = [k2[R['masks'][s]].std() if R['masks'][s].sum() > 0 else 0 for s in QUAD_LABELS]
    ax.bar(QUAD_SHORT, k2_means, yerr=k2_stds, capsize=5, color=[QUAD_COLORS[s] for s in QUAD_LABELS], edgecolor='black', lw=0.9, width=0.55)
    ax.set_ylabel('$\\langle \\kappa^2 \\rangle$', fontsize=15)
    pass
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[2, 2])
    pops_arr = np.array([R['pops'][s] for s in QUAD_LABELS]) / 100
    I_ens = sum((pops_arr[i] * R['state_I'][s] for i, s in enumerate(QUAD_LABELS)))
    for state, I in R['state_I'].items():
        if I.any() and I_ens.any():
            delta = (I - I_ens) / (I_ens + 1e-12) * 100
            ax.plot(q, delta, color=QUAD_COLORS[state], lw=2.2, label=QUAD_SHORT[QUAD_LABELS.index(state)])
    ax.axhline(0, color='black', lw=0.8, ls='--')
    ax.set_xlabel('q (Å$^{-1}$)', fontsize=15)
    ax.set_ylabel('$\\Delta I / I_{\\rm ens}$ (%)', fontsize=15)
    pass
    ax.legend(fontsize=9, framealpha=0.7)
    ax.tick_params(labelsize=9, fontsize=15)
    for i, ax in enumerate(fig.get_axes()):
        ax.text(-0.12, 1.04, panel_labels[i], transform=ax.transAxes, fontsize=15, fontweight='bold')
    out = os.path.join(OUT, f'L4_2D_decomposition_{tag}.png')
    fig.savefig(out, dpi=600, bbox_inches='tight')
    print(f'Saved: {out}')
    plt.close(fig)
fig_cross, ax_cross = plt.subplots(figsize=(10, 5))
x = np.arange(len(QUAD_LABELS))
width = 0.25
for bi, ff_name in enumerate(ff_names):
    vals = [ff_results[ff_name]['pops'][s] for s in QUAD_LABELS]
    bars = ax_cross.bar(x + bi * width, vals, width, label=ff_name, color=ff_results[ff_name]['color'], edgecolor='black', lw=0.8)
    for bar, v in zip(bars, vals):
        ax_cross.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f'{v:.0f}', ha='center', va='bottom', fontsize=15)
ax_cross.set_xticks(x + width)
ax_cross.set_xticklabels(QUAD_SHORT, fontsize=11)
ax_cross.set_ylabel('Population (%)', fontsize=15)
pass
ax_cross.legend(fontsize=9, framealpha=0.8)
ax_cross.tick_params(labelsize=10, fontsize=15)
out_cross = os.path.join(OUT, 'L4_cross_FF_quadrant_populations.png')
fig_cross.savefig(out_cross, dpi=600, bbox_inches='tight')
print(f'Saved: {out_cross}')
plt.close(fig_cross)
print('\nLevel 4 complete.')