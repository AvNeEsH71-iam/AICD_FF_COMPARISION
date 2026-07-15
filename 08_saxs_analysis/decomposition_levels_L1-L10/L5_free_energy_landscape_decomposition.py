"""
Level 5 — Free-Energy Landscape Decomposition
===============================================
Constructs 2D FELs using:
  (a) Rg vs Re   — polymer scaling landscape
  (b) Rg vs κ²   — shape landscape (κ² from L3 cache)

For each basin identified:
  • centroid structure (frame index)
  • population
  • mean SAXS curve
  • labelled on FEL contour plot

Panels
------
A  FEL(Rg, Re)  — polymer scaling
B  FEL(Rg, κ²) — shape
C  Basin populations (bar)
D  SAXS of each basin
E  Kratky of each basin
F  Flory ν from Rg-Re scatter per FF
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from scipy.stats import gaussian_kde
from scipy.ndimage import label as ndlabel
import glob, os
from tqdm import tqdm

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUT = 'saxs_results'
os.makedirs(OUT, exist_ok=True)
FF_CONFIG = {'CHARMM36m': {'rg_file': 'charmm36m/rg.xvg', 're_file': 'charmm36m/re.xvg', 'saxs_dir': 'charmm36m/crysol_outputs', 'color': '#e41a1c'}, 'Amber99SB-ILDN': {'rg_file': 'amber99sb_ildn/rg.xvg', 're_file': 'amber99sb_ildn/re.xvg', 'saxs_dir': 'amber99sb_ildn/crysol_outputs', 'color': '#377eb8'}, 'Amber99SB-DISP': {'rg_file': 'amber99sb_disp/rg.xvg', 're_file': 'amber99sb_disp/re.xvg', 'saxs_dir': 'amber99sb_disp/crysol_outputs', 'color': '#4daf4a'}}
STRIDE = 10
KBT = 2.479
F_CUTOFF = 10.0
GRID_N = 120
BASIN_COLORS = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e', '#e6ab02', '#a6761d', '#666666']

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

def compute_2D_FEL(x, y, grid_n=GRID_N):
    """Return (XX, YY, F_2D) — 2D free-energy landscape."""
    xg = np.linspace(x.min(), x.max(), grid_n)
    yg = np.linspace(y.min(), y.max(), grid_n)
    XX, YY = np.meshgrid(xg, yg)
    kde = gaussian_kde(np.vstack([x, y]), bw_method=0.08)
    ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(grid_n, grid_n)
    F = -KBT * np.log(np.where(ZZ > 0, ZZ, np.nan))
    F -= np.nanmin(F)
    return (XX, YY, F)

def find_basins(XX, YY, F, cutoff=F_CUTOFF):
    """
    Identify basins as connected regions where F < cutoff.
    Returns list of (centroid_x, centroid_y, area_fraction).
    """
    binary = (F < cutoff).astype(int)
    labelled, n = ndlabel(binary)
    basins = []
    total = binary.sum()
    for bi in range(1, n + 1):
        bmask = labelled == bi
        area = bmask.sum() / total * 100
        cx = XX[bmask].mean()
        cy = YY[bmask].mean()
        basins.append({'cx': cx, 'cy': cy, 'area': area, 'mask_grid': bmask})
    basins.sort(key=lambda b: -b['area'])
    return basins

def assign_frame_to_basin(x_vals, y_vals, XX, YY, basins, cutoff=F_CUTOFF):
    """
    For each frame (x, y), find which basin it belongs to.
    Returns integer array (basin index, -1 = outside all basins).
    """
    dx = XX[0, 1] - XX[0, 0]
    dy = YY[1, 0] - YY[0, 0]
    xmin, ymin = (XX.min(), YY.min())
    basin_assign = np.full(len(x_vals), -1, dtype=int)
    for fi, (xv, yv) in enumerate(zip(x_vals, y_vals)):
        ix = int((xv - xmin) / dx)
        iy = int((yv - ymin) / dy)
        ix = np.clip(ix, 0, XX.shape[1] - 1)
        iy = np.clip(iy, 0, YY.shape[0] - 1)
        for bi, basin in enumerate(basins):
            if basin['mask_grid'][iy, ix]:
                basin_assign[fi] = bi
                break
    return basin_assign

def flory_fit(rg, re):
    """Fit log(Re) = ν log(Rg) + c via linear regression."""
    valid = (rg > 0) & (re > 0)
    log_rg = np.log(rg[valid])
    log_re = np.log(re[valid])
    nu, c = np.polyfit(log_rg, log_re, 1)
    return (nu, c)
ff_names = list(FF_CONFIG.keys())
panel_labels = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
for ff_name in ff_names:
    cfg = FF_CONFIG[ff_name]
    tag = ff_name.replace(' ', '_')
    print(f'\n{'=' * 55}\n  {ff_name}\n{'=' * 55}')
    rg = read_xvg_col(cfg['rg_file'], stride=STRIDE)
    re = read_xvg_col(cfg['re_file'], stride=STRIDE)
    files = load_saxs_files(cfg['saxs_dir'])
    cache = os.path.join(OUT, f'L3_shape_{tag}.npz')
    if os.path.exists(cache):
        k2 = np.load(cache)['k2']
    else:
        raise FileNotFoundError(f'Run l3_shape_decomposition.py first. Missing: {cache}')
    N = min(len(rg), len(re), len(k2), len(files))
    rg = rg[:N]
    re = re[:N]
    k2 = k2[:N]
    files = files[:N]
    q, I_mat = load_all_saxs(files, desc=ff_name)
    XX_re, YY_re, F_re = compute_2D_FEL(rg, re)
    XX_k2, YY_k2, F_k2 = compute_2D_FEL(rg, k2)
    basins_re = find_basins(XX_re, YY_re, F_re, cutoff=F_CUTOFF)
    assign_re = assign_frame_to_basin(rg, re, XX_re, YY_re, basins_re)
    basin_I = []
    basin_pop = []
    basin_rg = []
    basin_centroid_frame = []
    for bi, basin in enumerate(basins_re):
        idx = np.where(assign_re == bi)[0]
        if len(idx) == 0:
            basin_I.append(np.zeros(len(q)))
            basin_pop.append(0.0)
            basin_rg.append(0.0)
            basin_centroid_frame.append(-1)
        else:
            I_avg = I_mat[idx].mean(axis=0)
            basin_I.append(I_avg)
            basin_pop.append(len(idx) / N * 100)
            basin_rg.append(rg[idx].mean())
            dists = (rg[idx] - basin['cx']) ** 2 + (re[idx] - basin['cy']) ** 2
            basin_centroid_frame.append(idx[np.argmin(dists)])
    nu, c_flory = flory_fit(rg, re)
    print(f'  Flory ν = {nu:.3f}')
    fig = plt.figure(figsize=(22, 16))
    gs = GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.36)
    pass
    ax = fig.add_subplot(gs[0, 0])
    cf = ax.contourf(XX_re, YY_re, F_re, levels=16, cmap='coolwarm_r')
    ax.contour(XX_re, YY_re, F_re, levels=8, colors='black', linewidths=0.4, alpha=0.5)
    plt.colorbar(cf, ax=ax, label='F (kJ/mol)', fontsize=15)
    for bi, basin in enumerate(basins_re[:8]):
        c = BASIN_COLORS[bi % len(BASIN_COLORS)]
        ax.scatter(basin['cx'], basin['cy'], marker='*', s=300, color=c, edgecolors='white', lw=1.0, zorder=6)
        ax.text(basin['cx'], basin['cy'], f' B{bi + 1}\n {basin['area']:.0f}%', fontsize=15, color=c, fontweight='bold')
    rg_line = np.linspace(rg.min(), rg.max(), 100)
    re_line = np.exp(c_flory) * rg_line ** nu
    ax.plot(rg_line, re_line, 'w--', lw=1.8, label=f'ν = {nu:.3f}')
    ax.set_xlabel('$R_g$ (Å)', fontsize=15)
    ax.set_ylabel('$R_e$ (Å)', fontsize=15)
    pass
    ax.legend(fontsize=9, framealpha=0.7)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[0, 1])
    basins_k2 = find_basins(XX_k2, YY_k2, F_k2, cutoff=F_CUTOFF)
    cf2 = ax.contourf(XX_k2, YY_k2, F_k2, levels=16, cmap='coolwarm_r')
    ax.contour(XX_k2, YY_k2, F_k2, levels=8, colors='black', linewidths=0.4, alpha=0.5)
    plt.colorbar(cf2, ax=ax, label='F (kJ/mol)', fontsize=15)
    for bi, basin in enumerate(basins_k2[:8]):
        c = BASIN_COLORS[bi % len(BASIN_COLORS)]
        ax.scatter(basin['cx'], basin['cy'], marker='*', s=300, color=c, edgecolors='white', lw=1.0, zorder=6)
        ax.text(basin['cx'], basin['cy'], f' B{bi + 1}\n {basin['area']:.0f}%', fontsize=15, color=c, fontweight='bold')
    ax.set_xlabel('$R_g$ (Å)', fontsize=15)
    ax.set_ylabel('$\\kappa^2$', fontsize=15)
    pass
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[0, 2])
    n_basins = min(len(basins_re), 8)
    b_labels = [f'B{i + 1}' for i in range(n_basins)]
    b_pops = basin_pop[:n_basins]
    b_rg_vals = basin_rg[:n_basins]
    b_colors = [BASIN_COLORS[i] for i in range(n_basins)]
    bars = ax.bar(b_labels, b_pops, color=b_colors, edgecolor='black', lw=0.9, width=0.6)
    for bar, v, rg_v in zip(bars, b_pops, b_rg_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f'{v:.1f}%\nRg={rg_v:.1f}', ha='center', va='bottom', fontsize=15, fontweight='bold')
    ax.set_ylabel('Population (%)', fontsize=15)
    pass
    ax.set_ylim(0, max(b_pops) * 1.3)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[1, 0])
    for bi in range(n_basins):
        if basin_pop[bi] > 0:
            ax.semilogy(q, basin_I[bi], color=BASIN_COLORS[bi], lw=2.2, label=f'B{bi + 1} ({basin_pop[bi]:.0f}%)')
    ax.set_xlabel('q (Å$^{-1}$)', fontsize=15)
    ax.set_ylabel('I(q)/I(0)', fontsize=15)
    pass
    ax.legend(fontsize=9, framealpha=0.7, ncol=2)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[1, 1])
    for bi in range(n_basins):
        if basin_pop[bi] > 0 and basin_rg[bi] > 0:
            x = q * basin_rg[bi]
            ax.plot(x, x ** 2 * basin_I[bi], color=BASIN_COLORS[bi], lw=2.2, label=f'B{bi + 1}')
    ax.set_xlabel('$qR_g$', fontsize=15)
    ax.set_ylabel('$(qR_g)^2 I/I_0$', fontsize=15)
    pass
    ax.legend(fontsize=9, framealpha=0.7, ncol=2)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[1, 2])
    ax.scatter(rg, re, alpha=0.1, s=4, color=cfg['color'], rasterized=True)
    ax.plot(rg_line, re_line, 'k-', lw=2.2, label=f'ν = {nu:.3f}\n(Rg–Re Flory fit)')
    ax.set_xlabel('$R_g$ (Å)', fontsize=15)
    ax.set_ylabel('$R_e$ (Å)', fontsize=15)
    pass
    ax.legend(fontsize=9, framealpha=0.8)
    ax.tick_params(labelsize=9, fontsize=15)
    for i, ax in enumerate(fig.get_axes()):
        ax.text(-0.12, 1.04, panel_labels[i], transform=ax.transAxes, fontsize=15, fontweight='bold')
    out = os.path.join(OUT, f'L5_FEL_decomposition_{tag}.png')
    fig.savefig(out, dpi=600, bbox_inches='tight')
    print(f'Saved: {out}')
    plt.close(fig)
fig_nu, ax_nu = plt.subplots(figsize=(7, 4))
nu_vals = []
nu_labels = []
nu_colors = []
for ff_name, cfg in FF_CONFIG.items():
    rg = read_xvg_col(cfg['rg_file'], stride=STRIDE)
    re = read_xvg_col(cfg['re_file'], stride=STRIDE)
    N = min(len(rg), len(re))
    nu, _ = flory_fit(rg[:N], re[:N])
    nu_vals.append(nu)
    nu_labels.append(ff_name)
    nu_colors.append(cfg['color'])
bars = ax_nu.bar(nu_labels, nu_vals, color=nu_colors, edgecolor='black', lw=0.9, width=0.5)
for bar, v in zip(bars, nu_vals):
    ax_nu.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003, f'ν={v:.3f}', ha='center', va='bottom', fontsize=15, fontweight='bold')
ax_nu.axhline(0.588, color='black', ls='--', lw=1.5, label='ν=0.588 (SAW)')
ax_nu.axhline(0.5, color='gray', ls=':', lw=1.2, label='ν=0.500 (ideal)')
ax_nu.set_ylabel('Flory exponent ν', fontsize=15)
pass
ax_nu.legend(fontsize=9)
ax_nu.tick_params(labelsize=10, fontsize=15)
ax_nu.set_ylim(0, max(nu_vals) * 1.25)
fig_nu.tight_layout()
out_nu = os.path.join(OUT, 'L5_cross_FF_Flory_nu.png')
fig_nu.savefig(out_nu, dpi=600, bbox_inches='tight')
print(f'Saved: {out_nu}')
plt.close(fig_nu)
print('\nLevel 5 complete.')