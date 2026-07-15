"""
Level 6 — SAXS-Weight Decomposition
=====================================
For each frame, compute χ² against experimental SAXS.
Classify into:
  Best    10% (lowest χ²  — most experiment-compatible)
  Middle  80%
  Worst   10% (highest χ² — most experiment-incompatible)

Then compare structural features across classes:
  • Rg distribution
  • Re distribution
  • κ² (from L3 cache)
  • Secondary structure fractions
  • Contact maps (mean)
  • PCA projection coloured by χ²

Panels
------
A  χ² distribution with Best/Worst highlighted
B  Rg by χ² class
C  Re by χ² class
D  κ² by χ² class
E  SS fractions by χ² class (stacked bar)
F  SAXS of each class vs experiment
G  Kratky of each class
H  PCA coloured by log(χ²)
I  χ² vs Rg scatter
J  χ² vs κ² scatter
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA
import glob, os
from tqdm import tqdm

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUT = 'saxs_results'
os.makedirs(OUT, exist_ok=True)
FF_CONFIG = {'CHARMM36m': {'rg_file': 'charmm36m/rg.xvg', 're_file': 'charmm36m/re.xvg', 'ss_file': 'charmm36m/ss_fraction.xvg', 'saxs_dir': 'charmm36m/crysol_outputs', 'color': '#e41a1c'}, 'Amber99SB-ILDN': {'rg_file': 'amber99sb_ildn/rg.xvg', 're_file': 'amber99sb_ildn/re.xvg', 'ss_file': 'amber99sb_ildn/ss_fraction.xvg', 'saxs_dir': 'amber99sb_ildn/crysol_outputs', 'color': '#377eb8'}, 'Amber99SB-DISP': {'rg_file': 'amber99sb_disp/rg.xvg', 're_file': 'amber99sb_disp/re.xvg', 'ss_file': 'amber99sb_disp/ss_fraction.xvg', 'saxs_dir': 'amber99sb_disp/crysol_outputs', 'color': '#4daf4a'}}
EXP_SAXS_FILE = 'experimental_saxs.dat'
STRIDE = 10
BEST_FRAC = 0.1
WORST_FRAC = 0.1
CLASS_COLORS = {'Best': '#1a9641', 'Middle': '#fdae61', 'Worst': '#d7191c'}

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
    labels = ['helix', 'sheet', 'coil', 'ppii', 'turn', 'bend']
    return {labels[i]: arr[:, i] for i in range(min(len(labels), arr.shape[1]))}

def load_saxs_files(saxs_dir):
    return sorted(glob.glob(os.path.join(saxs_dir, 'frame*.int')), key=lambda x: int(x.split('frame')[1].split('.int')[0]))

def compute_chi2_per_frame(files, q_exp, I_exp, sigma_exp, desc='χ²'):
    """
    Returns array (N_frames,) of reduced χ² against experimental SAXS.
    Uses analytical scale factor c that minimises χ².
    """
    chi2_arr = []
    for f in tqdm(files, desc=desc, leave=False):
        d = np.loadtxt(f, skiprows=1)
        q_c, I_c = (d[:, 0], d[:, 1])
        interp = interp1d(q_c, I_c, bounds_error=False, fill_value=np.nan)
        I_on_exp = interp(q_exp)
        valid = np.isfinite(I_on_exp) & np.isfinite(sigma_exp) & (sigma_exp > 0)
        if valid.sum() < 5:
            chi2_arr.append(np.nan)
            continue
        Ic = I_on_exp[valid]
        Ie = I_exp[valid]
        s = sigma_exp[valid]
        c = np.sum(Ic * Ie / s ** 2) / np.sum(Ic ** 2 / s ** 2)
        chi2_arr.append(np.sum(((c * Ic - Ie) / s) ** 2) / valid.sum())
    return np.array(chi2_arr)

def load_all_saxs(files, desc=''):
    q = np.loadtxt(files[0], skiprows=1)[:, 0]
    mat = np.zeros((len(files), len(q)))
    for i, f in enumerate(tqdm(files, desc=desc, leave=False)):
        d = np.loadtxt(f, skiprows=1)
        I = d[:, 1]
        mat[i] = I / I[0] if I[0] > 0 else I
    return (q, mat)
exp = np.loadtxt(EXP_SAXS_FILE)
q_exp = exp[:, 0]
I_exp = exp[:, 1]
sigma_exp = exp[:, 2] if exp.shape[1] > 2 else np.ones_like(I_exp) * I_exp.max() * 0.05
ff_names = list(FF_CONFIG.keys())
panel_labels = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
for ff_name in ff_names:
    cfg = FF_CONFIG[ff_name]
    tag = ff_name.replace(' ', '_')
    print(f'\n{'=' * 55}\n  {ff_name}\n{'=' * 55}')
    rg = read_xvg_col(cfg['rg_file'], stride=STRIDE)
    re = read_xvg_col(cfg['re_file'], stride=STRIDE)
    ss = parse_ss_xvg(cfg['ss_file'], stride=STRIDE)
    files = load_saxs_files(cfg['saxs_dir'])
    cache = os.path.join(OUT, f'L3_shape_{tag}.npz')
    if os.path.exists(cache):
        k2 = np.load(cache)['k2']
    else:
        print(f'  ⚠  Level 3 cache missing — κ² unavailable for {ff_name}')
        k2 = None
    N = min(len(rg), len(re), len(files))
    if k2 is not None:
        N = min(N, len(k2))
        k2 = k2[:N]
    rg = rg[:N]
    re = re[:N]
    files = files[:N]
    for k in ss:
        ss[k] = ss[k][:N]
    chi2_cache = os.path.join(OUT, f'L6_chi2_{tag}.npy')
    if os.path.exists(chi2_cache):
        print('  Loading cached χ² ...')
        chi2_arr = np.load(chi2_cache)[:N]
    else:
        chi2_arr = compute_chi2_per_frame(files, q_exp, I_exp, sigma_exp, desc=f'{ff_name} χ²')
        np.save(chi2_cache, chi2_arr)
    valid_mask = np.isfinite(chi2_arr)
    sorted_chi2 = np.sort(chi2_arr[valid_mask])
    best_thresh = np.percentile(chi2_arr[valid_mask], BEST_FRAC * 100)
    worst_thresh = np.percentile(chi2_arr[valid_mask], (1 - WORST_FRAC) * 100)
    masks = {'Best': chi2_arr <= best_thresh, 'Middle': (chi2_arr > best_thresh) & (chi2_arr < worst_thresh), 'Worst': chi2_arr >= worst_thresh}
    print(f'  Best  χ² ≤ {best_thresh:.3f}  ({masks['Best'].sum()} frames)')
    print(f'  Worst χ² ≥ {worst_thresh:.3f} ({masks['Worst'].sum()} frames)')
    q, I_mat = load_all_saxs(files, desc=f'{ff_name} SAXS')
    class_I = {cls: I_mat[mask].mean(axis=0) if mask.sum() > 0 else np.zeros(len(q)) for cls, mask in masks.items()}
    pca = PCA(n_components=5)
    coords = pca.fit_transform(I_mat)
    var = pca.explained_variance_ratio_ * 100
    fig = plt.figure(figsize=(24, 20))
    gs = GridSpec(4, 3, figure=fig, hspace=0.46, wspace=0.36)
    pass
    ax = fig.add_subplot(gs[0, 0])
    log_chi2 = np.log10(chi2_arr[valid_mask])
    ax.hist(log_chi2, bins=80, color='lightgray', edgecolor='black', lw=0.4, density=True)
    ax.axvline(np.log10(best_thresh), color=CLASS_COLORS['Best'], lw=2.0, ls='--', label=f'Best {BEST_FRAC * 100:.0f}%')
    ax.axvline(np.log10(worst_thresh), color=CLASS_COLORS['Worst'], lw=2.0, ls='--', label=f'Worst {WORST_FRAC * 100:.0f}%')
    ax.fill_betweenx([0, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1], log_chi2.min(), np.log10(best_thresh), color=CLASS_COLORS['Best'], alpha=0.18)
    ax.fill_betweenx([0, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1], np.log10(worst_thresh), log_chi2.max(), color=CLASS_COLORS['Worst'], alpha=0.18)
    ax.set_xlabel('$\\log_{10}(\\chi^2)$', fontsize=15)
    ax.set_ylabel('Density', fontsize=15)
    pass
    ax.legend(fontsize=9, framealpha=0.7)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[0, 1])
    rg_data = [rg[masks[cls]] for cls in ['Best', 'Middle', 'Worst']]
    bp = ax.boxplot(rg_data, labels=['Best', 'Middle', 'Worst'], patch_artist=True, notch=True, medianprops=dict(color='black', lw=2))
    for patch, cls in zip(bp['boxes'], ['Best', 'Middle', 'Worst']):
        patch.set_facecolor(CLASS_COLORS[cls])
        patch.set_alpha(0.75)
    ax.set_ylabel('$R_g$ (Å)', fontsize=15)
    pass
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[0, 2])
    re_data = [re[masks[cls]] for cls in ['Best', 'Middle', 'Worst']]
    bp2 = ax.boxplot(re_data, labels=['Best', 'Middle', 'Worst'], patch_artist=True, notch=True, medianprops=dict(color='black', lw=2))
    for patch, cls in zip(bp2['boxes'], ['Best', 'Middle', 'Worst']):
        patch.set_facecolor(CLASS_COLORS[cls])
        patch.set_alpha(0.75)
    ax.set_ylabel('$R_e$ (Å)', fontsize=15)
    pass
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[1, 0])
    if k2 is not None:
        k2_data = [k2[masks[cls]] for cls in ['Best', 'Middle', 'Worst']]
        bp3 = ax.boxplot(k2_data, labels=['Best', 'Middle', 'Worst'], patch_artist=True, notch=True, medianprops=dict(color='black', lw=2))
        for patch, cls in zip(bp3['boxes'], ['Best', 'Middle', 'Worst']):
            patch.set_facecolor(CLASS_COLORS[cls])
            patch.set_alpha(0.75)
        ax.set_ylabel('$\\kappa^2$', fontsize=15)
        pass
    else:
        ax.text(0.5, 0.5, 'κ² not available\n(run Level 3 first)', ha='center', va='center', transform=ax.transAxes, fontsize=15)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[1, 1])
    ss_types = ['helix', 'sheet', 'coil', 'ppii']
    ss_clrs = ['#d62728', '#1f77b4', '#2ca02c', '#9467bd']
    available = [s for s in ss_types if s in ss]
    x_pos = np.arange(3)
    bottoms = np.zeros(3)
    cls_list = ['Best', 'Middle', 'Worst']
    for si, stype in enumerate(available):
        vals = [ss[stype][masks[cls]].mean() if masks[cls].sum() > 0 else 0 for cls in cls_list]
        ax.bar(x_pos, vals, bottom=bottoms, color=ss_clrs[si], edgecolor='white', lw=0.8, label=stype.capitalize())
        bottoms += np.array(vals)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cls_list)
    ax.set_ylabel('Mean SS fraction', fontsize=15)
    pass
    ax.legend(fontsize=9, loc='upper right', framealpha=0.7)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[1, 2])
    interp_exp = interp1d(q_exp, I_exp, bounds_error=False, fill_value=np.nan)
    I_exp_on_q = interp_exp(q)
    I_exp_norm = I_exp_on_q / np.nanmax(I_exp_on_q)
    ax.semilogy(q, I_exp_norm, 'k-', lw=2.5, label='Experiment', zorder=5)
    for cls, I in class_I.items():
        if I.any():
            ax.semilogy(q, I, color=CLASS_COLORS[cls], lw=2.0, ls='--', label=cls, alpha=0.85)
    ax.set_xlabel('q (Å$^{-1}$)', fontsize=15)
    ax.set_ylabel('I(q)/I(0)', fontsize=15)
    pass
    ax.legend(fontsize=9, framealpha=0.7)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[2, 0])
    for cls, mask in masks.items():
        rg_s = rg[mask].mean() if mask.sum() > 0 else rg.mean()
        I = class_I[cls]
        if I.any():
            x = q * rg_s
            ax.plot(x, x ** 2 * I, color=CLASS_COLORS[cls], lw=2.5, label=cls)
    ax.set_xlabel('$qR_g$', fontsize=15)
    ax.set_ylabel('$(qR_g)^2 I/I_0$', fontsize=15)
    pass
    ax.legend(fontsize=9, framealpha=0.7)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[2, 1])
    log_chi2_all = np.where(valid_mask, np.log10(chi2_arr), np.nan)
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=log_chi2_all, cmap='RdYlGn_r', alpha=0.35, s=8, rasterized=True, vmin=np.nanpercentile(log_chi2_all, 2), vmax=np.nanpercentile(log_chi2_all, 98))
    plt.colorbar(sc, ax=ax, label='$\\log_{10}(\\chi^2)$', fontsize=15)
    for cls, mask in masks.items():
        if mask.sum() > 5:
            ax.scatter(coords[mask, 0].mean(), coords[mask, 1].mean(), marker='*', s=280, color=CLASS_COLORS[cls], edgecolors='black', lw=0.8, zorder=6, label=cls)
    ax.set_xlabel(f'PC1 ({var[0]:.1f}%)', fontsize=15)
    ax.set_ylabel(f'PC2 ({var[1]:.1f}%)', fontsize=15)
    pass
    ax.legend(fontsize=9, framealpha=0.7, title='χ² class', title_fontsize=7)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[2, 2])
    for cls, mask in masks.items():
        ax.scatter(rg[mask], np.log10(chi2_arr[mask]), color=CLASS_COLORS[cls], alpha=0.3, s=6, label=cls, rasterized=True)
    ax.set_xlabel('$R_g$ (Å)', fontsize=15)
    ax.set_ylabel('$\\log_{10}(\\chi^2)$', fontsize=15)
    pass
    ax.legend(fontsize=9, framealpha=0.7)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[3, 0])
    if k2 is not None:
        for cls, mask in masks.items():
            ax.scatter(k2[mask], np.log10(chi2_arr[mask]), color=CLASS_COLORS[cls], alpha=0.3, s=6, label=cls, rasterized=True)
        ax.set_xlabel('$\\kappa^2$', fontsize=15)
        ax.set_ylabel('$\\log_{10}(\\chi^2)$', fontsize=15)
        pass
        ax.legend(fontsize=9, framealpha=0.7)
    else:
        ax.text(0.5, 0.5, 'κ² not available', ha='center', va='center', transform=ax.transAxes, fontsize=15)
    ax.tick_params(labelsize=9, fontsize=15)
    ax = fig.add_subplot(gs[3, 1:])
    ax.axis('off')
    rows = []
    header = ['Class', 'N frames', 'χ² median', '⟨Rg⟩ (Å)', '⟨Re⟩ (Å)', 'Helix', 'Sheet', 'Coil']
    for cls, mask in masks.items():
        if mask.sum() == 0:
            continue
        row = [cls, str(mask.sum()), f'{np.nanmedian(chi2_arr[mask]):.3f}', f'{rg[mask].mean():.2f} ± {rg[mask].std():.2f}', f'{re[mask].mean():.2f} ± {re[mask].std():.2f}', f'{ss.get('helix', np.zeros(N))[mask].mean() * 100:.1f}%', f'{ss.get('sheet', np.zeros(N))[mask].mean() * 100:.1f}%', f'{ss.get('coil', np.zeros(N))[mask].mean() * 100:.1f}%']
        rows.append(row)
    tbl = ax.table(cellText=rows, colLabels=header, cellLoc='center', loc='center', bbox=[0.0, 0.0, 1.0, 1.0])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (ri, ci2), cell in tbl.get_celld().items():
        if ri == 0:
            cell.set_facecolor('#2c3e50')
            cell.set_text_props(color='white', fontweight='bold')
        elif rows[ri - 1][0] in CLASS_COLORS:
            cell.set_facecolor(CLASS_COLORS[rows[ri - 1][0]] + '40')
    pass
    for i, ax_obj in enumerate(fig.get_axes()):
        if i < 26:
            ax_obj.text(-0.12, 1.04, panel_labels[i], transform=ax_obj.transAxes, fontsize=15, fontweight='bold')
    out = os.path.join(OUT, f'L6_SAXS_weight_decomposition_{tag}.png')
    fig.savefig(out, dpi=600, bbox_inches='tight')
    print(f'Saved: {out}')
    plt.close(fig)
print('\nLevel 6 complete.')