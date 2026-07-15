"""
MODULE 2: Rg / Ree / SASA Convergence & Conformational Ensemble Analysis
=========================================================================
Reads GROMACS .xvg files from Charmm36/ folder:
  - rg.xvg        → radius of gyration
  - ree.xvg       → end-to-end distance
  - sasa_residue.xvg (or sasa.xvg) → solvent accessible surface area
  - hbnum.xvg     → intra-molecular H-bonds (IDP compactness proxy)

Analyses:
  1. Time series + running mean (convergence check)
  2. Block averaging (error estimation)
  3. Rg vs Ree scatter → IDP scaling law ν
  4. Flory-Huggins scaling exponent ν (R ~ N^ν)
  5. SASA residue-level heatmap
  6. Conformational ensemble statistics (mean, std, skew, kurtosis)
  7. Dimensionality: Rg vs Ree correlation with polymer theory overlay
  8. Persistence / autocorrelation time

Usage:
    python 02_rg_ree_sasa_analysis.py --dir Charmm36/ --output output_analysis/
"""
import argparse
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import pearsonr, skew, kurtosis
from scipy.optimize import curve_fit
warnings.filterwarnings('ignore')
COLORS = {'rg': '#2E86AB', 'ree': '#E84855', 'sasa': '#3BB273', 'hb': '#F4A261', 'purple': '#7B2D8B', 'grey': '#6C757D', 'bg': '#F8F9FA'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelsize': 15, 'axes.titlesize': 15, 'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15, 'figure.dpi': 150, 'axes.facecolor': COLORS['bg'], 'figure.facecolor': 'white'})

def read_xvg(path: str) -> tuple:
    """Parse GROMACS .xvg file. Returns (time, data_columns, ylabel_list)."""
    x_data, y_cols = ([], [])
    ylabels = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith('@ s') and 'legend' in line:
                label = line.split('"')[1] if '"' in line else line
                ylabels.append(label)
            if line.startswith('#') or line.startswith('@'):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    vals = [float(v) for v in parts]
                    x_data.append(vals[0])
                    y_cols.append(vals[1:])
                except ValueError:
                    continue
    x = np.array(x_data)
    y = np.array(y_cols)
    return (x, y, ylabels)

def find_xvg(directory: str, candidates: list) -> str | None:
    """Find first matching file from candidates list in directory."""
    for name in candidates:
        path = os.path.join(directory, name)
        if os.path.exists(path):
            return path
    return None

def block_average(data: np.ndarray, n_blocks: int=10) -> tuple:
    """Return mean, std-error from block averaging."""
    size = len(data) // n_blocks
    if size < 2:
        return (np.mean(data), np.std(data) / np.sqrt(len(data)))
    blocks = [data[i * size:(i + 1) * size].mean() for i in range(n_blocks)]
    return (np.mean(blocks), np.std(blocks) / np.sqrt(n_blocks))

def autocorr_time(data: np.ndarray, max_lag: int=500) -> float:
    """Estimate integrated autocorrelation time."""
    data = data - data.mean()
    c0 = np.dot(data, data) / len(data)
    if c0 == 0:
        return 0
    tau = 0.5
    for lag in range(1, min(max_lag, len(data) // 4)):
        c = np.dot(data[:-lag], data[lag:]) / (len(data) - lag)
        acf = c / c0
        if acf < 0.05:
            break
        tau += acf
    return tau

def plot_convergence(t, data, label, color, unit, output_path):
    """Time series + running mean + block-average convergence."""
    win = max(len(data) // 20, 10)
    running_mean = pd.Series(data).rolling(win, center=True).mean().values
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    pass
    ax = axes[0, 0]
    ax.plot(t / 1000, data, lw=0.6, alpha=0.6, color=color, label=label)
    ax.plot(t / 1000, running_mean, lw=2, color='black', label=f'Running mean (w={win})')
    ax.set_xlabel('Time (ns)', fontsize=15)
    ax.set_ylabel(f'{label} ({unit})', fontsize=15)
    pass
    ax.legend(fontsize=9)
    ax2 = axes[0, 1]
    ax2.hist(data, bins=60, color=color, alpha=0.7, density=True, edgecolor='white')
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(data)
    x_kde = np.linspace(data.min(), data.max(), 300)
    ax2.plot(x_kde, kde(x_kde), 'k-', lw=2)
    ax2.axvline(np.mean(data), color='black', ls='--', lw=1.5, label=f'Mean={np.mean(data):.2f}')
    ax2.axvline(np.median(data), color=COLORS['purple'], ls=':', lw=1.5, label=f'Median={np.median(data):.2f}')
    ax2.set_xlabel(f'{label} ({unit})', fontsize=15)
    ax2.set_ylabel('Density', fontsize=15)
    pass
    sk = skew(data)
    ku = kurtosis(data)
    ax2.text(0.97, 0.97, f'skew={sk:.2f}\nkurtosis={ku:.2f}', transform=ax2.transAxes, va='top', ha='right', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.85))
    ax2.legend(fontsize=9)
    ax3 = axes[1, 0]
    block_sizes = np.unique(np.logspace(1, np.log10(len(data) // 4), 20).astype(int))
    block_errors = []
    for bs in block_sizes:
        n = len(data) // bs
        if n < 2:
            continue
        blk_means = [data[i * bs:(i + 1) * bs].mean() for i in range(n)]
        block_errors.append(np.std(blk_means) / np.sqrt(n))
    ax3.semilogx(block_sizes[:len(block_errors)], block_errors, 'o-', color=color, lw=2)
    ax3.set_xlabel('Block size (frames)', fontsize=15)
    ax3.set_ylabel(f'Std error ({unit})', fontsize=15)
    pass
    ax3.axhline(block_errors[-1] if block_errors else 0, color='red', ls='--', lw=1, label='Converged estimate')
    ax3.legend(fontsize=9)
    ax4 = axes[1, 1]
    cum_mean = np.cumsum(data) / np.arange(1, len(data) + 1)
    cum_std = np.array([data[:i + 1].std() for i in range(0, len(data), max(1, len(data) // 200))])
    t_sub = t[::max(1, len(t) // 200)]
    ax4.plot(t / 1000, cum_mean, color=color, lw=2, label='Cumulative mean')
    final_mean = cum_mean[-1]
    ax4.axhline(final_mean, color='black', ls='--', lw=1, label=f'Final mean = {final_mean:.2f} {unit}')
    ax4.fill_between(t_sub[:len(cum_std)] / 1000, cum_mean[::max(1, len(t) // 200)][:len(cum_std)] - cum_std, cum_mean[::max(1, len(t) // 200)][:len(cum_std)] + cum_std, alpha=0.2, color=color)
    ax4.set_xlabel('Time (ns)', fontsize=15)
    ax4.set_ylabel(f'{label} ({unit})', fontsize=15)
    pass
    ax4.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close()
    tau = autocorr_time(data)
    mean_v, sem_v = block_average(data)
    print(f'  {label}: mean={mean_v:.2f} ± {sem_v:.3f} {unit} | autocorr τ≈{tau:.0f} frames | skew={skew(data):.2f}')
    return {'mean': mean_v, 'sem': sem_v, 'std': data.std(), 'min': data.min(), 'max': data.max(), 'skew': skew(data), 'kurtosis': kurtosis(data), 'tau_acf': tau}

def polymer_scaling(rg_vals, ree_vals, n_residues=None, output_dir='.'):
    """
    For IDP: Ree = b * Rg^α (check vs expected Gaussian ν=0.5, IDP ν≈0.588)
    Also fit Rg ~ N^ν if n_residues given.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    pass
    ax = axes[0]
    ax.scatter(rg_vals, ree_vals, s=3, alpha=0.3, color=COLORS['rg'], rasterized=True)
    try:
        slope, intercept = np.polyfit(rg_vals, ree_vals, 1)
        x_fit = np.linspace(rg_vals.min(), rg_vals.max(), 100)
        ax.plot(x_fit, slope * x_fit + intercept, 'r-', lw=2, label=f'Fit: Ree = {slope:.2f}·Rg + {intercept:.1f}')
    except Exception:
        pass
    x_fit2 = np.linspace(rg_vals.min(), rg_vals.max(), 100)
    ax.plot(x_fit2, np.sqrt(6) * x_fit2, 'k--', lw=1.5, label='Gaussian chain: Ree = √6·Rg')
    ax.set_xlabel('Rg (nm)', fontsize=15)
    ax.set_ylabel('Ree (nm)', fontsize=15)
    pass
    ax.legend(fontsize=9)
    r_val, p_val = pearsonr(rg_vals, ree_vals)
    ax.text(0.03, 0.97, f'Pearson r = {r_val:.3f}', transform=ax.transAxes, va='top', fontsize=15, bbox=dict(boxstyle='round', fc='white'))
    ax2 = axes[1]
    from scipy.stats import gaussian_kde
    xy = np.vstack([rg_vals, ree_vals])
    kde = gaussian_kde(xy, bw_method=0.15)
    xg = np.linspace(rg_vals.min(), rg_vals.max(), 80)
    yg = np.linspace(ree_vals.min(), ree_vals.max(), 80)
    XX, YY = np.meshgrid(xg, yg)
    Z = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
    Z_safe = np.where(Z > 0, Z, Z[Z > 0].min())
    FE = -np.log(Z_safe / Z_safe.max())
    cf = ax2.contourf(XX, YY, FE, levels=20, cmap='RdYlBu_r')
    plt.colorbar(cf, ax=ax2, label='−ln(P) / kT', fontsize=15)
    cs = ax2.contour(XX, YY, FE, levels=8, colors='white', alpha=0.5, linewidths=0.7)
    ax2.set_xlabel('Rg (nm)', fontsize=15)
    ax2.set_ylabel('Ree (nm)', fontsize=15)
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '05_rg_ree_scaling.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  Rg–Ree Pearson r = {r_val:.3f} (p={p_val:.2e})')

def plot_hbonds(t, hb_data, output_dir='.'):
    """Intra-molecular H-bonds: proxy for transient IDP compactness."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    pass
    ax = axes[0]
    ax.plot(t / 1000, hb_data, lw=0.7, alpha=0.6, color=COLORS['hb'])
    win = max(len(hb_data) // 20, 5)
    ax.plot(t / 1000, pd.Series(hb_data).rolling(win, center=True).mean(), 'k-', lw=2, label=f'Running mean (w={win})')
    ax.set_xlabel('Time (ns)', fontsize=15)
    ax.set_ylabel('# H-bonds', fontsize=15)
    pass
    ax.legend(fontsize=9)
    ax2 = axes[1]
    bins = np.arange(hb_data.min() - 0.5, hb_data.max() + 1.5, 1)
    ax2.hist(hb_data, bins=bins, color=COLORS['hb'], alpha=0.8, density=True, edgecolor='white')
    ax2.set_xlabel('# Intra-molecular H-bonds', fontsize=15)
    ax2.set_ylabel('Probability', fontsize=15)
    pass
    ax2.axvline(np.mean(hb_data), color='black', ls='--', label=f'Mean = {np.mean(hb_data):.1f}')
    ax2.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '06_hbonds.png'), bbox_inches='tight', dpi=150)
    plt.close()

def plot_sasa_heatmap(t, sasa_matrix, output_dir='.'):
    """
    Residue-level SASA heatmap.
    sasa_matrix shape: (n_frames, n_residues)
    """
    n_res = sasa_matrix.shape[1]
    if n_res == 0:
        print('  [!] No per-residue SASA data found.')
        return
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    pass
    n_t = min(500, sasa_matrix.shape[0])
    step = max(1, sasa_matrix.shape[0] // n_t)
    sasa_ds = sasa_matrix[::step, :]
    t_ds = t[::step]
    ax = axes[0]
    im = ax.imshow(sasa_ds.T, aspect='auto', cmap='YlOrRd', extent=[t_ds[0] / 1000, t_ds[-1] / 1000, n_res, 0], interpolation='bilinear')
    plt.colorbar(im, ax=ax, label='SASA (nm²)', fontsize=15)
    ax.set_xlabel('Time (ns)', fontsize=15)
    ax.set_ylabel('Residue index', fontsize=15)
    pass
    ax2 = axes[1]
    mean_sasa = sasa_matrix.mean(axis=0)
    std_sasa = sasa_matrix.std(axis=0)
    resids = np.arange(n_res)
    ax2.bar(resids, mean_sasa, color=COLORS['sasa'], alpha=0.7, label='Mean SASA')
    ax2.fill_between(resids, mean_sasa - std_sasa, mean_sasa + std_sasa, alpha=0.3, color=COLORS['sasa'], label='±1 std')
    buried_mask = mean_sasa < 0.1
    if buried_mask.any():
        ax2.scatter(resids[buried_mask], mean_sasa[buried_mask], color=COLORS['rg'], s=15, zorder=5, label=f'Buried (<0.1 nm²): {buried_mask.sum()} res')
    ax2.set_xlabel('Residue index', fontsize=15)
    ax2.set_ylabel('Mean SASA (nm²)', fontsize=15)
    pass
    ax2.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '07_sasa_heatmap.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  SASA heatmap: {n_res} residues, mean total = {mean_sasa.sum():.2f} nm²')

def ensemble_summary_plot(rg_data, ree_data, hb_data, output_dir='.'):
    """Combined IDP ensemble characterization plot."""
    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)
    pass
    all_props = [(rg_data, 'Rg (nm)', COLORS['rg'], gs[0, 0]), (ree_data, 'Ree (nm)', COLORS['ree'], gs[0, 1]), (hb_data, '# H-bonds', COLORS['hb'], gs[0, 2])]
    for data, label, col, gss in all_props:
        ax = fig.add_subplot(gss)
        ax.hist(data, bins=50, color=col, alpha=0.75, density=True, edgecolor='white')
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(data)
        x = np.linspace(data.min(), data.max(), 200)
        ax.plot(x, kde(x), 'k-', lw=2)
        ax.axvline(data.mean(), color='black', ls='--', lw=1.5)
        ax.set_xlabel(label, fontsize=15)
        ax.set_ylabel('Density', fontsize=15)
        pass
        ax.text(0.97, 0.97, f'μ = {data.mean():.2f}\nσ = {data.std():.2f}', transform=ax.transAxes, va='top', ha='right', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.85))
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.scatter(rg_data, ree_data, s=1, alpha=0.2, color=COLORS['purple'], rasterized=True)
    ax4.set_xlabel('Rg (nm)', fontsize=15)
    ax4.set_ylabel('Ree (nm)', fontsize=15)
    pass
    ax5 = fig.add_subplot(gs[1, 1])
    n_min = min(len(rg_data), len(hb_data))
    ax5.scatter(rg_data[:n_min], hb_data[:n_min], s=1, alpha=0.2, color=COLORS['hb'], rasterized=True)
    ax5.set_xlabel('Rg (nm)', fontsize=15)
    ax5.set_ylabel('# H-bonds', fontsize=15)
    pass
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    rows = [['Property', 'Mean', 'Std', 'Min', 'Max'], ['Rg (nm)', f'{rg_data.mean():.3f}', f'{rg_data.std():.3f}', f'{rg_data.min():.2f}', f'{rg_data.max():.2f}'], ['Ree (nm)', f'{ree_data.mean():.3f}', f'{ree_data.std():.3f}', f'{ree_data.min():.2f}', f'{ree_data.max():.2f}'], ['Ree/√6/Rg', f'{(ree_data / (np.sqrt(6) * rg_data)).mean():.3f}', '—', '—', '(Gaussian=1.0)'], ['H-bonds', f'{hb_data.mean():.1f}', f'{hb_data.std():.1f}', f'{hb_data.min():.0f}', f'{hb_data.max():.0f}']]
    tbl = ax6.table(cellText=rows[1:], colLabels=rows[0], cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (r_i, c_i), cell in tbl.get_celld().items():
        if r_i == 0:
            cell.set_facecolor(COLORS['rg'])
            cell.set_text_props(color='white', fontweight='bold')
        elif r_i % 2 == 0:
            cell.set_facecolor('#E8F4FD')
    pass
    plt.savefig(os.path.join(output_dir, '08_ensemble_summary.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print('  Ensemble summary plot saved.')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', default='Charmm36', help='GROMACS output directory')
    parser.add_argument('--output', default='output_analysis', help='Output directory')
    parser.add_argument('--n_residues', type=int, default=None)
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    print(f'\n{'=' * 60}')
    print(f'  IDP Rg / Ree / SASA Ensemble Analysis')
    print(f'  Source: {args.dir}/')
    print(f'  Output: {args.output}/')
    print(f'{'=' * 60}\n')
    stats_all = {}
    rg_path = find_xvg(args.dir, ['rg.xvg', 'Rg.xvg'])
    if rg_path:
        print('[1] Rg analysis...')
        t, y, _ = read_xvg(rg_path)
        rg_data = y[:, 0]
        stats_all['rg'] = plot_convergence(t, rg_data, 'Rg', COLORS['rg'], 'nm', os.path.join(args.output, '01_rg_convergence.png'))
    else:
        print('[!] rg.xvg not found')
        rg_data = None
    ree_path = find_xvg(args.dir, ['ree.xvg', 'Ree.xvg', 'hist_ree.xvg'])
    if ree_path:
        print('\n[2] Ree analysis...')
        t_r, y_r, _ = read_xvg(ree_path)
        ree_alt = find_xvg(args.dir, ['ree.xvg'])
        if ree_alt:
            t_r, y_r, _ = read_xvg(ree_alt)
        ree_data = y_r[:, 0]
        stats_all['ree'] = plot_convergence(t_r, ree_data, 'Ree', COLORS['ree'], 'nm', os.path.join(args.output, '02_ree_convergence.png'))
    else:
        print('[!] ree.xvg not found')
        ree_data = None
    hb_path = find_xvg(args.dir, ['hbnum.xvg', 'hbond.xvg'])
    if hb_path:
        print('\n[3] H-bond analysis...')
        t_h, y_h, _ = read_xvg(hb_path)
        hb_data = y_h[:, 0]
        plot_hbonds(t_h, hb_data, output_dir=args.output)
        stats_all['hbonds'] = {'mean': hb_data.mean(), 'std': hb_data.std()}
        print(f'  H-bonds: {hb_data.mean():.1f} ± {hb_data.std():.1f}')
    else:
        print('[!] hbnum.xvg not found')
        hb_data = None
    sasa_path = find_xvg(args.dir, ['sasa_residue.xvg', 'sasa.xvg', 'area_residue.xvg'])
    if sasa_path:
        print('\n[4] SASA analysis...')
        t_s, y_s, _ = read_xvg(sasa_path)
        if y_s.shape[1] > 1:
            plot_sasa_heatmap(t_s, y_s, output_dir=args.output)
        else:
            stats_all['sasa'] = plot_convergence(t_s, y_s[:, 0], 'SASA', COLORS['sasa'], 'nm²', os.path.join(args.output, '04_sasa_convergence.png'))
    else:
        print('[!] sasa_residue.xvg not found')
    if rg_data is not None and ree_data is not None:
        n_min = min(len(rg_data), len(ree_data))
        print('\n[5] Polymer scaling law...')
        polymer_scaling(rg_data[:n_min], ree_data[:n_min], n_residues=args.n_residues, output_dir=args.output)
        if hb_data is not None:
            n_min2 = min(n_min, len(hb_data))
            print('\n[6] Ensemble summary...')
            ensemble_summary_plot(rg_data[:n_min2], ree_data[:n_min2], hb_data[:n_min2], output_dir=args.output)
    rows = []
    for key, d in stats_all.items():
        row = {'property': key}
        row.update(d)
        rows.append(row)
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(args.output, 'rg_ree_sasa_stats.csv'), index=False)
    print(f'\n{'=' * 60}')
    print(f'  ✓ Ensemble analysis complete! Output: {args.output}/')
    print(f'{'=' * 60}\n')
if __name__ == '__main__':
    main()