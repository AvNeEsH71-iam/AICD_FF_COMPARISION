"""
AUTOCORRELATION MAP FOR IDP MD SIMULATIONS
==========================================
Produces visual "maps" of autocorrelation across:
  1. Per-observable ACF map   — each row = one FF, columns = lag time
  2. τ_int bar chart          — compare FF decorrelation speeds
  3. N_eff heatmap            — FF × observable convergence quality
  4. Convergence timeline     — how N_eff grows with simulation length
  5. Block-SEM plateau map    — visual of where error plateaus per FF

Input: rg.xvg, ree.xvg, hbnum.xvg from each FF directory
Usage:
    python autocorrelation_map.py         --dirs Charmm36 Amber99-DiSP Amber99SB-ILDN         --output autocorr_maps/         --dt_ps 10
"""
import argparse, os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import ks_2samp, gaussian_kde
from scipy.optimize import curve_fit
warnings.filterwarnings('ignore')
FF_COLORS = {'Charmm36': '#2E86AB', 'Amber99-DiSP': '#E84855', 'Amber99SB-ILDN': '#3BB273', '3_ff': '#F4A261'}
FALLBACK = ['#2E86AB', '#E84855', '#3BB273', '#F4A261', '#7B2D8B', '#264653']
CMAP_CONV = LinearSegmentedColormap.from_list('conv', ['#C0392B', '#E67E22', '#F1C40F', '#2ECC71', '#1A5276'])
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelsize': 15, 'axes.titlesize': 15, 'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15, 'figure.dpi': 150, 'axes.facecolor': '#F8F9FA', 'figure.facecolor': 'white'})

def read_xvg(path):
    x, y = ([], [])
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if s.startswith('#') or s.startswith('@'):
                continue
            parts = s.split()
            if len(parts) >= 2:
                try:
                    x.append(float(parts[0]))
                    y.append([float(v) for v in parts[1:]])
                except ValueError:
                    pass
    return (np.array(x), np.array(y))

def find_xvg(d, names):
    for n in names:
        p = os.path.join(d, n)
        if os.path.exists(p):
            return p
    return None

def compute_acf(data, max_lag=None):
    """Normalized ACF via Wiener-Khinchin (FFT). C(0)=1."""
    x = data - data.mean()
    N = len(x)
    if max_lag is None:
        max_lag = N // 2
    sz = 1
    while sz < 2 * N:
        sz <<= 1
    F = np.fft.rfft(x, n=sz)
    psd = F * np.conj(F)
    c = np.fft.irfft(psd)[:N]
    c /= x.var() * N + 1e-30
    return c[:max_lag]

def tau_int(acf_vals, cutoff=0.05):
    """Integrated autocorrelation time with automatic windowing."""
    w = len(acf_vals)
    for i in range(1, len(acf_vals)):
        if abs(acf_vals[i]) < cutoff:
            w = i
            break
    return (max(0.5 + float(np.sum(acf_vals[1:w])), 0.5), w)

def block_sem(data, n_points=50):
    """SEM vs block size. Returns (block_sizes, sems, plateau_sem)."""
    N = len(data)
    bmax = N // 5
    bs = np.unique(np.logspace(0, np.log10(max(bmax, 2)), n_points).astype(int))
    sems = []
    for b in bs:
        k = N // b
        if k < 3:
            sems.append(np.nan)
            continue
        bm = [data[i * b:(i + 1) * b].mean() for i in range(k)]
        sems.append(np.std(bm, ddof=1) / np.sqrt(k))
    sems = np.array(sems)
    v = ~np.isnan(sems)
    plat = np.median(sems[v][-max(3, v.sum() // 5):]) if v.any() else np.nan
    return (bs[v], sems[v], plat)

def plot_acf_map(all_data, dt_ps, output_dir):
    """
    ACF map: rows = force fields, columns = observables.
    Each cell = ACF curve.  Color of curve = FF.
    A heatmap strip below each panel shows ACF value as color vs lag.
    """
    obs_list = list(list(all_data.values())[0].keys())
    ff_list = list(all_data.keys())
    n_obs = len(obs_list)
    n_ff = len(ff_list)
    fig, axes = plt.subplots(n_ff, n_obs, figsize=(5 * n_obs, 3.5 * n_ff), squeeze=False)
    pass
    for row, ff in enumerate(ff_list):
        color = FF_COLORS.get(ff, FALLBACK[row % len(FALLBACK)])
        for col, obs in enumerate(obs_list):
            ax = axes[row, col]
            if obs not in all_data[ff]:
                ax.text(0.5, 0.5, 'no data', ha='center', va='center', transform=ax.transAxes, fontsize=15, color='grey')
                continue
            data = all_data[ff][obs]
            N = len(data)
            max_lag = min(N // 2, 3000)
            acf_v = compute_acf(data, max_lag)
            ti, w = tau_int(acf_v)
            N_eff = N / (2 * ti)
            lags_ns = np.arange(max_lag) * dt_ps / 1000
            ax.plot(lags_ns, acf_v, color=color, lw=1.8, alpha=0.9)
            ax.axhline(0, color='black', lw=0.7)
            ax.axhline(1 / np.e, color='#3BB273', lw=1.2, ls='--', alpha=0.7)
            ax.axhline(0.05, color='grey', lw=0.8, ls=':', alpha=0.7)
            ax.fill_between(lags_ns[:w], 0, acf_v[:w], alpha=0.15, color=color)
            ax.axvline(w * dt_ps / 1000, color=color, lw=1.2, ls=':', alpha=0.6)
            xlim = min(w * 5 * dt_ps / 1000, lags_ns[-1])
            ax.set_xlim(0, xlim)
            ax.set_ylim(-0.2, 1.05)
            if row == 0:
                pass
            if col == 0:
                ax.set_ylabel(ff, fontsize=15)
            if row == n_ff - 1:
                ax.set_xlabel('Lag τ (ns)', fontsize=15)
            conv_color = '#2ECC71' if N_eff >= 25 else '#E74C3C'
            ax.text(0.97, 0.97, f'τ_int = {ti * dt_ps / 1000:.3f} ns\nN_eff = {N_eff:.0f}', transform=ax.transAxes, va='top', ha='right', fontsize=15, color=conv_color, fontweight='bold', bbox=dict(boxstyle='round', fc='white', alpha=0.85, ec=conv_color, lw=0.8))
    plt.tight_layout()
    out = os.path.join(output_dir, 'map1_acf_per_ff_obs.png')
    plt.savefig(out, bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  Map 1 saved: {out}')

def plot_tau_bars(results, dt_ps, output_dir):
    """
    Grouped bar chart: x = observable, groups = FF.
    Bar height = τ_int in ns.  Color = FF.
    Horizontal line at 'simulation_length / 50' = minimum required τ_int.
    """
    ff_list = list(results.keys())
    obs_list = sorted({ob for r in results.values() for ob in r})
    n_obs = len(obs_list)
    n_ff = len(ff_list)
    w = 0.8 / n_ff
    x = np.arange(n_obs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    pass
    ax = axes[0]
    for i, ff in enumerate(ff_list):
        color = FF_COLORS.get(ff, FALLBACK[i])
        vals = [results[ff].get(ob, {}).get('tau_int_ns', 0) for ob in obs_list]
        bars = ax.bar(x + i * w - 0.4 + w / 2, vals, w * 0.88, color=color, alpha=0.85, edgecolor='white', label=ff)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002, f'{v:.3f}', ha='center', fontsize=15, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(obs_list, rotation=15)
    ax.set_ylabel('τ_int (ns)', fontsize=15)
    pass
    ax.legend(fontsize=9)
    ax.text(0.03, 0.97, 'Shorter τ_int → more independent\nsamples per ns of simulation', transform=ax.transAxes, va='top', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.85))
    ax2 = axes[1]
    for i, ff in enumerate(ff_list):
        color = FF_COLORS.get(ff, FALLBACK[i])
        vals = [results[ff].get(ob, {}).get('N_eff', 0) for ob in obs_list]
        ax2.bar(x + i * w - 0.4 + w / 2, vals, w * 0.88, color=color, alpha=0.85, edgecolor='white', label=ff)
    ax2.axhline(25, color='black', ls='--', lw=1.8, label='N_eff = 25 (Sokal criterion)')
    ax2.axhline(50, color='grey', ls=':', lw=1.2, label='N_eff = 50')
    ax2.set_xticks(x)
    ax2.set_xticklabels(obs_list, rotation=15)
    ax2.set_ylabel('N_eff (independent samples)', fontsize=15)
    pass
    ax2.legend(fontsize=9)
    plt.tight_layout()
    out = os.path.join(output_dir, 'map2_tau_neff_bars.png')
    plt.savefig(out, bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  Map 2 saved: {out}')

def plot_neff_heatmap(results, output_dir):
    """
    Color-coded table: rows = FF, cols = observable.
    Green = converged, red = not.
    Annotated with N_eff value AND pass/fail.
    """
    ff_list = list(results.keys())
    obs_list = sorted({ob for r in results.values() for ob in r})
    n_ff = len(ff_list)
    n_obs = len(obs_list)
    neff_mat = np.full((n_ff, n_obs), np.nan)
    tau_mat = np.full((n_ff, n_obs), np.nan)
    for i, ff in enumerate(ff_list):
        for j, ob in enumerate(obs_list):
            r = results[ff].get(ob, {})
            neff_mat[i, j] = r.get('N_eff', np.nan)
            tau_mat[i, j] = r.get('tau_int_ns', np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(max(8, n_obs * 2.5), max(4, n_ff * 1.6 + 2)))
    pass
    for ax, mat, title, cmap, vmin, vmax, fmt, thresh in [(axes[0], neff_mat, 'N_eff (independent samples)\nGreen ≥ 25 = converged', CMAP_CONV, 0, 200, '{:.0f}', 25), (axes[1], tau_mat, 'τ_int (ns)\nGreen = fast decorrelation', 'RdYlGn_r', 0, np.nanmax(tau_mat) if not np.all(np.isnan(tau_mat)) else 1, '{:.3f}', None)]:
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
        plt.colorbar(im, ax=ax, shrink=0.85, fontsize=15)
        ax.set_xticks(range(n_obs))
        ax.set_xticklabels(obs_list, rotation=30, ha='right', fontsize=11)
        ax.set_yticks(range(n_ff))
        ax.set_yticklabels(ff_list, fontsize=11)
        pass
        for i in range(n_ff):
            for j in range(n_obs):
                v = mat[i, j]
                if np.isnan(v):
                    continue
                txt = fmt.format(v)
                if thresh is not None:
                    sym = ' ✓' if v >= thresh else ' ✗'
                    txt += sym
                c = 'white' if vmax > 0 and v < vmax * 0.35 else 'black'
                ax.text(j, i, txt, ha='center', va='center', fontsize=15, fontweight='bold', color=c)
    plt.tight_layout()
    out = os.path.join(output_dir, 'map3_convergence_heatmap.png')
    plt.savefig(out, bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  Map 3 saved: {out}')

def plot_convergence_timeline(all_data, dt_ps, output_dir):
    """
    For each observable: plot N_eff(T) as a function of how many ns
    of trajectory are used.  Shows when/whether each FF converges.
    """
    obs_list = list(list(all_data.values())[0].keys())
    ff_list = list(all_data.keys())
    n_obs = len(obs_list)
    fig, axes = plt.subplots(1, n_obs, figsize=(6 * n_obs, 5), squeeze=False)
    pass
    for col, obs in enumerate(obs_list):
        ax = axes[0, col]
        for row, ff in enumerate(ff_list):
            if obs not in all_data[ff]:
                continue
            color = FF_COLORS.get(ff, FALLBACK[row])
            data = all_data[ff][obs]
            N = len(data)
            checkpoints = np.unique(np.linspace(max(200, N // 20), N, 20).astype(int))
            t_ns_pts = checkpoints * dt_ps / 1000
            neff_pts = []
            for cp in checkpoints:
                sub = data[:cp]
                ml = min(cp // 2, 2000)
                ac = compute_acf(sub, max_lag=ml)
                ti, _ = tau_int(ac)
                neff_pts.append(cp / (2 * ti))
            ax.plot(t_ns_pts, neff_pts, 'o-', color=color, lw=2, ms=4, label=ff)
        ax.axhline(25, color='black', ls='--', lw=1.5, label='N_eff=25')
        ax.axhline(50, color='grey', ls=':', lw=1, label='N_eff=50')
        ax.set_xlabel('Simulation length (ns)', fontsize=15)
        ax.set_ylabel('N_eff', fontsize=15)
        pass
        ax.set_ylim(0)
        ax.legend(fontsize=9)
        ax.text(0.03, 0.97, 'Plateau = converged\nStill rising = need more time', transform=ax.transAxes, va='top', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.85))
    plt.tight_layout()
    out = os.path.join(output_dir, 'map4_convergence_timeline.png')
    plt.savefig(out, bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  Map 4 saved: {out}')

def plot_block_sem_map(all_data, dt_ps, output_dir):
    """
    For each observable: overlay block-SEM curves for all FFs.
    The earlier and lower the plateau, the better.
    """
    obs_list = list(list(all_data.values())[0].keys())
    ff_list = list(all_data.keys())
    n_obs = len(obs_list)
    fig, axes = plt.subplots(1, n_obs, figsize=(6 * n_obs, 5), squeeze=False)
    pass
    for col, obs in enumerate(obs_list):
        ax = axes[0, col]
        for row, ff in enumerate(ff_list):
            if obs not in all_data[ff]:
                continue
            color = FF_COLORS.get(ff, FALLBACK[row])
            data = all_data[ff][obs]
            bs, sems, plat = block_sem(data)
            bs_ns = bs * dt_ps / 1000
            ax.semilogx(bs_ns, sems, 'o-', color=color, ms=3, lw=1.8, label=f'{ff} (σ={plat:.4f})')
            ax.axhline(plat, color=color, ls='--', lw=1, alpha=0.5)
        ax.set_xlabel('Block size (ns)', fontsize=15)
        ax.set_ylabel('SEM', fontsize=15)
        pass
        ax.legend(fontsize=9)
        ax.text(0.03, 0.97, 'Lower plateau = smaller true error\nPlateau at smaller block size = shorter τ_int', transform=ax.transAxes, va='top', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.85))
    plt.tight_layout()
    out = os.path.join(output_dir, 'map5_block_sem_plateau.png')
    plt.savefig(out, bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  Map 5 saved: {out}')

def plot_split_half_map(all_data, dt_ps, output_dir):
    """
    For each FF × observable: overlay first-half vs second-half distribution.
    Good convergence: curves overlap.  Not converged: they differ.
    """
    obs_list = list(list(all_data.values())[0].keys())
    ff_list = list(all_data.keys())
    n_ff = len(ff_list)
    n_obs = len(obs_list)
    fig, axes = plt.subplots(n_ff, n_obs, figsize=(5 * n_obs, 3.5 * n_ff), squeeze=False)
    pass
    ks_matrix = np.full((n_ff, n_obs), np.nan)
    for row, ff in enumerate(ff_list):
        color = FF_COLORS.get(ff, FALLBACK[row])
        for col, obs in enumerate(obs_list):
            ax = axes[row, col]
            if obs not in all_data[ff]:
                ax.text(0.5, 0.5, 'no data', ha='center', va='center', transform=ax.transAxes, fontsize=15)
                continue
            data = all_data[ff][obs]
            half = len(data) // 2
            first = data[:half]
            second = data[half:]
            ks_stat, ks_p = ks_2samp(first, second)
            ks_matrix[row, col] = ks_p
            for subset, label, alpha, ls in [(first, 'First half', 0.7, '-'), (second, 'Second half', 0.7, '--')]:
                try:
                    kde = gaussian_kde(subset)
                    x = np.linspace(data.min(), data.max(), 200)
                    ax.plot(x, kde(x), ls=ls, lw=2, color=color, alpha=alpha, label=label)
                    ax.fill_between(x, 0, kde(x), alpha=0.08, color=color)
                except Exception:
                    pass
            converged = ks_p > 0.05
            verdict = '✓ converged' if converged else '✗ not converged'
            vc = '#1A7A43' if converged else '#C0392B'
            ax.text(0.97, 0.97, f'KS p = {ks_p:.4f}\n{verdict}', transform=ax.transAxes, va='top', ha='right', fontsize=15, color=vc, fontweight='bold', bbox=dict(boxstyle='round', fc='white', alpha=0.85, ec=vc, lw=0.8))
            if row == 0:
                pass
            if col == 0:
                ax.set_ylabel(ff, fontsize=15)
            if row == n_ff - 1:
                ax.set_xlabel('Value', fontsize=15)
            ax.legend(fontsize=9)
    plt.tight_layout()
    out = os.path.join(output_dir, 'map6_split_half_ks.png')
    plt.savefig(out, bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  Map 6 saved: {out}')
    df = pd.DataFrame(ks_matrix, index=ff_list, columns=obs_list)
    df.to_csv(os.path.join(output_dir, 'ks_pvalue_matrix.csv'))

def main():
    parser = argparse.ArgumentParser(description='Autocorrelation maps for multi-FF IDP convergence')
    parser.add_argument('--dirs', nargs='+', default=['Charmm36', 'Amber99-DiSP', 'Amber99SB-ILDN'])
    parser.add_argument('--output', default='autocorr_maps')
    parser.add_argument('--dt_ps', type=float, default=10.0, help='ps between saved frames (default 10)')
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    OBSERVABLES = {'Rg (nm)': (['rg.xvg'], 0, 1.0), 'Ree (nm)': (['ree.xvg'], 0, 1.0), 'Hbonds': (['hbnum.xvg'], 0, 1.0)}
    print(f'\n{'=' * 60}')
    print(f'  Autocorrelation Map Generator')
    print(f'  FFs: {args.dirs}')
    print(f'{'=' * 60}\n')
    all_data = {}
    results = {}
    for ff_dir in args.dirs:
        ff = os.path.basename(ff_dir.rstrip('/'))
        all_data[ff] = {}
        results[ff] = {}
        if not os.path.isdir(ff_dir):
            print(f'  [!] {ff_dir} not found — skipping.')
            continue
        for obs, (cands, col, scale) in OBSERVABLES.items():
            path = find_xvg(ff_dir, cands)
            if path is None:
                continue
            t, y = read_xvg(path)
            data = y[:, col] * scale
            all_data[ff][obs] = data
            N = len(data)
            max_lag = min(N // 2, 3000)
            acf_v = compute_acf(data, max_lag)
            ti, w = tau_int(acf_v)
            N_eff = N / (2 * ti)
            _, _, plat = block_sem(data)
            half = N // 2
            _, ks_p = ks_2samp(data[:half], data[half:])
            results[ff][obs] = {'tau_int_ns': ti * args.dt_ps / 1000, 'N_eff': N_eff, 'sem_plateau': plat, 'ks_p': ks_p}
            print(f'  {ff:20s} | {obs:12s} | τ_int={ti * args.dt_ps / 1000:.3f} ns | N_eff={N_eff:.0f} | KS p={ks_p:.4f}')
    if not all_data or all((not v for v in all_data.values())):
        print('[!] No data loaded. Check --dirs paths.')
        return
    print('\n─── Generating maps ───')
    plot_acf_map(all_data, args.dt_ps, args.output)
    plot_tau_bars(results, args.dt_ps, args.output)
    plot_neff_heatmap(results, args.output)
    plot_convergence_timeline(all_data, args.dt_ps, args.output)
    plot_block_sem_map(all_data, args.dt_ps, args.output)
    plot_split_half_map(all_data, args.dt_ps, args.output)
    rows = []
    for ff, obs_dict in results.items():
        for obs, r in obs_dict.items():
            rows.append({'ff': ff, 'observable': obs, **r})
    pd.DataFrame(rows).to_csv(os.path.join(args.output, 'autocorr_summary.csv'), index=False)
    print(f'\n{'=' * 60}')
    print('  SUMMARY')
    print(f'{'=' * 60}')
    for ff, obs_dict in results.items():
        for obs, r in obs_dict.items():
            conv = '✓' if r['N_eff'] >= 25 and r['ks_p'] > 0.05 else '✗'
            print(f'  {conv} {ff:20s} | {obs:12s} | N_eff={r['N_eff']:.0f}  τ={r['tau_int_ns']:.3f} ns')
    print(f'\n  Outputs saved to: {args.output}/')
    print(f'{'=' * 60}\n')
if __name__ == '__main__':
    main()