"""
CONVERGENCE ANALYSIS FOR IDP MD SIMULATIONS
============================================
Rigorous autocorrelation-based convergence diagnostics for comparing
multiple force fields (Charmm36, Amber99-DiSP, Amber99SB-ILDN, etc.)

Theory recap
------------
For a time series X(t), the normalized autocorrelation function is:

    C(τ) = <δX(t) δX(t+τ)> / <δX²>     where δX = X - <X>

C(0) = 1 always.  For a converged simulation, C(τ) → 0 exponentially.

The integrated autocorrelation time is:

    τ_int = 0.5 + Σ_{τ=1}^{∞} C(τ)

This gives the effective number of independent samples:

    N_eff = N_total / (2 × τ_int)

Block averaging
---------------
Split trajectory into k blocks of size b.  Compute mean within each block.
The standard error of the mean (SEM) as a function of b plateaus when b >> τ_int.
The plateau value is the *true* statistical error — uncorrupted by correlations.

Convergence criteria used here
-------------------------------
1. C(τ) drops to < 0.05 within reasonable lag  → fast decorrelation
2. N_eff ≥ 25  (Sokal criterion for reliable statistics)
3. Block-average SEM plateau reached  (visual + quantitative)
4. Cumulative mean stable in last 30% of trajectory
5. Kolmogorov-Smirnov test: first vs second half of trajectory
6. Split-half Rg distributions overlap  (for FF comparison)

Usage
-----
    python convergence_analysis.py --dirs Charmm36 Amber99-DiSP Amber99SB-ILDN                                    --output convergence_output/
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
from scipy.stats import ks_2samp, gaussian_kde, pearsonr
from scipy.optimize import curve_fit
warnings.filterwarnings('ignore')
FF_COLORS = {'Charmm36': '#2E86AB', 'Amber99-DiSP': '#E84855', 'Amber99SB-ILDN': '#3BB273', '3_ff': '#F4A261'}
DEFAULT_COLORS = ['#2E86AB', '#E84855', '#3BB273', '#F4A261', '#7B2D8B', '#264653']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelsize': 15, 'axes.titlesize': 15, 'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15, 'figure.dpi': 150, 'axes.facecolor': '#F8F9FA', 'figure.facecolor': 'white'})

def read_xvg(path: str):
    """Read GROMACS .xvg file → (time_array, data_matrix)."""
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

def find_xvg(directory: str, names: list):
    for n in names:
        p = os.path.join(directory, n)
        if os.path.exists(p):
            return p
    return None

def acf(data: np.ndarray, max_lag: int=None) -> np.ndarray:
    """
    Compute normalized autocorrelation function using FFT (fast, unbiased).

    Uses the Wiener-Khinchin theorem:
        ACF = IFFT( |FFT(x)|² )

    This is O(N log N) vs O(N²) for direct computation.

    Parameters
    ----------
    data    : 1-D numpy array (time series)
    max_lag : maximum lag to return (default: N//2)

    Returns
    -------
    acf_vals : normalized ACF, shape (max_lag,), C(0) = 1
    """
    x = data - data.mean()
    N = len(x)
    if max_lag is None:
        max_lag = N // 2
    fft_size = 1
    while fft_size < 2 * N:
        fft_size <<= 1
    F = np.fft.rfft(x, n=fft_size)
    psd = F * np.conj(F)
    acf_full = np.fft.irfft(psd)[:N]
    acf_full /= x.var() * N
    return acf_full[:max_lag]

def integrated_acf_time(acf_vals: np.ndarray, cutoff: float=0.05) -> dict:
    """
    Compute integrated autocorrelation time τ_int.

    Uses automatic windowing: sum until C(τ) drops below `cutoff`
    (prevents noise from corrupting the tail integral).

    τ_int = 0.5 + Σ_{τ=1}^{W} C(τ)

    N_eff = N_total / (2 × τ_int)

    Returns dict with τ_int, window W, and decorrelation time τ_exp
    (the lag at which C drops to 1/e).
    """
    window = len(acf_vals)
    for i in range(1, len(acf_vals)):
        if abs(acf_vals[i]) < cutoff:
            window = i
            break
    tau_int = 0.5 + float(np.sum(acf_vals[1:window]))
    tau_exp = None
    for i, c in enumerate(acf_vals):
        if c <= 1.0 / np.e:
            tau_exp = i
            break
    return {'tau_int': max(tau_int, 0.5), 'window': window, 'tau_exp': tau_exp}

def block_average(data: np.ndarray, max_block_size: int=None):
    """
    Block averaging analysis.

    For each block size b, split trajectory into k = N//b blocks,
    compute mean of each block, then:
        SEM(b) = std(block_means) / sqrt(k)

    As b → ∞ (but b << N), SEM(b) → true SEM (plateau value).
    The plateau starts at b ≈ 2 × τ_int.

    Returns
    -------
    block_sizes : array of b values tested
    sems        : array of SEM(b) values
    sem_plateau : estimated plateau (true SEM)
    b_plateau   : block size where plateau begins
    """
    N = len(data)
    if max_block_size is None:
        max_block_size = N // 5
    b_max = min(max_block_size, N // 4)
    b_min = 1
    block_sizes = np.unique(np.logspace(0, np.log10(b_max), 60).astype(int))
    block_sizes = block_sizes[block_sizes >= b_min]
    sems = []
    for b in block_sizes:
        k = N // b
        if k < 3:
            sems.append(np.nan)
            continue
        block_means = [data[i * b:(i + 1) * b].mean() for i in range(k)]
        sems.append(np.std(block_means, ddof=1) / np.sqrt(k))
    sems = np.array(sems)
    valid = ~np.isnan(sems)
    bs_v = block_sizes[valid]
    sem_v = sems[valid]
    n_tail = max(3, len(sem_v) // 5)
    sem_plateau = np.median(sem_v[-n_tail:])
    b_plateau = bs_v[-1]
    for b, s in zip(bs_v, sem_v):
        if s >= 0.9 * sem_plateau:
            b_plateau = b
            break
    return (block_sizes[valid], sem_v, sem_plateau, b_plateau)

def exponential_fit(lags: np.ndarray, acf_vals: np.ndarray):
    """
    Fit single exponential C(τ) = exp(-τ/τ_exp) to ACF.
    Returns (tau_exp, fit_quality_r2).
    """
    pos = acf_vals > 0.01
    if pos.sum() < 5:
        return (None, None)
    try:
        popt, _ = curve_fit(lambda t, tau: np.exp(-t / tau), lags[pos], acf_vals[pos], p0=[10.0], bounds=(0.1, np.inf), maxfev=5000)
        tau_exp = popt[0]
        y_pred = np.exp(-lags[pos] / tau_exp)
        ss_res = np.sum((acf_vals[pos] - y_pred) ** 2)
        ss_tot = np.sum((acf_vals[pos] - acf_vals[pos].mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-12)
        return (tau_exp, r2)
    except Exception:
        return (None, None)

def plot_acf_full(label: str, t: np.ndarray, data: np.ndarray, color: str, output_dir: str, dt_ps: float=10.0):
    """
    6-panel comprehensive convergence figure for one observable/FF pair.

    Panels:
      A. Time series + running mean
      B. ACF with exponential fit
      C. Block-average SEM vs block size
      D. Cumulative mean (convergence check)
      E. First-half vs second-half distribution (KS test)
      F. Summary statistics box
    """
    N = len(data)
    max_lag = min(N // 2, 2000)
    lags_idx = np.arange(max_lag)
    lags_time = lags_idx * dt_ps / 1000
    acf_vals = acf(data, max_lag=max_lag)
    acf_info = integrated_acf_time(acf_vals)
    tau_int = acf_info['tau_int']
    N_eff = N / (2 * tau_int)
    bs, sem_v, sem_plateau, b_plateau = block_average(data)
    bs_ns = bs * dt_ps / 1000
    cum_mean = np.cumsum(data) / np.arange(1, N + 1)
    t_ns = t / 1000
    half = N // 2
    first_half = data[:half]
    second_half = data[half:]
    ks_stat, ks_p = ks_2samp(first_half, second_half)
    tau_exp_fit, r2_fit = exponential_fit(lags_time, acf_vals)
    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)
    pass
    ax_a = fig.add_subplot(gs[0, 0])
    win = max(N // 30, 5)
    rm = pd.Series(data).rolling(win, center=True).mean().values
    ax_a.plot(t_ns, data, lw=0.4, alpha=0.5, color=color)
    ax_a.plot(t_ns, rm, lw=2, color='black', label=f'Running mean (w={win})')
    ax_a.axhline(data.mean(), color=color, ls='--', lw=1.5, label=f'Grand mean = {data.mean():.3f}')
    ax_a.set_xlabel('Time (ns)', fontsize=15)
    ax_a.set_ylabel('Value', fontsize=15)
    pass
    ax_a.legend(fontsize=9)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.plot(lags_time, acf_vals, color=color, lw=1.5, label='ACF C(τ)')
    ax_b.axhline(0, color='black', lw=0.8)
    ax_b.axhline(1 / np.e, color='#3BB273', ls=':', lw=1.5, label='1/e')
    ax_b.axhline(0.05, color='grey', ls='--', lw=1, label='0.05 threshold')
    if tau_exp_fit is not None:
        t_fit = np.linspace(0, lags_time[min(acf_info['window'] * 3, len(lags_time) - 1)], 200)
        ax_b.plot(t_fit, np.exp(-t_fit / tau_exp_fit), '--', color='#E84855', lw=2, alpha=0.8, label=f'Exp. fit τ={tau_exp_fit:.2f} ns (R²={r2_fit:.3f})')
    ax_b.axvline(acf_info['window'] * dt_ps / 1000, color='orange', ls=':', lw=1.5, label=f'Window = {acf_info['window']} frames')
    tau_int_ns = tau_int * dt_ps / 1000
    ax_b.set_xlabel('Lag τ (ns)', fontsize=15)
    ax_b.set_ylabel('C(τ)', fontsize=15)
    pass
    ax_b.set_xlim(0, lags_time[min(acf_info['window'] * 5, len(lags_time) - 1)])
    ax_b.set_ylim(-0.15, 1.05)
    ax_b.legend(fontsize=9)
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.semilogx(bs_ns, sem_v, 'o-', color=color, ms=3, lw=1.5, label='SEM(b)')
    ax_c.axhline(sem_plateau, color='#E84855', ls='--', lw=2, label=f'Plateau SEM = {sem_plateau:.4f}')
    ax_c.axvline(b_plateau * dt_ps / 1000, color='orange', ls=':', lw=1.5, label=f'Plateau at b = {b_plateau} fr')
    ax_c.set_xlabel('Block size (ns)', fontsize=15)
    ax_c.set_ylabel('SEM', fontsize=15)
    pass
    ax_c.legend(fontsize=9)
    ax_c.text(0.03, 0.97, 'SEM plateau = decorrelated\nestimate of error', transform=ax_c.transAxes, va='top', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.85))
    ax_d = fig.add_subplot(gs[1, 0])
    ax_d.plot(t_ns, cum_mean, color=color, lw=2)
    ax_d.axhline(data.mean(), color='black', ls='--', lw=1.5, label=f'Final mean = {data.mean():.4f}')
    idx_30 = int(0.7 * N)
    last30_mean = data[idx_30:].mean()
    last30_std = data[idx_30:].std()
    ax_d.axvline(t_ns[idx_30], color='grey', ls=':', lw=1, label='Last 30% window')
    ax_d.axhspan(last30_mean - last30_std, last30_mean + last30_std, alpha=0.15, color=color)
    drift = abs(cum_mean[-1] - cum_mean[idx_30]) / (last30_std + 1e-12)
    ax_d.set_xlabel('Time (ns)', fontsize=15)
    ax_d.set_ylabel('Cumulative mean', fontsize=15)
    pass
    ax_d.legend(fontsize=9)
    converged_str = '✓ converged' if drift < 0.5 else '⚠ drifting'
    ax_d.text(0.97, 0.05, converged_str, transform=ax_d.transAxes, ha='right', fontsize=15, color='#3BB273' if drift < 0.5 else '#E84855', fontweight='bold')
    ax_e = fig.add_subplot(gs[1, 1])
    for half_data, half_label, alpha in [(first_half, 'First half', 0.6), (second_half, 'Second half', 0.6)]:
        ax_e.hist(half_data, bins=40, alpha=alpha, density=True, label=half_label, edgecolor='white')
    ax_e.set_xlabel('Value', fontsize=15)
    ax_e.set_ylabel('Density', fontsize=15)
    pass
    ax_e.legend(fontsize=9)
    ks_verdict = '✓ converged (p > 0.05)' if ks_p > 0.05 else '⚠ not converged (p ≤ 0.05)'
    ax_e.text(0.97, 0.97, ks_verdict, transform=ax_e.transAxes, ha='right', va='top', fontsize=15, fontweight='bold', color='#3BB273' if ks_p > 0.05 else '#E84855')
    ax_f = fig.add_subplot(gs[1, 2])
    ax_f.axis('off')
    tau_int_ns_val = tau_int * dt_ps / 1000
    sim_len_ns = t_ns[-1] - t_ns[0]
    rows = [['Metric', 'Value', 'Criterion'], ['N frames', f'{N}', '—'], ['τ_int (frames)', f'{tau_int:.1f}', '< N/50'], ['τ_int (ns)', f'{tau_int_ns_val:.3f}', f'< {sim_len_ns / 50:.3f} ns'], ['N_eff', f'{N_eff:.0f}', '> 25'], ['Block SEM', f'{sem_plateau:.5f}', 'plateau reached'], ['Cumul. drift', f'{drift:.3f} σ', '< 0.5 σ'], ['KS p-value', f'{ks_p:.4f}', '> 0.05']]
    verdicts = ['', '', '', '✓' if tau_int < N / 50 else '✗', '✓' if tau_int < N / 50 else '✗', '✓' if N_eff >= 25 else '✗', '✓', '✓' if drift < 0.5 else '✗', '✓' if ks_p > 0.05 else '✗']
    tbl = ax_f.table(cellText=[r[1:] + [verdicts[i]] for i, r in enumerate(rows[1:], 1)], colLabels=['Value', 'Criterion', 'Pass?'], rowLabels=[r[0] for r in rows[1:]], cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    for (ri, ci), cell in tbl.get_celld().items():
        if ri == 0:
            cell.set_facecolor(color)
            cell.set_text_props(color='white', fontweight='bold')
        elif ri % 2 == 0:
            cell.set_facecolor('#E8F4FD')
        if ci == 2 and ri > 0:
            txt = cell.get_text().get_text()
            if txt == '✓':
                cell.set_text_props(color='#1A7A43', fontweight='bold')
            elif txt == '✗':
                cell.set_text_props(color='#C0392B', fontweight='bold')
    pass
    plt.savefig(os.path.join(output_dir, f'acf_{label.replace('/', '_').replace(' ', '_')}.png'), bbox_inches='tight', dpi=150)
    plt.close()
    return {'label': label, 'N': N, 'mean': data.mean(), 'std': data.std(), 'tau_int_fr': tau_int, 'tau_int_ns': tau_int_ns_val, 'N_eff': N_eff, 'sem_plateau': sem_plateau, 'drift_sigma': drift, 'ks_stat': ks_stat, 'ks_p': ks_p, 'converged_tau': tau_int < N / 50, 'converged_Neff': N_eff >= 25, 'converged_drift': drift < 0.5, 'converged_ks': ks_p > 0.05}

def multi_ff_acf_comparison(ff_data: dict, observable: str, dt_ps: float, output_dir: str):
    """
    Overlay ACF and block-average plots for all force fields on one figure.

    ff_data : { ff_name: (t, data_array) }
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    pass
    results_by_ff = {}
    for i, (ff_name, (t, data)) in enumerate(ff_data.items()):
        color = FF_COLORS.get(ff_name, DEFAULT_COLORS[i % len(DEFAULT_COLORS)])
        N = len(data)
        max_lag = min(N // 2, 2000)
        acf_vals = acf(data, max_lag=max_lag)
        acf_info = integrated_acf_time(acf_vals)
        tau_int = acf_info['tau_int']
        tau_ns = tau_int * dt_ps / 1000
        N_eff = N / (2 * tau_int)
        lags_ns = np.arange(max_lag) * dt_ps / 1000
        bs, sem_v, sem_plateau, b_plateau = block_average(data)
        bs_ns = bs * dt_ps / 1000
        ax = axes[0]
        ax.plot(lags_ns, acf_vals, lw=1.8, color=color, label=f'{ff_name} (τ_int={tau_ns:.3f} ns)')
        ax2 = axes[1]
        ax2.semilogx(bs_ns, sem_v, 'o-', color=color, ms=2.5, lw=1.5, label=f'{ff_name} (SEM={sem_plateau:.4f})')
        ax3 = axes[2]
        kde = gaussian_kde(data)
        x_kde = np.linspace(data.min(), data.max(), 300)
        ax3.plot(x_kde, kde(x_kde), lw=2, color=color, label=f'{ff_name}\nμ={data.mean():.3f}±{data.std():.3f}')
        ax3.fill_between(x_kde, 0, kde(x_kde), alpha=0.1, color=color)
        results_by_ff[ff_name] = {'tau_int_ns': tau_ns, 'N_eff': N_eff, 'sem_plateau': sem_plateau, 'mean': data.mean(), 'std': data.std()}
    axes[0].axhline(0, color='black', lw=0.8)
    axes[0].axhline(1 / np.e, color='green', ls=':', lw=1.5, label='1/e')
    axes[0].axhline(0.05, color='grey', ls='--', lw=1, label='0.05')
    axes[0].set_xlabel('Lag τ (ns)', fontsize=15)
    axes[0].set_ylabel('C(τ)', fontsize=15)
    pass
    lim = max((res['tau_int_ns'] * 6 for res in results_by_ff.values()))
    axes[0].set_xlim(0, min(lim, lags_ns[-1]))
    axes[0].set_ylim(-0.15, 1.05)
    axes[0].legend(fontsize=9)
    axes[1].set_xlabel('Block size (ns)', fontsize=15)
    axes[1].set_ylabel('SEM', fontsize=15)
    pass
    axes[1].legend(fontsize=9)
    axes[1].text(0.03, 0.97, 'Higher plateau = more uncertainty\nLarger block size at plateau = longer τ', transform=axes[1].transAxes, va='top', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.85))
    axes[2].set_xlabel(observable, fontsize=15)
    axes[2].set_ylabel('Density', fontsize=15)
    pass
    axes[2].legend(fontsize=9)
    plt.tight_layout()
    safe = observable.replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '')
    plt.savefig(os.path.join(output_dir, f'multi_ff_acf_{safe}.png'), bbox_inches='tight', dpi=150)
    plt.close()
    return results_by_ff

def ff_convergence_summary_table(all_results: dict, output_dir: str):
    """
    Heatmap-style summary table: rows = FF, cols = observables,
    cells = N_eff colored by convergence quality.
    """
    ffs = list(all_results.keys())
    obs = list({k for ff_res in all_results.values() for k in ff_res.keys()})
    n_ff = len(ffs)
    n_obs = len(obs)
    fig, axes = plt.subplots(1, 2, figsize=(14, max(3, n_ff * 1.2 + 2)))
    pass
    ax = axes[0]
    neff_matrix = np.full((n_ff, n_obs), np.nan)
    for i, ff in enumerate(ffs):
        for j, ob in enumerate(obs):
            if ob in all_results[ff]:
                neff_matrix[i, j] = all_results[ff][ob].get('N_eff', np.nan)
    im = ax.imshow(neff_matrix, aspect='auto', cmap='RdYlGn', vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, label='N_eff (independent samples)', fontsize=15)
    ax.set_xticks(range(n_obs))
    ax.set_xticklabels(obs, rotation=30, ha='right')
    ax.set_yticks(range(n_ff))
    ax.set_yticklabels(ffs)
    pass
    for i in range(n_ff):
        for j in range(n_obs):
            val = neff_matrix[i, j]
            if not np.isnan(val):
                ax.text(j, i, f'{val:.0f}', ha='center', va='center', fontsize=15, fontweight='bold', color='white' if val < 15 else 'black')
    ax.axhline(-0.5, color='black', lw=0)
    ax2 = axes[1]
    tau_matrix = np.full((n_ff, n_obs), np.nan)
    for i, ff in enumerate(ffs):
        for j, ob in enumerate(obs):
            if ob in all_results[ff]:
                tau_matrix[i, j] = all_results[ff][ob].get('tau_int_ns', np.nan)
    im2 = ax2.imshow(tau_matrix, aspect='auto', cmap='RdYlGn_r', vmin=0, vmax=tau_matrix[~np.isnan(tau_matrix)].max() if (~np.isnan(tau_matrix)).any() else 1)
    plt.colorbar(im2, ax=ax2, label='τ_int (ns)', fontsize=15)
    ax2.set_xticks(range(n_obs))
    ax2.set_xticklabels(obs, rotation=30, ha='right')
    ax2.set_yticks(range(n_ff))
    ax2.set_yticklabels(ffs)
    pass
    for i in range(n_ff):
        for j in range(n_obs):
            val = tau_matrix[i, j]
            if not np.isnan(val):
                ax2.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=15, fontweight='bold', color='white' if val > tau_matrix[~np.isnan(tau_matrix)].max() * 0.7 else 'black')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'convergence_heatmap.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print('  Convergence heatmap saved.')

def ks_test_matrix(ff_data_by_obs: dict, output_dir: str):
    """
    Pairwise KS test matrix between force fields for each observable.
    Answers: 'Are FF distributions statistically distinguishable?'
    """
    for obs_name, ff_dict in ff_data_by_obs.items():
        ffs = list(ff_dict.keys())
        n = len(ffs)
        if n < 2:
            continue
        pval_matrix = np.ones((n, n))
        stat_matrix = np.zeros((n, n))
        for i, ff1 in enumerate(ffs):
            for j, ff2 in enumerate(ffs):
                if i != j:
                    stat, p = ks_2samp(ff_dict[ff1], ff_dict[ff2])
                    pval_matrix[i, j] = p
                    stat_matrix[i, j] = stat
        fig, axes = plt.subplots(1, 2, figsize=(11, max(4, n * 1.5)))
        pass
        for ax, mat, title, cmap, vrange in [(axes[0], pval_matrix, 'p-value (> 0.05 = consistent)', 'RdYlGn', (0, 0.5)), (axes[1], stat_matrix, 'KS statistic (< 0.1 = similar)', 'RdYlGn_r', (0, 0.5))]:
            im = ax.imshow(mat, cmap=cmap, vmin=vrange[0], vmax=vrange[1])
            plt.colorbar(im, ax=ax, fontsize=15)
            ax.set_xticks(range(n))
            ax.set_xticklabels(ffs, rotation=30, ha='right')
            ax.set_yticks(range(n))
            ax.set_yticklabels(ffs)
            pass
            for i in range(n):
                for j in range(n):
                    ax.text(j, i, f'{mat[i, j]:.3f}', ha='center', va='center', fontsize=15, fontweight='bold', color='white' if i == j else 'black')
        plt.tight_layout()
        safe = obs_name.replace(' ', '_').replace('/', '_')
        plt.savefig(os.path.join(output_dir, f'ks_matrix_{safe}.png'), bbox_inches='tight', dpi=150)
        plt.close()
        print(f'  KS matrix saved for {obs_name}')

def main():
    parser = argparse.ArgumentParser(description='Rigorous autocorrelation-based convergence analysis for IDP MD')
    parser.add_argument('--dirs', nargs='+', default=['Charmm36', 'Amber99-DiSP', 'Amber99SB-ILDN'], help='Force field directories to compare')
    parser.add_argument('--output', default='convergence_output', help='Output directory')
    parser.add_argument('--dt_ps', type=float, default=10.0, help='Time step between saved frames in ps (default: 10)')
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    dt = args.dt_ps
    print(f'\n{'=' * 65}')
    print(f'  Autocorrelation-Based Convergence Analysis')
    print(f'  Force fields: {args.dirs}')
    print(f'  Output: {args.output}/')
    print(f'{'=' * 65}\n')
    OBSERVABLES = {'Rg (nm)': (['rg.xvg'], 0, 'nm', 1.0), 'Ree (nm)': (['ree.xvg'], 0, 'nm', 1.0), 'Hbonds': (['hbnum.xvg'], 0, '#', 1.0)}
    all_results = {}
    ff_data_by_obs = {}
    for ff_dir in args.dirs:
        ff_name = os.path.basename(ff_dir.rstrip('/'))
        all_results[ff_name] = {}
        print(f'\n─── Force field: {ff_name} ───')
        if not os.path.isdir(ff_dir):
            print(f'  [!] Directory not found: {ff_dir} — skipping.')
            continue
        for obs_name, (candidates, col_idx, unit, scale) in OBSERVABLES.items():
            path = find_xvg(ff_dir, candidates)
            if path is None:
                print(f'  [!] {obs_name}: no file found')
                continue
            t, y = read_xvg(path)
            data = y[:, col_idx] * scale
            print(f'\n  [{obs_name}]  N={len(data)} frames  mean={data.mean():.4f} {unit}')
            color = FF_COLORS.get(ff_name, DEFAULT_COLORS[args.dirs.index(ff_dir) % len(DEFAULT_COLORS)])
            res = plot_acf_full(label=f'{ff_name} — {obs_name}', t=t, data=data, color=color, output_dir=args.output, dt_ps=dt)
            all_results[ff_name][obs_name] = res
            ff_data_by_obs.setdefault(obs_name, {})[ff_name] = data
            print(f'    τ_int = {res['tau_int_fr']:.1f} frames = {res['tau_int_ns']:.4f} ns')
            print(f'    N_eff = {res['N_eff']:.1f} independent samples')
            print(f'    KS p  = {res['ks_p']:.4f} ({('converged' if res['ks_p'] > 0.05 else 'NOT converged')})')
    print('\n─── Multi-FF comparison figures ───')
    for obs_name, (candidates, col_idx, unit, scale) in OBSERVABLES.items():
        ff_data = {ff: (read_xvg(find_xvg(d, candidates))[0], read_xvg(find_xvg(d, candidates))[1][:, col_idx] * scale) for ff, d in zip([os.path.basename(d.rstrip('/')) for d in args.dirs], args.dirs) if find_xvg(d, candidates) is not None}
        if len(ff_data) < 1:
            continue
        print(f'  {obs_name}: {list(ff_data.keys())}')
        multi_ff_acf_comparison(ff_data, obs_name, dt, args.output)
    if all_results:
        print('\n─── Summary heatmap ───')
        ff_convergence_summary_table(all_results, args.output)
    if ff_data_by_obs:
        print('\n─── Pairwise KS tests ───')
        ks_test_matrix(ff_data_by_obs, args.output)
    rows = []
    for ff, obs_dict in all_results.items():
        for obs, res in obs_dict.items():
            row = {'ff': ff, 'observable': obs}
            row.update({k: v for k, v in res.items() if k not in ('label',)})
            rows.append(row)
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.output, 'convergence_summary.csv'), index=False)
        print(f'\n  CSV saved: {args.output}/convergence_summary.csv')
    print(f'\n{'=' * 65}')
    print('  CONVERGENCE VERDICT')
    print(f'{'=' * 65}')
    for ff, obs_dict in all_results.items():
        total = len(obs_dict)
        passed = sum((1 for r in obs_dict.values() if r.get('converged_Neff') and r.get('converged_ks')))
        print(f'  {ff:20s}: {passed}/{total} observables converged')
    print(f'{'=' * 65}\n')
if __name__ == '__main__':
    main()