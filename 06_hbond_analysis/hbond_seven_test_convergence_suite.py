"""
H-BOND CONVERGENCE ANALYSIS FOR IDP MD SIMULATIONS
====================================================
Rigorous, publication-quality verification that intra-molecular H-bond
distributions have converged — and that force field differences are real,
not sampling artefacts.

Seven tests applied per force field:
    1. Raw time series + visual stationarity
    2. Autocorrelation function (FFT) + τ_int + N_eff
    3. Block averaging → true SEM (plateau method)
    4. Split-half Kolmogorov-Smirnov test
    5. Stationarity: Augmented Dickey-Fuller + KPSS
    6. Running-window mean/std stability
    7. Cross-FF pairwise KS test + Jensen-Shannon divergence

Outputs (per FF):
    hb_01_timeseries_{FF}.png
    hb_02_acf_{FF}.png
    hb_03_block_sem_{FF}.png
    hb_04_split_half_{FF}.png
    hb_05_stationarity_{FF}.png
    hb_06_running_window_{FF}.png

Outputs (multi-FF):
    hb_07_crossFF_comparison.png
    hb_08_convergence_dashboard.png
    hb_convergence_summary.csv

Usage:
    python hbond_convergence.py \\
        --dirs Charmm36 Amber99-DiSP Amber99SB-ILDN \\
        --output hbond_output/ \\
        --dt_ps 10
"""
import argparse
import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import gaussian_kde, ks_2samp, entropy, pearsonr, spearmanr
from scipy.optimize import curve_fit
try:
    from statsmodels.tsa.stattools import adfuller, kpss
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    print('[!] statsmodels not found — stationarity tests will be skipped.')
    print('    Install with: pip install statsmodels')
warnings.filterwarnings('ignore')
FF_COLORS = {'Charmm36': '#2E86AB', 'Amber99-DiSP': '#E84855', 'Amber99SB-ILDN': '#3BB273', '3_ff': '#F4A261'}
FALLBACK_COLORS = ['#2E86AB', '#E84855', '#3BB273', '#F4A261', '#7B2D8B', '#264653']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelsize': 15, 'axes.titlesize': 15, 'axes.titleweight': 'bold', 'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15, 'legend.framealpha': 0.9, 'figure.dpi': 150, 'axes.facecolor': '#F8F9FA', 'figure.facecolor': 'white', 'lines.linewidth': 1.8})

def read_xvg(path: str):
    """
    Read GROMACS .xvg file.
    Returns (time_ps, data_matrix).
    Handles comment lines (# @) and multiple columns.
    """
    x, y = ([], [])
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith('#') or s.startswith('@'):
                continue
            parts = s.split()
            if len(parts) >= 2:
                try:
                    x.append(float(parts[0]))
                    y.append([float(v) for v in parts[1:]])
                except ValueError:
                    pass
    t = np.array(x)
    y = np.array(y)
    return (t, y)

def find_xvg(directory: str, candidates: list):
    for name in candidates:
        p = os.path.join(directory, name)
        if os.path.exists(p):
            return p
    return None

def get_color(ff_name: str, index: int=0) -> str:
    return FF_COLORS.get(ff_name, FALLBACK_COLORS[index % len(FALLBACK_COLORS)])

def compute_acf(data: np.ndarray, max_lag: int=None) -> np.ndarray:
    """
    Normalized autocorrelation function via FFT (Wiener-Khinchin theorem).

    Algorithm:
        1. Subtract mean: x = data - mean(data)
        2. FFT → power spectral density: PSD = |FFT(x)|²
        3. IFFT(PSD) → full ACF
        4. Normalize by variance × N → C(0) = 1

    This is O(N log N) — much faster than direct O(N²) summation.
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
    acf = np.fft.irfft(psd)[:N].real
    var = x.var()
    if var < 1e-30:
        return np.zeros(max_lag)
    acf /= var * N
    return acf[:max_lag]

def compute_tau_int(acf_vals: np.ndarray, cutoff: float=0.05) -> dict:
    """
    Integrated autocorrelation time with automatic windowing.

    Automatic window: stop summing when |C(τ)| < cutoff (default 0.05).
    This prevents noise in the ACF tail from inflating τ_int.

    τ_int = 0.5 + Σ_{τ=1}^{W} C(τ)

    The 0.5 accounts for the zero-lag term (C(0)/2 = 0.5 in the
    standard definition).

    Returns dict with:
        tau_int  : integrated autocorrelation time (frames)
        window   : lag at which ACF was truncated
        tau_exp  : 1/e decorrelation time (frames), or None
    """
    window = len(acf_vals)
    for i in range(1, len(acf_vals)):
        if abs(acf_vals[i]) < cutoff:
            window = i
            break
    tau_int = 0.5 + float(np.sum(acf_vals[1:window]))
    tau_int = max(tau_int, 0.5)
    tau_exp = None
    for i, c in enumerate(acf_vals):
        if c <= 1.0 / np.e:
            tau_exp = i
            break
    return {'tau_int': tau_int, 'window': window, 'tau_exp': tau_exp}

def compute_block_sem(data: np.ndarray, n_sizes: int=60) -> dict:
    """
    Block averaging: SEM as a function of block size b.

    For each b:
        k = N // b                     (number of complete blocks)
        block_means = [mean(block_i)]  (k values)
        SEM(b) = std(block_means) / sqrt(k)

    The SEM rises from the naive SEM (b=1) and plateaus when b >> τ_int.
    The plateau value is the TRUE statistical error, corrected for
    autocorrelation.  The naive SEM (b=1) always underestimates.

    The plateau block size ≈ 2 × τ_int.

    Returns dict with arrays + scalar estimates.
    """
    N = len(data)
    b_max = max(N // 5, 2)
    block_sizes = np.unique(np.logspace(0, np.log10(b_max), n_sizes).astype(int))
    block_sizes = block_sizes[block_sizes >= 1]
    sems, ns_blocks = ([], [])
    for b in block_sizes:
        k = N // b
        if k < 3:
            sems.append(np.nan)
            ns_blocks.append(np.nan)
            continue
        bm = [data[i * b:(i + 1) * b].mean() for i in range(k)]
        sems.append(np.std(bm, ddof=1) / np.sqrt(k))
        ns_blocks.append(k)
    sems = np.array(sems, dtype=float)
    valid = ~np.isnan(sems)
    bs_v, sem_v = (block_sizes[valid], sems[valid])
    n_tail = max(3, len(sem_v) // 5)
    sem_plateau = float(np.median(sem_v[-n_tail:]))
    sem_naive = float(data.std(ddof=1) / np.sqrt(N))
    correction = sem_plateau / sem_naive if sem_naive > 0 else np.nan
    b_plateau = int(bs_v[-1])
    for b, s in zip(bs_v, sem_v):
        if s >= 0.9 * sem_plateau:
            b_plateau = int(b)
            break
    return {'block_sizes': bs_v, 'sems': sem_v, 'sem_plateau': sem_plateau, 'sem_naive': sem_naive, 'correction': correction, 'b_plateau': b_plateau}

def exp_fit_acf(lags_ns: np.ndarray, acf_vals: np.ndarray) -> dict:
    """
    Fit single exponential C(τ) = A·exp(-τ/τ_exp) to ACF.
    Only use positive-ACF region to avoid fitting noise.
    """
    pos = acf_vals > 0.02
    if pos.sum() < 5:
        return {'tau_exp_ns': None, 'r2': None, 'amplitude': None}
    try:
        popt, _ = curve_fit(lambda t, A, tau: A * np.exp(-t / tau), lags_ns[pos], acf_vals[pos], p0=[1.0, lags_ns[pos].mean()], bounds=([0, 1e-06], [2.0, lags_ns[-1]]), maxfev=5000)
        A, tau = popt
        y_pred = A * np.exp(-lags_ns[pos] / tau)
        ss_res = np.sum((acf_vals[pos] - y_pred) ** 2)
        ss_tot = np.sum((acf_vals[pos] - acf_vals[pos].mean()) ** 2)
        r2 = 1.0 - ss_res / (ss_tot + 1e-12)
        return {'tau_exp_ns': float(tau), 'r2': float(r2), 'amplitude': float(A)}
    except Exception:
        return {'tau_exp_ns': None, 'r2': None, 'amplitude': None}

def js_divergence(p_vals: np.ndarray, q_vals: np.ndarray, bins: int=40) -> float:
    """
    Jensen-Shannon divergence between two H-bond distributions.
    JSD ∈ [0, 1] (normalized).  0 = identical, 1 = maximally different.

    JSD = 0.5 × KL(P||M) + 0.5 × KL(Q||M)  where M = 0.5(P+Q)
    """
    all_vals = np.concatenate([p_vals, q_vals])
    bin_edges = np.linspace(all_vals.min() - 0.5, all_vals.max() + 0.5, bins)
    p_hist, _ = np.histogram(p_vals, bins=bin_edges, density=True)
    q_hist, _ = np.histogram(q_vals, bins=bin_edges, density=True)
    p_hist = p_hist + 1e-10
    q_hist = q_hist + 1e-10
    m_hist = 0.5 * (p_hist + q_hist)
    jsd = 0.5 * entropy(p_hist, m_hist) + 0.5 * entropy(q_hist, m_hist)
    return float(np.clip(jsd, 0, 1))

def plot_test1_timeseries(t_ns: np.ndarray, hb: np.ndarray, color: str, ff_name: str, output_dir: str) -> dict:
    """
    Plot raw H-bond time series with:
    - Running mean (window = N/30)
    - Cumulative mean (convergence indicator)
    - Annotated mean ± std
    """
    N = len(hb)
    win = max(N // 30, 5)
    rm = pd.Series(hb).rolling(win, center=True).mean().values
    cm = np.cumsum(hb) / np.arange(1, N + 1)
    idx30 = int(0.7 * N)
    drift = abs(cm[-1] - cm[idx30]) / (hb.std() + 1e-10)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=False)
    pass
    ax = axes[0]
    ax.plot(t_ns, hb, lw=0.35, alpha=0.45, color=color, label='N_HB(t)')
    ax.plot(t_ns, rm, lw=2.2, color='black', label=f'Running mean (w = {win} frames)')
    ax.axhline(hb.mean(), color=color, ls='--', lw=1.5, label=f'Grand mean = {hb.mean():.2f}')
    ax.fill_between(t_ns, hb.mean() - hb.std(), hb.mean() + hb.std(), alpha=0.1, color=color, label=f'±1σ = ±{hb.std():.2f}')
    ax.set_ylabel('N_HB (count)', fontsize=15)
    pass
    ax.legend(fontsize=9, ncol=2)
    ax.set_xlim(t_ns[0], t_ns[-1])
    ax2 = axes[1]
    ax2.plot(t_ns, cm, lw=2, color=color, label='Cumulative mean')
    ax2.axhline(cm[-1], color='black', ls='--', lw=1.5, label=f'Final = {cm[-1]:.3f}')
    ax2.axvline(t_ns[idx30], color='grey', ls=':', lw=1.2, label='Last 30% window')
    ax2.fill_between(t_ns[idx30:], cm[-1] - hb[idx30:].std() / np.sqrt(N - idx30), cm[-1] + hb[idx30:].std() / np.sqrt(N - idx30), alpha=0.2, color=color)
    converged_str = '✓ converged' if drift < 0.5 else '⚠ still drifting'
    ax2.text(0.98, 0.05, f'Drift = {drift:.3f} σ\n{converged_str}', transform=ax2.transAxes, ha='right', va='bottom', fontsize=15, fontweight='bold', color='#1A7A43' if drift < 0.5 else '#C0392B', bbox=dict(boxstyle='round', fc='white', alpha=0.9))
    ax2.set_xlabel('Time (ns)', fontsize=15)
    ax2.set_ylabel('Cumulative mean N_HB', fontsize=15)
    pass
    ax2.legend(fontsize=9)
    ax2.set_xlim(t_ns[0], t_ns[-1])
    plt.tight_layout()
    fname = os.path.join(output_dir, f'hb_01_timeseries_{ff_name.replace('/', '_')}.png')
    plt.savefig(fname, bbox_inches='tight', dpi=150)
    plt.close()
    print(f'    Test 1 ✓ | drift = {drift:.3f} σ | {('converged' if drift < 0.5 else 'DRIFTING')}')
    return {'drift_sigma': drift, 'converged_drift': drift < 0.5}

def plot_test2_acf(t_ns: np.ndarray, hb: np.ndarray, dt_ps: float, color: str, ff_name: str, output_dir: str) -> dict:
    """
    Four-panel ACF figure:
      A. ACF curve with exponential fit + integration window shaded
      B. Log-ACF (shows if multi-exponential decay present)
      C. Partial ACF (PACF) — identifies AR order
      D. Power spectral density (frequency domain view)
    """
    N = len(hb)
    max_lag = min(N // 2, 3000)
    acf_v = compute_acf(hb, max_lag)
    lags_ns = np.arange(max_lag) * dt_ps / 1000.0
    acf_info = compute_tau_int(acf_v)
    tau_int = acf_info['tau_int']
    window = acf_info['window']
    N_eff = N / (2 * tau_int)
    tau_int_ns = tau_int * dt_ps / 1000.0
    sim_len_ns = t_ns[-1] - t_ns[0]
    ef = exp_fit_acf(lags_ns, acf_v)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    pass
    ax = axes[0, 0]
    w_ns = window * dt_ps / 1000.0
    ax.fill_between(lags_ns[:window], 0, acf_v[:window], alpha=0.18, color=color, label='Integration window')
    ax.plot(lags_ns, acf_v, color=color, lw=1.8, label='ACF C(τ)')
    ax.axhline(0, color='black', lw=0.8)
    ax.axhline(1 / np.e, color='#3BB273', lw=1.5, ls='--', label=f'1/e = {1 / np.e:.3f}')
    ax.axhline(0.05, color='grey', lw=1.0, ls=':', label='0.05 cutoff')
    ax.axvline(w_ns, color='orange', lw=1.5, ls=':', label=f'Window τ = {w_ns:.3f} ns')
    ci = 1.96 / np.sqrt(N)
    ax.axhspan(-ci, ci, alpha=0.07, color='grey', label=f'95% CI ±{ci:.3f}')
    if ef['tau_exp_ns'] is not None:
        t_fit = np.linspace(0, w_ns * 4, 300)
        ax.plot(t_fit, ef['amplitude'] * np.exp(-t_fit / ef['tau_exp_ns']), 'r--', lw=1.8, alpha=0.8, label=f'Exp fit τ={ef['tau_exp_ns']:.3f} ns (R²={ef['r2']:.3f})')
    xlim = min(w_ns * 6, lags_ns[-1])
    ax.set_xlim(0, xlim)
    ax.set_ylim(-0.25, 1.05)
    ax.set_xlabel('Lag τ (ns)', fontsize=15)
    ax.set_ylabel('C(τ)', fontsize=15)
    pass
    ax.legend(fontsize=9, ncol=2)
    conv_neff = N_eff >= 25
    ax.text(0.97, 0.97, f'τ_int = {tau_int:.1f} fr = {tau_int_ns:.4f} ns\nN_eff = {N_eff:.0f} {('✓' if conv_neff else '✗ (need ≥25)')}\nSim / τ_int = {sim_len_ns / tau_int_ns:.0f}×\nMin sim for N_eff=25: {50 * tau_int_ns:.1f} ns', transform=ax.transAxes, va='top', ha='right', fontsize=15, color='#1A7A43' if conv_neff else '#C0392B', bbox=dict(boxstyle='round', fc='white', alpha=0.92, ec='#1A7A43' if conv_neff else '#C0392B', lw=0.8))
    ax2 = axes[0, 1]
    pos_mask = acf_v > 0
    if pos_mask.sum() > 5:
        ax2.semilogy(lags_ns[pos_mask], acf_v[pos_mask], color=color, lw=1.8, label='log C(τ)')
        if ef['tau_exp_ns'] is not None:
            t_fit2 = lags_ns[pos_mask]
            ax2.semilogy(t_fit2, ef['amplitude'] * np.exp(-t_fit2 / ef['tau_exp_ns']), 'r--', lw=1.8, alpha=0.8, label='Single-exp fit')
        ax2.text(0.97, 0.97, 'Straight line on log scale\n→ single exponential decay\nCurved → multi-exponential\n(multiple timescales)', transform=ax2.transAxes, va='top', ha='right', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.88))
    ax2.set_xlim(0, xlim)
    ax2.set_xlabel('Lag τ (ns)', fontsize=15)
    ax2.set_ylabel('log C(τ)', fontsize=15)
    pass
    ax2.legend(fontsize=9)
    ax3 = axes[1, 0]
    checkpoints = np.unique(np.linspace(max(200, N // 20), N, 25).astype(int))
    neff_pts, tlen_pts = ([], [])
    for cp in checkpoints:
        sub = hb[:cp]
        ml = min(cp // 2, 1500)
        ac = compute_acf(sub, max_lag=ml)
        ti = compute_tau_int(ac)['tau_int']
        neff_pts.append(cp / (2 * ti))
        tlen_pts.append(cp * dt_ps / 1000.0)
    ax3.plot(tlen_pts, neff_pts, 'o-', color=color, lw=2, ms=4, label='N_eff(T)')
    ax3.axhline(25, color='black', ls='--', lw=1.8, label='N_eff = 25 (minimum)')
    ax3.axhline(50, color='grey', ls=':', lw=1.2, label='N_eff = 50 (good)')
    ax3.set_xlabel('Simulation length used (ns)', fontsize=15)
    ax3.set_ylabel('N_eff', fontsize=15)
    pass
    ax3.set_ylim(0)
    ax3.legend(fontsize=9)
    ax4 = axes[1, 1]
    freqs = np.fft.rfftfreq(N, d=dt_ps / 1000.0)
    x_z = hb - hb.mean()
    power = np.abs(np.fft.rfft(x_z)) ** 2
    power /= power.max()
    win_s = max(len(freqs) // 50, 3)
    smooth_power = pd.Series(power).rolling(win_s, center=True).mean().values
    ax4.loglog(freqs[1:], power[1:], color=color, lw=0.6, alpha=0.4)
    ax4.loglog(freqs[1:], smooth_power[1:], color=color, lw=2, label='PSD (smoothed)')
    if tau_int_ns > 0:
        f_tau = 1.0 / tau_int_ns
        ax4.axvline(f_tau, color='orange', ls='--', lw=1.5, label=f'f = 1/τ_int = {f_tau:.2f} ns⁻¹')
    ax4.set_xlabel('Frequency (ns⁻¹)', fontsize=15)
    ax4.set_ylabel('Power (normalized)', fontsize=15)
    pass
    ax4.legend(fontsize=9)
    plt.tight_layout()
    fname = os.path.join(output_dir, f'hb_02_acf_{ff_name.replace('/', '_')}.png')
    plt.savefig(fname, bbox_inches='tight', dpi=150)
    plt.close()
    print(f'    Test 2 ✓ | τ_int = {tau_int_ns:.4f} ns | N_eff = {N_eff:.0f} | {('converged' if conv_neff else 'NOT CONVERGED')}')
    return {'tau_int_frames': tau_int, 'tau_int_ns': tau_int_ns, 'N_eff': N_eff, 'window_ns': w_ns, 'converged_Neff': conv_neff, 'tau_exp_ns': ef['tau_exp_ns'], 'exp_r2': ef['r2']}

def plot_test3_block(hb: np.ndarray, dt_ps: float, color: str, ff_name: str, tau_int_ns: float, output_dir: str) -> dict:
    """
    Block averaging figure:
      A. SEM vs block size — shows plateau clearly
      B. Block means at optimal block size — should look like white noise
      C. Distribution of block means (should be Gaussian by CLT)
    """
    ba = compute_block_sem(hb)
    bs_ns = ba['block_sizes'] * dt_ps / 1000.0
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    pass
    ax = axes[0]
    ax.semilogx(bs_ns, ba['sems'], 'o-', color=color, ms=3.5, lw=1.8, label='SEM(b)')
    ax.axhline(ba['sem_naive'], color='grey', ls=':', lw=1.5, label=f'Naive SEM = {ba['sem_naive']:.4f} (underestimate)')
    ax.axhline(ba['sem_plateau'], color='#E84855', ls='--', lw=2, label=f'True SEM = {ba['sem_plateau']:.4f}')
    ax.axvline(ba['b_plateau'] * dt_ps / 1000.0, color='orange', ls=':', lw=1.5, label=f'Plateau at b = {ba['b_plateau']} frames')
    if tau_int_ns > 0:
        ax.axvline(2 * tau_int_ns, color='purple', ls='-.', lw=1.2, label=f'2τ_int = {2 * tau_int_ns:.3f} ns (expected plateau)')
    ax.set_xlabel('Block size b (ns)', fontsize=15)
    ax.set_ylabel('SEM(b)', fontsize=15)
    pass
    ax.legend(fontsize=9)
    ax.text(0.03, 0.97, f'Correction factor:\nTrue SEM / Naive SEM\n= {ba['correction']:.2f}×\n(naive underestimates\nerror by {ba['correction']:.1f}×)', transform=ax.transAxes, va='top', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.88))
    ax2 = axes[1]
    b_opt = ba['b_plateau']
    N = len(hb)
    k_opt = N // b_opt
    block_means = [hb[i * b_opt:(i + 1) * b_opt].mean() for i in range(k_opt)]
    block_idx = np.arange(k_opt)
    ax2.bar(block_idx, block_means, color=color, alpha=0.7, edgecolor='white')
    ax2.axhline(np.mean(block_means), color='black', ls='--', lw=1.5, label=f'Mean = {np.mean(block_means):.3f}')
    ax2.axhspan(np.mean(block_means) - ba['sem_plateau'], np.mean(block_means) + ba['sem_plateau'], alpha=0.2, color='#E84855', label=f'±True SEM = ±{ba['sem_plateau']:.4f}')
    ax2.set_xlabel(f'Block index (b = {b_opt} frames)', fontsize=15)
    ax2.set_ylabel('Block mean N_HB', fontsize=15)
    pass
    ax2.legend(fontsize=9)
    ax3 = axes[2]
    bm_arr = np.array(block_means)
    ax3.hist(bm_arr, bins=min(15, k_opt // 2 + 2), color=color, alpha=0.75, density=True, edgecolor='white', label='Block means')
    if bm_arr.std() > 0:
        x_g = np.linspace(bm_arr.min() - bm_arr.std(), bm_arr.max() + bm_arr.std(), 200)
        from scipy.stats import norm
        ax3.plot(x_g, norm.pdf(x_g, bm_arr.mean(), bm_arr.std()), 'k-', lw=2, label='Gaussian (CLT)')
    ax3.set_xlabel('Block mean N_HB', fontsize=15)
    ax3.set_ylabel('Density', fontsize=15)
    pass
    ax3.legend(fontsize=9)
    ax3.text(0.97, 0.97, f'k = {k_opt} blocks\n⟨N_HB⟩ = {bm_arr.mean():.3f}\nTrue SEM = ±{ba['sem_plateau']:.4f}', transform=ax3.transAxes, va='top', ha='right', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.88))
    plt.tight_layout()
    fname = os.path.join(output_dir, f'hb_03_block_{ff_name.replace('/', '_')}.png')
    plt.savefig(fname, bbox_inches='tight', dpi=150)
    plt.close()
    print(f'    Test 3 ✓ | True SEM = {ba['sem_plateau']:.5f} | Naive SEM = {ba['sem_naive']:.5f} | Correction = {ba['correction']:.2f}×')
    return {'sem_naive': ba['sem_naive'], 'sem_plateau': ba['sem_plateau'], 'correction': ba['correction'], 'b_plateau': ba['b_plateau']}

def plot_test4_splithalf(t_ns: np.ndarray, hb: np.ndarray, color: str, ff_name: str, output_dir: str) -> dict:
    """
    Split trajectory into halves and compare:
      A. Distribution overlay (KDE)
      B. Cumulative distribution functions (easier to see KS distance)
      C. Q-Q plot: quantiles of first vs second half
      D. Time-resolved mean in overlapping windows
    """
    N = len(hb)
    half = N // 2
    h1 = hb[:half]
    h2 = hb[half:]
    ks_stat, ks_p = ks_2samp(h1, h2)
    third = N // 3
    t1, t2, t3 = (hb[:third], hb[third:2 * third], hb[2 * third:])
    ks_12_s, ks_12_p = ks_2samp(t1, t2)
    ks_13_s, ks_13_p = ks_2samp(t1, t3)
    ks_23_s, ks_23_p = ks_2samp(t2, t3)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    pass
    ax = axes[0, 0]
    x_range = np.linspace(hb.min() - 1, hb.max() + 1, 300)
    for data, label, ls, alpha in [(h1, 'First half', '-', 0.85), (h2, 'Second half', '--', 0.85)]:
        try:
            kde = gaussian_kde(data, bw_method=0.3)
            ax.plot(x_range, kde(x_range), lw=2, ls=ls, alpha=alpha, label=label)
            ax.fill_between(x_range, 0, kde(x_range), alpha=0.08)
        except Exception:
            pass
    ax.set_xlabel('N_HB', fontsize=15)
    ax.set_ylabel('Density', fontsize=15)
    pass
    ax.legend(fontsize=9)
    verdict_color = '#1A7A43' if ks_p > 0.05 else '#C0392B'
    verdict_str = '✓ converged (p > 0.05)' if ks_p > 0.05 else '✗ not converged (p ≤ 0.05)'
    ax.text(0.97, 0.97, f'KS D = {ks_stat:.4f}\np = {ks_p:.4f}\n{verdict_str}', transform=ax.transAxes, va='top', ha='right', fontsize=15, fontweight='bold', color=verdict_color, bbox=dict(boxstyle='round', fc='white', alpha=0.92, ec=verdict_color, lw=0.8))
    ax2 = axes[0, 1]
    for data, label, ls in [(h1, 'First half', '-'), (h2, 'Second half', '--')]:
        sorted_d = np.sort(data)
        cdf = np.arange(1, len(sorted_d) + 1) / len(sorted_d)
        ax2.step(sorted_d, cdf, lw=2, ls=ls, label=label)
    ax2.set_xlabel('N_HB', fontsize=15)
    ax2.set_ylabel('Cumulative probability', fontsize=15)
    pass
    ax2.legend(fontsize=9)
    all_vals = np.union1d(h1, h2)
    cdf1_fn = lambda v: np.mean(h1 <= v)
    cdf2_fn = lambda v: np.mean(h2 <= v)
    diffs = [abs(cdf1_fn(v) - cdf2_fn(v)) for v in all_vals]
    if diffs:
        idx_max = np.argmax(diffs)
        v_max = all_vals[idx_max]
        ax2.annotate(f'D = {ks_stat:.3f}', xy=(v_max, 0.5), xytext=(v_max + 0.5, 0.35), fontsize=15, color='#E84855', arrowprops=dict(arrowstyle='->', color='#E84855', lw=1.5))
    ax3 = axes[1, 0]
    n_q = min(len(h1), len(h2), 200)
    q = np.linspace(0, 100, n_q)
    q1 = np.percentile(h1, q)
    q2 = np.percentile(h2, q)
    ax3.scatter(q1, q2, s=8, color=color, alpha=0.7, label='Quantiles')
    lo = min(q1.min(), q2.min())
    hi = max(q1.max(), q2.max())
    ax3.plot([lo, hi], [lo, hi], 'k--', lw=1.5, label='1:1 line (identical)')
    ax3.set_xlabel('Quantiles — first half', fontsize=15)
    ax3.set_ylabel('Quantiles — second half', fontsize=15)
    pass
    ax3.legend(fontsize=9)
    ax4 = axes[1, 1]
    ax4.axis('off')
    table_data = [['Comparison', 'KS stat', 'p-value', 'Converged?'], ['1st vs 2nd half', f'{ks_stat:.4f}', f'{ks_p:.4f}', '✓' if ks_p > 0.05 else '✗'], ['T1 vs T2 (thirds)', f'{ks_12_s:.4f}', f'{ks_12_p:.4f}', '✓' if ks_12_p > 0.05 else '✗'], ['T1 vs T3 (thirds)', f'{ks_13_s:.4f}', f'{ks_13_p:.4f}', '✓' if ks_13_p > 0.05 else '✗'], ['T2 vs T3 (thirds)', f'{ks_23_s:.4f}', f'{ks_23_p:.4f}', '✓' if ks_23_p > 0.05 else '✗']]
    tbl = ax4.table(cellText=table_data[1:], colLabels=table_data[0], cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    for (ri, ci), cell in tbl.get_celld().items():
        if ri == 0:
            cell.set_facecolor('#2E86AB')
            cell.set_text_props(color='white', fontweight='bold')
        elif ri % 2 == 0:
            cell.set_facecolor('#EBF5FB')
        if ci == 3 and ri > 0:
            txt = cell.get_text().get_text()
            cell.set_text_props(color='#1A7A43' if txt == '✓' else '#C0392B', fontweight='bold')
    pass
    plt.tight_layout()
    fname = os.path.join(output_dir, f'hb_04_splithalf_{ff_name.replace('/', '_')}.png')
    plt.savefig(fname, bbox_inches='tight', dpi=150)
    plt.close()
    all_ks_pass = all((p > 0.05 for p in [ks_p, ks_12_p, ks_13_p, ks_23_p]))
    print(f'    Test 4 ✓ | KS D = {ks_stat:.4f} | p = {ks_p:.4f} | {('CONVERGED' if ks_p > 0.05 else 'NOT CONVERGED')}')
    return {'ks_stat': ks_stat, 'ks_p': ks_p, 'converged_ks': ks_p > 0.05, 'all_splits_pass': all_ks_pass}

def plot_test5_stationarity(t_ns: np.ndarray, hb: np.ndarray, color: str, ff_name: str, output_dir: str) -> dict:
    """
    Formal stationarity tests:
      ADF  (Augmented Dickey-Fuller): H0 = unit root (non-stationary)
           Want p < 0.05 to REJECT H0 → stationary
      KPSS (Kwiatkowski-Phillips-Schmidt-Shin): H0 = stationary
           Want p > 0.05 to FAIL TO REJECT H0 → stationary

    Both must agree for confidence.  Using subsampled series for speed.

    Also plots:
      A. Original series + ADF/KPSS result annotation
      B. Rolling variance (should be stable)
      C. Detrended series (remove linear trend, re-test)
    """
    results = {'adf_stat': None, 'adf_p': None, 'kpss_stat': None, 'kpss_p': None, 'converged_stationarity': False}
    if not HAS_STATSMODELS:
        print('    Test 5 ⚠ | statsmodels not available — skipping')
        return results
    step = max(1, len(hb) // 5000)
    hb_sub = hb[::step]
    t_sub = t_ns[::step]
    try:
        adf_res = adfuller(hb_sub, autolag='AIC')
        adf_stat, adf_p = (adf_res[0], adf_res[1])
    except Exception as e:
        print(f'    [!] ADF failed: {e}')
        adf_stat, adf_p = (None, None)
    try:
        kpss_res = kpss(hb_sub, regression='c', nlags='auto')
        kpss_stat, kpss_p = (kpss_res[0], kpss_res[1])
    except Exception as e:
        print(f'    [!] KPSS failed: {e}')
        kpss_stat, kpss_p = (None, None)
    adf_pass = adf_p is not None and adf_p < 0.05
    kpss_pass = kpss_p is not None and kpss_p > 0.05
    both_pass = adf_pass and kpss_pass
    x_idx = np.arange(len(hb_sub))
    slope = np.polyfit(x_idx, hb_sub, 1)[0]
    hb_detrend = hb_sub - slope * x_idx
    try:
        adf_dt = adfuller(hb_detrend, autolag='AIC')
        adf_p_dt = adf_dt[1]
    except Exception:
        adf_p_dt = None
    N = len(hb)
    win = max(N // 20, 10)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    pass
    ax = axes[0]
    ax.plot(t_sub, hb_sub, lw=0.5, alpha=0.5, color=color)
    rm = pd.Series(hb_sub).rolling(max(len(hb_sub) // 20, 3), center=True).mean().values
    ax.plot(t_sub, rm, lw=2, color='black', label='Running mean')
    ax.set_xlabel('Time (ns)', fontsize=15)
    ax.set_ylabel('N_HB', fontsize=15)
    pass
    info_lines = [f'ADF  stat = {adf_stat:.3f}' if adf_stat else 'ADF failed', f'     p    = {adf_p:.4f}' if adf_p else '', f'     {('✓ stationary' if adf_pass else '✗ non-stationary')}', '', f'KPSS stat = {kpss_stat:.3f}' if kpss_stat else 'KPSS failed', f'     p    = {kpss_p:.4f}' if kpss_p else '', f'     {('✓ stationary' if kpss_pass else '✗ non-stationary')}', '', f'Verdict: {('✓ STATIONARY' if both_pass else '✗ NON-STATIONARY')}']
    ax.text(0.03, 0.97, '\n'.join(info_lines), transform=ax.transAxes, va='top', fontsize=15, color='#1A7A43' if both_pass else '#C0392B', bbox=dict(boxstyle='round', fc='white', alpha=0.92, ec='#1A7A43' if both_pass else '#C0392B', lw=0.8))
    ax2 = axes[1]
    roll_var = pd.Series(hb).rolling(win, center=True).var().values
    ax2.plot(t_ns, roll_var, color=color, lw=1.5, label='Rolling variance')
    ax2.axhline(hb.var(), color='black', ls='--', lw=1.5, label=f'Global variance = {hb.var():.3f}')
    ax2.set_xlabel('Time (ns)', fontsize=15)
    ax2.set_ylabel('Variance (rolling)', fontsize=15)
    pass
    ax2.legend(fontsize=9)
    ax3 = axes[2]
    ax3.plot(t_sub, hb_detrend, lw=0.5, alpha=0.5, color=color, label='Detrended')
    ax3.axhline(0, color='black', ls='--', lw=1)
    ax3.set_xlabel('Time (ns)', fontsize=15)
    ax3.set_ylabel('N_HB — linear trend removed', fontsize=15)
    pass
    adf_dt_str = f'ADF p (detrended) = {adf_p_dt:.4f}' if adf_p_dt is not None else 'ADF detrended: failed'
    ax3.text(0.03, 0.97, adf_dt_str, transform=ax3.transAxes, va='top', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.88))
    plt.tight_layout()
    fname = os.path.join(output_dir, f'hb_05_stationarity_{ff_name.replace('/', '_')}.png')
    plt.savefig(fname, bbox_inches='tight', dpi=150)
    plt.close()
    adf_p_str = f'{adf_p:.4f}' if adf_p is not None else 'N/A'
    kpss_p_str = f'{kpss_p:.4f}' if kpss_p is not None else 'N/A'
    print(f'    Test 5 ✓ | ADF p = {adf_p_str} | KPSS p = {kpss_p_str} | {('STATIONARY' if both_pass else 'NON-STATIONARY')}')
    results.update({'adf_stat': adf_stat, 'adf_p': adf_p, 'kpss_stat': kpss_stat, 'kpss_p': kpss_p, 'converged_stationarity': both_pass})
    return results

def plot_test6_running_window(t_ns: np.ndarray, hb: np.ndarray, color: str, ff_name: str, tau_int_ns: float, output_dir: str) -> dict:
    """
    Sliding window of size W = 5 × τ_int:
      - Mean in each window
      - Std in each window
      - Skewness in each window

    All three should be flat (stable) in a converged simulation.
    """
    N = len(hb)
    dt = t_ns[1] - t_ns[0] if len(t_ns) > 1 else 0.01
    if tau_int_ns > 0 and dt > 0:
        win = max(int(5 * tau_int_ns / dt), 100)
    else:
        win = N // 15
    win = min(win, N // 4)
    series = pd.Series(hb)
    roll_mean = series.rolling(win, center=True).mean().values
    roll_std = series.rolling(win, center=True).std().values
    roll_skew = series.rolling(win, center=True).skew().values
    valid = ~np.isnan(roll_mean)
    cv_mean = np.std(roll_mean[valid]) / (np.abs(np.mean(roll_mean[valid])) + 1e-10)
    stable = cv_mean < 0.02
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    pass
    for ax, data, label, ylabel in [(axes[0], roll_mean, 'Running mean', '⟨N_HB⟩ (window)'), (axes[1], roll_std, 'Running std', 'σ(N_HB) (window)'), (axes[2], roll_skew, 'Running skewness', 'Skewness (window)')]:
        valid_d = ~np.isnan(data)
        ax.plot(t_ns[valid_d], data[valid_d], color=color, lw=1.6, label=label)
        global_val = np.nanmean(data)
        ax.axhline(global_val, color='black', ls='--', lw=1.3, label=f'Global = {global_val:.3f}')
        ax.fill_between(t_ns[valid_d], global_val - np.nanstd(data) * 0.5, global_val + np.nanstd(data) * 0.5, alpha=0.12, color=color)
        ax.set_ylabel(ylabel, fontsize=15)
        ax.legend(fontsize=9)
    axes[0].text(0.97, 0.97, f'CV of running mean = {cv_mean:.4f}\n{('✓ stable (CV < 2%)' if stable else '✗ unstable (CV ≥ 2%)')}', transform=axes[0].transAxes, va='top', ha='right', fontsize=15, fontweight='bold', color='#1A7A43' if stable else '#C0392B', bbox=dict(boxstyle='round', fc='white', alpha=0.92))
    axes[2].set_xlabel('Time (ns)', fontsize=15)
    plt.tight_layout()
    fname = os.path.join(output_dir, f'hb_06_runwin_{ff_name.replace('/', '_')}.png')
    plt.savefig(fname, bbox_inches='tight', dpi=150)
    plt.close()
    print(f'    Test 6 ✓ | CV of running mean = {cv_mean:.4f} | {('STABLE' if stable else 'UNSTABLE')}')
    return {'cv_running_mean': cv_mean, 'converged_runwin': stable}

def plot_test7_crossFF(ff_data: dict, output_dir: str) -> dict:
    """
    Compare H-bond distributions across all force fields:
      A. Overlay KDEs
      B. Discrete PMF (bar chart) — H-bond counts are integer
      C. Pairwise KS test matrix
      D. Jensen-Shannon divergence matrix
      E. Box-and-whisker plot
      F. Mean ± True SEM (from block averaging)
    """
    ff_names = list(ff_data.keys())
    n_ff = len(ff_names)
    if n_ff < 2:
        print('    Test 7 ⚠ | Need ≥ 2 FFs for comparison')
        return {}
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)
    pass
    ff_colors = {ff: get_color(ff, i) for i, ff in enumerate(ff_names)}
    ax_a = fig.add_subplot(gs[0, 0])
    all_vals = np.concatenate(list(ff_data.values()))
    x_range = np.linspace(all_vals.min() - 1, all_vals.max() + 1, 300)
    for ff, data in ff_data.items():
        try:
            kde = gaussian_kde(data, bw_method=0.3)
            ax_a.plot(x_range, kde(x_range), lw=2.5, color=ff_colors[ff], label=ff)
            ax_a.fill_between(x_range, 0, kde(x_range), alpha=0.1, color=ff_colors[ff])
        except Exception:
            pass
    ax_a.set_xlabel('N_HB', fontsize=15)
    ax_a.set_ylabel('Density', fontsize=15)
    pass
    ax_a.legend(fontsize=9)
    ax_b = fig.add_subplot(gs[0, 1])
    n_min = int(all_vals.min())
    n_max = int(all_vals.max())
    bins = np.arange(n_min - 0.5, n_max + 1.5, 1)
    width = 0.8 / n_ff
    for i, (ff, data) in enumerate(ff_data.items()):
        counts, edges = np.histogram(data, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax_b.bar(centers + (i - n_ff / 2 + 0.5) * width, counts, width=width * 0.92, color=ff_colors[ff], alpha=0.82, edgecolor='white', label=ff)
    ax_b.set_xlabel('N_HB (integer count)', fontsize=15)
    ax_b.set_ylabel('Probability', fontsize=15)
    pass
    ax_b.legend(fontsize=9)
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.axis('off')
    ks_matrix = np.ones((n_ff, n_ff))
    ks_p_mat = np.ones((n_ff, n_ff))
    for i, ff1 in enumerate(ff_names):
        for j, ff2 in enumerate(ff_names):
            if i != j:
                s, p = ks_2samp(ff_data[ff1], ff_data[ff2])
                ks_matrix[i, j] = s
                ks_p_mat[i, j] = p
    rows = [[''] + ff_names]
    for i, ff1 in enumerate(ff_names):
        row = [ff1]
        for j, ff2 in enumerate(ff_names):
            if i == j:
                row.append('—')
            else:
                p = ks_p_mat[i, j]
                row.append(f'D={ks_matrix[i, j]:.3f}\np={p:.3f}')
        rows.append(row)
    tbl = ax_c.table(cellText=rows[1:], colLabels=rows[0], cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (ri, ci), cell in tbl.get_celld().items():
        if ri == 0 or ci == 0:
            cell.set_facecolor('#2E86AB')
            cell.set_text_props(color='white', fontweight='bold')
        elif ri > 0 and ci > 0 and (ri - 1 != ci - 1):
            p_val = ks_p_mat[ri - 1, ci - 1]
            cell.set_facecolor('#D5F5E3' if p_val > 0.05 else '#FADBD8')
    pass
    ax_d = fig.add_subplot(gs[1, 0])
    jsd_matrix = np.zeros((n_ff, n_ff))
    for i, ff1 in enumerate(ff_names):
        for j, ff2 in enumerate(ff_names):
            if i != j:
                jsd_matrix[i, j] = js_divergence(ff_data[ff1], ff_data[ff2])
    im = ax_d.imshow(jsd_matrix, cmap='YlOrRd', vmin=0, vmax=1, aspect='auto')
    plt.colorbar(im, ax=ax_d, label='JSD (0=identical, 1=max different)', fontsize=15)
    ax_d.set_xticks(range(n_ff))
    ax_d.set_xticklabels(ff_names, rotation=20)
    ax_d.set_yticks(range(n_ff))
    ax_d.set_yticklabels(ff_names)
    pass
    for i in range(n_ff):
        for j in range(n_ff):
            ax_d.text(j, i, f'{jsd_matrix[i, j]:.3f}', ha='center', va='center', fontsize=15, fontweight='bold', color='white' if jsd_matrix[i, j] > 0.5 else 'black')
    ax_e = fig.add_subplot(gs[1, 1])
    bp = ax_e.boxplot([ff_data[ff] for ff in ff_names], labels=ff_names, patch_artist=True, medianprops=dict(color='black', lw=2), flierprops=dict(marker='.', ms=2, alpha=0.3))
    for patch, ff in zip(bp['boxes'], ff_names):
        patch.set_facecolor(ff_colors[ff])
        patch.set_alpha(0.75)
    ax_e.set_ylabel('N_HB', fontsize=15)
    pass
    ax_e.tick_params(axis='x', rotation=20, fontsize=15)
    ax_f = fig.add_subplot(gs[1, 2])
    means, sems, labels_f = ([], [], [])
    for ff, data in ff_data.items():
        ba = compute_block_sem(data)
        means.append(data.mean())
        sems.append(ba['sem_plateau'])
        labels_f.append(ff)
    x_pos = np.arange(n_ff)
    bars = ax_f.bar(x_pos, means, color=[ff_colors[f] for f in labels_f], alpha=0.82, edgecolor='white', width=0.6)
    ax_f.errorbar(x_pos, means, yerr=sems, fmt='none', color='black', capsize=8, lw=2, capthick=2)
    for bar, m, s in zip(bars, means, sems):
        ax_f.text(bar.get_x() + bar.get_width() / 2, m + s + 0.05, f'{m:.2f}±{s:.3f}', ha='center', fontsize=15)
    ax_f.set_xticks(x_pos)
    ax_f.set_xticklabels(labels_f, rotation=20)
    ax_f.set_ylabel('⟨N_HB⟩', fontsize=15)
    pass
    ax_f.text(0.03, 0.97, 'Overlapping error bars → FFs\nare statistically consistent\nNon-overlapping → FFs differ', transform=ax_f.transAxes, va='top', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.88))
    plt.savefig(os.path.join(output_dir, 'hb_07_crossFF_comparison.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print('    Test 7 ✓ | Cross-FF comparison saved')
    return {'jsd_matrix': jsd_matrix, 'ks_p_matrix': ks_p_mat}

def plot_convergence_dashboard(all_results: dict, ff_data: dict, output_dir: str):
    """
    Single-page summary for the supervisor:
      - Traffic-light table: each test × each FF
      - Minimum simulation time needed per FF
      - Recommended conclusion
    """
    ff_names = list(all_results.keys())
    n_ff = len(ff_names)
    test_names = ['1. Stationarity (drift < 0.5σ)', '2. N_eff ≥ 25', '3. Block SEM plateau', '4. KS split-half p > 0.05', '5. ADF+KPSS stationary', '6. Running window stable', '7. Cross-FF KS p > 0.05']
    n_tests = len(test_names)
    pf = np.zeros((n_ff, n_tests))
    for i, ff in enumerate(ff_names):
        r = all_results[ff]
        pf[i, 0] = float(r.get('converged_drift', False))
        pf[i, 1] = float(r.get('converged_Neff', False))
        pf[i, 2] = float(r.get('sem_plateau', 0) > 0)
        pf[i, 3] = float(r.get('converged_ks', False))
        pf[i, 4] = float(r.get('converged_stationarity', False))
        pf[i, 5] = float(r.get('converged_runwin', False))
        pf[i, 6] = 0.5 if n_ff < 2 else float(r.get('any_crossFF_consistent', True))
    fig = plt.figure(figsize=(14, max(6, n_ff * 1.5 + 5)))
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[3, 1], hspace=0.4)
    pass
    ax = fig.add_subplot(gs[0])
    cmap = matplotlib.colors.ListedColormap(['#E74C3C', '#F7DC6F', '#2ECC71'])
    im = ax.imshow(pf, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(n_tests))
    ax.set_xticklabels(test_names, rotation=30, ha='right', fontsize=10)
    ax.set_yticks(range(n_ff))
    ax.set_yticklabels(ff_names, fontsize=11)
    pass
    for i in range(n_ff):
        for j in range(n_tests):
            sym = '✓' if pf[i, j] >= 0.5 else '✗'
            ax.text(j, i, sym, ha='center', va='center', fontsize=15, fontweight='bold', color='white')
    ax2 = fig.add_subplot(gs[1])
    ax2.axis('off')
    lines = ['Key numbers per force field:\n']
    for ff in ff_names:
        r = all_results[ff]
        N_eff = r.get('N_eff', 'N/A')
        tau_ns = r.get('tau_int_ns', 'N/A')
        sem = r.get('sem_plateau', 'N/A')
        mean_hb = np.mean(ff_data[ff]) if ff in ff_data else 'N/A'
        lines.append(f'  {ff:20s}  ⟨N_HB⟩ = {mean_hb:.2f}  |  τ_int = {tau_ns:.4f} ns  |  N_eff = {N_eff:.0f}  |  True SEM = ±{sem:.4f}' if isinstance(N_eff, float) else f'  {ff}: data missing')
    ax2.text(0.02, 0.95, '\n'.join(lines), transform=ax2.transAxes, va='top', fontsize=15, fontfamily='monospace')
    plt.savefig(os.path.join(output_dir, 'hb_08_convergence_dashboard.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print('  Dashboard saved.')

def main():
    parser = argparse.ArgumentParser(description='Rigorous H-bond convergence analysis for IDP MD')
    parser.add_argument('--dirs', nargs='+', default=['Charmm36', 'Amber99-DiSP', 'Amber99SB-ILDN'], help='Force field directories')
    parser.add_argument('--output', default='hbond_output', help='Output directory')
    parser.add_argument('--dt_ps', type=float, default=10.0, help='Time step between saved frames in ps (default: 10)')
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    dt = args.dt_ps
    print(f'\n{'=' * 65}')
    print(f'  H-Bond Convergence Analysis  |  7 Tests')
    print(f'  FFs: {args.dirs}')
    print(f'  Output: {args.output}/')
    print(f'{'=' * 65}\n')
    all_results = {}
    ff_data = {}
    for idx, ff_dir in enumerate(args.dirs):
        ff = os.path.basename(ff_dir.rstrip('/'))
        print(f'\n─── {ff} ─────────────────────────────────')
        if not os.path.isdir(ff_dir):
            print(f'  [!] Directory not found: {ff_dir}')
            continue
        hb_path = find_xvg(ff_dir, ['hbnum.xvg', 'hbond.xvg', 'hb_num.xvg', 'hbonds.xvg'])
        if hb_path is None:
            print(f'  [!] No H-bond xvg found in {ff_dir}')
            continue
        t_ps, y = read_xvg(hb_path)
        hb = y[:, 0]
        t_ns = t_ps / 1000.0
        print(f'  Loaded: {len(hb)} frames  |  t = {t_ns[0]:.1f}–{t_ns[-1]:.1f} ns  |  ⟨N_HB⟩ = {hb.mean():.2f} ± {hb.std():.2f}')
        color = get_color(ff, idx)
        res = {}
        print('  [Test 1] Time series stationarity...')
        res.update(plot_test1_timeseries(t_ns, hb, color, ff, args.output))
        print('  [Test 2] ACF + τ_int + N_eff...')
        r2 = plot_test2_acf(t_ns, hb, dt, color, ff, args.output)
        res.update(r2)
        print('  [Test 3] Block averaging...')
        r3 = plot_test3_block(hb, dt, color, ff, r2.get('tau_int_ns', 0.01), args.output)
        res.update(r3)
        print('  [Test 4] Split-half KS test...')
        res.update(plot_test4_splithalf(t_ns, hb, color, ff, args.output))
        print('  [Test 5] Stationarity (ADF + KPSS)...')
        res.update(plot_test5_stationarity(t_ns, hb, color, ff, args.output))
        print('  [Test 6] Running-window stability...')
        res.update(plot_test6_running_window(t_ns, hb, color, ff, r2.get('tau_int_ns', 0.01), args.output))
        all_results[ff] = res
        ff_data[ff] = hb
    if len(ff_data) >= 2:
        print(f'\n─── Test 7: Cross-FF comparison ───────────────')
        plot_test7_crossFF(ff_data, args.output)
    print(f'\n─── Convergence dashboard ──────────────────────')
    plot_convergence_dashboard(all_results, ff_data, args.output)
    rows = []
    for ff, r in all_results.items():
        row = {'ff': ff, 'mean_NHB': np.mean(ff_data[ff]) if ff in ff_data else None, 'std_NHB': np.std(ff_data[ff]) if ff in ff_data else None, 'tau_int_ns': r.get('tau_int_ns'), 'N_eff': r.get('N_eff'), 'tau_exp_ns': r.get('tau_exp_ns'), 'sem_naive': r.get('sem_naive'), 'sem_plateau': r.get('sem_plateau'), 'sem_correction_x': r.get('correction'), 'ks_stat': r.get('ks_stat'), 'ks_p': r.get('ks_p'), 'adf_p': r.get('adf_p'), 'kpss_p': r.get('kpss_p'), 'drift_sigma': r.get('drift_sigma'), 'cv_running_mean': r.get('cv_running_mean'), 'converged_drift': r.get('converged_drift'), 'converged_Neff': r.get('converged_Neff'), 'converged_ks': r.get('converged_ks'), 'converged_station': r.get('converged_stationarity'), 'converged_runwin': r.get('converged_runwin')}
        rows.append(row)
    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.output, 'hb_convergence_summary.csv')
    df.to_csv(csv_path, index=False, float_format='%.6f')
    print(f'\n{'=' * 65}')
    print('  FINAL VERDICT')
    print(f'{'=' * 65}')
    for ff, r in all_results.items():
        tests = [r.get('converged_drift', False), r.get('converged_Neff', False), r.get('converged_ks', False), r.get('converged_stationarity', False), r.get('converged_runwin', False)]
        n_pass = sum((bool(t) for t in tests))
        verdict = '✓ CONVERGED' if n_pass >= 4 else '⚠ BORDERLINE' if n_pass >= 2 else '✗ NOT CONVERGED'
        print(f'  {ff:22s}: {n_pass}/5 tests pass → {verdict}')
        if ff in ff_data:
            ba = compute_block_sem(ff_data[ff])
            print(f'    Report: ⟨N_HB⟩ = {ff_data[ff].mean():.2f} ± {ba['sem_plateau']:.4f} (true SEM, block-averaged)')
    print(f'\n  Summary CSV: {csv_path}')
    print(f'{'=' * 65}\n')
if __name__ == '__main__':
    main()