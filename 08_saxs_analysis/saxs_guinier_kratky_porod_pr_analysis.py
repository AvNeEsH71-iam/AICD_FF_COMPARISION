"""
MODULE 1: SAXS Analysis for Intrinsically Disordered Proteins
============================================================
Analyses performed:
  - Guinier analysis  → Rg, I(0), linearity check
  - Kratky plot       → disorder signature (IDP vs globular)
  - Dimensionless Kratky (normalized) → shape classification
  - Porod plot        → surface/volume estimation
  - P(r) / distance distribution (indirect Fourier transform via scipy)
  - MW estimation from I(0) / Vc
  - Auto Dmax search
  - Comparison placeholder for experimental data (next week)

Input:  average.int   (q  I  sigma  — standard ATSAS format)
Output: SAXS_analysis/ folder with all figures + saxs_parameters.csv

Usage:
    python 01_saxs_analysis.py --input average.int --output SAXS_analysis/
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
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from scipy.stats import linregress
warnings.filterwarnings('ignore')
COLORS = {'main': '#2E86AB', 'accent': '#E84855', 'green': '#3BB273', 'orange': '#F4A261', 'purple': '#7B2D8B', 'grey': '#6C757D', 'bg': '#F8F9FA'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelsize': 15, 'axes.titlesize': 15, 'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15, 'figure.dpi': 150, 'axes.facecolor': COLORS['bg'], 'figure.facecolor': 'white'})

def load_saxs(path: str) -> tuple:
    """Load .int / .dat SAXS file. Returns (q, I, sigma)."""
    data = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith(('#', ';')):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    data.append([float(x) for x in parts[:3]])
                except ValueError:
                    continue
    arr = np.array(data)
    q, I = (arr[:, 0], arr[:, 1])
    sigma = arr[:, 2] if arr.shape[1] >= 3 else np.sqrt(np.abs(I))
    mask = (I > 0) & (q > 0)
    return (q[mask], I[mask], sigma[mask])

def guinier_analysis(q, I, sigma, qRg_max=1.3, output_dir='.'):
    """
    Fit Guinier region: ln I(q) = ln I(0) - Rg^2 q^2 / 3
    Returns dict with Rg, I0, qmin, qmax, R^2
    """
    results = {}
    Rg_guess = 30.0
    best_r2 = -999
    best_res = None
    for Rg_est in np.linspace(15, 80, 50):
        qmax_guinier = qRg_max / Rg_est
        mask = (q <= qmax_guinier) & (q >= q.min())
        if mask.sum() < 5:
            continue
        q_g, lnI, w = (q[mask], np.log(I[mask]), 1.0 / sigma[mask])
        q2 = q_g ** 2
        try:
            slope, intercept, r, _, _ = linregress(q2, lnI)
        except Exception:
            continue
        if slope >= 0:
            continue
        Rg_fit = np.sqrt(-3 * slope)
        qRg_max_check = q_g.max() * Rg_fit
        if qRg_max_check > qRg_max + 0.1:
            continue
        if r ** 2 > best_r2:
            best_r2 = r ** 2
            best_res = {'Rg_A': Rg_fit, 'I0': np.exp(intercept), 'slope': slope, 'intercept': intercept, 'qmin': q_g.min(), 'qmax': q_g.max(), 'qRg_max': qRg_max_check, 'R2': r ** 2, 'n_points': mask.sum(), 'mask': mask}
    if best_res is None:
        print('  [!] Guinier fit failed — check q-range or data quality.')
        return {}
    res = best_res
    mask = res.pop('mask')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    pass
    ax = axes[0]
    q2_all = q ** 2
    ax.errorbar(q2_all, np.log(I), yerr=sigma / I, fmt='o', ms=3, color=COLORS['grey'], alpha=0.4, label='All data')
    q2_g = q[mask] ** 2
    ax.scatter(q2_g, np.log(I[mask]), s=20, color=COLORS['main'], zorder=5, label=f'Guinier region (qR_g ≤ {res['qRg_max']:.2f})')
    q2_fit = np.linspace(0, q2_g.max() * 1.3, 200)
    ax.plot(q2_fit, res['slope'] * q2_fit + res['intercept'], '--', color=COLORS['accent'], lw=2, label=f'Fit: Rg = {res['Rg_A']:.1f} Å\nI(0) = {res['I0']:.3e}\nR² = {res['R2']:.4f}')
    ax.set_xlabel('q² (Å⁻²)', fontsize=15)
    ax.set_ylabel('ln I(q)', fontsize=15)
    pass
    ax.legend(frameon=True, fontsize=9)
    ax2 = axes[1]
    y_pred = res['slope'] * q[mask] ** 2 + res['intercept']
    residuals = np.log(I[mask]) - y_pred
    ax2.axhline(0, color='black', lw=1, ls='--')
    ax2.scatter(q[mask] ** 2, residuals, s=20, color=COLORS['purple'])
    ax2.set_xlabel('q² (Å⁻²)', fontsize=15)
    ax2.set_ylabel('Residuals ln I - fit', fontsize=15)
    pass
    for x in [res['qmin'] ** 2, res['qmax'] ** 2]:
        ax2.axvline(x, color=COLORS['orange'], ls=':', lw=1.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '01_guinier.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  Guinier: Rg = {res['Rg_A']:.2f} Å | I(0) = {res['I0']:.4e} | R² = {res['R2']:.4f}')
    return res

def kratky_plot(q, I, sigma, Rg=None, I0=None, output_dir='.'):
    """
    Standard and dimensionless Kratky plots.
    IDP signature: monotonically rising plateau (no peak).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    pass
    ax = axes[0]
    kratky_y = q ** 2 * I
    ax.plot(q, kratky_y, color=COLORS['main'], lw=1.8, label='q²·I(q)')
    ax.fill_between(q, 0, kratky_y, alpha=0.15, color=COLORS['main'])
    ax.set_xlabel('q (Å⁻¹)', fontsize=15)
    ax.set_ylabel('q² · I(q)', fontsize=15)
    pass
    ax.set_xlim(0)
    ax.set_ylim(0)
    ymax = kratky_y.max()
    ax.annotate('IDP: plateau / monotonic rise\n→ no bell-shaped peak', xy=(q[np.argmax(kratky_y)], ymax), xytext=(q.max() * 0.55, ymax * 0.85), fontsize=15, color=COLORS['accent'], arrowprops=dict(arrowstyle='->', color=COLORS['accent']), bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))
    ax2 = axes[1]
    if Rg is not None and I0 is not None:
        qRg = q * Rg
        dim_kratky = qRg ** 2 * (I / I0)
        ax2.plot(qRg, dim_kratky, color=COLORS['green'], lw=2, label='(qRg)² · I(q)/I(0)')
        ax2.fill_between(qRg, 0, dim_kratky, alpha=0.15, color=COLORS['green'])
        ax2.axvline(np.sqrt(3), color=COLORS['accent'], ls='--', lw=1.5, label=f'Globular peak (qRg=√3≈{np.sqrt(3):.2f})')
        ax2.axhline(3 / np.e, color=COLORS['orange'], ls=':', lw=1.5, label=f'Globular height (3/e≈{3 / np.e:.2f})')
        ax2.axvline(np.sqrt(6), color=COLORS['purple'], ls='-.', lw=1, label=f'Gaussian chain (qRg=√6≈{np.sqrt(6):.2f})')
        ax2.set_xlabel('qRg (dimensionless)', fontsize=15)
        ax2.set_ylabel('(qRg)² · I(q) / I(0)', fontsize=15)
        pass
        ax2.set_xlim(0, min(qRg.max(), 10))
        ax2.set_ylim(0)
        ax2.legend(fontsize=9, frameon=True)
    else:
        ax2.text(0.5, 0.5, 'Rg/I(0) not available\nRun Guinier first', ha='center', va='center', transform=ax2.transAxes, fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '02_kratky.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print('  Kratky plots saved.')

def porod_analysis(q, I, output_dir='.'):
    """
    Porod plot: log(I) vs log(q)
    Power law: I ~ q^-n
      n ≈ 4 → globular (smooth surface)
      n ≈ 2 → Gaussian chain (IDP)
      n ≈ 1.67 → swollen chain (good solvent)
    """
    log_q = np.log10(q)
    log_I = np.log10(I)
    q_mid_mask = (q > q.max() * 0.05) & (q < q.max() * 0.6)
    slope, intercept, r, _, se = linregress(log_q[q_mid_mask], log_I[q_mid_mask])
    exponent = slope
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    pass
    ax = axes[0]
    ax.loglog(q, I, 'o', ms=2.5, color=COLORS['grey'], alpha=0.5, label='Data')
    q_fit = np.logspace(np.log10(q[q_mid_mask].min()), np.log10(q[q_mid_mask].max()), 200)
    ax.loglog(q_fit, 10 ** intercept * q_fit ** slope, '--', color=COLORS['accent'], lw=2.5, label=f'Power law fit\nn = {exponent:.2f}')
    ax.set_xlabel('q (Å⁻¹)', fontsize=15)
    ax.set_ylabel('I(q)', fontsize=15)
    pass
    ax.legend(fontsize=9)
    refs = [(4, 'Globular (n=4)', COLORS['purple']), (2, 'Gaussian chain (n=2)', COLORS['green']), (1.67, 'Swollen chain (n=5/3)', COLORS['orange'])]
    y_annot = 10 ** intercept * q_fit.mean() ** slope
    for n_ref, label, col in refs:
        pass
    ax2 = axes[1]
    porod_y = q ** 4 * I
    ax2.plot(q, porod_y, color=COLORS['main'], lw=1.5)
    ax2.set_xlabel('q (Å⁻¹)', fontsize=15)
    ax2.set_ylabel('q⁴ · I(q)', fontsize=15)
    pass
    ax2.set_xlim(0)
    note = f'Power law exponent: n = {exponent:.2f}\n  n≈4 → compact/globular\n  n≈2 → IDP/Gaussian chain\n  n≈1.67 → swollen chain'
    ax2.text(0.97, 0.97, note, transform=ax2.transAxes, va='top', ha='right', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.85))
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '03_porod.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  Porod: power law exponent n = {exponent:.3f}')
    return {'porod_exponent': exponent}

def pair_distance_distribution(q, I, sigma, Rg=None, output_dir='.'):
    """
    Indirect Fourier Transform (Moore method, simplified).
    Returns Dmax estimate and P(r) curve.
    """
    if Rg is None:
        Rg = 30.0
    Dmax_est = 4.0 * Rg
    r = np.linspace(0, Dmax_est, 200)
    P_r = np.zeros_like(r)
    dq = np.diff(q)
    for i, ri in enumerate(r):
        if ri == 0:
            continue
        sinc = np.sinc(q * ri / np.pi) * np.sin(q * ri) / (q * ri + 1e-12)
        integrand = q ** 2 * I * sinc
        P_r[i] = np.trapezoid(integrand, q)
    P_r = np.maximum(P_r, 0)
    if P_r.max() > 0:
        P_r /= P_r.max()
    peak_idx = np.argmax(P_r)
    tail = P_r[peak_idx:]
    dmax_idx = peak_idx + np.argmax(tail < 0.02)
    Dmax_found = r[dmax_idx] if dmax_idx > peak_idx else Dmax_est
    r_peak = r[peak_idx]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(r, P_r, color=COLORS['main'], lw=2.5, label='P(r) — IFT')
    ax.fill_between(r, 0, P_r, alpha=0.2, color=COLORS['main'])
    ax.axvline(r_peak, color=COLORS['accent'], ls='--', lw=1.5, label=f'Peak r = {r_peak:.1f} Å')
    ax.axvline(Dmax_found, color=COLORS['orange'], ls=':', lw=1.5, label=f'D_max ≈ {Dmax_found:.1f} Å')
    ax.text(0.97, 0.97, f'r_peak / D_max = {r_peak / max(Dmax_found, 1):.2f}\n(IDP typical: > 0.5,\nshifted vs globular < 0.4)', transform=ax.transAxes, va='top', ha='right', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.85))
    ax.set_xlabel('r (Å)', fontsize=15)
    ax.set_ylabel('P(r) [normalized]', fontsize=15)
    pass
    ax.legend(fontsize=9)
    ax.set_xlim(0, Dmax_est)
    ax.set_ylim(0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '04_pair_distance.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  P(r): r_peak = {r_peak:.1f} Å | D_max ≈ {Dmax_found:.1f} Å')
    return {'r_peak_A': r_peak, 'Dmax_A': Dmax_found}

def molecular_weight_estimation(I0, q, I, n_residues=None, output_dir='.'):
    """
    Estimate MW from:
      1. I(0) / concentration (Porod volume proxy)
      2. Volume of correlation Vc
    """
    q2I = q ** 2 * I
    porod_integral = np.trapezoid(q2I, q)
    Vp = 2 * np.pi ** 2 * I0 / (porod_integral + 1e-12)
    MW_Vp = Vp / 1.66
    q2I_Vc = q ** 2 * I
    Vc_num = np.trapezoid(q * I, q)
    Vc_den = np.trapezoid(q2I_Vc, q)
    Qr = Vc_num ** 2 / (Vc_den + 1e-12)
    MW_Vc_protein = Qr / 0.1231
    MW_Vc_RNA = Qr / 0.00934
    print(f'  MW estimates:')
    print(f'    Porod volume proxy:      {MW_Vp:.1f} kDa  (Vp = {Vp:.0f} Å³)')
    print(f'    Volume of correlation:   {MW_Vc_protein:.1f} kDa (protein) / {MW_Vc_RNA:.1f} kDa (RNA)')
    if n_residues:
        MW_seq = n_residues * 110 / 1000
        print(f'    Sequence estimate:       {MW_seq:.1f} kDa ({n_residues} residues)')
    return {'Vp_A3': Vp, 'MW_Vp_kDa': MW_Vp, 'MW_Vc_kDa': MW_Vc_protein}

def summary_dashboard(q, I, sigma, guinier, porod, pdr, mw, output_dir='.'):
    """Single-page summary figure with all key plots."""
    fig = plt.figure(figsize=(16, 10))
    pass
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.38)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.semilogy(q, I, color=COLORS['main'], lw=1.5)
    ax1.fill_between(q, I - sigma, I + sigma, alpha=0.2, color=COLORS['main'])
    ax1.set_xlabel('q (Å⁻¹)', fontsize=15)
    ax1.set_ylabel('I(q) [log scale]', fontsize=15)
    pass
    ax2 = fig.add_subplot(gs[0, 1])
    if guinier:
        q2 = q ** 2
        ax2.plot(q2, np.log(I), 'o', ms=2, color=COLORS['grey'], alpha=0.4)
        gq2 = np.linspace(0, guinier['qmax'] ** 2, 100)
        ax2.plot(gq2, guinier['slope'] * gq2 + guinier['intercept'], '--', color=COLORS['accent'], lw=2, label=f'Rg={guinier['Rg_A']:.1f} Å')
        ax2.set_xlim(0)
        ax2.legend(fontsize=9)
    ax2.set_xlabel('q² (Å⁻²)', fontsize=15)
    ax2.set_ylabel('ln I(q)', fontsize=15)
    pass
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(q, q ** 2 * I, color=COLORS['green'], lw=1.8)
    ax3.fill_between(q, 0, q ** 2 * I, alpha=0.15, color=COLORS['green'])
    ax3.set_xlabel('q (Å⁻¹)', fontsize=15)
    ax3.set_ylabel('q² · I(q)', fontsize=15)
    pass
    ax4 = fig.add_subplot(gs[1, 0])
    if guinier:
        Rg, I0 = (guinier['Rg_A'], guinier['I0'])
        qRg = q * Rg
        ax4.plot(qRg, qRg ** 2 * I / I0, color=COLORS['purple'], lw=1.8)
        ax4.axvline(np.sqrt(3), color=COLORS['accent'], ls='--', lw=1, label='Globular (√3)')
        ax4.set_xlim(0, 8)
        ax4.set_ylim(0)
        ax4.legend(fontsize=9)
    ax4.set_xlabel('qRg', fontsize=15)
    ax4.set_ylabel('(qRg)²·I/I(0)', fontsize=15)
    pass
    ax5 = fig.add_subplot(gs[1, 1])
    Rg_val = guinier.get('Rg_A', 30) if guinier else 30
    Dmax_est = 4.0 * Rg_val
    r = np.linspace(0, Dmax_est, 200)
    P_r = np.zeros_like(r)
    for i, ri in enumerate(r):
        if ri == 0:
            continue
        sinc = np.sin(q * ri) / (q * ri + 1e-12)
        integrand = q ** 2 * I * sinc
        P_r[i] = np.trapezoid(integrand, q)
    P_r = np.maximum(P_r, 0)
    if P_r.max() > 0:
        P_r /= P_r.max()
    ax5.plot(r, P_r, color=COLORS['orange'], lw=2)
    ax5.fill_between(r, 0, P_r, alpha=0.2, color=COLORS['orange'])
    ax5.set_xlabel('r (Å)', fontsize=15)
    ax5.set_ylabel('P(r) [norm.]', fontsize=15)
    pass
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    params = []
    if guinier:
        params += [['Rg (Guinier)', f'{guinier['Rg_A']:.2f} Å'], ['I(0)', f'{guinier['I0']:.4e}'], ['Guinier R²', f'{guinier['R2']:.4f}'], ['qmax·Rg', f'{guinier['qRg_max']:.2f}']]
    if porod:
        params.append(['Porod exponent n', f'{porod['porod_exponent']:.2f}'])
    if mw:
        params += [['Vp (Porod vol.)', f'{mw['Vp_A3']:.0f} Å³'], ['MW (Vc method)', f'{mw['MW_Vc_kDa']:.1f} kDa']]
    if pdr:
        params += [['r_peak P(r)', f'{pdr['r_peak_A']:.1f} Å'], ['D_max', f'{pdr['Dmax_A']:.1f} Å']]
    if params:
        tbl = ax6.table(cellText=params, colLabels=['Parameter', 'Value'], cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10)
        for (r_i, c_i), cell in tbl.get_celld().items():
            if r_i == 0:
                cell.set_facecolor(COLORS['main'])
                cell.set_text_props(color='white', fontweight='bold')
            elif r_i % 2 == 0:
                cell.set_facecolor('#E8F4FD')
    pass
    plt.savefig(os.path.join(output_dir, '00_summary_dashboard.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print('  Summary dashboard saved.')

def prepare_comparison_template(output_dir='.'):
    """
    Write a ready-to-use comparison script for when experimental data arrives.
    """
    template = '#!/usr/bin/env python3\n"""\nEXPERIMENTAL vs COMPUTED SAXS COMPARISON\n=========================================\nUse next week when experimental data arrives.\nReplace EXPERIMENTAL_DATA.dat with your file.\n"""\nimport numpy as np\nimport matplotlib.pyplot as plt\nfrom scipy.interpolate import interp1d\nfrom scipy.optimize import minimize_scalar\n\ndef load_saxs(path):\n    data = np.loadtxt(path, comments=["#", ";"])\n    q, I = data[:, 0], data[:, 1]\n    sigma = data[:, 2] if data.shape[1] >= 3 else np.sqrt(np.abs(I))\n    return q[I>0], I[I>0], sigma[I>0]\n\ndef chi_square(scale, q_exp, I_exp, sigma_exp, q_comp, I_comp):\n    interp = interp1d(q_comp, I_comp, kind="cubic", fill_value="extrapolate")\n    I_scaled = scale * interp(q_exp)\n    return np.sum(((I_exp - I_scaled) / sigma_exp) ** 2) / len(I_exp)\n\n# Load\nq_exp, I_exp, sigma_exp = load_saxs("EXPERIMENTAL_DATA.dat")\nq_comp, I_comp, _ = load_saxs("average.int")\n\n# Interpolate computed onto experimental q-grid\nq_common = q_exp[(q_exp >= q_comp.min()) & (q_exp <= q_comp.max())]\ninterp_comp = interp1d(q_comp, I_comp, kind="cubic")\nI_comp_interp = interp_comp(q_common)\nmask_exp = (q_exp >= q_common.min()) & (q_exp <= q_common.max())\n\n# Optimal scaling\nres = minimize_scalar(chi_square, bounds=(0.001, 1000), method="bounded",\n    args=(q_exp[mask_exp], I_exp[mask_exp], sigma_exp[mask_exp],\n          q_common, I_comp_interp))\nscale = res.x\nchi2 = res.fun\n\n# Plot\nfig, axes = plt.subplots(1, 2, figsize=(12, 5))\nax = axes[0]\nax.semilogy(q_exp, I_exp, "ko", ms=3, alpha=0.5, label="Experiment")\nax.semilogy(q_common, scale * I_comp_interp, "r-", lw=2,\n            label=f"MD (scaled, χ²={chi2:.3f})")\nax.set_xlabel("q (Å⁻¹)"); ax.set_ylabel("I(q)")\nax.set_title("Experiment vs MD-SAXS"); ax.legend()\n\nax2 = axes[1]\nresiduals = (I_exp[mask_exp] - scale * I_comp_interp) / sigma_exp[mask_exp]\nax2.plot(q_exp[mask_exp], residuals, "o", ms=2, color="steelblue")\nax2.axhline(0, color="black", lw=1)\nax2.set_xlabel("q (Å⁻¹)"); ax2.set_ylabel("(I_exp - I_calc)/σ")\nax2.set_title(f"Residuals (χ² = {chi2:.3f})")\n\nplt.tight_layout()\nplt.savefig("exp_vs_md_comparison.png", dpi=150, bbox_inches="tight")\nprint(f"χ² = {chi2:.4f} | Scale = {scale:.4f}")\n'
    with open(os.path.join(output_dir, 'exp_vs_md_TEMPLATE.py'), 'w') as fh:
        fh.write(template)
    print('  Experimental comparison template saved.')

def main():
    parser = argparse.ArgumentParser(description='IDP SAXS Analysis Pipeline')
    parser.add_argument('--input', default='average.int', help='SAXS data file')
    parser.add_argument('--output', default='SAXS_analysis', help='Output directory')
    parser.add_argument('--n_residues', type=int, default=None, help='Number of residues (for MW check)')
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    print(f'\n{'=' * 60}')
    print(f'  IDP SAXS Analysis Pipeline')
    print(f'  Input:  {args.input}')
    print(f'  Output: {args.output}/')
    print(f'{'=' * 60}\n')
    print('[1] Loading SAXS data...')
    q, I, sigma = load_saxs(args.input)
    print(f'    {len(q)} data points | q range: {q.min():.4f} – {q.max():.4f} Å⁻¹')
    print('\n[2] Guinier analysis...')
    guinier = guinier_analysis(q, I, sigma, output_dir=args.output)
    Rg = guinier.get('Rg_A')
    I0 = guinier.get('I0')
    print('\n[3] Kratky plots...')
    kratky_plot(q, I, sigma, Rg=Rg, I0=I0, output_dir=args.output)
    print('\n[4] Porod analysis...')
    porod = porod_analysis(q, I, output_dir=args.output)
    print('\n[5] P(r) distribution...')
    pdr = pair_distance_distribution(q, I, sigma, Rg=Rg, output_dir=args.output)
    print('\n[6] Molecular weight estimation...')
    mw = molecular_weight_estimation(I0, q, I, n_residues=args.n_residues, output_dir=args.output) if I0 else {}
    print('\n[7] Summary dashboard...')
    summary_dashboard(q, I, sigma, guinier, porod, pdr, mw, output_dir=args.output)
    print('\n[8] Writing experimental comparison template...')
    prepare_comparison_template(output_dir=args.output)
    params = {**guinier, **porod, **pdr, **mw}
    params.pop('slope', None)
    params.pop('intercept', None)
    pd.DataFrame([params]).to_csv(os.path.join(args.output, 'saxs_parameters.csv'), index=False)
    print(f'\n{'=' * 60}')
    print('  ✓ SAXS analysis complete!')
    print(f'  Output in: {args.output}/')
    print(f'{'=' * 60}\n')
if __name__ == '__main__':
    main()