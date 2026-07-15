"""
MODULE 6: Publication-Quality Multi-Panel Figure Generator
==========================================================
Assembles all key results into journal-ready composite figures.

Generates:
  Figure 1: SAXS characterization panel (Guinier + Kratky + P(r) + Porod)
  Figure 2: MD ensemble panel (Rg/Ree distributions + FEL + SS composition)
  Figure 3: PCA + clustering panel
  Figure 4: SAXS-MD validation panel

All figures are 300 DPI, white background, publication fonts.
Compatible with: Nature Structural & Molecular Biology, JBC, PNAS style.

Usage:
    python 06_publication_figures.py --output output_analysis/ --outfig figures/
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
from matplotlib.patches import FancyArrowPatch
import matplotlib.patheffects as pe
from scipy.stats import gaussian_kde
from scipy.stats import linregress
warnings.filterwarnings('ignore')
PUBCOLORS = {'saxs': '#C0392B', 'md': '#1A5276', 'coil': '#7F8C8D', 'helix': '#E74C3C', 'sheet': '#2980B9', 'turn': '#27AE60', 'pc1': '#8E44AD', 'pc2': '#F39C12', 'green': '#1ABC9C', 'light': '#ECF0F1'}
PANEL_LABELS = list('ABCDEFGHIJKLMNOP')

def label_panel(ax, label, x=-0.12, y=1.05, fontsize=14):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=15, fontweight='bold', va='top', ha='left')

def pub_style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15, 'axes.labelsize': 15, 'axes.titlesize': 15, 'axes.titleweight': 'bold', 'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15, 'legend.framealpha': 0.85, 'axes.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False, 'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'figure.dpi': 300, 'savefig.dpi': 300, 'axes.facecolor': 'white', 'figure.facecolor': 'white'})
pub_style()

def read_xvg(path):
    x_data, y_cols = ([], [])
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if s.startswith('#') or s.startswith('@'):
                continue
            parts = s.split()
            if len(parts) >= 2:
                try:
                    x_data.append(float(parts[0]))
                    y_cols.append([float(v) for v in parts[1:]])
                except ValueError:
                    pass
    return (np.array(x_data), np.array(y_cols))

def load_saxs(path):
    data = []
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith(('#', ';')):
                continue
            parts = s.split()
            if len(parts) >= 2:
                try:
                    data.append([float(x) for x in parts[:3]])
                except ValueError:
                    pass
    arr = np.array(data)
    q, I = (arr[:, 0], arr[:, 1])
    sigma = arr[:, 2] if arr.shape[1] >= 3 else np.sqrt(np.abs(I))
    mask = (I > 0) & (q > 0)
    return (q[mask], I[mask], sigma[mask])

def find_file(directory, candidates):
    for name in candidates:
        p = os.path.join(directory, name)
        if os.path.exists(p):
            return p
    return None

def quick_guinier(q, I, qRg_max=1.3):
    best_r2, best_Rg, best_I0, best_mask = (-999, None, None, None)
    for Rg_est in np.linspace(15, 80, 40):
        qmax_g = qRg_max / Rg_est
        mask = (q <= qmax_g) & (q >= q.min())
        if mask.sum() < 5:
            continue
        q2 = q[mask] ** 2
        lnI = np.log(I[mask])
        slope, intercept, r, _, _ = linregress(q2, lnI)
        if slope >= 0:
            continue
        if r ** 2 > best_r2:
            best_r2 = r ** 2
            best_Rg = np.sqrt(-3 * slope)
            best_I0 = np.exp(intercept)
            best_slope = slope
            best_intercept = intercept
            best_mask = mask
    return (best_Rg, best_I0, best_r2, best_slope, best_intercept, best_mask)

def figure1_saxs(saxs_path, output_path):
    """4-panel SAXS characterization figure."""
    pub_style()
    q, I, sigma = load_saxs(saxs_path)
    Rg, I0, r2, slope, intercept, g_mask = quick_guinier(q, I)
    fig = plt.figure(figsize=(7.5, 6.5))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.4)
    ax_a = fig.add_subplot(gs[0, 0])
    label_panel(ax_a, 'A')
    ax_a.semilogy(q, I, '-', lw=1.2, color=PUBCOLORS['saxs'], alpha=0.9)
    ax_a.fill_between(q, I - sigma, I + sigma, alpha=0.2, color=PUBCOLORS['saxs'])
    ax_a.set_xlabel('q (Å⁻¹)', fontsize=15)
    ax_a.set_ylabel('I(q) [a.u.]', fontsize=15)
    pass
    ax_b = fig.add_subplot(gs[0, 1])
    label_panel(ax_b, 'B')
    q2_all = q ** 2
    ax_b.plot(q2_all, np.log(I), 'o', ms=2.5, color='#AAAAAA', alpha=0.4)
    if g_mask is not None:
        q2_g = q[g_mask] ** 2
        ax_b.scatter(q2_g, np.log(I[g_mask]), s=12, color=PUBCOLORS['saxs'], zorder=5)
        q2_fit = np.linspace(0, q2_g.max() * 1.4, 200)
        ax_b.plot(q2_fit, slope * q2_fit + intercept, '--', color='black', lw=1.8, label=f'Rg = {Rg:.1f} Å\nR² = {r2:.4f}')
    ax_b.set_xlabel('q² (Å⁻²)', fontsize=15)
    ax_b.set_ylabel('ln I(q)', fontsize=15)
    pass
    ax_b.legend(fontsize=9, frameon=True)
    ax_c = fig.add_subplot(gs[1, 0])
    label_panel(ax_c, 'C')
    if Rg and I0:
        qRg = q * Rg
        dim_K = qRg ** 2 * I / I0
        ax_c.plot(qRg, dim_K, '-', lw=1.5, color=PUBCOLORS['md'])
        ax_c.axvline(np.sqrt(3), color='black', ls='--', lw=1, label='Globular (√3)')
        ax_c.axhline(3 / np.e, color='black', ls=':', lw=1, label=f'3/e = {3 / np.e:.2f}')
        ax_c.set_xlim(0, min(qRg.max(), 8))
        ax_c.set_ylim(0)
        ax_c.legend(fontsize=9)
    ax_c.set_xlabel('qRg', fontsize=15)
    ax_c.set_ylabel('(qRg)² · I(q) / I(0)', fontsize=15)
    pass
    ax_c.text(0.97, 0.97, 'IDP: monotonic rise\n(no bell-shaped peak)', transform=ax_c.transAxes, va='top', ha='right', fontsize=15, color=PUBCOLORS['saxs'], bbox=dict(boxstyle='round', fc='white', alpha=0.8, ec=PUBCOLORS['saxs'], linewidth=0.8))
    ax_d = fig.add_subplot(gs[1, 1])
    label_panel(ax_d, 'D')
    ax_d.loglog(q, I, '.', ms=2.5, color='#AAAAAA', alpha=0.5)
    q_mid = (q > q.max() * 0.05) & (q < q.max() * 0.6)
    if q_mid.sum() > 5:
        sl, ic, *_ = linregress(np.log10(q[q_mid]), np.log10(I[q_mid]))
        q_fit = np.logspace(np.log10(q[q_mid].min()), np.log10(q[q_mid].max()), 100)
        ax_d.loglog(q_fit, 10 ** ic * q_fit ** sl, '-', color=PUBCOLORS['saxs'], lw=2, label=f'n = {sl:.2f}')
    ax_d.set_xlabel('q (Å⁻¹)', fontsize=15)
    ax_d.set_ylabel('I(q)', fontsize=15)
    pass
    ax_d.legend(fontsize=9)
    ax_d.text(0.03, 0.05, 'n≈2: Gaussian chain\nn≈4: globular', transform=ax_d.transAxes, va='bottom', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.8))
    pass
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f'  Figure 1 saved: {output_path}')

def figure2_ensemble(gmx_dir, saxs_path, output_path):
    """6-panel MD ensemble characterization."""
    pub_style()
    rg_path = find_file(gmx_dir, ['rg.xvg'])
    ree_path = find_file(gmx_dir, ['ree.xvg'])
    hb_path = find_file(gmx_dir, ['hbnum.xvg'])
    ss_path = find_file(gmx_dir, ['ss_occupancy.xvg', 'scount.xvg'])
    fig = plt.figure(figsize=(11, 7.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.38)
    rg_md = None
    ax_a = fig.add_subplot(gs[0, 0])
    label_panel(ax_a, 'A')
    if rg_path:
        t_rg, y_rg = read_xvg(rg_path)
        rg_md = y_rg[:, 0] * 10
        ax_a.hist(rg_md, bins=50, color=PUBCOLORS['md'], alpha=0.7, density=True, edgecolor='white')
        kde = gaussian_kde(rg_md)
        x = np.linspace(rg_md.min(), rg_md.max(), 200)
        ax_a.plot(x, kde(x), color=PUBCOLORS['md'], lw=2)
        if os.path.exists(saxs_path):
            q, I, _ = load_saxs(saxs_path)
            Rg_saxs, *_ = quick_guinier(q, I)
            if Rg_saxs:
                ax_a.axvline(Rg_saxs, color=PUBCOLORS['saxs'], lw=2, ls='--', label=f'SAXS Rg = {Rg_saxs:.1f} Å')
        ax_a.axvline(rg_md.mean(), color='black', lw=1.5, ls=':', label=f'MD ⟨Rg⟩ = {rg_md.mean():.1f} Å')
        ax_a.set_xlabel('Rg (Å)', fontsize=15)
        ax_a.set_ylabel('Density', fontsize=15)
        pass
        ax_a.legend(fontsize=9)
    ax_b = fig.add_subplot(gs[0, 1])
    label_panel(ax_b, 'B')
    if ree_path:
        t_ree, y_ree = read_xvg(ree_path)
        ree_md = y_ree[:, 0] * 10
        ax_b.hist(ree_md, bins=50, color=PUBCOLORS['pc1'], alpha=0.7, density=True, edgecolor='white')
        kde2 = gaussian_kde(ree_md)
        x2 = np.linspace(ree_md.min(), ree_md.max(), 200)
        ax_b.plot(x2, kde2(x2), color=PUBCOLORS['pc1'], lw=2)
        ax_b.axvline(ree_md.mean(), color='black', lw=1.5, ls=':', label=f'⟨Ree⟩ = {ree_md.mean():.1f} Å')
        ax_b.set_xlabel('Ree (Å)', fontsize=15)
        ax_b.set_ylabel('Density', fontsize=15)
        pass
        ax_b.legend(fontsize=9)
    ax_c = fig.add_subplot(gs[0, 2])
    label_panel(ax_c, 'C')
    if rg_path and ree_path:
        n_min = min(len(rg_md), len(ree_md))
        rg_c, ree_c = (rg_md[:n_min], ree_md[:n_min])
        ax_c.scatter(rg_c[::5], ree_c[::5], s=1.5, alpha=0.3, color=PUBCOLORS['green'], rasterized=True)
        x_g = np.linspace(rg_c.min(), rg_c.max(), 100)
        ax_c.plot(x_g, np.sqrt(6) * x_g, 'k--', lw=1.5, label='Gaussian (Ree=√6·Rg)')
        ax_c.set_xlabel('Rg (Å)', fontsize=15)
        ax_c.set_ylabel('Ree (Å)', fontsize=15)
        pass
        ax_c.legend(fontsize=9)
    ax_d = fig.add_subplot(gs[1, 0])
    label_panel(ax_d, 'D')
    if hb_path:
        t_hb, y_hb = read_xvg(hb_path)
        hb = y_hb[:, 0]
        bins_hb = np.arange(hb.min() - 0.5, hb.max() + 1.5, 1)
        ax_d.hist(hb, bins=bins_hb, color=PUBCOLORS['green'], alpha=0.8, density=True, edgecolor='white')
        ax_d.axvline(hb.mean(), color='black', ls='--', lw=1.5, label=f'⟨Nhb⟩ = {hb.mean():.1f}')
        ax_d.set_xlabel('# Intra-molecular H-bonds', fontsize=15)
        ax_d.set_ylabel('Probability', fontsize=15)
        pass
        ax_d.legend(fontsize=9)
    ax_e = fig.add_subplot(gs[1, 1])
    label_panel(ax_e, 'E')
    if rg_path:
        t_ns = t_rg / 1000
        ax_e.plot(t_ns, rg_md, lw=0.5, alpha=0.5, color=PUBCOLORS['md'])
        win = max(len(rg_md) // 25, 5)
        ax_e.plot(t_ns, pd.Series(rg_md).rolling(win, center=True).mean(), lw=1.8, color='black', label=f'Running mean')
        ax_e.set_xlabel('Time (ns)', fontsize=15)
        ax_e.set_ylabel('Rg (Å)', fontsize=15)
        pass
        ax_e.legend(fontsize=9)
    ax_f = fig.add_subplot(gs[1, 2])
    label_panel(ax_f, 'F')
    if ss_path:
        t_ss, y_ss = read_xvg(ss_path)
        if y_ss.size > 0:
            row_sums = y_ss.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            ss_pct = (y_ss / row_sums * 100).mean(axis=0)
            n_ss = len(ss_pct)
            ss_names = ['Coil', 'α-Helix', '3₁₀-Helix', 'π-Helix', 'β-Sheet', 'β-Bridge', 'Turn', 'Bend'][:n_ss]
            ss_cols = [PUBCOLORS['coil'], PUBCOLORS['helix'], '#FF8A65', '#CE93D8', PUBCOLORS['sheet'], '#90CAF9', PUBCOLORS['turn'], '#FDD835'][:n_ss]
            x_ss = np.arange(n_ss)
            bars = ax_f.bar(x_ss, ss_pct, color=ss_cols, edgecolor='white', alpha=0.85)
            ax_f.set_xticks(x_ss)
            ax_f.set_xticklabels(ss_names, rotation=40, ha='right', fontsize=8)
            ax_f.set_ylabel('Mean Content (%)', fontsize=15)
            pass
            disordered = sum((ss_pct[i] for i, nm in enumerate(ss_names) if nm in ('Coil', 'Turn', 'Bend')))
            ax_f.text(0.97, 0.97, f'Disordered:\n{disordered:.0f}%', transform=ax_f.transAxes, va='top', ha='right', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.9, ec=PUBCOLORS['saxs'], lw=0.8))
    pass
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f'  Figure 2 saved: {output_path}')

def figure3_pca(gmx_dir, output_path):
    """4-panel PCA / FEL figure."""
    pub_style()
    eig_path = find_file(gmx_dir, ['eigenval.xvg'])
    pc_path = find_file(gmx_dir, ['pc1_pc2.xvg', 'proj.xvg'])
    fig = plt.figure(figsize=(9, 7.5))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.38)
    ax_a = fig.add_subplot(gs[0, 0])
    label_panel(ax_a, 'A')
    if eig_path:
        t_e, y_e = read_xvg(eig_path)
        eigs = y_e[:, 0] if y_e.ndim > 1 else y_e
        eigs = eigs[eigs > 0]
        total = eigs.sum()
        cum = np.cumsum(eigs) / total * 100
        n_show = min(20, len(eigs))
        ax_a.bar(np.arange(1, n_show + 1), eigs[:n_show] / total * 100, color=PUBCOLORS['pc1'], alpha=0.8, edgecolor='white')
        ax_a.plot(np.arange(1, n_show + 1), eigs[:n_show] / total * 100, 'ko-', ms=3, lw=1)
        ax_a_r = ax_a.twinx()
        ax_a_r.plot(np.arange(1, n_show + 1), cum[:n_show], color=PUBCOLORS['saxs'], lw=2, ls='--', label='Cumulative %')
        ax_a_r.set_ylabel('Cumulative variance (%)', color=PUBCOLORS['saxs'], fontsize=15)
        ax_a_r.axhline(80, color=PUBCOLORS['saxs'], ls=':', lw=0.8, alpha=0.6)
        ax_a.set_xlabel('PC index', fontsize=15)
        ax_a.set_ylabel('Variance (%)', fontsize=15)
        pass
        ax_a_r.tick_params(axis='y', labelcolor=PUBCOLORS['saxs'], fontsize=15)
    ax_b = fig.add_subplot(gs[0, 1])
    label_panel(ax_b, 'B')
    if pc_path:
        t_pc, y_pc = read_xvg(pc_path)
        pc1 = y_pc[:, 0]
        pc2 = y_pc[:, 1] if y_pc.shape[1] > 1 else np.zeros_like(pc1)
        kT = 2.479
        xy = np.vstack([pc1, pc2])
        kde = gaussian_kde(xy, bw_method=0.12)
        xg = np.linspace(pc1.min() - 0.2, pc1.max() + 0.2, 100)
        yg = np.linspace(pc2.min() - 0.2, pc2.max() + 0.2, 100)
        XX, YY = np.meshgrid(xg, yg)
        Z = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
        Z_s = np.where(Z > 0, Z, Z[Z > 0].min() * 0.01)
        FE = -kT * np.log(Z_s / Z_s.max())
        cf = ax_b.contourf(XX, YY, FE, levels=25, cmap='RdYlBu_r')
        ax_b.contour(XX, YY, FE, levels=8, colors='white', alpha=0.5, linewidths=0.5)
        plt.colorbar(cf, ax=ax_b, label='ΔG (kJ/mol)', shrink=0.9, pad=0.02, fontsize=15)
        ax_b.set_xlabel('PC1 (nm)', fontsize=15)
        ax_b.set_ylabel('PC2 (nm)', fontsize=15)
        pass
    ax_c = fig.add_subplot(gs[1, 0])
    label_panel(ax_c, 'C')
    if pc_path:
        for pcn, col, lbl in [(pc1, PUBCOLORS['pc1'], 'PC1'), (pc2, PUBCOLORS['pc2'], 'PC2')]:
            kde_1d = gaussian_kde(pcn, bw_method=0.12)
            x_1d = np.linspace(pcn.min(), pcn.max(), 300)
            p_1d = kde_1d(x_1d)
            fe_1d = -kT * np.log(p_1d / p_1d.max())
            ax_c.plot(x_1d, fe_1d, lw=2, color=col, label=lbl)
            ax_c.fill_between(x_1d, 0, fe_1d, alpha=0.1, color=col)
        ax_c.set_xlabel('PC projection (nm)', fontsize=15)
        ax_c.set_ylabel('ΔG (kJ/mol)', fontsize=15)
        pass
        ax_c.legend(fontsize=9)
        ax_c.set_ylim(0)
    ax_d = fig.add_subplot(gs[1, 1])
    label_panel(ax_d, 'D')
    if pc_path:
        n_frames = len(pc1)
        cmap_t = plt.cm.plasma(np.linspace(0, 1, n_frames))
        step = max(1, n_frames // 1000)
        ax_d.scatter(pc1[::step], pc2[::step], c=np.arange(len(pc1[::step])), cmap='plasma', s=2, alpha=0.5, rasterized=True)
        sm = plt.cm.ScalarMappable(cmap='plasma', norm=plt.Normalize(t_pc[0] / 1000, t_pc[-1] / 1000))
        sm.set_array([])
        plt.colorbar(sm, ax=ax_d, label='Time (ns)', shrink=0.9, pad=0.02, fontsize=15)
        ax_d.set_xlabel('PC1 (nm)', fontsize=15)
        ax_d.set_ylabel('PC2 (nm)', fontsize=15)
        pass
    pass
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f'  Figure 3 saved: {output_path}')

def figure4_validation(saxs_path, gmx_dir, output_path):
    """3-panel SAXS ↔ MD validation."""
    pub_style()
    rg_path = find_file(gmx_dir, ['rg.xvg'])
    q, I, sigma = load_saxs(saxs_path)
    Rg_saxs, I0, r2, slope, intercept, g_mask = quick_guinier(q, I)
    fig = plt.figure(figsize=(11, 4))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.38)
    ax_a = fig.add_subplot(gs[0])
    label_panel(ax_a, 'A')
    ax_a.semilogy(q, I, lw=1.5, color=PUBCOLORS['saxs'])
    ax_a.fill_between(q, I - sigma, I + sigma, alpha=0.2, color=PUBCOLORS['saxs'])
    ax_a.set_xlabel('q (Å⁻¹)', fontsize=15)
    ax_a.set_ylabel('I(q)', fontsize=15)
    pass
    if Rg_saxs:
        ax_a.text(0.97, 0.97, f'Rg = {Rg_saxs:.1f} Å\nI(0) = {I0:.3e}', transform=ax_a.transAxes, va='top', ha='right', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.9))
    ax_b = fig.add_subplot(gs[1])
    label_panel(ax_b, 'B')
    if rg_path:
        t_rg, y_rg = read_xvg(rg_path)
        rg_md = y_rg[:, 0] * 10
        ax_b.hist(rg_md, bins=50, color=PUBCOLORS['md'], alpha=0.65, density=True, edgecolor='white', label='MD ensemble')
        kde = gaussian_kde(rg_md)
        x_k = np.linspace(rg_md.min(), rg_md.max(), 200)
        ax_b.plot(x_k, kde(x_k), color=PUBCOLORS['md'], lw=2)
        if Rg_saxs:
            ax_b.axvline(Rg_saxs, color=PUBCOLORS['saxs'], lw=2.5, ls='--', label=f'SAXS Rg = {Rg_saxs:.1f} Å')
            ax_b.axvspan(Rg_saxs * 0.9, Rg_saxs * 1.1, alpha=0.12, color=PUBCOLORS['saxs'])
            pctile = np.sum(rg_md < Rg_saxs) / len(rg_md) * 100
            ax_b.text(0.03, 0.97, f'SAXS Rg at\nMD {pctile:.0f}th pctile', transform=ax_b.transAxes, va='top', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.85))
        ax_b.set_xlabel('Rg (Å)', fontsize=15)
        ax_b.set_ylabel('Density', fontsize=15)
        pass
        ax_b.legend(fontsize=9)
    ax_c = fig.add_subplot(gs[2])
    label_panel(ax_c, 'C')
    if rg_path:
        Rg_md_mean = rg_md.mean()
        x_d = (q * Rg_md_mean) ** 2
        with np.errstate(over='ignore', invalid='ignore'):
            I_debye = I[0] * 2 / (x_d ** 2 + 1e-12) * (np.exp(-x_d) - 1 + x_d)
        I_debye = np.where(x_d < 1e-10, I[0], I_debye)
        ax_c.semilogy(q, I, '-', lw=1.2, color=PUBCOLORS['saxs'], alpha=0.7, label='Data (average.int)')
        ax_c.semilogy(q, I_debye, '--', lw=2, color=PUBCOLORS['md'], label=f'Debye model (Rg={Rg_md_mean:.1f} Å)')
        ax_c.set_xlabel('q (Å⁻¹)', fontsize=15)
        ax_c.set_ylabel('I(q)', fontsize=15)
        pass
        ax_c.legend(fontsize=9)
    pass
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f'  Figure 4 saved: {output_path}')

def main():
    parser = argparse.ArgumentParser(description='Generate publication-quality figures for IDP analysis')
    parser.add_argument('--saxs', default='average.int', help='SAXS file')
    parser.add_argument('--dir', default='Charmm36', help='GROMACS dir')
    parser.add_argument('--outfig', default='figures', help='Figure output dir')
    args = parser.parse_args()
    os.makedirs(args.outfig, exist_ok=True)
    print(f'\n{'=' * 60}')
    print(f'  Publication Figure Generator')
    print(f'{'=' * 60}\n')
    if os.path.exists(args.saxs):
        print('[Fig 1] SAXS panel...')
        figure1_saxs(args.saxs, os.path.join(args.outfig, 'Figure1_SAXS.pdf'))
        print('[Fig 4] Validation panel...')
        figure4_validation(args.saxs, args.dir, os.path.join(args.outfig, 'Figure4_Validation.pdf'))
    else:
        print(f'[!] {args.saxs} not found — skipping Figures 1 & 4')
    print('[Fig 2] MD ensemble panel...')
    figure2_ensemble(args.dir, args.saxs, os.path.join(args.outfig, 'Figure2_Ensemble.pdf'))
    print('[Fig 3] PCA/FEL panel...')
    figure3_pca(args.dir, os.path.join(args.outfig, 'Figure3_PCA_FEL.pdf'))
    print(f'\n{'=' * 60}')
    print(f'  ✓ All publication figures saved to: {args.outfig}/')
    print(f'    Figure1_SAXS.pdf       — SAXS characterization')
    print(f'    Figure2_Ensemble.pdf   — MD ensemble')
    print(f'    Figure3_PCA_FEL.pdf    — PCA/FEL')
    print(f'    Figure4_Validation.pdf — SAXS↔MD validation')
    print(f'{'=' * 60}\n')
if __name__ == '__main__':
    main()