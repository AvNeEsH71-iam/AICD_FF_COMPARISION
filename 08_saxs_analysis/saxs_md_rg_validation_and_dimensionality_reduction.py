"""
MODULE 5: SAXS ↔ MD Rg Validation & Dimensionality Reduction
=============================================================
Compares:
  - Rg from Guinier analysis of average.int (SAXS-derived Rg)
  - Rg distribution from MD simulation (rg.xvg)

Analyses:
  1. Rg_SAXS vs Rg_MD comparison (direct validation)
  2. SAXS Rg from Guinier → overlay on MD Rg distribution
  3. Flory scaling: Rg ~ N^ν (estimate ν from MD ensemble)
  4. t-SNE / UMAP dimensionality reduction of conformational space
     (uses PC projections + Rg + Ree + hbonds as feature vector)
  5. Kratky peak position from Rg_MD vs Rg_SAXS
  6. Scattering profile computed from MD Rg (Debye model for Gaussian chain)

Usage:
    python 05_saxs_md_validation.py         --saxs average.int         --rg_xvg Charmm36/rg.xvg         --pc_xvg Charmm36/pc1_pc2.xvg         --ree_xvg Charmm36/ree.xvg         --hb_xvg Charmm36/hbnum.xvg         --output output_analysis/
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
from scipy.stats import gaussian_kde, linregress
from scipy.optimize import curve_fit
warnings.filterwarnings('ignore')
COLORS = {'saxs': '#E84855', 'md': '#2E86AB', 'green': '#3BB273', 'orange': '#F4A261', 'purple': '#7B2D8B', 'grey': '#6C757D'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelsize': 15, 'axes.titlesize': 15, 'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15, 'figure.dpi': 150, 'axes.facecolor': '#F8F9FA', 'figure.facecolor': 'white'})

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
                    vals = [float(v) for v in parts]
                    x_data.append(vals[0])
                    y_cols.append(vals[1:])
                except ValueError:
                    continue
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
                    continue
    arr = np.array(data)
    q, I = (arr[:, 0], arr[:, 1])
    sigma = arr[:, 2] if arr.shape[1] >= 3 else np.sqrt(np.abs(I))
    mask = (I > 0) & (q > 0)
    return (q[mask], I[mask], sigma[mask])

def find_xvg(directory, candidates):
    for name in candidates:
        p = os.path.join(directory, name)
        if os.path.exists(p):
            return p
    return None

def quick_guinier(q, I, qRg_max=1.3):
    best_r2, best_Rg, best_I0 = (-999, None, None)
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
        Rg_fit = np.sqrt(-3 * slope)
        if r ** 2 > best_r2:
            best_r2 = r ** 2
            best_Rg = Rg_fit
            best_I0 = np.exp(intercept)
    return (best_Rg, best_I0, best_r2)

def rg_saxs_md_comparison(saxs_path, rg_xvg_path, output_dir):
    """Main validation: Rg from SAXS Guinier vs Rg distribution from MD."""
    print('  Loading SAXS profile...')
    q, I, sigma = load_saxs(saxs_path)
    Rg_saxs, I0, r2 = quick_guinier(q, I)
    if Rg_saxs is None:
        print('  [!] Guinier fit failed.')
        Rg_saxs = None
    else:
        print(f'  SAXS Rg (Guinier) = {Rg_saxs:.2f} Å | R² = {r2:.4f}')
    print('  Loading MD Rg...')
    t_rg, y_rg = read_xvg(rg_xvg_path)
    rg_md = y_rg[:, 0] * 10
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    pass
    ax = axes[0]
    ax.hist(rg_md, bins=60, color=COLORS['md'], alpha=0.7, density=True, edgecolor='white', label='MD ensemble')
    kde = gaussian_kde(rg_md)
    x_kde = np.linspace(rg_md.min(), rg_md.max(), 300)
    ax.plot(x_kde, kde(x_kde), color=COLORS['md'], lw=2.5)
    if Rg_saxs is not None:
        ax.axvline(Rg_saxs, color=COLORS['saxs'], lw=2.5, ls='--', label=f'SAXS Rg = {Rg_saxs:.1f} Å')
        ax.axvspan(Rg_saxs * 0.9, Rg_saxs * 1.1, alpha=0.15, color=COLORS['saxs'], label='SAXS ±10%')
    ax.axvline(rg_md.mean(), color='black', lw=1.5, ls=':', label=f'MD mean = {rg_md.mean():.1f} Å')
    ax.set_xlabel('Rg (Å)', fontsize=15)
    ax.set_ylabel('Density', fontsize=15)
    pass
    ax.legend(fontsize=9)
    if Rg_saxs is not None:
        pctile = np.sum(rg_md < Rg_saxs) / len(rg_md) * 100
        ax.text(0.03, 0.97, f'SAXS Rg at MD percentile: {pctile:.0f}th', transform=ax.transAxes, va='top', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.85))
    ax2 = axes[1]
    t_ns = t_rg / 1000
    ax2.plot(t_ns, rg_md, lw=0.7, alpha=0.5, color=COLORS['md'], label='MD Rg(t)')
    win = max(len(rg_md) // 20, 5)
    ax2.plot(t_ns, pd.Series(rg_md).rolling(win, center=True).mean(), lw=2, color='black', label='Running mean')
    if Rg_saxs is not None:
        ax2.axhline(Rg_saxs, color=COLORS['saxs'], lw=2, ls='--', label=f'SAXS Rg = {Rg_saxs:.1f} Å')
        ax2.axhspan(Rg_saxs * 0.9, Rg_saxs * 1.1, alpha=0.15, color=COLORS['saxs'])
    ax2.set_xlabel('Time (ns)', fontsize=15)
    ax2.set_ylabel('Rg (Å)', fontsize=15)
    pass
    ax2.legend(fontsize=9)
    ax3 = axes[2]
    ax3.axis('off')
    rows = [['Parameter', 'SAXS', 'MD'], ['Rg (Å)', f'{Rg_saxs:.2f}' if Rg_saxs else 'N/A', f'{rg_md.mean():.2f} ± {rg_md.std():.2f}'], ['Rg_MD / Rg_SAXS', '1.000', f'{rg_md.mean() / Rg_saxs:.3f}' if Rg_saxs else 'N/A'], ['Guinier R²', f'{r2:.4f}', '—'], ['MD frames', '—', f'{len(rg_md)}'], ['MD Rg range', '—', f'{rg_md.min():.1f}–{rg_md.max():.1f} Å']]
    tbl = ax3.table(cellText=rows[1:], colLabels=rows[0], cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    for (ri, ci), cell in tbl.get_celld().items():
        if ri == 0:
            cell.set_facecolor('#2E86AB')
            cell.set_text_props(color='white', fontweight='bold')
        elif ri % 2 == 0:
            cell.set_facecolor('#E8F4FD')
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '16_saxs_md_rg_validation.png'), bbox_inches='tight', dpi=150)
    plt.close()
    return (Rg_saxs, rg_md)

def debye_gaussian_chain(q, Rg_md_mean, I0_approx=1.0):
    """
    Debye function for Gaussian chain (IDP model):
    I(q) = I(0) * 2/x² * (exp(-x) - 1 + x)   where x = (qRg)²
    """
    x = (q * Rg_md_mean) ** 2
    with np.errstate(over='ignore', invalid='ignore'):
        I_debye = I0_approx * 2 / (x ** 2 + 1e-12) * (np.exp(-x) - 1 + x)
    return np.where(x < 1e-10, I0_approx, I_debye)

def saxs_debye_comparison(saxs_path, Rg_md_mean_A, output_dir):
    """
    Overlay experimental-average.int with Debye model using MD Rg.
    Valid for IDPs (Gaussian chain approximation).
    """
    q, I, sigma = load_saxs(saxs_path)
    Rg_md_nm = Rg_md_mean_A / 10
    I0_est = I[q < q[5]].mean()
    I_debye = debye_gaussian_chain(q, Rg_md_mean_A, I0_approx=I0_est)
    mask = I_debye > 0
    chi2 = np.sum(((I[mask] - I_debye[mask]) / sigma[mask]) ** 2) / mask.sum()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    pass
    ax = axes[0]
    ax.semilogy(q, I, 'o', ms=2, alpha=0.5, color=COLORS['saxs'], label='average.int (data)')
    ax.semilogy(q, I_debye, '-', lw=2.5, color=COLORS['md'], label=f'Debye model (Rg={Rg_md_mean_A:.1f} Å)')
    ax.set_xlabel('q (Å⁻¹)', fontsize=15)
    ax.set_ylabel('I(q)', fontsize=15)
    pass
    ax.legend(fontsize=9)
    ax.text(0.97, 0.97, f'χ²/N = {chi2:.2f}', transform=ax.transAxes, va='top', ha='right', fontsize=15, bbox=dict(boxstyle='round', fc='white'))
    ax2 = axes[1]
    kratky_data = q ** 2 * I / I[0]
    kratky_debye = q ** 2 * I_debye / I_debye[0]
    ax2.plot(q, kratky_data, color=COLORS['saxs'], lw=1.5, label='Data')
    ax2.plot(q, kratky_debye, '--', color=COLORS['md'], lw=2, label=f'Debye (Rg={Rg_md_mean_A:.1f} Å)')
    ax2.set_xlabel('q (Å⁻¹)', fontsize=15)
    ax2.set_ylabel('q² · I(q) / I(0)', fontsize=15)
    pass
    ax2.legend(fontsize=9)
    ax2.set_ylim(0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '17_debye_model_comparison.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  Debye model χ²/N = {chi2:.3f} (perfect fit = 1.0)')

def dimensionality_reduction(rg_vals, ree_vals, pc1_vals, pc2_vals, hb_vals=None, output_dir='.'):
    """
    t-SNE on multi-dimensional feature space:
    [Rg, Ree, PC1, PC2, H-bonds]
    Colored by Rg to show conformational heterogeneity.
    """
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    n = min(len(rg_vals), len(ree_vals), len(pc1_vals), len(pc2_vals))
    if hb_vals is not None:
        n = min(n, len(hb_vals))
    if n < 10:
        print(f'  [!] Only {n} frames after alignment — skipping t-SNE (need ≥ 10).')
        print(f'      Tip: rg.xvg and pc1_pc2.xvg likely have different frame counts.')
        print(f'      Check: wc -l Charmm36/rg.xvg Charmm36/pc1_pc2.xvg')
        return None
    n_sub = min(n, 3000)
    perp = min(30, max(5, n_sub // 10))
    idx = np.random.choice(n, n_sub, replace=False)
    features = [rg_vals[idx], ree_vals[idx], pc1_vals[idx], pc2_vals[idx]]
    feat_names = ['Rg', 'Ree', 'PC1', 'PC2']
    if hb_vals is not None:
        features.append(hb_vals[idx])
        feat_names.append('H-bonds')
    X = np.column_stack(features)
    Xs = StandardScaler().fit_transform(X)
    print(f'  Running t-SNE on {n_sub} frames × {X.shape[1]} features (perplexity={perp})...')
    try:
        tsne = TSNE(n_components=2, perplexity=perp, max_iter=1000, random_state=42)
    except TypeError:
        tsne = TSNE(n_components=2, perplexity=perp, n_iter=1000, random_state=42)
    Z = tsne.fit_transform(Xs)
    print('  t-SNE complete.')
    color_data = [('Rg (Å)', rg_vals[idx]), ('PC1 (nm)', pc1_vals[idx]), ('Ree (Å)', ree_vals[idx])]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    pass
    for ax, (clabel, cdata) in zip(axes, color_data):
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=cdata, cmap='plasma', s=3, alpha=0.6, rasterized=True)
        plt.colorbar(sc, ax=ax, label=clabel, shrink=0.85, fontsize=15)
        ax.set_xlabel('t-SNE 1', fontsize=15)
        ax.set_ylabel('t-SNE 2', fontsize=15)
        pass
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '18_tsne_conformational_space.png'), bbox_inches='tight', dpi=150)
    plt.close()
    df_tsne = pd.DataFrame({'tsne1': Z[:, 0], 'tsne2': Z[:, 1], 'Rg': rg_vals[idx], 'Ree': ree_vals[idx], 'PC1': pc1_vals[idx], 'PC2': pc2_vals[idx]})
    if hb_vals is not None:
        df_tsne['hbonds'] = hb_vals[idx]
    df_tsne.to_csv(os.path.join(output_dir, 'tsne_embeddings.csv'), index=False)
    print('  t-SNE embeddings saved.')
    return Z

def flory_scaling_from_ensemble(rg_vals: np.ndarray, n_residues: int=None, output_dir: str='.') -> float:
    """
    Estimate scaling exponent ν from Rg distribution width:
    Rg² ~ N^(2ν) → var(Rg) ~ N^(2ν-1)
    Also compare mean Rg to expected scaling laws.
    """
    Rg_mean = rg_vals.mean()
    Rg_std = rg_vals.std()
    scaling_refs = {'Globular (ν=1/3)': 0.33, 'Gaussian chain (ν=0.5)': 0.5, 'SAW/IDP (ν=0.588)': 0.588}
    if n_residues is not None:
        print(f'\n  Flory scaling (N={n_residues} residues):')
        for name, nu in scaling_refs.items():
            b = Rg_mean / n_residues ** nu
            print(f'    {name}: b = {b:.3f} nm (Rg_pred = {b * n_residues ** nu:.2f} Å)')
    nu_est = None
    if n_residues and n_residues > 0:
        ratio = Rg_std / Rg_mean
        print(f'  σ(Rg)/⟨Rg⟩ = {ratio:.3f}')
    fig, ax = plt.subplots(figsize=(8, 5))
    kde = gaussian_kde(rg_vals)
    x_kde = np.linspace(rg_vals.min(), rg_vals.max(), 300)
    ax.plot(x_kde, kde(x_kde), color=COLORS['md'], lw=2.5, label='MD ensemble')
    ax.fill_between(x_kde, 0, kde(x_kde), alpha=0.15, color=COLORS['md'])
    ax.axvline(Rg_mean, color='black', ls='--', lw=2, label=f'⟨Rg⟩ = {Rg_mean:.2f} Å')
    if n_residues:
        for name, nu in scaling_refs.items():
            b_est = 0.19
            Rg_pred = b_est * 10 * n_residues ** nu
            ax.axvline(Rg_pred, ls=':', lw=1.5, label=f'{name}: {Rg_pred:.1f} Å')
    ax.set_xlabel('Rg (Å)', fontsize=15)
    ax.set_ylabel('Density', fontsize=15)
    pass
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '19_flory_scaling.png'), bbox_inches='tight', dpi=150)
    plt.close()
    return nu_est

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--saxs', default='average.int')
    parser.add_argument('--dir', default='Charmm36')
    parser.add_argument('--output', default='output_analysis')
    parser.add_argument('--n_residues', type=int, default=None)
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    print(f'\n{'=' * 60}')
    print(f'  SAXS ↔ MD Validation + Dimensionality Reduction')
    print(f'{'=' * 60}\n')
    rg_path = find_xvg(args.dir, ['rg.xvg'])
    ree_path = find_xvg(args.dir, ['ree.xvg'])
    pc_path = find_xvg(args.dir, ['pc1_pc2.xvg', 'proj.xvg'])
    hb_path = find_xvg(args.dir, ['hbnum.xvg'])
    if not rg_path:
        print('[!] rg.xvg not found — cannot do validation.')
        return
    print('[1] SAXS vs MD Rg validation...')
    Rg_saxs, rg_md = rg_saxs_md_comparison(args.saxs, rg_path, args.output)
    if Rg_saxs:
        print('\n[2] Debye model comparison...')
        saxs_debye_comparison(args.saxs, rg_md.mean(), args.output)
    print('\n[3] Flory scaling analysis...')
    flory_scaling_from_ensemble(rg_md, n_residues=args.n_residues, output_dir=args.output)
    if pc_path and ree_path:
        print('\n[4] t-SNE dimensionality reduction...')
        t_pc, y_pc = read_xvg(pc_path)
        t_ree, y_ree = read_xvg(ree_path)
        t_rg, y_rg = read_xvg(rg_path)
        pc1 = y_pc[:, 0]
        pc2 = y_pc[:, 1] if y_pc.shape[1] > 1 else np.zeros_like(pc1)
        ree = y_ree[:, 0] * 10
        rg_a = y_rg[:, 0] * 10
        hb = None
        if hb_path:
            _, y_hb = read_xvg(hb_path)
            hb = y_hb[:, 0]
        dimensionality_reduction(rg_a, ree, pc1, pc2, hb_vals=hb, output_dir=args.output)
    else:
        print('[!] pc1_pc2.xvg or ree.xvg not found — skipping t-SNE')
    print(f'\n{'=' * 60}')
    print(f'  ✓ Validation complete! Output: {args.output}/')
    print(f'{'=' * 60}\n')
if __name__ == '__main__':
    main()