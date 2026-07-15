"""
MODULE 3: PCA + Free Energy Landscape for IDP
==============================================
Reads GROMACS PCA output from Charmm36/:
  - eigenval.xvg     → eigenvalues
  - eigenvec.trr     → eigenvectors (via GROMACS gmx anaeig)
  - pc1_pc2.xvg      → projection onto PC1/PC2
  - covar.dat / covar.log → covariance matrix info

Analyses:
  1. Eigenvalue spectrum + cumulative variance explained
  2. PC1 vs PC2 free energy landscape (2D FEL)
  3. Conformational clustering in PC space (k-means + DBSCAN)
  4. Time evolution along PC1, PC2
  5. PC cross-correlation matrix
  6. Cosine content (convergence quality of PCA)
  7. Projection density comparison across replicas (if available)

Usage:
    python 03_pca_free_energy.py --dir Charmm36/ --output output_analysis/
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
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
warnings.filterwarnings('ignore')
COLORS_LIST = ['#2E86AB', '#E84855', '#3BB273', '#F4A261', '#7B2D8B', '#264653', '#E9C46A', '#F77F00']
CMAP_FE = LinearSegmentedColormap.from_list('FEL', ['#1A237E', '#1565C0', '#0288D1', '#4CAF50', '#F9A825', '#E65100', '#B71C1C'])
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelsize': 15, 'axes.titlesize': 15, 'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15, 'figure.dpi': 150, 'axes.facecolor': '#F8F9FA', 'figure.facecolor': 'white'})

def read_xvg(path: str) -> tuple:
    x_data, y_cols, ylabels = ([], [], [])
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith('@ s') and 'legend' in line:
                ylabels.append(line.split('"')[1] if '"' in line else '')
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
    return (np.array(x_data), np.array(y_cols), ylabels)

def find_xvg(directory, candidates):
    for name in candidates:
        p = os.path.join(directory, name)
        if os.path.exists(p):
            return p
    return None

def eigenvalue_analysis(eigenval_path: str, output_dir: str) -> np.ndarray:
    """Scree plot + cumulative variance."""
    t, y, _ = read_xvg(eigenval_path)
    eigenvals = y[:, 0] if y.ndim > 1 else y
    eigenvals = eigenvals[eigenvals > 0]
    total_var = eigenvals.sum()
    cumvar = np.cumsum(eigenvals) / total_var * 100
    n_80 = np.searchsorted(cumvar, 80) + 1
    n_90 = np.searchsorted(cumvar, 90) + 1
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    pass
    ax = axes[0]
    n_show = min(30, len(eigenvals))
    idx = np.arange(1, n_show + 1)
    bars = ax.bar(idx, eigenvals[:n_show] / total_var * 100, color=COLORS_LIST[0], alpha=0.8, edgecolor='white')
    ax.plot(idx, eigenvals[:n_show] / total_var * 100, 'ko-', ms=4, lw=1.5)
    ax.axvline(n_80, color=COLORS_LIST[1], ls='--', lw=1.5, label=f'80% variance: PC{n_80}')
    ax.set_xlabel('Principal Component Index', fontsize=15)
    ax.set_ylabel('Variance Explained (%)', fontsize=15)
    pass
    ax.legend(fontsize=9)
    ax2 = axes[1]
    ax2.plot(np.arange(1, len(cumvar) + 1), cumvar, color=COLORS_LIST[2], lw=2.5, marker='o', ms=2)
    ax2.axhline(80, color=COLORS_LIST[1], ls='--', lw=1.5, label=f'80% at PC{n_80}')
    ax2.axhline(90, color=COLORS_LIST[3], ls=':', lw=1.5, label=f'90% at PC{n_90}')
    ax2.axhline(95, color=COLORS_LIST[4], ls='-.', lw=1, label='95%')
    ax2.set_xlim(1, min(50, len(cumvar)))
    ax2.set_xlabel('Number of PCs', fontsize=15)
    ax2.set_ylabel('Cumulative Variance (%)', fontsize=15)
    pass
    ax2.legend(fontsize=9)
    ax2.set_ylim(0, 101)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '09_eigenvalue_spectrum.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  Eigenvalues: {len(eigenvals)} total | 80% at PC{n_80} | 90% at PC{n_90}')
    print(f'  PC1 = {eigenvals[0] / total_var * 100:.1f}% | PC2 = {eigenvals[1] / total_var * 100:.1f}%')
    return eigenvals

def free_energy_landscape(pc1: np.ndarray, pc2: np.ndarray, t: np.ndarray=None, kT: float=2.479, output_dir: str='.') -> None:
    """
    2D and 1D free energy landscapes.
    kT = 2.479 kJ/mol at 300 K (R × T)
    """
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)
    pass
    ax1 = fig.add_subplot(gs[0, :2])
    n_max_kde = 50000
    if len(pc1) > n_max_kde:
        idx_kde = np.random.choice(len(pc1), n_max_kde, replace=False)
        pc1_kde, pc2_kde = (pc1[idx_kde], pc2[idx_kde])
    else:
        pc1_kde, pc2_kde = (pc1.copy(), pc2.copy())
    eps = max(np.std(pc1_kde), np.std(pc2_kde), 1e-10) * 1e-05
    pc1_kde = pc1_kde + np.random.normal(0, eps, len(pc1_kde))
    pc2_kde = pc2_kde + np.random.normal(0, eps, len(pc2_kde))
    xg = np.linspace(pc1.min() - 0.5, pc1.max() + 0.5, 120)
    yg = np.linspace(pc2.min() - 0.5, pc2.max() + 0.5, 120)
    XX, YY = np.meshgrid(xg, yg)
    try:
        xy = np.vstack([pc1_kde, pc2_kde])
        kde = gaussian_kde(xy, bw_method=0.12)
        Z = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
        Z_safe = np.where(Z > 0, Z, Z[Z > 0].min() * 0.01)
        FE = -kT * np.log(Z_safe / Z_safe.max())
        print('  KDE computed successfully.')
    except np.linalg.LinAlgError:
        print('  [!] KDE singular — using 2D histogram for FEL (robust fallback).')
        H, xe, ye = np.histogram2d(pc1_kde, pc2_kde, bins=[xg, yg])
        H = H.T
        H_safe = np.where(H > 0, H, H[H > 0].min() * 0.01) if (H > 0).any() else H + 1
        FE = -kT * np.log(H_safe / H_safe.max())
        XX = 0.5 * (np.meshgrid(xg, yg)[0][:, :-1] + np.meshgrid(xg, yg)[0][:, 1:])
        YY = 0.5 * (np.meshgrid(xg, yg)[1][:-1, :] + np.meshgrid(xg, yg)[1][1:, :])
        xc = 0.5 * (xg[:-1] + xg[1:])
        yc = 0.5 * (yg[:-1] + yg[1:])
        XX, YY = np.meshgrid(xc, yc)
    cf = ax1.contourf(XX, YY, FE, levels=30, cmap=CMAP_FE)
    cs = ax1.contour(XX, YY, FE, levels=12, colors='white', alpha=0.6, linewidths=0.8)
    ax1.clabel(cs, inline=True, fontsize=15, fmt='%.1f')
    plt.colorbar(cf, ax=ax1, label='ΔG (kJ/mol)', shrink=0.9, fontsize=15)
    step = max(1, len(pc1) // 2000)
    sc = ax1.scatter(pc1[::step], pc2[::step], s=1.5, alpha=0.25, c=np.arange(len(pc1[::step])), cmap='plasma', rasterized=True)
    ax1.set_xlabel('PC1 (nm)', fontsize=15)
    ax1.set_ylabel('PC2 (nm)', fontsize=15)
    pass
    minima_idx = np.argwhere(FE < np.percentile(FE, 5))
    if len(minima_idx) > 0:
        ax1.plot(xg[minima_idx[:, 1]], yg[minima_idx[:, 0]], 'w*', ms=10, label='FEL minima')
        ax1.legend(fontsize=9)
    ax2 = fig.add_subplot(gs[0, 2])
    kde1 = gaussian_kde(pc1, bw_method=0.12)
    x1 = np.linspace(pc1.min(), pc1.max(), 300)
    p1 = kde1(x1)
    fe1 = -kT * np.log(p1 / p1.max())
    ax2.plot(x1, fe1, color=COLORS_LIST[0], lw=2.5)
    ax2.fill_between(x1, 0, fe1, alpha=0.2, color=COLORS_LIST[0])
    ax2.set_xlabel('PC1 (nm)', fontsize=15)
    ax2.set_ylabel('ΔG (kJ/mol)', fontsize=15)
    pass
    ax2.set_ylim(0)
    ax3 = fig.add_subplot(gs[1, 0])
    kde2 = gaussian_kde(pc2, bw_method=0.12)
    x2 = np.linspace(pc2.min(), pc2.max(), 300)
    p2 = kde2(x2)
    fe2 = -kT * np.log(p2 / p2.max())
    ax3.plot(x2, fe2, color=COLORS_LIST[1], lw=2.5)
    ax3.fill_between(x2, 0, fe2, alpha=0.2, color=COLORS_LIST[1])
    ax3.set_xlabel('PC2 (nm)', fontsize=15)
    ax3.set_ylabel('ΔG (kJ/mol)', fontsize=15)
    pass
    ax3.set_ylim(0)
    ax4 = fig.add_subplot(gs[1, 1])
    if t is not None:
        n_t = len(t)
        cmap_t = plt.cm.plasma(np.linspace(0, 1, n_t))
        for i in range(0, n_t, max(1, n_t // 1000)):
            ax4.scatter(pc1[i], pc2[i], color=cmap_t[i], s=2, alpha=0.5)
        sm = plt.cm.ScalarMappable(cmap='plasma', norm=plt.Normalize(t[0] / 1000, t[-1] / 1000))
        sm.set_array([])
        plt.colorbar(sm, ax=ax4, label='Time (ns)', fontsize=15)
    ax4.set_xlabel('PC1 (nm)', fontsize=15)
    ax4.set_ylabel('PC2 (nm)', fontsize=15)
    pass
    ax5 = fig.add_subplot(gs[1, 2])
    if t is not None:
        t_ns = t / 1000
        ax5.plot(t_ns, pc1, lw=0.7, alpha=0.7, color=COLORS_LIST[0], label='PC1')
        ax5.plot(t_ns, pc2, lw=0.7, alpha=0.7, color=COLORS_LIST[1], label='PC2')
        ax5.set_xlabel('Time (ns)', fontsize=15)
        ax5.set_ylabel('Projection (nm)', fontsize=15)
        pass
        ax5.legend(fontsize=9)
    plt.savefig(os.path.join(output_dir, '10_free_energy_landscape.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  FEL: PC1 range [{pc1.min():.2f}, {pc1.max():.2f}] nm | PC2 [{pc2.min():.2f}, {pc2.max():.2f}] nm')

def cluster_conformations(pc1: np.ndarray, pc2: np.ndarray, n_pcs: int=2, output_dir: str='.') -> dict:
    """
    K-means clustering in PC space.
    Select optimal k via silhouette score.
    """
    X = np.column_stack([pc1, pc2])
    Xs = StandardScaler().fit_transform(X)
    sil_scores = []
    k_range = range(2, min(10, len(X) // 50 + 2))
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(Xs)
        sil_scores.append(silhouette_score(Xs, labels))
    best_k = list(k_range)[np.argmax(sil_scores)]
    km_final = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    labels = km_final.fit_predict(Xs)
    centers = km_final.cluster_centers_
    print(f'  Clustering: optimal k = {best_k} (silhouette = {max(sil_scores):.3f})')
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    pass
    ax = axes[0]
    ax.plot(list(k_range), sil_scores, 'o-', color=COLORS_LIST[0], lw=2)
    ax.axvline(best_k, color=COLORS_LIST[1], ls='--', label=f'Optimal k={best_k}')
    ax.set_xlabel('Number of clusters k', fontsize=15)
    ax.set_ylabel('Silhouette score', fontsize=15)
    pass
    ax.legend(fontsize=9)
    ax2 = axes[1]
    for cl in range(best_k):
        mask = labels == cl
        ax2.scatter(pc1[mask][::max(1, mask.sum() // 500)], pc2[mask][::max(1, mask.sum() // 500)], s=3, alpha=0.4, color=COLORS_LIST[cl % len(COLORS_LIST)], label=f'Cluster {cl + 1} (n={mask.sum()})', rasterized=True)
    ax2.set_xlabel('PC1 (nm)', fontsize=15)
    ax2.set_ylabel('PC2 (nm)', fontsize=15)
    pass
    ax2.legend(fontsize=9, markerscale=3)
    ax3 = axes[2]
    counts = [np.sum(labels == cl) for cl in range(best_k)]
    colors_bar = [COLORS_LIST[i % len(COLORS_LIST)] for i in range(best_k)]
    bars = ax3.bar([f'C{i + 1}' for i in range(best_k)], [c / len(labels) * 100 for c in counts], color=colors_bar, edgecolor='white', alpha=0.85)
    ax3.set_xlabel('Cluster', fontsize=15)
    ax3.set_ylabel('Population (%)', fontsize=15)
    pass
    for bar, c in zip(bars, counts):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f'{c / len(labels) * 100:.1f}%', ha='center', fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '11_conformational_clusters.png'), bbox_inches='tight', dpi=150)
    plt.close()
    return {'labels': labels, 'n_clusters': best_k, 'silhouette': max(sil_scores), 'counts': counts}

def cosine_content(pc_series: np.ndarray, pc_idx: int=1) -> float:
    """
    Cosine content of 0 = well-converged PCA.
    Cosine content of 1 = random diffusion (not converged).
    """
    n = len(pc_series)
    t = np.linspace(0, np.pi, n)
    cos_proj = np.trapezoid(np.cos(t) * pc_series, t)
    norm = np.trapezoid(pc_series ** 2, t)
    cc = (2 / np.pi) ** 2 * cos_proj ** 2 / (norm + 1e-12) if norm > 0 else 0
    print(f'  Cosine content PC{pc_idx}: {cc:.4f} ({('not converged' if cc > 0.5 else 'converged')})')
    return cc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', default='Charmm36')
    parser.add_argument('--output', default='output_analysis')
    parser.add_argument('--kT', type=float, default=2.479, help='kT in kJ/mol (default: 300K = 2.479)')
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    print(f'\n{'=' * 60}')
    print(f'  PCA + Free Energy Landscape Analysis')
    print(f'{'=' * 60}\n')
    eig_path = find_xvg(args.dir, ['eigenval.xvg'])
    if eig_path:
        print('[1] Eigenvalue analysis...')
        eigenvals = eigenvalue_analysis(eig_path, args.output)
    else:
        print('[!] eigenval.xvg not found')
    pc_path = find_xvg(args.dir, ['pc1_pc2.xvg', 'proj.xvg'])
    if pc_path:
        print('\n[2] Loading PC projections...')
        t, y, labels_y = read_xvg(pc_path)
        pc1 = y[:, 0]
        pc2 = y[:, 1] if y.shape[1] > 1 else np.zeros_like(pc1)
        print(f'  {len(pc1)} frames loaded')
        print('\n[3] Cosine content (convergence check)...')
        cc1 = cosine_content(pc1, pc_idx=1)
        cc2 = cosine_content(pc2, pc_idx=2)
        print('\n[4] Free energy landscape...')
        free_energy_landscape(pc1, pc2, t=t, kT=args.kT, output_dir=args.output)
        print('\n[5] Conformational clustering...')
        cluster_results = cluster_conformations(pc1, pc2, output_dir=args.output)
        df_cl = pd.DataFrame({'time_ps': t, 'pc1': pc1, 'pc2': pc2, 'cluster': cluster_results['labels']})
        df_cl.to_csv(os.path.join(args.output, 'cluster_assignments.csv'), index=False)
        print(f'\n  Cluster assignments saved.')
    else:
        print('[!] pc1_pc2.xvg not found')
    print(f'\n{'=' * 60}')
    print(f'  ✓ PCA analysis complete! Output: {args.output}/')
    print(f'{'=' * 60}\n')
if __name__ == '__main__':
    main()