"""
Script 04 — Cross-FF PCA in a SHARED conformational space
==========================================================
Projects all three FFs onto the SAME PC axes (built from the concatenated
trajectory) so their landscapes are directly comparable.

Reads:  .xtc + .tpr for each FF (uses MDAnalysis + sklearn)

Install: pip install MDAnalysis scikit-learn

Run from:  /media/avneesh_singh/LaCie/Avneesh/
Output:    ./output_analysis/04_pca_shared/
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.stats import gaussian_kde
import os

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUTDIR = os.path.join('.', 'output_analysis', '04_pca_shared')
os.makedirs(OUTDIR, exist_ok=True)
SIM = {'ILDN': {'top': 'Amber99SB-ILDN/protein_only.gro', 'xtc': 'Amber99SB-ILDN/traj_fit_protein.xtc'}, 'DISP': {'top': 'Amber99-DISP/protein_only.gro', 'xtc': 'Amber99-DISP/traj_fit_protein.xtc'}, 'CHARMM36m': {'top': 'Charmm36/protein_only.gro', 'xtc': 'Charmm36/traj_fit_protein.xtc'}}
COLORS = {'ILDN': '#E63946', 'DISP': '#457B9D', 'CHARMM36m': '#2A9D8F'}
STRIDE = 10
try:
    import MDAnalysis as mda
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False
    print('Install:  pip install MDAnalysis scikit-learn')
if HAS_DEPS:
    all_coords = []
    labels = []
    print('Loading trajectories...')
    for name, paths in SIM.items():
        u = mda.Universe(paths['top'], paths['xtc'])
        ca = u.select_atoms('protein and name CA')
        coords = []
        for ts in u.trajectory[::STRIDE]:
            coords.append(ca.positions.flatten())
        coords = np.array(coords)
        all_coords.append(coords)
        labels.extend([name] * len(coords))
        print(f'  {name}: {coords.shape[0]} frames × {coords.shape[1]} dims')
    min_dim = min((c.shape[1] for c in all_coords))
    all_coords = [c[:, :min_dim] for c in all_coords]
    X_all = np.vstack(all_coords)
    labels = np.array(labels)
    print(f'Total matrix: {X_all.shape}')
    print('Running PCA...')
    pca = PCA(n_components=10)
    X_pca = pca.fit_transform(X_all)
    explained = pca.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(1, 11), explained * 100, color='#457B9D', edgecolor='k')
    ax.set_xlabel('Principal Component', fontsize=15)
    ax.set_ylabel('Explained variance (%)', fontsize=15)
    pass
    ax.set_xticks(range(1, 11))
    cumvar = np.cumsum(explained) * 100
    ax2 = ax.twinx()
    ax2.plot(range(1, 11), cumvar, 'ro-', lw=2)
    ax2.set_ylabel('Cumulative (%)', color='r', fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'pca_explained_variance.png'), dpi=300)
    plt.close()
    print(f'PC1+PC2 explain {(explained[0] + explained[1]) * 100:.1f}% of variance')
    fig, ax = plt.subplots(figsize=(8, 7))
    for name in SIM.keys():
        mask = labels == name
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], s=2, alpha=0.3, color=COLORS[name], label=name, rasterized=True)
    ax.set_xlabel(f'PC1 ({explained[0] * 100:.1f}%)', fontsize=15)
    ax.set_ylabel(f'PC2 ({explained[1] * 100:.1f}%)', fontsize=15)
    pass
    leg = ax.legend(fontsize=9, markerscale=5)
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'pca_shared_scatter.png'), dpi=300)
    plt.close()
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    xmin, xmax = (X_pca[:, 0].min(), X_pca[:, 0].max())
    ymin, ymax = (X_pca[:, 1].min(), X_pca[:, 1].max())
    xx, yy = np.mgrid[xmin:xmax:180j, ymin:ymax:180j]
    grid = np.vstack([xx.ravel(), yy.ravel()])
    for name in SIM.keys():
        mask = labels == name
        pts = X_pca[mask, :2]
        ax.scatter(pts[:, 0], pts[:, 1], s=9, alpha=0.22, color=COLORS[name], label=name, edgecolors='none', rasterized=True)
        if pts.shape[0] > 5:
            try:
                kde = gaussian_kde(pts.T)
                Z = kde(grid).reshape(xx.shape)
                positive = Z[Z > 0]
                if positive.size:
                    levels = np.quantile(positive, [0.7, 0.85, 0.95])
                    levels = np.unique(levels)
                    if levels.size:
                        ax.contour(xx, yy, Z, levels=levels, colors=[COLORS[name]], linewidths=1.3, alpha=0.95)
            except Exception:
                pass
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel(f'PC1 ({explained[0] * 100:.1f}%)', fontsize=15)
    ax.set_ylabel(f'PC2 ({explained[1] * 100:.1f}%)', fontsize=15)
    pass
    ax.grid(alpha=0.18, linewidth=0.6)
    leg = ax.legend(fontsize=9, markerscale=2.8, frameon=True)
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'pca_pc1_pc2_cluster.png'), dpi=300)
    plt.close()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    xmin, xmax = (X_pca[:, 0].min(), X_pca[:, 0].max())
    ymin, ymax = (X_pca[:, 1].min(), X_pca[:, 1].max())
    xx, yy = np.mgrid[xmin:xmax:150j, ymin:ymax:150j]
    pos = np.vstack([xx.ravel(), yy.ravel()])
    for ax, name in zip(axes, SIM.keys()):
        mask = labels == name
        Z = gaussian_kde(X_pca[mask, :2].T)(pos).reshape(xx.shape)
        Z = np.where(Z > 0, Z, 1e-20)
        G = -np.log(Z / Z.max())
        cf = ax.contourf(xx, yy, G, levels=20, cmap='RdYlBu_r')
        ax.contour(xx, yy, G, levels=20, colors='k', linewidths=0.2, alpha=0.3)
        pass
        ax.set_xlabel(f'PC1 ({explained[0] * 100:.1f}%)', fontsize=15)
        plt.colorbar(cf, ax=ax, label='$-\\ln(P/P_{max})$', fontsize=15)
    axes[0].set_ylabel(f'PC2 ({explained[1] * 100:.1f}%)', fontsize=15)
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'pca_shared_freeenergy.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('Saved pca_shared_freeenergy.png — KEY FIGURE for paper')
    from scipy.special import kl_div
    print('\n── PCA Space Overlap (Jensen-Shannon Divergence) ──')
    bins = 50
    pairs = [('ILDN', 'DISP'), ('ILDN', 'CHARMM36m'), ('DISP', 'CHARMM36m')]
    js_scores = {}
    for a, b in pairs:
        h1, edges = np.histogramdd(X_pca[labels == a, :2], bins=bins, density=True)
        h2, _ = np.histogramdd(X_pca[labels == b, :2], bins=[edges[0], edges[1]], density=True)
        h1 = h1.ravel() + 1e-12
        h2 = h2.ravel() + 1e-12
        m = 0.5 * (h1 + h2)
        js = 0.5 * np.sum(kl_div(h1, m)) + 0.5 * np.sum(kl_div(h2, m))
        js_scores[f'{a} vs {b}'] = js
        print(f'  {a} vs {b}: JSD = {js:.4f}  (0=identical, larger=more different)')
    with open(os.path.join(OUTDIR, 'jsd_overlap.txt'), 'w') as f:
        f.write('Jensen-Shannon Divergence in PC1-PC2 space\n')
        f.write('(0 = identical distributions, larger = more different)\n\n')
        for k, v in js_scores.items():
            f.write(f'{k}: {v:.6f}\n')
    print('\nDone. Outputs in:', OUTDIR)