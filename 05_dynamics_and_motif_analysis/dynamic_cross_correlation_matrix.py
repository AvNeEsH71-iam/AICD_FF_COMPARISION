"""
Script 08 — Dynamic Cross-Correlation Matrix (DCCM)
====================================================
Even disordered proteins have correlated motions. The DCCM shows
which pairs of residues move together (positive) or anti-correlated
(negative). Different FFs may predict different allosteric pathways.

Reads:  .xtc + .tpr via MDAnalysis

Install: pip install MDAnalysis numpy scipy matplotlib

Run from:  /media/avneesh_singh/LaCie/Avneesh/
Output:    ./output_analysis/08_dccm/
"""
import numpy as np
import matplotlib.pyplot as plt
import os

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUTDIR = os.path.join('.', 'output_analysis', '08_dccm')
os.makedirs(OUTDIR, exist_ok=True)
COLORS = {'ILDN': '#E63946', 'DISP': '#457B9D', 'CHARMM36m': '#2A9D8F'}
SIM = {'ILDN': {'top': 'Amber99SB-ILDN/protein_only.gro', 'xtc': 'Amber99SB-ILDN/traj_fit_protein.xtc'}, 'DISP': {'top': 'Amber99-DISP/protein_only.gro', 'xtc': 'Amber99-DISP/traj_fit_protein.xtc'}, 'CHARMM36m': {'top': 'Charmm36/protein_only.gro', 'xtc': 'Charmm36/traj_fit_protein.xtc'}}
STRIDE = 10
try:
    import MDAnalysis as mda
    HAS_MDA = True
except ImportError:
    HAS_MDA = False
    print('Install MDAnalysis:  pip install MDAnalysis')

def compute_dccm(topology, xtc, stride=10):
    """
    Compute normalised DCCM for Ca atoms.
    C_ij = <Δri · Δrj> / sqrt(<Δri²><Δrj²>)
    """
    u = mda.Universe(topology, xtc)
    ca = u.select_atoms('protein and name CA')
    n = len(ca)
    coords = []
    for ts in u.trajectory[::stride]:
        coords.append(ca.positions.copy())
    coords = np.array(coords)
    mean_pos = coords.mean(axis=0)
    delta = coords - mean_pos
    cov = np.einsum('tix,tjx->ij', delta, delta) / len(coords)
    diag = np.sqrt(np.diag(cov))
    norm = np.outer(diag, diag)
    with np.errstate(invalid='ignore', divide='ignore'):
        dccm = np.where(norm > 0, cov / norm, 0)
    return dccm
if HAS_MDA:
    dccm_maps = {}
    for name, paths in SIM.items():
        print(f'Computing DCCM: {name} ...')
        dccm_maps[name] = compute_dccm(paths['top'], paths['xtc'], STRIDE)
        np.save(os.path.join(OUTDIR, f'dccm_{name}.npy'), dccm_maps[name])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (name, dccm) in zip(axes, dccm_maps.items()):
        im = ax.imshow(dccm, vmin=-1, vmax=1, cmap='RdBu_r', origin='lower', interpolation='nearest')
        pass
        ax.set_xlabel('Residue', fontsize=15)
        ax.set_ylabel('Residue', fontsize=15)
        plt.colorbar(im, ax=ax, label='Correlation', fontsize=15)
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'dccm_all.png'), dpi=300)
    plt.close()
    print('Saved dccm_all.png')
    pairs = [('DISP', 'ILDN'), ('CHARMM36m', 'ILDN'), ('CHARMM36m', 'DISP')]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (a, b) in zip(axes, pairs):
        diff = dccm_maps[a] - dccm_maps[b]
        im = ax.imshow(diff, vmin=-0.5, vmax=0.5, cmap='PRGn', origin='lower', interpolation='nearest')
        pass
        ax.set_xlabel('Residue', fontsize=15)
        plt.colorbar(im, ax=ax, label='ΔDCCM', fontsize=15)
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'dccm_difference.png'), dpi=300)
    plt.close()
    print('Saved dccm_difference.png')
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    threshold = 0.5
    for ax, (name, dccm) in zip(axes, dccm_maps.items()):
        n = dccm.shape[0]
        mask_pos = dccm > threshold
        mask_neg = dccm < -threshold
        np.fill_diagonal(mask_pos, False)
        np.fill_diagonal(mask_neg, False)
        pos_pairs = np.argwhere(mask_pos)
        neg_pairs = np.argwhere(mask_neg)
        ax.scatter(pos_pairs[:, 0], pos_pairs[:, 1], s=1, c='#E63946', alpha=0.3, label='Correlated')
        ax.scatter(neg_pairs[:, 0], neg_pairs[:, 1], s=1, c='#457B9D', alpha=0.3, label='Anti-correlated')
        ax.set_xlim(0, n)
        ax.set_ylim(0, n)
        pass
        ax.set_xlabel('Residue', fontsize=15)
        ax.set_ylabel('Residue', fontsize=15)
        ax.legend(fontsize=9, markerscale=5)
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'dccm_strong_pairs.png'), dpi=300)
    plt.close()
    print('Saved dccm_strong_pairs.png')
    print('\n── DCCM Summary ─────────────────────────────────────────────────')
    for name, dccm in dccm_maps.items():
        n = dccm.shape[0]
        mask = ~np.eye(n, dtype=bool)
        pos_frac = (dccm[mask] > 0.5).mean()
        neg_frac = (dccm[mask] < -0.5).mean()
        print(f'  {name:12s}  strongly correlated pairs: {pos_frac:.3f}  anti-correlated: {neg_frac:.3f}')
else:
    print('Skipping — install MDAnalysis first.')
print('\nDone. Outputs in:', OUTDIR)