"""
Script 02 — Residue–Residue Contact Maps + Difference Maps
===========================================================
Reads:  .xtc trajectory + .tpr topology for each FF
        Uses MDAnalysis

Install: pip install MDAnalysis

Run from:  /media/avneesh_singh/LaCie/Avneesh/
Output:    ./output_analysis/02_contact_maps/
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

try:
    import MDAnalysis as mda
    from MDAnalysis.analysis import contacts
    HAS_MDA = True
except ImportError:
    HAS_MDA = False
    print('MDAnalysis not found. Install with: pip install MDAnalysis')
    print('Script will show structure only — run after install.')
OUTDIR = os.path.join('.', 'output_analysis', '02_contact_maps')
os.makedirs(OUTDIR, exist_ok=True)
SIM = {'ILDN': {'gro': 'Amber99SB-ILDN/protein_only.gro', 'xtc': 'Amber99SB-ILDN/traj_fit_protein.xtc'}, 'DISP': {'gro': 'Amber99-DISP/protein_only.gro', 'xtc': 'Amber99-DISP/traj_fit_protein.xtc'}, 'CHARMM36m': {'gro': 'Charmm36/protein_only.gro', 'xtc': 'Charmm36/traj_fit_protein.xtc'}}
CUTOFF = 8.0
COLORS = {'ILDN': '#E63946', 'DISP': '#457B9D', 'CHARMM36m': '#2A9D8F'}

def compute_contact_map(gro, xtc, cutoff=8.0, stride=10):
    """Compute Ca-Ca contact frequency matrix."""
    u = mda.Universe(gro, xtc)
    ca = u.select_atoms('protein and name CA')
    n = len(ca)
    cnt = np.zeros((n, n), dtype=float)
    nframes = 0
    for ts in u.trajectory[::stride]:
        pos = ca.positions
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((diff ** 2).sum(axis=-1))
        cnt += (dist < cutoff).astype(float)
        nframes += 1
    return cnt / nframes
if HAS_MDA:
    maps = {}
    for name, paths in SIM.items():
        print(f'Computing contact map: {name} ...')
        maps[name] = compute_contact_map(paths['gro'], paths['xtc'])
        np.save(os.path.join(OUTDIR, f'contact_map_{name}.npy'), maps[name])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (name, cmap) in zip(axes, maps.items()):
        im = ax.imshow(cmap, vmin=0, vmax=1, cmap='hot_r', origin='lower', interpolation='nearest')
        pass
        ax.set_xlabel('Residue index', fontsize=15)
        ax.set_ylabel('Residue index', fontsize=15)
        plt.colorbar(im, ax=ax, label='Contact frequency', fontsize=15)
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'contact_maps_all.png'), dpi=300)
    plt.close()
    print('Saved contact_maps_all.png')
    pairs = [('DISP', 'ILDN'), ('CHARMM36m', 'ILDN'), ('CHARMM36m', 'DISP')]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    vmax = 0.4
    cmap_diff = plt.cm.RdBu_r
    for ax, (a, b) in zip(axes, pairs):
        diff = maps[a] - maps[b]
        im = ax.imshow(diff, vmin=-vmax, vmax=vmax, cmap=cmap_diff, origin='lower', interpolation='nearest')
        pass
        ax.set_xlabel('Residue index', fontsize=15)
        ax.set_ylabel('Residue index', fontsize=15)
        plt.colorbar(im, ax=ax, label='Δ Contact frequency', fontsize=15)
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'contact_maps_difference.png'), dpi=300)
    plt.close()
    print('Saved contact_maps_difference.png')
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, cmap in maps.items():
        mask = np.abs(np.subtract.outer(np.arange(cmap.shape[0]), np.arange(cmap.shape[0]))) >= 4
        mean_per_res = (cmap * mask).sum(axis=1) / mask.sum(axis=1)
        ax.plot(mean_per_res, color=COLORS[name], lw=2, label=name)
    ax.set_xlabel('Residue index', fontsize=15)
    ax.set_ylabel('Mean long-range contact frequency', fontsize=15)
    pass
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'per_residue_contacts.png'), dpi=300)
    plt.close()
    print('Saved per_residue_contacts.png')
else:
    print('Skipping contact map computation — install MDAnalysis first.')
    print('Run:  pip install MDAnalysis')