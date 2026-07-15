"""
01_hotspot_landscape.py
------------------------
Builds the "hotspot landscape" plot you described:
    x-axis : residue index (1-35)
    y-axis : normalized hotspot score
    one curve per force field (Amber99SB-ILDN, Amber99-DISP, CHARMM36m)

A residue's hotspot score = sum of its contact occupancy with all OTHER
residues, EXCLUDING trivial sequence neighbours (|i-j| <= EXCLUDE_NEIGHBORS,
default 2), then normalized to [0,1] across the protein. This collapses
the same information in your existing Ca-Ca contact maps (Image: "Ca-Ca
Contact Maps, cutoff = 8.0 A") into a single per-residue profile, so you
can directly compare WHICH residues drive long-range/tertiary contacts in
each force field.

USAGE
-----
1. Edit the FORCE_FIELDS dict below: for each force field give the path to
   a topology (average.pdb, or .tpr/.gro) and a trajectory (.xtc/.trr).
   If you've already run this once, set "matrix_cache" to reuse the saved
   .npz file instead of re-reading the (large) trajectory.
2. Run:  python 01_hotspot_landscape.py
3. Outputs (written to ./hotspot_output/):
     - hotspot_landscape.png   <- the comparison plot
     - hotspot_scores.csv      <- per-residue scores for all 3 FFs (for Origin/Excel)
     - <ff>_contact_matrix.npz <- cached contact matrices (re-usable by script 02)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import contact_utils as cu
FORCE_FIELDS = {'Amber99SB-ILDN': {'topology': '/media/avneesh_singh/LaCie/Avneesh/Amber99SB-ILDN/protein_only.gro', 'trajectory': '/media/avneesh_singh/LaCie/Avneesh/Amber99SB-ILDN/traj_fit.xtc', 'color': '#1f77b4'}, 'Amber99-DISP': {'topology': '/media/avneesh_singh/LaCie/Avneesh/Amber99-DISP/protein_only.gro', 'trajectory': '/media/avneesh_singh/LaCie/Avneesh/Amber99-DISP/traj_fit.xtc', 'color': '#d62728'}, 'CHARMM36m': {'topology': '/media/avneesh_singh/LaCie/Avneesh/Charmm36/protein_only.gro', 'trajectory': '/media/avneesh_singh/LaCie/Avneesh/Charmm36/traj_fit.xtc', 'color': '#2ca02c'}}
CUTOFF = 8.0
EXCLUDE_NEIGHBORS = 2
NORMALIZE = 'max'
SELECTION = 'protein and name CA'
OUTDIR = 'hotspot_output'
os.makedirs(OUTDIR, exist_ok=True)
all_scores = {}
all_resids = None
for label, cfg in FORCE_FIELDS.items():
    cache_path = os.path.join(OUTDIR, f'{label.replace(' ', '_')}_contact_matrix.npz')
    if cfg.get('matrix_cache') and os.path.exists(cfg['matrix_cache']):
        print(f'[{label}] loading cached contact matrix from {cfg['matrix_cache']}')
        cached = cu.load_matrix(cfg['matrix_cache'])
        occ, resids = (cached['occ'], cached['resids'])
    elif os.path.exists(cache_path):
        print(f'[{label}] loading cached contact matrix from {cache_path}')
        cached = cu.load_matrix(cache_path)
        occ, resids = (cached['occ'], cached['resids'])
    else:
        print(f'[{label}] reading trajectory: {cfg['trajectory']}')
        u = cu.load_universe(cfg['topology'], cfg['trajectory'])
        occ, resids, resnames, n_frames, avg_positions = cu.compute_ca_contact_matrix(u, selection=SELECTION, cutoff=CUTOFF)
        print(f'[{label}] analysed {n_frames} frames, {occ.shape[0]} residues')
        cu.save_matrix(cache_path, occ, resids, resnames=resnames, avg_positions=avg_positions)
    scores = cu.hotspot_scores(occ, exclude_neighbors=EXCLUDE_NEIGHBORS, normalize=NORMALIZE)
    all_scores[label] = scores
    all_resids = resids
fig, ax = plt.subplots(figsize=(9, 5))
for label, cfg in FORCE_FIELDS.items():
    ax.plot(all_resids, all_scores[label], marker='o', markersize=4, linewidth=1.8, label=label, color=cfg['color'])
ax.set_xlabel('Residue index', fontsize=15)
ax.set_ylabel('Normalized hotspot score', fontsize=15)
pass
ax.set_xticks(all_resids)
ax.set_xlim(all_resids.min() - 0.5, all_resids.max() + 0.5)
ax.set_ylim(-0.02, 1.05)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, 'hotspot_landscape.png'), dpi=300)
fig.savefig(os.path.join(OUTDIR, 'hotspot_landscape.pdf'))
print(f'Saved plot to {OUTDIR}/hotspot_landscape.png')
import csv

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

csv_path = os.path.join(OUTDIR, 'hotspot_scores.csv')
with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['resid'] + list(FORCE_FIELDS.keys()))
    for i, rid in enumerate(all_resids):
        writer.writerow([rid] + [round(all_scores[label][i], 4) for label in FORCE_FIELDS])
print(f'Saved scores table to {csv_path}')