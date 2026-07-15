"""
Script 12 — Advanced Molecular Interaction Network Analysis
============================================================
Creates publication-quality network maps showing:
- Salt bridge networks
- Hydrophobic contact networks
- Contact frequency heatmaps
- Top interactive residues

Similar to Figure 4 & 5 from AICD papers.

Run from:  /media/avneesh_singh/LaCie/Avneesh/
Output:    ./output_analysis/12_advanced_network/
"""
import numpy as np
import matplotlib.pyplot as plt
import os
from collections import defaultdict
import warnings

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

warnings.filterwarnings('ignore')
try:
    import MDAnalysis as mda
    HAS_MDA = True
except ImportError:
    HAS_MDA = False
    print('ERROR: MDAnalysis not installed')
try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False
    print('ERROR: networkx not installed')
OUTDIR = os.path.join('.', 'output_analysis', '12_advanced_network')
os.makedirs(OUTDIR, exist_ok=True)
SIM = {'ILDN': {'gro': 'Amber99SB-ILDN/protein_only.gro', 'xtc': 'Amber99SB-ILDN/traj_fit_protein.xtc'}, 'DISP': {'gro': 'Amber99-DISP/protein_only.gro', 'xtc': 'Amber99-DISP/traj_fit_protein.xtc'}, 'CHARMM36m': {'gro': 'Charmm36/protein_only.gro', 'xtc': 'Charmm36/traj_fit_protein.xtc'}}
COLORS_FF = {'ILDN': '#E63946', 'DISP': '#457B9D', 'CHARMM36m': '#2A9D8F'}
STRIDE = 50
ACIDIC = {'ASP', 'GLU'}
BASIC = {'ARG', 'LYS', 'HIS'}
HYDROPHOBIC = {'ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP', 'PRO'}
POLAR = {'SER', 'THR', 'ASN', 'GLN'}
AROMATIC = {'PHE', 'TRP', 'TYR'}

def get_residue_type(resname):
    if resname in ACIDIC:
        return 'acidic'
    elif resname in BASIC:
        return 'basic'
    elif resname in HYDROPHOBIC:
        return 'hydrophobic'
    elif resname in POLAR:
        return 'polar'
    elif resname in AROMATIC:
        return 'aromatic'
    else:
        return 'other'

def compute_network(gro, xtc, stride=50):
    u = mda.Universe(gro, xtc)
    protein = u.select_atoms('protein')
    n_residues = len(protein.residues)
    interactions = {'total': defaultdict(float), 'hydrophobic': defaultdict(float), 'saltbridge': defaultdict(float), 'polar': defaultdict(float)}
    residue_types = {}
    for i, res in enumerate(protein.residues):
        residue_types[i] = get_residue_type(res.resname)
    frame_count = 0
    traj_len = len(u.trajectory[::stride])
    print(f'  Processing {traj_len} frames...')
    for idx, ts in enumerate(u.trajectory[::stride]):
        if (idx + 1) % max(1, traj_len // 5) == 0:
            print(f'    {idx + 1}/{traj_len}')
        ca = u.select_atoms('protein and name CA')
        pos = ca.positions
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((diff ** 2).sum(axis=-1))
        contact_mask = (dist < 4.5) & (np.arange(n_residues)[:, None] < np.arange(n_residues)[None, :])
        contact_pairs = np.argwhere(contact_mask)
        for i, j in contact_pairs:
            res_i = protein.residues[i]
            res_j = protein.residues[j]
            resname_i = res_i.resname
            resname_j = res_j.resname
            if abs(res_i.resid - res_j.resid) < 2:
                continue
            pair_key = tuple(sorted([res_i.resid, res_j.resid]))
            if resname_i in HYDROPHOBIC and resname_j in HYDROPHOBIC:
                interactions['hydrophobic'][pair_key] += 1.0
                interactions['total'][pair_key] += 1.0
            elif resname_i in ACIDIC and resname_j in BASIC or (resname_i in BASIC and resname_j in ACIDIC):
                interactions['saltbridge'][pair_key] += 1.0
                interactions['total'][pair_key] += 1.0
            else:
                interactions['polar'][pair_key] += 1.0
                interactions['total'][pair_key] += 1.0
        frame_count += 1
    for itype in interactions:
        for pair in interactions[itype]:
            interactions[itype][pair] /= frame_count
    return (interactions, n_residues, residue_types)
if HAS_MDA and HAS_NX:
    print('Computing advanced networks...\n')
    all_data = {}
    for name, paths in SIM.items():
        print(f'\n{name}:')
        if not os.path.exists(paths['gro']) or not os.path.exists(paths['xtc']):
            print('  Files not found. Skipping.')
            continue
        interactions, n_residues, residue_types = compute_network(paths['gro'], paths['xtc'], STRIDE)
        all_data[name] = {'interactions': interactions, 'n_residues': n_residues, 'residue_types': residue_types}
        print(f'  Total pairs: {len(interactions['total'])}')
        print(f'  Hydrophobic: {len(interactions['hydrophobic'])}')
        print(f'  Salt bridges: {len(interactions['saltbridge'])}')
        print(f'  Polar: {len(interactions['polar'])}')
    print('\n\nGenerating contact heatmaps...')
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (name, data) in zip(axes, all_data.items()):
        interactions = data['interactions']['total']
        n_res = data['n_residues']
        if interactions:
            max_res_id = max((max(i, j) for i, j in interactions.keys())) + 1
            n_res = max(n_res, max_res_id)
        contact_matrix = np.zeros((n_res, n_res))
        for (i, j), freq in interactions.items():
            if i < n_res and j < n_res:
                contact_matrix[int(i), int(j)] = freq
                contact_matrix[int(j), int(i)] = freq
        im = ax.imshow(contact_matrix, cmap='hot_r', aspect='auto', origin='lower')
        ax.set_xlabel('Residue', fontsize=15)
        ax.set_ylabel('Residue', fontsize=15)
        pass
        plt.colorbar(im, ax=ax, label='Contact freq', fontsize=15)
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, '01_contact_heatmaps.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('✓ Saved 01_contact_heatmaps.png')
    print('Generating top residues figure...')
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (name, data) in zip(axes, all_data.items()):
        interactions = data['interactions']['total']
        residue_types = data['residue_types']
        res_count = defaultdict(float)
        for (i, j), freq in interactions.items():
            res_count[i] += freq
            res_count[j] += freq
        top_res = sorted(res_count.items(), key=lambda x: x[1], reverse=True)[:25]
        res_ids, freqs = zip(*top_res)
        type_colors = {'acidic': '#FF6B6B', 'basic': '#4ECDC4', 'hydrophobic': '#FFE66D', 'polar': '#95E1D3', 'aromatic': '#A29BFE', 'other': '#DFE6E9'}
        colors = [type_colors.get(residue_types.get(r, 'other'), '#DFE6E9') for r in res_ids]
        ax.barh(range(len(res_ids)), freqs, color=colors, edgecolor='black', linewidth=0.8)
        ax.set_yticks(range(len(res_ids)))
        ax.set_yticklabels([f'{int(r)}' for r in res_ids], fontsize=9)
        ax.set_xlabel('Interaction freq', fontsize=15)
        pass
        ax.invert_yaxis()
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, '02_top_residues.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('✓ Saved 02_top_residues.png')
    print('Generating interaction type summary...')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (name, data) in zip(axes, all_data.items()):
        net = data['interactions']
        types = ['Hydrophobic', 'Salt bridges', 'Polar']
        counts = [len(net['hydrophobic']), len(net['saltbridge']), len(net['polar'])]
        colors = ['#FFE66D', '#FF6B6B', '#95E1D3']
        ax.bar(types, counts, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Number of pairs', fontsize=15)
        pass
        for i, c in enumerate(counts):
            ax.text(i, c + 1, str(c), ha='center', fontsize=15, fontweight='bold')
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, '03_interaction_types.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('✓ Saved 03_interaction_types.png')
    print(f'\n✓ All outputs saved to {OUTDIR}\n')
else:
    print('ERROR: Install dependencies with: pip install MDAnalysis networkx')