"""
Script 10 — Molecular Interaction Network (Residue-Residue Interactions)
==========================================================================
Analyzes salt bridges, hydrogen bonds, and hydrophobic contacts between
residues to build an interaction network graph.

Reads:  .gro (topology) + .xtc (trajectory) for each FF
        Uses MDAnalysis

Install: pip install MDAnalysis networkx

Run from:  /media/avneesh_singh/LaCie/Avneesh/
Output:    ./output_analysis/10_interaction_network/
"""
import numpy as np
import matplotlib.pyplot as plt
import os
from collections import defaultdict

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

try:
    import MDAnalysis as mda
    HAS_MDA = True
except ImportError:
    HAS_MDA = False
    print('MDAnalysis not found. Install with: pip install MDAnalysis')
try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False
    print('networkx not found. Install with: pip install networkx')
OUTDIR = os.path.join('.', 'output_analysis', '10_interaction_network')
os.makedirs(OUTDIR, exist_ok=True)
SIM = {'ILDN': {'gro': 'Amber99SB-ILDN/protein_only.gro', 'xtc': 'Amber99SB-ILDN/traj_fit_protein.xtc'}, 'DISP': {'gro': 'Amber99-DISP/protein_only.gro', 'xtc': 'Amber99-DISP/traj_fit_protein.xtc'}, 'CHARMM36m': {'gro': 'Charmm36/protein_only.gro', 'xtc': 'Charmm36/traj_fit_protein.xtc'}}
COLORS = {'ILDN': '#E63946', 'DISP': '#457B9D', 'CHARMM36m': '#2A9D8F'}
STRIDE = 50
CONTACT_CUTOFF = 4.5
ACIDIC = {'ASP', 'GLU'}
BASIC = {'ARG', 'LYS', 'HIS'}
HYDROPHOBIC = {'ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP', 'PRO'}

def compute_interaction_network(gro, xtc, stride=50):
    """Compute residue-residue interaction network."""
    u = mda.Universe(gro, xtc)
    protein = u.select_atoms('protein')
    n_residues = len(protein.residues)
    interactions = {'total': defaultdict(float), 'hydrophobic': defaultdict(float), 'saltbridge': defaultdict(float), 'polar': defaultdict(float)}
    frame_count = 0
    print(f'  Analyzing {len(u.trajectory[::stride])} frames...')
    for ts in u.trajectory[::stride]:
        ca = u.select_atoms('protein and name CA')
        pos = ca.positions
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((diff ** 2).sum(axis=-1))
        contact_mask = (dist < CONTACT_CUTOFF) & (np.arange(n_residues)[:, None] < np.arange(n_residues)[None, :])
        contact_pairs = np.argwhere(contact_mask)
        for i, j in contact_pairs:
            res_i = protein.residues[i]
            res_j = protein.residues[j]
            resname_i = res_i.resname
            resname_j = res_j.resname
            pair_key = (res_i.resid, res_j.resid)
            if resname_i in HYDROPHOBIC and resname_j in HYDROPHOBIC:
                interactions['hydrophobic'][pair_key] += 1.0
            elif resname_i in ACIDIC and resname_j in BASIC or (resname_i in BASIC and resname_j in ACIDIC):
                interactions['saltbridge'][pair_key] += 1.0
            else:
                interactions['polar'][pair_key] += 1.0
            interactions['total'][pair_key] += 1.0
        frame_count += 1
    for itype in interactions:
        for pair in interactions[itype]:
            interactions[itype][pair] /= frame_count
    return (interactions, n_residues)
if HAS_MDA:
    print('Computing interaction networks...')
    networks = {}
    n_res_dict = {}
    for name, paths in SIM.items():
        print(f'\n{name}:')
        if not os.path.exists(paths['gro']) or not os.path.exists(paths['xtc']):
            print(f'  WARNING: Files not found. Skipping.')
            continue
        networks[name], n_res = compute_interaction_network(paths['gro'], paths['xtc'], STRIDE)
        n_res_dict[name] = n_res
        total_int = networks[name]['total']
        print(f'  Total interactions: {len(total_int)}')
        print(f'  Mean interaction frequency: {np.mean(list(total_int.values())):.3f}')
        print(f'  Hydrophobic: {len(networks[name]['hydrophobic'])}, Salt bridges: {len(networks[name]['saltbridge'])}, Polar: {len(networks[name]['polar'])}')
    if HAS_NX:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        for ax, (name, net) in zip(axes, networks.items()):
            G = nx.Graph()
            for i in range(n_res_dict[name]):
                G.add_node(i)
            total_int = net['total']
            sorted_pairs = sorted(total_int.items(), key=lambda x: x[1], reverse=True)[:30]
            for (res_i, res_j), freq in sorted_pairs:
                G.add_edge(res_i, res_j, weight=freq)
            pos = nx.spring_layout(G, k=0.5, iterations=50)
            node_sizes = [G.degree(n) * 100 for n in G.nodes()]
            edges = G.edges()
            weights = [G[u][v]['weight'] for u, v in edges]
            max_weight = max(weights) if weights else 1
            edge_widths = [3 * w / max_weight for w in weights]
            nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=COLORS[name], alpha=0.7, ax=ax)
            nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.5, ax=ax)
            nx.draw_networkx_labels(G, pos, font_size=7, ax=ax)
            pass
            ax.axis('off')
        pass
        plt.tight_layout()
        plt.savefig(os.path.join(OUTDIR, 'interaction_networks.png'), dpi=300)
        plt.close()
        print('\n✓ Saved interaction_networks.png')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (name, net) in zip(axes, networks.items()):
        types = ['hydrophobic', 'saltbridge', 'polar']
        counts = [len(net[t]) for t in types]
        ax.bar(types, counts, color=[COLORS[name], 'orange', 'cyan'], alpha=0.7, edgecolor='black')
        ax.set_ylabel('Number of residue pairs', fontsize=15)
        pass
        for i, c in enumerate(counts):
            ax.text(i, c + 2, str(c), ha='center', fontsize=15, fontweight='bold')
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'interaction_type_distribution.png'), dpi=300)
    plt.close()
    print('✓ Saved interaction_type_distribution.png')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (name, net) in zip(axes, networks.items()):
        total_int = net['total']
        res_freq = defaultdict(float)
        for (res_i, res_j), freq in total_int.items():
            res_freq[res_i] += freq
            res_freq[res_j] += freq
        top_residues = sorted(res_freq.items(), key=lambda x: x[1], reverse=True)[:20]
        res_ids, freqs = zip(*top_residues)
        ax.barh(range(len(res_ids)), freqs, color=COLORS[name], alpha=0.7, edgecolor='black')
        ax.set_yticks(range(len(res_ids)))
        ax.set_yticklabels([f'Res {r}' for r in res_ids], fontsize=9)
        ax.set_xlabel('Total interaction frequency', fontsize=15)
        pass
        ax.invert_yaxis()
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'top_residues_interaction.png'), dpi=300)
    plt.close()
    print('✓ Saved top_residues_interaction.png')
    for name, net in networks.items():
        outfile = os.path.join(OUTDIR, f'interactions_{name}.txt')
        with open(outfile, 'w') as f:
            f.write(f'Interaction Network for {name}\n')
            f.write('=' * 60 + '\n\n')
            f.write('Top 50 interactions (by frequency):\n')
            f.write('-' * 60 + '\n')
            total_int = net['total']
            sorted_pairs = sorted(total_int.items(), key=lambda x: x[1], reverse=True)[:50]
            for (res_i, res_j), freq in sorted_pairs:
                f.write(f'Res {res_i:3d} - Res {res_j:3d}: {freq:6.2f}\n')
            f.write(f'\n\nTotal unique pairs: {len(total_int)}\n')
            f.write(f'Hydrophobic pairs: {len(net['hydrophobic'])}\n')
            f.write(f'Salt bridges: {len(net['saltbridge'])}\n')
            f.write(f'Polar contacts: {len(net['polar'])}\n')
        print(f'✓ Saved interactions_{name}.txt')
else:
    print('Skipping interaction network — install MDAnalysis and networkx first.')
print(f'\nDone. All outputs saved to: {OUTDIR}')