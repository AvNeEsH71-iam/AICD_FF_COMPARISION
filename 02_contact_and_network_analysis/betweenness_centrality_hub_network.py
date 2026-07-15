"""
Script 13 — Betweenness Centrality Network Analysis (Fig. 4 style)
===================================================================
Analyzes which residues act as hubs in the interaction network.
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
    print('MDAnalysis not found')
try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False
    print('networkx not found')
OUTDIR = os.path.join('.', 'output_analysis', '13_centrality_networks')
os.makedirs(OUTDIR, exist_ok=True)
SIM = {'ILDN': {'gro': 'Amber99SB-ILDN/protein_only.gro', 'xtc': 'Amber99SB-ILDN/traj_fit_protein.xtc'}, 'DISP': {'gro': 'Amber99-DISP/protein_only.gro', 'xtc': 'Amber99-DISP/traj_fit_protein.xtc'}, 'CHARMM36m': {'gro': 'Charmm36/protein_only.gro', 'xtc': 'Charmm36/traj_fit_protein.xtc'}}
COLORS = {'ILDN': '#E63946', 'DISP': '#457B9D', 'CHARMM36m': '#2A9D8F'}
STRIDE = 50
CONTACT_CUTOFF = 4.5
ACIDIC = {'ASP', 'GLU'}
BASIC = {'ARG', 'LYS', 'HIS'}
HYDROPHOBIC = {'ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP', 'PRO'}

def compute_centrality_network(gro, xtc, stride=50, cutoff=4.5):
    u = mda.Universe(gro, xtc)
    protein = u.select_atoms('protein')
    n_residues = len(protein.residues)
    contact_matrix = np.zeros((n_residues, n_residues), dtype=float)
    print(f'  Processing frames...')
    frame_count = 0
    for ts in u.trajectory[::stride]:
        ca = u.select_atoms('protein and name CA')
        if len(ca) != n_residues:
            continue
        pos = ca.positions
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((diff ** 2).sum(axis=-1))
        contact_matrix += (dist < cutoff).astype(float)
        frame_count += 1
    contact_matrix /= frame_count
    G = nx.Graph()
    for i, residue in enumerate(protein.residues):
        G.add_node(i, resid=residue.resid, resname=residue.resname)
    for i in range(n_residues):
        for j in range(i + 1, n_residues):
            if contact_matrix[i, j] > 0.1:
                G.add_edge(i, j, weight=contact_matrix[i, j])
    betweenness = nx.betweenness_centrality(G, weight='weight')
    degree_centrality = nx.degree_centrality(G)
    closeness = nx.closeness_centrality(G, distance='weight')
    return (G, contact_matrix, betweenness, degree_centrality, closeness, protein)
if HAS_MDA and HAS_NX:
    print('Computing centrality networks...\n')
    networks_data = {}
    for name, paths in SIM.items():
        print(f'{name}:')
        if not os.path.exists(paths['gro']) or not os.path.exists(paths['xtc']):
            print(f'  WARNING: Files not found.')
            continue
        G, contact_mat, betweenness, degree, closeness, protein = compute_centrality_network(paths['gro'], paths['xtc'], STRIDE, CONTACT_CUTOFF)
        networks_data[name] = {'G': G, 'contact_matrix': contact_mat, 'betweenness': betweenness, 'degree': degree, 'closeness': closeness, 'protein': protein, 'n_residues': len(protein.residues)}
        print(f'  Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}')
    print('\nGenerating network visualization...')
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.flatten()
    for idx, (name, data) in enumerate(list(networks_data.items()) + [('', None)]):
        if idx >= 4:
            break
        ax = axes[idx]
        if data is None:
            ax.axis('off')
            continue
        G = data['G']
        betweenness = data['betweenness']
        protein = data['protein']
        pos = nx.spring_layout(G, k=0.8, iterations=100, seed=42, weight='weight')
        node_colors = [betweenness[node] for node in G.nodes()]
        node_sizes = [betweenness[node] * 5000 for node in G.nodes()]
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        max_weight = max(weights) if weights else 1
        edge_widths = [2 * w / max_weight for w in weights]
        nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.3, ax=ax)
        nodes = nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, cmap='RdYlBu_r', vmin=0, vmax=max(betweenness.values()), alpha=0.8, ax=ax)
        labels = {node: f'{G.nodes[node]['resid']}' for node in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels, font_size=7, ax=ax)
        pass
        ax.axis('off')
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, '01_betweenness_networks.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('✓ Saved 01_betweenness_networks.png')
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for idx, (name, data) in enumerate(networks_data.items()):
        ax = axes[idx]
        betweenness = data['betweenness']
        degree = data['degree']
        closeness = data['closeness']
        residue_ids = list(range(len(betweenness)))
        ax.plot(residue_ids, list(betweenness.values()), 'o-', color=COLORS[name], label='Betweenness', linewidth=2, markersize=4, alpha=0.7)
        ax.plot(residue_ids, list(degree.values()), 's--', color='orange', label='Degree', linewidth=2, markersize=4, alpha=0.7)
        ax.set_xlabel('Residue Index', fontsize=15)
        ax.set_ylabel('Centrality Score', fontsize=15)
        pass
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, '02_centrality_distribution.png'), dpi=300)
    plt.close()
    print('✓ Saved 02_centrality_distribution.png')
    print(f'\n✓✓✓ Done. Outputs in: {OUTDIR}')
else:
    print('Missing dependencies')