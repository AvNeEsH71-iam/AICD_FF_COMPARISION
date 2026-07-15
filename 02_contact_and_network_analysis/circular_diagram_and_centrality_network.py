"""
02_circular_and_network_analysis.py
-------------------------------------
For EACH force field this script produces two complementary views of the
same residue-residue contact data (so the two network-style figures you
attached, Fig.4-style centrality network + Fig.5-style circular contact
map, are now generated for Amber99SB-ILDN / Amber99-DISP / CHARMM36m
instead of WT/mutant):

  (A) CIRCULAR INTERACTION DIAGRAM  ("contact_circle_<FF>.png")
      Residues 1-35 placed evenly around a circle in sequence order.
      A curved chord is drawn between residue i and j whenever their
      contact occupancy exceeds OCCUPANCY_THRESHOLD. Chord colour encodes
      occupancy (0-1, colormap matches your reference figure: viridis).

  (B) RESIDUE INTERACTION NETWORK  ("contact_network_<FF>.png")
      A graph where nodes = residues, edges = contacts above threshold.
      Node colour/size encode BETWEENNESS CENTRALITY (computed on the
      weighted contact graph, edge weight = -log(occupancy), so frequent
      contacts behave like "short" connections -- this is the standard
      way residue-interaction-network centrality is computed). Node
      layout uses the actual time-averaged Ca backbone geometry projected
      into 2D (via PCA), so the diagram's shape reflects the real fold,
      exactly like your reference figure.

A combined overlay plot comparing all 3 FFs side-by-side is also produced
for both diagram types.

USAGE
-----
Edit FORCE_FIELDS (same as script 01 -- if you already ran script 01 and
its .npz contact-matrix caches exist in hotspot_output/, this script will
reuse them automatically and skip re-reading the trajectories).

Run:  python 02_circular_and_network_analysis.py
Outputs go to ./network_output/
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import networkx as nx
import contact_utils as cu

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

FORCE_FIELDS = {'Amber99SB-ILDN': {'topology': '/media/avneesh_singh/LaCie/Avneesh/Amber99SB-ILDN/protein_only.gro', 'trajectory': '/media/avneesh_singh/LaCie/Avneesh/Amber99SB-ILDN/traj_fit.xtc'}, 'Amber99-DISP': {'topology': '/media/avneesh_singh/LaCie/Avneesh/Amber99-DISP/protein_only.gro', 'trajectory': '/media/avneesh_singh/LaCie/Avneesh/Amber99-DISP/traj_fit.xtc'}, 'CHARMM36m': {'topology': '/media/avneesh_singh/LaCie/Avneesh/Charmm36/protein_only.gro', 'trajectory': '/media/avneesh_singh/LaCie/Avneesh/Charmm36/traj_fit.xtc'}}
CUTOFF = 8.0
SELECTION = 'protein and name CA'
EXCLUDE_NEIGHBORS = 2
OCCUPANCY_THRESHOLD = 0.1
HOTSPOT_CACHE_DIR = 'hotspot_output'
OUTDIR = 'network_output'
os.makedirs(OUTDIR, exist_ok=True)

def get_contact_matrix(label, cfg):
    """Returns occ, resids, resnames, avg_positions for a force field,
    using a cached .npz if available (from this script or script 01),
    otherwise computing fresh from the trajectory."""
    cache_path = os.path.join(HOTSPOT_CACHE_DIR, f'{label.replace(' ', '_')}_contact_matrix.npz')
    local_cache = os.path.join(OUTDIR, f'{label.replace(' ', '_')}_contact_matrix.npz')
    for path in (cache_path, local_cache):
        if os.path.exists(path):
            print(f'[{label}] reusing cached matrix from {path}')
            cached = cu.load_matrix(path)
            if 'resnames' in cached and 'avg_positions' in cached:
                return (cached['occ'], cached['resids'], cached['resnames'], cached['avg_positions'])
            else:
                print(f'[{label}] cache at {path} is missing resnames/avg_positions (made with an older version of the script) -- recomputing from trajectory.')
                break
    print(f'[{label}] reading trajectory: {cfg['trajectory']}')
    u = cu.load_universe(cfg['topology'], cfg['trajectory'])
    occ, resids, resnames, n_frames, avg_positions = cu.compute_ca_contact_matrix(u, selection=SELECTION, cutoff=CUTOFF)
    print(f'[{label}] analysed {n_frames} frames, {occ.shape[0]} residues')
    cu.save_matrix(local_cache, occ, resids, resnames=resnames, avg_positions=avg_positions)
    return (occ, resids, resnames, avg_positions)

def get_2d_layout(avg_positions):
    """Project the time-averaged Ca coordinates onto their first 2
    principal components, so the network node layout reflects the real
    molecular shape rather than an arbitrary force-directed layout."""
    coords = avg_positions.copy()
    coords -= coords.mean(axis=0)
    _, _, vt = np.linalg.svd(coords, full_matrices=False)
    proj = coords @ vt[:2].T
    return proj

def build_graph(occ, resids, threshold=OCCUPANCY_THRESHOLD, exclude_neighbors=EXCLUDE_NEIGHBORS):
    n = occ.shape[0]
    G = nx.Graph()
    for i, rid in enumerate(resids):
        G.add_node(i, resid=int(rid))
    for i in range(n):
        for j in range(i + 1, n):
            if abs(i - j) <= exclude_neighbors:
                continue
            if occ[i, j] >= threshold:
                w = -np.log(max(occ[i, j], 1e-06))
                G.add_edge(i, j, occupancy=occ[i, j], weight=w)
    return G

def plot_network(G, layout, resids, title, outpath):
    bc = nx.betweenness_centrality(G, weight='weight', normalized=True)
    bc_vals = np.array([bc[n] for n in G.nodes()])
    bc_norm = bc_vals / bc_vals.max() if bc_vals.max() > 0 else bc_vals
    pos = {n: layout[n] for n in G.nodes()}
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for u_, v_, data in G.edges(data=True):
        x = [pos[u_][0], pos[v_][0]]
        y = [pos[u_][1], pos[v_][1]]
        ax.plot(x, y, color='gray', alpha=0.35, linewidth=0.7, zorder=1)
    cmap = plt.cm.coolwarm
    sizes = 150 + 700 * bc_norm
    sc = ax.scatter(layout[:, 0], layout[:, 1], c=bc_norm, cmap=cmap, s=sizes, edgecolors='black', linewidths=0.6, zorder=2)
    for i, rid in enumerate(resids):
        ax.annotate(str(rid), (layout[i, 0], layout[i, 1]), ha='center', va='center', fontsize=15, zorder=3)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.8)
    cbar.set_label('Normalized betweenness centrality')
    pass
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)
    return bc

def plot_circular(occ, resids, resnames, title, outpath, threshold=OCCUPANCY_THRESHOLD, exclude_neighbors=EXCLUDE_NEIGHBORS):
    n = len(resids)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    angles = np.pi / 2 - angles
    xs = np.cos(angles)
    ys = np.sin(angles)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(xs, ys, s=60, color='0.85', edgecolors='black', zorder=3)
    for i, rid in enumerate(resids):
        label = f'{resnames[i]}{rid}'
        lx, ly = (xs[i] * 1.13, ys[i] * 1.13)
        rot = np.degrees(angles[i])
        ha = 'left' if -90 < rot < 90 else 'right'
        rot = rot if ha == 'left' else rot + 180
        ax.text(lx, ly, label, ha=ha, va='center', fontsize=15, rotation=rot, rotation_mode='anchor')
    cmap = plt.cm.viridis
    norm = mcolors.Normalize(vmin=0, vmax=1)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if abs(i - j) <= exclude_neighbors:
                continue
            if occ[i, j] >= threshold:
                edges.append((i, j, occ[i, j]))
    edges.sort(key=lambda e: e[2])
    for i, j, val in edges:
        p0 = np.array([xs[i], ys[i]])
        p1 = np.array([xs[j], ys[j]])
        mid = (p0 + p1) / 2 * 0.15
        t = np.linspace(0, 1, 50)
        curve = (1 - t)[:, None] ** 2 * p0 + 2 * (1 - t)[:, None] * t[:, None] * mid + t[:, None] ** 2 * p1
        ax.plot(curve[:, 0], curve[:, 1], color=cmap(norm(val)), linewidth=1.0, alpha=0.8, zorder=2)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, ax=ax, shrink=0.8)
    cbar.set_label('Contact occupancy')
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect('equal')
    ax.axis('off')
    pass
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)
all_bc = {}
all_occ = {}
all_resids = {}
for label, cfg in FORCE_FIELDS.items():
    safe = label.replace(' ', '_')
    occ, resids, resnames, avg_positions = get_contact_matrix(label, cfg)
    layout = get_2d_layout(avg_positions)
    G = build_graph(occ, resids, threshold=OCCUPANCY_THRESHOLD, exclude_neighbors=EXCLUDE_NEIGHBORS)
    bc = plot_network(G, layout, resids, title=f'Residue interaction network - {label}', outpath=os.path.join(OUTDIR, f'contact_network_{safe}.png'))
    plot_circular(occ, resids, resnames, title=f'Circular contact map - {label}', outpath=os.path.join(OUTDIR, f'contact_circle_{safe}.png'))
    all_bc[label] = bc
    all_occ[label] = occ
    all_resids[label] = resids
    print(f'[{label}] network + circular diagrams saved.')
print(f'\nAll figures written to ./{OUTDIR}/')
fig, axes = plt.subplots(1, len(FORCE_FIELDS), figsize=(6 * len(FORCE_FIELDS), 6))
for ax, (label, cfg) in zip(axes, FORCE_FIELDS.items()):
    safe = label.replace(' ', '_')
    img = plt.imread(os.path.join(OUTDIR, f'contact_network_{safe}.png'))
    ax.imshow(img)
    ax.axis('off')
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, 'contact_network_ALL_comparison.png'), dpi=200)
plt.close(fig)
fig, axes = plt.subplots(1, len(FORCE_FIELDS), figsize=(6 * len(FORCE_FIELDS), 6))
for ax, (label, cfg) in zip(axes, FORCE_FIELDS.items()):
    safe = label.replace(' ', '_')
    img = plt.imread(os.path.join(OUTDIR, f'contact_circle_{safe}.png'))
    ax.imshow(img)
    ax.axis('off')
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, 'contact_circle_ALL_comparison.png'), dpi=200)
plt.close(fig)
print('Saved side-by-side comparison panels.')