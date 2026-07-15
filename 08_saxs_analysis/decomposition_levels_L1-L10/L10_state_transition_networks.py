"""
Level 10 — State-Transition Network
=====================================
Defines conformational states from Rg (compact/intermediate/expanded)
and builds a Markov-like transition matrix T_ij from the MD trajectory.

Extracts:
  • Transition probability matrix
  • Mean residence times per state
  • Self-transition (recrossing) probability
  • Kinetic network diagram with node size ∝ population,
    edge width ∝ transition probability
  • Cross-FF kinetic comparison

Optional: SS-augmented 6-state network
  (compact-helix, compact-coil, inter-helix, inter-coil, expand-helix, expand-coil)

All outputs → saxs_results/
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import networkx as nx
from scipy.stats import gaussian_kde
import os
OUT = 'saxs_results'
os.makedirs(OUT, exist_ok=True)
FF_CONFIG = {'CHARMM36m': {'rg_file': 'charmm36m/rg.xvg', 'ss_file': 'charmm36m/ss_fraction.xvg', 'color': '#e41a1c'}, 'Amber99SB-ILDN': {'rg_file': 'amber99sb_ildn/rg.xvg', 'ss_file': 'amber99sb_ildn/ss_fraction.xvg', 'color': '#377eb8'}, 'Amber99SB-DISP': {'rg_file': 'amber99sb_disp/rg.xvg', 'ss_file': 'amber99sb_disp/ss_fraction.xvg', 'color': '#4daf4a'}}
STRIDE = 10
HELIX_THRESH = 0.15
STATE_COLORS_3 = {'Compact': '#2166ac', 'Intermediate': '#f4a582', 'Expanded': '#d6604d'}
STATE_COLORS_6 = {'C-Helix': '#08519c', 'C-Coil': '#6baed6', 'I-Helix': '#e6550d', 'I-Coil': '#fdae6b', 'E-Helix': '#a50f15', 'E-Coil': '#fb6a4a'}

def read_xvg_col(path, col=1, stride=1):
    vals = []
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            c = line.split()
            if len(c) > col:
                vals.append(float(c[col]))
    return np.array(vals)[::stride] * 10.0

def parse_ss_helix(path, stride=1):
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            c = line.split()
            if len(c) >= 2:
                rows.append(float(c[1]))
    return np.array(rows)[::stride]

def assign_3_states(rg):
    mu, sigma = (rg.mean(), rg.std())
    states = np.full(len(rg), 1, dtype=int)
    states[rg < mu - sigma] = 0
    states[rg > mu + sigma] = 2
    return (states, ['Compact', 'Intermediate', 'Expanded'])

def assign_6_states(rg, helix):
    s3, labels3 = assign_3_states(rg)
    states = np.zeros(len(rg), dtype=int)
    for fi in range(len(rg)):
        base = s3[fi] * 2
        helix_flag = 1 if helix[fi] > HELIX_THRESH else 0
        states[fi] = base + (0 if helix_flag else 1)
    labels6 = ['C-Helix', 'C-Coil', 'I-Helix', 'I-Coil', 'E-Helix', 'E-Coil']
    return (states, labels6)

def build_transition_matrix(state_seq, n_states):
    """Build row-normalised transition matrix from consecutive frame pairs."""
    T = np.zeros((n_states, n_states))
    for i in range(len(state_seq) - 1):
        T[state_seq[i], state_seq[i + 1]] += 1
    row_sums = T.sum(axis=1, keepdims=True)
    T = np.where(row_sums > 0, T / row_sums, 0.0)
    return T

def residence_times(state_seq, n_states):
    """Mean residence time (in frames × stride) per state."""
    res = {i: [] for i in range(n_states)}
    if len(state_seq) == 0:
        return {i: 0.0 for i in range(n_states)}
    current = state_seq[0]
    run = 1
    for s in state_seq[1:]:
        if s == current:
            run += 1
        else:
            res[current].append(run)
            current = s
            run = 1
    res[current].append(run)
    return {i: np.mean(res[i]) * STRIDE if res[i] else 0.0 for i in range(n_states)}

def draw_network(T, labels, colors, pops, ax, title='', min_edge=0.01):
    """Draw kinetic network using networkx + matplotlib."""
    n = len(labels)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(n):
            if i != j and T[i, j] > min_edge:
                G.add_edge(i, j, weight=T[i, j])
    pos = nx.circular_layout(G)
    node_sizes = [pops[i] * 5000 + 300 for i in range(n)]
    node_colors = [colors[labels[i]] for i in range(n)]
    edges = G.edges(data=True)
    edge_widths = [d['weight'] * 12 for _, _, d in edges]
    edge_colors = [colors[labels[u]] for u, _, _ in G.edges(data=True)]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes, node_color=node_colors, alpha=0.9, edgecolors='black', linewidths=1.2)
    nx.draw_networkx_labels(G, pos, ax=ax, labels={i: f'{labels[i]}\n{pops[i] * 100:.1f}%' for i in range(n)}, font_size=8, font_weight='bold')
    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths, edge_color=edge_colors, arrows=True, arrowsize=18, alpha=0.75, connectionstyle='arc3,rad=0.15')
    edge_labels = {(u, v): f'{d['weight']:.2f}' for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax, font_size=6.5, alpha=0.85)
    pass
    ax.axis('off')
ff_names = list(FF_CONFIG.keys())
panel_labels = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
all_res = {}
for ff_name, cfg in FF_CONFIG.items():
    print(f'\n{'=' * 50}\n  {ff_name}\n{'=' * 50}')
    rg = read_xvg_col(cfg['rg_file'], stride=STRIDE)
    helix = parse_ss_helix(cfg['ss_file'], stride=STRIDE)
    N = min(len(rg), len(helix))
    rg = rg[:N]
    helix = helix[:N]
    s3, lbl3 = assign_3_states(rg)
    T3 = build_transition_matrix(s3, 3)
    res3 = residence_times(s3, 3)
    pop3 = np.array([np.sum(s3 == i) / N for i in range(3)])
    s6, lbl6 = assign_6_states(rg, helix)
    T6 = build_transition_matrix(s6, 6)
    res6 = residence_times(s6, 6)
    pop6 = np.array([np.sum(s6 == i) / N for i in range(6)])
    all_res[ff_name] = {'s3': s3, 'T3': T3, 'res3': res3, 'pop3': pop3, 'lbl3': lbl3, 's6': s6, 'T6': T6, 'res6': res6, 'pop6': pop6, 'lbl6': lbl6, 'color': cfg['color']}
    print('  3-state T:')
    print(np.round(T3, 3))
    print('  Residence times (frames):', {lbl3[i]: f'{res3[i]:.1f}' for i in range(3)})
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    pass
    ax = axes[0, 0]
    im = ax.imshow(T3, vmin=0, vmax=1, cmap='Blues', aspect='auto')
    plt.colorbar(im, ax=ax, label='T_ij', fontsize=15)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(lbl3, fontsize=9)
    ax.set_yticklabels(lbl3, fontsize=9)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{T3[i, j]:.3f}', ha='center', va='center', fontsize=15, fontweight='bold', color='white' if T3[i, j] > 0.6 else 'black')
    pass
    ax.set_xlabel('To state', fontsize=15)
    ax.set_ylabel('From state', fontsize=15)
    ax = axes[0, 1]
    draw_network(T3, lbl3, STATE_COLORS_3, pop3, ax, title='3-state kinetic network')
    ax = axes[0, 2]
    res_vals = [res3[i] for i in range(3)]
    bars = ax.bar(lbl3, res_vals, color=[STATE_COLORS_3[l] for l in lbl3], edgecolor='black', lw=0.9, width=0.55)
    for bar, v in zip(bars, res_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f'{v:.1f}', ha='center', va='bottom', fontsize=15, fontweight='bold')
    ax.set_ylabel('Mean residence (frames × stride)', fontsize=15)
    pass
    ax.tick_params(labelsize=9, fontsize=15)
    ax = axes[1, 0]
    im2 = ax.imshow(T6, vmin=0, vmax=1, cmap='YlOrRd', aspect='auto')
    plt.colorbar(im2, ax=ax, label='T_ij', fontsize=15)
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(lbl6, fontsize=7.5, rotation=30)
    ax.set_yticklabels(lbl6, fontsize=7.5)
    for i in range(6):
        for j in range(6):
            if T6[i, j] > 0.01:
                ax.text(j, i, f'{T6[i, j]:.2f}', ha='center', va='center', fontsize=15, color='white' if T6[i, j] > 0.6 else 'black')
    pass
    ax = axes[1, 1]
    draw_network(T6, lbl6, STATE_COLORS_6, pop6, ax, title='6-state kinetic network (Rg × SS)', min_edge=0.03)
    ax = axes[1, 2]
    bars2 = ax.bar(lbl6, pop6 * 100, color=[STATE_COLORS_6[l] for l in lbl6], edgecolor='black', lw=0.9, width=0.6)
    for bar, v in zip(bars2, pop6 * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f'{v:.1f}%', ha='center', va='bottom', fontsize=15, fontweight='bold')
    ax.set_ylabel('Population (%)', fontsize=15)
    pass
    ax.tick_params(labelsize=8, fontsize=15)
    ax.set_xticklabels(lbl6, rotation=20)
    for i, ax in enumerate(axes.flat):
        ax.text(-0.12, 1.04, panel_labels[i], transform=ax.transAxes, fontsize=15, fontweight='bold')
    plt.tight_layout()
    out = os.path.join(OUT, f'L10_transition_network_{ff_name.replace(' ', '_')}.png')
    fig.savefig(out, dpi=600, bbox_inches='tight')
    print(f'  Saved: {out}')
    plt.close(fig)
fig_cross, axes_c = plt.subplots(1, len(ff_names), figsize=(6 * len(ff_names), 5))
pass
for ci, ff_name in enumerate(ff_names):
    R = all_res[ff_name]
    ax = axes_c[ci]
    im = ax.imshow(R['T3'], vmin=0, vmax=1, cmap='Blues', aspect='auto')
    plt.colorbar(im, ax=ax, label='T_ij', shrink=0.8, fontsize=15)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(R['lbl3'], fontsize=9)
    ax.set_yticklabels(R['lbl3'], fontsize=9)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{R['T3'][i, j]:.3f}', ha='center', va='center', fontsize=15, color='white' if R['T3'][i, j] > 0.6 else 'black')
    pass
    ax.set_xlabel('To state', fontsize=15)
    ax.set_ylabel('From state', fontsize=15)
    ax.text(-0.12, 1.04, panel_labels[ci], transform=ax.transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
out_cross = os.path.join(OUT, 'L10_cross_FF_transition_matrices.png')
fig_cross.savefig(out_cross, dpi=600, bbox_inches='tight')
print(f'Saved: {out_cross}')
plt.close(fig_cross)
import csv

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

for ff_name in ff_names:
    R = all_res[ff_name]
    tag = ff_name.replace(' ', '_')
    with open(os.path.join(OUT, f'L10_T3_{tag}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['From/To'] + R['lbl3'])
        for i, row in enumerate(R['T3']):
            w.writerow([R['lbl3'][i]] + [f'{v:.4f}' for v in row])
print('\nLevel 10 complete.')