import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

plt.rcParams.update({'font.family': 'Arial', 'font.size': 15, 'axes.linewidth': 1.3, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.major.width': 1.2, 'ytick.major.width': 1.2, 'xtick.minor.visible': True, 'ytick.minor.visible': True, 'legend.frameon': False, 'savefig.dpi': 600})
forcefields = ['ILDN', 'DISP', 'CHARMM36']
colors = {'ILDN': '#1f77b4', 'DISP': '#d62728', 'CHARMM36': '#2ca02c'}

def read_dssp(filename):
    frames = []
    with open(filename) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            frames.append(list(line))
    return np.array(frames)

def residue_propensity(matrix, state):
    return np.mean(matrix == state, axis=0)

def global_population(matrix):
    total = matrix.size
    states = {'~': np.sum(matrix == '~') / total * 100, 'P': np.sum(matrix == 'P') / total * 100, 'S': np.sum(matrix == 'S') / total * 100, 'T': np.sum(matrix == 'T') / total * 100}
    return states
dssp_data = {}
for ff in forcefields:
    file = Path(ff) / 'dssp.dat'
    dssp_data[ff] = read_dssp(file)
n_residues = dssp_data[forcefields[0]].shape[1]
residues = np.arange(1, n_residues + 1)
fig, axes = plt.subplots(2, 2, figsize=(18, 9), constrained_layout=True)
ax = axes[0, 0]
for ff in forcefields:
    ppii = residue_propensity(dssp_data[ff], 'P')
    ax.plot(residues, ppii, lw=2.5, color=colors[ff], label=ff)
pass
ax.set_xlabel('Residue', fontsize=15)
ax.set_ylabel('Probability', fontsize=15)
ax.set_ylim(0, 1)
ax = axes[0, 1]
for ff in forcefields:
    bend = residue_propensity(dssp_data[ff], 'S')
    ax.plot(residues, bend, lw=2.5, color=colors[ff])
pass
ax.set_xlabel('Residue', fontsize=15)
ax.set_ylabel('Probability', fontsize=15)
ax.set_ylim(0, 1)
ax = axes[1, 0]
for ff in forcefields:
    turn = residue_propensity(dssp_data[ff], 'T')
    ax.plot(residues, turn, lw=2.5, color=colors[ff])
pass
ax.set_xlabel('Residue', fontsize=15)
ax.set_ylabel('Probability', fontsize=15)
ax.set_ylim(0, 1)
ax = axes[1, 1]
categories = ['PPII', 'Bend', 'Turn', 'Coil']
bottom = np.zeros(len(forcefields))
state_map = {'PPII': 'P', 'Bend': 'S', 'Turn': 'T', 'Coil': '~'}
state_colors = {'PPII': '#6a3d9a', 'Bend': '#1f78b4', 'Turn': '#ff7f00', 'Coil': '#bdbdbd'}
bar_handles = []
for cat in categories:
    values = []
    for ff in forcefields:
        pop = global_population(dssp_data[ff])
        values.append(pop[state_map[cat]])
    bars = ax.bar(forcefields, values, bottom=bottom, color=state_colors[cat], edgecolor='black', linewidth=0.6, label=cat)
    bar_handles.append(bars[0])
    bottom += values
ax.set_ylabel('Population (%)', fontsize=15)
ax.set_ylim(0, 100)
pass
labels = ['A', 'B', 'C', 'D']
for lab, ax in zip(labels, axes.flatten()):
    ax.text(-0.15, 1.05, lab, transform=ax.transAxes, fontsize=15, fontweight='bold')
line_handles = [plt.Line2D([0], [0], color=colors[ff], lw=3, label=ff) for ff in forcefields]
fig.legend(handles=line_handles, labels=forcefields, loc='center right', bbox_to_anchor=(1.18, 0.75), frameon=False, title='Force Field', fontsize=15, title_fontsize=12)
fig.legend(handles=bar_handles, labels=categories, loc='center right', bbox_to_anchor=(1.18, 0.28), frameon=False, title='Structure Type', fontsize=15, title_fontsize=12)
plt.savefig('SecondaryStructure_Comparison.png', dpi=600, bbox_inches='tight')
plt.savefig('SecondaryStructure_Comparison.pdf', bbox_inches='tight')
plt.show()