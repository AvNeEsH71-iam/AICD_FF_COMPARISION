import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

plt.rcParams.update({'font.family': 'Arial', 'font.size': 15, 'axes.linewidth': 1.2, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.major.size': 4, 'ytick.major.size': 4})
with open('dssp.dat') as f:
    dssp_frames = [line.strip() for line in f if line.strip()]
n_frames = len(dssp_frames)
n_res = len(dssp_frames[0])
print(f'Frames: {n_frames}')
print(f'Residues: {n_res}')
dssp_map = {'H': 'Alpha_Helices', 'B': 'Beta_Bridges', 'E': 'Beta_Strands', 'G': '3_10_Helices', 'I': 'PI_Helices', 'P': 'PP_Helices', 'T': 'Turns', 'S': 'Bends', '~': 'Loops'}
states = ['Alpha_Helices', 'Beta_Bridges', 'Beta_Strands', '3_10_Helices', 'PI_Helices', 'PP_Helices', 'Turns', 'Bends', 'Loops']
colors = {'Alpha_Helices': '#1f77b4', 'Beta_Bridges': '#9ecae1', 'Beta_Strands': '#bcbd22', '3_10_Helices': '#ff9896', 'PI_Helices': '#c5b0d5', 'PP_Helices': '#9467bd', 'Turns': '#d62728', 'Bends': '#2ca02c', 'Loops': '#7f7f7f'}
probabilities = {state: np.zeros(n_res) for state in states}
for res in range(n_res):
    chars = [frame[res] for frame in dssp_frames]
    total = len(chars)
    for symbol, state in dssp_map.items():
        probabilities[state][res] = 100.0 * chars.count(symbol) / total
rg = np.loadtxt('rg.xvg', comments=('@', '#'))
rg_values = rg[:, 1] * 10.0
print(f'Rg range: {rg_values.min():.2f} Å - {rg_values.max():.2f} Å')
min_rg = 9
max_rg = 24
bins = np.arange(min_rg, max_rg + 1, 1)
rg_bin_data = {state: np.zeros(len(bins) - 1) for state in states}
for i in range(len(bins) - 1):
    low = bins[i]
    high = bins[i + 1]
    indices = np.where((rg_values >= low) & (rg_values < high))[0]
    if len(indices) == 0:
        continue
    counts = defaultdict(int)
    total_chars = 0
    for idx in indices:
        if idx >= len(dssp_frames):
            continue
        frame = dssp_frames[idx]
        for c in frame:
            state = dssp_map.get(c, 'Loops')
            counts[state] += 1
            total_chars += 1
    if total_chars == 0:
        continue
    for state in states:
        rg_bin_data[state][i] = 100.0 * counts[state] / total_chars
fig = plt.figure(figsize=(11, 8), constrained_layout=True)
gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.15])
ax1 = fig.add_subplot(gs[0])
residue_labels = np.arange(1, n_res + 1)
for state in states:
    ax1.plot(residue_labels, probabilities[state], lw=2, color=colors[state], label=state.replace('_', ' '))
ax1.set_ylim(0, 100)
ax1.set_ylabel('Probability (%)', fontsize=15)
pass
ax1.legend(loc='upper right', fontsize=9, frameon=True)
ax2 = fig.add_subplot(gs[1])
x = np.arange(len(bins) - 1)
bottom = np.zeros(len(x))
stack_order = ['Loops', 'Bends', 'Turns', 'PP_Helices', 'PI_Helices', '3_10_Helices', 'Beta_Strands', 'Beta_Bridges', 'Alpha_Helices']
for state in stack_order:
    ax2.bar(x, rg_bin_data[state], bottom=bottom, width=0.8, color=colors[state], edgecolor='black', linewidth=0.3, label=state.replace('_', ' '))
    bottom += rg_bin_data[state]
ax2.set_ylim(0, 100)
ax2.set_ylabel('Percentage (%)', fontsize=15)
ax2.set_xlabel('Radius of Gyration (Å)', fontsize=15)
ax2.set_xticks(x)
ax2.set_xticklabels([f'{b} Å' for b in bins[:-1]], rotation=45)
ax2.legend(loc='lower right', fontsize=9, frameon=True, title='Secondary Structures')
plt.savefig('Conformational_Ensemble_AICD.png', dpi=600, bbox_inches='tight')
plt.savefig('Conformational_Ensemble_AICD.pdf', bbox_inches='tight')
plt.show()