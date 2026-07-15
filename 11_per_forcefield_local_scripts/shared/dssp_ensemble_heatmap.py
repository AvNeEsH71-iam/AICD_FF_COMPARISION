import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

with open('dssp.dat') as f:
    lines = [line.strip() for line in f if line.strip()]
n_frames = len(lines)
n_res = len(lines[0])
mapping = {'~': 0, 'P': 1, 'S': 2, 'T': 3, 'G': 4}
labels = ['Coil', 'PPII', 'Bend', 'Turn', '3-10 Helix']
matrix = np.zeros((n_res, n_frames))
for t, line in enumerate(lines):
    for r, char in enumerate(line):
        matrix[r, t] = mapping.get(char, 0)
all_chars = ''.join(lines)
counts = Counter(all_chars)
percentages = []
for state in ['~', 'P', 'S', 'T', 'G']:
    percentages.append(100 * counts[state] / len(all_chars))
data = np.loadtxt('ss_occupancy.xvg', comments=('@', '#'))
time = data[:, 0]
states = data[:, 1:]
fig = plt.figure(figsize=(12, 10))
ax1 = plt.subplot(311)
im = ax1.imshow(matrix, aspect='auto', origin='lower')
ax1.set_ylabel('Residue', fontsize=15)
pass
cbar = plt.colorbar(im, ax=ax1)
cbar.set_ticks(range(len(labels)))
cbar.set_ticklabels(labels)
ax2 = plt.subplot(312)
ax2.bar(labels, percentages)
ax2.set_ylabel('Percentage (%)', fontsize=15)
pass
ax3 = plt.subplot(313)
for i in range(states.shape[1]):
    ax3.plot(time, states[:, i], label=f'State {i + 1}')
ax3.set_xlabel('Frame', fontsize=15)
ax3.set_ylabel('Residues', fontsize=15)
pass
ax3.legend(fontsize=9)
plt.tight_layout()
plt.savefig('conformational_ensemble.png', dpi=600)
plt.show()