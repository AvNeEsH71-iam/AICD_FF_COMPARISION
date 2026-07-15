import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

plt.rcParams.update({'font.family': 'Arial', 'font.size': 15, 'axes.linewidth': 1.4, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.major.size': 5, 'ytick.major.size': 5, 'legend.frameon': False, 'figure.dpi': 300})
with open('dssp.dat') as f:
    dssp_lines = [line.strip() for line in f if line.strip()]
n_frames = len(dssp_lines)
n_res = len(dssp_lines[0])
print(f'Frames   : {n_frames}')
print(f'Residues : {n_res}')
dssp_classes = {'Alpha_Helices': 'H', 'Beta_Bridges': 'B', 'Beta_Strands': 'E', '3_10_Helices': 'G', 'PI_Helices': 'I', 'Turns': 'T', 'Bends': 'S', 'PP_Helices': 'P', 'Loops': '~'}
residue_prob = {}
for label, code in dssp_classes.items():
    prob = []
    for r in range(n_res):
        count = sum((line[r] == code for line in dssp_lines))
        prob.append(100.0 * count / n_frames)
    residue_prob[label] = np.array(prob)
rg = []
with open('rg.xvg') as f:
    for line in f:
        if line.startswith('#'):
            continue
        if line.startswith('@'):
            continue
        fields = line.split()
        rg.append(float(fields[1]))
rg = np.array(rg)
rg_ang = rg * 10.0
print('Rg range (Å):', rg_ang.min(), rg_ang.max())
n = min(len(rg_ang), n_frames)
rg_ang = rg_ang[:n]
dssp_lines = dssp_lines[:n]
bins = np.arange(9, 25, 1)
bin_centers = 0.5 * (bins[:-1] + bins[1:])
stack_order = ['Loops', 'Bends', 'Turns', 'PP_Helices', 'PI_Helices', '3_10_Helices', 'Beta_Strands', 'Beta_Bridges', 'Alpha_Helices']
composition = defaultdict(list)
for i in range(len(bins) - 1):
    low = bins[i]
    high = bins[i + 1]
    idx = np.where((rg_ang >= low) & (rg_ang < high))[0]
    if len(idx) == 0:
        for cls in stack_order:
            composition[cls].append(0)
        continue
    total_chars = len(idx) * n_res
    for cls in stack_order:
        code = dssp_classes[cls]
        count = 0
        for frame in idx:
            count += dssp_lines[frame].count(code)
        percentage = 100.0 * count / total_chars
        composition[cls].append(percentage)
colors = {'Loops': '#999999', 'Bends': '#E69F00', 'Turns': '#56B4E9', 'PP_Helices': '#009E73', 'PI_Helices': '#F0E442', '3_10_Helices': '#0072B2', 'Beta_Strands': '#D55E00', 'Beta_Bridges': '#CC79A7', 'Alpha_Helices': '#000000'}
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw={'height_ratios': [2.3, 1]}, constrained_layout=True)
residues = np.arange(1, n_res + 1)
for cls in stack_order:
    ax1.plot(residues, residue_prob[cls], lw=2.2, label=cls.replace('_', ' '), color=colors[cls])
ax1.set_xlim(1, n_res)
ax1.set_ylim(0, 100)
ax1.set_ylabel('Secondary Structure Probability (%)', fontsize=15)
ax1.legend(loc='upper right', fontsize=9, ncol=2)
ax1.grid(False)
bottom = np.zeros(len(bin_centers))
for cls in stack_order:
    values = np.array(composition[cls])
    ax2.bar(bin_centers, values, bottom=bottom, width=0.85, color=colors[cls], label=cls.replace('_', ' '))
    bottom += values
ax2.set_xlim(9, 24)
ax2.set_ylim(0, 100)
ax2.set_xlabel('Radius of Gyration (Å)', fontsize=15)
ax2.set_ylabel('Percentage (%)', fontsize=15)
ax2.legend(loc='lower right', fontsize=9, ncol=2)
ax2.grid(False)
pass
plt.savefig('conformational_ensemble_AICD.png', dpi=600, bbox_inches='tight')
plt.savefig('conformational_ensemble_AICD.pdf', bbox_inches='tight')
plt.show()