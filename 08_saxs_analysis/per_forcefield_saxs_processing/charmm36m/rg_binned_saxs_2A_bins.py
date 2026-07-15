import numpy as np
import matplotlib.pyplot as plt
import glob
from tqdm import tqdm

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

rg_all = []
with open('rg.xvg') as f:
    for line in f:
        if line.startswith('@') or line.startswith('#'):
            continue
        cols = line.split()
        if len(cols) >= 2:
            rg_all.append(float(cols[1]))
rg_all = np.array(rg_all)
rg_all *= 10.0
print('Total Rg values:', len(rg_all))
rg = rg_all[::10]
print('Rg values used for SAXS:', len(rg))
bin_edges = np.arange(10, 32, 2)
state_names = [f'{bin_edges[i]}-{bin_edges[i + 1]} Å' for i in range(len(bin_edges) - 1)]
state_masks = [(rg > bin_edges[i]) & (rg <= bin_edges[i + 1]) for i in range(len(bin_edges) - 1)]
files = sorted(glob.glob('crysol_outputs/frame*.int'), key=lambda x: int(x.split('frame')[1].split('.int')[0]))
print('Number of SAXS files:', len(files))
assert len(files) == len(rg)
first = np.loadtxt(files[0], skiprows=1)
q = first[:, 0]
nq = len(q)
avg_I = []
mean_rg_state = []
colors = plt.cm.viridis(np.linspace(0, 1, len(state_masks)))
for mask, name in zip(state_masks, state_names):
    indices = np.where(mask)[0]
    print(f'{name} → Frames in state:', len(indices))
    accumulator = np.zeros(nq)
    if len(indices) == 0:
        avg_I.append(np.zeros(nq))
        mean_rg_state.append(np.nan)
        continue
    for idx in tqdm(indices):
        data = np.loadtxt(files[idx], skiprows=1)
        I = data[:, 1]
        accumulator += I
    I_avg = accumulator / len(indices)
    avg_I.append(I_avg)
    mean_rg_state.append(np.mean(rg[indices]))
fig, ax = plt.subplots(1, 3, figsize=(20, 6))
ax[0].hist(rg, bins=60, density=True, color='lightgray', edgecolor='black')
for edge in bin_edges:
    ax[0].axvline(edge, color='black', ls='--', alpha=0.4)
ax[0].set_xlabel('R$_g$ ($\\AA$)', fontsize=15)
ax[0].set_ylabel('Probability density', fontsize=15)
for I, name, c in zip(avg_I, state_names, colors):
    if np.all(I == 0):
        continue
    ax[1].plot(q, I / I[0], lw=3, color=c, label=name)
ax[1].set_yscale('log')
ax[1].set_xlabel('q ($\\AA^{-1}$)', fontsize=15)
ax[1].set_ylabel('I(q)/I(0)', fontsize=15)
ax[1].legend(fontsize=9)
for I, rg_mean, name, c in zip(avg_I, mean_rg_state, state_names, colors):
    if np.all(I == 0) or np.isnan(rg_mean):
        continue
    x = q * rg_mean
    y = x ** 2 * (I / I[0])
    ax[2].plot(x, y, lw=3, color=c, label=name)
ax[2].set_xlabel('qR$_g$', fontsize=15)
ax[2].set_ylabel('(qR$_g$)$^2$ I(q)/I(0)', fontsize=15)
for a in ax:
    a.tick_params(labelsize=13, fontsize=15)
ax[0].text(-0.12, 1.02, 'A', transform=ax[0].transAxes, fontsize=15, fontweight='bold')
ax[1].text(-0.12, 1.02, 'B', transform=ax[1].transAxes, fontsize=15, fontweight='bold')
ax[2].text(-0.12, 1.02, 'C', transform=ax[2].transAxes, fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('Figure4_Rg_bin_decomposition_10to30A.png', dpi=600, bbox_inches='tight')
plt.show()