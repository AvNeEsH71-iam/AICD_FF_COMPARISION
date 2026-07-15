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
q25, q50, q75 = np.percentile(rg, [25, 50, 75])
print('Quartiles:')
print(q25, q50, q75)
state_names = ['Compact', 'Semi-compact', 'Semi-expanded', 'Expanded']
state_masks = [rg <= q25, (rg > q25) & (rg <= q50), (rg > q50) & (rg <= q75), rg > q75]
files = sorted(glob.glob('crysol_outputs/frame*.int'), key=lambda x: int(x.split('frame')[1].split('.int')[0]))
print('Number of SAXS files:', len(files))
assert len(files) == len(rg)
first = np.loadtxt(files[0], skiprows=1)
q = first[:, 0]
nq = len(q)
avg_I = []
mean_rg_state = []
for mask in state_masks:
    indices = np.where(mask)[0]
    print('Frames in state:', len(indices))
    accumulator = np.zeros(nq)
    for idx in tqdm(indices):
        data = np.loadtxt(files[idx], skiprows=1)
        I = data[:, 1]
        accumulator += I
    I_avg = accumulator / len(indices)
    avg_I.append(I_avg)
    mean_rg_state.append(np.mean(rg[indices]))
colors = ['navy', 'royalblue', 'orange', 'crimson']
fig, ax = plt.subplots(1, 3, figsize=(20, 6))
ax[0].hist(rg, bins=60, density=True, color='lightgray', edgecolor='black')
ax[0].axvline(q25, color='navy', ls='--')
ax[0].axvline(q50, color='black', ls='--')
ax[0].axvline(q75, color='crimson', ls='--')
ax[0].set_xlabel('R$_g$ ($\\AA$)', fontsize=15)
ax[0].set_ylabel('Probability density', fontsize=15)
for I, name, c in zip(avg_I, state_names, colors):
    ax[1].plot(q, I / I[0], lw=3, color=c, label=name)
ax[1].set_yscale('log')
ax[1].set_xlabel('q ($\\AA^{-1}$)', fontsize=15)
ax[1].set_ylabel('I(q)/I(0)', fontsize=15)
ax[1].legend(fontsize=9)
for I, rg_mean, name, c in zip(avg_I, mean_rg_state, state_names, colors):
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
plt.savefig('Figure4_style_Rg_decomposition.png', dpi=600, bbox_inches='tight')
plt.show()