import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from pathlib import Path

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

plt.rcParams.update({'font.family': 'Arial', 'font.size': 15, 'axes.linewidth': 1.4, 'xtick.major.width': 1.2, 'ytick.major.width': 1.2, 'xtick.direction': 'in', 'ytick.direction': 'in', 'legend.frameon': False})
colors = {'ILDN': '#1f77b4', 'DISP': '#d62728', 'CHARMM': '#2ca02c'}

def read_xvg(filename):
    data = []
    with open(filename) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            parts = line.split()
            if len(parts) >= 2:
                data.append(float(parts[1]))
    return np.array(data)

def plot_distribution(ax, datasets, title, xlabel):
    for name, values in datasets.items():
        kde = gaussian_kde(values)
        x = np.linspace(values.min() - 0.1, values.max() + 0.1, 1000)
        y = kde(x)
        ax.plot(x, y, lw=2.5, color=colors[name], label=f'{name}')
        ax.fill_between(x, y, alpha=0.25, color=colors[name])
        mean = values.mean()
        ax.axvline(mean, ls='--', lw=1.5, color=colors[name])
    pass
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel('Probability Density', fontsize=15)
    ax.legend(fontsize=9)
forcefields = ['ILDN', 'DISP', 'CHARMM']
rg_data = {}
ree_data = {}
for ff in forcefields:
    rg_data[ff] = read_xvg(Path(ff) / 'rg.xvg')
    ree_data[ff] = read_xvg(Path(ff) / 'ree.xvg')
fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
plot_distribution(axes[0], rg_data, 'Radius of Gyration Distribution', '$R_g$ (nm)')
plot_distribution(axes[1], ree_data, 'End-to-End Distance Distribution', '$R_{ee}$ (nm)')
axes[0].text(-0.12, 1.05, 'A', transform=axes[0].transAxes, fontsize=15, fontweight='bold')
axes[1].text(-0.12, 1.05, 'B', transform=axes[1].transAxes, fontsize=15, fontweight='bold')
plt.savefig('Rg_Ree_Distributions_Publication.png', dpi=600, bbox_inches='tight')
plt.savefig('Rg_Ree_Distributions_Publication.pdf', bbox_inches='tight')
plt.show()