"""
Script 01 — Rg/Ree cross-FF overlay + Flory scaling exponent
=============================================================
Reads:  ../ILDN/rg.xvg, ../ILDN/ree.xvg
        ../Amber99-DISP/rg.xvg, ../Amber99-DISP/ree.xvg
        ../Charmm36/rg.xvg, ../Charmm36/ree.xvg

Run from:  /media/avneesh_singh/LaCie/Avneesh/
Output:    ./output_analysis/01_rg_ree_flory/
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import gaussian_kde
from scipy.optimize import curve_fit
import os

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

BASE = '.'
OUTDIR = os.path.join(BASE, 'output_analysis', '01_rg_ree_flory')
os.makedirs(OUTDIR, exist_ok=True)
FF = {'ILDN': {'rg': 'Amber99SB-ILDN/rg.xvg', 'ree': 'Amber99SB-ILDN/ree.xvg'}, 'DISP': {'rg': 'Amber99-DISP/rg.xvg', 'ree': 'Amber99-DISP/ree.xvg'}, 'CHARMM36m': {'rg': 'Charmm36/rg.xvg', 'ree': 'Charmm36/ree.xvg'}}
COLORS = {'ILDN': '#E63946', 'DISP': '#457B9D', 'CHARMM36m': '#2A9D8F'}
N_RES = 89

def read_xvg(path):
    """Read GROMACS .xvg, return (time_ns, values_nm)."""
    t, v = ([], [])
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            cols = line.split()
            if len(cols) >= 2:
                t.append(float(cols[0]) / 1000.0)
                v.append(float(cols[1]))
    return (np.array(t), np.array(v))

def flory_nu(rg_array, n_res):
    """
    Fit <Rg²>^0.5 = b * N^nu  (single-chain, single N).
    Here we estimate nu by comparing <Rg> to theoretical coil/globule limits.
    For a proper fit you need multiple chain lengths; here we report the
    effective nu = log(Rg/b0) / log(N) with b0 = 0.19 nm (C-alpha bond ~ 0.38/2).
    """
    rg_mean = np.mean(rg_array)
    b0 = 0.19
    nu = np.log(rg_mean / b0) / np.log(n_res)
    return (nu, rg_mean)
data = {}
for name, paths in FF.items():
    t_rg, rg = read_xvg(paths['rg'])
    t_re, re = read_xvg(paths['ree'])
    data[name] = {'rg': rg, 'ree': re, 't_rg': t_rg, 't_re': t_re}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for name, d in data.items():
    c = COLORS[name]
    for ax, key, xlabel in zip(axes, ['rg', 'ree'], ['$R_g$ (nm)', '$R_{ee}$ (nm)']):
        arr = d[key]
        kde = gaussian_kde(arr, bw_method=0.15)
        xs = np.linspace(arr.min() - 0.2, arr.max() + 0.2, 500)
        ax.plot(xs, kde(xs), color=c, lw=2, label=name)
        ax.axvline(np.mean(arr), color=c, lw=1, ls='--', alpha=0.6)
        ax.set_xlabel(xlabel, fontsize=15)
        ax.set_ylabel('Probability density', fontsize=15)
        ax.legend(fontsize=9)
# small frame count note, one line per force field, same size as the legend text
frame_count_text = "  ".join(f"{name}: N={len(d['rg'])} frames" for name, d in data.items())
fig.text(0.5, -0.02, frame_count_text, ha='center', va='top', fontsize=9)
pass
pass
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'rg_ree_overlay.png'), dpi=300, bbox_inches='tight')
plt.close()
print('Saved rg_ree_overlay.png')
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, (name, d) in zip(axes, data.items()):
    rg, re = (d['rg'], d['ree'])
    xmin, xmax = (rg.min() - 0.1, rg.max() + 0.1)
    ymin, ymax = (re.min() - 0.2, re.max() + 0.2)
    xx, yy = np.mgrid[xmin:xmax:200j, ymin:ymax:200j]
    positions = np.vstack([xx.ravel(), yy.ravel()])
    values = np.vstack([rg, re])
    kernel = gaussian_kde(values)
    Z = kernel(positions).reshape(xx.shape)
    Z = np.where(Z > 0, Z, 1e-20)
    G = -np.log(Z / Z.max())
    cf = ax.contourf(xx, yy, G, levels=15, cmap='RdYlBu_r')
    ax.contour(xx, yy, G, levels=15, colors='k', linewidths=0.3, alpha=0.4)
    pass
    ax.set_xlabel('$R_g$ (nm)', fontsize=15)
    plt.colorbar(cf, ax=ax, label='$-\\ln(P/P_{max})$', fontsize=15)
axes[0].set_ylabel('$R_{ee}$ (nm)', fontsize=15)
pass
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'rg_ree_freeenergy_2D.png'), dpi=300, bbox_inches='tight')
plt.close()
print('Saved rg_ree_freeenergy_2D.png')
nus, rg_means, rg_stds = ({}, {}, {})
print('\n── Flory Scaling Results ──────────────────────────────────────')
for name, d in data.items():
    nu, rg_mean = flory_nu(d['rg'], N_RES)
    nus[name] = nu
    rg_means[name] = rg_mean
    rg_stds[name] = np.std(d['rg'])
    print(f'  {name:12s}  <Rg> = {rg_mean:.3f} ± {rg_stds[name]:.3f} nm   ν = {nu:.3f}')
    print(f'             <Ree> = {np.mean(d['ree']):.3f} ± {np.std(d['ree']):.3f} nm')
with open(os.path.join(OUTDIR, 'flory_results.txt'), 'w') as f:
    f.write('FF          <Rg>(nm)   std_Rg   nu_eff   <Ree>(nm)  std_Ree\n')
    for name, d in data.items():
        f.write(f'{name:12s}  {rg_means[name]:.4f}   {rg_stds[name]:.4f}   {nus[name]:.4f}   {np.mean(d['ree']):.4f}   {np.std(d['ree']):.4f}\n')
fig, ax = plt.subplots(figsize=(7, 4))
names = list(nus.keys())
vals = [nus[n] for n in names]
cols = [COLORS[n] for n in names]
bars = ax.bar(names, vals, color=cols, edgecolor='k', linewidth=0.8, width=0.4)
ax.axhline(0.6, color='gray', ls='--', lw=1.5, label='Random coil $\\nu=0.60$')
ax.axhline(0.33, color='black', ls=':', lw=1.5, label='Globule $\\nu=0.33$')
ax.set_ylabel('Effective Flory exponent $\\nu$', fontsize=15)
pass
ax.legend(fontsize=9)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f'{v:.3f}', ha='center', va='bottom', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'flory_exponent.png'), dpi=300)
plt.close()
print('Saved flory_exponent.png')
print('\nDone. All outputs in:', OUTDIR)