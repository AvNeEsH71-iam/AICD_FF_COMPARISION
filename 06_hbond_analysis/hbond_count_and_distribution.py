"""
Script 06 — Intra-Protein Hydrogen Bond Analysis
=================================================
Number of H-bonds over time and distribution per FF.
Over-compaction in ILDN is often driven by spurious H-bonds — this
directly shows the mechanism behind Rg differences.

Reads:  .xtc + .tpr via MDAnalysis

Install: pip install MDAnalysis

Run from:  /media/avneesh_singh/LaCie/Avneesh/
Output:    ./output_analysis/06_hbonds/

Alternatively, if MDAnalysis is not available, use GROMACS:
  gmx hbond -f traj_fit.xtc -s md1.tpr -num hbnum.xvg -da no
Then set USE_GROMACS=True and provide hbnum.xvg paths.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import os

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUTDIR = os.path.join('.', 'output_analysis', '06_hbonds')
os.makedirs(OUTDIR, exist_ok=True)
COLORS = {'ILDN': '#E63946', 'DISP': '#457B9D', 'CHARMM36m': '#2A9D8F'}
USE_GROMACS = True
HBOND_XVG = {'ILDN': 'Amber99SB-ILDN/hbnum.xvg', 'DISP': 'Amber99-DISP/hbnum.xvg', 'CHARMM36m': 'Charmm36/hbnum.xvg'}

def read_xvg(path, col=1):
    t, v = ([], [])
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            cols = line.split()
            if len(cols) > col:
                try:
                    t.append(float(cols[0]) / 1000.0)
                    v.append(float(cols[col]))
                except ValueError:
                    pass
    return (np.array(t), np.array(v))
SIM = {'ILDN': {'tpr': 'Amber99SB-ILDN/md1.tpr', 'xtc': 'Amber99SB-ILDN/traj_fit.xtc'}, 'DISP': {'tpr': 'Amber99-DISP/md1.tpr', 'xtc': 'Amber99-DISP/traj_fit.xtc'}, 'CHARMM36m': {'tpr': 'Charmm36/md1.tpr', 'xtc': 'Charmm36/traj_fit.xtc'}}

def compute_hbonds_mda(tpr, xtc, stride=10):
    import MDAnalysis as mda
    from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
    u = mda.Universe(tpr, xtc)
    hba = HydrogenBondAnalysis(u, donors_sel='protein and name N', acceptors_sel='protein and name O', d_a_cutoff=3.5, d_h_a_angle_cutoff=150)
    hba.run(step=stride)
    counts = np.array([len(hba.results.hbonds[hba.results.hbonds[:, 0] == ts]) for ts in np.unique(hba.results.hbonds[:, 0])])
    return counts
hb_data = {}
if USE_GROMACS:
    for name, path in HBOND_XVG.items():
        if os.path.exists(path):
            t, hb = read_xvg(path)
            hb_data[name] = {'t': t, 'hb': hb}
            print(f'{name:12s}  <H-bonds> = {hb.mean():.2f} ± {hb.std():.2f}')
        else:
            print(f'Warning: {path} not found. Run gmx hbond first (see instructions above).')
else:
    try:
        import MDAnalysis
        for name, paths in SIM.items():
            print(f'Computing H-bonds: {name} ...')
            hb = compute_hbonds_mda(paths['tpr'], paths['xtc'])
            hb_data[name] = {'t': np.arange(len(hb)), 'hb': hb}
            print(f'  {name}: <H-bonds> = {hb.mean():.2f}')
    except ImportError:
        print('MDAnalysis not found. Use USE_GROMACS=True and pre-compute hbnum.xvg')
if not hb_data:
    print('No H-bond data loaded. See instructions above.')
    exit()
fig, axes = plt.subplots(len(hb_data), 1, figsize=(12, 3 * len(hb_data)), sharex=False)
if len(hb_data) == 1:
    axes = [axes]
for ax, (name, d) in zip(axes, hb_data.items()):
    ax.plot(d['t'], d['hb'], color=COLORS[name], lw=0.5, alpha=0.6)
    w = max(1, len(d['hb']) // 200)
    rm = np.convolve(d['hb'], np.ones(w) / w, mode='valid')
    t_rm = d['t'][w // 2:w // 2 + len(rm)]
    ax.plot(t_rm, rm, color=COLORS[name], lw=2, label=f'Rolling mean (w={w})')
    ax.set_ylabel('N H-bonds', fontsize=15)
    pass
    ax.legend(fontsize=9)
axes[-1].set_xlabel('Time (ns)', fontsize=15)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'hbond_timeseries.png'), dpi=300)
plt.close()
print('Saved hbond_timeseries.png')
fig, ax = plt.subplots(figsize=(8, 5))
for name, d in hb_data.items():
    hb = d['hb']
    ax.hist(hb, bins=30, density=True, alpha=0.4, color=COLORS[name], label=name)
    kde = gaussian_kde(hb, bw_method=0.2)
    xs = np.linspace(hb.min() - 1, hb.max() + 1, 300)
    ax.plot(xs, kde(xs), color=COLORS[name], lw=2.5)
    ax.axvline(hb.mean(), color=COLORS[name], ls='--', lw=1.5, label=f'{name} mean={hb.mean():.1f}')
ax.set_xlabel('Number of intra-protein H-bonds', fontsize=15)
ax.set_ylabel('Probability density', fontsize=15)
pass
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'hbond_distribution.png'), dpi=300)
plt.close()
print('Saved hbond_distribution.png')
fig, ax = plt.subplots(figsize=(6, 5))
names = list(hb_data.keys())
means = [hb_data[n]['hb'].mean() for n in names]
stds = [hb_data[n]['hb'].std() for n in names]
colors = [COLORS[n] for n in names]
bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors, edgecolor='k', lw=0.8, width=0.4)
ax.set_ylabel('Mean intra-protein H-bonds', fontsize=15)
pass
for bar, m in zip(bars, means):
    ax.text(bar.get_x() + bar.get_width() / 2, m + 0.3, f'{m:.1f}', ha='center', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'hbond_summary.png'), dpi=300)
plt.close()
print('Saved hbond_summary.png')
with open(os.path.join(OUTDIR, 'hbond_summary.txt'), 'w') as f:
    f.write('FF            mean_Hbonds   std\n')
    for name in names:
        f.write(f'{name:12s}  {hb_data[name]['hb'].mean():.3f}         {hb_data[name]['hb'].std():.3f}\n')
print('\nKey insight: If ILDN has significantly MORE H-bonds than DISP')
print('→ confirms over-compaction mechanism in ILDN for IDPs.')
print('\nDone. Outputs in:', OUTDIR)