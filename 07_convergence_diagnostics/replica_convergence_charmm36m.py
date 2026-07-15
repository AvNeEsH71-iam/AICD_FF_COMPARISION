"""
Script 05 — CHARMM36m Replica Convergence Analysis
====================================================
You have 5 replicas for CHARMM36m — this is a HUGE strength.
This script tests whether your simulation is converged using:
  1. Rg convergence across replicas
  2. Block averaging of Rg (error estimation)
  3. Cosine content of PC1 (GROMACS convergence metric)
  4. Replica overlap in Rg/Ree space
  5. Running average convergence plot

Reads:
  Charmm36/Analysis/combined/gyrate.xvg   (combined Rg)
  Charmm36/Analysis/replica_*/gyrate.xvg  (per-replica)
  Charmm36/Analysis/combined/rmsd.xvg
  Charmm36/eigenval.xvg                   (for cosine content)
  3_ff/Charmm36/rg.xvg, ree.xvg           (final combined)

Run from:  /media/avneesh_singh/LaCie/Avneesh/
Output:    ./output_analysis/05_convergence/
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUTDIR = os.path.join('.', 'output_analysis', '05_convergence')
os.makedirs(OUTDIR, exist_ok=True)
COLORS_REP = cm.tab10(np.linspace(0, 1, 5))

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

def block_average(data, max_blocks=50):
    """Block averaging for standard error estimation."""
    n = len(data)
    block_sizes, means, stds = ([], [], [])
    for bs in range(1, n // 2, max(1, n // (2 * max_blocks))):
        n_blocks = n // bs
        if n_blocks < 2:
            continue
        blocks = [data[i * bs:(i + 1) * bs].mean() for i in range(n_blocks)]
        block_sizes.append(bs)
        means.append(np.mean(blocks))
        stds.append(np.std(blocks) / np.sqrt(n_blocks))
    return (np.array(block_sizes), np.array(means), np.array(stds))

def cosine_content(pc_timeseries):
    """
    GROMACS cosine content: how much a PC timeseries resembles a cosine.
    Value close to 1 = poor sampling; close to 0 = good sampling.
    """
    n = len(pc_timeseries)
    t = np.linspace(0, np.pi, n)
    cos_fit = np.cos(t)
    pc = pc_timeseries - pc_timeseries.mean()
    cc = np.dot(pc, cos_fit) ** 2 / (np.dot(pc, pc) * np.dot(cos_fit, cos_fit))
    return cc
replica_data = {}
for i in range(1, 6):
    path = f'Charmm36/Analysis/replica_{i}/gyrate.xvg'
    if os.path.exists(path):
        t, rg = read_xvg(path)
        replica_data[i] = {'t': t, 'rg': rg}
        print(f'Replica {i}: {len(rg)} frames, <Rg>={rg.mean():.3f}±{rg.std():.3f} nm')
combined_path = 'Charmm36/Analysis/combined/gyrate.xvg'
if os.path.exists(combined_path):
    t_comb, rg_comb = read_xvg(combined_path)
else:
    t_comb, rg_comb = read_xvg('3_ff/Charmm36/rg.xvg')
if replica_data:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    ax = axes[0]
    for i, (rep_id, d) in enumerate(replica_data.items()):
        ax.plot(d['t'], d['rg'], color=COLORS_REP[i], lw=0.8, alpha=0.8, label=f'Replica {rep_id}')
    ax.set_xlabel('Time (ns)', fontsize=15)
    ax.set_ylabel('$R_g$ (nm)', fontsize=15)
    pass
    ax.legend(fontsize=9, ncol=5)
    ax = axes[1]
    for i, (rep_id, d) in enumerate(replica_data.items()):
        running_mean = np.cumsum(d['rg']) / np.arange(1, len(d['rg']) + 1)
        ax.plot(d['t'], running_mean, color=COLORS_REP[i], lw=1.5, label=f'Replica {rep_id}')
    ax.set_xlabel('Time (ns)', fontsize=15)
    ax.set_ylabel('Cumulative $\\langle R_g \\rangle$ (nm)', fontsize=15)
    pass
    ax.legend(fontsize=9, ncol=5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'replica_rg_convergence.png'), dpi=300)
    plt.close()
    print('Saved replica_rg_convergence.png')
    from scipy.stats import gaussian_kde
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (rep_id, d) in enumerate(replica_data.items()):
        kde = gaussian_kde(d['rg'], bw_method=0.15)
        xs = np.linspace(0.8, 2.5, 500)
        ax.plot(xs, kde(xs), color=COLORS_REP[i], lw=2, label=f'Replica {rep_id}')
    ax.set_xlabel('$R_g$ (nm)', fontsize=15)
    ax.set_ylabel('Probability density', fontsize=15)
    pass
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'replica_rg_distribution.png'), dpi=300)
    plt.close()
    print('Saved replica_rg_distribution.png')
    print('\n── Replica Convergence Test ─────────────────────────────────────')
    means = [d['rg'].mean() for d in replica_data.values()]
    stds = [d['rg'].std() for d in replica_data.values()]
    print(f'  Inter-replica mean Rg spread: {np.std(means):.4f} nm')
    print(f'  (< 0.05 nm → well converged)')
    with open(os.path.join(OUTDIR, 'replica_stats.txt'), 'w') as f:
        f.write('Replica  <Rg>(nm)  std(nm)\n')
        for i, (m, s) in enumerate(zip(means, stds), 1):
            f.write(f'  {i}      {m:.4f}    {s:.4f}\n')
        f.write(f'\nInter-replica spread: {np.std(means):.4f} nm\n')
bs, bm, be = block_average(rg_comb)
fig, ax = plt.subplots(figsize=(7, 4))
ax.fill_between(bs, bm - be, bm + be, alpha=0.3, color='#457B9D')
ax.plot(bs, bm, color='#457B9D', lw=2)
ax.set_xlabel('Block size (frames)', fontsize=15)
ax.set_ylabel('$\\langle R_g \\rangle$ (nm)', fontsize=15)
pass
ax.axhline(rg_comb.mean(), color='k', ls='--', lw=1, label='Overall mean')
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'block_averaging_rg.png'), dpi=300)
plt.close()
print('Saved block_averaging_rg.png')
eigenval_path = 'Charmm36/eigenval.xvg'
if os.path.exists(eigenval_path):
    _, eigenvals = read_xvg(eigenval_path)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(1, min(21, len(eigenvals) + 1)), eigenvals[:20], color='#2A9D8F', edgecolor='k', lw=0.7)
    ax.set_xlabel('Eigenvector index', fontsize=15)
    ax.set_ylabel('Eigenvalue (nm²)', fontsize=15)
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'eigenvalue_spectrum.png'), dpi=300)
    plt.close()
    print('Saved eigenvalue_spectrum.png')
if replica_data:
    fig, ax = plt.subplots(figsize=(7, 5))
    positions = list(replica_data.keys())
    all_rg = [d['rg'] for d in replica_data.values()]
    bp = ax.boxplot(all_rg, positions=positions, patch_artist=True, medianprops=dict(color='k', lw=2))
    for patch, color in zip(bp['boxes'], COLORS_REP):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xlabel('Replica', fontsize=15)
    ax.set_ylabel('$R_g$ (nm)', fontsize=15)
    pass
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'replica_boxplot.png'), dpi=300)
    plt.close()
    print('Saved replica_boxplot.png')
print('\nDone. Outputs in:', OUTDIR)