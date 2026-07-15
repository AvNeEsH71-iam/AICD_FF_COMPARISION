"""
Script 03 — Per-Residue Secondary Structure Propensity (all 3 FFs)
===================================================================
Reads:  Amber99SB-ILDN/dssp.dat
        Amber99-DISP/dssp.dat
        Charmm36/dssp.dat

GROMACS dssp.dat format (from gmx do_dssp or gmx dssp):
  Each line = one frame; each column = one residue
  Character codes: H=helix, E=strand, T=turn, S=bend, ~=coil, B=bridge

Run from:  /media/avneesh_singh/LaCie/Avneesh/
Output:    ./output_analysis/03_secondary_structure/
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUTDIR = os.path.join('.', 'output_analysis', '03_secondary_structure')
os.makedirs(OUTDIR, exist_ok=True)
FF_PATHS = {'ILDN': 'Amber99SB-ILDN/dssp.dat', 'DISP': 'Amber99-DISP/dssp.dat', 'CHARMM36m': 'Charmm36/dssp.dat'}
COLORS = {'ILDN': '#E63946', 'DISP': '#457B9D', 'CHARMM36m': '#2A9D8F'}
HELIX = set('GHI')
STRAND = set('EB')
COIL = set('TC S~= ')

def parse_dssp(path):
    """
    Returns numpy array of shape (n_frames, n_residues) with dtype str.
    Handles both xpm-style and raw character output.
    """
    frames = []
    with open(path) as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith(('#', '@', '!')):
                continue
            parts = line.split()
            if not parts:
                continue
            row = ''
            for p in parts:
                try:
                    float(p)
                    continue
                except ValueError:
                    row += p
            if row:
                frames.append(list(row))
    if not frames:
        raise ValueError(f'No data parsed from {path}')
    minlen = min((len(r) for r in frames))
    arr = np.array([r[:minlen] for r in frames])
    return arr

def ss_propensity(arr):
    """Returns per-residue helix, strand, coil fractions."""
    n_frames, n_res = arr.shape
    helix = np.array([(arr[:, i] == 'H').mean() + (arr[:, i] == 'G').mean() + (arr[:, i] == 'I').mean() for i in range(n_res)])
    strand = np.array([(arr[:, i] == 'E').mean() + (arr[:, i] == 'B').mean() for i in range(n_res)])
    coil = 1.0 - helix - strand
    return (helix, strand, coil)
data = {}
for name, path in FF_PATHS.items():
    try:
        arr = parse_dssp(path)
        h, s, c = ss_propensity(arr)
        data[name] = {'arr': arr, 'helix': h, 'strand': s, 'coil': c}
        print(f'{name:12s}  frames={arr.shape[0]}  residues={arr.shape[1]}')
        print(f'             mean helix={h.mean():.3f}  strand={s.mean():.3f}  coil={c.mean():.3f}')
    except Exception as e:
        print(f'Warning: could not parse {path}: {e}')
if not data:
    print('No DSSP data loaded. Check file paths.')
    exit()
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
labels = ['Helix (H/G/I)', 'Strand (E/B)', 'Coil / Turn']
keys = ['helix', 'strand', 'coil']
ymaxs = [1.0, 0.5, 1.0]
for ax, key, label, ymax in zip(axes, keys, labels, ymaxs):
    for name, d in data.items():
        ax.plot(d[key], color=COLORS[name], lw=2, alpha=0.85, label=name)
    ax.set_ylabel(f'{label}\npropensity', fontsize=15)
    ax.set_ylim(0, ymax)
    ax.legend(fontsize=9, loc='upper right')
    ax.axhline(0, color='k', lw=0.5)
axes[-1].set_xlabel('Residue index', fontsize=15)
pass
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'per_residue_ss_propensity.png'), dpi=300)
plt.close()
print('Saved per_residue_ss_propensity.png')
fig, ax = plt.subplots(figsize=(7, 5))
names = list(data.keys())
x = np.arange(len(names))
width = 0.25
helix_means = [data[n]['helix'].mean() for n in names]
strand_means = [data[n]['strand'].mean() for n in names]
coil_means = [data[n]['coil'].mean() for n in names]
b1 = ax.bar(x - width, helix_means, width, label='Helix', color='#E63946', edgecolor='k', lw=0.7)
b2 = ax.bar(x, strand_means, width, label='Strand', color='#457B9D', edgecolor='k', lw=0.7)
b3 = ax.bar(x + width, coil_means, width, label='Coil', color='#2A9D8F', edgecolor='k', lw=0.7)
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=12)
ax.set_ylabel('Mean fraction', fontsize=15)
pass
ax.legend(fontsize=9)
for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f'{h:.2f}', ha='center', va='bottom', fontsize=15)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'bulk_ss_content.png'), dpi=300)
plt.close()
print('Saved bulk_ss_content.png')
fig, axes = plt.subplots(len(data), 1, figsize=(14, 3.5 * len(data)))
for ax, (name, d) in zip(axes, data.items()):
    arr = d['arr']
    helix_mat = np.isin(arr, list('GHI')).astype(float)
    im = ax.imshow(helix_mat.T, aspect='auto', cmap='Reds', origin='lower', interpolation='nearest', vmin=0, vmax=1)
    ax.set_ylabel('Residue', fontsize=15)
    pass
    plt.colorbar(im, ax=ax, label='Helix (1=yes)', fontsize=15)
axes[-1].set_xlabel('Frame', fontsize=15)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'helix_heatmap_time.png'), dpi=300)
plt.close()
print('Saved helix_heatmap_time.png')
with open(os.path.join(OUTDIR, 'ss_summary.txt'), 'w') as f:
    f.write(f'{'FF':12s}  {'Helix':>8}  {'Strand':>8}  {'Coil':>8}\n')
    f.write('-' * 40 + '\n')
    for name in names:
        f.write(f'{name:12s}  {data[name]['helix'].mean():8.4f}  {data[name]['strand'].mean():8.4f}  {data[name]['coil'].mean():8.4f}\n')
print('Saved ss_summary.txt')
print('\nDone. Outputs in:', OUTDIR)