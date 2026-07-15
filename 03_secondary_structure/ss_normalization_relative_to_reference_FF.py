"""
Script 14 — Secondary Structure Propensity Normalization
========================================================
Normalize SS elements to ILDN (reference FF from publications).
Normalized_ratio = FF_value / Reference_value
If ratio = 1.0, same result. If > 1.0, FF favors that element more.
"""
import numpy as np
import matplotlib.pyplot as plt
import os

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUTDIR = os.path.join('.', 'output_analysis', '14_ss_normalization')
os.makedirs(OUTDIR, exist_ok=True)
FF_PATHS = {'ILDN': 'Amber99SB-ILDN/dssp.dat', 'DISP': 'Amber99-DISP/dssp.dat', 'CHARMM36m': 'Charmm36/dssp.dat'}
COLORS = {'ILDN': '#E63946', 'DISP': '#457B9D', 'CHARMM36m': '#2A9D8F'}
REFERENCE_FF = 'ILDN'

def parse_dssp(path):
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
    minlen = min((len(r) for r in frames))
    arr = np.array([r[:minlen] for r in frames])
    return arr

def compute_ss_propensities(arr):
    n_frames, n_res = arr.shape
    helix = np.array([((arr[:, i] == 'H') | (arr[:, i] == 'G') | (arr[:, i] == 'I')).sum() for i in range(n_res)]) / n_frames
    strand = np.array([((arr[:, i] == 'E') | (arr[:, i] == 'B')).sum() for i in range(n_res)]) / n_frames
    ppii = np.array([(arr[:, i] == 'P').sum() for i in range(n_res)]) / n_frames
    turn = np.array([((arr[:, i] == 'T') | (arr[:, i] == 'S')).sum() for i in range(n_res)]) / n_frames
    coil = np.array([((arr[:, i] == '~') | (arr[:, i] == '=') | (arr[:, i] == ' ')).sum() for i in range(n_res)]) / n_frames
    return (helix, strand, ppii, turn, coil)
data = {}
for name, path in FF_PATHS.items():
    try:
        arr = parse_dssp(path)
        h, s, p, t, c = compute_ss_propensities(arr)
        data[name] = {'helix': h, 'strand': s, 'ppii': p, 'turn': t, 'coil': c}
        print(f'{name}: frames={arr.shape[0]}, residues={arr.shape[1]}')
    except Exception as e:
        print(f'Error parsing {path}: {e}')
if not data or REFERENCE_FF not in data:
    print('Error: Missing reference FF')
    exit(1)
print(f'\nNORMALIZATION REFERENCE: {REFERENCE_FF}\n')
normalized_data = {}
for ff_name in data.keys():
    normalized_data[ff_name] = {}
    for ss_type in ['helix', 'strand', 'ppii', 'turn', 'coil']:
        ref_val = data[REFERENCE_FF][ss_type]
        ff_val = data[ff_name][ss_type]
        with np.errstate(divide='ignore', invalid='ignore'):
            normalized = np.where(ref_val > 1e-06, ff_val / ref_val, 0)
        normalized_data[ff_name][ss_type] = normalized
        print(f'{ff_name} {ss_type}: mean ratio = {normalized.mean():.4f}')
print('\nGenerating plots...')
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
ss_types = ['helix', 'strand', 'ppii', 'turn', 'coil']
ss_labels = ['Helix (H/G/I)', 'Strand (E/B)', 'PPII (P)', 'Turn (T/S)', 'Coil (~/ =)']
for idx, (ss_type, ss_label) in enumerate(zip(ss_types, ss_labels)):
    ax = axes.flatten()[idx]
    ff_names = list(data.keys())
    mean_props = [data[name][ss_type].mean() for name in ff_names]
    bars = ax.bar(ff_names, mean_props, color=[COLORS[name] for name in ff_names], alpha=0.7, edgecolor='black', linewidth=2)
    ref_val = data[REFERENCE_FF][ss_type].mean()
    ax.axhline(ref_val, color='red', linestyle='--', linewidth=2, label=f'{REFERENCE_FF}', alpha=0.7)
    ax.set_ylabel('Mean Propensity', fontsize=15, fontweight='bold')
    pass
    ax.legend(fontsize=9)
    for bar, val in zip(bars, mean_props):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f'{val:.3f}', ha='center', va='bottom', fontsize=15, fontweight='bold')
axes.flatten()[-1].axis('off')
pass
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, '01_ss_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()
print('✓ Saved 01_ss_comparison.png')
fig, ax = plt.subplots(figsize=(14, 7))
x_pos = np.arange(len(data))
width = 0.15
for ss_idx, (ss_type, ss_label) in enumerate(zip(ss_types, ss_labels)):
    ref_val = data[REFERENCE_FF][ss_type].mean()
    enrichment = []
    for ff_name in data.keys():
        if ff_name == REFERENCE_FF:
            enrichment.append(0)
        else:
            ff_val = data[ff_name][ss_type].mean()
            change_pct = (ff_val - ref_val) / ref_val * 100
            enrichment.append(change_pct)
    offset = (ss_idx - 2) * width
    bars = ax.bar(x_pos + offset, enrichment, width, label=ss_label, alpha=0.8)
ax.axhline(0, color='black', linestyle='-', linewidth=1)
ax.set_xticks(x_pos)
ax.set_xticklabels(list(data.keys()), fontsize=12, fontweight='bold')
ax.set_ylabel('% Change vs Reference', fontsize=15, fontweight='bold')
pass
ax.legend(fontsize=9, ncol=5)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, '02_enrichment.png'), dpi=300, bbox_inches='tight')
plt.close()
print('✓ Saved 02_enrichment.png')
fig, axes = plt.subplots(len(ss_types), 3, figsize=(16, 12))
for ss_idx, (ss_type, ss_label) in enumerate(zip(ss_types, ss_labels)):
    for ff_idx, ff_name in enumerate(list(data.keys())):
        ax = axes[ss_idx, ff_idx]
        normalized = normalized_data[ff_name][ss_type]
        residues = np.arange(len(normalized))
        ax.bar(residues, normalized, color=COLORS[ff_name], alpha=0.7, edgecolor='gray')
        ax.axhline(1.0, color='black', linestyle='-', linewidth=1.5)
        ax.set_ylabel('Ratio', fontsize=15)
        ax.set_ylim(0, max(normalized) * 1.05 if max(normalized) > 0 else 2)
        if ss_idx == 0:
            pass
        if ff_idx == 0:
            ax.set_ylabel(f'{ss_label}\n(Ratio)', fontsize=15, fontweight='bold')
        if ss_idx == len(ss_types) - 1:
            ax.set_xlabel('Residue', fontsize=15)
pass
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, '03_per_residue_ratios.png'), dpi=300, bbox_inches='tight')
plt.close()
print('✓ Saved 03_per_residue_ratios.png')
with open(os.path.join(OUTDIR, 'normalization_report.txt'), 'w') as f:
    f.write('=' * 80 + '\n')
    f.write('SECONDARY STRUCTURE NORMALIZATION REPORT\n')
    f.write('=' * 80 + '\n\n')
    f.write(f'Reference FF: {REFERENCE_FF}\n')
    f.write('Normalized Ratio = FF_propensity / Reference_propensity\n')
    f.write('If ratio=1.0: same result. If >1.0: FF favors element more.\n\n')
    for ss_type in ss_types:
        f.write(f'\n{ss_type.upper()}:\n')
        f.write('-' * 80 + '\n')
        for ff_name in data.keys():
            norm_ratio = normalized_data[ff_name][ss_type].mean() if ff_name != REFERENCE_FF else 1.0
            change_pct = (norm_ratio - 1.0) * 100
            f.write(f'{ff_name:12s}: mean ratio={norm_ratio:.4f}, change={change_pct:+.2f}%\n')
print(f'✓ Saved normalization_report.txt')
print(f'\n✓✓✓ Done. Outputs in: {OUTDIR}\n')