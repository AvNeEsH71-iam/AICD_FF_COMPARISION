"""
MODULE 4: Secondary Structure Analysis for IDPs
================================================
Reads GROMACS DSSP output from Charmm36/:
  - ss_occupancy.xvg       → secondary structure type fractions vs time
  - secondary_structure.png (existing) — noted
  - plot_secondary_structure.py output (check)

Also reads:
  - secondary_structure.xvg (if present, GROMACS do_dssp output)

Analyses:
  1. Secondary structure content time series + convergence
  2. SS fractional composition (IDP: >80% coil/turn expected)
  3. Residue-level SS heatmap (if per-residue data available)
  4. Transient helix/sheet detection and lifetime analysis
  5. SS content as function of time (rolling) for convergence
  6. Comparison across force fields (placeholder: reads Amber99-DiSP too)

DSSP codes:
  H = α-helix    G = 3₁₀-helix   I = π-helix
  E = β-sheet    B = β-bridge
  T = β-turn     S = bend
  C = coil/random (IDP dominant)

Usage:
    python 04_secondary_structure.py --dir Charmm36/ --output output_analysis/
"""
import argparse
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
warnings.filterwarnings('ignore')
SS_COLORS = {'Coil': '#BDBDBD', 'α-Helix': '#EF5350', '3₁₀-Helix': '#FF8A65', 'π-Helix': '#CE93D8', 'β-Sheet': '#42A5F5', 'β-Bridge': '#90CAF9', 'Turn': '#66BB6A', 'Bend': '#FFEE58', 'Other': '#78909C'}
SS_NAME_MAP = {'coil': 'Coil', 'C': 'Coil', 'helix': 'α-Helix', 'A-Helix': 'α-Helix', 'alpha-helix': 'α-Helix', 'H': 'α-Helix', '3-helix': '3₁₀-Helix', 'G': '3₁₀-Helix', '5-helix': 'π-Helix', 'I': 'π-Helix', 'sheet': 'β-Sheet', 'E': 'β-Sheet', 'b-sheet': 'β-Sheet', 'B-bridge': 'β-Bridge', 'B': 'β-Bridge', 'turn': 'Turn', 'T': 'Turn', 'b-Turn': 'Turn', 'bend': 'Bend', 'S': 'Bend'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelsize': 15, 'axes.titlesize': 15, 'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15, 'figure.dpi': 150, 'axes.facecolor': '#F8F9FA', 'figure.facecolor': 'white'})

def read_xvg(path: str) -> tuple:
    x_data, y_cols, ylabels = ([], [], [])
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if s.startswith('@ s') and 'legend' in s:
                lbl = s.split('"')[1] if '"' in s else s.split()[-1]
                ylabels.append(lbl)
            if s.startswith('#') or s.startswith('@'):
                continue
            parts = s.split()
            if len(parts) >= 2:
                try:
                    vals = [float(v) for v in parts]
                    x_data.append(vals[0])
                    y_cols.append(vals[1:])
                except ValueError:
                    continue
    return (np.array(x_data), np.array(y_cols), ylabels)

def find_xvg(directory, candidates):
    for name in candidates:
        p = os.path.join(directory, name)
        if os.path.exists(p):
            return p
    return None

def normalize_ss_labels(raw_labels: list) -> list:
    """Map raw xvg legend strings to standard SS names."""
    out = []
    for lb in raw_labels:
        lb_lower = lb.strip().lower()
        matched = None
        for key, val in SS_NAME_MAP.items():
            if key.lower() == lb_lower or key.lower() in lb_lower:
                matched = val
                break
        out.append(matched if matched else lb)
    return out

def ss_time_series(t: np.ndarray, ss_matrix: np.ndarray, ss_labels: list, output_dir: str) -> dict:
    """
    Plot secondary structure fractions over time.
    ss_matrix shape: (n_frames, n_ss_types)
    """
    n_ss = ss_matrix.shape[1]
    norm_labels = normalize_ss_labels(ss_labels)
    row_sums = ss_matrix.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)
    ss_pct = ss_matrix / row_sums * 100
    fig, axes = plt.subplots(2, 1, figsize=(13, 9))
    pass
    t_ns = t / 1000
    ax = axes[0]
    bottom = np.zeros(len(t))
    for i, label in enumerate(norm_labels):
        color = SS_COLORS.get(label, '#78909C')
        ax.fill_between(t_ns, bottom, bottom + ss_pct[:, i], alpha=0.8, color=color, label=label)
        bottom += ss_pct[:, i]
    ax.set_xlim(t_ns[0], t_ns[-1])
    ax.set_ylim(0, 100)
    ax.set_xlabel('Time (ns)', fontsize=15)
    ax.set_ylabel('SS Content (%)', fontsize=15)
    pass
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=15)
    ax2 = axes[1]
    win = max(len(t) // 30, 5)
    for i, label in enumerate(norm_labels):
        color = SS_COLORS.get(label, '#78909C')
        if ss_pct[:, i].mean() < 0.5:
            continue
        raw = ss_pct[:, i]
        smooth = pd.Series(raw).rolling(win, center=True).mean().values
        ax2.plot(t_ns, smooth, lw=1.8, color=color, label=f'{label}')
        ax2.fill_between(t_ns, 0, smooth, alpha=0.1, color=color)
    ax2.set_xlabel('Time (ns)', fontsize=15)
    ax2.set_ylabel('SS Content (%)', fontsize=15)
    pass
    ax2.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=15)
    ax2.set_xlim(t_ns[0], t_ns[-1])
    ax2.set_ylim(0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '12_ss_time_series.png'), bbox_inches='tight', dpi=150)
    plt.close()
    mean_fracs = {norm_labels[i]: ss_pct[:, i].mean() for i in range(n_ss)}
    print('  Mean SS content:')
    for k, v in sorted(mean_fracs.items(), key=lambda x: -x[1]):
        if v > 0.1:
            print(f'    {k:15s}: {v:.1f}%')
    return mean_fracs

def ss_composition_plot(mean_fracs: dict, output_dir: str) -> None:
    """Publication-quality SS composition for IDP."""
    fracs = {k: v for k, v in mean_fracs.items() if v > 0.1}
    labels = list(fracs.keys())
    values = list(fracs.values())
    colors = [SS_COLORS.get(lb, '#78909C') for lb in labels]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    pass
    ax = axes[0]
    wedges, texts, autotexts = ax.pie(values, labels=None, colors=colors, autopct=lambda p: f'{p:.1f}%' if p > 2 else '', startangle=90, pctdistance=0.75, wedgeprops=dict(linewidth=0.8, edgecolor='white'))
    for at in autotexts:
        at.set_fontsize(10)
        at.set_fontweight('bold')
    pass
    patches = [mpatches.Patch(color=colors[i], label=f'{labels[i]} ({values[i]:.1f}%)') for i in range(len(labels))]
    ax.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=15)
    ax2 = axes[1]
    x = np.arange(len(labels))
    bars = ax2.bar(x, values, color=colors, edgecolor='white', alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=30, ha='right')
    ax2.set_ylabel('Mean Content (%)', fontsize=15)
    pass
    for bar, v in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f'{v:.1f}%', ha='center', fontsize=15)
    coil_frac = mean_fracs.get('Coil', 0) + mean_fracs.get('Turn', 0) + mean_fracs.get('Bend', 0)
    ax2.text(0.03, 0.97, f'Disordered content\n(Coil+Turn+Bend) = {coil_frac:.1f}%\n{('→ IDP signature (>70%)' if coil_frac > 70 else '→ Moderate disorder')}', transform=ax2.transAxes, va='top', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.9, ec='#2E86AB', linewidth=1.5))
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '13_ss_composition.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  Disordered fraction: {coil_frac:.1f}%')

def transient_structure_analysis(t: np.ndarray, ss_pct: np.ndarray, norm_labels: list, output_dir: str) -> None:
    """
    Detect transient helices/sheets and estimate their lifetimes.
    """
    t_ns = t / 1000
    structured_types = [lb for lb in ['α-Helix', '3₁₀-Helix', 'β-Sheet'] if lb in norm_labels]
    if not structured_types:
        print('  No helix/sheet data for transient analysis.')
        return
    fig, axes = plt.subplots(len(structured_types), 1, figsize=(13, 4 * len(structured_types)), squeeze=False)
    pass
    for i, ss_type in enumerate(structured_types):
        idx = norm_labels.index(ss_type)
        data = ss_pct[:, idx]
        color = SS_COLORS.get(ss_type, '#78909C')
        ax = axes[i, 0]
        threshold = max(2.0, np.percentile(data[data > 0], 25) if data.max() > 0 else 2.0)
        ax.plot(t_ns, data, lw=0.8, color=color, alpha=0.7)
        ax.axhline(threshold, color='black', ls='--', lw=1, label=f'Threshold = {threshold:.1f}%')
        above = data > threshold
        transitions = np.diff(above.astype(int))
        starts = np.where(transitions == 1)[0]
        ends = np.where(transitions == -1)[0]
        if len(starts) and len(ends):
            if ends[0] < starts[0]:
                ends = ends[1:]
            n_events = min(len(starts), len(ends))
            lifetimes_ns = [t_ns[ends[j]] - t_ns[starts[j]] for j in range(n_events)]
            for j in range(n_events):
                ax.axvspan(t_ns[starts[j]], t_ns[ends[j]], alpha=0.25, color=color)
            mean_life = np.mean(lifetimes_ns) if lifetimes_ns else 0
            ax.text(0.97, 0.97, f'Events: {n_events}\nMean lifetime: {mean_life:.2f} ns', transform=ax.transAxes, va='top', ha='right', fontsize=15, bbox=dict(boxstyle='round', fc='white', alpha=0.85))
        ax.set_xlabel('Time (ns)', fontsize=15)
        ax.set_ylabel(f'{ss_type} (%)', fontsize=15)
        pass
        ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '14_transient_structure.png'), bbox_inches='tight', dpi=150)
    plt.close()
    print('  Transient structure analysis saved.')

def ss_convergence(t: np.ndarray, ss_pct: np.ndarray, norm_labels: list, output_dir: str) -> None:
    """Cumulative mean of SS fractions — convergence check."""
    t_ns = t / 1000
    n_ss = ss_pct.shape[1]
    major_idx = [i for i in range(n_ss) if ss_pct[:, i].mean() > 1.0]
    if not major_idx:
        return
    fig, axes = plt.subplots(1, len(major_idx), figsize=(5 * len(major_idx), 5), squeeze=False)
    pass
    for ax_i, ss_i in enumerate(major_idx):
        label = norm_labels[ss_i]
        color = SS_COLORS.get(label, '#78909C')
        data = ss_pct[:, ss_i]
        cum_mean = np.cumsum(data) / np.arange(1, len(data) + 1)
        ax = axes[0, ax_i]
        ax.plot(t_ns, cum_mean, color=color, lw=2.5)
        ax.axhline(cum_mean[-1], color='black', ls='--', lw=1, label=f'Final = {cum_mean[-1]:.1f}%')
        ax.set_xlabel('Time (ns)', fontsize=15)
        ax.set_ylabel(f'{label} (%)', fontsize=15)
        pass
        ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '15_ss_convergence.png'), bbox_inches='tight', dpi=150)
    plt.close()

def multi_ff_comparison_template(output_dir: str) -> None:
    """
    Template for multi-force-field SS comparison.
    You have: Amber99-DiSP, Amber99SB-ILDN, Charmm36, 3_ff
    """
    template_code = '#!/usr/bin/env python3\n"""\nMULTI-FORCE FIELD SECONDARY STRUCTURE COMPARISON\n=================================================\nCompare SS content across: Amber99-DiSP, Amber99SB-ILDN, Charmm36\nRun AFTER generating ss_occupancy.xvg for each force field.\n"""\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport pandas as pd\n\nFF_DIRS = {\n    "Charmm36":       "Charmm36/",\n    "Amber99-DiSP":   "Amber99-DiSP/",\n    "Amber99SB-ILDN": "Amber99SB-ILDN/",\n}\nSS_FILE = "ss_occupancy.xvg"\nSS_TYPES = ["Coil", "α-Helix", "3₁₀-Helix", "β-Sheet", "Turn", "Bend"]\n\ndef read_xvg(path):\n    x_data, y_cols, ylabels = [], [], []\n    with open(path) as fh:\n        for line in fh:\n            s = line.strip()\n            if s.startswith("@ s") and "legend" in s:\n                ylabels.append(s.split(\'"\')[1] if \'"\' in s else s.split()[-1])\n            if s.startswith("#") or s.startswith("@"): continue\n            parts = s.split()\n            if len(parts) >= 2:\n                try:\n                    vals = [float(v) for v in parts]\n                    x_data.append(vals[0]); y_cols.append(vals[1:])\n                except: pass\n    return np.array(x_data), np.array(y_cols), ylabels\n\nresults = {}\nfor ff, fdir in FF_DIRS.items():\n    path = fdir + SS_FILE\n    try:\n        t, y, labels = read_xvg(path)\n        row_sums = y.sum(axis=1, keepdims=True)\n        row_sums[row_sums == 0] = 1\n        y_pct = y / row_sums * 100\n        results[ff] = {"t": t, "y_pct": y_pct, "labels": labels}\n        print(f"  Loaded {ff}: {len(t)} frames")\n    except FileNotFoundError:\n        print(f"  [!] {path} not found")\n\n# Comparison bar plot\nfig, ax = plt.subplots(figsize=(12, 6))\nx = np.arange(len(SS_TYPES))\nwidth = 0.8 / len(results)\nfor i, (ff, data) in enumerate(results.items()):\n    means = [data["y_pct"][:, j].mean() if j < data["y_pct"].shape[1] else 0\n             for j in range(len(SS_TYPES))]\n    ax.bar(x + i * width - 0.4 + width / 2, means, width * 0.9,\n           label=ff, alpha=0.85)\n\nax.set_xticks(x); ax.set_xticklabels(SS_TYPES, rotation=20)\nax.set_ylabel("Mean SS Content (%)")\nax.set_title("Secondary Structure Comparison Across Force Fields")\nax.legend()\nplt.tight_layout()\nplt.savefig("multi_ff_ss_comparison.png", dpi=150, bbox_inches="tight")\nprint("Saved: multi_ff_ss_comparison.png")\n'
    with open(os.path.join(output_dir, 'multi_ff_ss_comparison_TEMPLATE.py'), 'w') as f:
        f.write(template_code)
    print('  Multi-FF comparison template saved.')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', default='Charmm36')
    parser.add_argument('--output', default='output_analysis')
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    print(f'\n{'=' * 60}')
    print(f'  Secondary Structure Analysis (IDP)')
    print(f'{'=' * 60}\n')
    ss_path = find_xvg(args.dir, ['ss_occupancy.xvg', 'secondary_structure.xvg', 'scount.xvg'])
    if not ss_path:
        print('[!] No SS xvg file found. Tried: ss_occupancy.xvg, secondary_structure.xvg, scount.xvg')
        print('    Generate with: gmx do_dssp -f traj_fit.xtc -s topol.tpr -o ss.xpm')
        print('    then: gmx xpm2ps -f ss.xpm -but ss_occupancy.xvg')
        multi_ff_comparison_template(args.output)
        return
    print(f'[1] Loading {ss_path}...')
    t, y, raw_labels = read_xvg(ss_path)
    print(f'    {len(t)} frames | {y.shape[1]} SS types')
    norm_labels = normalize_ss_labels(raw_labels)
    if len(norm_labels) != y.shape[1]:
        defaults = ['Coil', 'α-Helix', '3₁₀-Helix', 'π-Helix', 'β-Sheet', 'β-Bridge', 'Turn', 'Bend']
        norm_labels = defaults[:y.shape[1]]
        print(f'    [!] Labels missing/mismatched — using defaults: {norm_labels}')
    row_sums = y.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)
    ss_pct = y / row_sums * 100
    print('\n[2] SS time series...')
    mean_fracs = ss_time_series(t, y, norm_labels, args.output)
    print('\n[3] SS composition...')
    ss_composition_plot(mean_fracs, args.output)
    print('\n[4] Transient structure detection...')
    transient_structure_analysis(t, ss_pct, norm_labels, args.output)
    print('\n[5] SS convergence...')
    ss_convergence(t, ss_pct, norm_labels, args.output)
    print('\n[6] Multi-FF comparison template...')
    multi_ff_comparison_template(args.output)
    df = pd.DataFrame({'ss_type': list(mean_fracs.keys()), 'mean_pct': list(mean_fracs.values())})
    df.to_csv(os.path.join(args.output, 'ss_summary.csv'), index=False)
    print(f'\n{'=' * 60}')
    print(f'  ✓ SS analysis complete! Output: {args.output}/')
    print(f'{'=' * 60}\n')
if __name__ == '__main__':
    main()