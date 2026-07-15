"""
Level 1 — Rg-Based Ensemble Decomposition
States: Compact (Rg < μ-σ), Intermediate (μ-σ ≤ Rg ≤ μ+σ), Expanded (Rg > μ+σ)

Panels:
  A — Rg histogram coloured by state
  B — SAXS I(q)/I(0) per state
  C — Kratky per state
  D — Population bar chart
  E — Mean Re per state
  F — Mean asphericity per state (from Rg proxy; gyration tensor in L3)
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import glob
from tqdm import tqdm
import os

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUT = 'saxs_results'
os.makedirs(OUT, exist_ok=True)
FF_CONFIG = {'CHARMM36m': {'rg_file': 'charmm36m/rg.xvg', 're_file': 'charmm36m/re.xvg', 'saxs_dir': 'charmm36m/crysol_outputs', 'color': '#e41a1c'}, 'Amber99SB-ILDN': {'rg_file': 'amber99sb_ildn/rg.xvg', 're_file': 'amber99sb_ildn/re.xvg', 'saxs_dir': 'amber99sb_ildn/crysol_outputs', 'color': '#377eb8'}, 'Amber99SB-DISP': {'rg_file': 'amber99sb_disp/rg.xvg', 're_file': 'amber99sb_disp/re.xvg', 'saxs_dir': 'amber99sb_disp/crysol_outputs', 'color': '#4daf4a'}}
STRIDE = 10
STATE_COLORS = {'Compact': '#2166ac', 'Intermediate': '#f4a582', 'Expanded': '#d6604d'}

def read_xvg(path, col=1, stride=1):
    vals = []
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            c = line.split()
            if len(c) > col:
                vals.append(float(c[col]))
    arr = np.array(vals) * 10.0
    return arr[::stride]

def load_saxs(saxs_dir, stride=1):
    files = sorted(glob.glob(os.path.join(saxs_dir, 'frame*.int')), key=lambda x: int(x.split('frame')[1].split('.int')[0]))
    return files[::stride]

def avg_saxs(files, nq):
    acc = np.zeros(nq)
    for f in tqdm(files, leave=False):
        d = np.loadtxt(f, skiprows=1)
        acc += d[:, 1]
    I = acc / len(files)
    return I / I[0]
n_ff = len(FF_CONFIG)
fig = plt.figure(figsize=(20, 12))
gs = fig.add_gridspec(3, n_ff * 2, hspace=0.45, wspace=0.38)
for col_ff, (ff_name, cfg) in enumerate(FF_CONFIG.items()):
    rg = read_xvg(cfg['rg_file'], stride=STRIDE)
    mu, sigma = (rg.mean(), rg.std())
    masks = {'Compact': rg < mu - sigma, 'Intermediate': (rg >= mu - sigma) & (rg <= mu + sigma), 'Expanded': rg > mu + sigma}
    pops = {s: m.sum() / len(rg) * 100 for s, m in masks.items()}
    all_files = load_saxs(cfg['saxs_dir'])
    q = np.loadtxt(all_files[0], skiprows=1)[:, 0]
    nq = len(q)
    state_I = {}
    for state, mask in masks.items():
        idx = np.where(mask)[0]
        if len(idx) == 0:
            state_I[state] = np.zeros(nq)
            continue
        files_s = [all_files[i] for i in idx]
        state_I[state] = avg_saxs(files_s, nq)
    re_path = cfg.get('re_file')
    if re_path and os.path.exists(re_path):
        re = read_xvg(re_path, stride=STRIDE)
        has_re = True
    else:
        re = rg * 2.0
        has_re = False
    ax_A = fig.add_subplot(gs[0, col_ff * 2])
    for state, mask in masks.items():
        ax_A.hist(rg[mask], bins=40, density=True, color=STATE_COLORS[state], alpha=0.75, label=state, edgecolor='white', linewidth=0.4)
    ax_A.axvline(mu - sigma, color='gray', ls=':', lw=1.2)
    ax_A.axvline(mu + sigma, color='gray', ls=':', lw=1.2)
    ax_A.axvline(mu, color='black', ls='--', lw=1.5, label=f'μ={mu:.1f} Å')
    ax_A.set_xlabel('$R_g$ (Å)', fontsize=15)
    ax_A.set_ylabel('Density', fontsize=15)
    pass
    ax_A.legend(fontsize=9, framealpha=0.7)
    ax_A.tick_params(labelsize=9, fontsize=15)
    ax_B = fig.add_subplot(gs[0, col_ff * 2 + 1])
    for state, I in state_I.items():
        ax_B.semilogy(q, I, color=STATE_COLORS[state], lw=2.2, label=state)
    ax_B.set_xlabel('q (Å$^{-1}$)', fontsize=15)
    ax_B.set_ylabel('I(q)/I(0)', fontsize=15)
    pass
    ax_B.legend(fontsize=9)
    ax_B.tick_params(labelsize=9, fontsize=15)
    ax_C = fig.add_subplot(gs[1, col_ff * 2])
    rg_means = {s: rg[masks[s]].mean() if masks[s].sum() > 0 else mu for s in masks}
    for state, I in state_I.items():
        x = q * rg_means[state]
        y = x ** 2 * I
        ax_C.plot(x, y, color=STATE_COLORS[state], lw=2.2, label=state)
    ax_C.set_xlabel('$qR_g$', fontsize=15)
    ax_C.set_ylabel('$(qR_g)^2 I/I_0$', fontsize=15)
    pass
    ax_C.legend(fontsize=9)
    ax_C.tick_params(labelsize=9, fontsize=15)
    ax_D = fig.add_subplot(gs[1, col_ff * 2 + 1])
    states = list(pops.keys())
    vals = [pops[s] for s in states]
    bars = ax_D.bar(states, vals, color=[STATE_COLORS[s] for s in states], edgecolor='black', linewidth=0.8)
    for bar, v in zip(bars, vals):
        ax_D.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f'{v:.1f}%', ha='center', va='bottom', fontsize=15, fontweight='bold')
    ax_D.set_ylabel('Population (%)', fontsize=15)
    pass
    ax_D.set_ylim(0, max(vals) * 1.18)
    ax_D.tick_params(labelsize=9, fontsize=15)
    ax_D.set_xticklabels(states, rotation=15)
    ax_E = fig.add_subplot(gs[2, col_ff * 2])
    re_means = []
    re_stds = []
    for state, mask in masks.items():
        re_means.append(re[mask].mean() if mask.sum() > 0 else 0)
        re_stds.append(re[mask].std() if mask.sum() > 0 else 0)
    bars2 = ax_E.bar(states, re_means, yerr=re_stds, capsize=4, color=[STATE_COLORS[s] for s in states], edgecolor='black', linewidth=0.8)
    lbl = '$\\langle R_e \\rangle$ (Å)' + ('' if has_re else ' [proxy]')
    ax_E.set_ylabel(lbl, fontsize=15)
    pass
    ax_E.tick_params(labelsize=9, fontsize=15)
    ax_E.set_xticklabels(states, rotation=15)
    ax_F = fig.add_subplot(gs[2, col_ff * 2 + 1])
    rg_stds_s = [rg[masks[s]].std() if masks[s].sum() > 0 else 0 for s in states]
    ax_F.bar(states, rg_stds_s, color=[STATE_COLORS[s] for s in states], edgecolor='black', linewidth=0.8)
    ax_F.set_ylabel('$\\sigma(R_g)$ within state (Å)', fontsize=15)
    pass
    ax_F.tick_params(labelsize=9, fontsize=15)
    ax_F.set_xticklabels(states, rotation=15)
axes_flat = fig.get_axes()
for i, ax in enumerate(axes_flat):
    ax.text(-0.14, 1.04, chr(65 + i), transform=ax.transAxes, fontsize=15, fontweight='bold')
pass
out = os.path.join(OUT, 'L1_Rg_state_decomposition.png')
plt.savefig(out, dpi=600, bbox_inches='tight')
print(f'Saved: {out}')
plt.close()