"""
Tier 2 — Figures 5A–5D: Experimental SAXS Validation Suite

5A: χ²(Rg) — chi-squared vs Rg bin
5B: Population × Agreement overlay
5C: Free-energy landscape F(Rg) = -kT ln P(Rg)
5D: Experiment-weighted free energy F_exp(Rg)
"""
import numpy as np
import matplotlib.pyplot as plt
import glob
from tqdm import tqdm
import os
from scipy.stats import gaussian_kde

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUT = 'saxs_results'
os.makedirs(OUT, exist_ok=True)
FF_CONFIG = {'CHARMM36m': {'rg_file': 'charmm36m/rg.xvg', 'saxs_dir': 'charmm36m/crysol_outputs', 'color': '#e41a1c'}, 'Amber99SB-ILDN': {'rg_file': 'amber99sb_ildn/rg.xvg', 'saxs_dir': 'amber99sb_ildn/crysol_outputs', 'color': '#377eb8'}, 'Amber99SB-DISP': {'rg_file': 'amber99sb_disp/rg.xvg', 'saxs_dir': 'amber99sb_disp/crysol_outputs', 'color': '#4daf4a'}}
EXP_SAXS_FILE = 'experimental_saxs.dat'
RG_BINS = np.arange(10, 32, 1)
STRIDE = 10
KBT = 2.479

def read_rg(path, stride=10):
    rg = []
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            cols = line.split()
            if len(cols) >= 2:
                rg.append(float(cols[1]))
    return np.array(rg) * 10.0

def load_saxs_files(saxs_dir):
    return sorted(glob.glob(os.path.join(saxs_dir, 'frame*.int')), key=lambda x: int(x.split('frame')[1].split('.int')[0]))

def chi2(I_calc, q_calc, I_exp, q_exp, sigma_exp):
    """Interpolate I_calc onto q_exp grid then compute reduced chi²."""
    from scipy.interpolate import interp1d
    f = interp1d(q_calc, I_calc, bounds_error=False, fill_value=np.nan)
    I_on_exp = f(q_exp)
    valid = np.isfinite(I_on_exp) & np.isfinite(sigma_exp) & (sigma_exp > 0)
    if valid.sum() < 5:
        return np.nan
    Ic = I_on_exp[valid]
    Ie = I_exp[valid]
    s = sigma_exp[valid]
    c = np.sum(Ic * Ie / s ** 2) / np.sum(Ic ** 2 / s ** 2)
    return np.sum(((c * Ic - Ie) / s) ** 2) / valid.sum()
exp = np.loadtxt(EXP_SAXS_FILE)
q_exp, I_exp = (exp[:, 0], exp[:, 1])
sigma_exp = exp[:, 2] if exp.shape[1] > 2 else np.ones_like(I_exp) * (I_exp.max() * 0.05)
bin_centers = 0.5 * (RG_BINS[:-1] + RG_BINS[1:])
n_bins = len(bin_centers)
results = {}
for ff_name, cfg in FF_CONFIG.items():
    tag = ff_name.replace(' ', '_')
    hm_path = os.path.join(OUT, f'T1_Fig4B_heatmap_{tag}.npy')
    q_path = os.path.join(OUT, f'T1_Fig4B_qgrid_{tag}.npy')
    if os.path.exists(hm_path) and os.path.exists(q_path):
        heatmap = np.load(hm_path)
        q_calc = np.load(q_path)
    else:
        print(f'[{ff_name}] Building heatmap ...')
        rg_all = read_rg(cfg['rg_file'])
        rg = rg_all[::STRIDE]
        files = load_saxs_files(cfg['saxs_dir'])
        q_calc = np.loadtxt(files[0], skiprows=1)[:, 0]
        nq = len(q_calc)
        heatmap = np.full((n_bins, nq), np.nan)
        for b, (lo, hi) in enumerate(zip(RG_BINS[:-1], RG_BINS[1:])):
            idx = np.where((rg >= lo) & (rg < hi))[0]
            if len(idx) == 0:
                continue
            acc = np.zeros(nq)
            for i in tqdm(idx, leave=False):
                d = np.loadtxt(files[i], skiprows=1)
                acc += d[:, 1]
            I_avg = acc / len(idx)
            if I_avg[0] > 0:
                I_avg /= I_avg[0]
            heatmap[b] = I_avg
    rg = read_rg(cfg['rg_file'])[::STRIDE]
    pop = np.array([np.sum((rg >= lo) & (rg < hi)) for lo, hi in zip(RG_BINS[:-1], RG_BINS[1:])], dtype=float)
    pop /= pop.sum()
    chi2_arr = np.array([chi2(heatmap[b], q_calc, I_exp, q_exp, sigma_exp) if np.isfinite(heatmap[b]).all() else np.nan for b in range(n_bins)])
    results[ff_name] = {'pop': pop, 'chi2': chi2_arr, 'color': cfg['color']}
    print(f'{ff_name}: min χ² = {np.nanmin(chi2_arr):.3f} at Rg = {bin_centers[np.nanargmin(chi2_arr)]:.1f} Å')
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
ax5A, ax5B, ax5C, ax5D = axes.flat
panel_labels = ['A', 'B', 'C', 'D']
for i, ax in enumerate(axes.flat):
    ax.text(-0.1, 1.03, panel_labels[i], transform=ax.transAxes, fontsize=15, fontweight='bold')
for ff_name, res in results.items():
    ax5A.plot(bin_centers, res['chi2'], lw=2.5, color=res['color'], label=ff_name, marker='o', ms=4)
ax5A.set_xlabel('$R_g$ (Å)', fontsize=15)
ax5A.set_ylabel('$\\chi^2$', fontsize=15)
pass
ax5A.legend(fontsize=9)
ax5A.tick_params(labelsize=11, fontsize=15)
for ff_name, res in results.items():
    c = res['color']
    pop = res['pop']
    chi2_a = res['chi2']
    weight = np.where(np.isfinite(chi2_a) & (chi2_a > 0), 1.0 / chi2_a, np.nan)
    ax5B.plot(bin_centers, pop / pop.max(), lw=2.5, color=c, ls='-', label=f'{ff_name} P(Rg)')
    ax5B.plot(bin_centers, weight / np.nanmax(weight), lw=2.0, color=c, ls='--', label=f'{ff_name} 1/χ²')
ax5B.set_xlabel('$R_g$ (Å)', fontsize=15)
ax5B.set_ylabel('Normalized value', fontsize=15)
pass
ax5B.legend(fontsize=9, ncol=2)
ax5B.tick_params(labelsize=11, fontsize=15)
for ff_name, res in results.items():
    pop = res['pop']
    safe = pop > 0
    F = np.full_like(pop, np.nan)
    F[safe] = -KBT * np.log(pop[safe])
    F[safe] -= F[safe].min()
    ax5C.plot(bin_centers, F, lw=2.5, color=res['color'], label=ff_name)
ax5C.set_xlabel('$R_g$ (Å)', fontsize=15)
ax5C.set_ylabel('$F(R_g)$ (kJ/mol)', fontsize=15)
pass
ax5C.legend(fontsize=9)
ax5C.tick_params(labelsize=11, fontsize=15)
for ff_name, res in results.items():
    pop = res['pop']
    chi2_a = res['chi2']
    weight = np.where(np.isfinite(chi2_a) & (chi2_a > 0), 1.0 / chi2_a, 0.0)
    pw = pop * weight
    safe = pw > 0
    F_exp = np.full_like(pw, np.nan)
    F_exp[safe] = -KBT * np.log(pw[safe])
    F_exp[safe] -= F_exp[safe].min()
    ax5D.plot(bin_centers, F_exp, lw=2.5, color=res['color'], label=ff_name)
ax5D.set_xlabel('$R_g$ (Å)', fontsize=15)
ax5D.set_ylabel('$F_{\\rm exp}(R_g)$ (kJ/mol)', fontsize=15)
pass
ax5D.legend(fontsize=9)
ax5D.tick_params(labelsize=11, fontsize=15)
plt.tight_layout()
out = os.path.join(OUT, 'T2_Fig5ABCD_SAXS_validation.png')
plt.savefig(out, dpi=600, bbox_inches='tight')
print(f'Saved: {out}')