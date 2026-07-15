"""
EXPERIMENTAL vs COMPUTED SAXS COMPARISON
=========================================
Use next week when experimental data arrives.
Replace EXPERIMENTAL_DATA.dat with your file.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---


def load_saxs(path):
    data = np.loadtxt(path, comments=['#', ';'])
    q, I = (data[:, 0], data[:, 1])
    sigma = data[:, 2] if data.shape[1] >= 3 else np.sqrt(np.abs(I))
    return (q[I > 0], I[I > 0], sigma[I > 0])

def chi_square(scale, q_exp, I_exp, sigma_exp, q_comp, I_comp):
    interp = interp1d(q_comp, I_comp, kind='cubic', fill_value='extrapolate')
    I_scaled = scale * interp(q_exp)
    return np.sum(((I_exp - I_scaled) / sigma_exp) ** 2) / len(I_exp)
q_exp, I_exp, sigma_exp = load_saxs('EXPERIMENTAL_DATA.dat')
q_comp, I_comp, _ = load_saxs('average.int')
q_common = q_exp[(q_exp >= q_comp.min()) & (q_exp <= q_comp.max())]
interp_comp = interp1d(q_comp, I_comp, kind='cubic')
I_comp_interp = interp_comp(q_common)
mask_exp = (q_exp >= q_common.min()) & (q_exp <= q_common.max())
res = minimize_scalar(chi_square, bounds=(0.001, 1000), method='bounded', args=(q_exp[mask_exp], I_exp[mask_exp], sigma_exp[mask_exp], q_common, I_comp_interp))
scale = res.x
chi2 = res.fun
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ax = axes[0]
ax.semilogy(q_exp, I_exp, 'ko', ms=3, alpha=0.5, label='Experiment')
ax.semilogy(q_common, scale * I_comp_interp, 'r-', lw=2, label=f'MD (scaled, χ²={chi2:.3f})')
ax.set_xlabel('q (Å⁻¹)', fontsize=15)
ax.set_ylabel('I(q)', fontsize=15)
pass
ax.legend(fontsize=9)
ax2 = axes[1]
residuals = (I_exp[mask_exp] - scale * I_comp_interp) / sigma_exp[mask_exp]
ax2.plot(q_exp[mask_exp], residuals, 'o', ms=2, color='steelblue')
ax2.axhline(0, color='black', lw=1)
ax2.set_xlabel('q (Å⁻¹)', fontsize=15)
ax2.set_ylabel('(I_exp - I_calc)/σ', fontsize=15)
pass
plt.tight_layout()
plt.savefig('exp_vs_md_comparison.png', dpi=150, bbox_inches='tight')
print(f'χ² = {chi2:.4f} | Scale = {scale:.4f}')