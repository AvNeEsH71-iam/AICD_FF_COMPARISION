import matplotlib.pyplot as plt
import numpy as np

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---


def read_average_out(file_path, scale=1):
    ref = 'R          P(R)      ERROR'
    r_values = []
    P_values = []
    start_reading = False
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if ref in line:
                start_reading = True
                continue
            if start_reading:
                columns = line.split()
                if len(columns) >= 2:
                    try:
                        r_values.append(float(columns[0]) * scale)
                        P_values.append(float(columns[1]))
                    except ValueError:
                        continue
    if len(r_values) == 0:
        raise ValueError(f'No P(r) data found in {file_path}')
    return (np.array(r_values), np.array(P_values))
fig, ax = plt.subplots(1, 3, figsize=(24, 7))
q_exp, I_exp = np.genfromtxt('sub_APP_10_0.5_Rebin.dat', unpack=True, usecols=(0, 1), skip_header=3, skip_footer=4)
I0_exp = 0.0023
Rg_exp = 16.2
q_exp = q_exp[1:-1] / 10.0
I_exp = I_exp[1:-1]
ax[0].plot(q_exp, I_exp / I0_exp, color='darkorange', linewidth=3, label='Experimental SAXS')
ax[1].plot(q_exp * Rg_exp, (q_exp * Rg_exp) ** 2 * (I_exp / I0_exp), color='darkorange', linewidth=3)
r_exp, P_exp = read_average_out('sub_APP_10_0.5_6.out', scale=10)
P_exp /= np.trapezoid(P_exp, r_exp)
r_exp_nm = r_exp * 0.1
ax[2].plot(r_exp_nm, P_exp, color='darkorange', linewidth=3, label='Experimental SAXS')
q_disp, I_disp = np.genfromtxt('average.dat', unpack=True, usecols=(0, 1), skip_header=3, skip_footer=4)
rg_values = []
with open('rg_nm.xvg') as f:
    for line in f:
        if line.startswith('@') or line.startswith('#'):
            continue
        cols = line.split()
        if len(cols) >= 2:
            rg_values.append(float(cols[1]))
Rg_disp = np.mean(rg_values) * 10.0
r_disp, P_disp = read_average_out('average.out', scale=1)
P_disp /= np.trapezoid(P_disp, r_disp)
r_disp_nm = r_disp * 0.1
ax[0].plot(q_disp, I_disp / I_disp[0], color='cyan', linewidth=3, label='Charmm36')
ax[1].plot(q_disp * Rg_disp, (q_disp * Rg_disp) ** 2 * (I_disp / I_disp[0]), color='cyan', linewidth=3)
ax[2].plot(r_disp_nm, P_disp, color='cyan', linewidth=3, label='Charmm36')
ax[0].set_yscale('log')
ax[0].set_xlabel('q [$\\AA^{-1}$]', fontsize=15)
ax[0].set_ylabel('I(q)/I(0)', fontsize=15)
ax[1].set_xlabel('qR$_g$', fontsize=15)
ax[1].set_ylabel('(qR$_g$)$^2$ I(q)/I(0)', fontsize=15)
ax[2].set_xlabel('r [nm]', fontsize=15)
ax[2].set_ylabel('P(r)', fontsize=15)
for a in ax:
    a.tick_params(labelsize=14, fontsize=15)
    a.legend(fontsize=9)
    for spine in a.spines.values():
        spine.set_edgecolor('dimgrey')
ax[0].text(-0.08, 0.98, 'a)', fontsize=15, transform=ax[0].transAxes)
ax[1].text(-0.08, 0.98, 'b)', fontsize=15, transform=ax[1].transAxes)
ax[2].text(-0.08, 0.98, 'c)', fontsize=15, transform=ax[2].transAxes)
plt.tight_layout()
plt.savefig('DISP_SAXS_comparison.png', dpi=600, bbox_inches='tight')
plt.show()