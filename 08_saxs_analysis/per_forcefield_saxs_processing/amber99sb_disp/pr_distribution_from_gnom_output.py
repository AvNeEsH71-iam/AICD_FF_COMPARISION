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
    return (np.array(r_values), np.array(P_values))
fig, ax = plt.subplots(1, 3, figsize=(24, 7))
q_exp, I_exp = np.genfromtxt('sub_APP_10_0.5_Rebin.dat', unpack=True, usecols=(0, 1), skip_header=3, skip_footer=4)
I0_exp = 0.0023
Rg_exp = 16.2
q_exp = q_exp[1:-1] / 10
I_exp = I_exp[1:-1]
ax[0].plot(q_exp, I_exp / I0_exp, color='darkorange', lw=3, label='Experimental SAXS')
ax[1].plot(q_exp * Rg_exp, (q_exp * Rg_exp) ** 2 * (I_exp / I0_exp), color='darkorange', lw=3)
r_exp, P_exp = read_average_out('sub_APP_10_0.5_6.out', scale=10)
P_exp /= np.trapz(P_exp, r_exp)
ax[2].plot(r_exp, P_exp, color='darkorange', lw=3, label='Experimental SAXS')
q, I = np.genfromtxt('average.dat', unpack=True)
Rg = np.genfromtxt('rg.xvg', usecols=(1,), skip_header=27)
Rg = np.mean(Rg) * 10
r, P = read_average_out('average1.out', scale=1)
P /= np.trapz(P, r)
ax[0].plot(q, I / I[0], color='dimgrey', lw=3, label='Amber99SB-ILDN')
ax[1].plot(q * Rg, (q * Rg) ** 2 * (I / I[0]), color='dimgrey', lw=3)
ax[2].plot(r, P, color='dimgrey', lw=3, label='Amber99SB-ILDN')
ax[0].set_yscale('log')
ax[0].set_xlabel('q [$\\AA^{-1}$]', fontsize=15)
ax[0].set_ylabel('I(q)/I(0)', fontsize=15)
ax[1].set_xlabel('qR$_g$', fontsize=15)
ax[1].set_ylabel('(qR$_g$)$^2$ I(q)/I(0)', fontsize=15)
ax[2].set_xlabel('r [$\\AA$]', fontsize=15)
ax[2].set_ylabel('P(r)', fontsize=15)
for a in ax:
    a.tick_params(labelsize=14, fontsize=15)
    a.legend(fontsize=9)
plt.tight_layout()
plt.savefig('ILDN_SAXS_comparison.png', dpi=600, bbox_inches='tight')
plt.show()