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
                        print(f'Skipping invalid line: {line}')
                        continue
    if not r_values:
        raise ValueError(f'Error: No valid numerical data found in {file_path}')
    return (np.array(r_values), np.array(P_values))
fig, ax = plt.subplots(ncols=3, nrows=1, figsize=(28, 8))
q_sub, I_sub = np.genfromtxt('sub_APP_10_0.5_Rebin.dat', unpack=True, usecols=(0, 1), skip_header=3, skip_footer=4)
I_0_sub = 0.0023
Rg_sub = 16.2
q_sub = q_sub[1:-1] / 10
I_sub = I_sub[1:-1]
ax[0].plot(q_sub, I_sub / I_0_sub, color='darkorange', label='SAXS')
ax[1].plot(q_sub * Rg_sub, (q_sub * Rg_sub) ** 2 * (I_sub / I_0_sub), color='darkorange')
r_sub, P_sub = read_average_out('sub_APP_10_0.5_6.out', scale=10)
step_sub = r_sub[1] - r_sub[0]
P_sub *= 1 / np.sum([step_sub * p for p in P_sub]) if np.sum(P_sub) != 0 else 1
ax[2].plot(r_sub, P_sub, color='darkorange', linestyle='-', linewidth=2, label='sub_APP_10_0.5_1.out')
q_avg, I_avg = np.genfromtxt('/Users/nabanitamandal/Documents/FE65_APP_Tip60/Amber99-SB_DISP/crysol_amber_disp/average.dat', unpack=True, usecols=(0, 1), skip_header=3, skip_footer=4)
Rg_avg = np.genfromtxt('/Users/nabanitamandal/Documents/FE65_APP_Tip60/Amber99-SB_DISP/Rg.xvg', usecols=1, unpack=True, skip_header=27)
Rg_avg = np.mean(Rg_avg) * 10
r_avg, P_avg = read_average_out('/Users/nabanitamandal/Documents/FE65_APP_Tip60/Amber99-SB_DISP/crysol_amber_disp/average4.out', scale=1)
step_avg = r_avg[1] - r_avg[0]
P_avg *= 1 / np.sum([step_avg * p for p in P_avg]) if np.sum(P_avg) != 0 else 1
ax[2].plot(r_avg, P_avg, color='cyan', linestyle='-', linewidth=3, label='average.out')
ax[0].plot(q_avg, I_avg / I_avg[0], color='cyan', label='Amber99-DISP, $\\chi^2 = 1.165$', linewidth=3)
ax[1].plot(q_avg * Rg_avg, (q_avg * Rg_avg) ** 2 * (I_avg / I_avg[0]), color='cyan', linewidth=3)
q_avg1, I_avg1 = np.genfromtxt('/Users/nabanitamandal/Documents/FE65_APP_Tip60/crysol_all_atom_10/average.dat', unpack=True)
Rg_avg1 = np.genfromtxt('/Users/nabanitamandal/Documents/FE65_APP_Tip60/Rg.xvg', usecols=1, unpack=True, skip_header=27)
Rg_avg1 = np.mean(Rg_avg1) * 10
r_avg1, P_avg1 = read_average_out('/Users/nabanitamandal/Documents/FE65_APP_Tip60/crysol_all_atom_10/average1.out', scale=1)
step_avg1 = r_avg1[1] - r_avg1[0]
P_avg1 *= 1 / np.sum([step_avg1 * p for p in P_avg1]) if np.sum(P_avg1) != 0 else 1
ax[2].plot(r_avg1, P_avg1, color='dimgrey', linestyle='-', linewidth=3, label='average1.out')
ax[0].plot(q_avg1, I_avg1 / I_avg1[0], color='dimgrey', label='Amber99SB-ILDN, $\\chi^2 = 1.162$', linewidth=3)
ax[1].plot(q_avg1 * Rg_avg1, (q_avg1 * Rg_avg1) ** 2 * (I_avg1 / I_avg1[0]), color='dimgrey', linewidth=3)
ax[0].set_yscale('log')
ax[0].set_xlabel('q [Å$^{-1}$]', fontsize=15)
ax[0].set_ylabel('log(I(q)/I(0))', fontsize=15)
ax[1].set_xlabel('qR$_{g}$', fontsize=15)
ax[1].set_ylabel('(qR$_{g}$)$^2$(I(q)/I(0))', fontsize=15)
ax[2].set_xlabel('r [Å]', fontsize=15)
ax[2].set_ylabel('P(r)', fontsize=15)
ax[0].tick_params(labelsize=24, fontsize=15)
ax[1].tick_params(labelsize=24, fontsize=15)
ax[2].tick_params(labelsize=24, fontsize=15)
for axis in ax:
    for spine in axis.spines.values():
        spine.set_edgecolor('dimgrey')
ax[0].text(-0.08, 0.98, 'a)', fontsize=15, transform=ax[0].transAxes, ha='center', va='bottom')
ax[1].text(-0.08, 0.98, 'c)', fontsize=15, transform=ax[1].transAxes, ha='center', va='bottom')
ax[2].text(-0.14, 0.98, 'e)', fontsize=15, transform=ax[2].transAxes, ha='center', va='bottom')
plt.tight_layout()
ax[0].legend(fontsize=9)
plt.savefig('combined_plots_amber.png', dpi=300, bbox_inches='tight')
plt.show()