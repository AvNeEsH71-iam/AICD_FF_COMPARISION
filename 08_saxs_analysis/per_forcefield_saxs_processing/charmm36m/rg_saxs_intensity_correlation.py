import numpy as np
import glob
from tqdm import tqdm
import matplotlib.pyplot as plt

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

Rg = []
with open('rg.xvg') as f:
    for line in f:
        if line.startswith('@') or line.startswith('#'):
            continue
        Rg.append(float(line.split()[1]))
Rg = np.array(Rg)[::10] * 10.0
files = sorted(glob.glob('crysol_outputs/frame*.int'), key=lambda x: int(x.split('frame')[1].split('.int')[0]))
first = np.loadtxt(files[0], skiprows=1)
q = first[:, 0]
nq = len(q)
Iall = np.zeros((len(files), nq))
for i, fname in enumerate(tqdm(files)):
    data = np.loadtxt(fname, skiprows=1)
    Iall[i] = data[:, 1] / data[0, 1]
corr = np.zeros(nq)
for j in range(nq):
    corr[j] = np.corrcoef(Rg, Iall[:, j])[0, 1]
plt.figure(figsize=(7, 5))
plt.plot(q, corr, lw=3)
plt.axhline(0, ls='--')
plt.xlabel('q ($\\AA^{-1}$)', fontsize=15)
plt.ylabel('corr(Rg,I(q))', fontsize=15)
plt.tight_layout()
plt.savefig('Rg_SAXS_correlation.png', dpi=600)
plt.show()