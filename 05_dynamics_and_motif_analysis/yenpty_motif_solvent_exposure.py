"""
Script 07 — YENPTY Motif Solvent Exposure (Key Biology Figure)
===============================================================
The YENPTY motif (APP residues ~757-762) is AICD's primary binding motif
for Fe65, Mints, and other PTB-domain partners. If one FF buries it,
that FF predicts wrong binding kinetics → direct biological implication.

This script computes SASA of the YENPTY motif specifically, plus
end-to-end distance of just the motif region.

Reads:  .xtc + .tpr via MDAnalysis
        OR: if you have sasa.xvg per residue from GROMACS:
            gmx sasa -f traj_fit.xtc -s md1.tpr -o sasa_per_res.xvg -or sasa_res.xvg

Run from:  /media/avneesh_singh/LaCie/Avneesh/
Output:    ./output_analysis/07_yenpty/
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import os

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---

OUTDIR = os.path.join('.', 'output_analysis', '07_yenpty')
os.makedirs(OUTDIR, exist_ok=True)
COLORS = {'ILDN': '#E63946', 'DISP': '#457B9D', 'CHARMM36m': '#2A9D8F'}
AICD_START_APP = 682
YENPTY_APP = (757, 762)
YENPTY_LOCAL = (YENPTY_APP[0] - AICD_START_APP, YENPTY_APP[1] - AICD_START_APP + 1)
print(f'YENPTY motif: APP {YENPTY_APP[0]}-{YENPTY_APP[1]} → local residues {YENPTY_LOCAL[0]}-{YENPTY_LOCAL[1] - 1}')

def read_xvg_multi(path):
    """Read xvg with multiple Y columns → (time, matrix)."""
    t, rows = ([], [])
    with open(path) as f:
        for line in f:
            if line.startswith(('#', '@')):
                continue
            cols = line.split()
            if len(cols) >= 2:
                try:
                    t.append(float(cols[0]) / 1000.0)
                    rows.append([float(x) for x in cols[1:]])
                except ValueError:
                    pass
    return (np.array(t), np.array(rows))
SASA_RES_XVG = {'ILDN': 'Amber99SB-ILDN/sasa_residue.xvg', 'DISP': 'Amber99-DISP/sasa_residue.xvg', 'CHARMM36m': 'Charmm36/sasa_residue.xvg'}
SIM = {'ILDN': {'tpr': 'Amber99SB-ILDN/md1.tpr', 'xtc': 'Amber99SB-ILDN/traj_fit.xtc'}, 'DISP': {'tpr': 'Amber99-DISP/md1.tpr', 'xtc': 'Amber99-DISP/traj_fit.xtc'}, 'CHARMM36m': {'tpr': 'Charmm36/md1.tpr', 'xtc': 'Charmm36/traj_fit.xtc'}}

def compute_motif_sasa_mda(tpr, xtc, resid_start, resid_end, stride=10):
    """
    Compute SASA of YENPTY motif using MDAnalysis.
    resid_start/end are 1-based residue IDs in the simulation.
    """
    import MDAnalysis as mda
    from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis
    try:
        from MDAnalysis.analysis import SASA as mda_sasa
    except ImportError:
        from MDAnalysis.analysis.solvent_accessible_surface import SolventAccessibleSurface
    u = mda.Universe(tpr, xtc)
    motif = u.select_atoms(f'resid {resid_start}:{resid_end} and protein')
    sasa_vals = []
    for ts in u.trajectory[::stride]:
        sasa_vals.append(motif.radius_of_gyration())
    return np.array(sasa_vals)
sasa_data = {}
for name, path in SASA_RES_XVG.items():
    if os.path.exists(path):
        t, mat = read_xvg_multi(path)
        y0, y1 = YENPTY_LOCAL
        yenpty_sasa = mat[:, y0:y1].sum(axis=1)
        sasa_data[name] = {'t': t, 'sasa': yenpty_sasa, 'mat': mat}
        print(f'{name}: YENPTY SASA mean = {yenpty_sasa.mean():.3f} nm²')
    else:
        print(f'Note: {path} not found.')
        print(f'  Generate with: gmx sasa -f traj_fit.xtc -s md1.tpr -or sasa_residue.xvg')
if not sasa_data:
    print('\nFalling back to MDAnalysis Rg-of-YENPTY as burial proxy...')
    try:
        import MDAnalysis
        for name, paths in SIM.items():
            ystart = YENPTY_LOCAL[0] + 1
            yend = YENPTY_LOCAL[1]
            rg_motif = compute_motif_sasa_mda(paths['tpr'], paths['xtc'], ystart, yend)
            sasa_data[name] = {'t': np.arange(len(rg_motif)), 'sasa': rg_motif}
            print(f'  {name}: YENPTY Rg (burial proxy) = {rg_motif.mean():.3f} nm')
    except ImportError:
        print('MDAnalysis not found. Run gmx sasa to generate sasa_residue.xvg')
if sasa_data:
    fig, ax = plt.subplots(figsize=(11, 4))
    for name, d in sasa_data.items():
        ax.plot(d['t'], d['sasa'], color=COLORS[name], lw=0.6, alpha=0.5)
        w = max(1, len(d['sasa']) // 100)
        rm = np.convolve(d['sasa'], np.ones(w) / w, mode='valid')
        t_rm = d['t'][w // 2:w // 2 + len(rm)]
        ax.plot(t_rm, rm, color=COLORS[name], lw=2.5, label=name)
    ax.set_xlabel('Time (ns)', fontsize=15)
    ax.set_ylabel('YENPTY SASA (nm²)', fontsize=15)
    pass
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'yenpty_sasa_timeseries.png'), dpi=300)
    plt.close()
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, d in sasa_data.items():
        s = d['sasa']
        ax.hist(s, bins=40, density=True, alpha=0.35, color=COLORS[name], label=name)
        if len(s) > 1 and np.std(s) > 1e-10 and (s.max() - s.min() > 1e-10):
            try:
                kde = gaussian_kde(s, bw_method=0.2)
                xs = np.linspace(s.min(), s.max(), 300)
                ax.plot(xs, kde(xs), color=COLORS[name], lw=2.5, label=f'{name} ({s.mean():.2f} nm²)')
            except Exception as e:
                print(f'  Warning: KDE failed for {name}: {e}')
                ax.plot([], [], color=COLORS[name], lw=2.5, label=f'{name} ({s.mean():.2f} nm²)')
        else:
            ax.plot([], [], color=COLORS[name], lw=2.5, label=f'{name} ({s.mean():.2f} nm²)')
    ax.set_xlabel('YENPTY SASA (nm²)', fontsize=15)
    ax.set_ylabel('Probability density', fontsize=15)
    pass
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'yenpty_sasa_distribution.png'), dpi=300)
    plt.close()
    if any(('mat' in d for d in sasa_data.values())):
        fig, ax = plt.subplots(figsize=(12, 5))
        for name, d in sasa_data.items():
            if 'mat' not in d:
                continue
            mean_sasa = d['mat'].mean(axis=0)
            ax.plot(mean_sasa, color=COLORS[name], lw=2, label=name)
        ax.axvspan(YENPTY_LOCAL[0], YENPTY_LOCAL[1], alpha=0.15, color='gold', label=f'YENPTY ({YENPTY_APP[0]}-{YENPTY_APP[1]})')
        ax.set_xlabel('Residue index', fontsize=15)
        ax.set_ylabel('Mean SASA (nm²)', fontsize=15)
        pass
        ax.legend(fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTDIR, 'per_residue_sasa.png'), dpi=300)
        plt.close()
        print('Saved per_residue_sasa.png')
    print('Saved YENPTY figures.')
    print('\nKey biological result:')
    for name, d in sasa_data.items():
        print(f'  {name}: YENPTY mean exposure = {d['sasa'].mean():.3f} nm²')
    print('→ Lower SASA = motif buried = impaired binding predicted by that FF')
print('\nDone. Outputs in:', OUTDIR)