"""
contact_utils.py
-----------------
Shared functions for residue-residue (Ca-Ca) contact analysis across
multiple force fields. Used by both:
  01_hotspot_landscape.py
  02_circular_and_network_analysis.py

These functions compute, from a GROMACS trajectory + topology, a per
residue-pair contact OCCUPANCY matrix (fraction of frames in which the
Ca-Ca distance is below a cutoff), exactly analogous to the contact maps
you already generated (cutoff = 8.0 A by default, matching your existing
figure).

Author: generated for Avneesh Singh's AICD multi-force-field analysis.
"""

import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import distances


def load_universe(topology, trajectory=None):
    """
    Load an MDAnalysis Universe.

    topology   : path to .tpr, .pdb, .gro (anything MDAnalysis can read)
    trajectory : path to .xtc/.trr trajectory. If None, only the
                 single-frame topology coordinates are used (e.g. average.pdb).
    """
    if trajectory is None:
        u = mda.Universe(topology)
    else:
        u = mda.Universe(topology, trajectory)
    return u


def compute_ca_contact_matrix(u, selection="protein and name CA",
                               cutoff=8.0, start=None, stop=None, step=1):
    """
    Compute the residue-residue contact OCCUPANCY matrix from a trajectory.

    IMPORTANT: `u` should be built from a topology that has the SAME number
    of atoms as the trajectory (e.g. protein_only.gro or md1.tpr alongside
    traj_fit.xtc) -- NOT a reduced Ca-only average.pdb, which will raise
    "topology and trajectory don't have the same number of atoms". The Ca
    selection below is applied AFTER loading, so a full-atom topology is
    perfectly fine and is in fact required.

    Returns
    -------
    occ          : (N,N) ndarray, occupancy in [0,1] -- fraction of analysed
                   frames in which residue i and j Ca atoms are within
                   `cutoff` (A)
    resids       : (N,) ndarray of residue numbers (as in the topology)
    resnames     : (N,) list of residue names (3-letter codes)
    n_frames     : number of frames actually analysed
    avg_positions: (N,3) ndarray, the time-averaged Ca coordinates across
                   the analysed trajectory (computed in the same pass, so
                   no separate average structure file is ever needed)
    """
    ca = u.select_atoms(selection)
    n_res = ca.n_atoms
    if n_res == 0:
        raise ValueError(f"Selection '{selection}' returned 0 atoms. "
                          f"Check your topology/selection string.")

    resids = ca.resids.copy()
    resnames = list(ca.resnames)

    contact_sum = np.zeros((n_res, n_res), dtype=np.float64)
    pos_sum = np.zeros((n_res, 3), dtype=np.float64)
    n_frames = 0

    for ts in u.trajectory[start:stop:step]:
        d = distances.distance_array(ca.positions, ca.positions, box=ts.dimensions)
        contact_sum += (d <= cutoff)
        pos_sum += ca.positions
        n_frames += 1

    occ = contact_sum / n_frames
    np.fill_diagonal(occ, 1.0)  # self-contact, irrelevant for downstream analysis
    avg_positions = pos_sum / n_frames
    return occ, resids, resnames, n_frames, avg_positions


def hotspot_scores(occ, exclude_neighbors=2, normalize="max"):
    """
    Collapse an (N,N) contact occupancy matrix into a per-residue
    "hotspot score": for each residue i, sum its contact occupancy with
    all OTHER residues j, excluding trivial sequence neighbours
    |i-j| <= exclude_neighbors (these are almost always in contact and
    would otherwise swamp the real tertiary/long-range signal).

    normalize : "max"  -> divide by the maximum score (range becomes [0,1],
                           the most "hub-like" residue = 1.0)
                "sum"   -> divide by sum of all scores (score interpretable
                           as fraction of total network contact)
                None    -> raw summed occupancy, no normalization
    """
    n = occ.shape[0]
    mask = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) > exclude_neighbors
    masked = occ * mask
    raw = masked.sum(axis=1)

    if normalize == "max":
        denom = raw.max() if raw.max() > 0 else 1.0
        return raw / denom
    elif normalize == "sum":
        denom = raw.sum() if raw.sum() > 0 else 1.0
        return raw / denom
    elif normalize is None:
        return raw
    else:
        raise ValueError("normalize must be 'max', 'sum', or None")


def save_matrix(path, occ, resids, resnames=None, avg_positions=None):
    """Save a contact matrix (+ optional resnames/avg_positions) to .npz
    for later re-use, avoiding re-reading trajectories."""
    kwargs = dict(occ=occ, resids=resids)
    if resnames is not None:
        kwargs["resnames"] = np.array(resnames, dtype="U10")
    if avg_positions is not None:
        kwargs["avg_positions"] = avg_positions
    np.savez(path, **kwargs)


def load_matrix(path):
    """Load data previously saved with save_matrix(). Returns a dict with
    keys 'occ', 'resids', and (if present) 'resnames', 'avg_positions'."""
    d = np.load(path)
    out = {"occ": d["occ"], "resids": d["resids"]}
    if "resnames" in d:
        out["resnames"] = list(d["resnames"])
    if "avg_positions" in d:
        out["avg_positions"] = d["avg_positions"]
    return out
