# 04 PCA and Free Energy Landscapes

The full description of a protein's shape at any moment needs hundreds of numbers, one for every atom coordinate. That is far too many to look at directly. Principal component analysis, often called PCA, finds the handful of directions of motion that actually matter and reduces everything down to just two or three numbers per frame. Once you have that, you can turn the sampled density along those directions into an effective free energy map, which is the standard way to describe which large scale motions a simulation actually explored.

## The physics behind it

**Principal component analysis.** Build the covariance matrix of how every atom moves around its average position.

$$
C_{ij} = \left\langle \left( x_i - \langle x_i \rangle \right) \left( x_j - \langle x_j \rangle \right) \right\rangle
$$

Diagonalising this matrix gives a set of directions, called principal components, ranked by how much motion happens along each one. Projecting every simulation frame onto the top one or two of these directions gives a simple trajectory that still captures most of the interesting motion, using only two numbers per frame instead of a hundred.

**How much motion is captured.** Since the directions are ranked by variance, the running total tells you how many of them you actually need.

$$
\text{Cumulative Variance}(k) = \frac{\sum_{n=1}^{k} \lambda_n}{\sum_{n=1}^{N} \lambda_n} \times 100\%
$$

This script reports how many principal components are needed to reach 80 percent and 90 percent of the total motion, a standard way to check whether two or three components is really enough.

**Free energy landscape.** Once you have the two dimensional density of how often the chain visits each combination of PC1 and PC2, Boltzmann's relationship turns that density into an effective free energy, in units of k_B T.

$$
F(PC1, PC2) = -\ln \left[ P(PC1, PC2) \right]
$$

Low regions on this map are conformations the chain visits often, meaning stable states. High regions are conformations it barely visits, meaning transitions between states. Since this comes from one finite simulation, read the barrier heights as a rough guide rather than an exact number, unless you have already confirmed the simulation is well converged.

**Checking for genuine collective motion.** One useful sanity check is called cosine content. If the motion along PC1 looks like a plain cosine wave over time, that is a classic warning sign that PCA has picked up slow, random drift rather than a real repeated collective motion.

**Comparing force fields on the same map.** Running PCA separately on each force field gives each one its own private set of directions, which cannot be compared directly, since force field A's PC1 might mean something completely different from force field B's PC1. To fix this, `pca_shared_conformational_space_all_FF.py` combines the coordinates from all three force fields before running PCA, so every force field ends up projected onto the exact same shared axes, which is the only fair way to compare their free energy landscapes side by side.

## What each script does

### `pca_free_energy_landscape_single_FF.py`
Eigenvalue spectrum, cumulative variance, the PC1 PC2 free energy landscape, clustering in that space, and a cosine content convergence check.
Needs `eigenval.xvg`, `eigenvec.trr`, and `pc1_pc2.xvg` from `gmx covar` and `gmx anaeig`.

### `pca_shared_conformational_space_all_FF.py`
Loads the raw trajectories for all three force fields directly, runs one shared PCA, and projects each force field onto the same axes for a fair comparison.
Needs `.gro` and `.xtc` for each force field.
Output goes to `output_analysis/04_pca_shared/`.

## What you need installed

`numpy`, `scipy`, `matplotlib`, `scikit learn`, and `MDAnalysis` for the shared space script
