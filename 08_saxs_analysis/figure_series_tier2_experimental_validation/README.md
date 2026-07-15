# Figure Series Tier 2, Checking Against Real Experimental Data

Once real experimental scattering data is available, this figure set asks the direct question, which force field's ensemble actually matches what was measured, and does that agreement depend on which part of the size distribution you weight most.

## The physics behind it

**Fit quality per size bin.** For each size bin from the tier one figures, the bin averaged computed curve is compared against the experimental curve using the same scaled chi squared formula from the main SAXS folder. Plotting chi squared against size bin shows which region of shape space the experiment actually supports.

**Population against agreement.** Overlaying how often the simulation visits each size bin with how well that bin matches experiment reveals the key problem to look for, if the most heavily populated size range is not the one with the best agreement, the force field's ensemble is shifted away from what experiment actually supports.

**A free energy profile along size alone.** The one dimensional version of the free energy landscapes seen elsewhere in this repository, but specifically along R_g.

$$
F(R_g) = -\ln P(R_g)
$$

**An experiment weighted free energy profile.** The same idea, but reweighting the simulated population by how well each size bin agrees with experiment first. This is the closest this repository comes to reweighting the ensemble using real data, short of a full formal reweighting method.

## What the script does

### `T2_chi2_and_experiment_weighted_FEL.py`
Produces all four of the panels described above.
Needs `rg.xvg` and per frame scattering files for each force field, plus `experimental_saxs.dat` placed in the working folder.

## What you need installed

`numpy`, `scipy`, `matplotlib`, `tqdm`

## When this becomes useful

This script, and the whole chi squared based validation in general, only becomes meaningful once `experimental_saxs.dat` actually exists. Until then it sits alongside the templates folder as a script ready to run the moment that data arrives.
