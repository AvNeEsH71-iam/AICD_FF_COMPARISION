# Figure Series Tier 1, Scattering Resolved by Chain Size

A more detailed version of the L1 split from the decomposition folder. Instead of only three broad size groups, frames are grouped into narrow, roughly one Angstrom wide size windows, showing how the whole scattering curve, the Kratky curve, and P of r all change smoothly as chain size increases. This is the most information dense way to show that the ensemble is not one single structure, but a continuum of shapes.

## The physics behind it

Same quantities as the main SAXS folder, Guinier R_g, the Kratky curve, and P of r from an indirect Fourier transform, but shown as a heatmap with size bin on one axis and either q or r on the other, instead of one single averaged curve. For a given size bin k, the intensity shown is simply the average of every frame's individual curve that falls inside that bin, which keeps size dependent detail that a single overall average would smooth away.

## What each script does

### `T1A_rg_distribution.py`
Plots the R_g distribution for each force field with its mean, standard deviation, skew, and kurtosis, and an optional experimental reference line.

### `T1B_rg_resolved_saxs_heatmap.py`
Averages the scattering curves within each narrow size bin and plots the result as a heatmap.

### `T1C_rg_resolved_kratky_heatmap.py`
The same size binned averaging, shown as the dimensionless Kratky quantity instead, directly showing where along the size range the ensemble looks disordered versus where it looks more like a folded globule.

### `T1D_rg_resolved_pr_heatmap.py`
For each size bin, computes P of r through an indirect Fourier transform and stacks the results into a heatmap.

## What you need installed

`numpy`, `matplotlib`, `scipy`, `tqdm`. Everything is written to `saxs_results/`.
