# 10 Force Field Comparison, Quick Look Scripts

Short, light scripts meant as a fast sanity check while simulations were still running, rather than the full statistical treatment found elsewhere in the repository. Compare these to `01_structural_ensemble/` and `03_secondary_structure/`, which do the same comparisons properly with convergence checks and normalisation. Keep these around for a quick overlay without pulling in the heavier pipelines.

## The physics behind it

**Comparing a kernel density estimate to a histogram.** Both scripts here estimate the probability density of R_g and R_ee across force fields, one using a smooth kernel density estimate, one using a plain binned histogram. Showing both is good practice, a smooth estimate can hide sharp features or multiple peaks that a histogram reveals, and a poorly chosen histogram bin width can look noisier than the underlying density really is.

**Secondary structure population.** The comparison script computes both the whole ensemble percentage of each structure type and the per residue propensity across the sequence, the same quantities as the main secondary structure folder, but without the cross normalisation step.

## What each script does

### `rg_ree_kde_distribution_comparison.py`
Smooth density overlay of R_g and R_ee across the three force fields, with a dashed line marking each force field's mean.

### `rg_ree_histogram_comparison.py`
The same data shown as overlapping semi transparent histograms instead.

### `secondary_structure_comparison.py`
Per residue propensity and whole ensemble structure population for all three force fields.

## What you need installed

`numpy`, `scipy`, `matplotlib`
