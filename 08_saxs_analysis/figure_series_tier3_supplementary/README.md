# Figure Series Tier 3, Supplementary Figures

Eight smaller, more exploratory checks that support the main comparison without being the headline result. Mostly they ask how much information the scattering curve carries about chain size, and where along the curve that information actually lives.

## What each panel shows

**Correlation against q.** For every q value, how strongly does intensity at that point correlate with R_g. High values mean that part of the curve is a strong, simple reporter of size. Values near zero mean that part of the curve is dominated by something else, probably local structure rather than overall size.

**Mutual information against q.** The same idea as the correlation panel, but able to catch relationships that are not simply linear.

**A sensitivity heatmap.** For each size bin, how much does the local scattering curve differ from the overall ensemble average, showing exactly which combinations of size and q carry the most new information beyond a naive average.

**PCA of the scattering curves themselves.** Not the structural coordinates, the actual intensity values across q, coloured by R_g, to see whether the main pattern of variation in the scattering data tracks chain size in a simple way.

**UMAP of the scattering ensemble.** A non linear alternative to the PCA panel above, useful when the variation in scattering curves is not well captured by a straight line projection.

**A local sensitivity derivative.** How much intensity changes per unit change in R_g, at fixed q, a direct measure complementing the correlation panel.

**Shannon entropy of the size distribution per force field.** One number per force field summarising how broad or narrow its sampled size range is. Higher entropy means a wider, less sharply peaked range of sizes.

**Representative structures.** Pulls out actual frames closest to chosen target sizes and shows their individual scattering and P of r curves directly, alongside the aggregate statistics.

## What the script does

### `T3_supplementary_S1-S8_sensitivity_and_dimensionality.py`
Generates all eight panels described above in one run.
Needs `rg.xvg` and per frame scattering files for each force field.

## What you need installed

`numpy`, `matplotlib`, `scikit learn`, `umap learn`, `tqdm`
