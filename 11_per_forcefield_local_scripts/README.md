# 11 Per Force Field Local Scripts

Unlike every other folder in this repository, which loop over all three force fields from a shared parent folder, the scripts here are meant to be run from inside one force field's own simulation folder, expecting to find `rg.xvg` and `dssp.dat` right there in the same folder. These were the first analysis scripts written, before the cross force field pipelines in the earlier numbered folders existed, and they are kept here for reference and reuse.

A quick update on how this folder is organised. Three scripts, the R_g and R_ee histogram plot, the DSSP heatmap, and the script that generates the structure fraction file, turned out to be byte for byte identical across all three force fields, since none of them actually contain anything specific to one force field. Those three now live once in `shared/` instead of being copied three times, and you can run that same shared copy from inside whichever force field's folder you happen to be working in.

Two other scripts, the stacked conformational ensemble plot and the structure versus size plot, genuinely differ between force fields, sometimes because one version is an earlier draft and one is a more polished rewrite, so those were left exactly as they were, one copy per force field, nothing merged and nothing removed.

## The physics behind it

**Size histograms.** Publication styled R_g and R_ee histograms, the same underlying definitions as in `01_structural_ensemble/`.

**Stacked structure versus size plots.** Each frame's DSSP letter is classified into nine categories, alpha helix, 3 ten helix, pi helix, beta strand, beta bridge, turn, bend, polyproline II, and coil. The population fraction of each category is computed per residue and, in the stacked ensemble scripts, cross tabulated against size bin, showing how structure content shifts as the chain becomes more compact or more expanded.

**DSSP heatmaps.** A direct residue against frame image of the raw DSSP letter matrix, the most unfiltered way to look at structure over the whole simulation with no averaging at all.

**Generating the structure fraction file.** For every frame, computes helix fraction, sheet fraction, coil fraction, and polyproline II fraction from the DSSP letters, and writes them as columns. This is the file the SAXS decomposition scripts in `08_saxs_analysis/` expect.

## What is in each folder

### `shared/`
`rg_ree_distribution_histograms.py`, `dssp_ensemble_heatmap.py`, and `make_ss_fraction.py`, one copy each, usable from inside any force field's folder.

### `Amber99-DISP/`
`conformational_ensemble_stacked_v1.py`, an earlier draft, `conformational_ensemble_stacked_v2.py`, the more polished rewrite, and `secondary_structure_vs_rg_binned.py`.

### `Amber99SB-ILDN/`
`conformational_ensemble_stacked.py`, matching the polished v2 version above.

### `Charmm36/`
`conformational_ensemble_stacked.py`, again matching the polished v2 version, plus its own version of `secondary_structure_vs_rg_binned.py`, which is genuinely different from the Amber99SB DISP one, not just a renamed copy.

## What each folder needs

`rg.xvg`, `ree.xvg`, `dssp.dat`, and, once generated, `ss_fraction.xvg`, all sitting inside that same force field's own folder.

## What you need installed

`numpy`, `matplotlib`, and `pandas` for the earlier draft ensemble script only
