# Per Force Field SAXS Processing Scripts

Small, single purpose scripts written while first setting up the SAXS pipeline for each force field separately, before the more general decomposition and figure tier framework existed. Kept and organised here so you can still trace exactly how the earliest per force field SAXS numbers were produced. For new work, prefer the general framework in the decomposition and figure tier folders.

## charmm36m folder

**`average_scattering_intensity.py`** loads every per frame scattering file and averages them into one ensemble curve, the quantity later scripts treat as `average.int`.

**`pr_distribution_from_gnom_output.py`** reads a GNOM format file to extract P of r, and separately reads a rebinned experimental file to compare intensity, Kratky, and P of r side by side against experiment. Needs a GNOM output file, a rebinned experimental data file, and hard coded experimental reference values that should be edited before reuse.

**`rg_saxs_intensity_correlation.py`** computes, per q value, the correlation between R_g and scattering intensity, an early version of the tier three supplementary correlation panel.

**`rg_binned_saxs_2A_bins.py`** bins frames into two Angstrom wide size windows and averages scattering per bin, a coarser early version of the tier one heatmaps.

**`rg_binned_saxs_quartiles.py`** does the same thing but splits by size quartile instead of a fixed bin width.

**`batch_convert_xvg_angstrom_to_nm.py`** rescales every column except time in every `.xvg` file in the current folder from Angstroms to nanometres, useful when GROMACS output and experimental conventions disagree on units.

## amber99sb_disp and SAXS_DISP_variant folders

Both contain their own `pr_distribution_from_gnom_output.py`, close variants of the CHARMM36m version above, adapted for that force field's own experimental comparison file names and unit conventions.

## What you need installed

`numpy`, `matplotlib`, `scipy`, `tqdm`
