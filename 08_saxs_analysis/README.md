# 08 Small Angle X ray Scattering Analysis

This is the experimental reality check for the whole project. Small angle X ray scattering, usually shortened to SAXS, measures the average shape of a protein in solution directly, with no need to crystallise it first, which makes it exactly the right kind of measurement to validate a disordered protein ensemble against. This folder computes scattering profiles from each force field's simulated ensemble, using structure factor calculations already run on individual frames, and analyses, decomposes, and validates them in a lot of depth.

## The physics behind it

**Scattering intensity.** SAXS measures scattered X ray intensity as a function of momentum transfer q, which depends on the scattering angle and the X ray wavelength. For a solution of randomly oriented, identical particles, the intensity is the orientation averaged Fourier transform of how scattering density is arranged inside the particle. CRYSOL computes this for a given atomic structure, and running it across every frame of a simulation gives an ensemble of intensity curves that this repository then averages and analyses.

**Guinier analysis.** At low q, meaning q times R_g is smaller than about 1.3, scattering intensity from any shape follows a simple universal relationship.

$$
\ln I(q) \approx \ln I(0) - \frac{R_g^2}{3} \, q^2
$$

A straight line fit of the log of intensity against q squared, over the valid low q range, gives both R_g and the forward scattering I of zero directly, with no structural model needed at all.

**Kratky plot, the classic fingerprint of a disordered protein.** Plotting q squared times intensity against q tells folded and disordered proteins apart at a glance. A folded, globular protein gives a bell shaped curve that falls back toward zero at high q. A fully disordered chain gives a curve that keeps rising or flattens into a plateau instead, because a random coil looks similar at every length scale rather than having one characteristic size. The dimensionless version of this plot removes the dependence on overall size and concentration, so ensembles from different force fields can sit on the same axes.

**Porod analysis.** At high q, intensity falls off as a power law. An exponent near 4 is the classic signature of a sharp, globular particle. IDPs typically show a shallower exponent closer to 2, which matches the Gaussian chain limit.

**The pair distance distribution, P of r.** This is the real space partner of the intensity curve, obtained through an indirect Fourier transform.

$$
P(r) = \frac{r^2}{2\pi^2} \int I(q) \, q^2 \, \frac{\sin(qr)}{qr} \, dq
$$

P of r is zero at r equals zero and at the maximum particle size, and its shape tells you about overall geometry. A symmetric, single peaked curve suggests something compact. A curve with a long tail toward large r suggests something extended and disordered.

**Comparing to real experimental data.** Once real experimental scattering data is available, the standard way to check agreement is a scaled chi squared comparison, with the scale factor fitted so the computed and measured curves sit on the same absolute scale.

$$
\chi^2 = \frac{1}{N} \sum_i \frac{\left( I_{exp}(q_i) - c \cdot I_{calc}(q_i) \right)^2}{\sigma_{exp}(q_i)^2}
$$

## What lives in each subfolder

| Subfolder | What it holds |
|---|---|
| `decomposition_levels_L1-L10/` | Ten increasingly detailed ways of splitting the ensemble into subpopulations, by size, shape, structure, agreement with experiment, and kinetics between states, computing SAXS separately for each one |
| `figure_series_tier1_rg_resolved/` | Heatmaps showing how the scattering curve changes as a function of chain size |
| `figure_series_tier2_experimental_validation/` | The chi squared comparison against real experimental data |
| `figure_series_tier3_supplementary/` | Smaller, more exploratory checks of how much information the scattering curve carries about chain size |
| `per_forcefield_saxs_processing/` | Small, force field specific scripts written early in the project for averaging and comparing SAXS curves |
| `crysol_frame_sorting_toolkit_CoE/` | A separate toolkit for sorting simulation frames into bins and generating averaged scattering spectra per bin |

## Two general scripts in this folder

### `saxs_guinier_kratky_porod_pr_analysis.py`
The full single ensemble workup, Guinier fit, standard and dimensionless Kratky plots, Porod exponent, P of r with an automatic maximum size search, and two independent molecular weight estimates.
Needs `average.int` in the standard three column ATSAS format.

### `saxs_md_rg_validation_and_dimensionality_reduction.py`
Cross checks the R_g from the SAXS Guinier fit against the R_g measured directly from simulation, estimates the Flory exponent, and computes a theoretical scattering curve for an ideal chain to compare against the real, atomistic profile.
Needs `average.int`, `rg.xvg`, `pc1_pc2.xvg`, `ree.xvg`, and `hbnum.xvg`.

## What you need installed

`numpy`, `pandas`, `scipy`, `matplotlib`, `MDAnalysis` for a couple of scripts, `scikit learn` and `umap learn` for dimensionality reduction, `tqdm` for progress bars, and `networkx` for the transition network script
