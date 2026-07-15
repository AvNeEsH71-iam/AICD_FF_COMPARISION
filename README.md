# AICD Multi Force Field Analysis

This is the analysis code for a project comparing how different molecular dynamics force fields describe a small piece of a protein called AICD, the intracellular domain of the amyloid precursor protein. AICD is 35 amino acids long and it does not fold into a fixed shape. It belongs to a class of proteins called intrinsically disordered proteins, meaning it constantly wiggles between many different shapes instead of sitting in one stable structure.

Inside this 35 residue chain sits a short stretch called the YENPTY motif. Other proteins involved in Alzheimer's disease signalling grab onto this motif, so knowing whether it is exposed or buried really matters biologically.

This project was done together with the Division of Computational Chemistry at Lund University, working with Professor Marie Skepö and Dr Nabanita Mandal. Simulations were run for three force fields, Amber99SB ILDN, Amber99SB DISP, and CHARMM36m, each with several microseconds of sampling. This repository holds every script used to turn those raw simulation trajectories into the plots, tables, and numbers used in the manuscript.

## Why we even care which force field we pick

A folded protein has one main shape, so most force fields describe it reasonably well no matter which one you choose. A disordered protein like AICD has no single shape at all, it has a whole population of shapes, and different force fields disagree quite a lot about what that population actually looks like. Some force fields squeeze the chain into something too compact. Others stretch it out too much. Some invent helix structure that probably is not really there. Since the biology of AICD depends on whether the YENPTY motif is exposed, picking the wrong force field can quietly change the scientific conclusion.

This repository answers three questions for each force field, then compares the answers:

1. How big and how stretched out is the chain on average
2. What kind of local structure does it prefer, helix, sheet, or something looser like polyproline II
3. Does the resulting ensemble actually match real experimental scattering data

And underneath all of that, it also checks whether each answer is trustworthy, meaning whether the simulation ran long enough to be statistically meaningful, rather than just being a lucky or unlucky snapshot.

## How the folders are organised

| Folder | What lives there |
|---|---|
| `01_structural_ensemble/` | Chain size and shape, radius of gyration, end to end distance, Flory scaling |
| `02_contact_and_network_analysis/` | Which residues touch each other, contact maps, hotspots, interaction networks |
| `03_secondary_structure/` | Helix, sheet, and coil content per residue, and comparisons between force fields |
| `04_pca_free_energy_landscape/` | Reducing the huge conformational space down to a simple 2D map |
| `05_dynamics_and_motif_analysis/` | Correlated motion between residues, and whether the YENPTY motif is exposed to solvent |
| `06_hbond_analysis/` | Internal hydrogen bonding, plus a thorough statistical convergence check |
| `07_convergence_diagnostics/` | General tools to check whether a simulation has actually settled down |
| `08_saxs_analysis/` | Everything to do with small angle X ray scattering, from basic curves to a full ensemble decomposition |
| `09_publication_figures_and_summary/` | Journal ready composite figures and summary tables |
| `10_force_field_comparison/` | Fast, simple overlay plots for a quick three way comparison |
| `11_per_forcefield_local_scripts/` | Scripts meant to be run from inside one force field's own folder |
| `12_utilities/` | Housekeeping tools, batch running scripts and keeping plot fonts consistent |
| `13_output_analysis_templates/` | Ready made templates waiting on data that was not available yet when they were written |

Every folder has its own README explaining what the code does, the physics behind it, and exactly which input files it needs. `FILE_MAPPING.md` in this folder tells you which original file every renamed script came from, so nothing is hidden.

## The input files most scripts expect

Most scripts do not read raw trajectories directly. They read the plain text files that GROMACS produces once you have already run its analysis tools.

| File | Made by | What it holds |
|---|---|---|
| `rg.xvg` | `gmx gyrate` | Radius of gyration over time |
| `ree.xvg` | a custom `gmx distance` call | End to end distance over time |
| `sasa.xvg`, `sasa_residue.xvg` | `gmx sasa` | Solvent exposed surface area |
| `hbnum.xvg` | `gmx hbond` | Number of internal hydrogen bonds over time |
| `dssp.dat` | `gmx dssp` | Secondary structure letter code per residue per frame |
| `eigenval.xvg`, `eigenvec.trr`, `pc1_pc2.xvg` | `gmx covar` and `gmx anaeig` | Principal component analysis output |
| `.gro` and `.xtc` files | GROMACS | Used directly by scripts built on MDAnalysis |
| `average.int` and per frame `.int` files | CRYSOL | Computed scattering intensity |
| GNOM `.out` files | GNOM | Real space pair distance distribution |

## Plot style used across the whole repository

Every plotting script in this repository follows one consistent style so that all figures look like they belong together. Axis labels are always size 15. Legends, small in plot annotations, and frame count notes are always size 9. Residue name labels around circular network diagrams are size 15 so they stay readable. If you add a new plotting script, please follow the same convention.

## How to actually run this

Nothing in this reorganisation rewrote any analysis logic. Scripts still contain paths from the original working setup, so before running anything:

1. Open the script and point its file paths at your own `.xvg`, `.gro`, `.xtc`, or `.dat` files.
2. Run it from whichever folder makes its relative paths correct, each script's own README says which folder that is.
3. Outputs land in a script specific subfolder such as `output_analysis/` or `saxs_results/`.

## A note on new scripts

Any brand new script added to this repository, meaning one that was not part of the original collected scripts, asks the person running it for the input file location interactively instead of hard coding a path. This makes it easier to reuse a new script on a different force field's data without editing the source code first.

## The documentation website

Every README in this repository, including this one, doubles as a page on a proper documentation website, built with MkDocs and the Material theme. It gives you a searchable sidebar, working equation rendering, and dark mode, instead of GitHub's plain markdown viewer.

To preview it on your own machine:

```bash
pip install mkdocs mkdocs-material pymdown-extensions
mkdocs serve
```

then open `http://127.0.0.1:8000` in a browser.

To publish it for free on GitHub Pages, once this repository is pushed to GitHub:

```bash
mkdocs gh-deploy
```

That single command builds the site and pushes it to a `gh-pages` branch, and GitHub will serve it at `https://YOUR_USERNAME.github.io/AICD_MultiFF_Analysis/` within a minute or two. Remember to update the `repo_url` line near the top of `mkdocs.yml` with your actual GitHub username first.

## The interactive explorer

Alongside the documentation website, `interactive_explorer/` holds a single page dashboard for comparing all three force fields live, everything except small angle X ray scattering. Pick an observable, tick which force fields you want, and the plot updates instantly, no reloading a folder of PNG files needed. It ships with clearly labeled placeholder data so you can see it working right away, see that folder's own README for how to feed it your real results.
