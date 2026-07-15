# CRYSOL Frame Sorting Toolkit

A note on where this came from. This small command line toolkit was found inside the original SAXS folder with a working directory path pointing to a collaborator's own computer, so this is Dr Nabanita Mandal's own frame sorting and SAXS generation toolkit, kept here as its own separate piece rather than merged into the rest of the per force field scripts, both to keep authorship clear and because it does the same basic idea, bin frames and average their scattering, in a different, interactive way that is still worth having alongside the rest.

## What it actually does

Given a trajectory that already has scattering profiles computed per frame, plus an R_g file and a DSSP file, this toolkit sorts frame numbers into physically meaningful bins and, optionally, computes the bin averaged scattering spectrum for each bin, the same basic idea as the L1 script in the decomposition folder, but written as a small, dependency free, interactive tool.

## The physics behind it

**Sorting by size.** Reads the R_g file, rounds each frame's size to the nearest whole Angstrom, and groups frame numbers by that value, writing an index file plus a small file listing each size value and how many frames fall into it, the same information as an R_g histogram, in a format GROMACS tools can read directly.

**Generating scattering per size group.** For each size group found above, averages the matching per frame scattering files and writes one file per group.

**Sorting by secondary structure.** Reads the DSSP file, works out what percentage of residues are not simple coil for each frame, and groups frames into ten percentage wide bins, from zero to ninety percent structured.

## The files

**`Central.py`** is the interactive entry point, run it and answer the prompts.
**`Parameters.py`** is the only file you need to edit before use, set the working directory, the total frame count, and the peptide length, which is 35 for AICD.
**`Scripts/Rg_frame_sort.py`** sorts frames by size.
**`Scripts/SAXS_spec_gen.py`** generates the averaged scattering spectrum per size bin.
**`Scripts/Sec_frame_sort.py`** sorts frames by secondary structure content.

## What it needs

An R_g file from `gmx gyrate`, with a header length assumption you should check against your own GROMACS version, a DSSP file, and per frame scattering files, all inside the folder you set in `Parameters.py`.

## What you need installed

`numpy` only

## How to run it

```bash
# first edit Parameters.py to set the working directory, frame count, and peptide length
python Central.py
```
