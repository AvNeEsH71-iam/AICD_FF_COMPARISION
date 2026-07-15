# SAXS Ensemble Decomposition, Levels L1 through L10

One single averaged scattering curve hides the fact that a disordered protein ensemble is really a mixture of many different shapes. This series of scripts answers the question, which part of the ensemble is actually responsible for what we see in the scattering data, by splitting simulation frames into physically meaningful groups, by size, shape, structure, and so on, and computing scattering separately within each group. The scripts start simple at L1 and get progressively more detailed up to L10. All of them read from a shared folder layout, one folder per force field, each containing `rg.xvg`, `re.xvg`, `ss_fraction.xvg`, and a folder of per frame scattering files.

## L1, splitting by size

Splits frames into three groups, compact, meaning R_g below the average minus one standard deviation, intermediate, and expanded, meaning R_g above the average plus one standard deviation. Plots scattering, Kratky curves, and population fractions for each group. This is the simplest and easiest to interpret split, and it directly tests whether the overall scattering curve is a genuine mixture of different sized states or dominated by just one.

## L2, splitting by secondary structure

Classifies frames as helix rich, mixed, or coil rich, and computes scattering for each class, along with a PCA of the scattering curves themselves, coloured by structure content and by size. This tests whether the shape of the scattering curve is connected to local structure independently of overall size.

## L3, splitting by shape

Computes the gyration tensor for every frame and derives standard shape descriptors, asphericity, acylindricity, and relative shape anisotropy. Frames are classified as spherical, prolate, meaning rod like, or oblate, meaning disc like, which is rare for a disordered protein. This distinguishes an expanded but round conformation from an expanded and elongated one, something a single R_g value cannot tell you.

## L4, combining size and shape

Puts L1 and L3 together into four groups, compact and spherical, compact and elongated, expanded and spherical, expanded and elongated, with a two dimensional density map, a free energy landscape, and per group scattering curves.

## L5, free energy landscapes

Builds full two dimensional free energy maps in size versus stretch, and in size versus shape, finds the low energy basins, and reports each basin's population, a representative frame, and its average scattering curve.

## L6, splitting by agreement with experiment

The most directly experimental part of the decomposition. Every frame's individual scattering curve is compared to real experimental data using chi squared, then frames are sorted into the best matching ten percent, the middle group, and the worst matching ten percent. Comparing size, shape, and structure content across these three groups shows what the experimentally supported part of the ensemble actually looks like, versus the part experiment disfavours.

## L7, L8, and L9, PCA, contact maps, and force field overlap

Three related analyses in one script. L7 runs PCA directly on the raw coordinates and colours the resulting free energy landscape by structure type. L8 compares average contact maps between different conformational states. L9 measures how much the three force fields actually overlap with each other in size, stretch, and shape space, using both a classic statistical distance and an earth mover style distance.

## L10, transition networks

Defines discrete size based states, the same three used in L1, and builds an empirical transition probability map showing how often the chain moves from one state to another between consecutive frames. Reports how long the chain typically stays in each state and draws a simple kinetic network diagram, then compares this kinetic behaviour across force fields.

## The shared input layout

```
charmm36m/            (or amber99sb_ildn/, amber99sb_disp/)
├── rg.xvg            R_g over time, from gmx gyrate
├── re.xvg            R_ee over time
├── ss_fraction.xvg   time, helix fraction, sheet fraction, coil fraction, ppii fraction
├── protein_only.gro and protein_only.xtc   only needed for L7, L8, and L9
└── crysol_outputs/
    └── frame0.int, frame1.int, and so on, one scattering profile per frame
```

`experimental_saxs.dat`, with columns q, intensity, and error, is only needed for L6.

## What you need installed

`numpy`, `scipy`, `matplotlib`, `scikit learn`, `tqdm`, `networkx` for L10, and `MDAnalysis` for L7, L8, and L9. Everything is written to a `saxs_results/` folder.
