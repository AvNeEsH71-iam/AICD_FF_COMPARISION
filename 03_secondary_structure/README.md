# 03 Secondary Structure

This is where the three force fields disagree the most. Depending on which one you pick, AICD can look like it has a lot of helix, almost no helix at all, or a strong preference for a looser structure called polyproline II. These scripts compute, plot, and compare that behaviour.

## The concept behind it

**DSSP.** DSSP is an algorithm that looks at the hydrogen bonding pattern and backbone geometry of each residue, frame by frame, and assigns it a letter code describing what kind of local structure it is in.

| Code | Meaning |
|---|---|
| H | alpha helix |
| G | 3 ten helix |
| I | pi helix |
| E | beta strand |
| B | isolated beta bridge |
| T | turn |
| S | bend |
| P | polyproline II |
| C or ~ | coil, no clear structure |

For a genuinely disordered protein, we expect most of the population to sit in coil, turn, and polyproline II, with only occasional and short lived helix or strand. If a force field shows a lot more helix or strand than that, it is a sign the force field is pulling the chain toward structure that probably is not really there.

**Per residue propensity.** For a residue i and a structure type such as helix, we simply count how often that residue is in that structure type across the whole simulation.

$$
propensity_X(i) = \frac{1}{T} \sum_t \mathbb{1} \left[ \, dssp(i,t) \in X \, \right]
$$

Plotting this across the sequence for all three force fields shows exactly which parts of the chain each force field prefers to structure.

**Normalising one force field against another.** To turn "how much more helix does force field A show than force field B" into one clean number, we compute a simple ratio using a chosen reference force field, usually Amber99SB ILDN.

$$
ratio_X(i) = \frac{propensity_X^{FF}(i)}{propensity_X^{reference}(i)}
$$

A ratio of 1 means identical behaviour to the reference. A ratio above 1 means that force field favours that structure type more. This is exactly how numbers such as a big percentage increase in helix content get calculated.

## What each script does

### `per_residue_ss_propensity_all_FF.py`
Plots helix, strand, and coil propensity across the sequence for all three force fields on one graph.
Needs `dssp.dat` for each force field.

### `ss_content_timeseries_and_convergence.py`
Plots the whole chain structure content over time, a per residue heatmap, and a rolling window check for whether the structure content has settled down.
Needs `ss_occupancy.xvg` and or `dssp.dat`.

### `ss_normalization_relative_to_reference_FF.py`
Normalises all three force fields' propensities against a chosen reference force field, producing the bar chart and per residue ratio comparisons described above.
Needs `dssp.dat` for each force field.
Output goes to `output_analysis/14_ss_normalization/`.

## What you need installed

`numpy`, `matplotlib`, `pandas`
