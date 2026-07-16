# 13 Output Analysis Templates

Two scripts written ahead of time, before the data they need actually existed, waiting for experimental scattering data and finished structure occupancy files that were expected soon after these were written. Kept separate from the main pipelines so it is obvious which analyses are still blocked on outside data, versus ready to run right now.

## The Working Principle

### `experimental_vs_computed_saxs_template.py`
Implements the same scaled chi squared comparison described in the main SAXS folder between an experimental curve and a computed one, with the scale factor found through a bounded numerical search, since computed and measured intensities sit on different absolute scales. It then plots experiment against the scaled simulation curve on a log scale, alongside the normalised residuals. A flat, roughly zero centred residual plot with no obvious trend is the visual sign of a good fit. A residual plot with clear structure, for example systematically high at low q and low at high q, tells you exactly where in the data the force field's ensemble disagrees with experiment.

Needs an experimental data file with columns q, intensity, and optionally an error column, plus `average.int`, the computed ensemble average.

### `multi_ff_secondary_structure_template.py`
A template for comparing whole ensemble structure content, coil, alpha helix, 3 ten helix, beta sheet, turn, and bend, across all three force fields once each one's structure occupancy file is available. A simpler and faster precursor to the fuller treatment in `03_secondary_structure/`.

Needs a structure occupancy file for each force field.

## What you need installed

`numpy`, `scipy`, `matplotlib`, and `pandas` for the structure comparison template

## When to graduate a template into a real script

Once the experimental data and all three structure occupancy files actually exist, these templates work exactly as they are, just fill in the paths and run them. If you extend them further, more force fields, more structure categories, consider moving the extended version into `08_saxs_analysis/` or `03_secondary_structure/` so the one off template and the production pipeline stay clearly separate.
