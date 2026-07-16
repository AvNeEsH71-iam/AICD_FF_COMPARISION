# 06 Hydrogen Bonds and Their Convergence

Internal hydrogen bonds are the actual mechanism behind why some force fields squeeze the chain too tightly. A force field with a spuriously strong hydrogen bonding preference will show both a higher hydrogen bond count and a smaller radius of gyration at the same time. These two scripts measure that count and then subject it to one of the most careful statistical checks in the whole repository, because a claim like "this force field makes twenty percent more hydrogen bonds" is only meaningful if both distributions are actually properly sampled.

## The chemistry behind it

**Counting hydrogen bonds.** A hydrogen bond is usually defined geometrically, the distance between the donor and acceptor heavy atoms has to be below roughly 3.5 Angstroms, and the angle between them has to be close to straight, above roughly 150 degrees. `gmx hbond` checks this every frame and reports the count over time.

**Why convergence matters so much here.** Forming and breaking a hydrogen bond, especially a salt bridge, is often one of the slowest things that happens in a small disordered peptide simulation. It can be a genuinely rare event compared to how fast the backbone wiggles around. That means hydrogen bond statistics are more likely than most observables to be under sampled, so this folder runs a full battery of checks.

1. Plot the raw count over time and look at whether it drifts or stays flat
2. Estimate the integrated autocorrelation time, which tells you how many frames you need before you get a genuinely new, independent sample, and from that estimate the true effective sample size
3. Block averaging, splitting the trajectory into growing chunks and watching the error bar plateau once the chunks are longer than the correlation time
4. A split half comparison, checking whether the first half of the trajectory and the second half look like they came from the same distribution
5. Formal statistical stationarity tests, which check more rigorously than a simple visual glance whether the trajectory has a stable mean over time
6. A rolling window mean and standard deviation, to catch slow drifts that a single overall average would hide
7. A comparison between force fields using both a classic statistical test and an information theoretic distance measure that stays well behaved even when two distributions only partly overlap

## What each script does

### `hbond_count_and_distribution.py`
Plots the hydrogen bond count over time and its distribution for each force field, and notes that over compaction in one force field is often explained directly by this plot.
Needs `hbnum.xvg` for each force field.
Output goes to `output_analysis/06_hbonds/`.

### `hbond_seven_test_convergence_suite.py`
Runs the full seven test convergence battery described above, plus a combined dashboard figure.
Needs `hbnum.xvg` for each force field.
Usage example: `python hbond_seven_test_convergence_suite.py --dirs Charmm36 Amber99-DiSP Amber99SB-ILDN --output hbond_output/ --dt_ps 10`

## What you need installed

`numpy`, `scipy`, `pandas`, `matplotlib`, and `statsmodels` for the formal stationarity tests, though the script will skip those specific tests gracefully if `statsmodels` is not installed
