# 07 Convergence Diagnostics

Running a one microsecond simulation tells you nothing on its own about whether you have actually sampled the space of shapes a disordered protein can take. You need to show that your measured values, radius of gyration, PCA position, hydrogen bond count, have actually settled down rather than still drifting. This folder holds the general purpose tools used everywhere else in the repository for checking that.

## The physics behind it

**Autocorrelation.** Take a value over time, such as R_g of t, and subtract its average to get the fluctuation. The autocorrelation function measures how similar the fluctuation is to itself after waiting some time tau.

$$
C(\tau) = \frac{\left\langle \delta X(t) \, \delta X(t+\tau) \right\rangle}{\left\langle \delta X^2 \right\rangle}
$$

For a well behaved simulation, this should decay smoothly toward zero. If it barely decays at all, your trajectory is really just one long slow excursion rather than many independent visits to the same set of states.

**Effective sample size.** Integrating the autocorrelation function gives what is called the integrated autocorrelation time, and from that you can convert your raw frame count into the number of genuinely independent samples you actually have.

$$
\tau_{int} = 0.5 + \sum_{\tau=1}^{\infty} C(\tau), \qquad N_{eff} = \frac{N_{total}}{2 \, \tau_{int}}
$$

A common rule of thumb is that you want N effective to be at least 25, sometimes stricter studies ask for 50. Below that, error bars on your averages become unreliable, no matter how long the raw simulation nominally ran.

**Block averaging.** Split the trajectory into blocks and compute the average within each block. As the blocks get bigger, they become more independent of each other, and the standard error estimated from the block averages rises and then flattens out once the blocks are longer than the correlation time. That flat value is the honest error bar. If you just treated every single frame as independent, you would underestimate your error.

**Split half comparison.** Compare the first half of the trajectory against the second half using a standard statistical test. If the two halves look statistically indistinguishable, that supports convergence. If they look clearly different, the ensemble is probably still evolving.

**Watching the running average.** Simply plotting the cumulative average over time and checking that it is essentially flat for at least the last third of the trajectory is a simple, visual complement to the more formal tests above.

## What each script does

### `general_autocorrelation_convergence_analysis.py`
The reference implementation of the autocorrelation, effective sample size, block averaging, and split half test battery, applied mainly to R_g but easy to adapt to any single column file.
Needs `rg.xvg` per force field folder.

### `autocorrelation_convergence_maps.py`
A visual version showing the autocorrelation grid across force fields, a bar chart of the correlation time, a heatmap of effective sample size across several observables, and a plateau map showing where the true error bar settles.
Needs `rg.xvg`, `ree.xvg`, and `hbnum.xvg` per force field folder.

### `replica_convergence_charmm36m.py`
A CHARMM36m specific workup that takes advantage of having five separate replicas, checking per replica convergence, the cosine content of the first principal component, and how much the replicas overlap with each other.

## What you need installed

`numpy`, `scipy`, `pandas`, `matplotlib`

## How this connects to the hydrogen bond folder

`06_hbond_analysis/hbond_seven_test_convergence_suite.py` applies this exact same toolkit, plus a couple of extra tests, specifically to hydrogen bond counts. It lives in that folder because it is tightly tied to that one observable, but conceptually it belongs to the same family of tools as everything here.
