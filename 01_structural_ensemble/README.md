# 01 Structural Ensemble, size and shape

The most basic thing you can ask about a disordered protein is simply how big it is, and how that size changes as the chain wiggles around. These two scripts answer that for each force field and put the answers side by side.

## The BioPhysics behind it

**Radius of gyration.** For a set of atoms with mass and position, the radius of gyration measures how spread out the mass is around the centre of the chain.

$$
R_g^2 = \frac{1}{M} \sum_i m_i \left( r_i - r_{cm} \right)^2
$$

`gmx gyrate` computes this once per simulation frame. It is the single most common way people describe how compact or extended a chain is, and it is also exactly what a small angle X ray scattering experiment measures, so it connects the simulation directly to real experiments.

**End to end distance.** This is simply the distance between the first and last atom of the chain. For an ideal random chain, statistical theory predicts the relationship

$$
R_{ee}^2 \approx 6 \, R_g^2
$$

If the real relationship is far from this, it tells you the chain is not behaving like a simple random coil, maybe because part of it is locally stiff or because some part of it likes to fold back on itself.

**The Flory scaling exponent.** Polymer physics says that chain size should scale with the number of residues N in a simple power law way.

$$
R \sim b \cdot N^{\nu}
$$

The exponent nu tells you what kind of chain you are dealing with. A value near 0.33 means the chain is collapsed like a small ball. A value near 0.5 means it behaves like an ideal random walk. A value near 0.6 means it behaves like a chain that avoids touching itself, which is the classic signature of a disordered protein in a good solvent.

The script here estimates an effective nu from a single chain length using

$$
\nu_{eff} = \frac{\ln \left( \langle R_g \rangle / b_0 \right)}{\ln N}, \qquad b_0 = 0.19 \text{ nm}
$$

This is a quick estimate rather than a proper regression fit across many chain lengths, so treat the exact number with a bit of caution, but it is still very useful for ranking the three force fields against each other.

**The two dimensional free energy landscape.** Once you know the probability of finding the chain at a given combination of R_g and R_ee, you can turn that probability into an effective free energy using the standard Boltzmann relationship, shown here in reduced units.

$$
G(R_g, R_{ee}) = -\ln \left( \frac{P(R_g, R_{ee})}{P_{max}} \right)
$$

Plotting this shows you visually which combinations of size and stretch each force field actually samples, and whether it prefers one clear region or several separate ones.

## What each script does

### `rg_ree_overlay_and_flory_scaling.py`
Overlays the R_g and R_ee distributions from all three force fields on top of each other, draws the two dimensional free energy landscape for each one, and plots a bar chart comparing the effective Flory exponent against the random coil and collapsed globule reference lines.

Input needed: `rg.xvg` and `ree.xvg` for each force field folder.
Run it from the folder that contains all three force field subfolders.
Output goes to `output_analysis/01_rg_ree_flory/`.

### `rg_ree_sasa_ensemble_statistics.py`
A deeper single force field workup. It plots the running mean over time to check convergence, does block averaging, plots R_g against R_ee with the polymer theory line overlaid, makes a per residue surface exposure heatmap, and reports the higher statistical moments of the distribution such as skew and kurtosis, which describe whether the distribution leans to one side or has a heavy tail.

Input needed: `rg.xvg`, `ree.xvg`, and `sasa_residue.xvg` inside the chosen folder.
Usage example: `python rg_ree_sasa_ensemble_statistics.py --dir Charmm36/ --output output_analysis/`

## What you need installed

`numpy`, `scipy`, `pandas`, `matplotlib`
