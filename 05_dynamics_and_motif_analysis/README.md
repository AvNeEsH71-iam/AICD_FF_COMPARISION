# 05 Dynamics and the YENPTY Motif

Two scripts here go beyond a static snapshot of the ensemble. One asks whether distant parts of the chain move together in a correlated way. The other asks the single most biologically important question of the whole project, is the YENPTY motif actually exposed to the surrounding water, where other proteins could grab onto it.

## The Chemistry behind it

**Dynamic cross correlation.** For every alpha carbon i, take how far it wanders from its own average position at each moment, and compare that to how residue j wanders at the same moment.

$$
C_{ij} = \frac{\left\langle \Delta r_i(t) \cdot \Delta r_j(t) \right\rangle}{\sqrt{\left\langle \Delta r_i^2 \right\rangle \left\langle \Delta r_j^2 \right\rangle}}
$$

This number sits between minus one and plus one. A value near plus one means the two residues move together, in phase, which often points to a shared collective motion or a locally rigid piece of chain. A value near minus one means they move opposite to each other, for example one part compacting while another stretches out. A value near zero means their motion is basically unrelated. Even a fully disordered chain can show interesting patterns here, and comparing these patterns between force fields shows whether each one is quietly proposing a different coupling pattern across the chain, even without any stable fold.

**YENPTY motif exposure.** The YENPTY sequence, corresponding to residues 757 to 762 of the full length protein, is the exact spot that partner proteins recognise and bind. For that binding to happen at all, this motif has to be at least sometimes exposed to solvent. If a force field's ensemble buries this motif inside a tightly folded ball, that force field is implicitly predicting the wrong binding behaviour no matter how reasonable its overall size looks.

Exposure is measured with solvent accessible surface area, computed either directly through MDAnalysis or read from `gmx sasa` output, restricted specifically to the YENPTY residues. The script also computes the end to end distance of just this short motif segment, which acts as a local measure of compaction independent of the whole chain's overall size.

## What each script does

### `dynamic_cross_correlation_matrix.py`
Computes and plots the correlation matrix for each force field, plus difference maps that show where two force fields disagree the most.
Needs `.gro` and `.xtc` for each force field, loaded through MDAnalysis.
Output goes to `output_analysis/08_dccm/`.

### `yenpty_motif_solvent_exposure.py`
Computes surface exposure and local stretch specifically for the YENPTY motif and compares the resulting distributions across force fields. This is arguably the most biologically important figure in the whole project.
Needs `sasa_residue.xvg`, or `.tpr` and `.xtc` for an on the fly calculation.
Output goes to `output_analysis/07_yenpty/`.

## What you need installed

`numpy`, `scipy`, `matplotlib`, `MDAnalysis`, and its SASA analysis module, which differs slightly between MDAnalysis versions
