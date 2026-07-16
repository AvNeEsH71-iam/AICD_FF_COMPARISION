# 02 Contact Maps and Interaction Networks

While the previous folder asks how big the chain is overall, this folder asks a sharper question, which specific residues are actually touching each other, and which residues act as hubs that connect many others. This is often where the biggest differences between force fields show up, since one spurious salt bridge or backbone contact can pull the whole chain into a shape it should not really have.

## The modelling behind it

**Contact occupancy.** For two residues, we take their alpha carbon positions and check, at every simulation frame, whether the distance between them is smaller than a cutoff, usually 8 Angstroms. The occupancy is simply how often that contact is "on" across the whole simulation.

$$
occ_{ij} = \frac{1}{T} \sum_t \mathbb{1} \left[ \, |r_i(t) - r_j(t)| \leq \text{cutoff} \, \right]
$$

A value of 1 means the two residues are always in contact, a value of 0 means they never are. This calculation is written once in `contact_utils.py` and reused by all the other scripts here so that every plot uses exactly the same definition.

**Hotspot score.** Summing a residue's occupancy across the whole chain, but ignoring its immediate neighbours in sequence since those are almost always touching anyway, gives one number per residue describing how much long range contact it makes.

$$
hotspot(i) = \sum_{j \, : \, |i-j| > 2} occ_{ij}
$$

Plotting this across the sequence for all three force fields on one graph shows immediately which residues are driving each force field's long range structure, and whether the YENPTY motif behaves as a hub in one force field but not another.

**Betweenness centrality.** Turn the contact map into a network, where residues are nodes and contacts are edges. A common trick is to weight the edges so that frequent contacts count as short distances,

$$
w_{ij} = -\ln(occ_{ij})
$$

Betweenness centrality then measures, for a given residue v, how often the shortest path between two other residues has to pass through it.

$$
C_B(v) = \sum_{s \neq v \neq t} \frac{\sigma_{st}(v)}{\sigma_{st}}
$$

Here sigma st is the number of shortest paths between residues s and t, and sigma st of v is how many of those pass through v. High values mark residues that act as structural bottlenecks in the network.

**Salt bridges, hydrogen bonds, and hydrophobic contacts.** Instead of the generic alpha carbon cutoff, these are found using chemistry specific distance rules, acidic and basic side chains for salt bridges, and the classic hydrophobic residue types for hydrophobic contacts, giving a network that is easier to interpret chemically.

## What each script does

### `contact_utils.py`, a shared module, not meant to be run on its own
Holds the functions used everywhere else, loading a trajectory, computing the contact matrix, computing hotspot scores, and saving or loading a cached matrix so you never have to reread a huge trajectory file twice.

### `residue_hotspot_landscape.py`
Plots the hotspot score across the sequence, one line per force field.
Needs a topology file and trajectory per force field, or a previously cached matrix.
Output goes to `hotspot_output/`.

### `ca_contact_maps_and_difference_maps.py`
Full contact map heatmaps for each force field, plus difference maps that show exactly which pairs of residues gain or lose contact between two force fields.
Needs a `.gro` and `.xtc` file loaded through MDAnalysis.

### `circular_diagram_and_centrality_network.py` and `circular_diagram_and_centrality_network_v2.py`
Two closely related versions, kept both since they are not exact duplicates, producing a circular chord diagram of contacts and a node link network coloured by centrality, plus a side by side three way comparison.

### `saltbridge_hbond_hydrophobic_network.py`
Classifies contacts into salt bridge, hydrogen bond, and hydrophobic categories and builds the matching network.

### `advanced_interaction_network_figures.py`
Publication styled versions of the network figures above, including a ranked list of the most interactive residues.

### `betweenness_centrality_hub_network.py`
A focused script that only does the betweenness centrality analysis described above.

## What you need installed

`numpy`, `matplotlib`, `MDAnalysis`, `networkx`

## A quick note

All scripts default to an 8 Angstrom cutoff for alpha carbon contacts and expect file paths like `Amber99SB ILDN/protein_only.gro`, so edit the path dictionary at the top of each script before running it on your own data.
