# 09 Publication Figures and Summary Tables

This is where the individual pieces from the earlier folders get pulled together into something ready to paste into a manuscript, composite figures, a summary table, and a radar style comparison chart.

## The physics behind it

Nothing new physically, these scripts mostly call the same Guinier fit, Kratky transform, size distributions, and PCA free energy logic documented in the earlier folders, and lay the results out with consistent, publication style formatting.

The one genuinely new piece is the radar chart in `master_summary_table_and_radar_chart.py`. Each force field's set of summary numbers, mean R_g, mean R_ee, percent helix, percent coil, hydrogen bond count, is scaled onto a common zero to one range per axis and drawn as a closed shape on a circular multi axis plot, so all three force fields' overall behaviour across every metric can be compared visually in one figure instead of several separate bar charts.

## What each script does

### `publication_multipanel_figures.py`
Builds four composite figures, a SAXS characterisation panel, an ensemble panel with size distributions and structure content, a PCA and clustering panel, and a SAXS against simulation validation panel.
Needs the same files consumed by the earlier folders.
Output goes to `figures/`.

### `master_summary_table_and_radar_chart.py`
Reads every `.xvg` file directly, producing a ready to paste table in LaTeX, a six panel comparison figure, and the radar chart described above.
Needs `rg.xvg`, `ree.xvg`, and so on for each force field.
Output goes to `output_analysis/09_summary/`.

### `combined_saxs_kratky_pr_panel_amber.py`, with a matching notebook version
A focused three panel figure overlaying experimental scattering data against the Amber99SB ensembles.
Needs a rebinned experimental file, a GNOM output file, and `rg.xvg`.

## What you need installed

`numpy`, `pandas`, `scipy`, `matplotlib`. Figures are written at 300 DPI with white backgrounds, ready for manuscript submission.
