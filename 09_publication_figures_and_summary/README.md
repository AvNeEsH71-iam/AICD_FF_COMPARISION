# 09 Publication Figures and Summary Tables

This is where the individual pieces from the earlier folders get pulled together into something ready to paste into a manuscript, composite figures, a summary table, and a radar style comparison chart.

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
