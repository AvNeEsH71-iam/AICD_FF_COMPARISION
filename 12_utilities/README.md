# 12 Utilities

Housekeeping scripts that work on the codebase itself, not on simulation data, running every analysis script in one go and keeping plotting style consistent across dozens of files. No physics or maths here, these are just developer convenience tools.

## What each script does

### `run_all_scripts_batch_runner.py`
Finds every `.py` file under the current folder and runs them one at a time, never in parallel, so several scripts do not fight over the same large trajectory file in memory at once. Captures the output of each script into a log file, collects any newly created files into an outputs folder, and writes a summary spreadsheet of what succeeded, what failed, and how long each one took. Skips cache folders, virtual environments, and its own output folders automatically.

Usage: `python run_all_scripts_batch_runner.py`, run from the repository root, or point it at a smaller subfolder.

### `update_matplotlib_fonts_batch.py`
Scans a whole project for plotting scripts, safely parses each one's matplotlib settings, and rewrites font sizes consistently across the entire codebase in one pass, always keeping a backup copy of anything it touches. This is essentially the same idea used to enforce the plot style standard across this whole repository, axis labels at size 15, legends and small annotations at size 9.

### `apply_style_standard.py`
The actual script used to apply the plot style standard described in the top level README across every plotting script in this repository. Safe to rerun any time, it only changes fontsize values inside label and legend calls and inserts one small settings block near the top of each file if it is missing.

### `make_notebook.py`
Empty in the original collection of scripts, kept exactly as it was, presumably meant as a placeholder for a future tool that turns these scripts into one shared notebook.

## What you need installed

`run_all_scripts_batch_runner.py` and `update_matplotlib_fonts_batch.py` only use the Python standard library.

## One thing to watch out for

Since this reorganisation moved every script into new folders, running the batch runner from the new repository root will try to execute all of them using their original file paths, which are very likely wrong now. Fix paths per script, or per folder, before doing a full batch run.
