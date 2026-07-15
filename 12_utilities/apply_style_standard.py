#!/usr/bin/env python3
"""
apply_style_standard.py

Walks every .py file in the repo and:
  1. Inserts/updates a matplotlib rcParams block right after the imports,
     setting axis label size to 15 and legend size to 9 (this becomes the
     default for every xlabel/ylabel/legend call that doesn't hardcode its
     own fontsize).
  2. Finds any xlabel/ylabel call that HARDCODES a fontsize and forces it
     to 15 (a hardcoded value would otherwise silently override rcParams).
  3. Finds any legend() call that hardcodes a fontsize and forces it to 9.

Only touches files that import matplotlib. Writes a .bak backup of every
file it changes. Prints a report at the end.
"""
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
RC_BLOCK = (
    "\n# --- repo wide plot style standard ---\n"
    "plt.rcParams['axes.labelsize'] = 15\n"
    "plt.rcParams['legend.fontsize'] = 9\n"
    "# --- end plot style standard ---\n"
)

XLABEL_RE = re.compile(r"(\.set_[xy]label\([^)]*?)fontsize\s*=\s*\d+")
XLABEL_RE2 = re.compile(r"(plt\.[xy]label\([^)]*?)fontsize\s*=\s*\d+")
LEGEND_RE = re.compile(r"(\.legend\([^)]*?)fontsize\s*=\s*\d+")

changed = []
skipped = []

for path in sorted(ROOT.rglob("*.py")):
    if path.name == "apply_style_standard.py":
        continue
    text = path.read_text(errors="ignore")
    if "matplotlib" not in text and "import matplotlib" not in text and "plt." not in text:
        skipped.append(str(path.relative_to(ROOT)))
        continue

    original = text

    # 1. force any hardcoded label/legend fontsize to the standard
    text = XLABEL_RE.sub(lambda m: m.group(1) + "fontsize=15", text)
    text = XLABEL_RE2.sub(lambda m: m.group(1) + "fontsize=15", text)
    text = LEGEND_RE.sub(lambda m: m.group(1) + "fontsize=9", text)

    # 2. insert rcParams block once, right after the last top-level import line
    if "axes.labelsize" not in text and "import matplotlib.pyplot as plt" in text:
        lines = text.split("\n")
        last_import_idx = 0
        for i, line in enumerate(lines):
            if line.startswith("import ") or line.startswith("from "):
                last_import_idx = i
        lines.insert(last_import_idx + 1, RC_BLOCK)
        text = "\n".join(lines)

    if text != original:
        path.with_suffix(".py.bak").write_text(original)
        path.write_text(text)
        changed.append(str(path.relative_to(ROOT)))

print(f"Changed {len(changed)} files:")
for c in changed:
    print(" ", c)
print(f"\nSkipped {len(skipped)} files with no matplotlib usage.")
