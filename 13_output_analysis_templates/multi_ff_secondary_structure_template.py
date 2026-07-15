#!/usr/bin/env python3
"""
MULTI-FORCE FIELD SECONDARY STRUCTURE COMPARISON
=================================================
Compare SS content across: Amber99-DiSP, Amber99SB-ILDN, Charmm36
Run AFTER generating ss_occupancy.xvg for each force field.
"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# --- repo wide plot style standard ---
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 9
# --- end plot style standard ---


FF_DIRS = {
    "Charmm36":       "Charmm36/",
    "Amber99-DiSP":   "Amber99-DiSP/",
    "Amber99SB-ILDN": "Amber99SB-ILDN/",
}
SS_FILE = "ss_occupancy.xvg"
SS_TYPES = ["Coil", "α-Helix", "3₁₀-Helix", "β-Sheet", "Turn", "Bend"]

def read_xvg(path):
    x_data, y_cols, ylabels = [], [], []
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("@ s") and "legend" in s:
                ylabels.append(s.split('"')[1] if '"' in s else s.split()[-1])
            if s.startswith("#") or s.startswith("@"): continue
            parts = s.split()
            if len(parts) >= 2:
                try:
                    vals = [float(v) for v in parts]
                    x_data.append(vals[0]); y_cols.append(vals[1:])
                except: pass
    return np.array(x_data), np.array(y_cols), ylabels

results = {}
for ff, fdir in FF_DIRS.items():
    path = fdir + SS_FILE
    try:
        t, y, labels = read_xvg(path)
        row_sums = y.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        y_pct = y / row_sums * 100
        results[ff] = {"t": t, "y_pct": y_pct, "labels": labels}
        print(f"  Loaded {ff}: {len(t)} frames")
    except FileNotFoundError:
        print(f"  [!] {path} not found")

# Comparison bar plot
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(SS_TYPES))
width = 0.8 / len(results)
for i, (ff, data) in enumerate(results.items()):
    means = [data["y_pct"][:, j].mean() if j < data["y_pct"].shape[1] else 0
             for j in range(len(SS_TYPES))]
    ax.bar(x + i * width - 0.4 + width / 2, means, width * 0.9,
           label=ff, alpha=0.85)

ax.set_xticks(x); ax.set_xticklabels(SS_TYPES, rotation=20)
ax.set_ylabel("Mean SS Content (%)")
ax.set_title("Secondary Structure Comparison Across Force Fields")
ax.legend()
plt.tight_layout()
plt.savefig("multi_ff_ss_comparison.png", dpi=150, bbox_inches="tight")
print("Saved: multi_ff_ss_comparison.png")
