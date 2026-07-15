#!/usr/bin/env python3

import numpy as np

with open("dssp.dat") as f:
    frames = [line.strip() for line in f if line.strip()]

out = []

for i, ss in enumerate(frames):

    n = len(ss)

    helix = sum(c in "HGI" for c in ss) / n
    sheet = sum(c in "EB"  for c in ss) / n

    # Treat everything else as coil
    coil = 1.0 - helix - sheet

    # Explicit PPII fraction
    ppii = sum(c == "P" for c in ss) / n

    out.append([i, helix, sheet, coil, ppii])

np.savetxt(
    "ss_fraction.xvg",
    np.array(out),
    fmt=["%d","%.6f","%.6f","%.6f","%.6f"],
    header="frame helix sheet coil ppii"
)

print("Wrote ss_fraction.xvg")
