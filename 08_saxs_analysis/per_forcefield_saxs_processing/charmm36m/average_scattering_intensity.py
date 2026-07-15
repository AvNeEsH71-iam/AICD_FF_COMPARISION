import numpy as np
import glob

files = sorted(glob.glob("crysol_outputs/*.int"))

print(f"Found {len(files)} files")

# Read first file
data = np.loadtxt(files[0], skiprows=1)
q = data[:, 0]
sum_I = data[:, 1]

# Accumulate remaining files
for i, f in enumerate(files[1:], start=2):
    data = np.loadtxt(f, skiprows=1)
    sum_I += data[:, 1]

    if i % 1000 == 0:
        print(f"{i} files processed")

avg_I = sum_I / len(files)

np.savetxt(
    "average.int",
    np.column_stack((q, avg_I)),
    fmt="%.8e",
    header="q I(q)",
    comments=""
)

print("Saved average.int")
