import glob
import os

# =========================
# SETTINGS
# =========================
input_pattern = "*.xvg"     # all xvg files in folder
scale_factor = 10         # Angstrom -> nm

# =========================
# PROCESS FILES
# =========================
xvg_files = glob.glob(input_pattern)

if not xvg_files:
    print("No .xvg files found!")
    exit()

for file in xvg_files:
    print(f"Processing: {file}")

    out_file = file.replace(".xvg", "_nm.xvg")

    with open(file, "r") as fin, open(out_file, "w") as fout:
        for line in fin:
            # keep headers unchanged
            if line.startswith("#") or line.startswith("@"):
                fout.write(line)
                continue

            cols = line.split()

            # skip empty/malformed lines
            if len(cols) < 2:
                continue

            try:
                # scale ONLY first column (x-axis)
                cols[0] = str(float(cols[0]) * scale_factor)

                fout.write("  ".join(cols) + "\n")

            except ValueError:
                # in case of weird formatting
                fout.write(line)

    print(f"Saved: {out_file}")

print("\nDone: all files converted to nm.")
