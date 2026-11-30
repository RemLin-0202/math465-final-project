"""3D scatter plot of three chosen coordinates (a naive coordinate projection).

Coordinates are numbered 1..6:
    1 = x   2 = y   3 = z   4 = px   5 = py   6 = pz

DATA_FILE can be the scaled center.py output (dimensionless) or the raw
new_big_results.csv (cm, MeV/c); the data are plotted as they are in the file.

Edit the settings below and rerun:
    python plot_projection.py
"""

import matplotlib.pyplot as plt
import pandas as pd

# ---------------- settings ----------------
AXES = (1,2,3)                          # three coordinate numbers from 1..6
DATA_FILE = "centered_results.csv"        # center.py output, or raw new_big_results.csv
CONVERGED_ONLY = True                     # False: plot all rows (1M points, slow)
POINT_SIZE = 2
SAVE_AS = None                            # e.g. "projection_123.png"; None = don't save
# ------------------------------------------

COORDS = ["x", "y", "z", "px", "py", "pz"]
# raw new_big_results.csv column -> (coordinate, unit)
RAW_COLS = {"x_cm": ("x", "cm"), "y_cm": ("y", "cm"), "z_cm": ("z", "cm"),
            "px_MeV_c": ("px", "MeV/c"), "py_MeV_c": ("py", "MeV/c"),
            "pz_MeV_c": ("pz", "MeV/c")}


def load_coords(path):
    """Read the six coordinates from either kind of file, without rescaling.

    Accepts the scaled center.py output (columns x, ..., pz; dimensionless) or
    the raw data (columns x_cm, ..., pz_MeV_c; cm and MeV/c). Returns a frame
    with columns x, ..., pz, converged and a dict of axis labels.
    """
    header = list(pd.read_csv(path, nrows=0).columns)
    if all(c in header for c in COORDS):
        df = pd.read_csv(path, usecols=COORDS + ["converged"])
        labels = {c: c for c in COORDS}
    elif all(c in header for c in RAW_COLS):
        df = pd.read_csv(path, usecols=list(RAW_COLS) + ["converged"])
        df = df.rename(columns={k: v[0] for k, v in RAW_COLS.items()})
        labels = {name: f"{name} [{unit}]" for name, unit in RAW_COLS.values()}
    else:
        raise SystemExit(f"{path}: expected columns {COORDS} or {list(RAW_COLS)}")
    return df, labels


def main():
    if len(AXES) != 3 or not all(1 <= a <= 6 for a in AXES):
        raise SystemExit("AXES must be three numbers from 1 to 6")
    cols = [COORDS[a - 1] for a in AXES]

    df, labels = load_coords(DATA_FILE)
    if CONVERGED_ONLY:
        df = df[df["converged"] == 1]
    print(f"Plotting {len(df)} points: {cols}")

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(df[cols[0]], df[cols[1]], df[cols[2]],
               s=POINT_SIZE, color="#257de0", alpha=0.6, linewidths=0)
    ax.set_xlabel(labels[cols[0]])
    ax.set_ylabel(labels[cols[1]])
    ax.set_zlabel(labels[cols[2]])
    which = "converged points" if CONVERGED_ONLY else "all points"
    ax.set_title(f"{which}: ({', '.join(cols)})  —  {DATA_FILE}")
    fig.tight_layout()

    if SAVE_AS:
        fig.savefig(SAVE_AS, dpi=150)
        print(f"Saved {SAVE_AS}")
    plt.show()


if __name__ == "__main__":
    main()
