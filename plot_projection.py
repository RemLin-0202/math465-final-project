"""3D scatter plot of three chosen coordinates (a naive coordinate projection).

Coordinates are numbered 1..6:
    1 = x   2 = y   3 = z   4 = px   5 = py   6 = pz

Edit the settings below and rerun:
    python plot_projection.py
"""

import matplotlib.pyplot as plt
import pandas as pd

# ---------------- settings ----------------
AXES = (4,5,6)                          # three coordinate numbers from 1..6
DATA_FILE = "new_big_results_centered.csv"  # or new_big_results_centered.csv
CONVERGED_ONLY = True                     # False: plot all rows (1M points, slow)
POINT_SIZE = 2
SAVE_AS = None                            # e.g. "projection_123.png"; None = don't save
# ------------------------------------------

COORDS = ["x", "y", "z", "px", "py", "pz"]


def main():
    if len(AXES) != 3 or not all(1 <= a <= 6 for a in AXES):
        raise SystemExit("AXES must be three numbers from 1 to 6")
    cols = [COORDS[a - 1] for a in AXES]

    df = pd.read_csv(DATA_FILE)
    if CONVERGED_ONLY:
        df = df[df["converged"] == 1]
    print(f"Plotting {len(df)} points: {cols}")

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(df[cols[0]], df[cols[1]], df[cols[2]],
               s=POINT_SIZE, color="#257de0", alpha=0.6, linewidths=0)
    ax.set_xlabel(cols[0])
    ax.set_ylabel(cols[1])
    ax.set_zlabel(cols[2])
    which = "converged points" if CONVERGED_ONLY else "all points"
    ax.set_title(f"{which}: ({', '.join(cols)})  —  {DATA_FILE}")
    fig.tight_layout()

    if SAVE_AS:
        fig.savefig(SAVE_AS, dpi=150)
        print(f"Saved {SAVE_AS}")
    plt.show()


if __name__ == "__main__":
    main()
