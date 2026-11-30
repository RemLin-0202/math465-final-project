"""3D scatter colored by eigenvector INDEX from an eigenvectors file (graph.py).

Only points where the eigenvector is nonzero are plotted.

Coordinates are numbered 1..6:  1 = x  2 = y  3 = z  4 = px  5 = py  6 = pz
Blue = negative, gray = 0, red = positive.

    python plot_lobe.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

VEC_FILE = "eigenvectors_mknn_10.csv"   # output of graph.py
INDEX = 55
DATA_FILE = "centered_results.csv"
AXES = (1, 2, 3)

COORDS = ["x", "y", "z", "px", "py", "pz"]
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#257de0", "#e5e5e5", "#ec4647"])


def plot(index, vec_file=VEC_FILE, data_file=DATA_FILE):
    """Return the figure for eigenvector `index`."""
    vecs = pd.read_csv(vec_file, usecols=["row", f"v{index}"])
    v_all = vecs[f"v{index}"].to_numpy()
    keep = np.abs(v_all) > 1e-10 * np.abs(v_all).max()
    v = v_all[keep]
    df = pd.read_csv(data_file).iloc[vecs["row"][keep]]
    order = np.argsort(np.abs(v))            # largest |v| drawn last, on top
    v, df = v[order], df.iloc[order]
    cols = [COORDS[a - 1] for a in AXES]
    lim = np.abs(v).max()

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(df[cols[0]], df[cols[1]], df[cols[2]], c=v, cmap=DIVERGING,
                    vmin=-lim, vmax=lim, s=3, linewidths=0)
    ax.set_xlabel(cols[0])
    ax.set_ylabel(cols[1])
    ax.set_zlabel(cols[2])
    ax.set_title(f"{len(v)} points colored by eigenvector {index}  —  {vec_file}")
    fig.colorbar(sc, ax=ax, shrink=0.6, label="eigenvector entry v")
    fig.tight_layout()
    return fig


def main():
    plot(INDEX)
    plt.show()


if __name__ == "__main__":
    main()
