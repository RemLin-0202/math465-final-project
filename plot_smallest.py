"""Save plot_lobe.py figures for the 15 smallest nonzero eigenvalues.

Zero eigenvalues are skipped (their eigenvectors are an arbitrary basis of the
zero eigenspace). Figures go to the folder lobes_<method>_<value>/, one per
index, named eigvec_<index>.png.

    python plot_smallest.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_lobe

EIG_FILE = "eigenvalues_mknn_10.csv"
N = 15


def main():
    vec_file = EIG_FILE.replace("eigenvalues_", "eigenvectors_")
    folder = EIG_FILE.replace("eigenvalues_", "lobes_").removesuffix(".csv")
    os.makedirs(folder, exist_ok=True)

    vals = pd.read_csv(EIG_FILE)["eigenvalue"].to_numpy()
    n_zero = int((np.abs(vals) < 1e-10 * np.abs(vals).max()).sum())
    indices = range(n_zero, n_zero + N)

    print(f"{EIG_FILE}: {n_zero} zero eigenvalues; plotting indices "
          f"{indices.start}..{indices.stop - 1}")
    for i in indices:
        fig = plot_lobe.plot(i, vec_file=vec_file)
        out = os.path.join(folder, f"eigvec_{i}.png")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        print(f"  lambda_{i} = {vals[i]:.5g}  ->  {out}")


if __name__ == "__main__":
    main()
