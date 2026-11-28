"""PCA of the converged initial conditions, projected onto the top 3 components.

Steps
    1. Load the data and keep converged == 1 (or all rows).
    2. Re-center on this subset. The input files were centered over ALL rows,
       so the converged subset does not have mean zero by itself.
    3. SVD of the centered n x 6 matrix X = U S V^T. The rows of V^T are the
       principal directions; the variance along each is S^2 / (n - 1).
    4. Print the explained variance and the loadings, and plot the scores
       on PC1, PC2, PC3 as a 3D scatter.

Edit the settings below and rerun:
    python pca_3d.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- settings ----------------
DATA_FILE = "new_big_results_scaled.csv"  # or new_big_results_centered.csv
CONVERGED_ONLY = True                     # False: use all rows (1M points)
POINT_SIZE = 2
SAVE_AS = None                            # e.g. "pca_3d.png"; None = don't save
# ------------------------------------------

COORDS = ["x", "y", "z", "px", "py", "pz"]


def main():
    df = pd.read_csv(DATA_FILE)
    if CONVERGED_ONLY:
        df = df[df["converged"] == 1]
    X = df[COORDS].to_numpy()
    n = len(X)

    Xc = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    variance = S**2 / (n - 1)
    ratio = variance / variance.sum()
    scores = Xc @ Vt[:3].T            # n x 3 coordinates on PC1..PC3

    print(f"PCA on {n} points from {DATA_FILE}"
          f"{' (converged only)' if CONVERGED_ONLY else ''}\n")
    print("component  variance   explained  cumulative")
    for i, (v, r, c) in enumerate(zip(variance, ratio, np.cumsum(ratio)), 1):
        print(f"  PC{i}     {v:9.4f}   {r:8.2%}   {c:8.2%}")

    print("\nLoadings (principal directions, rows = components):")
    print("        " + "".join(f"{c:>8}" for c in COORDS))
    for i, row in enumerate(Vt, 1):
        print(f"  PC{i}  " + "".join(f"{v:8.3f}" for v in row))

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(scores[:, 0], scores[:, 1], scores[:, 2],
               s=POINT_SIZE, color="#257de0", alpha=0.6, linewidths=0)
    ax.set_xlabel(f"PC1 ({ratio[0]:.1%})")
    ax.set_ylabel(f"PC2 ({ratio[1]:.1%})")
    ax.set_zlabel(f"PC3 ({ratio[2]:.1%})")
    ax.set_title(f"PCA, top 3 components: {ratio[:3].sum():.1%} of variance\n"
                 f"{DATA_FILE}")
    fig.tight_layout()

    if SAVE_AS:
        fig.savefig(SAVE_AS, dpi=150)
        print(f"\nSaved {SAVE_AS}")
    plt.show()


if __name__ == "__main__":
    main()
