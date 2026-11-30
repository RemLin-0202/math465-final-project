"""PCA and Isomap on the main hull, and their comparison by residual variance.

Points: the main hull, i.e. the rows with in_main == 1 in HULL_FILE (a
components file from graph.py), taken from DATA_FILE (center.py output).

PCA: center the hull, SVD; prints explained variance and loadings, plots the
     scores on PC1-PC3.
Isomap (for each k in KS):
     1. symmetric kNN graph (j among i's k nearest OR i among j's), edges
        weighted by Euclidean length;
     2. geodesic distances D_G = all-pairs shortest paths (graph must be connected);
     3. classical MDS on D_G: B = -1/2 J D_G^2 J, embedding from the top eigenpairs;
     plots the embedding on its first 3 coordinates.
Comparison, for d = 1..MAX_DIM:
     residual variance = 1 - corr(target distances, embedding distances)^2
     with target = Euclidean distances for PCA (PCA = classical MDS on
     Euclidean distances) and geodesic distances for Isomap. If Isomap never
     does better than PCA, the hull has no detectable curvature.
     Estimated on N_PAIRS random point pairs (seeded).

Saves pca_3d.png, isomap_k<k>_3d.png and compare_pca_iso.png.

    python compare_pca_iso.py
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csgraph, csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

DATA_FILE = "centered_results.csv"     # output of center.py
HULL_FILE = "components_mknn_4.csv"    # main hull = in_main == 1 (from graph.py)
KS = [5,10,20,40,80]                              # Isomap k values, e.g. [10] or [5, 10, 15, 20]
MAX_DIM = 6                            # embedding dimensions evaluated
N_PAIRS = 200_000                      # random pairs for residual variance
SEED = 0

COORDS = ["x", "y", "z", "px", "py", "pz"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]   # fixed order
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def load_hull():
    comps = pd.read_csv(HULL_FILE)
    rows = comps.loc[comps["in_main"] == 1, "row"]
    return pd.read_csv(DATA_FILE).iloc[rows][COORDS].to_numpy()


def knn_distance_graph(X, k):
    n = len(X)
    dist, idx = cKDTree(X).query(X, k=k + 1)    # column 0 is the point itself
    rows = np.repeat(np.arange(n), k)
    K = csr_matrix((dist[:, 1:].ravel(), (rows, idx[:, 1:].ravel())), shape=(n, n))
    return K.maximum(K.T)


def classical_mds(D, dim):
    """Top-`dim` classical MDS embedding of a distance matrix (D is overwritten)."""
    D **= 2
    row_mean = D.mean(axis=1)
    total_mean = row_mean.mean()
    D -= row_mean[:, None]
    D -= row_mean[None, :]
    D += total_mean
    D *= -0.5
    vals, vecs = eigsh(D, k=dim, which="LA")
    order = np.argsort(vals)[::-1]
    return vecs[:, order] * np.sqrt(np.clip(vals[order], 0, None))


def residual_variance(target, Y, pairs):
    i, j = pairs
    return np.array([1 - np.corrcoef(target, np.linalg.norm(Y[i, :d] - Y[j, :d], axis=1))[0, 1] ** 2
                     for d in range(1, Y.shape[1] + 1)])


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def scatter3d(Y, labels, title, out):
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], s=2, color=SERIES[0], alpha=0.6, linewidths=0)
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_zlabel(labels[2])
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


def main():
    X = load_hull()
    n = len(X)
    print(f"Main-hull points: n = {n} (from {HULL_FILE}), file = {DATA_FILE}")

    rng = np.random.default_rng(SEED)
    i, j = rng.integers(0, n, N_PAIRS), rng.integers(0, n, N_PAIRS)
    keep = i != j
    pairs = (i[keep], j[keep])
    euc = np.linalg.norm(X[pairs[0]] - X[pairs[1]], axis=1)

    # ---------------- PCA ----------------
    Xc = X - X.mean(axis=0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    variance = S**2 / (n - 1)
    ratio = variance / variance.sum()
    pca_Y = Xc @ Vt[:MAX_DIM].T
    pca_rv = residual_variance(euc, pca_Y, pairs)

    print("\n=== PCA ===")
    print("component  variance   explained  cumulative")
    for c, (v, r, cum) in enumerate(zip(variance, ratio, np.cumsum(ratio)), 1):
        print(f"  PC{c}     {v:9.4f}   {r:8.2%}   {cum:8.2%}")
    print("\nLoadings (rows = components):")
    print("        " + "".join(f"{c:>8}" for c in COORDS))
    for c, row in enumerate(Vt, 1):
        print(f"  PC{c}  " + "".join(f"{v:8.3f}" for v in row))
    scatter3d(pca_Y, [f"PC{c} ({ratio[c - 1]:.1%})" for c in (1, 2, 3)],
              f"PCA of the main hull: top 3 components, {ratio[:3].sum():.1%} of variance",
              "pca_3d.png")

    # ---------------- Isomap ----------------
    print("\n=== Isomap ===")
    iso_rv = {}
    for k in KS:
        print(f"\nk = {k}")
        t0 = time.time()
        A = knn_distance_graph(X, k)
        n_comp, _ = csgraph.connected_components(A, directed=False)
        if n_comp > 1:
            print(f"  graph has {n_comp} components; Isomap needs a connected graph -> skipped")
            continue
        print(f"  graph: connected, {A.nnz // 2} edges, avg degree {A.nnz / n:.1f}")
        D = csgraph.shortest_path(A, method="D", directed=False)
        geo = D[pairs].copy()
        r = geo / euc
        print(f"  geodesic / Euclidean: median {np.median(r):.2f}, "
              f"10-90% [{np.quantile(r, .1):.2f}, {np.quantile(r, .9):.2f}]")
        Y = classical_mds(D, MAX_DIM)
        del D
        iso_rv[k] = residual_variance(geo, Y, pairs)
        print(f"  done in {time.time() - t0:.1f} s")
        scatter3d(Y, ["Isomap 1", "Isomap 2", "Isomap 3"],
                  f"Isomap of the main hull, k = {k}", f"isomap_k{k}_3d.png")

    # ---------------- comparison ----------------
    dims = np.arange(1, MAX_DIM + 1)
    print("\n=== Residual variance  1 - corr(target distances, embedding distances)^2 ===")
    print("   d       PCA" + "".join(f"{'k=' + str(k):>10}" for k in iso_rv))
    for d in dims:
        print(f"  {d:2d} {pca_rv[d - 1]:9.4f}" + "".join(f"{iso_rv[k][d - 1]:10.4f}" for k in iso_rv))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(dims, pca_rv, color=SERIES[0], linewidth=2, marker="o", markersize=6, label="PCA")
    for c, (k, rv) in enumerate(iso_rv.items(), start=1):
        ax.plot(dims, rv, color=SERIES[c % len(SERIES)], linewidth=2, marker="o",
                markersize=6, label=f"Isomap, k = {k}")
    ax.set_xlabel("embedding dimension d", color=TEXT)
    ax.set_ylabel("residual variance", color=TEXT)
    ax.set_xticks(dims)
    ax.set_ylim(bottom=0)
    ax.set_title(f"PCA vs Isomap, main hull (n = {n})", color=TEXT, loc="left")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig("compare_pca_iso.png", dpi=150)
    print("Saved compare_pca_iso.png")
    plt.show()


if __name__ == "__main__":
    main()
