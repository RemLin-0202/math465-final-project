"""Isomap on the converged initial conditions, compared with PCA.

Usage:
    python isomap.py <k>                 one k: residual-variance table,
                                         residual-variance plot, 3D embedding
    python isomap.py <k1> <k2> ...       several k: sensitivity sweep, one
                                         residual-variance curve per k

    e.g.  python isomap.py 10
          python isomap.py 5 10 15 20

Steps (for each k)
    1. Build the symmetric kNN graph (j is among i's k nearest OR i among j's),
       with each edge weighted by its Euclidean length.
    2. Geodesic distances D_G = all-pairs shortest paths in that graph.
       The graph must be connected, otherwise some distances are infinite.
    3. Classical MDS on D_G:  B = -1/2 J D_G^2 J,  embedding Y = V_d sqrt(L_d)
       from the top eigenpairs of B.
    4. Residual variance for d = 1..MAX_DIM:  1 - corr(D_G, D_Y)^2, where D_Y
       are Euclidean distances in the d-dimensional embedding.

PCA is computed on the same points. Its residual variance uses Euclidean
distances in place of D_G (classical MDS on Euclidean distances = PCA), so
the PCA and Isomap curves are directly comparable. If they track each other,
the point cloud is effectively flat: geodesics ~ straight lines.

Residual variance is estimated on N_PAIRS random point pairs (seeded), not all
~69M pairs, to keep it fast.

Outputs
    isomap_k<k>_embedding.csv        first MAX_DIM Isomap coordinates per point
    isomap_residual_variance.png     residual variance vs dimension
"""

import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csgraph, csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

# ---------------- settings ----------------
DATA_FILE = "new_big_results_centered.csv"  # use the SAME file as your PCA
MAX_DIM = 6               # embedding dimensions to compute / evaluate
N_PAIRS = 200_000         # random pairs used for residual variance
SEED = 0
POINT_SIZE = 2
SHOW_PLOTS = True         # False: only save files
# ------------------------------------------

COORDS = ["x", "y", "z", "px", "py", "pz"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]   # fixed order
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def load_points(path):
    df = pd.read_csv(path)
    return df.loc[df["converged"] == 1, COORDS].to_numpy()


def parse_ks(argv):
    usage = "usage: python isomap.py <k> [<k2> ...]   (k = number of nearest neighbors)"
    if len(argv) < 2:
        raise SystemExit(usage)
    try:
        ks = [int(a) for a in argv[1:]]
    except ValueError:
        raise SystemExit(usage + "\n  (k must be an integer)")
    if any(k < 1 for k in ks):
        raise SystemExit("k must be positive")
    return ks


def knn_distance_graph(X, k):
    """Symmetric kNN graph with Euclidean edge lengths as weights."""
    n = len(X)
    dist, idx = cKDTree(X).query(X, k=k + 1)    # column 0 is the point itself
    rows = np.repeat(np.arange(n), k)
    K = csr_matrix((dist[:, 1:].ravel(), (rows, idx[:, 1:].ravel())), shape=(n, n))
    return K.maximum(K.T)                        # OR-symmetrize, keep lengths


def classical_mds(D, dim):
    """Top-`dim` classical MDS embedding of a distance matrix (D is overwritten)."""
    D **= 2
    row_mean = D.mean(axis=1)
    total_mean = row_mean.mean()
    D -= row_mean[:, None]                      # double centering in place:
    D -= row_mean[None, :]                      # B = -1/2 (D2 - r - c + m)
    D += total_mean
    D *= -0.5
    vals, vecs = eigsh(D, k=dim, which="LA")
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    if (vals <= 0).any():
        print(f"  note: {(vals <= 0).sum()} of the top {dim} MDS eigenvalues are <= 0")
    return vecs * np.sqrt(np.clip(vals, 0, None))


def residual_variance(target, Y, pairs):
    """1 - corr(target distances, embedding distances)^2 for d = 1..Y.shape[1]."""
    i, j = pairs
    out = []
    for d in range(1, Y.shape[1] + 1):
        emb = np.linalg.norm(Y[i, :d] - Y[j, :d], axis=1)
        out.append(1 - np.corrcoef(target, emb)[0, 1] ** 2)
    return np.array(out)


def run_isomap(X, k, pairs):
    print(f"\nk = {k}")
    t0 = time.time()
    A = knn_distance_graph(X, k)
    n_comp, labels = csgraph.connected_components(A, directed=False)
    if n_comp > 1:
        sizes = np.sort(np.bincount(labels))[::-1]
        print(f"  graph has {n_comp} components (sizes {sizes[:5].tolist()} ...); "
              f"Isomap needs a connected graph -> skipping k = {k}")
        return None
    print(f"  graph: connected, {A.nnz // 2} edges, avg degree {A.nnz / len(X):.1f}")

    D = csgraph.shortest_path(A, method="D", directed=False)
    i, j = pairs
    geo = D[i, j].copy()
    euc = np.linalg.norm(X[i] - X[j], axis=1)
    ratio = geo / euc
    print(f"  geodesic / Euclidean: median {np.median(ratio):.2f}, "
          f"10-90% [{np.quantile(ratio, .1):.2f}, {np.quantile(ratio, .9):.2f}]")

    Y = classical_mds(D, MAX_DIM)
    del D
    rv = residual_variance(geo, Y, pairs)
    print(f"  done in {time.time() - t0:.1f} s")

    out = f"isomap_k{k}_embedding.csv"
    pd.DataFrame(Y, columns=[f"iso{d}" for d in range(1, MAX_DIM + 1)]).to_csv(
        out, index=False, float_format="%.8g")
    print(f"  embedding saved to {out}")
    return Y, rv


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ks = parse_ks(sys.argv)
    X = load_points(DATA_FILE)
    n = len(X)
    print(f"Converged points: n = {n}, dimension = {X.shape[1]}, file = {DATA_FILE}")

    rng = np.random.default_rng(SEED)
    i, j = rng.integers(0, n, N_PAIRS), rng.integers(0, n, N_PAIRS)
    keep = i != j
    pairs = (i[keep], j[keep])

    # PCA on the same points; its residual variance uses Euclidean distances
    Xc = X - X.mean(axis=0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    pca_Y = Xc @ Vt[:MAX_DIM].T
    pca_rv = residual_variance(np.linalg.norm(X[pairs[0]] - X[pairs[1]], axis=1),
                               pca_Y, pairs)

    results = {}
    for k in ks:
        r = run_isomap(X, k, pairs)
        if r is not None:
            results[k] = r
    if not results:
        raise SystemExit("\nNo k gave a connected graph; try a larger k.")

    dims = np.arange(1, MAX_DIM + 1)
    print("\nResidual variance  1 - corr(target distances, embedding distances)^2")
    print("   d " + "".join(f"{'PCA':>10}") + "".join(f"{'k=' + str(k):>10}" for k in results))
    for d in dims:
        print(f"  {d:2d} {pca_rv[d - 1]:10.4f}" +
              "".join(f"{results[k][1][d - 1]:10.4f}" for k in results))

    # --- residual variance curves ---
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(dims, pca_rv, color=SERIES[0], linewidth=2, marker="o",
            markersize=6, label="PCA")
    for c, (k, (_, rv)) in enumerate(results.items(), start=1):
        ax.plot(dims, rv, color=SERIES[c % len(SERIES)], linewidth=2, marker="o",
                markersize=6, label=f"Isomap, k = {k}")
    ax.set_xlabel("embedding dimension d", color=TEXT)
    ax.set_ylabel("residual variance", color=TEXT)
    ax.set_xticks(dims)
    ax.set_ylim(bottom=0)
    ax.set_title(f"Residual variance vs dimension (n = {n})", color=TEXT, loc="left")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig("isomap_residual_variance.png", dpi=150)
    print("\nSaved isomap_residual_variance.png")

    # --- 3D embedding (single k only) ---
    if len(results) == 1:
        k, (Y, rv) = next(iter(results.items()))
        fig3 = plt.figure(figsize=(8, 7))
        ax3 = fig3.add_subplot(projection="3d")
        ax3.scatter(Y[:, 0], Y[:, 1], Y[:, 2], s=POINT_SIZE, color=SERIES[0],
                    alpha=0.6, linewidths=0)
        ax3.set_xlabel("Isomap 1")
        ax3.set_ylabel("Isomap 2")
        ax3.set_zlabel("Isomap 3")
        ax3.set_title(f"Isomap, k = {k}: residual variance at d = 3 is {rv[2]:.3f}\n"
                      f"{DATA_FILE}")
        fig3.tight_layout()
        fig3.savefig(f"isomap_k{k}_3d.png", dpi=150)
        print(f"Saved isomap_k{k}_3d.png")

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
