"""Neighborhood graph on the converged initial conditions.

Usage:
    python epsilon_graph.py <value> <mode>

    mode 0  epsilon graph : value = epsilon   A_ij = 1 if 0 < ||x_i - x_j|| <= eps
    mode 1  kNN graph     : value = k         A_ij = 1 if j is among i's k nearest
                                              neighbors OR i is among j's
    mode 2  mutual kNN    : value = k         A_ij = 1 if j is among i's k nearest
                                              neighbors AND i is among j's

    e.g.  python epsilon_graph.py 50 0     (epsilon = 50)
          python epsilon_graph.py 10 2     (mutual kNN, k = 10)

Steps
    1. Load DATA_FILE and keep converged == 1.
    2. Build the 0/1 adjacency matrix for the chosen graph.
    3. Form the graph Laplacian  L = D - A  (or L_sym = I - D^-1/2 A D^-1/2).
    4. Compute ALL n eigenvalues of L (dense symmetric solver) and save them to
       eigenvalues_<graph><value>_<LAPLACIAN>.csv, where <graph> is eps, knn
       or mknn (e.g. eigenvalues_eps50_unnormalized.csv).

The multiplicity of eigenvalue 0 equals the number of connected components
(isolated points count as components). As a cross-check, the components are
also counted directly with a graph search.

The remaining settings (data file, Laplacian type, zero tolerance) are
global variables below.
"""

import sys
import time

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse import csgraph, csr_matrix
from scipy.spatial import cKDTree

# ---------------- settings ----------------
DATA_FILE = "new_big_results_centered.csv"
LAPLACIAN = "unnormalized"   # "unnormalized" (L = D - A) or "sym" (L_sym)
ZERO_TOL = 1e-8              # eigenvalues with |lambda| below this count as zero
COORDS = ["x", "y", "z", "px", "py", "pz"]
# ------------------------------------------


def load_points(path):
    df = pd.read_csv(path)
    return df.loc[df["converged"] == 1, COORDS].to_numpy()


def epsilon_adjacency(X, eps):
    """Sparse symmetric 0/1 adjacency matrix of the epsilon-neighborhood graph."""
    tree = cKDTree(X)
    A = tree.sparse_distance_matrix(tree, max_distance=eps, output_type="coo_matrix")
    A = A.tocsr()
    A.data[:] = 1.0      # unweighted: keep only "within eps" information
    A.setdiag(0)         # no self-loops
    A.eliminate_zeros()
    return A


def knn_adjacency(X, k, mutual):
    """Sparse symmetric 0/1 adjacency matrix of the (mutual) kNN graph."""
    n = len(X)
    if not 1 <= k < n:
        raise SystemExit(f"k must be between 1 and {n - 1}")
    _, idx = cKDTree(X).query(X, k=k + 1)    # first neighbor is the point itself
    rows = np.repeat(np.arange(n), k)
    cols = idx[:, 1:].ravel()
    K = csr_matrix((np.ones(n * k), (rows, cols)), shape=(n, n))  # directed kNN
    A = K.minimum(K.T) if mutual else K.maximum(K.T)   # AND vs OR
    A.eliminate_zeros()
    return A.tocsr()


MODES = {0: ("eps", "epsilon graph, epsilon"),
         1: ("knn", "kNN graph, k"),
         2: ("mknn", "mutual kNN graph, k")}


def parse_args(argv):
    usage = "usage: python epsilon_graph.py <value> <mode>   (mode 0=epsilon, 1=kNN, 2=mutual kNN)"
    if len(argv) != 3:
        raise SystemExit(usage)
    try:
        mode = int(argv[2])
        value = float(argv[1]) if mode == 0 else int(argv[1])
    except ValueError:
        raise SystemExit(usage + "\n  (k must be an integer)")
    if mode not in MODES:
        raise SystemExit(usage)
    if value <= 0:
        raise SystemExit("value must be positive")
    return value, mode


def build_graph(X, value, mode):
    if mode == 0:
        return epsilon_adjacency(X, value)
    return knn_adjacency(X, value, mutual=(mode == 2))


def graph_laplacian(A, kind):
    if kind == "unnormalized":
        return csgraph.laplacian(A, normed=False)
    if kind == "sym":
        # isolated vertices get a 0 row/column, so they still contribute
        # a zero eigenvalue (one per component, as for the unnormalized L)
        return csgraph.laplacian(A, normed=True)
    raise ValueError(f"Unknown LAPLACIAN = {kind!r}")


def main():
    value, mode = parse_args(sys.argv)
    tag, desc = MODES[mode]

    X = load_points(DATA_FILE)
    n = len(X)
    print(f"Converged points: n = {n}, dimension = {X.shape[1]}")

    A = build_graph(X, value, mode)
    deg = np.asarray(A.sum(axis=1)).ravel()
    print(f"\n{desc} = {value:g}")
    print(f"  edges             : {A.nnz // 2}")
    print(f"  degree min/med/max: {deg.min():.0f} / {np.median(deg):.0f} / {deg.max():.0f}")
    print(f"  isolated points   : {(deg == 0).sum()}")

    n_comp, labels = csgraph.connected_components(A, directed=False)
    sizes = np.sort(np.bincount(labels))[::-1]
    print(f"  connected components (graph search): {n_comp}")
    print(f"  largest component sizes: {sizes[:10].tolist()}")

    L = graph_laplacian(A, LAPLACIAN)
    print(f"\nComputing all {n} eigenvalues of the {LAPLACIAN} Laplacian ...")
    t0 = time.time()
    vals = eigh(L.toarray(), eigvals_only=True)   # ascending order
    print(f"  done in {time.time() - t0:.1f} s")

    out = f"eigenvalues_{tag}{value:g}_{LAPLACIAN}.csv"
    pd.DataFrame({"index": np.arange(n), "eigenvalue": vals}).to_csv(
        out, index=False, float_format="%.12e")

    n_zero = int((np.abs(vals) < ZERO_TOL).sum())
    print(f"\nMultiplicity of 0 (|lambda| < {ZERO_TOL:g}): {n_zero}")
    print(f"Connected components (graph search):  {n_comp}")
    if n_zero != n_comp:
        print("  Warning: these differ; check ZERO_TOL.")
    print(f"Eigenvalues saved to {out}")


if __name__ == "__main__":
    main()
