"""Linear map from spectral coordinates (R^n) to phase space (R^6).

Each point gets n spectral coordinates: its entries in the eigenvectors listed
in INDICES (from VEC_FILE, written by graph.py). Using the points where any of
them is nonzero, every phase-space coordinate is fitted by least squares as

    q_i ~ c0 + c1 f1_i + ... + cn fn_i      for q = x, y, z, px, py, pz

Prints the correlation of each coordinate with each eigenvector, the R^2 of
each coordinate, and the combined R^2 over all six:

    R^2 = 1 - sum of squared residuals / total sum of squares (all six)

The R^2 values depend only on the subspace spanned by the chosen
eigenvectors, not on which basis of it the solver returned.

NORMALIZED = True for eigenvectors of the normalized Laplacian (graph.py run
with LAPLACIAN = "sym"): the saved vectors u are converted to f = D^{-1/2} u
(the random-walk eigenvectors) before fitting, with the degrees D taken from
the graph rebuilt from VEC_FILE's name.

    python linear_fit.py
"""

import numpy as np
import pandas as pd

import graph

VEC_FILE = "eigenvectors_mknn_10.csv"
INDICES = [56,57,58,59,60]
NORMALIZED = True
DATA_FILE = "centered_results.csv"

COORDS = ["x", "y", "z", "px", "py", "pz"]


def degrees_from_name(vec_file):
    """Rebuild the graph named in eigenvectors_<method>_<value>.csv; return degrees."""
    tag, value = vec_file.removeprefix("eigenvectors_").removesuffix(".csv").split("_")[:2]
    mode = {"eps": 0, "knn": 1, "mknn": 2}[tag]
    value = float(value) if mode == 0 else int(value)
    X, _ = graph.load_points(graph.DATA_FILE)
    A = graph.build_graph(X, value, mode)
    return np.asarray(A.sum(axis=1)).ravel()


def main():
    cols = [f"v{i}" for i in INDICES]   # one input dimension per eigenvector
    vecs = pd.read_csv(VEC_FILE, usecols=["row"] + cols)
    V = vecs[cols].to_numpy()
    if NORMALIZED:
        deg = degrees_from_name(VEC_FILE)
        V = V / np.sqrt(np.where(deg > 0, deg, 1))[:, None]

    keep = (np.abs(V) > 1e-10 * np.abs(V).max(axis=0)).any(axis=1)
    V = V[keep]
    X = pd.read_csv(DATA_FILE).iloc[vecs["row"][keep]][COORDS].to_numpy()

    # inputs: spectral coordinates (R^n); outputs: the six phase-space coordinates
    A = np.column_stack([np.ones(len(V)), V])
    B, *_ = np.linalg.lstsq(A, X, rcond=None)
    resid = X - A @ B
    ss_res = np.sum(resid ** 2, axis=0)
    ss_tot = np.sum((X - X.mean(axis=0)) ** 2, axis=0)

    kind = "f = D^-1/2 u (normalized)" if NORMALIZED else "v"
    print(f"{VEC_FILE}: spectral coordinates {INDICES} as {kind} "
          f"(R^{len(cols)}) -> phase space (R^6), fitted on {len(V)} points\n")
    print("coord " + "".join(f"{'corr ' + c:>11}" for c in cols) + "        R^2")
    for k, (name, x) in enumerate(zip(COORDS, X.T)):
        corrs = "".join(f"{np.corrcoef(V[:, j], x)[0, 1]:+11.3f}" for j in range(len(cols)))
        print(f"  {name:>2}  {corrs}     {1 - ss_res[k] / ss_tot[k]:.4f}")
    print(f"\ncombined R^2 over all six coordinates = {1 - ss_res.sum() / ss_tot.sum():.4f}")


if __name__ == "__main__":
    main()
