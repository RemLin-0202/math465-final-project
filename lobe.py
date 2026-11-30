"""Which connected components does a given eigenvector live on?

Reads eigenvalue INDEX from EIG_FILE and its eigenvector from the matching
eigenvectors file, finds the points where the eigenvector is nonzero
(|v| > 1e-10 * max|v|), and looks them up in the matching components file.
All three files are written by graph.py.

INDEX counts from 0, like the `index` column of the eigenvalue file.

    python lobe.py
"""

import numpy as np
import pandas as pd

EIG_FILE = "eigenvalues_mknn_10.csv"
INDEX = 57


def main():
    vec_file = EIG_FILE.replace("eigenvalues_", "eigenvectors_")
    comp_file = EIG_FILE.replace("eigenvalues_", "components_").replace("_un.csv", ".csv")

    vals = pd.read_csv(EIG_FILE)["eigenvalue"].to_numpy()
    vecs = pd.read_csv(vec_file)
    if f"v{INDEX}" not in vecs:
        raise SystemExit(f"{vec_file} has eigenvectors for indices 0..{vecs.shape[1] - 2} only")
    comps = pd.read_csv(comp_file).set_index("row").loc[vecs["row"]]

    lam = vals[INDEX]
    v = vecs[f"v{INDEX}"].to_numpy()
    mult = int((np.abs(vals - lam) < 1e-8 * max(1.0, abs(lam))).sum())

    print(f"{EIG_FILE}: eigenvalue {INDEX} = {lam:.6g}")
    if mult > 1:
        print(f"  this eigenvalue is repeated {mult} times, so its eigenvector is an "
              f"arbitrary combination within that eigenspace")

    nonzero = np.abs(v) > 1e-10 * np.abs(v).max()
    print(f"eigenvector is nonzero on {nonzero.sum()} of {len(v)} points, in components:")
    inside = comps[nonzero]
    for c, k in inside.groupby("component").size().items():
        size = int(comps.loc[comps["component"] == c, "component_size"].iloc[0])
        print(f"  component {c} (size {size}): {k} points")


if __name__ == "__main__":
    main()
