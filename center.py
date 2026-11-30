"""Center the six initial phase-space coordinates and make them dimensionless.

Keeps only these columns from new_big_results.csv:
    x_cm, y_cm, z_cm                initial position  [cm]     -> (q - mean) / R0
    px_MeV_c, py_MeV_c, pz_MeV_c    initial momentum  [MeV/c]  -> (q - mean) / P0
    converged                       label                      -> unchanged
All other columns are dropped.

Scales, computed from the input (all rows, before centering):
    R0 = median of |r| = sqrt(x^2 + y^2 + z^2)       [cm]
    P0 = median of |p| = sqrt(px^2 + py^2 + pz^2)    [MeV/c]

Euclidean distance in the output coordinates is then the phase-space distance

    d(i,j)^2 = ||r_i - r_j||^2 / R0^2 + ||p_i - p_j||^2 / P0^2


Reads new_big_results.csv and writes centered_results.csv.

Usage:
    python center.py
"""

import json

import numpy as np
import pandas as pd

# Input column -> (output name, unit)
POS_COLS = {"x_cm": ("x", "cm"), "y_cm": ("y", "cm"), "z_cm": ("z", "cm")}
MOM_COLS = {"px_MeV_c": ("px", "MeV/c"), "py_MeV_c": ("py", "MeV/c"),
            "pz_MeV_c": ("pz", "MeV/c")}
PHASE_COLS = {**POS_COLS, **MOM_COLS}
LABEL_COL = "converged"
INPUT = "new_big_results.csv"
OUTPUT = "centered_results.csv"


def main():
    # verify units: they are encoded in the column names
    header = list(pd.read_csv(INPUT, nrows=0).columns)
    missing = [c for c in list(PHASE_COLS) + [LABEL_COL] if c not in header]
    if missing:
        raise SystemExit(
            f"{INPUT} is missing {missing}. center.py needs the raw data with "
            f"positions in cm (x_cm, ...) and momenta in MeV/c (px_MeV_c, ...).")

    df = pd.read_csv(INPUT, usecols=list(PHASE_COLS) + [LABEL_COL])
    R0 = float(np.median(np.linalg.norm(df[list(POS_COLS)].to_numpy(), axis=1)))
    P0 = float(np.median(np.linalg.norm(df[list(MOM_COLS)].to_numpy(), axis=1)))

    out = pd.DataFrame(index=df.index)
    params = {}
    for col, (name, unit) in PHASE_COLS.items():
        scale = R0 if col in POS_COLS else P0
        mean = float(df[col].mean())
        out[name] = (df[col] - mean) / scale
        params[name] = {"mean": mean, "unit": unit, "scale": scale}
    out[LABEL_COL] = df[LABEL_COL]
    out.to_csv(OUTPUT, index=False, float_format="%.10g")

    meta = {
        "input": INPUT,
        "formula": "u = (q - mean) / scale   (scale = R0 for positions, P0 for momenta)",
        "R0_cm": R0,
        "P0_MeV_c": P0,
        "output_units": "dimensionless",
        "n_rows": len(df),
        "params": params,
    }
    meta_path = "centered_results.centering.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Wrote {OUTPUT} ({len(out)} rows) and {meta_path}")
    print(f"R0 = median |r| = {R0:.4f} cm,  P0 = median |p| = {P0:.4f} MeV/c")
    for name, p in params.items():
        print(f"  {name:>2}: mean = {p['mean']:10.4f} {p['unit']:<5}  "
              f"scale = {p['scale']:.4f} {p['unit']}")


if __name__ == "__main__":
    main()
