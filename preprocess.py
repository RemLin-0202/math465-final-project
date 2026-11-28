"""Center and rescale the six initial phase-space coordinates to dimensionless form.

Keeps only these columns from new_big_results.csv:
    x_cm, y_cm, z_cm                initial position  [cm]     -> scaled
    px_MeV_c, py_MeV_c, pz_MeV_c    initial momentum  [MeV/c]  -> scaled
    converged                       label                      -> unchanged
All other columns are dropped.

Each coordinate is shifted and divided by its own center/scale over all rows:

    --method std    (default)  u = (q - mean(q)) / std(q)
    --method range             u = (q - midpoint(q)) / half_range(q)  -> [-1, 1]

Output columns drop the unit suffixes (x_cm -> x, px_MeV_c -> px). The center
and scale for each coordinate are written to a JSON file next to the output,
so the transform is documented and invertible: q = u * scale + center.

Usage:
    python preprocess.py new_big_results.csv new_big_results_scaled.csv
    python preprocess.py new_big_results.csv out.csv --method range
"""

import argparse
import json
from pathlib import Path

import pandas as pd

# Initial coordinate column -> dimensionless name
PHASE_COLS = {
    "x_cm": "x",
    "y_cm": "y",
    "z_cm": "z",
    "px_MeV_c": "px",
    "py_MeV_c": "py",
    "pz_MeV_c": "pz",
}
LABEL_COL = "converged"


def compute_params(df, method):
    params = {}
    for col, name in PHASE_COLS.items():
        q = df[col]
        if method == "std":
            center, scale = q.mean(), q.std()
        else:  # range
            lo, hi = q.min(), q.max()
            center, scale = (hi + lo) / 2, (hi - lo) / 2
        if scale == 0:
            raise ValueError(f"Column {col} is constant; drop it before scaling.")
        params[name] = {"center": float(center), "scale": float(scale)}
    return params


def transform(df, params):
    out = df[list(PHASE_COLS) + [LABEL_COL]].rename(columns=PHASE_COLS)
    for name, p in params.items():
        out[name] = (out[name] - p["center"]) / p["scale"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--method", choices=["std", "range"], default="std")
    args = ap.parse_args()

    usecols = list(PHASE_COLS) + [LABEL_COL]
    df = pd.read_csv(args.input, usecols=usecols)

    params = compute_params(df, args.method)
    out = transform(df, params)
    out.to_csv(args.output, index=False, float_format="%.10g")

    meta = {
        "input": str(args.input),
        "method": args.method,
        "formula": "u = (q - center) / scale",
        "n_rows": len(df),
        "params": params,
    }
    meta_path = args.output.with_suffix(".scaling.json")
    meta_path.write_text(json.dumps(meta, indent=2))

    print(f"Wrote {args.output} ({len(out)} rows) and {meta_path}")
    for name, p in params.items():
        print(f"  {name:>2}: center={p['center']:12.4f}  scale={p['scale']:10.4f}")


if __name__ == "__main__":
    main()
