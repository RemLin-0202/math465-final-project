"""Center the six initial phase-space coordinates (no rescaling).

Keeps only these columns from new_big_results.csv:
    x_cm, y_cm, z_cm                initial position  [cm]     -> centered
    px_MeV_c, py_MeV_c, pz_MeV_c    initial momentum  [MeV/c]  -> centered
    converged                       label                      -> unchanged
All other columns are dropped.

Each coordinate has its mean over all rows subtracted:  u = q - mean(q).
Units are unchanged (positions stay in cm, momenta in MeV/c). Output columns
are named x, y, z, px, py, pz so the file can be used directly as DATA_FILE in
epsilon_graph.py. The means are written to a JSON file next to the output, so
the transform is invertible: q = u + mean.

Usage:
    python center.py new_big_results.csv new_big_results_centered.csv
"""

import argparse
import json
from pathlib import Path

import pandas as pd

# Input column -> output name
PHASE_COLS = {
    "x_cm": "x",
    "y_cm": "y",
    "z_cm": "z",
    "px_MeV_c": "px",
    "py_MeV_c": "py",
    "pz_MeV_c": "pz",
}
LABEL_COL = "converged"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()

    df = pd.read_csv(args.input, usecols=list(PHASE_COLS) + [LABEL_COL])
    out = df.rename(columns=PHASE_COLS)

    means = {}
    for col, name in PHASE_COLS.items():
        means[name] = float(out[name].mean())
        out[name] = out[name] - means[name]

    out = out[list(PHASE_COLS.values()) + [LABEL_COL]]
    out.to_csv(args.output, index=False, float_format="%.10g")

    meta = {
        "input": str(args.input),
        "formula": "u = q - mean",
        "units": {"x": "cm", "y": "cm", "z": "cm",
                  "px": "MeV/c", "py": "MeV/c", "pz": "MeV/c"},
        "n_rows": len(df),
        "means": means,
    }
    meta_path = args.output.with_suffix(".centering.json")
    meta_path.write_text(json.dumps(meta, indent=2))

    print(f"Wrote {args.output} ({len(out)} rows) and {meta_path}")
    for name, m in means.items():
        print(f"  {name:>2}: mean = {m:12.4f}  {meta['units'][name]}")


if __name__ == "__main__":
    main()
