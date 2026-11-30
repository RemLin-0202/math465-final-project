"""Plot graph-Laplacian eigenvalues saved by graph.py.

Left:  histogram of the full spectrum.
Middle: all nonzero eigenvalues in order, log scale.
Right: the first 100 nonzero eigenvalues in order, log scale; a cluster
       structure shows up as a few small values, then a jump.
The terminal shows the number of zero eigenvalues (= connected components) and
the largest jumps lambda_{i+1} / lambda_i.

    python plot_eigenvalues.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EIG_FILE = "eigenvalues_mknn_10_un.csv"   # output of graph.py

BAR, TEXT, MUTED, GRID = "#257de0", "#191919", "#666666", "#e5e5e5"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    vals = np.sort(pd.read_csv(EIG_FILE)["eigenvalue"].to_numpy())
    n = len(vals)
    is_zero = np.abs(vals) < 1e-10 * np.abs(vals).max()   # relative tolerance
    n_zero = int(is_zero.sum())
    small = vals[~is_zero]
    idx = n_zero + np.arange(len(small))
    ratio = small[1:] / small[:-1]

    print(f"{EIG_FILE}: {n} eigenvalues, {n_zero} zero -> {n_zero} connected components")
    print("Largest jumps among the nonzero eigenvalues:")
    for j in np.argsort(ratio)[::-1][:5]:
        print(f"  lambda_{idx[j + 1]} / lambda_{idx[j]} = {ratio[j]:.3f}")

    fig, (ax_hist, ax_seq, ax_first) = plt.subplots(1, 3, figsize=(17, 4.5))

    ax_hist.hist(vals, bins=100, color=BAR, edgecolor="white", linewidth=0.5)
    ax_hist.set_title(f"Full spectrum ({n_zero} zero eigenvalues)", color=TEXT, loc="left")
    ax_hist.set_xlabel("eigenvalue λ", color=TEXT)
    ax_hist.set_ylabel("count", color=TEXT)
    style(ax_hist)

    ax_seq.plot(idx, small, color=BAR, linewidth=2)
    ax_seq.set_yscale("log")
    ax_seq.set_title(f"All {len(small)} nonzero eigenvalues", color=TEXT, loc="left")
    ax_seq.set_xlabel("index i", color=TEXT)
    ax_seq.set_ylabel("λ_i  (log scale)", color=TEXT)
    style(ax_seq)

    first = small[:100]
    ax_first.plot(idx[:len(first)], first, color=BAR, linewidth=2, marker="o", markersize=4)
    ax_first.set_yscale("log")
    ax_first.set_title(f"First {len(first)} nonzero eigenvalues", color=TEXT, loc="left")
    ax_first.set_xlabel("index i", color=TEXT)
    ax_first.set_ylabel("λ_i  (log scale)", color=TEXT)
    style(ax_first)

    fig.suptitle(f"Laplacian eigenvalues — {EIG_FILE}", color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    out = EIG_FILE.rsplit(".", 1)[0] + ".png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")
    plt.show()


if __name__ == "__main__":
    main()
