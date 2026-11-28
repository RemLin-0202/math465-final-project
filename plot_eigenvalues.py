"""Histogram of graph-Laplacian eigenvalues saved by epsilon_graph.py.

Two panels:
    left   the full spectrum
    right  a zoom on the small end, [0, ZOOM_MAX], to see the spike at 0
           (one per connected component) and the first nonzero eigenvalues

Edit the settings below and rerun:
    python plot_eigenvalues.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- settings ----------------
EIG_FILE = "eigenvalues_eps20_unnormalized.csv"   # output of epsilon_graph.py
BINS = 100              # bins in the full-spectrum panel
ZOOM_MAX = 1.0          # right panel shows eigenvalues in [0, ZOOM_MAX]
ZOOM_BINS = 100         # bins in the zoom panel
LOG_Y = True            # log-scale counts (the zero spike dwarfs everything else)
ZERO_TOL = 1e-8         # |lambda| below this counts as zero
SAVE_AS = None          # None -> derived from EIG_FILE (.png); or give a filename
# ------------------------------------------

BAR = "#257de0"         # single series -> one hue
TEXT = "#191919"
MUTED = "#666666"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    vals = pd.read_csv(EIG_FILE)["eigenvalue"].to_numpy()
    vals = np.where(np.abs(vals) < ZERO_TOL, 0.0, vals)   # clean -1e-14 noise
    n, n_zero = len(vals), int((vals == 0).sum())
    nonzero = vals[vals > 0]

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax_full.hist(vals, bins=BINS, color=BAR, edgecolor="white", linewidth=0.5)
    ax_full.set_title("Full spectrum", color=TEXT, loc="left")
    ax_full.set_xlabel("eigenvalue λ", color=TEXT)
    ax_full.set_ylabel("count", color=TEXT)

    zoom = vals[vals <= ZOOM_MAX]
    ax_zoom.hist(zoom, bins=np.linspace(0, ZOOM_MAX, ZOOM_BINS + 1),
                 color=BAR, edgecolor="white", linewidth=0.5)
    ax_zoom.set_title(f"Small eigenvalues, 0 ≤ λ ≤ {ZOOM_MAX:g}",
                      color=TEXT, loc="left")
    ax_zoom.set_xlabel("eigenvalue λ", color=TEXT)

    first = ", ".join(f"{v:.2e}" for v in nonzero[:3])
    ax_zoom.text(0.98, 0.95,
                 f"zero eigenvalues: {n_zero}\nsmallest nonzero: {first}",
                 transform=ax_zoom.transAxes, ha="right", va="top",
                 color=TEXT, fontsize=9)

    for ax in (ax_full, ax_zoom):
        if LOG_Y:
            ax.set_yscale("log")
        style(ax)

    fig.suptitle(f"Laplacian eigenvalues — {EIG_FILE}  (n = {n})",
                 color=TEXT, x=0.01, ha="left")
    fig.tight_layout()

    out = SAVE_AS or EIG_FILE.rsplit(".", 1)[0] + "_hist.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")
    plt.show()


if __name__ == "__main__":
    main()
