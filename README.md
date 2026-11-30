# Math 465 Final Project: Geometry of Converged Initial Conditions

Graph-based and spectral analysis of the simulated particle initial conditions
whose trajectories **converge**. Each initial condition is a point in 6D phase
space, (x, y, z, px, py, pz). The converged points (11,776 of 1,000,000 rows)
form a point cloud, and this project studies its shape:

- **Connectivity:** neighborhood graphs (ε-neighborhood, kNN, mutual kNN) and
  the spectrum of the graph Laplacian. The multiplicity of eigenvalue 0 equals
  the number of connected components. Small nonzero eigenvalues point to weakly
  connected regions, and their eigenvectors show where those regions are.
- **Main hull:** the largest component of a mutual kNN graph, with the sparse
  fringe points split off into small components.
- **Geometry:** PCA as a linear baseline, compared with Isomap, which uses
  shortest-path distances through a kNN graph. If Isomap never beats PCA, the
  hull has no detectable curvature (no "swiss roll" or "banana" shape).

## Data

The data is **not included** in this repository: the raw file is about 200 MB,
which is over GitHub's file-size limit. Every `.csv`, `.json` and `.png` file
is git-ignored, so all data and results are regenerated locally.

The scripts expect a file `new_big_results.csv` in the repository root, with
one row per simulated initial condition. Only these columns are used:

| column | meaning | units |
|---|---|---|
| `x_cm`, `y_cm`, `z_cm` | initial position | cm |
| `px_MeV_c`, `py_MeV_c`, `pz_MeV_c` | initial momentum | MeV/c |
| `converged` | 1 if the trajectory converged, else 0 | — |

## Setup

Python 3.11 with NumPy, SciPy, pandas and Matplotlib:

```bash
pip install numpy scipy pandas matplotlib
```

## How the scripts are configured

Every script is run with no arguments (`python <script>.py`), except
`graph.py`. Settings such as file names, k, or the eigenvector index are
global variables at the top of each script; edit them and rerun.

## Phase-space distance

[center.py](center.py) makes the coordinates dimensionless so that ordinary
Euclidean distance on its output is the phase-space distance

```
d(i,j)² = ‖rᵢ − rⱼ‖² / R0² + ‖pᵢ − pⱼ‖² / P0²

R0 = median ‖r‖ over all rows ≈ 181.6 cm
P0 = median ‖p‖ over all rows ≈ 614.9 MeV/c
```

It reads `new_big_results.csv`, subtracts the mean of each coordinate, divides
positions by R0 and momenta by P0, keeps `converged`, and drops every other
column. Output: `centered_results.csv` (columns `x, y, z, px, py, pz,
converged`, same row order as the input) and `centered_results.centering.json`
(the means and scales, so the transform can be inverted).

All graph and geometry scripts read `centered_results.csv` and use it as is.

## Workflow

```
new_big_results.csv
   └── center.py ──► centered_results.csv
                        │
                        ├── graph.py <value> <mode>
                        │     ├── components_<method>_<value>.csv
                        │     ├── eigenvalues_<method>_<value>.csv
                        │     └── eigenvectors_<method>_<value>.csv
                        │           │
                        │           ├── plot_eigenvalues.py   spectrum and eigengaps
                        │           ├── lobe.py               which components an eigenvector lives on
                        │           ├── plot_lobe.py          eigenvector as color in 3D
                        │           ├── plot_smallest.py      plot_lobe figures for the smallest nonzero modes
                        │           ├── linear_fit.py         spectral coordinates -> phase space fit
                        │           └── check_rayleigh.py     diagnostics for the mode below the largest gap
                        │
                        ├── knn_graph.py          mutual kNN statistics only (choosing k)
                        ├── compare_pca_iso.py    PCA vs Isomap on the main hull
                        └── plot_projection.py    3D scatter of any 3 coordinates
```

### 1. Neighborhood graph and Laplacian spectrum: `graph.py`

```bash
python graph.py <value> <mode>
```

| mode | method | `value` | edge between i and j if |
|---|---|---|---|
| 0 | `eps` | ε (dimensionless) | d(i,j) ≤ ε |
| 1 | `knn` | k | j is among i's k nearest neighbors **or** i is among j's |
| 2 | `mknn` | k | j is among i's k nearest neighbors **and** i is among j's |

```bash
python graph.py 1.0 0   # epsilon graph, epsilon = 1.0
python graph.py 10 1    # kNN, k = 10
python graph.py 4 2     # mutual kNN, k = 4
```

The script uses only the converged points, builds a 0/1 adjacency matrix, and
forms the Laplacian set by `LAPLACIAN`:

- `"unnormalized"`: L = D − A
- `"sym"`: L_sym = I − D^{-1/2} A D^{-1/2}

It computes **all** eigenvalues with a dense solver (about 20 s for 12k
points), prints graph statistics, and checks that the number of zero
eigenvalues equals the number of connected components found by graph search.

Output files (`<method>` is `eps`, `knn` or `mknn`):

- `eigenvalues_<method>_<value>.csv`: columns `index`, `eigenvalue`, ascending.
- `eigenvectors_<method>_<value>.csv`: column `row` plus `v0 … v{N_VEC−1}`,
  the eigenvectors of the lowest `N_VEC` (= 200) eigenvalues. Column `vi`
  belongs to row i of the eigenvalue file. Eigenvectors of a repeated
  eigenvalue (such as the zeros) are an arbitrary basis of its eigenspace.
- `components_<method>_<value>.csv`, one row per converged point:

| column | meaning |
|---|---|
| `row` | 0-based row in `centered_results.csv` (and in `new_big_results.csv`) |
| `component` | component id, numbered by size (0 = largest) |
| `component_size` | number of points in that component |
| `in_main` | 1 if the point is in the largest component, else 0 |

Select the main hull:

```python
df = pd.read_csv("centered_results.csv")
comp = pd.read_csv("components_mknn_4.csv")
hull = df.iloc[comp.loc[comp.in_main == 1, "row"]]
```

Note: only the lowest 200 eigenvectors are saved. If the graph has 200 or more
components (mutual kNN with k = 4 has 603), every saved eigenvector belongs to
eigenvalue 0.

### 2. Choosing k: `knn_graph.py`

Builds the mutual kNN graph for `K` and prints edges, degrees, isolated points,
the number of components and the largest component sizes, without computing
eigenvalues. k = 4 is the smallest k that still gives one main component
(10,680 points); smaller k keeps fringe points out of the hull.

### 3. Spectrum: `plot_eigenvalues.py`

Set `EIG_FILE`. Three panels: histogram of the full spectrum, all nonzero
eigenvalues in order (log scale), and the first 100 nonzero eigenvalues (log
scale). The terminal shows the number of zero eigenvalues and the five largest
jumps λᵢ₊₁ / λᵢ. Saves `<EIG_FILE without .csv>.png`.

### 4. Eigenvector tools

All read the eigenvalue/eigenvector/components files from `graph.py`, matched
by name. `INDEX` counts from 0, like the `index` column of the eigenvalue file.

- **`lobe.py`** (`EIG_FILE`, `INDEX`): prints the eigenvalue, warns if it is
  repeated, and lists the components that contain the eigenvector's nonzero
  entries.
- **`plot_lobe.py`** (`VEC_FILE`, `INDEX`, `AXES`): 3D scatter of the points
  where the eigenvector is nonzero, colored blue (negative) to red (positive).
  Axes are numbered 1 = x … 6 = pz.
- **`plot_smallest.py`** (`EIG_FILE`, `N`): skips the zero eigenvalues and
  saves `plot_lobe` figures for the next `N` eigenvectors to
  `lobes_<method>_<value>/eigvec_<index>.png`.
- **`linear_fit.py`** (`VEC_FILE`, `INDICES`, `NORMALIZED`): fits each
  phase-space coordinate by least squares from the spectral coordinates given
  by the eigenvectors in `INDICES` (Rⁿ → R⁶). Prints correlations, R² per
  coordinate and the combined R². A high R² for a single eigenvector means a
  smooth linear ramp along the cloud (elongation) rather than a bottleneck.
  Set `NORMALIZED = True` for eigenvectors of L_sym; they are converted to
  f = D^{-1/2} u, with degrees from the graph rebuilt from the file name.
- **`check_rayleigh.py`** (`K`): for mutual kNN with the unnormalized
  Laplacian, finds the largest gap among the saved nonzero eigenvalues and
  reports, for the mode just below it, the Rayleigh quotient, the eigen-residual,
  the effective number of nodes it lives on, and how much of its mass sits on
  low-degree, outer and sparse points of the main component. Writes
  `rayleigh_diagnostics.csv`.

### 5. PCA vs Isomap: `compare_pca_iso.py`

Uses only the main hull (`in_main == 1` in `HULL_FILE`, default
`components_mknn_4.csv`).

- **PCA:** centers the hull and prints explained variance and loadings.
- **Isomap**, for each k in `KS`: kNN graph (OR rule) with Euclidean edge
  lengths, all-pairs shortest paths, classical MDS. Skips k if the graph is not
  connected.
- **Comparison:** residual variance 1 − corr(target, embedding distances)² for
  d = 1 … `MAX_DIM`, with Euclidean distances as the target for PCA and
  geodesic distances for Isomap, estimated on `N_PAIRS` random pairs.

Saves and shows `pca_3d.png`, `isomap_k<k>_3d.png` and `compare_pca_iso.png`.

### 6. Raw projections: `plot_projection.py`

3D scatter of three coordinates chosen by `AXES` (1 = x … 6 = pz). `DATA_FILE`
can be `centered_results.csv` or the raw `new_big_results.csv` (plotted in cm
and MeV/c).

## Findings so far

- **Fringe points:** with the unnormalized Laplacian, the smallest nonzero
  eigenvectors sit on a handful of sparse, low-degree points attached to the
  main component by one or two edges. They are sampling-density effects, not
  separate lobes. Smaller k in mutual kNN detaches them from the hull.
- **No bottleneck:** with L_sym there is no eigengap at the bottom of the
  spectrum, and the first nonzero eigenvector is a broad linear ramp.
- **Shape:** on the k = 4 hull, PCA needs about 5–6 dimensions, and Isomap
  never has lower residual variance than PCA for any k tried, so there is no
  detectable curvature. In momentum the hull reaches the edges of the sampled
  range, so it is cut off by the sampling box there.

## Other files

- `preprocess.py`: older alternative scaling (per-coordinate z-score or
  [-1, 1] range), not used by the current pipeline.
- `report.tex`: project report.
