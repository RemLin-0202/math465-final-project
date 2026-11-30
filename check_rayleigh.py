"""Check the mode immediately below the largest relative positive eigengap.
No input files are changed. Writes rayleigh_diagnostics.csv.

    python check_rayleigh.py
"""
import numpy as np
import pandas as pd
from scipy.sparse import csgraph, triu
from scipy.spatial import cKDTree

import graph

K = 10
EIG_FILE = f'eigenvalues_mknn_{K}_un.csv'
VEC_FILE = f'eigenvectors_mknn_{K}_un.csv'

X, rows = graph.load_points(graph.DATA_FILE)
A = graph.knn_adjacency(X, K, mutual=True)
deg = np.asarray(A.sum(axis=1)).ravel()
_, labels = csgraph.connected_components(A, directed=False)
main = labels == np.argmax(np.bincount(labels))
vals = pd.read_csv(EIG_FILE).eigenvalue.to_numpy()
vec = pd.read_csv(VEC_FILE).set_index('row').loc[rows]
# Edges are counted once in the Rayleigh numerator.
edges = triu(A, k=1).tocoo()
# Predeclared diagnostics within the main component, independent of eigenvectors.
threshold = np.quantile(deg[main], .20)
low = main & (deg <= threshold)  # ties can make this more than 20% of nodes
radius = np.linalg.norm(X - X[main].mean(axis=0), axis=1)
outer = main & (radius >= np.quantile(radius[main], .80))
spacing = cKDTree(X).query(X, k=11)[0][:, -1]
sparse = main & (spacing >= np.quantile(spacing[main], .80))
print(f'Main: {main.sum()}; mean degree {deg[main].mean():.3f}')
print(f'Low-degree cutoff <= {threshold:g}; fraction {low.sum()/main.sum():.3%}')
print('Outer and sparse sets: top 20% of radius and 10th-neighbor distance.')

available = {int(c[1:]) for c in vec.columns if c.startswith('v')}
positive = np.flatnonzero(vals > 1e-8)
candidates = [j for j in positive[:-1] if j in available and j+1 in available]
chosen = [int(max(candidates, key=lambda j: vals[j+1]/vals[j]))]
records = []
# Inspect only the mode below the largest gap; indices are zero-based.
for j in chosen:
    v = vec[f'v{j}'].to_numpy()
    mass = v*v / (v@v)
    rq = np.sum(edges.data*(v[edges.row]-v[edges.col])**2)/(v@v)
    relative_residual = np.linalg.norm(deg*v-A@v-vals[j]*v)/(vals[j]*np.linalg.norm(v))
    m = mass[main]; m = m/m.sum()
    records.append(dict(index=j, eigenvalue=vals[j], next_ratio=vals[j+1]/vals[j],
        rayleigh=rq, relative_residual=relative_residual, main_mass=mass[main].sum(),
        effective_nodes=1/np.sum(m*m),
        top1pct_mass=np.sort(m)[-int(np.ceil(.01*main.sum())):].sum(),
        low_degree_mass=mass[low].sum()/mass[main].sum(),
        outer_mass=mass[outer].sum()/mass[main].sum(),
        sparse_mass=mass[sparse].sum()/mass[main].sum(),
        mass_weighted_degree=np.dot(m, deg[main])))
out = pd.DataFrame(records)
print('Largest gap in saved positive-mode window (lower index):', chosen)
print(out.to_string(index=False, float_format=lambda x: f'{x:.6g}'))
out.to_csv('rayleigh_diagnostics.csv', index=False)
