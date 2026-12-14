"""Directed grids with a source and r vertices of demand d0."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csc_matrix


@dataclass(frozen=True)
class Network:
    """edges[e] gives the vertices that edge e leaves and enters, in that order.

    grid and direct contain the indices of the grid edges and direct edges.
    """

    B: csc_matrix
    b: np.ndarray
    c: np.ndarray
    u: np.ndarray
    x0: np.ndarray
    positions: np.ndarray
    edges: np.ndarray
    grid: np.ndarray
    direct: np.ndarray


def grid(r, p, d0, c_dir, seed):
    """Return B, b, c, u, a feasible flow x0 and the grid for plotting.

    Vertex i*r + j has coordinates (i, j). The source is vertex r*r.
    With a fixed seed, increasing p closes further edges in the same order.
    """
    if not isinstance(r, (int, np.integer)) or r < 2:
        raise ValueError("Use an integer r >= 2.")
    if not np.isfinite([p, d0, c_dir]).all() or not (0 <= p <= 1 and d0 > 0 and c_dir >= 0):
        raise ValueError("Use 0 <= p <= 1, positive demand and a nonnegative direct cost.")

    s = r * r
    positions = [(i, j) for i in range(r) for j in range(r)]
    arcs = sorted((i * r + j, x * r + y) for i, j in positions
                  for x, y in ((i-1, j), (i+1, j), (i, j-1), (i, j+1))
                  if 0 <= x < r and 0 <= y < r)
    m = len(arcs)
    edges = np.array(arcs + [(s, j) for j in range(r)] + [(s, s-r+j) for j in range(r)])
    direct = np.arange(m + r, m + 2*r)
    positions.append((-1, (r - 1) / 2))

    B = csc_matrix((np.tile([1., -1.], len(edges)),
                    (edges.ravel(), np.repeat(np.arange(len(edges)), 2))),
                   shape=(s + 1, len(edges)))
    b = np.zeros(s + 1)
    b[s-r:s] = -d0
    b[s] = r * d0

    rng = np.random.Generator(np.random.PCG64(seed))
    u = np.full(len(edges), d0, dtype=float)
    c = np.zeros(len(edges))
    c[direct] = c_dir
    for e in range(m):
        u[e] = rng.integers(5, 16)
        c[e] = rng.integers(1, 6)
    order = np.random.Generator(np.random.PCG64(seed + 1000)).permutation(m)
    u[order[:int(p * m)]] = 0

    x0 = np.zeros(len(edges))
    x0[direct] = d0
    return Network(B, b, c, u, x0, np.array(positions), edges, np.arange(m), direct)
