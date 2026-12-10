"""Spherical-cap dome rim extraction from mesh3d radiator tessellation."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np


def weld_vertices(verts: np.ndarray, tris: np.ndarray, *, decimals: int = 11):
    """Merge coincident mesh vertices so boundary loops are well-formed."""
    keys: dict[tuple[float, ...], int] = {}
    remap = np.empty(verts.shape[0], dtype=np.int64)
    unique: list[np.ndarray] = []
    for i, p in enumerate(verts):
        key = tuple(np.round(p, decimals))
        if key not in keys:
            keys[key] = len(unique)
            unique.append(p)
        remap[i] = keys[key]
    return np.asarray(unique, dtype=np.float64), remap[tris]


def in_plane_radii(
    points: np.ndarray, center: np.ndarray, e_hat: np.ndarray
) -> np.ndarray:
    d = points - center
    d -= (d @ e_hat)[:, np.newaxis] * e_hat
    return np.linalg.norm(d, axis=1)


def ordered_rim_vertices(
    verts: np.ndarray,
    tris: np.ndarray,
    *,
    center: np.ndarray,
    e_hat: np.ndarray,
    a: float,
    deflection_m: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Tessellated circular-rim boundary in edge order; returns (ring, theta_i, n_rim_edges)."""
    verts, tris = weld_vertices(verts, tris)
    radii_all = in_plane_radii(verts, center, e_hat)
    rtol = max(5.0 * deflection_m, 1e-9)
    on_circle = (radii_all >= a - rtol) & (radii_all <= a + rtol)
    edge_count: dict[tuple[int, int], int] = {}
    for tri in tris:
        for e in range(3):
            i, j = int(tri[e]), int(tri[(e + 1) % 3])
            key = (i, j) if i < j else (j, i)
            edge_count[key] = edge_count.get(key, 0) + 1
    rim_edges = [
        k for k, c in edge_count.items() if c == 1 and on_circle[k[0]] and on_circle[k[1]]
    ]
    n_rim_edges = len(rim_edges)
    assert n_rim_edges >= 3, f"expected rim edges on r=a, got {n_rim_edges}"
    adj: dict[int, list[int]] = defaultdict(list)
    for i, j in rim_edges:
        adj[i].append(j)
        adj[j].append(i)
    i0, j0 = rim_edges[0]
    order = [i0, j0]
    prev, cur, closed = i0, j0, False
    for _ in range(n_rim_edges + 2):
        nbrs = [n for n in adj[cur] if n != prev]
        if not nbrs:
            break
        nxt = nbrs[0]
        if nxt == order[0]:
            closed = True
            break
        order.append(nxt)
        prev, cur = cur, nxt
    assert closed and len(order) >= 3
    rim = verts[np.asarray(order, dtype=np.int64)]
    theta = np.empty(rim.shape[0], dtype=np.float64)
    for i in range(rim.shape[0]):
        chord = float(np.linalg.norm(rim[(i + 1) % rim.shape[0]] - rim[i]))
        theta[i] = 2.0 * math.asin(min(1.0, chord / (2.0 * a)))
    return rim, theta, n_rim_edges