"""Tests for boxrad.post.bem_mesher (pure numpy/scipy; no boxrad geometry)."""

import numpy as np
import pytest

from boxrad.post.bem_mesher import (
    FlatRadiator, Mesh3dRadiator, check_closed, edge_stats, mesh_volume, remesh_for_bem,
)

def _box(lo, hi):
    x0,y0,z0 = lo; x1,y1,z1 = hi
    V = np.array([[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
                  [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]], float)
    F = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                  [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    return V, F

def _cylinder(r, L, n):
    """Axis z, z in [-L/2, L/2]; fan caps with center vertices; side strips."""
    th = 2*np.pi*np.arange(n)/n
    ring = np.column_stack((r*np.cos(th), r*np.sin(th)))
    V = np.vstack(([0,0,-L/2], np.column_stack((ring, np.full(n,-L/2))),
                   [0,0, L/2], np.column_stack((ring, np.full(n, L/2)))))
    cb, ct = 0, n+1
    b = lambda i: 1 + i % n
    t = lambda i: n + 2 + i % n
    F = []
    for i in range(n):
        F.append([cb, b(i+1), b(i)])
        F.append([ct, t(i), t(i+1)])
        F.append([b(i), b(i+1), t(i+1)])
        F.append([b(i), t(i+1), t(i)])
    return V, np.array(F)

def _n_seg_for_tol(r, tol):
    return int(np.ceil(np.pi / np.arccos(1 - tol / r)))

def _circle_ring(r, n):
    th = 2*np.pi*np.arange(n)/n
    return np.column_stack((r*np.cos(th), r*np.sin(th)))

def _icosphere(r, levels):
    t = (1+5**0.5)/2
    V = np.array([[-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],[0,-1,t],[0,1,t],[0,-1,-t],[0,1,-t],
                  [t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1]], float)
    F = [[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
         [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]]
    V = list(V / np.linalg.norm(V, axis=1)[:, None])
    for _ in range(levels):
        cache = {}; Fn = []
        def mid(a, b):
            k = (min(a,b), max(a,b))
            if k not in cache:
                m = V[a] + V[b]; V.append(m/np.linalg.norm(m)); cache[k] = len(V)-1
            return cache[k]
        for a,b,c in F:
            ab, bc, ca = mid(a,b), mid(b,c), mid(c,a)
            Fn += [[a,ab,ca],[b,bc,ab],[c,ca,bc],[ab,bc,ca]]
        F = Fn
    return r*np.array(V), np.array(F)


def _uv_sphere(r, n_lon, n_lat):
    """Lat-long sphere with pole fans (like a CAD tessellation)."""
    V = [[0, 0, r]]
    for i in range(1, n_lat):
        th = np.pi * i / n_lat
        for j in range(n_lon):
            ph = 2 * np.pi * j / n_lon
            V.append([r*np.sin(th)*np.cos(ph), r*np.sin(th)*np.sin(ph), r*np.cos(th)])
    V.append([0, 0, -r])
    V = np.array(V)
    idx = lambda i, j: 1 + (i - 1) * n_lon + (j % n_lon)
    F = []
    for j in range(n_lon):
        F.append([0, idx(1, j), idx(1, j + 1)])
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            a, b, c, d = idx(i, j), idx(i, j+1), idx(i+1, j+1), idx(i+1, j)
            F += [[a, d, c], [a, c, b]]
    s = len(V) - 1
    for j in range(n_lon):
        F.append([s, idx(n_lat - 1, j + 1), idx(n_lat - 1, j)])
    return V, np.array(F)


H = 0.0143  # 343/3000/8
H_RAD = 0.005


def _areas(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def _ngon_area(r, n):
    return 0.5 * n * r * r * np.sin(2 * np.pi / n)


def _check(V, F, res, refs, *, lmax_over_h=1.5, aspect_max=15.0):
    ok, msg = check_closed(res.vertices, res.faces)
    assert ok, msg
    A0 = _areas(V, F).sum()
    A1 = _areas(res.vertices, res.faces)
    assert abs(A1.sum() - A0) <= 1e-12 * A0
    v0, v1 = mesh_volume(V, F), mesh_volume(res.vertices, res.faces)
    assert abs(v1 - v0) <= 1e-12 * abs(v0)
    assert len(res.faces) == len(res.radiator_id) == len(res.w_t)
    for ri, ref in enumerate(refs):
        a = A1[res.radiator_id == ri + 1].sum()
        assert a > 0.0
        assert abs(a - ref) <= 1e-12 * ref, (ri, a, ref)
    lmax, amax, _ = edge_stats(res.vertices, res.faces)
    assert lmax <= lmax_over_h * H
    assert amax <= aspect_max
    return A1


def test_box_rect_radiator_exact():
    V, F = _box([-0.13, -0.095, -0.25], [0.07, 0.055, 0.0])
    rect = np.array([[-0.05, -0.04], [0.05, -0.04], [0.05, 0.04], [-0.05, 0.04]])
    rad = FlatRadiator(origin=np.zeros(3), R=np.eye(3), outer=rect)
    res = remesh_for_bem(V, F, [rad], H, H_RAD)
    _check(V, F, res, [0.1 * 0.08])


def test_cylinder_end_piston_fan_cap_and_strips():
    nc = _n_seg_for_tol(0.05, 1e-4)
    V, F = _cylinder(0.05, 0.5, nc)
    nr = _n_seg_for_tol(0.049, 1e-4)
    rad = FlatRadiator(origin=np.array([0, 0, 0.25]), R=np.eye(3), outer=_circle_ring(0.049, nr))
    res = remesh_for_bem(V, F, [rad], H, H_RAD)
    _check(V, F, res, [_ngon_area(0.049, nr)])
    print(f"C14-like n_tri={len(res.faces)}")
    assert len(res.faces) <= 6000


def test_union_patch_with_hole_two_radiators_orientation():
    sx, sy, sz = 0.20, 0.175, 0.03
    bx0, bx1, by0, by1, bz1 = -0.04, 0.16, -0.125, 0.125, 0.30
    o = [[-sx, -sy, 0], [sx, -sy, 0], [sx, sy, 0], [-sx, sy, 0]]
    i = [[bx0, by0, 0], [bx1, by0, 0], [bx1, by1, 0], [bx0, by1, 0]]
    ob = [[-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz]]
    it = [[bx0, by0, bz1], [bx1, by0, bz1], [bx1, by1, bz1], [bx0, by1, bz1]]
    V = np.array(o + i + ob + it, float)
    F = []
    for k in range(4):
        k1 = (k + 1) % 4
        F += [[k, k1, 4 + k1], [k, 4 + k1, 4 + k]]
        F += [[8 + k, 8 + k1, k1], [8 + k, k1, k]]
        F += [[4 + k, 4 + k1, 12 + k1], [4 + k, 12 + k1, 12 + k]]
    F += [[8, 10, 9], [8, 11, 10], [12, 13, 14], [12, 14, 15]]
    F = np.array(F)
    R = np.column_stack(([1, 0, 0], [0, 0, -1], [0, 1, 0])).astype(float)
    nw, nt = _n_seg_for_tol(0.065, 1e-4), _n_seg_for_tol(0.0125, 1e-4)
    w = FlatRadiator(origin=np.array([0.06, by1, 0.10]), R=R, outer=_circle_ring(0.065, nw))
    t = FlatRadiator(origin=np.array([0.06, by1, 0.25]), R=R, outer=_circle_ring(0.0125, nt))
    res = remesh_for_bem(V, F, [w, t], H, H_RAD)
    _check(V, F, res, [_ngon_area(0.065, nw), _ngon_area(0.0125, nt)])
    n = np.cross(res.vertices[res.faces[:, 1]] - res.vertices[res.faces[:, 0]],
                 res.vertices[res.faces[:, 2]] - res.vertices[res.faces[:, 0]])
    assert np.all(n[res.radiator_id > 0][:, 1] > 0)


def test_disjoint_parts_gap_refinement():
    nc = _n_seg_for_tol(0.075, 1e-4)
    Vc, Fc = _cylinder(0.075, 0.2, nc)
    Vc[:, 2] += 0.13
    Vs, Fs = _box([-0.15, -0.15, -0.025], [0.15, 0.15, 0.0])
    V = np.vstack((Vc, Vs))
    F = np.vstack((Fc, Fs + len(Vc)))
    Rd = np.column_stack(([1, 0, 0], [0, -1, 0], [0, 0, -1])).astype(float)
    nr = _n_seg_for_tol(0.05, 1e-4)
    rd = FlatRadiator(origin=np.array([0, 0, 0.03]), R=Rd, outer=_circle_ring(0.05, nr))
    cz = V[F].mean(axis=1)[:, 2]
    h_face = np.where((cz < 0.06) & (cz > -0.001), 0.010, H)
    res = remesh_for_bem(V, F, [rd], h_face, H_RAD)
    _check(V, F, res, [_ngon_area(0.05, nr)])
    n = np.cross(res.vertices[res.faces[:, 1]] - res.vertices[res.faces[:, 0]],
                 res.vertices[res.faces[:, 2]] - res.vertices[res.faces[:, 0]])
    assert np.all(n[res.radiator_id > 0][:, 2] < 0)


def test_curved_facets_under_target_are_kept():
    V, F = _icosphere(0.1, 4)
    c = V[F].mean(axis=1)
    th = np.arccos(c[:, 2] / np.linalg.norm(c, axis=1))
    cap = np.flatnonzero(th < np.deg2rad(15))
    res = remesh_for_bem(V, F, [Mesh3dRadiator(faces=cap, weights=np.ones(len(cap)))], H, H_RAD)
    _check(V, F, res, [_areas(V, F[cap]).sum()])
    # facets away from the cap are untouched
    assert res.n_remeshed_patches < 0.1 * res.n_patches


def test_radiator_touching_face_boundary_raises():
    nc = 64
    V, F = _cylinder(0.05, 0.5, nc)
    rad = FlatRadiator(origin=np.array([0, 0, 0.25]), R=np.eye(3), outer=_circle_ring(0.05, nc))
    with pytest.raises(ValueError, match="touches its face boundary"):
        remesh_for_bem(V, F, [rad], H, H_RAD)


def test_open_mesh_raises():
    V, F = _box([0, 0, 0], [1, 1, 1])
    with pytest.raises(ValueError, match="not closed"):
        remesh_for_bem(V, F[:-1], [], 0.5, 0.5)


def test_pole_fan_sphere_cap_refined_without_gabriel_cascade():
    # CAD-like lat-long sphere: thin pole-fan triangles under the cap.
    V, F = _uv_sphere(0.1, 72, 36)
    c = V[F].mean(axis=1)
    th = np.arccos(c[:, 2] / np.linalg.norm(c, axis=1))
    cap = np.flatnonzero(th < np.deg2rad(15))
    res = remesh_for_bem(V, F, [Mesh3dRadiator(faces=cap, weights=np.ones(len(cap)))], H, H_RAD)
    _check(V, F, res, [_areas(V, F[cap]).sum()], aspect_max=15.0)
    E = res.vertices[res.faces[res.radiator_id == 1]]
    assert np.linalg.norm(E - np.roll(E, -1, axis=1), axis=2).max() <= H_RAD * (1 + 1e-9)
    assert res.n_remeshed_patches < 0.2 * res.n_patches


def test_c14_bem_tessellation_thin_annulus_and_strips():
    # Regression: bem_geometry-like tessellation (0.25 mm sag -> 32-gon), radiator
    # r = 0.049 in a cap of inscribed radius 0.04976 (0.76 mm annulus): Qhull
    # emitted chains of flat triangles; strips 0.5 m x 10 mm have no interior points.
    nc = _n_seg_for_tol(0.05, 2.5e-4)
    V, F = _cylinder(0.05, 0.5, nc)
    nr = _n_seg_for_tol(0.049, 5e-5)
    rad = FlatRadiator(origin=np.array([0, 0, 0.25]), R=np.eye(3), outer=_circle_ring(0.049, nr))
    for h in (0.02, H):
        res = remesh_for_bem(V, F, [rad], h, H_RAD)
        ok, msg = check_closed(res.vertices, res.faces)
        assert ok, msg
        A1 = _areas(res.vertices, res.faces)
        assert abs(A1.sum() - _areas(V, F).sum()) <= 1e-12 * _areas(V, F).sum()
        a = A1[res.radiator_id == 1].sum()
        assert abs(a - _ngon_area(0.049, nr)) <= 1e-12 * a
        assert np.all(A1 > 0)
        _, amax, _ = edge_stats(res.vertices, res.faces)
        assert amax <= 25.0


def test_boundary_only_strip_patches_ear_clipped():
    V, F = _box([-0.25, -0.005, -0.005], [0.25, 0.005, 0.005])
    res = remesh_for_bem(V, F, [], 0.02, 0.02)
    ok, msg = check_closed(res.vertices, res.faces)
    assert ok, msg
    A1 = _areas(res.vertices, res.faces)
    assert np.all(A1 > 1e-12)
    assert abs(A1.sum() - _areas(V, F).sum()) <= 1e-12 * _areas(V, F).sum()
    lmax, amax, _ = edge_stats(res.vertices, res.faces)
    assert lmax <= 1.5 * 0.02  # strip cells 20 x 10 mm: diagonal 22.4 mm
    assert amax <= 5.0