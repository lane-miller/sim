"""In-house BEM surface mesher for boxrad validation (step 13).

Input: a closed, welded, outward-oriented triangle mesh (the boxrad solid) plus
radiator descriptions. Output: a conforming mesh whose planar patches have been
remeshed near-isotropically, with flat radiators imprinted exactly.

Method
------
1. Planar patches: maximal edge-connected sets of faces with the same plane
   (n_i . n_0 >= 1 - 1e-12, vertices within 1e-9 L of the plane) and the same
   mesh3d radiator tag.
2. Every edge between two patches carries one shared, sorted list of split
   parameters t in (0, 1); both patches use the same points, so the result is
   conforming by construction.
3. Flat radiator outlines (rings) are inserted into their host patch as
   internal constraint polylines, subdivided to h_rad.
4. In non-convex patches and patches with radiator rings, constraint segments
   are split until Gabriel (no other constraint point strictly inside any
   segment's diametral circle); a Gabriel segment is an edge of every Delaunay
   triangulation. Convex ring-free patches skip this: their boundary segments
   are convex-hull edges, which every Delaunay triangulation contains. This
   avoids non-terminating splitting near small angles (CAD pole fans).
5. Interior points: an equilateral lattice at 0.85 h (0.85 h_rad inside
   radiators), dropped near constraints and inside diametral circles.
6. scipy.spatial.Delaunay per patch (Qhull, permissive license); triangles whose
   centroid is outside the patch domain are discarded. Zero-area triangles from
   collinear points are repaired; if that fails on a boundary-only patch (no
   interior points, no ring, one loop; e.g. a narrow strip), greedy ear
   clipping is used instead.

A patch with every edge <= its target, no split chains and no radiator ring is
kept unchanged (curved CAD facets already under target).

Dependencies: numpy, scipy only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_F64 = np.float64
_COPLANAR = 1e-12
_GABRIEL_MARGIN = -1e-7  # strictly inside the diametral circle (on-circle points do not block a boundary edge)


@dataclass
class FlatRadiator:
    """Flat radiator: outline in its own 2-D frame.

    origin: (3,) world point of the 2-D origin; R: (3, 3), columns x, y, n.
    outer: (m, 2) ring (no repeated closing vertex); holes: list of rings.
    weight: Neumann weight w_t on its triangles (1 for axial or uniform_normal).
    """

    origin: np.ndarray
    R: np.ndarray
    outer: np.ndarray
    holes: list = field(default_factory=list)
    weight: float = 1.0


@dataclass
class Mesh3dRadiator:
    """3-D radiator: indices into the input faces; per-face weights."""

    faces: np.ndarray
    weights: np.ndarray  # (len(faces),) e.n_t (axial) or 1 (uniform_normal)


@dataclass
class BemMesh:
    vertices: np.ndarray
    faces: np.ndarray
    radiator_id: np.ndarray  # 0 = rigid, i+1 = radiator i
    w_t: np.ndarray
    n_remeshed_patches: int
    n_patches: int


# ----------------------------------------------------------------------------
# small geometry helpers


def _tri_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a2 = np.linalg.norm(n, axis=1)
    return n / a2[:, None], 0.5 * a2


def _signed_area_2d(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _points_in_rings(pts, rings):
    """Even-odd point-in-polygon over a set of rings (outer + holes)."""
    inside = np.zeros(len(pts), dtype=bool)
    px, py = pts[:, 0][:, None], pts[:, 1][:, None]
    for r in rings:
        x0, y0 = r[:, 0][None, :], r[:, 1][None, :]
        x1, y1 = np.roll(r[:, 0], -1)[None, :], np.roll(r[:, 1], -1)[None, :]
        cond = (y0 > py) != (y1 > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
        cross = cond & (px < xint)
        inside ^= (np.count_nonzero(cross, axis=1) % 2).astype(bool)
    return inside


def _seg_point_dist(p, a, b):
    """Distance from points p (k,2) to segments a,b (m,2) -> (k,m)."""
    ab = b - a
    L2 = np.maximum(np.sum(ab * ab, axis=1), 1e-300)
    ap = p[:, None, :] - a[None, :, :]
    t = np.clip(np.sum(ap * ab[None], axis=2) / L2[None], 0.0, 1.0)
    proj = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(p[:, None, :] - proj, axis=2)


def _lattice(xmin, ymin, xmax, ymax, s):
    dy = s * np.sqrt(3.0) / 2.0
    ys = np.arange(ymin, ymax + dy, dy)
    out = []
    for k, y in enumerate(ys):
        x0 = xmin + (0.5 * s if k % 2 else 0.0)
        xs = np.arange(x0, xmax + s, s)
        out.append(np.column_stack((xs, np.full_like(xs, y))))
    return np.vstack(out) if out else np.zeros((0, 2))


# ----------------------------------------------------------------------------
# main entry


def remesh_for_bem(V, F, radiators, h_face, h_rad):
    """Remesh a closed solid for BEM.

    V (n,3), F (m,3) closed welded outward mesh. radiators: list of
    FlatRadiator | Mesh3dRadiator (order = radiator id - 1). h_face: (m,)
    target edge per input face (h_target(f), or h_gap near gaps). h_rad: target
    on and inside flat radiators (and on mesh3d radiator patches).
    """
    V = np.asarray(V, dtype=_F64)
    F = np.asarray(F, dtype=np.int64)
    h_face = np.broadcast_to(np.asarray(h_face, dtype=_F64), (len(F),)).copy()
    L = float(np.linalg.norm(V.max(0) - V.min(0)))
    tol_d = 1e-9 * L
    nrm, area = _tri_normals(V, F)

    # mesh3d tags
    tag3 = np.zeros(len(F), dtype=np.int64)
    w3 = np.zeros(len(F))
    for ri, rd in enumerate(radiators):
        if isinstance(rd, Mesh3dRadiator):
            idx = np.asarray(rd.faces, dtype=np.int64)
            if np.any(tag3[idx]):
                raise ValueError(f"radiator {ri}: faces already tagged")
            tag3[idx] = ri + 1
            w3[idx] = np.asarray(rd.weights, dtype=_F64)
            h_face[idx] = np.minimum(h_face[idx], h_rad)

    # edge -> faces
    he = {}
    for fi, (a, b, c) in enumerate(F):
        for u, v in ((a, b), (b, c), (c, a)):
            if (u, v) in he:
                raise ValueError(f"non-manifold half-edge {(u, v)}")
            he[(int(u), int(v))] = fi
    for (u, v) in he:
        if (v, u) not in he:
            raise ValueError("input mesh is not closed")

    # planar patches
    patch = -np.ones(len(F), dtype=np.int64)
    patches = []
    for seed in range(len(F)):
        if patch[seed] >= 0:
            continue
        pid = len(patches)
        n0 = nrm[seed]
        p0 = V[F[seed, 0]]
        stack, members = [seed], []
        patch[seed] = pid
        while stack:
            fi = stack.pop()
            members.append(fi)
            a, b, c = F[fi]
            for u, v in ((a, b), (b, c), (c, a)):
                fj = he[(int(v), int(u))]
                if patch[fj] >= 0 or tag3[fj] != tag3[seed]:
                    continue
                if float(nrm[fj] @ n0) < 1.0 - _COPLANAR:
                    continue
                if np.max(np.abs((V[F[fj]] - p0) @ n0)) > tol_d:
                    continue
                patch[fj] = pid
                stack.append(fj)
        patches.append(np.array(members, dtype=np.int64))
    n_p = len(patches)
    h_patch = np.array([h_face[m].min() for m in patches])

    # patch frames and boundary loops (vertex ids)
    frames, loops = [], []
    for pid, mem in enumerate(patches):
        n0 = nrm[mem[0]]
        e1 = V[F[mem[0], 1]] - V[F[mem[0], 0]]
        e1 -= (e1 @ n0) * n0
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n0, e1)
        frames.append((V[F[mem[0], 0]].copy(), e1, e2, n0))
        hes = set()
        for fi in mem:
            a, b, c = (int(x) for x in F[fi])
            hes.update(((a, b), (b, c), (c, a)))
        nxt = {}
        for (u, v) in hes:
            if (v, u) not in hes:
                if u in nxt:
                    raise ValueError(f"patch {pid}: pinched at vertex {u}")
                nxt[u] = v
        seen, lps = set(), []
        for s in nxt:
            if s in seen:
                continue
            lp, u = [], s
            while u not in seen:
                seen.add(u)
                lp.append(u)
                u = nxt[u]
            if u != s:
                raise ValueError(f"patch {pid}: open boundary loop")
            lps.append(lp)
        loops.append(lps)

    def to2d(pid, X):
        o, e1, e2, _ = frames[pid]
        d = np.atleast_2d(X) - o
        return np.column_stack((d @ e1, d @ e2))

    # shared edge splits: key (min,max) -> sorted t list measured from min
    splits = {}
    for pid in range(n_p):
        for lp in loops[pid]:
            for i, u in enumerate(lp):
                v = lp[(i + 1) % len(lp)]
                key = (min(u, v), max(u, v))
                if key in splits:
                    continue
                fj = he[(v, u)]
                h_e = min(h_patch[pid], h_patch[patch[fj]])
                Le = float(np.linalg.norm(V[v] - V[u]))
                n = max(1, int(np.ceil(Le / h_e - 1e-9)))
                splits[key] = [k / n for k in range(1, n)]

    # flat radiator rings, assigned to host patches (stored in patch 2-D)
    rings = {pid: [] for pid in range(n_p)}  # pid -> list of [ri, pts2d, closed]
    host_of = {}
    for ri, rd in enumerate(radiators):
        if not isinstance(rd, FlatRadiator):
            continue
        Rm = np.asarray(rd.R, dtype=_F64)
        o = np.asarray(rd.origin, dtype=_F64)
        all_rings = [np.asarray(rd.outer, dtype=_F64)] + [
            np.asarray(h, dtype=_F64) for h in rd.holes
        ]
        w_rings = [o + r @ Rm[:, :2].T for r in all_rings]
        c3 = w_rings[0].mean(axis=0)
        host = None
        for pid, mem in enumerate(patches):
            o_p, _, _, n0 = frames[pid]
            if abs(float(n0 @ Rm[:, 2])) < 1.0 - _COPLANAR:
                continue
            if np.max(np.abs((w_rings[0] - o_p) @ n0)) > tol_d:
                continue
            bnd = [to2d(pid, V[lp]) for lp in loops[pid]]
            if np.all(_points_in_rings(to2d(pid, w_rings[0]), bnd)):
                host = pid
                break
        if host is None:
            raise ValueError(
                f"radiator {ri}: no planar host patch contains it "
                "(off the surface, overhanging, or touches its face boundary)"
            )
        bnd_pts = [to2d(host, V[lp]) for lp in loops[host]]
        segs_a = np.vstack([b for b in bnd_pts])
        segs_b = np.vstack([np.roll(b, -1, axis=0) for b in bnd_pts])
        for wr in w_rings:
            r2 = to2d(host, wr)
            if _signed_area_2d(r2) == 0.0:
                raise ValueError(f"radiator {ri}: degenerate ring")
            if np.min(_seg_point_dist(r2, segs_a, segs_b)) <= tol_d:
                raise ValueError(f"radiator {ri}: outline touches its face boundary")
            # subdivide to h_rad
            pts = []
            for i in range(len(r2)):
                a, b = r2[i], r2[(i + 1) % len(r2)]
                n = max(1, int(np.ceil(np.linalg.norm(b - a) / h_rad - 1e-9)))
                for k in range(n):
                    pts.append(a + (b - a) * (k / n))
            rings[host].append([ri, np.array(pts), w_rings])
        host_of[ri] = host

    # which patches get remeshed
    def patch_needs(pid):
        if rings[pid]:
            return True
        for lp in loops[pid]:
            for i, u in enumerate(lp):
                v = lp[(i + 1) % len(lp)]
                if splits[(min(u, v), max(u, v))]:
                    return True
        mem = patches[pid]
        E = V[F[mem]]
        le = np.linalg.norm(E - np.roll(E, -1, axis=1), axis=2).max()
        return bool(le > h_patch[pid] * (1 + 1e-9))

    def patch_constraints(pid):
        """2-D constraint points and segment index pairs for a patch."""
        pts, segs, ids = [], [], []  # ids: ('v', vid) | ('e', key, t) | ('r', ri, k)
        for lp in loops[pid]:
            start = len(pts)
            for i, u in enumerate(lp):
                v = lp[(i + 1) % len(lp)]
                key = (min(u, v), max(u, v))
                ts = splits[key] if u == key[0] else [1.0 - t for t in reversed(splits[key])]
                pts.append(V[u])
                ids.append(("v", u))
                for t in ts:
                    pts.append(V[u] + (V[v] - V[u]) * t)
                    tk = t if u == key[0] else 1.0 - t
                    ids.append(("e", key, tk))
            m = len(pts) - start
            segs += [(start + i, start + (i + 1) % m) for i in range(m)]
        p2 = to2d(pid, np.array(pts)) if pts else np.zeros((0, 2))
        for ring in rings[pid]:
            start = len(p2)
            rp = ring[1]
            p2 = np.vstack((p2, rp))
            ids += [("r", id(ring), k) for k in range(len(rp))]
            m = len(rp)
            segs += [(start + i, start + (i + 1) % m) for i in range(m)]
        return p2, np.array(segs, dtype=np.int64), ids

    remesh = [patch_needs(pid) for pid in range(n_p)]

    # Convex, ring-free patches need no Gabriel enforcement: their boundary
    # segments lie on the convex hull of the patch points, and hull edges are
    # always Delaunay edges. Skipping them avoids non-terminating splitting near
    # small angles (e.g. CAD pole fans on spheres).
    def _is_convex(pid):
        if rings[pid] or len(loops[pid]) != 1:
            return False
        p = to2d(pid, V[loops[pid][0]])
        d1 = np.roll(p, -1, axis=0) - p
        d2 = np.roll(d1, -1, axis=0)
        cr = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        scale = float(np.max(np.sum(d1 * d1, axis=1)))
        sg = np.sign(_signed_area_2d(p))
        return bool(np.all(sg * cr >= -1e-12 * scale))

    convex = [_is_convex(pid) for pid in range(n_p)]

    # Gabriel splitting, global (shared edges propagate to both patches)
    from scipy.spatial import cKDTree

    total = 0
    while True:
        changed = False
        for pid in range(n_p):
            if not remesh[pid] or convex[pid]:
                continue
            while True:
                p2, segs, ids = patch_constraints(pid)
                a, b = p2[segs[:, 0]], p2[segs[:, 1]]
                mid = 0.5 * (a + b)
                rad = 0.5 * np.linalg.norm(b - a, axis=1)
                tree = cKDTree(p2)
                hits = tree.query_ball_point(mid, rad * (1 + _GABRIEL_MARGIN))
                bad = [si for si, hl in enumerate(hits)
                       if any(h not in (segs[si, 0], segs[si, 1]) for h in hl)]
                if not bad:
                    break
                # split every encroached segment of this patch at once
                ring_ins = {}
                for si in bad:
                    if rad[si] < 1e-6 * h_patch[pid]:
                        raise ValueError(f"patch {pid}: Gabriel splitting does not terminate")
                    i0, i1 = segs[si]
                    ida, idb = ids[i0], ids[i1]
                    if ida[0] == "r":
                        ring_ins.setdefault(ida[1], []).append(ida[2])
                    else:
                        def t_of(idx, key):
                            if idx[0] == "e":
                                return idx[2]
                            return 0.0 if idx[1] == key[0] else 1.0
                        key = ida[1] if ida[0] == "e" else (idb[1] if idb[0] == "e" else None)
                        if key is None:
                            u, v = ida[1], idb[1]
                            key = (min(u, v), max(u, v))
                        tm = 0.5 * (t_of(ida, key) + t_of(idb, key))
                        splits[key] = sorted(set(splits[key] + [tm]))
                        for fx in (he[(key[0], key[1])], he[(key[1], key[0])]):
                            if not remesh[patch[fx]]:
                                remesh[patch[fx]] = True
                                changed = True
                for ring in rings[pid]:
                    ks = ring_ins.get(id(ring))
                    if not ks:
                        continue
                    rp = ring[1]
                    for k in sorted(ks, reverse=True):
                        rp = np.insert(rp, k + 1, 0.5 * (rp[k] + rp[(k + 1) % len(rp)]), axis=0)
                    ring[1] = rp
                changed = True
                total += 1
                if total > 100000:
                    raise ValueError("Gabriel splitting did not converge")
        if not changed:
            break
        # a boundary split may encroach in a neighbor; loop until stable
        stable = True
        for pid in range(n_p):
            if not remesh[pid] or convex[pid]:
                continue
            p2, segs, ids = patch_constraints(pid)
            a, b = p2[segs[:, 0]], p2[segs[:, 1]]
            mid = 0.5 * (a + b)
            rad = 0.5 * np.linalg.norm(b - a, axis=1)
            hits = cKDTree(p2).query_ball_point(mid, rad * (1 + _GABRIEL_MARGIN))
            if any(any(h not in (segs[si, 0], segs[si, 1]) for h in hl)
                   for si, hl in enumerate(hits)):
                stable = False
                break
        if stable:
            break

    # assemble
    from scipy.spatial import Delaunay

    out_V = [V]
    n_v = len(V)
    edge_vid = {}

    def vid_edge(key, t):
        nonlocal n_v
        k = (key, round(t, 15))
        if k not in edge_vid:
            out_V.append((V[key[0]] + (V[key[1]] - V[key[0]]) * t)[None])
            edge_vid[k] = n_v
            n_v += 1
        return edge_vid[k]

    ring_vid = {}
    out_F, out_r, out_w = [], [], []
    n_rem = 0
    for pid in range(n_p):
        mem = patches[pid]
        if not remesh[pid]:
            out_F.append(F[mem])
            out_r.append(tag3[mem])
            out_w.append(w3[mem])
            continue
        n_rem += 1
        p2, segs, ids = patch_constraints(pid)
        bnd = [to2d(pid, V[lp]) for lp in loops[pid]]
        # radiator regions in patch 2-D
        rad_regions = []
        for ring in rings[pid]:
            ri = ring[0]
            if all(r[0] != ri for r in rad_regions):
                ws = ring[2]
                rad_regions.append((ri, [to2d(pid, w) for w in ws]))
        # lattice
        xmin, ymin = p2.min(0)
        xmax, ymax = p2.max(0)
        h_host = h_patch[pid]
        cand = _lattice(xmin, ymin, xmax, ymax, 0.85 * h_host)
        if rad_regions:
            fine = []
            for ri, rr in rad_regions:
                lo, hi = rr[0].min(0), rr[0].max(0)
                f_ = _lattice(lo[0], lo[1], hi[0], hi[1], 0.85 * h_rad)
                fine.append(f_[_points_in_rings(f_, rr)])
            in_any = np.zeros(len(cand), dtype=bool)
            for ri, rr in rad_regions:
                in_any |= _points_in_rings(cand, rr)
            cand = np.vstack([cand[~in_any]] + fine)
        if len(cand):
            cand = cand[_points_in_rings(cand, bnd)]
        if len(cand):
            spacing = np.full(len(cand), 0.85 * h_host)
            for ri, rr in rad_regions:
                spacing[_points_in_rings(cand, rr)] = 0.85 * h_rad
            a, b = p2[segs[:, 0]], p2[segs[:, 1]]
            keep = np.ones(len(cand), dtype=bool)
            for c0 in range(0, len(cand), 512):
                sl = slice(c0, c0 + 512)
                d = _seg_point_dist(cand[sl], a, b)
                keep[sl] &= d.min(axis=1) >= 0.5 * spacing[sl]
                mid = 0.5 * (a + b)
                r = 0.5 * np.linalg.norm(b - a, axis=1)
                dm = np.linalg.norm(cand[sl][:, None, :] - mid[None], axis=2)
                keep[sl] &= np.all(dm > r[None] * 1.05, axis=1)
            cand = cand[keep]
        P = np.vstack((p2, cand)) if len(cand) else p2
        try:
            tri = Delaunay(P).simplices
            tri = _fix_collinear(P, tri)
            cen = P[tri].mean(axis=1)
            tri = tri[_points_in_rings(cen, bnd)]
        except RuntimeError:
            # Qhull's forced triangulation can emit unrepairable zero-area
            # chains on exactly rectangular point sets; a boundary-only patch
            # (e.g. a narrow strip) falls back to quality-greedy ear clipping
            if len(cand) or rings[pid] or len(loops[pid]) != 1:
                raise
            tri = _ear_clip(P)
        # constraint check (Gabriel / convex hull guarantees it)
        E = set()
        for t in tri:
            for i in range(3):
                u, v = int(t[i]), int(t[(i + 1) % 3])
                E.add((min(u, v), max(u, v)))
        missing = [s for s in segs if (min(s), max(s)) not in E]
        if missing:
            raise RuntimeError(f"patch {pid}: {len(missing)} constraint segments missing")
        # global ids
        gid = np.empty(len(P), dtype=np.int64)
        o, e1, e2, n0 = frames[pid]
        for k, idk in enumerate(ids):
            if idk[0] == "v":
                gid[k] = idk[1]
            elif idk[0] == "e":
                gid[k] = vid_edge(idk[1], idk[2])
            else:
                rk = (idk[1], idk[2])
                if rk not in ring_vid:
                    out_V.append((o + P[k, 0] * e1 + P[k, 1] * e2)[None])
                    ring_vid[rk] = n_v
                    n_v += 1
                gid[k] = ring_vid[rk]
        for k in range(len(ids), len(P)):
            out_V.append((o + P[k, 0] * e1 + P[k, 1] * e2)[None])
            gid[k] = n_v
            n_v += 1
        Fp = gid[tri]
        # orientation: 2-D frame (e1, e2, n0) is right-handed, so CCW in 2-D
        # is outward along n0
        s = _signed_tri_2d(P, tri)
        Fp[s < 0] = Fp[s < 0][:, [0, 2, 1]]
        rid = np.full(len(Fp), int(tag3[mem[0]]), dtype=np.int64)
        ww = np.full(len(Fp), float(w3[mem[0]]))
        cen = P[tri].mean(axis=1)
        for ri, rr in rad_regions:
            m = _points_in_rings(cen, rr)
            rid[m] = ri + 1
            ww[m] = radiators[ri].weight
        out_F.append(Fp)
        out_r.append(rid)
        out_w.append(ww)

    Vo = np.vstack(out_V)
    Fo = np.vstack(out_F)
    return BemMesh(Vo, Fo, np.concatenate(out_r), np.concatenate(out_w), n_rem, n_p)


def _ear_clip(P):
    """Triangulate a simple polygon given by all points P (in boundary order).

    Greedy: at each step clip the valid ear (strictly convex, no other remaining
    vertex inside or on it) whose triangle has the largest minimum angle.
    Collinear vertices are never ears, so no zero-area triangle is produced.
    """
    n = len(P)
    idx = list(range(n))
    if _signed_area_2d(P) < 0:
        idx.reverse()
    scale = float(np.ptp(P, axis=0).max()) ** 2
    eps = 1e-14 * scale
    out = []

    def cross(a, b, c):
        return (P[b, 0] - P[a, 0]) * (P[c, 1] - P[a, 1]) - (P[b, 1] - P[a, 1]) * (P[c, 0] - P[a, 0])

    def min_angle(a, b, c):
        A, B, C = P[a], P[b], P[c]
        la, lb, lc = np.linalg.norm(B - C), np.linalg.norm(C - A), np.linalg.norm(A - B)
        ang = []
        for x, y, z in ((la, lb, lc), (lb, lc, la), (lc, la, lb)):
            ang.append(np.arccos(np.clip((y * y + z * z - x * x) / (2 * y * z), -1, 1)))
        return min(ang)

    while len(idx) > 3:
        m = len(idx)
        best, best_q = None, -1.0
        for k in range(m):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % m]
            if cross(a, b, c) <= eps:
                continue
            ok = True
            for j in idx:
                if j in (a, b, c):
                    continue
                if (cross(a, b, j) >= -eps and cross(b, c, j) >= -eps
                        and cross(c, a, j) >= -eps):
                    ok = False
                    break
            if not ok:
                continue
            q = min_angle(a, b, c)
            if q > best_q:
                best, best_q = k, q
        if best is None:
            raise RuntimeError("ear clipping found no valid ear (degenerate polygon)")
        a, b, c = idx[best - 1], idx[best], idx[(best + 1) % m]
        out.append((a, b, c))
        idx.pop(best)
    a, b, c = idx
    if cross(a, b, c) <= eps:
        raise RuntimeError("ear clipping left a degenerate final triangle")
    out.append((a, b, c))
    return np.array(out, dtype=np.int64)


def _fix_collinear(P, tri):
    """Remove zero-area triangles that Qhull's forced triangulation can emit for
    collinear points (chains along subdivided straight boundary segments).

    A flat triangle (a, m, b) with m between a and b is resolved against its
    neighbor (a, b, x) across the long edge ab: both are replaced by (a, m, x)
    and (m, b, x). If that neighbor is itself flat, the flat is deferred until
    the neighbor has been resolved (chains resolve from the outside in). A flat
    whose long edge ab has no neighbor lies on the hull and is dropped.
    """
    tri = [tuple(int(v) for v in t) for t in tri]
    scale = float(np.ptp(P, axis=0).max()) ** 2

    def is_flat(t):
        i, j, l = t
        a2 = (P[j, 0] - P[i, 0]) * (P[l, 1] - P[i, 1]) - (P[j, 1] - P[i, 1]) * (P[l, 0] - P[i, 0])
        return abs(a2) <= 1e-14 * scale

    def split_long(t):
        for m in range(3):
            a, mm, b = t[(m + 1) % 3], t[m], t[(m + 2) % 3]
            d_ab = np.linalg.norm(P[b] - P[a])
            if abs(np.linalg.norm(P[mm] - P[a]) + np.linalg.norm(P[b] - P[mm]) - d_ab) <= 1e-12 * d_ab:
                return a, mm, b
        raise RuntimeError("degenerate Delaunay triangle without a middle vertex")

    for _ in range(10 * len(tri) + 10):
        flats = [k for k, t in enumerate(tri) if is_flat(t)]
        if not flats:
            return np.array(tri, dtype=np.int64)
        progressed = False
        for k in flats:
            t = tri[k]
            a, mm, b = split_long(t)
            nb = [q for q, u in enumerate(tri) if q != k and a in u and b in u]
            if len(nb) > 1:
                raise RuntimeError("collinear fix: edge with more than one neighbor")
            if nb and is_flat(tri[nb[0]]):
                continue  # resolve the neighbor first
            if not nb:
                tri.pop(k)
            else:
                q = nb[0]
                x = [v for v in tri[q] if v not in (a, b)][0]
                for idx in sorted((k, q), reverse=True):
                    tri.pop(idx)
                tri += [(a, mm, x), (mm, b, x)]
            progressed = True
            break
        if not progressed:
            raise RuntimeError("collinear fix: only mutually dependent flat triangles remain")
    raise RuntimeError("collinear fix did not converge")

def _signed_tri_2d(P, tri):
    a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


# ----------------------------------------------------------------------------
# checks used by tests


def check_closed(V, F):
    hes = {}
    for a, b, c in F:
        for u, v in ((a, b), (b, c), (c, a)):
            k = (int(u), int(v))
            if k in hes:
                return False, f"duplicate half-edge {k}"
            hes[k] = 1
    for (u, v) in hes:
        if (v, u) not in hes:
            return False, f"boundary half-edge {(u, v)}"
    return True, ""


def mesh_volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c)))) / 6.0


def edge_stats(V, F):
    E = V[F]
    le = np.linalg.norm(E - np.roll(E, -1, axis=1), axis=2)
    n = np.cross(E[:, 1] - E[:, 0], E[:, 2] - E[:, 0])
    A = 0.5 * np.linalg.norm(n, axis=1)
    lmax = le.max(axis=1)
    alt = 2 * A / lmax
    return le.max(), float(np.max(lmax / alt)), float(np.percentile(lmax / alt, 95))