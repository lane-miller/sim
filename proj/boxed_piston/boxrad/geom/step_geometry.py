"""STEP geometry builder: placement, solids, flat and mesh3d radiators."""

from __future__ import annotations

import hashlib
import math
import warnings
from pathlib import Path
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from boxrad.config import Config, F_MAX_CAP_HZ
from boxrad.frames import Pose, default_x_axis, orthonormal_basis
from boxrad.geom import _ocp as ocp
from boxrad.geom import poly2d
from boxrad.geom.mesh import (
    TriMesh,
    mesh_intersection_volume,
    trimesh_to_manifold,
    union_meshes,
    weld,
)
from boxrad.geom.poly2d import Outline
from boxrad.geom.step_io import _weld_face_ids, read_step
from boxrad.geomconfig import GeometrySpec, RadiatorSpec, StepPartSpec

_F64 = np.float64
_ANGULAR_DEG = 5.0
_CONTACT_TOL_M = 1e-6
_PLANE_TOL = 1e-9
_BBOX_PREFILTER_M = 1e-6


def _bbox_gap_m(
    box_a_mm: tuple[float, float, float, float, float, float],
    box_b_mm: tuple[float, float, float, float, float, float],
) -> float:
    """Axis-aligned gap between two boxes (OCP mm coords), returned in meters."""
    lo_a = np.array(box_a_mm[:3], dtype=_F64) * 1e-3
    hi_a = np.array(box_a_mm[3:], dtype=_F64) * 1e-3
    lo_b = np.array(box_b_mm[:3], dtype=_F64) * 1e-3
    hi_b = np.array(box_b_mm[3:], dtype=_F64) * 1e-3
    gaps: list[float] = []
    for k in range(3):
        g = max(float(lo_b[k] - hi_a[k]), float(lo_a[k] - hi_b[k]), 0.0)
        gaps.append(g)
    return float(math.sqrt(sum(g * g for g in gaps)))


def resolve_step_file_path(
    file: str,
    *,
    config_dir: Path | None,
    source_dir: Path | None = None,
) -> Path:
    p = Path(file)
    if p.is_absolute():
        return p.resolve()
    base = config_dir if config_dir is not None else source_dir
    if base is None:
        raise ValueError(
            f"relative STEP path {file!r} needs a config loaded from a file "
            "or an explicit config_dir"
        )
    return (Path(base) / file).resolve()


def h_nom_from_config(cfg: Config) -> float:
    num = cfg.numerics
    if num.h_override is not None:
        return float(num.h_override)
    c = cfg.air.c
    f_max = cfg.band.f_max
    if f_max is None:
        f_max = F_MAX_CAP_HZ
    lambda_min = c / float(f_max)
    return lambda_min / num.ppw


def _signed_unit_axis(v: np.ndarray) -> tuple[int, int] | None:
    a = np.asarray(v, dtype=_F64).reshape(3)
    nz = np.flatnonzero(np.abs(a) > 0.5)
    if nz.size != 1:
        return None
    i = int(nz[0])
    if abs(abs(a[i]) - 1.0) > 1e-12:
        return None
    return int(np.sign(a[i])), i


def placement_pose(step: StepPartSpec) -> Pose:
    if step.placement is not None:
        return step.placement
    return Pose.identity()


def placement_matrices(
    step: StepPartSpec,
) -> tuple[np.ndarray, np.ndarray, bool, np.ndarray, np.ndarray]:
    pose = placement_pose(step)
    exact = _signed_unit_axis(pose.normal) is not None and _signed_unit_axis(
        pose.x_axis
    ) is not None
    R = orthonormal_basis(pose.normal, pose.x_axis)
    if exact:
        R_i = np.rint(R).astype(np.int64)
        if np.all(np.abs(R_i) <= 1) and np.allclose(R_i, R, atol=1e-12):
            R = R_i.astype(_F64)
        else:
            exact = False
    t = pose.position.astype(_F64)
    T = np.eye(4, dtype=_F64)
    T[:3, :3] = R
    T[:3, 3] = t
    T_inv = np.linalg.inv(T)
    return R, t, exact, T, T_inv


def _transform_points(V: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.asarray(V, dtype=_F64) @ R.T + t


def _solid_mesh(
    shape_mm,
    *,
    deflection_m: float,
    R: np.ndarray,
    t: np.ndarray,
    angular_deg: float = _ANGULAR_DEG,
) -> tuple[TriMesh, np.ndarray]:
    defl_mm = deflection_m * 1e3
    ang = math.radians(angular_deg)
    shp_w = ocp.transform_shape(shape_mm, R, t)
    V_mm, F, fid = ocp.tessellate(shp_w, defl_mm, ang)
    V_m = V_mm * 1e-3
    lo = np.min(V_m, axis=0)
    hi = np.max(V_m, axis=0)
    w_tol = 1e-9 * max(float(np.linalg.norm(hi - lo)), 1.0)
    v, f, brep_fid = _weld_face_ids(V_m, F, fid, tol=w_tol)
    return TriMesh(v, f), brep_fid


def _map_brep_radiating_faces_to_mesh(
    brep_ids: tuple[int, ...], brep_per_tri: np.ndarray
) -> tuple[int, ...]:
    if not brep_ids:
        return ()
    want = np.asarray(brep_ids, dtype=np.int64)
    mesh_ids = np.flatnonzero(np.isin(brep_per_tri, want))
    return tuple(int(i) for i in mesh_ids)


def _triangle_centroids(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return (v0 + v1 + v2) / 3.0


def _brep_face_ids_after_union(
    *,
    solids_for_union: list,
    R: np.ndarray,
    t: np.ndarray,
    deflection_m: float,
    solid: TriMesh,
    angular_deg: float = _ANGULAR_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    """Label each triangle of a manifold-union solid with its source B-rep face id."""
    lo = solid.vertices.min(axis=0)
    hi = solid.vertices.max(axis=0)
    l_bbox = float(np.linalg.norm(hi - lo))
    cen_tol = 1e-9 * max(l_bbox, 1.0)
    ref_v: list[np.ndarray] = []
    ref_f: list[np.ndarray] = []
    ref_fid: list[np.ndarray] = []
    v_off = 0
    face_off = 0
    for shape_mm in solids_for_union:
        shp_w = ocp.transform_shape(shape_mm, R, t)
        V_mm, F, fid = ocp.tessellate(
            shp_w, deflection_m * 1e3, math.radians(angular_deg)
        )
        V_m = np.asarray(V_mm, dtype=_F64) * 1e-3
        fid_g = np.asarray(fid, dtype=np.int64) + face_off
        v, f, brep = _weld_face_ids(V_m, F, fid_g)
        ref_v.append(v)
        ref_f.append(f + v_off)
        ref_fid.append(brep)
        v_off += v.shape[0]
        if fid.size:
            face_off = int(np.max(fid_g)) + 1
    ref_mesh = TriMesh(np.vstack(ref_v), np.vstack(ref_f))
    ref_brep = np.concatenate(ref_fid)
    ref_c = _triangle_centroids(ref_mesh.vertices, ref_mesh.faces)
    out_c = _triangle_centroids(solid.vertices, solid.faces)
    n_out = solid.faces.shape[0]
    out_brep = np.full(n_out, -1, dtype=np.int64)
    matched = np.zeros(n_out, dtype=bool)
    for i, c in enumerate(out_c):
        d = np.linalg.norm(ref_c - c, axis=1)
        j = int(np.argmin(d))
        if float(d[j]) <= cen_tol:
            out_brep[i] = ref_brep[j]
            matched[i] = True
    return out_brep, matched


def _check_overlap(
    components: list[tuple[str, TriMesh]],
) -> None:
    n = len(components)
    for i in range(n):
        name_a, ma = components[i]
        va = ma.volume
        for j in range(i + 1, n):
            name_b, mb = components[j]
            vb = mb.volume
            v_int = mesh_intersection_volume(ma, mb)
            thresh = 1e-9 * min(abs(va), abs(vb))
            if v_int > thresh:
                raise ValueError(
                    f"solid parts {name_a!r} and {name_b!r} interpenetrate "
                    f"(overlap volume {v_int:g} m³); "
                    "fuse them in CAD or separate them"
                )


def _plane_face_data(face) -> tuple[np.ndarray, float, np.ndarray]:
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane

    surf = BRepAdaptor_Surface(face)
    if surf.GetType() != GeomAbs_Plane:
        raise ValueError("face is not planar")
    plane = surf.Plane()
    loc = plane.Location()
    n = plane.Axis().Direction()
    origin = np.array([loc.X(), loc.Y(), loc.Z()], dtype=_F64) * 1e-3
    normal = np.array([n.X(), n.Y(), n.Z()], dtype=_F64)
    n_len = float(np.linalg.norm(normal))
    if n_len < 1e-30:
        raise ValueError("plane face has zero normal")
    normal /= n_len
    offset = float(np.dot(normal, origin))
    return normal, offset, origin


def _face_area_m2(face) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return float(props.Mass()) * 1e-6


def _face_wire_distances_m(
    face,
    solid_mm,
    *,
    deflection_m: float,
) -> list[float]:
    from OCP.BRepTools import BRepTools

    defl_mm = min(deflection_m, 1e-5) * 1e3
    wire = BRepTools.OuterWire_s(face)
    pts_mm = ocp.discretize_wire_points(wire, defl_mm)
    return [
        ocp.distance_point_shape(
            solid_mm,
            (float(p[0]), float(p[1]), float(p[2])),
        )
        for p in pts_mm
    ]


def _boundary_interior_node_indices(tri) -> tuple[frozenset[int], frozenset[int]]:
    """0-based indices: boundary = vertices on triangulation edges used once."""
    edge_use: dict[tuple[int, int], int] = {}
    for i in range(1, tri.NbTriangles() + 1):
        n1, n2, n3 = tri.Triangle(i).Get()
        for a, b in ((n1, n2), (n2, n3), (n3, n1)):
            e = (min(a, b), max(a, b))
            edge_use[e] = edge_use.get(e, 0) + 1
    boundary: set[int] = set()
    for (a, b), cnt in edge_use.items():
        if cnt == 1:
            boundary.add(a - 1)
            boundary.add(b - 1)
    n_nodes = tri.NbNodes()
    interior = frozenset(i for i in range(n_nodes) if i not in boundary)
    return frozenset(boundary), interior


def _mesh_face_nodes(
    shape_mm,
    *,
    deflection_m: float,
    angular_deg: float = _ANGULAR_DEG,
) -> tuple[
    list[Any],
    dict[int, list[tuple[float, float, float]]],
    dict[int, frozenset[int]],
    dict[int, frozenset[int]],
]:
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopLoc import TopLoc_Location

    defl_mm = min(deflection_m, 1e-5) * 1e3
    ang = math.radians(angular_deg)
    BRepMesh_IncrementalMesh(shape_mm, defl_mm, False, ang, True)
    faces = list(ocp.iterate_faces(shape_mm))
    nodes_by_face: dict[int, list[tuple[float, float, float]]] = {}
    boundary_by_face: dict[int, frozenset[int]] = {}
    interior_by_face: dict[int, frozenset[int]] = {}
    for fid, face in enumerate(faces):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            continue
        trsf = loc.Transformation()
        pts: list[tuple[float, float, float]] = []
        for i in range(1, tri.NbNodes() + 1):
            pnt = tri.Node(i)
            if not loc.IsIdentity():
                pnt = pnt.Transformed(trsf)
            pts.append((float(pnt.X()), float(pnt.Y()), float(pnt.Z())))
        if pts:
            nodes_by_face[fid] = pts
            bnd, interior = _boundary_interior_node_indices(tri)
            boundary_by_face[fid] = bnd
            interior_by_face[fid] = interior
    return faces, nodes_by_face, boundary_by_face, interior_by_face


def _classify_solid_face_radiating(
    ds: list[float],
    boundary: frozenset[int],
    interior: frozenset[int],
    *,
    is_plane: bool,
) -> bool:
    """Return True if the face is radiating; raise when the skin straddles the face interior."""
    if not ds:
        return False
    all_touch = True
    any_touch = False
    any_interior_touch = False
    for i, d in enumerate(ds):
        touch = d <= _CONTACT_TOL_M
        if touch:
            any_touch = True
            if i in interior:
                any_interior_touch = True
        else:
            all_touch = False
    if not any_touch:
        return False
    if all_touch:
        return True
    if not interior:
        if is_plane:
            return False
        raise ValueError("split the face along the radiator rim in CAD")
    if any_interior_touch:
        raise ValueError("split the face along the radiator rim in CAD")
    return False


def _faces_compound_near_bbox(
    shape_mm,
    ref_bbox_mm: tuple[float, float, float, float, float, float],
) -> Any:
    near: list[Any] = []
    for face in ocp.iterate_faces(shape_mm):
        if _bbox_gap_m(ocp.bbox(face), ref_bbox_mm) <= _BBOX_PREFILTER_M:
            near.append(face)
    if not near:
        return shape_mm
    if len(near) == 1:
        return near[0]
    return ocp.solid_compound(near)


@dataclass
class _FaceDistCache:
    all_contact: bool | None = None
    distances: list[float] | None = None


class _DistanceQueryBuild:
    """Per-build B-rep node distances from source faces to a target shape."""

    def __init__(
        self,
        source_mm,
        target_mm,
        *,
        deflection_m: float,
        ref_bbox_mm: tuple[float, float, float, float, float, float],
        slow: bool = False,
        angular_deg: float = _ANGULAR_DEG,
    ) -> None:
        self._source_mm = source_mm
        self._target_mm = target_mm
        self._deflection_m = deflection_m
        self._angular_deg = angular_deg
        self._ref_bbox_mm = ref_bbox_mm
        self._slow = slow
        self._faces: list[Any] | None = None
        self._nodes_by_face: dict[int, list[tuple[float, float, float]]] | None = None
        self._boundary_by_face: dict[int, frozenset[int]] | None = None
        self._interior_by_face: dict[int, frozenset[int]] | None = None
        self._target_by_face: dict[int, Any] = {}
        self._cache: dict[int, _FaceDistCache] = {}

    def _ensure_mesh(self) -> None:
        if self._faces is None:
            (
                self._faces,
                self._nodes_by_face,
                self._boundary_by_face,
                self._interior_by_face,
            ) = _mesh_face_nodes(
                self._source_mm,
                deflection_m=self._deflection_m,
                angular_deg=self._angular_deg,
            )

    def faces(self) -> list[Any]:
        self._ensure_mesh()
        assert self._faces is not None
        return self._faces

    def _near_face_ids(self) -> list[int]:
        self._ensure_mesh()
        assert self._faces is not None and self._nodes_by_face is not None
        out: list[int] = []
        for fid, _pts in self._nodes_by_face.items():
            face_bbox = ocp.bbox(self._faces[fid])
            if _bbox_gap_m(face_bbox, self._ref_bbox_mm) > _BBOX_PREFILTER_M:
                continue
            out.append(fid)
        return out

    def _target_for_face(self, fid: int) -> Any:
        if self._slow:
            return self._target_mm
        if fid not in self._target_by_face:
            assert self._faces is not None
            face_bbox = ocp.bbox(self._faces[fid])
            self._target_by_face[fid] = _faces_compound_near_bbox(
                self._target_mm, face_bbox
            )
        return self._target_by_face[fid]

    def all_nodes_contact(self, fid: int) -> bool:
        """True iff every meshed node on the face is within contact tolerance."""
        entry = self._cache.get(fid)
        if entry is not None:
            if entry.distances is not None:
                return bool(entry.distances) and all(
                    d <= _CONTACT_TOL_M for d in entry.distances
                )
            if entry.all_contact is not None:
                return entry.all_contact
        self._ensure_mesh()
        assert self._nodes_by_face is not None
        pts = self._nodes_by_face.get(fid, [])
        if not pts:
            self._cache[fid] = _FaceDistCache(all_contact=False)
            return False
        target = self._target_for_face(fid)
        for p in pts:
            if ocp.distance_point_shape(target, p) > _CONTACT_TOL_M:
                self._cache[fid] = _FaceDistCache(all_contact=False)
                return False
        self._cache[fid] = _FaceDistCache(all_contact=True)
        return True

    def node_distances(self, fid: int) -> list[float]:
        entry = self._cache.get(fid)
        if entry is not None and entry.distances is not None:
            return entry.distances
        self._ensure_mesh()
        assert self._nodes_by_face is not None
        pts = self._nodes_by_face.get(fid, [])
        if not pts:
            ds: list[float] = []
        else:
            target = self._target_for_face(fid)
            ds = [ocp.distance_point_shape(target, p) for p in pts]
        prev = self._cache.get(fid)
        all_contact = None
        if prev is not None and prev.all_contact is not None:
            all_contact = prev.all_contact
        elif ds:
            all_contact = all(d <= _CONTACT_TOL_M for d in ds)
        self._cache[fid] = _FaceDistCache(all_contact=all_contact, distances=ds)
        return ds

    def by_face_near(self) -> dict[int, list[float]]:
        return {fid: self.node_distances(fid) for fid in self._near_face_ids()}


class _StepContactBuild:
    def __init__(
        self,
        skin_w,
        solid_union,
        *,
        deflection_m: float,
        slow: bool = False,
        angular_deg: float = _ANGULAR_DEG,
    ) -> None:
        self.skin_w = skin_w
        self.solid_union = solid_union
        self.deflection_m = deflection_m
        self.angular_deg = angular_deg
        self._skin_to_solid = _DistanceQueryBuild(
            skin_w,
            solid_union,
            deflection_m=deflection_m,
            ref_bbox_mm=ocp.bbox(solid_union),
            slow=slow,
            angular_deg=angular_deg,
        )
        self._solid_to_skin = _DistanceQueryBuild(
            solid_union,
            skin_w,
            deflection_m=deflection_m,
            ref_bbox_mm=ocp.bbox(skin_w),
            slow=slow,
            angular_deg=angular_deg,
        )

    def skin_faces_and_by_face(self) -> tuple[list[Any], dict[int, list[float]]]:
        return self._skin_to_solid.faces(), self._skin_to_solid.by_face_near()

    def solid_faces_and_by_face(
        self, solid_faces: list[Any]
    ) -> dict[int, list[float]]:
        by_face = self._solid_to_skin.by_face_near()
        return {
            fid: ds
            for fid, ds in by_face.items()
            if fid < len(solid_faces)
        }


def _node_distances_by_face_slow(
    shape_mm,
    solid_mm,
    *,
    deflection_m: float,
    ref_bbox_mm: tuple[float, float, float, float, float, float] | None = None,
) -> tuple[list[Any], dict[int, list[float]]]:
    faces, nodes_by_face, _, _ = _mesh_face_nodes(shape_mm, deflection_m=deflection_m)
    if ref_bbox_mm is None:
        ref_bbox_mm = ocp.bbox(solid_mm)
    by_face: dict[int, list[float]] = {}
    for fid, pts in nodes_by_face.items():
        face_bbox = ocp.bbox(faces[fid])
        if _bbox_gap_m(face_bbox, ref_bbox_mm) > _BBOX_PREFILTER_M:
            continue
        by_face[fid] = [
            ocp.distance_point_shape(solid_mm, p) for p in pts
        ]
    return faces, by_face


def _node_distances_by_face(
    shape_mm,
    solid_mm,
    *,
    deflection_m: float,
    ref_bbox_mm: tuple[float, float, float, float, float, float] | None = None,
    contact_build: _StepContactBuild | None = None,
) -> tuple[list[Any], dict[int, list[float]]]:
    del ref_bbox_mm, shape_mm, solid_mm
    if contact_build is not None:
        return contact_build.skin_faces_and_by_face()
    build = _StepContactBuild(shape_mm, solid_mm, deflection_m=deflection_m)
    return build.skin_faces_and_by_face()


def _thin_flat_base_face(
    shape_mm,
    solid_mm,
    *,
    deflection_m: float,
    part: str,
    contact_build: _StepContactBuild | None = None,
) -> tuple[Any, float]:
    """v1 §1.4: two parallel planar faces ≥ 95% of planar skin area; base touches solid."""
    from OCP.GeomAbs import GeomAbs_Plane

    faces, by_face = _node_distances_by_face(
        shape_mm,
        solid_mm,
        deflection_m=deflection_m,
        contact_build=contact_build,
    )
    planar: list[tuple[int, Any, np.ndarray, float, float]] = []
    for fid, face in enumerate(faces):
        if ocp.face_surface_kind(face) != GeomAbs_Plane:
            continue
        n, off, _cen = _plane_face_data(face)
        area = _face_area_m2(face)
        planar.append((fid, face, n, off, area))

    if not planar:
        raise ValueError(f"radiator part {part!r} does not touch any solid part")

    total_area = sum(p[4] for p in planar)
    best: tuple[int, Any, int, Any, float, int, int] | None = None
    for i, (fi_id, fi, ni, oi, ai) in enumerate(planar):
        for fj_id, fj, nj, oj, aj in planar[i + 1 :]:
            dot = float(np.dot(ni, nj))
            if abs(dot) < 1.0 - _PLANE_TOL:
                continue
            combined = ai + aj
            if combined + _PLANE_TOL < 0.95 * total_area:
                continue
            touch_i = sum(1 for d in by_face.get(fi_id, []) if d <= _CONTACT_TOL_M)
            touch_j = sum(1 for d in by_face.get(fj_id, []) if d <= _CONTACT_TOL_M)
            thickness = abs(oi + oj) if dot < 0.0 else abs(oi - oj)
            if best is None or combined > best[4]:
                best = (fi_id, fi, fj_id, fj, combined, touch_i, touch_j, thickness)

    if best is None:
        raise ValueError("radiator skin is not a thin flat part")

    fi_id, fi, fj_id, fj, _comb, touch_i, touch_j, thickness = best
    if touch_i == 0 and touch_j == 0:
        raise ValueError(f"radiator part {part!r} does not touch any solid part")

    def _all_touch(fid: int) -> bool:
        ds_f = by_face.get(fid, [])
        return bool(ds_f) and all(d <= _CONTACT_TOL_M for d in ds_f)

    if _all_touch(fi_id):
        base_id, base = fi_id, fi
    elif _all_touch(fj_id):
        base_id, base = fj_id, fj
    elif touch_i >= touch_j:
        base_id, base = fi_id, fi
    else:
        base_id, base = fj_id, fj
    ds = _face_wire_distances_m(
        base, solid_mm, deflection_m=deflection_m
    )
    if not ds:
        raise ValueError(f"radiator part {part!r} does not touch any solid part")

    off_surface = [d for d in ds if d > _CONTACT_TOL_M]
    if off_surface:
        if not any(d <= _CONTACT_TOL_M for d in ds):
            raise ValueError(f"radiator part {part!r} does not touch any solid part")
        raise ValueError(
            f"radiator part {part!r} overhangs the solid surface: "
            f"{len(off_surface)} of {len(ds)} contact-face nodes off-surface, "
            f"max gap {max(off_surface):.6g} m; the skin must lie entirely on a solid face "
            f"(use a boss or recess)"
        )

    return base, thickness


_RING_DEDUPE_TOL_M = 1e-12


def _dedupe_ring(pts: np.ndarray, *, tol: float = _RING_DEDUPE_TOL_M) -> np.ndarray:
    if pts.shape[0] == 0:
        return pts
    out: list[np.ndarray] = [pts[0]]
    for i in range(1, pts.shape[0]):
        if np.linalg.norm(pts[i] - out[-1]) > tol:
            out.append(pts[i])
    if len(out) > 1 and np.linalg.norm(out[-1] - out[0]) <= tol:
        out.pop()
    return np.asarray(out, dtype=_F64)


def _wire_ring_2d(
    wire,
    defl_mm: float,
    origin_world: np.ndarray,
    x_hat: np.ndarray,
    y_hat: np.ndarray,
) -> np.ndarray:
    pts = ocp.discretize_wire_points(wire, defl_mm)
    ring_3d = _dedupe_ring(np.array(pts, dtype=_F64) * 1e-3)
    if ring_3d.shape[0] < 3:
        raise ValueError("wire discretization produced fewer than 3 points")
    return np.column_stack(
        (
            (ring_3d - origin_world) @ x_hat,
            (ring_3d - origin_world) @ y_hat,
        )
    )


def _outline_wire_deflection_m() -> float:
    return poly2d.DEFAULT_SHAPE_TOL_M


def _face_outline_world(
    face,
    *,
    outline_deflection_m: float,
    x_hat: np.ndarray,
    y_hat: np.ndarray,
    origin_world: np.ndarray,
) -> tuple[Outline, np.ndarray]:
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer

    defl_mm = _outline_wire_deflection_m() * 1e3
    outer_wire = BRepTools.OuterWire_s(face)
    outer_2d = _wire_ring_2d(outer_wire, defl_mm, origin_world, x_hat, y_hat)
    holes: list[np.ndarray] = []
    exp = TopExp_Explorer(face, TopAbs_WIRE)
    while exp.More():
        wire = exp.Current()
        if not wire.IsSame(outer_wire):
            holes.append(_wire_ring_2d(wire, defl_mm, origin_world, x_hat, y_hat))
        exp.Next()
    raw = Outline(outer_2d, tuple(holes))
    c2d = raw.centroid
    outer_shifted = outer_2d - c2d
    holes_shifted = tuple(h - c2d for h in holes)
    return Outline(outer_shifted, holes_shifted), c2d


def _solid_face_for_boss_margin(
    solid_mm,
    *,
    n_air: np.ndarray,
    off_air: float,
    t_skin: float,
) -> Any:
    from OCP.GeomAbs import GeomAbs_Plane

    best = None
    best_score = math.inf
    for face in ocp.iterate_faces(solid_mm):
        if ocp.face_surface_kind(face) != GeomAbs_Plane:
            continue
        n, off, _cen = _plane_face_data(face)
        if abs(abs(float(np.dot(n, n_air))) - 1.0) > _PLANE_TOL:
            continue
        if float(np.dot(n, n_air)) < 0.0:
            n = -n
            off = -off
        gap = off_air - off
        if gap < -1e-6 or gap > t_skin + 1e-5:
            continue
        score = abs(gap - t_skin)
        if score < best_score:
            best_score = score
            best = face
    if best is None:
        raise ValueError("no planar solid face for boss margin")
    return best


def _point_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-30:
        return float(np.linalg.norm(p - a))
    t = float(np.dot(p - a, ab) / denom)
    t = max(0.0, min(1.0, t))
    q = a + t * ab
    return float(np.linalg.norm(p - q))


def _ring_min_dist(ring: np.ndarray, p: np.ndarray) -> float:
    n = int(ring.shape[0])
    if n < 2:
        return math.inf
    best = math.inf
    for i in range(n):
        d = _point_segment_dist(p, ring[i], ring[(i + 1) % n])
        best = min(best, d)
    return best


def _boss_margin_m(
    outline: Outline,
    solid_face,
    pose: Pose,
    outline_deflection_m: float,
) -> float:
    defl_mm = _outline_wire_deflection_m() * 1e3
    from OCP.BRepTools import BRepTools

    wire = BRepTools.OuterWire_s(solid_face)
    pts = ocp.discretize_wire_points(wire, defl_mm)
    solid_ring = np.array(pts, dtype=_F64) * 1e-3
    x_hat = pose.R[:, 0]
    y_hat = pose.R[:, 1]
    origin = pose.position
    solid_2d = np.column_stack(
        (
            (solid_ring - origin) @ x_hat,
            (solid_ring - origin) @ y_hat,
        )
    )
    outer = outline.outer
    best = math.inf
    for p in outer:
        d = _ring_min_dist(solid_2d, p)
        best = min(best, d)
    return best


def _skin_contact_faces(
    skin_w,
    solid_union,
    *,
    deflection_m: float,
    part: str,
    contact_build: _StepContactBuild | None = None,
) -> tuple[list[tuple[int, Any]], float]:
    q = (
        contact_build._skin_to_solid
        if contact_build is not None
        else _StepContactBuild(
            skin_w, solid_union, deflection_m=deflection_m
        )._skin_to_solid
    )
    faces = q.faces()
    contact: list[tuple[int, Any]] = []
    t_skin = 0.0
    for fid, face in enumerate(faces):
        if not q.all_nodes_contact(fid):
            continue
        ds = q.node_distances(fid)
        if ds:
            contact.append((fid, face))
            t_skin = max(t_skin, max(ds))
    if not contact:
        raise ValueError(f"radiator part {part!r} does not touch any solid part")
    ang_deg = (
        contact_build.angular_deg if contact_build is not None else _ANGULAR_DEG
    )
    V_mm = ocp.tessellate(skin_w, deflection_m * 1e3, math.radians(ang_deg))[0]
    for p in V_mm:
        d = ocp.distance_point_shape(
            solid_union,
            (float(p[0]), float(p[1]), float(p[2])),
        )
        t_skin = max(t_skin, d)
    return contact, t_skin


def _max_skin_thickness_m(
    skin_w,
    solid_union,
    *,
    deflection_m: float,
    angular_deg: float = _ANGULAR_DEG,
) -> float:
    V_mm = ocp.tessellate(
        skin_w, deflection_m * 1e3, math.radians(angular_deg)
    )[0]
    t_skin = 0.0
    for p in V_mm:
        d = ocp.distance_point_shape(
            solid_union,
            (float(p[0]), float(p[1]), float(p[2])),
        )
        t_skin = max(t_skin, d)
    return t_skin


def _contact_is_flat(contact: list[tuple[int, Any]]) -> bool:
    from OCP.GeomAbs import GeomAbs_Plane

    if not contact:
        return False
    planar: list[Any] = []
    for _, face in contact:
        if ocp.face_surface_kind(face) != GeomAbs_Plane:
            return False
        planar.append(face)
    n0, o0, _ = _plane_face_data(planar[0])
    for face in planar[1:]:
        n, o, _ = _plane_face_data(face)
        if abs(abs(float(np.dot(n, n0))) - 1.0) > _PLANE_TOL:
            return False
        if abs(o - o0) > 1e-9:
            return False
    return True


def _solid_radiating_faces(
    solid_w,
    skin_w,
    *,
    deflection_m: float,
    contact_build: _StepContactBuild | None = None,
) -> list[int]:
    solid_faces = list(ocp.iterate_faces(solid_w))
    if contact_build is not None:
        by_face = contact_build.solid_faces_and_by_face(solid_faces)
    else:
        build = _StepContactBuild(skin_w, solid_w, deflection_m=deflection_m)
        by_face = build.solid_faces_and_by_face(solid_faces)
    from OCP.GeomAbs import GeomAbs_Plane

    if contact_build is not None:
        q = contact_build._solid_to_skin
    else:
        q = build._solid_to_skin
    radiating: list[int] = []
    faces = solid_faces
    assert q._boundary_by_face is not None and q._interior_by_face is not None
    for fid, ds in by_face.items():
        face = faces[fid] if fid < len(faces) else None
        is_plane = (
            face is not None and ocp.face_surface_kind(face) == GeomAbs_Plane
        )
        boundary = q._boundary_by_face.get(fid, frozenset())
        interior = q._interior_by_face.get(fid, frozenset())
        if _classify_solid_face_radiating(
            ds, boundary, interior, is_plane=is_plane
        ):
            radiating.append(fid)
    if not radiating:
        raise ValueError("radiator skin does not coincide with any solid face")
    nonplanar: list[int] = []
    for fid in radiating:
        if fid >= len(faces):
            continue
        if ocp.face_surface_kind(faces[fid]) != GeomAbs_Plane:
            nonplanar.append(fid)
    return nonplanar if nonplanar else radiating


def _slow_mesh3d_radiator_metrics(
    skin_w,
    solid_union,
    *,
    deflection_m: float,
) -> tuple[frozenset[int], np.ndarray, np.ndarray, float]:
    """Exhaustive B-rep distances (whole target shape); test reference only."""
    slow = _StepContactBuild(
        skin_w, solid_union, deflection_m=deflection_m, slow=True
    )
    t_skin = _max_skin_thickness_m(
        skin_w, solid_union, deflection_m=deflection_m
    )
    rad_ids = _solid_radiating_faces(
        solid_union,
        skin_w,
        deflection_m=deflection_m,
        contact_build=slow,
    )
    verts, tris = _triangles_from_solid_faces(
        solid_union, rad_ids, deflection_m=deflection_m
    )
    return frozenset(rad_ids), verts, tris, t_skin


def _mesh3d_radiator_metrics(
    skin_w,
    solid_union,
    *,
    deflection_m: float,
    contact_build: _StepContactBuild | None = None,
) -> tuple[frozenset[int], np.ndarray, np.ndarray, float]:
    if contact_build is None:
        contact_build = _StepContactBuild(
            skin_w, solid_union, deflection_m=deflection_m
        )
    t_skin = _max_skin_thickness_m_with_build(
        skin_w, solid_union, deflection_m=deflection_m, contact_build=contact_build
    )
    rad_ids = _solid_radiating_faces(
        solid_union,
        skin_w,
        deflection_m=deflection_m,
        contact_build=contact_build,
    )
    verts, tris = _triangles_from_solid_faces(
        solid_union,
        rad_ids,
        deflection_m=deflection_m,
        angular_deg=contact_build.angular_deg,
    )
    return frozenset(rad_ids), verts, tris, t_skin


def _slow_flat_skin_thickness_m(
    skin_w,
    solid_union,
    *,
    deflection_m: float,
    part: str,
) -> float:
    slow = _StepContactBuild(
        skin_w, solid_union, deflection_m=deflection_m, slow=True
    )
    _face, t_skin = _thin_flat_base_face(
        skin_w,
        solid_union,
        deflection_m=deflection_m,
        part=part,
        contact_build=slow,
    )
    return t_skin


def _triangles_from_solid_faces(
    solid_w,
    face_ids: list[int],
    *,
    deflection_m: float,
    angular_deg: float = _ANGULAR_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    defl_mm = deflection_m * 1e3
    ang = math.radians(angular_deg)
    V_mm, F, tri_face_id = ocp.tessellate(solid_w, defl_mm, ang)
    radiating = set(int(x) for x in face_ids)
    mask = np.array([int(fid) in radiating for fid in tri_face_id], dtype=bool)
    if not np.any(mask):
        raise ValueError("no tessellation triangles on radiating solid faces")
    F_use = np.asarray(F[mask], dtype=np.int64)
    used = np.unique(F_use.reshape(-1))
    remap = np.full(int(used.max()) + 1, -1, dtype=np.int64)
    remap[used] = np.arange(used.shape[0], dtype=np.int64)
    V_use = np.asarray(V_mm[used], dtype=_F64) * 1e-3
    F_rem = remap[F_use]
    return V_use, F_rem


def _fit_plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=_F64)
    if pts.shape[0] < 3:
        raise ValueError("rim fit requires at least 3 points")
    origin = pts.mean(axis=0)
    X = pts - origin
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    normal = vh[-1]
    n_len = float(np.linalg.norm(normal))
    if n_len < 1e-30:
        raise ValueError("rim plane fit failed")
    normal /= n_len
    residuals = np.abs(X @ normal)
    return normal, origin, residuals


def _projected_area(
    vertices: np.ndarray,
    triangles: np.ndarray,
    axis: np.ndarray,
) -> float:
    e = np.asarray(axis, dtype=_F64).reshape(3)
    e = e / max(float(np.linalg.norm(e)), 1e-30)
    total = 0.0
    for i0, i1, i2 in triangles:
        v0 = vertices[i0]
        v1 = vertices[i1]
        v2 = vertices[i2]
        a = v1 - v0
        b = v2 - v0
        n = np.cross(a, b)
        n_len = float(np.linalg.norm(n))
        if n_len <= 0.0:
            continue
        area = 0.5 * n_len
        n_hat = n / n_len
        total += area * float(np.dot(n_hat, e))
    return total


def _rim_wire_from_skin(
    skin_w,
    solid_union,
    *,
    deflection_m: float,
    outline_deflection_m: float,
    contact_build: _StepContactBuild | None = None,
) -> np.ndarray:
    from OCP.BRepTools import BRepTools

    q = (
        contact_build._skin_to_solid
        if contact_build is not None
        else _StepContactBuild(
            skin_w, solid_union, deflection_m=deflection_m
        )._skin_to_solid
    )
    faces = q.faces()
    best_face = None
    best_area = -1.0
    for fid, face in enumerate(faces):
        if not q.all_nodes_contact(fid):
            continue
        area = _face_area_m2(face)
        if area > best_area:
            best_area = area
            best_face = face
    if best_face is None:
        raise ValueError("could not find skin contact face for rim wire")
    defl_mm = outline_deflection_m * 1e3
    wire = BRepTools.OuterWire_s(best_face)
    pts_mm = ocp.discretize_wire_points(wire, defl_mm)
    rim = _dedupe_ring(np.array(pts_mm, dtype=_F64) * 1e-3)
    if rim.shape[0] < 3:
        raise ValueError("rim wire discretization failed")
    return rim


def _max_skin_thickness_m_with_build(
    skin_w,
    solid_union,
    *,
    deflection_m: float,
    contact_build: _StepContactBuild,
) -> float:
    return _max_skin_thickness_m(
        skin_w,
        solid_union,
        deflection_m=deflection_m,
        angular_deg=contact_build.angular_deg,
    )


def _mesh3d_radiator(
    *,
    name: str,
    skin_shape_mm,
    solid_shapes_mm: list,
    radiator_spec: RadiatorSpec,
    R: np.ndarray,
    t: np.ndarray,
    deflection_m: float,
    outline_deflection_m: float,
    h_nom: float,
    contact_build: _StepContactBuild | None = None,
    angular_deg: float = _ANGULAR_DEG,
):
    from boxrad.geom.geometry import RadiatorGeom

    if contact_build is not None:
        skin_w = contact_build.skin_w
        solid_union = contact_build.solid_union
        angular_deg = contact_build.angular_deg
    else:
        skin_w = ocp.transform_shape(skin_shape_mm, R, t)
        solid_union = (
            ocp.solid_compound(solid_shapes_mm)
            if len(solid_shapes_mm) > 1
            else solid_shapes_mm[0]
        )
        contact_build = _StepContactBuild(
            skin_w, solid_union, deflection_m=deflection_m, angular_deg=angular_deg
        )
    solid_w = solid_union
    t_skin = _max_skin_thickness_m_with_build(
        skin_w, solid_union, deflection_m=deflection_m, contact_build=contact_build
    )
    rad_face_ids = _solid_radiating_faces(
        solid_w, skin_w, deflection_m=deflection_m, contact_build=contact_build
    )
    verts, tris = _triangles_from_solid_faces(
        solid_w,
        rad_face_ids,
        deflection_m=deflection_m,
        angular_deg=angular_deg,
    )
    rim_full = _rim_wire_from_skin(
        skin_w,
        solid_union,
        deflection_m=deflection_m,
        outline_deflection_m=outline_deflection_m,
        contact_build=contact_build,
    )
    if radiator_spec.axis is not None:
        e_probe = np.asarray(radiator_spec.axis, dtype=_F64).reshape(3)
        e_probe /= max(float(np.linalg.norm(e_probe)), 1e-30)
    else:
        e_probe, rim_center, _ = _fit_plane(rim_full)
        n_rim = e_probe
    proj = rim_full @ e_probe
    z_rim = float(np.min(proj))
    rim_span = float(np.max(np.ptp(rim_full, axis=0)))
    band = max(5.0 * outline_deflection_m, 1e-6 * max(rim_span, 1.0))
    rim_mask = np.abs(proj - z_rim) <= band
    if not np.any(rim_mask):
        rim_3d = rim_full
    else:
        rim_3d = rim_full[rim_mask]
    size = float(np.max(np.ptp(rim_3d, axis=0)))
    size = max(size, 1e-9)
    n_rim, _, res = _fit_plane(rim_3d)
    rim_center = z_rim * e_probe
    if float(np.max(res)) > 1e-6 * size:
        if radiator_spec.axis is None:
            raise ValueError(
                f"{name}: radiator rim is not planar; set radiator.axis explicitly"
            )
    skin_centroid = np.mean(
        ocp.tessellate(skin_w, deflection_m * 1e3, math.radians(angular_deg))[0],
        axis=0,
    ) * 1e-3
    if np.dot(skin_centroid - rim_center, n_rim) <= 0.0:
        n_rim = -n_rim
    if radiator_spec.axis is not None:
        e_hat = np.asarray(radiator_spec.axis, dtype=_F64).reshape(3)
        e_len = float(np.linalg.norm(e_hat))
        if e_len < 1e-30:
            raise ValueError(f"{name}: radiator.axis must be non-zero")
        e_hat /= e_len
        if float(np.dot(e_hat, n_rim)) < 0.0:
            e_hat = -e_hat
    else:
        e_hat = n_rim.copy()
    v_proj = verts @ e_hat
    depth = float(np.max(v_proj) - z_rim)
    x_ref = default_x_axis(e_hat)
    x_hat = orthonormal_basis(e_hat, x_ref)[:, 0]
    y_hat = np.cross(e_hat, x_hat)
    ring_local = np.column_stack(
        (
            (rim_3d - rim_center) @ x_hat,
            (rim_3d - rim_center) @ y_hat,
        )
    )
    ring_local = _dedupe_ring(ring_local)
    radii = np.linalg.norm(ring_local, axis=1)
    r_mean = float(np.mean(radii))
    r_err = float(np.max(np.abs(radii - r_mean)))
    if r_mean > 0.0 and r_err <= max(5.0 * outline_deflection_m, 1e-6 * size):
        perim = 2.0 * math.pi * r_mean
        n_ring = max(12, int(math.ceil(perim / outline_deflection_m)))
        th = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False, dtype=_F64)
        ring_2d = np.column_stack((r_mean * np.cos(th), r_mean * np.sin(th)))
    else:
        ring_2d = ring_local
    outline = Outline(ring_2d, ())
    pose = Pose.make(rim_center, e_hat, x_ref)
    area = _projected_area(verts, tris, e_hat)
    if outline.area > 0.0 and area > 0.0:
        scale = math.sqrt(area / outline.area)
        ring_2d = ring_2d * scale
        outline = Outline(ring_2d, ())
    rd = RadiatorGeom(
        name=name,
        pose=pose,
        kind="mesh3d",
        outline=outline,
        vertices_world=verts,
        triangles=tris,
        area=area,
        depth_m=depth,
        boss_margin_m=math.nan,
        motion=radiator_spec.motion,
        brep_radiating_face_ids=tuple(int(x) for x in rad_face_ids),
    )
    warns: list[str] = []
    if t_skin > 0.5e-3:
        warns.append(f"{name}: thick radiator skin (t={t_skin:g} m > 0.5 mm)")
    elif t_skin > 0.1 * h_nom:
        warns.append(f"{name}: thick radiator skin (t={t_skin:g} m > 0.1·h_nom)")
    if depth < 3.0 * h_nom:
        warns.append(
            f"{name}: radiator depth {depth:g} m < 3·h_nom ({3 * h_nom:g} m)"
        )
    return rd, warns


def _has_nonplanar_skin_contact(
    skin_w,
    solid_union,
    *,
    deflection_m: float,
    contact_build: _StepContactBuild | None = None,
) -> bool:
    from OCP.GeomAbs import GeomAbs_Plane

    q = (
        contact_build._skin_to_solid
        if contact_build is not None
        else _StepContactBuild(
            skin_w, solid_union, deflection_m=deflection_m
        )._skin_to_solid
    )
    faces = q.faces()
    for fid, face in enumerate(faces):
        if not q.all_nodes_contact(fid):
            continue
        if ocp.face_surface_kind(face) != GeomAbs_Plane:
            return True
    return False


def _build_step_radiator(
    *,
    name: str,
    skin_shape_mm,
    solid_shapes_mm: list,
    radiator_spec: RadiatorSpec,
    R: np.ndarray,
    t: np.ndarray,
    deflection_m: float,
    outline_deflection_m: float,
    h_nom: float,
    angular_deg: float = _ANGULAR_DEG,
):
    skin_w = ocp.transform_shape(skin_shape_mm, R, t)
    solid_union = (
        ocp.solid_compound(solid_shapes_mm)
        if len(solid_shapes_mm) > 1
        else solid_shapes_mm[0]
    )
    contact_build = _StepContactBuild(
        skin_w, solid_union, deflection_m=deflection_m, angular_deg=angular_deg
    )
    if _has_nonplanar_skin_contact(
        skin_w, solid_union, deflection_m=deflection_m, contact_build=contact_build
    ):
        return _mesh3d_radiator(
            name=name,
            skin_shape_mm=skin_shape_mm,
            solid_shapes_mm=solid_shapes_mm,
            radiator_spec=radiator_spec,
            R=R,
            t=t,
            deflection_m=deflection_m,
            outline_deflection_m=outline_deflection_m,
            h_nom=h_nom,
            contact_build=contact_build,
            angular_deg=angular_deg,
        )
    return _flat_radiator(
        name=name,
        skin_shape_mm=skin_shape_mm,
        solid_shapes_mm=solid_shapes_mm,
        R=R,
        t=t,
        deflection_m=deflection_m,
        outline_deflection_m=outline_deflection_m,
        h_nom=h_nom,
        contact_build=contact_build,
        angular_deg=angular_deg,
    )


def _flat_radiator(
    *,
    name: str,
    skin_shape_mm,
    solid_shapes_mm: list,
    R: np.ndarray,
    t: np.ndarray,
    deflection_m: float,
    outline_deflection_m: float,
    h_nom: float,
    contact_build: _StepContactBuild | None = None,
    angular_deg: float = _ANGULAR_DEG,
):
    from boxrad.geom.geometry import RadiatorGeom

    if contact_build is not None:
        skin_w = contact_build.skin_w
        solid_union = contact_build.solid_union
        angular_deg = contact_build.angular_deg
    else:
        skin_w = ocp.transform_shape(skin_shape_mm, R, t)
        solid_union = (
            ocp.solid_compound(solid_shapes_mm)
            if len(solid_shapes_mm) > 1
            else solid_shapes_mm[0]
        )
        contact_build = _StepContactBuild(
            skin_w, solid_union, deflection_m=deflection_m, angular_deg=angular_deg
        )
    face, t_skin = _thin_flat_base_face(
        skin_w,
        solid_union,
        deflection_m=deflection_m,
        part=name,
        contact_build=contact_build,
    )
    n1, off1, cen1 = _plane_face_data(face)
    skin_centroid_mm = np.mean(
        ocp.tessellate(skin_w, deflection_m * 1e3, math.radians(angular_deg))[0],
        axis=0,
    )
    skin_centroid = skin_centroid_mm * 1e-3
    if np.dot(skin_centroid - cen1, n1) <= 0.0:
        n1 = -n1
        off1 = -off1
    n_cad = R.T @ n1
    x_ref = R @ default_x_axis(n_cad)
    x_hat = orthonormal_basis(n1, x_ref)[:, 0]
    y_hat = np.cross(n1, x_hat)
    outline, c2d = _face_outline_world(
        face,
        outline_deflection_m=outline_deflection_m,
        x_hat=x_hat,
        y_hat=y_hat,
        origin_world=cen1,
    )
    loc_world = cen1 + x_hat * c2d[0] + y_hat * c2d[1]
    pose = Pose.make(loc_world, n1, x_ref)
    verts2d, tris = poly2d.triangulate(outline)
    local = np.column_stack((verts2d, np.zeros(verts2d.shape[0], dtype=_F64)))
    world = pose.to_world(local)
    rd = RadiatorGeom(
        name=name,
        pose=pose,
        outline=outline,
        vertices_world=world,
        triangles=tris,
        area=outline.area,
    )
    warns: list[str] = []
    if t_skin > 0.5e-3:
        warns.append(f"{name}: thick radiator skin (t={t_skin:g} m > 0.5 mm)")
    elif t_skin > 0.1 * h_nom:
        warns.append(f"{name}: thick radiator skin (t={t_skin:g} m > 0.1·h_nom)")
    solid_face = _solid_face_for_boss_margin(
        solid_union,
        n_air=n1,
        off_air=off1,
        t_skin=t_skin,
    )
    margin = _boss_margin_m(outline, solid_face, pose, outline_deflection_m)
    rd.boss_margin_m = margin
    if margin < 2.0 * h_nom:
        warns.append(
            f"{name}: boss margin {margin:g} m < 2·h_nom ({2*h_nom:g} m)"
        )
    rd.motion = "axial"
    return rd, warns


def from_step(
    cfg: Config,
    *,
    config_dir: Path | None = None,
    tol: float = 1e-5,
    outline_deflection_m: float | None = None,
    angular_deg: float = _ANGULAR_DEG,
):
    from boxrad.geom.geometry import Geometry, resolve_geometry_config_dir, seating_check

    spec = cfg.geometry_spec
    if spec is None or spec.tag != "step":
        raise ValueError("expected step geometry_spec")
    step_parts = [p for p in spec.parts if isinstance(p, StepPartSpec)]
    if len(step_parts) != 1:
        raise ValueError("step geometry requires exactly one step part")
    step = step_parts[0]
    config_dir = resolve_geometry_config_dir(cfg, config_dir)
    step_path = resolve_step_file_path(
        step.file,
        config_dir=config_dir,
        source_dir=cfg.source_dir,
    )
    step_bytes = step_path.read_bytes()
    step_sha256 = hashlib.sha256(step_bytes).hexdigest()

    h_nom = h_nom_from_config(cfg)
    deflection_m = step.deflection_m
    if deflection_m is None:
        deflection_m = min(1e-4, h_nom / 50.0)
    if outline_deflection_m is None:
        outline_deflection_m = h_nom / 100.0

    R, t, exact_perm, T, T_inv = placement_matrices(step)
    model = read_step(step_path, deflection_m=deflection_m, angular_deg=angular_deg)
    build_warnings: list[str] = list(model.warnings)

    used: set[str] = set()
    for nm in step.solid_parts:
        used.add(nm.strip().lower())
    for rd in spec.radiators:
        if rd.part:
            used.add(rd.part.strip().lower())
    ignored: list[str] = []
    for p in model.parts:
        keys = {p.instance_name.strip().lower(), p.proto_name.strip().lower(), p.name.strip().lower()}
        if not keys.intersection(used):
            ignored.append(p.name)
    if ignored:
        build_warnings.append(
            "ignored STEP leaves (not solid_parts or radiator part): "
            + ", ".join(sorted(ignored))
        )

    solid_shapes_mm: dict[str, Any] = {}
    components: list[tuple[str, TriMesh, np.ndarray]] = []
    part_meta: dict[str, dict[str, Any]] = {}

    for part_name in step.solid_parts:
        sp = model.part(part_name)
        shape_mm = sp.shape
        shape_w = ocp.transform_shape(shape_mm, R, t)
        V_w = _transform_points(sp.V, R, t)
        lo = np.min(V_w, axis=0)
        hi = np.max(V_w, axis=0)
        w_tol = 1e-9 * max(float(np.linalg.norm(hi - lo)), 1.0)
        if sp.face_id.shape[0] == sp.F.shape[0]:
            v_w, f_w, brep_fid = _weld_face_ids(V_w, sp.F, sp.face_id, tol=w_tol)
        else:
            v_w, f_w, brep_fid = _weld_face_ids(
                V_w,
                sp.F,
                np.zeros(sp.F.shape[0], dtype=np.int64),
                tol=w_tol,
            )
        part_mesh = TriMesh(v_w, f_w)
        label = part_name if sp.n_solids == 1 else f"{part_name}#0"
        components.append((label, part_mesh, brep_fid))
        if sp.n_solids > 1:
            face_off = int(np.max(brep_fid)) + 1 if brep_fid.size else 0
            for si, solid in enumerate(ocp.iter_solids(shape_w)):
                if si == 0:
                    continue
                label_i = f"{part_name}#{si}"
                mesh, fid = _solid_mesh(
                    solid,
                    deflection_m=deflection_m,
                    R=np.eye(3),
                    t=np.zeros(3),
                    angular_deg=angular_deg,
                )
                if fid.size:
                    fid = fid + face_off
                components.append((label_i, mesh, fid))
        solid_shapes_mm[part_name] = shape_w
        part_meta[part_name] = {
            "n_solids": sp.n_solids,
            "n_tri": sp.n_tri,
            "occ_volume_m3": sp.occ_volume_m3,
            "mesh_volume_m3": sp.mesh_volume_m3,
        }

    comp_meshes = [m for _, m, _ in components]
    _check_overlap([(lbl, m) for lbl, m, _ in components])

    comp_brep_ids = [np.asarray(fid, dtype=np.int64) for _, _, fid in components]
    union_tri_matched: np.ndarray | None = None
    if len(comp_meshes) == 1:
        solid = TriMesh(comp_meshes[0].vertices, comp_meshes[0].faces)
        solid_brep_face_id = comp_brep_ids[0]
        precision = "single"
    else:
        solid = union_meshes(comp_meshes)
        solid = weld(solid.vertices, solid.faces)
        solid_brep_face_id, union_tri_matched = _brep_face_ids_after_union(
            solids_for_union=[solid_shapes_mm[pn] for pn in step.solid_parts],
            R=R,
            t=t,
            deflection_m=deflection_m,
            solid=solid,
            angular_deg=angular_deg,
        )
        precision = "union"

    solids_for_contact = [solid_shapes_mm[pn] for pn in step.solid_parts]

    radiators: list[RadiatorGeom] = []
    for rd in spec.radiators:
        assert rd.part is not None
        sp = model.part(rd.part)
        rd_geom, rd_warns = _build_step_radiator(
            name=rd.name,
            skin_shape_mm=sp.shape,
            solid_shapes_mm=solids_for_contact,
            radiator_spec=rd,
            R=R,
            t=t,
            deflection_m=deflection_m,
            outline_deflection_m=outline_deflection_m,
            h_nom=h_nom,
            angular_deg=angular_deg,
        )
        if rd_geom.kind == "mesh3d" and rd_geom.brep_radiating_face_ids:
            mesh_ids = _map_brep_radiating_faces_to_mesh(
                rd_geom.brep_radiating_face_ids, solid_brep_face_id
            )
            if not mesh_ids:
                raise ValueError(
                    f"radiator {rd.name!r}: no solid mesh triangles for B-rep "
                    f"radiating faces {rd_geom.brep_radiating_face_ids}"
                )
            if union_tri_matched is not None:
                midx = np.asarray(mesh_ids, dtype=np.int64)
                if not np.all(union_tri_matched[midx]):
                    raise NotImplementedError(
                        f"mesh3d BEM on unioned STEP solids [{rd.name}]"
                    )
            rd_geom = replace(rd_geom, solid_face_ids=mesh_ids)
        radiators.append(rd_geom)
        build_warnings.extend(rd_warns)

    provenance: dict[str, Any] = {
        "builder": "step",
        "file": step.file,
        "path": str(step_path),
        "sha256": step_sha256,
        "reader_sha256": model.sha256,
        "declared_unit": model.declared_unit,
        "unit_method": model.unit_method,
        "T_cad_to_world": T.tolist(),
        "T_world_to_cad": T_inv.tolist(),
        "placement_exact_permutation": exact_perm,
        "deflection_m": deflection_m,
        "outline_deflection_m": outline_deflection_m,
        "angular_deg": angular_deg,
        "h_nominal_m": h_nom,
        "parts": part_meta,
        "reader_warnings": model.warnings,
        "ignored_leaves": ignored,
        "build_warnings": build_warnings,
        "part_count": len(step.solid_parts),
        "precision": precision,
        "tol": tol,
    }

    for msg in build_warnings:
        warnings.warn(msg, stacklevel=2)

    return Geometry(
        solid=solid,
        radiators=radiators,
        planes=spec.environment.planes,
        provenance=provenance,
    )