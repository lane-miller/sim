"""Read STEP assemblies into welded, checked per-part meshes (meters, CAD frame)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from boxrad.geom.mesh import weld

_F64 = np.float64
_I64 = np.int64
_SCALE_TO_M = 1e-3


@dataclass
class StepPart:
    name: str
    instance_name: str
    proto_name: str
    shape: Any
    n_solids: int
    n_shells: int
    fixed: bool
    occ_volume_m3: float
    occ_area_m2: float
    V: np.ndarray
    F: np.ndarray
    face_id: np.ndarray
    mesh_volume_m3: float
    n_tri: int
    n_degenerate_dropped: int
    deflection_m: float
    closed_report: dict[str, int]


@dataclass
class StepModel:
    path: Path
    sha256: str
    declared_unit: str
    unit_method: str
    scale_to_m: float
    bbox_m: tuple[float, float, float, float, float, float]
    parts: list[StepPart] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def part(self, name: str) -> StepPart:
        key = name.strip().lower()
        hits: list[StepPart] = []
        for p in self.parts:
            keys = {
                p.instance_name.strip().lower(),
                p.proto_name.strip().lower(),
            }
            if key in keys:
                hits.append(p)
        if len(hits) != 1:
            listing = ", ".join(
                f"{p.instance_name}/{p.proto_name}" for p in self.parts
            )
            raise KeyError(
                f"expected exactly one leaf for {name!r}, found {len(hits)}; "
                f"leaves: {listing}"
            )
        return hits[0]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _union_bbox(
    boxes: list[tuple[float, float, float, float, float, float]],
) -> tuple[float, float, float, float, float, float]:
    xs = [b[0] for b in boxes] + [b[3] for b in boxes]
    ys = [b[1] for b in boxes] + [b[4] for b in boxes]
    zs = [b[2] for b in boxes] + [b[5] for b in boxes]
    return (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))


def _drop_degenerate(
    v: np.ndarray,
    f: np.ndarray,
    face_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    keep = np.ones(f.shape[0], dtype=bool)
    for i, row in enumerate(f):
        a, b, c = int(row[0]), int(row[1]), int(row[2])
        if a == b or b == c or c == a:
            keep[i] = False
    n_drop = int(np.sum(~keep))
    return v, f[keep], face_id[keep], n_drop


def _mesh_components(faces: np.ndarray) -> int:
    n_f = faces.shape[0]
    if n_f == 0:
        return 0
    parent = list(range(n_f))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def unite(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for fi, row in enumerate(faces):
        a, b, c = int(row[0]), int(row[1]), int(row[2])
        for u, w in ((a, b), (b, c), (c, a)):
            e = (min(u, w), max(u, w))
            edge_to_faces.setdefault(e, []).append(fi)

    for adj in edge_to_faces.values():
        if len(adj) < 2:
            continue
        f0 = adj[0]
        for fj in adj[1:]:
            unite(f0, fj)
    roots = {find(i) for i in range(n_f)}
    return len(roots)


def _closed_report(faces: np.ndarray) -> dict[str, int]:
    directed: dict[tuple[int, int], int] = {}
    for row in faces:
        for a, b in (
            (int(row[0]), int(row[1])),
            (int(row[1]), int(row[2])),
            (int(row[2]), int(row[0])),
        ):
            key = (a, b)
            directed[key] = directed.get(key, 0) + 1

    n_boundary = 0
    n_nonmanifold = 0
    seen: set[tuple[int, int]] = set()
    for (a, b), _ in directed.items():
        key = (min(a, b), max(a, b))
        if key in seen:
            continue
        seen.add(key)
        ab = directed.get((key[0], key[1]), 0)
        ba = directed.get((key[1], key[0]), 0)
        if ab == 0 or ba == 0:
            n_boundary += 1
        elif ab > 1 or ba > 1:
            n_nonmanifold += 1

    n_components = _mesh_components(faces)
    return {
        "n_boundary_edges": n_boundary,
        "n_nonmanifold_edges": n_nonmanifold,
        "n_components": n_components,
    }


def _weld_face_ids(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_id: np.ndarray,
    *,
    tol: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.asarray(vertices, dtype=_F64)
    f = np.asarray(faces, dtype=_I64)
    fid = np.asarray(face_id, dtype=_I64)
    lo = np.min(v, axis=0)
    hi = np.max(v, axis=0)
    L = float(np.linalg.norm(hi - lo))
    if tol is None:
        tol = 1e-9 * max(L, 1.0)
    cell = max(tol, 1e-30)
    keys = np.floor(v / cell).astype(np.int64)
    unique: dict[tuple[int, int, int], int] = {}
    new_v: list[np.ndarray] = []
    remap = np.zeros(v.shape[0], dtype=_I64)
    for i in range(v.shape[0]):
        k = (int(keys[i, 0]), int(keys[i, 1]), int(keys[i, 2]))
        if k not in unique:
            unique[k] = len(new_v)
            new_v.append(v[i])
        remap[i] = unique[k]
    nf = remap[f]
    keep = np.ones(nf.shape[0], dtype=bool)
    for i, row in enumerate(nf):
        if row[0] == row[1] or row[1] == row[2] or row[2] == row[0]:
            keep[i] = False
    return (
        np.asarray(new_v, dtype=_F64),
        nf[keep],
        fid[keep],
    )


def _check_closed(
    part_label: str,
    faces: np.ndarray,
    mesh_volume: float,
) -> dict[str, int]:
    report = _closed_report(faces)
    if (
        report["n_boundary_edges"] != 0
        or report["n_nonmanifold_edges"] != 0
        or mesh_volume <= 0.0
    ):
        hint = ""
        if report["n_nonmanifold_edges"] != 0:
            hint = (
                "; hint: solids touching along an edge or a tangent contact; "
                "fuse with overlap or embed the feature"
            )
        raise ValueError(
            f"part {part_label!r} is not a closed mesh: "
            f"n_boundary_edges={report['n_boundary_edges']}, "
            f"n_nonmanifold_edges={report['n_nonmanifold_edges']}, "
            f"n_components={report['n_components']}, "
            f"mesh_volume_m3={mesh_volume}{hint}"
        )
    return report


def _part_display_name(instance: str, proto: str) -> str:
    inst = instance.strip()
    if inst:
        return inst
    return proto.strip()


def read_step(
    path: str | Path,
    *,
    deflection_m: float,
    angular_deg: float = 5.0,
) -> StepModel:
    from boxrad.geom import _ocp as ocp

    path = Path(path)
    declared_unit, unit_method = ocp.file_length_unit(path)
    leaves = ocp.read_leaves(path)
    scale = _SCALE_TO_M
    defl_mm = deflection_m / scale
    ang_rad = math.radians(angular_deg)

    warnings: list[str] = []
    parts: list[StepPart] = []
    bboxes_m: list[tuple[float, float, float, float, float, float]] = []

    for leaf in leaves:
        display = _part_display_name(leaf.instance_name, leaf.proto_name)
        shape, fixed = ocp.check_fix(leaf.shape_mm_located)
        n_solids = ocp.count(shape, "solid")
        n_shells = ocp.count(shape, "shell")

        if n_solids == 0:
            raise ValueError(
                f"part {display!r} has no solid; export it as a solid body"
            )
        if fixed:
            warnings.append(f"part {display!r} required ShapeFix")
        if n_solids > 1:
            warnings.append(
                f"part {display!r} has {n_solids} solids "
                f"(overlap/disjointness not checked; see step 11b)"
            )

        vol_mm3 = ocp.volume(shape)
        area_mm2 = ocp.area(shape)
        occ_volume_m3 = vol_mm3 * scale**3
        occ_area_m2 = area_mm2 * scale**2

        V_mm, F_raw, face_id_raw = ocp.tessellate(shape, defl_mm, ang_rad)
        V_mm, F_raw, face_id_raw, n_deg = _drop_degenerate(V_mm, F_raw, face_id_raw)
        if n_deg > 0:
            warnings.append(
                f"part {display!r} dropped {n_deg} degenerate triangles"
            )

        V_m = V_mm * scale
        xmin, ymin, zmin, xmax, ymax, zmax = ocp.bbox(shape)
        bboxes_m.append(
            (xmin * scale, ymin * scale, zmin * scale, xmax * scale, ymax * scale, zmax * scale)
        )

        diag_m = float(
            np.linalg.norm(
                np.array(
                    [
                        (xmax - xmin) * scale,
                        (ymax - ymin) * scale,
                        (zmax - zmin) * scale,
                    ],
                    dtype=_F64,
                )
            )
        )
        w_tol = 1e-9 * max(diag_m, 1.0)
        w_v, w_f, w_fid = _weld_face_ids(
            V_m, F_raw, face_id_raw, tol=w_tol
        )
        mesh_welded = weld(w_v, w_f, tol=w_tol)
        mesh_vol = mesh_welded.volume

        closed = _check_closed(display, mesh_welded.faces, mesh_vol)

        bound = deflection_m * occ_area_m2 + 1e-9 * abs(occ_volume_m3)
        dv = abs(mesh_vol - occ_volume_m3)
        if dv > bound:
            rel = dv / max(abs(occ_volume_m3), 1e-30)
            raise ValueError(
                f"part {display!r} volume mismatch: |V_mesh-V_occ|={dv} "
                f"exceeds bound {bound}; relative error {rel}"
            )

        if w_fid.shape[0] != mesh_welded.faces.shape[0]:
            w_fid = np.zeros(mesh_welded.faces.shape[0], dtype=_I64)

        parts.append(
            StepPart(
                name=display,
                instance_name=leaf.instance_name,
                proto_name=leaf.proto_name,
                shape=shape,
                n_solids=n_solids,
                n_shells=n_shells,
                fixed=fixed,
                occ_volume_m3=occ_volume_m3,
                occ_area_m2=occ_area_m2,
                V=mesh_welded.vertices,
                F=mesh_welded.faces,
                face_id=np.asarray(w_fid, dtype=_I64),
                mesh_volume_m3=mesh_vol,
                n_tri=int(mesh_welded.faces.shape[0]),
                n_degenerate_dropped=n_deg,
                deflection_m=deflection_m,
                closed_report=closed,
            )
        )

    bbox_m = _union_bbox(bboxes_m) if bboxes_m else (0.0,) * 6
    dims = (
        bbox_m[3] - bbox_m[0],
        bbox_m[4] - bbox_m[1],
        bbox_m[5] - bbox_m[2],
    )
    max_dim = max(dims)
    if max_dim < 1e-3 or max_dim > 10.0:
        raise ValueError(
            f"STEP bounding box max dimension {max_dim} m is outside [1e-3, 10] m; "
            f"bbox_m={bbox_m}, declared_unit={declared_unit!r}"
        )

    return StepModel(
        path=path,
        sha256=_file_sha256(path),
        declared_unit=declared_unit,
        unit_method=unit_method,
        scale_to_m=scale,
        bbox_m=bbox_m,
        parts=parts,
        warnings=warnings,
    )