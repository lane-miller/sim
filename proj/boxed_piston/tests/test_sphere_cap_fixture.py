"""Sphere-cap STEP fixture (step 13b): mesh3d classification and cap area."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from boxrad.config import Config
from boxrad.geom import _ocp as ocp
from boxrad.geom.geometry import build_geometry
from boxrad.geom.step_io import read_step
from boxrad.post.bem_ref import _triangle_area
from boxrad.validation import step_fixtures as fx

_A_M = fx._SPHERE_CAP_A_M
_THETA0 = fx._SPHERE_CAP_THETA0_RAD


def _cap_cfg(step_file: str) -> dict:
    return {
        "geometry": "step",
        "air": {"c": 343.0, "rho": 1.204},
        "band": {"f_min": 100.0, "f_max": 3000.0},
        "numerics": {"h_override": 0.005},
        "output": {"path": ""},
        "radiator": {"shape": "circle", "dims": [0.1]},
        "parts": [{"step": {"file": step_file, "solid_parts": ["sphere"]}}],
        "radiators": [{"name": "cap", "part": "cap", "axis": [0.0, 0.0, 1.0]}],
    }


def _cap_area_exact(a: float, theta0: float) -> float:
    mu0 = math.cos(theta0)
    return 2.0 * math.pi * a * a * (1.0 - mu0)


def _cap_area_chord_bound(deflection_m: float, a: float, theta0: float) -> float:
    """Area error bound from quasi-uniform deflection ``deflection_m`` on the cap patch."""
    rim = 2.0 * math.pi * a * math.sin(theta0)
    merid = a * theta0
    return float(deflection_m) * (rim + 2.0 * merid)


def _geom_kind_name(kind: int) -> str:
    from OCP.GeomAbs import (
        GeomAbs_BezierSurface,
        GeomAbs_BSplineSurface,
        GeomAbs_Cone,
        GeomAbs_Cylinder,
        GeomAbs_OffsetSurface,
        GeomAbs_OtherSurface,
        GeomAbs_Plane,
        GeomAbs_Sphere,
        GeomAbs_SurfaceOfExtrusion,
        GeomAbs_SurfaceOfRevolution,
        GeomAbs_Torus,
    )

    names = {
        GeomAbs_Plane: "Plane",
        GeomAbs_Cylinder: "Cylinder",
        GeomAbs_Cone: "Cone",
        GeomAbs_Sphere: "Sphere",
        GeomAbs_Torus: "Torus",
        GeomAbs_BezierSurface: "BezierSurface",
        GeomAbs_BSplineSurface: "BSplineSurface",
        GeomAbs_SurfaceOfRevolution: "SurfaceOfRevolution",
        GeomAbs_SurfaceOfExtrusion: "SurfaceOfExtrusion",
        GeomAbs_OffsetSurface: "OffsetSurface",
        GeomAbs_OtherSurface: "OtherSurface",
    }
    return names.get(kind, f"GeomAbs({kind})")


def _leaf_shape_mm(path: Path, name: str):
    key = name.strip().lower()
    for leaf in ocp.read_leaves(path):
        inst = leaf.instance_name.strip().lower()
        proto = leaf.proto_name.strip().lower()
        if key in (inst, proto):
            shape, _ = ocp.check_fix(leaf.shape_mm_located)
            return shape
    raise KeyError(f"leaf {name!r} not found in {path}")


def _print_solid_face_table(shape_mm) -> None:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    n_solids = ocp.count(shape_mm, "solid")
    faces = list(ocp.iterate_faces(shape_mm))
    print(f"n_solids={n_solids} n_faces={len(faces)}")
    for i, face in enumerate(faces):
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        area_mm2 = float(props.Mass())
        kind = ocp.face_surface_kind(face)
        print(
            f"  face {i}: {_geom_kind_name(kind)} area={area_mm2:.6g} mm^2"
        )


def _print_face_skin_distances(
    solid_mm,
    skin_mm,
    *,
    deflection_mm: float,
) -> None:
    verts_mm, tris, face_id = ocp.tessellate(
        solid_mm, deflection_mm, math.radians(5.0)
    )
    verts_mm = np.asarray(verts_mm, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    face_id = np.asarray(face_id, dtype=np.int64)
    n_faces = int(face_id.max()) + 1 if face_id.size else 0
    for fid in range(n_faces):
        tri_rows = np.where(face_id == fid)[0]
        if tri_rows.size == 0:
            continue
        node_idx = np.unique(tris[tri_rows].ravel())
        pts = verts_mm[node_idx]
        dists = [
            ocp.distance_point_shape(
                skin_mm,
                (float(p[0]), float(p[1]), float(p[2])),
            )
            for p in pts
        ]
        print(
            f"  solid face {fid}: skin dist min={min(dists):.6g} m "
            f"max={max(dists):.6g} m (n_nodes={len(dists)})"
        )


def test_sphere_cap_one_solid_and_mesh3d(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    p = tmp_path / "sphere_cap.step"
    fx.sphere_cap(p)

    a_mm = _A_M * 1e3
    mu0 = math.cos(_THETA0)
    a_cap_mm2 = 2.0 * math.pi * a_mm * a_mm * (1.0 - mu0)
    a_rest_mm2 = 4.0 * math.pi * a_mm * a_mm - a_cap_mm2
    print(
        f"a_cap_analytic={a_cap_mm2:.6g} mm^2 "
        f"a_rest_analytic={a_rest_mm2:.6g} mm^2"
    )

    solid_mm = _leaf_shape_mm(p, "sphere")
    skin_mm = _leaf_shape_mm(p, "cap")
    _print_solid_face_table(solid_mm)

    cfg = Config.from_dict(_cap_cfg("sphere_cap.step"), source_dir=tmp_path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            geom = build_geometry(cfg, config_dir=tmp_path)
    except Exception:
        defl_m = cfg.numerics.h_override or 0.005
        print("mesh3d classification failed; solid-face distances to skin:")
        _print_face_skin_distances(
            solid_mm, skin_mm, deflection_mm=defl_m / 1e-3
        )
        raise

    rd = geom.radiators[0]
    assert rd.kind == "mesh3d"
    defl = float(geom.provenance["deflection_m"])
    model = read_step(p, deflection_m=defl)
    assert model.part("sphere").n_solids == 1
    v = np.asarray(rd.vertices_world, dtype=np.float64)
    f = np.asarray(rd.triangles, dtype=np.int64)
    a_mesh = float(np.sum(_triangle_area(v, f)))
    a_exact = _cap_area_exact(_A_M, _THETA0)
    bound = _cap_area_chord_bound(defl, _A_M, _THETA0)
    err = abs(a_mesh - a_exact)
    print(
        f"a_mesh={a_mesh:.9g} a_exact={a_exact:.9g} err={err:.3e} bound={bound:.3e} defl={defl:.3e}"
    )
    assert err <= bound