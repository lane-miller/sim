"""BEM surface mesh from Geometry (step 13a, no BEM solve)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from boxrad.config import Config
from boxrad.geom import mesh as gmesh
from boxrad.geom.geometry import build_geometry, from_box
from boxrad.post.bem_ref import (
    BemMeshData,
    _triangle_area,
    bem_geometry,
    memory_estimate,
    mesh_from_geometry,
)

PKG = Path(__file__).resolve().parents[1]

_manifold = pytest.importorskip("manifold3d", reason="geom extra")


def _shoelace_signed_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _flat_outline_area(rd) -> float:
    assert rd.outline is not None
    outer = np.asarray(rd.outline.outer, dtype=np.float64)
    a = abs(_shoelace_signed_area(outer))
    for h in rd.outline.holes:
        a -= abs(_shoelace_signed_area(np.asarray(h, dtype=np.float64)))
    return float(a)


def _radiator_target_area(rd) -> float:
    if rd.kind == "flat":
        return _flat_outline_area(rd)
    rv = np.asarray(rd.vertices_world, dtype=np.float64)
    rt = np.asarray(rd.triangles, dtype=np.int64)
    return float(np.sum(_triangle_area(rv, rt)))


def _meshed_radiator_area(
    vertices: np.ndarray,
    faces: np.ndarray,
    rad_id: np.ndarray,
    rid: int,
) -> float:
    mask = rad_id == rid
    return float(np.sum(_triangle_area(vertices, faces[mask])))


def _assert_mesh_closed_and_radiator_areas(geom, bem: BemMeshData) -> None:
    tri = gmesh.TriMesh(bem.vertices, bem.triangles)
    assert tri.is_closed()
    for ri, rd in enumerate(geom.radiators):
        rid = ri + 1
        a_meshed = _meshed_radiator_area(
            bem.vertices, bem.triangles, bem.radiator_id, rid
        )
        a_ref = _radiator_target_area(rd)
        denom = max(a_meshed, a_ref)
        assert abs(a_meshed - a_ref) / denom <= 1e-12


@pytest.fixture(scope="module")
def c09_geom():
    path = PKG / "configs" / "c09_box.json"
    cfg = Config.from_json(path.read_text(encoding="utf-8"))
    return from_box(cfg)


def test_mesh_from_geometry_c09_box(c09_geom) -> None:
    bem = mesh_from_geometry(c09_geom, 1000.0, epw=8, h_max=0.020, h_rad=0.005)
    _assert_mesh_closed_and_radiator_areas(c09_geom, bem)
    mem_gb = memory_estimate(bem) / 1e9
    print(f"c09 n_tri={bem.n_tri} n_dof={bem.n_dof} GB={mem_gb:.3f}")


def test_mesh_from_geometry_c14_end_piston() -> None:
    cfg = Config.from_dict(
        {
            "geometry": "parametric",
            "band": {"f_min": 50.0, "f_max": 3000.0},
            "parts": [
                {
                    "cylinder": {"d": 0.10, "length": 0.50},
                    "position": [0.0, 0.0, 0.0],
                    "normal": [0.0, 0.0, 1.0],
                }
            ],
            "radiators": [
                {
                    "name": "piston",
                    "circle": {"d": 0.098},
                    "position": [0.0, 0.0, 0.25],
                    "normal": [0.0, 0.0, 1.0],
                }
            ],
        }
    )
    geom = build_geometry(cfg)
    assert geom is not None
    bem = mesh_from_geometry(geom, 500.0, epw=8, h_max=0.020, h_rad=0.005)
    _assert_mesh_closed_and_radiator_areas(geom, bem)
    mem_gb = memory_estimate(bem) / 1e9
    print(f"C14 n_tri={bem.n_tri} n_dof={bem.n_dof} GB={mem_gb:.3f}")


def test_bem_mesh_imports_without_bempp_cl() -> None:
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(PKG)!r}); "
        "from boxrad.post.bem_ref import BemMeshData, memory_estimate, mesh_from_geometry; "
        "assert 'bempp_cl' not in sys.modules"
    )
    subprocess.check_call([sys.executable, "-c", code], cwd=str(PKG))


@pytest.fixture(scope="module")
def s1_geom():
    path = PKG / "configs" / "showcase" / "s1_cylinder.json"
    cfg = Config.from_json(path.read_text(encoding="utf-8"))
    geom = bem_geometry(cfg, bem_tol_m=1e-4)
    return geom, cfg


def test_mesh_from_geometry_s1_production_size(s1_geom) -> None:
    geom, _cfg = s1_geom
    f_hz = 3000.0
    epw = 8
    h_max = 0.020
    h_rad = 0.005
    bem = mesh_from_geometry(geom, f_hz, epw=epw, h_max=h_max, h_rad=h_rad)
    _assert_mesh_closed_and_radiator_areas(geom, bem)
    mem_gb = memory_estimate(bem) / 1e9
    assert mem_gb <= 1.0
    assert bem.n_dof == bem.vertices.shape[0]
    print(f"s1 n_tri={bem.n_tri} n_dof={bem.n_dof} GB={mem_gb:.3f}")