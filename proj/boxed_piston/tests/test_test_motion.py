"""``numerics.test_motion`` on c09_dome (step 13b)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from boxrad.config import Config
from boxrad.geom.geometry import apply_numerics_test_motion, build_geometry
from boxrad.geom.step_geometry import _projected_area
from boxrad.post.bem_ref import _mesh3d_face_weights, _triangle_area
from boxrad.validation import step_fixtures as fx

_RTOL = 1e-12


def _dome_cfg(step_file: str, *, test_motion: str = "axial") -> dict:
    return {
        "geometry": "step",
        "air": {"c": 343.0, "rho": 1.204},
        "band": {"f_min": 50.0, "f_max": 3000.0},
        "numerics": {"h_override": 0.005, "test_motion": test_motion},
        "output": {"path": ""},
        "radiator": {"shape": "rect", "dims": [0.08, 0.06]},
        "parts": [{"step": {"file": step_file, "solid_parts": ["speaker"]}}],
        "radiators": [
            {"name": "woofer", "part": "dome_skin", "axis": [0.0, 0.0, 1.0]},
        ],
    }


def _tri_normals(v: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0 = v[tris[:, 0]]
    v1 = v[tris[:, 1]]
    v2 = v[tris[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln = np.maximum(ln, 1e-30)
    return n / ln


def _weighted_tri_sum(rd, motion: str) -> float:
    v = np.asarray(rd.vertices_world, dtype=np.float64)
    f = np.asarray(rd.triangles, dtype=np.int64)
    areas = _triangle_area(v, f)
    normals = _tri_normals(v, f)
    rd.motion = motion
    w = _mesh3d_face_weights(rd, normals)
    return float(np.sum(w * areas))


def _radiating_area(rd) -> float:
    v = np.asarray(rd.vertices_world, dtype=np.float64)
    f = np.asarray(rd.triangles, dtype=np.int64)
    return float(np.sum(_triangle_area(v, f)))


def test_test_motion_absent_defaults_axial() -> None:
    num = Config.from_dict({"geometry": "box", "radiator": {"shape": "circle", "dims": [0.1]}}).numerics
    assert num.test_motion == "axial"


def test_test_motion_raises_on_box() -> None:
    with pytest.raises(ValueError, match="test_motion"):
        Config.from_dict(
            {
                "geometry": "box",
                "radiator": {"shape": "circle", "dims": [0.1]},
                "numerics": {"test_motion": "uniform_normal"},
            }
        )


@pytest.mark.parametrize("motion", ["axial", "uniform_normal"])
def test_c09_dome_weighted_area(tmp_path: Path, motion: str) -> None:
    pytest.importorskip("OCP")
    p = tmp_path / "dome.step"
    fx.c09_dome(p)
    cfg = Config.from_dict(_dome_cfg("dome.step", test_motion=motion), source_dir=tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        geom = build_geometry(cfg, config_dir=tmp_path)
    rd = geom.radiators[0]
    a_rad = _radiating_area(rd)
    a_proj = _projected_area(
        np.asarray(rd.vertices_world, dtype=np.float64),
        np.asarray(rd.triangles, dtype=np.int64),
        rd.pose.R[:, 2],
    )
    s_w = _weighted_tri_sum(rd, motion)
    ref = a_rad if motion == "uniform_normal" else a_proj
    denom = max(ref, 1e-30)
    print(f"motion={motion} S_w={s_w:.12g} ref={ref:.12g} rel={abs(s_w - ref) / denom:.3e}")
    assert abs(s_w - ref) / denom <= _RTOL


def test_apply_numerics_test_motion_on_geom(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    p = tmp_path / "dome.step"
    fx.c09_dome(p)
    cfg = Config.from_dict(
        _dome_cfg("dome.step", test_motion="uniform_normal"),
        source_dir=tmp_path,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        geom = build_geometry(cfg, config_dir=tmp_path)
    assert geom.radiators[0].motion == "uniform_normal"