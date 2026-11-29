"""Step 11b1a: STEP placement, solids, flat radiators, build_geometry."""

from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
S3P = ROOT / "configs" / "showcase" / "s3p_c09_parametric.json"
S4 = ROOT / "configs" / "showcase" / "s4_tilted.json"
S5 = ROOT / "configs" / "showcase" / "s5_platform.json"
S6 = ROOT / "configs" / "showcase" / "s6_downfire.json"

_DEG37 = math.radians(37.0)
_DEG20 = math.radians(20.0)


def _s4_rotation_matrix() -> np.ndarray:
    """R_z(37°) · R_x(20°)."""
    cz, sz = math.cos(_DEG37), math.sin(_DEG37)
    cx, sx = math.cos(_DEG20), math.sin(_DEG20)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    return rz @ rx


def test_s4_config_unit_normal_matches_rotation() -> None:
    from boxrad.config import Config

    cfg = Config.from_json(S4.read_text())
    n = np.asarray(cfg.geometry_spec.parts[0].pose.normal, dtype=np.float64)
    n_len = float(np.linalg.norm(n))
    assert abs(n_len - 1.0) <= 1e-15
    z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n_exp = _s4_rotation_matrix() @ z_hat
    assert np.max(np.abs(n / n_len - n_exp)) <= 1e-15


def _rel(a: float, b: float, rtol: float) -> bool:
    if b == 0.0:
        return abs(a) <= rtol
    return abs(a - b) <= rtol * abs(b)


def _outline_bbox(rd) -> tuple[np.ndarray, np.ndarray]:
    o = rd.outline.outer
    return np.array([o[:, 0].min(), o[:, 0].max()]), np.array([o[:, 1].min(), o[:, 1].max()])


def _assert_outline_bbox_match(rd_a, rd_b, label: str) -> None:
    ua, va = _outline_bbox(rd_a)
    ub, vb = _outline_bbox(rd_b)
    assert np.max(np.abs(ua - ub)) <= 1e-12
    assert np.max(np.abs(va - vb)) <= 1e-12
    print(f"{label} outline bbox max diff u,v:", float(np.max(np.abs(ua - ub))), float(np.max(np.abs(va - vb))))


def _assert_world_radiator_verts_match(rd_a, rd_b, label: str) -> None:
    va = np.sort(rd_a.vertices_world.round(12), axis=0)
    vb = np.sort(rd_b.vertices_world.round(12), axis=0)
    diff = float(np.max(np.abs(va - vb))) if va.shape == vb.shape else math.inf
    print(f"{label} sorted world radiator vert max diff (m):", diff)
    assert np.allclose(va, vb, atol=1e-12, rtol=0.0)


def _assert_radiator_a_parity(fr_a, fr_b, label: str) -> float:
    cp = {int(c): float(a) for c, a in zip(fr_a.radiator_cell[0], fr_a.radiator_a[0])}
    cs = {int(c): float(a) for c, a in zip(fr_b.radiator_cell[0], fr_b.radiator_a[0])}
    assert cp.keys() == cs.keys(), (
        f"{label}: radiator cell set mismatch {len(cp)} vs {len(cs)}"
    )
    md = max(abs(cp[k] - cs[k]) for k in cp)
    print(f"{label} radiator_a max diff:", md)
    assert md <= 1e-12
    return md


def _c09_l_centroid_m() -> np.ndarray:
    from boxrad.geom.poly2d import Outline

    outer = np.array(
        [
            [-0.04, -0.03],
            [0.04, -0.03],
            [0.04, -0.01],
            [-0.02, -0.01],
            [-0.02, 0.03],
            [-0.04, 0.03],
        ],
        dtype=np.float64,
    )
    return Outline(outer, ()).centroid


def _air_band_rad() -> dict:
    return {
        "air": {"c": 343.0, "rho": 1.204},
        "band": {"f_min": 50.0, "f_max": 3000.0},
        "numerics": {
            "h_override": 0.005,
            "cells_across_radiator": 10,
            "cpml_cells": 16,
            "cpml_alpha_factor": 1.0,
            "cpml_m": 3.0,
            "cpml_R": 1e-6,
            "cpml_kappa_max": 1.0,
            "cell_budget": 60000000,
            "pulse_db": -40.0,
            "pulse_f_factor": 1.2,
            "n_transits": 14.0,
            "min_edge_cells": 3,
        },
        "output": {"path": ""},
        "radiator": {"shape": "rect", "dims": [0.08, 0.06]},
    }


def _step_cfg(step_file: str, **extra) -> dict:
    step: dict = {
        "file": step_file,
        "solid_parts": extra.get("solid_parts", ["speaker"]),
    }
    if "placement" in extra:
        step["placement"] = extra["placement"]
    if "deflection_m" in extra:
        step["deflection_m"] = extra["deflection_m"]
    return {
        "geometry": "step",
        **_air_band_rad(),
        "parts": [{"step": step}],
        "radiators": extra.get(
            "radiators",
            [{"name": "woofer", "part": "woofer_skin", "motion": "axial"}],
        ),
    }


def test_step_config_round_trip_and_relative_path(tmp_path: Path) -> None:
    from boxrad.config import Config
    from boxrad.geomconfig import StepPartSpec, parse_geometry

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    step_rel = "model.step"
    data = _step_cfg(step_rel, solid_parts=["speaker", "platform"])
    cfg_path = cfg_dir / "run.json"
    cfg_path.write_text(json.dumps(data), encoding="utf-8")
    cfg = Config.from_json(cfg_path.read_text())
    spec = parse_geometry(cfg.to_dict())
    part = spec.parts[0]
    assert isinstance(part, StepPartSpec)
    assert part.solid_parts == ("speaker", "platform")
    rt = json.loads(cfg.to_json())
    assert rt["parts"][0]["step"]["solid_parts"] == ["speaker", "platform"]
    assert (cfg_dir / step_rel).resolve().parent == cfg_dir.resolve()


def test_placement_identity_and_permutation(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    from boxrad.config import Config
    from boxrad.geom.geometry import build_geometry
    from boxrad.geom.step_io import read_step
    from boxrad.validation import step_fixtures as fx

    p = tmp_path / "c09.step"
    fx.c09_named(p)
    enc = read_step(p, deflection_m=1e-4).part("speaker")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g_id = build_geometry(
            Config.from_dict(_step_cfg("c09.step")),
            config_dir=tmp_path,
        )
    assert np.array_equal(
        np.sort(g_id.solid.vertices.round(12), axis=0),
        np.sort(enc.V.round(12), axis=0),
    )

    data_perm = _step_cfg(
        "c09.step",
        placement={
            "position": [0, 0, 0],
            "normal": [0, 1, 0],
            "x_axis": [-1, 0, 0],
        },
    )
    cfg_perm = Config.from_dict(data_perm)
    R = cfg_perm.geometry_spec.parts[0].placement.R
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g_perm = build_geometry(cfg_perm, config_dir=tmp_path)
    V_exp = np.sort((enc.V @ R.T).round(12), axis=0)
    assert np.array_equal(
        np.sort(g_perm.solid.vertices.round(12), axis=0),
        V_exp,
    )


def test_placement_general_and_parallel(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    from boxrad.config import Config
    from boxrad.frames import Pose, default_x_axis, orthonormal_basis
    from boxrad.geom.geometry import build_geometry
    from boxrad.geom.step_io import read_step
    from boxrad.validation import step_fixtures as fx

    p = tmp_path / "c09.step"
    fx.c09_named(p)
    enc = read_step(p, deflection_m=1e-4).part("speaker")
    L = float(np.linalg.norm(enc.V.max(axis=0) - enc.V.min(axis=0)))

    pose = Pose.make([0.01, -0.02, 0.03], [0.3, 0.2, 0.9], [0.8, -0.2, 0.1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = build_geometry(
            Config.from_dict(_step_cfg("c09.step", placement=pose.to_dict())),
            config_dir=tmp_path,
        )
    rd = g.radiators[0]
    n_cad = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_exp = pose.R @ default_x_axis(n_cad)
    assert np.allclose(rd.pose.R[:, 0], x_exp, atol=1e-12, rtol=0.0)
    V_exp = enc.V @ pose.R.T + pose.position
    assert np.allclose(
        np.sort(g.solid.vertices, axis=0),
        np.sort(V_exp, axis=0),
        atol=1e-15 * max(L, 1.0),
        rtol=0.0,
    )

    with pytest.raises(ValueError, match="parallel"):
        orthonormal_basis([0, 0, 1], [0, 0, 1])


def test_solid_parts_touching_disjoint_overlap(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    from boxrad.config import Config
    from boxrad.geom.geometry import build_geometry
    from boxrad.geom.step_geometry import from_step
    from boxrad.geom.step_io import read_step
    from boxrad.validation import step_fixtures as fx

    p_touch = tmp_path / "touch.step"
    fx.box_on_slab_with_skin(p_touch)
    cfg_touch = Config.from_dict(
        _step_cfg("touch.step", solid_parts=["speaker", "platform"])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = from_step(cfg_touch, config_dir=tmp_path)
    m = read_step(p_touch, deflection_m=g.provenance["deflection_m"])
    v_sum = m.part("speaker").mesh_volume_m3 + m.part("platform").mesh_volume_m3
    assert g.solid.is_closed()
    assert _rel(g.solid.volume, v_sum, 1e-12)

    p_sunk = tmp_path / "sunk.step"
    fx.box_sunk_5mm(p_sunk)
    cfg_sunk = Config.from_dict(
        _step_cfg("sunk.step", solid_parts=["speaker", "platform"])
    )
    with pytest.raises(ValueError, match="interpenetrate") as exc:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from_step(cfg_sunk, config_dir=tmp_path)
    m_vol = re.search(r"overlap volume ([0-9.eE+-]+)", str(exc.value))
    assert m_vol is not None
    v = float(m_vol.group(1))
    assert _rel(v, 0.20 * 0.25 * 0.005, 1e-9)

    p_cyl = tmp_path / "cyl.step"
    fx.cylinder_above_slab(p_cyl)
    cfg_cyl = Config.from_dict(
        _step_cfg(
            "cyl.step",
            solid_parts=["body", "platform"],
            radiators=[{"name": "w", "part": "woofer_skin", "motion": "axial"}],
        )
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g_cyl = build_geometry(cfg_cyl, config_dir=tmp_path)
    assert g_cyl.provenance["precision"] == "union"


def test_flat_radiators_c09_and_cyl_boss(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    from boxrad.config import Config
    from boxrad.geom import poly2d
    from boxrad.geom.geometry import build_geometry
    from boxrad.validation import step_fixtures as fx

    p = tmp_path / "c09.step"
    fx.c09_named(p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = build_geometry(Config.from_dict(_step_cfg("c09.step")), config_dir=tmp_path)
    rd = g.radiators[0]
    d = fx._c09_defaults()
    area_rect = d["rad_w"] * d["rad_h"]
    assert rd.kind == "flat"
    assert _rel(rd.area, area_rect, 1e-12)
    assert np.allclose(rd.pose.position, [0, 0, 0], atol=1e-12, rtol=0.0)
    assert np.allclose(rd.pose.R[:, 2], [0, 0, 1], atol=1e-12)
    v = rd.vertices_world
    f = rd.triangles
    a = v[f[:, 1]] - v[f[:, 0]]
    b = v[f[:, 2]] - v[f[:, 0]]
    tri_area = float(np.sum(0.5 * np.linalg.norm(np.cross(a, b), axis=1)))
    assert _rel(tri_area, area_rect, 1e-12)
    skin_vol = d["rad_w"] * d["rad_h"] * 1e-4
    rad_p = read_step = None
    from boxrad.geom.step_io import read_step as rs

    skin_mesh = rs(p, deflection_m=g.provenance["deflection_m"]).part("woofer_skin")
    assert _rel(skin_mesh.mesh_volume_m3, skin_vol, 1e-9)

    p_boss = tmp_path / "boss.step"
    fx.cyl_boss(p_boss)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g_b = build_geometry(
            Config.from_dict(
                _step_cfg(
                    "boss.step",
                    solid_parts=["enclosure"],
                    radiators=[{"name": "w", "part": "radiator", "motion": "axial"}],
                )
            ),
            config_dir=tmp_path,
        )
    rd_b = g_b.radiators[0]
    assert np.allclose(rd_b.pose.R[:, 2], [1, 0, 0], atol=1e-9)
    r = 0.5 * fx._BOSS_SKIN_D_MM * 1e-3
    od = g_b.provenance["outline_deflection_m"]
    n_seg = max(16, int(math.ceil(math.pi / math.acos(max(-1.0, 1.0 - od / r)))))
    poly_area = 0.5 * n_seg * r * r * math.sin(2.0 * math.pi / n_seg)
    assert rd_b.area >= poly_area - 1e-12
    assert rd_b.area <= math.pi * r * r + 1e-12
    from boxrad.geom.poly2d import outline_min_width

    d_boss = outline_min_width(rd_b.outline)
    d_lo = 2.0 * r * math.sin(math.pi / n_seg)
    assert d_lo - 1e-12 <= d_boss <= 0.05 + od


def test_flat_radiator_errors_and_warnings(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    from boxrad.config import Config
    from boxrad.geom.geometry import build_geometry
    from boxrad.validation import step_fixtures as fx

    p_off = tmp_path / "off.step"
    fx.skin_offset_1mm(p_off)
    with pytest.raises(ValueError, match="does not touch"):
        build_geometry(
            Config.from_dict(
                _step_cfg(
                    "off.step",
                    solid_parts=["enclosure"],
                    radiators=[{"name": "w", "part": "woofer_skin"}],
                )
            ),
            config_dir=tmp_path,
        )

    p_big = tmp_path / "big.step"
    fx.skin_oversized_90mm(p_big)
    with pytest.raises(ValueError, match="overhangs the solid surface"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            build_geometry(
                Config.from_dict(
                    _step_cfg(
                        "big.step",
                        solid_parts=["enclosure"],
                        radiators=[{"name": "w", "part": "woofer_skin"}],
                    )
                ),
                config_dir=tmp_path,
            )

    p_thick = tmp_path / "thick.step"
    fx.skin_thick_1mm(p_thick)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        build_geometry(
            Config.from_dict(
                _step_cfg(
                    "thick.step",
                    solid_parts=["enclosure"],
                    radiators=[{"name": "w", "part": "woofer_skin"}],
                )
            ),
            config_dir=tmp_path,
        )
    assert any("thick radiator skin" in str(w.message) for w in wrec)

    p_unused = tmp_path / "unused.step"
    fx.unused_extra_leaf(p_unused)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        build_geometry(Config.from_dict(_step_cfg("unused.step")), config_dir=tmp_path)
    assert any("ignored STEP leaves" in str(w.message) for w in wrec)

    with pytest.raises(KeyError, match="leaves"):
        build_geometry(
            Config.from_dict(
                _step_cfg("unused.step", radiators=[{"name": "w", "part": "missing_leaf"}])
            ),
            config_dir=tmp_path,
        )


def test_step_parametric_equivalence_s3p_s4(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    from boxrad.config import Config
    from boxrad.cutcell import compute_fractions
    from boxrad.frames import default_x_axis, orthonormal_basis
    from boxrad.geomderive import _radiator_D_min, cut_grid, derive_geom
    from boxrad.geom.geometry import build_geometry
    from boxrad.validation import step_fixtures as fx

    s3p = Config.from_json(S3P.read_text())
    g_p = build_geometry(s3p)
    p = tmp_path / "c09.step"
    fx.c09_named(p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g_s = build_geometry(
            Config.from_dict(_step_cfg("c09.step")),
            config_dir=tmp_path,
        )
    assert np.allclose(
        np.sort(g_s.solid.vertices, axis=0),
        np.sort(g_p.solid.vertices, axis=0),
        atol=1e-12,
        rtol=0.0,
    )
    assert _rel(g_s.radiators[0].area, g_p.radiators[0].area, 1e-12)
    d_p = _radiator_D_min(s3p.geometry_spec, g_p)
    d_s = _radiator_D_min(
        Config.from_dict(_step_cfg("c09.step")).geometry_spec,
        g_s,
    )
    assert d_p == d_s
    d_p, gg_p = derive_geom(s3p, g_p)
    d_s, gg_s = derive_geom(
        Config.from_dict(_step_cfg("c09.step")),
        g_s,
    )
    fr_p = compute_fractions(g_p, cut_grid(gg_p))
    fr_s = compute_fractions(g_s, cut_grid(gg_s))
    for ap, a_s in zip(fr_p.alpha, fr_s.alpha, strict=True):
        assert np.allclose(ap, a_s, atol=1e-12, rtol=0.0)
    assert np.allclose(fr_p.beta, fr_s.beta, atol=1e-12, rtol=0.0)
    assert fr_p.stats.get("n_cut_cells", 0) == 0
    assert fr_s.stats.get("n_cut_cells", 0) == 0
    rp, rs = g_p.radiators[0], g_s.radiators[0]
    _assert_outline_bbox_match(rp, rs, "s3p")
    _assert_world_radiator_verts_match(rp, rs, "s3p")
    _assert_radiator_a_parity(fr_p, fr_s, "s3p")
    _ = d_p, d_s

    s4 = Config.from_json(S4.read_text())
    g4 = build_geometry(s4)
    part = s4.geometry_spec.parts[0]
    c_box = np.array(fx.c09_box_center_cad_m(), dtype=np.float64)
    R_p = orthonormal_basis(part.pose.normal, part.pose.x_axis)
    t_p = part.pose.position - R_p @ c_box
    placement = {
        "position": t_p.tolist(),
        "normal": part.pose.normal.tolist(),
        "x_axis": part.pose.x_axis.tolist(),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g4s = build_geometry(
            Config.from_dict(_step_cfg("c09.step", placement=placement)),
            config_dir=tmp_path,
        )
    _, gg4 = derive_geom(s4, g4)
    _, gg4s = derive_geom(Config.from_dict(_step_cfg("c09.step")), g4s)
    assert np.allclose(
        np.sort(g4.solid.vertices, axis=0),
        np.sort(g4s.solid.vertices, axis=0),
        atol=1e-12,
        rtol=0.0,
    )
    rp, rs = g4.radiators[0], g4s.radiators[0]
    z_cad = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    assert np.allclose(rs.pose.position, t_p, atol=1e-12, rtol=0.0)
    assert np.allclose(rs.pose.R[:, 2], R_p @ z_cad, atol=1e-12, rtol=0.0)
    x_cad = default_x_axis(z_cad)
    assert np.allclose(rs.pose.R[:, 0], R_p @ x_cad, atol=1e-12, rtol=0.0)

    pos_diff = float(np.max(np.abs(rp.pose.position - rs.pose.position)))
    norm_diff = float(np.max(np.abs(rp.pose.normal - rs.pose.normal)))
    x_diff = float(np.max(np.abs(rp.pose.R[:, 0] - rs.pose.R[:, 0])))
    print("S4 STEP vs parametric radiator pose max diff (m):", pos_diff)
    print("S4 STEP vs parametric radiator normal max diff:", norm_diff)
    print("S4 STEP vs parametric radiator x_axis max diff:", x_diff)
    assert pos_diff <= 1e-12
    assert np.allclose(rp.pose.normal, rs.pose.normal, atol=1e-12, rtol=0.0)
    assert np.allclose(rp.pose.R[:, 0], rs.pose.R[:, 0], atol=1e-12, rtol=0.0)

    fr4 = compute_fractions(g4, cut_grid(gg4))
    fr4s = compute_fractions(g4s, cut_grid(gg4s))
    for ap, a_s in zip(fr4.alpha, fr4s.alpha, strict=True):
        assert np.allclose(ap, a_s, atol=1e-12, rtol=0.0)
    assert np.max(np.abs(fr4.beta - fr4s.beta)) <= 1e-12
    _assert_outline_bbox_match(rp, rs, "S4")
    _assert_world_radiator_verts_match(rp, rs, "S4")
    _assert_radiator_a_parity(fr4, fr4s, "S4")


def _showcase_step_cfg(showcase_path: Path, step_file: str, *, solid_parts: list[str]) -> dict:
    raw = json.loads(showcase_path.read_text(encoding="utf-8"))
    skin_part = {"woofer": "woofer_skin", "tweeter": "tweeter_skin", "radiator": "woofer_skin"}
    raw["geometry"] = "step"
    raw.pop("box", None)
    raw["radiators"] = [
        {"name": r["name"], "part": skin_part.get(r["name"], f"{r['name']}_skin"), "motion": "axial"}
        for r in raw.get("radiators", [])
    ]
    raw["parts"] = [{"step": {"file": step_file, "solid_parts": solid_parts}}]
    if "output" not in raw:
        raw["output"] = {"path": ""}
    return raw


def test_step_s5_parametric_equivalence(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    from boxrad.config import Config
    from boxrad.geom.geometry import build_geometry
    from boxrad.geom.step_geometry import from_step
    from boxrad.validation import step_fixtures as fx

    p = tmp_path / "s5.step"
    fx.s5_named(p)
    cfg_s = Config.from_dict(_showcase_step_cfg(S5, "s5.step", solid_parts=["speaker", "platform"]))
    cfg_p = Config.from_json(S5.read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g_p = build_geometry(cfg_p)
        g_s = from_step(cfg_s, config_dir=tmp_path)
    od = g_s.provenance["outline_deflection_m"]
    assert np.max(np.abs(
        np.sort(g_s.solid.vertices, axis=0) - np.sort(g_p.solid.vertices, axis=0)
    )) <= od
    for rp, rs in zip(g_p.radiators, g_s.radiators, strict=True):
        ua, va = _outline_bbox(rp)
        ub, vb = _outline_bbox(rs)
        assert np.max(np.abs(ua - ub)) <= od
        assert np.max(np.abs(va - vb)) <= od
    assert g_s.solid.is_closed()


def test_step_s6_components_and_clearance(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    from boxrad.config import Config
    from boxrad.geom.geometry import build_geometry, radiator_clearance
    from boxrad.validation import step_fixtures as fx

    p = tmp_path / "s6.step"
    fx.s6_named(p)
    cfg_s = Config.from_dict(_showcase_step_cfg(S6, "s6.step", solid_parts=["body", "platform"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g_s = build_geometry(cfg_s, config_dir=tmp_path)
    assert g_s.provenance.get("part_count") == 2
    rd = next(r for r in g_s.radiators if r.name == "woofer")
    cmin, _ = radiator_clearance(g_s, rd, n=64)
    assert abs(cmin - 0.03) <= 1e-9


def test_step_derived_radiator_D_min_and_finalize_cells(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    import json
    import warnings

    from boxrad.config import Config
    from boxrad.geom.geometry import build_geometry
    from boxrad.geomderive import _radiator_D_min, derive_geom
    from boxrad.post.finalize import cells_across_radiator
    from boxrad.validation import step_fixtures as fx

    step_path = tmp_path / "c09.step"
    fx.c09_named(step_path)
    cfg_path = tmp_path / "run.json"
    cfg_path.write_text(json.dumps(_step_cfg("c09.step")), encoding="utf-8")
    cfg = Config.from_file(cfg_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        geometry = build_geometry(cfg)
    assert geometry is not None
    derived, _ = derive_geom(cfg, geometry)
    expected = _radiator_D_min(cfg.geometry_spec, geometry)
    assert derived.radiator_D_min == expected
    cells = cells_across_radiator(cfg, derived)
    assert cells == pytest.approx(derived.radiator_D_min / derived.h)


def test_step_flat_radiator_outline_centroid_asymmetric(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    from boxrad.config import Config
    from boxrad.geom.geometry import build_geometry
    from boxrad.validation import step_fixtures as fx

    cases = [
        ("l_skin.step", fx.c09_l_skin, _c09_l_centroid_m()),
        ("circle_skin.step", fx.c09_circle_skin, np.zeros(2, dtype=np.float64)),
    ]
    for fname, builder, c_xy in cases:
        p = tmp_path / fname
        builder(p)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g = build_geometry(
                Config.from_dict(_step_cfg(fname)),
                config_dir=tmp_path,
            )
        rd = g.radiators[0]
        l_scale = math.sqrt(max(rd.area, 1e-30))
        cen = rd.outline.centroid
        pos_diff = float(np.linalg.norm(cen))
        print(f"{fname} local centroid |c|:", pos_diff)
        assert pos_diff <= 1e-12 * l_scale
        expected = np.array([c_xy[0], c_xy[1], 0.0], dtype=np.float64)
        pose_diff = float(np.max(np.abs(rd.pose.position - expected)))
        print(f"{fname} pose vs analytic centroid max diff (m):", pose_diff)
        assert pose_diff <= 1e-12