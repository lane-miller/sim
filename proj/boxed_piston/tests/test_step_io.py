"""Step 11a2: read_step, fixtures, checks (requires cad extra)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_DEFL = 1e-4


def _rel(a: float, b: float, rtol: float) -> bool:
    if b == 0.0:
        raise ValueError("_rel reference b must be non-zero")
    return abs(a - b) <= rtol * abs(b)


@pytest.fixture
def deflection_m() -> float:
    return _DEFL


def test_c09_mm_inch_units_and_volumes(tmp_path: Path, deflection_m: float) -> None:
    pytest.importorskip("OCP")
    from boxrad.geom.step_io import read_step
    from boxrad.validation import step_fixtures as fx

    d = fx._c09_defaults()
    p_mm = tmp_path / "c09_mm.step"
    p_in = tmp_path / "c09_in.step"
    fx.c09_box(p_mm, "MM")
    fx.inch_box(p_in)

    m_mm = read_step(p_mm, deflection_m=deflection_m)
    m_in = read_step(p_in, deflection_m=deflection_m)
    assert m_mm.declared_unit == "mm"
    assert m_in.declared_unit == "inch"

    enc_mm = m_mm.part("enclosure")
    enc_in = m_in.part("enclosure")
    rad_mm = m_mm.part("radiator")
    rad_in = m_in.part("radiator")

    assert _rel(enc_mm.mesh_volume_m3, enc_in.mesh_volume_m3, 1e-12)
    assert _rel(rad_mm.mesh_volume_m3, rad_in.mesh_volume_m3, 1e-12)

    v_box = d["W"] * d["H"] * d["D"]
    assert _rel(enc_mm.mesh_volume_m3, v_box, 1e-12)
    assert _rel(enc_mm.occ_volume_m3, v_box, 1e-12)

    skin_vol = d["rad_w"] * d["rad_h"] * _DEFL
    assert _rel(rad_mm.mesh_volume_m3, skin_vol, 1e-9)
    assert _rel(rad_mm.occ_volume_m3, skin_vol, 1e-9)


def test_nested_translation_and_names(tmp_path: Path, deflection_m: float) -> None:
    pytest.importorskip("OCP")
    from boxrad.geom.step_io import read_step
    from boxrad.validation import step_fixtures as fx

    p_base = tmp_path / "c09.step"
    p_nested = tmp_path / "nested.step"
    fx.c09_box(p_base, "MM")
    fx.nested(p_nested)

    base = read_step(p_base, deflection_m=deflection_m).part("enclosure")
    nested = read_step(p_nested, deflection_m=deflection_m)
    enc = nested.part("enclosure")
    tx, ty, tz = fx.NESTED_TRANSLATION_M
    assert enc.proto_name.strip().lower() == "enclosure"

    lo_b, hi_b = np.array(base.V.min(axis=0)), np.array(base.V.max(axis=0))
    lo_e, hi_e = np.array(enc.V.min(axis=0)), np.array(enc.V.max(axis=0))
    shift = np.array([tx, ty, tz])
    assert np.allclose(lo_e, lo_b + shift, atol=1e-12, rtol=0.0)
    assert np.allclose(hi_e, hi_b + shift, atol=1e-12, rtol=0.0)

    with pytest.raises(KeyError, match="speaker"):
        nested.part("speaker")


def test_ambiguous_and_missing_names(tmp_path: Path, deflection_m: float) -> None:
    pytest.importorskip("OCP")
    from boxrad.geom.step_io import read_step
    from boxrad.validation import step_fixtures as fx

    p_amb = tmp_path / "ambiguous.step"
    fx.ambiguous(p_amb)
    m_amb = read_step(p_amb, deflection_m=deflection_m)
    with pytest.raises(KeyError, match="enclosure"):
        m_amb.part("enclosure")

    p_c09 = tmp_path / "c09.step"
    fx.c09_box(p_c09)
    m_c09 = read_step(p_c09, deflection_m=deflection_m)
    with pytest.raises(KeyError, match="woofer"):
        m_c09.part("woofer")


def test_open_shell_no_solid(tmp_path: Path, deflection_m: float) -> None:
    pytest.importorskip("OCP")
    from boxrad.geom.step_io import read_step
    from boxrad.validation import step_fixtures as fx

    p = tmp_path / "open.step"
    fx.open_shell(p)
    with pytest.raises(ValueError, match="no solid"):
        read_step(p, deflection_m=deflection_m)


def test_box_on_slab_two_solids(tmp_path: Path, deflection_m: float) -> None:
    pytest.importorskip("OCP")
    from boxrad.geom.step_io import read_step
    from boxrad.validation import step_fixtures as fx

    p = tmp_path / "slab.step"
    fx.box_on_slab(p)
    model = read_step(p, deflection_m=deflection_m)
    enc = model.part("enclosure")
    assert enc.n_solids == 2
    assert enc.closed_report["n_boundary_edges"] == 0
    assert enc.closed_report["n_components"] == 2
    assert any(
        "overlap/disjointness not checked" in w for w in model.warnings
    )


def test_plain_cylinder_closed_and_volume_gate(
    tmp_path: Path, deflection_m: float
) -> None:
    pytest.importorskip("OCP")
    from boxrad.geom import _ocp as ocp
    from boxrad.geom.step_io import read_step

    d_m, L_m = 0.20, 0.30
    r_mm = 0.5 * d_m * 1e3
    h_mm = L_m * 1e3
    cyl = ocp.make_cylinder(r_mm, h_mm, (0.0, 0.0, -h_mm), (0.0, 0.0, 1.0))
    p = tmp_path / "plain_cyl.step"
    ocp.write_named_step(p, [("enclosure", cyl)], quiet=True)
    enc = read_step(p, deflection_m=deflection_m).part("enclosure")
    assert enc.n_solids == 1
    assert enc.closed_report["n_boundary_edges"] == 0
    assert enc.closed_report["n_nonmanifold_edges"] == 0
    bound = deflection_m * enc.occ_area_m2 + 1e-9 * abs(enc.occ_volume_m3)
    assert abs(enc.mesh_volume_m3 - enc.occ_volume_m3) <= bound


def test_cyl_boss_volume_gate_and_rel_error(tmp_path: Path, deflection_m: float) -> None:
    pytest.importorskip("OCP")
    from boxrad.geom.step_io import read_step
    from boxrad.validation import step_fixtures as fx

    p = tmp_path / "boss.step"
    fx.cyl_boss(p)
    enc = read_step(p, deflection_m=deflection_m).part("enclosure")
    assert enc.n_solids == 1
    assert enc.closed_report["n_boundary_edges"] == 0
    assert enc.closed_report["n_nonmanifold_edges"] == 0
    bound = deflection_m * enc.occ_area_m2 + 1e-9 * abs(enc.occ_volume_m3)
    assert abs(enc.mesh_volume_m3 - enc.occ_volume_m3) <= bound
    rel = abs(enc.mesh_volume_m3 - enc.occ_volume_m3) / max(
        abs(enc.occ_volume_m3), 1e-30
    )
    assert rel > 1e-4
    v_exp = fx.cyl_boss_analytic_occ_volume_m3()
    assert _rel(enc.occ_volume_m3, v_exp, 1e-6)
    margin_mm = 0.5 * fx._BOSS_W_Y_MM - 0.5 * fx._BOSS_SKIN_D_MM
    assert margin_mm >= 10.0


def test_cyl_boss_tangent_nonmanifold(tmp_path: Path, deflection_m: float) -> None:
    pytest.importorskip("OCP")
    from boxrad.geom.step_io import read_step
    from boxrad.validation import step_fixtures as fx

    p = tmp_path / "boss_tangent.step"
    fx.cyl_boss_tangent(p)
    with pytest.raises(ValueError, match="n_nonmanifold_edges") as exc:
        read_step(p, deflection_m=deflection_m)
    assert "embed the feature" in str(exc.value)


def test_bbox_out_of_range(tmp_path: Path, deflection_m: float) -> None:
    pytest.importorskip("OCP")
    from boxrad.geom import _ocp as ocp
    from boxrad.geom.step_io import read_step

    p = tmp_path / "huge.step"
    big = ocp.make_box(20_000.0, 20_000.0, 20_000.0, (0.0, 0.0, 0.0))
    ocp.write_named_step(p, [("enclosure", big)], quiet=True)
    with pytest.raises(ValueError, match="outside"):
        read_step(p, deflection_m=deflection_m)


def test_parametric_subprocess_does_not_import_ocp() -> None:
    code = (
        "import sys; from pathlib import Path; "
        "from boxrad.config import Config; "
        "from boxrad.geom.geometry import build_geometry; "
        f"p=Path({repr(str(ROOT / 'configs' / 'showcase' / 's1_cylinder.json'))}); "
        "cfg=Config.from_json(p.read_text()); "
        "build_geometry(cfg); "
        "assert 'OCP' not in sys.modules"
    )
    subprocess.check_call([sys.executable, "-c", code], cwd=str(ROOT))


@pytest.mark.skipif(
    not (ROOT / "tests" / "data" / "onshape_box.step").is_file(),
    reason="optional Onshape STEP fixture not present",
)
def test_optional_onshape_box(tmp_path: Path, deflection_m: float) -> None:
    pytest.importorskip("OCP")
    from boxrad.geom.step_io import read_step

    path = ROOT / "tests" / "data" / "onshape_box.step"
    model = read_step(path, deflection_m=deflection_m)
    enc = model.part("enclosure")
    rad = model.part("radiator")
    assert enc.closed_report["n_boundary_edges"] == 0
    bound = deflection_m * enc.occ_area_m2 + 1e-9 * abs(enc.occ_volume_m3)
    assert abs(enc.mesh_volume_m3 - enc.occ_volume_m3) <= bound
    assert rad.n_tri > 0