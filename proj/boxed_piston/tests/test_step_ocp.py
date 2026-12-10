"""Step 11a1: OCP adapter write/read/tessellate (requires cad extra)."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from boxrad.geom.mesh import weld

ROOT = Path(__file__).resolve().parents[1]
_BOX_MM = (100.0, 200.0, 300.0)
_VOL_MM3 = 6.0e6
_TRANS = (10.0, 20.0, 30.0)


def _rel_close(a: float, b: float, rtol: float) -> bool:
    return abs(a - b) <= rtol * max(abs(b), 1.0)


def _bbox_close(
    got: tuple[float, ...],
    want: tuple[float, ...],
    tol: float,
) -> bool:
    return all(abs(g - w) <= tol for g, w in zip(got, want, strict=True))


def _edge_pairs(faces: np.ndarray) -> bool:
    pending: dict[tuple[int, int], bool] = {}
    for row in faces:
        for a, b in (
            (int(row[0]), int(row[1])),
            (int(row[1]), int(row[2])),
            (int(row[2]), int(row[0])),
        ):
            rev = (b, a)
            if rev in pending:
                del pending[rev]
            else:
                pending[(a, b)] = True
    return len(pending) == 0


def test_box_mm_write_read_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    from boxrad.geom import _ocp as ocp

    dx, dy, dz = _BOX_MM
    path = tmp_path / "box_mm.step"
    box = ocp.make_box(dx, dy, dz, (0.0, 0.0, 0.0))
    ocp.write_named_step(path, [("enclosure", box)], unit="MM", quiet=True)
    leaves = ocp.read_leaves(path)
    assert len(leaves) == 1
    leaf = leaves[0]
    assert leaf.instance_name == "enclosure" or leaf.proto_name == "enclosure"
    want_bbox = (0.0, 0.0, 0.0, dx, dy, dz)
    assert _bbox_close(ocp.bbox(leaf.shape_mm_located), want_bbox, 1e-9)
    assert _rel_close(ocp.volume(leaf.shape_mm_located), _VOL_MM3, 1e-9)


def test_box_inch_write_matches_mm_geometry(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    from boxrad.geom import _ocp as ocp

    dx, dy, dz = _BOX_MM
    path_mm = tmp_path / "box_mm.step"
    path_in = tmp_path / "box_inch.step"
    box = ocp.make_box(dx, dy, dz, (0.0, 0.0, 0.0))
    ocp.write_named_step(path_mm, [("enclosure", box)], unit="MM", quiet=True)
    ocp.write_named_step(path_in, [("enclosure", box)], unit="INCH", quiet=True)
    leaf_in = ocp.read_leaves(path_in)[0]
    want_bbox = (0.0, 0.0, 0.0, dx, dy, dz)
    assert _bbox_close(ocp.bbox(leaf_in.shape_mm_located), want_bbox, 1e-9)
    assert _rel_close(ocp.volume(leaf_in.shape_mm_located), _VOL_MM3, 1e-9)
    unit_mm, _ = ocp.file_length_unit(path_mm)
    unit_in, _ = ocp.file_length_unit(path_in)
    assert unit_mm == "mm"
    assert unit_in == "inch"


def test_nested_assembly_translation(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    from boxrad.geom import _ocp as ocp

    dx, dy, dz = _BOX_MM
    path = tmp_path / "nested.step"
    box = ocp.make_box(dx, dy, dz, (0.0, 0.0, 0.0))
    trsf = ocp.make_translation(_TRANS)
    ocp.write_named_step(
        path, [("asm", [("enclosure", box, trsf)])], unit="MM", quiet=True
    )
    leaves = ocp.read_leaves(path)
    assert len(leaves) == 1
    leaf = leaves[0]
    tx, ty, tz = _TRANS
    want = (tx, ty, tz, tx + dx, ty + dy, tz + dz)
    assert _bbox_close(ocp.bbox(leaf.shape_mm_located), want, 1e-9)
    assert leaf.proto_name == "enclosure"


def test_tessellate_weld_box() -> None:
    pytest.importorskip("OCP")
    from boxrad.geom import _ocp as ocp

    dx, dy, dz = _BOX_MM
    box = ocp.make_box(dx, dy, dz, (0.0, 0.0, 0.0))
    defl = max(dx, dy, dz)
    V, F, _ = ocp.tessellate(box, defl, math.radians(90.0))
    assert F.shape[0] == 12
    welded = weld(V, F)
    assert welded.vertices.shape[0] == 8
    assert _edge_pairs(welded.faces)
    assert _rel_close(welded.volume, _VOL_MM3, 1e-12)


def test_import_boxrad_does_not_load_ocp() -> None:
    probe = (
        "import sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "import boxrad; "
        "assert 'OCP' not in sys.modules"
    )
    subprocess.check_call([sys.executable, "-c", probe])