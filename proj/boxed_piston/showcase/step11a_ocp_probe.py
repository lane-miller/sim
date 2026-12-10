#!/usr/bin/env python3
"""Step 11a1: verify cadquery-ocp API surface (PASS/FAIL lines)."""

from __future__ import annotations

import importlib.metadata
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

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


_CARTESIAN_POINT_RE = re.compile(
    r"CARTESIAN_POINT\s*\(\s*'[^']*'\s*,\s*\(([^)]+)\)\s*\)",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def raw_max_coord(path: Path) -> float:
    text = path.read_text(encoding="utf-8", errors="replace")
    mx = 0.0
    for m in _CARTESIAN_POINT_RE.finditer(text):
        for s in _NUM_RE.findall(m.group(1)):
            mx = max(mx, abs(float(s)))
    return mx


def _edge_pairs(faces) -> bool:
    import numpy as np

    pending: dict[tuple[int, int], bool] = {}
    f = np.asarray(faces, dtype=np.int64)
    for row in f:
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


def _run_step(
    n: int,
    title: str,
    fn: Callable[[], None],
    *,
    deps_ok: bool,
    failed: list[bool],
) -> bool:
    if not deps_ok:
        print(f"SKIP: {n} {title}")
        return False
    try:
        fn()
        print(f"PASS: {n} {title}")
        return True
    except Exception as exc:
        print(f"FAIL: {n} {title}: {type(exc).__name__}: {exc}")
        failed.append(True)
        return False


def main() -> int:
    failed: list[bool] = []
    ocp = None
    state: dict = {}

    def step1() -> None:
        try:
            cq_ver = importlib.metadata.version("cadquery-ocp-novtk")
        except importlib.metadata.PackageNotFoundError:
            cq_ver = "not installed"
        py_ver = sys.version.split()[0]
        try:
            from OCP.Standard import Standard_Version

            occt_ver = Standard_Version()
        except Exception:
            occt_ver = "unavailable"
        print(f"  versions: cadquery-ocp-novtk={cq_ver}, OCCT={occt_ver}, Python={py_ver}")

    ok1 = _run_step(1, "versions", step1, deps_ok=True, failed=failed)

    def step2() -> None:
        nonlocal ocp
        from boxrad.geom import _ocp as ocp_mod

        ocp = ocp_mod
        dx, dy, dz = _BOX_MM
        want_bbox = (0.0, 0.0, 0.0, dx, dy, dz)
        td_path = Path(state["td"])
        path_mm = td_path / "box_mm.step"
        box = ocp.make_box(dx, dy, dz, (0.0, 0.0, 0.0))
        ocp.write_named_step(path_mm, [("enclosure", box)], unit="MM")
        leaves = ocp.read_leaves(path_mm)
        if len(leaves) != 1:
            raise AssertionError(f"expected 1 leaf, got {len(leaves)}")
        leaf = leaves[0]
        if leaf.instance_name != "enclosure" and leaf.proto_name != "enclosure":
            raise AssertionError(
                f"unexpected names {leaf.instance_name!r}/{leaf.proto_name!r}"
            )
        if not _bbox_close(ocp.bbox(leaf.shape_mm_located), want_bbox, 1e-9):
            raise AssertionError(f"bbox mismatch: {ocp.bbox(leaf.shape_mm_located)}")
        if not _rel_close(ocp.volume(leaf.shape_mm_located), _VOL_MM3, 1e-9):
            raise AssertionError(f"volume mismatch: {ocp.volume(leaf.shape_mm_located)}")
        state.update(box=box, path_mm=path_mm, want_bbox=want_bbox, dx=dx, dy=dy, dz=dz)

    with tempfile.TemporaryDirectory() as td:
        state["td"] = td
        ok2 = _run_step(2, "box mm write/read", step2, deps_ok=ok1, failed=failed)

        def step3() -> None:
            assert ocp is not None
            path_mm = state["path_mm"]
            box = state["box"]
            want_bbox = state["want_bbox"]
            td_path = Path(state["td"])
            path_inch = td_path / "box_inch.step"
            ocp.write_named_step(path_inch, [("enclosure", box)], unit="INCH")
            leaf_in = ocp.read_leaves(path_inch)[0]
            if not _bbox_close(ocp.bbox(leaf_in.shape_mm_located), want_bbox, 1e-9):
                raise AssertionError("inch read bbox mismatch")
            if not _rel_close(ocp.volume(leaf_in.shape_mm_located), _VOL_MM3, 1e-9):
                raise AssertionError("inch read volume mismatch")
            unit_mm, meth_mm = ocp.file_length_unit(path_mm)
            unit_in, meth_in = ocp.file_length_unit(path_inch)
            if unit_mm != "mm":
                raise AssertionError(f"expected unit mm, got {unit_mm!r} ({meth_mm})")
            if unit_in != "inch":
                raise AssertionError(f"expected unit inch, got {unit_in!r} ({meth_in})")
            raw_mm = raw_max_coord(path_mm)
            raw_in = raw_max_coord(path_inch)
            print(f"  file_length_unit mm: {unit_mm!r} ({meth_mm})")
            print(f"  file_length_unit inch: {unit_in!r} ({meth_in})")
            print(f"  raw_max_coord mm: {raw_mm}")
            print(f"  raw_max_coord inch: {raw_in}")
            if abs(raw_mm - 300.0) > 1e-6:
                raise AssertionError(f"raw_max_coord mm expected 300, got {raw_mm}")
            want_in = 300.0 / 25.4
            if abs(raw_in - want_in) > 1e-6:
                raise AssertionError(f"raw_max_coord inch expected {want_in}, got {raw_in}")

        ok3 = _run_step(
            3,
            "inch round-trip mm geometry",
            step3,
            deps_ok=ok2,
            failed=failed,
        )

        def step4() -> None:
            assert ocp is not None
            box = state["box"]
            dx, dy, dz = state["dx"], state["dy"], state["dz"]
            td_path = Path(state["td"])
            trsf = ocp.make_translation(_TRANS)
            ocp.write_named_step(
                td_path / "nested.step",
                [("asm", [("enclosure", box, trsf)])],
                unit="MM",
            )
            leaves = ocp.read_leaves(td_path / "nested.step")
            if len(leaves) != 1:
                raise AssertionError(f"expected 1 leaf, got {len(leaves)}")
            print(f"  nested leaf count: {len(leaves)}")
            for lf in leaves:
                print(
                    f"  nested leaf: instance={lf.instance_name!r} "
                    f"proto={lf.proto_name!r}"
                )
            leaf = leaves[0]
            tx, ty, tz = _TRANS
            want = (tx, ty, tz, tx + dx, ty + dy, tz + dz)
            if not _bbox_close(ocp.bbox(leaf.shape_mm_located), want, 1e-9):
                raise AssertionError(f"nested bbox {ocp.bbox(leaf.shape_mm_located)}")

        ok4 = _run_step(
            4,
            "nested assembly location",
            step4,
            deps_ok=ok2,
            failed=failed,
        )

        def step5() -> None:
            assert ocp is not None
            box = state["box"]
            dx, dy, dz = _BOX_MM
            defl = max(dx, dy, dz)
            ang = math.radians(90.0)
            V, F, _ = ocp.tessellate(box, defl, ang)
            from boxrad.geom.mesh import weld

            welded = weld(V, F)
            if F.shape[0] != 12:
                raise AssertionError(f"expected 12 triangles, got {F.shape[0]}")
            if welded.vertices.shape[0] != 8:
                raise AssertionError(f"expected 8 vertices, got {welded.vertices.shape[0]}")
            if not _edge_pairs(welded.faces):
                raise AssertionError("directed edges not paired")
            if not _rel_close(welded.volume, _VOL_MM3, 1e-12):
                raise AssertionError(f"mesh volume {welded.volume}")

        _run_step(
            5,
            "tessellate + weld",
            step5,
            deps_ok=ok2,
            failed=failed,
        )

    def step6() -> None:
        probe = (
            "import sys; "
            f"sys.path.insert(0, {str(_PKG)!r}); "
            "import boxrad; "
            "assert 'OCP' not in sys.modules"
        )
        subprocess.check_call([sys.executable, "-c", probe], cwd=_PKG)

    _run_step(6, "import boxrad without OCP", step6, deps_ok=True, failed=failed)

    n_fail = len(failed)
    print(f"done: {n_fail} failure(s)")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())