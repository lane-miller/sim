"""Guardrails: optional extras must not pull forbidden or unused dependencies."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
DEFAULT_CONFIG = ROOT / "configs" / "default.json"

FORBIDDEN = {
    "gmsh",
    "pygmsh",
    "pymeshlab",
    "triangle",
    "meshpy",
    "pygalmesh",
    "tetgen",
    "cadquery",
}
NOT_USED = {"shapely", "trimesh", "vtk"}
BLOCKED = FORBIDDEN | NOT_USED

_REQ_NAME_RE = re.compile(r"^([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _dependency_name(requirement: str) -> str:
    req = requirement.strip().split(";")[0].strip()
    match = _REQ_NAME_RE.match(req)
    if not match:
        raise ValueError(f"could not parse dependency: {requirement!r}")
    return match.group(1).split("[", 1)[0]


def _iter_pyproject_requirements() -> list[tuple[str, str]]:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    project = data.get("project", {})
    out: list[tuple[str, str]] = []
    for req in project.get("dependencies", []):
        out.append(("base", req))
    for extra, reqs in (project.get("optional-dependencies") or {}).items():
        for req in reqs:
            out.append((extra, req))
    return out


def _assert_modules_absent(*, forbid_ocp: bool) -> None:
    for mod in list(sys.modules):
        root = _normalize_name(mod.split(".", 1)[0])
        if root in BLOCKED:
            pytest.fail(f"unexpected module loaded: {mod!r}")
    if forbid_ocp and "OCP" in sys.modules:
        pytest.fail("OCP must not be loaded on this code path")


def _run_forbid_ocp_subprocess(
    body: str, *, cwd: Path, forbid_ocp: bool = True
) -> None:
    ocp_tail = (
        """if "OCP" in sys.modules:
    print("OCP")
    raise SystemExit(1)
"""
        if forbid_ocp
        else ""
    )
    code = f"""import re
import sys

BLOCKED = {BLOCKED!r}

def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()

{body}

for mod in list(sys.modules):
    root = _normalize_name(mod.split(".", 1)[0])
    if root in BLOCKED:
        print(mod)
        raise SystemExit(1)
{ocp_tail}"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        pytest.fail(
            "forbid_ocp guard subprocess failed "
            f"(returncode={proc.returncode})\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )


def test_pyproject_extras_clean() -> None:
    for extra, req in _iter_pyproject_requirements():
        name = _normalize_name(_dependency_name(req))
        assert name not in BLOCKED, f"extra {extra!r} lists blocked dependency {req!r}"


def test_box_path_imports_clean(tmp_path: Path) -> None:
    out = tmp_path / "dry.h5"
    body = f"""import sys
from pathlib import Path

sys.path.insert(0, {str(ROOT)!r})

import boxrad  # noqa: F401
from boxrad.runner import run

summary = run(
    Path({str(DEFAULT_CONFIG)!r}),
    out_path=Path({str(out)!r}),
    dry_run=True,
    progress=False,
)
assert isinstance(summary, dict)
"""
    _run_forbid_ocp_subprocess(body, cwd=tmp_path)


def test_box_path_manifold3d_absent(tmp_path: Path) -> None:
    out = tmp_path / "dry.h5"
    body = f"""import sys
from pathlib import Path

sys.path.insert(0, {str(ROOT)!r})

import boxrad  # noqa: F401
from boxrad.runner import run

summary = run(
    Path({str(DEFAULT_CONFIG)!r}),
    out_path=Path({str(out)!r}),
    dry_run=True,
    progress=False,
)
assert isinstance(summary, dict)
assert "manifold3d" not in sys.modules, "manifold3d must not load on the box path"
"""
    _run_forbid_ocp_subprocess(body, cwd=tmp_path)


def test_parametric_path_imports_clean() -> None:
    pytest.importorskip("manifold3d")
    cfg_path = ROOT / "configs" / "showcase" / "s3p_c09_parametric.json"
    cfg_dir = cfg_path.parent
    body = f"""import sys
from pathlib import Path

sys.path.insert(0, {str(ROOT)!r})

from boxrad.config import Config
from boxrad.geom.geometry import build_geometry

cfg = Config.from_json(Path({str(cfg_path)!r}).read_text())
build_geometry(cfg, config_dir=Path({str(cfg_dir)!r}))
"""
    _run_forbid_ocp_subprocess(body, cwd=ROOT)


def test_geom_imports_clean(tmp_path: Path) -> None:
    pytest.importorskip("manifold3d")
    body = f"""import sys

sys.path.insert(0, {str(ROOT)!r})

import manifold3d  # noqa: F401
"""
    _run_forbid_ocp_subprocess(body, cwd=tmp_path)


def test_cad_imports_clean() -> None:
    pytest.importorskip("OCP")
    import OCP  # noqa: F401

    _assert_modules_absent(forbid_ocp=False)


def test_step_build_subprocess_imports_clean(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    from boxrad.validation import step_fixtures as fx

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    step_path = cfg_dir / "model.step"
    fx.c09_named(step_path)
    cfg_path = cfg_dir / "run.json"
    cfg_path.write_text(
        json.dumps(
            {
                "geometry": "step",
                "air": {"c": 343.0, "rho": 1.204},
                "band": {"f_min": 50.0, "f_max": 3000.0},
                "numerics": {"h_override": 0.005, "cells_across_radiator": 10},
                "output": {"path": ""},
                "radiator": {"shape": "rect", "dims": [0.08, 0.06]},
                "parts": [
                    {
                        "step": {
                            "file": "model.step",
                            "solid_parts": ["speaker"],
                        }
                    }
                ],
                "radiators": [{"name": "woofer", "part": "woofer_skin", "motion": "axial"}],
            }
        ),
        encoding="utf-8",
    )
    body = f"""import sys
import warnings
from pathlib import Path

sys.path.insert(0, {str(ROOT)!r})

from boxrad.config import Config
from boxrad.geom.geometry import build_geometry

cfg = Config.from_json(Path({str(cfg_path)!r}).read_text())
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    build_geometry(cfg, config_dir=Path({str(cfg_dir)!r}))
"""
    _run_forbid_ocp_subprocess(body, cwd=ROOT, forbid_ocp=False)


def test_read_step_subprocess_imports_clean(tmp_path: Path) -> None:
    pytest.importorskip("OCP")
    step_path = tmp_path / "c09.step"
    body = f"""import sys
from pathlib import Path

sys.path.insert(0, {str(ROOT)!r})

from boxrad.validation import step_fixtures as fx
from boxrad.geom.step_io import read_step

p = Path({str(step_path)!r})
fx.c09_box(p)
read_step(p, deflection_m=1e-4)
"""
    _run_forbid_ocp_subprocess(body, cwd=ROOT, forbid_ocp=False)


_GMSH_RE = re.compile(r"\bgmsh\b", re.IGNORECASE)
_FORBIDDEN_BEMPP_SHAPE_IMPORTS = ("bempp.shapes", "bempp_cl.api.shapes")
_SKIP_SCAN_DIR_NAMES = frozenset({".venv", "build", "__pycache__"})


def _iter_proj_python_sources() -> list[Path]:
    out: list[Path] = []
    for path in sorted(ROOT.rglob("*.py")):
        if any(part in _SKIP_SCAN_DIR_NAMES for part in path.parts):
            continue
        out.append(path)
    return out


def test_proj_boxed_piston_no_gmsh() -> None:
    """No gmsh or bempp-cl shape helpers under proj/boxed_piston (they spawn gmsh)."""
    self_path = Path(__file__).resolve()
    hits: list[str] = []
    for path in _iter_proj_python_sources():
        if path.resolve() == self_path:
            continue
        rel = path.relative_to(ROOT)
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if _GMSH_RE.search(line):
                hits.append(f"{rel}:{lineno}: {line.rstrip()}")
            for token in _FORBIDDEN_BEMPP_SHAPE_IMPORTS:
                if token in line:
                    hits.append(f"{rel}:{lineno}: {line.rstrip()}")
    if hits:
        pytest.fail(
            "forbidden gmsh / bempp shapes references in proj/boxed_piston:\n"
            + "\n".join(hits)
        )
    import boxrad  # noqa: F401
    from boxrad.post import bem_ref  # noqa: F401

    assert "gmsh" not in sys.modules