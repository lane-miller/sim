"""Step 14a: Result.config rewrites a relative STEP path to the absolute
path recorded in provenance, so geometry rebuilds from a saved .h5 do not
depend on the current working directory.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

h5py = pytest.importorskip("h5py")
pytest.importorskip("OCP")

from boxrad import Result
from boxrad.config import Config, derive
from boxrad.geom.geometry import build_geometry
from boxrad.geomconfig import StepPartSpec
from boxrad.runner import run
from boxrad.validation import step_fixtures as fx


def _step_cfg(step_file: str) -> dict[str, Any]:
    return {
        "geometry": "step",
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
        },
        "parts": [{"step": {"file": step_file, "solid_parts": ["speaker"]}}],
        "radiators": [{"name": "woofer", "part": "woofer_skin", "motion": "axial"}],
    }


def _run_to_h5(tmp_path: Path, step_name: str = "c09.step") -> tuple[Path, Path]:
    """Write a small STEP fixture, run a few FDTD steps, return (h5_path, step_path)."""
    fx.c09_named(tmp_path / step_name)
    cfg = Config.from_dict(_step_cfg(step_name), source_dir=tmp_path)

    n_steps = 4
    real_derive = derive

    def wrapped(c: Config):
        d = real_derive(c)
        d.n_steps = n_steps
        d.run_time_s = n_steps * d.dt
        return d

    import boxrad.runner as runner_mod

    orig = runner_mod.derive
    runner_mod.derive = wrapped
    try:
        h5_path = tmp_path / "out.h5"
        run(cfg, out_path=h5_path, progress=False)
    finally:
        runner_mod.derive = orig
    return h5_path, tmp_path / step_name


def test_config_rebuild_uses_absolute_provenance_path(tmp_path, monkeypatch) -> None:
    other_dir = tmp_path / "work"
    other_dir.mkdir()
    h5_path, step_path = _run_to_h5(tmp_path)

    monkeypatch.chdir(other_dir)
    with Result(h5_path) as result:
        cfg = result.config
        step_part = next(
            p for p in cfg.geometry_spec.parts if isinstance(p, StepPartSpec)
        )
        assert Path(step_part.file) == step_path.resolve()
        assert Path(step_part.file).is_absolute()

        geometry = build_geometry(cfg)
        assert geometry.solid.vertices.shape[0] > 0


def test_config_survives_missing_step_file(tmp_path, monkeypatch) -> None:
    h5_path, step_path = _run_to_h5(tmp_path)
    step_path.unlink()

    with Result(h5_path) as result:
        with pytest.warns(UserWarning, match=r"STEP file not found"):
            cfg = result.config
        assert str(step_path.resolve()) in str(
            next(p for p in cfg.geometry_spec.parts if isinstance(p, StepPartSpec)).file
        )
        assert cfg.air.rho == pytest.approx(1.204)

        with pytest.raises(FileNotFoundError, match=re.escape(str(step_path.resolve()))):
            build_geometry(cfg)


def test_config_warns_on_step_sha256_mismatch(tmp_path, monkeypatch) -> None:
    h5_path, step_path = _run_to_h5(tmp_path)
    step_path.write_bytes(b"not the original STEP bytes")

    with Result(h5_path) as result:
        with pytest.warns(UserWarning, match=r"sha256 mismatch"):
            cfg = result.config
        assert cfg.air.rho == pytest.approx(1.204)
