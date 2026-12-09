"""Step 14a: single-source version, stamped into result metadata."""

from __future__ import annotations

import tempfile
import tomllib
from pathlib import Path

import pytest

h5py = pytest.importorskip("h5py")

import boxrad
from boxrad.config import Band, Box, Config, Numerics, Output, Radiator, derive
from boxrad.runner import run  # noqa: E402

_PKG = Path(__file__).resolve().parents[1]


def test_version_is_030() -> None:
    assert boxrad.__version__ == "0.3.0"


def test_pyproject_version_matches() -> None:
    data = tomllib.loads((_PKG / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["version"] == boxrad.__version__


def _tiny_config() -> Config:
    return Config(
        box=Box(W=0.06, H=0.06, D=0.05),
        radiator=Radiator("circle", dims=[0.03], x_c=0.0, y_c=0.0),
        band=Band(f_min=20.0, f_max=4_000.0),
        numerics=Numerics(
            gap_cells=8,
            cpml_cells=8,
            ppw=8.0,
            cells_across_radiator=6,
            cell_budget=10**9,
            cfl_safety=0.99,
            n_transits=0.08,
        ),
        output=Output(path=""),
    )


def test_run_writes_boxrad_version(monkeypatch) -> None:
    n_steps = 12
    real_derive = derive

    def wrapped(cfg: Config):
        d = real_derive(cfg)
        d.n_steps = n_steps
        d.run_time_s = n_steps * d.dt
        return d

    monkeypatch.setattr("boxrad.runner.derive", wrapped)

    cfg = _tiny_config()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "out.h5"
        run(cfg, out_path=path, progress=False)
        with h5py.File(path, "r") as f:
            assert f["meta"].attrs["boxrad_version"] == "0.3.0"
