"""Second-order radiator pickup option, box/baffle path (step A6a-2a)."""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest

from boxrad.config import (
    Config,
    derive,
    resolve_pickup_order,
)
from boxrad.post.reference import z_baffled_circle
from boxrad.post.zrad import zrad_from_h5
from boxrad.runner import run

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
SHOWCASE = CONFIGS / "showcase"
_F64 = np.float64


def _load(path: Path) -> Config:
    return Config.from_json(path.read_text(encoding="utf-8"))


def _geometry(cfg: Config):
    from boxrad.source import BoxBoundary
    from boxrad.grid import Grid

    d = derive(cfg)
    grid = Grid(cfg, d)
    bound = BoxBoundary.from_grid(grid, d)
    S = float(bound.s_grid)
    a = math.sqrt(S / math.pi)
    return d, a


# --- resolution tests ---------------------------------------------------


def test_box_baffle_default_order_1() -> None:
    cfg_box = _load(CONFIGS / "c06_baffle.json")
    raw = json.loads(cfg_box.to_json())
    raw["geometry"] = "box"
    raw["box"] = {"W": 0.5, "H": 0.5, "D": 0.5}
    cfg_box = Config.from_dict(raw)
    v, s = resolve_pickup_order(cfg_box.numerics, cfg_box.geometry)
    assert (v, s) == (1, "default")

    cfg_baffle = _load(CONFIGS / "c06_baffle.json")
    v, s = resolve_pickup_order(cfg_baffle.numerics, cfg_baffle.geometry)
    assert (v, s) == (1, "default")


def test_parametric_default_order_2() -> None:
    cfg = _load(SHOWCASE / "c19_half_x.json")
    v, s = resolve_pickup_order(cfg.numerics, cfg.geometry)
    assert (v, s) == (2, "default")


def test_user_override_1_and_2_honored() -> None:
    raw = json.loads(_load(CONFIGS / "c06_baffle.json").to_json())
    raw["numerics"]["pickup_order"] = 1
    cfg1 = Config.from_dict(raw)
    v, s = resolve_pickup_order(cfg1.numerics, cfg1.geometry)
    assert (v, s) == (1, "user")

    raw["numerics"]["pickup_order"] = 2
    cfg2 = Config.from_dict(raw)
    v, s = resolve_pickup_order(cfg2.numerics, cfg2.geometry)
    assert (v, s) == (2, "user")


def test_pickup_order_invalid_raises() -> None:
    raw = json.loads(_load(CONFIGS / "c06_baffle.json").to_json())
    raw["numerics"]["pickup_order"] = 3
    with pytest.raises(ValueError):
        Config.from_dict(raw)


def test_box_to_json_unchanged_when_pickup_order_none() -> None:
    cfg = _load(CONFIGS / "c06_baffle.json")
    assert cfg.numerics.pickup_order is None
    assert "pickup_order" not in json.loads(cfg.to_json())["numerics"]


# --- physics test --------------------------------------------------------


@pytest.mark.slow
def test_second_order_pickup_reduces_error(tmp_path: Path) -> None:
    raw = json.loads(_load(CONFIGS / "c06_baffle.json").to_json())
    raw["band"]["f_max"] = 6000.0
    raw["numerics"]["ppw"] = 12.0
    raw["numerics"]["cfl_safety"] = 0.7

    raw1 = json.loads(json.dumps(raw))
    raw1["numerics"]["pickup_order"] = 1
    cfg1 = Config.from_dict(raw1)

    raw2 = json.loads(json.dumps(raw))
    raw2["numerics"]["pickup_order"] = 2
    cfg2 = Config.from_dict(raw2)

    d, a = _geometry(cfg1)
    c = cfg1.air.c
    h = float(d.h)
    dt = float(d.dt)

    out1 = tmp_path / "order1.h5"
    out2 = tmp_path / "order2.h5"
    run(cfg1, out_path=out1, progress=False)
    run(cfg2, out_path=out2, progress=False)

    with h5py.File(out1, "r") as f1:
        assert int(f1["meta"]["accuracy"].attrs["pickup_order_resolved"]) == 1
    with h5py.File(out2, "r") as f2:
        assert int(f2["meta"]["accuracy"].attrs["pickup_order_resolved"]) == 2

    freqs1, z1 = zrad_from_h5(out1, df_hz=2.0)
    freqs2, z2 = zrad_from_h5(out2, df_hz=2.0)

    kh_half_1 = math.pi * freqs1 * h / c
    kh_half_2 = math.pi * freqs2 * h / c
    mask1 = (kh_half_1 >= 0.20) & (kh_half_1 <= 0.262)
    mask2 = (kh_half_2 >= 0.20) & (kh_half_2 <= 0.262)
    assert np.any(mask1)
    assert np.any(mask2)

    ka1 = 2.0 * np.pi * freqs1 * a / c
    ka2 = 2.0 * np.pi * freqs2 * a / c
    z_ref1 = np.asarray(z_baffled_circle(ka1), dtype=np.complex128)
    z_ref2 = np.asarray(z_baffled_circle(ka2), dtype=np.complex128)

    err1 = np.abs(z1 - z_ref1)
    err2 = np.abs(z2 - z_ref2)
    max1 = float(np.max(err1[mask1]))
    max2 = float(np.max(err2[mask2]))

    print(f"order1 max|z-z_ref| = {max1!r}")
    print(f"order2 max|z-z_ref| = {max2!r}")

    # Report-only 1-D theory comparison at the window's low/high frequencies.
    freqs_win = freqs1[mask1]
    for f_edge in (float(np.min(freqs_win)), float(np.max(freqs_win))):
        w = 2.0 * math.pi * f_edge
        k = w / c
        theta = math.asin((h / (c * dt)) * math.sin(w * dt / 2.0))
        kap = k * h / 2.0
        e1 = abs(cmath.exp(-1j * theta) + 1j * kap - 1.0)
        e2 = abs(
            9.0 / 8.0 * cmath.exp(-1j * theta)
            - 1.0 / 8.0 * cmath.exp(-3j * theta)
            + 0.75j * kap
            - 1.0
        )
        idx1 = int(np.argmin(np.abs(freqs1 - f_edge)))
        idx2 = int(np.argmin(np.abs(freqs2 - f_edge)))
        print(
            f"f={f_edge!r}: theory e1={e1!r}, e2={e2!r}; "
            f"measured err1={float(err1[idx1])!r}, err2={float(err2[idx2])!r}"
        )
    print(f"max2/max1 = {max2 / max1!r}")

    assert max2 <= 0.5 * max1
