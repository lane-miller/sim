"""Second-order radiator pressure pickup: box/baffle (A6a-2a) and parametric/STEP (A6a-2b-i)."""

from __future__ import annotations

import cmath
import copy
import json
import math
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest

from boxrad.config import (
    Config,
    derive,
    resolve_pickup_order,
)
from boxrad.geom.geometry import build_geometry
from boxrad.geomop import _axis_aligned_normal
from boxrad.geomrec import GeomRecorder, _order2_neighbors
from boxrad.geomrun import prepare_geom_run
from boxrad.post.finalize import write_finalize_meta
from boxrad.post.reference import z_baffled_circle
from boxrad.post.zrad import zrad_from_h5
from boxrad.result import Result
from boxrad.runner import run
from boxrad.source import velocity_pulse_derivative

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

    with h5py.File(out2, "r") as f2:
        acc2 = f2["meta"]["accuracy"]
        assert list(acc2.attrs["pickup_order_per_radiator"]) == [2]
        assert int(acc2.attrs["pickup_order_resolved"]) == 2


# --- parametric/STEP order-2 pickup tests (A6a-2b-i) --------------------


def _s2_free_coarse(*, pickup_order: int | None = None, n_transits: float = 2.0) -> Config:
    raw = json.loads((SHOWCASE / "s2_bookshelf.json").read_text(encoding="utf-8"))
    raw.pop("environment", None)
    raw["numerics"]["h_override"] = 0.01
    raw["numerics"]["n_transits"] = n_transits
    if pickup_order is not None:
        raw["numerics"]["pickup_order"] = pickup_order
    return Config.from_dict(raw)


def test_geom_order2_exact_quadratic() -> None:
    cfg1 = _s2_free_coarse(pickup_order=1)
    cfg2 = _s2_free_coarse(pickup_order=2)

    run1 = prepare_geom_run(copy.deepcopy(cfg1), driven=0)
    run2 = prepare_geom_run(copy.deepcopy(cfg2), driven=0)

    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "r1.h5"
        p2 = Path(td) / "r2.h5"
        rec1 = GeomRecorder(cfg1, run1.derived, run1.gg, run1.geometry, run1.info, p1, driven=0)
        rec2 = GeomRecorder(cfg2, run2.derived, run2.gg, run2.geometry, run2.info, p2, driven=0)
        try:
            _check_order2_quadratic(rec1, rec2, run2, cfg2)
        finally:
            rec1._file.close()
            rec2._file.close()


def _check_order2_quadratic(rec1: GeomRecorder, rec2: GeomRecorder, run2, cfg2: Config) -> None:
    assert np.array_equal(rec2.pickup_order_per_radiator, np.full(rec2._n_radiators, 2))

    geom = build_geometry(cfg2)
    assert geom is not None
    for rd in geom.radiators:
        n_hat = rd.pose.R[:, 2].astype(_F64)
        n_hat = n_hat / max(float(np.linalg.norm(n_hat)), 1e-30)
        assert _axis_aligned_normal(n_hat) is not None

    h = float(run2.derived.h)
    rho = float(cfg2.air.rho)
    n = 5
    t_p = rec2._time_p_after_step(n)
    dvdt = velocity_pulse_derivative(t_p, rec2.sigma, rec2.t0)
    assert abs(dvdt) > 0.0

    a = 1.0
    b = 0.4 / h**2
    nx, ny, nz = run2.gg.nx, run2.gg.ny, run2.gg.nz
    p_flat = np.zeros(nx * ny * nz, dtype=_F64)

    for ir in range(rec2._n_radiators):
        cells = rec2._all_p_idx[ir]
        nb = rec2._all_p_idx2[ir]
        w_c = rec2._all_w[ir]
        assert nb is not None
        for q in range(cells.shape[0]):
            g_q = -rho * float(w_c[q]) * dvdt if ir == 0 else 0.0
            own = int(cells[q])
            neigh = int(nb[q])
            p_flat[own] = a + g_q * (h / 2.0) + b * (h / 2.0) ** 2
            p_flat[neigh] = a + g_q * (1.5 * h) + b * (1.5 * h) ** 2

    errs_order2 = []
    errs_order1 = []
    for ir in range(rec2._n_radiators):
        p_avg2 = rec2._radiator_p_avg_one(p_flat, n, ir)
        p_avg1 = rec1._radiator_p_avg_one(p_flat, n, ir)
        errs_order2.append(abs(p_avg2 - a))
        errs_order1.append(abs(p_avg1 - (a + b * h**2 / 4.0)))

    print("pickup_order_per_radiator:", rec2.pickup_order_per_radiator.tolist())
    print("order-2 p_avg errors:", errs_order2)
    print("order-1 p_avg errors:", errs_order1)

    for e in errs_order2:
        assert e <= 1e-9
    for e in errs_order1:
        assert e <= 1e-9


def test_order2_neighbors_fallback() -> None:
    cfg = _s2_free_coarse(pickup_order=2)
    run = prepare_geom_run(copy.deepcopy(cfg), driven=0)
    fractions = run.info["fractions"]
    beta_tilde = run.info["beta_tilde"]
    gg = run.gg
    h = float(run.derived.h)

    geom = build_geometry(cfg)
    assert geom is not None
    ir = 0
    rd = geom.radiators[ir]
    n_hat = rd.pose.R[:, 2].astype(_F64)
    n_hat = n_hat / max(float(np.linalg.norm(n_hat)), 1e-30)
    cells = fractions.radiator_cell[ir]
    areas = fractions.radiator_a[ir].astype(_F64)
    centroids = fractions.radiator_centroid[ir].astype(_F64)
    w_c = areas / (h * h)
    d_c = np.empty(cells.shape[0], dtype=_F64)
    for q, flat in enumerate(cells):
        ny, nz = gg.ny, gg.nz
        i = int(flat) // (ny * nz)
        rem = int(flat) % (ny * nz)
        j = rem // nz
        k = rem % nz
        xc = gg.x0.astype(_F64) + (np.array([i, j, k], dtype=_F64) + 0.5) * h
        d_c[q] = float(np.dot(xc - centroids[q], n_hat))

    ok, reason, nb = _order2_neighbors(cells, w_c, d_c, n_hat, h, gg, beta_tilde, fractions)
    assert ok
    assert reason == ""
    assert nb is not None

    beta_bad = np.array(beta_tilde, copy=True)
    first_flat = int(cells[0])
    ny, nz = gg.ny, gg.nz
    i = first_flat // (ny * nz)
    rem = first_flat % (ny * nz)
    j = rem // nz
    k = rem % nz
    axis, s = _axis_aligned_normal(n_hat)
    sgn = int(round(s))
    ii, jj, kk = i, j, k
    if axis == 0:
        ii += sgn
    elif axis == 1:
        jj += sgn
    else:
        kk += sgn
    beta_bad[ii, jj, kk] = 0.5
    ok_bad, reason_bad, nb_bad = _order2_neighbors(cells, w_c, d_c, n_hat, h, gg, beta_bad, fractions)
    assert not ok_bad
    assert reason_bad == "neighbor"
    assert nb_bad is None

    tilt = np.array([np.sin(np.deg2rad(10.0)), np.cos(np.deg2rad(10.0)), 0.0], dtype=_F64)
    tilt = tilt / np.linalg.norm(tilt)
    ok_tilt, reason_tilt, nb_tilt = _order2_neighbors(cells, w_c, d_c, tilt, h, gg, beta_tilde, fractions)
    assert not ok_tilt
    assert reason_tilt == "nonfast"
    assert nb_tilt is None


# --- A6a-2b-ii: finalize-meta per-radiator pickup order ------------------


def test_finalize_meta_pickup_override(tmp_path: Path) -> None:
    cfg = _s2_free_coarse(pickup_order=2)
    run_info = prepare_geom_run(copy.deepcopy(cfg), driven=0)
    derived = run_info.derived

    def _write(h5_path: Path, **kwargs):
        with h5py.File(h5_path, "w") as f:
            f.require_group("meta")
            write_finalize_meta(
                f,
                cfg,
                derived,
                tail_db=-60.0,
                f_log=np.array([100.0, 200.0]),
                z_log=np.zeros(2, dtype=complex),
                **kwargs,
            )
        with h5py.File(h5_path, "r") as f:
            return dict(f["meta/accuracy"].attrs)

    p1 = tmp_path / "default.h5"
    acc_default = _write(p1)
    assert int(acc_default["pickup_order_resolved"]) == derived.pickup_order_resolved
    assert str(acc_default["pickup_order_source"]) == derived.pickup_order_source
    assert np.array_equal(
        acc_default["pickup_order_per_radiator"], [derived.pickup_order_resolved]
    )

    p2 = tmp_path / "override1.h5"
    acc_override1 = _write(
        p2,
        pickup_order_per_radiator=[2, 1],
        pickup_order_source="fallback_neighbor",
    )
    assert int(acc_override1["pickup_order_resolved"]) == 1
    assert str(acc_override1["pickup_order_source"]) == "fallback_neighbor"
    assert np.array_equal(acc_override1["pickup_order_per_radiator"], [2, 1])

    p3 = tmp_path / "override2.h5"
    acc_override2 = _write(
        p3,
        pickup_order_per_radiator=[1],
        pickup_order_source="fallback_cpml",
    )
    assert int(acc_override2["pickup_order_resolved"]) == 1
    assert str(acc_override2["pickup_order_source"]) == "fallback_cpml"


def test_geom_meta_effective_order_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    t0 = time.monotonic()

    cfg = _s2_free_coarse(pickup_order=None)

    out1 = tmp_path / "run1.h5"
    run(cfg, out_path=out1, progress=False)
    r1 = Result(out1)
    acc1 = r1.accuracy
    assert acc1["pickup_order_per_radiator"] == [2, 2]
    assert acc1["pickup_order_resolved"] == 2
    assert acc1["pickup_order_source"] == "default"

    import boxrad.geomrec as geomrec_mod

    real_order2_neighbors = geomrec_mod._order2_neighbors
    call_counter = {"n": 0}

    def _patched(*args, **kwargs):
        call_counter["n"] += 1
        if call_counter["n"] == 2:
            return False, "neighbor", None
        return real_order2_neighbors(*args, **kwargs)

    monkeypatch.setattr(geomrec_mod, "_order2_neighbors", _patched)

    cfg2 = _s2_free_coarse(pickup_order=None)
    out2 = tmp_path / "run2.h5"
    with pytest.warns(UserWarning, match="neighbor"):
        run(cfg2, out_path=out2, progress=False)
    r2 = Result(out2)
    acc2 = r2.accuracy
    assert acc2["pickup_order_per_radiator"] == [2, 1]
    assert acc2["pickup_order_resolved"] == 1
    assert acc2["pickup_order_source"] == "fallback_neighbor"

    print(f"test_geom_meta_effective_order_e2e wall time: {time.monotonic() - t0:.2f} s")
