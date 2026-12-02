#!/usr/bin/env python3
"""Step 13b gate C13b: spherical cap — FDTD/BEM vs analytic series."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

_PKG = Path(__file__).resolve().parents[1]
_OUT = Path(__file__).resolve().parent / "out"
_BEM_CACHE = _OUT / "bem_cache"
_DEFAULT_H_MM = 5.0

sys.path.insert(0, str(_PKG))

from boxrad import Result  # noqa: E402
from boxrad.config import Config  # noqa: E402
from boxrad.geomrun import dry_run_geom, prepare_geom_run  # noqa: E402
from boxrad.post.bem_ref import (  # noqa: E402
    BemMeshData,
    NeumannBmResult,
    bem_geometry,
    bem_radiator_s_eff,
    h_target_from_frequency,
    load_c09_bem_cache,
    memory_estimate,
    time_estimate_s,
    mesh_from_geometry,
    neumann_bm_from_p1,
    save_c09_bem_cache,
    solve,
    zrad_weighted,
)
from boxrad.runner import keep_awake, run  # noqa: E402
from boxrad.validation import step_fixtures as fx  # noqa: E402
from boxrad.validation.analytic import sphere_cap_field, sphere_cap_z  # noqa: E402

_F64 = np.float64
_C128 = np.complex128
_A = fx._SPHERE_CAP_A_M
_THETA0 = fx._SPHERE_CAP_THETA0_RAD
_R_FAR = 2.0
_BEM_FREQS = (500.0, 1000.0, 3000.0)
_BEM_EPW = 8
_BEM_H_MAX = 0.020
_BEM_H_RAD = 0.005
_BEM_TOL_M = 2.5e-4
_BEM_ANGULAR_DEG = 10.0
_STUDY_F_HZ = 500.0
_GATE_Z_FDTD = 0.01
_GATE_Z_BEM = 0.01
_GATE_Z_BEM_REPORT = 0.005
_GATE_FIELD_FDTD_DB = 0.2
_GATE_FIELD_BEM_DB = 0.1
_GATE_FIELD_DEG = 1.0
_DIR_DEG = (0.0, 45.0, 90.0, 135.0, 180.0)
_BEM_MESH_CACHE_VER = 1


def _h_mm_tag(h_mm: float) -> str:
    """Filename token for grid spacing (5.0 → ``h5p0``, 2.5 → ``h2p5``)."""
    h_mm = float(h_mm)
    whole = int(round(h_mm))
    frac = h_mm - whole
    if abs(frac) < 1e-9:
        return f"h{whole}p0"
    frac_d = int(round(frac * 10.0))
    return f"h{whole}p{frac_d}"


def _artifact_paths(h_mm: float) -> tuple[Path, Path, Path]:
    tag = _h_mm_tag(h_mm)
    stem = f"c13b_{tag}"
    return _OUT / f"{stem}.h5", _OUT / f"{stem}.npz", _OUT / f"{stem}.png"


def _caffeinate() -> subprocess.Popen | None:
    try:
        return subprocess.Popen(["caffeinate", "-dimsu"])
    except OSError:
        return None


def _mu_cap_area(a: float, theta0: float) -> float:
    return 2.0 * math.pi * a * a * (1.0 - math.cos(theta0))


def _build_cfg(
    step_path: Path,
    *,
    h_m: float,
    h5_path: Path,
    test_motion: str = "uniform_normal",
) -> Config:
    return Config.from_dict(
        {
            "geometry": "step",
            "air": {"c": 343.0, "rho": 1.204},
            "band": {"f_min": 100.0, "f_max": 3000.0},
            "numerics": {
                "h_override": h_m,
                "gap_cells": 24,
                "cpml_cells": 16,
                "n_transits": 14.0,
                "test_motion": test_motion,
            },
            "output": {"path": str(h5_path)},
            "radiator": {"shape": "circle", "dims": [2.0 * _A]},
            "parts": [{"step": {"file": step_path.name, "solid_parts": ["sphere"]}}],
            "radiators": [{"name": "cap", "part": "cap", "axis": [0.0, 0.0, 1.0]}],
        },
        source_dir=step_path.parent,
    )


def _config_dict_for_compare(cfg: Config) -> dict[str, Any]:
    d = cfg.to_dict()
    out = d.get("output")
    if isinstance(out, dict):
        out = dict(out)
        out.pop("path", None)
        d["output"] = out
    return d


def _h5_config_matches(h5: Path, cfg: Config) -> bool:
    if not h5.is_file():
        return False
    try:
        with Result(h5) as r:
            stored = _config_dict_for_compare(r.config)
        return stored == _config_dict_for_compare(cfg)
    except OSError:
        return False


def _wrap_phase_deg(ph: np.ndarray | float) -> np.ndarray | float:
    if np.isscalar(ph):
        p = float(ph)
        while p > 180.0:
            p -= 360.0
        while p < -180.0:
            p += 360.0
        return p
    out = np.asarray(ph, dtype=_F64).copy()
    out = np.where(out > 180.0, out - 360.0, out)
    out = np.where(out < -180.0, out + 360.0, out)
    return out


def _field_errors(p_ref: np.ndarray, p_cmp: np.ndarray) -> tuple[float, float]:
    """Max |dB| and |deg| over aligned complex arrays (no ``complex()`` on arrays)."""
    ref = np.asarray(p_ref, dtype=_C128)
    cmp = np.asarray(p_cmp, dtype=_C128)
    if ref.shape != cmp.shape:
        raise ValueError(f"field shape mismatch {ref.shape} vs {cmp.shape}")
    big = np.abs(ref) >= 1e-30
    if not np.any(big):
        return 0.0, 0.0
    ratio = cmp[big] / ref[big]
    edb = np.abs(20.0 * np.log10(np.abs(ratio)))
    eph = np.abs(_wrap_phase_deg(np.rad2deg(np.angle(ratio))))
    return float(np.max(edb)), float(np.max(eph))


def _gate_table(title: str, rows: list[tuple[str, str, str | None]]) -> None:
    print(f"\n{title}")
    for label, status, reason in rows:
        print(f"  {label:<40} {status}")
        if status == "CHECK" and reason:
            print(f"    reason: {reason}")


def _gate_row(label: str, value: float, limit: float, *, higher_is_bad: bool = True) -> tuple[str, str, str | None]:
    if higher_is_bad:
        ok = value <= limit
        reason = None if ok else f"{value:.4g} exceeds limit {limit:.4g}"
    else:
        ok = value >= limit
        reason = None if ok else f"{value:.4g} below limit {limit:.4g}"
    return label, "PASS" if ok else "CHECK", reason


def _print_result_frequency_api() -> None:
    print(
        "\nResult frequency API: z(f=None) reads HDF5 results/zrad and returns "
        "(attrs['f'], z) — the stored log-spaced finalize grid (100 points/decade). "
        "z(f) and field(points, f) take arbitrary f inside band and evaluate exact "
        "discrete spectra (no nearest-bin interpolation)."
    )


def _mask_fdtd_band(f_hz: np.ndarray) -> np.ndarray:
    return (f_hz >= 100.0) & (f_hz <= 3000.0)


def _resolve_fdtd_f(r: Result, f_req: float) -> tuple[float, str]:
    """Pick frequency for FDTD field/z: arbitrary-f DFT in band, else nearest stored bin."""
    f_req = float(f_req)
    f_min, f_max = r.band
    if f_min <= f_req <= f_max:
        return f_req, "exact DFT"
    f_stored, _ = r.z()
    j = int(np.argmin(np.abs(f_stored - f_req)))
    f_use = float(f_stored[j])
    return f_use, f"nearest zrad bin {f_use:.6g} Hz"


def _p_mag_db_phase_deg(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p, dtype=_C128).ravel()
    mag = np.abs(p)
    mag = np.maximum(mag, 1e-300)
    return (20.0 * np.log10(mag)).astype(_F64), np.rad2deg(np.angle(p)).astype(_F64)


def _print_field_table(
    f_hz: float,
    thetas_deg: np.ndarray,
    *,
    p_an: np.ndarray,
    p_fd: np.ndarray | None,
    p_bm: np.ndarray | None,
    fdtd_f_used: float | None,
    fdtd_f_note: str | None,
) -> None:
    print(f"\nfield comparison  f_nom={f_hz:g} Hz", end="")
    if fdtd_f_used is not None and fdtd_f_note:
        print(f"  FDTD f_used={fdtd_f_used:.6g} Hz ({fdtd_f_note})", end="")
    print()
    print(
        f"  {'θ_deg':>7}  {'|p|_an dB':>10}  {'∠_an °':>8}  "
        f"{'|p|_fd dB':>10}  {'∠_fd °':>8}  {'e_db_fd':>8}  {'e_°_fd':>7}  "
        f"{'|p|_bm dB':>10}  {'∠_bm °':>8}  {'e_db_bm':>8}  {'e_°_bm':>7}"
    )
    db_an, ph_an = _p_mag_db_phase_deg(p_an)
    db_fd = ph_fd = None
    if p_fd is not None:
        db_fd, ph_fd = _p_mag_db_phase_deg(p_fd)
    db_bm = ph_bm = None
    if p_bm is not None:
        db_bm, ph_bm = _p_mag_db_phase_deg(p_bm)
    for i, deg in enumerate(thetas_deg):
        fd_db_s = fd_ph_s = edb_fd_s = eph_fd_s = "—"
        if db_fd is not None and ph_fd is not None and p_fd is not None:
            edb, eph = _field_errors(np.asarray([p_an[i]]), np.asarray([p_fd[i]]))
            fd_db_s = f"{db_fd[i]:.3f}"
            fd_ph_s = f"{ph_fd[i]:.2f}"
            edb_fd_s = f"{edb:.3f}"
            eph_fd_s = f"{eph:.2f}"
        bm_db_s = bm_ph_s = edb_bm_s = eph_bm_s = "—"
        if db_bm is not None and ph_bm is not None and p_bm is not None:
            edb, eph = _field_errors(np.asarray([p_an[i]]), np.asarray([p_bm[i]]))
            bm_db_s = f"{db_bm[i]:.3f}"
            bm_ph_s = f"{ph_bm[i]:.2f}"
            edb_bm_s = f"{edb:.3f}"
            eph_bm_s = f"{eph:.2f}"
        print(
            f"  {float(deg):7.1f}  {db_an[i]:10.3f}  {ph_an[i]:8.2f}  "
            f"{fd_db_s:>10}  {fd_ph_s:>8}  {edb_fd_s:>8}  {eph_fd_s:>7}  "
            f"{bm_db_s:>10}  {bm_ph_s:>8}  {edb_bm_s:>8}  {eph_bm_s:>7}"
        )


def _bem_mesh_max_edge(bem: BemMeshData) -> float:
    v = np.asarray(bem.vertices, dtype=_F64)
    t = np.asarray(bem.triangles, dtype=np.int64)
    v0 = v[t[:, 0]]
    v1 = v[t[:, 1]]
    v2 = v[t[:, 2]]
    e01 = np.linalg.norm(v1 - v0, axis=-1)
    e12 = np.linalg.norm(v2 - v1, axis=-1)
    e20 = np.linalg.norm(v0 - v2, axis=-1)
    return float(np.max(np.maximum(np.maximum(e01, e12), e20)))


def _bem_mesh_sha(bem: BemMeshData) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(bem.vertices, dtype=_F64).tobytes())
    h.update(np.asarray(bem.triangles, dtype=np.int64).tobytes())
    h.update(np.asarray(bem.w_t, dtype=_F64).tobytes())
    h.update(np.asarray(bem.radiator_id, dtype=np.int32).tobytes())
    h.update(str(_BEM_MESH_CACHE_VER).encode())
    return h.hexdigest()


def _c13b_bem_cache_path(
    mesh_sha: str,
    f_hz: float,
    *,
    h_rad: float = _BEM_H_RAD,
    bem_tol_m: float = _BEM_TOL_M,
    bem_angular_deg: float = _BEM_ANGULAR_DEG,
) -> Path:
    payload = {
        "case": "c13b",
        "mesh_sha": mesh_sha,
        "f_hz": round(float(f_hz), 8),
        "epw": _BEM_EPW,
        "h_rad": float(h_rad),
        "h_max": _BEM_H_MAX,
        "bem_tol_m": float(bem_tol_m),
        "bem_angular_deg": float(bem_angular_deg),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]
    return _BEM_CACHE / f"c13b_{digest}.npz"


def _bem_variant_geom(
    cfg: Config,
    *,
    bem_tol_m: float = _BEM_TOL_M,
    bem_angular_deg: float = _BEM_ANGULAR_DEG,
) -> Any:
    return bem_geometry(cfg, bem_tol_m=bem_tol_m, bem_angular_deg=bem_angular_deg)


def _run_bem_frequency(
    cfg: Config,
    f_hz: float,
    *,
    rho: float,
    c: float,
    a_exact: float,
    h_rad: float,
    bem_tol_m: float,
    bem_angular_deg: float,
    max_gb: float,
    geom_bem: Any | None = None,
) -> tuple[complex, NeumannBmResult, dict[str, Any]] | None:
    """Solve or load one BEM frequency; return None if over memory budget."""
    if geom_bem is None:
        geom_bem = _bem_variant_geom(cfg, bem_tol_m=bem_tol_m, bem_angular_deg=bem_angular_deg)
    h_target = h_target_from_frequency(f_hz, c, epw=_BEM_EPW, h_max=_BEM_H_MAX)
    bem = mesh_from_geometry(
        geom_bem, f_hz, epw=_BEM_EPW, h_max=_BEM_H_MAX, h_rad=h_rad
    )
    gb = memory_estimate(bem) / 1e9
    meta: dict[str, Any] = {
        "n_tri": bem.n_tri,
        "n_dof": bem.n_dof,
        "gb": gb,
        "assemble_s": float("nan"),
        "s_ratio": float("nan"),
        "ez": float("nan"),
        "from_cache": False,
    }
    if gb > max_gb:
        print(
            f"CHECK: skip BEM f={f_hz:g} Hz h_rad={h_rad * 1e3:.4g} mm "
            f"tol={bem_tol_m:.2g} m ({gb:.2f} GB > {max_gb} GB)"
        )
        return None
    mesh_sha = _bem_mesh_sha(bem)
    path = _c13b_bem_cache_path(
        mesh_sha,
        f_hz,
        h_rad=h_rad,
        bem_tol_m=bem_tol_m,
        bem_angular_deg=bem_angular_deg,
    )
    sol: NeumannBmResult | None = None
    z_b: complex | None = None
    if path.is_file():
        try:
            cached = load_c09_bem_cache(path)
            p1_cache = cached.get("p1_coefficients")
            if p1_cache is not None:
                z_raw = cached.get("z_rad")
                if z_raw is None:
                    raise ValueError("BEM cache missing z_rad")
                z_b = complex(z_raw)
                sol = neumann_bm_from_p1(
                    bem,
                    f_hz,
                    rho=rho,
                    c=c,
                    p1_coefficients=p1_cache,
                    vn_P0=1.0,
                )
                meta["from_cache"] = True
                meta["assemble_s"] = 0.0
                meta["n_dof"] = int(cached["n_dof"])
        except (ValueError, KeyError, TypeError, OSError):
            sol = None
            z_b = None

    if sol is None:
        sol = solve(bem, f_hz, rho=rho, c=c, vn_P0=1.0)
        stats = sol.stats
        assert stats is not None
        meta["assemble_s"] = float(stats.assemble_s)
        meta["n_dof"] = int(stats.n_dofs)
        print(
            f"BEM f={f_hz:g} Hz  n_dof={stats.n_dofs}  "
            f"assemble={stats.assemble_s:.2f}s  solve={stats.solve_s:.2f}s"
        )
        z_b = zrad_weighted(bem, sol)
        p1 = np.asarray(sol.p_gf.coefficients, dtype=_C128).ravel()
        save_c09_bem_cache(
            path,
            f_hz=float(f_hz),
            epw=_BEM_EPW,
            h_m=h_target,
            n_dof=stats.n_dofs,
            p1_coefficients=p1,
            z_rad=z_b,
            post_complete=False,
        )
    else:
        print(f"BEM f={f_hz:g} Hz  cache hit  n_dof={meta['n_dof']}")
    assert z_b is not None

    s_bem = bem_radiator_s_eff(bem)
    meta["s_ratio"] = s_bem / a_exact
    ka = 2.0 * math.pi * f_hz / c * _A
    z_an = sphere_cap_z(ka, _THETA0)
    meta["ez"] = abs(z_b - z_an) / abs(z_an)
    print(f"S_BEM / S_exact = {meta['s_ratio']:.6g}")
    return z_b, sol, meta


def _print_bem_study(
    rows: list[tuple[str, dict[str, Any]]],
) -> None:
    print(f"\n--bem-study at {_STUDY_F_HZ:g} Hz")
    print(
        f"  {'var':<4}  {'n_tri':>8}  {'n_dof':>8}  {'GB_est':>8}  "
        f"{'asm_s':>8}  {'S/S_ex':>10}  {'e_z':>10}  note"
    )
    for tag, m in rows:
        asm = m.get("assemble_s", float("nan"))
        asm_s = f"{asm:.2f}" if math.isfinite(asm) else "—"
        note = "cache" if m.get("from_cache") else "solve"
        print(
            f"  {tag:<4}  {m['n_tri']:8d}  {m['n_dof']:8d}  {m['gb']:8.3f}  "
            f"{asm_s:>8}  {m['s_ratio']:10.6g}  {m['ez']:10.4g}  {note}"
        )


def _save_c13b_npz(
    path: Path,
    *,
    freqs_fd: np.ndarray,
    z_fd: np.ndarray,
    freqs_bem: np.ndarray,
    z_bm: np.ndarray,
    scalars: dict[str, float],
) -> None:
    arrays: dict[str, np.ndarray] = {k: np.asarray(v) for k, v in scalars.items()}
    arrays["freqs_fd_hz"] = np.asarray(freqs_fd, dtype=_F64)
    arrays["z_fdtd"] = np.asarray(z_fd, dtype=_C128)
    arrays["freqs_bem_hz"] = np.asarray(freqs_bem, dtype=_F64)
    arrays["z_bem"] = np.asarray(z_bm, dtype=_C128)
    np.savez(path, **arrays)


def _print_fdtd_preflight(est: dict[str, Any]) -> None:
    """Print FDTD preflight using only keys returned by :func:`dry_run_geom`."""
    n_cells = int(np.prod(est["grid_shape"]))
    print(
        f"preflight  grid={est['grid_shape']}  n_cells={n_cells}  "
        f"n_steps={est['n_steps']}  h={est['h']:.6g} m  "
        f"wall_est={est['wall_time_s_est']:.3g} s  n_wet={est['n_wet']}"
    )


def _far_points() -> tuple[np.ndarray, np.ndarray]:
    pts = []
    thetas = []
    for deg in _DIR_DEG:
        th = math.radians(deg)
        pts.append([_R_FAR * math.sin(th), 0.0, _R_FAR * math.cos(th)])
        thetas.append(th)
    return np.asarray(pts, dtype=_F64), np.asarray(thetas, dtype=_F64)


def _ez_fdtd_at(
    h5: Path,
    freqs_hz: np.ndarray | list[float],
    *,
    c: float,
) -> dict[float, float]:
    out: dict[float, float] = {}
    with Result(h5, frame="world") as r:
        assert r.frame_default == "world"
        for f_hz in freqs_hz:
            f = float(f_hz)
            f_use, _ = _resolve_fdtd_f(r, f)
            _, z_arr = r.z(f_use)
            zf = np.asarray(z_arr, dtype=_C128).reshape(()).item()
            ka = 2.0 * math.pi * f_use / c * _A
            z_an = sphere_cap_z(ka, _THETA0)
            out[f] = abs(zf - z_an) / abs(z_an)
    return out


def _print_h_convergence(c: float) -> None:
    """When both 5 mm and 2.5 mm FDTD HDF5 exist, tabulate ``e_z`` and Richardson ``p``."""
    h5_5, _, _ = _artifact_paths(5.0)
    h5_25, _, _ = _artifact_paths(2.5)
    if not h5_5.is_file() or not h5_25.is_file():
        return
    freqs = list(_BEM_FREQS) + [100.0]
    ez5 = _ez_fdtd_at(h5_5, freqs, c=c)
    ez25 = _ez_fdtd_at(h5_25, freqs, c=c)
    print("\nFDTD e_z vs analytic (world-frame z), both h")
    print(f"  {'f_Hz':>10}  {'e_z_h5mm':>12}  {'e_z_h2p5mm':>12}")
    for f_hz in freqs:
        f = float(f_hz)
        e5 = ez5.get(f, float("nan"))
        e25 = ez25.get(f, float("nan"))
        print(f"  {f:10.4g}  {e5:12.4g}  {e25:12.4g}")
    f3 = 3000.0
    e5_3 = ez5.get(f3, float("nan"))
    e25_3 = ez25.get(f3, float("nan"))
    if e5_3 > 0.0 and e25_3 > 0.0:
        p_obs = math.log2(e5_3 / e25_3)
        print(
            f"  observed order p = log2(e_5mm/e_2.5mm) at 3 kHz: {p_obs:.4g}  "
            f"(e_5={e5_3:.4g}, e_2.5={e25_3:.4g})"
        )


def _print_z_table(
    freqs: np.ndarray,
    *,
    c: float,
    z_fdtd: dict[float, complex],
    z_bem: dict[float, complex],
) -> None:
    print("\nz (|z| analytic, FDTD, BEM; relative errors vs analytic)")
    print(f"  {'f_Hz':>10}  {'|z_an|':>12}  {'|z_fd|':>12}  {'e_z_fd':>10}  {'|z_bm|':>12}  {'e_z_bm':>10}")
    for f_hz in freqs:
        f = float(f_hz)
        ka = 2.0 * math.pi * f / c * _A
        z_an = sphere_cap_z(ka, _THETA0)
        zf_s = "—"
        ez_fd_s = "—"
        if f in z_fdtd:
            zf = z_fdtd[f]
            ez_fd = abs(zf - z_an) / abs(z_an)
            zf_s = f"{abs(zf):.6g}"
            ez_fd_s = f"{ez_fd:.4g}"
        zb_s = "—"
        ez_bm_s = "—"
        if f in z_bem:
            zb = z_bem[f]
            ez_bm = abs(zb - z_an) / abs(z_an)
            zb_s = f"{abs(zb):.6g}"
            ez_bm_s = f"{ez_bm:.4g}"
        print(
            f"  {f:10.4g}  {abs(z_an):12.6g}  {zf_s:>12}  {ez_fd_s:>10}  {zb_s:>12}  {ez_bm_s:>10}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="C13b spherical-cap gate")
    parser.add_argument("--bem-dry-run", action="store_true", help="Build BEM meshes only")
    parser.add_argument("--max-gb", type=float, default=3.0, help="Skip BEM solves above this budget")
    parser.add_argument("--skip-fdtd", action="store_true", help="Skip FDTD (BEM/analytic only)")
    parser.add_argument(
        "--reuse-fdtd",
        action="store_true",
        help="Reuse existing FDTD HDF5 when stored config matches",
    )
    parser.add_argument(
        "--bem-study",
        action="store_true",
        help="At 500 Hz, compare BEM mesh/tessellation variants A–B",
    )
    parser.add_argument(
        "--h-mm",
        type=float,
        default=_DEFAULT_H_MM,
        help="FDTD cell size in mm (default 5.0); HDF5 name c13b_h5p0.h5, c13b_h2p5.h5, …",
    )
    args = parser.parse_args()
    h_mm = float(args.h_mm)
    h_m = h_mm * 1e-3
    h5_path, npz_path, png_path = _artifact_paths(h_mm)
    caf = _caffeinate()
    t0 = time.time()
    print(
        f"C13b start  a={_A} m  θ₀={math.degrees(_THETA0):.4g}°  "
        f"h={h_mm:g} mm  artifacts={h5_path.name}"
    )
    try:
        _OUT.mkdir(parents=True, exist_ok=True)
        _BEM_CACHE.mkdir(parents=True, exist_ok=True)
        step_path = _OUT / "sphere_cap.step"
        fx.sphere_cap(step_path)
        cfg = _build_cfg(step_path, h_m=h_m, h5_path=h5_path)
        rho = float(cfg.air.rho)
        c = float(cfg.air.c)
        a_exact = _mu_cap_area(_A, _THETA0)

        est = dry_run_geom(cfg)
        _print_fdtd_preflight(est)

        if args.bem_dry_run:
            geom_bem = bem_geometry(cfg)
            for f_hz in _BEM_FREQS:
                h_target = h_target_from_frequency(f_hz, c, epw=_BEM_EPW, h_max=_BEM_H_MAX)
                bem = mesh_from_geometry(
                    geom_bem, f_hz, epw=_BEM_EPW, h_max=_BEM_H_MAX, h_rad=_BEM_H_RAD
                )
                max_edge = _bem_mesh_max_edge(bem)
                gb = memory_estimate(bem) / 1e9
                t_est = time_estimate_s(bem)
                print(
                    f"BEM mesh f={f_hz:g} Hz  n_tri={bem.n_tri}  n_dof={bem.n_dof}  "
                    f"GB={gb:.3f}  t_est={t_est:.2f} s  "
                    f"max_edge/h_target={max_edge / h_target:.4g}  "
                    f"max_aspect_ratio={bem.max_aspect_ratio:.4g}"
                )
            return 0

        z_fdtd: dict[float, complex] = {}
        freqs_fd_band = np.empty(0, dtype=_F64)
        s_grid = float("nan")
        _print_result_frequency_api()
        if not args.skip_fdtd:
            if args.reuse_fdtd and _h5_config_matches(h5_path, cfg):
                print(f"reusing {h5_path}")
            else:
                print("FDTD run …")
                prepare_geom_run(cfg)
                with keep_awake("step13b C13b FDTD"):
                    run(cfg, out_path=h5_path, progress=True)
            with Result(h5_path, frame="world") as r:
                assert r.frame_default == "world"
                print(
                    "FDTD Result frame_default='world' "
                    "(world origin = sphere center)"
                )
                s_grid = float(r.S_grid)
                freqs_fd, z_arr = r.z()
                mask = _mask_fdtd_band(freqs_fd)
                freqs_fd_band = np.asarray(freqs_fd[mask], dtype=_F64)
                z_band = np.asarray(z_arr[mask], dtype=_C128)
                for f, z in zip(freqs_fd_band, z_band, strict=True):
                    z_fdtd[float(f)] = np.asarray(z, dtype=_C128).reshape(()).item()
                print(
                    f"FDTD z grid: {int(freqs_fd.size)} bins total, "
                    f"{int(freqs_fd_band.size)} in [100, 3000] Hz"
                )
            print(f"S_FDTD / S_exact = {s_grid / a_exact:.6g}")

        geom_prod = _bem_variant_geom(cfg)
        bem_z: dict[float, complex] = {}
        bem_sols: dict[float, NeumannBmResult] = {}
        bem_meta_study_a: dict[str, Any] | None = None
        max_ez_bem = 0.0
        for f_hz in _BEM_FREQS:
            out = _run_bem_frequency(
                cfg,
                f_hz,
                rho=rho,
                c=c,
                a_exact=a_exact,
                h_rad=_BEM_H_RAD,
                bem_tol_m=_BEM_TOL_M,
                bem_angular_deg=_BEM_ANGULAR_DEG,
                max_gb=args.max_gb,
                geom_bem=geom_prod,
            )
            if out is None:
                continue
            z_b, sol, meta = out
            bem_z[f_hz] = z_b
            bem_sols[f_hz] = sol
            max_ez_bem = max(max_ez_bem, float(meta["ez"]))
            if abs(f_hz - _STUDY_F_HZ) < 1e-9:
                bem_meta_study_a = meta

        table_freqs = np.unique(
            np.concatenate(
                [
                    freqs_fd_band,
                    np.asarray([f for f in _BEM_FREQS if f in bem_z], dtype=_F64),
                ]
            )
        )
        _print_z_table(table_freqs, c=c, z_fdtd=z_fdtd, z_bem=bem_z)

        far_pts, far_th = _far_points()
        theta_deg = np.asarray(_DIR_DEG, dtype=_F64)
        n_pts = int(far_pts.shape[0])

        max_edb = 0.0
        max_eph = 0.0
        max_ez_fd = 0.0
        max_edb_bem = 0.0
        max_eph_bem = 0.0
        if not args.skip_fdtd and h5_path.is_file() and freqs_fd_band.size:
            n_f_fd = int(freqs_fd_band.size)
            p_an_fd = np.empty((n_f_fd, n_pts), dtype=_C128)
            for i, f_hz in enumerate(freqs_fd_band):
                k = 2.0 * math.pi * float(f_hz) / c
                row = sphere_cap_field(k, _A, _THETA0, _R_FAR, far_th, rho=rho, c=c, u0=1.0)
                p_an_fd[i, :] = np.asarray(row, dtype=_C128).reshape(n_pts)
            with Result(h5_path, frame="world") as r:
                assert r.frame_default == "world"
                print("FDTD field evaluation frame='world'")
                p_fd = r.field(far_pts, freqs_fd_band, frame="world")
            if p_fd.shape != (n_f_fd, n_pts):
                raise ValueError(
                    f"Result.field shape {p_fd.shape} != ({n_f_fd}, {n_pts})"
                )
            max_edb, max_eph = _field_errors(p_an_fd, p_fd)
            for f_hz in freqs_fd_band:
                ka = 2.0 * math.pi * float(f_hz) / c * _A
                z_an = sphere_cap_z(ka, _THETA0)
                zf = z_fdtd[float(f_hz)]
                max_ez_fd = max(max_ez_fd, abs(zf - z_an) / abs(z_an))

        for f_hz in _BEM_FREQS:
            if f_hz not in bem_sols:
                continue
            k = 2.0 * math.pi * float(f_hz) / c
            p_ref = np.asarray(
                sphere_cap_field(k, _A, _THETA0, _R_FAR, far_th, rho=rho, c=c, u0=1.0),
                dtype=_C128,
            ).reshape(n_pts)
            p_bm = bem_sols[f_hz].field_at(far_pts)
            if p_bm.shape != (n_pts,):
                raise ValueError(f"field_at shape {p_bm.shape} != ({n_pts},)")
            edb_bm, eph_bm = _field_errors(p_ref, p_bm)
            max_edb_bem = max(max_edb_bem, edb_bm)
            max_eph_bem = max(max_eph_bem, eph_bm)
            p_fd_row: np.ndarray | None = None
            fd_f: float | None = None
            fd_note: str | None = None
            if not args.skip_fdtd and h5_path.is_file():
                with Result(h5_path, frame="world") as r:
                    fd_f, fd_note = _resolve_fdtd_f(r, f_hz)
                    p_fd_row = np.asarray(
                        r.field(far_pts, fd_f, frame="world")[0], dtype=_C128
                    )
                    print(
                        f"BEM field gate f_nom={f_hz:g} Hz  "
                        f"FDTD f_used={fd_f:.6g} Hz ({fd_note})  "
                        f"FDTD frame=world"
                    )
            _print_field_table(
                f_hz,
                theta_deg,
                p_an=p_ref,
                p_fd=p_fd_row,
                p_bm=p_bm,
                fdtd_f_used=fd_f,
                fdtd_f_note=fd_note,
            )

        if args.bem_study:
            study_rows: list[tuple[str, dict[str, Any]]] = []
            if bem_meta_study_a is not None:
                study_rows.append(("A", bem_meta_study_a))
            else:
                print(
                    f"CHECK: --bem-study variant A missing at {_STUDY_F_HZ:g} Hz "
                    "(skipped or over memory budget)"
                )
            variants: list[tuple[str, float, float, float]] = [
                ("B", 0.0025, _BEM_TOL_M, _BEM_ANGULAR_DEG),
            ]
            for tag, h_rad, tol_m, ang_deg in variants:
                g = _bem_variant_geom(cfg, bem_tol_m=tol_m, bem_angular_deg=ang_deg)
                out = _run_bem_frequency(
                    cfg,
                    _STUDY_F_HZ,
                    rho=rho,
                    c=c,
                    a_exact=a_exact,
                    h_rad=h_rad,
                    bem_tol_m=tol_m,
                    bem_angular_deg=ang_deg,
                    max_gb=args.max_gb,
                    geom_bem=g,
                )
                if out is not None:
                    _, _, meta = out
                    study_rows.append((tag, meta))
            _print_bem_study(study_rows)

        gates: list[tuple[str, str, str | None]] = []
        if args.skip_fdtd or not freqs_fd_band.size:
            gates.append(
                (
                    f"FDTD vs analytic e_z <= {_GATE_Z_FDTD:.2%}",
                    "CHECK",
                    "FDTD skipped or no in-band z grid",
                )
            )
            gates.append(
                (f"FDTD field dB <= {_GATE_FIELD_FDTD_DB}", "CHECK", "FDTD skipped or no field data")
            )
            gates.append(
                (f"FDTD field deg <= {_GATE_FIELD_DEG}", "CHECK", "FDTD skipped or no field data")
            )
        else:
            gates.append(_gate_row(f"FDTD vs analytic e_z <= {_GATE_Z_FDTD:.2%}", max_ez_fd, _GATE_Z_FDTD))
            gates.append(_gate_row(f"FDTD field dB <= {_GATE_FIELD_FDTD_DB}", max_edb, _GATE_FIELD_FDTD_DB))
            gates.append(_gate_row(f"FDTD field deg <= {_GATE_FIELD_DEG}", max_eph, _GATE_FIELD_DEG))
        if not bem_z:
            gates.append(
                (
                    f"BEM vs analytic e_z <= {_GATE_Z_BEM:.2%}",
                    "CHECK",
                    "no BEM frequencies solved",
                )
            )
            gates.append(
                (f"BEM field dB <= {_GATE_FIELD_BEM_DB}", "CHECK", "no BEM frequencies solved")
            )
            gates.append(
                (f"BEM field deg <= {_GATE_FIELD_DEG}", "CHECK", "no BEM frequencies solved")
            )
        else:
            gates.append(_gate_row(f"BEM vs analytic e_z <= {_GATE_Z_BEM:.2%}", max_ez_bem, _GATE_Z_BEM))
            gates.append(
                _gate_row(f"BEM field dB <= {_GATE_FIELD_BEM_DB}", max_edb_bem, _GATE_FIELD_BEM_DB)
            )
            gates.append(
                _gate_row(f"BEM field deg <= {_GATE_FIELD_DEG}", max_eph_bem, _GATE_FIELD_DEG)
            )
            meets_report = max_ez_bem <= _GATE_Z_BEM_REPORT
            gates.append(
                (
                    f"BEM vs analytic e_z <= {_GATE_Z_BEM_REPORT:.2%} (report)",
                    "report",
                    f"max e_z={max_ez_bem:.4g}  "
                    f"{'meets' if meets_report else 'exceeds'} {_GATE_Z_BEM_REPORT:.2%}",
                )
            )

        fq_fd = np.asarray(sorted(z_fdtd), dtype=_F64)
        zf_arr = np.asarray([z_fdtd[float(f)] for f in fq_fd], dtype=_C128)
        fq_bm = np.asarray(sorted(bem_z), dtype=_F64)
        zb_arr = np.asarray([bem_z[float(f)] for f in fq_bm], dtype=_C128)
        _save_c13b_npz(
            npz_path,
            freqs_fd=fq_fd,
            z_fd=zf_arr,
            freqs_bem=fq_bm,
            z_bm=zb_arr,
            scalars={
                "h_mm": h_mm,
                "h_m": h_m,
                "a_m": _A,
                "theta0_rad": _THETA0,
                "a_exact_m2": a_exact,
                "s_grid_m2": s_grid,
                "s_ratio": s_grid / a_exact,
                "max_ez_fdtd": max_ez_fd,
                "max_field_db_fdtd": max_edb,
                "max_field_deg_fdtd": max_eph,
                "max_ez_bem": max_ez_bem,
                "max_field_db_bem": max_edb_bem,
                "max_field_deg_bem": max_eph_bem,
            },
        )

        _print_h_convergence(c)

        _gate_table("C13b", gates)
        fig, ax = plt.subplots(figsize=(8, 4))
        if z_fdtd:
            fq = sorted(z_fdtd)
            ax.semilogx(fq, [abs(z_fdtd[f]) for f in fq], label="|z| FDTD")
        fq2 = np.geomspace(100, 3000, 200)
        ax.semilogx(
            fq2,
            [abs(sphere_cap_z(2 * math.pi * f / c * _A, _THETA0)) for f in fq2],
            "--",
            label="|z| analytic",
        )
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("|z|")
        ax.legend()
        ax.grid(True, which="both", ls=":")
        fig.tight_layout()
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
        print(f"Wrote {npz_path}  {png_path}")
        return 0 if all(s == "PASS" for _, s, _ in gates) else 1
    finally:
        if caf is not None:
            caf.terminate()
            caf.wait(timeout=5)
        print(f"C13b end  elapsed {time.time() - t0:.1f} s")


if __name__ == "__main__":
    raise SystemExit(main())