#!/usr/bin/env python3
"""Step 13e gate C21: showcase S5, S6 — FDTD vs BEM at C9_TOL."""

from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
_OUT = Path(__file__).resolve().parent / "out"
_SHOWCASE = _PKG / "configs" / "showcase"

sys.path.insert(0, str(_PKG))

from boxrad import Result  # noqa: E402
from boxrad.config import Config  # noqa: E402
from boxrad.geom.geometry import build_geometry  # noqa: E402
from boxrad.geomrun import dry_run_geom  # noqa: E402
from boxrad.post.bem_ref import (  # noqa: E402
    BemMeshData,
    NeumannBmResult,
    bem_radiator_s_eff,
    h_target_from_frequency,
    load_c09_bem_cache,
    memory_estimate,
    mesh_from_geometry,
    neumann_bm_from_p1,
    save_c09_bem_cache,
    solve,
    time_estimate_s,
    zrad_weighted,
)
from boxrad.validation import bem_gate as bg  # noqa: E402
from boxrad.validation.bem_gate import (  # noqa: E402
    BEM_ANGULAR_DEG,
    BEM_H_MAX,
    BEM_H_RAD,
    BEM_TOL_M,
)
from boxrad.validation.tolerances import C9_TOL  # noqa: E402

_F64 = np.float64
_C128 = np.complex128

_F_MIN = 50.0
_F_MAX = 3000.0
_GATE_H_MM = 2.5
_REPORT_H_MM = 5.0
_R_M = bg.R_FAR_M

_S5_JSON = "s5_platform.json"
_S6_JSON = "s6_downfire.json"
_S5_FREQS = bg.STANDARD_BEM_FREQS_HZ
_S6_FREQS = (300.0, 500.0, 1000.0, 1250.0, 2000.0, 3000.0)
_S6_H_GAP = 0.010
_S6_GAP_M = 0.030
_S6_FINE_H_MM = 1.6667
_S6_RICHARDSON_H_MM = (_REPORT_H_MM, _GATE_H_MM, _S6_FINE_H_MM)
_S6_Z_PEAK_F_LO = 1000.0
_S6_Z_PEAK_F_HI = 1500.0
_RICHARDSON_P_MIN = 0.5
_RICHARDSON_P_MAX = 4.0
_RICHARDSON_P_FALLBACK = 2.0
_S_BEM_S_RATIO_MAX_OFF = 0.005
_S6_ALPHA_F_LO = 0.97
_S6_ALPHA_F_HI = 1.03
_S6_ALPHA_N_SCAN = 601
_S6_ALPHA_EXCLUDE_HZ = (300.0, 500.0)


@dataclass(frozen=True)
class _CaseSpec:
    key: str
    json_name: str
    bem_freqs: tuple[float, ...]
    title: str
    h_gap: float | None
    gap_m: float | None


_CASES: dict[str, _CaseSpec] = {
    "s5": _CaseSpec(
        "s5",
        _S5_JSON,
        _S5_FREQS,
        "S5 platform (woofer driven, free field)",
        None,
        None,
    ),
    "s6": _CaseSpec(
        "s6",
        _S6_JSON,
        _S6_FREQS,
        "S6 down-fire (30 mm gap, disjoint parts)",
        _S6_H_GAP,
        _S6_GAP_M,
    ),
}


def _equiv_radius_m(s_exact_m2: float) -> float:
    """Equivalent piston radius for ka from analytic outline area."""
    return math.sqrt(float(s_exact_m2) / math.pi)


def _load_cfg(json_name: str, *, h_m: float, h5_path: Path) -> Config:
    raw = (_SHOWCASE / json_name).read_text(encoding="utf-8")
    cfg = Config.from_json(raw)
    d = copy.deepcopy(cfg.to_dict())
    num = dict(d.get("numerics") or {})
    num["h_override"] = h_m
    d["numerics"] = num
    d["output"] = dict(d.get("output") or {})
    d["output"]["path"] = str(h5_path)
    return Config.from_dict(d)


def _s5_far_points(*, r_m: float = _R_M) -> np.ndarray:
    """On-axis +y; 45° horizontal from +y; 45° up from +y (world frame)."""
    r = float(r_m)
    th = math.radians(45.0)
    return np.asarray(
        [
            [0.0, r, 0.0],
            [r * math.sin(th), r * math.cos(th), 0.0],
            [0.0, r * math.cos(th), r * math.sin(th)],
        ],
        dtype=_F64,
    )


def _s6_far_points(*, r_m: float = _R_M) -> np.ndarray:
    """Horizontal 0° (+x), horizontal 45°, 45° up from world origin."""
    r = float(r_m)
    th = math.radians(45.0)
    return np.asarray(
        [
            [r, 0.0, 0.0],
            [r * math.cos(th), r * math.sin(th), 0.0],
            [r * math.cos(th), 0.0, r * math.sin(th)],
        ],
        dtype=_F64,
    )


def _far_points_for(case_key: str) -> np.ndarray:
    if case_key == "s5":
        return _s5_far_points()
    return _s6_far_points()


def _artifact_h5(case_stem: str, h_mm: float) -> Path:
    h5, _, _ = bg.artifact_paths(case_stem, h_mm, out_dir=_OUT)
    return h5


def _resolve_gate_h5(case_stem: str, h5_path: Path) -> Path:
    h5_gate = _artifact_h5(case_stem, _GATE_H_MM)
    if h5_gate.is_file():
        return h5_gate
    return h5_path


def _bem_mesh(
    geom_bem: Any,
    f_hz: float,
    *,
    c: float,
    epw: float,
    spec: _CaseSpec,
) -> BemMeshData:
    kwargs: dict[str, Any] = {
        "epw": epw,
        "h_max": BEM_H_MAX,
        "h_rad": BEM_H_RAD,
        "c": c,
    }
    if spec.h_gap is not None:
        kwargs["h_gap"] = spec.h_gap
        kwargs["gap_m"] = spec.gap_m
    return mesh_from_geometry(geom_bem, f_hz, **kwargs)


def _bem_dry_run(
    cfg: Config,
    spec: _CaseSpec,
    freqs_hz: tuple[float, ...],
    *,
    c: float,
    epw: float,
) -> None:
    geom_bem = bg.bem_variant_geom(cfg)
    for f_hz in freqs_hz:
        bem = _bem_mesh(geom_bem, f_hz, c=c, epw=epw, spec=spec)
        h_target = h_target_from_frequency(f_hz, c, epw=epw, h_max=BEM_H_MAX)
        max_edge = bg.bem_mesh_max_edge(bem)
        gb = memory_estimate(bem) / 1e9
        t_est = time_estimate_s(bem)
        gap_note = ""
        if spec.h_gap is not None:
            gap_note = f"  h_gap={spec.h_gap * 1e3:g} mm  gap_m={spec.gap_m:g} m"
        print(
            f"BEM mesh f={f_hz:g} Hz  n_tri={bem.n_tri}  n_dof={bem.n_dof}  "
            f"GB={gb:.3f}  t_est={t_est:.2f} s  "
            f"max_edge/h_target={max_edge / h_target:.4g}  "
            f"max_aspect_ratio={bem.max_aspect_ratio:.4g}{gap_note}"
        )


def _run_bem_frequency(
    cfg: Config,
    spec: _CaseSpec,
    f_hz: float,
    *,
    rho: float,
    c: float,
    s_exact: float,
    max_gb: float,
    epw: float,
    geom_bem: Any | None,
    driven: int,
    n_radiators: int,
    do_solve: bool = True,
    check_s_ratio: bool = True,
) -> tuple[complex, NeumannBmResult, dict[str, Any]] | None:
    if geom_bem is None:
        geom_bem = bg.bem_variant_geom(cfg)
    bem = _bem_mesh(geom_bem, f_hz, c=c, epw=epw, spec=spec)
    gb = memory_estimate(bem) / 1e9
    meta: dict[str, Any] = {
        "n_tri": bem.n_tri,
        "n_dof": bem.n_dof,
        "gb": gb,
        "assemble_s": float("nan"),
        "from_cache": False,
    }
    if gb > max_gb:
        print(
            f"CHECK: skip BEM f={f_hz:g} Hz ({gb:.2f} GB > {max_gb} GB)"
        )
        return None
    mesh_sha = bg.bem_mesh_sha(bem)
    path = bg.bem_cache_path(
        spec.key,
        mesh_sha,
        f_hz,
        epw=epw,
        h_rad=BEM_H_RAD,
        bem_tol_m=BEM_TOL_M,
        bem_angular_deg=BEM_ANGULAR_DEG,
        driven=driven,
        n_radiators=n_radiators,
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
                    driven=driven,
                )
                meta["from_cache"] = True
                meta["assemble_s"] = 0.0
                meta["n_dof"] = int(cached["n_dof"])
        except (ValueError, KeyError, TypeError, OSError):
            sol = None
            z_b = None

    if sol is None:
        if not do_solve:
            return None
        sol = solve(bem, f_hz, rho=rho, c=c, vn_P0=1.0, driven=driven)
        stats = sol.stats
        assert stats is not None
        meta["assemble_s"] = float(stats.assemble_s)
        meta["n_dof"] = int(stats.n_dofs)
        print(
            f"BEM f={f_hz:g} Hz  n_dof={stats.n_dofs}  "
            f"assemble={stats.assemble_s:.2f}s  solve={stats.solve_s:.2f}s"
        )
        z_b = zrad_weighted(bem, sol, driven=driven)
        h_target = h_target_from_frequency(f_hz, c, epw=epw, h_max=BEM_H_MAX)
        p1 = np.asarray(sol.p_gf.coefficients, dtype=_C128).ravel()
        save_c09_bem_cache(
            path,
            f_hz=float(f_hz),
            epw=epw,
            h_m=h_target,
            n_dof=stats.n_dofs,
            p1_coefficients=p1,
            z_rad=z_b,
            post_complete=False,
        )
    else:
        print(f"BEM f={f_hz:g} Hz  cache hit  n_dof={meta['n_dof']}")
    assert z_b is not None

    s_bem = bem_radiator_s_eff(bem, driven=driven)
    meta["s_ratio"] = s_bem / s_exact
    print(f"S_BEM / S_exact = {meta['s_ratio']:.6g}")
    if check_s_ratio and abs(meta["s_ratio"] - 1.0) > _S_BEM_S_RATIO_MAX_OFF:
        raise RuntimeError(
            f"{spec.key.upper()} S_BEM/S_exact = {meta['s_ratio']:.6g} "
            f"(|ratio−1| = {abs(meta['s_ratio'] - 1.0):.4g} > {_S_BEM_S_RATIO_MAX_OFF:.2%})"
        )
    return z_b, sol, meta


def _load_bem_from_cache(
    cfg: Config,
    spec: _CaseSpec,
    bem_freqs: tuple[float, ...],
    *,
    rho: float,
    c: float,
    s_exact: float,
    max_gb: float,
    epw: float,
) -> tuple[dict[float, complex], dict[float, NeumannBmResult]]:
    geom_prod = bg.bem_variant_geom(cfg)
    driven = bg.fdtd_driven_radiator_index(cfg)
    n_radiators = len(geom_prod.radiators)
    bem_z: dict[float, complex] = {}
    bem_sols: dict[float, NeumannBmResult] = {}
    for f_hz in bem_freqs:
        out = _run_bem_frequency(
            cfg,
            spec,
            f_hz,
            rho=rho,
            c=c,
            s_exact=s_exact,
            max_gb=max_gb,
            epw=epw,
            geom_bem=geom_prod,
            driven=driven,
            n_radiators=n_radiators,
            do_solve=False,
            check_s_ratio=False,
        )
        if out is None:
            continue
        z_b, sol, _ = out
        bem_z[f_hz] = z_b
        bem_sols[f_hz] = sol
    return bem_z, bem_sols


def _resolve_finest_s6_h5() -> tuple[float | None, Path | None]:
    for h_mm in reversed(_S6_RICHARDSON_H_MM):
        p = _artifact_h5("s6", h_mm)
        if p.is_file():
            return float(h_mm), p
    return None, None


def _s6_ez_vs_bem_at_alpha(
    h5: Path,
    alpha: float,
    bem_z: dict[float, complex],
    fit_freqs: tuple[float, ...],
) -> tuple[float, dict[float, float]]:
    """Max e_z and per-frequency map at FDTD query frequency alpha*f_BEM."""
    alpha = float(alpha)
    per: dict[float, float] = {}
    mx = 0.0
    with Result(h5, frame="world") as r:
        for f_hz in fit_freqs:
            if f_hz not in bem_z:
                continue
            f_q = alpha * float(f_hz)
            _, z_arr = r.z(f_q)
            zf = np.asarray(z_arr, dtype=_C128).reshape(()).item()
            ez = bg.z_rel_fd_bem(zf, bem_z[f_hz])
            per[float(f_hz)] = float(ez)
            mx = max(mx, ez)
    return mx, per


def _fit_s6_alpha(h5: Path, bem_z: dict[float, complex], fit_freqs: tuple[float, ...]) -> float:
    """Minimax |z_F(alpha·f)−z_B|/|z_B| over fit_freqs; alpha in [0.97, 1.03]."""
    if not fit_freqs:
        return 1.0
    alphas = np.linspace(_S6_ALPHA_F_LO, _S6_ALPHA_F_HI, _S6_ALPHA_N_SCAN, dtype=_F64)
    best_a = 1.0
    best_v = float("inf")
    for a in alphas:
        v, _ = _s6_ez_vs_bem_at_alpha(h5, float(a), bem_z, fit_freqs)
        if v < best_v:
            best_v = v
            best_a = float(a)
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    lo = max(_S6_ALPHA_F_LO, best_a - 0.01)
    hi = min(_S6_ALPHA_F_HI, best_a + 0.01)
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    for _ in range(48):
        vc, _ = _s6_ez_vs_bem_at_alpha(h5, c, bem_z, fit_freqs)
        vd, _ = _s6_ez_vs_bem_at_alpha(h5, d, bem_z, fit_freqs)
        if vc < vd:
            hi = d
            d = c
            c = hi - gr * (hi - lo)
        else:
            lo = c
            c = d
            d = lo + gr * (hi - lo)
        if hi - lo < 1e-6:
            break
    a_ref = 0.5 * (lo + hi)
    v_ref, _ = _s6_ez_vs_bem_at_alpha(h5, a_ref, bem_z, fit_freqs)
    if v_ref < best_v:
        return a_ref
    return best_a


def _s6_scaled_mag_peak_freq(
    h5: Path,
    alpha: float,
    f_lo: float,
    f_hi: float,
    *,
    n: int = 401,
) -> tuple[float, float]:
    """Argmax over f∈[f_lo,f_hi] of |z_FDTD(alpha·f)|."""
    freqs = np.linspace(f_lo, f_hi, n, dtype=_F64)
    best_f = float("nan")
    best_m = -1.0
    with Result(h5, frame="world") as r:
        for f in freqs:
            _, z_arr = r.z(float(alpha) * float(f))
            mag = float(np.abs(np.asarray(z_arr, dtype=_C128).reshape(()).item()))
            if mag > best_m:
                best_m = mag
                best_f = float(f)
    return best_f, best_m


def _print_s6_alpha_scale_report(
    h5: Path,
    h_mm: float,
    *,
    bem_z: dict[float, complex],
    gate_freqs: tuple[float, ...],
) -> None:
    fit_freqs = tuple(
        f for f in gate_freqs if f not in _S6_ALPHA_EXCLUDE_HZ and f in bem_z
    )
    print(
        f"\nS6 FDTD frequency-scale alpha (finest FDTD h={h_mm:g} mm, {h5.name}; report-only)"
    )
    if not fit_freqs:
        print("  CHECK: no BEM frequencies for alpha fit (excluding 300, 500 Hz)")
        return
    alpha = _fit_s6_alpha(h5, bem_z, fit_freqs)
    _, ez_after = _s6_ez_vs_bem_at_alpha(h5, alpha, bem_z, fit_freqs)
    _, ez_before = _s6_ez_vs_bem_at_alpha(h5, 1.0, bem_z, fit_freqs)
    max_b = max(ez_before.values()) if ez_before else float("nan")
    max_a = max(ez_after.values()) if ez_after else float("nan")
    print(
        f"  alpha = {alpha:.8g}  "
        f"(minimax e_z on {len(fit_freqs)} freqs, excl. 300/500 Hz; "
        f"scan={_S6_ALPHA_N_SCAN} + golden refine)"
    )
    print(f"  max e_z  before (alpha=1): {max_b:.4g}  after: {max_a:.4g}")
    print(f"  {'f_BEM':>10}  {'e_z@1':>10}  {'e_z@α':>10}")
    for f_hz in fit_freqs:
        print(
            f"  {f_hz:10.4g}  {ez_before.get(f_hz, float('nan')):10.4g}  "
            f"{ez_after.get(f_hz, float('nan')):10.4g}"
        )
    f_pk, mag_pk = _fdtd_z_mag_peak_in_band(h5, _S6_Z_PEAK_F_LO, _S6_Z_PEAK_F_HI)
    f_sa, mag_sa = _s6_scaled_mag_peak_freq(
        h5, alpha, _S6_Z_PEAK_F_LO, _S6_Z_PEAK_F_HI
    )
    print(
        f"\n  |z| peak in [{_S6_Z_PEAK_F_LO:g}, {_S6_Z_PEAK_F_HI:g}] Hz  "
        f"FDTD native: f={f_pk:.6g} Hz  |z|={mag_pk:.6g}"
    )
    print(
        f"  |z| peak (alpha·f query, alpha={alpha:.6g}): "
        f"f={f_sa:.6g} Hz  |z(alpha·f)|={mag_sa:.6g}"
    )


@dataclass
class _C9Metrics:
    max_ez: float
    max_level_db: float
    max_directivity_db: float
    rows: list[tuple[float, float, float, float, float, str]]


def _c9_metrics_at_h(
    h5: Path,
    freqs_hz: tuple[float, ...],
    *,
    bem_z: dict[float, complex],
    bem_sols: dict[float, NeumannBmResult],
    far_pts: np.ndarray,
) -> _C9Metrics | None:
    if not h5.is_file():
        return None
    rows: list[tuple[float, float, float, float, float, str]] = []
    max_ez = 0.0
    max_level_db = 0.0
    max_dir_db = 0.0
    with Result(h5, frame="world") as r:
        assert r.frame_default == "world"
        for f_hz in freqs_hz:
            if f_hz not in bem_z:
                continue
            fd_f, fd_note = bg.resolve_fdtd_f(r, f_hz)
            _, z_arr = r.z(fd_f)
            zf = np.asarray(z_arr, dtype=_C128).reshape(()).item()
            ez = bg.z_rel_fd_bem(zf, bem_z[f_hz])
            p_fd = np.asarray(r.field(far_pts, fd_f, frame="world"), dtype=_C128).ravel()
            p_bm = np.asarray(bem_sols[f_hz].field_at(far_pts), dtype=_C128).ravel()
            level_db = 0.0
            for i in range(p_fd.size):
                ldb, _ = bg.field_errors(np.asarray([p_bm[i]]), np.asarray([p_fd[i]]))
                level_db = max(level_db, ldb)
            dir_db = bg.directivity_db_max(p_fd, p_bm)
            max_ez = max(max_ez, ez)
            max_level_db = max(max_level_db, level_db)
            max_dir_db = max(max_dir_db, dir_db)
            rows.append((f_hz, fd_f, ez, level_db, dir_db, fd_note))
    if not rows:
        return None
    return _C9Metrics(max_ez, max_level_db, max_dir_db, rows)


def _print_dual_h_c9_report(
    case_stem: str,
    freqs_hz: tuple[float, ...],
    *,
    bem_z: dict[float, complex],
    bem_sols: dict[float, NeumannBmResult],
    far_pts: np.ndarray,
) -> tuple[_C9Metrics | None, _C9Metrics | None, bool]:
    h5_5 = _artifact_h5(case_stem, _REPORT_H_MM)
    h5_25 = _artifact_h5(case_stem, _GATE_H_MM)
    if not h5_5.is_file() or not h5_25.is_file():
        return None, None, False
    m5 = _c9_metrics_at_h(
        h5_5, freqs_hz, bem_z=bem_z, bem_sols=bem_sols, far_pts=far_pts
    )
    m25 = _c9_metrics_at_h(
        h5_25, freqs_hz, bem_z=bem_z, bem_sols=bem_sols, far_pts=far_pts
    )
    print(
        f"\n{case_stem.upper()} FDTD vs BEM at BEM frequencies  "
        f"h={_REPORT_H_MM:g} mm (report)  h={_GATE_H_MM:g} mm (gate)"
    )
    print(
        f"  {'f_nom':>10}  {'e_z_5mm':>10}  {'lvl_5mm':>10}  {'dir_5mm':>10}  "
        f"{'e_z_2p5mm':>10}  {'lvl_2p5mm':>10}  {'dir_2p5mm':>10}"
    )
    by5 = {r[0]: r for r in (m5.rows if m5 else [])}
    by25 = {r[0]: r for r in (m25.rows if m25 else [])}
    for f_hz in freqs_hz:
        if f_hz not in bem_z:
            continue
        r5 = by5.get(f_hz)
        r25 = by25.get(f_hz)
        ez5 = f"{r5[2]:.4g}" if r5 else "—"
        lv5 = f"{r5[3]:.4f}" if r5 else "—"
        di5 = f"{r5[4]:.4f}" if r5 else "—"
        ez25 = f"{r25[2]:.4g}" if r25 else "—"
        lv25 = f"{r25[3]:.4f}" if r25 else "—"
        di25 = f"{r25[4]:.4f}" if r25 else "—"
        print(
            f"  {f_hz:10.4g}  {ez5:>10}  {lv5:>10}  {di5:>10}  "
            f"{ez25:>10}  {lv25:>10}  {di25:>10}"
        )
    return m5, m25, True


def _fdtd_in_band_z(h5: Path) -> tuple[np.ndarray, dict[float, complex]]:
    with Result(h5, frame="world") as r:
        freqs_fd, z_arr = r.z()
        mask = bg.mask_fdtd_band(freqs_fd, _F_MIN, _F_MAX)
        freqs_band = np.asarray(freqs_fd[mask], dtype=_F64)
        z_band = np.asarray(z_arr[mask], dtype=_C128)
    z_map: dict[float, complex] = {}
    for f, z in zip(freqs_band, z_band, strict=True):
        z_map[float(f)] = np.asarray(z, dtype=_C128).reshape(()).item()
    return freqs_band, z_map


def _print_low_ka_stiffness(
    label: str,
    *,
    f_hz: float,
    z: complex,
    c: float,
    s_exact: float,
    a_m: float,
) -> None:
    ka = 2.0 * math.pi * f_hz / c * a_m
    _, re_stiff = bg.re_stiffness_at_lowest_ka(
        np.asarray([ka], dtype=_F64),
        np.asarray([z], dtype=_C128),
    )
    print(
        f"  {label}: f={f_hz:g} Hz  ka={ka:.4g}  "
        f"Re z/(k²S/(4π)) = {re_stiff:.6g}  (S_exact={s_exact:.6g} m², a_eq=√(S/π)={a_m:g} m)"
    )


def _print_low_ka_report(
    case_stem: str,
    gate_freqs: tuple[float, ...],
    *,
    bem_z: dict[float, complex],
    c: float,
    s_exact: float,
    a_m: float,
) -> None:
    if not gate_freqs:
        print(f"\n{case_stem.upper()} low-ka stiffness: CHECK (no BEM frequencies)")
        return
    f_low = min(gate_freqs)
    print(f"\n{case_stem.upper()} low-ka stiffness at lowest BEM f={f_low:g} Hz")
    if f_low in bem_z:
        _print_low_ka_stiffness(
            "BEM", f_hz=f_low, z=bem_z[f_low], c=c, s_exact=s_exact, a_m=a_m
        )
    else:
        print("  BEM: CHECK (missing)")
    for h_mm, tag in ((_REPORT_H_MM, "report"), (_GATE_H_MM, "gate")):
        h5 = _artifact_h5(case_stem, h_mm)
        if not h5.is_file():
            print(f"  FDTD h={h_mm:g} mm ({tag}): CHECK (no HDF5)")
            continue
        z_fd, f_used = bg.fdtd_z_at(h5, f_low)
        note = f" (f_used={f_used:g} Hz)" if abs(f_used - f_low) > 1e-6 else ""
        _print_low_ka_stiffness(
            f"FDTD h={h_mm:g} mm ({tag}){note}",
            f_hz=f_used,
            z=z_fd,
            c=c,
            s_exact=s_exact,
            a_m=a_m,
        )


def _h_m_from_mm(h_mm: float) -> float:
    return float(h_mm) * 1e-3


def _fdtd_z_mag_peak_in_band(h5: Path, f_lo: float, f_hi: float) -> tuple[float, float]:
    """Return (peak frequency Hz, |z| at peak) within [f_lo, f_hi]."""
    freqs_band, z_map = _fdtd_in_band_z(h5)
    mask = (freqs_band >= f_lo) & (freqs_band <= f_hi)
    if not np.any(mask):
        return float("nan"), float("nan")
    fb = freqs_band[mask]
    zb = np.asarray([z_map[float(f)] for f in fb], dtype=_C128)
    j = int(np.argmax(np.abs(zb)))
    return float(fb[j]), float(np.abs(zb[j]))


def _richardson_p_from_mag_diffs(
    h_coarse_m: np.ndarray,
    z_coarse: np.ndarray,
    *,
    h_finest_m: float,
    z_finest: complex,
) -> float:
    """Solve p from |z(h)−z(h_finest)| ∝ h^p−h_finest^p using the two coarsest levels."""
    deltas: list[tuple[float, float]] = []
    z_f = complex(z_finest)
    hf = float(h_finest_m)
    for h, z in zip(h_coarse_m, z_coarse, strict=True):
        d = abs(complex(z) - z_f)
        if d > 1e-30:
            deltas.append((float(h), d))
    if len(deltas) < 2:
        return float("nan")
    h0, d0 = deltas[0]
    h1, d1 = deltas[1]
    if d1 < 1e-30:
        return float("nan")
    ratio = d0 / d1
    hf = max(hf, 1e-30)
    h0 = max(h0, 1e-30)
    h1 = max(h1, 1e-30)

    def g(p: float) -> float:
        return (h0**p - hf**p) / (h1**p - hf**p) - ratio

    lo, hi = 0.05, 8.0
    g_lo, g_hi = g(lo), g(hi)
    if g_lo * g_hi > 0:
        return float("nan")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if g(mid) == 0.0 or (hi - lo) < 1e-6:
            return mid
        if g(lo) * g(mid) <= 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _richardson_z_inf_ls(
    h_m: np.ndarray,
    z: np.ndarray,
    *,
    p: float,
) -> complex:
    """Least-squares z_∞ in z(h) = z_∞ + C·h^p (complex C, three real h)."""
    h_m = np.asarray(h_m, dtype=_F64).ravel()
    z = np.asarray(z, dtype=_C128).ravel()
    s = np.power(h_m, float(p))
    a_mat = np.column_stack([np.ones(h_m.size, dtype=_C128), s.astype(_C128)])
    coeff, *_ = np.linalg.lstsq(a_mat, z, rcond=None)
    return complex(coeff[0])


def _print_s6_three_h_richardson(
    freqs_hz: tuple[float, ...],
    *,
    bem_z: dict[float, complex],
    h5_by_mm: dict[float, Path],
    h_mm_levels: tuple[float, ...],
) -> None:
    print("\nS6 FDTD three-h Richardson report (report-only; gate stays h=2.5 mm)")
    for h_mm in h_mm_levels:
        h5 = h5_by_mm[h_mm]
        f_pk, mag_pk = _fdtd_z_mag_peak_in_band(h5, _S6_Z_PEAK_F_LO, _S6_Z_PEAK_F_HI)
        tag = bg.h_mm_tag(h_mm)
        if math.isfinite(f_pk):
            print(
                f"  |z| peak in [{_S6_Z_PEAK_F_LO:g}, {_S6_Z_PEAK_F_HI:g}] Hz  "
                f"h={h_mm:g} mm ({tag}): f={f_pk:.6g} Hz  |z|={mag_pk:.6g}"
            )
        else:
            print(f"  |z| peak  h={h_mm:g} mm ({tag}): CHECK (no bins in band)")

    h_m = np.asarray([_h_m_from_mm(h) for h in h_mm_levels], dtype=_F64)
    h_finest_m = float(h_m[-1])
    print(
        f"\n  {'f_BEM':>10}  {'|z|_5mm':>10}  {'|z|_2.5mm':>10}  {'|z|_1.667mm':>11}  "
        f"{'p':>6}  {'|z_∞|':>10}  {'|z_BEM|':>10}  {'e_z':>8}"
    )
    for f_hz in freqs_hz:
        if f_hz not in bem_z:
            continue
        z_by_h: list[complex] = []
        ok = True
        for h_mm in h_mm_levels:
            h5 = h5_by_mm[h_mm]
            if not h5.is_file():
                ok = False
                break
            z_h, _ = bg.fdtd_z_at(h5, f_hz)
            z_by_h.append(z_h)
        if not ok or len(z_by_h) != len(h_mm_levels):
            continue
        z_arr = np.asarray(z_by_h, dtype=_C128)
        p_raw = _richardson_p_from_mag_diffs(
            h_m[:-1],
            z_arr[:-1],
            h_finest_m=h_finest_m,
            z_finest=complex(z_arr[-1]),
        )
        p_use = p_raw
        p_note = ""
        if not math.isfinite(p_raw) or not (_RICHARDSON_P_MIN <= p_raw <= _RICHARDSON_P_MAX):
            p_use = _RICHARDSON_P_FALLBACK
            if math.isfinite(p_raw):
                p_note = "†"
            else:
                p_note = "‡"
        z_inf = _richardson_z_inf_ls(h_m, z_arr, p=p_use)
        zb = bem_z[f_hz]
        ez = bg.z_rel_fd_bem(z_inf, zb)
        p_s = f"{p_use:.3f}{p_note}"
        mags = [f"{abs(z):.4g}" for z in z_arr]
        print(
            f"  {f_hz:10.4g}  {mags[0]:>10}  {mags[1]:>10}  {mags[2]:>11}  "
            f"{p_s:>6}  {abs(z_inf):10.4g}  {abs(zb):10.4g}  {ez:8.4g}"
        )
    print(
        "  † p from |Δz| outside [0.5, 4]; used p=2  "
        "  ‡ could not estimate p; used p=2"
    )


def _print_s6_gap_peak_report(
    *,
    bem_z: dict[float, complex],
    h5_gate: Path,
    h5_run: Path,
) -> None:
    print("\nS6 gap resonance report (1.0–1.5 kHz |z| peak, 1.25 kHz)")
    h5 = h5_gate if h5_gate.is_file() else h5_run
    if h5.is_file():
        freqs_band, z_map = _fdtd_in_band_z(h5)
        f_lo, f_hi = 1000.0, 1500.0
        mask = (freqs_band >= f_lo) & (freqs_band <= f_hi)
        if np.any(mask):
            fb = freqs_band[mask]
            zb = np.asarray([z_map[float(f)] for f in fb], dtype=_C128)
            j = int(np.argmax(np.abs(zb)))
            f_peak = float(fb[j])
            z_peak = complex(zb[j])
            print(
                f"  FDTD |z| peak in [{f_lo:g}, {f_hi:g}] Hz: "
                f"f={f_peak:.6g} Hz  |z|={abs(z_peak):.6g}"
            )
        else:
            print(f"  FDTD |z| peak: CHECK (no bins in [{f_lo:g}, {f_hi:g}] Hz)")
        z_125, f_u = bg.fdtd_z_at(h5, 1250.0)
        print(f"  FDTD z at 1.25 kHz (f_used={f_u:g} Hz): |z|={abs(z_125):.6g}")
    else:
        print("  FDTD: CHECK (no HDF5)")

    band = [f for f in bem_z if 1000.0 <= f <= 1500.0]
    if band:
        f_peak_b = max(band, key=lambda f: abs(bem_z[f]))
        print(
            f"  BEM |z| peak at solved freqs in band: "
            f"f={f_peak_b:g} Hz  |z|={abs(bem_z[f_peak_b]):.6g}"
        )
    else:
        print("  BEM |z| peak: CHECK (no solved freqs in 1.0–1.5 kHz)")
    if 1250.0 in bem_z:
        print(f"  BEM z at 1.25 kHz: |z|={abs(bem_z[1250.0]):.6g}")
    else:
        print("  BEM z at 1.25 kHz: CHECK (1250 Hz not solved)")


def _run_one_case(
    spec: _CaseSpec,
    args: argparse.Namespace,
) -> int:
    h_mm = float(args.h_mm)
    h_m = h_mm * 1e-3
    report_only = bool(getattr(args, "report_only", False))
    bem_epw = float(args.bem_epw)
    h5_path, npz_path, png_path = bg.artifact_paths(spec.key, h_mm, out_dir=_OUT)
    t0 = time.time()
    h_tag = bg.h_mm_tag(h_mm)
    print(
        f"\nC21 {spec.key.upper()} start  {spec.title}  "
        f"h={h_mm:g} mm ({h_tag})  bem_epw={bem_epw:g}  artifacts={h5_path.name}"
    )
    print(
        "world origin = [0.0, 0.0, 0.0] m  (world frame; "
        f"far-field points at R={_R_M:g} m from origin)"
    )
    if spec.h_gap is not None:
        print(
            f"BEM gap mesh  h_gap={spec.h_gap * 1e3:g} mm  gap_m={spec.gap_m:g} m  "
            f"(faces within 2·gap_m of other component)"
        )

    cfg_h_mm = _GATE_H_MM if report_only else h_mm
    cfg_h5 = _artifact_h5(spec.key, cfg_h_mm)
    cfg = _load_cfg(spec.json_name, h_m=cfg_h_mm * 1e-3, h5_path=cfg_h5)
    geometry = build_geometry(cfg)
    assert geometry is not None
    s_exact = float(geometry.radiators[0].area)
    a_m = _equiv_radius_m(s_exact)
    print(
        f"S_exact = {s_exact:.6g} m²  "
        f"(build_geometry radiators[0].area, driven {geometry.radiators[0].name!r})"
    )
    rho = float(cfg.air.rho)
    c = float(cfg.air.c)
    bem_freqs = bg.resolve_bem_freqs(args.bem_freqs, spec.bem_freqs)
    subset_reuse = bg.subset_reuse_compare(
        reuse_fdtd=bool(args.reuse_fdtd),
        freqs_arg=args.bem_freqs,
        requested=bem_freqs,
        full_default=spec.bem_freqs,
    )
    if subset_reuse:
        print(
            f"{spec.key.upper()} subset reuse  BEM freqs="
            f"{','.join(f'{f:g}' for f in bem_freqs)}  (skip gate table)"
        )

    est = dry_run_geom(cfg)
    bg.print_fdtd_preflight(est)

    if args.bem_dry_run:
        _bem_dry_run(cfg, spec, bem_freqs, c=c, epw=bem_epw)
        print(f"C21 {spec.key.upper()} end  elapsed {time.time() - t0:.1f} s")
        return 0

    if report_only:
        print(f"{spec.key.upper()}: --report-only (reuse FDTD HDF5 and BEM cache; no solves)")

    z_fdtd: dict[float, complex] = {}
    freqs_fd_band = np.empty(0, dtype=_F64)
    s_grid = float("nan")
    bg.print_result_frequency_api()
    if not args.skip_fdtd and not report_only:
        z_fdtd, freqs_fd_band, s_grid = bg.fdtd_run_or_load_z(
            cfg,
            h5_path,
            reuse_fdtd=args.reuse_fdtd,
            skip_fdtd=False,
            awake_label=f"step13e C21 {spec.key.upper()} FDTD",
            f_min=_F_MIN,
            f_max=_F_MAX,
            world_origin_note="[0, 0, 0] m",
        )
        print(f"S_FDTD / S_exact = {s_grid / s_exact:.6g}")

    bem_z: dict[float, complex] = {}
    bem_sols: dict[float, NeumannBmResult] = {}
    if report_only:
        bem_z, bem_sols = _load_bem_from_cache(
            cfg,
            spec,
            bem_freqs,
            rho=rho,
            c=c,
            s_exact=s_exact,
            max_gb=args.max_gb,
            epw=bem_epw,
        )
        print(
            f"BEM cache load: {len(bem_z)}/{len(bem_freqs)} frequencies "
            f"({','.join(f'{f:g}' for f in sorted(bem_z)) or 'none'})"
        )
    else:
        geom_prod = bg.bem_variant_geom(cfg)
        driven = bg.fdtd_driven_radiator_index(cfg)
        n_radiators = len(geom_prod.radiators)
        for f_hz in bem_freqs:
            out = _run_bem_frequency(
                cfg,
                spec,
                f_hz,
                rho=rho,
                c=c,
                s_exact=s_exact,
                max_gb=args.max_gb,
                epw=bem_epw,
                geom_bem=geom_prod,
                driven=driven,
                n_radiators=n_radiators,
            )
            if out is None:
                continue
            z_b, sol, _meta = out
            bem_z[f_hz] = z_b
            bem_sols[f_hz] = sol

    gate_freqs = tuple(sorted(bem_z))
    skipped = tuple(f for f in bem_freqs if f not in bem_z)
    print(
        f"gate uses BEM frequencies: {', '.join(f'{f:g}' for f in gate_freqs) or '(none)'}"
    )
    if skipped:
        print(f"skipped over --max-gb: {', '.join(f'{f:g}' for f in skipped)}")

    if report_only and spec.key == "s6":
        compare_freqs = gate_freqs
        gate_h5 = _resolve_gate_h5("s6", cfg_h5)
        _print_low_ka_report(
            "s6",
            gate_freqs,
            bem_z=bem_z,
            c=c,
            s_exact=s_exact,
            a_m=a_m,
        )
        h5_triple = {h: _artifact_h5("s6", h) for h in _S6_RICHARDSON_H_MM}
        if all(p.is_file() for p in h5_triple.values()):
            _print_s6_three_h_richardson(
                compare_freqs,
                bem_z=bem_z,
                h5_by_mm=h5_triple,
                h_mm_levels=_S6_RICHARDSON_H_MM,
            )
        else:
            missing = [h for h, p in h5_triple.items() if not p.is_file()]
            print(
                "\nS6 FDTD three-h Richardson report: CHECK "
                f"(missing h5 for h_mm={missing}; need {_S6_RICHARDSON_H_MM})"
            )
        h_fine, h5_fine = _resolve_finest_s6_h5()
        if h5_fine is not None and h_fine is not None and bem_z:
            _print_s6_alpha_scale_report(
                h5_fine,
                h_fine,
                bem_z=bem_z,
                gate_freqs=gate_freqs,
            )
        else:
            print("\nS6 alpha-scale report: CHECK (missing finest FDTD h5 or BEM cache)")
        _print_s6_gap_peak_report(bem_z=bem_z, h5_gate=gate_h5, h5_run=cfg_h5)
        print(f"C21 {spec.key.upper()} end  elapsed {time.time() - t0:.1f} s  (report-only)")
        return 0

    if report_only:
        print(f"C21 {spec.key.upper()} end  elapsed {time.time() - t0:.1f} s  (report-only)")
        return 0

    if subset_reuse:
        compare_freqs = tuple(f for f in bem_freqs if f in bem_z)
        table_freqs = np.asarray(compare_freqs, dtype=_F64)
    else:
        compare_freqs = gate_freqs
        table_freqs = np.asarray(
            sorted(set(freqs_fd_band.tolist()) | set(gate_freqs)),
            dtype=_F64,
        )
    if not args.skip_fdtd:
        for f in compare_freqs:
            if f not in z_fdtd and h5_path.is_file():
                zf, _ = bg.fdtd_z_at(h5_path, f)
                z_fdtd[f] = zf
    bg.print_z_table_fdtd_bem(table_freqs, z_fdtd=z_fdtd, z_bem=bem_z)

    far_pts = _far_points_for(spec.key)
    dual_m5, dual_m25, dual_printed = _print_dual_h_c9_report(
        spec.key,
        compare_freqs,
        bem_z=bem_z,
        bem_sols=bem_sols,
        far_pts=far_pts,
    )

    gate_h5 = _resolve_gate_h5(spec.key, h5_path)
    if dual_printed and dual_m25 is not None:
        max_ez = dual_m25.max_ez
        max_level_db = dual_m25.max_level_db
        max_dir_db = dual_m25.max_directivity_db
    elif not args.skip_fdtd and gate_h5.is_file():
        m_gate = _c9_metrics_at_h(
            gate_h5,
            compare_freqs,
            bem_z=bem_z,
            bem_sols=bem_sols,
            far_pts=far_pts,
        )
        if m_gate is not None:
            max_ez = m_gate.max_ez
            max_level_db = m_gate.max_level_db
            max_dir_db = m_gate.max_directivity_db
            if not dual_printed:
                tag = (
                    f"h={_GATE_H_MM:g} mm"
                    if gate_h5 != h5_path
                    else f"h={h_mm:g} mm"
                )
                print(f"\n{spec.key.upper()} FDTD field evaluation frame='world' ({tag})")
                for row in m_gate.rows:
                    f_hz, fd_f, ez, lvl_db, dir_db, fd_note = row
                    print(
                        f"  f={f_hz:g} Hz  FDTD f_used={fd_f:g} Hz ({fd_note})  "
                        f"e_z={ez:.4g}  directions |dB|={lvl_db:.4f}  "
                        f"directivity={dir_db:.4f} dB"
                    )
        else:
            max_ez = max_level_db = max_dir_db = 0.0
    else:
        max_ez = max_level_db = max_dir_db = 0.0

    _print_low_ka_report(
        spec.key,
        gate_freqs,
        bem_z=bem_z,
        c=c,
        s_exact=s_exact,
        a_m=a_m,
    )
    if spec.key == "s6" and not args.skip_fdtd:
        h5_triple = {h: _artifact_h5("s6", h) for h in _S6_RICHARDSON_H_MM}
        if all(p.is_file() for p in h5_triple.values()):
            _print_s6_three_h_richardson(
                compare_freqs,
                bem_z=bem_z,
                h5_by_mm=h5_triple,
                h_mm_levels=_S6_RICHARDSON_H_MM,
            )
        else:
            missing = [h for h, p in h5_triple.items() if not p.is_file()]
            print(
                "\nS6 FDTD three-h Richardson report: CHECK "
                f"(missing h5 for h_mm={missing}; need {_S6_RICHARDSON_H_MM})"
            )
        h_fine, h5_fine = _resolve_finest_s6_h5()
        if h5_fine is not None and h_fine is not None and bem_z:
            _print_s6_alpha_scale_report(
                h5_fine,
                h_fine,
                bem_z=bem_z,
                gate_freqs=gate_freqs,
            )
        else:
            print("\nS6 alpha-scale report: CHECK (missing finest FDTD h5 or BEM cache)")
        _print_s6_gap_peak_report(bem_z=bem_z, h5_gate=gate_h5, h5_run=h5_path)

    if subset_reuse:
        print(f"C21 {spec.key.upper()} end  elapsed {time.time() - t0:.1f} s")
        return 0

    gates: list[tuple[str, str, str | None]] = []
    z_lim = C9_TOL["z_rel"]
    lvl_lim = C9_TOL["on_axis_db"]
    di_lim = C9_TOL["directivity_db"]
    gate_h_note = (
        f" (h={_GATE_H_MM:g} mm FDTD)"
        if _artifact_h5(spec.key, _GATE_H_MM).is_file()
        else f" (h={h_mm:g} mm FDTD)"
    )
    if args.skip_fdtd or not bem_z:
        gates.append(("FDTD vs BEM e_z", "CHECK", "FDTD skipped or no BEM data"))
        gates.append(
            ("FDTD vs BEM direction levels dB", "CHECK", "FDTD skipped or no BEM data")
        )
        gates.append(
            ("FDTD vs BEM directivity dB", "CHECK", "FDTD skipped or no BEM data")
        )
    else:
        gates.append(
            bg.gate_row(f"FDTD vs BEM e_z <= {z_lim:.2%}{gate_h_note}", max_ez, z_lim)
        )
        gates.append(
            bg.gate_row(
                f"FDTD vs BEM listed directions <= {lvl_lim} dB{gate_h_note}",
                max_level_db,
                lvl_lim,
            )
        )
        gates.append(
            bg.gate_row(
                f"FDTD vs BEM directivity <= {di_lim} dB{gate_h_note}",
                max_dir_db,
                di_lim,
            )
        )
    if dual_printed and dual_m5 is not None:
        gates.append(
            (
                f"FDTD h={_REPORT_H_MM:g} mm vs BEM e_z (report)",
                "report",
                f"max e_z={dual_m5.max_ez:.4g}",
            )
        )

    fq_fd = np.asarray(sorted(z_fdtd), dtype=_F64)
    zf_arr = np.asarray([z_fdtd[float(f)] for f in fq_fd], dtype=_C128)
    fq_bm = np.asarray(sorted(bem_z), dtype=_F64)
    zb_arr = np.asarray([bem_z[float(f)] for f in fq_bm], dtype=_C128)
    bg.save_gate_npz(
        npz_path,
        freqs_fd=fq_fd,
        z_fd=zf_arr,
        freqs_bem=fq_bm,
        z_bm=zb_arr,
        scalars={
            "h_mm": h_mm,
            "h_m": h_m,
            "a_eq_m": a_m,
            "s_exact_m2": s_exact,
            "s_grid_m2": s_grid,
            "s_ratio_fdtd": s_grid / s_exact,
            "max_ez_fd_bem": max_ez,
            "max_level_db": max_level_db,
            "max_directivity_db": max_dir_db,
        },
        split_complex=True,
    )

    bg.gate_table(f"C21 {spec.key.upper()}", gates)
    bg.save_simple_png(
        png_path,
        sorted(z_fdtd),
        z_fdtd,
        sorted(bem_z),
        bem_z,
        title=f"C21 {spec.key.upper()} |z| FDTD vs BEM",
    )
    print(f"Wrote {npz_path}  {png_path}")
    print(f"C21 {spec.key.upper()} end  elapsed {time.time() - t0:.1f} s")
    return 0 if all(s == "PASS" for _, s, _ in gates if s not in ("report",)) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="C21 S5/S6 platform and down-fire gate")
    parser.add_argument(
        "--case",
        choices=("s5", "s6", "both"),
        default="both",
        help="Run S5, S6, or both sequentially (default: both)",
    )
    bg.add_bem_gate_cli(parser, default_h_mm=_GATE_H_MM, default_bem_epw=bg.BEM_EPW)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Skip FDTD and BEM solves; load existing HDF5 and BEM cache (S6 reports)",
    )
    args = parser.parse_args()

    t_start = datetime.now()
    print(f"C21 start  {t_start.isoformat(timespec='seconds')}")

    cases: list[_CaseSpec]
    if args.case == "both":
        cases = [_CASES["s5"], _CASES["s6"]]
    else:
        cases = [_CASES[args.case]]

    exit_code = 0
    with bg.caffeinate_session():
        try:
            _OUT.mkdir(parents=True, exist_ok=True)
            bg.BEM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            for spec in cases:
                code = _run_one_case(spec, args)
                if args.bem_dry_run:
                    continue
                exit_code = max(exit_code, code)
        finally:
            t_end = datetime.now()
            print(f"C21 end  {t_end.isoformat(timespec='seconds')}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())