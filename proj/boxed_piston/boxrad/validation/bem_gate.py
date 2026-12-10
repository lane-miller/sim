"""Shared BEM validation gate helpers for step-13 showcases."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from boxrad import Result
from boxrad.config import Config
from boxrad.geomrun import dry_run_geom, prepare_geom_run
from boxrad.post.bem_ref import (
    BemMeshData,
    NeumannBmResult,
    bem_geometry,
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
from boxrad.runner import keep_awake, run

_F64 = np.float64
_C128 = np.complex128

DEFAULT_H_MM = 5.0
DEFAULT_MAX_GB = 3.0
R_FAR_M = 2.0

BEM_EPW = 8
BEM_H_MAX = 0.020
BEM_H_RAD = 0.005
BEM_TOL_M = 2.5e-4
BEM_ANGULAR_DEG = 10.0
BEM_MESH_CACHE_VER = 1

STANDARD_BEM_FREQS_HZ = (300.0, 500.0, 1000.0, 2000.0, 3000.0)
END_CORRECTION_REF = 0.6133
END_CORRECTION_TOL_REL = 0.05

_PKG = Path(__file__).resolve().parents[2]
SHOWCASE_OUT = _PKG / "showcase" / "out"
BEM_CACHE_DIR = SHOWCASE_OUT / "bem_cache"


def h_mm_tag(h_mm: float) -> str:
    """Filename token for grid spacing (5.0 → ``h5p0``, 2.5 → ``h2p5``, 1.6667 → ``h1p667``)."""
    h_mm = float(h_mm)
    q = int(round(h_mm * 1000.0))
    whole = q // 1000
    frac = q % 1000
    if frac == 0:
        return f"h{whole}p0"
    frac_s = f"{frac}".rstrip("0")
    return f"h{whole}p{frac_s}"


def artifact_paths(case_stem: str, h_mm: float, *, out_dir: Path | None = None) -> tuple[Path, Path, Path]:
    out = out_dir or SHOWCASE_OUT
    tag = h_mm_tag(h_mm)
    stem = f"{case_stem}_{tag}"
    return out / f"{stem}.h5", out / f"{stem}.npz", out / f"{stem}.png"


def caffeinate() -> subprocess.Popen | None:
    try:
        return subprocess.Popen(["caffeinate", "-dimsu"])
    except OSError:
        return None


@contextmanager
def caffeinate_session():
    proc = caffeinate()
    try:
        yield proc
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=5)


def config_dict_for_compare(cfg: Config) -> dict[str, Any]:
    d = cfg.to_dict()
    out = d.get("output")
    if isinstance(out, dict):
        out = dict(out)
        out.pop("path", None)
        d["output"] = out
    return d


def h5_config_matches(h5: Path, cfg: Config) -> bool:
    if not h5.is_file():
        return False
    try:
        with Result(h5) as r:
            stored = config_dict_for_compare(r.config)
        return stored == config_dict_for_compare(cfg)
    except OSError:
        return False


def wrap_phase_deg(ph: np.ndarray | float) -> np.ndarray | float:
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


def field_errors(p_ref: np.ndarray, p_cmp: np.ndarray) -> tuple[float, float]:
    """Max |dB| and |deg| over aligned complex arrays."""
    ref = np.asarray(p_ref, dtype=_C128)
    cmp = np.asarray(p_cmp, dtype=_C128)
    if ref.shape != cmp.shape:
        raise ValueError(f"field shape mismatch {ref.shape} vs {cmp.shape}")
    big = np.abs(ref) >= 1e-30
    if not np.any(big):
        return 0.0, 0.0
    ratio = cmp[big] / ref[big]
    edb = np.abs(20.0 * np.log10(np.abs(ratio)))
    eph = np.abs(wrap_phase_deg(np.rad2deg(np.angle(ratio))))
    return float(np.max(edb)), float(np.max(eph))


def z_rel_fd_bem(z_fd: complex, z_bem: complex) -> float:
    zb = complex(z_bem)
    return abs(complex(z_fd) - zb) / max(abs(zb), 1e-30)


def gate_table(title: str, rows: list[tuple[str, str, str | None]]) -> None:
    print(f"\n{title}")
    for label, status, reason in rows:
        print(f"  {label:<40} {status}")
        if status == "CHECK" and reason:
            print(f"    reason: {reason}")


def gate_row(
    label: str,
    value: float,
    limit: float,
    *,
    higher_is_bad: bool = True,
) -> tuple[str, str, str | None]:
    if higher_is_bad:
        ok = value <= limit
        reason = None if ok else f"{value:.4g} exceeds limit {limit:.4g}"
    else:
        ok = value >= limit
        reason = None if ok else f"{value:.4g} below limit {limit:.4g}"
    return label, "PASS" if ok else "CHECK", reason


def parse_bem_freqs_csv(s: str) -> tuple[float, ...]:
    """Parse a comma-separated list of frequencies in Hz."""
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise ValueError("empty --bem-freqs list")
    return tuple(float(p) for p in parts)


def resolve_bem_freqs(
    freqs_arg: str | None,
    default: Sequence[float],
) -> tuple[float, ...]:
    if freqs_arg is None:
        return tuple(float(f) for f in default)
    return parse_bem_freqs_csv(freqs_arg)


def bem_freqs_proper_subset(requested: Sequence[float], full: Sequence[float]) -> bool:
    rs = {float(f) for f in requested}
    fs = {float(f) for f in full}
    return bool(rs) and rs < fs


def subset_reuse_compare(
    *,
    reuse_fdtd: bool,
    freqs_arg: str | None,
    requested: Sequence[float],
    full_default: Sequence[float],
) -> bool:
    """True when reusing FDTD and ``--bem-freqs`` names a proper subset of the script list."""
    if not reuse_fdtd or freqs_arg is None:
        return False
    return bem_freqs_proper_subset(requested, full_default)


def add_bem_gate_cli(
    parser: Any,
    *,
    default_h_mm: float = DEFAULT_H_MM,
    default_bem_epw: float = BEM_EPW,
) -> None:
    parser.add_argument("--bem-dry-run", action="store_true", help="Build BEM meshes only")
    parser.add_argument(
        "--max-gb",
        type=float,
        default=DEFAULT_MAX_GB,
        help="Skip BEM solves above this budget",
    )
    parser.add_argument("--skip-fdtd", action="store_true", help="Skip FDTD (BEM-only)")
    parser.add_argument(
        "--reuse-fdtd",
        action="store_true",
        help="Reuse existing FDTD HDF5 when stored config matches",
    )
    parser.add_argument(
        "--h-mm",
        type=float,
        default=default_h_mm,
        help=f"FDTD cell size in mm (default {default_h_mm:g})",
    )
    parser.add_argument(
        "--bem-epw",
        type=float,
        default=default_bem_epw,
        help=f"Elements per wavelength for BEM mesh (default {default_bem_epw:g})",
    )
    parser.add_argument(
        "--bem-freqs",
        type=str,
        default=None,
        metavar="HZ,...",
        help="Comma-separated BEM frequencies in Hz (default: script frequency list)",
    )


def print_result_frequency_api() -> None:
    print(
        "\nResult frequency API: z(f=None) reads HDF5 results/zrad and returns "
        "(attrs['f'], z) — the stored log-spaced finalize grid (100 points/decade). "
        "z(f) and field(points, f) take arbitrary f inside band and evaluate exact "
        "discrete spectra (no nearest-bin interpolation)."
    )


def mask_fdtd_band(f_hz: np.ndarray, f_min: float, f_max: float) -> np.ndarray:
    return (f_hz >= f_min) & (f_hz <= f_max)


def resolve_fdtd_f(r: Result, f_req: float) -> tuple[float, str]:
    """Pick frequency for FDTD field/z: arbitrary-f DFT in band, else nearest stored bin."""
    f_req = float(f_req)
    f_min, f_max = r.band
    if f_min <= f_req <= f_max:
        return f_req, "exact DFT"
    f_stored, _ = r.z()
    j = int(np.argmin(np.abs(f_stored - f_req)))
    f_use = float(f_stored[j])
    return f_use, f"nearest zrad bin {f_use:.6g} Hz"


def p_mag_db_phase_deg(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p, dtype=_C128).ravel()
    mag = np.abs(p)
    mag = np.maximum(mag, 1e-300)
    return (20.0 * np.log10(mag)).astype(_F64), np.rad2deg(np.angle(p)).astype(_F64)


def print_field_table(
    f_hz: float,
    thetas_deg: np.ndarray,
    *,
    p_an: np.ndarray,
    p_fd: np.ndarray | None,
    p_bm: np.ndarray | None,
    fdtd_f_used: float | None = None,
    fdtd_f_note: str | None = None,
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
    db_an, ph_an = p_mag_db_phase_deg(p_an)
    db_fd = ph_fd = None
    if p_fd is not None:
        db_fd, ph_fd = p_mag_db_phase_deg(p_fd)
    db_bm = ph_bm = None
    if p_bm is not None:
        db_bm, ph_bm = p_mag_db_phase_deg(p_bm)
    for i, deg in enumerate(thetas_deg):
        fd_db_s = fd_ph_s = edb_fd_s = eph_fd_s = "—"
        if db_fd is not None and ph_fd is not None and p_fd is not None:
            edb, eph = field_errors(np.asarray([p_an[i]]), np.asarray([p_fd[i]]))
            fd_db_s = f"{db_fd[i]:.3f}"
            fd_ph_s = f"{ph_fd[i]:.2f}"
            edb_fd_s = f"{edb:.3f}"
            eph_fd_s = f"{eph:.2f}"
        bm_db_s = bm_ph_s = edb_bm_s = eph_bm_s = "—"
        if db_bm is not None and ph_bm is not None and p_bm is not None:
            edb, eph = field_errors(np.asarray([p_an[i]]), np.asarray([p_bm[i]]))
            bm_db_s = f"{db_bm[i]:.3f}"
            bm_ph_s = f"{ph_bm[i]:.2f}"
            edb_bm_s = f"{edb:.3f}"
            eph_bm_s = f"{eph:.2f}"
        print(
            f"  {float(deg):7.1f}  {db_an[i]:10.3f}  {ph_an[i]:8.2f}  "
            f"{fd_db_s:>10}  {fd_ph_s:>8}  {edb_fd_s:>8}  {eph_fd_s:>7}  "
            f"{bm_db_s:>10}  {bm_ph_s:>8}  {edb_bm_s:>8}  {eph_bm_s:>7}"
        )


def print_fdtd_preflight(est: dict[str, Any]) -> None:
    n_cells = int(np.prod(est["grid_shape"]))
    print(
        f"preflight  grid={est['grid_shape']}  n_cells={n_cells}  "
        f"n_steps={est['n_steps']}  h={est['h']:.6g} m  "
        f"wall_est={est['wall_time_s_est']:.3g} s  n_wet={est['n_wet']}"
    )


def far_points(theta_deg: tuple[float, ...] | list[float], *, r_m: float = R_FAR_M) -> tuple[np.ndarray, np.ndarray]:
    pts = []
    thetas = []
    for deg in theta_deg:
        th = math.radians(deg)
        pts.append([r_m * math.sin(th), 0.0, r_m * math.cos(th)])
        thetas.append(th)
    return np.asarray(pts, dtype=_F64), np.asarray(thetas, dtype=_F64)


def bem_mesh_max_edge(bem: BemMeshData) -> float:
    v = np.asarray(bem.vertices, dtype=_F64)
    t = np.asarray(bem.triangles, dtype=np.int64)
    v0 = v[t[:, 0]]
    v1 = v[t[:, 1]]
    v2 = v[t[:, 2]]
    e01 = np.linalg.norm(v1 - v0, axis=-1)
    e12 = np.linalg.norm(v2 - v1, axis=-1)
    e20 = np.linalg.norm(v0 - v2, axis=-1)
    return float(np.max(np.maximum(np.maximum(e01, e12), e20)))


def bem_mesh_sha(bem: BemMeshData) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(bem.vertices, dtype=_F64).tobytes())
    h.update(np.asarray(bem.triangles, dtype=np.int64).tobytes())
    h.update(np.asarray(bem.w_t, dtype=_F64).tobytes())
    h.update(np.asarray(bem.radiator_id, dtype=np.int32).tobytes())
    h.update(str(BEM_MESH_CACHE_VER).encode())
    return h.hexdigest()


def fdtd_driven_radiator_index(cfg: Config) -> int:
    """Radiator index driven in a standard single ``geomrun`` FDTD solve."""
    return 0


def bem_cache_path(
    case_id: str,
    mesh_sha: str,
    f_hz: float,
    *,
    cache_dir: Path | None = None,
    epw: float = BEM_EPW,
    h_rad: float = BEM_H_RAD,
    bem_tol_m: float = BEM_TOL_M,
    bem_angular_deg: float = BEM_ANGULAR_DEG,
    driven: int = 0,
    n_radiators: int | None = None,
) -> Path:
    cache = cache_dir or BEM_CACHE_DIR
    payload = {
        "case": case_id,
        "mesh_sha": mesh_sha,
        "f_hz": round(float(f_hz), 8),
        "epw": float(epw),
        "h_rad": float(h_rad),
        "h_max": BEM_H_MAX,
        "bem_tol_m": float(bem_tol_m),
        "bem_angular_deg": float(bem_angular_deg),
    }
    if n_radiators is not None and int(n_radiators) > 1:
        payload["driven"] = int(driven)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]
    return cache / f"{case_id}_{digest}.npz"


def bem_variant_geom(
    cfg: Config,
    *,
    bem_tol_m: float = BEM_TOL_M,
    bem_angular_deg: float = BEM_ANGULAR_DEG,
) -> Any:
    return bem_geometry(cfg, bem_tol_m=bem_tol_m, bem_angular_deg=bem_angular_deg)


def bem_dry_run_loop(
    cfg: Config,
    freqs_hz: Sequence[float],
    *,
    c: float,
    epw: float = BEM_EPW,
    h_rad: float = BEM_H_RAD,
    geom_bem: Any | None = None,
) -> None:
    if geom_bem is None:
        geom_bem = bem_variant_geom(cfg)
    for f_hz in freqs_hz:
        h_target = h_target_from_frequency(f_hz, c, epw=epw, h_max=BEM_H_MAX)
        bem = mesh_from_geometry(geom_bem, f_hz, epw=epw, h_max=BEM_H_MAX, h_rad=h_rad)
        max_edge = bem_mesh_max_edge(bem)
        gb = memory_estimate(bem) / 1e9
        t_est = time_estimate_s(bem)
        print(
            f"BEM mesh f={f_hz:g} Hz  n_tri={bem.n_tri}  n_dof={bem.n_dof}  "
            f"GB={gb:.3f}  t_est={t_est:.2f} s  "
            f"max_edge/h_target={max_edge / h_target:.4g}  "
            f"max_aspect_ratio={bem.max_aspect_ratio:.4g}"
        )


def run_bem_frequency(
    cfg: Config,
    case_id: str,
    f_hz: float,
    *,
    rho: float,
    c: float,
    a_exact: float,
    h_rad: float,
    bem_tol_m: float,
    bem_angular_deg: float,
    max_gb: float,
    epw: float = BEM_EPW,
    geom_bem: Any | None = None,
    after_solve: Callable[[complex, float], None] | None = None,
    reference_z: Callable[[float], complex] | None = None,
    cache_dir: Path | None = None,
    driven: int | None = None,
) -> tuple[complex, NeumannBmResult, dict[str, Any]] | None:
    """Solve or load one BEM frequency; return None if over memory budget."""
    if geom_bem is None:
        geom_bem = bem_variant_geom(cfg, bem_tol_m=bem_tol_m, bem_angular_deg=bem_angular_deg)
    driven_idx = fdtd_driven_radiator_index(cfg) if driven is None else int(driven)
    n_radiators = len(geom_bem.radiators)
    h_target = h_target_from_frequency(f_hz, c, epw=epw, h_max=BEM_H_MAX)
    bem = mesh_from_geometry(geom_bem, f_hz, epw=epw, h_max=BEM_H_MAX, h_rad=h_rad)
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
    mesh_sha = bem_mesh_sha(bem)
    path = bem_cache_path(
        case_id,
        mesh_sha,
        f_hz,
        cache_dir=cache_dir,
        epw=epw,
        h_rad=h_rad,
        bem_tol_m=bem_tol_m,
        bem_angular_deg=bem_angular_deg,
        driven=driven_idx,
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
                    driven=driven_idx,
                )
                meta["from_cache"] = True
                meta["assemble_s"] = 0.0
                meta["n_dof"] = int(cached["n_dof"])
        except (ValueError, KeyError, TypeError, OSError):
            sol = None
            z_b = None

    if sol is None:
        sol = solve(bem, f_hz, rho=rho, c=c, vn_P0=1.0, driven=driven_idx)
        stats = sol.stats
        assert stats is not None
        meta["assemble_s"] = float(stats.assemble_s)
        meta["n_dof"] = int(stats.n_dofs)
        print(
            f"BEM f={f_hz:g} Hz  n_dof={stats.n_dofs}  "
            f"assemble={stats.assemble_s:.2f}s  solve={stats.solve_s:.2f}s"
        )
        z_b = zrad_weighted(bem, sol, driven=driven_idx)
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

    s_bem = bem_radiator_s_eff(bem, driven=driven_idx)
    meta["s_ratio"] = s_bem / a_exact
    if reference_z is not None:
        z_an = reference_z(float(f_hz))
        meta["ez"] = abs(z_b - z_an) / abs(z_an)
    print(f"S_BEM / S_exact = {meta['s_ratio']:.6g}")
    if after_solve is not None:
        after_solve(z_b, float(meta["s_ratio"]))
    return z_b, sol, meta


def fdtd_run_or_load_z(
    cfg: Config,
    h5_path: Path,
    *,
    reuse_fdtd: bool,
    skip_fdtd: bool,
    awake_label: str,
    f_min: float,
    f_max: float,
    world_origin_note: str = "case reference",
) -> tuple[dict[float, complex], np.ndarray, float]:
    """Return z_fdtd dict, in-band frequency grid, s_grid (nan if skipped)."""
    z_fdtd: dict[float, complex] = {}
    freqs_fd_band = np.empty(0, dtype=_F64)
    s_grid = float("nan")
    if skip_fdtd:
        return z_fdtd, freqs_fd_band, s_grid
    if reuse_fdtd and h5_config_matches(h5_path, cfg):
        print(f"reusing {h5_path}")
    else:
        print("FDTD run …")
        prepare_geom_run(cfg)
        with keep_awake(awake_label):
            run(cfg, out_path=h5_path, progress=True)
    with Result(h5_path, frame="world") as r:
        assert r.frame_default == "world"
        print(
            f"FDTD Result frame_default='world' (world origin = {world_origin_note})"
        )
        s_grid = float(r.S_grid)
        freqs_fd, z_arr = r.z()
        mask = mask_fdtd_band(freqs_fd, f_min, f_max)
        freqs_fd_band = np.asarray(freqs_fd[mask], dtype=_F64)
        z_band = np.asarray(z_arr[mask], dtype=_C128)
        for f, z in zip(freqs_fd_band, z_band, strict=True):
            z_fdtd[float(f)] = np.asarray(z, dtype=_C128).reshape(()).item()
        print(
            f"FDTD z grid: {int(freqs_fd.size)} bins total, "
            f"{int(freqs_fd_band.size)} in [{f_min}, {f_max}] Hz"
        )
    return z_fdtd, freqs_fd_band, s_grid


def fdtd_z_at(h5: Path, f_hz: float) -> tuple[complex, float]:
    with Result(h5, frame="world") as r:
        f_use, _ = resolve_fdtd_f(r, f_hz)
        _, z_arr = r.z(f_use)
        zf = np.asarray(z_arr, dtype=_C128).reshape(()).item()
        return zf, f_use


def print_z_table_analytic(
    freqs: np.ndarray,
    *,
    c: float,
    z_fdtd: dict[float, complex],
    z_bem: dict[float, complex],
    z_analytic: Callable[[float], complex],
) -> None:
    print("\nz (|z| analytic, FDTD, BEM; relative errors vs analytic)")
    print(f"  {'f_Hz':>10}  {'|z_an|':>12}  {'|z_fd|':>12}  {'e_z_fd':>10}  {'|z_bm|':>12}  {'e_z_bm':>10}")
    for f_hz in freqs:
        f = float(f_hz)
        z_an = z_analytic(f)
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


def print_z_table_fdtd_bem(
    freqs: np.ndarray,
    *,
    z_fdtd: dict[float, complex],
    z_bem: dict[float, complex],
) -> None:
    print("\nz (|z| FDTD, BEM; e_z = |z_F−z_B|/|z_B|)")
    print(f"  {'f_Hz':>10}  {'|z_fd|':>12}  {'|z_bm|':>12}  {'e_z':>10}")
    for f_hz in freqs:
        f = float(f_hz)
        zf_s = "—"
        zb_s = "—"
        ez_s = "—"
        if f in z_fdtd and f in z_bem:
            zf = z_fdtd[f]
            zb = z_bem[f]
            zf_s = f"{abs(zf):.6g}"
            zb_s = f"{abs(zb):.6g}"
            ez_s = f"{z_rel_fd_bem(zf, zb):.4g}"
        print(f"  {f:10.4g}  {zf_s:>12}  {zb_s:>12}  {ez_s:>10}")


def directivity_db_max(p_fd: np.ndarray, p_bm: np.ndarray) -> float:
    """Max |dB| of normalized patterns (on-axis = index 0)."""
    p_fd = np.asarray(p_fd, dtype=_C128).ravel()
    p_bm = np.asarray(p_bm, dtype=_C128).ravel()
    n_fd = p_fd / p_fd[0]
    n_bm = p_bm / p_bm[0]
    ratio = n_fd / n_bm
    return float(np.max(np.abs(20.0 * np.log10(np.abs(ratio)))))


def freqs_from_ka(ka_vals: tuple[float, ...], *, c: float, a_m: float) -> tuple[float, ...]:
    return tuple(float(ka) * c / (2.0 * math.pi * a_m) for ka in ka_vals)


def fit_end_correction(
    ka: np.ndarray,
    z: np.ndarray,
    *,
    ka_max: float = 0.3,
) -> tuple[float, float]:
    """Least-squares fit Im z/(ka) = delta/a + b·(ka)² over ka ≤ ka_max."""
    ka = np.asarray(ka, dtype=_F64).ravel()
    z = np.asarray(z, dtype=_C128).ravel()
    mask = ka <= ka_max + 1e-12
    if np.sum(mask) < 2:
        raise ValueError("need at least two ka samples for end-correction fit")
    ka_m = ka[mask]
    z_m = z[mask]
    y = np.imag(z_m) / ka_m
    X = np.column_stack([np.ones_like(ka_m), ka_m**2])
    coeff = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(coeff[0]), float(coeff[1])


def re_stiffness_at_lowest_ka(ka: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    ka = np.asarray(ka, dtype=_F64).ravel()
    z = np.asarray(z, dtype=_C128).ravel()
    j = int(np.argmin(ka))
    denom = ka[j] ** 2 / 4.0
    return float(ka[j]), float(np.real(z[j]) / denom)


def save_gate_npz(
    path: Path,
    *,
    freqs_fd: np.ndarray,
    z_fd: np.ndarray,
    freqs_bem: np.ndarray,
    z_bm: np.ndarray,
    scalars: dict[str, float],
    split_complex: bool = True,
) -> None:
    arrays: dict[str, np.ndarray] = {k: np.asarray(v) for k, v in scalars.items()}
    arrays["freqs_fd_hz"] = np.asarray(freqs_fd, dtype=_F64)
    arrays["freqs_bem_hz"] = np.asarray(freqs_bem, dtype=_F64)
    if split_complex:
        zf = np.asarray(z_fd, dtype=_C128)
        zb = np.asarray(z_bm, dtype=_C128)
        arrays["z_fdtd_re"] = zf.real.astype(_F64)
        arrays["z_fdtd_im"] = zf.imag.astype(_F64)
        arrays["z_bem_re"] = zb.real.astype(_F64)
        arrays["z_bem_im"] = zb.imag.astype(_F64)
    else:
        arrays["z_fdtd"] = np.asarray(z_fd, dtype=_C128)
        arrays["z_bem"] = np.asarray(z_bm, dtype=_C128)
    np.savez(path, **arrays)


def print_bem_study(rows: list[tuple[str, dict[str, Any]]], *, study_f_hz: float) -> None:
    print(f"\n--bem-study at {study_f_hz:g} Hz")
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


def save_simple_png(
    path: Path,
    freqs_fd: list[float],
    z_fdtd: dict[float, complex],
    freqs_bem: list[float],
    z_bem: dict[float, complex],
    *,
    analytic_curve: Callable[[float], float] | None = None,
    f_analytic: np.ndarray | None = None,
    title: str = "",
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    if z_fdtd and freqs_fd:
        ax.semilogx(
            freqs_fd,
            [abs(z_fdtd[f]) for f in freqs_fd],
            linewidth=0.8,
            label="|z| FDTD",
        )
    if z_bem and freqs_bem:
        ax.semilogx(
            freqs_bem,
            [abs(z_bem[f]) for f in freqs_bem],
            linestyle="None",
            marker="s",
            label="BEM (solved frequencies)",
        )
    if analytic_curve is not None and f_analytic is not None:
        ax.semilogx(
            f_analytic,
            [analytic_curve(float(f)) for f in f_analytic],
            "--",
            label="|z| analytic",
        )
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|z|")
    if title:
        ax.set_title(title)
    ax.legend()
    ax.grid(True, which="both", ls=":")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)