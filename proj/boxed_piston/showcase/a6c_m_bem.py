#!/usr/bin/env python3
"""Step A6c-1 gate M: m_cyl.json cylinder end-piston — FDTD (ppw 12 at 20 kHz) vs BEM at C9_TOL."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
_OUT = Path(__file__).resolve().parent / "out"
_CASE = "m"
_CONFIG = _PKG / "configs" / "showcase" / "m_cyl.json"

sys.path.insert(0, str(_PKG))

from boxrad import Result  # noqa: E402
from boxrad.config import Config  # noqa: E402
from boxrad.config import derive  # noqa: E402
from boxrad.geomrun import dry_run_geom  # noqa: E402
from boxrad.post.bem_ref import NeumannBmResult  # noqa: E402
from boxrad.validation.bem_gate import BEM_ANGULAR_DEG, BEM_H_RAD, BEM_TOL_M  # noqa: E402
from boxrad.validation import bem_gate as bg  # noqa: E402
from boxrad.validation.tolerances import C9_TOL  # noqa: E402

_F64 = np.float64
_C128 = np.complex128

_F_MIN = 50.0
_F_MAX = 20000.0
_DIR_DEG = (0.0, 45.0, 90.0, 135.0, 180.0)
_H_EXPECT = 343.0 / 20000.0 / 12.0
_S_BEM_S_RATIO_MAX_OFF = 0.005


def _load_cfg(h5_path: Path) -> Config:
    raw = _CONFIG.read_text(encoding="utf-8")
    cfg = Config.from_dict(
        {**Config.from_json(raw).to_dict(), "output": {"path": str(h5_path)}}
    )
    return cfg


def _parse_csv(s: str) -> tuple[float, ...]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise ValueError("empty CSV list")
    return tuple(float(p) for p in parts)


def _parse_bem_epw(s: str, n_freqs: int) -> tuple[float, ...]:
    vals = _parse_csv(s)
    if len(vals) == 1:
        return vals * n_freqs
    if len(vals) != n_freqs:
        raise ValueError(
            f"--bem-epw has {len(vals)} values but --bem-freqs has {n_freqs}; "
            "give one value (broadcast) or a matching count"
        )
    return vals


def main() -> int:
    parser = argparse.ArgumentParser(description="A6c gate M: m_cyl cylinder, FDTD vs BEM")
    parser.add_argument("--bem-dry-run", action="store_true", help="Build BEM meshes only")
    parser.add_argument("--max-gb", type=float, default=bg.DEFAULT_MAX_GB, help="Skip BEM solves above this budget")
    parser.add_argument("--skip-fdtd", action="store_true", help="Skip FDTD (BEM-only)")
    parser.add_argument("--reuse-fdtd", action="store_true", help="Reuse existing FDTD HDF5 when stored config matches")
    parser.add_argument("--fdtd-only", action="store_true", help="Run/load FDTD, print pickup gate, exit before any BEM")
    parser.add_argument(
        "--bem-freqs", type=str, default="3000,5000", metavar="HZ,...",
        help="Comma-separated BEM frequencies in Hz (default 3000,5000)",
    )
    parser.add_argument(
        "--bem-epw", type=str, default="8,6", metavar="N,...",
        help="Comma-separated elements-per-wavelength, one per --bem-freqs or a single "
        "broadcast value (default 8,6)",
    )
    args = parser.parse_args()

    bem_freqs = _parse_csv(args.bem_freqs)
    if len(set(bem_freqs)) != len(bem_freqs) and not args.bem_dry_run:
        raise ValueError("duplicate --bem-freqs values are allowed only with --bem-dry-run")
    bem_epw = _parse_bem_epw(args.bem_epw, len(bem_freqs))

    h5_path, npz_path, png_path = bg.artifact_paths(_CASE, 0.0, out_dir=_OUT)
    # artifact_paths tags by h_mm; h is fixed by config (ppw=12, f_max=20000), so
    # compute the real h_mm up front and re-derive the artifact paths with it.
    cfg_probe = _load_cfg(h5_path)
    derived = derive(cfg_probe)
    h = float(derived.h)
    if abs(h - _H_EXPECT) > 1e-12 * abs(_H_EXPECT):
        raise AssertionError(f"derived h={h:.12g} m != expected {_H_EXPECT:.12g} m")
    h_mm = h * 1e3
    print(f"derived h = {h:.9g} m = {h_mm:.6g} mm")
    h5_path, npz_path, png_path = bg.artifact_paths(_CASE, h_mm, out_dir=_OUT)
    print(f"artifact paths: {h5_path}  {npz_path}  {png_path}")

    cfg = _load_cfg(h5_path)
    rho = float(cfg.air.rho)
    c = float(cfg.air.c)

    t0 = time.time()
    print(
        f"A6c M start  config={_CONFIG.name}  h={h_mm:g} mm  "
        f"bem_freqs={','.join(f'{f:g}' for f in bem_freqs)}  "
        f"bem_epw={','.join(f'{e:g}' for e in bem_epw)}"
    )

    with bg.caffeinate_session():
        try:
            _OUT.mkdir(parents=True, exist_ok=True)
            bg.BEM_CACHE_DIR.mkdir(parents=True, exist_ok=True)

            est = dry_run_geom(cfg)
            bg.print_fdtd_preflight(est)

            if args.bem_dry_run:
                for f_hz, epw in zip(bem_freqs, bem_epw, strict=True):
                    bg.bem_dry_run_loop(cfg, (f_hz,), c=c, epw=epw, h_rad=BEM_H_RAD)
                return 0

            z_fdtd: dict[float, complex] = {}
            s_grid = float("nan")
            bg.print_result_frequency_api()
            if not args.skip_fdtd:
                z_fdtd, _freqs_fd_band, s_grid = bg.fdtd_run_or_load_z(
                    cfg,
                    h5_path,
                    reuse_fdtd=args.reuse_fdtd,
                    skip_fdtd=False,
                    awake_label="A6c M FDTD",
                    f_min=_F_MIN,
                    f_max=_F_MAX,
                    world_origin_note="case reference",
                )

            gates: list[tuple[str, str, str | None]] = []

            pickup_per_rad: list[int] = []
            pickup_source = "unknown"
            if h5_path.is_file():
                with Result(h5_path, frame="world") as r:
                    acc = r.accuracy
                    pickup_per_rad = list(acc.get("pickup_order_per_radiator", []))
                    pickup_source = str(acc.get("pickup_order_source", "unknown"))
                print(f"pickup_order_per_radiator = {pickup_per_rad}")
                print(f"pickup_order_source = {pickup_source}")
                gates.append(
                    ("pickup order == [2]", "PASS" if pickup_per_rad == [2] else "CHECK", None)
                )
            else:
                gates.append(("pickup order == [2]", "CHECK", "no FDTD HDF5"))

            if args.fdtd_only:
                bg.gate_table("A6c M (FDTD only)", gates)
                print("A6c M: --fdtd-only, stopping before BEM")
                return 0

            far_pts, _far_th = bg.far_points(_DIR_DEG)

            geom_prod = bg.bem_variant_geom(cfg)
            s_exact = float(geom_prod.radiators[0].area)
            bem_z: dict[float, complex] = {}
            bem_sols: dict[float, NeumannBmResult] = {}
            bem_n_tri: dict[float, int] = {}
            skipped: list[float] = []
            for f_hz, epw in zip(bem_freqs, bem_epw, strict=True):
                out = bg.run_bem_frequency(
                    cfg,
                    _CASE,
                    f_hz,
                    rho=rho,
                    c=c,
                    a_exact=s_exact,
                    h_rad=BEM_H_RAD,
                    bem_tol_m=BEM_TOL_M,
                    bem_angular_deg=BEM_ANGULAR_DEG,
                    max_gb=args.max_gb,
                    epw=epw,
                    geom_bem=geom_prod,
                )
                if out is None:
                    skipped.append(f_hz)
                    continue
                z_b, sol, meta = out
                s_ratio = float(meta["s_ratio"])
                if abs(s_ratio - 1.0) > _S_BEM_S_RATIO_MAX_OFF:
                    raise RuntimeError(
                        f"M f={f_hz:g} Hz S_BEM/S_exact = {s_ratio:.6g} "
                        f"(|ratio-1| = {abs(s_ratio - 1.0):.4g} > {_S_BEM_S_RATIO_MAX_OFF:.2%})"
                    )
                bem_z[f_hz] = z_b
                bem_sols[f_hz] = sol
                bem_n_tri[f_hz] = int(meta["n_tri"])
                print(
                    f"BEM f={f_hz:g} Hz  epw={epw:g}  n_tri={meta['n_tri']}  "
                    f"S_BEM/S_exact={s_ratio:.6f}"
                )

            gate_freqs = tuple(sorted(bem_z))

            z_lim = C9_TOL["z_rel"]
            oa_lim = C9_TOL["on_axis_db"]
            di_lim = C9_TOL["directivity_db"]

            print(
                f"\n  {'f_Hz':>10}  {'epw':>6}  {'n_tri':>8}  {'z_FDTD':>12}  "
                f"{'z_BEM':>12}  {'e_z':>10}  {'oa_dB':>10}  {'oa_deg':>9}  {'dir_max_dB':>11}  "
                + "  ".join(f"{d:g}°_dB" for d in _DIR_DEG)
            )
            epw_by_f = dict(zip(bem_freqs, bem_epw, strict=True))
            with Result(h5_path, frame="world") as r:
                assert r.frame_default == "world"
                for f_hz in gate_freqs:
                    epw = epw_by_f[f_hz]
                    n_tri = bem_n_tri[f_hz]
                    fd_f, _fd_note = bg.resolve_fdtd_f(r, f_hz)
                    _, z_arr = r.z(fd_f)
                    zf = np.asarray(z_arr, dtype=_C128).reshape(()).item()
                    zb = bem_z[f_hz]
                    ez = bg.z_rel_fd_bem(zf, zb)
                    gates.append(bg.gate_row(f"f={f_hz:g} Hz  e_z <= {z_lim:.2%}", ez, z_lim))

                    p_fd = np.asarray(r.field(far_pts, fd_f, frame="world"), dtype=_C128).ravel()
                    p_bm = np.asarray(bem_sols[f_hz].field_at(far_pts), dtype=_C128).ravel()
                    on_db, on_deg = bg.field_errors(np.asarray([p_bm[0]]), np.asarray([p_fd[0]]))
                    gates.append(
                        bg.gate_row(f"f={f_hz:g} Hz  on-axis level diff <= {oa_lim} dB", on_db, oa_lim)
                    )

                    n_bm = p_bm / p_bm[0]
                    n_fd = p_fd / p_fd[0]
                    dir_db_each = []
                    for i in range(len(_DIR_DEG)):
                        d = 20.0 * math.log10(max(abs(n_fd[i] / n_bm[i]), 1e-30))
                        dir_db_each.append(abs(d))
                    dir_db = max(dir_db_each)
                    gates.append(
                        bg.gate_row(f"f={f_hz:g} Hz  directivity diff <= {di_lim} dB", dir_db, di_lim)
                    )

                    lvl_db_re_axis = 20.0 * np.log10(np.maximum(np.abs(n_bm), 1e-30))
                    diff_db = [abs(d) for d in dir_db_each]
                    row_cells = "  ".join(
                        f"{lvl_db_re_axis[i]:.3f}/{diff_db[i]:.3f}" for i in range(len(_DIR_DEG))
                    )
                    print(
                        f"  {f_hz:10.4g}  {epw:6g}  {n_tri:8d}  {abs(zf):12.6g}  "
                        f"{abs(zb):12.6g}  {ez:10.4g}  {on_db:10.4f}  {on_deg:9.3f}  "
                        f"{dir_db:11.3f}  {row_cells}"
                    )

            for f_hz in skipped:
                gates.append((f"f={f_hz:g} Hz BEM", "CHECK", f"skipped (> {args.max_gb} GB)"))

            overall_pass = all(s == "PASS" for _, s, _ in gates)
            bg.gate_table("A6c M", gates)
            print(f"A6c OVERALL: {'PASS' if overall_pass else 'CHECK'}")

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
                    "h_m": h,
                    "s_exact_m2": s_exact,
                    "s_grid_m2": s_grid,
                },
                split_complex=True,
            )
            bg.save_simple_png(
                png_path,
                sorted(z_fdtd),
                z_fdtd,
                sorted(bem_z),
                bem_z,
                title="A6c M |z| FDTD vs BEM",
            )
            print(f"Wrote {npz_path}  {png_path}")
            return 0
        finally:
            print(f"A6c M end  elapsed {time.time() - t0:.1f} s")


if __name__ == "__main__":
    raise SystemExit(main())
