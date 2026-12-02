#!/usr/bin/env python3
"""Step 13b gate C13b: spherical cap — FDTD/BEM vs analytic series."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
_OUT = Path(__file__).resolve().parent / "out"
_DEFAULT_H_MM = 5.0

sys.path.insert(0, str(_PKG))

from boxrad import Result  # noqa: E402
from boxrad.config import Config  # noqa: E402
from boxrad.geomrun import dry_run_geom  # noqa: E402
from boxrad.post.bem_ref import NeumannBmResult  # noqa: E402
from boxrad.validation import bem_gate as bg  # noqa: E402
from boxrad.validation.bem_gate import BEM_ANGULAR_DEG, BEM_H_RAD, BEM_TOL_M  # noqa: E402
from boxrad.validation import step_fixtures as fx  # noqa: E402
from boxrad.validation.analytic import sphere_cap_field, sphere_cap_z  # noqa: E402

_F64 = np.float64
_C128 = np.complex128
_A = fx._SPHERE_CAP_A_M
_THETA0 = fx._SPHERE_CAP_THETA0_RAD
_BEM_FREQS = (500.0, 1000.0, 3000.0)
_STUDY_F_HZ = 500.0
_GATE_Z_FDTD = 0.01
_GATE_Z_BEM = 0.01
_GATE_Z_BEM_REPORT = 0.005
_GATE_FIELD_FDTD_DB = 0.2
_GATE_FIELD_BEM_DB = 0.1
_GATE_FIELD_DEG = 1.0
_DIR_DEG = (0.0, 45.0, 90.0, 135.0, 180.0)
_F_MIN = 100.0
_F_MAX = 3000.0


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
            "band": {"f_min": _F_MIN, "f_max": _F_MAX},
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


def _z_analytic(f_hz: float, *, c: float) -> complex:
    ka = 2.0 * math.pi * float(f_hz) / c * _A
    return sphere_cap_z(ka, _THETA0)


def _ez_fdtd_at(h5: Path, freqs_hz: np.ndarray | list[float], *, c: float) -> dict[float, float]:
    out: dict[float, float] = {}
    with Result(h5, frame="world") as r:
        assert r.frame_default == "world"
        for f_hz in freqs_hz:
            f = float(f_hz)
            f_use, _ = bg.resolve_fdtd_f(r, f)
            _, z_arr = r.z(f_use)
            zf = np.asarray(z_arr, dtype=_C128).reshape(()).item()
            z_an = _z_analytic(f_use, c=c)
            out[f] = abs(zf - z_an) / abs(z_an)
    return out


def _print_h_convergence(c: float) -> None:
    h5_5, _, _ = bg.artifact_paths("c13b", 5.0, out_dir=_OUT)
    h5_25, _, _ = bg.artifact_paths("c13b", 2.5, out_dir=_OUT)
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


def main() -> int:
    parser = argparse.ArgumentParser(description="C13b spherical-cap gate")
    bg.add_bem_gate_cli(parser, default_h_mm=_DEFAULT_H_MM)
    parser.add_argument(
        "--bem-study",
        action="store_true",
        help="At 500 Hz, compare BEM mesh/tessellation variants A–B",
    )
    args = parser.parse_args()
    h_mm = float(args.h_mm)
    h_m = h_mm * 1e-3
    h5_path, npz_path, png_path = bg.artifact_paths("c13b", h_mm, out_dir=_OUT)
    t0 = time.time()
    print(
        f"C13b start  a={_A} m  θ₀={math.degrees(_THETA0):.4g}°  "
        f"h={h_mm:g} mm  artifacts={h5_path.name}"
    )
    with bg.caffeinate_session():
        try:
            _OUT.mkdir(parents=True, exist_ok=True)
            bg.BEM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            step_path = _OUT / "sphere_cap.step"
            fx.sphere_cap(step_path)
            cfg = _build_cfg(step_path, h_m=h_m, h5_path=h5_path)
            rho = float(cfg.air.rho)
            c = float(cfg.air.c)
            a_exact = _mu_cap_area(_A, _THETA0)

            est = dry_run_geom(cfg)
            bg.print_fdtd_preflight(est)

            if args.bem_dry_run:
                bg.bem_dry_run_loop(cfg, _BEM_FREQS, c=c, h_rad=BEM_H_RAD)
                return 0

            z_fdtd: dict[float, complex] = {}
            freqs_fd_band = np.empty(0, dtype=_F64)
            s_grid = float("nan")
            bg.print_result_frequency_api()
            if not args.skip_fdtd:
                z_fdtd, freqs_fd_band, s_grid = bg.fdtd_run_or_load_z(
                    cfg,
                    h5_path,
                    reuse_fdtd=args.reuse_fdtd,
                    skip_fdtd=False,
                    awake_label="step13b C13b FDTD",
                    f_min=_F_MIN,
                    f_max=_F_MAX,
                    world_origin_note="sphere center",
                )
                print(f"S_FDTD / S_exact = {s_grid / a_exact:.6g}")

            def _ref_z(f_hz: float) -> complex:
                return _z_analytic(f_hz, c=c)

            geom_prod = bg.bem_variant_geom(cfg)
            bem_z: dict[float, complex] = {}
            bem_sols: dict[float, NeumannBmResult] = {}
            bem_meta_study_a: dict[str, Any] | None = None
            max_ez_bem = 0.0
            for f_hz in _BEM_FREQS:
                out = bg.run_bem_frequency(
                    cfg,
                    "c13b",
                    f_hz,
                    rho=rho,
                    c=c,
                    a_exact=a_exact,
                    h_rad=BEM_H_RAD,
                    bem_tol_m=BEM_TOL_M,
                    bem_angular_deg=BEM_ANGULAR_DEG,
                    max_gb=args.max_gb,
                    geom_bem=geom_prod,
                    reference_z=_ref_z,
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
            bg.print_z_table_analytic(
                table_freqs,
                c=c,
                z_fdtd=z_fdtd,
                z_bem=bem_z,
                z_analytic=lambda f: _z_analytic(f, c=c),
            )

            far_pts, far_th = bg.far_points(_DIR_DEG)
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
                    row = sphere_cap_field(k, _A, _THETA0, bg.R_FAR_M, far_th, rho=rho, c=c, u0=1.0)
                    p_an_fd[i, :] = np.asarray(row, dtype=_C128).reshape(n_pts)
                with Result(h5_path, frame="world") as r:
                    assert r.frame_default == "world"
                    print("FDTD field evaluation frame='world'")
                    p_fd = r.field(far_pts, freqs_fd_band, frame="world")
                if p_fd.shape != (n_f_fd, n_pts):
                    raise ValueError(f"Result.field shape {p_fd.shape} != ({n_f_fd}, {n_pts})")
                max_edb, max_eph = bg.field_errors(p_an_fd, p_fd)
                for f_hz in freqs_fd_band:
                    zf = z_fdtd[float(f_hz)]
                    z_an = _z_analytic(float(f_hz), c=c)
                    max_ez_fd = max(max_ez_fd, abs(zf - z_an) / abs(z_an))

            for f_hz in _BEM_FREQS:
                if f_hz not in bem_sols:
                    continue
                k = 2.0 * math.pi * float(f_hz) / c
                p_ref = np.asarray(
                    sphere_cap_field(k, _A, _THETA0, bg.R_FAR_M, far_th, rho=rho, c=c, u0=1.0),
                    dtype=_C128,
                ).reshape(n_pts)
                p_bm = bem_sols[f_hz].field_at(far_pts)
                if p_bm.shape != (n_pts,):
                    raise ValueError(f"field_at shape {p_bm.shape} != ({n_pts},)")
                edb_bm, eph_bm = bg.field_errors(p_ref, p_bm)
                max_edb_bem = max(max_edb_bem, edb_bm)
                max_eph_bem = max(max_eph_bem, eph_bm)
                p_fd_row: np.ndarray | None = None
                fd_f: float | None = None
                fd_note: str | None = None
                if not args.skip_fdtd and h5_path.is_file():
                    with Result(h5_path, frame="world") as r:
                        fd_f, fd_note = bg.resolve_fdtd_f(r, f_hz)
                        p_fd_row = np.asarray(
                            r.field(far_pts, fd_f, frame="world")[0], dtype=_C128
                        )
                        print(
                            f"BEM field gate f_nom={f_hz:g} Hz  "
                            f"FDTD f_used={fd_f:.6g} Hz ({fd_note})  "
                            f"FDTD frame=world"
                        )
                bg.print_field_table(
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
                    ("B", 0.0025, BEM_TOL_M, BEM_ANGULAR_DEG),
                ]
                for tag, h_rad, tol_m, ang_deg in variants:
                    g = bg.bem_variant_geom(cfg, bem_tol_m=tol_m, bem_angular_deg=ang_deg)
                    out = bg.run_bem_frequency(
                        cfg,
                        "c13b",
                        _STUDY_F_HZ,
                        rho=rho,
                        c=c,
                        a_exact=a_exact,
                        h_rad=h_rad,
                        bem_tol_m=tol_m,
                        bem_angular_deg=ang_deg,
                        max_gb=args.max_gb,
                        geom_bem=g,
                        reference_z=_ref_z,
                    )
                    if out is not None:
                        _, _, meta = out
                        study_rows.append((tag, meta))
                bg.print_bem_study(study_rows, study_f_hz=_STUDY_F_HZ)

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
                gates.append(bg.gate_row(f"FDTD vs analytic e_z <= {_GATE_Z_FDTD:.2%}", max_ez_fd, _GATE_Z_FDTD))
                gates.append(bg.gate_row(f"FDTD field dB <= {_GATE_FIELD_FDTD_DB}", max_edb, _GATE_FIELD_FDTD_DB))
                gates.append(bg.gate_row(f"FDTD field deg <= {_GATE_FIELD_DEG}", max_eph, _GATE_FIELD_DEG))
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
                gates.append(bg.gate_row(f"BEM vs analytic e_z <= {_GATE_Z_BEM:.2%}", max_ez_bem, _GATE_Z_BEM))
                gates.append(
                    bg.gate_row(f"BEM field dB <= {_GATE_FIELD_BEM_DB}", max_edb_bem, _GATE_FIELD_BEM_DB)
                )
                gates.append(
                    bg.gate_row(f"BEM field deg <= {_GATE_FIELD_DEG}", max_eph_bem, _GATE_FIELD_DEG)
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
            bg.save_gate_npz(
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
                split_complex=False,
            )

            _print_h_convergence(c)

            bg.gate_table("C13b", gates)
            fq2 = np.geomspace(_F_MIN, _F_MAX, 200)
            bg.save_simple_png(
                png_path,
                sorted(z_fdtd),
                z_fdtd,
                sorted(bem_z),
                bem_z,
                analytic_curve=lambda f: abs(_z_analytic(f, c=c)),
                f_analytic=fq2,
            )
            print(f"Wrote {npz_path}  {png_path}")
            return 0 if all(s == "PASS" for _, s, _ in gates) else 1
        finally:
            print(f"C13b end  elapsed {time.time() - t0:.1f} s")


if __name__ == "__main__":
    raise SystemExit(main())