#!/usr/bin/env python3
"""Step 13c gate C14: cylinder end-piston — FDTD vs BEM at C9_TOL."""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
_OUT = Path(__file__).resolve().parent / "out"
_CASE = "c14"

sys.path.insert(0, str(_PKG))

from boxrad import Result  # noqa: E402
from boxrad.config import Config  # noqa: E402
from boxrad.geomrun import dry_run_geom  # noqa: E402
from boxrad.post.bem_ref import NeumannBmResult  # noqa: E402
from boxrad.validation.bem_gate import BEM_ANGULAR_DEG, BEM_H_RAD, BEM_TOL_M  # noqa: E402
from boxrad.validation import bem_gate as bg  # noqa: E402
from boxrad.validation.tolerances import C9_TOL  # noqa: E402

_F64 = np.float64
_C128 = np.complex128

_A_CYL = 0.05
_R_PISTON = 0.049
_S_EXACT = math.pi * _R_PISTON**2
_F_MIN = 50.0
_F_MAX = 3000.0
_KA_BEM = (0.1, 0.2, 0.3)
_KA_MAX_FIT = 0.3
_DIR_DEG = (0.0, 45.0, 90.0, 135.0, 180.0)
_GATE_H_MM = 2.5
_REPORT_H_MM = 5.0
_END_CORR_FD_BEM_TOL = 0.02


def _build_cfg(*, h_m: float, h5_path: Path) -> Config:
    return Config.from_dict(
        {
            "geometry": "parametric",
            "air": {"c": 343.0, "rho": 1.204},
            "band": {"f_min": _F_MIN, "f_max": _F_MAX},
            "numerics": {
                "h_override": h_m,
                "gap_cells": 24,
                "cpml_cells": 16,
                "n_transits": 14.0,
            },
            "output": {"path": str(h5_path)},
            "parts": [
                {
                    "cylinder": {"d": 0.10, "length": 0.50},
                    "position": [0.0, 0.0, 0.0],
                    "normal": [0.0, 0.0, 1.0],
                }
            ],
            "radiators": [
                {
                    "name": "piston",
                    "circle": {"d": 0.098},
                    "position": [0.0, 0.0, 0.25],
                    "normal": [0.0, 0.0, 1.0],
                }
            ],
        },
    )


def _bem_frequencies(*, c: float) -> tuple[float, ...]:
    ka_hz = bg.freqs_from_ka(_KA_BEM, c=c, a_m=_A_CYL)
    std = bg.STANDARD_BEM_FREQS_HZ
    merged = sorted(set(ka_hz) | set(std))
    return tuple(merged)


def _gate_frequencies(bem_z: dict[float, complex]) -> tuple[float, ...]:
    return tuple(sorted(bem_z))


def _artifact_h5(h_mm: float) -> Path:
    h5, _, _ = bg.artifact_paths(_CASE, h_mm, out_dir=_OUT)
    return h5


def _resolve_gate_h5(h5_path: Path) -> Path:
    h5_gate = _artifact_h5(_GATE_H_MM)
    if h5_gate.is_file():
        return h5_gate
    return h5_path


def _print_end_correction_report(
    label: str,
    *,
    ka: np.ndarray,
    z: np.ndarray,
) -> float:
    """Fit δ/a; print offset vs 0.6133 as report-only. Return δ/a."""
    delta_over_a, b_coef = bg.fit_end_correction(ka, z)
    off = delta_over_a - bg.END_CORRECTION_REF
    rel_ref = abs(off) / bg.END_CORRECTION_REF
    print(f"\nend correction {label}")
    print(f"  δ/a fit = {delta_over_a:.6g}  b = {b_coef:.6g}")
    print(
        f"  report vs {bg.END_CORRECTION_REF:g}: "
        f"δ/a−{bg.END_CORRECTION_REF:g} = {off:.6g}  "
        f"|δ/a−{bg.END_CORRECTION_REF:g}|/{bg.END_CORRECTION_REF:g} = {rel_ref:.4g}"
    )
    ka0, re_stiff = bg.re_stiffness_at_lowest_ka(ka, z)
    print(f"  report Re z/((ka)²/4) at lowest ka={ka0:.4g}: {re_stiff:.6g}")
    return delta_over_a


def _bem_end_correction_delta(
    bem_z: dict[float, complex],
    *,
    c: float,
) -> float | None:
    ka_bem = np.asarray(_KA_BEM, dtype=_F64)
    ka_freqs = bg.freqs_from_ka(_KA_BEM, c=c, a_m=_A_CYL)
    zb_bem = np.asarray([bem_z[f] for f in ka_freqs if f in bem_z], dtype=_C128)
    if zb_bem.size != len(_KA_BEM):
        return None
    return bg.fit_end_correction(ka_bem, zb_bem)[0]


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


def _fdtd_end_correction_delta(h5: Path, *, c: float) -> float | None:
    if not h5.is_file():
        return None
    freqs_band, z_fdtd = _fdtd_in_band_z(h5)
    if freqs_band.size < 2:
        return None
    ka_fd = 2.0 * math.pi * freqs_band / c * _A_CYL
    mask_fit = ka_fd <= _KA_MAX_FIT + 1e-12
    if int(np.sum(mask_fit)) < 2:
        return None
    z_fd_fit = np.asarray([z_fdtd[float(f)] for f in freqs_band[mask_fit]], dtype=_C128)
    ka_fd_m = ka_fd[mask_fit]
    return bg.fit_end_correction(ka_fd_m, z_fd_fit)[0]


@dataclass
class _C9Metrics:
    max_ez: float
    max_on_axis_db: float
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
    max_on_axis_db = 0.0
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
            on_db, _ = bg.field_errors(np.asarray([p_bm[0]]), np.asarray([p_fd[0]]))
            dir_db = bg.directivity_db_max(p_fd, p_bm)
            max_ez = max(max_ez, ez)
            max_on_axis_db = max(max_on_axis_db, on_db)
            max_dir_db = max(max_dir_db, dir_db)
            rows.append((f_hz, fd_f, ez, on_db, dir_db, fd_note))
    if not rows:
        return None
    return _C9Metrics(max_ez, max_on_axis_db, max_dir_db, rows)


def _print_dual_h_c9_report(
    freqs_hz: tuple[float, ...],
    *,
    bem_z: dict[float, complex],
    bem_sols: dict[float, NeumannBmResult],
    far_pts: np.ndarray,
    c: float,
) -> tuple[_C9Metrics | None, _C9Metrics | None, bool]:
    h5_5 = _artifact_h5(_REPORT_H_MM)
    h5_25 = _artifact_h5(_GATE_H_MM)
    if not h5_5.is_file() or not h5_25.is_file():
        return None, None, False
    m5 = _c9_metrics_at_h(h5_5, freqs_hz, bem_z=bem_z, bem_sols=bem_sols, far_pts=far_pts)
    m25 = _c9_metrics_at_h(h5_25, freqs_hz, bem_z=bem_z, bem_sols=bem_sols, far_pts=far_pts)
    print(
        "\nFDTD vs BEM at BEM frequencies  "
        f"h={_REPORT_H_MM:g} mm (report)  h={_GATE_H_MM:g} mm (gate)"
    )
    print(
        f"  {'f_nom':>10}  {'e_z_5mm':>10}  {'oa_5mm':>10}  {'dir_5mm':>10}  "
        f"{'e_z_2p5mm':>10}  {'oa_2p5mm':>10}  {'dir_2p5mm':>10}"
    )
    by5 = {r[0]: r for r in (m5.rows if m5 else [])}
    by25 = {r[0]: r for r in (m25.rows if m25 else [])}
    for f_hz in freqs_hz:
        if f_hz not in bem_z:
            continue
        r5 = by5.get(f_hz)
        r25 = by25.get(f_hz)
        ez5 = f"{r5[2]:.4g}" if r5 else "—"
        oa5 = f"{r5[3]:.4f}" if r5 else "—"
        di5 = f"{r5[4]:.4f}" if r5 else "—"
        ez25 = f"{r25[2]:.4g}" if r25 else "—"
        oa25 = f"{r25[3]:.4f}" if r25 else "—"
        di25 = f"{r25[4]:.4f}" if r25 else "—"
        print(
            f"  {f_hz:10.4g}  {ez5:>10}  {oa5:>10}  {di5:>10}  "
            f"{ez25:>10}  {oa25:>10}  {di25:>10}"
        )

    delta_bem = _bem_end_correction_delta(bem_z, c=c)
    if delta_bem is not None:
        ka_bem = np.asarray(_KA_BEM, dtype=_F64)
        ka_freqs = bg.freqs_from_ka(_KA_BEM, c=c, a_m=_A_CYL)
        zb_bem = np.asarray([bem_z[f] for f in ka_freqs], dtype=_C128)
        _print_end_correction_report("BEM", ka=ka_bem, z=zb_bem)
    else:
        print("\nCHECK: BEM end-correction skipped (missing ka frequencies)")

    for h_mm, h5 in ((_REPORT_H_MM, h5_5), (_GATE_H_MM, h5_25)):
        delta_fd = _fdtd_end_correction_delta(h5, c=c)
        if delta_fd is None:
            print(f"\nCHECK: FDTD h={h_mm:g} mm end-correction skipped (insufficient low-ka bins)")
            continue
        freqs_band, z_map = _fdtd_in_band_z(h5)
        ka_fd = 2.0 * math.pi * freqs_band / c * _A_CYL
        mask_fit = ka_fd <= _KA_MAX_FIT + 1e-12
        z_fd_fit = np.asarray([z_map[float(f)] for f in freqs_band[mask_fit]], dtype=_C128)
        _print_end_correction_report(
            f"FDTD h={h_mm:g} mm",
            ka=ka_fd[mask_fit],
            z=z_fd_fit,
        )

    return m5, m25, True


def main() -> int:
    parser = argparse.ArgumentParser(description="C14 cylinder end-piston gate")
    bg.add_bem_gate_cli(parser)
    args = parser.parse_args()
    h_mm = float(args.h_mm)
    h_m = h_mm * 1e-3
    bem_epw = float(args.bem_epw)
    h5_path, npz_path, png_path = bg.artifact_paths(_CASE, h_mm, out_dir=_OUT)
    t0 = time.time()
    print(
        f"C14 start  cylinder d=0.10 m L=0.50 m  piston d=0.098 m  "
        f"h={h_mm:g} mm  bem_epw={bem_epw:g}  artifacts={h5_path.name}"
    )
    with bg.caffeinate_session():
        try:
            _OUT.mkdir(parents=True, exist_ok=True)
            bg.BEM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cfg = _build_cfg(h_m=h_m, h5_path=h5_path)
            rho = float(cfg.air.rho)
            c = float(cfg.air.c)
            full_bem_freqs = _bem_frequencies(c=c)
            bem_freqs = bg.resolve_bem_freqs(args.bem_freqs, full_bem_freqs)
            subset_reuse = bg.subset_reuse_compare(
                reuse_fdtd=bool(args.reuse_fdtd),
                freqs_arg=args.bem_freqs,
                requested=bem_freqs,
                full_default=full_bem_freqs,
            )
            if subset_reuse:
                print(
                    f"C14 subset reuse  BEM freqs={','.join(f'{f:g}' for f in bem_freqs)}  "
                    f"(skip gate table)"
                )

            est = dry_run_geom(cfg)
            bg.print_fdtd_preflight(est)

            if args.bem_dry_run:
                bg.bem_dry_run_loop(cfg, bem_freqs, c=c, epw=bem_epw, h_rad=BEM_H_RAD)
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
                    awake_label="step13c C14 FDTD",
                    f_min=_F_MIN,
                    f_max=_F_MAX,
                    world_origin_note="cylinder center",
                )
                print(f"S_FDTD / S_exact = {s_grid / _S_EXACT:.6g}")

            geom_prod = bg.bem_variant_geom(cfg)
            bem_z: dict[float, complex] = {}
            bem_sols: dict[float, NeumannBmResult] = {}
            for f_hz in bem_freqs:
                out = bg.run_bem_frequency(
                    cfg,
                    _CASE,
                    f_hz,
                    rho=rho,
                    c=c,
                    a_exact=_S_EXACT,
                    h_rad=BEM_H_RAD,
                    bem_tol_m=BEM_TOL_M,
                    bem_angular_deg=BEM_ANGULAR_DEG,
                    max_gb=args.max_gb,
                    epw=bem_epw,
                    geom_bem=geom_prod,
                )
                if out is None:
                    continue
                z_b, sol, _meta = out
                bem_z[f_hz] = z_b
                bem_sols[f_hz] = sol

            gate_freqs = _gate_frequencies(bem_z)
            if subset_reuse:
                compare_freqs = tuple(f for f in bem_freqs if f in bem_z)
                table_freqs = np.asarray(compare_freqs, dtype=_F64)
            else:
                compare_freqs = gate_freqs
                table_freqs = np.asarray(
                    sorted(set(freqs_fd_band.tolist()) | set(gate_freqs)), dtype=_F64
                )
            if not args.skip_fdtd:
                for f in compare_freqs:
                    if f not in z_fdtd and h5_path.is_file():
                        zf, _ = bg.fdtd_z_at(h5_path, f)
                        z_fdtd[f] = zf
            bg.print_z_table_fdtd_bem(table_freqs, z_fdtd=z_fdtd, z_bem=bem_z)

            far_pts, _far_th = bg.far_points(_DIR_DEG)
            dual_m5, dual_m25, dual_printed = _print_dual_h_c9_report(
                compare_freqs,
                bem_z=bem_z,
                bem_sols=bem_sols,
                far_pts=far_pts,
                c=c,
            )

            gate_h5 = _resolve_gate_h5(h5_path)
            if dual_printed and dual_m25 is not None:
                max_ez = dual_m25.max_ez
                max_on_axis_db = dual_m25.max_on_axis_db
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
                    max_on_axis_db = m_gate.max_on_axis_db
                    max_dir_db = m_gate.max_directivity_db
                    if not dual_printed:
                        with Result(gate_h5, frame="world") as r:
                            assert r.frame_default == "world"
                            tag = f"h={_GATE_H_MM:g} mm" if gate_h5 != h5_path else f"h={h_mm:g} mm"
                            print(f"\nFDTD field evaluation frame='world' ({tag})")
                            for row in m_gate.rows:
                                f_hz, fd_f, ez, on_db, dir_db, fd_note = row
                                print(
                                    f"\nC9 compare f={f_hz:g} Hz  FDTD f_used={fd_f:g} Hz ({fd_note})  "
                                    f"e_z={ez:.4g}  on-axis={on_db:.4f} dB  directivity={dir_db:.4f} dB"
                                )
                else:
                    max_ez = max_on_axis_db = max_dir_db = 0.0
            else:
                max_ez = max_on_axis_db = max_dir_db = 0.0

            if subset_reuse:
                return 0

            delta_bem = _bem_end_correction_delta(bem_z, c=c)
            delta_fd_gate = _fdtd_end_correction_delta(gate_h5, c=c) if gate_h5.is_file() else None

            if not dual_printed:
                if delta_bem is not None:
                    ka_bem = np.asarray(_KA_BEM, dtype=_F64)
                    ka_freqs = bg.freqs_from_ka(_KA_BEM, c=c, a_m=_A_CYL)
                    zb_bem = np.asarray([bem_z[f] for f in ka_freqs if f in bem_z], dtype=_C128)
                    _print_end_correction_report("BEM", ka=ka_bem, z=zb_bem)
                else:
                    print("\nCHECK: BEM end-correction skipped (missing ka frequencies)")
                if delta_fd_gate is not None and gate_h5.is_file():
                    freqs_band, z_map = _fdtd_in_band_z(gate_h5)
                    ka_fd = 2.0 * math.pi * freqs_band / c * _A_CYL
                    mask_fit = ka_fd <= _KA_MAX_FIT + 1e-12
                    z_fd_fit = np.asarray([z_map[float(f)] for f in freqs_band[mask_fit]], dtype=_C128)
                    tag = f"h={_GATE_H_MM:g} mm" if gate_h5 != h5_path else f"h={h_mm:g} mm"
                    _print_end_correction_report(f"FDTD {tag}", ka=ka_fd[mask_fit], z=z_fd_fit)
                elif not args.skip_fdtd:
                    print("\nCHECK: FDTD end-correction skipped (insufficient low-ka bins)")

            rel_fd_bem = float("nan")
            if delta_bem is not None and delta_fd_gate is not None and abs(delta_bem) > 1e-30:
                rel_fd_bem = abs(delta_fd_gate - delta_bem) / abs(delta_bem)
                print(
                    f"\nend correction gate metric  "
                    f"|δ_FDTD−δ_BEM|/|δ_BEM| = {rel_fd_bem:.4g}  (tol ≤ {_END_CORR_FD_BEM_TOL:.0%})"
                )

            gates: list[tuple[str, str, str | None]] = []
            z_lim = C9_TOL["z_rel"]
            oa_lim = C9_TOL["on_axis_db"]
            di_lim = C9_TOL["directivity_db"]
            gate_h_note = (
                f" (h={_GATE_H_MM:g} mm FDTD)"
                if _artifact_h5(_GATE_H_MM).is_file()
                else f" (h={h_mm:g} mm FDTD)"
            )
            if args.skip_fdtd or not bem_z:
                gates.append(("FDTD vs BEM e_z", "CHECK", "FDTD skipped or no BEM data"))
                gates.append(("FDTD vs BEM on-axis dB", "CHECK", "FDTD skipped or no BEM data"))
                gates.append(("FDTD vs BEM directivity dB", "CHECK", "FDTD skipped or no BEM data"))
            else:
                gates.append(
                    bg.gate_row(f"FDTD vs BEM e_z <= {z_lim:.2%}{gate_h_note}", max_ez, z_lim)
                )
                gates.append(
                    bg.gate_row(
                        f"FDTD vs BEM on-axis <= {oa_lim} dB{gate_h_note}",
                        max_on_axis_db,
                        oa_lim,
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
            if math.isfinite(rel_fd_bem):
                gates.append(
                    bg.gate_row(
                        f"FDTD vs BEM end correction |δ_F−δ_B|/|δ_B| <= {_END_CORR_FD_BEM_TOL:.0%}",
                        rel_fd_bem,
                        _END_CORR_FD_BEM_TOL,
                    )
                )
            else:
                gates.append(
                    (
                        f"FDTD vs BEM end correction |δ_F−δ_B|/|δ_B| <= {_END_CORR_FD_BEM_TOL:.0%}",
                        "CHECK",
                        "no FDTD/BEM δ/a fit",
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
                    "a_cyl_m": _A_CYL,
                    "s_exact_m2": _S_EXACT,
                    "s_grid_m2": s_grid,
                    "s_ratio_fdtd": s_grid / _S_EXACT,
                    "max_ez_fd_bem": max_ez,
                    "max_on_axis_db": max_on_axis_db,
                    "max_directivity_db": max_dir_db,
                    "end_corr_rel_fd_bem": rel_fd_bem,
                    "end_corr_delta_bem": float(delta_bem) if delta_bem is not None else float("nan"),
                    "end_corr_delta_fdtd_gate": (
                        float(delta_fd_gate) if delta_fd_gate is not None else float("nan")
                    ),
                },
                split_complex=True,
            )

            bg.gate_table("C14", gates)
            bg.save_simple_png(
                png_path,
                sorted(z_fdtd),
                z_fdtd,
                sorted(bem_z),
                bem_z,
                title="C14 |z| FDTD vs BEM",
            )
            print(f"Wrote {npz_path}  {png_path}")
            return (
                0
                if all(s == "PASS" for _, s, _ in gates if s not in ("report",))
                else 1
            )
        finally:
            print(f"C14 end  elapsed {time.time() - t0:.1f} s")


if __name__ == "__main__":
    raise SystemExit(main())