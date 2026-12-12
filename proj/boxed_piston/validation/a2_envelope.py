#!/usr/bin/env python3
"""A2-envelope: resource/timing envelope sweep over band.f_max for S1 (parametric geometry).

Loads configs/showcase/s1_cylinder.json, sweeps band.f_max through the existing
boxrad.runner.run(dry_run=True) path (numerics.h_override=None, numerics.ppw=12.0,
cfl_safety left auto), and records grid/CFL/step/output-size/wall-time figures for
each f_max. No solver or byte-estimation logic is reimplemented here; everything
is read from boxrad.runner / boxrad.geomrun / boxrad.post.kirchhoff helpers.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import validation._common as vc  # noqa: E402

from boxrad.config import Config  # noqa: E402
from boxrad.geom.geometry import build_geometry  # noqa: E402
from boxrad.geomrun import _derive_geom_with_cfl_resolution  # noqa: E402
from boxrad.post.kirchhoff import box_surface_patches, huygens_box_patches  # noqa: E402
from boxrad.recorder import resolve_decimation_factor, resolve_huygens_offset  # noqa: E402
from boxrad.result import Result  # noqa: E402
from boxrad.runner import _box_origin, estimate_output_bytes, run  # noqa: E402

_DEFAULT_F_MAX = (4000.0, 8000.0, 12000.0, 16000.0, 20000.0)
_DEFAULT_OUT = ROOT / "outputs" / "a2_envelope" / "a2_envelope.json"
_POST_OUT = ROOT / "outputs" / "a2_envelope" / "a2_post.json"
_S1_CONFIG = ROOT / "configs" / "showcase" / "s1_cylinder.json"
_POST_FREQS = (1000.0, 10000.0, 20000.0)


def _l_dom(derived: Any) -> float:
    """Reproduce geomderive.derive_geom's dom_extents / l_dom (geomderive.py:367-372)."""
    rigid = [not s for s in derived.cpml_sides]  # cpml_sides[i] False <=> rigid plane there
    box_n = (derived.box_nx, derived.box_ny, derived.box_nz)
    extents = []
    for a in range(3):
        rigid_minus, rigid_plus = rigid[2 * a], rigid[2 * a + 1]
        pad = (0 if rigid_minus else derived.gap_cells) + (0 if rigid_plus else derived.gap_cells)
        extents.append((box_n[a] + pad) * derived.h)
    return max(extents)


def _bbox_max_dim(geometry: Any) -> float:
    xlo, ylo, zlo, xhi, yhi, zhi = geometry.solid.bbox
    return max(xhi - xlo, yhi - ylo, zhi - zlo)


def _fmt_bytes(n: float) -> str:
    mb = n / (1024.0 * 1024.0)
    if mb >= 1024.0:
        return f"{mb / 1024.0:.3f} GB"
    return f"{mb:.3f} MB"


def sweep_one(base_cfg: Config, f_max: float) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg.band.f_max = f_max
    cfg.numerics.h_override = None
    cfg.numerics.ppw = 12.0

    t_dry0 = time.perf_counter()
    result = run(cfg, dry_run=True, progress=False)
    wall_time_s_dry_run = time.perf_counter() - t_dry0

    t_der0 = time.perf_counter()
    geometry = build_geometry(cfg)
    if geometry is None:
        raise ValueError("build_geometry returned None for parametric S1 config")
    derived, _gg, fractions, _second_pass = _derive_geom_with_cfl_resolution(cfg, geometry)
    wall_time_s_derive = time.perf_counter() - t_der0

    c = cfg.air.c
    h = derived.h
    target_h = c / (12.0 * f_max)

    l_dom = _l_dom(derived)
    t0 = derived.pulse_t0
    six_sigma = 6.0 * derived.pulse_sigma
    transit_term = cfg.numerics.n_transits * l_dom / c
    sum_terms = t0 + six_sigma + transit_term
    n_steps_dt = derived.n_steps * derived.dt
    sum_vs_n_steps_dt_diff = sum_terms - n_steps_dt
    # n_steps = ceil(run_time_s / dt): the sum can be up to 1 dt below n_steps*dt
    # and must not exceed it (ceil only rounds up).
    within_one_dt = (-derived.dt - 1e-9) <= sum_vs_n_steps_dt_diff <= 1e-9

    bbox_max_dim = _bbox_max_dim(geometry)

    offset_cells = resolve_huygens_offset(cfg)
    huygens_offset_m = offset_cells * h
    decimation_m = resolve_decimation_factor(cfg, derived)
    n_full = derived.n_steps
    n_dec = (n_full + decimation_m - 1) // decimation_m if n_full else 0

    origin = _box_origin(cfg, derived)
    nh = huygens_box_patches(
        derived.realized_W, derived.realized_H, derived.realized_D, h, origin,
        offset_cells=offset_cells,
    ).centers.shape[0]
    nb = box_surface_patches(
        derived.realized_W, derived.realized_H, derived.realized_D, h, origin,
    ).centers.shape[0]

    n_wet = int(result["n_wet"])
    memory_bytes = result["memory_bytes"]
    wall_time_s_est = result["wall_time_s_est"]

    bytes_radiator = n_full * 3 * 8
    bytes_huygens = n_dec * nh * 4 * 2
    bytes_box_p = n_dec * nb * 4
    bytes_timestamps = n_dec * 4 * 8
    bytes_surface_p = 0
    if cfg.geometry not in ("box", "baffle") and cfg.output.surface_p and n_wet > 0:
        bytes_surface_p = n_dec * n_wet * 4
    output_bytes_total_check = estimate_output_bytes(cfg, derived, n_wet=n_wet)
    parts_sum = bytes_radiator + bytes_huygens + bytes_box_p + bytes_timestamps + bytes_surface_p
    rel_err = abs(parts_sum - output_bytes_total_check) / max(1, output_bytes_total_check)
    assert rel_err <= 1e-9, (
        f"output byte split mismatch at f_max={f_max}: parts_sum={parts_sum} "
        f"total={output_bytes_total_check} rel_err={rel_err:.3e}"
    )

    return {
        "f_max_hz": f_max,
        "target_h_m": target_h,
        "realized_h_m": h,
        "ppw_realized": derived.ppw_realized,
        "grid_shape": [derived.nx, derived.ny, derived.nz],
        "total_cells": derived.total_cells,
        "n_cut_cells": int(fractions.stats.get("n_cut_cells", 0)),
        "cfl_safety_resolved": derived.cfl_safety_resolved,
        "cfl_safety_source": derived.cfl_safety_source,
        "dt_s": derived.dt,
        "n_steps": derived.n_steps,
        "run_time_terms": {
            "t0_s": t0,
            "six_sigma_s": six_sigma,
            "l_dom_m": l_dom,
            "n_transits": cfg.numerics.n_transits,
            "transit_term_s": transit_term,
            "sum_s": sum_terms,
            "n_steps_dt_s": n_steps_dt,
            "diff_s": sum_vs_n_steps_dt_diff,
            "within_one_dt": within_one_dt,
        },
        "bbox_max_dim_m": bbox_max_dim,
        "huygens_offset_m": huygens_offset_m,
        "decimation_m": decimation_m,
        "n_dec": n_dec,
        "nh": nh,
        "n_wet": n_wet,
        "memory_bytes": memory_bytes,
        "wall_time_s_est": wall_time_s_est,
        "wall_time_s_dry_run": wall_time_s_dry_run,
        "wall_time_s_derive": wall_time_s_derive,
        "output_bytes": {
            "radiator": bytes_radiator,
            "huygens": bytes_huygens,
            "box_p": bytes_box_p,
            "timestamps": bytes_timestamps,
            "surface_p": bytes_surface_p,
            "total": parts_sum,
            "total_check": output_bytes_total_check,
            "rel_err": rel_err,
        },
    }


def _print_table(records: list[dict[str, Any]]) -> None:
    print()
    print("=== A2-envelope results ===")
    header = (
        f"{'f_max(Hz)':>10} {'h(mm)':>8} {'ppw':>6} {'grid':>16} {'n_steps':>9} "
        f"{'dt(ms)':>8} {'mem':>10} {'out_bytes':>10} {'dry(s)':>8} {'derive(s)':>9}"
    )
    print(header)
    for rec in records:
        gx, gy, gz = rec["grid_shape"]
        print(
            f"{rec['f_max_hz']:>10.0f} {rec['realized_h_m'] * 1e3:>8.3f} "
            f"{rec['ppw_realized']:>6.2f} {f'{gx}x{gy}x{gz}':>16} {rec['n_steps']:>9d} "
            f"{rec['dt_s'] * 1e3:>8.4f} {_fmt_bytes(rec['memory_bytes']):>10} "
            f"{_fmt_bytes(rec['output_bytes']['total']):>10} "
            f"{rec['wall_time_s_dry_run']:>8.3f} {rec['wall_time_s_derive']:>9.4f}"
        )
    print()
    print("run-time terms (t0 + 6sigma + transit) vs n_steps*dt:")
    for rec in records:
        rt = rec["run_time_terms"]
        print(
            f"  f_max={rec['f_max_hz']:.0f} Hz: t0={rt['t0_s'] * 1e3:.4f} ms "
            f"6sigma={rt['six_sigma_s'] * 1e3:.4f} ms transit={rt['transit_term_s'] * 1e3:.4f} ms "
            f"sum={rt['sum_s'] * 1e3:.4f} ms n_steps*dt={rt['n_steps_dt_s'] * 1e3:.4f} ms "
            f"diff={rt['diff_s'] * 1e3:.4f} ms within_1dt={rt['within_one_dt']}"
        )
    print()
    print("output byte split (radiator / huygens / box_p / timestamps / surface_p / total):")
    for rec in records:
        ob = rec["output_bytes"]
        print(
            f"  f_max={rec['f_max_hz']:.0f} Hz: "
            f"radiator={_fmt_bytes(ob['radiator'])} huygens={_fmt_bytes(ob['huygens'])} "
            f"box_p={_fmt_bytes(ob['box_p'])} timestamps={_fmt_bytes(ob['timestamps'])} "
            f"surface_p={_fmt_bytes(ob['surface_p'])} total={_fmt_bytes(ob['total'])} "
            f"rel_err={ob['rel_err']:.2e}"
        )


def _ru_maxrss_bytes() -> int:
    # macOS reports ru_maxrss in bytes; Linux reports KiB. This project targets macOS.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _ru_maxrss_gb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    bytes_ = raw if sys.platform == "darwin" else raw * 1024
    return bytes_ / 1e9


def _timed_call(label: str, fn: Any) -> dict[str, Any]:
    print(f"[a2_envelope] start {label}", flush=True)
    t0 = time.perf_counter()
    fn()
    wall_s = time.perf_counter() - t0
    rss_bytes = _ru_maxrss_bytes()
    peak_rss_gb_after = _ru_maxrss_gb()
    print(
        f"[a2_envelope] done {label}: {wall_s:.4f} s, peak RSS so far {peak_rss_gb_after:.2f} GB",
        flush=True,
    )
    return {
        "label": label,
        "wall_time_s": wall_s,
        "rss_after_bytes": rss_bytes,
        "peak_rss_gb_after": peak_rss_gb_after,
    }


def run_post(h5_path: Path) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    holder: dict[str, Any] = {}

    def _open() -> None:
        holder["result"] = Result(h5_path)

    records.append(_timed_call("Result(path) open", _open))
    result: Result = holder["result"]
    try:
        f_native_holder: dict[str, Any] = {}
        records.append(
            _timed_call(
                ".z (native frequencies)",
                lambda: f_native_holder.setdefault("f", result.z()[0]),
            )
        )
        f_native = f_native_holder["f"]

        records.append(
            _timed_call(".power @ 1k/10k/20k", lambda: result.power(np.asarray(_POST_FREQS)))
        )
        records.append(
            _timed_call(
                ".directivity_index @ 1k/10k/20k",
                lambda: result.directivity_index(np.asarray(_POST_FREQS)),
            )
        )

        theta = np.deg2rad(np.arange(0.0, 180.0 + 1e-9, 5.0))
        phi = np.deg2rad(np.arange(0.0, 360.0, 5.0))
        th_grid, ph_grid = np.meshgrid(theta, phi, indexing="ij")
        th_flat = th_grid.ravel()
        ph_flat = ph_grid.ravel()
        records.append(
            _timed_call(
                ".directivity @ 1k/10k/20k, 5deg 37x72 grid",
                lambda: result.directivity(th_flat, ph_flat, np.asarray(_POST_FREQS)),
            )
        )

        arc_theta = np.linspace(0.0, math.pi, 10)
        arc_points = np.column_stack(
            [np.sin(arc_theta), np.zeros_like(arc_theta), np.cos(arc_theta)]
        )
        records.append(
            _timed_call(
                ".field @ 10 arc points (world frame)",
                lambda: result.field(arc_points, np.asarray(_POST_FREQS), frame="world"),
            )
        )

        records.append(
            _timed_call(".surface_p @ 10k Hz", lambda: result.surface_p(10000.0))
        )
    finally:
        result.close()
    return {"h5_path": str(h5_path), "n_native_f": int(f_native.size), "calls": records}


def _print_post_table(payload: dict[str, Any]) -> None:
    print()
    print("=== A2-envelope --post results ===")
    print(f"file: {payload['h5_path']}  (native z frequencies: {payload['n_native_f']})")
    header = f"{'call':>42} {'wall(s)':>10} {'rss_after':>12} {'peak_rss(GB)':>12}"
    print(header)
    for rec in payload["calls"]:
        print(
            f"{rec['label']:>42} {rec['wall_time_s']:>10.4f} "
            f"{_fmt_bytes(rec['rss_after_bytes']):>12} {rec['peak_rss_gb_after']:>12.2f}"
        )


def _run_post(args: argparse.Namespace) -> int:
    payload = run_post(args.post)
    _print_post_table(payload)
    overall_peak_gb = max(rec["peak_rss_gb_after"] for rec in payload["calls"])
    status = "PASS" if overall_peak_gb < 3.0 else "FAIL"
    print(
        f"\n[a2_envelope] overall peak RSS {overall_peak_gb:.2f} GB (target < 3 GB): {status}"
    )
    out_path = _POST_OUT
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(vc.to_json_safe(payload), f, indent=2)
    print(f"\n[a2_envelope] --post results written to {out_path}")
    return 0


def _run(args: argparse.Namespace) -> int:
    base_cfg = Config.from_file(_S1_CONFIG)
    records: list[dict[str, Any]] = []
    for f_max in args.f_max:
        print(f"[a2_envelope] f_max={f_max:.1f} Hz: running dry run + derive ...", flush=True)
        rec = sweep_one(base_cfg, f_max)
        records.append(rec)
        print(
            f"[a2_envelope] f_max={f_max:.1f} Hz: done "
            f"(n_steps={rec['n_steps']}, grid={rec['grid_shape']}, "
            f"dry={rec['wall_time_s_dry_run']:.3f}s, derive={rec['wall_time_s_derive']:.4f}s)",
            flush=True,
        )

    _print_table(records)

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config_path": str(_S1_CONFIG),
        "f_max_values": list(args.f_max),
        "records": records,
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(vc.to_json_safe(payload), f, indent=2)
    print(f"\n[a2_envelope] results written to {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="A2-envelope: dry-run resource/timing sweep over band.f_max")
    parser.add_argument(
        "--f-max", type=float, nargs="+", default=list(_DEFAULT_F_MAX),
        help="band.f_max values (Hz) to sweep",
    )
    parser.add_argument(
        "--out", type=Path, default=_DEFAULT_OUT,
        help="output JSON path (overwritten in place)",
    )
    parser.add_argument(
        "--post", type=Path, default=None,
        help="skip the dry-run sweep; time Result post-processing calls on this HDF5 file",
    )
    args = parser.parse_args()
    with vc.keep_awake("a2_envelope"):
        if args.post is not None:
            return _run_post(args)
        return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
