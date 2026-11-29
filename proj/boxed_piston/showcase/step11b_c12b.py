#!/usr/bin/env python3
"""Step 11b1b gate C12(b): STEP c09 vs s3p (bit-identity) and report vs legacy C9."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
_OUT = Path(__file__).resolve().parent / "out" / "c12b"
_JSON = Path(__file__).resolve().parent / "out" / "c12b.json"
_SHOWCASE = _PKG / "configs" / "showcase"
_LEGACY = _PKG / "configs" / "c09_box.json"
_S3P = _SHOWCASE / "s3p_c09_parametric.json"

sys.path.insert(0, str(_PKG))

from boxrad import Result  # noqa: E402
from boxrad.config import Config  # noqa: E402
from boxrad.geomrun import dry_run_geom  # noqa: E402
from boxrad.runner import keep_awake, run  # noqa: E402
from boxrad.validation import step_fixtures as fx  # noqa: E402
from validation._common import to_json_safe  # noqa: E402

_GATE_RTOL = 1e-9
_REPORT_Z_RTOL = 1e-4
_REPORT_W_RTOL = 1e-4
_REPORT_DI_DB = 0.001
_C128 = np.complex128


def _gate_table(title: str, rows: list[tuple[str, float, float, float, bool]]) -> None:
    print(f"\n{title}")
    print(f"{'label':<20} {'value':>14} {'ref':>14} {'ratio':>14}  PASS")
    for label, val, ref, ratio, ok in rows:
        print(f"{label:<20} {val:14.6g} {ref:14.6g} {ratio:14.6g}  {'PASS' if ok else 'FAIL'}")


def _step_config_from_s3p(step_file: str) -> dict[str, Any]:
    raw = json.loads(_S3P.read_text(encoding="utf-8"))
    raw["geometry"] = "step"
    raw.pop("box", None)
    rad_names = [r["name"] for r in raw.get("radiators", [])]
    if not rad_names:
        rad_names = ["radiator"]
    raw["radiators"] = [
        {"name": nm, "part": "woofer_skin", "motion": "axial"} for nm in rad_names
    ]
    raw["parts"] = [
        {
            "step": {
                "file": step_file,
                "solid_parts": ["speaker"],
            }
        }
    ]
    return raw


def _compare_fdtd(
    h5_a: Path,
    h5_b: Path,
    *,
    z_rtol: float,
    w_rtol: float,
    di_rtol: float,
    di_use_db: bool,
    title: str,
) -> tuple[bool, dict[str, Any]]:
    with Result(h5_a) as r_a, Result(h5_b) as r_b:
        f_a, z_a = r_a.z()
        f_b, z_b = r_b.z()
        assert np.allclose(f_a, f_b)
        z_a = np.asarray(z_a, dtype=_C128)
        z_b = np.asarray(z_b, dtype=_C128)
        num = float(np.max(np.abs(z_b - z_a)))
        den = float(np.max(np.abs(z_a)))
        z_ratio = num / max(den, 1e-30)
        z_ok = z_ratio <= z_rtol

        rho = float(r_a.config.air.rho)
        c = float(r_a.config.air.c)
        w_a = 0.5 * rho * c * r_a.S_grid * np.real(z_a)
        w_b = 0.5 * rho * c * r_b.S_grid * np.real(z_b)
        w_ratio = float(np.max(np.abs(w_b - w_a) / np.maximum(w_a, 1e-30)))
        w_ok = w_ratio <= w_rtol

        f_min, f_max = r_a.band
        f_dirs = np.geomspace(f_min, f_max, 5)
        theta = np.deg2rad(np.arange(0.0, 181.0, 5.0))
        max_metric = 0.0
        for phi in (0.0, 0.5 * math.pi):
            d_a = r_a.directivity(theta, phi, f_dirs)
            d_b = r_b.directivity(theta, phi, f_dirs)
            ref = np.max(np.abs(d_a))
            mask = 20 * np.log10(np.maximum(np.abs(d_a) / max(ref, 1e-30), 1e-30)) > -30.0
            if not np.any(mask):
                continue
            ratio = np.where(mask, d_b / np.where(mask, d_a, 1.0), 1.0)
            if di_use_db:
                metric = np.abs(20 * np.log10(np.abs(ratio)))
            else:
                metric = np.abs(ratio - 1.0)
            max_metric = max(max_metric, float(np.max(metric)))
        di_lim = di_rtol if not di_use_db else _REPORT_DI_DB
        di_ok = max_metric <= di_lim

    payload = {
        "z_ratio": z_ratio,
        "w_ratio_max": w_ratio,
        "directivity_metric_max": max_metric,
        "directivity_limit": di_lim,
        "pass": bool(z_ok and w_ok and di_ok),
    }
    di_label = "directivity dB" if di_use_db else "directivity rel"
    _gate_table(
        title,
        [
            ("z (complex)", num, den, z_ratio, z_ok),
            ("power", w_ratio, 0.0, w_ratio, w_ok),
            (di_label, max_metric, di_lim, max_metric / max(di_lim, 1e-30), di_ok),
        ],
    )
    return z_ok and w_ok and di_ok, payload


def _cfl_block(h5: Path) -> dict[str, Any]:
    import h5py

    with h5py.File(h5, "r") as f:
        acc = dict(f["meta/accuracy"].attrs)
    return {
        "cfl_safety_resolved": float(acc["cfl_safety_resolved"]),
        "cfl_safety_source": str(acc["cfl_safety_source"]),
    }


def _dry_run(name: str, cfg: Config) -> None:
    if cfg.geometry == "parametric":
        est = dry_run_geom(cfg)
    else:
        est = run(cfg, dry_run=True, progress=False)
        assert isinstance(est, dict)
    print(
        f"{name}: grid={est.get('grid_shape')}  "
        f"n_steps={est.get('n_steps')}  "
        f"wall_est={est.get('wall_time_s_est', float('nan')):.3g} s"
    )


def main() -> int:
    t0 = time.perf_counter()
    _OUT.mkdir(parents=True, exist_ok=True)
    step_path = _OUT / "c09_named.step"
    cfg_path = _OUT / "c12b_step.json"
    h5_step = _OUT / "step.h5"
    h5_s3p = _OUT / "s3p.h5"
    h5_legacy = _OUT / "legacy_c09.h5"

    fx.c09_named(step_path)
    cfg_path.write_text(json.dumps(_step_config_from_s3p("c09_named.step"), indent=2), encoding="utf-8")

    cfg_step = Config.from_file(cfg_path)
    cfg_s3p = Config.from_json(_S3P.read_text(encoding="utf-8"))
    cfg_legacy = Config.from_json(_LEGACY.read_text(encoding="utf-8"))

    ok = False
    try:
        with keep_awake("step11b C12(b)"):
            _dry_run("step", cfg_step)
            _dry_run("s3p", cfg_s3p)
            run(cfg_step, out_path=h5_step, progress=True)
            run(cfg_s3p, out_path=h5_s3p, progress=True)
            run(cfg_legacy, out_path=h5_legacy, progress=True)

        ok_gate, gate = _compare_fdtd(
            h5_step,
            h5_s3p,
            z_rtol=_GATE_RTOL,
            w_rtol=_GATE_RTOL,
            di_rtol=_GATE_RTOL,
            di_use_db=False,
            title="C12(b) gate (STEP vs s3p)",
        )
        ok_report, report = _compare_fdtd(
            h5_step,
            h5_legacy,
            z_rtol=_REPORT_Z_RTOL,
            w_rtol=_REPORT_W_RTOL,
            di_rtol=_REPORT_DI_DB,
            di_use_db=True,
            title="C12(b) report (STEP vs legacy C9, C12a″ thresholds)",
        )
        cfl_step = _cfl_block(h5_step)
        cfl_s3p = _cfl_block(h5_s3p)
        cfl_ok = (
            cfl_step["cfl_safety_resolved"] == cfl_s3p["cfl_safety_resolved"]
            and cfl_step["cfl_safety_source"] == cfl_s3p["cfl_safety_source"]
        )
        print(
            f"\nCFL: step {cfl_step['cfl_safety_resolved']} ({cfl_step['cfl_safety_source']})  "
            f"s3p {cfl_s3p['cfl_safety_resolved']} ({cfl_s3p['cfl_safety_source']})  "
            f"{'PASS' if cfl_ok else 'FAIL'}"
        )
        ok = ok_gate and cfl_ok
        payload = to_json_safe(
            {
                "gate_step_vs_s3p": gate,
                "report_step_vs_legacy_c9": report,
                "cfl_step": cfl_step,
                "cfl_s3p": cfl_s3p,
                "cfl_match": cfl_ok,
                "paths": {
                    "step_h5": str(h5_step),
                    "s3p_h5": str(h5_s3p),
                    "legacy_h5": str(h5_legacy),
                    "step_config": str(cfg_path),
                    "step_file": str(step_path),
                },
                "pass": ok,
                "report_pass_c12a_prime": ok_report,
                "elapsed_s": time.perf_counter() - t0,
            }
        )
        _JSON.parent.mkdir(parents=True, exist_ok=True)
        _JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {_JSON}")
        print(f"overall C12(b) gate: {'PASS' if ok else 'FAIL'}")
    finally:
        pass
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())