#!/usr/bin/env python3
"""Step 11b2: c09 dome vs flat circle (dry run only, seconds; outputs overwritten in place)."""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

_PKG = Path(__file__).resolve().parents[1]
_SHOWCASE = _PKG / "configs" / "showcase"
_S3P = _SHOWCASE / "s3p_c09_parametric.json"
_OUT = Path(__file__).resolve().parent / "out" / "step11b2"
_PNG = Path(__file__).resolve().parent / "out" / "step11b2.png"

_HD_M = 0.01
_A_M = 0.025

sys.path.insert(0, str(_PKG))

from boxrad.config import Config  # noqa: E402
from boxrad.cutcell import compute_fractions  # noqa: E402
from boxrad.geom.geometry import build_geometry  # noqa: E402
from boxrad.geomderive import cut_grid, derive_geom  # noqa: E402
from boxrad.plot.geometry import plot_geometry  # noqa: E402
from boxrad.report import format_geom_report, geom_report  # noqa: E402
from boxrad.validation import step_fixtures as fx  # noqa: E402
from boxrad.validation.dome_rim import in_plane_radii, ordered_rim_vertices  # noqa: E402


def _rel(a: float, b: float, rtol: float) -> bool:
    if b == 0.0:
        return abs(a) <= rtol
    return abs(a - b) <= rtol * abs(b)


def _s3p_step_cfg(step_file: str, *, skin_part: str, axis: list[float] | None = None) -> dict[str, Any]:
    raw = json.loads(_S3P.read_text(encoding="utf-8"))
    raw["geometry"] = "step"
    raw.pop("box", None)
    rad: dict[str, Any] = {"name": "woofer", "part": skin_part, "motion": "axial"}
    if axis is not None:
        rad["axis"] = axis
    raw["radiators"] = [rad]
    raw["parts"] = [{"step": {"file": step_file, "solid_parts": ["speaker"]}}]
    return raw


def _print_dry_run(label: str, cfg_path: Path, cfg: Config) -> dict[str, Any]:
    rep = geom_report(cfg, config_dir=cfg_path.parent, cfg_path=cfg_path)
    print(f"\n=== {label} dry-run report ===")
    print(format_geom_report(rep), end="")
    return rep


def _comparison_row(label: str, rep: dict[str, Any], rd_kind: str) -> None:
    rd = rep["radiators"][0]
    fr = rep["fractions"]
    tm = rep["time"]
    print(
        f"{label:<12} {rd_kind:<8} {rd['S_exact_m2']:.6g} {rd['S_grid_m2']:.6g} "
        f"{fr['n_cut_cells']:>6} {fr['n_floored']:>6} "
        f"{fr['delta_eq_over_h']:.4g} "
        f"{tm['cfl_safety_resolved']:.4g} ({tm['cfl_safety_source']})"
    )


def _dome_metrics_table(cfg_path: Path, cfg: Config) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        geom = build_geometry(cfg, config_dir=cfg_path.parent)
    assert geom is not None
    derived, gg = derive_geom(cfg, geom)
    fr = compute_fractions(geom, cut_grid(gg))
    rd = geom.radiators[0]
    a = _A_M
    pi_a2 = math.pi * a * a
    sum_a = float(np.sum(fr.radiator_a[0]))
    rim_a = float(rd.outline.area)
    s_exact = float(rd.area)
    center = np.asarray(rd.pose.position, dtype=np.float64)
    e_hat = np.asarray(rd.pose.R[:, 2], dtype=np.float64)
    defl = float(geom.provenance["deflection_m"])
    rim, theta, n_rim_edges = ordered_rim_vertices(
        rd.vertices_world,
        rd.triangles,
        center=center,
        e_hat=e_hat,
        a=a,
        deflection_m=defl,
    )
    radii = in_plane_radii(rim, center, e_hat)
    max_r_err = float(np.max(np.abs(radii - a)))
    theta_min, theta_max = float(np.min(theta)), float(np.max(theta))
    theta_target = 2.0 * math.pi / n_rim_edges
    gap = pi_a2 - sum_a
    seg = float(np.sum(0.5 * a * a * (theta - np.sin(theta))))
    sag = a * (1.0 - np.cos(0.5 * theta))
    s_max = float(np.max(sag))
    bound = (4.0 / 3.0) * (s_max / a) * pi_a2
    axis = np.asarray(cfg.geometry_spec.radiators[0].axis or [0.0, 0.0, 1.0], dtype=np.float64)

    checks: list[tuple[str, str, Any, Any, str]] = [
        ("kind", "", rd.kind, "mesh3d", "PASS" if rd.kind == "mesh3d" else "FAIL"),
        (
            "axis (z)",
            "",
            [float(axis[i]) for i in range(3)],
            [0.0, 0.0, 1.0],
            "PASS"
            if np.max(np.abs(axis / np.linalg.norm(axis) - np.array([0, 0, 1.0]))) <= 1e-12
            else "CHECK",
        ),
        ("depth_m", "hd", float(rd.depth_m), _HD_M, "PASS" if abs(rd.depth_m - _HD_M) <= defl else "CHECK"),
        ("n_rim_edges", "", n_rim_edges, "—", "—"),
        (
            "theta_min",
            "2π/N",
            theta_min,
            theta_target,
            "PASS" if abs(theta_min - theta_target) <= 1e-12 else "FAIL",
        ),
        (
            "theta_max",
            "2π/N",
            theta_max,
            theta_target,
            "PASS" if abs(theta_max - theta_target) <= 1e-12 else "FAIL",
        ),
        ("max |r−a| (m)", "", max_r_err, 0.0, "PASS" if max_r_err <= 1e-9 else "FAIL"),
        ("sum radiator_a", "", sum_a, rim_a, "PASS" if _rel(sum_a, rim_a, 1e-12) else "FAIL"),
        ("rim polygon area", "", rim_a, sum_a, "PASS" if _rel(rim_a, sum_a, 1e-12) else "FAIL"),
        ("S_exact", "", s_exact, sum_a, "PASS" if _rel(s_exact, sum_a, 1e-12) else "FAIL"),
        ("π a²", "", pi_a2, pi_a2, "—"),
        ("π a² − sum_a", "seg sum", gap, seg, "PASS" if abs(gap - seg) <= 1e-12 * pi_a2 else "FAIL"),
        (
            "bound (4/3)(s_max/a)πa²",
            "",
            gap,
            bound,
            "PASS" if gap <= bound + 1e-15 * max(pi_a2, 1.0) else "CHECK",
        ),
        ("sum θ", "2π", float(np.sum(theta)), 2.0 * math.pi, "PASS" if abs(float(np.sum(theta)) - 2 * math.pi) <= 1e-12 else "FAIL"),
    ]

    print("\n=== dome mesh3d vs analytic ===")
    print(f"{'quantity':<28} {'analytic/ref':>14} {'value':>14} {'ref2':>14}  PASS")
    for qty, ref_lbl, val, ref, status in checks:
        ref_s = f"{ref:.6g}" if isinstance(ref, float) else str(ref)
        val_s = f"{val:.6g}" if isinstance(val, float) else str(val)
        ref2 = ref_lbl if ref_lbl else "—"
        print(f"{qty:<28} {ref2:>14} {val_s:>14} {ref_s:>14}  {status}")
    print(f"  s_max={s_max:.6g} m  seg={seg:.6g}  bound={bound:.6g}")


def main() -> int:
    t0 = time.perf_counter()
    _OUT.mkdir(parents=True, exist_ok=True)

    dome_step = _OUT / "c09_dome.step"
    flat_step = _OUT / "c09_flat_circle.step"
    fx.c09_dome(dome_step, hd_mm=_HD_M * 1e3)
    fx.c09_circle_skin_d50(flat_step)

    dome_cfg_data = _s3p_step_cfg("c09_dome.step", skin_part="dome_skin", axis=[0.0, 0.0, 1.0])
    flat_cfg_data = _s3p_step_cfg("c09_flat_circle.step", skin_part="woofer_skin")

    dome_cfg_path = _OUT / "c09_dome.json"
    flat_cfg_path = _OUT / "c09_flat_circle.json"
    dome_cfg_path.write_text(json.dumps(dome_cfg_data, indent=2), encoding="utf-8")
    flat_cfg_path.write_text(json.dumps(flat_cfg_data, indent=2), encoding="utf-8")

    dome_cfg = Config.from_file(dome_cfg_path)
    flat_cfg = Config.from_file(flat_cfg_path)

    _dome_metrics_table(dome_cfg_path, dome_cfg)
    rep_dome = _print_dry_run("dome", dome_cfg_path, dome_cfg)
    rep_flat = _print_dry_run("flat circle d=50 mm", flat_cfg_path, flat_cfg)

    print("\n=== comparison (s3p numerics) ===")
    print(
        f"{'case':<12} {'kind':<8} {'S_exact':>10} {'S_grid':>10} "
        f"{'n_cut':>6} {'n_fl':>6} {'δ_eq/h':>8}  cfl"
    )
    _comparison_row("dome", rep_dome, rep_dome["radiators"][0]["shape"])
    _comparison_row("flat", rep_flat, rep_flat["radiators"][0]["shape"])

    paths = (dome_cfg_path, flat_cfg_path)
    titles = ("c09 dome (mesh3d)", "c09 flat circle d=50 mm")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, path, title in zip(axes, paths, titles, strict=True):
        panel = _OUT / f"_{path.stem}_panel.png"
        plot_geometry(path, out=panel, show=False, name=title)
        ax.imshow(mpimg.imread(panel))
        ax.set_title(title)
        ax.axis("off")
        panel.unlink(missing_ok=True)
    fig.tight_layout()
    _PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_PNG, dpi=140)
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    print(f"\nwrote {_OUT}/ (STEP + JSON)  and  {_PNG}  ({elapsed:.2f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())