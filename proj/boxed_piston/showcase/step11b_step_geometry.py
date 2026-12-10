#!/usr/bin/env python3
"""Step 11b1b: S5/S6 STEP geometry dry-run showcase (seconds, no stepping)."""

from __future__ import annotations

import json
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
_OUT = Path(__file__).resolve().parent / "out" / "step11b"
_PNG = Path(__file__).resolve().parent / "out" / "step11b.png"

sys.path.insert(0, str(_PKG))

from boxrad.config import Config  # noqa: E402
from boxrad.cutcell import compute_fractions  # noqa: E402
from boxrad.geom.geometry import build_geometry, radiator_clearance  # noqa: E402
from boxrad.geomderive import cut_grid, derive_geom  # noqa: E402
from boxrad.plot.geometry import plot_geometry  # noqa: E402
from boxrad.report import format_geom_report, geom_report  # noqa: E402
from boxrad.validation import step_fixtures as fx  # noqa: E402


def _step_cfg(step_file: str, showcase_name: str, *, solid_parts: list[str]) -> dict[str, Any]:
    raw = json.loads((_SHOWCASE / showcase_name).read_text(encoding="utf-8"))
    raw["geometry"] = "step"
    raw.pop("box", None)
    skin_part = {"woofer": "woofer_skin", "tweeter": "tweeter_skin", "radiator": "woofer_skin"}
    rads = []
    for r in raw.get("radiators", []):
        nm = r["name"]
        part = skin_part.get(nm, f"{nm}_skin")
        rads.append({"name": nm, "part": part, "motion": "axial"})
    raw["radiators"] = rads
    raw["parts"] = [{"step": {"file": step_file, "solid_parts": solid_parts}}]
    return raw


def _compare_table(
    label: str,
    cfg_p: Config,
    cfg_s: Config,
    out_dir: Path,
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g_p = build_geometry(cfg_p)
        g_s = build_geometry(cfg_s, config_dir=out_dir)
    assert g_p is not None and g_s is not None
    _, gg_p = derive_geom(cfg_p, g_p)
    _, gg_s = derive_geom(cfg_s, g_s)
    fr_p = compute_fractions(g_p, cut_grid(gg_p))
    fr_s = compute_fractions(g_s, cut_grid(gg_s))
    print(f"\n{label} parametric vs STEP")
    print(
        f"{'radiator':<10} {'n_cut p/s':>16} {'S_grid p/s':>22} "
        f"{'clear min p/s':>22} {'solid V p/s':>22}  note"
    )
    for rp, rs in zip(g_p.radiators, g_s.radiators, strict=True):
        cmin_p, _ = radiator_clearance(g_p, rp, n=64)
        cmin_s, _ = radiator_clearance(g_s, rs, n=64)
        rad_s_p = fr_p.stats.get("radiator_S") or []
        rad_s_s = fr_s.stats.get("radiator_S") or []
        ji = g_p.radiators.index(rp)
        jk = g_s.radiators.index(rs)
        sg_p = float(rad_s_p[ji]) if ji < len(rad_s_p) else float("nan")
        sg_s = float(rad_s_s[jk]) if jk < len(rad_s_s) else float("nan")
        nc_p = int(fr_p.stats.get("n_cut_cells", 0))
        nc_s = int(fr_s.stats.get("n_cut_cells", 0))
        sh = cfg_p.geometry_spec.radiators[ji].shape
        note = "exact" if sh is not None and sh.kind == "rect" else "report (chord)"
        print(
            f"{rp.name:<10} {nc_p}/{nc_s:>14} "
            f"{sg_p:.6g}/{sg_s:.6g} "
            f"{cmin_p:.6g}/{cmin_s:.6g} "
            f"{g_p.solid.volume:.6g}/{g_s.solid.volume:.6g}  {note}"
        )


def _print_radiator_details(cfg_path: Path, cfg: Config, tag: str) -> None:
    rep = geom_report(cfg, cfg_path=cfg_path)
    print(format_geom_report(rep), end="")
    print(f"--- {tag} dry-run report ---")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = build_geometry(cfg, config_dir=cfg_path.parent)
    assert g is not None
    for rd in g.radiators:
        cmin, cmed = radiator_clearance(g, rd, n=64)
        bm = rd.boss_margin_m
        bm_s = f"{bm:.6g}" if np.isfinite(bm) else "n/a"
        print(
            f"  {rd.name}: pose={rd.pose.position}  n̂={rd.pose.normal}  "
            f"S_exact={rd.area:.6g} m²  boss margin={bm_s} m  "
            f"clearance min/med={cmin:.6g}/{cmed:.6g} m"
        )


def main() -> int:
    t0 = time.perf_counter()
    _OUT.mkdir(parents=True, exist_ok=True)
    cases = (
        ("s5", "s5_platform.json", fx.s5_named, "s5.step", ["speaker", "platform"]),
        ("s6", "s6_downfire.json", fx.s6_named, "s6.step", ["body", "platform"]),
    )
    paths: dict[str, Path] = {}
    for key, showcase, writer, step_name, solids in cases:
        step_path = _OUT / step_name
        writer(step_path)
        cfg_data = _step_cfg(step_name, showcase, solid_parts=solids)
        cfg_path = _OUT / f"{key}_step.json"
        cfg_path.write_text(json.dumps(cfg_data, indent=2), encoding="utf-8")
        paths[key] = cfg_path
        _print_radiator_details(cfg_path, Config.from_dict(cfg_data), key)
        par_path = _SHOWCASE / showcase
        _compare_table(key.upper(), Config.from_json(par_path.read_text()), Config.from_dict(cfg_data), _OUT)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (key, title) in zip(axes, (("s5", "S5 platform"), ("s6", "S6 downfire"))):
        panel = _OUT / f"_{key}_panel.png"
        plot_geometry(paths[key], out=panel, show=False, name=title)
        ax.imshow(mpimg.imread(panel))
        ax.set_title(title)
        ax.axis("off")
        panel.unlink(missing_ok=True)
    fig.tight_layout()
    _PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_PNG, dpi=140)
    plt.close(fig)
    print(f"\nwrote {_PNG}  ({time.perf_counter() - t0:.2f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())