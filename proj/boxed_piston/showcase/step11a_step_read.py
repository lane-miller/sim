#!/usr/bin/env python3
"""Step 11a2 showcase: write STEP fixtures, read_step table, mesh montage PNG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

_PKG = Path(__file__).resolve().parents[1]
_OUT_DIR = Path(__file__).resolve().parent / "out" / "step11a"
_PNG = Path(__file__).resolve().parent / "out" / "step11a.png"
_DEFL_M = 1e-4


def _add_mesh(
    ax,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    facecolor,
    edgecolor,
    alpha: float,
) -> None:
    tris = vertices[faces]
    coll = Poly3DCollection(
        tris,
        facecolors=facecolor,
        edgecolors=edgecolor,
        linewidths=0.15,
        alpha=alpha,
    )
    ax.add_collection3d(coll)


@dataclass
class _Fixture:
    stem: str
    writer: Callable[[Path], None]
    expect: str


@dataclass
class _TableRow:
    file: str
    unit: str
    part: str
    n_solids: int | str
    n_tri: int | str
    bbox_m: str
    v_occ: float | str
    v_mesh: float | str
    dv_ok: str
    closed: str
    warnings: str
    pass_col: str


def _fmt_bbox(b: tuple[float, ...]) -> str:
    return (
        f"[{b[0]:.4f},{b[1]:.4f},{b[2]:.4f}]–"
        f"[{b[3]:.4f},{b[4]:.4f},{b[5]:.4f}]"
    )


def _try_read(path: Path) -> tuple[str, Any | None]:
    from boxrad.geom.step_io import read_step

    try:
        return "ok", read_step(path, deflection_m=_DEFL_M)
    except (ValueError, KeyError, RuntimeError) as e:
        return f"REJECTED: {e}", None


def _rows_for_model(stem: str, model) -> list[_TableRow]:
    out: list[_TableRow] = []
    for part in model.parts:
        bound = _DEFL_M * part.occ_area_m2 + 1e-9 * abs(part.occ_volume_m3)
        dv = abs(part.mesh_volume_m3 - part.occ_volume_m3)
        dv_ok = "yes" if dv <= bound else "no"
        cr = part.closed_report
        closed = (
            f"b={cr['n_boundary_edges']} nm={cr['n_nonmanifold_edges']} "
            f"cmp={cr['n_components']}"
        )
        ok = (
            cr["n_boundary_edges"] == 0
            and cr["n_nonmanifold_edges"] == 0
            and dv <= bound
        )
        out.append(
            _TableRow(
                file=stem,
                unit=model.declared_unit,
                part=part.name,
                n_solids=part.n_solids,
                n_tri=part.n_tri,
                bbox_m=_fmt_bbox(model.bbox_m),
                v_occ=part.occ_volume_m3,
                v_mesh=part.mesh_volume_m3,
                dv_ok=dv_ok,
                closed=closed,
                warnings="; ".join(model.warnings) or "—",
                pass_col="PASS" if ok else "CHECK",
            )
        )
    return out


def main() -> None:
    from boxrad.validation import step_fixtures as fx

    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    fixtures = [
        _Fixture("c09_mm", lambda p: fx.c09_box(p, "MM"), "read"),
        _Fixture("c09_inch", fx.inch_box, "read"),
        _Fixture("nested", fx.nested, "read"),
        _Fixture("box_on_slab", fx.box_on_slab, "read"),
        _Fixture("cyl_boss", fx.cyl_boss, "read"),
        _Fixture("cyl_boss_tangent", fx.cyl_boss_tangent, "reject_nm"),
        _Fixture("inch_box", fx.inch_box, "read"),
        _Fixture("open_shell", fx.open_shell, "reject"),
        _Fixture("ambiguous", fx.ambiguous, "ambiguous_part"),
    ]

    table: list[_TableRow] = []
    meshes: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    v_enc_mm: float | None = None
    v_enc_in: float | None = None

    for fix in fixtures:
        path = _OUT_DIR / f"{fix.stem}.step"
        fix.writer(path)
        status, model = _try_read(path)
        if model is not None:
            if fix.expect != "ambiguous_part":
                table.extend(_rows_for_model(fix.stem, model))
                meshes[fix.stem] = [(p.V, p.F) for p in model.parts]
                for p in model.parts:
                    if p.name.strip().lower() == "enclosure":
                        if fix.stem == "c09_mm":
                            v_enc_mm = p.mesh_volume_m3
                        elif fix.stem == "c09_inch":
                            v_enc_in = p.mesh_volume_m3
            if fix.expect == "ambiguous_part":
                try:
                    model.part("enclosure")
                    table.append(
                        _TableRow(
                            file=fix.stem,
                            unit=model.declared_unit,
                            part="enclosure",
                            n_solids="—",
                            n_tri="—",
                            bbox_m="—",
                            v_occ="—",
                            v_mesh="—",
                            dv_ok="—",
                            closed="part('enclosure') did not raise",
                            warnings="—",
                            pass_col="CHECK",
                        )
                    )
                except KeyError as e:
                    table.append(
                        _TableRow(
                            file=fix.stem,
                            unit=model.declared_unit,
                            part="enclosure",
                            n_solids="—",
                            n_tri="—",
                            bbox_m="—",
                            v_occ="—",
                            v_mesh="—",
                            dv_ok="—",
                            closed=f"KeyError: {e}",
                            warnings="—",
                            pass_col="PASS",
                        )
                    )
        else:
            expect_pass = (
                fix.expect == "reject_nm"
                and "n_nonmanifold_edges" in status
            ) or (fix.expect == "reject" and status.startswith("REJECTED"))
            table.append(
                _TableRow(
                    file=fix.stem,
                    unit="—",
                    part="—",
                    n_solids="—",
                    n_tri="—",
                    bbox_m="—",
                    v_occ="—",
                    v_mesh="—",
                    dv_ok="—",
                    closed=status,
                    warnings="—",
                    pass_col="PASS" if expect_pass else "CHECK",
                )
            )

    header = (
        f"{'file':<16} {'unit':<6} {'part':<12} {'nsol':>4} {'ntri':>6} "
        f"{'V_occ':>12} {'V_mesh':>12} {'dVok':>4} {'closed':<28} {'PASS':<6}"
    )
    print(header)
    print("-" * len(header))
    for row in table:
        v_occ = (
            f"{row.v_occ:12.6g}"
            if isinstance(row.v_occ, float)
            else f"{row.v_occ:>12}"
        )
        v_mesh = (
            f"{row.v_mesh:12.6g}"
            if isinstance(row.v_mesh, float)
            else f"{row.v_mesh:>12}"
        )
        nsol = f"{row.n_solids:>4}" if isinstance(row.n_solids, int) else f"{row.n_solids:>4}"
        ntri = f"{row.n_tri:>6}" if isinstance(row.n_tri, int) else f"{row.n_tri:>6}"
        print(
            f"{row.file:<16} {row.unit:<6} {row.part:<12} {nsol} {ntri} "
            f"{v_occ} {v_mesh} {row.dv_ok:>4} {row.closed:<28} {row.pass_col:<6}"
        )
        if row.warnings != "—":
            print(f"  warnings: {row.warnings}")

    fig, axes = plt.subplots(2, 3, subplot_kw={"projection": "3d"}, figsize=(14, 9))

    def _panel(ax, key: str, title: str, lim: tuple | None = None) -> None:
        if key not in meshes:
            ax.set_title(f"{title} (n/a)")
            return
        for vi, (v, f) in enumerate(meshes[key]):
            color = (0.75, 0.75, 0.85, 0.35) if vi == 0 else (1.0, 0.55, 0.2, 0.85)
            ec = (0.35, 0.35, 0.45, 0.8) if vi == 0 else (0.7, 0.3, 0.05, 1.0)
            _add_mesh(ax, v, f, facecolor=color, edgecolor=ec, alpha=color[3])
        v0 = meshes[key][0][0]
        ax.auto_scale_xyz(v0[:, 0], v0[:, 1], v0[:, 2])
        if lim is not None:
            ax.set_xlim(lim[0], lim[1])
            ax.set_ylim(lim[2], lim[3])
            ax.set_zlim(lim[4], lim[5])
        ax.set_title(title)
        ax.set_box_aspect((1, 1, 1))

    ax_list = axes.ravel()
    _panel(ax_list[0], "c09_mm", "c09 mm")
    if "c09_mm" in meshes:
        ax = ax_list[1]
        v, f = meshes["c09_mm"][0]
        _add_mesh(
            ax,
            v,
            f,
            facecolor=(0.7, 0.7, 0.7, 0.25),
            edgecolor=(0.4, 0.4, 0.4, 0.8),
            alpha=0.25,
        )
        ax.auto_scale_xyz(v[:, 0], v[:, 1], v[:, 2])
        if v_enc_mm is not None and v_enc_in is not None:
            dv = abs(v_enc_mm - v_enc_in)
            title = f"c09 mm / inch overlay\nmax |V_mm - V_inch| = {dv:.6g} m"
        else:
            title = "c09 mm / inch overlay"
        ax.set_title(title)
    else:
        ax_list[1].set_title("c09 inch overlay (n/a)")
    _panel(ax_list[2], "nested", "nested")
    _panel(ax_list[3], "box_on_slab", "box_on_slab")
    _panel(ax_list[4], "cyl_boss", "cyl_boss")
    _panel(
        ax_list[5],
        "cyl_boss",
        "cyl_boss boss close-up",
        lim=(0.08, 0.12, -0.04, 0.04, -0.20, -0.10),
    )
    fig.tight_layout()
    _PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_PNG, dpi=140)
    n_pass = sum(1 for r in table if r.pass_col == "PASS")
    print(f"\nsummary: {n_pass}/{len(table)} rows PASS, wrote {_PNG}")


if __name__ == "__main__":
    main()