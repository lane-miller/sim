#!/usr/bin/env python3
"""Peak RSS and assembly-time scaling for Burton–Miller solves (spawned children)."""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PKG))

from boxrad.post.bem_ref import (  # noqa: E402
    BemMeshData,
    BemPrecision,
    icosphere,
    mesh_max_aspect_ratio,
    print_bem_numba_threading,
    solve,
)

_F64 = np.float64
_A_SPHERE = 0.1
_F_PROBE_HZ = 1000.0
_RHO = 1.204
_C = 343.0
_H_LIST_M = (0.06, 0.03, 0.015)
_EXPECTED_N_TRI = (80, 320, 1280)
_FIT_H_M = frozenset((_H_LIST_M[1], _H_LIST_M[2]))
_PRECISIONS: tuple[BemPrecision, ...] = ("double", "single")


@dataclass(frozen=True)
class ProbeRow:
    precision: BemPrecision
    n_tri: int
    n_vertices: int
    h_m: float
    assembly_s: float
    solve_s: float
    peak_rss_bytes: int
    wall_s: float
    cpu_s: float

    @property
    def n_vert_sq(self) -> float:
        return float(self.n_vertices) ** 2


def _sphere_bem_mesh(a: float, h: float) -> BemMeshData:
    grid = icosphere(a, h)
    verts = np.asarray(grid.vertices, dtype=_F64).T
    tri = np.asarray(grid.elements, dtype=np.int32).T
    n = int(tri.shape[0])
    return BemMeshData(
        vertices=verts,
        triangles=tri,
        radiator_id=np.ones(n, dtype=np.int32),
        w_t=np.ones(n, dtype=_F64),
        n_tri=n,
        n_dof=int(verts.shape[0]),
        max_aspect_ratio=mesh_max_aspect_ratio(verts, tri),
    )


def _worker(payload: dict[str, Any]) -> dict[str, Any]:
    a = float(payload["a"])
    h = float(payload["h"])
    f_hz = float(payload["f_hz"])
    precision = str(payload["precision"])
    t0 = time.perf_counter()
    bem = _sphere_bem_mesh(a, h)
    t_asm = 0.0
    t_slv = 0.0
    sol = solve(
        bem,
        f_hz,
        rho=_RHO,
        c=_C,
        vn_P0=1.0,
        precision=precision,  # type: ignore[arg-type]
        log_numba_threads=False,
    )
    wall_s = time.perf_counter() - t0
    usage = resource.getrusage(resource.RUSAGE_SELF)
    cpu_s = float(usage.ru_utime + usage.ru_stime)
    stats = sol.stats
    if stats is not None:
        t_asm = float(stats.assemble_s)
        t_slv = float(stats.solve_s)
    peak = int(usage.ru_maxrss)
    cpu_ratio = cpu_s / max(wall_s, 1e-30)
    print(
        f"child  precision={precision}  n_tri={bem.n_tri}  n_vertices={bem.n_dof}  "
        f"assembly_s={t_asm:.3f}  solve_s={t_slv:.3f}  peak_RSS={peak} B  "
        f"wall_s={wall_s:.3f}  cpu_s={cpu_s:.3f}  cpu/wall={cpu_ratio:.2f}",
        flush=True,
    )
    return {
        "precision": precision,
        "n_tri": bem.n_tri,
        "n_vertices": bem.n_dof,
        "h_m": h,
        "assembly_s": t_asm,
        "solve_s": t_slv,
        "peak_rss_bytes": peak,
        "wall_s": wall_s,
        "cpu_s": cpu_s,
    }


def _fit_power(xs: list[float], ys: list[float]) -> tuple[float, float]:
    if len(xs) < 2:
        return float("nan"), float("nan")
    lx = np.log(np.asarray(xs, dtype=_F64))
    ly = np.log(np.asarray(ys, dtype=_F64))
    p, log_c = np.polyfit(lx, ly, 1)
    return float(math.exp(log_c)), float(p)


def _print_operator_report() -> None:
    print("\nBurton–Miller operator spaces (boxrad.post.bem_ref.solve, bempp-cl):")
    print("  space_p: P, 1  (continuous piecewise-linear scalars on triangles)")
    print("  space_q: DP, 0 (discontinuous piecewise-constant / local DP0)")
    print("  id_pp:     sparse identity  domain P1  → range P1")
    print("  id_qp:     sparse identity  domain DP0 → dual_to_range P1")
    print("  slp:       Helmoltz single_layer   domain DP0 → range P1")
    print("  dlp:       Helmoltz double_layer   domain P1  → range P1")
    print("  adlp:      adjoint_double_layer    domain DP0 → range P1")
    print("  hyp:       hypersingular           domain P1  → range P1")
    print("  LHS dtype: complex128 (precision='double') or complex64 (precision='single').")


def _print_fits(rows: list[ProbeRow]) -> None:
    for prec in _PRECISIONS:
        fit_rows = [r for r in rows if r.precision == prec and r.h_m in _FIT_H_M]
        if len(fit_rows) < 2:
            print(f"\nfit [{prec}]  skipped (need h=0.03 and 0.015; got {len(fit_rows)} points)")
            continue
        xs = [r.n_vert_sq for r in fit_rows]
        rss_c, rss_p = _fit_power(xs, [float(r.peak_rss_bytes) for r in fit_rows])
        asm_c, asm_p = _fit_power(xs, [float(r.assembly_s) for r in fit_rows])
        print(
            f"\nfit [{prec}]  peak_RSS = {rss_c:.4g} * n_vertices²^{rss_p:.3f}  "
            f"(bytes; macOS ru_maxrss; h=0.03, 0.015 only)"
        )
        print(f"fit [{prec}]  assembly_s = {asm_c:.4g} * n_vertices²^{asm_p:.3f}  (s)")


def main() -> int:
    parser = argparse.ArgumentParser(description="BEM memory / assembly scaling probe")
    parser.add_argument("--a", type=float, default=_A_SPHERE, help="Sphere radius (m)")
    parser.add_argument("--f", type=float, default=_F_PROBE_HZ, help="Solve frequency (Hz)")
    args = parser.parse_args()
    a = float(args.a)
    f_hz = float(args.f)

    print_bem_numba_threading()

    if len(_H_LIST_M) != len(_EXPECTED_N_TRI):
        raise RuntimeError("_H_LIST_M and _EXPECTED_N_TRI length mismatch")

    ctx = mp.get_context("spawn")
    rows: list[ProbeRow] = []

    for h, n_expect in zip(_H_LIST_M, _EXPECTED_N_TRI, strict=True):
        for precision in _PRECISIONS:
            mesh_preview = _sphere_bem_mesh(a, float(h))
            print(
                f"probe h={h * 1e3:.4g} mm  precision={precision}  "
                f"expect n_tri≈{n_expect}  actual n_tri={mesh_preview.n_tri}  spawning …",
                flush=True,
            )
            t0 = time.perf_counter()
            with ctx.Pool(1) as pool:
                raw = pool.apply(
                    _worker,
                    (
                        {
                            "a": a,
                            "h": float(h),
                            "f_hz": f_hz,
                            "precision": precision,
                        },
                    ),
                )
            elapsed = time.perf_counter() - t0
            row = ProbeRow(
                precision=precision,  # type: ignore[arg-type]
                n_tri=int(raw["n_tri"]),
                n_vertices=int(raw["n_vertices"]),
                h_m=float(raw["h_m"]),
                assembly_s=float(raw["assembly_s"]),
                solve_s=float(raw["solve_s"]),
                peak_rss_bytes=int(raw["peak_rss_bytes"]),
                wall_s=float(raw["wall_s"]),
                cpu_s=float(raw["cpu_s"]),
            )
            rows.append(row)
            cpu_ratio = row.cpu_s / max(row.wall_s, 1e-30)
            print(
                f"  parent wall {elapsed:.1f} s  child wall={row.wall_s:.2f}s  "
                f"cpu={row.cpu_s:.2f}s  cpu/wall={cpu_ratio:.2f}  "
                f"n_tri={row.n_tri}  RSS={row.peak_rss_bytes / 1e6:.1f} MB",
                flush=True,
            )

    print(
        "\n  {'prec':>6}  {'h_mm':>8}  {'n_tri':>8}  {'n_vert':>8}  "
        "{'asm_s':>8}  {'solve_s':>8}  {'RSS_MB':>10}  {'cpu/wall':>8}"
    )
    for r in rows:
        ratio = r.cpu_s / max(r.wall_s, 1e-30)
        print(
            f"  {r.precision:>6}  {r.h_m * 1e3:8.4g}  {r.n_tri:8d}  {r.n_vertices:8d}  "
            f"{r.assembly_s:8.2f}  {r.solve_s:8.2f}  {r.peak_rss_bytes / 1e6:10.1f}  "
            f"{ratio:8.2f}"
        )

    _print_fits(rows)
    _print_operator_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())