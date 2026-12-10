"""Validation gate tolerances (C9 and step-13 BEM harness)."""

from __future__ import annotations

# C9 Richardson (docs/validation.md G1x): |z_FDTD,∞ − z_BEM,∞| ≤ 0.005

C9_TOL = {
    # single-h gate at h = 5 mm (Lane, 2026-11-30)
    "z_rel": 0.02,
    "on_axis_db": 0.1,
    "directivity_db": 0.3,
}