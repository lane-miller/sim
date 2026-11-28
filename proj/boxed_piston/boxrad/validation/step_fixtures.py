"""STEP test fixtures (mm internally; constructor args in meters).

S1-like ``cyl_boss`` embeds a side boss inside the cylinder: ``x_in`` is
``sqrt(r^2 - (w_y/2)^2) - 2 mm`` so the boss cuts below the curved wall and
there is no air wedge under the boss before fuse.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from boxrad.geom import _ocp as ocp

_PKG = Path(__file__).resolve().parents[2]
_C09 = _PKG / "configs" / "c09_box.json"
_SKIN_MM = 0.1
_NESTED_TRANS_MM = (10.0, 20.0, 30.0)
_CYL_BOSS_D_M = 0.20
_CYL_BOSS_L_M = 0.30
_BOSS_W_Y_MM = 80.0
_BOSS_W_Z_MM = 80.0
_BOSS_SKIN_D_MM = 50.0
_BOSS_T_MM = 5.0
_BOSS_EMBED_MM = 2.0


def _c09_defaults() -> dict[str, Any]:
    data = json.loads(_C09.read_text(encoding="utf-8"))
    box = data["box"]
    rad = data["radiator"]
    return {
        "W": float(box["W"]),
        "H": float(box["H"]),
        "D": float(box["D"]),
        "rad_w": float(rad["dims"][0]),
        "rad_h": float(rad["dims"][1]),
        "x_c": float(rad["x_c"]),
        "y_c": float(rad["y_c"]),
    }


def _c09_enclosure_mm(
    W_m: float,
    H_m: float,
    D_m: float,
    x_c_m: float,
    y_c_m: float,
):
    W, H, D = W_m * 1e3, H_m * 1e3, D_m * 1e3
    xc, yc = x_c_m * 1e3, y_c_m * 1e3
    cz = -0.5 * D
    ox = -xc - 0.5 * W
    oy = -yc - 0.5 * H
    oz = cz - 0.5 * D
    return ocp.make_box(W, H, D, (ox, oy, oz))


def _c09_radiator_mm(rad_w_m: float, rad_h_m: float):
    rw, rh = rad_w_m * 1e3, rad_h_m * 1e3
    face = ocp.planar_face_rect((-0.5 * rw, -0.5 * rh, 0.0), rw, rh)
    return ocp.prism_of_face(face, (0.0, 0.0, _SKIN_MM))


def c09_box(
    path: str | Path,
    unit: str = "MM",
    *,
    W: float | None = None,
    H: float | None = None,
    D: float | None = None,
    rad_w: float | None = None,
    rad_h: float | None = None,
    x_c: float | None = None,
    y_c: float | None = None,
) -> None:
    d = _c09_defaults()
    W = d["W"] if W is None else W
    H = d["H"] if H is None else H
    D = d["D"] if D is None else D
    rad_w = d["rad_w"] if rad_w is None else rad_w
    rad_h = d["rad_h"] if rad_h is None else rad_h
    x_c = d["x_c"] if x_c is None else x_c
    y_c = d["y_c"] if y_c is None else y_c
    enc = _c09_enclosure_mm(W, H, D, x_c, y_c)
    rad = _c09_radiator_mm(rad_w, rad_h)
    ocp.write_named_step(
        path,
        [("enclosure", enc), ("radiator", rad)],
        unit=unit,
        quiet=True,
    )


def inch_box(path: str | Path) -> None:
    c09_box(path, unit="INCH")


def nested(path: str | Path) -> None:
    d = _c09_defaults()
    enc = _c09_enclosure_mm(d["W"], d["H"], d["D"], d["x_c"], d["y_c"])
    trsf = ocp.make_translation(_NESTED_TRANS_MM)
    ocp.write_named_step(
        path,
        [("speaker", [("enclosure", enc, trsf)])],
        unit="MM",
        quiet=True,
    )


def ambiguous(path: str | Path) -> None:
    d = _c09_defaults()
    enc_a = _c09_enclosure_mm(d["W"], d["H"], d["D"], d["x_c"], d["y_c"])
    enc_b = ocp.translate(enc_a, (500.0, 0.0, 0.0))
    ocp.write_named_step(
        path,
        [("enclosure", enc_a), ("enclosure", enc_b)],
        unit="MM",
        quiet=True,
    )


def open_shell(path: str | Path) -> None:
    d = _c09_defaults()
    enc = _c09_enclosure_mm(d["W"], d["H"], d["D"], d["x_c"], d["y_c"])
    shell = ocp.remove_face_shell(enc, 0)
    ocp.write_named_step(path, [("enclosure", shell)], unit="MM", quiet=True)


def box_on_slab(path: str | Path) -> None:
    box_c = (0.0, 0.0, 0.15)
    box_s = (0.20, 0.25, 0.30)
    slab_c = (0.06, 0.0, -0.015)
    slab_s = (0.40, 0.35, 0.03)

    def _box_at(center_m, size_m):
        cx, cy, cz = center_m
        sx, sy, sz = size_m
        sx, sy, sz = sx * 1e3, sy * 1e3, sz * 1e3
        cx, cy, cz = cx * 1e3, cy * 1e3, cz * 1e3
        ox = cx - 0.5 * sx
        oy = cy - 0.5 * sy
        oz = cz - 0.5 * sz
        return ocp.make_box(sx, sy, sz, (ox, oy, oz))

    b = _box_at(box_c, box_s)
    s = _box_at(slab_c, slab_s)
    compound = ocp.compound([b, s])
    ocp.write_named_step(path, [("enclosure", compound)], unit="MM", quiet=True)


def _cyl_boss_x_in_mm(r_mm: float, w_y_mm: float, *, tangent: bool) -> float:
    if tangent:
        return r_mm
    return math.sqrt(r_mm * r_mm - (0.5 * w_y_mm) ** 2) - _BOSS_EMBED_MM


def _cyl_boss_arc_integral(
    r_m: float, w_y_m: float, x_in_m: float
) -> float:
    half = 0.5 * w_y_m
    cyl_x = math.sqrt(r_m * r_m - half * half)
    if cyl_x < x_in_m:
        raise AssertionError(
            f"boss embed too shallow: sqrt(r^2-(w_y/2)^2)={cyl_x} < x_in={x_in_m}"
        )

    def _f(y: float) -> float:
        return (y / 2.0) * math.sqrt(r_m * r_m - y * y) + (
            r_m * r_m / 2.0
        ) * math.asin(y / r_m)

    return _f(half) - _f(-half) - w_y_m * x_in_m


def cyl_boss_outside_volume_m3(
    r_m: float,
    w_y_m: float,
    w_z_m: float,
    x_in_m: float,
    x_out_m: float,
) -> float:
    i_term = _cyl_boss_arc_integral(r_m, w_y_m, x_in_m)
    a_out = w_y_m * (x_out_m - x_in_m) - i_term
    return w_z_m * a_out


def cyl_boss_analytic_occ_volume_m3() -> float:
    r_m = 0.5 * _CYL_BOSS_D_M
    r_mm = r_m * 1e3
    w_y_m = _BOSS_W_Y_MM * 1e-3
    w_z_m = _BOSS_W_Z_MM * 1e-3
    x_in_m = _cyl_boss_x_in_mm(r_mm, _BOSS_W_Y_MM, tangent=False) * 1e-3
    x_out_m = (r_mm + _BOSS_T_MM) * 1e-3
    v_cyl = math.pi * r_m * r_m * _CYL_BOSS_L_M
    v_out = cyl_boss_outside_volume_m3(r_m, w_y_m, w_z_m, x_in_m, x_out_m)
    return v_cyl + v_out


def _write_cyl_boss(path: str | Path, *, tangent: bool) -> None:
    r_mm = 0.5 * _CYL_BOSS_D_M * 1e3
    h_mm = _CYL_BOSS_L_M * 1e3
    w_y_mm = _BOSS_W_Y_MM
    w_z_mm = _BOSS_W_Z_MM
    x_in_mm = _cyl_boss_x_in_mm(r_mm, w_y_mm, tangent=tangent)
    x_out_mm = r_mm + _BOSS_T_MM
    dx_mm = x_out_mm - x_in_mm
    z_c = -0.5 * h_mm
    oz = z_c - 0.5 * w_z_mm
    main = ocp.make_cylinder(r_mm, h_mm, (0.0, 0.0, -h_mm), (0.0, 0.0, 1.0))
    boss = ocp.make_box(dx_mm, w_y_mm, w_z_mm, (x_in_mm, -0.5 * w_y_mm, oz))
    body = ocp.unify_same_domain(ocp.fuse(main, boss))
    skin_r_mm = 0.5 * _BOSS_SKIN_D_MM
    skin_face = ocp.planar_face_circle(
        (x_out_mm, 0.0, z_c),
        skin_r_mm,
        (1.0, 0.0, 0.0),
    )
    skin = ocp.prism_of_face(skin_face, (_SKIN_MM, 0.0, 0.0))
    ocp.write_named_step(
        path,
        [("enclosure", body), ("radiator", skin)],
        unit="MM",
        quiet=True,
    )


def cyl_boss(path: str | Path) -> None:
    _write_cyl_boss(path, tangent=False)


def cyl_boss_tangent(path: str | Path) -> None:
    _write_cyl_boss(path, tangent=True)


NESTED_TRANSLATION_M = tuple(v * 1e-3 for v in _NESTED_TRANS_MM)