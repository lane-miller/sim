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
_SHOWCASE = _PKG / "configs" / "showcase"
_S3P = _SHOWCASE / "s3p_c09_parametric.json"
_S5 = _SHOWCASE / "s5_platform.json"
_S6 = _SHOWCASE / "s6_downfire.json"
_SKIN_MM = 0.1
_NESTED_TRANS_MM = (10.0, 20.0, 30.0)
_CYL_BOSS_D_M = 0.20
_CYL_BOSS_L_M = 0.30
_BOSS_W_Y_MM = 80.0
_BOSS_W_Z_MM = 80.0
_BOSS_SKIN_D_MM = 50.0
_BOSS_T_MM = 5.0
_BOSS_EMBED_MM = 2.0


def _load_showcase_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def c09_box_center_cad_m() -> tuple[float, float, float]:
    """Center of the c09 / c09_named ``speaker`` box in CAD coordinates (meters)."""
    d = _c09_defaults()
    return (-d["x_c"], -d["y_c"], -0.5 * d["D"])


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
    return ocp.make_box(rw, rh, _SKIN_MM, (-0.5 * rw, -0.5 * rh, 0.0))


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


def _box_at_center(center_m, size_m):
    cx, cy, cz = center_m
    sx, sy, sz = size_m
    sx, sy, sz = sx * 1e3, sy * 1e3, sz * 1e3
    cx, cy, cz = cx * 1e3, cy * 1e3, cz * 1e3
    ox = cx - 0.5 * sx
    oy = cy - 0.5 * sy
    oz = cz - 0.5 * sz
    return ocp.make_box(sx, sy, sz, (ox, oy, oz))


def _disk_skin_y_m(center_m: tuple[float, float, float], d_m: float, y_face_m: float):
    """Thin circular skin on a +Y face (disk centered at center_m, face at y_face_m)."""
    r_mm = 0.5 * d_m * 1e3
    cx, _, cz = center_m
    y0_mm = y_face_m * 1e3
    return ocp.make_cylinder(
        r_mm,
        _SKIN_MM,
        (cx * 1e3, y0_mm, cz * 1e3),
        (0.0, 1.0, 0.0),
    )


def _disk_skin_neg_z_m(center_m: tuple[float, float, float], d_m: float):
    r_mm = 0.5 * d_m * 1e3
    cx, _, cz = center_m
    z0_mm = center_m[2] * 1e3
    return ocp.make_cylinder(
        r_mm,
        _SKIN_MM,
        (cx * 1e3, 0.0, z0_mm),
        (0.0, 0.0, -1.0),
    )


def s5_named(path: str | Path, unit: str = "MM") -> None:
    """STEP twin of showcase s5_platform (speaker, platform, woofer/tweeter skins)."""
    data = _load_showcase_json(_S5)
    parts = data["parts"]
    rads = data["radiators"]
    sp = tuple(float(x) for x in parts[0]["position"])
    ss = tuple(float(x) for x in parts[0]["box"]["size"])
    pl = tuple(float(x) for x in parts[1]["position"])
    sl = tuple(float(x) for x in parts[1]["box"]["size"])
    y_face = sp[1] + 0.5 * ss[1]
    b = _box_at_center(sp, ss)
    platform = _box_at_center(pl, sl)
    woofer = rads[0]
    tweeter = rads[1]
    w_c = tuple(float(x) for x in woofer["position"])
    t_c = tuple(float(x) for x in tweeter["position"])
    w_d = float(woofer["circle"]["d"])
    t_d = float(tweeter["circle"]["d"])
    w_skin = _disk_skin_y_m(w_c, w_d, y_face)
    t_skin = _disk_skin_y_m(t_c, t_d, y_face)
    ocp.write_named_step(
        path,
        [
            ("speaker", b),
            ("platform", platform),
            ("woofer_skin", w_skin),
            ("tweeter_skin", t_skin),
        ],
        unit=unit,
        quiet=True,
    )


def box_on_slab_with_skin(path: str | Path) -> None:
    s5_named(path)


def s6_named(path: str | Path, unit: str = "MM") -> None:
    """STEP twin of showcase s6_downfire (body, platform, down-firing woofer_skin)."""
    data = _load_showcase_json(_S6)
    parts = data["parts"]
    rad = data["radiators"][0]
    bc = tuple(float(x) for x in parts[0]["position"])
    cyl = parts[0]["cylinder"]
    body_r = 0.5 * float(cyl["d"])
    body_h = float(cyl["length"])
    r_mm = body_r * 1e3
    h_mm = body_h * 1e3
    z_c_mm = bc[2] * 1e3
    body = ocp.make_cylinder(
        r_mm,
        h_mm,
        (0.0, 0.0, z_c_mm - 0.5 * h_mm),
        (0.0, 0.0, 1.0),
    )
    pl = tuple(float(x) for x in parts[1]["position"])
    sl = tuple(float(x) for x in parts[1]["box"]["size"])
    platform = _box_at_center(pl, sl)
    w_c = tuple(float(x) for x in rad["position"])
    w_d = float(rad["circle"]["d"])
    skin = _disk_skin_neg_z_m(w_c, w_d)
    ocp.write_named_step(
        path,
        [("body", body), ("platform", platform), ("woofer_skin", skin)],
        unit=unit,
        quiet=True,
    )


def box_on_slab(path: str | Path) -> None:
    box_c = (0.0, 0.0, 0.15)
    box_s = (0.20, 0.25, 0.30)
    slab_c = (0.06, 0.0, -0.015)
    slab_s = (0.40, 0.35, 0.03)
    b = _box_at_center(box_c, box_s)
    s = _box_at_center(slab_c, slab_s)
    enc = ocp.compound([b, s])
    ocp.write_named_step(
        path,
        [("enclosure", enc)],
        unit="MM",
        quiet=True,
    )


def box_sunk_5mm(path: str | Path) -> None:
    box_c = (0.0, 0.0, 0.15 - 0.005)
    box_s = (0.20, 0.25, 0.30)
    slab_c = (0.06, 0.0, -0.015)
    slab_s = (0.40, 0.35, 0.03)
    b = _box_at_center(box_c, box_s)
    s = _box_at_center(slab_c, slab_s)
    ocp.write_named_step(
        path,
        [("speaker", b), ("platform", s)],
        unit="MM",
        quiet=True,
    )


def cylinder_above_slab(path: str | Path) -> None:
    s6_named(path)


def _s3p_box_mm():
    data = _load_showcase_json(_S3P)
    part = data["parts"][0]
    size = [float(x) for x in part["box"]["size"]]
    pos = [float(x) for x in part["position"]]
    sx, sy, sz = (v * 1e3 for v in size)
    cx, cy, cz = (v * 1e3 for v in pos)
    ox, oy, oz = (cx - 0.5 * sx, cy - 0.5 * sy, cz - 0.5 * sz)
    return sx, sy, sz, ox, oy, oz


def _c09_enclosure_only():
    sx, sy, sz, ox, oy, oz = _s3p_box_mm()
    return ocp.make_box(sx, sy, sz, (ox, oy, oz))


def c09_named(path: str | Path, unit: str = "MM") -> None:
    """STEP twin of showcase s3p: box pose and centered radiator at the world origin."""
    data = _load_showcase_json(_S3P)
    rect = data["radiators"][0]["rect"]
    enc = _c09_enclosure_only()
    rw, rh = float(rect["w"]) * 1e3, float(rect["h"]) * 1e3
    rad = ocp.make_box(rw, rh, _SKIN_MM, (-0.5 * rw, -0.5 * rh, 0.0))
    ocp.write_named_step(
        path,
        [("speaker", enc), ("woofer_skin", rad)],
        unit=unit,
        quiet=True,
    )


def c09_l_skin(path: str | Path, unit: str = "MM") -> None:
    """L-shaped flat skin on the c09 front face (single +Z prism, CAD z=0 base)."""
    enc = _c09_enclosure_only()
    ring = [
        (-40.0, -30.0),
        (40.0, -30.0),
        (40.0, -10.0),
        (-20.0, -10.0),
        (-20.0, 30.0),
        (-40.0, 30.0),
    ]
    rad = ocp.make_prism_polygon_xy(ring, _SKIN_MM, z0=0.0)
    ocp.write_named_step(
        path,
        [("speaker", enc), ("woofer_skin", rad)],
        unit=unit,
        quiet=True,
    )


def c09_circle_skin(path: str | Path, unit: str = "MM") -> None:
    """Circular flat skin on the c09 front face (single circular wire, +Z prism)."""
    enc = _c09_enclosure_only()
    face = ocp.planar_face_circle((0.0, 0.0, 0.0), 40.0)
    rad = ocp.prism_of_face(face, (0.0, 0.0, _SKIN_MM))
    ocp.write_named_step(
        path,
        [("speaker", enc), ("woofer_skin", rad)],
        unit=unit,
        quiet=True,
    )


_DOME_A_MM = 25.0
_DOME_SKIN_MM = _SKIN_MM


def c09_circle_skin_d50(path: str | Path, unit: str = "MM") -> None:
    """Circular flat skin d = 50 mm (a = 25 mm) centered on the c09 front face."""
    enc = _c09_enclosure_only()
    face = ocp.planar_face_circle((0.0, 0.0, 0.0), _DOME_A_MM)
    rad = ocp.prism_of_face(face, (0.0, 0.0, _SKIN_MM))
    ocp.write_named_step(
        path,
        [("speaker", enc), ("woofer_skin", rad)],
        unit=unit,
        quiet=True,
    )


def _spherical_cap_mm(a_mm: float, hd_mm: float):
    """Spherical cap on z >= 0, rim radius ``a_mm`` and height ``hd_mm`` (mm)."""
    r = (a_mm * a_mm + hd_mm * hd_mm) / (2.0 * hd_mm)
    cz = hd_mm - r
    sph = ocp.make_sphere(r, (0.0, 0.0, cz))
    return ocp.clip_z_ge(sph, 0.0)


def _dome_shell_mm(a_mm: float, hd_mm: float, *, thick_mm: float = _DOME_SKIN_MM):
    r = (a_mm * a_mm + hd_mm * hd_mm) / (2.0 * hd_mm)
    cz = hd_mm - r
    outer = ocp.clip_z_ge(ocp.make_sphere(r + thick_mm, (0.0, 0.0, cz)), 0.0)
    inner = ocp.clip_z_ge(ocp.make_sphere(r, (0.0, 0.0, cz)), 0.0)
    return ocp.cut(outer, inner)


def c09_dome(path: str | Path, unit: str = "MM", *, hd_mm: float = 10.0) -> None:
    """c09 box with a centered spherical-cap dome (a = 25 mm) and matching shell skin."""
    enc = _c09_enclosure_only()
    cap = _spherical_cap_mm(_DOME_A_MM, hd_mm)
    speaker = ocp.unify_same_domain(ocp.fuse(enc, cap))
    skin = _dome_shell_mm(_DOME_A_MM, hd_mm)
    ocp.write_named_step(
        path,
        [("speaker", speaker), ("dome_skin", skin)],
        unit=unit,
        quiet=True,
    )


def c09_dome_shallow(path: str | Path, unit: str = "MM") -> None:
    c09_dome(path, unit=unit, hd_mm=5.0)


def c09_dome_partial_skin(path: str | Path, unit: str = "MM") -> None:
    """Dome with a skin covering only part of the radiating spherical face."""
    enc = _c09_enclosure_only()
    cap = _spherical_cap_mm(_DOME_A_MM, 10.0)
    speaker = ocp.unify_same_domain(ocp.fuse(enc, cap))
    skin = _dome_shell_mm(_DOME_A_MM, 10.0)
    half_space = ocp.make_box(1.0e5, 1.0e5, 1.0e5, (0.0, -5.0e4, -1.0e4))
    skin = ocp.common(skin, half_space)
    ocp.write_named_step(
        path,
        [("speaker", speaker), ("dome_skin", skin)],
        unit=unit,
        quiet=True,
    )


def _cyl_boss_body_and_skin(*, skin_d_mm: float, skin_offset_mm: float, skin_thick_mm: float):
    r_mm = 0.5 * _CYL_BOSS_D_M * 1e3
    h_mm = _CYL_BOSS_L_M * 1e3
    w_y_mm = _BOSS_W_Y_MM
    w_z_mm = _BOSS_W_Z_MM
    x_in_mm = _cyl_boss_x_in_mm(r_mm, w_y_mm, tangent=False)
    x_out_mm = r_mm + _BOSS_T_MM
    dx_mm = x_out_mm - x_in_mm
    z_c = -0.5 * h_mm
    oz = z_c - 0.5 * w_z_mm
    main = ocp.make_cylinder(r_mm, h_mm, (0.0, 0.0, -h_mm), (0.0, 0.0, 1.0))
    boss = ocp.make_box(dx_mm, w_y_mm, w_z_mm, (x_in_mm, -0.5 * w_y_mm, oz))
    body = ocp.unify_same_domain(ocp.fuse(main, boss))
    skin_r_mm = 0.5 * skin_d_mm
    center = (x_out_mm + skin_offset_mm, 0.0, z_c)
    skin = ocp.make_cylinder(
        skin_r_mm,
        skin_thick_mm,
        center,
        (1.0, 0.0, 0.0),
    )
    return body, skin


def skin_offset_1mm(path: str | Path) -> None:
    body, skin = _cyl_boss_body_and_skin(
        skin_d_mm=_BOSS_SKIN_D_MM,
        skin_offset_mm=1.0,
        skin_thick_mm=_SKIN_MM,
    )
    ocp.write_named_step(
        path,
        [("enclosure", body), ("woofer_skin", skin)],
        unit="MM",
        quiet=True,
    )


def skin_oversized_90mm(path: str | Path) -> None:
    body, skin = _cyl_boss_body_and_skin(
        skin_d_mm=90.0,
        skin_offset_mm=0.0,
        skin_thick_mm=_SKIN_MM,
    )
    ocp.write_named_step(
        path,
        [("enclosure", body), ("woofer_skin", skin)],
        unit="MM",
        quiet=True,
    )


def skin_thick_1mm(path: str | Path) -> None:
    body, skin = _cyl_boss_body_and_skin(
        skin_d_mm=_BOSS_SKIN_D_MM,
        skin_offset_mm=0.0,
        skin_thick_mm=1.0,
    )
    ocp.write_named_step(
        path,
        [("enclosure", body), ("woofer_skin", skin)],
        unit="MM",
        quiet=True,
    )


def unused_extra_leaf(path: str | Path) -> None:
    d = _c09_defaults()
    enc = _c09_enclosure_mm(d["W"], d["H"], d["D"], d["x_c"], d["y_c"])
    rad = _c09_radiator_mm(d["rad_w"], d["rad_h"])
    spare = ocp.make_box(50.0, 50.0, 50.0, (500.0, 0.0, 0.0))
    ocp.write_named_step(
        path,
        [("speaker", enc), ("woofer_skin", rad), ("spare_bracket", spare)],
        unit="MM",
        quiet=True,
    )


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
    skin = ocp.make_cylinder(
        skin_r_mm,
        _SKIN_MM,
        (x_out_mm, 0.0, z_c),
        (1.0, 0.0, 0.0),
    )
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


_SPHERE_CAP_A_M = 0.10
_SPHERE_CAP_THETA0_RAD = math.radians(15.0)
_SPHERE_CAP_SKIN_MM = 0.1


def _xz(a_mm: float, th: float) -> tuple[float, float, float]:
    """Point on a sphere of radius ``a_mm`` at polar angle ``th`` (y = 0 meridian)."""
    return (a_mm * math.sin(th), 0.0, a_mm * math.cos(th))


def _sphere_cap_meridian_face(a_mm: float, th0: float, *, r0_mm: float, r1_mm: float):
    """Meridian face in the y = 0 plane for z-revolution (radii ``r0_mm``..``r1_mm``, θ ∈ [0, th0])."""
    p_n = _xz(r0_mm, 0.0)
    p_t = _xz(r0_mm, th0)
    p_s = _xz(r1_mm, 0.0)
    p_u = _xz(r1_mm, th0)
    pm_cap = _xz(r0_mm, 0.5 * th0)
    pm_upper = _xz(r1_mm, 0.5 * th0)
    edges = [
        ocp.make_edge_arc_3pt(p_n, pm_cap, p_t),
        ocp.make_edge_line(p_t, p_u),
        ocp.make_edge_arc_3pt(p_u, pm_upper, p_s),
        ocp.make_edge_line(p_s, p_n),
    ]
    wire = ocp.make_wire_from_edges(edges)
    return ocp.make_face_from_wire(wire)


def _sphere_cap_solid_mm(a_mm: float, th0: float):
    """Rigid sphere with cap/rest split at polar angle ``th0`` (z-clip fuse, no unify)."""
    sphere = ocp.make_sphere(a_mm, (0.0, 0.0, 0.0))
    z0 = a_mm * math.cos(th0)
    lower = ocp.clip_z_le(sphere, z0)
    upper = ocp.clip_z_ge(sphere, z0)
    return ocp.fuse(lower, upper)


def _sphere_cap_skin_mm(a_mm: float, th0: float, *, thick_mm: float = _SPHERE_CAP_SKIN_MM):
    face = _sphere_cap_meridian_face(a_mm, th0, r0_mm=a_mm, r1_mm=a_mm + thick_mm)
    return ocp.make_revol(face)


def sphere_cap(path: str | Path, unit: str = "MM") -> None:
    """Rigid sphere (a = 0.10 m, θ₀ = 15°) with a thin cap skin; radiator ``cap``, axis +z."""
    a_mm = _SPHERE_CAP_A_M * 1e3
    th0 = _SPHERE_CAP_THETA0_RAD
    body = _sphere_cap_solid_mm(a_mm, th0)
    skin = _sphere_cap_skin_mm(a_mm, th0)
    ocp.write_named_step(
        path,
        [("sphere", body), ("cap", skin)],
        unit=unit,
        quiet=True,
    )


NESTED_TRANSLATION_M = tuple(v * 1e-3 for v in _NESTED_TRANS_MM)