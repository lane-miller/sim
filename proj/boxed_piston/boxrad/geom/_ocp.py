"""Open CASCADE (OCP) helpers for STEP I/O and meshing. All OCP imports are lazy."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

_F64 = np.float64
_I64 = np.int64

_CountKind = Literal["solid", "shell", "face"]


@dataclass(frozen=True)
class Leaf:
    instance_name: str
    proto_name: str
    shape_mm_located: Any


def _label_name(label) -> str:
    from OCP.TDataStd import TDataStd_Name

    attr = TDataStd_Name()
    if label.IsNull():
        return ""
    if not label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return ""
    ext = attr.Get()
    try:
        return ext.ToExtString()
    except Exception:
        return str(ext)


def _topods_cast(name: str, shape):
    from OCP.TopoDS import TopoDS

    cast = getattr(TopoDS, name + "_s", None) or getattr(TopoDS, name)
    return cast(shape)


def _ifselect_done(status) -> None:
    from OCP.IFSelect import IFSelect_ReturnStatus

    if status != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise RuntimeError(f"Open CASCADE operation failed: {status}")


def _step_as_is():
    from OCP.STEPControl import STEPControl_StepModelType

    return STEPControl_StepModelType.STEPControl_AsIs


def new_doc():
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    set_len = XCAFDoc_DocumentTool.SetLengthUnit_s
    _try_set_mm(doc, set_len)
    return doc


def _try_set_mm(doc, set_len) -> None:
    from OCP.UnitsMethods import UnitsMethods_LengthUnit_Millimeter

    try:
        set_len(doc, 1.0, UnitsMethods_LengthUnit_Millimeter)
        return
    except (TypeError, AttributeError):
        pass
    try:
        set_len(doc, 0.001, UnitsMethods_LengthUnit_Millimeter)
        return
    except (TypeError, AttributeError):
        pass
    try:
        set_len(doc, 0.001)
    except (TypeError, AttributeError):
        pass


def _shape_tool(doc):
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    return XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())


def write_named_step(
    path: str | Path,
    parts,
    *,
    unit: str = "MM",
    quiet: bool = False,
) -> None:
    import os
    import sys

    from OCP.Interface import Interface_Static
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_Controller
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TopLoc import TopLoc_Location
    from OCP.gp import gp_Trsf

    path = Path(path)

    def _write() -> None:
        STEPControl_Controller.Init_s()
        Interface_Static.SetCVal_s("write.step.unit", unit)
        if Interface_Static.CVal_s("write.step.unit") != unit:
            raise RuntimeError(
                f"write.step.unit not set (requested {unit!r}, "
                f"got {Interface_Static.CVal_s('write.step.unit')!r})"
            )

        doc = new_doc()
        shape_tool = _shape_tool(doc)
        ext = TCollection_ExtendedString

        def _add_leaf(name: str, shape) -> None:
            lbl = shape_tool.AddShape(shape, False)
            TDataStd_Name.Set_s(lbl, ext(name))

        def _add_assembly(name: str, children) -> None:
            asm_lbl = shape_tool.NewShape()
            TDataStd_Name.Set_s(asm_lbl, ext(name))
            for child_name, child_shape, trsf in children:
                proto = shape_tool.AddShape(child_shape, False)
                TDataStd_Name.Set_s(proto, ext(child_name))
                loc_trsf = gp_Trsf() if trsf is None else trsf
                comp = shape_tool.AddComponent(
                    asm_lbl, proto, TopLoc_Location(loc_trsf)
                )
                TDataStd_Name.Set_s(comp, ext(child_name))
            shape_tool.UpdateAssemblies()

        for name, payload in parts:
            if isinstance(payload, list):
                _add_assembly(name, payload)
            else:
                _add_leaf(name, payload)

        writer = STEPCAFControl_Writer()
        writer.SetNameMode(True)
        _ifselect_done(writer.Transfer(doc, _step_as_is()))
        _ifselect_done(writer.Write(str(path)))

    if not quiet:
        _write()
        return

    sys.stdout.flush()
    sys.stderr.flush()
    fd_out = os.dup(1)
    fd_err = os.dup(2)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            _write()
    finally:
        try:
            import ctypes

            ctypes.CDLL(None).fflush(None)
        except Exception:
            pass
        os.dup2(fd_out, 1)
        os.dup2(fd_err, 2)
        os.close(fd_out)
        os.close(fd_err)


def _child_labels(parent_label):
    from OCP.TDF import TDF_ChildIterator

    it = TDF_ChildIterator(parent_label, False)
    while it.More():
        yield it.Value()
        it.Next()


def _referred_prototype_tags(st) -> set[int]:
    from OCP.TDF import TDF_Label
    from OCP.XCAFDoc import XCAFDoc_ShapeTool

    is_asm = XCAFDoc_ShapeTool.IsAssembly_s
    is_comp = XCAFDoc_ShapeTool.IsComponent_s
    is_ref = XCAFDoc_ShapeTool.IsReference_s
    get_referred = XCAFDoc_ShapeTool.GetReferredShape_s

    tags: set[int] = set()
    stack = list(_child_labels(st.BaseLabel()))
    while stack:
        lbl = stack.pop()
        for child in _child_labels(lbl):
            stack.append(child)
        if not is_asm(lbl):
            continue
        for child in _child_labels(lbl):
            if not (is_comp(child) or is_ref(child)):
                continue
            ref = TDF_Label()
            if get_referred(child, ref):
                tags.add(ref.Tag())
    return tags


def _located_shape(shape, loc) -> Any:
    if loc.IsIdentity():
        return shape
    return shape.Moved(loc)


def _walk_assembly_leaves(st, asm_label, loc_parent, out: list[Leaf]) -> None:
    from OCP.TDF import TDF_Label
    from OCP.XCAFDoc import XCAFDoc_ShapeTool

    is_asm = XCAFDoc_ShapeTool.IsAssembly_s
    is_comp = XCAFDoc_ShapeTool.IsComponent_s
    is_ref = XCAFDoc_ShapeTool.IsReference_s
    get_referred = XCAFDoc_ShapeTool.GetReferredShape_s
    get_loc = XCAFDoc_ShapeTool.GetLocation_s
    get_shape = XCAFDoc_ShapeTool.GetShape_s

    for child in _child_labels(asm_label):
        if not (is_comp(child) or is_ref(child)):
            continue
        ref = TDF_Label()
        if not get_referred(child, ref):
            continue
        loc_comp = get_loc(child)
        loc_total = loc_parent.Multiplied(loc_comp)
        inst = _label_name(child)
        proto = _label_name(ref)
        if is_asm(ref):
            _walk_assembly_leaves(st, ref, loc_total, out)
        else:
            shp = get_shape(ref)
            out.append(Leaf(inst, proto, _located_shape(shp, loc_total)))


def read_leaves(path: str | Path) -> list[Leaf]:
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFDoc import XCAFDoc_ShapeTool

    is_asm = XCAFDoc_ShapeTool.IsAssembly_s
    get_shape = XCAFDoc_ShapeTool.GetShape_s

    path = Path(path)
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    _ifselect_done(reader.ReadFile(str(path)))
    doc = new_doc()
    reader.Transfer(doc)
    st = _shape_tool(doc)
    referred = _referred_prototype_tags(st)
    leaves: list[Leaf] = []
    id_loc = TopLoc_Location()
    for top in _child_labels(st.BaseLabel()):
        if top.Tag() in referred:
            continue
        if is_asm(top):
            _walk_assembly_leaves(st, top, id_loc, out=leaves)
        else:
            name = _label_name(top)
            shp = get_shape(top)
            leaves.append(Leaf(name, name, _located_shape(shp, id_loc)))
    return leaves


_SI_METRE_PREFIX_UNIT: dict[str, str] = {
    "MILLI": "mm",
    "CENTI": "cm",
    "DECI": "dm",
    "KILO": "km",
    "METRE": "m",
}


def _step_data_section(text: str) -> str:
    idx = text.find("DATA;")
    if idx < 0:
        return text
    end = text.find("ENDSEC;", idx)
    if end > idx:
        return text[idx:end]
    return text[idx:]


def _normalize_length_unit(name: str) -> str:
    n = name.strip().lower()
    if n in ("millimetre", "millimeter", "mm"):
        return "mm"
    if n in ("inch", "in"):
        return "inch"
    if n in ("metre", "meter", "m"):
        return "m"
    return n


def _length_unit_from_step_regex(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    data = _step_data_section(text)

    conv_inline = re.search(
        r"CONVERSION_BASED_UNIT\s*\(\s*'([^']+)'\s*,",
        data,
        re.I,
    )
    if conv_inline:
        tail = data[conv_inline.start() : conv_inline.start() + 160]
        if "LENGTH_UNIT" in tail.upper():
            return conv_inline.group(1).lower()

    for ent in re.finditer(r"#\d+\s*=\s*CONVERSION_BASED_UNIT[^;]+;", data, re.I):
        block = ent.group(0)
        name_m = re.search(
            r"CONVERSION_BASED_UNIT\s*\(\s*'([^']+)'\s*,",
            block,
            re.I,
        )
        if not name_m:
            continue
        has_length = "LENGTH_UNIT" in block.upper()
        if not has_length:
            ref_m = re.search(r",\s*#(\d+)\s*\)\s*;", block)
            if ref_m:
                rid = ref_m.group(1)
                has_length = bool(
                    re.search(rf"#{rid}\s*=\s*LENGTH_UNIT\b", data, re.I)
                )
        if has_length:
            return name_m.group(1).lower()

    si_m = re.search(
        r"SI_UNIT\s*\(\s*(?:\.(\w+)\.|\$\s*)\s*,\s*\.METRE\.\s*\)",
        data,
        re.I,
    )
    if si_m:
        pref = (si_m.group(1) or "").upper()
        if pref in _SI_METRE_PREFIX_UNIT:
            return _SI_METRE_PREFIX_UNIT[pref]
        if not pref:
            return "m"

    return ""


def file_length_unit(path: str | Path) -> tuple[str, str]:
    path = Path(path)
    try:
        from OCP.IFSelect import IFSelect_ReturnStatus
        from OCP.STEPControl import STEPControl_Reader
        from OCP.collections import Sequence_TCollection_AsciiString

        reader = STEPControl_Reader()
        status = reader.ReadFile(str(path))
        if status == IFSelect_ReturnStatus.IFSelect_RetDone:
            len_names = Sequence_TCollection_AsciiString()
            ang_names = Sequence_TCollection_AsciiString()
            solid_names = Sequence_TCollection_AsciiString()
            reader.FileUnits(len_names, ang_names, solid_names)
            if len_names.Size() > 0:
                raw = len_names.Value(1).ToCString()
                return _normalize_length_unit(raw), "FileUnits"
    except ImportError:
        pass
    except Exception:
        pass

    return _length_unit_from_step_regex(path), "regex"


def check_fix(shape) -> tuple[Any, bool]:
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeFix import ShapeFix_Shape

    ana = BRepCheck_Analyzer(shape)
    if ana.IsValid():
        return shape, False
    fixer = ShapeFix_Shape(shape)
    fixer.Perform()
    fixed = fixer.Shape()
    ana2 = BRepCheck_Analyzer(fixed)
    if not ana2.IsValid():
        raise ValueError("shape remains invalid after ShapeFix_Shape")
    return fixed, True


def count(shape, kind: _CountKind) -> int:
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    kinds = {
        "solid": TopAbs_SOLID,
        "shell": TopAbs_SHELL,
        "face": TopAbs_FACE,
    }
    if kind not in kinds:
        raise ValueError(f"unknown kind {kind!r}")
    exp = TopExp_Explorer(shape, kinds[kind])
    n = 0
    while exp.More():
        n += 1
        exp.Next()
    return n


def volume(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return float(props.Mass())


def area(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, props)
    return float(props.Mass())


def bbox(shape) -> tuple[float, float, float, float, float, float]:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    add_optimal = getattr(BRepBndLib, "AddOptimal_s", None)
    if add_optimal is not None:
        add_optimal(shape, box, False, False)
        tighten_by_gap = False
    else:
        BRepBndLib.Add_s(shape, box, False)
        tighten_by_gap = True

    try:
        xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    except Exception:
        pmin = box.CornerMin()
        pmax = box.CornerMax()
        xmin = float(pmin.X())
        ymin = float(pmin.Y())
        zmin = float(pmin.Z())
        xmax = float(pmax.X())
        ymax = float(pmax.Y())
        zmax = float(pmax.Z())

    if tighten_by_gap:
        gap = float(box.GetGap())
        xmin += gap
        ymin += gap
        zmin += gap
        xmax -= gap
        ymax -= gap
        zmax -= gap

    return (xmin, ymin, zmin, xmax, ymax, zmax)


def tessellate(
    shape,
    defl_mm: float,
    ang_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location

    BRepMesh_IncrementalMesh(shape, defl_mm, False, ang_rad, True)

    verts: list[list[float]] = []
    faces: list[list[int]] = []
    face_ids: list[int] = []

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    face_index = 0
    while exp.More():
        face = _topods_cast("Face", exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            raise ValueError("face has no triangulation after BRepMesh_IncrementalMesh")
        trsf = loc.Transformation()
        base = len(verts)
        for i in range(1, tri.NbNodes() + 1):
            pnt = tri.Node(i)
            if not loc.IsIdentity():
                pnt = pnt.Transformed(trsf)
            verts.append([float(pnt.X()), float(pnt.Y()), float(pnt.Z())])
        rev = face.Orientation() == TopAbs_REVERSED
        for i in range(1, tri.NbTriangles() + 1):
            n1, n2, n3 = tri.Triangle(i).Get()
            if rev:
                n2, n3 = n3, n2
            faces.append([base + n1 - 1, base + n2 - 1, base + n3 - 1])
            face_ids.append(face_index)
        face_index += 1
        exp.Next()

    return (
        np.asarray(verts, dtype=_F64),
        np.asarray(faces, dtype=_I64),
        np.asarray(face_ids, dtype=_I64),
    )


def make_box(
    dx: float,
    dy: float,
    dz: float,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt

    ox, oy, oz = origin
    p0 = gp_Pnt(ox, oy, oz)
    p1 = gp_Pnt(ox + dx, oy + dy, oz + dz)
    return BRepPrimAPI_MakeBox(p0, p1).Shape()


def make_cylinder(
    r: float,
    h: float,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    ox, oy, oz = origin
    ax, ay, az = axis
    return BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(ox, oy, oz), gp_Dir(ax, ay, az)),
        r,
        h,
    ).Shape()


def fuse(a, b):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse

    return BRepAlgoAPI_Fuse(a, b).Shape()


def cut(a, b):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut

    return BRepAlgoAPI_Cut(a, b).Shape()


def common(a, b):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common

    return BRepAlgoAPI_Common(a, b).Shape()


def make_sphere(
    r: float,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere
    from OCP.gp import gp_Pnt

    cx, cy, cz = center
    return BRepPrimAPI_MakeSphere(gp_Pnt(float(cx), float(cy), float(cz)), float(r)).Shape()


def clip_z_ge(shape, z0: float, *, extent: float = 1e5):
    """Keep the portion of ``shape`` with z >= ``z0`` (mm)."""
    slab = make_box(extent, extent, extent, (-0.5 * extent, -0.5 * extent, float(z0)))
    return common(shape, slab)


def clip_z_le(shape, z0: float, *, extent: float = 1e5):
    """Keep the portion of ``shape`` with z <= ``z0`` (mm)."""
    z0 = float(z0)
    slab = make_box(
        extent,
        extent,
        extent + z0,
        (-0.5 * extent, -0.5 * extent, -extent),
    )
    return common(shape, slab)


def unify_same_domain(shape):
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

    up = ShapeUpgrade_UnifySameDomain(shape, True, True, True)
    up.Build()
    return up.Shape()


def translate(shape, v: tuple[float, float, float]):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf, gp_Vec

    trsf = gp_Trsf()
    trsf.SetTranslation(gp_Vec(v[0], v[1], v[2]))
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def make_translation(v: tuple[float, float, float]):
    from OCP.gp import gp_Trsf, gp_Vec

    trsf = gp_Trsf()
    trsf.SetTranslation(gp_Vec(v[0], v[1], v[2]))
    return trsf


def prism_of_face(face, vec: tuple[float, float, float]):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec

    return BRepPrimAPI_MakePrism(face, gp_Vec(vec[0], vec[1], vec[2])).Shape()


def make_prism_polygon_xy(
    ring_mm: list[tuple[float, float]],
    height_mm: float,
    z0: float = 0.0,
):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Pnt

    poly = BRepBuilderAPI_MakePolygon()
    for x, y in ring_mm:
        poly.Add(gp_Pnt(float(x), float(y), float(z0)))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    return prism_of_face(face, (0.0, 0.0, float(height_mm)))


def planar_face_rect(
    origin: tuple[float, float, float],
    dx: float,
    dy: float,
):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Pnt

    ox, oy, oz = origin
    poly = BRepBuilderAPI_MakePolygon()
    poly.Add(gp_Pnt(ox, oy, oz))
    poly.Add(gp_Pnt(ox + dx, oy, oz))
    poly.Add(gp_Pnt(ox + dx, oy + dy, oz))
    poly.Add(gp_Pnt(ox, oy + dy, oz))
    poly.Close()
    return BRepBuilderAPI_MakeFace(poly.Wire()).Face()


def planar_face_circle(
    center: tuple[float, float, float],
    radius: float,
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0),
):
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt

    cx, cy, cz = center
    nx, ny, nz = normal
    circ = gp_Circ(
        gp_Ax2(gp_Pnt(cx, cy, cz), gp_Dir(nx, ny, nz)),
        radius,
    )
    edge = BRepBuilderAPI_MakeEdge(circ).Edge()
    wire = BRepBuilderAPI_MakeWire(edge).Wire()
    return BRepBuilderAPI_MakeFace(wire).Face()


def remove_face_shell(solid, k: int):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    faces = []
    exp = TopExp_Explorer(solid, TopAbs_FACE)
    while exp.More():
        faces.append(exp.Current())
        exp.Next()
    if k < 0 or k >= len(faces):
        raise IndexError(f"face index {k} out of range (n_faces={len(faces)})")
    sewer = BRepBuilderAPI_Sewing()
    for i, face in enumerate(faces):
        if i != k:
            sewer.Add(face)
    sewer.Perform()
    return sewer.SewedShape()


def iter_solids(shape):
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        yield _topods_cast("Solid", exp.Current())
        exp.Next()


def iterate_faces(shape):
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        yield _topods_cast("Face", exp.Current())
        exp.Next()


def solid_compound(shapes):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    if not shapes:
        raise ValueError("solid_compound requires at least one shape")
    if len(shapes) == 1:
        return shapes[0]
    builder = BRep_Builder()
    comp = TopoDS_Compound()
    builder.MakeCompound(comp)
    for shp in shapes:
        builder.Add(comp, shp)
    return comp


def point_vertex_mm(x: float, y: float, z: float):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.gp import gp_Pnt

    return BRepBuilderAPI_MakeVertex(gp_Pnt(x, y, z)).Vertex()


def distance_point_shape(shape_mm, point_mm) -> float:
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    px, py, pz = point_mm
    vtx = point_vertex_mm(px, py, pz)
    dist = BRepExtrema_DistShapeShape(vtx, shape_mm)
    dist.Perform()
    if not dist.IsDone():
        raise RuntimeError("BRepExtrema_DistShapeShape failed")
    return float(dist.Value()) * 1e-3


def face_surface_kind(face):
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    return BRepAdaptor_Surface(face).GetType()


def discretize_wire_points(wire, deflection_mm: float) -> list[tuple[float, float, float]]:
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection
    from OCP.GeomAbs import GeomAbs_Line, GeomAbs_Shape
    from OCP.gp import gp_Pnt

    def _append_pnt(p: gp_Pnt) -> None:
        pts.append((float(p.X()), float(p.Y()), float(p.Z())))

    pts: list[tuple[float, float, float]] = []
    explorer = BRepTools_WireExplorer(wire)
    first_edge = True
    while explorer.More():
        edge = explorer.Current()
        curve = BRepAdaptor_Curve(edge)
        if curve.GetType() == GeomAbs_Line:
            _append_pnt(BRep_Tool.Pnt_s(explorer.CurrentVertex()))
        else:
            dis = GCPnts_QuasiUniformDeflection(
                curve,
                deflection_mm,
                GeomAbs_Shape.GeomAbs_C1,
            )
            if not dis.IsDone():
                raise RuntimeError("wire deflection discretization failed")
            for i in range(1, dis.NbPoints() + 1):
                if not first_edge and i == 1:
                    continue
                _append_pnt(dis.Value(i))
        first_edge = False
        explorer.Next()
    return pts


def transform_shape(shape, R_m: np.ndarray, t_m: np.ndarray):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf

    R = np.asarray(R_m, dtype=_F64).reshape(3, 3)
    t = np.asarray(t_m, dtype=_F64).reshape(3) * 1e3
    trsf = gp_Trsf()
    trsf.SetValues(
        float(R[0, 0]),
        float(R[0, 1]),
        float(R[0, 2]),
        float(t[0]),
        float(R[1, 0]),
        float(R[1, 1]),
        float(R[1, 2]),
        float(t[1]),
        float(R[2, 0]),
        float(R[2, 1]),
        float(R[2, 2]),
        float(t[2]),
    )
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def compound(shapes):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    builder = BRep_Builder()
    comp = TopoDS_Compound()
    builder.MakeCompound(comp)
    for shp in shapes:
        builder.Add(comp, shp)
    return comp


def make_edge_line(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.gp import gp_Pnt

    return BRepBuilderAPI_MakeEdge(
        gp_Pnt(p0[0], p0[1], p0[2]),
        gp_Pnt(p1[0], p1[1], p1[2]),
    ).Edge()


def make_edge_arc_3pt(
    p0: tuple[float, float, float],
    pm: tuple[float, float, float],
    p1: tuple[float, float, float],
):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.gp import gp_Pnt

    arc = GC_MakeArcOfCircle(
        gp_Pnt(p0[0], p0[1], p0[2]),
        gp_Pnt(pm[0], pm[1], pm[2]),
        gp_Pnt(p1[0], p1[1], p1[2]),
    )
    return BRepBuilderAPI_MakeEdge(arc.Value()).Edge()


def make_wire_from_edges(edges):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire

    mk = BRepBuilderAPI_MakeWire()
    for ed in edges:
        mk.Add(ed)
    return mk.Wire()


def make_face_from_wire(wire):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace

    return BRepBuilderAPI_MakeFace(wire).Face()


def make_revol(
    face,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    angle_rad: float | None = None,
):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt

    if angle_rad is None:
        angle_rad = 2.0 * math.pi
    ax = gp_Ax1(
        gp_Pnt(origin[0], origin[1], origin[2]),
        gp_Dir(axis[0], axis[1], axis[2]),
    )
    return BRepPrimAPI_MakeRevol(face, ax, float(angle_rad)).Shape()