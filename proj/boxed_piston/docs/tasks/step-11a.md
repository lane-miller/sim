# Step 11a — STEP fixture writer and reader (cadquery-ocp)

Spec: `claude/boxrad-arbitrary-geometry-design-v2.md` §1.4, v1 §1.1–1.3; amendments A1–A14.
Scope: **write** OCP STEP fixtures and **read** STEP into welded, checked per-part triangle meshes in meters, **CAD frame**.
Out of scope (11b): placement, radiator classification/outline/seating/depth, `build_geometry("step")`, config schema, C12(b).

## Guardrails (every prompt)
- Only read/write code; don't run code, tests, or git commands.
- Run `date` at start and end; report both.
- No new dependencies. OCP comes from `cadquery-ocp-novtk` (`[cad]` extra). Never import `cadquery`, `gmsh`, `bempp.shapes`, `bempp_cl.api.shapes`, `shapely`, `trimesh` or `vtk`.
- **All `OCP` imports live in `boxrad/geom/_ocp.py`, inside functions** (lazy). No other module imports OCP at module level. `import boxrad` and the box/parametric paths must not put `OCP` in `sys.modules`.
- Reuse existing in-house helpers in `boxrad/geom/` (weld, mesh volume/area/normals). Do not reimplement them.
- A single part never goes through manifold3d (spec §0.1).
- Tests that need OCP start with `pytest.importorskip("OCP")`.
- STEP files in tests go to `tmp_path`. Showcase output goes to `showcase/out/step11a/` and is overwritten in place.

## 11a1 — OCP adapter and probe

### `boxrad/geom/_ocp.py`
Thin wrappers. OCP static methods use the `_s` suffix (`BRep_Tool.Triangulation_s`, `TopoDS.Face_s`, `BRepGProp.VolumeProperties_s`, `BRepBndLib.Add_s`, `XCAFDoc_DocumentTool.ShapeTool_s`, …).

| Function | Behavior |
|---|---|
| `new_doc()` | `TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))`; set the doc length unit to mm (`XCAFDoc_DocumentTool.SetLengthUnit_s(doc, 1.0, UnitsMethods_LengthUnit_Millimeter)` or `(doc, 0.001)`, whichever exists; guard with `hasattr`/try). |
| `write_named_step(path, parts, unit="MM")` | `parts`: list of `(name, shape)` or `(name, [children])` for one nested assembly level, where a child is `(name, shape, trsf_or_None)`. Shapes are in mm. Add to the XCAF shape tool, name labels with `TDataStd_Name.Set_s`. Set `Interface_Static.SetCVal_s("write.step.unit", unit)` (`"MM"` or `"INCH"`). `STEPCAFControl_Writer` with `SetNameMode(True)`, `Transfer(doc, STEPControl_AsIs)`, `Write(path)`; raise on a non-`IFSelect_RetDone` status. |
| `read_leaves(path)` | `STEPCAFControl_Reader`, `SetNameMode(True)`, `ReadFile`, `Transfer(doc)` into `new_doc()`. Walk the free shapes and flatten the assemblies. **Compose the locations** down the tree (`parent_loc * child_loc`). Return a list of `Leaf(instance_name, proto_name, shape_mm_located)`. Names are `""` if absent. |
| `file_length_unit(path)` | The declared unit string (`"mm"`, `"inch"`, `"m"`, …). First try `STEPControl_Reader.FileUnits(...)`. Fall back to a regex on the file's DATA section: `SI_UNIT(.MILLI.,.METRE.)`, `SI_UNIT($,.METRE.)`, `CONVERSION_BASED_UNIT('INCH'` and similar. Return which method was used. |
| `check_fix(shape)` | `BRepCheck_Analyzer(shape).IsValid()`. If invalid, run `ShapeFix_Shape` once and recheck. Return `(shape, fixed: bool)`. Raise `ValueError` if still invalid. |
| `count(shape, kind)` | `TopExp_Explorer` count for `"solid"`, `"shell"` or `"face"`. |
| `volume(shape)`, `area(shape)`, `bbox(shape)` | GProp volume and surface area; `Bnd_Box` with `BRepBndLib.Add_s(shape, box, False)` (no triangulation enlargement). |
| `tessellate(shape, defl_mm, ang_rad)` | `BRepMesh_IncrementalMesh(shape, defl_mm, False, ang_rad, True)`. For each face: `loc = TopLoc_Location()`, `tri = BRep_Tool.Triangulation_s(face, loc)` (raise if None), nodes `tri.Node(i).Transformed(loc.Transformation())` (1-based), triangles `tri.Triangle(i).Get()`. **Swap n2/n3 if `face.Orientation() == TopAbs_REVERSED`.** Return float64 `V (n,3)` in mm and int64 `F (m,3)`, **unwelded** (per-face node blocks), plus a per-triangle face index. |
| Shape builders (mm) | `make_box(dx, dy, dz, origin)`, `make_cylinder(r, h, origin, axis)`, `fuse(a, b)`, `translate(shape, v)`, `prism_of_face(face, vec)`, `planar_face_rect(...)`, `planar_face_circle(...)`, `remove_face_shell(solid, k)` (a sewn shell missing face k, for the open-shell fixture), `compound(shapes)`. |

### `showcase/step11a_ocp_probe.py`
Lane runs this first; it verifies the OCP 8.0 API surface. Plain script, no argparse, runs in seconds, prints PASS/FAIL per line, writes nothing outside a temp dir.
1. Print the versions: `cadquery-ocp-novtk` (`importlib.metadata`), OCCT (`Standard_Version` if available), Python.
2. Box 100×200×300 mm named `enclosure` → write mm → `read_leaves`: 1 leaf, name `enclosure`, bbox equals input to 1e-9 mm, volume 6e6 mm³ to 1e-9 relative.
3. Same box written as INCH → read: bbox and volume in mm identical to step 2 (1e-9 relative). Print `file_length_unit` for both files and the method used.
4. Nested assembly: subassembly `asm` with child `enclosure` translated by (10, 20, 30) mm → read: leaf bbox shifted by exactly that amount; print the instance and prototype names.
5. `tessellate` the box: 12 triangles; after `boxrad` weld, 8 vertices; every directed edge paired; divergence volume = 6e6 mm³ to 1e-12 relative.
6. `sys.modules` check: `import boxrad` alone does not import `OCP`.

### Tests: `tests/test_step_ocp.py`
Items 2–6 as assertions.

### Docs
Append to the cadquery-ocp-novtk entry in `docs/licenses.md`: "Re-verified 2026-11-28: 8.0.1.1.0 still latest on PyPI (uploaded 2026-10-05), Apache-2.0."

---

## 11a2 — Reader, checks, fixtures

### `boxrad/geom/step_io.py` (no top-level OCP import)
```
read_step(path, *, deflection_m, angular_deg=5.0) -> StepModel
StepModel: path, sha256, declared_unit, unit_method, scale_to_m (= 1e-3),
           bbox_m, parts: list[StepPart], warnings: list[str]
  .part(name) -> StepPart    # case-insensitive exact match after strip, on instance OR prototype name
StepPart: name, instance_name, proto_name, shape (located OCP shape, mm; kept for 11b),
          n_solids, n_shells, fixed, occ_volume_m3, occ_area_m2,
          V (float64, m, CAD frame, welded), F (int64), face_id (per triangle, OCP face index),
          mesh_volume_m3, n_tri, n_degenerate_dropped, deflection_m, closed_report (dict)
```
- **Names.** A leaf's match key set is {instance_name, proto_name}, stripped and lower-cased. `part(name)` raises `KeyError` on 0 or >1 matching leaves; the message lists every leaf as `instance/proto`.
- **Units.** OCCT converts the file to doc units (mm). `scale_to_m = 1e-3`; record the declared unit. The inch round-trip test is what verifies this.
- **Bounding-box sanity.** Over all leaves, in meters: max dimension in [1e-3, 10] m, else `ValueError` that prints the bbox and the declared unit.
- **Per leaf:**
  - `check_fix` (record `fixed`);
  - count solids and shells;
  - error if `n_solids == 0` ("part '<name>' has no solid; export it as a solid body");
  - `n_solids > 1` is allowed (disjoint-solid rule, spec §1.4) and is reported;
  - tessellate with `defl_mm = deflection_m / scale_to_m`;
  - scale to meters, then weld with the existing weld at tolerance $10^{-9}L_{bbox}$;
  - drop triangles with repeated indices, counted in `n_degenerate_dropped`.
- **Closed check** (in-house; replaces v1's manifold3d status; record as amendment A15):
  - every directed edge (a, b) occurs exactly once and (b, a) exactly once;
  - `closed_report = {n_boundary_edges, n_nonmanifold_edges, n_components}`;
  - mesh volume > 0.
  - On failure, `ValueError` naming the part and the counts.
- **Volume cross-check.** The tessellation is inscribed with sagitta ≤ δ, so the deficit scales with δ times the curved area, not with V. The v1 bound (1e-4 relative) fails for curved parts. For S1 (R = 0.1 m, δ = 0.1 mm) the deficit is ≈ (4/3)δ/R = 1.3e-3. Gate:
  $$|V_{mesh}-V_{occ}| \le \delta\,A_{occ} + 10^{-9}V_{occ}.$$
  Also report the relative error; a planar-only part should be at round-off (~1e-12).
- **Warnings** (not errors): `fixed` true; `n_solids > 1`; `n_degenerate_dropped > 0`.

### `boxrad/validation/step_fixtures.py` (uses `_ocp` builders; geometry in mm internally, arguments in meters)
| Fixture | Content | Purpose |
|---|---|---|
| `c09_box(path, unit)` | C9 box per `configs/c09_box.json` (box in z ∈ [−D, 0], box center offset per A8, radiator center at the origin) as `enclosure`, plus the config's radiator outline as a 0.1 mm skin prism on z = 0 named `radiator`. Dimensions are taken from arguments, defaulting to the config values. | C12(b) in 11b; the mm/inch pair |
| `nested(path)` | C9 enclosure as a translated component inside assembly `speaker` | Location composition, instance vs proto names |
| `ambiguous(path)`, (missing: use `c09_box` and ask for `woofer`) | Two leaves both named `enclosure` | Name errors |
| `open_shell(path)` | Box shell missing one face, named `enclosure` | No-solid / not-closed error |
| `box_on_slab(path)` | S5-like: box plus a disjoint slab as one part `enclosure` (a compound of 2 solids) | `n_solids = 2`, warning, closed with 2 components |
| `cyl_boss(path)` | S1-like cylinder d 0.20 × L 0.30 with a side boss (fused) and a circle skin on the boss face | Curved volume bound |
| `inch_box(path)` | `c09_box` with unit INCH | Units |

### Tests: `tests/test_step_io.py` (all `importorskip("OCP")`, `deflection_m = 1e-4`)
- mm vs inch `c09_box`: welded V identical to 1e-12 m; declared units `mm`/`inch`; enclosure volume = W·H·D to 1e-12 relative; radiator skin volume = area × 1e-4 m to 1e-9 relative.
- `nested`: bbox shifted by the translation exactly; `part("enclosure")` resolves by proto name; `part("speaker")` raises `KeyError` (assembly is not a leaf).
- `ambiguous` → `KeyError` listing both; missing name → `KeyError` listing all leaves.
- `open_shell` → `ValueError` (no solid).
- `box_on_slab`: `n_solids == 2`, `n_components == 2`, closed, warning present.
- `cyl_boss`: closed; the volume gate holds; the relative error exceeds 1e-4 (documents why the v1 bound was replaced).
- A bbox out of range (box scaled to 20 m) → `ValueError`.
- License: after `read_step`, `gmsh`, `shapely`, `trimesh`, `vtk` are absent from `sys.modules`; a parametric build in a fresh subprocess does not import `OCP`.

### Showcase: `showcase/step11a_step_read.py`
Writes all fixtures to `showcase/out/step11a/` (overwritten). Prints one table row per part: file, unit, leaf names, n_solids, n_tri, bbox (m) vs analytic, V_occ, V_mesh, ΔV vs bound, closed counts, warnings. Ends with a PASS/CHECK column. One PNG `showcase/out/step11a.png`: a 2×3 grid of 3-D mesh views (c09 mm, c09 inch overlaid, nested, box_on_slab, cyl_boss, cyl_boss close-up of the boss with the triangle edges).

### Optional real file
If Lane provides `tests/data/onshape_box.step` (a C9-like box plus radiator exported from Onshape): test that `read_step` finds both parts by name, that the enclosure is closed, and that the volume gate holds. Skip if the file is absent.
