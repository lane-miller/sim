# Step 11b — STEP placement, radiators, build_geometry, C12(b)

Spec: v2 §1.1, §1.2, §1.4, §1.6, §6.1; v1 §1.4; amendments A1, A2, A7, A15. Builds on `step_io.read_step` (11a).
Split: **11b1a** (config, placement, solid parts, flat radiators, `build_geometry("step")`, tests), **11b1b** (C12(b) gate script, showcase), **11b2** (3-D radiators).

## Guardrails (every prompt)
- Run `date` at the start and the end.
- OCP only through `boxrad/geom/_ocp.py` (lazy imports). manifold3d only for the solid-part overlap check and the union of several solid parts (as on the parametric path).
- Reuse the existing parametric flat-radiator machinery (`poly2d`, triangulation, seating, clearance, pose/default x_axis, `Geometry` dataclasses). Do not duplicate it.
- Box, baffle and parametric behavior unchanged. The license guard still holds: no OCP on the box and parametric paths.
- Tests that need OCP use `importorskip("OCP")`. STEP files go to `tmp_path`.
- Relative checks are true relative tests (A15). Never change an expected value or tolerance to make a test pass.

## Config (v2 §6.1, revised: explicit part names)
```json
"geometry": "step",
"parts": [{"step": {
    "file": "speaker.step",                 // relative to the config file's directory
    "solid_parts": ["speaker", "platform"], // ≥ 1; each named for what it is
    "placement": {"position": [0,0,0], "normal": [0,0,1], "x_axis": [1,0,0]},  // optional, default identity
    "deflection_m": null                    // optional; default below
}}],
"radiators": [{"name": "woofer", "part": "woofer_skin", "axis": null, "motion": "axial"}]
```
- Exactly one `step` entry in `parts`, with no parametric entries (mixing is [L]).
- `Config.to_json` round-trips the raw fields.
- Leaves that are neither in `solid_parts` nor named by a radiator are ignored, with a warning listing them.
- **Nominal h** for tessellation and outline discretization (needed before `derive()`): h_nom = c/(f_max·ppw) from the numerics.
  - Default `deflection_m` = min(1e-4, h_nom/50).
  - Outline deflection = h_nom/100.
  - Record both in provenance.

## Placement (v2 §1.1)
$$x_{world}=R_p\,x_{cad,m}+t_p,\qquad R_p=[\hat x\;\hat y\;\hat z],$$
where ẑ is the normalized `normal` (image of CAD +z), x̂ is the Gram–Schmidt projection of `x_axis` (identical to the pose code, acs-lpm `_orthonormal_basis`), and ŷ = ẑ × x̂.
- If `normal` and `x_axis` are both signed unit axes, R_p must be an exact signed permutation (entries in {−1, 0, 1}). Build it with integer arithmetic so vertices permute exactly.
- Raise `ValueError` if |n̂ · x_axis| > 1 − 1e-9.
- Apply R_p to everything: solids, skins, outlines, poses.
- Store the 4×4 T_cad→world and its inverse in provenance.

## Solid parts
- Each part in `solid_parts` comes from `read_step` (closed, volume-gated). Collect all solid components across those parts.
- **Overlap check** (manifold3d, float64 meshes): for every pair of components, if
  $$V(A\cap B)>10^{-9}\min(V_A,V_B),$$
  raise `ValueError` naming both parts and giving the overlap volume ("solids interpenetrate; fuse them in CAD or separate them").
- Touching (zero intersection volume) and disjoint components are allowed.
- **Combined solid:** if there is more than one component, union them with the same helper the parametric path uses (`to_mesh64`); a single component is used as is. Touching face-to-face components restore exactly to one component.

## Flat radiators (11b1a; v1 §1.4 generalized)
For radiator i with `part` = skin leaf S:
1. **Contact faces.** For each OCP face of S, take its tessellation nodes (via `face_id`; nodes lie on the true surface). Compute the B-rep distance from each node to the union of the solid-part shapes (`BRepExtrema_DistShapeShape`, with each point as a vertex). A face is a contact face if every node's distance is ≤ 1e-6 m. Skin thickness is
   $$t=\max_{\text{nodes of }S} d.$$
2. **Error** if there is no contact face: "radiator part '<part>' does not touch any solid part".
3. **Flat test.** Every contact face is a plane (`BRepAdaptor_Surface.GetType() == GeomAbs_Plane`), and all are coplanar (normals parallel to 1e-9, offsets within 1e-9 m). 11b1a supports exactly **one** planar contact face; more than one raises `NotImplementedError` ("merge the skin's contact faces in CAD"). Non-planar contact → 11b2 (in 11b1a, raise `NotImplementedError`).
4. **Normal.** n̂ is the plane normal, oriented so that (skin centroid − contact-face centroid) · n̂ > 0.
5. **Outline.** The outer wire of the contact face plus its inner wires (holes), discretized with `GCPnts_QuasiUniformDeflection` at the outline deflection, and expressed in the 2-D radiator frame (pose x̂, ŷ, with the origin at the outline area centroid). From there it follows the **parametric flat-radiator path unchanged**: `poly2d` outline, triangulation, the seating check against the combined solid, and clearance.
6. **Pose.** Position = outline area centroid (world); normal = n̂; x_axis = the default rule (v2 §1.2) unless an `x_axis` field is added later ([L]).
7. **Warnings.** t > 0.5 mm or t > 0.1·h_nom ("thick radiator skin"). **Boss margin:** the minimum 2-D distance from the outline to the outer wire of the planar **solid** face that contains the outline; warn if < 2·h_nom.
8. **Radiator skins are never added to the solid.**

## `build_geometry(config)` for `"step"`
- Read the file once.
- Placement; solid parts with the overlap check and union; radiators.
- Return a `Geometry` whose `provenance` holds: builder `"step"`, file name, sha256, declared unit, unit method, T_cad→world, T_world→cad, deflection, outline deflection, per-part {n_solids, n_tri, occ_volume, mesh_volume}, reader warnings, ignored leaves.
- Write the provenance additively under `/meta/geometry` (same mechanism the parametric path uses). The dry-run report's geometry section gains: source step file, unit, and placement "exact permutation: yes/no".

## Tests `tests/test_step_geometry.py` (11b1a)
Fixtures: extend `boxrad/validation/step_fixtures.py` as needed, with every part named for what it is.
1. Config parse and `to_json` round trip; a relative `file` path resolves against the config directory.
2. Placement:
   - identity → world V == CAD V exactly (`np.array_equal`);
   - signed permutation (normal +y, x_axis −x) → exact permutation of coordinates (`np.array_equal` against the permuted CAD V), det R = +1;
   - general rotation → R_p V + t to 1e-15·L;
   - parallel normal/x_axis → `ValueError`.
3. Solid parts:
   - `speaker` box resting on `platform` slab (touching): accepted; the union is closed, 1 component, volume = sum to 1e-12 relative;
   - box sunk 5 mm into the slab → `ValueError`; the reported overlap volume = footprint × 5 mm to 1e-9 relative;
   - S6-like cylinder 30 mm above the slab → 2 components.
4. Flat radiators:
   - c09 skin: kind flat, outline area = rect area to 1e-12 relative, pose position (0, 0, 0) to 1e-12 m, n̂ = +z, t = 1e-4 m to 1e-9 relative, Σ triangle area = outline area to 1e-12 relative;
   - cyl_boss circle skin: n̂ = +x; outline area vs πr² within the inscribed-polygon bound for the outline deflection; boss margin = 15 mm within the outline deflection;
   - a skin offset 1 mm off the face → "does not touch" `ValueError`;
   - a 90 mm skin on the 80 mm boss → seating `ValueError`;
   - a 1 mm skin → thick-skin warning;
   - a missing part name → `KeyError` listing the leaves;
   - an unused leaf → ignored-leaf warning.
5. **Equivalence with parametric (C12(b) pre-check, no stepping).**
   - Write the c09 STEP fixture with **exactly** the box and radiator of `configs/showcase/s3p*.json` (read them from that config).
   - STEP Geometry vs s3p Geometry: sorted vertex sets equal to 1e-12 m; radiator triangle area equal to 1e-12 relative.
   - Fractions at the s3p h: α, β and radiator weights identical (`np.array_equal`); zero cut cells in both.
6. **Placement vs S4 (STEP C18, no stepping).** The same fixture with placement = S4's rotation and translation (taken from the S4 config) vs S4 parametric: vertices to 1e-12 m, radiator pose to 1e-12, β and radiator weights max abs diff ≤ 1e-12.
7. License: a STEP build in a fresh subprocess imports none of gmsh/shapely/trimesh/vtk. (Put this test in `test_license_guard.py`.)

## 11b1b — C12(b) gate and showcase
- **`showcase/step11b_c12b.py`** (one result file `showcase/out/c12b.json`, overwritten; prints progress; caffeinate started and stopped inside the script):
  - run the c09 STEP config and s3p (both resolve to cfl 0.99, no cut cells);
  - **gate:** z, power and directivity ≤ 1e-9 relative (expect bit-identical);
  - **report:** STEP vs legacy C9, expected to equal the C12a″ numbers (z ≈ 1.6e-7, power 3.3e-6, directivity 2.5e-5 dB).
- **`showcase/step11b_step_geometry.py`** (dry run only, seconds):
  - S5-like STEP: `speaker` + `platform` + `woofer_skin` + `tweeter_skin`;
  - S6-like STEP: `body` cylinder with `woofer_skin` firing down, 30 mm above `platform`;
  - print poses, S_exact vs analytic, t, boss margin, clearance, overlap results, the dry-run report;
  - compare cut-cell count and S_grid with the parametric S5/S6 (report);
  - one PNG via `boxrad.plot.geometry`, overwritten.

## 11b2 — 3-D radiators (later prompt)
- Non-planar contact → kind `mesh3d`.
- Radiating triangles = the **solid** faces that coincide with the skin's contact faces: B-rep distance of the solid-face nodes to the skin ≤ 1e-6 m for **all** nodes. A partially covered face → `ValueError` ("split the face along the radiator rim in CAD").
- Axis ê = config `axis`, else the rim-plane normal: fit a plane through the rim nodes (planarity residual ≤ 1e-6·size, else require `axis`), oriented to the skin side.
- Depth = max distance of the radiating vertices from the rim plane; warn if < 3h.
- Seating: triangle centroids ± ε n̂ (ε = h_nom/20) with the winding test.
- Pose position = rim-plane center.
- Fixture: a dome on a box (also used by C15). Test: Σ a_{r,c} = projected area πa² to 1e-12 relative after fractions.
