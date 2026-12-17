# boxrad 0.3 — design specification

**Status:** consolidated 2026-12-09 (step 14b). Branch `boxrad-v0.3`, version 0.3.0.
**Supersedes:** `boxrad-arbitrary-geometry-design.md` (v1), `boxrad-arbitrary-geometry-design-v2.md` (v2), and amendments A1–A22 (`boxrad-v2-amendments*.md`). Bracketed tags such as [A12] point to the amendment that set a rule; they are for traceability only, and this document is authoritative.
**Companion docs:** `docs/validation.md` (gate numbers), `docs/user_guide.md`, `docs/acs_lpm.md`, `docs/licenses.md`, `docs/brief.md`.

---

## 0. Scope

boxrad computes exterior radiation from **one rigid body** with **N radiators**, optionally next to **rigid infinite planes**, by 3-D FDTD with cut cells. There are no interior acoustics, ports or cavity coupling.

- **Body:** a parametric union (it may have disjoint parts) or one or more closed STEP solids.
- **Radiators:** flat at any orientation, or 3-D (domes, cones) from STEP.
- **Planes:** axis-aligned rigid planes, at most one per axis (floor, wall, floor + wall, corner). Any combination with any geometry is allowed.
- **Box files keep the v0.2 contract exactly.**

**Primary use cases.** These are informational: they shape the fixtures and gates but do not limit scope.
1. A product on or near infinite rigid planes (on a floor, near a wall or corner).
2. A product on a finite rigid platform (pedestal, stand or tabletop; a finite slab, possibly off-center), in free field, including down-firing drivers a few cm above the platform. Legs and supports are acoustically irrelevant and are usually not modeled.

**Rules.**
- **Feature creep:** every feature is **[E]** (v0.3) or **[L]** (later). [L] items must be addable without a schema break.
- **Dependencies:** anything that can realistically be written in-house to ≥ 85% of the needed effect is written in-house.
- **Conventions:** SI units, $e^{+j\omega t}$, float64 geometry end to end.

### 0.1 Decision log

| # | Decision | Outcome |
|---|---|---|
| 1a | Grid frame | World frame; grid axes = world axes. Radiators are cut-cell wall patches with prescribed velocity. |
| 1b | Environment | Rigid infinite planes as domain edges, ≤ 1 per axis. Finite baffles and platforms are ordinary geometry. |
| 1c | Multi-radiator | One run per driven radiator, others rigid; **one file per run** [A10]. Mutual pressures recorded, flagged unvalidated. |
| 1d | 3-D radiators | Included (STEP). Axial rigid-body motion by default; uniform-normal is a hidden validation option. S_eff = projected area. |
| 1e | Front-ends | `box`, `baffle`, `parametric`, `step`. `geometry` is a string tag. One source type per model. |
| 1f | Small cells | Floor on cut cells only; merge [L]. `cfl_safety` 0.7 automatically on cut-cell grids [A5, A12]. |
| 1g | Dependencies | No shapely, trimesh or vtk. manifold3d for unions, holed-outline triangulation and STEP overlap checks; cadquery-ocp-novtk for STEP only. Fractions engine has no manifold3d [A1]. |
| 1h | Showcases | Every step ships a realistic showcase with printed checks (§11). |
| 1j | Baffle tag | `"baffle"` keeps legacy baffle mode; no extra radiators or planes. |
| 1k | Clearance | Ray-cast clearance per radiator; warn below 5h. |
| 1l | z gate | FDTD vs reference: $e_z\le2\%$ at a single h (§9.1) [A18]. |
| 1m | BEM | Validation only: in-house mesher + bempp-cl dense Burton–Miller; drives one radiator [A18, A22]. |

---

## 1. Licensing

Allowed: MIT/BSD/Apache, or LGPL used as an unmodified, dynamically loaded library. Forbidden: GPL (also indirectly: gmsh, pymeshlab, CGAL-based tools), non-commercial or academic licenses (Shewchuk Triangle, meshpy, TetGen), anything paid. Current versions and licenses live in `docs/licenses.md` and are re-verified at each release.

| Package | Role | License | Extra |
|---|---|---|---|
| numpy, scipy, numba, h5py, matplotlib | Base | BSD-type (matplotlib: PSF-based) | base |
| manifold3d | Unions, holed-outline triangulation, STEP pairwise overlap | Apache-2.0 | `[geom]` |
| cadquery-ocp-novtk 8.0.1.1.0 | STEP read and write, tessellation (OCP used directly, no CadQuery) | Apache-2.0 bindings; OCCT 8.0.1 LGPL-2.1 + Open CASCADE Exception 1.0 (NOTICE) | `[cad]` = `[geom]` + OCP |
| bempp-cl 0.4.2 | BEM reference, validation only | MIT | `[bem]` |

- The VTK build of OCP is avoided (it pins vtk). The OCP wheel's bundled image and font libraries are permissive or used under their non-GPL option.
- **Considered, not used:** shapely, trimesh, vtk, CadQuery.
- **Never:** `bempp.shapes` / `bempp_cl.api.shapes` (gmsh), `triangle`, `meshpy`, `gmsh`, TetGen, pymeshlab.

**License guard** (`tests/test_license_guard.py`):
- No `.py` file under `proj/boxed_piston` (except the guard) mentions `gmsh`, `bempp.shapes` or `bempp_cl.api.shapes`. Scope is `proj/boxed_piston` only; gmsh stays allowed elsewhere in `sim` [A11].
- At runtime: `gmsh` not in `sys.modules` after importing boxrad and `bem_ref`; shapely, trimesh and vtk never imported; `OCP` absent on box and parametric paths; manifold3d absent on the box path.
- OCP-absent checks run in a **fresh subprocess**; in-process checks depend on test order [A15].

### 1.1 In-house replacements (`boxrad/geom/`, numpy/numba)

| Need | Implementation | Notes |
|---|---|---|
| Polygon area, centroid, holes | `poly2d`: signed shoelace, orientation normalization, outer + holes | Exact |
| Polygon ∩ grid square | `poly2d.clip_rect`: Sutherland–Hodgman against a convex square, holes subtracted | Exact |
| Point in polygon | Winding number | Exact |
| Arc outlines | Analytic sampling with chord sagitta ≤ tol | Area error reported vs analytic |
| Outline triangulation | Convex fan; `manifold3d.triangulate` for holed or nonconvex | — |
| Vertex weld | Hash grid at 1e-9·L_bbox | — |
| Inside test | Generalized winding number (Van Oosterom–Strackee, Ω = 2·atan2, unnormalized vectors) | `Result.inside()`, seating |
| Ray casting | Möller–Trumbore | Clearance |
| Closed check | Every directed edge (a, b) once and its reverse once; volume > 0 [A15] | Replaces manifold3d status |
| Volume, areas, normals | Divergence theorem, triangle areas | — |
| BEM surface mesh | `post/bem_mesher.py`, patch Delaunay mesher (§8) | Replaces subdivision for BEM |

A single part never goes through manifold3d; unions use `Manifold.to_mesh64()`. Analytic primitives are outward and consistent by construction; this is asserted, never repaired.

---

## 2. Frames, poses and geometry ingest

### 2.1 World frame
Right-handed, meters, ground-aligned. **Grid axes = world axes.**
- **Box and baffle:** world ≡ v0.2 local frame: origin = radiator-0 center, +z outward, box in $z\in[-D,0]$. Nothing moves.
- **Parametric:** as written in the config.
- **STEP:** $x_{\text{world}}=R_p\,x_{\text{cad}}+t_p$, with $x_{\text{cad}}$ already in meters (§2.5). R_p uses the pose basis of §2.2 with `placement: {position, normal, x_axis}` (default identity; `normal` is the image of CAD +z). R_p is an exact integer signed permutation when `normal` and `x_axis` are signed axes, so axis-aligned faces land exactly on grid planes. Other rotations are allowed; the dry run reports the extra cut cells.

### 2.2 Radiator pose
Each radiator stores position t, normal n̂ (outward motion axis ê) and x_axis a, all in world coordinates. The basis matches acs-lpm `_orthonormal_basis`:

$$
\hat z=\frac{\hat n}{|\hat n|},\qquad
\hat x=\frac{a-(a\cdot\hat z)\hat z}{\big|a-(a\cdot\hat z)\hat z\big|},\qquad
\hat y=\hat z\times\hat x,\qquad
R=[\hat x\;\hat y\;\hat z],\qquad
p_{\text{loc}}=R^{\mathsf T}(p_{\text{world}}-t).
$$

- **Position:** flat radiators use the outline **area** centroid; 3-D radiators use the rim-plane center.
- **Default x_axis:** world x projected onto the radiator plane; world y if $|\hat n\cdot\hat x_w|>0.9$.
- **STEP:** the default is applied in the CAD frame and then rotated, $a=R_p\,a_{\text{default}}(\hat n_{\text{cad}})$, so radiator frames move rigidly with the product [A16]. This affects only the legacy local frame, not the physics.

### 2.3 Directivity frame and phase
Directivity is computed in the world frame, referenced to the world origin. The local (legacy) view re-phases to radiator i's center and rotates into its frame:

$$
D_{\text{loc}}(\hat r_{\text{loc}})=D_{\text{world}}(R\hat r_{\text{loc}})\;e^{-jk\,(R\hat r_{\text{loc}})\cdot t}.
$$

For box files t = 0 and R = I, so output is identical to v0.2.
- `field`, `directivity` and `directivity_index` take `frame="local"|"world"`. Parametric and STEP default to radiator-0 local [A7]; with no radiators (test source only) the default is world [A12].
- **Gate scripts comparing against world-frame references must request `frame="world"`** [A19].

### 2.4 Parametric front-end [E]
- **Solids:** `box {size}`, `cylinder {d, length}`, `sphere {d}`, each with `position`, `normal` (local +z) and `x_axis`. All parts are combined by union (manifold3d). Disjoint parts are allowed (a product above a platform). Touching parts are allowed; overlap only along planar faces restores exactly.
- **Flat radiators:** `rect {w, h}`, `circle {d}`, `racetrack {w, h}` (semicircular ends), `ellipse {a, b}` (semi-axes), each with an optional concentric `hole`, placed by pose. The outline is built in `poly2d`, triangulated, and must pass the seating check (§2.6) on a flat face of the solid.
- **[L] hooks:** `difference`, parametric dome/cone, fillets. The `parts` schema already accepts new primitive keys.

### 2.5 STEP front-end [E]

**Config** [A16]:
```
"parts": [{"step": {"file": "...", "solid_parts": ["speaker", "platform"],
                    "placement": {...}, "deflection_m": ...}}],
"radiators": [{"name": "woofer", "part": "woofer_skin", "axis": [...], "motion": "axial"}]
```
Parts are named for what they are. Leaves not used anywhere are ignored with a warning.

**Paths.** A relative `file` resolves against `Config.source_dir` (set by `from_json`/`from_file`). A config built with `from_dict` and no `source_dir` raises. There is **never** a fallback to the working directory. The absolute path and sha256 go into `/meta/geometry` provenance. `Result.config` replaces a relative `file` with the provenance path; a missing file or sha256 mismatch only warns (acs-lpm reads `result.config.air` from every file), and a missing file fails at geometry rebuild with `FileNotFoundError` naming the path [14a].

**Reader** (`geom/step_io.py`; all OCP imports lazy, in `geom/_ocp.py` only) [A15]:
- XCAF walk with `TDF_ChildIterator`: top-level labels are children of `ShapeTool.BaseLabel()`; components are child labels of an assembly; free shapes are top-level labels not referenced by any component; locations compose down the tree.
- **Names:** a leaf matches on instance **or** prototype name (case-insensitive, stripped). Zero or several matches raise `KeyError` listing `instance/proto` for every leaf.
- **Units:** OCCT reads into mm; scale 1e-3; the declared unit is recorded (`CONVERSION_BASED_UNIT` takes precedence in the regex fallback).
- **Sanity:** bbox max dimension in [1 mm, 10 m].
- **Healing:** `ShapeFix_Shape` once; then solid and shell counts. Zero solids is an error.
- **Tessellation:** linear deflection δ = `deflection_m`, angular 5°. Weld at 1e-9·L_bbox; triangles with repeated indices are dropped and counted.
- **Closed check** (§1.1), reported as `{n_boundary_edges, n_nonmanifold_edges, n_components}`.
- **Volume gate:**
  $$|V_{\text{mesh}}-V_{\text{occ}}|\le\delta\,A_{\text{occ}}+10^{-9}V_{\text{occ}}.$$
- **Tangent contact is nonmanifold and rejected,** with the hint "solids touching along an edge or a tangent contact; fuse with overlap or embed the feature".

**Solid parts** [A16]: pairwise overlap check with manifold3d,
$$V(A\cap B)\le10^{-9}\min(V_A,V_B),$$
else `ValueError` naming both parts. Touching components are unioned; disjoint components are kept. A platform is a second solid in the same STEP file. Mixing STEP with parametric parts is [L].

**Boss embedding rule** (fixtures and Onshape recipe) [A15]: a box boss of tangential width $w_y$ on a cylinder of radius r must reach below the sagitta across its whole footprint, else an air wedge forms under it:
$$x_{\text{in}}\le\sqrt{r^2-(w_y/2)^2}-2\ \text{mm},\qquad x_{\text{out}}=r+t_{\text{boss}}.$$

**Radiator skins.** A radiator part is a thin skin (≈ 0.1 mm) on the solid surface.

*Flat* (planar contact) [A16]:
- The skin has two parallel planar faces making up ≥ 95% of its planar area; t is their separation. Side faces are ignored.
- The base is the face with more nodes within 1e-6 m (B-rep distance) of the solids. All base nodes touching = contact; some = overhang `ValueError`; none = "does not touch".
- The outline is the base face's outer wire plus inner wires (holes), discretized at the **parametric arc tolerance**, shifted so that one area centroid serves both outline and pose.
- **Boss margin** is measured from the outline to the outer wire of the solid face that contains it.

*3-D* (`mesh3d`, non-planar contact) [A17, A18]:
- Per solid face, with *boundary nodes* = vertices of edges used once within that face's triangles: all nodes touch the skin → radiating; else any **interior** node touches → error "split the face along the radiator rim in CAD"; else not radiating. Faces with no interior nodes keep the all-nodes rule (planar exemption kept).
- **Axis:** config `axis`, else the rim-plane normal (planarity residual ≤ 1e-6·size, else `axis` is required), oriented to the skin side.
- Pose position = rim-plane center. S_exact = projected area = rim-polygon area. Depth warning when depth < 3h.

**Radiator size scale:** `derived.radiator_D_min` is the single source (set in `derive`/`derive_geom`): minimum outline width for flat radiators (min(w, h) for a rect, d for a circle), minimum rim-polygon width for mesh3d [A16, A17].

### 2.6 Seating and clearance [E]
- **Seating:** sample points p on the radiator (flat: outline interior and boundary; mesh3d: triangle centroids); $p-\varepsilon\hat n$ must be inside the solid and $p+\varepsilon\hat n$ outside, by winding number, with ε = h/20. Samples lying on a rigid plane are skipped [A8]. A failure means an overhang onto a non-planar or open region: use a boss or recess.
- **Clearance:** minimum ray distance along +n̂ to a solid or plane (`clearance_min`, `clearance_median`). Warning below 5h giving the clearance, its cell count and the h needed (clearance/5). Gaps of 3 cells are the floor; ≥ 5 cells are needed for gap loading and resonance.

### 2.7 Geometry object [E]
`Geometry`:
- `solid`: welded closed triangle mesh in the world frame (possibly several components);
- `radiators[]`: name, pose, kind (`flat` | `mesh3d`), triangle set, motion, outline (flat), depth (mesh3d), clearance;
- `planes[]`;
- `provenance`: builder, tolerances, part count, precision method; for STEP also absolute path, sha256, declared unit, placement.

`build_geometry(config)`: box → `from_box` (numpy only); baffle → `None`; parametric → `from_parametric`; step → STEP builder. Everything downstream consumes only this object.

---

## 3. Grid and fractions

### 3.1 Grid placement [E]
- h comes from `derive()` (ppw target, radiator cells); the clearance warning is wired into `derive()` and the dry run.
- **Anchors per axis**, highest priority first: (1) rigid-plane offsets, which lie on face planes; (2) the radiator-0 plane, if axis-aligned; (3) the v0.2 offset rule relative to the radiator-0 center.
- **Two anchors on one axis** at separation d: $h'=d/\lceil d/h\rceil\le h$, applied isotropically and recorded in `/meta/accuracy`.
- **Extents:** bounding box + Huygens + CPML margins on absorbing sides. On a rigid side the domain ends exactly at the plane: no gap, no CPML (`cpml_sides`) [A8].
- **Errors:** a solid crossing a plane by more than ε (touching is allowed); more than one plane per axis.
- **Snapping:** vertex coordinates within 1e-9 h of a grid plane are moved onto it (mm→m round-off otherwise creates slivers).

### 3.2 Fractions by clipping and sweep [A1]
No manifold3d; the box path stays dependency-free.
- **Wall patches:** each solid triangle is Sutherland–Hodgman clipped into every cell of its index bbox. Per cell, with n̂ the solid-outward normal:
  $$N_c=\sum A\,\hat n,\qquad M_c=\sum A\,(\bar x-x_c)\cdot\hat n .$$
- **On-plane rule:** a triangle with **all three vertices on one grid plane** of axis a goes only to the layer on its n̂ side and is clipped against the four tangential planes only. Detection is by vertices, not by normal; no ε shifts.
- **Face fractions by sweep** along each grid line from an absorbing side at α = 1:
  $$\alpha_a^{+}=\alpha_a^{-}+\frac{N_{c,a}}{h^2}.$$
  - **Watertightness:** line closure $|\alpha_{\text{end}}-1|\le10^{-9}$, else `ValueError`.
  - α is clamped to [0, 1] with 1e-9 tolerance, then **snapped to exactly 0 or 1 within 1e-10** (otherwise ≈ 4e-16 round-off leaks the flood fill through walls).
- **Volume fraction:**
  $$\beta_c=\frac{(h/2)\,h^2\sum_f\alpha_f-M_c}{3h^3}.$$
- **Radiator weights:** $a_{r,c}=\sum_{k\in c\cap r}A_k\,(\hat e_r\cdot\hat n_k)$; the clipped radiator-area centroid $\mathbf g_c$ is also stored (`Fractions.radiator_centroid`).
- **Flood fill** from the absorbing boundaries removes enclosed voids; the volume check compares against mesh volume + removed volume.
- **Wall accumulators** (`wall_area` |N_c|, `wall_centroid` x̄_w, `wall_area_vec` N_c) feed `surface_p` (§5.4).
- **Oracle:** `tests/ref_cutcell.py` (slow pure Python); the numba engine matches it to 1e-12.

### 3.3 Legacy radiator weights [A2]
Box and baffle configs keep the v0.2 `grid._radiator_face_weights` and index layout verbatim (exact for rect, 32×32 supersampled with float32 cell centers for circle and racetrack). This is the grid-aligned fast path and is what keeps C12 bit-identical. Exact clipped weights are used only on parametric and STEP paths.

### 3.4 Small-cell floor and time step [A5, A12, A14]
The floor applies **only to cut cells** (0 < β < 1), capped at 1:
$$\tilde\beta_c=\max\!\Big(\beta_c,\ \min\big(1,\ \gamma\lambda^2\textstyle\sum_f\alpha_f/2\big)\Big),\qquad\gamma=1.05,\quad\lambda=c\,\Delta t/h,$$
using the run's actual λ. Full and solid cells are untouched. The stepper uses snapped, non-negative α and β.

- **Stability** is checked by row-Gershgorin at γ = 1 and by power iteration on $\tilde B^{-1}L$, requiring $\lambda^2\mu_{\max}\le4$.
- **Floor bias** is reported as the equivalent wall offset $\delta_{eq}=\Delta V/A_{\text{wall}}$, with ΔV = Σ(β̃ − β)h³. Report bands: OK ≤ 0.02 h < CHECK.
- **The floor acts as a compliant wall** (C13a finding): to first order
  $$\frac{\partial p}{\partial r}+k^2\delta_{eq}\,p=0 ,$$
  which reproduced 85–100% of the C13a error at cfl 0.99 without fitting. δ_eq/h falls from ≈ 0.044 at cfl 0.99 to ≈ 0.003 at cfl 0.7.
- **`numerics.cfl_safety`** (optional, None = auto). Resolution: user value wins (`"user"`); box/baffle 0.99 (`"default"`, bit-identical); parametric/STEP 0.7 if `n_cut_cells > 0` after fractions (`"auto_cutcell"`), else 0.99. Constants `CFL_DEFAULT = 0.99`, `CFL_CUTCELL = 0.7`. `cfl_safety_resolved` and `cfl_safety_source` go to meta and the dry run. Cost ≈ 1.41× steps on cut-cell grids only. Cell merging is not needed.
- **Bound states above the band** at cfl 0.7: some cut-cell modes have $X=\lambda^2\mu>4\,\text{cfl}^2$, i.e. lie above the open-grid band top $f_{\text{top}}=\arcsin(\text{cfl})/(\pi\Delta t)$, and cannot reach the CPML. They are lossless, bounded (energy is positive-definite), seeded by round-off at ≈ −155 dB re peak, ≈ 15× f_max, and alias outside the output band after decimation. No effect on results.

### 3.5 Boundary modes
`numerics.boundary` is not implemented: `Numerics` has no `boundary` field, `Config.from_dict` silently drops the key, and no `faces` or `staircase` code path exists anywhere in `boxrad`. The grid always uses the cut-cell (α/β) discretization described in §3.2. See §12 for confirmed status.

---

## 4. Kernel and sources

### 4.1 Update [E]
Pressure at cell centers, normal velocity on faces. For cell c and radiator r:

$$
\tilde\beta_c h^3\,\frac{p_c^{n+1/2}-p_c^{n-1/2}}{\Delta t}
=-\rho c^2\Big(h^2\sum_{f\in\partial c}s_{c,f}\,\alpha_f u_f^{\,n}-a_{r,c}\,v_r^{\,n}\Big),
\qquad
\rho\,\frac{u_f^{\,n+1}-u_f^{\,n}}{\Delta t}=-\frac{p_{c^+}^{n+1/2}-p_{c^-}^{n+1/2}}{h}\quad(\alpha_f>0).
$$

- The momentum equation uses the full spacing h in cut cells (standard FV simplification; the global order is measured in C16).
- **Grid-aligned fast path:** if all of r's triangles lie on one grid plane with a signed-axis normal, $a_{r,c}=w_f h^2$ with the v0.2 face weights and operation order. Composite rim faces (α + w ≤ 1) are retained. Down-firing radiators (n̂ = −ẑ) use this path.
- **Per-side boundary type** `cpml | rigid`. A rigid side has no CPML layers and u = 0 on the boundary face plane (outer-face zeroing); CPML profiles on adjacent sides run up to it.
- **Sources:** per radiator, a compact list of (cell index, $a_{r,c}/(\tilde\beta_c h^3)$). Only the driven radiator's $v_r$ is nonzero in a run.
- CPML and alias-aware decimation are as v0.2. Geometry never enters the CPML.

### 4.2 Motion [A18]
- `axial` (default): weight $\hat e_r\cdot\hat n_k$; S_eff = projected area.
- `uniform_normal` (hidden `numerics.test_motion`, parametric/STEP only): source and pickup weights 1, $S_{\text{eff}}=\sum A_t$. Recorded in meta.

### 4.3 Radiator pickup [A7, A10]
With $w_c=a_{r,c}/h^2$, $\mathbf g_c$ the clipped radiator centroid in cell c and $d_c=(\mathbf x_c-\mathbf g_c)\cdot\hat n$:

$$
p_{\text{avg}}=\frac{\sum_c w_c\,\big(p_c+\rho\,d_c\,w_c\,\dot v\big)}{\sum_c w_c}.
$$

- Grid-aligned: $d_c=h/2$, exactly v0.2. Tilted: an O(h) reactance approximation (Re z unaffected); this is the likely source of the ≈ +0.5% low-f Im z excess on S4.
- **All radiators are picked up every run** (`radiator/p_avg_all`, shape (T, N)); the $\dot v$ term applies only to the driven radiator. At order 1, pickup weights equal source weights, so the discrete operator is reciprocal. Order 2 also reads the outward neighbor cell, so exact discrete reciprocity of the mutual row is not guaranteed at order 2.
- **Pickup order** `numerics.pickup_order` ∈ {1, 2} [A6a]. The formula above is order 1 (linear cell-center → face extrapolation). Order 2 (grid-aligned cells only, $d_c=h/2$) uses the quadratic through $p_c$ (at h/2) and $p_{c+1}$ (at 3h/2, one cell along $\hat n$) with the face slope $\partial_n p=-\rho w_c\dot v$:
$$p_{\text{face}}=\tfrac98\,p_c-\tfrac18\,p_{c+1}+\tfrac38\,\rho h\,w_c\dot v\qquad(\text{non-driven radiators: no }\dot v\text{ term}).$$
- **1-D error model** (plane wave normal to the face, exact Yee dispersion $\sin(\tilde kh/2)=\frac{h}{c\Delta t}\sin(\omega\Delta t/2)$, $\theta=\tilde kh/2$, $\kappa=kh/2$):
$$z_1=e^{-j\theta}+j\kappa,\quad |z_1-1|\approx\tfrac{(kh)^2}{8};\qquad z_2=\tfrac98e^{-j\theta}-\tfrac18e^{-3j\theta}+\tfrac34 j\kappa,\quad z_2-1\approx j\Big[\tfrac34(\kappa-\theta)-\tfrac38\theta^3\Big].$$
  The z error is ≈ $|z_n-1|\,|z_{\text{ref}}|$. At ppw 12, cfl 0.7: theory 0.0350 (order 1), 0.0088 (order 2); C6 at 20 kHz measures 0.0334 and 0.0110 (the order-2 excess ≈ 0.002 is the 3-D/rim residual, periodic in ka). Order 3, $(225p_c-50p_{c+1}+9p_{c+2})/184+\tfrac{15}{46}\rho h w_c\dot v$ (theory 0.0031), is not implemented.
- **Resolution** (`config.resolve_pickup_order`): a user value wins (`"user"`); otherwise box/baffle 1 (bit-identical to v0.3; default revisited in A8) and parametric/STEP 2 (`"default"`).
- **Order-2 criterion and fallbacks** (per radiator; a failure drops that radiator to order 1):
  - box/baffle: the neighbor at `k_face_z+1` must lie inside the grid and outside the z CPML slab, else a warning and source `"fallback_cpml"`. Unreachable with current margins (the neighbor is one cell above the face, below the gap and CPML); kept as a guard.
  - parametric/STEP: axis-aligned normal; fast-path geometry, $|d_c-h/2|\le10^{-9}h$ on every cell with $w_c>0$; each neighbor inside the grid and inside the per-side CPML inner bounds, with $\tilde\beta=1$ and all six face fractions α = 1 (full fluid). Failures give `"fallback_nonfast"` (warned only when the user requested order 2) or `"fallback_neighbor"` (always warned).
- **Recorded values:** `/meta/accuracy` attrs hold the *effective* values: `pickup_order_resolved` = min over radiators, `pickup_order_source` (`user | default | fallback_cpml | fallback_neighbor | fallback_nonfast`), `pickup_order_per_radiator` (int64 array, always written). `meta/derived_json` keeps the *requested* (config-resolved) order and source. `Result.accuracy` returns array attrs as lists (`.tolist()`) and scalars via `.item()`; `pickup_order_per_radiator` is always `list[int]`. Forward-compat: boxrad builds before A6a-2b-ii raise in `Result.accuracy` on multi-radiator files (single-element box arrays still read).

### 4.4 Hidden test source [A12]
`numerics.test_source = {position}` (parametric only, not public API): monopole volume velocity $Q(t)=(1\ \text{m}^2)\,v_{\text{drive}}(t)$ added to one full-fluid cell after the divergence term,
$$p_c \mathrel{+}= \rho c^2\,\Delta t\,Q^{n+\frac12}/h^3,$$
at the same time sample as the radiator flux. Transfers are in Pa/(m³/s). Parts and radiators may be empty; with no radiators the grid anchors the source at a cell center, z datasets are skipped, `.z` raises, and the frame default is world.

### 4.5 Discrete energy [A11]
Evaluated in float64 around the production step (`boxrad/validation/energy.py`):
$$
E=\frac{h^3}{2}\Big[\sum_c\frac{\tilde\beta_c\,p_c^2}{\rho c^2}+\rho\sum_f\alpha_f\,u_f^{n-\frac12}u_f^{n+\frac12}\Big].
$$
Conserved to round-off in a closed rigid domain without sources when the floor criterion holds.

### 4.6 Guards
- **CPML probe guard:** any probe whose cell lies in a CPML slab raises `ValueError` (box and geometry recorders) [A12].
- **Probe coordinates in parity gates must be cell centers,** not faces; face coordinates snap differently in different grids [A10].

---

## 5. Recording and post-processing

### 5.1 Per-radiator outputs [E]
$$
z_r=\frac{\langle p\rangle_r}{\rho c\,v_r},\qquad
Z_{\text{acoustic},r}=\frac{\rho c\,z_r}{S_r},\qquad
Z_{\text{mechanical},r}=\rho c\,S_r z_r,\qquad
P=\tfrac12\mathrm{Re}\,\langle p\rangle_r U_r^{*},\qquad U_r=v_rS_r,
$$
with $S_r=S_{\text{grid},r}=\sum_c a_{r,c}$ (realized S_eff = Sd), as v0.2.

**Mutual row** [A10]: driven radiator j, picked-up radiator i,
$$z_{ij}=\frac{\langle p\rangle_i}{\rho c\,v_j},\qquad Z_{ij}=\frac{\rho c\,z_{ij}}{S_j}\quad(\text{divide by the driven radiator's area}).$$
Stored as `results/zrad_row` (F, N), flagged `mutual_status="recorded_unvalidated"`. Not consumed by the legacy view. Reciprocity holds to float32 round-off (C20).

### 5.2 Huygens surface, images and planes [A8, A9]
- The Huygens surface is open on rigid sides; its side faces run to the plane.
- **Image KH by patch expansion** (`post/images.py`): the open patches are copied through all $2^{n_p}$ plane-reflection products with unchanged p and $v_n$ and reflected normals; the closed-surface KH routines run unmodified. This is equivalent to the Neumann image Green's function
  $$G_N(x,y)=\sum_{m=0}^{2^{n_p}-1}G(x,M_my),$$
  exact for rigid planes.
- **Masking:** field points behind a plane raise; `directivity()` directions behind a plane raise `ValueError`, or return NaN with `allow_masked=True`.
- **Power** is the flux through the open faces.
- **DI with planes:** full-sphere quadrature of the expanded pattern plus $10\log_{10}2^{n_p}$, i.e. $4\pi|p_{ax}|^2/\int_\Omega|p|^2$ (monopole in a quarter space → 6.02 dB). A symmetric half/quarter model's DI = full-model DI + $10\log_{10}2^{n_p}$.

### 5.3 Multiple radiators: one file per run [A10]
- `out.h5` = radiator 0 (legacy view; v0.2 layout plus schema-2 attrs). `out.r{j}_{name}.h5` = radiator j. Each file is a complete single-radiator file, so all v0.2 post code works unchanged.
- `run_files_json` in `out.h5` lists the siblings (`null` = not driven). Optional `numerics.drive_radiators`; radiator 0 is always driven.
- Run time and file size scale with the number of driven radiators; the dry run reports per-run and total estimates.

### 5.4 surface_p [A13]
- **Box files:** v0.2 points and order.
- **Parametric and STEP:** one point per wetted cell, at the cell center projected onto the local wall plane,
  $$\mathbf x_s=\mathbf x_c-\big((\mathbf x_c-\bar{\mathbf x}_w)\cdot\hat n\big)\hat n,$$
  with `wall_area` |N_w|, normal n̂ = N_w/|N_w| (solid-outward) and area vector N_w.
- Time series `surface/p_t` (decimated); spectra by arbitrary-f DFT normalized exactly like the probes (division by the drive spectrum).
- Net force $\mathbf F=-\sum p\,\mathbf N_w$.

---

## 6. Config, Result API and file schema

### 6.1 Config [E]
- **`geometry`:** string tag, `"box"` (default if absent) | `"baffle"` | `"parametric"` | `"step"`. The parsed form is `config.geometry_spec`; `config.geometry` stays a string.
- **`parts`:** parametric primitive entries (§2.4), e.g. `{"box": {"size": [...]}, "position": [...], "normal"?: [...], "x_axis"?: [...]}`; or exactly one STEP entry (§2.5). One source type per model; mixing [L] needs no schema change.
- **`radiators`:** parametric `{name, <shape>: {...}, position, normal, x_axis, motion}`; STEP `{name, part, axis?, motion}`. Config order; radiator 0 is the legacy radiator. The legacy `radiator` section is optional for parametric and STEP.
- **Box configs:** the legacy `radiator` section is radiator 0; an optional `radiators` list appends flat radiators on box faces. `geometry` stays `"box"` provided radiator 0 is on the front face.
- **`environment.planes`:** `[{axis: "x"|"y"|"z", side: "-"|"+", offset}]`, at most one per axis; combine freely with parametric or STEP geometry.
- **`numerics`:** `cfl_safety`, `drive_radiators`; hidden `test_source`, `test_motion`. `boundary`, `max_thin_cells`, and `small_cell` are not config fields; see §12. Unknown keys are dropped with a `UserWarning`.
- **`Config.to_json`** round-trips parametric and STEP geometry (raw `parts`/`radiators`/`environment` kept); box and baffle output is unchanged [A7].
- **`Config.source_dir`** is set by `from_json`/`from_file` (§2.5).
- `.gitignore` ignores `*.json` and re-includes `proj/boxed_piston/configs/**/*.json`.

### 6.2 Result API
**Legacy view (default; radiator 0, its local frame), unchanged names, signatures, shapes and units:** `.z`, `.Z_acoustic`, `.Z_mechanical`, `.field`, `.directivity`, `.surface_p`, `.power`, `.directivity_index`, `.summary()`, `.accuracy`, `.S_grid`, `.band`, `.meta["boxrad_version"]`, `.config`, `.derived`.

**Additive:**
- `Result(path, frame=...)`; `frame=` keyword on `field`, `directivity`, `directivity_index` (§2.3).
- `names`, `radiator(i | name)` (opens the sibling file as a `Result`), `driven_index`, `S_list`, `poses`.
- `Z_matrix(f)` → (F, N, N), raw and flagged.
- `field_sum(points, f, U)`, U = volume velocities (F, N): $p=\sum_j (U_j/S_j)\,H_j$, summed in the world frame.
- `inside(pts)`: solid winding test or behind a plane.
- `surface_normals`, `surface_areas`, `surface_area_vectors`.
- `planes`: environment rigid planes from `meta["environment_json"]` (empty list if absent).

### 6.3 File schema
- `meta.attrs`: `schema_version = 2`, `boxrad_version = "0.3.0"` (source: `boxrad/__init__.py`, asserted equal to `pyproject.toml` by `tests/test_version.py`), `n_radiators`, `radiator_names_json`, `radiator_S_json`, `driven_index`, `driven_name`, `mutual_status`, `run_files_json`, `cfl_safety_resolved`, `cfl_safety_source`, `S_grid`.
- `/meta/radiators/{i}`: name, pose, kind, motion, S_eff, outline (flat), depth (mesh3d), clearance.
- `/meta/environment`, `/meta/frame = "world"`.
- `/meta/geometry`: builder and provenance (`provenance_json`: absolute STEP path, sha256, declared unit, placement), bbox, volumes, n_tri, deflection.
- `/meta/fractions`: n_cut_cells, n_cut_faces, n_floored, min raw β, ΔV, δ_eq/h, max closure error, removed voids.
- `radiator/p_avg_all` (T, N); `results/zrad_row` (F, N); `surface/p_t`; legacy datasets (`/results/zrad` etc.) for the file's driven radiator.

### 6.4 acs-lpm contract
acs-lpm depends on boxrad, never the reverse. $e^{+j\omega t}$; S = S_grid; $Z_{\text{acoustic}}=\rho c\,z/S$; $Z_{\text{mechanical}}=\rho c\,S z$.

**Fields acs-lpm reads** (audit 2026-11-17): `S_grid`, `band`, `accuracy`; `meta["boxrad_version"]`; `config.air.rho/c`, `config.radiator.x_c/y_c`; `config.geometry == "box"` (string compare); `derived.realized_W/H/D`; the interior guard assumes the enclosure lies in $z\in[-D,0]$. **All must keep working for box files.**

- **Box files:** all of the above unchanged; no acs-lpm code change.
- **Version checks in acs-lpm:** `boxrad_load.py` compares major only; `boxrad_field.py` parses major.minor (0.1 stale, ≥ 0.2 OK). acs-lpm reads the version via `importlib.metadata`, so **after any version change reinstall boxrad editable in both envs**. acs-lpm's conftest builds fixtures live with `boxrad.run`, so its suite always tests the installed boxrad.
- **Parametric and STEP files:** the string compare is False, so the z-range guard is skipped; `Result.inside()` is the opt-in replacement. `BoxradField` pose = radiator 0's local frame.
- **Planes:** `field()` and `directivity()` raise in the solid half-spaces; acs-lpm's power-consistency relation holds. Mixing a plane model with analytic `RadiatingSurface` sources (no planes) is inconsistent and is documented as such.
- **Multi-radiator:** one `BoxRadiationLoad` per radiator, one per sibling file (diagonal Z_ii), plus a field sum.
- **Frames:** outputs plug into acs-lpm's pose transform via the radiator-local frame; one object pose placing the world frame ($T_{\text{sys}\leftarrow\text{world}}\cdot T_{\text{world}\leftarrow\text{local}}$) is [L].
- Any frame or schema change must be additive or versioned, with a legacy single-radiator view.

---

## 7. Reports and plots [A13]
- `boxrad/report.py` (`geom_report`, `format_geom_report`); `boxrad-run --dry-run [--json]`; `run(dry_run=True)` returns the old summary plus `summary["report"]`.
- Report sections: geometry; radiators (S_exact/S_grid, n̂, clearance, depth or boss margin); grid (shape, ppw, memory, cell budget, CPML sides, gap); time (cfl resolved/source, dt, n_steps, wall-time estimate); fractions (cut and floored counts, min β, ΔV, δ_eq/h with OK/CHECK); recording (probes with CPML status, surface_p size, output estimate).
- `boxrad/plot/geometry.py` + `boxrad-plot --geometry`: three axis slices (cell state, floored and radiator markers, mesh sections, gap and CPML outlines) and a 3-D wetted-point view. Slice images are [row = vertical, col = horizontal] with face-based extents.

---

## 8. BEM reference harness (validation only)

### 8.1 Solver and memory
bempp-cl dense Burton–Miller, P1/DP0, Neumann data $v\,\hat e\cdot\hat n$ on the **driven radiator only**; other radiators are rigid, as in the FDTD run. The cache key carries the driven index only for multi-radiator geometries [A22]. Measured on an 8 GB MacBook Air (8 numba threads) [A19]:
$$\text{RSS}\approx0.5\ \text{GB}+140\ \text{B}\cdot n_v^2,\qquad t_{\text{asm}}\approx125\ \text{s}\cdot(n_{\text{tri}}/5120)^2 .$$
Lean in-place LHS assembly; default `--max-gb 3`. Large models are capped at 2 kHz (> 8 GB or FMM needed above).

On M (A6c), measured assembly was 77 s at 5034 triangles and 208 s at 10000 (model 121 s and 477 s); the time model is conservative at this size. 5 kHz at epw 8 (model 4.0 GB) ran with `--max-gb 4.5`; RSS was not measured.

### 8.2 Mesh [A18–A20]
- **Input:** `bem_ref.bem_geometry(cfg, bem_tol_m=2.5e-4, bem_angular_deg=10, outline_tol_m=5e-5)`: solids re-tessellated at 0.25 mm sag / 10° so chords ≈ the target edge; flat radiator outlines stay fine.
- **Mesher** (`post/bem_mesher.py`; agent edits are denied): planar patches ($\hat n\cdot\hat n_0\ge1-10^{-12}$, same mesh3d tag); one shared split list per inter-patch edge (conforming by construction); flat radiator outlines as constraint polylines in their host patch; constraint segments split until Gabriel; lattice at 0.85·h (0.85·h_rad inside radiators); `scipy.spatial.Delaunay`; repair of zero-area Qhull triangles from the outside in, with greedy ear clipping as fallback for boundary-only patches; convex ring-free patches skip Gabriel splitting; curved facets already under target are kept; per-face target array (h_gap).
- **Targets:** edge λ/epw at f_max with epw 8; radiator h_rad = 5 mm; S6 gap faces h_gap = 10 mm within 60 mm.
- **Spheres:** `bem_ref.icosphere(r, h)` (icosahedron, midpoint subdivision until projected max edge ≤ h, ≤ 6 levels), $h=\min(\lambda/\text{epw},\ a/4)$.
- **Known bias:** production BEM z reads **≈ 0.7–0.9% low**, consistent with faceted area ($S_{\text{BEM}}/S_{\text{exact}}\approx0.998$ at 0.25 mm sag; z ∝ S at low ka). Curved radiators show more bias than flat radiators with exact outlines. FDTD-vs-BEM 2% gates must budget for it.
- **Hard check** in multi-radiator gates: $|S_{\text{BEM}}/S_{\text{exact}}-1|\le0.5\%$.

### 8.3 Gate machinery
`bem_gate.py`: FDTD run/reuse by h (`--reuse-fdtd`), BEM cache by case/f/epw, `--bem-dry-run`, tables, npz/PNG. Plots show BEM as markers at solved frequencies only, FDTD as lines.

---

## 9. Validation

C1–C11 (v0.2) stay green unchanged. Numbers and plots: `docs/validation.md`.

### 9.1 Tolerance conventions
- **z error:** $e_z=\max_f|z_F-z_R|/|z_R|$. FDTD vs BEM: ≤ 2% at a single h [A18]. C9's Richardson-limit criterion $|z_{F,\infty}-z_{B,\infty}|\le0.005$ is kept as a comment only.
- **C9 field tolerances** (`boxrad/validation/tolerances.py`, `C9_TOL`): on-axis ≤ 0.1 dB, directivity ≤ 0.3 dB, surface ≤ 0.5 dB.
- **Differences of nearly equal numbers** take tolerances relative to the operands, not to the difference [A17]. Relative checks are true relative tests (no `max(|b|, 1)` floors) [A15].
- **Expectations come from actual sample points** (cell centers, solved frequencies).
- **BEM-gated cases** gate at h = 2.5 mm and report h = 5 mm.

### 9.2 Gates

| Gate | Setup | Reference | Criterion | Status |
|---|---|---|---|---|
| **C12(a)** box regression | C9 box and demo configs through the new builder | v0.2.0 `.npz` | Bit-identical or ≤ 1e-12 | Pass |
| C12a″ (report) | s3p (C9 box, parametric) | Legacy C9 | Report | z 1.6e-7 |
| **C12(b)** STEP | STEP c09 | s3p | ≤ 1e-9 relative | Pass |
| **C13a** sphere, point source | a = 50 mm, source 50 mm off surface; cfl 0.7 | Analytic series, scattering ratio vs a free-field run | Probes and far field ≤ 0.1 dB / 1° at n = 9 (ppw ≈ 20 at 3 kHz) | Pass |
| **C13a-20k** sphere, point source, full band | As C13a; n = 36 (ppw 12.3 at 20 kHz), auto cfl 0.7, free run matched; P0 dropped | Analytic series; exact Yee dispersion (free tier) | Ratio ≤ 0.1 dB / 1° to 6 kHz; level ≤ 1.0 dB to 20 kHz; free-field phase vs Yee ≤ 0.5° | Pass |
| **A6c** M vs BEM, full-band path | m_cyl.json; ppw 12 at 20 kHz (h 1.429 mm); pickup order 2 | BEM, epw 8, at 3 and 5 kHz | e_z ≤ 2 %, C9 field; pickup order [2] | Pass |
| **C13b** cap on sphere | a = 0.1 m, θ₀ = 15°, `uniform_normal` | Morse & Ingard cap | FDTD: e_z ≤ 1%, far field ≤ 0.2 dB / 1° at h = 2.5 mm. BEM: field ≤ 0.1 dB / 1°, e_z ≤ 1% with a refinement trend | Pass |
| **C14** cylinder end-piston | d 0.10 × L 0.50, piston d 0.098 | BEM; L–S report-only | e_z ≤ 2%, C9 field; end correction $|\delta_F-\delta_B|/\delta_B\le2\%$ | Accepted; exception: on-axis 0.115 dB at 2 kHz |
| **C15** BEM on CAD | c09_dome (STEP, axial) | BEM | e_z ≤ 2%, C9 field | Pass |
| **C16** convergence | C13a at n = 6, 9, 12, 18; sub-cell shifts | Analytic | Observed order ≥ 1.5; shift spread ≤ 0.3% | Pass |
| **C17** stability | (a) closed rigid domain (`cpml_sides` all False), 2×10⁵ steps; (b) floor off; (c) open S4/S6 | Energy (§4.5) | (a) max over the run of \|E(n) − E0\|/\|E0\| ≤ 1e-4; measured 1.5e-7; (b) blows up (documents need); (c) `pass_growth`: least-squares rise of window rms over the last 50% ≤ +1 dB | Pass |
| **C18** oblique | S4 (C9 box, $R_z(37°)R_x(20°)$) | (i) s3p; (ii) BEM | (ii) $e_z(S4)\le e_z(s3p)+0.01$ at h = 5 and 2.5 mm; S4 on-axis ≤ 0.2 dB at 2.5 mm. (i) report only | Pass |
| **C19(A)** planes, analytic | Test monopole above floor / floor + wall / corner | Source + images | Probes and far field ≤ 0.1 dB / 1° | Pass |
| **C19(B′)** symmetry | `c19_sym_full` vs half (x−) and quarter (x−, y−) | Full model | ≤ 1e-5 (float32); DI after removing $10\log_{10}2^{n_p}$ | Pass |
| **C19(B)** mirror-and-sum | S2-free woofer on floor | Free field + mirror, superposed | Round-off level | Pass |
| **C20** multi-radiator | S2-free woofer + tweeter | (i) single-radiator file; (ii) $Z_{01}$ vs $Z_{10}$; (iii) KH power vs $\tfrac12\mathrm{Re}(U^{\mathsf H}ZU)$ | (i) bit-identical or ≤ 1e-12; (ii), (iii) report | Pass |
| **C21** S5 platform | S2 speaker on offset slab, woofer driven | BEM | e_z ≤ 2%, C9 field, 300 Hz–2 kHz | Pass |
| **C21** S6 down-firing | 30 mm gap, disjoint parts | BEM | e_z ≤ 2%, C9 field | Accepted; exception: gap-resonance offset ≈ 0.9% (e_z 3.6% at 2 kHz; levels ≤ 0.20 dB) |

**Accepted exceptions (Lane):**
- C14: on-axis 0.115 dB at 2 kHz (limit 0.1), converging in h, on the flank of the |z| peak near 2.4 kHz.
- C21 S6: FDTD converged in h (peak 1141.7 Hz at h = 5, 2.5 and 1.67 mm); scaling the FDTD frequency axis by 0.9906 brings worst e_z to 1.47%. Likely cause: BEM gap elements of g/3, not refinable within 3.3 GB; unverified. Directivity passes. Levels ≤ 0.20 dB are part of the same offset.

**Power consistency** (Huygens flux vs $\tfrac12\rho c\,S\,\mathrm{Re}\,z$) is a standing check: ≤ 0.71% at 3 kHz on S1/S4/S6, growing as (kh)².

### 9.3 Analytic references (`boxrad/validation/analytic.py`)
- **Sphere, point source** ($e^{+j\omega t}$; raises when a probe radius is within 10% of the source radius):
  $$\frac{p_{\text{scat}}}{Q}=j\omega\rho\,\frac{jk}{4\pi}\sum_n(2n+1)\frac{j_n'(ka)}{h_n^{(2)\prime}(ka)}\,h_n^{(2)}(kr_0)\,h_n^{(2)}(kr)\,P_n(\cos\gamma).$$
- **Sphere surface moments** (surface_p check), with $c_n$ the Legendre moments:
  $$\frac{c_n}{Q}=j\omega\rho\,\frac{(2n+1)\big(-k\,h_n(kr_0)\big)}{4\pi(ka)^2\,h_n'(ka)},\qquad \bar p=c_0,\qquad \mathbf F=-\tfrac{4\pi a^2}{3}c_1 .$$
- **Cap on sphere** (`sphere_cap_z`, `sphere_cap_field`; Morse & Ingard §7.2):
  $$z_{\text{cap}}=-\frac{j}{1-\mu_0}\sum_n\frac{2n+1}{2}\,I_n^2\,\frac{h_n(ka)}{h_n'(ka)},\qquad I_n=\frac{P_{n-1}(\mu_0)-P_{n+1}(\mu_0)}{2n+1},\qquad\mu_0=\cos\theta_0 .$$
  Converges as $N^{-2}$; N = 2000 with an overflow-free ratio recurrence for $h_n/h_n'$.
- **Images:** compact-monopole image sums for planes; low-f mutual check $\mathrm{Re}\,z_{10}/\mathrm{Re}\,z_{00}\approx\sin kd/kd$.
- **End correction:** Levine–Schwinger δ/a = 0.6133 (report only; a uniform rigid piston has a larger end correction than an open pipe).

### 9.4 Unit tests (beyond v0.2)
`poly2d` vs analytic shapes and brute-force clips; winding number (|w−1| ≤ 1e-9 inside, |w| ≤ 1e-9 outside); weld; pose round trip; legacy configs parse unchanged; primitives closed, outward, exact discrete volumes; disjoint and touching unions; outline triangulation area; seating failures; clearance; h′ anchor shrink; solid crossing a plane; fractions vs `ref_cutcell` (1e-12); floor and stability; cfl resolution; STEP reader (names, mm and inch units, ambiguity, tangent contact, volume gate, flat and mesh3d skins, partial-skin error, placement exactness, S4 config values pinned); STEP vs parametric parity (vertices, weights, fractions); BEM mesher (conformity, area, closedness, lat-long sphere regression); version agreement; Result config rebuild from provenance; license guard.

---

## 10. Risks and limits

| Risk | Effect | Mitigation |
|---|---|---|
| Features < ≈ 3 cells (slots, ribs, thin walls) | Poor resolution; walls < 2h may leak | Documented minimum feature size ≈ 3h; dry-run inspection; detector raises on any confirmed thin-wall cell (limit fixed at 0) |
| Small cut cells | Instability | Floor; C17; cfl 0.7 on cut-cell grids |
| Floor bias | Compliant-wall error | δ_eq/h in report; cfl 0.7 cuts it ≈ 15× |
| Oblique radiators | O(h) pickup reactance (≈ +0.5% Im z low-f on S4 at 2.5 mm) | C18; margin warning |
| Narrow radiator–platform gaps | Under-resolved gap loading and resonance | Clearance ≥ 5 cells; dry run suggests h |
| Dirty CAD, tangent contacts, partial skins | Wrong or failed geometry | Closed check, volume gate, explicit errors with CAD hints |
| Unit mix-ups | Wrong scale | Declared unit recorded; bbox window |
| Elongated objects, large platforms | Cells and Huygens data ∝ bbox | Dry-run memory, output and wall-time estimates |
| N driven radiators | Time and storage × N | `drive_radiators`; dry-run totals |
| Anchor shrink h′ | Up to ≈ h/d extra cost | Recorded in accuracy |
| Shallow 3-D radiators | Acts flat | Depth < 3h warning |
| BEM memory | No reference above ≈ 2 kHz for large models | Memory model, `--max-gb`; FMM [L] |
| BEM low bias | False FDTD error | Budgeted in 2% gates; documented |
| Bound states above band | None measured in band | Documented (§3.4) |

---

## 11. Fixtures and showcases

**Showcase rule:** every implementation step adds `showcase/stepNN_<name>.py`: realistic geometries, human-checkable numbers next to analytic values, one PNG to `showcase/out/` (gitignored, overwritten), a PASS/CHECK table, and caffeinate started and stopped inside any heavy script. Gate scripts write one result file per gate, overwritten in place.

**Standard fixtures** (`configs/showcase/`; z up, meters):

| ID | Case | Purpose |
|---|---|---|
| S1 | Cylinder d 0.20 × L 0.30, 0.13 m driver on the +z end; free field | Curved body |
| S2 | Box 0.20 W × 0.25 D × 0.30 H on a floor plane (z = 0) with a rear wall plane 0.30 m behind (y = −0.425); woofer 0.13 at z 0.10 and tweeter 0.025 at z 0.25 on the +y front | Use case 1 |
| S3 / s3p | C9 box via `from_box` / parametric | Regression |
| S4 | S3 rotated by $R_z(37°)R_x(20°)$ (exact values pinned by test) | Oblique radiator |
| S5 | S2 speaker on a 0.40 × 0.35 × 0.03 m slab offset +0.06 m in x; free field | Use case 2 |
| S6 | Cylinder d 0.15 × H 0.20, 0.10 m woofer firing down 30 mm above a 0.30 × 0.30 × 0.025 m slab; free field | Use case 2, down-firing |

Showcase fixtures leave `cfl_safety` unset (auto). Pinned at 0.99: `c13_sphere_ps`, `c13_free_ps`, box/baffle/demo/c05–c09, c19.

**STEP fixtures** (`boxrad/validation/step_fixtures.py`, OCP-written): c09 (mm and inch), S4, S5, S6, `cyl_boss` (d 0.20 × L 0.30, boss 80 × 80 mm, t 5 mm, skin d 50 mm), `box_on_slab`, `c09_dome` (cap a = 25 mm, depth 10 mm; plus shallow and partial-skin variants), `sphere_cap` (a = 0.10 m, θ₀ = 15°; two spherical faces split on the rim). Optional real Onshape export `tests/data/onshape_box.step` (test skips if absent).

---

## 12. Confirmed status (14d, 2026-12-10)
- The v1 thin-wall leak detector (`thin_wall_cells`) is implemented and runs on every geometry path (box, parametric, STEP), since all three build a `GeomOpCache` through the same `build_geom_op_cache` call. It is not reachable through config: `numerics.max_thin_cells` is not a field of `Numerics`, and `Config.from_dict` drops unknown `numerics` keys with a `UserWarning` (`config.py`), so `max_thin` is always resolved to 0 regardless of JSON input (`boxrad/geomop.py`). The detector itself is tested directly, not through config (`tests/test_smallcell.py`).
- `numerics.boundary` does not exist in any form: no `Numerics` field, no `faces` or `staircase` code path, and no test for either mode, on any geometry path (`boxrad/config.py`, `boxrad/smallcell.py`). All grids use cut-cell (α/β) discretization unconditionally.
- `small_cell` is not a config key; the floor is always on; small-cell merge is `[L]` (§13).
- C17(a)'s drift threshold is `max |E(n) − E0| / |E0| ≤ 1e-4` over the closed-domain soak, computed in the gate script; current measured value is 1.5e-7 (`showcase/step10a_c17_soak.py`).
- `Result.environment` and `Result.geometry` do not exist. The closest accessors are `Result.planes` (public, returns the environment-plane list from file metadata) and `Result._built_geometry` (private) (`boxrad/result.py`).

## 13. [L] backlog
STEP + parametric mixing; `difference`, parametric dome/cone, fillets; small-cell merge; solid skipping; reciprocity gate and acs-lpm N-port (`TabulatedNPort.from_z`); object pose in `BoxradField`; absorbing or non-perpendicular planes; on-the-fly DFT for Huygens data; S2 vs BEM; BEM above 2 kHz for large models (> 8 GB or FMM); finer BEM gap mesh for S6 and gap convergence at h/1.5; per-face CAD tessellation for BEM; cyl_boss and filleted-box C15 cases; epw and h_rad refinement studies; C18(ii) recheck with the exact S4 config; wire `numerics.max_thin_cells` and `numerics.boundary` into config parsing, or drop them from the schema; public `Result.environment`/`Result.geometry` accessors, if still wanted.

## 14. References
- Morse & Ingard, *Theoretical Acoustics*, §7.2 (cap on a sphere; point source near a sphere), §7.4 (image sources).
- Levine & Schwinger, Phys. Rev. 73 (1948): unflanged pipe radiation.
- S. Bilbao, IEEE TASLP 21(7), 2013: FV cut cells and energy stability in FDTD.
- Dey & Mittra, IEEE Microwave Guided Wave Lett. 7(9), 1997: conformal FDTD.
- Jacobson, Kavan & Sorkine-Hornung, SIGGRAPH 2013: generalized winding numbers.
- Van Oosterom & Strackee, IEEE TBME 30(2), 1983: solid angle of a triangle.
- Möller & Trumbore, J. Graphics Tools 2(1), 1997: ray–triangle intersection.
