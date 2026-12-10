# boxrad 0.3.0 — maintainer brief

boxrad is a config-driven 3-D acoustic FDTD simulator for radiation from a flat or shaped radiator on a rigid box, with cut-cell geometry, CPML absorbing boundaries, and post-processing to radiation impedance and far-field directivity; this file orients a new planning session or contributor. `docs/design.md` is the authoritative spec; `docs/validation.md` holds gate results; `docs/licenses.md` holds dependencies. The v0.2 design brief (method rules, compute envelope, C1–C11 with results) is kept in brief_v0.2.md.

## 1. Module map

### boxrad/ (core)
- `__init__.py` — package docstring and version; config-driven 3-D acoustic FDTD for radiation from a radiator on a rigid box.
- `config.py` — FDTD run configuration: schema, derived parameters, validation.
- `cpml.py` — CFS-PML slab updates (Roden & Gedney 2000) for the acoustic Yee grid.
- `cutcell.py` — cut-cell volume and face fractions.
- `cutkernel.py` — cut-cell FDTD kernel path; float32 numba, gated vs v0.2 `kernels.step`.
- `frames.py` — rigid-body frames: orthonormal bases and pose transforms (world ↔ local).
- `geomconfig.py` — geometry schema parsing: frames, primitives, radiators; no mesh build.
- `geomderive.py` — parametric-geometry grid derivation; mirrors `boxrad.config.derive`.
- `geomop.py` — assembles `CutOperator` for parametric runs.
- `geomrec.py` — HDF5 recording for parametric (cut-kernel) FDTD runs.
- `geomrun.py` — parametric geometry FDTD stepping.
- `grid.py` — Yee grid geometry, coordinates, CPML slab indices, and field allocation.
- `info.py` — CLI summary for boxrad HDF5 results.
- `kernels.py` — numba FDTD interior update kernels; CPML hooks in `cpml.py`.
- `recorder.py` — chunked HDF5 recording for box / radiator FDTD runs.
- `refstep.py` — energy-stable reference leapfrog on a cut-cell grid (see `tests/ref_refstep.py`).
- `report.py` — parametric / STEP dry-run report.
- `result.py` — lazy-loading user API over boxed-piston HDF5 results.
- `runner.py` — FDTD run driver: config validation, time stepping, HDF5 output.
- `smallcell.py` — small-cell stability floor and thin-wall detection.
- `source.py` — Gaussian velocity pulse and rigid-box / radiator face boundary.
- `viz.py` — geometry visualization for boxrad configs and results.

### boxrad/geom/
- `__init__.py` — in-house 2-D outlines and 3-D meshes (re-exports).
- `_ocp.py` — Open CASCADE (OCP) helpers for STEP I/O and meshing; all OCP imports lazy.
- `geometry.py` — geometry builder: box (numpy) and parametric (manifold union).
- `mesh.py` — closed triangle meshes (numpy + numba).
- `poly2d.py` — 2-D polygon utilities (numpy only).
- `step_geometry.py` — STEP geometry builder: placement, solids, flat and mesh3d radiators.
- `step_io.py` — read STEP assemblies into welded, checked per-part meshes (meters, CAD frame).

### boxrad/plot/
- `__init__.py` — plot helpers for boxrad (re-exports).
- `geometry.py` — voxel / mesh geometry plot from config alone.

### boxrad/post/
- `__init__.py` — post-processing: Kirchhoff–Helmholtz and related reductions.
- `bem_mesher.py` — in-house BEM surface mesher for boxrad validation (verified reference; never edited by the coding agent).
- `bem_ref.py` — exterior Neumann Burton–Miller BEM reference (bempp-cl).
- `directivity.py` — directivity-index quadrature over far-field patterns (sphere or half-space).
- `finalize.py` — post-run HDF5 self-checks and stored `/results/zrad` (called from `Recorder`).
- `images.py` — rigid-plane image expansion for Kirchhoff–Helmholtz (patch copy method).
- `kirchhoff.py` — exterior Kirchhoff–Helmholtz integration over a closed box surface.
- `reference.py` — analytic baffled-piston radiation impedance references (dimensionless z).
- `spectra.py` — discrete-time spectra with explicit sample times (e^{+jωt} convention).
- `transfer.py` — HDF5 transfer-function helpers (Huygens / radiator / box surface spectra).
- `zrad.py` — radiation impedance z(f) from recorded radiator-averaged pressure.
- `zrow.py` — mutual radiation impedance row z_ij(f) from `radiator/p_avg_all`.

### boxrad/validation/
- `__init__.py` — validation helpers (energy functional, etc.).
- `analytic.py` — analytic acoustics references (validation-only; not public API surface).
- `bem_gate.py` — shared BEM validation gate helpers for step-13 showcases.
- `dome_rim.py` — spherical-cap dome rim extraction from mesh3d radiator tessellation.
- `energy.py` — discrete energy functional for the cut-cell leapfrog scheme.
- `step_fixtures.py` — STEP test fixtures (mm internally; constructor args in meters).
- `tolerances.py` — validation gate tolerances (C9 and step-13 BEM harness).

### tests/ref_*.py (verified pure-Python oracles)
- `ref_cutcell.py` — reference cut-cell volume/face fraction oracle for `boxrad.cutcell`.
- `ref_cutkernel.py` — reference cut-cell kernel oracle for `boxrad.cutkernel`.
- `ref_refstep.py` — reference energy-stable leapfrog oracle for `boxrad.refstep`.

### showcase/ (one script per step; printed PASS/CHECK, one PNG in showcase/out/)
- `step02_frames.py` through `step13e_c21.py` — one script per development step, each printing PASS/CHECK results and writing a single PNG to `showcase/out/`; see filenames for step/gate correspondence (e.g. `step10a_c18.py`, `step13c_c14.py`, `step13e_c21.py`).
- `bem_memory_probe.py` — standalone BEM memory-usage probe (not a step script).

### validation/ (gate scripts)
- `_common.py` — shared validation helpers (timing, windowing, spectra) for Stage A checks.
- `c01_perf.py` — C1-perf: numba timing, memory, threading, and envelope projection.
- `c02_dispersion.py` — C2-dispersion: free-field point source phase error vs points per wavelength.
- `c03_cpml.py` — C3-cpml: CPML absorber vs large reference (free field).
- `c05_lowfreq.py` — C5-lowfreq: small-box monopole limit of Z_rad.
- `c06_baffle.py` — C6-baffle: baffled piston Z_rad and far-field vs analytic reference.
- `c06_diag.py` — C6-baffle tail diagnostics: p_avg and interior energy vs time.
- `c07_subcell.py` — C7-subcell: radiator sub-cell offsets and mask resolution (baffle mode).
- `c08_convergence.py` — C8-convergence: grid convergence (PPW sweep), Richardson extrapolation, KH probes.
- `c09_bempp.py` — C9-bempp: box radiation vs exterior Neumann BEM (bempp-cl Burton–Miller).
- `c10_power.py` — C10-power: radiator, Huygens-surface, and far-field radiated power balance.
- `c11_bandedge.py` — C11-bandedge: radiator vs Huygens vs far-field power at band-edge frequencies.
- `clean_outputs.py` — list or delete kept validation output trees under `proj/boxed_piston/outputs/`.

## 2. BEM tooling and memory model

- Validation only (`[bem]` extra): bempp-cl 0.4.2, dense Burton–Miller, P1/DP0. Never `bempp_cl.api.shapes` (gmsh).
- Mesher `boxrad/post/bem_mesher.py` is in-house, written and verified in planning; the coding agent never edits it. Planar patches; one shared split list per inter-patch edge (conforming); flat radiator outlines as constraint polylines; Gabriel splitting (skipped on convex ring-free patches); lattice 0.85·h (0.85·h_rad in radiators); `scipy.spatial.Delaunay` (Qhull); zero-area chain repair from the outside in; greedy ear-clip fallback for boundary-only patches.
- Input: `bem_ref.bem_geometry(cfg, bem_tol_m=2.5e-4, bem_angular_deg=10, outline_tol_m=5e-5)`; epw 8; h_rad 5 mm.
- The BEM drives one radiator (`driven`); others are rigid, as in the FDTD run. Cache key carries the driven index for multi-radiator geometries.
- Measured on an 8 GB MacBook Air (8 numba threads):
  $$\text{RSS}\approx0.5\ \text{GB}+140\ \text{B}\cdot n_v^2,\qquad t_{asm}\approx125\ \text{s}\cdot(n_{tri}/5120)^2.$$
  Default `--max-gb 3`. Large models (S5, S6) are capped at about 2 kHz.
- Known bias: BEM z reads about 0.7–0.9% low on curved geometry (S_BEM/S_exact < 1 from tessellation sag); smaller on flat radiators with exact outlines. FDTD-vs-BEM 2% gates must budget for it.
- `bem_gate.py`: shared gate machinery (FDTD run/reuse by h, BEM cache by case/f/epw, dry run, tables, npz/PNG). Gate scripts must request `frame="world"` (STEP/parametric `Result.field` defaults to radiator-0 local).
- Dead ends (removed): longest-edge bisection of the faceted surface (6–34× isotropic counts, 70 GB on S1); ear-clipped imprints (slivers); general Delaunay remesh with outside-triangle splits (broke conformity).

## 3. Workflow and lessons

- Roles: planning and numerics in claude.ai project chats (one sub-step per chat, started from a handoff file); code written by a coding agent (Cursor until 2026-12, then Claude Code with restricted permissions); Lane runs full suites, showcases and all git writes.
- Verify first: for numerics, a verified reference (tests/ref_*.py) is written before production code. Step 4 (fractions): three blind debug rounds cost 13.4M tokens with little progress; a verified reference plus exact edits solved it. Step 5: guardrails plus verified-first, green on the first run. Repeated in step 13 (BEM mesher).
- Every prompt names files, the one allowed command (or "no runs"), a run cap, and ends "Never weaken assertions. No git writes. Don't edit bem_mesher.py."
- Commands go in their own code blocks: a trailing sentence period after a command once ran the whole repo. "Run only the commands as written, never git" after an agent ran pytest with `--basetemp=tests` and a `git restore` of tests/. Write-only steps say so explicitly; the agent twice ran code in write-only steps.
- API discovery (OCP): the agent may iterate on named commands with capped runs, each approved, assertions fixed.
- Expensive oracles use subsets (60 cells, 8³ samples). Split steps larger than about 1000 lines. On failure, upload the files rather than describe them.
- Tolerances are set relative to the right magnitude (e.g. a segment-sum check relative to πa², not to the small difference) and are never loosened to pass; agent workarounds such as absolute ceilings were rejected. Weak assertions hid real bugs (a Σw·A = 0 check passed with zero radiator Neumann data).
- The agent cannot delete files (rm denied) and sometimes tries MCP tools mid-task: deny.

## 4. Known nits and cosmetics

- `report.py` `_config_stem` falls back to the literal "config".
- `showcase/step11b_c12b.py` power row `ref` is hardcoded 0.0.
- `_numerics_from_dict` warning uses `stacklevel=2`, which points inside config.py.
- `numerics.max_thin_cells` and `numerics.boundary` are not `Numerics` fields; dropped with a `UserWarning`.
- Clearance: `_ray_obstacle_distance` skips hits within `deflection_m`; the dome-under-plane test uses a max-clearance tolerance for this.
- STEP build cost: per-node skin thickness max (about 5 s on the dome); `test_step_geometry.py` about 135 s; full suite about 8.5 min.
- S4 numbers from steps A11–A14 predate the exact S4 config fix (expected shift about 1e-5; not rerun).
- Accepted gate exceptions: C14 on-axis 0.115 dB at 2 kHz (limit 0.1, converging in h); C21 S6 gap-resonance offset about 0.9% (worst e_z 3.6%, 1.47% after axis scaling).
- Optional: a real Onshape export as tests/data/onshape_box.step.

## 5. Later backlog [L]

Source of truth: docs/design.md §13.

- STEP + parametric mixing
- `difference`, parametric dome/cone, fillets
- small-cell merge
- solid skipping
- reciprocity gate and acs-lpm N-port (`TabulatedNPort.from_z`)
- object pose in `BoxradField`
- absorbing or non-perpendicular planes
- on-the-fly DFT for Huygens data
- S2 vs BEM
- BEM above 2 kHz for large models (> 8 GB or FMM)
- finer BEM gap mesh for S6 and gap convergence at h/1.5
- per-face CAD tessellation for BEM
- cyl_boss and filleted-box C15 cases
- epw and h_rad refinement studies
- C18(ii) recheck with the exact S4 config
- wire `numerics.max_thin_cells` and `numerics.boundary` into config parsing, or drop them from the schema
- public `Result.environment`/`Result.geometry` accessors, if still wanted
