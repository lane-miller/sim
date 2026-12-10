# Step 13 — BEM harness: C13b, C14, C15, C21

Branch `boxrad-v0.3`. Spec: `boxrad-arbitrary-geometry-design-v2.md` §7, amended by A1–A17. This file is the contract for Cursor; anything not written here needs Lane's OK first.

**Scope rule:** gates only, plus the one BEM-vs-analytic check that validates the new BEM path. No refinement studies, no extra report runs.

## 0. Guardrails (every sub-step)

- Write-only sub-steps: **only read/write code; don't run code, tests, or git commands.**
- Iterate sub-step (13a only, marked **[iterate]**): Cursor may run only the listed commands, each in its own code block, at most the stated number of runs. Lane approves each command. Never weaken an assertion, never touch git, never add flags.
- Run `date` at the start and end; report both.
- Python by absolute path: `/Users/lane/miniconda3/envs/simenv/bin/python`.
- bempp-cl 0.4.2 (MIT) only through `boxrad/validation/bem_ref.py`. Never `gmsh`, `bempp.shapes`, `bempp_cl.api.shapes`. No new dependencies.
- Tolerances on differences of nearly equal numbers are relative to the operands (A17); no `max(|b|, 1)` floors (A15).
- Expected values come from the actual sample points (triangle centroids, cell centers).
- Showcases: progress prints, `caffeinate` started in-script and stopped in a `finally`, **one** `.npz` + **one** PNG per gate in `showcase/out/`, overwritten in place, PASS/CHECK table.
- BEM tests are `@pytest.mark.slow` and skip cleanly without bempp.

## 1. Shared conventions

- $e^{+j\omega t}$; `bem_ref` already handles bempp's convention (C18(ii)).
- Pickup and impedance, FDTD and BEM alike (pickup weights = source weights):
  $$\langle p\rangle=\frac{\sum_t w_tA_t\,p_t}{\sum_t w_tA_t},\qquad z=\frac{\langle p\rangle}{\rho c\,v},\qquad w_t=\begin{cases}\hat e\cdot\hat n_t & \text{axial (default)}\\ 1 & \text{uniform\_normal (test only)}\end{cases}$$
- BEM Neumann data: $\partial p/\partial n=-j\omega\rho\,v\,w_t$ on radiator triangles, 0 elsewhere.
- Fields via `Result.field` at **R = 2 m** from the world origin (no asymptotic-convention issues).
- Metrics over the BEM frequencies:
  $$e_z=\max_f\frac{|z_F-z_B|}{|z_B|},\qquad e_{\text{dB}}=\max\big|20\log_{10}|p_F/p_B|\big|,\qquad e_\phi=\max|\arg(p_F/p_B)|.$$
  Directivity = $e_{\text{dB}}$ of patterns normalized to their own on-axis value.
- **`C9_TOL`** in `boxrad/validation/tolerances.py`: on-axis 0.1 dB, directivity 0.3 dB, and **`z_rel` = 0.02** ($e_z\le 2\%$ at each gate's stated FDTD $h$ for **FDTD vs BEM**). **C13b** (separate): FDTD vs analytic $e_z\le 1\%$; BEM vs analytic $e_z\le 0.5\%$. C9 Richardson comparative limit 0.005 (`docs/validation.md` G1x) is comment-only in `tolerances.py`.
- **BEM frequencies:** 300, 500, 1000, 2000, 3000 Hz unless a case says otherwise.
- **BEM radiator refinement:** fixed $h_{rad}$ = 5 mm. From A11's refinement data this reads Im z about 0.2% of |z| low; quote that in reports, no per-case study.
- cfl is auto (A12/A14).

## 2. Sub-steps

| Sub-step | Content | Mode |
|---|---|---|
| 13a | Cap analytic series, BEM mesh from `Geometry`, memory dry run, `C9_TOL` | [iterate] |
| 13b | `test_motion=uniform_normal`, sphere-cap fixture, **C13b** | write-only |
| 13c | **C14** cylinder end-piston | write-only |
| 13d | **C15** c09_dome | write-only |
| 13e | **C21** S5, S6 | write-only |

One commit per sub-step after green targeted tests; full suite before the 13e commit.

**Deferred ([L]):** S2 vs BEM (planes already gated at round-off and analytically in C19); L–S curve (C14 gates only the 0.6133 end correction); cyl_boss and filleted-box C15 cases; S6 gap convergence at h/1.5; epw and $h_{rad}$ refinement studies; C18(ii) recheck with the exact S4 config.

---

### 13a. Cap series, BEM mesh, memory dry run

**Before coding:** read `bem_ref.py`, `showcase/step10a2_c18_bem.py` and the in-house subdivision in `boxrad/geom/`. Append a ≤ 15-line API summary to section 4 of this file. Reuse; don't duplicate.

**(1) Cap on a rigid sphere** (Morse & Ingard §7.2), `validation/analytic.py`. Sphere radius a at the origin, cap $\theta<\theta_0$ about $+\hat z$, uniform radial velocity $u_0$; $\mu_0=\cos\theta_0$, $h_n=h_n^{(2)}$.
$$I_0=1-\mu_0,\qquad I_n=\frac{P_{n-1}(\mu_0)-P_{n+1}(\mu_0)}{2n+1}\ (n\ge1),\qquad c_n=\tfrac{2n+1}{2}I_n$$
$$p(r,\theta)=-j\rho c\,u_0\sum_n c_n\,\frac{h_n(kr)}{h_n'(ka)}\,P_n(\cos\theta),\qquad
z_{\text{cap}}=-\frac{j}{1-\mu_0}\sum_n\frac{2n+1}{2}\,I_n^2\,\frac{h_n(ka)}{h_n'(ka)}$$
- `sphere_cap_z(ka, theta0)`: the series converges as $N^{-2}$; use $N=2000$ with the overflow-free ratio recurrence
  $$r_n=\frac{h_{n-1}}{h_n},\qquad r_{n+1}=\frac{1}{\frac{2n+1}{x}-r_n},\qquad \frac{h_n}{h_n'}=\frac{1}{r_n-\frac{n+1}{x}},$$
  scipy directly for $n\le n_0=\lceil x\rceil+5$, $r_{n_0}$ seeded from scipy, recursion upward.
- `sphere_cap_field(k, a, theta0, r, theta)`: scipy directly, $N=\lceil ka\rceil+40$.
- Tests (`tests/test_analytic_cap.py`):
  - $\theta_0=\pi$ gives $jka/(1+jka)$ to 1e-12 (ka = 0.1, 1, 5);
  - Re $z_{\text{cap}}$ vs $\frac{1}{ka^2(1-\mu_0)}\sum_n \frac{2c_n^2}{(2n+1)|h_n'(ka)|^2}$, $n\le\lceil ka\rceil+40$, scipy $h_n^{(2)}$, to 1e-10 relative (θ₀ = 15°, ka = 0.5, 3);
  - `sphere_cap_field` at $\theta_0=\pi$ vs $\rho c\,u_0\,\frac{jka}{1+jka}\frac{a}{r}e^{-jk(r-a)}$ at $r=a$, $2a$, 2 m, several θ, to 1e-12 relative;
  - cap consistency: Re $z_{\text{cap}}$ vs surface power from `sphere_cap_field` at $r=a$ (θ₀ = 15°, ka = 0.5, 3), to 1e-5 relative.

**(2) BEM mesh from `Geometry`**, `bem_ref.mesh_from_geometry(geom, f, epw=8, h_max=0.020, h_rad=0.005, h_gap=None)`:
- BEM mesh: boxrad.post.bem_mesher.remesh_for_bem (planar patches, shared edge splits, Gabriel constraints, lattice + scipy Delaunay; curved facets under target kept), on `bem_geometry` (defaults below); epw 8; h_rad 5 mm; h_gap = g/3 within 2g for S6.
- **`bem_geometry` defaults:** solid linear deflection `bem_tol_m=2.5\times10^{-4}` m, angular deflection `bem_angular_deg=10°` (STEP/`read_step` only; FDTD stays 5°), flat radiator outlines `outline_tol_m=5\times10^{-5}` m (parametric and STEP `outline_deflection_m`).
- **v1 mesh criterion:** ``epw = 8`` (longest edge $\le \lambda/8$); validated by the C13b BEM-vs-analytic gate. Target edge $\min(\lambda/\text{epw}, h_{max})$; $h_{rad}$ on radiator triangles; $h_{gap}$ on triangles within $2g$ of another component (S6 only).
- Returns vertices, triangles, radiator id, $w_t$, and n_tri, n_dof, max aspect ratio.
- Tests (`tests/test_bem_mesh.py`, no bempp): closed mesh; per-radiator meshed area equals outline polygon area (shoelace, pose frame) to 1e-12; S1 memory dry run $\le 3$ GB (measured RSS model below).

**(3) Memory / time dry run (measured BEM solve, double precision):** `bem_ref.memory_estimate(mesh)` = $0.5\times10^9 + 140\,n_{\mathrm{vertices}}^2$ B; `bem_ref.time_estimate_s(mesh)` = $125\,(n_{\mathrm{tri}}/5120)^2$ s. Every gate script takes `--bem-dry-run`: build all BEM meshes at all frequencies, print `n_dof`, GB, and `t_est` per frequency, solve nothing. Solves above `--max-gb` (default 3) are skipped and printed as CHECK.

**(4) Solve wrapper** (reuse the C18(ii) path): `bem_ref.solve(mesh, f)` → $\langle p\rangle$ per radiator and `field(points)`. One cache file per case, `showcase/out/bem_cache/<case>.npz`, keyed by mesh sha + f; overwritten on key change.

**(5) `C9_TOL`** as in section 1.

**[iterate] 13a** — allowed commands, max 5 runs in total:
```
/Users/lane/miniconda3/envs/simenv/bin/python -m pytest proj/boxed_piston/tests/test_analytic_cap.py -q
```
```
/Users/lane/miniconda3/envs/simenv/bin/python -m pytest proj/boxed_piston/tests/test_bem_mesh.py -q
```

---

### 13b. C13b — cap on a sphere

**`numerics.test_motion`** (hidden; parametric/STEP only, box/baffle raise): `"axial"` (default) | `"uniform_normal"`. Verify it if it exists, otherwise add it:
- source and pickup weights $w_t=1$; $S_{eff}=\sum A_t$ (true area);
- the A7 $\dot v$ correction keeps $\hat n=\hat e$;
- recorded in meta.
- Test: on c09_dome, $\sum w_tA_t$ = radiating-triangle area (uniform) and = projected area (axial), each to 1e-14.

**Fixture `sphere_cap`** (`validation/step_fixtures.py`, OCP), built by **revolution** so the solid and the skin share one exact rim circle:
- Solid: revolve about z the face bounded by arc $[0,\theta_0]$, arc $[\theta_0,\pi]$ (radius a) and the axis segment → one solid with the sphere surface split at $\theta_0$ (A17 split-face rule).
- Skin: revolve the sector $a\le r\le a+0.1$ mm, $0\le\theta\le\theta_0$.
- a = 0.10 m, $\theta_0$ = 15° (cap radius 25.9 mm), center at the world origin, radiator `cap`, `axis` +z.
- Test: mesh3d classification succeeds; radiating-triangle area vs $2\pi a^2(1-\mu_0)$ within the chord bound.

**Gate (`showcase/step13b_c13b.py`, `c13b.npz`)**, FDTD h = 5 mm (ppw 22.9 at 3 kHz):
- **Gate, FDTD vs analytic, 0.1–3 kHz:** $e_z\le1\%$; field at θ = 0, 45, 90, 135, 180° ≤ 0.2 dB / 1°. Analytic z uses the exact cap area, FDTD its own $S_{eff}$; print the ratio.
- **Gate, BEM vs analytic** (same mesh, uniform_normal, 500 / 1000 / 3000 Hz): $e_z\le0.5\%$. This validates the new BEM path for 13c–13e.

---

### 13c. C14 — cylinder end-piston

**Fixture `c14_cyl`** (parametric): cylinder d 0.10 × L 0.50 m (L = 10a), axis +z, center at the origin; circle radiator **d 0.098 m** on the +z end (1 mm rigid rim; a full-face d 0.10 m radiator fails seating because the tessellated end-cap outline and the cap polygon differ by a sagitta).
- Test: meshed radiator area vs $\pi(0.049\ \mathrm{m})^2$ printed; imprint/mesh checks unchanged.

**Gate (`showcase/step13c_c14.py`, `c14.npz`)**, FDTD h = 5 mm, band 50–3000 Hz; BEM at ka = 0.1, 0.2, 0.3 plus the standard frequencies:
- **Gate:** FDTD vs BEM at `C9_TOL` ($e_z$, on-axis, directivity at θ = 0…180° in 45° steps).
- **Gate:** end correction from a least-squares fit $\operatorname{Im}z/(ka)=\delta/a+b\,(ka)^2$ over $ka\le0.3$, FDTD and BEM separately: $|\delta/a-0.6133|\le5\%$. L–S assumes a nonuniform aperture velocity, so a uniform piston may read slightly high (flanged analog +3.3%). If FDTD and BEM agree with each other but both miss, report it; Lane decides.

---

### 13d. C15 — c09_dome

A17 fixture, axial motion, $S_{eff}$ = projected area. FDTD h = 2.5 mm (depth 10 mm ≥ 3h). BEM on the same faceted mesh, Neumann data $v\,\hat e\cdot\hat n_t$.
- **Gate (`showcase/step13d_c15.py`, `c15.npz`):** `C9_TOL` for $e_z$, on-axis, directivity at θ = 0, 30, 60, 90° in the horizontal and vertical planes.

---

### 13e. C21 — platform and down-firing

| Case | FDTD | BEM | Directions at R = 2 m |
|---|---|---|---|
| S5 (S2 speaker on offset slab, free) | h = 5 mm | woofer driven | on-axis +y; 45° horizontal |
| S6 (woofer firing down, 30 mm above slab) | h = 5 mm | $h_{gap}=g/3=10$ mm; disjoint parts in one mesh | horizontal 0°, 45°; 45° up |

- Run `--bem-dry-run` first; Lane decides on any frequency that is over budget.
- **Gate:** $e_z$, the listed directions and directivity at `C9_TOL`.
- **Report (free, from these runs):** S6 z near the gap resonance (A7: 1.1–1.4 kHz), FDTD vs BEM.

## 3. Test commands (Lane, from `sim/`)

```
python -m pytest proj/boxed_piston/tests/test_analytic_cap.py proj/boxed_piston/tests/test_bem_mesh.py -q
```
Full suite before the 13e commit:
```
python -m pytest proj/boxed_piston/tests -q
```

## 4. Existing API (Cursor fills in during 13a)

- `boxrad/post/bem_ref.py`: Burton–Miller exterior Neumann, P1 pressure / DP0 Neumann data; `solve_neumann_bm(grid, k, vn_P0, rho, c)` assembles `0.5·I − D + (i/k)·W`, one dense `n_dof²` block.
- `h_target_from_frequency(f_hz, c, *, epw, h_max)`, `box_mesh(...)`, `BoxMeshCache`, `NeumannBmResult` with `zrad()`, `field_at`, `surface_pressure_at`, `transfer_at`.
- `bem_geometry(cfg, bem_tol_m=2.5e-4, bem_angular_deg=10, outline_tol_m=5e-5)` → `Geometry`; `mesh_from_geometry(...)` → `BemMeshData`; `memory_estimate(mesh)`, `time_estimate_s(mesh)`; `bem_mesh_to_grid(mesh)`; `solve(bem_mesh, f, *, rho, c, vn_P0)`.
- C18(ii) cache: `c09_bem_cache_path` / `save_c09_bem_cache` / `load_c09_bem_cache`; step-13 gates use `showcase/out/bem_cache/<case>.npz` (mesh-sha + `f` key).
- BEM surface mesher: `boxrad/post/bem_mesher.py` — `remesh_for_bem`, `FlatRadiator`, `Mesh3dRadiator`.
- `boxrad/validation/analytic.py`: `sphere_cap_z(ka, theta0)`, `sphere_cap_field(k, a, theta0, r, theta, *, rho, c, u0)`.
- `boxrad/validation/tolerances.py`: `C9_TOL` — on-axis 0.1 dB, directivity 0.3 dB, **`z_rel` = 0.02** (single-h gate at FDTD $h$); C9 Richardson `0.005` in comment only.
