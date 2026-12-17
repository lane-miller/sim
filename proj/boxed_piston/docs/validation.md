# boxrad validation (C1–C11)

The suite comprises eleven checks (C1–C11). Each gate had to pass before the
next stage was built (see the [brief](brief_v0.2.md) §5 for full definitions). C1
through C3 check the bare solver, C4 checks the Kirchhoff–Helmholtz (KH)
post-processing alone, C5 through C8 check the box and radiator against
analytic and self-convergence references, and C9 through C11 are independent
confirmations: boundary-element method (BEM), energy balance, and Huygens
decimation alias control at band edge.

Notation: $z$ is the dimensionless radiation impedance, $H = p/v$ is the
pressure transfer, and $L$ is the largest box side. $\Delta z$ errors are
absolute and dimensionless.

## Summary

| Check | What it tests | Reference | Gate | Result |
|---|---|---|---|---|
| **C1-perf** | Speed and memory vs grid size on the M1; Numba compile, thread scaling, dtype | — | Local envelope large enough (else a GPU backend first) | **PASS**: ~390 M cell-updates/s peak (375 M used for estimates); ~3.2× on 8 threads |
| **C2-dispersion** | Free-field point source on axis and diagonal: phase error vs ppw; long-run stability | Analytic (exact Yee dispersion) | Acceptable phase error at affordable ppw | **PASS**: matches Yee dispersion (mean lag within 5 %); ≈1°/λ axis lag at ppw 20; stability ratio ≪ 10⁻³ |
| **C3-cpml** | CPML reflection vs a very large domain; σ_max, α, thickness, gap; grazing incidence | Large-domain run | About −80 dB at f_min | **PASS**: −100 dB normal and oblique; low-frequency Z gap-converged to ≤ 0.5 % from 5 cells |
| **C4-kh** | KH over a closed box applied to analytic monopole and dipole fields; Huygens face-pressure rule | Analytic | No quadrature, normal, or sign errors | **PASS**: extinction ≤ 0.1 %; ~2nd order in h; Huygens 4-point cubic face p ≈ 0.1 / 0.2 / ≤ 0.2 % at 1 / 4 / 10 kHz |
| **C5-lowfreq** | 0.2 m cube, ⌀0.1 m centered circle, 20–1500 Hz; low-kL fit $\mathrm{Re}\,z = Ak^2(1+Bk^2)$, $\mathrm{Im}\,z = k\delta(1+Ck^2)$; gap ×2 run | Monopole: $\mathrm{Re}\,z \to (ka)^2/4$; $\delta/a \approx 0.61$–$0.85$ | G1 $\lvert A/(S/4\pi)-1\rvert \le 3\%$; G2 Im z > 0 and $0.55 \le \delta/a \le 0.90$; G3 gap ×2 change ≤ 2 % | **PASS**: G1 9×10⁻⁴; G2 δ/a = 0.787; G3 6.3×10⁻⁶ |
| **C6-baffle** | Baffle mode, ⌀0.1 m circle, 100–6000 Hz (ka ≤ 5.5); five-face Huygens + image KH; on-axis probes | Analytic baffled piston (z, on-axis H, $2J_1(x)/x$ pattern) | G1 low-ka $\lvert A/(S/2\pi)-1\rvert \le 2\%$; G2 $\max\lvert z-z_\mathrm{ref}\rvert \le 0.03$; G3 on-axis H ±0.3 dB / 5° at ka = 1, 3, 5, pattern ≤ 0.5 dB; tail ≤ −80 dB | **PASS**: G1 1.6×10⁻⁴; G2 0.0104; on-axis far field and probes ≤ 0.01 dB / 0.3°; directivity ≤ 0.043 dB; tail −151 dB |
| **C6-baffle-20k** | `configs/c06_baffle_20k.json`: C6 with f_max 20 kHz, ppw 12, cfl 0.7, `pickup_order` 2; ka ≤ 18.3; grid 122×122×26, 3262 steps. `c06_baffle.py --config … --ka 1 3 5 10 15 18 --orders 1 2` | As C6, plus the 1-D pickup error model (design §4.3), reported beside measured order 1 and order 2 | As C6; G3 also at ka = 10, 15, 18: directivity masked to ref ≥ −20 dB (≤ 0.5 dB) and null angles ≤ 1° | **PASS** (order 2): G1 3.7×10⁻⁴; G2 0.0110 (theory 0.0088); order 1 report-only 0.0334 (theory 0.0350; would fail 0.03); on-axis far field ≤ 0.02 dB / 0.8°; directivity ≤ 0.031 dB; nulls ≤ 0.18°; tail −141 dB. Near-field probe at ka 15, z = 9.3 mm is off by +3.1 dB because it sits next to the n = 2 on-axis null (report-only) |
| **C7-subcell** | Baffle mode: sub-cell radiator offsets; rectangle mask; circle resolution at 6 / 10 / 16 cells | Analytic baffled circle and rectangle (`post/reference.py`) | G1 offset change ≤ 0.01; G2 rect ≤ 0.03; G3 circle at 10 cells ≤ 0.02 ($ka_\mathrm{max} \approx 1.5$) | **PASS**: G1 0.0026; G2 0.0242; G3 0.0126 / **0.0065** / 0.0029 at 6 / **10** / 16 cells |
| **C8-convergence** | G1 baffle dispersion vs ppw ∈ {10, 15, 20, 30}; G2 box self-convergence at $h = L/N$, N ∈ {24, 36, 54}; G3 KH vs FDTD probes in the box gap | Analytic (G1); Richardson extrapolation (G2); FDTD probes (G3) | G1 ppw 20 ≤ 0.015; G2 $\max\lvert z_{36}-z_\infty\rvert \le 0.01$ and directivity ≤ 0.5 dB at kL = 2, 5, 10; G3 ≤ 0.2 dB / 2° | **PASS**: G1 0.0102 at f_max, order 1.96; G2 0.0080, Richardson p = 2.26, directivity ≤ 0.08 dB; G3 box KH probes ≤ 0.07 dB |
| **C9-bempp** | Box 0.20×0.15×0.25 m, 0.08×0.06 m rect off center, h = 5 mm, 50–3000 Hz: z, far field, probes, surface p | bempp-cl exterior Neumann Burton–Miller BEM (+ Richardson on both sides) | G0 sphere ≤ 0.01; G1x Richardson $\lvert z_{\mathrm{FDTD},\infty}-z_{\mathrm{BEM},\infty}\rvert \le 0.005$; G2 on-axis ≤ 0.3 dB / 5°, directivity ≤ 0.5 dB; G3 BEM mesh ≤ 0.005; G3-low ≤ 0.005; KH-norm ≤ 0.2 dB / 2° | **PASS**: G1x 0.0038; G1-report (default h) max 0.0251, from edge reactance, report only; on-axis ≤ 0.09 dB / 0.6°; directivity ≤ 0.26 dB; G3 0.003; G3-low 0.0027; KH-norm 0.01 dB / 0.02°; surface ≤ 0.43 dB (report) |
| **C10-power** | C9 box: radiator power vs Huygens flux vs far-field sphere integral; 12 log frequencies in [100 Hz, f_max] plus kL = 2, 5, 10 | Self-consistency ($W_\mathrm{rad} = \tfrac12\rho c S\,\mathrm{Re}\,z$) | G1 $\max\lvert W_H/W_\mathrm{rad}-1\rvert \le 2\%$; G2 $\max\lvert W_\mathrm{ff}/W_\mathrm{rad}-1\rvert \le 2\%$ | **PASS**: G1 $W_H$ 0.52 %; G2 $W_\mathrm{ff}$ 0.43 % (alias-aware decimation) |
| **C11-bandedge** | `configs/demo/bandedge_box.json` (200–800 Hz): V0 default numerics; V1–V8 diagnostic sweeps (decimation, band, pulse, n_transits, CPML) | Self-consistency at 600 / 700 / 750 / 800 Hz | **G1** $\max\lvert P_\mathrm{far}/P_\mathrm{face}-1\rvert \le 0.2\%$; **G2** $\max\lvert P_\mathrm{huyg}/P_\mathrm{face}-1\rvert \le 0.2\%$ on V0 | **PASS** (V0): $m{=}39$, alias $-107$ dB @ 800 Hz; far 0.0094 %, Huygens 0.0335 % |

Gates added in boxrad 0.3 for arbitrary geometry, planes, multiple radiators and STEP input. C1–C11 above are unchanged and stay green. Criteria and status are summarized in `design.md` §9.2; this section holds the measured numbers. Bracketed tags such as [A12] give the design-history source of each result.

## Conventions

- **z error**, against a reference $z_R$ (BEM or analytic):
  $$e_z=\max_f\frac{|z_F-z_R|}{|z_R|}.$$
  FDTD vs BEM passes at $e_z\le2\%$ **at a single h** [A18]. C9's criterion compares Richardson limits,
  $$|z_{F,\infty}-z_{B,\infty}|\le0.005,$$
  and is kept as a comment only. Single-h results include FDTD discretization error that the Richardson form removes, so the two criteria are not interchangeable.
- **Field tolerances** (`C9_TOL`, `boxrad/validation/tolerances.py`): on-axis ≤ 0.1 dB, directivity ≤ 0.3 dB, surface ≤ 0.5 dB.
- **Resolution:** BEM-gated cases (C13b, C14, C15, C21) gate at h = 2.5 mm and report h = 5 mm.
- **cfl:** parametric and STEP grids with cut cells run at cfl 0.7 (`auto_cutcell`); box, baffle and cut-free grids at 0.99. Exceptions are stated per gate.
- **BEM low bias.** Production BEM z reads **≈ 0.7–0.9 % low** [A19]. This matches the faceted area,
  $$\frac{S_{\text{BEM}}}{S_{\text{exact}}}\approx0.998\ \text{at 0.25 mm sag},\qquad z\propto S\ \text{at low }ka.$$
  Curved radiators show more bias than flat radiators with exact outlines. All FDTD-vs-BEM $e_z$ values below include it; it is not subtracted.
- **Power consistency** (standing check): Huygens flux vs $\tfrac12\rho c\,S\,\mathrm{Re}\,z$. At 3 kHz, h = 5 mm, auto cfl: S1 0.71 %, S4 0.55 %, S6 0.54 % [A14]. It grows as $(kh)^2$ (dispersion, not the floor).

---

## C12 Regression

**C12(a) box regression.** The C9 box and the demo configs (circle, racetrack) go through the new geometry builder and kernel and are compared with v0.2.0 outputs stored as `.npz`. Box and baffle configs keep the v0.2 radiator weights and index layout verbatim [A2]. **Result: bit-identical. Pass.**

**C12a″ (report).** s3p (the C9 box built as a parametric model) vs legacy C9, h = 5 mm [A7, A14]:

| Quantity | Max relative difference |
|---|---|
| z | 1.6e-7 |
| Power | 3.3e-6 |
| Directivity | 2.5e-5 dB |

The difference comes from exact clipped radiator weights replacing v0.2's float32-center supersampling; the s3p grid has zero cut cells.

**C12(b) STEP.** STEP c09 (OCP-written fixture) vs s3p (`showcase/step11b_c12b.py`), gate ≤ 1e-9 relative [A16]:

| Quantity | STEP vs s3p | STEP vs legacy C9 |
|---|---|---|
| z | 3.1e-16 | 1.6e-7 |
| Power | 8.7e-14 | 3.3e-6 |
| Directivity | 4.1e-16 | 2.5e-5 dB |

Not bit-identical because of mm→m round-off; STEP vs legacy reproduces C12a″. **Pass.**

Parity checks without stepping [A16]: s3p vertices exact, radiator weights 4.4e-20 on identical cells, α and β identical; S4 vertices and pose ≤ 3.5e-18, β ≤ 1.7e-14, radiator weights 9.3e-20; S5 and S6 cut-cell counts (0 and 4640), S_grid and S6 clearance (30 mm) identical between STEP and parametric.

---

## C13a Sphere, point source

Rigid sphere a = 50 mm, hidden test monopole 50 mm off the surface; probes in shadow, side and front, 16.7 mm off the wall, plus far field at 2 m [A12]. Reference: analytic series ($e^{+j\omega t}$)
$$\frac{p_{\text{scat}}}{Q}=j\omega\rho\,\frac{jk}{4\pi}\sum_n(2n+1)\frac{j_n'(ka)}{h_n^{(2)\prime}(ka)}\,h_n^{(2)}(kr_0)\,h_n^{(2)}(kr)\,P_n(\cos\gamma).$$
Series checks: incident part vs closed form ≤ 6e-15, rigid BC ≤ 2.4e-7, reciprocity ≤ 4e-16, truncation ≤ 4e-16.

**Method:** compare the scattering ratio $p_{\text{sphere}}/p_{\text{free}}$ (same source cell and probes, separate free-field FDTD run) with the analytic ratio. This cancels source-cell and dispersion error. h = 0.05/n m; probes on multiples of 1/60 m are cell centers at every n.

**Free-field tier** (h = 5 mm, 0.3–3 kHz) vs $j\omega\rho\,e^{-jkR}/(4\pi R)$: probes ≤ 0.098 dB / 0.48°; far field ≤ 0.064 dB / 0.08°; DI ≤ 0.0009 dB.

**Gate** (n = 9, h = 5.56 mm, ppw ≈ 20 at 3 kHz, cfl 0.7), limit 0.1 dB / 1°:

| | Worst at 0.3–3 kHz |
|---|---|
| Probes | 0.085 dB / 0.57° |
| Far field | 0.066 dB / 0.73° |

**Pass.**

**Finding: the small-cell floor acts as a compliant wall.** The floor adds volume $\Delta V$; as a wall offset $\delta_{eq}=\Delta V/A_{\text{wall}}$ it gives, to first order,
$$\frac{\partial p}{\partial r}+k^2\delta_{eq}\,p=0\quad\Rightarrow\quad\frac{j_n'}{h_n'}\to\frac{j_n'+k\delta_{eq}j_n}{h_n'+k\delta_{eq}h_n}.$$
With the measured $\delta_{eq}$ and no fitting, this reproduced 85–100 % of the cfl-0.99 error (P4 at 3 kHz: model +0.253 dB, FDTD +0.311 dB). cfl sweep at n = 9:

| cfl | δ_eq/h | Worst probe, 3 kHz |
|---|---|---|
| 0.99 | 0.0443 | 0.311 dB (fail) |
| 0.7 | 0.0025 | 0.085 dB |
| 0.5 | 0.00014 | 0.071 dB |

This set the rule cfl 0.7 on cut-cell grids (design §3.4).

## C13a-20k Sphere, point source to 20 kHz

Command: `python proj/boxed_piston/showcase/step10b2_c13a_c16.py --f-max 20000 --n 36` (≈ 13 min on the M1; reuses existing h5). Outputs `outputs/step10b2/c13a_f20k_n36.{json,png}`.

Setup as C13a with n = 36 (h = 1.389 mm, ppw 12.3 at 20 kHz). Sphere grid at auto cfl 0.7; the free run is forced to the same cfl (auto would give 0.99 on a cut-free grid, and the ratio needs equal dt). Probe P0 is dropped: `gap_cells` is one value for all sides, and P0 would make the free domain 400³. Cells: 18.9 M (sphere), 22.7 M (free); stepping 347 s + 386 s.

Three tiers: analytic series; exact Yee dispersion; FDTD.

| Gate | Criterion | Measured |
|---|---|---|
| G1 ratio vs exact, f ≤ 6 kHz | ≤ 0.1 dB / 1° | 0.038 dB (far +z, 6 kHz) / 0.39° (far −z, 6 kHz) |
| G2 ratio level vs exact, 0.3–20 kHz | ≤ 1.0 dB | 0.74 dB (far −z, 20 kHz) |
| G3 free-field phase vs Yee along each probe direction, 0.3–20 kHz | ≤ 0.5° | 0.20° (P2, 20 kHz) |

Pass.

Report only (20 kHz): ratio phase worst 10.6° (P4) on probes and 21.1° (far −z) in the far field. Free-field level +0.23 dB at P1/P3 (equivalent oblique directions), −0.015 dB on axis: single-cell source anisotropy, cancels in the ratio.

Finding: the ratio cancels dispersion only for paths with the same direction. The free-field FDTD phase follows $-\varepsilon(\mathbf u)\,kL$, with $\varepsilon(\mathbf u)=\tilde k/k-1$ from the exact Yee relation
$$\frac{\sin^2(\omega\Delta t/2)}{(c\,\Delta t)^2}=\sum_i\frac{\sin^2(\tilde k\,u_i h/2)}{h^2},$$
to 0.2° at 20 kHz (P4: −32.46° vs −32.52°). Creeping paths into the shadow run obliquely (ε ≈ 0.5% vs 0.93% on axis), so the shadow ratio leads (P4 +10.6°). The far-field ratio also carries the sphere run's ≈ 0.19 m path inside its Huygens box; the free run's box hugs the source. These errors scale as f³. Front and side entries follow the axis-ε shift $R_{\text{FDTD}}(f)\approx R\big(f(1+\varepsilon)\big)$ (far +z 0.016 dB / 0.7°, P2 0.015 dB / 0.2°). Levels hold to 0.74 dB across the band; shadow and absolute phase above ≈ 6 kHz are a documented limit, as in design §3.1.

---

## A6c M vs BEM (full-band path)

Setup: `configs/showcase/m_cyl.json`: parametric cylinder d 0.20 × L 0.30 m, circular radiator d 0.13 m on the +z end; band 50 Hz–20 kHz, ppw 12 at f_max → h = 1.429 mm; grid 192×192×262 (9.66 M cells), 8111 steps, stepping 196 s. Pickup order resolved [2], source "default".

BEM: bempp-cl Burton–Miller, epw 8 at each solve frequency, h_rad 5 mm, far field at 2 m, θ = 0, 45, 90, 135, 180° in the x–z plane. Script `showcase/a6c_m_bem.py` (FDTD and BEM in separate invocations: `--fdtd-only`, then `--reuse-fdtd`; 5 kHz needs `--max-gb 4.5`).

| f | ka | BEM n_tri | \|z\| FDTD | \|z\| BEM | e_z | On-axis | Directivity max |
|---|---|---|---|---|---|---|---|
| 3 kHz | 3.6 | 5034 | 0.99117 | 0.98958 | 0.44 % | 0.013 dB / 0.07° | 0.063 dB (90°) |
| 5 kHz | 6.0 | 10000 | 1.05099 | 1.05059 | 0.13 % | 0.011 dB / 0.15° | 0.113 dB (180°) |

Gates: e_z ≤ 2 %, on-axis ≤ 0.1 dB, directivity ≤ 0.3 dB (C9_TOL); pickup order == [2]. On-axis phase is report only. **Pass.**

e_z is below the 0.7–0.9 % curved-geometry BEM bias, consistent with a flat radiator with an exact outline; the 2–20 kHz range above the BEM frequencies is covered analytically by C6-baffle-20k and C13a-20k.

```
python proj/boxed_piston/showcase/a6c_m_bem.py --fdtd-only
python proj/boxed_piston/showcase/a6c_m_bem.py --reuse-fdtd --bem-freqs 3000,5000 --bem-epw 8,8 --max-gb 4.5
```

---

## C13b Cap on a sphere

a = 0.1 m, cap half-angle θ₀ = 15°, `uniform_normal` motion; STEP fixture `sphere_cap` [A18, A19]. Reference: Morse & Ingard §7.2,
$$z_{\text{cap}}=-\frac{j}{1-\mu_0}\sum_n\frac{2n+1}{2}\,I_n^2\,\frac{h_n(ka)}{h_n'(ka)},\qquad I_n=\frac{P_{n-1}(\mu_0)-P_{n+1}(\mu_0)}{2n+1},\qquad\mu_0=\cos\theta_0 .$$
N = 2000 (series converges as $N^{-2}$). Checks: θ₀ = π gives the pulsating sphere to 1e-12; Re z equals the far-field power sum to 1e-10.

**FDTD vs analytic** (gate at h = 2.5 mm: e_z ≤ 1 %, far field ≤ 0.2 dB / 1°):

| | h = 5 mm (ppw 23) | h = 2.5 mm (ppw 46) |
|---|---|---|
| e_z 100 Hz / 1 kHz / 3 kHz | 0.85 / 0.94 / 1.76 % | 0.097 / 0.12 / 0.29 % |
| Far field worst (3 kHz) | 0.17 dB / 1.10° | 0.045 dB / 0.19° |

Observed order 2.6 at 3 kHz; the low-f excess falls 8.8× per halving. **Pass at h = 2.5 mm.** h = 5 mm is reported (within the 2 % single-h z gate; the 1.10° phase is above 1°).

**BEM vs analytic** (validates the BEM path; gate: field ≤ 0.1 dB / 1°, e_z ≤ 1 % with a refinement trend):

| | Result |
|---|---|
| Field | ≤ 0.025 dB / 0.7° |
| e_z at 500 Hz, h_rad 5 → 2.5 mm | 0.92 → 0.68 %, flat in f, BEM low |

The remainder matches the faceted area, $S_{\text{BEM}}/S_{\text{exact}}=0.99784$. **Pass.** This is the measurement behind the BEM low bias above.

---

## C14 Cylinder end-piston

Cylinder d 0.10 × L 0.50 m, piston d 0.098 m on the +z end (1 mm rigid rim; a full-face radiator fails seating) [A18, A20]. BEM 3.5–4.2k triangles.

| f | e_z, 5 → 2.5 mm | On-axis dB, 5 → 2.5 mm | Directivity dB, 5 → 2.5 mm |
|---|---|---|---|
| 109 Hz | 1.30 → 0.78 % | 0.014 → 0.013 | 0.003 → 0.002 |
| 1 kHz | 1.84 → 1.22 % | 0.073 → 0.053 | 0.016 → 0.015 |
| 2 kHz | 1.97 → 1.41 % | 0.165 → **0.115** | 0.088 → 0.062 |
| 3 kHz | 0.89 → 0.60 % | 0.091 → 0.060 | 0.280 → 0.082 |

**End correction** at low ka, gate $|\delta_F-\delta_B|/\delta_B\le2\%$: 0.77 % at h = 2.5 mm, pass. Report only vs Levine–Schwinger δ/a = 0.6133: BEM 0.6488 (+5.8 %), FDTD 0.6538 (+6.6 %). The offset is expected: L–S treats an open pipe with nonuniform aperture velocity, and a uniform rigid piston has a larger end correction. BEM $\mathrm{Re}\,z/\big((ka)^2/4\big)$ at ka = 0.1: 1.003.

**Status: accepted (Lane) with one exception.** On-axis 0.115 dB at 2 kHz exceeds 0.1 dB. It converges in h, sits on the flank of the |z| peak near 2.4 kHz, and moved by only 0.015 dB with BEM epw 12. All other criteria pass; e_z includes the BEM low bias.

---

## C15 BEM on CAD (3-D radiator)

STEP `c09_dome`: spherical-cap dome a = 25 mm, depth 10 mm, fused to the c09 front face; `axial` motion [A17, A21]. BEM 2.5–4.3k triangles; $S_{\text{BEM}}/S_{\text{exact}}=0.99873$, $S_{\text{FDTD}}/S_{\text{exact}}=0.99974$.

Geometry tier (h = 5 mm): $\sum a_{r,c}$ = rim-polygon area = S_exact to 1e-15; the rim is a uniform 158-gon on r = a to 1e-9 m; the polygon deficit equals the segment sum,
$$\pi a^2-\sum a=\sum_i\tfrac{a^2}{2}(\theta_i-\sin\theta_i),$$
to 2.4e-18 m² (gated relative to $\pi a^2$).

| f | e_z, 5 → 2.5 mm | On-axis dB, 5 → 2.5 mm | Directivity dB, 5 → 2.5 mm |
|---|---|---|---|
| 300 Hz | 1.53 → 1.41 % | 0.025 → 0.019 | 0.010 → 0.007 |
| 1 kHz | 1.44 → 1.28 % | 0.087 → 0.059 | 0.099 → 0.067 |
| 2 kHz | 1.10 → 0.95 % | 0.055 → 0.026 | 0.100 → 0.078 |
| 3 kHz | 1.14 → 0.72 % | 0.007 → 0.028 | 0.152 → 0.087 |

e_z barely moves with h: it is dominated by the BEM low bias (≈ 0.9 %), not FDTD error. **Pass at both h** (gated at 2.5 mm; at 5 mm the dome is shallower than 3h and the depth warning fires).

---

## C16 Convergence

C13a at n = 6, 9, 12, 18 (h = 8.33, 5.56, 4.17, 2.78 mm; ppw 13.7–41 at 3 kHz), cfl 0.7, plus sub-cell shifts of the whole geometry [A12].

| Criterion | Gate | Result |
|---|---|---|
| Observed order | ≥ 1.5 | 1.82 (pairwise 1.99, 1.70, 1.76) |
| Shift spread, 3 kHz | ≤ 0.3 % | 0.12 % |

**Pass.** At cfl 0.99 both failed (order 1.17, spread 0.90 %); the error tracked δ_eq/h over the shifts with r = 0.99.

---

## C17 Stability

Discrete energy, float64 around the production step [A11]:
$$E=\frac{h^3}{2}\Big[\sum_c\frac{\tilde\beta_c\,p_c^2}{\rho c^2}+\rho\sum_f\alpha_f\,u_f^{n-\frac12}u_f^{n+\frac12}\Big].$$

| Case | Setup | Result |
|---|---|---|
| (a) closed soak | Free-field config with `cpml_sides` all False (all faces rigid), floor on, 2×10⁵ steps | Drift 1.5e-7 (bounded) |
| (b) floor off | Same, unfloored | Blows up in 3 steps (documents the need for the floor) |
| (c) open S4, S6 | Production configs, auto cfl | Energy decays; `pass_growth` passes |

`showcase/step10a_c17_soak.py`; `--skip-closed` reruns (c) only.

**(c) criterion** [A14]: `pass_growth`, the least-squares rise of window rms over the last 50 % of the run, ≤ +1 dB. Monotone decay (`non_increasing_windows`) is report-only.

| | Tail re peak | Notes |
|---|---|---|
| S6, cfl 0.7 | −215 dB | — |
| S4, cfl 0.99 | −213 dB | Kept as `c17_s4_cfl099.h5` |
| S4, cfl 0.7 | −148 dB, flat (−0.04 dB over the last half) | Bound states, below |

**Bound states above the band** (S4, cfl 0.7). The residual is AC at −155 to −157 dB, entirely at 45.4–45.7 kHz. With $X=\lambda^2\mu$ for eigenvalue μ of $\tilde B^{-1}L$, the open-grid band top is $X=4\,\text{cfl}^2$, i.e.
$$f_{\text{top}}=\frac{\arcsin(\text{cfl})}{\pi\Delta t}=41.9\ \text{kHz}.$$
Power iteration at cfl 0.7 gives S4 X = 2.347 > 1.96 ($f_X$ = 47.2 kHz; S6 X = 2.454); at cfl 0.99, S4 X = 3.909 < 3.920. Modes between $f_{\text{top}}$ and $f_X$ cannot reach the CPML; the scheme is lossless and E is positive-definite, so round-off-seeded energy stays bounded. At ≈ 15 × f_max and −156 dB re peak, it aliases to ≈ 4.5 kHz after ×17 decimation, outside 50–3000 Hz. **No effect on results. Pass.**

---

## C18 Oblique radiator

S4 = the C9 box rotated by $R_z(37°)R_x(20°)$, vs s3p (the same box, axis-aligned) [A7, A11, A13, A14].

**(i) S4 vs s3p (report only).** s3p is not an exact reference: it carries the v0.2 radiator-edge reactance excess (C9).

| h, cfl | Re z | Im z | Far field |
|---|---|---|---|
| 5 mm, 0.99 | 1.5 % | 5.9 % | 0.01 dB @ 500 Hz → 0.3 dB @ 3 kHz |
| 2.5 mm, 0.99 | 0.8 % | 1.87 % (flat with h) | 0.015 dB |
| 5 mm, 0.7 | 0.38 % | 4.4 % | — |

**(ii) Gate vs BEM** (`showcase/step10a2_c18_bem.py`): C9 box, 0.3–3 kHz, Burton–Miller, epw 12, h_max 20 mm, radiator h_rad 7.5 mm; BEM self-check epw 12 vs 18 ≤ 0.37 %. Gates: $e_z(\text{S4})\le e_z(\text{s3p})+0.01$ at every f at both h; S4 on-axis ≤ 0.2 dB at h = 2.5 mm.

| | e_z max | Im z bias vs BEM | On-axis max |
|---|---|---|---|
| s3p, 5 mm | 2.6 % | +1.9 to +2.6 % | 0.09 dB |
| s3p, 2.5 mm | 1.5 % | +1.1 to +1.5 % | 0.06 dB |
| S4, 5 mm, cfl 0.99 | 1.83 % | −1.4 to +0.4 % | 0.06 dB |
| S4, 2.5 mm, cfl 0.99 | 1.04 % | +0.1 to +1.0 % | 0.044 dB |
| **S4, 5 mm, cfl 0.7** | **0.53 %** | — | ≤ 0.042 dB |
| **S4, 2.5 mm, cfl 0.7** | **0.96 %** | — | ≤ 0.042 dB |

**Pass** at both cfl. At 3 kHz, cfl 0.7: Re/Im error +0.16 / −0.50 % (5 mm), +0.19 / +0.52 % (2.5 mm). s3p agrees with BEM in Re z to ≤ 0.5 %; its error is a reactance excess falling about first order in h. The C18(i) discrepancy was mostly s3p's error.

**BEM radiator refinement** (report only; Im z at h_rad = 10 / 5 / 2.5 mm):

| f | 10 mm | 5 mm | 2.5 mm | Richardson |
|---|---|---|---|---|
| 300 Hz | 0.16364 | 0.16443 | 0.16467 | 0.16478 |
| 1 kHz | 0.54486 | 0.54750 | 0.54840 | 0.54887 |

The production BEM (h_rad 7.5 mm) reads Im z low by ≈ 0.44 % of |z| (Re z unchanged to 0.1 %). Corrected low-f Im bias of S4: −0.2 % at 5 mm, +0.5 % at 2.5 mm, the same at both cfl. Since lowering cfl did not change it, it is not floor compliance; the likely source is the O(h) tilted-pickup reactance term (design §4.3). Within the 1 % band; not pursued.

**Note:** these S4 runs predate the exact S4 config [A16]. Radiator weights differ by ≤ 2.7e-5 m² over a few rim cells, so results should shift only at the 1e-5 level. Rechecking with the exact config is in the [L] backlog.

---

## C19 Rigid planes

**C19(A) analytic** [A9]. Hidden test monopole above a floor, floor + wall, and corner; reference = source + image sum; production image KH (patch expansion), no scale fitting; h = 5 mm, 0.3–3 kHz; gate 0.1 dB / 1°.

| | Worst |
|---|---|
| Far field | 0.056 dB / 0.36° |
| Near field | 0.011 dB / 0.06° |

**Pass.**

**C19(B′) symmetry** [A8, A9]. `c19_sym_full` (C9 box re-centered under the radiator) vs its half (plane x− at 0) and quarter (x−, y−). Gate 1e-5 relative (float32 with left-to-right divergence is symmetric only to round-off); DI compared after removing $10\log_{10}2^{n_p}$.

| | Half vs full | Quarter vs full |
|---|---|---|
| z | ~1e-17 (bit-identical) | ~6e-8 |
| Directivity / field | 1.1e-15 | 1.3e-7 / 4.4e-7 |
| DI residual | 1e-16 dB | 4e-7 dB |

**Pass.** Power consistency through the open faces passes for half, quarter and S2.

**C19(B) mirror-and-sum** [A10]. S2-free box on a floor plane vs free-field box plus its mirror image, both woofers driven, time domain.

| | Relative difference |
|---|---|
| p_avg | 1.7e-8 |
| Probes | 3.8e-7 |
| Far field | 1.6e-5 dB / 4e-5° |

**Pass** (round-off level). Probe coordinates must be cell centers: face coordinates snapped to different cells in the two grids (3.7 % before the fix).

**Report: S2 vs S2-free** (h = 5 mm) [A8, A9]. Re z ratio at 50 Hz: 3.51 vs 3.67 from the compact-monopole image sum $1+\sum_m\operatorname{sinc}(kd_m)$. On-axis gain over free field (horizontal, local +y) at 50 / 80 / 120 / 200 Hz: 10.3 / 7.0 / −8.0 / 10.4 dB. The image formula $20\log_{10}|2(1+e^{-jkL})|$ misses with the geometric L = 1.1 m and matches within 0.3 dB at 50, 80 and 200 Hz with $L_{\text{eff}}$ = 1.37 m (the box blocks the direct woofer–wall path). S2 vs BEM is in the [L] backlog.

---

## C20 Multiple radiators

S2-free woofer + tweeter, h = 5 mm, one file per driven radiator [A10].

| Check | Criterion | Result |
|---|---|---|
| (i) radiator-0 run vs single-radiator file | Bit-identical or ≤ 1e-12 | Bit-identical (max abs diff 0). Pass |
| (ii) reciprocity $Z_{01}$ vs $Z_{10}$ | Report | 7.5e-8 relative (float32) |
| (iii) KH power of the summed field vs $\tfrac12\mathrm{Re}(U^{\mathsf H}ZU)$, U = (1, 1), (1, −1) | Report | ≤ 0.46 % at f_max, growing as $(kh)^2$ |

Reciprocity holds because pickup weights equal source weights. **Low-f mutual check** (d = 0.15 m), $\mathrm{Re}\,z_{10}/\mathrm{Re}\,z_{00}$ vs $\sin kd/kd$:

| f | FDTD | $\sin kd/kd$ |
|---|---|---|
| 50 Hz | 0.995 | 0.997 |
| 200 Hz | 0.941 | 0.950 |
| 300 Hz | 0.879 | 0.891 |

The ratio is not expected to match exactly: the radiators are finite pistons on a box, not compact sources in free space. Mutual impedances remain flagged `mutual_status = "recorded_unvalidated"`.

---

## C21 Product on a platform

BEM drives the gated radiator only; other radiators are rigid, as in the FDTD run. Hard check: $|S_{\text{BEM}}/S_{\text{exact}}-1|\le0.5\%$ [A22]. BEM is capped at 2 kHz (3 kHz needs > 3.3 GB).

**S5: S2 speaker on an offset slab, woofer driven.** BEM 6.4k triangles, 1.9 GB. At h = 2.5 mm, 300 Hz–2 kHz:

| | Result |
|---|---|
| e_z | ≤ 0.70 % |
| Levels | ≤ 0.086 dB |
| Directivity | ≤ 0.127 dB |

**Pass.** Flat radiators with exact outlines show a smaller BEM bias than the curved cases.

**S6: down-firing woofer, 30 mm gap, disjoint parts.** BEM h_gap = 10 mm within 60 mm of the gap, 8.1–8.6k triangles, ≤ 3.1 GB.

| f | e_z, 5 / 2.5 / 1.67 mm | Richardson $z_\infty$ vs BEM | After α-scaling |
|---|---|---|---|
| 300 Hz | 1.24 / 0.87 / 0.78 % | 0.67 % | — |
| 1 kHz | 2.69 / 2.21 / 2.06 % | 1.8 % | 1.47 % |
| 1.25 kHz | 2.68 / 2.32 / 2.28 % | 2.2 % | 1.26 % |
| 2 kHz | 4.74 / 3.78 / 3.57 % | 3.3 % | 1.47 % |

Directivity ≤ 0.135 dB; levels ≤ 0.20 dB.

**Status: accepted (Lane) as a documented exception.** The FDTD is converged in h: the gap-resonance peak is at 1141.7 Hz at all three h, and |z| changes < 0.3 % from 2.5 to 1.67 mm. The residual is a gap-resonance frequency offset: scaling the FDTD frequency axis by α = 0.9906 brings the worst e_z from 3.6 % to 1.47 %. Likely cause: BEM gap elements of 10 mm (g/3), not refinable within 3.3 GB. **Unverified.** A finer BEM gap mesh is in the [L] backlog.

---

## Summary of accepted exceptions and report-only items

| Gate | Item | Value | Basis |
|---|---|---|---|
| C14 | On-axis at 2 kHz, h = 2.5 mm | 0.115 dB (limit 0.1) | Converging in h; flank of the impedance-magnitude peak near 2.4 kHz |
| C21 S6 | e_z at 2 kHz, h = 2.5 mm | 3.78 % (limit 2 %) | FDTD converged; ≈ 0.9 % frequency offset, likely BEM gap mesh |
| All BEM gates | BEM low bias | ≈ 0.7–0.9 % | Faceted area; included, not subtracted |
| C18(i), C12a″, C14 L–S, C20(ii)/(iii), S2 vs S2-free | — | Report only | Reference not exact or not a like-for-like problem |
| C20 | Mutual impedance | Unvalidated | Flagged in file meta |

## What the results mean for users

- **Radiation impedance:** about 1 % $|\Delta z|$ at $f_\mathrm{max}$ for
  ppw 20, falling as $(f/f_\mathrm{max})^2$ (C8). At 10–12 cells across the
  radiator's short side there is about 1.5–2.6 % excess edge reactance in
  Im z, which shrinks with resolution (C7, C9). The same summary is stored in
  every result file under `/meta/accuracy/notes`.
- **Far field and directivity:** within 0.1 dB of the converged result in the
  box (C8) and within 0.26 dB of BEM (C9).
- **Energy:** radiator, Huygens, and far-field power agree within 0.43 % (far
  field, primary) up to kL 10 (C10). Direct Huygens flux $\tfrac12\mathrm{Re}\sum
  p\,v_n^*$ carries an $O((kh)^2)$ discrete-product error: ≈0.5 % at $f_\mathrm{max}$
  at ~23 ppw (C10), ≈0.03 % at ~71 ppw (C11). The 1.04 % reported before 0.2.0
  included decimation aliasing, fixed by alias-aware decimation.
- **Low frequency:** the monopole limit and end correction are reproduced
  (C5, C6). The CPML does not bias low-frequency Re z at the default α (C3,
  C5 G3).

## Rerunning the checks

Install boxrad first (from `sim/`: `python -m pip install -e proj/boxed_piston`).
Run the scripts from `proj/boxed_piston/`; they locate their configs relative
to the script, so other working directories also work. Each script prints
progress and gate lines and writes `validation/results/<check>_<UTC stamp>.json`
(plus PNGs unless `--no-plot`). It returns exit code 0 only if every gate
passes. On macOS, long scripts keep the machine awake with `caffeinate`.

Flags common to C5–C10:

| Flag | Effect |
|---|---|
| `--out DIR` | Results directory (default `validation/results/`) |
| `--no-plot` | Skip PNGs |
| `--ram-gb X` | RAM limit for the pre-flight check (default 5 GiB ≈ 5.37) |
| `--keep-h5` | Keep FDTD HDF5 under `outputs/<check>_<stamp>/` (default: a temporary directory, removed afterward) |

| Check | Command | Notes |
|---|---|---|
| C1 | `python validation/c01_perf.py [--quick]` | `--sizes`, `--threads`, `--steps` |
| C2 | `python validation/c02_dispersion.py [--quick]` | `--f-ref`, `--ppw`, `--stability-steps` |
| C3 | `python validation/c03_cpml.py [--quick]` | `--only NAME` runs one variant |
| C4 | `python -m pytest tests/test_kirchhoff.py` | C4 lives in the unit tests |
| C5 | `python validation/c05_lowfreq.py` | Config `configs/c05_lowfreq.json` |
| C6 | `python validation/c06_baffle.py` | Config `configs/c06_baffle.json`; `c06_diag.py` is an optional diagnostic |
| C7 | `python validation/c07_subcell.py` | Configs `configs/c07_*.json` |
| C8 | `python validation/c08_convergence.py` | Configs `configs/c08_g1_baffle.json`, `configs/c08_g2_box.json` |
| C9 | `python validation/c09_bempp.py --h-refine` | **Requires bempp-cl.** `--h-refine` adds FDTD at 2.5 mm and 5/3 mm and is needed for gate G1x. BEM solutions are cached per frequency in `validation/results/bem_cache/`; `--no-reuse-bem` forces a re-solve |
| C10 | `python validation/c10_power.py` | Config `configs/c09_box.json` (forces `h_override = 5 mm`) |
| C11 | `python validation/c11_bandedge.py` | Config `configs/demo/bandedge_box.json`; gated on V0 only (V1–V8 report) |

**bempp-cl** is needed only for C9 and `tests/test_bem_ref.py`. Install it
with the optional extra, from `sim/`:
`python -m pip install -e "proj/boxed_piston[bem]"`. The reference
environment is the conda env `simenv`, which has Numba and bempp-cl. BEM
data from bempp (time convention $e^{-i\omega t}$) is conjugated to
$e^{+j\omega t}$ in `boxrad/post/bem_ref.py`.

To list kept validation outputs under `outputs/`, run
`python validation/clean_outputs.py`; add `--yes` to delete them.

Unit tests: `python -m pytest tests -m "not slow"` (fast set) or
`python -m pytest tests` (everything).
