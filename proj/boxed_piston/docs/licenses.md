# Dependency licenses (engineering screen)

**Not legal advice; engineering screen only.** This document records third-party
packages boxrad may depend on, how they are used, and the license posture we
target for new dependencies.

**Policy:** accept permissive licenses (MIT, BSD, Apache-2.0) or unmodified,
dynamically loaded LGPL only (e.g. Open CASCADE via cadquery-ocp-novtk). Prefer
in-house code when it can meet roughly 85% of the need. Record every new
dependency in this file after verification.

Re-verified 2026-12-10 for boxrad 0.3.0.

## In use / planned

Direct dependencies:

| Package | Extra | Installed version | License | Source |
| --- | --- | --- | --- | --- |
| numpy | base | 2.4.6 | BSD-3-Clause; wheels bundle OpenBLAS (BSD-3-Clause) and the GCC runtime (GPL-3.0-or-later WITH GCC-exception-3.1, use permitted from non-GPL code) | https://numpy.org/doc/stable/license.html |
| scipy | base | 1.17.1 | BSD-3-Clause; bundled Qhull (Qhull license, BSD-like) backs scipy.spatial.Delaunay in bem_mesher; GCC runtime as numpy | https://github.com/scipy/scipy/blob/main/LICENSES_bundled.txt |
| numba | base | 0.65.1 | BSD-2-Clause | https://github.com/numba/numba |
| h5py | base | 3.16.0 | BSD-3-Clause (bundles HDF5, BSD-style) | https://pypi.org/project/h5py/ |
| matplotlib | base | 3.10.9 | Matplotlib License (PSF-based) | https://matplotlib.org/stable/project/license.html |
| manifold3d | `[geom]` | 3.5.5 | Apache-2.0, no required deps. 4.0.0 released 2026-12-09 (same license) not adopted; pinned <4 | https://pypi.org/project/manifold3d/ |
| cadquery-ocp-novtk | `[cad]` | 8.0.1.1.0 | 8.0.1.1.0 (latest, released 2026-10-05). Apache-2.0 bindings; OCCT 8.0.1 LGPL-2.1 + OCCT-exception-1.0, used unmodified and dynamically loaded; NOTICE required. Bundled image/font libraries permissive or used under their non-GPL option | https://pypi.org/project/cadquery-ocp-novtk/ , https://github.com/Open-Cascade-SAS/OCCT |
| bempp-cl | `[bem]` | 0.4.2 | 0.4.2 (latest). MIT. Validation only; never `bempp_cl.api.shapes` (gmsh) | https://bempp.com/ |

Transitive dependencies:

| Package | Pulled in by | Version | License |
| --- | --- | --- | --- |
| llvmlite | numba | 0.47.0 | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception |
| meshio | (validation path) | 5.3.5 | MIT |
| pillow | matplotlib | 12.2.0 | MIT-CMU |
| kiwisolver | matplotlib | 1.5.0 | BSD-3-Clause |
| fonttools | matplotlib | 4.63.0 | MIT |
| contourpy | matplotlib | 1.3.3 | BSD-3-Clause |
| cycler | matplotlib | 0.12.1 | BSD-3-Clause |
| pyparsing | matplotlib | 3.3.2 | MIT |
| packaging | matplotlib | 26.2 | Apache-2.0 OR BSD-2-Clause |
| python-dateutil | matplotlib | 2.9.0.post0 | Apache-2.0 OR BSD-3-Clause |
| six | python-dateutil | 1.17.0 | MIT License |

### Libraries bundled in cadquery-ocp-novtk (unmodified, dynamically loaded; not used directly by boxrad)

- **Permissive:** zlib, zstd, liblzma, libpng, libjpeg, libtiff, libwebp/webpmux/sharpyuv, OpenEXR/Imath/Iex/IlmThread, Lerc (Apache-2.0), openjp2, openjph, jpegxr, lcms2, libdeflate, fmt, libc++ (Apache-2.0 WITH LLVM-exception).
- **Dual-licensed, used under the non-GPL option:** FreeImage (FreeImage Public License), FreeType (FreeType License), LibRaw (LGPL-2.1 / CDDL-1.0).
- **cadquery-ocp-proxy** 8.0.1.1.0: metadata-only proxy package pulled by the OCP wheel; contains no code.

Run `python tools/license_report.py` in an environment with the relevant extras
installed to print installed versions and bundled license file excerpts.

## Considered, not used

| Package | License | Why not |
| --- | --- | --- |
| shapely | BSD-3-Clause; bundles **GEOS** (LGPL-2.1) | Replaced by in-house geometry (`boxrad/geom`, planned) to minimize license surface |
| trimesh | MIT | Same; in-house mesh/IO instead |

vtk: not used; cadquery-ocp (VTK build) avoided because it pins vtk==9.6.2.

## Forbidden (do not add)

- **GPL family:** gmsh, pygmsh, pymeshlab (GPL-3.0), CGAL-based tools including pygalmesh, and similar copyleft mesh/CAD stacks unless explicitly re-approved.
- **Non-commercial / research-only:** Shewchuk Triangle (`triangle`, `meshpy`), TetGen, and anything with non-commercial or paid terms.
- **Unused full CAD stack:** `cadquery` (we use `cadquery-ocp-novtk` only for STEP).
- **Paid or non-commercial** packages of any kind.

---

*Not legal advice; engineering screen.*