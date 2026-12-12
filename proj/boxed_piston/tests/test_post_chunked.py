"""Step A2b-1: golden capture of current post-processing outputs.

Does NOT modify any file under boxrad/. Golden fixtures copied verbatim from
tests/test_result_api.py:62-100 (box_h5) and tests/test_result_frames.py:33-71 (s4_h5).
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from boxrad.config import (
    Band,
    Box,
    Config,
    Numerics,
    Output,
    Radiator,
    derive,
)
from boxrad.geomrec import GeomRecorder
from boxrad.geomrun import prepare_geom_run, step_geom
from boxrad.grid import Grid
from boxrad.post.kirchhoff import huygens_box_patches
from boxrad.recorder import resolve_huygens_offset
from boxrad.result import Result
from boxrad.runner import run

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SHOWCASE = CONFIGS / "showcase"
_GOLDEN = Path(__file__).resolve().parent / "data" / "a2b_golden.npz"
_N_STEPS = 220


# --- tests/test_result_api.py:40-59 (_tiny_probe_z helper) --------------------
def _tiny_probe_z(cfg: Config) -> float:
    derived = derive(cfg)
    grid = Grid(cfg, derived)
    assert grid.i_box is not None and grid.j_box is not None and grid.k_box is not None
    origin = (
        float(grid.x_vx[grid.i_box]),
        float(grid.y_vy[grid.j_box]),
        float(grid.z_vz[grid.k_box]),
    )
    off = resolve_huygens_offset(cfg)
    hy = huygens_box_patches(
        derived.realized_W,
        derived.realized_H,
        derived.realized_D,
        derived.h,
        origin,
        offset_cells=off,
    )
    z_min_out = float(np.max(hy.centers[:, 2]))
    return z_min_out + 2.5 * float(derived.h)


# --- tests/test_result_api.py:62-85 (_tiny_config) ---------------------------
def _tiny_config() -> Config:
    base = Config(
        box=Box(W=0.06, H=0.06, D=0.05),
        radiator=Radiator("circle", dims=[0.03], x_c=0.0, y_c=0.0),
        band=Band(f_min=20.0, f_max=4_000.0),
        numerics=Numerics(
            gap_cells=8,
            cpml_cells=8,
            ppw=8.0,
            cells_across_radiator=6,
            cell_budget=10**9,
            cfl_safety=0.99,
            n_transits=0.08,
        ),
        output=Output(path="", probes=[]),
    )
    z_probe = _tiny_probe_z(base)
    return Config(
        box=base.box,
        radiator=base.radiator,
        band=base.band,
        numerics=base.numerics,
        output=Output(path="", probes=[[0.0, 0.0, z_probe]]),
    )


# --- tests/test_result_api.py:88-100 (tiny_h5_run fixture) -------------------
@pytest.fixture(scope="module")
def box_h5(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One full derived-``n_steps`` run for physics checks (not step-truncated)."""
    cfg = _tiny_config()
    work = tmp_path_factory.mktemp("a2b_box")
    path = work / "out.h5"
    run(cfg, out_path=path, progress=False)
    with h5py.File(path, "r") as f:
        tail_db = float(f["meta"].attrs["tail_db"])
    assert tail_db < -40.0, (
        f"_tiny_config() FDTD tail_db={tail_db:.1f} dB; physics tests need tail_db < -40 dB"
    )
    return path


# --- tests/test_result_frames.py:33-41 (_load_showcase / _coarse helpers) ----
def _load_showcase(name: str) -> Config:
    return Config.from_json((SHOWCASE / name).read_text(encoding="utf-8"))


def _coarse(cfg: Config, *, h: float = 0.012, n_transits: float = 0.35) -> Config:
    c = copy.deepcopy(cfg)
    c.numerics.h_override = h
    c.numerics.n_transits = n_transits
    return c


# --- tests/test_result_frames.py:61-71 (s4_h5 fixture) -----------------------
@pytest.fixture(scope="module")
def s4_h5(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cfg = _coarse(_load_showcase("s4_tilted.json"))
    geom_run = prepare_geom_run(cfg)
    path = tmp_path_factory.mktemp("a2b_s4") / "s4.h5"
    rec = GeomRecorder(cfg, geom_run.derived, geom_run.gg, geom_run.geometry, geom_run.info, path)
    for n in range(_N_STEPS):
        step_geom(geom_run, n)
        rec.sample(geom_run.fields, n)
    rec.close()
    return path


def _outputs(path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with Result(path) as result:
        f_min, f_max = result.band
        freqs = f_max * np.array([0.2, 0.5, 0.9], dtype=np.float64)

        _, z = result.z(freqs)
        out["z"] = z

        theta = np.deg2rad(np.arange(0.0, 180.0 + 1e-9, 15.0))
        phi = np.deg2rad(np.arange(0.0, 345.0 + 1e-9, 15.0))
        th_grid, ph_grid = np.meshgrid(theta, phi, indexing="ij")
        th_flat = th_grid.ravel()
        ph_flat = ph_grid.ravel()
        out["directivity"] = result.directivity(th_flat, ph_flat, freqs)

        out["directivity_index"] = result.directivity_index(freqs)

        arc_theta = np.linspace(0.0, np.pi, 10)
        arc_points = np.column_stack(
            [np.sin(arc_theta), np.zeros_like(arc_theta), np.cos(arc_theta)]
        )
        out["field"] = result.field(arc_points, freqs, frame="world")

        kind = result._surface_kind()
        if kind == "wall_patches":
            out["surface_p"] = result.surface_p(freqs)
        else:
            pts = result.surface_points(frame="world")
            out["surface_p"] = result.surface_p(pts, freqs)

    return out


def _compare(ref: dict[str, np.ndarray], new: dict[str, np.ndarray], prefix: str) -> None:
    for key in ref:
        r = ref[key]
        n = new[key]
        if key == "directivity_index":
            diff = np.abs(n - r)
            assert np.all(diff <= 1e-10), (
                f"{prefix}{key}: max|diff|={np.max(diff):.3e} dB exceeds 1e-10 dB tolerance "
                f"(values: new={n}, ref={r})"
            )
            continue
        n_freqs = r.shape[0]
        for fi in range(n_freqs):
            denom = np.max(np.abs(r[fi]))
            ratio = np.max(np.abs(n[fi] - r[fi])) / denom if denom > 0 else np.max(np.abs(n[fi] - r[fi]))
            if not (ratio <= 1e-12):
                print(f"{prefix}{key}: freq_index={fi} ratio={ratio:.3e}")
            assert ratio <= 1e-12, (
                f"{prefix}{key}: freq_index={fi} ratio={ratio:.3e} exceeds 1e-12"
            )


def _golden_check(outputs: dict[str, np.ndarray], prefix: str) -> None:
    write = os.environ.get("BOXRAD_WRITE_GOLDEN") == "1"
    keyed = {f"{prefix}{k}": v for k, v in outputs.items()}
    if write:
        existing: dict[str, np.ndarray] = {}
        if _GOLDEN.exists():
            with np.load(_GOLDEN) as data:
                existing = {k: data[k] for k in data.files}
        existing.update(keyed)
        _GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        np.savez(_GOLDEN, **existing)
        return
    with np.load(_GOLDEN) as data:
        ref = {k: data[k] for k in keyed if k in data.files}
    assert set(ref) == set(keyed), f"missing golden keys for prefix {prefix!r}"
    ref_unprefixed = {k[len(prefix):]: v for k, v in ref.items()}
    _compare(ref_unprefixed, outputs, prefix)


def test_golden_box(box_h5: Path) -> None:
    outputs = _outputs(box_h5)
    _golden_check(outputs, "box_")


def test_golden_s4(s4_h5: Path) -> None:
    outputs = _outputs(s4_h5)
    _golden_check(outputs, "s4_")


# --- Step A2b-2: chunked kh_far_field vs frozen reference --------------------

from boxrad.post.kirchhoff import (  # noqa: E402
    SurfacePatches,
    _C128,
    _F64,
    _reflect_normals_z,
    _reflect_points,
    kh_far_field,
)


def _kh_far_field_ref(
    directions: np.ndarray,
    patches: SurfacePatches,
    p: np.ndarray,
    dpdn: np.ndarray,
    k: np.ndarray,
    *,
    image_plane_z: float | None = None,
) -> np.ndarray:
    """Frozen verbatim copy of kh_far_field (boxrad/post/kirchhoff.py:529-572, pre-A2b-2)."""
    directions = np.asarray(directions, dtype=_F64)
    directions = directions / np.linalg.norm(directions, axis=-1, keepdims=True)
    p = np.asarray(p, dtype=_C128)
    dpdn = np.asarray(dpdn, dtype=_C128)
    k = np.asarray(k, dtype=_F64)

    y = patches.centers
    n_hat = patches.normals
    areas = patches.areas
    if image_plane_z is not None:
        y_img = _reflect_points(y, float(image_plane_z))
        n_img = _reflect_normals_z(n_hat, float(image_plane_z))
        y = np.vstack([y, y_img])
        n_hat = np.vstack([n_hat, n_img])
        areas = np.concatenate([areas, areas])
        p = np.concatenate([p, p], axis=-1)
        dpdn = np.concatenate([dpdn, dpdn], axis=-1)

    D = directions.shape[0]
    F = k.shape[0]
    nd = directions @ n_hat.T  # (D, N)
    phase = np.exp(1j * k[:, np.newaxis, np.newaxis] * (directions @ y.T))

    integrand = (
        1j * k[:, np.newaxis, np.newaxis] * p[:, np.newaxis, :] * nd[np.newaxis, :, :]
        - dpdn[:, np.newaxis, :]
    )
    return np.sum(integrand * phase * areas[np.newaxis, np.newaxis, :], axis=-1) / (4.0 * np.pi)


def _random_patches(rng: np.random.Generator, n: int) -> SurfacePatches:
    centers = rng.uniform(-0.1, 0.1, size=(n, 3)).astype(_F64)
    normals = rng.normal(size=(n, 3)).astype(_F64)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    areas = rng.uniform(1e-6, 1e-4, size=n).astype(_F64)
    return SurfacePatches(centers=centers, normals=normals, areas=areas, h=0.01)


def test_kh_far_field_chunked_matches_ref() -> None:
    rng = np.random.default_rng(12345)
    N = 3001
    D = 97
    patches = _random_patches(rng, N)

    dirs = rng.normal(size=(D, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

    freqs = np.array([500.0, 5000.0, 20000.0], dtype=_F64)
    k = 2.0 * np.pi * freqs / 343.0

    p = (rng.normal(size=(3, N)) + 1j * rng.normal(size=(3, N))).astype(_C128)
    dpdn = (rng.normal(size=(3, N)) + 1j * rng.normal(size=(3, N))).astype(_C128)

    for image_plane_z in (None, -0.15):
        for max_elems in (1000, 1 << 22):
            ref = _kh_far_field_ref(dirs, patches, p, dpdn, k, image_plane_z=image_plane_z)
            new = kh_far_field(
                dirs, patches, p, dpdn, k, image_plane_z=image_plane_z, max_elems=max_elems
            )
            for fi in range(k.shape[0]):
                eq = bool(np.array_equal(new[fi], ref[fi]))
                diff = float(np.max(np.abs(new[fi] - ref[fi])))
                print(
                    f"image_plane_z={image_plane_z} max_elems={max_elems} fi={fi} "
                    f"array_equal={eq} max_abs_diff={diff:.3e}"
                )
                denom = float(np.max(np.abs(ref[fi])))
                ratio = diff / denom if denom > 0 else diff
                assert ratio <= 1e-12, (
                    f"image_plane_z={image_plane_z} max_elems={max_elems} fi={fi} "
                    f"ratio={ratio:.3e} exceeds 1e-12"
                )


def test_kh_far_field_memory_bounded() -> None:
    import tracemalloc

    rng = np.random.default_rng(999)
    N = 50000
    D = 400
    patches = _random_patches(rng, N)

    dirs = rng.normal(size=(D, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

    k = np.array([2.0 * np.pi * 1000.0 / 343.0], dtype=_F64)
    p = (rng.normal(size=(1, N)) + 1j * rng.normal(size=(1, N))).astype(_C128)
    dpdn = (rng.normal(size=(1, N)) + 1j * rng.normal(size=(1, N))).astype(_C128)

    tracemalloc.start()
    try:
        kh_far_field(dirs, patches, p, dpdn, k, image_plane_z=None, max_elems=1 << 17)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    peak_mib = peak / (1024.0 * 1024.0)
    print(f"peak traced memory = {peak_mib:.3f} MiB")
    assert peak_mib <= 32.0, f"peak traced memory {peak_mib:.3f} MiB exceeds 32 MiB bound"


# --- Step A2b-3a: column-block streaming of trace DFTs in post/transfer.py ---

import types  # noqa: E402

from boxrad.post.spectra import spectrum, spectrum_rows  # noqa: E402
from boxrad.post.transfer import (  # noqa: E402
    load_huygens_spectra_multi,
    wall_patches_transfer_at_frequencies,
)
from boxrad.post.zrad import causal_end_taper  # noqa: E402
from boxrad.source import velocity_pulse  # noqa: E402


# --- Frozen verbatim copy of load_huygens_spectra (pre-A2b-3a, lines 145-180) --
def _load_huygens_spectra_ref(
    path: Path,
    derived: object,
    f_hz: float,
) -> tuple[SurfacePatches, complex, np.ndarray, np.ndarray]:
    import h5py

    with h5py.File(path, "r") as f:
        centers = np.asarray(f["huygens/centers"][()], dtype=_F64)
        normals = np.asarray(f["huygens/normals"][()], dtype=_F64)
        areas = np.asarray(f["huygens/areas"][()], dtype=_F64)
        patches = SurfacePatches(centers, normals, areas, float(derived.h))  # type: ignore[attr-defined]
        t_p = np.asarray(f["huygens/times_p"][()], dtype=_F64)
        t_v = np.asarray(f["huygens/times_vn"][()], dtype=_F64)
        p_ts = np.asarray(f["huygens/p_face"][()], dtype=_F64)
        vn_ts = np.asarray(f["huygens/vn"][()], dtype=_F64)
        if "radiator" in f:
            t_rad = np.asarray(f["radiator/times_p"][()], dtype=_F64)
        else:
            t_rad = np.asarray(f["huygens/times_p"][()], dtype=_F64)
        v_rad = np.array(
            [
                velocity_pulse(float(t), derived.pulse_sigma, derived.pulse_t0)  # type: ignore[attr-defined]
                for t in t_rad
            ],
            dtype=_F64,
        )
    n_samp = p_ts.shape[0]
    win = causal_end_taper(n_samp)
    p_win = p_ts * win[:, np.newaxis]
    vn_win = vn_ts * win[:, np.newaxis]
    V = complex(spectrum(v_rad, t_rad, f_hz))
    p_face = np.asarray(spectrum_rows(p_win, t_p, f_hz), dtype=_C128)
    vn_face = np.asarray(spectrum_rows(vn_win, t_v, f_hz), dtype=_C128)
    return patches, V, p_face, vn_face


# --- Frozen verbatim copy of wall_patches_transfer_at_frequencies (pre-A2b-3a, lines 46-68) --
def _wall_transfer_ref(
    p_ts: np.ndarray,
    times_p: np.ndarray,
    f_arr: np.ndarray,
    *,
    source,
    derived: object,
) -> np.ndarray:
    from boxrad.post.transfer import load_radiator_velocity_spectrum

    f_arr = np.atleast_1d(np.asarray(f_arr, dtype=_F64))
    p_ts = np.asarray(p_ts, dtype=_F64)
    times_p = np.asarray(times_p, dtype=_F64).ravel()
    ncol = int(p_ts.shape[1]) if p_ts.ndim > 1 and p_ts.shape[0] else 0
    if p_ts.size == 0 or times_p.size == 0:
        return np.zeros((f_arr.size, ncol), dtype=_C128)
    win = causal_end_taper(int(p_ts.shape[0]))
    p_win = p_ts * win[:, np.newaxis]
    p_f = np.asarray(spectrum_rows(p_win, times_p, f_arr), dtype=_C128)
    out = np.empty_like(p_f)
    for i, f_hz in enumerate(f_arr):
        v_ref = load_radiator_velocity_spectrum(source, derived, float(f_hz))
        out[i] = p_f[i] / v_ref
    return out


def _make_synthetic_huygens_h5(
    path: Path,
    *,
    n: int,
    t_samp: int,
    dt: float,
    rng: np.random.Generator,
) -> None:
    import h5py

    centers = rng.uniform(-0.1, 0.1, size=(n, 3)).astype(np.float32)
    normals = rng.normal(size=(n, 3)).astype(np.float32)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    areas = rng.uniform(1e-6, 1e-4, size=n).astype(np.float32)
    times_p = (np.arange(t_samp, dtype=_F64) * dt)
    times_vn = times_p.copy()
    p_face = rng.normal(size=(t_samp, n)).astype(np.float32)
    vn = rng.normal(size=(t_samp, n)).astype(np.float32)
    times_rad = (np.arange(2000, dtype=_F64) * dt)

    with h5py.File(path, "w") as f:
        hy = f.create_group("huygens")
        hy.create_dataset("centers", data=centers)
        hy.create_dataset("normals", data=normals)
        hy.create_dataset("areas", data=areas)
        hy.create_dataset("times_p", data=times_p)
        hy.create_dataset("times_vn", data=times_vn)
        hy.create_dataset("p_face", data=p_face)
        hy.create_dataset("vn", data=vn)
        rad = f.create_group("radiator")
        rad.create_dataset("times_p", data=times_rad)


def test_huygens_multi_matches_ref(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 5003
    t_samp = 300
    dt = 1.0 / 40000.0
    path = tmp_path / "huygens.h5"
    _make_synthetic_huygens_h5(path, n=n, t_samp=t_samp, dt=dt, rng=rng)

    derived = types.SimpleNamespace(h=0.01, pulse_sigma=2e-5, pulse_t0=1.2e-4)

    f_grid = np.fft.rfftfreq(t_samp, dt)
    on_grid = float(f_grid[7])
    off_grid = on_grid + 0.37 * (f_grid[8] - f_grid[7])
    freqs = [on_grid, off_grid, 15000.0]

    patches_multi, V_multi, p_multi, vn_multi = load_huygens_spectra_multi(
        path, derived, np.asarray(freqs, dtype=_F64), col_block=7
    )

    for fi, f_hz in enumerate(freqs):
        _, V_ref, p_ref, vn_ref = _load_huygens_spectra_ref(path, derived, f_hz)
        assert V_multi[fi] == V_ref

        for name, new_arr, ref_arr in (
            ("p_face", p_multi[fi], p_ref),
            ("vn_face", vn_multi[fi], vn_ref),
        ):
            eq = bool(np.array_equal(new_arr, ref_arr))
            denom = float(np.max(np.abs(ref_arr)))
            diff = float(np.max(np.abs(new_arr - ref_arr)))
            ratio = diff / denom if denom > 0 else diff
            print(
                f"test_huygens_multi_matches_ref: f_hz={f_hz:.6f} {name} "
                f"array_equal={eq} max_abs_diff={diff:.3e} ratio={ratio:.3e}"
            )
            assert ratio <= 1e-12, (
                f"f_hz={f_hz:.6f} {name} ratio={ratio:.3e} exceeds 1e-12"
            )

    np.testing.assert_array_equal(
        np.asarray(patches_multi.centers), np.asarray(patches_multi.centers)
    )


def test_wall_transfer_blocks_match_ref(tmp_path: Path) -> None:
    import h5py

    rng = np.random.default_rng(7)
    n = 5003
    t_samp = 300
    dt = 1.0 / 40000.0
    path = tmp_path / "huygens.h5"
    _make_synthetic_huygens_h5(path, n=n, t_samp=t_samp, dt=dt, rng=rng)

    derived = types.SimpleNamespace(h=0.01, pulse_sigma=2e-5, pulse_t0=1.2e-4)

    f_grid = np.fft.rfftfreq(t_samp, dt)
    on_grid = float(f_grid[7])
    off_grid = on_grid + 0.37 * (f_grid[8] - f_grid[7])
    freqs = np.asarray([on_grid, off_grid, 15000.0], dtype=_F64)

    with h5py.File(path, "r") as f:
        p_ts = np.asarray(f["huygens/p_face"][()], dtype=np.float32)
        times_p = np.asarray(f["huygens/times_p"][()], dtype=_F64)

    new = wall_patches_transfer_at_frequencies(
        p_ts, times_p, freqs, source=path, derived=derived
    )
    ref = _wall_transfer_ref(p_ts, times_p, freqs, source=path, derived=derived)

    for fi in range(freqs.size):
        eq = bool(np.array_equal(new[fi], ref[fi]))
        denom = float(np.max(np.abs(ref[fi])))
        diff = float(np.max(np.abs(new[fi] - ref[fi])))
        ratio = diff / denom if denom > 0 else diff
        print(
            f"test_wall_transfer_blocks_match_ref: fi={fi} array_equal={eq} "
            f"max_abs_diff={diff:.3e} ratio={ratio:.3e}"
        )
        assert ratio <= 1e-12, f"fi={fi} ratio={ratio:.3e} exceeds 1e-12"


def test_huygens_multi_memory_bounded(tmp_path: Path) -> None:
    import tracemalloc

    rng = np.random.default_rng(999)
    n = 40000
    t_samp = 256
    dt = 1.0 / 40000.0
    path = tmp_path / "huygens_big.h5"
    _make_synthetic_huygens_h5(path, n=n, t_samp=t_samp, dt=dt, rng=rng)

    derived = types.SimpleNamespace(h=0.01, pulse_sigma=2e-5, pulse_t0=1.2e-4)
    f_grid = np.fft.rfftfreq(t_samp, dt)
    freqs = np.asarray([f_grid[3], f_grid[5], f_grid[9]], dtype=_F64)

    tracemalloc.start()
    try:
        _load_huygens_spectra_ref(path, derived, float(freqs[0]))
        _, ref_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    tracemalloc.start()
    try:
        load_huygens_spectra_multi(path, derived, freqs, col_block=4096)
        _, new_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    ref_mib = ref_peak / (1024.0 * 1024.0)
    new_mib = new_peak / (1024.0 * 1024.0)
    print(f"test_huygens_multi_memory_bounded: ref_peak={ref_mib:.3f} MiB new_peak={new_mib:.3f} MiB")
    assert new_mib <= 128.0, f"new peak {new_mib:.3f} MiB exceeds 128 MiB bound"
    assert new_peak < 0.4 * ref_peak, (
        f"new peak {new_mib:.3f} MiB not < 0.4 * ref peak {ref_mib:.3f} MiB"
    )


# --- Step A2b-3b: _prefetch_huygens shares one load across post calls -------


def test_prefetch_single_read(box_h5: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import boxrad.result as result_mod

    calls = {"n": 0}
    orig = result_mod.load_huygens_spectra_multi

    def counting(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(result_mod, "load_huygens_spectra_multi", counting)

    with Result(box_h5) as result:
        f_min, f_max = result.band
        freqs = f_max * np.array([0.2, 0.5, 0.9], dtype=np.float64)

        theta = np.deg2rad(np.array([0.0, 30.0, 90.0]))
        phi = np.deg2rad(np.array([0.0, 60.0, 180.0]))
        result.directivity(theta, phi, freqs)
        assert calls["n"] == 1, f"directivity triggered {calls['n']} loads, expected 1"

        result.directivity_index(freqs)
        assert calls["n"] == 1, f"directivity_index triggered another load ({calls['n']} total)"

        arc_theta = np.linspace(0.0, np.pi, 5)
        arc_points = np.column_stack(
            [np.sin(arc_theta), np.zeros_like(arc_theta), np.cos(arc_theta)]
        )
        result.field(arc_points, freqs, frame="world")
        assert calls["n"] == 1, f"field triggered another load ({calls['n']} total)"

        kind = result._surface_kind()
        if kind == "wall_patches":
            result.surface_p(freqs)
        else:
            pts = result.surface_points(frame="world")
            result.surface_p(pts, freqs)
        assert calls["n"] == 1, f"surface_p triggered another load ({calls['n']} total)"


# --- Step A3: extensible trace datasets stored uncompressed -----------------


def _assert_extensible_uncompressed(path: Path) -> None:
    huy_found = False
    surf_found = False
    with h5py.File(path, "r") as f:

        def visit(name: str, obj: object) -> None:
            nonlocal huy_found, surf_found
            if not isinstance(obj, h5py.Dataset):
                return
            if not obj.maxshape or obj.maxshape[0] is not None:
                return
            assert obj.compression is None, f"{name}: expected no compression, got {obj.compression}"
            assert obj.shuffle is False, f"{name}: expected shuffle disabled, got {obj.shuffle}"
            top = name.split("/")[0]
            if top == "huygens":
                huy_found = True
            elif top in ("surface", "box_surface"):
                surf_found = True

        f.visititems(visit)
    assert huy_found, "expected at least one extensible dataset under the Huygens group"
    assert surf_found, "expected at least one extensible dataset under the surface group"


def test_extensible_datasets_uncompressed_box(box_h5: Path) -> None:
    _assert_extensible_uncompressed(box_h5)


def test_extensible_datasets_uncompressed_s4(s4_h5: Path) -> None:
    _assert_extensible_uncompressed(s4_h5)
