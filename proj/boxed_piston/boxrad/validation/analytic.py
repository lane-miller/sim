"""Analytic acoustics references (validation-only; not public API surface)."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import eval_legendre, spherical_jn, spherical_yn

_F64 = np.float64
_C128 = np.complex128


def monopole_free(
    points: np.ndarray,
    f: np.ndarray | float,
    source: np.ndarray,
    rho: float,
    c: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Free-field monopole ``p/Q`` with convention ``e^{+jωt}``.

    Args:
        points: ``(n_pts, 3)`` evaluation points [m].
        f: Frequency(ies) [Hz].
        source: Source position ``(3,)`` [m].
        rho: Density [kg/m³].
        c: Sound speed [m/s].

    Returns:
        ``(F, P)`` with ``F`` float64 ``(n_f,)`` and ``P`` complex128 ``(n_f, n_pts)``
        so ``P / Q`` equals ``j ω ρ exp(−jkR) / (4π R)``.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=_F64))
    src = np.asarray(source, dtype=_F64).reshape(3)
    f_arr = np.atleast_1d(np.asarray(f, dtype=_F64)).ravel()
    R = np.linalg.norm(pts - src, axis=1)
    R = np.maximum(R, 1e-30)
    k = 2.0 * np.pi * f_arr / float(c)
    omega = 2.0 * np.pi * f_arr
    phase = np.exp(-1j * k[:, np.newaxis] * R[np.newaxis, :])
    coeff = (1j * omega * float(rho) / (4.0 * np.pi))[:, np.newaxis]
    P = (coeff * phase / R[np.newaxis, :]).astype(_C128, copy=False)
    return f_arr.astype(_F64, copy=False), P


def _h2(n: int, x: np.ndarray | float, d: bool = False) -> np.ndarray:
    return spherical_jn(n, x, derivative=d) - 1j * spherical_yn(n, x, derivative=d)


def sphere_point_source(
    points: np.ndarray,
    f: float,
    center: np.ndarray,
    a: float,
    source: np.ndarray,
    rho: float,
    c: float,
    *,
    nmax: int | None = None,
    part: str = "total",
) -> np.ndarray:
    """Rigid-sphere scattering from a monopole; returns ``p/Q`` (Pa per m³/s), ``e^{+jωt}``."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        pts = np.atleast_2d(np.asarray(points, float)) - np.asarray(center, float)
        s = np.asarray(source, float) - np.asarray(center, float)
        r = np.linalg.norm(pts, axis=1)
        r0 = float(np.linalg.norm(s))
        cosg = np.clip((pts @ s) / (r * r0), -1.0, 1.0)
        w = 2 * np.pi * f
        k = w / c
        ka = k * a
        if nmax is None:
            q = float(np.max(np.minimum(r, r0) / np.maximum(r, r0)))
            if q > 0.9:
                raise ValueError("probe radius within 10% of source radius: series converges too slowly")
            nmax = min(400, int(k * max(r0, a)) + 20 + int(np.log(1e-12) / np.log(q)))
        rl = np.minimum(r, r0)
        rg = np.maximum(r, r0)
        pin = np.zeros(len(r), complex)
        psc = np.zeros(len(r), complex)
        for n in range(nmax + 1):
            Pn = eval_legendre(n, cosg)
            pin += (2 * n + 1) * spherical_jn(n, k * rl) * _h2(n, k * rg) * Pn
            coef = spherical_jn(n, ka, derivative=True) / _h2(n, ka, True)
            if not np.isfinite(coef):
                coef = 0.0
            psc += (2 * n + 1) * coef * _h2(n, k * r0) * _h2(n, k * r) * Pn
        pre = 1j * w * rho
        pin *= -1j * k / (4 * np.pi) * pre
        psc *= 1j * k / (4 * np.pi) * pre
        return {"inc": pin, "scat": psc, "total": pin + psc}[part]


def sphere_surface_moments(
    f: float,
    a: float,
    r0: float,
    rho: float,
    c: float,
) -> tuple[complex, complex]:
    """Mean surface pressure ``c₀`` and axial force ``F`` for unit monopole ``Q`` (e^{+jωt}).

    ``⟨p⟩ = c₀`` on the rigid sphere of radius ``a``. Force on the sphere along the
    axis from the center toward the source at distance ``r₀`` is
    ``F = −(4π a²/3) c₁`` (series moments of :func:`sphere_point_source` at ``r = a``).
    """
    w = 2.0 * np.pi * float(f)
    k = w / float(c)
    ka = k * float(a)
    kr0 = k * float(r0)

    def cn_over_q(n: int) -> complex:
        hp = _h2(n, kr0)
        hpd = _h2(n, ka, d=True)
        num = 1j * w * float(rho) * (2 * n + 1) * (-k * hp)
        den = 4.0 * np.pi * (ka * ka) * hpd
        if abs(den) < 1e-300:
            return 0.0 + 0j
        return complex(num / den)

    c0 = cn_over_q(0)
    c1 = cn_over_q(1)
    force = -(4.0 * np.pi * float(a) ** 2 / 3.0) * c1
    return c0, force


def _legendre_inertia(mu: float, n: int) -> float:
    if n == 0:
        return 1.0 - float(mu)
    return (
        float(eval_legendre(n - 1, mu)) - float(eval_legendre(n + 1, mu))
    ) / (2 * n + 1)


def _h2_to_h2p_ratio(x: complex, n: int) -> complex:
    """``h_n^{(2)}(x) / (h_n^{(2)})'(x)`` for integer ``n``."""
    x = complex(x)
    hn = complex(_h2(n, x))
    hnp = complex(_h2(n, x, d=True))
    if abs(hnp) < 1e-300:
        return 0.0 + 0.0j
    return hn / hnp


def _h2_ratio_recurrence(x: complex, n_max: int) -> np.ndarray:
    """``r[n] = h_{n-1}^{(2)}(x) / h_n^{(2)}(x)`` for ``n = 0 … n_max - 1``."""
    x = complex(x)
    r = np.zeros(n_max, dtype=_C128)
    n0 = min(int(math.ceil(abs(x.real))) + 5, n_max - 1)
    n0 = max(n0, 1)
    for n in range(1, n0):
        r[n] = complex(_h2(n - 1, x)) / complex(_h2(n, x))
    r[n0] = complex(_h2(n0 - 1, x)) / complex(_h2(n0, x))
    for n in range(n0, n_max - 1):
        r[n + 1] = 1.0 / ((2 * n + 1) / x - r[n])
    return r


def sphere_cap_z(ka: float, theta0: float, *, n_max: int = 2000) -> complex:
    """Dimensionless radiation impedance of a uniform-velocity spherical cap (``e^{+jωt}``).

    Cap: polar angle ``θ < θ₀`` about ``+ẑ`` on a rigid sphere of radius ``a``;
    ``μ₀ = cos θ₀``. Uses ``N = 2000`` with overflow-free Hankel-ratio recurrence.
    """
    ka = float(ka)
    mu0 = math.cos(float(theta0))
    one_m_mu = 1.0 - mu0
    if one_m_mu <= 0.0:
        jka = 1j * ka
        return jka / (1.0 + jka)
    x = complex(ka)
    r = _h2_ratio_recurrence(x, n_max)
    total = 0.0 + 0.0j
    for n in range(n_max):
        In = _legendre_inertia(mu0, n)
        cn = 0.5 * (2 * n + 1) * In
        if n == 0:
            hp = _h2_to_h2p_ratio(x, 0)
        else:
            hp = 1.0 / (r[n] - (n + 1) / x)
        total += 0.5 * (2 * n + 1) * (In * In) * hp
    return -1j * total / one_m_mu


def sphere_cap_field(
    k: float,
    a: float,
    theta0: float,
    r: np.ndarray | float,
    theta: np.ndarray | float,
    *,
    rho: float = 1.2,
    c: float = 343.0,
    u0: float = 1.0,
) -> np.ndarray:
    """Pressure field from a rigid-sphere cap radiator (``e^{+jωt}``)."""
    ka = float(k) * float(a)
    kr_max = abs(float(k)) * float(
        a if np.ndim(r) == 0 else np.max(np.abs(np.asarray(r, dtype=_F64)))
    )
    n_max = int(math.ceil(max(ka, kr_max))) + 40
    mu0 = math.cos(float(theta0))
    r_arr = np.asarray(r, dtype=_F64)
    th_arr = np.asarray(theta, dtype=_F64)
    r_b, th_b = np.broadcast_arrays(r_arr, th_arr)
    kr = np.asarray(k, dtype=_F64) * r_b
    x = complex(ka)
    cos_th = np.cos(th_b)
    p = np.zeros(r_b.shape, dtype=_C128)
    for n in range(n_max):
        In = _legendre_inertia(mu0, n)
        cn = 0.5 * (2 * n + 1) * In
        hp_a = _h2(n, x, d=True)
        hn = _h2(n, kr, d=False)
        Pn = eval_legendre(n, cos_th)
        p += cn * (hn / hp_a) * Pn
    out = (-1j * float(rho) * float(c) * float(u0) * p).astype(_C128, copy=False)
    if np.ndim(r) == 0 and np.ndim(theta) == 0:
        return out.item()
    return out