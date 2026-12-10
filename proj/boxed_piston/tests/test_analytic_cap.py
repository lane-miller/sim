"""Analytic rigid-sphere cap radiator (step 13a)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.special import eval_legendre, spherical_jn, spherical_yn

from boxrad.validation.analytic import sphere_cap_field, sphere_cap_z


def zrad_sphere_analytic(ka: float) -> complex:
    jka = 1j * float(ka)
    return jka / (1.0 + jka)


def _legendre_inertia(mu: float, n: int) -> float:
    if n == 0:
        return 1.0 - float(mu)
    return (
        float(eval_legendre(n - 1, mu)) - float(eval_legendre(n + 1, mu))
    ) / (2 * n + 1)


def _h2p(n: int, x: float | complex, *, derivative: bool = True) -> complex:
    return complex(spherical_jn(n, x, derivative=derivative)) - 1j * complex(
        spherical_yn(n, x, derivative=derivative)
    )


RTOL = 1e-12
RE_Z_RTOL = 1e-10
POWER_RTOL = 1e-5
_A = 0.1


@pytest.mark.parametrize("ka", [0.1, 1.0, 5.0])
def test_full_sphere_matches_pulsating(ka: float) -> None:
    z = sphere_cap_z(ka, math.pi)
    ref = zrad_sphere_analytic(ka)
    denom = max(abs(ref), 1e-30)
    assert abs(z - ref) / denom <= RTOL


@pytest.mark.parametrize("ka", [0.5, 3.0])
def test_re_z_morse_series_identity(ka: float) -> None:
    """Re z from recurrence vs Modal radiation-resistance sum (scipy ``h_n'``)."""
    theta0 = math.radians(15.0)
    mu0 = math.cos(theta0)
    one_m_mu = 1.0 - mu0
    z = sphere_cap_z(ka, theta0)
    n_max = int(math.ceil(ka)) + 40
    x = complex(ka)
    modal = 0.0
    for n in range(n_max + 1):
        cn = 0.5 * (2 * n + 1) * _legendre_inertia(mu0, n)
        hnp = _h2p(n, x, derivative=True)
        modal += 2.0 * (cn * cn) / ((2 * n + 1) * (abs(hnp) ** 2))
    re_ref = modal / (ka * ka * one_m_mu)
    re_z = float(np.real(z))
    denom = max(abs(re_z), abs(re_ref), 1e-30)
    assert abs(re_z - re_ref) / denom <= RE_Z_RTOL


@pytest.mark.parametrize("ka", [0.5, 3.0])
@pytest.mark.parametrize("r_m", [_A, 2.0 * _A, 2.0])
@pytest.mark.parametrize("theta", [0.0, 0.25 * math.pi, 0.5 * math.pi])
def test_full_sphere_field_transfer(ka: float, r_m: float, theta: float) -> None:
    rho, c, u0 = 1.2, 343.0, 1.0
    a = _A
    k = ka / a
    z_rad = zrad_sphere_analytic(ka)
    pref = rho * c * u0 * z_rad * (a / r_m) * np.exp(-1j * k * (r_m - a))
    p = sphere_cap_field(k, a, math.pi, r_m, theta, rho=rho, c=c, u0=u0)
    if np.ndim(p) == 0:
        p = complex(p)
    denom = max(abs(p), abs(pref), 1e-30)
    assert abs(p - pref) / denom <= RTOL


def _re_z_from_surface(
    ka: float,
    theta0: float,
    *,
    a: float = _A,
    rho: float = 1.2,
    c: float = 343.0,
    u0: float = 1.0,
) -> float:
    k = ka / a
    mu0 = math.cos(theta0)
    s_cap = 2.0 * math.pi * a * a * (1.0 - mu0)
    th = np.linspace(0.0, theta0, 4000)
    p = sphere_cap_field(k, a, theta0, a, th, rho=rho, c=c, u0=u0)
    w = 0.5 * u0 * float(simpson(np.real(p) * np.sin(th), x=th) * (2.0 * math.pi) * a * a)
    return 2.0 * w / (rho * c * s_cap * u0 * u0)


@pytest.mark.parametrize("ka", [0.5, 3.0])
def test_cap_surface_consistency(ka: float) -> None:
    """Re z from the series vs cap-surface power from ``sphere_cap_field`` at ``r = a``."""
    theta0 = math.radians(15.0)
    z_series = float(np.real(sphere_cap_z(ka, theta0)))
    z_surf = _re_z_from_surface(ka, theta0)
    denom_s = max(abs(z_series), abs(z_surf), 1e-30)
    assert abs(z_series - z_surf) / denom_s <= POWER_RTOL