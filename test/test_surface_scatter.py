#!/usr/bin/env python

"""Tests for scatter from surface roughness."""

from functools import partial

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import j0, j1

from pyoptics import polishing as po
from pyoptics import surface_scatter as ss

LAM = 0.633


def _psd(rms, B, C):
    A = (rms/ss.k_correlation_rms(1.0, B, C))**2
    return A, partial(ss.k_correlation_psd, A=A, B=B, C=C)


def test_k_correlation_rms():
    A, B, C = 2.0, 5.0, 1.7
    var = quad(lambda f: 2*np.pi*f*ss.k_correlation_psd(f, A, B, C), 0, np.inf)[0]
    assert ss.k_correlation_rms(A, B, C)**2 == pytest.approx(var, rel=1e-6)
    var_band = quad(lambda f: 2*np.pi*f*ss.k_correlation_psd(f, A, B, C), 0.1, 1.0)[0]
    assert ss.k_correlation_rms(A, B, C, 0.1, 1.0)**2 == pytest.approx(var_band, rel=1e-6)


def test_tis_is_davies_bennett_for_small_angles():
    # long correlation length: all scatter close to the specular direction
    _, psd = _psd(0.002, 200.0, 2.0)
    tis = ss.tis_from_psd(psd, LAM)
    assert tis == pytest.approx((4*np.pi*0.002/LAM)**2, rel=0.01)
    # oblique incidence: cos(theta_i)^2
    tis45 = ss.tis_from_psd(psd, LAM, theta_i=np.radians(45))
    assert tis45 == pytest.approx(tis*0.5, rel=0.02)


def test_abg_matches_rayleigh_rice_at_both_ends():
    A, B, C = 1e-4, 10.0, 1.5
    psd = partial(ss.k_correlation_psd, A=A, B=B, C=C)
    abg = ss.abg_from_k_correlation(A, B, C, LAM)
    for rho in (1e-5, 0.9):
        theta_s = np.arcsin(rho)
        rr = ss.rayleigh_rice_bsdf(psd, LAM, 0.0, theta_s)/np.cos(theta_s)
        assert abg.profile(rho) == pytest.approx(rr, rel=0.02)


def test_kirchhoff_grating_orders():
    n, dx, period, a = 256, 0.25, 8.0, 0.02
    x = np.arange(n)*dx
    Z = np.tile(a*np.cos(2*np.pi*x/period), (n, 1))
    fx, fy, b, spec = ss.kirchhoff_scatter(Z, dx, LAM)
    m = 4*np.pi*a/LAM
    assert spec == pytest.approx(j0(m)**2, rel=1e-9)
    df2 = (fx[1] - fx[0])*(fy[1] - fy[0])
    i1 = np.argmin(np.abs(fx - 1/period))
    assert b[n//2, i1]*LAM**2*df2 == pytest.approx(j1(m)**2, rel=1e-9)


def test_kirchhoff_agrees_with_rayleigh_rice_and_specular_decay():
    _, psd = _psd(0.002, 10.0, 1.5)
    n, dx = 512, 0.25
    x = np.arange(n)*dx
    acc, specs = 0, []
    for seed in range(8):
        Z = po.random_surface(x, x, psd, seed=seed)
        fx, fy, b, spec = ss.kirchhoff_scatter(Z, dx, LAM)
        acc = acc + b
        specs.append(spec/np.exp(-(4*np.pi*Z.std()/LAM)**2))
    edges = np.geomspace(0.05, 1.2, 8)
    c, m = ss.radial_average(fx, fy, acc/8, edges)
    rr = 16*np.pi**2/LAM**4*psd(c)
    assert np.allclose(m/rr, 1, atol=0.12)
    assert np.mean(specs) == pytest.approx(1, abs=0.01)
