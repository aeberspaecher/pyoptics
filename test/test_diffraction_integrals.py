#!/usr/bin/env python

"""Tests for the diffraction integrals and the rigorous slit."""

import numpy as np
import pytest

from pyoptics import diffraction_integrals as di
from pyoptics import propagators as prop
from pyoptics.utils import grid2d


def test_on_axis_closed_forms():
    a, lam = 3.0, 1.0
    z = np.array([0.5, 2.0, 6.0])
    x, y, X, Y = grid2d(-24, 24, -24, 24, 1536)
    U0 = (X**2 + Y**2 <= a**2).astype(complex)
    c = len(x)//2
    asm = np.array([prop.rayleigh_sommerfeld_I_TF(U0, x, y, zz, lam)[0][c, c] for zz in z])
    assert np.allclose(np.abs(asm)**2, np.abs(di.circular_aperture_on_axis(z, a, lam, "rs1"))**2, atol=0.02)
    # RS I returns its boundary value, RS II and Kirchhoff do not; all agree far away
    assert abs(di.circular_aperture_on_axis(1e-6, a, lam, "rs1") - 1) < 1e-5
    far = [di.circular_aperture_on_axis(1e4, a, lam, k) for k in ("rs1", "rs2", "kirchhoff", "fresnel")]
    assert np.ptp(np.abs(far)) < 1e-6


def test_slit_integrals_paraxial_limit():
    w, lam = 20.0, 1.0
    x = np.linspace(-15, 15, 61)
    rs = di.slit_field(x, 200.0, w, lam, "rs1")
    assert np.abs(rs - di.slit_fresnel(x, 200.0, w, lam)).max() < 0.02
    ff = di.slit_field(x*20, 4000.0, w, lam, "kirchhoff")
    assert np.abs(np.abs(ff) - np.abs(di.slit_fraunhofer(x*20, 4000.0, w, lam))).max() < 0.01
    assert di.fresnel_validity_distance(10.0, lam) == pytest.approx((2*np.pi*20**4/(8*np.pi/2))**(1/3))


@pytest.mark.slow
def test_rigorous_slit_against_rs1():
    # with the true aperture field, RS I reproduces the rigorous field
    x, z, u, lg = di.slit_rigorous(2.0, polarization="E", size=(16.0, 10.0), behind=8.0)
    assert lg == pytest.approx(1.0, abs=3e-3)
    j0 = np.argmin(np.abs(z - 0.02))
    j = np.argmin(np.abs(z - 2.0))
    sel = np.abs(x) < 7
    ref = u[sel, j][::8]
    rs1 = di.slit_integral(x[sel][::8], z[j] - z[j0], x[sel], u[sel, j0], lg, "rs1")
    assert np.linalg.norm(rs1 - ref)/np.linalg.norm(ref) < 0.02
    # the field vanishes on the metal behind the screen for E along the slit
    assert np.abs(u[np.abs(x) > 3, j0]).max() < 0.05
