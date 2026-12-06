#!/usr/bin/env python

"""Tests for two-beam interference."""

import numpy as np
import pytest

from pyoptics import two_beam as tb


def test_visibility_and_period():
    phase = np.linspace(0, 2*np.pi, 1001)
    I = tb.two_beam_intensity(1.0, 0.1, phase, 0.8, np.radians(30))
    assert (I.max() - I.min())/(I.max() + I.min()) == pytest.approx(tb.visibility(1.0, 0.1, 0.8, np.radians(30)))
    assert tb.visibility(1.0, 1.0) == 1.0
    assert tb.fringe_period(0.5, np.radians(60)) == pytest.approx(0.5)


def test_young():
    lam, d, L = 0.6, 50.0, 2e4
    x = np.linspace(-1, 1, 2001)*lam*L/d
    I = tb.young_fringes(x, lam, d, L)
    assert I[np.argmin(np.abs(x - lam*L/d/2))] == pytest.approx(0, abs=1e-6)
    # an extended source: the brute-force sum of shifted patterns has the sinc visibility
    R, s = 2e5, 1500.0
    ys = np.linspace(-s/2, s/2, 401)
    Is = np.mean([tb.young_fringes(x + y*L/R, lam, d, L) for y in ys], axis=0)
    V = (Is.max() - Is.min())/(Is.max() + Is.min())
    assert V == pytest.approx(tb.young_visibility(d, s, R, lam), abs=5e-3)
    assert tb.young_visibility(d, lam*R/d, R, lam) == pytest.approx(0, abs=1e-12)


def test_rings():
    r = tb.michelson_ring_radii(0.5, 100.3, 5e4, 3)
    assert np.allclose(tb.michelson_rings(r, 0.5, 100.3, 5e4), 2.0)    # bright: I1 + I2 + 2 sqrt(I1 I2)
    rd = tb.newton_ring_radii(0.55, 1e6, 4)
    I = tb.newton_rings(rd, 0.55, 1e6)
    assert np.allclose(I, I[0]) and I[0] < 1e-3
    assert tb.newton_rings(tb.newton_ring_radii(0.55, 1e6, 3, dark=False), 0.55, 1e6).min() > 0.1


def test_speckle_statistics():
    rng = np.random.default_rng(0)
    I = tb.random_phasor_intensities(200, 100000, rng)
    assert I.mean() == pytest.approx(1, abs=0.02)
    assert I.std()/I.mean() == pytest.approx(1, abs=0.03)
    I2 = tb.random_phasor_intensities(2, 200000, rng)
    h, b = np.histogram(I2, bins=50, range=(0.0, 2.0), density=True)
    assert np.allclose(h[5:-5], tb.two_phasor_pdf(0.5*(b[1:] + b[:-1]))[5:-5], rtol=0.05)


def test_random_phasor_intensities_seed():
    a = tb.random_phasor_intensities(3, 100, rng=7)
    b = tb.random_phasor_intensities(3, 100, rng=np.random.default_rng(7))
    assert np.allclose(a, b)
