#!/usr/bin/env python

"""Tests for the grating equation and grating efficiencies."""

import numpy as np
import pytest

from pyoptics import gratings as gr
from pyoptics.litho.rcwa import Layer


def test_grating_equation():
    P = 1/0.6
    assert np.degrees(gr.order_angles(0.55, P, 1)) == pytest.approx(np.degrees(np.arcsin(0.33)))
    assert np.isnan(gr.order_angles(0.55, P, 4))
    assert list(gr.propagating_orders(0.55, P)) == [-3, -2, -1, 0, 1, 2, 3]
    # Littrow: the order returns along the incident beam
    a = gr.littrow_angle(0.633, P)
    assert gr.order_angles(0.633, P, -1, angle_in=a) == pytest.approx(-a)
    for m, lam in gr.rayleigh_wavelengths(1.0, np.radians(10), 1.0, 1.5, 3).items():
        assert abs(np.sin(np.radians(10)) + m*lam/1.0) == pytest.approx(1.5)
    assert gr.resolving_power(2, 500) == 1000


def test_thin_efficiencies():
    x = (np.arange(512) + 0.5)/512
    m = np.arange(-5, 6)
    assert np.allclose(gr.thin_grating_efficiencies(np.exp(1j*np.pi*(x < 0.25)), m),
                       gr.binary_phase_efficiency(m, np.pi, 0.25), atol=1e-5)
    assert np.allclose(gr.thin_grating_efficiencies((x < 0.25).astype(complex), m),
                       gr.amplitude_grating_efficiency(m, 0.25), atol=1e-5)
    assert np.allclose(gr.thin_grating_efficiencies(np.exp(1.2j*np.sin(2*np.pi*x)), m),
                       gr.sinusoidal_phase_efficiency(m, 1.2))
    assert np.allclose(gr.thin_grating_efficiencies(np.exp(2j*np.pi*0.8*x), m),
                       gr.blazed_efficiency(m, 1.0, 0.8), atol=1e-5)
    assert gr.binary_phase_efficiency(1, np.pi) == pytest.approx(4/np.pi**2)


def test_rcwa_thin_limit():
    n, lam = 1.457, 0.633
    P = 30.13*lam
    m, R, T = gr.rcwa_efficiencies(P, [Layer(lam/(2*(n - 1)), 1.0, [(P/2, P/2, n)])], lam, n_out=n,
                                   polarization="TE", n_orders=50)
    assert R.sum() + T.sum() == pytest.approx(1, abs=1e-3)
    fres = 1 - ((n - 1)/(n + 1))**2
    assert T[list(m).index(1)] == pytest.approx(gr.binary_phase_efficiency(1, np.pi)*fres, abs=0.01)
    # a blazed staircase relief: energy conserved, close to the scalar value
    P = 12.13*lam
    L = gr.relief_layers(lambda x: x/P, P, lam/(n - 1), n, n_layers=32)
    for pol in ("TE", "TM"):
        m, R, T = gr.rcwa_efficiencies(P, L, lam, n_out=n, polarization=pol, n_orders=28)
        assert R.sum() + T.sum() == pytest.approx(1, abs=1e-6)
        assert 0.85 < T[list(m).index(1)] < fres


def test_relief_layers():
    L = gr.relief_layers(lambda x: 0.5 + 0.5*np.cos(2*np.pi*x), 1.0, 0.4, 1.5, n_layers=8)
    assert len(L) == 8 and sum(lay.thickness for lay in L) == pytest.approx(0.4)
    widths = [sum(w for _, w, _ in lay.segments) for lay in L]
    assert np.all(np.diff(widths) > 0)          # wider towards the bottom
    # the ridge of the cosine wraps around x = 0: one segment centred there
    assert all(len(lay.segments) == 1 for lay in L)
    assert L[3].segments[0][0] == pytest.approx(0.0, abs=1e-3) or L[3].segments[0][0] == pytest.approx(1.0, abs=1e-3)
