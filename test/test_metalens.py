"""Tests for pyoptics.metalens."""

import numpy as np
import pytest

from pyoptics import metalens as ml
from pyoptics.propagators import rayleigh_sommerfeld_I_TF_planes


def test_hyperbolic_phase_equal_paths():
    r = np.linspace(0, 20, 50)
    f, lam = 40.0, 0.5
    phi = ml.hyperbolic_phase(r, f, lam)
    # phase plus path to the focus is constant
    np.testing.assert_allclose(phi + 2*np.pi/lam*np.hypot(r, f), 2*np.pi/lam*f, atol=1e-9)
    assert ml.nyquist_period(0.532, 0.5) == pytest.approx(0.532)


def test_quantization_and_scalar_efficiency():
    phi = np.linspace(-20, 20, 1001)
    q = ml.quantize_phase(phi, 4)
    assert set(np.round(np.unique(q)/(np.pi/2)).astype(int)) <= {0, 1, 2, 3}
    assert np.max(np.abs(np.angle(np.exp(1j*(q - phi))))) <= np.pi/4 + 1e-9
    np.testing.assert_allclose(ml.scalar_efficiency([2, 4, 8]), [4/np.pi**2, 0.8106, 0.9496], atol=1e-4)
    assert ml.diffractive_focal_length(40, 0.532, 0.633) == pytest.approx(40*0.532/0.633)


def test_pillar_library_and_assignment():
    widths = np.linspace(0.05, 0.21, 17)
    lib = ml.pillar_library(widths, 0.532, 0.25, 0.7, n_orders=3)
    ph = np.unwrap(np.angle(lib))
    ph = ph - ph[0]
    assert np.all(np.diff(ph) > 0)                   # delay grows with the width
    assert ph[-1] > 2*np.pi
    assert np.all(np.abs(lib)**2 > 0.8) and np.all(np.abs(lib)**2 <= 1 + 1e-9)
    # an empty cell is a bare interface: Fresnel transmission of glass to air
    t0 = ml.pillar_library([0.0], 0.532, 0.25, 0.7, n_orders=2)[0]
    assert abs(t0)**2 == pytest.approx(1 - ((1.46 - 1)/(1.46 + 1))**2, rel=1e-6)
    target = np.linspace(0, 2*np.pi, 50, endpoint=False)
    index, t = ml.assign_pillars(target, lib)
    assert index.shape == target.shape
    assert np.max(np.abs(t - np.exp(1j*target))) < 0.35


def test_quantized_lens_peak_follows_sinc2():
    P, lam, f, D = 0.25, 0.532, 20.0, 16.0
    N = 256
    x = (np.arange(N) - N//2)*P
    X, Y = np.meshgrid(x, x)
    R = np.hypot(X, Y)
    ap = R <= D/2
    phi = ml.hyperbolic_phase(R, f, lam)
    pt = np.array([0.0])

    def peak(field):
        return np.abs(rayleigh_sommerfeld_I_TF_planes(field, x, x, [f], lam, x_out=pt, y_out=pt)[0][0, 0, 0])**2

    I0 = peak(ap*np.exp(1j*phi))
    for levels in (2, 4):
        assert peak(ap*np.exp(1j*ml.quantize_phase(phi, levels)))/I0 == pytest.approx(
            ml.scalar_efficiency(levels), rel=0.06)
    X0 = np.linspace(-1, 1, 41)
    I = np.abs(rayleigh_sommerfeld_I_TF_planes(ap*np.exp(1j*phi), x, x, [f], lam, x_out=X0, y_out=X0)[0][0])**2
    assert ml.encircled_power(I, X0, X0, 1.0) > 0.5*ap.sum()*P**2
