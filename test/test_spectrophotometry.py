#!/usr/bin/env python

"""Tests for pyoptics.spectrophotometry (notebook 523, coating reflectance
and transmittance)."""

import numpy as np
import pytest

from pyoptics import spectrophotometry as sp
from pyoptics.thin_films import R_T_A_coeffs


def test_photometric_ratio_and_noise():
    assert sp.photometric_ratio(55.0, 105.0, 5.0) == pytest.approx(0.5)
    # baseline noise only: sqrt(r + r**2) sigma
    assert sp.photometric_noise(0.25, 1e-3) == pytest.approx(1e-3*np.sqrt(0.25 + 0.0625))
    # a dark noise floor dominates at low transmittance
    assert sp.photometric_noise(0.0, 1e-3, 1e-4) == pytest.approx(1e-4)
    # Monte Carlo
    rng = np.random.default_rng(1)
    n, r, s, sd = 200000, 0.3, 2e-3, 5e-4
    sample = r + s*np.sqrt(r)*rng.standard_normal(n) + sd*rng.standard_normal(n)
    base = 1 + s*rng.standard_normal(n) + sd*rng.standard_normal(n)
    assert np.std(sample/base) == pytest.approx(sp.photometric_noise(r, s, sd), rel=0.02)


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("angle", [0.0, 0.7])
def test_coated_plate_matches_incoherent_stack(pol, angle):
    wl = np.linspace(400, 900, 7)
    nH, nL, nG = 2.1, 1.46, 1.52 + 2e-7j
    front, tf = [nH, nL], [30.0, 100.0]
    back, tb = [1.38], [100.0]
    R, T, R1, T1, _ = sp.coated_plate(wl, angle, pol, front, tf, nG, 3e6, back=back, back_thicknesses=tb)
    for j, w in enumerate(wl):
        ref = R_T_A_coeffs(angle, [nH, nL, 1.52, 1.38], [0, 0, 2e-7, 0], tf + [3e6] + tb, 1.0, 0.0,
                           1.0, 0.0, pol, w, incoherent=[False, False, True, False])
        assert R[j] == pytest.approx(ref[0], abs=1e-13)
        assert T[j] == pytest.approx(ref[1], abs=1e-13)
        single = R_T_A_coeffs(angle, front, [0, 0], tf, 1.0, 0.0, 1.52, 2e-7, pol, w)
        assert R1[j] == pytest.approx(single[0], abs=1e-13)
        assert T1[j] == pytest.approx(single[1], abs=1e-10)


def test_coated_plate_dispersive_callable():
    wl = np.array([450.0, 650.0])
    nG = lambda w: 1.5 + 4000/w**2
    R, T, *_ = sp.coated_plate(wl, 0.0, "s", [], [], nG, 1e6)
    n = nG(wl)
    r = ((n - 1)/(n + 1))**2
    assert R == pytest.approx(2*r/(1 + r))
    assert T == pytest.approx((1 - r)/(1 + r))


def test_front_reflectance_inverts_plate():
    R1, R2, tau = np.array([0.002, 0.01, 0.3]), 0.042, 0.98
    R = R1 + (1 - R1)**2*tau**2*R2/(1 - R1*R2*tau**2)
    assert sp.front_reflectance(R, R2, tau) == pytest.approx(R1, rel=1e-12)


def test_reflectance_methods():
    assert sp.relative_reflectance(0.5, 0.9) == pytest.approx(0.45)
    assert sp.vw_reflectance(0.81*3.0, 3.0) == pytest.approx(0.9)


def test_instrument_spectrum_limits():
    wl = np.linspace(500, 600, 11)
    lin = lambda w, th, pol: 0.001*w + 0*th
    # a linear spectrum is unchanged by a symmetric slit; the offset shifts it
    assert sp.instrument_spectrum(lin, wl, bandwidth=5) == pytest.approx(0.001*wl)
    assert sp.instrument_spectrum(lin, wl, wavelength_offset=2.0) == pytest.approx(0.001*(wl + 2))
    # stray light
    assert sp.instrument_spectrum(lambda w, th, pol: 0*w, wl, stray_light=1e-3) == pytest.approx(1e-3/1.001)
    # step: the slit average is the integral of the triangle
    step = lambda w, th, pol: (w > 550.0)*1.0
    m = sp.instrument_spectrum(step, np.array([550.0 + 1e-9]), bandwidth=2.0, n_slit=2001)
    assert m == pytest.approx(0.5, abs=1e-3)


def test_instrument_cone_and_polarization():
    wl = np.array([500.0])
    # a model that is cos(theta)**2 for both polarizations: the cone average
    # around normal incidence is 1 - NA**2/2 for a uniform pupil
    model = lambda w, th, pol: np.cos(th)**2 + 0*w
    a = np.radians(10.0)
    m = sp.instrument_spectrum(model, wl, cone_half_angle=a, n_cone=81)
    assert m == pytest.approx(1 - np.sin(a)**2/2, rel=1e-4)
    # s only on the axis: s_fraction picks R_s
    pol_model = lambda w, th, pol: (1.0 if pol == "s" else 0.0) + 0*w
    assert sp.instrument_spectrum(pol_model, wl, angle=0.7, s_fraction=1.0) == pytest.approx(1.0)
    assert sp.instrument_spectrum(pol_model, wl, angle=0.7, s_fraction=0.3) == pytest.approx(0.3)
    # in a cone the planes of incidence rotate: some p leaks into s
    leak = sp.instrument_spectrum(pol_model, wl, angle=0.7, cone_half_angle=a, s_fraction=1.0)
    assert 0.98 < leak[0] < 1.0


def test_ringdown_time_and_losses():
    L = 0.5
    tau = sp.ringdown_time(L, 0.9999)
    assert tau == pytest.approx(L/(sp.C_LIGHT*1e-4), rel=1e-4)
    assert sp.cavity_loss(tau, L) == pytest.approx(-np.log(0.9999**2))
    tau_ref = sp.ringdown_time(L, 0.99995)
    tau_test = sp.ringdown_time(L, 0.99995, 0.9998)
    assert sp.mirror_loss(tau_test, tau_ref, L) == pytest.approx(2e-4, rel=1e-9)


def test_fit_ringdown():
    rng = np.random.default_rng(3)
    t = np.linspace(0, 100e-6, 2000)
    taus = []
    for _ in range(40):
        y = sp.ringdown_signal(t, 15e-6, 1.0, 0.01, noise=0.003, rng=rng)
        fit = sp.fit_ringdown(t, y)
        taus.append(fit.tau)
    assert np.mean(taus) == pytest.approx(15e-6, rel=2e-3)
    assert np.std(taus) == pytest.approx(fit.tau_std, rel=0.3)
    with_sigma = sp.fit_ringdown(t, y, sigma=0.003)
    assert with_sigma.chi2 == pytest.approx(1.0, rel=0.1)
    assert with_sigma.tau_std == pytest.approx(fit.tau_std, rel=0.1)
    assert fit.offset == pytest.approx(0.01, abs=1e-3)


def test_fit_spectrum_recovers_thicknesses():
    wl = np.linspace(400, 800, 81)
    nH, nL = 2.1, 1.46

    def model(p):
        R, T, *_ = sp.coated_plate(wl, 0.0, "s", [nH, nL], p, 1.52, 1e6)
        return R, T

    truth = np.array([25.0, 110.0])
    R, T = model(truth)
    rng = np.random.default_rng(0)
    data = (R + 1e-4*rng.standard_normal(wl.size), T + 1e-4*rng.standard_normal(wl.size))
    fit = sp.fit_spectrum(model, [22.0, 100.0], data, (1e-4, 1e-4), bounds=([0, 0], [200, 300]))
    assert fit.params == pytest.approx(truth, abs=4*fit.std.max())
    assert fit.chi2 == pytest.approx(1.0, abs=0.3)
    assert fit.correlation[0, 0] == pytest.approx(1.0)
