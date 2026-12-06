"""Tests for pyoptics.pulse_measurement."""

import numpy as np
import pytest

from pyoptics import pulse_measurement as pm


@pytest.mark.parametrize("kind, f", [("gaussian", pm.gaussian_pulse), ("sech2", pm.sech2_pulse)])
def test_time_bandwidth_and_deconvolution(kind, f):
    t = pm.time_grid(1024, 0.5)
    E = f(t, 20)
    assert pm.intensity_fwhm(E, t) == pytest.approx(20, rel=1e-3)
    tbp = pm.intensity_fwhm(E, t)*pm.spectral_fwhm(E, t)/(2*np.pi)
    assert tbp == pytest.approx(pm.TIME_BANDWIDTH[kind], rel=5e-3)
    A = pm.intensity_autocorrelation(E, t)
    assert pm._fwhm(t, A)/20 == pytest.approx(pm.DECONVOLUTION[kind], rel=2e-3)


def test_chirp_and_spectrum_round_trip():
    t = pm.time_grid(1024, 0.5)
    E = pm.gaussian_pulse(t, 20, gdd=300)
    assert pm.intensity_fwhm(E, t) == pytest.approx(20*np.sqrt(1 + (4*np.log(2)*300/400)**2), rel=1e-3)
    np.testing.assert_allclose(pm.from_spectrum(pm.spectrum(E)), E, atol=1e-12)
    # same spectrum as the Fourier-limited pulse
    np.testing.assert_allclose(np.abs(pm.spectrum(E)), np.abs(pm.spectrum(pm.gaussian_pulse(t, 20))), atol=1e-9)


def test_autocorrelation_ambiguities():
    t = pm.time_grid(1024, 0.5)
    E_ch = pm.gaussian_pulse(t, 20, gdd=300)
    E_long = pm.gaussian_pulse(t, pm.intensity_fwhm(E_ch, t))
    np.testing.assert_allclose(pm.intensity_autocorrelation(E_ch, t), pm.intensity_autocorrelation(E_long, t),
                               atol=1e-4)
    A = pm.intensity_autocorrelation(pm.gaussian_pulse(t, 20, tod=6000), t)
    np.testing.assert_allclose(A[1:], A[1:][::-1], atol=1e-9)


def test_interferometric_autocorrelation_ratio():
    t = pm.time_grid(1024, 0.25)
    taus, G2 = pm.interferometric_autocorrelation(pm.gaussian_pulse(t, 20), t, 2.355, np.arange(-90, 90, 0.1))
    assert G2.max() == pytest.approx(8, rel=1e-6)
    assert G2[0] == pytest.approx(1, abs=1e-3)
    assert G2.min() == pytest.approx(0, abs=1e-3)


def test_frog_trace_time_reversal():
    t = pm.time_grid(128, 2.0)
    a = pm.shg_frog_trace(pm.gaussian_pulse(t, 20, gdd=300, tod=4000), t)
    b = pm.shg_frog_trace(pm.gaussian_pulse(t, 20, gdd=-300, tod=-4000), t)
    assert np.max(np.abs(a - b)) < 1e-3
    assert a.max() == pytest.approx(1)


def test_pcgpa_retrieves_the_pulse():
    t = pm.time_grid(128, 2.0)
    E0 = pm.gaussian_pulse(t, 20, gdd=200, tod=4000)
    E, errors = pm.pcgpa(pm.shg_frog_trace(E0, t), t, iterations=600, rng=2)
    assert errors.min() < 2e-4
    Ea = pm.align_pulse(E, E0, t)
    assert np.max(np.abs(Ea - E0)) < 0.03


def test_align_pulse_removes_shift_phase_and_reversal():
    t = pm.time_grid(128, 2.0)
    E0 = pm.gaussian_pulse(t, 20, gdd=200, tod=4000)
    moved = 0.5*np.exp(1.3j)*pm.gaussian_pulse(t, 20, gdd=200, tod=4000, delay=7.5)
    assert np.max(np.abs(pm.align_pulse(moved, E0, t) - E0)) < 0.02
    reversed_ = np.conj(np.roll(E0[::-1], 1))
    assert np.max(np.abs(pm.align_pulse(reversed_, E0, t) - E0)) < 0.02


def test_spider_recovers_gdd_and_tod():
    t = pm.time_grid(4096, 0.5)
    w = pm.frequencies(t)
    Ew = pm.spectrum(pm.gaussian_pulse(t, 15))
    Ew = Ew/np.abs(Ew).max()*np.exp(1j*(150*w**2/2 + 3000*w**3/6))
    m = np.abs(Ew)**2 > 0.05
    for shear in (0.01, 0.03):
        phi, dphi = pm.spider_reconstruct(pm.spider_interferogram(Ew, w, 150, shear), w, 150, shear)
        p = np.polyfit(w[m], phi[m], 3)
        assert 2*p[1] == pytest.approx(150, rel=0.01)
        assert 6*p[0] == pytest.approx(3000, rel=0.02)
    # a delay calibrated 1 fs too long adds GDD = 1 fs/shear
    phi, _ = pm.spider_reconstruct(pm.spider_interferogram(Ew, w, 150, 0.03), w, 150, 0.03, calibration=w*151)
    p = np.polyfit(w[m], phi[m], 3)
    assert 2*p[1] == pytest.approx(150 + 1/0.03, rel=0.01)
