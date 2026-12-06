"""Tests for pyoptics.frequency_combs."""

import numpy as np
import pytest

from pyoptics import frequency_combs as fc


def test_offset_and_phase_slip():
    assert fc.ceo_frequency(100e6, 0.6*np.pi) == pytest.approx(30e6)
    assert fc.ceo_frequency(100e6, 2*np.pi + 0.6*np.pi) == pytest.approx(30e6)
    assert fc.ceo_phase_slip(100e6, 30e6) == pytest.approx(0.6*np.pi)
    np.testing.assert_allclose(fc.mode_frequencies([0, 2], 250e6, 40e6), [40e6, 540e6])
    # one wave of slip per lambda/(n_g - n) of material
    assert fc.cavity_phase_slip(800e-9/0.0138, 1.4533, 1.4671, 800e-9) == pytest.approx(2*np.pi)


def test_pulse_train_spectrum_is_offset_comb():
    t = np.arange(-0.5, 63.5, 0.005)
    E = fc.pulse_train(t, 1.0, 12.3, 0.08, 0.6*np.pi, 64)
    f = np.fft.fftshift(np.fft.fftfreq(len(t), t[1] - t[0]))
    S = np.abs(np.fft.fftshift(np.fft.fft(E)))**2
    lines = f[S > 0.5*S.max()]
    np.testing.assert_allclose(np.mod(lines, 1.0), 0.3, atol=0.02)
    # successive pulses differ by the phase slip
    a = E[np.argmin(abs(t - 0.0))]
    b = E[np.argmin(abs(t - 1.0))]
    assert np.angle(b/a) == pytest.approx(0.6*np.pi, abs=1e-6)


def test_f2f_beats():
    ceo, rep = fc.f2f_beat_frequencies(250e6, 40e6, 800e6)
    np.testing.assert_allclose(ceo, [40e6, 210e6, 290e6, 460e6, 540e6, 710e6, 790e6])
    np.testing.assert_allclose(rep, [250e6, 500e6, 750e6])
    # the f-2f identity
    n, f_rep, f_ceo = 400000, 250e6, 40e6
    assert 2*fc.mode_frequencies(n, f_rep, f_ceo) - fc.mode_frequencies(2*n, f_rep, f_ceo) == pytest.approx(f_ceo)


def test_identify_mode_and_fixed_point():
    f_rep, f_ceo = 250e6, 40e6
    nu = 194.400123456789e12
    n = int((nu - f_ceo)//f_rep)
    f_b = nu - fc.mode_frequencies(n, f_rep, f_ceo)
    m, s, nu_found = fc.identify_mode(nu + 20e6, f_rep, f_ceo, f_b)[0]
    assert (m, s) == (n, 1)
    assert nu_found == pytest.approx(nu, abs=1e-3)
    n_fix, nu_fix = fc.fixed_point(f_rep, f_ceo, -0.4, 2e5)
    assert n_fix == pytest.approx(5e5)
    assert nu_fix == pytest.approx(5e5*f_rep + f_ceo)
    assert 10*np.log10(fc.phase_noise_scaling(nu, f_rep)) == pytest.approx(117.8, abs=0.1)
