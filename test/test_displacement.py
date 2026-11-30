#!/usr/bin/env python

"""Tests for the displacement interferometry and encoder helpers."""

import numpy as np
import pytest

from pyoptics import displacement as dsp


def test_phase_round_trip():
    x = np.linspace(-1e-6, 3e-6, 11)
    phi = dsp.phase_from_displacement(x, 633e-9, passes=4, n=1.0003)
    assert np.allclose(dsp.displacement_from_phase(phi, 633e-9, passes=4, n=1.0003), x)
    # one fringe of a plane mirror interferometer is lambda/4
    assert dsp.phase_from_displacement(633e-9/4, 633e-9, passes=4) == pytest.approx(2*np.pi)


def test_encoder_round_trip():
    x = np.linspace(0, 5e-6, 7)
    phi = dsp.encoder_phase(x, 1e-6, passes=2)
    assert np.allclose(dsp.encoder_displacement(phi, 1e-6, passes=2), x)
    # one signal period of a single pass encoder is half the grating period
    assert dsp.encoder_phase(0.5e-6, 1e-6) == pytest.approx(2*np.pi)


def test_heydemann_recovers_ellipse():
    rng = np.random.default_rng(1)
    phi = np.linspace(0, 6*np.pi, 2000)
    I, Q = dsp.quadrature_signals(phi, offsets=(0.05, -0.03), gain=0.9, quadrature_error=0.08,
                                  noise=1e-4, rng=rng)
    params = dsp.heydemann_fit(I, Q)
    assert params["offsets"][0] == pytest.approx(0.05, abs=1e-3)
    assert params["offsets"][1] == pytest.approx(-0.03, abs=1e-3)
    assert params["gain"] == pytest.approx(0.9, abs=1e-3)
    assert params["quadrature_error"] == pytest.approx(0.08, abs=1e-3)
    raw = np.unwrap(np.arctan2(Q, I))
    fixed = np.unwrap(dsp.heydemann_correct(I, Q, params))
    assert dsp.periodic_error(fixed, phi)[0] < 1e-3 < dsp.periodic_error(raw, phi)[0]


def test_heterodyne_periodic_error():
    phi = np.linspace(0, 4*np.pi, 4001)
    assert np.allclose(dsp.heterodyne_phase(phi), phi)
    # first order: amplitude close to the leakage amplitude, one period per fringe
    eps = 0.01
    amp, _ = dsp.periodic_error(dsp.heterodyne_phase(phi, leak_reference=eps), phi)
    assert amp == pytest.approx(eps, rel=0.02)
    d = dsp.heterodyne_phase(phi, leak_reference=eps) - phi
    spectrum = np.abs(np.fft.rfft(d[:-1] - d.mean()))
    assert np.argmax(spectrum) == 2
    # leakages of opposite phase leave the second order: two periods per fringe
    d = dsp.heterodyne_phase(phi, leak_measurement=-eps, leak_reference=eps) - phi
    assert dsp.periodic_error(d, 0*d)[0] == pytest.approx(eps**2, rel=0.05)
    spectrum = np.abs(np.fft.rfft(d[:-1] - d.mean()))
    assert np.argmax(spectrum) == 4


def test_max_velocity():
    # 20 MHz split, plane mirror interferometer at 633 nm: about 3.2 m/s
    assert dsp.max_velocity(20e6, 633e-9, passes=4) == pytest.approx(3.165, rel=1e-3)


def test_air_index_sensitivity():
    s = dsp.air_index_sensitivity()
    assert s["n"] - 1 == pytest.approx(2.7e-4, rel=0.03)
    assert s["dn_dT"] == pytest.approx(-0.93e-6, rel=0.05)
    assert s["dn_dp"] == pytest.approx(2.7e-9, rel=0.05)
    assert s["dn_df"] < 0


def test_air_path_noise_matches_analytic():
    errors, sigma = dsp.air_path_noise(1.0, 0.01, 0.05, n_samples=4000, rng=np.random.default_rng(2))
    assert errors.std() == pytest.approx(sigma, rel=0.06)
    # long paths: square root law
    _, s1 = dsp.air_path_noise(1.0, 0.01, 0.01, n_samples=1)
    _, s4 = dsp.air_path_noise(4.0, 0.01, 0.01, n_samples=1)
    assert s4/s1 == pytest.approx(2, rel=0.01)


def test_geometric_errors():
    assert dsp.abbe_error(0.01, 1e-5) == pytest.approx(1e-7)
    assert dsp.cosine_error(0.1, 1e-3) == pytest.approx(0.1*0.5e-6, rel=1e-4)
