"""Tests of pyoptics.polarimetry (notebook 540, measuring the Jones pupil)."""

import numpy as np
import pytest

from pyoptics import polarimetry as pm
from pyoptics.litho import jones_pupil as jp
from pyoptics.polarization.mueller import M_from_jones, M_linear_polarizer


ANGLES, RETARDANCE = np.radians([-51.7, -15.1, 15.1, 51.7]), np.radians(132.0)


def _random_jones(rng, n=6):
    return rng.normal(size=(n, 2, 2)) + 1j*rng.normal(size=(n, 2, 2))


def test_mueller_from_jones_matches_scalar_version():
    J = _random_jones(np.random.default_rng(1))
    M = pm.mueller_from_jones(J)
    for k in range(len(J)):
        assert np.allclose(M[k], M_from_jones(J[k]))


def test_polarizer_mueller_and_stokes():
    J = pm.diattenuator(1.0, 0.0, np.radians(30.0))
    assert np.allclose(pm.mueller_from_jones(J), M_linear_polarizer(np.radians(30.0)))
    assert np.allclose(pm.stokes(np.array([1, 1j])/np.sqrt(2)), [1, 0, 0, 1])


def test_jones_from_mueller_round_trip_and_purity():
    J = _random_jones(np.random.default_rng(2))
    J_back, purity = pm.jones_from_mueller(pm.mueller_from_jones(J), return_polarized_fraction=True)
    phase = np.angle(np.sum(J_back*np.conj(J), axis=(-1, -2)))
    assert np.allclose(J_back, J*np.exp(1j*phase)[:, None, None])
    assert np.allclose(purity, 1.0)
    tr = J_back[:, 0, 0] + J_back[:, 1, 1]
    assert np.allclose(tr.imag, 0, atol=1e-12) and np.all(tr.real > 0)
    # an incoherent mix of two Jones matrices depolarizes
    M_mix = (pm.mueller_from_jones(J[0]) + pm.mueller_from_jones(J[1]))/2
    assert pm.jones_from_mueller(M_mix, return_polarized_fraction=True)[1] < 0.99


def test_polarimeter_equation_and_inversion():
    J = _random_jones(np.random.default_rng(3))
    E, a = pm.generator_states(ANGLES, RETARDANCE), pm.analyzer_states(ANGLES, RETARDANCE)
    A, W = pm.analyzer_matrix(a), pm.generator_matrix(E)
    M = pm.mueller_from_jones(J)
    I = pm.polarimeter_intensities(J, a, E)
    assert np.allclose(I, A @ M @ W)
    assert np.allclose(pm.mueller_from_intensities(I, A, W), M)


def test_condition_numbers():
    optimal = pm.analyzer_matrix(pm.analyzer_states(ANGLES, RETARDANCE))
    assert pm.condition_number(optimal) == pytest.approx(np.sqrt(3), rel=1e-2)
    qwp = pm.analyzer_matrix(pm.analyzer_states(np.radians([0, 45, 90, 135])))
    assert pm.condition_number(qwp) > 1e10
    assert pm.condition_number(pm.generator_matrix(pm.generator_states(ANGLES, RETARDANCE))) == \
        pytest.approx(np.sqrt(3), rel=1e-2)


def test_photon_noise_statistics():
    E, a = pm.generator_states(ANGLES, RETARDANCE), pm.analyzer_states(ANGLES, RETARDANCE)
    J = np.broadcast_to(np.eye(2, dtype=complex), (20000, 2, 2))
    I0 = pm.polarimeter_intensities(J[:1], a, E)[0]
    I = pm.polarimeter_intensities(J, a, E, photons=1e4, rng=np.random.default_rng(4))
    assert np.allclose(I.mean(axis=0), I0, rtol=0.01, atol=1e-4)
    assert np.allclose(I.var(axis=0), I0/1e4, rtol=0.05, atol=1e-7)


def test_attach_phase_restores_scalar_phase():
    rng = np.random.default_rng(5)
    g = 0.02*rng.normal(size=(3, 50))
    d = 0.03*rng.normal(size=(3, 50))
    phase = rng.uniform(-np.pi, np.pi, 50)
    J = jp.compose(g, d, 0.9, phase)
    J_polarimetry = pm.jones_from_mueller(pm.mueller_from_jones(J))
    J_back = pm.attach_phase(J_polarimetry, np.angle(J[:, 0, 0]), np.angle(J[:, 1, 1]))
    assert np.allclose(J_back, J, atol=1e-12)


def test_eigenvalue_calibration_recovers_generator_and_analyzer():
    E = pm.generator_states(ANGLES + 0.01, RETARDANCE - 0.05, polarizer=0.004)
    a = pm.analyzer_states(ANGLES - 0.008, RETARDANCE + 0.06, polarizer=-0.006)
    references = [pm.diattenuator(0.95, 0.01, 0.0), pm.diattenuator(0.93, 0.02, np.pi/2 + 0.03),
                  pm.diattenuator(0.97, 0.96, np.pi/6 - 0.02, 1.4)]
    B0 = pm.polarimeter_intensities(np.eye(2), a, E)
    cal = pm.eigenvalue_calibration(B0, [pm.polarimeter_intensities(J, a, E) for J in references])
    W = pm.generator_matrix(E)
    W = W/np.mean(W[0])
    assert np.allclose(cal["W"], W, atol=1e-6)
    assert np.allclose(cal["A"] @ cal["W"], B0)
    assert np.allclose(cal["angles"], [0.0, np.pi/2 + 0.03, np.pi/6 - 0.02], atol=1e-6)
    assert cal["references"][2][2] == pytest.approx(1.4, abs=1e-6)
    assert cal["residual"] < 1e-8


def test_pinhole_emission():
    r = np.linspace(0, 1, 11)
    S = pm.pinhole_emission(r, 0*r, 250.0, 0.3375, 193.368)
    assert S[0] == pytest.approx(1.0) and np.all(np.diff(S) < 0)
    # one plane wave: the Airy pattern
    v = np.pi*250.0*0.3375*r/193.368
    assert np.allclose(pm.pinhole_emission(r, 0*r, 250.0, 0.3375, 193.368, sigma=0), pm.airy_intensity(v))
    uniform = pm.pinhole_emission(r, 0*r, 250.0, 0.3375, 193.368, illumination=lambda x, y: 0*x + 2.0)
    assert np.allclose(uniform, S)
    # a small pinhole blurs the illuminator's non-uniformity more than a large one
    tilt = lambda x, y: 1 + 0.05*x
    for d, limit in ((100.0, 0.002), (1000.0, 0.02)):
        ratio = pm.pinhole_emission(r, 0*r, d, 0.3375, 193.368, illumination=tilt)/pm.pinhole_emission(
            r, 0*r, d, 0.3375, 193.368)
        assert (abs(ratio[-1] - 1) < limit) == (d < 500)


def test_rotated_pupil_and_polar_mean():
    sensor = jp.PhysicalJonesPupil(retardance={5: 0.01, 1: 0.004, 2: 0.003}, diattenuation={5: 0.02, -1: 0.005})
    P = np.linspace(-0.9, 0.9, 7)
    PX, PY = np.meshgrid(P, P)
    J0 = sensor(PX, PY)
    assert np.allclose(pm.rotated_pupil(sensor, 2*np.pi)(PX, PY), J0)
    turned = np.array([pm.rotated_pupil(sensor, k*np.pi/2)(PX, PY) for k in range(4)])
    symmetric = jp.PhysicalJonesPupil(retardance={5: 0.01}, diattenuation={5: 0.02})(PX, PY)
    assert np.allclose(pm.polar_mean(turned), symmetric, atol=1e-5)
    # a rotationally symmetric pupil does not change under turns
    radial = jp.PhysicalJonesPupil(retardance={5: 0.01, -6: 0.003}, diattenuation={5: 0.02})
    assert np.allclose(pm.rotated_pupil(radial, 0.7)(PX, PY), radial(PX, PY), atol=1e-12)
