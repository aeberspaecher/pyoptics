"""Tests of pyoptics.shearing (notebook 541, lateral shearing interferometry)."""

import numpy as np
import pytest

from pyoptics import shearing as sh
from pyoptics.bases import fringe_zernike


N = 64
P = (np.arange(N) + 0.5)/N*2 - 1
PX, PY = np.meshgrid(P, P)
PUPIL = PX**2 + PY**2 <= 1
Z = {2: 0.05, 4: 0.3, 5: -0.1, 7: 0.2, 8: -0.1, 9: 0.15, 12: 0.05}


def wavefront(x, y, zernikes=Z):
    return sum(c*fringe_zernike(j, x, y) for j, c in zernikes.items())


def field(x, y):
    return np.where(x**2 + y**2 <= 1, np.exp(2j*np.pi*wavefront(x, y)), 0.0)


def test_shear_and_pitch():
    s = sh.shear_from_pitch(2.0, 0.193, 1.35)
    assert s == pytest.approx(0.193/(2.0*1.35))
    assert sh.pitch_from_shear(s, 0.193, 1.35) == pytest.approx(2.0)


def test_grating_orders():
    a = sh.grating_orders(np.arange(-2001, 2002), 0.5)
    assert a[2001] == 0.5 and a[2002] == pytest.approx(1/np.pi) and a[2003] == pytest.approx(0.0, abs=1e-15)
    assert np.sum(a**2) == pytest.approx(0.5, rel=1e-3)  # Parseval: mean of the squared transmission
    assert sh.grating_orders(1, 0.25) == pytest.approx(np.sin(np.pi/4)/np.pi)


@pytest.mark.parametrize("direction", ["x", "y"])
def test_first_harmonic_is_central_difference(direction):
    s = 3*(P[1] - P[0])
    frames = sh.shearing_frames(field, PX, PY, s, 2*np.pi*np.arange(8)/8, direction)
    D = sh.difference_from_frames(frames)
    dx, dy = (s, 0.0) if direction == "x" else (0.0, s)
    true = 2*np.pi*(wavefront(PX + dx, PY + dy) - wavefront(PX - dx, PY - dy))
    valid = sh.valid_region(PX, PY, s, direction)
    assert np.allclose(np.angle(np.exp(1j*(D - true)))[valid], 0, atol=1e-10)


def test_harmonics_and_source_grating():
    s = 3*(P[1] - P[0])
    valid = sh.valid_region(PX, PY, s, "x")
    true = 2*np.pi*(wavefront(PX + s, PY) - wavefront(PX - s, PY))
    source = lambda k: sh.grating_orders(k, 0.5)/0.5

    def error(n_steps, coherence):
        F = sh.shearing_frames(field, PX, PY, s, 2*np.pi*np.arange(n_steps)/n_steps, "x", coherence=coherence)
        return np.abs(np.angle(np.exp(1j*(sh.difference_from_frames(F) - true)))[valid]).max()

    assert error(4, None) > 0.1  # the third harmonic aliases
    assert error(5, None) > 0.01  # the fourth harmonic aliases
    assert error(5, source) < 1e-10  # gamma(2) = gamma(4) = 0
    assert error(4, source) < error(4, None)


def test_modulation_drops_outside_valid_region():
    s = 4*(P[1] - P[0])
    F = sh.shearing_frames(field, PX, PY, s, 2*np.pi*np.arange(8)/8, "x")
    _, m = sh.difference_from_frames(F, return_modulation=True)
    valid = sh.valid_region(PX, PY, s, "x")
    edge = PUPIL & ~valid
    assert m[valid].min() > m[edge].max()


def test_modal_fit_recovers_zernikes():
    terms = range(2, 16)
    sets = []
    for s in (0.05, 0.08):
        for direction in ("x", "y"):
            v = sh.valid_region(PX, PY, s, direction) & PUPIL
            dx, dy = (s, 0.0) if direction == "x" else (0.0, s)
            D = wavefront(PX[v] + dx, PY[v] + dy) - wavefront(PX[v] - dx, PY[v] - dy)
            sets.append((PX[v], PY[v], s, direction, D))
    fit, cov = sh.fit_zernikes_from_differences(sets, terms, return_covariance=True)
    for j in terms:
        assert fit[j] == pytest.approx(Z.get(j, 0.0), abs=1e-10)
    assert cov.shape == (len(terms), len(terms)) and np.all(np.diag(cov) > 0)


def test_transfer_function():
    s = 0.05
    assert sh.transfer_function(1/(2*s), s) == pytest.approx(0.0, abs=1e-12)
    assert sh.transfer_function(1/(4*s), s) == pytest.approx(2.0)


def test_zonal_reconstruction_and_lost_frequency():
    k = 3
    s = k*(P[1] - P[0])
    ripple = lambda x, y: 0.01*np.cos(np.pi*x/s)*np.cos(np.pi*y/s)  # period 2 s: invisible

    def reconstruct(W, shears):
        sets = []
        for kk in shears:
            for direction in ("x", "y"):
                ss = kk*(P[1] - P[0])
                dx, dy = (ss, 0.0) if direction == "x" else (0.0, ss)
                D = W(PX + dx, PY + dy) - W(PX - dx, PY - dy)
                sets.append((kk, direction, D, sh.valid_region(PX, PY, ss, direction) & PUPIL))
        return sh.integrate_differences(sets, PUPIL)

    inner = PUPIL & (PX**2 + PY**2 < 0.7**2)
    smooth = reconstruct(wavefront, [k]) - wavefront(PX, PY)
    assert np.nanstd(smooth[inner]) < 3e-4
    W_r = lambda x, y: wavefront(x, y) + ripple(x, y)
    one = reconstruct(W_r, [k]) - W_r(PX, PY)
    two = reconstruct(W_r, [k, 4]) - W_r(PX, PY)
    assert np.nanstd(one[inner]) > 0.5*np.std(ripple(PX, PY)[inner])
    assert np.nanstd(two[inner]) < 0.1*np.std(ripple(PX, PY)[inner])


def test_defocus_wavefront_paraxial_limit():
    dz, wavelength, NA, n = 1.0, 0.5, 0.05, 1.0
    W = sh.defocus_wavefront(PX[PUPIL], PY[PUPIL], dz, wavelength, NA, n)
    A = np.column_stack([fringe_zernike(1, PX[PUPIL], PY[PUPIL]), fringe_zernike(4, PX[PUPIL], PY[PUPIL])])
    c = np.linalg.lstsq(A, W, rcond=None)[0]
    assert c[1] == pytest.approx(dz*NA**2/(4*n*wavelength), rel=1e-3)


def test_jones_vector_field_matches_scalar():
    s = 3*(P[1] - P[0])
    steps = 2*np.pi*np.arange(8)/8
    scalar = sh.shearing_frames(field, PX, PY, s, steps, "y")
    vector = sh.shearing_frames(lambda x, y: field(x, y)[..., None]*np.array([0.6, 0.8j]), PX, PY, s, steps, "y")
    assert np.allclose(scalar, vector)
