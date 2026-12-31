#!/usr/bin/env python

"""Tests of pyoptics.csi."""

import numpy as np
import pytest

from pyoptics import csi


K = np.linspace(2*np.pi/0.75, 2*np.pi/0.45, 60)
S = csi.led_spectrum(K, 0.57, 0.1)
Z = np.arange(-3.0, 3.0, 0.04)
H = np.array([0.0, 0.3137, -1.2345])


def test_pupil_quadrature_and_obliquity():
    for NA in (0.1, 0.55, 0.95):
        c, w = csi.pupil_quadrature(NA, 24)
        assert np.sum(w) == pytest.approx(1.0)
        assert np.sum(w*c) == pytest.approx(csi.obliquity_factor(NA), rel=1e-10)
    assert csi.obliquity_factor(0.0) == 1.0
    assert csi.obliquity_factor(1e-4) == pytest.approx(1 - 1e-8/4)


def test_coherence_length():
    I = csi.correlogram(Z, np.linspace(5, 20, 400), csi.led_spectrum(np.linspace(5, 20, 400),
                                                                      0.57, 0.05))
    env = csi.envelope(I)
    above = Z[env > env.max()/2]
    assert above[-1] - above[0] == pytest.approx(csi.coherence_length(0.57, 0.05), rel=0.06)


@pytest.mark.parametrize("NA", [0.0, 0.5, 0.9])
def test_heights_from_envelope_and_fda(NA):
    I = csi.correlogram(Z, K, S, H, NA=NA)
    assert csi.envelope_peak(Z, I) == pytest.approx(H, abs=3e-3)
    assert csi.envelope_peak(Z, I, "parabola") == pytest.approx(H, abs=3e-3)
    hc, hp, K0 = csi.fda(Z, I, (2*K.min()*np.sqrt(1 - NA**2)*0.9, 2*K.max()*1.05))
    assert hc == pytest.approx(H, abs=2e-3)
    assert hp == pytest.approx(H, abs=3e-5)
    # the fringe frequency is reduced by the obliquity factor
    assert np.mean(K0)/(2*np.sum(S*K)/np.sum(S)) == pytest.approx(csi.obliquity_factor(NA),
                                                                  rel=0.03)


def test_film_reflectance_bare_and_coated():
    r_s, r_p = csi.film_reflectance([], 1.5)
    assert r_s(10.0, np.array([1.0])) == pytest.approx(-0.2)
    assert r_p(10.0, np.array([1.0])) == pytest.approx(-0.2)
    # a quarter wave MgF2 layer on glass lowers the reflectance
    r_s, _ = csi.film_reflectance([(1.38, 0.55/(4*1.38))], 1.52)
    assert abs(r_s(2*np.pi/0.55, np.array([1.0]))[0])**2 < 0.015
    # reflectance callable lists average in correlogram()
    I1 = csi.correlogram(Z, K, S, 0.0, reflectance=-0.2)
    I2 = csi.correlogram(Z, K, S, 0.0, reflectance=csi.film_reflectance([], 1.5))
    assert I1 == pytest.approx(I2)


def test_metal_phase_offset():
    # Al and glass differ in the phase of r: the phase heights differ by -delta arg(r)/(2 k)
    hp = []
    for n in (1.5, 1.0 + 6.5j):
        I = csi.correlogram(Z, K, S, 0.0, reflectance=csi.film_reflectance([], n))
        hp.append(csi.fda(Z, I, (2*K.min()*0.9, 2*K.max()*1.05))[1])
    r_al = (1 - (1.0 + 6.5j))/(1 + (1.0 + 6.5j))
    k0 = np.sum(S*K)/np.sum(S)
    assert hp[1] - hp[0] == pytest.approx(-np.angle(-r_al)/(2*k0), abs=2e-3)


def test_profile_scan_flat_and_step():
    x = np.arange(256)*0.1
    z = np.arange(-2.0, 2.5, 0.04)
    P = csi.profile_scan(x, 0.2 + 0*x, z, K[::3], S[::3], 0.4, n_illumination=5)
    assert np.std(P, axis=1).max() < 1e-12
    assert csi.envelope_peak(z, P.T) == pytest.approx(0.2, abs=1e-4)
    h = np.where(np.abs(x - 12.8) < 6.4, 0.3, 0.0)
    P = csi.profile_scan(x, h, z, K[::3], S[::3], 0.4, n_illumination=5)
    _, hp, _ = csi.fda(z, P.T, (2*K.min()*0.85, 2*K.max()*1.05))
    assert hp[128] == pytest.approx(0.3, abs=2e-3) and hp[5] == pytest.approx(0.0, abs=2e-3)


def test_film_bottom_appears_below_the_top():
    # a thick film: the second envelope lies the optical thickness below the top
    k = np.linspace(2*np.pi/0.75, 2*np.pi/0.42, 80)
    S = csi.led_spectrum(k, 0.57, 0.1)
    z = np.arange(-8.0, 2.0, 0.02)
    I = csi.correlogram(z, k, S, 0.0, NA=0.1,
                        reflectance=csi.film_reflectance([(1.46, 3.0)], 3.9 + 0.02j))
    env = csi.envelope(I)
    lower = z < -2.0
    assert z[lower][np.argmax(env[lower])] == pytest.approx(-3.0*1.46, abs=0.25)


def test_scan_positions():
    z = np.linspace(-2.0, 2.0, 101)
    assert np.allclose(csi.scan_positions(z), z)
    za = csi.scan_positions(z, gain=0.01, bow=0.03)
    assert za[0] == pytest.approx(z[0]) and za[-1] == pytest.approx(z[-1] + 0.04)
    assert za[50] - z[50] == pytest.approx(0.03 + 0.02)
    zv = csi.scan_positions(z, vibration=[(0.005, 25.0, 0.0)], frame_rate=100.0)
    assert zv[1] - z[1] == pytest.approx(0.005)          # a quarter period after the first frame


def test_scan_errors_and_monitored_scan():
    h = np.linspace(-1.0, 1.0, 21)
    z_act = csi.scan_positions(Z, gain=0.01)
    I = csi.correlogram(z_act, K, S, h, reflectance=-0.2)
    band = (2*K.min()*0.9, 2*K.max()*1.05)
    _, hp_nominal, _ = csi.fda(Z, I, band, phase_gap=np.pi)
    _, hp_measured, _ = csi.fda(z_act, I, band, phase_gap=np.pi)
    # a scan 1 % too long makes heights 1 % too small (relative to the scan start)
    assert hp_nominal - Z[0] == pytest.approx((h - Z[0])/1.01, abs=2e-4)
    assert hp_measured == pytest.approx(h, abs=2e-4)


def test_groove_depth():
    x = np.linspace(-40.0, 40.0, 801)
    profile = np.where(np.abs(x) < 10, -0.7, 0.0) + 0.003*x + 0.2
    assert csi.groove_depth(x, profile, 0.0, 20.0) == pytest.approx(0.7)
    assert csi.groove_depth(x, np.stack([profile, -profile]), 0.0, 20.0) == pytest.approx([0.7, -0.7])


def test_tilt_return():
    assert csi.tilt_return(0.3, 0.0) == pytest.approx(1.0)
    assert csi.tilt_return(0.3, np.arcsin(0.3)*1.02) == 0.0
    # half the light where the incident and returned cones overlap by half
    t = np.radians(np.linspace(0, 20, 401))
    f = csi.tilt_return(0.3, t)
    assert np.all(np.diff(f) <= 1e-12)
    assert t[np.argmin(abs(f - 0.5))] == pytest.approx(0.404*0.3, rel=0.05)


def test_pixel_fringe_contrast():
    K0 = 2*2*np.pi/0.57
    assert csi.pixel_fringe_contrast(0.0, 1.0, K0) == 1.0
    assert csi.pixel_fringe_contrast(np.arctan(2*np.pi/K0/1.0), 1.0, K0) == pytest.approx(0.0, abs=1e-12)
    # against a direct average of the fringes within the pixel
    slope, p = 0.2, 0.8
    hh = np.linspace(-0.5, 0.5, 20001)*p*np.tan(slope)
    assert csi.pixel_fringe_contrast(slope, p, K0) == pytest.approx(np.mean(np.cos(K0*hh)), abs=1e-4)


def test_stitch_recovers_piston_and_tilt():
    rng = np.random.default_rng(2)
    rows, cols = np.mgrid[0:40, 0:150]
    surface = np.sin(cols/7.0) + 0.3*np.cos(rows/5.0 + cols/11.0)
    tiles, offsets = [], []
    for c in range(0, 120, 30):
        r, q = np.mgrid[0:40, 0:50]
        tiles.append(surface[:, c:c + 50] + rng.normal() + 0.01*rng.normal()*r + 0.01*rng.normal()*q)
        offsets.append((0, c))
    tiles[2][5:9, 10:14] = np.nan
    mosaic, coeffs = csi.stitch(tiles, offsets)
    assert coeffs.shape == (4, 3) and np.all(coeffs[0] == 0)
    d = (mosaic - surface[:, :mosaic.shape[1]])
    A = np.stack([np.ones(d.size), rows[:, :mosaic.shape[1]].ravel(), cols[:, :mosaic.shape[1]].ravel()], axis=1)
    resid = d.ravel() - A @ np.linalg.lstsq(A, d.ravel(), rcond=None)[0]
    assert np.max(np.abs(resid)) < 1e-9
    mosaic_p, coeffs_p = csi.stitch(tiles, offsets, terms="piston")
    assert coeffs_p.shape == (4, 1)
