#!/usr/bin/env python

"""Tests for roughness metrology: bands, filters, transfer functions, tip
dilation and the inversion of scatter data."""

from functools import partial

import numpy as np
import pytest

from pyoptics import csi
from pyoptics import polishing as po
from pyoptics import roughness as rg
from pyoptics import surface_scatter as ss


def _psd(rms, B, C):
    A = (rms/ss.k_correlation_rms(1.0, B, C))**2
    return A, partial(ss.k_correlation_psd, A=A, B=B, C=C)


def test_band_rms_against_k_correlation():
    A, psd = _psd(0.001, 10.0, 1.5)
    for lo, hi in ((0.01, 1.0), (0.5, 50.0)):
        assert rg.psd_band_rms(psd, lo, hi) == pytest.approx(
            ss.k_correlation_rms(A, 10.0, 1.5, lo, hi), rel=1e-4)


def test_profile_psd_has_the_variance():
    # the 1D PSD of an isotropic surface integrates to the same variance
    A, psd = _psd(0.001, 5.0, 2.0)
    fx = np.geomspace(1e-4, 1e3, 800)
    p1 = rg.psd_profile(psd, fx)
    var = 2*np.sum(0.5*(p1[1:] + p1[:-1])*np.diff(fx))
    assert np.sqrt(var) == pytest.approx(0.001, rel=2e-3)


def test_profile_psd_of_a_random_surface():
    _, psd = _psd(0.001, 5.0, 1.5)
    x = np.arange(512)*0.25
    Z = po.random_surface(x, x, psd, seed=3)
    f, p = rg.profile_psd(x, Z)
    mid = (f > 0.1) & (f < 1.0)
    ratio = p[mid]/rg.psd_profile(psd, f[mid])
    assert np.median(ratio) == pytest.approx(1.0, abs=0.1)
    # Parseval without the window
    f, p = rg.profile_psd(x, Z, window=False)
    df = f[1] - f[0]
    assert 2*np.sum(p)*df == pytest.approx(np.mean(Z.var(axis=1)), rel=0.02)


def test_random_profile():
    _, psd = _psd(0.01, 3.0, 2.0)
    x = np.arange(4096)*0.05
    z = rg.random_profile(x, psd, n_profiles=200, seed=2)
    # the window (205 µm) holds almost all of the variance
    assert np.sqrt(np.mean(z.var(axis=1))) == pytest.approx(0.01, rel=0.03)
    f, p = rg.profile_psd(x, z)
    mid = (f > 0.05) & (f < 3)
    assert np.median(p[mid]/rg.psd_profile(psd, f[mid])) == pytest.approx(1.0, abs=0.05)


def test_gaussian_filter():
    assert rg.gaussian_filter_transmission(1/80.0, 80.0) == pytest.approx(0.5)
    assert rg.gaussian_filter_transmission(0.3, 0.0) == 1.0
    x = np.arange(256)*1.0
    X, Y = np.meshgrid(x, x)
    Z = np.sin(2*np.pi*X/32) + 0.1*np.sin(2*np.pi*Y/4)
    R = rg.iso_filter(x, x, Z, lambda_c=32.0)
    # the 32 period passes the L-filter's high pass with 1 - 0.5
    assert np.ptp(R[:, 0] - 0.1*np.sin(2*np.pi*x/4)*(1 - rg.gaussian_filter_transmission(1/4, 32)))\
        == pytest.approx(0.0, abs=1e-9)
    assert np.ptp(R[0]) == pytest.approx(2*0.5, rel=1e-3)


def test_csi_itf_limits():
    f = np.array([0.0, 0.5, 2*0.3/0.6, 3.0])
    itf = rg.csi_itf(f, 0.3, 0.6)
    assert itf[0] == pytest.approx(1.0)
    assert itf[2] == pytest.approx(0.0, abs=1e-12) and itf[3] == 0.0
    nu = 0.5*0.6/0.6
    assert itf[1] == pytest.approx(2/np.pi*(np.arccos(nu) - nu*np.sqrt(1 - nu**2)))
    assert rg.csi_itf(0.25, 0.3, 0.6, dim=1) == pytest.approx(0.75)


def test_csi_itf_against_profile_scan():
    # small sinusoids measured by a simulated CSI with a 1D pupil follow the
    # spectrum averaged triangle
    k = np.linspace(2*np.pi/0.66, 2*np.pi/0.48, 16)
    S = csi.led_spectrum(k, 0.57, 0.10)
    NA, L, N = 0.3, 64.0, 128
    x = np.arange(N)*L/N
    z = np.arange(-2.0, 2.0, 0.04)
    for m in (8, 32, 48):
        f = m/L
        h = 0.002*np.sin(2*np.pi*f*x)
        I = csi.profile_scan(x, h, z, k, S, NA, n_illumination=31, reflectance=-0.2)
        _, hp, _ = csi.fda(z, I.T, (2*k.min()*np.sqrt(1 - NA**2)*0.85, 2*k.max()*1.02),
                           phase_gap=np.pi)
        amp = 2*np.abs(np.sum(hp*np.exp(-2j*np.pi*f*x)))/N
        model = rg.csi_itf(f, NA, 2*np.pi/k, S, dim=1)
        assert amp/0.002 == pytest.approx(model, abs=0.04)


def test_measure_map_binning_and_noise():
    x = np.arange(64)*0.5
    X, Y = np.meshgrid(x, x)
    Z = np.sin(2*np.pi*X/16)
    xm, ym, Zm = rg.measure_map(x, x, Z, binning=4)
    assert Zm.shape == (16, 16) and xm[0] == pytest.approx(0.75)
    # a sinusoid of 32 cells per period averaged over 4 cells (the discrete
    # form of sinc(4/32))
    amp = 2*np.abs(np.fft.fft(Zm[0])[2])/16
    assert amp == pytest.approx(np.sin(4*np.pi/32)/(4*np.sin(np.pi/32)), rel=1e-9)
    _, _, Zn = rg.measure_map(x, x, 0*Z, noise_rms=0.1, seed=1)
    assert Zn.std() == pytest.approx(0.1, rel=0.05)
    assert rg.noise_floor_psd(0.1, 0.5)*(1/0.5)**2 == pytest.approx(0.01)


def test_tip_dilation():
    x = np.arange(401)*0.01
    # a flat surface and a large period are unchanged
    assert np.allclose(rg.tip_dilation(x, None, np.zeros_like(x), 0.05), 0)
    z = 0.001*np.sin(2*np.pi*x/2.0)
    assert np.allclose(rg.tip_dilation(x, None, z, 0.02), z, atol=1e-6)
    # a sharp valley is filled: a sphere of radius R in a V groove of slope s
    # touches both flanks and its apex stays R (sqrt(1 + s**2) - 1) above the
    # bottom
    s = 0.5
    zv = s*np.abs(x - x.mean())
    img = rg.tip_dilation(x, None, zv, 0.1)
    expected = 0.1*(np.sqrt(1 + s**2) - 1)
    assert img.min() == pytest.approx(expected, rel=0.02)
    # peaks are kept: dilation never lowers a point
    zr = np.random.default_rng(0).standard_normal(401)*0.01
    assert np.all(rg.tip_dilation(x, None, zr, 0.05) >= zr)
    # 2D: the same groove along y
    X, Y = np.meshgrid(x[:101], x[:20])
    Zv = s*np.abs(X - x[:101].mean())
    img2 = rg.tip_dilation(x[:101], x[:20], Zv, 0.1)
    assert img2.min() == pytest.approx(expected, rel=0.02)


def test_tip_cone():
    # a deep, narrow groove: with a cone the tip stops higher than a sphere
    # of the same radius
    x = np.arange(600)*0.01
    z = np.where(np.abs(x - 3) < 0.3, -1.0, 0.0)
    sphere = rg.tip_dilation(x, None, z, 0.02)
    cone = rg.tip_dilation(x, None, z, 0.02, half_angle=np.radians(10))
    assert sphere.min() == pytest.approx(-1.0)
    # the cone, 10 deg half angle, fits 0.3/tan(10 deg) ~ 1.7 deep: reaches
    # the bottom too, a 60 deg cone does not
    wide = rg.tip_dilation(x, None, z, 0.02, half_angle=np.radians(60))
    assert cone.min() == pytest.approx(-1.0)
    assert wide.min() > -0.6


def test_tip_limit_frequency():
    R, a = 0.01, 0.001
    f = rg.tip_limit_frequency(R, a)
    assert a*(2*np.pi*f)**2 == pytest.approx(1/R)


def test_psd_from_bsdf_inverts_rayleigh_rice():
    _, psd = _psd(0.001, 10.0, 1.5)
    th = np.radians(np.linspace(1, 80, 50))
    for ti in (0.0, np.radians(30)):
        b = ss.rayleigh_rice_bsdf(psd, 0.633, ti, th, reflectance=0.9)
        f, p = rg.psd_from_bsdf(b, 0.633, th, ti, reflectance=0.9)
        assert np.allclose(p, psd(f), rtol=1e-10)


def test_tis_rms_and_band():
    A, psd = _psd(0.001, 10.0, 1.5)
    lam = 0.633
    lo, hi = rg.tis_band(lam)
    assert lo == pytest.approx(np.sin(np.radians(2))/lam)
    tis = ss.tis_from_psd(psd, lam, beta_min=np.sin(np.radians(2)))
    sigma = rg.rms_from_tis(tis, lam)
    # the cos(theta_s) of Rayleigh-Rice makes it a little smaller than the
    # band rms
    band = ss.k_correlation_rms(A, 10.0, 1.5, lo, 1/lam)
    assert sigma == pytest.approx(band, rel=0.05)
    assert rg.rms_from_tis((4*np.pi*0.002/lam)**2, lam) == pytest.approx(0.002)


def test_combine_and_fit():
    A, B, C = 2e-6, 20.0, 1.6
    psd = partial(ss.k_correlation_psd, A=A, B=B, C=C)
    f = np.geomspace(1e-3, 100, 200)
    f1, f2 = np.geomspace(1e-3, 1, 80), np.geomspace(0.1, 100, 80)
    seg = [(f1, psd(f1)*1.2, 1e-3, 1.0), (f2, psd(f2)/1.2, 0.1, 100.0)]
    p, n = rg.combine_psds(f, seg)
    both = n == 2
    assert np.allclose(p[both], psd(f[both]), rtol=1e-3)
    assert np.allclose(p[~both], psd(f[~both])*np.where(f[~both] < 0.1, 1.2, 1/1.2), rtol=1e-3)
    gap, n2 = rg.combine_psds(np.array([1e-4, 0.5]), seg[:1])
    assert np.isnan(gap[0]) and n2[1] == 1
    Af, Bf, Cf = rg.fit_k_correlation(f, psd(f))
    assert (Af, Bf, Cf) == pytest.approx((A, B, C), rel=1e-4)
