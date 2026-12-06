"""Tests for pyoptics.fluorescence."""

import numpy as np
import pytest

from pyoptics import fluorescence as fl


def test_dye_spectra_and_filters():
    wl = np.arange(380.0, 720.0, 0.25)
    a, e = fl.dye_spectra(wl, 490, 515, shoulder=0.0)
    assert wl[np.argmax(a)] == pytest.approx(490, abs=0.5)
    assert a.max() == pytest.approx(1)
    assert np.trapezoid(e, wl) == pytest.approx(1)
    bp = fl.bandpass(wl, 525, 50, od=6)
    assert bp[np.argmin(abs(wl - 525))] == pytest.approx(0.95, rel=1e-6)
    assert bp[np.argmin(abs(wl - 470))] == pytest.approx(1e-6)
    assert bp[np.argmin(abs(wl - 500))] == pytest.approx(0.95/2, rel=1e-3)
    lp, sp = fl.longpass(wl, 495), fl.shortpass(wl, 495)
    assert lp[np.argmin(abs(wl - 495))] == pytest.approx(0.95/2, rel=1e-6)
    assert sp[np.argmin(abs(wl - 495))] == pytest.approx(0.95/2, rel=1e-6)
    assert fl.overlap(wl, np.ones_like(wl), e) == pytest.approx(1)


def test_photon_budget():
    sigma = fl.cross_section(75000)
    assert sigma == pytest.approx(3.82e-21*75000, rel=2e-3)
    I_sat = fl.saturation_intensity(sigma, 4e-9, 488)
    # at the saturation intensity the emission is half its maximum
    assert fl.emission_rate(I_sat, sigma, 4e-9, 0.9, 488) == pytest.approx(0.9/4e-9/2)
    assert fl.emission_rate(1.0, sigma, 4e-9, 0.9, 488) == pytest.approx(
        0.9*fl.excitation_rate(1.0, sigma, 488), rel=1e-4)
    assert fl.photons_before_bleaching(0.9, 3e-5) == pytest.approx(30000)
    assert fl.photon_energy(488) == pytest.approx(4.07e-19, rel=1e-3)


def test_collection_and_snr():
    assert fl.collection_efficiency(1.0, 1.0) == pytest.approx(0.5)
    assert fl.collection_efficiency(0.0) == 0
    assert fl.collection_efficiency(1.4, 1.515) == pytest.approx(0.5*(1 - np.cos(np.arcsin(1.4/1.515))))
    assert fl.snr(100.0) == pytest.approx(10)
    assert fl.snr(100.0, excess=np.sqrt(2)) == pytest.approx(10/np.sqrt(2))
    assert fl.snr(16.0, read_noise=3.0) == pytest.approx(16/5)


def test_widefield_psf_and_image():
    dx, n = 0.04, 256
    x = (np.arange(n) - n//2)*dx
    psf = fl.widefield_psf(x, x, 0.52, 1.4, n=1.515)
    assert psf.sum() == pytest.approx(1)
    # first zero of the Airy pattern at 0.61 lambda/NA
    prof = psf[n//2, n//2:]
    first_min = x[n//2:][np.argmax(np.diff(prof) > 0)]
    assert first_min == pytest.approx(0.61*0.52/1.4, abs=dx)
    defocused = fl.widefield_psf(x, x, 0.52, 1.4, n=1.515, defocus=2.0)
    assert defocused.max() < 0.05*psf.max()
    obj = np.zeros((n, n))
    obj[n//2, n//2] = 3.0
    img = fl.widefield_image([obj, obj], x, x, 0.52, 1.4, n=1.515, defoci=(0.0, 2.0))
    assert img.sum() == pytest.approx(6.0, rel=1e-6)          # each plane keeps its power
    np.testing.assert_allclose(fl.widefield_image(obj, x, x, 0.52, 1.4, n=1.515), 3*psf, atol=1e-12)


def test_widefield_image_defoci_per_plane():
    x = y = (np.arange(64) - 32)*0.05
    obj = np.zeros((64, 64))
    obj[32, 32] = 1.0
    one = fl.widefield_image([obj, obj], x, y, 0.52, 0.8, defoci=0.0)       # one defocus for all
    assert np.isclose(one.sum(), 2.0)
    with pytest.raises(ValueError):
        fl.widefield_image([obj, obj], x, y, 0.52, 0.8, defoci=(0.0, 1.0, 2.0))
