#!/usr/bin/env python

"""Tests of pyoptics.chromatic_confocal."""

import numpy as np
import pytest

from pyoptics import chromatic_confocal as cc
from pyoptics import glasses, lci


SF66 = lci.as_index(glasses.get("N-SF66"), 1e6)
WL = np.linspace(450e-6, 700e-6, 2048)
ZF = cc.thin_lens_focus(WL, 10.0, SF66, 560e-6, 40.0)


def test_thin_lens_focus():
    assert cc.thin_lens_focus(560e-6, 10.0, SF66, 560e-6) == pytest.approx(10.0)
    assert cc.thin_lens_focus(560e-6, 10.0, SF66, 560e-6, 40.0) == pytest.approx(1/(0.1 - 0.025))
    assert np.all(np.diff(ZF) > 0)                    # blue focuses closer


def test_axial_response_and_fwhm():
    d = np.linspace(-0.02, 0.02, 400001)
    for NA in (0.2, 0.5):
        I = cc.axial_response(d, 560e-6, NA)
        assert I.max() == pytest.approx(1.0)
        above = d[I >= 0.5]
        assert above[-1] - above[0] == pytest.approx(cc.axial_fwhm(560e-6, NA), rel=1e-3)
    assert cc.axial_fwhm(560e-6, 0.05) == pytest.approx(0.886*560e-6/0.05**2, rel=0.01)


def test_plate_response():
    d = np.linspace(-0.03, 0.03, 601)
    assert cc.plate_response(d, 560e-6, 0.3, 0.0, 1.5) == pytest.approx(cc.axial_response(d, 560e-6, 0.3), abs=1e-12)
    t, n = 0.3, 1.5168
    dd = np.linspace(0, t, 30001)
    for NA in (0.1, 0.3):
        app = t - dd[np.argmax(cc.plate_response(dd, 560e-6, NA, t, n))]
        assert app == pytest.approx(cc.apparent_depth(t, n, NA/np.sqrt(2)), abs=5e-4)


def test_apparent_depth_roundtrip():
    assert cc.apparent_depth(1.0, 1.5) == pytest.approx(1/1.5)
    a = cc.apparent_depth(0.7, 1.6, 0.3)
    assert cc.thickness_from_apparent(a, 1.6, 0.3) == pytest.approx(0.7)


def test_peak_and_calibration():
    S = np.ones_like(WL)
    z_cal = np.linspace(ZF.min() + 0.02, ZF.max() - 0.02, 61)
    peaks = cc.peak_wavelength(WL, cc.detector_spectrum(z_cal, WL, ZF, S, 0.3))
    # with a flat source the peak sits at the colour focused on the surface
    assert peaks == pytest.approx(np.interp(z_cal, ZF, WL), abs=0.2e-6)
    curve = cc.calibrate(peaks, z_cal, order=7)
    z = np.linspace(z_cal[0], z_cal[-1], 37)
    z_meas = curve(cc.peak_wavelength(WL, cc.detector_spectrum(z, WL, ZF, S, 0.3)))
    assert np.max(np.abs(z_meas - z)) < 1e-4


def test_two_surfaces():
    s = cc.detector_spectrum(np.array([13.0, 13.05]), WL, ZF, np.ones_like(WL), 0.3, reflectance=[0.04, 0.03])
    single = cc.detector_spectrum(13.0, WL, ZF, np.ones_like(WL), 0.3, reflectance=0.04)
    assert s.shape == WL.shape and s.max() == pytest.approx(single.max(), rel=1e-3)
