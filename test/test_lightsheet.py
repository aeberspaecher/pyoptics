#!/usr/bin/env python

"""Tests for light-sheet and two-photon microscopy."""

import numpy as np
import pytest

from pyoptics import lightsheet as ls
from pyoptics import microscopy as mic
from pyoptics.utils import fwhm, grid2d


def test_gaussian_sheet():
    p = ls.gaussian_sheet_parameters(0.488, 0.05)
    assert p["waist"] == pytest.approx(0.488/(np.pi*0.05))
    # field of view grows with the square of the thickness
    q = ls.gaussian_sheet_parameters(0.488, 0.1)
    assert p["fov"]/q["fov"] == pytest.approx((p["thickness"]/q["thickness"])**2)
    assert ls.gaussian_sheet(p["rayleigh_range"], 0.0, 0.488, 0.05) == pytest.approx(2**-0.5)
    z = np.linspace(-10, 10, 2001)
    assert fwhm(z, ls.gaussian_sheet(0.0, z, 0.488, 0.05)) == pytest.approx(p["thickness"], rel=1e-3)


def test_beam_length_matches_psf():
    # a fine pupil sampling (large window) for an accurate axial profile
    x, y, _, _ = grid2d(-32, 32, -32, 32, 256)
    z = np.linspace(-30, 30, 241)
    h = mic.psf_3d(x, y, z, 0.488, 0.3, n=1.33)
    I = np.abs(h[:, 128, 128])**2
    assert fwhm(z, I) == pytest.approx(ls.beam_length(0.488, 0.3, 0.0, 1.33), rel=0.01)
    # a thin annulus focuses much longer
    assert ls.beam_length(0.488, 0.5, 0.45) > 5*ls.beam_length(0.488, 0.5)


def test_scanned_profiles():
    z = np.linspace(-25, 25, 1001)
    g = ls.scanned_beam_profile(z, 0.488, 0.5)
    b = ls.scanned_beam_profile(z, 0.488, 0.5, 0.45)
    assert g[np.argmin(np.abs(z))] == pytest.approx(1)
    assert np.allclose(g, g[::-1], atol=1e-6)
    # the same core, but the Bessel beam puts most of its light into the skirt
    assert fwhm(z, b) == pytest.approx(fwhm(z, g), rel=0.15)
    out = np.abs(z) > 2
    assert b[out].sum()/b.sum() > 3*g[out].sum()/g.sum()


def test_two_photon_sectioning():
    x, y, _, _ = grid2d(-6, 6, -6, 6, 128)
    z = np.linspace(-6, 6, 25)
    h = mic.psf_3d(x, y, z, 0.92, 0.8, n=1.33)
    one = mic.plane_response(np.abs(h)**2)
    two = mic.plane_response(ls.two_photon_psf(h))
    assert np.ptp(one) < 0.05
    assert two[0] < 0.1
    assert ls.ballistic_fraction(200.0, 100.0) == pytest.approx(np.exp(-2))
