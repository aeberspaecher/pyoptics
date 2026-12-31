#!/usr/bin/env python

"""Tests of pyoptics.mtf_bench."""

import numpy as np
from numpy.testing import assert_allclose

from pyoptics import mtf_bench as mb
from pyoptics import raytrace as rt
from pyoptics.sensor import diffraction_mtf


X = (np.arange(4096) - 2048)*0.25e-3
S = 2.0e-3
LSF = np.exp(-0.5*(X/S)**2)/(S*np.sqrt(2*np.pi))
F = np.linspace(0, 150, 31)
MTF = np.exp(-2*(np.pi*S*F)**2)


def test_lsf_of_a_gaussian():
    P = np.exp(-0.5*(X[1948:2149, None]**2 + X[1948:2149]**2)/S**2)
    assert_allclose(mb.line_spread(P, X[1] - X[0]), LSF[1948:2149], rtol=1e-6, atol=1e-6)
    assert_allclose(mb.mtf_from_lsf(X, LSF, F), MTF, atol=1e-10)


def test_slits_are_divided_out():
    scan = mb.slit_scan(X, LSF, 3e-3, 2.1e-3)
    raw = mb.mtf_from_lsf(X, scan, F)
    assert np.max(np.abs(raw - MTF)) > 0.05
    assert_allclose(raw/mb.slit_mtf(F, 3e-3, 2.1e-3), MTF, atol=1e-9)


def test_edge():
    e = mb.edge_scan(X, LSF)
    assert_allclose((e[0], e[2048], e[-1]), (0, 0.5, 1), atol=1e-10)
    assert_allclose(mb.mtf_from_edge(X, e, F), MTF, atol=1e-9)


def test_relay_is_the_diffraction_mtf():
    assert_allclose(mb.relay_mtf(F, 0.125, 0.55e-3), diffraction_mtf(F, 0.55e-3, 4.0), atol=1e-9)


def test_focal_length_and_distortion():
    w = np.radians(np.linspace(-20, 20, 11))
    t = np.tan(w)
    f, k, h0, r = mb.focal_length_and_distortion(w, 0.3 + 50*t*(1 - 0.1*t**2 + 0.2*t**4))
    assert_allclose((f, *k, h0), (50, -0.1, 0.2, 0.3), rtol=1e-8)
    assert_allclose(r, 0, atol=1e-10)


def test_nodal_slide_against_ray_trace():
    s = rt.System([rt.Surface(60.0, 8.0, n_after=1.6), rt.Surface(-200.0, 80.0, n_after=1.0)], 0, 550e-6,
                  entrance_pupil_radius=1.0).at_paraxial_focus()
    p = s.paraxial()
    zf = s.image_z
    nodal = zf - p.efl
    psi, z0 = 1e-3, 3.0
    # in the frame of the turned lens the beam arrives under -psi and is imaged to the height f*tan(psi)
    h = s.trace_pupil((0.0, psi), 0.0, 0.0)
    y = s._image_hits(h)[0][0][1]
    lab = -y*np.sign(y) + np.sin(psi)*(zf - z0)     # turn the lens and its image back about z0
    assert_allclose(lab, mb.nodal_slide_shift(psi, nodal - z0), rtol=1e-4)


def test_focus_curves():
    z = np.linspace(-1, 1, 11)
    assert_allclose(mb.focus_curves(z, [1 - (z - 0.13)**2, 2 - 3*(z + 0.4)**2]), [0.13, -0.4], atol=1e-12)
