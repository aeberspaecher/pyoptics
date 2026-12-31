#!/usr/bin/env python

"""Tests of pyoptics.profilometry."""

import numpy as np
from numpy.testing import assert_allclose

from pyoptics import profilometry as pf


A = pf.Asphere(30.0, -0.8, (2e-6, -3e-9))
R = np.linspace(-12, 12, 2001)


def test_asphere():
    h = 1e-5
    assert_allclose(A.slope(R), (A.sag(R + h) - A.sag(R - h))/(2*h), atol=1e-9)
    assert_allclose(pf.Asphere(20.0).best_fit_sphere(8.0), 20.0)


def test_ball():
    # on a sphere the ball centre runs on a sphere with a smaller radius
    s = pf.Asphere(20.0)
    x, z = pf.ball_path(s, R, 2.0)
    assert_allclose(x**2 + (z + 2.0 - 20.0)**2, 18.0**2, rtol=1e-12)
    x, z = pf.ball_path(A, R, 1.5)
    xs, zs = pf.ball_correction(x, z, 1.5)
    assert_allclose(zs[5:-5], A.sag(xs[5:-5]), atol=2e-7)


def test_radius_error():
    x, z = pf.ball_path(A, R, 1.5)
    xs, zs = pf.ball_correction(x, z, 1.5 - 1e-3)
    d = zs - A.sag(xs)
    assert_allclose((d - pf.radius_error_signature(A, xs, 1e-3))[5:-5], 0, atol=3e-7)


def test_place_is_a_rigid_motion():
    shift, tilt = (0.02, -0.03, 0.05), (1e-4, -2e-4)
    x, y = np.random.default_rng(0).uniform(-8, 8, (2, 200))
    z = pf.place(A, x, y, shift, tilt)
    # undo the motion with the (small angle) rotation: the points lie on the asphere
    ax, ay = tilt
    u, v, w = x - shift[0], y - shift[1], z - shift[2]
    a, b, c = u - ay*w, v + ax*w, w + ay*u - ax*v
    assert_allclose(c, A.sag(np.hypot(a, b)), atol=2e-6)


def test_fit_position():
    x, y, phi = pf.spiral(12.0, 20, 3000)
    form = lambda a, b: 1e-4*np.cos(3*np.arctan2(b, a))*(np.hypot(a, b)/12)**3
    z = pf.place(A, x, y, (0.02, -0.01, 0.1), (2e-4, 1e-4), form)
    r = pf.fit_position(A, x, y, z)
    assert_allclose(r["shift"], (0.02, -0.01, 0.1), atol=5e-4)
    assert_allclose(r["tilt"], (2e-4, 1e-4), atol=1e-5)
    assert_allclose(r["residual"], form(x - 0.02, y + 0.01), atol=5e-6)
    # without a form error the position is exact
    r0 = pf.fit_position(A, x, y, pf.place(A, x, y, (0.02, -0.01, 0.1), (2e-4, 1e-4)))
    assert_allclose(r0["shift"], (0.02, -0.01, 0.1), atol=1e-9)
    # a sphere cannot tell shift from tilt
    s = pf.Asphere(30.0)
    r2 = pf.fit_position(s, x, y, pf.place(s, x, y, (0.02, 0, 0)))
    assert r2["condition"] > 20*r["condition"]


def test_fit_radius():
    x, y, phi = pf.spiral(12.0, 10, 1000)
    z = pf.Asphere(30.01, -0.8, (2e-6, -3e-9)).sag(np.hypot(x, y))
    r = pf.fit_position(A, x, y, z, fit_radius=True)
    assert_allclose(1/(1/30.0 + r["curvature_error"]), 30.01, rtol=1e-8)
    assert_allclose(r["residual"], 0, atol=1e-9)


def test_spindle_error():
    x, y, phi = pf.spiral(12.0, 5, 100)
    e = pf.spindle_error(A, x, y, phi, axial=1.0, radial=2.0)
    assert_allclose(e, np.cos(2*phi)*(1 + 2*A.slope(np.hypot(x, y))))
