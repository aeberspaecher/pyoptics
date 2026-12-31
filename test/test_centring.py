#!/usr/bin/env python

"""Tests of pyoptics.centring."""

import numpy as np
from numpy.testing import assert_allclose

from pyoptics import centring as ce


STACK = ce.Stack([61.0, -45.0, -130.0, 48.0, 400.0], [8.0, 3.0, 12.0, 4.0], [1.0, 1.5168, 1.6727, 1.0, 1.6200, 1.0])


def exact_autocollimation(stack, d, j, z_im, h_im, y0):
    """Exact 2D trace of a ray aimed at (z_im, h_im) from the front; returns the
    distance by which it misses the centre of the surface j."""
    P = np.array([stack.z[0] - 200.0, y0])
    v = np.array([z_im, h_im]) - P
    v *= np.sign(v[0])/np.linalg.norm(v)
    for i in range(j):
        C = np.array([stack.centres[i], d[i]])
        R = stack.R[i]
        w = P - C
        b, c = v @ w, w @ w - R**2
        t = -b - np.sign(R)*np.sqrt(b*b - c)
        P = P + t*v
        N = (C - P)/R
        eta = stack.n[i]/stack.n[i + 1]
        ci = v @ N
        v = eta*v + (np.sqrt(1 - eta**2*(1 - ci**2)) - eta*ci)*N
    w = np.array([stack.centres[j], d[j]]) - P
    return v[0]*w[1] - v[1]*w[0]


def test_images_against_exact_trace():
    z_im, M = ce.centre_images(STACK)
    d = 1e-3*np.array([1.0, -0.7, 0.4, 0.9, -1.3])
    h = M @ d
    assert_allclose(M, np.tril(M))
    for j in range(len(STACK)):
        # paraxial rays: heights at the first surface of about 0.05 mm
        s = 1e-2/abs(z_im[j])
        for a in (-1, 1):
            miss = exact_autocollimation(STACK, d, j, z_im[j], h[j], h[j] + a*s*(z_im[j] + 200))
            assert abs(miss) < 2e-6


def test_solve_round_trip():
    d = 1e-3*np.array([1 + 1j, -2j, 3, 1 - 1j, 0.5])
    M = ce.centre_images(STACK)[1]
    assert_allclose(ce.solve_centres(STACK, M @ d), d, atol=1e-15)
    a = ce.noise_amplification(STACK)
    assert_allclose(a[0], 1)


def test_rigid_shift_and_tilt():
    # the whole system moved: all images move with it
    M = ce.centre_images(STACK)[1]
    z_im = ce.centre_images(STACK)[0]
    assert_allclose(M @ np.ones(5), 1, atol=1e-12)
    assert_allclose(M @ STACK.centres, z_im, rtol=1e-12)


def test_circle():
    t = np.linspace(0, 2*np.pi, 36, endpoint=False)
    h, o = ce.fit_circle(ce.runout(3e-3 - 1e-3j, t, 20.0, 0.4 + 0.1j), t, 20.0)
    assert_allclose((h, o), (3e-3 - 1e-3j, 0.4 + 0.1j), atol=1e-15)


def test_element_errors():
    d = ce.lens_displacement(STACK, 3, 4, 0.01, 0.002, 0.5*(STACK.z[3] + STACK.z[4]))
    dec, tilt = ce.element_errors(STACK, d, 3, 4)
    assert_allclose((dec, tilt), (0.01, 0.002), rtol=1e-12)
    assert_allclose(ce.element_errors(STACK, d, 0, 2), 0, atol=1e-18)
    # against an axis that is itself shifted and tilted
    d2 = d + 0.3 + 0.01*STACK.centres
    assert_allclose(ce.element_errors(STACK, d2, 3, 4, axis=(0.3, 0.01)), (0.01, 0.002), rtol=1e-9)
    a, b = ce.best_axis(STACK.centres, 0.3 + 0.01*STACK.centres)
    assert_allclose((a, b), (0.3, 0.01), rtol=1e-9)
    assert_allclose(ce.surface_tilt(STACK, d2, 0, axis=(0.3, 0.01)), 0, atol=1e-15)


def test_edge_wedge():
    # tilt the rear surface about its vertex: d = tilt * R; the edges differ by tilt * D
    d = np.zeros(5)
    d[1] = 1e-3*STACK.R[1]
    assert_allclose(ce.edge_wedge(STACK, d, 0, 1, 25.0), 0.025, rtol=1e-12)
    # one full trace: thickness at +-D/2 of two shifted spheres
    d = np.array([0.02, -0.03, 0, 0, 0])
    y = np.array([-12.5, 12.5])
    t = STACK.z[1] + ((y - d[1])**2/2/STACK.R[1]) - (y - d[0])**2/2/STACK.R[0]
    assert_allclose(ce.edge_wedge(STACK, d, 0, 1, 25.0), abs(t[1] - t[0]), rtol=1e-9)
