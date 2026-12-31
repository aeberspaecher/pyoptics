#!/usr/bin/env python

"""Tests of pyoptics.glass_testing."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pyoptics import glass_testing as gt


def test_minimum_deviation_is_the_minimum():
    A, n = np.radians(60), 1.5168
    inc = np.linspace(np.radians(35), np.radians(70), 200001)
    dev = gt.prism_deviation(n, A, inc)
    assert_allclose(np.nanmin(dev), gt.minimum_deviation(n, A), rtol=1e-9)
    assert_allclose(gt.index_from_minimum_deviation(gt.minimum_deviation(n, A), A), n, rtol=1e-14)
    # symmetric passage: sin(i) = n sin(A/2)
    assert_allclose(np.sin(inc[np.nanargmin(dev)]), n*np.sin(A/2), atol=1e-4)


def test_minimum_deviation_uncertainty_against_differences():
    A, n, h = np.radians(60), 1.62, 1e-6
    d = gt.minimum_deviation(n, A)
    da = (gt.index_from_minimum_deviation(d, A + h) - gt.index_from_minimum_deviation(d, A - h))/2
    dd = (gt.index_from_minimum_deviation(d + h, A) - gt.index_from_minimum_deviation(d - h, A))/2
    u, a, b = gt.minimum_deviation_uncertainty(n, A, h, h)
    assert_allclose((a, b, u), (abs(da), abs(dd), np.hypot(da, dd)), rtol=1e-6)


@pytest.mark.parametrize("n", [1.45, 1.5168, 1.62, 1.75])
def test_vblock_against_ray_trace(n):
    N = 1.62
    # 2D vector refraction at the two faces of the V and the exit face
    d = np.array([1.0, 0.0])

    def refract(d, normal, n1, n2):
        ci = d @ normal
        eta = n1/n2
        return eta*d + (np.sqrt(1 - eta**2*(1 - ci**2)) - eta*ci)*normal

    s = np.sqrt(0.5)
    d = refract(d, np.array([s, s]), N, n)
    d = refract(d, np.array([s, -s]), n, N)
    d = refract(d, np.array([1.0, 0.0]), N, 1.0)
    theta = gt.vblock_angle(n, N)
    assert_allclose(abs(np.arctan2(d[1], d[0])), abs(theta), atol=1e-12)
    assert abs(n - N) < 1e-12 or np.sign(theta) == np.sign(n - N)
    assert_allclose(gt.index_from_vblock(theta, N), n, rtol=1e-12)


def test_melt_dispersion():
    cat = lambda w: 1.5 + 0.004/w**2
    melt = lambda w: cat(w) + 3e-4 + 2e-6/w**2
    wl = np.array([0.4358, 0.4861, 0.5876, 0.6563])
    n, _ = gt.fit_melt_dispersion(wl, melt(wl), cat)
    assert_allclose(n(np.array([0.5, 0.7])), melt(np.array([0.5, 0.7])), atol=1e-12)


def test_disk_compression():
    F, R, t = 500.0, 25.0, 10.0
    s_x, s_y, t_xy = gt.disk_compression_stress(0.0, 0.0, F, R, t)
    assert_allclose((s_x, s_y, t_xy), (F/(np.pi*R*t), -3*F/(np.pi*R*t), 0), atol=1e-12)
    # equilibrium: div(sigma) = 0, and the force through the plane y = 0
    h = 1e-3
    x0, y0 = 6.0, 9.0
    f = lambda x, y: np.array(gt.disk_compression_stress(x, y, F, R, t))
    dx, dy = (f(x0 + h, y0) - f(x0 - h, y0))/(2*h), (f(x0, y0 + h) - f(x0, y0 - h))/(2*h)
    assert_allclose((dx[0] + dy[2], dx[2] + dy[1]), 0, atol=1e-7)
    x = np.linspace(-R, R, 20001)[1:-1]
    assert_allclose(np.sum(f(x, 0*x)[1])*(x[1] - x[0])*t, -F, rtol=1e-6)
    # stress free rim
    phi = 0.4
    n = np.array([np.cos(phi), np.sin(phi)])
    sx, sy, sxy = f(*(R*(1 - 1e-9)*n))
    assert_allclose((sx*n[0] + sxy*n[1], sxy*n[0] + sy*n[1]), 0, atol=1e-6)


def test_annealing_stress():
    R, s = 50.0, -5.0
    f = lambda x, y: np.array(gt.annealing_stress(x, y, R, s))
    h, x0, y0 = 1e-3, 11.0, 23.0
    dx, dy = (f(x0 + h, y0) - f(x0 - h, y0))/(2*h), (f(x0, y0 + h) - f(x0, y0 - h))/(2*h)
    assert_allclose((dx[0] + dy[2], dx[2] + dy[1]), 0, atol=1e-8)
    opd, axis = gt.stress_opd(*f(R*(1 - 1e-12), 0.0), 10.0)
    assert_allclose(opd, 2.77e-6*5*10, rtol=1e-6)
    assert_allclose(gt.stress_opd(*f(0.0, 0.0), 10.0)[0], 0, atol=1e-15)
    assert_allclose(np.cos(axis), 0, atol=1e-6)         # hoop compression: the fast axis is tangential


def test_polariscope_round_trip():
    rng = np.random.default_rng(1)
    delta, theta = rng.uniform(0.01, 1.5, 50), rng.uniform(0, np.pi, 50)
    frames = gt.polariscope_frames(delta, theta)
    beta = np.array([0, np.pi/4, np.pi/2, 3*np.pi/4])[:, None]
    assert_allclose(frames, 0.5*(1 + np.sin(delta)*np.sin(2*(beta - theta))), atol=1e-12)
    d, a = gt.polariscope_evaluate(frames)
    assert_allclose(d, delta, atol=1e-7)
    assert_allclose(np.sin(a - theta), 0, atol=1e-7)


def test_polariscope_background():
    kw = {"quarter_wave_error": 0.03}
    f, b = gt.polariscope_frames(0.02, 0.7, **kw), gt.polariscope_frames(0.0, 0.0, **kw)
    assert abs(gt.polariscope_evaluate(f)[0] - 0.02) > 0.005
    d, a = gt.polariscope_evaluate(f, b)
    assert_allclose((d, a), (0.02, 0.7), rtol=0.02)


def test_stress_axis():
    # compression along 30 degrees: the fast axis points along it
    c, s = np.cos(np.pi/6), np.sin(np.pi/6)
    opd, axis = gt.stress_opd(-c*c, -s*s, -c*s, 10.0)
    assert_allclose((opd, axis), (2.77e-5, np.pi/6), rtol=1e-12)
