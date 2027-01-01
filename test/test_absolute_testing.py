#!/usr/bin/env python

"""Tests of pyoptics.absolute_testing."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pyoptics import absolute_testing as at
from pyoptics.bases import fringe_zernike_sum


IDX = list(range(4, 26))


def surface(c, x, y):
    return fringe_zernike_sum(dict(zip(IDX, c)), x, y)


def test_matrices_against_maps():
    rng = np.random.default_rng(0)
    c = rng.standard_normal(len(IDX))
    r, p = np.sqrt(rng.uniform(0, 1, 40)), rng.uniform(0, 2*np.pi, 40)
    x, y = r*np.cos(p), r*np.sin(p)
    t = 0.7
    xr, yr = r*np.cos(p - t), r*np.sin(p - t)
    assert_allclose(surface(at.rotation_matrix(IDX, t) @ c, x, y), surface(c, xr, yr), atol=1e-10)
    assert_allclose(surface(at.flip_matrix(IDX) @ c, x, y), surface(c, -x, y), atol=1e-10)


def test_incomplete_pairs():
    with pytest.raises(ValueError):
        at.rotation_matrix([4, 5], 0.1)


def test_sagging_flats():
    """Equal flats under their own weight do not disturb the three-flat test; unequal ones do."""
    pairs = [("A", "B", 0.0), ("A", "C", 0.0), ("B", "C", 0.0)]
    zero = {k: np.zeros(len(IDX)) for k in "ABC"}
    wa, wb, wc = np.zeros((3, len(IDX)))
    wa[0], wb[0], wc[0] = 20.0, 20.0, 31.0
    out = at.absolute_flats(at.flat_measurements(zero, IDX, pairs, sags={"A": wa, "B": wb, "C": wb}), IDX, pairs)
    for k in "ABC":
        assert_allclose(out[k], 0, atol=1e-10)
    out = at.absolute_flats(at.flat_measurements(zero, IDX, pairs, sags={"A": wa, "B": wb, "C": wc}), IDX, pairs)
    assert_allclose([out[k][0] for k in "ABC"], [wa[0] - wb[0], 0, wb[0] - wc[0]], atol=1e-10)


def test_three_flats():
    rng = np.random.default_rng(2)
    S = {k: rng.standard_normal(len(IDX)) for k in "ABC"}
    pairs = [("A", "B", 0.0), ("A", "C", 0.0), ("B", "C", 0.0)]
    # power and spherical aberration: three sums of three unknowns
    out = at.absolute_flats(at.flat_measurements(S, IDX, pairs), IDX, pairs)
    for k in "ABC":
        assert_allclose(out[k][[0, 5]], S[k][[0, 5]], atol=1e-10)
    null = at.unobservable(IDX, pairs)
    assert 4 not in null and 9 not in null and 5 in null
    # with one rotated flat (an irrational fraction of a turn) everything is found
    more = pairs + [("A", "B", np.radians(54)), ("A", "C", np.radians(54))]
    assert at.unobservable(IDX, more) == {}
    out = at.absolute_flats(at.flat_measurements(S, IDX, more), IDX, more)
    for k in "ABC":
        assert_allclose(out[k], S[k], atol=1e-9)


def test_symmetric_rotation_leaves_terms():
    pairs = [("A", "B", 0.0), ("A", "C", 0.0), ("B", "C", 0.0), ("A", "B", np.pi/2)]
    null = at.unobservable(IDX, pairs)
    assert set(null) == {17}                    # the 4 theta terms


def test_two_sphere():
    g = np.linspace(-1, 1, 41)
    X, Y = np.meshgrid(g, g)
    S = X**3 + 0.3*X*Y + Y**2
    A, D = 0.2*Y**3 + X*Y, X + X**2*Y - 0.1*X**4
    t = lambda m: m[::-1, ::-1]
    s, r = at.two_sphere_test(A + D + S, A + D + t(S), A + 0.5*(D + t(D)))
    assert_allclose(s, S, atol=1e-12)
    assert_allclose(r, A + D, atol=1e-12)


def _tiles(surf, ref, R=0.4, seed=3):
    g = np.linspace(-1, 1, 101)
    X, Y = np.meshgrid(g, g)
    Z = surf(X, Y)
    c = np.array([(a, b) for a in (-0.55, 0, 0.55) for b in (-0.55, 0, 0.55)])
    rng = np.random.default_rng(seed)
    maps = []
    for cx, cy in c:
        p = rng.uniform(-1, 1, 3)
        m = Z + ref(X - cx, Y - cy) + p[0] + p[1]*X + p[2]*Y
        maps.append(np.where((X - cx)**2 + (Y - cy)**2 <= R**2, m, np.nan))
    return g, X, Y, Z, c, np.array(maps)


def _residual(Z, S, X, Y, extra=()):
    ok = np.isfinite(S)
    B = np.column_stack([np.ones(ok.sum()), X[ok], Y[ok], *[e[ok] for e in extra]])
    d = (S - Z)[ok]
    return np.sqrt(np.mean((d - B @ np.linalg.lstsq(B, d, rcond=None)[0])**2))


def test_stitching():
    surf = lambda x, y: 0.3*np.sin(4*x)*np.cos(3*y)
    g, X, Y, Z, c, maps = _tiles(surf, lambda u, v: 0*u)
    S, k, mis = at.stitch_subapertures(maps, g, g, c)
    assert len(k) == 0 and mis < 1e-10
    assert _residual(Z, S, X, Y) < 1e-9


def test_stitching_self_calibration():
    surf = lambda x, y: 0.3*np.sin(4*x)*np.cos(3*y)
    coma = lambda u, v: u*(u**2 + v**2)
    g, X, Y, Z, c, maps = _tiles(surf, lambda u, v: 0.8*coma(u, v))
    plain, _, mis = at.stitch_subapertures(maps, g, g, c)
    S, k, mis_cal = at.stitch_subapertures(maps, g, g, c, reference_basis=[coma])
    # a cubic error is found up to a quadratic surface, which the tilts absorb
    quad = (X**2, X*Y, Y**2)
    assert _residual(Z, plain, X, Y) > 1e-3 and mis > 1e-3
    assert_allclose(k, 0.8, rtol=1e-6)
    assert mis_cal < 1e-7 and _residual(Z, S, X, Y, quad) < 1e-6


def test_reference_power_looks_like_curvature():
    power = lambda u, v: u**2 + v**2
    g, X, Y, Z, c, maps = _tiles(lambda x, y: 0*x, lambda u, v: 0.1*power(u, v))
    S, _, mis = at.stitch_subapertures(maps, g, g, c)
    assert mis < 1e-10                          # no mismatch gives it away
    assert _residual(0.1*power(X, Y), S, X, Y) < 1e-9
