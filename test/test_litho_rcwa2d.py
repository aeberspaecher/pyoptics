#!/usr/bin/env python
#-*- coding:utf-8 -*-

"""Check pyoptics.litho.rcwa2d: RCWA of crossed gratings.

References: the 1D RCWA for layers whose rectangles fill the period along
y (planar and conical incidence), thin films for uniform layers, energy
conservation of lossless crossed gratings, the symmetry of a square
contact array under x <-> y, Li's factorization against Laurent's, and
RigorousMask on 2D layouts against its 1D limit.
"""

import numpy as np
import pytest

from pyoptics.litho import MaskLayout, RigorousMask, rcwa
from pyoptics.litho.rcwa2d import Layer2D, rcwa2d


WL = 193.0
N_BLANK = 1.563
CR = 0.84 + 1.65j


@pytest.mark.parametrize("k_x, k_y", [(0.0, 0.0), (0.3, 0.0), (0.2, 0.25)])
def test_1d_limit(k_x, k_y):
    P, Py = 500.0, 400.0
    l1 = [rcwa.Layer(70.0, 1.0, [(30.0, 180.0, CR)]), rcwa.Layer(40.0, 1.2, [(-50.0, 100.0, 1.6)])]
    l2 = [Layer2D(70.0, 1.0, [(30.0, 0.0, 180.0, Py, CR)]),
          Layer2D(40.0, 1.2, [(-50.0, 77.0, 100.0, Py, 1.6)])]
    r1 = rcwa.rcwa(P, l1, WL, k_x, k_y, n_in=N_BLANK, n_out=1.0, n_orders=6)
    r2 = rcwa2d(P, Py, l2, WL, k_x, k_y, n_in=N_BLANK, n_out=1.0, n_orders=(6, 2))
    t2 = r2.grid(r2.t)
    assert np.allclose(t2[:, 2], r1.t, atol=1e-12)
    assert np.allclose(t2[:, [0, 1, 3, 4]], 0, atol=1e-12)
    assert np.allclose(r2.grid(r2.r)[:, 2], r1.r, atol=1e-12)


def test_uniform_layers():
    res = rcwa2d(300.0, 300.0, [Layer2D(40.0, 2.0 + 0.3j)], WL, 0.2, 0.1, n_in=N_BLANK, n_orders=2)
    ref = rcwa.rcwa(300.0, [rcwa.Layer(40.0, 2.0 + 0.3j)], WL, 0.2, 0.1, n_in=N_BLANK, n_orders=0)
    assert np.allclose(res.t[0, res.i0], ref.t[0, 0], atol=1e-13)


@pytest.mark.parametrize("k_x, k_y", [(0.0, 0.0), (0.2, 0.3)])
def test_energy_conservation(k_x, k_y):
    layers = [Layer2D(100.0, 1.5, [(0.0, 0.0, 200.0, 150.0, 1.0), (150.0, 150.0, 100.0, 100.0, 2.0)])]
    res = rcwa2d(450.0, 400.0, layers, WL, k_x, k_y, n_in=N_BLANK, n_orders=(5, 5))
    for jones in ([1, 0], [0, 1], [1, 1j]):
        R, T = res.efficiencies(jones)
        assert np.isclose(R.sum() + T.sum(), 1.0, atol=1e-10)


def test_square_symmetry():
    """A square hole on a square lattice: E_x on order (m, n) equals E_y on
    order (n, m) at normal incidence."""

    res = rcwa2d(600.0, 600.0, [Layer2D(70.0, CR, [(0.0, 0.0, 300.0, 300.0, 1.0)])], WL, n_in=N_BLANK,
                 n_orders=4)
    t = res.grid(res.t)  # (B, n, m, 2, 2)
    assert np.allclose(t[0, :, :, 0, 0], t[0, :, :, 1, 1].T, atol=1e-12)


def test_li_converges_faster():
    """Li's factorization converges much faster than Laurent's for a
    chrome contact array (the zeroth order at 7 and 11 orders)."""

    def t0(K, fac):
        r = rcwa2d(720.0, 720.0, [Layer2D(70.0, CR, [(0.0, 0.0, 360.0, 360.0, 1.0)])], WL, n_in=N_BLANK,
                   n_orders=K, factorization=fac)
        return r.t[0, r.i0, 0, 0]

    d_li = abs(t0(5, "li") - t0(9, "li"))
    d_laurent = abs(t0(5, "laurent") - t0(9, "laurent"))
    assert d_li < 0.1*d_laurent


def test_rigorous_mask_2d_layout_1d_limit():
    rig = RigorousMask([(CR, 70.0)], n_orders=8)
    m = np.arange(-3, 4)
    J1 = rig.order_jones(MaskLayout.lines_spaces(160.0, 80.0), m, [0], [0.0, 0.3], [0.0, 0.2], 1.35, WL, 4.0)
    rig2 = RigorousMask([(CR, 70.0)], n_orders=(8, 1))
    J2 = rig2.order_jones(MaskLayout(160.0, 100.0, [(0.0, 0.0, 80.0, 100.0)]), m, [-1, 0, 1], [0.0, 0.3],
                          [0.0, 0.2], 1.35, WL, 4.0)
    assert np.allclose(J2[..., 1:2, :], J1, atol=1e-12)
    assert np.allclose(J2[..., [0, 2], :], 0, atol=1e-12)
