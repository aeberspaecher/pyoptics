#!/usr/bin/env python

"""Tests for diffraction-based overlay."""

import numpy as np
import pytest

from pyoptics import overlay as ov

P, WL, SUB = 0.8, 0.6, 3.9 + 0.02j
STACK = dict(films=[(1.46, 0.25)])


def test_symmetric_target_has_no_asymmetry():
    assert abs(ov.dbo_asymmetry(P, WL, 0.0, SUB, **STACK)) < 1e-12
    rp, rm = ov.first_orders(P, ov.dbo_layers(WL, P, **STACK), WL, SUB, "unpolarized")
    assert rp == pytest.approx(rm, rel=1e-9)
    assert rp > 0


def test_asymmetry_is_odd_and_periodic():
    a = ov.dbo_asymmetry(P, WL, 0.03, SUB, **STACK)
    assert a != 0
    assert ov.dbo_asymmetry(P, WL, -0.03, SUB, **STACK) == pytest.approx(-a, rel=1e-8)
    assert ov.dbo_asymmetry(P, WL, 0.03 + P, SUB, **STACK) == pytest.approx(a, rel=1e-8)


def test_no_first_orders_below_cutoff():
    rp, rm = ov.first_orders(P, ov.dbo_layers(1.0, P, **STACK), 1.0, SUB)
    assert rp == rm == 0


def test_bottom_asymmetry_mimics_overlay():
    a = ov.dbo_asymmetry(P, WL, 0.0, SUB, bottom=(0.4, 0.06, 85.0, 3.9), bottom_asymmetry=4.0,
                         **STACK)
    assert abs(a) > 1e-6


def test_overlay_formulas_invert_their_models():
    d, x = 0.02, np.linspace(-0.01, 0.01, 5)
    assert np.allclose(ov.overlay_from_asymmetries(3*(x + d), 3*(x - d), d), x)
    assert np.allclose(ov.stack_sensitivity(3*(x + d), 3*(x - d), d), 3)
    q = 2*np.pi/P
    ap, am = 0.5*np.sin(q*(x + d)), 0.5*np.sin(q*(x - d))
    assert np.allclose(ov.overlay_from_asymmetries(ap, am, d, period=P), x)
    assert np.allclose(ov.stack_sensitivity(ap, am, d, period=P), 0.5)


def test_rigorous_overlay_recovered():
    true = 0.004
    errors = []
    for d in (0.01, 0.05):
        ap = ov.dbo_asymmetry(P, WL, true + d, SUB, **STACK)
        am = ov.dbo_asymmetry(P, WL, true - d, SUB, **STACK)
        errors.append(abs(ov.overlay_from_asymmetries(ap, am, d) - true))
    # a small bias is accurate, a large one suffers from the nonlinearity of A(x)
    assert errors[0] < 2e-4 < errors[1]
