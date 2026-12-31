#!/usr/bin/env python

"""Tests of pyoptics.uncertainty."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pyoptics.uncertainty import Budget, Input, acceptance_risk, gauge_rr


def test_input():
    rng = np.random.default_rng(0)
    for d in ("normal", "rectangular", "triangular", "arcsine"):
        q = Input(2.0, 0.3, d)
        s = q.sample(400000, rng)
        assert_allclose((s.mean(), s.std()), (2.0, q.u), rtol=5e-3)
    with pytest.raises(ValueError):
        Input(0, 1, "square")
    q = Input.from_readings([1.0, 2.0, 3.0])
    assert_allclose((q.value, q.u, q.dof), (2, 1/np.sqrt(3), 2))


def test_linear_budget():
    b = Budget(lambda a, b, c: a - 2*b + c, {"a": Input(5, 0.3), "b": Input(1, 0.2), "c": Input(0, 0.0)})
    assert_allclose((b.value, b.u), (3, 0.5))
    assert_allclose(b.sensitivities()["b"], -2)
    U, k = b.expanded(0.95)
    assert_allclose((U, k), (0.98, 1.95996), rtol=1e-4)
    assert_allclose(b.monte_carlo(400000, np.random.default_rng(1)).std(), 0.5, rtol=5e-3)
    assert "combined" in b.table()


def test_correlation():
    # a difference of two fully correlated readings has no uncertainty
    b = Budget(lambda a, b: a - b, {"a": Input(5, 0.3), "b": Input(1, 0.3)}, {("a", "b"): 1.0})
    assert_allclose(b.u, 0, atol=1e-8)
    with pytest.raises(NotImplementedError):
        b.monte_carlo()


def test_welch_satterthwaite():
    b = Budget(lambda a, b: a + b, {"a": Input(0, 1.0, dof=4), "b": Input(0, 1.0, dof=6)})
    assert_allclose(b.dof, 4/(1/4 + 1/6))
    assert b.expanded()[1] > 2.2


def test_gauge_rr():
    rng = np.random.default_rng(2)
    p, o, r = 400, 60, 4
    d = (3.0*rng.standard_normal((p, 1, 1)) + 0.5*rng.standard_normal((1, o, 1))
         + 0.4*rng.standard_normal((p, o, 1)) + 0.8*rng.standard_normal((p, o, r)))
    g = gauge_rr(d)
    assert_allclose(g["repeatability"], 0.8, rtol=0.02)
    assert_allclose(g["reproducibility"], np.hypot(0.5, 0.4), rtol=0.12)
    assert_allclose(g["parts"], 3.0, rtol=0.1)
    assert_allclose(g["ndc"], 1.41*g["parts"]/g["gauge"])


def test_risk_against_monte_carlo():
    rng = np.random.default_rng(3)
    x = 0.1 + 0.5*rng.standard_normal(2000000)
    y = x + 0.12*rng.standard_normal(x.size)
    acc, good = np.abs(y) < 0.9, np.abs(x) < 1
    k = acceptance_risk(0.5, 0.12, guard=0.1, mean=0.1)
    assert_allclose((k["consumer"], k["producer"], k["accepted"], k["bad"]),
                    (np.mean(acc & ~good), np.mean(~acc & good), acc.mean(), np.mean(~good)), rtol=0.03)


def test_perfect_measurement_has_no_risk():
    k = acceptance_risk(0.5, 0.0)
    assert k["consumer"] == 0 and k["producer"] == 0
    assert_allclose(k["bad"], 0.0455003, rtol=1e-5)
