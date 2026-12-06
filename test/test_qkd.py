"""Tests for pyoptics.qkd."""

import numpy as np
import pytest
from scipy.optimize import brentq

from pyoptics import qkd


def test_bb84_and_secret_fraction():
    r = qkd.bb84(200000, intercept=1.0, rng=1)
    assert r["qber"] == pytest.approx(0.25, abs=0.005)
    assert r["eve_information"] == pytest.approx(0.5, abs=0.005)
    r = qkd.bb84(200000, error_rate=0.03, loss=0.5, rng=2)
    assert r["qber"] == pytest.approx(0.03, abs=0.003)
    assert r["sifted"].mean() == pytest.approx(0.25, abs=0.005)
    assert brentq(lambda q: qkd.secret_fraction(q) - 1e-12, 0.05, 0.2) == pytest.approx(0.110, abs=1e-3)
    assert qkd.binary_entropy(0.5) == pytest.approx(1) and qkd.binary_entropy(0.0) == 0


def test_decoy_key_rates():
    # Lo, Ma and Chen (2005) with the GYS parameters: about 142 km with decoys
    kw = dict(dark=1.7e-6, misalignment=0.033, ec_efficiency=1.22)
    L = np.arange(0, 200, 1.0)
    eta = qkd.channel_transmittance(L, 0.21)*0.045
    R_dec, mu = qkd.optimal_key_rate(eta, method="decoy", **kw)
    R_vw, _ = qkd.optimal_key_rate(eta, method="vacuum+weak", **kw)
    R_gllp, _ = qkd.optimal_key_rate(eta, method="gllp", **kw)
    assert 138 <= L[R_dec > 0].max() <= 146
    assert L[R_gllp > 0].max() < 60
    assert np.all(R_vw <= R_dec + 1e-15)
    assert 0.4 < mu[0] < 0.6
    # the decoy bounds are tight when the true yields are used
    eta0 = 1e-3
    Qm, Em = qkd.wcp_gain_error(0.5, eta0, 1e-6, 0.01)
    Qn, En = qkd.wcp_gain_error(0.05, eta0, 1e-6, 0.01)
    Y1, e1 = qkd.decoy_bounds(0.5, 0.05, Qm, Qn, En, 1e-6)
    Y1_true, e1_true = qkd.single_photon_gain_error(eta0, 1e-6, 0.01)
    assert Y1 <= Y1_true and Y1 == pytest.approx(Y1_true, rel=0.05)
    assert e1 >= e1_true - 1e-12


def test_chsh():
    assert qkd.chsh(1.0) == pytest.approx(2*np.sqrt(2))
    assert qkd.chsh(1/np.sqrt(2)) == pytest.approx(2)
