"""Tests for pyoptics.quantum_states."""

import numpy as np
import pytest

from pyoptics import quantum_states as qs


def test_states_and_statistics():
    N = 60
    assert qs.g2_zero(qs.coherent(1.3, N)) == pytest.approx(1)
    assert qs.g2_zero(qs.thermal(0.7, N)) == pytest.approx(2, rel=1e-6)
    assert qs.g2_zero(qs.fock(3, N)) == pytest.approx(2/3)
    r = 0.6
    sq = qs.squeezed_vacuum(r, N)
    assert qs.mean_photons(sq) == pytest.approx(np.sinh(r)**2)
    assert qs.g2_zero(sq) == pytest.approx(3 + 1/np.sinh(r)**2)
    # operators against the closed forms
    assert np.allclose((qs.displacement(1.2 - 0.4j, 90) @ qs.fock(0, 90))[:N], qs.coherent(1.2 - 0.4j, N))
    assert np.allclose((qs.squeeze(r, 90) @ qs.fock(0, 90))[:N], sq)
    assert qs.quadrature_variance(sq, 0.0) == pytest.approx(np.exp(-2*r))
    assert qs.quadrature_variance(sq, np.pi/2) == pytest.approx(np.exp(2*r))
    assert qs.quadrature_variance(qs.coherent(2.0, N), 0.3) == pytest.approx(1)


def test_wigner_and_homodyne():
    N = 50
    x = np.linspace(-6, 6, 161)
    dx = x[1] - x[0]
    for s in (qs.fock(2, N), qs.displaced_squeezed(0.8, 0.4, N, phi=0.5), qs.thermal(0.5, N)):
        W = qs.wigner(s, x, x)
        assert W.sum()*dx**2 == pytest.approx(1, abs=1e-4)
        # marginals are the homodyne distributions
        assert np.allclose(W.sum(axis=0)*dx, qs.quadrature_distribution(s, x, 0.0), atol=1e-6)
        assert np.allclose(W.sum(axis=1)*dx, qs.quadrature_distribution(s, x, np.pi/2), atol=1e-6)
    assert qs.wigner(qs.fock(1, N), [0.0], [0.0])[0, 0] == pytest.approx(-1/np.pi)
    samples = qs.homodyne_samples(qs.squeezed_vacuum(0.5, N), 0.0, 100000, rng=0)
    assert np.var(samples)/0.5 == pytest.approx(np.exp(-1.0), rel=0.03)


def test_correlations_and_squeezing():
    assert qs.g2_chaotic(0.0, 1.0) == 2 and qs.g2_chaotic(0.0, 1.0, "gaussian") == 2
    assert qs.g2_single_emitter(0.0, 1.0) == 0
    t = np.array([0.0, 0.7, 50.0])
    for rabi in (0.1, 0.25, 3.0):
        g = qs.g2_resonance_fluorescence(t, 1.0, rabi)
        assert g[0] == pytest.approx(0, abs=1e-12) and g[2] == pytest.approx(1)
    assert qs.g2_with_background(0.0, 0.8) == pytest.approx(1 - 0.64)
    # simulated HBT of a single emitter: dip at zero, flat far out
    tau, counts, g = qs.hbt_coincidences(5.0, 1e6, decay_rate=1e9, efficiency=0.5, window=10e-9, bins=21, rng=1)
    assert g[10] < 0.25
    assert np.mean(g[[0, 1, -2, -1]]) == pytest.approx(1, abs=0.1)
    tau, counts, g = qs.hbt_coincidences(5.0, 1e6, efficiency=0.5, window=10e-9, bins=21, rng=2)
    assert np.mean(g) == pytest.approx(1, abs=0.05)
    # losses and the OPO
    assert qs.lossy_variance(0.0, 0.9) == pytest.approx(0.1)
    Vm, Vp = qs.opo_spectrum(0.0, 1.0, 0.5)
    assert Vm == pytest.approx(1 - 2/2.25) and Vm*Vp == pytest.approx(1)     # pure at Omega = 0
