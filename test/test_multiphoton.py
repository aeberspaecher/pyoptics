"""Tests for pyoptics.multiphoton."""

import itertools

import numpy as np
import pytest

from pyoptics import multiphoton as mp


def test_permanent_and_unitaries():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 5):
        M = rng.standard_normal((n, n)) + 1j*rng.standard_normal((n, n))
        brute = sum(np.prod([M[i, s[i]] for i in range(n)]) for s in itertools.permutations(range(n)))
        assert mp.permanent(M) == pytest.approx(brute)
    for U in (mp.haar_unitary(5, 1), mp.fourier_unitary(4), mp.beam_splitter(0.3, 0.4), mp.mach_zehnder(0.7)):
        assert np.allclose(U.conj().T @ U, np.eye(len(U)))


def test_hom_suppression_and_gram():
    B = mp.beam_splitter()
    assert mp.output_probability(B, [1, 1], [1, 1]) == pytest.approx(0, abs=1e-15)
    assert mp.output_probability(B, [1, 1], [2, 0]) == pytest.approx(0.5)
    assert mp.output_probability(B, [1, 1], [1, 1], distinguishable=True) == pytest.approx(0.5)
    S = np.array([[1, 0.6], [0.6, 1]])
    assert mp.output_probability(B, [1, 1], [1, 1], gram=S) == pytest.approx(mp.hom_coincidence_probability(0.6))
    # Fourier suppression law for (1, 1, 1)
    F = mp.fourier_unitary(3)
    outs, p = mp.output_distribution(F, [1, 1, 1])
    assert p.sum() == pytest.approx(1)
    for o, pp in zip(outs, p):
        if sum(k*t for k, t in enumerate(o)) % 3:
            assert pp == pytest.approx(0, abs=1e-15)
    # the Gram formula reduces to the two limits
    U = mp.haar_unitary(4, 3)
    inp = [1, 1, 1, 0]
    _, p_id = mp.output_distribution(U, inp)
    _, p_di = mp.output_distribution(U, inp, distinguishable=True)
    _, p1 = mp.output_distribution(U, inp, gram=np.ones((3, 3)))
    _, p0 = mp.output_distribution(U, inp, gram=np.eye(3))
    assert np.allclose(p1, p_id) and np.allclose(p0, p_di) and p_di.sum() == pytest.approx(1)


def test_noon_and_schmidt():
    for phi in (0.3, 1.1):
        assert mp.output_probability(mp.mach_zehnder(phi), [1, 1], [1, 1]) == pytest.approx(np.cos(phi)**2)
    w = np.linspace(-6, 6, 201)
    tau = np.sqrt(2/0.193)
    assert mp.schmidt(mp.gaussian_jsa(w, w, 1.0, tau, -tau))[1] == pytest.approx(1, abs=1e-6)
    assert mp.schmidt(mp.gaussian_jsa(w, w, 1.0, tau, 0.0))[1] == pytest.approx(1/np.sqrt(2), abs=1e-4)
