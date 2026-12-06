"""Tests for pyoptics.mie."""

import numpy as np
import pytest

from pyoptics import mie
from pyoptics import optical_constants as oc
from pyoptics.analytical import mie_amplitudes


def test_bohren_huffman_example_and_optical_theorem():
    a, wl = 1.0, 2*np.pi/3                     # x = 3
    e = mie.efficiencies(a, 1.33 + 1e-8j, wl)
    assert e["ext"] == pytest.approx(1.7534, abs=1e-4)   # Bohren and Huffman, appendix A
    S1, _ = mie_amplitudes(np.array([0.0]), a, 1.33, wl)
    assert 4*S1.real[0]/9 == pytest.approx(mie.efficiencies(a, 1.33, wl)["ext"], rel=1e-9)
    th = np.linspace(0, np.pi, 20001)
    p = mie.phase_function(th, a, 1.33, wl)
    assert np.trapezoid(2*np.pi*np.sin(th)*p, th) == pytest.approx(1, abs=1e-6)
    assert np.trapezoid(2*np.pi*np.sin(th)*np.cos(th)*p, th) == pytest.approx(e["g"], abs=1e-6)
    Sb, _ = mie_amplitudes(np.array([np.pi]), a, 1.33, wl)
    assert 4*np.abs(Sb[0])**2/9 == pytest.approx(e["back"], rel=1e-6)


def test_limits():
    # Rayleigh: dipole formulas, also for an absorbing sphere
    for m in (1.5, 0.5 + 2j):
        e = mie.efficiencies(0.005, m, 1.0)
        r = mie.rayleigh_efficiencies(0.005, m, 1.0)
        assert e["sca"] == pytest.approx(r["sca"], rel=5e-3)
        assert e["abs"] == pytest.approx(r["abs"], rel=5e-3)
    assert mie.efficiencies(0.005, 1.5, 1.0)["g"] == pytest.approx(0, abs=1e-3)
    # large sphere: extinction paradox
    # (the edge term falls off only as x**(-2/3))
    assert mie.efficiencies(80.0, 1.33 + 0.01j, 1.0)["ext"] == pytest.approx(2, abs=0.05)
    # anomalous diffraction for a soft sphere
    x = np.array([20.0, 50.0, 100.0])
    q = [mie.efficiencies(xx/(2*np.pi), 1.02, 1.0)["ext"] for xx in x]
    assert np.allclose(q, mie.anomalous_diffraction(x, 1.02), rtol=0.05)
    # full polarization at 90 degrees for a dipole
    assert mie.degree_of_polarization(np.array([np.pi/2]), 0.005, 1.5, 1.0)[0] == pytest.approx(1, abs=1e-6)


def test_multipoles_sum_and_henyey_greenstein():
    wl = np.linspace(1.0, 2.0, 11)
    E, M = mie.multipole_efficiencies(0.2, 3.5, wl, n_max=20)
    assert np.allclose(E.sum(axis=0) + M.sum(axis=0), mie.efficiencies(0.2, 3.5, wl)["sca"], rtol=1e-10)
    th = np.linspace(0, np.pi, 20001)
    for g in (0.0, 0.5, 0.9):
        p = mie.henyey_greenstein(th, g)
        assert np.trapezoid(2*np.pi*np.sin(th)*p, th) == pytest.approx(1, abs=1e-4)
        assert np.trapezoid(2*np.pi*np.sin(th)*np.cos(th)*p, th) == pytest.approx(g, abs=1e-3)


def test_gold_plasmon():
    wl = np.linspace(0.45, 0.65, 201)
    lam_f = mie.frohlich_wavelength(lambda w: oc.metal_permittivity("Au", w), wl, 1.33)
    assert 0.49 < lam_f < 0.53
    e = mie.efficiencies(0.01, np.sqrt(oc.metal_permittivity("Au", wl)), wl, 1.33)
    assert 0.505 < wl[np.argmax(e["ext"])] < 0.535
    assert np.all(e["abs"] > 10*e["sca"])     # small gold particles absorb
