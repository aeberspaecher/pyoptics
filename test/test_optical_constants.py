#!/usr/bin/env python

"""Tests for the oscillator models and the Kramers-Kronig relations."""

import numpy as np
import pytest

from pyoptics import glasses
from pyoptics import optical_constants as oc


def test_kramers_kronig_round_trip():
    E = np.linspace(0.02, 40, 6000)
    eps = 1 + oc.lorentz_oscillator(E, 5.0, 0.5, 1.2)
    sel = E < 20
    assert np.abs(oc.kramers_kronig_real(E, eps.imag) - eps.real)[sel].max() < 2e-3
    assert np.abs(oc.kramers_kronig_imag(E, eps.real) - eps.imag)[sel].max() < 5e-3


def test_sum_rule():
    E = np.linspace(0.01, 400, 200000)
    eps2 = oc.lorentz_oscillator(E, 5.0, 0.5, 1.2).imag
    # f-sum: (2/pi) int E eps2 dE = S E0**2
    assert oc.effective_electrons(E, eps2)[-1] == pytest.approx(1.2*25, rel=2e-3)
    assert oc.electron_density(oc.plasma_energy(3e28)) == pytest.approx(3e28)
    # aluminium, three free electrons per atom: about 15.8 eV
    assert oc.plasma_energy(3*6.026e28) == pytest.approx(15.8, abs=0.05)


def test_response_is_causal_transform():
    t = np.linspace(0, 120, 120001)
    chi_t = oc.lorentz_response(t, 2.0, 0.3, 1.0)
    assert oc.lorentz_response(-1.0, 2.0, 0.3, 1.0) == 0
    w = 1.5/oc.HBAR_EV_FS
    ft = np.trapezoid(chi_t*np.exp(1j*w*t), t)
    assert ft == pytest.approx(oc.lorentz_oscillator(1.5, 2.0, 0.3, 1.0), abs=1e-3)


def test_metals():
    # gold reflects red much better than blue, silver both, and the
    # free electron term alone reflects blue as well
    R = {m: oc.normal_reflectance(oc.permittivity_to_index(oc.metal_permittivity(m, [0.45, 0.65])))
         for m in oc.METALS}
    assert R["Au"][0] < 0.45 < 0.9 < R["Au"][1]
    assert R["Ag"].min() > 0.9
    Rd = oc.normal_reflectance(oc.permittivity_to_index(oc.metal_permittivity("Au", 0.45, drude_only=True)))
    assert Rd > 0.95
    n = oc.permittivity_to_index(oc.metal_permittivity("Ag", 0.6))
    assert n.imag > 3 and n.real < 0.3


def test_fits():
    E = np.linspace(0.2, 1.0, 40)
    assert np.allclose(oc.fit_drude(E, 4.0 + oc.drude(E, 8.5, 0.06)), (4.0, 8.5, 0.06))
    lam = np.linspace(0.4, 1.0, 30)
    n = np.sqrt(1 + 15.0*12.0/(12.0**2 - oc.photon_energy(lam)**2))
    assert np.allclose(oc.single_oscillator_fit(lam, n), (12.0, 15.0))
    # the Sellmeier terms of N-BK7: two UV resonances, one near 10 um
    c = glasses.get("N-BK7", vendor="schott").coefficients
    lam0, E0 = oc.sellmeier_resonances(c[1::2], c[2::2])
    assert np.sort(lam0)[-1] == pytest.approx(10.18, abs=0.01)
    assert np.all(np.sort(E0)[1:] > 8)
