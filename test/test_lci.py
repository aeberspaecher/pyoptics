#!/usr/bin/env python

"""Tests of pyoptics.lci."""

import numpy as np
import pytest

from pyoptics import abcd, glasses, lci, oct


NM = 1e6
BK7 = lci.as_index(glasses.get("N-BK7"), NM)
SF5 = lci.as_index(glasses.get("N-SF5"), NM)
WL0 = 1310e-6
K0 = 2*np.pi/WL0
W = oct.bandwidth_k(WL0, 60e-6)
K = K0 + np.arange(-3*W, 3*W, 0.05)
S = oct.gaussian_spectrum(K, K0, W)
MEDIA = [1.0, BK7, SF5, 1.0, BK7, 1.0]
T = np.array([6.008, 2.497, 3.040, 3.993])
RADII = [61.5, -44.2, -128.9, 80.0, -200.0]


def test_group_index():
    assert lci.group_index(1.5, WL0) == pytest.approx(1.5)
    n = lci.as_index(lambda wl_nm: 1.5 + 1e4/wl_nm**2, NM)        # Cauchy, wavelength in nm
    wl = WL0*NM
    assert lci.group_index(n, WL0) == pytest.approx(1.5 + 3e4/wl**2, rel=1e-8)


def test_surface_amplitudes():
    a = lci.surface_amplitudes([1.0, 1.5, 1.0], WL0)
    assert a == pytest.approx([-0.2, 0.2*0.96])


def test_bursts_and_thicknesses():
    z, A = lci.a_scan(K, S, MEDIA, T, n_fft=4*len(K))
    pos, peak = lci.burst_positions(z, np.abs(A), threshold=1e-3)
    assert len(pos) == 5
    assert peak == pytest.approx(np.abs(lci.surface_amplitudes(MEDIA, WL0)), rel=0.02)
    ng = [float(lci.group_index(m, WL0)) for m in MEDIA[1:-1]]
    assert pos[1:] == pytest.approx(np.cumsum(np.array(ng)*T), abs=2e-4)
    assert lci.thicknesses(pos, ng) == pytest.approx(T, abs=1e-4)


def test_fringes_match_envelope():
    z, A = lci.a_scan(K, S, MEDIA, T, n_fft=4*len(K))
    pos, peak = lci.burst_positions(z, np.abs(A), threshold=1e-3)
    zf = pos[1] + np.linspace(-0.03, 0.03, 1501)
    sig, env = lci.fringes(zf, K[::4], S[::4], MEDIA, T, r_ref=1.0)
    assert env.max() == pytest.approx(peak[1], rel=0.03)


def test_index_and_thickness():
    ng, t = lci.index_and_thickness(1.8*7.0, 0.8*7.0)
    assert ng == pytest.approx(1.8) and t == pytest.approx(7.0)


def test_fibre_coupling_flat_and_focus_positions():
    # a flat mirror returns everything when the waist sits on it
    assert lci.fibre_coupling([np.inf, np.inf], [1.0, 1.5, 1.0], [5.0], 0.0, 0.05, WL0)[0] == pytest.approx(1.0)
    n = [float(lci._n(m, WL0)) for m in MEDIA]
    for j in range(5):
        for target in ("centre", "vertex"):
            f = lci.focus_for_surface(RADII, n, T, j, target)
            assert lci.fibre_coupling(RADII, n, T, f, 0.05, WL0)[j] == pytest.approx(1.0, abs=2e-3)
    # the centre of curvature of the first surface is simply R1 behind it
    assert lci.focus_for_surface(RADII, n, T, 0) == pytest.approx(-RADII[0])
    # away from both positions the coupling drops
    assert lci.fibre_coupling(RADII, n, T, 20.0, 0.05, WL0)[0] < 1e-2


def test_coupling_against_abcd_mirror():
    # a single concave mirror (seen from the left: R < 0 surface) with the waist at its
    # centre; the wavefront radius of the beam there is z (1 + (z_R/z)**2), not quite R
    R = -50.0
    eta = lci.fibre_coupling([R], [1.0, 1e3], [], -R, 0.02, WL0)
    z_R = np.pi*abcd.beam_radius(abcd.q_from_waist(WL0/(np.pi*0.02), 0.0, WL0), WL0)**2/WL0
    assert eta[0] == pytest.approx(1.0, abs=(z_R/R)**2*10)
    eta_off = lci.fibre_coupling([R], [1.0, 1e3], [], -R + 1.0, 0.02, WL0)[0]
    assert 0 < eta_off < 1
