"""Tests for pyoptics.optical_comms."""

import numpy as np
import pytest

from pyoptics import fibrecomm as fc
from pyoptics import optical_comms as oc


def test_osnr_58_db_rule():
    for launch, loss, nf, n in ((0.0, 20.0, 5.0, 1), (3.0, 16.0, 4.5, 10), (-2.0, 22.0, 6.0, 40)):
        rule = 58 + launch - loss - nf - 10*np.log10(n)
        assert oc.osnr_db(launch, loss, nf, n) == pytest.approx(rule, abs=0.1)
    assert oc.osnr_to_snr_db(20.0, 12.5) == pytest.approx(20.0)


@pytest.mark.parametrize("fmt", list(oc.FORMATS))
def test_constellations_gray_and_round_trip(fmt):
    pts = oc.constellation(fmt)
    M = len(pts)
    assert M == oc.FORMATS[fmt]
    assert np.mean(np.abs(pts)**2) == pytest.approx(1.0)
    d = np.abs(pts[:, None] - pts[None, :])
    np.fill_diagonal(d, np.inf)
    dmin = d.min()
    for i in range(M):
        for j in np.flatnonzero(np.isclose(d[i], dmin)):
            assert bin(i ^ j).count("1") == 1
    bits = np.random.default_rng(0).integers(0, 2, int(np.log2(M))*500)
    assert np.array_equal(oc.demodulate(oc.modulate(bits, fmt), fmt), bits)


@pytest.mark.parametrize("fmt", ["qpsk", "16qam"])
def test_ber_monte_carlo_through_pulse_shaping(fmt):
    rng = np.random.default_rng(3)
    sps, n = 4, 2**15
    bits = rng.integers(0, 2, int(np.log2(oc.FORMATS[fmt]))*n)
    sym = oc.modulate(bits, fmt)
    snr = oc.required_snr_db(fmt, 1e-2)
    y = oc.add_awgn(oc.pulse_shape(sym, sps), snr - 10*np.log10(sps), rng)
    r = oc.matched_filter(y, sps)[::sps]
    ber = np.mean(oc.demodulate(r, fmt) != bits)
    assert ber == pytest.approx(1e-2, rel=0.15)


def test_rrc_is_nyquist():
    h = oc.rrc_taps(0.1, 4)
    g = np.convolve(h, h)
    c = len(g)//2
    assert g[c] == pytest.approx(1.0)
    assert np.max(np.abs(g[c + 4::4])) < 5e-3     # truncation of the pulse to 32 symbols


def test_hybrid_balanced_detection():
    rng = np.random.default_rng(1)
    Es = rng.standard_normal(50) + 1j*rng.standard_normal(50)
    Elo = 10*np.exp(0.3j)
    outs, i, q = oc.hybrid_90(Es, Elo)
    assert np.allclose(i + 1j*q, Es*np.conj(Elo))
    assert np.allclose(sum(outs), np.abs(Es)**2 + np.abs(Elo)**2)


def test_dispersion_compensation_and_carrier_recovery():
    rng = np.random.default_rng(2)
    Rs, sps, n = 32.0, 4, 2**13
    dt = 1000/Rs/sps
    t = np.arange(n*sps)*dt
    bits = rng.integers(0, 2, 2*n)
    sym = oc.modulate(bits, "qpsk")
    b2 = fc.beta2_from_D(17.0, 1550.0)
    y = fc.propagate(t, oc.pulse_shape(sym, sps), 500.0, beta2=b2)
    assert np.mean(oc.demodulate(oc.matched_filter(y, sps)[::sps], "qpsk") != bits) > 0.3
    r = oc.matched_filter(oc.compensate_dispersion(t, y, 500.0, b2), sps)[::sps]
    assert np.allclose(r, sym, atol=0.03)
    phi = oc.phase_noise(n, 1000/Rs, 1e6, rng)
    rc, est = oc.viterbi_viterbi(oc.add_awgn(sym*np.exp(1j*phi), 15.0, rng), 32)
    assert np.std(est[50:-50] - phi[50:-50]) < 0.05
    assert np.mean(oc.demodulate(rc, "qpsk") != bits) < 1e-3


def test_gn_model_optimum():
    eta = oc.gn_eta(80.0)
    assert 10*np.log10(eta) == pytest.approx(32, abs=2)      # dB(1/W**2), a typical SMF span
    p_ase = 10*oc.ase_power(16.0, 5.0, 32.0)
    p, snr = oc.optimum_launch(p_ase, eta)
    assert eta*p**3 == pytest.approx(p_ase/2)
    ps = p*np.array([0.9, 1.1])
    assert np.all(ps/(p_ase + eta*ps**3) < snr)
    # wider WDM comb: more NLI, but only logarithmically
    assert 1 < oc.gn_eta(80.0, total_bandwidth_ghz=8000)/eta < 1.3
    assert oc.shannon_capacity(1.0) == pytest.approx(1.0)
