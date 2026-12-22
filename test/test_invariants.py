#!/usr/bin/env python

"""Invariants that hold whatever the parameters: probabilities sum to 1,
moments of a distribution equal operator expectation values, closed
formulas agree with the numerical propagation, a fit returns what went in
and guided modes lie between cladding and core.

The parameters are deliberately not the convenient ones (several photons in
one input, skew phases, large offsets, third order dispersion): errors hide
where all the symmetric cases agree.
"""

import numpy as np
import pytest

from pyoptics import abcd
from pyoptics import detectors
from pyoptics import displacement as dsp
from pyoptics import fibrecomm as fc
from pyoptics import gratings
from pyoptics import halos
from pyoptics import lasers
from pyoptics import multiphoton as mp
from pyoptics import nonlinear as nl
from pyoptics import quantum_states as qs
from pyoptics import slab_waveguides as sw
from pyoptics import visual_optics as vo


# --- probabilities sum to 1 --------------------------------------------------

def random_gram(n, rng, dim=3):
    v = rng.standard_normal((n, dim)) + 1j*rng.standard_normal((n, dim))
    v /= np.linalg.norm(v, axis=1)[:, None]
    return v.conj() @ v.T


@pytest.mark.parametrize("inputs", [(1, 1, 1), (2, 0, 0), (2, 1, 0), (2, 2, 0), (3, 0, 1)])
def test_photon_probabilities_sum_to_one(inputs):
    U = mp.haar_unitary(3, rng=5)
    n = sum(inputs)
    for kw in ({}, {"distinguishable": True}, {"gram": np.eye(n)}, {"gram": np.ones((n, n))},
               {"gram": random_gram(n, np.random.default_rng(n))}):
        p = mp.output_distribution(U, inputs, **kw)[1]
        assert p.sum() == pytest.approx(1.0, abs=1e-12)
        assert p.min() > -1e-12


def test_gram_limits_with_shared_input_mode():
    U = mp.haar_unitary(3, rng=6)
    inputs = (2, 1, 0)
    assert np.allclose(mp.output_distribution(U, inputs, gram=np.ones((3, 3)))[1],
                       mp.output_distribution(U, inputs)[1])
    # distinguishable photons: the multinomial distribution of independent particles
    outs, p = mp.output_distribution(U, inputs, distinguishable=True)
    assert np.allclose(p, mp.output_distribution(U, inputs, gram=np.eye(3))[1])
    P = np.abs(U)**2
    q = dict.fromkeys(outs, 0.0)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                q[tuple(np.bincount([a, b, c], minlength=3))] += P[a, 0]*P[b, 0]*P[c, 1]
    assert np.allclose(p, [q[o] for o in outs])


def test_photon_number_distributions():
    n = np.arange(200)
    for mean in (0.0, 0.3, 7.0):
        for p in (detectors.poisson_pmf(n, mean), detectors.thermal_pmf(n, mean, modes=3)):
            assert p.sum() == pytest.approx(1.0, abs=1e-9)
            assert np.sum(n*p) == pytest.approx(mean, abs=1e-6)


# --- moments equal expectation values ----------------------------------------

@pytest.mark.parametrize("theta", [0.0, 0.7, np.pi/2, 2.4])
def test_quadrature_distribution_moments(theta):
    N = 60
    x = np.linspace(-12, 12, 4001)
    dx = x[1] - x[0]
    a = qs.annihilation(N)
    X = (a*np.exp(-1j*theta) + a.conj().T*np.exp(1j*theta))/np.sqrt(2)
    for state in (qs.coherent(1 + 0.5j, N), qs.squeezed_vacuum(0.8, N, phi=np.pi/2)):
        P = qs.quadrature_distribution(state, x, theta)
        mean = np.sum(x*P)*dx
        assert np.sum(P)*dx == pytest.approx(1.0, abs=1e-6)
        assert mean == pytest.approx(qs.expect(X, state).real, abs=1e-6)
        var = np.sum((x - mean)**2*P)*dx/0.5
        assert var == pytest.approx(qs.quadrature_variance(state, theta), rel=1e-3)


def test_quadrature_distribution_is_marginal_of_wigner():
    state = qs.coherent(1 + 0.5j, 30)
    x = np.linspace(-6, 6, 241)
    W = qs.wigner(state, x, x)
    dx = x[1] - x[0]
    assert np.allclose(W.sum(axis=0)*dx, qs.quadrature_distribution(state, x, 0.0), atol=1e-5)
    assert np.allclose(W.sum(axis=1)*dx, qs.quadrature_distribution(state, x, np.pi/2), atol=1e-5)


@pytest.mark.parametrize("aspect", [0.2, 1.0, 4.0])
def test_halo_crystals_are_hit_by_projected_area(aspect):
    # Cauchy: over all orientations every face of a convex body gets light in
    # proportion to its area
    o = halos.trace_crystals(20.0, 1.31, 100000, aspect=aspect, rng=1)
    face = np.where(o["entry"] < 0, o["exit"], o["entry"])
    crystal = halos.HexPrism(aspect)
    expected = crystal.areas[6:].sum()/crystal.areas.sum()
    assert np.mean(face >= 6) == pytest.approx(expected, abs=0.006)
    rng = np.random.default_rng(0)
    d = rng.standard_normal((20000, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    area = crystal.projected_area(d)
    assert area.max() <= crystal.max_projected_area
    assert area.mean() == pytest.approx(crystal.areas.sum()/4, rel=0.01)


# --- closed formulas against the propagation ---------------------------------

@pytest.mark.parametrize("beta2, beta3, C", [(0, 20, 0), (0, 50, 1.5), (-5, 50, 0), (-5, 30, -1),
                                             (-5, 0, 1)])
def test_gaussian_width_against_propagation(beta2, beta3, C):
    t = np.linspace(-400, 400, 2**15, endpoint=False)
    P = np.abs(fc.propagate(t, fc.gaussian_pulse(t, 2.0, C), 1.0, beta2, beta3))**2
    mean = np.sum(t*P)/np.sum(P)
    rms = np.sqrt(np.sum((t - mean)**2*P)/np.sum(P))
    assert np.sqrt(2)*rms == pytest.approx(fc.gaussian_width(1.0, 2.0, beta2, C, beta3), rel=1e-5)


def test_quasi_phase_matching_order_and_duty():
    # the period of any order phase matches, and the domains integrate to d_eff
    T = 80.0
    for order, duty in ((1, 0.5), (1, 0.3), (2, 0.25), (3, 0.5)):
        period = nl.qpm_period("MgO:LN", 1550.0, T=T, order=order)
        dk = nl.delta_k("MgO:LN", 1550.0, T=T, period=period, order=order)
        assert abs(dk) < 1e-6*nl.wave_number(2.2, 1550.0)
        z = (np.arange(20000) + 0.5)/20000
        d = np.where(z < duty, 1.0, -1.0)
        coefficient = abs(np.mean(d*np.exp(-2j*np.pi*order*z)))
        assert nl.qpm_d_eff(1.0, order, duty) == pytest.approx(coefficient, rel=1e-3)


def test_self_focusing_behind_a_lens():
    # a lens in front adds its power, 1/z' = 1/z + 1/f
    z = nl.self_focusing_distance(5.0, 1.0, 1e-3, 800e-9)
    assert 1/nl.self_focusing_distance(5.0, 1.0, 1e-3, 800e-9, R=2.0) == pytest.approx(1/z + 0.5)


def test_transform_q_between_media():
    # a plane interface at the waist keeps the radius (z_R grows by n)
    n = 1.5
    wavelength, w0 = 1e-3, 0.05
    q = abcd.transform_q(abcd.refraction(np.inf, 1.0, n), 1j*np.pi*w0**2/wavelength, 1.0, n)
    assert abcd.beam_radius(q, wavelength, n) == pytest.approx(w0)


def test_time_bandwidth_products():
    t = np.linspace(-400, 400, 2**16, endpoint=False)
    f = np.fft.fftshift(np.fft.fftfreq(t.size, t[1] - t[0]))

    def width(x, y):
        i = np.flatnonzero(y >= y.max()/2)
        lo, hi = i[0], i[-1]
        left = x[lo] if lo == 0 or y[lo] == y.max() else np.interp(y.max()/2, y[lo - 1:lo + 1], x[lo - 1:lo + 1])
        return np.interp(y.max()/2, y[hi + 1:hi - 1:-1], x[hi + 1:hi - 1:-1]) - left

    fields = {"gaussian": np.exp(-t**2/2), "sech2": 1/np.cosh(np.clip(t, -300, 300)),
              "exponential": np.where(t >= 0, np.exp(-t/2), 0.0), "lorentzian": 1/(1 + t**2)}
    for shape, E in fields.items():
        S = np.abs(np.fft.fftshift(np.fft.fft(E)))**2
        assert width(t, E**2)*width(f, S) == pytest.approx(lasers.time_bandwidth_product(shape), rel=0.01)


# --- what goes in comes out --------------------------------------------------

@pytest.mark.parametrize("offsets", [(0.0, 0.0), (0.5, -0.3), (1.0, 0.0), (1.5, 3.0), (-20.0, 40.0)])
@pytest.mark.parametrize("alpha", [0.1, -0.2])
def test_heydemann_fit_for_any_offset(offsets, alpha):
    phi = np.linspace(0, 5, 500)
    I, Q = dsp.quadrature_signals(phi, offsets=offsets, gain=0.8, quadrature_error=alpha)
    params = dsp.heydemann_fit(I, Q)
    assert params["offsets"] == pytest.approx(offsets, abs=1e-9)
    assert params["gain"] == pytest.approx(0.8)
    assert params["quadrature_error"] == pytest.approx(alpha)
    assert np.allclose(np.unwrap(dsp.heydemann_correct(I, Q, params)), phi)


def test_eye_accommodates_from_its_relaxed_state():
    # a hyperopic eye accommodates for distant objects
    eye, A = vo.eye_for_vergence(0.0, axial_error=-1.0)
    assert A > 2 and vo.focus_vergence(eye) == pytest.approx(0.0, abs=1e-6)
    # a myopic eye cannot see beyond its far point, but nearer
    far = vo.focus_vergence(vo.navarro_eye(axial_error=1.0))
    assert vo.eye_for_vergence(1.0, axial_error=1.0)[1] == 0.0
    eye, A = vo.eye_for_vergence(far + 1, axial_error=1.0)
    assert A > 0 and vo.focus_vergence(eye) == pytest.approx(far + 1)
    with pytest.raises(ValueError, match="cannot focus"):
        vo.eye_for_vergence(40.0)


def test_both_grazing_wavelengths():
    # from glass beyond total internal reflection the order -1 grazes twice
    period, angle, n = 1.0, np.radians(60), 1.5
    lam = gratings.rayleigh_wavelengths(period, angle, n, 1.0, 2)
    assert set(lam) == {-1, -2} and lam[-1].shape == (2,)
    assert np.allclose(np.sort(n*np.sin(angle) - lam[-1]/period), [-1, 1])
    for wl, propagates in ((lam[-1][0]*0.99, False), (np.mean(lam[-1]), True), (lam[-1][1]*1.01, False)):
        assert np.isfinite(gratings.order_angles(wl, period, -1, angle, n, 1.0)) == propagates


# --- guided modes lie between cladding and core ------------------------------

@pytest.mark.parametrize("pol", ["TE", "TM", "scalar"])
@pytest.mark.parametrize("slab_height", [0.0, 0.09])
def test_rib_index_between_cladding_and_core(pol, slab_height):
    n_f, n_s, n_c = 3.48, 1.444, 1.0
    N = np.array([sw.effective_index_method(w, 0.22, slab_height, n_f, n_s, n_c, 1.55, pol)
                  for w in np.linspace(0.05, 1.0, 20)])
    guided = N[np.isfinite(N)]
    assert len(guided) > 5
    assert np.all((guided > n_s) & (guided < n_f)) and np.all(np.diff(guided) > 0)
