#!/usr/bin/env python
#-*- coding:utf-8 -*-

"""Test the lens heating model (pyoptics.litho.heating): the heat flow in a
plate against the analytic solutions, the power schedule and the exact time
integration, the pupil fill, the symmetry of the drift of a ray traced lens
under dipole illumination and the manipulator correction (notebook 825, lens
heating).
"""

import numpy as np
import pytest
from scipy.special import jn_zeros

from pyoptics import lens_optimization as lo
from pyoptics.litho import Illumination, LithoSimulation, MaskLayout, Projector, ThinMask, budget, heating
from pyoptics.raytrace import caldwell_krf_lens


SILICA = heating.FUSED_SILICA_KRF


def _uniform_points(R, n=120):
    """Points on a fine grid inside a disk, with equal weights summing to 1."""

    u = np.linspace(-R, R, n)
    X, Y = np.meshgrid(u, u)
    inside = np.hypot(X, Y) < R
    x, y = X[inside], Y[inside]

    return x, y, np.full(len(x), 1.0/len(x))


def test_disk_modes_orthogonal():
    modes = heating.DiskModes(1.0, 3, 3)
    x, y, w = _uniform_points(1.0, 300)
    phi = modes(x, y)
    G = (phi*w[:, None]).T @ phi*np.pi   # integral over the disk
    assert np.allclose(np.diag(G), modes.norm, rtol=0.02)
    off = G - np.diag(np.diag(G))
    assert np.max(np.abs(off)) < 0.02*np.max(modes.norm)


def test_uniform_heating_steady_state_and_time_constant():
    """A plate heated uniformly: T(r) = P (R^2 - r^2)/(4 pi R^2 k t) at
    steady state, slowest time constant rho c_p R^2/(k j_01^2)."""

    R, t = 50.0, 10.0   # mm
    modes = heating.DiskModes(R, 0, 30)
    x, y, w = _uniform_points(R)
    tau, g = heating.disk_response(modes, x, y, w, t, SILICA)
    P = 1.0
    T_centre = (g*P) @ modes(np.array([0.0]), np.array([0.0]))[0]
    expected = P/(4*np.pi*SILICA.conductivity*t*1e-3)
    assert T_centre == pytest.approx(expected, rel=0.02)
    tau01 = SILICA.density*SILICA.heat_capacity*(R*1e-3)**2/(SILICA.conductivity*jn_zeros(0, 1)[0]**2)
    assert tau[0] == pytest.approx(tau01, rel=1e-12)
    # face cooling shortens every time constant and lowers the steady state
    tau_h, g_h = heating.disk_response(modes, x, y, w, t, SILICA, h=10.0)
    assert np.all(tau_h < tau) and abs(g_h[0]) < abs(g[0])


def test_lot_schedule():
    s = heating.PowerSchedule.lot(3, wafer_time=10.0, exchange_time=5.0, power=2.0)
    assert np.allclose(s.exposures, [[0, 10], [15, 25], [30, 40]])
    assert np.allclose(s.power_at([-1.0, 0.0, 9.9, 12.0, 20.0, 40.0, 50.0]), [0, 2, 2, 0, 2, 0, 0])
    assert np.all(s.wafer_index([5.0, 12.0, 39.0]) == [0, -1, 2])
    two = s.then(s, gap=100.0)
    assert len(two.exposures) == 6
    assert two.exposures[3, 0] == pytest.approx(140.0)
    assert two.power_at(100.0) == 0.0 and two.power_at(145.0) == 2.0
    t = s.sample_times(per_wafer=4, between=1)
    assert np.all(np.diff(t) > 0) and len(t) == 3*4 + 2


def _stub(tau, gain):
    m = object.__new__(heating.LensHeating)
    m.tau, m.gain = np.asarray(tau, float), np.asarray(gain, float)
    m.n_modes = len(m.tau)
    return m


def test_states_exact_integration():
    m = _stub([30.0, 300.0], [1.0, 2.0])
    s = heating.PowerSchedule([0.0, 100.0], [3.0])
    t = np.array([0.0, 10.0, 100.0, 150.0])
    a = m.states(t, s)
    heat = 3*np.array([1.0, 2.0])*(1 - np.exp(-np.array([[0.0], [10.0], [100.0]])/m.tau))
    assert np.allclose(a[:3], heat)
    assert np.allclose(a[3], heat[2]*np.exp(-50.0/m.tau))
    # the same with many intermediate samples
    t_fine = np.linspace(0, 150, 301)
    assert np.allclose(m.states(t_fine, s)[-1], a[3])


def test_pupil_fill():
    ill = Illumination.dipole(0.9, 0.6, 35, "x", n_samples=15)
    px, py, w = heating.pupil_fill(ill)
    assert np.allclose(px, ill.s_x) and w.sum() == pytest.approx(1.0)
    # 1:1 lines: |c_1|^2/|c_0|^2 = 4/pi^2; with lambda/(p NA) = 0.5 the
    # orders of a source point at s = -0.25 land at -0.75 (-1st), 0.25 (1st),
    # -1.25 (-2nd, zero anyway) and 1.25 (3rd, outside)
    NA, wl = 0.5, 250.0
    px, py, w = heating.pupil_fill(Illumination.coherent(-0.25, 0.0), MaskLayout.lines_spaces(1000.0, 500.0),
                                   NA, wl)
    assert np.allclose(np.sort(px), [-0.75, -0.25, 0.25]) and np.allclose(py, 0.0)
    assert w.sum() == pytest.approx(1.0)
    assert w[np.isclose(px, 0.25)][0]/w[np.isclose(px, -0.25)][0] == pytest.approx(4/np.pi**2, rel=1e-3)
    assert w[np.isclose(px, -0.75)][0] == pytest.approx(w[np.isclose(px, 0.25)][0])


@pytest.fixture(scope="module")
def caldwell():
    system = caldwell_krf_lens()
    ab = budget.SlitAberrations(system, (-10.0, 0.0, 10.0), terms=range(4, 17), N=10)
    ill = Illumination.dipole(0.9, 0.6, 35, "x", n_samples=11)
    model = heating.LensHeating(system, ab, heating.pupil_fill(ill), n_field=(3, 1), m_max=6,
                                n_max=4, N=10)

    return system, ab, ill, model


def test_drift_symmetry(caldwell):
    system, ab, _, model = caldwell
    terms = list(ab.terms)
    v = model.vectors(model.steady_state(1.0))[0]
    dZ, dP = ab.unpack(v)
    dZ, dP = dZ[0], dP[0]
    # x dipole on a rotationally symmetric lens: astigmatism Z5 > 0 (hot
    # where the poles cross the pupil elements), no terms odd in y
    for j in (6, 8, 11, 13, 15):
        assert np.allclose(dZ[:, terms.index(j)], 0.0, atol=1e-6)
    assert dZ[1, terms.index(5)] > 0.0
    # even across the slit for even terms, odd for coma along x
    assert np.allclose(dZ[0, terms.index(5)], dZ[2, terms.index(5)], rtol=1e-6, atol=1e-9)
    assert np.allclose(dZ[0, terms.index(7)], -dZ[2, terms.index(7)], rtol=1e-6, atol=1e-9)
    assert abs(dZ[1, terms.index(7)]) < 1e-6
    # absorbed power: alpha times the glass path
    assert 0.0 < model.absorbed.sum() < 0.2


def test_drift_is_linear_and_relaxes(caldwell):
    _, ab, _, model = caldwell
    lot = heating.PowerSchedule.lot(4, 60.0, 10.0, power=1.0)
    t = lot.sample_times(4, 1, after=7200.0)
    d1 = model.drift(t, lot)
    d2 = model.drift(t, heating.PowerSchedule(lot.edges, 2*lot.power, lot.exposures))
    assert np.allclose(d2.vectors, 2*d1.vectors)
    assert d1.zernikes.shape == (len(t), len(ab.x), len(ab.terms))
    # rises during the lot, then cools down again
    z5 = d1.zernikes[:, 1, list(ab.terms).index(5)]
    i_end = np.searchsorted(t, lot.end)
    assert z5[i_end - 1] > z5[0] > 0
    assert abs(z5[-1]) < 0.3*z5[i_end - 1]
    # the vectors hold the scan averaged Zernikes
    dZ, _ = ab.unpack(d1.vectors)
    assert np.allclose(dZ, d1.zernikes)
    tau, share = model.time_constants(0.0)
    assert np.all(tau > 0) and share.sum() == pytest.approx(1.0)
    T = model.temperature(10, model.steady_state(1.0), np.array([0.0, 1e3]), np.array([0.0, 0.0]))
    assert T[0] > 0 and np.isnan(T[1])


def test_manipulators(caldwell):
    system, ab, ill, model = caldwell
    sim = LithoSimulation(MaskLayout.lines_spaces(360.0, 180.0), ThinMask.binary(), ill,
                          Projector(ab.NA, ab.wavelength, magnification=4.0))
    feat = budget.slit_sensitivities(sim, ab, "dense", dose=sim.dose_to_size(threshold=0.3), N=201)
    errors = budget.LithoErrors(ab, [feat], cd=2.0, placement=3.0, focus=30.0)
    M = heating.Manipulators.from_system(errors, system, [lo.Thickness(-1), heating.ZernikeManipulator(5)],
                                         ranges=[None, None])
    # a pure, uniform Z5 is removed completely by the Z5 manipulator
    col = heating.ZernikeManipulator(5).column(ab)
    u, v = M.continuous(0.03*col)
    assert u[0, 1] == pytest.approx(-0.03, rel=1e-6)
    assert np.allclose(v, 0.0, atol=1e-9)
    # the heating drift: the correction lowers the merit, per wafer settings
    # are constant during each wafer
    lot = heating.PowerSchedule.lot(3, 60.0, 10.0, power=1.0)
    t = lot.sample_times(5, 1)
    d = model.drift(t, lot)
    u_c, v_c = M.continuous(d.vectors)
    u_w, v_w = M.per_wafer(t, d.vectors, lot)
    assert np.all(M.merit(v_c) <= M.merit(d.vectors) + 1e-12)
    assert np.mean(M.merit(v_c)) <= np.mean(M.merit(v_w)) + 1e-12
    k = lot.wafer_index(t)
    for w in range(3):
        assert np.allclose(u_w[k == w], u_w[k == w][0])
    # the setting of a wafer corrects its mean drift
    assert np.allclose(u_w[k == 1][0], M.settings(d.vectors[k == 1].mean(axis=0))[0])
    # a soft range limits the stroke
    M_r = heating.Manipulators(errors, M.C, M.names, ranges=[None, 1e-3])
    assert abs(M_r.continuous(0.03*col)[0][0, 1]) < 0.01
    sub = M.subset([1])
    assert sub.names == ["Z5"] and sub.C.shape[1] == 1
    w = budget.wafer_errors(ab, v_c, [feat])["dense"]
    assert w.best_focus.shape == (len(t), len(ab.x))
