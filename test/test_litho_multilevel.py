#!/usr/bin/env python
#-*- coding:utf-8 -*-

"""Check pyoptics.litho.multilevel and pyoptics.litho.quasi_rigorous:
masks with more than two levels and the edge library model.

References: region coefficients that add up to the delta, binary level
stacks against RigorousMask and FilmMask, the 180 degree etch depth, the
Kirchhoff alternating PSM (no zeroth order, symmetric images), the
intensity imbalance of the rigorous alternating PSM, Abbe = Hopkins for
coherent normal incidence, and the quasi-rigorous model against the RCWA
(1D and 2D) and its edge geometry.
"""

import numpy as np
import pytest

from pyoptics.litho import (FilmMask, Illumination, LevelLayout, LevelStack, LithoSimulation, MaskLayout,
                            Projector, RigorousMask, ThinLevelMask, ThinMask, etch_depth_for_phase, hopkins)


WL, NA, M = 193.0, 1.35, 4.0
CR = 0.84 + 1.65j
ZERO = np.zeros(1)


def test_region_coefficients_sum_to_delta():
    L = LevelLayout.alt_psm_contacts(200.0, 90.0)
    m, n = np.arange(-4, 5), np.arange(-3, 4)
    c = L.region_coefficients(m, n)
    assert set(c) == {"absorber", "clear", "shifter"}
    assert np.allclose(sum(c.values()), np.outer(n == 0, m == 0))
    assert np.isclose(c["clear"][3, 4], 2*90.0**2/400.0**2)


def test_edges_of_alt_psm_lines():
    vertical, horizontal = LevelLayout.alt_psm_lines(200.0, 100.0).edges()
    assert not horizontal
    pairs = sorted((round(x % 400.0, 6), a, b) for x, _, _, a, b in vertical)
    # clear space at -100 (250..350 in [0, 400)), shifter at +100 (50..150)
    assert pairs == [(50.0, "absorber", "shifter"), (150.0, "shifter", "absorber"),
                     (250.0, "absorber", "clear"), (350.0, "clear", "absorber")]


def test_edges_2d_total_length():
    L = LevelLayout.alt_psm_contacts(200.0, 90.0)
    vertical, horizontal = L.edges()
    assert np.isclose(sum(e[2] for e in vertical), 8*90.0)
    assert np.isclose(sum(e[2] for e in horizontal), 8*90.0)


def test_etch_depth():
    st = LevelStack.alt_psm()
    assert np.isclose(st.slices[0], etch_depth_for_phase(1.563, WL))
    phase, T = st.film_phase("shifter", WL)
    assert np.isclose(abs(phase), 180.0) and np.isclose(T, 1.0)


def test_binary_level_stack_matches_binary_models():
    rig = RigorousMask([(CR, 70.0)])
    bs = LevelStack.binary([(CR, 70.0)])
    L = MaskLayout.lines_spaces(180.0, 90.0)
    m = np.arange(-3, 4)
    s_x, s_y = np.array([0.0, 0.3]), np.array([0.0, 0.2])
    assert np.allclose(bs.rigorous().order_jones(L, m, [0], s_x, s_y, NA, WL, M),
                       rig.order_jones(L, m, [0], s_x, s_y, NA, WL, M), atol=1e-13)
    fm = FilmMask([CR.real], [CR.imag], [70.0])
    J_clear, J_abs = fm.jones(s_x, s_y, NA, WL, M)
    J = bs.kirchhoff().region_jones(s_x, s_y, NA, WL, M)
    assert np.allclose(J["absorber"], J_abs) and np.allclose(J["clear"], J_clear)


def test_kirchhoff_alt_psm_has_no_zeroth_order():
    L = LevelLayout.alt_psm_lines(180.0, 90.0)
    c = L.region_coefficients(np.arange(-2, 3), [0])
    t = ThinLevelMask.alt_psm().transmissions
    a = sum(c[k]*t[k] for k in c)[0]
    assert np.isclose(a[2], 0.0, atol=1e-15) and np.allclose(a[[0, 4]], 0.0, atol=1e-15)


@pytest.fixture(scope="module")
def alt_psm_sims():
    st = LevelStack.alt_psm()
    L = LevelLayout.alt_psm_lines(180.0, 90.0)
    P = Projector(NA, WL, n=1.437)
    ill = Illumination.conventional(0.3, n_samples=7)
    return {k: LithoSimulation(L, s, ill, P) for k, s in
            (("thin", ThinLevelMask.alt_psm()), ("film", st.kirchhoff()), ("rigorous", st.rigorous()),
             ("quasi", st.quasi_rigorous()))}


def test_intensity_imbalance(alt_psm_sims):
    x = np.array([-90.0, 90.0])  # centers of the 0 and 180 degree spaces
    I_thin = alt_psm_sims["thin"].image(x)
    assert np.isclose(I_thin[0], I_thin[1], rtol=1e-12)
    I_rig = alt_psm_sims["rigorous"].image(x)
    assert I_rig[1] < 0.8*I_rig[0]  # the etched space is darker
    I_q = alt_psm_sims["quasi"].image(x)
    assert np.allclose(I_q, I_rig, rtol=0.03)


def test_hopkins_equals_abbe_for_levels():
    st = LevelStack.alt_psm()
    L = LevelLayout.alt_psm_lines(180.0, 90.0)
    sim = LithoSimulation(L, st.kirchhoff(), Illumination.coherent(), Projector(NA, WL, n=1.437))
    x = np.linspace(-180, 180, 41)
    assert np.allclose(hopkins.TCC(sim).image(x)[0], sim.image(x), atol=1e-12)
    sim = sim.with_(stack=st.rigorous())
    assert np.allclose(hopkins.TCC(sim).image(x)[0], sim.image(x), atol=1e-12)


def test_level_layout_on_binary_stacks():
    """A LevelLayout of a binary layout images like the layout itself."""

    L = MaskLayout.lines_spaces(180.0, 90.0)
    ill, P = Illumination.conventional(0.5, n_samples=5), Projector(NA, WL, n=1.437)
    x = np.linspace(-90, 90, 11)
    for stack in (ThinMask.binary(), LevelStack.binary([(CR, 70.0)]).kirchhoff()):
        I0 = LithoSimulation(L, stack, ill, P).image(x)
        I1 = LithoSimulation(LevelLayout.from_layout(L), stack, ill, P).image(x)
        assert np.allclose(I0, I1, atol=1e-12)


def test_quasi_rigorous_orders_1d():
    st = LevelStack.binary([(CR, 70.0)])
    q, r, f = st.quasi_rigorous(), st.rigorous(), st.kirchhoff()
    for pitch, cd in ((400.0, 200.0), (180.0, 90.0)):
        K = int(2*NA*pitch/WL)  # the orders that can reach the pupil
        m = np.arange(-K, K + 1)
        L = MaskLayout.lines_spaces(pitch, cd)
        J_r = r.order_jones(L, m, [0], ZERO, ZERO, NA, WL, M)
        e_q = np.abs(q.order_jones(L, m, [0], ZERO, ZERO, NA, WL, M) - J_r).max()
        e_f = np.abs(f.orders(L, m, [0], ZERO, ZERO, NA, WL, M) - J_r).max()
        assert e_q < 0.2*e_f
    assert q.edge_spectrum("clear", "absorber", NA, WL, M).residual.max() < 0.05


def test_quasi_rigorous_edge_rotation():
    """Lines along x get the edge corrections of lines along y with x and
    y exchanged."""

    q = LevelStack.binary([(CR, 70.0)]).quasi_rigorous()
    m = np.arange(-3, 4)
    J_y = q.order_jones(MaskLayout.lines_spaces(200.0, 100.0, "y"), m, [0], ZERO, ZERO, NA, WL, M)
    J_x = q.order_jones(MaskLayout.lines_spaces(200.0, 100.0, "x"), [0], m, ZERO, ZERO, NA, WL, M)
    assert np.allclose(J_y[0, 0, 0, 0], J_x[0, 1, 1, :, 0]) and np.allclose(J_y[0, 1, 1, 0], J_x[0, 0, 0, :, 0])


def test_quasi_rigorous_contacts_2d():
    st = LevelStack.binary([(CR, 70.0)])
    L = MaskLayout.contact_holes(240.0, 120.0)
    m = np.arange(-2, 3)
    J_r = st.rigorous(n_orders=6).order_jones(L, m, m, ZERO, ZERO, NA, WL, M)[0]
    J_q = st.quasi_rigorous().order_jones(L, m, m, ZERO, ZERO, NA, WL, M)[0]
    J_f = st.kirchhoff().orders(L, m, m, ZERO, ZERO, NA, WL, M)[0]
    for k in (0, 1):
        e_q = np.linalg.norm(J_q[k, k] - J_r[k, k])/np.linalg.norm(J_r[k, k])
        e_f = np.linalg.norm(J_f[k, k] - J_r[k, k])/np.linalg.norm(J_r[k, k])
        assert e_q < 0.5*e_f
