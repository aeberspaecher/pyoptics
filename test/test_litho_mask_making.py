#!/usr/bin/env python
#-*- coding:utf-8 -*-

"""Check pyoptics.litho.mask_making: e-beam proximity blur, corner
rounding, mask CD error maps and their way to the wafer through the MEEF.

References: the analytic edge of a blurred line (erf), the analytic corner
pullback of a Gaussian blur, PEC (large features keep their size at any
density), the shrink of small features, geometric arcs, the statistics of
the random CD field, and the MEEF of the CD error map against
LithoSimulation.meef().
"""

import warnings

import numpy as np
import pytest
from scipy.special import erf

from pyoptics.litho import (Illumination, LevelLayout, LithoSimulation, MaskLayout, Projector, ThinLevelMask,
                            ThinMask)
from pyoptics.litho.mask_making import (EBeamWriter, MaskCDErrorMap, cd_vs_mask_bias, made_meef,
                                        mask_linearity, pattern_density, round_corners, rounded_layout,
                                        wafer_cd_errors)


PROJ = Projector(1.35, 193.0, n=1.437)


def test_line_edges_match_erf():
    w = EBeamWriter(alpha=40.0)  # blur 10 nm at wafer scale
    L = MaskLayout.lines_spaces(400.0, 24.0)
    cd = w.made_layout(L).features[0][2]
    s2 = np.sqrt(2)*w.blur
    E = 0.5*(erf((cd/2 + 12.0)/s2) - erf((cd/2 - 12.0)/s2))  # the made edge sits on the level 0.5
    assert cd < 24.0
    assert np.isclose(E, 0.5, atol=1e-6)
    assert np.isclose(w.made_layout(MaskLayout.lines_spaces(400.0, 100.0)).features[0][2], 100.0, atol=1e-4)


def test_pec_keeps_large_features():
    L = MaskLayout.lines_spaces(200.0, 100.0)
    assert np.isclose(pattern_density(L), 0.5)
    with_pec = EBeamWriter(alpha=40.0, eta=0.7)
    without = with_pec.with_(pec=False)
    assert np.isclose(with_pec.edge_level(0.5), 0.5)
    assert np.isclose(with_pec.made_layout(L).features[0][2], 100.0, atol=1e-4)
    # without PEC the backscatter of a dense surrounding widens the lines (and the
    # dose that sizes density 0.5 is right only there)
    assert np.isclose(without.made_layout(L).features[0][2], 100.0, atol=1e-4)
    assert without.made_layout(L, density=0.8).features[0][2] > 105.0
    assert np.isclose(with_pec.made_layout(L, density=0.8).features[0][2], 100.0, atol=1e-4)
    assert without.made_layout(L, density=0.0).features[0][2] < 100.0
    E = with_pec.exposure(L, np.array([50.0]))
    assert np.isclose(E[0], 1.0, atol=1e-6)  # the edge is at the threshold


def test_process_bias_and_level_layouts():
    w = EBeamWriter(alpha=20.0, process_bias=2.0)
    La = LevelLayout.alt_psm_lines(180.0, 90.0)
    M = w.made_layout(La)
    assert isinstance(M, LevelLayout)
    assert M.feature_levels == La.feature_levels
    assert np.allclose([f[2] for f in M.features], 92.0, atol=1e-4)


def test_corner_pullback_is_analytic():
    w = EBeamWriter(alpha=40.0)
    M = w.made_layout(MaskLayout.contact_holes(1000.0, 400.0))
    P = M.polygons[0]
    diag = P[np.argmin(np.abs(np.arctan2(P[:, 1], P[:, 0]) - np.pi/4))]
    assert np.isclose(np.sqrt(2)*200.0 - np.hypot(*diag), w.corner_pullback, atol=1e-3)
    assert np.isclose(w.corner_pullback, 0.7708*w.blur, rtol=1e-3)
    assert np.isclose(M.features[0][2], 400.0, atol=1e-3)  # the chord through the center


def test_concave_corner_fills_and_contour_is_on_threshold():
    L = MaskLayout.from_polygons(400.0, 400.0, [[[-100, -100], [100, -100], [100, -40], [-40, -40],
                                                 [-40, 100], [-100, 100]]])
    w = EBeamWriter(alpha=40.0, eta=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        P = w.made_layout(L).polygons[0]
    rho = pattern_density(L)
    assert np.allclose(w.exposure(L, P[:, 0], P[:, 1]), 1.0, atol=1e-6)
    d = np.hypot(P[:, 0] + 40, P[:, 1] + 40).min()  # the notch fills by the corner pullback
    assert np.isclose(d, w.with_(eta=0.0).corner_pullback, atol=0.05)
    assert np.isclose(rho, (200*60 + 60*140)/400.0**2)


def test_small_contacts_shrink_and_round():
    w = EBeamWriter(alpha=40.0)
    drawn, made = mask_linearity(w, MaskLayout.contact_holes(200.0, 60.0), np.array([-20.0, 0.0, 40.0]))
    assert np.allclose(drawn, [40.0, 60.0, 100.0])
    assert made[0] < drawn[0] - 1.0 and np.isclose(made[2], 100.0, atol=0.01)
    assert np.all(np.diff(made - drawn) > 0)  # the shrink grows as the contacts get smaller
    with pytest.raises(ValueError, match="develops"), pytest.warns(UserWarning):
        w.made_layout(MaskLayout.contact_holes(200.0, 12.0))


def test_round_corners():
    P = round_corners([[0, 0], [2, 0], [2, 1], [0, 1]], 0.25, n_arc=32)
    area = 0.5*abs(np.sum(P[:, 0]*np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1)*P[:, 1]))
    assert np.isclose(area, 2 - (4 - np.pi)*0.25**2, rtol=1e-3)
    Lr = rounded_layout(MaskLayout.contact_holes(200.0, 80.0), 10.0)
    assert not Lr.manhattan
    assert np.isclose(Lr.features[0][2], 80.0)
    # the radius is limited to half an edge: a square becomes a circle
    C = round_corners([[0, 0], [1, 0], [1, 1], [0, 1]], 5.0, n_arc=64)
    assert np.allclose(np.hypot(C[:, 0] - 0.5, C[:, 1] - 0.5), 0.5)


def test_cd_error_map():
    m = MaskCDErrorMap(rms=0.5, correlation=2.0, seed=3)
    x, y, e = m.grid(80, 100)
    assert abs(np.std(e) - 0.5) < 0.15
    assert np.allclose(m(x[5], y[7]), e[7, 5])
    sig = MaskCDErrorMap(mean=0.2, signature={(2, 0): 1.0})
    assert np.isclose(sig(13.0, 0.0), 1.2) and np.isclose(sig(0.0, 5.0), -0.3)
    load = MaskCDErrorMap(loading=2.0, density=lambda x, y: 0.5 + 0*x, density_ref=0.25)
    assert np.allclose(load.components(np.zeros(3), 0.0)["loading"], 0.5)


def test_wafer_cd_errors_through_meef():
    ill = Illumination.conventional(0.5, n_samples=11)
    sim = LithoSimulation(MaskLayout.lines_spaces(180.0, 90.0), ThinMask.binary(), ill, PROJ)
    errors = MaskCDErrorMap(rms=0.5, seed=1)(np.linspace(-10, 10, 9), 0.0)
    dw, meef = wafer_cd_errors(sim, errors)
    assert np.isclose(meef, sim.meef(0.3), rtol=0.02)
    dl, _ = wafer_cd_errors(sim, errors, linear=True)
    assert np.allclose(dl, meef*errors)
    assert np.allclose(dw, dl, atol=0.05)
    cds = cd_vs_mask_bias(sim, [-1.0, 1.0])
    assert np.isclose((cds[1] - cds[0])/2, sim.meef(0.3, delta=2.0))


def test_level_bias_and_made_meef():
    ill = Illumination.conventional(0.3, n_samples=9)
    sim = LithoSimulation(LevelLayout.alt_psm_lines(180.0, 90.0), ThinLevelMask.alt_psm(), ill, PROJ)
    a = cd_vs_mask_bias(sim, [-4.0, 4.0], level="clear")
    b = cd_vs_mask_bias(sim, [-4.0, 4.0], level="shifter")
    assert abs(a[1] - a[0]) > 5*abs(b[1] - b[0])  # the first feature is the 0 degree space
    lines = LithoSimulation(MaskLayout.lines_spaces(180.0, 90.0), ThinMask.binary(), ill, PROJ)
    r = made_meef(lines, EBeamWriter(alpha=40.0))
    assert np.isclose(r["linearity"], 1.0, atol=1e-3)
    assert np.isclose(r["meef_made"], lines.meef(0.3), rtol=0.02)
