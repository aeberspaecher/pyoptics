#!/usr/bin/env python
#-*- coding:utf-8 -*-

"""Check the PV bands and hotspot checks of pyoptics.litho.pvband: mask
bias, periodic labels, pinch, bridge, open, short, missing and extra
features on drawn patterns, the PV band of lines, retargeting and OPC
aiming at retargeted edges.
"""

import numpy as np
import pytest

from pyoptics.litho import Illumination, LithoSimulation, MaskLayout, Projector, ThinMask
from pyoptics.litho import opc, pvband


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def drawn_band(target, printed_layouts, spacing=1.0):
    """A PVBand whose printed patterns are drawn layouts (one per condition)."""

    x, y = pvband.raster(target, spacing)
    printed = np.array([pvband.rasterize(L, x, y) for L in printed_layouts])
    cond = np.zeros((len(printed), 3))

    return pvband.PVBand(cond, x, y, printed, printed.all(0), printed.any(0), None, None, None, None,
                         target, None)


def test_bias_layout_and_conditions():
    L = MaskLayout.from_polygons(300, 300, [rect(-50, -20, 50, 20)])
    B = pvband.bias_layout(L, 4.0)
    assert np.isclose(sum(a*b for _, _, a, b in B.features), 104*44)
    assert pvband.bias_layout(L, 0.0) is L
    c = pvband.process_conditions([-10, 10], [0.9, 1.0, 1.1], [-1, 1])
    assert c.shape == (12, 3) and tuple(c[0]) == (-10, 0.9, -1) and tuple(c[-1]) == (10, 1.1, 1)
    with pytest.raises(ValueError):
        pvband.bias_layout(MaskLayout.lines_spaces(100, 50), 2.0)


def test_periodic_label():
    a = np.zeros((20, 30), dtype=bool)
    a[5:8, :] = True        # a line through the period: one component
    a[12:14, :3] = True     # a piece across the left/right boundary
    a[12:14, -4:] = True
    a[0:2, 10:12] = a[-3:, 10:12] = True  # across top/bottom
    lab, n = pvband.periodic_label(a)
    assert n == 3 and len(np.unique(lab[12:14][a[12:14]])) == 1


def test_pinch_and_bridge():
    """A dumbbell with a 14 nm neck and two bars 18 nm apart."""

    dumbbell = [(-120, -40), (-60, -40), (-60, -7), (-20, -7), (-20, -40), (40, -40), (40, 40),
                (-20, 40), (-20, 7), (-60, 7), (-60, 40), (-120, 40)]
    target = MaskLayout.from_polygons(400, 300, [dumbbell, rect(58, -40, 120, 40)])
    band = drawn_band(target, [target])
    rep = pvband.find_hotspots(band, min_width=20, min_space=25)
    kinds = {h.kind: h for h in rep.hotspots}
    assert set(kinds) == {"pinch", "bridge"} and not rep.passed[0]
    assert abs(kinds["pinch"].size - 14) <= 1 and -60 <= kinds["pinch"].x <= -20 and abs(kinds["pinch"].y) < 3
    assert abs(kinds["bridge"].size - 18) <= 1 and 40 <= kinds["bridge"].x <= 58
    assert np.isclose(rep.min_width[0], kinds["pinch"].size)
    # within the limits: no hotspots
    rep = pvband.find_hotspots(band, min_width=12, min_space=15)
    assert rep.passed.all() and rep.hotspots == [] and np.isnan(rep.min_width).all()


def test_open_short_missing_extra():
    target = MaskLayout.from_polygons(400, 300, [rect(-100, -20, 0, 20), rect(40, -20, 140, 20)])
    short = MaskLayout.from_polygons(400, 300, [rect(-100, -20, 140, 20)])
    broken = MaskLayout.from_polygons(400, 300, [rect(-100, -20, -60, 20), rect(-50, -20, 0, 20),
                                                 rect(40, -20, 140, 20)])
    missing = MaskLayout.from_polygons(400, 300, [rect(-100, -20, 0, 20)])
    extra = MaskLayout.from_polygons(400, 300, [rect(-100, -20, 0, 20), rect(40, -20, 140, 20),
                                                rect(-20, 80, 20, 120)])
    rep = pvband.find_hotspots(drawn_band(target, [target, short, broken, missing, extra]), 10, 10)
    assert list(rep.passed) == [True, False, False, False, False]
    by_cond = {c: [(h.kind, h.size) for h in rep.hotspots if h.condition == c] for c in range(5)}
    assert by_cond[1] == [("bridge", 0.0)] and by_cond[2] == [("pinch", 0.0)]
    assert [k for k, _ in by_cond[3]] == ["missing"] and [k for k, _ in by_cond[4]] == ["extra"]
    h = next(h for h in rep.hotspots if h.condition == 1)
    assert 0 < h.x < 40  # the short is in the gap
    h = next(h for h in rep.hotspots if h.condition == 2)
    assert -60 <= h.x <= -50
    merged = pvband.worst_hotspots(rep)
    assert len(merged) == 4 and all(n == 1 for _, n in merged)


def test_retarget():
    target = MaskLayout.from_polygons(400, 300, [rect(-100, -20, 100, 20)])
    frags = opc.FragmentedLayout(target)
    rep = pvband.HotspotReport([pvband.Hotspot("pinch", 0.0, 0.0, 10.0, 0),
                                pvband.Hotspot("bridge", 100.0, 0.0, 10.0, 0)],
                               np.array([False]), np.array([10.0]), np.array([10.0]), np.zeros((1, 3)))
    off = pvband.retarget(frags, rep, step=2.0, radius=25.0)
    d0 = np.hypot(*(frags.sites - [0, 0]).T)
    assert np.all(off[(d0 < 21) & (np.abs(frags.sites[:, 0]) < 30)] == 2.0)
    assert np.all(off[frags.sites[:, 0] == 100] == -2.0)
    assert np.all(off[np.abs(frags.sites[:, 0]) > 130] == 0)


@pytest.fixture(scope="module")
def tip_to_tip():
    projector = Projector(1.35, 193.0, n=1.437)
    ill = Illumination.annular(0.9, 0.6, n_samples=7, polarization="TE")
    sim = LithoSimulation(MaskLayout.lines_spaces(200, 50), ThinMask.att_psm(), ill, projector)
    dose = sim.dose_to_size(50, 0.3)
    clip = MaskLayout.from_polygons(200, 500, [rect(-25, -215, 25, -35), rect(-25, 35, 25, 215)])

    return sim.with_(layout=clip), dose, clip


def test_pv_band(tip_to_tip):
    sim, dose, clip = tip_to_tip
    r = opc.model_opc(sim, dose=dose)
    one = pvband.pv_band(sim, r.layout, clip, dose=dose)
    assert one.area == 0 and np.all(one.width == 0)
    assert np.allclose(one.epe[0], r.epe, atol=0.3)  # same EPEs as OPC (on another grid)
    b = pvband.pv_band(sim, r.layout, clip, dose=dose, foci=[-40, 0, 40], doses=[0.95, 1.0, 1.05],
                       biases=[-2, 0, 2])
    assert b.printed.shape[0] == 27 and b.epe.shape == (27, len(b.fragments))
    assert b.area > 0 and np.all(b.inner <= b.outer) and np.all(b.band == (b.outer & ~b.inner))
    # the line ends are more sensitive than the sides of the lines
    ends = np.abs(b.fragments.normal[:, 1]) == 1
    sides = ~b.fragments.corner & ~ends
    assert b.width[ends].mean() > b.width[sides].mean() > 0
    # more dose: thinner (dark) lines; more mask bias: wider lines
    c = b.conditions
    i = {tuple(row): k for k, row in enumerate(c)}
    assert b.printed[i[(0, 1.05, 0)]].sum() < b.printed[i[(0, 1.0, 0)]].sum() < b.printed[i[(0, 1.0, 2)]].sum()
    rep = pvband.find_hotspots(b, 30, 35)
    assert rep.passed.all()
    assert pvband.process_window_map(rep, [-40, 0, 40], [0.95, 1, 1.05], [-2, 0, 2]).shape == (3, 3, 3)
    # Abbe gives the same images as Hopkins (thin mask)
    x, y, Ih = pvband.process_images(sim, r.layout, [0, 40], [2.0], spacing=4.0)
    _, _, Ia = pvband.process_images(sim, r.layout, [0, 40], [2.0], spacing=4.0, imager="abbe")
    assert Ih.shape == (1, 2, len(y), len(x)) and np.abs(Ih - Ia).max() < 1e-6


def test_target_offsets(tip_to_tip):
    """OPC aiming at edges moved out by 2 nm prints 2 nm larger."""

    sim, dose, clip = tip_to_tip
    r0 = opc.model_opc(sim, dose=dose)
    F = r0.fragments
    r = opc.model_opc(sim, dose=dose, target_offsets=np.full(len(F), 2.0))
    b = pvband.pv_band(sim, r.layout, clip, dose=dose)
    sides = ~F.corner & (np.abs(F.normal[:, 0]) == 1)  # line ends converge less well
    assert np.abs(b.epe[0][sides] - 2.0).max() < 0.6 and np.abs(r.epe[sides]).max() < 0.6
    assert np.median(b.epe[0] - r0.epe) > 1.5
