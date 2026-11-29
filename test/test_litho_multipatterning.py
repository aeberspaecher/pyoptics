#!/usr/bin/env python
#-*- coding:utf-8 -*-

"""Tests of pyoptics.litho.multipatterning (notebook 806, double patterning
and pitch walk)."""

import numpy as np
import pytest

from pyoptics.litho import (Illumination, LithoSimulation, MaskLayout, Projector, ThinMask,
                            multipatterning as mp)


def test_line_pattern_geometry():
    p = mp.LinePattern([70.0, 10.0], [90.0, 30.0], 80.0, ["a", "b"])
    # the line around 80 wraps to center 0 and comes first
    assert p.labels == ["a", "b"]
    np.testing.assert_allclose(p.centers, [0.0, 20.0])
    np.testing.assert_allclose(p.cd, [20.0, 20.0])
    np.testing.assert_allclose(p.spaces, [0.0, 40.0])
    np.testing.assert_allclose(p.pitches, [20.0, 60.0])
    assert p.pitch_walk == pytest.approx(40.0)
    assert p.has_bridges()
    np.testing.assert_array_equal(p.contains([-9.0, 5.0, 15.0, 50.0, 89.0]), [True, True, True, False, True])
    with pytest.raises(ValueError):
        mp.LinePattern([0.0], [80.0], 80.0)


def test_merge_and_complement():
    p = mp.LinePattern([0.0, 15.0, 60.0], [20.0, 30.0, 85.0], 80.0, ["a", "b", "c"]).merged()
    assert len(p) == 1                       # c wraps onto a, a overlaps b
    assert p.cd[0] == pytest.approx(50.0)
    assert set(p.labels[0].split("+")) == {"a", "b", "c"}
    c = mp.LinePattern.lines(40.0, 10.0, n=2).complement()
    np.testing.assert_allclose(c.cd, [30.0, 30.0])
    np.testing.assert_allclose(c.centers, [20.0, 60.0])
    with pytest.raises(ValueError):
        mp.LinePattern([0.0, 30.0], [50.0, 90.0], 80.0).merged()


def test_lele_overlay_gives_pitch_walk_cd_difference_does_not():
    a = mp.LinePattern.lines(80.0, 20.0)
    b = a.shifted(40.0).biased(3.0)
    for ov in (-4.0, 0.0, 2.5):
        p = mp.lele(a, b, overlay=ov)
        assert p.labels == ["A", "B"]
        np.testing.assert_allclose(sorted(p.pitches), sorted(mp.lele_pitches(40.0, ov)))
        assert p.pitch_walk == pytest.approx(2*abs(ov))
        np.testing.assert_allclose(p.cd, [20.0, 23.0])
    # a large overlay error makes the lines of A and B touch: one line left
    assert len(mp.lele(a, a.shifted(40.0), overlay=-21.0)) == 1


@pytest.mark.parametrize("dm, dt", [(0.0, 0.0), (2.0, 0.0), (0.0, -1.5), (1.0, 1.0)])
def test_sadp_spaces_and_pitch_walk(dm, dt):
    pitch, cd = 40.0, 20.0
    m0, t0 = mp.sadp_nominal(pitch, cd)
    mandrel = mp.LinePattern.lines(2*pitch, m0 + dm)
    lines = mp.sadp(mandrel, t0 + dt)
    assert len(lines) == 2
    np.testing.assert_allclose(lines.cd, t0 + dt)
    s = mp.space_classes(lines, [("core", mandrel)])
    core, gap = mp.sadp_spaces(pitch, m0 + dm, t0 + dt)
    assert s["core"] == pytest.approx(core)
    assert s["gap"] == pytest.approx(gap)
    assert lines.pitch_walk == pytest.approx(2*abs(dm + dt))
    # self aligned: moving the mandrel moves everything, no pitch walk
    assert mp.sadp(mandrel.shifted(7.0), t0 + dt).pitch_walk == pytest.approx(lines.pitch_walk)


def test_sadp_gap_fills():
    lines = mp.sadp(mp.LinePattern.lines(80.0, 30.0), 30.0)   # gap 50 < 2*30
    assert len(lines) == 1
    assert lines.cd[0] == pytest.approx(50.0)


@pytest.mark.parametrize("dm, dt1, dt2", [(0.0, 0.0, 0.0), (2.0, 1.0, 0.0), (-1.0, 0.0, 0.5)])
def test_saqp_three_spaces(dm, dt1, dt2):
    pitch, cd = 20.0, 10.0
    m0, t10, t20 = mp.saqp_nominal(pitch, cd)
    mandrel = mp.LinePattern.lines(4*pitch, m0 + dm)
    first = mp.spacer(mandrel, t10 + dt1)
    lines = mp.saqp(mandrel, t10 + dt1, t20 + dt2)
    assert len(lines) == 4
    np.testing.assert_allclose(lines.cd, t20 + dt2)
    s = mp.space_classes(lines, [("alpha", mandrel), ("beta", first)], default="gamma")
    alpha, beta, gamma = mp.saqp_spaces(pitch, m0 + dm, t10 + dt1, t20 + dt2)
    assert s == pytest.approx({"alpha": alpha, "beta": beta, "gamma": gamma})
    assert mp.classify_spaces(lines, [("alpha", mandrel), ("beta", first)], "gamma").count("beta") == 2
    if dm == dt1 == dt2 == 0.0:
        np.testing.assert_allclose(lines.spaces, pitch - cd)
        assert lines.pitch_walk == pytest.approx(0.0, abs=1e-12)


def test_from_image():
    x = np.arange(0.0, 80.0, 0.5)
    I = 0.5 + 0.4*np.cos(2*np.pi*(x - 10.0)/80.0)
    dark = mp.from_image(x, I, 0.3)                       # dark line around x = 50
    w = 80.0/np.pi*np.arccos(-0.5)                         # where I = 0.3
    assert len(dark) == 1
    assert dark.centers[0] == pytest.approx(50.0, abs=1e-6)
    assert dark.cd[0] == pytest.approx(80.0 - w, abs=0.05)
    bright = mp.from_image(x, I, 0.3, bright=True)         # bright line across x = 0 + 10
    assert bright.centers[0] == pytest.approx(10.0, abs=1e-6)
    assert bright.cd[0] + dark.cd[0] == pytest.approx(80.0)
    assert len(mp.from_image(x, I, 0.05)) == 0
    with pytest.raises(ValueError):
        mp.from_image(x, I, 0.95)


def test_double_exposure_below_k1_quarter_cancels():
    # 20 nm half pitch at NA 1.35, ArF: k1 = 0.14. Two exposures at pitch 80
    # shifted by 40 add to a nearly flat image; LELE prints both.
    proj = Projector(1.35, 193.368, n=1.437)
    sim = LithoSimulation(MaskLayout.lines_spaces(80.0, 40.0), ThinMask.binary(),
                          Illumination.dipole_for_pitch(80.0, 193.368, 1.35, n_samples=15,
                                                        polarization="y"), proj)
    x = np.arange(0.0, 80.0, 0.5)
    I1 = sim.image(x)
    I2 = np.roll(I1, 80)                                   # the same, shifted by 40 nm
    I_sum = mp.double_exposure([I1, I2], [0.5, 0.5])
    contrast = lambda I: (I.max() - I.min())/(I.max() + I.min())
    assert contrast(I1) > 0.5
    assert contrast(I_sum) < 1e-6
    th = np.interp(10.0, x, I1)                            # 20 nm dark lines around x = 0
    a = mp.from_image(x, I1, th)
    b = mp.from_image(x, I2, th)
    both = mp.lele(a, b, overlay=1.5)
    assert len(both) == 2
    np.testing.assert_allclose(both.cd, 20.0, atol=0.05)
    assert both.pitch_walk == pytest.approx(3.0, abs=0.05)
