#!/usr/bin/env python

"""Tests of `pyoptics.litho.proximity`: proximity printing, Talbot lithography
and mask correction (notebooks 850, proximity and Talbot lithography, and
851, mask correction for proximity printing)."""

import numpy as np
import pytest
from scipy.special import fresnel

from pyoptics.litho import proximity as px


WL = 0.365


def test_straight_edge_matches_fresnel_integrals():
    # knife edge: I(u) = 1/2 [(C(u) + 1/2)^2 + (S(u) + 1/2)^2], u = x sqrt(2/(lambda g))
    x = np.linspace(-300, 300, 2**15, endpoint=False)
    mask = (np.abs(x) < 100).astype(float)
    g = 20.0
    I = px.proximity_image(mask, x, g, WL)
    sel = (x > 97) & (x < 103)          # paraxial region: within 3 um of the edge at a 20 um gap
    u = (100 - x[sel])*np.sqrt(2/(WL*g))
    C, S = fresnel(u)
    I_ref = 0.5*((C + 0.5)**2 + (S + 0.5)**2)
    assert np.max(np.abs(I[sel] - I_ref)) < 0.02


def test_clear_mask_and_energy():
    x = np.linspace(-20, 20, 512, endpoint=False)
    assert np.allclose(px.proximity_image(np.ones_like(x), x, 15.0, WL), 1.0)
    rng = np.random.default_rng(3)
    mask = np.repeat(rng.random(x.size//32) > 0.5, 32).astype(float)     # 2.5 um blocks
    src = px.Source.from_shape("disk", 2.0, n=5)
    for g in (0.0, 10.0, 50.0):
        I = px.proximity_image(mask, x, g, WL, source=src)
        # propagating orders conserve power; evanescent ones are lost
        assert I.mean() <= mask.mean() + 1e-12
        assert I.mean() > 0.9*mask.mean()


def test_tilt_shifts_the_shadow():
    x = np.linspace(-100, 100, 2**13, endpoint=False)
    mask = (np.abs(x) < 5).astype(float)
    g, ang = 50.0, 2.0
    I0 = px.proximity_image(mask, x, g, WL)
    I1 = px.proximity_image(mask, x, g, WL, source=px.Source.coherent(ang))
    dx = x[1] - x[0]
    shift = (np.argmax(np.fft.ifft(np.fft.fft(I1)*np.conj(np.fft.fft(I0))).real))
    shift = (shift if shift < x.size//2 else shift - x.size)*dx
    assert shift == pytest.approx(px.shadow_shift(g, ang), abs=2*dx)


def test_resist_depth_equals_reduced_air_gap_paraxially():
    x = np.linspace(-60, 60, 2**12, endpoint=False)
    mask = (np.abs(x) < 10).astype(float)
    I_r = px.proximity_image(mask, x, 20.0, WL, depth=1.0, n_resist=1.7)
    I_a = px.proximity_image(mask, x, 20.0 + 1/1.7, WL)
    assert np.max(np.abs(I_r - I_a)) < 0.025


def test_several_gaps_match_single_calls():
    x = np.linspace(-30, 30, 256, endpoint=False)
    mask = (np.abs(x) < 4).astype(complex)
    src = px.Source.from_shape("annulus", 2.0, n=7, inner_angle=1.0)
    stack = px.proximity_image(mask, x, [5.0, 12.0], WL, source=src)
    assert np.allclose(stack[1], px.proximity_image(mask, x, 12.0, WL, source=src))


def test_2d_mask_invariant_in_y_matches_1d():
    x = np.linspace(-20, 20, 128, endpoint=False)
    y = np.linspace(-5, 5, 32, endpoint=False)
    m1 = (np.abs(x) < 3).astype(float)
    m2 = np.tile(m1, (y.size, 1))
    src = px.Source.from_shape("disk", 3.0, n=5)
    I1 = px.proximity_image(m1, x, 10.0, WL, source=src)
    I2 = px.proximity_image(m2, x, 10.0, WL, y=y, source=src)
    assert np.allclose(I2, I1[None, :])


def test_talbot_length_and_self_image():
    p = 0.6
    zT = px.talbot_length(p, WL)
    assert zT == pytest.approx(WL/(1 - np.sqrt(1 - (WL/p)**2)))
    assert px.talbot_length(10.0, 0.5, paraxial=True) == pytest.approx(400.0)
    assert px.talbot_length(10.0, 0.5) == pytest.approx(400.0, rel=1e-3)
    with pytest.raises(ValueError):
        px.talbot_length(0.3, WL)
    x = np.linspace(0, p, 200, endpoint=False)
    g = (x < p/2).astype(float)
    I = px.proximity_image(g, x, [2.0, 2.0 + zT, 2.0 + zT/2], WL)
    assert np.allclose(I[0], I[1], atol=1e-10)
    assert np.allclose(np.roll(I[0], 100), I[2], atol=1e-10)       # half-period shift


def test_displacement_talbot_halves_the_period_and_ignores_the_gap():
    p = 0.6
    x = np.linspace(0, p, 128, endpoint=False)
    g = (x < p/2).astype(float)
    zT = px.talbot_length(p, WL)
    D1 = px.displacement_talbot_image(g, x, 10.0, WL, zT)
    D2 = px.displacement_talbot_image(g, x, 33.3, WL, zT)
    assert np.allclose(D1, D2, atol=1e-12)
    F = np.abs(np.fft.fft(D1))/D1.size
    assert F[1] < 1e-12 and F[2] > 0.05


def test_source_shapes():
    disk = px.Source.from_shape("disk", 2.0, n=11)
    assert disk.half_angle == pytest.approx(2.0, rel=1e-3)
    assert np.isclose(disk.weights.sum(), 1.0)
    ring = px.Source.from_shape("annulus", 2.0, n=21, inner_angle=1.5)
    th = np.hypot(*ring.angles)
    assert th.min() >= 1.5 - 1e-6
    cross = px.Source.from_shape("cross", 3.0, n=21, arm_width=1.0)
    tx, ty = cross.angles
    assert np.all(np.minimum(np.abs(tx), np.abs(ty)) <= 0.5 + 1e-6)
    turned = px.Source.from_shape("cross", 3.0, n=21, arm_width=1.0, rotation=45)
    tx, ty = turned.angles
    assert np.any((np.abs(tx) > 1) & (np.abs(ty) > 1))
    custom = px.Source.from_shape(lambda a, b: (a > 0).astype(float), 1.0, n=5)
    assert np.all(custom.angles[0] > 0)
    assert len(px.Source.from_shape("disk", 0.0)) == 1
    with pytest.raises(ValueError):
        px.Source.from_shape("hexagon", 1.0)
    with pytest.raises(ValueError):
        px.Source([0, 0.1], [0], None)


@pytest.mark.parametrize("levels", ["binary", "alternating", "phase"])
def test_optimize_mask_gradient(levels):
    rng = np.random.default_rng(5)
    x = np.linspace(-16, 16, 32, endpoint=False)
    X, Y = np.meshgrid(x, x)
    tgt = ((np.abs(X) < 5) & (np.abs(Y) < 5)).astype(float)
    src = px.Source.from_shape("disk", 1.5, n=3)
    FX, FY = px._grid_frequencies(tgt, x, x)
    H_sets = [[px._transfer(FX, FY, a, b, g, WL, 1.0, 0.0, 1.0) for a, b in zip(src.sx, src.sy)]
              for g in (20.0, 25.0)]
    K = np.exp(-2*np.pi**2*0.8**2*(FX**2 + FY**2))
    ap = (np.abs(X) < 12).astype(float)
    for kw in (dict(K=None, gray=0.0, aperture=None), dict(K=K, gray=0.05, aperture=ap)):
        if levels == "phase" and kw["K"] is not None:
            kw = dict(K=None, gray=0.0, aperture=ap)
        th = 0.3*rng.normal(size=tgt.size)
        f = lambda t: px._loss_and_gradient(t, tgt.shape, tgt, np.ones_like(tgt), H_sets,
                                            list(src.weights), levels, 4.0, 0.3, 30.0, **kw)
        _, grad = f(th)
        for k in rng.integers(0, tgt.size, 4):
            e = np.zeros_like(th)
            e[k] = 1e-6
            num = (f(th + e)[0] - f(th - e)[0])/2e-6
            assert grad[k] == pytest.approx(num, rel=1e-4, abs=1e-10)


def test_optimize_mask_improves_the_print():
    x = np.linspace(-24, 24, 96, endpoint=False)
    X, Y = np.meshgrid(x, x)
    tgt = (((np.abs(X) < 3) & (np.abs(Y) < 12)) | ((np.abs(Y + 9) < 3) & (np.abs(X) < 10))).astype(float)
    src = px.Source.from_shape("disk", 2.0, n=3)
    thr = 0.3
    err = lambda m: np.mean((px.proximity_image(m, x, 30.0, WL, y=x, source=src) > thr) != (tgt > 0.5))
    res = px.optimize_mask(tgt, x, 30.0, WL, y=x, source=src, threshold=thr, n_iter=60,
                           feature_size=0.5, gray=0.01)
    assert set(np.unique(res.mask.real)) <= {0.0, 1.0}
    assert err(res.mask) < 0.5*err(tgt)
    assert res.loss[-1] < res.loss[0]


def test_fresnel_hologram_prints_at_a_large_gap():
    x = np.linspace(-40, 40, 128, endpoint=False)
    X, Y = np.meshgrid(x, x)
    tgt = ((np.abs(X) < 2) & (np.abs(Y) < 12)).astype(float)
    ap = ((np.abs(X) < 25) & (np.abs(Y) < 25)).astype(float)
    phi = px.fresnel_hologram(tgt, x, 150.0, WL, y=x, aperture=ap, n_iter=60)
    I = px.proximity_image(ap*np.exp(1j*phi), x, 150.0, WL, y=x)
    assert I[tgt > 0.5].mean() > 3*I[tgt < 0.5].mean()
    assert I[tgt > 0.5].mean() > 2.0                       # the light of the aperture is gathered
    q = px.quantize_phase(phi, 4)
    k = q/(np.pi/2)
    assert np.allclose(k, np.round(k)) and k.min() >= 0 and k.max() <= 3


def test_small_helpers():
    assert px.fresnel_scale(20.0, WL) == pytest.approx(np.sqrt(7.3))
    assert px.shadow_shift(10.0, 0.0) == 0.0
    assert px.shadow_shift(10.0, 45.0) == pytest.approx(10.0)
    assert px.shadow_shift(10.0, 30.0, n_gap=1.5) == pytest.approx(10*np.tan(np.arcsin(0.5/1.5)))


def test_index_of_the_gap():
    # a gap of index n acts like an air gap g/n paraxially, and scales the Talbot length
    x = np.linspace(-80, 80, 2**12, endpoint=False)
    from scipy.special import erf
    mask = 0.5*(erf((15 - np.abs(x))/0.7) + 1)       # soft edges: no orders beyond 1/lambda
    I_n = px.proximity_image(mask, x, 30.0, WL, n_gap=1.5)
    I_a = px.proximity_image(mask, x, 20.0, WL)
    assert np.max(np.abs(I_n - I_a)) < 0.02
    assert px.talbot_length(0.6, WL, n=1.5) == pytest.approx(px.talbot_length(0.6, WL/1.5))
    assert px.fresnel_scale(30.0, WL, n=1.5) == pytest.approx(px.fresnel_scale(20.0, WL))
    phi1 = px.fresnel_hologram((np.abs(x) < 2).astype(float), x, 100.0, WL, n_gap=1.5, n_iter=5,
                               rng=np.random.default_rng(1))
    assert phi1.shape == x.shape


def test_field_matches_image_for_one_direction():
    x = np.linspace(-20, 20, 128, endpoint=False)
    y = np.linspace(-20, 20, 64, endpoint=False)
    X, Y = np.meshgrid(x, y)
    mask = ((np.abs(X) < 4) & (np.abs(Y) < 6)).astype(float)
    kw = dict(n_gap=1.2, depth=0.5, n_resist=1.7)
    E = px.proximity_field(mask, x, 12.0, WL, y=y, direction=(0.02, -0.03), **kw)
    src = px.Source([0.02], [-0.03])
    assert np.allclose(np.abs(E)**2, px.proximity_image(mask, x, 12.0, WL, y=y, source=src, **kw))


def test_displacement_talbot_2d_with_source():
    p = 0.5
    x = np.linspace(-p/2, p/2, 32, endpoint=False)
    X, Y = np.meshgrid(x, x)
    holes = (np.hypot(X, Y) < p/4).astype(float)
    zT = px.talbot_length(p, WL)
    src = px.Source.from_shape("disk", 0.05, n=3)
    kw = dict(y=x, source=src, n_steps=32, depth=0.2, n_resist=1.7, n_gap=1.0)
    D1 = px.displacement_talbot_image(holes, x, 20.0, WL, zT, **kw)
    D2 = px.displacement_talbot_image(holes, x, 27.0, WL, zT, **kw)
    assert np.max(np.abs(D1 - D2)) < 0.05*D1.max()    # exact only for normal incidence
    F = np.abs(np.fft.fft2(px.displacement_talbot_image(holes, x, 20.0, WL, zT, y=x)))
    assert F[0, 1] < 1e-9*F[0, 0] and F[1, 1] > 1e-3*F[0, 0]     # square lattice at p/sqrt(2), turned


@pytest.mark.parametrize("levels", ["alternating", "phase"])
def test_optimize_mask_options(levels):
    x = np.linspace(-20, 20, 128, endpoint=False)
    tgt = (np.abs(np.abs(x) - 4) < 1).astype(float)          # two lines
    init = np.where(x < 0, 1.0, -1.0)*tgt if levels == "alternating" else None
    w = np.ones_like(x)
    w[np.abs(x) > 15] = 0.0
    res = px.optimize_mask(tgt, x, [18.0, 22.0], WL, levels=levels, initial=init, weight=w,
                           steepness=20.0, beta=3.0, threshold=0.4, n_stages=2, n_iter=40,
                           aperture=(np.abs(x) < 18).astype(float), n_gap=1.0, depth=0.0,
                           n_resist=1.0)
    assert res.loss[-1] < res.loss[0]
    assert np.all(res.mask[np.abs(x) >= 18] == 0)
    if levels == "alternating":
        assert set(np.unique(res.mask.real)) <= {-1.0, 0.0, 1.0}
    else:
        assert np.allclose(np.abs(res.mask[np.abs(x) < 18]), 1.0)
