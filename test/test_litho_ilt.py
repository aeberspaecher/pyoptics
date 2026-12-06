#!/usr/bin/env python

"""Check pyoptics.litho.ilt: pixel masks against layouts imaged with Abbe's
method, the gradients of the cost (mask and source) against finite
differences, the regularization (mask rules) and that the optimizations
lower the pattern error.
"""

import numpy as np
import pytest

from pyoptics.litho import Illumination, LithoSimulation, MaskLayout, Projector, ThinMask
from pyoptics.litho import ilt, source_opt as so


T_SHAPE = [(-150, -25), (150, -25), (150, 25), (25, 25), (25, 150), (-25, 150), (-25, 25), (-150, 25)]


@pytest.fixture(scope="module")
def sim():
    P = Projector(1.35, 193.0, n=1.437)
    L = MaskLayout.from_polygons(400, 400, [T_SHAPE])
    ill = Illumination.annular(0.9, 0.6, n_samples=9, polarization="TE")
    return LithoSimulation(L, ThinMask.att_psm(), ill, P)


def test_pixel_coefficients_equal_layout():
    px = ilt.PixelMask(400, 300, 40)
    assert px.shape == (30, 40) and np.isclose(px.dx, 10) and np.isclose(px.dy, 10)
    L = MaskLayout(400, 300, [(-55, 25, 70, 110), (100, -60, 40, 20)], tone="dark")
    p = px.rasterize(L)
    assert set(np.unique(p)) == {0.0, 1.0}  # edges on pixel boundaries
    m, n = np.arange(-7, 8), np.arange(-5, 6)
    C = L.region_coefficients(m, n)["feature"]
    assert np.allclose(px.coefficients(p, m, n), C, atol=1e-14)
    for tone in ("dark", "clear"):
        L2 = px.layout(p, tone=tone)
        assert np.array_equal(px.rasterize(L2), p)


def test_image_equals_abbe(sim):
    opt = ilt.MaskOptimizer(sim, 40, energy=None)
    p = opt.pixels.rasterize(sim.layout, 1)
    abbe = sim.with_(layout=opt.pixels.layout(p)).image(opt.pixels.x, opt.pixels.y)
    assert np.allclose(opt.image(p)[0], abbe, atol=1e-10)
    assert np.array_equal(opt.target, p)


@pytest.mark.parametrize("source", [False, True])
def test_gradients(sim, source):
    pixels = so.SourcePixels(9, symmetry="xy") if source else None
    opt = ilt.MaskOptimizer(sim, 32, foci=(0.0, 50.0), doses=(0.95, 1.05), source=pixels)
    rng = np.random.default_rng(3)
    p = np.clip(0.8*opt.target + 0.1 + 0.05*rng.standard_normal(opt.pixels.shape), 0, 1)
    w = opt.weights0 + (0.02*rng.uniform(size=len(opt.weights0)) if source else 0)
    kw = dict(tv=0.5, grey=0.2)
    terms, g_p, g_w = opt._cost(p, w, **kw)
    h = 1E-6
    d = rng.standard_normal(p.shape)
    fd = (opt._cost(p + h*d, w, **kw)[0]["total"] - opt._cost(p - h*d, w, **kw)[0]["total"])/(2*h)
    assert np.isclose(fd, np.sum(g_p*d), rtol=1e-5)
    if source:
        d = rng.standard_normal(w.shape)
        fd = (opt._cost(p, w + h*d, **kw)[0]["total"] - opt._cost(p, w - h*d, **kw)[0]["total"])/(2*h)
        assert np.isclose(fd, g_w @ d, rtol=1e-5)


def test_mask_rule_check():
    px = ilt.PixelMask(200, 200, 40)  # 5 nm pixels
    L = MaskLayout(200, 200, [(-50, 0, 60, 100), (40, 0, 20, 100)], tone="dark")
    p = px.rasterize(L)
    width, space = ilt.mask_rule_check(p, px, 40)
    assert width.sum() == 20*4  # the 20 nm bar
    assert space.sum() == 0  # spaces of 50 and 70 nm between the shapes
    width, space = ilt.mask_rule_check(p, px, 10, 60)
    assert width.sum() == 0 and space.sum() == 10*20
    width, space = ilt.mask_rule_check(p, px, 10, 80)
    assert space.sum() == (10 + 14)*20
    assert ilt.mask_rule_check(p, px, 40, shape="disk")[0].sum() > 20*4  # and the corners
    assert np.isclose(ilt.perimeter(p > 0.5, px.dx, px.dy), 2*(60 + 100) + 2*(20 + 100))


def test_ilt_lowers_pattern_error(sim):
    opt = ilt.MaskOptimizer(sim, 48, foci=(0.0, 40.0))
    before = opt.pattern_error(opt.target)
    free = opt.optimize(max_iter=30)
    assert np.all(opt.pattern_error(free.mask) < 0.3*before)
    reg = opt.optimize(blur=8.0, robust=0.1, tv=0.5, max_iter=30)
    assert np.all(opt.pattern_error(reg.binary.astype(float)) < 0.5*before)
    assert reg.history[-1] <= opt._cost(opt.target, opt.weights0, tv=0.5)[0]["total"]
    with pytest.raises(ValueError):
        opt.optimize(robust=0.1)
    n_free = sum(map(np.sum, ilt.mask_rule_check(free.mask, opt.pixels, 30)))
    n_reg = sum(map(np.sum, ilt.mask_rule_check(reg.mask, opt.pixels, 30)))
    assert n_reg < n_free
    assert ilt.perimeter(reg.binary, opt.pixels.dx, opt.pixels.dy) < \
        ilt.perimeter(free.binary, opt.pixels.dx, opt.pixels.dy)


def test_source_mask_optimization(sim):
    opt = ilt.MaskOptimizer(sim, 32, foci=(0.0, 60.0), source=so.SourcePixels(9, symmetry="xy"))
    mask_only = opt.optimize(blur=8.0, max_iter=20, optimize_source=False)
    smo = opt.optimize(blur=8.0, max_iter=20, alternations=1)
    assert smo.cost["total"] < mask_only.cost["total"]
    assert np.isclose(smo.weights.sum(), 1.0) and np.all(smo.weights >= 0)
    # the optimized illumination images the binary mask as the optimizer does (Abbe)
    s = sim.with_(layout=opt.pixels.layout(smo.binary), illumination=smo.illumination)
    I = s.image(opt.pixels.x, opt.pixels.y)
    assert np.allclose(I, opt.image(smo.binary.astype(float), smo.weights)[0], atol=2e-3)
    with pytest.raises(ValueError):
        ilt.MaskOptimizer(sim, 32).optimize(optimize_source=True)


def test_rejects_unsupported_stacks(sim):
    from pyoptics.litho import BoundaryLayer

    with pytest.raises(ValueError):
        ilt.MaskOptimizer(sim.with_(stack=ThinMask(0.0, boundary_layer=BoundaryLayer(5.0, 0.3, 0.5))))
    with pytest.raises(ValueError):
        ilt.MaskOptimizer(sim.with_(layout=MaskLayout.lines_spaces(100, 50)))


def test_compiled_intensity_and_scaling():
    rng = np.random.default_rng(2)
    E = rng.standard_normal((2, 3, 4, 5, 6)) + 1j*rng.standard_normal((2, 3, 4, 5, 6))
    lam = rng.random((2, 3, 4))
    s = rng.random((3, 5, 6))
    assert np.allclose(ilt._weighted_intensity(E, lam), np.einsum("gfk,gfkyx->gfyx", lam, np.abs(E)**2))
    assert np.allclose(ilt._scale_fields(E, s), s[None, :, None]*E)
