#!/usr/bin/env python
#-*- coding:utf-8 -*-

"""Check the exposure over wafer topography of pyoptics.litho.topography.

References: plane films against the thin film model of WaferStack, the
reflection of the field solver against rcwa2d, the continuity of the
tangential field across the layers, supercells, mirror and x-y symmetry,
and the resist chain against pyoptics.litho.resist.
"""

import numpy as np
import pytest

from pyoptics.litho import (Illumination, LithoSimulation, MaskLayout, Projector, ThinMask, WaferStack,
                            resist)
from pyoptics.litho.rcwa2d import Layer2D, rcwa2d
from pyoptics.litho.topography import (Topography, _solve_fields, develop_over_topography,
                                       image_over_topography)


WL, N_WATER, NA = 193.0, 1.437, 1.2
RESIST, BARC, SI = (1.70, 0.03), (1.82, 0.34), (0.883, 2.778)


def _sim(layout, polarization="unpolarized", n_samples=5):
    return LithoSimulation(layout, ThinMask.att_psm(0.06),
                           Illumination.annular(0.8, 0.5, n_samples=n_samples, polarization=polarization),
                           Projector(NA, WL, n=N_WATER))


@pytest.mark.parametrize("polarization", ["x", "TE", "unpolarized"])
@pytest.mark.parametrize("layout", [MaskLayout.lines_spaces(180.0, 90.0), MaskLayout.contact_holes(240.0, 120.0)])
def test_plane_films_equal_wafer_stack(polarization, layout):
    stack = WaferStack(RESIST + (120.0,), below=[BARC + (30.0,)], substrate=SI, above=[(1.55, 0.0, 20.0)])
    sim = _sim(layout, polarization).with_(wafer=stack)
    latent = resist.intensity_in_resist(sim, focus=30.0, N_x=24, N_z=6)
    y0 = layout.features[0][1] if layout.pitch_y is not None else 0.0
    img = image_over_topography(sim, Topography.flat(stack), latent.x, latent.z + 20.0, y=y0, focus=30.0)
    assert np.allclose(img.I[:, 0], latent.I, rtol=1e-10, atol=1e-12)
    assert img.in_resist.all()


def _stack():
    return [Layer2D(80.0, 1.7 + 0.03j), Layer2D(50.0, 1.7 + 0.03j, [(10.0, 20.0, 120.0, 100.0, 0.88 + 2.78j)]),
            Layer2D(30.0, 1.5)]


def test_solver_reflection_equals_rcwa2d():
    layers = _stack()
    res = rcwa2d(400.0, 300.0, layers, WL, 0.3, 0.2, n_in=N_WATER, n_out=0.88 + 2.78j, n_orders=(4, 3))
    No = len(res.m)
    e = np.zeros((1, 2*No, 2), dtype=complex)
    e[0, res.i0, 0] = e[0, No + res.i0, 1] = 1.0
    _, r = _solve_fields(layers, 400.0, 300.0, 4, 3, res.Kx, res.Ky, N_WATER, 0.88 + 2.78j, 2*np.pi/WL, e)
    assert np.allclose(r.reshape(1, 2, No, 2).transpose(0, 2, 1, 3), res.r, atol=1e-12)


def test_tangential_field_is_continuous():
    layers = _stack()
    res = rcwa2d(400.0, 300.0, layers, WL, -0.2, 0.4, n_in=N_WATER, n_out=0.88 + 2.78j, n_orders=(3, 3))
    No = len(res.m)
    rng = np.random.default_rng(1)
    e = rng.normal(size=(1, 2*No, 2)) + 1j*rng.normal(size=(1, 2*No, 2))
    k0 = 2*np.pi/WL
    stack, _ = _solve_fields(layers, 400.0, 300.0, 3, 3, res.Kx, res.Ky, N_WATER, 0.88 + 2.78j, k0, e)

    def fields(s, z):
        p = np.exp(1j*s["gamma"]*k0*z)[:, :, None]
        m = np.exp(1j*s["gamma"]*k0*(s["thickness"] - z))[:, :, None]
        return s["W"] @ (p*s["c_plus"] + m*s["c_minus"]), s["V"] @ (p*s["c_plus"] - m*s["c_minus"])

    for upper, lower in zip(stack[:-1], stack[1:]):
        for a, b in zip(fields(upper, upper["thickness"]), fields(lower, 0.0)):
            assert np.allclose(a, b, atol=1e-9*np.abs(a).max())


def test_supercell_and_dummy_rectangles():
    """A topography of plane films written as rectangles of the same index on a
    supercell of three mask pitches gives the plane film image."""

    layout = MaskLayout.lines_spaces(160.0, 80.0)
    sim = _sim(layout)
    flat = Topography.flat(WaferStack(RESIST + (100.0,), substrate=SI))
    n_r = RESIST[0] + 1j*RESIST[1]
    dummy = Topography([Layer2D(60.0, n_r, [(30.0, 0.0, 100.0, np.inf, n_r)]), Layer2D(40.0, n_r)], SI, n_r,
                       period_x=480.0)
    x, z = np.linspace(-240.0, 240.0, 31), np.linspace(5.0, 95.0, 7)
    a = image_over_topography(sim, flat, x, z).I
    b = image_over_topography(sim, dummy, x, z).I
    assert np.allclose(a, b, rtol=1e-9, atol=1e-12)


def test_mirror_symmetry_over_a_sloped_mesa():
    sim = _sim(MaskLayout.lines_spaces(200.0, 100.0))
    topo = Topography.mesa(RESIST + (150.0,), 60.0, 600.0, 1000.0, sidewall_angle=60.0)
    x, z = np.linspace(-400.0, 400.0, 33), np.array([20.0, 100.0, 140.0])
    I = image_over_topography(sim, topo, x, z).I[:, 0]
    assert np.allclose(I, I[:, ::-1], rtol=1e-8, atol=1e-12)
    assert np.isnan(topo.index(0.0, 0.0, -1.0)).all()


def test_x_and_y_are_equivalent():
    """Lines along y over mesa lines along y equal the transposed problem:
    lines along x over mesas along x (2D RCWA with orders along y)."""

    kw = dict(sidewall_angle=70.0, n_slices=3)
    sim_x = _sim(MaskLayout.lines_spaces(200.0, 100.0), "unpolarized", 5)
    sim_y = _sim(MaskLayout.lines_spaces(200.0, 100.0, orientation="x"), "unpolarized", 5)
    t_x = Topography.mesa(RESIST + (150.0,), 60.0, 300.0, 400.0, center=(50.0, 0.0), **kw)
    t_y = Topography.mesa(RESIST + (150.0,), 60.0, np.inf, None, length=300.0, period_y=400.0,
                          center=(0.0, 50.0), **kw)
    u, z = np.linspace(-200.0, 200.0, 17), np.array([30.0, 120.0, 145.0])
    a = image_over_topography(sim_x, t_x, u, z, n_orders=(8, 0)).I[:, 0]
    b = image_over_topography(sim_y, t_y, 0.0, z, y=u, n_orders=(0, 8)).I[:, :, 0]
    assert np.allclose(a, b, rtol=1e-8, atol=1e-12)


def test_incommensurate_period_raises():
    sim = _sim(MaskLayout.lines_spaces(200.0, 100.0))
    topo = Topography.mesa(RESIST + (150.0,), 60.0, 300.0, 500.0)
    with pytest.raises(ValueError):
        image_over_topography(sim, topo, [0.0], [10.0])
    with pytest.raises(ValueError):
        Topography([Layer2D(10.0, 1.7, [(0.0, 0.0, 50.0, np.inf, 1.5)])], SI, 1.7)


def test_resist_chain_equals_resist_module_on_plane_films():
    stack = WaferStack(RESIST + (100.0,), substrate=SI)
    sim = _sim(MaskLayout.lines_spaces(180.0, 90.0)).with_(wafer=stack)
    latent = resist.intensity_in_resist(sim, N_x=48, N_z=20)
    img = image_over_topography(sim, Topography.flat(stack), latent.x, latent.z)
    model = resist.ResistModel(diffusion_length=15.0, quencher=0.1)
    ref = model.process(latent, 20.0)
    res = develop_over_topography(model, img, 20.0)
    assert np.allclose(res.arrival, ref.arrival, rtol=1e-8)
    row = 10
    assert np.isclose(res.cd(row, latent.center), ref.profile.cd[row], rtol=1e-8)


def test_conformal_resist_has_the_medium_above_the_field():
    sim = _sim(MaskLayout.lines_spaces(200.0, 100.0))
    topo = Topography.mesa(RESIST + (150.0,), 60.0, 600.0, 1000.0, planarized=False)
    img = image_over_topography(sim, topo, np.array([-450.0, 0.0]), np.array([30.0, 100.0]))
    assert img.medium[0, 0, 0] and img.in_resist[0, 0, 1] and img.in_resist[1].all()
    assert np.isclose(img.index[0, 0, 0], N_WATER)
