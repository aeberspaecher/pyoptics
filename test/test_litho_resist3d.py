#!/usr/bin/env python

"""Check the 3D resist model of pyoptics.litho.resist3d.

References: the x-z model of pyoptics.litho.resist for layouts invariant
along y (bake and development), planar fronts, symmetry under exchanging x
and y, conservation of acid, analytic outlines of circles and ellipses,
and the dose and tone dependence of the full chain for contact holes and
pillars.
"""

import numpy as np
import pytest

from pyoptics.litho import (Illumination, LithoSimulation, MaskLayout, Projector, ThinMask,
                            WaferStack, resist, resist3d)


WL = 193.0
N_WATER = 1.437


def test_development_reduces_to_the_x_z_model():
    """A rate invariant along y gives the fast marching solution of the x-z
    model, for both orientations."""

    rng = np.random.default_rng(3)
    rate_2d = np.exp(rng.normal(0.0, 1.5, (14, 24))) + 0.1
    T_2d = resist.develop(rate_2d, 3.0, 4.0)
    rate_3d = np.repeat(rate_2d[:, None, :], 6, axis=1)
    T_3d = resist3d.develop_3d(rate_3d, 3.0, 2.5, 4.0)
    assert np.allclose(T_3d, T_2d[:, None, :], rtol=1e-12)
    T_yx = resist3d.develop_3d(np.swapaxes(rate_3d, 1, 2), 2.5, 3.0, 4.0)
    assert np.allclose(np.swapaxes(T_yx, 1, 2), T_3d, rtol=1e-12)


def test_planar_and_lateral_development():
    rate = np.full((10, 8, 8), 5.0)
    T = resist3d.develop_3d(rate, 2.0, 2.0, 3.0)
    assert np.allclose(T, ((np.arange(10) + 0.5)*3.0/5.0)[:, None, None])

    # a fast column (rate 100) in slow resist (rate 1): the front comes down the column and
    # spreads sideways, the arrival time grows with the distance from the column
    rate = np.ones((6, 15, 15))
    rate[:, 7, 7] = 100.0
    T = resist3d.develop_3d(rate, 1.0, 1.0, 1.0)
    assert T[-1, 7, 7] < 0.1
    assert np.all(np.diff(T[-1, 7, 7:]) > 0)
    assert np.allclose(T[-1, 7, 8:], T[-1, 8:, 7])  # symmetric in x and y


def test_bake_reduces_to_the_x_z_model():
    model = resist.ResistModel(diffusion_length=18.0, amplification=2.5, quencher=0.15,
                               quencher_diffusion_length=8.0, neutralization=30.0, n_steps=12)
    x = np.arange(32)*5.0
    z = (np.arange(12) + 0.5)*8.0
    acid = 0.6*np.exp(-((x - 80.0)/25.0)**2)[None, :]*(1 - 0.2*np.cos(2*np.pi*z/57.0))[:, None]
    h_2d, m_2d = model.bake(acid, 5.0, 8.0)
    h_3d, m_3d = resist3d.bake_3d(model, np.repeat(acid[:, None, :], 4, axis=1), 5.0, 7.0, 8.0)
    assert np.allclose(h_3d, h_2d[:, None, :], atol=1e-12)
    assert np.allclose(m_3d, m_2d[:, None, :], atol=1e-12)


def test_bake_diffuses_in_all_directions():
    model = resist.ResistModel(diffusion_length=12.0, amplification=0.0, quencher=0.0, n_steps=5)
    acid = np.zeros((8, 32, 32))
    acid[:, 16, 16] = 1.0
    h, m = resist3d.bake_3d(model, acid, 4.0, 4.0, 10.0)
    assert np.isclose(h.sum(), acid.sum())
    assert np.allclose(h, np.swapaxes(h, 1, 2))
    # variance of the spread along x: sigma**2 (the grid point has none)
    u = (np.arange(32) - 16)*4.0
    p = h[0].sum(axis=0)
    assert np.isclose(np.sum(p*u**2)/p.sum(), 12.0**2, rtol=1e-3)
    assert np.allclose(m, 1.0)


def synthetic_latent(N=40, pitch=200.0, N_z=4, opening=True):
    x = pitch*(np.arange(N)/N - 0.5)
    z = (np.arange(N_z) + 0.5)*25.0
    return resist3d.LatentImage3D(x, x.copy(), z, np.zeros((N_z, N, N)), (0.0, 0.0), opening, 100.0,
                                  pitch, pitch)


@pytest.mark.parametrize("a, b", [(1.0, 1.0), (1.3, 0.8)])
def test_outline_of_an_ellipse(a, b):
    """Arrival time sqrt((x/a)**2 + (y/b)**2) at rate 1: at the time t the
    edge is an ellipse with the half axes a*t and b*t."""

    lat = synthetic_latent()
    X, Y = np.meshgrid(lat.x, lat.y)
    T = np.repeat(np.hypot(X/a, Y/b)[None], len(lat.z), axis=0)
    t = 40.0
    p = resist3d.profile_3d(lat, T, t)
    assert np.allclose(p.cd_x, 2*a*t, atol=0.05)
    assert np.allclose(p.cd_y, 2*b*t, atol=0.05)
    assert np.allclose(p.cd, 2*np.sqrt(a*b)*t, rtol=5e-3)
    assert np.isclose(p.sidewall_angle, 90.0)
    assert p.cleared
    x_o, y_o = p.outline(50.0)
    assert np.allclose((x_o/(a*t))**2 + (y_o/(b*t))**2, 1.0, atol=0.02)

    # a pillar of resist outside of the same contour
    lat_p = synthetic_latent(opening=False)
    p = resist3d.profile_3d(lat_p, 2*t - T, t)  # T mirrored: resist inside the ellipse
    assert np.allclose(p.cd_x, 2*a*t, atol=0.05)

    # closed (center not developed) and merged (reaching the border of the cell)
    assert np.all(np.isnan(resist3d.profile_3d(lat, T + 50.0, t).cd))
    assert np.all(np.isnan(resist3d.profile_3d(lat, T, 150.0).cd))
    assert not resist3d.profile_3d(lat, T + 50.0, t).cleared


def contact_sim(tone="dark", polarization="TE", **kwargs):
    stack = WaferStack((1.70, 0.03, 90.0), below=[(1.82, 0.34, 38.0)], substrate=(0.883, 2.778))
    return LithoSimulation(MaskLayout.contact_holes(200.0, 100.0, tone=tone), ThinMask.binary(),
                           Illumination.annular(0.9, 0.6, n_samples=5, polarization=polarization),
                           Projector(1.35, WL, n=N_WATER), wafer=stack, **kwargs)


def test_intensity_in_resist_3d():
    sim = contact_sim()
    lat = resist3d.intensity_in_resist_3d(sim, N_x=24, N_z=6)
    assert lat.I.shape == (6, 24, 24)
    assert lat.opening
    # the cut through the center is the latent image of the x-z model
    assert np.allclose(lat.cut("x").I, resist.intensity_in_resist(sim, N_x=24, N_z=6).I)
    assert np.allclose(lat.cut("y").I, lat.cut("x").I)  # TE annular source: symmetric hole
    with pytest.raises(ValueError):
        resist3d.intensity_in_resist_3d(sim.with_(wafer=None))
    with pytest.raises(ValueError):
        resist3d.intensity_in_resist_3d(sim.with_(layout=MaskLayout.lines_spaces(200.0, 100.0)))


def test_contact_hole_through_dose():
    sim = contact_sim()
    lat = resist3d.intensity_in_resist_3d(sim, N_x=32, N_z=10)
    model = resist.ResistModel(C=0.05, diffusion_length=12.0, amplification=2.0, quencher=0.1)
    profiles = [resist3d.process_3d(model, lat, D, n_theta=24).profile for D in (15.0, 30.0, 60.0)]
    assert not profiles[0].cleared
    assert profiles[1].cleared and profiles[2].cleared
    assert profiles[1].cd_middle < profiles[2].cd_middle
    p = profiles[1]
    assert np.allclose(p.cd_x, p.cd_y, equal_nan=True)  # symmetric source and layout
    assert np.isnan(p.cd[0])  # the top cell is within the top loss: developed everywhere
    assert p.cd_bottom < np.nanmax(p.cd) and p.sidewall_angle < 90.0  # narrows towards the bottom
    assert np.isclose(p.top_loss, model.r_min*model.develop_time, rtol=0.05)

    D = resist3d.dose_to_size_3d(model, lat, 90.0, n_theta=24)
    assert np.isclose(resist3d.process_3d(model, lat, D, n_theta=24).profile.cd_middle, 90.0, atol=0.05)
    # the x-z cut (a trench of the same cross section) needs a little less dose
    assert model.dose_to_size(lat.cut("x"), 90.0) < D


def test_pillar_and_polarization():
    lat = resist3d.intensity_in_resist_3d(contact_sim(tone="clear"), N_x=32, N_z=8)
    assert not lat.opening
    model = resist.ResistModel(C=0.05, diffusion_length=12.0, amplification=2.0, quencher=0.1)
    cds = [resist3d.process_3d(model, lat, D, n_theta=24).profile.cd_middle for D in (10.0, 20.0)]
    assert cds[1] < cds[0]  # a pillar shrinks with dose

    # x polarized: the hole is elliptical
    lat = resist3d.intensity_in_resist_3d(contact_sim(polarization="x"), N_x=32, N_z=8)
    p = resist3d.process_3d(model, lat, 35.0, n_theta=24).profile
    assert abs(p.cd_at(45.0, "cd_x") - p.cd_at(45.0, "cd_y")) > 3.0


def test_compiled_development_equals_numpy():
    from pyoptics import _numba
    from pyoptics.litho import resist3d as r3
    if not _numba.available:
        pytest.skip("numba not installed")
    rate = np.exp(np.random.default_rng(0).standard_normal((12, 10, 14)))
    T = np.full(rate.shape, np.inf)
    U = np.empty_like(T)
    for _ in range(25):
        ref = r3._upwind(T, 1/rate, 2.0, 2.5, 1.5)
        r3._upwind_kernel(T, 1/rate, 2.0, 2.5, 1.5, U)
        assert np.array_equal(np.isfinite(ref), np.isfinite(U))
        assert np.allclose(np.where(np.isfinite(ref), ref, 0), np.where(np.isfinite(U), U, 0), rtol=1e-14)
        T = np.minimum(T, ref)
