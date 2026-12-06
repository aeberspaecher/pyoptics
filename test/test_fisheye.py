#!/usr/bin/env python

"""Test the fisheye projections, the wide angle ray launch and aiming of
`raytrace.System`, the real entrance pupil and the relative illumination
(against the cos**4 law of an ideal lens), the projection operand and the
fisheye lens of notebook 436 (fisheye lenses).
"""

import numpy as np
import pytest

from pyoptics import fisheye as fe
from pyoptics import lens_optimization as lo
from pyoptics import raytrace as rt


F = 10.0
WL = 587.56e-6


def ideal_lens(field=40.0, wide=True):
    """Stop in front of an ideal lens: h = f tan(theta), the entrance pupil
    is the stop."""

    S = [rt.Surface(np.inf, 5.0, semi_diameter=2.0), rt.IdealLens(F, F)]

    return rt.System(S, 0, WL, field_angle=np.radians(field), wide_angle=wide)


def meniscus_lens():
    """Negative front meniscus, stop and a positive lens: a small wide
    angle lens that takes rays beyond 90 degrees."""

    S = [rt.Surface(30.0, 2.0, n_after=1.7), rt.Surface(9.0, 14.0, n_after=1.0),
         rt.Surface(np.inf, 2.0, semi_diameter=1.0),
         rt.Surface(12.0, 4.0, n_after=1.7), rt.Surface(-12.0, 10.0, n_after=1.0)]

    return rt.System(S, 2, WL, field_angle=np.radians(95.0), wide_angle=True)


@pytest.mark.parametrize("projection", fe.PROJECTIONS)
def test_projections_invert_and_start_as_f_theta(projection):
    t = np.radians(np.linspace(1, 80, 9))
    h = fe.image_height(t, F, projection)
    assert np.allclose(fe.field_angle(h, F, projection), t)
    assert np.isclose(fe.image_height(1e-6, F, projection), F*1e-6, rtol=1e-9)
    radial, sagittal = fe.local_scales(t, F, projection)
    dt = 1e-6
    dh = (fe.image_height(t + dt, F, projection) - fe.image_height(t - dt, F, projection))/(2*dt)
    assert np.allclose(radial, dh, rtol=1e-6)
    assert np.allclose(sagittal, h/np.sin(t))


def test_equisolid_keeps_area_and_stereographic_shape():
    t = np.radians(np.linspace(1, 120, 13))
    r, s = fe.local_scales(t, F, "equisolid")
    assert np.allclose(r*s, F**2)
    r, s = fe.local_scales(t, F, "stereographic")
    assert np.allclose(r, s)
    assert np.isnan(fe.image_height(np.radians(95), F, "rectilinear"))
    assert np.isclose(fe.image_height(np.pi, F, "equisolid"), 2*F)
    with pytest.raises(ValueError):
        fe.image_height(0.1, F, "panini")


def test_field_direction():
    for fx, fy in [(0.1, -0.3), (0.5, 0.2), (0.0, 1.2)]:
        d = np.array([np.tan(fx), np.tan(fy), 1.0])
        assert np.allclose(rt.field_direction((fx, fy)), d/np.linalg.norm(d))
    for deg in (90, 95, 110):
        t = np.radians(deg)
        assert np.allclose(rt.field_direction(t), [0.0, np.sin(t), np.cos(t)])


def test_wide_launch_gives_the_same_aimed_rays():
    S = [rt.Surface(40.0, 4.0, n_after=1.6), rt.Surface(-40.0, 5.0, n_after=1.0),
         rt.Surface(np.inf, 5.0, semi_diameter=4.0), rt.Surface(30.0, 4.0, n_after=1.6),
         rt.Surface(-60.0, 30.0, n_after=1.0)]
    narrow = rt.System(S, 2, WL, field_angle=np.radians(15.0))
    wide = rt.System(S, 2, WL, field_angle=np.radians(15.0), wide_angle=True)
    p = np.linspace(-1, 1, 7)
    for field in (0.0, np.radians(10), (np.radians(5), np.radians(12))):
        a = narrow.trace(narrow.rays(field, p, 0.6*p))
        b = wide.trace(wide.rays(field, p, 0.6*p))
        assert np.allclose(a.points[-1], b.points[-1], atol=1e-9, equal_nan=True)
        assert np.allclose(a.points[3], b.points[3], atol=1e-9, equal_nan=True)  # stop hits
    assert np.allclose(narrow.opd(np.radians(10), N=16).W, wide.opd(np.radians(10), N=16).W,
                       atol=1e-7, equal_nan=True)


def test_chief_ray_beyond_90_degrees_passes_the_stop_centre():
    s = meniscus_lens()
    for deg in (60, 75, 90):
        t = np.radians(deg)
        b = s.trace(s.rays(t, [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, -1.0]))
        assert np.all(b.valid)
        stop = b.points[3]
        assert np.allclose(stop[0, :2], 0.0, atol=1e-9)
        assert np.allclose(np.hypot(stop[1:, 0], stop[1:, 1]), 1.0, atol=1e-9)
        # light from behind the front vertex plane travels towards -z
        assert np.sign(b.directions[0, 0, 2]) == np.sign(np.cos(t))
    h = fe.chief_ray_heights(s, np.radians([30, 60, 90]))
    assert np.all(np.diff(h) > 0)


def test_real_entrance_pupil_of_a_front_stop():
    s = ideal_lens()
    for deg in (0, 20, 40):
        ep = s.real_entrance_pupil(np.radians(deg), n_rim=256)
        area = np.pi*2.0**2*np.cos(np.radians(deg))
        assert np.isclose(ep.area, area, rtol=1e-3)
        assert np.isclose(ep.z, 0.0, atol=1e-9)
        assert np.isclose(ep.width, 4.0, rtol=1e-3)


def test_entrance_pupil_moves_forward_and_grows():
    s = meniscus_lens()
    ep0, ep90 = s.real_entrance_pupil(0.0), s.real_entrance_pupil(np.radians(90))
    assert np.isclose(ep0.z, s.paraxial(0.0).ep_z, rtol=1e-3)
    assert ep90.z < ep0.z - 1.0
    assert ep90.width > 1.2*ep0.width


def test_relative_illumination_is_cos4_for_an_ideal_lens():
    s = ideal_lens()
    t = np.radians([0.0, 15.0, 30.0, 40.0])
    ri, area = fe.relative_illumination(s, t, n_rim=256)
    assert np.allclose(ri, np.cos(t)**4, rtol=2e-3)
    assert np.allclose(area, np.pi*4*np.cos(t), rtol=1e-3)


def test_projection_operand_and_error():
    s = ideal_lens(wide=False)
    t = np.radians([10.0, 30.0])
    assert np.allclose(fe.projection_error(s, t, "rectilinear"), 0.0, atol=1e-9)
    assert np.allclose(fe.projection_distortion(s, t, "equidistant"),
                       100*(np.tan(t)/t - 1), rtol=1e-6)
    op = lo.projection("rectilinear", F, fields=(0.5, 1.0), tolerance=1e-3)
    assert np.allclose(op(s), 0.0, atol=1e-6)
    op = lo.projection("equisolid", F, fields=(1.0,), tolerance=1.0)
    th = s.max_field
    assert np.isclose(op(s)[0], F*np.tan(th) - 2*F*np.sin(th/2))
    with pytest.raises(ValueError):
        lo.projection("fish")


def test_wide_angle_has_no_analytic_jacobian():
    from pyoptics.ray_derivatives import Linearization

    s = meniscus_lens()
    variables = [lo.Curvature(0)]
    dls = lo.DampedLeastSquares(s, variables, [lo.ray_errors(fields=(0.0, 1.0))])
    lin = Linearization(dls.system_at, dls.x, 1e-5*dls._scale, system=dls.system)
    with pytest.raises(NotImplementedError):
        lin.trace_fields([0.1], 0.0, 0.0)


def test_fisheye_lens_of_notebook_437():
    s = fe.fisheye_lens()
    p = s.paraxial(0.0)
    assert np.isclose(p.efl, 8.0, rtol=1e-4)
    assert np.isclose(p.efl/(2*p.ep_radius), 4.0, rtol=1e-3)
    t = np.radians([30.0, 60.0, 90.0, 95.0])
    assert np.all(np.abs(fe.projection_error(s, t, efl=8.0)) < 0.02)
    for deg in (0.0, 60.0, 95.0):
        b = s.trace_pupil(np.radians(deg), np.linspace(-1, 1, 7), 0.0)
        assert np.all(b.valid)  # no vignetting by the clear apertures
        assert s.spot_diagram(np.radians(deg), N=11).rms < 0.03
    ri, _ = fe.relative_illumination(s, np.radians([0.0, 60.0, 95.0]), n_rim=32)
    assert ri[0] == 1.0 and np.all(ri[1:] > 1.0)


def test_cad_rays_of_a_wide_angle_lens_start_in_front_of_their_first_hit():
    pytest.importorskip("build123d")
    from pyoptics import cad

    s = fe.fisheye_lens()
    traced = cad._trace(s, [0.0, s.max_field], 3, "y", 12.0)
    for b in traced:
        gap = np.linalg.norm(b.points[1] - b.points[0], axis=1)
        assert np.allclose(gap, 12.0)
    model = cad.system_model(s, fields=[0.0, s.max_field], n_rays=3, ray_start=12.0,
                             mechanics=cad.Mechanics(margin=1.5, bevel=0.3))
    assert len(model.lenses) == 6
