#!/usr/bin/env python

"""Test the y-ybar (Delano) diagram against paraxial ray traces, thin and
thick lens formulas and the cardinal points of abcd.
"""

import numpy as np
import pytest

from pyoptics import abcd
from pyoptics import raytrace as rt
from pyoptics.delano import DelanoDiagram, principal_planes, thick_lens_curvatures, thicken


WL = 248.3e-6  # mm


def relay():
    """Double telecentric 4x reduction relay of three thin lenses."""

    h, m, NA = 40.0, -0.25, 0.7
    yb = [h, h, 0.3*h, m*h, m*h]
    y = [0.0, 20.0, 60.0, 15.0, 0.0]

    return DelanoDiagram(yb, y, -NA*abs(m)*h).with_length(1000.0)


def test_singlet_spacings_and_power():
    # thin lens f = 100 imaging from 150 mm to 300 mm, stop 50 mm behind it
    f, s, s1, a = 100.0, 150.0, 300.0, 50.0
    system = rt.System([rt.IdealLens(f, a), rt.Surface(np.inf, s1 - a, semi_diameter=5.0)], 1,
                       0.55e-3, object_distance=s, object_height=2.0)
    d = DelanoDiagram.from_system(system)
    assert np.allclose(d.thickness, [s, a, s1 - a])
    assert np.isclose(d.power[0], 1/f)
    assert np.isclose(d.power[1], 0.0, atol=1e-15)
    assert np.isclose(d.magnification, -s1/s)
    assert np.allclose(d.pupils().stop, [s + a])
    cp = d.cardinal_points()
    assert np.isclose(cp.efl, f)
    assert np.allclose([cp.front_principal, cp.rear_principal], [s, s])
    assert np.allclose([cp.front_focal, cp.rear_focal], [s - f, s + f])


def test_caldwell_diagram_matches_paraxial_trace():
    system = rt.caldwell_krf_lens()
    p = system.paraxial()
    d = DelanoDiagram.from_system(system)
    n_s = system.n*system.sigma
    powers = [s.paraxial_power(n_s[i], n_s[i + 1]) for i, s in enumerate(system.surfaces)]
    assert np.allclose(d.power, powers, rtol=0, atol=1e-13)
    assert np.allclose(d.thickness[1:-1], [s.thickness for s in system.surfaces[:-1]])
    assert np.isclose(d.thickness[0], system.object_distance)
    assert np.isclose(d.thickness[-1], p.image_distance)
    assert np.isclose(d.magnification, p.magnification)
    assert np.isclose(d.NA[1], p.na)
    assert np.isclose(d.NA[0], p.na*abs(p.magnification), rtol=1e-4)
    assert np.isclose(d.H, p.lagrange)
    cp = d.cardinal_points()
    assert np.isclose(cp.efl, p.efl)
    z1 = system.object_distance  # first vertex in the diagram's z
    assert np.isclose(cp.front_principal - z1, p.cardinal_points.H)
    assert np.isclose(cp.front_focal - z1, p.cardinal_points.F)
    pupils = d.pupils()
    assert np.isclose(pupils.entrance - z1, p.ep_z)
    assert np.isclose(pupils.exit - z1, p.xp_z)
    z_stop = z1 + system.vertex_z[system.stop_index]
    assert np.any(np.isclose(pupils.stop, z_stop, atol=1e-6))


def test_cardinal_points_match_abcd():
    # telephoto pair in air
    d_ = DelanoDiagram.from_system(rt.System([rt.IdealLens(80.0, 40.0, semi_diameter=10.0),
                                             rt.IdealLens(-50.0, 60.0)], 0, 0.55e-3,
                                            field_angle=0.01))
    M = abcd.compose(abcd.thin_lens(80.0), abcd.free_space(40.0), abcd.thin_lens(-50.0))
    cp = abcd.cardinal_points(M, 40.0)
    c = d_.cardinal_points()
    assert np.isclose(c.efl, cp.f_prime)
    z1 = d_.z[1]  # first vertex (the first point lies in object space)
    assert d_.labels[0] == "object space"
    assert np.isclose(c.rear_principal - z1, cp.H_prime)
    assert np.isclose(c.front_principal - z1, cp.H)
    assert np.isclose(c.rear_focal - z1, cp.F_prime)


def test_conjugate_on_line_through_origin():
    d = relay()
    # the image of the object point on the last space is the image point
    z, mag = d.conjugate(len(d) - 2, 0)
    assert np.isclose(z, d.length)
    assert np.isclose(mag, d.magnification)


def test_thin_lens_system_from_diagram():
    d = relay()
    assert np.isclose(d.length, 1000.0)
    assert np.allclose(d.NA, [0.175, 0.7])
    system = d.to_system(WL)
    p = system.paraxial()
    assert np.isclose(p.magnification, -0.25)
    assert np.isclose(p.na, 0.7)
    assert np.isclose(system.object_distance + system.image_z, 1000.0)
    assert abs(p.ep_z) > 1e12 and abs(p.xp_z) > 1e12  # telecentric on both sides
    # round trip: the lens points of the system's diagram are those drawn
    back = DelanoDiagram.from_system(system)
    lenses = [i for i, s in enumerate(system.surfaces) if isinstance(s, rt.IdealLens)]
    assert np.allclose(back.points[[0] + [i + 1 for i in lenses] + [-1]], d.points)
    assert np.allclose(back.power[lenses], d.power)


def test_with_length_keeps_invariants():
    d = relay()
    d2 = d.with_length(500.0)
    assert np.isclose(d2.length, 500.0)
    assert np.allclose(d2.NA, d.NA)
    assert np.isclose(d2.magnification, d.magnification)
    assert np.allclose(d2.power, 2*d.power)


def test_negative_space_raises():
    d = DelanoDiagram([10.0, 10.0, 12.0, -2.5, -2.5], [0.0, 5.0, 4.0, 3.0, 0.0], -1.75)
    assert np.any(d.tau < 0)
    with pytest.raises(ValueError):
        d.to_system(WL)


@pytest.mark.parametrize("shape", [-2.0, -1.0, 0.0, 0.7, 3.0])
def test_thick_lens_curvatures(shape):
    n, t, phi = 1.5, 12.0, 1/150.0
    c1, c2 = thick_lens_curvatures(phi, n, t, shape)
    assert np.isclose((c1 + c2)/(c1 - c2), shape)
    M = abcd.thick_lens(1/c1 if c1 else np.inf, 1/c2 if c2 else np.inf, t, n)
    assert np.isclose(-M[1, 0], phi)
    phi_, delta, delta_prime = principal_planes(c1, c2, n, t)
    assert np.isclose(phi_, phi)
    cp = abcd.cardinal_points(M, t)
    assert np.isclose(cp.H, delta)
    assert np.isclose(cp.H_prime - t, delta_prime)


def test_thicken_keeps_first_order_properties():
    d = relay()
    for length in (None, 1000.0):
        system = thicken(d, WL, rt.fused_silica, [20.0, 30.0, 25.0], [0.5, -0.3, 1.2],
                         length=length)
        p = system.paraxial()
        assert np.isclose(p.magnification, -0.25)
        assert np.isclose(p.na, 0.7)
        assert abs(p.ep_z) > 1e12 and abs(p.xp_z) > 1e12
        assert all(s.thickness > 0 for s in system.surfaces)
        total = system.object_distance + system.image_z
        if length is None:
            # the lengths grow by the distances between the principal planes
            assert total > 1000.0
        else:
            assert np.isclose(total, 1000.0)
    # the paraxial rays in the air spaces are those of the diagram: the
    # thick system's diagram goes through the thin lens points' lines, e.g.
    # the object space and image space edges are the same
    back = DelanoDiagram.from_system(thicken(d, WL, rt.fused_silica, 20.0, 0.0))
    assert np.allclose(back.slopes[[0, -1]], d.slopes[[0, -1]])
    assert np.isclose(back.H, d.H)


@pytest.mark.parametrize("start, aspheres, n_elements, rms_edge, tele_object, min_glass",
                         [("delano", 10, 20, 0.08, 1.5e-3, 9.99), ("caldwell", 10, 21, 0.06, 1e-3, 9.99),
                          ("delano", 5, 20, 0.7, 6e-3, 9.0), ("caldwell", 5, 21, 0.3, 4e-3, 9.0)])
def test_delano_krf_lens_meets_the_specification(start, aspheres, n_elements, rms_edge, tele_object,
                                                 min_glass):
    system = rt.delano_krf_lens(start=start, aspheres=aspheres)
    system.ray_aiming = True
    p = system.paraxial()
    assert np.isclose(p.magnification, -0.25, atol=2e-4)
    assert np.isclose(system.object_distance + system.image_z, 1000.0)
    assert len(system.elements()) == n_elements
    glass = [i for i in range(len(system.surfaces)) if system.n[i + 1] > 1.2]
    assert min(system.surfaces[i].thickness for i in glass) > min_glass
    assert sum(1 for s in system.surfaces if any(s.aspheric)) == aspheres
    # the real NA on axis (not the paraxial one) is 0.7
    b = system.trace(system.rays(0.0, np.array([0.0, 0.0]), np.array([0.0, 1.0])), clip=False)
    D = system._image_hits(b)[1]
    assert np.isclose(np.linalg.norm(np.cross(D[1], D[0])), 0.7, atol=5e-3)
    # the clear apertures pass the full beam of the full field
    px, py = np.meshgrid(np.linspace(-1, 1, 15), np.linspace(-1, 1, 15))
    inside = px**2 + py**2 <= 1
    for f in (0.0, 1.0, -1.0):
        P = system.trace(system.rays(f*system.max_field, px[inside], py[inside])).points[-1]
        assert np.all(np.isfinite(P))
    # telecentric on both sides: slopes of the real chief ray at the edge of
    # the field, aimed at the centre of the stop
    rays = system.rays(system.max_field, 0.0, 0.0)
    d = np.reshape(rays.directions, (-1, 3))[0]
    I, D = system._image_hits(system.trace(rays, clip=False))
    assert abs(d[1]/d[2]) < tele_object
    assert abs(D[0, 1]/D[0, 2]) < 1.5e-3
    assert abs(I[0, 1] + 0.25*system.max_field) < 3e-5
    assert system.rms_opd(field=system.max_field, N=16) < rms_edge


def test_delano_krf_lens_design_is_checked():
    with pytest.raises(ValueError):
        rt.delano_krf_lens(start="sketch")
    with pytest.raises(ValueError):
        rt.delano_krf_lens(aspheres=7)


def two_mirrors():
    """Concave primary and convex secondary (a Cassegrain-like relay to a
    finite image) from a finite object, stop on the primary."""

    s = [rt.Surface(R=-400.0, thickness=-150.0, mirror=True, semi_diameter=20.0, label="M1"),
         rt.Surface(R=-250.0, thickness=300.0, mirror=True, label="M2")]
    system = rt.System(s, 0, 13.5e-6, object_distance=900.0, object_height=50.0)

    return system.at_paraxial_focus()


def test_surface_petzval_sum_of_mirrors():
    system = two_mirrors()
    d = DelanoDiagram.from_system(system)
    c = [1/s.R for s in system.surfaces]
    # in air: 2 (c1 - c2)
    assert np.isclose(d.surface_petzval_sum(), 2*(c[0] - c[1]))
    # and the Seidel field curvature sum S_IV = H**2 P
    assert np.isclose(system.seidel().total[3], d.H**2*d.surface_petzval_sum(), rtol=1e-6)
    # for lenses, the thin lens sum with n = 1 agrees in sign with the surfaces
    lens = rt.caldwell_krf_lens()
    dl = DelanoDiagram.from_system(lens)
    assert np.isclose(lens.seidel().total[3], dl.H**2*dl.surface_petzval_sum(), rtol=1e-6)


def test_vertex_z_and_clearance_of_a_folded_system():
    system = two_mirrors()
    d = DelanoDiagram.from_system(system)
    z = d.vertex_z
    assert np.allclose(np.diff(z)[1:-1], [s.thickness for s in system.surfaces[:-1]])
    assert np.isclose(z[-1], system.object_distance + system.image_z)
    gap = d.clearance()
    assert gap.shape == (2, 3)
    # the object beam passes the secondary (it crosses its plane), and the
    # field is too small to clear it: the secondary blocks it
    assert np.isfinite(gap[1, 0]) and gap[1, 0] < 0
    # adjacent spaces are never checked
    assert np.isnan(gap[0, 0]) and np.isnan(gap[0, 1]) and np.isnan(gap[1, 2])
    # a larger rim never increases the gap
    assert np.all(np.nan_to_num(d.clearance(rim=5.0) - gap, nan=0.0) <= 1e-12)


def test_achromat_power_and_colour():
    from pyoptics import glasses
    from pyoptics.delano import achromat

    crown, flint = glasses.get("N-BK7"), glasses.get("N-F2")
    wl = glasses.LINES["d"]*1e-6
    g = achromat(1/50.0, crown, flint, wl, (4.0, 2.0), 0.0)
    system = rt.System(g, 0, wl, entrance_pupil_radius=5.0)
    assert np.isclose(system.paraxial().efl, 50.0, rtol=1e-12)
    # thin lens achromatism: the C and F foci nearly coincide (much closer
    # than for a BK7 singlet of the same power, about f/V = 0.78 mm apart)
    focus = {w: system.with_wavelength(glasses.LINES[w]*1e-6).paraxial().image_distance
             for w in "FC"}
    assert abs(focus["F"] - focus["C"]) < 0.1


def test_thicken_achromats_keeps_first_order():
    from pyoptics import glasses
    from pyoptics.delano import thicken_achromats

    h = 0.45
    layout = DelanoDiagram([h, h, -0.15, -9.0], [0, 1.5, 3.0, 0], -0.4*h).with_length(195.0)
    system = thicken_achromats(layout, 546.07e-6, glasses.get("N-LAK9"), glasses.get("N-SF6"),
                               [(2.8, 1.0), (2.5, 1.2)], [-0.5, 0.5], length=195.0, margin=1.3)
    p = system.paraxial()
    assert len(system.surfaces) == 7  # two doublets and the stop
    assert np.isclose(p.magnification, -20.0, rtol=1e-9)
    assert np.isclose(p.na, 0.02, rtol=1e-9)
    assert np.isclose(system.object_distance + system.image_z, 195.0, rtol=1e-9)
    # the stop stays in the rear focal plane of the first doublet: object
    # side telecentric
    assert abs(p.ep_z) > 1e6
