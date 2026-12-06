#!/usr/bin/env python

"""Test the composable merit function quantities of `merit`: their values
against direct computations, their composition, the operands and
constraints made from them, their Jacobians against differences of
complete traces, and their use in `DampedLeastSquares`."""

import numpy as np
import pytest

from pyoptics import lens_optimization as lo
from pyoptics import merit as mf
from pyoptics import phone_lens as pl
from pyoptics import raytrace as rt

F_LINE, D_LINE, C_LINE = 486.1327e-6, 587.5618e-6, 656.2725e-6
CROWN, FLINT = (1.5168, 64.17), (1.62005, 36.43)


def doublet(object_distance=np.inf, f=100.0):
    """Cemented doublet from the thin lens achromat condition, a weak
    asphere on the front."""

    (n1, V1), (n2, V2) = CROWN, FLINT
    p1, p2 = V1/(V1 - V2)/f, -V2/(V1 - V2)/f
    c1 = p1/(n1 - 1)/2
    c3 = -c1 - p2/(n2 - 1)
    S = [rt.Surface(1/c1, 5.0, material=CROWN, semi_diameter=11.0, aspheric=(1e-7,)),
         rt.Surface(-1/c1, 2.5, material=FLINT, semi_diameter=11.0),
         rt.Surface(1/c3, 95.0, n_after=1.0, semi_diameter=11.0)]
    if np.isinf(object_distance):
        s = rt.System(S, 0, D_LINE, field_angle=np.deg2rad(5.0), entrance_pupil_radius=10.0)
    else:
        s = rt.System(S, 0, D_LINE, object_distance=object_distance, object_height=5.0,
                      entrance_pupil_radius=10.0)

    return s.at_paraxial_focus()


def doublet_variables(system):
    return lo.curvatures(system) + [lo.Thickness(0), lo.Thickness(1), lo.Aspheric(0, 4, 10.0)]


def chief(system, fraction):
    rays = system.rays(fraction*system.max_field, 0.0, 0.0)
    I, D = system._image_hits(system.trace(rays, clip=False))

    return I[0], D[0]


# --- values ---------------------------------------------------------------------

def test_first_order_and_length_quantities():
    s = doublet(300.0)
    p = s.paraxial()
    assert np.isclose(mf.efl()(s)[0], p.efl)
    assert np.isclose(mf.paraxial("magnification")(s)[0], p.magnification)
    assert np.isclose(mf.object_distance()(s)[0], 300.0)
    t = [x.thickness for x in s.surfaces]
    assert np.isclose(mf.total_length()(s)[0], sum(t))
    assert np.allclose(mf.vertex_z()(s), np.concatenate([[0.0], np.cumsum(t)]))
    assert np.allclose(mf.vertex_z([0, 3], from_object=True)(s), [300.0, 300.0 + sum(t)])
    # the length from the object to the image, composed
    track = mf.object_distance() + mf.total_length()
    assert np.isclose(track(s)[0], 300.0 + sum(t))
    assert np.allclose(mf.center_thickness([0, 1])(s), [5.0, 2.5])
    assert np.allclose(mf.edge_thickness([0, 1])(s),
                       [lo.edge_thickness(0)(s), lo.edge_thickness(1)(s)])
    assert np.isclose(mf.edge_thickness(0, height=8.0)(s)[0],
                      5.0 + s.surfaces[1].sag(np.array([64.0]))[0]
                      - s.surfaces[0].sag(np.array([64.0]))[0])
    # on axis the real NA is that of the marginal ray
    I, D = s._image_hits(s.trace(s.rays(0.0, 0.0, 1.0), clip=False))
    assert np.isclose(mf.real_na()(s)[0], np.hypot(D[0, 0], D[0, 1]), rtol=1e-6)


def test_min_thickness_and_stop_air_space():
    s = doublet()
    rims = mf.clear_apertures(s)
    assert np.all(rims[:3] > 9.9) and np.all(rims[:3] < 11.5)
    # a biconvex crown: thinnest at the rim, as the edge thickness there
    r = max(rims[0], rims[1])
    same = rims.copy()
    same[:2] = r
    assert np.isclose(mf.min_thickness([0], same)(s)[0], lo.edge_thickness(0, height=r)(s),
                      rtol=1e-9)
    # the default rims are the clear apertures in every evaluation
    assert np.isclose(mf.min_thickness([0])(s)[0], mf.min_thickness([0], rims)(s)[0])
    # the flange beyond the smaller rim of one surface
    rims_flange = rims.copy()
    rims_flange[1] = 0.5*rims[0]
    r2 = np.array([rims_flange[1]**2, rims[0]**2])
    expected = 5.0 + s.surfaces[1].sag(r2[:1])[0] - s.surfaces[0].sag(r2[1:])[0]
    assert np.isclose(mf.min_thickness([0], rims_flange, n=200)(s)[0], expected, rtol=1e-6)
    # stop in an air space of 4 + 6 mm between two singlets
    S = [rt.Surface(50.0, 4.0, material=CROWN), rt.Surface(-50.0, 4.0, n_after=1.0),
         rt.Surface(np.inf, 6.0, n_after=1.0, semi_diameter=5.0),
         rt.Surface(50.0, 4.0, material=CROWN), rt.Surface(-50.0, 40.0, n_after=1.0)]
    s2 = rt.System(S, 2, D_LINE, entrance_pupil_radius=5.0)
    assert np.isclose(mf.stop_air_space()(s2)[0], 10.0)


@pytest.mark.parametrize("aim", [False, True])
def test_chief_ray_quantities(aim):
    s = doublet(300.0)
    s.surfaces[1].thickness = 4.0
    s.stop_index = 1
    s = s.at_paraxial_focus()
    fields = (0.5, 1.0)
    h = mf.chief_ray_height(fields, aim)(s)
    slope = mf.chief_ray_slope(fields, aim)(s)
    cra = mf.chief_ray_angle(fields, aim)(s)
    assert np.allclose(h, lo.distortion(0.0, fields, 1.0, aim)(s))
    assert np.allclose(slope, lo.image_telecentricity(fields, 1.0, aim)(s))
    assert np.allclose(np.tan(np.radians(cra)), np.abs(slope))
    assert np.allclose(mf.chief_ray_angle(fields, aim, degrees=False)(s), np.radians(cra))
    if not aim:
        for k, fr in enumerate(fields):
            I, D = chief(s, fr)
            assert np.isclose(h[k], I[1])
            assert np.isclose(cra[k], np.degrees(np.arctan2(np.hypot(D[0], D[1]), D[2])))
    # finite object: distortion against the paraxial magnification
    m = s.paraxial().magnification
    d = mf.distortion(fields, aim=aim)(s)
    assert np.allclose(d, h/(m*np.array(fields)*s.max_field) - 1)
    assert np.allclose(mf.distortion(fields, magnification=2*m, aim=aim)(s),
                       h/(2*m*np.array(fields)*s.max_field) - 1)


def test_distortion_against_projection_laws():
    s = doublet()
    fields = (0.5, 1.0)
    th = np.array(fields)*s.max_field
    h = mf.chief_ray_height(fields)(s)
    f = s.paraxial().efl
    assert np.allclose(mf.distortion(fields)(s), h/(f*np.tan(th)) - 1)
    assert np.allclose(mf.distortion(fields, "equidistant", efl=90.0)(s), h/(90.0*th) - 1)
    # the phone lens function is the same rectilinear distortion
    assert np.allclose(pl.distortion(fields)(s), mf.distortion(fields)(s))
    with pytest.raises(ValueError):
        mf.distortion(fields, "no such law")


def test_colour_quantities():
    s = doublet()
    zF = s.with_wavelength(F_LINE).paraxial().image_distance
    zC = s.with_wavelength(C_LINE).paraxial().image_distance
    shift = mf.focal_shift(F_LINE, C_LINE)
    assert np.isclose(shift(s)[0], zF - zC)
    assert np.isclose(shift(s)[0], lo.focal_shift(F_LINE, C_LINE, tolerance=1.0)(s)[0])
    fields = (0.5, 1.0)
    lc = mf.lateral_colour(fields, (F_LINE, C_LINE))(s)
    for k, fr in enumerate(fields):
        hF = chief(s.with_wavelength(F_LINE), fr)[0][1]
        hC = chief(s.with_wavelength(C_LINE), fr)[0][1]
        assert np.isclose(lc[k], hF - hC, atol=1e-12)
    assert np.allclose(pl.lateral_colour(fields, (F_LINE, C_LINE), tolerance=1e-3)(s), lc/1e-3)
    c = s.chromatic_seidel(C_LINE - F_LINE)
    assert np.isclose(mf.chromatic("axial", C_LINE - F_LINE)(s)[0], c.axial)
    assert np.isclose(mf.chromatic("lateral", C_LINE - F_LINE)(s)[0], c.lateral)
    sd = s.seidel()
    assert np.isclose(mf.seidel("W040")(s)[0], sd.W040)
    assert np.isclose(mf.seidel("SI", surfaces=[0])(s)[0], sd.S[0, 0])
    assert np.isclose(mf.seidel("SI", surfaces=0)(s)[0], sd.S[0, 0])     # one index, as elsewhere


def test_coefficient_norm():
    s = doublet()
    s.surfaces[0].aspheric = (1e-7, 3e-9, 4e-11)
    assert np.isclose(mf.coefficient_norm(0, start=1, attribute="aspheric")(s)[0],
                      np.hypot(3e-9, 4e-11))


# --- composition, operands and constraints ------------------------------------

def test_composition():
    s = doublet()
    a = mf.center_thickness([0, 1])
    b = mf.edge_thickness([0, 1])
    va, vb = a(s), b(s)
    assert np.allclose((a - b)(s), va - vb)
    assert np.allclose((a + 1.0)(s), va + 1.0)
    assert np.allclose((1.0 - a)(s), 1.0 - va)
    assert np.allclose((2*a/b)(s), 2*va/vb)
    assert np.allclose((3.0/a)(s), 3.0/va)
    assert np.allclose((-a)(s), -va)
    assert np.allclose(abs(b - a)(s), np.abs(vb - va))
    assert np.allclose(a[1](s), va[1:])
    assert np.isclose(a.max()(s)[0], va.max())
    assert np.isclose(a.min()(s)[0], va.min())
    assert np.isclose(a.sum()(s)[0], va.sum())
    assert np.isclose(a.mean()(s)[0], va.mean())
    assert np.isclose(a.rms()(s)[0], np.sqrt(np.mean(va**2)))
    assert (a - b).paraxial and hasattr(a - b, "linearize")
    assert a.named("centres").name == "centres"
    with pytest.raises(TypeError):
        a + "x"


def test_operands_and_constraints():
    s = doublet()
    q = mf.center_thickness([0, 1])
    op = q.target([4.0, 3.0], tolerance=0.5)
    assert np.allclose(op(s), [(5.0 - 4.0)/0.5, (2.5 - 3.0)/0.5])
    assert op.quantity is q and hasattr(op, "linearize")
    c = q.at_least(3.0, tolerance=0.1)
    assert isinstance(c, lo.Constraint) and c.lower == 3.0 and c.upper is None
    assert np.allclose(c(s), [0.0, (2.5 - 3.0)/0.1])
    assert np.allclose(q.at_most(4.0, tolerance=0.1)(s), [(5.0 - 4.0)/0.1, 0.0])
    assert q.equal(5.0).equality
    assert np.allclose(q.between(2.0, 6.0)(s), 0.0)
    joined = mf.stack(op, mf.efl().target(100.0, 1e-3))
    assert np.allclose(joined(s), np.concatenate([op(s), [(s.paraxial().efl - 100.0)/1e-3]]))
    assert hasattr(joined, "linearize")
    # a quantity without a Jacobian gives operands without one
    assert not hasattr(mf.real_na().target(0.1), "linearize")


# --- Jacobians ------------------------------------------------------------------

@pytest.mark.parametrize("aim", [False, True])
def test_jacobians_of_ray_quantities(aim):
    def errors(J, Jfd):
        return np.max(np.abs(J - Jfd))/np.max(np.abs(Jfd))

    s = doublet(300.0)
    s.surfaces[1].thickness = 4.0
    s.stop_index = 1
    s = s.at_paraxial_focus()
    fields = (0.5, 1.0)
    quantities = [mf.chief_ray_height(fields, aim), mf.chief_ray_slope(fields, aim),
                  mf.object_chief_ray_slope(fields, aim), mf.chief_ray_angle(fields, aim),
                  mf.distortion(fields, aim=aim), mf.lateral_colour(fields, (F_LINE, C_LINE), aim),
                  mf.chief_ray_angle(fields, aim).max() - 0.5*mf.chief_ray_slope(fields, aim).rms()]
    dls = lo.DampedLeastSquares(s, doublet_variables(s), [q.target() for q in quantities],
                                solves=[lo.solve_paraxial_focus()])
    lin = dls.linearization()
    for q in quantities:
        v, J = q.linearize(lin)
        assert np.allclose(v, q(dls.system), rtol=1e-8, atol=1e-10), q
        assert errors(J, lin.finite_difference(q)) < 1e-5, q


def test_jacobians_of_paraxial_quantities():
    from pyoptics.ray_derivatives import Linearization

    s = doublet()
    quantities = [mf.efl(), mf.focal_shift(F_LINE, C_LINE), mf.edge_thickness([0, 1]),
                  mf.focal_shift(D_LINE, F_LINE)/mf.efl(), mf.seidel("W131"),
                  mf.chromatic("lateral", C_LINE - F_LINE), mf.total_length() - mf.vertex_z(2)]
    dls = lo.DampedLeastSquares(s, doublet_variables(s), [q.target() for q in quantities],
                                solves=[lo.solve_paraxial_focus()])
    lin = dls.linearization()
    lin_small = Linearization(dls.system_at, dls.x, 1e-5*dls._scale, fd_steps=1e-5*dls._scale)
    for q in quantities:
        v, J = q.linearize(lin)
        assert np.allclose(v, q(dls.system))
        Jfd = lin_small.finite_difference(q)
        assert np.max(np.abs(J - Jfd)) <= 1e-6*max(np.max(np.abs(Jfd)), 1e-12), q


# --- optimization -----------------------------------------------------------------

@pytest.mark.parametrize("jac", ["2-point", "analytic"])
def test_achromat_with_quantity_constraints(jac):
    s = doublet()
    cons = [mf.efl().equal(100.0, name="efl"),
            mf.focal_shift(F_LINE, C_LINE).equal(0.0, tolerance=1e-4, name="F - C"),
            mf.edge_thickness(0).at_least(1.5, tolerance=0.01)]
    opt = lo.DampedLeastSquares(s, lo.curvatures(s), [mf.seidel("W040").target(0.0, 0.01)], cons,
                                solves=[lo.solve_paraxial_focus()], jac=jac)
    result = opt.run()
    assert result.success
    r = result.system
    assert np.isclose(r.paraxial().efl, 100.0, atol=1e-6)
    assert abs(mf.focal_shift(F_LINE, C_LINE)(r)[0]) < 1e-7
    assert abs(r.seidel().W040) < 1e-5
    assert mf.edge_thickness(0)(r)[0] > 1.5 - 1e-4


def test_chief_ray_angle_limit_in_an_optimization():
    # a limit on the CRA of a lens with the stop in front: the optimizer bends the lens
    s = doublet()
    cra = mf.chief_ray_angle((1.0,))
    start = cra(s)[0]
    limit = start - 0.5
    opt = lo.DampedLeastSquares(s, lo.curvatures(s) + [lo.Thickness(0), lo.Thickness(1)],
                                [mf.seidel("W040").target(0.0, 0.1)],
                                [mf.efl().equal(100.0), cra.at_most(limit, tolerance=0.01)],
                                jac="analytic")
    r = opt.run(max_iterations=30).system
    assert cra(r)[0] <= limit + 1e-3
    assert np.isclose(r.paraxial().efl, 100.0, atol=1e-5)


def test_ray_quantities_at_surfaces_and_on_the_axis():
    s = doublet()
    p = s.paraxial()
    assert np.allclose(mf.paraxial_ray()(s), p.marginal[:, 0])
    assert np.allclose(mf.paraxial_ray("chief", "slope", [1, 2])(s), p.chief[[1, 2], 1])
    with pytest.raises(ValueError):
        mf.paraxial_ray("skew")
    # on axis the steepest ray on the first surface (a sphere here) is the marginal ray: sin i = h/R
    s.surfaces[0].aspheric = ()
    R0 = s.surfaces[0].R
    aoi = mf.angle_of_incidence(0, fields=(0.0,))(s)[0]
    assert np.isclose(aoi, np.degrees(np.arcsin(10.0/R0)), rtol=1e-9)
    assert np.all(mf.angle_of_incidence(fields=(0.0, 1.0))(s) >= mf.angle_of_incidence(fields=(0.0,))(s))
    sc = s.sine_condition(py=(0.7, 1.0), clip=False)
    la = mf.longitudinal_aberration((0.7, 1.0))(s)
    assert np.allclose(la, sc.axis_crossing - (s.vertex_z[-1] + p.image_distance))
    # the image plane in the paraxial focus: the longitudinal aberration is the axis crossing
    assert np.allclose(la, sc.axis_crossing - s.image_z)
    assert np.allclose(mf.sine_condition_offence((0.7, 1.0))(s), sc.osc)
    assert np.isclose(mf.third_order()(s)[0], s.third_order().petzval_sum)


# --- real rays on any surface, manufacturability, tolerance sensitivity ----------------

def test_real_ray_data_on_any_surface():
    s = doublet()
    s.surfaces[0].aspheric = ()
    b = s.trace_pupil(s.max_field, np.array([0.0, 0.3]), np.array([1.0, -0.5]), clip=False)
    for k, i in enumerate((1, 3)):  # a lens surface and the image plane
        P = np.reshape(b.points[i + 1], (-1, 3))
        y = mf.real_ray(i, "y", px=[0.0, 0.3], py=[1.0, -0.5])(s)
        r = mf.real_ray(i, "r", px=[0.0, 0.3], py=[1.0, -0.5])(s)
        assert np.allclose(y, P[:, 1]) and np.allclose(r, np.hypot(P[:, 0], P[:, 1]))
    d = np.reshape(b.directions[2], (-1, 3))
    d = d/np.linalg.norm(d, axis=1)[:, None]
    assert np.allclose(mf.real_ray(1, "m", px=[0.0, 0.3], py=[1.0, -0.5])(s), d[:, 1])
    assert np.allclose(mf.real_ray(1, "angle", px=[0.0, 0.3], py=[1.0, -0.5])(s),
                       np.degrees(np.arctan2(np.hypot(d[:, 0], d[:, 1]), d[:, 2])))
    # the marginal ray on axis meets the spherical front at sin i = h/R
    inc = mf.real_ray(0, "incidence", fields=(0.0,))(s)[0]
    assert np.isclose(inc, np.degrees(np.arcsin(10.0/s.surfaces[0].R)))
    with pytest.raises(ValueError):
        mf.real_ray(0, "w")
    # analytic Jacobians of the coordinates
    quantities = [mf.real_ray(1, "y", fields=(0.5, 1.0)), mf.real_ray(2, "r", px=[0.0, 0.5], py=[1.0, 0.5]),
                  mf.real_ray(1, "z")]
    dls = lo.DampedLeastSquares(s, doublet_variables(s), [q.target() for q in quantities],
                                solves=[lo.solve_paraxial_focus()])
    lin = dls.linearization()
    for q in quantities:
        v, J = q.linearize(lin)
        assert np.allclose(v, q(dls.system))
        Jfd = lin.finite_difference(q)
        assert np.max(np.abs(J - Jfd)) < 1e-5*np.max(np.abs(Jfd)), q


def test_asphere_manufacturability():
    s = doublet()
    s.surfaces[0].aspheric = ()
    # a sphere departs from itself nowhere; its steepest normal is at the rim
    assert np.allclose(mf.asphere_departure([0, 1])(s), 0.0, atol=1e-12)
    assert np.allclose(mf.asphere_slope([0, 1])(s), 0.0, atol=1e-9)
    R, rim = s.surfaces[0].R, s.surfaces[0].semi_diameter
    assert np.isclose(mf.surface_slope(0)(s)[0], np.degrees(np.arcsin(rim/R)), rtol=1e-9)
    # an aspheric term: departure from the sphere through vertex and rim
    s.surfaces[0].aspheric = (2e-6,)
    r = np.linspace(0, rim, 2001)
    z = s.surfaces[0].sag(r**2)
    c = 2*z[-1]/(rim**2 + z[-1]**2)
    dep = z - c*r**2/(1 + np.sqrt(1 - (c*r)**2))
    assert np.isclose(mf.asphere_departure(0, n=2001)(s)[0], np.ptp(dep), rtol=1e-6)
    assert np.isclose(mf.asphere_slope(0, n=2001)(s)[0], np.max(np.abs(np.gradient(dep, r, edge_order=2))), rtol=1e-3)
    assert mf.asphere_departure(0, rims=5.0)(s)[0] < mf.asphere_departure(0)(s)[0]
    assert np.isclose(mf.diameter_to_thickness(0)(s)[0], 2*max(rim, s.surfaces[1].semi_diameter)/5.0)
    assert np.isclose(mf.diameter_to_thickness(1, rims=4.0)(s)[0], 8.0/2.5)
    # as a constraint in an optimization (paraxial: central difference Jacobian)
    assert hasattr(mf.asphere_departure(0), "linearize")


def test_tolerance_sensitivity_and_as_built():
    from pyoptics import tolerancing as tl

    s = doublet()
    tols = tl.element_tolerances(s, fringes=3, thickness=0.05, index=1e-3, decenter=0.02)
    perf = tl.SpotErrors(fields=(0.0, 1.0, -1.0), rings=(0.5, 1.0), spokes=8)
    comp = [lo.Thickness(2)]
    total = mf.tolerance_sensitivity(tols, perf, comp)(s)[0]
    parts = mf.tolerance_sensitivity(tols, perf, comp, per_tolerance=True)(s)
    built = mf.as_built(tols, perf, comp)(s)[0]
    assert len(parts) == len(tols) and np.isclose(np.sqrt(np.sum(parts**2)), total)
    # the linear model of tolerancing: the same mean square, and its Monte Carlo agrees
    lm = tl.ToleranceAnalysis(s, tols, perf, comp).linear_model(0.5)
    assert np.isclose(built**2, lm.mean_square())
    mc = lm.monte_carlo(20000, seed=3)
    assert np.isclose(np.sqrt(np.mean(mc.rms**2)), built, rtol=0.02)
    nominal = np.sqrt(lm.a @ lm.a/3)
    assert np.isclose(built**2, nominal**2 + total**2) and total > 0


def test_cached_traces_follow_changes_of_the_system():
    # real_ray(), angle_of_incidence() and the tolerance operands cache their
    # traces on the system; a change in place must not return stale values
    s = doublet()
    y = mf.real_ray(2, "y", fields=(0.5, 1.0))
    aoi = mf.angle_of_incidence(fields=(0.0, 1.0))
    y0, a0 = y(s), aoi(s)
    s.surfaces[0].thickness += 0.5
    fresh = s.copy()
    fresh.__dict__.pop("_operand_cache", None)
    assert not np.allclose(y(s), y0)
    assert np.allclose(y(s), y(fresh)) and np.allclose(aoi(s), aoi(fresh))
    assert not np.allclose(aoi(s), a0)
    # all fields in one trace give the field by field values
    b = s.trace_pupil(s.max_field, 0.0, 1.0, clip=False)
    assert np.isclose(y(s)[1], np.reshape(b.points[3], (-1, 3))[0, 1])
