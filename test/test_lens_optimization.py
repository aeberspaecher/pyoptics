#!/usr/bin/env python

"""Test the least squares lens optimizer: the bending of a singlet for
minimum spherical aberration, the solves for length and NA, and the
operands.
"""

import numpy as np

from pyoptics import lens_optimization as lo
from pyoptics import raytrace as rt
from pyoptics.delano import thick_lens_curvatures


WL = 0.55e-3  # mm
N_GLASS = 1.5168


def singlet(shape=0.0, f=100.0, t=4.0, sd=8.0):
    """Singlet in air, object at infinity, stop at the first surface."""

    c1, c2 = thick_lens_curvatures(1/f, N_GLASS, t, shape)
    surfaces = [rt.Surface(1/c1 if c1 else np.inf, t, n_after=N_GLASS, semi_diameter=sd),
                rt.Surface(1/c2 if c2 else np.inf, f, n_after=1.0)]

    return rt.System(surfaces, 0, WL, field_angle=0.0).at_paraxial_focus()


def test_singlet_bending_for_minimum_spherical_aberration():
    system = singlet(-1.0)  # plano-convex the wrong way round
    opt = lo.LensOptimizer(system, [lo.ray_errors(fields=(0.0,), tolerance=1e-4),
                                    lo.paraxial_target("efl", 100.0, 1e-3)],
                           thicknesses=[1], length=None)
    before = opt.cost()
    result = opt.run(max_nfev=200)
    assert result.cost < 0.05*before
    S = result.system.surfaces
    shape = (S[0].c + S[1].c)/(S[0].c - S[1].c)
    # thin lens theory, object at infinity: X = 2 (n**2 - 1)/(n + 2) = 0.74
    # for minimum spherical aberration (the spot also balances it with defocus)
    assert 0.5 < shape < 1.0
    assert np.isclose(result.system.paraxial().efl, 100.0, rtol=1e-4)


def test_length_and_object_na_are_kept():
    surfaces = [rt.Surface(80.0, 6.0, n_after=N_GLASS), rt.Surface(-80.0, 20.0, n_after=1.0),
                rt.Surface(np.inf, 60.0, semi_diameter=5.0)]
    system = rt.System(surfaces, 2, WL, object_distance=100.0, object_height=2.0)
    opt = lo.LensOptimizer(system, [lo.ray_errors(tolerance=1e-3)], thicknesses=[1],
                           object_distance=True, length=200.0, object_na=0.05)
    result = opt.run(stages=[(0.5, 0.5), (1.0, 1.0)], max_nfev=30)
    s = result.system
    assert np.isclose(s.object_distance + s.image_z, 200.0)
    p = s.paraxial()
    assert np.isclose(p.na*abs(p.magnification), 0.05, rtol=1e-6)
    assert s.max_field == 2.0
    assert len(result.stages) == 2


def test_clearances():
    system = singlet(0.0, t=2.0, sd=8.0)
    assert np.all(lo.clearances(min_edge=1.0)(system) == 0)
    # an equiconvex f = 100 lens of 2 mm has an edge of 1.4 mm at 8.4 mm
    assert np.any(lo.clearances(min_edge=2.0)(system) > 0)


def test_telecentricity_and_distortion_operands():
    # 4f relay of ideal lenses, stop in the common focal plane: telecentric
    # and free of distortion with magnification -1
    f = 50.0
    surfaces = [rt.IdealLens(f, f), rt.Surface(np.inf, f, semi_diameter=5.0),
                rt.IdealLens(f, f)]
    system = rt.System(surfaces, 1, WL, object_distance=f, object_height=3.0)
    assert np.allclose(lo.object_telecentricity()(system), 0)
    assert np.allclose(lo.image_telecentricity()(system), 0, atol=1e-6)
    assert np.allclose(lo.distortion(-1.0)(system), 0, atol=1e-3)
    assert np.all(np.abs(lo.distortion(-0.9)(system)) > 1e3)


def test_aspheres_correct_spherical_aberration():
    # bending alone leaves the spherical aberration of a fast singlet; an
    # r**4 and r**6 asphere on its first surface removes it
    system = singlet(0.7, f=50.0, t=6.0, sd=10.0)
    ops = [lo.ray_errors(fields=(0.0,), tolerance=1e-4)]
    bent = lo.LensOptimizer(system, ops, thicknesses=[1]).run(max_nfev=100)
    opt = lo.LensOptimizer(system, ops, thicknesses=[1], aspheres=[0])
    asph = opt.run(max_nfev=200)
    assert len(opt.x) == 5
    assert asph.cost < 1e-3*bent.cost
    assert asph.system.rms_opd(N=32) < 0.01


def test_real_chief_ray_operands():
    # with aim=True the operands use the chief ray through the centre of the
    # stop, as traced with ray aiming, also when the system does not aim
    system = rt.caldwell_krf_lens()
    system.ray_aiming = False
    fields = (0.5, 1.0)
    tol = 1e-3
    tele_img = lo.image_telecentricity(fields, tol, aim=True)(system)
    tele_obj = lo.object_telecentricity(tol, aim=True, fields=fields)(system)
    dist = lo.distortion(-0.25, fields, 1e-5, aim=True)(system)
    aimed = system.copy()
    aimed.ray_aiming = True
    h = system.max_field
    for k, f in enumerate(fields):
        rays = aimed.rays(f*h, 0.0, 0.0)
        d = np.reshape(rays.directions, (-1, 3))[0]
        I, D = aimed._image_hits(aimed.trace(rays, clip=False))
        assert np.isclose(tele_obj[k], d[1]/d[2]/tol, atol=1e-6)
        assert np.isclose(tele_img[k], D[0, 1]/D[0, 2]/tol, atol=1e-6)
        assert np.isclose(dist[k], (I[0, 1] + 0.25*f*h)/1e-5, atol=1e-3)
    # the paraxially aimed chief ray differs (pupil aberration)
    assert not np.allclose(lo.image_telecentricity(fields, tol)(system), tele_img, atol=0.1)


# --- DampedLeastSquares --------------------------------------------------------

F_LINE, D_LINE, C_LINE = 486.1327e-6, 587.5618e-6, 656.2725e-6


def doublet(crown=(1.5168, 64.17), flint=(1.62005, 36.43), f=100.0):
    """Cemented doublet from the thin lens achromat condition."""

    (n1, V1), (n2, V2) = crown, flint
    p1, p2 = V1/(V1 - V2)/f, -V2/(V1 - V2)/f
    c1 = p1/(n1 - 1)/2
    c2 = -c1
    c3 = c2 - p2/(n2 - 1)
    S = [rt.Surface(1/c1, 5.0, material=crown), rt.Surface(1/c2, 2.5, material=flint),
         rt.Surface(1/c3, 95.0, n_after=1.0)]
    system = rt.System(S, 0, D_LINE, field_angle=np.deg2rad(1.0), entrance_pupil_radius=10.0)

    return system.at_paraxial_focus()


def test_dls_achromat_constraints_hold_exactly():
    system = doublet()
    efl = lo.Constraint(lo.paraxial_value("efl"), 100.0, 100.0, 1e-3, "efl")
    colour = lo.Constraint(lambda s: lo.focal_shift(F_LINE, C_LINE, tolerance=1.0)(s)[0],
                           0.0, 0.0, 1e-4, "F-C")
    opt = lo.DampedLeastSquares(system, lo.curvatures(system), [lo.seidel("W040", 0.0, 0.01)],
                                [efl, colour], solves=[lo.solve_paraxial_focus()])
    result = opt.run()
    assert result.success
    s = result.system
    assert np.isclose(s.paraxial().efl, 100.0, atol=1e-6)
    zF = s.with_wavelength(F_LINE).paraxial().image_distance
    zC = s.with_wavelength(C_LINE).paraxial().image_distance
    assert abs(zF - zC) < 1e-7
    # one free variable left, spherical aberration corrected
    assert abs(s.seidel().W040) < 1e-6
    # the image plane follows the paraxial focus
    assert np.isclose(s.surfaces[-1].thickness, s.paraxial().image_distance)


def test_dls_model_glasses_make_an_aplanatic_doublet():
    system = doublet()
    efl = lo.Constraint(lo.paraxial_value("efl"), 100.0, 100.0, 1e-3, "efl")
    colour = lo.Constraint(lambda s: lo.focal_shift(F_LINE, C_LINE, tolerance=1.0)(s)[0],
                           0.0, 0.0, 1e-4, "F-C")
    ops = [lo.seidel("W040", 0.0, 0.01), lo.seidel("W131", 0.0, 0.01)]
    fixed = lo.DampedLeastSquares(system, lo.curvatures(system), ops, [efl, colour],
                                  solves=[lo.solve_paraxial_focus()]).run()
    opt = lo.DampedLeastSquares(system, lo.curvatures(system) + lo.glass(0) + lo.glass(1), ops,
                                [efl, colour, lo.glass_map_constraint(0),
                                 lo.glass_map_constraint(1)],
                                solves=[lo.solve_paraxial_focus()])
    result = opt.run()
    assert fixed.merit > 100  # coma is left with N-BK7/N-F2
    assert result.merit < 1e-8  # aplanatic with model glasses
    for i in (0, 1):
        assert lo.glass_map_distance(*result.system.surfaces[i].material) <= 1e-6
    chosen = opt.snap_glasses()
    assert set(chosen.values()) <= set(lo.GLASSES)
    assert not any(isinstance(v, (lo.GlassIndex, lo.GlassAbbe)) for v in opt.variables)


def test_dls_reduces_to_gauss_newton_on_a_linear_problem():
    # paraxial power is linear in one curvature: one undamped step solves it
    system = singlet(0.0)
    opt = lo.DampedLeastSquares(system, [lo.Curvature(1)],
                                [lo.paraxial_target("efl", 80.0, 1e-3)], damping=0.0)
    result = opt.run(max_iterations=5)
    assert np.isclose(result.system.paraxial().efl, 80.0, rtol=1e-7)


# --- the damped step: stacked least squares instead of the normal equations ---

class _Numbers:
    """A stand-in for a system: a vector of numbers."""

    def __init__(self, x):
        self.x = np.array(x, float)

    def copy(self):
        return _Numbers(self.x)


class _Entry(lo.Variable):
    def __init__(self, k):
        super().__init__((None, None))
        self.k = k

    def get(self, system):
        return system.x[self.k]

    def set(self, system, value):
        system.x[self.k] = value

    def typical(self, system):
        return 1.0


def _step_with(J, r, damping, A=None, g=None, scale=None):
    """The step of DampedLeastSquares for a given Jacobian (equality
    constraints A dx = -g if given)."""

    n = J.shape[1]
    constraints = []
    if A is not None:
        constraints = [lo.Constraint(lambda s, k=k: 0.0, 0.0, 0.0, 1.0, "c{}".format(k))
                       for k in range(len(A))]
    opt = lo.DampedLeastSquares(_Numbers(np.zeros(n)), [_Entry(k) for k in range(n)],
                                [lambda s: np.zeros(len(r))], constraints)
    if scale is not None:
        opt._scale = np.asarray(scale, float)
    A = np.zeros((0, n)) if A is None else A
    g = np.zeros(len(A)) if g is None else g
    opt.jacobian = lambda system=None: (J, A, r, g)

    return opt.step(damping)


def _normal_equations_step(J, r, damping, A=None, g=None):
    """The textbook step: (J^T J + lambda diag(J^T J)) dx = -J^T r, with
    A dx = -g by Lagrange multipliers (the KKT system, solved directly)."""

    H = J.T @ J
    d = np.diag(H)
    d = np.maximum(d, 1e-9*d.max() + 1e-30)
    H = H + damping*np.diag(d)
    if A is None:
        return np.linalg.solve(H, -J.T @ r)
    m = len(A)
    K = np.block([[H, A.T], [A, np.zeros((m, m))]])

    return np.linalg.solve(K, np.concatenate([-J.T @ r, -g]))[:J.shape[1]]


def _random_jacobian(rng, m, n, condition, column_spread):
    """m x n matrix with singular values from 1 to 1/condition, then
    columns scaled from 1 to column_spread."""

    U = np.linalg.qr(rng.normal(size=(m, n)))[0]
    V = np.linalg.qr(rng.normal(size=(n, n)))[0]
    s = np.logspace(0, -np.log10(condition), n)

    return (U*s) @ V.T*np.logspace(0, np.log10(column_spread), n)


def test_dls_step_unchanged_when_well_conditioned():
    rng = np.random.default_rng(3)
    for damping in (0.0, 1e-3, 1.0, 1e3):
        for constrained in (False, True):
            J = _random_jacobian(rng, 30, 5, 10.0, 100.0)
            r = rng.normal(size=30)
            A = rng.normal(size=(2, 5)) if constrained else None
            g = rng.normal(size=2) if constrained else None
            new = _step_with(J, r, damping, A, g)
            old = _normal_equations_step(J, r, damping, A, g)
            np.testing.assert_allclose(new, old, rtol=1e-10, atol=1e-12*np.abs(old).max())
            if constrained:
                np.testing.assert_allclose(A @ new, -g, atol=1e-12)


def test_dls_step_accurate_when_ill_conditioned():
    # column norms over five decades and nearly dependent columns: cond(J)
    # ~ 1e12, cond(J^T J) ~ 1e24; the normal equations lose everything
    # beyond 16 - 2*7 digits of the equilibrated problem, the stacked
    # least squares solve only 16 - 7
    rng = np.random.default_rng(4)
    err_new, err_old = [], []
    for _ in range(10):
        J = _random_jacobian(rng, 40, 6, 1e7, 1e5)
        x = rng.normal(size=6)/np.linalg.norm(J, axis=0)
        r = -J @ x  # zero residual at x: the Gauss-Newton step is x
        for step, err in ((_step_with(J, r, 0.0), err_new),
                          (_normal_equations_step(J, r, 0.0), err_old)):
            err.append(np.max(np.abs(step - x)/np.abs(x)))
    assert np.median(err_new) < 1e-6
    assert np.median(err_old) > 1e3*np.median(err_new)


def test_dls_step_power_of_two_column_scaling_is_exact():
    # scaling a column of J by 2**p (a variable in other units) changes no
    # bit of the equilibrated problem: the step changes by exactly 2**-p
    # (with damping, as long as the column norms stay above the floor of the
    # damping, 1e-9 of the largest diag(J^T J))
    rng = np.random.default_rng(5)
    J = _random_jacobian(rng, 20, 4, 1e3, 1.0)
    r = rng.normal(size=20)
    A, g = rng.normal(size=(1, 4)), rng.normal(size=1)
    for damping, p in ((0.0, 2.0**np.array([-30, 7, 0, 41])),
                       (1e-2, 2.0**np.array([-6, 7, 0, 3]))):
        for args in ((None, None), (A, g)):
            a = _step_with(J, r, damping, *args)
            b = _step_with(J*p, r, damping, *(None if args[0] is None else args[0]*p, args[1]))
            assert np.array_equal(b*p, a)


def test_dls_step_huge_and_infinite_damping():
    # full relative accuracy for any lambda (the damping rows on top of the
    # stacked matrix), the scaled steepest descent step -J^T r/(lambda
    # diag(J^T J)) in the limit, and no step at all for infinite damping
    rng = np.random.default_rng(6)
    J, r = _random_jacobian(rng, 10, 3, 10.0, 1e4), rng.normal(size=10)
    for damping in (1e8, 1e16, 1e40):
        np.testing.assert_allclose(_step_with(J, r, damping),
                                   _normal_equations_step(J, r, damping), rtol=1e-12)
    dx = _step_with(J, r, 1e200)
    expected = -(J.T @ r)/(1e200*np.sum(J**2, axis=0))
    np.testing.assert_allclose(dx, expected, rtol=1e-12)
    assert np.array_equal(_step_with(J, r, np.inf), np.zeros(3))


def test_jacobian_columns_are_the_sensitivities():
    system = singlet(0.3)
    op = lo.seidel("SI")
    opt = lo.DampedLeastSquares(system, [lo.Curvature(0), lo.AirSpace(1, 1)], [op])
    J = opt.jacobian()[0]
    c = system.surfaces[0].c
    dR = 1/(c + 1e-7) - 1/c
    expected = (op(system.with_radius_change(0, dR)) - op(system))/1e-7
    assert np.isclose(J[0, 0], expected[0], rtol=1e-3)


def test_inequality_constraint_becomes_active():
    system = singlet(0.0, t=6.0)
    opt = lo.DampedLeastSquares(system, [lo.Curvature(0), lo.Curvature(1), lo.Thickness(0)],
                                [lo.paraxial_target("efl", 100.0, 1e-3),
                                 lo.seidel("W040", 0.0, 10.0),
                                 lambda s: np.array([(s.surfaces[0].thickness - 2.0)/1e-3])],
                                [lo.Constraint(lo.edge_thickness(0, height=8.0), lower=2.5,
                                               tolerance=0.01)])
    result = opt.run()
    edge = lo.edge_thickness(0, height=8.0)(result.system)
    # the lens is made thinner until the edge constraint holds it:
    assert np.isclose(edge, 2.5, atol=1e-5)
    assert 2.5 < result.system.surfaces[0].thickness < 4.0
    assert "edge0" in result.multipliers


def test_glass_map_and_catalogue():
    assert lo.glass_map_distance(1.5168, 64.17) < 0
    assert lo.glass_map_distance(1.5, 30.0) > 0  # no low index glass with such dispersion
    assert lo.nearest_glass(1.517, 64.0)[0] == "N-BK7"


def test_spot_and_wavefront_operands():
    system = singlet(0.7)
    spot = lo.spot_rms(fields=(0.0,), tolerance=1.0)(system)[0]
    ref = system.spot_diagram(0.0, N=31).rms
    assert np.isclose(spot, ref, rtol=0.25)
    W = lo.wavefront(fields=(0.0,), tolerance=1.0)(system)
    assert np.isclose(np.max(np.abs(W)), np.max(np.abs(np.nan_to_num(system.opd(0.0).W))),
                      rtol=0.1)
    assert np.allclose(lo.polychromatic_ray_errors([WL], fields=(0.0,), tolerance=1e-4)(system),
                       lo.ray_errors(fields=(0.0,), tolerance=1e-4)(system))


def test_dls_length_and_object_na_solves():
    surfaces = [rt.Surface(80.0, 6.0, n_after=N_GLASS), rt.Surface(-80.0, 20.0, n_after=1.0),
                rt.Surface(np.inf, 60.0, semi_diameter=5.0)]
    system = rt.System(surfaces, 2, WL, object_distance=100.0, object_height=2.0)
    opt = lo.DampedLeastSquares(system, [lo.Curvature(0), lo.Thickness(1), lo.ObjectDistance()],
                                [lo.ray_errors(fields=(0.0, 1.0), tolerance=1e-3)],
                                solves=[lo.solve_length(200.0), lo.solve_object_na(0.05)])
    result = opt.run(max_iterations=10)
    s = result.system
    assert np.isclose(s.object_distance + s.image_z, 200.0)
    p = s.paraxial()
    assert np.isclose(p.na*abs(p.magnification), 0.05, rtol=1e-6)


def test_real_na_solve_and_paraxial_calibration():
    from pyoptics.litho import euv
    # off-axis ring field: the real NA at the slit centre is ~5 % below the paraxial NA
    system = euv.six_mirror_projector()
    field = (0.0, 200.0)
    assert lo.real_na(system, field) < 0.97*system.paraxial().na
    solved = system.copy()
    lo.solve_real_na(0.3, field)(solved)
    assert abs(lo.real_na(solved, field) - 0.3) < 1e-6
    # the calibrated paraxial target gives the same stop
    na_obj = lo.paraxial_na_for_real_na(system, 0.3, field)
    paraxial = system.copy()
    lo.solve_object_na(na_obj)(paraxial)
    assert np.isclose(paraxial.surfaces[paraxial.stop_index].semi_diameter,
                      solved.surfaces[solved.stop_index].semi_diameter, rtol=1e-9)


def test_paraxial_focus_solve_in_front_of_a_cover_glass():
    surfaces = [rt.Surface(50.0, 5.0, n_after=N_GLASS), rt.Surface(-50.0, 30.0, n_after=1.0),
                rt.Surface(np.inf, 0.17, n_after=1.523), rt.Surface(np.inf, 0.0, n_after=1.0)]
    system = rt.System(surfaces, 0, WL, entrance_pupil_radius=5.0)
    lo.solve_paraxial_focus(surface=1)(system)
    assert abs(system.paraxial().image_distance) < 1e-9
    assert system.surfaces[-1].thickness == 0.0
    # the cover glass moves the focus away by t (1 - 1/n)
    plain = rt.System([rt.Surface(50.0, 5.0, n_after=N_GLASS), rt.Surface(-50.0, 0.0, n_after=1.0)],
                      0, WL, entrance_pupil_radius=5.0)
    bfd = plain.paraxial().image_distance
    assert np.isclose(system.surfaces[1].thickness, bfd - 0.17/1.523, atol=1e-6)
    # an offset puts the image plane behind the focus, as for the image distance solve
    lo.solve_paraxial_focus(offset=0.01, surface=1)(system)
    assert np.isclose(system.paraxial().image_distance, -0.01, atol=1e-9)


def test_predicted_gain_ranks_new_variables():
    # an on-axis singlet bent for least spherical aberration: an asphere removes the rest,
    # a variable that repeats the bending gains nothing
    system = singlet(0.7)
    opt = lo.DampedLeastSquares(system, [lo.Curvature(0), lo.Thickness(1)],
                                [lo.ray_errors(fields=(0.0,), tolerance=1e-4)],
                                solves=[lo.solve_curvature_for_efl(1, 100.0)])
    opt.run(max_iterations=30)
    rim = 8.0
    gains, base = opt.predicted_gain({"asphere": [lo.Aspheric(0, 4, rim), lo.Aspheric(0, 6, rim)],
                                      "repeat": [lo.Curvature(0)]})
    assert gains["asphere"] > 0.5*base
    assert abs(gains["repeat"]) < 1e-3*base
    # the prediction comes true
    with_asphere = lo.DampedLeastSquares(opt.system, [lo.Curvature(0), lo.Thickness(1),
                                                      lo.Aspheric(0, 4, rim), lo.Aspheric(0, 6, rim)],
                                         opt.operands, solves=opt.solves).run(max_iterations=30)
    assert with_asphere.merit < 0.2*opt.merit()


# --- solves by rule and pickups ----------------------------------------------

def _two_lens_relay():
    """Two singlets, stop in front, finite object: chief and marginal rays
    both change through the system."""

    S = [rt.Surface(np.inf, 10.0, semi_diameter=5.0),
         rt.Surface(50.0, 5.0, n_after=N_GLASS), rt.Surface(-50.0, 40.0, n_after=1.0),
         rt.Surface(80.0, 4.0, n_after=N_GLASS), rt.Surface(-120.0, 30.0, n_after=1.0)]

    return rt.System(S, 0, WL, object_distance=100.0, object_height=5.0)


def test_f_number_and_marginal_height_solves_match_the_classical_ones():
    system = singlet(0.5)
    lo.solve_f_number(1, 5.0)(system)
    lo.solve_marginal_height(1)(system)
    p = system.paraxial()
    # with the entrance pupil fixed (semi diameter 8 at the stop) F/5 is f = 80
    assert np.isclose(p.f_number, 5.0, rtol=1e-12)
    assert np.isclose(p.efl, 80.0, rtol=1e-12)
    assert abs(lo.ray_height("marginal", -1)(system)) < 1e-9
    assert np.isclose(system.surfaces[1].thickness, p.image_distance)
    other = singlet(0.5)
    lo.solve_curvature_for_efl(1, 80.0)(other)
    lo.solve_paraxial_focus()(other)
    assert np.isclose(other.surfaces[1].R, system.surfaces[1].R, rtol=1e-9)
    assert np.isclose(other.surfaces[1].thickness, system.surfaces[1].thickness, rtol=1e-9)
    # the marginal ray angle solve is the same rule written as a slope
    third = singlet(0.5)
    lo.solve_marginal_angle(1, -8.0/80.0)(third)
    assert np.isclose(third.surfaces[1].R, system.surfaces[1].R, rtol=1e-9)


def test_marginal_height_solve_on_an_inner_surface_finds_the_intermediate_image():
    system = _two_lens_relay()
    lo.solve_marginal_height(2, 0.0)(system)
    assert abs(lo.ray_height("marginal", 3)(system)) < 1e-9
    assert abs(system.paraxial().marginal[3, 0]) < 1e-9
    # a non-zero height: a ring of the given radius on the next surface
    lo.solve_marginal_height(2, 1.5)(system)
    assert np.isclose(system.paraxial().marginal[3, 0], 1.5, atol=1e-9)


def test_chief_ray_solves_find_the_pupil_and_make_the_image_side_telecentric():
    system = _two_lens_relay()
    lo.solve_chief_height(2)(system)
    p = system.paraxial()
    assert abs(p.chief[3, 0]) < 1e-9
    # surface 3 now sits in the exit pupil of the first lens (an image of the stop)
    front = rt.System(system.surfaces[:3], 0, WL, object_distance=100.0, object_height=5.0)
    assert np.isclose(front.paraxial().xp_z, system.vertex_z[3], atol=1e-9)

    system = _two_lens_relay()
    lo.solve_chief_angle(4)(system)
    assert abs(system.paraxial().chief[4, 1]) < 1e-12
    assert np.isinf(system.paraxial().xp_z) or abs(system.paraxial().xp_z) > 1e9


def test_aplanatic_and_concentric_solves():
    system = _two_lens_relay()
    lo.solve_aplanatic(2)(system)
    S = system.seidel().S[2]
    assert np.allclose(S[:3], 0.0, atol=1e-12)
    # concentric with the stop: no coma, astigmatism or distortion from that surface
    system = _two_lens_relay()
    lo.solve_concentric(1, 0)(system)
    assert np.isclose(system.surfaces[1].R, -10.0)
    S = system.seidel().S[1]
    assert np.allclose(S[[1, 2, 4]], 0.0, atol=1e-12)
    # concentric with the image plane
    lo.solve_concentric(4, -1)(system)
    assert np.isclose(system.surfaces[4].R, system.surfaces[4].thickness)


def test_edge_thickness_and_position_solves():
    system = singlet(0.5)
    lo.solve_edge_thickness(0, 1.5, height=8.0)(system)
    assert np.isclose(lo.edge_thickness(0, 8.0)(system), 1.5, atol=1e-10)

    # the second lens stays in place while the first one gets thicker
    system = _two_lens_relay()
    z3 = system.vertex_z[3]
    solve = lo.solve_position(2, 1, z3 - system.vertex_z[1])
    system.surfaces[1].thickness = 7.0
    solve(system)
    assert np.isclose(system.vertex_z[3], z3)
    assert np.isclose(system.surfaces[2].thickness, 38.0)


def test_solve_for_a_nonlinear_quantity_and_a_callable_target():
    system = _two_lens_relay()
    # the paraxial image distance is not linear in the lens spacing
    solve = lo.solve_for(lo.paraxial_value("image_distance"), 20.0, lo.Thickness(2))
    solve(system)
    assert np.isclose(system.paraxial().image_distance, 20.0, atol=1e-8)
    # a target that depends on the system: the image distance equal to the spacing
    lo.solve_for(lo.paraxial_value("image_distance"), lambda s: s.surfaces[2].thickness,
                 lo.Thickness(2))(system)
    assert np.isclose(system.paraxial().image_distance, system.surfaces[2].thickness, atol=1e-8)


def test_pickups_keep_a_symmetric_relay_free_of_odd_aberrations():
    # a 1:1 relay symmetric about the stop: coma, distortion and lateral colour of
    # the two halves cancel for any value of the free parameters
    S = [rt.Surface(40.0, 6.0, n_after=N_GLASS), rt.Surface(-60.0, 10.0, n_after=1.0),
         rt.Surface(np.inf, 10.0, semi_diameter=4.0),
         rt.Surface(60.0, 6.0, n_after=N_GLASS), rt.Surface(-40.0, 50.0, n_after=1.0)]
    system = rt.System(S, 2, WL, object_distance=50.0, object_height=5.0)
    solves = [lo.pickup(lo.Curvature(4), lo.Curvature(0), -1.0),
              lo.pickup(lo.Curvature(3), lo.Curvature(1), -1.0),
              lo.pickup(lo.Thickness(3), lo.Thickness(0)),
              lo.pickup(lo.Thickness(2), lo.Thickness(1)),
              # the object in the plane that is imaged at the same distance behind
              lo.solve_for(lambda s: s.paraxial().image_distance - s.object_distance, 0.0,
                           lo.ObjectDistance()),
              lo.solve_paraxial_focus()]
    rng = np.random.default_rng(3)
    for _ in range(3):
        s = system.copy()
        s.surfaces[0].R = rng.uniform(30, 60)
        s.surfaces[1].R = -rng.uniform(40, 200)
        s.surfaces[1].thickness = rng.uniform(5, 15)
        for f in solves:
            f(s)
        assert np.isclose(s.paraxial().magnification, -1.0, rtol=1e-9)
        sd = s.seidel()
        scale = np.abs(sd.S).max()
        assert abs(sd.total[1]) < 1e-9*scale   # coma
        assert abs(sd.total[4]) < 1e-9*scale   # distortion


def test_damped_least_squares_keeps_solves_and_pickups_exact():
    S = [rt.Surface(40.0, 6.0, n_after=N_GLASS), rt.Surface(-60.0, 10.0, n_after=1.0),
         rt.Surface(np.inf, 10.0, semi_diameter=4.0),
         rt.Surface(60.0, 6.0, n_after=N_GLASS), rt.Surface(-40.0, 50.0, n_after=1.0)]
    system = rt.System(S, 2, WL, field_angle=np.deg2rad(5.0))
    solves = [lo.pickup(lo.Curvature(3), lo.Curvature(1), -1.0),
              lo.solve_f_number(4, 4.0), lo.solve_marginal_height(4)]
    opt = lo.DampedLeastSquares(system, [lo.Curvature(0), lo.Curvature(1)],
                                [lo.seidel("W040", 0.0, 0.1), lo.seidel("W131", 0.0, 0.1)],
                                solves=solves)
    result = opt.run(max_iterations=20)
    s = result.system
    assert np.isclose(s.surfaces[3].R, -s.surfaces[1].R)
    assert np.isclose(s.paraxial().marginal[4, 1], -1/8.0, rtol=1e-9)
    assert abs(lo.ray_height("marginal", -1)(s)) < 1e-9
    assert result.merit < 0.5*lo.DampedLeastSquares(system, [], opt.operands, solves=solves).merit()


def test_solve_for_applies_dependent_pickups_while_it_iterates():
    S = [rt.Surface(40.0, 6.0, n_after=N_GLASS), rt.Surface(-60.0, 10.0, n_after=1.0),
         rt.Surface(np.inf, 10.0, semi_diameter=4.0),
         rt.Surface(60.0, 6.0, n_after=N_GLASS), rt.Surface(-40.0, 50.0, n_after=1.0)]
    system = rt.System(S, 2, WL, object_distance=50.0, object_height=5.0)
    mirror = [lo.pickup(lo.Curvature(4), lo.Curvature(0), -1.0),
              lo.pickup(lo.Curvature(3), lo.Curvature(1), -1.0)]
    for f in mirror:
        f(system)
    # the first curvature (and with it the last) for unit magnification
    lo.solve_for(lambda s: s.paraxial().image_distance - s.object_distance, 0.0,
                 lo.Curvature(0), then=mirror)(system)
    lo.solve_paraxial_focus()(system)
    assert np.isclose(system.surfaces[4].R, -system.surfaces[0].R)
    assert np.isclose(system.paraxial().magnification, -1.0, rtol=1e-9)


def _glass_doublet(g1, g2):
    S = [rt.Surface(61.0, 5.0, material=g1), rt.Surface(-45.0, 2.5, material=g2),
         rt.Surface(-180.0, 95.0, n_after=1.0)]
    return rt.System(S, 0, D_LINE, field_angle=np.deg2rad(1.0),
                     entrance_pupil_radius=10.0).at_paraxial_focus()


def _colour_optimizer(system):
    efl = lo.Constraint(lo.paraxial_value("efl"), 100.0, 100.0, 1e-3, "efl")
    return lo.DampedLeastSquares(
        system, lo.curvatures(system),
        [lo.polychromatic_ray_errors((F_LINE, D_LINE, C_LINE), fields=(0.0, 1.0),
                                     tolerance=1e-3)],
        [efl], solves=[lo.solve_paraxial_focus()])


def test_substitute_glasses_finds_a_flint():
    """Two crowns cannot make an achromat: trying glasses must bring in a
    flint and lower the merit function by orders of magnitude, better than
    the start and never worse than any glass it tried."""

    from pyoptics import glasses

    names = ["N-BK7", "N-BAK1", "N-SK16", "N-K5", "F2", "N-F2", "N-SF5", "N-SF6", "N-LAK9",
             "N-BAF10"]
    cat = glasses.Catalog((n, glasses.get(n)) for n in names)
    opt = _colour_optimizer(_glass_doublet(glasses.get("N-BK7"), glasses.get("N-BAK1")))
    opt.run()
    res = opt.substitute_glasses(cat, surfaces=[1], broad=6, neighbours=3, iterations=6)
    assert res.merit < 0.05*res.start_merit
    assert cat[res.glasses[1]].V_d < 45
    assert opt.system.surfaces[1].material.name == res.glasses[1]
    assert [h["merit"] for h in res.history] == sorted([h["merit"] for h in res.history],
                                                       reverse=True)
    assert abs(opt.system.paraxial().efl - 100.0) < 1e-2
    assert res.tried >= 6


def test_substitute_glasses_starts_from_model_glasses():
    from pyoptics import glasses

    system = _glass_doublet((1.5168, 64.17), (1.6, 40.0))
    opt = _colour_optimizer(system)
    opt.variables = opt.variables + lo.glass(1)
    cat = glasses.catalog("schott", status=("preferred",))
    res = opt.substitute_glasses(cat, broad=0, neighbours=2, passes=1, iterations=4)
    assert set(res.glasses) == {1}       # the model glass of surface 0 is no variable
    assert isinstance(opt.system.surfaces[1].material, glasses.Glass)
    assert not any(isinstance(v, (lo.GlassIndex, lo.GlassAbbe)) for v in opt.variables)
