#!/usr/bin/env python

"""Test the analytic derivatives of real ray traces (differential ray
tracing) against central differences of complete traces: mirror systems
with Q-con, Q2D and Zernike surfaces, tilts and decentres, refracting lenses with
model glasses and aspheres, aimed and unaimed rays, solves, the operands
with analytic Jacobians and the optimizers' jac="analytic"."""

import numpy as np
import pytest

from pyoptics import lens_optimization as lo
from pyoptics import off_axis as oa
from pyoptics import qaspheres as qa
from pyoptics import raytrace as rt


def freeform_tma():
    """Cook three-mirror anastigmat with a Q-con primary and a Zernike
    tertiary."""

    s = oa.cook_tma()
    S = s.surfaces
    S[0] = qa.QconSurface(R=S[0].R, thickness=S[0].thickness, conic=S[0].conic,
                          q=(1e-3, 2e-4), norm_radius=100.0, mirror=True)
    S[2] = rt.ZernikeSurface(R=S[2].R, thickness=S[2].thickness, conic=S[2].conic,
                             zernike={5: 1e-3, 7: 5e-4}, norm_radius=100.0, mirror=True)

    return s


TMA_VARIABLES = [lo.Curvature(0), lo.Conic(0), qa.QCoefficient(0, 1), qa.QCoefficient(0, 3),
                 lo.Curvature(1), lo.Conic(1), lo.ZernikeTerm(2, 5), lo.ZernikeTerm(2, 8),
                 lo.Curvature(2), lo.Thickness(0), lo.Thickness(1), lo.Thickness(2),
                 lo.Tilt(2, 0), lo.Decenter(1, 1), lo.ImageTilt(0)]


def doublet(object_distance=np.inf):
    S = [rt.Surface(60.0, 5.0, material=(1.5168, 64.17), semi_diameter=10.0,
                    aspheric=(1e-7,)),
         rt.Surface(-45.0, 2.5, material=(1.62005, 36.43)),
         rt.Surface(-250.0, 95.0, n_after=1.0)]
    if np.isinf(object_distance):
        return rt.System(S, 0, 0.5e-3, field_angle=np.deg2rad(2.0)).at_paraxial_focus()

    return rt.System(S, 0, 0.5e-3, object_distance=object_distance,
                     object_height=3.0).at_paraxial_focus()


def doublet_variables(system):
    return (lo.curvatures(system) + [lo.Thickness(0), lo.Thickness(1), lo.Aspheric(0, 4, 10.0),
                                     lo.Aspheric(2, 6, 10.0)] + lo.glass(1))


def rel_errors(J, Jfd):
    scale = np.maximum(np.max(np.abs(Jfd), axis=0), 1e-300)

    return np.max(np.abs(J - Jfd), axis=0)/scale


def image_rays(field, px, py):
    def f(system):
        b = system.trace(system.rays(field, px, py), clip=False)
        I, D = system._image_hits(b)
        d0 = np.reshape(system.rays(field, px, py).directions, (-1, 3))
        return np.concatenate([I.ravel(), D.ravel(), b.opl[-1], d0.ravel()])

    return f


def stacked(rd):
    V = len(rd.dI)
    return np.concatenate([rd.dI.reshape(V, -1), rd.dD.reshape(V, -1), rd.dopl,
                           rd.dd0.reshape(V, -1)], axis=1).T


@pytest.mark.parametrize("aim", [True, False])
@pytest.mark.parametrize("focus", [False, True])
def test_mirror_trace_derivatives(aim, focus):
    s = freeform_tma()
    s.ray_aiming = aim
    dls = lo.DampedLeastSquares(s, TMA_VARIABLES, [],
                                solves=[lo.solve_paraxial_focus()] if focus else [])
    lin = dls.linearization()
    assert not np.any(lin.unsupported)
    field = (np.radians(0.5), np.radians(3.0))
    px, py = oa.pupil_rings((0.5, 1.0), 8)
    rd = lin.trace(field, px, py)
    f = image_rays(field, px, py)
    assert np.allclose(np.concatenate([rd.I.ravel(), rd.D.ravel(), rd.opl, rd.d0.ravel()]),
                       f(dls.system), rtol=0, atol=1e-9)
    err = rel_errors(stacked(rd), lin.finite_difference(f))
    assert np.all(err < 1e-5), dict(zip([v.name for v in TMA_VARIABLES], err))
    # the points on the surfaces and the image plane (points=True; the start
    # points may move along the rays, which changes nothing)
    rd = lin.trace(field, px, py, points=True)

    def g(system):
        return system.trace(system.rays(field, px, py), clip=False).points[1:].ravel()

    assert np.allclose(rd.points[1:].ravel(), g(dls.system), rtol=0, atol=1e-9)
    J = rd.dpoints[:, 1:].reshape(len(TMA_VARIABLES), -1).T
    assert np.all(rel_errors(J, lin.finite_difference(g)) < 1e-4)


def q2d_tma():
    """Cook TMA with a Q2D secondary (vertex-centred) and a Q-con tertiary
    with a Q2D departure centred off axis."""

    s = oa.cook_tma()
    S = s.surfaces
    S[1] = qa.Q2DSurface(R=S[1].R, thickness=S[1].thickness, cos={(0, 0): 2e-4, (2, 0): 3e-4},
                         sin={(1, 1): 1e-4}, norm_radius=60.0, mirror=True,
                         semi_diameter=S[1].semi_diameter)
    S[2] = qa.QconQ2DSurface(R=S[2].R, thickness=S[2].thickness, conic=S[2].conic,
                             q=(5e-4,), norm_radius=100.0, cos={(2, 0): 4e-4, (3, 0): 2e-4},
                             sin={(1, 1): 3e-4}, freeform_radius=40.0, centre=(5.0, -20.0),
                             mirror=True, semi_diameter=S[2].semi_diameter)

    return s


Q2D_VARIABLES = [lo.Curvature(1), qa.Q2DCoefficient(1, 0, 1), qa.Q2DCoefficient(1, 2, 0),
                 qa.Q2DCoefficient(1, 1, 1, "sin"), lo.Curvature(2), lo.Conic(2),
                 qa.QCoefficient(2, 0), qa.Q2DCoefficient(2, 2, 0),
                 qa.Q2DCoefficient(2, 2, 1), qa.Q2DCoefficient(2, 1, 1, "sin"),
                 qa.Q2DCoefficient(2, 3, 0), lo.Thickness(1), lo.Tilt(2, 0)]


@pytest.mark.parametrize("aim", [True, False])
def test_q2d_trace_derivatives(aim):
    s = q2d_tma()
    s.ray_aiming = aim
    dls = lo.DampedLeastSquares(s, Q2D_VARIABLES, [], solves=[lo.solve_paraxial_focus()])
    lin = dls.linearization()
    assert not np.any(lin.unsupported)
    field = (np.radians(0.5), np.radians(3.0))
    px, py = oa.pupil_rings((0.5, 1.0), 8)
    rd = lin.trace(field, px, py)
    f = image_rays(field, px, py)
    assert np.allclose(np.concatenate([rd.I.ravel(), rd.D.ravel(), rd.opl, rd.d0.ravel()]),
                       f(dls.system), rtol=0, atol=1e-9)
    err = rel_errors(stacked(rd), lin.finite_difference(f))
    assert np.all(err < 1e-5), dict(zip([v.name for v in Q2D_VARIABLES], err))


def test_qcon_q2d_surface():
    """Without Q2D terms it is the Q-con surface; the departure is centred
    on `centre`, its gradient matches differences and rays hit the sag."""

    base = qa.QconSurface(R=-500.0, conic=-0.8, q=(2e-3, -1e-3), norm_radius=80.0)
    plain = qa.QconQ2DSurface(R=-500.0, conic=-0.8, q=(2e-3, -1e-3), norm_radius=80.0)
    x, y = np.random.default_rng(1).uniform(-60, 60, (2, 50))
    assert np.allclose(plain.sag_xy(x, y), base.sag(x**2 + y**2), rtol=0, atol=1e-14)
    s = qa.QconQ2DSurface(R=-500.0, conic=-0.8, q=(2e-3, -1e-3), norm_radius=80.0,
                          cos={(0, 1): 1e-3, (2, 0): 2e-3, (3, 1): -1e-3},
                          sin={(1, 1): 5e-4}, freeform_radius=30.0, centre=(10.0, 40.0))
    patch = qa.Q2DSurface(R=np.inf, cos=dict(s.cos), sin=dict(s.sin), norm_radius=30.0)
    assert np.allclose(s.departure_xy(x + 10, y + 40), patch.sag_xy(x, y), rtol=0, atol=1e-14)
    h = 1e-6
    gx, gy = s._gradient(x, y)
    assert np.allclose(gx, (s.sag_xy(x + h, y) - s.sag_xy(x - h, y))/(2*h), atol=1e-8)
    assert np.allclose(gy, (s.sag_xy(x, y + h) - s.sag_xy(x, y - h))/(2*h), atol=1e-8)
    P = np.stack([x, y, np.full_like(x, -10.0)], axis=1)
    d = np.tile([0.05, -0.02, 1.0], (len(x), 1))
    d = d/np.linalg.norm(d, axis=1)[:, None]
    Q = P + s.intersect(P, d)[:, None]*d
    assert np.allclose(Q[:, 2], s.sag_xy(Q[:, 0], Q[:, 1]), rtol=0, atol=1e-11)


@pytest.mark.parametrize("object_distance", [np.inf, 400.0])
def test_refracting_trace_derivatives(object_distance):
    s = doublet(object_distance)
    solves = ([lo.solve_entrance_pupil(8.0)] if np.isinf(object_distance)
              else [lo.solve_object_na(0.02)])
    variables = doublet_variables(s)
    if not np.isinf(object_distance):
        variables.append(lo.ObjectDistance())
    dls = lo.DampedLeastSquares(s, variables, [], solves=solves + [lo.solve_paraxial_focus()])
    lin = dls.linearization()
    assert not np.any(lin.unsupported)
    field = 0.7*s.max_field
    px, py = oa.pupil_rings((0.5, 1.0), 6)
    rd = lin.trace(field, px, py)
    err = rel_errors(stacked(rd), lin.finite_difference(image_rays(field, px, py)))
    assert np.all(err < 1e-5), dict(zip([v.name for v in variables], err))


def test_operand_jacobians():
    s = freeform_tma()
    fields = np.radians([[0.0, 2.0], [1.0, 3.0], [-1.0, 4.0]])
    ops = [oa.field_wavefront(fields, rings=(0.5, 1.0), spokes=8, tolerance=0.05),
           lo.ray_errors(fields=(0.5, 1.0), tolerance=1e-3),
           lo.wavefront(fields=(0.5, 1.0), tolerance=0.05)]
    dls = lo.DampedLeastSquares(s, TMA_VARIABLES, ops, solves=[lo.solve_paraxial_focus()])
    lin = dls.linearization()
    for op in ops:
        r, J = op.linearize(lin)
        assert np.allclose(r, op(dls.system), rtol=1e-9, atol=1e-9)
        err = rel_errors(J, lin.finite_difference(op))
        assert np.all(err < 1e-4), err


def test_polychromatic_wavefront_jacobian():
    s = doublet()
    op = lo.wavefront(fields=(0.0, 1.0), wavelengths=(0.48613e-3, 0.65627e-3), tolerance=0.05)
    dls = lo.DampedLeastSquares(s, doublet_variables(s), [op])
    lin = dls.linearization()
    r, J = op.linearize(lin)
    assert np.allclose(r, op(dls.system), rtol=1e-9, atol=1e-9)
    assert np.all(rel_errors(J, lin.finite_difference(op)) < 1e-4)


@pytest.mark.parametrize("object_distance", [np.inf, 200.0])
def test_polychromatic_ray_error_and_spot_jacobians(object_distance):
    from pyoptics.ray_derivatives import Linearization

    s = doublet(object_distance)
    F, C = 0.48613e-3, 0.65627e-3
    ops = [lo.polychromatic_ray_errors((F, 0.5876e-3, C), fields=(0.0, 0.7, 1.0), weights=(0.5, 1.0, 0.7)),
           lo.spot_rms(fields=(0.0, 1.0)),
           lo.spot_rms(fields=(0.0, 1.0), wavelengths=(F, C)),
           lo.spot_rms(fields=(0.3, 1.0), wavelengths=(F, C), about="chief")]
    dls = lo.DampedLeastSquares(s, doublet_variables(s), ops, solves=[lo.solve_paraxial_focus()])
    # the RMS spot radius is strongly nonlinear in the aspheric terms: small difference steps
    lin = Linearization(dls.system_at, dls.x, 1e-5*dls._scale, fd_steps=1e-6*dls._scale)
    for op in ops:
        r, J = op.linearize(lin)
        assert np.allclose(r, op(dls.system), rtol=1e-9, atol=1e-9)
        assert np.all(rel_errors(J, lin.finite_difference(op)) < 1e-4)


@pytest.mark.parametrize("aim", [False, True])
def test_chief_ray_and_paraxial_operand_jacobians(aim):
    from pyoptics.ray_derivatives import Linearization

    def errors(J, Jfd):  # relative to the largest entry of the operand's Jacobian
        return np.max(np.abs(J - Jfd))/np.max(np.abs(Jfd))

    s = doublet(200.0)
    s.surfaces[1].thickness = 4.0  # stop inside the lens: aimed and paraxial chief rays differ
    s.surfaces[1].semi_diameter = 8.0
    s.stop_index = 1
    s = s.at_paraxial_focus()
    rays = [lo.distortion(-0.5, fields=(0.5, 1.0), aim=aim),
            lo.image_telecentricity(fields=(0.5, 1.0), aim=aim),
            lo.object_telecentricity(fields=(0.5, 1.0), aim=aim)]
    paraxial = [lo.paraxial_target("magnification", -0.5, 1e-3),
                lo.clearances(min_center=4.5, min_edge=1.0),
                lo.seidel("W040"), lo.chromatic("axial", 0.1e-3),
                lo.focal_shift(0.48613e-3, 0.65627e-3)]
    dls = lo.DampedLeastSquares(s, doublet_variables(s), rays + paraxial,
                                solves=[lo.solve_paraxial_focus()])
    lin = dls.linearization()
    # paraxial data have no noise: small difference steps
    lin_small = Linearization(dls.system_at, dls.x, 1e-5*dls._scale, fd_steps=1e-5*dls._scale)
    for ops, tol in ((rays, 1e-5), (paraxial, 1e-6)):
        for op in ops:
            r, J = op.linearize(lin)
            assert np.allclose(r, op(dls.system), rtol=1e-8, atol=1e-8)
            assert errors(J, (lin if ops is rays else lin_small).finite_difference(op)) < tol
    s = rt.System(doublet().surfaces, 0, 0.5e-3, field_angle=np.deg2rad(5.0)).at_paraxial_focus()
    op = lo.ftheta(fields=(0.5, 1.0), aim=aim)
    dls = lo.DampedLeastSquares(s, doublet_variables(s), [op])
    lin = dls.linearization()
    r, J = op.linearize(lin)
    assert np.allclose(r, op(dls.system), rtol=1e-8, atol=1e-8)
    assert errors(J, lin.finite_difference(op)) < 1e-5


class Wavelength(lo.Variable):
    name = "wavelength"

    def get(self, system):
        return system.wavelength

    def set(self, system, value):
        system.wavelength = value

    def typical(self, system):
        return 1e-3*system.wavelength


def test_unsupported_parameters_and_surfaces_fall_back_to_differences():
    s = doublet()
    op = lo.wavefront(fields=(0.0, 1.0), tolerance=0.05)
    variables = [lo.Curvature(0), Wavelength()]
    dls = lo.DampedLeastSquares(s, variables, [op])
    lin = dls.linearization()
    assert list(lin.unsupported) == [False, True]
    r, J = lin.jacobian(op)
    Jfd = lin.finite_difference(op)
    assert np.allclose(J[:, 1], Jfd[:, 1])
    assert rel_errors(J[:, :1], Jfd[:, :1])[0] < 1e-4
    # an ideal lens has no analytic derivatives: the whole operand by differences
    S = [rt.IdealLens(100.0, 100.0, semi_diameter=10.0)]
    ideal = rt.System(S, 0, 0.5e-3, field_angle=0.01)
    dls = lo.DampedLeastSquares(ideal, [lo.Thickness(0)], [op])
    lin = dls.linearization()
    with pytest.raises(NotImplementedError):
        lin.trace(0.0, 0.5, 0.5)
    r, J = lin.jacobian(op)
    assert np.allclose(J, lin.finite_difference(op))


def test_dls_analytic_jacobian():
    s = freeform_tma()
    fields = np.radians([[0.0, 2.0], [0.0, 4.0]])
    ops = [oa.field_wavefront(fields, rings=(0.5, 1.0), spokes=8, tolerance=0.05),
           lo.paraxial_target("efl", 600.0, 0.1)]
    variables = [lo.Conic(0), qa.QCoefficient(0, 1), lo.Conic(1), lo.ZernikeTerm(2, 5),
                 lo.Thickness(1)]
    efl = lo.Constraint(lo.paraxial_value("efl"), 600.0, 600.0, 1e-3, "efl")
    kw = dict(solves=[lo.solve_paraxial_focus()])
    fd = lo.DampedLeastSquares(s, variables, ops, **kw)
    an = lo.DampedLeastSquares(s, variables, ops, constraints=[efl], jac="analytic", **kw)
    J0, _, r0, _ = fd.jacobian()
    J1, A1, r1, g1 = an.jacobian()
    assert np.allclose(r0, r1, rtol=1e-9, atol=1e-9)
    assert np.all(rel_errors(J1, J0) < 1e-3)  # forward differences
    assert A1.shape == (1, len(variables))
    before = an.merit()
    result = an.run(max_iterations=5)
    assert result.merit < 0.5*before
    with pytest.raises(ValueError):
        lo.DampedLeastSquares(s, variables, ops, jac="3-point")


def test_lens_optimizer_analytic_jacobian():
    system = rt.System([rt.Surface(80.0, 6.0, n_after=1.5168), rt.Surface(-80.0, 20.0, n_after=1.0),
                        rt.Surface(np.inf, 60.0, semi_diameter=5.0)], 2, 0.55e-3,
                       object_distance=100.0, object_height=2.0)
    opt = lo.LensOptimizer(system, [lo.ray_errors(tolerance=1e-3),
                                    lo.paraxial_target("magnification", -1.0, 1e-2)],
                           thicknesses=[1], object_distance=True, length=200.0, object_na=0.05)
    J = opt.jacobian()
    x, h = opt.x, 1e-4*opt._scales()
    Jfd = np.array([(opt.residuals(x + e) - opt.residuals(x - e))/(2*e[k])
                    for k, e in enumerate(np.diag(h))]).T
    assert np.all(rel_errors(J, Jfd) < 1e-4)
    result = opt.run(max_nfev=30, jac="analytic")
    assert result.cost < opt.__class__(system, opt.operands, thicknesses=[1], object_distance=True,
                                       length=200.0, object_na=0.05).cost()


def test_curvature_of_q_surfaces_is_that_of_the_base_sphere():
    from pyoptics import qaspheres as qa

    s1 = qa.QbfsSurface(3.0, 2.6, q=(0.05, 0.01), norm_radius=2.4, material=(1.58313, 59.39))
    s = rt.System([s1, rt.Surface(-20.0, 2.0, n_after=1.0)], 0, 405e-6, entrance_pupil_radius=2.4)
    op = lo.wavefront(fields=(0.0,), rings=(0.5, 1.0), spokes=1, tolerance=0.01)
    dls = lo.DampedLeastSquares(s, [lo.Curvature(0), qa.QCoefficient(0, 0)], [op],
                                solves=[lo.solve_paraxial_focus()])
    # the variables reproduce the system, so that system_at() linearizes about it
    assert np.allclose(op(dls.system_at(dls.x)), op(dls.system), atol=1e-9)
    lin = dls.linearization()
    assert np.all(rel_errors(op.linearize(lin)[1], lin.finite_difference(op)) < 1e-4)


def test_zernike_wavefront_operand():
    s = freeform_tma()
    fields = np.radians([[0.0, 2.0], [1.0, 3.5]])
    op = oa.zernike_wavefront(fields, terms=(4, 5, 7, 9), targets=[0.1, 0.0, 0.0, 0.0],
                              tolerance=0.01)
    dls = lo.DampedLeastSquares(s, TMA_VARIABLES, [op], solves=[lo.solve_paraxial_focus()])
    lin = dls.linearization()
    r, J = op.linearize(lin)
    assert r.shape == (8,) and J.shape == (8, len(TMA_VARIABLES))
    assert np.allclose(r, op(dls.system), rtol=1e-9, atol=1e-9)
    assert np.all(rel_errors(J, lin.finite_difference(op)) < 1e-4)
    # the coefficients are close to those of the grid fit of System.zernike()
    c_grid = dls.system.zernike(tuple(fields[1]), n_terms=9, N=96)
    c = r[4:]*0.01 + np.array([0.1, 0.0, 0.0, 0.0])
    assert np.allclose(c, c_grid[[3, 4, 6, 8]], rtol=0, atol=2e-3*np.max(np.abs(c_grid[3:])))
    # Noll ordering: RMS normalized defocus is the Fringe one / sqrt(3)
    noll = oa.zernike_wavefront(fields, terms=(4,), ordering="noll", tolerance=1.0)
    assert np.all(np.isfinite(noll(dls.system)))
    with pytest.raises(ValueError):
        oa.zernike_wavefront(fields, terms=(12,), n_fit=9)


def test_zernike_wavefront_optimization():
    # correct astigmatism and coma of a tilted mirror system with conics,
    # Q-con terms and the Zernike tertiary, with the analytic Jacobian
    s = freeform_tma()
    fields = np.radians([[0.0, 2.0], [0.0, 4.0]])
    op = oa.zernike_wavefront(fields, terms=(4, 5, 6, 7, 8, 9), tolerance=0.01)
    variables = [lo.Conic(0), lo.Conic(1), qa.QCoefficient(0, 1), lo.ZernikeTerm(2, 5),
                 lo.ZernikeTerm(2, 8)]
    dls = lo.DampedLeastSquares(s, variables, [op], solves=[lo.solve_paraxial_focus()],
                                jac="analytic")
    before = dls.merit()
    result = dls.run(max_iterations=8)
    assert result.merit < 0.1*before


def test_off_axis_operands_constraint_penalties_and_forward_differences():
    deg = np.pi/180
    s = oa.cook_tma(600.0, 4.0, 4*deg, prescription=(-2/3, 0.2, -1/3, 4/9), aperture_offset=-2.0)
    F = oa.rectangular_field((0, 3*deg), (1.5*deg, 0.5*deg), (3, 3))
    variables = [lo.Curvature(0), lo.Conic(0), lo.Curvature(1), lo.Thickness(1), lo.Conic(2)]
    focal = oa.focal_length(600.0, centre=(0.0, 3*deg), tolerance=0.1)
    clear = oa.clearance_penalty(F, minimum=5.0)
    tight = oa.clearance_penalty(F, minimum=1e3)  # violated: differences
    penalty = lo.Constraint(lo.paraxial_value("efl"), upper=590.0, tolerance=0.1)
    dls = lo.DampedLeastSquares(s, variables, [focal, clear, tight, penalty])
    lin = dls.linearization()
    r, J = focal.linearize(lin)
    assert np.allclose(r, focal(dls.system), rtol=1e-8, atol=1e-8)
    Jfd = lin.finite_difference(focal)
    assert np.max(np.abs(J - Jfd)) < 1e-5*np.max(np.abs(Jfd))
    r, J = clear.linearize(lin)
    assert np.all(r == 0) and np.all(J == 0) and np.all(clear(dls.system) == 0)
    assert np.allclose(lin.finite_difference(clear), 0.0)
    r, J = tight.linearize(lin)  # violated: analytic too
    assert np.any(r > 0) and J.shape == (len(r), len(variables)) and np.any(J != 0)
    r, J = penalty.linearize(lin)
    assert r[0] > 0 and np.allclose(r, penalty(dls.system))
    assert np.all(rel_errors(J, lin.finite_difference(penalty)) < 1e-4)
    # the fallback of operands without linearize: forward differences on the systems at x + h
    r, J = lin.jacobian(lambda system: focal(system))
    Ja = focal.linearize(lin)[1]
    assert np.max(np.abs(J - Ja)) < 1e-4*np.max(np.abs(Ja))
    # analytic and forward difference Jacobians of a whole problem agree
    dls = lo.DampedLeastSquares(s, variables, [focal, clear, penalty])
    J1 = dls.jacobian()[0]
    dls.jac = "analytic"
    J2 = dls.jacobian()[0]
    assert np.max(np.abs(J1 - J2)) < 1e-3*np.max(np.abs(J1))


def _central(op, dls, x, steps):
    cols = []
    for v in range(len(x)):
        h = steps[v]
        e = np.zeros(len(x))
        e[v] = h
        cols.append((op(dls.system_at(x + e)) - op(dls.system_at(x - e)))/(2*h))
    return np.array(cols).T


@pytest.mark.parametrize("system,variables", [
    ("cook", [lo.Curvature(0), lo.Conic(0), lo.Curvature(1), lo.Thickness(1), lo.Conic(2),
              lo.Thickness(0), lo.Thickness(2), lo.Tilt(2, 0), lo.Decenter(1, 1),
              lo.ImageTilt(0)]),
    ("freeform", TMA_VARIABLES)])
@pytest.mark.parametrize("aim", [True, False])
def test_clearance_penalty_jacobian(system, variables, aim):
    """Analytic derivatives of violated beam clearances against central
    differences (where the distance is smooth: the closest crossing and the
    nearest hull edge stay the same over both steps)."""
    deg = np.pi/180
    if system == "cook":
        s = oa.cook_tma(600.0, 4.0, 4*deg, prescription=(-2/3, 0.2, -1/3, 4/9),
                        aperture_offset=-2.0)
        F = oa.rectangular_field((0, 3*deg), (1.5*deg, 0.5*deg), (3, 3))
    else:
        s = freeform_tma()
        F = [(0.0, np.radians(3.0)), (np.radians(0.5), np.radians(3.0)), (0.0, np.radians(2.5))]
    s.ray_aiming = aim
    d = oa.beam_clearance(s, F, rings=(0.5, 1.0), spokes=12).distance
    minimum = np.max(d[np.isfinite(d)]) + 1.0  # every crossing violates it
    op = oa.clearance_penalty(F, minimum=minimum, rings=(0.5, 1.0), spokes=12)
    dls = lo.DampedLeastSquares(s, variables, [op])
    lin = dls.linearization()
    r, J = op.linearize(lin)
    assert np.allclose(r, op(dls.system), rtol=1e-9, atol=1e-9)
    act = np.flatnonzero(r)
    assert len(act) >= 3
    G1, G2 = _central(op, dls, lin.x, 10*lin.h)[act], _central(op, dls, lin.x, lin.h)[act]
    smooth = np.abs(G1 - G2) <= 1e-4*np.maximum(np.abs(G2), 1e-3)
    assert np.mean(smooth) > 0.7
    err = np.abs(J[act] - G2)/np.maximum(np.abs(G2), 1e-3)
    assert np.all(err[smooth] < 1e-3), err
    # the optimizer with jac="analytic" uses them
    dls.jac = "analytic"
    assert np.allclose(dls.jacobian()[0], J)


def toric_lens():
    """A toric lens (toroidal front, rotated by 20 degrees about z, biconic
    back) in front of a paraxial focus."""

    S = [rt.ToroidalSurface(40.0, 4.0, R_x=60.0, conic=-0.5, aspheric=(2e-6,),
                            n_after=1.5168, semi_diameter=8.0, tilt=(0.0, 0.0, np.radians(20))),
         rt.BiconicSurface(-120.0, 60.0, R_x=-70.0, conic=0.3, conic_x=-1.2,
                           aspheric_x=(-1e-6,), n_after=1.0)]
    return rt.System(S, 0, 0.55e-3, field_angle=np.radians(2.0)).at_paraxial_focus()


TORIC_VARIABLES = [lo.Curvature(0), lo.CurvatureX(0), lo.Conic(0), lo.Aspheric(0, 4, 8.0),
                   lo.Curvature(1), lo.CurvatureX(1), lo.Conic(1), lo.ConicX(1),
                   lo.Thickness(0), lo.Tilt(0, 2), lo.Decenter(1, 0)]


@pytest.mark.parametrize("aim", [True, False])
def test_toroidal_and_biconic_trace_derivatives(aim):
    s = toric_lens()
    s.ray_aiming = aim
    dls = lo.DampedLeastSquares(s, TORIC_VARIABLES, [], solves=[lo.solve_paraxial_focus()])
    lin = dls.linearization()
    assert not np.any(lin.unsupported)
    field = (np.radians(1.0), np.radians(1.5))
    px, py = oa.pupil_rings((0.5, 1.0), 8)
    rd = lin.trace(field, px, py)
    f = image_rays(field, px, py)
    assert np.allclose(np.concatenate([rd.I.ravel(), rd.D.ravel(), rd.opl, rd.d0.ravel()]),
                       f(dls.system), rtol=0, atol=1e-9)
    err = rel_errors(stacked(rd), lin.finite_difference(f))
    assert np.all(err < 1e-5), dict(zip([v.name for v in TORIC_VARIABLES], err))


def near_telecentric(shift):
    """A lens behind a stop at its front focus, moved by shift: the exit
    pupil is f**2/shift away. On axis the rays do not depend on shift."""

    def lens(gap):
        S = [rt.Surface(np.inf, gap, n_after=1.0, semi_diameter=10.0),
             rt.Surface(60.0, 5.0, material=(1.5168, 64.17), aspheric=(1e-7,)),
             rt.Surface(-45.0, 2.5, material=(1.62005, 36.43)),
             rt.Surface(-250.0, 95.0, n_after=1.0)]
        return rt.System(S, 0, 0.5e-3, field_angle=np.deg2rad(2.0))

    # slope of the paraxial chief ray in image space: linear in the gap
    u = [lens(g)._paraxial_trace(0.0, 1.0, 0)[1][-1] for g in (0.0, 100.0)]
    front_focus = 100.0*u[0]/(u[0] - u[1])

    return lens(front_focus + shift).at_paraxial_focus()


def test_opd_of_a_nearly_telecentric_lens():
    # the direct difference of the reference sphere distances rounds the OPD
    # to about 1e-16 of the exit pupil distance: 0.002 waves at 1e10 mm
    far, near = near_telecentric(2e-6), near_telecentric(2e-2)
    R = [s._reference(s.trace(s.rays(0.0, 0.0, 0.0)))[1] for s in (far, near)]
    assert R[0] > 1e9 and R[1] < 1e6
    p = np.linspace(-1, 1, 41)
    W = []
    for s in (far, near):
        chief = s.trace(s.rays(0.0, 0.0, 0.0))
        W.append(s._opd(s.trace(s.rays(0.0, 0.0*p, p)), chief)/s.wavelength)
    assert np.ptp(W[1]) > 0.1
    assert np.abs(W[0] - W[1]).max() < 2e-5

    # and so do its derivatives
    op = lo.wavefront(fields=(0.0,), tolerance=1.0)
    J = [lo.DampedLeastSquares(s, [lo.Curvature(1), lo.Curvature(3), lo.Thickness(1),
                                   lo.Aspheric(1, 4, 10.0)], [op], jac="analytic").jacobian()[0]
         for s in (far, near)]
    assert np.all(rel_errors(J[0], J[1]) < 1e-5)
