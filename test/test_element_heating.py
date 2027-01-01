#!/usr/bin/env python

"""Test the finite element model of a heated lens element
(pyoptics.litho.element_heating): the disk against its analytic solution, the
few temperature modes against direct time steps, the thermal expansion and the
optical path of rays through displaced surfaces against Fermat's principle,
and its use in LensHeating (notebook 825, lens heating).
"""

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import jn_zeros

from pyoptics.litho import Illumination, budget, heating
from pyoptics.raytrace import caldwell_krf_lens

pytest.importorskip("skfem")

from pyoptics.litho.element_heating import HeatedElement    # noqa: E402

SILICA = heating.FUSED_SILICA_KRF


def _axial_rays(R, sag1, sag2, t, n=61, inside=1.0, centre=(0.0, 0.0)):
    """Segments parallel to the axis through an element, power equal per area."""

    u = np.linspace(-R, R, n)
    x, y = (v.ravel() for v in np.meshgrid(u, u))
    ok = np.hypot(x - centre[0], y - centre[1]) < inside*R
    x, y = x[ok], y[ok]
    r = np.hypot(x, y)

    return (np.column_stack([x, y, sag1(r)]), np.column_stack([x, y, t + sag2(r)]), np.full(len(x), 1.0/len(x)))


def _flat(r):
    return 0*r


def _sphere(R):
    return lambda r: R - np.sign(R)*np.sqrt(R**2 - r**2)


def test_disk_against_analytic_solution():
    """T = P (R^2 - r^2)/(4 pi R^2 k t), tau = rho c R^2/(k j_01^2)."""

    R, t = 50.0, 10.0
    el = HeatedElement(np.inf, np.inf, t, R, SILICA, *_axial_rays(R, _flat, _flat, t), rings=8)
    r = np.array([0.0, 0.3, 0.6, 0.9])*R
    T = el.temperature(el.gain, r, 0*r, np.full(4, 0.5))
    assert T == pytest.approx((R**2 - r**2)/(4*np.pi*R**2*SILICA.conductivity*1e-3*t), rel=0.02)
    tau = SILICA.density*SILICA.heat_capacity*(1e-3*R)**2/(SILICA.conductivity*jn_zeros(0, 1)[0]**2)
    assert el.tau.max() == pytest.approx(tau, rel=0.01)
    # all heat leaves through the rim: none of it is lost in the basis
    assert el.load.sum() == pytest.approx(1.0, rel=1e-6)


def test_modes_against_time_steps():
    """Warming of a biconvex lens by an off-axis spot with cooled faces: the
    modes against small implicit steps of all nodes."""

    from scipy.sparse.linalg import splu

    R, t, s1, s2 = 40.0, 20.0, _sphere(90.0), _sphere(-120.0)
    el = HeatedElement(90.0, -120.0, t, R, SILICA, *_axial_rays(R, s1, s2, t, inside=0.3, centre=(15.0, 5.0)),
                       h=5.0, rings=6)
    i = el.free
    K, C, f = el.K[i][:, i], el.C[i][:, i], el.load[i]
    steady = np.zeros(el.basis.N)
    steady[i] = splu(K).solve(f)
    assert el.T @ el.gain == pytest.approx(steady, abs=1e-8*steady.max())
    dt, T = 1.0, np.zeros(len(i))
    lu = splu((C/dt + 0.5*K).tocsc())
    for n in range(1, 241):
        T = lu.solve(C @ T/dt - 0.5*(K @ T) + f)
        if n in (60, 240):
            a = el.gain*(1 - np.exp(-n*dt/el.tau))
            assert np.abs((el.T @ a)[i] - T).max() < 0.01*T.max()


def test_expansion_and_path_against_fermat():
    """Warmed evenly by 1 K the element scales by 1 + CTE about its seat. The
    path between two fixed points through the scaled element, minimized over
    the points on both surfaces, against surface_path()."""

    R1, R2, t, rim, n = 90.0, -120.0, 20.0, 40.0, 1.5
    s1, s2 = _sphere(R1), _sphere(R2)
    el = HeatedElement(R1, R2, t, rim, SILICA, *_axial_rays(rim, s1, s2, t), rings=12)
    U = el._expand(np.ones((el.basis.N, 1)))
    x = el.basis.doflocs[:, np.concatenate([el.basis.nodal_dofs[0], el.basis.edge_dofs[0]])]
    seat = t + s2(rim)
    assert U[:, :, 0] == pytest.approx(SILICA.cte*(x - np.array([[0.0], [0.0], [seat]])), abs=1e-6*rim*SILICA.cte)

    def path(v, A, B, a):
        """Object to image through the element scaled by 1 + a about the seat."""
        q, out = 1 + a, []
        for (y, s, z0) in ((v[0], s1, 0.0), (v[1], s2, t)):
            out.append(np.array([0.0, y, seat + q*(z0 + s(abs(y)/q) - seat)]))
        return np.linalg.norm(out[0] - A) + n*np.linalg.norm(out[1] - out[0]) + np.linalg.norm(B - out[1]), out

    A, a = np.array([0.0, -10.0, -60.0]), 1e-3      # (close: the path is a minimum)
    for yB in (-25.0, 5.0, 30.0):
        B = np.array([0.0, yB, 70.0])
        opl, pts = [], None
        for scale in (-a, a, 0.0):
            v = minimize(lambda v: path(v, A, B, scale)[0], [0.0, 0.0], method="Nelder-Mead",
                         options=dict(xatol=1e-7, fatol=1e-13)).x
            o, pts = path(v, A, B, scale)
            opl.append(o)
        d = [u/np.linalg.norm(u) for u in (pts[0] - A, pts[1] - pts[0], B - pts[1])]
        shifts = (d[0] - n*d[1])[None], (n*d[1] - d[2])[None]
        got = el.surface_path([p[None] for p in pts], shifts, U)[0, 0]
        assert got == pytest.approx((opl[1] - opl[0])/(2*a)*SILICA.cte, rel=2e-3)


def test_thermal_stress_index_of_a_disk():
    """A thin disk, warm in the middle: s_rr + s_tt = E CTE (<T> - T) (plane
    stress), so a ray along the axis sees (c1 + c2)/2 of it."""

    R, t = 50.0, 4.0
    el = HeatedElement(np.inf, np.inf, t, R, SILICA, *_axial_rays(R, _flat, _flat, t), rings=12)
    r = np.array([0.0, 0.3, 0.5, 0.7])*R
    ends = [np.column_stack([r, 0*r, 0*r + z]) for z in (0.0, t)]
    T = el.path_integral(*ends) @ el.gain/t
    mean = 0.5*T[0]        # of the parabola that falls to 0 at the rim
    want = 0.5*sum(SILICA.stress_index)*SILICA.youngs_modulus*SILICA.cte*(mean - T)*t
    got = el.stress_path(*ends) @ el.gain
    assert got == pytest.approx(want, abs=0.03*np.ptp(want))


def test_lens_heating_with_finite_elements():
    """One element of the KrF lens near the stop by finite elements: the
    dipole symmetry holds, the drift is close to the plate's and the surfaces
    carry a few per cent of it; the other elements do not change."""

    system = caldwell_krf_lens()
    ab = budget.SlitAberrations(system, [-11.0, 0.0, 11.0], y=(0.0,), terms=range(4, 17), N=10)
    fill = heating.pupil_fill(Illumination.dipole(0.9, 0.6, opening_angle=35.0, axis="x", n_samples=11))
    kw = dict(exposed_x=(-11.0, 11.0), n_field=(3, 1))
    plate = heating.LensHeating(system, ab, fill, **kw)
    fem = heating.LensHeating(system, ab, fill, fem=[14], fem_options=dict(rings=6), **kw)
    nt = len(ab.terms)
    vp, vf, vs = ((B[:, m.element_slice(14)] @ m.gain[m.element_slice(14)])[nt + 2:2*nt + 2]
                  for B, m in ((plate.B, plate), (fem.B, fem), (fem.B_surfaces, fem)))
    assert np.linalg.norm(vf - vp) < 0.3*np.linalg.norm(vp)
    assert 0.005 < np.linalg.norm(vs)/np.linalg.norm(vf) < 0.05
    assert abs(vf[2]) < 0.02*abs(vf[1])        # no Z6 under an x dipole
    a, b = plate.element_slice(5), fem.element_slice(5)
    assert fem.B[:, b] == pytest.approx(plate.B[:, a])
    T = fem.temperature(14, fem.steady_state(1.0), np.array([0.0, 200.0]), np.array([0.0, 0.0]))
    assert 0.003 < T[0] < 0.02 and np.isnan(T[1])
    bare = heating.Material(1.38, 2201.0, 740.0, 1.5e-5, 1e-3)
    with pytest.raises(ValueError):
        heating.LensHeating(system, ab, fill, material=bare, fem=[14], **kw)
