"""Tests of pyoptics.manipulators."""

import numpy as np
import pytest

from pyoptics import manipulators as mp
from pyoptics import raytrace as rt


def test_tripod_motion():
    R = 150.0
    m = mp.StrutMechanism.tripod(R)
    z, rx, ry = m.motion([1e-3, 0, 0])
    assert np.allclose([z, rx, ry], [1e-3/3, 2e-3/(3*R), 0], atol=1e-15)
    assert np.allclose(m.strokes({"z": 0.2}), 0.2)
    with pytest.raises(ValueError):
        m.strokes({"x": 1.0})


@pytest.mark.parametrize("m", [mp.StrutMechanism.hexapod(170, 160, 60), mp.StrutMechanism.bipods(150, 60)])
def test_six_struts_control_all_motions(m):
    J = m.full_jacobian()/np.array([1, 1, 1, 150, 150, 150])
    s = np.linalg.svd(J, compute_uv=False)
    assert s[0]/s[-1] < 5
    motion = np.array([1e-3, -2e-3, 3e-3, 1e-5, 2e-5, -1e-5])
    assert np.allclose(m.motion(m.strokes(motion)), motion)
    # strokes against the exact change of the strut lengths
    p1 = m.points + mp.rigid_displacement(m.points, motion)
    exact = np.linalg.norm(p1 - m.base, axis=1) - np.linalg.norm(m.points - m.base, axis=1)
    assert np.allclose(m.strokes(motion), exact, atol=1e-6)


def test_hexapod_with_legs_in_axial_planes_is_singular():
    s = mp.StrutMechanism.hexapod(170, 160, 60, platform_gap_deg=100).singular_values()
    assert s[-1] < 1e-9*s[0]


def test_leaf_spring_shortening():
    # integral of w'^2/2 over the S shape of a clamped-guided beam
    L, s = 30.0, 0.01
    x = np.linspace(0, L, 20001)
    slope = 6*s/L*(x/L - (x/L)**2)
    exact = np.sum(0.5*(slope[1:]**2 + slope[:-1]**2)/2*np.diff(x))
    assert np.isclose(mp.parallel_spring_guide(L, s)["shortening"], exact, rtol=1e-6)
    assert np.isclose(exact, 2e-6, rtol=1e-6)


def test_tangential_blades_turn_the_lens():
    x, y, rz = mp.tangential_blade_parasitics([0.05]*3, 40.0, 60.0)
    assert np.hypot(x, y) < 1e-15 and np.isclose(rz, 0.6*0.05**2/40/60)
    assert np.hypot(*mp.tangential_blade_parasitics([0.05, 0, 0], 40.0, 60.0)[:2]) > 1e-6


def _singlet():
    # the stop is a plane of its own, so that the element can move against it
    return rt.System([rt.Surface(np.inf, 5.0, n_after=1.0, semi_diameter=8),
                      rt.Surface(80.0, 6.0, material=lambda w: 1.5, semi_diameter=12),
                      rt.Surface(-120.0, 90.0, n_after=1.0, semi_diameter=12)], 0, 550e-6,
                     field_angle=0.03, entrance_pupil_radius=8.0)


def test_surface_turned_about_its_centre_does_nothing():
    s = _singlet()
    a = 1e-3
    whole = mp.move_element(s.copy(), 1, 2, "rx", a, pivot=80.0)
    # only the back surface is left as moved: the first one maps onto itself
    back = s.copy()
    for k in ("tilt", "decenter"):
        setattr(back.surfaces[2], k, getattr(whole.surfaces[2], k))
    zw, zb, z0 = (q.zernike(0.0, 9, 24) for q in (whole, back, s))
    assert np.abs(zw - z0)[1:].max() > 1e-3
    assert np.allclose(zw[1:], zb[1:], atol=2e-3*np.abs(zw - z0)[1:].max())


def test_pivot_shift_is_a_decentre():
    s = _singlet()
    kw = dict(n_terms=9, N=24)
    mid = mp.element_jacobian(s, 1, 2, [0.0, 1.0], ("y", "rx"), pivot=0.0, **kw)
    off = mp.element_jacobian(s, 1, 2, [0.0, 1.0], ("rx",), pivot=25.0, **kw)[0]
    assert np.allclose(off, mid[1] + 25.0*mid[0], atol=1e-3*np.abs(off).max())


def test_alvarez_and_rotating_plates():
    x, y = np.meshgrid(np.linspace(-5, 5, 11), np.linspace(-5, 5, 11))
    A, d = 1e-4, 0.3
    t = mp.alvarez_thickness(x, y, A, d)
    assert np.allclose(t - t[5, 5], -mp.alvarez_power(A, d, 1.5)*(x**2 + y**2)/2/0.5)
    z5, z6 = mp.astigmatism_pair(0.1, np.deg2rad(20), np.deg2rad(-20))
    assert np.isclose(z5, 0.2*np.cos(np.deg2rad(40))) and np.isclose(z6, 0)
    assert np.allclose(mp.astigmatism_pair(0.1, 0.0, np.pi/2), 0)


def test_greedy_selection():
    gain = [1.0, 5.0, 4.0]
    chosen, scores, costs = mp.greedy_selection(lambda c: 10 - sum(gain[i] for i in c), 3,
                                                cost=[1, 5, 2], budget=3)
    assert chosen == [2, 0] and scores == [10, 6, 5] and costs == [0, 2, 3]


def test_fem_plate():
    pytest.importorskip("skfem")
    a, h, r = 60.0, 3.0, 50.0
    fem = mp.ElementFEM(np.inf, np.inf, h, a, rings=6)
    d = fem.solve(supports=[(0.0, "z", 7.0, "back")], gravity=(0, 0, 1))
    x, y, dz = d.surface("front")
    w = mp.plate_deflection_simply_supported(a, h)
    assert np.isclose(dz[np.argmin(np.hypot(x, y))], w, rtol=0.02)
    rim = [(np.deg2rad(q), (0, 0, f), 1e-3) for q, f in ((0, 1), (180, 1), (90, -1), (270, -1))]
    z = fem.solve(forces=rim).zernike("front", r)
    A, B = mp.plate_astigmatism(1.0, a, h)
    assert np.isclose(z[4], A*r**2 + 0.75*B*r**4, rtol=0.02)
    assert np.abs(z[[3, 5, 8]]).max() < 0.01*z[4]
    with pytest.raises(ValueError):
        fem.solve(forces=rim[:1])


def test_deformed_system_adds_the_sag_change():
    pytest.importorskip("skfem")
    s = _singlet()
    fem = mp.ElementFEM(80.0, -120.0, 6.0, 14.0, rings=6)
    rim = [(np.deg2rad(q), (0, 0, f), 1e-3) for q, f in ((0, 1), (180, 1), (90, -1), (270, -1))]
    d = fem.solve(forces=rim)
    out = mp.deformed_system(s, 1, 2, d)
    assert dict(out.surfaces[1].zernike)[5] == d.zernike("front", 12.0)[4]
    assert np.abs(d.zernike("front", 12.0)[:3]).max() < 0.02*d.zernike("front", 12.0)[4]
    # a clear aperture much smaller than the rim still gives a clean fit
    z = d.zernike("front", 5.0)
    assert np.abs(np.delete(z, 4)[1:]).max() < 0.05*z[4]
    assert abs(out.zernike(0.0, 9, 24) - s.zernike(0.0, 9, 24))[4] > 0


def test_rigid_motion_of_an_element_as_a_deformation():
    # the sag change of curved surfaces needs the in-plane displacements:
    # a rigidly moved element must act like move_element()
    pytest.importorskip("skfem")
    s = _singlet()
    fem = mp.ElementFEM(80.0, -120.0, 6.0, 14.0, rings=8)
    base = s.zernike(0.0, 16, 24)
    for dof, value in (("y", 1e-3), ("rx", 1e-5), ("z", 1e-3)):
        motion = value*np.eye(6)[mp.DOFS.index(dof)]
        d = mp.ElementDeformation(fem, mp.rigid_displacement(fem.mesh.p.T, motion).T)
        assert np.allclose(d.rigid_motion(), motion, atol=1e-12)
        bent = mp.deformed_system(s, 1, 2, d).zernike(0.0, 16, 24) - base
        moved = mp.move_element(s.copy(), 1, 2, dof, value, pivot=0.0).zernike(0.0, 16, 24) - base
        assert np.abs(moved).max() > 1e-4
        assert np.allclose(bent[1:], moved[1:], atol=0.01*np.abs(moved[1:]).max())
        still = mp.deformed_system(s, 1, 2, d, rigid=False).zernike(0.0, 16, 24) - base
        assert np.abs(still).max() < 1e-6*np.abs(moved).max() + 1e-9
    # a sphere that turns about its centre of curvature keeps its sag
    turn = mp.rigid_displacement(fem.mesh.p.T - [0, 0, 80.0], (0, 0, 0, 1e-5, 0, 0)).T
    d = mp.ElementDeformation(fem, turn)
    assert np.abs(d.surface("front")[2]).max() < 1e-12 < np.abs(d.surface("back")[2]).max()
    # an index change is a figure, not a motion of the glass
    d = mp.ElementDeformation(fem, turn, thermal=(lambda x, y, z: 1e-3*x, 0.0)).with_index_change(1.5, 1e-5)
    assert np.allclose(d.without_rigid_motion().surface("front")[2], d.path_figure, atol=1e-12)


def test_stress_index():
    """Evenly strained glass against the strain-optical constants: n_i =
    n - n^3/2 (p11 e_i + p12 (e_j + e_k)); pure bending cancels."""

    pytest.importorskip("skfem")
    n, t = 1.4585, 8.0
    plate = mp.ElementFEM(np.inf, np.inf, t, 30.0, rings=6)
    e = np.array([3e-6, -1e-6, 2e-6])
    u = np.zeros(plate.basis.N)
    for q in range(3):
        u[plate._component[q]] = e[q]*plate.basis.doflocs[q, plate._component[q]]
    d = mp.ElementDeformation(plate, e[:, None]*plate.mesh.p, u)
    p11, p12 = 0.121, 0.270
    dn = [-n**3/2*(p11*e[i] + p12*(e.sum() - e[i])) for i in (0, 1)]
    got = d.with_stress_index(n).path_figure
    assert got == pytest.approx(-np.mean(dn)*t/(n - 1), rel=0.03)
    # twice the strain, twice the index change; it stays when the element is aligned again
    assert d.scaled(2.0).with_stress_index(n).without_rigid_motion().path_figure == pytest.approx(2*got, rel=1e-9)

    # bending: u_x = -z' x/rho with z' from the middle plane
    x, y, z = plate.basis.doflocs
    u = np.zeros(plate.basis.N)
    for q, v in enumerate((x, y)):
        u[plate._component[q]] = (-(z - t/2)*v*1e-7)[plate._component[q]]
    bent = mp.ElementDeformation(plate, 0*plate.mesh.p, u)
    assert np.abs(bent.with_stress_index(n).path_figure).max() < 0.05*t*4e-7*4.2e-6*plate.E/(n - 1)


def test_cad_models():
    pytest.importorskip("build123d")
    lens = (300.0, -250.0, 14.0, 50.0)
    for model in (mp.tripod_cell_model(*lens), mp.lateral_stage_model(*lens), mp.hexapod_model(*lens)):
        for part in model.values():
            for shape in part if isinstance(part, list) else [part]:
                assert shape.volume > 0
