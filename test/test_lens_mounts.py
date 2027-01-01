"""Tests of pyoptics.lens_mounts."""

import numpy as np
import pytest

from pyoptics import lens_mounts as lm
from pyoptics import manipulators as mp

RIM = 50.0


@pytest.fixture(scope="module")
def fem():
    pytest.importorskip("skfem")
    return mp.ElementFEM(300.0, -250.0, 12.0, RIM, rings=8)


MOUNTS = [lm.clamped_ring(), lm.three_bipods(), lm.blade_ring(), lm.elastomer_ring(RIM), lm.seats_and_springs()]


def rms(d):
    return np.sqrt(np.mean(d.figure("front", 45.0)[2]**2))


@pytest.mark.parametrize("mount", MOUNTS, ids=lambda m: m.name)
def test_pads_carry_the_weight(fem, mount):
    d = mount.deform(fem, gravity=(0, 0, 1))
    w = fem.mass*mp.GRAVITY
    assert np.isclose(d.pad_forces[:, 2].sum(), -w, rtol=1e-6)
    if mount.relief is not None:
        assert np.allclose(d.pad_forces[:3, 2], -w*0.1/3, rtol=0.05)


def test_three_points_are_exactly_constrained(fem):
    base = np.zeros((3, 3))
    base[0, 2] = 1e-3
    d = lm.three_bipods().deform(fem, base=base)
    assert rms(d) < 1e-9 and np.abs(d.pad_forces).max() < 1e-4
    ring = np.zeros((24, 3))
    ring[0, 2] = 1e-3
    assert rms(lm.blade_ring().deform(fem, base=ring)) > 1e-6


def test_temperature(fem):
    hot = {m.name: rms(m.deform(fem, temperature=1.0)) for m in MOUNTS}
    assert hot["clamped ring"] > 100*hot["ring of 24 blades"]
    assert hot["elastomer ring"] < 1e-9        # athermal gap
    thick = lm.elastomer_ring(RIM, gap=1.2*lm.athermal_gap(RIM))
    assert rms(thick.deform(fem, temperature=1.0)) > hot["elastomer ring"]


def test_retardance_of_a_uniaxial_squeeze():
    pytest.importorskip("skfem")
    # disk under diametral line load: s_x - s_y = 8 F/(pi D t) at the centre
    D, t, F = 100.0, 6.0, 100.0
    fem = mp.ElementFEM(np.inf, np.inf, t, D/2, rings=12)
    d = fem.solve(forces=[(0.0, (-F, 0, 0), 1e-3), (np.pi, (F, 0, 0), 1e-3)])
    x, y, r = d.retardance()
    exact = mp.FUSED_SILICA_STRESS_OPTIC*8*F/(np.pi*D)
    assert np.isclose(r[np.argmin(np.hypot(x, y))], exact, rtol=0.05)


def test_ring_under_diametral_load():
    pytest.importorskip("skfem")
    # thin ring (Timoshenko): the loaded diameter shrinks by 0.149 F R^3/(E I)
    ring = lm.CellRing(97.0, 103.0, 10.0)
    F, R, inertia = 10.0, 100.0, 10.0*6.0**3/12
    d = ring.solve(forces=[(0.0, (-F, 0, 0), 1e-3), (np.pi, (F, 0, 0), 1e-3)])
    u = ring.motion_at(d, np.array([0.0, np.pi]))[:, 0]
    assert np.isclose(-u.sum(), 0.149*F*R**3/(lm.STEEL_E*inertia), rtol=0.03)


def test_mount_models():
    pytest.importorskip("build123d")
    for kind in ("bipods", "blades", "elastomer", "seats"):
        for part in lm.mount_model(kind, 300.0, -250.0, 14.0, RIM).values():
            for shape in part if isinstance(part, list) else [part]:
                assert shape.volume > 0
    with pytest.raises(ValueError):
        lm.mount_model("unknown", 300.0, -250.0, 14.0, RIM)


def test_three_point_mounts_ignore_the_actuators(fem):
    ring = lm.CellRing(RIM + 5.0, RIM + 19.0, 12.0)
    loads = [ring.tripod_load([0.05]*3), ring.lateral_load(0.05), ring.weight_load(fem.mass*mp.GRAVITY)]
    for d in loads:
        three, many = (rms(q.deform(fem, base=lambda t: ring.motion_at(d, t)))
                       for q in (lm.three_bipods(), lm.clamped_ring()))
        assert many > 1e-7 and three < 0.1*many


@pytest.fixture(scope="module")
def plate():
    pytest.importorskip("skfem")
    return mp.ElementFEM(np.inf, np.inf, 3.0, 60.0, nu=0.3, rings=8)


def test_free_plate_modes(plate):
    # Kirchhoff plate with a free edge, nu = 0.3: lambda^2 = 5.358 (two diameters), 9.003 (one circle)
    very_soft = [(q, (1e-3,)*3, (0, 0, 0), 1e-3) for q in (0, 2*np.pi/3, 4*np.pi/3)]
    f, V = plate.modes(very_soft, 9)
    D = plate.E*3.0**3/12/(1 - 0.3**2)
    exact = np.array([5.358, 5.358, 9.003])*np.sqrt(D/(plate.rho*3.0))/60.0**2/(2*np.pi)
    assert np.allclose(f[6:], exact, rtol=0.01) and f[5] < 2
    assert np.allclose(V.T @ (plate.M @ V), np.eye(9), atol=1e-6)


def test_rigid_mass(fem):
    m = fem.rigid_motions.T @ (fem.M @ fem.rigid_motions)
    assert np.allclose(np.diag(m)[:3], fem.mass, rtol=1e-3)


def test_gradient_through_the_thickness_bends_without_stress(plate):
    dT, h = 0.1, 3.0
    d = plate.solve(temperature=lambda x, y, z: dT*(z - h/2)/h)
    x, y, w = d.figure("front")
    bow = mp.FUSED_SILICA_CTE*dT/h*60.0**2/2
    assert np.isclose(np.ptp(w), bow, rtol=1e-3)
    assert np.isclose(d.rms("front", 50.0), bow*(50.0/60.0)**2/np.sqrt(12), rtol=0.01)
    assert np.abs(d.stress()[1]).max() < 1e-9


def test_radial_gradient_squeezes_the_centre(plate):
    # T = T0 (1 - r^2/R^2): sigma = -alpha E T0/4 in the centre
    d = plate.solve(temperature=lambda x, y, z: 0.1*(1 - (x**2 + y**2)/60.0**2))
    c, s = d.stress()
    k = np.argmin(np.hypot(c[0], c[1]))
    assert np.isclose(s[k, 0, 0], -mp.FUSED_SILICA_CTE*plate.E*0.1/4, rtol=0.03)


def test_index_change_of_a_uniform_temperature(plate):
    d = plate.solve(temperature=lambda x, y, z: 0.0*x + 1.0)
    e = d.with_index_change(1.5, 1e-5)
    assert np.allclose(e.surface("front")[2] - d.surface("front")[2], -1e-5/0.5*3.0)


def test_heat_through_a_plate():
    pytest.importorskip("skfem")
    p = mp.ElementFEM(np.inf, np.inf, 10.0, 50.0, rings=4)
    T = p.heat(10.0, lambda x, y, z: np.where(z < 5.0, 1.0, 0.0))
    q = 1/(1/10 + 0.01/mp.FUSED_SILICA_KAPPA + 1/10)       # two films and the glass in series
    assert np.allclose(T(np.zeros(3), np.zeros(3), np.array([0.0, 5.0, 10.0])), [1 - q/10, 0.5, q/10], atol=1e-6)


def test_eigenfrequencies(fem):
    soft = lm.elastomer_ring(RIM)
    f = soft.eigenfrequencies(fem)
    assert np.isclose(f[0], np.sqrt(soft.stiffness[:, 2].sum()/fem.mass)/(2*np.pi), rtol=1e-3)
    assert np.allclose(soft.modes(fem, 7)[0][:6], f, rtol=0.01)
    # a stiff lens on stiff pads is limited by the glass
    hard = lm.clamped_ring()
    assert hard.modes(fem, 2)[0][0] < 0.7*hard.eigenfrequencies(fem)[0]


def test_softest_mount(fem):
    p, q = lm.softest_mount(lambda d: lm.three_bipods(diameter=d), fem, 300.0, 0.1, 4.0)
    assert np.isclose(q.eigenfrequencies(fem)[0], 300.0, rtol=1e-4) and 0.1 < p < 4.0
    with pytest.raises(ValueError):
        lm.softest_mount(lambda d: lm.three_bipods(diameter=d), fem, 1e6, 0.1, 4.0)


def test_cell_on_actuators(fem):
    ring, q = lm.CellRing(RIM + 5.0, RIM + 19.0, 12.0), lm.elastomer_ring(RIM)
    fixed = q.eigenfrequencies(fem)[0]
    f = [q.on_cell(fem, ring, lm.tripod_supports(RIM + 14.0, actuator=k))[0] for k in (1e9, 1e3)]
    assert np.isclose(f[0], fixed, rtol=0.01) and f[1] < 0.9*fixed


def test_half_sine_response():
    peak = [np.abs(lm.half_sine_response(x, 1.0, 1e-6)).max() for x in (0.05, 0.81, 50.0)]
    assert np.allclose(peak, [4*0.05, 1.768, 1.0], rtol=0.02)     # impulse, resonance, static


def test_vibration_amplitude():
    # integral of the transfer function of an oscillator over a white spectrum
    f = np.linspace(0, 3000, 300001)
    w0, w, zeta = 2*np.pi*100.0, 2*np.pi*f, 0.05
    H2 = 1/((w0**2 - w**2)**2 + (2*zeta*w0*w)**2)
    assert np.isclose(lm.vibration_amplitude(100.0, 2.0, zeta), np.sqrt(2.0*H2.sum()*f[1]), rtol=1e-2)


def test_shock(fem):
    q = lm.three_bipods()
    slow = q.shock(fem, 10.0, 0.2, (0, 0, 1))
    w = fem.mass*mp.GRAVITY
    assert np.isclose(-slow.pad_forces[:, :, 2].sum(axis=1).min(), 10*w, rtol=0.01)
    fast = q.shock(fem, 10.0, 0.8/q.eigenfrequencies(fem)[0], (1, 0, 0))
    still = q.shock(fem, 10.0, 0.2, (1, 0, 0))
    assert 1.5 < fast.peak_force/still.peak_force < 1.8
    assert np.linalg.eigvalsh(fast.worst.stress()[1]).max() > 0


def test_bonded_pad():
    pytest.importorskip("skfem")
    small, large = lm.BondedPad((6.0, 6.0), cell=1.0), lm.BondedPad((12.0, 12.0), cell=1.0)
    assert np.isclose(small.tension[1], small.tension[2], rtol=1e-3)
    assert np.all(large.tension < small.tension)
    assert small.tension[1]*36 > 1.5           # the peak behind the pad exceeds the mean shear
    assert np.isclose(small.peak(np.array([0.0, -2.0, 0.0])), 2*small.tension[1])
    # a very soft layer pulls evenly: the tension is the force over the area
    even = lm.BondedPad((12.0, 12.0), glue_E=5.0, fillet=0.1, cell=1.0)
    assert 0.95 < even.tension[0]*11.9**2 < 1.3


def test_plot_mesh(plate):
    plt = pytest.importorskip("matplotlib.pyplot")
    fig, axes = plt.subplots(1, 2)
    ax = lm.plot_mesh(axes[0], plate.mesh, marks=[(lambda x, y, z: x > 0, "red")])
    assert ax.name == "3d"
    lm.plot_mesh(axes[1], lm.BondedPad(cell=2.0).mesh)
    plt.close(fig)


def test_energy_shares(fem):
    for q in (lm.three_bipods(), lm.elastomer_ring(RIM)):
        f, V = q.modes(fem, 6)
        e = q.energy_shares(fem, f, V)
        assert np.allclose(e.sum(axis=1), 1) and e.min() > -1e-9
    assert e[0, 2] > 0.95           # silicone: the lens bounces, the bond is sheared along the axis
    e = lm.clamped_ring().energy_shares(fem, *lm.clamped_ring().modes(fem, 1))
    assert e[0, 3] > 0.5            # a clamped lens bends itself


def test_bipods_at_the_magic_angle_are_equally_stiff():
    lateral, axial = lm.three_bipods(spread_deg=np.degrees(np.arctan(np.sqrt(2)))).total_stiffness()
    assert np.isclose(lateral, axial, rtol=0.01)


def test_pad_dipole(fem):
    small = lm.pad_dipole((0.5, 0.5), 1e-5, glue_shear=1000.0)[0]
    assert np.isclose(small, 1000.0*1e-5*0.5**3/(12*0.1)*0.5, rtol=0.01)
    large = lm.pad_dipole((1000.0, 8.0), 1e-5)[0]
    assert np.isclose(large, lm.STEEL_E*3.0*8.0*1e-5*1000.0, rtol=0.05)
    q = lm.three_bipods()
    steel, invar = (rms(q.pad_expansion(fem, pad_cte=c)) for c in (lm.STEEL_CTE, lm.INVAR_CTE))
    assert 0 < invar < 0.1*steel
