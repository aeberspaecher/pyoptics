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
