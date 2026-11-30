"""Tests of pyoptics.fifth_order (System.fifth_order()): fourth order parts
against the Seidel sums, sums against the real ray wavefront, symmetry of
a monocentric mirror."""

import numpy as np
import pytest

from pyoptics import raytrace as rt
from pyoptics.fifth_order import fifth_order


def _singlet():
    s = [rt.Surface(50.0, 5.0, n_after=1.6, semi_diameter=12),
         rt.Surface(-200.0, 10.0, n_after=1.0, semi_diameter=12),
         rt.Surface(np.inf, 80.0, semi_diameter=10)]
    return rt.System(s, 2, 550e-6, field_angle=np.radians(10)).at_paraxial_focus()


def _mirror():
    """Spherical mirror with the stop at its centre of curvature."""

    s = [rt.Surface(np.inf, 100.0, semi_diameter=10),
         rt.Surface(-100.0, -50.0, mirror=True, semi_diameter=30)]
    return rt.System(s, 0, 550e-6, field_angle=np.radians(5)).at_paraxial_focus()


def _finite_triplet():
    s = [rt.Surface(22.0, 3.5, material=(1.62, 60.3), semi_diameter=8),
         rt.Surface(-435.0, 4.0, n_after=1.0, semi_diameter=8),
         rt.Surface(-22.0, 1.0, material=(1.62, 36.4), semi_diameter=6),
         rt.Surface(20.0, 4.0, n_after=1.0, semi_diameter=6),
         rt.Surface(80.0, 3.0, material=(1.62, 60.3), semi_diameter=7),
         rt.Surface(-18.0, 40.0, n_after=1.0, semi_diameter=7)]
    return rt.System(s, 3, 550e-6, object_distance=300.0, object_height=20.0).at_paraxial_focus()


def _axial_fit(system):
    """W020, W040, W060 of the real on-axis OPD (waves)."""

    s = system.copy()
    s.ray_aiming = False
    py = np.linspace(0.02, 0.5, 40)
    b = s.trace_pupil(0.0, 0*py, py, clip=False)
    c = s.trace_pupil(0.0, 0.0, 0.0, clip=False)
    W = s._opd(b, c)/s.wavelength
    r2 = py**2
    A = np.stack([r2**k for k in range(1, 8)], axis=-1)

    return np.linalg.lstsq(A, W, rcond=None)[0][:3]


@pytest.mark.parametrize("make", [_singlet, _mirror, _finite_triplet])
def test_fourth_order_is_seidel(make):
    system = make()
    f = system.fifth_order()
    W = system.seidel().W
    np.testing.assert_allclose(f.W4, W, rtol=0, atol=1e-5*np.abs(W).max())
    np.testing.assert_allclose(f.total4, W.sum(axis=0), rtol=0, atol=1e-5*np.abs(W).max())
    assert np.abs(f.W2).max() < 1e-6*np.abs(W).max()
    assert f.W.shape == (len(system.surfaces), 9)
    np.testing.assert_allclose(f.total, f.W.sum(axis=0))


@pytest.mark.parametrize("make", [_singlet, _mirror, _finite_triplet])
def test_spherical_aberration_against_real_rays(make):
    system = make()
    f = fifth_order(system)
    W020, W040, W060 = _axial_fit(system)
    assert abs(W020) < 1e-4
    assert f.total4[0] == pytest.approx(W040, rel=1e-6)
    assert f.total[0] == pytest.approx(W060, rel=1e-3, abs=1e-6)


def test_monocentric_mirror_has_no_coma_terms():
    # stop at the centre of curvature: every chief ray is an axis of symmetry
    f = _mirror().fifth_order()
    t = dict(zip(f.names, f.total))
    for name in ("W151", "W333", "W331", "W511"):
        assert abs(t[name]) < 1e-4
    assert abs(t["W060"]) > 1e-3


def test_scale_independence_and_field_scaling():
    system = _singlet()
    a = system.fifth_order(scale=0.2)
    b = system.fifth_order(scale=0.3)
    np.testing.assert_allclose(a.total, b.total, rtol=2e-3, atol=1e-4)
    # at half the field angle (by slope), W_ijk goes with H**i
    half = system.fifth_order(field=np.arctan(0.5*np.tan(system.max_field)))
    powers = np.array([0, 1, 2, 2, 3, 3, 4, 4, 5])
    np.testing.assert_allclose(half.total, b.total*0.5**powers, rtol=1e-4, atol=1e-6)


def test_needs_a_field_and_a_centred_system():
    system = _singlet()
    with pytest.raises(ValueError, match="field"):
        system.fifth_order(field=0.0)
    tilted = system.copy()
    tilted.surfaces[0].tilt = (0.01, 0.0, 0.0)
    with pytest.raises(NotImplementedError):
        tilted.fifth_order()
