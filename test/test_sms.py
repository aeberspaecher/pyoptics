"""Tests of the SMS construction (pyoptics.sms)."""

import numpy as np
import pytest

from pyoptics import raytrace as rt
from pyoptics import sms
from pyoptics.delano import DelanoDiagram, thicken


def _fan_pv(system, field, N=33):
    """Peak to valley of the OPD (waves) along the meridional pupil diameter."""

    W = system.opd(field, N=N)[2][:, N//2]
    return np.nanmax(W) - np.nanmin(W)


def _replace(system, design, first, second, how, fit=None):
    new = system.copy()
    for k, surface in [(first, 1), (second, 2)]:
        o = new.surfaces[k]
        kw = {a: getattr(o, a) for a in ("thickness", "material", "n_after", "semi_diameter",
                                         "label")}
        if how == "profile":
            new.surfaces[k] = design.profile_surface(surface, **kw)
        else:
            new.surfaces[k] = design.surface(surface, fit[k], 30, **kw)
    return new


@pytest.mark.parametrize("point", [True, False])
@pytest.mark.parametrize("outgoing", [True, False])
def test_wavefront_solve(point, outgoing):
    rng = np.random.default_rng(1)
    w = (sms.Wavefront(point=(50.0, -3.0), n=1.3) if point
         else sms.Wavefront(angle=0.1, n=1.3))
    X = rng.normal(size=(20, 2))*[2.0, 3.0] + [20.0, 0.0]
    a = rng.uniform(-0.3, 0.3, 20)
    d = np.stack([np.cos(a), np.sin(a)], axis=-1)
    s_true = rng.uniform(1.0, 10.0, 20)
    opl = w.opl_to if outgoing else w.opl_from
    R = 1.5*s_true + opl(X + s_true[:, None]*d)
    s = w.solve(X, d, 1.5, R, outgoing)
    assert np.allclose(1.5*s + opl(X + s[:, None]*d), R, rtol=0, atol=1e-10)


def test_refraction_and_normal():
    d = np.array([[np.cos(0.3), np.sin(0.3)]])
    N = np.array([[1.0, 0.2]])/np.hypot(1.0, 0.2)
    d2 = sms.refract(d, N, 1.0, 1.7)
    assert np.allclose(np.linalg.norm(d2), 1.0)
    # Snell's law: tangential components of n d agree
    t = np.array([-N[0, 1], N[0, 0]])
    assert np.isclose(1.0*d[0] @ t, 1.7*d2[0] @ t)
    assert np.allclose(sms.normal_between(d, d2, 1.0, 1.7), N)


def _singlet(infinite):
    s1 = rt.Surface(30.0, 4.0, n_after=1.6, semi_diameter=6.0)
    s2 = rt.Surface(-200.0, 45.0, n_after=1.0, semi_diameter=7.0)
    if infinite:
        system = rt.System([s1, s2], 0, 550e-6, field_angle=np.radians(5.0),
                           entrance_pupil_radius=5.0)
    else:
        system = rt.System([s1, s2], 0, 550e-6, object_distance=150.0, object_height=5.0,
                           entrance_pupil_radius=5.0)
    return system.at_paraxial_focus()


@pytest.mark.parametrize("infinite", [True, False])
def test_singlet_design_points_are_perfect(infinite):
    system = _singlet(infinite)
    field = system.max_field*0.7
    d = sms.SMSDesign.from_system(system, 0, 1, field)
    # the vertex curvature of S1 stays close to that of the start
    assert abs(d.c1 - system.surfaces[0].c) < 0.1*abs(system.surfaces[0].c)
    exact = _replace(system, d, 0, 1, "profile")
    for f in (field, -field):
        assert _fan_pv(exact, f) < 1e-3
    # sagittal rays are not part of the 2D construction:
    assert exact.rms_opd(field) > 0.05
    # the start is much worse along the same fan
    assert _fan_pv(system, field) > 1.0


def test_from_system_with_fixed_surfaces_keeps_first_order():
    """10x/0.25 objective of two singlets from a Delano layout; S1 and S2
    are the outer surfaces, with the inner surfaces and the stop between."""

    h = 0.9
    layout = DelanoDiagram([h, h, -0.3, -10*h], [0, 1.5, 3.5, 0], -0.25*h).with_length(195.0)
    start = thicken(layout, 546.1e-6, (1.694, 54.7), [2.5, 3.0], [-1.0, 0.5], length=195.0,
                    margin=1.3)
    d = sms.SMSDesign.from_system(start, 0, 4, 0.5*h)
    assert len(d.fixed.surfaces) == 2  # the stop (a dummy plane) is skipped
    assert abs(d.c1 - start.surfaces[0].c) < 0.01
    fit = _replace(start, d, 0, 4, "fit", {0: 3.3, 4: 6.2})
    p0, p1 = start.paraxial(), fit.paraxial()
    assert abs(p1.efl/p0.efl - 1) < 0.01
    assert abs(p1.magnification/p0.magnification - 1) < 0.01
    assert _fan_pv(fit, 0.5*h) < 0.02
    assert fit.rms_opd(0.0) < 0.3*start.rms_opd(0.0)


def test_surface_fit_and_errors():
    system = _singlet(False)
    d = sms.SMSDesign.from_system(system, 0, 1, 3.0)
    s = d.surface(1, 5.0, 20, thickness=4.0)
    r = np.linspace(0, 5.0, 50)
    assert np.max(abs(s.sag(r**2) - d.sag(1, r))) < 1e-5
    assert s.thickness == 4.0
    with pytest.raises(ValueError):
        d.surface(1, 10*d.max_height(1))
    with pytest.raises(ValueError):
        sms.Wavefront()
    with pytest.raises(ValueError):
        sms.SMSDesign(sms.Wavefront(point=(0, 1)), sms.Wavefront(point=(100, -1)), 1.0, 1.5,
                      1.6, 1.0, 10.0, 14.0, 0.0)
