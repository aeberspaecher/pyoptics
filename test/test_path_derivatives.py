"""Path changes by small errors (`path_derivatives`) against complete ray
traces of the changed lens."""

import numpy as np
import pytest

from pyoptics import lens_optimization as lo
from pyoptics import raytrace as rt
from pyoptics import tolerancing as tol

FIELDS = [0.0, (0.5, 0.8)]


def _krf():
    s = rt.aspheric_krf_lens(15, 8)
    s.ray_aiming = True

    return s


def _mirrors():
    # classical Cassegrain telescope: f = 1200, infinite object
    f, f1, back = 1200.0, 400.0, 50.0
    m = f/f1
    d = (f - back)/(m + 1)              # distance of the mirrors
    p = f1 - d
    return rt.System([rt.Surface(-2*f1, -d, mirror=True, conic=-1.0, semi_diameter=60.0),
                      rt.Surface(-2*m*p/(m - 1), m*p, mirror=True, conic=-((m + 1)/(m - 1))**2)],
                     stop_index=0, wavelength=5e-4, field_angle=1e-3)


def _compare(s, tolerances, compensators, rtol, fields=FIELDS):
    J = []
    for jac in ("paths", "2-point"):
        a = tol.ToleranceAnalysis(s, tolerances, tol.WavefrontErrors(fields, N=8), compensators, jac=jac)
        if jac == "paths":
            assert not a._analytic()[1].any()
        J.append(np.hstack([a.linear_model().J, a.C]))
    scale = np.linalg.norm(J[1], axis=0)
    assert np.all(scale > 0)
    assert np.all(np.linalg.norm(J[0] - J[1], axis=0) < rtol*scale)


def test_all_kinds_of_errors_of_a_lithography_lens():
    s = _krf()
    a, b = s.elements()[7]
    limits = dict(fringes=0.5, irregularity=0.05, thickness=2e-3, air=2e-3, shift=1e-3, index=1e-6,
                  inhomogeneity=5e-7, decenter=1e-3, tilt=5e-6, wedge=5e-6)
    tolerances = tol.element_tolerances(s, elements=[(a, b), s.elements()[8]], **limits)
    tolerances += [tol.InnerCentration(0, 1e-3, "x"), tol.AxialShift(0, 1, 1e-3), tol.Thickness(0, 1e-3)]
    compensators = [lo.Thickness(-1), tol.ImageTilt("x"), tol.ImageTilt("y"), lo.AirSpace(a, b),
                    tol.LateralShift(a, b, "x"), tol.ElementTilt(a, b, "y"),
                    tol.SurfaceFigure(a, 100.0, 12), tol.SurfaceFigure(0, 60.0, 7)]
    _compare(s, tolerances, compensators, 2e-3)


def test_mirrors_and_infinite_object():
    s = _mirrors()
    tolerances = [tol.Decenter(1, 1, 0.1, "y"), tol.Tilt(1, 1, 1e-4, "x"), tol.Thickness(0, 1e-4),
                  tol.Irregularity(0, 0.02, 100.0, 5)]
    # close to the axis: the field curvature times the shift of the beam is left out
    _compare(s, tolerances, [lo.Thickness(-1)], 2e-3, fields=[0.0, (0.0, 0.01)])


def test_uncovered_changes_get_differences():
    s = _krf()
    analysis = tol.ToleranceAnalysis(s, [tol.Decenter(2, 3, 1e-3)], tol.SpotErrors([0.0]), jac="paths")
    reference = tol.ToleranceAnalysis(s, [tol.Decenter(2, 3, 1e-3)], tol.SpotErrors([0.0]))
    assert np.allclose(analysis.linear_model().J, reference.linear_model().J)
    paths = tol.WavefrontErrors([0.0], N=6).path_derivatives(s)
    other = s.copy()
    other.wavelength *= 1.001
    assert paths.path_change(other) is None
    assert np.all(paths.path_change(s.copy()) == 0)
    with pytest.raises(ValueError):
        tol.ToleranceAnalysis(s, [], tol.WavefrontErrors(), jac="path")


def test_surface_figure():
    s = _krf()
    v = tol.SurfaceFigure(3, 50.0, 9)
    assert v.get(s) == 0
    v.set(s, 1e-5)
    v.set(s, 3e-5)
    assert v.get(s) == pytest.approx(3e-5)
    assert s.surfaces[3].departure(np.array([0.0]), np.array([0.0]))[0] == pytest.approx(3e-5)
    with pytest.raises(ValueError):
        tol.SurfaceFigure(3, 50.0, 1)
