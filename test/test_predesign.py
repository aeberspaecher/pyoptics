"""Tests for pyoptics.predesign (notebook 417, thin-lens predesign)."""

import warnings

import numpy as np
import pytest

from pyoptics import predesign as pd
from pyoptics import lens_optimization as lo
from pyoptics.materials import LAMBDA_F, LAMBDA_C, LAMBDA_d

SK16, F2 = lo.GLASSES["N-SK16"], lo.GLASSES["N-F2"]
WL_d = LAMBDA_d*1e-6


def triplet(stop=(1, 3.0), od=np.inf, shapes=(0.7, -0.3, 1.5), wavelength=WL_d):
    field = np.radians(15) if np.isinf(od) else 20.0
    aperture = 5.0 if np.isinf(od) else 0.02
    return pd.ThinLenses([1/40, -1/20, 1/35], [8.0, 6.0], [SK16, F2, SK16], wavelength, stop=stop,
                         object_distance=od, field=field, aperture=aperture, shapes=shapes)


@pytest.mark.parametrize("stop", [(1, 3.0), 1, (-1, 5.0), (2, 4.0)])
@pytest.mark.parametrize("od", [np.inf, 300.0])
def test_sums_match_zero_thickness_raytrace(stop, od):
    # the colour band is centred on the design wavelength, as chromatic_seidel() takes it
    wl = (LAMBDA_F + LAMBDA_C)/2*1e-6
    tl = triplet(stop, od, wavelength=wl)
    s0 = tl.system(thickness=0)
    a, b = tl.seidel(), s0.seidel()
    assert np.allclose(a.total, b.total, rtol=0, atol=1e-12*np.max(np.abs(b.total)))
    assert np.allclose(a.S.sum(axis=0), a.total)
    c = s0.chromatic_seidel((LAMBDA_C - LAMBDA_F)*1e-6).total
    assert np.allclose(a.chromatic, c, rtol=1e-9, atol=1e-15)
    p, q = tl.paraxial(), s0.paraxial()
    assert p.efl == pytest.approx(q.efl, rel=1e-12)
    assert p.lagrange == pytest.approx(q.lagrange, rel=1e-12)


@pytest.mark.parametrize("od", [np.inf, 300.0])
def test_thick_system_keeps_first_order_and_round_trips(od):
    tl = triplet(od=od)
    p = tl.paraxial()
    s = tl.system(thickness=[4.0, 1.5, 4.0])
    q = s.paraxial()
    assert q.efl == pytest.approx(p.efl, rel=1e-12)
    assert q.image_height == pytest.approx(p.image_height, rel=1e-12)
    back = pd.ThinLenses.from_system(s)
    assert np.allclose(back.powers, tl.powers, rtol=1e-12)
    assert np.allclose(back.spaces, tl.spaces, rtol=1e-12)
    assert np.allclose(back.shapes, tl.shapes, rtol=1e-12)
    assert back.stop == tl.stop
    assert back.aperture == pytest.approx(tl.aperture, rel=1e-12)


def test_singlet_formulas():
    for od in (np.inf, 150.0, 60.0):
        for X in (-2.0, 0.0, 0.7, 3.0):
            tl = pd.ThinLenses([1/50], [], 1.6, WL_d, object_distance=od,
                               field=0.2 if np.isinf(od) else 10.0,
                               aperture=6.0 if np.isinf(od) else 0.05, shapes=X)
            p = tl.paraxial()
            Y = pd.conjugate_factor(p.u_in[0], p.u_out[0])
            a = tl.seidel().total
            b = np.array(pd.singlet_seidel(1/50, 1.6, X, Y, p.y[0], p.lagrange))
            assert np.allclose(a, b, rtol=1e-10, atol=1e-14)
    # least spherical aberration: the vertex of the parabola
    X0 = pd.least_spherical_shape(1.6, -1.0)
    S = [pd.singlet_seidel(1/50, 1.6, X, -1.0)[0] for X in (X0 - 0.1, X0, X0 + 0.1)]
    assert S[1] < S[0] and S[1] < S[2]
    assert pd.least_spherical_shape(1.5, -1.0) == pytest.approx(5/7)


def test_quadratics_are_exact():
    tl = triplet()
    Q = tl.seidel_quadratics()
    X = np.array([2.3, -1.7, 0.4])
    sd = tl.copy(shapes=X).seidel()
    pred = Q[:, :, 0]*X[:, None]**2 + Q[:, :, 1]*X[:, None] + Q[:, :, 2]
    assert np.allclose(pred, np.column_stack([sd.S, sd.C]), rtol=1e-9, atol=1e-15)
    assert np.allclose(Q[:, [3, 5, 6], :2], 0.0, atol=1e-15)   # Petzval and colour: no bending


def test_cooke_triplet_from_third_order():
    EPD, EFL = 50/4.5, 50.0
    tl = pd.ThinLenses([1/25, -1/12, 1/22], [6.0, 6.0], [SK16, F2, SK16], WL_d, stop=(1, 2.0),
                       field=np.radians(20.0), aperture=EPD/2)
    targets = dict(efl=EFL, SI=0, SII=0, SIII=0, SV=0, CL=0, CT=0, petzval=(0.0045, 1e-4))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sols = pd.solve(tl, targets, vary=("shapes", "powers", "spaces"), starts=12, rng=1,
                        bounds={"spaces": (1.5, 20.0)}, regularization=1e-3)
    exact = [s for s in sols if max(abs(r) for r in s.residuals.values()) < 0.1]
    assert len(exact) == 2            # the two classic solutions
    for s in exact:
        v = s.lenses.values()
        assert v["efl"] == pytest.approx(EFL, rel=1e-4)
        assert s.lenses.powers[0] > 0 > s.lenses.powers[1] and s.lenses.powers[2] > 0
    # thickened, they keep the focal length
    sys = exact[0].lenses.system(thickness=[4.0, 1.5, 4.0])
    assert sys.paraxial().efl == pytest.approx(EFL, rel=1e-4)


def test_shapes_only_and_thick_correction():
    # powers and spaces of a third-order Cooke triplet (f = 50 mm, F/4.5)
    tl = pd.ThinLenses(1/np.array([19.0656, -12.9276, 31.0441]), [4.5739, 9.1059],
                       [SK16, F2, SK16], WL_d, stop=(1, 2.0), field=np.radians(20.0),
                       aperture=50/9)
    targets = dict(SI=0, SII=0, SIII=0)
    sols = pd.solve(tl, targets, starts=6, rng=0, regularization=1e-3)
    best = sols[0]
    assert all(abs(r) < 1e-3 for r in best.residuals.values())
    T = [4.0, 1.5, 4.0]
    ln, sys, hist = pd.thick_corrected(best.lenses, targets, T, iterations=10, relaxation=0.7,
                                       regularization=1e-3)
    sd = sys.seidel().total
    assert np.all(np.abs(sd[:3]) < 0.05*WL_d)
    assert abs(hist[0]["SI"]) > abs(hist[-1]["SI"])


def test_for_length():
    tl = triplet(od=300.0)
    T = [4.0, 1.5, 4.0]
    ln = tl.for_length(T, 400.0)
    s = ln.system(T)
    assert s.object_distance + sum(x.thickness for x in s.surfaces) == pytest.approx(400.0)
    assert ln.paraxial().lagrange == pytest.approx(tl.paraxial().lagrange)


def test_glass_variables_stay_on_the_map():
    EPD, EFL = 50/4.5, 50.0
    tl = pd.ThinLenses([1/25, -1/12, 1/22], [6.0, 6.0], [SK16, F2, SK16], WL_d, stop=(1, 2.0),
                       field=np.radians(20.0), aperture=EPD/2)
    sols = pd.solve(tl, dict(efl=EFL, SI=0, SII=0, SIII=0, CL=0, CT=0),
                    vary=("shapes", ("powers", [0, 1, 2]), ("glasses", [1])), starts=1, rng=0,
                    max_nfev=300)
    for n_d, V_d in sols[0].lenses.materials:
        assert lo.glass_map_distance(n_d, V_d) <= 1e-2


def test_bad_input():
    with pytest.raises(ValueError):
        pd.ThinLenses([1/40, 1/30], [1.0, 2.0], 1.5, WL_d)
    with pytest.raises(ValueError):
        pd.solve(triplet(), dict(nonsense=0))
    with pytest.raises(ValueError):
        pd.solve(triplet(), dict(SI=0), vary=("shapes", "thickness"))
