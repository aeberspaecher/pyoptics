#!/usr/bin/env python

"""Tests for smaller helpers across pyoptics: masks, geometry, beams,
processing, interpolation, TIE and utils.
"""

import importlib

import numpy as np
import pytest

from pyoptics.utils import grid1d, grid2d


MODULES = ["analytical", "bases", "beams", "fft", "geometry", "ifta", "imaging",
           "interfaces", "interpolator", "masks", "plot_tools", "processing",
           "propagators", "thin_films", "TIE", "utils", "polarization.jones",
           "polarization.mueller", "polarization._polarization"]


@pytest.mark.parametrize("module", MODULES)
def test_import(module):
    importlib.import_module("pyoptics." + module)


def test_elliptical_mask():
    from pyoptics.masks import circular_mask, elliptical_mask

    x = grid1d(-2, 2, 64)
    assert np.array_equal(elliptical_mask(x, x, 1.0, 1.0), circular_mask(x, x, 1.0))
    mask = elliptical_mask(x, x, 1.5, 0.5)
    assert mask[32, 32] == 1 and mask[32, 32 + 20] == 1 and mask[32 + 20, 32] == 0


def test_fresnel_number():
    from pyoptics.propagators import fresnel_number, z_from_fresnel_number

    D, z, wl = 2.0, 10.0, 0.001
    F = fresnel_number(D, z, wl)
    assert np.isclose(F, 1.0**2/(wl*z))
    assert np.isclose(z_from_fresnel_number(F, D, wl), z)
    # annulus: area (and number of zones) shrinks by 1 - eps**2:
    assert np.isclose(fresnel_number(D, z, wl, inner_aperture_diameter_factor=0.5), 0.75*F)
    # in the geometric focus there are no zones:
    assert np.isclose(fresnel_number(D, z, wl, wavefront_curvature=1/z), 0.0)


@pytest.mark.parametrize("a, b", [([2., 0, 0], [0, 3., 0]),
                                  ([1., 2, 3], [-1., 0.5, 2]),
                                  ([1., 1, 0], [2., 2, 0]),
                                  ([1., 2, 3], [-2., -4, -6])])
def test_R_onto(a, b):
    from pyoptics.geometry import R_onto

    a, b = np.array(a), np.array(b)
    a_orig = a.copy()
    R = R_onto(a, b)

    assert np.array_equal(a, a_orig)  # input not modified
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(R @ (a/np.linalg.norm(a)), b/np.linalg.norm(b))


def test_spherical_wave():
    from pyoptics.beams import spherical_wave

    x = grid1d(-1, 1, 33, assume_periodicity=False)  # x[16] = 0
    wl = 0.5
    for z in (3.0, 6.0):
        U = spherical_wave(x, x, z, wl, 0.0, 0.0, 0.0)
        assert np.isclose(np.abs(U[16, 16]), 1/z)


def test_z_r_from_divergence_angle():
    from pyoptics.beams import z_r_from_divergence_angle

    w0, wl, n = 2.0, 0.5, 1.5
    theta = wl/(np.pi*n*w0)  # divergence angle in the medium
    assert np.isclose(z_r_from_divergence_angle(w0, theta, n, wl), np.pi*w0**2*n/wl)


def test_sgn():
    from pyoptics.utils import sgn

    assert sgn(0.0) == 1.0
    assert sgn(-1E-300) == -1.0
    assert sgn(2.5) == 1.0
    assert np.array_equal(sgn(np.array([-2.0, 0.0, 3.0])), [-1.0, 1.0, 1.0])


def test_airy_diameter():
    from pyoptics.utils import get_length_scales

    airy_1, _ = get_length_scales(0.5, 0.9, n=1.0)
    airy_2, _ = get_length_scales(0.5, 0.9, n=1.5)
    assert np.isclose(airy_1, 1.22*0.5/0.9)
    assert np.isclose(airy_2, airy_1)  # NA already contains n


def test_depth_of_focus():
    """Small NA: both formulas agree; large NA: the exact one is smaller and
    the marginal ray is a quarter wave off at half the DOF."""
    from pyoptics.utils import get_length_scales

    for n in (1.0, 1.5):
        exact, small = (get_length_scales(0.5, 0.05, n=n, use_small_NA=s)[1] for s in (False, True))
        assert np.isclose(small, n*0.5/0.05**2) and np.isclose(exact, small, rtol=1e-3)
    DOF = get_length_scales(0.5, 1.2, n=1.5)[1]
    assert np.isclose(1.5*(1 - np.cos(np.arcsin(1.2/1.5)))*DOF/2, 0.5/4)
    assert DOF < get_length_scales(0.5, 1.2, n=1.5, use_small_NA=True)[1]


def test_fwhm_of_a_clipped_peak():
    """A peak cut off by the window has no width, in all modules."""
    from pyoptics import spectroscopy, utils
    from pyoptics.litho import euv

    x = np.linspace(0.0, 3.0, 31)
    y = np.exp(-x**2)
    for f in (utils.fwhm, spectroscopy.fwhm, euv.fwhm):
        assert np.isnan(f(x, y))
        assert np.isclose(f(x, np.exp(-(x - 1.5)**2)), 2*np.sqrt(np.log(2)), atol=5e-3)


def test_reflect():
    from pyoptics.geometry import reflect

    np.testing.assert_allclose(reflect([1.0, -1.0], [0.0, 1.0]), [1.0, 1.0])
    d = np.random.default_rng(1).normal(size=(5, 3))
    n = np.array([0.6, 0.0, 0.8])
    np.testing.assert_allclose(reflect(reflect(d, n), n), d)
    np.testing.assert_allclose(reflect(d, -n), reflect(d, n))


def test_quantize_phase():
    from pyoptics.utils import quantize_phase

    np.testing.assert_allclose(quantize_phase([0.1, 1.5, -1.5, 6.2, -1e-20], 4), [0, np.pi/2, 3*np.pi/2, 0, 0])

def test_get_z_derivative():
    from pyoptics.utils import get_z_derivative

    dz = 0.1
    z = dz*np.arange(-2, 3)
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((2, 8, 6))
    stack = A[:, :, None] + B[:, :, None]*z[None, None, :]  # I(z) = A + B z

    dIdz = get_z_derivative(stack, dz, 2)
    assert dIdz.shape == (8, 6)
    assert np.allclose(dIdz, B)


def test_shifter():
    from pyoptics.processing import Shifter

    x = grid1d(-1, 1, 32)
    y = grid1d(-1, 1, 24)
    rng = np.random.default_rng(2)
    img = rng.standard_normal((24, 32))
    dx, dy = x[1] - x[0], y[1] - y[0]

    shifter = Shifter(3*dx, -2*dy, x, y)
    shifted = shifter(img)
    assert np.isrealobj(shifted)
    assert np.allclose(shifted, np.roll(img, (-2, 3), axis=(0, 1)))

    stack = np.dstack([img, 2*img])
    shifted_stack = shifter(stack)
    assert np.allclose(shifted_stack[:, :, 1], 2*shifted)


def test_trig_interpolator_cutoff():
    from pyoptics.interpolator import TrigInterpolator

    x = grid1d(-1, 1, 32)
    img = np.ones((32, 32))
    interp = TrigInterpolator(img, x, x, f_cutoff=3.0)
    assert np.all(np.abs(interp.F_X) <= 3.0) and np.all(np.abs(interp.F_Y) <= 3.0)
    interp.f_cutoff = 5.0
    assert interp.f_cutoff == 5.0
    assert len(interp.F_X) > 0


def test_TIE_matches_propagated_intensity():
    """tie() agrees with the central difference of intensities propagated with
    rayleigh_sommerfeld_I_TF() (same convention, exp(i(k.r - omega*t)))."""
    from pyoptics.TIE import tie
    from pyoptics.propagators import rayleigh_sommerfeld_I_TF

    wl, dz = 0.5, 0.5
    x, y, X, Y = grid2d(-30, 30, -30, 30, 256)
    phase = np.exp(-((X - 5)**2 + (Y - 3)**2)/(2*1.5**2))
    I = np.exp(-(X**2 + Y**2)/(2*20**2))
    U = np.sqrt(I)*np.exp(1j*phase)

    I_plus = np.abs(rayleigh_sommerfeld_I_TF(U, x, y, dz, wl)[0])**2
    I_minus = np.abs(rayleigh_sommerfeld_I_TF(np.conj(U), x, y, dz, wl)[0])**2  # time reversal
    dI_dz_num = (I_plus - I_minus)/(2*dz)
    dI_dz_tie = tie(phase, I, x, y, wl)

    assert np.max(np.abs(dI_dz_num - dI_dz_tie)) < 2E-2*np.max(np.abs(dI_dz_tie))


def test_TIE_inv_laplacian():
    from pyoptics.TIE import inv_laplacian, laplacian

    x, y, X, Y = grid2d(-np.pi, np.pi, -np.pi, np.pi, 64)
    f = np.cos(2*X)*np.sin(Y)  # mean free
    f_inv = inv_laplacian(f, x, y)

    assert np.all(np.isfinite(f_inv))
    assert np.allclose(f_inv, -f/5)
    assert np.allclose(laplacian(f_inv, x, y), f)


def test_import_without_optional_dependencies():
    """matplotlib and sympy are optional: the computational modules must
    import without them.
    """

    import subprocess
    import sys

    code = ("import sys; sys.modules['matplotlib'] = None; sys.modules['sympy'] = None; "
            "import pyoptics, pyoptics.masks, pyoptics.ifta, pyoptics.TIE, "
            "pyoptics.polarization.mueller")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_set_threads():
    from pyoptics import fft
    from pyoptics.utils import set_threads
    try:
        import numba
    except ImportError:
        numba = None
    # restore the state afterwards (one thread per process under xdist)
    workers = fft.workers
    nb_threads = numba.get_num_threads() if numba else None
    try:
        set_threads(1)
        assert fft.workers == 1
        if numba:
            assert numba.get_num_threads() == 1
        set_threads()
        assert fft.workers == -1
    finally:
        fft.workers = workers
        if numba:
            numba.set_num_threads(nb_threads)


def test_geometry_refract_and_unit():
    """Vector Snell's law: tangential components n*d_t are kept, the result
    is a unit vector, and total internal reflection gives NaN."""

    from pyoptics.geometry import refract, unit

    d = unit(np.array([[0.3, 0.1, 1.0], [0.0, 0.5, 1.0]]))
    N = np.array([0.0, 0.0, -1.0])
    t = refract(d, N, 1.0, 1.5)
    assert np.allclose(np.linalg.norm(t, axis=-1), 1.0)
    assert np.allclose(1.0*d[:, :2], 1.5*t[:, :2])
    assert np.all(np.isnan(refract(unit([0.9, 0.0, 0.3]), N, 1.5, 1.0)))
    assert np.allclose(refract(np.array([0.0, 1.0]), np.array([0.0, -1.0]), 1.0, 1.3), [0.0, 1.0])


def _tie_grid(N=64, L=20.0):
    x = np.linspace(-L/2, L/2, N, endpoint=False)
    return x, *np.meshgrid(x, x)


def test_TIE_enhanced_solution():
    """For a structured intensity the residual flux iteration converges to the
    phase that solve_tie() alone misses."""
    from pyoptics.TIE import enhanced_tie_solve, solve_tie, tie

    x, X, Y = _tie_grid()
    k_0 = 2*np.pi/20.0
    phase = np.cos(k_0*X)*np.sin(2*k_0*Y)
    I = 1.0 + 0.4*np.sin(2*k_0*X + 0.3)*np.cos(k_0*Y)
    dI_dz = tie(phase, I, x, x, 0.5)
    sol, errors = enhanced_tie_solve(12, I, dI_dz, x, x, 0.5, 0.0, true_phase=phase)
    assert len(errors) == 13 and errors[0] > 1e-2 and errors[-1] < 1e-4*errors[0]
    np.testing.assert_array_equal(sol, enhanced_tie_solve(12, I, dI_dz, x, x, 0.5, 0.0))
    # uniform intensity: exact at once
    np.testing.assert_allclose(solve_tie(0*I + 2.0, tie(phase, 0*I + 2.0, x, x, 0.5), x, x, 0.5, 0.0), phase, atol=1e-10)


def test_TIE_helpers():
    from pyoptics import TIE

    x, X, Y = _tie_grid()
    k_0 = 2*np.pi/20.0
    # low pass: a grating inside the cut-off passes, one outside is removed, the energy stays
    NA, lam = 0.25, 0.5      # k NA = pi = 10 k_0
    fine, coarse = np.cos(12*k_0*X), np.cos(8*k_0*X)
    out = TIE.low_pass(1.0 + 0.3*fine + 0.2*coarse, x, x, 1.0, NA, lam)
    np.testing.assert_allclose(out, 1.0 + 0.2*coarse, atol=1e-12)
    stack = np.stack([1.0 + 0.2*coarse, 2.0 + 0.3*fine], axis=2)
    np.testing.assert_allclose(TIE.low_pass_stack(stack, x, x, 1.0, NA, lam)[:, :, 1], 2.0, atol=1e-12)

    norm = TIE.energy_normalize_stack(stack, 0)
    np.testing.assert_allclose(norm.sum(axis=(0, 1)), stack[:, :, 0].sum())

    # mirrored extension and back:
    sym, x2, y2 = TIE.symmetrize_stack(stack, x, x)
    assert sym.shape == (128, 128, 2) and abs(sym.sum()) < 1e-9
    np.testing.assert_allclose(np.diff(x2), x[1] - x[0])
    np.testing.assert_allclose(sym[:64, 64:, 0], -stack[:, ::-1, 0])
    back, xb, yb = TIE.desymmetrize_stack(sym, x2, y2)
    np.testing.assert_allclose(back, stack)
    np.testing.assert_allclose(xb, x)
    np.testing.assert_allclose(TIE.desymmetrize_image(sym[:, :, 0]), stack[:, :, 0])


def test_TIE_smoothed_derivative():
    """The weights are exact for polynomials up to the number of planes."""
    import pytest

    pytest.importorskip("sympy")
    from pyoptics.TIE import smoothed_deriv

    z = [-2.0, -1.0, 0.0, 1.0, 2.0]
    a = np.arange(6.0).reshape(2, 3)
    stack = np.stack([1.0 + a*t + 3*t**2 - t**3 for t in z], axis=2)
    np.testing.assert_allclose(smoothed_deriv(stack, z, 0, 1), a, atol=1e-12)
    np.testing.assert_allclose(smoothed_deriv(stack, z, 0, 2), 6.0, atol=1e-12)
