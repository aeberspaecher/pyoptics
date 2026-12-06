"""Tests for pyoptics.fourier_optics: lens transform, 4f imaging and filters."""

import numpy as np

from pyoptics import fourier_optics as fo
from pyoptics import masks
from pyoptics import propagators as prop
from pyoptics.utils import grid2d


def test_lens_fourier_transform_matches_propagation():
    lam, f, N = 0.5, 2000.0, 512
    L = np.sqrt(lam*f*N)
    x, y, X, Y = grid2d(-L/2, L/2, -L/2, L/2, N)
    t = ((np.abs(X - 20) < 15) & (np.abs(Y) < 40)).astype(complex)
    U = prop.rayleigh_sommerfeld_I_TF(t, x, y, f, lam)[0]*masks.thin_lens(X, Y, f, lam)
    U = prop.rayleigh_sommerfeld_I_TF(U, x, y, f, lam)[0]
    Uf, xf, _ = fo.lens_fourier_transform(t, x, y, lam, f)
    assert np.allclose(xf, x)
    c = np.abs(Uf) > 0.05*np.abs(Uf).max()
    assert np.sqrt(np.mean(np.abs(U - Uf)[c]**2)) < 5e-3*np.abs(Uf).max()
    # peak value: area/(lambda f)
    area = t.real.sum()*(x[1] - x[0])*(y[1] - y[0])
    assert np.isclose(np.abs(Uf).max(), area/(lam*f), rtol=1e-6)


def test_four_f_inverts_and_scales():
    for N, periodic in ((64, True), (65, False)):      # both with x = 0 at index N//2
        x, y, X, Y = grid2d(-10, 10, -10, 10, N, assume_periodicity=periodic)
        obj = np.exp(-((X - 3)**2 + (Y + 1)**2)).astype(complex)
        img, xi, yi = fo.four_f(obj, x, y)
        assert np.allclose(np.abs(img), np.exp(-((X + 3)**2 + (Y - 1)**2)), atol=1e-8)
        assert np.allclose(xi, x)
    img2, xi, _ = fo.four_f(obj, x, y, f1=2.0, f2=1.0)
    assert np.allclose(xi, x/2)
    assert np.allclose(img2, 2.0*img)      # half the size: energy conservation gives amplitude f1/f2


def test_filters_and_wavelength_coordinates():
    x, y, X, Y = grid2d(-50, 50, -50, 50, 128)
    obj = (1 + np.cos(2*np.pi*0.2*X)).astype(complex)       # DC plus 0.2 cycles/length
    low, _, _ = fo.four_f(obj, x, y, H=lambda nx, ny: fo.lowpass(nx, ny, 0.1))
    assert np.allclose(low, 1.0, atol=1e-10)
    high, _, _ = fo.four_f(obj, x, y, H=lambda nx, ny: fo.highpass(nx, ny, 0.1))
    assert np.allclose(high, np.cos(2*np.pi*0.2*X), atol=1e-10)
    # the same iris given in Fourier plane coordinates
    lam, f = 0.5, 100.0
    r = 0.1*lam*f
    low2, _, _ = fo.four_f(obj, x, y, wavelength=lam, f1=f, f2=f, H=lambda xf, yf: fo.lowpass(xf, yf, r))
    assert np.allclose(low2, low)
    assert np.isclose(fo.coherent_cutoff(r, lam, f), 0.1)
    # knife edge, phase dot and spiral values
    n = np.array([-1.0, 0.0, 1.0])
    assert np.allclose(fo.knife_edge(n, 0*n), [0, 0.5, 1])
    assert np.allclose(fo.phase_dot(n, 0*n, 0.5), [1, 1j, 1])
    assert np.allclose(fo.spiral_phase(np.array([1.0, 0.0]), np.array([0.0, 1.0])), [1, 1j])


def test_zernike_phase_contrast_is_linear_in_the_phase():
    x, y, X, Y = grid2d(-400, 400, -400, 400, 512)
    phi = 0.05*np.exp(-(X**2 + Y**2)/20**2)
    img, _, _ = fo.four_f(np.exp(1j*phi), x, y, H=lambda nx, ny: fo.phase_dot(nx, ny, 0.001, np.pi/2))
    I = np.abs(img)**2
    phi_img = np.roll(phi[::-1, ::-1], 1, axis=(0, 1))
    assert np.abs(I - (1 + 2*phi_img)).max() < 5e-3      # |i + i phi|^2 = 1 + 2 phi
    bright, _, _ = fo.four_f(np.exp(1j*phi), x, y)
    assert np.ptp(np.abs(bright)**2) < 1e-10


def test_matched_filter_peaks_at_the_template():
    x, y, X, Y = grid2d(-100, 100, -100, 100, 128)
    tmpl = ((np.abs(X) < 8) & (np.abs(Y) < 8)).astype(float)
    scene = np.roll(np.roll(tmpl, 20, axis=0), -30, axis=1) + (np.hypot(X - 50, Y - 50) < 9)
    for phase_only in (False, True):
        C = np.abs(fo.four_f(scene.astype(complex), x, y, H=fo.matched_filter(tmpl, phase_only=phase_only))[0])
        iy, ix = np.unravel_index(np.argmax(C), C.shape)
        # the image is inverted: the peak sits at minus the template's shift
        assert (iy - 64, ix - 64) == (-20, 30)
    assert np.allclose(np.abs(fo.matched_filter(tmpl, phase_only=True)), 1.0)
    assert np.isclose(np.abs(fo.matched_filter(tmpl)).max(), 1.0)
