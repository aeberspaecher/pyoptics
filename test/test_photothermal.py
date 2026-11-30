#!/usr/bin/env python

"""Tests for pyoptics.photothermal (notebook 507, photothermal common-path
interferometry)."""

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from pyoptics import photothermal as pt


MAT = pt.FUSED_SILICA
KAPPA = MAT["kappa"]
D = pt.diffusivity(MAT["kappa"], MAT["rho"], MAT["c"])
F = 400.0
WL = 633e-9


def test_diffusion_length():
    assert pt.diffusion_length(D, F) == pytest.approx(np.sqrt(D/(np.pi*F)))
    assert pt.diffusion_length(D, F) == pytest.approx(26e-6, rel=0.01)


def test_thin_pump_is_line_source():
    # a nearly point-like source converges slowly on the FFT grid: 4 µm
    # samples give about 1 % outside the pump
    x, y, _, _ = pt.probe_grid(2e-3, 1024)
    T = pt.bulk_temperature(x, y, 1.0, 2e-6, KAPPA, D, F)[512]
    for r in (40e-6, 80e-6):
        i = np.argmin(np.abs(x - r))
        ref = pt.line_source_temperature(x[i], 1.0, KAPPA, D, F)
        assert abs(T[i] - ref) < 0.01*abs(ref)


def test_slab_bulk_equals_infinite_medium():
    x, y, _, _ = pt.probe_grid(1e-3, 128)
    T_s = pt.slab_temperature(x, y, 2e-3, 5e-3, 40e-6, KAPPA, D, F, P_bulk=1.0)
    T_b = pt.bulk_temperature(x, y, 1.0, 40e-6, KAPPA, D, F)
    assert np.allclose(T_s, T_b, atol=1e-12*np.abs(T_b).max())


@pytest.mark.parametrize("face", ["P_front", "P_back"])
@pytest.mark.parametrize("kappa_z", [None, 1.7*KAPPA])
def test_surface_heat_flux(face, kappa_z):
    # the heat flowing into the slab through the absorbing face is its power
    x, y, _, _ = pt.probe_grid(1e-3, 256)
    L, h = 3e-3, 1e-8
    z = [0.0, h] if face == "P_front" else [L - h, L]
    T = pt.slab_temperature(x, y, z, L, 40e-6, KAPPA, D, F, kappa_z=kappa_z, **{face: 1.0})
    kz = KAPPA if kappa_z is None else kappa_z
    flux = kz*np.sum(T[1] - T[0])*(x[1] - x[0])**2/h
    flux = -flux if face == "P_front" else flux
    assert flux == pytest.approx(1.0, rel=5e-3)


@pytest.mark.parametrize("kappa_z", [None, 1.9*KAPPA])
def test_probe_phase_against_ray_integration(kappa_z):
    L, theta, w_p, z_c = 4e-3, np.radians(8.0), 40e-6, 0.2e-3
    absorbers = dict(P_bulk=0.3, P_front=1e-3, P_back=5e-4, kappa_z=kappa_z)
    u, y, _, _ = pt.probe_grid(0.8e-3, 128)
    phi = pt.probe_phase(u, y, z_c, theta, L, w_p, WL, KAPPA, D, F, MAT["dn_dT"], **absorbers)
    xg, yg, _, _ = pt.probe_grid(1.0e-3, 192)
    zg = np.unique(np.r_[np.linspace(0, 0.25e-3, 126), np.linspace(0, L, 201), L - np.linspace(0, 0.25e-3, 126)])
    Tg = pt.slab_temperature(xg, yg, zg, L, w_p, KAPPA, D, F, **absorbers)
    dx = xg[1] - xg[0]
    k = 2*np.pi/WL
    for iu, iy in [(64, 64), (68, 66), (60, 64), (72, 61)]:
        xr = u[iu]/np.cos(theta) + (zg - z_c)*np.tan(theta)
        coords = np.array([np.arange(len(zg)), np.full(len(zg), (y[iy] - yg[0])/dx), (xr - xg[0])/dx])
        vals = map_coordinates(Tg.real, coords, order=3) + 1j*map_coordinates(Tg.imag, coords, order=3)
        ref = k*MAT["dn_dT"]*np.trapezoid(vals, zg)/np.cos(theta)
        assert abs(phi[iy, iu] - ref) < 3e-3*np.abs(phi).max()


def test_pinhole_signal_gaussian_bump():
    u, y, U, Y = pt.probe_grid(1e-3, 512)
    w_p, w_r, phi0 = 40e-6, 120e-6, 1e-4
    E = pt.gaussian_probe(u, y, w_r)
    phi = phi0*np.exp(-2*(U**2 + Y**2)/w_p**2)
    ds = np.array([2e-3, 5e-3, 2e-2, 1e-1])
    S = pt.pinhole_signal(E, phi, u, y, ds, WL)
    assert np.allclose(S.real, pt.gaussian_bump_signal(phi0, w_p, w_r, ds, WL), rtol=1e-3)
    assert np.allclose(S.imag, 0.0, atol=1e-12)
    # the complex amplitude: an imaginary phase gives an imaginary signal
    assert pt.pinhole_signal(E, 1j*phi, u, y, 5e-3, WL) == pytest.approx(1j*S[1])


def test_gaussian_bump_limits():
    w_p, w_r, phi0 = 40e-6, 120e-6, 1e-4
    k = 2*np.pi/WL
    d = 1e-6
    # rays: -(d/k) laplacian(phi) on the axis
    assert pt.gaussian_bump_signal(phi0, w_p, w_r, d, WL) == pytest.approx(8*phi0*d/(k*w_p**2), rel=1e-3)
    d_opt = pt.optimal_distance(w_p, w_r, WL)
    S_opt = pt.gaussian_bump_signal(phi0, w_p, w_r, d_opt, WL)
    for f in (0.9, 1.1):
        assert pt.gaussian_bump_signal(phi0, w_p, w_r, f*d_opt, WL) < S_opt
    assert S_opt == pytest.approx(phi0*(2/w_p**2)/(1/w_r**2 + 2/w_p**2))


def test_on_axis_methods_agree():
    u, y, U, Y = pt.probe_grid(1.5e-3, 512)
    E = pt.gaussian_probe(u, y, 150e-6)*np.exp(1j*1e-2*np.exp(-2*(U**2 + Y**2)/(40e-6)**2))
    for d in (0.03, 0.06):
        a = pt.on_axis_field(E, u, y, d, WL, method="direct")
        b = pt.on_axis_field(E, u, y, d, WL, method="spectrum")
        assert abs(a - b) < 1e-5*abs(a)
    # free Gaussian beam on the axis
    w0 = 150e-6
    zR = np.pi*w0**2/WL
    E0 = pt.gaussian_probe(u, y, w0)
    for d in (0.01, 0.1):
        I_ax = abs(pt.on_axis_field(E0, u, y, d, WL))**2
        assert I_ax == pytest.approx(1/(1 + (d/zR)**2), rel=1e-4)
    with pytest.raises(ValueError):
        pt.on_axis_field(E0, u, y, 0.01, WL, method="nope")


def test_lock_in_of_exact_intensity_matches_linear_signal():
    u, y, U, Y = pt.probe_grid(1e-3, 256)
    E = pt.gaussian_probe(u, y, 120e-6)
    phi = 1e-4*(0.6 + 0.8j)*np.exp(-2*((U - 20e-6)**2 + Y**2)/(40e-6)**2)
    d = 6e-3
    ts = np.arange(16)/16
    I_ref = abs(pt.on_axis_field(E, u, y, d, WL))**2
    I_t = np.array([abs(pt.on_axis_field(E*np.exp(1j*np.real(phi*np.exp(-2j*np.pi*t))), u, y, d, WL))**2
                    for t in ts])
    S = 2*np.mean((I_t/I_ref - 1)*np.exp(2j*np.pi*ts))
    assert S == pytest.approx(pt.pinhole_signal(E, phi, u, y, d, WL), rel=1e-3)


def test_grid_must_contain_origin():
    x = np.linspace(-1e-3, 1e-3, 64)     # even count with endpoints: no sample at 0
    with pytest.raises(ValueError):
        pt.bulk_temperature(x, x, 1.0, 40e-6, KAPPA, D, F)


def test_shot_noise_limit():
    assert pt.shot_noise_limit(1e-3, 0.5, 1.0) == pytest.approx(np.sqrt(2*1.602176634e-19/5e-4))


def test_anisotropic_heat_equation():
    # the anisotropic slab solution satisfies
    # kappa (d2/dx2 + d2/dy2) T + kappa_z d2T/dz2 + i omega rho c T = 0
    # away from the pump (no bulk source, surface source only)
    x, y, X, Y = pt.probe_grid(1e-3, 256)
    kz, h = 2.0*KAPPA, 2e-6
    zs = 50e-6 + np.array([-h, 0.0, h])
    T = pt.slab_temperature(x, y, zs, 2e-3, 40e-6, KAPPA, D, F, P_front=1.0, kappa_z=kz)
    dx = x[1] - x[0]
    lap_t = (np.roll(T[1], 1, 0) + np.roll(T[1], -1, 0) + np.roll(T[1], 1, 1) + np.roll(T[1], -1, 1)
             - 4*T[1])/dx**2
    d2z = (T[0] - 2*T[1] + T[2])/h**2
    rho_c = KAPPA/D
    res = KAPPA*lap_t + kz*d2z + 1j*2*np.pi*F*rho_c*T[1]
    i0 = 128
    assert abs(res[i0, i0]) < 1e-2*abs(kz*d2z[i0, i0])
