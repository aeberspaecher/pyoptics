"""Tests for pyoptics.slab_waveguides."""

import numpy as np
import pytest

from pyoptics import slab_waveguides as sw
from pyoptics.fdtd import modes as fdtd_modes


def test_slab_modes_against_finite_differences_and_transfer_matrix():
    nf, ns, nc, d, wl = 1.5, 1.45, 1.0, 4.0, 1.0
    x = np.linspace(-14, 10, 9601)
    n = np.where(x < 0, ns, np.where(x > d, nc, nf))
    for pol, mode in (("TE", "Ez"), ("TM", "Hz")):
        N = sw.slab_modes(d, nf, ns, nc, wl, pol)
        assert len(N) == 3
        fd = [m.n_eff for m in fdtd_modes.waveguide_modes(n**2, x[1] - x[0], wl, mode=mode, num_modes=10, coords=x)]
        assert np.allclose(N, fd[:3], atol=1e-4)
        assert np.allclose(N, sw.multilayer_modes([nf], [d], ns, nc, wl, pol), atol=1e-12)
    # TM below TE
    assert np.all(sw.slab_modes(d, nf, ns, nc, wl, "TM") < sw.slab_modes(d, nf, ns, nc, wl, "TE"))


def test_normalized_b_and_cutoffs():
    nf, ns, nc, d, wl = 1.5, 1.45, 1.0, 4.0, 1.0
    V, a = sw.normalized_parameters(d, nf, ns, nc, wl)
    N0 = sw.slab_modes(d, nf, ns, nc, wl)[0]
    assert sw.normalized_b(V, a) == pytest.approx((N0**2 - ns**2)/(nf**2 - ns**2), abs=1e-12)
    # symmetric slab: no cutoff of the fundamental mode; asymmetric: V0 = atan(sqrt(a))
    assert sw.normalized_b(0.01, 0.0) > 0
    assert np.isnan(sw.normalized_b(0.99*np.arctan(np.sqrt(a)), a))
    assert sw.normalized_b(1.01*np.arctan(np.sqrt(a)), a) > 0
    for m in range(3):
        dc = sw.cutoff_thickness(m, nf, ns, nc, wl)
        assert len(sw.slab_modes(0.999*dc, nf, ns, nc, wl)) == m
        assert len(sw.slab_modes(1.001*dc, nf, ns, nc, wl)) == m + 1


def test_field_continuity_and_confinement():
    nf, ns, nc, d, wl = 2.0, 1.444, 1.0, 1.2, 1.55
    for pol in ("TE", "TM"):
        N = sw.slab_modes(d, nf, ns, nc, wl, pol)
        for Nm in N:
            x = np.linspace(-6, d + 6, 200001)
            F = sw.mode_field(x, d, nf, ns, nc, wl, Nm, pol)
            assert np.abs(np.diff(F)).max() < 1e-3
            # confinement factor against numerical integration
            w = np.ones_like(x) if pol == "TE" else 1/np.where(x < 0, ns, np.where(x > d, nc, nf))**2
            film = (x >= 0) & (x <= d)
            G = np.trapezoid((w*F**2)*film, x)/np.trapezoid(w*F**2, x)
            assert sw.confinement_factor(d, nf, ns, nc, wl, Nm, pol) == pytest.approx(G, abs=1e-4)


def test_directional_coupler_supermodes_against_cmt():
    for gap, tol in ((1.0, 2e-3), (3.0, 1e-5), (5.0, 1e-5)):
        Ns = sw.multilayer_modes([1.5, 1.45, 1.5], [2.0, gap, 2.0], 1.45, 1.45, 1.0)
        assert len(Ns) == 4
        Lc = sw.coupling_length(Ns[0], Ns[1], 1.0)
        assert np.pi/(2*sw.cmt_coupling_coefficient(2.0, gap, 1.5, 1.45, 1.0)) == pytest.approx(Lc, rel=tol)
    # supermode symmetry
    x = np.linspace(-3, 9, 1201)
    Ns = sw.multilayer_modes([1.5, 1.45, 1.5], [2.0, 2.0, 2.0], 1.45, 1.45, 1.0)
    for N, sign in zip(Ns[:2], (1, -1)):
        F = sw.multilayer_field(x, [1.5, 1.45, 1.5], [2.0, 2.0, 2.0], 1.45, 1.45, 1.0, N)
        assert np.allclose(F, sign*F[::-1], atol=1e-6)


def test_effective_index_method_against_2d_solver():
    nf, ns, nc, wl = 1.50, 1.45, 1.45, 1.0
    W, H, T = 4.0, 2.0, 1.0
    x, y = np.linspace(-10, 10, 201), np.linspace(-6, 8, 141)
    X, Y = np.meshgrid(x, y)
    n = np.where(Y < 0, ns, nc)
    n = np.where((Y >= 0) & (Y <= T), nf, n)
    n = np.where((Y >= 0) & (Y <= H) & (np.abs(X) <= W/2), nf, n)
    N2, F = sw.scalar_modes_2d(n, x, y, wl, 2)
    assert N2[0] > N2[1]
    N_eim = sw.effective_index_method(W, H, T, nf, ns, nc, wl, "scalar")
    assert N_eim == pytest.approx(N2[0], abs=1e-3)
    N_I, N_II = sw.slab_modes(H, nf, ns, nc, wl)[0], sw.slab_modes(T, nf, ns, nc, wl)[0]
    assert N_II < N_eim < N_I
