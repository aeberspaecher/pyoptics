"""Compiled kernels of the direct WPM sum for pyoptics.wpm (optional, needs numba).

``direct_sum`` and ``fresnel_sum`` evaluate, for every pixel (i, j),

    out[i, j] = sum_{l, m} spectrum[l, m] t_lm exp(i(k_x x_j + k_y y_i))
                exp(i k_z(n[i, j]) delta_z)

with t_lm = 1 (direct_sum) or the Fresnel transmission of the plane wave
(fresnel_sum). The rows of the output are distributed over the threads with
numba.prange. pyoptics.wpm has a NumPy version of both sums for
installations without numba.

``available`` tells whether numba could be imported.
"""

import cmath
import math

from ._numba import available, jit, prange

# contributions damped by more than exp(-MAX_DECAY) are skipped (exp(-46) ~ 1E-20):
MAX_DECAY = 46.0

# polarization models of the Fresnel correction:
FRESNEL_S, FRESNEL_P, FRESNEL_JONES = 1, 2, 3


@jit
def _sqrt_up(arg):
    """Square root on the branch Im >= 0 (and Re >= 0 on the real axis)."""

    r = cmath.sqrt(arg)
    if r.imag < 0.0 or (r.imag == 0.0 and r.real < 0.0):
        r = -r
    return r


@jit
def _fresnel_t(kx, ky, q1, q2, n1, n2, mode, ex, ey):
    """Amplitude transmission of the plane wave (kx, ky, q1) in the medium n1
    into the plane wave (kx, ky, q2) in n2 at an interface perpendicular to
    z. Same formulas as pyoptics.wpm._fresnel_t_z()."""

    if abs(q1 + q2) == 0.0:
        return 1.0 + 0.0j
    ts = 2.0*q1/(q1 + q2)
    if mode == FRESNEL_S:
        return ts
    tp = 2.0*n1*n2*q1/(n2*n2*q1 + n1*n1*q2)
    if mode == FRESNEL_P:
        return tp

    # Jones vector (ex, ey): s = (ky, -kx)/k_perp, p = s x k/|k|
    k_perp = (kx*kx + ky*ky)**0.5
    if k_perp == 0.0:
        return ts   # normal incidence: t_s = t_p
    sx = ky/k_perp
    sy = -kx/k_perp
    k1 = (k_perp*k_perp + q1.real*q1.real)**0.5
    k2 = (k_perp*k_perp + q2.real*q2.real)**0.5
    if k2 == 0.0:
        return ts
    pix = sy*q1.real/k1
    piy = -sx*q1.real/k1
    ptx = sy*q2.real/k2
    pty = -sx*q2.real/k2
    es = ex*sx + ey*sy
    epi = ex*pix + ey*piy
    ept = ex.conjugate()*ptx + ey.conjugate()*pty
    den = (es*es.conjugate() + epi*epi.conjugate()).real
    if den <= 1E-24:
        return ts
    return (ts*es*es.conjugate() + tp*epi*ept)/den


@jit
def _propagator(k_sq, k_perp_sq, delta_z):
    """k_z on the branch Im(k_z) >= 0 and exp(i k_z delta_z) for
    k_z^2 = k_sq - k_perp_sq; the propagator is 0 for damping beyond
    exp(-MAX_DECAY). A real k_sq (lossless medium) takes real square roots
    and a sine and cosine instead of the complex functions."""

    if k_sq.imag == 0.0:
        arg = k_sq.real - k_perp_sq
        if arg >= 0.0:
            kz = math.sqrt(arg)
            phase = kz*delta_z
            return complex(kz, 0.0), complex(math.cos(phase), math.sin(phase))
        kappa = math.sqrt(-arg)
        if kappa*delta_z > MAX_DECAY:
            return complex(0.0, kappa), 0.0j
        return complex(0.0, kappa), complex(math.exp(-kappa*delta_z), 0.0)
    kz = _sqrt_up(k_sq - k_perp_sq)
    if kz.imag*delta_z > MAX_DECAY:
        return kz, 0.0j
    return kz, cmath.exp(1j*kz*delta_z)


@jit(parallel=True)
def direct_sum(n_sampled, spectrum, phase_x, phase_y, k_x, k_y, k0, delta_z, out):
    """out[i, j] = sum_{l, m} spectrum[l, m] exp(i(k_x x_j + k_y y_i))
    exp(i k_z(n[i, j]) delta_z), phase_x[j, m] = exp(i k_x[m] x_j),
    phase_y[i, l] = exp(i k_y[l] y_i)."""

    Ny, Nx = n_sampled.shape
    for i in prange(Ny):
        for j in range(Nx):
            k_sq = (n_sampled[i, j]*k0)**2
            acc = 0.0j
            for l in range(k_y.shape[0]):
                acc_y = 0.0j
                ky_sq = k_y[l]**2
                for m in range(k_x.shape[0]):
                    kz, prop = _propagator(k_sq, k_x[m]**2 + ky_sq, delta_z)
                    if prop == 0.0:
                        continue
                    acc_y += spectrum[l, m]*phase_x[j, m]*prop
                acc += acc_y*phase_y[i, l]
            out[i, j] = acc


@jit(parallel=True)
def fresnel_sum(n_in, n_out, spectrum, phase_x, phase_y, k_x, k_y, k0, delta_z,
                mode, ex, ey, out):
    """direct_sum() with every plane wave multiplied by its Fresnel
    transmission from n_in[i, j] into n_out[i, j] (t = 1 where they agree)."""

    Ny, Nx = n_out.shape
    for i in prange(Ny):
        for j in range(Nx):
            k1_sq = (n_in[i, j]*k0)**2
            k2_sq = (n_out[i, j]*k0)**2
            step = n_in[i, j] != n_out[i, j]
            acc = 0.0j
            for l in range(k_y.shape[0]):
                acc_y = 0.0j
                ky_sq = k_y[l]**2
                for m in range(k_x.shape[0]):
                    q2, prop = _propagator(k2_sq, k_x[m]**2 + ky_sq, delta_z)
                    if prop == 0.0:
                        continue
                    t = 1.0 + 0.0j
                    arg1 = k1_sq - k_x[m]**2 - ky_sq
                    # (evanescent waves of the incident medium pass unchanged)
                    if step and arg1.imag == 0.0 and arg1.real > 0.0:
                        q1 = _sqrt_up(arg1)
                        t = _fresnel_t(k_x[m], k_y[l], q1, q2, n_in[i, j],
                                       n_out[i, j], mode, ex, ey)
                    acc_y += spectrum[l, m]*phase_x[j, m]*t*prop
                acc += acc_y*phase_y[i, l]
            out[i, j] = acc


__all__ = ["available", "direct_sum", "fresnel_sum", "MAX_DECAY",
           "FRESNEL_S", "FRESNEL_P", "FRESNEL_JONES"]
