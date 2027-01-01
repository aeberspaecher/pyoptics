"""Wave propagation method (WPM) of Brenner and Singer.

The WPM propagates a scalar field through a medium with a spatially varying
refractive index n(x, y, z) in thin slices delta_z. In each slice, the field
is decomposed into plane waves, and every plane wave is propagated at every
location (x, y) with the local k_z(x, y) = sqrt((n(x, y) k_0)^2 - k_x^2 - k_y^2)::

    U(x, y, z + delta_z) = sum_{k_x, k_y} A(k_x, k_y) exp(i (k_x x + k_y y))
                                          exp(i k_z(x, y) delta_z).

K.-H. Brenner and W. Singer, Appl. Opt. 32, 4984 (1993).

Two implementations of the same sum are available:

- "direct": the double sum for every pixel, O(N_x^2 N_y^2) per step,
  compiled and multithreaded with numba if it is installed (the ``fast``
  extra), else summed with NumPy over blocks of pixels.
- "levels": for each distinct index value n_q in the slice, the whole
  spectrum is propagated with the homogeneous transfer function of n_q by
  FFT; each pixel takes the result of its own index value. This is the same
  sum, rearranged, and costs O(Q N_x N_y log(N_x N_y)) for Q distinct index
  values. Media made of a few materials (lenses, waveguides, gratings) are
  fast with it. This variant is known as the "fast WPM".

The default method="auto" chooses the cheaper one.

Convention: exp(i(k.r - omega*t)), i.e. propagation by delta_z multiplies a
plane wave by exp(+i*k_z*delta_z). Absorbing media have n + i*kappa with
kappa > 0. Evanescent waves decay (Im(k_z) >= 0).

Sampling: the plane wave decomposition is periodic in the window, and only
plane waves up to abs(k_x), abs(k_y) <= pi/dx are represented. To cover all
propagating waves in the densest medium, use dx <= wavelength/(2 n_max), see
max_sampling_distance(). Like all FFT propagators, the WPM needs a guard band
(or an absorbing index n + i*kappa at the window edges) so that light leaving
the window does not re-enter on the other side.

Fresnel coefficients: the plain WPM passes every plane wave through an index
step unchanged, i.e. without reflection losses. With fresnel="s", "p" or a
Jones vector, every plane wave that enters a pixel whose index n_2 differs
from the index n_1 of the same pixel in the previous slice is multiplied by
its Fresnel amplitude transmission::

    t_s = 2 q_1/(q_1 + q_2),   t_p = 2 n_1 n_2 q_1/(n_2^2 q_1 + n_1^2 q_2),

with q_j = k_z(n_j) of that plane wave in both media. In the sliced medium
every index step lies between two slices, i.e. it is an interface
perpendicular to z, for which these are the exact coefficients of each plane
wave. A tilted surface is a staircase of such steps, which a beam along z
meets at normal incidence: the loss is then about the normal-incidence loss,
and the dependence on the tilt and the polarization is mostly lost (see
notebook 105, wave propagation method, for checks against exact solutions).
The field
then stands for the electric field: the power flux of a plane wave is
proportional to Re(k_z)*abs(E)**2, so the intensity in a medium n is about
n*abs(E)**2. The reflected light is dropped. With "levels", t depends only on
the plane wave and the pair (n_1, n_2), which costs one more FFT per pair of
indices; the direct sum multiplies each term by its t.

Limitations: the WPM is a scalar, one-way method; reflected light is lost and
multiple reflections are missing.

Units: all lengths, the wavelength included, in one unit of your choice.

References
----------
K.-H. Brenner and W. Singer, "Light propagation through microlenses: a new
simulation method", Appl. Opt. 32, 4984-4988 (1993).

S. Schmidt, T. Tiess, S. Schröter, R. Hambach, M. Jäger, H. Bartelt, A.
Tünnermann and H. Gross, "Wave-optical modeling beyond the
thin-element-approximation", Opt. Express 24, 30188 (2016).

M. Born and E. Wolf, Principles of Optics, 7th ed., Cambridge University
Press (1999), section 1.5 (Fresnel formulae).
"""


import numpy as np

from numpy.polynomial.legendre import leggauss

from . import _wpm_numba
from ._wpm_numba import FRESNEL_JONES as _FRESNEL_JONES
from ._wpm_numba import FRESNEL_P as _FRESNEL_P
from ._wpm_numba import FRESNEL_S as _FRESNEL_S
from ._wpm_numba import MAX_DECAY as _MAX_DECAY
from .fft import FT, inv_FT
from .utils import keyword_options, frequencies, k_z, renamed_arguments, wavenumber

# Evaluate the direct sum with the compiled kernels of _wpm_numba if numba is
# installed; set to False to use the NumPy version (for comparisons).
use_numba = True

# the NumPy direct sum works on blocks of pixels with about this many terms
# (pixels times plane waves), i.e. some 100 MB of temporaries:
_NUMPY_BLOCK_TERMS = 2**22


def averaging_z_sampling(func, x, y, z1, z2, N):
    """Average func(x, y, z) between z1 and z2 by computing the integral

        1/(z2 - z1) int_{z1}^{z2} func(x, y, z) dz

    with an N point Gauss-Legendre quadrature.

    Parameters
    ----------
    func : callable
        func(x, y, z), returns an array.
    x, y : arrays
        Passed on to func.
    z1, z2 : number
        Integration limits.
    N : int
        Number of quadrature nodes. N = 1 is the midpoint rule.

    Returns
    -------
    avg : array
        func averaged over z, same shape as func(x, y, z).
    """

    z_support_unshifted, weights = leggauss(N)
    # shift and scale [-1, +1] to [z1, z2]:
    z_shifted = (z2 - z1)/2.*z_support_unshifted + (z1 + z2)/2.

    func_sampled = np.array([func(x, y, z_val) for z_val in z_shifted])

    # the weights sum up to 2 (the length of [-1, +1]):
    return np.tensordot(weights, func_sampled, axes=1)/2.


@renamed_arguments(wl="wavelength")
def max_sampling_distance(wavelength, n_max):
    """Return the largest sampling distance dx for which the plane wave
    decomposition contains all propagating waves in a medium with the
    refractive index n_max: dx = wavelength/(2 n_max).

    Parameters
    ----------
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    n_max : number
        Largest (real part of the) refractive index in the problem.

    Returns
    -------
    dx : number
    """

    return wavelength/(2.0*np.real(n_max))


def _sample_index(n_func, X, Y, z, delta_z, n_sampling):
    """Sample n_func in the slice [z, z + delta_z]."""

    if isinstance(n_sampling, str):
        if n_sampling == "mid":
            n = n_func(X, Y, z + delta_z/2.)
        elif n_sampling == "start":
            n = n_func(X, Y, z)
        else:
            raise ValueError(f"Unknown n_sampling '{n_sampling}', use 'mid', 'start' or an int.")
    else:
        n = averaging_z_sampling(n_func, X, Y, z, z + delta_z, int(n_sampling))

    n = np.asarray(n, dtype=np.complex128)
    if n.shape != X.shape:
        n = np.broadcast_to(n, X.shape)

    return n


def _sqrt_up(arg):
    """Square root on the branch Im >= 0 (evanescent waves decay)."""

    r = np.sqrt(arg)
    return np.where(r.imag < 0.0, -r, r)


def _numpy_sum(n_in, n_out, spectrum, phase_x, phase_y, k_x, k_y, k0, delta_z,
               mode, e_x, e_y, out):
    """NumPy version of _wpm_numba.direct_sum() (mode = 0, n_in unused) and
    _wpm_numba.fresnel_sum(): the same terms, summed over blocks of pixels."""

    Ny, Nx = n_out.shape
    K_X, K_Y = np.meshgrid(k_x, k_y)
    k_perp2 = K_X**2 + K_Y**2
    rows, cols = np.divmod(np.arange(Ny*Nx), Nx)
    n_out = n_out.ravel()
    if mode:
        n_in = n_in.ravel()
    out_flat = out.reshape(-1)
    block = max(1, _NUMPY_BLOCK_TERMS//k_perp2.size)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for start in range(0, Ny*Nx, block):
            sl = slice(start, start + block)
            n_2 = n_out[sl, None, None]
            q2 = _sqrt_up((n_2*k0)**2 - k_perp2)
            terms = spectrum*np.exp(1j*q2*delta_z)
            terms[q2.imag*delta_z > _MAX_DECAY] = 0.0
            if mode:
                n_1 = n_in[sl, None, None]
                step = (n_1 != n_2)[:, 0, 0]
                if np.any(step):
                    t = _fresnel_t_z(K_X, K_Y, n_1[step], n_2[step], k0, mode, e_x, e_y)
                    terms[step] *= t
            # sum over k_x with exp(i k_x x_j), then over k_y with exp(i k_y y_i):
            acc_y = np.matmul(terms, phase_x[cols[sl], :, None])[..., 0]
            out_flat[sl] = np.sum(acc_y*phase_y[rows[sl]], axis=-1)


def _direct_or_fresnel_sum(n_in, n_out, spectrum, phase_x, phase_y, k_x, k_y,
                           k0, delta_z, mode, e_x, e_y):
    """The direct WPM sum (with the Fresnel transmissions for mode > 0),
    compiled with numba if available, else with NumPy."""

    Ny, Nx = n_out.shape
    out = np.zeros((Ny, Nx), dtype=np.complex128)
    n_out = np.ascontiguousarray(n_out, dtype=np.complex128)
    k_x = np.ascontiguousarray(k_x, dtype=np.float64)
    k_y = np.ascontiguousarray(k_y, dtype=np.float64)
    if mode:
        n_in = np.ascontiguousarray(n_in, dtype=np.complex128)
    if not (use_numba and _wpm_numba.available):
        _numpy_sum(n_in, n_out, spectrum, phase_x, phase_y, k_x, k_y, k0,
                   delta_z, mode, e_x, e_y, out)
    elif mode:
        _wpm_numba.fresnel_sum(n_in, n_out, spectrum, phase_x, phase_y, k_x, k_y,
                               float(k0), float(delta_z), int(mode),
                               complex(e_x), complex(e_y), out)
    else:
        _wpm_numba.direct_sum(n_out, spectrum, phase_x, phase_y, k_x, k_y,
                              float(k0), float(delta_z), out)
    return out


def _cost_direct(Ny, Nx):
    # rough run time in units of 100 ns (from timings with 4 threads): one
    # term of the numba sum takes about 100 ns (50 ns in lossless media, 200
    # ns in absorbing ones), one term of the NumPy sum about 1.5 us
    per_term = 1.0 if (use_numba and _wpm_numba.available) else 15.0
    return per_term*float(Nx*Ny)**2


def _cost_levels(Ny, Nx, num_levels):
    # per level: an FFT pair plus a constant Python overhead of about 80 us
    N = Nx*Ny
    return num_levels*(800.0 + 0.15*N*np.log2(N + 1))


def _fresnel_mode(fresnel):
    """Kernel mode and Jones vector for the fresnel argument."""

    if fresnel is None:
        return 0, 0j, 0j
    if isinstance(fresnel, str):
        key = fresnel.lower()
        if key in ("s", "te"):
            return _FRESNEL_S, 0j, 1+0j
        if key in ("p", "tm"):
            return _FRESNEL_P, 1+0j, 0j
        if key == "x":
            return _FRESNEL_JONES, 1+0j, 0j
        if key == "y":
            return _FRESNEL_JONES, 0j, 1+0j
        raise ValueError(f"Unknown fresnel '{fresnel}', use None, 's', 'p', 'x', 'y' or a Jones vector.")
    e = np.asarray(fresnel, dtype=np.complex128).ravel()
    if e.shape != (2,) or not np.any(e):
        raise ValueError("A Jones vector for fresnel needs two components (e_x, e_y), not both zero.")
    e = e/np.sqrt(np.sum(np.abs(e)**2))
    return _FRESNEL_JONES, complex(e[0]), complex(e[1])


def _fresnel_t_z(K_X, K_Y, n1, n2, k0, mode, e_x, e_y):
    """Fresnel amplitude transmission of the plane waves (K_X, K_Y) from n1
    into n2 at an interface perpendicular to z (the vectorized counterpart of
    _wpm_numba._fresnel_t() with the normal (0, 0, 1))."""

    k_perp2 = K_X**2 + K_Y**2
    arg1 = (n1*k0)**2 - k_perp2
    q1 = k_z(n1*k0, K_X, K_Y)
    q2 = k_z(n2*k0, K_X, K_Y)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_s = 2*q1/(q1 + q2)
        t_p = 2*n1*n2*q1/(n2**2*q1 + n1**2*q2)
        if mode == _FRESNEL_S:
            t = t_s
        elif mode == _FRESNEL_P:
            t = t_p
        else:
            # s = k x z/|k x z| = (k_y, -k_x, 0)/k_perp; p = s x k/|k|
            k_perp = np.sqrt(k_perp2)
            s_x, s_y = K_Y/k_perp, -K_X/k_perp
            q1r, q2r = q1.real, q2.real
            k1 = np.sqrt(k_perp2 + q1r**2)
            k2 = np.sqrt(k_perp2 + q2r**2)
            # p = s x k/|k| has the transverse part s_y k_z, -s_x k_z
            pi_x, pi_y = s_y*q1r/k1, -s_x*q1r/k1
            pt_x, pt_y = s_y*q2r/k2, -s_x*q2r/k2
            es = e_x*s_x + e_y*s_y
            epi = e_x*pi_x + e_y*pi_y
            ept = np.conj(e_x)*pt_x + np.conj(e_y)*pt_y
            den = np.abs(es)**2 + np.abs(epi)**2
            t = (t_s*np.abs(es)**2 + t_p*epi*ept)/den
            t = np.where((k_perp == 0) | (den <= 1E-24) | (k2 == 0), t_s, t)
    # evanescent waves of the incident medium and degenerate cases pass unchanged:
    ok = (np.abs(np.imag(arg1)) == 0) & (np.real(arg1) > 0) & (np.abs(q1 + q2) > 0)
    return np.where(ok, t, 1.0)


def _wpm_step(n_func, field_z, x, y, z, delta_z, wavelength, n_sampling, method,
              fresnel, n_in):
    """One WPM step; returns the field at z + delta_z and the sampled index."""

    field_z = np.asarray(field_z)
    one_dim = (field_z.ndim == 1)
    x = np.asarray(x, dtype=np.float64)

    if one_dim:
        if field_z.shape != x.shape:
            raise ValueError("A one-dimensional field needs the shape of x.")
        X = x
        Y = np.zeros_like(x)
        field = field_z.reshape(1, -1)
        y = np.zeros(1)
        k_y = np.zeros(1)
    else:
        y = np.asarray(y, dtype=np.float64)
        if field_z.shape != (len(y), len(x)):
            raise ValueError(f"The field must have the shape (len(y), len(x)) = {(len(y), len(x))}, "
                             f"got {field_z.shape}.")
        X, Y = np.meshgrid(x, y)
        field = field_z
        k_y = frequencies(y, wavenumbers=True, normal_order=True)
    k_x = frequencies(x, wavenumbers=True, normal_order=True)

    Ny, Nx = field.shape
    k0 = wavenumber(wavelength)

    if method not in ("auto", "direct", "levels"):
        raise ValueError(f"Unknown method '{method}', use 'auto', 'direct' or 'levels'.")
    mode, e_x, e_y = _fresnel_mode(fresnel)

    n_sampled = _sample_index(n_func, X, Y, z, delta_z, n_sampling).reshape(Ny, Nx)

    # Fresnel correction: the pixels where the index changes at the plane z
    if mode:
        if n_in is None:
            # the previous slice, of the same thickness:
            n_in = _sample_index(n_func, X, Y, z - delta_z, delta_z, n_sampling)
        n_in = np.asarray(n_in, dtype=np.complex128)
        if n_in.ndim == 0:
            n_in = np.full((Ny, Nx), n_in)
        else:
            n_in = n_in.reshape(Ny, Nx)
        pix_i, pix_j = np.nonzero(n_in != n_sampled)
        if not len(pix_i):
            mode = 0

    # plane wave amplitudes A(k_x, k_y) for exp(+i(k_x x + k_y y)), with x and
    # y relative to the grid points at index N//2 (the origin of FT()):
    spectrum = np.ascontiguousarray(FT(field.astype(np.complex128))/(Nx*Ny))

    if method == "auto":
        levels = np.unique(n_sampled)
        num_ffts = len(levels)
        if mode:
            num_ffts += len(np.unique(n_in[pix_i, pix_j] + 1j*np.pi*n_sampled[pix_i, pix_j]))
        if _cost_levels(Ny, Nx, num_ffts) < _cost_direct(Ny, Nx):
            method = "levels"
        else:
            method = "direct"
    elif method == "levels":
        levels = np.unique(n_sampled)

    if method == "levels":
        out = np.empty((Ny, Nx), dtype=np.complex128)
        K_X, K_Y = np.meshgrid(k_x, k_y)
        for n_q in levels:
            KZ = k_z(n_q*k0, K_X, K_Y)
            field_q = inv_FT(spectrum*np.exp(1j*KZ*delta_z))*(Nx*Ny)
            mask = (n_sampled == n_q)
            out[mask] = field_q[mask]
        if mode:
            # t depends only on the plane wave and the pair (n_in, n_out):
            # one more FFT per pair
            pairs = np.stack([n_in[pix_i, pix_j], n_sampled[pix_i, pix_j]], axis=-1)
            pairs, which = np.unique(pairs, axis=0, return_inverse=True)
            which = which.ravel()
            for k_pair, (n_1, n_2) in enumerate(pairs):
                t = _fresnel_t_z(K_X, K_Y, n_1, n_2, k0, mode, e_x, e_y)
                KZ = k_z(n_2*k0, K_X, K_Y)
                field_q = inv_FT(spectrum*t*np.exp(1j*KZ*delta_z))*(Nx*Ny)
                sel = (which == k_pair)
                out[pix_i[sel], pix_j[sel]] = field_q[pix_i[sel], pix_j[sel]]
    else:
        x_rel = x - x[Nx//2]
        y_rel = y - y[Ny//2]
        phase_x = np.ascontiguousarray(np.exp(1j*np.outer(x_rel, k_x)))
        phase_y = np.ascontiguousarray(np.exp(1j*np.outer(y_rel, k_y)))
        out = _direct_or_fresnel_sum(n_in, n_sampled, spectrum, phase_x, phase_y,
                                     k_x, k_y, k0, delta_z, mode, e_x, e_y)

    if one_dim:
        out = out[0]
        n_sampled = n_sampled[0]

    return out, n_sampled


@renamed_arguments(wl="wavelength")
@keyword_options
def wpm_propagate(n_func, field_z, x, y, z, delta_z, wavelength, *, n_sampling="mid",
                  method="auto", fresnel=None, n_in=None):
    """Propagate a field through one slice with the WPM.

    Parameters
    ----------
    n_func : callable
        Refractive index n = n_func(X, Y, z) with gridded X, Y (as from
        np.meshgrid(x, y)). May be complex (n + i*kappa, kappa > 0 absorbs).
        n_func() is called once per slice (more often for n_sampling=int)
        with the whole grid, so that it can be vectorized.
    field_z : array
        Sampled field at z, shape (len(y), len(x)). A one-dimensional field
        of shape (len(x),) describes a problem invariant in y (pass y=None);
        n_func then receives one-dimensional X and Y = 0.
    x, y : arrays
        Equidistant coordinate arrays. y is ignored for one-dimensional
        fields.
    z : number
        Current z position.
    delta_z : number
        Distance to propagate.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    n_sampling : "mid", "start" or int, optional
        Where in the slice [z, z + delta_z] the index is sampled: in the
        middle (default), at the start, or averaged with an n_sampling point
        Gauss-Legendre quadrature.
    method : "auto", "direct" or "levels", optional
        Implementation of the WPM sum, see the module docstring. Both give the
        same result; "auto" picks the faster one.
    fresnel : None, "s", "p", "x", "y" or (e_x, e_y), optional
        Fresnel transmission at index steps, see the module docstring. None
        (default) is the plain WPM. "s" ("TE") and "p" ("TM") use t_s or t_p
        for every plane wave. For fields invariant in y, "s" describes E
        along y. A Jones vector (e_x, e_y), or "x" and "y" for linear
        polarization, projects each plane wave onto s and p and the
        transmitted field back onto the Jones vector.
    n_in : number or array, optional
        Index of the medium the field is in before the slice, used with
        fresnel. Default: n_func sampled in the slice [z - delta_z, z].

    Returns
    -------
    field_propagated : array
        Field at z + delta_z, same shape as field_z.

    Notes
    -----
    The plane wave decomposition uses the centered DFT of pyoptics.fft, i.e.
    phases refer to the grid point x[N//2], y[M//2]. Any equidistant grid
    works, centered or not.
    """

    out, _ = _wpm_step(n_func, field_z, x, y, z, delta_z, wavelength, n_sampling,
                       method, fresnel, n_in)
    return out


@renamed_arguments(wl="wavelength")
@keyword_options
def wpm_propagate_z(n_func, field, x, y, z_vals, wavelength, *, n_sampling="mid",
                    method="auto", fresnel=None, n_in=None):
    """Propagate a field through the slices between consecutive z_vals and
    return the field at all z_vals.

    Parameters
    ----------
    n_func : callable
        n_func(X, Y, z), see wpm_propagate().
    field : array
        Field at z_vals[0], shape (len(y), len(x)), or (len(x),) for a problem
        invariant in y (pass y=None).
    x, y : arrays
        Coordinate arrays.
    z_vals : array
        Increasing (or decreasing) z positions. Need not be equidistant.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    n_sampling, method, fresnel : optional
        See wpm_propagate().
    n_in : number or array, optional
        With fresnel: index of the medium the field is in at z_vals[0], see
        wpm_propagate(). After that, each slice uses the index of the
        previous one.

    Returns
    -------
    fields : array
        Fields at z_vals, shape (len(z_vals),) + field.shape. fields[0] is the
        input field.
    """

    z_vals = np.asarray(z_vals, dtype=np.float64)
    field = np.asarray(field, dtype=np.complex128)

    fields = np.empty((len(z_vals),) + field.shape, dtype=np.complex128)
    fields[0] = field
    n_prev = n_in
    for k in range(1, len(z_vals)):
        z, dz = z_vals[k-1], z_vals[k] - z_vals[k-1]
        fields[k], n_sampled = _wpm_step(n_func, fields[k-1], x, y, z, dz, wavelength,
                                         n_sampling, method, fresnel, n_prev)
        n_prev = n_sampled

    return fields
