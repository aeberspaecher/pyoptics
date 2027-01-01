"""Slab waveguides: the asymmetric three-layer slab, multilayer slabs,
the effective index method and the directional coupler.

The planar waveguide of integrated optics is a film of index n_f and
thickness d on a substrate n_s, under a cover n_c (air or another oxide),
with n_f > n_s >= n_c. A guided mode of effective index N (propagation
constant beta = k0 N, n_s < N < n_f) has the transverse wave numbers

    kappa = k0 sqrt(n_f**2 - N**2)     (film, oscillating)
    gamma_s = k0 sqrt(N**2 - n_s**2)   (substrate, decaying)
    gamma_c = k0 sqrt(N**2 - n_c**2)   (cover, decaying)

and satisfies the transverse resonance condition (`slab_modes()`)

    kappa d = m pi + atan(eta_s gamma_s/kappa) + atan(eta_c gamma_c/kappa),

with eta = 1 for TE (E parallel to the layers) and eta = n_f**2/n**2 for
TM. In the normalized variables of Kogelnik and Ramaswamy, V = k0 d
sqrt(n_f**2 - n_s**2), b = (N**2 - n_s**2)/(n_f**2 - n_s**2) and the
asymmetry a = (n_s**2 - n_c**2)/(n_f**2 - n_s**2), one b-V diagram per
asymmetry holds for all slabs (`normalized_b()`); an asymmetric slab has a
cutoff even for its fundamental mode, V_0 = atan(sqrt(a)).

Slabs of several layers are solved with a transfer matrix for the field
and its (weighted) derivative (`multilayer_modes()`, `multilayer_field()`).
Two parallel slabs form a directional coupler: the even and odd
supermodes beat with the coupling length L_c = lambda/(2 (N_even - N_odd))
(`coupling_length()`), compared with coupled-mode theory
(`cmt_coupling_coefficient()`). A rib waveguide, two-dimensional, is
reduced to two slab problems by the effective index method
(`effective_index_method()`), checked against a scalar finite-difference
mode solver of the cross section (`scalar_modes_2d()`).

Conventions: lengths in the unit of the wavelength; fields are E_y (TE)
or H_y (TM) across x, real, with the mode travelling along z.

References
----------
H. Kogelnik and V. Ramaswamy, "Scaling rules for thin-film optical
waveguides", Appl. Opt. 13, 1857-1862 (1974).

K. Okamoto, "Fundamentals of Optical Waveguides", 2nd ed., Academic Press
(2006), chapters 2 and 4.

A. Yariv and P. Yeh, "Photonics", 6th ed., Oxford University Press
(2007), chapter 3.

D. Marcuse, "Theory of Dielectric Optical Waveguides", 2nd ed., Academic
Press (1991), chapter 1.

G. B. Hocker and W. K. Burns, "Mode dispersion in diffused channel
waveguides by the effective index method", Appl. Opt. 16, 113-118 (1977).
"""

import numpy as np
from scipy.optimize import brentq

__all__ = ["normalized_parameters", "normalized_b", "cutoff_thickness", "slab_modes", "mode_field",
           "confinement_factor", "effective_thickness", "multilayer_modes", "multilayer_field",
           "coupling_length", "cmt_coupling_coefficient", "effective_index_method", "scalar_modes_2d"]


def _eta(n_f, n, pol):
    if pol == "TE":
        return 1.0
    if pol == "TM":
        return (n_f/n)**2
    raise ValueError("pol must be 'TE' or 'TM'")


def normalized_parameters(d, n_f, n_s, n_c, wavelength, pol="TE"):
    """V number and asymmetry of a three-layer slab.

    Parameters
    ----------
    d, n_f, n_s, n_c, wavelength : numbers
        Vacuum wavelength in the unit of the other lengths.
    pol : "TE" or "TM"

    Returns
    -------
    V : number
        k0 d sqrt(n_f**2 - n_s**2).
    a : number
        Asymmetry (n_s**2 - n_c**2)/(n_f**2 - n_s**2), for TM times
        (n_f/n_c)**4 as in Kogelnik and Ramaswamy.
    """

    V = 2*np.pi/wavelength*d*np.sqrt(n_f**2 - n_s**2)
    a = (n_s**2 - n_c**2)/(n_f**2 - n_s**2)
    if pol == "TM":
        a *= (n_f/n_c)**4
    return V, a


def normalized_b(V, a=0.0, m=0):
    """Normalized propagation constant b of the TE mode m of a slab of
    asymmetry a, from V sqrt(1 - b) = m pi + atan(sqrt(b/(1 - b)))
    + atan(sqrt((b + a)/(1 - b))).

    Parameters
    ----------
    V : number or array
    a : number, optional
    m : int, optional

    Returns
    -------
    number or array
        b in (0, 1); nan below the cutoff V_m = m pi + atan(sqrt(a)).
    """

    def f(b, V):
        s = np.sqrt(1 - b)
        return V*s - m*np.pi - np.arctan(np.sqrt(b)/s) - np.arctan(np.sqrt(b + a)/s)

    Vs = np.atleast_1d(np.asarray(V, dtype=float))
    out = np.full(Vs.shape, np.nan)
    for i, v in enumerate(Vs):
        if f(0.0, v) > 0:
            out[i] = brentq(f, 0.0, 1 - 1e-15, args=(v,), xtol=1e-14)
    return out[0] if np.ndim(V) == 0 else out


def cutoff_thickness(m, n_f, n_s, n_c, wavelength, pol="TE"):
    """Film thickness at which the mode m starts to be guided (N = n_s).

    Parameters
    ----------
    m : int
    n_f, n_s, n_c, wavelength : numbers
        Vacuum wavelength in the unit of the other lengths.
    pol : "TE" or "TM"

    Returns
    -------
    number
    """

    k0 = 2*np.pi/wavelength
    kappa = k0*np.sqrt(n_f**2 - n_s**2)
    g_c = k0*np.sqrt(max(n_s**2 - n_c**2, 0.0))
    return (m*np.pi + np.arctan(_eta(n_f, n_c, pol)*g_c/kappa))/kappa


def _wavenumbers(N, n_f, n_s, n_c, k0):
    return (k0*np.sqrt(np.clip(n_f**2 - N**2, 0, None)), k0*np.sqrt(np.clip(N**2 - n_s**2, 0, None)),
            k0*np.sqrt(np.clip(N**2 - n_c**2, 0, None)))


def slab_modes(d, n_f, n_s, n_c, wavelength, pol="TE"):
    """Effective indices of the guided modes of a three-layer slab.

    Parameters
    ----------
    d : number
        Film thickness.
    n_f, n_s, n_c : numbers
        Film, substrate and cover index (n_f > n_s, n_c).
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    pol : "TE" or "TM"

    Returns
    -------
    array
        N of the modes m = 0, 1, ..., decreasing.
    """

    k0 = 2*np.pi/wavelength
    e_s, e_c = _eta(n_f, n_s, pol), _eta(n_f, n_c, pol)
    N_min = max(n_s, n_c)

    def F(N, m):
        kappa, g_s, g_c = _wavenumbers(N, n_f, n_s, n_c, k0)
        return kappa*d - m*np.pi - np.arctan(e_s*g_s/kappa) - np.arctan(e_c*g_c/kappa)

    out = []
    m = 0
    lo, hi = N_min*(1 + 1e-15), n_f*(1 - 1e-15)
    while F(lo, m) > 0:
        out.append(brentq(F, lo, hi, args=(m,), xtol=1e-15, rtol=1e-15))
        m += 1
    return np.array(out)


def _field_parameters(d, n_f, n_s, n_c, wavelength, N, pol):
    k0 = 2*np.pi/wavelength
    kappa, g_s, g_c = _wavenumbers(N, n_f, n_s, n_c, k0)
    phi_s = np.arctan(_eta(n_f, n_s, pol)*g_s/kappa)
    return kappa, g_s, g_c, phi_s


def mode_field(x, d, n_f, n_s, n_c, wavelength, N, pol="TE"):
    """Transverse field of a mode of the slab (substrate x < 0, film
    0 <= x <= d, cover x > d), E_y for TE and H_y for TM, scaled so
    that the film field is cos(kappa x - phi_s).

    Parameters
    ----------
    x : array
    d, n_f, n_s, n_c, wavelength : numbers
        Vacuum wavelength in the unit of the other lengths.
    N : number
        Effective index of the mode (from `slab_modes()`).
    pol : "TE" or "TM"

    Returns
    -------
    array
    """

    kappa, g_s, g_c, phi_s = _field_parameters(d, n_f, n_s, n_c, wavelength, N, pol)
    x = np.asarray(x, dtype=float)
    film = np.cos(kappa*x - phi_s)
    sub = np.cos(phi_s)*np.exp(g_s*np.minimum(x, 0))
    cov = np.cos(kappa*d - phi_s)*np.exp(-g_c*np.maximum(x - d, 0))
    return np.where(x < 0, sub, np.where(x > d, cov, film))


def confinement_factor(d, n_f, n_s, n_c, wavelength, N, pol="TE"):
    """Fraction of the mode power in the film (analytic integrals of the
    field; TM weighted with 1/n**2).

    Parameters
    ----------
    d, n_f, n_s, n_c, wavelength, N : numbers
        Vacuum wavelength in the unit of the other lengths.
    pol : "TE" or "TM"

    Returns
    -------
    number
    """

    kappa, g_s, g_c, phi_s = _field_parameters(d, n_f, n_s, n_c, wavelength, N, pol)
    w = (lambda n: 1.0) if pol == "TE" else (lambda n: 1/n**2)
    film = d/2 + (np.sin(2*(kappa*d - phi_s)) + np.sin(2*phi_s))/(4*kappa)
    sub = np.cos(phi_s)**2/(2*g_s)
    cov = np.cos(kappa*d - phi_s)**2/(2*g_c)
    P_f = w(n_f)*film
    return P_f/(P_f + w(n_s)*sub + w(n_c)*cov)


def effective_thickness(d, n_f, n_s, n_c, wavelength, N, pol="TE"):
    """Effective thickness of the mode, d + 1/gamma_s + 1/gamma_c (TE): the
    film plus the penetration depths of the evanescent tails (the
    Goos-Hänchen shift seen across the slab).

    Parameters
    ----------
    d, n_f, n_s, n_c, wavelength, N : numbers
        Vacuum wavelength in the unit of the other lengths.
    pol : "TE" or "TM"
        (TM: the penetration depths of Kogelnik and Ramaswamy.)

    Returns
    -------
    number
    """

    k0 = 2*np.pi/wavelength
    kappa, g_s, g_c = _wavenumbers(N, n_f, n_s, n_c, k0)
    if pol == "TE":
        return d + 1/g_s + 1/g_c

    def q(n):
        return (N/n_f)**2 + (N/n)**2 - 1

    return d + 1/(q(n_s)*g_s) + 1/(q(n_c)*g_c)


def _transfer(N, indices, thicknesses, n_sub, n_cover, k0, pol):
    """Propagate (F, w F') from the substrate through the layers; return the
    mismatch at the cover and the list of start vectors of each layer."""

    n_ref = max(indices)
    w = (lambda n: 1.0) if pol == "TE" else (lambda n: (n_ref/n)**2)
    g_s = k0*np.sqrt(N**2 - n_sub**2)
    v = np.array([1.0, w(n_sub)*g_s])
    starts = []
    for n, t in zip(indices, thicknesses):
        starts.append(v.copy())
        q2 = k0**2*(n**2 - N**2)
        wn = w(n)
        if q2 > 0:
            q = np.sqrt(q2)
            M = np.array([[np.cos(q*t), np.sin(q*t)/(wn*q)], [-wn*q*np.sin(q*t), np.cos(q*t)]])
        elif q2 < 0:
            p = np.sqrt(-q2)
            M = np.array([[np.cosh(p*t), np.sinh(p*t)/(wn*p)], [wn*p*np.sinh(p*t), np.cosh(p*t)]])
        else:
            M = np.array([[1.0, t/wn], [0.0, 1.0]])
        v = M @ v
        s = np.abs(v).max()
        v /= s
        starts = [st/s for st in starts]
    g_c = k0*np.sqrt(N**2 - n_cover**2)
    return v[1] + w(n_cover)*g_c*v[0], starts


def multilayer_modes(indices, thicknesses, n_sub, n_cover, wavelength, pol="TE", samples=4000):
    """Effective indices of the guided modes of a stack of layers between a
    substrate and a cover, from the transfer matrix of (F, w F').

    Parameters
    ----------
    indices, thicknesses : sequences
        The layers from the substrate side up.
    n_sub, n_cover : numbers
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    pol : "TE" or "TM"
    samples : int, optional
        Points of the scan for sign changes in N; local minima of the
        mismatch without a sign change are scanned again more finely, so
        that nearly degenerate modes are found as well.

    Returns
    -------
    array
        N of the guided modes, decreasing.
    """

    k0 = 2*np.pi/wavelength
    lo, hi = max(n_sub, n_cover), max(indices)
    N = np.linspace(lo, hi, samples + 2)[1:-1]

    def g(n):
        return _transfer(n, indices, thicknesses, n_sub, n_cover, k0, pol)[0]

    def scan(N, depth):
        vals = np.array([g(n) for n in N])
        roots = [brentq(g, N[i], N[i + 1], xtol=1e-15, rtol=1e-15)
                 for i in np.flatnonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))]
        if depth > 0:
            # a local minimum of |g| without a sign change can hide a pair of
            # close roots (the supermodes of weakly coupled guides): zoom in
            a = np.abs(vals)
            same = np.sign(vals[:-2]) == np.sign(vals[2:])
            for i in np.flatnonzero((a[1:-1] < a[:-2]) & (a[1:-1] < a[2:]) & same) + 1:
                roots += scan(np.linspace(N[i - 1], N[i + 1], 201)[1:-1], depth - 1)
        return roots

    roots = np.array(sorted(scan(N, 6), reverse=True))
    if len(roots) > 1:          # drop duplicates found at several zoom levels
        roots = roots[np.r_[True, np.abs(np.diff(roots)) > 1e-13]]
    return roots


def multilayer_field(x, indices, thicknesses, n_sub, n_cover, wavelength, N, pol="TE"):
    """Field of a mode of the stack (substrate below x = 0, the layers from
    x = 0 up), scaled to a maximum abs(field) of 1.

    Parameters
    ----------
    x : array
    indices, thicknesses : sequences
    n_sub, n_cover, wavelength, N : numbers
        Vacuum wavelength in the unit of the other lengths.
    pol : "TE" or "TM"

    Returns
    -------
    array
    """

    k0 = 2*np.pi/wavelength
    _, starts = _transfer(N, indices, thicknesses, n_sub, n_cover, k0, pol)
    n_ref = max(indices)
    w = (lambda n: 1.0) if pol == "TE" else (lambda n: (n_ref/n)**2)
    x = np.asarray(x, dtype=float)
    F = np.empty_like(x)
    z = np.r_[0.0, np.cumsum(thicknesses)]
    g_s = k0*np.sqrt(N**2 - n_sub**2)
    sub = x < 0
    F[sub] = starts[0][0]*np.exp(g_s*x[sub])
    for j, (n, t) in enumerate(zip(indices, thicknesses)):
        sel = (x >= z[j]) & (x <= z[j + 1])
        s = x[sel] - z[j]
        F0, D0 = starts[j]
        q2 = k0**2*(n**2 - N**2)
        wn = w(n)
        if q2 > 0:
            q = np.sqrt(q2)
            F[sel] = F0*np.cos(q*s) + D0*np.sin(q*s)/(wn*q)
        elif q2 < 0:
            p = np.sqrt(-q2)
            F[sel] = F0*np.cosh(p*s) + D0*np.sinh(p*s)/(wn*p)
        else:
            F[sel] = F0 + D0*s/wn
    top = x > z[-1]
    if np.any(top):
        n, t = indices[-1], thicknesses[-1]
        F0, D0 = starts[-1]
        q2 = k0**2*(n**2 - N**2)
        wn = w(n)
        if q2 > 0:
            q = np.sqrt(q2)
            F_top = F0*np.cos(q*t) + D0*np.sin(q*t)/(wn*q)
        elif q2 < 0:
            p = np.sqrt(-q2)
            F_top = F0*np.cosh(p*t) + D0*np.sinh(p*t)/(wn*p)
        else:
            F_top = F0 + D0*t/wn
        g_c = k0*np.sqrt(N**2 - n_cover**2)
        F[top] = F_top*np.exp(-g_c*(x[top] - z[-1]))
    return F/np.abs(F).max()


def coupling_length(N_even, N_odd, wavelength):
    """Length over which a directional coupler transfers all power from one
    guide to the other: the beat length of the supermodes over two,
    L_c = lambda/(2 (N_even - N_odd)).

    Parameters
    ----------
    N_even, N_odd, wavelength : numbers
        Vacuum wavelength in the unit of the other lengths.

    Returns
    -------
    number
    """

    return wavelength/(2*(N_even - N_odd))


def cmt_coupling_coefficient(d, gap, n_f, n_s, wavelength, N=None):
    """Coupling coefficient kappa_c of two identical symmetric slabs (TE,
    film d, index n_f, in n_s, separated by gap) from coupled-mode theory:

        kappa_c = 2 h**2 p exp(-p gap)/(beta (d + 2/p) (h**2 + p**2)),

    with h and p the transverse wave numbers in the film and outside. The
    power transfers completely over L_c = pi/(2 kappa_c).

    Parameters
    ----------
    d, gap, n_f, n_s, wavelength : numbers
        Vacuum wavelength in the unit of the other lengths.
    N : number, optional
        Effective index of the single guide (computed if not given).

    Returns
    -------
    number
    """

    if N is None:
        N = slab_modes(d, n_f, n_s, n_s, wavelength)[0]
    k0 = 2*np.pi/wavelength
    h = k0*np.sqrt(n_f**2 - N**2)
    p = k0*np.sqrt(N**2 - n_s**2)
    beta = k0*N
    return 2*h**2*p*np.exp(-p*gap)/(beta*(d + 2/p)*(h**2 + p**2))


def effective_index_method(width, height, slab_height, n_f, n_s, n_c, wavelength, pol="TE", mode=(0, 0)):
    """Effective index of a rib (or ridge, slab_height = 0) waveguide by the
    effective index method: the vertical slabs under the rib and beside it
    give the effective indices of a horizontal slab of the rib width.

    Parameters
    ----------
    width : number
        Rib width.
    height, slab_height : numbers
        Film thickness under the rib and beside it.
    n_f, n_s, n_c, wavelength : numbers
        Vacuum wavelength in the unit of the other lengths.
    pol : "TE", "TM" or "scalar"
        Quasi-TE (E mostly horizontal: TE in the vertical step, TM in the
        horizontal one), quasi-TM, or the scalar wave equation (TE
        formulas in both steps, for comparison with a scalar solver).
    mode : (int, int), optional
        Mode numbers in the horizontal and the vertical direction.

    Returns
    -------
    number
        Effective index, or nan if the mode is not guided (also if its
        index lies below that of the substrate or the cover, into which it
        would leak).
    """

    v_pol, h_pol = {"TE": ("TE", "TM"), "TM": ("TM", "TE"), "scalar": ("TE", "TE")}[pol]
    mx, my = mode
    N_rib = slab_modes(height, n_f, n_s, n_c, wavelength, v_pol)
    if len(N_rib) <= my:
        return np.nan
    N_rib = N_rib[my]
    if slab_height > 0:
        N_out = slab_modes(slab_height, n_f, n_s, n_c, wavelength, v_pol)
        N_out = N_out[my] if len(N_out) > my else max(n_s, n_c)
    else:                       # ridge: beside it only the cover above the substrate
        N_out = n_c
    N = slab_modes(width, N_rib, N_out, N_out, wavelength, h_pol)
    return N[mx] if len(N) > mx and N[mx] > max(n_s, n_c) else np.nan


def scalar_modes_2d(n, x, y, wavelength, num_modes=1):
    """Guided modes of a cross section n(x, y) from the scalar wave
    equation, (laplacian + k0**2 n**2) u = beta**2 u, by second order
    finite differences with zero field at the edges of the window.

    Parameters
    ----------
    n : 2D array, shape (len(y), len(x))
    x, y : 1D arrays
        Equidistant coordinates.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    num_modes : int, optional

    Returns
    -------
    N : array
        Effective indices, decreasing.
    fields : array, shape (num_modes, len(y), len(x))
    """

    from scipy import sparse
    from scipy.sparse.linalg import eigsh

    ny, nx = n.shape
    hx, hy = x[1] - x[0], y[1] - y[0]
    k0 = 2*np.pi/wavelength

    def lap1(m, h):
        return sparse.diags([np.full(m - 1, 1.0), np.full(m, -2.0), np.full(m - 1, 1.0)], [-1, 0, 1])/h**2

    A = sparse.kron(sparse.identity(ny), lap1(nx, hx)) + sparse.kron(lap1(ny, hy), sparse.identity(nx)) \
        + sparse.diags((k0*n).ravel()**2)
    sigma = (k0*n.max())**2
    vals, vecs = eigsh(A.tocsc(), k=num_modes, sigma=sigma, which="LM")
    order = np.argsort(vals)[::-1]
    N = np.sqrt(vals[order])/k0
    fields = vecs[:, order].T.reshape(num_modes, ny, nx)
    return N, fields
