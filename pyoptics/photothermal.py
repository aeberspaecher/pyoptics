#!/usr/bin/env python

"""Photothermal common-path interferometry (PCI) for weak absorption.

A chopped pump beam heats an absorbing sample a little; the modulated
temperature T changes the index by dn/dT T and leaves a weak phase bump in a
second, larger probe beam that crosses the pump at a small angle. Behind the
sample the disturbed centre of the probe interferes with the undisturbed rest
of the same beam (the "common path"), and a photodiode behind a pinhole on
the probe axis sees an intensity modulation that a lock-in amplifier picks
up (Alexandrovski et al. 2009). Notebook 507 (photothermal common-path
interferometry) shows the whole chain.

The chain modelled here:

1. Heat. The modulated temperature of a Gaussian pump of 1/e**2 radius
   ``w_pump`` in a slab with insulated faces (no heat flow into the air),
   absorbed in the bulk and on the two surfaces (coatings), with the pump
   taken as a cylinder of constant radius (its Rayleigh range is long
   compared with the overlap). The heat equation is solved exactly in the
   transverse Fourier domain, with q = (q_x, q_y) and
   beta = sqrt(q**2 - i omega/D), D = kappa/(rho c)::

       T(q, z) = Q_b(q)/(kappa beta**2)
                 + Q_1(q) cosh(beta (L - z))/(kappa beta sinh(beta L))
                 + Q_2(q) cosh(beta z)/(kappa beta sinh(beta L)),

   Q(q) = P_abs exp(-q**2 w_pump**2/8) for the absorbed power per length
   (bulk) or per surface. All quantities are complex amplitudes of the
   modulation, a(t) = Re(a exp(-i omega t)) in the pyoptics time convention,
   so a positive phase of T is a lag behind the pump.

2. Phase. The probe crosses the pump axis at the depth ``z_c`` under the
   internal angle ``theta`` and runs straight (the thermal deflection is a
   few microradians). Its phase is the line integral
   phi = k dn/dT int T ds along each probe ray; with the shift theorem the
   integral over the depth is done analytically for every q.

3. Detection. The probe field E_0 exp(i phi) is propagated to a pinhole at
   the distance d behind the crossing (Fresnel integral for the axis point).
   For small phases the relative intensity change on the axis is linear in
   phi::

       S = Delta I/I = -2 Im(F_d[E_0 phi]/F_d[E_0]),

   and a complex phi (the lock-in amplitude) gives the complex lock-in
   signal by linearity.

Units are SI throughout (metres, watts, kelvin, seconds).

References
----------
A. Alexandrovski, M. Fejer, A. Markosian and R. Route, "Photothermal
common-path interferometry (PCI): new developments", Proc. SPIE 7193,
71930D (2009).

H. S. Carslaw and J. C. Jaeger, Conduction of Heat in Solids, 2nd ed.,
Oxford (1959), chapter 10 (periodic sources).
"""

import numpy as np
from scipy.special import kv

from .utils import keyword_options, grid2d
from . import fft as _fft


# Fused silica (Corning 7980 / Suprasil class) near room temperature. dn/dT
# is the value at 633 nm; it is the main term for a transmitted probe in
# glass, but stress-optic and expansion terms add some 10 %, which an
# absolute calibration with a known absorber takes care of.
FUSED_SILICA = dict(kappa=1.38, rho=2201.0, c=740.0, dn_dT=9.8e-6, n=1.457)

# z-cut crystalline quartz, pump along the optic axis: kappa is the
# conductivity across the axis, kappa_z along it. The probe, a few degrees
# off the axis, is an ordinary wave: dn_o/dT at 633 nm is negative. Thermal
# expansion (13e-6/K across the axis) makes the stress-optic terms
# comparable to dn/dT here, so absolute numbers need a quartz reference.
CRYSTAL_QUARTZ = dict(kappa=6.2, kappa_z=10.7, rho=2649.0, c=740.0, dn_dT=-5.5e-6, n=1.543)

# Schott N-BK7: low conductivity, small absolute dn/dT at 633 nm, large
# expansion (7.1e-6/K); the dn/dT-only model is a rough guide here too.
N_BK7 = dict(kappa=1.114, rho=2510.0, c=858.0, dn_dT=2.4e-6, n=1.515)


def diffusivity(kappa, rho, c):
    """Thermal diffusivity D = kappa/(rho c) in m**2/s.

    Parameters
    ----------
    kappa : number
        Thermal conductivity (W/(m K)).
    rho : number
        Density (kg/m**3).
    c : number
        Specific heat (J/(kg K)).

    Returns
    -------
    D : number
        Diffusivity (m**2/s).
    """

    return kappa/(rho*c)


def diffusion_length(D, f):
    """Thermal diffusion length mu = sqrt(D/(pi f)) at the chopping frequency f.

    A temperature wave of frequency f decays as exp(-r/mu) and lags by r/mu
    radians.

    Parameters
    ----------
    D : number
        Thermal diffusivity (m**2/s).
    f : number
        Modulation frequency (Hz).

    Returns
    -------
    mu : number
        Diffusion length (m).
    """

    return np.sqrt(D/(np.pi*f))


def _beta(Q2, D, f):
    """beta = sqrt(q**2 - i omega/D) with Re(beta) > 0."""

    return np.sqrt(Q2 - 1j*2*np.pi*f/D + 0j)


def line_source_temperature(r, P_per_length, kappa, D, f):
    """Modulated temperature around a thin line source in an infinite medium.

    T(r) = P'/(2 pi kappa) K_0(sigma r), sigma = sqrt(-i omega/D) with
    Re(sigma) > 0: the limit of a pump much thinner than the diffusion
    length (Carslaw and Jaeger, section 10.4).

    Parameters
    ----------
    r : array
        Distance from the line (m), > 0.
    P_per_length : number
        Amplitude of the absorbed power per length (W/m).
    kappa, D : numbers
        Conductivity (W/(m K)) and diffusivity (m**2/s).
    f : number
        Modulation frequency (Hz).

    Returns
    -------
    T : complex array
        Complex temperature amplitude (K).
    """

    sigma = np.sqrt(-1j*2*np.pi*f/D)
    return P_per_length/(2*np.pi*kappa)*kv(0, sigma*np.asarray(r, dtype=float))


def _q_grid(x, y):
    dx, dy = x[1] - x[0], y[1] - y[0]
    qx = 2*np.pi*np.fft.fftfreq(len(x), dx)
    qy = 2*np.pi*np.fft.fftfreq(len(y), dy)
    return np.meshgrid(qx, qy)


def _to_space(F, x, y):
    """Inverse FFT of a spectrum F(q) of a function centred at x = y = 0 on a
    grid with x[N//2] = y[M//2] = 0 (as from grid2d with symmetric limits)."""

    dx, dy = x[1] - x[0], y[1] - y[0]
    # the spectrum refers to the origin; ifft puts the origin at index 0
    f = _fft.ifft2(F)/(dx*dy)
    i0, j0 = np.argmin(np.abs(x)), np.argmin(np.abs(y))
    return np.roll(np.roll(f, i0, axis=1), j0, axis=0)


def _check_origin(x, y, name):
    i0, j0 = np.argmin(np.abs(x)), np.argmin(np.abs(y))
    if abs(x[i0]) > 1e-9*abs(x[1] - x[0]) or abs(y[j0]) > 1e-9*abs(y[1] - y[0]):
        raise ValueError(f"{name}: the grid must contain the origin x = y = 0")


def bulk_temperature(x, y, P_per_length, w_pump, kappa, D, f):
    """Modulated temperature of a Gaussian pump cylinder in an infinite medium.

    The pump has the 1/e**2 intensity radius w_pump and deposits the power
    amplitude P_per_length per length; the temperature is independent of z.

    Parameters
    ----------
    x, y : arrays
        Equidistant coordinates containing 0 (m). The window should exceed
        a few diffusion lengths, since the FFT solution is periodic.
    P_per_length : number
        Absorbed power amplitude per length (W/m), e.g. alpha*P for the
        absorption coefficient alpha (1/m).
    w_pump : number
        Pump radius (m).
    kappa, D : numbers
        Conductivity (W/(m K)) and diffusivity (m**2/s).
    f : number
        Modulation frequency (Hz).

    Returns
    -------
    T : complex array, shape (len(y), len(x))
        Complex temperature amplitude (K).
    """

    _check_origin(x, y, "bulk_temperature")
    QX, QY = _q_grid(x, y)
    Q2 = QX**2 + QY**2
    beta = _beta(Q2, D, f)
    F = P_per_length*np.exp(-Q2*w_pump**2/8)/(kappa*beta**2)
    return _to_space(F, x, y)


def _surface_kernels(beta, z, L):
    """cosh(beta (L - z))/sinh(beta L) and cosh(beta z)/sinh(beta L) without
    overflow."""

    e2 = np.exp(-2*beta*L)
    front = (np.exp(-beta*z) + np.exp(-beta*(2*L - z)))/(1 - e2)
    back = (np.exp(-beta*(L - z)) + np.exp(-beta*(L + z)))/(1 - e2)
    return front, back


@keyword_options
def slab_temperature(x, y, z, L, w_pump, kappa, D, f, *, P_bulk=0.0, P_front=0.0,
                     P_back=0.0, kappa_z=None):
    """Modulated temperature in a slab 0 <= z <= L with insulated faces.

    Bulk absorption (power per length P_bulk) and absorption on the front
    (z = 0) and back (z = L) surfaces (powers P_front, P_back) of a
    Gaussian pump cylinder along z of radius w_pump. No heat flows into the
    surrounding air.

    Parameters
    ----------
    x, y : arrays
        Equidistant transverse coordinates containing 0 (m).
    z : number or array
        Depths in the slab (m).
    L : number
        Thickness (m).
    w_pump : number
        Pump radius (1/e**2 intensity) (m).
    kappa, D : numbers
        Conductivity (W/(m K)) and diffusivity (m**2/s).
    f : number
        Modulation frequency (Hz).
    P_bulk : number, optional
        Absorbed power amplitude per length in the bulk (W/m).
    P_front, P_back : numbers, optional
        Power amplitudes absorbed on the surfaces (W).
    kappa_z : number, optional
        Conductivity along z (the pump axis) for a uniaxial crystal cut
        with its axis along z, e.g. z-cut crystalline quartz; kappa is then
        the transverse conductivity and D = kappa/(rho c). Defaults to
        kappa (isotropic). The depth dependence of the surface terms then
        has beta_z = sqrt(kappa/kappa_z) beta.

    Returns
    -------
    T : complex array, shape (len(z), len(y), len(x)) (no first axis for a
        scalar z)
        Complex temperature amplitude (K).
    """

    _check_origin(x, y, "slab_temperature")
    QX, QY = _q_grid(x, y)
    Q2 = QX**2 + QY**2
    beta = _beta(Q2, D, f)
    rz = 1.0 if kappa_z is None else np.sqrt(kappa/kappa_z)
    beta_z = rz*beta
    g = np.exp(-Q2*w_pump**2/8)/kappa
    zs = np.atleast_1d(np.asarray(z, dtype=float))
    out = np.empty((len(zs), len(y), len(x)), dtype=complex)
    for j, zj in enumerate(zs):
        front, back = _surface_kernels(beta_z, zj, L)
        # surface terms: P/(kappa_z beta_z) = rz P/(kappa beta)
        F = g*(P_bulk/beta**2 + rz*(P_front*front + P_back*back)/beta)
        out[j] = _to_space(F, x, y)
    return out[0] if np.ndim(z) == 0 else out


def _int_exp(a, z1, z2):
    """int_{z1}^{z2} exp(a z) dz, safe for a -> 0."""

    a = np.asarray(a, dtype=complex)
    small = np.abs(a) < 1e-12
    a_safe = np.where(small, 1.0, a)
    val = (np.exp(a_safe*z2) - np.exp(a_safe*z1))/a_safe
    return np.where(small, z2 - z1, val)


@keyword_options
def probe_phase(u, y, z_c, theta, L, w_pump, wavelength, kappa, D, f, dn_dT,
                *, P_bulk=0.0, P_front=0.0, P_back=0.0, kappa_z=None):
    """Complex phase amplitude that the heated slab imprints on the probe.

    The pump runs along z through a slab 0 <= z <= L; the probe crosses the
    pump axis at the depth z_c under the internal angle theta, in the x-z
    plane. The probe frame has the transverse coordinates u (in the plane of
    incidence) and y; the probe ray (u, y) crosses the pump axis at the depth
    z_c - u/sin(theta). The phase is k dn/dT int T ds over the part of each
    ray inside the slab, computed in the Fourier domain with the depth
    integral done analytically (see the module docstring).

    Parameters
    ----------
    u, y : arrays
        Equidistant probe coordinates containing 0 (m).
    z_c : number
        Depth of the crossing point (m); may lie outside the slab.
    theta : number
        Crossing angle inside the sample (rad), 0 < theta < pi/2.
    L : number
        Slab thickness (m).
    w_pump : number
        Pump radius (m).
    wavelength : number
        Probe vacuum wavelength (m).
    kappa, D : numbers
        Conductivity (W/(m K)) and diffusivity (m**2/s).
    f : number
        Modulation frequency (Hz).
    dn_dT : number
        Thermo-optic coefficient (1/K).
    P_bulk, P_front, P_back : numbers, optional
        Absorbed power amplitudes, see slab_temperature().
    kappa_z : number, optional
        Conductivity along the pump axis, see slab_temperature().

    Returns
    -------
    phi : complex array, shape (len(y), len(u))
        Complex phase amplitude (rad).
    """

    _check_origin(u, y, "probe_phase")
    c, s = np.cos(theta), np.sin(theta)
    # the ray (u, y) runs at x = u/cos(theta) + (z - z_c) tan(theta): sample
    # the thermal field on the x grid x = u/cos(theta)
    x = u/c
    QX, QY = _q_grid(x, y)
    Q2 = QX**2 + QY**2
    beta = _beta(Q2, D, f)
    g = np.exp(-Q2*w_pump**2/8)/kappa
    gam = 1j*QX*s/c                      # exp(i q_x (z - z_c) tan(theta))
    shift = np.exp(-gam*z_c)
    F = P_bulk/beta**2*_int_exp(gam, 0.0, L)
    if P_front or P_back:
        rz = 1.0 if kappa_z is None else np.sqrt(kappa/kappa_z)
        beta = rz*beta                   # beta_z of the surface terms
        den = 1 - np.exp(-2*beta*L)
        ebL = np.exp(-beta*L)
        # front: (exp(-beta z) + exp(-beta (2 L - z)))/den
        # back:  (exp(-beta (L - z)) + exp(-beta (L + z)))/den
        # written with non-positive real exponents only
        I_minus = _int_exp(gam - beta, 0.0, L)              # int exp((gam - beta) z)
        a = gam + beta
        I_end = _int_exp(a, -L, 0.0)                         # int exp(a (z - L))
        I_plus = np.exp(gam*L - beta*L)*I_end                 # int exp(gam z - beta (2 L - z))
        I_back = np.exp(gam*L)*I_end + ebL*I_minus
        # P/(kappa_z beta_z) = rz**2 P/(kappa beta_z), and g holds 1/kappa
        F = F + rz**2*(P_front*(I_minus + I_plus) + P_back*I_back)/(beta*den)
    F = F*g*shift
    T_int = _to_space(F, x, y)             # int T dz along the ray
    k = 2*np.pi/wavelength
    return k*dn_dT*T_int/c


def gaussian_probe(u, y, w_probe):
    """Collimated Gaussian probe exp(-(u**2 + y**2)/w_probe**2) (waist at the
    crossing).

    Parameters
    ----------
    u, y : arrays
        Coordinates (m).
    w_probe : number
        1/e**2 intensity radius (m).

    Returns
    -------
    E : array, shape (len(y), len(u))
    """

    U, Y = np.meshgrid(u, y)
    return np.exp(-(U**2 + Y**2)/w_probe**2).astype(complex)


def on_axis_field(E, u, y, d, wavelength, method="auto", tol=1e-7):
    """Scalar field on the axis point (0, 0) at the distance d.

    Two exact evaluations of the propagated field at a single point, neither
    of which suffers from the periodic window of an FFT propagator:

    - "direct": the Fresnel integral
      E(0, d) = exp(i k d)/(i wavelength d) sum E exp(i k r**2/(2 d)) du dy
      over the pixels where abs(E) > tol max(abs(E)). The chirp must be
      sampled on that support, d >= 2 r_max du/wavelength.
    - "spectrum": the angular spectrum sum
      E(0, d) = sum_q E(q) exp(i k_z(q) d) (Rayleigh-Sommerfeld, evanescent
      waves dropped). Light from the periodic copies of the window reaches
      the axis only for large d, so this is the method for short distances.

    "auto" takes "direct" where its chirp is sampled and "spectrum" else.
    For the paraxial beams here both agree to well below 1e-3 where both
    apply.

    Parameters
    ----------
    E : array, shape (len(y), len(u))
        Field in the plane z = 0.
    u, y : arrays
        Equidistant coordinates containing 0 (m).
    d : number
        Distance (m), > 0.
    wavelength : number
        Vacuum wavelength (m).
    method : {"auto", "direct", "spectrum"}, optional
    tol : number, optional
        Relative amplitude below which pixels count as outside the support.

    Returns
    -------
    E0 : complex
        Field on the axis.
    """

    k = 2*np.pi/wavelength
    du, dy = u[1] - u[0], y[1] - y[0]
    U, Y = np.meshgrid(u, y)
    R2 = U**2 + Y**2
    A = np.abs(E)
    sup = A > tol*A.max() if A.max() > 0 else np.ones(E.shape, bool)
    r_max = np.sqrt(R2[sup].max()) if np.any(sup) else 0.0
    d_min = 2*r_max*max(du, dy)/wavelength
    if method == "auto":
        method = "direct" if d >= d_min else "spectrum"
    if method == "direct":
        chirp = np.exp(1j*k*R2[sup]/(2*d))
        return np.exp(1j*k*d)/(1j*wavelength*d)*np.sum(E[sup]*chirp)*du*dy
    if method != "spectrum":
        raise ValueError("on_axis_field: method must be 'auto', 'direct' or 'spectrum'")
    i0, j0 = np.argmin(np.abs(u)), np.argmin(np.abs(y))
    F = _fft.fft2(np.roll(np.roll(E, -i0, axis=1), -j0, axis=0))
    QX, QY = _q_grid(u, y)
    kz2 = k**2 - QX**2 - QY**2
    prop = np.where(kz2 > 0, np.exp(1j*np.sqrt(np.abs(kz2))*d), 0.0)
    return np.mean(F*prop)


def _auto_method(E, u, y, d, wavelength, tol=1e-7):
    U, Y = np.meshgrid(u, y)
    A = np.abs(E)
    r_max = np.sqrt((U**2 + Y**2)[A > tol*A.max()].max())
    d_min = 2*r_max*max(u[1] - u[0], y[1] - y[0])/wavelength
    return "direct" if d >= d_min else "spectrum"


def pinhole_signal(E, phi, u, y, d, wavelength, method="auto"):
    """Relative on-axis intensity change Delta I/I from a small phase phi.

    S = -2 Im(F_d[E phi]/F_d[E]) to first order in phi. For a complex phi
    (a lock-in amplitude) the real and imaginary parts are treated
    separately and combined: the result is the complex lock-in amplitude of
    Delta I/I.

    Parameters
    ----------
    E : array
        Unperturbed probe field at the crossing, shape (len(y), len(u)).
    phi : array
        Real or complex phase amplitude (rad), same shape.
    u, y : arrays
        Coordinates (m).
    d : number or array
        Distance(s) to the pinhole (m).
    wavelength : number
        Vacuum wavelength (m).
    method : {"auto", "direct", "spectrum"}, optional
        See on_axis_field().

    Returns
    -------
    S : complex or array
        Signal amplitude, Delta I/I.
    """

    phi = np.asarray(phi)
    ds = np.atleast_1d(np.asarray(d, dtype=float))
    out = np.empty(len(ds), dtype=complex)
    for j, dj in enumerate(ds):
        # the support of E decides the method for all three
        m = method
        if m == "auto":
            m = _auto_method(E, u, y, dj, wavelength)
        E0 = on_axis_field(E, u, y, dj, wavelength, m)
        r_re = on_axis_field(E*phi.real, u, y, dj, wavelength, m)/E0
        r_im = on_axis_field(E*phi.imag, u, y, dj, wavelength, m)/E0
        out[j] = -2*r_re.imag - 2j*r_im.imag
    return out[0] if np.ndim(d) == 0 else out


def gaussian_bump_signal(phi0, w_pump, w_probe, d, wavelength):
    """Analytic on-axis signal of a Gaussian phase bump in a Gaussian probe.

    For phi = phi0 exp(-2 r**2/w_pump**2) in the collimated probe
    exp(-r**2/w_probe**2), with a = k/(2 d) and p = 1/w_probe**2 + 2/w_pump**2::

        S = 2 phi0 (2/w_pump**2) a/(p**2 + a**2),

    largest at d_opt = pi/(wavelength p), where S = phi0 (2/w_pump**2)/p.
    For d -> 0 it tends to the ray (transport of intensity) result
    S = -(d/k) laplacian(phi) = 8 phi0 d/(k w_pump**2).

    Parameters
    ----------
    phi0 : number
        Peak phase (rad).
    w_pump : number
        Radius of the bump (the 1/e**2 radius of the pump) (m).
    w_probe : number
        Probe radius (m).
    d : number or array
        Distance (m).
    wavelength : number
        Probe wavelength (m).

    Returns
    -------
    S : number or array
        Delta I/I on the axis.
    """

    a = np.pi/(wavelength*np.asarray(d, dtype=float))
    p = 1/w_probe**2 + 2/w_pump**2
    return 2*phi0*(2/w_pump**2)*a/(p**2 + a**2)


def optimal_distance(w_pump, w_probe, wavelength):
    """Pinhole distance d_opt = pi/(wavelength (1/w_probe**2 + 2/w_pump**2))
    of the largest signal of a Gaussian bump (see gaussian_bump_signal()).

    Parameters
    ----------
    w_pump, w_probe : numbers
        Radii (m).
    wavelength : number
        Probe wavelength (m).

    Returns
    -------
    d_opt : number
        Distance (m).
    """

    return np.pi/(wavelength*(1/w_probe**2 + 2/w_pump**2))


def probe_grid(half_width, N):
    """Centred probe grid u, y (and meshes) with the origin on a sample.

    Parameters
    ----------
    half_width : number
        Half width of the window (m).
    N : int
        Samples per axis (even).

    Returns
    -------
    u, y, U, Y : arrays
    """

    return grid2d(-half_width, half_width, -half_width, half_width, N)


def shot_noise_limit(P_detected, responsivity, bandwidth=1.0):
    """Shot-noise limited relative intensity noise sqrt(2 e B/(R P)).

    Parameters
    ----------
    P_detected : number
        Probe power on the photodiode (W).
    responsivity : number
        Photodiode responsivity (A/W).
    bandwidth : number, optional
        Equivalent noise bandwidth of the detection (Hz), 1/(4 tau) for a
        lock-in with a single-pole filter of time constant tau. Defaults to
        1 Hz.

    Returns
    -------
    noise : number
        Smallest detectable Delta I/I (signal to noise 1).
    """

    e = 1.602176634e-19
    return np.sqrt(2*e*bandwidth/(responsivity*P_detected))
