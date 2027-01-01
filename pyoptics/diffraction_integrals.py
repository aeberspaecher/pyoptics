"""Diffraction integrals compared: Kirchhoff, Rayleigh-Sommerfeld, Fresnel
and Fraunhofer, and a rigorous solution for a slit in a metal screen.

A plane wave falls on an opaque screen with an aperture in the plane
z = 0. Every scalar diffraction theory writes the field behind the screen
as an integral over the aperture; they differ in the boundary values they
assume and in the Green's function they use:

- **Kirchhoff**: the field and its normal derivative in the aperture are
  those of the incident wave and both vanish on the dark side of the
  screen. Both together over-determine a solution of the Helmholtz
  equation (the Kirchhoff integral does not return its own boundary
  values), but the integral is the mean of the two Rayleigh-Sommerfeld
  ones.
- **Rayleigh-Sommerfeld I** needs only the field in the plane z = 0
  (Dirichlet Green's function, obliquity factor cos theta) and **II**
  only its normal derivative (Neumann Green's function, obliquity 1).
  Each is exact, given the true boundary values; with the incident wave
  in the aperture both are approximations, and they differ from each
  other within a few wavelengths of the aperture.
- **Fresnel** expands the distance to second order (paraxial, valid for
  z**3 >> pi a**4/(4 lambda)), **Fraunhofer** drops the quadratic phase
  across the aperture as well (Fresnel number N = a**2/(lambda z) << 1).

On the axis of a circular aperture of radius a, with R = sqrt(z**2 + a**2),
all of them have closed forms (`circular_aperture_on_axis()`)::

    RS I:       U = exp(ikz) - (z/R) exp(ikR)
    RS II:      U = exp(ikz) - exp(ikR)
    Kirchhoff:  U = exp(ikz) - (1 + z/R)/2 exp(ikR)
    Fresnel:    U = exp(ikz) (1 - exp(ik a**2/(2z)))

The 2D problem of a slit of width w (invariant along y) has the 2D
Green's function (i/4) H_0^(1)(k r): `slit_integral()` evaluates the three
integrals for any field (and normal derivative) in the aperture,
`slit_fresnel()` and `slit_fraunhofer()` the paraxial ones in closed form.
`slit_rigorous()` solves Maxwell's equations for a slit in a thin, nearly
perfectly conducting screen with the FDFD solver of `pyoptics.fdfd` (E
along the slit: the field vanishes on the screen; H along the slit: its
normal derivative does), which shows where the scalar theories fail.

Conventions: exp(-i omega t); the light travels towards +z; lengths in any
unit, the same for wavelength and coordinates (wavelengths in the examples).

References
----------
M. Born and E. Wolf, "Principles of Optics", 7th ed., Cambridge University
Press (1999), sections 8.3 and 8.11.

J. W. Goodman, "Introduction to Fourier Optics", 4th ed., W. H. Freeman
(2017), chapter 3.

J. E. Harvey, "Fourier treatment of near-field scalar diffraction theory",
Am. J. Phys. 47, 974-980 (1979).

W. H. Southwell, "Validity of the Fresnel approximation in the near
field", J. Opt. Soc. Am. 71, 7-14 (1981).

J. C. Heurtley, "Scalar Rayleigh-Sommerfeld and Kirchhoff diffraction
integrals: a comparison of exact evaluations for axial points", J. Opt.
Soc. Am. 63, 1003-1008 (1973).
"""

import numpy as np
from scipy.special import fresnel, hankel1

__all__ = ["circular_aperture_on_axis", "slit_integral", "slit_field", "slit_fresnel",
           "slit_fraunhofer", "slit_rigorous", "fresnel_validity_distance"]

KINDS = ("rs1", "rs2", "kirchhoff")


def circular_aperture_on_axis(z, a, wavelength, kind="rs1"):
    """Field on the axis behind a circular aperture of radius a in a plane
    wave of unit amplitude, in closed form.

    Parameters
    ----------
    z : number or array
        Distance behind the aperture (> 0).
    a : number
        Radius of the aperture.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    kind : {"rs1", "rs2", "kirchhoff", "fresnel"}

    Returns
    -------
    complex array
    """

    z = np.asarray(z, dtype=float)
    k = 2*np.pi/wavelength
    R = np.sqrt(z**2 + a**2)
    if kind == "rs1":
        return np.exp(1j*k*z) - z/R*np.exp(1j*k*R)
    if kind == "rs2":
        return np.exp(1j*k*z) - np.exp(1j*k*R)
    if kind == "kirchhoff":
        return np.exp(1j*k*z) - 0.5*(1 + z/R)*np.exp(1j*k*R)
    if kind == "fresnel":
        return np.exp(1j*k*z)*(1 - np.exp(1j*k*a**2/(2*z)))
    raise ValueError("kind must be one of 'rs1', 'rs2', 'kirchhoff', 'fresnel'")


def slit_integral(x, z, x_ap, u_ap, wavelength, kind="rs1", dudz_ap=None):
    """2D diffraction integral over a line z = 0 (a slit or any aperture
    invariant along y), by the trapezoidal rule over the samples.

    RS I:  U = int u(x') (ik z/(2r)) H_1(k r) dx'
    RS II: U = int du/dz(x') (-i/2) H_0(k r) dx'
    Kirchhoff: the mean of the two.

    Parameters
    ----------
    x, z : arrays (broadcast)
        Observation points, z > 0.
    x_ap : 1D array
        Samples across the aperture, increasing and finely spaced (a tenth
        of a wavelength or less near the observation points); several
        openings may be concatenated, a step of more than three times the
        median spacing counts as opaque.
    u_ap : 1D complex array
        Field at x_ap.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    kind : {"rs1", "rs2", "kirchhoff"}
    dudz_ap : 1D complex array, optional
        Normal derivative at x_ap; default ik u_ap (a normally incident
        plane wave).

    Returns
    -------
    complex array
    """

    if kind not in KINDS:
        raise ValueError("kind must be one of %s" % (KINDS,))
    k = 2*np.pi/wavelength
    x, z = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(z, dtype=float))
    x_ap = np.asarray(x_ap, dtype=float)
    u_ap = np.asarray(u_ap, dtype=complex)
    dudz = 1j*k*u_ap if dudz_ap is None else np.asarray(dudz_ap, dtype=complex)
    # trapezoidal weights; a step much larger than the typical one is a gap
    # between separate openings (e.g. two slits) and gets no weight
    dx = np.diff(x_ap)
    dx = np.where(dx > 3*np.median(dx), 0.0, dx)
    w = np.r_[dx, 0.0]/2 + np.r_[0.0, dx]/2
    out = np.empty(x.shape, dtype=complex)
    xf, zf, of = x.ravel(), z.ravel(), out.reshape(-1)
    chunk = max(1, int(2e6//len(x_ap)))
    for s in range(0, len(xf), chunk):
        xs, zs = xf[s:s + chunk, None], zf[s:s + chunk, None]
        r = np.hypot(xs - x_ap[None, :], zs)
        U1 = (1j*k*zs/(2*r)*hankel1(1, k*r)*u_ap) @ w if kind != "rs2" else 0.0
        U2 = (-0.5j*hankel1(0, k*r)*dudz) @ w if kind != "rs1" else 0.0
        of[s:s + chunk] = U1 if kind == "rs1" else U2 if kind == "rs2" else 0.5*(U1 + U2)
    return out


def slit_field(x, z, width, wavelength, kind="rs1", samples_per_wavelength=24):
    """Field behind a slit of the given width in a normally incident plane
    wave of unit amplitude, with the incident wave as the aperture field
    (Kirchhoff's boundary values) in the integral of `slit_integral()`.

    Parameters
    ----------
    x, z : arrays
    width : number
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    kind : {"rs1", "rs2", "kirchhoff"}
    samples_per_wavelength : int, optional

    Returns
    -------
    complex array
    """

    n = max(int(np.ceil(width/wavelength*samples_per_wavelength)), 16) + 1
    x_ap = np.linspace(-width/2, width/2, n)
    return slit_integral(x, z, x_ap, np.ones(n), wavelength, kind)


def slit_fresnel(x, z, width, wavelength):
    """Fresnel (paraxial) field of a slit in a plane wave, in closed form
    with the Fresnel integrals: U = exp(ikz) [F(v2) - F(v1)]/(1 + i) with
    F = C + iS and v = sqrt(2/(lambda z)) (+-w/2 - x).

    Parameters
    ----------
    x, z : arrays
    width : number
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.

    Returns
    -------
    complex array
    """

    x, z = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(z, dtype=float))
    s = np.sqrt(2/(wavelength*z))
    S1, C1 = fresnel(s*(-width/2 - x))
    S2, C2 = fresnel(s*(width/2 - x))
    k = 2*np.pi/wavelength
    return np.exp(1j*k*z)*((C2 - C1) + 1j*(S2 - S1))/(1 + 1j)


def slit_fraunhofer(x, z, width, wavelength):
    """Fraunhofer field of a slit, the Fresnel result with the quadratic
    phase across the slit dropped:
    U = exp(ikz + ik x**2/(2z)) w sinc(w x/(lambda z))/sqrt(i lambda z).

    Parameters
    ----------
    x, z : arrays
    width : number
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.

    Returns
    -------
    complex array
    """

    x, z = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(z, dtype=float))
    k = 2*np.pi/wavelength
    return (np.exp(1j*k*(z + x**2/(2*z)))*width*np.sinc(width*x/(wavelength*z))
            / np.sqrt(1j*wavelength*z))


def fresnel_validity_distance(a, wavelength, max_phase_error=np.pi/2):
    """Distance beyond which the Fresnel approximation is good everywhere
    across an aperture of half width a, for observation points within it:
    the first neglected term of the distance, k (2a)**4/(8 z**3), stays
    below max_phase_error (with pi/2 this is z**3 = (2a)**4/(2 lambda);
    Goodman's sufficient condition z**3 >> pi (2a)**4/(4 lambda) asks for much
    less than 1 rad; in practice
    Fresnel holds much closer, see Southwell 1981).

    Parameters
    ----------
    a : number
        Half width (radius) of the aperture.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    max_phase_error : number, optional
        Allowed phase error (rad).

    Returns
    -------
    number
    """

    k = 2*np.pi/wavelength
    return (k*(2*a)**4/(8*max_phase_error))**(1/3)


def slit_rigorous(width, wavelength=1.0, polarization="E", size=(20.0, 12.0), behind=9.0,
                  spacing=None, thickness=0.1, metal_k=30.0):
    """Field behind a slit in a thin, nearly perfectly conducting screen,
    from Maxwell's equations (2D FDFD, `pyoptics.fdfd`).

    The screen (a metal of index 1 + i metal_k, thickness `thickness`)
    lies at -thickness < z < 0 and reaches into the PML on both sides; a
    plane wave of unit amplitude falls on it from z < 0. The scattered
    field is the solution of A u_s = -(A - A_0) u_inc (A with, A_0 without
    the screen), the total field u_s + u_inc.

    Parameters
    ----------
    width : number
        Width of the slit.
    wavelength : number, optional
        Vacuum wavelength in the unit of the other lengths.
    polarization : {"E", "H"}, optional
        Field along the slit: "E" (E_y, the field vanishes on the screen,
        TE) or "H" (H_y, its normal derivative vanishes, TM).
    size : (number, number), optional
        Extent of the domain across (x) and along (z), PML included.
    behind : number, optional
        Extent behind the screen (z from 0 to behind, PML included).
    spacing : number, optional
        Grid spacing; default wavelength/32.
    thickness : number, optional
    metal_k : number, optional
        Extinction coefficient of the screen.

    Returns
    -------
    x, z : 1D arrays
        Coordinates of the field samples (z = 0 at the exit face).
    u : 2D complex array, shape (len(x), len(z))
        Total field along the slit (E_y or H_y).
    grid_wavelength : number
        Wavelength of a plane wave along z on the grid, slightly shorter
        than `wavelength` (numerical dispersion, relative error about
        (k h)**2/24); scalar integrals compared with u should use it.
    """

    import scipy.sparse.linalg as spla

    from . import fdfd, fdtd

    spacing = wavelength/32 if spacing is None else spacing
    W, L = size
    z0 = behind - L
    grid = fdtd.Grid((W, L), spacing, center=(0.0, (z0 + behind)/2))
    metal = fdtd.Medium.from_index(1.0, metal_k, wavelength=wavelength)
    half = W/2 + 1.0
    side = (half - width/2)
    screen = [(fdtd.Rect((-(width/2 + side/2), -thickness/2), (side, thickness)), metal),
              (fdtd.Rect((width/2 + side/2, -thickness/2), (side, thickness)), metal)]
    mode = "Ez" if polarization == "E" else "Hz"
    sim = fdfd.Simulation(grid, screen, mode=mode)
    vac = fdfd.Simulation(grid, [], mode=mode)
    A = sim.operator(wavelength)
    A0 = vac.operator(wavelength)
    src = fdfd.PlaneWave((0.0, 1.0), ((0.0, 0.0), (0.0, 0.0)))
    u_inc, X, Y = sim._incident(src, wavelength, 2*np.pi/wavelength)
    u = spla.splu(A).solve(-(A - A0) @ u_inc.ravel()).reshape(X.shape) + u_inc
    K = np.angle(u_inc[0, 1]/u_inc[0, 0])/(Y[0, 1] - Y[0, 0])
    return X[:, 0], Y[0], u, 2*np.pi/K
