"""Mie scattering by a sphere: cross sections, multipoles, angular
patterns and their limits.

The Lorenz-Mie solution (`pyoptics.analytical.mie_coefficients()`,
`mie_amplitudes()`, `mie_field()`) expands the field scattered by a
homogeneous sphere of radius a and relative index m = n_sphere/n_medium
into vector spherical harmonics: electric multipoles with the coefficients
a_n and magnetic multipoles with b_n (n = 1 dipole, 2 quadrupole, ...). One
number sets the regime, the size parameter x = 2 pi n_medium a/lambda
(`size_parameter()`):

- x << 1, Rayleigh scattering: an induced electric dipole with the
  polarizability 4 pi a**3 (m**2 - 1)/(m**2 + 2), Q_sca ~ x**4
  (`rayleigh_efficiencies()`): the blue sky, polarized at 90 degrees; for a
  metal the dipole resonates where eps = -2 eps_medium (the Fröhlich
  condition, the plasmon of gold colloids);
- x ~ 1 to 10, Mie scattering proper: resonances of individual multipoles
  (`multipole_efficiencies()`), the magnetic dipole of a high-index
  sphere, and the Kerker condition a_1 = b_1 that suppresses
  backscattering;
- x >> 1, the geometric limit: Q_ext -> 2 (the extinction paradox, half by
  absorption or reflection, half by diffraction), approached through the
  interference structure that the anomalous diffraction approximation of
  van de Hulst describes (`anomalous_diffraction()`), with a strongly
  forward-peaked phase function (`phase_function()`, the asymmetry
  parameter g of `efficiencies()`).

Conventions: lengths in one unit (the wavelength's); time dependence
exp(-i omega t) as in Bohren and Huffman, so absorbing spheres have
Im(n_sphere) > 0; efficiencies are cross sections over pi a**2.

References
----------
C. F. Bohren and D. R. Huffman, "Absorption and Scattering of Light by
Small Particles", Wiley (1983), chapters 4, 5 and 12.

H. C. van de Hulst, "Light Scattering by Small Particles", Wiley (1957),
chapters 10 and 11.

M. Kerker, D.-S. Wang and C. L. Giles, "Electromagnetic scattering by
magnetic spheres", J. Opt. Soc. Am. 73, 765-767 (1983).

A. I. Kuznetsov, A. E. Miroshnichenko, M. L. Brongersma, Y. S. Kivshar
and B. Luk'yanchuk, "Optically resonant dielectric nanostructures",
Science 354, aag2472 (2016).

L. G. Henyey and J. L. Greenstein, "Diffuse radiation in the Galaxy",
Astrophys. J. 93, 70-83 (1941).
"""

import numpy as np

from .analytical import mie_amplitudes, mie_coefficients

__all__ = ["size_parameter", "efficiencies", "multipole_efficiencies", "rayleigh_efficiencies",
           "anomalous_diffraction", "phase_function", "degree_of_polarization", "henyey_greenstein",
           "frohlich_wavelength"]


def size_parameter(radius, wavelength, n_medium=1.0):
    """x = 2 pi n_medium radius/wavelength.

    Parameters
    ----------
    radius, wavelength, n_medium : numbers or arrays
        Vacuum wavelength in the unit of the other lengths.

    Returns
    -------
    number or array
    """

    return 2*np.pi*n_medium*np.asarray(radius)/np.asarray(wavelength)


def _one(radius, n_sph, wl, n_medium, num_orders):
    n, a, b, _, _ = mie_coefficients(radius, n_sph, wl, n_medium, num_orders)
    x = size_parameter(radius, wl, n_medium)
    q_ext = 2/x**2*np.sum((2*n + 1)*np.real(a + b))
    q_sca = 2/x**2*np.sum((2*n + 1)*(np.abs(a)**2 + np.abs(b)**2))
    q_back = np.abs(np.sum((2*n + 1)*(-1.0)**n*(a - b)))**2/x**2
    s1 = np.sum(n[:-1]*(n[:-1] + 2)/(n[:-1] + 1)*np.real(a[:-1]*np.conj(a[1:]) + b[:-1]*np.conj(b[1:])))
    s2 = np.sum((2*n + 1)/(n*(n + 1))*np.real(a*np.conj(b)))
    g = 4/(x**2*q_sca)*(s1 + s2)
    return q_ext, q_sca, q_ext - q_sca, q_back, g


def efficiencies(radius, n_sphere, wavelength, n_medium=1.0, num_orders=None):
    """Extinction, scattering, absorption and backscattering efficiencies
    and the asymmetry parameter of a sphere.

    Parameters
    ----------
    radius : number
    n_sphere : number or array
        Refractive index of the sphere (complex for absorption); an array
        goes with an array of wavelengths.
    wavelength : number or array
        Vacuum wavelength in the unit of the other lengths.
    n_medium : number, optional
    num_orders : int, optional
        Highest multipole order (default: Wiscombe's criterion).

    Returns
    -------
    dict of numbers or arrays
        ext, sca, abs, back (Q_back = 4 pi dC/dOmega(180 deg)/(pi a**2),
        Bohren and Huffman eq. 4.82) and g = <cos theta>.
    """

    wl = np.atleast_1d(np.asarray(wavelength, dtype=float))
    ns = np.broadcast_to(np.asarray(n_sphere, dtype=complex), wl.shape)
    out = np.array([_one(radius, m, w, n_medium, num_orders) for m, w in zip(ns, wl)])
    keys = ("ext", "sca", "abs", "back", "g")
    scalar = np.ndim(wavelength) == 0 and np.ndim(n_sphere) == 0
    return {k: (out[0, i] if scalar else out[:, i]) for i, k in enumerate(keys)}


def multipole_efficiencies(radius, n_sphere, wavelength, n_medium=1.0, n_max=3):
    """Scattering efficiency of each multipole, electric (a_n) and magnetic
    (b_n): Q = 2/x**2 (2n + 1)abs(a_n)**2.

    Parameters
    ----------
    radius : number
    n_sphere : number or array
    wavelength : number or array
        Vacuum wavelength in the unit of the other lengths.
    n_medium : number, optional
    n_max : int, optional
        Highest order returned (1: dipoles, 2: quadrupoles, ...).

    Returns
    -------
    electric, magnetic : arrays, shape (n_max,) + shape of wavelength
    """

    wl = np.atleast_1d(np.asarray(wavelength, dtype=float))
    ns = np.broadcast_to(np.asarray(n_sphere, dtype=complex), wl.shape)
    E = np.zeros((n_max, len(wl)))
    M = np.zeros((n_max, len(wl)))
    for i, (m, w) in enumerate(zip(ns, wl)):
        x = size_parameter(radius, w, n_medium)
        n, a, b, _, _ = mie_coefficients(radius, m, w, n_medium, max(n_max, int(x + 4*x**(1/3) + 2)))
        E[:, i] = (2/x**2*(2*n + 1)*np.abs(a)**2)[:n_max]
        M[:, i] = (2/x**2*(2*n + 1)*np.abs(b)**2)[:n_max]
    if np.ndim(wavelength) == 0:
        return E[:, 0], M[:, 0]
    return E, M


def rayleigh_efficiencies(radius, n_sphere, wavelength, n_medium=1.0):
    """Efficiencies of a small sphere as an electric dipole (x << 1, abs(m) x
    << 1): Q_sca = 8/3 x**4 abs(L)**2, Q_abs = 4 x Im(L), with
    L = (m**2 - 1)/(m**2 + 2).

    Parameters
    ----------
    radius, n_sphere, wavelength : numbers or arrays
        Vacuum wavelength in the unit of the other lengths.
    n_medium : number, optional

    Returns
    -------
    dict
        ext, sca, abs.
    """

    x = size_parameter(radius, wavelength, n_medium)
    m2 = (np.asarray(n_sphere, dtype=complex)/n_medium)**2
    L = (m2 - 1)/(m2 + 2)
    sca = 8/3*x**4*np.abs(L)**2
    ab = 4*x*np.imag(L)
    return dict(ext=sca + ab, sca=sca, abs=ab)


def anomalous_diffraction(x, m):
    """Extinction efficiency of a large, optically soft sphere (abs(m - 1) << 1,
    x >> 1) in van de Hulst's anomalous diffraction approximation:
    Q_ext = 2 - (4/rho) sin rho + (4/rho**2)(1 - cos rho), rho = 2 x (m - 1),
    the phase delay of the central ray.

    Parameters
    ----------
    x : number or array
        Size parameter.
    m : number
        Relative refractive index (real).

    Returns
    -------
    number or array
    """

    rho = 2*np.asarray(x, dtype=float)*(m - 1)
    return 2 - 4/rho*np.sin(rho) + 4/rho**2*(1 - np.cos(rho))


def phase_function(theta, radius, n_sphere, wavelength, n_medium=1.0):
    """Phase function of unpolarized light, normalized to an integral of 1
    over the sphere of directions: p(theta) = (abs(S1)**2 + abs(S2)**2)/(2 k**2
    C_sca).

    Parameters
    ----------
    theta : array
        Scattering angles (radians).
    radius, n_sphere, wavelength, n_medium :
        See `efficiencies()`.

    Returns
    -------
    array
        Per steradian.
    """

    S1, S2 = mie_amplitudes(theta, radius, n_sphere, wavelength, n_medium)
    k = 2*np.pi*n_medium/wavelength
    C_sca = efficiencies(radius, n_sphere, wavelength, n_medium)["sca"]*np.pi*radius**2
    return (np.abs(S1)**2 + np.abs(S2)**2)/(2*k**2*C_sca)


def degree_of_polarization(theta, radius, n_sphere, wavelength, n_medium=1.0):
    """Degree of linear polarization of the light scattered from
    unpolarized illumination, (abs(S1)**2 - abs(S2)**2)/(abs(S1)**2 + abs(S2)**2):
    positive when the light is polarized perpendicular to the scattering
    plane (1 at 90 degrees for a Rayleigh scatterer).

    Parameters
    ----------
    theta : array
    radius, n_sphere, wavelength, n_medium :
        See `efficiencies()`.

    Returns
    -------
    array
    """

    S1, S2 = mie_amplitudes(theta, radius, n_sphere, wavelength, n_medium)
    i1, i2 = np.abs(S1)**2, np.abs(S2)**2
    return (i1 - i2)/(i1 + i2)


def henyey_greenstein(theta, g):
    """Henyey-Greenstein phase function with the asymmetry parameter g,
    normalized over the sphere: (1 - g**2)/(4 pi (1 + g**2 - 2 g cos
    theta)**1.5), the one-parameter model of radiative transfer and tissue
    optics.

    Parameters
    ----------
    theta : array
    g : number

    Returns
    -------
    array
    """

    return (1 - g**2)/(4*np.pi*(1 + g**2 - 2*g*np.cos(theta))**1.5)


def frohlich_wavelength(eps, wavelengths, n_medium=1.0):
    """Wavelength of the dipole plasmon of a small metal sphere, where
    Re(eps) = -2 n_medium**2 (the pole of (eps - eps_m)/(eps + 2 eps_m)).

    Parameters
    ----------
    eps : callable or array
        Permittivity of the metal, eps(wavelength) or sampled at the
        wavelengths.
    wavelengths : array
        Increasing; the search range. Wavelengths in the unit of the other
        lengths.
    n_medium : number, optional

    Returns
    -------
    number
        By linear interpolation of Re(eps); nan if no crossing.
    """

    wl = np.asarray(wavelengths, dtype=float)
    e = eps(wl) if callable(eps) else np.asarray(eps)
    f = np.real(e) + 2*n_medium**2
    i = np.flatnonzero(np.sign(f[:-1]) != np.sign(f[1:]))
    if len(i) == 0:
        return np.nan
    i = i[0]
    return wl[i] - f[i]*(wl[i + 1] - wl[i])/(f[i + 1] - f[i])
