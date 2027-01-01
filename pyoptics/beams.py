"""Analytical beam definitions.

Includes

- Gaussian beams
- plane waves

Convention: fields vary as exp(i(k.r - omega*t)); the time dependence
exp(-i*omega*t) is implicit. A beam travelling in +z thus carries the phase
exp(+i*k*z), a diverging wavefront (z > 0 behind a waist) has the phase
+k*r**2/(2*R(z)) with R(z) > 0, and the Gouy phase enters as exp(-i*psi(z)).

Units: all lengths, the wavelength included, in one unit of your choice.

References
----------
A. E. Siegman, "Lasers", University Science Books (1986).

H. Kogelnik and T. Li, "Laser beams and resonators", Appl. Opt. 5, 1550-1567
(1966).

B. E. A. Saleh and M. C. Teich, "Fundamentals of Photonics", 2nd ed., Wiley
(2007).
"""

from math import factorial, pi, sqrt

import numpy as np
from scipy.special import eval_genlaguerre, eval_hermite

from .utils import sgn, wavenumber, ensure_meshgrid, renamed_arguments


# plane waves:
@renamed_arguments(wl="wavelength")
def plane_wave(A, dir_vec, x, y, z, wavelength, n=1.0):
    """Return plane wave defined by direction vector.

    Parameters
    ----------
    A : number
        Amplitude (scalar or vector-valued).
    dir_vec : array
        Dimensionless direction vector of unit length. Relates to wave vector
        by k_vector = n*2*pi/lambda dircetion_vector.
    x, y : arrays
        x, y coordinate arrays.
    z : number
        z position.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    n : number, optional
        Refractive index.

    Returns
    -------
    E : array
        Sampled electric field E(x, y, z; k) = A*exp(+i*k_vector.r).
    """

    XX, YY = ensure_meshgrid(x, y)
    E = A*np.exp(1j*2*n*pi/wavelength*(dir_vec[0]*XX + dir_vec[1]*YY + dir_vec[2]*z))

    return E


def spherical_wave(x, y, z, wavelength, x0, y0, z0, U0=1.0, n=1.0):
    """Return spherical wave

    Parameters
    ----------
    x, y : arrays
    z : number
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    x0, y0, z0 : numbers
    U0 : number, optional
        Complex amplitude factor.
    n : number, optional
        Refractive index of medium.

    Returns
    -------
    U : array
        U0*exp(+-ikR)/R, diverging (exp(+ikR)) for z >= z0 and converging
        towards (x0, y0, z0) (exp(-ikR)) for z < z0, both travelling in +z
        for the exp(-i*omega*t) time dependence.
    """

    X, Y = ensure_meshgrid(x, y)
    k = wavenumber(wavelength, n)
    R = np.sqrt((X-x0)**2 + (Y-y0)**2 + (z-z0)**2)
    sign = sgn(z-z0)
    vals = U0*np.exp(1j*sign*k*R)/R

    return vals


# Gaussian beams:
@renamed_arguments(wl="wavelength")
def z_r_from_divergence_angle(w0, theta, n=1.0, wavelength=None):
    """Rayleigh length from the waist and the far field divergence.

    z_r = w0/theta (paraxial).

    Parameters
    ----------
    w0 : number
        Waist radius.
    theta : number
        Far field divergence half angle in the medium (radians).
    n, wavelength : optional
        Not needed, only kept for backwards compatibility.

    Returns
    -------
    z_r : number
    """

    return w0/theta


@renamed_arguments(wl="wavelength")
def gauss_laguerre(p, l, x, y, z, w_0, z_r, wavelength):
    """Laguerre-Gaussian beam LG_pl (paraxial, waist at z = 0).

    Parameters
    ----------
    p, l : int
        Radial and azimuthal mode index.
    x, y : arrays
    z : number
        Distance from the waist.
    w_0 : number
        Waist radius.
    z_r : number
        Rayleigh length (pi*w_0**2/wavelength).
    wavelength : number
        Wavelength in the unit of the other lengths.

    Returns
    -------
    field : array
        Field proportional to
        exp(i*(k*z + k*r**2/(2*R(z)) + l*phi - (2p + ``|l|`` + 1)*arctan(z/z_r))).
        For l > 0, the helical phase exp(+i*l*phi) carries the orbital angular
        momentum +l*hbar per photon along +z (exp(-i*omega*t) convention).
    """

    X, Y = ensure_meshgrid(x, y)
    r = np.sqrt(X**2 + Y**2)
    phi = np.arctan2(Y, X)
    k = wavenumber(wavelength)  # TODO: n dependency

    mode_number = abs(l) + 2*p
    phi_z = (mode_number + 1)*np.arctan2(z, z_r)  # Gouy phase
    z_over_z_r = z/z_r
    w_z = w_0*sqrt(1 + z_over_z_r**2)

    const = sqrt(2*factorial(p)/(pi*factorial(abs(l) + p)))
    L = eval_genlaguerre(p, abs(l), 2*r**2/w_z**2)

    if z != 0.0:
        R_z = z*(1 + (z_r/z)**2)
        field = (const/w_z*(sqrt(2)*r/w_z)**abs(l)*np.exp(-r**2/w_z**2)*L
                 *np.exp(1j*(k*z + k*r**2/(2*R_z) + l*phi - phi_z))
                )
    else:
        field = (const/w_z*(sqrt(2)*r/w_z)**abs(l)*np.exp(-r**2/w_z**2)*L
                 *np.exp(1j*(l*phi - phi_z))
                )

    return field


@renamed_arguments(wl="wavelength")
def gauss_hermite(l, m, x, y, z, w_0, z_r, wavelength):
    """Hermite-Gaussian beam HG_lm (paraxial, waist at z = 0).

    Parameters
    ----------
    l, m : int
        Mode indices in x and y.
    x, y : arrays
    z : number
        Distance from the waist.
    w_0 : number
        Waist radius.
    z_r : number
        Rayleigh length (pi*w_0**2/wavelength).
    wavelength : number
        Wavelength in the unit of the other lengths.

    Returns
    -------
    field : array
        Field proportional to
        exp(i*(k*z + k*r**2/(2*R(z)) - (l + m + 1)*arctan(z/z_r))).
    """

    X, Y = ensure_meshgrid(x, y)
    r = np.sqrt(X**2 + Y**2)
    k = wavenumber(wavelength)  # TODO: n dependency

    mode_number = l + m
    phi_z = (mode_number + 1)*np.arctan2(z, z_r)  # Gouy phase
    z_over_z_r = z/z_r
    w_z = w_0*sqrt(1 + z_over_z_r**2)

    Hx = eval_hermite(l, sqrt(2)*X/w_z)
    Hy = eval_hermite(m, sqrt(2)*Y/w_z)
    E0 = sqrt( sqrt(2/pi)/(2**l*factorial(l)*w_0) ) * sqrt( sqrt(2/pi)/(2**m*factorial(m)*w_0) )

    if np.abs(z) >= 1E-14:  # TODO: do not hardcode an epsilon
        R_z = z*(1.0 + (z_r/z)**2)
        field = E0*w_0/w_z*Hx*Hy*np.exp(-r**2/w_z**2)*np.exp(1j*(k*z + k*r**2/(2*R_z) - phi_z))
    else:
        field = E0*w_0/w_z*Hx*Hy*np.exp(-r**2/w_z**2)*np.exp(1j*(k*z - phi_z))

    return field

