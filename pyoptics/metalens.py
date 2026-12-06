"""Metasurface lenses (metalenses) from a library of dielectric nanopillars.

A metalens replaces the curved surface of a lens by a flat array of
subwavelength pillars. Each pillar, a short truncated waveguide, delays the
light by an amount set by its width; arranged so that the delay follows the
lens phase, the pillars focus the light like a diffractive lens with very
fine (subwavelength) sampling.

The design here follows the usual local periodic approximation:

1. `pillar_library()` computes the complex transmission of a periodic array
   of identical square pillars with the crossed grating RCWA of
   `pyoptics.litho.rcwa2d`, for a range of widths: the "unit cell library".
2. `hyperbolic_phase()` gives the target phase of an aberration-free lens
   for a plane wave on axis, phi(r) = -k (sqrt(r**2 + f**2) - f).
3. `assign_pillars()` picks for every lattice site the pillar whose
   transmission is closest to exp(i phi), and the field behind the lens is
   the incident field times the library transmission of that pillar. It is
   then propagated with the angular spectrum method
   (`pyoptics.propagators`).

`quantize_phase()` and `scalar_efficiency()` describe the alternative of a
few discrete phase levels (a multilevel diffractive lens), with the
first-order efficiency sinc(1/N)**2 for N levels. `encircled_power()`
measures the focusing efficiency.

References
----------
M. Khorasaninejad, W. T. Chen, R. C. Devlin, J. Oh, A. Y. Zhu and
F. Capasso, "Metalenses at visible wavelengths: diffraction-limited
focusing and subwavelength resolution imaging", Science 352, 1190 (2016).

A. Arbabi, Y. Horie, A. J. Ball, M. Bagheri and A. Faraon,
"Subwavelength-thick lenses with high numerical apertures and large
efficiency based on high-contrast transmitarrays", Nat. Commun. 6, 7069
(2015).

M. Khorasaninejad and F. Capasso, "Metalenses: versatile multifunctional
photonic components", Science 358, eaam8100 (2017).

G. J. Swanson, "Binary optics technology: the theory and design of
multi-level diffractive optical elements", MIT Lincoln Laboratory
Technical Report 854 (1989).
"""

import numpy as np

__all__ = ["hyperbolic_phase", "pillar_library", "assign_pillars", "quantize_phase", "scalar_efficiency",
           "encircled_power", "diffractive_focal_length", "nyquist_period"]


def hyperbolic_phase(r, focal_length, wavelength):
    """Phase -k (sqrt(r**2 + f**2) - f) that focuses a normally incident plane
    wave to a point at the distance f (k = 2 pi/wavelength in the medium
    behind the lens)."""

    r = np.asarray(r, dtype=float)
    return -2*np.pi/wavelength*(np.sqrt(r**2 + focal_length**2) - focal_length)


def nyquist_period(wavelength, NA):
    """Largest lattice period wavelength/(2 NA) that samples the lens phase
    at the edge of an aperture of numerical aperture NA without aliasing."""

    return wavelength/(2*NA)


def pillar_library(widths, wavelength, period, height, n_pillar=2.4, n_substrate=1.46, n_medium=1.0,
                   n_orders=4):
    """Transmission of periodic arrays of square pillars on a substrate.

    The light comes from the substrate at normal incidence, polarized along
    x; the pillars stand in the medium n_medium.

    Parameters
    ----------
    widths : array
        Side lengths of the square pillars (same unit as the wavelength).
    wavelength : number
        Vacuum wavelength.
    period : number
        Lattice period of the (square) array.
    height : number
    n_pillar, n_substrate, n_medium : numbers, optional
    n_orders : int, optional
        RCWA orders -n_orders..n_orders along x and y.

    Returns
    -------
    t : complex array
        Zero-order transmission of each width, scaled so that abs(t)**2 is
        the transmitted power fraction in the zero order. The phase is
        absolute; differences between widths are what matters.
    """

    from .litho.rcwa2d import Layer2D, rcwa2d

    widths = np.atleast_1d(np.asarray(widths, dtype=float))
    t = np.empty(widths.size, dtype=complex)
    for k, w in enumerate(widths):
        layers = [Layer2D(height, n_medium, [(0.0, 0.0, w, w, n_pillar)])] if w > 0 else \
            [Layer2D(height, n_medium)]
        res = rcwa2d(period, period, layers, wavelength, n_in=n_substrate, n_out=n_medium, n_orders=n_orders)
        T = res.efficiencies((1.0, 0.0))[1][0, res.i0]
        t[k] = np.sqrt(T)*np.exp(1j*np.angle(res.t[0, res.i0, 0, 0]))

    return t


def assign_pillars(phase, library_t):
    """Index of the library entry closest to the target transmission
    exp(i phase) at every site, minimizing abs(t - exp(i phase)) up to one
    common phase offset (the phase of the first library entry).

    Parameters
    ----------
    phase : array
        Target phase (any shape).
    library_t : complex array
        Transmissions from `pillar_library()`.

    Returns
    -------
    index : int array, shape of phase
    t : complex array
        The library transmission at every site, with the common offset
        removed.
    """

    lib = np.asarray(library_t)*np.exp(-1j*np.angle(library_t[0]))
    target = np.exp(1j*np.asarray(phase))
    d = np.abs(lib[None, :] - target.reshape(-1, 1))
    index = np.argmin(d, axis=1).reshape(np.shape(phase))
    return index, lib[index]


def quantize_phase(phase, levels):
    """Round a phase to `levels` equally spaced values in [0, 2 pi)."""

    step = 2*np.pi/levels
    return np.mod(np.round(np.asarray(phase)/step)*step, 2*np.pi)


def scalar_efficiency(levels):
    """First-order diffraction efficiency sinc(1/N)**2 of a lens with N
    discrete phase levels (thin element, scalar theory): 0.405 for 2,
    0.811 for 4 and 0.950 for 8 levels."""

    return np.sinc(1/np.asarray(levels, dtype=float))**2


def encircled_power(I, x, y, radius, center=(0.0, 0.0)):
    """Power of the intensity I(y, x) inside a circle (sum of I times the
    pixel area)."""

    X, Y = np.meshgrid(x, y)
    inside = (X - center[0])**2 + (Y - center[1])**2 <= radius**2
    return float(np.sum(I[inside])*(x[1] - x[0])*(y[1] - y[0]))


def diffractive_focal_length(focal_length, design_wavelength, wavelength):
    """Focal length f lambda_0/lambda of a diffractive lens (and of a metalens
    without dispersion engineering) at another wavelength."""

    return focal_length*design_wavelength/np.asarray(wavelength, dtype=float)
