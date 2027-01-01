"""Light-sheet and two-photon microscopy: optical sectioning by the
illumination instead of a pinhole.

A wide field fluorescence microscope excites the whole depth of the
sample and images every plane at once; the confocal microscope removes
the out-of-focus light with a pinhole after it has been excited (and has
bleached the dye). Two other ways restrict the excitation itself to the
plane in focus:

- **Light-sheet microscopy** (selective plane illumination, SPIM)
  illuminates the sample from the side with a thin sheet of light, and a
  second objective at right angles images the sheet onto a camera. A
  Gaussian sheet focused with the numerical aperture NA has the waist
  w0 = lambda/(pi NA) (1/e^2 half width) and stays thin over twice the
  Rayleigh range, z_R = pi n w0^2/lambda (`gaussian_sheet_parameters()`,
  `gaussian_sheet()`): a thin sheet is short, and thickness and field of
  view trade against each other as FOV ~ thickness^2. A scanned Bessel
  beam is longer for the same core, but its rings put most of the light
  into a wide skirt (`scanned_beam_profile()`, `beam_length()`).
- **Two-photon excitation** needs two photons at once, so the excitation
  rate goes as the square of the intensity. A focused beam excites only
  near the focus: the plane integral of abs(h)^4 falls off as 1/z^2 where
  that of abs(h)^2 is the same for every plane (`two_photon_psf()`). The
  infrared light (twice the wavelength) scatters less in tissue, and the
  ballistic fraction exp(-z/l_s) of the excitation reaches deeper
  (`ballistic_fraction()`).

Conventions: lengths in micrometres; the sheet propagates along x and is
thin along z, the axis of the detection objective.

References
----------
J. Huisken, J. Swoger, F. Del Bene, J. Wittbrodt and E. H. K. Stelzer,
"Optical sectioning deep inside live embryos by selective plane
illumination microscopy", Science 305, 1007-1009 (2004).

P. J. Keller, A. D. Schmidt, J. Wittbrodt and E. H. K. Stelzer,
"Reconstruction of zebrafish early embryonic development by scanned light
sheet microscopy", Science 322, 1065-1069 (2008).

T. A. Planchon, L. Gao, D. E. Milkie, M. W. Davidson, J. A. Galbraith,
C. G. Galbraith and E. Betzig, "Rapid three-dimensional isotropic imaging
of living cells using Bessel beam plane illumination", Nat. Methods 8,
417-423 (2011).

W. Denk, J. H. Strickler and W. W. Webb, "Two-photon laser scanning
fluorescence microscopy", Science 248, 73-76 (1990).

F. Helmchen and W. Denk, "Deep tissue two-photon microscopy", Nat.
Methods 2, 932-940 (2005).
"""

import numpy as np
from . import fft as _fft

__all__ = ["gaussian_sheet_parameters", "gaussian_sheet", "scanned_beam_profile", "beam_length",
           "two_photon_psf", "ballistic_fraction"]


def gaussian_sheet_parameters(wavelength, NA, n=1.33):
    """Waist, Rayleigh range and field of view of a Gaussian light sheet.

    Parameters
    ----------
    wavelength : number
        Vacuum wavelength in µm.
    NA : number
        Numerical aperture of the sheet, n sin(theta) with theta the
        divergence half angle (paraxial Gaussian beam: w0 = lambda/(pi NA)).
    n : number, optional
        Index of the medium.

    Returns
    -------
    p : dict
        "waist" w0 (1/e^2 half width), "thickness" (FWHM of the intensity
        at the waist), "rayleigh_range" z_R and "fov" = 2 z_R, the length
        over which the sheet is at most sqrt(2) times thicker.
    """

    w0 = wavelength/(np.pi*NA)
    zr = np.pi*n*w0**2/wavelength
    return {"waist": w0, "thickness": w0*np.sqrt(2*np.log(2)), "rayleigh_range": zr,
            "fov": 2*zr}


def gaussian_sheet(x, z, wavelength, NA, n=1.33):
    """Intensity of a Gaussian light sheet (focused by a cylindrical lens:
    a Gaussian beam in z only), I = (w0/w(x)) exp(-2 z^2/w(x)^2).

    Parameters
    ----------
    x : array
        Position along the propagation, from the waist.
    z : array
        Position across the sheet (broadcast against x).
    wavelength, NA, n : numbers
        As in `gaussian_sheet_parameters()`.

    Returns
    -------
    I : array
        Normalized to 1 at the centre of the waist.
    """

    p = gaussian_sheet_parameters(wavelength, NA, n)
    w = p["waist"]*np.sqrt(1 + (np.asarray(x, float)/p["rayleigh_range"])**2)
    return p["waist"]/w*np.exp(-2*np.asarray(z, float)**2/w**2)


def scanned_beam_profile(z, wavelength, NA_outer, NA_inner=0.0, n=1.33, n_grid=1024):
    """Profile across a sheet made by scanning a round beam, a Gaussian
    focus or a Bessel beam, along y: the time average of the beam's
    intensity over y.

    The beam is the focus of a uniform pupil, a disk (NA_inner = 0) or an
    annulus NA_inner..NA_outer (a Bessel beam). Its cross section is the
    Fourier transform of the pupil; scanning along y integrates the
    intensity over y.

    Parameters
    ----------
    z : 1d array
        Equidistant positions across the sheet (centred on 0).
    wavelength : number
        Vacuum wavelength in µm.
    NA_outer, NA_inner : numbers
    n : number, optional
        Not used: the NAs already hold the index (kept for the signature
        of the other functions here).
    n_grid : int, optional
        Size of the square grid for the cross section; its spacing is that
        of z.

    Returns
    -------
    profile : 1d array
        Normalized to 1 at z = 0.
    """

    z = np.asarray(z, float)
    dz = z[1] - z[0]
    f = np.fft.fftfreq(n_grid, dz)
    FY, FZ = np.meshgrid(f, f, indexing="ij")
    rho = np.hypot(FY, FZ)*wavelength
    P = ((rho <= NA_outer) & (rho >= NA_inner)).astype(float)
    E = _fft.fft2(P)
    I = np.abs(E)**2
    s = np.fft.fftshift(I.sum(axis=0))
    zz = (np.arange(n_grid) - n_grid//2)*dz
    prof = np.interp(z, zz, s)
    return prof/np.interp(0.0, zz, s)


def beam_length(wavelength, NA_outer, NA_inner=0.0, n=1.33):
    """Length (FWHM of the intensity along the axis) of the focus of a
    uniform disk or annular pupil, 0.886 lambda/(n (cos theta_in - cos
    theta_out)).

    The plane waves of such a pupil are spread uniformly over the band of
    axial wave numbers n k0 cos(theta) between the two edges, so the
    on-axis field is a sinc of z; exact for a disk with the uniform pupil
    of `microscopy.psf_3d()`, approximate for an annulus. A thin annulus
    (a Bessel beam) has a narrow band and a long focus.

    Parameters
    ----------
    wavelength : number
        Vacuum wavelength in µm.
    NA_outer, NA_inner : numbers
    n : number, optional

    Returns
    -------
    length : number
    """

    c_in = np.sqrt(1 - (NA_inner/n)**2)
    c_out = np.sqrt(1 - (NA_outer/n)**2)
    return 0.8859*wavelength/(n*(c_in - c_out))


def two_photon_psf(h):
    """Two-photon excitation PSF abs(h)^4 of an amplitude PSF, normalized to 1
    at its maximum."""

    I2 = np.abs(h)**4
    return I2/I2.max()


def ballistic_fraction(depth, scattering_length):
    """Fraction exp(-depth/l_s) of the light that reaches the depth without
    being scattered."""

    return np.exp(-np.asarray(depth, float)/scattering_length)
