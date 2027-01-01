"""Fourier optics with lenses: the lens as a Fourier transformer, the 4f
system and spatial filtering.

A thin lens of focal length f multiplies a field by the quadratic phase
exp(-i k r**2/(2f)) (`pyoptics.masks.thin_lens()`). A field t(x, y) in the
front focal plane of the lens becomes, in the back focal plane,

    U_f(x, y) = 1/(i lambda f) T(x/(lambda f), y/(lambda f)),

the Fourier transform T of t at the spatial frequencies nu = x/(lambda f)
without any quadratic phase factor (`lens_fourier_transform()`). Each plane
wave leaving the object, of spatial frequency nu, focuses to one point
x = lambda f nu.

The **4f system** puts two such transforms in a row: object in the front
focal plane of a lens f1, the Fourier plane at the common focus, the image
in the back focal plane of the second lens f2. Without a filter the image
is the object, inverted and scaled by -f2/f1; a mask H in the Fourier plane
multiplies the spectrum, so the image is the object convolved with the
impulse response h = FT^-1(H) (`four_f()`). The classic filters:

- low pass (an iris, `lowpass()`): blurs, removes noise and fine detail;
  the pinhole of a spatial filter cleans a laser beam;
- high pass (a central stop, `highpass()`): dark field, edges;
- phase dot (`phase_dot()`): Zernike's phase contrast turns phase into
  intensity;
- knife edge (`knife_edge()`): schlieren, one-sided derivative;
- spiral phase (`spiral_phase()`): isotropic edge enhancement;
- matched filter (`matched_filter()`): the conjugate spectrum of a template,
  the Vander Lugt correlator, which lights up where the template appears;
  its phase-only version discriminates better.

Conventions: coherent, monochromatic, paraxial; fields on square grids
from `pyoptics.utils.grid2d()`; spatial frequencies in cycles per length
unit.

References
----------
J. W. Goodman, "Introduction to Fourier Optics", 4th ed., W. H. Freeman
(2017), chapters 5 and 8.

A. Vander Lugt, "Signal detection by complex spatial filtering", IEEE
Trans. Inf. Theory 10, 139-145 (1964).

F. Zernike, "Phase contrast, a new method for the microscopic observation
of transparent objects", Physica 9, 686-698 (1942).

S. Fürhapter, A. Jesacher, S. Bernet and M. Ritsch-Marte, "Spiral phase
contrast imaging in microscopy", Opt. Express 13, 689-694 (2005).

J. L. Horner and P. D. Gianino, "Phase-only matched filtering", Appl.
Opt. 23, 812-816 (1984).

E. Hecht, "Optics", 5th ed., Pearson (2017), chapter 11.
"""

import numpy as np
from . import fft as _fft

__all__ = ["frequencies", "lens_fourier_transform", "four_f", "lowpass", "highpass", "phase_dot",
           "knife_edge", "spiral_phase", "matched_filter", "coherent_cutoff"]


_ft, _ift = _fft.FT, _fft.inv_FT


def frequencies(x):
    """Spatial frequencies (cycles per length) of the centred FFT of a
    field sampled at the equidistant coordinates x (index N/2 is 0).

    Parameters
    ----------
    x : 1D array

    Returns
    -------
    1D array
    """

    n = len(x)
    return np.fft.fftshift(np.fft.fftfreq(n, x[1] - x[0]))


def lens_fourier_transform(field, x, y, wavelength, f):
    """Field in the back focal plane of a thin lens for a field in its
    front focal plane: U_f = T(x/(lambda f), y/(lambda f))/(i lambda f).

    Parameters
    ----------
    field : 2D complex array, shape (len(y), len(x))
    x, y : 1D arrays
        Equidistant coordinates, centred (index N/2 at 0).
    wavelength, f : numbers
        Vacuum wavelength in the unit of the other lengths.

    Returns
    -------
    U : 2D complex array
    xf, yf : 1D arrays
        Coordinates in the back focal plane, wavelength f times the
        spatial frequencies.
    """

    dx, dy = x[1] - x[0], y[1] - y[0]
    T = _ft(field)*dx*dy
    return T/(1j*wavelength*f), wavelength*f*frequencies(x), wavelength*f*frequencies(y)


def four_f(field, x, y, wavelength=None, f1=1.0, f2=1.0, H=None):
    """Image of a 4f system with a filter in the Fourier plane, sampled on
    the object grid: the image coordinate x' corresponds to the object
    point -x' f1/f2.

    Parameters
    ----------
    field : 2D complex array
        Object field in the front focal plane of the first lens.
    x, y : 1D arrays
        Object coordinates.
    wavelength : number, optional
        Needed only to express H in Fourier plane coordinates (x_f). Wavelength
        in the unit of the other lengths.
    f1, f2 : numbers, optional
        Focal lengths.
    H : callable or 2D array, optional
        Filter: an array on the spectrum grid, or H(nu_x, nu_y) of the
        spatial frequencies of the object (cycles per length), or, with a
        wavelength, H(x_f, y_f) of the coordinates in the Fourier plane
        (x_f = wavelength f1 nu_x).

    Returns
    -------
    image : 2D complex array
        Field in the image plane, on the coordinates x f2/f1 (inverted).
    xi, yi : 1D arrays
        Image coordinates.
    """

    S = _ft(field)
    NX, NY = np.meshgrid(frequencies(x), frequencies(y))
    if H is not None:
        if callable(H):
            S = S*(H(wavelength*f1*NX, wavelength*f1*NY) if wavelength is not None else H(NX, NY))
        else:
            S = S*H
    img = _ift(S)
    # the second transform is forward again: the image is inverted
    img = img[::-1, ::-1]
    if len(x) % 2 == 0:      # keep the centre on index N/2
        img = np.roll(np.roll(img, 1, axis=0), 1, axis=1)
    return img*f1/f2, x*f2/f1, y*f2/f1


def lowpass(nx, ny, cutoff):
    """Circular low pass: 1 for sqrt(nx**2 + ny**2) <= cutoff.

    Parameters
    ----------
    nx, ny : arrays
        Spatial frequencies (or Fourier plane coordinates).
    cutoff : number

    Returns
    -------
    array
    """

    return (np.hypot(nx, ny) <= cutoff).astype(float)


def highpass(nx, ny, cutoff):
    """Central stop: 0 for sqrt(nx**2 + ny**2) <= cutoff, 1 outside.

    Parameters
    ----------
    nx, ny : arrays
    cutoff : number

    Returns
    -------
    array
    """

    return 1 - lowpass(nx, ny, cutoff)


def phase_dot(nx, ny, radius, phase=np.pi/2, transmission=1.0):
    """Zernike phase plate: the frequencies within the radius get the
    phase shift `phase` and the amplitude transmission `transmission`.

    Parameters
    ----------
    nx, ny : arrays
    radius : number
    phase : number, optional
        Phase shift of the low frequencies (pi/2 or -pi/2: positive or
        negative phase contrast).
    transmission : number, optional

    Returns
    -------
    complex array
    """

    inside = np.hypot(nx, ny) <= radius
    return np.where(inside, transmission*np.exp(1j*phase), 1.0 + 0j)


def knife_edge(nx, ny, position=0.0, axis=0):
    """Knife edge: blocks the half plane nu < position along the axis
    (0: x, 1: y); the frequency 0 is kept at half amplitude.

    Parameters
    ----------
    nx, ny : arrays
    position : number, optional
    axis : int, optional

    Returns
    -------
    array
    """

    n = nx if axis == 0 else ny
    return np.where(n > position, 1.0, np.where(n == position, 0.5, 0.0))


def spiral_phase(nx, ny, charge=1, center_radius=0.0):
    """Spiral phase filter exp(i l atan2(ny, nx)), optionally with the
    frequencies within center_radius passed unchanged (keeps the
    background).

    Parameters
    ----------
    nx, ny : arrays
    charge : int, optional
    center_radius : number, optional

    Returns
    -------
    complex array
    """

    H = np.exp(1j*charge*np.arctan2(ny, nx))
    return np.where(np.hypot(nx, ny) <= center_radius, 1.0 + 0j, H)


def matched_filter(template, normalize=True, phase_only=False):
    """Matched filter of a template for the 4f correlator: the complex
    conjugate of its centred spectrum. The image of a scene through it is
    the cross-correlation of scene and template, with a peak where the
    template appears.

    Parameters
    ----------
    template : 2D array
        On the grid of the scene, centred.
    normalize : bool, optional
        Divide by the maximum of the spectrum.
    phase_only : bool, optional
        Keep only the phase of the conjugate spectrum (Horner and Gianino's
        phase-only filter): sharper peaks, better discrimination, all the
        light passes.

    Returns
    -------
    2D complex array
    """

    S = np.conj(_ft(template))
    if phase_only:
        return np.exp(1j*np.angle(S))
    return S/np.abs(S).max() if normalize else S


def coherent_cutoff(aperture_radius, wavelength, f):
    """Highest spatial frequency an iris of the given radius in the Fourier
    plane passes, nu_c = r/(lambda f).

    Parameters
    ----------
    aperture_radius, wavelength, f : numbers
        Vacuum wavelength in the unit of the other lengths.

    Returns
    -------
    number
    """

    return aperture_radius/(wavelength*f)
