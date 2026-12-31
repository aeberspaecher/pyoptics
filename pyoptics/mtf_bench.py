"""The MTF bench: image quality, focal length and distortion of a finished
lens.

An MTF bench images a narrow slit, a pinhole or an edge, usually placed in
the focus of a collimator, with the lens under test and records the
image with a scanning slit or, magnified by a relay objective, with a
camera. The image of a line is the line spread function (LSF); its Fourier
transform is the MTF, multiplied by the MTFs of everything else in the
chain, which have to be divided out.

- `line_spread()` sums a PSF along the line, `slit_scan()` records it with
  slits of finite width, `edge_scan()` with a knife edge.
- `mtf_from_lsf()` and `mtf_from_edge()` evaluate the scans; `slit_mtf()`,
  `relay_mtf()` and `sensor.pixel_mtf()` are the corrections.
- `focal_length_and_distortion()` fits f and the distortion to image
  heights measured at known field angles; `nodal_slide_shift()` is the
  motion of the image when the lens turns about a point on its axis,
  zero at the rear nodal point.
- `focus_curves()` finds the best focus of through-focus curves.

Lengths are in mm, frequencies in cycles per mm, angles in rad.

References
----------
ISO 9334 and ISO 9335, Optics and photonics: Optical transfer function,
Definitions and mathematical relationships; Principles and procedures of
measurement.

T. L. Williams, "The Optical Transfer Function of Imaging Systems",
Institute of Physics Publishing (1999).
"""

import numpy as np

from .analytical import circular_otf


def line_spread(psf, dx, axis=0):
    """Line spread function of an intensity PSF, normalized to the area 1.

    Parameters
    ----------
    psf : 2D array
        Intensity.
    dx : number
        Pixel pitch.
    axis : int, optional
        Direction of the line (0: a line along y, the LSF is a function of x).
    """

    lsf = np.asarray(psf, dtype=float).sum(axis=axis)

    return lsf/(lsf.sum()*dx)


def _box(signal, x, width):
    """Convolution with a normalized box, exact for band limited data."""

    if width == 0:
        return np.asarray(signal, dtype=float)
    f = np.fft.fftfreq(len(x), x[1] - x[0])

    return np.fft.ifft(np.fft.fft(signal)*np.sinc(f*width)).real


def slit_scan(x, lsf, source_width=0.0, detector_width=0.0):
    """Signal of a scanning slit: the LSF convolved with the image of the
    source slit and with the detector slit (widths in the image plane)."""

    return _box(_box(lsf, x, source_width), x, detector_width)


def edge_scan(x, lsf):
    """Signal behind a knife edge at the positions x (the light that has
    x' < x), for an LSF of unit area."""

    dx = x[1] - x[0]
    f = np.fft.fftfreq(len(x), dx)
    # light between the samples i - 1 and i, exact for band limited data
    step = np.fft.ifft(np.fft.fft(lsf)*np.sinc(f*dx)*np.exp(-1j*np.pi*f*dx)).real*dx

    return np.cumsum(step)


def mtf_from_lsf(x, lsf, frequencies, background=0.0):
    """Modulus of the normalized Fourier transform of a line spread function
    at any frequencies."""

    s = np.asarray(lsf, dtype=float) - background
    F = np.exp(-2j*np.pi*np.outer(np.atleast_1d(frequencies), x)) @ s

    return np.abs(F)/abs(s.sum())


def mtf_from_edge(x, edge, frequencies):
    """MTF from a knife edge scan: the differences of neighbouring samples are
    the LSF averaged over one step, which is divided out."""

    x, d = np.asarray(x), np.diff(edge)
    dx = x[1] - x[0]

    return mtf_from_lsf(0.5*(x[1:] + x[:-1]), d, frequencies)/np.abs(np.sinc(np.asarray(frequencies)*dx))


def slit_mtf(frequencies, *widths):
    """MTF of slits of the given widths."""

    out = np.ones_like(np.asarray(frequencies, dtype=float))
    for w in widths:
        out = out*np.abs(np.sinc(np.asarray(frequencies)*w))

    return out


def relay_mtf(frequencies, NA, wavelength):
    """MTF of a diffraction limited relay objective of the numerical aperture
    NA, for incoherent light, in frequencies of the image under test."""

    return circular_otf(np.asarray(frequencies, dtype=float), NA, wavelength)


def focal_length_and_distortion(angles, heights, order=2, offset=True):
    """Focal length and distortion from image heights at known field angles.

    The heights follow h = h0 + f tan(w) (1 + k1 tan(w)**2 + k2 tan(w)**4 ...).

    Parameters
    ----------
    angles : array
        Field angles w (rad), of both signs.
    heights : array
    order : int, optional
        Number of distortion coefficients.
    offset : bool, optional
        Fit the image position of the axis h0.

    Returns
    -------
    f : number
    k : array
        Distortion coefficients; the relative distortion is
        sum_j k_j tan(w)**(2 j).
    h0 : number
    residuals : array
    """

    t = np.tan(np.asarray(angles, dtype=float))
    A = np.column_stack([t**(2*j + 1) for j in range(order + 1)] + ([np.ones_like(t)] if offset else []))
    c = np.linalg.lstsq(A, heights, rcond=None)[0]
    k = c[1:order + 1]/c[0]

    return c[0], k, c[-1] if offset else 0.0, np.asarray(heights) - A @ c


def nodal_slide_shift(angle, distance):
    """Lateral shift of the image of a distant point when the lens turns by
    `angle` about a point on its axis at the `distance` in front of its rear
    nodal point (negative: behind it)."""

    return np.asarray(distance)*np.sin(angle)


def focus_curves(z, curves):
    """Focus of maximum contrast of each through-focus curve, from a parabola
    through the three highest neighbouring samples.

    Parameters
    ----------
    z : array (n,)
        Equidistant.
    curves : array (..., n)

    Returns
    -------
    array (...)
    """

    c = np.asarray(curves, dtype=float)
    i = np.clip(np.argmax(c, axis=-1), 1, len(z) - 2)[..., None]
    a, b, d = (np.take_along_axis(c, i + k, axis=-1)[..., 0] for k in (-1, 0, 1))

    return np.asarray(z)[i[..., 0]] + 0.5*(a - d)/(a - 2*b + d)*(z[1] - z[0])
