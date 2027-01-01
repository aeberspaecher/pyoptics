"""Chromatic confocal sensors: distance and thickness from the colour that
is in focus.

A chromatic confocal sensor focuses the light of a broadband source,
coming out of a fibre or a pinhole, through a *hyperchromatic* lens whose
focal length depends strongly on the wavelength: each colour has its focus
at another distance. The light reflected by a surface goes back through
the lens to the pinhole, which passes only the colour that was focused on
the surface; a spectrometer behind the pinhole finds that colour, and a
calibration curve turns it into the distance. Unlike an interferometer,
the sensor reads an intensity peak, not a phase: the phase on reflection
of the material does not matter, and a single point measurement needs no
scan. Transparent plates and films give one peak per surface.

Model
-----
- The probe: a thin lens of a dispersive material images the pinhole
  onto the surface (`thin_lens_focus()`); the focus z_f(lambda) is the
  image distance at each wavelength.
- The axial response of a confocal system to a mirror at the defocus
  Delta from the focus is, for an ideal pinhole and a uniformly filled
  pupil of the half angle alpha (Wilson and Sheppard) ::

      I(u) = (sin(u/2)/(u/2))**2,  u = 8 pi n Delta sin(alpha/2)**2/lambda,

  (`axial_response()`); its FWHM in Delta is 5.57 lambda/(8 pi n
  sin(alpha/2)**2), about 0.89 lambda/NA**2 (`axial_fwhm()`).
- The detected spectrum is S(lambda) R I(z - z_f(lambda)), summed over the
  surfaces (`detector_spectrum()`); `peak_wavelength()` finds its peak,
  `calibrate()` fits the curve from peak wavelength to distance.
- A plate of the thickness t and the index n shifts the focus of its back
  face: the ray at the angle theta in air focuses at the apparent depth
  t cos(theta)/sqrt(n**2 - sin(theta)**2), t/n paraxially
  (`apparent_depth()`); `thickness_from_apparent()` inverts it.
  `plate_response()` computes the axial response through the plate ring
  by ring, with the spherical aberration that a large NA brings.

Lengths are in any unit; wavelengths and materials in the same unit
(`lci.as_index()` wraps a catalogue glass).

References
----------
T. Wilson and C. J. R. Sheppard, "Theory and Practice of Scanning Optical
Microscopy", Academic Press (1984) (axial response of a confocal
microscope).

H. J. Tiziani and H.-M. Uhde, "Three-dimensional image sensing by
chromatic confocal microscopy", Appl. Opt. 33, 1838-1843 (1994).

F. Blateyron, "Chromatic confocal microscopy", in R. Leach (ed.),
"Optical Measurement of Surface Topography", Springer (2011), 71-106.
"""

import numpy as np


def thin_lens_focus(wavelength, focal_length, material, wavelength_ref, object_distance=np.inf):
    """Image distance of a thin lens of a dispersive material at each
    wavelength, 1/f(lambda) = (n(lambda) - 1)/(n(lambda_ref) - 1)/f_ref.

    Parameters
    ----------
    wavelength : number or array
        Vacuum wavelength in the unit of the other lengths.
    focal_length : number
        Focal length at the reference wavelength.
    material : callable
        n(wavelength).
    wavelength_ref : number
    object_distance : number, optional
        Distance of the pinhole in front of the lens (np.inf: collimated).

    Returns
    -------
    number or array
        Distance of the focus behind the lens.
    """

    wl = np.asarray(wavelength, dtype=float)
    power = (material(wl) - 1)/(material(np.asarray(wavelength_ref, dtype=float)) - 1)/focal_length
    return 1/(power - 1/object_distance)


def axial_response(defocus, wavelength, NA, n=1.0):
    """Axial response of a confocal reflection system to a mirror,
    (sin(u/2)/(u/2))**2 with u = 8 pi n defocus sin(alpha/2)**2/lambda.

    Parameters
    ----------
    defocus : number or array
        Distance of the mirror from the focus.
    wavelength : number or array
        Vacuum wavelength in the unit of the other lengths.
    NA : number
        n sin(alpha).
    n : number, optional
        Index of the medium.

    Returns
    -------
    number or array
    """

    s2 = np.sin(np.arcsin(NA/n)/2)**2
    u = 8*np.pi*n*np.asarray(defocus, dtype=float)*s2/np.asarray(wavelength, dtype=float)
    return np.sinc(u/(2*np.pi))**2


def plate_response(defocus, wavelength, NA, thickness, n, n_rings=64):
    """Axial response of a confocal system to the back face of a plate,
    seen through its front face.

    The pupil is divided into rings of equal width in cos(theta) (which
    gives `axial_response()` exactly for thickness 0); the ring at the
    angle theta in air has the round trip phase
    2 k (defocus cos(theta) + t (n cos(theta_g) - cos(theta))), and the
    rings add coherently at the pinhole. The plate thus brings the
    spherical aberration of a focus inside glass: the peak sits at the
    apparent depth t/n for a small NA and moves and widens for a large
    one.

    Parameters
    ----------
    defocus : number or array
        Distance of the back face from the focus in air (geometrical
        position of the back face minus the focus without the plate).
    wavelength : number or array
        Broadcast against defocus. Wavelength in the unit of the other lengths.
    NA : number
    thickness : number
    n : number or array
        Index of the plate (broadcast against the wavelength).
    n_rings : int, optional
        Gauss-Legendre nodes over cos(theta).

    Returns
    -------
    number or array
        Relative to a mirror in focus without the plate (no Fresnel losses).
    """

    c0 = np.sqrt(1 - NA**2)
    x, w = np.polynomial.legendre.leggauss(n_rings)
    c = c0 + (1 - c0)*0.5*(x + 1)
    w = w/np.sum(w)
    d = np.asarray(defocus, dtype=float)[..., None]
    k = 2*np.pi/np.asarray(wavelength, dtype=float)[..., None]
    nn = np.asarray(n, dtype=float)[..., None]
    phase = 2*k*(d*c + thickness*(np.sqrt(nn**2 - 1 + c**2) - c))
    return np.abs(np.sum(w*np.exp(1j*phase), axis=-1))**2


def axial_fwhm(wavelength, NA, n=1.0):
    """FWHM in defocus of `axial_response()`, 5.566 lambda/(8 pi n
    sin(alpha/2)**2) (about 0.89 lambda/NA**2 for a small NA).

    Parameters
    ----------
    wavelength : number or array
        Vacuum wavelength in the unit of the other lengths.
    NA : number
    n : number, optional

    Returns
    -------
    number or array
    """

    s2 = np.sin(np.arcsin(NA/n)/2)**2
    return 2*2.78316*np.asarray(wavelength)/(8*np.pi*n*s2)


def detector_spectrum(z, wavelengths, focus, source, NA, reflectance=1.0):
    """Spectrum behind the pinhole for surfaces at the distances z.

    Parameters
    ----------
    z : number or array
        Distance(s) of the surface from the lens; an array along a new last
        but one axis is summed incoherently when `reflectance` is a
        sequence of the same length (several surfaces).
    wavelengths : 1d array
        Vacuum wavelengths in the unit of the other lengths.
    focus : 1d array
        Focus z_f at each wavelength (`thin_lens_focus()`).
    source : 1d array
        Source spectrum S(lambda) times the response of the spectrometer.
    NA : number
    reflectance : number or sequence, optional
        Power reflectance of the surface(s).

    Returns
    -------
    array, shape z.shape + (len(wavelengths),) (or without the surface
    axis for several surfaces)
    """

    wl = np.asarray(wavelengths, dtype=float)
    zf = np.asarray(focus, dtype=float)
    S = np.asarray(source, dtype=float)
    R = np.asarray(reflectance, dtype=float)
    z = np.asarray(z, dtype=float)
    I = S*axial_response(z[..., None] - zf, wl, NA)
    if R.ndim == 0:
        return R*I
    return np.sum(R[:, None]*I, axis=-2)


def peak_wavelength(wavelengths, spectrum, threshold=0.2, window=None):
    """Wavelength of the peak of detector spectra: the centroid of the
    samples above threshold*max around the maximum.

    Parameters
    ----------
    wavelengths : 1d array
        Vacuum wavelengths in the unit of the other lengths.
    spectrum : array, shape (..., len(wavelengths))
    threshold : number, optional
        Relative to the maximum; it must stay above the first sidelobe of
        the axial response (4.7 %). Lower values use more pixels and give
        a less biased centroid when the peak covers few pixels.
    window : (number, number), optional
        Only this range of wavelengths is searched (for the second peak of
        a plate).

    Returns
    -------
    array
    """

    wl = np.asarray(wavelengths, dtype=float)
    s = np.asarray(spectrum, dtype=float)
    if window is not None:
        s = np.where((wl >= window[0]) & (wl <= window[1]), s, 0.0)
    flat = s.reshape(-1, len(wl))
    out = np.empty(flat.shape[0])
    for i, row in enumerate(flat):
        j = np.argmax(row)
        lo = j
        while lo > 0 and row[lo - 1] >= threshold*row[j]:
            lo -= 1
        hi = j
        while hi < len(row) - 1 and row[hi + 1] >= threshold*row[j]:
            hi += 1
        w = row[lo:hi + 1] - threshold*row[j]
        out[i] = np.sum(w*wl[lo:hi + 1])/np.sum(w) if np.sum(w) > 0 else wl[j]
    return out.reshape(s.shape[:-1]) if s.ndim > 1 else out[0]


def calibrate(peak_wavelengths, distances, order=5):
    """Calibration curve from peak wavelength to distance: a polynomial
    fitted to the peaks measured at known distances (a stage with a
    displacement interferometer).

    Parameters
    ----------
    peak_wavelengths, distances : 1d arrays
    order : int, optional

    Returns
    -------
    numpy.polynomial.Polynomial
        Call it with peak wavelengths to get distances.
    """

    return np.polynomial.Polynomial.fit(peak_wavelengths, distances, order)


def apparent_depth(thickness, n, sin_theta=0.0):
    """Apparent depth of the back face of a plate for the ray at the angle
    theta in air, t cos(theta)/sqrt(n**2 - sin(theta)**2) (t/n paraxially).

    Parameters
    ----------
    thickness : number or array
    n : number or array
        Index of the plate (at the wavelength of the peak).
    sin_theta : number, optional
        Sine of the angle in air; NA/sqrt(2) is a fair choice for a
        uniformly filled pupil.

    Returns
    -------
    number or array
    """

    s = np.asarray(sin_theta, dtype=float)
    return np.asarray(thickness)*np.sqrt(1 - s**2)/np.sqrt(np.asarray(n)**2 - s**2)


def thickness_from_apparent(apparent, n, sin_theta=0.0):
    """Inverse of `apparent_depth()`.

    Parameters
    ----------
    apparent : number or array
        Distance between the two peaks (in distance units).
    n : number or array
    sin_theta : number, optional

    Returns
    -------
    number or array
    """

    s = np.asarray(sin_theta, dtype=float)
    return np.asarray(apparent)*np.sqrt(np.asarray(n)**2 - s**2)/np.sqrt(1 - s**2)
