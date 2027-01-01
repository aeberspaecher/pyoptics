"""Surface imperfections: scratches and digs, how they scatter, how a dark
field camera finds them, and how a drawing limits them.

Scattering
----------
A scratch or a dig changes the phase (or blocks the light) over its area S.
By Babinet's principle the scattered field is the difference to the
undamaged surface, so a flat-bottomed groove of the depth d scatters ::

    P/I = |exp(i phi) - 1|**2 S = 4 sin(phi/2)**2 S

out of a beam of the irradiance I, with phi = 4 pi d/lambda in reflection
and 2 pi (n - 1) d/lambda in transmission (`defect_phase()`,
`scattered_area()`); an opaque defect scatters its own area (its
shadow), a completely rough one twice its area on average. The
light goes into a diffraction pattern of the width lambda/w
(`collected_fraction()`): narrow scratches scatter wide.

Dark field inspection
---------------------
`darkfield_response()` images a complex surface with a ring of the
collection aperture. `render_darkfield()` draws the camera image of a list
of defects much smaller than the pixels, `detect()` finds them in an image
and measures length, brightness and width.

Drawing indications
-------------------
ISO 10110-7 permits N imperfections of the grade A, the square root of
the area in mm; more but smaller ones are allowed as long as the sum of the
areas stays below N A**2 (`iso10110_7()`), long scratches are limited by number
and width. The older scratch-dig numbers of MIL-PRF-13830B compare the brightness of a
scratch with a standard and give the diameter of a dig in 1/100 mm.

Lengths in mm unless noted.

References
----------
ISO 10110-7, Optics and photonics: Preparation of drawings for optical
elements and systems, Part 7: Surface imperfections.

MIL-PRF-13830B, Performance specification: Optical components for fire
control instruments.

M. Young, "Scratch-and-dig standard revisited", Appl. Opt. 25, 1922-1929
(1986).
"""

import numpy as np
from scipy import ndimage
from scipy.special import j0, j1


def defect_phase(depth, wavelength, n=None):
    """Phase of a pit of the given depth, in reflection, or in transmission
    into a glass of the index n."""

    return 4*np.pi*np.asarray(depth)/wavelength if n is None else 2*np.pi*(n - 1)*np.asarray(depth)/wavelength


def scattered_area(area, phase=None):
    """Scattered power over the irradiance, an area.

    Parameters
    ----------
    area : number or array
        Area of the defect.
    phase : number, array, None or "rough", optional
        Phase of the light through (or from) the defect [rad] against the
        undamaged surface. None: an opaque defect, which scatters its own
        area as the diffraction of its shadow. "rough": a random phase,
        whose mean over ``|exp(i phase) - 1|**2`` is 2: the light lost from
        the beam is scattered too, besides the shadow.

    Returns
    -------
    number or array
    """

    if phase is None:
        factor = 1.0
    elif isinstance(phase, str):
        if phase != "rough":
            raise ValueError("phase must be a number, None or 'rough'")
        factor = 2.0
    else:
        factor = 4*np.sin(np.asarray(phase)/2)**2

    return np.asarray(area, dtype=float)*factor


def collected_fraction(width, wavelength, na_min, na_max, shape="scratch", n=4000):
    """Fraction of the scattered light that a dark field objective collects
    between the numerical apertures na_min and na_max.

    Parameters
    ----------
    width : number
        Width of a scratch or diameter of a dig.
    wavelength : number
        Vacuum wavelength in mm.
    na_min, na_max : numbers
        Blocked centre and edge of the aperture. For a scratch the light
        lies in the plane across it.
    shape : {"scratch", "dig"}, optional
    n : int, optional
        Integration points.
    """

    if shape == "dig":
        # encircled energy of the Airy pattern
        def inside(na):
            v = np.pi*width*na/wavelength
            return 1 - j0(v)**2 - j1(v)**2
        return inside(na_max) - inside(na_min)
    s = np.linspace(na_min, na_max, n)
    f = (width/wavelength)*np.sinc(width*s/wavelength)**2

    return 2*np.sum(0.5*(f[1:] + f[:-1]))*(s[1] - s[0])


def darkfield_response(field, dx, wavelength, na_min, na_max):
    """Image intensity of a surface with the complex reflectance or
    transmittance `field` for normal illumination and an aperture that
    passes only na_min <= sin(theta) <= na_max (na_min = 0: bright field)."""

    field = np.asarray(field, dtype=complex)
    f = np.meshgrid(*[np.fft.fftfreq(m, dx) for m in field.shape], indexing="ij")
    na = wavelength*np.sqrt(sum(q**2 for q in f))

    return np.abs(np.fft.ifftn(np.fft.fftn(field)*((na >= na_min) & (na <= na_max))))**2


class Defect:
    """A scratch (length > 0) or a dig.

    Parameters
    ----------
    x, y : numbers
        Centre.
    width : number
        Width of the scratch or diameter of the dig.
    length : number, optional
    angle : number, optional
        Direction of the scratch (rad).
    depth : number, optional
        None: rough, scatters twice its area (`scattered_area()`).
    """

    def __init__(self, x, y, width, length=0.0, angle=0.0, depth=None):
        self.x, self.y, self.width, self.length, self.angle, self.depth = x, y, width, length, angle, depth

    @property
    def area(self):
        """Area of the defect in mm**2."""

        return self.width*self.length if self.length else np.pi*self.width**2/4

    @property
    def grade(self):
        """Square root of the area."""
        return np.sqrt(self.area)


def render_darkfield(defects, x, y, wavelength, resolution, na_min=0.1, na_max=0.5, background=0.0):
    """Camera image of defects in dark field: collected power per pixel area,
    in units of the irradiance.

    Every defect is a line or a disk that glows with its collected power,
    blurred by a Gaussian of the FWHM `resolution`; interference between
    different defects is neglected.
    """

    X, Y = np.meshgrid(x, y)
    s = resolution/2.3548
    image = np.full(X.shape, float(background))
    for d in defects:
        phase = "rough" if d.depth is None else defect_phase(d.depth, wavelength)
        power = scattered_area(d.area, phase)*collected_fraction(
            d.width, wavelength, na_min, na_max, "scratch" if d.length else "dig")
        c, q = np.cos(d.angle), np.sin(d.angle)
        u, v = c*(X - d.x) + q*(Y - d.y), -q*(X - d.x) + c*(Y - d.y)
        if d.length:
            s_w = np.hypot(s, d.width/np.sqrt(12))
            shape = np.exp(-0.5*(v/s_w)**2)/(s_w*np.sqrt(2*np.pi))
            shape = shape*0.5*(np.tanh((u + d.length/2)/s) - np.tanh((u - d.length/2)/s))/d.length
        else:
            s_w = np.hypot(s, d.width/4)
            shape = np.exp(-0.5*(u**2 + v**2)/s_w**2)/(2*np.pi*s_w**2)
        image += power*shape

    return image


def detect(image, x, y, threshold, min_pixels=3, aspect=3.0):
    """Bright objects in a dark field image.

    Parameters
    ----------
    image : 2D array
        With the background subtracted.
    x, y : arrays
    threshold : number
        Pixels above it belong to objects; touching pixels (also diagonally) form
        one object.
    min_pixels : int, optional
    aspect : number, optional
        Objects longer than this times their width are scratches.

    Returns
    -------
    list of dict
        kind, x, y, length, angle, power (sum over the object and a margin of two
        pixels, times the pixel area), brightest first.
    """

    image = np.asarray(image, dtype=float)
    X, Y = np.meshgrid(x, y)
    da = (x[1] - x[0])*(y[1] - y[0])
    labels, n = ndimage.label(image > threshold, structure=np.ones((3, 3)))
    out = []
    for i, box in enumerate(ndimage.find_objects(labels), start=1):
        box = tuple(slice(max(b.start - 2, 0), b.stop + 2) for b in box)
        sel = labels[box] == i
        if sel.sum() < min_pixels:
            continue
        w, xx, yy = image[box][sel], X[box][sel], Y[box][sel]
        cx, cy = np.average(xx, weights=w), np.average(yy, weights=w)
        cov = np.cov(np.vstack([xx, yy]), aweights=w, bias=True) + np.eye(2)*da/12
        val, vec = np.linalg.eigh(cov)
        # a uniform line of the length L has the variance L**2/12
        long = np.sqrt(12*max(val[1] - val[0], 0.0))
        grown = ndimage.binary_dilation(sel, np.ones((3, 3)), iterations=2) & ((labels[box] == i) | (labels[box] == 0))
        out.append({"kind": "scratch" if np.sqrt(val[1]/val[0]) > aspect else "dig", "x": cx, "y": cy, "length": long,
                    "angle": np.mod(np.arctan2(vec[1, 1], vec[0, 1]), np.pi),
                    "power": image[box][grown].sum()*da})

    return sorted(out, key=lambda d: -d["power"])


def iso10110_7(defects, number, grade, long_number=None, long_width=None, long_length=2.0):
    """Check against an indication 5/N x A; L N'' x A''.

    Parameters
    ----------
    defects : sequence of Defect
    number, grade : numbers
        N and A (mm).
    long_number, long_width : numbers, optional
        Permitted number and width of long scratches. Without them, long
        scratches count like all others.
    long_length : number, optional
        Scratches longer than this are long.

    Returns
    -------
    dict
        passed, area (sum of the counted areas), limit (N A**2), largest
        (largest grade), ignored (number of defects below 0.16 A, which do not
        count), long (number of long scratches), reasons (list of str).
    """

    long, rest = [], []
    for d in defects:
        (long if long_number is not None and d.length > long_length else rest).append(d)
    counted = [d for d in rest if d.grade > 0.16*grade]
    area, limit = sum(d.area for d in counted), number*grade**2
    largest = max((d.grade for d in rest), default=0.0)
    reasons = []
    if largest > grade*(1 + 1e-12):
        reasons.append("an imperfection is larger than the grade")
    if area > limit*(1 + 1e-12):
        reasons.append("the sum of the areas is too large")
    if long:
        if len(long) > long_number:
            reasons.append("too many long scratches")
        if long_width is not None and max(d.width for d in long) > long_width*(1 + 1e-12):
            reasons.append("a long scratch is too wide")

    return {"passed": not reasons, "area": area, "limit": limit, "largest": largest,
            "ignored": len(rest) - len(counted), "long": len(long), "reasons": reasons}


def shadow_contrast(defect_diameter, beam_diameter):
    """Drop of the irradiance in an image point whose light cone has the given
    diameter at the surface with an opaque defect."""

    return np.minimum((np.asarray(defect_diameter)/np.asarray(beam_diameter))**2, 1.0)
