"""Stops, pupils and vignetting of a paraxial system of thin lenses and
apertures.

Every real system has edges: lens rims, mounts, diaphragms. Two of them
matter most:

- the **aperture stop** limits the cone of light from an axial object
  point, so it sets the brightness and the resolution (the numerical
  aperture or the f-number). Its image through the elements in front of it
  is the **entrance pupil**, its image through the elements behind it the
  **exit pupil**. The marginal ray from the axial object point grazes the
  rim of the stop; the chief ray from an object point off the axis passes
  through the centre of the stop and of both pupils.
- the **field stop** limits the field, the size of the object that is
  imaged. It is the aperture that the chief ray hits first as the field
  grows; ideally it sits in an image plane (a detector frame, the field
  stop of an eyepiece), where its edge is sharp.

Apertures that are neither in a pupil nor in an image plane clip the
oblique beams partly: **vignetting**. Paraxially, each aperture projects to
a circle in the entrance pupil plane, shifted in proportion to the field;
the light that passes is the overlap of all these circles with the pupil
(`footprints()`, `vignetting()`). The field where the overlap begins to
shrink is the unvignetted field, the field where the chief ray is clipped
the field of view for 50 % (about), the field where it vanishes the fully
vignetted field (`field_limits()`).

A system here is a list of elements along z, thin lenses with a radius
(`lens()`) and apertures (`aperture()`). The object is at z_obj, or at
infinity (z_obj = -inf); the field is the object height, or for an object
at infinity the field angle in radians. Paraxial angles are slopes, u =
dy/dz.

References
----------
E. Hecht, "Optics", 5th ed., Pearson (2017), section 5.3.

W. J. Smith, "Modern Optical Engineering", 4th ed., McGraw-Hill (2008),
chapter 7.

J. E. Greivenkamp, "Field Guide to Geometrical Optics", SPIE Press
(2004), "Stops and pupils" and "Vignetting".

M. Born and E. Wolf, "Principles of Optics", 7th ed., Cambridge
University Press (1999), section 4.8.
"""

from collections import namedtuple

import numpy as np

__all__ = ["Element", "lens", "aperture", "trace", "aperture_stop", "pupils", "chief_ray",
           "footprints", "circle_overlap_area", "vignetting", "vignetting_rays", "field_limits"]


Element = namedtuple("Element", ["z", "f", "radius", "label"])
Element.__doc__ = """A thin element at z: focal length f (np.inf for a plain
aperture) and clear radius."""


def lens(z, f, radius, label="lens"):
    """Thin lens of focal length f and clear radius at z.

    Returns
    -------
    Element
    """

    return Element(float(z), float(f), float(radius), label)


def aperture(z, radius, label="aperture"):
    """Aperture (diaphragm) of the given radius at z.

    Returns
    -------
    Element
    """

    return Element(float(z), np.inf, float(radius), label)


def _sorted(elements):
    return sorted(elements, key=lambda e: e.z)


def trace(elements, z0, y0, u0):
    """Paraxial ray through the elements, from height y0 and slope u0 at z0
    (before the first element).

    Parameters
    ----------
    elements : list of Element
    z0, y0, u0 : numbers or arrays (y0, u0)

    Returns
    -------
    y : array, shape (len(elements),) + shape of y0
        Ray heights at the elements, in the order of increasing z.
    u : number or array
        Slope behind the last element.
    """

    y, u, z = np.asarray(y0, dtype=float), np.asarray(u0, dtype=float), z0
    heights = []
    for e in _sorted(elements):
        y = y + u*(e.z - z)
        z = e.z
        heights.append(y)
        u = u - y/e.f
    return np.array(heights), u


def _trace_back(elements, z0, y0, u0):
    """Ray traced backwards from z0 (behind the given elements) through them,
    returning the height and slope in front of the first one, at its z."""

    y, u, z = float(y0), float(u0), z0
    els = _sorted(elements)
    for e in els[::-1]:
        y = y + u*(e.z - z)
        z = e.z
        u = u + y/e.f
    return y, u, z


def _marginal_start(elements, z_obj):
    """Axial object ray with unit slope (finite object) or unit height
    (object at infinity), as (z, y, u) in front of the first element."""

    if np.isinf(z_obj):
        return _sorted(elements)[0].z, 1.0, 0.0
    return z_obj, 0.0, 1.0


def aperture_stop(elements, z_obj=-np.inf):
    """The element that limits the axial beam: the largest ratio of the
    height of an axial ray to the clear radius.

    Parameters
    ----------
    elements : list of Element
    z_obj : number, optional
        Object position; -inf for an object at infinity.

    Returns
    -------
    index : int
        Index into the elements sorted by z.
    scale : number
        The marginal ray: the slope (finite object) or the height (object at
        infinity) of the axial ray that grazes the rim of the stop.
    ratios : array
        Ray height over radius for each element, for the unit ray.
    """

    z0, y0, u0 = _marginal_start(elements, z_obj)
    y, _ = trace(elements, z0, y0, u0)
    ratios = np.abs(y)/np.array([e.radius for e in _sorted(elements)])
    i = int(np.argmax(ratios))
    return i, 1.0/ratios[i], ratios


def _image_of_stop(elements, stop, side):
    """Position and radius of the image of the stop through the elements on
    one side of it ('front': seen from object space, 'back': image space)."""

    els = _sorted(elements)
    s = els[stop]
    if side == "front":
        before = els[:stop]
        if not before:
            return s.z, s.radius
        # chief ray: through the centre of the stop; rim ray: parallel at the rim
        y_c, u_c, z_c = _trace_back(before, s.z, 0.0, 1.0)
        y_r, u_r, _ = _trace_back(before, s.z, s.radius, 0.0)
    else:
        after = els[stop + 1:]
        if not after:
            return s.z, s.radius
        y, u = trace(after, s.z, 0.0, 1.0)
        z_c, y_c, u_c = after[-1].z, y[-1], u
        y, u = trace(after, s.z, s.radius, 0.0)
        y_r, u_r = y[-1], u
    if u_c == 0:
        return (-np.inf if side == "front" else np.inf), np.inf
    z_p = z_c - y_c/u_c
    return z_p, abs(y_r + u_r*(z_p - z_c))


def pupils(elements, z_obj=-np.inf, stop=None):
    """Entrance and exit pupil: the images of the aperture stop through the
    elements in front of it and behind it.

    Parameters
    ----------
    elements : list of Element
    z_obj : number, optional
    stop : int, optional
        Index of the aperture stop (sorted by z); found with
        `aperture_stop()` if not given.

    Returns
    -------
    dict
        z_ep, r_ep, z_xp, r_xp (an infinite position means a telecentric
        pupil) and the stop index.
    """

    if stop is None:
        stop = aperture_stop(elements, z_obj)[0]
    z_ep, r_ep = _image_of_stop(elements, stop, "front")
    z_xp, r_xp = _image_of_stop(elements, stop, "back")
    return dict(z_ep=z_ep, r_ep=r_ep, z_xp=z_xp, r_xp=r_xp, stop=stop)


def _ray(field, p, z_obj, z_ep, z_first):
    """Object-space ray from the field point through the pupil point p:
    (z, y, u) at a plane in front of the first element."""

    if np.isinf(z_obj):
        u = field
        if np.isinf(z_ep):
            raise ValueError("object and entrance pupil both at infinity")
        return z_first, p + u*(z_first - z_ep), u
    if np.isinf(z_ep):         # telecentric in object space: pupil point = ray slope
        return z_obj, field, p
    return z_obj, field, (p - field)/(z_ep - z_obj)


def chief_ray(elements, z_obj, field, stop=None):
    """Heights of the chief ray (through the centre of the entrance pupil)
    at the elements.

    Parameters
    ----------
    elements : list of Element
    z_obj, field : numbers
    stop : int, optional

    Returns
    -------
    y : array
        Heights at the elements (sorted by z).
    u : number
        Slope behind the last element.
    """

    P = pupils(elements, z_obj, stop)
    z0, y0, u0 = _ray(field, 0.0, z_obj, P["z_ep"], _sorted(elements)[0].z)
    return trace(elements, z0, y0, u0)


def _coefficients(elements, z_obj, P):
    """Heights at the elements are A*field + B*p (p: pupil coordinate)."""

    zf = _sorted(elements)[0].z
    A = trace(elements, *_ray(1.0, 0.0, z_obj, P["z_ep"], zf))[0]
    B = trace(elements, *_ray(0.0, 1.0, z_obj, P["z_ep"], zf))[0]
    return A, B


def footprints(elements, z_obj, field, stop=None):
    """The apertures projected into the entrance pupil plane for one field
    point: circles of centre c and radius R in pupil coordinates; the
    light passes inside all of them.

    Parameters
    ----------
    elements : list of Element
    z_obj, field : numbers
    stop : int, optional

    Returns
    -------
    centers, radii : arrays
        One per element (sorted by z); the stop maps onto the pupil itself.
        An element in a plane conjugate to the object (B = 0) passes all or
        nothing: radius inf if the field point is inside it, else 0.
    r_ep : number
        Radius of the entrance pupil (for a telecentric pupil: the slope
        of the marginal ray).
    """

    P = pupils(elements, z_obj, stop)
    A, B = _coefficients(elements, z_obj, P)
    a = np.array([e.radius for e in _sorted(elements)])
    with np.errstate(divide="ignore", invalid="ignore"):
        centers = np.where(B != 0, -A*field/B, 0.0)
        radii = np.where(B != 0, a/np.abs(B), np.where(np.abs(A*field) <= a, np.inf, 0.0))
    r_ep = P["r_ep"]
    if np.isinf(r_ep):        # telecentric: the pupil coordinate is the slope
        r_ep = radii[P["stop"]]
    return centers, radii, r_ep


def circle_overlap_area(d, r1, r2):
    """Area of the intersection of two circles of radii r1, r2 at distance d.

    Parameters
    ----------
    d, r1, r2 : numbers or arrays

    Returns
    -------
    number or array
    """

    d, r1, r2 = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (d, r1, r2)))
    out = np.zeros(d.shape)
    small = np.minimum(r1, r2)
    inside = d <= np.abs(r1 - r2)
    out[inside] = np.pi*small[inside]**2
    part = (~inside) & (d < r1 + r2)
    dd, a, b = d[part], r1[part], r2[part]
    alpha = np.arccos(np.clip((dd**2 + a**2 - b**2)/(2*dd*a), -1, 1))
    beta = np.arccos(np.clip((dd**2 + b**2 - a**2)/(2*dd*b), -1, 1))
    out[part] = a**2*(alpha - np.sin(2*alpha)/2) + b**2*(beta - np.sin(2*beta)/2)
    return out[()] if out.ndim == 0 else out


def _pupil_samples(n):
    """Points filling the unit disk evenly (a Fermat spiral)."""

    k = np.arange(n) + 0.5
    r = np.sqrt(k/n)
    t = np.pi*(3 - np.sqrt(5))*k
    return r*np.cos(t), r*np.sin(t)


def vignetting(elements, z_obj, field, stop=None, n=20000):
    """Fraction of the entrance pupil whose rays pass all apertures, from
    the projected circles of `footprints()` (exact for one clipping
    aperture, sampled with n points for several).

    Parameters
    ----------
    elements : list of Element
    z_obj : number
    field : number or array
    stop : int, optional
    n : int, optional

    Returns
    -------
    number or array
        1 without vignetting, 0 when the field point is fully vignetted.
    """

    fields = np.atleast_1d(np.asarray(field, dtype=float))
    out = np.empty(fields.shape)
    px, py = _pupil_samples(n)
    for j, h in enumerate(fields):
        c, R, r_ep = footprints(elements, z_obj, h, stop)
        if np.any(R == 0):
            out[j] = 0.0
            continue
        ok = np.isfinite(R)
        clip = ok & (np.abs(c) + r_ep > R*(1 + 1e-12))
        if clip.sum() == 0:
            out[j] = 1.0
        elif clip.sum() == 1:
            i = np.flatnonzero(clip)[0]
            out[j] = circle_overlap_area(abs(c[i]), r_ep, R[i])/(np.pi*r_ep**2)
        else:
            x, y = r_ep*px, r_ep*py
            inside = np.ones(n, bool)
            for i in np.flatnonzero(clip):
                inside &= np.hypot(x - c[i], y) <= R[i]
            out[j] = inside.mean()
    return out[0] if np.ndim(field) == 0 else out


def vignetting_rays(elements, z_obj, field, stop=None, n=20000):
    """The same fraction by tracing n rays from the field point through the
    entrance pupil, in x and y, and testing them at every element: an
    independent check of `vignetting()`.

    Parameters
    ----------
    elements : list of Element
    z_obj, field : numbers
    stop : int, optional
    n : int, optional

    Returns
    -------
    number
    """

    P = pupils(elements, z_obj, stop)
    r_ep = P["r_ep"] if np.isfinite(P["r_ep"]) else footprints(elements, z_obj, field, stop)[2]
    px, py = _pupil_samples(n)
    zf = _sorted(elements)[0].z
    zx, yx, ux = _ray(field, r_ep*px, z_obj, P["z_ep"], zf)
    zy, yy, uy = _ray(0.0, r_ep*py, z_obj, P["z_ep"], zf)
    hx = trace(elements, zx, yx, ux)[0]
    hy = trace(elements, zy, yy, uy)[0]
    a = np.array([e.radius for e in _sorted(elements)])[:, None]
    passed = np.all(np.hypot(hx, hy) <= a*(1 + 1e-9), axis=0)
    return passed.mean()


def field_limits(elements, z_obj, stop=None):
    """Field limits set by the apertures other than the stop.

    Parameters
    ----------
    elements : list of Element
    z_obj : number
    stop : int, optional

    Returns
    -------
    dict
        unvignetted: the largest field without any vignetting;
        chief: the field where the chief ray is first clipped (the field of
        view, about 50 % vignetting); full: the field where one aperture
        alone blocks all light (with several clipping apertures the light
        can vanish earlier, see `vignetting()`); field_stop: index of the
        element that clips the chief ray first.
    """

    P = pupils(elements, z_obj, stop)
    A, B = _coefficients(elements, z_obj, P)
    a = np.array([e.radius for e in _sorted(elements)])
    r_ep = P["r_ep"] if np.isfinite(P["r_ep"]) else a[P["stop"]]/abs(B[P["stop"]])
    others = np.arange(len(a)) != P["stop"]
    with np.errstate(divide="ignore", invalid="ignore"):
        chief = np.where(A != 0, a/np.abs(A), np.inf)
        unvig = np.where(A != 0, np.clip(a - np.abs(B)*r_ep, 0, None)/np.abs(A), np.inf)
        full = np.where(A != 0, (a + np.abs(B)*r_ep)/np.abs(A), np.inf)
    chief, unvig, full = chief[others], unvig[others], full[others]
    idx = np.flatnonzero(others)
    return dict(unvignetted=unvig.min(), chief=chief.min(), full=full.min(), field_stop=int(idx[np.argmin(chief)]))
