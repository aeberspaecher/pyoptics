"""Masks useful for optical applications.

Units: all lengths, the wavelength included, in one unit of your choice.
"""

import warnings

import numpy as np

from .utils import ensure_meshgrid, wavenumber


def circular_mask(x, y, R, x0=0.0, y0=0.0):
    """Create circular disk.

    Parameters
    ----------
    x, y : arrays
    R : number
        Radius of disk.
    x0, y0 : numbers, optional
        Center coordinates.

    Returns
    -------
    mask : array, int
    """

    XX, YY = ensure_meshgrid(x, y)

    mask = np.zeros(np.shape(XX), dtype=int)
    mask[(XX -x0)**2 + (YY-y0)**2 <= R**2] = 1

    return mask


def annular_mask(x, y, R_outer, R_inner, x0=0.0, y0=0.0):
    """Create annular disk.

    Parameters
    ----------
    x, y : arrays
    R_outer, R_inner : numbers
        Outer and inner radius of annulus.
    x0, y0 : numbers, optional
        Center coordinates.

    Returns
    -------
    mask : array
    """

    mask = circular_mask(x, y, R_outer, x0, y0)
    mask_inner = circular_mask(x, y, R_inner, x0, y0)
    mask[mask_inner > 0] = 0

    return mask


def rectangular_mask(x, y, a, b, x0=0.0, y0=0.0, include_1d_output=False):
    """Create rectangular mask.

    Parameters
    ----------
    x, y : arrays
    a, b : numbers
        Half side lengths of rectangle.
    x0, y0 : numbers, optional
        Center coordinates.
    include_1d_output : boolean, optional
        If True, return signature is (mask, mask_x, mask_y) with mask being the
        outer product of mask_y and mask_x.

    Returns
    -------
    mask : array, int
    """

    mask_x = np.zeros_like(x, dtype=int)
    mask_x[((x - x0) >= -a) & ((x - x0) <= +a)] = 1
    mask_y = np.zeros_like(y, dtype=int)
    mask_y[((y - y0) >= -b) & ((y - y0) <= +b)] = 1
    mask = np.outer(mask_y, mask_x)

    # TODO: variable signature - is this needed?
    if include_1d_output:
        return mask, mask_x, mask_y
    else:
        return mask


def rectangluar_mask(*args, **kwargs):
    """Deprecated misspelling of :func:`rectangular_mask`, kept for old code."""
    warnings.warn("rectangluar_mask() is deprecated, use rectangular_mask()", DeprecationWarning, stacklevel=2)
    return rectangular_mask(*args, **kwargs)


def siemens_star(x, y, spokes, radius, x0=0.0, y0=0.0):
    """Siemens star test target: spokes bright sectors (where cos(spokes phi)
    > 0) inside a disk; the local period 2 pi r/spokes falls towards the
    centre, so one target shows the resolution limit as the radius where the
    spokes blur.

    Parameters
    ----------
    x, y : arrays
        Coordinates, broadcast against each other: meshed grids for an
        image, or the points of a ray set.
    spokes : int
        Number of bright spokes.
    radius : number
        Outer radius (np.inf for a star that fills the whole grid).
    x0, y0 : numbers, optional
        Center coordinates.

    Returns
    -------
    mask : array, int
    """

    dx, dy = np.asarray(x) - x0, np.asarray(y) - y0
    r, phi = np.hypot(dx, dy), np.arctan2(dy, dx)

    return ((r < radius) & (np.cos(spokes*phi) > 0)).astype(int)


def elliptical_mask(x, y, a, b, x0=0.0, y0=0.0):
    """Create elliptical mask.

    Parameters
    ----------
    x, y : arrays
    a, b : numbers
        Semi-major axis of ellipse.
    x0, y0 : numbers, optional
        Center coordinates.

    Returns
    -------
    mask : array
    """

    XX, YY = ensure_meshgrid(x, y)

    mask = np.zeros(np.shape(XX), dtype=int)
    mask[(XX -x0)**2/a**2 + (YY-y0)**2/b**2 <= 1] = 1

    return mask


def to_bool(mask):
    """Return a boolean mask from an integer one.

    Parameters
    ----------
    mask : array, integer

    Returns
    -------
    mask_bool : array, boolean
    """

    return np.array(mask, dtype=bool)


def to_int(mask):
    """Return integer mask from an integer one.

    Parameters
    ----------
    mask : array, bool

    Returns
    -------
    mask_int : array, integer
    """

    return np.array(mask, dtype=int)


def mask_from_polygon(x, y, x_poly, y_poly):
    """Create masks from interior of a convex or concave polygon.

    Parameters
    ----------
    x, y : array
        Coordinates of to create mask of.
    x_poly, y_poly : arrays
        Linear arrays of coordinates on polygonal boundaries.

    Returns
    -------
    mask : array
        Integer mask, 1 for all interior points, 0 for all points outisde given
        polygon.
    """

    import matplotlib.path as mpl_path  # optional dependency, only needed here

    X, Y = ensure_meshgrid(x, y)

    path = mpl_path.Path(np.vstack([x_poly, y_poly]).T)
    mask = path.contains_points(np.vstack([X.ravel(), Y.ravel()]).T)
    mask = to_int(np.reshape(mask, X.shape))

    return mask


# TODO: "soft masks" that are not really binary (i.e. anti-aliased masks)?


def thin_lens(x, y, f, wavelength, n=1.0, x0=0.0, y0=0.0):
    """Complex transmission of an ideal thin lens (paraxial).

    Parameters
    ----------
    x, y : arrays
    f : number
        Focal length. f > 0 for a converging lens.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    n : number, optional
        Refractive index of the medium behind the lens.
    x0, y0 : numbers, optional
        Center coordinates.

    Returns
    -------
    t : array
        exp(-i*k*r**2/(2*f)). With the exp(i(kz - omega*t)) convention, this
        turns a plane wave into a wave converging towards z = f.
    """

    XX, YY = ensure_meshgrid(x, y)
    k = wavenumber(wavelength, n)

    return np.exp(-1j*k*((XX - x0)**2 + (YY - y0)**2)/(2*f))
