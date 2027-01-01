"""Glass choice: the nearest catalogue glass and the edge of the glass map.
"""

import numpy as np

from ..glasses import Glass


# --- glasses ---------------------------------------------------------------

# Nominal (n_d, V_d) of common glasses of the Schott catalogue (Schott AG,
# "Optical Glass - Data Sheets"), as model glasses for
# `materials.abbe_dispersion()`.
GLASSES = {
    "N-FK51A": (1.48656, 84.47),
    "N-FK5": (1.48749, 70.41),
    "N-BK7": (1.51680, 64.17),
    "N-K5": (1.52249, 59.48),
    "N-KF9": (1.52346, 51.54),
    "LLF1": (1.54814, 45.75),
    "N-BAK4": (1.56883, 55.98),
    "N-BAK1": (1.57250, 57.55),
    "N-BALF4": (1.57956, 53.87),
    "N-SK4": (1.61272, 58.63),
    "N-SSK8": (1.61773, 49.83),
    "N-PSK53A": (1.61800, 63.39),
    "N-F2": (1.62005, 36.43),
    "N-SK16": (1.62041, 60.32),
    "N-SF2": (1.64769, 33.82),
    "N-LAK22": (1.65113, 55.89),
    "N-BAF10": (1.67003, 47.11),
    "N-SF5": (1.67271, 32.25),
    "N-SF8": (1.68894, 31.31),
    "N-LAK9": (1.69100, 54.71),
    "N-SF10": (1.72828, 28.53),
    "N-LAF2": (1.74397, 44.85),
    "N-SF11": (1.78472, 25.68),
    "N-SF6": (1.80518, 25.36),
    "N-SF57": (1.84666, 23.78),
    "N-LASF9": (1.85025, 32.17),
    "N-SF66": (1.92286, 20.88),
}


# Outline of the region of the (n_d, V_d) glass map that real glasses fill
# (approximately, through the glasses at its rim), counterclockwise in
# (n_d, V_d).
GLASS_MAP = np.array([(1.4865, 84.5), (1.4875, 70.4), (1.5235, 51.5), (1.6200, 36.4),
                      (1.7850, 25.7), (1.9230, 20.9), (1.9500, 30.0), (1.8850, 40.8),
                      (1.8000, 46.5), (1.7300, 54.5), (1.6200, 63.4), (1.5000, 81.6)])


def _glass_coordinates(n_d, V_d):
    """Scaled glass map coordinates: an index step of 0.01 counts like a
    step of 1 in the Abbe number."""

    return np.array([100*n_d, V_d])


def nearest_glass(n_d, V_d, catalog=None):
    """Name and data of the catalogue glass nearest to a model glass.

    Distance on the glass map with an index step of 0.01 counting as much as
    a step of 1 in the Abbe number.

    Parameters
    ----------
    n_d, V_d : number
        Model glass.
    catalog : dict or glasses.Catalog, optional
        name -> (n_d, V_d) (model glasses, default `GLASSES`) or a catalogue
        of real glasses of `pyoptics.glasses` (name -> Glass), e.g.
        ``glasses.catalog(("schott", "ohara"))``.

    Returns
    -------
    name : str
    glass : tuple (n_d, V_d) or glasses.Glass
        The value of the catalogue (a Glass is the material with the
        vendor's dispersion formula).
    """

    catalog = GLASSES if catalog is None else catalog
    p = _glass_coordinates(n_d, V_d)
    name = min(catalog, key=lambda k: np.sum((_glass_coordinates(*_nd_Vd(catalog[k])) - p)**2))
    g = catalog[name]

    return name, (g if isinstance(g, Glass) else tuple(g))


def _nd_Vd(glass):
    return (glass.n_d, glass.V_d) if isinstance(glass, Glass) else glass


def glass_map_distance(n_d, V_d, outline=GLASS_MAP):
    """Signed distance of a model glass from the rim of the glass map, in
    the scaled coordinates of `nearest_glass()`: negative inside (real
    glasses exist around it), positive outside.

    Parameters
    ----------
    n_d, V_d : number
    outline : (N, 2) array, optional
        Polygon (n_d, V_d) of the region, default `GLASS_MAP`.

    Returns
    -------
    float
    """

    P = np.array([_glass_coordinates(*v) for v in outline])
    q = _glass_coordinates(n_d, V_d)
    d_min, inside = np.inf, False
    for a, b in zip(P, np.roll(P, -1, axis=0)):
        ab = b - a
        t = np.clip(np.dot(q - a, ab)/np.dot(ab, ab), 0.0, 1.0)
        d_min = min(d_min, np.linalg.norm(q - a - t*ab))
        if (a[1] > q[1]) != (b[1] > q[1]):
            x = a[0] + (q[1] - a[1])*ab[0]/ab[1]
            inside ^= q[0] < x

    return -d_min if inside else d_min


def _model_glass(surface):
    m = surface.material
    if m is None and surface.n_after is not None:
        return float(surface.n_after), np.inf
    if isinstance(m, tuple):
        return float(m[0]), float(m[1])
    if isinstance(m, Glass):  # a catalogue glass becomes its model glass
        return m.n_d, m.V_d
    raise ValueError("A glass variable needs a surface with a model glass material=(n_d, V_d), "
                     "a catalogue glass or n_after.")
