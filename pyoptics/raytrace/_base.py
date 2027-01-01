"""Units, rotations, fields and launch directions.
"""

import numpy as np

from ..geometry import R_x, R_y, R_z


NM_PER_UNIT = {"nm": 1.0, "um": 1e3, "mm": 1e6, "cm": 1e7, "m": 1e9}


def _norm(v):
    return np.sqrt(np.sum(v**2, axis=-1))


def _dot(a, b):
    return np.sum(a*b, axis=-1)


def rotation(a_x=0.0, a_y=0.0, a_z=0.0):
    """Rotation matrix R_x(a_x) @ R_y(a_y) @ R_z(a_z).

    Parameters
    ----------
    a_x, a_y, a_z : numbers, optional
        Angles in radians, counterclockwise about the respective axis.

    Returns
    -------
    R : 3x3 array
    """

    return R_x(a_x) @ R_y(a_y) @ R_z(a_z)


def _frame(origin, R, decenter=(0.0, 0.0), tilt=(0.0, 0.0, 0.0)):
    """Frame (origin, R) moved by a decentre in its x-y plane and then tilted."""

    origin = origin + R @ np.array([decenter[0], decenter[1], 0.0])

    return origin, R @ rotation(*tilt)


class _SharedCache(dict):
    """A dict that copies of its owner share (deepcopy returns it) and that
    is pickled empty."""

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return _SharedCache, ()


class _RayFields:
    """Fields of the single rays, for rays of several fields aimed in one
    Newton iteration: arrays (fx, fy) of the x and y fields."""

    def __init__(self, fx, fy):
        self.fx, self.fy = fx, fy

    def __len__(self):
        return len(self.fx)

    def __getitem__(self, idx):
        return _RayFields(self.fx[idx], self.fy[idx])


def _sub(field, idx):
    """The fields of the rays idx (a field of all rays stays as it is)."""

    return field[idx] if isinstance(field, _RayFields) else field


def _field_xy(field):
    """(x, y) components of a scalar (y) or pair field (or the arrays of
    per ray fields)."""

    if isinstance(field, _RayFields):
        return field.fx, field.fy
    f = np.atleast_1d(np.asarray(field, dtype=float))
    if f.size == 1:
        return 0.0, float(f[0])

    return float(f[0]), float(f[1])


def field_direction(field):
    """Unit direction of the incoming rays of a field angle, also beyond 90°.

    Parameters
    ----------
    field : number or pair
        Field angle in radians (a y field) or a pair (x, y).

    Returns
    -------
    d : (3,) array
        (sin x cos y, cos x sin y, cos x cos y), normalized: the direction
        with the slopes (tan x, tan y) below 90 degrees, and for a y field
        the polar angle y with the z axis, which goes on to 180 degrees
        (light from behind the front vertex plane travels towards -z).
    """

    fx, fy = _field_xy(field)
    d = np.array([np.sin(fx)*np.cos(fy), np.cos(fx)*np.sin(fy), np.cos(fx)*np.cos(fy)])
    n = _norm(d)
    if n == 0:
        raise ValueError("No direction for the field {}.".format(field))

    return d/n


def _launch_basis(d):
    """Unit vectors (e1, e2) normal to the direction d: the x and y axes
    turned by the rotation (about z x d) that takes z to d."""

    k = np.cross([0.0, 0.0, 1.0], d)
    s, c = _norm(k), d[2]
    if s < 1e-15:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0 if c > 0 else -1.0, 0.0])
    k = k/s

    def turn(v):
        return v*c + np.cross(k, v)*s + k*_dot(k, v)*(1 - c)

    return turn(np.array([1.0, 0.0, 0.0])), turn(np.array([0.0, 1.0, 0.0]))
