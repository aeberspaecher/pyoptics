"""Residual functions for `LensOptimizer`: ray errors, distortion, telecentricity
and clearances.
"""

import numpy as np

from ..raytrace import CoordinateBreak
from ._helpers import (
    FAILED, _aimed_chief, _chief, _fields, _linearized_chief, _max_radius, _paraxial,
    _paraxial_linearize, _pupil_rings, _slope, _small_differences, _trace,
)


def ray_errors(fields=(0.0, 0.5, 0.75, 1.0), rings=(0.4, 0.7, 0.9, 1.0), spokes=6,
               tolerance=1e-4):
    """Transverse ray aberrations relative to the chief ray.

    Parameters
    ----------
    fields : sequence, optional
        Fields as fractions of the maximum field of the system (y fields).
    rings, spokes : optional
        Normalized pupil radii of the rings and the number of rays per unit
        radius on each (half) ring.
    tolerance : number, optional
        Tolerance in the length unit of the system (default 0.1 um for mm).

    Returns
    -------
    operand : callable
        operand(system) returns the x and y errors of all rays / tolerance;
        operand.linearize(lin) also their analytic Jacobian
        (`ray_derivatives`).
    """

    px, py = _pupil_rings(rings, spokes)

    def operand(system):
        out = []
        for I, _ in _trace(system, _fields(system, fields), px, py):
            e = (I[1:, :2] - I[0, :2])/tolerance
            out.append(np.nan_to_num(e, nan=FAILED, posinf=FAILED, neginf=FAILED).ravel())

        return np.concatenate(out)

    def linearize(lin):
        from ..ray_derivatives import clean

        K = len(px) + 1
        rd = lin.trace_fields(_fields(lin.system, fields), np.concatenate([[0.0], px]),
                              np.concatenate([[0.0], py]))
        r, J = [], []
        for j in range(len(fields)):
            sl = slice(j*K + 1, (j + 1)*K)
            r.append(((rd.I[sl, :2] - rd.I[j*K, :2])/tolerance).ravel())
            dI = (rd.dI[:, sl, :2] - rd.dI[:, j*K:j*K + 1, :2])/tolerance
            J.append(dI.reshape(len(dI), -1).T)

        return clean(np.concatenate(r), np.concatenate(J))

    operand.linearize = linearize

    return operand


def distortion(magnification, fields=(0.5, 0.75, 1.0), tolerance=1e-5, aim=False):
    """Chief ray image height minus magnification*object height (finite
    objects).

    Parameters
    ----------
    magnification : number
        Nominal lateral magnification.
    fields : sequence, optional
        Fields as fractions of the maximum object height.
    tolerance : number, optional
        Tolerance in the length unit (default 10 nm for mm).
    aim : bool, optional
        Use the real chief ray through the centre of the stop (ray aiming
        for this ray only) instead of the system's chief ray (which, without
        ray aiming, is aimed at the paraxial entrance pupil).

    Returns
    -------
    operand : callable
    """

    def operand(system):
        f = _fields(system, fields)
        if aim:
            out = (_aimed_chief(system, f)[1][:, 1] - magnification*np.array(f))/tolerance
        else:
            out = [(_chief(system, fk)[0][1] - magnification*fk)/tolerance for fk in f]

        return np.nan_to_num(np.array(out), nan=FAILED)

    def linearize(lin):
        from ..ray_derivatives import clean

        f = _fields(lin.system, fields)
        rd = _linearized_chief(lin, f, aim)

        return clean((rd.I[:, 1] - magnification*np.array(f))/tolerance, rd.dI[:, :, 1].T/tolerance)

    operand.linearize = linearize

    return operand


def ftheta(efl=None, fields=(0.3, 0.5, 0.7, 0.85, 1.0), tolerance=1e-3, aim=False):
    """F-theta law of a scan lens: chief ray image height minus f*theta
    (object at infinity, fields are scan angles).

    Parameters
    ----------
    efl : number, optional
        Focal length f of the law. Default: the paraxial focal length of
        the system in each evaluation (then only the shape of h(theta) is
        corrected, the scale follows the focal length).
    fields : sequence, optional
        Fields as fractions of the maximum field angle.
    tolerance : number, optional
        Tolerance in the length unit (default 1 um for mm).
    aim : bool, optional
        Use the real chief ray through the centre of the stop (see
        `distortion()`). Not needed when the stop is the first surface
        (a scanner in front of the lens).

    Returns
    -------
    operand : callable
    """

    def operand(system):
        th = np.array(_fields(system, fields))
        f = system.paraxial().efl if efl is None else efl
        if aim:
            h = _aimed_chief(system, list(th))[1][:, 1]
        else:
            h = np.array([_chief(system, t)[0][1] for t in th])

        return np.nan_to_num((h - f*th)/tolerance, nan=FAILED)

    def linearize(lin):
        from ..ray_derivatives import clean

        th = np.array(_fields(lin.system, fields))
        rd = _linearized_chief(lin, list(th), aim)
        if efl is None:
            f, df = lin.system.paraxial().efl, lin.derivative(lambda s: s.paraxial().efl)
        else:
            f, df = efl, np.zeros(lin.n_parameters)
        J = (rd.dI[:, :, 1] - df[:, None]*th[None, :]).T/tolerance

        return clean((rd.I[:, 1] - f*th)/tolerance, J)

    operand.linearize = linearize

    return operand


def projection(kind="equisolid", efl=None, fields=(0.3, 0.5, 0.7, 0.85, 1.0), tolerance=1e-3):
    """Fisheye projection law: chief ray image height minus the height of
    a projection (object at infinity, fields are field angles, also beyond
    90 degrees with a ``wide_angle`` system).

    Parameters
    ----------
    kind : str, optional
        One of `fisheye.PROJECTIONS`: "equisolid" 2f sin(theta/2)
        (default), "equidistant" f theta (as `ftheta()`), "stereographic"
        2f tan(theta/2), "orthographic" f sin(theta), "rectilinear"
        f tan(theta).
    efl : number, optional
        Focal length f of the law. Default: the paraxial focal length of
        the system in each evaluation (then only the shape of h(theta) is
        corrected).
    fields : sequence, optional
        Fields as fractions of the maximum field angle.
    tolerance : number, optional
        Tolerance in the length unit (default 1 um for mm).

    Returns
    -------
    operand : callable
        The chief rays are those of the system (aimed at the centre of the
        stop with ray aiming); no analytic linearization (wide angle
        systems need finite difference Jacobians).

    Notes
    -----
    Notebook 436 (fisheye lenses) designs a 190 degree equisolid lens with it.
    """

    from ..fisheye import image_height, _check

    _check(kind)

    def operand(system):
        th = np.array(_fields(system, fields))
        f = system.paraxial(0.0).efl if efl is None else efl
        h = np.array([_chief(system, t)[0][1] for t in th])

        return np.nan_to_num((h - image_height(th, f, kind))/tolerance, nan=FAILED)

    return operand


def image_telecentricity(fields=(0.5, 0.75, 1.0), tolerance=1e-3, aim=False):
    """Image space chief ray slopes dy/dz.

    Parameters
    ----------
    fields : sequence, optional
        Fields as fractions of the maximum field.
    tolerance : number, optional
        Tolerance in radians (default 1 mrad).
    aim : bool, optional
        Use the real chief ray through the centre of the stop (see
        `distortion()`). Without ray aiming the system's chief ray is aimed
        at the paraxial entrance pupil, and the pupil aberrations of a high
        NA lens make its slopes differ from those of the real chief ray by
        tens of mrad.

    Returns
    -------
    operand : callable
    """

    def operand(system):
        f = _fields(system, fields)
        D = _aimed_chief(system, f)[2] if aim else np.array([_chief(system, fk)[1] for fk in f])
        out = D[:, 1]/D[:, 2]/tolerance

        return np.nan_to_num(np.array(out), nan=FAILED)

    def linearize(lin):
        from ..ray_derivatives import clean

        rd = _linearized_chief(lin, _fields(lin.system, fields), aim)
        v, dv = _slope(rd.D, rd.dD)

        return clean(v/tolerance, dv.T/tolerance)

    operand.linearize = linearize

    return operand


def object_telecentricity(tolerance=1e-4, aim=False, fields=(0.5, 0.75, 1.0)):
    """Object space chief ray slope (finite objects): zero for an entrance
    pupil at infinity.

    Parameters
    ----------
    tolerance : number, optional
        Tolerance in radians.
    aim : bool, optional
        False (default): the paraxial chief ray slope at the maximum field.
        True: the slopes of the real chief rays through the centre of the
        stop at `fields` (see `image_telecentricity()`).
    fields : sequence, optional
        Fields as fractions of the maximum field (with aim).

    Returns
    -------
    operand : callable
    """

    def operand(system):
        if aim:
            d = _aimed_chief(system, _fields(system, fields))[0]

            return np.nan_to_num(d[:, 1]/d[:, 2]/tolerance, nan=FAILED)
        u_c = system._object_slopes()[1]

        return np.array([u_c*system.max_field/tolerance])

    def linearize(lin):
        from ..ray_derivatives import clean

        if not aim:
            return _small_differences(operand, lin)
        rd = _linearized_chief(lin, _fields(lin.system, fields), True)
        v, dv = _slope(rd.d0, rd.dd0)

        return clean(v/tolerance, dv.T/tolerance)

    operand.linearize = linearize

    return operand


def paraxial_target(name, value, tolerance):
    """Attribute `name` of `System.paraxial()` (e.g. "magnification", "efl",
    "na") against a target value.

    Parameters
    ----------
    name : str
        Attribute of `raytrace.Paraxial`.
    value : number
        Target.
    tolerance : number
        Tolerance.

    Returns
    -------
    operand : callable
    """

    def operand(system):
        return np.array([(getattr(_paraxial(system), name) - value)/tolerance])

    return _paraxial_linearize(operand)


def clearances(min_air=1.0, min_center=None, min_edge=3.0, margin=1.05, tolerance=0.01,
               min_object_distance=None, min_image_distance=None):
    """Penalties for lenses that are too thin and air spaces that close.

    Thicknesses are checked on the axis and at the rim of the beam, the
    paraxial ``|y| + |ybar|`` (at the maximum field) times margin, the larger of
    the two surfaces of each space. During the stages of
    `LensOptimizer.run()` the rim is that of the full aperture and field.

    Parameters
    ----------
    min_air : number, optional
        Smallest air space, on axis and at the rim (also object and image
        distance).
    min_center : number, optional
        Smallest centre thickness of a lens (default: min_edge).
    min_edge : number, optional
        Smallest edge thickness of a lens.
    margin : number, optional
        Rim height relative to the paraxial beam.
    tolerance : number, optional
        A violation by tolerance gives a residual of 1 (default 10 um for
        mm); satisfied constraints give 0.
    min_object_distance, min_image_distance : number, optional
        Smallest distances from the object to the first vertex and from the
        last vertex to the image (working distance); default min_air.

    Returns
    -------
    operand : callable
    """

    min_center = min_edge if min_center is None else min_center

    min_object = min_air if min_object_distance is None else min_object_distance
    min_image = min_air if min_image_distance is None else min_image_distance

    def operand(system):
        p = _paraxial(system)
        na_scale, field_scale = system.__dict__.get("_stage", (1.0, 1.0))
        rim = margin*(np.abs(p.marginal[:, 0])/na_scale + np.abs(p.chief[:, 0])/field_scale)
        n = system.n
        out = [min_object - system.object_distance]
        S = system.surfaces
        for i in range(len(S)):
            t = S[i].thickness*system.sigma[i + 1]
            glass = not system._is_gap(n[i + 1])
            if i == len(S) - 1:
                out.append(min_image - t)
                continue
            if isinstance(S[i], CoordinateBreak) or isinstance(S[i + 1], CoordinateBreak):
                continue
            r = max(rim[i], rim[i + 1])
            # a rim beyond the semi aperture of a sphere (conic) counts as
            # missing edge thickness, so that the penalty has a gradient:
            r_max = min(_max_radius(S[i]), _max_radius(S[i + 1]))
            r2 = np.array([min(r, 0.999*r_max)**2])
            edge = t + system.sigma[i + 1]*(S[i + 1].sag(r2)[0] - S[i].sag(r2)[0])
            edge -= max(0.0, r - 0.999*r_max)
            if glass:
                out += [min_center - t, min_edge - edge]
            else:
                out += [min_air - t, min_air - edge]
        out = np.nan_to_num(np.array(out), nan=10*min_edge)

        return np.maximum(0.0, out)/tolerance

    return _paraxial_linearize(operand)
