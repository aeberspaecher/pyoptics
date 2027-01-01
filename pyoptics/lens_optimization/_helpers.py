"""Pupil rings, chief rays, caches and least squares shared by the other files.
"""

import numpy as np

from ..raytrace import Rays


FAILED = 1e3  # residual of a failed ray (in units of the tolerance)


def _pupil_rings(rings, spokes):
    """Normalized pupil points on the half pupil x >= 0 (meridional
    symmetry): `spokes` points per unit radius on each ring."""

    px, py = [], []
    for r in rings:
        n = max(3, int(round(spokes*r)))
        a = np.linspace(0, np.pi, n)
        px += list(r*np.sin(a))
        py += list(r*np.cos(a))

    return np.array(px), np.array(py)


def _trace(system, fields, px, py):
    """Image plane points and directions of the rays (px, py) at each field
    (the chief ray first), in one trace, cached on the system for the
    operands of one evaluation. Returns a list with (I, D) per field."""

    cache = system.__dict__.setdefault("_operand_cache", {})
    keys = [(float(f), px.tobytes(), py.tobytes()) for f in fields]
    missing = [(f, k) for f, k in zip(fields, keys) if k not in cache]
    if missing:
        px1, py1 = np.concatenate([[0.0], px]), np.concatenate([[0.0], py])
        rays = system._rays_fields([f for f, _ in missing], px1, py1)
        joined = Rays(np.concatenate([np.reshape(r.points, (-1, 3)) for r in rays]),
                      np.concatenate([np.reshape(r.directions, (-1, 3)) for r in rays]),
                      np.concatenate([np.reshape(r.opl, -1) for r in rays]))
        I, D = system._image_hits(system.trace(joined, clip=False))
        for j, (_, k) in enumerate(missing):
            sl = slice(j*len(px1), (j + 1)*len(px1))
            cache[k] = (I[sl], D[sl])

    return [cache[k] for k in keys]


def _chief(system, field):
    """Image plane point and direction of the chief ray at field (reusing a
    cached trace of the field if there is one)."""

    for key, value in system.__dict__.get("_operand_cache", {}).items():
        if key[0] == float(field):
            return value[0][0], value[1][0]
    I, D = _trace(system, [field], np.zeros(0), np.zeros(0))[0]

    return I[0], D[0]


def _aimed_chief(system, fields):
    """Object space directions, image plane points and directions of the
    real chief rays at the (y) fields, aimed at the centre of the stop
    (whatever the system's ray_aiming), cached for the operands of one
    evaluation. Finite objects: Newton's method on the object space slope,
    all fields in one trace per step."""

    cache = system.__dict__.setdefault("_operand_cache", {})
    key = ("aimed",) + tuple(float(f) for f in fields)
    if key in cache:
        return cache[key]
    if system.infinite_object:
        rays = system._rays_fields(list(fields), 0.0, 0.0, aim=True)
        d0 = np.concatenate([np.reshape(r.directions, (-1, 3)) for r in rays])
        rays = Rays(np.concatenate([np.reshape(r.points, (-1, 3)) for r in rays]), d0,
                    np.concatenate([np.reshape(r.opl, -1) for r in rays]))
    else:
        f = np.asarray(fields, float)
        n = len(f)
        O = np.stack([np.zeros(n), f, np.full(n, -system.object_distance)], axis=-1)

        def launch(b):
            d = np.stack([np.zeros(len(b)), b, np.ones(len(b))], axis=-1)

            return Rays(np.tile(O, (len(b)//n, 1)), d/np.linalg.norm(d, axis=1)[:, None],
                        np.zeros(len(b)))

        o, R = system.frames()[0][system.stop_index]
        b = system._object_slopes()[1]*f
        eps = 1e-7
        for _ in range(4):
            bundle = system.trace(launch(np.concatenate([b, b + eps])), clip=False,
                                  last=system.stop_index)
            y = ((bundle.points[-1] - o) @ R)[:, 1]
            with np.errstate(invalid="ignore", divide="ignore"):
                step = y[:n]*eps/(y[n:] - y[:n])
            b = b - np.where(np.isfinite(step), step, 0.0)
            if np.all(np.abs(step) < 1e-12):
                break
        rays = launch(b)
        d0 = rays.directions
    I, D = system._image_hits(system.trace(rays, clip=False))
    cache[key] = (d0, I, D)

    return cache[key]


def _fields(system, fields):
    return [f*system.max_field for f in fields]


def _paraxial(system):
    """`System.paraxial()` at the maximum field, cached for the operands and
    constraints of one evaluation (dozens of clearances read it)."""

    cache = system.__dict__.setdefault("_operand_cache", {})
    if "paraxial" not in cache:
        cache["paraxial"] = system.paraxial()

    return cache["paraxial"]


def _paraxial_linearize(operand):
    """Give an operand that traces no real rays (paraxial data, Seidel
    sums, thicknesses and sags) operand.linearize(lin): central differences
    with the small steps of the linearization, on the systems that it has
    built anyway (`ray_derivatives.Linearization.derivative()`)."""

    operand.linearize = lambda lin: _small_differences(operand, lin)

    return operand


def _small_differences(f, lin):
    """Residuals f(system) and their central differences on the systems of
    the linearization (small steps: for functions without real rays)."""

    r = np.atleast_1d(np.asarray(f(lin.system), float))

    return r, lin.derivative(f).reshape(lin.n_parameters, len(r)).T


def _linearized_chief(lin, fields, aim):
    """RayDerivatives of the chief rays at the (absolute) fields: the
    system's chief rays, or with aim the real chief rays through the centre
    of the stop (as `_aimed_chief()`)."""

    return lin.trace_fields(fields, 0.0, 0.0, aim=True if aim else None)


def _slope(D, dD):
    """y/z slopes of directions D (N, 3) and their derivatives (V, N)."""

    return D[:, 1]/D[:, 2], (dD[:, :, 1]*D[:, 2] - D[:, 1]*dD[:, :, 2])/D[:, 2]**2


def _max_radius(surface):
    """Largest radius at which the conic of a surface has a sag."""

    c, K = surface.c, surface.conic
    if c == 0 or 1 + K <= 0:
        return np.inf

    return 1/(abs(c)*np.sqrt(1 + K))


# ---------------------------------------------------------------------------
# Damped least squares with variables, solves and constraints
# ---------------------------------------------------------------------------
#
# The optimizer below works in the way of the classical lens design programs
# (Spencer 1963, Wynne and Wormell 1963, Kidger 2001): a list of variables
# (curvatures, thicknesses, conics, aspheric terms, model glasses), a merit
# function that is the sum of squares of weighted operands (targets), solves
# that hold first order properties exactly after every change, and
# constraints that are kept by Lagrange multipliers instead of entering the
# merit function. Every iteration builds the Jacobian of operands and
# constraints by finite differences: the change of the system for each
# variable is the same as for a tolerance sensitivity (`System.
# with_radius_change()`, `with_axial_shift()`, `with_index_change()` for
# the curvatures, air spaces and glasses), and the columns of the Jacobian
# are the sensitivities of the operands. The step is the damped least
# squares (Levenberg-Marquardt) step with Marquardt's scaling,
#
#     (J^T J + lambda D) dx = -J^T r,   D = diag(J^T J),
#
# extended to the linearized active constraints A dx = b by Lagrange
# multipliers mu (Spencer 1963), i.e. the KKT system
#
#     [J^T J + lambda D   A^T] [dx]   [-J^T r]
#     [A                  0  ] [mu] = [  b   ],
#
# solved in the null space of A (the KKT matrix itself is badly conditioned
# when the operands have small tolerances). J^T J is never formed: the step
# is the least squares solution of the stacked system
#
#     [sqrt(lambda D)]        [ 0]
#     [J             ] dx  =  [-r],
#
# as in MINPACK (Moré 1978), whose condition number is that of J and not its
# square (the damping rows on top, which keeps the step accurate for a large
# lambda). The columns are first scaled by powers of two to norms near 1
# (LAPACK's dgeequb), which is exact.
# A step that lowers the merit function (plus a penalty on the constraint
# violation) is taken and lambda shrinks, else lambda grows and the step is
# solved again (Nielsen's damping update).

def _pow2_scales(norms):
    """Powers of two 2**-e with norms = m 2**e, 0.5 <= m < 1 (as LAPACK's
    dgeequb): scaling by them is exact. Zero or non-finite norms get 1."""

    norms = np.asarray(norms, float)
    e = np.frexp(np.where(np.isfinite(norms) & (norms > 0), norms, 1.0))[1]

    return np.ldexp(1.0, -np.clip(e, -1000, 1000))


def _lstsq(M, rhs):
    """Least squares solution (SVD, minimum norm if M is rank deficient)."""

    return np.linalg.lstsq(M, rhs, rcond=None)[0]


def _uncached(system):
    """Copy of a system (or of a `MultiConfiguration`) without the operand
    cache."""

    other = system.copy()
    _drop_cache(other)

    return other


def _at_wavelength(system, wavelength):
    """The system at another wavelength (cached on the system for the
    operands of one evaluation)."""

    if wavelength is None or wavelength == system.wavelength:
        return system
    cache = system.__dict__.setdefault("_operand_cache", {})
    key = ("wavelength", float(wavelength))
    if key not in cache:
        other = system.copy()
        other.__dict__.pop("_operand_cache", None)
        other.wavelength = wavelength
        cache[key] = other

    return cache[key]


def _length_scale(system):
    S = system.surfaces
    size = np.sum(np.abs([s.thickness for s in S]))
    rims = [s.semi_diameter for s in S if s.semi_diameter is not None]

    return max(size, 2*max(rims, default=0.0), 1e-9)


# --- more operands -----------------------------------------------------------

def _rays_at(system, fields, wavelengths, px, py):
    """(wavelength, field, I, D) of rays (chief ray first) at each
    combination."""

    out = []
    for w in ([None] if wavelengths is None else wavelengths):
        s = _at_wavelength(system, w)
        for f, (I, D) in zip(fields, _trace(s, _fields(s, fields), px, py)):
            out.append((w, f, I, D))

    return out


def _clean(e):
    return np.nan_to_num(e, nan=FAILED, posinf=FAILED, neginf=FAILED)


def _linearized_rays_at(lin, fields, wavelengths, px, py):
    """`_rays_at()` with derivatives: (wavelength, field, I, dI) of the rays
    (chief ray first) at each combination, dI of shape (V, rays, 3), from
    one differential trace per wavelength."""

    px1, py1 = np.concatenate([[0.0], px]), np.concatenate([[0.0], py])
    K = len(px1)
    out = []
    for w in ([None] if wavelengths is None else wavelengths):
        lw = lin if w is None else lin.mapped(lambda s, w=w: _at_wavelength(s, w))
        rd = lw.trace_fields(_fields(lw.system, fields), px1, py1)
        for j, f in enumerate(fields):
            sl = slice(j*K, (j + 1)*K)
            out.append((w, f, rd.I[sl], rd.dI[:, sl]))

    return out


def _chief_bundle(bundle):
    from ..raytrace import RayBundle

    return RayBundle(bundle.points[:, :1], bundle.directions[:, :1], bundle.opl[:, :1],
                     bundle.valid[:1], bundle.n)


# ---------------------------------------------------------------------------
# Several configurations of one lens
# ---------------------------------------------------------------------------
#
# A zoom lens is one prescription at several positions of its groups; a
# camera lens focuses from infinity to a close object; a lens may have to
# work in two wavelength bands with a refocus in between, or at several
# temperatures. Classical programs call these configurations (Zemax's
# multi-configuration editor, the "zoom positions" of CODE V): one merit
# function over copies of the system that share most variables and differ
# in a few overrides (the air spaces of the moving groups, the object
# distance, the wavelengths, the aperture). `MultiConfiguration` holds the
# copies; `DampedLeastSquares` accepts it in place of a system. Plain
# variables then act on every configuration at once (`Shared`), plain
# operands, solves and constraints are evaluated in every configuration and
# concatenated (`in_configs()`); `ConfigVariable` and `per_configuration()`
# vary a parameter in one configuration only (a zoom spacing), and
# `in_configs(function, configs)` restricts an operand, a solve or a
# constraint to some of them.

def _drop_cache(system):
    """Forget the cached traces of a system (or of every configuration)."""

    system.__dict__.pop("_operand_cache", None)
    for s in getattr(system, "configs", ()):
        s.__dict__.pop("_operand_cache", None)
