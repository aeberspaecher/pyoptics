"""Solves: parameters set by a condition, and pickups.
"""

import numpy as np

from ._constraints import edge_thickness
from ._helpers import _drop_cache
from ._variables import Curvature, Thickness


# --- solves ----------------------------------------------------------------

def solve_paraxial_focus(offset=0.0, surface=None):
    """Solve: image plane in the paraxial focus (marginal ray height zero),
    plus offset (a defocus).

    Parameters
    ----------
    offset : number, optional
        Defocus.
    surface : int, optional
        Thickness that is solved. Default: the last one (the image
        distance). Another surface (e.g. the air space in front of a cover
        glass or a window, with the image distance behind it fixed) moves
        everything behind it, so that the focus lands on the fixed image
        plane; it has to be followed by plane parallel plates only.

    Returns
    -------
    callable
    """

    def solve(system):
        S = system.surfaces
        if surface is None:
            S[-1].thickness = 0.0
            S[-1].thickness = system.paraxial().image_distance + offset
            return
        for _ in range(2):
            S[surface].thickness += (system.paraxial().image_distance + offset
                                     - S[-1].thickness)*system.sigma[surface + 1]*system.sigma[-1]

    return solve


def solve_entrance_pupil(radius):
    """Solve: semi diameter of the stop for a paraxial entrance pupil of
    the given radius (object at infinity), i.e. a fixed F-number while the
    lenses in front of the stop change."""

    def solve(system):
        A = system._ep_matrix()[0]
        system.surfaces[system.stop_index].semi_diameter = abs(radius*A)

    return solve


def solve_length(length, surface=-1):
    """Solve: thickness behind `surface` (default: the image distance) for
    a given distance from the object (finite objects; else from the first
    vertex) to the image plane, as `LensOptimizer(length=...)`."""

    def solve(system):
        S = system.surfaces
        k = surface % len(S)
        others = sum(abs(s.thickness) for i, s in enumerate(S) if i != k)
        start = 0.0 if system.infinite_object else system.object_distance
        S[k].thickness = (length - start - others)*system.sigma[k + 1]

    return solve


def solve_object_na(na):
    """Solve: semi diameter of the stop for an object side NA ``n*|u|`` of
    the paraxial marginal ray (finite objects), as
    `LensOptimizer(object_na=...)`."""

    def solve(system):
        u = na/system.n_object
        ys, _ = system._paraxial_trace(u*system.object_distance, u)
        system.surfaces[system.stop_index].semi_diameter = abs(ys[system.stop_index])

    return solve


def real_na(system, field, spokes=64):
    """Real image side NA at a field point: ``n'*sin`` of the angle between
    the rim rays and the chief ray at the image, averaged over the rim of
    the pupil.

    Off-axis and freeform systems have pupil aberrations, so this differs
    from the paraxial NA (notebook 843, six-mirror EUV projector: about 5 %
    lower); the stop rim is reached with ray aiming (`System.ray_aiming`).

    Parameters
    ----------
    system : raytrace.System
    field : number or pair
        Field point, as `System.rays()`.
    spokes : int, optional
        Rays on the rim.

    Returns
    -------
    float
    """

    phi = 2*np.pi*np.arange(spokes)/spokes
    px = np.concatenate([[0.0], np.cos(phi)])
    py = np.concatenate([[0.0], np.sin(phi)])
    D = system._image_hits(system.trace(system.rays(field, px, py), clip=False))[1]
    s = np.linalg.norm(np.cross(D[1:], D[0]), axis=1)

    return float(abs(system.n[-1])*np.mean(s[np.isfinite(s)]))


def solve_real_na(na, field, spokes=32, iterations=8, tol=1e-7):
    """Solve: semi diameter of the stop for a real image side NA (see
    `real_na()`) at a field point, by secant steps from the current semi
    diameter.

    Every call traces a few rim fans, so inside an optimizer (which calls
    the solves at every evaluation, and with ``jac="analytic"`` once more
    per variable) it costs much more than `solve_object_na()`. The cheap
    way is to use the paraxial solve and to re-calibrate its target from
    time to time with `paraxial_na_for_real_na()`.

    Parameters
    ----------
    na : float
        Target real NA.
    field : number or pair
        Field point.
    spokes : int, optional
        Rays on the rim.
    iterations : int, optional
        Largest number of secant steps.
    tol : float, optional
        Tolerance of the NA.

    Returns
    -------
    callable
    """

    def solve(system):
        stop = system.surfaces[system.stop_index]
        r0 = stop.semi_diameter
        f0 = real_na(system, field, spokes) - na
        # first step: NA proportional to the stop size
        r1 = r0*na/(f0 + na)
        for _ in range(iterations):
            stop.semi_diameter = r1
            f1 = real_na(system, field, spokes) - na
            if not np.isfinite(f1):
                stop.semi_diameter = r0
                return
            if abs(f1) < tol or f1 == f0:
                return
            r0, f0, r1 = r1, f1, r1 - f1*(r1 - r0)/(f1 - f0)

    return solve


def object_na(system):
    """Paraxial object side NA ``n*|u|`` of the marginal ray to the rim of
    the stop (finite objects; the quantity `solve_object_na()` sets)."""

    ys, _ = system._paraxial_trace(system.object_distance, 1.0)

    return system.n_object*system.surfaces[system.stop_index].semi_diameter/abs(ys[system.stop_index])


def paraxial_na_for_real_na(system, na, field, spokes=32):
    """Object side paraxial NA (the target of `solve_object_na()`) that
    gives a real image side NA `na` at a field point for the system as it
    is now. Re-calibrated from time to time, it lets an optimizer use the
    cheap paraxial solve while the real NA follows the target.

    Parameters
    ----------
    system : raytrace.System
        Left unchanged.
    na : float
        Target real image side NA.
    field : number or pair
        Field point.
    spokes : int, optional
        Rays on the rim.

    Returns
    -------
    float
    """

    s = system.copy()
    solve_real_na(na, field, spokes)(s)

    return object_na(s)


def solve_curvature_for_efl(surface, efl):
    """Solve: curvature of a surface for the given effective focal length
    (the angle solve of the last surface in classical programs). The power
    of the system is linear in the curvature of one surface, so two
    paraxial traces give the exact solution."""

    def solve(system):
        S = system.surfaces[surface]
        p = []
        for c in (0.0, 1e-3):
            S.R = 1/c if c else np.inf
            p.append(system.power())
        target = system.n[-1]/efl
        c = 1e-3*(target - p[0])/(p[1] - p[0])
        S.R = 1/c if c != 0 else np.inf

    return solve


# --- solves by rule, as in Zemax and CODE V ------------------------------------
#
# A solve sets one parameter of the lens from a rule each time the variables
# change: the image distance from the paraxial focus, the last curvature from
# the F-number, a curvature from the value of another one (a pickup). It is
# exact at every step (not only at convergence like an operand or a
# constraint), takes one parameter out of the variables, and keeps a
# requirement out of the merit function. `solve_for()` holds any quantity
# (a function system -> number) at a target by changing one `Variable`; the
# named solves below are the classical ones written with it. Solves are
# applied in the order of their list, so a solve that depends on the result
# of another (the focus on the last curvature) comes after it.

def _paraxial_ray_trace(system, ray, field=None):
    """Heights at the vertices and slopes behind the surfaces of the
    paraxial marginal or chief ray (at full aperture; the chief ray at
    `field`, default the maximum field)."""

    if ray not in ("marginal", "chief"):
        raise ValueError("ray is 'marginal' or 'chief'.")
    marginal, chief = system._paraxial_rays(field)

    return system._paraxial_trace(*(marginal if ray == "marginal" else chief))


def ray_height(ray, surface, field=None):
    """Function system -> height of the paraxial marginal or chief ray at
    the vertex of a surface (``surface = len(system.surfaces)``, or -1:
    the image plane).

    Parameters
    ----------
    ray : {"marginal", "chief"}
        The marginal ray at full aperture, or the chief ray at `field`.
    surface : int
    field : number, optional
        Field of the chief ray (default: the maximum field).

    Returns
    -------
    callable
    """

    def f(system):
        S = system.surfaces
        k = len(S) if surface == -1 else surface
        ys, us = _paraxial_ray_trace(system, ray, field)
        if k == 0:
            return float(ys[0])
        return float(ys[k - 1] + us[k - 1]*S[k - 1].thickness)
    f.__name__ = "{}_y{}".format(ray, surface)

    return f


def ray_slope(ray, surface, field=None):
    """Function system -> slope of the paraxial marginal or chief ray
    behind a surface (true slope dy/dz along z as `raytrace` reports it, so
    it changes sign at a mirror with the direction of travel).

    Parameters
    ----------
    ray : {"marginal", "chief"}
    surface : int
    field : number, optional
        Field of the chief ray (default: the maximum field).

    Returns
    -------
    callable
    """

    def f(system):
        return float(_paraxial_ray_trace(system, ray, field)[1][surface])
    f.__name__ = "{}_u{}".format(ray, surface)

    return f


def solve_for(quantity, target, variable, then=(), iterations=20):
    """Solve: change one variable so that a quantity takes a target value.

    Secant steps from the current value of the variable; a quantity that is
    linear in the variable (a ray height in a thickness, a ray slope in the
    curvature of the surface it leaves, as long as the variable does not
    move the paraxial rays in front of it) is solved in one step. If the
    secant steps fail (a ray that cannot be traced, no change of the
    quantity) the variable keeps its best value.

    Parameters
    ----------
    quantity : callable
        Function system -> number (or an array of one number), e.g.
        `ray_height()`, `ray_slope()`, `paraxial_value()`,
        `edge_thickness()`.
    target : number or callable
        Target value, or a function system -> target (evaluated anew at
        every step, for a target that depends on the system).
    variable : Variable
        Parameter that is solved (`Curvature`, `Thickness`, `Conic`, ...).
        It must not be a variable of the optimizer as well.
    then : sequence of callables, optional
        Solves that depend on the variable (a `pickup()` of it, e.g. the
        mirrored curvature of a symmetric lens), applied after every
        secant step so that the quantity sees them, and once more at the
        end.
    iterations : int, optional
        Largest number of secant steps.

    Returns
    -------
    callable
        The solve, a function system -> None that changes the system in
        place.
    """

    def residual(system):
        for f in then:
            f(system)
        _drop_cache(system)
        q = np.ravel(quantity(system))
        if q.size != 1:
            raise ValueError("solve_for() needs a quantity with one value, not {}.".format(q.size))
        t = target(system) if callable(target) else target
        with np.errstate(invalid="ignore"):
            return float(q[0] - t)

    def solve(system):
        x0 = variable.get(system)
        try:
            f0 = residual(system)
        except (ValueError, ZeroDivisionError, FloatingPointError, NotImplementedError):
            return
        if not np.isfinite(f0) or f0 == 0:
            return
        scale = variable.typical(system)
        best = (abs(f0), x0)
        x1 = x0 + 1e-2*scale
        for _ in range(iterations):
            variable.set(system, x1)
            try:
                f1 = residual(system)
            except (ValueError, ZeroDivisionError, FloatingPointError):
                f1 = np.nan
            if not np.isfinite(f1):
                break
            if abs(f1) < best[0]:
                best = (abs(f1), x1)
            if f1 == 0 or f1 == f0 or abs(x1 - x0) <= 1e-14*(abs(x1) + scale):
                break
            x0, f0, x1 = x1, f1, x1 - f1*(x1 - x0)/(f1 - f0)
        variable.set(system, best[1])
        for f in then:
            f(system)
        _drop_cache(system)
    solve.__name__ = "solve_{}".format(getattr(variable, "name", "variable"))

    return solve


def solve_marginal_height(surface, height=0.0):
    """Solve: thickness behind a surface such that the paraxial marginal
    ray has the given height on the next surface (Zemax "marginal ray
    height", CODE V "PIM" for the image distance with height 0). Height 0
    on the image plane is `solve_paraxial_focus()`; on another surface it
    puts that surface into a paraxial image (a field lens or reticle in an
    intermediate image, a field stop)."""

    return solve_for(ray_height("marginal", surface + 1), height, Thickness(surface))


def solve_chief_height(surface, height=0.0, field=None):
    """Solve: thickness behind a surface such that the paraxial chief ray
    has the given height (at `field`, default the maximum field) on the
    next surface (Zemax "chief ray height"). Height 0 puts the next surface
    into an image of the stop, a pupil (a Lyot stop, a scan mirror, the
    stop of a relay)."""

    return solve_for(ray_height("chief", surface + 1, field), height, Thickness(surface))


def solve_marginal_angle(surface, angle):
    """Solve: curvature of a surface such that the paraxial marginal ray
    leaves it with the given slope (Zemax "marginal ray angle", the
    "angle solve" of Kingslake). On the last surface of a lens for a
    distant object with a fixed entrance pupil this fixes the focal length:
    ``u' = -y_1/f'``; see `solve_f_number()` and
    `solve_curvature_for_efl()`. Slopes as `ray_slope()`."""

    return solve_for(ray_slope("marginal", surface), angle, Curvature(surface))


def solve_chief_angle(surface, angle=0.0, field=None):
    """Solve: curvature of a surface such that the paraxial chief ray (at
    `field`, default the maximum field) leaves it with the given slope
    (Zemax "chief ray angle"). Slope 0 on the last powered surface makes
    the image side telecentric (the exit pupil at infinity)."""

    return solve_for(ray_slope("chief", surface, field), angle, Curvature(surface))


def solve_f_number(surface, f_number):
    """Solve: curvature of a surface such that the paraxial marginal ray
    leaves it with the slope ``-1/(2 F)`` (towards the axis, in the
    direction of travel), Zemax's "F number" solve. On the last surface
    this is the paraxial working F-number in image space of index 1 (for a
    distant object the F-number efl/EPD, so with a fixed entrance pupil it
    also fixes the focal length)."""

    k = surface

    def target(system):
        return -system.sigma[k + 1]/(2*f_number)

    return solve_for(ray_slope("marginal", k), target, Curvature(k))


def solve_aplanatic(surface):
    """Solve: curvature of a surface such that it is aplanatic for the
    paraxial marginal ray, ``u'/n' = u/n`` (Zemax "aplanatic"). The surface
    then adds no spherical aberration, coma or astigmatism (its Seidel sums
    S_I, S_II and S_III vanish, see `raytrace.System.seidel()`), as the
    front surfaces of the meniscus lenses behind an oil immersion
    objective's hemisphere (Amici)."""

    k = surface

    def target(system):
        ys, us = _paraxial_ray_trace(system, "marginal")
        n_s = system.n*system.sigma
        u_in = system._paraxial_rays()[0][1] if k == 0 else us[k - 1]
        return u_in*n_s[k + 1]/n_s[k]

    return solve_for(ray_slope("marginal", k), target, Curvature(k))


def solve_concentric(surface, centre):
    """Solve: radius of a surface such that its centre of curvature lies on
    the vertex of another surface (Zemax "concentric with surface"; ``centre
    = len(system.surfaces)`` or -1: the image plane). A surface concentric
    with the stop adds no coma, astigmatism or distortion (its chief ray
    passes through the centre of curvature), as the meniscus of a Bouwers
    or Maksutov camera and the mirrors of a Schmidt camera."""

    def solve(system):
        S = system.surfaces
        z = np.concatenate([system.vertex_z, [system.vertex_z[-1] + S[-1].thickness]])
        k = len(S) if centre == -1 else centre
        R = z[k] - z[surface]
        S[surface].R = R if R != 0 else np.inf
        _drop_cache(system)
    solve.__name__ = "solve_concentric{}".format(surface)

    return solve


def solve_edge_thickness(surface, edge, height=None, margin=1.05):
    """Solve: thickness behind a surface (a centre thickness) for a given
    edge thickness at `height` (default: the paraxial rim of the beam, see
    `edge_thickness()`), Zemax "edge thickness"."""

    return solve_for(edge_thickness(surface, height, margin), edge, Thickness(surface))


def solve_position(surface, reference, distance):
    """Solve: thickness behind a surface such that the next surface stays
    at a given axial distance from the vertex of the surface `reference`
    in front of it (Zemax "position"): a group or the image plane that
    stays in place while the spaces in front of it change, e.g. the
    compensating space of a zoom lens."""

    if reference > surface:
        raise ValueError("The reference surface lies in front of the solved thickness.")

    def solve(system):
        S = system.surfaces
        S[surface].thickness = distance - sum(S[i].thickness for i in range(reference, surface))
        _drop_cache(system)
    solve.__name__ = "solve_position{}".format(surface)

    return solve


def pickup(target, source, scale=1.0, offset=0.0):
    """Pickup: set a parameter to a multiple of another one plus an
    offset, ``target = scale*source + offset`` (Zemax and CODE V pickups).
    `target` and `source` are `Variable` objects of the same kind or not:
    ``pickup(Curvature(5), Curvature(0), -1)`` makes the last lens of a
    symmetric system the mirror image of the first,
    ``pickup(Thickness(5), Thickness(1))`` repeats a thickness,
    ``pickup(GlassIndex(4), GlassIndex(0))`` a model glass (and
    `GlassAbbe` its dispersion). The source may be a variable of the
    optimizer, the target not.

    Returns
    -------
    callable
        The solve.
    """

    def solve(system):
        target.set(system, scale*source.get(system) + offset)
        _drop_cache(system)
    solve.__name__ = "pickup_{}_{}".format(getattr(target, "name", "t"),
                                           getattr(source, "name", "s"))

    return solve
