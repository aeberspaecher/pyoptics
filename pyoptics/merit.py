"""Composable merit function operands for lens optimization.

The optimizers of `lens_optimization` take two kinds of functions of a
`raytrace.System`: operands, which return residuals already divided by
their tolerance, and the functions of a `lens_optimization.Constraint`,
which return raw values in physical units. Many quantities are wanted in
both roles: the chromatic focal shift is a target in one design and an
equality constraint in the next; a chief ray angle is a soft limit of a
phone lens and a telecentricity target of a lithography lens.

This module holds such quantities once, as `Quantity` objects: a callable
system -> array of values (in the length unit of the system, radians or
degrees as the name says), with the analytic or paraxial Jacobian of the
values where there is one (a ``linearize(lin)`` method, as the operands of
`lens_optimization`, for ``DampedLeastSquares(jac="analytic")``). A
quantity becomes

- an operand: ``q.target(value, tolerance)`` (residuals
  ``(q - value)/tolerance``),
- a constraint: ``q.between(lower, upper)``, ``q.at_least(lower)``,
  ``q.at_most(upper)``, ``q.equal(value)`` (`lens_optimization.Constraint`
  objects, held by Lagrange multipliers or used as penalty operands),

and quantities compose with arithmetic (``q1 - q2``, ``2*q``, ``q/q2``,
``abs(q)``), selection (``q[1:]``) and reductions (``q.max()``,
``q.min()``, ``q.sum()``, ``q.mean()``, ``q.rms()``); the Jacobians compose
along. For example the length from the object to the image is
``object_distance() + total_length()``, and the secondary spectrum of an
achromat ``focal_shift(d, F)``.

Quantities (fields are fractions of the maximum field of the system):

- First order: `paraxial()` (any attribute of `raytrace.Paraxial`),
  `efl()`, `real_na()`.
- Lengths and thicknesses: `total_length()`, `object_distance()`,
  `vertex_z()`, `center_thickness()`, `edge_thickness()` (at the paraxial
  rim of the beam), `min_thickness()` (sampled from the axis to the rim:
  the thin zones of strongly aspheric elements), `stop_air_space()` (the
  air around the stop, room for an iris); `clear_apertures()` gives the
  real ray semi apertures for them.
- Real chief rays: `chief_ray_height()`, `chief_ray_slope()` (image space
  telecentricity), `object_chief_ray_slope()` (object space
  telecentricity), `chief_ray_angle()` (the CRA on a sensor, degrees),
  `distortion()` (relative, against a projection law or the
  magnification).
- Colour: `focal_shift()` (chromatic focal shift from exact paraxial
  traces), `lateral_colour()` (real chief ray heights at two
  wavelengths), `chromatic()` (primary axial and lateral colour from the
  chromatic Seidel sums).
- Rays at the surfaces and on the axis: `paraxial_ray()` (marginal and
  chief ray heights and slopes), `angle_of_incidence()` (the steepest
  real ray on each surface), `longitudinal_aberration()` (and with two
  wavelengths the spherochromatism), `sine_condition_offence()` (OSC).
- Real rays on any surface: `real_ray()` (coordinates, ray height,
  direction cosines, angle with the axis, angle of incidence).
- Manufacturability of aspheres: `asphere_departure()` and
  `asphere_slope()` (departure from the best-fit sphere and its slope),
  `surface_slope()`, `diameter_to_thickness()`.
- Tolerance sensitivity: `tolerance_sensitivity()` and `as_built()` (the
  expected performance of the built lens from the tolerances of
  `tolerancing`, with compensators), to desensitize a design.
- Aberration sums: `seidel()`, `third_order()` (Petzval sum, field
  curvatures).
- Surface coefficients: `coefficient_norm()` (the high order content of an
  asphere, to cap it).

The image quality operands of `lens_optimization` are residuals over many
rays rather than quantities with targets; they are available here under
their names (`ray_errors()`, `polychromatic_ray_errors()`, `spot_rms()`,
`wavefront()`, `clearances()`), and `stack()` joins operands into one.

Solves (`lens_optimization.solve_*`) hold a quantity at a value by
changing one parameter after every step; any quantity with one value is a
function system -> number for them.

Notebook 410 (lens optimization) introduces the module in its section
"Merit function operands"; notebooks 117 (ultrashort pulses), 407 (glass
catalogues), 406 (Delano diagrams), 413 (Monte Carlo tolerancing), 422
(hybrid diffractive lenses), 437 (phone camera lens with Forbes Q
polynomials), 436 (fisheye lenses), 439 (SMS microscope objective), 602
(radiometry of images) and 843 (six-mirror EUV projector) use it.
"""

import numbers

import numpy as np

from . import lens_optimization as lo

__all__ = ["Quantity", "constant", "paraxial", "efl", "real_na", "total_length",
           "object_distance", "vertex_z", "center_thickness", "edge_thickness",
           "min_thickness", "stop_air_space", "clear_apertures", "chief_ray_height",
           "chief_ray_slope", "object_chief_ray_slope", "chief_ray_angle", "distortion",
           "focal_shift", "lateral_colour", "chromatic", "paraxial_ray", "angle_of_incidence",
           "longitudinal_aberration", "sine_condition_offence", "third_order", "real_ray",
           "asphere_departure", "asphere_slope", "surface_slope", "diameter_to_thickness",
           "tolerance_sensitivity", "as_built", "seidel",
           "coefficient_norm",
           "stack", "ray_errors", "polychromatic_ray_errors", "spot_rms", "wavefront",
           "clearances"]

# the residual operands of lens_optimization, under their names
ray_errors = lo.ray_errors
polychromatic_ray_errors = lo.polychromatic_ray_errors
spot_rms = lo.spot_rms
wavefront = lo.wavefront
clearances = lo.clearances


def _clean(r, J):
    from .ray_derivatives import clean

    return clean(r, J)


class Quantity:
    """A function system -> values (an array), to target or to constrain.

    Parameters
    ----------
    function : callable
        function(system) returns a number or an array.
    linearize : callable, optional
        linearize(lin) returns the values and their (values, parameters)
        Jacobian for a `ray_derivatives.Linearization` lin.
    name : str, optional
        Name in reports and constraints.
    paraxial : bool, optional
        The function traces no real rays (paraxial data, thicknesses,
        sags): without `linearize` it is differentiated by central
        differences on the systems that the linearization builds anyway.

    Notes
    -----
    A quantity without a Jacobian has no ``linearize`` attribute; the
    optimizers then take forward differences of complete evaluations.
    """

    def __init__(self, function, linearize=None, name=None, paraxial=False):
        self.function = function
        self.name = name or getattr(function, "__name__", "quantity")
        self.paraxial = paraxial
        if linearize is not None:
            self.linearize = linearize
        elif paraxial:
            self.linearize = lambda lin: lo._small_differences(self, lin)

    @property
    def __name__(self):
        return self.name

    def __call__(self, system):
        with np.errstate(all="ignore"):
            return np.atleast_1d(np.asarray(self.function(system), float))

    def __repr__(self):
        return "Quantity({})".format(self.name)

    def named(self, name):
        """The same quantity under another name."""

        return Quantity(self.function, getattr(self, "linearize", None), name, self.paraxial)

    # --- operands and constraints -----------------------------------------
    def target(self, value=0.0, tolerance=1.0, name=None):
        """Operand: residuals (values - value)/tolerance.

        Parameters
        ----------
        value : number or array, optional
            Target.
        tolerance : number or array, optional
            Deviation that counts as a residual of 1.
        name : str, optional

        Returns
        -------
        operand : callable
            operand(system) returns the residuals (failed rays give
            `lens_optimization.FAILED`); operand.linearize(lin) also their
            Jacobian if the quantity has one; operand.quantity is the
            quantity.
        """

        q = self

        def operand(system):
            r = (q(system) - value)/tolerance
            return np.nan_to_num(r, nan=lo.FAILED, posinf=lo.FAILED, neginf=-lo.FAILED)

        if hasattr(q, "linearize"):
            def linearize(lin):
                v, J = q.linearize(lin)
                v = np.atleast_1d(np.asarray(v, float))
                J = np.reshape(J, (len(v), -1))
                tol = np.atleast_1d(np.asarray(tolerance, float))
                return _clean((v - value)/tol, J/tol[:, None] if len(tol) > 1 else J/tol[0])

            operand.linearize = linearize
        operand.__name__ = name or q.name
        operand.quantity = q

        return operand

    def between(self, lower=None, upper=None, tolerance=1e-3, name=None):
        """`lens_optimization.Constraint` lower <= values <= upper.

        Parameters
        ----------
        lower, upper : number, optional
            Bounds (None: open).
        tolerance : number, optional
            Violation that counts as 1 as a penalty.
        name : str, optional

        Returns
        -------
        lens_optimization.Constraint
        """

        return lo.Constraint(self, lower, upper, tolerance, name or self.name)

    def at_least(self, lower, tolerance=1e-3, name=None):
        """Constraint values >= lower (see `between()`).

        Parameters
        ----------
        lower, tolerance : number
        name : str, optional

        Returns
        -------
        lens_optimization.Constraint
        """

        return self.between(lower, None, tolerance, name)

    def at_most(self, upper, tolerance=1e-3, name=None):
        """Constraint values <= upper (see `between()`).

        Parameters
        ----------
        upper, tolerance : number
        name : str, optional

        Returns
        -------
        lens_optimization.Constraint
        """

        return self.between(None, upper, tolerance, name)

    def equal(self, value, tolerance=1e-3, name=None):
        """Constraint values == value (see `between()`).

        Parameters
        ----------
        value, tolerance : number
        name : str, optional

        Returns
        -------
        lens_optimization.Constraint
        """

        return self.between(value, value, tolerance, name)

    # --- composition ------------------------------------------------------
    def _binary(self, other, op, d_op, symbol, reverse=False):
        a, b = (_as_quantity(other), self) if reverse else (self, _as_quantity(other))
        name = "({} {} {})".format(a.name, symbol, b.name)

        def f(system):
            return op(a(system), b(system))

        linearize = None
        paraxial = a.paraxial and b.paraxial
        if not paraxial and hasattr(a, "linearize") and hasattr(b, "linearize"):
            def linearize(lin):
                va, Ja = _values_jacobian(a, lin)
                vb, Jb = _values_jacobian(b, lin)
                return d_op(va, Ja, vb, Jb)

        return Quantity(f, linearize, name, paraxial)

    def __add__(self, other):
        return self._binary(other, np.add, lambda va, Ja, vb, Jb: (va + vb, Ja + Jb), "+")

    def __radd__(self, other):
        return self._binary(other, np.add, lambda va, Ja, vb, Jb: (va + vb, Ja + Jb), "+", True)

    def __sub__(self, other):
        return self._binary(other, np.subtract, lambda va, Ja, vb, Jb: (va - vb, Ja - Jb), "-")

    def __rsub__(self, other):
        return self._binary(other, np.subtract, lambda va, Ja, vb, Jb: (va - vb, Ja - Jb), "-",
                            True)

    def __mul__(self, other):
        return self._binary(other, np.multiply, _d_mul, "*")

    def __rmul__(self, other):
        return self._binary(other, np.multiply, _d_mul, "*", True)

    def __truediv__(self, other):
        return self._binary(other, np.divide, _d_div, "/")

    def __rtruediv__(self, other):
        return self._binary(other, np.divide, _d_div, "/", True)

    def __neg__(self):
        return self._unary(np.negative, lambda v, J: (-v, -J), "-" + self.name)

    def __abs__(self):
        return self._unary(np.abs, lambda v, J: (np.abs(v), np.sign(v)[:, None]*J),
                           "|{}|".format(self.name))

    def __getitem__(self, index):
        def take(v):
            return np.atleast_1d(v[index])

        return self._unary(take, lambda v, J: (take(v), np.reshape(J[index], (-1, J.shape[1]))),
                           "{}[{}]".format(self.name, index))

    def _unary(self, op, d_op, name):
        q = self

        def f(system):
            return op(q(system))

        linearize = None
        if not q.paraxial and hasattr(q, "linearize"):
            def linearize(lin):
                return d_op(*_values_jacobian(q, lin))

        return Quantity(f, linearize, name, q.paraxial)

    def max(self):
        """The largest value (one value; its Jacobian is that of the
        largest entry).

        Returns
        -------
        Quantity
        """

        return self._unary(np.max, lambda v, J: (v[[np.argmax(v)]], J[[np.argmax(v)]]),
                           "max {}".format(self.name))

    def min(self):
        """The smallest value (one value).

        Returns
        -------
        Quantity
        """

        return self._unary(np.min, lambda v, J: (v[[np.argmin(v)]], J[[np.argmin(v)]]),
                           "min {}".format(self.name))

    def sum(self):
        """The sum of the values (one value).

        Returns
        -------
        Quantity
        """

        return self._unary(np.sum, lambda v, J: (np.sum(v, keepdims=True), J.sum(0, keepdims=True)),
                           "sum {}".format(self.name))

    def mean(self):
        """The mean of the values (one value).

        Returns
        -------
        Quantity
        """

        return self._unary(np.mean, lambda v, J: (np.mean(v, keepdims=True),
                                                  J.mean(0, keepdims=True)),
                           "mean {}".format(self.name))

    def rms(self):
        """The root mean square of the values (one value).

        Returns
        -------
        Quantity
        """

        def d_rms(v, J):
            r = np.sqrt(np.mean(v**2))
            return np.array([r]), ((v/(len(v)*r)) @ J)[None, :] if r > 0 else J[:1]*0.0

        return self._unary(lambda v: np.sqrt(np.mean(v**2)), d_rms, "rms {}".format(self.name))


def _values_jacobian(q, lin):
    v, J = q.linearize(lin)
    v = np.atleast_1d(np.asarray(v, float))

    return v, np.reshape(np.asarray(J, float), (len(v), -1))


def _d_mul(va, Ja, vb, Jb):
    return va*vb, Ja*vb[:, None] + va[:, None]*Jb


def _d_div(va, Ja, vb, Jb):
    return va/vb, Ja/vb[:, None] - (va/vb**2)[:, None]*Jb


def constant(value):
    """A quantity that does not depend on the system (zero Jacobian).

    Parameters
    ----------
    value : number or array

    Returns
    -------
    Quantity
    """

    v = np.atleast_1d(np.asarray(value, float))

    def linearize(lin):
        return v, np.zeros((len(v), lin.n_parameters))

    q = Quantity(lambda system: v, linearize, "{:g}".format(v[0]) if len(v) == 1 else "constant")
    q.paraxial = True

    return q


def _as_quantity(x):
    if isinstance(x, Quantity):
        return x
    if isinstance(x, numbers.Number) or isinstance(x, (np.ndarray, list, tuple)):
        return constant(x)
    raise TypeError("A Quantity or a number, not {!r}.".format(x))


def _surfaces(surfaces):
    return [surfaces] if isinstance(surfaces, numbers.Integral) else list(surfaces)


# --- first order ---------------------------------------------------------------

def paraxial(name, field=None):
    """Attribute `name` of `System.paraxial()` (efl, magnification, na,
    f_number, bfl, image_distance, ep_z, xp_z, ...).

    Parameters
    ----------
    name : str
    field : number, optional
        Field of the paraxial chief ray (default: the maximum field).

    Returns
    -------
    Quantity
    """

    return Quantity(lo.paraxial_value(name, field), name=name, paraxial=True)


def efl():
    """Paraxial effective focal length.

    Returns
    -------
    Quantity
    """

    return paraxial("efl")


def real_na(field=0.0, spokes=64, aim=None):
    """Real image side NA at a field point (`lens_optimization.real_na()`:
    ``n'*sin`` of the angle between the rim rays and the chief ray,
    averaged over the rim of the pupil; the rim of the stop with ray
    aiming).

    Parameters
    ----------
    field : number or pair, optional
        Field point (absolute, as `System.rays()`).
    spokes : int, optional
    aim : bool, optional
        Ray aiming for this quantity (default: that of the system). The
        rays reach the rim of the stop only with ray aiming; without it they
        fill the paraxial entrance pupil.

    Returns
    -------
    Quantity
    """

    def f(system):
        if aim is not None and system.ray_aiming != aim:
            system = system.copy()
            system.ray_aiming = aim
        return lo.real_na(system, field, spokes)

    return Quantity(f, name="real NA")


# --- lengths and thicknesses ---------------------------------------------------

def total_length():
    """First vertex to image plane (sum of the absolute thicknesses).

    Returns
    -------
    Quantity
    """

    return Quantity(lo.total_length, name="length", paraxial=True)


def object_distance():
    """Object to first vertex.

    Returns
    -------
    Quantity
    """

    return Quantity(lambda system: system.object_distance, name="object distance", paraxial=True)


def vertex_z(surfaces=None, from_object=False):
    """Axial positions of the vertices (signed sums of the thicknesses; the
    index ``len(system.surfaces)`` is the image plane): room for mounts,
    folds and wafer stages.

    Parameters
    ----------
    surfaces : int or sequence of int, optional
        Default: all vertices and the image plane.
    from_object : bool, optional
        Measured from the object (finite objects) instead of the first
        vertex.

    Returns
    -------
    Quantity
    """

    def f(system):
        z = np.concatenate([[0.0], np.cumsum([s.thickness for s in system.surfaces])])
        if from_object:
            z = z + system.object_distance
        return z if surfaces is None else z[_surfaces(surfaces)]

    return Quantity(f, name="z", paraxial=True)


def center_thickness(surfaces):
    """Thicknesses on the axis behind surfaces.

    Parameters
    ----------
    surfaces : int or sequence of int

    Returns
    -------
    Quantity
    """

    idx = _surfaces(surfaces)

    return Quantity(lambda system: [system.surfaces[i].thickness for i in idx],
                    name="t{}".format(idx[0] if len(idx) == 1 else idx), paraxial=True)


def edge_thickness(surfaces, height=None, margin=1.05):
    """Thicknesses between surfaces and the next at the rim of the beam
    (`lens_optimization.edge_thickness()`: the paraxial rim
    ``|y| + |ybar|`` of the full aperture and field times margin, or a
    given height).

    Parameters
    ----------
    surfaces : int or sequence of int
    height : number or sequence, optional
        Rim height (one per surface, or one for all).
    margin : number, optional

    Returns
    -------
    Quantity
    """

    idx = _surfaces(surfaces)
    h = np.broadcast_to(np.asarray(height, dtype=object), (len(idx),))
    fs = [lo.edge_thickness(i, height=hi, margin=margin) for i, hi in zip(idx, h)]

    return Quantity(lambda system: [f(system) for f in fs],
                    name="edge{}".format(idx[0] if len(idx) == 1 else idx), paraxial=True)


def clear_apertures(system, fields=(0.0, 0.5, 0.7, 0.85, 1.0), n=33, margin=1.0):
    """Real ray semi apertures of all surfaces: the largest ray height of
    the rim rays of the pupil at the fields, times margin.

    Parameters
    ----------
    system : raytrace.System
    fields : sequence, optional
        Fractions of the maximum field.
    n : int, optional
        Rim rays per field.
    margin : number, optional

    Returns
    -------
    array
        One radius per surface (0 where no ray arrives).
    """

    m = len(system.surfaces)
    r = np.zeros(m)
    a = np.linspace(0, 2*np.pi, n)
    for fr in fields:
        b = system.trace_pupil(fr*system.max_field, np.sin(a), np.cos(a), clip=False)
        h = np.hypot(b.points[1:m + 1, :, 0], b.points[1:m + 1, :, 1])
        r = np.maximum(r, np.max(np.where(np.isfinite(h), h, -1.0), axis=1))

    return np.maximum(r, 0.0)*margin


def _clear_apertures_cached(system):
    """`clear_apertures()` with its defaults, cached for the operands of one
    evaluation (several `min_thickness()` quantities trace them once)."""

    cache = system.__dict__.setdefault("_operand_cache", {})
    state = system._state_key()
    hit = cache.get("clear apertures")
    if hit is None or hit[0] != state:
        hit = cache["clear apertures"] = (state, clear_apertures(system))

    return hit[1]


def min_thickness(surfaces, rims=None, n=24):
    """Smallest axial distance between surface i and i + 1 for each i in
    surfaces, sampled from the axis to the larger of their rims, each
    surface continued as a flat flange beyond its own rim: catches the thin
    zones of strongly aspheric elements that the edge thickness misses.

    Parameters
    ----------
    surfaces : int or sequence of int
    rims : sequence, optional
        Semi aperture of every surface (`clear_apertures()`). Default:
        `clear_apertures()` of the system in every evaluation (real rays,
        no analytic Jacobian).
    n : int, optional
        Samples along the radius.

    Returns
    -------
    Quantity
    """

    idx = _surfaces(surfaces)

    def f(system):
        S = system.surfaces
        rr = _clear_apertures_cached(system) if rims is None else rims
        out = []
        for i in idx:
            r = np.linspace(0, max(rr[i], rr[i + 1]), n)
            ra, rb = np.minimum(r, rr[i]), np.minimum(r, rr[i + 1])
            t = S[i].thickness + S[i + 1].sag(rb**2) - S[i].sag(ra**2)
            out.append(np.min(t) if np.all(np.isfinite(t)) else -1.0)
        return np.array(out)

    return Quantity(f, name="min thickness", paraxial=rims is not None)


def stop_air_space():
    """Length of the air space that holds the stop (the stop may sit on a
    lens surface at either end): the room for an iris.

    Returns
    -------
    Quantity
    """

    def f(system):
        k, S, air = system.stop_index, system.surfaces, system._is_gap
        total, i = 0.0, k
        while i < len(S) - 1 and air(system.n[i + 1]):
            total += S[i].thickness
            i += 1
        i = k - 1
        while i >= 0 and air(system.n[i + 1]):
            total += S[i].thickness
            i -= 1
        return total

    return Quantity(f, name="stop space", paraxial=True)


# --- real chief rays -------------------------------------------------------------

def _from_operand(operand, name):
    """A quantity from an operand with tolerance 1."""

    return Quantity(operand, getattr(operand, "linearize", None), name)


def chief_ray_height(fields=(0.5, 0.7, 0.85, 1.0), aim=False):
    """Image heights (y) of the real chief rays.

    Parameters
    ----------
    fields : sequence, optional
        Fractions of the maximum field (y fields).
    aim : bool, optional
        The real chief rays through the centre of the stop, whatever the
        system's ray aiming (see `lens_optimization.distortion()`).

    Returns
    -------
    Quantity
    """

    return _from_operand(lo.distortion(0.0, fields, 1.0, aim), "chief height")


def chief_ray_slope(fields=(0.5, 0.75, 1.0), aim=False):
    """Image space slopes dy/dz of the real chief rays: zero for an image
    side telecentric lens.

    Parameters
    ----------
    fields : sequence, optional
    aim : bool, optional
        See `chief_ray_height()`.

    Returns
    -------
    Quantity
    """

    return _from_operand(lo.image_telecentricity(fields, 1.0, aim), "chief slope")


def object_chief_ray_slope(fields=(0.5, 0.75, 1.0), aim=False):
    """Object space slopes of the chief rays (finite objects): zero for an
    object side telecentric lens.

    Parameters
    ----------
    fields : sequence, optional
        With aim.
    aim : bool, optional
        False: the paraxial chief ray slope at the maximum field (one
        value); True: the real chief rays through the centre of the stop at
        the fields.

    Returns
    -------
    Quantity
    """

    return _from_operand(lo.object_telecentricity(1.0, aim, fields), "object chief slope")


def chief_ray_angle(fields=(0.5, 0.7, 0.85, 1.0), aim=False, degrees=True):
    """Angles of the real chief rays with the axis in image space: the
    chief ray angle (CRA) on a sensor, which its micro lenses accept up to
    about 30 to 35 degrees.

    Parameters
    ----------
    fields : sequence, optional
    aim : bool, optional
        See `chief_ray_height()`.
    degrees : bool, optional
        In degrees (default) or radians.

    Returns
    -------
    Quantity
    """

    scale = 180/np.pi if degrees else 1.0

    def angle(D):
        return scale*np.arctan2(np.hypot(D[:, 0], D[:, 1]), D[:, 2])

    def f(system):
        fl = lo._fields(system, fields)
        D = lo._aimed_chief(system, fl)[2] if aim else np.array([lo._chief(system, x)[1] for x in fl])
        return angle(D)

    def linearize(lin):
        rd = lo._linearized_chief(lin, lo._fields(lin.system, fields), aim)
        D, dD = rd.D, rd.dD
        rho = np.hypot(D[:, 0], D[:, 1])
        safe = np.where(rho > 0, rho, 1.0)
        d_rho = np.where(rho > 0, (D[:, 0]*dD[:, :, 0] + D[:, 1]*dD[:, :, 1])/safe, 0.0)
        d_theta = (D[:, 2]*d_rho - rho*dD[:, :, 2])/(rho**2 + D[:, 2]**2)
        return _clean(angle(D), scale*d_theta.T)

    return Quantity(f, linearize, "CRA")


def distortion(fields=(0.3, 0.5, 0.7, 0.85, 1.0), projection="rectilinear", efl=None,
               magnification=None, aim=False):
    """Relative distortion h/h_ideal - 1 of the real chief rays.

    Objects at infinity: h_ideal of a projection law with the focal length
    (``f tan(theta)`` for "rectilinear", ``f theta`` for an F-theta scan
    lens, "equisolid", ... see `fisheye.PROJECTIONS`); finite objects: the
    magnification times the object height.

    Parameters
    ----------
    fields : sequence, optional
        Fractions of the maximum field (no zero field).
    projection : str, optional
        For objects at infinity.
    efl, magnification : number, optional
        Default: the paraxial values in each evaluation (then only the
        shape of h is corrected, not its scale).
    aim : bool, optional
        See `chief_ray_height()`.

    Returns
    -------
    Quantity
    """

    from .fisheye import _check, image_height

    _check(projection)
    height = chief_ray_height(fields, aim)

    def ideal(system):
        x = np.array(lo._fields(system, fields))
        if system.infinite_object:
            f = lo._paraxial(system).efl if efl is None else efl
            return image_height(x, f, projection)
        m = lo._paraxial(system).magnification if magnification is None else magnification
        return m*x

    def f(system):
        return height(system)/ideal(system) - 1

    def linearize(lin):
        h, dh = _values_jacobian(height, lin)
        g = ideal(lin.system)
        fixed = efl if lin.system.infinite_object else magnification
        dg = (np.zeros((len(g), lin.n_parameters)) if fixed is not None
              else lin.derivative(ideal).reshape(lin.n_parameters, len(g)).T)
        return _clean(h/g - 1, dh/g[:, None] - (h/g**2)[:, None]*dg)

    return Quantity(f, linearize, "distortion")


# --- colour ---------------------------------------------------------------------

def focal_shift(wavelength_a, wavelength_b):
    """Chromatic focal shift: paraxial image distance at wavelength_a minus
    that at wavelength_b (exact paraxial traces at both), e.g. F minus C
    for an achromat or d minus F for the secondary spectrum.

    Parameters
    ----------
    wavelength_a, wavelength_b : number
        In the length unit.

    Returns
    -------
    Quantity
    """

    def f(system):
        za = lo._at_wavelength(system, wavelength_a).paraxial().image_distance
        zb = lo._at_wavelength(system, wavelength_b).paraxial().image_distance
        return za - zb

    return Quantity(f, name="focal shift", paraxial=True)


def lateral_colour(fields=(0.5, 0.7, 1.0), wavelengths=(486.1e-6, 656.3e-6), aim=False):
    """Lateral colour of the real chief rays: image height at the first
    wavelength minus that at the second.

    Parameters
    ----------
    fields : sequence, optional
    wavelengths : (short, long), optional
        In the length unit (default F and C in mm).
    aim : bool, optional
        See `chief_ray_height()`.

    Returns
    -------
    Quantity
    """

    height = chief_ray_height(fields, aim)
    a, b = wavelengths

    def f(system):
        return height(lo._at_wavelength(system, a)) - height(lo._at_wavelength(system, b))

    def linearize(lin):
        out = [_values_jacobian(height, lin.mapped(lambda s, w=w: lo._at_wavelength(s, w)))
               for w in (a, b)]
        return out[0][0] - out[1][0], out[0][1] - out[1][1]

    return Quantity(f, linearize, "lateral colour")


def chromatic(kind, d_wavelength, field=None):
    """Primary axial or lateral colour from the paraxial rays
    (`System.chromatic_seidel()`).

    Parameters
    ----------
    kind : {"axial", "lateral"}
        Shift of the paraxial focus between the ends of the band, or the
        difference of the paraxial chief ray heights.
    d_wavelength : number
        Width of the band, e.g. F - C.
    field : number, optional

    Returns
    -------
    Quantity
    """

    return Quantity(lambda system: getattr(system.chromatic_seidel(d_wavelength, field), kind),
                    name="{} colour".format(kind), paraxial=True)


# --- rays at the surfaces and on the axis --------------------------------------------

def paraxial_ray(ray="marginal", kind="height", surfaces=None):
    """Paraxial marginal or chief ray data at surfaces (Zemax PARY, PANA;
    OSLO PY, PU, PYC, PUC): the height on the surface or the slope behind
    it. `lens_optimization.ray_height()` and `ray_slope()` give the same
    for one surface (also at the image plane and other fields), for solves.

    Parameters
    ----------
    ray : {"marginal", "chief"}, optional
    kind : {"height", "slope"}, optional
    surfaces : int or sequence of int, optional
        Default: all.

    Returns
    -------
    Quantity
    """

    col = {"height": 0, "slope": 1}[kind]
    if ray not in ("marginal", "chief"):
        raise ValueError("ray is 'marginal' or 'chief'.")

    def f(system):
        v = getattr(lo._paraxial(system), ray)[:, col]
        return v if surfaces is None else v[_surfaces(surfaces)]

    return Quantity(f, name="{} {}".format(ray, kind), paraxial=True)


def angle_of_incidence(surfaces=None, fields=(0.0, 0.7, 1.0), rings=(1.0,), spokes=8,
                       degrees=True):
    """Largest real ray angle of incidence on each surface, over rings of
    the pupil at the fields (Zemax MXAI, RAID): steep incidence makes a
    surface sensitive to tilts and decentres and hard to coat.

    Parameters
    ----------
    surfaces : int or sequence of int, optional
        Default: all surfaces.
    fields : sequence, optional
        Fractions of the maximum field.
    rings, spokes : optional
        Pupil rings and rays per unit radius on each (whole) ring; the
        chief ray is always traced.
    degrees : bool, optional

    Returns
    -------
    Quantity
    """

    a = []
    for r in rings:
        n = max(4, int(round(2*spokes*r)))
        a.append(r*np.exp(2j*np.pi*np.arange(n)/n))
    a = np.concatenate([[0.0], *a])
    px, py = a.real, a.imag
    scale = 180/np.pi if degrees else 1.0

    def f(system):
        S = system.surfaces
        idx = range(len(S)) if surfaces is None else _surfaces(surfaces)
        frames = system.frames()[0]
        b = _real_bundle(system, fields, px, py, None)      # all fields in one trace
        out = np.zeros(len(idx))
        for k, i in enumerate(idx):
            o, R = frames[i]
            P = (np.reshape(b.points[i + 1], (-1, 3)) - o) @ R
            d = np.reshape(b.directions[i], (-1, 3)) @ R
            nrm = S[i].normal(P)
            c = np.abs(np.sum(d*nrm, axis=1))/np.linalg.norm(d, axis=1)
            ang = np.arccos(np.clip(c, 0.0, 1.0)).reshape(len(fields), -1)
            lost = ~np.any(np.isfinite(ang), axis=1)              # a field without rays: 90 degrees
            out[k] = np.pi/2 if lost.any() else np.nanmax(ang)
        return scale*out

    return Quantity(f, name="AOI")


def longitudinal_aberration(py=(0.7, 1.0), wavelength=None):
    """Longitudinal aberration of meridional rays from the axial object
    point: where they cross the axis minus the paraxial focus (Zemax
    LONA). Each wavelength has its own paraxial focus, so
    ``longitudinal_aberration(py, F) - longitudinal_aberration(py, C)`` is
    the spherochromatism (the change of the spherical aberration with
    the wavelength).

    Parameters
    ----------
    py : sequence, optional
        Normalized pupil coordinates of the rays.
    wavelength : number, optional
        In mm. Default: that of the system.

    Returns
    -------
    Quantity
    """

    def f(system):
        s = lo._at_wavelength(system, wavelength)
        sc = s.sine_condition(py=py, clip=False)
        return sc.axis_crossing - (s.vertex_z[-1] + s.paraxial().image_distance)

    return Quantity(f, name="LA")


def sine_condition_offence(py=(0.5, 0.7, 1.0)):
    """Conrady's offence against the sine condition (OSC, see
    `raytrace.SineCondition`): the relative sagittal coma near the axis of
    the zones py of the pupil; zero for an aplanat.

    Parameters
    ----------
    py : sequence, optional

    Returns
    -------
    Quantity
    """

    return Quantity(lambda system: system.sine_condition(py=py, clip=False).osc, name="OSC")


def third_order(name="petzval_sum", field=None):
    """Attribute of `System.third_order()`: "petzval_sum" (1/Petzval
    radius; the Petzval radius itself is infinite for a flat field),
    "petzval_radius", "sagittal_radius", "tangential_radius",
    "medial_radius", "distortion".

    Parameters
    ----------
    name : str, optional
    field : number, optional

    Returns
    -------
    Quantity
    """

    return Quantity(lambda system: getattr(system.third_order(field), name), name=name,
                    paraxial=True)


def _real_bundle(system, fields, px, py, aim):
    """Trace of the pupil points (px, py) at the fields (fractions of the
    maximum field), all fields in one trace (rays ordered field by field),
    unclipped. Cached on the system for the operands of one evaluation, so
    that several `real_ray()` quantities with the same rays (other surfaces
    or kinds) share it; the key holds the state of the system."""

    from .raytrace import Rays

    cache = system.__dict__.setdefault("_operand_cache", {})
    key = ("real rays", tuple(float(fr) for fr in fields), px.tobytes(), py.tobytes(), aim)
    state = system._state_key()
    hit = cache.get(key)
    if hit is not None and hit[0] == state:
        return hit[1]
    rays = system._rays_fields([fr*system.max_field for fr in fields], px, py, aim=aim)
    joined = Rays(np.concatenate([np.reshape(r.points, (-1, 3)) for r in rays]),
                  np.concatenate([np.reshape(r.directions, (-1, 3)) for r in rays]),
                  np.concatenate([np.reshape(r.opl, -1) for r in rays]))
    b = system.trace(joined, clip=False)
    cache[key] = (state, b)

    return b


def real_ray(surface, kind="y", fields=(1.0,), px=0.0, py=1.0, aim=None):
    """Real ray data on any surface (Zemax REAX, REAY, REAZ, REAR, RANG,
    RAID, REAA ... REAC): coordinates of the rays on the surface or their
    directions behind it, for pupil points at fields.

    Parameters
    ----------
    surface : int
        Surface index (``len(system.surfaces)``: the image plane).
    kind : str, optional
        "x", "y", "z": the point on the surface in global coordinates;
        "r": its distance from the global z axis (the ray height of a
        centred system); "l", "m", "n": direction cosines behind the
        surface; "angle": angle of the ray with the z axis behind the
        surface (degrees); "incidence": angle of incidence on the surface
        (degrees).
    fields : sequence, optional
        Fractions of the maximum field.
    px, py : number or array, optional
        Normalized pupil coordinates (default: the upper marginal ray).
    aim : bool, optional
        Ray aiming (default: that of the system).

    Returns
    -------
    Quantity
        One value per field and pupil point (field by field). The
        coordinates have analytic Jacobians, directions and angles forward
        differences.
    """

    kinds = ("x", "y", "z", "r", "l", "m", "n", "angle", "incidence")
    if kind not in kinds:
        raise ValueError("kind is one of {}.".format(kinds))
    px_, py_ = np.broadcast_arrays(np.atleast_1d(np.asarray(px, float)),
                                   np.atleast_1d(np.asarray(py, float)))
    px_, py_ = px_.ravel(), py_.ravel()

    def f(system):
        idx = surface % (len(system.surfaces) + 1)
        b = _real_bundle(system, fields, px_, py_, aim)
        P = np.reshape(b.points[idx + 1], (-1, 3))
        if kind in ("x", "y", "z"):
            return P[:, "xyz".index(kind)]
        if kind == "r":
            return np.hypot(P[:, 0], P[:, 1])
        if kind == "incidence":
            if idx == len(system.surfaces):
                raise ValueError("No angle of incidence on the image plane.")
            o, R = system.frames()[0][idx]
            d_in = np.reshape(b.directions[idx], (-1, 3)) @ R
            nrm = system.surfaces[idx].normal((P - o) @ R)
            c = np.abs(np.sum(d_in*nrm, axis=1))/np.linalg.norm(d_in, axis=1)
            return np.degrees(np.arccos(np.clip(c, 0.0, 1.0)))
        d = np.reshape(b.directions[min(idx + 1, len(b.directions) - 1)], (-1, 3))
        d = d/np.linalg.norm(d, axis=1)[:, None]
        if kind == "angle":
            return np.degrees(np.arctan2(np.hypot(d[:, 0], d[:, 1]), d[:, 2]))
        return d[:, "lmn".index(kind)]

    linearize = None
    if kind in ("x", "y", "z", "r"):
        def linearize(lin):
            s = lin.system
            idx = surface % (len(s.surfaces) + 1)
            rd = lin.trace_fields(lo._fields(s, fields), px_, py_, aim=aim, points=True)
            P, dP = rd.points[idx + 1], rd.dpoints[:, idx + 1]  # (N, 3), (V, N, 3)
            if kind == "r":
                r = np.hypot(P[:, 0], P[:, 1])
                safe = np.where(r > 0, r, 1.0)
                dr = np.where(r > 0, (P[:, 0]*dP[:, :, 0] + P[:, 1]*dP[:, :, 1])/safe, 0.0)
                return _clean(r, dr.T)
            k = "xyz".index(kind)
            return _clean(P[:, k], dP[:, :, k].T)

    return Quantity(f, linearize, "ray {} on {}".format(kind, surface))


# --- manufacturability of aspheres -------------------------------------------------

def _rim(system, i, rims, margin):
    if rims is not None:
        return float(np.broadcast_to(rims, (len(system.surfaces),))[i]) if np.ndim(rims) else float(rims)
    sd = system.surfaces[i].semi_diameter
    if sd is not None:
        return float(sd)
    p = lo._paraxial(system)
    na_scale, field_scale = system.__dict__.get("_stage", (1.0, 1.0))

    return margin*(abs(p.marginal[i, 0])/na_scale + abs(p.chief[i, 0])/field_scale)


def _profile(system, i, rims, margin, n):
    """Radii, sag and departure from the sphere through the vertex and the
    rim (the best-fit sphere of Forbes' Q-bfs) of surface i."""

    rim = _rim(system, i, rims, margin)
    r = np.linspace(0.0, rim, n)
    z = system.surfaces[i].sag(r**2)
    zr = z[-1]
    c = 2*zr/(rim**2 + zr**2) if rim > 0 else 0.0  # sphere through (0, 0) and (rim, zr)
    sphere = c*r**2/(1 + np.sqrt(np.maximum(1 - (c*r)**2, 0.0)))

    return r, z, z - sphere


def asphere_departure(surfaces, rims=None, margin=1.0, n=101):
    """Peak to valley departure of surfaces from their best-fit sphere
    (the sphere through the vertex and the rim, as Forbes' Q-bfs; Zemax
    DSAG, BFSD): what the polishing or diamond turning has to remove and
    the measurement has to resolve beyond a sphere.

    Parameters
    ----------
    surfaces : int or sequence of int
    rims : number or sequence, optional
        Semi apertures (one per surface of the system, or one for all).
        Default: the semi diameter of the surface, or the paraxial rim
        ``|y| + |ybar|`` of the beam times margin.
    margin : number, optional
    n : int, optional
        Samples along the radius.

    Returns
    -------
    Quantity
    """

    idx = _surfaces(surfaces)

    def f(system):
        return [np.ptp(_profile(system, i, rims, margin, n)[2]) for i in idx]

    return Quantity(f, name="departure", paraxial=True)


def asphere_slope(surfaces, rims=None, margin=1.0, n=101):
    """Largest slope of the departure from the best-fit sphere,
    ``max |d(departure)/dr|`` (dimensionless; Zemax DSLP): the quantity of
    Forbes' manufacturability estimates, set by the tool radius and the
    dynamic range of the interferometer or the null corrector.

    Parameters
    ----------
    surfaces : int or sequence of int
    rims : number or sequence, optional
        See `asphere_departure()`.
    margin : number, optional
    n : int, optional

    Returns
    -------
    Quantity
    """

    idx = _surfaces(surfaces)

    def f(system):
        out = []
        for i in idx:
            r, _, dep = _profile(system, i, rims, margin, n)
            out.append(np.max(np.abs(np.gradient(dep, r, edge_order=2))))
        return out

    return Quantity(f, name="departure slope", paraxial=True)


def surface_slope(surfaces, rims=None, margin=1.0, n=101, degrees=True):
    """Steepest angle of the surface normal with the axis within the rim:
    polishing, coating and tactile measurement get hard beyond 40 to 50
    degrees.

    Parameters
    ----------
    surfaces : int or sequence of int
    rims : number or sequence, optional
        See `asphere_departure()`.
    margin : number, optional
    n : int, optional
    degrees : bool, optional

    Returns
    -------
    Quantity
    """

    idx = _surfaces(surfaces)
    scale = 180/np.pi if degrees else 1.0

    def f(system):
        out = []
        for i in idx:
            r, z, _ = _profile(system, i, rims, margin, n)
            nrm = system.surfaces[i].normal(np.column_stack([np.zeros_like(r), r, z]))
            out.append(scale*np.max(np.arccos(np.clip(np.abs(nrm[:, 2]), 0.0, 1.0))))
        return out

    return Quantity(f, name="surface slope", paraxial=True)


def diameter_to_thickness(surfaces, rims=None, margin=1.0):
    """Ratio of the diameter to the centre thickness of the elements whose
    front surfaces are given (Zemax MNDT, MXDT): thin wide elements bend
    when they are polished and mounted; a common rule keeps it below about
    10 (precision optics) to 20.

    Parameters
    ----------
    surfaces : int or sequence of int
        Front surface of each element (the thickness behind it is the
        centre thickness).
    rims : number or sequence, optional
        See `asphere_departure()`; the larger rim of the two surfaces.
    margin : number, optional

    Returns
    -------
    Quantity
    """

    idx = _surfaces(surfaces)

    def f(system):
        return [2*max(_rim(system, i, rims, margin), _rim(system, i + 1, rims, margin))
                /abs(system.surfaces[i].thickness) for i in idx]

    return Quantity(f, name="D/t", paraxial=True)


# --- tolerance sensitivity ------------------------------------------------------------

def _linear_model(system, tolerances, performance, compensators, step, jac="2-point"):
    """`tolerancing.LinearModel` of the system (compensated), the sigmas of
    the tolerances and the number of blocks (fields) of the performance."""

    from .tolerancing import ToleranceAnalysis

    # cached for the operands of one evaluation: tolerance_sensitivity(),
    # its per_tolerance form and as_built() of the same tolerances share
    # one linear model (2 (tolerances + compensators) + 1 traces)
    cache = system.__dict__.setdefault("_operand_cache", {})
    key = ("linear model", id(tolerances), id(performance), tuple(id(c) for c in compensators),
           float(step), jac)
    state = system._state_key()
    hit = cache.get(key)
    # the entry holds the objects themselves: an id() is only unique as long
    # as its object lives, and a copied system must not use the old ids
    objects = (tolerances, performance, *compensators)
    if hit is not None and hit[0] == state and all(a is b for a, b in zip(hit[2], objects)):
        return hit[1]
    ta = ToleranceAnalysis(system, tolerances, performance, compensators, jac=jac)
    lm = ta.linear_model(step)
    sigma = np.array([t.sigma for t in ta.tolerances])
    cache[key] = (state, (lm, sigma, len(ta.blocks)), objects)

    return lm, sigma, len(ta.blocks)


def tolerance_sensitivity(tolerances, performance, compensators=(), per_tolerance=False,
                          step=0.5, jac="2-point"):
    """Expected degradation of the built lens by its tolerances, to
    desensitize a design while it is optimized (as-built optimization, in
    the spirit of CODE V's SAB and Zemax's TOLR operands).

    The performance vector y (`tolerancing.SpotErrors` or
    `tolerancing.WavefrontErrors`: per field, a block whose norm is the RMS
    spot radius or wavefront error) is linearized in every tolerance by
    central differences at ±step times its limit, and the linear correction
    by the compensators (refocus, ...) is projected out, as in
    `tolerancing.ToleranceAnalysis.linear_model()`. For independent errors
    with standard deviations sigma_k the expected mean square over the
    fields of the built lens is ``(|a|^2 + sum_k sigma_k^2 |B_k|^2)/F``
    (a: the compensated nominal vector, B_k: the compensated columns, F:
    the number of fields, `LinearModel.mean_square()`). This quantity is
    the square root of the tolerance part, or with per_tolerance the single
    contributions ``sigma_k |B_k|/sqrt(F)`` (their root sum square is the
    total). `as_built()` adds the nominal part.

    Parameters
    ----------
    tolerances : sequence of tolerancing.Tolerance
    performance : tolerancing.SpotErrors or tolerancing.WavefrontErrors
        Or any callable system -> vector with a method blocks(size).
    compensators : sequence of lens_optimization.Variable, optional
    per_tolerance : bool, optional
    step : number, optional
        Difference step as a fraction of the limits.
    jac : {"2-point", "analytic"}, optional
        How the performance is linearized in the tolerances and the
        compensators (`tolerancing.ToleranceAnalysis`): "analytic" is one
        differential ray trace instead of 2 (tolerances + compensators)
        traces, 10 to 20 times faster with many tolerances (the phone lens
        with 42 tolerances: 2.2 s to 0.1 s), and the tangent at the
        nominal lens instead of a secant over +-step*limit (it stays
        finite where a step of the differences loses rays).

    Returns
    -------
    Quantity
        In the unit of the performance (length or waves). Each evaluation
        traces the performance 2 (tolerances + compensators) + 1 times
        (with jac="analytic" once plus one differential trace), shared
        with `as_built()` and the per_tolerance form of the same
        tolerances, performance and compensators on the same system. The
        quantity itself has no analytic Jacobian in an optimization.

    Notes
    -----
    Linear in the errors: nonlinear and cross terms are missing. The
    vector, not its norm, is linearized, so the decentre of a centred lens
    counts (its first order effect is coma, although the RMS spot changes
    only to second order).
    """

    def f(system):
        lm, sigma, F = _linear_model(system, tolerances, performance, compensators, step, jac)
        c = sigma*np.linalg.norm(lm.B, axis=0)/np.sqrt(F)
        return c if per_tolerance else np.sqrt(np.sum(c**2))

    return Quantity(f, name="tolerance sensitivity")


def as_built(tolerances, performance, compensators=(), step=0.5, jac="2-point"):
    """Expected RMS over the fields of the performance of the built lens,
    ``sqrt(LinearModel.mean_square())``: the compensated nominal and the
    tolerance part (see `tolerance_sensitivity()`) in one number, e.g. the
    expected RMS spot radius.

    Parameters
    ----------
    tolerances : sequence of tolerancing.Tolerance
    performance : tolerancing.SpotErrors or tolerancing.WavefrontErrors
    compensators : sequence of lens_optimization.Variable, optional
    step : number, optional
    jac : {"2-point", "analytic"}, optional
        See `tolerance_sensitivity()`.

    Returns
    -------
    Quantity
    """

    def f(system):
        lm = _linear_model(system, tolerances, performance, compensators, step, jac)[0]
        return np.sqrt(lm.mean_square())

    return Quantity(f, name="as built")


# --- aberration sums and coefficients ---------------------------------------------

def seidel(term, surfaces=None, field=None):
    """A Seidel sum: "SI" ... "SV" (length unit) or "W040", "W131",
    "W222", "W220", "W311" (waves), over all surfaces or some.

    Parameters
    ----------
    term : str
    surfaces : sequence of int, optional
    field : number, optional

    Returns
    -------
    Quantity
    """

    k = lo._SEIDEL_TERMS[term.upper()]
    waves = term.upper().startswith("W")

    def f(system):
        sd = system.seidel(field)
        M = sd.W if waves else sd.S
        idx = slice(None) if surfaces is None else _surfaces(surfaces)
        return np.nansum(M[idx, k])

    return Quantity(f, name=term, paraxial=True)


def coefficient_norm(surface, start=4, attribute="q"):
    """Root sum of squares of the coefficients of a surface from index
    start on: the high order content of an asphere (e.g. of the Q-bfs
    terms ``q`` of `qaspheres.QbfsSurface`), to cap it for manufacturing.

    Parameters
    ----------
    surface : int
    start : int, optional
    attribute : str, optional
        Attribute of the surface that holds the coefficients.

    Returns
    -------
    Quantity
    """

    def f(system):
        c = np.asarray(getattr(system.surfaces[surface], attribute), float)
        return np.sqrt(np.sum(c[start:]**2))

    return Quantity(f, name="high{}".format(surface), paraxial=True)


# --- operands ---------------------------------------------------------------------

def stack(*operands):
    """One operand from several: their residuals concatenated (with the
    Jacobians if all of them have one).

    Parameters
    ----------
    *operands : callables
        Operands (system -> residuals).

    Returns
    -------
    operand : callable
    """

    def operand(system):
        return np.concatenate([np.atleast_1d(np.asarray(op(system), float)) for op in operands])

    if all(hasattr(op, "linearize") for op in operands):
        def linearize(lin):
            parts = [_values_jacobian(op, lin) for op in operands]
            return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

        operand.linearize = linearize

    return operand
