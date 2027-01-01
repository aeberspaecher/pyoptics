"""Constraints on lengths, thicknesses and glasses.
"""

import numpy as np

from ._glass_choice import _model_glass, glass_map_distance
from ._helpers import FAILED, _max_radius, _paraxial, _paraxial_linearize


# --- constraints -----------------------------------------------------------

class Constraint:
    """A function of the system kept between bounds.

    Given to `DampedLeastSquares` as a constraint it is held by Lagrange
    multipliers (exactly, to first order in every step, for equalities and
    for inequalities that would be violated). Used as an operand (here or in
    `LensOptimizer`) it is a penalty: zero inside the bounds, the violation
    divided by the tolerance outside.

    Parameters
    ----------
    function : callable
        function(system) returns a number or an array.
    lower, upper : number, optional
        Bounds (None: open); lower == upper for an equality.
    tolerance : number, optional
        Violation that counts as 1 (penalty) and that is accepted as
        satisfied in the optimizer (x 1e-3).
    name : str, optional
    """

    def __init__(self, function, lower=None, upper=None, tolerance=1e-3, name=None):
        if lower is None and upper is None:
            raise ValueError("Give a lower or upper bound.")
        self.function, self.lower, self.upper = function, lower, upper
        self.tolerance = tolerance
        self.name = name or getattr(function, "__name__", "constraint")

    @property
    def equality(self):
        """True if the lower and the upper bound are the same."""

        return self.lower is not None and self.lower == self.upper

    def values(self, system):
        """Raw values of the function."""

        with np.errstate(all="ignore"):
            return np.nan_to_num(np.atleast_1d(np.asarray(self.function(system), float)),
                                 nan=1/FAILED)

    def violation(self, v):
        """Signed violation of the values v: positive above upper, negative
        below lower, zero inside."""

        out = np.zeros_like(v)
        if self.upper is not None:
            out = np.where(v > self.upper, v - self.upper, out)
        if self.lower is not None:
            out = np.where(v < self.lower, v - self.lower, out)

        return out

    def __call__(self, system):
        return self.violation(self.values(system))/self.tolerance

    def linearize(self, lin):
        """The constraint as a penalty operand, with the Jacobian of its
        function (if it has a ``linearize``) where it is violated."""

        if not hasattr(self.function, "linearize"):
            raise NotImplementedError
        v, J = self.function.linearize(lin)
        v = np.nan_to_num(np.atleast_1d(np.asarray(v, float)), nan=1/FAILED)
        active = self.violation(v) != 0

        return self.violation(v)/self.tolerance, np.where(active[:, None], J, 0.0)/self.tolerance

    def __repr__(self):
        return "Constraint({}, lower={}, upper={})".format(self.name, self.lower, self.upper)


def paraxial_value(name, field=None):
    """Function system -> attribute `name` of System.paraxial() (for a
    Constraint)."""

    def f(system):
        return getattr(system.paraxial(field) if field is not None else _paraxial(system), name)
    f.__name__ = name

    return _paraxial_linearize(f)


@_paraxial_linearize
def total_length(system):
    """First vertex to image plane (absolute thicknesses)."""

    return np.sum(np.abs([s.thickness for s in system.surfaces]))


def center_thickness(surface):
    """Function system -> thickness behind a surface."""

    def f(system):
        return system.surfaces[surface].thickness
    f.__name__ = "t{}".format(surface)

    return _paraxial_linearize(f)


def edge_thickness(surface, height=None, margin=1.05):
    """Function system -> thickness between a surface and the next at the
    height (default: the paraxial rim ``|y| + |ybar|`` of the beam at full
    aperture and field, times margin, the larger of the two surfaces; a
    system that is optimized at a fraction of its aperture and field
    carries the fractions as ``system._stage = (na_fraction,
    field_fraction)``, as in `LensOptimizer`, and the rim is scaled back to
    the full beam).
    Beyond the semi aperture of a conic the missing sag counts as negative
    thickness, so that the constraint keeps a gradient."""

    def f(system):
        S = system.surfaces
        a, b = S[surface], S[surface + 1]
        if height is None:
            p = _paraxial(system)
            na_scale, field_scale = system.__dict__.get("_stage", (1.0, 1.0))
            rim = margin*(np.abs(p.marginal[:, 0])/na_scale + np.abs(p.chief[:, 0])/field_scale)
            r = max(rim[surface], rim[surface + 1])
        else:
            r = height
        r_max = min(_max_radius(a), _max_radius(b))
        r2 = np.array([min(r, 0.999*r_max)**2])
        sigma = system.sigma[surface + 1]
        edge = a.thickness*sigma + sigma*(b.sag(r2)[0] - a.sag(r2)[0])

        return edge - max(0.0, r - 0.999*r_max)
    f.__name__ = "edge{}".format(surface)

    return _paraxial_linearize(f)


def glass_map_constraint(surface, margin=0.0):
    """Constraint that keeps the model glass behind a surface on the glass
    map (`glass_map_distance()` <= -margin)."""

    def f(system):
        return glass_map_distance(*_model_glass(system.surfaces[surface]))
    f.__name__ = "glass_map{}".format(surface)

    return Constraint(_paraxial_linearize(f), upper=-margin, tolerance=0.1, name=f.__name__)
