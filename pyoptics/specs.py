"""Lens specifications: requirements stated once, checked with margins and
turned into a merit function.

A lens is designed against a specification: a focal length within a
tolerance, an F-number, a field, an image quality (an MTF at a frequency, an
RMS spot or wavefront), a distortion, a track length, a back focal
distance, edge thicknesses... `LensSpec` holds such a list of
`Requirement` objects, each a `merit.Quantity` (a function system ->
values) with lower and upper limits, and

- `LensSpec.check()` evaluates a lens against all of them and gives a
  `SpecReport`: per requirement the worst value, its margin to the nearest
  limit (positive inside, negative outside, also relative to the
  tolerance band), and pass or fail, for the nominal lens, for the lens at
  another temperature (`pyoptics.thermal`) or for a lens from a Monte
  Carlo run of `pyoptics.tolerancing`;
- `LensSpec.constraints()` gives the requirements as
  `lens_optimization.Constraint` objects for `DampedLeastSquares`, held
  exactly (equalities, first order quantities) or as penalties, and
  `LensSpec.operands()` as penalty operands (zero inside the limits);
- `LensSpec.optimizer()` builds a `DampedLeastSquares` from the
  specification, with the requirements that are cheap and exact (first
  order data, lengths) as constraints and the rest as penalty operands,
  plus any image quality operands that drive the design below the limits.

Image quality quantities that the specification needs and `merit` does not
have as a quantity are here: `spot_rms()` (RMS spot radius per field),
`rms_wavefront()` (RMS OPD in waves per field) and `mtf()` (the modulus of
the optical transfer function at a spatial frequency per field, tangential
and sagittal, from the autocorrelation of the traced pupil).

Example ::

    from pyoptics import merit, specs

    spec = specs.LensSpec([
        specs.Requirement("EFL", merit.efl(), 99.0, 101.0, unit="mm"),
        specs.Requirement("MTF at 30 lp/mm", specs.mtf(30.0, fields=(0, 0.7, 1)),
                          lower=0.5),
        specs.Requirement("distortion", abs(merit.distortion()).max(), upper=0.01),
        specs.Requirement("track length", merit.total_length(), upper=120.0, unit="mm"),
    ])
    print(spec.check(system))

Notebook 416 (athermal lens design).
"""

from collections import namedtuple

import numpy as np

from . import lens_optimization as lo
from .merit import Quantity

__all__ = ["Requirement", "LensSpec", "SpecRow", "SpecReport", "spot_rms", "rms_wavefront",
           "mtf"]


class Requirement:
    """One line of a specification: a quantity between limits.

    Parameters
    ----------
    name : str
    quantity : merit.Quantity or callable
        Function system -> number or array; an array must lie within the
        limits everywhere (e.g. one value per field).
    lower, upper : number, optional
        Limits (None: open). lower == upper is an equality (give a
        ``tolerance`` then).
    unit : str, optional
        For the report.
    tolerance : number, optional
        Accuracy that counts as met for equalities and the scale of the
        violation of a penalty operand (default: a tenth of the band, or of
        the limit for one-sided requirements).
    """

    def __init__(self, name, quantity, lower=None, upper=None, unit="", tolerance=None):
        if lower is None and upper is None:
            raise ValueError("A requirement needs a lower or an upper limit.")
        if lower is not None and upper is not None and upper < lower:
            raise ValueError("upper < lower.")
        self.name = name
        self.quantity = quantity if isinstance(quantity, Quantity) else Quantity(quantity, name=name)
        self.lower, self.upper, self.unit = lower, upper, unit
        if tolerance is None:
            if lower is not None and upper is not None and upper > lower:
                tolerance = (upper - lower)/10
            else:
                limit = lower if lower is not None else upper
                tolerance = max(abs(limit)/10, 1e-12)
        self.tolerance = float(tolerance)

    @property
    def band(self):
        """Width of the band of allowed values that the relative margin
        refers to: the band of a two-sided requirement, else the limit (or
        the tolerance for a limit 0)."""

        if self.lower is not None and self.upper is not None:
            return max(self.upper - self.lower, self.tolerance)
        limit = self.lower if self.lower is not None else self.upper
        return abs(limit) if limit else self.tolerance

    def values(self, system):
        """The quantity for a system, as an array."""

        return np.atleast_1d(np.asarray(self.quantity(system), float))

    def margins(self, values):
        """Distance of each value to the nearest limit (positive inside, a
        violation is negative; NaN values fail)."""

        v = np.asarray(values, float)
        m = np.full(v.shape, np.inf)
        if self.upper is not None:
            m = np.minimum(m, self.upper - v)
        if self.lower is not None:
            m = np.minimum(m, v - self.lower)
        if self.lower is not None and self.lower == self.upper:
            m = self.tolerance - np.abs(v - self.lower)
        return np.where(np.isnan(v), -np.inf, m)

    def constraint(self, tolerance=None):
        """The requirement as a `lens_optimization.Constraint`."""

        lower, upper = self.lower, self.upper
        return lo.Constraint(self.quantity, lower, upper,
                             self.tolerance if tolerance is None else tolerance, self.name)

    def __repr__(self):
        return "Requirement({!r}, [{}, {}] {})".format(self.name, self.lower, self.upper, self.unit)


SpecRow = namedtuple("SpecRow", ["name", "value", "lower", "upper", "unit", "margin",
                                 "relative_margin", "passed", "values"])
SpecRow.__doc__ = """One requirement in a `SpecReport`: the worst value (the
one with the smallest margin), the limits, the margin (positive: inside),
the margin relative to the band of the requirement, whether it passed and
all values."""


class SpecReport:
    """Result of `LensSpec.check()`: rows (`SpecRow`), ``passed`` (all
    requirements met), ``worst`` (the row with the smallest relative
    margin); str() is a table."""

    def __init__(self, rows, title=""):
        self.rows = list(rows)
        self.title = title

    @property
    def passed(self):
        """True if every requirement is met."""

        return all(r.passed for r in self.rows)

    @property
    def failed(self):
        """Names of the requirements that are not met."""

        return [r.name for r in self.rows if not r.passed]

    @property
    def worst(self):
        """The row with the smallest relative margin."""

        return min(self.rows, key=lambda r: r.relative_margin)

    def __getitem__(self, name):
        for r in self.rows:
            if r.name == name:
                return r
        raise KeyError(name)

    def __str__(self):
        def num(x):
            return "" if x is None else "{:.5g}".format(x)

        head = ["requirement", "value", "lower", "upper", "unit", "margin", "status"]
        body = [[r.name, num(r.value), num(r.lower), num(r.upper), r.unit,
                 "{:+.0f} %".format(100*r.relative_margin) if np.isfinite(r.relative_margin)
                 else "-inf", "pass" if r.passed else "FAIL"] for r in self.rows]
        widths = [max(len(x) for x in col) for col in zip(head, *body)]
        lines = [self.title] if self.title else []
        lines.append("  ".join(h.ljust(w) for h, w in zip(head, widths)))
        lines.extend("  ".join(c.ljust(w) for c, w in zip(row, widths)) for row in body)
        lines.append("{} of {} requirements met".format(sum(r.passed for r in self.rows),
                                                         len(self.rows)))
        return "\n".join(lines)

    def __repr__(self):
        return str(self)


class LensSpec:
    """A specification: a list of `Requirement` objects.

    Parameters
    ----------
    requirements : sequence of Requirement
    name : str, optional
    """

    def __init__(self, requirements=(), name=""):
        self.requirements = list(requirements)
        self.name = name
        names = [r.name for r in self.requirements]
        if len(set(names)) != len(names):
            raise ValueError("Requirement names must be unique.")

    def add(self, requirement):
        """Append a requirement (returns the spec, for chaining)."""

        if any(r.name == requirement.name for r in self.requirements):
            raise ValueError("A requirement {!r} exists.".format(requirement.name))
        self.requirements.append(requirement)
        return self

    def __getitem__(self, name):
        for r in self.requirements:
            if r.name == name:
                return r
        raise KeyError(name)

    def check(self, system, title=None):
        """Evaluate a lens against every requirement. A requirement passes
        when its values lie within the limits, up to a thousandth of its
        tolerance (the accuracy to which `DampedLeastSquares` holds a
        constraint at its bound).

        Parameters
        ----------
        system : raytrace.System or lens_optimization.MultiConfiguration
        title : str, optional
            First line of the report (default: the name of the spec).

        Returns
        -------
        SpecReport
        """

        rows = []
        for r in self.requirements:
            try:
                with np.errstate(all="ignore"):
                    v = r.values(system)
            except (ValueError, FloatingPointError, ZeroDivisionError, IndexError):
                v = np.array([np.nan])
            m = r.margins(v)
            k = int(np.argmin(m))
            rows.append(SpecRow(r.name, float(v[k]), r.lower, r.upper, r.unit, float(m[k]),
                                float(m[k]/r.band), bool(m[k] >= -1e-3*r.tolerance), v))
        return SpecReport(rows, self.name if title is None else title)

    def constraints(self, names=None):
        """Requirements as `lens_optimization.Constraint` objects.

        Parameters
        ----------
        names : sequence of str, optional
            Default: all.

        Returns
        -------
        list of Constraint
        """

        return [r.constraint() for r in self.requirements if names is None or r.name in names]

    def operands(self, names=None, weight=1.0):
        """Requirements as penalty operands: zero inside the limits, the
        violation in units of the tolerance outside.

        Parameters
        ----------
        names : sequence of str, optional
            Default: all.
        weight : number, optional

        Returns
        -------
        list of callables
        """

        out = []
        for c in self.constraints(names):
            if weight != 1.0:
                c.tolerance = c.tolerance/weight
            out.append(c)
        return out

    def optimizer(self, system, variables, operands=(), solves=(), constrain=None, **kwargs):
        """A `lens_optimization.DampedLeastSquares` for the specification.

        Parameters
        ----------
        system : raytrace.System
        variables : sequence of lens_optimization.Variable
        operands : sequence, optional
            Image quality operands that drive the design beyond the
            specification (e.g. ``lens_optimization.spot_rms()``); the
            requirements that are not constraints are added as penalty
            operands.
        solves : sequence, optional
        constrain : sequence of str, optional
            Requirements held as constraints (Lagrange multipliers).
            Default: those whose quantity is paraxial (first order data,
            lengths and thicknesses, which are cheap and smooth).
        **kwargs
            For DampedLeastSquares (damping, jac, weights of the operands
            given; the penalty operands get weight 1).

        Returns
        -------
        DampedLeastSquares
        """

        if constrain is None:
            constrain = [r.name for r in self.requirements if r.quantity.paraxial]
        rest = [r.name for r in self.requirements if r.name not in constrain]
        ops = list(operands) + self.operands(rest)
        if kwargs.get("weights") is not None:
            kwargs["weights"] = list(kwargs["weights"]) + [1.0]*len(rest)
        return lo.DampedLeastSquares(system, variables, ops, self.constraints(constrain),
                                     solves, **kwargs)

    def __repr__(self):
        return "LensSpec({!r}, {} requirements)".format(self.name, len(self.requirements))


# --- image quality quantities -------------------------------------------------

def spot_rms(fields=(0.0, 0.7, 1.0), wavelengths=None, rings=(0.4, 0.7, 0.9, 1.0), spokes=6,
             about="centroid"):
    """RMS spot radius per field (in the length unit), all wavelengths
    together: `lens_optimization.spot_rms()` as a quantity (with its
    analytic Jacobian).

    Parameters
    ----------
    fields, wavelengths, rings, spokes, about : optional
        See `lens_optimization.spot_rms()`.

    Returns
    -------
    merit.Quantity
    """

    op = lo.spot_rms(fields, wavelengths, rings, spokes, tolerance=1.0, about=about)
    return Quantity(op, getattr(op, "linearize", None), name="spot_rms")


def rms_wavefront(fields=(0.0, 0.7, 1.0), N=32, remove_tilt=True):
    """RMS wavefront error (waves) per field, from `System.rms_opd()`.

    Parameters
    ----------
    fields : sequence, optional
        Fractions of the maximum field.
    N : int, optional
        Pupil samples across.
    remove_tilt : bool, optional

    Returns
    -------
    merit.Quantity
    """

    def f(system):
        return np.array([system.rms_opd(fd, N, remove_tilt) for fd in lo._fields(system, fields)])

    return Quantity(f, name="rms_wavefront")


def _otf(pupil, shift, N):
    """OTF of a pupil at a shift (sx, sy) in normalized pupil coordinates:
    the normalized autocorrelation on an N x N grid."""

    g = (np.arange(N) + 0.5)/N*2 - 1
    PX, PY = np.meshgrid(g, g)
    sx, sy = shift

    def P(x, y):
        m = np.asarray(pupil.mask(x, y), float)
        ph = np.asarray(pupil.phase(x, y), float)
        return np.where(m > 0, m*np.exp(1j*np.nan_to_num(ph)), 0.0)

    a = P(PX + sx/2, PY + sy/2)
    b = P(PX - sx/2, PY - sy/2)
    norm = np.sum(np.abs(P(PX, PY))**2)
    return np.sum(a*np.conj(b))/norm if norm > 0 else np.nan


def mtf(frequency, fields=(0.0, 0.7, 1.0), direction="both", wavelengths=None, weights=None,
        N=64, pupil_N=48, lateral_colour=True):
    """MTF at a spatial frequency per field.

    The OTF is the autocorrelation of the pupil function
    mask * exp(2 pi i OPD/wavelength) of `System.pupil()`, at the shift
    frequency * wavelength / NA in the normalized pupil coordinates
    (the cutoff is 2 NA/wavelength). Tangential is the frequency along the
    field (y), sagittal across it (x). Several wavelengths: the modulus of
    the weighted mean of their OTFs. Each of them refers to its own chief ray
    and gets the phase factor exp(-2 pi i frequency * d) for the distance d of
    that ray from the chief ray of the first wavelength, so that lateral
    colour lowers the MTF.

    Parameters
    ----------
    frequency : number
        Cycles per length unit of the system (e.g. 0.03 for 30 lp/mm in mm
        systems).
    fields : sequence, optional
        Fractions of the maximum field.
    direction : {"both", "tangential", "sagittal"}, optional
        "both": tangential and sagittal values of every field.
    wavelengths, weights : sequence, optional
        In mm. Default: the wavelength of the system.
    N : int, optional
        Grid of the autocorrelation integral.
    pupil_N : int, optional
        Samples of the traced pupil.
    lateral_colour : bool, optional
        False: all wavelengths about their own chief rays, as if the lateral
        colour were corrected (by software, for instance).

    Returns
    -------
    merit.Quantity
        Values per field (tangential then sagittal for "both").
    """

    dirs = {"both": ((0, 1), (1, 0)), "tangential": ((0, 1),), "sagittal": ((1, 0),)}[direction]

    def f(system):
        waves = [system.wavelength] if wavelengths is None else list(wavelengths)
        w = np.ones(len(waves)) if weights is None else np.asarray(weights, float)
        out = []
        for fd in lo._fields(system, fields):
            acc, origin = np.zeros(len(dirs), complex), None
            for wl, wk in zip(waves, w):
                s = system if wl == system.wavelength else system.with_wavelength(wl)
                pup = s.pupil(fd, pupil_N)
                shift = frequency*wl/pup.NA
                otf = np.array([_otf(pup, (shift*ex, shift*ey), N) for ex, ey in dirs])
                if lateral_colour and len(waves) > 1:
                    chief = s._image_hits(s.trace_pupil(fd, 0.0, 0.0))[0][0][:2]
                    origin = chief if origin is None else origin
                    otf = otf*np.exp(-2j*np.pi*frequency*np.array(dirs) @ (chief - origin))
                acc += wk*otf
            out.append(np.abs(acc)/np.sum(w))
        return np.array(out).T.ravel()

    return Quantity(f, name="mtf")
