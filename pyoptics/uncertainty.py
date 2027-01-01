"""Measurement uncertainty and the decision to accept or reject a part.

Uncertainty budget
------------------
`Budget` follows the Guide to the Expression of Uncertainty in Measurement
(GUM): the result is y = f(x1, x2, ...), every input has a standard
uncertainty u_i, and with the sensitivities c_i = df/dx_i ::

    u(y)**2 = sum_i (c_i u_i)**2 + 2 sum_{i<j} c_i c_j u_i u_j r_ij.

The expanded uncertainty U = k u covers the true value with the chosen
probability; k follows from the effective degrees of freedom (Welch and
Satterthwaite). `Budget.monte_carlo()` propagates the full distributions
instead (GUM Supplement 1).

Is the instrument good enough?
------------------------------
`gauge_rr()` separates the scatter of repeated measurements of several
parts by several operators into repeatability, reproducibility and the real
variation of the parts (analysis of variance).

Decisions
---------
A part is accepted if its *measured* value lies inside the limits.
`acceptance_risk()` gives the fraction of bad parts accepted (consumer's
risk) and of good parts rejected (producer's risk), for a normal
production spread and a normal measurement error, and with a guard band
that narrows the limits.

References
----------
JCGM 100:2008, Evaluation of measurement data: Guide to the expression of
uncertainty in measurement (GUM); JCGM 101:2008, Supplement 1, Propagation
of distributions using a Monte Carlo method; JCGM 106:2012, The role of
measurement uncertainty in conformity assessment.

ISO 14253-1, Geometrical product specifications: Decision rules for
verifying conformity or nonconformity with specifications.
"""

import numpy as np
from scipy import stats
from scipy.special import ndtr


# standard deviation of a distribution over its half width
_DIVISOR = {"normal": 1.0, "rectangular": np.sqrt(3), "triangular": np.sqrt(6), "arcsine": np.sqrt(2)}


class Input:
    """An input quantity.

    Parameters
    ----------
    value : number
    width : number
        Standard uncertainty for a normal distribution, half width for the
        others.
    distribution : {"normal", "rectangular", "triangular", "arcsine"}, optional
    dof : number, optional
        Degrees of freedom of the uncertainty (n - 1 for the mean of n
        readings, inf if it is known).
    """

    def __init__(self, value, width, distribution="normal", dof=np.inf):
        if distribution not in _DIVISOR:
            raise ValueError(f"unknown distribution {distribution!r}")
        self.value, self.width, self.distribution, self.dof = value, width, distribution, dof

    @classmethod
    def from_readings(cls, readings):
        """Mean of repeated readings, with the standard uncertainty of the
        mean (type A)."""
        r = np.asarray(readings, dtype=float)
        return cls(r.mean(), r.std(ddof=1)/np.sqrt(r.size), dof=r.size - 1)

    @property
    def u(self):
        """Standard uncertainty."""
        return self.width/_DIVISOR[self.distribution]

    def sample(self, n, rng):
        """n random values from the distribution of the input."""

        if self.distribution == "normal":
            t = rng.standard_normal(n) if np.isinf(self.dof) else rng.standard_t(self.dof, n)
        elif self.distribution == "rectangular":
            t = rng.uniform(-1, 1, n)
        elif self.distribution == "triangular":
            t = rng.uniform(-0.5, 0.5, n) + rng.uniform(-0.5, 0.5, n)
        else:
            t = np.sin(rng.uniform(-np.pi, np.pi, n))
        return self.value + self.width*t


class Budget:
    """Uncertainty budget of a result that is a function of several inputs.

    Parameters
    ----------
    model : callable
        Function of the inputs, by keyword; must accept arrays for
        `monte_carlo()`.
    inputs : dict
        Name -> Input.
    correlations : dict, optional
        (name, name) -> correlation coefficient.
    """

    def __init__(self, model, inputs, correlations=None):
        self.model, self.inputs = model, dict(inputs)
        self.correlations = dict(correlations or {})

    @property
    def value(self):
        """Value of the model at the best estimates."""

        return self.model(**{k: q.value for k, q in self.inputs.items()})

    def sensitivities(self):
        """Name -> dy/dx, by central differences over +-u."""
        x = {k: q.value for k, q in self.inputs.items()}
        out = {}
        for k, q in self.inputs.items():
            h = q.u if q.u > 0 else 1e-6*max(abs(q.value), 1.0)
            out[k] = (self.model(**{**x, k: q.value + h}) - self.model(**{**x, k: q.value - h}))/(2*h)
        return out

    def contributions(self):
        """Name -> absolute value of c u, in the unit of the result."""
        c = self.sensitivities()
        return {k: abs(c[k])*q.u for k, q in self.inputs.items()}

    @property
    def u(self):
        """Combined standard uncertainty."""
        c = self.sensitivities()
        v = sum((c[k]*q.u)**2 for k, q in self.inputs.items())
        v += 2*sum(r*c[a]*c[b]*self.inputs[a].u*self.inputs[b].u for (a, b), r in self.correlations.items())
        return np.sqrt(v)

    @property
    def dof(self):
        """Effective degrees of freedom (Welch and Satterthwaite)."""
        s = sum(v**4/self.inputs[k].dof for k, v in self.contributions().items())
        return np.inf if s == 0 else self.u**4/s

    def expanded(self, probability=0.95):
        """Expanded uncertainty and the coverage factor k."""
        p = 0.5*(1 + probability)
        k = stats.norm.ppf(p) if np.isinf(self.dof) else stats.t.ppf(p, self.dof)
        return k*self.u, k

    def monte_carlo(self, n=200000, rng=None):
        """Samples of the result from the full distributions of the inputs
        (uncorrelated inputs only)."""
        if self.correlations:
            raise NotImplementedError("correlated inputs")
        rng = np.random.default_rng() if rng is None else rng
        return self.model(**{k: q.sample(n, rng) for k, q in self.inputs.items()})

    def table(self, unit=1.0):
        """The budget as text, contributions times `unit`."""
        c = self.contributions()
        total = self.u**2
        lines = ["{:24s}{:>12s}{:>14s}{:>10s}".format("input", "u(x)", "contribution", "share")]
        for k in sorted(c, key=lambda k: -c[k]):
            lines.append("{:24s}{:12.3g}{:14.3g}{:9.0f} %".format(k, self.inputs[k].u, c[k]*unit, 100*c[k]**2/total))
        lines.append("{:24s}{:>12s}{:14.3g}".format("combined", "", self.u*unit))
        return "\n".join(lines)


def gauge_rr(data):
    """Repeatability and reproducibility from a crossed study.

    Parameters
    ----------
    data : array (parts, operators, repeats)

    Returns
    -------
    dict
        Standard deviations "repeatability", "reproducibility" (operators and
        their interaction with the parts), "gauge" (both), "parts" and "total",
        and "ndc", the number of classes of parts the gauge can distinguish,
        1.41 parts/gauge.
    """

    d = np.asarray(data, dtype=float)
    p, o, r = d.shape
    m = d.mean()
    mp, mo, mc = d.mean(axis=(1, 2)), d.mean(axis=(0, 2)), d.mean(axis=2)
    ms_p = o*r*np.sum((mp - m)**2)/(p - 1)
    ms_o = p*r*np.sum((mo - m)**2)/(o - 1)
    ms_po = r*np.sum((mc - mp[:, None] - mo[None] + m)**2)/((p - 1)*(o - 1))
    ms_e = np.sum((d - mc[..., None])**2)/(p*o*(r - 1))
    v_e = ms_e
    v_po = max((ms_po - ms_e)/r, 0.0)
    v_o = max((ms_o - ms_po)/(p*r), 0.0)
    v_p = max((ms_p - ms_po)/(o*r), 0.0)
    gauge = np.sqrt(v_e + v_o + v_po)

    return {"repeatability": np.sqrt(v_e), "reproducibility": np.sqrt(v_o + v_po), "gauge": gauge,
            "parts": np.sqrt(v_p), "total": np.sqrt(gauge**2 + v_p), "ndc": 1.41*np.sqrt(v_p)/gauge}


def acceptance_risk(spread, u, limits=(-1.0, 1.0), guard=0.0, mean=0.0, n=4001):
    """Risks of accepting parts by measurement.

    Parameters
    ----------
    spread : number
        Standard deviation of the true values of the production.
    u : number
        Standard uncertainty of a measurement.
    limits : pair, optional
        Specification.
    guard : number, optional
        Width of the guard band by which both limits are moved inwards.
    mean : number, optional
        Mean of the production.
    n : int, optional
        Integration points.

    Returns
    -------
    dict
        Fractions of the production: "consumer" (bad and accepted),
        "producer" (good and rejected), "accepted", "bad".
    """

    lo, hi = limits
    t = np.linspace(mean - 8*spread, mean + 8*spread, n)
    # put the limits onto cell borders by integrating with the exact weight of each cell
    edges = np.unique(np.concatenate([t, [lo, hi]]))
    w = np.diff(ndtr((edges - mean)/spread))
    c = 0.5*(edges[1:] + edges[:-1])
    if u > 0:
        acc = np.clip(ndtr((hi - guard - c)/u) - ndtr((lo + guard - c)/u), 0, 1)
    else:
        acc = ((c > lo + guard) & (c < hi - guard)).astype(float)
    good = (c > lo) & (c < hi)

    return {"consumer": float(np.sum(w*acc*~good)), "producer": float(np.sum(w*(1 - acc)*good)),
            "accepted": float(np.sum(w*acc)), "bad": float(np.sum(w*~good))}
