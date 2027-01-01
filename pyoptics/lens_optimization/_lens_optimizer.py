"""`LensOptimizer`: optimization of curvatures, distances and aspheres in stages
of growing aperture and field.
"""

import copy
from collections import namedtuple

import numpy as np

from ..raytrace import CoordinateBreak, IdealLens
from ._configurations import configure
from ..utils import keyword_options


OptimizationResult = namedtuple("OptimizationResult", ["system", "cost", "stages", "success"])

OptimizationResult.__doc__ = """Result of LensOptimizer.run(): the optimized
system (at the full aperture and field), the final cost (half the sum of
squares of the residuals), per stage (aperture fraction, field fraction,
cost, function evaluations) and whether the last stage converged."""


class LensOptimizer:
    """Least squares optimization of curvatures and thicknesses.

    Parameters
    ----------
    system : raytrace.System
        Starting system (copied).
    operands : sequence of callables
        Functions of the system that return residuals (see the factories
        of this module).
    curvatures : sequence of int, optional
        Indices of the surfaces whose curvature varies. Default: all
        refracting and reflecting surfaces (stops and dummy surfaces that do
        not change the medium, ideal lenses and coordinate breaks stay).
    thicknesses : sequence of int, optional
        Indices of the surfaces whose thickness (to the next surface) varies.
        Default: all air spaces, except the solved one.
    object_distance : bool, optional
        Vary the object distance (finite objects).
    length : number, optional
        Keep the distance from object (finite objects; else the first vertex)
        to image at this value by solving the thickness of surface `solve`.
    solve : int, optional
        Surface whose thickness is solved for the length (default: the last
        one, the image distance).
    object_na : number, optional
        Keep the object space NA ``n*|u|`` of the paraxial marginal ray (finite
        objects) by setting the semi diameter of the stop.
    aspheres : sequence of int, optional
        Surfaces whose aspheric coefficients vary (even aspheres, see
        `raytrace.Surface`).
    asphere_orders : sequence of int, optional
        Powers of r that vary on these surfaces (default r**4 and r**6).
        Internally the variables are the sags A_k r**k at the rim of the
        paraxial full field beam.
    configurations : sequence of dict or callable, optional
        Overrides of several configurations (see `configure()`: object
        distances, wavelengths, fixed air spaces of a zoom...). The
        residuals of all operands in all configurations make the merit
        function; the variables are shared. Thicknesses that a
        configuration overrides are no default variables.
    configuration_weights : sequence, optional
        Weight of each configuration (default 1).
    """

    @keyword_options
    def __init__(self, system, operands, curvatures=None, thicknesses=None, object_distance=False,
                 *, length=None, solve=-1, object_na=None, aspheres=(), asphere_orders=(4, 6),
                 configurations=None, configuration_weights=None):
        self.system = system.copy()
        self.operands = list(operands)
        self.configurations = None if configurations is None else list(configurations)
        n_conf = 1 if configurations is None else len(self.configurations)
        self.configuration_weights = (np.ones(n_conf) if configuration_weights is None
                                      else np.asarray(configuration_weights, float))
        S = self.system.surfaces
        self.solve = solve % len(S)
        overridden = {k % len(S) for o in (self.configurations or ()) if isinstance(o, dict)
                      for k in o if isinstance(k, (int, np.integer))}
        if curvatures is None:
            n = self.system.n
            curvatures = [i for i, s in enumerate(S)
                          if not isinstance(s, (IdealLens, CoordinateBreak))
                          and (s.mirror or n[i] != n[i + 1])]
        if thicknesses is None:
            n = self.system.n
            thicknesses = [i for i in range(len(S))
                           if self.system._is_gap(n[i + 1]) and i != self.solve
                           and i not in overridden]
        self.curvatures = list(curvatures)
        self.thicknesses = list(thicknesses)
        self.vary_object_distance = object_distance
        self.length = length
        self.object_na = object_na
        self.field_scale = 1.0
        self.na_scale = 1.0
        self._max_field = self.system.max_field
        self._apply(self.system)
        # aspheric coefficients as sags at the rim of the full beam:
        p = self.system.paraxial()
        rim = np.abs(p.marginal[:, 0]) + np.abs(p.chief[:, 0])
        self.aspheres = [(i, k, rim[i]) for i in aspheres for k in asphere_orders]
        for i in aspheres:
            a = list(S[i].aspheric) + [0.0]*(max(asphere_orders)//2 - 1 - len(S[i].aspheric))
            S[i].aspheric = tuple(a)

    @property
    def x(self):
        """Current values of the variables."""

        S = self.system.surfaces
        x = [S[i].c for i in self.curvatures] + [S[i].thickness for i in self.thicknesses]
        if self.vary_object_distance:
            x.append(self.system.object_distance)
        x += [S[i].aspheric[k//2 - 2]*r**k for i, k, r in self.aspheres]

        return np.array(x)

    def _scales(self):
        S = self.system.surfaces
        c = np.array([abs(S[i].c) for i in self.curvatures])
        c_scale = np.full(len(c), max(np.median(c), 1e-12) if len(c) else 1.0)
        t = np.array([abs(S[i].thickness) for i in self.thicknesses]
                     + ([self.system.object_distance] if self.vary_object_distance else []))
        t_scale = np.full(len(t), max(np.median(t), 1e-12) if len(t) else 1.0)
        a_scale = np.full(len(self.aspheres), 100*self.system.wavelength)

        return np.concatenate([c_scale, t_scale, a_scale])

    def _apply(self, system):
        """Solves and stage scaling."""

        system.max_field = self._max_field*self.field_scale
        system._stage = (self.na_scale, self.field_scale)
        if self.length is not None:
            S = system.surfaces
            others = sum(abs(s.thickness) for i, s in enumerate(S) if i != self.solve)
            start = 0.0 if system.infinite_object else system.object_distance
            S[self.solve].thickness = (self.length - start - others)*system.sigma[self.solve + 1]
        if self.object_na is not None:
            u = self.na_scale*self.object_na/system.n_object
            ys, _ = system._paraxial_trace(u*system.object_distance, u)
            system.surfaces[system.stop_index].semi_diameter = abs(ys[system.stop_index])

        return system

    def system_at(self, x):
        """Copy of the system with the variables x.

        Parameters
        ----------
        x : array
            Variables in the order of `x`.

        Returns
        -------
        raytrace.System
        """

        system = copy.deepcopy(self.system)
        system.__dict__.pop("_operand_cache", None)
        S = system.surfaces
        k = 0
        for i in self.curvatures:
            S[i].R = 1/x[k] if x[k] != 0 else np.inf
            k += 1
        for i in self.thicknesses:
            S[i].thickness = x[k]
            k += 1
        if self.vary_object_distance:
            system.object_distance = x[k]
            k += 1
        for i, order, r in self.aspheres:
            a = list(S[i].aspheric)
            a[order//2 - 2] = x[k]/r**order
            S[i].aspheric = tuple(a)
            k += 1

        return self._apply(system)

    def residuals(self, x=None):
        """All operand residuals at x (default: the current variables).

        Parameters
        ----------
        x : array, optional
            Variables.

        Returns
        -------
        array
        """

        system = self.system_at(self.x if x is None else x)
        out = []
        with np.errstate(all="ignore"):
            for w, s in zip(self.configuration_weights, self.configuration_systems(system)):
                out += [w*np.atleast_1d(op(s)) for op in self.operands]

        return np.concatenate(out)

    def configuration_systems(self, system=None):
        """The configurations of a system (default: the current one), with
        the solves of the optimizer applied in each.

        Parameters
        ----------
        system : raytrace.System, optional

        Returns
        -------
        list of raytrace.System
            [system] without configurations.
        """

        system = self.system if system is None else system
        if self.configurations is None:
            return [system]

        out = []
        for o in self.configurations:
            s = self._apply(configure(system, o))
            if isinstance(o, dict) and "max_field" in o:
                s.max_field = o["max_field"]*self.field_scale
            out.append(s)

        return out

    def jacobian(self, x=None):
        """Jacobian of `residuals()`: analytic derivatives of the real ray
        trace (`ray_derivatives`) for the operands that support them,
        central differences for the others.

        Parameters
        ----------
        x : array, optional
            Variables (default: the current ones).

        Returns
        -------
        (residuals, variables) array
        """

        from ..ray_derivatives import Linearization

        x = self.x if x is None else np.asarray(x, float)
        steps = 1e-5*self._scales()
        n_conf = 1 if self.configurations is None else len(self.configurations)
        out = []
        for c, w in zip(range(n_conf), self.configuration_weights):
            lin = Linearization(lambda xx, c=c: self.configuration_systems(self.system_at(xx))[c],
                                x, steps)
            out += [w*lin.jacobian(op)[1] for op in self.operands]

        return np.concatenate(out)

    def cost(self):
        """Half the sum of squares of the residuals of the current system."""

        return 0.5*np.sum(self.residuals()**2)

    def run(self, stages=((1.0, 1.0),), max_nfev=100, **kwargs):
        """Optimize, in stages of growing aperture and field.

        Parameters
        ----------
        stages : sequence of (aperture_fraction, field_fraction), optional
            Fractions of object_na and of the maximum field per stage
            (default: one stage at the full values). The aperture fraction
            needs object_na.
        max_nfev : int, optional
            Function evaluations per stage (without those of the Jacobian).
        **kwargs
            Passed to scipy.optimize.least_squares (e.g. x_scale="jac"
            instead of the default scales: the median curvature and
            thickness, 100 wavelengths for the aspheric sags).
            jac="analytic" uses `jacobian()` (analytic derivatives of the
            real ray trace; faster for many variables and ray traced
            operands, see "When analytic Jacobians pay off" in
            `ray_derivatives`).

        Returns
        -------
        OptimizationResult
        """

        from scipy.optimize import least_squares

        log = []
        r = None
        for na_scale, field_scale in stages:
            self.na_scale, self.field_scale = na_scale, field_scale
            options = dict(x_scale=self._scales(), max_nfev=max_nfev)
            options.update(kwargs)
            if options.get("jac") == "analytic":
                options["jac"] = self.jacobian
            r = least_squares(self.residuals, self.x, **options)
            self.system = self.system_at(r.x)
            log.append((na_scale, field_scale, r.cost, r.nfev))
        self.na_scale, self.field_scale = 1.0, 1.0
        self.system = self._apply(self.system)
        self.system.__dict__.pop("_stage", None)

        return OptimizationResult(self.system.copy(), self.cost(), log,
                                  bool(r.success) if r is not None else True)
