"""Several configurations of one lens (zoom, wavelengths, temperature).
"""

import copy

import numpy as np

from ._helpers import _drop_cache, _uncached
from ._solves import solve_entrance_pupil
from ._variables import Variable


def configure(system, overrides):
    """Copy of a system with the overrides of one configuration.

    Parameters
    ----------
    system : raytrace.System
    overrides : dict or callable
        A callable changes the copy in place (anything, e.g. the indices
        at another temperature). A dict may hold:

        - int i: the thickness behind surface i (-1: the image distance),
        - "object_distance", "wavelength", "max_field" (field angle or
          object height), "n_object",
        - "entrance_pupil_radius": the semi diameter of the stop for this
          paraxial entrance pupil radius,
        - "stop_semi_diameter",
        - "surfaces": {i: {attribute: value}} for anything else on a
          surface (material, conic, semi_diameter, tilt...),
        - "apply": a callable as above, called last.

    Returns
    -------
    raytrace.System
    """

    s = _uncached(system)
    if callable(overrides):
        overrides(s)
        return s
    for key, value in overrides.items():
        if isinstance(key, (int, np.integer)):
            s.surfaces[key].thickness = value
        elif key in ("object_distance", "wavelength", "max_field", "n_object"):
            setattr(s, key, value)
        elif key == "surfaces":
            for i, attributes in value.items():
                for name, v in attributes.items():
                    setattr(s.surfaces[i], name, v)
        elif key not in ("entrance_pupil_radius", "stop_semi_diameter", "apply"):
            raise ValueError("Unknown override {!r}.".format(key))
    if "stop_semi_diameter" in overrides:
        s.surfaces[s.stop_index].semi_diameter = overrides["stop_semi_diameter"]
    if "entrance_pupil_radius" in overrides:
        solve_entrance_pupil(overrides["entrance_pupil_radius"])(s)
    if "apply" in overrides:
        overrides["apply"](s)

    return s


class MultiConfiguration:
    """Several configurations of one lens (zoom positions, object
    distances, wavelength bands, temperatures), optimized together by
    `DampedLeastSquares`.

    Parameters
    ----------
    systems : sequence of raytrace.System
        One system per configuration (copied). They should have the same
        surfaces; what differs between them is up to the caller (see
        `from_overrides()` and `from_zoom()`).
    weights : sequence, optional
        Weight of each configuration in the merit function (multiplies the
        residuals of the operands that are evaluated in it; default 1).
    names : sequence of str, optional
        Names of the configurations (for reports).
    """

    def __init__(self, systems, weights=None, names=None):
        self.configs = [_uncached(s) for s in systems]
        if not self.configs:
            raise ValueError("Give at least one configuration.")
        n = len(self.configs)
        self.weights = np.ones(n) if weights is None else np.asarray(weights, float)
        if len(self.weights) != n:
            raise ValueError("One weight per configuration.")
        self.names = (["config {}".format(k + 1) for k in range(n)] if names is None
                      else list(names))

    @classmethod
    def from_overrides(cls, system, overrides, weights=None, names=None):
        """Configurations of one system with overrides (see `configure()`).

        Parameters
        ----------
        system : raytrace.System
        overrides : sequence of dict or callable
            One entry per configuration ({} for the system as it is).
        weights, names : optional
            As for the class.

        Returns
        -------
        MultiConfiguration
        """

        return cls([configure(system, o) for o in overrides], weights, names)

    @classmethod
    def from_zoom(cls, zoom, positions=None, field_angle=None, weights=None):
        """The positions of a `zoom.ZoomLens` as configurations.

        Parameters
        ----------
        zoom : zoom.ZoomLens
        positions : sequence, optional
            Tabulated positions (int) or focal lengths (float, interpolated
            spacings); default: all tabulated positions.
        field_angle : number or sequence, optional
            Maximum field angle per position (default: as in the zoom).
        weights : sequence, optional

        Returns
        -------
        MultiConfiguration
            With the attribute ``zoom_gaps``, the surfaces whose
            thicknesses change with the zoom position.
        """

        positions = list(range(len(zoom))) if positions is None else list(positions)
        angles = np.broadcast_to(np.asarray(field_angle if field_angle is not None else np.nan,
                                            float), (len(positions),))
        systems = [zoom.system(p, field_angle=None if np.isnan(a) else a)
                   for p, a in zip(positions, angles)]
        names = ["f = {:.4g}".format(s.paraxial().efl) for s in systems]
        mc = cls(systems, weights, names)
        mc.zoom_gaps = sorted(zoom.variable)

        return mc

    def __len__(self):
        return len(self.configs)

    def __getitem__(self, k):
        return self.configs[k]

    def __iter__(self):
        return iter(self.configs)

    def copy(self):
        """A copy with its own configurations."""

        other = copy.copy(self)
        other.__dict__.pop("_operand_cache", None)
        other.configs = [_uncached(s) for s in self.configs]
        other.weights = self.weights.copy()
        other.names = list(self.names)

        return other

    def __repr__(self):
        return "MultiConfiguration({})".format(", ".join(self.names))

    def thickness_table(self, surfaces):
        """Thicknesses behind surfaces in every configuration.

        Parameters
        ----------
        surfaces : sequence of int

        Returns
        -------
        dict
            {surface: array of thicknesses, one per configuration}.
        """

        return {i: np.array([s.surfaces[i].thickness for s in self.configs]) for i in surfaces}

    def to_zoom(self, zoom, groups=None):
        """A `zoom.ZoomLens` with the prescription of the first
        configuration and the spacing table of all of them.

        Parameters
        ----------
        zoom : zoom.ZoomLens
            The zoom the configurations came from (its variable surfaces,
            F-numbers and groups are kept; the focal lengths are those of the
            configurations now).
        groups : sequence, optional
            Default: the groups of zoom.

        Returns
        -------
        zoom.ZoomLens
        """

        from ..zoom import ZoomLens

        efl = [s.paraxial().efl for s in self.configs]

        return ZoomLens(self.configs[0], self.thickness_table(sorted(zoom.variable)), efl,
                        zoom.f_numbers, zoom.groups if groups is None else groups)


class Shared(Variable):
    """A variable with the same value in every configuration of a
    `MultiConfiguration` (a curvature, a glass, a fixed air space). Plain
    variables given to `DampedLeastSquares` with a `MultiConfiguration` are
    wrapped in it.

    Parameters
    ----------
    variable : Variable
    """

    def __init__(self, variable):
        super().__init__(variable.bounds)
        self.variable = variable
        self.name = variable.name

    def get(self, system):
        return self.variable.get(system.configs[0])

    def set(self, system, value):
        for s in system.configs:
            self.variable.set(s, value)

    def typical(self, system):
        return self.variable.typical(system.configs[0])

    def perturbed(self, system, h):
        other = copy.copy(system)
        other.__dict__.pop("_operand_cache", None)
        other.configs = [self.variable.perturbed(s, h) for s in system.configs]
        _drop_cache(other)

        return other


class ConfigVariable(Variable):
    """A variable of one configuration only (the air spaces of a zoom at
    one position, the focus of one object distance).

    Parameters
    ----------
    variable : Variable
    config : int
        Index of the configuration.
    """

    def __init__(self, variable, config):
        super().__init__(variable.bounds)
        self.variable = variable
        self.config = config
        self.name = "{}@{}".format(variable.name, config)

    def get(self, system):
        return self.variable.get(system.configs[self.config])

    def set(self, system, value):
        self.variable.set(system.configs[self.config], value)

    def typical(self, system):
        return self.variable.typical(system.configs[self.config])

    def perturbed(self, system, h):
        other = copy.copy(system)
        other.__dict__.pop("_operand_cache", None)
        k = self.config
        other.configs = [self.variable.perturbed(s, h) if j == k else _uncached(s)
                         for j, s in enumerate(system.configs)]

        return other


def per_configuration(variable, configs):
    """One copy of a variable per configuration (`ConfigVariable`).

    Parameters
    ----------
    variable : Variable
    configs : int or sequence of int
        Number of configurations (all of them) or their indices.

    Returns
    -------
    list of ConfigVariable
    """

    configs = range(configs) if isinstance(configs, (int, np.integer)) else configs

    return [ConfigVariable(copy.copy(variable), k) for k in configs]


def _unwrap(variable):
    while isinstance(variable, (Shared, ConfigVariable)):
        variable = variable.variable

    return variable


class in_configs:
    """An operand, solve or constraint function evaluated in some
    configurations of a `MultiConfiguration`, the results concatenated.

    Parameters
    ----------
    function : callable
        function(system) for a single configuration.
    configs : sequence of int, optional
        Indices of the configurations (default: all).
    weighted : bool, optional
        Multiply the results by the weights of the configurations (as for
        operands; `DampedLeastSquares` sets it: True for operands, False for
        constraints).
    """

    def __init__(self, function, configs=None, weighted=True):
        self.function = function
        self.configs = None if configs is None else [int(k) for k in np.atleast_1d(configs)]
        self.weighted = weighted
        self.__name__ = getattr(function, "__name__", "function")

    def which(self, system):
        """Indices of the configurations it is evaluated in."""

        return list(range(len(system.configs))) if self.configs is None else self.configs

    def per_config(self, system):
        """{config: result} (results of solves are None)."""

        out = {}
        for k in self.which(system):
            v = self.function(system.configs[k])
            if v is not None and self.weighted:
                v = system.weights[k]*np.atleast_1d(np.asarray(v, float))
            out[k] = v

        return out

    def __call__(self, system):
        out = [v for v in self.per_config(system).values() if v is not None]
        if not out:
            return None

        return np.concatenate([np.atleast_1d(np.asarray(v, float)) for v in out])

    def with_weighting(self, weighted):
        """A copy that applies the weights of the configurations or not."""

        other = copy.copy(self)
        other.weighted = weighted

        return other
