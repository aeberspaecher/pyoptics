"""Variables of `DampedLeastSquares`.
"""

import numpy as np

from ..raytrace import CoordinateBreak, IdealLens
from ._glass_choice import _model_glass
from ._helpers import _length_scale, _uncached


# --- variables -------------------------------------------------------------

class Variable:
    """A scalar parameter of a system that the optimizer may change.

    Subclasses implement `get()` and `set()` (in place) and give a typical
    size of a change (`typical()`), which scales the variable for the
    damping and sets the finite difference step. `perturbed()` returns the
    system with the variable changed by h; for curvatures, air spaces and
    glasses it uses the tolerance sensitivities of `raytrace.System`.

    Parameters
    ----------
    bounds : (lower, upper), optional
        Limits of the value (None: unlimited). A step is cut back to the
        limits.
    """

    name = "variable"

    def __init__(self, bounds=(None, None)):
        self.bounds = tuple(bounds)

    def get(self, system):
        """Value of the variable in the system."""

        raise NotImplementedError

    def set(self, system, value):
        """Set the value (in place)."""

        raise NotImplementedError

    def typical(self, system):
        """Typical change of the value (scale of the variable)."""

        return 1.0

    def perturbed(self, system, h):
        """Copy of the system with the value changed by h."""

        other = _uncached(system)
        self.set(other, self.get(system) + h)

        return other

    def clip(self, value):
        """The value limited to the bounds."""

        lo, hi = self.bounds
        if lo is not None:
            value = max(value, lo)
        if hi is not None:
            value = min(value, hi)

        return value

    def __repr__(self):
        return "{}({})".format(type(self).__name__, self.name)


class Curvature(Variable):
    """Curvature 1/R of a surface (sensitivity:
    `System.with_radius_change()`): the vertex curvature, of a Q-bfs or
    Q-con surface the curvature of its base sphere (R), which is what
    `set()` changes."""

    def __init__(self, surface, bounds=(None, None)):
        super().__init__(bounds)
        self.surface = surface
        self.name = "c{}".format(surface)

    def get(self, system):
        R = system.surfaces[self.surface].R

        return 0.0 if np.isinf(R) else 1/R

    def set(self, system, value):
        system.surfaces[self.surface].R = 1/value if value != 0 else np.inf

    def typical(self, system):
        return 1/_length_scale(system)

    def perturbed(self, system, h):
        c = self.get(system)
        if c != 0 and c + h != 0:
            other = system.with_radius_change(self.surface, 1/(c + h) - 1/c)
            other.__dict__.pop("_operand_cache", None)
            return other

        return super().perturbed(system, h)


class CurvatureX(Variable):
    """Curvature 1/R_x of the x-z section of a `raytrace.ToroidalSurface`
    or `raytrace.BiconicSurface` (cylinder and toric powers; the y-z
    section is `Curvature`). Analytic with ``jac="analytic"``."""

    def __init__(self, surface, bounds=(None, None)):
        super().__init__(bounds)
        self.surface = surface
        self.name = "cx{}".format(surface)

    def get(self, system):
        R = system.surfaces[self.surface].R_x

        return 0.0 if np.isinf(R) else 1/R

    def set(self, system, value):
        system.surfaces[self.surface].R_x = 1/value if value != 0 else np.inf

    def typical(self, system):
        return 1/_length_scale(system)


class ConicX(Variable):
    """Conic constant conic_x of the x-z section of a
    `raytrace.BiconicSurface`."""

    def __init__(self, surface, bounds=(None, None)):
        super().__init__(bounds)
        self.surface = surface
        self.name = "Kx{}".format(surface)

    def get(self, system):
        return system.surfaces[self.surface].conic_x

    def set(self, system, value):
        system.surfaces[self.surface].conic_x = value

    def typical(self, system):
        return 1.0


class Thickness(Variable):
    """Axial thickness behind a surface (glass or air). All surfaces behind
    it move with it."""

    def __init__(self, surface, bounds=(None, None)):
        super().__init__(bounds)
        self.surface = surface
        self.name = "t{}".format(surface)

    def get(self, system):
        return system.surfaces[self.surface].thickness

    def set(self, system, value):
        system.surfaces[self.surface].thickness = value

    def typical(self, system):
        return 0.1*_length_scale(system)


class AirSpace(Variable):
    """Position of a lens (surfaces first...last) between its neighbours:
    the air space in front of it, with the air space behind it shrinking by
    the same amount, so that the length stays (sensitivity:
    `System.with_axial_shift()`). The value is the thickness behind surface
    first - 1."""

    def __init__(self, first, last, bounds=(None, None)):
        super().__init__(bounds)
        if first < 1:
            raise ValueError("The lens needs a surface in front of it.")
        self.first, self.last = first, last
        self.name = "shift{}-{}".format(first, last)

    def get(self, system):
        return system.surfaces[self.first - 1].thickness

    def set(self, system, value):
        dz = value - self.get(system)
        system.surfaces[self.first - 1].thickness += dz
        system.surfaces[self.last].thickness -= dz

    def typical(self, system):
        return 0.1*_length_scale(system)

    def perturbed(self, system, h):
        other = system.with_axial_shift(self.first, self.last, h)
        other.__dict__.pop("_operand_cache", None)

        return other


class ObjectDistance(Variable):
    """Distance of a finite object in front of the first vertex."""

    name = "object_distance"

    def get(self, system):
        return system.object_distance

    def set(self, system, value):
        system.object_distance = value

    def typical(self, system):
        return 0.1*_length_scale(system)


class Conic(Variable):
    """Conic constant of a surface."""

    def __init__(self, surface, bounds=(None, None)):
        super().__init__(bounds)
        self.surface = surface
        self.name = "K{}".format(surface)

    def get(self, system):
        return system.surfaces[self.surface].conic

    def set(self, system, value):
        system.surfaces[self.surface].conic = value

    def typical(self, system):
        return 1.0


class Aspheric(Variable):
    """Even aspheric coefficient A_order (of r**order) of a surface, as the
    sag A r**order at the radius `rim` (the variable is a length, which is
    better scaled than the coefficient)."""

    def __init__(self, surface, order, rim, bounds=(None, None)):
        super().__init__(bounds)
        if order < 4 or order % 2:
            raise ValueError("Even orders from 4.")
        self.surface, self.order, self.rim = surface, order, rim
        self.name = "A{}_{}".format(order, surface)

    def _coefficients(self, system):
        a = list(system.surfaces[self.surface].aspheric)
        k = self.order//2 - 2

        return a + [0.0]*(k + 1 - len(a)), k

    def get(self, system):
        a, k = self._coefficients(system)

        return a[k]*self.rim**self.order

    def set(self, system, value):
        a, k = self._coefficients(system)
        a[k] = value/self.rim**self.order
        system.surfaces[self.surface].aspheric = tuple(a)

    def typical(self, system):
        return 100*system.wavelength


class Tilt(Variable):
    """Tilt angle (radians) of a surface about its local x, y or z axis
    (`raytrace.Surface.tilt`), e.g. of the mirrors of an off-axis system
    (notebook 438, off-axis mirrors and nodal aberrations)."""

    def __init__(self, surface, axis=0, bounds=(None, None)):
        super().__init__(bounds)
        self.surface, self.axis = surface, int(axis)
        self.name = "tilt{}_{}".format("xyz"[self.axis], surface)

    def get(self, system):
        return system.surfaces[self.surface].tilt[self.axis]

    def set(self, system, value):
        t = list(system.surfaces[self.surface].tilt)
        t[self.axis] = float(value)
        system.surfaces[self.surface].tilt = tuple(t)

    def typical(self, system):
        return 1e-2


class Decenter(Variable):
    """Decentre of a surface in x (axis 0) or y (axis 1)
    (`raytrace.Surface.decenter`)."""

    def __init__(self, surface, axis=1, bounds=(None, None)):
        super().__init__(bounds)
        self.surface, self.axis = surface, int(axis)
        self.name = "dec{}_{}".format("xy"[self.axis], surface)

    def get(self, system):
        return system.surfaces[self.surface].decenter[self.axis]

    def set(self, system, value):
        d = list(system.surfaces[self.surface].decenter)
        d[self.axis] = float(value)
        system.surfaces[self.surface].decenter = tuple(d)

    def typical(self, system):
        return 1e-2*_length_scale(system)


class ImageTilt(Variable):
    """Tilt (radians) of the image plane about its x, y or z axis
    (`raytrace.System.image_tilt`)."""

    def __init__(self, axis=0, bounds=(None, None)):
        super().__init__(bounds)
        self.axis = int(axis)
        self.name = "image_tilt{}".format("xyz"[self.axis])

    def get(self, system):
        return system.image_tilt[self.axis]

    def set(self, system, value):
        t = list(system.image_tilt)
        t[self.axis] = float(value)
        system.image_tilt = tuple(t)

    def typical(self, system):
        return 1e-2


class ZernikeTerm(Variable):
    """Coefficient c_j of the Zernike departure of a
    `raytrace.ZernikeSurface` (length units): freeform terms."""

    def __init__(self, surface, j, bounds=(None, None)):
        super().__init__(bounds)
        self.surface, self.j = surface, int(j)
        self.name = "Z{}_{}".format(self.j, surface)

    def get(self, system):
        return dict(system.surfaces[self.surface].zernike).get(self.j, 0.0)

    def set(self, system, value):
        system.surfaces[self.surface].set_zernike({self.j: value})

    def typical(self, system):
        return 100*system.wavelength


def zernike_terms(system, surfaces, terms, bounds=(None, None)):
    """`ZernikeTerm` variables for several terms on several surfaces.

    Parameters
    ----------
    system : raytrace.System
        Only used to check that the surfaces are Zernike surfaces.
    surfaces : sequence of int
    terms : sequence of int
        Zernike indices (in the ordering of each surface).
    bounds : optional

    Returns
    -------
    list of ZernikeTerm
    """

    from ..raytrace import ZernikeSurface

    for i in surfaces:
        if not isinstance(system.surfaces[i], ZernikeSurface):
            raise TypeError("Surface {} is not a ZernikeSurface.".format(i))

    return [ZernikeTerm(i, j, bounds) for i in surfaces for j in terms]


class DiffractivePhase(Variable):
    """Phase coefficient A_k of a `raytrace.DiffractiveSurface` (of
    rho**(2k)), as the phase A_k (rim/norm_radius)**(2k) in radians at the
    radius `rim`. k = 1 is the diffractive power, k = 2, 3, ... act like
    aspheric terms (scaled with the wavelength).

    Parameters
    ----------
    surface : int
        Index of the diffractive surface.
    k : int
        Term of the phase polynomial, 1 for rho**2.
    rim : number
        Radius at which the variable is the phase (e.g. the semi diameter).
    bounds : (lower, upper), optional
    """

    def __init__(self, surface, k, rim, bounds=(None, None)):
        super().__init__(bounds)
        if k < 1:
            raise ValueError("k counts from 1 (the rho**2 term).")
        self.surface, self.k, self.rim = surface, int(k), float(rim)
        self.name = "phi{}_{}".format(2*self.k, surface)

    def _coefficients(self, system):
        a = list(system.surfaces[self.surface].phase)

        return a + [0.0]*(self.k - len(a))

    def _scale(self, system):
        return (self.rim/system.surfaces[self.surface].norm_radius)**(2*self.k)

    def get(self, system):
        return self._coefficients(system)[self.k - 1]*self._scale(system)

    def set(self, system, value):
        a = self._coefficients(system)
        a[self.k - 1] = value/self._scale(system)
        system.surfaces[self.surface].phase = tuple(a)

    def typical(self, system):
        return 20*2*np.pi


def diffractive(surface, rim, terms=(1, 2), bounds=(None, None)):
    """Phase variables of a diffractive surface: [DiffractivePhase(surface,
    k, rim) for k in terms] (default: power and the rho**4 term).

    Parameters
    ----------
    surface : int
    rim : number
        Radius at which the variables are phases in radians.
    terms : sequence of int, optional
    bounds : (lower, upper), optional

    Returns
    -------
    list of Variable
    """

    return [DiffractivePhase(surface, k, rim, bounds) for k in terms]


class GlassIndex(Variable):
    """Index n_d of the model glass (n_d, V_d) behind a surface. The Abbe
    number stays, so the dispersion n_F - n_C = (n_d - 1)/V_d changes a
    little with n_d; the sensitivity is close to that of
    `System.with_index_change()`."""

    def __init__(self, surface, bounds=(1.45, 2.0)):
        super().__init__(bounds)
        self.surface = surface
        self.name = "n{}".format(surface)

    def get(self, system):
        return _model_glass(system.surfaces[self.surface])[0]

    def set(self, system, value):
        s = system.surfaces[self.surface]
        s.material = (float(value), _model_glass(s)[1])
        s.n_after = None

    def typical(self, system):
        return 0.05


class GlassAbbe(Variable):
    """Abbe number V_d of the model glass (n_d, V_d) behind a surface."""

    def __init__(self, surface, bounds=(18.0, 90.0)):
        super().__init__(bounds)
        self.surface = surface
        self.name = "V{}".format(surface)

    def get(self, system):
        return _model_glass(system.surfaces[self.surface])[1]

    def set(self, system, value):
        s = system.surfaces[self.surface]
        s.material = (_model_glass(s)[0], float(value))
        s.n_after = None

    def typical(self, system):
        return 5.0


def glass(surface, n_bounds=(1.45, 2.0), V_bounds=(18.0, 90.0)):
    """Both variables of the model glass behind a surface: [GlassIndex,
    GlassAbbe]. Keep it on the glass map with `glass_map_constraint()` and
    replace it by a real glass with `DampedLeastSquares.snap_glasses()`.

    Parameters
    ----------
    surface : int
        Surface behind which the glass starts (its material must be a
        model glass (n_d, V_d)).
    n_bounds, V_bounds : (lower, upper), optional

    Returns
    -------
    list of Variable
    """

    return [GlassIndex(surface, n_bounds), GlassAbbe(surface, V_bounds)]


def curvatures(system, surfaces=None, bounds=(None, None)):
    """Curvature variables of all refracting and reflecting surfaces (or of
    `surfaces`)."""

    if surfaces is None:
        n = system.n
        surfaces = [i for i, s in enumerate(system.surfaces)
                    if not isinstance(s, (IdealLens, CoordinateBreak))
                    and (s.mirror or n[i] != n[i + 1])]

    return [Curvature(i, bounds) for i in surfaces]


def air_spaces(system, bounds=(None, None), image=False):
    """Thickness variables of the air spaces between the lenses (and of the
    image distance with image=True)."""

    n = system.n
    last = len(system.surfaces) - 1

    return [Thickness(i, bounds) for i in range(len(system.surfaces))
            if system._is_gap(n[i + 1]) and (image or i != last)]
