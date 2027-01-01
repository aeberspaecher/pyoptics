"""The sequential optical system.
"""

import copy

import numpy as np

from ._analysis import AnalysisMixin
from ._base import NM_PER_UNIT, _frame
from ._paraxial import ParaxialMixin
from ._plots import PlotMixin
from ._surfaces import Axicon, CoordinateBreak, IdealLens
from ._trace import TraceMixin
from ..utils import keyword_options


class System(ParaxialMixin, TraceMixin, AnalysisMixin, PlotMixin):
    """Sequential optical system.

    Parameters
    ----------
    surfaces : sequence of Surface
        Surfaces in the order the light meets them. The thickness of the
        last surface is the distance to the image plane.
    stop_index : int
        Index of the aperture stop surface. Its semi_diameter (or
        entrance_pupil_radius) sets the aperture.
    wavelength : number
        Vacuum wavelength in the length unit of the system.
    object_distance : number, optional
        Distance of the object in front of the first vertex, np.inf
        (default) for an object at infinity.
    field_angle : number or pair, optional
        Maximum field angle in radians (object at infinity); used as the
        default field of the methods.
    object_height : number or pair, optional
        Maximum object height (finite object).
    n_object : number, optional
        Refractive index of the object space.
    units : str, optional
        Length unit, one of NM_PER_UNIT ("mm" default).
    entrance_pupil_radius : number, optional
        If given, the semi diameter of the stop is set such that the
        paraxial entrance pupil has this radius.
    ray_aiming : bool, optional
        Aim the rays at the real stop (default) instead of the paraxial
        entrance pupil.
    image_decenter, image_tilt : optional
        Decentre (dx, dy) and tilt (a_x, a_y, a_z) of the image plane
        relative to the final axis frame.
    background : number or callable, optional
        Index (or function n(wavelength_nm)) of a gas that fills the air
        spaces, e.g. the helium or nitrogen purge of lithography lenses.
        Only used by draw(), which outlines spaces of index 1 or of the
        background index as gaps rather than as lenses; the media of the
        trace are those of the surfaces.
    wide_angle : bool, optional
        Field angles near and beyond 90 degrees (fisheye lenses, object at
        infinity): the field is the direction of `field_direction()`,
        rays start on a plane normal to their direction, and the chief ray
        is aimed at the centre of the stop by continuation from the axis in
        steps of at most `wide_angle_step` (an attribute, default 2
        degrees); the other rays start from the linear map of the stop
        around it (see `rays()`). Default False: rays start on the
        paraxial entrance pupil plane.

    The surfaces are copied, later changes to the Surface objects passed in
    do not affect the system.

    Aimed rays are cached (shared by the copies of a system) and returned
    again for the same field, pupil points and state of the system. With
    ``aim_warm_start = True`` (an attribute, default False) the cached rays
    of a changed system are also the start of Newton's method, which saves
    most of the aiming in an optimizer; the aimed rays then depend on the
    history at the level of the convergence tolerance, which finite
    differences with very small steps can resolve.
    """

    aim_warm_start = False

    wide_angle_step = np.radians(2.0)

    @keyword_options
    def __init__(self, surfaces, stop_index, wavelength, object_distance=np.inf, field_angle=0.0,
                 *, object_height=0.0, n_object=1.0, units="mm", entrance_pupil_radius=None,
                 ray_aiming=True, image_decenter=(0.0, 0.0), image_tilt=(0.0, 0.0, 0.0),
                 background=None, wide_angle=False):
        self.surfaces = [copy.copy(s) for s in surfaces]
        self.stop_index = stop_index % len(self.surfaces)
        self.wavelength = wavelength
        self.object_distance = object_distance
        self.max_field = field_angle if np.isinf(object_distance) else object_height
        self.n_object = n_object
        self.units = units
        self.ray_aiming = ray_aiming
        self.image_decenter = tuple(image_decenter)
        self.image_tilt = tuple(image_tilt) + (0.0,)*(3 - len(image_tilt))
        self.background = background
        self.wide_angle = bool(wide_angle)
        if entrance_pupil_radius is not None:
            A = self._ep_matrix()[0]
            self.surfaces[self.stop_index].semi_diameter = abs(entrance_pupil_radius*A)
        if self.surfaces[self.stop_index].semi_diameter is None:
            raise ValueError("The stop needs a semi_diameter (or give entrance_pupil_radius).")

    # bookkeeping:
    def __repr__(self):
        lines = ["System(wavelength={}, stop_index={}, object_distance={}, max_field={})"
                 .format(self.wavelength, self.stop_index, self.object_distance, self.max_field)]
        for i, (s, n) in enumerate(zip(self.surfaces, self.n[1:])):
            lines.append("  {:2d}{} {!r} n'={:.6f}".format(i, "*" if i == self.stop_index else " ",
                                                           s, n))

        return "\n".join(lines)

    def _state_key(self):
        """Hashable snapshot of the system and its surfaces (objects such
        as materials by identity), to cache results that depend on them."""

        def freeze(v):
            if isinstance(v, (tuple, list)):
                return tuple(freeze(x) for x in v)
            if isinstance(v, np.ndarray):
                return (v.shape, v.tobytes())
            if v is None or isinstance(v, (bool, int, float, complex, str, np.number)):
                return v
            return ("id", id(v))

        def state(obj):
            return (type(obj),) + tuple((k, freeze(v)) for k, v in sorted(vars(obj).items())
                                        if not k.startswith("_"))

        return state(self)[:1] + tuple((k, freeze(v)) for k, v in sorted(vars(self).items())
                                       if not k.startswith("_") and k != "surfaces") \
            + tuple(state(s) for s in self.surfaces)

    @property
    def wavelength_nm(self):
        """Vacuum wavelength in nm."""

        return self.wavelength*NM_PER_UNIT[self.units]

    @property
    def n(self):
        """Indices in object space and behind each surface, shape (S + 1,)."""

        if self.__dict__.get("_constants"):
            return self._constants[1]
        n = [self.n_object]
        for s in self.surfaces:
            n.append(s.index(self.wavelength_nm, n[-1]))

        return np.array(n)

    def _is_gap(self, n):
        """Whether a medium of index n is air, vacuum or the background gas
        (no lens), for draw()."""

        gases = [1.0]
        if self.background is not None:
            bg = self.background
            gases.append(float(bg(self.wavelength_nm)) if callable(bg) else float(bg))

        return any(np.isclose(n, g, rtol=0.0, atol=1e-12) for g in gases)

    @property
    def sigma(self):
        """Direction of travel (+1: +z, -1: -z) in object space and behind
        each surface."""

        sigma = [1]
        for s in self.surfaces:
            sigma.append(-sigma[-1] if s.mirror else sigma[-1])

        return np.array(sigma)

    @property
    def vertex_z(self):
        """z positions of the vertices."""

        return np.concatenate([[0.0], np.cumsum([s.thickness for s in self.surfaces[:-1]])])

    @property
    def image_z(self):
        """z position of the image plane."""

        return self.vertex_z[-1] + self.surfaces[-1].thickness

    @property
    def infinite_object(self):
        """True if the object lies at infinity."""

        return np.isinf(self.object_distance)

    def frames(self):
        """Local frames (origin, R) of the surfaces and of the image plane.

        A point q in the local frame of surface i lies at origin + R @ q in
        global coordinates.

        Returns
        -------
        surface_frames : list of (origin, R)
        image_frame : (origin, R)
        """

        if self.__dict__.get("_constants"):  # fixed while rays are aimed
            return self._constants[0]
        o, R = np.zeros(3), np.eye(3)
        frames = []
        for s in self.surfaces:
            if isinstance(s, CoordinateBreak):
                o, R = _frame(o, R, s.decenter, s.tilt)
                frames.append((o, R))
            else:
                frames.append(_frame(o, R, s.decenter, s.tilt))
            o = o + R @ np.array([0.0, 0.0, s.thickness])

        return frames, _frame(o, R, self.image_decenter, self.image_tilt)

    @property
    def tilted(self):
        """True if any surface or the image plane is decentred or tilted."""

        return (any(s.displaced for s in self.surfaces) or any(self.image_decenter)
                or any(self.image_tilt))

    def to_image_frame(self, points, directions=None):
        """Transform points (and directions) to the local frame of the image plane.

        Parameters
        ----------
        points : (..., 3) array
            Points in global coordinates.
        directions : (..., 3) array, optional
            Directions in global coordinates.

        Returns
        -------
        local : array
            Points in the image plane frame.
        local_directions : array
            Directions in the image plane frame (only if directions is given).
        """

        o, R = self.frames()[1]
        local = (np.asarray(points) - o) @ R
        if directions is None:
            return local

        return local, np.asarray(directions) @ R

    def copy(self):
        """A deep copy."""

        return copy.deepcopy(self)

    def with_wavelength(self, wavelength):
        """Copy of the system at another wavelength (same geometry)."""

        other = self.copy()
        other.wavelength = wavelength

        return other

    def with_image_distance(self, distance):
        """Copy of the system with the image plane at distance (signed, in
        z) behind the last vertex."""

        other = self.copy()
        other.surfaces[-1].thickness = distance

        return other

    def with_axial_shift(self, first, last, dz):
        """Copy with a group of surfaces moved along the axis.

        All other surfaces, the object and the image plane stay in place: the
        gap in front of `first` (or the object distance for first = 0) grows by dz
        and the gap behind `last` shrinks by dz.

        Parameters
        ----------
        first, last : int
            Indices of the first and last surface of the group (inclusive, e.g.
            the two surfaces of a lens).
        dz : number
            Axial shift.

        Returns
        -------
        System
            The modified copy.
        """

        other = self.copy()
        if first == 0:
            # with an object at infinity, nothing in front needs to stay fixed
            if not self.infinite_object:
                other.object_distance += dz
        else:
            other.surfaces[first - 1].thickness += dz
        other.surfaces[last].thickness -= dz

        return other

    def with_radius_change(self, index, dR):
        """Copy with the vertex radius of one surface changed by dR.

        Conic and aspheric coefficients, thicknesses and apertures stay the
        same. Together with with_axial_shift() and decentred surfaces this
        gives the radius sensitivities of tolerancing.

        Parameters
        ----------
        index : int
            Index of the surface.
        dR : number
            Change of the (signed) radius, R -> R + dR.

        Returns
        -------
        System
            The modified copy.
        """

        s = self.surfaces[index]
        if np.isinf(s.R) or isinstance(s, (IdealLens, Axicon, CoordinateBreak)):
            raise ValueError("Surface {} has no finite radius to change.".format(index))
        other = self.copy()
        other.surfaces[index].R = s.R + dR

        return other

    def with_index_change(self, index, dn):
        """Copy with the refractive index behind a surface changed by dn.

        The offset applies at every wavelength (dispersion unchanged) to the
        medium that starts at surface `index`, i.e. to the glass of a lens
        when `index` is its first surface, up to the next surface that
        changes the medium. Paraxial data, Seidel terms and real rays all
        see it.

        Parameters
        ----------
        index : int
            Index of the surface behind which the medium starts. It has to
            change the medium (n_after or material).
        dn : number
            Index change.

        Returns
        -------
        System
            The modified copy.
        """

        s = self.surfaces[index]
        if not s.changes_medium or s.mirror or isinstance(s, (IdealLens, CoordinateBreak)):
            raise ValueError("Surface {} does not start a new medium.".format(index))
        other = self.copy()
        other.surfaces[index].index_offset = getattr(s, "index_offset", 0.0) + dn

        return other

    def at_paraxial_focus(self):
        """Copy of the system with the image plane in the paraxial image."""

        return self.with_image_distance(self.paraxial().image_distance)


# assembly:
def double_pass(surfaces, image_distance=0.0, n_object=None):
    """Unfold a double pass: surfaces up to a mirror and back again.

    Light travels through surfaces[:-1], reflects at the mirror
    surfaces[-1] and returns through the same surfaces in reverse order, as
    in Twyman-Green and Fizeau interferometers, retroreflectors or double
    pass setups. The returned surfaces can be passed to System; the
    surfaces of the return pass are copies at the same places (with the
    same decentres and tilts), the media between them are those of the
    forward pass.

    Parameters
    ----------
    surfaces : sequence of Surface
        The forward pass, the last one a mirror. The thickness of
        surfaces[-2] is the distance to the mirror; the thickness of the
        mirror itself is ignored. CoordinateBreaks are not supported.
    image_distance : number, optional
        Signed z distance from the vertex of surfaces[0] to the image plane
        of the return pass (e.g. -d for a detector plane at z = -d).
    n_object : number, optional
        Index in front of surfaces[0] (the medium of the return path behind
        surfaces[0]); default 1. Pass the n_object of the System if it
        differs.

    Returns
    -------
    list of Surface
    """

    *front, mirror = surfaces
    if not mirror.mirror:
        raise ValueError("The last surface must be a mirror.")
    if any(isinstance(s, CoordinateBreak) for s in surfaces):
        raise ValueError("CoordinateBreaks are not supported in double_pass().")

    # medium (n_after, material) in front of each surface:
    media = [(1.0 if n_object is None else n_object, None)]
    for s in front:
        media.append((s.n_after, s.material) if s.changes_medium else media[-1])

    out = [copy.copy(s) for s in front]
    m = copy.copy(mirror)
    m.thickness = -front[-1].thickness if front else image_distance
    out.append(m)
    for i in reversed(range(len(front))):
        r = copy.copy(front[i])
        r.n_after, r.material = media[i]
        r.thickness = -front[i - 1].thickness if i > 0 else image_distance
        if r.label is not None:
            r.label = r.label + " (return)"
        out.append(r)

    return out
