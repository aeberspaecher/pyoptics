"""Surfaces, ideal elements and coordinate breaks.
"""

import copy

import numpy as np

from .. import _raytrace_numba, abcd
from ..bases import zernike_indices, zernike_nm, zernike_nm_gradient
from ..materials import Material, abbe_dispersion
from ._base import _dot, _norm
from ..utils import keyword_options


# gridded maps on surfaces:
class SurfaceMap:
    """A function of the local surface coordinates (x, y), given on a
    rectangular grid and interpolated: figure error maps (the sag departure
    of a `MapSurface`) and energy maps (the transmittance or reflectance of
    a surface, ``energy_map`` of `Surface`).

    A measured interferogram, a simulated polishing residual or a pixelated
    defect map are samples ``values[i, j]`` at (x[j], y[i]) (the image
    convention of `OPDMap`). Between the samples they are interpolated by

    - ``kind="nearest"``: piecewise constant pixels (no gradient; for energy
      maps such as digs, dust or a pixelated coating defect, not for sags),
    - ``kind="linear"``: bilinear; continuous, but the slopes jump at the
      cell borders, so ray normals are piecewise constant,
    - ``kind="cubic"`` (default) and ``kind="quintic"``: interpolating
      tensor product splines (`scipy.interpolate.RectBivariateSpline` with
      s = 0); slopes and curvatures are continuous, the natural choice for
      sag maps whose normals refract rays.

    The gradient and the Hessian are those of the interpolant (analytic
    spline derivatives), so the normals agree with the interpolated sag
    to rounding. NaN samples (e.g. outside the measured aperture of an
    interferometer) are replaced by the nearest valid sample before the
    interpolant is built.

    Parameters
    ----------
    x, y : 1d arrays
        Equidistant or not, strictly increasing grid coordinates in the
        local frame of the surface (length units).
    values : 2d array, shape (len(y), len(x))
        Samples: sag departure in length units, or a power fraction.
    kind : {"nearest", "linear", "cubic", "quintic"}, optional
    outside : "clamp", "nan" or number, optional
        Beyond the grid: "clamp" (default) continues with the value on the
        border of the grid (the coordinates are clipped to it, the slope
        across the border is zero), "nan" loses the rays (NaN), a number is
        a constant value (0 for a sag map, 1 for a lossless energy map).
    scale : number, optional
        Factor applied to the interpolated values and their derivatives
        (see `scaled()`).
    """

    KINDS = {"nearest": 0, "linear": 1, "cubic": 3, "quintic": 5}

    def __init__(self, x, y, values, kind="cubic", outside="clamp", scale=1.0):
        from scipy.interpolate import RectBivariateSpline
        from scipy.ndimage import distance_transform_edt

        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        values = np.array(values, dtype=float)
        if values.shape != (len(y), len(x)):
            raise ValueError("values must have the shape (len(y), len(x)) = ({}, {}), not {}."
                             .format(len(y), len(x), values.shape))
        if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
            raise ValueError("x and y must be strictly increasing.")
        if kind not in self.KINDS:
            raise ValueError("kind must be one of {}.".format(", ".join(self.KINDS)))
        if not (outside in ("clamp", "nan") or np.isscalar(outside)):
            raise ValueError("outside must be 'clamp', 'nan' or a number.")
        bad = ~np.isfinite(values)
        if np.all(bad):
            raise ValueError("values has no finite sample.")
        if np.any(bad):
            idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
            values = values[tuple(idx)]
        k = self.KINDS[kind]
        if k and min(len(x), len(y)) <= k:
            raise ValueError("kind={!r} needs more than {} samples along x and y.".format(kind, k))
        self.x, self.y, self.values = x, y, values
        self.kind, self.outside, self.scale = kind, outside, float(scale)
        self._spline = RectBivariateSpline(y, x, values, kx=k, ky=k, s=0) if k else None

    @classmethod
    def from_function(cls, f, x, y, **kwargs):
        """Map sampled from a function f(X, Y) on the grid x, y.

        Parameters
        ----------
        f : callable
            f(X, Y) with 2d arrays X, Y (from np.meshgrid(x, y)).
        x, y : 1d arrays
        **kwargs
            See `SurfaceMap`.

        Returns
        -------
        SurfaceMap
        """

        X, Y = np.meshgrid(x, y)

        return cls(x, y, f(X, Y), **kwargs)

    def __repr__(self):
        return "SurfaceMap({} x {} samples, x in [{:g}, {:g}], y in [{:g}, {:g}], kind={!r}{})".format(
            len(self.x), len(self.y), self.x[0], self.x[-1], self.y[0], self.y[-1], self.kind,
            "" if self.scale == 1 else ", scale={:g}".format(self.scale))

    def __eq__(self, other):
        if not isinstance(other, SurfaceMap):
            return NotImplemented
        return (self.kind == other.kind and self.outside == other.outside
                and self.scale == other.scale and np.array_equal(self.x, other.x)
                and np.array_equal(self.y, other.y) and np.array_equal(self.values, other.values))

    __hash__ = None

    def scaled(self, factor):
        """Copy whose values (and derivatives) are multiplied by factor; the
        interpolant is shared.

        Parameters
        ----------
        factor : number

        Returns
        -------
        SurfaceMap
        """

        new = copy.copy(self)
        new.scale = self.scale*float(factor)

        return new

    @property
    def extent(self):
        """(x_min, x_max, y_min, y_max) of the grid, e.g. for imshow."""

        return (self.x[0], self.x[-1], self.y[0], self.y[-1])

    def _prepare(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        xc = np.clip(x, self.x[0], self.x[-1])
        yc = np.clip(y, self.y[0], self.y[-1])
        with np.errstate(invalid="ignore"):
            inside = (xc == x) & (yc == y)
        finite = np.isfinite(x) & np.isfinite(y)

        return x, y, np.where(finite, xc, self.x[0]), np.where(finite, yc, self.y[0]), \
            inside, finite

    def _nearest(self, xc, yc):
        j = np.clip(np.searchsorted(self.x, xc), 1, len(self.x) - 1)
        j = np.where(xc - self.x[j - 1] < self.x[j] - xc, j - 1, j)
        i = np.clip(np.searchsorted(self.y, yc), 1, len(self.y) - 1)
        i = np.where(yc - self.y[i - 1] < self.y[i] - yc, i - 1, i)

        return self.values[i, j]

    def _bilinear(self, xc, yc, dx, dy):
        """Derivative (dx, dy in {0, 1}) of the bilinear interpolant (the
        spline routines need orders below the spline degree)."""

        j = np.clip(np.searchsorted(self.x, xc, side="right") - 1, 0, len(self.x) - 2)
        i = np.clip(np.searchsorted(self.y, yc, side="right") - 1, 0, len(self.y) - 2)
        hx, hy = self.x[j + 1] - self.x[j], self.y[i + 1] - self.y[i]
        u, v = (xc - self.x[j])/hx, (yc - self.y[i])/hy
        V = self.values
        f00, f01, f10, f11 = V[i, j], V[i, j + 1], V[i + 1, j], V[i + 1, j + 1]
        wu = (1 - u, u) if not dx else (-1/hx, 1/hx)
        wv = (1 - v, v) if not dy else (-1/hy, 1/hy)

        return wv[0]*(wu[0]*f00 + wu[1]*f01) + wv[1]*(wu[0]*f10 + wu[1]*f11)

    def _finish(self, v, inside, finite, value_outside):
        if self.outside == "nan":
            v = np.where(inside, v, np.nan)
        elif self.outside != "clamp":
            v = np.where(inside, v, value_outside)

        return np.where(finite, v, np.nan)

    def __call__(self, x, y):
        """Interpolated values at the points (x, y) (arrays of any shape).

        Parameters
        ----------
        x, y : arrays

        Returns
        -------
        values : array
        """

        x, y, xc, yc, inside, finite = self._prepare(x, y)
        if self._spline is None:
            v = self._nearest(xc, yc)
        else:
            v = self._spline.ev(yc, xc)

        return self._finish(self.scale*v, inside, finite, float(self.outside)
                            if self.outside not in ("clamp", "nan") else 0.0)

    def _derivative(self, x, y, dx, dy):
        x, y, xc, yc, inside, finite = self._prepare(x, y)
        if self.kind == "linear" and max(dx, dy) <= 1:
            v = self.scale*self._bilinear(xc, yc, dx, dy)
            if dx:
                v = np.where((xc == x) | ~finite, v, 0.0)
            if dy:
                v = np.where((yc == y) | ~finite, v, 0.0)
        elif self._spline is None or max(dx, dy) >= self.KINDS[self.kind]:
            v = np.zeros(x.shape)
        else:
            v = self.scale*self._spline.ev(yc, xc, dx=dy, dy=dx)
            # clamped: constant across the border in the clipped direction
            if dx:
                v = np.where((xc == x) | ~finite, v, 0.0)
            if dy:
                v = np.where((yc == y) | ~finite, v, 0.0)

        return self._finish(v, inside, finite, 0.0)

    def gradient(self, x, y):
        """(df/dx, df/dy) of the interpolant at the points (x, y).

        Parameters
        ----------
        x, y : arrays

        Returns
        -------
        fx, fy : arrays
        """

        return self._derivative(x, y, 1, 0), self._derivative(x, y, 0, 1)

    def hessian(self, x, y):
        """(f_xx, f_xy, f_yy) of the interpolant (zero for "nearest"; for
        "linear" only the twist f_xy inside the cells).

        Parameters
        ----------
        x, y : arrays

        Returns
        -------
        fxx, fxy, fyy : arrays
        """

        return (self._derivative(x, y, 2, 0), self._derivative(x, y, 1, 1),
                self._derivative(x, y, 0, 2))


# surfaces:
class Surface:
    """Rotationally symmetric refracting or reflecting surface.

    Parameters
    ----------
    R : number, optional
        Vertex radius of curvature (R > 0: centre of curvature in +z).
        np.inf (default) for a plane.
    thickness : number, optional
        Signed axial distance to the next vertex (or to the image plane).
    n_after : number, optional
        Refractive index behind the surface. If neither n_after nor material
        are given, the medium does not change (dummy surfaces, stops,
        mirrors).
    material : tuple, callable or materials.Material, optional
        (n_d, V_d) for `materials.abbe_dispersion()`, a function
        n(wavelength_nm) or a Material (absorbing or anisotropic media for
        trace_polarization(); rays see its n_geometric()). Overrides
        n_after.
    conic : number, optional
        Conic constant K.
    aspheric : sequence, optional
        Coefficients (A4, A6, A8, ...) of r**4, r**6, r**8, ...
    semi_diameter : number, optional
        Clear aperture radius; rays outside are vignetted. None: unlimited.
        On the stop surface it defines the aperture of the system.
    mirror : bool, optional
        Reflecting surface.
    decenter : (dx, dy), optional
        Decentre of the surface in the axis frame.
    tilt : (a_x, a_y, a_z), optional
        Tilt angles (radians) of the surface after the decentre, see the
        module docstring. Neither changes the axis of the following
        surfaces; the thickness is measured along the (untilted) axis from
        the undisplaced vertex.
    coating : coatings.Coating, optional
        Thin film stack for trace_polarization() (layers from the medium in
        front of the surface); None: bare surface.
    label : str, optional
    index_offset : number, optional
        Added to the index of the medium behind the surface at every
        wavelength (index errors of a melt, see System.with_index_change()).
        Only for surfaces that change the medium. A Material keeps its own
        index in the polarization propagation of trace_polarization().
    energy_map : SurfaceMap, optional
        Fraction of the power that a ray passes on at this surface, as a
        function of its local coordinates (x, y): the transmittance of a
        refracting surface, the reflectance of a mirror (roughness and
        scatter losses, coating non-uniformity, digs, dust). It does not
        change the geometry of the rays; it enters `System.ray_power()`,
        the pupil amplitude of `pupil()`, `psf()` and `mtf()`, and the
        power of `trace_polarization()`. Any surface type can have one (set
        the attribute ``energy_map`` on surfaces whose constructor does not
        take it). None: no extra loss.
    """

    @keyword_options
    def __init__(self, R=np.inf, thickness=0.0, n_after=None, material=None, conic=0.0,
                 *, aspheric=(), semi_diameter=None, mirror=False, decenter=(0.0, 0.0),
                 tilt=(0.0, 0.0, 0.0), coating=None, label=None, index_offset=0.0,
                 energy_map=None):
        if mirror and (n_after is not None or material is not None):
            raise ValueError("A mirror does not change the medium.")
        self.R = R
        self.thickness = thickness
        self.n_after = n_after
        self.material = material
        self.conic = conic
        self.aspheric = tuple(aspheric)
        self.semi_diameter = semi_diameter
        self.mirror = mirror
        self.decenter = tuple(decenter)
        self.tilt = tuple(tilt) + (0.0,)*(3 - len(tilt))
        self.coating = coating
        self.label = label
        if index_offset and not self.changes_medium:
            raise ValueError("index_offset needs a surface that changes the medium.")
        self.index_offset = index_offset
        self.energy_map = energy_map

    @property
    def displaced(self):
        """True if the surface is decentred or tilted."""

        return any(self.decenter) or any(self.tilt)

    @property
    def is_aspheric(self):
        """True for an asphere: a conic, aspheric terms or (in the subclasses)
        a Zernike or Q polynomial departure. `System.draw()` marks such
        surfaces with a pair of strokes. Not for an `Axicon`, whose cone
        shows in the drawing as it is."""

        if any(self.aspheric):
            return True
        return bool(self.conic) and np.isfinite(self.R) and self.R != 0

    def __repr__(self):
        kind = "Mirror" if self.mirror else "Surface"
        return ("{}(R={}, thickness={}, n_after={}, material={}, conic={}, aspheric={}, "
                "semi_diameter={})".format(kind, self.R, self.thickness, self.n_after,
                                           self.material, self.conic, tuple(map(float, self.aspheric)),
                                           self.semi_diameter))

    @property
    def changes_medium(self):
        """True if the medium behind the surface is given, not taken over from
        the front."""

        return self.material is not None or self.n_after is not None

    @property
    def c(self):
        """Vertex curvature 1/R."""

        return 0.0 if np.isinf(self.R) else 1.0/self.R

    def index(self, wavelength_nm, n_before):
        """Refractive index behind the surface.

        From the material (a `materials.Material`, a callable n(wavelength_nm) or
        a pair (n_d, V_d) for `materials.abbe_dispersion`), else from n_after,
        else the index in front of the surface is kept.

        Parameters
        ----------
        wavelength_nm : number
            Vacuum wavelength in nm.
        n_before : number
            Refractive index in front of the surface.

        Returns
        -------
        n : number
        """

        dn = getattr(self, "index_offset", 0.0)
        if self.material is not None:
            if isinstance(self.material, Material):
                return self.material.n_geometric(wavelength_nm) + dn
            if callable(self.material):
                return float(self.material(wavelength_nm)) + dn
            n_d, V_d = self.material
            return float(abbe_dispersion(wavelength_nm, n_d, V_d)) + dn
        if self.n_after is not None:
            return float(self.n_after) + dn

        return n_before

    def fourth_order_departure(self):
        """Coefficient of r**4 in the departure of the sag from the vertex
        sphere (enters the Seidel sums of `System.seidel()`)."""

        return self.conic*self.c**3/8 + (self.aspheric[0] if self.aspheric else 0.0)

    def sag(self, r2):
        """Sag z at the squared radius r2 = x**2 + y**2 (NaN beyond the conic)."""

        c, K = self.c, self.conic
        with np.errstate(invalid="ignore"):
            z = c*r2/(1 + np.sqrt(1 - (1 + K)*c**2*r2))
        for j, A in enumerate(self.aspheric):
            z = z + A*r2**(j + 2)

        return z

    def _slope_over_r(self, r2):
        """(dz/dr)/r, i.e. the normal is (-x*s, -y*s, 1) up to normalization."""

        c, K = self.c, self.conic
        with np.errstate(invalid="ignore"):
            s = c/np.sqrt(1 - (1 + K)*c**2*r2)
        for j, A in enumerate(self.aspheric):
            s = s + 2*(j + 2)*A*r2**(j + 1)

        return s

    def intersect(self, P, d):
        """Distance along the rays from their points to the surface.

        Parameters
        ----------
        P : (N, 3) array
            Start points relative to the vertex, in the local frame of the surface.
        d : (N, 3) array
            Unit directions.

        Returns
        -------
        t : (N,) array
            Distances to the intersections; NaN for rays that miss the surface.
        """

        c, K = self.c, self.conic
        x, y, z = P.T
        dx, dy, dz = d.T
        a = c*(dx**2 + dy**2 + (1 + K)*dz**2)
        b = 2*(c*(x*dx + y*dy + (1 + K)*z*dz) - dz)
        C = c*(x**2 + y**2 + (1 + K)*z**2) - 2*z
        with np.errstate(invalid="ignore", divide="ignore"):
            D = b**2 - 4*a*C
            # root on the branch through the vertex, stable for c -> 0:
            t = -2*C/(b + np.where(b >= 0, 1.0, -1.0)*np.sqrt(D))
            # for b ~ 0 (rays through the centre of curvature) the sign is
            # decided by rounding; the vertex branch has (1 + K) c z <= 1:
            wrong = (1 + K)*c*(z + t*dz) > 1
            # the other root from the product of the roots, or from their sum
            # for t = 0 (a ray that starts on the other branch, e.g. inside a
            # sphere after an earlier intersection with it):
            t = np.where(wrong, np.where(t != 0, C/(a*t), -b/a), t)
        if self.aspheric:
            t_plane = -z/dz
            t = np.where(np.isfinite(t), t, t_plane)
            prev = np.full(len(t), np.inf)
            for _ in range(50):
                Q = P + t[:, None]*d
                r2 = Q[:, 0]**2 + Q[:, 1]**2
                G = Q[:, 2] - self.sag(r2)
                dG = dz - self._slope_over_r(r2)*(Q[:, 0]*dx + Q[:, 1]*dy)
                with np.errstate(invalid="ignore", divide="ignore"):
                    step = G/dG
                t = t - step
                tol = 1 + np.abs(t)
                # converged, or the steps no longer shrink at the rounding level:
                with np.errstate(invalid="ignore"):
                    done = (~np.isfinite(step) | (np.abs(step) < 1e-15*tol)
                            | ((np.abs(step) >= prev) & (np.abs(step) < 1e-12*tol)))
                if np.all(done):
                    break
                prev = np.abs(step)
        Q = P + t[:, None]*d
        # the solution must lie on the real part of the conic:
        r2 = Q[:, 0]**2 + Q[:, 1]**2
        t = np.where(np.isfinite(self.sag(r2)), t, np.nan)

        return t

    def normal(self, Q):
        """Unit normals (pointing into +z) at the points Q relative to the vertex."""

        s = self._slope_over_r(Q[:, 0]**2 + Q[:, 1]**2)
        N = np.stack([-Q[:, 0]*s, -Q[:, 1]*s, np.ones(len(Q))], axis=-1)

        return N/_norm(N)[:, None]

    def deflect(self, Q, d, n1, n2):
        """Refract (or reflect) the directions d at the points Q.

        Parameters
        ----------
        Q : (N, 3) array
            Intersection points in the local frame of the surface.
        d : (N, 3) array
            Unit directions of the incident rays.
        n1, n2 : numbers
            Refractive indices in front of and behind the surface.

        Returns
        -------
        d2 : array
            New unit directions, NaN under total internal reflection.
        dopl : array
            Extra optical path (zero for real surfaces).
        """

        N = self.normal(Q)
        cos_i = _dot(d, N)
        if self.mirror:
            return d - 2*cos_i[:, None]*N, np.zeros(len(d))
        # orient N along the ray:
        N = N*np.sign(cos_i)[:, None]
        cos_i = np.abs(cos_i)
        mu = n1/n2
        sin2_t = mu**2*(1 - cos_i**2)
        with np.errstate(invalid="ignore"):
            cos_t = np.sqrt(1 - sin2_t)
        d2 = mu*d + (cos_t - mu*cos_i)[:, None]*N

        return d2, np.zeros(len(d))

    def paraxial_power(self, n1, n2):
        """Paraxial power of the surface.

        Parameters
        ----------
        n1, n2 : numbers
            Signed refractive indices in front of and behind the surface (negative
            behind a mirror).

        Returns
        -------
        power : number
            c*(n2 - n1), with n2*u2 = n1*u1 - y*power.
        """

        return self.c*(n2 - n1)

    def abcd_matrix(self, n1, n2, sigma):
        """Unfolded ABCD matrix of the surface (see `pyoptics.abcd`).

        Parameters
        ----------
        n1, n2 : numbers
            Refractive indices in front of and behind the surface.
        sigma : {1, -1}
            Direction of the light along z.

        Returns
        -------
        M : 2x2 array
        """

        if self.mirror:
            return abcd.mirror(-sigma*self.R, n=n1)

        return abcd.refraction(sigma*self.R, n1, n2)


class IdealLens(Surface):
    """Ideal (paraxial) thin lens of focal length f in a plane.

    Every ray is bent towards the point where the parallel ray through the
    centre of the lens meets the focal plane, and the optical path is
    corrected such that collimated light is focused without aberrations at
    any field angle (like the paraxial surface of commercial codes). The
    medium does not change; f is the focal length in that medium.
    """

    def __init__(self, f, thickness=0.0, semi_diameter=None, decenter=(0.0, 0.0),
                 tilt=(0.0, 0.0, 0.0), label=None):
        super().__init__(np.inf, thickness, semi_diameter=semi_diameter, decenter=decenter,
                         tilt=tilt, label=label)
        self.f = f

    def __repr__(self):
        return "IdealLens(f={}, thickness={}, semi_diameter={})".format(
            self.f, self.thickness, self.semi_diameter)

    def deflect(self, Q, d, n1, n2):
        """Deflect the rays towards the focal point of their bundle.

        Parameters
        ----------
        Q : (N, 3) array
            Intersection points in the plane of the lens.
        d : (N, 3) array
            Unit directions of the incident rays.
        n1, n2 : numbers
            Refractive indices (equal for an ideal lens).

        Returns
        -------
        d2 : array
            New unit directions.
        dopl : array
            Optical path correction that makes the lens free of aberrations.
        """

        f = self.f
        Qf = f*d/np.abs(d[:, 2:3])  # focal point of the bundle with direction d
        v = Qf - Q
        dist = _norm(v)
        d2 = np.sign(f)*v/dist[:, None]
        dopl = n1*(np.sign(f)*(np.abs(f)/np.abs(d[:, 2]) - dist) - _dot(Q, d))

        return d2, dopl

    def paraxial_power(self, n1, n2):
        """Paraxial power ``|n1|/f`` of the lens.

        Parameters
        ----------
        n1, n2 : numbers
            Signed refractive indices in front of and behind the lens.

        Returns
        -------
        power : number
        """

        return abs(n1)/self.f

    def abcd_matrix(self, n1, n2, sigma):
        """ABCD matrix of a thin lens with the focal length f/n1.

        Parameters
        ----------
        n1, n2 : numbers
            Refractive indices in front of and behind the lens.
        sigma : {1, -1}
            Direction of the light along z (unused).

        Returns
        -------
        M : 2x2 array
        """

        return abcd.thin_lens(self.f/n1)


class Axicon(Surface):
    """Conical refracting surface (axicon).

    The sag is z(r) = slope*r: the surface is a cone around the axis whose
    generatrix makes the angle ``arctan(1/|slope|)`` with the axis (the
    "conical angle" of the patents). With slope > 0 the cone opens towards +z, e.g. a
    concave exit face of a glass element or a convex entrance face. Two cones
    of the same slope in contact act like a plane plate; pulled apart, they
    shift rays radially by about gap*tan(deviation), which turns a disk into
    a ring (annular illumination).

    A cone has no paraxial power, the paraxial trace treats it as a plane.

    Parameters
    ----------
    slope : number
        dz/dr of the cone.
    thickness, n_after, material, semi_diameter, decenter, tilt, coating, label
        As for `Surface`.
    """

    def __init__(self, slope, thickness=0.0, n_after=None, material=None, semi_diameter=None,
                 decenter=(0.0, 0.0), tilt=(0.0, 0.0, 0.0), coating=None, label=None):
        super().__init__(np.inf, thickness, n_after=n_after, material=material,
                         semi_diameter=semi_diameter, decenter=decenter, tilt=tilt,
                         coating=coating, label=label)
        self.slope = slope

    def __repr__(self):
        return "Axicon(slope={}, thickness={}, n_after={}, material={}, semi_diameter={})".format(
            self.slope, self.thickness, self.n_after, self.material, self.semi_diameter)

    def sag(self, r2):
        """Sag z = slope*r at the squared radius r2."""

        return self.slope*np.sqrt(r2)

    def _slope_over_r(self, r2):
        # the apex (r = 0) gets the normal of a point next to it
        return self.slope/np.sqrt(np.maximum(r2, 1e-300))

    def intersect(self, P, d):
        """Distance along the rays from their points to the cone.

        Parameters
        ----------
        P : (N, 3) array
            Start points relative to the apex, in the local frame of the surface.
        d : (N, 3) array
            Unit directions.

        Returns
        -------
        t : (N,) array
            Distances to the intersections (the one next to the plane of the
            apex); NaN for rays that miss the cone.
        """

        x, y, z = P.T
        dx, dy, dz = d.T
        k2 = self.slope**2
        # (z + t dz)**2 = k**2 ((x + t dx)**2 + (y + t dy)**2), on the sheet z/k >= 0:
        a = dz**2 - k2*(dx**2 + dy**2)
        b = 2*(z*dz - k2*(x*dx + y*dy))
        C = z**2 - k2*(x**2 + y**2)
        with np.errstate(invalid="ignore", divide="ignore"):
            t_plane = -z/dz
            sq = np.sqrt(b**2 - 4*a*C)
            roots = np.stack([(-b - sq)/(2*a), (-b + sq)/(2*a)])
            linear = np.abs(a) < 1e-14*(np.abs(b) + np.abs(C) + 1)
            roots = np.where(linear, -C/b, roots)
            on_sheet = (z + roots*dz)*np.sign(self.slope) >= -1e-12*(1 + np.abs(z))
            roots = np.where(on_sheet & np.isfinite(roots), roots, np.nan)
            dist = np.abs(roots - t_plane)
            pick = np.argmin(np.where(np.isfinite(dist), dist, np.inf), axis=0)
            t = np.take_along_axis(roots, pick[None], axis=0)[0]
        if self.slope == 0:
            t = t_plane

        return t


class ZernikeSurface(Surface):
    """Surface with a Zernike departure from its base sag (freeform).

    The sag is ::

        z(x, y) = z_base(r**2) + sum_j c_j Z_j(x/r_norm, y/r_norm)

    with the sag z_base of `Surface` (sphere, conic, aspheric terms) and
    Zernike polynomials Z_j in one of two orderings:

    - ``ordering="fringe"`` (default): Fringe Zernikes of
      `bases.fringe_zernike()`, peak value 1 on the unit circle, like Zemax's
      "Zernike Fringe Sag" surface. Same ordering and normalization as
      `System.zernike()`.
    - ``ordering="noll"`` (or ``"standard"``): Noll Zernikes of
      `bases.noll_zernike()`, RMS 1 over the unit disk, like Zemax's
      "Zernike Standard Sag" surface.

    Coordinates: (x, y) are the coordinates in the local frame of the surface
    (after its decenter and tilt), the azimuth phi is counted from +x towards
    +y and the polynomials are not truncated at r_norm. With
    ``centre=(x0, y0)`` the Zernikes are centred on that point of the local
    frame, Z_j((x - x0)/r_norm, (y - y0)/r_norm), while the base sag stays
    centred on the vertex: a freeform departure over the off-axis footprint
    of a mirror that is a segment of a rotationally symmetric parent
    (`off_axis`, notebook 438, off-axis mirrors and nodal aberrations). These are surface
    coordinates, not pupil coordinates: a departure c_j on a surface in
    or next to the stop of a system in air adds about -(n' - n) c_j Z_j to the OPD
    of `System.opd()`/`System.zernike()` (n, n': indices in front of and behind it;
    -2 n c_j for a mirror), in the entrance pupil coordinates of `System.zernike()`
    only if the surface lies in object space, and point-mirrored with
    respect to the image space pupil of `System.pupil()` and `imaging` for a
    lens that forms a real image (see `System.zernike()`).

    It models figure errors and mount deformations of a surface (a mirror on
    a three point mount, a clamped window) and freeforms. The departure only
    enters the real ray trace; the paraxial data, Seidel sums and draw() use
    the base surface. The compiled kernel does not cover it, systems with
    Zernike surfaces are traced with NumPy. The normals use the analytic
    gradients of `bases.zernike_nm_gradient()`.

    Parameters
    ----------
    R, thickness, ... : optional
        As for `Surface` (all keyword arguments are passed on).
    zernike : dict, optional
        {j: c_j}, Zernike index in `ordering` and coefficient in length units.
    norm_radius : number, optional
        Normalization radius r_norm of the Zernikes.
    ordering : {"fringe", "noll", "standard"}, optional
        Index ordering and normalization of the Zernikes, see above.
    centre : (x0, y0), optional
        Centre of the Zernikes in the local frame (default: the vertex).
    """

    def __init__(self, R=np.inf, thickness=0.0, zernike=None, norm_radius=1.0,
                 ordering="fringe", centre=(0.0, 0.0), **kwargs):
        super().__init__(R, thickness, **kwargs)
        self.norm_radius = float(norm_radius)
        ordering = ordering.lower()
        self.ordering = "noll" if ordering == "standard" else ordering
        self.centre = (float(centre[0]), float(centre[1]))
        self.set_zernike(zernike or {}, replace=True)

    def set_zernike(self, coefficients, replace=False):
        """Change Zernike coefficients (in place).

        Parameters
        ----------
        coefficients : dict
            {j: c_j}, Zernike index in `ordering` and coefficient.
        replace : bool, optional
            Replace all coefficients instead of updating them.
        """

        terms = {} if replace else dict(self.zernike)
        terms.update({int(j): float(c) for j, c in coefficients.items()})
        # a sorted tuple of pairs keeps the state hashable (System._state_key)
        self.zernike = tuple(sorted(terms.items()))
        # (n, m, scale*c_j) of every term; raises for unknown orderings:
        self._terms = tuple((n, m, scale*c) for (n, m, scale), c in
                            ((zernike_indices(j, self.ordering), c) for j, c in self.zernike))

    def __repr__(self):
        centre = ", centre={}".format(self.centre) if any(self.centre) else ""
        return "ZernikeSurface(R={}, thickness={}, zernike={}, norm_radius={}, ordering={!r}{})".format(
            self.R, self.thickness, dict(self.zernike), self.norm_radius, self.ordering, centre)

    def _normalized(self, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        x0, y0 = getattr(self, "centre", (0.0, 0.0))

        return (x - x0)/self.norm_radius, (y - y0)/self.norm_radius

    def departure(self, x, y):
        """Zernike part of the sag at the points (x, y) of the local frame."""

        u, v = self._normalized(x, y)
        z = np.zeros(np.broadcast(u, v).shape)
        for n, m, c in self._terms:
            z = z + c*zernike_nm(n, m, u, v)

        return z

    def departure_gradient(self, x, y):
        """Analytic (dz/dx, dz/dy) of the Zernike departure."""

        u, v = self._normalized(x, y)
        gx = np.zeros(np.broadcast(u, v).shape)
        gy = np.zeros_like(gx)
        for n, m, c in self._terms:
            zx, zy = zernike_nm_gradient(n, m, u, v)
            gx, gy = gx + c*zx, gy + c*zy

        return gx/self.norm_radius, gy/self.norm_radius

    def departure_hessian(self, x, y):
        """(z_xx, z_xy, z_yy) of the departure: central differences of its
        analytic gradient."""

        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if not self.zernike:
            z = np.zeros(np.broadcast(x, y).shape)
            return z, z, z
        h = 1e-5*self.norm_radius
        gxp, gyp = ZernikeSurface.departure_gradient(self, x + h, y)
        gxm, gym = ZernikeSurface.departure_gradient(self, x - h, y)
        zxx, zxy = (gxp - gxm)/(2*h), (gyp - gym)/(2*h)
        gxp, gyp = ZernikeSurface.departure_gradient(self, x, y + h)
        gxm, gym = ZernikeSurface.departure_gradient(self, x, y - h)

        return zxx, zxy, (gyp - gym)/(2*h)

    @property
    def is_aspheric(self):
        return super().is_aspheric or self._has_departure()

    def _has_departure(self):
        return bool(self.zernike)

    def sag_xy(self, x, y):
        """Sag z(x, y), base sag plus the Zernike departure."""

        return self.sag(x**2 + y**2) + self.departure(x, y)

    def _gradient(self, x, y):
        """dz/dx and dz/dy of the full sag."""

        s = self._slope_over_r(x**2 + y**2)
        gx, gy = self.departure_gradient(x, y)

        return x*s + gx, y*s + gy

    def intersect(self, P, d):
        """Distance along the rays to the surface: from the base surface by
        Newton steps on the full sag (see `Surface.intersect()`)."""

        t = super().intersect(P, d)
        if not self._has_departure():
            return t
        t = np.where(np.isfinite(t), t, -P[:, 2]/d[:, 2])
        for _ in range(50):
            Q = P + t[:, None]*d
            gx, gy = self._gradient(Q[:, 0], Q[:, 1])
            G = Q[:, 2] - self.sag_xy(Q[:, 0], Q[:, 1])
            dG = d[:, 2] - gx*d[:, 0] - gy*d[:, 1]
            with np.errstate(invalid="ignore", divide="ignore"):
                step = G/dG
            t = t - step
            with np.errstate(invalid="ignore"):
                if np.all(~np.isfinite(step) | (np.abs(step) < 1e-14*(1 + np.abs(t)))):
                    break
        Q = P + t[:, None]*d
        t = np.where(np.isfinite(self.sag(Q[:, 0]**2 + Q[:, 1]**2)), t, np.nan)

        return t

    def normal(self, Q):
        """Unit normals (pointing into +z) at the points Q relative to the vertex."""

        gx, gy = self._gradient(Q[:, 0], Q[:, 1])
        N = np.stack([-gx, -gy, np.ones(len(Q))], axis=-1)

        return N/_norm(N)[:, None]


class MapSurface(ZernikeSurface):
    """Surface with a gridded (e.g. measured or simulated) sag departure
    from its base sag, optionally on top of a Zernike departure.

    The sag is ::

        z(x, y) = z_base(r**2) + sum_j c_j Z_j(...) + m(x, y)

    with the base sag and the Zernike terms of `ZernikeSurface` and the
    `SurfaceMap` m, interpolated from its samples on a grid of the local
    frame (x, y) of the surface (after its decenter and tilt; the map is
    not shifted by `centre`). Use it for interferometric surface
    measurements and for figure, mid-spatial frequency and edge errors of
    polishing (`pyoptics.polishing`, notebook 414,
    polishing errors): the Zernikes hold the low orders, the map the rest.

    The rays are intersected by Newton steps on the full sag and refracted
    with the normals of the interpolant (its analytic spline gradient), so
    the slopes of the map deflect the rays exactly as the interpolated
    surface does. A sag map needs a smooth interpolant (``kind="cubic"``
    or ``"quintic"``); ``"linear"`` gives piecewise constant normals, i.e.
    small facets, which scatter the rays at every cell border. The grid
    must resolve the shortest period of the map with several samples, and
    the pupil sampling of `System.opd()`, `pupil()` and `psf()` (N) must
    resolve its image in the pupil.

    Like `ZernikeSurface`, the departure only enters the real ray trace
    (paraxial data, Seidel sums and draw() see the base surface) and
    systems with map surfaces are traced with NumPy. The differential ray
    trace of `ray_derivatives` covers map surfaces (with the analytic
    Hessian of the spline).

    Parameters
    ----------
    R, thickness, ... : optional
        As for `ZernikeSurface` and `Surface` (all keyword arguments are
        passed on; zernike, norm_radius, ordering and centre describe the
        Zernike part).
    sag_map : SurfaceMap, optional
        Gridded departure in length units. None: no map.
    """

    def __init__(self, R=np.inf, thickness=0.0, sag_map=None, **kwargs):
        super().__init__(R, thickness, **kwargs)
        self.sag_map = sag_map

    def __repr__(self):
        return "MapSurface(R={}, thickness={}, sag_map={!r}, zernike={})".format(
            self.R, self.thickness, self.sag_map, dict(self.zernike))

    def _has_departure(self):
        return bool(self.zernike) or self.sag_map is not None

    def departure(self, x, y):
        """Zernike part plus the map at the points (x, y) of the local frame."""

        z = super().departure(x, y)
        if self.sag_map is not None:
            z = z + self.sag_map(x, y)

        return z

    def departure_gradient(self, x, y):
        """(dz/dx, dz/dy) of the departure: analytic Zernike gradients plus
        the spline gradient of the map."""

        gx, gy = super().departure_gradient(x, y)
        if self.sag_map is not None:
            mx, my = self.sag_map.gradient(x, y)
            gx, gy = gx + mx, gy + my

        return gx, gy

    def departure_hessian(self, x, y):
        """(z_xx, z_xy, z_yy) of the departure (Zernike part from central
        differences, map analytic)."""

        h = super().departure_hessian(x, y)
        if self.sag_map is not None:
            h = tuple(a + b for a, b in zip(h, self.sag_map.hessian(x, y)))

        return h


def _dslope_over_r(c, K, aspheric, r2):
    """d/d(r2) of (dz/dr)/r of the rotationally symmetric sag (conic and
    even aspheric terms)."""

    with np.errstate(invalid="ignore", divide="ignore"):
        ds = (1 + K)*c**3/(2*(1 - (1 + K)*c**2*r2)**1.5)
    for j, A in enumerate(aspheric):
        ds = ds + 2*(j + 2)*(j + 1)*A*r2**j

    return ds


class _AnamorphicSurface(Surface):
    """Base of surfaces with different curvatures in x and y
    (`ToroidalSurface`, `BiconicSurface`): exact sag z(x, y), its analytic
    gradient and Hessian, intersections by Newton steps from a quadric
    that osculates the surface at its vertex.

    The parameters of `Surface` (R, conic, aspheric) describe the y-z
    section, so that the paraxial data, Seidel sums, ``sag(r2)`` and
    draw() of the meridional section are those of this section.
    """

    def sag(self, r2):
        """Sag of the y-z section at y**2 = r2 (the section that the
        paraxial trace and the meridional drawing use)."""

        return super().sag(r2)

    def _c_x(self):
        return 0.0 if np.isinf(self.R_x) else 1.0/self.R_x

    def sag_xy(self, x, y):
        """Sag z(x, y)."""

        return self._sag_derivatives(np.asarray(x, float), np.asarray(y, float), 0)[0]

    def _gradient(self, x, y):
        """Analytic dz/dx and dz/dy."""

        z, zx, zy = self._sag_derivatives(np.asarray(x, float), np.asarray(y, float), 1)

        return zx, zy

    def hessian_xy(self, x, y):
        """Analytic second derivatives (z_xx, z_xy, z_yy) of the sag."""

        return self._sag_derivatives(np.asarray(x, float), np.asarray(y, float), 2)[3:]

    def intersect(self, P, d):
        """Distance along the rays to the surface: from the quadric with the
        vertex curvatures of the surface by Newton steps on the exact sag
        (NaN for rays that miss it)."""

        cx, cy = self._c_x(), self.c
        c = cx if abs(cx) >= abs(cy) else cy
        x, y, z = P.T
        dx, dy, dz = d.T
        a = cx*dx**2 + cy*dy**2 + c*dz**2
        b = 2*(cx*x*dx + cy*y*dy + c*z*dz - dz)
        C = cx*x**2 + cy*y**2 + c*z**2 - 2*z
        with np.errstate(invalid="ignore", divide="ignore"):
            D = b**2 - 4*a*C
            t = -2*C/(b + np.where(b >= 0, 1.0, -1.0)*np.sqrt(D))
        t = np.where(np.isfinite(t), t, -z/dz)
        for _ in range(60):
            Q = P + t[:, None]*d
            with np.errstate(invalid="ignore", divide="ignore"):
                G, gx, gy = self._sag_derivatives(Q[:, 0], Q[:, 1], 1)
                step = (Q[:, 2] - G)/(dz - gx*dx - gy*dy)
            t = t - step
            with np.errstate(invalid="ignore"):
                if np.all(~np.isfinite(step) | (np.abs(step) < 1e-14*(1 + np.abs(t)))):
                    break
        Q = P + t[:, None]*d
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(self.sag_xy(Q[:, 0], Q[:, 1]))

        return np.where(ok, t, np.nan)

    def normal(self, Q):
        """Unit normals (pointing into +z) at the points Q relative to the vertex."""

        with np.errstate(invalid="ignore"):
            gx, gy = self._gradient(Q[:, 0], Q[:, 1])
        N = np.stack([-gx, -gy, np.ones(len(Q))], axis=-1)

        return N/_norm(N)[:, None]

    def paraxial_power_x(self, n1, n2):
        """Paraxial power in the x-z section, c_x (n2 - n1) (the paraxial
        trace of `System` uses the y-z section, `paraxial_power()`)."""

        return self._c_x()*(n2 - n1)


class ToroidalSurface(_AnamorphicSurface):
    """Toroidal surface: a curve in the y-z plane rotated about an axis
    parallel to y (as Zemax's "Toroidal" surface).

    The curve is the sag of `Surface` in y,

        z_y(y) = c y**2/(1 + sqrt(1 - (1 + K) c**2 y**2)) + A4 y**4 + A6 y**6 + ...,

    (c = 1/R, the conic and the aspheric terms of the y-z section). It is
    rotated about the axis x = 0, z = R_x, so that every section y = const is
    a circular arc and the vertex radius of the x-z section is R_x ::

        z(x, y) = z_y + c_x x**2/(u + sqrt(u**2 - c_x**2 x**2)),   u = 1 - c_x z_y,

    with c_x = 1/R_x. Spheres are R = R_x, cylinders R_x = inf (power in
    y, the cylinder axis along x) or R = inf (power in x, axis along y);
    R_x = R with a conic or aspheric terms is not an asphere of revolution
    but a "barrel". A rotation of the cylinder axis is a tilt
    ``(0, 0, a_z)``. The x-z section is an exact circle, so it is a
    torus of revolution for a circular y curve: a toric spectacle or
    contact lens, the cornea of an astigmatic eye, a cylinder lens.

    Sign: like R, R_x > 0 if the centre of curvature lies in +z.

    The paraxial data, Seidel sums and the meridional drawing use the y-z
    section (R, conic, aspheric). Real rays see the exact surface (Newton
    iterations from the osculating quadric; analytic normals), also in
    the compiled kernel of `System.trace()`; `ray_derivatives`
    differentiates it analytically (`lens_optimization.CurvatureX`).

    Parameters
    ----------
    R : number, optional
        Vertex radius of the y-z section.
    thickness : number, optional
    R_x : number, optional
        Radius of rotation, the vertex radius of the x-z section
        (np.inf: a cylinder with power in y only).
    **kwargs :
        As for `Surface` (conic and aspheric describe the y curve).
    """

    def __init__(self, R=np.inf, thickness=0.0, R_x=np.inf, **kwargs):
        super().__init__(R, thickness, **kwargs)
        self.R_x = R_x

    def __repr__(self):
        return ("ToroidalSurface(R={}, thickness={}, R_x={}, n_after={}, material={}, conic={}, "
                "aspheric={}, semi_diameter={})".format(self.R, self.thickness, self.R_x,
                                                        self.n_after, self.material, self.conic,
                                                        self.aspheric, self.semi_diameter))

    def _sag_derivatives(self, x, y, order):
        cx = self._c_x()
        y2 = y**2
        with np.errstate(invalid="ignore", divide="ignore"):
            zy = Surface.sag(self, y2)
            u = 1 - cx*zy
            S = np.sqrt(u**2 - cx**2*x**2)
            z = zy + cx*x**2/(u + S)
            if order == 0:
                return (np.where(u > 0, z, np.nan),)
            s = Surface._slope_over_r(self, y2)
            zy1 = y*s                                  # dz_y/dy
            gx = cx*x/S
            gy = u*zy1/S
            out = (np.where(u > 0, z, np.nan), gx, gy)
            if order == 1:
                return out
            zy2 = s + 2*y2*_dslope_over_r(self.c, self.conic, self.aspheric, y2)
            S3 = S**3
            zxx = cx*u**2/S3
            zxy = cx**2*x*u*zy1/S3
            zyy = (u*zy2 - cx*zy1**2)/S + cx*u**2*zy1**2/S3

        return out + (zxx, zxy, zyy)


class BiconicSurface(_AnamorphicSurface):
    """Biconic surface (as Zemax's "Biconic" surface, with even polynomial
    terms in x and in y):

        z = (c_x x**2 + c y**2)/(1 + sqrt(1 - (1 + K_x) c_x**2 x**2 - (1 + K) c**2 y**2))
            + sum_j A_j y**(2j + 4) + sum_j B_j x**(2j + 4),

    with c = 1/R, K = conic and A_j = aspheric of the y-z section (as for
    `Surface`) and c_x = 1/R_x, K_x = conic_x and B_j = aspheric_x of the
    x-z section. Both sections are conics; with R = R_x, K = K_x and no
    polynomial terms it is the surface of revolution of `Surface`.
    Anamorphic lenses, laser diode collimators and off-axis segments of
    conic mirrors are biconics. Tracing and derivatives as for
    `ToroidalSurface`.

    Parameters
    ----------
    R : number, optional
        Vertex radius of the y-z section.
    thickness : number, optional
    R_x : number, optional
        Vertex radius of the x-z section.
    conic_x : number, optional
        Conic constant of the x-z section.
    aspheric_x : sequence, optional
        Coefficients of x**4, x**6, ...
    **kwargs :
        As for `Surface` (conic and aspheric of the y-z section).
    """

    def __init__(self, R=np.inf, thickness=0.0, R_x=np.inf, conic_x=0.0, aspheric_x=(),
                 **kwargs):
        super().__init__(R, thickness, **kwargs)
        self.R_x = R_x
        self.conic_x = conic_x
        self.aspheric_x = tuple(aspheric_x)

    @property
    def is_aspheric(self):
        return (super().is_aspheric or any(self.aspheric_x)
                or (bool(self.conic_x) and np.isfinite(self.R_x) and self.R_x != 0))

    def __repr__(self):
        return ("BiconicSurface(R={}, thickness={}, R_x={}, conic={}, conic_x={}, aspheric={}, "
                "aspheric_x={}, n_after={}, material={}, semi_diameter={})".format(
                    self.R, self.thickness, self.R_x, self.conic, self.conic_x, self.aspheric,
                    self.aspheric_x, self.n_after, self.material, self.semi_diameter))

    def _sag_derivatives(self, x, y, order):
        cx, cy = self._c_x(), self.c
        px, py = (1 + self.conic_x)*cx**2, (1 + self.conic)*cy**2
        x2, y2 = x**2, y**2
        f = cx*x2 + cy*y2
        B = 1 - px*x2 - py*y2
        with np.errstate(invalid="ignore", divide="ignore"):
            S = np.sqrt(B)
            g = 1 + S
            z = f/g
            for j, A in enumerate(self.aspheric):
                z = z + A*y2**(j + 2)
            for j, A in enumerate(self.aspheric_x):
                z = z + A*x2**(j + 2)
            if order == 0:
                return (z,)
            fx, fy = 2*cx*x, 2*cy*y
            gx, gy = -px*x/S, -py*y/S                  # S_x = B_x/(2 S)
            zx = (fx*g - f*gx)/g**2
            zy = (fy*g - f*gy)/g**2
            pa = [(j, A) for j, A in enumerate(self.aspheric)]
            pb = [(j, A) for j, A in enumerate(self.aspheric_x)]
            for j, A in pa:
                zy = zy + 2*(j + 2)*A*y*y2**(j + 1)
            for j, A in pb:
                zx = zx + 2*(j + 2)*A*x*x2**(j + 1)
            if order == 1:
                return z, zx, zy
            # S_ij = B_ij/(2 S) - B_i B_j/(4 S**3), B_x = -2 px x, B_xx = -2 px
            S3 = S**3
            gxx = -px/S - px**2*x2/S3
            gyy = -py/S - py**2*y2/S3
            gxy = -px*py*x*y/S3
            g2, g3 = g**2, g**3

            def second(fi, fj, fij, gi, gj, gij):
                return (fij*g + fi*gj - fj*gi - f*gij)/g2 - 2*(fi*g - f*gi)*gj/g3

            zxx = second(fx, fx, 2*cx, gx, gx, gxx)
            zyy = second(fy, fy, 2*cy, gy, gy, gyy)
            zxy = second(fx, fy, 0.0, gx, gy, gxy)
            for j, A in pa:
                zyy = zyy + 2*(j + 2)*(2*j + 3)*A*y2**(j + 1)
            for j, A in pb:
                zxx = zxx + 2*(j + 2)*(2*j + 3)*A*x2**(j + 1)

        return z, zx, zy, zxx, zxy, zyy


class CoordinateBreak(Surface):
    """Change of the axis frame for all following surfaces.

    The new frame is the current one moved by decenter = (dx, dy) and then
    rotated by tilt = (a_x, a_y, a_z) (see the module docstring); thickness
    is measured along the new z axis. A coordinate break does not interact
    with the rays. For a fold mirror tilted by a about x, put
    CoordinateBreak(tilt=(a, 0, 0)), the plane mirror, CoordinateBreak(tilt=(a,
    0, 0), thickness=-d): behind the mirror, light travels in -z of the new
    frame. For a = pi/4, the beam is folded from +z to +y.
    """

    def __init__(self, decenter=(0.0, 0.0), tilt=(0.0, 0.0, 0.0), thickness=0.0, label=None):
        super().__init__(np.inf, thickness, decenter=decenter, tilt=tilt, label=label)

    def __repr__(self):
        return "CoordinateBreak(decenter={}, tilt={}, thickness={})".format(
            self.decenter, self.tilt, self.thickness)

    def paraxial_power(self, n1, n2):
        """Paraxial power, zero for a coordinate break.

        Parameters
        ----------
        n1, n2 : numbers
            Refractive indices (unused).

        Returns
        -------
        power : float
            0.
        """

        return 0.0

    def abcd_matrix(self, n1, n2, sigma):
        """ABCD matrix of a coordinate break, the identity.

        Parameters
        ----------
        n1, n2 : numbers
            Refractive indices (unused).
        sigma : {1, -1}
            Direction of the light along z (unused).

        Returns
        -------
        M : 2x2 array
        """

        return np.eye(2)


# polarization ray tracing matrices:
_KERNEL_TYPES = None


def _kernel_types():
    """{kernel code: class} of the surfaces that the compiled kernel traces."""

    global _KERNEL_TYPES
    if _KERNEL_TYPES is None:
        from ..qaspheres import Q2DSurface, QbfsSurface, QconQ2DSurface, QconSurface

        k = _raytrace_numba
        _KERNEL_TYPES = {k.STANDARD: Surface, k.BREAK: CoordinateBreak, k.IDEAL: IdealLens,
                         k.AXICON: Axicon, k.TOROID: ToroidalSurface, k.BICONIC: BiconicSurface,
                         k.QBFS: QbfsSurface, k.QCON: QconSurface, k.Q2D: Q2DSurface,
                         k.QCONQ2D: QconQ2DSurface}
    return _KERNEL_TYPES
