"""Sequential ray tracing through optical systems.

A `System` is a sequence of `Surface` objects (spheres, conics and even
aspheres, refracting or reflecting), optional `IdealLens` surfaces, cones
(`Axicon`), surfaces with a Fringe or Noll Zernike departure (`ZernikeSurface`: figure
errors, mount deformations, freeforms) or a gridded departure (`MapSurface`
with a `SurfaceMap`: measured surfaces, polishing errors), ruled diffraction gratings on plane
or curved surfaces (`GratingSurface`, one order per trace), rotationally
symmetric diffractive surfaces with a phase polynomial (`DiffractiveSurface`:
kinoforms and hybrid refractive-diffractive lenses, with their power, Seidel
sums, colour and efficiency), diffractive surfaces with a linear carrier and
a Zernike phase (`ZernikePhaseSurface`: computer-generated holograms, see
`pyoptics.cgh`), toroidal and biconic surfaces with different
curvatures in x and y (`ToroidalSurface`, `BiconicSurface`: cylinder and
toric lenses, anamorphic optics) and `CoordinateBreak` elements. Surfaces can be decentred and
tilted. Rays are traced exactly (exact intersections, vector law of refraction and
reflection); paraxial marginal and chief rays, the pupils, the powers of
the system, its surfaces and elements, the Seidel sums of every surface (and
from real rays the fifth order sums, `System.fifth_order()`), the
Petzval sum, the third order image surfaces and distortion, the primary
colour and the closeness of the surfaces to a pupil or a field come from a
paraxial y-nu trace, whose system matrix agrees with `pyoptics.abcd` (the
ray footprints on the surfaces give the real ray closeness). The main result is the optical path difference (OPD) over
the pupil, which can be fitted with Fringe Zernikes and handed on to
`pyoptics.imaging` for PSFs, MTFs and Strehl ratios.

Sign conventions
----------------

- The optical axis is z, light enters the system travelling in +z. The
  vertex of the first surface lies at z = 0. The field lies in the
  meridional y-z plane (field points at +y).
- Radii R > 0 if the centre of curvature lies in +z of the vertex (as in
  `abcd`). A biconvex lens has R1 > 0 and R2 < 0; a concave mirror facing
  light that travels in +z has R < 0.
- The sag of a surface is ::

      z(r) = c r**2/(1 + sqrt(1 - (1 + K) c**2 r**2)) + A4 r**4 + A6 r**6 + ...

  with c = 1/R, the conic constant K (0 sphere, -1 paraboloid, < -1
  hyperboloid, (-1, 0) prolate ellipsoid, > 0 oblate ellipsoid) and the
  aspheric coefficients aspheric = (A4, A6, ...).
- thickness is the signed distance in z from a vertex to the next vertex
  (for the last surface: to the image plane). Behind a mirror, light travels
  in -z and thicknesses are negative. Refractive indices stay positive.
- Paraxial slopes u = dy/dz. Internally, the paraxial trace uses signed
  indices (-n while light travels in -z), so that mirrors are refractions
  with n' = -n.
- Field: for an object at infinity, the field is the angle in radians of the
  incoming rays with the z axis (rays point upwards, +y, for field > 0).
  For a finite object, it is the object height y.
  Fields can also be given as pairs (x, y): angles whose tangents are the
  direction slopes dx/dz and dy/dz, or object points (x, y).
- Wide angle systems (``System(..., wide_angle=True)``, fisheye lenses with
  field angles up to and beyond 90 degrees, notebook 436, fisheye lenses):
  the field (x, y) is the direction (sin x cos y, cos x sin y, cos x cos y)
  (the same as above below 90 degrees, and for a y field the polar angle
  of the incoming rays up to 180 degrees), and rays are launched from a
  plane normal to their direction and aimed at the real stop by
  continuation in the field angle (see `System.rays()`), so that an
  entrance pupil that moves and tilts with the field is followed.
  `System.real_entrance_pupil()` gives its position and size.
- Pupil coordinates (P_x, P_y) are normalized coordinates in the paraxial
  entrance pupil (unit disk). With ray aiming (default), a ray with pupil
  coordinates (P_x, P_y) hits the stop at (P_x, P_y) times its semi
  diameter; the chief ray passes the centre of the stop.

Optical path difference
-----------------------
The OPD of a ray is its optical path to the reference sphere minus that of
the chief ray, OPD = OPL_ray - OPL_chief. The reference sphere is centred on
the point where the real chief ray hits the image plane and passes through
the point where the chief ray crosses the paraxial exit pupil plane. With the
pyoptics convention exp(i(k.r - omega*t)), the field on the reference
sphere is proportional to exp(+i k_0 OPL), so the pupil phase is ::

    phase = +2*pi*OPD/wavelength.

E.g. an image plane dz behind a perfect focus gives
OPD = n' dz (cos(alpha) - 1) < 0 at the rim, the same phase that the angular
spectrum propagator applies over dz. A positive lens with undercorrected
spherical aberration (marginal rays focus short) has OPD < 0 at the rim
(W040 < 0). The
transverse ray aberration is eps = (R/n') dW/dY (R: radius of the reference
sphere, Y: height in the exit pupil).

Fresnel lenses (a parent surface collapsed into zones, with real facets
and risers) are `fresnel.FresnelSurface`, a subclass of `Surface`.

Tilts and decentres
-------------------
Every surface has a local frame in which it is the centred surface
described above. A surface's `decenter=(dx, dy)` and `tilt=(a_x, a_y, a_z)`
move it relative to the current axis frame: first the decentre, then the
rotations about the local x, y and z axes in this order (the local-to-axis
rotation is R_x(a_x) R_y(a_y) R_z(a_z), counterclockwise about the
respective axis, so a_x > 0 turns +z towards -y). Like Zemax's "decenter and return",
this only moves the surface itself; the axis for the following surfaces is
unchanged. A `CoordinateBreak` instead changes the axis frame for all
following surfaces (fold mirrors, tilted sub-assemblies). The image plane
can be decentred and tilted with `image_decenter` and `image_tilt` of
`System`.

First order properties (`paraxial()`, `seidel()`, `third_order()`,
`chromatic_seidel()`, the powers, the pupils used for ray
aiming and for the reference sphere) are those of the nominal system with
all tilts and decentres set to zero; a fold mirror is then an unfolded plane
mirror. Real rays always see the actual geometry. Spot diagrams, ray fans,
OPDs and PSFs are evaluated in the local frame of the image plane.

Interferometers and other double pass setups are traced unfolded: the
surfaces up to a mirror and back again in reverse order (`double_pass()`).
`System.ray_map()` interpolates the optical path of the rays onto a
detector grid in the image plane; the phase difference of two such maps
(test and reference arm) is the phase of the interferogram.

Polarization and energy
-----------------------
`System.trace_polarization()` follows the polarization and the power of
every ray with Chipman's 3 x 3 polarization ray tracing matrices P (global
coordinates, E_out = P E_in). Each surface contributes

- refraction: the Fresnel transmission of the s and p components, through
  the thin film `coatings.Coating` of the surface if it has one, times
  sqrt(n' cos(theta')/(n cos(theta))), so that ``|P E|**2`` is the transmitted
  power fraction,
- reflection (mirrors): the reflection coefficients of the coating on its
  substrate; a mirror without a coating is a perfect reflector,
- ideal lenses: a rotation of the field with the ray (no loss),

and the medium behind it, if it is a `materials.Material`, its absorption,
retardance and diattenuation along the path. `PolarizedBundle` turns the
matrices into the power along the trace, the transmittance and Jones
matrices on the aplanatic bases of the object and image space ray
directions. The optical path (and with it the OPD) stays the scalar one; P
holds only the polarization dependent part of the phase.

Gridded energy maps (``energy_map``, a `SurfaceMap` of the power fraction
passed on, on any surface) model losses that vary over a surface: scatter
from a rough zone, a non-uniform coating, digs and dust. `System.ray_power()`
multiplies them along the rays; `pupil()` (and with it `psf()` and `mtf()`)
uses the resulting amplitude as the pupil apodization, and
`trace_polarization()` includes them in its matrices.
`System.vectorial_focus()` sums the traced rays, with their output fields
and OPDs, as plane waves into the vectorial focus (Debye-Wolf integral).

Fresnel losses enter only here: `System.trace()` and everything built on it
(`opd()`, `zernike()`, spot diagrams, `ray_power()`, `pupil()`, `psf()`,
`mtf()`) is purely geometrical. Refraction and reflection keep the power of
every ray (a mirror reflects all of it), and only energy maps change it.
The Fresnel coefficients and coatings act in `trace_polarization()`,
`trace_pupil_polarization()` and `vectorial_focus()` and in what is built on
them (`fieldtrace.Trace`, `litho.lens`, `photography.trace_flare()`). The
non-sequential `nsrt.Scene.trace()` has unpolarized Fresnel losses by
default, the WPM (`wpm.wpm_propagate()`) only with ``fresnel=...``. See
notebook 408 (polarization ray tracing) for an overview.

Speed: if numba is installed (``pip install pyoptics[fast]``), `System.trace()`
uses a compiled kernel that traces each ray through all surfaces in one loop
(Surface, IdealLens, Axicon, CoordinateBreak, ToroidalSurface, BiconicSurface
and the Q-type aspheres of `qaspheres`; other surface types use the NumPy code). It agrees with the NumPy trace to rounding and is several times
faster, most for the small bundles of ray aiming. The first trace in a
session compiles the kernel (once, the result is cached on disk). Set
``raytrace.use_numba = False`` to trace with NumPy only.

Units: all lengths (radii, thicknesses, wavelength) share one unit, set by
`units` of `System` ("mm" by default). It is only used to convert the
wavelength to nm for the dispersion of materials.

Limitations: monochromatic traces (build systems at several wavelengths for
colour), a pupil amplitude only from energy maps (no Fresnel losses, see
above) in `pupil()`, `psf()` and `mtf()`, paraxial data only for the
nominal centred system (of the y-z section for toroidal and biconic surfaces),
no ray splitting in birefringent media (see `materials`).

References
----------
W. T. Welford, "Aberrations of Optical Systems", Adam Hilger (1986).

R. Kingslake and R. B. Johnson, "Lens Design Fundamentals", 2nd ed., Academic
Press (2010).

G. H. Spencer and M. V. R. K. Murty, "General ray-tracing procedure", J. Opt.
Soc. Am. 52, 672-678 (1962).
"""

import copy
import warnings
from collections import namedtuple

import numpy as np
from numpy import pi
from scipy.spatial import cKDTree

from . import abcd
from . import imaging
from .bases import fringe_zernike, zernike_indices, zernike_nm, zernike_nm_gradient
from .fft import inv_FT
from .geometry import R_x, R_y, R_z
from .materials import Material, abbe_dispersion, transverse_basis
from .utils import freq_grid
from . import _raytrace_numba


NM_PER_UNIT = {"nm": 1.0, "um": 1e3, "mm": 1e6, "cm": 1e7, "m": 1e9}


# Trace with the compiled kernel of _raytrace_numba if numba is installed
# (pip install pyoptics[fast]); False: always NumPy.
use_numba = True


def _norm(v):
    return np.sqrt(np.sum(v**2, axis=-1))


def _dot(a, b):
    return np.sum(a*b, axis=-1)


def rotation(a_x=0.0, a_y=0.0, a_z=0.0):
    """Rotation matrix R_x(a_x) @ R_y(a_y) @ R_z(a_z).

    Parameters
    ----------
    a_x, a_y, a_z : numbers, optional
        Angles in radians, counterclockwise about the respective axis.

    Returns
    -------
    R : 3x3 array
    """

    return R_x(a_x) @ R_y(a_y) @ R_z(a_z)


def _frame(origin, R, decenter=(0.0, 0.0), tilt=(0.0, 0.0, 0.0)):
    """Frame (origin, R) moved by a decentre in its x-y plane and then tilted."""

    origin = origin + R @ np.array([decenter[0], decenter[1], 0.0])

    return origin, R @ rotation(*tilt)


class _SharedCache(dict):
    """A dict that copies of its owner share (deepcopy returns it) and that
    is pickled empty."""

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return _SharedCache, ()


class _RayFields:
    """Fields of the single rays, for rays of several fields aimed in one
    Newton iteration: arrays (fx, fy) of the x and y fields."""

    def __init__(self, fx, fy):
        self.fx, self.fy = fx, fy

    def __len__(self):
        return len(self.fx)

    def __getitem__(self, idx):
        return _RayFields(self.fx[idx], self.fy[idx])


def _sub(field, idx):
    """The fields of the rays idx (a field of all rays stays as it is)."""

    return field[idx] if isinstance(field, _RayFields) else field


def _field_xy(field):
    """(x, y) components of a scalar (y) or pair field (or the arrays of
    per ray fields)."""

    if isinstance(field, _RayFields):
        return field.fx, field.fy
    f = np.atleast_1d(np.asarray(field, dtype=float))
    if f.size == 1:
        return 0.0, float(f[0])

    return float(f[0]), float(f[1])


def field_direction(field):
    """Unit direction of the incoming rays of a field angle, also beyond 90°.

    Parameters
    ----------
    field : number or pair
        Field angle in radians (a y field) or a pair (x, y).

    Returns
    -------
    d : (3,) array
        (sin x cos y, cos x sin y, cos x cos y), normalized: the direction
        with the slopes (tan x, tan y) below 90 degrees, and for a y field
        the polar angle y with the z axis, which goes on to 180 degrees
        (light from behind the front vertex plane travels towards -z).
    """

    fx, fy = _field_xy(field)
    d = np.array([np.sin(fx)*np.cos(fy), np.cos(fx)*np.sin(fy), np.cos(fx)*np.cos(fy)])
    n = _norm(d)
    if n == 0:
        raise ValueError("No direction for the field {}.".format(field))

    return d/n


def _launch_basis(d):
    """Unit vectors (e1, e2) normal to the direction d: the x and y axes
    turned by the rotation (about z x d) that takes z to d."""

    k = np.cross([0.0, 0.0, 1.0], d)
    s, c = _norm(k), d[2]
    if s < 1e-15:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0 if c > 0 else -1.0, 0.0])
    k = k/s

    def turn(v):
        return v*c + np.cross(k, v)*s + k*_dot(k, v)*(1 - c)

    return turn(np.array([1.0, 0.0, 0.0])), turn(np.array([0.0, 1.0, 0.0]))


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

    def __init__(self, R=np.inf, thickness=0.0, n_after=None, material=None, conic=0.0,
                 aspheric=(), semi_diameter=None, mirror=False, decenter=(0.0, 0.0),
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


class GratingSurface(Surface):
    """Ruled diffraction grating on a plane or curved surface.

    The grooves are the intersections of the surface with the planes
    ``u = j*period`` (j integer) of the local frame, where u is the local
    coordinate along the grating vector ``(cos(groove_angle'),
    sin(groove_angle'))`` and groove_angle' = groove_angle + pi/2: with the
    default groove_angle = 0 the grooves run along x and the grating
    disperses in the y-z plane. This is how gratings are ruled (equal
    spacing in projection, as on a Rowland or Offner grating).

    A ray of unit direction d meeting the surface at Q with the unit normal
    N leaves in the direction d' given by the vector grating equation on the
    tangent plane ::

        n' (d' - (d'.N) N) = n (d - (d.N) N) + m*wavelength/period * g_t,

    with g_t the projection of the local grating vector onto the tangent
    plane (the surface gradient of u, i.e. of the phase 2*pi*m*u/period).
    The normal component follows from the unit length of d': on the same side as d for a
    transmission grating, on the other side for a reflection grating
    (mirror=True). Orders that do not propagate give NaN (lost rays). For a
    plane transmission grating in the y-z plane this is ::

        n' sin(beta) = n sin(alpha) + m*wavelength/period,

    with alpha, beta the angles of the rays from the normal, positive for
    rays travelling towards +y of the local frame: order m > 0 is bent
    towards +y. A reflection grating uses the sign of m of the classical
    grating equation (as `echelle`) ::

        m*wavelength = period*(sin(alpha) + sin(beta)),

    with beta > 0 on the same side of the normal as alpha: the order m
    replaces the tangential term by n*(d.u) - m*wavelength/period, so that
    m = 0 is the specular ray and the Littrow order (alpha = beta, the light
    sent back) has m > 0 for light travelling towards +y. The optical path
    gains the grating phase (+-m*wavelength*u/period, the sign as for the
    direction), so that OPDs, spot diagrams and ray maps behind a grating
    are those of the diffracted wave.

    Only the directions are traced, not the efficiency (see
    `litho.rcwa` or `echelle.Echelle.efficiency()` for the power in an
    order). Paraxial data (pupils, powers, Seidel sums) treat the grating
    as its base mirror or refracting surface, without the anamorphic
    magnification of the grating; place a `CoordinateBreak` behind it to
    follow the diffracted beam. Polarization ray tracing treats it as the
    base surface. The compiled kernel does not cover gratings; systems
    with gratings are traced with NumPy.

    Parameters
    ----------
    R, thickness, ... : optional
        As for `Surface` (all keyword arguments are passed on), e.g.
        mirror=True for a reflection grating.
    period : number
        Groove spacing d in the length unit of the system (e.g. 1/1200 mm).
    order : int, optional
        Diffraction order m.
    groove_angle : number, optional
        Angle (radians) of the grooves with the local x axis.
    """

    has_seidel = False

    def __init__(self, R=np.inf, thickness=0.0, period=1e-3, order=1, groove_angle=0.0,
                 **kwargs):
        super().__init__(R, thickness, **kwargs)
        if not period > 0:
            raise ValueError("The grating period must be positive.")
        self.period = float(period)
        self.order = int(order)
        self.groove_angle = float(groove_angle)

    def __repr__(self):
        kind = "reflection" if self.mirror else "transmission"
        return ("GratingSurface(R={}, thickness={}, period={}, order={}, groove_angle={}, "
                "{})".format(self.R, self.thickness, self.period, self.order,
                             self.groove_angle, kind))

    @property
    def grating_vector(self):
        """Unit vector (local frame) across the grooves."""

        a = self.groove_angle + pi/2

        return np.array([np.cos(a), np.sin(a), 0.0])

    def with_order(self, order):
        """Copy of the grating in another diffraction order."""

        other = copy.copy(self)
        other.order = int(order)

        return other

    def deflect(self, Q, d, n1, n2, wavelength=None):
        """Diffract the directions d at the points Q into the order m.

        Parameters
        ----------
        Q : (N, 3) array
            Intersection points in the local frame of the surface.
        d : (N, 3) array
            Unit directions of the incident rays.
        n1, n2 : numbers
            Refractive indices in front of and behind the surface.
        wavelength : number
            Vacuum wavelength in the length unit of the system (passed by
            `System.trace()`).

        Returns
        -------
        d2 : array
            New unit directions, NaN for evanescent orders.
        dopl : array
            Optical path m*wavelength*u/period of the grating phase.
        """

        if wavelength is None:
            raise ValueError("A grating needs the wavelength.")
        N = self.normal(Q)
        g = self.grating_vector
        mu = self.order*wavelength/self.period
        cos_i = _dot(d, N)
        # tangential parts (in units of k_0):
        t_in = n1*(d - cos_i[:, None]*N)
        g_t = g[None, :] - _dot(np.broadcast_to(g, N.shape), N)[:, None]*N
        n_out = n1 if self.mirror else n2
        if self.mirror:
            mu = -mu
        t_out = t_in + mu*g_t
        with np.errstate(invalid="ignore"):
            normal = np.sqrt(n_out**2 - _dot(t_out, t_out))
        side = np.sign(cos_i)*(-1.0 if self.mirror else 1.0)
        d2 = (t_out + (side*normal)[:, None]*N)/n_out
        dopl = mu*_dot(Q, np.broadcast_to(g, Q.shape))

        return d2, dopl


class DiffractiveSurface(Surface):
    """Rotationally symmetric diffractive surface (kinoform, hybrid lens).

    A phase function ::

        phi(r) = sum_k A_k (r/norm_radius)**(2 k),   k = 1, 2, ...

    in radians, on a refracting (or reflecting) base surface of `Surface`
    (sphere, conic, aspheric terms). This is Zemax's "Binary 2" surface:
    phi describes the zone structure, its zones lie where phi passes
    multiples of 2*pi, and it does not depend on the wavelength. A ray of
    vacuum wavelength lambda in the diffraction order m leaves by the local
    grating equation on the tangent plane (as `GratingSurface`, whose
    grating phase is 2*pi*u/period) ::

        n' d'_t = n d_t + m*lambda/(2*pi) grad_t(phi),

    and the optical path gains m*lambda*phi(r)/(2*pi), so that OPDs and PSFs
    behind it are those of the diffracted wave. For a reflecting surface
    (mirror=True) the sign of m flips as for `GratingSurface`.

    Paraxially the phase adds the power ::

        phi_D = -m*lambda*A_1/(pi*norm_radius**2)

    to the power c*(n' - n) of the base surface (A_1 < 0 converges). It is
    proportional to the wavelength: the Abbe number of a diffractive lens is
    lambda_d/(lambda_F - lambda_C) = -3.45 (`fresnel.diffractive_abbe_number()`),
    strong and of the opposite sign to glass, and its partial dispersion
    P_gF = (lambda_g - lambda_F)/(lambda_F - lambda_C) = 0.296 lies far
    below the normal line of the glasses. A_2, A_3, ... act like aspheric
    terms whose strength also scales with the wavelength.

    The Seidel sums of `System.seidel()` are those of the Sweatt model, a
    thin lens of a very high index N that follows N - n ~ lambda, in the
    limit N -> infinity (`System.sweatt_model()` builds it for a check): no
    Petzval sum, a fourth order term -8*m*lambda*A_2/(2*pi*norm_radius**4)
    like an asphere (plus -c**2*phi_D on a substrate of curvature c, since
    phi(x, y) is spread over the arc of the surface), and the bending terms
    of a thin lens whose surfaces both have the curvature of the substrate.
    `System.chromatic_seidel()` adds the change of phi_D across the band.

    The diffraction efficiency is that of a kinoform with the groove depth
    of design_order waves at the design wavelength between the two media
    of the surface (`System.diffraction_efficiency()`); only the order m is
    traced, the other orders are lost light (or ghosts).

    The compiled kernel does not cover diffractive surfaces; systems with
    them are traced with NumPy. Polarization ray tracing treats the surface
    as its base surface.

    Parameters
    ----------
    R, thickness, ... : optional
        As for `Surface` (all keyword arguments are passed on).
    phase : sequence, optional
        Coefficients (A_1, A_2, ...) of the phase (radians) in powers
        rho**2, rho**4, ... of rho = r/norm_radius.
    norm_radius : number, optional
        Normalization radius of the phase.
    order : int, optional
        Diffraction order m that is traced.
    design_wavelength : number, optional
        Wavelength (length unit of the system) at which the kinoform depth
        gives a step of design_order waves; None: the wavelength of the
        system.
    design_order : int, optional
        Step of the kinoform in waves at the design wavelength (1: an
        ordinary kinoform; p > 1: a multi-order or harmonic diffractive
        lens, used in the order m = p). Default: order.
    """

    has_seidel = True

    def __init__(self, R=np.inf, thickness=0.0, phase=(), norm_radius=1.0, order=1,
                 design_wavelength=None, design_order=None, **kwargs):
        super().__init__(R, thickness, **kwargs)
        if not norm_radius > 0:
            raise ValueError("norm_radius must be positive.")
        self.phase = tuple(float(a) for a in phase)
        self.norm_radius = float(norm_radius)
        self.order = int(order)
        self.design_wavelength = design_wavelength
        self.design_order = self.order if design_order is None else int(design_order)

    def __repr__(self):
        return ("DiffractiveSurface(R={}, thickness={}, n_after={}, material={}, phase={}, "
                "norm_radius={}, order={}, semi_diameter={})".format(
                    self.R, self.thickness, self.n_after, self.material, self.phase,
                    self.norm_radius, self.order, self.semi_diameter))

    @classmethod
    def from_power(cls, power, wavelength, R=np.inf, thickness=0.0, norm_radius=1.0, order=1,
                   **kwargs):
        """Diffractive surface whose phase adds the paraxial power `power`
        at `wavelength` (in the order `order`).

        Parameters
        ----------
        power : number
            Diffractive power phi_D (1/length) at wavelength.
        wavelength : number
            Vacuum wavelength in the length unit of the system.
        R, thickness, norm_radius, order, **kwargs
            As for the constructor (e.g. further phase terms are not set;
            give design_wavelength for the efficiency).

        Returns
        -------
        DiffractiveSurface
        """

        A1 = -power*pi*norm_radius**2/(order*wavelength)

        return cls(R, thickness, phase=(A1,), norm_radius=norm_radius, order=order, **kwargs)

    @property
    def _sign(self):
        return -1.0 if self.mirror else 1.0

    def phase_at(self, r):
        """Phase phi(r) in radians at the radius r (not wrapped)."""

        rho2 = (np.asarray(r, dtype=float)/self.norm_radius)**2
        phi = np.zeros_like(rho2)
        for k, A in enumerate(self.phase, start=1):
            phi = phi + A*rho2**k

        return phi

    def _dphase_over_r(self, r2):
        """(dphi/dr)/r at the squared radius r2."""

        rn2 = self.norm_radius**2
        rho2 = np.asarray(r2, dtype=float)/rn2
        g = np.zeros_like(rho2)
        for k, A in enumerate(self.phase, start=1):
            g = g + 2*k*A*rho2**(k - 1)/rn2

        return g

    def local_period(self, r):
        """Local grating period 2*pi/abs(dphi/dr) of the zones at the radius r
        (infinite where the phase is stationary). Its smallest value over
        the aperture decides whether the kinoform can be made."""

        r = np.asarray(r, dtype=float)
        with np.errstate(divide="ignore"):
            return 2*pi/np.abs(r*self._dphase_over_r(r**2))

    def zone_radii(self, n_zones=None, r_max=None):
        """Radii at which abs(phi) passes 2*pi, 4*pi, ... (the zone edges of the
        kinoform), up to r_max (default: the semi diameter) or n_zones.

        Returns
        -------
        r : array
            Increasing radii, assuming abs(phi) grows monotonically.
        """

        r_max = self.semi_diameter if r_max is None else r_max
        if r_max is None:
            raise ValueError("Give r_max (the surface has no semi_diameter).")
        r = np.linspace(0.0, r_max, 20001)
        phi = np.abs(self.phase_at(r))/(2*pi)
        k = np.arange(1, int(np.floor(phi.max())) + 1)
        if n_zones is not None:
            k = k[:n_zones]
        if not np.all(np.diff(phi) >= 0):
            warnings.warn("|phi| is not monotonic, zone radii are those of its running maximum.", stacklevel=2)
            phi = np.maximum.accumulate(phi)

        return np.interp(k, phi, r)

    def diffractive_power(self, wavelength):
        """Paraxial power -m*lambda*A_1/(pi*norm_radius**2) of the phase
        alone (sign flipped on a mirror).

        Parameters
        ----------
        wavelength : number
            Vacuum wavelength in the length unit of the system.

        Returns
        -------
        power : number
        """

        A1 = self.phase[0] if self.phase else 0.0

        return -self._sign*self.order*wavelength*A1/(pi*self.norm_radius**2)

    def diffractive_departure(self, wavelength):
        """Coefficient of r**4 in the optical path m*lambda*phi/(2*pi) that
        the phase adds (sign flipped on a mirror)."""

        A2 = self.phase[1] if len(self.phase) > 1 else 0.0

        return self._sign*self.order*wavelength*A2/(2*pi*self.norm_radius**4)

    def paraxial_power(self, n1, n2, wavelength=None):
        """Paraxial power c*(n2 - n1) of the base surface plus the
        diffractive power at the wavelength.

        Parameters
        ----------
        n1, n2 : numbers
            Signed refractive indices in front of and behind the surface.
        wavelength : number
            Vacuum wavelength in the length unit of the system (`System`
            passes it).

        Returns
        -------
        power : number
        """

        if wavelength is None:
            raise ValueError("A diffractive surface needs the wavelength.")

        return super().paraxial_power(n1, n2) + self.diffractive_power(wavelength)

    def abcd_matrix(self, n1, n2, sigma, wavelength=None):
        """ABCD matrix of the base surface times that of a thin lens with the
        diffractive power (reduced angles).

        Parameters
        ----------
        n1, n2 : numbers
            Refractive indices in front of and behind the surface.
        sigma : {1, -1}
            Direction of the light along z.
        wavelength : number
            Vacuum wavelength in the length unit of the system.

        Returns
        -------
        M : 2x2 array
        """

        if wavelength is None:
            raise ValueError("A diffractive surface needs the wavelength.")
        M = super().abcd_matrix(n1, n2, sigma)

        return np.array([[1.0, 0.0], [-self.diffractive_power(wavelength), 1.0]]) @ M

    def deflect(self, Q, d, n1, n2, wavelength=None):
        """Diffract the directions d at the points Q into the order m.

        Parameters
        ----------
        Q : (N, 3) array
            Intersection points in the local frame of the surface.
        d : (N, 3) array
            Unit directions of the incident rays.
        n1, n2 : numbers
            Refractive indices in front of and behind the surface.
        wavelength : number
            Vacuum wavelength in the length unit of the system (passed by
            `System.trace()`).

        Returns
        -------
        d2 : array
            New unit directions, NaN where the local order is evanescent.
        dopl : array
            Optical path m*lambda*phi(r)/(2*pi) of the phase.
        """

        if wavelength is None:
            raise ValueError("A diffractive surface needs the wavelength.")
        N = self.normal(Q)
        r2 = Q[:, 0]**2 + Q[:, 1]**2
        mu = self._sign*self.order*wavelength/(2*pi)
        # gradient of phi(x, y) (independent of z), projected onto the tangent plane:
        gr = self._dphase_over_r(r2)
        G = np.stack([Q[:, 0]*gr, Q[:, 1]*gr, np.zeros(len(Q))], axis=-1)
        G_t = G - _dot(G, N)[:, None]*N
        cos_i = _dot(d, N)
        t_out = n1*(d - cos_i[:, None]*N) + mu*G_t
        n_out = n1 if self.mirror else n2
        with np.errstate(invalid="ignore"):
            normal = np.sqrt(n_out**2 - _dot(t_out, t_out))
        side = np.sign(cos_i)*(-1.0 if self.mirror else 1.0)
        d2 = (t_out + (side*normal)[:, None]*N)/n_out
        dopl = mu*self.phase_at(np.sqrt(r2))

        return d2, dopl


class ZernikePhaseSurface(Surface):
    """Diffractive surface with a linear carrier plus a Zernike phase
    (computer-generated holograms, CGHs, for null tests).

    A phase function ::

        phi(x, y) = 2*pi*(f_x x + f_y y) + sum_j c_j Z_j((x - x0)/r_norm, (y - y0)/r_norm)

    in radians on a refracting (or reflecting) base surface of `Surface`,
    like Zemax's "Zernike Standard Phase" surface with an added grating
    carrier of the spatial frequency (f_x, f_y) (cycles per length unit).
    Unlike `DiffractiveSurface`, phi need not be rotationally symmetric: a
    null hologram for an asphere is usually written with a tilt carrier
    that sends the measuring order off axis, away from the other orders,
    and the phase that compensates the asphere in that tilted geometry has
    every Zernike term. A ray of vacuum wavelength lambda in the order m
    leaves by the local grating equation on the tangent plane ::

        n' d'_t = n d_t + m*lambda/(2*pi) grad_t(phi),

    and the optical path gains m*lambda*phi/(2*pi) (sign of m flipped on
    a mirror, as for `GratingSurface`), so ray maps and OPDs behind it are
    those of the diffracted wave. One order is traced per trace
    (`with_order()` for the others, `cgh.order_paths()` for all
    combinations of a double pass).

    The phase enters only the real ray trace; paraxial data, Seidel sums
    and draw() treat the surface as its base surface (a Zernike defocus in
    phi is not counted as power). The compiled kernel does not cover it.
    Polarization ray tracing treats the surface as its base surface.

    Parameters
    ----------
    R, thickness, ... : optional
        As for `Surface` (all keyword arguments are passed on).
    carrier : (f_x, f_y), optional
        Spatial frequency of the linear carrier, in cycles per length unit
        (e.g. (0, 50) for 50 lines/mm, the order m = +1 bent towards +y).
    zernike : dict, optional
        {j: c_j}, Zernike index in `ordering` and phase coefficient in
        radians.
    norm_radius : number, optional
        Normalization radius r_norm of the Zernikes.
    ordering : {"noll", "standard", "fringe"}, optional
        Index ordering and normalization of the Zernikes (see
        `ZernikeSurface`); Noll by default, since a null phase needs
        high radial orders beyond the 37 Fringe terms in common use.
    centre : (x0, y0), optional
        Centre of the Zernikes in the local frame.
    order : int, optional
        Diffraction order m that is traced.
    """

    has_seidel = False

    def __init__(self, R=np.inf, thickness=0.0, carrier=(0.0, 0.0), zernike=None,
                 norm_radius=1.0, ordering="noll", centre=(0.0, 0.0), order=1, **kwargs):
        super().__init__(R, thickness, **kwargs)
        if not norm_radius > 0:
            raise ValueError("norm_radius must be positive.")
        self.carrier = (float(carrier[0]), float(carrier[1]))
        self.norm_radius = float(norm_radius)
        ordering = ordering.lower()
        self.ordering = "noll" if ordering == "standard" else ordering
        self.centre = (float(centre[0]), float(centre[1]))
        self.order = int(order)
        self.set_zernike(zernike or {}, replace=True)

    def set_zernike(self, coefficients, replace=False):
        """Change Zernike phase coefficients (in place).

        Parameters
        ----------
        coefficients : dict
            {j: c_j}, Zernike index in `ordering` and coefficient (radians).
        replace : bool, optional
            Replace all coefficients instead of updating them.
        """

        terms = {} if replace else dict(self.zernike)
        terms.update({int(j): float(c) for j, c in coefficients.items()})
        self.zernike = tuple(sorted(terms.items()))
        self._terms = tuple((n, m, scale*c) for (n, m, scale), c in
                            ((zernike_indices(j, self.ordering), c) for j, c in self.zernike))

    def __repr__(self):
        return ("ZernikePhaseSurface(R={}, thickness={}, carrier={}, {} Zernike terms, "
                "norm_radius={}, ordering={!r}, order={})".format(
                    self.R, self.thickness, self.carrier, len(self.zernike), self.norm_radius,
                    self.ordering, self.order))

    def with_order(self, order):
        """Copy of the surface that diffracts into another order."""

        other = copy.copy(self)
        other.order = int(order)

        return other

    @property
    def _sign(self):
        return -1.0 if self.mirror else 1.0

    def _normalized(self, x, y):
        x0, y0 = self.centre

        return ((np.asarray(x, dtype=float) - x0)/self.norm_radius,
                (np.asarray(y, dtype=float) - y0)/self.norm_radius)

    def phase_at(self, x, y, carrier=True):
        """Phase phi(x, y) in radians (not wrapped) at points of the local
        frame; carrier=False leaves out the linear carrier."""

        u, v = self._normalized(x, y)
        phi = np.zeros(np.broadcast(u, v).shape)
        for n, m, c in self._terms:
            phi = phi + c*zernike_nm(n, m, u, v)
        if carrier:
            phi = phi + 2*pi*(self.carrier[0]*np.asarray(x) + self.carrier[1]*np.asarray(y))

        return phi

    def phase_gradient(self, x, y, carrier=True):
        """Analytic (dphi/dx, dphi/dy) in radians per length unit."""

        u, v = self._normalized(x, y)
        gx = np.zeros(np.broadcast(u, v).shape)
        gy = np.zeros_like(gx)
        for n, m, c in self._terms:
            zx, zy = zernike_nm_gradient(n, m, u, v)
            gx, gy = gx + c*zx, gy + c*zy
        gx, gy = gx/self.norm_radius, gy/self.norm_radius
        if carrier:
            gx, gy = gx + 2*pi*self.carrier[0], gy + 2*pi*self.carrier[1]

        return gx, gy

    def local_period(self, x, y):
        """Local period ``2*pi/abs(grad phi)`` of the fringes (infinite where the
        phase is stationary); its smallest value over the aperture decides
        whether the hologram can be written."""

        gx, gy = self.phase_gradient(x, y)
        with np.errstate(divide="ignore"):
            return 2*pi/np.hypot(gx, gy)

    def deflect(self, Q, d, n1, n2, wavelength=None):
        """Diffract the directions d at the points Q into the order m.

        Parameters
        ----------
        Q : (N, 3) array
            Intersection points in the local frame of the surface.
        d : (N, 3) array
            Unit directions of the incident rays.
        n1, n2 : numbers
            Refractive indices in front of and behind the surface.
        wavelength : number
            Vacuum wavelength in the length unit of the system (passed by
            `System.trace()`).

        Returns
        -------
        d2 : array
            New unit directions, NaN where the local order is evanescent.
        dopl : array
            Optical path m*lambda*phi/(2*pi) of the phase.
        """

        if wavelength is None:
            raise ValueError("A diffractive surface needs the wavelength.")
        N = self.normal(Q)
        mu = self._sign*self.order*wavelength/(2*pi)
        gx, gy = self.phase_gradient(Q[:, 0], Q[:, 1])
        G = np.stack([gx, gy, np.zeros(len(Q))], axis=-1)
        G_t = G - _dot(G, N)[:, None]*N
        cos_i = _dot(d, N)
        t_out = n1*(d - cos_i[:, None]*N) + mu*G_t
        n_out = n1 if self.mirror else n2
        with np.errstate(invalid="ignore"):
            normal = np.sqrt(n_out**2 - _dot(t_out, t_out))
        side = np.sign(cos_i)*(-1.0 if self.mirror else 1.0)
        d2 = (t_out + (side*normal)[:, None]*N)/n_out
        dopl = mu*self.phase_at(Q[:, 0], Q[:, 1])

        return d2, dopl


class _SweattSurface(Surface):
    """Front surface of the Sweatt layer of `System.sweatt_model()`: the base
    surface moved along its normal by the polynomial sum_k b_k r**(2k), to
    first order in the b_k (the sag gains Delta(r)*sqrt(1 + z'(r)**2))."""

    def __init__(self, base, extra, thickness, **kwargs):
        c = base.c + 2*(extra[0] if extra else 0.0)
        super().__init__(np.inf if c == 0 else 1/c, thickness, **kwargs)
        self._base = copy.copy(base)
        self.extra = tuple(extra)
        self.conic = base.conic

    @property
    def is_aspheric(self):
        return super().is_aspheric or any(self.extra[1:])

    def _delta(self, r2):
        D = np.zeros_like(np.asarray(r2, dtype=float))
        dD = np.zeros_like(D)  # (dDelta/dr)/r
        for k, b in enumerate(self.extra, start=1):
            D = D + b*r2**k
            dD = dD + 2*k*b*r2**(k - 1)

        return D, dD

    def sag(self, r2):
        D, _ = self._delta(r2)
        s0 = self._base._slope_over_r(r2)

        return self._base.sag(r2) + D*np.sqrt(1 + r2*s0**2)

    def _slope_over_r(self, r2):
        r2 = np.asarray(r2, dtype=float)
        D, dD = self._delta(r2)
        s0 = self._base._slope_over_r(r2)
        w = np.sqrt(1 + r2*s0**2)
        # d(r*s0)/dr by a central difference in r (the term is of the order of b_k):
        r = np.sqrt(r2)
        h = 1e-6*(1 + r)
        g = lambda rr: rr*self._base._slope_over_r(rr**2)
        dg = (g(r + h) - g(np.abs(r - h))*np.sign(r - h + 1e-300))/(2*h)
        dw_over_r = s0*dg/w

        return s0 + dD*w + D*dw_over_r

    def fourth_order_departure(self):
        b = self.extra
        c0 = self._base.c
        b1 = b[0] if b else 0.0
        b2 = b[1] if len(b) > 1 else 0.0
        r4 = ((1 + self._base.conic)*c0**3/8 + (self._base.aspheric[0] if self._base.aspheric
                                                 else 0.0) + b2 + b1*c0**2/2)

        return r4 - self.c**3/8

    def intersect(self, P, d):
        t = self._base.intersect(P, d)
        t = np.where(np.isfinite(t), t, -P[:, 2]/d[:, 2])
        for _ in range(50):
            Q = P + t[:, None]*d
            r2 = Q[:, 0]**2 + Q[:, 1]**2
            G = Q[:, 2] - self.sag(r2)
            dG = d[:, 2] - self._slope_over_r(r2)*(Q[:, 0]*d[:, 0] + Q[:, 1]*d[:, 1])
            with np.errstate(invalid="ignore", divide="ignore"):
                step = G/dG
            t = t - step
            with np.errstate(invalid="ignore"):
                if np.all(~np.isfinite(step) | (np.abs(step) < 1e-15*(1 + np.abs(t)))):
                    break
        Q = P + t[:, None]*d
        t = np.where(np.isfinite(self.sag(Q[:, 0]**2 + Q[:, 1]**2)), t, np.nan)

        return t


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
        from .qaspheres import Q2DSurface, QbfsSurface, QconQ2DSurface, QconSurface

        k = _raytrace_numba
        _KERNEL_TYPES = {k.STANDARD: Surface, k.BREAK: CoordinateBreak, k.IDEAL: IdealLens,
                         k.AXICON: Axicon, k.TOROID: ToroidalSurface, k.BICONIC: BiconicSurface,
                         k.QBFS: QbfsSurface, k.QCON: QconSurface, k.Q2D: Q2DSurface,
                         k.QCONQ2D: QconQ2DSurface}
    return _KERNEL_TYPES


def _sp_basis(k1, k2, normal):
    """s = k1 x normal (normalized; any perpendicular vector at normal
    incidence) and the p vectors k1 x s, k2 x s of the rays k1 -> k2."""

    s = np.cross(k1, normal)
    small = _norm(s) < 1e-12
    s[small] = transverse_basis(k1[small])[:, :, 0]
    s = s/_norm(s)[:, None]

    return s, np.cross(k1, s), np.cross(k2, s)


def _refraction_prt(k1, k2, normal, n1, n2, coating, wavelength, wavelength_nm=None, x=None, y=None):
    """Polarization ray tracing matrices (N, 3, 3) of the refraction k1 -> k2
    at a surface with the unit normals (bare, or through a Coating), for the
    transmitted amplitude: ``|P E|**2`` is the transmitted power fraction."""

    from .coatings import Coating

    cos_i = np.abs(_dot(k1, normal))
    cos_t = np.abs(_dot(k2, normal))
    coating = Coating() if coating is None else coating
    _, _, t_s, t_p = coating.amplitudes(cos_i, n1, n2, wavelength, wavelength_nm, x, y)
    t_p = t_p*cos_i/cos_t  # tangential -> full field
    power = np.sqrt(n2*cos_t/(n1*cos_i))
    s, p1, p2 = _sp_basis(k1, k2, normal)

    return power[:, None, None]*(t_s[:, None, None]*s[:, :, None]*s[:, None, :]
                                 + t_p[:, None, None]*p2[:, :, None]*p1[:, None, :])


def _reflection_prt(k1, k2, normal, n1, coating, wavelength, wavelength_nm=None, x=None, y=None):
    """Polarization ray tracing matrices of the reflection k1 -> k2 on a
    mirror with an optional Coating (with substrate); without a coating a
    perfect reflector (r_s = r_p = -1 for the tangential fields)."""

    if coating is None:
        r_s = r_p = -np.ones(len(k1))
    else:
        if coating.substrate is None:
            raise ValueError("The coating of a mirror needs a substrate.")
        r_s, r_p = coating.amplitudes(np.abs(_dot(k1, normal)), n1, None, wavelength,
                                      wavelength_nm, x, y)[:2]
    s, p1, p2 = _sp_basis(k1, k2, normal)
    # the tangential part of p flips on reflection, so the full p field
    # is reflected with -r_p:
    return (r_s[:, None, None]*s[:, :, None]*s[:, None, :]
            - r_p[:, None, None]*p2[:, :, None]*p1[:, None, :])


def _rotation_prt(k1, k2):
    """Rotations (N, 3, 3) about k1 x k2 that turn k1 into k2 (lossless
    deflection, e.g. by an ideal lens)."""

    v = np.cross(k1, k2)
    c = _dot(k1, k2)
    V = np.zeros((len(k1), 3, 3))
    V[:, 0, 1], V[:, 0, 2], V[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    V = V - np.transpose(V, (0, 2, 1))

    return np.eye(3) + V + V @ V/(1 + c)[:, None, None]


def _aplanatic_basis(d):
    """Aplanatic bases (N, 3, 2) of the directions d (of -d for d_z < 0)."""

    from .propagators import aplanatic_rotation

    sign = np.where(d[:, 2] < 0, -1.0, 1.0)

    return np.transpose(aplanatic_rotation(sign*d[:, 0], sign*d[:, 1]), (2, 0, 1))


class PolarizedBundle:
    """Rays traced with their polarization (System.trace_polarization()).

    Attributes
    ----------
    bundle : RayBundle
        The traced rays.
    P : (S + 2, N, 3, 3) complex array
        Accumulated polarization ray tracing matrices (global frame) from
        the start of the rays to each plane of the bundle (the start, behind
        each surface, the image plane), including the media in between. NaN
        for lost rays.
    image_rotation : (3, 3) array
        Rotation R of the image frame (global = R @ local).
    """

    def __init__(self, bundle, P, image_rotation):
        self.bundle, self.P, self.image_rotation = bundle, P, image_rotation

    def __len__(self):
        return self.P.shape[1]

    @property
    def valid(self):
        """Mask of the rays that reached the image."""

        return self.bundle.valid

    @property
    def basis_in(self):
        """Aplanatic bases (N, 3, 2) of the object space ray directions
        (global frame), the basis of the input Jones vectors."""

        return _aplanatic_basis(self.bundle.directions[0])

    @property
    def basis_out(self):
        """Aplanatic bases (N, 3, 2) of the image space ray directions in the
        image frame, the basis of the output Jones vectors."""

        return _aplanatic_basis(self.bundle.directions[-1] @ self.image_rotation)

    def _inputs(self, E_in):
        """Input fields (N, 3, m): two orthogonal states (unpolarized) or the
        Jones vectors E_in (2,) or (N, 2) on basis_in."""

        B = self.basis_in
        if E_in is None:
            return B/np.sqrt(2)
        E_in = np.broadcast_to(np.asarray(E_in, dtype=complex), (len(self), 2))
        E_in = E_in/np.linalg.norm(E_in, axis=-1)[:, None]

        return np.einsum("nij,nj->ni", B, E_in)[:, :, None]

    def power(self, E_in=None):
        """Power fractions (S + 2, N) of the rays at each plane: 1 at the
        start, then after every surface (and the medium in front of it).

        E_in : Jones vector (2,) or (N, 2) on basis_in, optional
            Input polarization (normalized here); None: unpolarized.
        """

        E = np.einsum("pnij,njm->pnim", self.P, self._inputs(E_in))

        return np.sum(np.abs(E)**2, axis=(-2, -1))

    def transmittance(self, E_in=None):
        """Power transmittance (N,) of the rays to the image plane."""

        return self.power(E_in)[-1]

    def field(self, E_in):
        """Output fields (N, 3) in the image frame for the input Jones
        vectors E_in (2,) or (N, 2) on basis_in (not normalized)."""

        E_in = np.broadcast_to(np.asarray(E_in, dtype=complex), (len(self), 2))
        E = np.einsum("nij,nj->ni", self.basis_in, E_in)

        return np.einsum("ji,njk,nk->ni", self.image_rotation, self.P[-1], E)

    def jones(self):
        """Jones matrices (N, 2, 2) from basis_in to basis_out (see
        litho.jones_pupil.decompose() for diattenuation and retardance)."""

        P_img = np.einsum("ji,njk->nik", self.image_rotation, self.P[-1])

        return np.einsum("nji,njk,nkl->nil", self.basis_out, P_img, self.basis_in)


# results:
Rays = namedtuple("Rays", ["points", "directions", "opl"])
Rays.__doc__ = """Rays: start points and unit directions, shape (N, 3), and
the optical path already accumulated, shape (N,)."""

RayBundle = namedtuple("RayBundle", ["points", "directions", "opl", "valid", "n"])
RayBundle.__doc__ = """Rays traced through a System.

points : (S + 2, N, 3) array
    Start points (plane 0), intersections with the S surfaces and with the
    image plane (plane S + 1). NaN after a ray was lost.
directions : (S + 2, N, 3) array
    Unit directions behind each plane.
opl : (S + 2, N) array
    Accumulated optical path length.
valid : (N,) bool array
    Rays that reached the image plane (not vignetted, no misses, no TIR).
n : (S + 1,) array
    Refractive indices in front of the first surface and behind each surface.
"""

Paraxial = namedtuple("Paraxial", ["efl", "bfl", "ffl", "cardinal_points", "ep_z", "ep_radius",
                                   "xp_z", "xp_radius", "image_distance", "image_height",
                                   "magnification", "f_number", "na", "lagrange", "marginal",
                                   "chief", "matrix"])
Paraxial.__doc__ = """Paraxial (first order) properties of a System.

Attributes
----------
efl, bfl, ffl : effective, back and front focal length (bfl from the last
    vertex, ffl in front of the first vertex)
cardinal_points : abcd.CardinalPoints along the unfolded axis, z = 0 at the
    first vertex
ep_z, ep_radius : z position and radius of the entrance pupil
xp_z, xp_radius : z position (global) and radius of the exit pupil
image_distance : signed z distance of the paraxial image from the last vertex
image_height : paraxial chief ray height in the paraxial image plane
magnification : lateral magnification (0 for an object at infinity)
f_number : efl/(2*ep_radius) (working F-number 1/(2*na) for finite objects)
na : image space numerical aperture ``n'*|u'|`` of the marginal ray
lagrange : Lagrange invariant H = n*(u_chief*y_marginal - u_marginal*y_chief)
marginal, chief : (S, 2) arrays of the ray height y at each vertex and the
    slope u = dy/dz behind each surface
matrix : ABCD matrix (reduced angles n*theta, unfolded) from the first to
    the last vertex
"""

OPDMap = namedtuple("OPDMap", ["px", "py", "W"])
OPDMap.__doc__ = """OPD over the pupil: W[i, j] at (P_x, P_y) = (px[j], py[i]),
NaN outside the pupil and for vignetted rays."""

Pupil = namedtuple("Pupil", ["NA", "k", "phase", "mask"])
Pupil.__doc__ = """Exit pupil for pyoptics.imaging: image space NA, vacuum
wavenumber k and callables phase(P_x, P_y) (radians) and mask(P_x, P_y) of
the normalized imaging pupil coordinates, e.g.
imaging.get_psf(x, y, pupil.NA, pupil.k, pupil.mask, pupil.phase)."""

Seidel = namedtuple("Seidel", ["S", "total", "W040", "W131", "W222", "W220", "W311", "W",
                               "aspheric"])
Seidel.__doc__ = """Seidel sums.

Attributes
----------
S : (S_surfaces, 5) array of the contributions S_I...S_V of each surface
total : the five sums S_I (spherical aberration), S_II (coma), S_III
    (astigmatism), S_IV (Petzval curvature), S_V (distortion)
W040, W131, W222, W220, W311 : wavefront coefficients in waves at full
    aperture and the given field, in the OPD convention of this module
    (Welford's sums S_I...S_V are positive for undercorrected systems, which
    have W040 < 0 here)::

        W = W040 rho**4 + W131 H rho**3 cos(theta) + W222 H**2 rho**2 cos(theta)**2
            + W220 H**2 rho**2 + W311 H**3 rho cos(theta),
        W040 = -S_I/8, W131 = -S_II/2, W222 = -S_III/2, W220 = -(S_III + S_IV)/4,
        W311 = -S_V/2

    (divided by the wavelength), theta measured from the y axis.
W : (S_surfaces, 5) array of the per surface wavefront coefficients W040,
    W131, W222, W220, W311 in waves (they add up to the totals)
aspheric : (S_surfaces, 5) array, the part of S that comes from the
    departure of the surface from its vertex sphere (conic and A4 r**4);
    S - aspheric is the contribution of the vertex sphere

The contributions of a surface depend on the paraxial marginal and chief
rays that reach it, i.e. on the surfaces in front of it and on the stop;
only their sum is a property of the system (Welford).
"""

ThirdOrder = namedtuple("ThirdOrder", ["petzval_sum", "petzval_radius", "sagittal_radius",
                                       "tangential_radius", "medial_radius", "distortion"])
ThirdOrder.__doc__ = """Image surfaces and distortion from the Seidel sums.

Attributes
----------
petzval_sum : sum of c*(n' - n)/(n n') = sum(phi/(n n')) over the surfaces,
    i.e. S_IV/H**2 (for thin lenses in air sum(phi_k/n_k))
petzval_radius : radius of the Petzval surface, -1/(n'_k*petzval_sum),
    with the sign convention of the radii (R < 0: centre of curvature in
    -z, the image surface bends towards the lens, as for a positive singlet)
sagittal_radius, tangential_radius, medial_radius : radii of the third
    order sagittal, tangential and medial (best, midway) image surfaces,
    1/R_s = -n'_k (S_III + S_IV)/H**2, 1/R_t = -n'_k (3 S_III + S_IV)/H**2,
    1/R_m = -n'_k (2 S_III + S_IV)/H**2 (np.inf for a flat surface)
distortion : relative third order distortion at the field, (real chief ray
    height - paraxial image height)/paraxial image height = S_V/(2 n'_k u'_k
    eta'), with the paraxial marginal ray slope u'_k and image height eta'
    (> 0: pincushion, < 0: barrel)

n'_k is the image space index (signed, -n' behind an odd number of
mirrors). The astigmatic surfaces lie on the same side of the Petzval
surface, the tangential one three times as far away (Welford;
Kingslake and Johnson, ch. 4).
"""

SineCondition = namedtuple("SineCondition", ["py", "height", "sin_u", "sin_u_prime",
                                             "axis_crossing", "osc", "sine_defect",
                                             "herschel_defect"])
SineCondition.__doc__ = """Abbe's sine condition and Herschel's condition along real
rays from the axial object point (see `System.sine_condition()`).

Attributes
----------
py : (N,) array of the normalized pupil coordinates of the rays
height : (N,) array, the ray heights y in object space (object at
    infinity: the height of the collimated ray, otherwise the height at the
    first vertex plane)
sin_u, sin_u_prime : (N,) arrays of the direction sines (y direction
    cosines) in object and image space; sin_u = 0 for an object at infinity
axis_crossing : (N,) array, the z position where the image space ray
    crosses the axis (global z)
osc : (N,) array, Conrady's offence against the sine condition, the
    relative sagittal coma, coma_s = osc*eta' for small image heights
    eta'::

        osc = M/m * (l' - z_xp)/(L' - z_xp) - 1,

    with the "marginal magnification" M/m = (sin U/sin U')/(u/u') (finite
    object) or (h/sin U')/(h_p/u'_p) (object at infinity, h_p and u'_p of
    the paraxial marginal ray), the paraxial image l', the paraxial exit
    pupil z_xp and the axis crossing L' of the ray (the second factor
    accounts for the spherical aberration; 1 for an image space
    telecentric system)
sine_defect : (N,) array, M/m - 1 alone: zero at every aperture if the
    sine condition n h sin U = n' h' sin U' holds
herschel_defect : (N,) array, (sin^2(U/2)/sin^2(U'/2))/(u^2/u'^2) - 1,
    zero at every aperture if Herschel's condition
    n dz sin^2(U/2) = n' dz' sin^2(U'/2) holds, i.e. if the axial point
    stays sharp when the object moves along the axis (NaN for an object at
    infinity)

The direction sines and paraxial slopes are taken along the direction of
travel, so mirrors need no special treatment; the refractive indices
cancel in the ratios.
"""

ChromaticSeidel = namedtuple("ChromaticSeidel", ["C", "total", "axial", "lateral", "delta_n"])
ChromaticSeidel.__doc__ = """Primary (first order) chromatic aberrations.

Attributes
----------
C : (S_surfaces, 2) array of the contributions C_I (axial colour) and C_II
    (lateral colour) of each surface, C_I = A y Delta(dn/n), C_II = Abar y
    Delta(dn/n), with dn = n(short) - n(long) of the medium (Welford)
total : the two sums
axial : z position of the short wavelength paraxial image minus that of the
    long one, -C_I/(n'_k u'_k**2) (< 0 for an undercorrected positive lens)
lateral : paraxial chief ray height at the short wavelength minus that at
    the long one, in the image plane of the system, C_II/(n'_k u'_k) (with the
    slope u = dy/dz of this module; Welford's -C_II/(n'u') in his angle
    convention)
delta_n : (S + 1,) array of dn in object space and behind each surface
"""

Footprints = namedtuple("Footprints", ["fields", "centre", "radius", "total_radius", "ratio",
                                       "closeness"])
Footprints.__doc__ = """Ray footprints on the surfaces (local frames), see
`System.footprints()`.

Attributes
----------
fields : the fields traced
centre : (F, S, 2) array, centre (x, y) of the bounding box of the bundle of
    each field on each surface
radius : (F, S) array, radius sqrt(A/pi) of the circle with the area A of the
    footprint (convex hull of the ray hits)
total_radius : (S,) array, semi diameter filled by the rays of all fields
    (largest distance of a ray from the vertex), or the semi diameters of the
    surfaces (relative_to="aperture")
ratio : (F, S) array radius/total_radius, 1 at a pupil, near 0 at a field
    surface; ratio**2 is the share of the area that one field fills
closeness : (S,) array, the ratio averaged over the fields (NaN where all
    rays were lost)

Coordinate breaks report the footprint in their own frame.
"""

RealPupil = namedtuple("RealPupil", ["field", "z", "area", "width", "height", "rim", "chief"])
RealPupil.__doc__ = """The real entrance pupil of one field point, see
`System.real_entrance_pupil()`.

Attributes
----------
field : the field
z : where the object space chief ray (extended) crosses the axis; the
    paraxial entrance pupil position on the axis
area : area of the bundle that fills the stop, in a plane normal to the
    rays (the projected pupil that the field point sees)
width, height : sagittal (e1) and meridional (e2) extent of the bundle in
    that plane
rim : (n_rim, 2) array, the rim of the bundle in that plane, coordinates
    along e1 and e2 (the x and y axes turned with the rays, see
    `field_direction()`) relative to the chief ray
chief : Rays, the object space chief ray
"""

SpotDiagram = namedtuple("SpotDiagram", ["x", "y", "rms", "centroid"])
SpotDiagram.__doc__ = """Image plane intersections x, y relative to the chief
ray, RMS radius about the centroid and the centroid (x, y)."""

RayFan = namedtuple("RayFan", ["p", "ey", "ex"])
RayFan.__doc__ = """Transverse ray aberrations relative to the chief ray:
tangential fan ey(P_y = p, P_x = 0) and sagittal fan ex(P_x = p, P_y = 0)."""

RayMap = namedtuple("RayMap", ["x", "y", "opl", "points", "directions", "mask"])
RayMap.__doc__ = """Ray data interpolated onto a grid (x, y) of the image
plane (in its local frame): opl[i, j] at (x[j], y[i]) is the optical path of
the ray that arrives there, i.e. the phase of the field is k_0*opl
(geometrical optics). points and directions (shape opl.shape + (3,)) are the
global intersections with and unit directions behind the selected surface
of the same rays. NaN and mask False where no ray arrives."""


def _seidel_waves(S, wavelength):
    """Wavefront coefficients W040, W131, W222, W220, W311 (waves) of Seidel
    sums S_I...S_V (last axis), in the OPD convention of this module."""

    S = np.asarray(S, dtype=float)
    k = np.array([-1/8, -1/2, -1/2, 0.0, -1/2])/wavelength
    W = S*k
    W[..., 3] = -(S[..., 2] + S[..., 3])/4/wavelength

    return W


def _hull_area(Q):
    """Area of the convex hull of the points Q, shape (N, 2) (monotone chain)."""

    Q = np.unique(np.round(Q, 12), axis=0)
    if len(Q) < 3:
        return 0.0
    Q = Q[np.lexsort((Q[:, 1], Q[:, 0]))]

    def turn(o, a, b):
        return (a[0] - o[0])*(b[1] - o[1]) - (a[1] - o[1])*(b[0] - o[0])

    def half(points):
        h = []
        for q in points:
            while len(h) >= 2 and turn(h[-2], h[-1], q) <= 0:
                h.pop()
            h.append(q)
        return h[:-1]

    H = np.array(half(Q) + half(Q[::-1]))
    x, y = H[:, 0], H[:, 1]

    return 0.5*abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def asphere_strokes(ax, curve, at, size=7.0, color="k", lw=1.0):
    """Mark an aspheric surface in a drawn section: at each position in `at`
    a pair of short strokes across the surface line (the mark of the Zeiss
    lens sections, used by `System.draw()` and `off_axis.draw_layout()`).

    The strokes are a marker: their size is in points, the same at any scale
    of the drawing. Their direction is the normal of the drawn line for an
    equal aspect ratio of the axes.

    Parameters
    ----------
    ax : matplotlib axis
    curve : callable
        curve(t) -> (z, y), the drawn point of the surface at the parameter
        t (a length along the section, e.g. the height).
    at : sequence of numbers
        Parameters t of the marks.
    size : number, optional
        Length of the strokes in points; they are size/3 apart.
    color, lw : optional
    """

    from matplotlib.markers import MarkerStyle
    from matplotlib.path import Path
    from matplotlib.transforms import Affine2D

    pair = Path([(-0.5, -1/6), (0.5, -1/6), (-0.5, 1/6), (0.5, 1/6)],
                [Path.MOVETO, Path.LINETO, Path.MOVETO, Path.LINETO])
    for t0 in at:
        eps = 1e-4*max(abs(t0), 1e-9)
        p = np.asarray(curve(t0), float)
        dz, dy = np.asarray(curve(t0 + eps), float) - np.asarray(curve(t0 - eps), float)
        angle = np.arctan2(dz, -dy)  # direction of the normal of the drawn line
        marker = MarkerStyle(pair, transform=Affine2D().rotate(angle))
        ax.plot([p[0]], [p[1]], linestyle="none", marker=marker, markersize=size,
                markeredgewidth=lw, color=color)


class System:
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

    def __init__(self, surfaces, stop_index, wavelength, object_distance=np.inf, field_angle=0.0,
                 object_height=0.0, n_object=1.0, units="mm", entrance_pupil_radius=None,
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

    # paraxial optics:
    def _surface_power(self, s, n1, n2):
        """Paraxial power of the surface s, at the wavelength of the system
        for diffractive surfaces."""

        if isinstance(s, DiffractiveSurface):
            return s.paraxial_power(n1, n2, self.wavelength)

        return s.paraxial_power(n1, n2)

    def _surface_abcd(self, s, n1, n2, sigma):
        if isinstance(s, DiffractiveSurface):
            return s.abcd_matrix(n1, n2, sigma, self.wavelength)

        return s.abcd_matrix(n1, n2, sigma)

    def _paraxial_trace(self, y, u, first=0, last=None):
        """Trace a paraxial ray (y, u) given in the vertex plane of surface
        `first` (in front of it) through surfaces first...last - 1.

        Returns heights at the vertices and slopes behind the surfaces.
        """

        last = len(self.surfaces) if last is None else last
        n_s = self.n*self.sigma
        ys, us = [], []
        for i in range(first, last):
            s = self.surfaces[i]
            u = (n_s[i]*u - y*self._surface_power(s, n_s[i], n_s[i + 1]))/n_s[i + 1]
            ys.append(y)
            us.append(u)
            y = y + u*s.thickness

        return np.array(ys), np.array(us)

    def abcd_matrix(self):
        """ABCD matrix from the first to the last vertex, assembled from
        `pyoptics.abcd` elements (reduced angles, mirrors unfolded)."""

        n, sigma = self.n, self.sigma
        elements = []
        for i, s in enumerate(self.surfaces):
            if i > 0:
                elements.append(abcd.free_space(abs(self.surfaces[i - 1].thickness), n[i]))
            elements.append(self._surface_abcd(s, n[i], n[i + 1], sigma[i]))

        return abcd.compose(*elements)

    def to_abcd(self):
        """Equivalent `abcd.OpticalSystem` from the first vertex to the
        image plane (unfolded)."""

        n = self.n
        system = abcd.OpticalSystem(n=self.n_object)
        for i, s in enumerate(self.surfaces):
            system.element(self._surface_abcd(s, n[i], n[i + 1], self.sigma[i]), n=n[i + 1],
                           label=s.label)
            system.free_space(abs(s.thickness))

        return system

    def _matrix(self, first=0, last=None):
        """Matrix (reduced, unfolded) of the surfaces first...last - 1 from the
        vertex plane of `first` to the vertex plane of last - 1, from two
        paraxial traces."""

        n_s = self.n*self.sigma
        cols = []
        for y, nu in ((1.0, 0.0), (0.0, 1.0)):
            ys, us = self._paraxial_trace(y, nu/n_s[first], first, last)
            last_ = len(self.surfaces) if last is None else last
            cols.append([ys[-1], n_s[last_]*us[-1]])

        return np.array(cols).T

    def _ep_matrix(self):
        """(A, B) of the paraxial map (y, u) at z = 0 -> stop height, with
        true slopes u in object space."""

        memo = self.__dict__.get("_aim_memo") if self.__dict__.get("_constants") else None
        if memo is not None and "ep" in memo:  # fixed while rays are aimed
            return memo["ep"]
        ys1, _ = self._paraxial_trace(1.0, 0.0, 0, self.stop_index + 1)
        ys2, _ = self._paraxial_trace(0.0, 1.0, 0, self.stop_index + 1)
        if memo is not None:
            memo["ep"] = ys1[-1], ys2[-1]

        return ys1[-1], ys2[-1]

    def _pupils(self):
        a_s = self.surfaces[self.stop_index].semi_diameter
        A, B = self._ep_matrix()
        if A == 0:  # object space telecentric
            ep_z, ep_r = np.inf, np.inf
        else:
            ep_z = B/A
            ep_r = abs(a_s/A)
        # exit pupil: image of the stop through the surfaces behind it
        z_last = self.vertex_z[-1]
        ys, us = self._paraxial_trace(0.0, 1.0, self.stop_index)
        y_L, u_L = ys[-1], us[-1]
        if u_L == 0:
            return ep_z, ep_r, np.inf, np.inf
        xp_z = z_last - y_L/u_L
        ys, us = self._paraxial_trace(a_s, 0.0, self.stop_index)
        xp_r = abs(ys[-1] + us[-1]*(xp_z - z_last))

        return ep_z, ep_r, xp_z, xp_r

    def _object_slopes(self):
        """Finite object: object space slopes of the paraxial marginal ray
        (to the rim of the stop) and of the chief ray per unit object height."""

        a_s = self.surfaces[self.stop_index].semi_diameter
        A, B = self._ep_matrix()
        D = A*self.object_distance + B

        return a_s/D, -A/D

    def _paraxial_rays(self, field=None):
        """Paraxial marginal and chief rays: start (y, u) at z = 0. Paraxial
        data use the y component of the field."""

        field = _field_xy(self.max_field if field is None else field)[1]
        if self.infinite_object:
            ep_z, ep_r = self._pupils()[:2]
            if not np.isfinite(ep_z):
                raise NotImplementedError("Object at infinity and object space telecentric.")
            marginal = (ep_r, 0.0)
            u = np.tan(field)
            chief = (-u*ep_z, u)
        else:
            s = self.object_distance
            u_m, u_c = self._object_slopes()
            marginal = (u_m*s, u_m)
            u = u_c*field
            chief = (field + u*s, u)

        return marginal, chief

    def paraxial(self, field=None):
        """First order properties, see `Paraxial`.

        field : number, optional
            Field for the chief ray (default: the maximum field).
        """

        n = self.n
        n_s = n*self.sigma
        M = self._matrix()
        length = np.sum(np.abs([s.thickness for s in self.surfaces[:-1]]))
        try:
            cp = abcd.cardinal_points(M, length, n[0], n[-1])
            efl = cp.f_prime
        except ValueError:
            cp, efl = None, np.inf
        ep_z, ep_r, xp_z, xp_r = self._pupils()
        (y_m, u_m), (y_c, u_c) = self._paraxial_rays(field)
        ym, um = self._paraxial_trace(y_m, u_m)
        yc, uc = self._paraxial_trace(y_c, u_c)
        image_distance = -ym[-1]/um[-1] if um[-1] != 0 else np.inf
        image_height = yc[-1] + uc[-1]*image_distance
        if self.infinite_object:
            magnification = 0.0
        else:
            magnification = abcd.image(M, self.object_distance, n[0], n[-1])[1]
        bfl = cp.bfl*self.sigma[-1] if cp is not None else np.inf
        ffl = cp.ffl if cp is not None else np.inf
        na = abs(n_s[-1]*um[-1])
        f_number = efl/(2*ep_r) if self.infinite_object else 1/(2*na)
        lagrange = n_s[0]*(u_c*y_m - u_m*y_c)

        return Paraxial(efl, bfl, ffl, cp, ep_z, ep_r, xp_z, xp_r, image_distance, image_height,
                        magnification, f_number, na, lagrange, np.column_stack([ym, um]),
                        np.column_stack([yc, uc]), M)

    def seidel(self, field=None):
        """Seidel sums of the surfaces for the paraxial marginal ray at full
        aperture and the chief ray at field (default: maximum field).

        Ideal lenses have no Seidel sums (NaN). See `Seidel`.
        """

        (y_m, u_m), (y_c, u_c) = self._paraxial_rays(field)
        ym, um = self._paraxial_trace(y_m, u_m)
        yc, uc = self._paraxial_trace(y_c, u_c)
        n_s = self.n*self.sigma
        u_in = np.concatenate([[u_m], um[:-1]])
        ub_in = np.concatenate([[u_c], uc[:-1]])
        H = n_s[0]*(u_c*y_m - u_m*y_c)
        S = np.zeros((len(self.surfaces), 5))
        S_asph = np.zeros_like(S)
        for i, s in enumerate(self.surfaces):
            if isinstance(s, IdealLens) or not getattr(s, "has_seidel", True):
                S[i] = S_asph[i] = np.nan
                continue
            n1, n2 = n_s[i], n_s[i + 1]
            c, y, yb = s.c, ym[i], yc[i]
            A = n1*(u_in[i] + y*c)
            Ab = n1*(ub_in[i] + yb*c)
            diffractive = isinstance(s, DiffractiveSurface)
            if diffractive:
                if s.mirror:
                    S[i] = S_asph[i] = np.nan
                    continue
                # slopes behind the refraction alone, before the phase:
                phi_D = s.diffractive_power(self.wavelength)
                u_r = um[i] + y*phi_D/n2
            else:
                u_r = um[i]
            d_u = u_r/n2 - u_in[i]/n1
            d_1n = 1/n2 - 1/n1
            d_1n2 = 1/n2**2 - 1/n1**2
            S_I = -A**2*y*d_u
            S_II = -A*Ab*y*d_u
            S_III = -Ab**2*y*d_u
            S_IV = -H**2*c*d_1n
            S_V = -Ab**3*y*d_1n2 + c*d_1n*Ab*yb*(2*y*Ab - yb*A)
            # departure of the surface from the sphere to fourth order:
            a4 = s.fourth_order_departure()
            dS = 8*a4*(n2 - n1)
            if diffractive:
                # Sweatt model: a thin lens of index N -> infinity in the medium n2,
                # both surfaces with the curvature c (A, Ab are invariant under the
                # refraction; primes: behind the phase):
                Ap, Abp = A - y*phi_D, Ab - yb*phi_D
                S_I += -y/n2*(Ap**2*um[i] - A**2*u_r)
                S_II += -y/n2*(Ap*Abp*um[i] - A*Ab*u_r)
                S_III += -y/n2*(Abp**2*um[i] - Ab**2*u_r)
                S_V += (-y/n2**2*(Abp**3 - Ab**3)
                        + c/n2*yb*(Abp*(2*y*Abp - yb*Ap) - Ab*(2*y*Ab - yb*A)))
                # the r**4 term of the phase acts like an asphere; on a curved
                # substrate the phase phi(x, y) is spread over the longer arc of
                # the surface, which adds -c**2 phi_D to the r**4 term:
                dS += -8*s.diffractive_departure(self.wavelength) - c**2*phi_D
            S[i] = [S_I + dS*y**4, S_II + dS*y**3*yb, S_III + dS*y**2*yb**2, S_IV,
                    S_V + dS*y*yb**3]
            S_asph[i] = [dS*y**4, dS*y**3*yb, dS*y**2*yb**2, 0.0, dS*y*yb**3]
        tot = S.sum(axis=0)

        # Welford's sums are positive for undercorrected systems, whose OPD
        # (OPL_ray - OPL_chief) is negative at the rim:
        W = _seidel_waves(S, self.wavelength)
        W_tot = _seidel_waves(tot, self.wavelength)

        return Seidel(S, tot, *W_tot, W, S_asph)

    def fifth_order(self, field=None, **kwargs):
        """Fifth order (sixth order wavefront) aberration coefficients of the
        surfaces and their sums, W060 ... W511, next to the fourth order
        (Seidel) ones, from real rays; see `pyoptics.fifth_order`.

        Parameters
        ----------
        field : number, optional
            Default: the maximum field.
        **kwargs
            For `pyoptics.fifth_order.fifth_order()` (scale, samples).

        Returns
        -------
        pyoptics.fifth_order.FifthOrder
        """

        from .fifth_order import fifth_order

        return fifth_order(self, field, **kwargs)

    def _check_seidel_field(self, field):
        f = _field_xy(self.max_field if field is None else field)[1]
        if f == 0:
            raise ValueError("Needs a field (the system has max_field = 0).")

    def third_order(self, field=None):
        """Petzval sum, third order image surfaces and distortion, see
        `ThirdOrder`.

        Parameters
        ----------
        field : number, optional
            Field for the chief ray (default: the maximum field). The radii
            do not depend on it, the relative distortion grows with field**2.

        Returns
        -------
        ThirdOrder
        """

        self._check_seidel_field(field)
        sd = self.seidel(field)
        p = self.paraxial(field)
        n_k = (self.n*self.sigma)[-1]
        H2 = p.lagrange**2
        S_III, S_IV, S_V = sd.total[2:]
        P = S_IV/H2

        def radius(curvature):
            return np.inf if curvature == 0 else 1/curvature

        nu = n_k*p.marginal[-1, 1]

        return ThirdOrder(P, radius(-n_k*P), radius(-n_k*(S_III + S_IV)/H2),
                          radius(-n_k*(3*S_III + S_IV)/H2), radius(-n_k*(2*S_III + S_IV)/H2),
                          S_V/(2*nu*p.image_height))

    def lagrange_invariants(self, field=None):
        """Lagrange invariant H = n (u_chief y_marginal - u_marginal y_chief)
        behind every surface, from the paraxial marginal and chief rays.

        Parameters
        ----------
        field : number, optional
            Field of the chief ray (default: the maximum field).

        Returns
        -------
        H : (S,) array
            Equal to `paraxial().lagrange` behind every surface (the
            paraxial trace conserves it to rounding).
        """

        (y_m, u_m), (y_c, u_c) = self._paraxial_rays(field)
        ym, um = self._paraxial_trace(y_m, u_m)
        yc, uc = self._paraxial_trace(y_c, u_c)
        n_s = (self.n*self.sigma)[1:]

        return n_s*(uc*ym - um*yc)

    def sine_condition(self, py=None, N=20, clip=True):
        """Abbe's sine condition and Herschel's condition along real rays
        from the axial object point, see `SineCondition`.

        Parameters
        ----------
        py : array, optional
            Normalized pupil coordinates of the meridional rays (default:
            N points in (0, 1]).
        N : int, optional
            Number of rays if py is not given.
        clip : bool, optional
            Vignette rays outside the semi diameters.

        Returns
        -------
        SineCondition

        Notes
        -----
        For centred systems (the axis crossing and the pupils are those of
        the unfolded nominal axis). The paraxial reference rays are the
        marginal ray of `paraxial()`.
        """

        py = np.linspace(0.0, 1.0, N + 1)[1:] if py is None else np.atleast_1d(np.asarray(py, float))
        bundle = self.trace_pupil(0.0, 0.0, py, clip=clip)
        d0, dL = bundle.directions[0], bundle.directions[-1]
        P = bundle.points[-1]
        sign = self.sigma[-1]
        p = self.paraxial(0.0)
        (y_m, u_m), _ = self._paraxial_rays(0.0)
        u_p = sign*p.marginal[-1, 1]  # image space slope along the direction of travel
        sin_up = dL[:, 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            crossing = P[:, 2] - P[:, 1]*dL[:, 2]/dL[:, 1]
            if self.infinite_object:
                height = bundle.points[0][:, 1]
                sin_u = np.zeros_like(height)
                M = (height/sin_up)/(y_m/u_p)
                herschel = np.full_like(M, np.nan)
            else:
                sin_u = d0[:, 1]
                height = bundle.points[1][:, 1]
                M = (sin_u/sin_up)/(u_m/u_p)
                U, U_p = np.arcsin(sin_u), np.arcsin(sin_up)
                herschel = (np.sin(U/2)**2/np.sin(U_p/2)**2)/(u_m**2/u_p**2) - 1
            l_p = self.vertex_z[-1] + p.image_distance
            if np.isfinite(p.xp_z):
                factor = (l_p - p.xp_z)/(crossing - p.xp_z)
            else:
                factor = np.ones_like(M)

        return SineCondition(py, height, sin_u, sin_up, crossing, M*factor - 1, M - 1, herschel)

    def chromatic_seidel(self, d_wavelength, field=None):
        """Primary axial and lateral colour from the paraxial rays, see
        `ChromaticSeidel`.

        Parameters
        ----------
        d_wavelength : number
            Width of the band (in the length unit), the indices are taken at
            wavelength -+ d_wavelength/2 (e.g. 486.1 - 656.3 nm for F - C).
        field : number, optional
            Field for the chief ray (default: the maximum field).

        Returns
        -------
        ChromaticSeidel
        """

        n_short = self.with_wavelength(self.wavelength - d_wavelength/2).n
        n_long = self.with_wavelength(self.wavelength + d_wavelength/2).n
        sigma = self.sigma
        n_s = self.n*sigma
        dn_s = (n_short - n_long)*sigma
        (y_m, u_m), (y_c, u_c) = self._paraxial_rays(field)
        ym, um = self._paraxial_trace(y_m, u_m)
        yc, uc = self._paraxial_trace(y_c, u_c)
        u_in = np.concatenate([[u_m], um[:-1]])
        ub_in = np.concatenate([[u_c], uc[:-1]])
        C = np.zeros((len(self.surfaces), 2))
        for i, s in enumerate(self.surfaces):
            if isinstance(s, IdealLens) or (isinstance(s, DiffractiveSurface) and s.mirror):
                C[i] = np.nan
                continue
            n1, n2 = n_s[i], n_s[i + 1]
            A = n1*(u_in[i] + ym[i]*s.c)
            Ab = n1*(ub_in[i] + yc[i]*s.c)
            if isinstance(s, DiffractiveSurface):
                # Sweatt limit: the medium behind sees the invariants behind the
                # phase, the phase adds the change of its power over the band
                phi = s.diffractive_power(self.wavelength)
                d_phi = (s.diffractive_power(self.wavelength - d_wavelength/2)
                         - s.diffractive_power(self.wavelength + d_wavelength/2))
                Ap, Abp = A - ym[i]*phi, Ab - yc[i]*phi
                C[i] = [ym[i]*(Ap*dn_s[i + 1]/n2 - A*dn_s[i]/n1) + ym[i]**2*d_phi,
                        ym[i]*(Abp*dn_s[i + 1]/n2 - Ab*dn_s[i]/n1) + ym[i]*yc[i]*d_phi]
                continue
            d = dn_s[i + 1]/n2 - dn_s[i]/n1
            C[i] = [A*ym[i]*d, Ab*ym[i]*d]
        tot = C.sum(axis=0)
        nu = n_s[-1]*um[-1]

        return ChromaticSeidel(C, tot, -tot[0]/(nu*um[-1]), tot[1]/nu, n_short - n_long)

    # diffractive surfaces:
    def _diffractive_indices(self):
        return [i for i, s in enumerate(self.surfaces) if isinstance(s, DiffractiveSurface)]

    def kinoform_depth(self, surface):
        """Groove depth of the kinoform on a diffractive surface:
        design_order*lambda_0/abs(n' - n) with the indices on both sides at the
        design wavelength lambda_0 (`fresnel.kinoform_depth()`).

        Parameters
        ----------
        surface : int
            Index of a `DiffractiveSurface`.

        Returns
        -------
        depth : number
            In the length unit of the system.
        """

        s = self.surfaces[surface]
        if not isinstance(s, DiffractiveSurface):
            raise ValueError("Surface {} is not a DiffractiveSurface.".format(surface))
        wl0 = self.wavelength if s.design_wavelength is None else s.design_wavelength
        n = self.with_wavelength(wl0).n
        dn = abs(n[surface + 1] - n[surface]) if not s.mirror else 2*n[surface]

        return s.design_order*wl0/dn

    def diffraction_efficiency(self, wavelengths=None, surfaces=None):
        """Scalar efficiency of the traced orders of the diffractive surfaces.

        A kinoform with the groove depth of `kinoform_depth()` delays by
        alpha = p*lambda_0*Dn(lambda)/(lambda*Dn(lambda_0)) waves at the
        wavelength lambda (Dn: index step across the surface, p:
        design_order); the order m receives sinc**2(alpha - m) of the power
        (`fresnel.kinoform_efficiency()`), the rest goes into the other orders.
        Shadowing by the zone walls and the polarization are ignored (scalar
        thin element, good for zones much wider than the wavelength).

        Parameters
        ----------
        wavelengths : number or array, optional
            Vacuum wavelengths in the length unit (default: the system's).
        surfaces : sequence of int, optional
            Diffractive surfaces to include (default: all).

        Returns
        -------
        eta : array
            Product of the efficiencies of the surfaces, shape of wavelengths.
        """

        wls = np.atleast_1d(np.asarray(self.wavelength if wavelengths is None else wavelengths,
                                       dtype=float))
        surfaces = self._diffractive_indices() if surfaces is None else list(surfaces)
        eta = np.ones(len(wls))
        for i in surfaces:
            s = self.surfaces[i]
            depth = self.kinoform_depth(i)
            for j, wl in enumerate(wls):
                n = self.with_wavelength(wl).n
                dn = abs(n[i + 1] - n[i]) if not s.mirror else 2*n[i]
                alpha = depth*dn/wl
                eta[j] *= np.sinc(alpha - s.order)**2
        eta = eta.reshape(np.shape(self.wavelength if wavelengths is None else wavelengths))

        return eta

    def sweatt_model(self, index=1e4):
        """Copy of the system with every diffractive surface replaced by its
        Sweatt model.

        The phase of a `DiffractiveSurface` is turned into a thin layer of
        the index N(lambda) = n'(lambda) + index*lambda/lambda_s (lambda_s:
        the wavelength of the system), in front of the base surface: the
        front surface of the layer is the base surface moved along its
        normal by -m*lambda_s*phi(r)/(2*pi*index), the back surface is the
        base surface, so that the layer adds the optical path
        m*lambda*phi/(2*pi) + O(1/index) at every wavelength. For a large
        index the rays, the Seidel sums and the colour of the Sweatt model
        approach those of the diffractive surface (W. C. Sweatt, 1977).

        Parameters
        ----------
        index : number, optional
            Index step of the layer at the wavelength of the system.

        Returns
        -------
        System
            With two surfaces for every diffractive one (the stop index is
            moved accordingly; the layer has zero thickness).
        """

        other = self.copy()
        new, stop = [], other.stop_index
        wl_s_nm = self.wavelength_nm
        for i, s in enumerate(other.surfaces):
            if not isinstance(s, DiffractiveSurface):
                new.append(s)
                continue
            if s.mirror:
                raise ValueError("No Sweatt model for diffractive mirrors.")
            # index behind the surface as a function of the wavelength:
            j = max([k for k in range(i + 1) if other.surfaces[k].changes_medium], default=None)
            if j is None:
                n_obj = other.n_object
                medium = (lambda wl, n_obj=n_obj: n_obj)
            else:
                ref = other.surfaces[j]
                medium = (lambda wl, ref=ref: ref.index(wl, 1.0))
            K = float(index)
            layer = (lambda wl, medium=medium, K=K: medium(wl) + K*wl/wl_s_nm)
            scale = -s.order*self.wavelength/(2*pi*K)
            rn2 = s.norm_radius**2
            extra = tuple(scale*A/rn2**k for k, A in enumerate(s.phase, start=1))
            base = Surface(s.R, 0.0, conic=s.conic, aspheric=s.aspheric)
            front = _SweattSurface(base, extra, 0.0, material=layer,
                                   semi_diameter=s.semi_diameter, decenter=s.decenter,
                                   tilt=s.tilt, label=s.label)
            back = Surface(s.R, s.thickness, conic=s.conic, aspheric=s.aspheric,
                           material=medium, semi_diameter=s.semi_diameter, decenter=s.decenter,
                           tilt=s.tilt, coating=s.coating)
            if i < self.stop_index:
                stop += 1
            new.extend([front, back])
        other.surfaces = new
        other.stop_index = stop
        other.__dict__.pop("_constants", None)
        other.__dict__.pop("_aim_memo", None)

        return other

    # powers:
    def power(self):
        """Power of the system, n'/f' (reciprocal of the efl in air), from
        the paraxial matrix."""

        return -self._matrix()[1, 0]

    def surface_powers(self):
        """Paraxial powers c*(n' - n) of the surfaces (signed indices, so
        -2 n c for a mirror in a medium n), shape (S,)."""

        n_s = self.n*self.sigma

        return np.array([self._surface_power(s, n_s[i], n_s[i + 1])
                         for i, s in enumerate(self.surfaces)])

    def power_contributions(self):
        """Share of each surface in the power of the system: y_i phi_i/y_1
        for a ray that enters parallel to the axis (heights y_i at the
        vertices). The contributions add up to power() exactly. A surface far
        from the axis ray (large y) weighs more than its own power phi_i."""

        ys, _ = self._paraxial_trace(1.0, 0.0)

        return ys*self.surface_powers()

    def elements(self):
        """Index ranges (first, last) of the elements: runs of surfaces from
        a surface with glass behind it to the next one with air (or the
        background gas) behind it (cemented groups are one element). A
        mirror or ideal lens in air is an element of its own."""

        n = self.n
        out, first = [], None
        for i, s in enumerate(self.surfaces):
            if first is None:
                if not self._is_gap(n[i + 1]):
                    first = i
                elif s.mirror or isinstance(s, IdealLens):
                    out.append((i, i))
            elif self._is_gap(n[i + 1]):
                out.append((first, i))
                first = None

        return out

    def element_powers(self):
        """Powers of the elements() (thick lens powers in their surrounding
        media, phi = phi_1 + phi_2 - (t/n) phi_1 phi_2 for a singlet in air),
        shape (number of elements,)."""

        return np.array([-self._matrix(a, b + 1)[1, 0] for a, b in self.elements()])

    # pupil and field surfaces:
    def pupil_closeness(self, field=None):
        """Paraxial closeness of the surfaces to a pupil, the sub aperture
        ratio ``|y_m|/(|y_m| + |y_c|)`` of the marginal ray height y_m (full
        aperture) and the chief ray height y_c (field, default: the maximum
        field) at each vertex, shape (S,).

        1 at a pupil (stop, y_c = 0), 0 at a field surface (object, image
        or an intermediate image, y_m = 0). Near a pupil a surface acts on
        all fields alike (spherical aberration, power), near a field on each
        field point separately (distortion, field curvature; dust and
        defects there are imaged sharply). The ratio does not depend on the
        field to first order: y_c is linear in the field, but its sign is
        lost, so a surface on either side of the stop gets the same value.
        See `footprints()` for the real ray version.
        """

        self._check_seidel_field(field)
        (y_m, u_m), (y_c, u_c) = self._paraxial_rays(field)
        ym, _ = self._paraxial_trace(y_m, u_m)
        yc, _ = self._paraxial_trace(y_c, u_c)
        a, b = np.abs(ym), np.abs(yc)
        with np.errstate(invalid="ignore"):
            return np.where(a + b > 0, a/(a + b), np.nan)

    def footprints(self, fields=None, N=15, n_rim=64, relative_to="footprint", clip=True):
        """Footprints of the ray bundles of field points on the surfaces and
        the closeness of the surfaces to a pupil from real rays.

        For each field, a grid of rays over the entrance pupil (with its rim)
        is traced. On each surface (in its local frame) the footprint of the
        bundle (convex hull of the ray hits) has an area A and the radius
        sqrt(A/pi) of the circle of equal area. The ratio of that radius to
        the semi diameter r that the rays of all fields fill (the largest
        distance of any ray from the vertex), i.e. (A/(pi r**2))**0.5, tells
        how much of the surface a single field point lights up: 1 at a
        pupil, where all bundles overlap, and near 0 at a field surface,
        where each field point lights a small patch. ratio**2 is the share
        of the used area (the disc of radius r) that a single field fills;
        the ratio lies between 0 and 1. For a rotationally symmetric system the total radius
        is centre + radius of the bundle of the largest field, and the ratio
        of that field matches the paraxial `pupil_closeness()`.

        Parameters
        ----------
        fields : sequence, optional
            Fields (numbers for y fields or (x, y) pairs). Default: 0, 0.5
            and 1 times the maximum field; with rotational symmetry the
            fields of opposite sign light up mirrored footprints of equal
            reach.
        N : int, optional
            Rays across the pupil diameter of the grid.
        n_rim : int, optional
            Rays on the rim of the pupil, which outline the footprints.
        relative_to : "footprint" or "aperture", optional
            Divide by the semi diameter that all fields fill (default) or
            by the semi diameter of the surface (y_max/y_max_possible with
            the clear aperture, smaller where the apertures have margins;
            NaN for surfaces without one).
        clip : bool, optional
            Vignette rays outside the semi diameters.

        Returns
        -------
        Footprints
        """

        if fields is None:
            fx, fy = _field_xy(self.max_field)
            if fx == 0 and fy == 0:
                raise ValueError("Needs a field (the system has max_field = 0).")
            fields = [(t*fx, t*fy) for t in (0.0, 0.5, 1.0)]
        if relative_to not in ("footprint", "aperture"):
            raise ValueError("relative_to must be 'footprint' or 'aperture'.")
        _, PX, PY, inside = self._pupil_grid(N)
        phi = 2*np.pi*np.arange(n_rim)/n_rim
        px = np.concatenate([PX[inside], np.sin(phi)])
        py = np.concatenate([PY[inside], np.cos(phi)])
        frames = self.frames()[0]
        S = len(self.surfaces)
        centre = np.full((len(fields), S, 2), np.nan)
        radius = np.full((len(fields), S), np.nan)
        reach = np.zeros(S)
        for k, f in enumerate(fields):
            bundle = self.trace_pupil(f, px, py, clip=clip)
            ok = bundle.valid
            if not np.any(ok):
                continue
            for i, (o, R) in enumerate(frames):
                Q = ((bundle.points[i + 1, ok] - o) @ R)[:, :2]
                centre[k, i] = 0.5*(Q.min(axis=0) + Q.max(axis=0))
                radius[k, i] = np.sqrt(_hull_area(Q)/np.pi)
                reach[i] = max(reach[i], np.max(np.hypot(*Q.T)))
        if relative_to == "aperture":
            reach = np.array([np.nan if s.semi_diameter is None else s.semi_diameter
                              for s in self.surfaces])
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all rays lost: NaN
            ratio = radius/reach
            closeness = np.nanmean(ratio, axis=0)

        return Footprints(list(fields), centre, radius, reach, ratio, closeness)

    # real rays:
    def rays(self, field=None, px=0.0, py=0.0, aim=None):
        """Rays from an object point through points of the entrance pupil.

        With ``wide_angle``, the rays start on a plane normal to their
        direction, at the points (a, b) along the axes (e1, e2) of
        `field_direction()` from the point where the plane meets the axis
        (the paraxial entrance pupil plane on the axis). The chief ray is
        aimed at the centre of the stop by continuation in the field angle
        from the axis, and the start of the other rays is the linear map of
        their stop targets around it (its Jacobian), which follows an
        entrance pupil that moves, tilts and grows with the field; without
        ray aiming that linear estimate is used as it is.

        Parameters
        ----------
        field : number or pair, optional
            Field angle in radians (object at infinity) or object height; a number
            is a y field, a pair (x, y). Default: the maximum field.
        px, py : numbers or arrays, optional
            Normalized entrance pupil coordinates (broadcast against each other).
        aim : bool, optional
            Ray aiming at the real stop (default: self.ray_aiming).

        Returns
        -------
        Rays
            Start points, directions and optical paths for `trace()`.
        """

        field = self.max_field if field is None else field

        return self._rays_fields([field], px, py, aim)[0]

    def _rays_fields(self, fields, px=0.0, py=0.0, aim=None):
        """`rays()` of the same pupil points at several fields: a list of
        Rays, one per field. With ray aiming, the rays of all fields are
        aimed together (one Newton iteration for all of them; the same rays
        as one field at a time)."""

        px, py = np.broadcast_arrays(np.atleast_1d(np.asarray(px, float)),
                                     np.atleast_1d(np.asarray(py, float)))
        px, py = px.ravel(), py.ravel()
        guesses = []
        ep_z = None
        if self.infinite_object:
            ep_z, ep_r = self._pupils()[:2]
        if not self._wide:
            if not self.infinite_object:
                u_m, u_c = self._object_slopes()
        for field in fields:
            if self._wide:
                guesses.append(self._wide_guess(field, px, py))
            elif self.infinite_object:
                guesses.append((px*ep_r, py*ep_r))
            else:
                fx, fy = _field_xy(field)
                guesses.append((u_c*fx + px*u_m, u_c*fy + py*u_m))
        if self.ray_aiming if aim is None else aim:
            if self._wide:
                guesses = [self._aim(f, a, b, px, py) for f, (a, b) in zip(fields, guesses)]
            else:
                guesses = self._aim_fields(fields, guesses, px, py)

        return [self._launch(f, a, b, ep_z) for f, (a, b) in zip(fields, guesses)]

    @property
    def _wide(self):
        return getattr(self, "wide_angle", False) and self.infinite_object

    def _launch_distance(self, ep_z):
        """Distance of the start plane of wide angle rays from the axis
        point of the launch plane: beyond the first surface for any
        direction."""

        s = self.surfaces[0]
        h = s.semi_diameter
        if h is None:
            h = max(np.sum(np.abs([t.thickness for t in self.surfaces])), 1.0)
        sag = np.nan_to_num(s.sag(np.array([h*h]))[0], nan=abs(s.R) if np.isfinite(s.R) else h)

        return 1.1*np.hypot(h, abs(ep_z) + abs(sag)) + 0.05*h

    def _launch(self, field, a, b, ep_z=None):
        """Rays through the points (a, b) of the paraxial entrance pupil plane
        (object at infinity) or from the object point with the slopes
        (a, b) = (dx/dz, dy/dz) (finite object); wide angle: through the
        points (a, b) of the plane normal to the rays at the axis point of
        the paraxial entrance pupil. ep_z: the entrance pupil, if known."""

        n0 = self.n_object
        fx, fy = _field_xy(field)
        if ep_z is None and self.infinite_object:
            ep_z = self._constants[2] if self.__dict__.get("_constants") else self._pupils()[0]
        if self._wide:
            d = field_direction(field)
            e1, e2 = _launch_basis(d)
            a, b = np.asarray(a, float), np.asarray(b, float)
            E = np.array([0.0, 0.0, ep_z]) + a[:, None]*e1 + b[:, None]*e2
            L = self._launch_distance(ep_z)
            P = E - L*d
            d = np.tile(d, (len(a), 1))
            opl = np.full(len(a), -n0*L)
        elif self.infinite_object:
            E = np.stack([a, b, np.full(len(a), ep_z)], axis=-1)
            if isinstance(field, _RayFields):
                d = np.stack([np.tan(fx), np.tan(fy), np.ones(len(a))], axis=-1)
                d = d/_norm(d)[:, None]
            else:
                d = np.array([np.tan(fx), np.tan(fy), 1.0])
                d = np.tile(d/_norm(d), (len(a), 1))
            scale = max(np.sum(np.abs([s.thickness for s in self.surfaces])), 1.0)
            z0 = min(0.0, ep_z) - 0.1*scale
            P = E - ((ep_z - z0)/d[:, 2])[:, None]*d
            opl = n0*_dot(P - [0.0, 0.0, ep_z], d)
        else:
            d = np.stack([a, b, np.ones(len(a))], axis=-1)
            d /= _norm(d)[:, None]
            if isinstance(field, _RayFields):
                P = np.stack([fx, fy, np.full(len(a), -self.object_distance)], axis=-1)
            else:
                P = np.tile(np.array([fx, fy, -self.object_distance]), (len(a), 1))
            opl = np.zeros(len(a))

        return Rays(P, d, opl)

    def _wide_chief(self, field):
        """Launch parameters (a, b) of the wide angle chief ray through the
        centre of the stop and the inverse Jacobian of its stop hit with
        respect to (a, b), by continuation in the field angle from the axis
        (cached for the state of the system; with aim_warm_start the cached
        ray of a changed system is tried first)."""

        cache = self.__dict__.get("_aim_cache")
        if cache is None:
            cache = self.__dict__["_aim_cache"] = _SharedCache()
        fx, fy = _field_xy(field)
        key = ("wide chief", fx, fy)
        state = self._state_key()
        entry = cache.get(key)
        if entry is not None and entry[0] == state:
            return entry[1]
        a_s = self.surfaces[self.stop_index].semi_diameter
        zero = np.zeros(1)
        a = b = None
        if entry is not None and self.aim_warm_start:
            a, b, done = self._newton_aim(field, np.array([entry[1][0]]), np.array([entry[1][1]]),
                                          zero, zero, iterations=8, polish=True)
            if not done[0]:
                a = b = None
        if a is None:
            n = max(1, int(np.ceil(np.hypot(fx, fy)/self.wide_angle_step - 1e-9)))
            a, b = zero.copy(), zero.copy()
            for k in range(1, n + 1):
                a_k, b_k, done = self._newton_aim((fx*k/n, fy*k/n), a, b, zero, zero,
                                                  iterations=12)
                if not done[0]:
                    raise ValueError("Wide angle aiming of the chief ray failed at the field "
                                     "({:.4g}, {:.4g}) rad.".format(fx*k/n, fy*k/n))
                a, b = a_k, b_k
        # Jacobian of the stop hit by central differences:
        h = 1e-6*max(a_s, 1e-12)
        A = np.array([a[0] + h, a[0] - h, a[0], a[0]])
        B = np.array([b[0], b[0], b[0] + h, b[0] - h])
        hx, hy = self._stop_hits(field, A, B)
        J = np.array([[hx[0] - hx[1], hx[2] - hx[3]], [hy[0] - hy[1], hy[2] - hy[3]]])/(2*h)
        result = (float(a[0]), float(b[0]), np.linalg.inv(J))
        if len(cache) >= 256:
            cache.pop(next(iter(cache)))
        cache.pop(key, None)
        cache[key] = (state, result)

        return result

    def _wide_guess(self, field, px, py):
        """Start (a, b) of wide angle rays: the linear map of the stop around
        the chief ray."""

        a_c, b_c, Jinv = self._wide_chief(field)
        a_s = self.surfaces[self.stop_index].semi_diameter
        sign = np.sign(self._ep_matrix()[0])
        tx, ty = sign*px*a_s, sign*py*a_s

        return a_c + Jinv[0, 0]*tx + Jinv[0, 1]*ty, b_c + Jinv[1, 0]*tx + Jinv[1, 1]*ty

    def real_entrance_pupil(self, field=None, n_rim=64):
        """The real entrance pupil of a field point (object at infinity).

        The bundle of parallel rays that fills the stop, seen from the field
        point: its position (where the chief ray crosses the axis) and its
        area in a plane normal to the rays. In a wide angle lens both change
        with the field: the pupil moves forwards and turns towards the
        field, and its projected area can grow (notebook 436, fisheye
        lenses). The rim rays are aimed at the rim of the stop.

        Parameters
        ----------
        field : number or pair, optional
            Default: the maximum field.
        n_rim : int, optional
            Rays on the rim.

        Returns
        -------
        RealPupil
        """

        if not self.infinite_object:
            raise NotImplementedError("The real entrance pupil needs an object at infinity.")
        field = self.max_field if field is None else field
        phi = 2*np.pi*np.arange(n_rim)/n_rim
        chief = self.rays(field, 0.0, 0.0, aim=True)
        rim = self.rays(field, np.sin(phi), np.cos(phi), aim=True)
        d = chief.directions[0]
        e1, e2 = _launch_basis(d)
        Q = rim.points - chief.points[0]
        uv = np.stack([_dot(Q, e1), _dot(Q, e2)], axis=-1)
        u, v = uv.T
        area = 0.5*abs(np.sum(u*np.roll(v, -1) - np.roll(u, -1)*v))
        # crossing of the chief ray with the axis (closest approach):
        P = chief.points[0]
        r2 = d[0]**2 + d[1]**2
        if r2 < 1e-24:
            z = self._pupils()[0]
        else:
            t = -(P[0]*d[0] + P[1]*d[1])/r2
            z = P[2] + t*d[2]

        return RealPupil(field, float(z), float(area), float(np.ptp(u)), float(np.ptp(v)), uv,
                         chief)

    def _stop_hits(self, field, a, b):
        """Ray hits on the stop in its local frame."""

        bundle = self.trace(self._launch(field, a, b), clip=False, last=self.stop_index)
        o, R = self.frames()[0][self.stop_index]
        Q = (bundle.points[-1] - o) @ R

        return Q[:, 0], Q[:, 1]

    def _aim(self, field, a, b, px, py):
        """Launch parameters (a, b) of the rays that hit the stop at (px, py)
        times its semi diameter: Newton's method from the paraxial guess.
        Rays for which that fails (a strong pupil aberration, as in high NA
        lenses, sends the paraxial guess outside the aspheres or the spheres
        of the lens, or Newton's method converges to a ray that passes the
        stop on a folded path far outside the clear apertures) are aimed by
        continuation: in steps from the nearest aimed ray (or the chief ray)
        to the target, each step starting from the previous solution, with
        the steps halved where Newton's method still fails. The rays are
        aimed outwards in rings, each from the rays aimed before.

        The surface frames and indices are computed once for all traces."""

        # aimed rays of the same field and pupil points: returned again for
        # the same state of the system; with aim_warm_start also the start
        # of Newton's method for a changed system (an optimizer aims the
        # same rays of slightly changed systems over and over). The cache
        # is shared by the copies of the system.
        return self._aim_fields([field], [(a, b)], px, py)[0]

    def _aim_fields(self, fields, guesses, px, py):
        """`_aim()` of the same pupil points at several fields, from the
        guesses [(a, b), ...] of each field: the fields not in the cache are
        aimed together, one Newton iteration for the rays of all of them.
        Returns [(a, b), ...]."""

        cache = self.__dict__.get("_aim_cache")
        if cache is None:
            cache = self.__dict__["_aim_cache"] = _SharedCache()
        state = self._state_key()
        out = [None]*len(fields)
        cold, warm = [], []
        for j, field in enumerate(fields):
            key = (tuple(float(v) for v in _field_xy(field)), px.tobytes(), py.tobytes())
            entry = cache.get(key)
            if entry is not None and entry[0] == state:
                out[j] = entry[1].copy(), entry[2].copy()
            elif entry is not None and self.aim_warm_start:
                warm.append((j, key, entry[1:]))
            else:
                cold.append((j, key, None))
        if cold or warm:
            self._constants = None
            self._constants = self.frames(), self.n, self._pupils()[0]
            self._aim_memo = {}
            try:
                # wide angle rays start from planes that turn with the
                # field: one field at a time
                batches = [[m] for m in cold + warm] if self._wide else [cold, warm]
                for group in batches:
                    if not group:
                        continue
                    n = len(px)
                    if self._wide:
                        field = fields[group[0][0]]
                    else:
                        xy = [_field_xy(fields[j]) for j, _, _ in group]
                        field = _RayFields(np.repeat([f[0] for f in xy], n),
                                           np.repeat([f[1] for f in xy], n))
                    a = np.concatenate([np.asarray(guesses[j][0], float) for j, _, _ in group])
                    b = np.concatenate([np.asarray(guesses[j][1], float) for j, _, _ in group])
                    w = None
                    if group[0][2] is not None:
                        w = tuple(np.concatenate([e[k] for _, _, e in group]) for k in range(2))
                    a, b = self._aim_rays(field, a, b, np.tile(px, len(group)), np.tile(py, len(group)),
                                          w, np.repeat(np.arange(len(group)), n))
                    for g, (j, key, _) in enumerate(group):
                        sl = slice(g*n, (g + 1)*n)
                        out[j] = a[sl].copy(), b[sl].copy()
                        if len(cache) >= 256:
                            cache.pop(next(iter(cache)))
                        cache.pop(key, None)
                        cache[key] = (state, a[sl].copy(), b[sl].copy())
            finally:
                self._constants = None
                self._aim_memo = None

        return out

    def _aim_rays(self, field, a, b, px, py, warm=None, groups=None):
        """Aim the rays: field is the field of all rays or their fields
        (`_RayFields`), groups the field of each ray (an index; each group
        is aimed as if alone: its own spread, outliers, chief ray and rings
        of the continuation)."""

        a_s = self.surfaces[self.stop_index].semi_diameter
        sign = np.sign(self._ep_matrix()[0]) if self.infinite_object else 1.0
        tx, ty = sign*px*a_s, sign*py*a_s
        a0, b0 = np.asarray(a, float), np.asarray(b, float)
        if groups is None:
            groups = np.zeros(len(a0), int)
        members = [np.flatnonzero(groups == g) for g in range(groups.max() + 1 if len(groups) else 0)]
        if warm is not None:
            # from the aimed rays of a nearby system; where they fail, from the paraxial guess
            a_w, b_w = (np.where(np.isfinite(w), w, g) for w, g in zip(warm, (a0, b0)))
            a, b, done = self._newton_aim(field, a_w, b_w, tx, ty, iterations=6, polish=True)
            if not np.all(done):
                a_p, b_p, done_p = self._newton_aim(_sub(field, ~done), a0[~done], b0[~done],
                                                    tx[~done], ty[~done], iterations=6)
                a, b = a.copy(), b.copy()
                a[~done], b[~done] = a_p, b_p
                done = done.copy()
                done[~done] = done_p
        else:
            a, b, done = self._newton_aim(field, a, b, tx, ty, iterations=6)
        # a solution far from the paraxial guess (more than twice the spread
        # of the guesses over the pupil of its field away) passes the stop on
        # a folded path: aim it by continuation instead
        spread = np.zeros(len(a0))
        for m in members:
            sp = np.max(np.hypot(a0[m] - np.mean(a0[m]), b0[m] - np.mean(b0[m])), initial=0.0)
            if not self.infinite_object:
                sp = max(sp, abs(self._object_slopes()[0]))
            spread[m] = sp
        with np.errstate(invalid="ignore"):
            done = done & ((spread <= 0) | (np.hypot(a - a0, b - b0) <= 2*spread))
        for m in members:
            done[m] = done[m] & ~self._aim_outliers(a[m], b[m], tx[m], ty[m], done[m], a_s)
        if np.all(done):
            return a, b
        a, b = a.copy(), b.copy()
        # aimed rays of each field: their targets and launch parameters
        known_t = [np.stack([tx[m][done[m]], ty[m][done[m]]], axis=-1) for m in members]
        known_ab = [np.stack([a[m][done[m]], b[m][done[m]]], axis=-1) for m in members]
        # fields without an aimed ray: from the chief ray
        empty = [g for g, m in enumerate(members) if len(m) and not np.any(done[m])]
        if empty:
            first = np.array([members[g][0] for g in empty])
            f_c = _sub(field, first)
            if self._wide:
                a_c, b_c = (np.array([v]) for v in self._wide_chief(field)[:2])
            elif self.infinite_object:
                a_c, b_c = np.zeros(len(empty)), np.zeros(len(empty))
            else:
                u_c = self._object_slopes()[1]
                fx, fy = _field_xy(f_c)
                a_c, b_c = u_c*np.broadcast_to(fx, len(empty)), u_c*np.broadcast_to(fy, len(empty))
            a_c, b_c, _ = self._newton_aim(f_c, a_c, b_c, np.zeros(len(empty)), np.zeros(len(empty)))
            for k, g in enumerate(empty):
                known_t[g], known_ab[g] = np.zeros((1, 2)), np.array([[a_c[k], b_c[k]]])
        lost = [m[~done[m]] for m in members]
        # small steps keep the rays on the physical branch (large ones can
        # converge to rays that pass the stop on folded paths outside the
        # clear apertures):
        h = a_s/8
        while any(len(lo) for lo in lost):
            # this ring of each field: the lost rays within one step of its
            # aimed region, from the nearest aimed ray of the field
            # (a k-d tree: a brute force search costs len(lost)*len(known),
            # quadratic in the number of rays)
            ring_i, ring_t0, ring_ab, ring_steps, ring_g = [], [], [], [], []
            for g, lo in enumerate(lost):
                if not len(lo):
                    continue
                dist, nearest = cKDTree(known_t[g]).query(np.stack([tx[lo], ty[lo]], axis=-1))
                ring = dist <= dist.min() + h
                steps = max(1, int(np.ceil((dist.min() + h)/h - 1e-9)))
                k = nearest[ring]
                ring_i.append(lo[ring])
                ring_t0.append(known_t[g][k])
                ring_ab.append(known_ab[g][k])
                ring_steps.append(np.full(len(k), steps))
                ring_g.append(np.full(len(k), g))
                lost[g] = lo[~ring]
            i, t0, ab = np.concatenate(ring_i), np.concatenate(ring_t0), np.concatenate(ring_ab)
            st, rg = np.concatenate(ring_steps), np.concatenate(ring_g)
            a_r, b_r = ab[:, 0].copy(), ab[:, 1].copy()
            for steps in np.unique(st):
                q = st == steps
                iq = i[q]
                a_q, b_q = a_r[q], b_r[q]
                for j in range(steps):
                    a_q, b_q = self._continue_aim(_sub(field, iq), a_q, b_q, t0[q, 0], t0[q, 1],
                                                  tx[iq], ty[iq], j/steps, (j + 1)/steps)
                a_r[q], b_r[q] = a_q, b_q
            ok = np.isfinite(a_r + b_r)
            a[i[ok]], b[i[ok]] = a_r[ok], b_r[ok]
            for g in np.unique(rg):
                q = ok & (rg == g)
                known_t[g] = np.concatenate([known_t[g], np.stack([tx[i[q]], ty[i[q]]], axis=-1)])
                known_ab[g] = np.concatenate([known_ab[g], np.stack([a_r[q], b_r[q]], axis=-1)])

        return a, b

    @staticmethod
    def _aim_outliers(a, b, tx, ty, done, a_s):
        """Rays whose launch parameters leave the smooth map from stop hits
        to launch parameters of the others: a folded path that reaches the
        stop point through another part of a surface in front of it, close
        enough to the paraxial guess to pass the spread test. The map is a
        least squares cubic over the converged rays (twice, without the
        outliers of the first fit); a ray is an outlier when it is more than
        20 times the median residual and 1e-6 off."""

        out = np.zeros(len(a), bool)
        idx = np.flatnonzero(done & np.isfinite(a + b))
        if len(idx) < 30:
            return out
        u, v = tx[idx]/a_s, ty[idx]/a_s
        M = np.stack([u**i*v**j for i in range(4) for j in range(4 - i)], axis=-1)
        keep = np.ones(len(idx), bool)
        for _ in range(2):
            coef = np.linalg.lstsq(M[keep], np.stack([a[idx], b[idx]], -1)[keep], rcond=None)[0]
            res = np.hypot(*(M @ coef - np.stack([a[idx], b[idx]], -1)).T)
            keep = res <= max(20*np.median(res[keep]), 1e-6)
        out[idx[~keep]] = True

        return out

    def _continue_aim(self, field, a, b, tx0, ty0, tx1, ty1, s0, s1, depth=0):
        """Aim from the solutions (a, b) for the stop hits t0 + s0*(t1 - t0)
        to those for t0 + s1*(t1 - t0), bisecting the step for the rays that
        fail (NaN where they still fail after 6 bisections)."""

        a_n, b_n, done = self._newton_aim(field, a, b, tx0 + s1*(tx1 - tx0), ty0 + s1*(ty1 - ty0),
                                          iterations=5)
        if np.all(done):
            return a_n, b_n
        a_n, b_n = a_n.copy(), b_n.copy()
        bad = ~done
        if depth == 6:
            a_n[bad], b_n[bad] = np.nan, np.nan
            return a_n, b_n
        s_m = (s0 + s1)/2
        sub = (tx0[bad], ty0[bad], tx1[bad], ty1[bad])
        f_bad = _sub(field, bad)
        a_m, b_m = self._continue_aim(f_bad, a[bad], b[bad], *sub, s0, s_m, depth + 1)
        ok = np.isfinite(a_m + b_m)
        a_m[ok], b_m[ok] = self._continue_aim(_sub(f_bad, ok), a_m[ok], b_m[ok],
                                              *(v[ok] for v in sub), s_m, s1, depth + 1)
        a_n[bad], b_n[bad] = a_m, b_m

        return a_n, b_n

    def _newton_aim(self, field, a, b, tx, ty, iterations=30, polish=False):
        """Newton's method for the stop hits (tx, ty); also returns which
        rays converged. Rays that converged (or failed) drop out of the
        iteration; the finite difference rays are traced together with the
        rays themselves."""

        a_s = self.surfaces[self.stop_index].semi_diameter
        scale = max(a_s, 1e-12)
        eps = 1e-6*scale if self.infinite_object else 1e-6*max(abs(self._object_slopes()[0]), 1e-12)
        a, b = np.array(a, dtype=float), np.array(b, dtype=float)
        tx, ty = np.broadcast_to(tx, a.shape), np.broadcast_to(ty, a.shape)
        hit = np.zeros(len(a), dtype=bool)  # residual known to be below the tolerance
        active = np.arange(len(a))
        for it in range(iterations + 1):
            n = len(active)
            if n == 0:
                break
            a_i, b_i = a[active], b[active]
            last = it == iterations
            if last:  # only the residual
                hx, hy = self._stop_hits(_sub(field, active), a_i, b_i)
            else:
                h_x, h_y = self._stop_hits(_sub(field, np.tile(active, 3)),
                                           np.concatenate([a_i, a_i + eps, a_i]),
                                           np.concatenate([b_i, b_i, b_i + eps]))
                hx, hy = h_x[:n], h_y[:n]
            rx, ry = hx - tx[active], hy - ty[active]
            res = np.hypot(rx, ry)
            hit[active] = res < 1e-9*scale
            # converged, or no finite residual: done iterating
            # (polish: at least one step, from a start that is already close,
            # so that the result is as accurate as from a far start)
            stop = ~np.isfinite(rx + ry) | ((res < 1e-13*scale) & (it > 0 or not polish))
            if last:
                break
            h1x, h1y, h2x, h2y = h_x[n:2*n], h_y[n:2*n], h_x[2*n:], h_y[2*n:]
            J00, J10 = (h1x - hx)/eps, (h1y - hy)/eps
            J01, J11 = (h2x - hx)/eps, (h2y - hy)/eps
            with np.errstate(invalid="ignore", divide="ignore"):
                det = J00*J11 - J01*J10
                da = (J11*rx - J01*ry)/det
                db = (-J10*rx + J00*ry)/det
                ok = np.isfinite(da + db) & ~stop
            a[active[ok]] -= da[ok]
            b[active[ok]] -= db[ok]
            # rays that took no step keep their residual
            active = active[ok]
        done = hit
        # a solution far outside the clear apertures passes the stop on a
        # folded path (a wrong branch of the aspheres or spheres):
        if np.any(done):
            done[done] = self._inside_apertures(_sub(field, done), a[done], b[done], 1.05)

        return a, b, done

    def _inside_apertures(self, field, a, b, margin):
        """Whether the rays stay within margin times the semi diameters of
        all surfaces."""

        bundle = self.trace(self._launch(field, a, b), clip=False, last=len(self.surfaces) - 1)
        inside = np.ones(len(a), dtype=bool)
        frames = self.frames()[0]
        for i, s in enumerate(self.surfaces):
            if s.semi_diameter is None or isinstance(s, CoordinateBreak):
                continue
            o, R = frames[i]
            Q = (bundle.points[i + 1] - o) @ R
            with np.errstate(invalid="ignore"):
                inside &= ~(np.hypot(Q[:, 0], Q[:, 1]) > margin*s.semi_diameter)

        return inside

    def trace(self, rays, clip=True, last=None):
        """Trace rays through the system.

        Geometry and optical path only: the rays keep their power at every
        surface (no Fresnel or coating losses; use `trace_polarization()`
        for those, and `ray_power()` for energy maps).

        Parameters
        ----------
        rays : Rays
            Start points (in object space, in front of the first surface),
            unit directions and optical path, e.g. from `rays()`.
        clip : bool, optional
            Vignette rays outside the semi diameters.
        last : int, optional
            Stop at this surface (no image plane); default: trace to the
            image plane.

        Returns
        -------
        RayBundle
        """

        P = np.array(rays.points, dtype=float).reshape(-1, 3)
        d = np.array(rays.directions, dtype=float).reshape(-1, 3)
        opl = np.array(rays.opl, dtype=float).reshape(-1)
        n = self.n
        frames, (o_img, R_img) = self.frames()
        valid = np.ones(len(P), dtype=bool)
        points, directions, opls = [P], [d], [opl]
        n_surf = len(self.surfaces) if last is None else last + 1
        # the kernel's surface parameters: packed once while the system is
        # fixed (while rays are aimed: many traces of few rays each)
        cache = self.__dict__.get("_aim_memo") if self.__dict__.get("_constants") else None
        packed = cache.get(("pack", n_surf)) if cache is not None else None
        if packed is None:
            kinds = [_raytrace_numba.surface_kind(s, _kernel_types()) for s in self.surfaces[:n_surf]]
            if use_numba and _raytrace_numba.available and None not in kinds:
                packed = _raytrace_numba.pack(frames[:n_surf], self.surfaces[:n_surf], kinds)
                if cache is not None:
                    cache[("pack", n_surf)] = packed
        if packed is not None and use_numba and _raytrace_numba.available:
            points, directions, opls, valid = _raytrace_numba.run(packed, P, d, opl, n, clip)
            P, d, opl = points[-1], directions[-1], opls[-1]
            points, directions, opls = list(points), list(directions), list(opls)
            n_surf = 0  # traced
        for i in range(n_surf):
            s = self.surfaces[i]
            if isinstance(s, CoordinateBreak):
                points.append(P)
                directions.append(d)
                opls.append(opl)
                continue
            o, R = frames[i]
            # local coordinates (row vectors: x @ R = R.T x):
            P_l, d_l = (P - o) @ R, d @ R
            t = s.intersect(P_l, d_l)
            Q = P_l + t[:, None]*d_l
            opl = opl + n[i]*t
            if clip and s.semi_diameter is not None:
                valid &= np.hypot(Q[:, 0], Q[:, 1]) <= s.semi_diameter*(1 + 1e-9)
            if isinstance(s, (GratingSurface, DiffractiveSurface, ZernikePhaseSurface)):
                d_l, dopl = s.deflect(Q, d_l, n[i], n[i + 1], self.wavelength)
            else:
                d_l, dopl = s.deflect(Q, d_l, n[i], n[i + 1])
            P, d = o + Q @ R.T, d_l @ R.T
            opl = opl + dopl
            valid &= np.isfinite(t) & np.all(np.isfinite(d), axis=-1)
            P, d, opl = self._lose(P, d, opl, valid)
            points.append(P)
            directions.append(d)
            opls.append(opl)
        if last is None:
            normal = R_img[:, 2]
            with np.errstate(invalid="ignore", divide="ignore"):
                t = _dot(o_img - P, normal)/_dot(d, normal)
            P = P + t[:, None]*d
            opl = opl + n[-1]*t
            valid &= np.isfinite(t)
            P, d, opl = self._lose(P, d, opl, valid)
            points.append(P)
            directions.append(d)
            opls.append(opl)

        return RayBundle(np.array(points), np.array(directions), np.array(opls), valid, n)

    @staticmethod
    def _lose(P, d, opl, valid):
        P, d, opl = P.copy(), d.copy(), opl.copy()
        P[~valid] = np.nan
        d[~valid] = np.nan
        opl[~valid] = np.nan

        return P, d, opl

    def _energy_surfaces(self):
        return [i for i, s in enumerate(self.surfaces)
                if getattr(s, "energy_map", None) is not None and not isinstance(s, CoordinateBreak)]

    def ray_power(self, bundle):
        """Power fractions of traced rays from the energy maps of the
        surfaces (``energy_map`` of `Surface`).

        Every surface with an energy map multiplies the power of a ray by
        the value of its map where the ray hits it (local coordinates). Other
        losses (Fresnel, coatings, absorption) are those of
        `trace_polarization()`, which includes the energy maps as well.

        Parameters
        ----------
        bundle : RayBundle
            From `trace()`.

        Returns
        -------
        power : (S + 2, N) array
            1 at the start, then the power behind each surface and at the
            image plane; NaN for lost rays.
        """

        frames = self.frames()[0]
        n_planes, N = bundle.points.shape[:2]
        T = np.ones(N)
        planes = [T.copy()]
        for i, s in enumerate(self.surfaces[:n_planes - 1]):
            m = getattr(s, "energy_map", None)
            if m is not None and not isinstance(s, CoordinateBreak):
                o, R = frames[i]
                Q = (bundle.points[i + 1] - o) @ R
                T = T*np.clip(m(Q[:, 0], Q[:, 1]), 0.0, None)
            planes.append(T.copy())
        if len(planes) < n_planes:
            planes.append(T.copy())
        power = np.array(planes)
        power[:, ~bundle.valid] = np.nan

        return power

    def trace_pupil(self, field=None, px=0.0, py=0.0, clip=True):
        """Trace rays through the pupil points (px, py) at field.

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        px, py : numbers or arrays, optional
            Normalized entrance pupil coordinates.
        clip : bool, optional
            Vignette rays outside the semi diameters.

        Returns
        -------
        RayBundle
        """

        return self.trace(self.rays(field, px, py), clip=clip)

    def trace_polarization(self, rays, clip=True, coatings=None, media=None):
        """Trace rays with their polarization and power (see the module
        docstring).

        The only sequential trace with Fresnel losses: every refracting
        surface transmits with the s and p Fresnel coefficients of the bare
        interface or of its coating, mirrors reflect through their coating
        (perfectly without one), and absorbing media and energy maps reduce
        the power. `trace()` is lossless.

        Parameters
        ----------
        rays : Rays
        clip : bool, optional
            Vignette rays outside the semi diameters.
        coatings : dict {i: Coating or None}, optional
            Coatings that replace those of the surfaces i.
        media : dict {i: Material}, optional
            Media behind the surfaces i for the polarization (e.g. a
            materials.CubicCrystal); the refractive index of the rays stays
            that of the system.

        Returns
        -------
        PolarizedBundle
        """

        bundle = self.trace(rays, clip=clip)
        ok = bundle.valid
        n, wl, wl_nm = bundle.n, self.wavelength, self.wavelength_nm
        frames, (_, R_img) = self.frames()
        coatings, media = coatings or {}, media or {}
        P = np.full((len(ok), 3, 3), np.nan, dtype=complex)
        P[ok] = np.eye(3)
        planes = [P.copy()]
        medium, R_medium = None, np.eye(3)

        def propagate(j):
            # through the medium from plane j - 1 to plane j
            if medium is None:
                return
            L = _norm(bundle.points[j][ok] - bundle.points[j - 1][ok])
            k = bundle.directions[j - 1][ok] @ R_medium
            M = medium.propagation(k, L, wl, wl_nm)
            P[ok] = R_medium @ M @ R_medium.T @ P[ok]

        for i, s in enumerate(self.surfaces):
            propagate(i + 1)
            o, R = frames[i]
            k1, k2 = bundle.directions[i][ok], bundle.directions[i + 1][ok]
            coating = coatings.get(i, s.coating)
            if isinstance(s, CoordinateBreak):
                M = None
            elif isinstance(s, IdealLens):
                M = _rotation_prt(k1, k2)
            elif s.mirror or n[i] != n[i + 1] or coating is not None:
                Q = (bundle.points[i + 1][ok] - o) @ R
                normal = s.normal(Q) @ R.T
                if s.mirror:
                    M = _reflection_prt(k1, k2, normal, n[i], coating, wl, wl_nm, Q[:, 0], Q[:, 1])
                else:
                    M = _refraction_prt(k1, k2, normal, n[i], n[i + 1], coating, wl, wl_nm,
                                        Q[:, 0], Q[:, 1])
            else:
                M = None
            if M is not None:
                P[ok] = M @ P[ok]
            emap = getattr(s, "energy_map", None)
            if emap is not None and not isinstance(s, CoordinateBreak):
                o, R = frames[i]
                Q = (bundle.points[i + 1][ok] - o) @ R
                P[ok] = np.sqrt(np.clip(emap(Q[:, 0], Q[:, 1]), 0.0, None))[:, None, None]*P[ok]
            if i in media:
                medium, R_medium = media[i], R
            elif s.changes_medium and not isinstance(s, CoordinateBreak):
                medium = s.material if isinstance(s.material, Material) else None
                R_medium = R
            planes.append(P.copy())
        propagate(len(self.surfaces) + 1)
        planes.append(P.copy())

        return PolarizedBundle(bundle, np.array(planes), R_img)

    def trace_pupil_polarization(self, field=None, px=0.0, py=0.0, clip=True, coatings=None,
                                 media=None):
        """`trace_polarization()` of the rays through the pupil points (px, py).

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        px, py : numbers or arrays, optional
            Normalized entrance pupil coordinates.
        clip : bool, optional
            Vignette rays outside the semi diameters.
        coatings, media : dicts, optional
            See `trace_polarization()`.

        Returns
        -------
        PolarizedBundle
        """

        return self.trace_polarization(self.rays(field, px, py), clip, coatings, media)

    def _image_hits(self, bundle):
        """Image plane points and directions in the local image frame."""

        return self.to_image_frame(bundle.points[-1], bundle.directions[-1])

    # OPD:
    def _reference(self, chief):
        """Centre, radius and side of the reference sphere (image frame)."""

        Ic, dc = (v[0] for v in self._image_hits(chief))
        xp_z = self._pupils()[2]
        size = max(np.sum(np.abs([s.thickness for s in self.surfaces])), 1.0)
        if np.isfinite(xp_z) and abs(xp_z) < 1e8*size:
            # exit pupil plane, nominally xp_z - image_z from the image plane:
            Qc = Ic + (xp_z - self.image_z - Ic[2])/dc[2]*dc
        else:
            Qc = self.to_image_frame(chief.points[-2, 0])
        L = _dot(Ic - Qc, dc)

        return Ic, _norm(Ic - Qc), np.sign(L) if L != 0 else 1.0

    def _opd(self, bundle, chief):
        """OPD (length units) of the rays of bundle relative to the chief ray."""

        Ic, R, side = self._reference(chief)
        n_img = self.n[-1]
        (I, d), opl = self._image_hits(bundle), bundle.opl[-1]
        w = I - Ic
        wd = _dot(w, d)
        # sqrt(R**2 + a) - R as a/(sqrt(R**2 + a) + R): the direct difference
        # loses the OPD to rounding for an exit pupil near infinity
        a = wd**2 - _dot(w, w)
        with np.errstate(invalid="ignore"):
            ds = wd + side*a/(np.sqrt(R**2 + a) + R)

        return opl - n_img*ds - chief.opl[-1, 0]

    @staticmethod
    def _pupil_grid(N):
        p = np.linspace(-1.0, 1.0, N)
        PX, PY = np.meshgrid(p, p)
        inside = PX**2 + PY**2 <= 1.0 + 1e-12

        return p, PX, PY, inside

    def opd(self, field=None, N=64, units="waves"):
        """OPD map over the pupil.

        Parameters
        ----------
        field : number, optional
            Default: maximum field.
        N : int, optional
            Samples across the pupil (a grid on [-1, 1]**2).
        units : {"waves", "length"}, optional

        Returns
        -------
        OPDMap
        """

        p, PX, PY, inside = self._pupil_grid(N)
        bundle = self.trace_pupil(field, PX[inside], PY[inside])
        chief = self.trace_pupil(field, 0.0, 0.0)
        W = np.full(PX.shape, np.nan)
        W[inside] = self._opd(bundle, chief)
        if units == "waves":
            W /= self.wavelength
        elif units != "length":
            raise ValueError("units must be 'waves' or 'length'")

        return OPDMap(p, p, W)

    def zernike(self, field=None, n_terms=16, N=64):
        """Fringe Zernike fit to the OPD map.

        Least squares fit of Z_1...Z_n_terms on the unit disk of pupil
        coordinates, i.e. normalized positions in the entrance pupil. Note
        that `imaging` (and `litho`) parametrize the pupil by the image space
        ray directions instead (see `pupil()`); for a lens that forms a real
        image the two are point-mirrored, and the coefficients of Zernikes
        that are odd in the azimuth (Z2, Z3, Z7, Z8, Z10, Z11, ...) change
        sign. Fit `pupil().phase` (or use `litho.lens.lens_aberrations()`)
        for coefficients to hand to `imaging`.

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        n_terms : int, optional
            Number of Fringe Zernikes.
        N : int, optional
            Samples across the pupil, see `opd()`.

        Returns
        -------
        coeffs : array
            Coefficients in waves, coeffs[j - 1] belongs to Z_j.
        """

        m = self.opd(field, N)
        PX, PY = np.meshgrid(m.px, m.py)
        ok = np.isfinite(m.W)
        A = np.column_stack([fringe_zernike(j, PX[ok], PY[ok])
                             for j in range(1, n_terms + 1)])

        return np.linalg.lstsq(A, m.W[ok], rcond=None)[0]

    def _valid_opd(self, field, N, remove_tilt):
        m = self.opd(field, N)
        PX, PY = np.meshgrid(m.px, m.py)
        ok = np.isfinite(m.W)
        W = m.W[ok]
        if remove_tilt:
            A = np.column_stack([np.ones_like(W), PX[ok], PY[ok]])
            W = W - A @ np.linalg.lstsq(A, W, rcond=None)[0]

        return W

    def rms_opd(self, field=None, N=64, remove_tilt=True):
        """RMS OPD over the (vignetted) pupil with uniform weighting.

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        N : int, optional
            Samples across the pupil.
        remove_tilt : bool, optional
            Remove the best fitting tilt (piston is always removed).

        Returns
        -------
        rms : number
            RMS OPD in waves; NaN if no ray reaches the image (e.g. all
            rays miss a surface).
        """

        W = self._valid_opd(field, N, remove_tilt)
        if W.size == 0:
            return np.nan

        return np.sqrt(np.mean((W - W.mean())**2))

    def strehl(self, field=None, N=64, remove_tilt=True):
        """Strehl ratio ``|<exp(2*pi*i*W)>|**2`` over the (vignetted) pupil.

        With remove_tilt (default), the best fitting tilt is removed, i.e.
        the reference point is moved close to the diffraction focus. Without,
        it is the intensity at the chief ray image point, which is the centre
        of `psf()`.

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        N : int, optional
            Samples across the pupil.
        remove_tilt : bool, optional

        Returns
        -------
        strehl : number
            NaN if no ray reaches the image.
        """

        W = self._valid_opd(field, N, remove_tilt)
        if W.size == 0:
            return np.nan

        return np.abs(np.mean(np.exp(2j*pi*W)))**2

    # hand-off to imaging:
    def pupil(self, field=None, N=64):
        """Exit pupil in the coordinates of `pyoptics.imaging`.

        The imaging pupil is parametrized by the transverse wave vector,
        (P_x, P_y) = n' (d_x, d_y)/NA with the image space ray directions d
        taken relative to the chief ray. The OPD of the traced rays is
        interpolated there; vignetted and unsampled regions are masked. NA is
        the largest ``n'|d - d_chief|`` of all rays. If surfaces have energy
        maps, the mask is the amplitude sqrt(`ray_power()`) of the rays
        (apodization), interpolated likewise; otherwise it is 0 or 1.
        Fresnel and coating losses are not included (they need
        `trace_polarization()`, e.g. `litho.lens.lens_apodization()`).

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        N : int, optional
            Samples across the pupil.

        Returns
        -------
        Pupil
            NA, vacuum wavenumber, phase and mask for `imaging.get_psf()`.
        """

        from scipy.interpolate import griddata

        _, PX, PY, inside = self._pupil_grid(N)
        # grid points plus a ring of rays on the rim:
        phi = np.linspace(0, 2*pi, 4*N, endpoint=False)
        px = np.concatenate([PX[inside], np.cos(phi)])
        py = np.concatenate([PY[inside], np.sin(phi)])
        bundle = self.trace_pupil(field, px, py)
        chief = self.trace_pupil(field, 0.0, 0.0)
        W = self._opd(bundle, chief)
        ok = bundle.valid
        n_img = self.n[-1]
        d, d_c = self._image_hits(bundle)[1], self._image_hits(chief)[1]
        q = n_img*(d[ok, :2] - d_c[0, :2])
        NA = np.max(_norm(q))
        q = q/NA
        phase_rays = 2*pi*W[ok]/self.wavelength
        if self._energy_surfaces():
            amplitude = np.sqrt(self.ray_power(bundle)[-1, ok])
        else:
            amplitude = None

        def phase(P_x, P_y):
            val = griddata(q, phase_rays, (P_x, P_y), method="linear")
            return np.nan_to_num(val)

        def mask(P_x, P_y):
            if amplitude is not None:
                return np.nan_to_num(griddata(q, amplitude, (P_x, P_y), method="linear"))
            val = griddata(q, phase_rays, (P_x, P_y), method="linear")
            return np.isfinite(val).astype(float)

        return Pupil(NA, 2*pi/self.wavelength, phase, mask)

    def psf(self, x, y, field=None, N=64, normalization="peak"):
        """Amplitude PSF on an image plane grid, centred on the chief ray.

        Computed with `imaging.get_psf()` from the traced pupil. With
        normalization="peak", ``|psf|**2`` is relative to the peak of the
        aberration-free PSF of the same pupil (Strehl ratio at the centre).

        Parameters
        ----------
        x, y : arrays
            Image plane coordinates relative to the chief ray.
        field : number or pair, optional
            See `rays()`.
        N : int, optional
            Samples across the pupil.
        normalization : str, optional
            See `imaging.get_psf()`.

        Returns
        -------
        psf : 2d array
            Complex amplitude PSF.
        """

        pup = self.pupil(field, N)

        return imaging.get_psf(x, y, pup.NA, pup.k, pup.mask, pup.phase, normalization)

    def mtf(self, x, y, field=None, N=64):
        """MTF from `imaging.get_mtf()` with the traced pupil.

        Parameters
        ----------
        x, y : arrays
            Image plane grid; the MTF is given on its frequency grid.
        field : number or pair, optional
            See `rays()`.
        N : int, optional
            Samples across the pupil.

        Returns
        -------
        mtf : 2d array
        """

        pup = self.pupil(field, N)

        return imaging.get_mtf(x, y, pup.NA, pup.k, pup.mask, pup.phase)

    def vectorial_focus(self, x, y, z=0.0, field=None, E_in=(1.0, 0.0), N=64, coatings=None,
                        media=None, normalization="peak"):
        """Vectorial focus (Debye-Wolf integral) of the polarization traced
        rays.

        Every image space ray is a plane wave in the direction d of the ray
        with the field of trace_polarization() (coatings, media, the
        transmittance of the surfaces) and the phase 2*pi*OPD/wavelength. The
        fields and OPDs are interpolated on the plane wave grid of the window
        x, y, weighted by 1/sqrt(``|d_z|``) as in
        propagators.vectorial_mansuripur() (uniform amplitude over the pupil,
        as in psf(), and energy conservation for an aplanatic system) and
        summed by an FFT. The field stays the same when the light travels in
        -z of the image frame (behind an odd number of mirrors); the plane
        waves then have k_z < 0.

        Parameters
        ----------
        x, y : arrays
            Linear coordinates (centred, as pyoptics.fft expects) in the
            image plane relative to the chief ray image point. The window
            sets the sampling of the pupil: its radius spans
            ``n'*NA*L/wavelength`` samples for a window of width L.
        z : number, optional
            Distance from the image plane along the z axis of the image frame.
        field : number or pair, optional
            Default: maximum field.
        E_in : Jones vector (2,), optional
            Input polarization on PolarizedBundle.basis_in (normalized here).
        N : int, optional
            Rays across the pupil.
        coatings, media : dict, optional
            See trace_polarization().
        normalization : {"peak", None}, optional
            "peak": relative to the peak amplitude of the scalar focus of the
            same, lossless and aberration-free pupil, so that ``|E|**2`` at
            the centre is the Strehl ratio times the transmittance (for
            small NA). None: unnormalized.

        Returns
        -------
        E : array
            Field [E_x, E_y, E_z] of shape (Ny, Nx, 3) in the image frame.
        """

        from scipy.interpolate import LinearNDInterpolator

        _, PX, PY, inside = self._pupil_grid(N)
        # grid points plus a ring of rays on the rim:
        phi = np.linspace(0, 2*pi, 4*N, endpoint=False)
        px = np.concatenate([PX[inside], np.cos(phi)])
        py = np.concatenate([PY[inside], np.sin(phi)])
        traced = self.trace_pupil_polarization(field, px, py, coatings=coatings, media=media)
        chief = self.trace_pupil(field, 0.0, 0.0)
        ok = traced.valid
        E_in = np.asarray(E_in, dtype=complex)
        W = self._opd(traced.bundle, chief)[ok]
        E = traced.field(E_in/np.linalg.norm(E_in))[ok]*np.exp(2j*pi*W/self.wavelength)[:, None]
        d = self._image_hits(traced.bundle)[1][ok]
        side = np.sign(np.mean(d[:, 2]))

        k = 2*pi*self.n[-1]/self.wavelength
        K_x, K_y = freq_grid(x, y, wavenumbers=True, normal_order=True)
        S_x, S_y = K_x/k, K_y/k
        # query points pulled towards the centre of the ray directions by
        # 1e-10: points on the edge of the convex hull of the rays (e.g. on
        # the rim of a symmetric pupil) are then inside, independent of the
        # rounding of the traced directions
        c = np.mean(d[:, :2], axis=0)
        E_s = LinearNDInterpolator(d[:, :2], E)(c[0] + (1 - 1e-10)*(S_x - c[0]),
                                                  c[1] + (1 - 1e-10)*(S_y - c[1]))
        pupil = np.isfinite(E_s[..., 0]) & (S_x**2 + S_y**2 < 1.0)
        S_z = side*np.sqrt(np.where(pupil, 1.0 - S_x**2 - S_y**2, 1.0))
        s = np.stack([S_x, S_y, S_z], axis=-1)
        E_s = np.where(pupil[..., None], E_s, 0.0)
        E_s = E_s - np.sum(E_s*s, axis=-1)[..., None]*s  # transverse to the plane waves
        weight = np.where(pupil, 1/np.sqrt(np.abs(S_z)), 0.0)
        E_f = np.stack([inv_FT(weight*np.exp(1j*k*z*S_z)*E_s[..., j]) for j in range(3)], axis=-1)
        if normalization == "peak":
            E_f = E_f/np.abs(inv_FT(weight)).max()
        elif normalization is not None:
            raise ValueError("normalization must be 'peak' or None")

        return E_f

    # geometrical aberrations:
    def ray_map(self, x, y, field=None, N=128, surface=None, clip=True):
        """Optical path and ray data on a grid of the image plane.

        Traces an N x N grid of rays over the entrance pupil and interpolates
        (linearly between the rays) the optical path of the rays arriving at
        the image plane onto the grid x, y of its local frame. Unlike opd(),
        this needs no reference sphere: the field on the image plane is
        proportional to exp(i*k_0*opl). Use it for afocal and double pass
        systems (interferometers, see `double_pass()`), whose output beam
        is (nearly) collimated, or wherever the image plane is a detector.

        Parameters
        ----------
        x, y : arrays
            Linear coordinates of the grid in the image plane.
        field : number or pair, optional
            Default: maximum field.
        N : int, optional
            Rays across the pupil diameter.
        surface : int, optional
            Surface whose ray intersections and directions are returned as
            well (default: the image plane).
        clip : bool, optional
            Vignette rays outside the semi diameters.

        Returns
        -------
        RayMap
        """

        from scipy.interpolate import griddata

        _, PX, PY, inside = self._pupil_grid(N)
        bundle = self.trace_pupil(field, PX[inside], PY[inside], clip=clip)
        ok = bundle.valid
        I = self.to_image_frame(bundle.points[-1, ok])
        plane = -1 if surface is None else surface + 1
        values = np.column_stack([bundle.opl[-1, ok], bundle.points[plane, ok],
                                  bundle.directions[plane, ok]])
        X, Y = np.meshgrid(x, y)
        V = griddata(I[:, :2], values, (X, Y), method="linear")
        mask = np.all(np.isfinite(V), axis=-1)
        directions = V[..., 4:]
        with np.errstate(invalid="ignore"):
            directions = directions/np.linalg.norm(directions, axis=-1, keepdims=True)

        return RayMap(np.asarray(x), np.asarray(y), V[..., 0], V[..., 1:4], directions, mask)

    def spot_diagram(self, field=None, N=31):
        """Spot diagram relative to the chief ray.

        Image plane intersections of a square grid of N x N pupil rays inside the
        unit disk.

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        N : int, optional
            Rays across the pupil.

        Returns
        -------
        SpotDiagram
            Intersections, RMS spot radius and centroid.
        """

        _, PX, PY, inside = self._pupil_grid(N)
        bundle = self.trace_pupil(field, PX[inside], PY[inside])
        chief = self.trace_pupil(field, 0.0, 0.0)
        I = self._image_hits(bundle)[0][bundle.valid] - self._image_hits(chief)[0][0]
        x, y = I[:, 0], I[:, 1]
        centroid = (x.mean(), y.mean())
        rms = np.sqrt(np.mean((x - centroid[0])**2 + (y - centroid[1])**2))

        return SpotDiagram(x, y, rms, centroid)

    def ray_fan(self, field=None, N=51):
        """Transverse ray aberrations of the tangential and sagittal fans.

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        N : int, optional
            Rays per fan.

        Returns
        -------
        RayFan
            Pupil coordinates and the aberrations relative to the chief ray.
        """

        p = np.linspace(-1.0, 1.0, N)
        hits = lambda px, py: self._image_hits(self.trace_pupil(field, px, py))[0]
        chief = hits(0.0, 0.0)[0]
        tan = hits(0.0*p, p)
        sag = hits(p, 0.0*p)

        return RayFan(p, tan[:, 1] - chief[1], sag[:, 0] - chief[0])

    # plots:
    def draw(self, ax=None, fields=None, n_rays=7, colors=None, lw=0.8, plane="yz",
             mark_aspheres=True):
        """Draw the meridional (or sagittal) section of the system with ray fans.

        Parameters
        ----------
        ax : matplotlib axis, optional
            Defaults to the current axis.
        fields : sequence, optional
            Fields to trace (default: 0 and the maximum field).
        n_rays : int, optional
            Rays per field across the pupil.
        colors : sequence of colors, optional
            One color per field.
        lw : number, optional
            Line width of the rays.
        plane : {"yz", "xz"}, optional
            Section to draw: the y-z plane (default) with fans of rays across
            P_y, or the x-z plane with fans across P_x (seen from +y, x up),
            e.g. for decentres, tilts or fields in x.
        mark_aspheres : bool, optional
            Mark every surface whose `Surface.is_aspheric` is true with a
            pair of short strokes across the surface line, on both sides of
            the axis at 62% of its height: the mark of aspheres in the lens
            sections of the Zeiss lithography patents (e.g. US 6,646,718).

        Returns
        -------
        ax : matplotlib axis
        """

        import matplotlib.pyplot as plt

        if plane not in ("yz", "xz"):
            raise ValueError("plane must be 'yz' or 'xz'")
        a = 1 if plane == "yz" else 0  # transverse coordinate drawn

        if ax is None:
            ax = plt.gca()
        if fields is None:
            fields = [0.0, self.max_field] if self.max_field else [0.0]
        p = np.linspace(-1, 1, n_rays)
        r_max = np.zeros(len(self.surfaces))
        for j, field in enumerate(fields):
            b = self.trace_pupil(field, *((0*p, p) if a == 1 else (p, 0*p)))
            pts = b.points
            color = colors[j] if colors is not None else "C{}".format(j)
            ax.plot(pts[:, :, 2], pts[:, :, a], color=color, lw=lw)
            heights = np.abs(pts[1:-1, :, a])
            # surfaces that no drawn ray reaches give -inf, which fmax ignores:
            r_max = np.fmax(r_max, np.max(np.where(np.isnan(heights), -np.inf, heights), axis=1))

        n = self.n
        frames, (o_img, R_img) = self.frames()

        def to_global(i, yy, zz):
            o, R = frames[i]
            q = np.stack([0*yy, yy, zz] if a == 1 else [yy, 0*yy, zz], axis=-1) @ R.T + o
            return q[..., 2], q[..., a]

        def section(s, yy):
            if isinstance(s, _AnamorphicSurface):  # the drawn section of x and y
                return s.sag_xy(0*yy, yy) if a == 1 else s.sag_xy(yy, 0*yy)
            return s.sag(yy**2)

        def is_open_stop(i):  # a flat dummy aperture stop: drawn as the blades of a diaphragm
            s = self.surfaces[i]
            return (i == self.stop_index and type(s) is Surface and np.isinf(s.R) and not s.mirror
                    and not s.changes_medium and not s.aspheric)

        heights = []
        for i, s in enumerate(self.surfaces):
            h = s.semi_diameter if s.semi_diameter is not None else 1.05*r_max[i]
            heights.append(h)
            if isinstance(s, CoordinateBreak) or is_open_stop(i):
                continue
            if hasattr(s, "section"):  # e.g. the facets of a fresnel.FresnelSurface
                yy, zz = s.section(h)
            else:
                yy = np.linspace(-h, h, 101)
                zz = section(s, yy)
            ax.plot(*to_global(i, yy, zz), color="k", lw=2.5 if s.mirror else 1.2)
        # lens edges between surfaces in glass (not in air or the background gas):
        for i in range(len(self.surfaces) - 1):
            s1, s2 = self.surfaces[i], self.surfaces[i + 1]
            if (not self._is_gap(n[i + 1]) and not s1.mirror and not isinstance(s2, CoordinateBreak)
                    and not is_open_stop(i) and not is_open_stop(i + 1)):
                # rims joined by a flat bevel on the smaller surface:
                h1, h2 = heights[i], heights[i + 1]
                for sgn in (-1, 1):
                    z1, y1 = to_global(i, np.array([sgn*h1]), section(s1, np.array([sgn*h1])))
                    z2, y2 = to_global(i + 1, np.array([sgn*h2]), section(s2, np.array([sgn*h2])))
                    corner = (z2, y1) if h1 > h2 else (z1, y2)
                    ax.plot([z1[0], corner[0][0], z2[0]], [y1[0], corner[1][0], y2[0]], color="k",
                            lw=1.2)
        if mark_aspheres:
            for i, s in enumerate(self.surfaces):
                h = heights[i]
                if (isinstance(s, CoordinateBreak) or not getattr(s, "is_aspheric", False)
                        or hasattr(s, "section")
                        or is_open_stop(i) or h is None or not np.isfinite(h) or h <= 0):
                    continue

                def curve(y, i=i, s=s):
                    yy = np.array([y])
                    return np.ravel(to_global(i, yy, section(s, yy)))

                asphere_strokes(ax, curve, (-0.62*h, 0.62*h))
        i = self.stop_index
        if is_open_stop(i):
            h = heights[i]
            near = [heights[j] for j in (i - 1, i + 1) if 0 <= j < len(heights)
                    and not isinstance(self.surfaces[j], CoordinateBreak)]
            h_out = max([1.25*h] + [x for x in near if np.isfinite(x)])
            for sgn in (-1, 1):
                ax.plot(*to_global(i, sgn*np.array([h, h_out]), np.zeros(2)), color="k", lw=2.5,
                        solid_capstyle="butt")
        h_img = 1.1*np.nanmax(np.abs(r_max)) if np.any(np.isfinite(r_max)) else 1.0
        corners = np.zeros((2, 3))
        corners[:, a] = (-h_img, h_img)
        corners = corners @ R_img.T + o_img
        ax.plot(corners[:, 2], corners[:, a], color="0.5", lw=1, ls="--")
        ax.axhline(0, color="0.6", lw=0.6, ls="-.")
        ax.set_xlabel("z")
        ax.set_ylabel(plane[0])
        ax.set_aspect("equal", adjustable="datalim")

        return ax

    def plot_spot_diagram(self, fields=None, N=31, axes=None, scale=None):
        """Spot diagrams for several fields side by side.

        Parameters
        ----------
        fields : sequence, optional
            Fields (default: 0 and the maximum field).
        N : int, optional
            Rays across the pupil.
        axes : sequence of matplotlib axes, optional
            One axis per field; created if omitted.
        scale : number, optional
            Half width of the plotted region; default: 1.1 times the largest spot.

        Returns
        -------
        axes : sequence of matplotlib axes
        """

        import matplotlib.pyplot as plt

        if fields is None:
            fields = [0.0, self.max_field] if self.max_field else [0.0]
        if axes is None:
            _, axes = plt.subplots(1, len(fields), figsize=(3*len(fields), 3), squeeze=False)
            axes = axes[0]
        spots = [self.spot_diagram(f, N) for f in fields]
        if scale is None:
            scale = 1.1*max(np.max(np.hypot(s.x, s.y)) for s in spots)
        for ax, f, s in zip(axes, fields, spots):
            ax.plot(s.x, s.y, ".", ms=2)
            ax.set_xlim(-scale, scale)
            ax.set_ylim(-scale, scale)
            ax.set_aspect("equal")
            ax.set_title("field {:.4g}\nRMS {:.3g}".format(f, s.rms), fontsize=9)

        return axes

    def plot_ray_fan(self, fields=None, N=51, axes=None):
        """Tangential and sagittal ray fans for several fields.

        Parameters
        ----------
        fields : sequence, optional
            Fields (default: 0 and the maximum field).
        N : int, optional
            Rays per fan.
        axes : pair of matplotlib axes, optional
            Axes for the tangential and sagittal fan; created if omitted.

        Returns
        -------
        axes : pair of matplotlib axes
        """

        import matplotlib.pyplot as plt

        if fields is None:
            fields = [0.0, self.max_field] if self.max_field else [0.0]
        if axes is None:
            _, axes = plt.subplots(1, 2, figsize=(8, 3))
        for j, f in enumerate(fields):
            fan = self.ray_fan(f, N)
            axes[0].plot(fan.p, fan.ey, color="C{}".format(j), label="field {:.4g}".format(f))
            axes[1].plot(fan.p, fan.ex, color="C{}".format(j))
        axes[0].set_xlabel("$P_y$")
        axes[0].set_ylabel(r"$\epsilon_y$")
        axes[0].set_title("tangential")
        axes[1].set_xlabel("$P_x$")
        axes[1].set_ylabel(r"$\epsilon_x$")
        axes[1].set_title("sagittal")
        axes[0].legend(fontsize=8)
        for ax in axes:
            ax.axhline(0, color="0.6", lw=0.6)

        return axes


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


# The example designs moved to pyoptics.lens_catalog; they stay reachable
# here (rt.caldwell_krf_lens(), ...) without importing them at start-up.
_LENS_CATALOG = {'fused_silica', 'hyperbolic_lens', 'caldwell_krf_lens', 'fused_silica_arf', 'zeiss_arfi_lens', 'zeiss_krf_rema', '_fk5', 'zeiss_zoom_axicon', 'delano_krf_lens', 'aspheric_krf_lens', '_ASPHERIC_KRF', '_CALDWELL_KRF', '_ZEISS_ARFI', '_ZEISS_ARFI_ASPHERES', 'ARF_WAVELENGTH_NM', 'SIO2_ARF', 'HELIUM_ARF', 'WATER_ARF', '_ZEISS_KRF_REMA', 'KRF_REMA_WAVELENGTH_NM', 'KRF_REMA_MAGNIFICATION', '_ZEISS_ZOOM_AXICON', 'ZOOM_AXICON_CONE_ANGLE', '_DELANO_KRF'}


def __getattr__(name):
    if name in _LENS_CATALOG:
        from . import lens_catalog
        return getattr(lens_catalog, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
