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

from ._base import (
    NM_PER_UNIT, _norm, _dot, rotation, _frame, _SharedCache, _RayFields, _sub, _field_xy,
    field_direction, _launch_basis,
)
from ._results import (
    Rays, RayBundle, Paraxial, OPDMap, Pupil, Seidel, ThirdOrder, SineCondition,
    ChromaticSeidel, Footprints, RealPupil, SpotDiagram, RayFan, RayMap, _seidel_waves,
    _hull_area, asphere_strokes,
)
from ._surfaces import (
    SurfaceMap, Surface, IdealLens, Axicon, ZernikeSurface, MapSurface, _dslope_over_r,
    _AnamorphicSurface, ToroidalSurface, BiconicSurface, CoordinateBreak, _kernel_types,
)
from ._diffractive import (
    GratingSurface, DiffractiveSurface, ZernikePhaseSurface, _SweattSurface, _sp_basis,
)
from ._polarized import (
    _refraction_prt, _reflection_prt, _rotation_prt, _aplanatic_basis, PolarizedBundle,
)
from ._system import System, double_pass

__all__ = [
    "NM_PER_UNIT", "rotation", "field_direction", "Rays", "RayBundle", "Paraxial", "OPDMap",
    "Pupil", "Seidel", "ThirdOrder", "SineCondition", "ChromaticSeidel", "Footprints",
    "RealPupil", "SpotDiagram", "RayFan", "RayMap", "asphere_strokes", "SurfaceMap", "Surface",
    "IdealLens", "Axicon", "ZernikeSurface", "MapSurface", "ToroidalSurface", "BiconicSurface",
    "CoordinateBreak", "GratingSurface", "DiffractiveSurface", "ZernikePhaseSurface",
    "PolarizedBundle", "System", "double_pass", "use_numba",
]

from ..materials import abbe_dispersion  # noqa: E402, F401 (used as raytrace.abbe_dispersion)

# Trace with the compiled kernel of _raytrace_numba if numba is installed
# (pip install pyoptics[fast]); False: always NumPy.
use_numba = True

# The example designs moved to pyoptics.lens_catalog; they stay reachable
# here (rt.caldwell_krf_lens(), ...) without importing them at start-up.
_LENS_CATALOG = {'fused_silica', 'hyperbolic_lens', 'caldwell_krf_lens', 'fused_silica_arf', 'zeiss_arfi_lens', 'zeiss_krf_rema', '_fk5', 'zeiss_zoom_axicon', 'delano_krf_lens', 'aspheric_krf_lens', '_ASPHERIC_KRF', '_CALDWELL_KRF', '_ZEISS_ARFI', '_ZEISS_ARFI_ASPHERES', 'ARF_WAVELENGTH_NM', 'SIO2_ARF', 'HELIUM_ARF', 'WATER_ARF', '_ZEISS_KRF_REMA', 'KRF_REMA_WAVELENGTH_NM', 'KRF_REMA_MAGNIFICATION', '_ZEISS_ZOOM_AXICON', 'ZOOM_AXICON_CONE_ANGLE', '_DELANO_KRF'}


def __getattr__(name):
    if name in _LENS_CATALOG:
        from .. import lens_catalog
        return getattr(lens_catalog, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
