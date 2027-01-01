"""Damped least squares optimization of `raytrace.System` lenses.

Two optimizers:

- `DampedLeastSquares`, the classical lens design optimizer (see the section
  further down): `Variable` objects (`Curvature`, `Thickness`, `AirSpace`,
  `Conic`, `Aspheric`, `CurvatureX`/`ConicX` of toroidal and biconic
  surfaces (toric and cylinder lenses), the phase coefficients of diffractive surfaces
  `DiffractivePhase` with `diffractive()`, freeform terms `ZernikeTerm`
  with `zernike_terms()`, `Tilt`, `Decenter` and `ImageTilt` of off-axis
  systems (notebook 438, off-axis mirrors and nodal aberrations), model glasses
  `GlassIndex`/`GlassAbbe` with `glass()`), solves (`solve_paraxial_focus()`, `solve_entrance_pupil()`,
  `solve_object_na()`, `solve_real_na()` with `real_na()` and
  `paraxial_na_for_real_na()`,
  `solve_curvature_for_efl()`, and the solves by rule of Zemax and CODE V:
  `solve_for()` of any quantity, `solve_marginal_height()`,
  `solve_chief_height()`, `solve_marginal_angle()`, `solve_chief_angle()`,
  `solve_f_number()`, `solve_aplanatic()`, `solve_concentric()`,
  `solve_edge_thickness()`, `solve_position()` and `pickup()`; notebook
  410, lens optimization, section 6), operands (the factories below plus
  `polychromatic_ray_errors()`, `spot_rms()`, `wavefront()`, `seidel()`,
  `chromatic()`, `focal_shift()`) and `Constraint` objects held with
  Lagrange multipliers; a small glass catalogue `GLASSES` with
  `nearest_glass()` and the glass map outline `GLASS_MAP`
  (`glass_map_constraint()`); real glasses either by snapping model
  glasses to the nearest catalogue glass (`DampedLeastSquares.snap_glasses()`)
  or by trying catalogue glasses element by element with a short
  re-optimization each (`DampedLeastSquares.substitute_glasses()`, after
  CODE V's Glass Expert; notebook 416, athermal lens design). Notebook 410
  (lens optimization).
  Several configurations of one lens (zoom positions, object distances,
  wavelength bands) are optimized together with a `MultiConfiguration`
  in place of the system: `Shared` and `ConfigVariable` variables
  (`per_configuration()`), operands, solves and constraints in some or all
  configurations (`in_configs()`), overrides with `configure()`. Notebook
  411 (multi-configuration optimization).
- `LensOptimizer`, described here, which uses scipy.

A `LensOptimizer` varies curvatures and thicknesses of a system and
minimizes the sum of squares of the residuals of a list of operands, with
scipy's trust region least squares (finite difference Jacobian). Each
operand is a function of the system that returns residuals, already divided
by their tolerance, so that 1 means "at the tolerance". Factories for the
usual operands:

- `ray_errors()`: transverse ray aberrations relative to the chief ray in
  the image plane on rings of the pupil (the spot sizes; zero defocus,
  spherical aberration, coma, astigmatism, field curvature),
- `distortion()`: chief ray image height against the nominal magnification,
- `ftheta()`: chief ray image height against f*theta (scan lenses),
- `projection()`: chief ray image height against a fisheye projection
  (equisolid, stereographic, ...),
- `image_telecentricity()`, `object_telecentricity()`: chief ray slopes in
  image and object space,
- `paraxial_target()`: any attribute of `raytrace.Paraxial` (magnification,
  efl, NA...),
- `clearances()`: penalties for overlapping lenses, too thin centres and
  edges and negative air spaces at the rim of the beam.

Constraints that should hold exactly are kept by the optimizer rather than
by operands: a total `length` (object to image) by solving the image
distance (or another thickness), and an `object_na` by setting the semi
diameter of the stop from the paraxial marginal ray in every step.

Lens design is a non-convex problem and a local optimizer starting from a
first order layout easily runs into total internal reflection or rays that
miss surfaces at full aperture and field. `LensOptimizer.run()` therefore
takes `stages` of increasing aperture and field (a curriculum, as in
end-to-end lens design by gradient descent, e.g. X. Yang, Q. Fu and W.
Heidrich, "Curriculum learning for ab initio deep learned refractive
optics", Nature Communications (2024)): the system is first corrected at a
small NA and field, which then grow to the specification.

Rays are traced without vignetting (clip=False); a ray that fails (it misses
a surface or is totally reflected) gives a large residual.

References
----------
K. Levenberg, "A method for the solution of certain non-linear problems in
least squares", Q. Appl. Math. 2, 164-168 (1944).

D. W. Marquardt, "An algorithm for least-squares estimation of nonlinear
parameters", J. Soc. Ind. Appl. Math. 11, 431-441 (1963).

M. A. Branch, T. F. Coleman and Y. Li, "A subspace, interior, and conjugate
gradient method for large-scale bound-constrained minimization problems", SIAM
J. Sci. Comput. 21, 1-23 (1999).

X. Yang, Q. Fu and W. Heidrich, "Curriculum learning for ab initio deep learned
refractive optics", Nat. Commun. 15 (2024).

R. Kingslake and R. B. Johnson, "Lens Design Fundamentals", 2nd ed., Academic
Press (2010).

G. H. Spencer, "A flexible automatic lens correction procedure", Appl. Opt. 2,
1257-1264 (1963).

C. G. Wynne and P. M. J. H. Wormell, "Lens design by computer", Appl. Opt. 2,
1233-1238 (1963).

H. B. Nielsen, "Damping parameter in Marquardt's method", Technical Report
IMM-REP-1999-05, Technical University of Denmark (1999).

M. J. Kidger, "Fundamental Optical Design", SPIE Press (2001).
"""

from ._helpers import (
    FAILED, _pupil_rings, _trace, _chief, _aimed_chief, _fields, _paraxial,
    _paraxial_linearize, _small_differences, _linearized_chief, _slope, _max_radius,
    _pow2_scales, _lstsq, _uncached, _at_wavelength, _length_scale, _rays_at, _clean,
    _linearized_rays_at, _chief_bundle, _drop_cache,
)
from ._residuals import (
    ray_errors, distortion, ftheta, projection, image_telecentricity, object_telecentricity,
    paraxial_target, clearances,
)
from ._lens_optimizer import OptimizationResult, LensOptimizer
from ._glass_choice import (
    GLASSES, GLASS_MAP, _glass_coordinates, nearest_glass, _nd_Vd, glass_map_distance,
    _model_glass,
)
from ._variables import (
    Variable, Curvature, CurvatureX, ConicX, Thickness, AirSpace, ObjectDistance, Conic,
    Aspheric, Tilt, Decenter, ImageTilt, ZernikeTerm, zernike_terms, DiffractivePhase,
    diffractive, GlassIndex, GlassAbbe, glass, curvatures, air_spaces,
)
from ._solves import (
    solve_paraxial_focus, solve_entrance_pupil, solve_length, solve_object_na, real_na,
    solve_real_na, object_na, paraxial_na_for_real_na, solve_curvature_for_efl,
    _paraxial_ray_trace, ray_height, ray_slope, solve_for, solve_marginal_height,
    solve_chief_height, solve_marginal_angle, solve_chief_angle, solve_f_number,
    solve_aplanatic, solve_concentric, solve_edge_thickness, solve_position, pickup,
)
from ._operands import (
    polychromatic_ray_errors, spot_rms, wavefront, _SEIDEL_TERMS, seidel, chromatic,
    focal_shift,
)
from ._constraints import (
    Constraint, paraxial_value, total_length, center_thickness, edge_thickness,
    glass_map_constraint,
)
from ._configurations import (
    configure, MultiConfiguration, Shared, ConfigVariable, per_configuration, _unwrap,
    in_configs,
)
from ._least_squares import GlassSubstitution, _farthest_points, DLSResult, DampedLeastSquares

__all__ = [
    "FAILED", "ray_errors", "distortion", "ftheta", "projection", "image_telecentricity",
    "object_telecentricity", "paraxial_target", "clearances", "OptimizationResult",
    "LensOptimizer", "GLASSES", "GLASS_MAP", "nearest_glass", "glass_map_distance", "Variable",
    "Curvature", "CurvatureX", "ConicX", "Thickness", "AirSpace", "ObjectDistance", "Conic",
    "Aspheric", "Tilt", "Decenter", "ImageTilt", "ZernikeTerm", "zernike_terms",
    "DiffractivePhase", "diffractive", "GlassIndex", "GlassAbbe", "glass", "curvatures",
    "air_spaces", "solve_paraxial_focus", "solve_entrance_pupil", "solve_length",
    "solve_object_na", "real_na", "solve_real_na", "object_na", "paraxial_na_for_real_na",
    "solve_curvature_for_efl", "ray_height", "ray_slope", "solve_for", "solve_marginal_height",
    "solve_chief_height", "solve_marginal_angle", "solve_chief_angle", "solve_f_number",
    "solve_aplanatic", "solve_concentric", "solve_edge_thickness", "solve_position", "pickup",
    "polychromatic_ray_errors", "spot_rms", "wavefront", "seidel", "chromatic", "focal_shift",
    "Constraint", "paraxial_value", "total_length", "center_thickness", "edge_thickness",
    "glass_map_constraint", "configure", "MultiConfiguration", "Shared", "ConfigVariable",
    "per_configuration", "in_configs", "GlassSubstitution", "DLSResult", "DampedLeastSquares",
]
