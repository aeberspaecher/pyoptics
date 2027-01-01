# Ray tracing, lens design and optomechanics

The tier of each module is in {doc}`../modules`, every class and function in
{doc}`../api/index`.

- `raytrace`: sequential ray tracing, tested: spherical, conic and even
  aspheric surfaces, lenses and mirrors, ideal (paraxial) lenses, apertures
  and vignetting, indices from constants, `materials.abbe_dispersion` or any
  function (fused silica after Malitson); decentred and tilted surfaces,
  coordinate breaks (fold mirrors), tilted image planes, fields in any
  direction, object space telecentric systems; exact intersections and
  vector Snell's law, total internal reflection; ray aiming at the real
  stop; paraxial
  marginal and chief rays, cardinal points, entrance and exit pupils (system
  matrix identical to `abcd`, `to_abcd()`), Seidel sums, the Lagrange
  invariant behind every surface (`lagrange_invariants()`), Abbe's sine
  condition and Herschel's condition along real rays (`sine_condition()`:
  Conrady's OSC, checked against tan^2(U'/2) of a paraboloid, the focal
  radii of an ellipsoid, the aplanatic sphere and traced sagittal coma,
  notebook 403, sine and Herschel conditions); OPD maps over the
  pupil relative to the reference sphere on the chief ray, Fringe Zernike
  fits, RMS OPD and Strehl ratio; PSF and MTF via `imaging`; spot diagrams,
  ray fans and layout plots; example: Caldwell's all fused silica KrF
  lithography projection lens (NA 0.56, 4x) with decentre and axial shift
  sensitivities of its elements (`with_axial_shift()`), a water immersion
  ArF lens and a KrF REMA objective and zoom-axicon from patents; cones
  (`Axicon`), surfaces with a Fringe Zernike departure (`ZernikeSurface`:
  figure errors, mount deformations, freeforms), toroidal and biconic
  surfaces (`ToroidalSurface`, `BiconicSurface`: toric spectacle lenses,
  cylinder lenses, anamorphic optics; exact intersections and analytic
  derivatives for the optimizer, notebook 434, progressive spectacle lenses), x-z
  sections in `draw()`; polarization ray
  trace with energy (`System.trace_polarization()`, Chipman's 3x3 matrices):
  Fresnel refraction and reflection through thin film coatings on any
  surface (`coatings.Coating`, `coatings.Layer`) with layer thickness
  variations across the surface (radial, xy or Zernike polynomials),
  coated metal mirrors, absorbing (`materials.Isotropic`, n + ik) and
  birefringent or dichroic media (`materials.Uniaxial`,
  `materials.CubicCrystal`); power along every ray, transmittance, output
  fields and Jones matrices; vectorial focus of the traced rays
  (`System.vectorial_focus()`, Debye-Wolf integral with the coatings and the
  OPD); diffractive (kinoform) surfaces (`DiffractiveSurface`: a Binary 2
  phase polynomial on any base surface, traced with the local grating
  equation, its paraxial power, Seidel sums and primary colour in the limit
  of the Sweatt model, checked with `System.sweatt_model()`, zone radii and
  local period, kinoform depth and scalar efficiency with
  `System.diffraction_efficiency()`, multi-order lenses; notebook 422,
  hybrid diffractive lenses); diffractive surfaces with a linear carrier and
  a Zernike phase (`ZernikePhaseSurface`: computer-generated holograms
  with a tilt carrier, any order, transmissive or reflective; notebook
  503, CGH null testing of aspheres)
- `lens_files`: new, tested: reading and writing lens prescriptions of
  `raytrace.System`: patent tables (plain text or CSV, tolerant of the
  usual notations: "∞", blank cells for air, "×10^-5" and "D-05", aspheric
  data as a table or as "K = ..., A4 = ..."), Zemax OpticStudio sequential
  files (.zmx: STANDARD, EVENASPH, TOROIDAL, BICONIC, COORDBRK, PARAXIAL,
  decentred and tilted surfaces as coordinate break pairs) and CODE V
  sequence files (.seq: spheres, conics, aspheres, Y toroids, mirrors,
  decentres); glasses by catalogue name from `glasses` with a fallback to
  the Abbe model of n_d and V_d; checked by write/read round trips that
  trace the same rays (notebook 415, CAD export of lens systems, section 9).
  Zemax multi-configuration files: one or all configurations read
  (THIC, CRVT, CONN, GLSS, SDIA, PRAM, XDAT, APER, field and wavelength
  operands), thickness and glass pickups and marginal ray height solves
  evaluated again in every configuration, and a list of systems written
  as one multi-configuration file (notebook 435, zoom lenses, section 8)
- `fifth_order`: new, tested: the nine fifth order (sixth order wavefront)
  aberration coefficients W060 ... W511 of every surface and their sums,
  next to the fourth order ones, from real rays (Hopkins' surface
  contributions with the intermediate Gaussian images, fitted with
  invariant polynomials up to tenth order); the fourth order parts
  reproduce the Seidel sums, the on-axis sums the real ray wavefront
  (`raytrace.System.fifth_order()`; notebook 402, Seidel aberrations,
  section 4)
- `cad`: new, tested: export of `raytrace.System` lens systems to STEP with
  build123d; lenses and mirror substrates as solids (spheres and planes
  exact, aspheres as B-spline sections, Fresnel facets and risers, toric
  and cylinder lenses, freeforms and displaced slabs cut from a cylinder by
  B-spline faces, freeform mirrors), cemented groups as touching solids, a
  mechanical diameter beyond the clear aperture with the surfaces continued
  as they are polished (spheres and toroids as themselves, aspheres as their
  best fit sphere) or flat lands, 45 degree bevels on rim edges in air,
  edge thickness checks, a barrel with retaining rings, spacers and a stop
  plate cut to the lenses, ray fans as wires or tubes, names and colours,
  a section plot, a 3D plot and glTF export; checked against analytic volumes, the traced rays
  and overlaps of the parts (notebook 415, CAD export of lens systems); spacer
  bores follow the traced beam envelope (also off axis), and spacers
  between overlapping lenses are cylinders
- `nsrt`: new, tested: non-sequential ray tracing; oriented faces with a
  medium on each side (conics and `raytrace` sag surfaces, rectangles,
  cylinders, cones, spheres, boxes) and triangle meshes with a bounding
  volume hierarchy built by the surface area heuristic and searched
  nearest box first, up to the nearest hit on the analytic faces (STL, STEP and build123d solids tessellated, properties
  assigned per solid or per face by label, prefix pattern or function),
  `FaceProperty` with Fresnel, fixed or angle dependent R and T, thin-film
  coatings and BRDF/BTDF scatter, bulk absorption, a deterministic
  splitting trace with Russian roulette and a Monte Carlo trace, importance
  sampling of scatter towards targets (one-sample MIS), detectors with the
  event history of every ray (reflection, scatter, face paths),
  irradiance maps, power balance and `Scene.add_system()` that turns a
  sequential `raytrace.System` with its `cad` mechanics into faces (lands,
  ground bevels and rims, barrel, spacers); numba kernels with a numpy
  fallback; checked against the sequential trace, Fresnel slabs, TIR,
  the integrating sphere, view factors and ghosts from
  `photography.ghost_system` (notebooks 440 (non-sequential ray tracing)
  and 441 (stray light in Caldwell's lens))
- `achromats`: new, tested: the cemented achromat by hand. Power split
  of a thin achromat, curvatures from the shape factor, third-order
  spherical aberration and coma of the thin doublet as functions of the
  bending (checked against `raytrace`), the aplanatic shapes and a table
  of glass pairs with their secondary spectrum (notebook 430, designing an
  achromat by hand)
- `predesign`: new, tested: third-order predesign with thin lenses in
  air: `ThinLenses` (powers, spaces, stop, glasses, shapes, object and
  aperture; from a Delano diagram or from a system of singlets) with its
  paraxial rays and its Seidel and primary colour sums lens by lens,
  identical to those of `raytrace` for the zero thickness system, each
  sum a quadratic in the shape factor of its lens
  (`seidel_quadratics()`); thick systems with the principal planes at the
  thin lenses (`system()`, scaled to a length with `for_length()`);
  `solve()` for targets of the sums, the colour, the focal length, the
  Petzval sum and the track by least squares from many starts (shapes,
  powers, spaces, model glasses), `thick_corrected()` for the thickness of
  the lenses; Welford's singlet formulas (notebook 417, thin-lens
  predesign)
- `lens_landscape`: the merit function landscape beyond one local
  minimum, tested on an analytic double well and on real lenses: random
  starts that trace, damped least squares from each and clustering into
  distinct minima with their basin sizes, `stationarity()` (gradient,
  Hessian and Morse index by central differences), Newton's method onto
  saddle points (`refine_stationary()`), a climbing image nudged elastic
  band between two minima (`minimum_energy_path()`), Bociort's
  saddle-point construction (`insert_null_lens()`, the curvatures at which
  a null lens is stationary, `descend_from_saddle()`), and basin hopping
  with a Metropolis rule on the logarithm of the merit function; local
  runs count their merit function evaluations
  (notebook 412, global optimization and saddle points)
- `lens_optimization`: damped least squares lens optimization, tested
  (singlet bending for minimum spherical aberration, aspheres, solves):
  curvatures, thicknesses, object distance and even aspheric terms as
  variables, solves for total length and object side NA, operands for
  transverse ray errors, distortion and telecentricity (also of the real
  chief ray through the stop centre), paraxial targets and clearances (centre and edge thicknesses at the rim of the full beam),
  stages of growing aperture and field;
  `DampedLeastSquares`, the classical lens design optimizer (Levenberg-Marquardt
  with Nielsen's damping update, Jacobian from the tolerance sensitivities):
  variables for curvatures, thicknesses, air spaces (lens shifts), conics,
  aspheric terms and model glasses (n_d, V_d) with a glass map constraint, a
  small catalogue and snapping to the nearest real glass; solves for the
  paraxial focus, the entrance pupil and a curvature for the focal length;
  operands for polychromatic ray errors, RMS spots, wavefront (OPD), Seidel
  sums and primary colour; constraints (focal length, colour, edge and centre
  thickness, length) held with Lagrange multipliers (notebook 410, lens optimization); solves for
  the length and the object side NA and the object distance as a variable,
  as in `LensOptimizer` (notebook 406, Delano diagrams, section 8: clearances as constraints
  and their prices); `predicted_gain()` ranks candidate variables (e.g. an
  asphere on each surface) by the linearized decrease of the merit function
  (notebook 406, Delano diagrams, section 7); `ftheta()`, the F-theta law
  h = f*theta of scan lenses as an operand (notebook 433, scan lenses);
  `DiffractivePhase` and `diffractive()`, the phase terms of a diffractive
  surface as variables (notebook 422, hybrid diffractive lenses);
  `MultiConfiguration`, several configurations of one lens (zoom positions,
  object distances, wavelength bands, temperatures) optimized together:
  `Shared` variables, `ConfigVariable` and `per_configuration()` for the
  parameters of one configuration, `in_configs()` for operands, solves and
  constraints in some configurations, weights per configuration,
  `configure()` for overrides and `from_zoom()`/`to_zoom()` for
  `zoom.ZoomLens`; analytic Jacobians with `jac="analytic"`, each
  configuration linearized on its own; `LensOptimizer(configurations=...)`
  with shared variables (notebook 411, multi-configuration optimization);
  `substitute_glasses()`, catalogue glasses tried element by element with a
  short re-optimization each (finds a flint for a two-crown doublet; an
  athermal pair in notebook 416, athermal lens design)
- `merit`: new, tested: composable merit function operands, `Quantity`
  objects (functions system -> values in physical units) that become
  operands (`target()`) or `lens_optimization.Constraint` objects
  (`equal()`, `at_least()`, `at_most()`, `between()`) and compose with
  arithmetic, selection and reductions, their Jacobians along (analytic
  for real chief rays, central differences for paraxial data): first
  order data, real NA, lengths, vertex positions, centre, edge and
  sampled minimum thicknesses, the air space around the stop, chief ray
  heights, slopes and angles (CRA, telecentricity), relative distortion
  against projection laws, chromatic focal shift, real ray lateral colour,
  paraxial ray data, angles of incidence, longitudinal aberration and
  spherochromatism, the offence against the sine condition, Seidel and
  third order sums, asphere coefficient norms; real ray data on any
  surface (coordinates, direction cosines, angles, incidence); surface
  manufacturability (asphere departure from the best fit sphere and its
  slope, surface slope at the rim, diameter to thickness); tolerance
  sensitivity and as-built performance from the linear model of
  `tolerancing`, with compensators; Jacobians checked against
  differences of complete traces (notebook 410, lens optimization,
  section 7)
- `off_axis`: new, tested: off-axis mirror systems: the local radii and
  the Fringe Zernikes of an off-axis segment of a conic in its tangent
  frame (`off_axis_conic()`, `segment_sag()`, `segment_zernikes()`),
  aperture offsets (a decentred plane stop, `off_axis_parabola()`) and
  field bias, rectangular and ring fields, conic constants from linear
  Seidel conditions (`solve_conics()`), a Cook three-mirror anastigmat
  offset in aperture and field (`cook_tma()`), footprints and the
  clearance of every beam around every mirror and the detector
  (`footprints()`, `beam_clearance()`), the pupil proximity of every
  surface from the footprints of the single field points, along and
  across an off-axis field (`pupil_proximity()`; notebook 843, six-mirror
  EUV projector), mirrors with Zernike freeform
  departures centred on their footprints (`freeform_mirrors()`),
  Zernikes and RMS over a field grid, full-field displays and layouts
  with the mirrors drawn over their footprints; operands over a
  two-dimensional field for damped least squares (`field_wavefront()`,
  `focal_length()` from real chief rays, `clearance_penalty()`); with the
  new variables `ZernikeTerm`, `Tilt`, `Decenter` and `ImageTilt` of
  `lens_optimization` and the `centre` of `raytrace.ZernikeSurface`
  (notebook 438, off-axis mirrors and nodal aberrations)
- `nodal`: new, tested: nodal aberration theory: the field displacement
  vectors of the spherical and aspheric part of every decentred or
  tilted surface relative to the optical axis ray, the sums W131, A131,
  W222, A222, B222, W220M, A220M, B220M and the distortion terms, Fringe
  Zernikes over a field (closed form, or sampled over an offset
  aperture), the nodes of binodal astigmatism, the coma-free pivot, a fit
  of the nodal field dependence to ray traced Zernikes, the focus from the
  boresight tilt and the field dependence of Zernike freeform departures;
  checked against the ray tracer on a misaligned Ritchey–Chrétien (coma
  and astigmatism within a few per cent), an off-axis paraboloid and
  freeform terms on both mirrors
  (notebook 438, off-axis mirrors and nodal aberrations)
- `tolerancing`: Monte Carlo tolerancing, tested: tolerances (power in
  fringes, radius, thickness and air space, axial position of an element,
  image plane, index, Abbe number, element decentre, element tilt about a
  pivot, wedge, inner centration of an asphere, surface irregularity in
  fringes of a Zernike shape, index inhomogeneity of the blank) with
  Gaussian, uniform
  or end point distributions, applied before or after the compensators;
  performance vectors of the polychromatic RMS spot and the RMS wavefront per
  field (full pupil, valid for decentred lenses); compensators from
  `lens_optimization` variables (focus, axial manipulators), lateral and
  tilt manipulators, image plane tilt and the wavelength, with soft ranges
  (damped least squares); sensitivity tables, variance budgets, full Monte
  Carlo runs (optionally keeping the performance vectors) and
  the linear model (exact quadratic merit), compensator choice, inverse
  sensitivity and tolerance allocation from a budget; correction aspheres
  (`SurfaceFigure`) (notebooks 413, Monte Carlo tolerancing, 418, elements
  or aspheres, and 824, lens tolerances and wafer yield)
- `path_derivatives`: new, tested: the change of the wavefront by small
  errors from the optical paths along the rays of the nominal lens, for
  `tolerancing.ToleranceAnalysis(jac="paths")`; all kinds of errors within
  0.2 % of full traces for a lithography lens, without the products of errors
  and nominal aberrations (notebook 418, elements or aspheres)
- `specs`: new, tested: lens specifications, `Requirement` objects (a
  `merit.Quantity` between limits) in a `LensSpec`, checked with margins and
  pass/fail, turned into constraints, penalty operands and a
  `DampedLeastSquares` that meets the spec; the quantities `spot_rms()`,
  `rms_wavefront()` and `mtf()` (checked against the diffraction limited
  MTF of an ideal lens; with several wavelengths the lateral colour is
  included) (notebook 416, athermal lens design)
- `thermal`: new, tested: lenses at another temperature and pressure: the
  SCHOTT dn/dT model of the glass catalogues with the conversions between
  catalogue air, system air and vacuum (the index at the catalogue's
  conditions is the catalogue index; absolute and relative dn/dT checked
  against TIE-19 by hand), the index of air (Kohlrausch, Edlen),
  `system_at()` with surfaces, glass thicknesses and air spaces expanding
  with the CTE of their glass or the mount (a uniform expansion scales the
  focal length exactly; scaled aspheres and Q surfaces have scaled sags),
  `thermal_focus_shift()`, the thermal glass constant (checked against the
  traced focal length drift of singlets) and the thin athermal achromat
  (checked against a traced doublet) (notebook 416, athermal lens design)
- `lens_mounts`: new, tested: low-stress mounts as elastic pads around a
  finite element model of the lens (three bipods, blade ring, athermal
  silicone ring, seats with soft springs, clamped ring), loads by weight,
  temperature, uneven seats and the distorted cell ring under actuator
  forces, stress birefringence, eigenmodes and their energy, softest mount for
  a minimum eigenfrequency, half-sine shocks, a local model of the glass
  below a glued pad, expansion of metal pads (shear lag), the lens on its
  cell and actuators, mesh drawings, schematic CAD models (checked for
  equilibrium, against the ring under diametral load, the disk under line
  load, the free plate modes and the shock spectrum of a half-sine; notebook 419, lens mounts)
- `manipulators`: new, tested: small rigid body motions of lens elements
  from actuator strokes (`StrutMechanism`: tripod, lateral stage, hexapod,
  bipods), parasitic motion of leaf spring guides, Fringe Zernikes per
  element motion over the field, Alvarez and rotating astigmatic plates,
  elastic deformation of an element with tetrahedral finite elements
  (scikit-fem, checked against plate theory for the saddle and the sag
  under its own weight), eigenmodes, steady heat conduction, thermal stress and
  the index changes by temperature and stress, put into the ray trace, a greedy choice of
  manipulators by cost, and schematic CAD mounts
  (notebook 470, lens manipulators)
- `delano`: Delano's y-ybar diagram, tested: the diagram of any centred
  `raytrace.System` (powers, spacings, magnification, NA, pupils and
  cardinal points agree with the paraxial trace and `abcd`), thin lens
  systems from a drawn polygon, thick singlets with the same first order
  properties (principal planes, `thicken()`), `refine()` for hand drawn
  layouts (Petzval sum, spaces, beam heights, power signs); mirror systems
  with signed indices: the Petzval sum of surfaces (`surface_petzval_sum()`),
  the folded vertex positions, the clearance between beams and mirrors and
  the folded meridional section drawn from the polygon (`vertex_z`,
  `clearance()`, `draw_folded()`; notebook 843, six-mirror EUV projector); cemented
  achromats with the power split of a thin achromat (`achromat()`) and
  systems of them from a diagram (`thicken_achromats()`; notebook 439,
  SMS microscope objective)
- `stops`: new, tested: stops, pupils and vignetting of paraxial
  systems of thin lenses and apertures: the aperture stop, entrance and
  exit pupils (also telecentric), the chief ray, the apertures projected
  into the pupil, the vignetting factor (circle overlap, checked by
  tracing rays) and the field limits (notebook 401, stops, pupils and
  vignetting)
- `sms`: new, tested: the simultaneous multiple surface (SMS) method in
  two dimensions: two rotationally symmetric surfaces built point by point
  (chain, seed, skinning) so that two symmetric object points (or plane
  waves) are imaged exactly by meridional rays, with fixed surfaces between
  them; `SMSDesign.from_system()` takes the media, the fixed surfaces and
  the image points from a start system (e.g. from `delano.thicken()`) and
  keeps its first order properties; the profile traced directly
  (`ProfileSurface`) or fitted with Q-bfs polynomials; checked against the
  ray trace (meridional fans of the design points at 1e-8 waves; notebook
  439, SMS microscope objective)
- `qaspheres`: new, tested: Forbes' Q-type aspheres; the Q-bfs
  polynomials (orthonormal in slope, built by Gram–Schmidt with
  Gauss–Chebyshev quadrature) and the Q-con polynomials (Jacobi
  P_m^(0,4)), their sags, `QbfsSurface` and `QconSurface` for the ray
  tracer (Newton intersection, normals, paraxial curvature and fourth
  order term for the Seidel sums), the best fit sphere through vertex and
  rim, fits of any sag (`fit_qbfs()` by slope projection, stable under
  truncation, and `fit_qcon()`), the rms slope as a manufacturability
  measure and `QCoefficient`, a variable for
  `lens_optimization.DampedLeastSquares`; checked against Forbes' closed
  forms, numerical slopes and even aspheres
  (notebook 420, Forbes Q aspheres); `Q2DSurface` and `Q2DCoefficient`
  extend Q-bfs to freeforms with azimuthal terms u^m Q_n^m(u^2) cos/sin(m
  phi) whose gradients are orthonormal in the Q-bfs weight (Forbes 2012),
  checked for orthonormality, against Q-bfs for m = 0 and against
  numerical gradients
  (notebook 437, phone camera lens with Forbes Q polynomials)
- `fresnel`: Fresnel lenses, tested: a parent surface (sphere, conic,
  even asphere) collapsed into zones of constant pitch, constant depth or
  given radii, with curved or flat (conical) facets and drafted risers
  (`FresnelSurface`); ray tracing on the base plane with the parent's
  normals (ideal model) or through the real sawtooth (riser hits, shadowing
  and TIR lost or traced on as stray light, optical path with the steps);
  classification of the rays of a pupil (`facet_losses()`), exact facet
  slopes for a focus (`focusing_slopes()`) and the fit of a parent to
  slopes (`surface_from_slopes()`); kinoform depth, scalar efficiency and
  the diffractive Abbe number; PMMA dispersion
- `freeform`: new, tested: beam shaping by ray mapping; the radial ray map
  from equal enclosed power, Fermi–Dirac flat tops, the two-lens Gaussian
  to flat-top shaper (Kreuzer, Hoffnagle–Jefferson) from equal optical path
  and Snell's law, the optimal transport map between two irradiances on
  grids (log-domain Sinkhorn with a separable kernel), least squares
  integration of a gradient field, a plano-freeform lens that sends a
  collimated beam along a given map, and `TabulatedSurface`, a tabulated
  radial or x–y sag for the ray tracer; checked against the closed-form
  map, collimation and equal optical path, separable maps and traced
  irradiance (notebook 609, freeform beam shaping)
- `grin`: new, tested: ray tracing through gradient-index media (the ray
  equation in the parameter dt = ds/n, Runge-Kutta-Nyström after Sharma,
  Kumar and Ghatak, with the optical path and exact end points on a stop
  surface); media with closed form rays: Luneburg lens, Maxwell's
  fish-eye, parabolic and hyperbolic secant rods, an exponential layer
  (mirage), or any index function with a numerical gradient; checked
  against all closed forms (notebook 409, GRIN optics)
- `phone_lens`: new, tested: smartphone camera lenses; model glasses of
  the optical plastics (cyclo-olefin polymers and polycarbonate or
  polyester flints), operands and constraint functions for the sensor
  (chief ray angle, distortion against f tan theta, lateral colour,
  element and air thicknesses sampled from the axis to the rim of the
  real beam), real ray clear apertures, a refit of Q-bfs surfaces as even
  aspheres, `close_focus()` (the whole lens moved to focus on a near
  object), the six element f/1.8 design of notebook 437 (phone camera
  lens with Forbes Q polynomials) with a 0.11 mm IR filter and a 0.15 mm
  gap to the sensor (`DESIGN`), and the earlier five element designs for
  infinity and 100 mm (`DESIGN_5P`) and for infinity only
  (`DESIGN_5P_INFINITY`)
- `zoom`: new, tested: mechanically compensated zoom lenses; thin lens
  conjugates, the two-group zoom (spacing and back focus for a focal
  length), the four-group zoom with variator and compensator (afocal or
  finite, both branches of the compensator), `ZoomLens` for a traced
  system with variable gaps (spacings interpolated in log f, solved
  spacings, refocusing, group positions and focal lengths) and the Olympus
  4.7× compact zoom of US 7,583,450 with catalogue glasses
  (`olympus_zoom_us7583450()`, also with its inner focusing for near
  objects) (notebook 435, zoom lenses); a zoom optimized over all its
  positions at once with `lens_optimization.MultiConfiguration.from_zoom()`
  (notebook 411, multi-configuration optimization)
- `spectacles`: new, tested: spectacle lenses and presbyopia; Hofstetter's
  fits of Duane's amplitude of accommodation and the add for a reading
  distance, the add profile along the corridor, progressive surfaces by
  sparse least squares on the second derivatives (mean power and
  astigmatism weights, hard and soft designs), the surface power and
  cylinder from the fundamental forms, sphero-cylinders from power
  matrices, and `ProgressiveLens`, a lens traced as worn from the centre
  of rotation of the eye (power and prism along every line of sight)
  (notebook 434, progressive spectacle lenses)
- `scan_lenses`: new, tested: scan lenses for laser scanning; the chief
  ray heights against the F-theta law (`ftheta_error()`,
  `ftheta_distortion()`), the image space telecentricity, the beam of a
  two-mirror galvo scanner (`lidar.galvo_beam()`) traced through a lens
  with the pupil anywhere between the mirrors (`galvo_spots()`), the
  mirror angles for given spot positions by Newton's method
  (`invert_scan()`) and `CorrectionTable`, the lookup table of scanner
  controllers with bilinear or bicubic interpolation; checked against an
  ideal lens (f tan theta, telecentric and one-mirror scans exact) and
  `galvo_xy()`; an F-theta lens and a telecentric scan lens designed with
  `lens_optimization` (notebook 433, scan lenses)
- `fisheye`: new, tested: fisheye lenses; the rectilinear, equidistant,
  equisolid, stereographic and orthographic projections and their
  inverses (`image_height()`, `field_angle()`), their radial and
  sagittal scales (`local_scales()`), real chief ray heights against a
  projection (`projection_error()`, `projection_distortion()`), the
  relative illumination from the real entrance pupil area and the image
  heights (`relative_illumination()`, checked against cos^4 of an ideal
  lens) and the 190 degree equisolid f/4 lens of notebook 436 (fisheye
  lenses) (`fisheye_lens()`); with `raytrace.System(wide_angle=True)`
  (rays beyond 90 degrees launched normal to their direction and aimed by
  continuation in the field angle, `raytrace.field_direction()`,
  `System.real_entrance_pupil()`) and the operand
  `lens_optimization.projection()`
- `eyepieces`: new, tested: Huygens, Ramsden, Kellner, Plössl and Erfle
  eyepieces as `raytrace` systems traced backwards from the eye pupil
  (scalable to any focal length); eye relief from the pupil imaging,
  apparent field, distortion and lateral colour in angle, field curves in
  diopters, angular blur, pupil aberration (kidney beans) and afocal
  telescopes with an objective in front; checked against Newton's equation
  for the pupil (notebook 431, eyepieces)
- `visual_optics`: new, tested: the eye as an optical instrument. The
  Navarro schematic eye with accommodation and the dispersion of the
  ocular media as a `raytrace` system (`navarro_eye()`), the vergence it
  focuses (`focus_vergence()`, `eye_for_vergence()`), the retinal scale,
  the chromatic eye of Thibos, the Stiles-Crawford apodization, the
  monochromatic and polychromatic OTF in cycles per degree from the traced
  wavefront (checked against the diffraction limit), retinal images of
  charts, cone mosaics and their Nyquist limit, Barten's contrast
  sensitivity and Hofstetter's amplitude of accommodation (notebook 455,
  the eye and visual optics)
- `prisms`: new, tested: a non-sequential polarization ray trace through
  convex glass prisms with refracting, TIR, mirror coated and roof faces
  (3×3 polarization ray tracing matrices, coatings from `coatings`); Porro
  prisms, the Porro system and the Schmidt–Pechan prism, image orientation
  from the reflections, 2D sections, tunnel diagrams and glass paths, Jones
  pupils, the roof phase error, the polarized PSF and a multilayer phase
  coating; checked against the TIR phase formula and the reflection
  matrices (notebook 432, binoculars and erecting prisms)
- `lens_catalog`: tested: example lenses for `raytrace`: Caldwell's fused
  silica KrF projection lens, an ArF immersion objective, a KrF REMA
  objective, a zoom axicon illuminator, the KrF lenses of notebooks 406
  (Delano diagrams) and 418 (elements or aspheres), a hyperbolic singlet,
  and the indices of fused silica they use. The names can also be imported
  from `raytrace`
- `ray_derivatives`: tested: exact derivatives of real ray traces with
  respect to the parameters of a system (differential ray tracing), used by
  `lens_optimization` for the Jacobian. A `Linearization` finds out what
  each parameter changes (shape, position, tilt, index) and propagates the
  derivatives of the ray along with it
