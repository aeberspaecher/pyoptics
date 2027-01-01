# Modules

What each module does and how mature it is. Planned work is listed in
[`WIP.md`](https://github.com/aeberspaecher/pyoptics/blob/master/WIP.md),
finished work in
[`CHANGELOG.md`](https://github.com/aeberspaecher/pyoptics/blob/master/CHANGELOG.md).

## Maturity

pyoptics is version 0.1. Every module below has tests, but they differ in
how settled their API is and how widely they are used. Each module belongs
to one of four tiers:

| Tier | Meaning | Modules |
|---|---|---|
| Core | API unlikely to change; broad tests against analytic results; used by most notebooks | `propagators`, `fft`, `utils`, `masks`, `geometry`, `analytical`, `bases`, `beams`, `abcd`, `interfaces`, `thin_films`, `polarization.jones`, `polarization.mueller`, `imaging`, `raytrace` |
| Tested | Numerics checked against analytic or published results; the API may still change | all modules not listed in another tier |
| Showcase | Written for one or two notebooks; tested, but narrow and not designed as a general API | `rainbow`, `schlieren`, `billiard`, `cloak`, `tweezers`, `eyepieces`, `prisms`, `phone_lens`, `spectacles`, `polishing`, `sensor`, `lightfield`, `telescopes`, `segmented`, `lensing`, `echelle`, `adc`, `arvr`, `lidar`, `structured_light`, `photothermal`, `displacement`, `overlay`, `surface_scatter`, `roughness`, `lightsheet`, `halos`, `sketch` |
| Unfinished | Stubs or known gaps | the functions in `polarization._polarization` |

The labels "new" and "mature" in the list below say how long a module has
been around; the tier says what to build on.

## All modules


- `propagators`: mature and tested (Rayleigh-Sommerfeld, Fresnel, Fraunhofer,
  band-limited and padded propagation; vectorial propagation of [E_x, E_y]
  with the longitudinal component E_z, any scalar propagator vectorized,
  Mansuripur's high NA focusing, checked against the Richards-Wolf integrals;
  propagation onto free output windows: shifted angular spectrum method with
  Matsushima's band limit, scaled Fresnel and Fraunhofer integrals, far field
  in chosen directions)
- `diffraction_integrals`: new, tested: Kirchhoff, Rayleigh-Sommerfeld I
  and II, Fresnel and Fraunhofer compared. Closed forms on the axis of a
  circular hole (`circular_aperture_on_axis()`, checked against the
  angular spectrum method), the 2D integrals over a slit for any aperture
  field (`slit_integral()`, `slit_field()`), the paraxial slit fields in
  closed form (`slit_fresnel()`, `slit_fraunhofer()`), the sufficient
  distance of the Fresnel approximation (`fresnel_validity_distance()`),
  and a slit in a nearly perfectly conducting screen solved with the FDFD
  for both polarizations (`slit_rigorous()`, reproduced by RS I from its
  aperture field) (notebook 106, diffraction integrals compared)
- `gratings`: new, tested: diffraction gratings. The grating equation and
  the propagating orders (`order_angles()`, `propagating_orders()`), the
  Littrow angle, Rayleigh wavelengths, resolving power and angular
  dispersion; thin-grating efficiencies of amplitude, binary, sinusoidal
  and blazed phase gratings, and rigorous efficiencies of surface relief
  profiles with RCWA (`relief_layers()`, `rcwa_efficiencies()`)
  (notebook 107, diffraction gratings)
- `tilted`: propagation onto tilted planes, tested: scalar and vectorial
  fields from z = 0 onto a plane with any rotated normal and back (tilted
  source to parallel target), sampled in the plane's own coordinates; exact
  non-uniform plane wave sum (separable for tilts about x or y, finufft or a
  direct sum otherwise) and Matsushima's spectrum rotation with the
  Jacobian; carrier removal, power flux and ISO 11146 beam widths on
  inclined planes (detectors); Wigner and Husimi functions of 1D fields
  (`wigner()`, `husimi()`, the latter checked as the smoothed Wigner
  function); `tilted_plane()` and
  `vectorial_tilted_plane()` are also available from `propagators`
- `fdfd`: new, tested: finite-difference frequency-domain solver in 2D
  (Ez and Hz) on the Yee grid of `fdtd` with its shapes and media (and a
  graded background permittivity given as a function, e.g. a GRIN lens;
  checked against the exact field of Maxwell's fish-eye), a
  stretched-coordinate PML and Bloch boundaries; driven solves (line
  currents, plane waves injected on a total-field box without leakage),
  resonances (quasi-normal modes and Q by shift-invert Arnoldi) and mode
  tracing through a change of the structure by field overlap; far fields
  from outgoing cylindrical waves and the directionality of the emission;
  checked against the cylinder series and the exact microdisk modes
  (`analytical.disk_resonance`), the slab under oblique incidence and the
  FDTD (notebooks 230 (FDFD basics) and 231 (limaçon microcavity)); Husimi functions of Ez modes on the cavity
  boundary in Birkhoff coordinates (`husimi_birkhoff()`, notebook 232, Husimi functions and ray chaos)
- `fdtd`: new, tested: finite-difference time-domain
  solver for Maxwell's equations in 1D, 2D and 3D (2D polarizations Ez and Hz,
  with the TE/TM naming explained in the module docstring), NumPy kernels
  and compiled numba kernels (optional, about ten times faster, identical
  results), shapes with sub-cell permittivity averaging (anisotropic for
  the Hz mode), conductive and dispersive media (Drude, Lorentz, Debye,
  fits to n + ik data),
  convolutional PML, PEC and periodic boundaries, point and line current
  sources and a total-field/scattered-field plane wave, probes, snapshots
  (float16, ring buffer, streaming to HDF5), running DFTs and flux
  monitors, plots and animations (also of the steady state from one DFT);
  tilted line sources for oblique beams; checked against `thin_films`
  (Bragg mirror, lossy, Drude, Lorentz and Debye films) and the exact
  cylinder series in both polarizations (also for a Drude metal);
  waveguides: a mode solver that is exact on the Yee grid, one-way mode
  sources (TFSF), mode monitors with forward/backward amplitudes and
  S-parameters, waveguide shapes (paths, S-bends, bends, rings) and
  resonance analysis by the matrix pencil method (Q factors), checked
  against the analytic slab waveguide, supermodes of coupled waveguides and
  the Fabry-Perot modes of a slab; periodic structures: Bloch boundaries
  (oblique incidence at a fixed transverse wave number), diffraction
  orders of gratings and band structures of photonic crystals
  (`bloch_modes`), checked against `thin_films`, RCWA (`litho.rcwa`), the
  analytic bands of a Bragg stack and the band gap of a rod lattice;
  devices: lattices with defects (`Lattice`), photonic-crystal
  waveguides (supercell bands, transmission through a sharp bend) and
  cavities (Q against the crystal size), a fibre-to-chip grating coupler,
  complex transmission of unit cells (`DiffractionOrders.coefficient`)
  for a metasurface phase library and a metalens; 3D: all six components
  (float32 and numba by default, CPML stored only in the layers), 3D
  shapes (`Sphere`, `Box`, `Cylinder`, `Prism` extrusions of 2D shapes),
  plane sources, a TFSF plane wave along z with the incident spectrum
  recorded, plane monitors, flux through planes and section plots,
  checked against the vector Mie series (near field and scattering cross
  section of a sphere); the photonic nanojet; diffraction orders (m, n) of 3D periodic cells;
  `Medium.from_index` for metals at one wavelength (an exact Drude match);
  the rigorous FDTD mask model `litho.FDTDMask`
- `analytic_phase`: propagation with analytic handling of the wavefront
  phase after Wyrowski and coworkers, tested: fields stored as a smooth
  sampled amplitude times a separable quadratic phase with carrier
  (`QuadraticPhaseField`); exact semi-analytical Fourier transforms (SFT)
  with automatic switch to the FFT; angular spectrum and Fresnel propagation
  with the same small number of samples at any distance, through the focus;
  propagation onto tilted planes (spectrum rotation with only the smooth
  amplitude interpolated); pointwise homeomorphic Fourier transform and
  geometric propagation with amplitude transport and Gouy phase
- `fieldtrace`: field tracing after Wyrowski and Kuhn (2011), new: a
  `Field` of E_x, E_y as smooth amplitude times analytic phase (scalar with
  a Jones vector while globally polarized, E_z, H and the Poynting vector
  on demand); free-space operators (spectrum of plane waves and Fresnel via
  the SFT, far field, geometrical optics) chosen automatically per step from
  1D cuts (error against the converged SPW result, effort = converged
  samples), components (thin lens, thin element, aperture, interface, Jones
  matrices, any callable), detectors and a `Chain` with a step-by-step
  report; polarization "auto" switches between scalar and vector fields;
  `Trace(system)` and `Chain.from_system()` take a field through a
  `raytrace.System` (polarization ray trace, ray field summation) and hand
  over to wave optics behind it; `Parallel` arms (interferometers) and
  `Obstruction` (Babinet parts on their own grid) carry a `FieldSum` whose
  parts are added at the detector; operator "fresnel_ft" (single-FT
  Fresnel) for small, strongly diffracting fields; `Field.overlap(mode)`
  and the detector quantity "coupling" give the power coupling efficiency
  into a mode (e.g. of a single-mode fibre); `LocalPlaneInterface` and
  `ThinElement(method="lpia")`: curved and structured interfaces in the
  local plane interface approximation (local law of refraction, Fresnel
  matrix at the local angle of incidence, vectorial polarization, ray field
  summation), with a report of steps, total internal reflection, narrow
  facets and caustics (notebook 462, local plane interface approximation)
- `source_modes`: new, tested: partially coherent, polychromatic and pulsed
  sources for `fieldtrace`. A source is an `Ensemble` of modes (unit power
  fields with power weights) that `trace()` runs through a chain (or a
  callable chain(wavelength) for dispersive systems); `EnsembleResult`
  adds irradiance, power, fibre coupling and the mutual intensity / degree
  of coherence at any detector, `field_at()` evaluates a field at any
  point without aliasing its analytic phase. Sources: the Gaussian Schell
  model by its coherent modes (`gaussian_schell()`, `gsm_parameters()`,
  `gsm_m2()`, `gsm_width()`), thermal or explicit multimode lasers
  (`multimode_laser()`, `hermite_gauss()`), point emitters with exact
  spherical phase and incoherent extended sources (`point_source()`,
  `extended_source()`, `lambertian_disk()`), spectra (`polychromatic()`,
  `gaussian_spectrum()`) and pulses as coherent spectral fields
  (`gaussian_pulse()`, `Pulse`; `PulseResult` gives the group delay and
  the space-time envelope). Checked against the GSM spreading and
  coherence, M², the van Cittert–Zernike theorem, the group delay and GDD
  broadening in glass and Bor's focal pulse broadening (notebook 461,
  source models in field tracing)
- `polygons`: new, tested: polygons as (N, 2) vertex arrays: signed area,
  centroid and second moments, the exact Fourier transform of any polygon
  (Lee and Mittra's edge sum, with a Taylor series near k = 0 and vertices
  taken relative to their mean, so clips far from the origin keep their
  digits; shared by `segmented`, `photography` and `litho.mask`), even-odd
  point containment, Sutherland-Hodgman clipping to a window and wire
  outlines along polylines (`path_polygon()`, miter joins as GDSII paths)
- `fft`, `utils`, `masks`, `geometry`, `analytical`: mature and tested
  (`fft.czt()`: Bluestein's chirp-z transform; `fft.zoom_FT()` and
  `zoom_inv_FT()` evaluate `FT()` and `inv_FT()` on any equidistant grid)
  (`utils.pad()`/`unpad()` for centered zero padding; `analytical` holds the
  Airy pattern, its encircled energy, the diffraction limited OTF and the
  exact series solutions for a dielectric cylinder (TE) and sphere (scalar),
  also for beams: `cylinder_field()`, `sphere_field()`, and the vector
  Lorenz-Mie solution of a sphere: `mie_coefficients()`, `mie_field()`,
  `mie_efficiencies()`, and its far field `mie_amplitudes()` (S1, S2, checked
  against the optical theorem and the scattering efficiency))
- `bases`: mature (Zernike, Legendre, Chebyshev bases, numerical
  orthogonalization, fits); all bases can be shifted and rotated, Legendre and
  Chebyshev derive from the abstract `TensorProductBasis`; tested
- `beams`: tested (plane, spherical, Hermite-Gaussian and Laguerre-Gaussian
  beams)
- `interfaces`, `thin_films`: mature and tested (Fresnel coefficients,
  coherent multilayer stacks; `stack_transfer_functions()` gives r and t on
  the angular spectrum grid of a field)
- `optical_constants`: new, tested: Lorentz and Drude oscillators
  (`lorentz_oscillator()`, `drude()`), the Lorentz-Drude fits of Rakić et
  al. for Ag, Au, Cu and Al (`metal_permittivity()`), plasma energy and
  electron density, the Sellmeier formula read as oscillators
  (`sellmeier_resonances()`), the Wemple-DiDomenico single oscillator and
  a linear Drude fit, the causal response of an oscillator
  (`lorentz_response()`), the Kramers-Kronig relations in both directions
  (`kramers_kronig_real()`, `kramers_kronig_imag()`) and the partial f-sum
  rule (`effective_electrons()`) (notebook 002, optical constants and
  Kramers-Kronig)
- `materials`: Abbe (n_d, V_d) dispersion model via a two-term Cauchy
  formula, the index of water (Daimon and Masumura, 20 deg C) and of
  standard air (Ciddor), and of GeO₂-doped silica (Fleming's Sellmeier
  data for SiO₂ and GeO₂ with a linear mixing rule), and of the infrared
  materials ZnSe (Tatian) and germanium (Icenogle), tested
- `rainbow`: new, tested: rays through a spherical drop with any number of
  internal reflections (exact vector trace, Fresnel factors for s and p),
  Descartes' angles, the geometric cross section of every order, Airy's
  theory of the bow, and the drop as a sequential `raytrace.System` (one
  tilted surface per intersection); checked against the deviation
  formula, the envelope theorem, a Monte Carlo of traced rays, energy
  conservation and the Mie series (notebook 906, rainbows and glories)
- `schlieren`: new, tested: schlieren, shadowgraph and the knife-edge tests
  of Foucault and Ronchi as Fourier plane filters: knife edge, slit, wire
  and Ronchi ruling on the focal plane grid, coherent images of a point
  source and incoherent images of slit and pinhole sources, the geometric
  limit (transverse aberration through the filter), Toepler's contrast
  f eps/a and the linear knife-edge transfer for weak wavefronts (slope
  response for coarse structure, phase response for fine structure), knife
  defocus, a conic mirror at its centre of curvature and its zonal offsets,
  the Gladstone-Dale index of hot air and the shadowgraph -L laplace(W);
  checked against the Hilbert transform image of a knife at the focus, the
  knife-edge rule, Couder zone readings, Ronchi band periods and ripple
  contrast (notebook 511, Schlieren and knife-edge)
- `colour`: new, tested: CIE 1931 colour matching functions (analytic fit
  of Wyman, Sloan and Shirley), XYZ and sRGB of spectra, black body spectra;
  chromaticity x, y and u', v', the Planckian locus, correlated colour
  temperature and Duv, CIELAB and Delta E*ab, Bradford and von Kries
  chromatic adaptation (notebook 601, colour and colorimetry)
- `glasses`: optical glass catalogues of SCHOTT, OHARA, HOYA, CDGM, SUMITA
  and HIKARI (about 1600 glasses with the vendors' Sellmeier and power
  series formulas, from the refractiveindex.info database, CC0), tested:
  a `Glass` is a material n(wavelength_nm) for `raytrace.Surface`, Abbe
  numbers and relative partial dispersions for any lines, the normal line
  and dP_gF, catalogue search by n_d/V_d (and dP_gF), filters by status,
  index and Abbe number, secondary spectrum of thin achromats; real glasses
  for `lens_optimization.DampedLeastSquares.snap_glasses()` (notebook 407, glass catalogues);
  the SCHOTT dn/dT constants, reference temperature and CTE of every glass
  for `thermal` (notebook 416, athermal lens design)
- `polarization.mueller`, `polarization.jones`: Mueller calculus and basic
  Jones vectors and matrices, tested
- `vectorial_imaging`: vectorial, partially coherent imaging (Abbe's method)
  of 1D and 2D masks with conventional, annular, dipole and quasar sources,
  TE/TM/unpolarized/partially polarized illumination, contrast and NILS,
  tested (two-beam contrast of TE and TM waves)
- `litho`: lithography imaging toolbox built on `vectorial_imaging`,
  tested: illumination sources (conventional, annular, dipole, quadrupole,
  quasar, multipole with sector or circular poles, freeform maps) for any
  sigma and any polarization (x, y, TE/azimuthal, TM/radial, unpolarized,
  Jones, Stokes, degree of polarization); mask layouts with analytic
  diffraction orders (lines and spaces, isolated lines, trenches, dense,
  isolated and staggered contact holes, any rectangles, clear or dark
  field; polygons at any angle with exact Fourier coefficients from
  `polygons.polygon_ft()`, and `MaskLayout.from_gds()` for the cells,
  polygons and dicts of gdstk and gdspy with layer selection, a window as
  the period and a unit scale, without a GDSII reader of its own); mask stacks in the thin mask approximation (binary, attenuated
  PSM), with absorber transmissions from `thin_films` (angle and TE/TM
  dependent) and an optional boundary layer model for thick mask edges;
  projector with immersion (or dry), vectorial or scalar model, Fringe
  Zernike aberrations and pupil apodization (amplitude transmission
  1 + sum of Fringe Zernikes, optionally as log amplitude, or any
  transmission function); images in the resist on a thin film wafer stack (BARC, top
  coat, substrate; TE/TM Fresnel transmission, standing waves); metrics
  (contrast, ILS/NILS, threshold CD with linear or Fourier interpolation,
  dose to size, MEEF, focus-exposure
  matrix, Bossung curves, process window, exposure latitude vs. depth of
  focus, Gaussian resist blur) and plots (source, mask, pupil fill, images,
  Bossung curves, process windows); `litho.lens` hands a ray traced lens
  (`raytrace`) to the projector (Fringe Zernikes on the projector's pupil,
  distortion, telecentricity, placement of a small feature), computes CD,
  placement and best focus across a scanner slit with scan averaging and
  the linear scanner correction, and Zernike sensitivities with a quick
  aberration budget; `litho.budget` chains lens tolerances to the wafer
  (Zernikes and placements across the slit as a performance vector for
  `tolerancing`, sensitivities about the nominal lens per slit position, a
  lithographic error vector for the compensators, CD, placement and best
  focus changes, their statistics and the yield; notebook 824,
  lens tolerances and wafer yield) `litho.heating` models lens heating (absorbed
  power from the pupil fill and the reticle's orders, heat flow in each
  element, the Zernike and placement drift across the slit during a lot,
  and its correction with axial and wavefront manipulators, per wafer from
  a model or continuously; notebook 825, lens heating); `litho.element_heating` replaces
  its flat plates by 3D finite elements of the real lens shapes, with the
  thermal expansion of the surfaces (`LensHeating(fem=True)`, scikit-fem); `litho.stochastics` runs the resist
  chain with Poisson photons, binomial or Poisson acids from the acid yield
  per photon, discrete quencher and protecting groups on a top-down grid
  (any wavelength and photon energy), and measures LER, LWR, edge PSDs
  (model fit and random edges), local CDU and missing or merged contacts;
  `litho.flare` gives power-law flare PSFs or ones from an ABC roughness PSD
  (TIS of lens surfaces and mirrors), the flare level from the pattern
  density and a die map; `litho.focus_blur` averages images over laser
  bandwidth times axial colour (`litho.lens.axial_colour()`) and stage MSD
  (notebook 832, litho stochastics, flare and focus blur), with a secondary electron blur for EUV resists (`electron_blur`); `litho.euv` holds 13.5 nm optical constants, Mo/Si multilayer mirrors (reflectance, bandwidth, effective depth, graded coatings and Jones pupils), reflective masks at a chief ray angle through the reflected orders of `litho.rcwa` (shadowing, mask 3D phase, pattern shift), anamorphic and obscured pupils, a Schwarzschild mirror objective (notebooks 840, EUV multilayers and reflective masks, to 842, EUV stochastics and flare) and a six-mirror NA 0.33 ring field projector designed from the y-ybar diagram (`six_mirror_projector()`, notebook 843, six-mirror EUV projector); `litho.proximity` prints without a lens, as a mask aligner does: the mask's field propagated over the gap with the exact angular spectrum, incoherent sums over filter plate sources (disk, ring, cross, Maltese cross), Talbot lengths and displacement Talbot exposures (notebook 850, proximity and Talbot lithography), and mask correction for one gap or a range of gaps with binary, alternating or phase-only pixels, plus Gerchberg-Saxton Fresnel hologram masks (notebook 851, mask correction for proximity printing); `litho.hopkins` computes transmission cross
  coefficients (TCC) and their SOCS decomposition, equal to Abbe's method
  for thin masks and fast for many masks with the same optics; swing
  curves and BARC optimization (`litho.wafer`, absorbed energy exact
  against `thin_films`) and `litho.resist`, a chemically amplified resist
  in an x-z cross section (exposure, PEB with acid diffusion, quencher and
  amplification, Mack development with a fast marching front; profile, CD
  at top/middle/bottom, sidewall angle, top loss, dose to size, E0);
  `litho.resist3d`: the same resist chain in 3D for contact holes and
  pillars (diffusion in x, y and z, the development front in 3D, hole
  outlines through the resist, equivalent diameter, CDs in x and y,
  whether a hole clears; notebook 807, 3D resist profiles for contacts);
  `litho.rcwa`: rigorous mask diffraction of 1D layouts by RCWA (Li's
  factorization, conical incidence, enhanced transmittance matrices; exact
  against `thin_films`, energy conserving), `RigorousMask` for Abbe and
  Hopkins imaging and a calibration of the boundary layer model;
  `litho.rcwa2d`: RCWA of crossed gratings of rectangles with Li's
  factorization for crossed gratings (exact against the 1D RCWA in its 1D
  limit, against the FDTD for contacts), used by `RigorousMask` for 2D
  layouts (notebook 813, 2D RCWA for contacts); `litho.multilevel`: masks
  with more than two levels (`LevelLayout`, alternating PSMs with an etched
  shifter, tri-tone masks, undercut), one material description
  (`LevelStack`) as Kirchhoff film model or rigorously in 1D and 2D
  (notebook 814, multi-level masks); `litho.quasi_rigorous`:
  `QuasiRigorousMask`, Kirchhoff plus a library of rigorous edge spectra
  (edge domain decomposition, our best guess at quasi-rigorous models such
  as HyperLith's QuasiRig; notebook 815, quasi-rigorous mask model);
  `litho.topography`: exposure over wafer topography (steps, sloped
  walls, patterns under a planarizing resist or BARC) with the 2D RCWA on
  the wafer side, the field inside the resist for every source point,
  reflective notching and the swing over topography (notebook 808, wafer
  topography);
  `litho.mask_making`: mask making effects, the proximity blur of the
  e-beam writer (double Gaussian, backscatter by pattern density, PEC) as a
  made layout with shrunk small features and rounded corners
  (`EBeamWriter`), geometric corner rounding, mask CD error maps over the
  field (`MaskCDErrorMap`) and their way to the wafer through the MEEF
  (notebook 816, mask making effects);
  `litho.multipatterning`: double exposure, LELE with overlay, SADP and
  SAQP spacer flows on 1D line patterns, with CDs, the space classes and
  the pitch walk (notebook 806, double patterning and pitch walk);
  `litho.FDTDMask`: rigorous mask diffraction of any 1D or 2D layout
  (contact holes, line ends) with the 3D FDTD, the same interface as
  `RigorousMask`, checked against RCWA for lines (orders, images, CD);
  `litho.jones_pupil`: polarization of the lens as Jones pupils in the
  representations of the literature (Pauli-Zernike, polar decomposition,
  retardance and diattenuation in orientation Zernike polynomials) with
  fits, used by `Projector(jones_pupil=...)` in Abbe and Hopkins imaging,
  and a polarization ray trace of coated or uncoated lenses with optional
  CaF2 elements and their intrinsic birefringence
  (`litho.lens.lens_jones_pupil` on top of `raytrace.System.trace_polarization`,
  `materials.CubicCrystal`);
  `litho.source_opt`: source optimization of a pixelated source with
  symmetry, pupil fill and common dose constraints, maximizing the worst
  NILS over clips and foci by linear programming on the Abbe responses;
  `litho.opc`: optical proximity correction of Manhattan polygons
  (`MaskLayout.from_polygons`, exact unions of rectangles): bias tables
  through pitch, SRAF rules with a printability check, fragmentation, edge
  placement errors and model-based OPC with a regularized Jacobian update
  (Abbe, Hopkins or SOCS imaging); `litho.pvband`: PV bands of the
  corrected mask over focus, dose and mask bias, hotspot checks (pinch,
  bridge, missing and extra features by distance transforms on a periodic
  raster) and a loop of OPC, PV check and local retargeting; `litho.ilt`:
  inverse lithography, pixelated masks optimized by gradients through the
  SOCS kernels with a sigmoid resist, through focus and dose, with a
  minimum feature size (blur, projection and the robust formulation),
  total variation and grey level penalties, a mask rule check, and joint
  source and mask optimization;
  `litho.illuminator`: a ray traced KrF
  illuminator for the Caldwell lens (zoom-axicon of US 5,675,401 adapted
  to fused silica, diffuser, glass rod, REMA objective of US 5,982,558):
  sigma 0.32 to 0.83 and annular settings, pupil fill per field point as
  an `Illumination`, field uniformity, telecentricity against the lens
- `polarization`: TE/TM bases, Stokes to Jones decomposition, DOP and IPS
- `imaging`: scalar imaging, tested: coherent imaging through a circular
  pupil, PSF with pupil masks (obscuration, apodization) and phases (also
  zoomed onto any output window via the chirp-z transform), OTF and
  MTF, Strehl ratio and Maréchal approximations
- `fourier_optics`: new, tested: the lens as a Fourier transformer
  (`lens_fourier_transform()`, checked against angular spectrum
  propagation through a thin lens), the 4f system with a Fourier plane
  filter (`four_f()`), low and high pass, Zernike phase dot, knife edge,
  spiral phase, and the matched and phase-only filters of the optical
  correlator (notebook 301, 4f systems and spatial filtering)
- `microscopy`: microscope imaging, tested: partially coherent bright
  field images of thin objects after Abbe, with Köhler illumination sampled
  on the frequency grid (disk, annulus, oblique or any source points,
  `source_points()`), pupils with exact defocus, aberrations and masks
  (`pupil()`), weak object amplitude and phase transfer functions
  (`weak_object_transfer()`) and the grating cutoff λ/(NA + NA_c); Zernike
  phase rings (`phase_ring()`) and the Nomarski DIC effective object with
  shear and bias (`dic_object()`); scalar 3D amplitude PSFs from the pupil
  (uniform or aplanatic, `psf_3d()`), fluorescence confocal PSFs for any
  pinhole (`confocal_psf()`, Airy units), the thin plane response of
  optical sectioning and the reflection mirror response; Fourier
  ptychography: LED array illumination, the low resolution forward model
  and the reconstruction by alternating projections with embedded pupil
  recovery (quasi-Newton or EPRY step), pupil overlap in k-space
- `tweezers`: new, tested: optical forces on a dielectric sphere in a
  focused beam (optical tweezers), as trapping efficiencies Q = Fc/(n P);
  Ashkin's closed form ray efficiencies (checked against an explicit trace
  of the internal reflections) and the ray optics force of a fan of rays
  from an aplanatic pupil with s/p splitting per ray; the Richards-Wolf
  focus as a plane wave quadrature (E, H, gradients, beam power); the exact
  force on a sphere of any size (`MieTrap`: every plane wave scattered by
  Mie theory, the force from the momentum lost in the far field, with an
  optional numba kernel); the dipole force with the radiatively corrected
  polarizability, the plane wave radiation pressure efficiency; equilibrium,
  stiffness, overdamped Brownian motion and the Lorentzian power spectrum;
  checked against the dipole force (deviation ∝ (ka)²), Mie radiation
  pressure, the Poynting flux of the focus and ray optics for large beads
  (notebook 316, optical tweezers)
- `superresolution`: new, tested: super-resolution fluorescence microscopy;
  SIM patterns and raw images, band separation from the pattern phases
  (`sim_bands()`), band shifts by any wave vector, the generalized Wiener
  reconstruction and the OTF support for several angles; vectorial vortex
  foci with any polarization (`vortex_focus()`, the true zero needs spin
  parallel to the orbital angular momentum), the effective STED PSF and the
  square root law; pixelated Gaussian spots, centroid, least squares and
  Poisson maximum likelihood localization, Mortensen's precision formulas
  (notebook 314, super-resolution microscopy)
- `abcd`: ABCD (ray transfer) matrices, tested: thin and thick lenses,
  spherical interfaces, tilted mirrors (tangential/sagittal), GRIN media;
  `OpticalSystem` builds systems element by element and traces rays and
  Gaussian beams (beam radius, wavefront radius, Gouy phase) anywhere, also
  inside elements; cardinal points and images; complex beam parameter q and
  the ABCD law (also in media), mode matching efficiency; resonator
  stability, eigenmodes and round trip Gouy phase; `collins()` propagates any
  field through an ABCD system (Collins integral, separate x and y matrices
  for astigmatic systems); general astigmatism with 4x4 matrices: rotated
  elements and cylindrical lenses, symplectic check, the complex beam
  matrix Q of Arnaud and Kogelnik with its ABCD law, intensity and phase
  ellipses of twisted Gaussian beams, and `collins_4x4()` for any field
  through a 4x4 system (checked against the Q law and element by element
  propagation; notebook 111, ABCD matrices, sections 11 and 12)
- `stops`: new, tested: stops, pupils and vignetting of paraxial
  systems of thin lenses and apertures: the aperture stop, entrance and
  exit pupils (also telecentric), the chief ray, the apertures projected
  into the pupil, the vignetting factor (circle overlap, checked by
  tracing rays) and the field limits (notebook 401, stops, pupils and
  vignetting)
- `slab_waveguides`: new, tested: planar waveguides. Guided modes of the
  asymmetric slab from the transverse resonance (TE and TM), Kogelnik's
  normalized b-V curves and cutoffs, mode fields, confinement factor and
  effective thickness, multilayer slabs by the transfer matrix (slot
  waveguide), the directional coupler from supermodes and from coupled
  mode theory, and the effective index method for rib waveguides checked
  against a 2D finite-difference solver (notebook 720, slab waveguides)
- `mie`: new, tested: scattering by a sphere. Efficiencies for
  extinction, scattering, absorption and backscattering, the asymmetry
  parameter, electric and magnetic multipole contributions, the Rayleigh
  limit and anomalous diffraction, phase function and degree of
  polarization, Henyey-Greenstein, and the Fröhlich condition of small
  metal spheres (notebook 234, Mie scattering)
- `microscope_optics`: new, tested: the light microscope to first order.
  Magnifier and compound magnification, infinity-corrected objectives and
  tube lenses, back aperture, exit pupil and field of view, resolution
  criteria, depth of field, useful magnification, Nyquist sampling with a
  camera, image brightness, and a paraxial layout for `stops` (notebook
  405, the microscope to first order)
- `achromats`: new, tested: the cemented achromat by hand. Power split
  of a thin achromat, curvatures from the shape factor, third-order
  spherical aberration and coma of the thin doublet as functions of the
  bending (checked against `raytrace`), the aplanatic shapes and a table
  of glass pairs with their secondary spectrum (notebook 430, designing an
  achromat by hand)
- `unwrap`: 2D phase unwrapping, tested: least squares unwrapping with a
  DCT Poisson solver (Ghiglia-Romero), weighted least squares with
  modulation or amplitude weights and masks (conjugate gradients
  preconditioned by the DCT solver), quality guided unwrapping by
  reliability sorting (Herráez), unwrapping with a reference estimate
  (e.g. a TIE phase) and two-wavelength (synthetic wavelength) unwrapping,
  residue maps, `wrap()` and a 1D helper
- `interferometry`: fringe analysis, tested: simulated interferograms
  (Zernike test wavefronts, tilt carrier, visibility, camera noise via
  `processing.CameraNoiser`, miscalibrated phase shifters); phase-shifting
  algorithms (N-step least squares for arbitrary known shifts, 4-step,
  Carré with unknown step, Hariharan's 5-step), each returning the wrapped
  phase and the modulation; Takeda's Fourier-transform method for single
  interferograms with a carrier (sideband window, automatic carrier search,
  masks, apodization, overlap warning); phase error vs. shifter
  miscalibration; wavelength-shifting Fourier transform phase shifting for
  cavities of several surfaces (`multi_surface_frames()`,
  `cavity_spectrum()`, `ftpsi()`, `ftpsi_window()`), checked by separating
  front, back and thickness of a plate to 0.01 nm and by its failure when
  two pairs overlap (notebook 551, plane-parallel plates)
- `coherence`: new, tested: spatial and temporal coherence and intensity
  interferometry; the van Cittert-Zernike theorem for any incoherent source
  (chirp-z transform of its intensity), the degree of coherence of uniform
  and linearly limb darkened stellar disks and of binaries, random
  realizations of incoherent sources; gamma(tau) of a sampled spectrum
  (Wiener-Khinchin), line shapes and coherence times of Gaussian,
  Lorentzian and rectangular lines; fringe visibility and phase by least
  squares; chaotic light with a given line shape, pairs with a given degree
  of coherence, g1, g2 and normalized intensity correlations (Hanbury Brown
  and Twiss); checked against 2J1(v)/v, the limb darkening formula, the
  Siegert relation and random-phase sources propagated with
  `fresnel_scaled()` (notebook 121, coherence and stellar interferometry)
- `two_beam`: new, tested: two-beam interference: fringe period and
  visibility, Young's fringes with the visibility of an extended source,
  Michelson rings, Newton's rings and the statistics of random-phasor
  speckle (notebook 120, two-beam interference)
- `oct`: new, tested: optical coherence tomography; spectral interferograms
  of a Michelson interferometer with DC, autocorrelation and cross terms, a
  spectrometer model (pixel averaging and Gaussian resolution), A-scans by
  FFT with the depth axis and z_max = pi/(2 delta k), time-domain signals
  for a scanned reference and their Hilbert demodulation, r_S(k) of layer
  stacks via `thin_films` (dispersive, absorbing) and the single
  reflection amplitudes, full range interferograms from a quarter wave
  reference step, round trip dispersion phases, Taylor coefficients,
  numerical compensation and its optimization by A-scan sharpness; checked
  against the axial resolution 2 ln2/pi lambda^2/Delta lambda, the
  sensitivity roll-off, the dispersion broadening of a Gaussian spectrum
  and the SD/TD SNR ratio (notebook 505, OCT)
- `holography`: digital holography, tested: off-axis and in-line holograms
  (tilted reference, phase shifts; camera noise via `processing.CameraNoiser`),
  sampling condition for the reference angle; reconstruction by sideband
  filtering (circular, Tukey, Hann, Gaussian windows, automatic carrier
  search), phase-shifting holography (via `interferometry.psi_n_step()`) and
  Gabor holography with iterative twin image suppression; zero order
  suppression; numerical refocusing (angular spectrum or Fresnel, padded);
  autofocus (amplitude variance, Tamura coefficient, gradient, Laplacian);
  quantitative phase with background compensation, tilt removal and
  unwrapping (`unwrap`)
- `raywave`: conversion between ray ensembles and wave fields, tested:
  ray field summation from a structured ray grid (ray tubes with the
  amplitude from the ray density, overlapping sheets added with their Gouy
  (Maslov) phases), Gaussian beamlets launched from rays or from sampled
  fields (also from an `analytic_phase.QuadraticPhaseField`) and propagated
  in closed form through foci and caustics, or traced through the surfaces
  of a `raytrace.System` (base ray and parabasal rays, complex ABCD law,
  Gouy phase on the continuous branch), rays along the local phase
  gradient (traceable with `raytrace.System.trace()`), rays from local
  spectra (sampled Husimi function) and the Wigner function of a 1D field;
  structured rays from fields for the round trip through ray-traced optics
- `billiard`: new, tested: ray dynamics in convex 2D billiards bounded by
  an `fdtd.PolarShape` (limaçon, `fdtd.Stadium`, circle); the bounce map
  in Birkhoff coordinates (area preserving and time reversible to 10⁻⁷ and
  10⁻¹⁰), Poincaré surfaces of section, the open dielectric billiard with
  Fresnel losses (steady probability distribution, escape directions and
  the ray far field) and boundary Husimi functions of a wave from its
  values and normal derivatives (Hentschel, Schomerus and Schubert),
  checked against analytic whispering gallery waves (notebook 232, Husimi functions and ray chaos)
- `grin`: new, tested: ray tracing through gradient-index media (the ray
  equation in the parameter dt = ds/n, Runge-Kutta-Nyström after Sharma,
  Kumar and Ghatak, with the optical path and exact end points on a stop
  surface); media with closed form rays: Luneburg lens, Maxwell's
  fish-eye, parabolic and hyperbolic secant rods, an exponential layer
  (mirage), or any index function with a numerical gradient; checked
  against all closed forms (notebook 409, GRIN optics)
- `cloak`: new, tested: carpet cloaks from quasi-conformal maps (Li and
  Pendry): the map above a bump on a mirror from two Laplace solves on a
  boundary-fitted grid with sliding, mirror-sliding or fixed boundaries,
  the isotropic index n² = det K and the dropped anisotropy, first-order
  theory of the index, the index as an FDFD permittivity and a `grin`
  medium with rays reflected on the bump and refracted at the cloak's
  edge; a line of FDFD sources that launches a Gaussian beam with the
  grid's dispersion, and angular spectra (notebook 233, carpet cloak)
- `illumination`: new, tested: illumination optics with Monte Carlo rays;
  Lambertian sources on disks and rectangles (`LambertianSource`, rays for
  `raytrace.System.trace()`, the Sun with its angular radius), canonical
  phase space coordinates (x, y, nL, nM), the skew invariant, the ray map of
  a `raytrace.System` and its Jacobian with a symplecticity check; étendue
  of Lambertian sources, the concentration limit n²/sin²α, the coupling
  bound and the stagnation temperature under concentrated sunlight; étendue
  from rays (occupied phase space volume and the participation étendue
  P²/∫L², unbiased against Monte Carlo noise); refraction at a plane, thin
  diffusers and straight light pipes traced by unfolding (TIR or mirror
  walls); checked against 2w·NA, 4π√det Σ, det J = 1 for a real lens and
  cos⁴θ′ for the paraxial ideal lens, and the brightness bound
  NA′²/sin²α of a stigmatic lens (notebook 603, étendue); compound parabolic
  concentrators (edge-ray design, hollow or dielectric with TIR walls, 2D
  trough or 3D, truncated) traced through their wall reflections, with a
  compiled kernel if numba is installed; checked against the ideal 2D step,
  the exit étendue under Lambertian input and the 1/n² bound for a
  dielectric CPC that exits into air (notebook 604, nonimaging concentrators); backward ray tracing
  through the reversed system (`reverse_system()`, `backward_trace()`,
  `backward_irradiance()`), checked against forward Monte Carlo and
  π sin²θ behind a stop (notebook 605, Köhler and critical illumination); ideal thin lenses and lenslet
  arrays for rays (`thin_lens()`, `lenslet_array()`) and the scalar wave
  field of a fly's eye homogenizer (`fly_eye_field_1d()`), checked against
  the flat top p F/f, its independence of the input tilt and the
  interference period λF/p (notebook 606, homogenizers); LED emitters with the pattern
  cos^m θ (also from quasi-random samples), irradiance maps and far-field
  intensity profiles from rays, the irradiance of a point source on a
  plane and of a Lambertian disk on its axis, and a paraboloidal
  reflector; checked against cos^m θ, E = I_0 cos^(m+3) θ/h², the
  photometric distance and the brightness bound I = L A of an LED
  collimator (notebook 608, LED optics)
- `speckle`: new, tested: speckle statistics and speckle reduction; rough
  surfaces with Gaussian heights and correlation, coherent images through
  a circular pupil, random diffuser illumination of a given NA; contrast,
  the gamma densities of summed patterns and the intensity autocorrelation
  1 + |2J1(v)/v|²; the contrast of correlated sums from the eigenvalues of
  the correlation matrix, polarization diversity √((1 + P²)/2), the
  wavelength decorrelation exp(−(Δk σ_L)²) and the contrast for a Gaussian
  or sampled spectrum, the limit of angle diversity from the mutual
  intensity of the illumination (0.678 NA_obs/NA_ill for large ratios) and
  C² = C∞² + (1 + C∞²)/M for M diffuser positions; checked against wave
  optics simulations (notebook 607, speckle reduction)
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
- `bsdf`: new, tested: scatter distributions in direction cosine space;
  Lambertian, Gaussian and ABg (Harvey) BSDFs and their mixtures, total
  integrated scatter against the incidence angle, sampling and pdfs;
  checked against numerical integration
  (notebook 440, non-sequential ray tracing)
- `polishing`: new, tested: surface errors of grinding and polishing as
  maps for the ray tracer: the ripple of a Gaussian tool on raster and
  spiral paths (Poisson sum, checked against the direct sum of the tracks),
  turned-down edges, Gaussian random surfaces with an isotropic PSD (power
  laws), the radial PSD and band limited RMS of a map, Zernike removal, the
  specular fraction (1 - TIS) of rough surfaces in reflection and
  transmission and pixelated dig and scratch maps (notebook 414,
  polishing errors); the maps go into `raytrace.MapSurface` (gridded sag departure on
  any base surface, spline normals, covered by the differential ray trace)
  and ``energy_map`` (gridded transmittance or reflectance of any surface,
  pupil apodization of the PSF and part of the polarization ray trace)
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
- `radiometry`: new, tested: radiometry and photometry; black bodies in
  absolute units (`planck_radiance()`, Stefan–Boltzmann, Wien), the
  spectral luminous efficiencies V(λ) and V'(λ) as analytic fits (the CIE
  tables are referenced, not shipped), luminous flux and the luminous
  efficacy of spectra and black bodies, photon fluxes, solid angles, view
  factors between Lambertian surfaces, the integrating sphere (the sphere
  multiplier and a Monte Carlo trace through the bounces), the camera
  equation with the working F-number, exposure values, reflected light
  metering and photons per pixel; checked against Stefan–Boltzmann, the
  CIE tables, the solar constant, reciprocity and Monte Carlo (notebooks
  600 (radiometry and photometry) and 602 (radiometry of images))
- `photography`: new, tested: camera lens optics, the out-of-focus image
  (bokeh); a 50 mm f/1.8 double Gauss with clear apertures that vignette
  (`double_gauss()`), focusing to the smallest spot (`focus()`), blur
  diameters from the thin lens formula and from the pupils (exact in
  first order), rays from a point through the whole aperture with the
  vignetting of all apertures and an optional apodizer, binned into images
  (`point_footprint()`, `splat()`, `relative_illumination()`), the
  paraxial vignetting circles and the cat's eye, the geometric irradiance
  of a blur with defocus and spherical aberration and the same from the
  FFT of the pupil, a rippled surface for the ray trace (onion rings) with
  the ring contrast from rays and from the Talbot effect, Gaussian
  apodizers and the T-number; checked against the paraxial trace, ray
  histograms, wave optics and the Airy pattern (notebook 611, bokeh); sunstars:
  iris openings with straight or rounded blades (`iris()`, area from the
  F-number), the exact Fourier transform of a polygon as a sum over its
  edges (`polygon_transform()`), the far field of the antialiased opening
  by FFT (`iris_psf()`), the spike laws (2n spikes for odd n, n for even
  n; (L/kA)² along a spike; the crossover 2πρ/L² of rounded blades and
  their fans; power outside k, P/(πAk), for any shape) and colour images
  of the Sun through an iris on a sensor (`sunstar()`); checked against
  the exact transform, the Airy pattern and the edge theory (notebook 612, sunstars);
  flare and ghosts: every double reflection path of a lens unfolded into
  a `raytrace.System` (`ghost_system()`) and traced with the polarization
  ray trace and the thin film coatings of its surfaces (`trace_flare()`,
  `ghost_footprint()` with adaptive sampling, a polygonal iris and the
  Sun's disk), uncoated, MgF2 and multilayer antireflection designs
  (`ar_coatings()`), the paraxial ghost analysis (`ghost_analysis()`) and
  spectral ghost images (`ghost_spectra()`); checked against the product
  of the Fresnel factors, the paraxial ghost irradiance and the full
  polarization trace (notebook 613, flare and ghosts); depth of field and tilted lenses:
  thin lens depth of field limits and the hyperfocal distance
  (`dof_limits()`), the wave optical MTF of defocus (`defocus_mtf()`) and
  the optimum F-number, a tilted thin lens with the hinge and Scheimpflug
  rules (`plane_of_focus()`, `tilted_blur()`), and a real lens tilted with
  coordinate breaks (`tilt_lens()`, `trace_point()`); checked against the
  traced double Gauss, the diffraction and geometric MTFs and Merklinger's
  depth of field wedge (notebook 614, depth of field and tilt-shift); a 28 mm f/2.8 retrofocus lens
  (`retrofocus()`), the real chief ray mapping (`chief_ray_mapping()`)
  and the relative illumination with the image side area factor
  (`relative_illumination(image_side=True)`), checked against cos⁴ for an
  ideal lens (notebook 602, radiometry of images)
- `sensor`: new, tested: image sensors; the pixel aperture MTF and the
  sampling of the image (`sensor_image()`: lens diffraction, an optical
  low pass filter and the pixel aperture on a fine grid), the slanted edge
  MTF of ISO 12233 (`slanted_edge_mtf()`), the Bayer mosaic with bilinear
  and Malvar–He–Cutler demosaicing and its chrominance carriers, the zone
  plate, the walk-off of the extraordinary ray in a uniaxial crystal
  (closed form and from the dielectric tensor), birefringent low pass
  filters of plates and wave plates as displaced Jones vectors
  (`olpf_spots()`, `olpf_otf()`), and a ray trace of a pixel with a
  microlens against the chief ray angle with microlens shift
  (`trace_pixel()`); checked against sinc and diffraction MTFs, the
  folding of frequencies, the carrier positions, the tensor walk-off and
  the paraxial pupil image (notebook 610, the sensor)
- `restoration`: new, tested: image restoration with measured or computed
  PSFs; model R, G, B sensitivities (`cfa_sensitivity()`), pixel
  integrated PSFs of a traced lens at sensor points with the lateral
  colour as a shift (`psf_samples()`, `field_for_image_point()`) and
  their channel sums (`channel_psfs()`); space variant blur as a sum of
  convolutions of weighted images, with interpolated or low rank
  (eigen-PSF) kernels, forward and adjoint, and an unknown margin
  (`SpaceVariantBlur`); Wiener filtering, blending of per node
  restorations, Richardson–Lucy with background and mask, TV
  deconvolution with the cross-channel prior by a Condat–Vu primal-dual
  solver, an unrolled half-quadratic splitting with a Haar denoiser, dead
  leaves and Siemens star scenes; checked against direct convolution,
  adjoint identities, noiseless inversion and an ideal lens
  (notebook 307, image restoration and PSF deconvolution)
- `lens_correction`: new, tested: distortion, lateral colour and lens
  shading of a traced camera lens and their correction; chief ray image
  heights against f tan θ per wavelength and per colour channel
  (`radial_mapping()`, `channel_heights()`), the Brown–Conrady radial
  model and its fit (`fit_brown_radial()`), inverse warp maps and spline
  resampling (`warp_coordinates()`, `remap()`); chief ray angles, the
  pixel acceptance with microlens shift, the angle shift of an IR cut
  interference filter over the cone of light and the channel shading
  that results (`chief_ray_angles()`, `pixel_efficiency()`,
  `ir_cut_transmission()`, `channel_shading()`), radial maps and ISP gain
  tables with bilinear interpolation (`gain_table()`,
  `apply_gain_table()`); checked against an ideal lens (rectilinear,
  cos⁴), a known radial distortion and the filter edge formula
  (notebook 615, distortion, lateral colour and lens shading correction)
- `lightfield`: new, tested: the light field (plenoptic) camera; a thin
  main lens, a microlens array in its image plane and a sensor matched to
  the grid of microlens images (`plenoptic_camera()`, `pixel_pitch()`), raw
  images of scenes of textured planes sampled with rays (`render_raw()`),
  sub-aperture views and flat fielding (`subaperture_views()`), the
  disparity between views against distance (`disparity()`,
  `depth_from_disparity()`), shift-and-add refocusing with Fourier shifts
  (`refocus()`), sub-pixel image registration (`view_shift()`), disparity
  maps by photo consistency (`disparity_map()`), the geometric MTF of a
  refocused image (`refocused_mtf()`) and the exit pupil images of a real
  lens behind the microlenses (`microlens_images()`); checked against the
  disk overlap, the disparity of rendered planes, slanted edge MTFs, the
  depth of field of f/(nN) and the paraxial exit pupil (notebook 616, light field camera)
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
- `lens_mounts`: new, tested: low-stress mounts as elastic pads around a
  finite element model of the lens (three bipods, blade ring, athermal
  silicone ring, seats with soft springs, clamped ring), loads by weight,
  temperature, uneven seats and the distorted cell ring under actuator
  forces, stress birefringence, eigenmodes and their energy, softest mount for
  a minimum eigenfrequency, half-sine shocks, a local model of the glass
  below a glued pad, expansion of metal pads (shear lag), the lens on its
  cell and actuators, mesh drawings, schematic CAD models (checked for
  equilibrium, against the ring under diametral load, the disk under line
  load, the free plate modes and the shock spectrum of a half-sine; notebook 419, lens mounts and manipulators)
- `manipulators`: new, tested: small rigid body motions of lens elements
  from actuator strokes (`StrutMechanism`: tripod, lateral stage, hexapod,
  bipods), parasitic motion of leaf spring guides, Fringe Zernikes per
  element motion over the field, Alvarez and rotating astigmatic plates,
  elastic deformation of an element with tetrahedral finite elements
  (scikit-fem, checked against plate theory for the saddle and the sag
  under its own weight), eigenmodes, steady heat conduction, thermal stress and
  the index change, put into the ray trace, a greedy choice of
  manipulators by cost, and schematic CAD mounts
  (notebook 419, lens mounts and manipulators)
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
- `specs`: new, tested: lens specifications, `Requirement` objects (a
  `merit.Quantity` between limits) in a `LensSpec`, checked with margins and
  pass/fail, turned into constraints, penalty operands and a
  `DampedLeastSquares` that meets the spec; the quantities `spot_rms()`,
  `rms_wavefront()` and `mtf()` (checked against the diffraction limited
  MTF of an ideal lens) (notebook 416, athermal lens design)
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
- `beam_quality`: beam widths, azimuth and M² after ISO 11146 (second
  moments, iterated integration window, caustic fit), tested; all ten
  second moments of a field (ISO 11146-2, general astigmatic beams), the
  effective and intrinsic M², the intrinsic astigmatism and the twist
  (orbital angular momentum), checked against HG and LG modes and the 4x4
  ABCD law (notebook 112, beam quality, section 4)
- `ince`: new, tested: Ince-Gaussian beams (Bandres and Gutiérrez-Vega
  2004); Ince polynomials as a finite Fourier eigenproblem, elliptic
  coordinates, even, odd and helical IG modes normalized to unit power, their
  exact HG and LG coefficients by Gauss-Hermite quadrature; checked against
  the Ince equation, orthonormality, the LG and HG limits, Fresnel
  propagation and the ABCD law (notebook 114, Ince-Gaussian beams)
- `modes`: mode analysis and fibres, tested: decomposition of any field into
  Hermite-Gaussian or Laguerre-Gaussian modes (given or fitted waist,
  curvature and centre; power fractions, reconstruction error, propagation
  of the expansion), M² from the mode content (exact second moments of
  coherent superpositions); LP modes of weakly guiding step-index fibres
  (characteristic equation, cutoffs, b(V), n_eff, mode fields, Marcuse's
  Gaussian approximation); coupling efficiency of any field into any mode
  (generalizes `abcd.coupling_efficiency()`), sweeps over offset, tilt and
  defocus, power per fibre mode
- `vortices`: new, tested: optical vortices and orbital angular momentum of
  scalar beams; spiral phase plates (continuous, multilevel, fractional
  charge) and their height profiles, fork gratings (binary and sinusoidal
  amplitude, blazed and binary phase); the topological charge on a circle,
  all phase singularities of a sampled field with their signs, the spiral
  (OAM) spectrum about any axis, the mean OAM per photon and the orbital
  current density; checked against LG modes, the sinc² spectrum of
  multilevel plates, the spectrum of fractional plates, the analytic
  splitting of a charge-3 vortex and the order efficiencies of gratings
  (notebook 116, optical vortices)
- `ultrafast`: new, tested: ultrashort pulses through glass, lenses,
  prisms and gratings; group index, GVD and TOD of any dispersion formula
  (fused silica and CaF2 after Malitson), the exact spectral phase of a
  slab, Gaussian pulse broadening and the best input duration, pulse
  synthesis on free time grids; Bor's pulse-front delay from the chromatic
  power derivative and phase delay, group delay and GDD summed along rays
  of a `raytrace.System`, the focal field spectrum of a traced lens (sums of
  monochromatic focuses in time) and Bor and Horváth's axial box model;
  pulse-front tilt from angular dispersion (prisms and gratings in closed
  form, group delays of rays through a prism, x-t synthesis of a dispersed
  beam); exact focused Gaussian beamlets and the axial pulse of
  simultaneous spatial and temporal focusing (notebook 117, ultrashort pulses)
- `fibres`: new, tested: optical fibres in practical units (µm, km, ps,
  ps/(nm km)); radial index profiles (step, graded with any exponent,
  triangular, W, GeO₂-doped silica after Fleming and a G.652 standard fibre
  model `smf28()`), the NA, V number and acceptance angle; ray classes
  (bound, tunnelling, refracting), meridional and skew rays in a step core,
  graded cores as `grin.IndexField` for `grin.trace()`; a radial finite
  volume scalar mode solver (LP modes of any profile, checked against the
  characteristic equation and the parabolic analytic modes), exact vector
  modes of the step fibre, Petermann II mode field diameter and Marcuse's
  bend loss; effective and group index, dispersion D and slope by finite
  differences, material and waveguide dispersion (Gloge), WKB group delays
  and delay spreads of multimode fibres and the optimal profile exponent
  (Olshansky and Keck), PMD of random birefringent sections; loss spectrum
  of silica (Rayleigh, UV, IR and OH); fibre Bragg gratings by coupled mode
  theory (uniform analytic, piecewise uniform transfer matrices with
  apodization, chirp and phase shifts; checked against `thin_films`), group
  delay and the Bragg shift with strain and temperature (notebooks 721 (light in a fibre) to
  726 (fibre link))
- `fibrecomm`: new, tested: a basic intensity modulated fibre link; PRBS
  patterns, NRZ transmitters with extinction ratio, rise time and transient
  chirp, linear pulse propagation with β₂, β₃ and loss (checked against
  the Gaussian formulas), PIN and APD receivers with shot and thermal noise
  and a Gaussian filter, Q factor, BER and sensitivity (Agrawal), optimum
  APD gain, eye diagrams and openings, power and rise-time budgets and the
  Bellcore dispersion penalty, laser intensity noise (`rin_noise()`, the
  `rin_db_hz` of `detect()`) (notebooks 724 (pulse broadening) to 726 (fibre link));
  nonlinear propagation is in `splitstep`
- `optical_comms`: new, tested: amplified, coherent and WDM links. ASE
  power and the OSNR of a chain of amplified spans (`osnr_db()`, checked
  against the 58 dB rule), Gray coded BPSK to 64QAM constellations with
  bit mapping and minimum distance decisions, BER in white Gaussian noise
  (checked by Monte Carlo through root raised cosine pulses and the
  matched filter), the 90 degree hybrid with balanced detection, digital
  compensation of chromatic dispersion, Wiener laser phase noise and
  Viterbi-Viterbi carrier recovery, the GN model of nonlinear
  interference with the optimum launch power, and the Shannon capacity
  (notebook 728, optical communication systems)
- `splitstep`: new, tested: nonlinear pulse and beam propagation. The
  nonlinear Schrödinger equation by symmetric split-step Fourier
  (`nlse()`), the fourth-order Runge–Kutta interaction picture method
  with adaptive steps for any linear and nonlinear operators and coupled
  fields (`rk4ip()`), the generalized NLSE with self-steepening and the
  Blow–Wood Raman response (`gnlse()`), paraxial Kerr beam propagation in
  1D and 2D with multiphoton absorption and step control by the nonlinear
  phase (`beam_propagate()`); dispersion and nonlinear lengths, soliton
  order, period and fission length, SPM phase and broadening and the
  soliton self-frequency shift; checked against the SPM broadening
  formula, the fundamental and higher-order solitons, the convergence
  orders dz² and dz⁴, Gordon's shift and free Gaussian beams (notebooks
  727 (SPM and solitons in fibres) and 712 (Kerr effect and self-focusing))
- `TIE`: basic transport of intensity solver, partly tested
- `ifta`: basic Gerchberg-Saxton and variants for beam shaping, tested
  (convergence of GS, HIO-HOO and over-compensation on a reachable target,
  phase quantization)
- `wavefront_shaping`: new, tested: focusing through scattering media;
  random phase screens, SLM segments, transmission matrices of any linear
  propagator (segment by segment), phase conjugation for full, phase-only,
  P-level and binary amplitude modulation with the enhancement and its
  theoretical value, Vellekoop's feedback algorithms (stepwise and
  continuous sequential, random partitioning), the phase-stepping TM
  measurement against a reference (canonical or Hadamard basis), a
  weighted Gerchberg-Saxton loop through the TM (built on `ifta`), random
  unitaries and the Marchenko-Pastur law (notebook 535, wavefront shaping)
- `lensless`: new, tested: lensless imaging; the pinhole camera
  (Rayleigh's optimum pinhole, the exact on-axis Fresnel intensity behind a
  hole, geometric and diffraction blur), coded apertures (MURAs of prime
  order 4m + 1 and their decoders, the periodic shadow model, decoding by
  correlation, Fenimore's signal-to-noise ratio against a single hole), and
  the diffuser camera (PSF of a point source behind any mask by wave
  propagation, the focal length of the bumps of a random phase plate, the
  shift and 1 + z/u scaling of the PSF, Wiener deconvolution and ADMM with
  total variation, positivity and a cropped sensor) (notebook 536, lensless imaging)
- `phase_retrieval`: phase retrieval, tested: Fienup's error reduction and
  hybrid input-output with support, reality and positivity constraints,
  shrink-wrap support and the autocorrelation support, error histories,
  removal of the trivial ambiguities (shift, constant phase, twin image);
  pupil phase retrieval from through-focus PSFs (phase diversity) by a
  multi-plane Gerchberg-Saxton iteration (with unwrapping via `unwrap`) or a
  least squares fit of Fringe Zernikes with the analytic Jacobian, with
  paraxial (Z4) or exact (angular spectrum) defocus; near-field (Fresnel)
  coherent diffractive imaging with any pyoptics propagator in place of the
  Fourier transform
- `shack_hartmann`: Shack-Hartmann wavefront sensor, tested: spot images
  (Fraunhofer pattern of each lenslet on its camera window) from a pupil
  phase, e.g. a ray-traced `raytrace.Pupil`, thresholded centroids with
  optional reference image, intensity weighted model slopes, modal
  reconstruction (least squares fit of Fringe Zernike gradients) and zonal
  reconstruction (Southwell); sensitivity and dynamic range of the design
- `shearing`: new, tested: grating lateral shearing interferometry; the
  shear lambda/(p NA), camera frames with all grating orders and the
  coherence of a pinhole or a source grating (scalar or Jones vector
  fields), N-step phase stepping to central differences, modal
  (Zernike differences) and zonal (sparse least squares) reconstruction,
  the transfer function and its lost frequencies, the exact defocus
  wavefront of a grating out of focus (notebook 541, lateral shearing
  interferometry)
- `turbulence`: new, tested: atmospheric turbulence; von Kármán phase
  spectrum, random phase screens (FFT method with subharmonics and cell
  averaged low frequencies), measured and theoretical structure functions,
  Noll's Zernike variances and residuals; Hufnagel-Valley profiles cut into
  layers, r0, isoplanatic angle, coherence time and the Rytov scintillation
  index with aperture averaging; long and short exposure transfer functions,
  seeing with outer scale, Fried's lucky imaging probability; split-step
  propagation through layers and frozen flow screens; checked against the
  Kolmogorov structure function, Noll's table, the 19.12 λ^(-7/6) formula and
  a split-step simulation (notebook 903, twinkling stars and AO)
- `coronagraph`: new, tested: stellar coronagraphs in the four planes
  pupil, focal plane mask, Lyot stop and camera; telescope pupils with
  obscuration and spiders (`telescope_pupil()`), the matrix Fourier
  transform (`mft()`), Sonine and circular prolate apodizers
  (`sonine_apodizer()`, `sonine_psf()`, `prolate_apodizer()`), occulting
  disks by Babinet's principle (`occulter_lyot_field()`,
  `occulter_lyot_analytic()`), vortex masks of any charge with nested,
  smoothly windowed focal grids (`vortex_lyot_field()`,
  `vortex_lyot_analytic()`, `vortex_blocks()`), the `Coronagraph` class
  with contrast normalization, power law aberration screens, deformable
  mirror influence functions and electric field conjugation
  (`efc_jacobian()`, `efc_step()`); checked against the Airy and Sonine
  PSFs, J_0(pi a), the prolate eigenvalue, the analytic vortex fields,
  the tip-tilt leak laws and the Zernike selection rule (notebook 904, coronagraphs)
- `telescopes`: new, tested: reflecting telescopes as `raytrace` systems:
  Newtonian (`newtonian()`), classical Cassegrain and Ritchey–Chrétien
  from primary focal length, system focal length and back focus
  (`two_mirror_telescope()`, `two_mirror_geometry()`, Schwarzschild's
  conics `rc_conics()`, `cassegrain_conic()`), the Schmidt camera with a
  corrector plate refined on the traced wavefront (`schmidt_camera()`,
  `schmidt_plate()`); closed form third order results
  (`mirror_aberrations()`, `two_mirror_aberrations()`,
  `schmidt_chromatic_blur()`), spot diagrams over an obscured pupil
  (`spot()`) and best focus (`best_focus()`); checked against the Seidel
  sums, the coma and astigmatism formulas, the medial image surface and
  the chromatic blur of the plate (notebook 900, telescope zoo)
- `segmented`: new, tested: segmented telescope apertures: hexagonal
  segments in rings (`hex_centres()`, `hexagon_vertices()`,
  `segment_masks()`), antialiased convex polygons and struts
  (`polygon_mask()`, `strut_mask()`), a JWST-like aperture
  (`jwst_like_pupil()`), the closed form Fourier transform of a polygon
  (`polygon_ft()`) and the array factor, pupil fields with segment piston
  and tip-tilt (`segment_field()`) and their far fields by MFT
  (`far_field()`); coarse phasing with a dispersed fringe sensor
  (`dispersed_fringes()` with finite spectral channels, `dfs_piston()`)
  and fine phasing by multi-plane Gerchberg–Saxton phase retrieval from
  defocused images (`diversity_psfs()`, `misell()`, `fit_segments()`);
  checked against the polygon transform, the phasor sum Strehl ratio, the
  random piston halo, sinc(p dsigma) and the unique range 1/(2 dsigma)
  (notebook 901, segmented mirrors)
- `lensing`: new, tested: gravitational lensing: light bending in the weak
  field index n = 1 + R_s/r and in the exact Schwarzschild metric as a
  medium for `grin.trace()` (`weak_field_medium()`,
  `schwarzschild_medium()`), the exact deflection integral
  (`schwarzschild_deflection()`), Schwarzschild and Einstein radii; thin
  lenses (`PointMass`, `SIS`, `ExternalShear`, `Composite`) with the lens
  map, Jacobian and magnification, image finding by Newton iteration
  (`find_images()`), critical curves and caustics, the Fermat potential
  and inverse ray shooting of extended sources (`ray_shoot()`); checked
  against the point mass images and the Paczynski curve, the Witt–Mao
  disk magnification, the SIS images and time delay and the cusps of the
  SIS plus shear caustic (notebook 905, Einstein rings)
- `echelle`: new, tested: echelle spectrographs: the grating equation
  with the off-plane angle, Littrow orders, blaze wavelengths, the free
  spectral range and the scalar blaze function (`Echelle`), grating and
  prism cross-dispersers, positions in the echellogram and its image for
  a spectrum (`order_position()`, `echellogram()`), the staircase
  wavefront of the facets and its far field by FFT
  (`staircase_far_field()`, `order_efficiencies()`), the instrument
  profile of a slit and a diffraction limited beam and the slit limited
  resolving power (`instrument_profile()`, `slit_resolving_power()`),
  and a sunlike spectrum with Fraunhofer lines; checked against
  sinc^2(m - m_B), R = m N, 2 tan(theta_B) f/s, the order lengths
  2 f tan(theta_B)/m and the lambda^2 order spacing of a grating
  cross-disperser (notebook 914, echelle spectrograph)
- `adc`: new, tested: atmospheric refraction and dispersion and the
  atmospheric dispersion corrector: the index of air after Edlén (Birch
  and Downs) with temperature, pressure and humidity (`edlen_index()`),
  refraction in plane layers, the A tan z - B tan^3 z formula, the exact
  integral of a spherical isothermal atmosphere and a ray trace through it
  as a GRIN medium (`refraction_integral()`, `atmosphere_medium()`,
  `trace_refraction()`), the dispersion against the zenith angle
  (`atmospheric_dispersion()`), Amici prisms (thin and exact,
  `AmiciPrism`), two counter-rotating prisms (`adc_dispersion()`,
  `adc_residual()`), the search of a glass catalogue for pairs matched to
  the dispersion of air (`best_glass_pairs()`) and the image of a
  dispersed star (`smeared_star()`); checked against Ciddor's formula,
  the exact refraction integral and the thin prism formula (notebook 902, atmospheric dispersion corrector)
- `arvr`: new, tested: AR/VR and head-up display optics. Waveguide
  combiners in k-space: field angles and transverse wave vectors
  (`field_to_k()`, `k_to_field()`), the vector grating equation
  (`diffract()`), guiding by total internal reflection (`is_guided()`),
  the largest 1D field of view against the index (`max_fov_1d()`) and the
  symmetric period; pupil replication: bounce spacing, out-coupling
  efficiencies for equal copies (`uniform_outcoupling()`), the powers of
  the copies and the eye box efficiency of an eye pupil
  (`eyebox_efficiency()`); layers for `litho.rcwa` of binary, slanted and
  volume gratings (`binary_grating()`, `slanted_grating()`,
  `volume_grating()`); Kogelnik's coupled wave theory of thick
  transmission and reflection gratings (`kogelnik()`, `bragg_angle()`);
  crystal quartz after Ghosh, the exact retardance of an A-plate at any
  angle of incidence (`aplate_retardance()`), Pancharatnam's achromatic
  quarter wave plate and the Jones model of a pancake lens with its
  direct and five-pass ghosts (`pancake_jones()`); the double image of a
  windshield and the wedge that removes it (`windshield_double_image()`,
  `wedge_for_distance()`), a ray traced HUD with a freeform mirror
  (`hud_system()`) and the vergence matrix seen by the eye (`aim_ray()`,
  `vergence()`); checked against RCWA, thin film matrices, tanh² at Bragg
  and the unfolded distance of plane mirrors (notebooks
  920 (AR waveguide combiners), 921 (volume holographic gratings),
  922 (pancake lenses) and 923 (head-up displays))
- `lidar`: new, tested: LiDAR link budgets and scanners. The echo of a
  Lambertian target (`lambertian_return()`), Kim's extinction of haze and
  fog (`extinction_coefficient()`), a model of the direct solar spectrum
  and the background in a receiver (`solar_irradiance()`,
  `background_power()`); APD SNR with excess noise (`apd_snr()`),
  detection probability and Rice's false alarm rate; Coates' first-photon
  histogram of a SPAD and its correction (`coates_histogram()`,
  `coates_correction()`); class 1 eye safety after IEC 60825-1:2014 for
  700 to 1400 and 1500 to 1800 nm (`ael_class1()`, C4, C7, measurement
  apertures, the three pulse train rules in `class1_pulse_energy()`);
  FMCW beat frequencies, range and velocity, a simulated beat with laser
  phase noise and nonlinear chirps (`fmcw_beat_signal()`), the coherent
  fraction and the SNR of a balanced coherent receiver
  (`coherent_snr()`); resolvable spots, an exact XY galvo
  (`galvo_xy()`, the beam behind it `galvo_beam()`), a polygon mirror (`polygon_scan()`), Lissajous paths,
  the array factor of an optical phased array with quantized and noisy
  phases (`opa_array_factor()`), grating emitter angles and an exact
  Risley prism pair (`risley_direction()`); checked against Monte Carlo
  of Rice's rate, first photons and phase noise, the shot noise limit,
  Ruze's formula and first order prism deviations (notebooks
  930 (time-of-flight LiDAR), 931 (FMCW LiDAR) and 932 (beam scanning))
- `structured_light`: new, tested: triangulation and structured light.
  Pinhole cameras and projectors (`Pinhole`, `look_at()`), rays against
  depth map scenes by fixed point iteration or marching with bisection
  (`intersect_depth()`); laser triangulation depth, sensitivity and the
  speckle limit; phase shifted fringe patterns with projector gamma,
  temporal phase unwrapping and triangulation against planes of light
  (`fringe_patterns()`, `temporal_unwrap()`, `triangulate_column()`);
  fan-out gratings by IFTA with quantization and a pixel search
  (`fanout_ifta()`, `order_efficiencies()`), the dots of a VCSEL array
  and grating (`dot_directions()`, `render_dots()`), block matching with
  normalized cross correlation and depth from disparity; checked by exact
  round trips of camera, projector and phase
  (notebook 933, triangulation and structured light)
- `csi`: new, tested: coherence scanning (white-light) interferometry.
  Correlograms of surfaces for any spectrum (`led_spectrum()`,
  `white_led_spectrum()`) and a uniformly filled pupil
  (`correlogram()`, `pupil_quadrature()`, `obliquity_factor()`), with
  the reflectance of layered surfaces from `thin_films`
  (`film_reflectance()`); envelope detection (`envelope()`,
  `envelope_peak()` by centroid or Gaussian fit) and frequency domain
  analysis with coherence and phase heights, the phase gap and the fringe
  order (`fda()`, `fourier_signal()`); correlograms of line profiles with
  scalar imaging for batwings and lateral resolution
  (`profile_scan()`); checked against the obliquity factor, the phase on
  reflection of metals, thick films at the optical thickness and flat
  profiles (notebook 504, coherence scanning interferometry). The errors of
  a real instrument: scans with gain, bow, vibration and jitter
  (`scan_positions()`; `fda()` evaluates monitored scans at the measured
  positions), the depth of groove standards after ISO 5436-1
  (`groove_depth()`), the light a tilted surface returns into the aperture
  (`tilt_return()`) and the fringe contrast within a pixel on a slope
  (`pixel_fringe_contrast()`), and stitching of overlapping maps with a
  piston and tilt per tile (`stitch()`); checked against exact piston and
  tilt recovery, a directly averaged pixel and the slope limit
  (notebook 552, CSI in practice)
- `lci`: new, tested: low-coherence interferometry of lenses, centre
  thicknesses and air gaps along the axis. The reflected field of a lens
  system with Fresnel coefficients, transmissions and fibre coupling
  (`stack_response()`, `surface_amplitudes()`), the envelope against the
  reference delay by FFT (`a_scan()`) and the fringes of a short range
  (`fringes()`, from `oct`), bursts with sub-sample positions
  (`burst_positions()`), thicknesses with the group index (`group_index()`,
  `thicknesses()`, `as_index()` for catalogue glasses), group index and
  thickness of an unknown glass from the shift of a surface behind it
  (`index_and_thickness()`), and the coupling of each reflection back into
  the single-mode fibre for a focused Gaussian probe with the ABCD law
  (`fibre_coupling()`, `focus_for_surface()` for the centre of curvature
  and cat's eye positions); checked against the catalogue group paths, the
  Fresnel amplitudes, a Cauchy group index and full coupling at both focus
  positions (notebook 555, lens thickness and air gaps)
- `chromatic_confocal`: new, tested: chromatic confocal point sensors.
  The focus of a hyperchromatic thin lens against the wavelength
  (`thin_lens_focus()`), the confocal axial response to a mirror and its
  width (`axial_response()`, `axial_fwhm()`), the response to the back
  face of a plate ring by ring with its spherical aberration
  (`plate_response()`), detector spectra of one or several surfaces
  (`detector_spectrum()`), peak wavelengths and the calibration curve
  (`peak_wavelength()`, `calibrate()`), and the apparent thickness of a
  plate for a ray in the pupil (`apparent_depth()`,
  `thickness_from_apparent()`); checked against the FWHM, the paraxial
  apparent depth, the plate response without a plate and a calibration
  round trip (notebook 553, chromatic confocal sensors)
- `glass_testing`: new, tested: tests of glass blanks. The prism at minimum
  deviation with its uncertainty (`minimum_deviation()`,
  `index_from_minimum_deviation()`, `minimum_deviation_uncertainty()`), the
  V-block refractometer (`vblock_angle()`, `index_from_vblock()`), the
  dispersion of a melt (`fit_melt_dispersion()`); the stress of a squeezed
  disk and of a badly annealed blank, its birefringence (`stress_opd()`) and
  a circular polariscope (`polariscope_frames()`, `polariscope_evaluate()`);
  checked against a ray trace of the V-block and the equilibrium of the
  stresses (notebook 550, testing glass blanks)
- `absolute_testing`: new, tested: flats and spheres without a perfect
  reference. Any set of flat pairs and rotations as one linear system
  (`absolute_flats()`) with its null space (`unobservable()`), the
  two-sphere test (`two_sphere_test()`), and stitching of subapertures with
  self-calibration of the reference (`stitch_subapertures()`); checked
  against exact recovery (notebook 509, absolute testing)
- `profilometry`: new, tested: aspheres measured with a scanning probe. The
  path of a ball tip and its correction (`ball_path()`,
  `ball_correction()`), the fit of the position of the part
  (`fit_position()`), spiral scans and spindle errors; checked against
  spheres and rigid motions (notebook 554, asphere profilometry)
- `centring`: new, tested: autocollimator on a rotary table. The images of
  all centres of curvature through the surfaces in front
  (`centre_images()`), the real centres from the measured circles
  (`fit_circle()`, `solve_centres()`), decentre and tilt of the elements;
  checked against an exact ray trace (notebook 556, centring lenses and
  assemblies)
- `mtf_bench`: new, tested: MTF from slit and knife edge scans with the
  corrections of the bench (`mtf_from_lsf()`, `mtf_from_edge()`,
  `slit_mtf()`, `relay_mtf()`), focal length and distortion
  (`focal_length_and_distortion()`), nodal slide and through-focus curves
  (notebook 542, MTF bench)
- `surface_defects`: new, tested: scattering of scratches and digs, dark
  field images and their evaluation (`darkfield_response()`,
  `render_darkfield()`, `detect()`), and the check against ISO 10110-7
  (`iso10110_7()`) (notebook 558, surface defects)
- `uncertainty`: new, tested: uncertainty budgets after the GUM with a Monte
  Carlo check (`Budget`, `Input`), gauge studies (`gauge_rr()`) and the
  risks of accepting parts by measurement (`acceptance_risk()`) (notebook
  559, measurement uncertainty)
- `displacement`: new, tested: displacement interferometers and grating
  encoders. Phase and displacement for any number of passes and the air
  index (`phase_from_displacement()`, `encoder_phase()` and inverses);
  homodyne quadrature signals with offsets, gain and quadrature errors and
  Heydemann's ellipse fit and correction (`quadrature_signals()`,
  `heydemann_fit()`, `heydemann_correct()`); the periodic nonlinearity of
  heterodyne interferometers from polarization leakage
  (`heterodyne_phase()`, `periodic_error()`) and their speed limit
  (`max_velocity()`); the sensitivity of the air index to temperature,
  pressure and humidity from `adc.edlen_index()`
  (`air_index_sensitivity()`) and simulated turbulence along the path
  (`air_path_noise()`, checked against the analytic variance); Abbe and
  cosine errors (notebook 508, displacement interferometry and encoders)
- `overlay`: new, tested: diffraction-based overlay. RCWA stacks of a
  resist grating over a processed grating with films between them and an
  optional sidewall asymmetry of the bottom lines (`dbo_layers()`), the
  efficiencies of the +1 and -1 orders (`first_orders()`) and their
  asymmetry for a shift (`dbo_asymmetry()`); overlay and stack
  sensitivity from two biased pads, linear or sinusoidal
  (`overlay_from_asymmetries()`, `stack_sensitivity()`); checked for the
  symmetry, oddness and periodicity of the asymmetry and against the
  models it inverts (notebook 522, diffraction-based overlay)
- `surface_scatter`: new, tested: scatter of polished surfaces from their
  PSD. The K-correlation (ABC) PSD and its band rms
  (`k_correlation_psd()`, `k_correlation_rms()`), the grating equation
  (`scatter_frequency()`), the Rayleigh-Rice BSDF (`rayleigh_rice_bsdf()`)
  and its TIS over the hemisphere or outside a cone (`tis_from_psd()`),
  the matching `bsdf.ABg` model (`abg_from_k_correlation()`), and the
  scatter of sampled height maps as thin phase screens
  (`kirchhoff_scatter()`, `radial_average()`); checked against
  Davies-Bennett, the orders of a sinusoidal grating and the specular
  decay of random surfaces (notebook 442, surface scatter and BSDF)
- `roughness`: new, tested: roughness measured by different instruments.
  The RMS of an isotropic PSD in a band (`psd_band_rms()`), the profile PSD
  of an isotropic surface, random profiles and profile PSDs of data
  (`psd_profile()`, `random_profile()`, `profile_psd()`), the Gaussian
  filters of ISO 16610 (`gaussian_filter_transmission()`, `iso_filter()`),
  the transfer function of a white light interferometer for small heights
  (`csi_itf()`, checked against `csi.profile_scan()`) and maps through a
  transfer function, camera pixels and noise (`measure_map()`,
  `noise_floor_psd()`), AFM and stylus images as tip dilation
  (`tip_dilation()`, `tip_limit_frequency()`), the inverse Rayleigh-Rice
  formula and TIS (`psd_from_bsdf()`, `rms_from_tis()`, `tis_band()`), PSDs
  of several instruments combined and fitted (`combine_psds()`,
  `fit_k_correlation()`); checked against Parseval, the analytic band RMS
  of the K-correlation PSD, a sphere in a V groove and the forward
  Rayleigh-Rice formula (notebook 514, roughness metrology)
- `lightsheet`: new, tested: light-sheet and two-photon microscopy.
  Waist, thickness and field of view of a Gaussian sheet and its intensity
  (`gaussian_sheet_parameters()`, `gaussian_sheet()`), the profile of a
  sheet scanned from a Gaussian focus or a Bessel beam
  (`scanned_beam_profile()`) and the length of such foci
  (`beam_length()`), the two-photon excitation PSF (`two_photon_psf()`)
  and the ballistic fraction in scattering tissue
  (`ballistic_fraction()`); checked against `microscopy.psf_3d()` and
  `microscopy.plane_response()` (notebook 313, light-sheet and two-photon
  microscopy)
- `halos`: new, tested: ice crystal halos. The index of ice
  (`ice_index()`), minimum deviation of prisms (`min_deviation()`), the
  sundog azimuth and circumzenithal arc elevation of horizontal plates
  (`parhelion_azimuth()`, `circumzenithal_elevation()`), and a Monte Carlo
  ray trace with Fresnel reflection through hexagonal prisms in random,
  plate or column orientation (`HexPrism`, `crystal_rotations()`,
  `trace_crystals()`, `sky_coordinates()`, crystals hit in proportion to
  their projected area); checked against the 22 and 46
  degree halos, the sundog and the arc formulas (notebook 907, ice crystal
  halos)
- `photothermal`: new, tested: photothermal common-path interferometry
  (PCI) for weak absorption. The modulated temperature of a chopped
  Gaussian pump in the bulk (`bulk_temperature()`) and in a slab with
  insulated faces and absorbing surfaces (`slab_temperature()`, exact in
  the transverse Fourier domain), the thin line source
  (`line_source_temperature()`), the complex phase that a crossing probe
  collects along its rays with the depth integral done analytically
  (`probe_phase()`), the on-axis field of the pinhole by a direct Fresnel
  sum or an angular spectrum sum (`on_axis_field()`) and the complex
  lock-in signal (`pinhole_signal()`), the closed form signal of a
  Gaussian bump (`gaussian_bump_signal()`, `optimal_distance()`) and the
  shot noise floor; uniaxial conductivity (`kappa_z`) for z-cut crystals
  and the materials `FUSED_SILICA`, `N_BK7`, `CRYSTAL_QUARTZ`; checked
  against the line source, the heat flux of the
  surfaces, brute force ray integration, the Gaussian bump formula and a
  software lock-in on the exact intensity (notebook 507, photothermal
  common-path interferometry)
- `cgh`: new, tested: computer-generated holograms for null tests of
  aspheres. Null phase from the normals of the test surface and the
  traced incoming wave, exact without optimization (`null_phase()`),
  alignment zones (`focus_phase()` for a cat's eye or fiducials,
  `retro_phase()` for a Littrow ring), binary patterns; all order
  combinations of the double pass traced against the interferometer's stop
  (`order_paths()`, `InterferometerStop` as a surface for ray and field
  tracing); binary grating orders in the thin element model and with RCWA
  (`binary_orders()`, `binary_orders_rcwa()`), writer distortion
  (`distortion_phase()`); reconstruction of the surface form deviation with
  traced alignment sensitivities (`remove_alignment()`), the mapping onto
  the surface (`surface_map()`) and Zernike fits of scattered data
  (`zernike_fit()`); checked against the grating equation, exact nulls of
  traced double passes, focusing and retroreflection, Parseval and a known
  form error (notebook 503, CGH null testing of aspheres)
- `spectrophotometry`: new, tested: measuring the reflectance and
  transmittance of coatings. The photometric ratio of a spectrophotometer
  and its noise (`photometric_ratio()`, `photometric_noise()`), the
  instrument's effect on a spectrum: triangular slit function, wavelength
  offset, the cone of a converging beam with the plane of incidence of
  every ray, partial polarization and stray light
  (`instrument_spectrum()`); coated plates with the substrate added in
  intensity (`coated_plate()`, checked against `thin_films.R_T_A_coeffs`)
  and the single surface reflectance from a plate measurement
  (`front_reflectance()`); reflectance against a reference and Strong's VW
  method; cavity ring-down: decay time, losses, simulated transients and
  their fit (`ringdown_time()`, `cavity_loss()`, `mirror_loss()`,
  `ringdown_signal()`, `fit_ringdown()`); weighted least squares fits of
  layer thicknesses to measured spectra with uncertainties and correlations
  (`fit_spectrum()`) (notebook 523, coating reflectance and transmittance)
- `polarimetry`: new, tested: imaging Mueller polarimetry with a
  polarizer-retarder generator and analyzer (condition numbers, Mueller
  from intensities, Jones from Mueller by the coherency matrix, the scalar
  phase from an interferometer), the eigenvalue calibration (ECM) of
  generator and analyzer, and pupil measurements of a lens: the emission of
  a pinhole lit by a partially coherent illuminator, sensors turned about
  the axis and their polar mean (notebook 540, measuring the Jones pupil)
- `ellipsometry`: new, tested: Psi and Delta of layered samples with
  `thin_films`, in the Nebraska conventions (`rho()`, `psi_delta()`,
  `rho_from_coefficients()`), the pseudo-dielectric function, Brewster
  angle and film period; dispersion models (`cauchy()`, `sellmeier()`,
  `sio2_index()`, `silicon_index()` from rounded values of Green,
  `tauc_lorentz()` in closed form, `lorentz()`, `drude()`,
  `bruggeman()`); ellipsometer signals for any polarizer, compensator
  and analyzer angles with Mueller matrices and the linear inversion for
  N, C, S (`ellipsometer_signal()`, `fit_ncs()`,
  `psi_delta_from_ncs()` with the degree of polarization), rotating
  analyzer Fourier coefficients; model fits with Jellison's MSE,
  standard errors and correlations (`fit_psi_delta()`); checked against
  `interfaces`, the Kramers-Kronig integral, the Bruggeman equation and
  round trips through the instruments (notebook 520, ellipsometry)
- `scatterometry`: new, tested: the forward model of optical CD
  metrology with `litho.rcwa`: trapezoidal lines with top rounding and
  sidewall asymmetry in lamellar slices (`trapezoid_slices()`,
  `grating_layers()`, `profile_outline()`), the Jones matrix of the zero
  order in the p-s basis for planar and conical mounts
  (`zero_order_jones()`), Psi and Delta and normalized Mueller matrices;
  no library or calibration helpers by design; checked against
  `ellipsometry` for unpatterned films at any azimuth, reciprocity and
  the block structure of the Mueller matrix of symmetric lines (notebook
  521, scatterometry)
- `deflectometry`: new, tested: phase measuring deflectometry. A screen
  (`Screen`) and a pinhole camera (`structured_light.Pinhole`) above a
  specular surface, the forward trace from camera pixels to screen
  points (`trace()`), slopes from the law of reflection
  (`slopes_from_points()`), the iterative reconstruction with a known
  point and least squares integration (`reconstruct()`, with
  `freeform.integrate_gradient()`), slope resolution, screen uncertainty
  and the contrast of the defocused screen; checked by exact slopes from
  traced points and the convergence of the reconstruction (notebook 512,
  deflectometry)
- `crystals`: new, tested: crystal optics. Dielectric tensors of uniaxial,
  biaxial and gyrotropic media (`uniaxial_eps()`, `biaxial_eps()`,
  `gyrotropic_eps()`, `faraday_g()`, `director()`, `rotate_eps()`),
  dispersion of calcite, quartz, its rotatory power and the Verdet
  constant of TGG; plane waves for any direction from the index
  ellipsoid with walk-off (`wave_indices()`, `walkoff()`); the 4×4
  (Berreman) matrix method for stacks of anisotropic layers at any angle
  and azimuth, coherent or forward-only (`delta_matrix()`, `modes()`,
  `stack_jones()`); refraction into o and e waves at crystal surfaces
  and through prisms (`refract()`, `trace_interfaces()`,
  `glan_prism()`, `wollaston()`, `rochon()`); rotators, elliptical
  retarders and isolators as Jones matrices; checked against
  `thin_films`, energy conservation, Jones wave plates and the
  non-reciprocity of Faraday rotation (notebook 211, crystal optics)
- `electrooptics`: new, tested: the Pockels effect with the r tensors of
  3m and −42m crystals (`r_3m()`, `r_42m()`, `pockels_eps()`) for
  LiNbO₃ and KDP, half-wave voltages, the Kerr effect and phase
  modulation sidebands; the Mach–Zehnder modulator (`mzm_field()`,
  `mzm_power()`, `mzm_extinction()`, `mzm_chirp()`), NRZ transmitters
  with chirp and finite extinction in the conventions of `fibrecomm`
  (`mzm_nrz()`) and the travelling-wave response with velocity mismatch
  and electrode loss (`travelling_wave_response()`, `bandwidth_3db()`);
  the field of coplanar electrodes on LiNbO₃ with a buffer layer and thick
  metal, its microwave index and impedance (`CoplanarElectrodes`), the
  mode of a Ti diffused waveguide (`DiffusedWaveguide`) and their
  `overlap()` by finite elements (scikit-fem), checked against conformal
  mapping and finite differences (notebook 212, electro-optic modulators)
- `liquid_crystals`: new, tested: nematic cells. E7 constants and
  indices, the Fréedericksz threshold, director profiles minimizing the
  Frank and dielectric energy at a fixed voltage with an analytic
  gradient (`director_profile()`), retardance, slices for
  `crystals.stack_jones()` (`cell_layers()`), Gooch–Tarry and the
  Mauguin parameter, response times; checked against the threshold, the
  sin profile above it and Gooch–Tarry (notebook 213, liquid crystals)
- `acoustooptics`: new, tested: the Klein–Cook parameter, coupled orders
  of Raman–Nath and Bragg diffraction (`coupled_orders()`), two-wave
  Bragg efficiency with mismatch, index amplitude from acoustic power and
  the figure of merit (`MATERIALS`), AOM rise time, AOD deflection and
  resolvable spots, AOTF tuning, passband and transmission with TeO₂
  dispersion; checked against Bessel functions, the Bragg limit and
  Chang's passband (notebook 214, acousto-optics)
- `lasers`: new, tested: gain, threshold, modes and pulses. Einstein
  coefficients, line shapes and cross sections (`GAIN_MEDIA` for Nd:YAG,
  Nd:YVO₄, ruby, Ti:sapphire, Yb:YAG, Er:glass and HeNe), saturation,
  the saturated amplifier (`amplifier_gain()`, `frantz_nodvik()`),
  three- and four-level inversion, the normalized rate equations with
  active and passive Q switches (`rate_equations()`,
  `relaxation_oscillation()`, `q_switch()`), threshold, photon lifetime,
  output power, optimum output coupling and Rigrod, slope efficiency,
  longitudinal and transverse modes of `abcd` resonators, Schawlow–Townes,
  locked modes and combs (`mode_locked_field()`), Kuizenga–Siegman and
  the Haus master equation with gain saturation, modulation, a saturable
  loss (the hook for Kerr-lens mode-locking, see `nonlinear.kerr_lens_loss()`), dispersion and SPM
  (`master_equation()`); `DiodeLaser`: rate equations of a laser diode
  with gain compression, the L–I curve, modulation response, chirp
  (α_H), RIN, the Henry linewidth, Langevin simulations, NRZ fields for
  `fibrecomm` and multimode spectra; checked against ODE solutions,
  Wagner–Birnbaum, the master equation and Langevin noise (notebooks
  700 (laser fundamentals) to 703 (laser diodes))
- `resonators`: new, tested: transverse modes of resonators with finite
  mirrors by field tracing. The round trip is a `fieldtrace.Chain`
  (`round_trip()`: two mirrors as thin lenses, apertures with
  sub-sample edges, intracavity elements such as a thermal lens;
  `GridPropagate`: band-limited angular spectrum on the fixed grid of the
  reference plane); `fox_li()` iterates it, `eigenmodes()` diagonalizes it
  (dense for strips, Arnoldi with a second run for degenerate pairs in 2D)
  and returns `ResonatorMode`s with loss and Gouy phase
  (`frequency_offsets()`). References: confocal strip eigenvalues
  (prolate spheroidal, by quadrature), Gaussian modes and Gouy phases of
  stable resonators, magnification, geometric loss and equivalent Fresnel
  number of unstable ones; checked against an independent Fresnel kernel
  quadrature, the prolate eigenvalues and `abcd`
  (notebook 701, laser resonator modes)
- `nonlinear`: new, tested: second- and third-order nonlinear optics.
  Sellmeier equations and d coefficients of BBO, KDP and (MgO:)LN
  (`CRYSTALS`), n₂ of common materials (`N2`); phase mismatch for any
  polarizations from the `crystals` index ellipsoid, type I and II phase
  matching angles, d_eff, quasi phase matching periods and orders,
  coherence length and acceptance bandwidths in angle, wavelength and
  temperature; SHG undepleted, depleted (tanh²) and along z
  (`shg()`), the three-wave equations with a z-dependent d for domain
  patterns (`three_wave()`), Boyd–Kleinman focusing with walk-off
  (`boyd_kleinman_h()`), SHG of short pulses with group velocity mismatch
  (`shg_pulse()`); parametric gain, OPA gain and bandwidth, SRO and DRO
  thresholds, SRO pump depletion and QPM tuning; Kerr phase and lens,
  critical power, Marburger's self-focusing distance and the Kerr-lens
  mode and loss of a cavity for `lasers.master_equation()`
  (`kerr_lens_mode()`, `kerr_lens_loss()`); checked against Manley–Rowe,
  the analytic SHG and OPA solutions, 2/π for QPM and Boyd–Kleinman's
  optimum (notebooks 710 (second harmonic generation and phase matching)
  to 712 (Kerr effect and self-focusing))
- `detectors`: new, tested: photodetectors and photon statistics in SI
  units. Responsivity and quantum efficiency, band gaps (Varshni for Si
  and InGaAs, Hansen for HgCdTe) and cutoffs, absorption coefficients
  (Green's table for Si, direct gap and Kane region models with Urbach
  tails) and the quantum efficiency of a layer, junction capacitance, RC
  and transit time bandwidth, shot, thermal, RIN and APD excess noise,
  NEP, D*, the background limited and R₀A limited detectivity, Q, BER,
  sensitivity and the optimum APD gain (wrapped by `fibrecomm`, whose
  receiver functions keep their units; `lidar.excess_noise()` comes from
  here), the quantum limit of photon counting; SPAD click probability,
  paralyzable and non-paralyzable dead time with simulation and
  correction; Poisson, thermal (negative binomial) and number state
  distributions, Mandel Q, g2, binomial thinning, chaotic light and
  counts in windows; number states on a beam splitter, HBT cross
  correlation and the Hong–Ou–Mandel dip; checked against the closed
  forms by Monte Carlo (notebook 730, detectors and photon statistics)
- `quantum_states`: new, tested: one mode of light in a truncated Fock
  basis. Number, coherent, thermal, squeezed and displaced squeezed
  states, photon statistics and g2(0), quadrature variances, homodyne
  distributions and samples, Wigner functions; g2(tau) of chaotic light,
  single emitters and resonance fluorescence, background correction, a
  Monte Carlo of the Hanbury Brown and Twiss measurement with jitter and
  dark counts; squeezing with losses and the OPO spectrum (notebook 740,
  antibunching and squeezed light)
- `multiphoton`: new, tested: photons in linear networks. Permanents by
  Ryser's formula, beam splitters, Fourier and Haar-random multiports,
  output probabilities of identical, distinguishable and partially
  distinguishable photons (Gram matrix), the Hong-Ou-Mandel coincidence,
  joint spectral amplitudes of down-conversion and their Schmidt
  decomposition, Mach-Zehnder and NOON states (notebook 741, multiphoton
  interference)
- `qkd`: new, tested: quantum key distribution. A Monte Carlo of BB84
  with intercept and resend, the Shor-Preskill secret fraction, fibre
  links with dark counts, key rates of weak coherent pulses without
  decoys (GLLP), with infinite decoys and with the vacuum + weak decoy
  bounds, and the CHSH value of entangled pairs (notebook 742, quantum key
  distribution)
- `pulse_measurement`: new, tested: measuring ultrashort pulses. Gaussian
  and sech² pulses with spectral phase, time-bandwidth products and the
  deconvolution factors of the intensity autocorrelation, the
  interferometric autocorrelation (8:1), SHG FROG traces and their
  retrieval with PCGPA (with the trivial ambiguities removed by
  `align_pulse()`), and SPIDER interferograms with Takeda's Fourier filter
  and concatenation; checked against the closed forms, the ±GDD ambiguity
  of SHG FROG and exact GDD and TOD (notebook 118, measuring ultrashort
  pulses)
- `metalens`: new, tested: metasurface lenses. The hyperbolic lens phase
  and its sampling limit, unit cell libraries of square dielectric pillars
  by 2D RCWA (`litho.rcwa2d`), assignment of pillars to the lens phase
  (local periodic approximation), phase quantization and the sinc² law of
  multilevel lenses, encircled power and the 1/λ focal length; checked
  against equal optical paths, Fresnel transmission of a bare interface
  and sinc²(1/N) for quantized lenses (notebook 235, metasurface lenses)
- `fluorescence`: new, tested: fluorescence microscopy. Model dye spectra
  and interference filters, absorption cross sections, excitation and
  saturation of a two-level emitter, photons before bleaching, collection
  efficiency of an objective, pixel SNR with read and excess noise, and
  widefield images of several planes with defocused PSFs; checked against
  the saturation and collection formulas, the Airy zero and power
  conservation (notebook 311, fluorescence microscopy)
- `frequency_combs`: new, tested: optical frequency combs. The comb
  equation, carrier-envelope phase slip from dispersion, synthetic pulse
  trains, the beat notes of f-2f self-referencing, mode number and sign of
  a beat for absolute frequency measurement, the fixed point of the comb
  and the n² scaling of phase noise; checked against the comb spectrum of
  a pulse train and the f-2f identity (notebook 704, frequency combs)
- `wpm`: wave propagation method for inhomogeneous, also
  absorbing media, 2D and y-invariant 1D fields, multi-step driver; direct
  O(N^2) sum (multithreaded numba kernel, NumPy without numba) or the fast "levels" variant (one FFT pair per distinct
  index), chosen automatically; optional Fresnel transmission at index
  steps (`fresnel="s"`, `"p"` or a Jones vector, one more FFT per index
  pair); tested against Rayleigh-Sommerfeld, plane waves (tilted,
  evanescent, absorbed), slabs, a GRIN mode and Fresnel's formulas
  (including total internal reflection)
- `processing`: image processors for single images and image stacks, tested:
  `Scaler` (peak, mean or total of field strength or intensity),
  `CameraNoiser` (Gaussian, Poisson shot noise, linear camera model after
  EMVA 1288 with dark current, read noise, full well, gain, ADC and fixed
  pattern noise), `Shifter` (subpixel Fourier shift) and `Centerer`
  (centering on the intensity centroid, `utils.center_of_mass()`)
- `sketch`: schematic drawings of optical layouts (thin lenses, stops,
  prisms, mirrors, detectors) with paraxially traced rays, tested: thin lens
  ray tracing in both directions; ready-made sketches of a Köhler
  microscope, Abbe's 4f picture with filtered orders, phase contrast, DIC,
  confocal and LED array (Fourier ptychography) microscopes; primitives for
  folded layouts (beam splitters, rotated lenses and detectors, spherical
  surfaces, lenslet arrays, beams as bands between edge rays) and sketches
  of a Twyman-Green and a Fizeau interferometer, a Shack-Hartmann and a
  phase diversity lens test, off-axis holography (lensless and microscope),
  a coated fold mirror with s and p, the KrF illuminator with its pupil and
  field planes, a spatial filter, the geometry of rainbows and of the
  glory seen from an aircraft, the Foucault knife-edge (and wire and Ronchi)
  test of a concave mirror, a Toepler schlieren system and a direct
  shadowgraph, pulses through lenses, prisms and gratings (pulse-front
  delay and tilt), and the formation and reduction of speckle (polarization,
  wavelength and moving diffuser diversity, a laser projector), LEDs above a
  plane and LED collimators, the ray map of a beam shaper, a two-lens
  flat-top shaper and a freeform lens projecting a picture; fibres (step,
  graded and single-mode cross sections, the acceptance cone, skew rays in
  an end view, the transverse resonance of a slab, the dispersion
  mechanisms, a fibre Bragg grating and a basic link); AR/VR and head-up
  displays (a waveguide combiner from the side and with a fold grating, a
  volume grating at Bragg, a pancake lens, a windshield HUD and its double
  image); 3D sensing (time-of-flight and FMCW LiDARs, galvo, polygon,
  MEMS, phased array and Risley scanners, laser triangulation, fringe
  projection and a dot projector); surface and thin film metrology (a
  Mirau white-light interferometer, an ellipsometer, a scatterometry
  grating, a deflectometry setup)
- `interpolator`: trigonometric (Fourier) interpolation of periodic images
  and complex fields, tested: along one axis at any points
  (`trig_interpolate()`), in 2D on any grid or at scattered points
  (`trig_interpolate_2d()`), refinement by zero padding the spectrum
  (`fourier_upsample()`), `TrigInterpolator` with a frequency cutoff (e.g.
  2NA/wavelength), exact level crossings of a periodic cut
  (`level_crossings()`, used by `litho.metrics.threshold_cd(...,
  interpolation="fourier")`); windows against the Gibbs phenomenon
  (`smoothing_window()`: Lanczos sigma factors of any order, Fejér, Hann,
  Gaussian); exact for band-limited data, checked against the Gibbs
  overshoot of a step (notebook 803, Fourier interpolation of aerial images)
- Unfinished stubs: the functions in `polarization._polarization` are empty

## Tests

The core is tested: a suite of more than 3000 pytest tests checks the numerics
against analytical results (Fresnel and Fraunhofer diffraction, Gaussian beam
propagation, Mahajan's on-axis intensity, Airy pattern and OTF, Fresnel
equations, thin film stacks, Goos-Hänchen shift, beam widths and M² of
Hermite-Gaussian beams, Mueller and Jones calculus, FFT conventions,
Richards-Wolf integrals for high NA foci, two-beam interference of TE and
TM waves, in air and in a resist, standing waves in a resist on silicon,
threshold CDs and process windows of analytic images, apodized two-beam
images, ABCD matrices against lens and resonator formulas and the Collins
integral against Gaussian beams, fields on tilted planes against plane
waves and Gaussian beams at the plane's 3D points, power flux through
tilted planes, phase unwrapping of wrapped Zernike
wavefronts, vortices and noisy wavefronts, phase-shifting and Fourier
fringe analysis of known Zernike phases, holograms of known objects
reconstructed, refocused and autofocused, exact ray traces against Snell's
law, perfect conics, Seidel sums and the Airy pattern, tilted plates and
fold mirrors, Fienup's HIO and phase diversity recovering known objects and
Zernike pupil phases, HG/LG mode decompositions and M² from the mode content
against ISO caustic fits, LP fibre modes against cutoffs and the Marcuse
mode field radius, fibre coupling against the Gaussian formulas) and runs in GitHub
Actions on Python 3.9, 3.11 and 3.13 for every push and pull request. A
consistent phase convention is used throughout (see {doc}`conventions`).
