# Propagation, diffraction and beams

The tier of each module is in {doc}`../modules`, every class and function in
{doc}`../api/index`.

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
- `wpm`: wave propagation method for inhomogeneous, also
  absorbing media, 2D and y-invariant 1D fields, multi-step driver; direct
  O(N^2) sum (multithreaded numba kernel, NumPy without numba) or the fast "levels" variant (one FFT pair per distinct
  index), chosen automatically; optional Fresnel transmission at index
  steps (`fresnel="s"`, `"p"` or a Jones vector, one more FFT per index
  pair); tested against Rayleigh-Sommerfeld, plane waves (tilted,
  evanescent, absorbed), slabs, a GRIN mode and Fresnel's formulas
  (including total internal reflection)
- `beams`: tested (plane, spherical, Hermite-Gaussian and Laguerre-Gaussian
  beams)
- `beam_quality`: beam widths, azimuth and M² after ISO 11146 (second
  moments, iterated integration window, caustic fit), tested; all ten
  second moments of a field (ISO 11146-2, general astigmatic beams), the
  effective and intrinsic M², the intrinsic astigmatism and the twist
  (orbital angular momentum), checked against HG and LG modes and the 4x4
  ABCD law (notebook 112, beam quality, section 4)
- `modes`: mode analysis and fibres, tested: decomposition of any field into
  Hermite-Gaussian or Laguerre-Gaussian modes (given or fitted waist,
  curvature and centre; power fractions, reconstruction error, propagation
  of the expansion), M² from the mode content (exact second moments of
  coherent superpositions); LP modes of weakly guiding step-index fibres
  (characteristic equation, cutoffs, b(V), n_eff, mode fields, Marcuse's
  Gaussian approximation); coupling efficiency of any field into any mode
  (generalizes `abcd.coupling_efficiency()`), sweeps over offset, tilt and
  defocus, power per fibre mode
- `ince`: new, tested: Ince-Gaussian beams (Bandres and Gutiérrez-Vega
  2004); Ince polynomials as a finite Fourier eigenproblem, elliptic
  coordinates, even, odd and helical IG modes normalized to unit power, their
  exact HG and LG coefficients by Gauss-Hermite quadrature; checked against
  the Ince equation, orthonormality, the LG and HG limits, Fresnel
  propagation and the ABCD law (notebook 114, Ince-Gaussian beams)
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
- `pulse_measurement`: new, tested: measuring ultrashort pulses. Gaussian
  and sech² pulses with spectral phase, time-bandwidth products and the
  deconvolution factors of the intensity autocorrelation, the
  interferometric autocorrelation (8:1), SHG FROG traces and their
  retrieval with PCGPA (with the trivial ambiguities removed by
  `align_pulse()`), and SPIDER interferograms with Takeda's Fourier filter
  and concatenation; checked against the closed forms, the ±GDD ambiguity
  of SHG FROG and exact GDD and TOD (notebook 118, measuring ultrashort
  pulses)
- `polygons`: new, tested: polygons as (N, 2) vertex arrays: signed area,
  centroid and second moments, the exact Fourier transform of any polygon
  (Lee and Mittra's edge sum, with a Taylor series near k = 0 and vertices
  taken relative to their mean, so clips far from the origin keep their
  digits; shared by `segmented`, `photography` and `litho.mask`), even-odd
  point containment, Sutherland-Hodgman clipping to a window and wire
  outlines along polylines (`path_polygon()`, miter joins as GDSII paths)
