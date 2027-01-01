# Changelog

Finished work, newest first. A pull request that adds a feature adds a line
here, with the module and the notebook (number and name) that shows it.

## Unreleased

* Exercises with solutions in all notebooks of parts 0 to 5: two to four
  short questions after the summary, to be answered with paper, a calculator
  or the cells of the notebook. The solutions are folded in.
  `test_notebook_structure.py` checks that every question has one.
* Fixed: `manipulators.ElementDeformation` now includes the sideways
  displacement of the curved surfaces in the change of the sag, u_z - z'(r)
  u_r instead of u_z alone. A deformation that only moves the element now
  gives the same wavefront as `raytrace.System.move_element()`. Most
  wavefronts of bent and mounted lenses were too large by a factor of 2 to 6.
  New methods `rigid_motion()` and `without_rigid_motion()`. The notebook on
  mounts and manipulators was computed again and split into notebooks 419
  (lens mounts) and 470 (lens manipulators).
* Fixed: a rough defect scatters twice its area, its shadow and the light it
  takes out of the beam. `surface_defects.scattered_area()` takes
  `phase="rough"` for this; notebook 558 (surface defects) is computed again.
* Corrected statements and numbers in notebooks 212 (electro-optic
  modulators), 416 (athermal lens design), 437 (phone camera lens with Forbes
  Q polynomials), 509 (absolute testing), 523 (coating reflectance and
  transmittance), 540 (measuring the Jones pupil), 541 (lateral shearing
  interferometry), 552 (CSI in practice) and 559 (measurement uncertainty); current editions of the standards in notebook
  514 (roughness metrology), `csi` and `roughness`; no stray return values
  in the output of the notebooks.
* Fixed: `spectroscopy.fwhm()` returns NaN for a peak that is cut off by the
  window (it returned a negative width). `utils.get_length_scales()` takes
  the full cone into account in the depth of focus unless `use_small_NA=True`,
  which was ignored. `ifta.digitize_phase()` left a phase of exactly pi at 0.
  `ifta.norm_to_E()` and the iterations are documented, the parameters
  `beta` and `limits` of the variants can be set. `TIE.enhanced_tie_solve()`
  returns the errors against a known phase instead of printing them, and
  `TIE.desymmetrize_stack()` exists.
* One implementation each of `utils.fwhm()`, `utils.quantize_phase()`,
  `geometry.reflect()`, `optical_constants.photon_energy()`,
  `nonlinear.extraordinary_index()` and `scan_lenses.chief_ray_heights()`;
  the other modules import them, the old names still work.
* Units: every `wavelength` parameter entry and the module docstrings say
  which unit is meant. The arguments `wl` and `lam` of `beams`, `analytical`,
  `wpm`, `propagators`, `utils.Ez()` and `TIE` are now called `wavelength`
  (the old keywords still work, with a DeprecationWarning).
  `thermal.air_index()`, `schlieren.air_index()` and the `photon_energy()`
  functions in J refuse values that are obviously in another unit.
  `visual_optics.water_index()` is now `materials.water_index()`.
* Documentation: one page per topic in `docs/modules/`, all modules in the
  API index, every notebook in a learning path, with a new path through
  lasers, nonlinear and quantum optics. 200 short methods and properties got
  a docstring. `scripts/check_docstrings.py` blocks docstring gaps in all
  modules that are not on `docs/docstring_todo.txt`, and CI lints the
  notebooks.
* New module `litho.element_heating` and `litho.heating.LensHeating(fem=...)`:
  lens heating with 3D finite elements of the real lens shapes instead of flat
  plates, with the thermal expansion of the surfaces (scikit-fem). Notebook
  825 (lens heating) compares the two over two lots and in the scanner's
  correction. `manipulators.lens_mesh()` and `ElementFEM` take `clear`, the
  radii where plane shoulders begin.
* `electrooptics.CoplanarElectrodes`, `DiffusedWaveguide` and `overlap()`:
  the field of waveguide electrodes, the guided mode and their overlap by
  finite elements (scikit-fem). Notebook 212 (electro-optic modulators)
  now calculates the overlap it assumed to be 0.6: 0.55 without a buffer
  layer, 0.25 for a velocity matched line, which doubles the voltage.
* New module `path_derivatives` and `tolerancing.ToleranceAnalysis(jac="paths")`:
  the wavefront changes by all errors of a lens from one trace of the nominal
  lens (Fermat's principle), over a hundred times faster than a differential
  trace of 300 errors of a lithography lens.
* `tolerancing.SurfaceFigure`: a Zernike term polished into a surface as a
  compensator, for correction aspheres.
* Notebook 418 (elements or aspheres): KrF lenses of 15 and 21 elements with
  8 and 10 Q-bfs aspheres under the same rules, as designed, as built, with
  manipulators and with correction aspheres (how many, where, how deep), and
  NA 0.8 with and without a bi-asphere. The six lenses
  are `raytrace.aspheric_krf_lens(elements, aspheres, NA, bi_aspheres)`.
* Fixed: an asphere with a Zernike irregularity (`tolerancing.Irregularity`),
  and a `ToleranceAnalysis` with such errors, could not be passed back from
  another process. The ray aiming cache of a `raytrace.System` is no longer
  pickled.
* New modules `lens_mounts` and `manipulators` and notebooks 419 (lens
  mounts) and 470 (lens manipulators): bipods, blade rings, silicone rings and seats with soft
  springs as elastic supports of a finite element model of the lens (figure,
  wavefront and stress birefringence under weight, heat, uneven seats and
  actuator forces), eigenmodes with their energy in the springs, the softest
  design for a minimum eigenfrequency, half-sine shocks, the tension below a
  glued pad, heat conduction and temperature gradients with the index change,
  metal pads that expand on the glass, and the compromises between them; the
  kinematics of tripods, lateral stages, hexapods and
  bipods, leaf spring guides, Zernikes per element motion over the field,
  elements bent by rim forces, schematic CAD models, and the choice of
  manipulators for a KrF lens by the number of actuators. New optional
  dependency scikit-fem (`pip install pyoptics[fem]`), new sketches
  `lens_mount_layout()` and `manipulator_layout()`.
* Metrology for optics production, seven new modules with a notebook each:
  `glass_testing` and notebook 550 (testing glass blanks: refractometers,
  the dispersion of a melt, stress birefringence); `absolute_testing` and
  notebook 509 (absolute testing: three flats, two spheres, averaging,
  subaperture stitching and the power it cannot see); `profilometry` and
  notebook 554 (asphere profilometry: ball correction, fit of the
  position, spindle errors); `centring` and notebook 556 (centring lenses
  and assemblies with an autocollimator); `mtf_bench` and notebook 542 (MTF
  bench: MTF, focal length and distortion); `surface_defects` and notebook
  558 (surface defects: dark field inspection and ISO 10110-7);
  `uncertainty` and notebook 559 (measurement uncertainty: budgets, gauge
  studies, guard bands).
* The chapter on metrology in optics production follows a lens through the
  shop. Notebook 557 (measuring asphere decentre) moved there and had the
  number 513 before.
* Learning paths: metrology along the production of a lens, from the blank
  to the finished lens. The metrology notebooks that share a method now link
  to each other.
* New module `chromatic_confocal` and notebook 553 (chromatic confocal
  sensors): a hyperchromatic N-SF66 probe with 1.3 mm range, the confocal
  axial response, distance from the peak wavelength with a calibration
  curve and its precision against noise and pixels, the thickness of a
  plate and how a large NA smears the back face peak (with the median ray
  rule for moderate NAs), the thinnest separable film, immunity to the
  phase on reflection against the offsets of a white light interferometer
  on metals, and spectral interferometry with the same light, several
  hundred times more precise with a quarter of the range.
* Wavelength-shifting interferometry of plates: `interferometry` gains
  `multi_surface_frames()`, `cavity_spectrum()`, `ftpsi()` and
  `ftpsi_window()`. Notebook 551 (plane-parallel plates): the three-beam
  interferogram of a fused silica plate in a Fizeau, why phase shifting
  with a moving reference measures a mixture of front and back, Fourier
  transform phase shifting with the cavity spectrum and clean maps of
  front, back and optical thickness, the cavity design (air gap against
  nT) and the window, and index homogeneity from a return flat and an
  empty cavity.
* New module `lci` and notebook 555 (lens thickness and air gaps):
  centre thicknesses and air gaps of an assembled doublet and singlet from
  the bursts of a low-coherence interferometer at 1310 nm, the cemented
  surface at -27 dB, the group index against the phase index (a per cent)
  and the melt tolerance, group index and thickness of an unknown glass
  from the shift of a surface behind it, the coupling of each surface back
  into the fibre against the probe focus (centre of curvature and cat's
  eye through the lens) and a low-NA probe that sees all surfaces at once,
  and the widening of the bursts by dispersion at 840 and 1310 nm.
* White light interferometry in practice, in a new chapter on metrology in
  optics production. `csi` gains scan errors (`scan_positions()`: gain,
  bow, vibration, jitter), groove standards after ISO 5436-1
  (`groove_depth()`), the slope limit (`tilt_return()`,
  `pixel_fringe_contrast()`) and stitching (`stitch()`). Notebook 552 (CSI
  in practice): the signatures of scan errors and the vibration
  sensitivity of envelope and FDA phase heights against frequency, a
  monitored scan, the amplification coefficient from a groove standard and
  the linearity of the scale (ISO 25178-604), the reference mirror
  calibrated by averaging a flat, the slope limits of the usual
  objectives, a microlens measured with a 10x and a 50x objective, and
  stitching, where a reference error bends a strip and errors grow as
  N^(3/2) (random) and N^2 (systematic).
* Lens tolerancing: `tolerancing.InnerCentration`, the lateral shift of an
  asphere against the other surface of its element (a wedge covers it for
  spheres only), also as `element_tolerances(inner_centration=...)`.
* Fixed: the OPD (`raytrace.System`) and its derivatives
  (`ray_derivatives`) lost digits for lenses that are telecentric in image
  space almost exactly, 0.002 waves at an exit pupil 1e10 mm away.

* Thermal analysis, lens specifications and glass substitution, after a
  review of Optiland (ideas only, no code taken). The glass catalogues of
  all six vendors carry the SCHOTT dn/dT constants, the reference
  temperature of the data and the CTE (`Glass.dndT`, `Glass.T0`,
  `Glass.cte`, `Glass.at()`; `scripts/build_glass_catalog.py` reads them
  from refractiveindex.info). New module `thermal`: glass and air indices
  at any temperature and pressure (relative to the air around the lens, or
  absolute in vacuum), `system_at()` (a lens at another temperature: glasses,
  surfaces, thicknesses and the mount), `thermal_focus_shift()`, the thermal
  glass constant and the thin athermal achromat. New module `specs`:
  `LensSpec` of `Requirement` objects, checked with margins and pass/fail
  (`check()`), turned into constraints, penalty operands and a
  `DampedLeastSquares` (`optimizer()`), with the quantities `spot_rms()`,
  `rms_wavefront()` and `mtf()` (MTF at a frequency from the autocorrelation
  of the traced pupil). `DampedLeastSquares.substitute_glasses()` tries
  catalogue glasses element by element, each with a short re-optimization
  (after CODE V's Glass Expert). Notebook 416 (athermal lens design) designs
  a doublet that keeps its focus from -20 to +60 deg C in an aluminium
  barrel.

* New module `spectrophotometry` and notebook 523 (coating reflectance and
  transmittance), metrology of finished coatings: the photometric ratio
  of a spectrophotometer and why a low reflectance must be measured as a
  reflectance, the back face of a witness plate and its correction
  (`front_reflectance()`), absolute reflectance against a metal or glass
  reference and with Strong's VW method, the instrument on a filter edge
  (slit, wavelength offset, beam cone, instrument polarization at 45°,
  stray light against OD 5 blocking; `instrument_spectrum()`), cavity
  ring-down of a 1064 nm HR mirror with reference mirror systematics and a
  loss scan over the stop band, the energy balance R + T + A + S = 1 with
  the absorption from notebook 507 (photothermal common-path
  interferometry) and the scatter from notebook 442 (surface scatter and
  BSDF), reverse engineering of 34 layer thicknesses (`fit_spectrum()`,
  why a second angle is needed, index against thickness), and turning
  point monitoring of a narrow band filter against a crystal monitor.
* New modules `polarimetry` and `shearing` and a chapter on system
  metrology. Notebook 540 (measuring the Jones pupil): a pinhole imaged
  through the ArF immersion lens of notebook 821 (Jones pupils) onto a
  pupil camera with a polarization state generator and analyzer; the
  apodization separated from the pinhole's emission
  (`pinhole_emission()`, with the illuminator's fill) and the sensor's
  response by turning the sensor; an optimal 132° retarder polarimeter
  against quarter wave plates; Jones from Mueller (`jones_from_mueller()`)
  with the wavefront from an interferometer (`attach_phase()`); eigenvalue
  calibration of imperfect wave plates (`eigenvalue_calibration()`); the
  sensor's own Jones pupil, of which turning leaves the rotationally
  symmetric part; and the CD and pattern shift errors of raw and
  calibrated measurements at NA 1.35. Notebook 541 (lateral shearing
  interferometry): the grating shear, frames with all orders and a
  pinhole or source grating, the first harmonic as an exact central
  difference, harmonics against the number of phase steps, modal and zonal
  reconstruction, noise and edge loss against the shear, the frequencies a
  shear cannot see and a second shear that recovers them, focus from the
  same sensor, and the polarization dependence of the measured wavefront.
  `sketch.metrology_layout()` draws both setups.
* New module `roughness` and notebook 514 (roughness metrology): why a
  white light interferometer, an AFM, a stylus and a scatterometer report
  different RMS values for the same polished surface, each correct for its
  band of spatial frequencies. The WLI's transfer function for small
  heights (`csi_itf()`, the spectrum-averaged incoherent OTF, checked with
  `csi.profile_scan()`), four objectives with pixels and noise
  (`measure_map()`), PSDs corrected by the ITF and the noise floor, noise
  removed from Sq by two maps; AFM and stylus as tip dilation
  (`tip_dilation()`) on polished and ground surfaces; profile against
  areal PSDs and the ISO 16610 Gaussian filters (`psd_profile()`,
  `iso_filter()`); the PSD from angle resolved scatter and the RMS from TIS
  (`psd_from_bsdf()`, `rms_from_tis()`); all instruments combined into one
  PSD and fitted (`combine_psds()`, `fit_k_correlation()`). New sketches
  `sketch.roughness_instruments`, `bandlimited_roughness`,
  `tip_dilation_geometry` and `profile_across_map`.
* New module `predesign` and notebook 417 (thin-lens predesign): starting
  points from the third-order sums of thin lenses. `ThinLenses` holds a
  layout of thin lenses in air (from powers and spaces, a Delano diagram
  or a system of singlets) with its paraxial rays and its Seidel and
  primary colour sums lens by lens, identical to those of `raytrace` for
  the zero thickness system, each a quadratic in the shape factor of its
  lens; `system()` builds thick lenses with their principal planes at the
  thin lenses. `solve()` solves shapes, powers, spaces and model glasses
  for targets of the sums, the colour, the focal length, the Petzval sum
  and the track from many starts, `thick_corrected()` corrects for the
  thickness of the lenses. The notebook solves the Cooke triplet from
  eight conditions (two solutions; both lead damped least squares in
  about 130 evaluations into a minimum that 40 random starts did not
  find) and bends the twenty lenses of the KrF lens of notebook 406
  (Delano diagrams) together: zeroing all third-order sums gives a start
  that fails at NA 0.7, zeroing only the field aberrations one that works
  about as well as the unbent layout. `System.draw()` no longer warns when no
  drawn ray reaches a surface.
* New module `litho.proximity` and two notebooks on printing without a
  lens. Notebook 850 (proximity and Talbot lithography): the mask's field
  propagated over the gap of a mask aligner (exact angular spectrum, thin
  mask, incoherent sum over a `Source` of filter plate shapes), the
  square-root law of the smallest printable width (k of 2.2 to 2.6 for
  collimated light, about 1.2 at the best source angle of about
  0.4 sqrt(lambda/g)), filter plates for a 10 um square at 100 um, Talbot
  carpets with the exact Talbot length, and displacement Talbot lithography
  (`displacement_talbot_image`: gap independent dose, p/2 lines, square
  arrays at p/sqrt(2), the collimation it needs). Notebook 851 (mask
  correction for proximity printing): serifs and bias, pixel masks from
  `optimize_mask` for one gap or a range of gaps (binary with a minimum
  feature size, alternating 0/pi, phase-only), alternating phase shifters
  against the Talbot contrast reversal of dense lines, and a phase-only
  Fresnel hologram mask (`fresnel_hologram`) that prints 4 um lines at a
  200 um gap.
* Physical optional parameters that no test had set, checked against
  independent calculations (`test/test_optional_parameters.py`). Fixed:
  `detectors.sensitivity` and `optimum_apd_gain` (and their wrappers in
  `fibrecomm`), whose shot noise term was too large by the APD gain M: the
  optimum gain at 10 Gb/s is 21, not 6, and the sensitivity 4 dB better;
  the ultraviolet absorption in `fibres.attenuation_components`, 100 times
  too small (0.19 dB/km instead of 0.18 at 1550 nm, 0.34 instead of 0.31 at
  1310 nm); both change notebook 726 (fibre link).
  `microscope_optics.microscope_system` takes the maker of the tube lens.
* Fixes from a review of physics and numerics, each with a test:
  `displacement.heydemann_fit` for offsets larger than the amplitude (the
  quadrature error had the wrong sign), `quantum_states.quadrature_distribution`
  and `homodyne_samples` (the sign of the homodyne phase),
  `fibrecomm.gaussian_width` with beta3 (the term was 8 times too small),
  `multiphoton.output_probability` for distinguishable photons that share an
  input mode (the probabilities did not sum to 1), `halos.trace_crystals`
  (crystals are hit in proportion to their projected area; notebook 907, ice
  crystal halos), `visual_optics.eye_for_vergence` for ametropic eyes and
  `slab_waveguides.effective_index_method` (nan below the substrate index).
  Smaller ones: `detectors.poisson_pmf` and `thermal_pmf` at mean 0, both
  grazing wavelengths of an order in `gratings.rayleigh_wavelengths`, the
  cache key of the tolerance operands in `merit`, and docstrings.
* `test/test_invariants.py`: sums of probabilities, moments against operator
  expectation values, closed formulas against propagation, fits and mode
  bounds, at inconvenient parameters. `scripts/untested_parameters.py` lists
  the optional parameters that no test sets.
* Notebook 557 (measuring asphere decentre): the one centring error of a
  lens with a spherical and an aspheric surface, why the centre of
  curvature test cannot see it, and a transmission test on a rotating
  spindle modelled with field tracing (`fieldtrace.Trace`, `Propagate`,
  the focal field Fourier transformed by an aplanatic collimator onto a
  `shack_hartmann.ShackHartmann` sensor) that measures it from the coma
  and the runout of the transmitted wavefront.
* New notebook 826 (microlens homogenizers and étendue): the étendue
  budget of an ArF scanner against its laser (a factor of about a million
  to create) and of an EUV scanner against its plasma (only to
  rearrange); phase space through a microlens integrator and the angular
  spread that fills its acceptance; why a static phase plate adds étendue
  but no modes, and the speckle that the coherence times and pulses of an
  exposure average; hot spots on the lenslets; switchable field and pupil
  facets against masking for small EUV pupil fills. New sketch
  `sketch.mla_illuminator`.
* `sketch.spectrometer_layout` (Czerny-Turner): the dispersed beams end on
  the camera mirror instead of on its chord (notebook 910, grating and prism
  spectrometers).
* `raytrace.System.draw` and `off_axis.draw_layout` mark aspheric
  surfaces with a pair of short strokes across the surface line, the mark
  of the Zeiss lens sections (`mark_aspheres=False` turns it off); the new
  property `Surface.is_aspheric` says which surfaces get it (the aspheric
  Caldwell lens in notebook 406, Delano diagrams).
* `raytrace.System.draw` draws a flat dummy aperture stop as the two
  blades of a diaphragm outside its aperture, and no longer closes a lens
  rim through it (the iris of the eye in notebook 455, the eye and visual
  optics).
* New module `visual_optics` and notebook 455 (the eye and visual
  optics): the Navarro schematic eye with accommodation and ocular
  dispersion as a ray-traced system, retinal image quality against the
  pupil with the Stiles-Crawford effect, chromatic aberration against the
  chromatic eye of Thibos, cone sampling and aliasing, Barten's contrast
  sensitivity and acuity, and simulated retinal images of a tumbling-E
  chart with refractive errors
* New module `optical_comms` and notebook 728 (optical communication
  systems): OSNR of amplified spans, modulation formats from BPSK to
  64QAM with their BER, the coherent receiver with its 90 degree hybrid,
  digital dispersion compensation, laser phase noise and carrier
  recovery, the GN model of nonlinear interference with the optimum
  launch power and reach, and the Shannon capacity
* Options of functions with more than nine parameters are keyword-only, for
  example `raytrace.System(surfaces, stop_index, wavelength,
  object_distance, field_angle, *, object_height=...)`. Calls that give
  them by position still work, with a `DeprecationWarning` that names the
  keywords (`utils.keyword_options()`).
* `raytrace` and `lens_optimization` are packages of smaller modules now.
  All names are imported as before.
* The change of the index by stress: `manipulators.ElementDeformation.with_stress_index()`
  for mounted and bent lenses, `litho.element_heating.HeatedElement.stress_path()`
  and `LensHeating.B_stress` for heated ones. The stress at the mesh vertices is a
  least squares fit now, which also makes `retardance()` more accurate.
  Notebooks 419 (lens mounts), 470 (lens manipulators) and 825 (lens heating).
* `litho.heating.FUSED_SILICA_ARF` and `CALCIUM_FLUORIDE_ARF`: notebook 825
  (lens heating) compares the two materials at 193 nm.
* Fixed: `manipulators.ElementFEM.modes()` lost digits (up to some per cent, different in
  each run) for elements on very soft springs.
* `specs.mtf()` of several wavelengths includes the lateral colour
  (`lateral_colour=False`: as before).
* `absolute_testing.flat_measurements(sags=...)`: flats that bend under their
  weight, in notebook 509 (absolute testing).
* New `tissue`: Monte Carlo simulation and diffusion theory of light in
  scattering tissue, in notebook 317 (light in tissue).
* New `dipole_emission`: emission of a dipole in a stack of films, in notebook 204
  (light from an OLED).
* New chapter "Motion and rotation": `gyroscopes` with notebook 940 (optical
  gyroscopes) and `laser_doppler` with notebook 941 (laser Doppler velocimetry).

## 1.0.0 (2026-12-06)

The first release: the API of the modules, the notebooks and their
numbering are stable from here on (changes that break them are noted
below a new version). Tagged `v1.0.0`. The entries below cover all work
up to the release, newest first.

* Notebooks in reading order (for 1.0.0): two-beam interference before
  coherence (120, 121); in imaging the 4f systems before Zernikes, PSF
  and the aberration gallery (301 to 307); in microscopy fluorescence,
  confocal, light-sheet and super-resolution before Fourier ptychography
  and optical tweezers (311 to 316); in the lens design basics stops and
  pupils before Seidel aberrations, then first-order properties, glass,
  polarization and GRIN (401 to 409); the design examples from the
  achromat by hand to the SMS objective (430 to 439); radiometry and
  photometry first in illumination (600 to 609); slab waveguides first
  in fibres (720 to 727). All references, the docs, figure paths and
  `notebooks/toc.json` follow; branches convert theirs with
  `python scripts/renumber_notebooks.py --no-move --map
  scripts/notebook_renumbering_1.0.json`

* Analytic tolerancing: `tolerancing.ToleranceAnalysis(..., jac="analytic")`
  linearizes the performance in all tolerances and compensators with one
  differential ray trace (`SpotErrors.linearize()`,
  `WavefrontErrors.linearize()`; tolerances the trace does not cover get
  differences, as do the metrics), also in `merit.tolerance_sensitivity()`
  and `merit.as_built()` (`jac="analytic"`). The phone lens with 42
  tolerances: linear model 2.2 to 0.1 s (spot errors), 4.3 to 0.3 s
  (wavefront errors); the same Jacobian as small central differences
* Fixed: `tolerancing.Power` on Q-bfs and Q-con surfaces changed R from
  the vertex curvature of the whole profile instead of the best fit
  sphere, a jump of the radius by tens of mm on the phone lens instead of
  a few fringes
* Faster ray aiming: the rays of all fields are aimed together, one
  Newton iteration (and one continuation) for all of them, with the same
  rays as one field at a time (`System._rays_fields()`, used by the
  operands of `lens_optimization` and `merit.real_ray()`); the entrance
  pupil is found once per call. Damped least squares on the phone lens
  with a finite difference Jacobian (4 fields, 2 iterations): 369 to
  180 ms
* Faster merit operands: `merit.real_ray()` traces all fields in one
  trace, cached on the system so that `real_ray()` quantities with the
  same rays on other surfaces or of other kinds share it (10 such
  quantities on the phone lens: 118 to 25 ms per evaluation);
  `angle_of_incidence()` uses the same trace; `tolerance_sensitivity()`,
  its per_tolerance form and `as_built()` share one linear model per
  system (all three: 229 to 103 ms); `min_thickness()` quantities share
  the clear apertures. The caches hold the state of the system, so a
  change in place is seen
* Faster angular spectrum propagation: the transfer function in real
  arithmetic (with numba a parallel kernel) and no fftshifts on even
  grids (`rayleigh_sommerfeld_I_TF` on 2048**2: 350 to 98 ms); all
  propagators built on `_transfer_function()` gain
* Faster litho: 3D resist development (`resist3d.develop_3d()`) with a
  compiled upwind sweep (numba; 30x48x40 cells: 512 to 19 ms, identical
  arrival times); ILT cost and gradient without temporary field arrays
  (256**2 pixels, 2 foci: 140 to 98 ms); RCWA solves the modes of equal
  layers once (slices of one profile, repeated layers: 4 equal layers
  87 to 41 ms)
* Q-type aspheres memoize the derivative series of their Chebyshev sums
  (analytic DLS iterations on the phone lens about 20 % faster)
* Release review: all modules and notebooks transform with the
  multithreaded wrappers of `pyoptics.fft` instead of `numpy.fft` and
  `scipy.fft` (new wrappers `rfft`, `irfft`, `rfftn`, `irfftn`, `dct`,
  `idct`, `dctn`, `idctn`); fixes: `fluorescence.widefield_image()`
  silently dropped all planes but the first with the default `defoci`,
  `merit.seidel()` failed for a single surface index, `colour.adapt()`
  fell back to von Kries for any unknown method, several functions
  rejected an integer `rng` seed; `np.trapezoid` replaced by the
  `utils.trapezoid` helper (NumPy < 2)
* New module `pulse_measurement` and notebook 118 (measuring ultrashort
  pulses): time-bandwidth product and chirp, the intensity
  autocorrelation and its ambiguities, the interferometric
  autocorrelation, SHG FROG traces and PCGPA retrieval from a noisy trace,
  and SPIDER with its calibration; sketch `sketch.pulse_measurement_setups()`
* New module `metalens` and notebook 235 (metasurface lenses): the lens
  phase and its sampling, a TiO2 pillar library by 2D RCWA, a 0.45 NA
  metalens focused to the diffraction limit, pillars against 2 to 16
  phase levels, the chromatic focal shift and the field of view; sketch
  `sketch.metalens_pillars()`
* New module `fluorescence` and notebook 311 (fluorescence microscopy):
  dye spectra and the filter cube, the blocking budget, saturation and
  photobleaching, collection efficiency and camera noise, widefield
  images with out-of-focus light and photon noise; sketch
  `sketch.fluorescence_basics()`
* Colorimetry in `colour` and notebook 601 (colour and colorimetry):
  the chromaticity diagram, sRGB gamut and Planckian locus, CCT and Duv,
  metamerism, colour rendering of white light sources and white balance
  by chromatic adaptation
* New module `frequency_combs` and notebook 704 (frequency combs): the
  comb from a pulse train, the carrier-envelope offset from dispersion,
  f-2f self-referencing, absolute frequency measurement with mode number
  and sign, the fixed point and stability transfer by multiplication and
  division; sketch `sketch.frequency_comb_f2f()`

* New quantum optics chapter after notebook 730 (detectors and photon
  statistics):
  - module `quantum_states` and notebook 740 (antibunching and squeezed
    light): states of one mode and their g2(0), bunching, coherence and
    antibunching in g2(tau), resonance fluorescence, a simulated Hanbury
    Brown and Twiss measurement with jitter, background and a fit,
    Wigner functions, homodyne detection of squeezed light, losses and
    the OPO squeezing spectrum; sketch `sketch.hbt_and_homodyne()`
  - module `multiphoton` and notebook 741 (multiphoton interference): the
    Hong-Ou-Mandel effect from amplitudes, permanents and the suppression
    law of the tritter, partial distinguishability and the triad phase,
    spectral purity of heralded photons, NOON states and boson sampling;
    sketch `sketch.multiphoton_interference()`
  - module `qkd` and notebook 742 (quantum key distribution): BB84
    simulated with an eavesdropper, the secret fraction, single photons
    over lossy fibre, weak pulses with and without decoy states, and the
    CHSH test; sketch `sketch.bb84_setup()`
* New module `achromats` and notebook 430 (designing an achromat by
  hand): the colour of a singlet and the glass maps, the power split and
  the secondary spectrum of achromats and an apochromatic pair, the
  bending of a cemented N-BK7/N-F2 doublet with its Fraunhofer and second
  solution, the choice of the flint, and the thickened lens corrected with
  real rays; sketch `sketch.achromat_doublet()`
* New module `microscope_optics` and notebook 405 (the microscope to first
  order): magnifier and compound microscope, the paraxial layout with its
  pupils and field stop, a table of standard objectives, useful and empty
  magnification, camera sampling, depth of field and brightness
* New module `mie` and notebook 234 (Mie scattering): efficiencies against
  the size parameter, the Rayleigh limit and the extinction paradox,
  anomalous diffraction, multipoles and the Kerker condition, phase
  functions and Henyey-Greenstein, polarization and the plasmon of gold
  spheres; sketch `sketch.mie_geometry()`
* New module `slab_waveguides` and notebook 720 (slab waveguides): the
  transverse resonance, b-V curves, mode fields and confinement, the slot
  waveguide, the directional coupler from supermodes and coupled modes,
  and the effective index method for a silicon rib against a 2D mode
  solver; sketch `sketch.rib_waveguide()`
* New module `merit`: composable merit function operands. A `Quantity`
  (focal shift, lateral colour, chief ray angle, telecentric slope,
  distortion, centre, edge and sampled thicknesses, stop air space, real
  NA, angles of incidence, longitudinal aberration, OSC, real ray data on
  any surface, asphere departure and slope, diameter to thickness,
  tolerance sensitivity and as-built performance, ...) becomes an
  operand (`target()`) or a constraint (`equal()`, `at_least()`, ...)
  and composes with arithmetic, its Jacobian along; the operands of
  `phone_lens` delegate to it, and notebooks 117 (ultrashort pulses), 407
  (glass catalogues), 406 (Delano diagrams), 413 (Monte Carlo
  tolerancing), 422 (hybrid diffractive lenses), 437 (phone camera lens
  with Forbes Q polynomials), 436 (fisheye lenses), 439 (SMS microscope
  objective), 602 (radiometry of images) and 843 (six-mirror EUV
  projector) use it instead of inline code; notebook 410 (lens
  optimization) gets a section "Merit function operands"
* `lens_optimization`: solves by rule as in Zemax and CODE V, `solve_for()`
  of any quantity with any variable, `solve_marginal_height()`,
  `solve_chief_height()`, `solve_marginal_angle()`, `solve_chief_angle()`,
  `solve_f_number()`, `solve_aplanatic()`, `solve_concentric()`,
  `solve_edge_thickness()`, `solve_position()`, `pickup()` and the paraxial
  quantities `ray_height()` and `ray_slope()`; section 6 of notebook 410
  (lens optimization): the bending of a singlet, a field lens placed and
  shaped by solves, a symmetric relay held symmetric by pickups
* Fix `litho.rcwa`: eigenvalues of lossless layers with a rounding-level
  negative imaginary part reversed the direction of propagating modes,
  which broke energy conservation by a few per cent in stacks of many
  thin layers (staircase reliefs) and made results depend on the BLAS
  thread count; also used by `litho.rcwa2d`
* New module `gratings` and notebook 107 (diffraction gratings): the
  grating equation and its orders, the Littrow mount, resolving power and
  dispersion, thin-grating efficiencies of amplitude, binary, sinusoidal
  and blazed gratings against RCWA, and the Rayleigh and Wood anomalies;
  sketch `sketch.grating_orders()`
* New module `two_beam` and notebook 120 (two-beam interference): fringe
  visibility, Young's fringes and the visibility of an extended source,
  white-light fringes, Michelson and Newton's rings, and speckle as the
  sum of many beams; sketch `sketch.two_beam_setups()`
* New module `fourier_optics` and notebook 301 (4f systems and spatial
  filtering): the lens as a Fourier transformer checked against
  propagation, the 4f system and its impulse response, low and high pass,
  the pinhole spatial filter, Zernike phase contrast, knife edge and
  spiral phase on a phase object, and the matched and phase-only
  correlators; sketch `sketch.four_f_system()`
* New module `stops` and notebook 401 (stops, pupils and vignetting): the
  aperture stop and how it changes with the object distance, entrance and
  exit pupils and the chief ray, vignetting as the overlap of the
  projected apertures, relative illumination, the field lens of a
  telescope and telecentricity; sketch `sketch.stops_and_pupils()`
* New module `optical_constants` and notebook 002 (optical constants and
  Kramers-Kronig): the Lorentz oscillator and its four spectral regions,
  the Sellmeier formula of N-BK7 as oscillators and the single effective
  oscillator, the Drude model and the Lorentz-Drude fits of real metals
  with their colours, causality of the response, the Kramers-Kronig
  relations with truncated spectra and the f-sum rule; sketch
  `sketch.oscillator_models()`
* New module `diffraction_integrals` and notebook 106 (diffraction
  integrals compared): Kirchhoff and the two Rayleigh-Sommerfeld integrals
  on the axis of a hole, the validity of Fresnel and Fraunhofer, and a slit
  in a metal screen solved with the FDFD for both polarizations against
  the scalar theories; sketch `sketch.aperture_diffraction()` (and sketches
  for the next textbook basics notebooks in `pyoptics.sketch._basics`)
* New module `displacement` and notebook 508 (displacement interferometry
  and encoders): fringe counting with interferometers and grating
  encoders, homodyne quadrature errors and the Heydemann correction, the
  periodic nonlinearity and speed limit of heterodyne interferometers, the
  air index and its turbulence along the beam, Abbe and cosine errors, and
  an error budget of a wafer stage; setup sketch `sketch.stage_metrology()`
* New module `overlay` and notebook 522 (diffraction-based overlay):
  the first orders of stacked gratings by RCWA, overlay from two biased
  pads, the choice of the bias, the swing of the stack sensitivity with
  wavelength and films, and the process-induced error of an asymmetric
  bottom grating; target sketch `sketch.dbo_target()`
* New module `surface_scatter` and notebook 442 (surface scatter and
  BSDF): roughness as gratings, the Rayleigh-Rice BSDF from the PSD checked
  against phase screens of random surfaces, the TIS and its band, the ABg
  model of a K-correlation PSD for stray light codes, wavelength scaling
  and the failure of first order theory for rough surfaces; sketch
  `sketch.surface_scatter_geometry()`
* New module `lightsheet` and notebook 313 (light-sheet and two-photon
  microscopy): the thickness and field of view of Gaussian sheets, the
  axial PSF of a light-sheet microscope, scanned Gaussian and Bessel
  sheets, two-photon sectioning without a pinhole and the depth reach in
  scattering tissue; sketch `sketch.light_sheet_layout()`
* New module `halos` and notebook 907 (ice crystal halos): minimum
  deviation of the 60 and 90 degree prisms of ice, Monte Carlo ray traces
  through tumbling crystals, plates and columns, and colour renderings of
  the 22 and 46 degree halos, sundogs, parhelic circle, circumzenithal arc
  and tangent arcs; sketch `sketch.ice_crystal_paths()`
* Notebook review: reference lists for the 19 notebooks that had none
  (field tracing, non-sequential ray tracing, the later mask and the EUV
  notebooks among them) and a test that every notebook has a summary and a
  bulleted `## References` list (`test/test_notebook_structure.py`);
  summaries for five more notebooks; acronyms spelled out on first use;
  concept sketches in `sketch` (`image_placement()`,
  `energetic_telecentricity()`, `edge_library_mask()`, `carpet_cloak_map()`,
  `pancake_states()`, `twisted_beam()`, `tolerance_chain()`,
  `unrolled_solver()`) in notebooks 404 (magnification, distortion and
  telecentricity), 822 (telecentricity across the slit), 815
  (quasi-rigorous mask model), 233 (carpet cloak), 922 (pancake lenses), 112
  (beam quality), 824 (lens tolerances and wafer yield) and 307 (image
  restoration and PSF deconvolution); the reference test also catches bare
  lists of numbers in parentheses after "notebooks"
* Photothermal common-path interferometry (`photothermal`): the modulated
  temperature of a chopped pump in the bulk and in a slab with absorbing
  coatings, the phase a crossing probe collects (depth integral analytic in
  the Fourier domain), the pinhole signal and complex lock-in amplitude by
  exact on-axis propagation, the Gaussian bump formula for the optimum
  detector distance and the shot noise floor; uniaxial conductivity
  (`kappa_z`) and material data for fused silica, N-BK7 and z-cut
  crystalline quartz; `sketch.photothermal_cpi()`.
  Waves against rays (the transport of intensity), a multi-slice check of
  the thin phase screen, the probe to pump size ratio against the depth
  resolution, a z-scan that separates coating from bulk absorption, and AR
  coated windows of the three substrates and of decreasing thickness in
  notebook 507 (photothermal common-path interferometry)
* Fisheye lenses: `raytrace.System(..., wide_angle=True)` traces fields
  beyond 90 degrees (rays launched on a plane normal to their direction,
  `raytrace.field_direction()`, the chief ray aimed at the stop by
  continuation in the field angle and the other rays from the linear map
  of the stop around it), `System.real_entrance_pupil()` (position and
  projected area of the pupil that each field sees); `fisheye` with the
  five projections, projection errors, the relative illumination from
  etendue and a 190 degree equisolid f/4 lens (f = 8 mm, six elements);
  the operand `lens_optimization.projection()`; `cad.system_model()`
  starts the rays of wide angle systems in front of their first hit;
  notebook 436 (fisheye lenses)
* SMS design (`sms`: the simultaneous multiple surface method of Miñano
  and Benítez in two dimensions; `SMSDesign.from_system()` builds two
  surfaces of a start system point by point so that two object points are
  imaged exactly by meridional rays, keeping its first order layout;
  `ProfileSurface` traces the constructed profile, `SMSDesign.surface()`
  fits it with Q-bfs polynomials) and cemented achromats from a Delano
  diagram (`delano.achromat()`, `delano.thicken_achromats()`); a 20x/0.4
  microscope objective laid out in the Delano diagram, first as two
  singlets (from 8 waves RMS to 0.1 without optimization), then as two
  cemented achromats (Lister form) with SMS outer surfaces and a
  polychromatic polish; notebook 439 (SMS microscope objective)
* Zemax multi-configurations, solves and pickups in `lens_files`:
  `read_zmx(config=...)` and `read_zmx_configs()` apply the rows of the
  multi-configuration editor (THIC, CRVT, CONN, GLSS, SDIA, PRAM, XDAT,
  APER, XFIE, YFIE, WAVE, LTTL titles), evaluate thickness and glass
  pickups and paraxial marginal ray height solves again in every
  configuration (checked against the file in the current one), and
  `write_zmx()` writes a list of systems as one multi-configuration file;
  the Olympus zoom as a three-configuration file with its image distance
  as a solve in notebook 435 (zoom lenses), section 8
* Fifth order aberration sums (`fifth_order`, `raytrace.System.fifth_order()`):
  W060, W151, W242, W240, W333, W331, W422, W420 and W511 of every surface
  and their sums, from real rays, next to the fourth order terms (which
  reproduce the Seidel sums); the fifth order tension of Caldwell's lens
  and how far third plus fifth order get to the real wavefront in
  notebook 402 (Seidel aberrations), section 4
* `wpm` is pure Python now: the direct WPM sum is a multithreaded numba
  kernel (`_wpm_numba`, the `fast` extra) with a NumPy fallback, replacing
  the OpenMP Cython extension, so installing pyoptics no longer needs Cython
  or a C compiler. Lossless media take real square roots and sin/cos, which
  makes the direct sum about 1.8 times faster than the Cython version
  (absorbing media about as fast); the direct sum now agrees with the FFT
  based "levels" method to 1e-14 instead of 1e-9. After pulling, delete a
  stale `pyoptics/wpm.*.so` (or `.pyd`) from an earlier editable install,
  since it would shadow `wpm.py`
* Instrument transfer function of laser interferometers
  (`interferometry.instrument_transfer_function()`: stop cutoff, the
  cos(pi wavelength z f**2) of a defocused camera and the pixel sinc;
  `interferometry.stop_cutoff()`) and `sketch.fizeau_flat_test()`; a field
  traced Fizeau test of a polished flat with phase shifting, the Talbot loss
  of mid-spatial frequencies that the ray model misses and the retrace error
  of a singlet collimator against the ray trace; notebook 506 (measuring
  polishing errors)
* Inverse lithography (`litho.ilt`: `PixelMask` with exact Fourier
  coefficients, `MaskOptimizer` with gradients through the SOCS kernels
  and a sigmoid resist through focus and dose, minimum feature size by
  blur and projection, total variation and grey level penalties,
  `mask_rule_check()`, joint source and mask optimization with
  `source_opt.SourcePixels`; notebook 834 (inverse lithography))
* 3D resist profiles for contact holes and pillars (`litho.resist3d`: the
  resist chain of `litho.resist` with diffusion and the development front
  in x, y and z, hole outlines through the resist, equivalent diameter,
  CDs along x and y, whether a hole clears, dose to size; notebook 807
  (3D resist profiles for contacts))
* Mask making effects (`litho.mask_making`: `EBeamWriter`, the proximity
  blur of an e-beam writer with backscatter and PEC as a made layout with
  shrunk small features and rounded corners; `rounded_layout`;
  `MaskCDErrorMap` with signature, density loading and a random field;
  wafer CD errors through the MEEF, mask linearity and the MEEF of the
  made mask; notebook 816 (mask making effects))
* Lens heating (`litho.heating`: pupil fill with the reticle's diffraction
  orders, absorbed power and heat flow in each element of a ray traced lens
  in disk eigenmodes, the drift of Zernikes and placements across the slit
  over a `PowerSchedule` of lots, `Manipulators` that correct it on the
  `budget.LithoErrors` vector per wafer or continuously, idealized
  `ZernikeManipulator` wavefront manipulators; notebook 825 (lens heating))
* PV bands and hotspot checks (`litho.pvband`: images of a corrected mask
  over focus, dose and mask bias, PV bands and their width at the OPC
  sites, pinch, bridge, open, short, missing and extra features by
  distance transforms on a periodic raster, the hotspot-free process
  window, and a loop of OPC, PV check and local retargeting;
  `opc.model_opc(target_offsets=...)`; notebook 833 (PV bands and
  hotspots))
* Multiple exposure and double patterning (`litho.multipatterning`:
  `LinePattern` with CDs, spaces, pitches and pitch walk, `from_image()`,
  `double_exposure()`, LELE with overlay, SADP and SAQP spacer flows,
  core/gap and alpha/beta/gamma spaces; notebook 806 (double patterning
  and pitch walk))
* 2D RCWA, multi-level masks and a quasi-rigorous mask model (`litho.rcwa2d`:
  crossed gratings with Li's factorization, `RigorousMask` for 2D layouts;
  `litho.multilevel`: `LevelLayout`, `LevelStack`, alternating PSMs,
  tri-tone masks and undercut as Kirchhoff film, thin or rigorous models;
  `litho.quasi_rigorous`: `QuasiRigorousMask`, Kirchhoff plus a library of
  rigorous edge spectra, a best guess at HyperLith's QuasiRig; notebooks
  813 (2D RCWA for contacts), 814 (multi-level masks) and 815
  (quasi-rigorous mask model))
* Zemax Q-type aspheres (`lens_files`: QED_TYPE read into and written from
  `qaspheres.QbfsSurface` and `QconSurface`; `QbfsSurface` takes a conic
  base as in OpticStudio, Forbes 2011; the surfaces of notebook 420
  (Forbes Q aspheres))
* Notebooks renumbered with three digits in reading order: ten parts,
  chapters on multiples of ten with free numbers for new notebooks
  (`notebooks/toc.json`, `scripts/renumber_notebooks.py`,
  `scripts/make_notebook_index.py`); new learning paths, a maturity tier
  per module, README and WIP rewritten, this changelog
* Incoherent layers and partial coherence in thin film stacks
  (`thin_films`)

* Ince-Gaussian beams (`ince`: Ince polynomials, even, odd and helical IG
  modes, HG and LG content; notebook 114 (Ince-Gaussian beams))

* General astigmatic beams (`abcd`: 4x4 matrices, beam matrix Q,
  `collins_4x4()`; `beam_quality`: ten second moments, intrinsic M² and
  twist; notebooks 111 (ABCD matrices), sections 11 and 12, and 112 (beam
  quality), section 4)

* Radiometry and photometry (`radiometry`: black bodies, V(λ) and V'(λ)
  fits, luminous efficacy, view factors, the integrating sphere, the
  camera equation and exposure; `photography.retrofocus()` and the image
  side relative illumination; notebooks 600 (radiometry and photometry) and 602 (radiometry of images))

* Trigonometric interpolation (`interpolator`: 1D/2D Fourier interpolation,
  FFT upsampling, Lanczos sigma factors and other windows against Gibbs,
  exact threshold CDs from coarse grids; notebook 803, Fourier interpolation of aerial images)
* Microscopy (`microscopy`: Abbe imaging with Köhler illumination, weak
  object transfer, Zernike phase contrast, Nomarski DIC, confocal PSFs and
  optical sectioning, Fourier ptychography with pupil recovery; notebooks
  300 (Abbe image formation), 310 (phase contrast and DIC), 312 (confocal microscopy) and 315 (Fourier ptychography))
* Fresnel lenses (`fresnel`: zones from a parent surface, ideal and real
  facet ray tracing with draft, shadowing and riser losses, exact facet
  design and the fit back to an asphere, kinoforms; notebook 421, Fresnel lenses)
* Conversion between rays and wave fields (`raywave`: ray field summation
  with Gouy phases, Gaussian beamlets, phase gradient and local spectrum
  rays, Wigner function; notebooks 450 (rays and waves), 453 (laser head DOE) and 454 (eye aberrometer))
* Propagation with analytic handling of the quadratic and linear phase and
  of grid offsets after Wyrowski and coworkers (`analytic_phase`:
  semi-analytical and homeomorphic Fourier transforms, parallel and tilted
  planes, notebook 103, analytic phase propagation)
* Docstrings: NumPy-style Parameters/Returns sections for every public
  function with two or more arguments; report-only `numpydoc lint` in the docs
  workflow (configured in `pyproject.toml`)

* Rays to waves at the focus of a lithography lens (notebook 451, lens focus from rays to waves): traced
  exit pupil plus angular spectrum through focus, ray caustics vs. wave
  caustics, axial colour; the angular spectrum propagators drop evanescent
  waves for z < 0

* Coated laser mirror (notebook 203): quarter wave layers at oblique incidence
  (`coatings.Layer.quarter_wave(angle=...)`), vectorial focus of polarization
  traced rays (`raytrace.System.vectorial_focus`)

* Radius of curvature measurement with a Fizeau interferometer (notebook 502, radius interferometer):
  double pass systems (`raytrace.double_pass`), optical path on a detector
  grid (`System.ray_map`), displaced test spheres
  (`interferometry.fit_sphere_displacement`)

* Polarization ray trace with energy in `raytrace` (`System.trace_polarization`):
  coatings with thickness profiles on any surface (`coatings`), coated
  mirrors, absorbing, uniaxial (retardance, dichroism) and cubic crystal
  media (`materials`); `litho.lens.lens_jones_pupil` built on it

* Lithography: lens aberrations from the ray tracer across the scanner
  slit, Zernike sensitivities (`litho.lens`, notebook 820, lens aberrations across the slit)
* Lithography: Hopkins TCC and SOCS imaging (`litho.hopkins`, notebook 802, Hopkins imaging and SOCS)
* Lithography: swing curves, BARC optimization and a resist model
  (exposure, PEB, Mack development; `litho.wafer`, `litho.resist`,
  notebook 804, resist and swing curves)
* Lithography: rigorous mask diffraction with 1D RCWA and boundary layer
  calibration (`litho.rcwa`, notebook 810, rigorous mask)
* Lithography: rigorous FDTD mask model for 1D and 2D layouts
  (`litho.FDTDMask`, notebook 812, FDTD mask for lithography)
* FDFD solver in 2D (`fdfd`: driven solves, resonances, mode tracing, far
  fields; notebooks 230 (FDFD basics) and 231 (limaçon microcavity), the limaçon microcavity)
* Lithography: Jones pupils (Pauli-Zernike, orientation Zernikes, polar
  decomposition) and the polarization ray trace of a lens with coatings
  and CaF2 intrinsic birefringence (`litho.jones_pupil`, `litho.lens`,
  notebook 821, Jones pupils)
* Lithography: source optimization of pixelated sources (`litho.source_opt`,
  notebook 830, source optimization)
* Lithography: OPC of Manhattan polygons (bias tables, SRAFs, model-based
  OPC with fragments and EPE; `litho.opc`, notebook 831)
* Lithography: geometric (chief ray) and energetic telecentricity of a
  coated lens across the slit, the real pupil and its apodization in the
  projector, pattern shift through focus (`litho.lens.lens_telecentricity`,
  `lens_apodization`, notebook 822, telecentricity across the slit)
* Lens design: Delano (y-ybar) diagrams (`delano`), a least squares lens
  optimizer (`lens_optimization`), first order layout and correction of a
  20 element KrF lens of real NA 0.7 with 10 aspheres, from the layout and
  from Caldwell's lens, asphere placement by predicted gain, the axial
  position of the NA stop (`raytrace.delano_krf_lens`, notebook 406, Delano diagrams)
* Lens design: classical damped least squares optimizer with variables
  (curvatures, thicknesses, conics, aspheres, model glasses), solves,
  operands (ray errors, spots, wavefront, Seidel, colour) and Lagrange
  multiplier constraints (`lens_optimization.DampedLeastSquares`, notebook 410, lens optimization:
  achromat, Cooke triplet, Lister and plan microscope objectives)
* Glass catalogues of SCHOTT, OHARA, HOYA, CDGM, SUMITA, HIKARI with partial
  dispersions; snapping model glasses to real ones (`glasses`, notebook 407, glass catalogues)

* FFT module
* fitting bases to scattered data
* Chebyshev basis
* Müller matrices and some Stokes vectors
* elliptical aperture
* catch z=0 case in beam function
* "ensure_meshgrid()" function or similar
* modern packaging (pyproject.toml, replaces waf)
* Python 3 port
* test suite against analytical results, CI on Python 3.9, 3.11 and 3.13
* propagator tests against Mahajan's formula
* consistent phase convention exp(i(k·r − ωt)), documented in the README
* basic Jones vectors and matrices
* example notebooks
* image processors: Scaler, CameraNoiser (EMVA 1288 camera model), Centerer
* padding/unpadding routines (`utils.pad()`, `unpad()`)
* image shift (`processing.Shifter`)
* rotation angle in basis functions, abstract base class for tensor product
  bases (`bases.TensorProductBasis`)
* Gaussian beam parameters according to ISO 11146 (`beam_quality`)
* analytical Airy disk and OTF/MTF for circular apertures
* PSF, OTF & MTF tool with pupil masks and phases, Strehl ratio and Maréchal
  approximations (`imaging`)
* transfer functions of thin film systems for the angular spectrum
  (`thin_films.stack_transfer_functions()`)
* notebooks 303 (PSF, MTF and Strehl), 112 (beam quality) and 202 (stacks as transfer functions) (PSF/MTF/Strehl, beam quality, stack transfer
  functions)
* vectorial propagation: E_z from div E = 0, vectorial angular spectrum,
  vectorized scalar propagators, Mansuripur's high NA focusing checked
  against Richards-Wolf (notebook 104, vectorial diffraction)
* vectorial imaging (Abbe, s/p/unpolarized, lithography notebook 800, vectorial imaging in lithography),
  polarization converters x/y <-> TE/TM, Stokes -> Jones, DOP, IPS
* lithography toolbox `litho` (sources, mask layouts, thin and thin film
  mask stacks, boundary layer, resist on a thin film stack with TE/TM
  Fresnel transmission, NILS, CD, MEEF, Bossung curves, process windows;
  notebooks 800 (vectorial imaging in lithography) and 801 (lithography toolbox)), pupil apodization (apodization Zernikes) and KrF
  material data
* ABCD matrices (`abcd`): rays, cardinal points, Gaussian beams via q,
  resonators, Collins integral (notebook 111, ABCD matrices)
* 2D phase unwrapping (`unwrap`): least squares (DCT and weighted PCG),
  quality guided, residues (notebook 501, phase unwrapping); reference guided (TIE) and
  two-wavelength unwrapping (notebook 531, holographic microscopy)
* interferometry (`interferometry`): phase-shifting algorithms (N-step,
  4-step, Carré, Hariharan), Takeda's Fourier-transform method,
  interferogram simulation, shifter miscalibration sensitivity (notebook 500, interferometry)
* digital holography (`holography`): off-axis, phase-shifting and Gabor
  reconstruction, refocusing, autofocus, quantitative phase (notebook 530, digital holography)
* chirp-z transform (`fft.czt()`, `zoom_FT()`, `zoom_inv_FT()`), shifted
  angular spectrum, scaled Fresnel/Fraunhofer propagators, far field in
  chosen directions, zoomed PSFs (notebook 101, chirp-z transform)
* sequential ray tracing (`raytrace`): spheres, conics, aspheres, mirrors,
  paraxial pupils and Seidel sums checked against `abcd`, OPD maps, Zernike
  fits, PSF/MTF/Strehl via `imaging`, spot diagrams and ray fans
  (notebook 400, ray tracing to OPD)
* tilts and decentres in `raytrace` (decentred/tilted surfaces, coordinate
  breaks, fold mirrors, tilted image planes), telecentric objects, the
  Caldwell KrF lithography lens as an example (notebook 400, ray tracing to OPD)
* axial (z) shift sensitivity of the Caldwell lens elements
  (`System.with_axial_shift`; focus, Z9, magnification; notebook 400, ray tracing to OPD)
* radius and refractive index sensitivities (`System.with_radius_change`,
  `System.with_index_change`, `Surface(index_offset=...)`; per surface and
  per element of the Caldwell lens in notebook 400, ray tracing to OPD)
* water immersion ArF lens (NA 1.35, 8x, 11 aspheres) from Zeiss patent
  US 7,187,503 B2, second embodiment (`raytrace.zeiss_arfi_lens()`); ray
  aiming by continuation for the rim rays of high NA lenses
* phase retrieval (`phase_retrieval`): error reduction and hybrid
  input-output with support, reality and positivity constraints,
  shrink-wrap, near-field (Fresnel) CDI via the propagators, phase
  diversity (multi-plane Gerchberg-Saxton and Zernike fit, paraxial or
  exact defocus) from through-focus PSFs; first tests for `ifta`
  (notebook 532, phase retrieval)
* mode analysis and fibres (`modes`): HG/LG decomposition with fitted basis,
  M² from the mode content, LP modes of step-index fibres, Marcuse mode
  field radius, coupling efficiency and misalignment sweeps (notebook 113, mode analysis)
* propagation onto tilted planes (`tilted`): exact non-uniform sum and
  Matsushima's spectrum rotation, scalar and vectorial, tilted source to
  parallel target, beam evaluation (ISO 11146 widths) on inclined planes
  (notebook 102, tilted planes)
* Sphinx documentation (`docs/`, Furo theme, notebooks via myst-nb, API
  reference, built on every PR with warnings as errors, published to GitHub
  Pages)
* KrF illuminator for the Caldwell lens (`litho.illuminator`): REMA
  objective of US 5,982,558 (misprinted air space 19 reconstructed from the
  ray angle table), zoom-axicon of US 5,675,401 re-glassed for 248 nm,
  `raytrace.Axicon` cones, invented source, diffuser, coupling lens and
  glass rod; sigma, annular settings, pupil fill per field point,
  uniformity and telecentricity against the lens (notebook 823, KrF illuminator)
* Zernike aberration gallery (notebook 304): a ray traced lens for each Fringe
  Zernike Z2 to Z16 with ray fans, rays and waves through focus and PSFs;
  `raytrace.ZernikeSurface` (Fringe Zernike sag departure) and
  `System.draw(plane="xz")`
