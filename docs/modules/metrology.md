# Metrology and phase retrieval

The tier of each module is in {doc}`../modules`, every class and function in
{doc}`../api/index`.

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
- `unwrap`: 2D phase unwrapping, tested: least squares unwrapping with a
  DCT Poisson solver (Ghiglia-Romero), weighted least squares with
  modulation or amplitude weights and masks (conjugate gradients
  preconditioned by the DCT solver), quality guided unwrapping by
  reliability sorting (Herráez), unwrapping with a reference estimate
  (e.g. a TIE phase) and two-wavelength (synthetic wavelength) unwrapping,
  residue maps, `wrap()` and a 1D helper
- `TIE`: basic transport of intensity solver, partly tested
- `ifta`: basic Gerchberg-Saxton and variants for beam shaping, tested
  (convergence of GS, HIO-HOO and over-compensation on a reachable target,
  phase quantization)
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
- `polarimetry`: new, tested: imaging Mueller polarimetry with a
  polarizer-retarder generator and analyzer (condition numbers, Mueller
  from intensities, Jones from Mueller by the coherency matrix, the scalar
  phase from an interferometer), the eigenvalue calibration (ECM) of
  generator and analyzer, and pupil measurements of a lens: the emission of
  a pinhole lit by a partially coherent illuminator, sensors turned about
  the axis and their polar mean (notebook 540, measuring the Jones pupil)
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
- `gyroscopes`: new, tested: rotation from the Sagnac effect. Fibre
  gyroscopes with phase modulation, photon noise and best length
  (`FibreGyro`), ring lasers with lock-in and dither (`RingLaserGyro`),
  and the Allan deviation; checked against the Michelson-Gale experiment, the
  G ring laser and the closed form of Adler's equation (notebook 940,
  optical gyroscopes)
- `laser_doppler`: new, tested: dual-beam velocimetry (`DualBeam`, bursts,
  frequency shift, contrast of large particles, velocity bias), the estimate of
  the burst frequency against the Cramer-Rao bound, and a heterodyne
  vibrometer (notebook 941, laser Doppler velocimetry)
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
- `processing`: image processors for single images and image stacks, tested:
  `Scaler` (peak, mean or total of field strength or intensity),
  `CameraNoiser` (Gaussian, Poisson shot noise, linear camera model after
  EMVA 1288 with dark current, read noise, full well, gain, ADC and fixed
  pattern noise), `Shifter` (subpixel Fourier shift) and `Centerer`
  (centering on the intensity centroid, `utils.center_of_mass()`)
