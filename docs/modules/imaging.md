# Imaging, microscopy and coherence

The tier of each module is in {doc}`../modules`, every class and function in
{doc}`../api/index`.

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
- `microscope_optics`: new, tested: the light microscope to first order.
  Magnifier and compound magnification, infinity-corrected objectives and
  tube lenses, back aperture, exit pupil and field of view, resolution
  criteria, depth of field, useful magnification, Nyquist sampling with a
  camera, image brightness, and a paraxial layout for `stops` (notebook
  405, the microscope to first order)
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
- `tissue`: new, tested: light in tissue and other turbid media. Monte Carlo
  simulation of layers (`Layer`, `monte_carlo()`) with Henyey-Greenstein
  scattering, Fresnel reflection, fluence maps and the paths of the detected
  light; the diffusion approximation (`diffuse_reflectance()`,
  `total_reflectance()`, `effective_attenuation()`), the absorption of blood
  and the scattering of skin, and the evaluation of a pulse oximeter
  (`oxygen_saturation()`); checked against van de Hulst's slab, Giovanelli's
  half space and energy conservation (notebook 317, light in tissue)
- `superresolution`: new, tested: super-resolution fluorescence microscopy;
  SIM patterns and raw images, band separation from the pattern phases
  (`sim_bands()`), band shifts by any wave vector, the generalized Wiener
  reconstruction and the OTF support for several angles; vectorial vortex
  foci with any polarization (`vortex_focus()`, the true zero needs spin
  parallel to the orbital angular momentum), the effective STED PSF and the
  square root law; pixelated Gaussian spots, centroid, least squares and
  Poisson maximum likelihood localization, Mortensen's precision formulas
  (notebook 314, super-resolution microscopy)
- `fluorescence`: new, tested: fluorescence microscopy. Model dye spectra
  and interference filters, absorption cross sections, excitation and
  saturation of a two-level emitter, photons before bleaching, collection
  efficiency of an objective, pixel SNR with read and excess noise, and
  widefield images of several planes with defocused PSFs; checked against
  the saturation and collection formulas, the Airy zero and power
  conservation (notebook 311, fluorescence microscopy)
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
- `lensless`: new, tested: lensless imaging; the pinhole camera
  (Rayleigh's optimum pinhole, the exact on-axis Fresnel intensity behind a
  hole, geometric and diffraction blur), coded apertures (MURAs of prime
  order 4m + 1 and their decoders, the periodic shadow model, decoding by
  correlation, Fenimore's signal-to-noise ratio against a single hole), and
  the diffuser camera (PSF of a point source behind any mask by wave
  propagation, the focal length of the bumps of a random phase plate, the
  shift and 1 + z/u scaling of the PSF, Wiener deconvolution and ADMM with
  total variation, positivity and a cropped sensor) (notebook 536, lensless imaging)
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
- `wavefront_shaping`: new, tested: focusing through scattering media;
  random phase screens, SLM segments, transmission matrices of any linear
  propagator (segment by segment), phase conjugation for full, phase-only,
  P-level and binary amplitude modulation with the enhancement and its
  theoretical value, Vellekoop's feedback algorithms (stepwise and
  continuous sequential, random partitioning), the phase-stepping TM
  measurement against a reference (canonical or Hadamard basis), a
  weighted Gerchberg-Saxton loop through the TM (built on `ifta`), random
  unitaries and the Marchenko-Pastur law (notebook 535, wavefront shaping)
