# Illumination, radiometry and cameras

The tier of each module is in {doc}`../modules`, every class and function in
{doc}`../api/index`.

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
- `bsdf`: new, tested: scatter distributions in direction cosine space;
  Lambertian, Gaussian and ABg (Harvey) BSDFs and their mixtures, total
  integrated scatter against the incidence angle, sampling and pdfs;
  checked against numerical integration
  (notebook 440, non-sequential ray tracing)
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
- `colour`: new, tested: CIE 1931 colour matching functions (analytic fit
  of Wyman, Sloan and Shirley), XYZ and sRGB of spectra, black body spectra;
  chromaticity x, y and u', v', the Planckian locus, correlated colour
  temperature and Duv, CIELAB and Delta E*ab, Bradford and von Kries
  chromatic adaptation (notebook 601, colour and colorimetry)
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
