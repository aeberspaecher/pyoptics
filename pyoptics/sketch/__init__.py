"""Schematic drawings of optical layouts with matplotlib: thin lenses, stops,
prisms, mirrors, detectors and paraxial rays, and ready-made sketches of
microscopes, interferometers, wavefront sensors and other setups of the
example notebooks.

The drawings are 2D meridional sections with the optical axis along the
horizontal coordinate z and the height y vertical, in arbitrary layout
units. Rays are traced paraxially through thin lenses (paraxial_ray()), so
conjugate planes, foci and parallel beams in the sketches are where they
belong; the proportions are chosen for clarity, not taken from real
instruments.

Primitives (all draw onto a given matplotlib Axes):

- lens(), stop(), plane(), prism(), mirror(), detector(), point_source(),
  polarizer(), label(): optical elements and annotations.
- paraxial_ray(), draw_ray(): trace a ray through a sequence of thin lenses
  (in either direction along z) and draw it.

Microscope sketches used by the example notebooks 300 (Abbe image formation), 310 (phase contrast and DIC), 312 (confocal microscopy) and 315 (Fourier ptychography):

- koehler_microscope(): a transmitted light microscope with Köhler
  illumination, the illumination and image forming ray paths and the two
  sets of conjugate planes.
- abbe_4f(): Abbe's picture of image formation, diffraction orders of a
  grating focused in the back focal plane, optionally filtered.
- phase_contrast_microscope(): condenser annulus and phase ring, direct and
  diffracted light.
- dic_microscope(): polarizer, Nomarski prisms, sheared beams, analyzer.
- confocal_microscope(): laser scanning confocal microscope with dichroic
  mirror and pinhole, in-focus and out-of-focus emission.
- fpm_microscope(): LED array microscope for Fourier ptychography with a
  bright field and a dark field LED.

Primitives for folded layouts: rotated_lens(), rotated_detector(),
beam_splitter(), laser(), sphere(), lenslet_array(), band() (a beam between
two edge rays), arrow(), wavefront().

Setup sketches for the other example notebooks:

- fold_mirror(): coated 45° fold mirror with s and p (notebook 203, coated laser mirror).
- twyman_green(): Twyman-Green interferometer with a PZT phase shifter
  (notebook 500, interferometry).
- fizeau_interferometer(): Fizeau interferometer with a transmission
  sphere, confocal and cat's eye positions (notebook 502, radius interferometer).
- fizeau_flat_test(): Fizeau interferometer testing a flat with ripple and
  the plane the camera images; ripple_in_cavity(): the ripple's phase and
  intensity along the cavity (notebook 506, measuring polishing errors).
- photothermal_cpi(): photothermal common-path interferometry, a chopped
  pump crossing a probe in an absorbing sample, with pinhole, photodiode
  and lock-in (notebook 507, photothermal common-path interferometry).
- cgh_null_test(): a CGH null test of a concave asphere in the beam of a
  transmission sphere, the diffraction orders of the tilt carrier or the
  alignment zones (notebook 503, CGH null testing of aspheres).
- shack_hartmann_sensor(), phase_diversity_setup(): two ways to measure a
  lens (notebook 510, Shack-Hartmann vs phase diversity).
- holography_setup(): off-axis digital holography, lensless or with a
  microscope (notebooks 530 (digital holography) and 531 (holographic microscopy)).
- krf_illuminator(): the KrF illuminator with its pupil and field planes
  (notebook 823, KrF illuminator).
- mla_illuminator(): a laser illuminator with an angle generator and a
  microlens array integrator (notebook 826, microlens homogenizers and
  étendue).
- spatial_filter(): beam expander with a pinhole that removes a ghost
  (notebook 452, Gaussian beam decomposition).
- vortex_interferometer(): Mach-Zehnder with a spiral phase plate, with a
  tilted or a spherical reference wave; mode_converter(): the pi/2
  cylindrical lens converter between HG and LG modes (notebook 116, optical vortices).
- axicon_bessel(): an axicon makes a Bessel zone, an obstacle in it casts a
  short shadow (notebook 115, Bessel and Airy beams).
- cubic_phase_airy(): a cubic phase plate and a lens make an Airy beam,
  whose rays touch a parabolic caustic (notebook 115, Bessel and Airy beams).
- young_extended_source(), vcz_setup(), stellar_interferometer(),
  michelson_interferometer(), hbt_interferometer(): Young's double pinhole
  with an extended source, the van Cittert-Zernike theorem, Michelson's
  stellar interferometer, a Michelson interferometer for temporal coherence
  and a Hanbury Brown-Twiss intensity interferometer (notebook 121, coherence and stellar interferometry).
- fibre_types(), fibre_acceptance(), skew_ray_end_view(): step-index,
  graded-index and single-mode fibres with their profiles and rays, the
  acceptance cone and a skew ray seen along the axis (notebook 721, light in a fibre);
  slab_transverse_resonance(): the ray picture of a slab mode (notebook
  722, fibre modes); dispersion_mechanisms(): intermodal, chromatic and polarization
  mode dispersion (notebooks 723 (dispersion in fibres) and 724 (pulse broadening)); fibre_bragg_grating(): a
  grating in the core with its spectra (notebook 725, fibre Bragg gratings); fibre_link(): a
  basic intensity modulated link (notebook 726, fibre link).
- field_tracing_chain(), propagation_operators(), ball_lens_handover(),
  mach_zehnder_defect(), babinet_split(): a field tracing chain as a product
  of operators, what each free-space operator does, rays through a ball lens
  handing over to waves at the caustic, a Mach-Zehnder interferometer with
  a small defect, and Babinet's principle (notebook 460, field tracing).
- lpia_principle(), relief_grating_orders(), rod_lens_lpia_chain(),
  lpia_output_plane(), plano_convex_orientation(): a structured interface in
  the thin element and in the local plane interface approximation, a relief
  grating and its orders, the LPIA chain through a rod lens, where to put
  the output plane behind a focusing surface, and the two orientations of a
  plano-convex lens (notebook 462, local plane interface approximation).
- polishing_layout(): a bonnet tool on an asphere and its removal spot,
  raster and spiral tool paths, the ripple of overlapping tracks and the
  turned-down edge under an overhanging tool (notebook 414,
  polishing errors).
- mode_decomposition(): a source as modes traced one by one and added
  incoherently or, for a pulse, coherently; multimode_fibre(): a
  multimode beam, its embedded Gaussian and a single-mode fibre;
  led_behind_collimator(): an LED die in the focal plane of a collimator,
  the tilted plane waves of its emitters on a screen; young_broadband():
  Young's double slit in broadband light
  (notebook 461, source models in field tracing).
- fox_li_unfolded(): the Fox-Li iteration as a row of apertures;
  aperture_selection(): an aperture that clips TEM01 more than TEM00;
  thermal_lens_resonator(): plane mirrors and a rod with a thermal lens;
  unstable_resonator(): a positive-branch confocal unstable resonator and
  its output beam (notebook 701, laser resonator modes).
- eyepiece_layout(): an eyepiece behind a telescope objective, the
  eyepiece traced backwards from the eye pupil, and the exit pupil with
  pupil aberration (notebook 431, eyepieces).
- binocular_layout(): a Keplerian telescope, a Porro binocular and a roof
  prism binocular with its Schmidt–Pechan prism
  (notebook 432, binoculars and erecting prisms).
- diode_collimator(), fibre_coupling(): an astigmatic laser diode with an
  aspheric collimator and a focusing lens, and a Gaussian beam focused into
  a single-mode fibre by a spherical lens or an asphere (notebook 463, field tracing applications).
- resonator_unfolded(): a two mirror resonator and the same resonator
  unfolded into a periodic lens guide, one ray through both;
  resonator_types(): plane-parallel, plane-concave, confocal and
  concentric resonators with their eigenmodes, phase fronts and centres of
  curvature; folded_resonator(): a three mirror resonator folded at a
  concave mirror, tangential and sagittal planes (notebook 111, ABCD matrices).
- rainbow_observer(): sun behind the observer, the rain, the antisolar
  point and the cones of the primary and secondary bow (notebook 906, rainbows and glories).
- glory_aircraft(): the glory and the cloud bow around the shadow of an
  aircraft on a cloud deck (notebook 906, rainbows and glories).
- twinkling_star(): starlight through turbulent layers, shadow bands at
  the ground, an eye and a telescope; adaptive_optics_system(): telescope,
  deformable mirror, dichroic, Shack-Hartmann sensor, science camera and
  the real-time loop (notebook 903, twinkling stars and AO).
- wavefront_shaping_setup(): an SLM imaged onto a diffuser, a thick slab or
  a multimode fibre, a camera behind it and the feedback loop, optionally
  with the flat reference frame for measuring the transmission matrix
  (notebook 535, wavefront shaping).
- foucault_tester(): the Foucault knife-edge (or wire, or Ronchi) test of
  a concave mirror at its centre of curvature; schlieren_system(): a lens
  type Toepler schlieren system with a slit source and a knife edge, and a
  direct shadowgraph (notebook 511, Schlieren and knife-edge).
- sim_microscope(), sted_microscope(): structured illumination with a
  grating and an order mask, and a STED microscope with a vortex plate,
  dichroic mirrors and a pinhole (notebook 314, super-resolution microscopy).
- grin_rod_imaging(): sine rays in a GRIN rod, inverted and upright
  images at half and full pitch; road_mirage(): direct and bent rays from
  a car to the eye over a hot road, the inverted image (notebook 409, GRIN optics).
- lensless_camera(): a pinhole camera, a coded aperture camera and a
  diffuser camera (notebook 536, lensless imaging).
- oct_setup(): a time-domain and a spectral-domain optical coherence
  tomograph with a layered sample (notebook 505, OCT).
- optical_tweezers(): laser, beam expander overfilling a water immersion
  objective, sample chamber with a bead, condenser and quadrant photodiode;
  ashkin_rays(): two rays refracted by a sphere near the focus and the
  forces they exert; momentum_balance(): the force from the momentum flux
  through a sphere far away (notebook 316, optical tweezers).
- pulse_through_lens(): a pulse through a singlet lags behind the phase
  front, most on the axis (Bor's pulse-front delay), not through an
  achromat; pulse_front_tilt(): the tilted pulse front behind a prism or a
  grating (notebook 117, ultrashort pulses).
- approximation_map(): the levels of approximation from Maxwell's
  equations to rays and Fraunhofer diffraction and the modules for each;
  sign_conventions(): axes, radii, thicknesses, ray and field angles and
  the two mirror conventions; diffraction_geometry(): the Rayleigh-Sommerfeld
  integral; eikonal_wavefronts(): wavefronts of constant optical path and
  the rays normal to them (notebook 000, foundations and conventions).
- sine_herschel_conditions(): a lens that images an axial point and its
  neighbour in the object plane (sine condition) or on the axis (Herschel
  condition), with the path differences of one ray (notebook 403, sine and Herschel conditions).
- phase_space_portraits(): a strip source through free space, a singlet
  and a glass rod, and the phase space behind each; liouville_lens(): field
  and NA through a reducing lens; burning_glass(): the paraxial ideal lens
  and a hyperbolic lens in sunlight; etendue_diffuser(): a diffuser at and
  behind the waist of a Gaussian beam; light_pipe_images(): a light pipe
  unfolded into mirror copies (notebook 603, étendue).
- cpc_edge_rays(): the compound parabolic concentrator, its tilted
  parabolas, foci and edge rays, also truncated or dielectric;
  cpc_skew_ray(): a skew ray in a 3D CPC seen along the axis;
  cpc_secondary(): a CPC secondary in the focus of a lens (notebook 604, nonimaging concentrators).
- koehler_critical(): a microscope illuminator, the filament imaged into
  the aperture diaphragm (Köhler) or the field diaphragm (critical)
  (notebook 605, Köhler and critical illumination).
- fly_eye_homogenizer(): one or two lenslet arrays and a condenser that
  overlap the channels into a flat field, with a tilted input (notebook
  606, homogenizers); the rod integrator is light_pipe_images().
- speckle_formation(): laser light on a rough surface, one resolution cell
  imaged into one grain; speckle_diversity(): polarization, wavelength and
  angle (moving diffuser) diversity; laser_projector(): illumination and
  observation apertures of a projector and a viewer (notebook 607, speckle reduction).
- led_above_plane(): one or several LEDs above a plane and their
  irradiance; photometric_distance(): a Lambertian disk and the inverse
  square law; led_collimator(): a lens, a paraboloid and both together
  in front of an LED (notebook 608, LED optics).
- beam_shaping_ray_map(): equal power strips of a Gaussian mapped onto a
  flat top; flattop_beam_shaper(): the two-lens refractive Gaussian to
  flat-top shaper; freeform_projection(): a plano-freeform lens that
  projects an image (notebook 609, freeform beam shaping).
- bokeh_formation(): blur disks of a background and a foreground point
  around a sharp subject; spherical_aberration_bokeh(): bright and soft
  edged blurs on the two sides of an undercorrected focus;
  cats_eye_vignetting(): an oblique beam cut by the front and rear rims
  and the cat's eye pupil; rippled_asphere(): onion rings from a surface
  ripple; apodized_lens(): a graded filter at the stop and the soft blur
  it gives (notebook 611, bokeh).
- iris_diffraction(): a plane wave through a lens and its iris, and the
  star in the focal plane; iris_spikes(): which spike comes from which
  blade, 2n spikes for odd n and n for even n; rounded_iris(): rounded
  blades as arcs and the fans they make; iris_stop_down(): a rounded iris
  at three F-numbers and the stars it makes; sunstar_scene(): the Sun
  imaged through a stopped down lens (notebook 612, sunstars).
- ghost_reflections(): a double reflection ghost path in a lens;
  ar_coating_layers(): an antireflection multilayer and its interfering
  reflections; ghost_focus(): near-focused and defocused ghosts;
  flare_scene(): ghosts on the line through the Sun and the centre of the
  frame (notebook 613, flare and ghosts).
- pixel_sampling(): pixels integrating a fine sine and the alias they
  report; bayer_cfa(): the Bayer mosaic and its chrominance carriers in the
  frequency plane; olpf_plates(): two birefringent plates and a quarter
  wave plate splitting a ray into four; microlens_pixels(): microlenses
  focusing the light of the lens onto photodiodes, on and off the axis
  (notebook 610, the sensor).
- depth_of_field(): the blur of a near and a far point and the depth of
  field; defocus_and_diffraction(): geometric blur and Airy disk against
  the aperture; scheimpflug_hinge(): a tilted lens, the Scheimpflug line
  and the hinge line; dof_wedge(): the wedge of sharp focus of a tilted
  lens (notebook 614, depth of field and tilt-shift).
- plenoptic_camera(): main lens, microlens array and sensor of a light
  field camera; subaperture_parallax(): pixels at the same place under the
  microlenses form a view, out of focus points move between views;
  light_field_refocus(): refocusing on a virtual sensor; plenoptic_tradeoff():
  positions against directions on the same sensor (notebook 616, light field camera).
- coronagraph_layout(): telescope, focal plane mask (occulting disk or
  vortex), Lyot stop and camera, with the starlight that the mask throws
  to the rim of the pupil image and the planet light that passes
  (notebook 904, coronagraphs).
- telescope_layout(): Newtonian (paraboloid and flat diagonal), Cassegrain
  or Ritchey-Chrétien (concave primary with a hole, convex secondary) and
  Schmidt camera (corrector plate at the centre of curvature of a
  spherical mirror, curved focal surface) (notebook 900, telescope zoo).
- segment_phasing_layout(): a segmented primary with a pistoned segment
  imaged onto a pupil mask, a grism and a detector with dispersed fringes
  (coarse phasing), or weak lenses and defocused images for phase
  retrieval (fine phasing) (notebook 901, segmented mirrors).
- lensing_geometry(): observer, lens and source planes of a gravitational
  lens with the two images of a point mass, the angles beta, theta and
  alpha and the distances D_l, D_s, D_ls; or (ring=True) a source behind
  the lens seen as an Einstein ring (notebook 905, Einstein rings).
- echelle_layout(): slit, collimator, echelle, cross-disperser, camera and
  the echellogram of stacked orders; or (kind="grooves") the right-angle
  grooves of an echelle in Littrow with theta_B, d and the facet width
  (notebook 914, echelle spectrograph).
- adc_layout(): atmospheric refraction of a star above the curved Earth,
  blue lifted more than red; or (kind="adc") two counter-rotating Amici
  prisms and the vector sum of their dispersions (notebook 902, atmospheric dispersion corrector).
- zoom_cams(): a four-group zoom lens drawn at three zoom positions with
  the cam curves of the variator and the compensator
  (notebook 435, zoom lenses).
- manipulator_layout(): the motions of a lens that matter, a surface turning
  about its centre of curvature, a leaf spring guide, a bent element,
  rotating astigmatic plates and an Alvarez pair; lens_mount_layout(): the
  rim of a lens on bipods, blades, silicone or seats and springs
  (notebooks 419, lens mounts, and 470, lens manipulators).
- qbfs_geometry(): an asphere, its best fit sphere through vertex and rim
  and the departure measured along the normal of the sphere
  (notebook 420, Forbes Q aspheres).
- progressive_lens_layout(): the zones of a progressive spectacle lens
  seen from the front (distance zone, corridor, near zone, astigmatic
  flanks, fitting cross and prism reference point), or (view="side") the
  eye turning about its centre of rotation to look into the distance and
  down through the corridor to a page at 40 cm
  (notebook 434, progressive spectacle lenses).
- fresnel_zones(): the Fresnel zones of an opening seen from a point on
  the axis, and the Fresnel number (notebook 100, free-space propagation).
- iso_caustic(): a beam caustic with the waist, the Rayleigh length, the
  divergence and the ISO 11146 measurement planes (notebook 112, beam quality).
- tir_beam_shifts(): a beam at total internal reflection with its
  Goos-Hänchen shift and evanescent field, and frustrated total internal
  reflection across a gap (notebook 202, stacks as transfer functions).
- imaging_pupil(): a point imaged through a 4f system with a pupil, the
  wavefront error in the pupil and the PSF
  (notebooks 302 (imaging and Zernikes) and 303 (PSF, MTF and Strehl));
  otf_overlap(): the OTF as the
  overlap of two shifted pupils, and the MTF (notebook 303, PSF, MTF and Strehl).
- alternating_projections(): ER/HIO phase retrieval and Gerchberg-Saxton
  as projections between two planes
  (notebooks 532 (phase retrieval) and 534 (IFTA beam shaping));
  doe_beam_shaper(): a laser, a phase-only element and a lens with the
  target in the focal plane (notebook 534, IFTA beam shaping);
  tie_planes(): a phase object and the intensity in front of, in and
  behind focus (notebook 533, TIE); source_pupil_orders(): diffraction
  orders of dense lines in the pupil for two source points
  (notebook 830, source optimization).
- shg_phase_matching(): wave vectors and the harmonic along the crystal,
  phase matched, mismatched and quasi-phase matched
  (notebook 710, second harmonic generation and phase matching);
  parametric_processes(): energy and momentum of photon splitting and a
  singly resonant OPO
  (notebook 711, parametric amplification and OPOs);
  kerr_self_focusing(): a beam that writes its own lens
  (notebook 712, Kerr effect and self-focusing).
- dispersion_broadening(): a short pulse that leaves a fibre long and
  chirped (notebook 724, pulse broadening); spm_chirp(): the SPM chirp,
  the opposite chirp of anomalous dispersion and the soliton
  (notebook 727, SPM and solitons in fibres).
- high_na_focus(): the field of tilted rays behind an aplanatic lens and
  its z component (notebook 104, vectorial diffraction); tilted_plane():
  a beam cut by a rotated plane with its own axes
  (notebook 102, tilted planes); wpm_slices(): an index distribution cut
  into slices with the local k_z
  (notebook 105, wave propagation method); gaussian_beam():
  waist, Rayleigh length, wavefronts and divergence
  (notebook 110, Gaussian beams).
- layer_stack(): partial reflections in a thin film stack
  (notebook 201, layer stacks); mask_models(): the Kirchhoff, film,
  boundary layer and rigorous mask models side by side
  (notebook 811, mask models compared).
- fdtd_cell(): a periodic FDTD cell with Bloch boundaries, PML, source and
  monitors (notebooks 222 (FDTD periodic structures) and
  812 (FDTD mask for lithography)), or a closed cell with a TFSF box around
  a scatterer (notebook 225, 3D FDTD and nanojet).
- fresnel_interface(): the plane of incidence with the incident, reflected
  and transmitted rays, their angles and the s and p directions
  (notebook 200, interfaces and thin films).
- kretschmann(): surface plasmon resonance with a prism and a gold film
  (notebook 221, FDTD metals and plasmons).
- yee_grid(): the staggered Yee grid of the 2D FDTD and the leapfrog in
  time (notebook 220, FDTD basics).
- lithography_scanner(): laser, illuminator, slit, reticle, 4x projection
  lens and wafer, with the scan directions (notebooks 800 (vectorial imaging in lithography) to 822 (telecentricity across the slit)).
- tcc_overlap(): the transmission cross coefficient as the overlap of two
  shifted pupils within the source (notebook 802, Hopkins imaging and SOCS).
- mask_making_layout(): the mask process (write, develop, etch), electron
  scattering and the double Gaussian PSF, corner rounding, the chain from
  drawn CD to wafer CD and the two writes of an alternating PSM
  (notebook 816, mask making effects).
- mask_3d(): a thin mask against a mask whose absorber is about a
  wavelength thick: shadowing and blurred, shifted edges (notebooks 810 (rigorous mask),
  811 (mask models compared), 812 (FDTD mask for lithography)).
- waveguide_combiner(): a diffractive waveguide combiner seen from the
  side (in-coupler, total internal reflection, out-coupler replicating the
  pupil) and from the front (in-coupler, fold grating and out-coupler with
  their grating vectors) (notebook 920, AR waveguide combiners);
  volume_grating_layout(): a thick transmission or reflection volume
  grating at the Bragg angle with its wave vector triangle (notebook 921,
  volume holographic gratings); pancake_lens(): the polarization folded VR
  lens with its three passes and the ghost (notebook 922, pancake lenses);
  hud_layout(): a windshield head-up display and the double image of the
  windshield's two surfaces (notebook 923, head-up displays).
- lidar_layout(): a pulsed time-of-flight LiDAR in sunlight and an FMCW
  LiDAR with its local oscillator and balanced receiver (notebooks
  930, time-of-flight LiDAR, and 931, FMCW LiDAR); beam_scanner(): galvo
  mirrors, a polygon, a resonant MEMS mirror, an optical phased array
  and Risley prisms (notebook 932, beam scanning); scan_lens_layout(): a
  laser processing head, an F-theta and a telecentric scan lens and the
  two galvo pivots unfolded (notebook 433, scan lenses); hybrid_lens_layout():
  the colour of refractive, diffractive and hybrid lenses, the zones of a
  kinoform, its Sweatt model and its diffraction orders (notebook 422,
  hybrid diffractive lenses);
  structured_light_layout(): a laser triangulation sensor, fringe
  projection and a dot projector with its camera
  (notebook 933, triangulation and structured light).
- crystal_optics_layout(): double refraction in calcite, a Glan-Taylor
  and a Wollaston prism, a Faraday isolator
  (notebook 211, crystal optics); modulator_layout(): a Pockels cell, a Mach-Zehnder modulator
  (notebook 212, electro-optic modulators), a nematic cell and a twisted
  nematic cell (notebook 213, liquid crystals), an acousto-optic modulator
  and tunable filter (notebook 214, acousto-optics).
- laser_layout(): three and four level schemes and a diode pumped laser
  (notebook 700, laser fundamentals), Q switched and mode-locked cavities
  (notebook 702, Q-switching and mode-locking) and a laser diode chip
  (notebook 703, laser diodes).
- litho_stochastics_layout(): photon shot noise, acid and quencher in the
  resist, line edge and width roughness with the edge PSD, contact holes
  with missing and merged ones, flare from a rough lens surface and the
  focus spread from the laser bandwidth and the stage
  (notebook 832, litho stochastics, flare and focus blur).
- image_placement(): nominal and real image point, and the image shift of
  a tilted cone through focus (notebook 404, magnification, distortion and
  telecentricity); energetic_telecentricity(): a cone whose light is
  brighter on one side, its chief ray and its centroid (notebook 822,
  telecentricity across the slit).
- edge_library_mask(): rigorous near field, Kirchhoff step and the stored
  edge corrections (notebook 815, quasi-rigorous mask model).
- carpet_cloak_map(): the virtual flat mirror and the physical bump with
  their coordinate grids (notebook 233, carpet cloak).
- pancake_states(): the polarization states on the three passes of a
  pancake lens (notebook 922, pancake lenses).
- twisted_beam(): simple astigmatic and twisted beams along z (notebook
  112, beam quality).
- tolerance_chain(): from lens tolerances to wafer yield (notebook 824,
  lens tolerances and wafer yield).
- unrolled_solver(): half-quadratic splitting unrolled into K trained
  steps (notebook 307, image restoration and PSF deconvolution).
- stage_metrology(): heterodyne interferometer and grating encoder
  (notebook 508, displacement interferometry and encoders).
- dbo_target(): two biased pads of stacked gratings and their first
  orders (notebook 522, diffraction-based overlay).
- surface_scatter_geometry(): rough surface, one grating component and
  the shape of the BSDF (notebook 442, surface scatter and BSDF).
- roughness_instruments(), bandlimited_roughness(),
  tip_dilation_geometry(), profile_across_map(): four instruments that
  measure roughness and the band each sees, one surface in two bands, the
  image of a scanning probe as the dilation by its tip, and a profile
  across an areal map (notebook 514, roughness metrology).
- light_sheet_layout(): a light sheet with its detection objective, and
  one- against two-photon excitation of a focus (notebook 313, light-sheet
  and two-photon microscopy).
- ice_crystal_paths(): the 60° and 90° prisms of a hexagonal ice crystal
  with rays at minimum deviation (notebook 907, ice crystal halos).
- oscillator_models(): a bound electron on a spring, free electrons
  between collisions and a causal response (notebook 002, optical
  constants and Kramers-Kronig).
- aperture_diffraction(): a screen with an aperture, the quantities of the
  diffraction integrals and the regimes along the axis (notebook 106,
  diffraction integrals compared).
- grating_orders(): grating orders and a blazed grating (notebook 107,
  diffraction gratings).
- two_beam_setups(): Young's double slit and a Michelson interferometer
  (notebook 120, two-beam interference).
- four_f_system(): the 4f system with a Fourier filter (notebook 301, 4f
  systems and spatial filtering).
- stops_and_pupils(): a two-lens system with its stop, pupils and field
  stop (notebook 401, stops, pupils and vignetting).
- rib_waveguide(): a rib waveguide and the two steps of the effective
  index method (notebook 720, slab waveguides).
- mie_geometry(): a plane wave scattered by a sphere, the scattering angle
  and the two polarizations S1 and S2 (notebook 234, Mie scattering).
- achromat_doublet(): the colour of a singlet and the cemented crown-flint
  achromat (notebook 430, designing an achromat by hand).
- hbt_and_homodyne(): the Hanbury Brown and Twiss setup and balanced
  homodyne detection (notebook 740, antibunching and squeezed light).
- multiphoton_interference(): the two cancelling paths of the
  Hong-Ou-Mandel effect and three photons in a multiport (notebook 741,
  multiphoton interference).
- bb84_setup(): a BB84 link with polarization encoding, a fibre and
  Bob's passive basis choice (notebook 742, quantum key distribution).
- pulse_measurement_setups(): a noncollinear SHG autocorrelator or FROG
  and a SPIDER setup (notebook 118, measuring ultrashort pulses).
- metalens_pillars(): a nanopillar unit cell and a metalens in cross
  section (notebook 235, metasurface lenses).
- fluorescence_basics(): a Jablonski diagram and the epi-fluorescence
  filter cube (notebook 311, fluorescence microscopy).
- frequency_comb_f2f(): the comb of modes n f_rep + f_ceo and the f-2f
  beat (notebook 704, frequency combs).

text_scale() is a context manager that enlarges the labels of a sketch,
for wide layouts that are shown scaled down.

Importing this module does not change matplotlib's settings; matplotlib is
imported when a function is called.

References
----------
A. Köhler, "Ein neues Beleuchtungsverfahren für mikrophotographische
Zwecke", Z. wiss. Mikrosk. 10, 433-440 (1893).

M. Born and E. Wolf, "Principles of Optics", 7th ed., Cambridge University
Press (1999), section 8.6 (phase contrast).

D. Malacara (ed.), "Optical Shop Testing", 3rd ed., Wiley (2007), chapters 2
(Fizeau) and 14 (phase shifting).

J. Durnin, J. J. Miceli and J. H. Eberly, "Diffraction-free beams", Phys.
Rev. Lett. 58, 1499-1501 (1987).

G. A. Siviloglou, J. Broky, A. Dogariu and D. N. Christodoulides,
"Observation of accelerating Airy beams", Phys. Rev. Lett. 99, 213901
(2007).

J. Mertz, "Introduction to Optical Microscopy", 2nd ed., Cambridge
University Press (2019).

D. B. Murphy and M. W. Davidson, "Fundamentals of Light Microscopy and
Electronic Imaging", 2nd ed., Wiley-Blackwell (2012).

I. M. Vellekoop and A. P. Mosk, "Focusing coherent light through opaque
strongly scattering media", Opt. Lett. 32, 2309-2311 (2007).

G. S. Settles, "Schlieren and Shadowgraph Techniques", Springer (2001).
"""

__all__ = ["manipulator_layout", "lens_mount_layout", "lens", "stop", "plane", "prism", "mirror", "detector", "point_source",
           "polarizer", "label", "paraxial_ray", "draw_ray", "koehler_microscope",
           "abbe_4f", "phase_contrast_microscope", "dic_microscope",
           "confocal_microscope", "fpm_microscope", "rotated_lens", "rotated_detector",
           "beam_splitter", "laser", "sphere", "lenslet_array", "band", "arrow", "wavefront",
           "twyman_green", "fizeau_interferometer", "fizeau_flat_test", "ripple_in_cavity", "photothermal_cpi", "shack_hartmann_sensor",
           "phase_diversity_setup", "holography_setup", "fold_mirror", "krf_illuminator", "mla_illuminator",
           "spatial_filter", "vortex_interferometer", "mode_converter",
           "axicon_bessel", "cubic_phase_airy", "young_extended_source", "vcz_setup",
           "stellar_interferometer", "michelson_interferometer", "hbt_interferometer",
           "rainbow_observer", "glory_aircraft", "twinkling_star", "adaptive_optics_system",
           "wavefront_shaping_setup", "foucault_tester", "schlieren_system",
           "sim_microscope", "sted_microscope",
           "grin_rod_imaging", "road_mirage", "lensless_camera", "oct_setup", "optical_tweezers", "ashkin_rays",
           "momentum_balance", "pulse_through_lens", "pulse_front_tilt",
           "approximation_map", "sign_conventions", "diffraction_geometry", "eikonal_wavefronts",
           "phase_space_portraits", "liouville_lens", "burning_glass", "etendue_diffuser",
           "light_pipe_images", "cpc_edge_rays", "cpc_skew_ray", "cpc_secondary", "koehler_critical",
           "fly_eye_homogenizer", "speckle_formation", "speckle_diversity", "laser_projector",
           "led_above_plane", "photometric_distance", "led_collimator",
           "beam_shaping_ray_map", "flattop_beam_shaper", "freeform_projection",
           "bokeh_formation", "spherical_aberration_bokeh", "cats_eye_vignetting",
           "rippled_asphere", "apodized_lens", "iris_diffraction", "iris_spikes", "rounded_iris",
           "iris_stop_down", "sunstar_scene", "ghost_reflections", "ar_coating_layers", "ghost_focus",
           "flare_scene", "pixel_sampling", "bayer_cfa", "olpf_plates", "microlens_pixels",
           "depth_of_field", "defocus_and_diffraction", "scheimpflug_hinge", "dof_wedge",
           "plenoptic_camera", "subaperture_parallax", "light_field_refocus", "plenoptic_tradeoff",
           "coronagraph_layout", "telescope_layout", "segment_phasing_layout",
           "lensing_geometry", "echelle_layout", "sine_herschel_conditions", "adc_layout",
           "fresnel_interface", "kretschmann", "imaging_pupil", "otf_overlap",
           "fresnel_zones", "iso_caustic", "tir_beam_shifts",
           "high_na_focus", "tilted_plane", "wpm_slices", "gaussian_beam", "layer_stack",
           "mask_models", "fdtd_cell",
           "alternating_projections", "doe_beam_shaper", "tie_planes", "source_pupil_orders",
           "shg_phase_matching", "parametric_processes", "kerr_self_focusing",
           "dispersion_broadening", "spm_chirp", "yee_grid", "lithography_scanner", "tcc_overlap",
           "mask_3d", "field_tracing_chain", "propagation_operators", "ball_lens_handover",
           "mach_zehnder_defect", "babinet_split", "diode_collimator", "fibre_coupling",
           "fibre_types", "fibre_acceptance", "skew_ray_end_view", "slab_transverse_resonance",
           "dispersion_mechanisms", "fibre_bragg_grating", "fibre_link",
           "resonator_unfolded", "resonator_types", "folded_resonator",
           "spectrometer_layout", "fts_layout", "fabry_perot_layout", "absorption_layout",
           "imaging_spectrometer_layout", "waveguide_combiner", "volume_grating_layout",
           "pancake_lens", "hud_layout", "zoom_cams", "qbfs_geometry",
           "progressive_lens_layout", "lidar_layout", "beam_scanner", "scan_lens_layout",
           "structured_light_layout", "crystal_optics_layout", "modulator_layout", "laser_layout",
           "hybrid_lens_layout", "litho_stochastics_layout", "mask_making_layout", "mode_decomposition",
           "multimode_fibre", "led_behind_collimator", "young_broadband", "fox_li_unfolded",
           "aperture_selection", "thermal_lens_resonator", "unstable_resonator", "eyepiece_layout",
           "binocular_layout", "text_scale", "image_placement", "energetic_telecentricity", "edge_library_mask", "carpet_cloak_map", "pancake_states", "twisted_beam", "tolerance_chain", "unrolled_solver", "stage_metrology", "dbo_target", "surface_scatter_geometry", "roughness_instruments", "bandlimited_roughness", "tip_dilation_geometry", "profile_across_map", "light_sheet_layout", "ice_crystal_paths", "oscillator_models", "aperture_diffraction", "grating_orders", "two_beam_setups", "four_f_system", "stops_and_pupils",
           "rib_waveguide", "mie_geometry", "achromat_doublet", "hbt_and_homodyne",
           "multiphoton_interference", "bb84_setup",
           "pulse_measurement_setups", "metalens_pillars",
           "fluorescence_basics", "frequency_comb_f2f"]

from ._primitives import (
    GLASS,
    EDGE,
    METAL,
    ILLUMINATION,
    IMAGING,
    EXCITATION,
    EMISSION,
    STRAY,
    _patches,
    lens,
    stop,
    plane,
    prism,
    mirror,
    detector,
    point_source,
    polarizer,
    label,
    paraxial_ray,
    draw_ray,
    _TEXT_SCALE,
    text_scale,
    _finish,
    koehler_microscope,
    abbe_4f,
    phase_contrast_microscope,
    dic_microscope,
    confocal_microscope,
    fpm_microscope,
)
from ._instruments import (
    LASER,
    REFERENCE,
    TEST,
    _transform,
    _local_to_data,
    _side_label,
    rotated_lens,
    rotated_detector,
    beam_splitter,
    laser,
    sphere,
    lenslet_array,
    band,
    arrow,
    wavefront,
    _expander,
    twyman_green,
    fizeau_flat_test,
    ripple_in_cavity,
    fizeau_interferometer,
    cgh_null_test,
    _lens_under_test,
    shack_hartmann_sensor,
    phase_diversity_setup,
    holography_setup,
    fold_mirror,
    _fold,
    krf_illuminator,
    mla_illuminator,
    spatial_filter,
    _spiral_plate,
    _profile_image,
    vortex_interferometer,
    mode_converter,
    axicon_bessel,
    cubic_phase_airy,
    STAR,
    STAR2,
    _fringe_curve,
    young_extended_source,
    vcz_setup,
    stellar_interferometer,
    michelson_interferometer,
    hbt_interferometer,
    SUN,
    BOW_RED,
    BOW_VIOLET,
    _sun,
    _person,
    rainbow_observer,
    PCI_PUMP,
    PCI_PROBE,
    photothermal_cpi,
    glory_aircraft,
    _wavy,
    twinkling_star,
    adaptive_optics_system,
    _slm,
    wavefront_shaping_setup,
    _knife,
    _ronchi_bars,
    foucault_tester,
    _candle_plume,
    schlieren_system,
    _fold_down_slash,
    _fold_up_backslash,
    sim_microscope,
    sted_microscope,
    ROAD,
    HOT_AIR,
    grin_rod_imaging,
    road_mirage,
    lensless_camera,
    oct_setup,
    BEAD,
    _refract2d,
    _ray_through_sphere,
    optical_tweezers,
    ashkin_rays,
    momentum_balance,
    PULSE,
    PHASE_FRONT,
    pulse_through_lens,
    pulse_front_tilt,
)
from ._foundations import (
    _box,
    approximation_map,
    sign_conventions,
    diffraction_geometry,
    eikonal_wavefronts,
    SOURCE_COLORS,
    ABSORBER,
    _clip_x,
    _mirror_trace,
    _cpc_wall,
    _hyperbolic_lens,
    _lens_ray,
    _draw_hyperbolic_lens,
    _phase_axes,
    _phase_poly,
    phase_space_portraits,
    liouville_lens,
    burning_glass,
    etendue_diffuser,
    light_pipe_images,
    _cpc_walls,
    cpc_edge_rays,
    cpc_skew_ray,
    cpc_secondary,
    koehler_critical,
    _lens_at,
    fly_eye_homogenizer,
    SCREEN,
    _speckle_image,
    _gray_image,
    _rough_profile,
    _rough_screen,
    speckle_formation,
    speckle_diversity,
    laser_projector,
    LED_COLOR,
    _lobe,
    led_above_plane,
    photometric_distance,
    led_collimator,
    beam_shaping_ray_map,
    flattop_beam_shaper,
    freeform_projection,
    BACKGROUND_COLOR,
    FOREGROUND_COLOR,
    SUBJECT_COLOR,
    _blur_bar,
    bokeh_formation,
    spherical_aberration_bokeh,
    cats_eye_vignetting,
    rippled_asphere,
    apodized_lens,
    SPIKE_COLORS,
    _iris_outline,
    _star,
    iris_diffraction,
    iris_spikes,
    rounded_iris,
    iris_stop_down,
    sunstar_scene,
    GHOST_COLOR,
    ghost_reflections,
    ar_coating_layers,
    ghost_focus,
    flare_scene,
    BAYER_COLORS,
    pixel_sampling,
    bayer_cfa,
    olpf_plates,
    microlens_pixels,
    FOCUS_COLOR,
    depth_of_field,
    defocus_and_diffraction,
    scheimpflug_hinge,
    dof_wedge,
    VIEW_COLORS,
    _plenoptic_parts,
    _plenoptic_ray,
    plenoptic_camera,
    subaperture_parallax,
    light_field_refocus,
    plenoptic_tradeoff,
    STAR_COLOR,
    PLANET_COLOR,
    coronagraph_layout,
    _mirror_arc,
    _sag,
    telescope_layout,
    segment_phasing_layout,
    lensing_geometry,
    sine_herschel_conditions,
    echelle_layout,
    adc_layout,
)
from ._reviews import (
    fresnel_interface,
    kretschmann,
    yee_grid,
    lithography_scanner,
    tcc_overlap,
    mask_3d,
    radiance_geometry,
    cos4_law,
    FIELD_COLOR,
    WAVE_COLOR,
    RAY_COLOR,
    _operator_box,
    field_tracing_chain,
    propagation_operators,
    ball_lens_handover,
    mach_zehnder_defect,
    babinet_split,
    _plano_convex_ray,
    diode_collimator,
    fibre_coupling,
    CORE,
    CLADDING,
    FIBRE_EDGE,
    FIBRE_RAY,
    _fibre_body,
    _zigzag,
    fibre_types,
    fibre_acceptance,
    skew_ray_end_view,
    slab_transverse_resonance,
    dispersion_mechanisms,
    fibre_bragg_grating,
    fibre_link,
    _two_mirror_mode,
    _mode_wavefront,
    RESONATORS,
    resonator_types,
    resonator_unfolded,
    folded_resonator,
    _SPECTRUM,
    _arc_through,
    _sawtooth,
    _reflect,
    _circle_hit,
    _segment_hit,
    spectrometer_layout,
    fts_layout,
    fabry_perot_layout,
    absorption_layout,
    imaging_spectrometer_layout,
    AR_IMAGE,
    AR_WORLD,
    AR_GHOST,
    _eye_icon,
    waveguide_combiner,
    volume_grating_layout,
    pancake_lens,
    hud_layout,
)
from ._lens_design import (
    _negative_lens,
    zoom_cams,
    qbfs_geometry,
    progressive_lens_layout,
    NIR,
    LO_COLOR,
    _lidar_box,
    _pulse,
    lidar_layout,
    beam_scanner,
    scan_lens_layout,
    structured_light_layout,
    _beam_element,
    metrology_layout,
    _rotation_about,
    CRYSTAL,
    CRYSTAL_EDGE,
    LC_ROD,
    _pol_icon,
    _block,
    _ray,
    crystal_optics_layout,
    modulator_layout,
    PUMP,
    _level,
    _population,
    _mirror_block,
    laser_layout,
    _photon,
    detector_layout,
    HYBRID_COLORS,
    _kinoform_profile,
    _kinoform_plate,
    hybrid_lens_layout,
    LITHO_COLORS,
    _rough_edge,
    litho_stochastics_layout,
    MULTICONFIG_COLORS,
    multiconfig_layout,
    EUV_COLORS,
    euv_layout,
    mask_making_layout,
    _surface_hits,
    lpia_principle,
    lpia_output_plane,
    rod_lens_lpia_chain,
    plano_convex_orientation,
    relief_grating_orders,
    polishing_layout,
)
from ._sources import (
    _MODE_COLORS,
    _hg,
    _profile,
    _flow_box,
    mode_decomposition,
    multimode_fibre,
    led_behind_collimator,
    young_broadband,
    _transit_profile,
    fox_li_unfolded,
    aperture_selection,
    _lens_guide_mode,
    thermal_lens_resonator,
    unstable_resonator,
    eyepiece_layout,
    binocular_layout,
    imaging_pupil,
    otf_overlap,
    fresnel_zones,
    iso_caustic,
    tir_beam_shifts,
    _loop_box,
    alternating_projections,
    doe_beam_shaper,
    tie_planes,
    source_pupil_orders,
    GREEN,
    _sketch_curve,
    _time_axes,
    shg_phase_matching,
    parametric_processes,
    kerr_self_focusing,
    _chirped_pulse,
    dispersion_broadening,
    spm_chirp,
    high_na_focus,
    tilted_plane,
    wpm_slices,
    gaussian_beam,
    layer_stack,
    mask_models,
    _hatched_box,
    fdtd_cell,
)


from ._concepts import (
    image_placement,
    energetic_telecentricity,
    edge_library_mask,
    carpet_cloak_map,
    pancake_states,
    twisted_beam,
    tolerance_chain,
    unrolled_solver,
    stage_metrology,
    dbo_target,
    surface_scatter_geometry,
    light_sheet_layout,
    ice_crystal_paths,
)

from ._roughness import (
    roughness_instruments,
    bandlimited_roughness,
    tip_dilation_geometry,
    profile_across_map,
)

from ._manipulators import (
    lens_mount_layout,
    manipulator_layout,
)

from ._basics import (
    oscillator_models,
    aperture_diffraction,
    grating_orders,
    two_beam_setups,
    four_f_system,
    stops_and_pupils,
    rib_waveguide,
    mie_geometry,
    achromat_doublet,
    hbt_and_homodyne,
    multiphoton_interference,
    bb84_setup,
    pulse_measurement_setups,
    metalens_pillars,
    fluorescence_basics,
    frequency_comb_f2f,
)


# document the functions and classes as members of pyoptics.sketch
for _obj in list(globals().values()):
    if callable(_obj) and getattr(_obj, "__module__", "").startswith(__name__ + "."):
        _obj.__module__ = __name__
del _obj
