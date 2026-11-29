#!/usr/bin/env python
#-*- coding:utf-8 -*-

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

Microscope sketches used by the example notebooks 300 (Abbe image formation) and 310 (phase contrast and DIC) to 312 (Fourier ptychography):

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
- cgh_null_test(): a CGH null test of a concave asphere in the beam of a
  transmission sphere, the diffraction orders of the tilt carrier or the
  alignment zones (notebook 503, CGH null testing of aspheres).
- shack_hartmann_sensor(), phase_diversity_setup(): two ways to measure a
  lens (notebook 510, Shack-Hartmann vs phase diversity).
- holography_setup(): off-axis digital holography, lensless or with a
  microscope (notebooks 530 (digital holography) and 531 (holographic microscopy)).
- krf_illuminator(): the KrF illuminator with its pupil and field planes
  (notebook 823, KrF illuminator).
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
  and a Hanbury Brown-Twiss intensity interferometer (notebook 120, coherence and stellar interferometry).
- fibre_types(), fibre_acceptance(), skew_ray_end_view(): step-index,
  graded-index and single-mode fibres with their profiles and rays, the
  acceptance cone and a skew ray seen along the axis (notebook 720, light in a fibre);
  slab_transverse_resonance(): the ray picture of a slab mode (notebook
  721, fibre modes); dispersion_mechanisms(): intermodal, chromatic and polarization
  mode dispersion (notebooks 722 (dispersion in fibres) and 723 (pulse broadening)); fibre_bragg_grating(): a
  grating in the core with its spectra (notebook 724, fibre Bragg gratings); fibre_link(): a
  basic intensity modulated link (notebook 725, fibre link).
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
  pupil aberration (notebook 432, eyepieces).
- binocular_layout(): a Keplerian telescope, a Porro binocular and a roof
  prism binocular with its Schmidt–Pechan prism
  (notebook 433, binoculars and erecting prisms).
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
  dichroic mirrors and a pinhole (notebook 313, super-resolution microscopy).
- grin_rod_imaging(): sine rays in a GRIN rod, inverted and upright
  images at half and full pitch; road_mirage(): direct and bent rays from
  a car to the eye over a hot road, the inverted image (notebook 407, GRIN optics).
- lensless_camera(): a pinhole camera, a coded aperture camera and a
  diffuser camera (notebook 536, lensless imaging).
- oct_setup(): a time-domain and a spectral-domain optical coherence
  tomograph with a layered sample (notebook 505, OCT).
- optical_tweezers(): laser, beam expander overfilling a water immersion
  objective, sample chamber with a bead, condenser and quadrant photodiode;
  ashkin_rays(): two rays refracted by a sphere near the focus and the
  forces they exert; momentum_balance(): the force from the momentum flux
  through a sphere far away (notebook 314, optical tweezers).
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
  condition), with the path differences of one ray (notebook 402, sine and Herschel conditions).
- phase_space_portraits(): a strip source through free space, a singlet
  and a glass rod, and the phase space behind each; liouville_lens(): field
  and NA through a reducing lens; burning_glass(): the paraxial ideal lens
  and a hyperbolic lens in sunlight; etendue_diffuser(): a diffuser at and
  behind the waist of a Gaussian beam; light_pipe_images(): a light pipe
  unfolded into mirror copies (notebook 602, étendue).
- cpc_edge_rays(): the compound parabolic concentrator, its tilted
  parabolas, foci and edge rays, also truncated or dielectric;
  cpc_skew_ray(): a skew ray in a 3D CPC seen along the axis;
  cpc_secondary(): a CPC secondary in the focus of a lens (notebook 603, nonimaging concentrators).
- koehler_critical(): a microscope illuminator, the filament imaged into
  the aperture diaphragm (Köhler) or the field diaphragm (critical)
  (notebook 604, Köhler and critical illumination).
- fly_eye_homogenizer(): one or two lenslet arrays and a condenser that
  overlap the channels into a flat field, with a tilted input (notebook
  605, homogenizers); the rod integrator is light_pipe_images().
- speckle_formation(): laser light on a rough surface, one resolution cell
  imaged into one grain; speckle_diversity(): polarization, wavelength and
  angle (moving diffuser) diversity; laser_projector(): illumination and
  observation apertures of a projector and a viewer (notebook 606, speckle reduction).
- led_above_plane(): one or several LEDs above a plane and their
  irradiance; photometric_distance(): a Lambertian disk and the inverse
  square law; led_collimator(): a lens, a paraboloid and both together
  in front of an LED (notebook 607, LED optics).
- beam_shaping_ray_map(): equal power strips of a Gaussian mapped onto a
  flat top; flattop_beam_shaper(): the two-lens refractive Gaussian to
  flat-top shaper; freeform_projection(): a plano-freeform lens that
  projects an image (notebook 608, freeform beam shaping).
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
  (notebook 431, zoom lenses).
- qbfs_geometry(): an asphere, its best fit sphere through vertex and rim
  and the departure measured along the normal of the sphere
  (notebook 420, Forbes Q aspheres).
- progressive_lens_layout(): the zones of a progressive spectacle lens
  seen from the front (distance zone, corridor, near zone, astigmatic
  flanks, fitting cross and prism reference point), or (view="side") the
  eye turning about its centre of rotation to look into the distance and
  down through the corridor to a page at 40 cm
  (notebook 435, progressive spectacle lenses).
- fresnel_zones(): the Fresnel zones of an opening seen from a point on
  the axis, and the Fresnel number (notebook 100, free-space propagation).
- iso_caustic(): a beam caustic with the waist, the Rayleigh length, the
  divergence and the ISO 11146 measurement planes (notebook 112, beam quality).
- tir_beam_shifts(): a beam at total internal reflection with its
  Goos-Hänchen shift and evanescent field, and frustrated total internal
  reflection across a gap (notebook 202, stacks as transfer functions).
- imaging_pupil(): a point imaged through a 4f system with a pupil, the
  wavefront error in the pupil and the PSF
  (notebooks 301 (imaging and Zernikes) and 302 (PSF, MTF and Strehl));
  otf_overlap(): the OTF as the
  overlap of two shifted pupils, and the MTF (notebook 302, PSF, MTF and Strehl).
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
  chirped (notebook 723, pulse broadening); spm_chirp(): the SPM chirp,
  the opposite chirp of anomalous dispersion and the soliton
  (notebook 726, SPM and solitons in fibres).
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
  two galvo pivots unfolded (notebook 434, scan lenses); hybrid_lens_layout():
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

import numpy as np


__all__ = ["lens", "stop", "plane", "prism", "mirror", "detector", "point_source",
           "polarizer", "label", "paraxial_ray", "draw_ray", "koehler_microscope",
           "abbe_4f", "phase_contrast_microscope", "dic_microscope",
           "confocal_microscope", "fpm_microscope", "rotated_lens", "rotated_detector",
           "beam_splitter", "laser", "sphere", "lenslet_array", "band", "arrow", "wavefront",
           "twyman_green", "fizeau_interferometer", "shack_hartmann_sensor",
           "phase_diversity_setup", "holography_setup", "fold_mirror", "krf_illuminator",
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
           "binocular_layout", "text_scale"]


GLASS = "#cfe3f3"
EDGE = "#4a6f8a"
METAL = "0.25"
ILLUMINATION = "#e0a000"
IMAGING = "#2a7ab9"
EXCITATION = "#1f77b4"
EMISSION = "#2ca02c"
STRAY = "#d62728"


def _patches():
    import matplotlib.patches as mpatches
    return mpatches


def lens(ax, z, h, thickness=None, color=GLASS, edgecolor=EDGE, text=None, text_y=None,
         fontsize=9, zorder=3):
    """Draw a thin biconvex lens of half height h at the position z.

    Parameters
    ----------
    ax : matplotlib Axes
    z : number
        Axial position.
    h : number
        Half height (semi diameter).
    thickness : number, optional
        Centre thickness of the drawn shape. Defaults to 0.18*h.
    color, edgecolor : colors, optional
    text : str, optional
        Label below the lens.
    text_y : number, optional
        Height of the label. Defaults to -1.15*h.
    fontsize : number, optional
    zorder : number, optional

    Returns
    -------
    patch : matplotlib Polygon
    """

    mpatches = _patches()
    t = 0.18*h if thickness is None else thickness
    yy = np.linspace(-h, h, 41)
    bulge = t/2*(1 - (yy/h)**2)
    pts = np.r_[np.c_[z + bulge, yy], np.c_[z - bulge[::-1], yy[::-1]]]
    patch = mpatches.Polygon(pts, closed=True, facecolor=color, edgecolor=edgecolor,
                             lw=1, zorder=zorder)
    ax.add_patch(patch)
    if text:
        label(ax, z, -1.15*h if text_y is None else text_y, text, fontsize=fontsize, va="top")
    return patch


def stop(ax, z, h, openings=((0.0, 0.5),), width=None, color=METAL, text=None, text_y=None,
         fontsize=9, zorder=4):
    """Draw an aperture stop (diaphragm) at z between -h and h.

    Parameters
    ----------
    ax : matplotlib Axes
    z : number
        Axial position.
    h : number
        Half height of the stop.
    openings : sequence of (r_inner, r_outer), optional
        Transparent zones as radii (abs(y) between r_inner and r_outer, on both
        sides of the axis). ((0, r),) is an iris of radius r, ((r1, r2),) an
        annulus. Defaults to ((0, 0.5),).
    width : number, optional
        Drawn thickness. Defaults to 0.04*h.
    color : color, optional
    text : str, optional
        Label below the stop.
    text_y : number, optional
    fontsize : number, optional
    zorder : number, optional
    """

    mpatches = _patches()
    w = 0.04*h if width is None else width
    edges = [0.0]
    for r1, r2 in sorted(openings):
        edges += [r1, r2]
    edges.append(h)
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a <= 0:
            continue
        for sgn in (1, -1):
            y0 = a if sgn > 0 else -b
            ax.add_patch(mpatches.Rectangle((z - w/2, y0), w, b - a, facecolor=color,
                                            edgecolor="none", zorder=zorder))
    if text:
        label(ax, z, -1.15*h if text_y is None else text_y, text, fontsize=fontsize, va="top")


def plane(ax, z, h, text=None, color="0.55", ls=":", text_y=None, fontsize=9, **kwargs):
    """Draw a plane (e.g. a focal or conjugate plane) as a dotted line.

    Parameters
    ----------
    ax : matplotlib Axes
    z : number
    h : number
        Half height.
    text : str, optional
        Label above the line.
    color, ls : optional
    text_y : number, optional
        Label height. Defaults to 1.08*h.
    fontsize : number, optional
    **kwargs
        Passed to ax.plot().
    """

    ax.plot([z, z], [-h, h], color=color, ls=ls, lw=1, **kwargs)
    if text:
        label(ax, z, 1.08*h if text_y is None else text_y, text, fontsize=fontsize, va="bottom",
              color=color)


def prism(ax, z, h, width=None, text=None, text_y=None, fontsize=9, zorder=3):
    """Draw a Wollaston/Nomarski prism: a rectangle split along its diagonal.

    Parameters
    ----------
    ax : matplotlib Axes
    z : number
    h : number
        Half height.
    width : number, optional
        Defaults to 0.3*h.
    text : str, optional
    text_y : number, optional
    fontsize : number, optional
    zorder : number, optional
    """

    mpatches = _patches()
    w = 0.3*h if width is None else width
    ax.add_patch(mpatches.Polygon([(z - w/2, -h), (z + w/2, -h), (z - w/2, h)], closed=True,
                                  facecolor="#e8d9f3", edgecolor="#6a4c93", lw=1, zorder=zorder))
    ax.add_patch(mpatches.Polygon([(z + w/2, -h), (z + w/2, h), (z - w/2, h)], closed=True,
                                  facecolor="#d6c2ea", edgecolor="#6a4c93", lw=1, zorder=zorder))
    if text:
        label(ax, z, -1.15*h if text_y is None else text_y, text, fontsize=fontsize, va="top")


def mirror(ax, z, y, length, angle, color="0.3", lw=3, text=None, text_dy=None, fontsize=9,
           dichroic=False):
    """Draw a flat (or dichroic) mirror centred at (z, y), tilted by angle
    (radians against the y axis).

    Parameters
    ----------
    ax : matplotlib Axes
    z, y : numbers
        Centre.
    length : number
    angle : number
        Tilt against the vertical, radians (pi/4: a 45° fold).
    color : color, optional
    lw : number, optional
    text : str, optional
    text_dy : number, optional
        Vertical offset of the label. Defaults to -0.7*length.
    fontsize : number, optional
    dichroic : bool, optional
        Draw a coated beam splitter (light blue) instead of a mirror.
    """

    dz, dy = length/2*np.sin(angle), length/2*np.cos(angle)
    ax.plot([z - dz, z + dz], [y - dy, y + dy], color="#7fb7d9" if dichroic else color,
            lw=lw, solid_capstyle="butt", zorder=4)
    if text:
        label(ax, z, y + (-0.7*length if text_dy is None else text_dy), text, fontsize=fontsize,
              va="top")


def detector(ax, z, h, text=None, width=None, color="0.35", text_y=None, fontsize=9):
    """Draw a detector (camera or photomultiplier) face at z.

    Parameters
    ----------
    ax : matplotlib Axes
    z : number
    h : number
        Half height of the sensitive area.
    text : str, optional
    width : number, optional
        Defaults to 0.12*h.
    color : color, optional
    text_y : number, optional
    fontsize : number, optional
    """

    mpatches = _patches()
    w = 0.12*h if width is None else width
    ax.add_patch(mpatches.Rectangle((z, -h), w, 2*h, facecolor=color, edgecolor="none", zorder=4))
    if text:
        label(ax, z + w/2, -1.15*h if text_y is None else text_y, text, fontsize=fontsize, va="top")


def point_source(ax, z, y, color=ILLUMINATION, size=60, text=None, text_dy=-0.25, fontsize=9,
                 marker="*"):
    """Draw a point source (lamp filament, LED, fluorophore) at (z, y).

    Parameters
    ----------
    ax : matplotlib Axes
    z, y : numbers
    color : color, optional
    size : number, optional
        Marker size.
    text : str, optional
    text_dy : number, optional
    fontsize : number, optional
    marker : str, optional
    """

    ax.scatter([z], [y], s=size, color=color, marker=marker, zorder=6, edgecolors="none")
    if text:
        label(ax, z, y + text_dy, text, fontsize=fontsize, va="top")


def polarizer(ax, z, h, direction="vertical", text=None, text_y=None, fontsize=9):
    """Draw a linear polarizer (a thin plate with its transmission direction).

    Parameters
    ----------
    ax : matplotlib Axes
    z : number
    h : number
        Half height.
    direction : {"vertical", "out of plane", "45"}, optional
        Transmission direction symbol: a double arrow in the plane of the
        drawing, a dot (normal to it) or a cross for 45°.
    text : str, optional
    text_y : number, optional
    fontsize : number, optional
    """

    mpatches = _patches()
    ax.add_patch(mpatches.Rectangle((z - 0.03*h, -h), 0.06*h, 2*h, facecolor="#f2e6c9",
                                    edgecolor="#8c6d1f", lw=1, zorder=3))
    sym_y = 1.25*h
    if direction == "vertical":
        ax.annotate("", xy=(z, sym_y + 0.2*h), xytext=(z, sym_y - 0.2*h),
                    arrowprops=dict(arrowstyle="<->", color="#8c6d1f", lw=1.2))
    elif direction == "out of plane":
        ax.plot([z], [sym_y], "o", color="#8c6d1f", ms=4)
    else:
        ax.plot([z - 0.12*h, z + 0.12*h], [sym_y - 0.12*h, sym_y + 0.12*h], color="#8c6d1f", lw=1.2)
        ax.plot([z - 0.12*h, z + 0.12*h], [sym_y + 0.12*h, sym_y - 0.12*h], color="#8c6d1f", lw=1.2)
    if text:
        label(ax, z, -1.15*h if text_y is None else text_y, text, fontsize=fontsize, va="top")


def label(ax, z, y, text, fontsize=9, ha="center", va="center", color="0.15", **kwargs):
    """Write a label at (z, y)."""

    ax.text(z, y, text, fontsize=fontsize, ha=ha, va=va, color=color, **kwargs)


def paraxial_ray(lenses, z0, y0, u0, z_end):
    """Trace a paraxial ray through thin lenses.

    The ray starts at (z0, y0) with the slope u0 = dy/dz and runs towards
    z_end (in +z or -z direction); it is refracted by every lens (z_L, f)
    between z0 and z_end, in the order met. A converging lens (f > 0) bends
    the ray towards the axis in either direction of travel.

    Parameters
    ----------
    lenses : sequence of (z_L, f)
        Positions and focal lengths of thin lenses.
    z0, y0 : numbers
        Start point.
    u0 : number
        Start slope dy/dz.
    z_end : number
        End position.

    Returns
    -------
    z, y : 1d arrays
        Vertices of the ray (start, lenses, end).
    """

    direction = np.sign(z_end - z0) or 1.0
    met = sorted([(zl, f) for zl, f in lenses
                  if (zl - z0)*direction > 0 and (z_end - zl)*direction >= 0],
                 key=lambda e: e[0]*direction)
    zs, ys = [z0], [y0]
    z, y, u = z0, y0, u0
    for zl, f in met:
        y = y + u*(zl - z)
        z = zl
        zs.append(z)
        ys.append(y)
        # slope along the direction of travel: v = direction*u; lens: v' = v - y/f
        u = u - direction*y/f
    zs.append(z_end)
    ys.append(y + u*(z_end - z))
    return np.array(zs), np.array(ys)


def draw_ray(ax, lenses, z0, y0, u0, z_end, color=IMAGING, lw=1.2, ls="-", alpha=0.9,
             arrow=True, zorder=2):
    """Trace a paraxial ray with paraxial_ray() and draw it.

    Parameters
    ----------
    ax : matplotlib Axes
    lenses, z0, y0, u0, z_end
        See paraxial_ray().
    color, lw, ls, alpha : optional
        Line style.
    arrow : bool, optional
        Draw a small arrow head on the first segment to show the direction.
    zorder : number, optional

    Returns
    -------
    z, y : 1d arrays
        Vertices of the ray.
    """

    z, y = paraxial_ray(lenses, z0, y0, u0, z_end)
    ax.plot(z, y, color=color, lw=lw, ls=ls, alpha=alpha, zorder=zorder)
    if arrow and len(z) > 1:
        zm, ym = (z[0] + z[1])/2, (y[0] + y[1])/2
        dz, dy = (z[1] - z[0])*0.01, (y[1] - y[0])*0.01
        ax.annotate("", xy=(zm + dz, ym + dy), xytext=(zm - dz, ym - dy),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, alpha=alpha,
                                    mutation_scale=9), zorder=zorder)
    return z, y


_TEXT_SCALE = [1.0]


class text_scale:
    """Context manager: sketches drawn inside it get labels scaled by factor.

    Wide single-row layouts are shown scaled down in a notebook, which makes
    their 8 to 9 point labels hard to read; ``with sketch.text_scale(1.4):``
    around the call enlarges them (the title is left alone).
    """

    def __init__(self, factor):
        self.factor = factor

    def __enter__(self):
        _TEXT_SCALE.append(self.factor)
        return self

    def __exit__(self, *exc):
        _TEXT_SCALE.pop()
        return False


def _finish(ax, zlim, ylim, title=None):
    if _TEXT_SCALE[-1] != 1.0:
        for t in ax.texts:
            t.set_fontsize(t.get_fontsize()*_TEXT_SCALE[-1])
    ax.set_xlim(*zlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title)


def koehler_microscope(ax, rays="both", title=None):
    """Sketch of a transmitted light microscope with Köhler illumination.

    Lamp, collector, field diaphragm, condenser aperture diaphragm (in the
    front focal plane of the condenser), condenser, specimen, objective with
    its back focal plane (pupil), tube lens and camera. The illumination
    rays (from a point of the lamp filament) are focused in the aperture
    diaphragm and the back focal plane and pass the specimen as a plane
    wave; the image forming rays (from a point of the specimen) are focused
    on the camera. Aperture planes (filament, condenser aperture, back focal
    plane) and field planes (field diaphragm, specimen, camera) are labelled.

    Parameters
    ----------
    ax : matplotlib Axes
    rays : {"both", "illumination", "imaging"}, optional
        Which ray sets to draw. Defaults to "both".
    title : str, optional
    """

    z_lamp, z_col, f_col = 0.0, 1.5, 1.0
    z_fd = 2.6                             # imaged into the specimen by the condenser
    z_cond, f_cond = 5.5, 1.0
    z_ap = z_cond - f_cond                 # 4.5, the image of the filament
    z_spec = z_cond + 1/(1/f_cond - 1/(z_cond - z_fd))
    z_obj, f_obj = z_spec + 1.0, 1.0
    z_bfp = z_obj + f_obj
    z_tube, f_tube = z_bfp + 2.4, 2.4
    z_cam = z_tube + f_tube
    lenses = [(z_col, f_col), (z_cond, f_cond), (z_obj, f_obj), (z_tube, f_tube)]
    h = 0.95

    lens(ax, z_col, h, text="collector")
    stop(ax, z_fd, 1.1, openings=((0, 0.55),), text="field\ndiaphragm", text_y=-1.3)
    stop(ax, z_ap, 1.1, openings=((0, 0.45),), text="aperture\ndiaphragm", text_y=-1.3)
    lens(ax, z_cond, h, text="condenser")
    ax.plot([z_spec, z_spec], [-0.9, 0.9], color="#8fbf8f", lw=4, solid_capstyle="butt", zorder=3)
    label(ax, z_spec, -1.09, "specimen", va="top", fontsize=9)
    lens(ax, z_obj, 0.85, text="objective", text_y=-1.09)
    plane(ax, z_bfp, 0.9, text="back focal\nplane (pupil)")
    lens(ax, z_tube, h, text="tube lens")
    detector(ax, z_cam, 1.0, text="camera", text_y=-1.15)
    point_source(ax, z_lamp, 0.0, text="lamp", text_dy=-0.3)

    if rays in ("both", "illumination"):
        # a point of the filament: focused in the aperture diaphragm and the pupil
        for u in np.linspace(-0.3, 0.3, 5):
            draw_ray(ax, lenses, z_lamp, 0.0, u, z_cam, color=ILLUMINATION, lw=1.0, alpha=0.8)
    if rays in ("both", "imaging"):
        # a point of the specimen above the axis: focused on the camera
        for u in np.linspace(-0.3, 0.3, 5):
            draw_ray(ax, lenses, z_spec, 0.22, u, z_cam, color=IMAGING, lw=1.0)
    ax.plot([], [], color=ILLUMINATION, label="illumination (point of the filament)")
    ax.plot([], [], color=IMAGING, label="image forming rays (point of the specimen)")
    ax.legend(loc="upper center", fontsize=8, frameon=False, ncol=2, bbox_to_anchor=(0.5, 0.0))
    for z_, txt in [(z_lamp, "A"), (z_ap, "A"), (z_bfp, "A"), (z_fd, "F"), (z_spec, "F"),
                    (z_cam, "F")]:
        label(ax, z_ + (0.06 if z_ == z_cam else 0), -1.95, txt, fontsize=9,
              color="#b35900" if txt == "A" else "#1f5f8b", weight="bold")
    label(ax, (z_lamp + z_cam)/2, -2.25, "A: aperture planes (conjugate to the filament)    "
          "F: field planes (conjugate to the specimen)", fontsize=8, color="0.3")
    _finish(ax, (-0.4, z_cam + 0.4), (-2.4, 1.6), title)


def abbe_4f(ax, period_orders=2, blocked=(), title=None, show_mask=True):
    """Abbe's picture: a grating diffracts a plane wave into orders that the
    objective focuses into points of its back focal plane; the image is the
    interference of the orders that pass.

    Parameters
    ----------
    ax : matplotlib Axes
    period_orders : int, optional
        Highest order m drawn (orders -m to m). Defaults to 2.
    blocked : sequence of int, optional
        Orders blocked by a mask in the back focal plane (drawn dashed after
        the mask). Defaults to none.
    title : str, optional
    show_mask : bool, optional
        Draw the mask pieces for the blocked orders. Defaults to True.
    """

    f = 2.0
    z_g, z_l1, z_bfp, z_l2, z_img = 0.0, f, 2*f, 3*f, 4*f
    lenses = [(z_l1, f), (z_l2, f)]
    h = 1.4
    lens(ax, z_l1, h, text="objective")
    lens(ax, z_l2, h, text="tube lens")
    plane(ax, z_bfp, 1.5, text="back focal plane")
    ax.plot([z_g, z_g], [-1.0, 1.0], color="0.2", lw=2, ls=(0, (1, 1.5)))
    label(ax, z_g, -1.15, "grating", va="top")
    plane(ax, z_img, 1.5, text="image plane")
    sin_1 = 0.44/max(period_orders, 1)
    colors = {0: "#444444", 1: "#2a7ab9", -1: "#2a7ab9", 2: "#9467bd", -2: "#9467bd",
              3: "#8c564b", -3: "#8c564b"}
    for z0 in np.linspace(-1.6, -0.2, 4):          # incident plane wave
        ax.annotate("", xy=(z_g - 0.02, 0.0 + (z0 + 0.9)), xytext=(-1.2, (z0 + 0.9)),
                    arrowprops=dict(arrowstyle="-|>", color="0.5", lw=1, mutation_scale=8))
    for m in range(-period_orders, period_orders + 1):
        u = m*sin_1
        c = colors.get(m, "0.4")
        for y0 in (-0.5, 0.0, 0.5):
            z, y = paraxial_ray(lenses, z_g, y0, u, z_img)
            if m in blocked:
                # stopped by the mask in the back focal plane
                ax.plot(z[:2], y[:2], color=c, lw=1, alpha=0.8)
                ax.plot([z[1], z_bfp], [y[1], y[1] + (z_bfp - z[1])*(u - y[1]/f)],
                        color=c, lw=1, alpha=0.8)
            else:
                ax.plot(z, y, color=c, lw=1, alpha=0.8)
        y_f = f*u
        ax.plot([z_bfp], [y_f], "o", color=c, ms=5, zorder=5)
        ax.text(z_bfp + 0.12, y_f, f"{m:+d}" if m else "0", fontsize=8, va="center", color=c)
        if m in blocked and show_mask:
            ax.add_patch(_patches().Rectangle((z_bfp - 0.04, y_f - 0.12), 0.08, 0.24,
                                              facecolor=METAL, zorder=6))
    _finish(ax, (-1.3, z_img + 0.5), (-1.9, 1.8), title)


def phase_contrast_microscope(ax, title=None):
    """Sketch of a Zernike phase contrast microscope.

    An annulus in the front focal plane of the condenser illuminates the
    specimen with a cone of plane waves. The direct light (solid) is focused
    by the objective onto the phase ring in its back focal plane, an image
    of the annulus; light diffracted by the specimen (dashed) spreads over
    the pupil and mostly misses the ring.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f_c, f_o, f_t = 1.2, 1.2, 2.0
    z_ann = 0.0
    z_cond = f_c
    z_spec = 2*f_c + 0.0
    z_obj = z_spec + f_o
    z_bfp = z_obj + f_o
    z_tube = z_bfp + 1.0
    z_img = z_tube + f_t
    lenses = [(z_cond, f_c), (z_obj, f_o), (z_tube, f_t)]
    r_ann = 0.65
    stop(ax, z_ann, 1.1, openings=((r_ann - 0.07, r_ann + 0.07),), text="condenser\nannulus",
         text_y=-1.3)
    lens(ax, z_cond, 1.0, text="condenser")
    ax.plot([z_spec, z_spec], [-0.9, 0.9], color="#8fbf8f", lw=4, solid_capstyle="butt", zorder=3)
    label(ax, z_spec, -1.09, "specimen", va="top")
    lens(ax, z_obj, 1.0, text="objective")
    # phase ring: a grey band in the pupil plane where the annulus is imaged
    plane(ax, z_bfp, 1.0)
    for sgn in (1, -1):
        ax.add_patch(_patches().Rectangle((z_bfp - 0.05, sgn*r_ann*f_o/f_c - 0.07), 0.1, 0.14,
                                          facecolor="#c49a3a", edgecolor="#7a5c12", zorder=5))
    label(ax, z_bfp, 1.15, "phase ring in the\nback focal plane", va="bottom")
    lens(ax, z_tube, 1.0, text="tube lens")
    detector(ax, z_img, 1.0, text="camera")
    # direct light from both sides of the annulus
    for y0 in (r_ann, -r_ann):
        for u in np.linspace(-0.25, 0.25, 3):
            draw_ray(ax, lenses, z_ann, y0, u, z_img, color=ILLUMINATION, lw=1.0, arrow=(u == 0))
    # light diffracted by a point of the specimen
    for u in (-0.55, -0.35, -0.15, 0.15, 0.35):
        draw_ray(ax, lenses, z_spec, 0.15, u, z_img, color=IMAGING, lw=1.0, ls="--", arrow=False)
    ax.plot([], [], color=ILLUMINATION, label="direct (undiffracted) light")
    ax.plot([], [], color=IMAGING, ls="--", label="light diffracted by the specimen")
    ax.legend(loc="upper left", fontsize=8, frameon=False, bbox_to_anchor=(0.0, 1.03))
    _finish(ax, (-0.4, z_img + 0.4), (-1.6, 1.7), title)


def dic_microscope(ax, shear=0.25, title=None):
    """Sketch of a Nomarski DIC microscope.

    Polarizer, Nomarski prism in the front focal plane of the condenser
    (splits each ray into two orthogonal polarizations with a small angle),
    condenser (turns the angle into a lateral shear in the specimen),
    objective, second Nomarski prism in its back focal plane (recombines the
    beams; its lateral position sets the bias), analyzer and camera. The
    shear is exaggerated.

    Parameters
    ----------
    ax : matplotlib Axes
    shear : number, optional
        Drawn shear in layout units. Defaults to 0.25.
    title : str, optional
    """

    f_c, f_o, f_t = 1.2, 1.2, 1.8
    z_pol = -1.0
    z_p1 = 0.0
    z_cond = f_c
    z_spec = 2*f_c
    z_obj = z_spec + f_o
    z_p2 = z_obj + f_o
    z_an = z_p2 + 1.0
    z_tube = z_an + 1.0
    z_img = z_tube + f_t
    lenses = [(z_cond, f_c), (z_obj, f_o), (z_tube, f_t)]
    polarizer(ax, z_pol, 0.9, direction="45", text="polarizer\n(45°)")
    prism(ax, z_p1, 0.9, text="Nomarski\nprism 1")
    lens(ax, z_cond, 1.0, text="condenser")
    ax.plot([z_spec, z_spec], [-0.9, 0.9], color="#8fbf8f", lw=4, solid_capstyle="butt", zorder=3)
    label(ax, z_spec, -1.09, "specimen", va="top")
    lens(ax, z_obj, 1.0, text="objective")
    prism(ax, z_p2, 0.9, text="Nomarski\nprism 2\n(shift: bias)")
    polarizer(ax, z_an, 0.9, direction="45", text="analyzer\n(-45°)")
    lens(ax, z_tube, 1.0, text="tube lens")
    detector(ax, z_img, 1.0, text="camera")
    a = shear/(2*f_c)                       # half split angle
    for y0 in (-0.5, 0.0, 0.5):
        # unpolarized/45° light before the first prism
        ax.plot([z_pol - 0.5, z_p1], [y0, y0], color="0.45", lw=1)
        # the prism splits the ray into two polarizations with the angles +-a;
        # the condenser turns the angle into a lateral offset (the shear),
        # the objective focuses both into the same point of the second prism
        for sgn, c in ((1, "#d62728"), (-1, "#1f77b4")):
            z, y = paraxial_ray(lenses, z_p1, y0, sgn*a, z_p2)
            ax.plot(z, y, color=c, lw=1, alpha=0.85)
        # recombined by the second prism: one ray onwards to the image
        y_p2 = -y0*f_o/f_c
        draw_ray(ax, lenses, z_p2, y_p2, 0.0, z_img, color="0.45", lw=1, arrow=False)
    # the shear in the specimen
    ax.annotate("", xy=(z_spec + 0.25, shear/2), xytext=(z_spec + 0.25, -shear/2),
                arrowprops=dict(arrowstyle="<->", color="0.2", lw=0.8, mutation_scale=6))
    label(ax, z_spec + 0.32, 0.0, "shear", ha="left", fontsize=8, color="0.2")
    ax.plot([], [], color="#d62728", label="polarization 1")
    ax.plot([], [], color="#1f77b4", label="polarization 2 (sheared)")
    ax.legend(loc="upper left", fontsize=8, frameon=False, bbox_to_anchor=(0.0, 1.03))
    _finish(ax, (z_pol - 0.7, z_img + 0.4), (-1.75, 1.7), title)


def confocal_microscope(ax, out_of_focus=0.45, title=None):
    """Sketch of a laser scanning confocal fluorescence microscope.

    The laser beam is expanded, reflected by a dichroic mirror and focused
    by the objective into the specimen (the scan mirrors that move the focus
    are omitted). Fluorescence from the focus (green) returns through the
    objective, passes the dichroic mirror and is focused by the tube lens
    onto the pinhole in front of the detector. Fluorescence from a plane
    deeper in the specimen (red, dashed) is focused before the pinhole and
    mostly blocked by it.

    Parameters
    ----------
    ax : matplotlib Axes
    out_of_focus : number, optional
        Depth of the out-of-focus emitter below the focus (layout units).
        Defaults to 0.45.
    title : str, optional
    """

    z_pin = 0.0
    z_det = -0.9
    z_tube, f_t = 2.0, 2.0
    z_dic = 3.6
    z_obj, f_o = 6.6, 1.0
    z_foc = z_obj + f_o
    lenses_back = [(z_obj, f_o), (z_tube, f_t)]
    h = 0.85
    detector(ax, z_det, 0.5, text="detector\n(PMT)", text_y=-0.65)
    stop(ax, z_pin, 0.7, openings=((0, 0.04),), width=0.05, text="pinhole", text_y=-0.85)
    lens(ax, z_tube, h, text="tube lens")
    mirror(ax, z_dic, 0.0, 1.5, np.pi/4, dichroic=True, text="dichroic\nmirror", text_dy=-0.75)
    lens(ax, z_obj, h, text="objective")
    ax.add_patch(_patches().Rectangle((z_foc - 0.25, -1.0), 1.1, 2.0, facecolor="#e9f5e9",
                                      edgecolor="#8fbf8f", zorder=1))
    label(ax, z_foc + 0.3, -1.09, "thick specimen", va="top")
    # laser from above, expanded, folded by the dichroic towards the objective
    y_laser, y_exp, r_beam = 3.0, 2.2, 0.45
    ax.add_patch(_patches().Rectangle((z_dic - 0.25, y_laser), 0.5, 0.35, facecolor="0.3",
                                      zorder=4))
    label(ax, z_dic + 0.35, y_laser + 0.17, "laser", ha="left")
    ax.add_patch(_patches().Ellipse((z_dic, y_exp), 2.2*r_beam, 0.12, facecolor=GLASS,
                                    edgecolor=EDGE, zorder=3))
    label(ax, z_dic - 1.2*r_beam, y_exp, "beam\nexpander", ha="right", fontsize=8)
    for sgn in (-1, 1):
        ax.plot([z_dic + sgn*0.06, z_dic + sgn*r_beam], [y_laser, y_exp], color=EXCITATION, lw=1)
        # down to the dichroic (the line y = z - z_dic), then along +z to the objective
        zb = z_dic + sgn*r_beam
        ax.plot([zb, zb], [y_exp, sgn*r_beam], color=EXCITATION, lw=1)
        z, y = paraxial_ray([(z_obj, f_o)], zb, sgn*r_beam, 0.0, z_foc)
        ax.plot(z, y, color=EXCITATION, lw=1)
    point_source(ax, z_foc, 0.0, color=EMISSION, size=40, marker="o")
    label(ax, z_foc + 0.05, 0.2, "focus", ha="left", fontsize=8)
    for u in (-0.55, -0.3, 0.3, 0.55):
        draw_ray(ax, lenses_back, z_foc, 0.0, u, z_det, color=EMISSION, lw=1.0, arrow=False)
    z_oof = z_foc + out_of_focus
    point_source(ax, z_oof, 0.0, color=STRAY, size=30, marker="o")
    label(ax, z_oof + 0.1, -0.22, "out of\nfocus", ha="left", fontsize=8, color=STRAY)
    for u in (-0.4, -0.22, 0.22, 0.4):
        z, y = paraxial_ray(lenses_back, z_oof, 0.0, u, z_pin)
        ax.plot(z, y, color=STRAY, lw=1.0, ls="--", alpha=0.9)
    ax.plot([], [], color=EXCITATION, label="excitation laser")
    ax.plot([], [], color=EMISSION, label="fluorescence from the focus: passes the pinhole")
    ax.plot([], [], color=STRAY, ls="--", label="fluorescence from out of focus: blocked")
    ax.legend(loc="upper left", fontsize=8, frameon=False, bbox_to_anchor=(0.0, 1.0))
    _finish(ax, (z_det - 0.4, z_foc + 1.1), (-1.5, 3.6), title)


def fpm_microscope(ax, title=None):
    """Sketch of an LED array microscope for Fourier ptychography.

    A matrix of LEDs below the specimen replaces the condenser; one LED at a
    time illuminates the specimen with a plane wave from its direction. The
    low NA objective accepts the direct light of the central LEDs (bright
    field, orange) but not that of outer LEDs (dark field, red), whose
    direct light misses the pupil; only the light diffracted by the specimen
    to large angles reaches the camera then.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    z_led = 0.0
    z_spec = 2.8
    z_obj, f_o = 4.0, 1.0
    z_bfp = z_obj + f_o
    z_tube, f_t = 6.5, 2.2
    z_cam = z_tube + f_t
    lenses = [(z_obj, f_o), (z_tube, f_t)]
    leds = np.linspace(-1.6, 1.6, 9)
    for y in leds:
        ax.add_patch(_patches().Rectangle((z_led - 0.08, y - 0.08), 0.16, 0.16,
                                          facecolor="#f2f2f2", edgecolor="0.5", zorder=4))
    label(ax, z_led, 1.8, "LED matrix", va="bottom")
    ax.plot([z_spec, z_spec], [-0.9, 0.9], color="#8fbf8f", lw=4, solid_capstyle="butt", zorder=3)
    label(ax, z_spec, -1.05, "specimen", va="top")
    lens(ax, z_obj, 0.95, text="4x objective\n(low NA)", text_y=-1.05)
    stop(ax, z_bfp, 1.0, openings=((0, 0.18),), text="pupil", text_y=-1.15)
    lens(ax, z_tube, 0.9, text="tube lens")
    detector(ax, z_cam, 1.0, text="camera")
    # bright field LED (centre): plane wave nearly along the axis
    y_bf = leds[4]
    ax.add_patch(_patches().Rectangle((z_led - 0.08, y_bf - 0.08), 0.16, 0.16,
                                      facecolor=ILLUMINATION, edgecolor="0.3", zorder=5))
    for ys in (-0.35, 0.0, 0.35):
        u = (ys - y_bf)/(z_spec - z_led)
        ax.plot([z_led, z_spec], [y_bf, ys], color=ILLUMINATION, lw=1)
        draw_ray(ax, lenses, z_spec, ys, u, z_cam, color=ILLUMINATION, lw=1, arrow=False)
    # dark field LED: its direct light misses the pupil
    y_df = leds[1]
    ax.add_patch(_patches().Rectangle((z_led - 0.08, y_df - 0.08), 0.16, 0.16,
                                      facecolor=STRAY, edgecolor="0.3", zorder=5))
    for ys in (-0.35, 0.0, 0.2):
        u = (ys - y_df)/(z_spec - z_led)
        ax.plot([z_led, z_spec], [y_df, ys], color=STRAY, lw=1)
        z, y = paraxial_ray(lenses, z_spec, ys, u, z_bfp)
        ax.plot(z, y, color=STRAY, lw=1, ls="-")
    # light diffracted by the specimen back into the objective
    for u in (-0.12, 0.0):
        draw_ray(ax, lenses, z_spec, 0.0, u, z_cam, color=STRAY, lw=1, ls="--", arrow=False)
    ax.plot([], [], color=ILLUMINATION, label="bright field LED: direct light passes the pupil")
    ax.plot([], [], color=STRAY, label="dark field LED: direct light blocked by the pupil")
    ax.plot([], [], color=STRAY, ls="--", label="... only light diffracted by the specimen gets through")
    ax.legend(loc="upper center", fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.02), ncol=2)
    _finish(ax, (-0.5, z_cam + 0.4), (-1.9, 2.1), title)


# ---------------------------------------------------------------------------
# further primitives for folded layouts: interferometers, holography, sensors
# ---------------------------------------------------------------------------

LASER = "#d6604d"
REFERENCE = "#2a7ab9"
TEST = "#c0392b"


def _transform(ax, z, y, rotate):
    """Transform from local element coordinates (axis along z, centred at the
    origin) into data coordinates: rotation by rotate degrees, then a shift
    to (z, y)."""

    import matplotlib.transforms as mtransforms
    return mtransforms.Affine2D().rotate_deg(rotate).translate(z, y) + ax.transData


def _local_to_data(zl, yl, z, y, rotate):
    a = np.radians(rotate)
    return z + zl*np.cos(a) - yl*np.sin(a), y + zl*np.sin(a) + yl*np.cos(a)


def _side_label(ax, z, y, h, rotate, text, fontsize, text_offset=None):
    # a label "below" an element, rotated with it: below for an element across
    # a horizontal beam, to the right for one across a vertical beam
    d = 1.15*h if text_offset is None else text_offset
    zl, yl = _local_to_data(0.0, -d, z, y, rotate)
    if abs(np.sin(np.radians(rotate))) > 0.7:
        ha = "left" if zl > z else "right"
        label(ax, zl, yl, text, fontsize=fontsize, ha=ha, va="center")
    else:
        label(ax, zl, yl, text, fontsize=fontsize, va="top" if yl < y else "bottom")


def rotated_lens(ax, z, y, h, rotate=90, thickness=None, text=None, text_offset=None, fontsize=9,
                 color=GLASS, edgecolor=EDGE, zorder=3):
    """Draw a thin biconvex lens centred at (z, y) with its axis rotated by
    rotate degrees against z (90: the lens sits across a vertical beam).

    Parameters
    ----------
    ax : matplotlib Axes
    z, y : numbers
        Centre.
    h : number
        Half height.
    rotate : number, optional
        Rotation of the lens axis in degrees. Defaults to 90.
    thickness : number, optional
        Defaults to 0.18*h.
    text : str, optional
        Label beside the lens.
    text_offset : number, optional
        Distance of the label from the centre. Defaults to 1.15*h.
    fontsize : number, optional
    color, edgecolor : colors, optional
    zorder : number, optional
    """

    mpatches = _patches()
    t = 0.18*h if thickness is None else thickness
    yy = np.linspace(-h, h, 41)
    bulge = t/2*(1 - (yy/h)**2)
    pts = np.r_[np.c_[bulge, yy], np.c_[-bulge[::-1], yy[::-1]]]
    ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=color, edgecolor=edgecolor, lw=1,
                                  zorder=zorder, transform=_transform(ax, z, y, rotate)))
    if text:
        _side_label(ax, z, y, h, rotate, text, fontsize, text_offset)


def rotated_detector(ax, z, y, h, rotate=90, width=None, text=None, text_offset=None, fontsize=9,
                     color="0.35"):
    """Draw a detector face centred at (z, y), rotated by rotate degrees
    (90: facing a beam that travels along -y or +y).

    Parameters
    ----------
    ax : matplotlib Axes
    z, y : numbers
    h : number
        Half size of the sensitive area.
    rotate : number, optional
        Defaults to 90.
    width : number, optional
        Drawn thickness. Defaults to 0.12*h.
    text : str, optional
    text_offset : number, optional
    fontsize : number, optional
    color : color, optional
    """

    mpatches = _patches()
    w = 0.12*h if width is None else width
    ax.add_patch(mpatches.Rectangle((-w/2, -h), w, 2*h, facecolor=color, edgecolor="none",
                                    zorder=4, transform=_transform(ax, z, y, rotate)))
    if text:
        _side_label(ax, z, y, h, rotate, text, fontsize, text_offset)


def beam_splitter(ax, z, y, size, orientation="/", cube=False, color="#9fc5e0", text=None,
                  text_dy=None, fontsize=9):
    """Draw a 50/50 beam splitter at (z, y), a plate or a cube, at 45°.

    Parameters
    ----------
    ax : matplotlib Axes
    z, y : numbers
        Centre.
    size : number
        Length of the splitting face (plate) or edge length (cube).
    orientation : {"/", "\\\\"}, optional
        Direction of the splitting face. "/" reflects light travelling along
        +z into +y, "\\\\" reflects it into -y.
    cube : bool, optional
        Draw a cube instead of a plate.
    color : color, optional
    text : str, optional
    text_dy : number, optional
        Vertical offset of the label. Defaults to -0.75*size.
    fontsize : number, optional
    """

    mpatches = _patches()
    s = 1 if orientation == "/" else -1
    if cube:
        ax.add_patch(mpatches.Rectangle((z - size/2, y - size/2), size, size, facecolor=GLASS,
                                        edgecolor=EDGE, lw=1, zorder=3))
        d = size/2
    else:
        d = size/(2*np.sqrt(2))
        # a thin plate: a parallelogram along the diagonal
        w = 0.025*size
        pts = [(z - d - w, y - s*d + w*s), (z + d - w, y + s*d + w*s),
               (z + d + w, y + s*d - w*s), (z - d + w, y - s*d - w*s)]
        ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=0.8,
                                      zorder=3))
    ax.plot([z - d, z + d], [y - s*d, y + s*d], color=color, lw=2.2, zorder=4,
            solid_capstyle="butt")
    if text:
        label(ax, z, y + (-0.75*size if text_dy is None else text_dy), text, fontsize=fontsize,
              va="top")


def laser(ax, z, y, length=1.0, height=0.3, rotate=0, text="laser", fontsize=9, color="0.3"):
    """Draw a laser head as a box whose output end is at (z, y).

    Parameters
    ----------
    ax : matplotlib Axes
    z, y : numbers
        Position of the output aperture.
    length, height : numbers, optional
        Size of the box.
    rotate : number, optional
        Direction of the emitted beam in degrees against +z. Defaults to 0.
    text : str, optional
        Label inside the box.
    fontsize : number, optional
    color : color, optional
    """

    mpatches = _patches()
    ax.add_patch(mpatches.Rectangle((-length, -height/2), length, height, facecolor=color,
                                    edgecolor="none", zorder=4,
                                    transform=_transform(ax, z, y, rotate)))
    if text:
        zc, yc = _local_to_data(-length/2, 0.0, z, y, rotate)
        label(ax, zc, yc, text, fontsize=fontsize, color="white",
              rotation=rotate if abs(rotate) <= 90 else rotate - 180, zorder=5)


def sphere(ax, z_vertex, y, R, h, color="0.25", lw=2.0, ls="-", glass=None, text=None,
           text_y=None, fontsize=9, zorder=4):
    """Draw a spherical surface (a mirror or a lens surface) in section.

    Parameters
    ----------
    ax : matplotlib Axes
    z_vertex, y : numbers
        Vertex position; y is the height of the axis.
    R : number
        Radius of curvature, positive for a centre at z_vertex + R (a convex
        surface facing -z).
    h : number
        Half height (semi diameter), smaller than abs(R).
    color, lw, ls : optional
        Line style of the surface.
    glass : number, optional
        If given, the thickness of a glass body behind the surface (towards
        +z), drawn with a flat back.
    text : str, optional
    text_y : number, optional
    fontsize : number, optional
    zorder : number, optional

    Returns
    -------
    z, yy : 1d arrays
        The drawn surface.
    """

    yy = np.linspace(-h, h, 81)
    zz = z_vertex + R - np.sign(R)*np.sqrt(R**2 - yy**2)
    if glass is not None:
        z_back = z_vertex + glass
        pts = np.r_[np.c_[zz, y + yy], [[z_back, y + h], [z_back, y - h]]]
        ax.add_patch(_patches().Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1,
                                        zorder=zorder - 1))
    ax.plot(zz, y + yy, color=color, lw=lw, ls=ls, zorder=zorder)
    if text:
        label(ax, z_vertex, y - 1.15*h if text_y is None else text_y, text, fontsize=fontsize,
              va="top")
    return zz, y + yy


def lenslet_array(ax, z, h, n, focal_length=None, text=None, text_y=None, fontsize=9):
    """Draw a lenslet array of n lenslets between -h and h at z.

    Parameters
    ----------
    ax : matplotlib Axes
    z : number
    h : number
        Half height of the array.
    n : int
        Number of lenslets.
    focal_length : number, optional
        Not drawn; accepted for symmetry with the sketches that use it.
    text : str, optional
    text_y : number, optional
    fontsize : number, optional

    Returns
    -------
    centres : 1d array
        Heights of the lenslet centres.
    """

    p = 2*h/n
    centres = -h + p*(np.arange(n) + 0.5)
    ax.add_patch(_patches().Rectangle((z - 0.02*h, -h), 0.04*h, 2*h, facecolor=GLASS,
                                      edgecolor=EDGE, lw=0.8, zorder=3))
    for c in centres:
        yy = np.linspace(-p/2, p/2, 15)
        ax.plot(z + 0.02*h + 0.35*p*(1 - (2*yy/p)**2)/2, c + yy, color=EDGE, lw=0.8, zorder=3)
    if text:
        label(ax, z, -1.15*h if text_y is None else text_y, text, fontsize=fontsize, va="top")
    return centres


def band(ax, z_top, y_top, z_bottom, y_bottom, color=LASER, alpha=0.22, edges=True, lw=0.8,
         zorder=1):
    """Fill a beam between two edge rays (polylines).

    Parameters
    ----------
    ax : matplotlib Axes
    z_top, y_top, z_bottom, y_bottom : 1d arrays
        Vertices of the two edge rays, in the same direction of travel.
    color : color, optional
    alpha : number, optional
        Opacity of the fill.
    edges : bool, optional
        Draw the edge rays as lines too.
    lw : number, optional
    zorder : number, optional
    """

    pts = np.r_[np.c_[z_top, y_top], np.c_[z_bottom, y_bottom][::-1]]
    ax.add_patch(_patches().Polygon(pts, closed=True, facecolor=color, edgecolor="none",
                                    alpha=alpha, zorder=zorder))
    if edges:
        ax.plot(z_top, y_top, color=color, lw=lw, zorder=zorder + 0.5)
        ax.plot(z_bottom, y_bottom, color=color, lw=lw, zorder=zorder + 0.5)


def arrow(ax, z0, y0, z1, y1, color="0.2", lw=1.0, style="-|>", text=None, text_pos=None,
          fontsize=8, ha="center", va="center", mutation_scale=9):
    """Draw an arrow from (z0, y0) to (z1, y1) with an optional label at
    text_pos (default: the middle)."""

    ax.annotate("", xy=(z1, y1), xytext=(z0, y0),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                mutation_scale=mutation_scale, shrinkA=0, shrinkB=0))
    if text:
        zt, yt = ((z0 + z1)/2, (y0 + y1)/2) if text_pos is None else text_pos
        label(ax, zt, yt, text, fontsize=fontsize, ha=ha, va=va, color=color)


def wavefront(ax, z, y, h, amplitude=0.0, vertical=True, color="0.2", lw=1.3, n_waves=1.5,
              zorder=5):
    """Draw a wavefront across a beam: a straight line (amplitude 0) or a
    wavy one.

    Parameters
    ----------
    ax : matplotlib Axes
    z, y : numbers
        Centre.
    h : number
        Half width of the beam.
    amplitude : number, optional
        Deviation from a plane wavefront.
    vertical : bool, optional
        True for a beam along z (the wavefront is vertical), False for a beam
        along y.
    color, lw : optional
    n_waves : number, optional
        Number of undulations over the beam.
    zorder : number, optional
    """

    s = np.linspace(-h, h, 61)
    d = amplitude*(np.sin(np.pi*n_waves*s/h + 0.4) + 0.6*(s/h)**2 - 0.3)
    if vertical:
        ax.plot(z + d, y + s, color=color, lw=lw, zorder=zorder)
    else:
        ax.plot(z + s, y + d, color=color, lw=lw, zorder=zorder)


def _expander(ax, z_out, z_l1, f1, z_l2, f2, w, z_end, y=0.0, pinhole=True, color=LASER):
    """A Kepler beam expander (with a pinhole in the common focus) from the
    laser output at z_out to z_end along +z; returns the output half width."""

    lenses = [(z_l1, f1), (z_l2, f2)]
    zt, yt = paraxial_ray(lenses, z_out, w, 0.0, z_end)
    zb, yb = paraxial_ray(lenses, z_out, -w, 0.0, z_end)
    band(ax, zt, y + yt, zb, y + yb, color=color)
    lens(ax, z_l1, 1.7*w)
    lens(ax, z_l2, 1.15*w*f2/f1)
    if pinhole:
        stop(ax, z_l1 + f1, 1.5*w, openings=((0, 0.12*w),), width=0.03)
    return w*f2/f1


def twyman_green(ax, title=None):
    """Sketch of a Twyman-Green interferometer for phase shifting and Fourier
    fringe analysis.

    A HeNe laser beam is expanded (with a pinhole as spatial filter) and
    split by a beam splitter. The reference arm ends on a flat mirror that a
    piezo actuator (PZT) moves by fractions of a wavelength: the phase shift
    delta of phase shifting interferometry. Tilting the same mirror instead
    gives the carrier fringes of the single frame Fourier method. The test
    arm carries the wavefront error W of the surface under test (drawn
    exaggerated). Both returning beams are recombined by the splitter, and a
    telescope images the test surface onto the camera.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    w = 0.1
    z_bs = 2.6
    h = _expander(ax, -0.4, 0.0, 0.3, 1.2, 0.9, w, z_bs)
    laser(ax, -0.4, 0.0, length=1.3, height=0.3, text="HeNe laser")
    label(ax, 0.6, -0.55, "beam expander\nand pinhole", va="top")
    # test arm along +z
    z_test = 4.6
    band(ax, [z_bs, z_test], [h, h], [z_bs, z_test], [-h, -h], color=LASER)
    yy = np.linspace(-0.5, 0.5, 61)
    surf = z_test + 0.03*np.sin(2.5*np.pi*yy + 0.5) + 0.05*yy**2
    ax.add_patch(_patches().Polygon(np.r_[np.c_[surf, yy], [[z_test + 0.25, 0.5],
                                                          [z_test + 0.25, -0.5]]],
                                    closed=True, facecolor="0.8", edgecolor="0.3", zorder=3))
    label(ax, z_test + 0.12, -0.6, "surface under test\n(wavefront error W)", va="top")
    wavefront(ax, 3.7, 0.0, h, amplitude=0.06, color=TEST)
    arrow(ax, 4.15, 0.42, 3.55, 0.42, color=TEST, text="test wave", text_pos=(3.85, 0.55),
          va="bottom")
    # reference arm along +y
    y_ref = 2.0
    band(ax, [z_bs + h, z_bs + h], [0.0, y_ref], [z_bs - h, z_bs - h], [0.0, y_ref],
         color=LASER)
    ax.plot([z_bs - 0.5, z_bs + 0.5], [y_ref, y_ref], color="0.25", lw=4, solid_capstyle="butt",
            zorder=4)
    ax.add_patch(_patches().Rectangle((z_bs - 0.3, y_ref + 0.04), 0.6, 0.22, facecolor="#e6d3a3",
                                      edgecolor="#8c6d1f", hatch="////", zorder=4))
    label(ax, z_bs + 0.6, y_ref + 0.15, "reference mirror on a PZT:\n"
          "shift by λ/8 → phase step δ = π/2 (PSI),\ntilt → carrier fringes (Fourier method)",
          ha="left", fontsize=8)
    arrow(ax, z_bs - 0.65, y_ref - 0.15, z_bs - 0.65, y_ref + 0.15, style="<->", color="#8c6d1f")
    wavefront(ax, z_bs, 1.2, h, vertical=False, color=REFERENCE)
    arrow(ax, z_bs - 0.42, 1.55, z_bs - 0.42, 0.95, color=REFERENCE, text="reference\nwave",
          text_pos=(z_bs - 0.48, 1.25), ha="right")
    # recombined beams towards the camera along -y, through a telescope
    lenses = [(-0.9, 0.5), (-1.65, 0.25)]
    yt, zt = paraxial_ray(lenses, 0.0, h, 0.0, -2.25)
    yb, zb = paraxial_ray(lenses, 0.0, -h, 0.0, -2.25)
    band(ax, z_bs + zt, yt, z_bs + zb, yb, color="#8e5ba8")
    rotated_lens(ax, z_bs, -0.9, 1.15*h, text="imaging optics\n(test surface → camera)")
    rotated_lens(ax, z_bs, -1.65, 0.75*h)
    rotated_detector(ax, z_bs, -2.3, 0.3, text="camera:  I = a + b cos(φ − δ)", rotate=90,
                     text_offset=0.4)
    beam_splitter(ax, z_bs, 0.0, 0.9, "/", text="beam\nsplitter", text_dy=-0.35)
    _finish(ax, (-1.8, 6.4), (-2.6, 2.5), title)


def fizeau_interferometer(ax, cat_eye=True, title=None):
    """Sketch of a Fizeau interferometer with a transmission sphere measuring
    the radius of a lens surface.

    The laser light, focused into a pinhole, diverges through a beam
    splitter and is collimated. The transmission sphere (TS) turns the plane
    wave into a spherical wave; its last surface, concentric with the focus,
    reflects part of the light back as the reference wave. The test surface
    on a length measuring stage reflects the test wave. In the confocal
    position (solid) the centre of curvature of the test surface lies in
    the focus, in the cat's eye position (dashed) its vertex; the stage
    travel between the two nulls is the radius R. The returning waves are
    focused through the beam splitter into a small stop and imaged onto the
    camera.

    Parameters
    ----------
    ax : matplotlib Axes
    cat_eye : bool, optional
        Draw the cat's eye position of the test surface as well. Defaults to
        True.
    title : str, optional
    """

    z_ph, z_col, f_col = -0.7, 1.6, 2.3
    z_bs = 0.35
    h = 0.8
    # laser, focusing lens, pinhole
    lasers_z = -1.05
    zl, yl = paraxial_ray([(lasers_z, 0.35)], lasers_z - 0.3, 0.08, 0.0, z_ph)
    zl2, yl2 = paraxial_ray([(lasers_z, 0.35)], lasers_z - 0.3, -0.08, 0.0, z_ph)
    band(ax, zl, yl, zl2, yl2)
    laser(ax, lasers_z - 0.3, 0.0, length=1.2, height=0.28, text="HeNe laser")
    lens(ax, lasers_z, 0.15)
    stop(ax, z_ph, 0.3, openings=((0, 0.02),), width=0.03)
    label(ax, z_ph, -0.38, "pinhole", va="top", fontsize=8)
    # diverging to the collimator, collimated to the TS
    z_ts, f_ts = 2.4, 2.0
    z_f = z_ts + f_ts
    u = h/(z_col - z_ph)
    band(ax, [z_ph, z_col, z_ts - 0.2], [0, h, h], [z_ph, z_col, z_ts - 0.2], [0, -h, -h])
    lens(ax, z_col, 1.12*h, text="collimator", text_y=-1.0)
    # transmission sphere: front surface weakly convex, back surface concentric with the focus
    R_ref = f_ts - 0.2
    yy = np.linspace(-0.95, 0.95, 61)
    front = z_ts + 0.1 - 0.3*(1 - (yy/0.95)**2)
    back = z_f - np.sqrt(R_ref**2 - yy**2)
    ax.add_patch(_patches().Polygon(np.r_[np.c_[front, yy], np.c_[back, yy][::-1]], closed=True,
                                    facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
    ax.plot(back, yy, color=REFERENCE, lw=2, zorder=4)
    label(ax, z_ts + 0.1, -1.05, "transmission sphere\n(last surface: reference)", va="top")
    # converging test wave to the focus
    R_t = 0.9
    z_conf = z_f - R_t
    for y0 in np.linspace(-h, h, 7):
        z_start = z_f - np.sqrt(R_ref**2 - y0**2)
        # straight to the focus, ending on the test surface (a sphere around the focus)
        d = np.hypot(z_f - z_start, y0)
        frac = 1 - R_t/d
        ax.plot([z_start, z_start + frac*(z_f - z_start)], [y0, y0*(1 - frac)], color=LASER,
                lw=0.9, zorder=2)
        ax.plot([z_ts - 0.2, z_start], [y0, y0], color=LASER, lw=0.9, zorder=3.5, alpha=0.6)
    sphere(ax, z_conf, 0.0, R_t, 0.55, glass=0.35, color=TEST, lw=2.2)
    label(ax, z_conf + 0.15, -0.65, "test surface,\nconfocal", va="top", color=TEST)
    ax.plot([z_f], [0.0], "o", color="0.2", ms=3, zorder=6)
    label(ax, z_f, 0.12, "focus", fontsize=8, va="bottom")
    if cat_eye:
        sphere(ax, z_f, 0.0, R_t, 0.55, color=TEST, lw=1.2, ls="--")
        label(ax, z_f + 0.3, 0.62, "cat's eye", fontsize=8, color=TEST, ha="left")
        arrow(ax, z_conf, -1.2, z_f, -1.2, style="<->", text="stage travel = R",
              text_pos=((z_conf + z_f)/2, -1.27), va="top")
        ax.plot([z_conf, z_conf], [-0.6, -1.25], color="0.5", lw=0.6, ls=":")
        ax.plot([z_f, z_f], [-0.1, -1.25], color="0.5", lw=0.6, ls=":")
    # returning waves: reflected up by the beam splitter, focused into a stop, imaged on the camera
    w_bs = u*(z_bs - z_ph)
    y_foc = z_bs - z_ph
    band(ax, [z_bs - w_bs, z_bs], [0.0, y_foc], [z_bs + w_bs, z_bs], [0.0, y_foc],
         color="#8e5ba8")
    ax.add_patch(_patches().Rectangle((z_bs - 0.3, y_foc - 0.015), 0.27, 0.03, facecolor=METAL,
                                      zorder=4))
    ax.add_patch(_patches().Rectangle((z_bs + 0.03, y_foc - 0.015), 0.27, 0.03, facecolor=METAL,
                                      zorder=4))
    y_il, f_il = y_foc + 0.45, 0.45
    band(ax, [z_bs, z_bs + 0.2, z_bs + 0.2], [y_foc, y_il, y_il + 0.5],
         [z_bs, z_bs - 0.2, z_bs - 0.2], [y_foc, y_il, y_il + 0.5], color="#8e5ba8")
    rotated_lens(ax, z_bs, y_il, 0.26, text="imaging lens", text_offset=0.35)
    rotated_detector(ax, z_bs, y_il + 0.55, 0.3, text="camera: test against\nreference wave",
                     text_offset=0.4)
    beam_splitter(ax, z_bs, 0.0, 0.7, "\\")
    label(ax, z_bs + 0.35, -0.6, "beam\nsplitter", va="top", fontsize=8)
    _finish(ax, (-2.4, 5.6), (-1.6, y_il + 1.0), title)


def fizeau_flat_test(ax, focus="test", title=None):
    """Sketch of a Fizeau interferometer testing a flat with polishing
    ripple, and the plane the camera is focused on.

    As in fizeau_interferometer(), the laser light diverges from a pinhole
    through a beam splitter and is collimated. A transmission flat replaces
    the transmission sphere: its last surface (blue) reflects the reference
    wave, the test flat (red, its ripple exaggerated) a cavity length L
    behind it the test wave. Both are focused into a small stop and imaged
    onto the camera. The camera images one plane of the cavity (dotted):
    the test surface (focus="test") or the reference surface
    (focus="reference"). The ripple diffracts weak orders at the angles
    wavelength/period (dashed), which separate from the specular beam over
    the cavity and are clipped by the stop if they are steep enough.

    Parameters
    ----------
    ax : matplotlib Axes
    focus : {"test", "reference"}, optional
        Plane imaged onto the camera.
    title : str, optional
    """

    z_ph, z_col = -0.7, 1.6
    z_bs = 0.35
    h = 0.8
    lasers_z = -1.05
    zl, yl = paraxial_ray([(lasers_z, 0.35)], lasers_z - 0.3, 0.08, 0.0, z_ph)
    zl2, yl2 = paraxial_ray([(lasers_z, 0.35)], lasers_z - 0.3, -0.08, 0.0, z_ph)
    band(ax, zl, yl, zl2, yl2)
    laser(ax, lasers_z - 0.3, 0.0, length=1.2, height=0.28, text="HeNe laser")
    lens(ax, lasers_z, 0.15)
    stop(ax, z_ph, 0.3, openings=((0, 0.02),), width=0.03)
    label(ax, z_ph, -0.38, "pinhole", va="top", fontsize=8)
    u = h/(z_col - z_ph)
    z_tf, t_tf = 2.2, 0.22
    z_ref = z_tf + t_tf
    z_test = z_ref + 1.6
    band(ax, [z_ph, z_col, z_test], [0, h, h], [z_ph, z_col, z_test], [0, -h, -h])
    lens(ax, z_col, 1.12*h, text="collimator", text_y=-1.0)
    # transmission flat, slightly wedged; its back surface is the reference
    ax.add_patch(_patches().Polygon([(z_tf, -0.95), (z_tf + 0.06, 0.95), (z_ref, 0.95),
                                     (z_ref, -0.95)], closed=True, facecolor=GLASS,
                                    edgecolor=EDGE, lw=1, zorder=3))
    ax.plot([z_ref, z_ref], [-0.95, 0.95], color=REFERENCE, lw=2, zorder=4)
    label(ax, z_tf + 0.4, -1.05, "transmission flat\n(back: reference)", va="top")
    # test flat with an exaggerated ripple
    yy = np.linspace(-0.95, 0.95, 400)
    zz = z_test + 0.025*np.cos(2*np.pi*yy/0.16)
    ax.add_patch(_patches().Polygon(np.r_[np.c_[zz, yy], [[z_test + 0.25, 0.95],
                                                          [z_test + 0.25, -0.95]]],
                                    closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
    ax.plot(zz, yy, color=TEST, lw=1.6, zorder=4)
    label(ax, z_test + 0.12, -1.05, "test flat\n(ripple exaggerated)", va="top", color=TEST)
    arrow(ax, z_ref, 1.12, z_test, 1.12, style="<->", text="cavity L",
          text_pos=((z_ref + z_test)/2, 1.2), va="bottom")
    # diffracted orders of the ripple, leaving the test surface
    for y0 in (-0.45, 0.35):
        for s in (-1, 1):
            ax.plot([z_test, z_ref], [y0, y0 + s*0.18], color=TEST, lw=0.8, ls="--", zorder=3.5)
    # plane imaged onto the camera
    z_f = z_test if focus == "test" else z_ref
    ax.plot([z_f, z_f], [-0.9, 0.9], color="0.15", lw=1.2, ls=":", zorder=5)
    label(ax, z_f + (0.08 if focus == "test" else -0.08), 0.98,
          "imaged onto\nthe camera", fontsize=8, ha="left" if focus == "test" else "right",
          va="bottom")
    # returning waves: beam splitter, stop, imaging lens, camera
    w_bs = u*(z_bs - z_ph)
    y_foc = z_bs - z_ph
    band(ax, [z_bs - w_bs, z_bs], [0.0, y_foc], [z_bs + w_bs, z_bs], [0.0, y_foc],
         color="#8e5ba8")
    ax.add_patch(_patches().Rectangle((z_bs - 0.3, y_foc - 0.015), 0.27, 0.03, facecolor=METAL,
                                      zorder=4))
    ax.add_patch(_patches().Rectangle((z_bs + 0.03, y_foc - 0.015), 0.27, 0.03, facecolor=METAL,
                                      zorder=4))
    label(ax, z_bs + 0.35, y_foc, "stop", fontsize=8, ha="left")
    y_il = y_foc + 0.45
    band(ax, [z_bs, z_bs + 0.2, z_bs + 0.2], [y_foc, y_il, y_il + 0.5],
         [z_bs, z_bs - 0.2, z_bs - 0.2], [y_foc, y_il, y_il + 0.5], color="#8e5ba8")
    rotated_lens(ax, z_bs, y_il, 0.26, text="imaging lens", text_offset=0.35)
    rotated_detector(ax, z_bs, y_il + 0.55, 0.3, text="camera", text_offset=0.4)
    beam_splitter(ax, z_bs, 0.0, 0.7, "\\")
    label(ax, z_bs + 0.35, -0.6, "beam\nsplitter", va="top", fontsize=8)
    _finish(ax, (-2.4, 4.6), (-1.6, y_il + 1.0), title)


def cgh_null_test(ax, show="orders", title=None):
    """Sketch of a null test of a concave asphere with a computer-generated
    hologram (CGH) in the converging beam of a Fizeau transmission sphere.

    The collimated beam of the interferometer enters the transmission
    sphere (TS), whose last surface (blue) reflects the reference wave.
    The test wave converges through the CGH. Its tilt carrier sends the
    order +1 (the null wave) off axis: it focuses beside the TS focus and
    meets the asphere, which sits on the tilted axis, everywhere at normal
    incidence, so it returns on itself. The orders 0 and -1 go elsewhere;
    after the second pass, light of the wrong orders leaves at an angle and
    misses the stop in the focus of the interferometer.

    Parameters
    ----------
    ax : matplotlib Axes
    show : {"orders", "zones"}, optional
        "orders": the orders +1, 0 and -1 of the null region. "zones": the
        alignment zones around the null region instead, a Littrow ring that
        reflects the light back into the interferometer (aligns the CGH)
        and a cat's eye ring that focuses onto the vertex of the asphere
        (sets the spacing).
    title : str, optional
    """

    h = 0.75
    z_ts, z_ref = 0.55, 1.05
    z_f = 3.6  # TS focus
    z_c = 2.15  # CGH (pattern on the side facing the asphere)
    th = 0.22  # carrier angle (exaggerated)
    R_t = 2.0  # asphere radius (about its centre of curvature, near the +1 focus)
    d_c = z_f - z_c
    # converging beam half width on the CGH
    y_c = h*d_c/(z_f - z_ref)
    f1 = (z_f + d_c*(np.cos(th) - 1), d_c*np.sin(th))  # +1 focus (rotated about the CGH centre)
    # collimated beam from the interferometer
    band(ax, [-1.25, z_ts], [h, h], [-1.25, z_ts], [-h, -h])
    arrow(ax, -1.2, 1.05, -0.4, 1.05, text="from the Fizeau\ninterferometer", text_pos=(-0.8, 1.22),
          va="bottom", fontsize=8)
    arrow(ax, -0.4, -1.05, -1.2, -1.05, text="to the stop and camera", text_pos=(-0.8, -1.2),
          va="top", fontsize=8)
    # transmission sphere: a weakly convex front, the reference surface concentric with the focus
    R_ref = z_f - z_ref
    yy = np.linspace(-0.92, 0.92, 61)
    front = z_ts + 0.1 - 0.25*(1 - (yy/0.92)**2)
    back = z_f - np.sqrt(R_ref**2 - yy**2)
    ax.add_patch(_patches().Polygon(np.r_[np.c_[front, yy], np.c_[back, yy][::-1]], closed=True,
                                    facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
    ax.plot(back, yy, color=REFERENCE, lw=2, zorder=4)
    label(ax, z_ts + 0.15, -1.0, "TS\n(reference\nsurface)", va="top", fontsize=8)
    # CGH substrate
    ax.add_patch(_patches().Rectangle((z_c - 0.1, -1.0), 0.1, 2.0, facecolor=GLASS, edgecolor=EDGE,
                                      lw=1, zorder=3))
    for yk in np.linspace(-0.97, 0.97, 40):
        ax.plot([z_c, z_c + 0.03], [yk, yk + 0.02], color="0.3", lw=0.5, zorder=4)
    label(ax, z_c - 0.05, -1.08, "CGH", va="top", fontsize=9)
    # converging test wave from the reference surface to the CGH
    ys = np.linspace(-h, h, 7)
    for y0 in ys:
        z0 = z_f - np.sqrt(R_ref**2 - y0**2)
        yc = y0*d_c/(z_f - z0)
        ax.plot([z_ts - 0.05, z0], [y0, y0], color=LASER, lw=0.9, alpha=0.6, zorder=3.5)
        ax.plot([z0, z_c], [y0, yc], color=LASER, lw=0.9, zorder=2)
    # asphere: concave, centred on the +1 focus, on the tilted axis
    phi = np.linspace(-0.42, 0.42, 81) + th
    za, ya = f1[0] + R_t*np.cos(phi), f1[1] + R_t*np.sin(phi)
    ax.add_patch(_patches().Polygon(np.r_[np.c_[za, ya], np.c_[za + 0.25*np.cos(th), ya + 0.25*np.sin(th)][::-1]],
                                    closed=True, facecolor="0.88", edgecolor="0.5", lw=0.6, zorder=3))
    ax.plot(za, ya, color=TEST, lw=2.2, zorder=4)
    label(ax, za[-1] + 0.1, ya[-1] + 0.12, "concave asphere\n(on the axis of order +1)", fontsize=8,
          va="bottom", color=TEST)
    ax.plot([z_c, f1[0] + (R_t + 0.4)*np.cos(th)], [0.0, f1[1] + (R_t + 0.4)*np.sin(th)], color="0.5",
            lw=0.6, ls="-.", zorder=1)
    ax.plot([z_c, z_f + 1.4], [0.0, 0.0], color="0.5", lw=0.6, ls=":", zorder=1)
    if show == "orders":
        def order(m, color, ls, lw, to_asphere):
            fm = (z_f + d_c*(np.cos(m*th) - 1), d_c*np.sin(m*th))
            for y0 in ys:
                yc = y0*d_c/(z_f - z_ref)
                if to_asphere:
                    v = np.array([fm[0] - z_c, fm[1] - yc])
                    v /= np.hypot(*v)
                    # straight through the focus to the sphere around it
                    zz = fm[0] + R_t*v[0]
                    yy_ = fm[1] + R_t*v[1]
                    ax.plot([z_c, zz], [yc, yy_], color=color, lw=lw, ls=ls, zorder=2)
                else:
                    ext = 1.25
                    ax.plot([z_c, z_c + ext*(fm[0] - z_c)], [yc, yc + ext*(fm[1] - yc)], color=color,
                            lw=lw, ls=ls, zorder=2, alpha=0.8)
            return fm
        order(1, LASER, "-", 0.9, True)
        f0 = order(0, STRAY, "--", 0.7, False)
        fm1 = order(-1, "#8e5ba8", "--", 0.7, False)
        ax.plot(*f1, "o", color="0.2", ms=3, zorder=6)
        label(ax, f1[0] - 0.05, f1[1] + 0.13, "+1", fontsize=9, va="bottom")
        label(ax, f0[0] + 0.05, f0[1] + 0.07, "0", fontsize=9, va="bottom", color=STRAY)
        label(ax, fm1[0] + 0.05, fm1[1] - 0.08, "-1", fontsize=9, va="top", color="#8e5ba8")
        label(ax, 4.2, -1.12, "orders 0, -1 (and +2, -2, ...)\nleave at other angles", fontsize=8,
              va="top", color=STRAY)
    else:
        # alignment zones in the rim of the beam around the null region
        for y0, kind in ((h, "littrow"), (0.85*h, "cat"), (-h, "littrow"), (-0.85*h, "cat")):
            yc = y0*d_c/(z_f - z_ref)
            if kind == "littrow":
                z0 = z_f - np.sqrt(R_ref**2 - y0**2)
                arrow(ax, z_c - 0.12, yc + (yc - y0)*0.12/(z_c - z0), z0 + 0.4,
                      y0 + (yc - y0)*0.4/(z_c - z0), color=REFERENCE, lw=1.0)
            else:
                vz = f1[0] + R_t*np.cos(th) - z_c
                vy = f1[1] + R_t*np.sin(th) - yc
                ax.plot([z_c, z_c + vz], [yc, yc + vy], color="#2ca02c", lw=0.9, zorder=2)
        ax.plot([f1[0] + R_t*np.cos(th)], [f1[1] + R_t*np.sin(th)], "o", color="#2ca02c", ms=4, zorder=6)
        label(ax, z_c - 0.25, 1.12, "Littrow ring: reflects the\nlight back (aligns the CGH)",
              fontsize=8, va="bottom", color=REFERENCE)
        label(ax, 4.2, -1.12, "cat's eye ring: focuses on the vertex\n(sets the spacing)",
              fontsize=8, va="top", color="#2ca02c")
        for y0 in np.linspace(-0.6*h, 0.6*h, 5):
            yc = y0*d_c/(z_f - z_ref)
            v = np.array([f1[0] - z_c, f1[1] - yc])
            v /= np.hypot(*v)
            ax.plot([z_c, f1[0] + R_t*v[0]], [yc, f1[1] + R_t*v[1]], color=LASER, lw=0.6, alpha=0.5,
                    zorder=2)
        label(ax, 2.95, 0.62, "null region", fontsize=8, color=LASER, va="bottom")
    _finish(ax, (-1.4, 6.6), (-1.6, 1.9), title)


def _lens_under_test(ax, z_lens, f, h, n_rays=9, spherical=0.25, z_end=None, color=LASER):
    """Collimated beam through a plano-convex singlet (plane side first) with
    spherical aberration: the marginal rays cross the axis before the
    paraxial focus. Returns the rays as (z, y, slope) after the lens."""

    yy = np.linspace(-h, h, n_rays)
    t = 0.3*h
    pts_y = np.linspace(-1.12*h, 1.12*h, 41)
    back = z_lens + t/2 - t*(1 - (pts_y/(1.12*h))**2)*0 + t*((1 - (pts_y/(1.12*h))**2) - 0.5)
    ax.add_patch(_patches().Polygon(np.r_[[[z_lens - t/2, -1.12*h], [z_lens - t/2, 1.12*h]],
                                          np.c_[back, pts_y][::-1]],
                                    closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
    rays = []
    for y0 in yy:
        z_cross = z_lens + f*(1 - spherical*(y0/h)**2)
        u = -y0/(z_cross - z_lens)
        rays.append((z_lens, y0, u))
        ax.plot([z_lens - 1.2, z_lens], [y0, y0], color=color, lw=0.9, zorder=2)
        if z_end is not None:
            ax.plot([z_lens, z_end], [y0, y0 + u*(z_end - z_lens)], color=color, lw=0.9, zorder=2)
    return rays


def shack_hartmann_sensor(ax, title=None):
    """Sketch of a Shack-Hartmann measurement of a lens.

    A collimated beam passes the lens under test (a plano-convex singlet,
    plane side first, with spherical aberration: the rim rays focus short).
    An aplanatic collimator re-collimates the light behind the focus; the
    lenslet array cuts the beam into patches and focuses each onto the
    camera. A spot moves from its reference position (the lenslet axis) by
    the lenslet focal length times the local wavefront slope (exaggerated).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    z_lens, f, h = 0.0, 3.0, 0.8
    z_col, f_col = z_lens + f + 1.6, 1.6
    z_la, f_la = z_col + 1.2, 0.6
    z_cam = z_la + f_la
    rays = _lens_under_test(ax, z_lens, f, h, n_rays=9, spherical=0.12)
    label(ax, z_lens, -1.05, "lens under test\n(plane side first)", va="top")
    label(ax, z_lens - 1.0, 0.95, "collimated\ntest beam", fontsize=8)
    out = []
    for z0, y0, u in rays:
        zr, yr = paraxial_ray([(z_col, f_col)], z0, y0, u, z_la)
        ax.plot(zr, yr, color=LASER, lw=0.9, zorder=2)
        out.append((yr[-1], (yr[-1] - yr[-2])/(zr[-1] - zr[-2])))
    lens(ax, z_col, 1.0, text="collimator\n(aplanatic)")
    plane(ax, z_lens + f, 0.4, text="paraxial\nfocus", text_y=0.45)
    n = 8
    hl = 0.85
    centres = lenslet_array(ax, z_la, hl, n, text="lenslet\narray")
    detector(ax, z_cam, hl, width=0.08, text="camera")
    # spot displacements: f_la times the mean slope of the rays over each lenslet, exaggerated
    y_out = np.array([o[0] for o in out])
    s_out = np.array([o[1] for o in out])
    p = 2*hl/n
    for c in centres:
        slope = np.interp(c, y_out[::-1] if y_out[0] > y_out[-1] else y_out,
                          s_out[::-1] if y_out[0] > y_out[-1] else s_out)
        y_spot = c + 1.0*f_la*slope
        for e in (-p/2.5, p/2.5):
            ax.plot([z_la, z_cam], [c + e, y_spot], color=LASER, lw=0.7, zorder=2)
        ax.plot([z_la + 0.04, z_cam], [c, c], color="0.6", lw=0.5, ls=":", zorder=2)
        ax.plot([z_cam], [y_spot], "o", color=TEST, ms=3.5, zorder=6)
    label(ax, z_cam + 0.25, 0.0, "spot shift =\nf × local slope", ha="left", fontsize=8)
    _finish(ax, (-1.4, z_cam + 1.5), (-1.5, 1.3), title)


def phase_diversity_setup(ax, planes=(-1.0, 0.0, 1.0), title=None):
    """Sketch of a phase diversity measurement of a lens: the same lens and
    beam as in shack_hartmann_sensor(), with a camera on a focus stage that
    records the PSF in a few planes around the focus.

    Parameters
    ----------
    ax : matplotlib Axes
    planes : sequence of numbers, optional
        Camera positions relative to the best focus, in units of the drawn
        stage travel. Defaults to (-1, 0, 1).
    title : str, optional
    """

    z_lens, f, h = 0.0, 3.0, 0.8
    z_best = z_lens + f*(1 - 0.12*0.6)
    dz = 0.45
    _lens_under_test(ax, z_lens, f, h, n_rays=9, spherical=0.12, z_end=z_best + 1.3*dz*max(planes))
    label(ax, z_lens, -1.05, "lens under test\n(plane side first)", va="top")
    label(ax, z_lens - 1.0, 0.95, "collimated\ntest beam", fontsize=8)
    for p in planes:
        z = z_best + p*dz
        ax.add_patch(_patches().Rectangle((z - 0.03, -0.3), 0.06, 0.6, facecolor="0.35" if p == 0
                                          else "none", edgecolor="0.35", ls="-" if p == 0 else "--",
                                          zorder=4))
    zs = [z_best + p*dz for p in planes]
    arrow(ax, min(zs), -0.5, max(zs), -0.5, style="<->", text="camera on a focus stage:\n"
          "PSFs at known defocus", text_pos=(z_best, -0.6), va="top")
    _finish(ax, (-1.4, z_best + 2.2), (-1.5, 1.3), title)


def holography_setup(ax, microscope=False, title=None):
    """Sketch of an off-axis digital holography setup (Mach-Zehnder).

    The expanded laser beam is split into an object arm, which passes the
    sample, and a reference arm. A second beam splitter recombines them on
    the camera, the reference tilted by the angle theta that puts the
    carrier fringes into the hologram. Without a microscope (notebook 530, digital holography)
    the camera records the object wave a distance d behind the sample, with
    a microscope (notebook 531, holographic microscopy) objective and tube lens image the sample onto
    the camera (with an optional defocus).

    Parameters
    ----------
    ax : matplotlib Axes
    microscope : bool, optional
        Draw an objective and a tube lens in the object arm. Defaults to
        False.
    title : str, optional
    """

    w = 0.1
    z_bs1 = 1.0
    h = _expander(ax, -1.0, -0.7, 0.25, 0.05, 0.75, w, z_bs1)
    laser(ax, -1.0, 0.0, length=1.2, height=0.28, text="laser")
    y_ref = 2.0
    if microscope:
        z_s, z_obj, f_o, z_tube, f_t = 2.0, 2.5, 0.5, 3.8, 1.0
        z_cam = z_tube + f_t
        z_bs2 = z_cam - 0.6
    else:
        z_s = 2.6
        z_bs2, z_cam = 3.5, 4.2
    # object arm
    band(ax, [z_bs1, z_s], [h, h], [z_bs1, z_s], [-h, -h], color=LASER)
    ax.plot([z_s, z_s], [-0.45, 0.45], color="#8fbf8f", lw=4, solid_capstyle="butt", zorder=3)
    label(ax, z_s, -0.52, "sample", va="top")
    if microscope:
        lenses = [(z_obj, f_o), (z_tube, f_t)]
        zt, yt = paraxial_ray(lenses, z_s, h, 0.0, z_cam)
        zb, yb = paraxial_ray(lenses, z_s, -h, 0.0, z_cam)
        band(ax, zt, yt, zb, yb, color=LASER, alpha=0.12)
        for u in (-0.35, 0.0, 0.35):
            draw_ray(ax, lenses, z_s, 0.12, u, z_cam, color=TEST, lw=1.0, arrow=False)
        lens(ax, z_obj, 0.45, text="objective", text_y=-0.52)
        lens(ax, z_tube, 0.75, text="tube lens", text_y=-0.85)
        label(ax, z_obj + 0.55, 0.62, "object wave: image\nof the sample", color=TEST, fontsize=8,
              va="bottom")
        h_cam = 0.75
    else:
        # light scattered by the sample spreads towards the camera
        band(ax, [z_s, z_cam], [h, h], [z_s, z_cam], [-h, -h], color=LASER, alpha=0.12)
        for u in (-0.3, 0.0, 0.3):
            ax.plot([z_s, z_cam], [0.1, 0.1 + u*(z_cam - z_s)], color=TEST, lw=1.0)
        arrow(ax, z_s, -0.75, z_cam, -0.75, style="<->", text="d", text_pos=((z_s + z_cam)/2, -0.8),
              va="top")
        label(ax, (z_s + z_bs2)/2, 0.75, "object wave", color=TEST, fontsize=8, va="bottom")
        h_cam = 0.5
    # reference arm: up, along, down, then tilted onto the camera
    band(ax, [z_bs1 - h, z_bs1 - h, z_bs2 + h, z_bs2 + h], [0.0, y_ref + h, y_ref + h, 0.0],
         [z_bs1 + h, z_bs1 + h, z_bs2 - h, z_bs2 - h], [0.0, y_ref - h, y_ref - h, 0.0],
         color=REFERENCE, alpha=0.15)
    theta = np.radians(12)
    d = z_cam - z_bs2
    band(ax, [z_bs2, z_cam], [h, d*np.tan(theta) + h], [z_bs2, z_cam], [-h, d*np.tan(theta) - h],
         color=REFERENCE, alpha=0.15)
    mirror(ax, z_bs1, y_ref, 0.6, np.pi/4)
    mirror(ax, z_bs2, y_ref, 0.6, -np.pi/4)
    label(ax, (z_bs1 + z_bs2)/2, y_ref + h + 0.08, "reference wave", color=REFERENCE,
          va="bottom", fontsize=9)
    beam_splitter(ax, z_bs1, 0.0, 0.6, "/")
    beam_splitter(ax, z_bs2, 0.0, 0.6, "\\")
    detector(ax, z_cam, h_cam, width=0.08)
    label(ax, z_cam + 0.15, -h_cam - 0.05, "camera: hologram\n|O + R|²", va="top", ha="left")
    label(ax, z_cam - 0.1, h_cam + 0.12, "θ: off-axis\nreference", color=REFERENCE, fontsize=8,
          va="bottom", ha="right")
    label(ax, -0.4, -0.45, "beam expander", va="top", fontsize=8)
    _finish(ax, (-2.3, z_cam + 1.4), (-1.2, y_ref + 0.75), title)


def fold_mirror(ax, title=None):
    """Sketch of a coated 45° fold mirror in a laser head, with the s and p
    directions.

    A collimated, circularly polarized beam meets the mirror at 45° and is
    folded towards the focusing objective. The plane of incidence is the
    plane of the drawing: p lies in it (arrows), s is normal to it (dots).
    The coating, a stack of high and low index layers, reflects s and p with
    different phases (retardance), which turns circular polarization
    elliptical.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    h = 0.35
    z_m, y_m = 2.6, 0.0
    y_obj, f_obj = 1.4, 0.8
    y_f = y_obj + f_obj
    # incident beam up to the mirror face (the line y = z - z_m), reflected beam from it
    band(ax, [-0.3, z_m + h], [h, h], [-0.3, z_m - h], [-h, -h], color=LASER)
    band(ax, [z_m + h, z_m + h, z_m], [h, y_obj, y_f], [z_m - h, z_m - h, z_m], [-h, y_obj, y_f],
         color=LASER)
    rotated_lens(ax, z_m, y_obj, 1.2*h, text="objective", text_offset=0.55)
    ax.plot([z_m], [y_f], "o", color=TEST, ms=4, zorder=6)
    label(ax, z_m + 0.12, y_f + 0.05, "focus", ha="left", fontsize=8)
    # mirror substrate with the layer stack on its front face ("/" orientation)
    L = 1.3
    a = np.pi/4
    t_dir = np.array([np.sin(a), np.cos(a)])           # along the face
    n_dir = np.array([np.cos(a), -np.sin(a)])          # into the substrate
    c = np.array([z_m, y_m])
    sub = [c - t_dir*L/2, c + t_dir*L/2, c + t_dir*L/2 + 0.25*n_dir, c - t_dir*L/2 + 0.25*n_dir]
    ax.add_patch(_patches().Polygon(sub, closed=True, facecolor="0.85", edgecolor="0.4", lw=1,
                                    zorder=3))
    for k in range(6):
        d0, d1 = -0.012*(k + 1), -0.012*k
        quad = [c - t_dir*L/2 + d0*n_dir, c + t_dir*L/2 + d0*n_dir, c + t_dir*L/2 + d1*n_dir,
                c - t_dir*L/2 + d1*n_dir]
        ax.add_patch(_patches().Polygon(quad, closed=True, facecolor="#3b6ea5" if k % 2 == 0
                                        else "#cfe0f1", edgecolor="none", zorder=4))
    label(ax, z_m + 0.55, -0.55, "45° mirror: (HL)$^N$H stack\non fused silica", ha="left",
          va="top")
    # p (in plane) and s (out of plane) on the incident and reflected beam
    pc = "#6a3d9a"

    def s_symbol(z, y):
        ax.plot([z], [y], "o", color=pc, ms=8, mfc="white", mew=1.2, zorder=6)
        ax.plot([z], [y], "o", color=pc, ms=2.5, zorder=7)

    for zz in (0.4, 1.3):
        arrow(ax, zz, -0.25, zz, 0.25, style="<->", color=pc)
        s_symbol(zz + 0.2, 0.0)
    arrow(ax, z_m - 0.25, 0.85, z_m + 0.25, 0.85, style="<->", color=pc)
    s_symbol(z_m, 1.05)
    label(ax, -0.3, -0.45, "collimated beam, circularly polarized\n"
          "p: in the plane of incidence (arrows)\ns: normal to it (circles)", va="top", ha="left",
          fontsize=8, color=pc)
    label(ax, z_m + 0.5, 0.95, "r$_p$/r$_s$ = |r$_p$/r$_s$| e$^{iΔ}$:\nretardance Δ turns\n"
          "circular into elliptical", ha="left", fontsize=8, color=pc)
    _finish(ax, (-0.5, z_m + 2.0), (-1.0, y_f + 0.3), title)


def _fold(y, h):
    """Unfold the reflections in a light pipe of half width h."""

    t = np.mod(y + h, 4*h)
    return np.where(t < 2*h, t - h, 3*h - t)


def krf_illuminator(ax, title=None):
    """Sketch of the KrF illuminator of notebook 823, unfolded and not to
    scale.

    Secondary source (laser, beam shaper and diffuser), zoom-axicon
    objective (its directions become positions in the pupil plane 30, where
    the size of the illuminated disk is sigma and the axicons make it a
    ring), coupling lens (pupil plane 30 to the rod entrance), the glass rod
    (a kaleidoscope that makes the field uniform) with the masking blades at
    its exit, and the REMA objective that images the rod exit onto the
    reticle with its diaphragm in a pupil plane. Pupil planes (P) and field
    planes (F) are marked. The rays are paraxial, every group drawn as one
    thin lens.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    z_src, f_z = 0.0, 1.5
    z_zoom = z_src + f_z
    z_p30 = z_zoom + f_z
    f_c = 1.0
    z_c = z_p30 + f_c
    z_r0, z_r1, h_rod = z_c + f_c, z_c + f_c + 4.0, 0.3
    f_a, f_b = 0.6, 1.2
    z_a = z_r1 + f_a
    z_d = z_a + f_a
    z_b = z_d + f_b
    z_ret = z_b + f_b
    UV = "#7b3fa0"
    # parts
    ax.add_patch(_patches().Rectangle((z_src - 1.4, -0.2), 0.9, 0.4, facecolor="0.3", zorder=4))
    label(ax, z_src - 0.95, 0.0, "KrF\nlaser", color="white", fontsize=8, zorder=5)
    ax.annotate("", xy=(z_src - 0.08, 0.0), xytext=(z_src - 0.5, 0.0),
                arrowprops=dict(arrowstyle="-|>", color=UV, lw=1.2, mutation_scale=9))
    ax.plot([z_src, z_src], [-0.15, 0.15], color=UV, lw=4, solid_capstyle="butt", zorder=4)
    label(ax, z_src - 0.5, -0.6, "beam shaper,\ndiffuser:\nsecondary source", va="top", fontsize=8)
    ax.add_patch(_patches().FancyBboxPatch((z_zoom - 0.75, -0.95), 1.5, 1.9,
                                           boxstyle="round,pad=0.02", facecolor="none",
                                           edgecolor="0.6", ls="--", lw=0.8, zorder=1))
    lens(ax, z_zoom - 0.5, 0.75)
    lens(ax, z_zoom + 0.5, 0.75)
    # axicon pair in contact (conventional setting)
    zz = z_zoom
    ax.add_patch(_patches().Polygon([(zz - 0.3, -0.75), (zz - 0.3, 0.75), (zz - 0.12, 0.75),
                                     (zz + 0.06, 0.0), (zz - 0.12, -0.75)],
                                    closed=True, facecolor=GLASS, edgecolor=EDGE, zorder=3))
    ax.add_patch(_patches().Polygon([(zz - 0.12, 0.75), (zz + 0.28, 0.75), (zz + 0.28, -0.75),
                                     (zz - 0.12, -0.75), (zz + 0.06, 0.0)],
                                    closed=True, facecolor="#dceaf6", edgecolor=EDGE, zorder=3))
    label(ax, z_zoom, -1.0, "zoom-axicon objective\n(σ zoom; axicons\napart: annular)",
          va="top", fontsize=8)
    plane(ax, z_p30, 0.9, text="pupil plane 30\n+ diffuser", fontsize=8)
    lens(ax, z_c, 0.9, text="coupling\nlens", text_y=-1.0, fontsize=8)
    ax.add_patch(_patches().Rectangle((z_r0, -h_rod), z_r1 - z_r0, 2*h_rod, facecolor=GLASS,
                                      edgecolor=EDGE, lw=1, zorder=1))
    label(ax, (z_r0 + z_r1)/2, -h_rod - 0.1, "glass rod: kaleidoscope, uniform field", va="top",
          fontsize=8)
    for sgn in (1, -1):
        ax.add_patch(_patches().Rectangle((z_r1 + 0.03, sgn*h_rod - (0.2 if sgn < 0 else 0)),
                                          0.05, 0.2, facecolor=METAL, zorder=4))
    label(ax, z_r1 + 0.05, h_rod + 0.25, "masking\nblades", fontsize=8, va="bottom")
    lens(ax, z_a, 0.7)
    stop(ax, z_d, 0.9, openings=((0, 0.45),), width=0.04)
    lens(ax, z_b, 1.1)
    label(ax, (z_a + z_b)/2, -1.05, "REMA objective\n(diaphragm in plane 14)", va="top",
          fontsize=8)
    ax.plot([z_ret, z_ret], [-0.75, 0.75], color="0.2", lw=2, ls=(0, (2, 1.5)), zorder=4)
    label(ax, z_ret, -0.82, "reticle", va="top", fontsize=8)
    ax.annotate("", xy=(z_ret + 0.9, 0.0), xytext=(z_ret + 0.1, 0.0),
                arrowprops=dict(arrowstyle="-|>", color="0.4", lw=1, mutation_scale=9))
    label(ax, z_ret + 0.5, 0.12, "projection\nlens", fontsize=8, va="bottom", color="0.4")
    # paraxial rays: source points with a fan of directions
    for y_s, col in ((0.0, UV), (0.12, "#c51b7d")):
        for u in np.linspace(-0.25, 0.25, 5):
            z1, y1 = paraxial_ray([(z_zoom, f_z), (z_c, f_c)], z_src, y_s, u, z_r0)
            ax.plot(z1, y1, color=col, lw=0.8, alpha=0.85, zorder=2)
            v = (y1[-1] - y1[-2])/(z1[-1] - z1[-2])
            zz = np.linspace(z_r0, z_r1, 200)
            ax.plot(zz, _fold(y1[-1] + v*(zz - z_r0), h_rod), color=col, lw=0.8, alpha=0.85,
                    zorder=2)
            # exit: position folded, direction flipped with every reflection
            y_unf = y1[-1] + v*(z_r1 - z_r0)
            n_ref = np.floor((y_unf + h_rod)/(2*h_rod))
            v_out = v*(-1)**n_ref
            z2, y2 = paraxial_ray([(z_a, f_a), (z_b, f_b)], z_r1, float(_fold(y_unf, h_rod)), v_out,
                                  z_ret)
            ax.plot(z2, y2, color=col, lw=0.8, alpha=0.85, zorder=2)
    for z_, txt in [(z_p30, "P"), (z_d, "P"), (z_r1, "F"), (z_ret, "F")]:
        label(ax, z_, -1.6, txt, fontsize=10, color="#b35900" if txt == "P" else "#1f5f8b",
              weight="bold")
    label(ax, (z_src + z_ret)/2, -1.9, "P: pupil planes (positions = directions on the reticle,"
          " σ)    F: field planes (conjugate to the reticle)", fontsize=8, color="0.3")
    _finish(ax, (z_src - 1.5, z_ret + 1.0), (-2.05, 1.3), title)


def spatial_filter(ax, pinhole=True, title=None):
    """Sketch of a spatial filter: a 3x beam expander with a pinhole in the
    common focus (the setup of notebook 452, Gaussian beam decomposition).

    The clean part of the input beam (orange) is focused onto the axis and
    passes the pinhole. Light that travels in other directions, from a
    ghost reflection or from phase ripple (red), is focused beside the axis
    and blocked. The second lens collimates the filtered beam.

    Parameters
    ----------
    ax : matplotlib Axes
    pinhole : bool, optional
        Draw the pinhole (otherwise the ghost passes and crosses the output
        beam). Defaults to True.
    title : str, optional
    """

    f1, f2 = 1.2, 3.6
    z1 = 0.0
    z_ph = z1 + f1
    z2 = z_ph + f2
    z_end = z2 + 1.5
    w = 0.35
    lenses = [(z1, f1), (z2, f2)]
    zt, yt = paraxial_ray(lenses, z1 - 1.5, w, 0.0, z_end)
    zb, yb = paraxial_ray(lenses, z1 - 1.5, -w, 0.0, z_end)
    band(ax, zt, yt, zb, yb, color=LASER)
    # a ghost: a weaker beam at a small angle, focused beside the pinhole
    u_g = 0.08
    end_g = z_ph if pinhole else z_end
    for y0 in (-0.6*w, 0.0, 0.6*w):
        z, y = paraxial_ray(lenses, z1 - 1.5, y0 - u_g*1.5, u_g, end_g)
        ax.plot(z, y, color=TEST, lw=0.9, ls="--", zorder=2)
    lens(ax, z1, 1.3*w, text="lens 1")
    lens(ax, z2, 3.3*w, text="lens 2")
    if pinhole:
        stop(ax, z_ph, 0.9, openings=((0, 0.06),), width=0.05, text="pinhole in the\n"
             "back focal plane", text_y=-1.0)
    else:
        plane(ax, z_ph, 0.9, text="no pinhole")
    label(ax, z1 - 0.9, 0.55, "clean beam\n+ ghost (dashed)", fontsize=8, va="bottom")
    label(ax, z_end - 0.3, -3.1*w - 0.12, "filtered and\nexpanded beam" if pinhole else
          "ghost crosses the\nexpanded beam", fontsize=8, va="top")
    arrow(ax, z_ph + 0.15, f1*u_g + 0.25, z_ph + 0.02, f1*u_g + 0.02, color=TEST,
          text="x = f₁ θ", text_pos=(z_ph + 0.2, f1*u_g + 0.3), ha="left", va="bottom")
    _finish(ax, (z1 - 1.6, z_end + 0.1), (-1.6, 1.4), title)


def _spiral_plate(ax, z, h, step=0.24, base=0.06, text=None, text_y=None, fontsize=9):
    # meridional section of a spiral phase plate: the azimuths pi/2 (top) and
    # 3*pi/2 (bottom) have a quarter and three quarters of the full step, and
    # the step of the plate edge runs through the axis
    mpatches = _patches()
    for y0, y1, t in ((0.0, h, base + step/4), (-h, 0.0, base + 3*step/4)):
        ax.add_patch(mpatches.Rectangle((z - base/2, y0), t, y1 - y0, facecolor=GLASS,
                                        edgecolor=EDGE, lw=1, zorder=3))
    ax.plot([z - base/2 - 0.05, z + base/2 + step + 0.05], [0, 0], color="0.4", lw=0.6, ls=":",
            zorder=4)
    if text:
        label(ax, z + step/2, -1.15*h if text_y is None else text_y, text, fontsize=fontsize,
              va="top")


def _profile_image(ax, z, y, size, image, cmap=None):
    # a small intensity pattern drawn into the sketch, centred at (z, y), on
    # a white background (magma_r fading to white at zero, as in the notebooks)
    if cmap is None:
        from matplotlib import colormaps
        from matplotlib.colors import ListedColormap
        t = np.linspace(0, 1, 256)[:, None]
        cmap = ListedColormap(1 - (1 - colormaps["magma_r"](t[:, 0])[:, :3])*np.clip(t/0.15, 0, 1))
    ax.imshow(image/image.max(), extent=[z - size/2, z + size/2, y - size/2, y + size/2],
              origin="lower", cmap=cmap, zorder=6, interpolation="bilinear")
    ax.add_patch(_patches().Rectangle((z - size/2, y - size/2), size, size, facecolor="none",
                                      edgecolor="0.4", lw=0.8, zorder=7))


def vortex_interferometer(ax, reference="tilted", title=None):
    """Sketch of a Mach-Zehnder interferometer that measures the charge of an
    optical vortex (notebook 116, optical vortices).

    The expanded laser beam is split. In one arm a spiral phase plate makes
    the vortex beam, the other arm is the reference. A second beam splitter
    superposes both on a camera. A tilted plane reference gives straight
    fringes with a fork of ``|l|`` extra fringes at the vortex; a spherical
    reference (a lens in the reference arm) gives l spiral arms whose sense
    of rotation is the sign of l.

    Parameters
    ----------
    ax : matplotlib Axes
    reference : {"tilted", "spherical"}, optional
        Kind of reference wave. Defaults to "tilted".
    title : str, optional
    """

    w = 0.1
    z_bs1, z_bs2, z_cam = 1.0, 3.5, 4.2
    h = _expander(ax, -1.0, -0.7, 0.25, 0.05, 0.75, w, z_bs1)
    laser(ax, -1.0, 0.0, length=1.2, height=0.28, text="laser")
    y_ref = 2.0
    z_spp = 2.0
    # vortex arm
    band(ax, [z_bs1, z_bs2], [h, h], [z_bs1, z_bs2], [-h, -h], color=LASER)
    band(ax, [z_bs2, z_cam], [h, h], [z_bs2, z_cam], [-h, -h], color=LASER)
    _spiral_plate(ax, z_spp, 0.45, text="spiral phase plate\nexp(i l φ)", text_y=-0.55)
    label(ax, (z_spp + z_bs2)/2 + 0.1, 0.42, "vortex beam", color=TEST, fontsize=8, va="bottom")
    # reference arm: up, along, down
    band(ax, [z_bs1 - h, z_bs1 - h, z_bs2 + h, z_bs2 + h], [0.0, y_ref + h, y_ref + h, 0.0],
         [z_bs1 + h, z_bs1 + h, z_bs2 - h, z_bs2 - h], [0.0, y_ref - h, y_ref - h, 0.0],
         color=REFERENCE, alpha=0.15)
    mirror(ax, z_bs1, y_ref, 0.6, np.pi/4)
    mirror(ax, z_bs2, y_ref, 0.6, -np.pi/4)
    d = z_cam - z_bs2
    if reference == "spherical":
        z_l = (z_bs1 + z_bs2)/2
        rotated_lens(ax, z_l, y_ref, 1.8*h, rotate=0)
        label(ax, z_l, y_ref + 1.8*h + 0.06, "lens: spherical reference wave", color=REFERENCE,
              va="bottom", fontsize=9)
        band(ax, [z_bs2, z_cam], [h, 1.6*h], [z_bs2, z_cam], [-h, -1.6*h], color=REFERENCE,
             alpha=0.15)
        cam_text = "camera: spiral with\n|l| arms"
    else:
        theta = np.radians(12)
        band(ax, [z_bs2, z_cam], [h, d*np.tan(theta) + h], [z_bs2, z_cam],
             [-h, d*np.tan(theta) - h], color=REFERENCE, alpha=0.15)
        label(ax, (z_bs1 + z_bs2)/2, y_ref + h + 0.08, "tilted plane reference wave",
              color=REFERENCE, va="bottom", fontsize=9)
        cam_text = "camera: fork with\n|l| extra fringes"
    beam_splitter(ax, z_bs1, 0.0, 0.6, "/")
    beam_splitter(ax, z_bs2, 0.0, 0.6, "\\")
    detector(ax, z_cam, 0.5, width=0.08)
    label(ax, z_cam + 0.15, -0.55, cam_text, va="top", ha="left")
    label(ax, -0.4, -0.45, "beam expander", va="top", fontsize=8)
    _finish(ax, (-2.3, z_cam + 1.4), (-1.2, y_ref + 0.75), title)


def mode_converter(ax, title=None, images=None):
    """Sketch of the pi/2 cylindrical lens mode converter of Beijersbergen et
    al. (notebook 116, optical vortices).

    Two cylindrical lenses of focal length f (power in the plane of the
    drawing) a distance d = sqrt(2)*f apart turn a Hermite-Gaussian mode
    HG_n0 whose axes are at 45° to the cylinder axes into the
    Laguerre-Gaussian mode LG_0n, and back. The beam has its waist in the
    middle between the lenses with the Rayleigh length (1 + 1/sqrt(2))*f.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    images : tuple of two 2d arrays, optional
        Intensity patterns drawn before and behind the converter (e.g. an
        HG mode at 45° and the LG mode).
    """

    f = 1.4
    d = np.sqrt(2)*f
    z1, z2 = 0.0, d
    zc = d/2
    zR = (1 + 1/np.sqrt(2))*f
    w0 = 0.28
    zz = np.linspace(z1 - 1.6, z2 + 1.6, 200)
    # the Gaussian envelope in the plane of the lenses (the waist between them)
    ww = w0*np.sqrt(1 + ((zz - zc)/zR)**2)
    band(ax, zz, ww, zz, -ww, color=LASER)
    for z_ in (z1, z2):
        ax.add_patch(_patches().Rectangle((z_ - 0.05, -0.6), 0.1, 1.2, facecolor=GLASS,
                                          edgecolor=EDGE, lw=1, zorder=3))
        label(ax, z_, -0.68, "cylindrical\nlens f", va="top", fontsize=8)
    plane(ax, zc, 0.5, text="waist", text_y=0.55)
    arrow(ax, z1, 0.85, z2, 0.85, style="<->", text="d = √2 f", text_pos=(zc, 0.92), va="bottom")
    label(ax, zc, -1.15, "Rayleigh length of the beam: z_R = (1 + 1/√2) f", fontsize=8,
          color="0.3")
    if images is not None:
        _profile_image(ax, z1 - 1.0, 0.0, 0.9, images[0])
        _profile_image(ax, z2 + 1.0, 0.0, 0.9, images[1])
        label(ax, z1 - 1.0, -0.6, "HG$_{n0}$ at 45°", fontsize=8, va="top")
        label(ax, z2 + 1.0, -0.6, "LG$_{0n}$", fontsize=8, va="top")
    _finish(ax, (z1 - 1.6, z2 + 1.6), (-1.3, 1.25), title)


def axicon_bessel(ax, obstacle=True, title=None):
    """Sketch of a Bessel beam made by an axicon, optionally with an
    obstacle in the Bessel zone (the setup of notebook 115, Bessel and Airy beams).

    A collimated beam of radius w falls on an axicon (a glass cone), which
    tilts all rays towards the axis by the same angle θ. The two halves of
    the beam cross in a diamond, the Bessel zone, which ends at
    z_max = w/tan θ. An opaque disk of radius a in the zone blocks the rays
    that would have crossed the axis behind it; they are missing only in a
    triangle of length a/tan θ (the shadow, white), and the rays that pass
    beside the obstacle fill the axis again behind it.

    Parameters
    ----------
    ax : matplotlib Axes
    obstacle : bool, optional
        Draw the obstacle and its shadow. Defaults to True.
    title : str, optional
    """

    mpatches = _patches()
    w, u = 0.6, 0.16           # beam radius, deflection angle (exaggerated)
    z_max = w/u
    z_end = 1.25*z_max
    # input beam
    band(ax, [-1.4, 0.0], [w, w], [-1.4, 0.0], [-w, -w], color=LASER)
    # the two halves of the cone: rays of the upper half go down and vice versa
    for sgn in (1, -1):
        band(ax, [0.0, z_end], [sgn*w, sgn*(w - u*z_end)], [0.0, z_end], [0.0, -sgn*u*z_end],
             color=LASER, alpha=0.18)
    zone = mpatches.Polygon([(0.0, 0.0), (z_max/2, w/2), (z_max, 0.0), (z_max/2, -w/2)],
                            closed=True, facecolor=LASER, edgecolor="none", alpha=0.25, zorder=1.2)
    ax.add_patch(zone)
    z_shadow = (0.38*z_max, 0.38*z_max + 0.14/u) if obstacle else (z_max, z_max)
    ax.plot([0.0, z_shadow[0]], [0.0, 0.0], color=LASER, lw=2.2, zorder=2)
    ax.plot([z_shadow[1], z_max], [0.0, 0.0], color=LASER, lw=2.2, zorder=2)
    # the axicon: flat entrance face, conical exit face
    ha, t0, t1 = 1.25*w, 0.06, 0.22
    ax.add_patch(mpatches.Polygon([(-t0, -ha), (-t0, ha), (t0, ha), (t1, 0.0), (t0, -ha)],
                                  closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
    label(ax, 0.0, -1.15*ha, "axicon", va="top")
    label(ax, -0.7, w + 0.12, "collimated beam,\nradius w", fontsize=8, va="bottom")
    arrow(ax, 0.55, 0.62, 0.36, w - 0.36*u - 0.01, text="θ", text_pos=(0.62, 0.66),
          ha="left", va="bottom")
    label(ax, z_max, -0.12, "z_max = w / tan θ", fontsize=8, va="top", ha="left")
    if obstacle:
        z0, a = 0.38*z_max, 0.14
        for sgn in (1, -1):  # rays blocked by the obstacle: a missing strip in each half
            dz = z_end - z0
            ax.add_patch(mpatches.Polygon([(z0, a), (z_end, a - sgn*u*dz), (z_end, -a - sgn*u*dz),
                                           (z0, -a)], closed=True, facecolor="white",
                                          edgecolor="none", alpha=0.55, zorder=1.6))
        ax.add_patch(mpatches.Polygon([(z0, a), (z0 + a/u, 0.0), (z0, -a)], closed=True,
                                      facecolor="white", edgecolor="0.4", ls="--", lw=0.8,
                                      zorder=1.7))
        ax.add_patch(mpatches.Rectangle((z0 - 0.03, -a), 0.06, 2*a, facecolor=METAL,
                                        edgecolor="none", zorder=4))
        label(ax, z0, 0.95*w, "obstacle,\nradius a", fontsize=8, va="bottom")
        ax.plot([z0, z0], [a + 0.03, 0.93*w], color="0.5", lw=0.6)
        arrow(ax, z0, -0.5*w, z0 + a/u, -0.5*w, style="<|-|>", color="0.3")
        label(ax, z0 + a/(2*u), -0.5*w - 0.06, "shadow\na / tan θ", fontsize=8, va="top",
              color="0.3")
        label(ax, z0 + a/u + 0.9, 0.12, "healed", fontsize=8, va="bottom")
    else:
        label(ax, z_max/2, 0.08, "Bessel zone", fontsize=8, va="bottom")
    _finish(ax, (-1.5, z_end + 0.1), (-1.0, 1.05), title)


def cubic_phase_airy(ax, title=None):
    """Sketch of an Airy beam made by a cubic phase plate and a lens (the
    setup of notebook 115, Bessel and Airy beams).

    The cubic phase φ ∝ y³ tilts the rays by an angle ∝ y², the same for
    both halves of the beam. Behind the lens they no longer meet in a focus
    but touch a parabola, the caustic, on which the main lobe of the Airy
    beam travels. The outer rays reach the caustic last: they carry the
    light that builds the main lobe further down the line, which is why an
    Airy beam heals.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f, w, c = 2.0, 0.7, -0.18  # focal length, beam radius, strength of the cubic phase
    z_plate, z_lens = 0.0, 0.8
    z_f = z_lens + f
    z_end = z_f + 2.0
    band(ax, [-1.3, z_plate], [w, w], [-1.3, z_plate], [-w, -w], color=LASER)
    for y0 in np.linspace(-w, w, 13):
        u = c*y0**2                # tilt from the cubic phase
        y1 = y0 + u*(z_lens - z_plate)
        u2 = u - y1/f              # thin lens
        zz = np.array([z_plate, z_lens, z_end])
        yy = np.array([y0, y1, y1 + u2*(z_end - z_lens)])
        ax.plot(zz, yy, color=LASER, lw=0.8, alpha=0.8, zorder=2)
    # the caustic: envelope of the ray family behind the lens, where d/dt of
    # y(z; t) = y1(t) + slope(t) (z - z_lens) vanishes
    d = z_lens - z_plate
    t = np.linspace(-w, w, 801)
    y1 = t + c*t**2*d
    slope = c*t**2 - y1/f
    dz = -(1 + 2*c*t*d)/(2*c*t - (1 + 2*c*t*d)/f)
    zc, yc = z_lens + dz, y1 + slope*dz
    keep = (zc > z_lens + 0.3) & (zc < z_end)
    zc, yc = zc[keep], yc[keep]
    order = np.argsort(zc)
    zc, yc = zc[order], yc[order]
    ax.plot(zc, yc, color="0.15", lw=1.6, ls="--", zorder=3)
    # plate with a cubic surface
    mpatches = _patches()
    yy = np.linspace(-1.2*w, 1.2*w, 61)
    face = z_plate + 0.08 + 0.05*(yy/w)**3
    pts = np.r_[np.c_[np.full_like(yy, z_plate - 0.08), yy], np.c_[face, yy][::-1]]
    ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1,
                                  zorder=3))
    label(ax, z_plate, -1.38*w, "cubic phase\nplate (or SLM)", va="top")
    lens(ax, z_lens, 1.25*w, text="lens, focal\nlength f", text_y=-1.38*w)
    plane(ax, z_f, 1.2*w, text="back focal plane")
    label(ax, zc[-1] - 0.05, yc[-1] + 0.12, "caustic: the main lobe\nof the Airy beam",
          fontsize=8, ha="right", va="bottom")
    _finish(ax, (-1.4, z_end + 0.1), (-1.35, 1.25), title)


STAR = "#e0a000"
STAR2 = "#8e5ba8"


def _fringe_curve(ax, z0, y, phase, period, amplitude, visibility=1.0, color="0.3", lw=1.0,
                  ls="-"):
    """A fringe profile drawn sideways: z = z0 + amplitude*(1 + V cos(2 pi y/period + phase))."""
    ax.plot(z0 + amplitude*(1 + visibility*np.cos(2*np.pi*y/period + phase)), y, color=color,
            lw=lw, ls=ls, zorder=5)


def young_extended_source(ax, title=None):
    """Sketch of Young's double pinhole lit by an extended incoherent source
    (section 1 of notebook 120, coherence and stellar interferometry).

    The source sits in the front focal plane of a collimator. Each source
    point sends a plane wave onto the pinholes, tilted by its height over
    the focal length, and makes complete fringes on the screen behind a
    second lens, shifted by its tilt. The points are mutually incoherent, so
    their fringe intensities add up and wash out (black curve) once the
    shifts reach half a period.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f_c, z_ph, f2 = 2.0, 3.0, 1.6
    z_l2 = z_ph + 0.8
    z_scr = z_l2 + f2
    y_p = 0.45
    lenses = [(f_c, f_c), (z_l2, f2)]
    colours = [STAR, IMAGING, STAR2]
    y_src = [0.3, 0.0, -0.3]
    # the extended source
    ax.add_patch(_patches().Rectangle((-0.06, -0.38), 0.12, 0.76, facecolor="#fbe7b0",
                                      edgecolor=ILLUMINATION, lw=1, zorder=3))
    for ys, col in zip(y_src, colours):
        point_source(ax, 0.0, ys, color=col, size=55)
        for yp in (y_p, -y_p):
            h = yp + ys/f_c*(z_ph - f_c)           # height on the collimator
            draw_ray(ax, lenses, 0.0, ys, (h - ys)/f_c, z_scr, color=col, lw=0.9, alpha=0.8,
                     arrow=False)
    lens(ax, f_c, 1.0, text="collimator f$_c$")
    stop(ax, z_ph, 1.0, openings=((y_p - 0.04, y_p + 0.04),), width=0.05,
         text="two pinholes\nd apart", text_y=-1.45)
    lens(ax, z_l2, 1.0, text="lens f")
    ax.plot([z_scr, z_scr], [-1.0, 1.0], color="0.35", lw=2.5, zorder=4)
    label(ax, z_scr, -1.15, "screen", va="top")
    label(ax, 0.0, -0.5, "incoherent source,\ndiameter D", va="top")
    # fringes of each source point and their sum
    y = np.linspace(-0.95, 0.95, 300)
    period = 0.5
    for ys, col in zip(y_src, colours):
        _fringe_curve(ax, z_scr + 0.15, y, 2*np.pi*ys/0.75, period, 0.22, color=col, lw=0.9)
    phases = np.linspace(-0.3, 0.3, 21)*2*np.pi/0.75
    total = np.mean([1 + np.cos(2*np.pi*y/period + p) for p in phases], axis=0)
    ax.plot(z_scr + 0.15 + 0.22*total, y, color="k", lw=1.8, zorder=6)
    label(ax, z_scr + 0.4, 1.05, "fringes of each point\nand their sum (black)", va="bottom",
          fontsize=8)
    label(ax, z_ph + 0.4, 0.95, "each point: a plane wave\ntilted by ξ/f$_c$", fontsize=8,
          va="bottom")
    _finish(ax, (-0.6, z_scr + 0.9), (-1.55, 1.45), title)


def vcz_setup(ax, title=None):
    """Sketch of the van Cittert-Zernike theorem (section 2 of notebook 120, coherence and stellar interferometry).

    An incoherent source of diameter D: every point radiates a spherical
    wave with its own random phase (drawn in different colours). A distance
    z away the fields at two points P1 and P2 are correlated as long as
    their separation is small compared with lambda*z/D; the degree of
    coherence is the Fourier transform of the source intensity.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    from matplotlib.patches import Arc

    z_obs = 4.2
    ys = [0.32, 0.12, -0.08, -0.28]
    colours = [STAR, IMAGING, STAR2, EMISSION]
    ax.add_patch(_patches().Rectangle((-0.06, -0.4), 0.12, 0.8, facecolor="#fbe7b0",
                                      edgecolor=ILLUMINATION, lw=1, zorder=3))
    for i, (y0, col) in enumerate(zip(ys, colours)):
        point_source(ax, 0.0, y0, color=col, size=45)
        for r in np.arange(0.6 + 0.2*i, z_obs - 0.1, 0.9):
            theta = np.degrees(np.arcsin(min(1.1/r, 1.0)))
            ax.add_patch(Arc((0.0, y0), 2*r, 2*r, theta1=-theta, theta2=theta, color=col,
                             lw=0.7, alpha=0.6, zorder=2))
    ax.plot([z_obs, z_obs], [-1.3, 1.3], color="0.55", ls=":", lw=1)
    for y0, name in [(0.55, "P$_1$"), (0.15, "P$_2$")]:
        ax.plot([z_obs], [y0], "o", color="k", ms=5, zorder=6)
        label(ax, z_obs + 0.12, y0, name, ha="left")
    arrow(ax, z_obs + 0.5, 0.15, z_obs + 0.5, 0.55, style="<|-|>", color="0.3")
    label(ax, z_obs + 0.6, 0.35, "Δr", ha="left", fontsize=9)
    arrow(ax, z_obs + 0.25, -0.75, z_obs + 0.25, 0.75, style="<|-|>", color=STRAY, lw=0.8)
    label(ax, z_obs + 0.35, -0.6, "coherence width\n≈ λz/D", fontsize=8, color=STRAY,
          va="center", ha="left")
    arrow(ax, 0.0, -1.0, z_obs, -1.0, style="<|-|>", color="0.4", text="z",
          text_pos=(z_obs/2, -1.08), va="top")
    label(ax, 0.0, -0.5, "incoherent source,\ndiameter D,\nrandom phases", va="top", fontsize=8)
    label(ax, z_obs, 1.35, "observation plane:\nμ(Δr) = FT{I(ξ)} at Δr/λz", va="bottom",
          fontsize=8)
    _finish(ax, (-0.8, z_obs + 1.6), (-1.4, 1.75), title)


def stellar_interferometer(ax, title=None):
    """Sketch of Michelson's stellar interferometer (section 3 of notebook 120, coherence and stellar interferometry).

    Light of a star falls on two outer mirrors a baseline B apart. They and
    two inner mirrors a fixed distance h apart send it into a telescope,
    which focuses both beams into one image with fringes of period
    lambda*f/h. Light from a second point of the stellar disk, at the angle
    alpha, arrives at one outer mirror with the extra path B*alpha and
    shifts its fringes by the phase k*B*alpha; the baseline sets the
    visibility.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    B, hh = 4.4, 1.6
    y_m, y_tel, y_foc = 3.0, 1.9, -0.1
    w = 0.12
    f = y_tel - y_foc
    # starlight onto the outer mirrors
    for zc in (-B/2, B/2):
        band(ax, [zc - w, zc - w], [4.3, y_m], [zc + w, zc + w], [4.3, y_m], color=STAR,
             alpha=0.3)
    # the folded paths to the telescope
    for s in (-1, 1):
        band(ax, [s*B/2, s*hh/2], [y_m + w, y_m + w], [s*B/2, s*hh/2], [y_m - w, y_m - w],
             color=STAR, alpha=0.3)
        band(ax, [s*hh/2 - w, s*hh/2 - w, 0.0], [y_m, y_tel, y_foc],
             [s*hh/2 + w, s*hh/2 + w, 0.0], [y_m, y_tel, y_foc], color=STAR, alpha=0.3)
        mirror(ax, s*B/2, y_m, 0.55, s*np.pi/4)
        mirror(ax, s*hh/2, y_m, 0.55, s*np.pi/4)
    rotated_lens(ax, 0.0, y_tel, 1.25, rotate=90)
    label(ax, 1.4, y_tel, "telescope, focal length f", ha="left")
    # wavefront of the tilted star across the baseline
    ax.plot([-B/2 - 0.2, B/2 + 0.2], [4.0 + 0.06*(-B/2 - 0.2), 4.0 + 0.06*(B/2 + 0.2)],
            color=STAR2, lw=1.2)
    label(ax, B/2 + 0.3, 4.3, "star point at angle α:\nextra path B·α", ha="left", fontsize=8,
          color=STAR2)
    label(ax, -B/2 - 0.1, 4.45, "starlight", fontsize=8, va="bottom")
    arrow(ax, -B/2, 2.4, B/2, 2.4, style="<|-|>", color="0.3")
    label(ax, 0.0, 2.47, "baseline B: sets the visibility", va="bottom", fontsize=9)
    arrow(ax, -hh/2, 3.4, hh/2, 3.4, style="<|-|>", color="0.3")
    label(ax, 0.0, 3.47, "h", va="bottom", fontsize=9)
    label(ax, -B/2 - 0.35, y_m, "outer\nmirror", ha="right", fontsize=8)
    label(ax, 0.0, y_m, "inner mirrors", fontsize=8)
    # fringes in the focal plane
    zz = np.linspace(-0.6, 0.6, 400)
    env = np.exp(-(zz/0.3)**2)
    ax.plot(zz, y_foc - 0.65 + 0.45*env*(1 + np.cos(2*np.pi*zz/0.1))/2, color=STAR, lw=1.2)
    ax.plot([-0.65, 0.65], [y_foc - 0.65]*2, color="0.6", lw=0.6)
    label(ax, 0.75, y_foc - 0.5, "fringes in the focus,\nperiod λf/h (set by h)", ha="left",
          fontsize=8)
    _finish(ax, (-B/2 - 1.0, B/2 + 2.2), (-0.9, 4.8), title)


def michelson_interferometer(ax, title=None):
    """Sketch of a Michelson interferometer measuring temporal coherence
    (section 4 of notebook 120, coherence and stellar interferometry).

    A collimated beam from a broadband source is split; one mirror is fixed,
    the other moves by Delta/2, which gives the optical path difference
    Delta between the arms. The detector sees I(Delta) = 1 + Re gamma(Delta/c):
    fringes under the envelope abs(gamma), the Fourier transform of the
    spectrum.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    w = 0.3
    z_bs = 2.4
    point_source(ax, -0.6, 0.0, color=ILLUMINATION, size=90, text="LED, lamp\nor star")
    for y0 in (w, -w):
        ax.plot([-0.6, 0.4], [0.0, y0], color=ILLUMINATION, lw=0.8)
    band(ax, [0.4, z_bs], [w, w], [0.4, z_bs], [-w, -w], color=ILLUMINATION)
    lens(ax, 0.4, 0.45, text="collimator")
    # fixed arm up, moving arm to the right, output down
    band(ax, [z_bs - w, z_bs - w], [0.0, 2.0], [z_bs + w, z_bs + w], [0.0, 2.0],
         color=ILLUMINATION)
    band(ax, [z_bs, 4.6], [w, w], [z_bs, 4.6], [-w, -w], color=ILLUMINATION)
    band(ax, [z_bs - w, z_bs - w], [0.0, -1.6], [z_bs + w, z_bs + w], [0.0, -1.6],
         color="#8e5ba8")
    mirror(ax, z_bs, 2.05, 0.9, np.pi/2, text="fixed mirror", text_dy=0.35)
    mirror(ax, 4.65, 0.0, 0.9, 0.0)
    label(ax, 4.65, -0.6, "moving mirror", va="top")
    arrow(ax, 4.85, 0.6, 5.35, 0.6, style="<|-|>", color="0.3")
    label(ax, 5.1, 0.68, "Δ/2", va="bottom")
    beam_splitter(ax, z_bs, 0.0, 0.9, "/", text="beam\nsplitter", text_dy=-0.4)
    rotated_detector(ax, z_bs, -1.7, 0.35)
    label(ax, z_bs - 0.5, -1.75, "detector:\nI(Δ) = 1 + Re γ(Δ/c)", ha="right", fontsize=8)
    # a sketch of the interferogram
    d = np.linspace(-1.1, 1.1, 500)
    ax.plot(4.0 + 0.9*d, -1.5 + 0.35*np.exp(-(d/0.4)**2)*np.cos(2*np.pi*d/0.09), color="#8e5ba8",
            lw=0.8)
    label(ax, 4.0, -1.95, "interferogram vs. Δ:\nenvelope = abs(γ), width ~ λ²/Δλ", fontsize=8,
          va="top")
    _finish(ax, (-1.1, 5.7), (-2.5, 2.6), title)


def hbt_interferometer(ax, title=None):
    """Sketch of a Hanbury Brown-Twiss intensity interferometer (section 5
    of notebook 120, coherence and stellar interferometry).

    Two light collectors a baseline B apart focus starlight onto
    photodetectors. Their photocurrents are band-pass filtered (electronic
    bandwidth Delta f), one is delayed to equalize the paths, and the
    product of the fluctuations is averaged. The normalized correlation is
    abs(mu(B))**2, reduced by the ratio of the optical coherence time to the
    detector response time. Only paths good to about c/Delta f (centimetres)
    are needed, and atmospheric phases drop out.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    B = 4.4
    y_col, y_det = 2.4, 1.2
    for s in (-1, 1):
        zc = s*B/2
        band(ax, [zc - 0.55, zc - 0.55, zc], [4.0, y_col, y_det], [zc + 0.55, zc + 0.55, zc],
             [4.0, y_col, y_det], color=STAR, alpha=0.3)
        sphere_pts = np.linspace(-0.6, 0.6, 50)
        ax.plot(zc + sphere_pts, y_col - 0.12 + 0.25*sphere_pts**2, color="0.3", lw=3)
        rotated_detector(ax, zc, y_det - 0.05, 0.18, rotate=90)
        label(ax, zc + s*0.7, y_col + 0.1, "light\ncollector", ha="left" if s > 0 else "right",
              fontsize=8)
        label(ax, zc + s*0.3, y_det - 0.05, "photo-\ndetector", ha="left" if s > 0 else "right",
              fontsize=8)
        ax.plot([zc, zc, s*0.35], [y_det - 0.15, 0.2, 0.2], color="0.3", lw=1)
        ax.add_patch(mpatches.FancyBboxPatch((zc - 0.45, 0.5), 0.9, 0.35,
                                             boxstyle="round,pad=0.02", facecolor="white",
                                             edgecolor="0.3", zorder=4))
        label(ax, zc, 0.675, "filter Δf" if s < 0 else "filter Δf, delay", fontsize=8, zorder=5)
    ax.add_patch(mpatches.Circle((0.0, 0.2), 0.3, facecolor="white", edgecolor="0.3",
                                 zorder=4))
    label(ax, 0.0, 0.2, "×", fontsize=14, zorder=5)
    ax.plot([0.0, 0.0], [-0.1, -0.5], color="0.3", lw=1)
    ax.add_patch(mpatches.FancyBboxPatch((-1.3, -1.05), 2.6, 0.5, boxstyle="round,pad=0.02",
                                         facecolor="white", edgecolor="0.3", zorder=4))
    label(ax, 0.0, -0.8, "average ⟨ΔI₁ΔI₂⟩ / ⟨I₁⟩⟨I₂⟩ ∝ abs(μ(B))²", fontsize=8, zorder=5)
    arrow(ax, -B/2, 4.25, B/2, 4.25, style="<|-|>", color="0.3")
    label(ax, 0.0, 4.32, "baseline B", va="bottom")
    label(ax, 0.0, 3.3, "no beam combination:\npaths need only match\nto ~ c/Δf (cm)",
          fontsize=8)
    _finish(ax, (-B/2 - 1.6, B/2 + 1.6), (-1.3, 4.7), title)

SUN = "#e8a33d"
BOW_RED = "#c0392b"
BOW_VIOLET = "#6a3d9a"


def _sun(ax, z, y, r=0.32):
    mpatches = _patches()
    ax.add_patch(mpatches.Circle((z, y), r, facecolor=SUN, edgecolor="#b97a1d", lw=1, zorder=4))
    for a in np.linspace(0, 2*np.pi, 12, endpoint=False):
        ax.plot([z + 1.25*r*np.cos(a), z + 1.6*r*np.cos(a)],
                [y + 1.25*r*np.sin(a), y + 1.6*r*np.sin(a)], color=SUN, lw=1.2, zorder=4)


def _person(ax, z, y, height=0.9, color="0.2"):
    mpatches = _patches()
    head = height/7
    ax.add_patch(mpatches.Circle((z, y + height - head), head, facecolor=color,
                                 edgecolor="none", zorder=5))
    ax.plot([z, z], [y + 0.42*height, y + height - 2*head], color=color, lw=2.2, zorder=5)
    for dz in (-0.12, 0.12):
        ax.plot([z, z + dz*height], [y + 0.42*height, y], color=color, lw=2.0, zorder=5)
        ax.plot([z, z + 1.4*dz*height], [y + 0.72*height, y + 0.5*height], color=color, lw=1.6,
                zorder=5)

    return z, y + height - head


def rainbow_observer(ax, sun_elevation=25.0, title=None):
    """Sketch of where a rainbow appears (the geometry of notebook 906, rainbows and glories).

    The Sun shines from behind the observer onto a curtain of rain. The
    line from the Sun through the observer's eye meets the ground at the
    antisolar point, the centre of the bows. Drops that send their primary
    rainbow ray to the eye lie on a cone of about 42 deg around this line
    (red outside, violet inside), those of the secondary bow on a cone of
    about 51 deg (colours reversed). Between the two cones no light of
    either order reaches the eye: Alexander's dark band.

    Parameters
    ----------
    ax : matplotlib Axes
    sun_elevation : number, optional
        Elevation of the Sun in degrees.
    title : str, optional
    """

    mpatches = _patches()
    h = np.radians(sun_elevation)
    z_rain, z_end = 7.0, 8.4
    ax.plot([-3.6, z_end], [0, 0], color="0.35", lw=1.2, zorder=2)
    ax.add_patch(mpatches.Rectangle((-3.6, -1.6), z_end + 3.6, 1.6, facecolor="#e7efe0",
                                    edgecolor="none", zorder=0))
    eye = _person(ax, 0.0, 0.0)
    # sun rays travel along (cos h, -sin h)
    d = np.array([np.cos(h), -np.sin(h)])
    sun = np.array(eye) - 3.0*d
    _sun(ax, *sun)
    # rain curtain
    ax.add_patch(mpatches.Rectangle((z_rain - 0.6, 0), 1.2, 4.6, facecolor="#dfe7ef",
                                    edgecolor="none", zorder=0.5))
    rng = np.random.default_rng(3)
    for zr, yr in zip(rng.uniform(z_rain - 0.55, z_rain + 0.55, 70), rng.uniform(0.1, 4.4, 70)):
        ax.plot([zr, zr - 0.03], [yr, yr - 0.16], color="#7f9db9", lw=0.8, zorder=1)
    label(ax, z_rain, 4.75, "rain", fontsize=9, va="bottom")
    # antisolar line
    t_ground = eye[1]/np.sin(h)
    anti = np.array(eye) + t_ground*d
    ax.plot([sun[0] + 0.5*d[0], anti[0]], [sun[1] + 0.5*d[1], anti[1]], color="0.4", lw=0.9,
            ls="--", zorder=2)
    ax.plot(*anti, marker="x", color="0.2", ms=7, mew=1.5, zorder=5)
    label(ax, anti[0], anti[1] - 0.12, "antisolar\npoint", fontsize=8, va="top")

    def ray_to_eye(rho_deg, color, lw=1.4):
        a = -h + np.radians(rho_deg)     # direction from the eye to the drop
        e = np.array([np.cos(a), np.sin(a)])
        t = (z_rain - eye[0])/e[0]
        drop = np.array(eye) + t*e
        ax.plot([eye[0], drop[0]], [eye[1], drop[1]], color=color, lw=lw, zorder=3)
        ax.plot([drop[0] - 2.4*d[0], drop[0]], [drop[1] - 2.4*d[1], drop[1]], color=SUN, lw=0.9,
                alpha=0.9, zorder=2)
        ax.add_patch(mpatches.Circle(drop, 0.07, facecolor="#9fc5e0", edgecolor=EDGE, lw=0.8,
                                     zorder=4))
        return drop

    # Alexander's band between the red edge of the primary and the red edge of the secondary
    a1, a2 = -h + np.radians(42.3), -h + np.radians(50.1)
    r_far = (z_rain - eye[0])/np.cos(a2)
    ax.add_patch(mpatches.Polygon([eye, (eye[0] + r_far*np.cos(a2), eye[1] + r_far*np.sin(a2)),
                                   (z_rain, eye[1] + (z_rain - eye[0])*np.tan(a1))],
                                  closed=True, facecolor="0.55", edgecolor="none", alpha=0.25,
                                  zorder=1.5))
    p_red = ray_to_eye(42.3, BOW_RED)
    p_vio = ray_to_eye(40.6, BOW_VIOLET)
    s_red = ray_to_eye(50.1, BOW_RED)
    s_vio = ray_to_eye(53.5, BOW_VIOLET)
    label(ax, z_rain + 0.75, (p_red[1] + p_vio[1])/2, "primary bow\n(red outside)", fontsize=8,
          ha="left")
    label(ax, z_rain + 0.75, (s_red[1] + s_vio[1])/2, "secondary bow\n(red inside)", fontsize=8,
          ha="left")
    label(ax, z_rain + 0.75, (p_red[1] + s_red[1])/2, "Alexander's\ndark band", fontsize=8,
          ha="left", color="0.35")
    # angles at the eye
    r_arc = 2.0
    for rho, txt in ((42, "42°"), (51, "51°")):
        aa = np.linspace(-h, -h + np.radians(rho), 40)
        ax.plot(eye[0] + r_arc*np.cos(aa), eye[1] + r_arc*np.sin(aa), color="0.3", lw=0.8)
        am = -h + np.radians(rho) - 0.06
        label(ax, eye[0] + (r_arc + 0.3)*np.cos(am), eye[1] + (r_arc + 0.3)*np.sin(am), txt,
              fontsize=8)
        r_arc += 0.9
    label(ax, sun[0], sun[1] + 0.6, "Sun behind\nthe observer", fontsize=8, va="bottom")
    label(ax, -1.2, eye[1] + 1.2*np.tan(h) + 0.12, "sunlight", fontsize=8, color="#b97a1d",
          rotation=-sun_elevation, ha="center", va="bottom")
    _finish(ax, (-3.6, z_end + 1.6), (-1.6, 5.2), title)


def glory_aircraft(ax, title=None):
    """Sketch of the glory seen from an aircraft (notebook 906, rainbows and glories).

    The Sun shines from behind the aircraft onto a deck of cloud. Its shadow
    falls on the cloud around the antisolar point; the cloud droplets
    (radius ~10 um) scatter light straight back to the observer in coloured
    rings of a few degrees around the shadow, the glory, and further out,
    at about 40 deg, in the broad white cloud bow (a fogbow).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    h = np.radians(60.0)
    d = np.array([np.cos(h), -np.sin(h)])     # sunlight direction
    plane_pos = np.array([0.0, 3.0])
    # cloud deck
    zz = np.linspace(-3.0, 6.5, 200)
    top = 0.0 + 0.08*np.sin(3.1*zz) + 0.05*np.sin(7.3*zz + 1)
    ax.fill_between(zz, -1.3, top, color="#eef1f4", edgecolor="0.6", lw=0.8, zorder=1)
    rng = np.random.default_rng(5)
    ax.scatter(rng.uniform(-2.9, 6.4, 150), rng.uniform(-1.2, -0.1, 150), s=3, color="#9fb3c8",
               zorder=1.2)
    label(ax, 5.6, -0.65, "cloud\n(droplets ~10 µm)", fontsize=8)
    # aircraft (side view)
    pz, py = plane_pos
    body = [(pz - 0.9, py), (pz + 0.8, py + 0.02), (pz + 1.0, py - 0.06), (pz + 0.8, py - 0.12),
            (pz - 0.8, py - 0.1)]
    ax.add_patch(mpatches.Polygon(body, closed=True, facecolor="0.3", edgecolor="none", zorder=5))
    ax.add_patch(mpatches.Polygon([(pz - 0.75, py - 0.02), (pz - 0.95, py + 0.35), (pz - 0.82, py + 0.35),
                                   (pz - 0.55, py - 0.02)], closed=True, facecolor="0.3",
                                  edgecolor="none", zorder=5))
    ax.add_patch(mpatches.Polygon([(pz - 0.1, py - 0.05), (pz + 0.25, py - 0.05), (pz - 0.35, py - 0.3),
                                   (pz - 0.55, py - 0.3)], closed=True, facecolor="0.45",
                                  edgecolor="none", zorder=5))
    _sun(ax, *(plane_pos - 1.95*d), r=0.24)
    for off in (-0.5, 0.0, 0.5):
        p0 = plane_pos - 1.5*d + off*np.array([d[1], -d[0]])
        ax.plot([p0[0], p0[0] + 1.0*d[0]], [p0[1], p0[1] + 1.0*d[1]], color=SUN, lw=1.0)
    # antisolar direction and the shadow
    t = (py - 0.0)/np.sin(h)
    anti = plane_pos + t*d
    ax.plot([pz + 0.4*d[0], anti[0]], [py + 0.4*d[1], anti[1]], color="0.4", ls="--", lw=0.9,
            zorder=2)
    ax.add_patch(mpatches.Ellipse(anti, 0.55, 0.1, facecolor="0.35", edgecolor="none", zorder=3))
    label(ax, anti[0] + 0.38, anti[1] + 0.06, "shadow", fontsize=8, ha="left", va="bottom")

    def cone(rho_deg, colors, lw=1.3):
        for j, c in enumerate(colors):
            for sgn in (1, -1):
                a = np.arctan2(d[1], d[0]) + sgn*np.radians(rho_deg + 0.8*j)
                e = np.array([np.cos(a), np.sin(a)])
                tt = (py - 0.0)/(-e[1])
                ax.plot([pz, pz + tt*e[0]], [py, py + tt*e[1]], color=c, lw=lw, zorder=2.5)

    cone(4.0, ["#3b6fb6", "#2ca02c", BOW_RED], lw=1.0)
    cone(40.0, ["0.55"], lw=2.0)
    label(ax, anti[0] + 0.45, 1.25, "glory: coloured\nrings of a few\ndegrees", fontsize=8,
          ha="left")
    a = np.arctan2(d[1], d[0]) + np.radians(40.0)
    e = np.array([np.cos(a), np.sin(a)])
    q = plane_pos + 1.6*e
    label(ax, q[0] + 0.15, q[1] + 0.05, "cloud bow, ~40°\n(white fogbow)", fontsize=8, ha="left")
    label(ax, -1.9, 4.75, "Sun behind\nthe aircraft", fontsize=8)
    _finish(ax, (-3.0, 6.5), (-1.3, 5.3), title)


def _wavy(s, amplitude, n_waves, phase=0.0):
    """A smooth random-looking undulation along s (for turbulent wavefronts)."""

    s = np.asarray(s, dtype=float)
    span = np.ptp(s) if np.ptp(s) > 0 else 1.0
    u = (s - s.min())/span
    return amplitude*(np.sin(2*np.pi*n_waves*u + phase) + 0.5*np.sin(2*np.pi*2.3*n_waves*u + 1.7*phase + 0.9)
                      + 0.3*np.sin(2*np.pi*0.45*n_waves*u + 2.1))/1.8


def twinkling_star(ax, title=None):
    """Sketch of starlight passing turbulent layers (the setup of notebook 903, twinkling stars and AO).

    A plane wave from a star (at the top) crosses a few thin turbulent layers
    at different heights, each moving with its own wind. Every layer
    corrugates the wavefront; over the kilometres down to the ground the
    corrugations focus and defocus the light into a moving pattern of
    shadow bands with a typical size of the Fresnel scale sqrt(λh) (a few
    centimetres). A small pupil (the eye) sees the intensity fluctuate, the
    star twinkles; a large telescope averages over many bands but sees a
    wavefront corrugated on the scale r0, which spreads the image into a
    speckle cloud (seeing).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    x = np.linspace(-2.6, 2.6, 300)
    point_source(ax, 0.0, 5.1, color=ILLUMINATION, size=260)
    label(ax, 0.35, 5.1, "star", ha="left", fontsize=9)
    # plane wavefronts above the atmosphere
    for y0 in (4.45, 4.15):
        ax.plot(x, np.full_like(x, y0), color="0.2", lw=1.2)
    label(ax, 2.7, 4.3, "plane\nwavefronts", ha="left", fontsize=8)
    layers = [(3.4, "jet stream, ~10 km", 25, 0.0), (2.2, "~4 km", 10, 1.3),
              (1.05, "boundary layer", 5, 2.6)]
    amp = 0.0
    for i, (y0, text, v, ph) in enumerate(layers):
        band(ax, x, y0 + 0.13 + _wavy(x, 0.05, 5, ph), x, y0 - 0.13 + _wavy(x, 0.05, 5, ph + 1),
             color=IMAGING, alpha=0.18, edges=False)
        label(ax, -2.75, y0, text, ha="right", fontsize=8)
        arrow(ax, 1.7, y0 + 0.27, 1.7 + 0.025*v, y0 + 0.27, color=IMAGING, lw=1.0)
        label(ax, 1.7 + 0.025*v + 0.08, y0 + 0.27, "wind", fontsize=7, ha="left",
              color=IMAGING)
        # the wavefront below the layer gets more and more corrugated
        amp += 0.05
        y_w = y0 - 0.5
        ax.plot(x, y_w + _wavy(x, amp, 6 + 2*i, 0.7*i), color="0.2", lw=1.1)
    # focused and defocused light near the ground: shadow bands
    xs = np.linspace(-2.6, 2.6, 400)
    pattern = 0.5 + 0.5*np.tanh(2.5*(_wavy(xs, 1.0, 14, 0.4) + 0.3*_wavy(xs, 1.0, 31, 1.1)))
    for x0, x1, p in zip(xs[:-1], xs[1:], pattern[:-1]):
        ax.add_patch(mpatches.Rectangle((x0, -0.1), x1 - x0, 0.22,
                                        facecolor=(1, 0.85 - 0.25*p, 0.35 + 0.5*(1 - p)),
                                        edgecolor="none", alpha=0.3 + 0.7*p, zorder=2))
    label(ax, 2.7, 0.0, "shadow bands\n(size ~ √(λh))", ha="left", fontsize=8)
    ax.plot([-2.8, 2.8], [-0.18, -0.18], color="0.35", lw=1.5)
    # an eye and a telescope at the ground
    ax.add_patch(mpatches.Ellipse((-1.6, -0.48), 0.42, 0.22, facecolor="white", edgecolor="0.2",
                                  lw=1, zorder=4))
    ax.add_patch(mpatches.Circle((-1.6, -0.48), 0.07, facecolor="0.15", zorder=5))
    label(ax, -1.6, -0.7, "eye: small pupil,\nthe star twinkles", fontsize=8, va="top")
    ax.add_patch(mpatches.Polygon([(0.55, -0.25), (1.75, -0.25), (1.35, -0.85), (0.95, -0.85)],
                                  closed=True, facecolor="0.85", edgecolor="0.3", lw=1, zorder=4))
    ax.plot([0.55, 1.75], [-0.25, -0.25], color=METAL, lw=3, zorder=5)
    label(ax, 1.15, -0.95, "telescope: averages the bands,\nbut images a speckle cloud",
          fontsize=8, va="top")
    _finish(ax, (-4.2, 3.9), (-1.5, 5.5), title)


def adaptive_optics_system(ax, title=None):
    """Sketch of an adaptive optics system (the setup of notebook 903, twinkling stars and AO).

    The telescope (drawn as a lens) images the star; a collimator makes the
    beam parallel and images the pupil onto the deformable mirror (DM). A
    dichroic beam splitter sends the visible light to a Shack-Hartmann
    wavefront sensor and passes the infrared light to the science camera.
    A real-time computer turns the spot shifts into actuator commands
    (reconstructor and integrator) and pushes the DM to the conjugate of
    the measured wavefront, closing the loop: the sensor sees the residual
    behind the DM.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    h_t, f_t = 1.0, 2.4
    z_col, f_col = f_t + 0.8, 0.8
    w = h_t*f_col/f_t
    z_dm = z_col + 1.1
    y_bs = -1.6
    # turbulent input wavefronts
    for z0 in (-1.3, -0.95, -0.6):
        s = np.linspace(-h_t, h_t, 61)
        ax.plot(z0 + _wavy(s, 0.07, 2.5, 3*z0), s, color="0.2", lw=1.1)
    label(ax, -0.95, 1.2, "distorted\nwavefront", fontsize=8, va="bottom")
    # telescope focus and collimator
    z, yt = paraxial_ray([(0.0, f_t), (z_col, f_col)], -1.4, h_t, 0.0, z_dm - w)
    z, yb = paraxial_ray([(0.0, f_t), (z_col, f_col)], -1.4, -h_t, 0.0, z_dm - w)
    band(ax, z, yt, z, yb, color=LASER)
    lens(ax, 0.0, 1.1*h_t, text="telescope")
    lens(ax, z_col, 1.25*w, text="collimator", text_y=-0.75)
    # beam from the DM down to the dichroic
    band(ax, [z_dm - w, z_dm - w], [-w + 2*w, y_bs + w], [z_dm + w, z_dm + w], [w, y_bs - w],
         color=LASER, edges=False)
    ax.add_patch(mpatches.Polygon([(z_dm - w, w), (z_dm + w, -w), (z_dm + w, w)], closed=True,
                                  facecolor=LASER, edgecolor="none", alpha=0.22, zorder=1))
    # deformable mirror: a wavy face at 45° with actuators behind
    s = np.linspace(-1.25*w, 1.25*w, 61)
    d = _wavy(s, 0.035, 2.0, 0.8)
    e = np.array([1, -1])/np.sqrt(2)
    n = np.array([1, 1])/np.sqrt(2)
    ax.plot(z_dm + s*e[0] + d*n[0], s*e[1] + d*n[1], color=METAL, lw=3, zorder=4)
    for si in np.linspace(-1.0*w, 1.0*w, 6):
        p0 = np.array([z_dm, 0.0]) + si*e + 0.06*n
        p1 = p0 + 0.28*n
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="0.45", lw=1.6, zorder=4)
    label(ax, z_dm - 0.1, 0.78, "deformable\nmirror (DM)", ha="right", fontsize=9)
    # dichroic: visible to the Shack-Hartmann (along +z), infrared down to the camera
    beam_splitter(ax, z_dm, y_bs, 2.6*w, orientation="\\")
    label(ax, z_dm - 0.5, y_bs - 0.05, "dichroic", ha="right", fontsize=9)
    z_la = z_dm + 1.3
    band(ax, [z_dm - w, z_la], [y_bs + w, y_bs + w], [z_dm + w, z_la], [y_bs - w, y_bs - w],
         color="#e0a000", edges=False, alpha=0.25)
    ax.add_patch(mpatches.Polygon([(z_dm - w, y_bs + w), (z_dm + w, y_bs + w), (z_dm + w, y_bs - w)],
                                  closed=True, facecolor="#e0a000", edgecolor="none", alpha=0.25,
                                  zorder=1))
    hl = 1.1*w
    p = 2*hl/6
    c = np.linspace(-hl + p/2, hl - p/2, 6)
    ax.add_patch(mpatches.Rectangle((z_la - 0.02, y_bs - hl), 0.04, 2*hl, facecolor=GLASS,
                                    edgecolor=EDGE, lw=0.8, zorder=3))
    for ci in c:
        yy = np.linspace(-p/2, p/2, 15)
        ax.plot(z_la + 0.02 + 0.35*p*(1 - (2*yy/p)**2)/2, y_bs + ci + yy, color=EDGE, lw=0.8,
                zorder=3)
        ax.plot([z_la, z_la + 0.45], [y_bs + ci + p/2.5, y_bs + ci + 0.02*np.sin(5*ci)],
                color="#e0a000", lw=0.7)
        ax.plot([z_la, z_la + 0.45], [y_bs + ci - p/2.5, y_bs + ci + 0.02*np.sin(5*ci)],
                color="#e0a000", lw=0.7)
    ax.add_patch(mpatches.Rectangle((z_la + 0.45, y_bs - hl), 0.06, 2*hl, facecolor="0.35",
                                    edgecolor="none", zorder=4))
    label(ax, z_la + 0.25, y_bs - hl - 0.1, "Shack-Hartmann\n(visible)", fontsize=9, va="top")
    # science path: infrared down to a camera lens and the camera
    y_cam_lens, y_cam = y_bs - 1.0, y_bs - 2.0
    ax.add_patch(mpatches.Polygon([(z_dm - w, y_bs - w), (z_dm - w, y_cam_lens), (z_dm, y_cam),
                                   (z_dm + w, y_cam_lens), (z_dm + w, y_bs + w)],
                                  closed=True, facecolor=LASER, edgecolor="none", alpha=0.22,
                                  zorder=1))
    ax.plot([z_dm - w, z_dm, z_dm + w], [y_cam_lens, y_cam, y_cam_lens], color=LASER, lw=0.8)
    wavefront(ax, z_dm, -0.75, w, vertical=False)
    label(ax, z_dm + w + 0.08, -0.75, "corrected", fontsize=8, ha="left")
    rotated_lens(ax, z_dm, y_cam_lens, 1.2*w, text="camera lens", text_offset=-1.5*w)
    rotated_detector(ax, z_dm, y_cam, 0.5*w, width=0.07)
    label(ax, z_dm, y_cam - 0.12, "science camera (infrared):\nsharp image", fontsize=9, va="top")
    # loop: computer from the sensor to the DM
    zc, yc = z_la + 1.75, 0.75
    ax.add_patch(mpatches.FancyBboxPatch((zc - 0.75, yc - 0.32), 1.5, 0.64,
                                         boxstyle="round,pad=0.03", facecolor="#eef3e8",
                                         edgecolor="0.35", lw=1, zorder=4))
    label(ax, zc, yc, "real-time computer\nslopes → commands\n(integrator)", fontsize=8,
          zorder=5)
    arrow(ax, z_la + 0.55, y_bs + 0.2, zc, yc - 0.34, color=EMISSION, lw=1.3)
    arrow(ax, zc - 0.77, yc, z_dm + 0.42, 0.42, color=EMISSION, lw=1.3)
    label(ax, z_la + 1.25, y_bs + 0.9, "spot\nshifts", fontsize=8, color=EMISSION, ha="left")
    label(ax, (zc - 0.77 + z_dm + 0.42)/2, 0.68, "actuator\ncommands", fontsize=8,
          color=EMISSION, va="bottom")
    _finish(ax, (-1.6, zc + 0.9), (y_cam - 0.6, 1.6), title)


def _slm(ax, z, h, n=10, reference=False, text=None, text_y=None, fontsize=9):
    # transmissive SLM drawn as a column of segments with random grey phases;
    # with a reference, the outer segments stay flat (light grey, hatched)
    mpatches = _patches()
    rng = np.random.default_rng(7)
    width = 0.14
    for k in range(n):
        y0 = -h + 2*h*k/n
        outer = reference and (k < 2 or k >= n - 2)
        ax.add_patch(mpatches.Rectangle((z - width/2, y0), width, 2*h/n,
                                        facecolor="0.93" if outer else str(0.35 + 0.5*rng.random()),
                                        edgecolor="0.3", lw=0.5, hatch="///" if outer else None,
                                        zorder=3))
    if text:
        label(ax, z, -1.15*h if text_y is None else text_y, text, fontsize=fontsize, va="top")


def wavefront_shaping_setup(ax, medium="diffuser", reference=False, feedback=True, title=None):
    """Sketch of wavefront shaping through a scattering medium (notebook 535, wavefront shaping).

    A collimated laser beam falls onto a segmented phase SLM, which a 4f
    relay images onto the entrance face of the medium. A lens behind the
    medium images its far field (or, for a fibre, its output facet) onto a
    camera. Scattered light (thin red lines) leaves the medium in all
    directions; the shaped part (red band) converges onto the target pixel,
    whose intensity is fed back to the SLM.

    Parameters
    ----------
    ax : matplotlib Axes
    medium : {"diffuser", "slab", "fibre"}, optional
        A thin ground glass diffuser, a thick random slab, or a multimode
        fibre with input and output coupling lenses.
    reference : bool, optional
        Keep the outer SLM segments flat as an internal reference (for
        measuring the transmission matrix by phase stepping).
    feedback : bool, optional
        Draw the feedback loop from the target pixel to the SLM.
    title : str, optional
    """

    if medium not in ("diffuser", "slab", "fibre"):
        raise ValueError("medium must be 'diffuser', 'slab' or 'fibre'.")
    mpatches = _patches()
    h = 0.6                                   # beam half height at the SLM
    # relay: SLM -> medium, magnification 1/2 (1/7 onto the fibre core)
    z_slm, f1, f2 = 0.0, 1.4, (0.2 if medium == "fibre" else 0.7)
    z_l1 = z_slm + f1
    z_l2 = z_l1 + f1 + f2
    z_med = z_l2 + f2
    lenses = [(z_l1, f1), (z_l2, f2)]
    band(ax, [-1.3, z_slm], [h, h], [-1.3, z_slm], [-h, -h], color=LASER)
    zt, yt = paraxial_ray(lenses, z_slm, h, 0.0, z_med)
    zb, yb = paraxial_ray(lenses, z_slm, -h, 0.0, z_med)
    band(ax, zt, yt, zb, yb, color=LASER, alpha=0.16)
    _slm(ax, z_slm, h, reference=reference,
         text="phase SLM\n(N segments" + (",\nflat frame:\nreference)" if reference else ")"))
    label(ax, -0.75, h + 0.1, "laser", fontsize=8, va="bottom")
    lens(ax, z_l1, 1.1*h)
    lens(ax, z_l2, 0.75*h if medium != "fibre" else 0.35*h)
    label(ax, (z_l1 + z_l2)/2, -1.15, "4f relay: SLM imaged\nonto the medium", fontsize=8, va="top")
    hm = h*f2/f1                              # beam half height on the medium
    rng = np.random.default_rng(3)
    if medium == "diffuser":
        thick = 0.12
        ax.add_patch(mpatches.Rectangle((z_med, -0.75), thick, 1.5, facecolor="0.9", edgecolor="0.35",
                                        hatch="....", zorder=3))
        text = "ground glass\ndiffuser"
    elif medium == "slab":
        thick = 0.9
        ax.add_patch(mpatches.Rectangle((z_med, -0.75), thick, 1.5, facecolor="0.94", edgecolor="0.35",
                                        zorder=3))
        zz, yy = rng.uniform(z_med + 0.04, z_med + thick - 0.04, 90), rng.uniform(-0.71, 0.71, 90)
        ax.scatter(zz, yy, s=10, color="0.55", zorder=3.5, linewidths=0)
        # a multiply scattered path through the slab
        zp = np.r_[z_med, np.sort(rng.uniform(z_med, z_med + thick, 6)), z_med + thick]
        yp = np.r_[0.1, rng.uniform(-0.5, 0.5, 6), -0.15]
        ax.plot(zp, yp, color=LASER, lw=0.9, zorder=4)
        text = "thick random slab\n(WPM)"
    else:
        thick = 2.2
        zc = np.linspace(z_med, z_med + thick, 200)
        yc = 0.4*np.sin(2*np.pi*(zc - z_med)/thick*1.5)*np.sin(np.pi*(zc - z_med)/thick)**0.3
        ax.plot(zc, yc, color="0.35", lw=6, solid_capstyle="butt", zorder=3)
        ax.plot(zc, yc, color="#f3e6c8", lw=3.5, solid_capstyle="butt", zorder=3.1)
        text = "multimode fibre\n(M modes, mode mixing)"
    label(ax, z_med + thick/2, -0.95, text, fontsize=8, va="top")
    z_out = z_med + thick
    f3 = 1.5
    z_l3 = z_out + 0.9
    z_cam = z_l3 + f3
    if medium == "fibre":
        hm = 0.08                             # light leaves the small core
    # scattered light: random directions
    for _ in range(22):
        y0 = rng.uniform(-hm, hm)
        y1 = y0 + rng.uniform(-0.75, 0.75)
        ax.plot([z_out, z_l3], [y0, y1], color=LASER, lw=0.5, alpha=0.45, zorder=2)
    # shaped part: a band from the medium to the target pixel
    y_t = 0.3
    band(ax, [z_out, z_l3, z_cam], [hm, hm, y_t], [z_out, z_l3, z_cam], [-hm, -hm, y_t], color=LASER,
         alpha=0.3)
    lens(ax, z_l3, 0.8)
    label(ax, z_l3, -0.95, "lens", fontsize=8, va="top")
    detector(ax, z_cam, 0.75, text="camera:\n" + ("far field" if medium != "fibre" else "output facet"))
    ax.plot(z_cam - 0.02, y_t, "o", color=LASER, ms=5, zorder=5)
    label(ax, z_cam + 0.17, y_t - 0.08, "target", fontsize=8, ha="left", va="top")
    if feedback:
        y_fb = 1.45
        ax.plot([z_cam + 0.1, z_cam + 0.55, z_cam + 0.55, z_slm, z_slm],
                [y_t, y_t, y_fb, y_fb, h + 0.05], color="0.3", lw=1, zorder=2)
        arrow(ax, z_slm, h + 0.3, z_slm, h + 0.05, color="0.3")
        label(ax, (z_slm + z_cam)/2, y_fb + 0.08,
              "intensity in the target → SLM phases (feedback)" if not reference else
              "phase-stepped camera frames → transmission matrix", fontsize=8, va="bottom")
    _finish(ax, (-1.4, z_cam + 0.8), (-1.7 if not reference else -2.0, 1.75), title)


def _knife(ax, z, y_edge, h, from_below=True, color=METAL, zorder=6):
    """A knife blade in section, its edge at height y_edge."""

    s = -1 if from_below else 1
    ax.add_patch(_patches().Polygon([(z - 0.05, y_edge + s*h), (z + 0.05, y_edge + s*h),
                                     (z + 0.05, y_edge + s*0.08), (z, y_edge)],
                                    closed=True, facecolor=color, edgecolor="none",
                                    zorder=zorder))


def _ronchi_bars(ax, z, y, h, n=9, zorder=6):
    for yb in np.linspace(y - h, y + h, n):
        ax.add_patch(_patches().Rectangle((z - 0.025, yb - h/(2*n)), 0.05, h/n, facecolor=METAL,
                                          edgecolor="none", zorder=zorder))


def foucault_tester(ax, test="knife", title=None):
    """Sketch of the Foucault knife-edge test of a concave mirror (notebook
    511, Schlieren and knife-edge).

    A pinhole source next to the centre of curvature C of the mirror is
    imaged back onto the other side of C. A knife edge (or a wire, a slit,
    a Ronchi ruling) is moved into this image, and the eye or a camera
    behind it, focused on the mirror, sees the mirror lit by the light that
    passes. A ray from a zone that bends the wavefront (red) misses the focus
    and is blocked or passed depending on its side: the zone turns dark or
    bright.

    Parameters
    ----------
    ax : matplotlib Axes
    test : {"knife", "wire", "ronchi"}, optional
        The element in the focus. Defaults to "knife".
    title : str, optional
    """

    R = 5.6
    z_c = 0.0
    z_m = z_c + R
    h = 1.4
    s = 0.12
    sphere(ax, z_m, 0.0, -R, h, color="0.3", lw=3, text="concave mirror\nunder test",
           text_y=-h - 0.15)
    yy = np.linspace(-h, h, 9)
    z_surf = z_m - R + np.sqrt(R**2 - yy**2)
    for yi, zi in zip(yy, z_surf):
        ax.plot([z_c, zi], [-s, yi], color=ILLUMINATION, lw=0.7, alpha=0.7, zorder=2)
        ax.plot([zi, z_c, z_c - 1.2], [yi, s, s - (yi - s)/(zi - z_c)*1.2], color=IMAGING,
                lw=0.7, alpha=0.7, zorder=2)
    # a zone with a slope error: its reflected ray misses the focus
    yz = 0.9
    zz = z_m - R + np.sqrt(R**2 - yz**2)
    y_miss = s + 0.2
    u_err = (y_miss - yz)/(z_c - zz)
    ax.plot([zz, z_c], [yz, y_miss], color=STRAY, lw=1.3, zorder=3)
    if test == "knife":
        _knife(ax, z_c, s, 0.7, from_below=False)
        label(ax, z_c + 0.12, s + 0.75, "knife edge", ha="left", fontsize=8)
    elif test == "wire":
        ax.plot([z_c], [s], "o", color=METAL, ms=5, zorder=6)
        ax.plot([z_c, z_c], [s, s + 0.7], color=METAL, lw=1, zorder=6)
        label(ax, z_c + 0.12, s + 0.75, "wire", ha="left", fontsize=8)
    else:
        _ronchi_bars(ax, z_c, s + 0.25, 0.45)
        label(ax, z_c + 0.12, s + 0.75, "Ronchi ruling", ha="left", fontsize=8)
    if test == "ronchi":
        ax.plot([z_c, z_c - 1.2], [y_miss, y_miss + u_err*(-1.2)], color=STRAY, lw=1.3,
                zorder=3)
    point_source(ax, z_c, -s, size=50)
    ax.add_patch(_patches().Rectangle((z_c + 0.03, -0.75), 0.04, 0.75 - s - 0.03,
                                      facecolor=METAL, edgecolor="none", zorder=5))
    label(ax, z_c + 0.12, -0.8, "pinhole source", ha="left", va="top", fontsize=8)
    # eye / camera focused on the mirror
    lens(ax, z_c - 1.2, 0.4, text="camera lens\n(focused on\nthe mirror)", text_y=-0.5)
    detector(ax, z_c - 1.9, 0.3)
    arrow(ax, z_c, -h - 0.35, z_m, -h - 0.35, style="<->", text="R",
          text_pos=((z_c + z_m)/2, -h - 0.42), va="top")
    _finish(ax, (z_c - 2.3, z_m + 0.5), (-h - 0.7, h + 0.25), title)


def _candle_plume(ax, z, y_base, height, width=0.3, color="#c0392b"):
    mpatches = _patches()
    ax.add_patch(mpatches.Rectangle((z - 0.1, y_base - 0.6), 0.2, 0.6, facecolor="#f3ead3",
                                    edgecolor="0.4", lw=0.8, zorder=5))
    ax.add_patch(mpatches.Ellipse((z, y_base + 0.12), 0.1, 0.26, facecolor="#f5a623",
                                  edgecolor="none", zorder=6))
    t = np.linspace(0, 1, 60)
    for s in (-1, 1):
        ax.plot(z + s*width*(0.25 + 0.75*np.sqrt(t)) + 0.08*np.sin(9*t)*t, y_base + 0.25 + t*height,
                color=color, lw=0.8, alpha=0.7, zorder=5)


def schlieren_system(ax, method="schlieren", title=None):
    """Sketch of a lens type Toepler schlieren system and of a direct
    shadowgraph (notebook 511, Schlieren and knife-edge).

    A lamp and condenser light a slit source in the focus of the first lens,
    which makes a parallel beam through the test section (a candle plume).
    The second lens forms an image of the slit on the knife edge, and the
    camera images the test section. A ray deflected by the angle eps in the
    plume (red) arrives f2*eps beside the slit image and passes or is
    blocked. In the shadowgraph the parallel beam falls directly onto a
    screen at the distance L, where the deflected rays have moved by L*eps.

    Parameters
    ----------
    ax : matplotlib Axes
    method : {"schlieren", "shadowgraph"}, optional
        Defaults to "schlieren".
    title : str, optional
    """

    f1, f2 = 2.0, 2.6
    z_s = 0.0
    z_l1 = z_s + f1
    z_t = z_l1 + 1.6
    z_l2 = z_t + 1.6
    z_k = z_l2 + f2
    h = 0.75
    point_source(ax, z_s - 0.9, 0.0, size=70, text="lamp", text_dy=-0.2)
    lens(ax, z_s - 0.5, 0.25)
    stop(ax, z_s, 0.45, openings=((0, 0.04),), width=0.04, text="slit\nsource", text_y=-0.5)
    band(ax, [z_s, z_l1, z_t + (1.6 if method == "schlieren" else 2.6)], [0.0, h, h],
         [z_s, z_l1, z_t + (1.6 if method == "schlieren" else 2.6)], [0.0, -h, -h],
         color=ILLUMINATION, alpha=0.18)
    lens(ax, z_l1, 1.1*h, text="lens 1 (f₁)")
    _candle_plume(ax, z_t, -h - 0.15, 2*h + 0.3)
    label(ax, z_t, -h - 0.85, "test section:\ncandle plume", va="top", fontsize=8)
    eps = 0.09
    yr = 0.25
    if method == "schlieren":
        z_cam = z_k + 1.4
        band(ax, [z_l2, z_k, z_cam], [h, 0.0, -h*1.4/f2], [z_l2, z_k, z_cam],
             [-h, 0.0, h*1.4/f2], color=ILLUMINATION, alpha=0.18)
        lens(ax, z_l2, 1.1*h, text="lens 2 (f₂)")
        y_l2 = yr + eps*(z_l2 - z_t)
        u2 = eps - y_l2/f2
        ax.plot([z_t, z_l2, z_cam], [yr, y_l2, y_l2 + u2*(z_cam - z_l2)], color=STRAY, lw=1.3,
                zorder=4)
        ax.plot([z_l1 - 0.6, z_t], [yr, yr], color=STRAY, lw=1.3, zorder=4)
        _knife(ax, z_k, 0.0, 0.6)
        label(ax, z_k, -0.7, "knife edge in\nthe slit image", va="top", fontsize=8)
        arrow(ax, z_k + 0.3, eps*f2 + 0.25, z_k + 0.03, eps*f2 + 0.02, color=STRAY,
              text="f₂ ε", text_pos=(z_k + 0.33, eps*f2 + 0.27), ha="left", va="bottom")
        lens(ax, z_cam, 0.6, text="camera lens", text_y=0.95)
        detector(ax, z_cam + 1.0, 0.5, text="camera\n(focused on the\ntest section)",
                 text_y=-0.6)
        _finish(ax, (z_s - 1.2, z_cam + 1.6), (-1.8, 1.2), title)
    else:
        z_scr = z_t + 2.6
        ax.plot([z_l1 - 0.6, z_t, z_scr], [yr, yr, yr + eps*(z_scr - z_t)], color=STRAY, lw=1.3,
                zorder=4)
        detector(ax, z_scr, 1.1*h, text="screen or camera", text_y=-0.95)
        arrow(ax, z_t, h + 0.3, z_scr, h + 0.3, style="<->", text="L",
              text_pos=((z_t + z_scr)/2, h + 0.35), va="bottom")
        _finish(ax, (z_s - 1.2, z_scr + 0.6), (-1.8, 1.2), title)


def _fold_down_slash(z_m, z_unf, y_unf):
    # a "/" mirror at (z_m, 0): light travelling along -z is sent along -y;
    # unfolded (z_m + dz, dy), dz < 0, lands at (z_m + dy, dz)
    return z_m + np.asarray(y_unf), np.asarray(z_unf) - z_m


def _fold_up_backslash(z_m, z_unf, y_unf):
    # a "\" mirror at (z_m, 0): light travelling along -z is sent along +y;
    # unfolded (z_m + dz, dy), dz < 0, lands at (z_m - dy, -dz)
    return z_m - np.asarray(y_unf), z_m - np.asarray(z_unf)


def sim_microscope(ax, title=None):
    """Sketch of a structured illumination microscope with a grating (notebook 313, super-resolution microscopy).

    A phase grating in a plane conjugate to the specimen diffracts the
    collimated laser beam. A mask in the following pupil plane blocks the
    zeroth order and passes the +-1st orders, which are focused near the
    edge of the objective pupil and leave the objective as two plane waves
    that cross in the specimen: their interference is the sinusoidal
    excitation pattern (inset). The fluorescence is reflected by a dichroic
    mirror onto the camera. Rotating and shifting the grating gives the
    angles and phases of the pattern.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    u = 0.5                                  # diffraction angle of the +-1st orders
    g = 0.2                                  # half height of the beam on the grating
    z_g = 0.0
    z_l1, f1 = 1.0, 1.0                      # grating -> order mask (pupil plane)
    z_mask = 2.0
    z_l2, f2 = 2.7, 0.7                      # mask -> intermediate image at 3.4
    z_l3, f3 = 4.3, 0.9                      # image -> objective pupil at 5.2
    z_obj, f_o = 5.8, 0.6
    z_dic = 4.85
    z_foc = z_obj + f_o
    lenses = [(z_l1, f1), (z_l2, f2), (z_l3, f3), (z_obj, f_o)]
    # laser, grating
    laser(ax, -0.8, 0.0, length=0.9, height=0.3, text="laser")
    band(ax, [-0.8, z_g], [g, g], [-0.8, z_g], [-g, -g], color=EXCITATION, alpha=0.18)
    for k in range(9):
        y0 = -0.42 + 0.84*k/8
        ax.add_patch(mpatches.Rectangle((z_g - 0.03, y0), 0.06 if k % 2 else 0.1, 0.84/9,
                                        facecolor=GLASS, edgecolor=EDGE, lw=0.6, zorder=3))
    label(ax, z_g, -0.55, "phase grating\n(rotate, shift)", fontsize=8, va="top")
    # the +-1st orders as collimated beams
    for sgn in (-1, 1):
        zt, yt = paraxial_ray(lenses, z_g, g, sgn*u, z_foc + 0.3)
        zb, yb = paraxial_ray(lenses, z_g, -g, sgn*u, z_foc + 0.3)
        band(ax, zt, yt, zb, yb, color=EXCITATION, alpha=0.16, lw=0.6)
    # the blocked zeroth order
    zt, yt = paraxial_ray(lenses[:1], z_g, g, 0.0, z_mask)
    zb, yb = paraxial_ray(lenses[:1], z_g, -g, 0.0, z_mask)
    band(ax, zt, yt, zb, yb, color="0.6", alpha=0.2, lw=0.5, zorder=0.5)
    lens(ax, z_l1, 0.75)
    y_o = f1*u
    stop(ax, z_mask, 0.8, openings=((y_o - 0.07, y_o + 0.07),), width=0.05,
         text="order mask:\n0 blocked, ±1 pass", text_y=-0.9)
    lens(ax, z_l2, 0.75)
    plane(ax, z_l2 + f2, 0.6)
    label(ax, z_l2 + f2, 0.68, "image\nplane", fontsize=7, va="bottom")
    lens(ax, z_l3, 0.75)
    plane(ax, z_obj - f_o, 0.75)
    label(ax, z_obj - f_o, -0.82, "pupil", fontsize=7, va="top")
    mirror(ax, z_dic, 0.0, 1.1, -np.pi/4, dichroic=True)
    label(ax, z_dic + 0.1, -0.85, "dichroic", fontsize=8, va="top")
    lens(ax, z_obj, 0.85, text="objective", text_y=-0.95)
    ax.add_patch(mpatches.Rectangle((z_foc - 0.12, -0.6), 0.24, 1.2, facecolor="#e9f5e9",
                                    edgecolor="#8fbf8f", zorder=1))
    label(ax, z_foc, -0.68, "specimen", fontsize=8, va="top")
    # fluorescence from a point in the specimen, back to the camera above
    z_t, f_t = z_dic - 1.2, 0.9               # camera tube lens (unfolded position)
    z_cam = z_t - f_t
    for v in (-0.4, -0.2, 0.2, 0.4):
        zz, yy = paraxial_ray([(z_obj, f_o), (z_t, f_t)], z_foc, 0.0, v, z_cam)
        sel = zz <= z_dic
        z_cross = z_dic
        y_cross = np.interp(z_cross, zz[::-1], yy[::-1])
        ax.plot(np.r_[zz[~sel], z_cross], np.r_[yy[~sel], y_cross], color=EMISSION, lw=0.9,
                zorder=2)
        zf, yf = _fold_up_backslash(z_dic, np.r_[z_cross, zz[sel]], np.r_[y_cross, yy[sel]])
        ax.plot(zf, yf, color=EMISSION, lw=0.9, zorder=2)
    zc, yc = _fold_up_backslash(z_dic, z_t, 0.0)
    rotated_lens(ax, zc, yc, 0.4, rotate=90, text="tube lens", fontsize=8)
    zc, yc = _fold_up_backslash(z_dic, z_cam, 0.0)
    rotated_detector(ax, zc, yc, 0.4, rotate=-90, text="camera", fontsize=8)
    # inset: the fringes in the specimen
    s = np.linspace(-1, 1, 64)
    S, T = np.meshgrid(s, s)
    _profile_image(ax, z_foc + 0.85, 0.75, 0.8, 1 + np.cos(2*np.pi*3*(0.85*T + 0.5*S)))
    label(ax, z_foc + 0.85, 0.27, "excitation\nfringes", fontsize=8, va="top")
    ax.plot([], [], color=EXCITATION, label="±1st orders: two plane waves in the specimen")
    ax.plot([], [], color=EMISSION, label="fluorescence")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    _finish(ax, (-1.9, z_foc + 1.4), (-1.3, 2.7), title)


def sted_microscope(ax, images=None, title=None):
    """Sketch of a STED microscope (notebook 313, super-resolution microscopy).

    An excitation beam (blue) and a depletion beam (red) are combined by a
    dichroic mirror and focused by the same objective. The depletion beam
    passes a spiral (vortex) phase plate and a quarter wave plate, so its
    focus is a doughnut with a zero in the centre, and switches off the
    fluorophores everywhere but there. The fluorescence (green) is
    separated by a second dichroic mirror and detected through a pinhole.
    Insets show the excitation spot, the doughnut and the effective spot.

    Parameters
    ----------
    ax : matplotlib Axes
    images : sequence of three 2d arrays, optional
        Excitation, depletion and effective PSF for the insets. Defaults to
        simple analytic shapes.
    title : str, optional
    """

    mpatches = _patches()
    w = 0.32
    z_las = -0.5
    z_spp, z_qwp = 0.3, 1.5
    z_d1, z_d2 = 2.4, 3.6
    z_obj, f_o = 4.8, 0.9
    z_foc = z_obj + f_o
    laser(ax, z_las, 0.0, length=1.0, height=0.3, text="STED", color="#a03020")
    for top in (True, False):
        y_edge = w if top else -w
        zz, yy = paraxial_ray([(z_obj, f_o)], z_las, y_edge, 0.0, z_foc)
        if top:
            zt, yt = zz, yy
        else:
            zb, yb = zz, yy
    band(ax, zt, yt, zb, yb, color=STRAY, alpha=0.15)
    _spiral_plate(ax, z_spp, 0.45, text="vortex plate\nexp(iφ)", text_y=-0.55)
    ax.add_patch(mpatches.Rectangle((z_qwp - 0.04, -0.45), 0.08, 0.9, facecolor="#e8e0f5",
                                    edgecolor="#6a5a8a", lw=0.8, zorder=3))
    label(ax, z_qwp, -0.55, "λ/4: circular,\nspin ∥ vortex", fontsize=8, va="top")
    # excitation from above, reflected along +z by the first dichroic ("\")
    w_e = 0.24
    y_ex = 1.3
    laser(ax, z_d1, y_ex, length=0.8, height=0.3, rotate=-90, text="exc.", fontsize=8,
          color="#1a5a8a")
    band(ax, [z_d1 - w_e, z_d1 - w_e], [y_ex, -w_e], [z_d1 + w_e, z_d1 + w_e],
         [y_ex, w_e], color=EXCITATION, alpha=0.18)
    zz_t, yy_t = paraxial_ray([(z_obj, f_o)], z_d1, w_e, 0.0, z_foc)
    zz_b, yy_b = paraxial_ray([(z_obj, f_o)], z_d1, -w_e, 0.0, z_foc)
    band(ax, zz_t, yy_t, zz_b, yy_b, color=EXCITATION, alpha=0.18)
    mirror(ax, z_d1, 0.0, 1.0, -np.pi/4, dichroic=True)
    label(ax, z_d1 - 0.1, 0.62, "dichroic", fontsize=8, ha="right", va="bottom")
    # fluorescence: back through the objective, reflected down by the second dichroic ("/")
    z_t, f_t = z_d2 - 1.0, 0.9
    z_pin = z_t - f_t
    for v in (-0.3, -0.16, 0.16, 0.3):
        zz, yy = paraxial_ray([(z_obj, f_o), (z_t, f_t)], z_foc, 0.0, v, z_pin - 0.25)
        y_cross = np.interp(z_d2, zz[::-1], yy[::-1])
        keep = zz > z_d2
        ax.plot(np.r_[zz[keep], z_d2], np.r_[yy[keep], y_cross], color=EMISSION, lw=0.9, zorder=2)
        zf, yf = _fold_down_slash(z_d2, np.r_[z_d2, zz[~keep]], np.r_[y_cross, yy[~keep]])
        ax.plot(zf, yf, color=EMISSION, lw=0.9, zorder=2)
    mirror(ax, z_d2, 0.0, 1.0, np.pi/4, dichroic=True)
    label(ax, z_d2 + 0.12, 0.62, "dichroic", fontsize=8, ha="left", va="bottom")
    zc, yc = _fold_down_slash(z_d2, z_t, 0.0)
    rotated_lens(ax, zc, yc, 0.35, rotate=90)
    zc, yc = _fold_down_slash(z_d2, z_pin, 0.0)
    ax.plot([zc - 0.35, zc - 0.04], [yc, yc], color=METAL, lw=3, solid_capstyle="butt", zorder=4)
    ax.plot([zc + 0.04, zc + 0.35], [yc, yc], color=METAL, lw=3, solid_capstyle="butt", zorder=4)
    label(ax, zc + 0.42, yc, "pinhole", fontsize=8, ha="left")
    rotated_detector(ax, zc, yc - 0.25, 0.3, rotate=-90)
    label(ax, zc + 0.42, yc - 0.3, "detector", fontsize=8, ha="left")
    lens(ax, z_obj, 0.85, text="objective", text_y=-0.95)
    ax.add_patch(mpatches.Rectangle((z_foc - 0.1, -0.55), 0.2, 1.1, facecolor="#e9f5e9",
                                    edgecolor="#8fbf8f", zorder=1))
    label(ax, z_foc, -0.62, "specimen\n(scanned)", fontsize=8, va="top")
    # insets
    if images is None:
        s = np.linspace(-1.5, 1.5, 81)
        S, T = np.meshgrid(s, s)
        R2 = S**2 + T**2
        exc = np.exp(-R2/0.5)
        donut = R2*np.exp(-R2/0.5)
        images = (exc, donut, exc*np.exp(-np.log(2)*6*donut/donut.max()))
    names = ("excitation", "doughnut", "effective spot")
    size = 0.75
    y_i = 1.75
    for i, (img, name) in enumerate(zip(images, names)):
        zi = z_d2 + 0.1 + i*1.0
        _profile_image(ax, zi, y_i, size, np.asarray(img, dtype=float))
        label(ax, zi, y_i + size/2 + 0.05, name, fontsize=8, va="bottom")
    label(ax, z_d2 + 0.6, y_i, "×", fontsize=12)
    label(ax, z_d2 + 1.6, y_i, "→", fontsize=12)
    label(ax, z_d2 + 1.1, y_i - size/2 - 0.08, "survival exp(−ln2·I/I_s)", fontsize=7, va="top")
    ax.plot([], [], color=EXCITATION, label="excitation")
    ax.plot([], [], color=STRAY, label="STED (depletion) beam")
    ax.plot([], [], color=EMISSION, label="fluorescence")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    _finish(ax, (-1.7, z_foc + 0.8), (-2.2, 2.4), title)


ROAD = "#5b5b5b"
HOT_AIR = "#f4c99a"


def grin_rod_imaging(ax, title=None):
    """Sketch of a GRIN rod lens: an object in contact with the front face,
    rays that run on sine curves about the axis, an inverted image at half a
    pitch and an upright one after a full pitch (notebook 407, GRIN optics).

    The index falls from the axis outwards (shaded); a point on the axis is
    focused again every half pitch, a parallel bundle at a quarter pitch.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    P, h = 8.0, 1.0
    zz = np.linspace(0, P, 400)
    # the index profile as horizontal bands, darker on the axis
    for k, yy in enumerate(np.linspace(h, 0.0, 9)[:-1]):
        ax.add_patch(mpatches.Rectangle((0, -yy), P, 2*yy, facecolor=GLASS, alpha=0.35,
                                        edgecolor="none", zorder=0.5 + 0.01*k))
    ax.add_patch(mpatches.Rectangle((0, -h), P, 2*h, facecolor="none", edgecolor=EDGE, lw=1.2,
                                    zorder=3))
    ax.plot([-0.9, P + 0.9], [0, 0], color="0.55", lw=0.7, ls="-.", zorder=1)
    # rays from an axial point (blue) and an off-axis point (orange)
    for slope in (-0.55, -0.3, 0.3, 0.55):
        ax.plot(zz, slope/(2*np.pi/P)*np.sin(2*np.pi*zz/P), color=IMAGING, lw=1.1, zorder=2)
    y0 = 0.45
    for slope in (-0.5, 0.0, 0.5):
        ax.plot(zz, y0*np.cos(2*np.pi*zz/P) + slope/(2*np.pi/P)*np.sin(2*np.pi*zz/P),
                color=ILLUMINATION, lw=1.1, zorder=2)
    ax.annotate("", xy=(0, y0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="0.15", lw=1.6), zorder=4)
    ax.annotate("", xy=(P/2, -y0), xytext=(P/2, 0),
                arrowprops=dict(arrowstyle="-|>", color="0.15", lw=1.6), zorder=4)
    ax.annotate("", xy=(P, y0), xytext=(P, 0),
                arrowprops=dict(arrowstyle="-|>", color="0.15", lw=1.6), zorder=4)
    for z, txt in ((0, "object"), (P/4, "P/4"), (P/2, "P/2: inverted"), (3*P/4, "3P/4"),
                   (P, "P: upright")):
        ax.plot([z, z], [-h - 0.1, h + 0.1], color="0.4", lw=0.8, ls=":", zorder=1)
        label(ax, z, -h - 0.3, txt, fontsize=8, va="top")
    label(ax, P/2, h + 0.35, r"$n(\rho)$ highest on the axis", fontsize=8, va="bottom",
          color=EDGE)
    # index profile to the right
    rr = np.linspace(-h, h, 80)
    ax.plot(P + 1.3 + 0.7*(1 - rr**2), rr, color=EDGE, lw=1.2)
    ax.plot([P + 1.3, P + 1.3], [-h, h], color="0.6", lw=0.7)
    label(ax, P + 1.65, -h - 0.3, r"$n$", fontsize=9, va="top")
    _finish(ax, (-1.0, P + 2.4), (-h - 0.9, h + 0.9), title)


def road_mirage(ax, title=None):
    """Sketch of the inferior mirage over a hot road (notebook 407, GRIN optics).

    The air just above the road is hotter and has a lower index. Rays from
    the top of a distant car reach the eye on a direct, nearly straight
    path, and on a path that dips into the hot layer and is bent back
    upwards; the second arrives from below the horizon, so the eye sees an
    inverted image of the car (and of the sky) apparently lying on the
    road, like a reflection in water. Vertical scale strongly exaggerated.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    L, y_eye = 10.0, 1.6
    ax.add_patch(mpatches.Rectangle((-0.8, -1.0), L + 1.6, 1.0, facecolor=ROAD, edgecolor="none",
                                    zorder=1))
    for k, a in enumerate(np.linspace(0.45, 0.08, 6)):
        ax.add_patch(mpatches.Rectangle((-0.8, 0.06*k), L + 1.6, 0.06, facecolor=HOT_AIR, alpha=a,
                                        edgecolor="none", zorder=0.8))
    for z in np.arange(-0.4, L + 0.8, 1.2):
        ax.plot([z, z + 0.5], [-0.12, -0.12], color="w", lw=2, zorder=1.5)
    label(ax, 0.3*L, 0.55, "hot air: lower index", fontsize=8, color="#b5651d")
    eye = _person(ax, 0.0, 0.0, height=y_eye/0.86*0.95)
    # the car at the far end
    zc = L
    ax.add_patch(mpatches.FancyBboxPatch((zc - 0.5, 0.12), 1.0, 0.45, boxstyle="round,pad=0.02",
                                         facecolor="#c0392b", edgecolor="0.2", lw=0.8, zorder=4))
    ax.add_patch(mpatches.Polygon([(zc - 0.3, 0.57), (zc - 0.15, 0.85), (zc + 0.25, 0.85),
                                   (zc + 0.4, 0.57)], facecolor="#c0392b", edgecolor="0.2",
                                  lw=0.8, zorder=4))
    for dz in (-0.28, 0.28):
        ax.add_patch(mpatches.Circle((zc + dz, 0.12), 0.11, facecolor="0.15", zorder=5))
    top = np.array([zc + 0.05, 0.85])
    # direct ray
    ax.plot([eye[0], top[0]], [eye[1], top[1]], color=IMAGING, lw=1.3, zorder=3)
    # bent ray: a hyperbola with straight asymptotes, turning in the hot layer
    s1 = (-top[1] - eye[1])/(zc - eye[0])           # towards the mirror image of the car top
    z1 = eye[0] + (0.0 - eye[1])/s1
    s2 = top[1]/(top[0] - z1)
    zz = np.linspace(eye[0], top[0], 300)
    yy = 0.5*(s1 + s2)*(zz - z1) + 0.5*(s2 - s1)*np.sqrt((zz - z1)**2 + 0.5**2)
    ax.plot(zz, yy, color=LASER, lw=1.3, zorder=3)
    z_t, y_t = zz[np.argmin(yy)], yy.min()
    # the apparent direction of the bent ray and the inverted image (the car mirrored)
    ax.plot([eye[0], top[0]], [eye[1], -top[1]], color=LASER, lw=0.9, ls="--", zorder=2)
    ghost = dict(facecolor="#e8a09a", edgecolor="none", alpha=0.85, zorder=2)
    ax.add_patch(mpatches.Rectangle((zc - 0.5, -0.57), 1.0, 0.45, **ghost))
    ax.add_patch(mpatches.Polygon([(zc - 0.3, -0.57), (zc - 0.15, -0.85), (zc + 0.25, -0.85),
                                   (zc + 0.4, -0.57)], **ghost))
    z_img, y_img = zc, -0.85
    label(ax, z_img - 0.75, y_img + 0.45, "inverted image\n(seen on the road)", fontsize=8,
          ha="right", color="w")
    label(ax, 0.45*L, 1.45, "direct ray", fontsize=8, color=IMAGING)
    label(ax, z_t + 0.3, y_t + 0.3, "turning point", fontsize=8, color=LASER, ha="left")
    ax.plot([eye[0], L + 0.8], [eye[1], eye[1]], color="0.6", lw=0.7, ls=":", zorder=1)
    label(ax, L + 0.8, eye[1] + 0.12, "horizon", fontsize=8, ha="right", va="bottom", color="0.4")
    _finish(ax, (-0.8, L + 0.8), (-1.0, 2.2), title)


def lensless_camera(ax, kind="pinhole", title=None):
    """Sketch of a lensless camera (notebook 536, lensless imaging).

    - "pinhole": an object, a pinhole of diameter d and a screen at the
      distance v. Each object point casts a blurred spot (the shadow of the
      hole widened by diffraction) and the image is inverted.
    - "coded": two distant sources and a mask with many holes. Every source
      casts a shifted shadow of the whole mask; the detector records their
      sum, from which a correlation with the decoding array recovers the
      sources.
    - "diffuser": a point source, a smooth random phase plate (the diffuser)
      and a bare sensor a few millimetres behind it. The bumps of the
      diffuser act as weak random lenslets whose rays cross on the sensor in
      a network of bright caustics, the PSF.

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"pinhole", "coded", "diffuser"}, optional
    title : str, optional
    """

    if kind not in ("pinhole", "coded", "diffuser"):
        raise ValueError("kind must be 'pinhole', 'coded' or 'diffuser'.")
    mpatches = _patches()
    if kind == "pinhole":
        z_obj, z_hole, z_scr = -3.0, 0.0, 2.0
        r = 0.06
        ax.annotate("", xy=(z_obj, 0.85), xytext=(z_obj, 0.0),
                    arrowprops=dict(arrowstyle="-|>", color=ILLUMINATION, lw=2.5, mutation_scale=14))
        label(ax, z_obj, -0.15, "object", va="top")
        stop(ax, z_hole, 1.1, openings=((0.0, r),), width=0.06)
        label(ax, z_hole, -1.25, "pinhole, diameter d", va="top")
        for y0, col in ((0.85, ILLUMINATION), (0.0, IMAGING)):
            # geometric cone from the object point through the hole
            y_scr = [y0 + (yh - y0)*(z_scr - z_obj)/(z_hole - z_obj) for yh in (r, -r)]
            band(ax, [z_obj, z_hole, z_scr], [y0, r, y_scr[0]], [z_obj, z_hole, z_scr],
                 [y0, -r, y_scr[1]], color=col, alpha=0.25, lw=0.6)
            yc = np.mean(y_scr)
            yy = np.linspace(-0.22, 0.22, 80)
            spot = np.exp(-(yy/0.08)**2)
            ax.plot(z_scr + 0.08 + 0.3*spot, yc + yy, color=col, lw=1.4, zorder=5)
        ax.plot([z_scr, z_scr], [-1.1, 1.1], color="0.35", lw=3, zorder=4)
        label(ax, z_scr, -1.25, "screen", va="top")
        arrow(ax, z_hole, 0.95, z_scr, 0.95, style="<->", text="v", text_pos=((z_hole + z_scr)/2, 1.07),
              fontsize=9)
        label(ax, z_scr + 0.75, 0.0, "blurred,\ninverted\nimage\n(blur ≈ d and\n2.44 λv/d)",
              fontsize=8)
        _finish(ax, (z_obj - 0.5, z_scr + 1.35), (-1.6, 1.3), title)
    elif kind == "coded":
        z_src, z_mask, z_det = -3.2, 0.0, 2.2
        holes = [(-0.95, -0.8), (-0.65, -0.5), (-0.4, -0.25), (0.05, 0.25), (0.45, 0.55), (0.75, 0.95)]
        sources = ((0.7, STAR), (-0.45, STAR2))
        for ys, col in sources:
            point_source(ax, z_src, ys, color=col, size=90)
            for a, b in holes:
                ya = ys + (a - ys)*(z_det - z_src)/(z_mask - z_src)
                yb = ys + (b - ys)*(z_det - z_src)/(z_mask - z_src)
                band(ax, [z_src, z_mask, z_det], [ys, b, yb], [z_src, z_mask, z_det], [ys, a, ya],
                     color=col, alpha=0.13, edges=False)
                ax.add_patch(mpatches.Rectangle((z_det + 0.07 + (0.0 if col == STAR else 0.12), ya),
                                                0.1, yb - ya, facecolor=col, alpha=0.8, zorder=5,
                                                edgecolor="none"))
        # mask: opaque between the holes
        edges = [-1.15] + [e for h in holes for e in h] + [1.15]
        for a, b in zip(edges[::2], edges[1::2]):
            ax.add_patch(mpatches.Rectangle((z_mask - 0.03, a), 0.06, b - a, facecolor=METAL,
                                            edgecolor="none", zorder=4))
        label(ax, z_src, -0.75, "distant\nsources", va="top")
        label(ax, z_mask - 0.2, -1.3, "coded mask\n(MURA, ~50 % open)", va="top")
        ax.plot([z_det, z_det], [-1.15, 1.15], color="0.35", lw=3, zorder=4)
        label(ax, z_det + 0.45, -1.3, "detector: sum of\nshifted shadows", va="top")
        label(ax, z_det + 1.05, 0.0, "decode:\ncorrelate\nwith G", fontsize=8)
        _finish(ax, (z_src - 0.5, z_det + 1.5), (-1.75, 1.3), title)
    else:
        z_src, z_dif, z_sen = -3.0, 0.0, 1.8
        y = np.linspace(-0.9, 0.9, 400)
        bumps = 0.05*np.sin(7.1*y + 0.4) + 0.035*np.sin(13.3*y + 1.9) + 0.02*np.sin(23.0*y + 0.3)
        ax.fill_betweenx(y, z_dif - 0.08, z_dif + 0.04 + bumps, color=GLASS, zorder=3)
        ax.plot(z_dif + 0.04 + bumps, y, color=EDGE, lw=1.0, zorder=3.5)
        point_source(ax, z_src, 0.25, color=ILLUMINATION, size=90)
        slope = np.gradient(bumps, y)
        hits = []
        for yr in np.linspace(-0.85, 0.85, 41):
            ax.plot([z_src, z_dif], [0.25, yr], color=ILLUMINATION, lw=0.5, alpha=0.6, zorder=2)
            u = (yr - 0.25)/(z_dif - z_src) - 0.3*np.interp(yr, y, slope)
            y_end = yr + u*(z_sen - z_dif)
            hits.append(y_end)
            ax.plot([z_dif, z_sen], [yr, y_end], color=STRAY, lw=0.6, alpha=0.8, zorder=2)
        ax.plot([z_sen, z_sen], [-1.1, 1.1], color="0.35", lw=3, zorder=4)
        # intensity on the sensor: density of ray hits, smoothed
        ys = np.linspace(-1.1, 1.1, 300)
        dens = sum(np.exp(-((ys - h)/0.025)**2) for h in hits)
        ax.plot(z_sen + 0.08 + 0.12*dens/dens.max()*3, ys, color="k", lw=1.0, zorder=5)
        label(ax, z_src, 0.0, "point source\nat distance u", va="top")
        label(ax, z_dif - 0.35, -1.05, "smooth random\nphase plate", va="top")
        label(ax, z_sen + 0.5, -1.2, "bare sensor\n(z behind)", va="top")
        label(ax, z_sen + 0.95, 0.75, "caustics:\nthe PSF", fontsize=8)
        _finish(ax, (z_src - 0.6, z_sen + 1.4), (-1.6, 1.2), title)


def oct_setup(ax, kind="spectral", title=None):
    """Sketch of an optical coherence tomograph (notebook 505, OCT).

    A superluminescent diode (SLD) feeds a Michelson interferometer: the
    reference arm ends in a mirror, the sample arm focuses into a layered
    sample. The returning beams are recombined on the detection side.

    - "time": the reference mirror is scanned over the depth range and a
      single photodiode records fringes wherever the reference path matches
      the path to a reflector within the coherence length.
    - "spectral": the reference mirror is fixed, and a spectrometer (grating
      and line camera) records the spectrum. Each reflector modulates it with
      fringes whose frequency in k is proportional to its depth.

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"spectral", "time"}, optional
    title : str, optional
    """

    if kind not in ("spectral", "time"):
        raise ValueError("kind must be 'spectral' or 'time'.")
    mpatches = _patches()
    w = 0.25
    z_bs = 2.2
    laser(ax, 0.2, 0.0, length=1.0, height=0.45, text="SLD", color="0.3")
    band(ax, [0.2, z_bs], [w, w], [0.2, z_bs], [-w, -w], color=ILLUMINATION)
    # reference arm (up)
    y_ref = 2.0
    band(ax, [z_bs - w, z_bs - w], [0.0, y_ref], [z_bs + w, z_bs + w], [0.0, y_ref], color=REFERENCE,
         alpha=0.2)
    mirror(ax, z_bs, y_ref + 0.05, 0.8, np.pi/2)
    if kind == "time":
        arrow(ax, z_bs + 0.6, y_ref - 0.25, z_bs + 0.6, y_ref + 0.35, style="<|-|>", color="0.3")
        label(ax, z_bs + 0.75, y_ref + 0.05, "scanned\n$z_R$", ha="left", fontsize=8)
    else:
        label(ax, z_bs + 0.55, y_ref + 0.05, "fixed\n$z_R$", ha="left", fontsize=8)
    label(ax, z_bs, y_ref + 0.35, "reference mirror", va="bottom", fontsize=9)
    # sample arm (right): lens focusing into a layered sample
    z_l, z_s = 3.6, 4.6
    band(ax, [z_bs, z_l, z_s], [w, w, 0.03], [z_bs, z_l, z_s], [-w, -w, -0.03], color=ILLUMINATION)
    lens(ax, z_l, 0.4, text=None)
    layers = (("#f2e6d8", 0.18), ("#e6cfb8", 0.22), ("#d9b99b", 0.14), ("#cfa98a", 0.35))
    z0 = z_s - 0.05
    for col, d in layers:
        ax.add_patch(mpatches.Rectangle((z0, -0.75), d, 1.5, facecolor=col, edgecolor="0.5",
                                        lw=0.6, zorder=3))
        z0 += d
    label(ax, z_s + 0.4, -0.9, "layered sample", va="top")
    arrow(ax, z_s - 0.05, 0.95, z0, 0.95, style="-|>", color="0.3")
    label(ax, (z_s + z0)/2, 1.05, "depth z", va="bottom", fontsize=8)
    beam_splitter(ax, z_bs, 0.0, 0.8, "/", text=None)
    label(ax, z_bs - 0.55, 0.45, "beam\nsplitter", ha="right", fontsize=8)
    # detection (down)
    if kind == "time":
        band(ax, [z_bs - w, z_bs - w], [0.0, -1.5], [z_bs + w, z_bs + w], [0.0, -1.5], color="#8e5ba8")
        rotated_detector(ax, z_bs, -1.6, 0.3)
        label(ax, z_bs - 0.45, -1.6, "photodiode", ha="right", fontsize=8)
        d = np.linspace(-1.0, 1.0, 600)
        env = sum(a*np.exp(-((d - c)/0.06)**2) for a, c in ((1.0, -0.6), (0.45, -0.1), (0.7, 0.5)))
        ax.plot(z_bs + 1.6 + 0.9*d, -1.6 + 0.3*env*np.cos(2*np.pi*d/0.035), color="#8e5ba8", lw=0.6)
        label(ax, z_bs + 1.6, -2.0, "signal vs. $z_R$: fringe packets\nat the reflector depths",
              va="top", fontsize=8)
    else:
        band(ax, [z_bs - w, z_bs - w], [0.0, -1.1], [z_bs + w, z_bs + w], [0.0, -1.1], color="#8e5ba8")
        # transmission grating and a fan of colours onto a line camera
        ax.add_patch(mpatches.Rectangle((z_bs - 0.4, -1.18), 0.8, 0.08, facecolor="0.6",
                                        edgecolor="0.3", hatch="||||", zorder=4))
        label(ax, z_bs - 0.5, -1.15, "grating", ha="right", fontsize=8)
        colours = ("#3a6fd8", "#2ca7a0", "#5aa469", "#e0a000", "#d6604d")
        for i, c in enumerate(colours):
            zc = z_bs + 0.25 + 0.38*i
            ax.plot([z_bs, zc], [-1.18, -2.2], color=c, lw=1.6, alpha=0.9)
        ax.add_patch(mpatches.Rectangle((z_bs + 0.1, -2.32), 1.85, 0.12, facecolor="0.35",
                                        edgecolor="none", zorder=4))
        label(ax, z_bs + 1.0, -2.4, "line camera: $I(k)$", va="top", fontsize=8)
        k = np.linspace(0, 1, 500)
        spec = np.exp(-((k - 0.5)/0.22)**2)*(1 + 0.5*np.cos(2*np.pi*14*k) + 0.3*np.cos(2*np.pi*31*k))
        ax.plot(z_bs + 2.4 + 1.6*k, -2.0 + 0.4*spec/spec.max(), color="#8e5ba8", lw=0.8)
        label(ax, z_bs + 3.2, -2.25, "spectrum: fringes,\nfrequency ∝ depth", va="top", fontsize=8)
    _finish(ax, (-1.0, 6.2), (-3.0, 2.9), title)


BEAD = "#e8eef5"


def _refract2d(d, n_hat, n1, n2):
    """Refract the unit direction d at a surface with unit normal n_hat
    (pointing against d) from index n1 into n2 (None on total reflection)."""

    cos_i = -np.dot(d, n_hat)
    mu = n1/n2
    k = 1 - mu**2*(1 - cos_i**2)
    if k < 0:
        return None
    return mu*d + (mu*cos_i - np.sqrt(k))*n_hat


def _ray_through_sphere(p0, d, c, R, n_rel):
    """Points of a ray from p0 along d through a circle (centre c, radius R)
    and its exit direction (refraction only, no reflections), or None if it
    misses."""

    p0, d, c = (np.asarray(v, dtype=float) for v in (p0, d, c))
    oc = p0 - c
    b = np.dot(oc, d)
    disc = b**2 - (np.dot(oc, oc) - R**2)
    if disc <= 0:
        return None
    p1 = p0 + (-b - np.sqrt(disc))*d
    t = _refract2d(d, (p1 - c)/R, 1.0, n_rel)
    p2 = p1 - 2*np.dot(p1 - c, t)*t
    d_out = _refract2d(t, -(p2 - c)/R, n_rel, 1.0)
    return p1, p2, d_out


def optical_tweezers(ax, title=None):
    """Sketch of an optical tweezers setup (notebook 314).

    A laser beam is expanded so that it overfills the back aperture of a
    high NA water immersion objective, which focuses it into a sample
    chamber. A bead near the focus is trapped slightly beyond it. A
    condenser collects the light behind the chamber; a quadrant photodiode
    in its back focal plane measures the bead's displacement (back focal
    plane interferometry). A dichroic mirror sends the image of the sample
    to a camera.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    z_l1, f1 = 0.0, 0.45
    z_l2, f2 = 1.35, 0.9
    z_dic = 2.35
    z_obj, f_o = 3.4, 0.75
    z_foc = z_obj + f_o
    z_cond, f_c = z_foc + 0.75, 0.75
    z_qpd = z_cond + 1.0
    w = 0.22
    laser(ax, z_l1 - 0.35, 0.0, length=1.0, height=0.34, text="laser\n1064 nm", fontsize=8)
    lenses = [(z_l1, f1), (z_l2, f2)]
    zt, yt = paraxial_ray(lenses, z_l1 - 0.35, w, 0.0, z_obj)
    zb, yb = paraxial_ray(lenses, z_l1 - 0.35, -w, 0.0, z_obj)
    h_obj = 0.38                                       # back aperture, overfilled by the beam
    band(ax, zt, yt, zb, yb, color=LASER, alpha=0.2)
    ax.plot([z_obj, z_foc], [h_obj, 0.0], color=LASER, lw=0.8, zorder=2)
    ax.plot([z_obj, z_foc], [-h_obj, 0.0], color=LASER, lw=0.8, zorder=2)
    ax.add_patch(mpatches.Polygon([(z_obj, h_obj), (z_foc, 0), (z_obj, -h_obj)], closed=True,
                                  facecolor=LASER, alpha=0.3, edgecolor="none", zorder=1))
    # behind the focus: the diverging beam is collected by the condenser
    ax.add_patch(mpatches.Polygon([(z_foc, 0), (z_cond, 0.75*h_obj/f_o*f_c + 0.0),
                                   (z_qpd, 0.75*h_obj/f_o*f_c), (z_qpd, -0.75*h_obj/f_o*f_c),
                                   (z_cond, -0.75*h_obj/f_o*f_c)], closed=True,
                                  facecolor=LASER, alpha=0.14, edgecolor="none", zorder=1))
    lens(ax, z_l1, 0.3, text="beam\nexpander", text_y=-0.5, fontsize=8)
    lens(ax, z_l2, 0.6)
    mirror(ax, z_dic, 0.0, 1.1, np.pi/4, dichroic=True)
    label(ax, z_dic, -0.62, "dichroic", fontsize=8, va="top")
    stop(ax, z_obj - 0.22, 0.75, openings=((0, h_obj),), width=0.04)
    label(ax, z_obj - 0.22, 0.8, "back aperture\n(overfilled)", fontsize=8, va="bottom")
    ax.add_patch(mpatches.Polygon([(z_obj - 0.15, -0.6), (z_obj + 0.25, -0.45), (z_obj + 0.25, 0.45),
                                   (z_obj - 0.15, 0.6)], closed=True, facecolor="0.8", edgecolor="0.4",
                                  zorder=3))
    label(ax, z_obj + 0.05, -0.7, "objective\nNA 1.2 (water)", fontsize=8, va="top")
    # sample chamber: coverslip, water, slide
    ax.add_patch(mpatches.Rectangle((z_obj + 0.4, -0.75), 0.08, 1.5, facecolor=GLASS, edgecolor=EDGE,
                                    lw=0.8, zorder=2))
    ax.add_patch(mpatches.Rectangle((z_obj + 0.48, -0.75), 0.55, 1.5, facecolor="#eaf4fb",
                                    edgecolor="none", zorder=0.5))
    ax.add_patch(mpatches.Rectangle((z_obj + 1.03, -0.75), 0.08, 1.5, facecolor=GLASS, edgecolor=EDGE,
                                    lw=0.8, zorder=2))
    ax.add_patch(mpatches.Circle((z_foc + 0.05, 0.0), 0.09, facecolor=BEAD, edgecolor="0.3", lw=1,
                                 zorder=5))
    label(ax, z_obj + 0.75, 0.8, "sample in water", fontsize=8, va="bottom")
    label(ax, z_foc + 0.05, -0.16, "bead", fontsize=8, va="top")
    lens(ax, z_cond, 0.55)
    label(ax, z_cond, -0.7, "condenser", fontsize=8, va="top")
    ax.add_patch(mpatches.Rectangle((z_qpd, -0.32), 0.07, 0.64, facecolor="0.35", edgecolor="none",
                                    zorder=4))
    ax.plot([z_qpd + 0.035]*2, [-0.32, 0.32], color="white", lw=0.8, zorder=5)
    label(ax, z_qpd + 0.04, -0.4, "QPD\n(back focal\nplane)", fontsize=8, va="top")
    # imaging path: via the dichroic to a camera
    ax.add_patch(mpatches.Rectangle((z_dic - 0.25, 1.15), 0.5, 0.1, facecolor="0.35", edgecolor="none",
                                    zorder=4))
    label(ax, z_dic + 0.32, 1.2, "camera", fontsize=8, ha="left")
    for sgn in (-1, 1):
        ax.plot([z_dic + sgn*0.12, z_dic + sgn*0.12], [sgn*0.12, 1.15], color=IMAGING, lw=0.8,
                ls="--", zorder=2)
    label(ax, z_dic - 0.2, 0.75, "image", fontsize=8, ha="right", color=IMAGING)
    _finish(ax, (z_l1 - 1.45, z_qpd + 0.45), (-1.25, 1.45), title)


def ashkin_rays(ax, offset=(0.6, 0.0), n_rel=1.35, title=None):
    """Ashkin's picture of the forces on a sphere in a focus (notebook 314, optical tweezers).

    Two rays a and b from the edge of the objective's aperture converge
    towards the focus f, are refracted by a sphere (index ratio n_rel; the
    weaker reflections are omitted) and leave it in new directions. Each
    ray loses the momentum d_in - d_out, which pushes the sphere (thin
    arrows F_a, F_b); their sum (thick arrow) points back towards the focus.

    Parameters
    ----------
    ax : matplotlib Axes
    offset : (dz, dy), optional
        Position of the sphere's centre relative to the focus, in sphere
        radii. (0.6, 0): beyond the focus, (-0.6, 0): before it, (0, 0.6):
        beside it.
    n_rel : number, optional
    title : str, optional
    """

    mpatches = _patches()
    R = 1.0
    c = np.array(offset, dtype=float)*R
    ax.add_patch(mpatches.Circle(tuple(c), R, facecolor=BEAD, edgecolor="0.3", lw=1.2, zorder=1))
    ax.plot(0, 0, "+", color="0.2", ms=9, mew=1.5, zorder=5)
    label(ax, -0.1, -0.12, "f", fontsize=11, ha="right", va="top", style="italic")
    z_start = -2.6
    F_sum = np.zeros(2)
    for name, ang, col in [("a", 0.6, LASER), ("b", -0.6, "#b0413e")]:
        d = np.array([np.cos(ang), np.sin(ang)])
        p0 = -d*(-z_start/np.cos(ang))
        res = _ray_through_sphere(p0, d, c, R, n_rel)
        if res is None:
            ax.plot([p0[0], 2.4], [p0[1], p0[1] + d[1]/d[0]*(2.4 - p0[0])], color=col, lw=1.4)
            continue
        p1, p2, d_out = res
        if d_out is None:
            continue
        p3 = p2 + d_out*(2.6 - p2[0])/max(d_out[0], 0.2)
        ax.plot([p0[0], p1[0], p2[0], p3[0]], [p0[1], p1[1], p2[1], p3[1]], color=col, lw=1.4, zorder=3)
        ax.plot([p1[0], 0], [p1[1], 0], color=col, lw=0.8, ls=":", zorder=2)
        arrow(ax, *(p0 + 0.35*d), *(p0 + 0.6*d), color=col, lw=1.4)
        label(ax, p0[0] - 0.05, p0[1] + (0.18 if ang > 0 else -0.18), name, fontsize=10, color=col,
              style="italic")
        F = d - d_out
        F_sum += F
        tip = c + 3.0*F
        arrow(ax, c[0], c[1], tip[0], tip[1], color=col, lw=1.3, mutation_scale=11)
        e = F/np.linalg.norm(F)
        label(ax, tip[0] + 0.2*e[0], tip[1] + 0.2*e[1], "F$_{}$".format(name), fontsize=10, color=col)
    tip = c + 3.0*F_sum
    arrow(ax, c[0], c[1], tip[0], tip[1], color="0.1", lw=2.6, mutation_scale=15)
    ax.plot(*c, "o", color="0.1", ms=3, zorder=6)
    e = F_sum/np.linalg.norm(F_sum)
    label(ax, tip[0] + 0.22*e[0], tip[1] + 0.22*e[1], "F", fontsize=12, color="0.1")
    _finish(ax, (z_start - 0.1, 2.7), (-2.0, 2.0), title)


def momentum_balance(ax, title=None):
    """The force on a scatterer from the momentum flux far away (notebook 314, optical tweezers).

    The focused beam comes in through the left part of a large sphere
    around the focus and leaves through the right part. A bead near the
    focus scatters light into all directions and changes the outgoing
    beam; the force on the bead is the momentum that comes in minus the
    momentum that goes out, the Maxwell stress tensor integrated over the
    large sphere.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    Rs = 2.0
    th = np.linspace(0, 2*np.pi, 300)
    ax.plot(Rs*np.cos(th), Rs*np.sin(th), color="0.45", lw=1, ls="--")
    a = np.deg2rad(55)
    ax.add_patch(mpatches.Polygon([(-Rs*np.cos(a), Rs*np.sin(a)), (0, 0), (-Rs*np.cos(a), -Rs*np.sin(a))],
                                  closed=True, facecolor=LASER, alpha=0.28, edgecolor="none"))
    b = np.deg2rad(46)
    ax.add_patch(mpatches.Polygon([(0, 0), (Rs*np.cos(b), Rs*np.sin(b)), (Rs*np.cos(b), -Rs*np.sin(b))],
                                  closed=True, facecolor=LASER, alpha=0.22, edgecolor="none"))
    ax.add_patch(mpatches.Circle((0.18, 0), 0.22, facecolor=BEAD, edgecolor="0.3", lw=1, zorder=4))
    for r in (0.55, 0.85, 1.15, 1.45):
        ax.plot(0.18 + r*np.cos(th), r*np.sin(th), color="#2a7ab9", lw=0.7, alpha=0.6, zorder=2)
    for ang in (180 - 35, 180, 180 + 35):
        t = np.deg2rad(ang)
        arrow(ax, 1.55*Rs*np.cos(t)*0.7 + 0.0, 1.55*Rs*np.sin(t)*0.7, 1.05*Rs*np.cos(t)*0.7,
              1.05*Rs*np.sin(t)*0.7, color=LASER, lw=1.4)
    for ang in (-28, 0, 28):
        t = np.deg2rad(ang)
        arrow(ax, 1.03*Rs*np.cos(t), 1.03*Rs*np.sin(t), 1.33*Rs*np.cos(t), 1.33*Rs*np.sin(t),
              color=LASER, lw=1.4)
    for ang in (75, 120, -75, -120, 160):
        t = np.deg2rad(ang)
        arrow(ax, 1.03*Rs*np.cos(t), 1.03*Rs*np.sin(t), 1.22*Rs*np.cos(t), 1.22*Rs*np.sin(t),
              color="#2a7ab9", lw=1.0)
    label(ax, -2.95, 1.5, "incoming\nbeam", fontsize=9, color=LASER)
    label(ax, 2.95, 1.25, "outgoing beam\n+ scattered", fontsize=9, color=LASER)
    label(ax, 0.0, 2.55, "scattered light (all directions)", fontsize=9, color="#2a7ab9")
    label(ax, 0.0, -2.5, "F = (momentum in) − (momentum out)\n= ∮ T·n dA on a sphere far away",
          fontsize=9, va="top")
    label(ax, 0.18, -0.32, "bead", fontsize=8, va="top")
    _finish(ax, (-3.6, 3.6), (-3.1, 2.8), title)


PULSE = "#d6604d"
PHASE_FRONT = "0.45"


def pulse_through_lens(ax, achromat=False, title=None):
    """Sketch of Bor's pulse-front delay in a lens (notebook 117, ultrashort pulses).

    A collimated beam carries a short pulse (red band) on a plane phase
    front. Behind a singlet the phase fronts (grey arcs) converge on the
    focus, but the pulse travels with the group velocity: it lags behind
    the phase front, most on the axis, where the glass is thickest, and
    reaches the focus spread in time by the delay Delta T. Behind an
    achromat (achromat=True, a cemented crown and flint doublet) pulse front
    and phase front coincide.

    Parameters
    ----------
    ax : matplotlib Axes
    achromat : bool, optional
    title : str, optional
    """

    mpatches = _patches()
    h, f = 1.0, 3.2
    z_l = 0.0
    if achromat:
        yy = np.linspace(-h, h, 41)
        b1 = 0.16*(1 - (yy/h)**2)
        crown = np.r_[np.c_[z_l - 0.02 - b1, yy], np.c_[np.full_like(yy, z_l + 0.02), yy[::-1]]]
        ax.add_patch(mpatches.Polygon(crown, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1,
                                      zorder=3))
        flint = np.r_[np.c_[np.full_like(yy, z_l + 0.02), yy],
                      np.c_[z_l + 0.12 - 0.06*(1 - (yy[::-1]/h)**2), yy[::-1]]]
        ax.add_patch(mpatches.Polygon(flint, closed=True, facecolor="#9fbfdc", edgecolor=EDGE,
                                      lw=1, zorder=3))
        label(ax, z_l, -1.2, "achromat (crown + flint)", va="top")
    else:
        lens(ax, z_l, h, thickness=0.36)
        label(ax, z_l, -1.2, "singlet", va="top")
    # incoming beam, phase fronts and the pulse
    band(ax, [-2.6, z_l], [h, h], [-2.6, z_l], [-h, -h], color=PULSE, alpha=0.08, edges=False)
    for z in (-2.3, -1.9, -1.5, -0.7, -0.3):
        ax.plot([z, z], [-h, h], color=PHASE_FRONT, lw=0.8, zorder=2)
    ax.add_patch(mpatches.Rectangle((-1.15, -h), 0.12, 2*h, facecolor=PULSE, alpha=0.85,
                                    edgecolor="none", zorder=4))
    label(ax, -1.1, 1.22, "pulse on a\nphase front", fontsize=8, va="bottom")
    # converging beam
    band(ax, [z_l, f], [h, 0.0], [z_l, f], [-h, 0.0], color=PULSE, alpha=0.08, edges=False)
    for zc in (1.0, 1.7, 2.3):
        rr = f - zc
        y_edge = h*rr/f
        phi = np.linspace(-np.arcsin(y_edge/np.hypot(rr, 0) if rr else 0), np.arcsin(y_edge/rr), 41)
        ax.plot(f - rr*np.cos(phi), rr*np.sin(phi), color=PHASE_FRONT, lw=0.8, zorder=2)
    # the pulse front behind the lens, on (or behind) the phase front at z = 1.45
    rr = f - 1.45
    y_edge = h*rr/f
    phi = np.linspace(-np.arcsin(y_edge/rr), np.arcsin(y_edge/rr), 61)
    zp, yp = f - rr*np.cos(phi), rr*np.sin(phi)
    ax.plot(zp, yp, color=PHASE_FRONT, lw=0.8, ls="--", zorder=2)
    lag = 0.0 if achromat else 0.38*(1 - (yp/y_edge)**2)
    ax.plot(zp - lag, yp, color=PULSE, lw=4.5, alpha=0.9, solid_capstyle="round", zorder=4)
    if achromat:
        label(ax, 1.45, 0.9, "pulse front =\nphase front", fontsize=8, va="bottom")
    else:
        arrow(ax, zp[30], 0.0, zp[30] - 0.38, 0.0, color="0.15", style="<->",
              text="ΔT", text_pos=(zp[30] - 0.19, 0.13), fontsize=9)
        label(ax, 1.25, 0.9, "pulse front lags behind\nthe phase front (n_g > n)",
              fontsize=8, va="bottom")
    point_source(ax, f, 0.0, color="k", size=18)
    label(ax, f + 0.1, -0.22, "focus", fontsize=8, ha="left")
    _finish(ax, (-2.7, f + 0.7), (-1.55, 1.6), title)


def pulse_front_tilt(ax, element="prism", title=None):
    """Sketch of the pulse-front tilt behind a prism or a grating (notebook
    117, ultrashort pulses).

    The colours leave the element at different angles (angular dispersion
    d theta/d lambda). The phase fronts stay normal to the beam, but the
    pulse front (red band) is tilted against them by the angle gamma with
    tan gamma = lambda d theta/d lambda: behind a prism the part of the beam
    that crossed the thick base lags; behind a grating the part that hit
    the grating later lags.

    Parameters
    ----------
    ax : matplotlib Axes
    element : {"prism", "grating"}, optional
    title : str, optional
    """

    if element not in ("prism", "grating"):
        raise ValueError("element must be 'prism' or 'grating'.")
    mpatches = _patches()
    w = 0.32
    if element == "prism":
        apex = np.deg2rad(60)
        top, base = (0.0, 1.0), 1.7
        a2 = apex/2
        pts = [top, (-base*np.tan(a2), top[1] - base), (base*np.tan(a2), top[1] - base)]
        ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1,
                                      zorder=3))
        z_in, y_in, ang_in = -0.5, 0.15, np.deg2rad(22)
        p_out, ang_out = (0.5, 0.15), -np.deg2rad(22)
        label(ax, 0.0, -0.95, "prism", va="top")
        tilt = -np.deg2rad(28)       # the base side lags; drawn exaggerated
        colours = ((-0.12, "#2a7ab9"), (0.0, "#5aa469"), (0.12, "#d6604d"))
    else:
        z_g = 0.0
        ax.plot([z_g, z_g], [-1.0, 1.0], color="0.25", lw=2.5, zorder=3)
        for y in np.linspace(-0.95, 0.95, 20):
            ax.plot([z_g, z_g + 0.06], [y, y + 0.04], color="0.25", lw=0.8, zorder=3)
        z_in, y_in, ang_in = z_g, 0.0, 0.0
        p_out, ang_out = (z_g, 0.0), -np.deg2rad(30)
        label(ax, 0.0, -1.1, "grating", va="top")
        tilt = np.deg2rad(30)        # pulse front parallel to the grating
        colours = ((0.12, "#2a7ab9"), (0.0, "#5aa469"), (-0.12, "#d6604d"))
    # incoming beam (from the left, at angle ang_in) with a normal pulse front
    d_in = np.array([np.cos(ang_in), np.sin(ang_in)])
    n_in = np.array([-d_in[1], d_in[0]])
    P0 = np.array([z_in, y_in]) - 2.2*d_in
    e1, e2 = P0 + w*n_in, P0 - w*n_in
    f1, f2 = np.array([z_in, y_in]) + w*n_in, np.array([z_in, y_in]) - w*n_in
    band(ax, [e1[0], f1[0]], [e1[1], f1[1]], [e2[0], f2[0]], [e2[1], f2[1]], color=PULSE,
         alpha=0.1, edges=False)
    c = P0 + 1.1*d_in
    ax.plot([c[0] + w*n_in[0], c[0] - w*n_in[0]], [c[1] + w*n_in[1], c[1] - w*n_in[1]],
            color=PULSE, lw=4.5, alpha=0.9, zorder=4)
    for s in (0.5, 0.8, 1.4, 1.7):
        q = P0 + s*d_in
        ax.plot([q[0] + w*n_in[0], q[0] - w*n_in[0]], [q[1] + w*n_in[1], q[1] - w*n_in[1]],
                color=PHASE_FRONT, lw=0.8, zorder=2)
    # dispersed colours
    for da, col in colours:
        a = ang_out + da
        ax.plot([p_out[0], p_out[0] + 2.4*np.cos(a)], [p_out[1], p_out[1] + 2.4*np.sin(a)],
                color=col, lw=1.0, zorder=2)
    # outgoing beam: phase fronts normal to it, tilted pulse front
    d_o = np.array([np.cos(ang_out), np.sin(ang_out)])
    n_o = np.array([-d_o[1], d_o[0]])
    O = np.array(p_out)
    band(ax, [O[0] + w*n_o[0], O[0] + w*n_o[0] + 2.4*d_o[0]],
         [O[1] + w*n_o[1], O[1] + w*n_o[1] + 2.4*d_o[1]],
         [O[0] - w*n_o[0], O[0] - w*n_o[0] + 2.4*d_o[0]],
         [O[1] - w*n_o[1], O[1] - w*n_o[1] + 2.4*d_o[1]], color=PULSE, alpha=0.1, edges=False)
    for s in (0.6, 0.95, 1.95, 2.25):
        q = O + s*d_o
        ax.plot([q[0] + w*n_o[0], q[0] - w*n_o[0]], [q[1] + w*n_o[1], q[1] - w*n_o[1]],
                color=PHASE_FRONT, lw=0.8, zorder=2)
    q = O + 1.45*d_o
    m = np.array([np.cos(np.arctan2(n_o[1], n_o[0]) + tilt), np.sin(np.arctan2(n_o[1], n_o[0]) + tilt)])
    L = w/np.cos(tilt)
    ax.plot([q[0] + L*m[0], q[0] - L*m[0]], [q[1] + L*m[1], q[1] - L*m[1]], color=PULSE, lw=4.5,
            alpha=0.9, zorder=4)
    ax.plot([q[0] + w*n_o[0], q[0] - w*n_o[0]], [q[1] + w*n_o[1], q[1] - w*n_o[1]],
            color=PHASE_FRONT, lw=0.8, ls="--", zorder=3)
    label(ax, q[0] + 0.55, q[1] + 0.55, "tilted pulse front\ntan γ = λ dθ/dλ", fontsize=8,
          ha="left")
    label(ax, P0[0] + 1.0, P0[1] + 0.95, "pulse front =\nphase front", fontsize=8)
    _finish(ax, (P0[0] - 0.3, O[0] + 3.2), (-1.5, 1.45), title)


# ---------------------------------------------------------------------------
# Foundations and conventions (notebook 000)
# ---------------------------------------------------------------------------

def _box(ax, x, y, w, h, title, lines=(), modules=None, color="#eef4fa", edgecolor=EDGE,
         fontsize=8.5):
    """A rounded box with a bold title, some lines of text and a line of
    module names in a monospaced font (the approximation map)."""

    mpatches = _patches()
    ax.add_patch(mpatches.FancyBboxPatch((x - w/2, y - h/2), w, h,
                                         boxstyle="round,pad=0.02,rounding_size=0.15",
                                         facecolor=color, edgecolor=edgecolor, lw=1.1, zorder=3))
    rows = [(title, dict(weight="bold", fontsize=fontsize + 0.5))]
    rows += [(t, dict(fontsize=fontsize)) for t in lines]
    if modules:
        rows.append((modules, dict(fontsize=fontsize - 0.5, family="monospace", color="#1d4f7a")))
    n = len(rows)
    for i, (t, kw) in enumerate(rows):
        yy = y + h/2*(0.62 - 1.24*i/max(n - 1, 1)) if n > 1 else y
        ax.text(x, yy, t, ha="center", va="center", zorder=4, **kw)


def approximation_map(ax, title=None):
    """The levels of approximation from Maxwell's equations down to rays and
    Fraunhofer diffraction, with the pyoptics modules that work on each
    level (notebook 000, foundations and conventions).

    Every arrow names the assumption that leads from one level to the next.
    Polarization (Jones and Stokes vectors) branches off where the field is
    a sum of transverse plane waves, interfaces and thin films where the
    medium is piecewise homogeneous in planar layers; both are exact
    solutions of Maxwell's equations under these assumptions.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    W, H = 4.7, 1.25
    boxes = {
        "maxwell": (8.0, 10.0, "Maxwell's equations",
                    ("∇×E = −∂B/∂t,  ∇×H = J + ∂D/∂t",),
                    "fdtd  (time domain, any structure)"),
        "vector": (8.0, 7.9, "vector Helmholtz equation",
                   ("∇×∇×E − k₀² n²(r) E = 0",),
                   "fdfd  litho.rcwa  analytical (Mie)"),
        "layers": (2.2, 7.9, "planar interfaces and layers",
                   ("Fresnel coefficients, 2×2 matrices",),
                   "interfaces  thin_films  coatings"),
        "jones": (13.6, 7.9, "polarization",
                  ("E⊥ = (E_x, E_y): Jones, Stokes, Mueller",),
                  "polarization  litho.jones_pupil"),
        "scalar": (8.0, 5.8, "scalar Helmholtz equation",
                   ("(∇² + k₀² n²(r)) U = 0",),
                   "wpm  fdfd (2D: Ez or Hz exactly)"),
        "angular": (4.6, 3.7, "angular spectrum = Rayleigh-Sommerfeld",
                    ("U = Σ A(k⊥) exp(i(k⊥·r⊥ + k_z z))",),
                    "propagators (also vectorial)  tilted"),
        "eikonal": (11.4, 3.7, "eikonal and rays",
                    ("|∇S|² = n²,  d/ds(n dr/ds) = ∇n",),
                    "raytrace  grin  raywave"),
        "fresnel": (4.6, 1.6, "Fresnel (paraxial) diffraction",
                    ("2ik ∂_z u + ∇⊥² u = 0: Gaussian beams",),
                    "propagators.fresnel_*  beams  modes"),
        "abcd": (11.4, 1.6, "paraxial rays",
                 ("(y, nu) → ABCD,  q-law for beams",),
                 "abcd  delano  raytrace.paraxial()"),
        "fraun": (4.6, -0.5, "Fraunhofer diffraction, imaging",
                  ("far field = Fourier transform of the pupil",),
                  "propagators.fraunhofer  imaging  litho"),
    }
    colors = {"maxwell": "#fde9c9", "layers": "#e6f2e3", "jones": "#efe6f5"}
    widths = {"layers": 4.2, "jones": 4.2}
    for key, (x, y, t, lines, mods) in boxes.items():
        _box(ax, x, y, widths.get(key, W), H, t, lines, mods,
             color=colors.get(key, "#eef4fa"))

    def link(a, b, text, side="right", dx=0.0, ls="-", rad=0.0, fontsize=7.8):
        xa, ya = boxes[a][:2]
        xb, yb = boxes[b][:2]
        if abs(ya - yb) < 1e-9:      # horizontal link
            sgn = np.sign(xb - xa)
            p0, p1 = (xa + sgn*widths.get(a, W)/2, ya), (xb - sgn*widths.get(b, W)/2, yb)
        else:
            p0, p1 = (xa + dx, ya - H/2), (xb + dx, yb + H/2)
        ax.annotate("", xy=p1, xytext=p0, zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color="0.3", lw=1.0, ls=ls,
                                    mutation_scale=10, shrinkA=1, shrinkB=1,
                                    connectionstyle="arc3,rad=%g" % rad))
        xm, ym = (p0[0] + p1[0])/2, (p0[1] + p1[1])/2
        if abs(ya - yb) < 1e-9:
            ax.text(xm, ym - 0.1, text, fontsize=fontsize, color="0.25", style="italic",
                    ha="center", va="top", zorder=4)
            return
        off = 0.12 if side == "right" else -0.12
        ax.text(xm + off, ym, text, fontsize=fontsize, color="0.25", style="italic",
                ha="left" if side == "right" else "right", va="center", zorder=4)

    link("maxwell", "vector", "time harmonic exp(−iωt),\nlinear isotropic medium")
    link("maxwell", "jones", "transverse plane waves", rad=-0.15)
    link("vector", "layers", "planar\nlayers")
    link("vector", "scalar", "n varies slowly over λ:\ncomponents decouple")
    link("scalar", "angular", "homogeneous n", side="left")
    link("scalar", "eikonal", "λ → 0:  U = A exp(ik₀S)")
    link("angular", "fresnel", "paraxial: k_z ≈ k − k⊥²/2k", side="left")
    link("eikonal", "abcd", "small angles and heights")
    link("fresnel", "fraun", "far field: N_F = a²/λz ≪ 1\n(or the focal plane of a lens)",
         side="left")
    ax.annotate("", xy=(11.4 - W/2, 1.6), xytext=(4.6 + W/2, 1.6), zorder=2,
                arrowprops=dict(arrowstyle="<|-|>", color="0.45", lw=1.0, ls="--",
                                mutation_scale=10))
    ax.text(8.0, 1.75, "same matrices", fontsize=7.8, color="0.35", style="italic",
            ha="center", va="bottom")
    ax.annotate("", xy=(11.4 - W/2, 3.7), xytext=(4.6 + W/2, 3.7), zorder=2,
                arrowprops=dict(arrowstyle="<|-|>", color="0.45", lw=1.0, ls="--",
                                mutation_scale=10))
    ax.text(8.0, 3.85, "rays ↔ waves:\nstationary phase", fontsize=7.8, color="0.35",
            style="italic", ha="center", va="bottom")
    _finish(ax, (-0.1, 16.1), (-1.4, 10.9), title)


def sign_conventions(ax, title=None):
    """Coordinates and sign conventions of pyoptics in one meridional
    section (notebook 000, foundations and conventions): the axes, the direction of propagation, the
    signs of radii, thicknesses, ray angles and field angles, and the two
    mirror conventions of `abcd` (unfolded) and `raytrace` (real geometry).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    # axes
    z0, y0 = -1.7, -1.85
    arrow(ax, z0, y0, z0 + 1.0, y0, color="0.1", lw=1.4)
    arrow(ax, z0, y0, z0, y0 + 1.0, color="0.1", lw=1.4)
    ax.add_patch(mpatches.Circle((z0, y0), 0.09, facecolor="white", edgecolor="0.1", lw=1.2,
                                 zorder=5))
    ax.plot(z0, y0, "o", color="0.1", ms=2.5, zorder=6)
    label(ax, z0 + 1.12, y0, "z", fontsize=11, ha="left")
    label(ax, z0, y0 + 1.15, "y", fontsize=11, va="bottom")
    label(ax, z0 - 0.15, y0 - 0.2, "x (towards you)", fontsize=8, ha="right", va="top")
    ax.plot([-1.2, 13.3], [0, 0], color="0.6", lw=0.8, ls="-.", zorder=1)
    label(ax, 9.6, 0.12, "optical axis", fontsize=8, ha="right", va="bottom", color="0.4")
    # incoming plane wave with tilted field
    field = np.deg2rad(12)
    for yy in (0.55, 1.0, 1.45):
        ax.plot([-1.0, 1.4], [yy - 0.9 - 2.4*np.tan(field), yy - 0.9], color=ILLUMINATION, lw=1.0)
    label(ax, 0.6, -1.15, "field > 0: rays go up (+y)", fontsize=8, color="#8a6300")
    # wave crest moving in +z
    zz = np.linspace(-1.0, 1.5, 200)
    ax.plot(zz, 1.85 + 0.18*np.cos(2*np.pi*zz/0.5), color=IMAGING, lw=1.0)
    arrow(ax, 0.9, 2.25, 1.6, 2.25, color=IMAGING, lw=1.2)
    label(ax, 0.25, 2.55, "exp(i(kz − ωt)) travels in +z", fontsize=8.5, color=IMAGING)
    # biconvex lens with its two centres of curvature
    zv1, zv2, h, R1, R2 = 3.0, 3.9, 1.3, 2.2, -2.2
    yy = np.linspace(-h, h, 61)
    s1 = zv1 + R1 - np.sqrt(R1**2 - yy**2)
    s2 = zv2 + R2 + np.sqrt(R2**2 - yy**2)
    ax.add_patch(mpatches.Polygon(np.r_[np.c_[s1, yy], np.c_[s2[::-1], yy[::-1]]], closed=True,
                                  facecolor=GLASS, edgecolor=EDGE, lw=1.1, zorder=3))
    for zv, R, name, yl in ((zv1, R1, "R₁ > 0", -0.45), (zv2, R2, "R₂ < 0", -0.95)):
        c = zv + R
        ax.plot(c, 0, "+", color="0.2", ms=8, mew=1.2, zorder=5)
        arrow(ax, zv, yl, c, yl, color="0.3", lw=0.9)
        label(ax, (zv + c)/2, yl - 0.18, name, fontsize=8.5, va="top")
    label(ax, zv1 + R1, 0.2, "C₁", fontsize=8, va="bottom")
    label(ax, zv2 + R2, 0.2, "C₂", fontsize=8, va="bottom")
    label(ax, 3.45, 1.75, "R > 0: centre of\ncurvature in +z", fontsize=8.5)
    # thickness
    arrow(ax, zv1, -1.55, zv2, -1.55, style="<->", color="0.3", lw=0.9)
    label(ax, 3.45, -1.75, "d > 0", fontsize=8.5, va="top")
    # a ray with positive slope behind the lens
    zr0, zr1 = 6.0, 8.2
    ax.plot([zr0, zr1], [-0.3, 0.7], color=IMAGING, lw=1.4, zorder=4)
    ax.plot([zr0, zr0 + 1.2], [-0.3, -0.3], color="0.5", lw=0.7, ls=":")
    a = np.arctan2(1.0, zr1 - zr0)
    arc = np.linspace(0, a, 20)
    ax.plot(zr0 + 0.9*np.cos(arc), -0.3 + 0.9*np.sin(arc), color=IMAGING, lw=0.8)
    label(ax, 7.4, 1.25, "u = dy/dz > 0\n(ABCD: reduced angle n·u)", fontsize=8, color=IMAGING)
    # concave mirror at the end: two conventions
    zm, Rm, hm = 12.2, -2.6, 1.3
    ym = np.linspace(-hm, hm, 61)
    sm = zm + Rm + np.sqrt(Rm**2 - ym**2)
    ax.plot(sm, ym, color="0.2", lw=2.4, zorder=4)
    for yh in np.linspace(-hm, hm, 9):
        zs = zm + Rm + np.sqrt(Rm**2 - yh**2)
        ax.plot([zs, zs + 0.15], [yh, yh + 0.1], color="0.2", lw=0.7)
    for yb in (-0.8, 0.8):
        zs = zm + Rm + np.sqrt(Rm**2 - yb**2)
        ax.plot([9.6, zs], [yb, yb], color=LASER, lw=1.0)
        ax.plot([zs, zm + Rm/2], [yb, 0], color=LASER, lw=1.0, ls="--")
    ax.plot(zm + Rm, 0, "+", color="0.2", ms=8, mew=1.2, zorder=5)
    label(ax, zm + Rm, -0.2, "C", fontsize=8, va="top")
    label(ax, 11.4, 2.0, "concave mirror:\nraytrace R < 0 (real geometry,\nthicknesses behind it < 0)\n"
          "abcd R > 0 (unfolded, f = R/2)", fontsize=8)
    _finish(ax, (-3.2, 13.5), (-2.4, 2.9), title)


def diffraction_geometry(ax, title=None):
    """Geometry of the Rayleigh-Sommerfeld diffraction integral (notebook
    000, foundations and conventions): a plane wave on an aperture in the plane z = 0, secondary wavelets
    exp(ikr)/r from its points, the distance r and the angle theta from a
    point Q of the aperture to the observation point P.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    a = 1.0
    # screen with an opening
    for y_a, y_b in ((a, 2.0), (-2.0, -a)):
        ax.add_patch(_patches().Rectangle((-0.06, y_a), 0.12, y_b - y_a, facecolor=METAL,
                                          edgecolor="none", zorder=3))
    # incident plane wave
    for z in (-2.2, -1.7, -1.2, -0.7):
        ax.plot([z, z], [-1.6, 1.6], color=ILLUMINATION, lw=1.0)
    arrow(ax, -2.4, 1.85, -1.3, 1.85, color="#8a6300", lw=1.2)
    label(ax, -1.85, 2.1, "U₀ exp(ikz)", fontsize=9, color="#8a6300")
    # wavelets
    for yq in np.linspace(-0.8, 0.8, 5):
        for rr in (0.35, 0.7, 1.05):
            th = np.linspace(-np.pi/2, np.pi/2, 60)
            ax.plot(rr*np.cos(th), yq + rr*np.sin(th), color=IMAGING, lw=0.6, alpha=0.45)
    # Q, P, r, theta
    Q, P = np.array([0.0, -0.45]), np.array([5.2, 1.4])
    ax.plot(*Q, "o", color="0.1", ms=4, zorder=6)
    ax.plot(*P, "o", color=LASER, ms=6, zorder=6)
    arrow(ax, Q[0], Q[1], P[0], P[1], color="0.2", lw=1.1)
    label(ax, Q[0] - 0.15, Q[1] - 0.05, "Q = (x′, y′, 0)", fontsize=9, ha="right")
    label(ax, P[0] + 0.15, P[1] + 0.05, "P = (x, y, z)", fontsize=9, ha="left", color=LASER)
    label(ax, 2.5, 0.8, "r", fontsize=11, style="italic")
    ax.plot([Q[0], Q[0] + 2.0], [Q[1], Q[1]], color="0.5", lw=0.8, ls=":")
    th = np.arctan2(P[1] - Q[1], P[0] - Q[0])
    arc = np.linspace(0, th, 20)
    ax.plot(Q[0] + 1.4*np.cos(arc), Q[1] + 1.4*np.sin(arc), color="0.3", lw=0.8)
    label(ax, Q[0] + 1.65, Q[1] + 0.2, "θ", fontsize=10)
    label(ax, 0.0, -2.25, "aperture, z = 0", fontsize=9, va="top")
    ax.plot([-2.6, 6.4], [0, 0], color="0.6", lw=0.7, ls="-.", zorder=1)
    label(ax, 6.4, -0.15, "z", fontsize=10, ha="right", va="top")
    label(ax, 3.1, -1.25, "U(P) = (1/iλ) ∫ U(Q) cos θ exp(ikr)/r dA\n"
          "(Rayleigh-Sommerfeld I, kr ≫ 1)", fontsize=9)
    label(ax, 3.1, -1.95, "Green's function of (∇² + k²): exp(ikr)/(4πr)", fontsize=8.5, color="0.35")
    _finish(ax, (-2.8, 6.6), (-2.5, 2.4), title)


def eikonal_wavefronts(ax, n2=1.5, title=None):
    """Rays and wavefronts of a point source in front of a glass block
    (notebook 000, foundations and conventions): the wavefronts are the surfaces of constant optical path
    S, computed along the refracted rays, and the rays are their normals
    (grad S = n s). In the glass the wavefronts are closer by 1/n, and they
    are no longer spheres: the virtual source of the refracted rays is
    smeared out (spherical aberration of a plane surface).

    Parameters
    ----------
    ax : matplotlib Axes
    n2 : number, optional
        Index of the block.
    title : str, optional
    """

    zs, zi, z_end, h = 0.0, 2.0, 6.0, 1.7
    ax.add_patch(_patches().Rectangle((zi, -h - 0.15), z_end - zi, 2*h + 0.3, facecolor=GLASS,
                                      edgecolor=EDGE, lw=1.0, zorder=1))
    point_source(ax, zs, 0.0, color=ILLUMINATION, size=50)
    angles = np.deg2rad(np.linspace(-38, 38, 13))
    rays = []
    for a in angles:
        y_i = (zi - zs)*np.tan(a)
        a2 = np.arcsin(np.sin(a)/n2)
        y_e = y_i + (z_end - zi)*np.tan(a2)
        rays.append((a, y_i, a2, y_e))
        ax.plot([zs, zi, z_end], [0, y_i, y_e], color=IMAGING, lw=0.8, alpha=0.8, zorder=2)
    # wavefronts: points of equal optical path S along the rays
    step = 0.45
    for S in np.arange(step, 8.0, step):
        pts = []
        for a, y_i, a2, y_e in rays:
            L1 = (zi - zs)/np.cos(a)
            if S <= L1:
                pts.append((zs + S*np.cos(a), S*np.sin(a)))
            else:
                s2 = (S - L1)/n2
                if zi + s2*np.cos(a2) > z_end:
                    pts = None
                    break
                pts.append((zi + s2*np.cos(a2), y_i + s2*np.sin(a2)))
        if pts is None:
            continue
        pts = np.array(pts)
        th = np.linspace(angles[0], angles[-1], 60)
        L1 = (zi - zs)/np.cos(th)
        if S <= (zi - zs):          # whole wavefront still in air: a circle arc
            ax.plot(zs + S*np.cos(th), S*np.sin(th), color="0.25", lw=1.0, zorder=3)
        else:
            ax.plot(pts[:, 0], pts[:, 1], color="0.25", lw=1.0, zorder=3)
    label(ax, 1.0, 1.85, "S = const", fontsize=9)
    label(ax, 4.0, 1.95, "n = %.1f: wavefronts closer by 1/n" % n2, fontsize=9, va="bottom")
    label(ax, 4.0, -1.95, "rays ⊥ wavefronts:  ∇S = n ŝ,  |∇S| = n", fontsize=9, va="top")
    _finish(ax, (-0.5, 6.3), (-2.6, 2.5), title)


# ---------------------------------------------------------------------------
# illumination optics: étendue and nonimaging concentrators (notebooks 602 (étendue) and 603 (nonimaging concentrators))

SOURCE_COLORS = ("#3b4cc0", "0.45", "#b40426")   # bottom, centre and top of a source
ABSORBER = "0.12"


def _clip_x(poly, lo, hi):
    """Clip a polygon (N, 2) to lo <= x <= hi (Sutherland-Hodgman)."""

    def clip(pts, keep, x0):
        out = []
        for i in range(len(pts)):
            p, q = pts[i - 1], pts[i]
            cut = p + (x0 - p[0])/(q[0] - p[0])*(q - p) if q[0] != p[0] else q
            if keep(q):
                if not keep(p):
                    out.append(cut)
                out.append(q)
            elif keep(p):
                out.append(cut)
        return out

    pts = [np.asarray(p, float) for p in poly]
    pts = clip(pts, lambda p: p[0] >= lo, lo)
    if pts:
        pts = clip(pts, lambda p: p[0] <= hi, hi)
    return np.array(pts).reshape(-1, 2)


def _mirror_trace(p, d, walls, z_min, z_max, max_bounces=60):
    """Trace a ray in the (z, y) plane from p along d, reflected at the
    polyline mirrors walls, until it crosses z_min or z_max.

    Returns the vertices (M, 2) and the number of reflections.
    """

    p = np.asarray(p, float)
    d = np.asarray(d, float)/np.hypot(*d)
    segs = np.concatenate([np.stack([w[:-1], w[1:]], axis=1) for w in walls])
    A, E = segs[:, 0], segs[:, 1] - segs[:, 0]
    pts = [p]
    for k in range(max_bounces + 1):
        den = d[0]*E[:, 1] - d[1]*E[:, 0]
        AP = A - p
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (AP[:, 0]*E[:, 1] - AP[:, 1]*E[:, 0])/den
            s = (AP[:, 0]*d[1] - AP[:, 1]*d[0])/den
        ok = (np.abs(den) > 1e-14) & (t > 1e-7) & (s >= 0) & (s <= 1)
        if d[0] > 0:
            t_end = (z_max - p[0])/d[0]
        elif d[0] < 0:
            t_end = (z_min - p[0])/d[0]
        else:
            t_end = 1e3
        if not ok.any() or t[ok].min() >= t_end*(1 - 5e-3) or k == max_bounces:
            pts.append(p + t_end*d)
            break
        i = np.flatnonzero(ok)[np.argmin(t[ok])]
        p = p + t[i]*d
        nrm = np.array([-E[i, 1], E[i, 0]])/np.hypot(*E[i])
        d = d - 2*(d @ nrm)*nrm
        pts.append(p)
    return np.array(pts), k


def _cpc_wall(theta, a_exit, n=300, phi=None):
    """Upper wall of a 2D CPC with the entrance at z = 0 and the exit at z = L.

    The wall is a parabola with its focus on the lower exit rim and its axis
    tilted by theta, r = 2f/(1 - cos(phi)) with f = (1 + sin(theta)) a_exit,
    from phi = 2 theta (entrance) to theta + pi/2 (exit); other phi continue
    the parabola. Returns z, y, the entrance half width a and the length L.
    """

    f = a_exit*(1 + np.sin(theta))
    a = a_exit/np.sin(theta)
    L = (a + a_exit)/np.tan(theta)
    if phi is None:
        phi = np.linspace(2*theta, theta + np.pi/2, n)
    r = 2*f/(1 - np.cos(phi))
    return L - r*np.cos(phi - theta), r*np.sin(phi - theta) - a_exit, a, L


def _hyperbolic_lens(a, f, n=1.5, edge=0.04):
    """Plano-convex lens, flat front at z = 0, hyperbolic back (K = -n^2).

    Returns the sag function, its derivative and the back vertex z_v; the
    axial focus is at z_v + f.
    """

    c, K = -1/((n - 1)*f), -n**2

    def sag(y):
        return c*y**2/(1 + np.sqrt(1 - (1 + K)*c**2*y**2))

    def dsag(y):
        return c*y/np.sqrt(1 - (1 + K)*c**2*y**2)

    return sag, dsag, edge - sag(a)


def _lens_ray(y0, angle, a, f, n=1.5, z_start=-1.0):
    """A meridional ray through the hyperbolic lens of _hyperbolic_lens():
    it meets the flat front at the height y0 with the angle (radians) to the
    axis. Returns the vertices (start, front, back) and the exit direction."""

    sag, dsag, z_v = _hyperbolic_lens(a, f, n)
    sb = np.sin(angle)/n
    d = np.array([np.sqrt(1 - sb**2), sb])
    lo, hi = 0.0, 4*(z_v + a)
    for _ in range(80):
        t = 0.5*(lo + hi)
        if t*d[0] - z_v - sag(y0 + t*d[1]) < 0:
            lo = t
        else:
            hi = t
    q = np.array([0.0, y0]) + lo*d
    N = np.array([1.0, -dsag(q[1])])
    N /= np.hypot(*N)
    ci = d @ N
    st2 = n**2*(1 - ci**2)
    e = n*d + (np.sqrt(max(1 - st2, 0.0)) - n*ci)*N
    p0 = np.array([z_start, y0 + z_start*np.tan(angle)])
    return np.array([p0, [0.0, y0], q]), e/np.hypot(*e)


def _draw_hyperbolic_lens(ax, a, f, n=1.5, z=0.0, y=0.0, text=None, fontsize=9):
    sag, _, z_v = _hyperbolic_lens(a, f, n)
    yy = np.linspace(-a, a, 81)
    pts = np.r_[np.c_[np.zeros(2), [-a, a]], np.c_[z_v + sag(yy[::-1]), yy[::-1]]]
    ax.add_patch(_patches().Polygon(pts + [z, y], closed=True, facecolor=GLASS,
                                    edgecolor=EDGE, lw=1, zorder=3))
    if text:
        label(ax, z + z_v/2, y - a - 0.12, text, va="top", fontsize=fontsize)
    return z_v


def _phase_axes(ax, z0, y0, ex, ey, xlabel="x", ylabel="p"):
    arrow(ax, z0 - ex, y0, z0 + ex, y0, color="0.45", lw=0.8)
    arrow(ax, z0, y0 - ey, z0, y0 + ey, color="0.45", lw=0.8)
    label(ax, z0 + ex + 0.06, y0, xlabel, ha="left", fontsize=8, color="0.3")
    label(ax, z0, y0 + ey + 0.04, ylabel, va="bottom", fontsize=8, color="0.3")


def _phase_poly(ax, z0, y0, sx, sy, xp, color, filled=True, zorder=4):
    pts = np.c_[z0 + sx*xp[:, 0], y0 + sy*xp[:, 1]]
    if filled:
        ax.add_patch(_patches().Polygon(pts, closed=True, facecolor=color, edgecolor=color,
                                        alpha=0.55, lw=0.6, zorder=zorder))
    else:
        ax.add_patch(_patches().Polygon(pts, closed=True, facecolor="none", edgecolor="0.4",
                                        ls="--", lw=0.8, zorder=zorder))


def phase_space_portraits(ax, title=None):
    """Sketch of the three systems of notebook 602 (étendue), section 1, and what they
    do to the phase space of a strip source.

    A strip source (width w, every point emitting into abs(p) <= NA, the
    colours mark its bottom, centre and top) followed by free space, by a
    singlet observed in its back focal plane, and by a glass rod. Next to
    each the phase space (x, p) at the end, over the source rectangle
    (dashed): free space shears it, the lens turns it by 90 degrees, the rod
    cuts the sheared strip into pieces and folds them back into its width.
    Paraxial and not to scale.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    h, na, n_rod = 0.5, 0.3, 1.5
    t_air, t_rod = np.tan(np.arcsin(na)), np.tan(np.arcsin(na/n_rod))
    D, F, L_rod = 2.5, 3.2, 6.4
    rows = [(0.0, "free space"), (-3.5, "singlet, observed in its back focal plane"),
            (-6.8, "glass rod (n = 1.5), as wide as the source")]
    z_ps, sx, sy = 8.4, 0.62, 2.0
    pp = np.linspace(-na, na, 41)
    src = np.array([[-h, -na], [h, -na], [h, na], [-h, na]])
    for k, (y0, name) in enumerate(rows):
        ax.plot([0, 0], [y0 - h, y0 + h], color=ILLUMINATION, lw=5, solid_capstyle="butt",
                zorder=4)
        label(ax, -0.3, y0 + 1.55, name, ha="left", fontsize=9)
        ys = (-h, 0.0, h)
        if k == 0:
            for y_s, col in zip(ys, SOURCE_COLORS):
                for u in np.linspace(-t_air, t_air, 5):
                    ax.plot([0, D], [y0 + y_s, y0 + y_s + D*u], color=col, lw=0.9, zorder=2)
            plane(ax, D, 1.4, color="0.5")
            ax.plot([D, D], [y0 - 1.4, y0 + 1.4], color="0.55", ls=":", lw=1)
            shape = np.r_[np.c_[-h + D*pp/np.sqrt(1 - pp**2), pp],
                          np.c_[h + D*pp[::-1]/np.sqrt(1 - pp[::-1]**2), pp[::-1]]]
            shapes = [shape]
        elif k == 1:
            lens(ax, F, 1.3, thickness=0.3)
            ax.patches[-1].set_xy(ax.patches[-1].get_xy() + [0, y0])
            for y_s, col in zip(ys, SOURCE_COLORS):
                for u in np.linspace(-t_air, t_air, 5):
                    zz, yy = paraxial_ray([(F, F)], 0.0, y_s, u, 2*F)
                    ax.plot(zz, y0 + yy, color=col, lw=0.9, zorder=2)
            ax.plot([2*F]*2, [y0 - 1.4, y0 + 1.4], color="0.55", ls=":", lw=1)
            label(ax, 2*F, y0 - 1.5, "back focal plane", va="top", fontsize=8, color="0.4")
            shapes = [np.array([[-F*na, -h/F], [F*na, -h/F], [F*na, h/F], [-F*na, h/F]])]
        else:
            ax.add_patch(mpatches.Rectangle((0, y0 - h), L_rod, 2*h, facecolor=GLASS,
                                            edgecolor=EDGE, lw=1, zorder=1))
            zz = np.linspace(0, L_rod, 300)
            for y_s, col in zip(ys, SOURCE_COLORS):
                for u in np.linspace(-t_rod, t_rod, 5):
                    ax.plot(zz, y0 + _fold(0.999*y_s + u*zz, h), color=col, lw=0.9, zorder=2)
            unf = np.r_[np.c_[-h + L_rod*np.tan(np.arcsin(pp/n_rod)), pp],
                        np.c_[h + L_rod*np.tan(np.arcsin(pp[::-1]/n_rod)), pp[::-1]]]
            shapes = []
            for m in range(-6, 7):
                piece = _clip_x(unf, (2*m - 1)*h, (2*m + 1)*h)
                if len(piece) > 2:
                    sgn = (-1)**m
                    shapes.append((np.c_[sgn*(piece[:, 0] - 2*m*h), sgn*piece[:, 1]],
                                   "#7aa6c8" if m % 2 == 0 else "#c9a64a"))
        _phase_axes(ax, z_ps, y0, 1.25, 0.8)
        _phase_poly(ax, z_ps, y0, sx, sy, src, None, filled=False)
        for s in shapes:
            s, col = s if isinstance(s, tuple) else (s, "#7aa6c8")
            _phase_poly(ax, z_ps, y0, sx, sy, s, col)
    label(ax, z_ps, rows[0][0] + 1.55, "phase space at the end\n(dashed: the source)",
          fontsize=8, va="bottom", color="0.3")
    label(ax, z_ps, rows[0][0] - 1.0, "sheared", fontsize=8, va="top", color="0.3")
    label(ax, z_ps, rows[1][0] - 1.0, "turned by 90°", fontsize=8, va="top", color="0.3")
    label(ax, z_ps, rows[2][0] - 1.0, "cut and folded\n(brown: pieces flipped)", fontsize=8,
          va="top", color="0.3")
    label(ax, -0.15, rows[2][0] - 0.75, "source: width w, |p| ≤ NA", ha="left", va="top",
          fontsize=8, color="0.3")
    _finish(ax, (-0.5, z_ps + 1.6), (rows[2][0] - 1.7, 2.4), title)


def liouville_lens(ax, text="reduction lens (Caldwell's KrF lens, 4×)", title=None):
    """Sketch of Liouville's theorem in a reducing lens (notebook 602, étendue, section 2).

    Three points of an object field of radius h each emit into a cone of
    numerical aperture NA; the lens images the field 4x reduced, and the
    image cones have 4x the NA, so h NA = h' NA' and the étendue
    pi^2 (h NA)^2 is the same on both sides.

    Parameters
    ----------
    ax : matplotlib Axes
    text : str, optional
        Label of the lens.
    title : str, optional
    """

    mpatches = _patches()
    h, m = 1.6, 0.25
    u = np.arcsin(0.16)
    up = np.arcsin(0.16/m)
    z_obj, z1, z2, z_img = 0.0, 2.4, 5.4, 7.6
    ax.plot([z_obj]*2, [-h, h], color="0.3", lw=1.5, zorder=4)
    ax.plot([z_img]*2, [-m*h, m*h], color="0.3", lw=1.5, zorder=4)
    for y, col in zip((-h, 0.0, h), SOURCE_COLORS):
        L1 = 1.7
        band(ax, [z_obj, z_obj + L1], [y, y + L1*np.tan(u)], [z_obj, z_obj + L1],
             [y, y - L1*np.tan(u)], color=col, alpha=0.25)
        L2 = 1.25
        yi = -m*y
        band(ax, [z_img - L2, z_img], [yi + L2*np.tan(up), yi], [z_img - L2, z_img],
             [yi - L2*np.tan(up), yi], color=col, alpha=0.25)
        ax.plot(z_obj, y, "o", color=col, ms=4, zorder=5)
        ax.plot(z_img, yi, "o", color=col, ms=4, zorder=5)
    zs = np.linspace(z1 + 0.25, z2 - 0.25, 6)
    hs = np.interp(zs, [z1, z2], [1.7, 1.0])
    for z_, h_ in zip(zs, hs):
        lens(ax, z_, h_, thickness=0.28)
    ax.add_patch(mpatches.FancyBboxPatch((z1, -1.9), z2 - z1, 3.8, boxstyle="round,pad=0.02",
                                         facecolor="none", edgecolor="0.6", ls="--", lw=0.8))
    label(ax, (z1 + z2)/2, -2.0, text, va="top", fontsize=8)
    label(ax, z_obj, -h - 0.15, "object field\nradius h, NA", va="top", fontsize=8)
    label(ax, z_img, -m*h - 0.9, "image: h′ = h/4,\nNA′ = 4 NA", va="top", fontsize=8)
    label(ax, (z_obj + z_img)/2, 2.25, "h NA = h′ NA′: the étendue π²(h NA)² is the same on "
          "both sides", fontsize=9, va="bottom")
    label(ax, (z_obj + z_img)/2, -2.75, "conserved ray by ray: the 4D phase space volume "
          "(det J = 1) and the skew invariant n(xM − yL)", fontsize=8, va="top", color="0.3")
    _finish(ax, (-0.8, z_img + 0.8), (-3.2, 2.7), title)


def burning_glass(ax, lens="hyperbolic", title=None):
    """Sketch of a lens as a burning glass (notebook 602, étendue, sections 3 and 4).

    lens="ideal": the paraxial ideal lens of lens design programs sends
    every parallel bundle to the point where its chief ray meets the focal
    plane, x' = f tan(theta); the map from the lens to the focal plane
    compresses phase space by det J = cos^4 theta'.

    lens="hyperbolic": sunlight (the cone of the solar disk, half angle
    alpha, exaggerated) through a plano-convex lens with a hyperbolic back
    at f/0.5. The axial bundle meets in a perfect focus; the bundle from the
    edge of the Sun is smeared by coma because the lens does not obey the
    sine condition. A round absorber sits in the focal plane on the image of
    the Sun (radius f alpha); the converging cone has the NA' of the
    marginal ray. The rays are traced exactly through the hyperbola.

    Parameters
    ----------
    ax : matplotlib Axes
    lens : {"hyperbolic", "ideal"}, optional
    title : str, optional
    """

    if lens == "ideal":
        f, hl, th = 2.4, 1.5, np.radians(16)
        ax.plot([0, 0], [-hl, hl], color=EDGE, lw=1.5, zorder=4)
        for s in (1, -1):
            arrow(ax, 0, s*(hl - 0.2), 0, s*hl, color=EDGE, lw=1.5)
        for ang, col in ((0.0, ILLUMINATION), (th, "#b40426")):
            yf = f*np.tan(ang)
            for y in np.linspace(-0.92*hl, 0.92*hl, 7):
                ax.plot([-1.4, 0, f], [y - 1.4*np.tan(ang), y, yf], color=col, lw=0.9,
                        zorder=2)
        ax.plot([f, f], [-hl, hl + 0.2], color="0.55", ls=":", lw=1)
        label(ax, f + 0.08, f*np.tan(th), "x′ = f tan θ", ha="left", fontsize=9)
        ax.plot([0, f], [0, 0], color="0.5", lw=0.6, ls="-.")
        aa = np.linspace(0, th, 20)
        z_a, y_a = -1.4, -1.4*np.tan(th)
        ax.plot(z_a + 0.8*np.cos(aa), y_a + 0.8*np.sin(aa), color="0.3", lw=0.8)
        ax.plot([z_a, z_a + 1.0], [y_a, y_a], color="0.3", lw=0.6)
        label(ax, z_a + 0.95, y_a + 0.12, "θ", fontsize=9, ha="left")
        label(ax, 0, -hl - 0.12, "ideal (paraxial) lens", va="top", fontsize=8)
        label(ax, f, -hl - 0.12, "focal plane", va="top", fontsize=8, color="0.4")
        label(ax, f/2, hl + 0.55, "every bundle to a perfect point, but\n"
              "det J = cos⁴θ′ < 1: phase space compressed", fontsize=8, va="bottom",
              color="0.3")
        _finish(ax, (-1.6, f + 1.3), (-hl - 0.5, hl + 1.3), title)
        return

    a, f, n = 1.0, 1.0, 1.5
    alpha = np.radians(2.5)
    z_v = _draw_hyperbolic_lens(ax, a, f, n, text="hyperbolic lens, f/0.5")
    z_f = z_v + f
    for ang, col in ((0.0, ILLUMINATION), (alpha, "#b40426")):
        for y0 in np.linspace(-0.95*a, 0.95*a, 9):
            V, e = _lens_ray(y0, -ang, a, f, n, z_start=-1.6)
            t = (z_f + 0.35 - V[-1, 0])/e[0]
            V = np.r_[V, [V[-1] + t*e]]
            ax.plot(V[:, 0], V[:, 1], color=col, lw=0.8, zorder=2)
    _sun(ax, -2.1, 0.0, r=0.22)
    ax.plot([z_f, z_f], [-0.65, 0.65], color="0.55", ls=":", lw=1)
    r_sun = f*alpha
    ax.plot([z_f, z_f], [-r_sun, r_sun], color=ABSORBER, lw=4, solid_capstyle="butt",
            zorder=5)
    label(ax, z_f + 0.1, -0.35, "absorber on the\nimage of the Sun,\nradius f α", ha="left",
          va="top", fontsize=8)
    V, e = _lens_ray(0.999*a, 0.0, a, f, n)
    na = abs(e[1])
    label(ax, z_f + 0.1, 0.32, "NA′ = {:.2f}".format(na), ha="left", fontsize=8)
    label(ax, -1.0, 1.15, "sunlight: cone of half\nangle α (exaggerated)", fontsize=8,
          va="bottom")
    label(ax, z_f - 0.2, 0.75, "edge of the Sun:\ncoma", fontsize=8, va="bottom",
          color="#b40426")
    _finish(ax, (-2.5, z_f + 1.1), (-1.35, 1.6), title)


def etendue_diffuser(ax, title=None):
    """Sketch of a diffuser in a Gaussian beam (notebook 602, étendue, section 5).

    Two cases: the diffuser at the waist, and further on where the beam is
    wider. A diffuser adds the rms spread sigma_d to the direction sines;
    the phase space ellipse (right; dashed: before the diffuser) grows in p
    by the same amount in both cases, but its area, the étendue
    4 pi sqrt(det Sigma), grows with the beam width at the diffuser.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    sx, sp, sd = 0.45, 0.08, 0.08
    z_end, z_ps = 6.0, 8.2
    y_2 = -4.2
    for y0, z_d, name in ((0.0, 0.0, r"Gaussian beam (waist $\sigma_x$, spread $\sigma_p$), "
                                     "diffuser at the waist"),
                          (y_2, 4.6, "diffuser further on, where the beam is wider")):
        zz = np.linspace(-0.6, z_end, 200)
        Sxx = sx**2 + sp**2*zz**2
        S0 = np.array([[sx**2 + sp**2*z_d**2, sp**2*z_d], [sp**2*z_d, sp**2]])
        S1 = S0 + np.diag([0.0, sd**2])
        dz = zz - z_d
        Sxx1 = S1[0, 0] + 2*S1[0, 1]*dz + S1[1, 1]*dz**2
        w = 2*np.sqrt(np.where(zz < z_d, Sxx, Sxx1))
        band(ax, zz, y0 + w, zz, y0 - w, color=ILLUMINATION, alpha=0.25)
        wd = 2*np.sqrt(S0[0, 0])
        ax.add_patch(_patches().Rectangle((z_d - 0.05, y0 - 1.25*wd), 0.1, 2.5*wd,
                                          facecolor="0.85", edgecolor="0.4", lw=0.8,
                                          hatch="....", zorder=4))
        for yy in np.linspace(-wd, wd, 5):
            slope = S0[0, 1]/S0[0, 0]*yy
            for ang in np.linspace(-2*sd, 2*sd, 5):
                ax.plot([z_d, z_d + 0.9], [y0 + yy, y0 + yy + 0.9*(slope + ang)],
                        color="#b40426", lw=0.6, alpha=0.8, zorder=3)
        label(ax, -0.6, y0 + 1.75, name, ha="left", fontsize=9)
        label(ax, z_d, y0 - 1.25*wd - 0.1, "diffuser", va="top", fontsize=8)
        _phase_axes(ax, z_ps, y0, 1.25, 1.25)
        t = np.linspace(0, 2*np.pi, 100)
        for S, filled in ((S0, False), (S1, True)):
            Lc = np.linalg.cholesky(S)
            xp = 2*(Lc @ np.array([np.cos(t), np.sin(t)])).T
            _phase_poly(ax, z_ps, y0, 1.0, 4.0, xp, "#7aa6c8", filled=filled)
    label(ax, z_ps, 1.45, "phase space behind\nthe diffuser", fontsize=8, va="bottom",
          color="0.3")
    label(ax, z_ps, y_2 - 1.45, r"$G = 4\pi\sqrt{\det\Sigma}$ grows by" "\n"
          r"$\sigma_d^2\,\sigma_x^2$ at the diffuser", va="top", fontsize=8, color="0.3")
    _finish(ax, (-0.8, z_ps + 1.6), (y_2 - 2.3, 2.4), title)


def light_pipe_images(ax, title=None):
    """Sketch of a light pipe and its mirror images (notebook 602, étendue, section 6).

    A lens focuses a small spot on the entrance of a glass rod. Inside, the
    rays are reflected at the walls (solid); unfolded (dashed), they run
    straight through mirror copies of the rod and come from virtual images
    of the spot, spaced by the rod width. The exit face is filled evenly,
    but the directions there form a comb, one per virtual source, which a
    lens behind the rod turns into a grid of spots in its pupil.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    h, L, n_rod = 0.4, 8.0, 1.5
    t_in = np.tan(np.arcsin(0.3/n_rod))
    z_l = -1.4
    lens(ax, z_l, 0.75, text="lens", text_y=-0.95, fontsize=8)
    for u in np.linspace(-0.4, 0.4, 7):
        ax.plot([z_l - 0.8, z_l, 0], [-u*z_l, -u*z_l, 0.0], color=ILLUMINATION, lw=0.8,
                zorder=2)
    for m in range(-2, 3):
        y0 = 2*m*h
        if m:
            ax.add_patch(mpatches.Rectangle((0, y0 - h), L, 2*h, facecolor="none",
                                            edgecolor="0.6", ls="--", lw=0.7, zorder=1))
            ax.plot(0, y0, "o", mfc="white", mec="#b40426", ms=5, zorder=5)
    ax.add_patch(mpatches.Rectangle((0, -h), L, 2*h, facecolor=GLASS, edgecolor=EDGE, lw=1,
                                    zorder=1))
    ax.plot(0, 0, "o", color="#b40426", ms=5, zorder=5)
    zz = np.linspace(0, L, 400)
    for u in np.linspace(-t_in, t_in, 7):
        ax.plot(zz, _fold(u*zz, h), color=ILLUMINATION, lw=1.0, zorder=3)
        ax.plot(zz, u*zz, color="0.5", lw=0.6, ls="--", zorder=2)
    label(ax, -0.15, 4*h + 0.25, "virtual images of the spot", fontsize=8, ha="right",
          va="bottom", color="#b40426")
    label(ax, L/2, -5*h - 0.1, "glass rod: reflections at the walls (solid), unfolded "
          "into mirror copies (dashed)", va="top", fontsize=8)
    label(ax, L + 0.15, 0.0, "exit evenly filled;\ndirections: a comb,\none per virtual source",
          ha="left", fontsize=8)
    label(ax, -0.2, -0.95, "spot", fontsize=8, va="top", color="#b40426")
    _finish(ax, (z_l - 1.0, L + 2.4), (-5*h - 0.6, 5*h + 0.6), title)


def _cpc_walls(theta, a_exit, z0=0.0, y0=0.0, truncation=None, n=300):
    z, y, a, L = _cpc_wall(theta, a_exit, n)
    keep = y <= (a if truncation is None else truncation) + 1e-12
    up = np.c_[z0 + z[keep], y0 + y[keep]]
    lo = np.c_[up[:, 0], 2*y0 - up[:, 1]]
    return up, lo, a, L, np.c_[z0 + z, y0 + y]


def cpc_edge_rays(ax, acceptance=20.0, ray_angle=None, n=1.0, truncation=None, title=None):
    """Sketch of a 2D compound parabolic concentrator (notebook 603, nonimaging concentrators).

    Each wall is a parabola (dashed: its continuation to the vertex) whose
    axis is tilted by the acceptance angle theta_a and whose focus lies on
    the opposite exit rim; a = a'/sin(theta_a), L = (a + a')/tan(theta_a).
    A fan of parallel rays (traced, with exact reflections at the walls) at
    the edge angle converges onto the focus; at smaller angles all rays
    reach the absorber at the exit, at larger ones they turn back.

    Parameters
    ----------
    ax : matplotlib Axes
    acceptance : number, optional
        Acceptance half angle in degrees (in air, outside the CPC).
    ray_angle : number, optional
        Angle of the ray fan in degrees, defaults to just inside the
        acceptance angle.
    n : number, optional
        Refractive index of a dielectric (solid) CPC, which refracts the
        rays at its flat entrance, reflects them by TIR and has the absorber
        in optical contact.
    truncation : number, optional
        Entrance half width of a truncated CPC (in units of the exit half
        width); the removed top of the walls is drawn dashed.
    title : str, optional
    """

    mpatches = _patches()
    th_a = np.radians(acceptance)
    th = np.arcsin(np.sin(th_a)/n)
    a1 = 1.0
    up, lo, a, L, full = _cpc_walls(th, a1, truncation=truncation, n=3000)
    z_in, a_in = up[0, 0], up[0, 1]
    if n > 1:
        ax.add_patch(mpatches.Polygon(np.r_[up, lo[::-1]], closed=True, facecolor=GLASS,
                                      edgecolor="none", zorder=0))
        ax.plot([z_in, z_in], [-a_in, a_in], color=EDGE, lw=1, zorder=3)
    if truncation is not None:
        for s in (1, -1):
            ax.plot(full[:, 0], s*full[:, 1], color="0.6", ls="--", lw=1, zorder=1)
        ax.plot([z_in]*2, [-a_in, a_in], color="0.5", ls=":", lw=1)
        label(ax, z_in, a_in + 0.2, "cut", fontsize=8, va="bottom", color="0.4")
    for w in (up, lo):
        ax.plot(w[:, 0], w[:, 1], color=EDGE if n > 1 else "0.2", lw=2.0, zorder=4)
    # continuation of the upper parabola to its vertex, and its axis
    zx, yx, _, _ = _cpc_wall(th, a1, phi=np.linspace(th + np.pi/2, np.pi, 100))
    ax.plot(zx, yx, color="0.55", ls="--", lw=0.9, zorder=1)
    f = a1*(1 + np.sin(th))
    z_vx, y_vx = L + f*np.cos(th), f*np.sin(th) - a1
    ax.plot([L, z_vx + 0.5*np.cos(th)], [-a1, y_vx + 0.5*np.sin(th)], color="0.5", lw=0.8,
            ls="-.", zorder=1)
    label(ax, z_vx + 0.6*np.cos(th), y_vx + 0.6*np.sin(th) + 0.05, "axis of the\nupper "
          "parabola", fontsize=8, ha="left", va="bottom", color="0.4")
    ax.plot([L + 0.04]*2, [-a1, a1], color=ABSORBER, lw=5, solid_capstyle="butt", zorder=5)
    for s, txt in ((-1, "F₁"), (1, "F₂")):
        ax.plot(L, s*a1, "o", color="#2ca02c", ms=5, zorder=6)
        label(ax, L + 0.22, s*(a1 + 0.22), txt, fontsize=9, color="#2ca02c")
    # rays
    ang = 0.999*th_a if ray_angle is None else np.radians(ray_angle)
    ang_in = np.arcsin(np.sin(ang)/n)
    d = np.array([np.cos(ang_in), np.sin(ang_in)])
    z_far = z_in - 2.0
    for y_in in np.linspace(-0.97*a_in, 0.97*a_in, 9):
        V, _ = _mirror_trace([z_in, y_in], d, [up, lo], z_in - 1e-9, L)
        if V[-1, 0] <= z_in + 1e-6:
            e = V[-1] - V[-2]
            e /= np.hypot(*e)
            e = np.array([-np.sqrt(1 - (n*e[1])**2), n*e[1]]) if abs(n*e[1]) < 1 else e
            V = np.r_[V, [V[-1] + 1.8*e]]
        start = [z_far, y_in - (z_in - z_far)*np.tan(ang)]
        ax.plot(np.r_[start[0], V[:, 0]], np.r_[start[1], V[:, 1]], color=ILLUMINATION,
                lw=0.9, zorder=2)
    # dimensions
    arrow(ax, z_in - 0.35, -a_in, z_in - 0.35, a_in, style="<|-|>", color="0.3")
    label(ax, z_in - 0.5, 0.0, "2a" if truncation is None else "2aₜ", ha="right", fontsize=9)
    arrow(ax, L + 0.75, -a1, L + 0.75, a1, style="<|-|>", color="0.3")
    label(ax, L + 0.9, 0.0, "2a′", ha="left", fontsize=9)
    y_dim = -a_in - 0.45
    arrow(ax, z_in, y_dim, L, y_dim, style="<|-|>", color="0.3")
    label(ax, (z_in + L)/2, y_dim - 0.1, "L" if truncation is None else "Lₜ", va="top",
          fontsize=9)
    zr, yr = z_far + 0.3, -0.97*a_in - (z_in - z_far - 0.3)*np.tan(ang)
    aa = np.linspace(0, ang, 20)
    ax.plot(zr + 0.9*np.cos(aa), yr + 0.9*np.sin(aa), color="0.3", lw=0.8)
    ax.plot([zr, zr + 1.1], [yr, yr], color="0.3", lw=0.6)
    label(ax, zr + 1.2, yr + 0.18, "{:.0f}°".format(np.degrees(ang)), ha="left", fontsize=8)
    notes = ["absorber"]
    if n > 1:
        notes = ["absorber in optical contact"]
        label(ax, (z_in + L)/2, 0.15 + a*0.05, "n = {:g}: TIR at the walls".format(n),
              fontsize=8, color=EDGE)
    label(ax, L + 0.12, -a1 - 0.45, notes[0], ha="left", va="top", fontsize=8)
    _finish(ax, (z_far - 0.2, z_vx + 2.4), (y_dim - 0.6, a_in + 0.6), title)


def cpc_skew_ray(ax, acceptance=20.0, title=None):
    """Sketch of a skew ray in a 3D CPC, seen along the axis (notebook 603, nonimaging concentrators,
    section 3).

    The entrance (radius a) and exit (radius a') circles; a meridional ray
    runs through the axis. A skew ray entering at the radius rho with its
    azimuth at the angle psi to the radius vector carries the skew invariant
    h = rho sin(theta) sin(psi); its track (straight between the wall
    reflections, which conserve h) keeps the distance h/sin(theta) >= h from
    the axis. When h > a', the ray can never get inside the exit circle and
    turns back.

    Parameters
    ----------
    ax : matplotlib Axes
    acceptance : number, optional
        Acceptance half angle in degrees, sets a'/a.
    title : str, optional
    """

    mpatches = _patches()
    a = 1.0
    a1 = a*np.sin(np.radians(acceptance))
    ax.add_patch(mpatches.Circle((0, 0), a, facecolor="#f2f6f9", edgecolor="0.2", lw=1.5,
                                 zorder=0))
    ax.add_patch(mpatches.Circle((0, 0), a1, facecolor="0.8", edgecolor=ABSORBER, lw=1.5,
                                 zorder=1))
    hmin = 0.375*a
    ax.add_patch(mpatches.Circle((0, 0), hmin, facecolor="none", edgecolor="#b40426",
                                 ls="--", lw=0.9, zorder=2))
    # meridional ray
    p1 = 0.8*a*np.array([np.cos(np.radians(200)), np.sin(np.radians(200))])
    ax.plot([p1[0], 0.5*a1*np.cos(np.radians(20))], [p1[1], 0.5*a1*np.sin(np.radians(20))],
            color=IMAGING, lw=1.3, zorder=3)
    label(ax, p1[0] - 0.02, p1[1] - 0.07, "meridional ray, h = 0", fontsize=8, va="top",
          color=IMAGING)
    # skew ray
    rho, phi0 = 0.8*a, np.radians(70)
    d_k = np.array([0.5, 0.46, 0.43, 0.41, 0.40, 0.40, 0.41])*a
    r_k = np.array([0.85, 0.72, 0.6, 0.5, 0.45, 0.47, 0.56, 0.7])*a
    ur = np.array([np.cos(phi0), np.sin(phi0)])
    uphi = np.array([-np.sin(phi0), np.cos(phi0)])
    sin_psi = d_k[0]/rho
    psi = np.pi - np.arcsin(sin_psi)
    e = np.cos(psi)*ur + np.sin(psi)*uphi
    P = rho*ur
    b = P @ e
    t = -b + np.sqrt(b**2 - (rho**2 - r_k[0]**2))
    Q = P + t*e
    pts = [P, Q]
    ang = np.arctan2(Q[1], Q[0])
    for k in range(1, len(d_k)):
        ang = ang + np.arccos(d_k[k]/r_k[k - 1]) + np.arccos(d_k[k]/r_k[k])
        pts.append(r_k[k]*np.array([np.cos(ang), np.sin(ang)]))
    pts = np.array(pts)
    ax.plot(pts[:, 0], pts[:, 1], color=ILLUMINATION, lw=1.4, zorder=4)
    arrow(ax, *pts[-2], *(pts[-2] + 0.9*(pts[-1] - pts[-2])), color=ILLUMINATION, lw=1.4)
    ax.plot(pts[1:, 0], pts[1:, 1], "o", color=ILLUMINATION, ms=3, zorder=5)
    ax.plot(*P, "o", color="0.2", ms=4, zorder=5)
    ax.plot([0, P[0]], [0, P[1]], color="0.4", lw=0.8, ls="-.")
    label(ax, 0.5*P[0] - 0.08, 0.5*P[1], "ρ", fontsize=9, ha="right")
    aa = np.linspace(phi0, phi0 + psi, 30)
    rr = 0.12*a
    ax.plot(P[0] + rr*np.cos(aa), P[1] + rr*np.sin(aa), color="0.3", lw=0.8)
    label(ax, P[0] + 0.17*a*np.cos(phi0 + psi/2), P[1] + 0.17*a*np.sin(phi0 + psi/2), "ψ",
          fontsize=9)
    label(ax, 0, -a - 0.06, "entrance, radius a", va="top", fontsize=8)
    label(ax, 0, -a1 + 0.05, "exit, a′", va="bottom", fontsize=8)
    label(ax, 1.08*a, 0.55*a, "skew ray: h = ρ sinθ sinψ\nis conserved; its track\n"
          "keeps h/sinθ ≥ h from\nthe axis", ha="left", fontsize=8, color="#9a6b00")
    label(ax, 1.08*a, -0.45*a, "dashed: radius h.\nh > a′: the ray never\n"
          "reaches the exit and\nturns back", ha="left", fontsize=8, color="#b40426")
    _finish(ax, (-1.15*a, 2.0*a), (-1.2*a, 1.12*a), title)


def cpc_secondary(ax, title=None):
    """Sketch of a CPC secondary behind a lens (notebook 603, nonimaging concentrators, section 6).

    Sunlight (the edge of the Sun exaggerated) through the hyperbolic lens of
    notebook 602 (étendue) at f/0.5; a CPC in the focal plane with the rim angle of the
    lens as its acceptance angle collects the coma-blurred image of the Sun
    and concentrates it on a smaller absorber at its exit (magnified in the
    inset).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    a, f, n = 1.6, 1.6, 1.5
    alpha = np.radians(1.2)
    z_v = _draw_hyperbolic_lens(ax, a, f, n, text="primary: hyperbolic lens, f/0.5")
    z_f = z_v + f
    _, e = _lens_ray(0.999*a, 0.0, a, f, n)
    beta = np.arcsin(abs(e[1]))
    a_c = 3.8*f*alpha
    a_x = a_c*np.sin(beta)
    up, lo, _, L, _ = _cpc_walls(beta, a_x, n=200)
    shift = z_f - up[0, 0]
    up[:, 0] += shift
    lo[:, 0] += shift
    z_x = z_f + L

    def draw(axx, lw):
        for ang, col in ((0.0, ILLUMINATION), (alpha, "#b40426")):
            for y0 in np.linspace(-0.97*a, 0.97*a, 7):
                V, e = _lens_ray(y0, -ang, a, f, n, z_start=-2.0)
                q = V[-1] + (z_f - V[-1, 0])/e[0]*e
                if abs(q[1]) > a_c:      # spills past the entrance of the CPC
                    VV = np.r_[V, [q]]
                else:
                    W, _ = _mirror_trace(q, e, [up, lo], z_f, z_x)
                    VV = np.r_[V, W]
                axx.plot(VV[:, 0], VV[:, 1], color=col, lw=lw, zorder=2)
        for w in (up, lo):
            axx.plot(w[:, 0], w[:, 1], color="0.2", lw=2*lw + 0.4, zorder=4)
        axx.plot([z_x + 0.004]*2, [-a_x, a_x], color=ABSORBER, lw=4, solid_capstyle="butt",
                 zorder=5)

    draw(ax, 0.7)
    _sun(ax, -2.6, 0.0, r=0.25)
    label(ax, -1.3, a + 0.15, "sunlight", fontsize=8, va="bottom")
    label(ax, z_f + 0.1, -0.3, "CPC secondary in the\nfocal plane, acceptance\nangle = rim "
          "angle\nof the lens ({:.0f}°)".format(np.degrees(beta)), fontsize=8, va="top",
          ha="left")
    ins = ax.inset_axes([0.64, 0.5, 0.35, 0.48])
    draw(ins, 0.8)
    ins.set_xlim(z_f - 0.8*L, z_x + 0.6*L)
    ins.set_ylim(-1.6*a_c, 1.6*a_c)
    ins.set_aspect("equal")
    ins.set_xticks([])
    ins.set_yticks([])
    for s in ins.spines.values():
        s.set_color("0.6")
    ins.text(z_x + 0.05*L, -a_x, "absorber", fontsize=7, va="top", ha="left")
    ins.text(z_f, 1.15*a_c, "spill", fontsize=7, ha="center", color="#b40426")
    ax.indicate_inset_zoom(ins, edgecolor="0.6")
    _finish(ax, (-3.0, z_f + 3.6), (-a - 0.6, a + 0.9), title)


def koehler_critical(ax, mode="koehler", title=None):
    """Sketch of a microscope illuminator with Köhler or critical
    illumination (notebook 604, Köhler and critical illumination).

    Lamp filament, collector, field diaphragm, aperture diaphragm (in the
    front focal plane of the condenser), condenser and specimen. Rays from
    two points of the filament (paraxial, clipped by the diaphragms).
    mode="koehler": the lamp sits close to the collector, which images the
    filament into the aperture diaphragm; every point of the specimen
    receives light from the whole filament and the field is even.
    mode="critical": the lamp sits further back and the filament is imaged
    into the field diaphragm and so onto the specimen, whose irradiance
    shows the filament. The curve right of the specimen sketches the
    irradiance across the field.

    Parameters
    ----------
    ax : matplotlib Axes
    mode : {"koehler", "critical"}, optional
    title : str, optional
    """

    f_col, f_cond = 1.0, 1.0
    z_col, z_fd = 0.0, 2.3
    z_ad = z_col + 1/(1/f_col - 1/1.17)        # image of the filament for the Köhler lamp position
    z_cond = z_ad + f_cond
    z_spec = z_cond + 1/(1/f_cond - 1/(z_cond - z_fd))
    s_lamp = 1.17 if mode == "koehler" else 1/(1/f_col - 1/(z_fd - z_col))
    z_lamp = z_col - s_lamp
    r_fd, r_ad, h = 0.5, 0.55, 0.95
    lenses = [(z_col, f_col), (z_cond, f_cond)]
    z_end = z_spec + 0.35

    ax.add_patch(_patches().Rectangle((z_lamp - 0.06, -0.3), 0.12, 0.6, facecolor="none",
                                      edgecolor="0.5", lw=0.8, zorder=3))
    for y_r in np.linspace(-0.2, 0.2, 5):
        ax.plot([z_lamp - 0.04, z_lamp + 0.04], [y_r, y_r], color=ILLUMINATION, lw=2.2, zorder=4)
    label(ax, z_lamp, -0.4, "filament", va="top", fontsize=8)
    lens(ax, z_col, h, text="collector", fontsize=8)
    stop(ax, z_fd, h, openings=((0, r_fd),), width=0.05, text="field\ndiaphragm", fontsize=8)
    stop(ax, z_ad, h, openings=((0, r_ad),), width=0.05, text="aperture\ndiaphragm", fontsize=8)
    lens(ax, z_cond, h, text="condenser", fontsize=8)
    ax.plot([z_spec]*2, [-0.6, 0.6], color="#8fbf8f", lw=4, solid_capstyle="butt", zorder=3)
    label(ax, z_spec, -0.7, "specimen", va="top", fontsize=8)

    # rays from two points of the filament that pass both diaphragms and both lenses
    for y_s, col in ((0.07, SOURCE_COLORS[2]), (-0.07, SOURCE_COLORS[0])):
        passing = []
        for hc in np.linspace(-h, h, 801):
            zz, yy = paraxial_ray(lenses, z_lamp, y_s, (hc - y_s)/(z_col - z_lamp), z_end)
            if all(abs(np.interp(z_p, zz, yy)) <= r for z_p, r in
                   ((z_fd, r_fd), (z_ad, r_ad), (z_col, h), (z_cond, h))):
                passing.append((zz, yy))
        for k in np.linspace(0, len(passing) - 1, 7).round().astype(int):
            ax.plot(*passing[k], color=col, lw=0.8, alpha=0.85, zorder=2)

    # irradiance across the field, sketched next to the specimen
    m_field = 0.55                             # drawn magnified
    yy = np.linspace(-m_field, m_field, 200)
    if mode == "koehler":
        E = np.ones_like(yy)
        text = "filament imaged into the aperture diaphragm:\nevery specimen point sees the " \
               "whole filament, an even field"
    else:
        E = 0.45 + 0.55*np.cos(2*np.pi*yy/(4/3*m_field))**2
        text = "filament imaged into the field diaphragm\nand onto the specimen: its " \
               "structure shows"
    z_E = z_spec + 0.7
    ax.plot([z_E, z_E], [-m_field, m_field], color="0.6", lw=0.6)
    ax.plot(z_E + 0.45*E, yy, color="#b40426", lw=1.4)
    label(ax, z_E + 0.25, m_field + 0.08, "irradiance\nin the field", fontsize=8, va="bottom",
          color="#b40426")
    z_img = z_fd if mode == "critical" else z_ad
    label(ax, z_img, h + 0.12, "filament\nimage", fontsize=8, va="bottom", color="#9a6b00")
    label(ax, (z_lamp + z_E)/2, -1.55, text, fontsize=9, va="top")
    _finish(ax, (z_col - 1.95, z_E + 0.8), (-2.05, h + 0.6), title)


def _lens_at(ax, z, y, h, thickness=None, zorder=3):
    patch = lens(ax, z, h, thickness=thickness, zorder=zorder)
    patch.set_xy(patch.get_xy() + [0, y])
    return patch


def fly_eye_homogenizer(ax, imaging=True, tilt=0.0, title=None):
    """Sketch of a fly's eye (lenslet array) homogenizer (notebook 605, homogenizers).

    A beam with a bell-shaped profile meets an array of lenslets of pitch p
    and focal length f; with imaging=True a second array sits in the focal
    plane of the first, and a condenser of focal length F follows. Each
    channel sends its part of the beam over the whole field in the focal
    plane of the condenser, where the parts overlap into a flat top of
    width p F/f. In the imaging homogenizer the second array images the
    apertures of the first onto the field, which then stays in place when
    the input beam tilts (as long as the foci stay inside their lenslets);
    with one array the field moves by F times the tilt.

    Parameters
    ----------
    ax : matplotlib Axes
    imaging : bool, optional
        Two arrays (imaging) or one (non-imaging).
    tilt : number, optional
        Tilt of the input beam in radians (sketch scale, try 0.1).
    title : str, optional
    """

    p, n_l, f = 0.5, 5, 1.0
    z1, z2 = 0.0, f
    z_c = (z2 if imaging else z1) + 0.6
    F = 3.2
    z_fp = z_c + F
    half = n_l*p/2
    centers = (np.arange(n_l) - (n_l - 1)/2)*p
    # input profile
    yy = np.linspace(-half, half, 100)
    ax.plot(-1.6 - 0.5*np.exp(-yy**2/(2*0.5**2)), yy, color=ILLUMINATION, lw=1.4)
    label(ax, -1.85, half + 0.15, "input beam\nprofile", fontsize=8, va="bottom")
    for c in centers:
        _lens_at(ax, z1, c, p/2*0.96, thickness=0.12)
        if imaging:
            _lens_at(ax, z2, c, p/2*0.96, thickness=0.12)
    lens(ax, z_c, half + 0.5, thickness=0.25)
    ax.plot([z_fp, z_fp], [-half - 0.5, half + 0.5], color="0.55", ls=":", lw=1)
    cols = {0: SOURCE_COLORS[2], n_l//2: SOURCE_COLORS[1], n_l - 1: SOURCE_COLORS[0]}
    t0 = np.tan(tilt)
    W = p*F/(2*f)
    for k, col in cols.items():
        c = centers[k]
        for y in c + np.array([-0.45, 0.0, 0.45])*p:
            zs, ys = [-1.2, z1], [y - 1.2*t0, y]
            t = t0 - (y - c)/f
            if imaging:
                y2 = y + f*t
                zs.append(z2)
                ys.append(y2)
                t = t - (y2 - c)/f
                y_c = y2 + t*(z_c - z2)
            else:
                y_c = y + t*(z_c - z1)
            zs.append(z_c)
            ys.append(y_c)
            t = t - y_c/F
            zs.append(z_fp)
            ys.append(y_c + t*F)
            ax.plot(zs, ys, color=col, lw=0.9, alpha=0.9, zorder=2)
    # field profile
    shift = 0.0 if imaging else F*t0
    yy = np.linspace(-W - 0.3, W + 0.3, 200)
    E = (np.abs(yy - shift) <= W).astype(float)
    ax.plot(z_fp + 0.25 + 0.5*E, yy, color="#b40426", lw=1.4)
    label(ax, z_fp + 0.5, W + 0.45, "field: flat top,\nwidth p F/f", fontsize=8, va="bottom",
          color="#b40426")
    label(ax, z1 if not imaging else (z1 + z2)/2, -half - 0.12,
          "two lenslet arrays,\nf apart" if imaging else "one lenslet\narray", va="top",
          fontsize=8)
    label(ax, z_c, -half - 0.62, "condenser F", va="top", fontsize=8)
    label(ax, z_fp, -half - 0.62, "field plane", va="top", fontsize=8, color="0.4")
    if tilt:
        label(ax, -0.6, half + 0.15, "tilted input", fontsize=8, va="bottom", color="0.3")
    _finish(ax, (-2.3, z_fp + 1.6), (-half - 1.1, half + 0.9), title)


SCREEN = "0.82"


def _speckle_image(n=48, NA_ratio=0.0, M=1, polarizations=1, seed=0, grain=6.0):
    # a small speckle pattern for the sketches: M diffuser positions with an
    # illumination of NA_ratio times the observer NA, and one or two
    # independent polarizations
    from . import speckle
    rng = np.random.default_rng(seed)
    lam, dx = 1.0, 1.0
    NA = lam/grain
    I = 0.0
    for _ in range(polarizations):
        r = np.exp(2j*np.pi*rng.random((n, n)))
        for _ in range(M):
            u = speckle.diffuser_field(n, dx, NA_ratio*NA, lam, rng)
            I = I + np.abs(speckle.coherent_image(r*u, dx, NA, lam))**2
    return I


def _gray_image(ax, z, y, size, image, vmax=None, text=None, fontsize=8):
    I = image/(np.mean(image)*2.5 if vmax is None else vmax)
    ax.imshow(np.clip(I, 0, 1), extent=[z - size/2, z + size/2, y - size/2, y + size/2],
              origin="lower", cmap="gray", vmin=0, vmax=1, zorder=6, interpolation="bilinear")
    ax.add_patch(_patches().Rectangle((z - size/2, y - size/2), size, size, facecolor="none",
                                      edgecolor="0.4", lw=0.8, zorder=7))
    if text:
        label(ax, z, y - size/2 - 0.08, text, va="top", fontsize=fontsize)


def _rough_profile(z0, y_lo, y_hi, amplitude, n=60, seed=1):
    rng = np.random.default_rng(seed)
    y = np.linspace(y_lo, y_hi, n)
    return z0 + amplitude*(rng.random(n) - 0.5), y


def _rough_screen(ax, z, h, amplitude=0.07, depth=0.25, seed=1, text=None, fontsize=8):
    # a rough surface at z with its body of the given depth behind it (to the
    # left for depth > 0, to the right for depth < 0)
    zr, yr = _rough_profile(z, -h, h, amplitude, seed=seed)
    mpatches = _patches()
    pts = np.r_[np.c_[zr, yr], [[z - depth, h], [z - depth, -h]]]
    ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=SCREEN, edgecolor="0.35", lw=0.8,
                                  zorder=4))
    if text:
        label(ax, z - depth/2, -h - 0.1, text, va="top", fontsize=fontsize)
    return zr, yr


def speckle_formation(ax, title=None):
    """Sketch of how speckle forms (notebook 606, speckle reduction).

    Laser light falls on a rough surface; every point reflects it with a
    random phase 4 pi h/lambda. A lens of numerical aperture NA images the
    surface: each image point collects the light of one resolution cell,
    about lambda/NA across, and the random phasors add to a random sum, the
    grains of the speckle pattern in the image.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    h_s, z_l = 1.5, 3.2    # lens at 2f from the surface: image at 2f behind it
    z_i = 2*z_l
    _rough_screen(ax, 0.0, h_s, amplitude=0.12, depth=0.35, text="rough surface,\nheights h")
    # illumination from the laser at the upper right
    laser(ax, 1.5, 1.9, length=0.9, height=0.28, rotate=-140, text="laser", fontsize=8)
    band(ax, [1.5 - 0.1, 0.06], [1.9 + 0.08, 1.0], [1.5 + 0.08, 0.06], [1.9 - 0.1, -0.95],
         color=LASER, alpha=0.15, edges=False)
    # random phasors on the surface
    rng = np.random.default_rng(3)
    for y0 in np.linspace(-0.8, 0.8, 6):
        r = 0.16 + 0.12*rng.random()
        t = np.linspace(-0.45*np.pi, 0.45*np.pi, 30)
        ax.plot(0.06 + r*np.cos(t), y0 + r*np.sin(t), color=LASER, lw=0.8, zorder=5)
    # one resolution cell imaged onto one image point
    y0, cell = 0.45, 0.22
    lens(ax, z_l, 1.2)
    for ys in (y0 - cell/2, y0, y0 + cell/2):
        for yl in (-1.1, 0.0, 1.1):
            ax.plot([0.06, z_l, z_i], [ys, yl, -y0],
                    color=IMAGING, lw=0.6, alpha=0.7, zorder=2)
    ax.plot([0.25, 0.25], [y0 - cell/2, y0 + cell/2], color="0.15", lw=2.0, zorder=6)
    label(ax, 0.32, y0 + cell/2 + 0.12, "one resolution\ncell, about λ/NA", ha="left",
          va="bottom", fontsize=8)
    # numerical aperture of the imaging lens
    ax.plot([0.06, z_l], [0.0, 1.2], color="0.4", ls="--", lw=0.8)
    ax.plot([0.06, z_l], [0.0, 0.0], color="0.4", ls=":", lw=0.8)
    label(ax, 2.0, 0.42, "NA", fontsize=9, color="0.3")
    label(ax, z_l, -1.35, "imaging lens", va="top", fontsize=8)
    # the speckle image
    _gray_image(ax, z_i + 0.75, 0.0, 1.5, _speckle_image(seed=5), text="image: speckle,\ngrain ≈ λ/NA")
    ax.plot([z_i, z_i], [-1.2, 1.2], color="0.55", ls=":", lw=1)
    label(ax, z_i - 0.05, 1.32, "image\nplane", fontsize=8, color="0.4", va="bottom")
    label(ax, 3.6, -2.35, "the phasors exp(4πih/λ) of one cell add to a random sum",
          fontsize=8, color="0.3")
    _finish(ax, (-0.8, z_i + 1.7), (-2.6, 2.8), title)


def speckle_diversity(ax, method="angle", title=None):
    """Sketches of the three ways to make uncorrelated speckle patterns
    (notebook 606, speckle reduction).

    - "polarization": a depolarizing screen scatters polarized light into
      two orthogonal polarizations with independent speckle; a detector
      without polarizer adds them (C = 1/sqrt(2)).
    - "wavelength": the phase 4 pi h/lambda of a rough surface changes with
      the wavelength by 2 dk h; when 2 dk sigma_h ~ 1 the speckle changes.
    - "angle": a moving diffuser in front of a condenser illuminates the
      screen from a cone of numerical aperture NA_ill, an observer of
      numerical aperture NA_obs looks at it; every diffuser position gives
      another speckle pattern, and many positions average about
      (NA_ill/NA_obs)**2 of them.

    Parameters
    ----------
    ax : matplotlib Axes
    method : {"polarization", "wavelength", "angle"}, optional
    title : str, optional
    """

    mpatches = _patches()
    if method == "polarization":
        laser(ax, 0.0, 0.0, length=1.0, height=0.3, text="laser", fontsize=8)
        ax.plot([0.0, 1.9], [0.0, 0.0], color=LASER, lw=2, zorder=2)
        ax.annotate("", xy=(0.95, 0.38), xytext=(0.95, -0.38),
                    arrowprops=dict(arrowstyle="<->", color="#8c6d1f", lw=1.2))
        label(ax, 0.95, 0.5, "polarized", fontsize=8, va="bottom")
        _rough_screen(ax, 2.2, 0.9, depth=0.3, text="depolarizing\nscreen")
        for a in np.linspace(-0.5, 0.5, 5):
            ax.plot([2.25, 3.4], [0.0, 1.15*a*2], color=LASER, lw=0.7, alpha=0.7, zorder=2)
        # two polarizations: in-plane arrow and dot
        ax.annotate("", xy=(3.15, 0.95), xytext=(3.15, 0.55),
                    arrowprops=dict(arrowstyle="<->", color="#8c6d1f", lw=1.0))
        ax.plot([3.35], [0.75], "o", color="#8c6d1f", ms=4)
        label(ax, 3.25, 1.05, "both\npolarizations", fontsize=8, va="bottom")
        I1 = _speckle_image(seed=11)
        I2 = _speckle_image(seed=12)
        vmax = 2.5*np.mean(I1)
        _gray_image(ax, 4.4, 0.0, 1.1, I1, vmax=vmax, text="∥ polarization")
        label(ax, 5.15, 0.0, "+", fontsize=14)
        _gray_image(ax, 5.9, 0.0, 1.1, I2, vmax=vmax, text="⊥ polarization")
        label(ax, 6.65, 0.0, "=", fontsize=14)
        _gray_image(ax, 7.4, 0.0, 1.1, I1 + I2, vmax=2*vmax, text="detector,\nC = 1/√2")
        _finish(ax, (-1.2, 8.1), (-1.25, 1.55), title)
    elif method == "wavelength":
        zr = np.linspace(0.0, 4.0, 200)
        rng = np.random.default_rng(4)
        w = np.exp(-np.linspace(-3, 3, 31)**2)
        hr = np.convolve(rng.standard_normal(230), w, "valid")[:200]
        hr = 0.3*hr/hr.std()
        ax.add_patch(mpatches.Polygon(np.r_[np.c_[zr, hr], [[4.0, -0.9], [0.0, -0.9]]],
                                      closed=True, facecolor=SCREEN, edgecolor="none", zorder=3))
        ax.plot(zr, hr, color="0.35", lw=0.8, zorder=3.5)
        ax.plot([0.0, 4.0], [0.0, 0.0], color="0.45", ls=":", lw=0.8, zorder=4)
        i_hi = np.argmax(hr[40:160]) + 40
        i_lo = np.argmin(hr[40:160]) + 40
        for i in (i_hi, i_lo):
            for col, dz in (("#1a9850", -0.06), ("#a6d96a", 0.06)):
                ax.annotate("", xy=(zr[i] + dz, hr[i]), xytext=(zr[i] + dz, 1.6),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2))
        label(ax, zr[i_hi] - 0.2, 1.25, r"$\lambda_1$", ha="right", fontsize=9, color="#1a9850")
        label(ax, zr[i_hi] + 0.2, 1.25, r"$\lambda_2$", ha="left", fontsize=9, color="#7fbf3f")
        z_m = zr[i_lo] + 0.3
        ax.plot([zr[i_lo], z_m + 0.08], [hr[i_lo], hr[i_lo]], color="0.25", lw=0.6, zorder=5)
        ax.annotate("", xy=(z_m, hr[i_lo]), xytext=(z_m, 0.0),
                    arrowprops=dict(arrowstyle="<->", color="0.25", lw=0.8, shrinkA=0, shrinkB=0),
                    zorder=6)
        label(ax, z_m + 0.1, hr[i_lo]/2 + 0.12, "h", ha="left", fontsize=9, zorder=6)
        label(ax, 2.0, 1.95, "phase 4πh/λ: two wavelengths differ by 2Δk·h",
              fontsize=8, color="0.25")
        label(ax, 2.0, -1.05, r"rough surface, rms height $\sigma_h$", va="top", fontsize=8)
        # two speckle images from the same surface at two wavelengths, partly correlated
        n, grain = 48, 6.0
        from . import speckle
        r = speckle.rough_surface(n, 1.0, 1.0, 0.0, rng=7)
        NA = 1/grain
        Ia = np.abs(speckle.coherent_image(np.exp(1j*r*6.0), 1.0, NA, 1.0))**2
        Ib = np.abs(speckle.coherent_image(np.exp(1j*r*6.6), 1.0, NA, 1.0))**2
        vmax = 2.5*np.mean(Ia)
        _gray_image(ax, 5.2, 0.4, 1.1, Ia, vmax=vmax, text=r"$\lambda_1$")
        _gray_image(ax, 6.5, 0.4, 1.1, Ib, vmax=vmax, text=r"$\lambda_2$")
        label(ax, 5.85, 1.25, "partly changed\nspeckle", fontsize=8, va="bottom")
        _finish(ax, (-0.3, 7.2), (-1.45, 2.2), title)
    elif method == "angle":
        laser(ax, 0.0, 0.0, length=1.0, height=0.3, text="laser", fontsize=8)
        ax.plot([0.0, 0.8], [0.0, 0.0], color=LASER, lw=2, zorder=2)
        # rotating diffuser (edge-on disk) with a rotation arrow
        ax.add_patch(mpatches.Rectangle((0.8, -0.9), 0.08, 1.8, facecolor="0.85",
                                        edgecolor="0.4", lw=0.8, hatch="....", zorder=4))
        ax.add_patch(mpatches.FancyArrowPatch((0.65, 0.95), (1.05, 0.95),
                                              connectionstyle="arc3,rad=-0.6",
                                              arrowstyle="-|>", mutation_scale=8,
                                              color="0.3", lw=0.9))
        label(ax, 0.84, -1.0, "moving\ndiffuser", va="top", fontsize=8)
        z_c, z_s = 1.9, 3.4
        lens(ax, z_c, 0.8)
        label(ax, z_c, -1.0, "condenser", va="top", fontsize=8)
        for a in np.linspace(-0.3, 0.3, 5):
            ax.plot([0.88, z_c], [0.0, a*2.5], color=LASER, lw=0.6, alpha=0.6, zorder=2)
        band(ax, [z_c, z_s], [0.75, 0.05], [z_c, z_s], [-0.75, -0.05], color=LASER,
             alpha=0.18, edges=True)
        _rough_screen(ax, z_s + 0.1, 1.0, depth=0.1, text="rough\nscreen")
        label(ax, (z_c + z_s)/2 - 0.1, 0.65, r"NA$_\mathrm{ill}$", fontsize=9, color=LASER)
        z_o = 6.0
        band(ax, [z_s + 0.15, z_o], [0.0, 0.32], [z_s + 0.15, z_o], [0.0, -0.32],
             color=IMAGING, alpha=0.2, edges=True)
        lens(ax, z_o, 0.4)
        label(ax, (z_s + z_o)/2 + 0.2, 0.42, r"NA$_\mathrm{obs}$", fontsize=9, color=IMAGING)
        label(ax, z_o, -0.55, "observer\n(eye, camera)", va="top", fontsize=8)
        imgs = ((1, "1 position"), (4, "4 positions"), (40, "40 positions"))
        for k, (M, txt) in enumerate(imgs):
            I = _speckle_image(NA_ratio=3.0, M=M, seed=21)
            I = I/np.mean(I)
            _gray_image(ax, 7.3 + 1.25*k, 0.0, 1.05, I, vmax=2.5, text=txt)
        _finish(ax, (-1.2, 7.3 + 2*1.25 + 0.7), (-1.45, 1.4), title)
    else:
        raise ValueError("method must be 'polarization', 'wavelength' or 'angle'")


def laser_projector(ax, title=None):
    """Sketch of a laser projector, its screen and a viewer (notebook 606, speckle reduction).

    The projection lens of aperture D illuminates a point of the screen at
    the distance z from the cone NA_ill = D/(2z) (when a moving diffuser
    fills its pupil); the eye pupil d sees it within NA_obs = d/(2z). Their
    ratio sets how far angle diversity can lower the speckle contrast.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    z_s = 8.0
    _rough_screen(ax, z_s, 2.0, amplitude=0.06, depth=-0.2)
    label(ax, z_s + 0.1, -2.15, "screen (rough,\ndepolarizing)", va="top", fontsize=8)
    # projector
    y_p, D = -0.9, 0.6
    ax.add_patch(mpatches.Rectangle((-1.3, y_p - 0.45), 1.15, 0.9, facecolor="0.3",
                                    edgecolor="none", zorder=4))
    label(ax, -0.72, y_p, "laser\nprojector", color="white", fontsize=8, zorder=5)
    _lens_at(ax, -0.05, y_p, D/2, thickness=0.14)
    y_t = 0.5
    band(ax, [-0.05, z_s], [y_p + D/2, y_t], [-0.05, z_s], [y_p - D/2, y_t],
         color=LASER, alpha=0.2)
    label(ax, 3.4, -1.2, r"NA$_\mathrm{ill}$ = D/(2z)", fontsize=9, color=LASER)
    label(ax, -0.05, y_p - D/2 - 0.12, "D", va="top", fontsize=9)
    # eye
    y_e, d = 1.4, 0.16
    ax.add_patch(mpatches.Circle((-0.35, y_e), 0.3, facecolor="white", edgecolor="0.3", lw=1.0,
                                 zorder=4))
    ax.add_patch(mpatches.Circle((-0.1, y_e), 0.07, facecolor="0.15", edgecolor="none",
                                 zorder=5))
    band(ax, [z_s, -0.06], [y_t, y_e + d/2], [z_s, -0.06], [y_t, y_e - d/2],
         color=IMAGING, alpha=0.25)
    label(ax, 3.4, 1.35, r"NA$_\mathrm{obs}$ = d/(2z)", fontsize=9, color=IMAGING)
    label(ax, -0.35, y_e + 0.42, "eye, pupil d", va="bottom", fontsize=8)
    arrow(ax, 0.0, -2.0, z_s - 0.2, -2.0, style="<->", text="z", text_pos=(4.0, -2.15),
          fontsize=9, va="top")
    _finish(ax, (-1.5, z_s + 0.6), (-2.6, 2.3), title)


LED_COLOR = "#e0a000"


def _lobe(ax, z, y, m, scale, direction=-90.0, color=LED_COLOR, alpha=0.25, zorder=2):
    # polar intensity lobe cos(theta)**m about the given direction (degrees)
    t = np.linspace(-np.pi/2, np.pi/2, 181)
    r = scale*np.cos(t)**m
    a = np.deg2rad(direction) + t
    pts = np.c_[z + r*np.cos(a), y + r*np.sin(a)]
    ax.add_patch(_patches().Polygon(pts, closed=True, facecolor=color, edgecolor=color, lw=0.8,
                                    alpha=alpha, zorder=zorder))


def led_above_plane(ax, n_leds=1, spacing=1.6, m=1.0, title=None):
    """Sketch of LEDs above a plane and the irradiance they make (notebook
    607, LED optics).

    One LED at the height h with the intensity pattern I_0 cos(theta)**m
    lights a point of the plane at the distance r = h/cos(theta) under the
    angle theta: E = I(theta) cos(theta)/r**2 = I_0 cos(theta)**(m + 3)/h**2.
    With several LEDs (n_leds > 1, spacing in units of h) the patterns add;
    below the plane, the irradiance of each LED (dashed) and the sum.

    Parameters
    ----------
    ax : matplotlib Axes
    n_leds : int, optional
    spacing : number, optional
        Distance between neighbouring LEDs over their height.
    m : number, optional
        Exponent of the intensity pattern.
    title : str, optional
    """

    h = 2.0
    xs = (np.arange(n_leds) - (n_leds - 1)/2)*spacing*h
    half = max(3.2, xs.max() + 2.6) if n_leds > 1 else 3.2
    ax.plot([-half, half], [0, 0], color="0.3", lw=1.5, zorder=3)
    ax.add_patch(_patches().Rectangle((-half, -0.12), 2*half, 0.12, facecolor="0.88",
                                      edgecolor="none", zorder=2))
    xx = np.linspace(-half, half, 400)
    E_tot = 0
    Es = []
    for x0 in xs:
        _lobe(ax, x0, h, m, 1.0)
        ax.add_patch(_patches().Rectangle((x0 - 0.14, h), 0.28, 0.12, facecolor="0.25",
                                          edgecolor="none", zorder=6))
        E = (h/np.sqrt((xx - x0)**2 + h**2))**(m + 3)
        Es.append(E)
        E_tot = E_tot + E
    scale = 1.2/np.max(E_tot)
    y0 = -0.35
    for E in Es if n_leds > 1 else ():
        ax.plot(xx, y0 - scale*E, color="#b40426", lw=0.8, ls="--", zorder=4)
    ax.plot(xx, y0 - scale*E_tot, color="#b40426", lw=1.6, zorder=4)
    label(ax, half - 0.05, y0 - 0.15, "irradiance E(x)", ha="right", va="top", fontsize=8,
          color="#b40426")
    if n_leds == 1:
        x_p = 2.2
        ax.plot([0, x_p], [h, 0], color="0.2", lw=1.0, zorder=5)
        ax.plot([0, 0], [h, 0], color="0.4", ls=":", lw=0.9, zorder=5)
        ax.plot([x_p, x_p], [0, 0.9], color="0.4", ls=":", lw=0.9, zorder=5)
        t = np.linspace(-np.pi/2, -np.pi/2 + np.arctan2(x_p, h), 30)
        ax.plot(0.6*np.cos(t), h + 0.6*np.sin(t), color="0.2", lw=0.8)
        label(ax, 0.22, h - 0.8, "θ", fontsize=10)
        t2 = np.linspace(np.pi/2, np.pi/2 + np.arctan2(x_p, h), 30)
        ax.plot(x_p + 0.5*np.cos(t2), 0.5*np.sin(t2), color="0.2", lw=0.8)
        label(ax, x_p - 0.2, 0.62, "θ", fontsize=10)
        label(ax, 1.25, 1.2, "r = h/cos θ", fontsize=9, ha="left")
        label(ax, -0.1, 1.0, "h", fontsize=10, ha="right")
        label(ax, 0.0, h + 0.3, r"LED, $I(\theta) = I_0\cos^m\theta$", fontsize=9, va="bottom")
        label(ax, -half + 0.05, -2.0, r"$E = I(\theta)\cos\theta/r^2 = I_0\cos^{m+3}\theta/h^2$",
              ha="left", fontsize=9)
    else:
        arrow(ax, xs[0], h + 0.45, xs[1], h + 0.45, style="<->", text="d",
              text_pos=((xs[0] + xs[1])/2, h + 0.6), fontsize=9, va="bottom")
        label(ax, xs[0] - 0.35, h/2, "h", fontsize=10, ha="right")
        ax.plot([xs[0], xs[0]], [h, 0], color="0.4", ls=":", lw=0.9, zorder=5)
    _finish(ax, (-half - 0.2, half + 0.2), (-2.3, h + 1.0), title)


def photometric_distance(ax, title=None):
    """Sketch of the inverse square law and its limit (notebook 607, LED optics).

    A Lambertian disk of radius a and radiance L gives on its axis the
    irradiance pi L a**2/(a**2 + d**2); a point source of the same intensity
    pi L a**2 would give pi L a**2/d**2. The two agree to 1 % at d = 10 a,
    five diameters: the photometric distance.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    a, d = 0.9, 5.0
    mpatches = _patches()
    ax.add_patch(mpatches.Rectangle((-0.12, -a), 0.12, 2*a, facecolor=LED_COLOR,
                                    edgecolor="0.3", lw=0.8, zorder=4))
    for y in np.linspace(-a, a, 7):
        ax.plot([0, d], [y, 0], color=LED_COLOR, lw=0.7, alpha=0.8, zorder=2)
    ax.add_patch(mpatches.Rectangle((d, -0.3), 0.08, 0.6, facecolor="0.3", edgecolor="none",
                                    zorder=4))
    label(ax, d + 0.05, -0.42, "detector", va="top", fontsize=8)
    arrow(ax, -0.35, -a, -0.35, a, style="<->", text="2a", text_pos=(-0.45, 0.0), ha="right",
          fontsize=9)
    arrow(ax, 0.0, -a - 0.35, d, -a - 0.35, style="<->", text="d", text_pos=(d/2, -a - 0.5),
          va="top", fontsize=9)
    label(ax, -0.1, a + 0.15, "Lambertian disk,\nradiance L", va="bottom", fontsize=8)
    label(ax, d/2 + 0.3, a + 0.55,
          r"$E = \pi L a^2/(a^2 + d^2)$, inverse square law: $\pi L a^2/d^2$",
          fontsize=9)
    label(ax, d/2 + 0.3, a + 0.15, "1 % apart at d = 5 × 2a", fontsize=8, color="0.35")
    _finish(ax, (-1.2, d + 0.9), (-a - 1.0, a + 0.9), title)


def led_collimator(ax, kind="hybrid", title=None):
    """Sketch of LED collimators (notebook 607, LED optics), drawn to scale (mm) for the
    design of the notebook: a 1 mm die, a stigmatic (hyperbolic) lens with
    the focal length 10 mm and the semi-diameter 8 mm, and a paraboloid
    with the focal length 4 mm whose rim ends where the lens takes over.

    - "lens": the lens collects the light within 29° of the axis, a
      quarter of a Lambertian LED's flux.
    - "reflector": the paraboloid catches the light beyond 29° (the lens
      drawn grey).
    - "hybrid": both together, as a TIR collimator does in one piece of
      plastic.

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"hybrid", "lens", "reflector"}, optional
    title : str, optional
    """

    from . import raytrace as rt
    if kind not in ("hybrid", "lens", "reflector"):
        raise ValueError("kind must be 'hybrid', 'lens' or 'reflector'")
    f, n, a, F = 10.0, 1.5, 8.0, 4.0
    R, K = (n - 1)*f, -n**2
    c = 1/R
    sag = c*a**2/(1 + np.sqrt(1 - (1 + K)*c**2*a**2))
    t_lens = sag + 1.5
    theta_L = np.arctan(a/(f + sag))
    rho = 2*F/(1 - np.cos(theta_L))
    z_rim, r_rim = rho*np.cos(theta_L), rho*np.sin(theta_L)
    z_end = z_rim + 12.0
    use_lens, use_refl = kind in ("hybrid", "lens"), kind in ("hybrid", "reflector")
    # the lens, its vertex f in front of the die
    r = np.linspace(-a, a, 81)
    z_front = f + c*r**2/(1 + np.sqrt(1 - (1 + K)*c**2*r**2))
    pts = np.r_[np.c_[z_front, r], [[f + t_lens, a], [f + t_lens, -a]]]
    ax.add_patch(_patches().Polygon(pts, closed=True, facecolor=GLASS if use_lens else "0.93",
                                    edgecolor=EDGE if use_lens else "0.7", lw=1, zorder=3))
    # the paraboloid
    rr = np.linspace(-r_rim, r_rim, 400)
    ax.plot(rr**2/(4*F) - F, rr, color="0.25" if use_refl else "0.8", lw=2.2, zorder=4)
    # the die
    ax.add_patch(_patches().Rectangle((-0.6, -0.5), 0.6, 1.0, facecolor=LED_COLOR,
                                      edgecolor="0.3", lw=0.6, zorder=5))
    if use_lens:
        S = rt.System([rt.Surface(R, t_lens, n_after=n, semi_diameter=a, conic=K),
                       rt.Surface(np.inf, z_end - t_lens, n_after=1.0, semi_diameter=a)],
                      0, 550e-6, object_distance=f, object_height=0.5)
        ang = np.deg2rad(np.linspace(-27, 27, 9))
        P = np.column_stack([np.zeros_like(ang), np.zeros_like(ang), np.full_like(ang, -f)])
        d = np.column_stack([np.sin(ang), np.zeros_like(ang), np.cos(ang)])
        B = S.trace(rt.Rays(P, d, np.zeros(len(ang))))
        zs = np.array([p[:, 2] for p in B.points]) + f
        ys = np.array([p[:, 0] for p in B.points])
        for k in range(len(ang)):
            ax.plot(zs[:, k], ys[:, k], color=IMAGING, lw=0.8, zorder=2)
    if use_refl:
        for s in (1, -1):
            for phi in np.deg2rad([33, 45, 60, 75, 89]):
                rh = 2*F/(1 - np.cos(phi))
                zh, yh = rh*np.cos(phi), s*rh*np.sin(phi)
                ax.plot([0, zh, z_end], [0, yh, yh], color=ILLUMINATION, lw=0.8, zorder=2)
    if kind == "hybrid":
        ax.plot([0, z_rim], [0, r_rim], color="0.5", ls=":", lw=0.8)
        label(ax, z_rim*0.55, r_rim*0.55 + 2.5, "29°: lens | reflector", fontsize=8,
              color="0.4", rotation=np.degrees(theta_L))
    arrow(ax, -9.0, 4.5, -0.8, 0.4, color="0.3", lw=0.8)
    label(ax, -9.2, 4.6, "LED die,\n1 mm", va="bottom", fontsize=8)
    if use_lens:
        label(ax, f + t_lens/2, -a - 1.2, "hyperbolic lens\nf = 10 mm", va="top", fontsize=8)
    if use_refl:
        label(ax, z_rim, -r_rim - 1.5, "paraboloid,\nF = 4 mm", va="top", fontsize=8)
    _finish(ax, (-13.0, z_end + 1.0), (-r_rim - 7.0, r_rim + 4.0), title)


def beam_shaping_ray_map(ax, title=None):
    """Sketch of the ray map of a beam shaper (notebook 608, freeform beam shaping).

    A Gaussian beam is cut into rings (here: strips) of equal power, dense
    in the centre, sparse in the wings; the shaper sends each of them to a
    ring of equal power of the target, here a flat top, where they are
    evenly spaced: int I_in dA = int E_out dA, ring by ring.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    from scipy.special import erfinv
    n = 9
    q = (np.arange(n) + 0.5)/n
    w, R0, L = 1.0, 2.0, 5.0
    y_in = w/np.sqrt(2)*np.sqrt(2)*erfinv(2*q - 1)*0.9      # equal power strips of a Gaussian
    y_out = R0*(2*q - 1)
    yy = np.linspace(-2.4, 2.4, 200)
    ax.plot(-1.4 - 0.9*np.exp(-2*yy**2/w**2), yy, color=ILLUMINATION, lw=1.5)
    ax.fill_betweenx(yy, -1.4 - 0.9*np.exp(-2*yy**2/w**2), -1.4, color=ILLUMINATION, alpha=0.2)
    label(ax, -1.85, 2.6, "Gaussian input", fontsize=8)
    E = (np.abs(yy) <= R0).astype(float)
    ax.plot(L + 1.4 + 0.5*E, yy, color="#b40426", lw=1.5)
    label(ax, L + 1.7, 2.6, "flat-top target", fontsize=8, color="#b40426")
    for a_, b_ in zip(y_in, y_out):
        ax.plot([-1.2, 0.0, L, L + 1.2], [a_, a_, b_, b_], color=IMAGING, lw=0.9)
    ax.plot([0, 0], [-2.4, 2.4], color="0.55", ls=":", lw=1)
    ax.plot([L, L], [-2.4, 2.4], color="0.55", ls=":", lw=1)
    label(ax, 0.0, -2.6, "input plane", va="top", fontsize=8, color="0.4")
    label(ax, L, -2.6, "target plane", va="top", fontsize=8, color="0.4")
    label(ax, L/2, 3.0, "equal power between neighbouring rays", fontsize=8, color="0.3")
    label(ax, L/2, -3.15, r"$I_\mathrm{in}(x)\,dx = E_\mathrm{out}(T(x))\,dT$", fontsize=10)
    _finish(ax, (-2.6, L + 2.3), (-3.5, 3.3), title)


def flattop_beam_shaper(ax, title=None):
    """Sketch of the two-lens refractive Gaussian to flat-top shaper
    (notebook 608, freeform beam shaping): a plano-aspheric lens spreads the centre of the beam and
    bends the wings in, a second lens at the distance D collimates the rays
    again. The equal optical path of all rays keeps the output wavefront
    plane. The sags are exaggerated.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    from scipy.special import erfinv
    mpatches = _patches()
    n_r = 7
    q = (np.arange(n_r) + 0.5)/n_r
    w, R0, D = 0.8, 1.6, 4.0
    y_in = w*np.sqrt(2)*erfinv(2*q - 1)*0.75
    y_out = R0*(2*q - 1)*0.95
    h = 2.0
    yy = np.linspace(-h, h, 101)
    # surface shapes drawn from the ray slopes (exaggerated)
    prof = 0.5*(yy/h)**2 - 0.45*(yy/h)**4         # concave centre, wings turned back
    z1 = 0.45 + prof
    z2 = D - 0.45 - prof
    ax.add_patch(mpatches.Polygon(np.r_[[[-0.6, -h], [-0.6, h]], np.c_[z1[::-1], yy[::-1]]],
                                  closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
    ax.add_patch(mpatches.Polygon(np.r_[np.c_[z2, yy], [[D + 0.6, h], [D + 0.6, -h]]],
                                  closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
    z1f = lambda y: np.interp(y, yy, z1)
    z2f = lambda y: np.interp(y, yy, z2)
    for a_, b_ in zip(y_in, y_out):
        ax.plot([-1.6, z1f(a_), z2f(b_), D + 1.6], [a_, a_, b_, b_], color=IMAGING, lw=0.9,
                zorder=4)
    yp = np.linspace(-h, h, 200)
    ax.plot(-2.0 - 0.7*np.exp(-2*yp**2/w**2), yp, color=ILLUMINATION, lw=1.5)
    label(ax, -2.35, h + 0.15, "Gaussian,\ncollimated", va="bottom", fontsize=8)
    ax.plot(D + 2.0 + 0.45*(np.abs(yp) <= R0), yp, color="#b40426", lw=1.5)
    label(ax, D + 2.3, h + 0.15, "flat top,\ncollimated", va="bottom", fontsize=8, color="#b40426")
    arrow(ax, 0.6, -h - 0.3, D - 0.6, -h - 0.3, style="<->", text="D", text_pos=(D/2, -h - 0.45),
          va="top", fontsize=9)
    label(ax, 0.0, h + 0.15, "lens 1", va="bottom", fontsize=8)
    label(ax, D, h + 0.15, "lens 2", va="bottom", fontsize=8)
    label(ax, D/2, h + 0.7, "equal optical path for all rays: plane wavefront out",
          fontsize=8, color="0.3")
    _finish(ax, (-3.0, D + 3.0), (-h - 1.0, h + 1.1), title)


def freeform_projection(ax, image=None, title=None):
    """Sketch of a plano-freeform lens that projects a prescribed
    irradiance (notebook 608, freeform beam shaping): a collimated beam, the lens with its freeform
    exit surface and the rays to the target plane at the distance L, where
    an image (optional 2D array) forms.

    Parameters
    ----------
    ax : matplotlib Axes
    image : 2d array, optional
        Irradiance drawn on the target plane (axis 0 horizontal).
    title : str, optional
    """

    mpatches = _patches()
    a, L, H = 1.2, 6.0, 2.4
    yy = np.linspace(-a, a, 101)
    rng = np.random.default_rng(2)
    bumps = 0.08*np.sin(3.1*yy + 0.4) + 0.05*np.cos(5.3*yy) + 0.12*(yy/a)**2
    z_s = 0.5 + bumps
    ax.add_patch(mpatches.Polygon(np.r_[[[0.0, -a], [0.0, a]], np.c_[z_s[::-1], yy[::-1]]],
                                  closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
    ys = np.linspace(-0.9*a, 0.9*a, 11)
    targets = np.sort(rng.uniform(-H, H, len(ys)))
    targets = 0.5*targets + 0.5*np.linspace(-H, H, len(ys))
    for y0, yt in zip(ys, targets):
        zs = np.interp(y0, yy, z_s)
        ax.plot([-1.5, zs, L], [y0, y0, yt], color=IMAGING, lw=0.8, zorder=2)
    ax.plot([L, L], [-H - 0.3, H + 0.3], color="0.3", lw=1.5)
    if image is not None:
        img = np.asarray(image, float)
        ax.imshow(img.T, extent=[L + 0.3, L + 0.3 + 2*H, -H, H], origin="lower", cmap="inferno",
                  zorder=5)
        label(ax, L + 0.3 + H, -H - 0.15, "target irradiance", va="top", fontsize=8)
        x_max = L + 0.6 + 2*H
    else:
        x_max = L + 0.8
    label(ax, -1.5, a + 0.2, "collimated\nbeam", va="bottom", fontsize=8)
    label(ax, 0.25, -a - 0.15, "plano-freeform\nlens", va="top", fontsize=8)
    label(ax, L, -H - 0.45, "target plane", va="top", fontsize=8)
    arrow(ax, 0.5, H + 0.15, L, H + 0.15, style="<->", text="L", text_pos=(L/2 + 0.2, H + 0.3),
          va="bottom", fontsize=9)
    _finish(ax, (-2.0, x_max), (-H - 1.1, H + 0.9), title)


BACKGROUND_COLOR = "#2a7ab9"
FOREGROUND_COLOR = "#d6604d"
SUBJECT_COLOR = "0.2"


def _blur_bar(ax, z, y0, y1, color, width=0.12):
    """A blur disk on a sensor, drawn as a bar beside it."""

    lo, hi = min(y0, y1), max(y0, y1)
    ax.add_patch(_patches().Rectangle((z + 0.08, lo), width, hi - lo, facecolor=color,
                                      edgecolor="none", alpha=0.85, zorder=5))


def bokeh_formation(ax, title=None):
    """Sketch of the blur of points in front of and behind the focused
    distance (notebook 611, bokeh): a lens focused on a subject images it sharply
    onto the sensor; a point farther away (background) comes to a focus in
    front of the sensor, a nearer one (foreground) behind it, and both cut
    the sensor in a blur disk, the circle of confusion. Thin lens, f = 2.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f, h = 2.0, 1.0
    z_sensor = 1/(1/f - 1/5.0)          # subject 5 in front of the lens
    lens(ax, 0.0, h, text="lens\n(the pupil)", text_y=-1.3)
    detector(ax, z_sensor, 1.15, text="sensor", width=0.08, text_y=-1.3)
    for z_obj, y_obj, color, name in ((-10.0, 0.9, BACKGROUND_COLOR, "background"),
                                      (-5.0, 0.0, SUBJECT_COLOR, "subject"),
                                      (-3.3, -0.8, FOREGROUND_COLOR, "foreground")):
        z_img = 1/(1/f + 1/z_obj)
        hits = []
        for y_l in (h, -h):
            u = (y_l - y_obj)/(0.0 - z_obj)
            z, y = draw_ray(ax, [(0.0, f)], z_obj, y_obj, u, z_sensor, color=color, lw=0.9,
                            arrow=False)
            hits.append(y[-1])
            if z_img > z_sensor:  # continue to the focus behind the sensor, dashed
                u2 = (y[-1] - y[-2])/(z[-1] - z[-2])
                ax.plot([z_sensor, z_img], [y[-1], y[-1] + u2*(z_img - z_sensor)], color=color,
                        lw=0.8, ls=":")
        point_source(ax, z_obj, y_obj, color=color, size=70, text=name, text_dy=-0.22,
                     fontsize=8)
        if abs(hits[0] - hits[1]) > 0.05:
            _blur_bar(ax, z_sensor, hits[0], hits[1], color)
    label(ax, z_sensor + 0.35, 1.0, "blur disks\n(circles of\nconfusion)", fontsize=8,
          ha="left", va="bottom")
    _finish(ax, (-10.8, z_sensor + 2.2), (-1.85, 1.95), title)


def spherical_aberration_bokeh(ax, title=None):
    """Sketch of why spherical aberration makes the blur bright edged on one
    side of the focus and soft on the other (notebook 611, bokeh). A lens with
    undercorrected spherical aberration focuses the marginal rays short of
    the paraxial focus. In front of the foci (the sensor plane of a
    foreground point, whose image lies behind the sensor) the outer rays
    crowd towards the rim of the blur; behind them (a background point) they
    spread out. Tick marks show where rays equally spaced in the pupil
    cross each plane.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    h, F, k = 1.0, 6.0, 0.9                       # paraxial focus F, marginal focus F - k
    lens(ax, 0.0, h, thickness=0.3)
    ys = np.linspace(-h, h, 15)
    z_end = F + 2.2
    planes = ((F - 2.4, FOREGROUND_COLOR, "foreground:\nbright rim"),
              (F + 1.6, BACKGROUND_COLOR, "background:\nsoft edge"))
    for y in ys:
        zf = F - k*y**2/h**2
        u = -y/zf
        ax.plot([-1.2, 0.0, z_end], [y, y, y + u*z_end], color="0.45", lw=0.6, zorder=2)
    ax.plot([F, F], [-0.08, 0.08], color="k", lw=1)
    label(ax, F, -0.18, "paraxial\nfocus", fontsize=7, va="top")
    ax.plot([F - k, F - k], [-0.08, 0.08], color="k", lw=1)
    label(ax, F - k, 0.18, "marginal\nfocus", fontsize=7, va="bottom")
    for zp, color, text in planes:
        ax.plot([zp, zp], [-0.85, 0.85], color=color, lw=1.2, zorder=3)
        for y in np.linspace(-h, h, 41):
            zf = F - k*y**2/h**2
            yp = y*(1 - zp/zf)
            if abs(yp) < 0.85:
                ax.plot([zp + 0.04, zp + 0.24], [yp, yp], color=color, lw=0.7, zorder=4)
        label(ax, zp, -0.95, text, fontsize=8, va="top", color=color)
    label(ax, 0.0, -1.2, "undercorrected\nlens", fontsize=8, va="top")
    _finish(ax, (-1.5, z_end + 0.3), (-1.75, 1.25), title)


def cats_eye_vignetting(ax, angle=0.22, title=None):
    """Sketch of mechanical vignetting (notebook 611, bokeh): a lens with a front
    group, a stop and a rear group. The axial beam fills the stop; an
    oblique beam is cut at the top by the front rim and at the bottom by
    the rear rim (rays lost there dashed). Seen from the off-axis point,
    the pupil is the intersection of the stop with the images of the two
    rims, which are shifted in opposite directions: the cat's eye (inset).

    Parameters
    ----------
    ax : matplotlib Axes
    angle : number, optional
        Field angle of the oblique beam (radians).
    title : str, optional
    """

    mp = _patches()
    elements = [(0.0, 1.0, 9.0), (2.0, 0.62, None), (4.0, 0.9, 7.0)]  # z, half height, f
    lenses = [(z, f) for z, _, f in elements if f is not None]
    for z, hh, f in elements:
        if f is None:
            stop(ax, z, 1.05, openings=((0.0, hh),), text="stop", text_y=-1.2)
        else:
            lens(ax, z, hh, thickness=0.25)
    label(ax, 0.0, -1.2, "front rim", fontsize=8, va="top")
    label(ax, 4.0, -1.2, "rear rim", fontsize=8, va="top")
    z0, z_end = -2.5, 7.0
    for field, color in ((0.0, "0.55"), (angle, BACKGROUND_COLOR)):
        u0 = np.tan(field)
        for y_front in np.linspace(-1.35, 1.35, 19):
            y0 = y_front - u0*(0.0 - z0)          # height at z0 for the height y_front at the front lens
            zz, yy = paraxial_ray(lenses, z0, y0, u0, z_end)
            lost_at = None
            for z, hh, f in elements:
                if abs(np.interp(z, zz, yy)) > hh*(1 + 1e-9):
                    lost_at = z
                    break
            if lost_at is None:
                ax.plot(zz, yy, color=color, lw=0.8, zorder=2)
            elif field != 0.0 and lost_at > 0.0 or (field != 0.0 and abs(y_front) <= 1.2):
                m = zz < lost_at
                zc = np.r_[zz[m], lost_at]
                yc = np.r_[yy[m], np.interp(lost_at, zz, yy)]
                ax.plot(zc, yc, color=color, lw=0.7, ls="--", alpha=0.6, zorder=2)
    # inset: the pupil seen from the oblique point
    cz, cy, s = 9.3, 0.0, 0.75
    t = np.tan(angle)
    circles = [((2.0 - 0.0)*t, 1.0, "0.35", "front rim"), (0.0, 0.62, "k", "stop"),
               ((2.0 - 4.0)*t, 0.9, "0.35", "rear rim")]
    X, Y = np.meshgrid(np.linspace(-1, 1, 301), np.linspace(-1, 1, 301))
    inside = np.ones(X.shape, bool)
    for c, r, col, name in circles:
        inside &= (X**2 + (Y - c)**2) <= r**2
    ax.contourf(cz + s*X, cy + s*Y, inside.astype(float), levels=[0.5, 1.5],
                colors=[BACKGROUND_COLOR], alpha=0.5, zorder=3)
    for c, r, col, name in circles:
        ax.add_patch(mp.Circle((cz, cy + s*c), s*r, fill=False, edgecolor=col, lw=1.0,
                               ls="-" if name == "stop" else "--", zorder=4))
    label(ax, cz, -1.2, "pupil seen from\nthe oblique point", fontsize=8, va="top")
    _finish(ax, (z0 - 0.2, cz + 1.3), (-1.65, 1.6), title)


def rippled_asphere(ax, title=None):
    """Sketch of onion rings (notebook 611, bokeh): a lens surface with a small
    radial ripple (exaggerated) tilts the rays a little, alternately
    inwards and outwards. Near the focus that does not matter, but on a
    sensor far from the focus (a strongly blurred point) the rays have
    bunched into rings; the irradiance across the blur is drawn beside it.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    h, f, n_r, amp = 1.0, 5.0, 3.0, 1.2e-4
    yy = np.linspace(-h, h, 400)
    ripple = 300*amp*np.cos(2*np.pi*n_r*yy/h)  # drawn exaggerated
    front = 0.12*(1 - yy**2) + ripple
    mp = _patches()
    pts = np.r_[np.c_[-front, yy], np.c_[np.full(len(yy), 0.15), yy[::-1]]]
    ax.add_patch(mp.Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
    z_sensor = f + 2.4
    ys = np.linspace(-0.97, 0.97, 41)
    slope = -amp*2*np.pi*n_r/h*np.sin(2*np.pi*n_r*ys/h)
    u = -ys/f + 0.75*slope
    for y, ui in zip(ys, u):
        ax.plot([-1.0, 0.0, z_sensor + 0.6], [y, y, y + ui*(z_sensor + 0.6)], color="0.45",
                lw=0.55, zorder=2)
    ax.plot([z_sensor, z_sensor], [-0.75, 0.75], color=BACKGROUND_COLOR, lw=1.4, zorder=4)
    # irradiance from the ray density, 1/|d(hit)/dy|
    y_many = np.linspace(-h, h, 4001)
    sl = -amp*2*np.pi*n_r/h*np.sin(2*np.pi*n_r*y_many/h)
    hit = y_many + (-y_many/f + 0.75*sl)*z_sensor
    E = 1/np.abs(np.gradient(hit, y_many))
    keep = np.abs(hit) < 0.75
    yc, E = hit[keep], E[keep]/E[keep].max()
    ax.plot(z_sensor + 1.0 + 0.9*E, yc, color=BACKGROUND_COLOR, lw=1.0)
    ax.plot([z_sensor + 1.0]*2, [-0.75, 0.75], color="0.6", lw=0.6)
    label(ax, 0.0, -1.15, "rippled\nasphere", fontsize=8, va="top")
    label(ax, z_sensor, -0.85, "sensor\n(far from focus)", fontsize=8, va="top")
    label(ax, z_sensor + 1.45, 0.85, "irradiance:\nonion rings", fontsize=8, va="bottom")
    label(ax, f, 0.1, "focus", fontsize=7, va="bottom")
    _finish(ax, (-1.2, z_sensor + 2.2), (-1.5, 1.25), title)


def apodized_lens(ax, title=None):
    """Sketch of an apodized lens (notebook 611, bokeh): a radially graded neutral
    density filter at the stop, clear in the middle and dark towards the
    rim (as in the STF and APD portrait lenses). The blur of an
    out-of-focus point is a shadow of the pupil transmission: a flat disk
    with a hard edge for a clear lens, a soft Gaussian for the apodized one
    (profiles beside the sensor).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    h = 1.0
    lens(ax, -0.6, h, thickness=0.25)
    lens(ax, 0.6, h, thickness=0.25)
    for y in np.linspace(-h, h, 61)[:-1]:
        dy = 2*h/60
        T = np.exp(-((y + dy/2)/(0.55*h))**2)
        ax.add_patch(mp.Rectangle((-0.06, y), 0.12, dy, facecolor=str(0.15 + 0.8*T),
                                  edgecolor="none", zorder=4))
    label(ax, 0.0, 1.1, "apodizer at the stop", fontsize=8, va="bottom")
    z_s = 5.0
    for y in np.linspace(-0.9, 0.9, 13):
        T = np.exp(-(y/0.55)**2)
        ax.plot([-2.0, 0.6, z_s], [y, y, -0.25*y], color="0.3", lw=0.4 + 1.2*T, alpha=0.3 + 0.6*T,
                zorder=2)
    ax.plot([z_s, z_s], [-0.6, 0.6], color="0.35", lw=2.0, zorder=4)
    r = np.linspace(-0.4, 0.4, 201)
    clear = np.where(np.abs(r) < 0.25, 1.0, 0.0)
    apod = np.exp(-(r/(0.25*0.55))**2)*(np.abs(r) <= 0.25)
    ax.plot(z_s + 0.4 + 0.8*clear, r + 0.0, color="0.55", lw=1.0, ls="--")
    ax.plot(z_s + 0.4 + 0.8*apod, r, color=BACKGROUND_COLOR, lw=1.3)
    label(ax, z_s + 0.85, -0.5, "blur profile:\nclear (dashed),\napodized", fontsize=8, va="top")
    label(ax, z_s, 0.7, "sensor", fontsize=8, va="bottom")
    _finish(ax, (-2.2, z_s + 2.0), (-1.45, 1.4), title)


SPIKE_COLORS = ["#2a7ab9", "#d6604d", "#5aa469", "#e0a000", "#8e5ba8", "#3a9fa0", "#b5651d",
                "#c44e8a", "#6b8e23"]


def _iris_outline(n_blades, h, blade_radius=np.inf, rotation=np.pi/2, n_arc=40):
    """Outline of an iris opening as in photography.iris() (copied here so
    that the sketches do not import the photography module)."""

    phi = rotation + 2*np.pi*np.arange(n_blades)/n_blades
    if not np.isfinite(blade_radius):
        psi = rotation + (2*np.arange(n_blades) + 1)*np.pi/n_blades
        R = h/np.cos(np.pi/n_blades)

        return R*np.c_[np.cos(psi), np.sin(psi)]
    out = []
    for j in range(n_blades):
        c = -(blade_radius - h)*np.array([np.cos(phi[j]), np.sin(phi[j])])
        ends = []
        for s in (-1, 1):
            u = np.array([np.cos(phi[j] + s*np.pi/n_blades), np.sin(phi[j] + s*np.pi/n_blades)])
            cu = c @ u
            p = (cu + np.sqrt(max(cu**2 - c @ c + blade_radius**2, 0.0)))*u - c
            ends.append(np.arctan2(p[1], p[0]))
        a1 = ends[0] + np.mod(ends[1] - ends[0], 2*np.pi)
        a = np.linspace(ends[0], a1, n_arc, endpoint=False)
        out.append(c + blade_radius*np.c_[np.cos(a), np.sin(a)])

    return np.concatenate(out)


def _star(ax, z, y, angles, length, color="0.2", lw=2.0, alpha=0.9, zorder=3):
    for a in angles:
        ax.plot([z, z + length*np.cos(a)], [y, y + length*np.sin(a)], color=color, lw=lw,
                alpha=alpha, solid_capstyle="round", zorder=zorder)


def iris_diffraction(ax, title=None):
    """Sketch of how an iris makes a star (notebook 612, sunstars): a plane wave from a
    distant point passes the lens and its iris diaphragm (front view
    above); in the focal plane the light is the Fraunhofer diffraction
    pattern of the opening, abs(FT of the opening)**2, a bright core with
    streaks perpendicular to the straight edges of the blades.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    h = 1.0
    for y in np.linspace(-0.8, 0.8, 7):
        ax.plot([-3.0, 0.0, 3.6], [y, y, 0.0], color=ILLUMINATION, lw=1.0, alpha=0.8, zorder=2)
    lens(ax, 0.0, h, thickness=0.25)
    stop(ax, 0.3, h, openings=((0.0, 0.82),), text="iris", text_y=-1.2)
    v = _iris_outline(7, 0.5)
    ax.add_patch(_patches().Polygon(v + [0.15, 2.0], closed=True, facecolor="#fff6dc",
                                    edgecolor=METAL, lw=1.5, zorder=3))
    ax.add_patch(_patches().Circle((0.15, 2.0), 0.72, facecolor="none", edgecolor=METAL, lw=6,
                                   alpha=0.5, zorder=2))
    label(ax, 1.2, 2.0, "iris, 7 blades\n(front view)", fontsize=8, ha="left")
    plane(ax, 3.6, 1.1, text="focal plane", text_y=-1.25)
    _star(ax, 3.6, 2.0, np.pi/2 + np.pi/7 + 2*np.pi*np.arange(14)/14, 0.55, color=ILLUMINATION,
          lw=1.6)
    ax.add_patch(_patches().Circle((3.6, 2.0), 0.12, color=ILLUMINATION, zorder=4))
    arrow(ax, 3.6, 1.3, 3.6, 0.15, color="0.4")
    label(ax, 4.35, 2.0, "14 spikes", fontsize=8, ha="left")
    label(ax, -1.6, 1.15, "plane wave from\na distant point", fontsize=8)
    _finish(ax, (-3.2, 5.6), (-1.6, 2.9), title)


def iris_spikes(ax, n_blades=7, title=None):
    """Sketch of which spike comes from which blade (notebook 612, sunstars): each
    straight edge of the iris (left) diffracts light into a streak along its
    normal, in both directions (right, same colours). For an odd number of
    blades no two edges are parallel and the iris makes 2 n spikes; for an
    even number opposite edges are parallel, their streaks fall on top of
    each other, and there are n spikes.

    Parameters
    ----------
    ax : matplotlib Axes
    n_blades : int, optional
    title : str, optional
    """

    mp = _patches()
    N = int(n_blades)
    h = 0.9
    v = _iris_outline(N, h, rotation=0.0)
    z0 = -1.6
    ax.add_patch(mp.Polygon(v + [z0, 0.0], closed=True, facecolor="#fff6dc", edgecolor="none",
                            zorder=2))
    for j in range(N):
        a, b = v[j - 1], v[j]
        c = SPIKE_COLORS[j % N % len(SPIKE_COLORS)] if N % 2 else SPIKE_COLORS[j % (N//2)]
        ax.plot([z0 + a[0], z0 + b[0]], [a[1], b[1]], color=c, lw=3, solid_capstyle="round",
                zorder=3)
        phi = 2*np.pi*j/N
        m = 0.5*(a + b)
        arrow(ax, z0 + m[0], m[1], z0 + m[0] + 0.35*np.cos(phi), m[1] + 0.35*np.sin(phi), color=c)
        _star(ax, 1.9, 0.0, [phi, phi + np.pi], 1.1, color=c, lw=2.2, alpha=0.85)
    ax.add_patch(mp.Circle((1.9, 0.0), 0.1, color=ILLUMINATION, zorder=4))
    n_spikes = N if N % 2 == 0 else 2*N
    label(ax, z0, -1.45, "iris, {} blades".format(N), fontsize=9)
    label(ax, 1.9, -1.45, "{} spikes".format(n_spikes), fontsize=9)
    _finish(ax, (-3.0, 3.3), (-1.7, 1.4), title)


def rounded_iris(ax, title=None):
    """Sketch of an iris with rounded blades (notebook 612, sunstars): every blade edge
    is an arc of radius rho (dashed circles); the opening is where all the
    disks overlap, a circle of radius rho at the opening the blades are made
    for and a polygon with bulged sides when closed further (left; straight
    blades dotted). A rounded edge has a range of normals, about L/rho wide,
    so its streak spreads into a fan (right) that fades faster than the
    spike of a straight edge.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    N, h, rho = 9, 0.9, 3.0
    z0 = -1.7
    v = _iris_outline(N, h, rho, rotation=0.0)
    vs = _iris_outline(N, h, rotation=0.0)
    for j in (0, 3, 6):
        phi = 2*np.pi*j/N
        c = -(rho - h)*np.array([np.cos(phi), np.sin(phi)])
        ax.add_patch(mp.Arc((z0 + c[0], c[1]), 2*rho, 2*rho, theta1=np.degrees(phi) - 13,
                            theta2=np.degrees(phi) + 13, edgecolor="0.4", lw=1.0, ls="--", zorder=3))
        ax.plot([z0, z0 + 1.15*np.cos(phi)], [0, 1.15*np.sin(phi)], color="0.55", lw=0.6, ls="--", zorder=3)
    ax.add_patch(mp.Polygon(v + [z0, 0.0], closed=True, facecolor="#fff6dc", edgecolor=METAL, lw=1.6,
                            zorder=2))
    ax.add_patch(mp.Polygon(vs + [z0, 0.0], closed=True, facecolor="none", edgecolor="0.4", lw=0.8,
                            ls=":", zorder=3))
    L = 2*np.hypot(*v[0])*np.sin(np.pi/N)
    fan = np.degrees(L/rho)
    for j in range(N):
        phi = np.degrees(2*np.pi*j/N)
        for d in (0, 180):
            ax.add_patch(mp.Wedge((2.0, 0.0), 1.15, phi + d - fan/2, phi + d + fan/2,
                                  facecolor=ILLUMINATION, alpha=0.35, edgecolor="none", zorder=2))
        _star(ax, 2.0, 0.0, [np.radians(phi), np.radians(phi) + np.pi], 0.55, color=ILLUMINATION,
              lw=1.5)
    ax.add_patch(mp.Circle((2.0, 0.0), 0.1, color=ILLUMINATION, zorder=4))
    label(ax, z0, -1.85, "rounded blades: arcs of radius rho (dashed)", fontsize=8)
    label(ax, 2.0, -1.85, "spikes fade into fans ~ L/rho wide", fontsize=8)
    _finish(ax, (-3.6, 3.7), (-2.1, 1.75), title)


def iris_stop_down(ax, title=None):
    """Sketch of an iris with rounded blades being stopped down (notebook
    612, sunstars): round at the opening the blades are made for (here f/2.8), with
    corners and nearly straight sides at f/8 and f/16, where the arcs are
    long compared to the opening; and the star grows: its spikes reach out
    the farther, the smaller the opening.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    N, rho = 9, 1.0
    for z, f_number, spikes in ((-2.6, 2.8, 0.0), (0.0, 8, 0.55), (2.6, 16, 0.8)):
        h0 = rho*2.8/f_number
        # area of the rounded opening, scaled to that of a circle of diameter f/N
        v = _iris_outline(N, h0, rho, rotation=np.pi/2)
        ax.add_patch(mp.Circle((z, 0.0), 1.05, facecolor="0.3", edgecolor="none", zorder=1))
        ax.add_patch(mp.Polygon(v + [z, 0.0], closed=True, facecolor="#fff6dc", edgecolor="none",
                                zorder=2))
        label(ax, z, -1.3, "f/{:g}".format(f_number), fontsize=10)
        if spikes:
            _star(ax, z, 1.95, np.pi/2 + np.pi/N + 2*np.pi*np.arange(2*N)/(2*N), spikes,
                  color=ILLUMINATION, lw=1.4)
        ax.add_patch(mp.Circle((z, 1.95), 0.12 + 0.05*(f_number > 3), color=ILLUMINATION, alpha=0.9,
                               zorder=4))
    label(ax, -3.9, 1.95, "star", fontsize=9, ha="left")
    label(ax, -3.9, 0.0, "iris", fontsize=9, ha="left")
    _finish(ax, (-4.0, 3.8), (-1.55, 2.9), title)


def sunstar_scene(ax, title=None):
    """Sketch of a sunstar (notebook 612, sunstars): the Sun, 0.53 deg across, is imaged
    by a wide angle lens stopped down to a small iris as a disk a few
    hundred micrometres across, far brighter than the rest of the scene
    (about 10^5 times the white of a sunlit page); the diffraction streaks
    of the iris edges are faint copies of that disk, and those parts of
    them that are still brighter than the white level make the star.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    ax.add_patch(mp.Circle((-3.4, 0.0), 0.45, color="#ffd23f", zorder=3))
    for a in np.linspace(0, 2*np.pi, 12, endpoint=False):
        ax.plot([-3.4 + 0.55*np.cos(a), -3.4 + 0.75*np.cos(a)], [0.55*np.sin(a), 0.75*np.sin(a)],
                color="#ffd23f", lw=1.5)
    label(ax, -3.4, -0.95, "Sun, 0.53 deg", fontsize=8)
    for y in np.linspace(-0.6, 0.6, 5):
        ax.plot([-2.5, 0.0, 2.4], [y, y, 0.0], color=ILLUMINATION, lw=1.0, alpha=0.8, zorder=2)
    lens(ax, 0.0, 0.9, thickness=0.22)
    stop(ax, 0.25, 0.9, openings=((0.0, 0.3),), text="iris at f/16", text_y=-1.05)
    detector(ax, 2.4, 0.9, text="sensor", text_y=-1.05)
    _star(ax, 3.6, 0.0, np.pi/2 + np.pi/7 + 2*np.pi*np.arange(14)/14, 0.7, color=ILLUMINATION,
          lw=1.8)
    ax.add_patch(mp.Circle((3.6, 0.0), 0.2, color="#fff2b0", ec=ILLUMINATION, zorder=4))
    arrow(ax, 2.5, 0.0, 3.3, 0.0, color="0.4")
    label(ax, 3.6, 0.95, "image: disk + spikes", fontsize=8)
    _finish(ax, (-4.3, 4.5), (-1.35, 1.15), title)


GHOST_COLOR = "#8e5ba8"


def ghost_reflections(ax, title=None):
    """Sketch of a ghost path in a camera lens (notebook 613, flare and ghosts): most of the
    light passes the lens to its image on the sensor; a little is reflected
    at a surface j, travels back, is reflected forward again at an earlier
    surface i and reaches the sensor as a second, out-of-focus image, the
    ghost. Every pair i < j of reflecting surfaces (and the sensor) makes
    one.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    zs = (-1.6, -0.2, 1.2)
    for z in zs:
        lens(ax, z, 1.0, thickness=0.3)
    stop(ax, 0.5, 1.0, openings=((0.0, 0.7),))
    detector(ax, 3.6, 1.1, text="sensor", text_y=-1.3)
    for y in (0.6, -0.6):
        ax.plot([-3.2, -1.6, 3.6], [y, y, 0.0], color=ILLUMINATION, lw=1.4, alpha=0.9, zorder=2)
    # the ghost: forward to j (rear lens), back to i (front lens), forward again
    y0 = 0.45
    zj, zi = zs[2] + 0.15, zs[0] - 0.15
    ax.plot([-3.2, zj], [y0, y0*0.62], color=GHOST_COLOR, lw=1.3, zorder=3)
    ax.plot([zj, zi], [y0*0.62, 0.95*y0], color=GHOST_COLOR, lw=1.3, ls="--", zorder=3)
    ax.plot([zi, 3.6], [0.95*y0, -0.95], color=GHOST_COLOR, lw=1.3, zorder=3)
    arrow(ax, 0.5*(zj + zi) + 0.3, 0.5*(0.62 + 0.95)*y0 + 0.02, 0.5*(zj + zi) - 0.3,
          0.5*(0.62 + 0.95)*y0 + 0.05, color=GHOST_COLOR)
    ax.plot([zj], [y0*0.62], "o", color=GHOST_COLOR, ms=4, zorder=4)
    ax.plot([zi], [0.95*y0], "o", color=GHOST_COLOR, ms=4, zorder=4)
    label(ax, zj + 0.1, -1.25, "reflection\nat j", fontsize=8, color=GHOST_COLOR)
    label(ax, zi - 0.1, -1.25, "reflection\nat i < j", fontsize=8, color=GHOST_COLOR)
    label(ax, 4.45, 0.0, "image", fontsize=8, ha="left")
    label(ax, 4.45, -0.85, "ghost", fontsize=8, ha="left", color=GHOST_COLOR)
    _finish(ax, (-3.4, 5.4), (-1.6, 1.3), title)


def ar_coating_layers(ax, title=None):
    """Sketch of an antireflection coating (notebook 613, flare and ghosts): thin films on the
    glass, each a fraction of a wavelength thick; the weak reflections at
    their interfaces come back with phases that nearly cancel, over a band
    of wavelengths for a multilayer. A ghost is reflected twice, so it
    scales with the square of the reflectance.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    layers = (("MgF$_2$, n = 1.38", "#e8f2fa", 0.35), ("ZrO$_2$, n = 2.05", "#b9d4ea", 0.45),
              ("Al$_2$O$_3$, n = 1.63", "#d4e5f2", 0.55))
    y = 0.0
    for name, col, h in layers:
        ax.add_patch(mp.Rectangle((-2.0, y - h), 4.0, h, facecolor=col, edgecolor=EDGE, lw=0.8))
        label(ax, 2.15, y - h/2, name, fontsize=8, ha="left")
        y -= h
    ax.add_patch(mp.Rectangle((-2.0, y - 0.9), 4.0, 0.9, facecolor=GLASS, edgecolor=EDGE, lw=0.8))
    label(ax, 2.15, y - 0.45, "glass, n = 1.69", fontsize=8, ha="left")
    ax.plot([-1.8, -0.9], [1.3, 0.0], color=ILLUMINATION, lw=1.6)
    ax.plot([-0.9, -0.55, -0.25, 0.05], [0.0, -0.35, -0.8, -1.35], color=ILLUMINATION, lw=1.4)
    ax.plot([0.05, 0.35], [-1.35, -2.25], color=ILLUMINATION, lw=1.4)
    for zr, yr, ls in ((-0.9, 0.0, "-"), (-0.55, -0.35, "--"), (-0.25, -0.8, "--"), (0.05, -1.35, "--")):
        ax.plot([zr, zr + 0.9 - 0.4*yr], [yr, 1.3], color=GHOST_COLOR, lw=1.0, ls=ls, alpha=0.8)
    label(ax, 0.6, 1.45, "reflected waves interfere\n(nearly cancel)", fontsize=8, color=GHOST_COLOR)
    label(ax, -1.9, 1.45, "light", fontsize=8, ha="left")
    _finish(ax, (-2.3, 4.4), (-2.5, 1.9), title)


def ghost_focus(ax, title=None):
    """Sketch of the paraxial ghost analysis (notebook 613, flare and ghosts): a beam of height
    y_in through a ghost path ends as a blur of radius abs(a) y_in on the
    sensor. A ghost focused near the sensor (a close to 0, top) piles its
    light into a small, bright spot; a ghost focused far from it (bottom)
    spreads the light thin. The ghost irradiance is R_i R_j T/a**2 times the
    irradiance of the source at the lens, whatever the aperture.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    for z0, a, txt in ((0.0, 0.05, "near-focused ghost:\nsmall and bright"),
                       (6.2, 0.42, "defocused ghost:\nlarge and faint")):
        lens(ax, z0 - 1.0, 0.75, thickness=0.22)
        detector(ax, z0 + 3.0, 0.8, text="sensor", text_y=-0.95)
        for y in (0.6, -0.6):
            ax.plot([z0 - 2.4, z0 - 1.0, z0 + 3.0], [y, y, a*np.sign(y)], color=GHOST_COLOR, lw=1.2)
        ax.add_patch(_patches().Rectangle((z0 + 3.1, -a), 0.16, 2*a, facecolor=GHOST_COLOR,
                                          alpha=min(1.0, 0.05/a), edgecolor="none"))
        label(ax, z0 + 0.6, 1.05, txt, fontsize=8)
    arrow(ax, -2.2, 0.0, -2.2, 0.6, style="<->", color="0.3", text="y$_{in}$", text_pos=(-2.55, 0.3))
    arrow(ax, 9.55, 0.0, 9.55, 0.42, style="<->", color="0.3")
    label(ax, 9.7, 0.21, "|a| y$_{in}$", fontsize=8, ha="left")
    _finish(ax, (-2.9, 10.6), (-1.3, 1.5), title)


def flare_scene(ax, title=None):
    """Sketch of where ghosts appear (notebook 613, flare and ghosts): for a centred lens, every
    ghost of a bright source lies on the line through the source's image and
    the centre of the frame, on either side of the centre, as copies of the
    iris (when the ghost path passes the stop) of different sizes and
    brightness.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    ax.add_patch(mp.Rectangle((-3.6, -2.4), 7.2, 4.8, facecolor="0.12", edgecolor="0.3", zorder=1))
    sx, sy = -2.2, 1.5
    ax.plot([sx, -sx*1.3], [sy, -sy*1.3], color="0.6", lw=0.8, ls=":", zorder=2)
    ax.add_patch(mp.Circle((sx, sy), 0.22, color="#fff2b0", zorder=5))
    for t, r, a in ((-0.35, 0.18, 0.7), (0.25, 0.55, 0.35), (0.6, 0.3, 0.55), (0.9, 0.8, 0.2),
                    (1.15, 0.12, 0.9)):
        v = _iris_outline(7, r, rotation=np.pi/2)
        ax.add_patch(mp.Polygon(v + [-sx*t, -sy*t], closed=True, facecolor=GHOST_COLOR, alpha=a,
                                edgecolor="none", zorder=3))
    ax.plot([0], [0], "+", color="0.8", ms=8, zorder=4)
    label(ax, sx, sy + 0.45, "Sun", fontsize=8, color="0.9")
    label(ax, 0.0, -2.75, "ghosts on the line through the Sun and the centre", fontsize=8)
    _finish(ax, (-3.8, 3.8), (-3.0, 2.6), title)


BAYER_COLORS = {"R": "#d6604d", "G": "#5aa469", "B": "#2a7ab9"}


def pixel_sampling(ax, title=None):
    """Sketch of sampling by pixels (notebook 610, the sensor): each pixel integrates the
    irradiance over its aperture and reports one value; a pattern finer than
    two pixels per period (above the Nyquist frequency 1/2p) gives the same
    values as a coarser one, its alias.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    n, f = 10, 0.8                       # pixels, frequency in cycles per pixel
    for k in range(n):
        ax.add_patch(mp.Rectangle((k, -1.6), 0.96, 0.35, facecolor=GLASS, edgecolor=EDGE, lw=0.8))
    x = np.linspace(0, n, 800)
    ax.plot(x, 0.6*np.cos(2*np.pi*f*x), color=IMAGING, lw=1.3)
    xc = np.arange(n) + 0.5
    vals = 0.6*np.cos(2*np.pi*f*xc)*np.sinc(f)
    ax.plot(x, 0.6*np.sinc(f)*np.cos(2*np.pi*(1 - f)*x), color=STRAY, lw=1.2, ls="--")
    ax.plot(xc, vals, "o", color=STRAY, ms=5, zorder=4)
    for k in range(n):
        ax.plot([xc[k], xc[k]], [vals[k], -1.25], color="0.75", lw=0.6, ls=":")
    label(ax, 0.0, -1.95, "pixels, pitch p", fontsize=8, ha="left")
    label(ax, n + 0.2, 0.6, "image: 0.8 cycles per pixel", fontsize=8, ha="left", color=IMAGING)
    label(ax, n + 0.2, -0.2, "pixel values = alias:\n0.2 cycles per pixel", fontsize=8, ha="left",
          color=STRAY)
    _finish(ax, (-0.3, n + 4.2), (-2.2, 1.0), title)


def bayer_cfa(ax, title=None):
    """Sketch of the Bayer colour filter array (notebook 610, the sensor): left, the
    mosaic of red, green and blue filters (RGGB); right, its frequency plane:
    luminance at the centre, the chrominance R - B on the carriers
    (1/2p, 0) and (0, 1/2p), and G - (R + B)/2 on the corners (1/2p, 1/2p),
    where fine grey detail turns into false colour.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    pat = ("RG", "GB")
    for i in range(6):
        for j in range(6):
            c = pat[i % 2][j % 2]
            ax.add_patch(mp.Rectangle((j*0.5, 2.5 - i*0.5), 0.46, 0.46, facecolor=BAYER_COLORS[c],
                                      edgecolor="white", lw=0.5, alpha=0.85))
    label(ax, 1.5, -0.35, "RGGB mosaic, pitch p", fontsize=8)
    cx, cy, q = 6.3, 1.5, 1.2
    ax.add_patch(mp.Rectangle((cx - q, cy - q), 2*q, 2*q, facecolor="none", edgecolor="0.5", lw=0.8,
                              ls="--"))
    ax.plot([cx - 1.6, cx + 1.6], [cy, cy], color="0.6", lw=0.6)
    ax.plot([cx, cx], [cy - 1.6, cy + 1.6], color="0.6", lw=0.6)
    ax.add_patch(mp.Circle((cx, cy), 0.35, color="0.45", alpha=0.6))
    label(ax, cx + 0.05, cy + 0.55, "luminance", fontsize=7.5)
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ax.add_patch(mp.Circle((cx + sx*q, cy + sy*q), 0.2, color="#b04a9a", alpha=0.75))
    for sx in (1, -1):
        for sy in (1, -1):
            ax.add_patch(mp.Circle((cx + sx*q, cy + sy*q), 0.2, color=BAYER_COLORS["G"], alpha=0.75))
    label(ax, cx + q + 0.3, cy - 0.3, "R - B", fontsize=7.5, ha="left", color="#b04a9a")
    label(ax, cx + q + 0.3, cy + q + 0.1, "G - (R+B)/2", fontsize=7.5, ha="left", color=BAYER_COLORS["G"])
    label(ax, cx, cy - q - 0.45, "frequency plane: Nyquist square 1/2p", fontsize=8)
    _finish(ax, (-0.2, 9.2), (-0.7, 3.3), title)


def olpf_plates(ax, title=None):
    """Sketch of a birefringent optical low pass filter (notebook 610, the sensor): the
    first plate splits a ray into an ordinary ray and an extraordinary ray
    displaced by d; a quarter wave plate turns both linear polarizations
    into circular ones, so that the second plate, its optic axis turned by
    90 degrees, splits each again: four spots on a square of side d.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    plates = ((0.0, 1.0, "plate 1:\nsplit in y"), (1.4, 0.35, "λ/4"), (2.15, 1.0, "plate 2:\nsplit in x"))
    for z, w, txt in plates:
        ax.add_patch(mp.Rectangle((z, -0.9), w, 2.1, facecolor=GLASS, edgecolor=EDGE, lw=0.8))
        label(ax, z + w/2, -1.25, txt, fontsize=8, va="top")
    for k in range(4):
        ax.plot([0.15 + 0.2*k, 0.35 + 0.2*k], [0.85, 1.05], color=EDGE, lw=0.6)
    label(ax, 0.5, 1.35, "optic axis at 45°", fontsize=7.5)
    ax.plot([2.65], [1.0], "o", mfc="none", mec=EDGE, ms=7)
    ax.plot([2.65], [1.0], ".", color=EDGE, ms=3)
    ax.plot([-1.0, 0.0], [0.0, 0.0], color=ILLUMINATION, lw=1.6)
    ax.plot([0.0, 1.0, 3.15, 4.0], [0.0, 0.0, 0.0, 0.0], color=ILLUMINATION, lw=1.4)
    ax.plot([0.0, 1.0, 3.15, 4.0], [0.0, 0.55, 0.55, 0.55], color=STRAY, lw=1.4)
    label(ax, 4.1, 0.0, "o", fontsize=8, ha="left", color=ILLUMINATION)
    label(ax, 4.1, 0.55, "e", fontsize=8, ha="left", color=STRAY)
    arrow(ax, 3.75, 0.0, 3.75, 0.55, style="<->", color="0.3")
    label(ax, 3.6, 0.28, "d", fontsize=8, ha="right")
    # front view of the four spots
    cx, cy, d = 5.6, 0.0, 0.55
    ax.add_patch(mp.Rectangle((cx - 0.5, cy - 0.5), 1.6, 1.6, facecolor="0.97", edgecolor="0.6", lw=0.6))
    for dx in (0, d):
        for dy in (0, d):
            ax.add_patch(mp.Circle((cx + dx, cy + dy), 0.12, color=GHOST_COLOR, alpha=0.85))
    label(ax, cx + 0.3, cy - 0.8, "four spots, 1/4 each", fontsize=8)
    _finish(ax, (-1.1, 7.0), (-1.9, 1.6), title)


def microlens_pixels(ax, title=None):
    """Sketch of pixels with microlenses (notebook 610, the sensor): each microlens images
    the exit pupil of the camera lens onto the photodiode below the colour
    filter. For light from the centre of the frame (left) the image lands
    on the photodiode; for a large chief ray angle (right) it walks off,
    the pixel loses light and some of it reaches the neighbour (crosstalk).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    cols = ("G", "R", "G", "R")
    for k, c in enumerate(cols):
        x0 = 2.0*k
        ax.add_patch(mp.Rectangle((x0, 0.0), 2.0, 0.35, facecolor=BAYER_COLORS[c], alpha=0.6,
                                  edgecolor="white", lw=0.5))
        th = np.linspace(0, np.pi, 50)
        ax.fill(x0 + 1.0 + 1.0*np.cos(th), 0.35 + 0.45*np.sin(th), facecolor=GLASS, edgecolor=EDGE,
                lw=0.8)
        ax.add_patch(mp.Rectangle((x0, -3.0), 2.0, 3.0, facecolor="#eef3f7", edgecolor="none"))
        ax.add_patch(mp.Rectangle((x0 + 0.5, -3.3), 1.0, 0.3, facecolor="0.3", edgecolor="none"))
        for y in (-1.0, -2.0):
            ax.add_patch(mp.Rectangle((x0 - 0.15, y), 0.3, 0.15, facecolor="0.65", edgecolor="none"))
    label(ax, 8.2, -3.15, "photodiodes", fontsize=8, ha="left")
    label(ax, 8.2, 0.2, "colour filters", fontsize=8, ha="left")
    label(ax, 8.2, 0.85, "microlenses", fontsize=8, ha="left")
    label(ax, 8.2, -1.5, "metal wiring", fontsize=8, ha="left")
    # on axis: converge onto the photodiode of pixel 0
    for x in (0.25, 1.0, 1.75):
        ax.plot([x, x, 1.0 + 0.4*(x - 1.0)], [1.9, 0.5, -3.0], color=ILLUMINATION, lw=1.0)
    # oblique: chief ray angle, focus walks off towards the neighbour
    sh = 1.0
    for x in (4.25, 5.0, 5.75):
        ax.plot([x - 0.8, x, 5.0 + sh + 0.4*(x - 5.0)], [1.9, 0.5, -3.0], color=STRAY, lw=1.0)
    label(ax, 1.0, 2.2, "centre of frame", fontsize=8)
    label(ax, 4.6, 2.2, "large chief ray angle", fontsize=8, color=STRAY)
    _finish(ax, (-0.3, 10.6), (-3.6, 2.5), title)


FOCUS_COLOR = "#5aa469"


def depth_of_field(ax, title=None):
    """Sketch of the depth of field (notebook 614, depth of field and tilt-shift): a lens focused on a point
    images a nearer point behind the sensor and a farther point in front of
    it; on the sensor both are disks. As long as the disks are smaller than
    the acceptable circle of confusion c, the points look sharp.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    zl, zs, D = 0.0, 3.0, 0.7
    lens(ax, zl, 0.85, thickness=0.25)
    detector(ax, zs, 0.75, text="sensor", text_y=-1.05)
    for zo, zi, col, txt in ((-5.0, 3.0, "0.3", "focused"), (-3.4, 3.65, STRAY, "near"),
                             (-7.5, 2.55, IMAGING, "far")):
        for y in (D, -D):
            ax.plot([zo, zl, zi], [0.0, y, 0.0], color=col, lw=1.0, alpha=0.9)
            if zi > zs:
                pass
            else:
                ax.plot([zi, zs], [0.0, -y*(zs - zi)/(zi - zl)], color=col, lw=1.0, alpha=0.9)
        ax.plot([zo], [0.0], "o", color=col, ms=4)
        label(ax, zo, 0.25, txt, fontsize=8, color=col)
    arrow(ax, -3.4, -1.1, -7.5, -1.1, style="<->", color=FOCUS_COLOR)
    label(ax, -5.45, -1.35, "depth of field", fontsize=8, color=FOCUS_COLOR)
    arrow(ax, zs + 0.35, -0.12, zs + 0.35, 0.12, style="<->", color="0.3")
    label(ax, zs + 0.5, 0.0, "c", fontsize=9, ha="left")
    _finish(ax, (-8.0, 4.4), (-1.6, 1.2), title)


def defocus_and_diffraction(ax, title=None):
    """Sketch of the optimum aperture (notebook 614, depth of field and tilt-shift): a point a little out of
    focus gives a geometric blur that shrinks as the aperture closes (the
    cone narrows), while the Airy disk of diffraction grows; their sum is
    smallest where the two are about equal.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    for z0, D, txt in ((0.0, 0.8, "wide open: large blur,\nsmall Airy disk"),
                       (5.2, 0.25, "stopped down: small blur,\nlarge Airy disk")):
        lens(ax, z0, 0.9, thickness=0.22)
        stop(ax, z0 + 0.3, 0.9, openings=((0.0, D),))
        zf, zs = z0 + 3.0, z0 + 3.6
        for y in (D, -D):
            ax.plot([z0 + 0.3, zf, zs], [y, 0.0, -y*0.6/2.7], color=ILLUMINATION, lw=1.0)
        detector(ax, zs, 0.6)
        ax.add_patch(mp.Ellipse((zs + 0.25, 0.0), 0.08, 2*D*0.6/2.7, color=ILLUMINATION, alpha=0.8))
        a = 0.05/D
        ax.add_patch(mp.Ellipse((zs + 0.42, 0.0), 0.08, 2*a, color=STRAY, alpha=0.8))
        label(ax, z0 + 1.7, 1.15, txt, fontsize=8)
    label(ax, 9.25, -0.85, "geometric blur", fontsize=7.5, color=ILLUMINATION, ha="right")
    label(ax, 9.25, -1.05, "Airy disk", fontsize=7.5, color=STRAY, ha="right")
    _finish(ax, (-0.6, 9.6), (-1.25, 1.55), title)


def scheimpflug_hinge(ax, title=None):
    """Sketch of a tilted lens (notebook 614, depth of field and tilt-shift), side view: the sensor plane,
    the lens plane and the plane of sharp focus meet in one line (the
    Scheimpflug line); the plane of focus also passes through the hinge
    line, where the front focal plane of the lens meets the plane through
    the lens parallel to the sensor, J = f/sin(tilt) below the lens.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    tilt = np.radians(25.0)
    f, v = 1.6, 1.9
    n = np.array([np.sin(tilt), np.cos(tilt)])          # (y, z) of the lens axis
    lp = np.array([np.cos(tilt), -np.sin(tilt)])        # along the lens plane (y, z)
    J = f/np.sin(tilt)
    yS = -v/np.tan(tilt)
    ax.plot([v, v], [yS - 0.4, 1.4], color="0.25", lw=2.2)
    label(ax, v + 0.15, 1.25, "sensor", fontsize=8, ha="left")
    t = np.array([-(abs(yS) + 0.5)/np.cos(tilt), 1.5])
    ax.plot(t*lp[1], t*lp[0], color=EDGE, lw=0.9, ls="--")
    ax.add_patch(_patches().Ellipse((0, 0), 0.22, 1.9, angle=np.degrees(tilt), facecolor=GLASS,
                                    edgecolor=EDGE, lw=1))
    label(ax, -0.75, 1.55, "lens plane", fontsize=8, color=EDGE, ha="right")
    c0 = -f*n
    t2 = np.array([-(J + 0.6)/np.cos(tilt), 1.6])
    ax.plot(c0[1] + t2*lp[1], c0[0] + t2*lp[0], color=ILLUMINATION, lw=1.0, ls=":")
    label(ax, -2.6, 1.05, "front focal plane", fontsize=8, color=ILLUMINATION, ha="right")
    ax.plot([0, 0], [-J - 0.5, 1.4], color="0.6", lw=0.8, ls="-.")
    label(ax, 0.15, 1.75, "parallel to the sensor", fontsize=8, color="0.45", ha="left")
    zz = np.array([-10.0, v])
    yy = -J + (yS + J)/v*zz
    ax.plot(zz, yy, color=FOCUS_COLOR, lw=2)
    label(ax, -7.5, -J + (yS + J)/v*(-7.5) + 0.35, "plane of sharp focus", fontsize=8.5, color=FOCUS_COLOR)
    ax.plot([0], [-J], "o", color="k", ms=5)
    label(ax, -0.2, -J - 0.4, "hinge line", fontsize=8, ha="right")
    ax.plot([v], [yS], "o", color="k", ms=5)
    label(ax, v + 0.2, yS - 0.15, "Scheimpflug line", fontsize=8, ha="left")
    arrow(ax, 0.3, 0.0, 0.3, -J, style="<->", color="0.3")
    label(ax, 0.45, -J/2 - 0.3, "J = f/sin(tilt)", fontsize=8, ha="left")
    _finish(ax, (-10.3, 4.6), (yS - 0.8, 2.0), title)


def dof_wedge(ax, title=None):
    """Sketch of the depth of field of a tilted lens (notebook 614, depth of field and tilt-shift): the near
    and far limits are planes through the hinge line too, so that the zone
    of sharp focus is a wedge, about J high above and below the plane of
    focus at the hyperfocal distance H; tall objects near the camera leave
    it.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    J, H, h = 1.0, 6.0, 1.0
    ax.plot([0.3, 0.3], [-0.35, 0.35], color="0.25", lw=2.0)
    ax.add_patch(mp.Ellipse((0.0, 0.0), 0.12, 0.6, angle=-8, facecolor=GLASS, edgecolor=EDGE))
    z = np.array([0.0, -11.0])
    ax.fill_between(z, -h + J/H*z, -h - J/H*z, color=FOCUS_COLOR, alpha=0.18, lw=0)
    ax.plot(z, -h + 0*z, color=FOCUS_COLOR, lw=2)
    ax.plot(z, -h - J/H*z, color=FOCUS_COLOR, lw=0.8, ls="--")
    ax.plot(z, -h + J/H*z, color=FOCUS_COLOR, lw=0.8, ls="--")
    ax.plot([-11.5, 0.6], [-h, -h], color="0.35", lw=0.8)
    ax.plot([0], [-h], "o", color="k", ms=4)
    label(ax, 0.2, -h - 0.25, "hinge", fontsize=8, ha="left")
    arrow(ax, -H, -h, -H, -h + J, style="<->", color="0.3")
    label(ax, -H + 0.15, -h + 0.5, "J", fontsize=9, ha="left")
    ax.plot([-H, -H], [-h - 0.05, -h - 1.25], color="0.6", lw=0.6, ls=":")
    label(ax, -H, -h - 1.45, "hyperfocal distance H", fontsize=8)
    for zp, hp in ((-2.0, 1.5), (-8.5, 1.5)):
        ax.add_patch(mp.Rectangle((zp - 0.1, -h), 0.2, hp, facecolor=STRAY, alpha=0.75, edgecolor="none"))
    label(ax, -2.0, -h + 1.75, "top of a near post\nleaves the wedge", fontsize=7.5, color=STRAY)
    label(ax, -10.5, -h + 0.35, "ground in focus", fontsize=8, color=FOCUS_COLOR, ha="left")
    _finish(ax, (-11.8, 1.2), (-h - 1.8, 1.0), title)


VIEW_COLORS = ("#d62728", "#5aa469", "#2a7ab9")


def _plenoptic_parts(ax, n_lenslets=5, h=1.0, z_mla=2.0, gap=0.5, labels=True):
    """Main lens, microlens array and sensor of the plenoptic sketches;
    returns the lenslet centres."""

    lens(ax, 0.0, 0.85, thickness=0.18)
    centres = lenslet_array(ax, z_mla, h, n_lenslets)
    zs = z_mla + gap
    ax.plot([zs, zs], [-h, h], color="0.3", lw=2.5, solid_capstyle="butt")
    if labels:
        label(ax, 0.0, -1.1, "main lens", fontsize=8)
        label(ax, z_mla, h + 0.15, "microlenses", fontsize=8)
        label(ax, zs + 0.1, -h - 0.2, "sensor", fontsize=8, ha="left")
    return centres


def _plenoptic_ray(ax, zo, yo, u, f, z_mla, gap, centres, color, lw=1.0, ls="-", pixel=True):
    """Ray from an object point (zo, yo) through the main lens (focal length
    f, at z = 0) at the height u, to the microlens array and the sensor;
    marks the pixel it lands on. Returns (x on the array, x on the sensor)."""

    so = -zo
    vi = 1/(1/f - 1/so)
    yi = -yo*vi/so
    x = u + (yi - u)*z_mla/vi
    pitch = centres[1] - centres[0]
    c = centres[np.argmin(np.abs(centres - x))]
    xs = c + gap*(x - u)/z_mla
    ax.plot([zo, 0.0, z_mla, z_mla + gap], [yo, u, x, xs], color=color, lw=lw, ls=ls, alpha=0.9)
    if pixel:
        ax.add_patch(_patches().Rectangle((z_mla + gap + 0.02, xs - pitch/8), 0.12, pitch/4,
                                          facecolor=color, edgecolor="none", zorder=4))
    return x, xs


def plenoptic_camera(ax, title=None):
    """Sketch of a plenoptic camera (notebook 616, light field camera): a microlens array in the
    image plane of the main lens and a sensor one microlens focal length
    behind it. Light from an object point in focus meets on one microlens,
    which spreads it over the pixels behind it by direction: each pixel
    sees one part of the main lens aperture (reversed). The microlens
    gives the position x, the pixel under it the aperture position u.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f, z_mla, gap = 1/(1/3.2 + 1/2.0), 2.0, 0.5
    centres = _plenoptic_parts(ax, z_mla=z_mla, gap=gap)
    for u, col in zip((0.75, 0.0, -0.75), VIEW_COLORS):
        _plenoptic_ray(ax, -3.2, 0.0, u, f, z_mla, gap, centres, col)
    ax.plot([-3.2], [0.0], "o", color="k", ms=4)
    label(ax, -3.2, 0.3, "object point\nin focus", fontsize=8)
    label(ax, 0.12, 0.85, "u", fontsize=9, ha="left", color=VIEW_COLORS[0])
    label(ax, z_mla + gap + 0.35, 0.0, "one pixel for each\npart of the aperture", fontsize=8,
          ha="left")
    label(ax, z_mla - 0.15, 0.62, "x", fontsize=9, ha="right")
    _finish(ax, (-3.7, 4.3), (-1.3, 1.3), title)


def subaperture_parallax(ax, title=None):
    """Sketch of sub-aperture views (notebook 616, light field camera): the pixels at the same
    place under every microlens see the scene through the same part of
    the aperture, they form one view. A point in focus (grey) is seen by
    all views on the same microlens; a point out of focus (here a near
    one, imaged behind the microlenses) lands on different microlenses in
    the views through the top and the bottom of the aperture: parallax.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f, z_mla, gap = 1/(1/3.2 + 1/2.0), 2.0, 0.5
    centres = _plenoptic_parts(ax, z_mla=z_mla, gap=gap)
    for u in (0.75, -0.75):
        _plenoptic_ray(ax, -3.2, 0.6, u, f, z_mla, gap, centres, "0.6", lw=0.9, pixel=False)
    ax.plot([-3.2], [0.6], "o", color="0.45", ms=4)
    label(ax, -3.2, 0.85, "in focus", fontsize=8, color="0.45")
    for u, col in zip((0.75, -0.75), (VIEW_COLORS[0], VIEW_COLORS[2])):
        _plenoptic_ray(ax, -2.0, 0.0, u, f, z_mla, gap, centres, col)
    ax.plot([-2.0], [0.0], "o", color="k", ms=4)
    label(ax, -2.0, -0.3, "near point", fontsize=8)
    label(ax, z_mla + gap + 0.3, 0.45, "view through the\ntop of the aperture", fontsize=7.5,
          ha="left", color=VIEW_COLORS[0])
    label(ax, z_mla + gap + 0.3, -0.45, "view through the\nbottom of the aperture", fontsize=7.5,
          ha="left", color=VIEW_COLORS[2])
    _finish(ax, (-3.7, 4.6), (-1.3, 1.3), title)


def light_field_refocus(ax, title=None):
    """Sketch of refocusing (notebook 616, light field camera): a far point is imaged in front of
    the microlenses; its rays meet in a virtual image plane and spread
    over several microlenses. Adding up the pixels that these rays reach,
    one from each view at a shifted position, gives the photograph a
    sensor in the virtual plane would have taken: shift and add.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f, z_mla, gap = 1/(1/3.2 + 1/2.0), 2.0, 0.5
    centres = _plenoptic_parts(ax, z_mla=z_mla, gap=gap)
    zo = -8.0
    vi = 1/(1/f - 1/(-zo))
    for u, col in zip((0.75, 0.0, -0.75), VIEW_COLORS):
        _plenoptic_ray(ax, zo, 0.0, u, f, z_mla, gap, centres, col)
    ax.plot([zo], [0.0], "o", color="k", ms=4)
    label(ax, zo, 0.3, "far point", fontsize=8)
    ax.plot([vi, vi], [-0.8, 0.8], color=FOCUS_COLOR, lw=1.5, ls="--")
    label(ax, vi, -1.05, "virtual\nsensor", fontsize=8, color=FOCUS_COLOR)
    label(ax, z_mla + gap + 0.3, 0.0, "add these pixels:\nthe same point\nin every view",
          fontsize=8, ha="left")
    _finish(ax, (-8.5, 4.4), (-1.3, 1.4), title)


def plenoptic_tradeoff(ax, title=None):
    """Sketch of the trade-off of a plenoptic camera (notebook 616, light field camera): the same
    sensor behind few large microlenses (many directions, few positions)
    or many small ones (many positions, few directions).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    h = 1.0
    for z0, n_l, txt in ((0.0, 3, "3 microlenses x 9 pixels:\nfew positions, many directions"),
                         (3.2, 9, "9 microlenses x 3 pixels:\nmany positions, few directions")):
        centres = lenslet_array(ax, z0, h, n_l)
        n_p = 27//n_l
        q = 2*h/27
        for k in range(27):
            ax.add_patch(mp.Rectangle((z0 + 0.5, -h + k*q), 0.15, q, facecolor=VIEW_COLORS[(k % n_p)*3//n_p],
                                      alpha=0.25 + 0.5*((k % n_p) + 0.5)/n_p, edgecolor="white",
                                      lw=0.4))
        p = 2*h/n_l
        for c in centres:
            ax.plot([z0 + 0.04, z0 + 0.5], [c, c - p/2], color="0.6", lw=0.5)
            ax.plot([z0 + 0.04, z0 + 0.5], [c, c + p/2], color="0.6", lw=0.5)
        label(ax, z0 + 0.3, -h - 0.35, txt, fontsize=7.5, va="top")
    _finish(ax, (-1.2, 4.6), (-2.0, 1.2), title)


STAR_COLOR = "#e0a000"
PLANET_COLOR = "#2a7ab9"


def coronagraph_layout(ax, mask="lyot", dm=False, title=None):
    """Sketch of a Lyot-style coronagraph (notebook 904, coronagraphs).

    The telescope (drawn as a lens, its aperture is the entrance pupil)
    focuses the star onto a focal plane mask; a second lens images the pupil
    onto the Lyot stop, and a third lens forms the final image. The mask
    takes the core of the star image out (an occulting disk) or turns it
    into a field that the second lens sends to the rim of the pupil image
    (a vortex); the Lyot stop, slightly smaller than the pupil image,
    blocks this light at the rim. The planet (blue) is focused beside the
    mask and passes.

    Parameters
    ----------
    ax : matplotlib Axes
    mask : str, optional
        "lyot" (an occulting disk) or "vortex" (a spiral phase mask).
    dm : bool, optional
        Draw a deformable mirror in front of the telescope (in a pupil
        plane), as used for the dark hole.
    title : str, optional
    """

    f1, f2, f3 = 3.0, 1.5, 1.5
    z1, zm = 0.0, 3.0
    z2 = zm + f2
    zl = z2 + 1/(1/f2 - 1/(z2 - z1))           # image of the entrance pupil
    z3 = zl + 0.75
    zd = z3 + f3
    lenses = [(z1, f1), (z2, f2), (z3, f3)]
    h = 0.9
    z0 = -1.6
    # the star: on axis, stopped at the mask
    zt, yt = paraxial_ray(lenses[:1], z0, h, 0.0, zm)
    zb, yb = paraxial_ray(lenses[:1], z0, -h, 0.0, zm)
    band(ax, zt, yt, zb, yb, color=STAR_COLOR, alpha=0.25)
    # the planet: off axis, focused beside the mask, passes the Lyot stop
    u0 = 0.075
    zt, yt = paraxial_ray(lenses, z0, 0.62*h - u0*(z1 - z0), u0, zd)
    zb, yb = paraxial_ray(lenses, z0, -0.62*h - u0*(z1 - z0), u0, zd)
    band(ax, zt, yt, zb, yb, color=PLANET_COLOR, alpha=0.18)
    # starlight sent to the rim of the pupil image, blocked by the Lyot stop
    r_img = h*f2/f1
    for sgn in (1, -1):
        for d in (0.0, 0.06):
            y_end = sgn*(r_img + d)
            ax.plot([zm, z2, zl], [0.0, y_end, y_end], color=STRAY, lw=0.9,
                    ls="--", zorder=2)
    lens(ax, z1, 1.05*h, text="telescope\n(entrance pupil)")
    lens(ax, z2, 0.75, text="collimator")
    lens(ax, z3, 0.75, text="camera\nlens")
    if mask == "vortex":
        _spiral_plate(ax, zm - 0.07, 0.35, step=0.14, base=0.04, text="vortex\nphase mask",
                      text_y=-0.62)
    else:
        ax.add_patch(_patches().Rectangle((zm - 0.04, -0.09), 0.08, 0.18, facecolor="k",
                                          edgecolor="none", zorder=5))
        plane(ax, zm, 0.55)
        label(ax, zm, -0.62, "occulting\ndisk", fontsize=9, va="top")
    stop(ax, zl, 0.75, openings=((0, 0.8*r_img),), width=0.06, text="Lyot stop\n(pupil image)",
         text_y=-0.85)
    detector(ax, zd, 0.5, text="final\nimage", width=0.08)
    if dm:
        zdm = -1.05
        yy = np.linspace(-h, h, 41)
        ax.plot(zdm + 0.04*np.sin(9*yy), yy, color="0.25", lw=2.2, zorder=4)
        label(ax, zdm + 0.3, 1.2*h, "deformable mirror", fontsize=8.5, ha="left", va="bottom")
    label(ax, z0 + 0.1, 1.1*h, "star (on axis)", fontsize=8, ha="left", color="#9a6d00")
    label(ax, z0 + 0.1, -1.1*h - 0.05, "planet (off axis)", fontsize=8, ha="left",
          color=PLANET_COLOR)
    label(ax, zl + 0.05, r_img + 0.38, "starlight at the\nrim of the pupil", fontsize=7.5,
          color=STRAY, va="bottom")
    _finish(ax, (z0 - 0.1, zd + 0.4), (-1.6, 1.45), title)


def _mirror_arc(ax, z_vertex, R, y0, y1, color="0.25", lw=3.0, zorder=4):
    """Draw a spherical mirror between the heights y0 and y1 (radius as in
    sphere(): the centre is at z_vertex + R)."""

    yy = np.linspace(y0, y1, 41)
    ax.plot(z_vertex + R - np.sign(R)*np.sqrt(R**2 - yy**2), yy, color=color, lw=lw,
            zorder=zorder)


def _sag(z_vertex, R, y):
    return z_vertex + R - np.sign(R)*np.sqrt(R**2 - y**2)


def telescope_layout(ax, kind="cassegrain", title=None):
    """Sketch of a reflecting telescope (notebook 900, telescope zoo).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : str, optional
        "newtonian": a paraboloid primary and a flat diagonal that sends the
        focus to the side of the tube; "cassegrain": a concave primary with a
        central hole and a convex secondary in front of its focus (classical
        Cassegrain and Ritchey-Chrétien differ only in the conic constants);
        "schmidt": a spherical mirror with an aspheric corrector plate at its
        centre of curvature, on and off axis beams, and the curved focal
        surface (a sphere concentric with the mirror).
    title : str, optional
    """

    h = 1.0
    if kind == "newtonian":
        f = 4.0
        zp = f
        zf = zp - f
        zd = zf + 1.6                     # diagonal, focus sent up to (zd, zd - zf)
        focus = (zd, zd - zf)
        for y in np.linspace(-0.85*h, 0.85*h, 5):
            z_m = zp + y**2/(4*f)
            ax.plot([-0.6, z_m], [y, y], color=STAR_COLOR, lw=1.0, zorder=2)
            # towards the axial focus until the diagonal y = -(z - zd)
            t = (zd - z_m - y)/((zf - z_m) - y)
            zq, yq = z_m + t*(zf - z_m), y - t*y
            ax.plot([z_m, zq, focus[0]], [y, yq, focus[1]], color=STAR_COLOR, lw=1.0, zorder=2)
        yy = np.linspace(-h, h, 41)
        ax.plot(zp + yy**2/(4*f), yy, color="0.25", lw=3, zorder=4)
        mirror(ax, zd, 0.0, 1.0, -np.pi/4)
        ax.plot([-0.6, zp + 0.3], [h + 0.05, h + 0.05], color="0.6", lw=1)
        ax.plot([-0.6, zp + 0.3], [-h - 0.05, -h - 0.05], color="0.6", lw=1)
        ax.plot([focus[0] - 0.25, focus[0] + 0.25], [focus[1], focus[1]], color="0.35", lw=3)
        label(ax, zp + 0.1, -h - 0.25, "paraboloid\nprimary", fontsize=9, va="top")
        label(ax, zd + 0.35, -0.35, "flat\ndiagonal", fontsize=9, ha="left")
        label(ax, focus[0] + 0.35, focus[1], "focus", fontsize=9, ha="left")
        _finish(ax, (-0.8, zp + 0.6), (-1.6, focus[1] + 0.4), title)
    elif kind == "cassegrain":
        f1, m, b = 3.0, 3.0, 0.7
        p = (f1 + b)/(m + 1)
        d = f1 - p
        q = d + b
        R2 = 2*p*q/(q - p)
        zp, zs = d, 0.0
        zf = zp + b
        hs = 1.05*h*p/f1
        hole = 0.18
        for y in (-0.9, -0.62, -0.38, 0.38, 0.62, 0.9):
            z_m = _sag(zp, -2*f1, y)
            ys = y*p/f1
            z_s = _sag(zs, -R2, ys)
            ax.plot([-1.0, z_m], [y, y], color=STAR_COLOR, lw=1.0, zorder=2)
            ax.plot([z_m, z_s, zf], [y, ys, 0.0], color=STAR_COLOR, lw=1.0, zorder=2)
        _mirror_arc(ax, zp, -2*f1, hole, h)
        _mirror_arc(ax, zp, -2*f1, -h, -hole)
        _mirror_arc(ax, zs, -R2, -hs, hs)
        ax.add_patch(_patches().Rectangle((zs - 0.25, -0.03), 0.22, 0.06, facecolor="0.5",
                                          edgecolor="none", zorder=3))
        ax.plot([zf, zf], [-0.25, 0.25], color="0.35", lw=3)
        label(ax, zp, -h - 0.2, "concave primary\n(hole in the centre, the stop)", fontsize=9,
              va="top")
        label(ax, zs, -0.6, "convex\nsecondary", fontsize=9, va="top")
        label(ax, zf, 0.4, "focus", fontsize=9, va="bottom")
        arrow(ax, zp, -0.12, zf, -0.12, text="b", text_pos=((zp + zf)/2, -0.22), fontsize=8,
              style="<->")
        arrow(ax, zs, 0.75, zp, 0.75, text="d", text_pos=((zs + zp)/2, 0.84), fontsize=8,
              style="<->", color="0.45")
        label(ax, -0.9, 1.25, "classical Cassegrain: paraboloid + hyperboloid;\n"
              "Ritchey-Chrétien: two hyperboloids (no coma)", fontsize=8, ha="left",
              va="bottom")
        _finish(ax, (-1.1, zf + 0.5), (-1.6, 1.75), title)
    elif kind == "schmidt":
        f = 2.0
        R = 2*f
        hm = 1.6
        theta = np.radians(7.0)
        for th, color, alpha in ((0.0, STAR_COLOR, 1.0), (theta, PLANET_COLOR, 1.0)):
            fz, fy = f*np.cos(th), f*np.sin(th)
            for y0 in np.linspace(-0.85*h, 0.85*h, 5):
                # ray through the plate at height y0 with the slope tan(th)
                k = np.tan(th)
                # intersection with the sphere z^2 + y^2 = R^2 (centre at the plate)
                a2 = 1 + k**2
                bq = 2*y0*k
                c = y0**2 - R**2
                z_m = (-bq + np.sqrt(bq**2 - 4*a2*c))/(2*a2)
                y_m = y0 + k*z_m
                z0 = -1.0
                ax.plot([z0, z_m], [y0 + k*z0, y_m], color=color, lw=0.9, zorder=2, alpha=alpha)
                ax.plot([z_m, fz], [y_m, fy], color=color, lw=0.9, zorder=2, alpha=alpha)
        _mirror_arc(ax, R, -R, -hm, hm)
        # corrector plate (profile exaggerated): thickness ~ r^4 - 1.5 r^2 + const
        yy = np.linspace(-h, h, 61)
        r = yy/h
        t = 0.05 + 0.12*(r**4 - 1.5*r**2 + 0.5625)
        pts = np.r_[np.c_[-t, yy], [[0.04, h], [0.04, -h]]]
        ax.add_patch(_patches().Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1,
                                        zorder=3))
        # curved focal surface, concentric with the mirror
        a = np.linspace(-0.3, 0.3, 41)
        ax.plot(f*np.cos(a), f*np.sin(a), color="0.35", lw=2.5, zorder=4)
        ax.plot([0, R], [0, 0], color="0.6", lw=0.6, ls=":", zorder=1)
        label(ax, 0.0, -h - 0.15, "aspheric\ncorrector plate\n(the stop)", fontsize=9, va="top")
        label(ax, R - 0.1, -hm - 0.12, "spherical\nmirror", fontsize=9, va="top")
        label(ax, f - 0.05, -0.75, "curved focal\nsurface (radius f)", fontsize=8.5, va="top")
        label(ax, 0.3, -0.04, "centre of\ncurvature", fontsize=7, ha="left", va="top",
              color="0.4")
        _finish(ax, (-1.1, R + 0.3), (-2.1, 1.75), title)
    else:
        raise ValueError("kind must be 'newtonian', 'cassegrain' or 'schmidt'")


def segment_phasing_layout(ax, method="dfs", title=None):
    """Sketch of the phasing of a segmented telescope (notebook 901, segmented mirrors).

    The segmented primary is drawn as a lens made of segments (one of them
    displaced: a piston error). A collimator forms an image of the pupil.

    Parameters
    ----------
    ax : matplotlib Axes
    method : str, optional
        "dfs": a mask in the pupil image selects two segments across the
        step, a grism disperses their image perpendicular to the baseline
        and the detector records fringes whose number across the spectrum
        is the piston in wavelengths. "pr": weak lenses of known defocus
        are put into the beam in turn and the detector records defocused
        images, from which phase retrieval finds the pupil phase.
    title : str, optional
    """

    mp = _patches()
    h = 1.0
    f1 = 3.0
    zf = f1
    zc = zf + 1.0                       # collimator, f = 1
    fc = 1.0
    zp = zc + fc*(f1 + fc)/f1           # image of the primary
    zcam, fcam = zp + 1.0, 1.2
    zd = zcam + fcam
    lenses = [(0.0, f1), (zc, fc), (zcam, fcam)]
    if method == "dfs":
        zt, yt = paraxial_ray(lenses, -1.0, 0.9*h, 0.0, zp)
        zb, yb = paraxial_ray(lenses, -1.0, -0.9*h, 0.0, zp)
        band(ax, zt, yt, zb, yb, color=STAR_COLOR, alpha=0.18)
        for y0, y1 in ((0.55*0.9*h, 1.02*0.9*h), (-1.02*0.9*h, -0.55*0.9*h)):
            zt, yt = paraxial_ray(lenses, zp, -y1*fc/f1, 0.0, zd)
            zb, yb = paraxial_ray(lenses, zp, -y0*fc/f1, 0.0, zd)
            band(ax, zt, yt, zb, yb, color=STAR_COLOR, alpha=0.3)
    else:
        zt, yt = paraxial_ray(lenses, -1.0, 0.9*h, 0.0, zd)
        zb, yb = paraxial_ray(lenses, -1.0, -0.9*h, 0.0, zd)
        band(ax, zt, yt, zb, yb, color=STAR_COLOR, alpha=0.18)
    # segmented primary: five segments, the top one pistoned
    edges = np.linspace(-h, h, 6)
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        dz = 0.12 if k == 4 else 0.0
        ax.add_patch(mp.Rectangle((-0.06 + dz, a + 0.02), 0.12, b - a - 0.04, facecolor=GLASS,
                                  edgecolor=EDGE, lw=1, zorder=3))
    arrow(ax, -0.25, 0.8, -0.13, 0.8, style="-|>", color=STRAY)
    label(ax, -0.3, 1.25, "segmented primary\n(one segment pistoned)", fontsize=8.5)
    plane(ax, zf, 0.35)
    label(ax, zf, -0.5, "focus", fontsize=8, va="top")
    lens(ax, zc, 0.75, text="collimator")
    r_img = 0.9*h*fc/f1
    if method == "dfs":
        stop(ax, zp, 0.6, openings=((0.55*r_img, 1.02*r_img),), width=0.05,
             text="pupil mask:\ntwo segments", text_y=-0.7)
        prism(ax, zp + 0.45, 0.4, width=0.22)
        label(ax, zp + 0.45, 0.5, "grism", fontsize=9, va="bottom")
        lens(ax, zcam, 0.5, text="camera")
        detector(ax, zd, 0.55, width=0.08)
        # dispersed fringes: wavelength up, position across
        yy = np.linspace(-0.55, 0.55, 80)
        xx = np.linspace(0, 0.9, 60)
        Xg, Yg = np.meshgrid(xx, yy)
        sig = 1/(1.4 + Yg)                       # wavenumber along the dispersion
        img = np.exp(-((Xg - 0.45)/0.3)**2)*(1 + np.cos(2*np.pi*(6*sig - 4*(Xg - 0.45))))
        ax.imshow(img, extent=(zd + 0.2, zd + 1.1, -0.55, 0.55), origin="lower", cmap="inferno",
                  aspect="auto", zorder=3)
        label(ax, zd + 0.65, -0.65, "dispersed fringes", fontsize=8, va="top")
        arrow(ax, zd + 1.22, -0.5, zd + 1.22, 0.5, style="-|>", text="λ", text_pos=(zd + 1.34, 0.0),
              fontsize=8)
        _finish(ax, (-1.1, zd + 1.5), (-1.25, 1.55), title)
    elif method == "pr":
        lens(ax, zp + 0.3, 0.45, text="weak lens\n(± defocus)", text_y=-0.6)
        lens(ax, zcam, 0.5, text="camera", text_y=0.75)
        detector(ax, zd, 0.55, width=0.08)
        t = np.linspace(0, 2*np.pi, 7)
        for k, (yc, r) in enumerate(((0.32, 0.2), (-0.32, 0.2))):
            ax.add_patch(mp.Circle((zd + 0.55, yc), r, facecolor="0.85", edgecolor="0.3", lw=0.8,
                                   zorder=3))
            ax.plot(zd + 0.55 + 0.12*np.cos(t + np.pi/6), yc + 0.12*np.sin(t + np.pi/6),
                    color="0.45", lw=0.6, zorder=4)
        label(ax, zd + 0.55, -0.65, "defocused\nimages", fontsize=8, va="top")
        _finish(ax, (-1.1, zd + 1.0), (-1.25, 1.55), title)
    else:
        raise ValueError("method must be 'dfs' or 'pr'")


def lensing_geometry(ax, ring=False, title=None):
    """Sketch of a thin gravitational lens (notebook 905, Einstein rings).

    The observer (left), the lens plane and the source plane; the rays of a
    point mass lens are bent in the lens plane by the angle alpha-hat and
    reach the observer from the image angles theta (two images, on both
    sides of the lens). The angles are exaggerated.

    Parameters
    ----------
    ax : matplotlib Axes
    ring : bool, optional
        Source exactly behind the lens: the rays arrive from a cone of half
        angle theta_E (drawn as two rays), the Einstein ring.
    title : str, optional
    """

    D_l, D_s = 4.0, 9.0
    D_ls = D_s - D_l
    tE = 0.17                                   # Einstein radius (rad, exaggerated)
    u = 0.0 if ring else 0.55
    beta = u*tE
    s = np.sqrt(u**2 + 4)
    thetas = [tE*(u + s)/2, tE*(u - s)/2]
    colors = [STAR_COLOR, "#c27c0e"]
    ax.plot([-0.4, D_s + 0.4], [0, 0], color="0.6", lw=0.7, ls=":")
    for th, col in zip(thetas, colors):
        y_l = th*D_l
        ax.plot([D_s, D_l, 0], [beta*D_s, y_l, 0], color=col, lw=1.4, zorder=3)
        # apparent direction, continued behind the lens plane
        ax.plot([D_l, D_s], [y_l, th*D_s], color=col, lw=0.9, ls="--", zorder=2)
        if not ring:
            point_source(ax, D_s, th*D_s, color=col, size=55)
    point_source(ax, D_s, beta*D_s, color="#e0a000", size=140)
    ax.plot([D_l], [0], "o", color="0.1", ms=9, zorder=4)
    plane(ax, D_l, 1.75)
    plane(ax, D_s, 1.75)
    ax.plot([0], [0], "o", color=PLANET_COLOR, ms=6, zorder=4)
    label(ax, -0.15, -0.25, "observer", fontsize=9, ha="center", va="top")
    label(ax, D_l, -1.95, "lens plane\n(mass M)", fontsize=9, va="top")
    label(ax, D_s, -1.95, "source plane", fontsize=9, va="top")
    # distances
    arrow(ax, 0, -1.25, D_l, -1.25, style="<->", text="$D_l$", text_pos=(D_l/2, -1.12), fontsize=9)
    arrow(ax, D_l, -1.25, D_s, -1.25, style="<->", text="$D_{ls}$", text_pos=(D_l + D_ls/2, -1.12),
          fontsize=9)
    arrow(ax, 0, -1.6, D_s, -1.6, style="<->", text="$D_s$", text_pos=(D_s/2, -1.47), fontsize=9)
    # angles at the observer
    t = np.linspace(0, thetas[0], 20)
    ax.plot(1.3*np.cos(t), 1.3*np.sin(t), color="0.3", lw=0.8)
    label(ax, 1.42, 0.5*thetas[0]*1.3 + 0.04, r"$\theta$", fontsize=10, ha="left")
    if not ring:
        t = np.linspace(0, beta, 20)
        ax.plot(2.2*np.cos(t), 2.2*np.sin(t), color="0.3", lw=0.8)
        ax.plot([0, D_s], [0, beta*D_s], color="0.5", lw=0.7, ls=":")
        label(ax, 2.32, 0.5*beta*2.2 + 0.02, r"$\beta$", fontsize=10, ha="left")
        label(ax, D_l + 0.25, thetas[0]*D_l + 0.12, r"$\hat\alpha$", fontsize=10, ha="left")
        label(ax, D_s + 0.25, thetas[0]*D_s, "image 1", fontsize=8, ha="left")
        label(ax, D_s + 0.25, thetas[1]*D_s, "image 2", fontsize=8, ha="left")
        label(ax, D_s + 0.25, beta*D_s, "source", fontsize=8, ha="left")
    else:
        label(ax, D_s + 0.25, tE*D_s, "ring of\nradius $\\theta_E$", fontsize=8, ha="left")
        label(ax, D_s + 0.25, 0.0, "source", fontsize=8, ha="left")
    _finish(ax, (-0.8, D_s + 1.4), (-2.4, 1.95), title)


def sine_herschel_conditions(ax, kind="sine", title=None):
    """Sketch of the sine condition or the Herschel condition (notebook 402, sine and Herschel conditions).

    A lens images the axial point P perfectly onto P'. kind="sine": the
    neighbouring point Q a small height eta above P is imaged onto Q' at
    eta' (inverted); along a ray at the angle U the optical path from Q
    differs from that from P by -n eta sin U, in the image by
    n' eta' sin U', and Q' is perfect for all rays only if
    n eta sin U = n' eta' sin U'. kind="herschel": Q lies a distance dz
    behind P on the axis; the path differences are n dz cos U and
    n' dz' cos U', and Q' stays perfect only if
    n dz sin^2(U/2) = n' dz' sin^2(U'/2).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"sine", "herschel"}, optional
    title : str, optional
    """

    if kind not in ("sine", "herschel"):
        raise ValueError("kind must be 'sine' or 'herschel'")
    z_p, z_l, z_pi = 0.0, 3.2, 7.0
    U, Up = np.radians(26.0), np.radians(30.0)
    h_lens = z_l*np.tan(U)
    lens(ax, z_l, 1.6*h_lens, thickness=0.5)
    ax.plot([-0.9, z_pi + 0.9], [0, 0], color="0.6", lw=0.8, ls="-.", zorder=1)
    if kind == "sine":
        eta = 0.55
        q, qi = (z_p, eta), (z_pi, -eta*0.8)
    else:
        dz = 0.75
        q, qi = (z_p - dz, 0.0), (z_pi + dz*0.7, 0.0)
    # rays from P (blue) and Q (red) at the angle U, meeting the lens and converging to P', Q'
    for (z0, y0), (z1, y1), col in (((z_p, 0.0), (z_pi, 0.0), IMAGING), (q, qi, STRAY)):
        for sgn in (1, -1):
            yl = y0 + (z_l - z0)*np.tan(sgn*U)
            ax.plot([z0, z_l, z1], [y0, yl, y1], color=col, lw=1.1, zorder=2)
        ax.plot([z0, z_l, z1], [y0, y0, y1], color=col, lw=0.8, ls=":", zorder=2)
        ax.plot([z0, z1], [y0, y1], "o", color=col, ms=5, zorder=5)
    label(ax, z_p + 0.15, -0.28, "P", fontsize=10, color=IMAGING)
    label(ax, z_pi - 0.05, 0.3, "P′", fontsize=10, color=IMAGING)
    if kind == "sine":
        label(ax, q[0] - 0.3, q[1], "Q", fontsize=10, color=STRAY)
        label(ax, qi[0] + 0.3, qi[1], "Q′", fontsize=10, color=STRAY)
        # projection of PQ on the upper ray: eta sin U
        d = np.array([np.cos(U), np.sin(U)])
        foot = np.dot(np.array(q), d)*d
        ax.plot([q[0], foot[0]], [q[1], foot[1]], color="0.3", lw=0.8, ls="--")
        arrow(ax, -0.55, 0.0, -0.55, q[1], style="<|-|>", text="η", text_pos=(-0.8, q[1]/2),
              fontsize=10)
        label(ax, 0.6, 2.35, "path from Q shorter by n η sin U", fontsize=8, color="0.3")
        label(ax, (z_p + z_pi)/2, -2.9, "neighbour in the plane is sharp for all U:  "
              "n η sin U = n′ η′ sin U′  (Abbe's sine condition)", fontsize=9)
    else:
        label(ax, q[0], -0.3, "Q", fontsize=10, color=STRAY)
        label(ax, qi[0] + 0.05, -0.3, "Q′", fontsize=10, color=STRAY)
        arrow(ax, q[0], -0.62, z_p, -0.62, style="<|-|>", text="δz", text_pos=((q[0] + z_p)/2, -0.85),
              fontsize=10)
        arrow(ax, z_pi, -0.62, qi[0], -0.62, style="<|-|>", text="δz′",
              text_pos=((z_pi + qi[0])/2, -0.85), fontsize=10)
        label(ax, 0.6, 2.35, "path from Q longer by n δz cos U", fontsize=8, color="0.3")
        label(ax, (z_p + z_pi)/2, -2.9, "neighbour on the axis is sharp for all U:  "
              "n δz sin²(U/2) = n′ δz′ sin²(U′/2)  (Herschel)", fontsize=9)
    label(ax, 0.85, 0.16, "U", fontsize=9)
    label(ax, z_pi - 0.95, 0.2, "U′", fontsize=9)
    _finish(ax, (-1.4, z_pi + 1.4), (-3.1, 2.6), title)


def echelle_layout(ax, kind="instrument", title=None):
    """Sketch of an echelle spectrograph (notebook 914).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"instrument", "grooves"}, optional
        "instrument": slit, collimator, echelle, cross-disperser, camera and
        detector (unfolded, the echelle drawn in transmission), with the
        echellogram of stacked orders on the detector. "grooves": the
        right-angle grooves of an echelle in Littrow with the blaze angle
        theta_B, the period d, the facet width b = d cos(theta_B) and the
        step d sin(theta_B) along the beam.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "grooves":
        th = np.arctan(2.0)                             # R2
        d = 1.0
        n = 4
        pts = []
        for i in range(n):
            x0 = i*d
            pts += [(x0, 0.0), (x0 + d*np.cos(th)**2, -d*np.sin(th)*np.cos(th))]
        pts += [(n*d, 0.0), (n*d, -0.9), (0.0, -0.9)]
        ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor="#d9d9d9", edgecolor="0.3",
                                      lw=1.2, zorder=3))
        nrm = np.array([np.sin(th), np.cos(th)])
        ax.plot([-0.3, n*d + 0.3], [0.0, 0.0], color="0.6", lw=0.6, ls=":")       # grating plane
        # Littrow beam onto the facets: incident and returned along the facet normal
        for i in range(n):
            c = np.array([i*d + 0.5*d*np.cos(th)**2, -0.5*d*np.sin(th)*np.cos(th)])
            a = c + 1.9*nrm
            arrow(ax, a[0], a[1], c[0] + 0.05*nrm[0], c[1] + 0.05*nrm[1], color=ILLUMINATION,
                  lw=1.2, style="<|-|>")
        # grating normal and facet normal at facet 1
        c = np.array([d + 0.5*d*np.cos(th)**2, -0.5*d*np.sin(th)*np.cos(th)])
        ax.plot([c[0], c[0]], [c[1], c[1] + 1.3], color="0.4", lw=0.8, ls="--")
        t = np.linspace(0, th, 30)
        ax.plot(c[0] + 0.85*np.sin(t), c[1] + 0.85*np.cos(t), color="0.3", lw=0.8)
        label(ax, c[0] + 0.25, c[1] + 1.05, r"$\theta_B$", fontsize=10)
        label(ax, c[0] - 0.05, c[1] + 1.45, "grating\nnormal", fontsize=8, va="bottom")
        # period d
        arrow(ax, 2*d, 0.35, 3*d, 0.35, style="<->", text="$d$", text_pos=(2.5*d, 0.5),
              fontsize=10)
        ax.plot([2*d, 2*d], [0.0, 0.42], color="0.5", lw=0.6)
        ax.plot([3*d, 3*d], [0.0, 0.42], color="0.5", lw=0.6)
        # facet width b along the facet of groove 3
        p0 = np.array([3*d, 0.0])
        p1 = p0 + d*np.cos(th)*np.array([np.cos(th), -np.sin(th)])
        off = -0.28*nrm
        arrow(ax, *(p0 + off), *(p1 + off), style="<->")
        label(ax, p1[0] + off[0] + 0.1, p1[1] + off[1] - 0.12, r"facet $b = d\cos\theta_B$",
              fontsize=9, ha="left")
        label(ax, n*d + 0.2, 0.5, "light in and out\nalong the facet normal\n"
              "(Littrow): facets $d\\sin\\theta_B$ apart\nalong the beam,\n"
              r"$2 d \sin\theta_B = m\lambda$", fontsize=8, ha="left")
        _finish(ax, (-0.4, n*d + 2.6), (-1.1, 2.3), title)
        return
    if kind != "instrument":
        raise ValueError("kind must be 'instrument' or 'grooves'")
    h = 0.6
    z_slit, z_col, z_ech, z_cd, z_cam, z_det = 0.0, 2.0, 3.6, 5.0, 6.4, 8.4
    stop(ax, z_slit, 1.0, openings=((0.0, 0.06),), text="slit", text_y=-1.2)
    band(ax, [z_slit, z_col], [0.0, h], [z_slit, z_col], [0.0, -h], color="0.6", alpha=0.25)
    lens(ax, z_col, 0.8, text="collimator", text_y=-1.2)
    band(ax, [z_col, z_ech], [h, h], [z_col, z_ech], [-h, -h], color="0.6", alpha=0.25)
    # echelle drawn as a sawtooth in transmission (unfolded)
    yy = np.linspace(-0.8, 0.8, 9)
    zz = np.where(np.arange(9) % 2 == 0, z_ech - 0.08, z_ech + 0.08)
    ax.plot(zz, yy, color="0.25", lw=1.4, zorder=4)
    label(ax, z_ech, -1.2, "echelle\n(order m)", fontsize=9, va="top")
    cols = ["#3b5bdb", "#2f9e44", "#e03131"]
    tilts = [-0.12, 0.0, 0.12]
    for col, t in zip(cols, tilts):
        y_cd = np.array([h, -h]) + t*(z_cd - z_ech)
        y_cam = y_cd + t*(z_cam - z_cd)
        band(ax, [z_ech, z_cd, z_cam], [h, y_cd[0], y_cam[0]], [z_ech, z_cd, z_cam],
             [-h, y_cd[1], y_cam[1]], color=col, alpha=0.12, lw=0.6)
        ax.plot([z_cam, z_det], [y_cam.mean(), 3.2*t], color=col, lw=0.6)
        band(ax, [z_cam, z_det], [y_cam[0], 3.2*t], [z_cam, z_det], [y_cam[1], 3.2*t], color=col,
             alpha=0.15, lw=0.6)
    ax.add_patch(mpatches.Polygon([(z_cd - 0.3, -0.95), (z_cd + 0.3, -0.95), (z_cd, 0.95)],
                                  closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=4))
    label(ax, z_cd, -1.2, "cross-\ndisperser", fontsize=9, va="top")
    lens(ax, z_cam, 1.1, text="camera", text_y=-1.4)
    detector(ax, z_det, 0.9, width=0.08, text="detector", text_y=-1.2)
    # echellogram: stacked orders, longer and more widely spaced in the red
    x0 = z_det + 0.9
    ax.add_patch(mpatches.Rectangle((x0, -1.0), 2.2, 2.0, facecolor="0.12", edgecolor="0.3",
                                    zorder=3))
    lam = np.linspace(390, 680, 11)
    yo = -0.85 + 1.7*((lam/lam[0])**2 - 1)/((lam[-1]/lam[0])**2 - 1)
    for lm, y in zip(lam, yo):
        half = 0.45*lm/lam[-1]*2.0/2*1.6
        f = (lm - 390)/290
        col = (0.25 + 0.75*f, 0.35 + 0.4*np.sin(np.pi*f), 1.0 - 0.8*f)
        ax.plot([x0 + 1.1 - half, x0 + 1.1 + half], [y - 0.03, y + 0.03], color=col, lw=1.6,
                zorder=4)
    label(ax, x0 + 1.1, -1.2, "echellogram\n(orders stacked)", fontsize=9, va="top")
    arrow(ax, x0 + 2.35, -0.9, x0 + 2.35, 0.9, text="cross-\ndispersion", text_pos=(x0 + 2.75, 0.0),
          fontsize=7)
    arrow(ax, x0 + 0.1, 1.15, x0 + 2.1, 1.15, text=r"echelle dispersion $\lambda/m$ per order",
          text_pos=(x0 + 1.1, 1.35), fontsize=7)
    _finish(ax, (-0.5, x0 + 3.2), (-1.9, 1.6), title)


def adc_layout(ax, kind="adc", title=None):
    """Sketch of atmospheric refraction or of an atmospheric dispersion
    corrector (notebook 902, atmospheric dispersion corrector).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"adc", "refraction"}, optional
        "refraction": light of a star bent in a layered atmosphere above
        the curved Earth; the star appears higher (apparent zenith angle z)
        than it is, blue more than red (exaggerated). "adc": two Amici
        prisms (two glasses cemented with opposed wedges) in the beam,
        turned by +phi and -phi about the axis, and the addition of their
        dispersions to 2 delta cos(phi) along one direction.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "refraction":
        Rg = 6.0
        t = np.linspace(np.radians(60), np.radians(120), 200)
        ax.add_patch(mpatches.Polygon(np.r_[np.c_[Rg*np.cos(t), Rg*np.sin(t) - Rg],
                                            [[Rg*np.cos(t[-1]), -2.0], [Rg*np.cos(t[0]), -2.0]]],
                                      closed=True, facecolor="#c8b48a", edgecolor="0.4", zorder=2))
        for k, h in enumerate(np.linspace(0.3, 2.4, 7)):
            ax.plot((Rg + h)*np.cos(t), (Rg + h)*np.sin(t) - Rg, color="#7fb7d9",
                    lw=2.2*np.exp(-h/1.2), alpha=0.8, zorder=1)
        label(ax, 3.4, 2.15, "atmosphere\n(n - 1 ~ exp(-h/H))", fontsize=8, ha="left")
        # ray from the star, bending towards the ground
        z_app = np.radians(55.0)
        s = np.linspace(0, 3.6, 200)
        for col, k in (("#3b5bdb", 0.11), ("#e03131", 0.075)):
            ang = z_app + k*(1 - np.exp(-s/1.4))*1.0
            dx = np.cumsum(np.sin(ang))*(s[1] - s[0])
            dy = np.cumsum(np.cos(ang))*(s[1] - s[0])
            ax.plot(-dx, dy, color=col, lw=1.4, zorder=3)
        ax.plot([0, -3.4*np.sin(z_app)], [0, 3.4*np.cos(z_app)], color="0.3", lw=0.8, ls="--")
        z_true = z_app + 0.1
        ax.plot([-2.4*np.sin(z_true), -3.6*np.sin(z_true)], [2.4*np.cos(z_true), 3.6*np.cos(z_true)],
                color="0.5", lw=0.8, ls=":")
        ax.plot([0, 0], [0, 3.4], color="0.5", lw=0.7, ls="-.")
        label(ax, 0.1, 3.5, "zenith", fontsize=8, ha="left")
        tt = np.linspace(0, z_app, 30)
        ax.plot(-1.1*np.sin(tt), 1.1*np.cos(tt), color="0.3", lw=0.8)
        label(ax, -0.45, 1.3, "$z$", fontsize=10)
        point_source(ax, -2.9, 2.1, color="#e0a000", size=90)
        label(ax, -3.0, 1.85, "star", fontsize=8, ha="right", va="top")
        label(ax, -2.75, 2.85, "apparent\ndirection", fontsize=8, ha="right", color="0.3")
        label(ax, -1.9, 3.4, "blue is lifted\nmore than red", fontsize=8, ha="right")
        ax.plot([0], [0], "o", color="0.15", ms=5, zorder=4)
        label(ax, 0.15, -0.3, "telescope", fontsize=8, ha="left")
        _finish(ax, (-4.4, 4.8), (-0.9, 3.9), title)
        return
    if kind != "adc":
        raise ValueError("kind must be 'adc' or 'refraction'")
    h = 0.75
    z0, z1, z2, zl, zf = 0.0, 2.0, 3.3, 5.2, 7.2
    band(ax, [z0, z1 - 0.3], [h, h], [z0, z1 - 0.3], [-h, -h], color="0.6", alpha=0.25)
    for zc, sgn in ((z1, 1), (z2, -1)):
        w = 0.55
        ax.add_patch(mpatches.Polygon([(zc - w/2, -0.95), (zc + w/2, -0.95), (zc - w/2, 0.95)],
                                      closed=True, facecolor="#cfe3f3", edgecolor=EDGE, lw=1,
                                      zorder=3))
        ax.add_patch(mpatches.Polygon([(zc + w/2, -0.95), (zc + w/2, 0.95), (zc - w/2, 0.95)],
                                      closed=True, facecolor="#e8d9f3", edgecolor="#6a4c93", lw=1,
                                      zorder=3))
        t = np.linspace(-0.9, 0.9, 30)*sgn
        ax.plot(zc + 0.35*np.sin(t), 1.25 + 0.12*np.cos(t), color="0.3", lw=0.9)
        arrow(ax, zc + 0.35*np.sin(t[-2]), 1.25 + 0.12*np.cos(t[-2]), zc + 0.35*np.sin(t[-1]),
              1.25 + 0.12*np.cos(t[-1]))
        label(ax, zc, 1.55, r"$+\varphi$" if sgn > 0 else r"$-\varphi$", fontsize=10)
    label(ax, (z1 + z2)/2, -1.2, "two Amici prisms\n(glass 1 | glass 2)", fontsize=9, va="top")
    cols = ["#3b5bdb", "#2f9e44", "#e03131"]
    for col, dy in zip(cols, (0.05, 0.0, -0.05)):
        band(ax, [z2 + 0.3, zl], [h, h + dy*3], [z2 + 0.3, zl], [-h, -h + dy*3], color=col,
             alpha=0.08, lw=0.5)
        band(ax, [zl, zf], [h + dy*3, 0.0], [zl, zf], [-h + dy*3, 0.0], color=col, alpha=0.1,
             lw=0.5)
    band(ax, [z1 + 0.3, z2 - 0.3], [h, h], [z1 + 0.3, z2 - 0.3], [-h, -h], color="0.6", alpha=0.25)
    lens(ax, zl, 0.95, text="camera /\ntelescope", text_y=-1.2)
    detector(ax, zf, 0.6, width=0.08, text="focus:\none spot", text_y=-0.8)
    label(ax, z0 + 0.2, -1.2, "starlight,\ndispersed by\nthe air", fontsize=9, va="top")
    # vector addition of the two deviations
    xo, yo = zf + 1.2, -0.2
    L = 1.0
    phi = np.radians(40.0)
    for sgn, col in ((1, "#1f77b4"), (-1, "#d62728")):
        arrow(ax, xo, yo, xo + L*np.cos(phi), yo + sgn*L*np.sin(phi), color=col)
    arrow(ax, xo, yo, xo + 2*L*np.cos(phi), yo, color="0.15", lw=1.3)
    ax.plot([xo + L*np.cos(phi), xo + 2*L*np.cos(phi)], [yo + L*np.sin(phi), yo], color="#d62728",
            lw=0.7, ls=":")
    ax.plot([xo + L*np.cos(phi), xo + 2*L*np.cos(phi)], [yo - L*np.sin(phi), yo], color="#1f77b4",
            lw=0.7, ls=":")
    label(ax, xo + 0.9, yo + 1.0, r"dispersions $\delta$ at $\pm\varphi$", fontsize=8)
    label(ax, xo + 1.0, yo - 1.0, r"sum $2\delta\cos\varphi$", fontsize=8)
    _finish(ax, (-0.4, xo + 2.2), (-2.0, 1.9), title)


# ------------------------------------------------- notebook review: basics


def fresnel_interface(ax, theta=50.0, n1=1.0, n2=1.5, title=None):
    """Sketch of a plane wave at an interface (notebooks 200 (interfaces and thin films) and 202 (stacks as transfer functions)): the
    plane of incidence (the drawing plane) holds the incident, reflected and
    transmitted rays and the normal. s polarization is normal to it (dots,
    out of the drawing), p polarization lies in it (arrows across each ray).
    Angles are measured from the normal; Snell's law n1 sin(theta_i) =
    n2 sin(theta_t) fixes the transmitted ray.

    Parameters
    ----------
    ax : matplotlib Axes
    theta : number, optional
        Angle of incidence in degrees.
    n1, n2 : numbers, optional
        Refractive indices above and below the interface.
    title : str, optional
    """

    mp = _patches()
    ti = np.radians(theta)
    tt = np.arcsin(np.clip(n1*np.sin(ti)/n2, -1, 1))
    ax.add_patch(mp.Rectangle((-2.6, -2.1), 5.2, 2.1, facecolor=GLASS, edgecolor="none"))
    ax.plot([-2.6, 2.6], [0, 0], color=EDGE, lw=1.2)
    ax.plot([0, 0], [-2.0, 2.0], color="0.5", ls=":", lw=0.9)
    label(ax, 0.05, 2.1, "normal", fontsize=8, ha="left", va="bottom", color="0.4")
    L = 2.0
    d_in = np.array([np.sin(ti), -np.cos(ti)])
    d_r = np.array([np.sin(ti), np.cos(ti)])
    d_t = np.array([np.sin(tt), -np.cos(tt)])
    rays = (("incident", -L*d_in, np.zeros(2), 1.0),
            ("reflected", np.zeros(2), L*d_r, 0.75),
            ("transmitted", np.zeros(2), L*d_t, 0.75))
    for name, p0, p1, alpha in rays:
        ax.annotate("", p1, p0, arrowprops=dict(arrowstyle="-|>", color=ILLUMINATION, lw=1.6,
                                                alpha=alpha, mutation_scale=12))
        mid = 0.55*p0 + 0.45*p1 if name == "incident" else 0.4*p0 + 0.6*p1
        d = (p1 - p0)/np.linalg.norm(p1 - p0)
        nrm = np.array([-d[1], d[0]])
        ax.annotate("", mid + 0.32*nrm, mid - 0.32*nrm,
                    arrowprops=dict(arrowstyle="<|-|>", color=IMAGING, lw=1.0, mutation_scale=7))
        ax.plot(*(mid + 0.35*d), "o", ms=7, mfc="white", mec=STRAY, mew=1.0)
        ax.plot(*(mid + 0.35*d), ".", ms=3, color=STRAY)
    a_i = np.linspace(np.pi/2, np.pi/2 + ti, 30)
    ax.plot(0.75*np.cos(a_i), 0.75*np.sin(a_i), color="0.3", lw=0.8)
    label(ax, -0.32, 0.95, "θ$_i$", fontsize=10)
    a_r = np.linspace(np.pi/2 - ti, np.pi/2, 30)
    ax.plot(0.6*np.cos(a_r), 0.6*np.sin(a_r), color="0.3", lw=0.8)
    label(ax, 0.3, 0.8, "θ$_r$ = θ$_i$", fontsize=9, ha="left")
    a_t = np.linspace(-np.pi/2, -np.pi/2 + tt, 30)
    ax.plot(0.75*np.cos(a_t), 0.75*np.sin(a_t), color="0.3", lw=0.8)
    label(ax, 0.22, -1.0, "θ$_t$", fontsize=10)
    label(ax, -2.5, 0.25, f"n$_1$ = {n1:g}", fontsize=9, ha="left")
    label(ax, -2.5, -0.25, f"n$_2$ = {n2:g}", fontsize=9, ha="left")
    label(ax, 0.0, -2.35, "n$_1$ sin θ$_i$ = n$_2$ sin θ$_t$", fontsize=9)
    ax.plot([2.75], [1.25], "o", ms=7, mfc="white", mec=STRAY, mew=1.0)
    ax.plot([2.75], [1.25], ".", ms=3, color=STRAY)
    label(ax, 2.95, 1.25, "s: normal to the plane\nof incidence (out of\nthe drawing)", fontsize=8,
          ha="left", color=STRAY)
    ax.annotate("", (2.75, 0.55), (2.75, 0.05),
                arrowprops=dict(arrowstyle="<|-|>", color=IMAGING, lw=1.0, mutation_scale=7))
    label(ax, 2.95, 0.3, "p: in the plane\nof incidence", fontsize=8, ha="left", color=IMAGING)
    _finish(ax, (-2.7, 5.0), (-2.6, 2.4), title)


def kretschmann(ax, theta=68.0, title=None):
    """Sketch of surface plasmon resonance in the Kretschmann configuration
    (notebook 221, FDTD metals and plasmons), not to scale: p-polarized light in a glass prism is
    totally reflected at a thin gold film; at the angle where the parallel
    wavenumber in the glass matches that of the surface plasmon on the
    water side, the evanescent field excites the plasmon and the reflected
    light drops.

    Parameters
    ----------
    ax : matplotlib Axes
    theta : number, optional
        Angle of incidence in the prism (degrees).
    title : str, optional
    """

    ax.fill([-2.2, 2.2, 0], [0, 0, -2.2], color=GLASS, ec="0.4")
    ax.fill_between([-2.2, 2.2], 0, 0.08, color="#d4a017")
    ax.fill_between([-2.2, 2.2], 0.08, 1.0, color="#e6f2fa")
    th = np.radians(theta)
    d = np.array([np.sin(th), np.cos(th)])
    for s in (-0.12, 0.0, 0.12):
        o = s*np.array([np.cos(th), -np.sin(th)])
        ax.plot(*np.transpose([o - 2.6*d, o]), color=STRAY, lw=1.2)
        ax.plot(*np.transpose([o, o + 2.6*np.array([d[0], -d[1]])]), color=STRAY, lw=1.2, alpha=0.6)
    ax.annotate("", -1.2*d, -2.0*d, arrowprops=dict(arrowstyle="-|>", color=STRAY, lw=1.5))
    ax.annotate("", (2.0*d[0], -2.0*d[1]), (1.2*d[0], -1.2*d[1]),
                arrowprops=dict(arrowstyle="-|>", color=STRAY, lw=1.5, alpha=0.6))
    ax.plot([0, 0], [0, -1.2], "k:", lw=0.8)
    a = np.linspace(np.pi/2 + 0.05, np.pi/2 + th, 30)
    ax.plot(0.7*np.cos(a), -0.7*np.sin(a), "k", lw=0.8)
    label(ax, -0.25, -0.9, "θ", fontsize=13)
    xs = np.linspace(-1.2, 1.2, 200)
    ax.plot(xs, 0.2 + 0.06*np.sin(12*xs)*np.exp(-xs**2), color=STRAY)
    label(ax, 1.3, 0.25, "surface plasmon\n(evanescent in the water)", fontsize=9, ha="left")
    label(ax, -2.1, 0.6, "sample (water), n = 1.330 + Δn", fontsize=10, ha="left")
    label(ax, -2.1, 0.17, "50 nm gold", fontsize=9, ha="left")
    label(ax, 0, -1.45, "glass prism\nn = 1.515", fontsize=10)
    label(ax, -2.7, -1.25, "p-polarized\nlight", color=STRAY)
    label(ax, 2.7, -1.25, "detector:\nreflectance", color=STRAY)
    _finish(ax, (-3.3, 3.4), (-2.3, 1.0), title)


def yee_grid(ax, title=None):
    """Sketch of the 2D Yee grid of the FDTD (notebook 220, FDTD basics) for the Ez
    polarization: Ez on the cell corners, Hx (pointing along x) half a cell
    up, Hy (along y) half a cell to the right, so every curl in Maxwell's equations is a centred
    difference; on the right the leapfrog in time, E at whole steps and H
    half a step later, each updated from the other.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    n = 3
    for k in range(n + 1):
        ax.plot([0, n], [k, k], color="0.75", lw=0.8)
        ax.plot([k, k], [0, n], color="0.75", lw=0.8)
    for i in range(n + 1):
        for j in range(n + 1):
            ax.plot(i, j, "o", ms=7, color=STRAY, zorder=4)
            if j < n:   # Hx sits half a cell up and points along x
                ax.annotate("", (i + 0.17, j + 0.5), (i - 0.17, j + 0.5),
                            arrowprops=dict(arrowstyle="-|>", color=IMAGING, lw=1.4, mutation_scale=9))
            if i < n:   # Hy sits half a cell right and points along y
                ax.annotate("", (i + 0.5, j + 0.17), (i + 0.5, j - 0.17),
                            arrowprops=dict(arrowstyle="-|>", color=EMISSION, lw=1.4, mutation_scale=9))
    arrow(ax, 0, -0.35, 1, -0.35, style="<|-|>", color="0.3")
    label(ax, 0.5, -0.6, "Δx (here λ/20)", fontsize=9)
    label(ax, 3.3, 2.7, "E$_z$(i, j)", fontsize=10, color=STRAY, ha="left")
    label(ax, 3.3, 2.2, "H$_x$(i, j + ½)", fontsize=10, color=IMAGING, ha="left")
    label(ax, 3.3, 1.7, "H$_y$(i + ½, j)", fontsize=10, color=EMISSION, ha="left")
    z0 = 6.0
    ax.plot([z0, z0 + 4.4], [0.3, 0.3], color="0.3", lw=1.0)
    ax.annotate("", (z0 + 4.6, 0.3), (z0 + 4.3, 0.3),
                arrowprops=dict(arrowstyle="-|>", color="0.3", lw=1.0))
    label(ax, z0 + 4.7, 0.3, "t", fontsize=10, ha="left")
    for k in range(3):
        te, th_ = z0 + 0.3 + 1.6*k, z0 + 1.1 + 1.6*k
        ax.plot(te, 0.3, "o", ms=7, color=STRAY)
        label(ax, te, 0.0, f"n{'+' + str(k) if k else ''}", fontsize=8, va="top")
        if k < 2:
            ax.plot(th_, 0.3, "s", ms=6, color=IMAGING)
            label(ax, th_, 0.0, f"n+{2*k + 1}/2", fontsize=8, va="top")
            ax.annotate("", (th_, 1.05), (te, 1.05), arrowprops=dict(
                arrowstyle="-|>", color="0.4", lw=0.8, connectionstyle="arc3,rad=-0.5"))
            ax.annotate("", (te + 1.6, 1.05), (th_, 1.05), arrowprops=dict(
                arrowstyle="-|>", color="0.4", lw=0.8, connectionstyle="arc3,rad=-0.5"))
    label(ax, z0 + 2.2, 2.0, "leapfrog: H from curl E,\nthen E from curl H", fontsize=9)
    label(ax, z0 + 2.2, 0.75, "E (whole steps), H (half steps)", fontsize=8, color="0.35")
    _finish(ax, (-0.4, z0 + 5.2), (-0.9, 3.3), title)


# ------------------------------------------------- notebook review: lithography


def lithography_scanner(ax, title=None):
    """Sketch of an optical scanner for lithography (notebooks 800 (vectorial imaging in lithography) to 822 (telecentricity across the slit)):
    the illuminator shapes the source (sigma, poles, polarization) and lights
    a slit on the reticle; the projection lens images the reticle 4x reduced
    onto the resist on the wafer. Reticle and wafer move through the slit in
    opposite directions, the wafer at a quarter of the speed, so the field is
    exposed in one scan.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    laser(ax, 0.0, 0.0, length=1.3, height=0.5, text="ArF laser\n193 nm", fontsize=8)
    ax.add_patch(mp.FancyBboxPatch((1.0, -0.75), 2.6, 1.5, boxstyle="round,pad=0.05",
                                   facecolor="#f4f1e6", edgecolor="0.5", lw=0.8))
    for z in (1.5, 2.3, 3.1):
        lens(ax, z, 0.55, thickness=0.14)
    label(ax, 2.3, -1.0, "illuminator: source shape\n(σ, poles), polarization", fontsize=8,
          va="top")
    band(ax, [0.0, 1.0], [0.12, 0.12], [0.0, 1.0], [-0.12, -0.12], color=LASER)
    band(ax, [3.6, 4.55], [0.55, 0.25], [3.6, 4.55], [-0.55, -0.25], color=LASER)
    stop(ax, 4.0, 0.9, openings=((0.0, 0.25),), text="slit (REMA)", text_y=-1.15, fontsize=8)
    ax.add_patch(mp.Rectangle((4.55, -0.9), 0.12, 1.8, facecolor="#9fc5e0", edgecolor=EDGE, lw=0.8))
    for y in np.linspace(-0.7, 0.7, 8):
        ax.plot([4.67, 4.72], [y, y], color="0.15", lw=2.2)
    label(ax, 4.61, 1.15, "reticle (mask)", fontsize=8, va="bottom")
    arrow(ax, 4.95, 0.35, 4.95, 0.95, style="-|>", color=STRAY)
    label(ax, 5.05, 0.75, "v", fontsize=9, color=STRAY, ha="left")
    zl = np.linspace(5.6, 8.4, 7)
    hl = 0.55 + 0.35*np.sin(np.linspace(0.2, np.pi - 0.2, 7))
    ax.add_patch(mp.FancyBboxPatch((5.35, -1.2), 3.3, 2.4, boxstyle="round,pad=0.05",
                                   facecolor="none", edgecolor="0.6", lw=0.8, ls="--"))
    for z, h in zip(zl, hl):
        lens(ax, z, h, thickness=0.16)
    ax.fill([4.72, 5.6, 8.4, 9.2, 8.4, 5.6], [0.25, 0.6, 0.6, 0.0, -0.6, -0.6], color=LASER,
            alpha=0.12, zorder=1)
    ax.fill([4.72, 5.6, 5.6, 4.72], [0.25, 0.6, -0.6, -0.25], color=LASER, alpha=0.12, zorder=1)
    label(ax, 7.0, -1.45, "projection lens: 4× reduction,\nNA up to 1.35 (water immersion)",
          fontsize=8, va="top")
    ax.add_patch(mp.Rectangle((9.2, -0.9), 0.1, 1.8, facecolor="0.55", edgecolor="0.3", lw=0.8))
    ax.add_patch(mp.Rectangle((9.12, -0.9), 0.08, 1.8, facecolor="#e7a3a3", edgecolor="none"))
    label(ax, 9.25, 1.15, "wafer with resist", fontsize=8, va="bottom")
    arrow(ax, 9.6, 0.95, 9.6, 0.8, style="-|>", color=STRAY)
    label(ax, 9.7, 0.9, "v/4", fontsize=9, color=STRAY, ha="left")
    _finish(ax, (-1.5, 10.4), (-2.0, 1.5), title)


def tcc_overlap(ax, sigma=0.7, f1=0.75, f2=-0.6, title=None):
    """Sketch of the transmission cross coefficient (notebook 802, Hopkins imaging and SOCS) in the
    pupil plane, in units of NA/lambda: a source point s lets the orders f1
    and f2 pass if both s + f1 and s + f2 lie in the pupil, i.e. if s lies in
    the pupil shifted by -f1 and in the one shifted by -f2. TCC(f1, f2) is
    the source intensity integrated over that overlap; for a large source
    and orders far apart it shrinks, which is how partial coherence damps
    high frequencies.

    Parameters
    ----------
    ax : matplotlib Axes
    sigma : number, optional
        Radius of the (conventional) source relative to the NA.
    f1, f2 : numbers, optional
        Spatial frequencies of the two orders along x.
    title : str, optional
    """

    mp = _patches()
    xs = np.linspace(-2.2, 2.2, 801)
    X, Y = np.meshgrid(xs, xs)
    over = (np.hypot(X, Y) < sigma) & (np.hypot(X + f1, Y) < 1) & (np.hypot(X + f2, Y) < 1)
    ax.contourf(X, Y, over.astype(float), levels=[0.5, 1.5], colors=[ILLUMINATION], alpha=0.75,
                zorder=1)
    ax.add_patch(mp.Circle((0, 0), sigma, facecolor=ILLUMINATION, alpha=0.15, edgecolor=ILLUMINATION,
                           lw=1.5, zorder=2))
    for f, col, ls in ((f1, IMAGING, "-"), (f2, EMISSION, "--")):
        ax.add_patch(mp.Circle((-f, 0), 1.0, facecolor="none", edgecolor=col, lw=1.5, ls=ls,
                               zorder=3))
    ax.plot([0], [0], "k+", ms=8)
    for f, col in ((f1, IMAGING), (f2, EMISSION)):
        ax.plot([-f], [0], "o", ms=3, color=col)
    arrow(ax, 1.25, -1.05, 0.45, -0.5, color="#8a6400", lw=0.8)
    label(ax, 1.3, -1.05, "source, radius σ", fontsize=8, color="#8a6400", ha="left")
    label(ax, -f1 - 0.95, 0.95, f"pupil shifted\nby −f$_1$", fontsize=8, color=IMAGING, ha="right")
    label(ax, -f2 + 0.95, 0.95, f"pupil shifted\nby −f$_2$", fontsize=8, color=EMISSION, ha="left")
    label(ax, 0.0, -1.45, "TCC(f$_1$, f$_2$) = source light in the overlap (shaded):\n"
          "the source points for which both orders pass the pupil", fontsize=8, va="top")
    _finish(ax, (-2.6, 2.6), (-2.05, 1.45), title)


def mask_3d(ax, title=None):
    """Sketch of mask topography (notebooks 810 (rigorous mask), 811 (mask models compared) and 812 (FDTD mask for lithography)): the absorber is
    about as thick as the wavelength, so the light near an edge is not just
    cut off as in the thin (Kirchhoff) mask model: oblique light is shadowed
    by the absorber walls, the edges diffract and the transmitted phase
    depends on the angle of incidence.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    for k, (z0, name) in enumerate(((0.0, "thin mask (Kirchhoff)"), (5.2, "real mask: absorber ~ λ thick"))):
        ax.add_patch(mp.Rectangle((z0, 0.0), 4.2, 0.9, facecolor=GLASS, edgecolor=EDGE, lw=0.8))
        label(ax, z0 + 2.1, 0.45, "quartz blank", fontsize=8)
        h = 0.04 if k == 0 else 0.45
        for a in (0.4, 2.4):
            ax.add_patch(mp.Rectangle((z0 + a, -h), 1.4, h, facecolor="0.3", edgecolor="0.2", lw=0.6))
        for zz in np.linspace(z0 + 0.3, z0 + 3.9, 9):
            ax.annotate("", (zz - 0.25, 0.95), (zz - 0.55, 1.6), arrowprops=dict(
                arrowstyle="-|>", color=ILLUMINATION, lw=1.0, mutation_scale=8))
        label(ax, z0 + 2.1, 1.85, name, fontsize=9, va="bottom")
        yt = -1.5
        ax.plot([z0, z0 + 4.2], [yt - 0.5, yt - 0.5], color="0.6", lw=0.6)
        if k == 0:
            zs = [z0, z0 + 0.4, z0 + 0.4, z0 + 1.8, z0 + 1.8, z0 + 2.4, z0 + 2.4, z0 + 3.8, z0 + 3.8, z0 + 4.2]
            ys = [1, 1, 0, 0, 1, 1, 0, 0, 1, 1]
            ax.plot(zs, yt - 0.5 + 0.8*np.array(ys), color=IMAGING, lw=1.4)
            label(ax, z0 + 2.1, yt - 0.75, "transmission: sharp steps", fontsize=8, va="top")
        else:
            zz = np.linspace(z0, z0 + 4.2, 400)
            def edge(z, a):
                return 0.5*(1 + np.tanh((z - a)/0.08))
            t = 1 - edge(zz, z0 + 0.55) + edge(zz, z0 + 1.95) - edge(zz, z0 + 2.55) + edge(zz, z0 + 3.95)
            t = np.clip(t, 0, 1)*(1 + 0.12*np.sin(14*zz))
            ax.plot(zz, yt - 0.5 + 0.8*t, color=IMAGING, lw=1.4)
            ax.fill([z0 + 1.8, z0 + 1.8, z0 + 2.05], [0.0, -0.45, -0.45], color="0.5", alpha=0.35)
            label(ax, z0 + 2.15, -0.75, "shadow", fontsize=8, ha="left", color="0.3")
            label(ax, z0 + 2.1, yt - 0.75, "edges shifted and blurred, phase\ndepends on the angle",
                  fontsize=8, va="top")
    _finish(ax, (-0.3, 9.7), (-2.9, 2.2), title)


def radiance_geometry(ax, title=None):
    """Sketch of the definition of radiance (notebook 600, radiometry and photometry).

    A surface element dA sends the flux d^2 Phi into the small cone dOmega
    around a direction at the angle theta from its normal. Seen from that
    direction the element has the projected area dA cos(theta), and the
    radiance is the flux per projected area and solid angle,
    L = d^2 Phi/(dA cos(theta) dOmega). The right side shows why a
    Lambertian surface looks equally bright from every direction: its
    intensity falls as cos(theta), exactly as its projected area.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    P = _patches()
    # left: the element, its normal, the cone and the projected area
    w = 1.2
    ax.add_patch(P.Rectangle((-w/2, -0.08), w, 0.08, facecolor="0.8", edgecolor="0.3", lw=1.0,
                             zorder=3))
    label(ax, -w/2 - 0.1, -0.05, "dA", ha="right", fontsize=10)
    arrow(ax, 0, 0, 0, 2.3, color="0.3", text="normal", text_pos=(0.0, 2.45), fontsize=8)
    th = np.deg2rad(40.0)
    d = np.array([np.sin(th), np.cos(th)])
    L = 3.0
    half = np.deg2rad(7.0)
    for s in (-1, 1):
        a = th + s*half
        ax.plot([0, L*np.sin(a)], [0, L*np.cos(a)], color=ILLUMINATION, lw=1.0, zorder=4)
    tip = L*d
    ax.add_patch(P.Ellipse(tip, 2*L*np.tan(half), 0.16, angle=-np.rad2deg(th), facecolor=ILLUMINATION,
                           edgecolor=ILLUMINATION, alpha=0.35, zorder=4))
    label(ax, tip[0] + 0.35, tip[1] + 0.05, "dΩ", fontsize=10, ha="left")
    t = np.linspace(np.pi/2 - th, np.pi/2, 30)
    ax.plot(0.8*np.cos(t), 0.8*np.sin(t), color="0.2", lw=0.8)
    label(ax, 0.3, 1.0, "θ", fontsize=10)
    # projected area: the element seen along the direction
    c = 1.6*d
    ends = []
    for s in (-1, 1):
        e = np.array([s*w/2, 0.0])
        q = e + np.dot(c - e, d)*d
        ends.append(q)
        ax.plot([e[0], q[0]], [e[1], q[1]], color="#d6604d", lw=0.7, ls=":", zorder=4)
    ax.plot([ends[0][0], ends[1][0]], [ends[0][1], ends[1][1]], color="#d6604d", lw=2.5, zorder=5)
    label(ax, c[0] + 0.25, c[1] - 0.45, "dA cos θ", fontsize=9, ha="left", color="#d6604d")
    label(ax, -1.0, 3.3, r"$L = \dfrac{d^2\Phi}{dA\,\cos\theta\,d\Omega}$", fontsize=12, ha="left")
    # right: a Lambertian element, intensity lobe and projected area
    z0 = 5.0
    ax.add_patch(P.Rectangle((z0 - w/2, -0.08), w, 0.08, facecolor="0.8", edgecolor="0.3", lw=1.0,
                             zorder=3))
    tt = np.linspace(-np.pi/2, np.pi/2, 181)
    r = 2.2*np.cos(tt)
    ax.add_patch(P.Polygon(np.c_[z0 + r*np.sin(tt), r*np.cos(tt)], closed=True, facecolor="#e0a000",
                           edgecolor="#e0a000", alpha=0.25, zorder=2))
    for a in (0.0, 50.0, 75.0):
        ar = np.deg2rad(a)
        ax.plot([z0, z0 + 2.2*np.cos(ar)*np.sin(ar)], [0, 2.2*np.cos(ar)**2], color="0.3", lw=0.9,
                zorder=4)
    label(ax, z0, 2.45, r"Lambertian: $I(\theta) = I_0\cos\theta$", fontsize=9, va="bottom")
    label(ax, z0 + 1.4, -0.45, "L = I/(A cos θ) is the same in every direction:\n"
          "the surface looks equally bright from anywhere", fontsize=8, va="top")
    _finish(ax, (-1.8, 7.6), (-1.2, 3.8), title)


def cos4_law(ax, title=None):
    """Sketch of the cos^4 law of image irradiance (notebook 601, radiometry of images).

    A lens images a uniform Lambertian object at infinity. An off-axis
    image point at the field angle theta receives less light than the
    axis, for three reasons that multiply: the entrance pupil, seen from
    the field angle, is foreshortened to cos(theta) of its area; the image
    point is 1/cos(theta) farther from the exit pupil (cos^2 by the inverse
    square law); and the light falls obliquely onto the sensor (cos).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    zp, f = 0.0, 4.0
    h = 1.1
    lens(ax, zp, h, text="lens and pupil", text_y=-h - 0.25)
    th = np.deg2rad(32.0)
    # parallel beams: axial and oblique
    for y in (-0.8, 0.0, 0.8):
        ax.plot([-3.0, zp], [y, y], color=IMAGING, lw=1.0)
        ax.plot([zp, f], [y, 0.0], color=IMAGING, lw=1.0)
    yi = f*np.tan(th)
    for y in (-0.8, 0.0, 0.8):
        z0 = -3.0
        ax.plot([z0, zp], [y - (zp - z0)*np.tan(th), y], color=ILLUMINATION, lw=1.0)
        ax.plot([zp, f], [y, -yi], color=ILLUMINATION, lw=1.0)
    detector(ax, f, 2.6, text="sensor", text_y=2.85)
    label(ax, -1.6, 1.55, "① pupil seen obliquely:\n    area × cos θ", fontsize=9, ha="center",
          color=ILLUMINATION)
    label(ax, 2.0, 1.55, "② distance f/cos θ:\n    × cos² θ", fontsize=9, ha="center",
          color=ILLUMINATION)
    label(ax, f - 0.2, -yi - 0.15, "③ oblique incidence:\n    × cos θ", fontsize=9, ha="right",
          va="top", color=ILLUMINATION)
    ax.plot([zp, f], [0, -yi], color="0.3", lw=0.6, ls=":")
    t = np.linspace(-th, 0, 30)
    ax.plot(zp + 1.0*np.cos(t), 1.0*np.sin(t), color="0.2", lw=0.8)
    label(ax, zp + 1.15, -0.28, "θ", fontsize=10)
    label(ax, -3.1, -2.4, r"$E'(\theta) = E'(0)\,\cos^4\theta$  (no distortion, no vignetting)",
          fontsize=10, ha="left")
    _finish(ax, (-3.3, 6.6), (-3.2, 2.3), title)


# --------------------------------------------------------------------------
# field tracing (notebook 460)
# --------------------------------------------------------------------------

FIELD_COLOR = "#d6604d"
WAVE_COLOR = "#2a7ab9"
RAY_COLOR = "#e0a000"


def _operator_box(ax, z, y, text, color, width=1.0, height=0.36, fontsize=9):
    """A rounded box with an operator name."""
    mpatches = _patches()
    ax.add_patch(mpatches.FancyBboxPatch((z - width/2, y - height/2), width, height,
                                         boxstyle="round,pad=0.02,rounding_size=0.08",
                                         facecolor="white", edgecolor=color, lw=1.2, zorder=5))
    label(ax, z, y, text, fontsize=fontsize, color=color, zorder=6)


def field_tracing_chain(ax, title=None):
    """Sketch of a field tracing chain: a source field, free-space operators
    P between the components, component operators C, and a detector.

    The field travels from left to right. Every free-space step and every
    component is one operator acting on the field; the chain is their
    product, V_out = P3 C2 P2 C1 P1 V_source. Each free-space step chooses
    its own method (here: the spectrum of plane waves near the source, rays
    in the converging beam, the far field behind the pinhole).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    h = 0.6
    z_src, z_l, z_ap, z_det = 0.0, 2.6, 5.4, 8.6
    ax.add_patch(_patches().Rectangle((z_src - 0.5, -h), 0.5, 2*h, facecolor="0.3",
                                      edgecolor="none", zorder=4))
    label(ax, z_src - 0.25, 0.0, "source", color="white", rotation=90, fontsize=9, zorder=5)
    # beam: collimated, converging to a focus at the pinhole, diverging
    band(ax, [z_src, z_l], [h, h], [z_src, z_l], [-h, -h], color=FIELD_COLOR)
    band(ax, [z_l, z_ap], [h, 0.06], [z_l, z_ap], [-h, -0.06], color=FIELD_COLOR)
    band(ax, [z_ap, z_det], [0.06, 1.05], [z_ap, z_det], [-0.06, -1.05], color=FIELD_COLOR)
    lens(ax, z_l, 0.8)
    stop(ax, z_ap, 1.0, openings=((0.0, 0.08),), width=0.08)
    detector(ax, z_det, 1.15, width=0.12)
    # wavefronts: plane, converging, diverging
    for z in (0.8, 1.6):
        ax.plot([z, z], [-h + 0.05, h - 0.05], color="0.25", lw=1.0, zorder=5)
    for z in (3.5, 4.4):
        r = z_ap - z
        y = np.linspace(-(h*r/(z_ap - z_l)) + 0.03, h*r/(z_ap - z_l) - 0.03, 40)
        ax.plot(z_ap - np.sqrt(r**2 - y**2), y, color="0.25", lw=1.0, zorder=5)
    for z in (6.6, 7.7):
        r = z - z_ap
        ym = 1.0*r/(z_det - z_ap)
        y = np.linspace(-ym, ym, 40)
        ax.plot(z_ap + np.sqrt(r**2 - y**2), y, color="0.25", lw=1.0, zorder=5)
    # operators
    y_op = 1.45
    _operator_box(ax, (z_src + z_l)/2, y_op, "P₁: SPW", WAVE_COLOR)
    _operator_box(ax, z_l, y_op + 0.55, "C₁: lens", EDGE, width=0.95)
    _operator_box(ax, (z_l + z_ap)/2, y_op, "P₂: rays", RAY_COLOR)
    _operator_box(ax, z_ap, y_op + 0.55, "C₂: pinhole", EDGE, width=1.15)
    _operator_box(ax, (z_ap + z_det)/2, y_op, "P₃: far field", WAVE_COLOR, width=1.3)
    for z0, z1 in ((0.0, z_l), (z_l, z_ap), (z_ap, z_det)):
        arrow(ax, z0 + 0.1, 1.05, z1 - 0.1, 1.05, style="<|-|>", color="0.55", lw=0.7)
    label(ax, z_det + 0.06, -1.35, "detector:\n|E|², E_z, power …", va="top", fontsize=8)
    label(ax, z_src, -1.0, "V_source:\nE_x, E_y\non a grid", va="top", fontsize=8)
    label(ax, 4.3, -1.55, "V_out  =  P₃ · C₂ · P₂ · C₁ · P₁ · V_source", fontsize=11)
    _finish(ax, (-0.8, 9.6), (-1.85, 2.3), title)


def propagation_operators(ax, method="spw", title=None):
    """Sketch of what one free-space operator does.

    Parameters
    ----------
    ax : matplotlib Axes
    method : {"spw", "fresnel", "farfield", "geometric"}, optional
        "spw": the field is a sum of plane waves of all directions, each
        propagated exactly; "fresnel": the same for small angles only;
        "farfield": far away, every direction of the spectrum arrives at
        its own point; "geometric": every bit of the wavefront travels along
        its normal (a ray), which fails where rays cross.
    title : str, optional
    """

    if method not in ("spw", "fresnel", "farfield", "geometric"):
        raise ValueError("unknown method {!r}".format(method))
    a = 0.5
    stop(ax, 0.0, 1.4, openings=((0.0, a),), width=0.07)
    if method in ("spw", "fresnel"):
        angles = (np.radians([-35, -17, 0, 17, 35]) if method == "spw"
                  else np.radians([-8, -4, 0, 4, 8]))
        colors = ["#8e5ba8", "#2a7ab9", "0.2", "#2a7ab9", "#8e5ba8"]
        for th, c in zip(angles, colors):
            d = np.array([np.cos(th), np.sin(th)])
            for s in (1.3, 2.0, 2.7):
                # a short crest of the plane wave
                p = s*d
                t = np.array([-d[1], d[0]])
                ax.plot([p[0] - 0.14*t[0], p[0] + 0.14*t[0]], [p[1] - 0.14*t[1], p[1] + 0.14*t[1]],
                        color=c, lw=1.1)
            arrow(ax, 0.1, 0.0, 2.9*d[0], 2.9*d[1], color=c, lw=0.8)
        txt = ("all directions, exact:\nk_z = √(k² − k_x² − k_y²)" if method == "spw"
               else "small angles only:\nk_z ≈ k − (k_x² + k_y²)/2k")
        label(ax, 1.7, -1.75, txt, fontsize=9)
    elif method == "farfield":
        ax.plot([4.0*np.cos(t) for t in np.linspace(-0.45, 0.45, 50)],
                [4.0*np.sin(t) for t in np.linspace(-0.45, 0.45, 50)], color="0.3", lw=1.2, ls="--")
        for th, c in zip(np.radians([-20, -10, 0, 10, 20]),
                         ["#8e5ba8", "#2a7ab9", "0.2", "#2a7ab9", "#8e5ba8"]):
            arrow(ax, 0.1, 0.0, 3.95*np.cos(th), 3.95*np.sin(th), color=c, lw=0.9)
            ax.plot(4.0*np.cos(th), 4.0*np.sin(th), "o", color=c, ms=4, zorder=6)
        label(ax, 2.2, -1.75, "far away: each direction θ\nlands at its own point", fontsize=9)
    else:
        f = 3.0
        for y in np.linspace(-a + 0.05, a - 0.05, 7):
            ax.plot([0.0, f + 1.0], [y, y - (f + 1.0)*y/f], color=RAY_COLOR, lw=1.0)
        for s in (0.9, 1.9):
            r = f - s
            yy = np.linspace(-a*r/f, a*r/f, 30)
            ax.plot(f - np.sqrt(r**2 - yy**2), yy, color="0.25", lw=1.1)
        ax.plot(f, 0.0, "x", color="#c0392b", ms=8, mew=2)
        label(ax, f, 0.35, "rays cross:\nfails here", color="#c0392b", fontsize=8, va="bottom")
        label(ax, 1.7, -1.75, "each piece of the wavefront\nfollows its normal (a ray)", fontsize=9)
    names = {"spw": "spectrum of plane waves", "fresnel": "Fresnel",
             "farfield": "far field", "geometric": "geometrical optics"}
    _finish(ax, (-0.4, 4.4), (-2.2, 1.8), names[method] if title is None else title)


def _refract(d, nrm, n1, n2):
    """Refract the unit direction d at a surface with unit normal nrm
    (pointing against d) from index n1 into n2."""
    cos_i = -np.dot(nrm, d)
    r = n1/n2
    k = 1 - r**2*(1 - cos_i**2)
    return r*d + (r*cos_i - np.sqrt(k))*nrm


def ball_lens_handover(ax, n=1.5, gap=0.25, title=None):
    """Sketch of field tracing through a ball lens: rays through the glass
    (geometrical optics with Fresnel coefficients at both surfaces), a
    hand-over plane a short gap behind the sphere, and wave propagation
    through the aberrated focus, where the rays cross (the caustic).

    Parameters
    ----------
    ax : matplotlib Axes
    n : number, optional
        Refractive index of the sphere.
    gap : number, optional
        Distance of the hand-over plane behind the sphere (radius 1).
    title : str, optional
    """

    a = 1.0
    t = np.linspace(0, 2*np.pi, 200)
    ax.add_patch(_patches().Polygon(np.c_[a*np.cos(t), a*np.sin(t)], closed=True,
                                    facecolor=GLASS, edgecolor=EDGE, lw=1.2, zorder=2))
    z_hand = a + gap
    z_end = 3.4
    ax.add_patch(_patches().Rectangle((z_hand, -1.25), z_end - z_hand, 2.5, facecolor=WAVE_COLOR,
                                      alpha=0.08, edgecolor="none", zorder=0))
    for h in np.linspace(-0.62, 0.62, 11):
        z1 = -np.sqrt(a**2 - h**2)
        p1 = np.array([z1, h])
        d1 = _refract(np.array([1.0, 0.0]), p1/a, 1.0, n)
        # second intersection with the sphere
        b = np.dot(p1, d1)
        s = -2*b
        p2 = p1 + s*d1
        d2 = _refract(d1, -p2/a, n, 1.0)
        s3 = (z_hand - p2[0])/d2[0]
        p3 = p2 + s3*d2
        s4 = (z_end - p2[0])/d2[0]
        p4 = p2 + s4*d2
        ax.plot([-2.0, z1], [h, h], color=RAY_COLOR, lw=0.9, zorder=3)
        ax.plot([p1[0], p2[0], p3[0]], [p1[1], p2[1], p3[1]], color=RAY_COLOR, lw=0.9, zorder=3)
        ax.plot([p3[0], p4[0]], [p3[1], p4[1]], color=RAY_COLOR, lw=0.6, ls=":", zorder=3)
    ax.plot([z_hand, z_hand], [-1.25, 1.25], color="0.3", lw=1.2, ls="--", zorder=4)
    f_par = n*a/(2*(n - 1))
    ax.plot(f_par, 0.0, "o", color=WAVE_COLOR, ms=4, zorder=5)
    label(ax, f_par + 0.05, -0.9, "paraxial\nfocus", fontsize=8, va="top", color=WAVE_COLOR)
    ax.plot([f_par, f_par], [-0.9, -0.05], color=WAVE_COLOR, lw=0.6)
    label(ax, -1.0, 1.45, "Trace: rays through the glass\n(local plane waves, Fresnel at each surface)",
          fontsize=9, color="#a07000", va="bottom")
    label(ax, 2.35, 1.45, "Propagate: waves\nthrough the caustic", fontsize=9, color=WAVE_COLOR,
          va="bottom")
    label(ax, z_hand - 0.08, -1.0, "hand-over\nplane (gap)", fontsize=8, va="top", ha="right")
    _finish(ax, (-2.1, 3.5), (-1.9, 2.15), title)


def mach_zehnder_defect(ax, title=None):
    """Sketch of a Mach-Zehnder interferometer with a plate in the
    reference arm and a weak lens with a small defect in the test arm; the
    camera records the interference of both arms (Newton's rings of the
    lens, disturbed by the diffraction pattern of the defect).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    h = 0.3
    z_bs1, z_bs2, z_cam, y_ref = 1.0, 4.6, 5.8, 2.0
    ax.add_patch(_patches().Rectangle((-0.6, -h), 0.6, 2*h, facecolor="0.3", edgecolor="none",
                                      zorder=4))
    label(ax, -0.3, 0.0, "plane\nwave", color="white", fontsize=7, zorder=5)
    band(ax, [0.0, z_bs1], [h, h], [0.0, z_bs1], [-h, -h], color=LASER)
    # test arm: straight through
    band(ax, [z_bs1, z_bs2], [h, h], [z_bs1, z_bs2], [-h, -h], color=TEST)
    z_lens = 2.8
    lens(ax, z_lens, 0.45, thickness=0.12)
    ax.plot(z_lens + 0.06, 0.12, "o", color="0.1", ms=4, zorder=6)
    label(ax, z_lens, -0.6, "lens R = 1 m\nwith a small defect", va="top", fontsize=8, color=TEST)
    # reference arm: up, across, down
    band(ax, [z_bs1 - h, z_bs1 - h, z_bs2 + h, z_bs2 + h], [0.0, y_ref + h, y_ref + h, 0.0],
         [z_bs1 + h, z_bs1 + h, z_bs2 - h, z_bs2 - h], [0.0, y_ref - h, y_ref - h, 0.0],
         color=REFERENCE, alpha=0.15)
    ax.add_patch(_patches().Rectangle((z_lens - 0.07, y_ref - 0.42), 0.14, 0.84, facecolor=GLASS,
                                      edgecolor=EDGE, lw=1, zorder=4))
    label(ax, z_lens, y_ref + 0.5, "2 mm plate", va="bottom", fontsize=8, color=REFERENCE)
    mirror(ax, z_bs1, y_ref, 0.6, np.pi/4)
    mirror(ax, z_bs2, y_ref, 0.6, -np.pi/4)
    band(ax, [z_bs2, z_cam], [h, h], [z_bs2, z_cam], [-h, -h], color="#8e5ba8")
    beam_splitter(ax, z_bs1, 0.0, 0.6, "/", text="splitter", text_dy=-0.45)
    beam_splitter(ax, z_bs2, 0.0, 0.6, "\\", text="combiner", text_dy=-0.45)
    detector(ax, z_cam, 0.5, width=0.08)
    label(ax, z_cam + 0.04, -0.6, "camera", va="top", fontsize=8)
    label(ax, 2.8, y_ref + 0.95, "Parallel(reference arm, test arm)", fontsize=9, va="bottom")
    _finish(ax, (-0.8, 6.5), (-1.25, y_ref + 1.35), title)


def babinet_split(ax, title=None):
    """Sketch of Babinet's principle for a small obstruction: the field
    behind an opaque particle is the unobstructed field minus the field
    that would pass through a hole of the particle's shape. The second part
    is small and lives on its own fine grid.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    s = 1.6
    centers = (0.0, 2.6, 5.2)
    for zc in centers:
        ax.add_patch(mpatches.Rectangle((zc - s/2, -s/2), s, s, facecolor="white", edgecolor="0.6",
                                        lw=0.8, zorder=1))
    # 1: beam with an obstruction
    ax.add_patch(mpatches.Rectangle((centers[0] - 0.65, -0.65), 1.3, 1.3, facecolor=LASER,
                                    alpha=0.45, edgecolor="none", zorder=2))
    ax.add_patch(mpatches.Circle((centers[0] + 0.25, 0.15), 0.12, facecolor="0.1", zorder=3))
    # 2: unobstructed beam
    ax.add_patch(mpatches.Rectangle((centers[1] - 0.65, -0.65), 1.3, 1.3, facecolor=LASER,
                                    alpha=0.45, edgecolor="none", zorder=2))
    # 3: small part on its own fine grid
    zc = centers[2]
    g = 0.24
    for v in np.linspace(-g, g, 7):
        ax.plot([zc + 0.25 + v, zc + 0.25 + v], [0.15 - g, 0.15 + g], color="0.7", lw=0.5, zorder=2)
        ax.plot([zc + 0.25 - g, zc + 0.25 + g], [0.15 + v, 0.15 + v], color="0.7", lw=0.5, zorder=2)
    ax.add_patch(mpatches.Circle((zc + 0.25, 0.15), 0.12, facecolor=LASER, alpha=0.8, zorder=3))
    label(ax, 1.3, 0.0, "=", fontsize=18)
    label(ax, 3.9, 0.0, "−", fontsize=18)
    label(ax, centers[0], -1.0, "field behind\nthe defect", fontsize=8, va="top")
    label(ax, centers[1], -1.0, "unobstructed field\n(coarse grid)", fontsize=8, va="top")
    label(ax, centers[2], -1.0, "field on the defect\n(own fine grid)", fontsize=8, va="top")
    _finish(ax, (-1.0, 6.2), (-1.65, 1.0), title)


def _plano_convex_ray(y0, R, t, n=1.5):
    """A ray parallel to the axis at the height y0 through a spherical
    plano-convex lens, curved front (radius R, vertex at z = 0) and flat back
    at z = t. Returns the vertices (front, back) and the exit direction."""

    zf = R - np.sqrt(R**2 - y0**2)
    p1 = np.array([zf, y0])
    d1 = _refract(np.array([1.0, 0.0]), (p1 - [R, 0.0])/R, 1.0, n)
    p2 = p1 + (t - zf)/d1[0]*d1
    d2 = _refract(d1, np.array([-1.0, 0.0]), n, 1.0)
    return np.array([p1, p2]), d2


def diode_collimator(ax, astigmatism=True, title=None):
    """Sketch of a laser diode collimated by an asphere and focused by a
    second lens. The emitter radiates from a waist at its facet in one
    direction and from a waist a little in front of it in the other
    (astigmatism); the collimator, stigmatic for the first waist, leaves the
    beam from the second one slightly divergent, and the focusing lens images the two waists to two
    foci.

    Parameters
    ----------
    ax : matplotlib Axes
    astigmatism : bool, optional
        Draw the second waist and the split focus.
    title : str, optional
    """

    mpatches = _patches()
    n, f1, a1 = 1.5, 1.3, 0.85
    sag, _, z_v = _hyperbolic_lens(a1, f1, n, edge=0.06)
    # the collimator: hyperbolic face towards the emitter (mirror image of
    # _hyperbolic_lens), focus at z = 0
    z_flat = f1 + z_v
    yy = np.linspace(-a1, a1, 81)
    pts = np.r_[np.c_[z_flat - z_v - sag(yy), yy], np.c_[np.full(2, z_flat), [a1, -a1]]]
    ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1,
                                  zorder=3))
    z_l2, f2, z_end = 4.6, 1.9, 7.0
    lens(ax, z_l2, 0.9, thickness=0.16)
    ax.add_patch(mpatches.Rectangle((-0.75, -0.18), 0.75, 0.36, facecolor="0.8", edgecolor="0.4",
                                    lw=0.8, zorder=4))
    label(ax, -0.37, -0.25, "laser diode", fontsize=8, va="top")
    for h in np.linspace(-0.7, 0.7, 9):
        verts, e = _lens_ray(h, 0.0, a1, f1, n, z_start=0.0)
        # mirror the collimated-to-focus ray of _lens_ray about the lens
        zq, yq = z_flat - verts[2, 0], verts[2, 1]
        ax.plot([0.0, zq, z_flat, z_l2], [0.0, yq, h, h], color=LASER, lw=0.9, zorder=2)
        ax.plot([z_l2, z_l2 + f2], [h, 0.0], color=LASER, lw=0.9, zorder=2)
        ax.plot([z_l2 + f2, z_end], [0.0, -h*(z_end - z_l2 - f2)/f2], color=LASER, lw=0.6,
                ls=":", zorder=2)
    label(ax, f1 - 0.2, -a1 - 0.12, "asphere\n(collimator)", va="top", fontsize=8)
    label(ax, z_l2, -1.02, "focusing\nlens", va="top", fontsize=8)
    label(ax, (z_flat + z_l2)/2, 0.95, "collimated beam", fontsize=8, color=LASER)
    if astigmatism:
        d = 0.3
        ax.plot(0.0, 0.0, "o", color=REFERENCE, ms=4, zorder=7)
        ax.plot(d, 0.0, "o", color=LASER, ms=4, zorder=7)
        label(ax, -0.05, 0.42, "waist x", fontsize=8, color=REFERENCE, ha="right")
        label(ax, d + 0.05, 0.42, "waist y", fontsize=8, color=LASER, ha="left")
        arrow(ax, 0.0, -0.45, d, -0.45, color="0.2", style="<|-|>")
        label(ax, d/2, -0.58, "Δ", fontsize=8, va="top")
        zf = z_l2 + f2
        dd = 0.45
        ax.plot(zf, 0.0, "o", color=REFERENCE, ms=4, zorder=7)
        ax.plot(zf + dd, 0.0, "o", color=LASER, ms=4, zorder=7)
        arrow(ax, zf, -0.55, zf + dd, -0.55, color="0.2", style="<|-|>")
        label(ax, zf + dd/2, -0.68, "≈ Δ (f₂/f₁)²", fontsize=8, va="top")
        label(ax, zf - 0.05, 0.25, "x focus", fontsize=8, color=REFERENCE, ha="right")
        label(ax, zf + dd + 0.05, 0.25, "y focus", fontsize=8, color=LASER, ha="left")
    _finish(ax, (-0.9, 7.1), (-1.45, 1.15), title)


def fibre_coupling(ax, lens="aspheric", title=None):
    """Sketch of a collimated Gaussian beam focused into a single-mode
    fibre. A spherical lens focuses the outer rays short of the paraxial
    focus (spherical aberration), an asphere brings all of them to one
    point. The coupling efficiency is the overlap of the focused field with
    the fibre mode.

    Parameters
    ----------
    ax : matplotlib Axes
    lens : str, optional
        "aspheric" (a plano-convex lens with a hyperbolic back) or
        "spherical" (a plano-convex lens with the curved side towards the
        beam).
    title : str, optional
    """

    mpatches = _patches()
    n, f, a = 1.5, 2.0, 0.8
    z_lens, w = 1.4, 0.32
    s = np.linspace(-1.0, 1.0, 101)
    # Gaussian beam profile on the left
    ax.plot(0.25 + 0.35*np.exp(-2*s**2/(w/0.75)**2*0.75**2), 0.75*s, color=LASER, lw=1.1,
            zorder=4)
    rays = np.linspace(-0.65, 0.65, 11)
    if lens == "spherical":
        R, t = (n - 1)*f, 0.5
        zz = np.linspace(-a, a, 81)
        front = R - np.sqrt(R**2 - zz**2)
        z_back = z_lens + t
        pts = np.r_[np.c_[z_lens + front, zz], np.c_[np.full(2, z_back), [a, -a]]]
        ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1,
                                      zorder=3))
        z_focus = z_back + f - t/n
        for h in rays:
            verts, e = _plano_convex_ray(h, R, t, n)
            verts = verts + [z_lens, 0.0]
            p_end = verts[1] + (z_focus + 0.5 - verts[1, 0])/e[0]*e
            ax.plot([0.0, verts[0, 0], verts[1, 0], p_end[0]], [h, h, verts[1, 1], p_end[1]],
                    color=LASER, lw=0.9, zorder=2)
        label(ax, z_lens + 0.2, -a - 0.12, "spherical lens", va="top", fontsize=8)
        label(ax, z_focus - 0.75, 0.62, "outer rays focus\nshort (spherical\naberration)",
              fontsize=8, color=STRAY, va="bottom")
    else:
        sag, _, z_v = _hyperbolic_lens(a, f, n)
        yy = np.linspace(-a, a, 81)
        pts = np.r_[np.c_[np.full(2, z_lens), [-a, a]], np.c_[z_lens + z_v + sag(yy[::-1]), yy[::-1]]]
        ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1,
                                      zorder=3))
        z_focus = z_lens + z_v + f
        for h in rays:
            verts, e = _lens_ray(h, 0.0, a, f, n, z_start=0.0)
            verts = verts + [z_lens, 0.0]
            p_end = verts[2] + (z_focus + 0.5 - verts[2, 0])/e[0]*e
            ax.plot([0.0, verts[1, 0], verts[2, 0], p_end[0]], [h, h, verts[2, 1], p_end[1]],
                    color=LASER, lw=0.9, zorder=2)
        label(ax, z_lens + 0.2, -a - 0.12, "asphere", va="top", fontsize=8)
        label(ax, z_focus - 0.75, 0.62, "all rays meet\nin one point", fontsize=8,
              color=EMISSION, va="bottom")
    # fibre: cladding and core, the mode profile on its face
    z_f = z_focus
    ax.add_patch(mpatches.Rectangle((z_f, -0.42), 2.0, 0.84, facecolor="#eeeeee",
                                    edgecolor="0.5", lw=0.8, zorder=1))
    ax.add_patch(mpatches.Rectangle((z_f, -0.07), 2.0, 0.14, facecolor="#f6d7b0",
                                    edgecolor="0.5", lw=0.6, zorder=1.5))
    ax.plot(z_f + 1.25 + 0.35*np.exp(-2*(s*0.42)**2/0.07**2), s*0.42, color=REFERENCE, lw=1.1,
            zorder=4)
    label(ax, z_f + 1.0, -0.55, "single-mode fibre", va="top", fontsize=8)
    label(ax, z_f + 1.25, 0.55, "mode M", fontsize=8, color=REFERENCE, va="bottom")
    label(ax, 0.4, -0.9, "Gaussian\nbeam E", fontsize=8, color=LASER, va="top")
    label(ax, z_f + 1.0, 1.05, "η = |∫ E·M* dA|² / (P_E P_M)", fontsize=9)
    _finish(ax, (-0.1, z_f + 2.1), (-1.25, 1.25), title)


# ---------------------------------------------------------------- fibres (notebooks 720 (light in a fibre) to 725 (fibre link))

CORE = "#cfe3f3"
CLADDING = "#eef4f8"
FIBRE_EDGE = "#4a6f8a"
FIBRE_RAY = "#d6604d"


def _fibre_body(ax, z0, z1, a, b, y0=0.0, core=CORE, clad=CLADDING, zorder=1):
    """A longitudinal section of a fibre around y0: core |y - y0| < a,
    cladding a < |y - y0| < b."""
    P = _patches()
    ax.add_patch(P.Rectangle((z0, y0 - b), z1 - z0, 2*b, facecolor=clad, edgecolor=FIBRE_EDGE, lw=0.8,
                             zorder=zorder))
    ax.add_patch(P.Rectangle((z0, y0 - a), z1 - z0, 2*a, facecolor=core, edgecolor="none",
                             zorder=zorder))
    for s in (-1, 1):
        ax.plot([z0, z1], [y0 + s*a, y0 + s*a], color=FIBRE_EDGE, lw=0.6, ls="--", zorder=zorder + 1)


def _zigzag(z0, z1, y0, slope, a):
    """A meridional ray bouncing between y = -a and y = a."""
    z = np.linspace(z0, z1, 800)
    y = y0 + slope*(z - z0)
    return z, _fold(y, a)


def fibre_types(ax, title=None):
    """Sketch of the three classic fibres (notebook 720, light in a fibre).

    For a step-index multimode, a graded-index multimode and a step-index
    single-mode fibre: the cross section, the index profile n(r) and rays
    in a longitudinal section. In the step-index core rays zigzag at
    different angles and arrive at different times; in the graded core they
    are bent back smoothly, the steep ones travel through the faster outer
    glass and all arrive almost together; the single-mode core is so thin
    that only one mode (no ray picture) propagates.
    """

    P = _patches()
    rows = [("step-index multimode", 0.55, "step"), ("graded-index multimode", 0.55, "graded"),
            ("single mode", 0.12, "step")]
    for i, (name, a, kind) in enumerate(rows):
        y0 = -2.0*i
        b = 0.8
        # cross section
        ax.add_patch(P.Circle((0, y0), b, facecolor=CLADDING, edgecolor=FIBRE_EDGE, lw=0.8))
        if kind == "graded":
            for k, r in enumerate(np.linspace(a, 0.05, 8)):
                c = np.array([0xee, 0xf4, 0xf8]) + (np.array([0x8f, 0xb8, 0xd8]) - [0xee, 0xf4, 0xf8])*(k + 1)/8
                ax.add_patch(P.Circle((0, y0), r, facecolor="#%02x%02x%02x" % tuple(c.astype(int)),
                                      edgecolor="none"))
        else:
            ax.add_patch(P.Circle((0, y0), a, facecolor="#8fb8d8", edgecolor=FIBRE_EDGE, lw=0.6))
        label(ax, 0, y0 - 1.0, name, fontsize=9, va="top")
        # index profile n(r), r vertical
        zp = 1.4
        r = np.linspace(-b, b, 401)
        if kind == "graded":
            n = np.where(np.abs(r) < a, 1 - (r/a)**2, 0.0)
        else:
            n = (np.abs(r) < a).astype(float)
        ax.plot([zp, zp], [y0 - b, y0 + b], color="0.4", lw=0.7)
        ax.plot(zp + 0.5*n, y0 + r, color=FIBRE_EDGE, lw=1.4)
        label(ax, zp + 0.25, y0 + b + 0.12, "n(r)", fontsize=8)
        # longitudinal section with rays
        z0, z1 = 2.6, 8.6
        _fibre_body(ax, z0, z1, a, b*0.85 if a < 0.3 else b, y0)
        ax.plot([z0, z1], [y0, y0], color="0.6", lw=0.5, ls=":", zorder=2)
        if kind == "step" and a > 0.3:
            for s, c in ((0.0, IMAGING), (0.18, "#5aa469"), (0.36, FIBRE_RAY)):
                z, y = _zigzag(z0, z1, 0.0, s, a)
                ax.plot(z, y0 + y, color=c, lw=1.1, zorder=3)
        elif kind == "graded":
            z = np.linspace(z0, z1, 400)
            for amp, c in ((0.0, IMAGING), (0.25, "#5aa469"), (0.48, FIBRE_RAY)):
                ax.plot(z, y0 + amp*np.sin(2*np.pi*(z - z0)/2.0), color=c, lw=1.1, zorder=3)
        else:
            z = np.linspace(z0, z1, 400)
            ax.plot(z, y0 + 0*z, color=FIBRE_RAY, lw=2.0, zorder=3)
            ax.fill_between(z, y0 - 0.2, y0 + 0.2, color=FIBRE_RAY, alpha=0.15, lw=0, zorder=2)
            label(ax, (z0 + z1)/2, y0 + 0.5, "one mode, field wider than the core", fontsize=8)
        # pulses in and out
        zi, zo = z1 + 0.35, z1 + 1.6
        tt = np.linspace(-0.5, 0.5, 200)
        width = {"step": 0.22, "graded": 0.08}[kind] if a > 0.3 else 0.05
        ax.plot(zi + 0.4 + tt*0.9, y0 - 0.4 + 0.8*np.exp(-(tt/0.05)**2), color="0.3", lw=1.0)
        ax.plot(zo + 0.4 + tt*0.9, y0 - 0.4 + 0.8*0.05/width*np.exp(-(tt/width)**2)*min(1, 4*width),
                color="0.3", lw=1.0)
        label(ax, zi + 0.4, y0 - 0.65, "in", fontsize=7)
        label(ax, zo + 0.4, y0 - 0.65, "out", fontsize=7)
    _finish(ax, (-1.0, 11.0), (-5.3, 1.1), title)


def fibre_acceptance(ax, n0=1.0, n1=1.48, n2=1.46, title=None):
    """Sketch of the acceptance angle of a fibre (notebook 720, light in a fibre).

    A ray from the medium n0 hits the flat end face at the angle theta_0,
    is refracted into the core and meets the core-cladding interface at
    90° - theta_1. It is totally reflected if that angle exceeds the
    critical angle arcsin(n2/n1), which gives n0 sin(theta_max) =
    sqrt(n1**2 - n2**2) = NA. A steeper ray (dashed) is partly refracted
    into the cladding at every reflection and lost.
    """

    P = _patches()
    a, b = 1.0, 1.8
    _fibre_body(ax, 0.0, 9.0, a, b)
    ax.plot([0, 0], [-b, b], color=FIBRE_EDGE, lw=1.2, zorder=3)
    label(ax, 8.0, 0.0, "core  $n_1$", fontsize=9)
    label(ax, 8.0, 1.4, "cladding  $n_2$", fontsize=9)
    label(ax, -2.8, 0.4, "$n_0$", fontsize=10)
    NA = np.sqrt(n1**2 - n2**2)
    # the acceptance cone (exaggerated angles for the drawing)
    th0 = np.radians(30.0)
    th1 = np.arcsin(np.sin(th0)/1.5)
    for s in (-1, 1):
        ax.plot([-3.0, 0], [s*3.0*np.tan(th0), 0], color=ILLUMINATION, lw=0.8, zorder=2)
    ax.add_patch(P.Polygon([[-3.0, 3.0*np.tan(th0)], [0, 0], [-3.0, -3.0*np.tan(th0)]],
                           facecolor=ILLUMINATION, alpha=0.15, edgecolor="none", zorder=1))
    # the edge ray: in at -theta0 from below, refracted, totally reflected
    z_hit = a/np.tan(th1)
    zs = [-3.0, 0.0]
    ys = [-3.0*np.tan(th0), 0.0]
    z, y = 0.0, 0.0
    s = 1
    while z < 9.0:
        z_new = min(z + 2*a/np.tan(th1) if z > 0 else z + z_hit, 9.0)
        y = y + s*np.tan(th1)*(z_new - z)
        z = z_new
        zs.append(z)
        ys.append(y)
        s = -s
    ax.plot(zs, ys, color=FIBRE_RAY, lw=1.4, zorder=4)
    # a steeper ray, refracted out at the first hit
    th0b = np.radians(50.0)
    th1b = np.arcsin(np.sin(th0b)/1.5)
    zb = a/np.tan(th1b)
    ax.plot([-2.0, 0, zb], [-2.0*np.tan(th0b), 0, a], color="0.4", lw=1.0, ls="--", zorder=4)
    ax.plot([zb, zb + 0.7], [a, b], color="0.4", lw=1.0, ls="--", zorder=4)
    label(ax, zb + 0.9, b + 0.2, "steeper: refracted into the cladding", fontsize=8, ha="left")
    # angles
    t = np.linspace(np.pi, np.pi + th0, 20)
    ax.plot(1.4*np.cos(t), 1.4*np.sin(t), color="0.2", lw=0.8)
    label(ax, -1.75, -0.4, r"$\theta_{max}$", fontsize=10)
    t = np.linspace(0, th1, 20)
    ax.plot(1.3*np.cos(t), 1.3*np.sin(t), color="0.2", lw=0.8)
    label(ax, 1.6, 0.2, r"$\theta_1$", fontsize=9)
    label(ax, zs[2], a - 0.3, r"$\geq\theta_c$", fontsize=9, va="top")
    label(ax, 4.5, -2.35, r"TIR for $\sin(90° - \theta_1) \geq n_2/n_1$:   "
          r"$n_0 \sin\theta_{max} = \sqrt{n_1^2 - n_2^2} = \mathrm{NA}$", fontsize=10)
    _finish(ax, (-3.3, 9.4), (-2.7, 2.4), title)


def skew_ray_end_view(ax, title=None):
    """Sketch of a meridional and a skew ray seen along the fibre axis
    (notebook 720, light in a fibre).

    The meridional ray passes through the axis and stays in one plane. The
    skew ray never meets the axis: its projection is a polygon of equal
    chords that touches an inner circle of radius r_min (its caustic). The
    angular momentum l_bar = n1 sin(theta_z) r_min/a is conserved, and
    together with beta_bar = n1 cos(theta_z) it decides whether the ray is
    bound, tunnelling or refracting.
    """

    P = _patches()
    a = 1.0
    for x0, name in ((0.0, "meridional"), (2.7, "skew")):
        ax.add_patch(P.Circle((x0, 0), 1.35, facecolor=CLADDING, edgecolor=FIBRE_EDGE, lw=0.8))
        ax.add_patch(P.Circle((x0, 0), a, facecolor=CORE, edgecolor=FIBRE_EDGE, lw=0.8))
        label(ax, x0, -1.6, name, fontsize=9)
    ax.plot([-a, a], [0.3*0, 0], color=FIBRE_RAY, lw=1.4)
    ax.plot([-0.7*a, 0.7*a], [-0.714*a, 0.714*a], color=FIBRE_RAY, lw=0.6, alpha=0.4)
    ax.plot(0, 0, "k+", ms=6)
    # skew ray: chords at the distance rmin
    rmin = 0.55
    phi0 = np.arccos(rmin)
    ang = np.arange(9)*2*phi0 + 0.3
    ax.plot(2.7 + a*np.cos(ang), a*np.sin(ang), color=FIBRE_RAY, lw=1.2)
    ax.add_patch(P.Circle((2.7, 0), rmin, facecolor="none", edgecolor="0.4", lw=0.7, ls=":"))
    ax.plot([2.7, 2.7 + rmin*np.cos(0.3 + phi0)], [0, rmin*np.sin(0.3 + phi0)], color="0.3", lw=0.8)
    label(ax, 2.7 + 0.1, 0.32, r"$r_{min}$", fontsize=9, ha="left")
    ax.plot(2.7, 0, "k+", ms=6)
    _finish(ax, (-1.6, 4.3), (-1.85, 1.5), title)


def slab_transverse_resonance(ax, title=None):
    """Sketch of a ray in a slab waveguide and the transverse resonance
    condition (notebook 721, fibre modes).

    A plane wave bounces between the two interfaces at the angle theta to
    the axis. After a round trip across the slab (thickness d) its phase has
    grown by 2 k n1 d sin(theta) minus the two phase shifts 2 phi of total
    internal reflection; the wave repeats itself (and is a mode) only when
    this is a multiple of 2 pi. The propagation constant is
    beta = k n1 cos(theta).
    """

    d = 1.0
    _fibre_body(ax, 0, 8.0, d/2, 1.2)
    th = np.radians(22.0)
    z, y = _zigzag(0.0, 8.0, -0.5, np.tan(th), d/2)
    ax.plot(z, y, color=FIBRE_RAY, lw=1.4, zorder=3)
    # wavefronts perpendicular to the upgoing ray
    for zc in (1.0, 1.3, 1.6):
        yc = -0.5 + np.tan(th)*(zc - 0.0)
        u = np.array([-np.sin(th), np.cos(th)])*0.22
        ax.plot([zc - u[0], zc + u[0]], [yc - u[1], yc + u[1]], color="0.3", lw=0.9, zorder=4)
    arrow(ax, 0.2, -0.95, 1.2, -0.95, color="0.3", text=r"$\beta = k n_1\cos\theta$",
          text_pos=(1.5, -0.95), ha="left")
    zr = 0.5/np.tan(th)*2
    label(ax, 3.0, 0.0, r"$n_1$", fontsize=10)
    label(ax, 7.0, 0.85, r"$n_2$", fontsize=10)
    label(ax, 7.0, -0.85, r"$n_2$", fontsize=10)
    arrow(ax, 8.3, -0.5, 8.3, 0.5, style="<|-|>", color="0.3", text="d", text_pos=(8.5, 0.0))
    t = np.linspace(0, th, 20)
    ax.plot(0.0 + 0.7*np.cos(t) + 0.0, -0.5 + 0.7*np.sin(t), color="0.2", lw=0.8)
    label(ax, 0.85, -0.38, r"$\theta$", fontsize=9)
    label(ax, 4.0, 1.55, r"mode: $2 k n_1 d \sin\theta - 2\varphi_{TIR}(\theta) = 2\pi m$", fontsize=10)
    _finish(ax, (-0.2, 9.0), (-1.3, 1.9), title)


def dispersion_mechanisms(ax, title=None):
    """Sketch of the three ways a pulse spreads in a fibre (notebooks 722 (dispersion in fibres)
    and 723 (pulse broadening)).

    Intermodal: the same wavelength in different modes (ray angles) takes
    different times. Chromatic: different wavelengths of the source travel
    at different group velocities, through the glass (material dispersion)
    and through the change of the mode with the wavelength (waveguide
    dispersion). Polarization mode: the two polarizations of the single mode
    see a small random birefringence.
    """

    rows = [("intermodal", ("modes", (IMAGING, "#5aa469", FIBRE_RAY))),
            ("chromatic", ("wavelengths", ("#3b4cc0", "#5aa469", "#b40426"))),
            ("polarization mode", ("polarizations", ("#8e5ba8", "#e0a000")))]
    for i, (name, (what, colors)) in enumerate(rows):
        y0 = -1.6*i
        _fibre_body(ax, 1.5, 6.5, 0.25, 0.45, y0)
        tt = np.linspace(-0.4, 0.4, 200)
        ax.plot(0.5 + tt, y0 - 0.35 + 0.7*np.exp(-(tt/0.08)**2), color="0.25", lw=1.2)
        for k, c in enumerate(colors):
            shift = (k - (len(colors) - 1)/2)*0.22
            ax.plot(7.6 + shift + tt, y0 - 0.35 + 0.55*np.exp(-(tt/0.08)**2), color=c, lw=1.2)
        label(ax, -0.2, y0, name, fontsize=9, ha="right")
        label(ax, 4.0, y0 + 0.62, f"different {what}, different group delays", fontsize=8)
    _finish(ax, (-2.8, 8.6), (-3.9, 1.0), title)


def fibre_bragg_grating(ax, title=None):
    """Sketch of a fibre Bragg grating (notebook 724, fibre Bragg gratings).

    A periodic index modulation of period Lambda in the core reflects the
    narrow band around the Bragg wavelength lambda_B = 2 n_eff Lambda, where
    the reflections from all grating planes add in phase, and transmits the
    rest: a broadband input leaves a line in reflection and a notch in
    transmission.
    """

    P = _patches()
    a, b = 0.35, 0.8
    _fibre_body(ax, 0.0, 9.0, a, b)
    for z in np.arange(3.0, 6.0, 0.18):
        ax.add_patch(P.Rectangle((z, -a), 0.09, 2*a, facecolor="#4a87b8", edgecolor="none", alpha=0.8,
                                 zorder=2))
    arrow(ax, 3.0, -a - 0.2, 3.36, -a - 0.2, style="<|-|>", color="0.3")
    label(ax, 3.2, -a - 0.45, r"$2\Lambda$", fontsize=8)
    label(ax, 4.5, b + 0.25, r"$\lambda_B = 2 n_{eff}\Lambda$", fontsize=10)

    def spectrum(z0, y0, kind, text):
        x = np.linspace(-0.8, 0.8, 300)
        line = np.exp(-(x/0.06)**2)
        s = {"in": 0.6*np.exp(-(x/0.6)**2), "r": 0.6*np.exp(-(x/0.6)**2)*line,
             "t": 0.6*np.exp(-(x/0.6)**2)*(1 - line)}[kind]
        ax.plot([z0 - 0.85, z0 + 0.85], [y0, y0], color="0.5", lw=0.6)
        ax.plot(z0 + x, y0 + s, color=FIBRE_RAY, lw=1.2)
        label(ax, z0, y0 - 0.2, text, fontsize=8)

    spectrum(0.9, 1.3, "in", "input")
    spectrum(0.9, -1.9, "r", "reflected")
    spectrum(8.0, 1.3, "t", "transmitted")
    arrow(ax, 0.1, 0.0, 1.6, 0.0, color=FIBRE_RAY, lw=1.4)
    arrow(ax, 3.0, -0.15, 1.6, -0.15, color="#3b4cc0", lw=1.2)
    arrow(ax, 6.2, 0.0, 8.0, 0.0, color=FIBRE_RAY, lw=1.4)
    _finish(ax, (-0.3, 9.3), (-2.4, 2.1), title)


def fibre_link(ax, title=None):
    """Sketch of a basic intensity modulated fibre link (notebook 725).

    A laser driven by the bit pattern (directly or through an external
    modulator), connectors and splices, fibre spans, a photodiode (PIN or
    APD) with a transimpedance amplifier, a filter and the decision circuit
    that samples the eye at the bit centre against a threshold.
    """

    P = _patches()

    def box(z, y, w, h, text, color="0.92"):
        ax.add_patch(P.FancyBboxPatch((z, y - h/2), w, h, boxstyle="round,pad=0.05", facecolor=color,
                                      edgecolor="0.3", lw=0.9))
        label(ax, z + w/2, y, text, fontsize=8)

    # bits
    bits = [1, 0, 1, 1, 0, 0, 1, 0]
    zb = np.repeat(np.arange(len(bits) + 1)*0.18, 2)[1:-1] - 0.1
    yb = np.repeat(bits, 2)*0.4 + 0.9
    ax.plot(zb, yb, color="0.2", lw=1.0)
    label(ax, 0.6, 1.55, "data 1011 0010", fontsize=8)
    arrow(ax, 0.6, 0.85, 0.6, 0.35, color="0.3")
    box(0.0, 0.0, 1.3, 0.6, "laser +\nmodulator", "#fde2d6")
    # fibre spans with a splice and connectors
    z = 1.4
    ax.plot([z, 2.0], [0, 0], color=FIBRE_EDGE, lw=2.0)
    ax.add_patch(P.Rectangle((2.0, -0.12), 0.15, 0.24, facecolor="0.4"))
    label(ax, 2.07, -0.35, "connector", fontsize=7)
    for zc in (3.2, 4.6):
        ax.add_patch(P.Circle((zc, 0), 0.4, facecolor="none", edgecolor=FIBRE_EDGE, lw=1.6))
        ax.add_patch(P.Circle((zc, 0), 0.32, facecolor="none", edgecolor=FIBRE_EDGE, lw=1.0))
    ax.plot([2.15, 2.8], [0, 0], color=FIBRE_EDGE, lw=2.0)
    ax.plot([3.6, 4.2], [0, 0], color=FIBRE_EDGE, lw=2.0)
    ax.plot(3.9, 0, "x", color="0.2", ms=6)
    label(ax, 3.9, -0.35, "splice", fontsize=7)
    label(ax, 3.9, 0.7, "fibre: loss, dispersion", fontsize=8)
    ax.plot([5.0, 5.6], [0, 0], color=FIBRE_EDGE, lw=2.0)
    ax.add_patch(P.Rectangle((5.6, -0.12), 0.15, 0.24, facecolor="0.4"))
    box(5.85, 0.0, 1.2, 0.6, "PIN / APD\n+ amplifier", "#d9e8f5")
    arrow(ax, 7.1, 0, 7.4, 0, color="0.3")
    box(7.45, 0.0, 0.8, 0.6, "filter", "#e5f0e2")
    arrow(ax, 8.3, 0, 8.6, 0, color="0.3")
    box(8.65, 0.0, 1.1, 0.6, "decision\n(sample, threshold)", "#efe6f4")
    # eye
    t = np.linspace(0, 2, 200)
    for b0, b1 in ((0, 0), (0, 1), (1, 0), (1, 1)):
        y = b0 + (b1 - b0)*(0.5 - 0.5*np.cos(np.pi*np.clip(t - 0.5, 0, 1)))
        y2 = b1 + (b0 - b1)*(0.5 - 0.5*np.cos(np.pi*np.clip(t - 1.5, 0, 1)))
        yy = np.where(t < 1.5, y, y2)
        ax.plot(8.3 + 0.5*t, 0.95 + 0.45*yy, color="#2a7ab9", lw=0.8)
    label(ax, 8.8, 1.65, "eye diagram", fontsize=8)
    _finish(ax, (-0.3, 10.0), (-0.65, 1.85), title)


def _two_mirror_mode(L, R1, R2, wavelength):
    """Waist position z0 (from mirror 1) and Rayleigh length of the eigenmode
    of a two mirror resonator (Kogelnik and Li)."""

    g1, g2 = 1 - L/R1, 1 - L/R2
    s = g1 + g2 - 2*g1*g2
    z_R = L*np.sqrt(g1*g2*(1 - g1*g2))/abs(s)
    z0 = L*g2*(1 - g1)/s
    return z0, z_R


def _mode_wavefront(ax, z, z0, z_R, h, color="0.3", lw=0.9, zorder=3):
    """Spherical phase front of a Gaussian beam through the axial point z."""

    dz = z - z0
    yy = np.linspace(-h, h, 41)
    if abs(dz) < 1e-9:
        ax.plot(np.full_like(yy, z), yy, color=color, lw=lw, zorder=zorder)
        return
    R = dz*(1 + (z_R/dz)**2)
    yy = yy[np.abs(yy) < 0.98*abs(R)]
    ax.plot(z - np.sign(R)*(abs(R) - np.sqrt(R**2 - yy**2)), yy, color=color, lw=lw,
            zorder=zorder)


RESONATORS = {"plane-parallel": (40.0, 40.0), "plane-concave": (np.inf, 4.0),
              "confocal": (2.04, 2.04), "concentric": (1.04, 1.04)}


def resonator_types(ax, kind="confocal", title=None):
    """Sketch of a two mirror resonator of length 2 with its Gaussian
    eigenmode (shaded, the radius w(z)), phase fronts that fit the mirrors
    and the centres of curvature C1 and C2 of the mirrors (notebook 111, ABCD matrices).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : str, optional
        "plane-parallel" (nearly flat mirrors, R = 20 L), "plane-concave"
        (R2 = 2 L), "confocal" (R = 1.02 L) or "concentric" (R = 0.52 L):
        the four resonators of notebook 111 (ABCD matrices) in units of L/2.
    title : str, optional
    """

    L, h, wl = 2.0, 0.85, 0.15
    R1, R2 = RESONATORS[kind]
    g1, g2 = 1 - L/R1, 1 - L/R2
    z0, z_R = _two_mirror_mode(L, R1, R2, wl)
    w0 = np.sqrt(wl*z_R/np.pi)
    z = np.linspace(0.0, L, 201)
    w = w0*np.sqrt(1 + ((z - z0)/z_R)**2)
    band(ax, z, w, z, -w, color=LASER, alpha=0.25, edges=True)
    for zw in np.linspace(0.12, L - 0.12, 6):
        _mode_wavefront(ax, zw, z0, z_R, 1.15*w0*np.sqrt(1 + ((zw - z0)/z_R)**2),
                        color=LASER, lw=0.8)
    for z_v, R in ((0.0, R1), (L, -R2)):
        if np.isinf(R):
            ax.plot([z_v, z_v], [-h, h], color="0.25", lw=3.0, zorder=4)
        else:
            _mirror_arc(ax, z_v, R, -h, h)
    centres = [(R1, "C₁", 1), (L - R2, "C₂", -1)]
    if kind == "concentric":
        ax.plot([R1, L - R2], [0.0, 0.0], "o", color=REFERENCE, ms=4, zorder=6)
        label(ax, L/2, -0.18, "C₁ ≈ C₂", fontsize=8, color=REFERENCE, va="top")
    else:
        for zc, name, side in centres:
            if -0.7 < zc < L + 0.7:
                ax.plot(zc, 0.0, "o", color=REFERENCE, ms=4, zorder=6)
                label(ax, zc + side*0.1, 0.0, name, fontsize=8, color=REFERENCE,
                      ha="left" if side > 0 else "right")
    far = [name for zc, name, side in centres if np.isfinite(zc) and not -0.7 < zc < L + 0.7]
    if far:
        label(ax, L/2, -1.2, " and ".join(far) + " far outside", fontsize=8, color=REFERENCE)
    label(ax, 0.0, h + 0.12, "M₁", fontsize=8, va="bottom")
    label(ax, L, h + 0.12, "M₂", fontsize=8, va="bottom")
    label(ax, L/2, 1.25, f"$g_1$ = {g1:.2f}, $g_2$ = {g2:.2f}", fontsize=8)
    _finish(ax, (-0.95, L + 0.95), (-1.45, 1.45), title if title is not None else kind)


def resonator_unfolded(ax, R=3.0, L=1.6, round_trips=3, title=None):
    """Sketch of a two mirror resonator and the same resonator unfolded into
    a periodic sequence of lenses with f = R/2 (notebook 111, ABCD matrices). One ray is
    traced through both: the bounces inside the resonator are the passes
    through the lenses, and one round trip is one period of the lens guide.

    Parameters
    ----------
    ax : matplotlib Axes
    R : number, optional
        Radius of both mirrors.
    L : number, optional
        Resonator length.
    round_trips : int, optional
        Number of round trips drawn.
    title : str, optional
    """

    f, h = R/2, 0.75
    z_end = 2*L*round_trips
    lenses = [(k*L, f) for k in range(1, 2*round_trips)]
    z_u, y_u = paraxial_ray(lenses, 0.0, 0.42, -0.12, z_end)
    y_top = 2.6
    # top: the resonator, the ray folded back between the mirrors
    for z_v, Rm in ((0.0, R), (L, -R)):
        yy = np.linspace(-h, h, 41)
        ax.plot(_sag(z_v, Rm, yy), y_top + yy, color="0.25", lw=3.0, zorder=4)
    z_fold = z_u - 2*L*np.floor(z_u/(2*L))
    z_fold = np.where(z_fold > L, 2*L - z_fold, z_fold)
    ax.plot(z_fold, y_top + y_u, color=IMAGING, lw=1.0, zorder=3)
    label(ax, 0.0, y_top + h + 0.12, "M₁", fontsize=8, va="bottom")
    label(ax, L, y_top + h + 0.12, "M₂", fontsize=8, va="bottom")
    arrow(ax, 0.0, y_top - h - 0.2, L, y_top - h - 0.2, style="<|-|>", text="L",
          text_pos=(L/2, y_top - h - 0.36))
    label(ax, L + 0.45, y_top + 0.35, "a ray bouncing between two mirrors of radius R …",
          fontsize=9, ha="left")
    label(ax, L + 0.45, y_top - 0.15, "… is a ray through lenses with f = R/2 at the distance L:",
          fontsize=9, ha="left")
    label(ax, L + 0.45, y_top - 0.6,
          r"round trip $M = M_1\,P(L)\,M_2\,P(L)$, stable for $|A + D|/2 < 1$",
          fontsize=9, ha="left")
    # bottom: the unfolded lens guide
    for k, (zl, _) in enumerate(lenses):
        lens(ax, zl, h, thickness=0.12, text="M₂" if k % 2 == 0 else "M₁", text_y=-h - 0.08)
    lens(ax, 0.0, h, thickness=0.12, color="#e6eef5", text="M₁", text_y=-h - 0.08)
    ax.plot(z_u, y_u, color=IMAGING, lw=1.0, zorder=3)
    ax.axhline(0.0, color="0.6", lw=0.6, ls="-.", zorder=0)
    for k in range(round_trips + 1):
        ax.plot([2*k*L, 2*k*L], [h + 0.05, h + 0.3], color="0.4", lw=0.8)
    for k in range(round_trips):
        arrow(ax, 2*k*L, h + 0.18, 2*(k + 1)*L, h + 0.18, style="<|-|>", color="0.4", lw=0.8)
        label(ax, (2*k + 1)*L, h + 0.33, f"round trip {k + 1}", fontsize=8, va="bottom",
              color="0.3")
    _finish(ax, (-0.3, z_end + 0.3), (-h - 0.45, y_top + h + 0.4), title)


def folded_resonator(ax, theta=20.0, title=None):
    """Sketch of a folded three mirror resonator (notebook 111, ABCD matrices): a plane end
    mirror M1, the distance d1 to a concave folding mirror hit at the angle
    of incidence theta, and the arm d to a second plane end mirror M2. The
    plane of the drawing is the tangential plane; the sagittal direction
    points out of it. The folding mirror focuses with R cos(theta)/2 in the
    tangential and R/(2 cos(theta)) in the sagittal plane.

    Parameters
    ----------
    ax : matplotlib Axes
    theta : number, optional
        Angle of incidence on the folding mirror in degrees.
    title : str, optional
    """

    th = np.deg2rad(theta)
    d1, d, R = 3.4, 3.0, 5.0
    P = np.array([d1, 0.0])                     # vertex of the folding mirror
    u2 = np.array([-np.cos(2*th), np.sin(2*th)])  # direction of the second arm
    Q = P + d*u2                                 # second end mirror
    nrm = np.array([-np.cos(th), np.sin(th)])    # mirror normal, towards the beams
    # beams: a thick translucent line and the axis
    for A, B in (((0.0, 0.0), P), (P, Q)):
        ax.plot([A[0], B[0]], [A[1], B[1]], color=LASER, lw=7, alpha=0.25,
                solid_capstyle="butt", zorder=1)
        ax.plot([A[0], B[0]], [A[1], B[1]], color=LASER, lw=1.0, zorder=2)
    # end mirrors, perpendicular to the beams
    h = 0.45
    ax.plot([0.0, 0.0], [-h, h], color="0.25", lw=3.0, zorder=4)
    t2 = np.array([-u2[1], u2[0]])
    ax.plot([Q[0] - h*t2[0], Q[0] + h*t2[0]], [Q[1] - h*t2[1], Q[1] + h*t2[1]], color="0.25",
            lw=3.0, zorder=4)
    # concave folding mirror: arc of radius R about P + R*nrm
    C = P + R*nrm
    phi0 = np.arctan2(-nrm[1], -nrm[0])
    phi = phi0 + np.linspace(-0.6, 0.6, 41)/R
    ax.plot(C[0] + R*np.cos(phi), C[1] + R*np.sin(phi), color="0.25", lw=3.0, zorder=4)
    # normal and angles
    ax.plot([P[0], P[0] + 1.3*nrm[0]], [P[1], P[1] + 1.3*nrm[1]], color="0.4", lw=0.8, ls="--",
            zorder=2)
    for a0, a1, txt in ((np.pi, np.pi - th, "θ"), (np.pi - th, np.pi - 2*th, "θ")):
        aa = np.linspace(a0, a1, 20)
        ax.plot(P[0] + 0.85*np.cos(aa), P[1] + 0.85*np.sin(aa), color="0.2", lw=0.8, zorder=5)
        am = (a0 + a1)/2
        label(ax, P[0] + 1.12*np.cos(am), P[1] + 1.12*np.sin(am), txt, fontsize=9)
    label(ax, 0.0, -h - 0.1, "M₁ (plane)", fontsize=8, va="top")
    label(ax, Q[0] - 0.1, Q[1] + 0.45, "M₂ (plane)", fontsize=8, va="bottom")
    label(ax, P[0] + 0.2, -0.7, f"folding mirror, radius R\nhit at θ = {theta:.0f}°",
          fontsize=8, va="top", ha="left")
    label(ax, d1/2, -0.28, "d₁", fontsize=9, va="top")
    label(ax, (P[0] + Q[0])/2 + 0.35*t2[0], (P[1] + Q[1])/2 + 0.35*t2[1], "d",
          fontsize=9)
    # tangential and sagittal directions on the first arm
    zt = 0.7
    arrow(ax, zt, -0.42, zt, 0.42, style="<|-|>", color=REFERENCE)
    label(ax, zt + 0.12, 0.3, "t", fontsize=9, color=REFERENCE, ha="left")
    zs = 1.5
    ax.plot(zs, 0.0, "o", ms=9, mfc="white", mec=STRAY, mew=1.2, zorder=6)
    ax.plot(zs, 0.0, "o", ms=2.5, color=STRAY, zorder=7)
    label(ax, zs + 0.18, 0.3, "s", fontsize=9, color=STRAY, ha="left")
    x0 = P[0] + 1.6
    label(ax, x0, 1.55, "tangential (t, in the plane of the drawing):", fontsize=9, ha="left",
          color=REFERENCE)
    label(ax, x0 + 0.2, 1.15, r"$f_t = R\cos\theta/2$  (shorter)", fontsize=9, ha="left",
          color=REFERENCE)
    label(ax, x0, 0.6, "sagittal (s, out of the plane):", fontsize=9, ha="left", color=STRAY)
    label(ax, x0 + 0.2, 0.2, r"$f_s = R/(2\cos\theta)$  (longer)", fontsize=9, ha="left",
          color=STRAY)
    _finish(ax, (-0.5, x0 + 3.6), (-1.35, Q[1] + 0.8), title)


# ---------------------------------------------------------------------------
# spectroscopy (notebooks 910 (grating and prism spectrometers), 911 (Fourier transform spectroscopy), 912 (Fabry–Perot and filters), 913 (spectral lines and absorption) and 915 (imaging spectroscopy))
# ---------------------------------------------------------------------------

_SPECTRUM = {"blue": "#3b5bdb", "green": "#2f9e44", "red": "#e03131"}


def _arc_through(ax, p0, p1, bulge, color="0.25", lw=3.0, zorder=4, n=41):
    """Draw a circular arc from p0 to p1 whose middle is displaced by bulge
    along the left normal of p0 -> p1 (a curved mirror seen edge on)."""

    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = np.linspace(0.0, 1.0, n)
    v = p1 - p0
    nrm = np.array([-v[1], v[0]])/np.hypot(*v)
    pts = p0[None] + t[:, None]*v[None] + (4*bulge*t*(1 - t))[:, None]*nrm[None]
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, zorder=zorder, solid_capstyle="butt")
    return pts


def _sawtooth(ax, p0, p1, n=9, depth=0.06, color="0.25", lw=1.4, zorder=4):
    """A ruled grating seen edge on: a sawtooth from p0 to p1 with teeth on
    the left of p0 -> p1."""

    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    v = p1 - p0
    nrm = np.array([-v[1], v[0]])/np.hypot(*v)
    pts = [p0]
    for i in range(n):
        a = p0 + v*i/n
        b = p0 + v*(i + 0.75)/n + depth*nrm
        c = p0 + v*(i + 1)/n
        pts += [b, c]
    pts = np.array(pts)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, zorder=zorder)
    back = np.array([p0, p1, p1 - 0.08*nrm, p0 - 0.08*nrm])
    ax.add_patch(_patches().Polygon(back, closed=True, facecolor="#d9d9d9", edgecolor="0.4",
                                    lw=0.6, zorder=zorder - 0.5))


def _reflect(d, nrm):
    return d - 2*np.dot(d, nrm)*nrm


def _circle_hit(p, d, c, R, far=False):
    """Intersection of the ray p + t d (t > 0) with the circle (c, R)."""
    q = p - c
    b = np.dot(q, d)
    disc = b*b - (np.dot(q, q) - R*R)
    if disc < 0:
        return None
    ts = sorted([-b - np.sqrt(disc), -b + np.sqrt(disc)])
    ts = [t for t in ts if t > 1e-9]
    if not ts:
        return None
    return p + (ts[-1] if far else ts[0])*d


def _segment_hit(p, d, a, b):
    """Intersection of the ray p + t d with the segment a-b (or None)."""
    v = b - a
    m = np.array([[d[0], -v[0]], [d[1], -v[1]]])
    if abs(np.linalg.det(m)) < 1e-12:
        return None
    t, s = np.linalg.solve(m, a - p)
    if t <= 1e-9 or s < 0 or s > 1:
        return None
    return p + t*d


def spectrometer_layout(ax, kind="czerny_turner", title=None):
    """Sketch of a dispersive spectrometer (notebook 910, grating and prism spectrometers).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"czerny_turner", "prism_grating"}, optional
        "czerny_turner": the folded (W) Czerny-Turner with entrance slit,
        collimating mirror, plane grating, camera mirror and detector, three
        wavelengths dispersed. "prism_grating": a prism refracting the
        colours by different angles (blue most) next to a reflection grating
        with the angles alpha and beta of m lambda = d (sin alpha + sin beta)
        and the orders 0 and 1 (red most).
    title : str, optional
    """

    mpatches = _patches()
    cols = [_SPECTRUM["blue"], _SPECTRUM["green"], _SPECTRUM["red"]]
    if kind == "prism_grating":
        # prism: an apex-up triangle, rays traced with the law of refraction
        apex, base_l, base_r = np.array([1.2, 1.1]), np.array([0.2, -0.6]), np.array([2.2, -0.6])
        ax.add_patch(mpatches.Polygon([apex, base_l, base_r], closed=True, facecolor=GLASS,
                                      edgecolor=EDGE, lw=1.2, zorder=3))
        p0 = np.array([-1.0, -0.35])
        d0 = np.array([np.cos(0.32), np.sin(0.32)])
        hit = _segment_hit(p0, d0, base_l, apex)
        ax.plot([p0[0], hit[0]], [p0[1], hit[1]], color="0.3", lw=2.0, zorder=4)
        label(ax, -0.95, -0.15, "white\nlight", fontsize=8, ha="left", va="bottom")
        for n_glass, c in zip((1.72, 1.66, 1.60), cols):
            v = apex - base_l
            nrm = np.array([-v[1], v[0]])/np.hypot(*v)      # outward, against d0
            d1 = _refract(d0, nrm, 1.0, n_glass)
            h2 = _segment_hit(hit, d1, apex, base_r)
            v2 = base_r - apex
            nrm2 = np.array([-v2[1], v2[0]])/np.hypot(*v2)  # outward
            d2 = _refract(d1, -nrm2, n_glass, 1.0)
            ax.plot([hit[0], h2[0]], [hit[1], h2[1]], color=c, lw=1.0, zorder=5)
            ax.plot([h2[0], h2[0] + 2.0*d2[0]], [h2[1], h2[1] + 2.0*d2[1]], color=c, lw=1.6,
                    zorder=5)
        arrow(ax, 0.2, -0.85, 2.2, -0.85, style="<->", text="base $b$", text_pos=(1.2, -1.05),
              fontsize=9)
        label(ax, 1.2, -1.45, r"prism: $R = b\,dn/d\lambda$, blue bent most", fontsize=9)
        # grating: horizontal, rays meet at g
        g = np.array([6.2, 0.0])
        _sawtooth(ax, (4.9, 0.0), (7.5, 0.0), n=12, depth=0.07)
        ax.plot([g[0], g[0]], [0.0, 2.0], color="0.4", lw=0.8, ls="--")
        label(ax, g[0] + 0.08, 1.9, "normal", fontsize=8, ha="left", rotation=90, va="top")
        alpha = np.radians(35)
        d_in = np.array([np.sin(alpha), -np.cos(alpha)])
        p_in = g - 2.0*d_in
        ax.plot([p_in[0], g[0]], [p_in[1], g[1]], color="0.3", lw=2.0, zorder=4)
        t = np.linspace(-alpha, 0, 20)
        ax.plot(g[0] + 0.9*np.sin(t), 0.9*np.cos(t), color="0.3", lw=0.8)
        label(ax, g[0] - 0.42, 1.05, r"$\alpha$", fontsize=10)
        # order 0: specular
        d0r = np.array([np.sin(alpha), np.cos(alpha)])
        ax.plot([g[0], g[0] + 2.0*d0r[0]], [0, 2.0*d0r[1]], color="0.55", lw=1.6, zorder=4)
        label(ax, g[0] + 2.1*d0r[0] + 0.05, 2.1*d0r[1], "$m = 0$", fontsize=8, ha="left")
        # order 1: m lambda/d = sin(alpha) + sin(beta), beta on the side of alpha when > 0
        for lam_d, c in zip((0.45, 0.62, 0.80), cols):
            sb = lam_d - np.sin(alpha)
            beta = np.arcsin(sb)
            d1 = np.array([-np.sin(beta), np.cos(beta)])
            ax.plot([g[0], g[0] + 2.0*d1[0]], [0, 2.0*d1[1]], color=c, lw=1.6, zorder=5)
        label(ax, g[0] - 0.55, 2.2, "$m = 1$", fontsize=8, ha="right")
        bb = np.arcsin(0.80 - np.sin(alpha))
        t = np.linspace(0, bb, 20)
        ax.plot(g[0] - 1.25*np.sin(t), 1.25*np.cos(t), color=_SPECTRUM["red"], lw=0.8)
        label(ax, g[0] - 0.45*np.sin(bb) - 0.55, 1.45, r"$\beta$", fontsize=10,
              color=_SPECTRUM["red"])
        label(ax, 6.2, -0.55, "reflection grating, period $d$", fontsize=9, va="top")
        label(ax, 6.2, -1.45, r"$m\lambda = d(\sin\alpha + \sin\beta)$, $R = mN$, red bent most",
              fontsize=9)
        _finish(ax, (-1.2, 8.7), (-1.8, 2.6), title)
        return
    if kind != "czerny_turner":
        raise ValueError("kind must be 'czerny_turner' or 'prism_grating'")
    s = np.array([0.35, 0.0])
    ma, mb = np.array([-0.65, 3.0]), np.array([0.65, 3.3])
    v = np.array([2.35, -2.8])
    ga, gb = ma + v, mb + v
    # slit to collimator: diverging cone
    band(ax, [s[0], ma[0]], [s[1], ma[1]], [s[0], mb[0]], [s[1], mb[1]], color="0.55", alpha=0.25)
    band(ax, [ma[0], ga[0]], [ma[1], ga[1]], [mb[0], gb[0]], [mb[1], gb[1]], color="0.55",
         alpha=0.25)
    _arc_through(ax, ma, mb, -0.12)
    label(ax, -1.05, 3.55, "collimating\nmirror", fontsize=9, va="bottom")
    ax.plot([s[0] - 0.4, s[0] - 0.04], [0.0, 0.0], color=METAL, lw=4, solid_capstyle="butt")
    ax.plot([s[0] + 0.04, s[0] + 0.4], [0.0, 0.0], color=METAL, lw=4, solid_capstyle="butt")
    label(ax, s[0], -0.35, "entrance\nslit", fontsize=9, va="top")
    _sawtooth(ax, ga, gb, n=8, depth=0.06)
    label(ax, (ga[0] + gb[0])/2, -0.35, "plane grating", fontsize=9, va="top")
    # dispersed collimated beams to the camera mirror and the foci
    w0 = np.array([2.6, 2.75])
    foci = [np.array([5.45, 0.15]), np.array([4.95, 0.15]), np.array([4.45, 0.15])]
    m2 = []
    for k, (c, f) in enumerate(zip(cols, foci)):
        ang = np.radians((k - 1)*6.0)
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        w = rot @ w0
        a2, b2 = ga + w, gb + w
        m2 += [a2, b2]
        band(ax, [ga[0], a2[0]], [ga[1], a2[1]], [gb[0], b2[0]], [gb[1], b2[1]], color=c,
             alpha=0.10, lw=0.6)
        band(ax, [a2[0], f[0]], [a2[1], f[1]], [b2[0], f[0]], [b2[1], f[1]], color=c, alpha=0.15,
             lw=0.6)
    m2 = np.array(m2)
    lo, hi = m2[np.argmin(m2[:, 0])], m2[np.argmax(m2[:, 0])]
    _arc_through(ax, lo - np.array([0.05, 0.0]), hi + np.array([0.05, 0.0]), -0.15)
    label(ax, hi[0] + 0.35, hi[1] + 0.25, "camera\nmirror", fontsize=9, va="bottom")
    ax.add_patch(mpatches.Rectangle((4.2, 0.0), 1.5, 0.1, facecolor="0.35", edgecolor="none",
                                    zorder=4))
    label(ax, 4.95, -0.35, "detector: spectrum\nalong the row", fontsize=9, va="top")
    label(ax, 2.7, 3.9, "the slit lies across the page; its images\n"
          "at each wavelength form the spectrum", fontsize=8, va="bottom")
    _finish(ax, (-1.6, 7.0), (-1.2, 4.6), title)


def fts_layout(ax, kind="michelson", title=None):
    """Sketch of a Fourier transform spectrometer (notebook 911, Fourier transform spectroscopy).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"michelson", "jacquinot"}, optional
        "michelson": a Michelson with an infrared source, a scanned mirror
        and a He-Ne reference laser through the same optics, whose fringes
        (zero crossings) trigger the sampling of the infrared interferogram.
        "jacquinot": the unfolded Michelson as an air plate of thickness x/2
        between one mirror and the image of the other; a ray at the angle
        theta behind the field stop (J-stop) sees the path difference
        x cos(theta), which sets the largest stop for a resolving power R.
    title : str, optional
    """

    if kind == "jacquinot":
        f = 1.6
        stop(ax, 0.0, 0.9, openings=((0.0, 0.32),), width=0.08)
        label(ax, 0.0, -1.0, "J-stop\n(field stop)", fontsize=9, va="top")
        point_source(ax, -0.8, 0.0, size=80, text="source", text_dy=-0.3)
        lens(ax, f, 0.9, text="collimator", text_y=-1.0)
        th = np.arctan(0.32/f)
        z_m1, gap = 3.6, 0.45
        for y0, c in ((0.0, ILLUMINATION), (0.32, _SPECTRUM["red"])):
            ax.plot([0.0, f], [y0, 0.0 if y0 == 0 else -0.0], color=c, lw=0) if False else None
        # axial beam
        band(ax, [f, z_m1], [0.5, 0.5], [f, z_m1], [-0.5, -0.5], color=ILLUMINATION, alpha=0.15)
        ax.plot([0, f], [0.0, 0.0], color=ILLUMINATION, lw=1.2)
        # off-axis ray from the edge of the stop, through the lens centre
        z_end = z_m1 + gap
        ax.plot([0, f, z_end], [0.32, 0.0, -th*(z_end - f)], color=_SPECTRUM["red"], lw=1.2)
        ax.plot([z_m1, z_m1], [-1.0, 1.0], color="0.3", lw=3)
        ax.plot([z_end, z_end], [-1.0, 1.0], color="0.3", lw=3, ls=(0, (2, 1)))
        label(ax, z_m1, 1.1, "mirror 1", fontsize=8, va="bottom")
        label(ax, z_end + 0.05, 1.1, "image of\nmirror 2", fontsize=8, va="bottom", ha="left")
        arrow(ax, z_m1, -1.15, z_end, -1.15, style="<->", text="$x/2$",
              text_pos=((z_m1 + z_end)/2, -1.4), fontsize=9)
        t = np.linspace(0, th, 10)
        ax.plot(f + 0.9*np.cos(t), -0.9*np.sin(t), color=_SPECTRUM["red"], lw=0.8)
        label(ax, f + 1.05, -0.12, r"$\theta$", fontsize=10, color=_SPECTRUM["red"])
        label(ax, z_end + 0.4, 0.15, "path difference\non axis: $x$\nat $\\theta$: $x\\cos\\theta$",
              fontsize=9, ha="left")
        label(ax, 2.0, -1.85, r"stop solid angle $\Omega$ shifts and widens the line by "
              r"$\tilde\nu\Omega/2\pi$: $\Omega \leq 2\pi/R$", fontsize=9)
        _finish(ax, (-1.3, 7.2), (-2.2, 1.6), title)
        return
    if kind != "michelson":
        raise ValueError("kind must be 'michelson' or 'jacquinot'")
    w, z_bs, off = 0.3, 2.4, 0.62
    point_source(ax, -0.6, 0.0, color=ILLUMINATION, size=90, text="infrared\nsource",
                 text_dy=-0.3)
    for y0 in (w, -w):
        ax.plot([-0.6, 0.4], [0.0, y0], color=ILLUMINATION, lw=0.8)
    lens(ax, 0.4, 0.45)
    band(ax, [0.4, z_bs], [w, w], [0.4, z_bs], [-w, -w], color=ILLUMINATION)
    band(ax, [z_bs - w, z_bs - w], [0.0, 2.0], [z_bs + w, z_bs + w], [0.0, 2.0], color=ILLUMINATION)
    band(ax, [z_bs, 4.6], [w, w], [z_bs, 4.6], [-w, -w], color=ILLUMINATION)
    band(ax, [z_bs - w, z_bs - w], [0.0, -1.6], [z_bs + w, z_bs + w], [0.0, -1.6], color="#8e5ba8")
    # He-Ne reference along a parallel path
    laser(ax, 1.3, off, length=0.9, height=0.22, text="He-Ne", fontsize=7)
    red = _SPECTRUM["red"]
    zr = z_bs + off
    ax.plot([1.3, 4.6], [off, off], color=red, lw=1.0, zorder=5)
    ax.plot([zr, zr], [off, 2.0], color=red, lw=1.0, zorder=5)
    ax.plot([zr, zr], [off, -1.05], color=red, lw=1.0, zorder=5)
    mirror(ax, z_bs + 0.15, 2.05, 1.6, np.pi/2, text="fixed mirror", text_dy=0.35)
    mirror(ax, 4.65, 0.15, 1.6, 0.0)
    label(ax, 4.65, -0.75, "scanned\nmirror", va="top")
    arrow(ax, 4.85, 0.6, 5.35, 0.6, style="<|-|>", color="0.3")
    label(ax, 5.1, 0.68, "$x/2$", va="bottom")
    beam_splitter(ax, z_bs + 0.15, 0.15, 1.9, "/")
    label(ax, z_bs + 1.25, -0.55, "beam splitter", fontsize=9)
    rotated_detector(ax, z_bs, -1.7, 0.35)
    rotated_detector(ax, zr, -1.12, 0.12)
    label(ax, z_bs - 0.5, -1.75, "infrared\ndetector", ha="right", fontsize=8)
    label(ax, zr + 0.2, -1.1, "reference\ndetector", ha="left", fontsize=8)
    # interferogram sampled at the zero crossings of the reference fringes
    xs = np.linspace(-1.0, 1.0, 600)
    zc = 4.2
    ax.plot(zc + xs, -1.75 + 0.3*np.exp(-(xs/0.25)**2)*np.cos(2*np.pi*xs/0.18), color="#8e5ba8",
            lw=0.8)
    ax.plot(zc + xs, -2.35 + 0.08*np.sin(2*np.pi*xs/0.1), color=red, lw=0.6)
    for xk in np.arange(-1.0, 1.0001, 0.1):
        ax.plot([zc + xk, zc + xk], [-2.35, -1.75 + 0.3*np.exp(-(xk/0.25)**2)*np.cos(2*np.pi*xk/0.18)],
                color="0.6", lw=0.4)
    label(ax, zc, -2.55, "samples at the zero crossings\nof the 632.8 nm fringes", fontsize=8,
          va="top")
    _finish(ax, (-1.1, 5.7), (-3.1, 2.6), title)


def fabry_perot_layout(ax, kind="etalon", title=None):
    """Sketch of a Fabry-Perot etalon or a Lyot filter (notebook 912, Fabry–Perot and filters).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"etalon", "lyot"}, optional
        "etalon": a ray bouncing between two mirrors of reflectance R a
        distance d apart, the transmitted beams (each weaker by R**2)
        collected by a lens into one point of a ring; the round trip phase
        4 pi n d cos(theta)/lambda. "lyot": a Lyot filter of three stages,
        plates of thickness d, 2d and 4d with their axes at 45° between
        parallel polarizers, each with its cos² transmission, and their
        product.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "lyot":
        zs, h = [0.0, 1.0, 2.4, 4.6], 0.8
        widths = [0.18, 0.36, 0.72]
        lam = np.linspace(0, 1, 400)
        for z in zs:
            polarizer(ax, z, h, direction="vertical")
        prod = np.ones_like(lam)
        for k, (za, zb, wd) in enumerate(zip(zs[:-1], zs[1:], widths)):
            zc = (za + zb)/2
            ax.add_patch(mpatches.Rectangle((zc - wd/2, -h), wd, 2*h, facecolor="#e8d9f3",
                                            edgecolor="#6a4c93", lw=1, zorder=3))
            ax.plot([zc - 0.12, zc + 0.12], [-0.12, 0.12], color="#6a4c93", lw=1.2, zorder=4)
            label(ax, zc, -h - 0.2, ["$d$", "$2d$", "$4d$"][k], fontsize=10, va="top")
            T = np.cos(np.pi*2**k*3*(lam - 0.5))**2
            prod *= T
            ax.plot(zc - 0.45 + 0.9*lam, 1.45 + 0.45*T, color="#6a4c93", lw=0.9)
            ax.plot([zc - 0.45, zc + 0.45], [1.45, 1.45], color="0.6", lw=0.5)
        ax.add_patch(mpatches.Rectangle((-0.6, -0.12), 0.4, 0.24, facecolor=ILLUMINATION,
                                        alpha=0.3, edgecolor="none"))
        arrow(ax, -0.9, 0.0, -0.1, 0.0, color=ILLUMINATION, lw=1.5)
        arrow(ax, 4.7, 0.0, 5.4, 0.0, color=_SPECTRUM["red"], lw=1.5)
        ax.plot(5.6 + 1.4*lam, 1.45 + 0.45*prod, color=_SPECTRUM["red"], lw=1.1)
        ax.plot([5.6, 7.0], [1.45, 1.45], color="0.6", lw=0.5)
        label(ax, 6.3, 1.25, "product: one narrow peak\n(FWHM set by the thickest plate,\n"
              "free spectral range by the thinnest)", fontsize=8, va="top")
        label(ax, 2.3, 2.15, r"each stage: $\cos^2(\pi\,\Delta n\,d_k/\lambda)$ against $\lambda$",
              fontsize=9, va="bottom")
        label(ax, 2.3, -1.4, "parallel polarizers; birefringent plates with axes at 45°",
              fontsize=9, va="top")
        _finish(ax, (-1.1, 7.3), (-1.9, 2.6), title)
        return
    if kind != "etalon":
        raise ValueError("kind must be 'etalon' or 'lyot'")
    z1, z2, h = 1.0, 2.2, 1.4
    for z, sgn in ((z1, -1), (z2, 1)):
        ax.add_patch(mpatches.Rectangle((z if sgn > 0 else z - 0.25, -h), 0.25, 2*h,
                                        facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
        ax.plot([z, z], [-h, h], color="0.25", lw=2.5, zorder=4)
    th = np.radians(11)
    t = np.tan(th)*(z2 - z1)
    y = -1.2
    ax.plot([-0.4, z1], [y - t*(z1 + 0.4)/(z2 - z1), y], color=ILLUMINATION, lw=2.0, zorder=5)
    z_lens, z_scr = 4.0, 5.4
    f = z_scr - z_lens
    y_focus = np.tan(th)*f
    for k in range(4):
        y_in = y + 2*k*t
        alpha = 0.95*0.72**k
        ax.plot([z1, z2], [y_in, y_in + t], color=ILLUMINATION, lw=1.4, alpha=alpha, zorder=5)
        if k < 3:
            ax.plot([z2, z1], [y_in + t, y_in + 2*t], color=ILLUMINATION, lw=1.4, alpha=alpha*0.85,
                    zorder=5)
        y_out = y_in + t
        y_l = y_out + np.tan(th)*(z_lens - z2)
        ax.plot([z2, z_lens, z_scr], [y_out, y_l, y_focus], color=_SPECTRUM["red"], lw=1.0,
                alpha=alpha, zorder=5)
    lens(ax, z_lens, 1.5)
    ax.plot([z_scr, z_scr], [-1.5, 1.5], color="0.4", lw=1.5)
    arrow(ax, z1, h + 0.2, z2, h + 0.2, style="<->", text="$d$", text_pos=((z1 + z2)/2, h + 0.42),
          fontsize=10)
    label(ax, z1 - 0.15, -h - 0.15, "mirror $R$", fontsize=8, va="top")
    label(ax, z2 + 0.15, -h - 0.15, "mirror $R$", fontsize=8, va="top")
    label(ax, -0.2, -1.65, r"$\theta$", fontsize=10, color=ILLUMINATION)
    label(ax, 3.6, -2.15, r"round trip phase $\delta = 4\pi n d\cos\theta/\lambda$; "
          "each pass weaker by $R^2$", fontsize=9, va="top")
    # ring pattern
    zc, r0 = 7.0, 0.0
    for r in np.sqrt(np.arange(1, 6)*0.35):
        ax.add_patch(mpatches.Circle((zc, 0.0), r, fill=False, edgecolor=_SPECTRUM["red"], lw=1.4))
    label(ax, zc, -1.65, "rings in the focal plane\n(one per order)", fontsize=8, va="top")
    _finish(ax, (-0.8, 8.6), (-2.6, 2.0), title)


def absorption_layout(ax, kind="cell", title=None):
    """Sketch of an absorption measurement or of the rotational structure of
    a vibrational band (notebook 913, spectral lines and absorption).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"cell", "levels"}, optional
        "cell": a lamp, a gas cell of length L, and a spectrometer whose
        instrument function I smooths the transmittance exp(-sigma N L).
        "levels": rotational levels B J(J + 1) of the lower and upper
        vibrational state of a linear molecule (even J below, odd J above, as
        for the CO2 nu3 band), the R (J -> J + 1) and P (J -> J - 1)
        transitions, and the resulting stick spectrum with the gap at nu0.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "levels":
        B, s = 0.03, 1.0
        lower = [0, 2, 4, 6, 8]
        upper = [1, 3, 5, 7, 9]
        y0, y1 = 0.0, 2.9
        for J in lower:
            y = y0 + B*J*(J + 1)
            ax.plot([0.0, 6.4], [y, y], color="0.3", lw=1.0)
            if J >= 4:
                label(ax, -0.1, y, "$J = {}$".format(J), fontsize=8, ha="right")
        label(ax, -0.1, 0.09, "$J = 0, 2$", fontsize=8, ha="right")
        for J in upper:
            y = y1 + 0.95*B*J*(J + 1)
            ax.plot([0.0, 6.4], [y, y], color="0.3", lw=1.0)
            label(ax, 6.5, y, "$J' = {}$".format(J), fontsize=8, ha="left")
        label(ax, -1.4, 1.0, "$v = 0$\n(even $J$)", fontsize=9)
        label(ax, -1.4, 4.0, "$v = 1$\n(odd $J$)", fontsize=9)
        for k, J in enumerate(lower):
            z = 3.4 + 0.42*k
            arrow(ax, z, y0 + B*J*(J + 1), z, y1 + 0.95*B*(J + 1)*(J + 2), color=_SPECTRUM["blue"],
                  lw=1.1)
            if J > 0:
                z = 2.8 - 0.42*k
                arrow(ax, z, y0 + B*J*(J + 1), z, y1 + 0.95*B*(J - 1)*J, color=_SPECTRUM["red"],
                      lw=1.1)
        label(ax, 5.3, -1.2, "R branch, $J \\to J + 1$", fontsize=8, color=_SPECTRUM["blue"])
        label(ax, 1.1, -1.2, "P branch, $J \\to J - 1$", fontsize=8, color=_SPECTRUM["red"])
        # stick spectrum
        yb = -2.2
        ax.plot([0.0, 6.4], [yb, yb], color="0.3", lw=0.8)
        nu0 = 3.2
        for J in range(0, 30, 2):
            S = (J + 1)*np.exp(-J*(J + 1)/180)
            zr = nu0 + 0.11*(J + 1)
            if zr < 6.3:
                ax.plot([zr, zr], [yb, yb + 0.07*S], color=_SPECTRUM["blue"], lw=1.2)
            if J > 0:
                zp = nu0 - 0.11*J - 0.05
                if zp > 0.1:
                    ax.plot([zp, zp], [yb, yb + 0.07*J*np.exp(-J*(J + 1)/180)],
                            color=_SPECTRUM["red"], lw=1.2)
        arrow(ax, nu0, yb - 0.45, nu0, yb - 0.05, color="0.3")
        label(ax, nu0, yb - 0.6, r"$\nu_0$ (no line)", fontsize=8, va="top")
        label(ax, 6.5, yb, r"$\tilde\nu$", fontsize=10, ha="left")
        label(ax, 3.2, yb - 1.15, "lines $4B$ apart: the odd $J$ of the ground state are missing",
              fontsize=8)
        _finish(ax, (-2.1, 7.4), (-3.7, 5.9), title)
        return
    if kind != "cell":
        raise ValueError("kind must be 'cell' or 'levels'")
    point_source(ax, -0.6, 0.0, size=90, text="lamp", text_dy=-0.35)
    for yy in (0.35, -0.35):
        ax.plot([-0.6, 0.4], [0.0, yy], color=ILLUMINATION, lw=0.8)
    lens(ax, 0.4, 0.55)
    band(ax, [0.4, 4.4], [0.35, 0.35], [0.4, 4.4], [-0.35, -0.35], color=ILLUMINATION, alpha=0.2)
    ax.add_patch(mpatches.Rectangle((1.0, -0.6), 2.8, 1.2, facecolor="#eef6ee", edgecolor="0.35",
                                    lw=1.2, zorder=2))
    for zw in (1.0, 3.8):
        ax.add_patch(mpatches.Rectangle((zw - 0.05, -0.6), 0.1, 1.2, facecolor=GLASS,
                                        edgecolor=EDGE, lw=1, zorder=3))
    rng = np.random.default_rng(4)
    ax.scatter(rng.uniform(1.15, 3.65, 40), rng.uniform(-0.5, 0.5, 40), s=6, color="#2f9e44",
               zorder=4)
    arrow(ax, 1.0, -0.85, 3.8, -0.85, style="<->", text="$L$", text_pos=(2.4, -1.05), fontsize=10)
    label(ax, 2.4, 0.8, "gas: $N$ molecules/cm³, cross section $\\sigma(\\nu)$", fontsize=8,
          va="bottom")
    lens(ax, 4.4, 0.55)
    ax.plot([4.4, 5.2], [0.35, 0.0], color=ILLUMINATION, lw=0.8)
    ax.plot([4.4, 5.2], [-0.35, 0.0], color=ILLUMINATION, lw=0.8)
    ax.add_patch(mpatches.FancyBboxPatch((5.2, -0.55), 1.7, 1.1, boxstyle="round,pad=0.05",
                                         facecolor="#f3f0e6", edgecolor="0.35", lw=1.2, zorder=3))
    label(ax, 6.05, 0.0, "spectrometer\ninstrument\nfunction $I$", fontsize=8, zorder=4)
    label(ax, 3.3, -1.5, r"$T(\nu) = e^{-\sigma(\nu) N L}$,   measured: "
          r"$T_\mathrm{meas} = T \otimes I \neq e^{-(\sigma \otimes I) N L}$", fontsize=9)
    _finish(ax, (-1.0, 7.2), (-1.9, 1.3), title)


def imaging_spectrometer_layout(ax, kind="pushbroom", title=None):
    """Sketch of an imaging spectrometer (notebook 915, imaging spectroscopy).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"pushbroom", "offner", "cassi"}, optional
        "pushbroom": an aircraft images one line of the ground through a
        slit; each frame is that line against the wavelength, and the motion
        stacks the frames into the cube (x, y, lambda). "offner": the
        concentric Offner spectrometer, traced: slit, concave primary,
        convex grating (the stop, radius R/2), the same concave mirror again
        and the dispersed image of the slit, three wavelengths.
        "cassi": objective, coded mask in the image plane, relay, prism and
        detector, which sees the masked bands sheared against each other.
    title : str, optional
    """

    mpatches = _patches()
    cols = [_SPECTRUM["blue"], _SPECTRUM["green"], _SPECTRUM["red"]]
    if kind == "pushbroom":
        # ground in oblique projection: x across track (to the right), y along track (up-right)
        ox, oy = np.array([1.0, 0.0]), np.array([0.55, 0.35])
        P = lambda x, y, h=0.0: np.array([0.0, 0.0]) + x*ox + y*oy + np.array([0.0, h])
        ground = np.array([P(0, 0), P(4, 0), P(4, 4), P(0, 4)])
        ax.add_patch(mpatches.Polygon(ground, closed=True, facecolor="#e6efe0", edgecolor="0.5",
                                      lw=0.8, zorder=1))
        for yy in np.arange(0.4, 4.0, 0.4):
            a, b = P(0, yy), P(4, yy)
            ax.plot([a[0], b[0]], [a[1], b[1]], color="0.75", lw=0.4, zorder=1.5)
        line_y = 2.4
        a, b = P(0, line_y), P(4, line_y)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=_SPECTRUM["red"], lw=2.5, zorder=3)
        plane = P(2.0, line_y, 3.0)
        ax.add_patch(mpatches.Polygon([plane + [-0.5, 0.05], plane + [0.5, 0.05], plane + [0.0, 0.35]],
                                      closed=True, facecolor="0.3", zorder=4))
        ax.add_patch(mpatches.Polygon([a, b, plane], closed=True, facecolor=_SPECTRUM["red"],
                                      alpha=0.12, edgecolor="none", zorder=2))
        label(ax, plane[0], plane[1] + 0.55, "imaging spectrometer\n(slit across track)",
              fontsize=8, va="bottom")
        arrow(ax, *P(4.4, 1.0), *P(4.4, 3.4), color="0.3", lw=1.2, text="flight",
              text_pos=P(4.75, 2.2), fontsize=8)
        label(ax, *P(2.0, -0.45), "ground: one line per frame", fontsize=8)
        # data cube
        o = np.array([7.0, 0.3])
        cx, cy, cl = np.array([2.2, 0.0]), np.array([0.9, 0.6]), np.array([0.0, 2.0])
        faces = [[o, o + cx, o + cx + cl, o + cl], [o + cx, o + cx + cy, o + cx + cy + cl, o + cx + cl],
                 [o + cl, o + cx + cl, o + cx + cy + cl, o + cy + cl]]
        for fc, colr in zip(faces, ("#dbe7f3", "#c9dbec", "#eef4fa")):
            ax.add_patch(mpatches.Polygon(fc, closed=True, facecolor=colr, edgecolor="0.4",
                                          lw=0.8, zorder=2))
        k = 0.62
        sl = [o + k*cy, o + k*cy + cx, o + k*cy + cx + cl, o + k*cy + cl]
        ax.add_patch(mpatches.Polygon(sl, closed=True, facecolor=_SPECTRUM["red"], alpha=0.3,
                                      edgecolor=_SPECTRUM["red"], lw=1.0, zorder=3))
        label(ax, *(o + 0.5*cx - [0, 0.3]), "$x$ (along the slit)", fontsize=8, va="top")
        label(ax, *(o + cx + 0.5*cy + [0.35, -0.1]), "$y$ (time)", fontsize=8, ha="left")
        label(ax, *(o - [0.25, -1.0]), r"$\lambda$", fontsize=10, ha="right")
        label(ax, *(o + 0.5*cx + k*cy + 0.5*cl), "one frame:\n$x$ × λ", fontsize=8)
        label(ax, 8.4, 3.5, "data cube", fontsize=9)
        _finish(ax, (-0.4, 10.6), (-0.8, 5.0), title)
        return
    if kind == "offner":
        R = 4.0
        c = np.array([0.0, 0.0])
        th = np.linspace(-0.75, 0.75, 80)
        ax.plot(R*np.cos(th), R*np.sin(th), color="0.25", lw=3, zorder=4)
        tg = np.linspace(-0.28, 0.28, 30)
        ax.plot(R/2*np.cos(tg), R/2*np.sin(tg), color="0.25", lw=2.5, zorder=4)
        for t in np.linspace(-0.26, 0.26, 9):
            p = R/2*np.array([np.cos(t), np.sin(t)])
            ax.plot([p[0], p[0] - 0.08*np.cos(t)], [p[1], p[1] - 0.08*np.sin(t)], color="0.25",
                    lw=0.8, zorder=4)
        ax.plot([0, 0], [-2.6, 2.6], color="0.6", lw=0.6, ls=":")
        ax.plot([0], [0], "+", color="0.3", ms=8)
        label(ax, -0.15, 0.0, "common\ncentre", fontsize=8, ha="right")
        ys = 1.3
        stop(ax, 0.0, 0.25, openings=((ys, 0.04),), width=0.06) if False else None
        ax.plot([-0.08, 0.08], [ys, ys], color="0.2", lw=3)
        label(ax, -0.15, ys, "slit", fontsize=9, ha="right")
        for k, col in enumerate(cols):
            shift = (k - 1)*0.07
            for ang in (-0.06, 0.0, 0.06):
                p = np.array([0.0, ys])
                d = np.array([np.cos(ang), np.sin(ang)])
                q = _circle_hit(p, d, c, R, far=True)
                nrm = (q - c)/R
                d = _reflect(d, nrm)
                pts = [p, q]
                q2 = _circle_hit(q, d, c, R/2)
                if q2 is None:
                    continue
                n2 = (q2 - c)/(R/2)
                d = _reflect(d, n2)
                tng = np.array([-n2[1], n2[0]])
                d = d + shift*tng
                d = d/np.hypot(*d)
                q3 = _circle_hit(q2, d, c, R, far=True)
                n3 = (q3 - c)/R
                d = _reflect(d, n3)
                tz = -q3[0]/d[0]
                q4 = q3 + tz*d
                pts += [q2, q3, q4]
                pts = np.array(pts)
                if k == 1 or ang == 0.0:
                    ax.plot(pts[:2, 0], pts[:2, 1], color="0.5", lw=0.6, zorder=3)
                ax.plot(pts[1:, 0], pts[1:, 1], color=col, lw=0.7, zorder=3, alpha=0.9)
        label(ax, R*np.cos(0.55) + 0.15, R*np.sin(0.55) + 0.2, "concave mirror\n(primary)",
              fontsize=8, ha="left")
        label(ax, R*np.cos(-0.55) + 0.15, R*np.sin(-0.55) - 0.2, "same mirror\n(tertiary)",
              fontsize=8, ha="left", va="top")
        label(ax, R/2 - 0.2, 0.75, "convex grating,\nradius $R/2$ (stop)", fontsize=8, ha="right")
        label(ax, -0.15, -1.3, "spectrum\n(image of the slit,\ndispersed)", fontsize=8, ha="right")
        _finish(ax, (-2.0, 5.6), (-3.2, 3.2), title)
        return
    if kind != "cassi":
        raise ValueError("kind must be 'pushbroom', 'offner' or 'cassi'")
    h = 0.6
    label(ax, -0.9, 0.0, "scene", fontsize=9)
    for yy in (0.5, -0.5):
        ax.plot([-0.5, 0.6], [yy, -yy*0.3], color="0.5", lw=0.8)
    lens(ax, 0.6, 0.7, text="objective", text_y=-0.95)
    ax.plot([0.6, 1.8], [0.15, -0.0], color="0.5", lw=0.8)
    ax.plot([0.6, 1.8], [-0.15, 0.0], color="0.5", lw=0.8)
    # coded mask: random binary column
    rng = np.random.default_rng(2)
    cells = rng.random(10) < 0.5
    for i, op in enumerate(cells):
        ax.add_patch(mpatches.Rectangle((1.75, -0.6 + 0.12*i), 0.1, 0.12,
                                        facecolor="white" if op else "0.15", edgecolor="0.4",
                                        lw=0.4, zorder=4))
    label(ax, 1.8, -0.95, "coded mask\n(image plane)", fontsize=8, va="top")
    band(ax, [1.85, 2.9], [0.0, 0.45], [1.85, 2.9], [0.0, -0.45], color="0.6", alpha=0.2)
    lens(ax, 2.9, 0.6, text="relay", text_y=-0.95)
    band(ax, [2.9, 3.8], [0.45, 0.45], [2.9, 3.8], [-0.45, -0.45], color="0.6", alpha=0.2)
    ax.add_patch(mpatches.Polygon([(3.75, -0.65), (4.45, -0.65), (4.1, 0.65)], closed=True,
                                  facecolor=GLASS, edgecolor=EDGE, lw=1.2, zorder=4))
    label(ax, 4.1, -0.95, "prism", fontsize=8, va="top")
    for k, col in enumerate(cols):
        t = (1 - k)*0.08
        band(ax, [4.4, 5.3], [0.45, 0.45 + 0.9*t], [4.4, 5.3], [-0.45, -0.45 + 0.9*t], color=col,
             alpha=0.12, lw=0.5)
        ax.plot([5.3, 6.4], [0.45 + 0.9*t, 1.9*t], color=col, lw=0.6)
        ax.plot([5.3, 6.4], [-0.45 + 0.9*t, 1.9*t], color=col, lw=0.6)
    lens(ax, 5.3, 0.65, text="relay", text_y=-0.95)
    detector(ax, 6.4, 0.6, width=0.08, text="detector", text_y=-0.95)
    # the detector picture: mask copies sheared per band
    x0 = 7.0
    for k, col in enumerate(cols):
        for i, op in enumerate(cells):
            if op:
                ax.add_patch(mpatches.Rectangle((x0 + 0.25*k, -0.6 + 0.12*i), 0.25, 0.12,
                                                facecolor=col, alpha=0.35, edgecolor="none",
                                                zorder=4))
    ax.add_patch(mpatches.Rectangle((x0, -0.6), 0.75, 1.2, fill=False, edgecolor="0.3", lw=0.8,
                                    zorder=5))
    label(ax, x0 + 0.4, -0.95, "detector: bands\nshifted and summed", fontsize=8, va="top")
    _finish(ax, (-1.3, 8.2), (-1.6, 1.0), title)


# --------------------------------------------------------------------------
# AR/VR and head-up displays (notebooks 920 (AR waveguide combiners) to 923 (head-up displays))
# --------------------------------------------------------------------------

AR_IMAGE = "#2f9e44"
AR_WORLD = "0.55"
AR_GHOST = "#d6604d"


def _eye_icon(ax, z, y, size=0.35, facing="left", zorder=6):
    """A schematic eye (ball, cornea and pupil) looking left, right, up or
    down."""

    mpatches = _patches()
    u = {"left": (-1, 0), "right": (1, 0), "up": (0, 1), "down": (0, -1)}[facing]
    ax.add_patch(mpatches.Circle((z, y), size, facecolor="white", edgecolor="0.3", lw=1.0,
                                 zorder=zorder))
    w, h = (0.22*size, 0.75*size) if u[1] == 0 else (0.75*size, 0.22*size)
    ax.add_patch(mpatches.Ellipse((z + u[0]*0.78*size, y + u[1]*0.78*size), w, h,
                                  facecolor="#9fc5e0", edgecolor="0.3", lw=0.8, zorder=zorder + 0.1))
    v = (-u[1], u[0])
    c = np.array([z + u[0]*size, y + u[1]*size])
    ax.plot([c[0] - 0.28*size*v[0], c[0] + 0.28*size*v[0]],
            [c[1] - 0.28*size*v[1], c[1] + 0.28*size*v[1]], color="0.15", lw=1.6,
            zorder=zorder + 0.2)


def waveguide_combiner(ax, kind="side", title=None):
    """Sketch of a diffractive waveguide combiner (notebook 920, AR waveguide combiners).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"side", "epe2d"}, optional
        "side": a projector, the in-coupling grating, the guided zigzag by
        total internal reflection and the out-coupling grating that
        replicates the pupil towards the eye, with the light of the world
        passing through. "epe2d": the plate seen from the front with the
        in-coupler, the fold grating that expands the pupil along one
        direction and the out-coupler that expands it along the other,
        with their grating vectors summing to zero.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "epe2d":
        ax.add_patch(mpatches.FancyBboxPatch((0.0, 0.0), 6.0, 3.6, boxstyle="round,pad=0.05",
                                             facecolor=GLASS, edgecolor=EDGE, lw=1.0, alpha=0.6))
        ic = mpatches.Circle((0.8, 2.8), 0.45, facecolor="#f1d48a", edgecolor="0.3", lw=0.9)
        ax.add_patch(ic)
        fold = mpatches.Polygon([[1.6, 2.4], [5.6, 2.4], [5.6, 3.3], [1.6, 3.3]], closed=True,
                                facecolor="#cfe8cf", edgecolor="0.3", lw=0.9)
        ax.add_patch(fold)
        oc = mpatches.Rectangle((1.6, 0.25), 4.0, 1.95, facecolor="#e8d9f3", edgecolor="0.3", lw=0.9)
        ax.add_patch(oc)
        for x in np.linspace(0.45, 1.15, 6):            # in-coupler grooves (vertical)
            h = np.sqrt(max(0.45**2 - (x - 0.8)**2, 0.0))
            ax.plot([x, x], [2.8 - h, 2.8 + h], color="0.35", lw=0.6)
        for t in np.linspace(1.0, 6.6, 18):              # fold grooves at 45°
            line, = ax.plot([t - 1.0, t + 1.0], [3.85, 1.85], color="0.45", lw=0.5)
            line.set_clip_path(fold)
        for y in np.linspace(0.4, 2.05, 9):              # out-coupler grooves (horizontal)
            ax.plot([1.65, 5.55], [y, y], color="0.45", lw=0.5)
        arrow(ax, 0.8, 2.8, 2.0, 2.8, color=AR_IMAGE, lw=1.6)
        for x in np.linspace(2.2, 5.2, 4):
            arrow(ax, x, 2.85, x, 2.2, color=AR_IMAGE, lw=1.1)
            for y in (1.7, 1.1, 0.5):
                ax.add_patch(mpatches.Circle((x, y), 0.08, facecolor=AR_IMAGE, edgecolor="none",
                                             alpha=0.6))
        label(ax, 0.8, 3.45, "in-coupler", fontsize=8)
        label(ax, 3.6, 3.5, "fold grating: expands along x, turns the light down", fontsize=8)
        label(ax, 3.6, 0.05, "out-coupler: expands along y, sends the copies to the eye",
              fontsize=8, va="top")
        # k-space triangle
        o = np.array([7.4, 1.4])
        G1 = np.array([1.2, 0.0])
        G2 = np.array([-0.6, -1.04])
        G3 = -(G1 + G2)
        for start, G, txt in ((o, G1, r"$\mathbf{G}_\mathrm{in}$"), (o + G1, G2, r"$\mathbf{G}_\mathrm{fold}$"),
                              (o + G1 + G2, G3, r"$\mathbf{G}_\mathrm{out}$")):
            arrow(ax, *start, *(start + G), color="0.25", lw=1.3)
            mid = start + G/2 + 0.25*np.array([-G[1], G[0]])/np.hypot(*G)
            label(ax, *mid, txt, fontsize=9)
        label(ax, 8.0, 2.35, "grating vectors\nsum to zero:\nthe image leaves\nas it came in",
              fontsize=8)
        _finish(ax, (-0.3, 9.2), (-0.5, 3.9), title)
        return
    if kind != "side":
        raise ValueError("kind must be 'side' or 'epe2d'")
    t = 0.6
    ax.add_patch(mpatches.Rectangle((0.0, 0.0), 9.0, t, facecolor=GLASS, edgecolor=EDGE, lw=1.0))
    _sawtooth(ax, (0.3, t), (1.5, t), n=6, depth=0.07)
    for x in np.linspace(3.2, 8.6, 28):
        ax.plot([x, x], [t, t + 0.06], color="0.3", lw=0.8)
    ax.plot([3.15, 8.65], [t, t], color="0.3", lw=0.8)
    # projector above the in-coupler, light from the top
    ax.add_patch(mpatches.FancyBboxPatch((0.3, 2.1), 1.2, 0.6, boxstyle="round,pad=0.03",
                                         facecolor="0.85", edgecolor="0.35", lw=0.9))
    label(ax, 0.9, 2.4, "projector", fontsize=8)
    band(ax, [0.5, 0.5], [2.1, t], [1.3, 1.3], [2.1, t], color=AR_IMAGE, alpha=0.25)
    # zigzag inside, coming out at the bottom (eye side)
    zz = [0.9, 1.6]
    y = [t, 0.0]
    while zz[-1] < 8.6:
        zz.append(zz[-1] + 0.7)
        y.append(t if y[-1] == 0.0 else 0.0)
    zz, y = np.array(zz), np.array(y)
    ax.plot(zz, y, color=AR_IMAGE, lw=1.4)
    hits = zz[(y == t) & (zz > 3.1) & (zz < 8.7)]
    for k, x in enumerate(hits):
        a = 0.85*0.86**k
        arrow(ax, x, 0.0, x, -1.0, color=AR_IMAGE, lw=1.2*a + 0.3)
        ax.plot([x, x], [t, 0.0], color=AR_IMAGE, lw=0.6, ls=":", alpha=0.7)
    label(ax, 2.2, 0.3, "TIR", fontsize=8, color=AR_IMAGE)
    label(ax, 0.9, -0.12, "in-coupler", fontsize=8, va="top")
    label(ax, 5.9, 0.85, "out-coupler: a little light leaves at every hit", fontsize=8,
          va="bottom")
    _eye_icon(ax, 5.8, -1.75, size=0.32, facing="up")
    ax.plot([4.6, 7.0], [-1.25, -1.25], color="0.4", lw=0.8, ls="--")
    label(ax, 7.1, -1.25, "eye box", fontsize=8, ha="left")
    for x in (4.0, 7.6):
        arrow(ax, x, 1.9, x, -0.9, color=AR_WORLD, lw=1.0)
    label(ax, 7.7, 1.6, "world", fontsize=8, ha="left", color=AR_WORLD)
    _finish(ax, (-0.2, 9.4), (-2.3, 2.9), title)


def volume_grating_layout(ax, kind="transmission", title=None):
    """Sketch of a thick volume holographic grating (notebook 921, volume holographic gratings).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"transmission", "reflection"}, optional
        Fringes nearly perpendicular to the surface (the diffracted beam
        leaves through the back) or nearly parallel to it (the diffracted
        beam leaves through the front), with the incident wave R, the
        signal S and the grating vector K = R - S at the Bragg angle.
    title : str, optional
    """

    mpatches = _patches()
    if kind not in ("transmission", "reflection"):
        raise ValueError("kind must be 'transmission' or 'reflection'")
    d, w = 1.6, 4.0
    ax.add_patch(mpatches.Rectangle((0.0, 0.0), w, d, facecolor="#f3ead9", edgecolor="0.4", lw=1.0))
    phi = np.radians(80.0 if kind == "transmission" else 15.0)   # angle of K to the normal (y)
    K = np.array([np.sin(phi), -np.cos(phi)])                     # normal along -y (into the slab)
    t = np.array([K[1], -K[0]])                                    # along the fringes
    spacing = 0.28 if kind == "transmission" else 0.2
    for s in np.arange(-12, 13)*spacing:
        c = np.array([w/2, d/2]) + s*K
        p0, p1 = c - 5*t, c + 5*t
        # clip to the slab
        ts = np.linspace(0, 1, 400)
        pts = p0[None, :] + ts[:, None]*(p1 - p0)[None, :]
        m = (pts[:, 0] > 0) & (pts[:, 0] < w) & (pts[:, 1] > 0) & (pts[:, 1] < d)
        if m.sum() > 1:
            ax.plot(pts[m, 0], pts[m, 1], color="#b5651d", lw=0.8, alpha=0.7)
    # Bragg geometry: R makes the same angle with the fringes as S
    beta = 1.0
    Kmag = 0.7 if kind == "transmission" else 1.6
    cos_arg = Kmag/(2*beta)
    th = phi - np.arccos(cos_arg)                    # Kogelnik's theta from the normal
    R = beta*np.array([np.sin(th), -np.cos(th)])
    S = R - Kmag*K
    entry = np.array([w/2 - 0.5*np.tan(th)*d, d])
    hit = np.array([w/2, d/2])
    ax.plot([entry[0] - 1.2*R[0], hit[0]], [entry[1] - 1.2*R[1], hit[1]], color=AR_IMAGE, lw=1.8)
    arrow(ax, entry[0] - 1.2*R[0], entry[1] - 1.2*R[1], entry[0] - 0.6*R[0], entry[1] - 0.6*R[1],
          color=AR_IMAGE, lw=1.8)
    zero = hit + 1.6*R
    ax.plot([hit[0], zero[0]], [hit[1], zero[1]], color=AR_IMAGE, lw=1.0, ls="--", alpha=0.6)
    out = hit + 1.6*S/np.hypot(*S)
    arrow(ax, *hit, *out, color=AR_GHOST, lw=1.8)
    label(ax, entry[0] - 1.25*R[0] - 0.1, entry[1] - 1.25*R[1], "R", fontsize=10, color=AR_IMAGE,
          ha="right")
    label(ax, out[0] + 0.15*np.sign(S[0] + 1e-9), out[1], "S", fontsize=10, color=AR_GHOST,
          ha="left" if S[0] >= 0 else "right")
    # vector triangle, labels pushed away from its centroid
    o = np.array([w + 1.5, 1.7 if kind == "transmission" else 0.3])
    cen = o + (R + S)/3
    for p0, p1, color, txt in ((o, o + R, AR_IMAGE, r"$\mathbf{k}_R$"), (o, o + S, AR_GHOST, r"$\mathbf{k}_S$"),
                               (o + S, o + R, "#b5651d", r"$\mathbf{K}$")):
        mid = (p0 + p1)/2
        off = mid - cen
        arrow(ax, *p0, *p1, color=color, lw=1.4, text=txt,
              text_pos=mid + 0.28*off/np.hypot(*off))
    label(ax, w/2, d + 1.55, r"Bragg: $\mathbf{k}_S = \mathbf{k}_R - \mathbf{K}$ with "
          r"$|\mathbf{k}_S| = |\mathbf{k}_R|$", fontsize=9)
    label(ax, w, -0.15, "thickness $d$, index $n_0 + n_1\\cos(\\mathbf{K}\\cdot\\mathbf{r})$",
          fontsize=8, va="top", ha="right")
    _finish(ax, (-1.6, w + 2.9), (-1.8, d + 1.9), title)


def pancake_lens(ax, ghost=True, title=None):
    """Sketch of a pancake (polarization folded) VR lens (notebook 922, pancake lenses).

    Display with a polarizer and a quarter wave plate (circular light), a
    curved half mirror, a quarter wave plate and a reflective polarizer;
    the image light passes the cavity three times (unfolded drawing of the
    three passes side by side), the direct leak through the reflective
    polarizer is the ghost.

    Parameters
    ----------
    ax : matplotlib Axes
    ghost : bool, optional
        Also draw the ghost path.
    title : str, optional
    """

    mpatches = _patches()
    h = 1.5
    z_d, z_hm, z_q, z_rp, z_eye = 0.0, 1.2, 2.4, 2.8, 4.6
    ax.add_patch(mpatches.Rectangle((z_d - 0.2, -h), 0.2, 2*h, facecolor="0.3", edgecolor="0.2"))
    label(ax, z_d - 0.1, -h - 0.15, "display\n+ polarizer\n+ QWP", fontsize=8, va="top")
    yy = np.linspace(-h, h, 50)
    ax.plot(z_hm + 0.25*(1 - (yy/h)**2), yy, color="#5b7fa6", lw=3)
    label(ax, z_hm + 0.1, -h - 0.15, "half mirror\n(curved)", fontsize=8, va="top")
    ax.add_patch(mpatches.Rectangle((z_q - 0.06, -h), 0.12, 2*h, facecolor="#e8d9f3",
                                    edgecolor="#6a4c93", lw=0.8))
    label(ax, z_q, h + 0.15, "QWP", fontsize=8, va="bottom")
    ax.plot([z_rp, z_rp], [-h, h], color="0.25", lw=3)
    for y in np.linspace(-h + 0.2, h - 0.2, 7):
        ax.plot([z_rp + 0.03, z_rp + 0.12], [y, y], color="0.25", lw=0.8)
    label(ax, z_rp + 0.1, -h - 0.15, "reflective\npolarizer", fontsize=8, va="top")
    _eye_icon(ax, z_eye, 0.0, size=0.35, facing="left")
    # the three passes, drawn at three heights
    ys = (0.9, 0.55, 0.2)
    zh = z_hm + 0.25*(1 - (ys[0]/h)**2)
    arrow(ax, z_d + 0.05, ys[0], zh, ys[0], color=AR_IMAGE, lw=1.6)
    ax.plot([zh, z_rp], [ys[0], ys[0]], color=AR_IMAGE, lw=1.6)
    ax.plot([z_rp, z_rp], [ys[0], ys[1]], color=AR_IMAGE, lw=1.0)
    zh1 = z_hm + 0.25*(1 - (ys[1]/h)**2)
    arrow(ax, z_rp, ys[1], zh1 + 0.02, ys[1], color=AR_IMAGE, lw=1.6)
    ax.plot([zh1, zh1], [ys[1], ys[2]], color=AR_IMAGE, lw=1.0)
    arrow(ax, zh1, ys[2], z_eye - 0.4, ys[2], color=AR_IMAGE, lw=1.6)
    label(ax, (z_d + zh)/2, ys[0] + 0.12, "circular", fontsize=7, va="bottom", color=AR_IMAGE)
    label(ax, (z_q + z_rp)/2, ys[0] + 0.12, "x", fontsize=7, va="bottom", color=AR_IMAGE)
    label(ax, (z_q + zh1)/2 - 0.2, ys[1] + 0.1, "reflected", fontsize=7, va="bottom",
          color=AR_IMAGE)
    label(ax, (z_rp + z_eye)/2, ys[2] + 0.1, "y: passes", fontsize=7, va="bottom", color=AR_IMAGE)
    if ghost:
        yg = -0.6
        zg = z_hm + 0.25*(1 - (yg/h)**2)
        ax.plot([z_d + 0.05, zg], [yg, yg], color=AR_GHOST, lw=1.2, ls="--")
        arrow(ax, zg, yg, z_eye - 0.4, yg, color=AR_GHOST, lw=1.2, style="-|>")
        ax.plot([zg, z_eye - 0.4], [yg, yg], color=AR_GHOST, lw=1.2, ls="--")
        label(ax, (z_rp + z_eye)/2, yg - 0.12,
              "ghost: leaks through\nwhen the QWP is not\nexactly a quarter wave", fontsize=7,
              va="top", color=AR_GHOST)
    label(ax, 2.3, h + 0.6, "three passes through the cavity: power of a mirror, length of one third",
          fontsize=8)
    _finish(ax, (-0.8, 5.3), (-h - 1.0, h + 0.9), title)


def hud_layout(ax, kind="layout", title=None):
    """Sketch of a windshield head-up display (notebook 923, head-up displays).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"layout", "double_image"}, optional
        "layout": picture generating unit, fold mirror and concave (freeform)
        mirror in the dashboard, the windshield as the last, off-axis
        mirror, the eye box and the virtual image in front of the car.
        "double_image": a windshield cross-section with the reflections at
        the inner and outer surface, which give two images, and a wedge
        that brings them together.
    title : str, optional
    """

    mpatches = _patches()

    def unit(v):
        v = np.asarray(v, dtype=float)
        return v/np.hypot(*v)

    def refl(d, nrm):
        return d - 2*np.dot(d, nrm)*nrm

    def refr(d, nrm, n1, n2):
        nrm = -nrm if np.dot(d, nrm) > 0 else nrm
        c = -np.dot(d, nrm)
        r = n1/n2
        return r*d + (r*c - np.sqrt(1 - r**2*(1 - c**2)))*nrm

    def hit_line(p, d, q, t):
        s_, _ = np.linalg.solve(np.array([[d[0], -t[0]], [d[1], -t[1]]]), q - p)
        return p + s_*d

    if kind == "double_image":
        t_ws = unit([-0.62, 0.78])                 # along the windshield, upwards towards the roof
        n_ws = np.array([t_ws[1], -t_ws[0]])       # outwards (to the car's front)
        q0 = np.array([1.0, 1.0])
        thick, n_g, wedge = 0.45, 1.5, np.radians(3.5)
        rot = np.array([[np.cos(wedge), -np.sin(wedge)], [np.sin(wedge), np.cos(wedge)]])
        t_out = rot @ t_ws
        q1 = q0 + thick*n_ws
        poly = [q0 - 1.9*t_ws, q0 + 2.1*t_ws, q1 + 2.1*t_out, q1 - 1.9*t_out]
        ax.add_patch(mpatches.Polygon(poly, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1.0))
        eye = np.array([-2.6, 1.3])
        _eye_icon(ax, *eye, size=0.28, facing="right")
        start = eye + [0.3, 0.0]
        # primary: eye ray to the inner surface
        d = unit(q0 - start)
        r = refl(d, n_ws)
        ax.plot(*np.c_[start, q0], color=AR_IMAGE, lw=1.6)
        ax.plot(*np.c_[q0, q0 + 2.6*r], color=AR_IMAGE, lw=1.6)
        arrow(ax, *(q0 + 1.6*r), *(q0 + 1.2*r), color=AR_IMAGE, lw=1.6)
        # secondary: a parallel eye ray slightly lower, through the glass
        d2 = d
        p_in = hit_line(start + np.array([0.0, -0.12]), d2, q0, t_ws)
        d_g = refr(d2, n_ws, 1.0, n_g)
        n_out = np.array([t_out[1], -t_out[0]])
        p_back = hit_line(p_in, d_g, q1, t_out)
        d_g2 = refl(d_g, n_out)
        p_out = hit_line(p_back, d_g2, q0, t_ws)
        d_out = refr(d_g2, n_ws, n_g, 1.0)
        pts = np.array([start + [0.0, -0.12], p_in, p_back, p_out])
        ax.plot(pts[:, 0], pts[:, 1], color=AR_GHOST, lw=1.1, ls="--")
        ax.plot(*np.c_[p_out, p_out + 2.6*d_out], color=AR_GHOST, lw=1.1, ls="--")
        arrow(ax, *(p_out + 1.6*d_out), *(p_out + 1.2*d_out), color=AR_GHOST, lw=1.1)
        label(ax, *(q0 + 2.75*r + np.array([0.0, -0.1])), "from the HUD mirror", fontsize=8,
              va="top", color=AR_IMAGE)
        label(ax, eye[0], eye[1] - 0.45, "eye", fontsize=8, va="top")
        label(ax, *(q0 + 1.6*t_ws + 0.9*n_ws), "inner surface: image\nouter surface: ghost",
              fontsize=8, ha="left")
        label(ax, *(q1 - 1.2*t_out + 0.35*n_ws), "wedge (PVB interlayer)\nturns the ghost\n"
              "onto the image", fontsize=8, ha="left", va="top")
        _finish(ax, (-3.2, 4.6), (-2.0, 3.4), title)
        return
    if kind != "layout":
        raise ValueError("kind must be 'layout' or 'double_image'")
    ws0, ws1 = np.array([1.6, 1.2]), np.array([-1.0, 4.4])
    t_ws = unit(ws1 - ws0)
    n_ws = np.array([t_ws[1], -t_ws[0]])
    ax.add_patch(mpatches.Polygon([[-1.6, 0.0], [1.7, 0.0], [1.7, 1.2], [-1.6, 1.2]], closed=True,
                                  facecolor="0.93", edgecolor="0.6", lw=0.8))
    label(ax, -1.5, 0.08, "dashboard", fontsize=7, ha="left", va="bottom", color="0.4")
    ax.plot(*np.c_[ws0, ws1], color=EDGE, lw=4, alpha=0.6)
    label(ax, ws1[0] - 0.1, ws1[1] + 0.1, "windshield", fontsize=8, va="bottom")
    eye = np.array([-3.0, 2.75])
    hit = ws0 + 0.42*(ws1 - ws0)
    d = unit(hit - (eye + [0.3, 0.0]))
    r = refl(d, n_ws)                       # direction from the hit towards the HUD mirror
    m = hit + 1.45*(-r) if (hit + 1.45*(-r))[1] < 1.2 else hit + 1.45*r
    fold = np.array([-0.9, 0.55])
    pgu = np.array([0.6, 0.3])

    def draw_mirror(c, a, b, half, curve):
        nrm = unit(unit(a - c) + unit(b - c))
        tan = np.array([nrm[1], -nrm[0]])
        s_ = np.linspace(-1, 1, 30)
        pts = c[None, :] + half*s_[:, None]*tan[None, :] - curve*(1 - s_[:, None]**2)*nrm[None, :]
        ax.plot(pts[:, 0], pts[:, 1], color="0.3", lw=3, solid_capstyle="round")

    draw_mirror(m, fold, hit, 0.4, 0.08)
    draw_mirror(fold, pgu, m, 0.3, 0.0)
    ax.add_patch(mpatches.Rectangle((pgu[0] - 0.3, pgu[1] - 0.12), 0.6, 0.12, facecolor="0.3"))
    for p, q in ((pgu, fold), (fold, m), (m, hit), (hit, eye + [0.3, 0.0])):
        ax.plot(*np.c_[p, q], color=AR_IMAGE, lw=1.5)
    arrow(ax, *(0.5*(hit + eye + [0.3, 0.0]) + 0.1*d), *(0.5*(hit + eye + [0.3, 0.0]) - 0.1*d),
          color=AR_IMAGE, lw=1.5)
    label(ax, pgu[0] + 0.4, pgu[1] - 0.08, "display (PGU)", fontsize=8, ha="left", va="center")
    label(ax, fold[0], fold[1] + 0.35, "fold\nmirror", fontsize=8, va="bottom")
    label(ax, m[0] - 0.4, m[1] + 0.5, "concave freeform\nmirror", fontsize=8, ha="right")
    _eye_icon(ax, *eye, size=0.3, facing="right")
    ax.add_patch(mpatches.Rectangle((eye[0] - 0.15, eye[1] - 0.45), 0.3, 0.9, fill=False,
                                    edgecolor="0.4", lw=0.8, ls="--"))
    label(ax, eye[0], eye[1] - 0.55, "eye box", fontsize=8, va="top")
    vi = hit + 4.6*d
    ax.plot(*np.c_[hit, vi], color=AR_IMAGE, lw=1.0, ls=":")
    ax.add_patch(mpatches.Rectangle((vi[0] - 0.05, vi[1] - 0.35), 0.1, 0.7, facecolor=AR_IMAGE,
                                    alpha=0.35, edgecolor=AR_IMAGE))
    label(ax, vi[0], vi[1] + 0.45, "virtual image\n2 to 15 m ahead", fontsize=8, va="bottom",
          color=AR_IMAGE)
    _finish(ax, (-3.6, 6.4), (-0.3, 5.0), title)


# ----------------------------------------------------------------------------
# lens design classics: zoom lenses, Q aspheres, progressive spectacle lenses
# ----------------------------------------------------------------------------

def _negative_lens(ax, z, h, thickness=None, color=GLASS, edgecolor=EDGE, zorder=3):
    """Draw a thin biconcave lens of half height h at z."""

    mpatches = _patches()
    t = 0.22*h if thickness is None else thickness
    yy = np.linspace(-h, h, 41)
    bulge = t/2*(0.25 + (yy/h)**2)
    pts = np.r_[np.c_[z + bulge, yy], np.c_[z - bulge[::-1], yy[::-1]]]
    patch = mpatches.Polygon(pts, closed=True, facecolor=color, edgecolor=edgecolor, lw=1,
                             zorder=zorder)
    ax.add_patch(patch)
    return patch


def zoom_cams(ax, positions=(20.0, 30.0, 36.5), title=None):
    """Mechanically compensated afocal zoom of four thin groups at three
    zoom positions, with the cam paths of variator and compensator.

    The groups (f = 60, -12, 30, 40 layout units) come from
    `zoom.four_group_zoom()`: the variator (group 2) moves linearly, the
    compensator (group 3) follows the curved cam that keeps the beam
    behind it collimated, so the prime lens (group 4) always focuses into
    the same image plane.

    Parameters
    ----------
    ax : matplotlib Axes
    positions : three numbers, optional
        Variator positions (layout units) of the three rows.
    title : str, optional
    """

    from .zoom import four_group_zoom

    f1, f2, f3, f4, z4 = 60.0, -12.0, 30.0, 40.0, 110.0
    s = 0.05                     # layout units -> drawing units
    row = 2.0                    # vertical distance of the rows
    h = 0.55
    z2_cam = np.linspace(positions[0], positions[-1], 60)
    z3_cam = four_group_zoom(f1, f2, f3, f4, z2_cam, z4=z4)[0]
    names = ("wide", "middle", "tele")
    rows = []
    for k, z2 in enumerate(positions):
        y0 = -k*row
        z3, efl, zi = [v[0] for v in four_group_zoom(f1, f2, f3, f4, [z2], z4=z4)]
        rows.append((z2, z3))
        ax.axhline(y0, color="0.75", lw=0.6, zorder=1)
        lens(ax, 0.0, h, text=None)
        _negative_lens(ax, s*z2, 0.8*h)
        lens(ax, s*z3, 0.8*h)
        lens(ax, s*z4, 0.8*h)
        for p in ax.patches[-4:]:
            p.set_xy(p.get_xy() + np.array([0.0, y0]))
        # marginal ray of an axial beam (height 0.4) in units of the layout
        L = [(0.0, f1), (z2, f2), (z3, f3), (z4, f4)]
        zz, yy = paraxial_ray(L, -12.0, 0.35/s*0.5, 0.0, zi + 10)
        ax.plot(s*zz, y0 + s*yy*0.8, color=IMAGING, lw=1.0, zorder=2)
        ax.plot(s*zz, y0 - s*yy*0.8, color=IMAGING, lw=1.0, zorder=2)
        label(ax, -1.0, y0, "{}\nf = {:.0f}".format(names[k], efl), fontsize=8, ha="right")
        plane(ax, s*zi, 0.35)
        ax.plot([s*zi, s*zi], [y0 - 0.35, y0 + 0.35], color="0.3", lw=1.5)
    # cam paths
    ys = -np.arange(len(positions))*row
    ax.plot([s*r[0] for r in rows], ys, color="#d6604d", ls="--", lw=1.0, zorder=1)
    zcam = np.interp(np.linspace(0, len(positions) - 1, 60), np.arange(len(positions)),
                     np.arange(len(positions)))
    z2c = np.interp(zcam, np.arange(len(positions)), positions)
    z3c = four_group_zoom(f1, f2, f3, f4, z2c, z4=z4)[0]
    ax.plot(s*z3c, -zcam*row, color="#5aa469", ls="--", lw=1.0, zorder=1)
    y_top = 0.95
    label(ax, 0.2, y_top, "G1 (fixed,\nfocusing)", fontsize=8, va="bottom", ha="right")
    label(ax, s*positions[0] - 0.1, y_top, "G2\nvariator", fontsize=8, va="bottom",
          color="#d6604d", ha="right")
    label(ax, s*rows[0][1] + 0.1, y_top, "G3\ncompensator", fontsize=8, va="bottom",
          color="#5aa469", ha="left")
    label(ax, s*z4, y_top, "G4 (fixed)", fontsize=8, va="bottom")
    label(ax, s*(z4 + f4), y_top, "image", fontsize=8, va="bottom")
    _finish(ax, (-2.2, s*(z4 + f4) + 0.8), (-(len(positions) - 1)*row - 1.0, 1.6), title)


def qbfs_geometry(ax, title=None):
    """A strong asphere, its best fit sphere through vertex and rim and the
    departure measured along the normal of the sphere (Forbes' Q-bfs).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    r = np.linspace(-1.0, 1.0, 301)
    c_bfs = 0.75
    u2 = r**2
    dep = 0.55*u2*(1 - u2)*(1 - 1.4*u2)
    zs = c_bfs*u2/(1 + np.sqrt(1 - c_bfs**2*u2))
    # departure along the sphere normal
    n_r = -c_bfs*r
    n_z = np.sqrt(1 - c_bfs**2*u2)
    za, ra = zs + dep*n_z, r + dep*n_r
    ax.plot(zs, r, color="0.55", ls="--", lw=1.2)
    ax.plot(za, ra, color=EDGE, lw=2.2)
    for rr in (-0.75, -0.55, -0.35, 0.3, 0.45, 0.6, 0.75):
        k = np.argmin(np.abs(r - rr))
        arrow(ax, zs[k], r[k], za[k], ra[k], color="#d6604d", lw=1.0)
    label(ax, zs[-1] + 0.05, 1.07, "rim: sphere and asphere meet (u = 1)", fontsize=8, ha="left")
    label(ax, -0.08, 0.0, "vertex (u = 0)", fontsize=8, ha="right")
    label(ax, 0.5, -0.95, "best fit sphere $c_\\mathrm{bfs}$", fontsize=8, color="0.4",
          ha="left")
    label(ax, 0.32, 0.42, "departure along\nthe normal", fontsize=8, color="#d6604d", ha="left")
    label(ax, -0.12, -0.62, "asphere", fontsize=8, color=EDGE, ha="right")
    ax.plot([0, 0], [-1.1, 1.1], color="0.8", lw=0.6)
    ax.plot([-0.2, 0.9], [0, 0], color="0.6", lw=0.6, ls="-.")
    label(ax, 0.9, 0.06, "z", fontsize=8)
    label(ax, 0.03, 1.12, "r", fontsize=8)
    _finish(ax, (-0.6, 1.5), (-1.25, 1.3), title)


def progressive_lens_layout(ax, view="front", title=None):
    """A progressive addition spectacle lens.

    Parameters
    ----------
    ax : matplotlib Axes
    view : {"front", "side"}, optional
        "front": the zones on the lens (distance zone, corridor, near zone,
        astigmatic flanks; fitting cross and prism reference point).
        "side": the eye turning about its centre of rotation behind the
        lens, looking straight ahead into the distance zone and down
        through the corridor to a page at 40 cm.
    title : str, optional
    """

    mpatches = _patches()
    if view == "front":
        R = 1.0
        ax.add_patch(mpatches.Ellipse((0, 0), 2.6*R, 2.0*R, facecolor="#f4f8fb",
                                      edgecolor=EDGE, lw=1.5, zorder=1))
        th = np.linspace(0, np.pi, 60)
        ax.fill_between(1.25*np.cos(th), 0.08 + 0.05*np.sin(th), 0.08 + 0.92*np.sin(th),
                        color="#cfe3f3", zorder=2)
        label(ax, 0.0, 0.5, "distance zone", fontsize=9)
        # corridor
        yy = np.linspace(-0.62, 0.1, 40)
        w = 0.06 + 0.02*(yy - 0.1)**2
        ax.fill_betweenx(yy, -w, w, color="#9fc5e0", zorder=2)
        label(ax, 0.17, -0.25, "corridor", fontsize=8, ha="left")
        ax.add_patch(mpatches.Ellipse((-0.1, -0.72), 0.55, 0.28, facecolor="#9fc5e0",
                                      edgecolor="none", zorder=2))
        label(ax, -0.1, -0.72, "near", fontsize=8)
        # schematic iso-astigmatism lines: zero along the corridor, growing
        # sideways in proportion to the power gradient (Minkwitz)
        X, Y = np.meshgrid(np.linspace(-1.3, 1.3, 261), np.linspace(-1.0, 0.1, 111))
        grad = np.exp(-((Y + 0.3)/0.3)**2) + 0.4*np.exp(-((Y + 0.75)/0.25)**2)
        A = 2.2*np.abs(X)*grad*(1 + 0.6*np.abs(X))
        A[(X/1.3)**2 + Y**2 > 0.98] = np.nan
        ax.contour(X, Y, A, levels=[0.5, 1.0, 1.5], colors="#d6604d", linewidths=0.8, zorder=3)
        for sgn in (-1, 1):
            label(ax, sgn*0.85, -0.55, "astigmatism", fontsize=8, color="#d6604d")
        ax.plot([-0.1, 0.1], [0.15, 0.15], color="0.2", lw=1)
        ax.plot([0, 0], [0.05, 0.25], color="0.2", lw=1)
        label(ax, 0.3, 0.2, "fitting cross", fontsize=7, ha="left")
        _finish(ax, (-1.5, 1.5), (-1.15, 1.15), title)
        return
    if view != "side":
        raise ValueError("view must be 'front' or 'side'")
    # side view: lens at z = 0, eye's centre of rotation at z = 2.5 (27 mm scaled)
    zc = 2.6
    t = np.linspace(-1.1, 1.1, 50)
    ax.plot(0.12*t**2, t, color=EDGE, lw=2)
    ax.plot(0.12*t**2 + 0.12, t, color=EDGE, lw=2)
    ax.add_patch(mpatches.Circle((zc, 0.0), 1.15, facecolor="white", edgecolor="0.4", lw=1.2,
                                 zorder=1))
    ax.plot([zc], [0], "k+", ms=6)
    label(ax, zc + 0.15, 0.25, "centre of\nrotation", fontsize=7, ha="left", va="bottom")
    for ang, text in ((0.0, "distance: straight ahead"), (-0.42, "near: 40 cm, eye turned down")):
        d = np.array([-np.cos(ang), np.sin(ang)])
        p_lens = np.array([zc, 0]) + d*(zc/np.cos(ang))
        ax.plot([zc, p_lens[0]], [0, p_lens[1]], color=IMAGING, lw=1.0)
        q = p_lens + d*2.2
        ax.plot([p_lens[0], q[0]], [p_lens[1], q[1]], color=IMAGING, lw=1.0, ls="--")
        label(ax, q[0] - 0.05, q[1] + (0.15 if ang == 0 else -0.12), text, fontsize=8, ha="right")
        # pupil
        e = np.array([zc, 0]) + d*1.1
        nn = np.array([-d[1], d[0]])*0.22
        ax.plot([e[0] - nn[0], e[0] + nn[0]], [e[1] - nn[1], e[1] + nn[1]], color="0.2", lw=2.5)
    label(ax, 0.06, 1.25, "progressive surface\n(front)", fontsize=8)
    ax.annotate("", xy=(0.0, -1.35), xytext=(zc, -1.35),
                arrowprops=dict(arrowstyle="<->", color="0.4", lw=0.8))
    label(ax, zc/2, -1.5, "≈ 27 mm (vertex distance + 13.5 mm)", fontsize=7)
    _finish(ax, (-4.6, 4.0), (-1.9, 1.6), title)


# --------------------------------------------------------------------------
# 3D sensing and LiDAR (notebooks 930, time-of-flight LiDAR, to 133, triangulation and
# structured light)
# --------------------------------------------------------------------------

NIR = "#b2182b"
LO_COLOR = "#2a7ab9"


def _lidar_box(ax, z, y, w, h, text, color="0.92", fontsize=8):
    ax.add_patch(_patches().FancyBboxPatch((z, y - h/2), w, h, boxstyle="round,pad=0.05",
                                           facecolor=color, edgecolor="0.3", lw=0.9, zorder=4))
    label(ax, z + w/2, y, text, fontsize=fontsize, zorder=5)


def _pulse(ax, z, y, width=0.5, height=0.35, color=NIR, sigma=0.06):
    t = np.linspace(-width/2, width/2, 80)
    ax.plot(z + t, y + height*np.exp(-t**2/(2*sigma**2)), color=color, lw=1.2)


def lidar_layout(ax, kind="tof", title=None):
    """Sketch of a LiDAR (notebooks 930, time-of-flight LiDAR, and 931,
    FMCW LiDAR).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"tof", "fmcw"}, optional
        "tof": a pulsed laser and a scanner send a pulse to a Lambertian
        target in sunlight; the echo passes a lens, a narrow band filter
        and reaches an APD or SPAD, whose timing gives the range. "fmcw":
        a chirped narrow line laser is split into the transmitted beam and
        the local oscillator; the echo and the LO beat on a balanced
        receiver, and the beat frequency gives range and Doppler.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "tof":
        _lidar_box(ax, 0.0, 1.6, 1.4, 0.6, "pulsed laser\n905 / 1550 nm", "#fde2d6")
        mirror(ax, 2.2, 1.6, 0.6, np.pi/4 + 0.15)
        label(ax, 2.2, 2.2, "scanner", fontsize=8)
        arrow(ax, 1.45, 1.6, 2.1, 1.6, color=NIR, lw=1.4)
        _pulse(ax, 1.75, 1.75, 0.3, 0.25, sigma=0.04)
        # outgoing beam to target
        ax.plot([2.2, 8.0], [1.6, 1.05], color=NIR, lw=1.4)
        ax.add_patch(mpatches.Rectangle((8.0, -0.3), 0.25, 2.2, facecolor="#d8cfc4",
                                        edgecolor="0.4", lw=0.9))
        label(ax, 8.12, -0.55, "Lambertian target\nreflectivity ρ, range R", fontsize=8,
              va="top")
        # scattered light
        for a in np.radians(np.linspace(110, 250, 8)):
            ax.plot([8.0, 8.0 + 0.6*np.cos(a)], [1.05, 1.05 + 0.6*np.sin(a)], color=NIR, lw=0.6,
                    alpha=0.7)
        band(ax, [8.0, 3.2], [1.05, 0.55], [8.0, 3.2], [1.05, -0.35], color=NIR, alpha=0.12)
        # sun
        ax.add_patch(mpatches.Circle((6.0, 3.0), 0.3, facecolor="#f6c945", edgecolor="#e0a000"))
        for a in np.linspace(0, 2*np.pi, 12, endpoint=False):
            ax.plot([6.0 + 0.38*np.cos(a), 6.0 + 0.52*np.cos(a)],
                    [3.0 + 0.38*np.sin(a), 3.0 + 0.52*np.sin(a)], color="#e0a000", lw=1)
        arrow(ax, 6.3, 2.7, 7.95, 1.4, color="#e0a000", lw=1.0)
        label(ax, 7.3, 2.6, "sunlight: background", fontsize=8, color="#b07800")
        # receiver
        lens(ax, 3.1, 0.5, text=None)
        ax.add_patch(mpatches.Rectangle((2.45, -0.35), 0.1, 0.9, facecolor="#b9d7a8",
                                        edgecolor="0.3", lw=0.8))
        label(ax, 2.5, 0.75, "filter Δλ", fontsize=8)
        label(ax, 3.1, -0.6, "aperture D", fontsize=8, va="top")
        ax.plot([3.1, 1.6], [0.5, 0.1], color=NIR, lw=0.8)
        ax.plot([3.1, 1.6], [-0.4, 0.1], color=NIR, lw=0.8)
        detector(ax, 1.5, 0.25)
        label(ax, 1.3, -0.55, "APD / SPAD\nfield of view θ", fontsize=8, va="top")
        _lidar_box(ax, -0.1, 0.1, 1.2, 0.5, "timing\nt = 2R/c", "#efe6f4")
        _pulse(ax, 4.6, 0.25, 0.3, 0.15, sigma=0.04)
        label(ax, 4.6, 0.65, "weak echo", fontsize=8, color=NIR)
        _finish(ax, (-0.4, 9.0), (-1.2, 3.6), title)
        return
    if kind != "fmcw":
        raise ValueError("kind must be 'tof' or 'fmcw'")
    _lidar_box(ax, 0.0, 1.6, 1.5, 0.6, "chirped laser\nν(t): ramp B in T", "#fde2d6")
    # chirp inset
    t = np.linspace(0, 1, 50)
    ax.plot(0.1 + 1.2*t, 2.25 + 0.4*np.abs(((2*t) % 2) - 1)[::-1], color=NIR, lw=1.0)
    label(ax, 0.75, 2.85, "triangular chirp", fontsize=8)
    ax.plot([1.55, 2.4], [1.6, 1.6], color=NIR, lw=1.4)
    beam_splitter(ax, 2.6, 1.6, 0.4)
    label(ax, 2.6, 2.05, "tap", fontsize=8)
    ax.plot([2.8, 3.8], [1.6, 1.6], color=NIR, lw=1.4)
    ax.add_patch(mpatches.Circle((4.1, 1.6), 0.3, facecolor="white", edgecolor="0.3", lw=1.0))
    ax.annotate("", xy=(4.25, 1.75), xytext=(3.95, 1.75),
                arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-0.6", color="0.3"))
    label(ax, 4.1, 2.15, "circulator", fontsize=8)
    ax.plot([4.4, 5.1], [1.6, 1.6], color=NIR, lw=1.4)
    ax.add_patch(mpatches.Ellipse((5.2, 1.6), 0.16, 0.9, facecolor=GLASS, edgecolor=EDGE, lw=1.0))
    ax.plot([5.3, 8.0], [1.6, 1.6], color=NIR, lw=1.4)
    ax.add_patch(mpatches.Rectangle((8.0, 0.6), 0.25, 2.0, facecolor="#d8cfc4", edgecolor="0.4",
                                    lw=0.9))
    arrow(ax, 8.6, 1.6, 8.3, 1.6, color="0.3", text="v", text_pos=(8.7, 1.85))
    label(ax, 8.12, 0.4, "target: R, v", fontsize=8, va="top")
    ax.plot([5.3, 7.9], [1.45, 1.45], color=NIR, lw=0.8, ls="--")
    label(ax, 6.6, 1.2, "echo, delayed by τ = 2R/c,\nDoppler shifted 2v/λ", fontsize=8,
          va="top")
    # echo down to the combiner
    ax.plot([4.1, 4.1], [1.3, 0.2], color=NIR, lw=1.0, ls="--")
    # LO path
    ax.plot([2.6, 2.6], [1.4, 0.2], color=LO_COLOR, lw=1.4)
    label(ax, 2.35, 0.8, "LO", fontsize=8, color=LO_COLOR, ha="right")
    ax.plot([2.6, 3.2], [0.2, 0.2], color=LO_COLOR, lw=1.4)
    ax.plot([4.1, 3.6], [0.2, 0.2], color=NIR, lw=1.0, ls="--")
    _lidar_box(ax, 3.2, 0.2, 0.4, 0.4, "2×2", "#e8eef6")
    for dy in (0.35, 0.05):
        ax.plot([3.6, 4.6], [0.2 + (dy - 0.2), -0.5 + dy], color="0.4", lw=1.0)
    detector(ax, 4.6, 0.15, width=0.08)
    ax.add_patch(mpatches.Rectangle((4.6, -0.6), 0.08, 0.3, facecolor="0.35"))
    label(ax, 5.1, -0.3, "balanced\nphotodiodes", fontsize=8, ha="left")
    t = np.linspace(0, 1, 300)
    ax.plot(6.3 + 1.6*t, -0.25 + 0.25*np.sin(2*np.pi*9*t), color="0.25", lw=0.8)
    label(ax, 7.1, -0.75, "beat f_b = κτ ∓ 2v/λ → FFT", fontsize=8)
    _finish(ax, (-0.3, 9.1), (-1.0, 3.1), title)


def beam_scanner(ax, kind="galvo", title=None):
    """Sketch of a beam scanner (notebook 932, beam scanning).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"galvo", "polygon", "mems", "opa", "risley"}, optional
        "galvo": two galvanometer mirrors one behind the other. "polygon":
        a rotating polygon mirror, each facet sweeping the beam. "mems": a
        resonant MEMS mirror on torsion springs and its sinusoidal angle.
        "opa": an optical phased array, emitters with a phase gradient
        and the tilted wavefront. "risley": two rotating wedge prisms.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "galvo":
        ax.plot([0, 2.0], [0, 0], color=NIR, lw=1.4)
        mirror(ax, 2.2, 0.0, 0.8, np.pi/4)
        ax.plot([2.2, 2.2], [0.0, 1.6], color=NIR, lw=1.4)
        mirror(ax, 2.2, 1.8, 0.8, -np.pi/4 + 0.1)
        for a in np.radians([-12, 0, 12]):
            ax.plot([2.2, 2.2 + 4*np.cos(a)], [1.8, 1.8 + 4*np.sin(a)], color=NIR, lw=1.0,
                    alpha=0.8)
        ax.add_patch(mpatches.Arc((2.2, 0.0), 1.0, 1.0, theta1=20, theta2=70, color="0.3"))
        label(ax, 2.95, -0.2, "x mirror\n(axis ⊥ page)", fontsize=8)
        label(ax, 1.3, 2.2, "y mirror", fontsize=8)
        label(ax, 4.9, -0.75, "deflection = 2 × mechanical angle;\nthe x lever changes with y: bow",
              fontsize=8)
        _finish(ax, (-0.2, 6.8), (-1.2, 3.0), title)
    elif kind == "polygon":
        n = 6
        a = np.linspace(0, 2*np.pi, n + 1) + 0.25
        R = 1.0
        ax.add_patch(mpatches.Polygon(np.c_[R*np.cos(a), R*np.sin(a)], closed=True,
                                      facecolor="0.85", edgecolor="0.3", lw=1.2))
        ax.annotate("", xy=(0.45, 0.3), xytext=(0.45, -0.3),
                    arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=0.6",
                                    color="0.3"))
        ax.plot([4.0, 0.88], [0.3, 0.3], color=NIR, lw=1.4)
        for ang in np.radians([-50, -20, 10, 40]):
            ax.plot([0.88, 0.88 + 3.5*np.cos(ang)], [0.3, 0.3 + 3.5*np.sin(ang)], color=NIR,
                    lw=0.9, alpha=0.75)
        label(ax, 3.0, -1.6, "each facet sweeps 720°/N;\nfast, uniform speed, one axis",
              fontsize=8)
        _finish(ax, (-1.3, 4.6), (-2.3, 2.6), title)
    elif kind == "mems":
        ax.add_patch(mpatches.Rectangle((-1.6, -0.9), 3.2, 1.8, facecolor="0.9",
                                        edgecolor="0.4", lw=0.9))
        ax.add_patch(mpatches.Circle((0, 0), 0.55, facecolor="#cfd8e3", edgecolor="0.3", lw=1.2))
        for s in (-1, 1):
            zz = np.linspace(0.55, 1.6, 40)*s
            ax.plot(zz, 0.05*np.sin(np.linspace(0, 8*np.pi, 40)), color="0.3", lw=1.0)
        label(ax, 0, -1.2, "mirror on torsion springs, at resonance", fontsize=8)
        t = np.linspace(0, 1, 200)
        ax.plot(2.3 + 2.4*t, 0.6*np.sin(2*np.pi*2*t), color=NIR, lw=1.2)
        ax.plot([2.3, 4.7], [0, 0], color="0.6", lw=0.6)
        label(ax, 3.5, 1.0, "angle(t) = A sin(2π f t)", fontsize=8)
        label(ax, 3.5, -1.0, "slow at the edges:\nmore points there", fontsize=8)
        _finish(ax, (-1.8, 5.0), (-1.5, 1.4), title)
    elif kind == "opa":
        N = 9
        d = 0.4
        for j in range(N):
            z = j*d
            ax.add_patch(mpatches.Rectangle((z - 0.08, -0.15), 0.16, 0.15, facecolor="#cfd8e3",
                                            edgecolor="0.3", lw=0.8))
            ph = (0.25*j) % 1
            ax.add_patch(mpatches.Rectangle((z - 0.08, -0.55), 0.16, 0.3*ph + 0.02,
                                            facecolor="#e0a000", edgecolor="none"))
        label(ax, (N - 1)*d/2, -0.8, "phase shifters: φ_j = −2π j d sinθ₀/λ (mod 2π)",
              fontsize=8)
        th = np.radians(25)
        for m in range(4):
            r = 0.6 + 0.6*m
            zz = np.linspace(-0.2, (N - 1)*d + 0.2, 2)
            ax.plot(zz, r/np.cos(th) - (zz - (N - 1)*d/2)*np.tan(th) + 0.0, color="0.4", lw=0.8)
        arrow(ax, (N - 1)*d/2, 0.3, (N - 1)*d/2 + 2.8*np.sin(th), 0.3 + 2.8*np.cos(th),
              color=NIR, lw=1.4)
        label(ax, (N - 1)*d/2 - 2.0, 3.2, "tilted wavefront:\nbeam at θ₀", fontsize=8)
        label(ax, (N - 1)*d + 1.1, 0.0, "pitch d > λ/2:\ngrating lobes", fontsize=8)
        _finish(ax, (-1.6, (N - 1)*d + 2.2), (-1.1, 3.6), title)
    elif kind == "risley":
        w = 0.35
        for z0, flip in ((0.0, False), (1.4, True)):
            if not flip:
                pts = [[z0, -1], [z0, 1], [z0 + 0.3 + w, 1], [z0 + 0.3, -1]]
            else:
                pts = [[z0 + w, -1], [z0, 1], [z0 + 0.65, 1], [z0 + 0.65, -1]]
            ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE,
                                          lw=1.0))
            ax.add_patch(mpatches.Arc((z0 + 0.32, -1.25), 0.6, 0.25, theta1=200, theta2=340,
                                      color="0.3"))
        ax.plot([-1.2, 0.0], [0.0, 0.0], color=NIR, lw=1.4)
        ax.plot([0.0, 2.05, 4.2], [0.0, 0.16, 0.6], color=NIR, lw=1.4)
        label(ax, 0.9, -1.6, "two wedges rotating at ω₁ and ω₂", fontsize=8)
        label(ax, 3.4, 1.2, "deviations add as vectors:\n0 to 2(n−1)α", fontsize=8)
        _finish(ax, (-1.4, 4.6), (-1.9, 1.7), title)
    else:
        raise ValueError("kind must be 'galvo', 'polygon', 'mems', 'opa' or 'risley'")


def scan_lens_layout(ax, kind="ftheta", title=None):
    """Sketch of a scan lens behind a scanner (notebook 434, scan lenses).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"head", "ftheta", "telecentric", "two_mirrors"}, optional
        "head": a laser processing head, laser, beam expander, two galvo
        mirrors, the scan lens and the workpiece, with the bowed lines of
        the scan field. "ftheta": the scanner in front of an F-theta lens,
        beams at three angles focused to h = f*theta on a flat field, the
        chief rays oblique at the workpiece. "telecentric": the scanner in
        the front focal plane, the chief rays leave parallel to the axis,
        the last lens is as large as the field. "two_mirrors": the two
        mirrors unfolded along the axis, their pivots in front of and
        behind the focal plane, the beams of each tilted at the workpiece.
    title : str, optional
    """

    mpatches = _patches()
    cols = (IMAGING, NIR, EMISSION)

    def beams(lenses, z_pivot, angles, half_width, z_end, z_start, lw=1.0):
        for a, col in zip(angles, cols):
            for dy in (-half_width, 0.0, half_width):
                y0 = dy - (z_pivot - z_start)*a
                draw_ray(ax, lenses, z_start, y0, a, z_end, color=col, lw=lw if dy else lw*1.3,
                         alpha=0.9 if dy == 0 else 0.55, arrow=dy == 0)

    if kind == "head":
        laser(ax, 1.0, 4.0, length=1.4, height=0.4, text="laser")
        ax.plot([1.0, 3.3], [4.0, 4.0], color=NIR, lw=2.2, alpha=0.7)
        rotated_lens(ax, 1.5, 4.0, 0.18, rotate=0)
        rotated_lens(ax, 2.1, 4.0, 0.35, rotate=0)
        label(ax, 1.8, 4.65, "beam expander", fontsize=8)
        ax.add_patch(mpatches.Ellipse((2.75, 4.0), 0.16, 0.55, facecolor="0.4", edgecolor="0.2"))
        label(ax, 2.65, 3.3, "x mirror", fontsize=8)
        mirror(ax, 3.3, 4.0, 0.7, -np.pi/4)
        label(ax, 3.95, 4.45, "y mirror", fontsize=8)
        zl, yl, f, w = 3.3, 2.4, 2.4, 0.13
        ax.add_patch(mpatches.FancyBboxPatch((zl - 1.3, yl - 0.18), 2.6, 0.36,
                                             boxstyle="round,pad=0.02", facecolor=GLASS,
                                             edgecolor=EDGE, lw=1.0, zorder=3))
        label(ax, zl + 2.0, yl, "scan lens", fontsize=8)
        for a, col in zip((-0.3, 0.0, 0.3), cols):
            z_hit = zl + (4.0 - yl)*np.tan(a)
            focus = zl + f*a*1.05
            for dz in (-w, 0.0, w):
                ax.plot([3.3 + dz, z_hit + dz, focus], [4.0, yl, 0.0], color=col,
                        lw=1.3 if dz == 0 else 0.7, alpha=0.95 if dz == 0 else 0.6)
        ax.add_patch(mpatches.Rectangle((1.2, -0.25), 4.2, 0.25, facecolor="0.8",
                                        edgecolor="0.4", lw=0.8))
        label(ax, 3.3, -0.55, "workpiece (flat field)", fontsize=8)
        # inset: the scan field with bowed lines
        zc, yc, R = 7.6, 2.0, 1.5
        t = np.linspace(-1, 1, 41)
        for c in np.linspace(-1, 1, 5):
            ax.plot(zc + R*c*(1 + 0.09*t**2), yc + R*t, color=NIR, lw=0.9)
            ax.plot(zc + R*t, yc + R*c*(1 - 0.06*t**2), color=IMAGING, lw=0.9)
        ax.add_patch(mpatches.Rectangle((zc - R, yc - R), 2*R, 2*R, fill=False, ls=":",
                                        edgecolor="0.5", lw=0.8))
        label(ax, zc, yc + R + 0.45, "scan field seen from above", fontsize=8)
        label(ax, zc, yc - R - 0.55, "lines of constant mirror angle bow;\n"
              "a lookup table of angles corrects", fontsize=8)
        _finish(ax, (-1.0, 9.6), (-1.1, 5.0), title)
    elif kind == "ftheta":
        zl, f = 2.0, 4.0
        lenses = [(zl, f)]
        stop(ax, 0.0, 0.6, openings=((0.0, 0.3),), text="scanner\n(pupil)", text_y=-0.9)
        beams(lenses, 0.0, (-0.28, 0.0, 0.28), 0.22, zl + f, -1.0)
        lens(ax, zl, 1.25, text="F-theta lens", text_y=1.55)
        plane(ax, zl + f, 1.6, text="flat field", text_y=1.8)
        label(ax, zl + f + 1.0, f*0.28, "h = f·θ", fontsize=9)
        ax.add_patch(mpatches.Arc((0.0, 0.0), 1.4, 1.4, theta1=0, theta2=np.degrees(0.28),
                                  color="0.3"))
        label(ax, 0.9, 0.12, "θ", fontsize=9)
        label(ax, zl + f - 0.9, -1.45, "chief rays oblique\nat the workpiece", fontsize=8)
        _finish(ax, (-1.2, 7.6), (-2.0, 2.1), title)
    elif kind == "telecentric":
        zl, f = 3.0, 3.0
        lenses = [(zl, f)]
        stop(ax, 0.0, 0.6, openings=((0.0, 0.3),), text="scanner in the\nfront focal plane",
             text_y=-1.25)
        beams(lenses, 0.0, (-0.3, 0.0, 0.3), 0.2, zl + f, -1.0)
        lens(ax, zl, 1.3, text="telecentric lens", text_y=1.6)
        plane(ax, zl + f, 1.5, text="flat field", text_y=1.75)
        label(ax, zl + 1.6, -1.35, "chief rays ∥ axis:\nnormal incidence everywhere",
              fontsize=8)
        label(ax, zl + 0.95, 0.55, "lens ≥ field", fontsize=8)
        _finish(ax, (-1.2, 6.8), (-2.0, 2.1), title)
    elif kind == "two_mirrors":
        zl, f, d = 3.0, 3.0, 0.45
        lenses = [(zl, f)]
        plane(ax, 0.0, 1.0, text="front focal plane\n(pupil half way)", text_y=1.35)
        for zp, a, col, name in ((-d, 0.28, NIR, "x mirror"), (d, -0.28, IMAGING, "y mirror")):
            ax.plot(zp, 0.0, "o", color=col, ms=5, zorder=5)
            label(ax, zp, -0.4, name, fontsize=8, color=col)
            draw_ray(ax, lenses, -1.0, -(zp + 1.0)*a, a, zl + f + 0.6, color=col, lw=1.3)
            draw_ray(ax, lenses, -1.0, 0.0, 0.0, zl + f + 0.6, color="0.6", lw=0.8, arrow=False)
        lens(ax, zl, 1.3)
        plane(ax, zl + f, 1.3, text="workpiece", text_y=-1.55)
        label(ax, zl + f + 1.7, 0.0, "pivot a distance d\nfrom the focal plane:\n"
              "tilt ≈ h·d/f²", fontsize=8)
        _finish(ax, (-1.4, 8.2), (-1.9, 1.9), title)
    else:
        raise ValueError("kind must be 'head', 'ftheta', 'telecentric' or 'two_mirrors'")


def structured_light_layout(ax, kind="triangulation", title=None):
    """Sketch of a triangulation sensor
    (notebook 933, triangulation and structured light).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"triangulation", "fringe", "dots"}, optional
        "triangulation": a laser at the baseline b from a camera; a spot at
        two depths images to two positions on the sensor. "fringe": a
        projector casts sinusoidal fringes onto an object, which a camera
        at the baseline sees distorted. "dots": a VCSEL array, a
        collimator and a fan-out grating project a dot pattern; the camera
        sees the dots shifted by the disparity d against a reference plane.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "triangulation":
        ax.add_patch(mpatches.Rectangle((-0.5, -0.8), 0.12, 0.8, facecolor="0.35"))
        lens(ax, 0.8, 0.5)
        label(ax, -0.45, -0.9, "sensor", fontsize=8, va="top")
        label(ax, 0.8, -0.65, "camera lens", fontsize=8, va="top")
        _lidar_box(ax, 0.3, 3.0, 1.0, 0.45, "laser", "#fde2d6")
        z1, z2 = 6.0, 8.0
        th = np.radians(8)
        y = lambda z: 3.0 - (z - 0.8)*np.tan(th)
        ax.plot([1.3, z2 + 0.5], [3.0, y(z2 + 0.5)], color=NIR, lw=1.3)
        for z, c in ((z1, IMAGING), (z2, "#5aa469")):
            ax.plot([z, z], [y(z) - 0.7, y(z) + 0.7], color="0.4", lw=2.0)
            ax.plot(z, y(z), "o", color=NIR, ms=5)
            yi = -y(z)*1.3/(z - 0.8)
            ax.plot([z, 0.8, -0.38], [y(z), 0.0, yi], color=c, lw=0.9)
            ax.plot(-0.38, yi, "o", color=c, ms=4)
        ax.annotate("", xy=(0.3, 3.0), xytext=(0.3, 0.0),
                    arrowprops=dict(arrowstyle="<->", color="0.3"))
        label(ax, 0.15, 1.5, "b", fontsize=10, ha="right")
        label(ax, 2.4, 3.15, "θ", fontsize=10)
        label(ax, 4.6, -0.9, "dZ/dx = Z²/(f b): resolution falls with distance squared",
              fontsize=8)
        _finish(ax, (-1.0, 9.0), (-1.3, 3.6), title)
    elif kind == "fringe":
        _lidar_box(ax, 0.0, 2.6, 0.9, 0.5, "projector", "#fde2d6")
        ax.add_patch(mpatches.Rectangle((0.0, -0.25), 0.9, 0.5, facecolor="0.85",
                                        edgecolor="0.3", lw=0.9))
        label(ax, 0.45, 0.0, "camera", fontsize=8)
        yy = np.linspace(-0.2, 3.6, 400)
        zz = 6.0 - 1.0*np.exp(-(yy - 1.6)**2/0.5)
        ax.fill_betweenx(yy, zz, 7.0, color="#e8e2d8")
        ax.plot(zz, yy, color="0.35", lw=1.2)
        for k in range(9):
            y0 = 0.1 + 0.42*k
            ax.plot([0.9, 6.0], [2.6, y0 + 0.0], color="#e0a000", lw=0.6, alpha=0.8)
        ax.plot([0.9, 5.2], [0.0, 1.6], color=IMAGING, lw=1.2)
        ax.plot([0.9, 5.4], [2.6, 1.6], color=NIR, lw=1.2, ls="--")
        label(ax, 3.2, 3.4, "fringes I_k = a + b cos(2π u_p/p − δ_k)", fontsize=8)
        label(ax, 3.4, -0.6, "the camera reads the phase → projector column → plane of light",
              fontsize=8)
        _finish(ax, (-0.3, 7.2), (-0.9, 3.8), title)
    elif kind == "dots":
        for y in np.linspace(-0.35, 0.35, 6):
            ax.add_patch(mpatches.Rectangle((0.0, y - 0.03), 0.12, 0.06, facecolor=NIR))
        label(ax, 0.06, -0.7, "VCSEL\narray", fontsize=8, va="top")
        lens(ax, 1.0, 0.55)
        label(ax, 1.0, -0.7, "collimator", fontsize=8, va="top")
        ax.add_patch(mpatches.Rectangle((1.6, -0.55), 0.08, 1.1, facecolor="#cfe8cf",
                                        edgecolor="0.3", lw=0.8))
        label(ax, 1.65, -0.7, "fan-out\nDOE", fontsize=8, va="top")
        rng = np.random.default_rng(4)
        for a in np.radians(np.linspace(-25, 25, 7)):
            ax.plot([1.7, 6.0], [0.0, 4.3*np.tan(a)], color=NIR, lw=0.6, alpha=0.6)
        ax.plot([6.0, 6.0], [-2.3, 2.3], color="0.4", lw=1.6)
        ys = rng.uniform(-2.1, 2.1, 40)
        ax.plot(6.0 + 0*ys, ys, ".", color=NIR, ms=3)
        label(ax, 6.0, -2.55, "reference plane Z_ref", fontsize=8, va="top")
        ax.add_patch(mpatches.Rectangle((0.0, -2.0), 0.6, 0.5, facecolor="0.85", edgecolor="0.3",
                                        lw=0.9))
        label(ax, 0.3, -1.75, "IR cam", fontsize=7)
        ax.annotate("", xy=(0.3, -0.75), xytext=(0.3, -1.5),
                    arrowprops=dict(arrowstyle="<->", color="0.3"))
        label(ax, 0.45, -1.15, "b", fontsize=10, ha="left")
        ax.plot([0.6, 4.4], [-1.75, 0.4], color=IMAGING, lw=0.9)
        ax.add_patch(mpatches.Ellipse((4.4, 0.4), 0.6, 1.4, facecolor="#e8e2d8", edgecolor="0.4"))
        label(ax, 3.4, 2.4, "closer object: dots shift by\nd = f b (1/Z − 1/Z_ref)",
              fontsize=8)
        _finish(ax, (-0.4, 7.0), (-2.9, 2.9), title)
    else:
        raise ValueError("kind must be 'triangulation', 'fringe' or 'dots'")


def _beam_element(ax, z, y, angle, size, color, text=None, text_offset=(0.0, 0.0), fontsize=8,
                  rotating=False):
    """A thin plate across a beam running at `angle` (degrees) through (z, y)."""
    a = np.radians(angle + 90.0)
    dz, dy = 0.5*size*np.cos(a), 0.5*size*np.sin(a)
    ax.plot([z - dz, z + dz], [y - dy, y + dy], color=color, lw=4.0, solid_capstyle="butt",
            zorder=4)
    if rotating:
        ax.add_patch(_patches().Arc((z, y), 0.9*size, 0.9*size, angle=angle, theta1=200,
                                    theta2=340, color="0.3", lw=0.9, zorder=5))
    if text:
        label(ax, z + text_offset[0], y + text_offset[1], text, fontsize=fontsize)


def metrology_layout(ax, kind="csi", title=None):
    """Sketch of a surface or thin film metrology instrument (notebooks
    504, coherence scanning interferometry, 520, ellipsometry, 521,
    scatterometry, and 512, deflectometry).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"csi", "ellipsometer", "scatterometry", "deflectometry"}, optional
        "csi": a microscope with a Mirau objective, an LED and a camera,
        scanned along its axis over a surface with a step. "ellipsometer":
        a light source, polarizer, rotating compensator, the sample under
        an oblique angle, analyzer and spectrometer. "scatterometry": the
        cross section of a line grating with its CD, height and sidewall
        angle on a film, lit obliquely; only the zero order leaves.
        "deflectometry": a camera sees a fringe screen reflected in a
        specular surface; the normal bisects the line of sight and the ray
        to the screen.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "csi":
        # camera, tube lens, beam splitter, Mirau objective, sample (vertical axis = y)
        ax.add_patch(mpatches.Rectangle((-0.6, 5.2), 1.2, 0.35, facecolor="0.35"))
        label(ax, 0.9, 5.37, "camera", fontsize=8, ha="left")
        rotated_lens(ax, 0.0, 4.4, 0.7)
        label(ax, 0.9, 4.4, "tube lens", fontsize=8, ha="left")
        beam_splitter(ax, 0.0, 3.3, 0.9, orientation="\\")
        ax.add_patch(mpatches.Rectangle((-3.4, 3.1), 0.7, 0.4, facecolor="#fde9b8",
                                        edgecolor="0.3", lw=0.9))
        label(ax, -3.05, 3.75, "white LED", fontsize=8)
        rotated_lens(ax, -1.8, 3.3, 0.45, rotate=0)
        for dy in (-0.25, 0.25):
            ax.plot([-2.7, -1.8, dy], [3.3 + dy*0.6, 3.3 + dy, 3.3 + dy], color=ILLUMINATION,
                    lw=0.9)
            ax.plot([dy, dy], [3.3 + dy, 2.25], color=ILLUMINATION, lw=0.9)
            ax.plot([dy, dy], [3.3 - dy, 4.4], color=IMAGING, lw=0.9, alpha=0.8)
            ax.plot([dy, 0.0], [4.4, 5.2], color=IMAGING, lw=0.9, alpha=0.8)
        # Mirau objective body
        ax.add_patch(mpatches.FancyBboxPatch((-1.0, 1.0), 2.0, 1.6, boxstyle="round,pad=0.05",
                                             facecolor="0.93", edgecolor="0.4", lw=0.9))
        rotated_lens(ax, 0.0, 2.25, 0.85)
        ax.plot([-0.08, 0.08], [1.75, 1.75], color="0.15", lw=4)  # reference spot
        ax.plot([-0.9, 0.9], [1.12, 1.12], color="#9fc5e0", lw=2.0)  # Mirau beam splitter
        label(ax, -1.15, 1.75, "reference\nmirror", fontsize=7, ha="right")
        label(ax, -1.15, 1.12, "beam splitter\nplate", fontsize=7, ha="right")
        label(ax, 1.15, 2.25, "Mirau\nobjective", fontsize=8, ha="left")
        for x0 in (-0.25, 0.25):
            ax.plot([x0, 0.0], [2.25, 0.45], color=ILLUMINATION, lw=0.8)
            ax.plot([x0*0.38, 0.0], [1.12, 1.75], color=REFERENCE, lw=0.8, ls="--")
        ax.annotate("", xy=(1.6, 1.4), xytext=(1.6, 0.6),
                    arrowprops=dict(arrowstyle="<->", color="0.3"))
        label(ax, 1.75, 1.0, "piezo scan z", fontsize=8, ha="left")
        # sample with a step
        xs = np.array([-2.5, 0.1, 0.1, 2.5])
        ys = np.array([0.25, 0.25, 0.45, 0.45])
        ax.fill_between(xs, ys, -0.3, step=None, color="#e8e2d8")
        ax.plot(xs, ys, color="0.35", lw=1.2)
        label(ax, -1.6, -0.05, "surface h(x, y)", fontsize=8)
        # correlogram inset
        zz = np.linspace(-1.2, 1.2, 300)
        sig = 0.35*np.exp(-zz**2/0.12)*np.cos(2*np.pi*zz/0.22)
        ax.plot(3.0 + 0.0*zz + sig, 2.8 + zz, color=IMAGING, lw=0.8)
        label(ax, 3.0, 4.25, "correlogram\nof one pixel", fontsize=8)
        label(ax, 3.55, 2.8, "← peak at z = h", fontsize=7, ha="left")
        _finish(ax, (-4.2, 5.2), (-0.5, 5.8), title)
    elif kind == "ellipsometer":
        th = np.radians(65.0)
        L = 4.0
        src = (-L*np.sin(th), L*np.cos(th))
        det = (L*np.sin(th), L*np.cos(th))
        ax.fill_between([-3.8, 3.8], [0, 0], [-0.5, -0.5], color="#d9d0e8")
        ax.plot([-3.8, 3.8], [0, 0], color="0.3", lw=1.2)
        ax.add_patch(mpatches.Rectangle((-3.8, 0.0), 7.6, 0.08, facecolor="#9fc5e0", lw=0))
        label(ax, 2.6, -0.28, "substrate", fontsize=8)
        label(ax, -2.6, 0.22, "film", fontsize=8)
        ax.plot([src[0], 0, det[0]], [src[1], 0, det[1]], color=LASER, lw=1.4)
        ax.plot([0, 0], [0, 1.5], color="0.5", lw=0.8, ls=":")
        ax.add_patch(mpatches.Arc((0, 0), 1.6, 1.6, theta1=90, theta2=90 + 65, color="0.3", lw=0.8))
        label(ax, -0.35, 1.0, "φ", fontsize=10)
        ang = 90 + 65
        f = lambda s: (src[0]*s, src[1]*s)
        g = lambda s: (det[0]*s, det[1]*s)
        _lidar_box(ax, src[0] - 0.55, src[1], 1.1, 0.5, "source", "#fde9b8")
        _beam_element(ax, *f(0.78), -65, 0.6, "#8c6d1f", "P", (-0.35, 0.15))
        _beam_element(ax, *f(0.58), -65, 0.6, "#5aa469", "C", (-0.35, 0.1), rotating=True)
        _beam_element(ax, *g(0.62), 65, 0.6, "#8c6d1f", "A", (0.35, 0.1))
        _lidar_box(ax, det[0] - 0.7, det[1], 1.4, 0.5, "spectrometer", "0.88")
        label(ax, 0.0, 4.3, "ρ = r_p/r_s = tan Ψ exp(iΔ)", fontsize=9)
        label(ax, 0.0, 3.75, "rotating compensator: I(t) = a₀ + Σ a₂ₙcos 2nωt + b₂ₙsin 2nωt → N, C, S",
              fontsize=7)
        _finish(ax, (-5.6, 5.6), (-0.6, 4.6), title)
    elif kind == "scatterometry":
        P = 1.8
        ax.add_patch(mpatches.Rectangle((-4.5, -1.2), 9.0, 0.7, facecolor="#d9d0e8", lw=0))
        ax.add_patch(mpatches.Rectangle((-4.5, -0.5), 9.0, 0.5, facecolor="#9fc5e0", lw=0))
        label(ax, 3.9, -0.9, "Si", fontsize=8)
        label(ax, 3.9, -0.25, "film", fontsize=8)
        for c in np.arange(-2, 3)*P:
            xs = np.array([c - 0.55, c - 0.4, c + 0.4, c + 0.55])
            ax.add_patch(mpatches.Polygon(np.c_[xs, [0, 1.3, 1.3, 0]], closed=True,
                                          facecolor="#f4c99a", edgecolor="0.35", lw=0.9))
        ax.annotate("", xy=(-0.55, -0.12), xytext=(0.55, -0.12),
                    arrowprops=dict(arrowstyle="<->", color="0.2", lw=0.8))
        label(ax, 0.0, 0.25, "CD", fontsize=8)
        ax.annotate("", xy=(0.75, 0.0), xytext=(0.75, 1.3),
                    arrowprops=dict(arrowstyle="<->", color="0.2", lw=0.8))
        label(ax, 0.95, 0.65, "h", fontsize=8, ha="left")
        ax.add_patch(mpatches.Arc((-1.8 + 0.55, 0.0), 0.7, 0.7, theta1=97, theta2=180,
                                  color="0.2", lw=0.8))
        label(ax, -1.75, 0.5, "SWA", fontsize=7, ha="right")
        ax.annotate("", xy=(1.8, 1.55), xytext=(3.6, 1.55),
                    arrowprops=dict(arrowstyle="<->", color="0.2", lw=0.8))
        label(ax, 2.7, 1.75, "pitch", fontsize=8)
        th = np.radians(60)
        ax.annotate("", xy=(0.0, 1.35), xytext=(-3.0*np.sin(th), 1.35 + 3.0*np.cos(th)),
                    arrowprops=dict(arrowstyle="-|>", color=LASER, lw=1.3))
        ax.annotate("", xy=(3.0*np.sin(th), 1.35 + 3.0*np.cos(th)), xytext=(0.0, 1.35),
                    arrowprops=dict(arrowstyle="-|>", color=LASER, lw=1.3))
        for a in (-35, 20):
            ax.annotate("", xy=(0.8*np.sin(np.radians(a)), 1.35 + 0.35), xytext=(0.0, 1.35),
                        arrowprops=dict(arrowstyle="-|>", color="0.55", lw=0.8, ls="--"))
        label(ax, -2.9, 3.2, "polarized white light", fontsize=8)
        label(ax, 2.9, 3.2, "zero order: Ψ(λ), Δ(λ)", fontsize=8)
        label(ax, 0.0, 2.15, "higher orders evanescent (pitch < λ/2)", fontsize=7, color="0.45")
        _finish(ax, (-4.6, 4.6), (-1.3, 3.5), title)
    elif kind == "deflectometry":
        # mirror surface at the bottom, camera upper left, screen upper right
        xs = np.linspace(-2.5, 2.5, 200)
        ys = 0.04*xs**2 + 0.03*np.sin(6*xs)
        ax.fill_between(xs, ys, -0.6, color="#cfd8e0")
        ax.plot(xs, ys, color="0.25", lw=1.6)
        label(ax, 2.1, -0.35, "specular surface", fontsize=8)
        C = np.array([-2.6, 4.0])
        ax.add_patch(mpatches.Rectangle((C[0] - 0.7, C[1] - 0.22), 0.7, 0.45, facecolor="0.35",
                                        transform=_rotation_about(ax, C, -55)))
        label(ax, C[0] - 0.9, C[1] + 0.45, "camera", fontsize=8, ha="right")
        # screen with fringes, tilted
        s0, s1 = np.array([1.6, 4.6]), np.array([4.0, 3.2])
        n_str = 14
        for i in range(n_str):
            a, b = s0 + (s1 - s0)*i/n_str, s0 + (s1 - s0)*(i + 1)/n_str
            g = 0.5 + 0.45*np.cos(2*np.pi*i/4.0)
            ax.plot([a[0], b[0]], [a[1], b[1]], color=str(round(1 - 0.85*g, 2)), lw=6,
                    solid_capstyle="butt")
        label(ax, 3.4, 4.5, "screen: phase-shifted\nfringes in u and v", fontsize=8,
              ha="left")
        P = np.array([0.2, 0.04*0.2**2 + 0.03*np.sin(1.2)])
        S = s0 + 0.55*(s1 - s0)
        ax.plot([C[0], P[0]], [C[1], P[1]], color=IMAGING, lw=1.2)
        ax.plot([P[0], S[0]], [P[1], S[1]], color=ILLUMINATION, lw=1.2)
        c = (C - P)/np.linalg.norm(C - P)
        s = (S - P)/np.linalg.norm(S - P)
        n = (c + s)/np.linalg.norm(c + s)
        ax.annotate("", xy=P + 1.6*n, xytext=P, arrowprops=dict(arrowstyle="-|>", color="0.2"))
        label(ax, P[0] + 1.7*n[0] + 0.15, P[1] + 1.7*n[1], "n", fontsize=10, ha="left")
        ax.plot(*P, "o", color="0.15", ms=4)
        label(ax, P[0] - 0.1, P[1] - 0.3, "P", fontsize=9)
        ax.plot(*S, "o", color="0.15", ms=4)
        label(ax, S[0] - 0.05, S[1] - 0.35, "S", fontsize=9)
        label(ax, C[0] + 0.55, C[1] - 0.35, "C", fontsize=9)
        label(ax, 0.2, 5.4, "n ∝ (C − P)/|C − P| + (S − P)/|S − P|", fontsize=8)
        label(ax, -3.5, 0.9, "P anywhere on the line of sight:\nheight-slope ambiguity",
              fontsize=7, color="0.4", ha="left")
        _finish(ax, (-3.6, 5.6), (-0.7, 5.8), title)
    else:
        raise ValueError("kind must be 'csi', 'ellipsometer', 'scatterometry' or 'deflectometry'")


def _rotation_about(ax, center, angle):
    """Transform that rotates by `angle` degrees about `center` (data
    coordinates), for patches."""
    import matplotlib.transforms as mtransforms
    return mtransforms.Affine2D().rotate_deg_around(center[0], center[1], angle) + ax.transData


CRYSTAL = "#d8ecf3"
CRYSTAL_EDGE = "#4a6f8a"
LC_ROD = "#8e5ba8"


def _pol_icon(ax, z, y, state, r=0.28, color="0.15", lw=1.2):
    """Polarization seen looking towards the source: a circle with a double
    line at `state` degrees from the horizontal (x), "dot" for none and
    "circ" for circular, "x" for blocked."""
    mpatches = _patches()
    ax.add_patch(mpatches.Circle((z, y), r, facecolor="white", edgecolor="0.55", lw=0.7, zorder=6))
    if state == "dot":
        return
    if state == "circ":
        ax.add_patch(mpatches.Arc((z, y), 1.2*r, 1.2*r, theta1=30, theta2=330, color=color, lw=lw,
                                  zorder=7))
        return
    if state == "x":
        for s in (1, -1):
            ax.plot([z - 0.6*r, z + 0.6*r], [y - 0.6*s*r, y + 0.6*s*r], color="#c0392b", lw=lw, zorder=7)
        return
    if state == "unpol":
        for a in (0, 60, 120):
            ar = np.radians(a)
            ax.plot([z - 0.8*r*np.cos(ar), z + 0.8*r*np.cos(ar)], [y - 0.8*r*np.sin(ar), y + 0.8*r*np.sin(ar)],
                    color=color, lw=0.9, zorder=7)
        return
    a = np.radians(state)
    ax.annotate("", xy=(z + 0.85*r*np.cos(a), y + 0.85*r*np.sin(a)),
                xytext=(z - 0.85*r*np.cos(a), y - 0.85*r*np.sin(a)),
                arrowprops=dict(arrowstyle="<->", color=color, lw=lw, shrinkA=0, shrinkB=0), zorder=7)


def _block(ax, poly, color=CRYSTAL, edge=CRYSTAL_EDGE, lw=1.0, alpha=1.0, zorder=2):
    ax.add_patch(_patches().Polygon(np.asarray(poly), closed=True, facecolor=color, edgecolor=edge,
                                    lw=lw, alpha=alpha, zorder=zorder))


def _ray(ax, pts, color=LASER, lw=1.4, arrow_at=None, ls="-", zorder=5):
    pts = np.asarray(pts, dtype=float)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, ls=ls, zorder=zorder)
    if arrow_at is not None:
        i = arrow_at
        p, q = pts[i], pts[i + 1]
        m = p + 0.55*(q - p)
        ax.annotate("", xy=m + 0.01*(q - p), xytext=m - 0.01*(q - p),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=12), zorder=zorder)


def crystal_optics_layout(ax, kind="calcite", title=None):
    """Sketch of crystal optics and polarization devices (notebook 211,
    crystal optics).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"calcite", "glan_taylor", "wollaston", "isolator"}, optional
        "calcite": double refraction in a calcite plate cut at 45° to the
        optic axis; the ordinary ray passes straight, the extraordinary one
        walks off in the plane of the axis and leaves parallel, displaced.
        "glan_taylor": two calcite prisms with an air gap; the ordinary ray
        is totally reflected at the gap, the extraordinary passes.
        "wollaston": two cemented calcite wedges with crossed axes split
        the beam symmetrically. "isolator": polarizer, 45° Faraday rotator
        in a magnet and analyzer at 45°; the light coming back ends at 90°
        and is blocked. The circles show the polarization looking towards
        the source, with the plane of the drawing vertical.
    title : str, optional
    """

    if kind == "calcite":
        _block(ax, [(0, -1.4), (3.0, -1.4), (3.0, 1.4), (0, 1.4)])
        # optic axis direction (in the plane, 45 degrees)
        for c in np.linspace(0.2, 2.0, 4):
            ax.plot([c, c + 0.8], [-1.3, -0.5], color=CRYSTAL_EDGE, lw=0.7, ls=":", zorder=3)
        label(ax, 2.4, -1.05, "optic axis", fontsize=8, color=CRYSTAL_EDGE)
        rho = np.radians(6.2)*2.5
        _ray(ax, [(-2.6, 0.7), (0, 0.7)], arrow_at=0)
        _ray(ax, [(0, 0.7), (3.0, 0.7), (5.4, 0.7)], color="#2a7ab9", arrow_at=1)
        ye = 0.7 - 3.0*np.tan(rho)
        _ray(ax, [(0, 0.7), (3.0, ye), (5.4, ye)], color="#d6604d", arrow_at=1)
        _pol_icon(ax, -1.6, 0.7, "unpol")
        _pol_icon(ax, 4.6, 0.7, 0)
        _pol_icon(ax, 4.6, ye, 90)
        label(ax, 5.6, 0.7, "o: E ⊥ axis, n_o", fontsize=8, ha="left")
        label(ax, 5.6, ye, "e: E in the plane\nof the axis", fontsize=8, ha="left")
        ax.add_patch(_patches().Arc((0, 0.7), 2.4, 2.4, theta1=-np.degrees(rho), theta2=0, color="0.3", lw=0.8))
        label(ax, 1.5, 0.48, "walk-off ρ", fontsize=8, ha="left")
        label(ax, 1.5, 1.65, "calcite", fontsize=9)
        label(ax, -1.6, 1.25, "unpolarized", fontsize=8)
        _finish(ax, (-2.8, 8.0), (-1.7, 2.0), title)
    elif kind == "glan_taylor":
        w, h = 2.0, 1.4
        a = np.degrees(np.arctan(w/(2*h)))
        _block(ax, [(0, -h), (w - 0.06, -h), (0.0, h)])
        _block(ax, [(w, -h), (w, h), (0.06, h)])
        label(ax, 0.5, 1.75, "calcite", fontsize=8)
        label(ax, 1.55, 1.75, "calcite", fontsize=8)
        label(ax, 1.75, 0.95, "air\ngap", fontsize=7)
        _ray(ax, [(-2.4, 0.0), (1.0, 0.0)], arrow_at=0)
        _ray(ax, [(1.0, 0.0), (4.4, 0.0)], color="#d6604d", arrow_at=0)
        # o: total internal reflection at the gap, out through the side
        gap_dir = np.array([-w, 2*h])/np.hypot(w, 2*h)
        nrm = np.array([2*h, w])/np.hypot(w, 2*h)
        d = np.array([1.0, 0.0])
        r = d - 2*(d @ nrm)*nrm
        p_end = np.array([1.0, 0.0]) + r*(-h - 0.0)/r[1] if r[1] < 0 else np.array([1.0, 0.0]) + r*1.6
        _ray(ax, [(1.0, 0.0), tuple(p_end), tuple(p_end + r*0.8)], color="#2a7ab9", arrow_at=0)
        _pol_icon(ax, -1.4, 0.0, "unpol")
        _pol_icon(ax, 3.5, 0.0, 90)
        label(ax, 3.5, 0.55, "e (p at the gap)", fontsize=8)
        label(ax, p_end[0] + r[0]*0.8 + 0.1, p_end[1] + r[1]*0.8 - 0.2, "o: total internal\nreflection", fontsize=8,
              ha="left")
        for c in (0.3, 1.7):
            ax.annotate("", xy=(c, -0.7), xytext=(c, -1.3),
                        arrowprops=dict(arrowstyle="<->", color=CRYSTAL_EDGE, lw=0.9))
        label(ax, -0.5, -1.0, "optic axes", fontsize=8, color=CRYSTAL_EDGE)
        _finish(ax, (-2.6, 5.4), (-2.4, 2.1), title)
        del a, gap_dir
    elif kind == "wollaston":
        w, h = 2.4, 1.4
        _block(ax, [(0, -h), (w, -h), (0, h)])
        _block(ax, [(w, -h), (w, h), (0, h)], color="#e4f0e0")
        ax.annotate("", xy=(0.6, -0.9), xytext=(0.6, -0.3), arrowprops=dict(arrowstyle="<->", color=CRYSTAL_EDGE))
        ax.plot([1.9], [0.8], "o", color=CRYSTAL_EDGE, ms=4)
        label(ax, 0.6, -1.15, "axis", fontsize=8, color=CRYSTAL_EDGE)
        label(ax, 1.9, 1.05, "axis ⊥ page", fontsize=8, color=CRYSTAL_EDGE)
        _ray(ax, [(-2.2, 0.0), (1.2, 0.0)], arrow_at=0)
        s = np.radians(12.0)
        _ray(ax, [(1.2, 0.0), (w, 0.35), (5.0, 0.35 + (5.0 - w)*np.tan(s))], color="#2a7ab9", arrow_at=1)
        _ray(ax, [(1.2, 0.0), (w, -0.35), (5.0, -0.35 - (5.0 - w)*np.tan(s))], color="#d6604d", arrow_at=1)
        _pol_icon(ax, -1.3, 0.0, "unpol")
        _pol_icon(ax, 4.6, 0.35 + 2.2*np.tan(s) + 0.45, 0)
        _pol_icon(ax, 4.6, -0.35 - 2.2*np.tan(s) - 0.45, 90)
        label(ax, 2.6, -1.65, "split ≈ 2 (n_o − n_e) tan(wedge)", fontsize=8, ha="left")
        _finish(ax, (-2.4, 5.6), (-2.0, 1.9), title)
    elif kind == "isolator":
        mpatches = _patches()
        _ray(ax, [(-1.0, 0.45), (8.4, 0.45)], arrow_at=0)
        _ray(ax, [(8.4, -0.45), (0.9, -0.45)], color="#2a7ab9", arrow_at=0, ls="--")
        for z, txt in ((0.9, "polarizer 0°"), (6.6, "polarizer 45°")):
            _beam_element(ax, z, 0.0, 0.0, 2.0, "#8c6d1f", txt, (0.0, -1.95))
        # Faraday rotator: rod in a ring magnet
        ax.add_patch(mpatches.Rectangle((2.6, -1.25), 2.6, 0.35, facecolor="0.55", edgecolor="0.3"))
        ax.add_patch(mpatches.Rectangle((2.6, 0.9), 2.6, 0.35, facecolor="0.55", edgecolor="0.3"))
        ax.add_patch(mpatches.Rectangle((2.8, -0.8), 2.2, 1.6, facecolor="#e8f0d8", edgecolor="#5a7a3a", zorder=2))
        label(ax, 3.9, 1.5, "ring magnet, B →", fontsize=8)
        label(ax, 3.9, -1.95, "TGG rod, 45°", fontsize=8)
        _pol_icon(ax, 0.0, 1.25, "unpol", r=0.25)
        _pol_icon(ax, 1.9, 1.25, 0, r=0.25)
        _pol_icon(ax, 5.9, 1.25, 45, r=0.25)
        _pol_icon(ax, 7.6, 1.25, 45, r=0.25)
        label(ax, 8.6, 0.45, "forward: passes", fontsize=8, ha="left")
        _pol_icon(ax, 7.6, -1.25, 45, r=0.25)
        _pol_icon(ax, 5.9, -1.25, 45, r=0.25)
        _pol_icon(ax, 1.9, -1.25, 90, r=0.25)
        _pol_icon(ax, 0.3, -1.25, "x", r=0.25)
        label(ax, 8.6, -0.45, "backward: 45° + 45° = 90°,\nblocked", fontsize=8, ha="left")
        _finish(ax, (-1.2, 11.4), (-2.3, 2.0), title)
    else:
        raise ValueError("kind must be 'calcite', 'glan_taylor', 'wollaston' or 'isolator'")


def modulator_layout(ax, kind="pockels", title=None):
    """Sketch of an electro-optic, liquid crystal or acousto-optic light
    modulator (notebooks 212, electro-optic modulators, 213, liquid
    crystals, and 214, acousto-optics).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"pockels", "mzm", "lc_cell", "tn_cell", "aom", "aotf"}, optional
        "pockels": a longitudinal KDP Pockels cell with ring electrodes
        between crossed polarizers. "mzm": top view of a LiNbO3
        Mach-Zehnder modulator with Y branches and a travelling-wave
        electrode. "lc_cell": side view of a nematic cell, the director
        planar at 0 V and tilted up above the threshold. "tn_cell": a
        twisted nematic cell between crossed polarizers, the director
        turning by 90° and guiding the polarization. "aom": an acousto-optic
        modulator, transducer, sound wave, the Bragg angle and the orders 0
        and +1. "aotf": a TeO2 tunable filter: the matched wavelength is
        diffracted into the other polarization and separated by angle.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "pockels":
        _ray(ax, [(-1.4, 0.0), (8.0, 0.0)], arrow_at=0)
        _beam_element(ax, 0.6, 0.0, 0.0, 2.0, "#8c6d1f", "polarizer x", (0.0, -1.4))
        _beam_element(ax, 6.4, 0.0, 0.0, 2.0, "#8c6d1f", "analyzer y", (0.0, -1.4))
        _block(ax, [(2.0, -0.8), (5.0, -0.8), (5.0, 0.8), (2.0, 0.8)])
        for z in (2.15, 4.85):
            ax.add_patch(mpatches.Rectangle((z - 0.08, -0.95), 0.16, 1.9, facecolor="#c9a227", edgecolor="0.3", zorder=4))
        ax.plot([2.15, 2.15, 4.85, 4.85], [0.95, 1.6, 1.6, 0.95], color="0.3", lw=0.9)
        ax.add_patch(mpatches.Circle((3.5, 1.6), 0.22, facecolor="white", edgecolor="0.3", zorder=5))
        label(ax, 3.5, 1.6, "V", fontsize=8, zorder=6)
        label(ax, 3.5, -1.2, "KDP, optic axis and field along the beam", fontsize=8)
        label(ax, 3.5, 0.45, "ring electrodes", fontsize=7, color="0.4")
        _pol_icon(ax, 1.3, 1.15, 0, r=0.25)
        _pol_icon(ax, 5.7, 1.15, "circ", r=0.25)
        label(ax, 5.7, 1.65, "V = V_π/2", fontsize=7)
        _pol_icon(ax, 7.3, 1.15, 90, r=0.25)
        label(ax, 7.3, 1.65, "V = V_π", fontsize=7)
        _finish(ax, (-1.6, 8.4), (-1.9, 2.1), title)
    elif kind == "mzm":
        z = np.linspace(0, 10, 400)
        def arm(sign):
            y = np.where(z < 2, sign*0.6*(1 - np.cos(np.pi*z/2))/2, sign*0.6)
            return np.where(z > 8, sign*0.6*(1 - np.cos(np.pi*(10 - z)/2))/2, y)
        ax.add_patch(mpatches.Rectangle((-1.5, -1.9), 13.0, 3.8, facecolor="#f3efe2", edgecolor="0.6", zorder=1))
        for s in (1, -1):
            ax.plot(z, arm(s), color=LASER, lw=2.2, zorder=4)
        ax.plot([-1.5, 0], [0, 0], color=LASER, lw=2.2)
        ax.plot([10, 11.5], [0, 0], color=LASER, lw=2.2)
        ax.add_patch(mpatches.Rectangle((2.4, -0.25), 5.2, 0.5, facecolor="#e2b84a", edgecolor="0.35", zorder=3))
        ax.add_patch(mpatches.Rectangle((2.4, 0.95), 5.2, 0.6, facecolor="#d9c48a", edgecolor="0.35", zorder=3))
        ax.add_patch(mpatches.Rectangle((2.4, -1.55), 5.2, 0.6, facecolor="#d9c48a", edgecolor="0.35", zorder=3))
        label(ax, 5.0, 1.25, "ground", fontsize=7)
        label(ax, 5.0, -1.25, "ground", fontsize=7)
        label(ax, 5.0, 0.0, "signal V(t)", fontsize=7)
        ax.annotate("", xy=(7.6, 2.2), xytext=(2.4, 2.2), arrowprops=dict(arrowstyle="-|>", color="0.3"))
        label(ax, 5.0, 2.5, "RF wave travels with the light (n_m ≠ n_g)", fontsize=8)
        label(ax, 9.1, 1.0, "bias", fontsize=7)
        ax.add_patch(mpatches.Rectangle((8.4, 0.75), 0.6, 0.25, facecolor="0.7", edgecolor="0.35", zorder=3))
        label(ax, 1.0, -0.65, "Y branch", fontsize=7)
        label(ax, 9.0, -0.65, "Y branch", fontsize=7)
        label(ax, -0.8, 0.35, "laser in", fontsize=8)
        label(ax, 10.8, 0.35, "out", fontsize=8)
        label(ax, 5.0, -2.25, "LiNbO₃ (x-cut, push-pull: arms see ±E along z)", fontsize=8)
        _finish(ax, (-1.8, 11.8), (-2.6, 2.8), title)
    elif kind == "lc_cell":
        for x0, V, tilt in ((0.0, "0 V: planar", lambda s: np.radians(3) + 0*s),
                            (5.0, "V > V_th: tilted", lambda s: np.radians(3) + np.radians(80)*np.sin(np.pi*s))):
            ax.add_patch(mpatches.Rectangle((x0, 1.5), 4.0, 0.35, facecolor=GLASS, edgecolor=EDGE))
            ax.add_patch(mpatches.Rectangle((x0, -1.85), 4.0, 0.35, facecolor=GLASS, edgecolor=EDGE))
            ax.plot([x0, x0 + 4.0], [1.5, 1.5], color="#c9a227", lw=2)
            ax.plot([x0, x0 + 4.0], [-1.5, -1.5], color="#c9a227", lw=2)
            for s in np.linspace(0.08, 0.92, 7):
                y = -1.5 + 3.0*s
                th = tilt(s)
                for xc in np.linspace(x0 + 0.5, x0 + 3.5, 5):
                    dx, dy = 0.28*np.cos(th), 0.28*np.sin(th)
                    ax.add_patch(mpatches.Ellipse((xc, y), 0.55, 0.14, angle=np.degrees(th), facecolor=LC_ROD,
                                                  edgecolor="none", alpha=0.8))
                    del dx, dy
            label(ax, x0 + 2.0, 2.2, V, fontsize=9)
        label(ax, 9.3, 1.5, "ITO + rubbed\npolyimide", fontsize=7, ha="left")
        label(ax, 9.3, 0.0, "nematic\n(E7, d ≈ 5 µm)", fontsize=7, ha="left")
        _finish(ax, (-0.3, 11.2), (-2.1, 2.5), title)
    elif kind == "tn_cell":
        _ray(ax, [(-1.0, 0.0), (9.0, 0.0)], arrow_at=0)
        _beam_element(ax, 0.6, 0.0, 0.0, 2.2, "#8c6d1f", "polarizer x", (0.0, -1.5))
        _beam_element(ax, 7.6, 0.0, 0.0, 2.2, "#8c6d1f", "analyzer y", (0.0, -1.5))
        ax.add_patch(mpatches.Rectangle((1.8, -1.1), 0.25, 2.2, facecolor=GLASS, edgecolor=EDGE))
        ax.add_patch(mpatches.Rectangle((6.15, -1.1), 0.25, 2.2, facecolor=GLASS, edgecolor=EDGE))
        for i, s in enumerate(np.linspace(0, 1, 8)):
            z = 2.35 + 3.5*s
            phi = np.pi/2*s
            # projection of a rod twisting from x (in the page, vertical here) to y (out of the page)
            L = 0.9*np.cos(phi) + 0.12
            ax.add_patch(mpatches.Ellipse((z, 0.0), 0.16, L*2, facecolor=LC_ROD, edgecolor="none", alpha=0.85,
                                          zorder=4))
        label(ax, 4.1, 1.45, "director twists by 90°", fontsize=8)
        _pol_icon(ax, 1.25, 1.55, 90, r=0.25)
        _pol_icon(ax, 7.0, 1.55, 0, r=0.25)
        label(ax, 4.1, -2.0, "0 V: polarization guided (u ≫ 1), bright;  V ≫ V_th: rods stand up, dark",
              fontsize=8)
        _finish(ax, (-1.2, 9.4), (-2.3, 2.0), title)
    elif kind in ("aom", "aotf"):
        _block(ax, [(0, -1.6), (5.0, -1.6), (5.0, 1.6), (0, 1.6)],
               color="#e9f2e5" if kind == "aom" else "#f2e8f4")
        ax.add_patch(mpatches.Rectangle((0.0, -2.0), 5.0, 0.4, facecolor="#c9a227", edgecolor="0.3"))
        ax.add_patch(mpatches.Rectangle((0.0, 1.6), 5.0, 0.3, facecolor="0.3", edgecolor="0.3"))
        label(ax, 2.5, -2.35, "piezo transducer, RF at f", fontsize=8)
        label(ax, 2.5, 2.15, "absorber", fontsize=8)
        for y in np.arange(-1.4, 1.5, 0.35):
            ax.plot([0.1, 4.9], [y, y], color="0.6", lw=0.7, ls="--", zorder=3)
        ax.annotate("", xy=(5.4, 1.0), xytext=(5.4, -1.0), arrowprops=dict(arrowstyle="-|>", color="0.35"))
        label(ax, 5.55, 0.0, "sound, v", fontsize=8, ha="left")
        th = np.radians(7.0)
        z0, z1 = -2.6, 2.5
        y_in = -(z1 - z0)*np.tan(th)
        _ray(ax, [(z0, y_in), (z1, 0.0)], arrow_at=0, color="0.25" if kind == "aotf" else LASER)
        if kind == "aom":
            _ray(ax, [(z1, 0.0), (8.0, (8.0 - z1)*np.tan(th))], color=LASER, arrow_at=0)
            _ray(ax, [(z1, 0.0), (8.0, (8.0 - z1)*np.tan(3*th))], color="#2a7ab9", arrow_at=0)
            label(ax, 8.2, (8.0 - z1)*np.tan(th), "0 (ν)", fontsize=8, ha="left")
            label(ax, 8.2, (8.0 - z1)*np.tan(3*th), "+1 (ν + f), 2θ_B", fontsize=8, ha="left")
            label(ax, -1.2, y_in - 0.35, "θ_B = λf/(2nv)", fontsize=8)
            _finish(ax, (-2.9, 11.0), (-2.6, 2.6), title)
        else:
            _beam_element(ax, -1.6, -(z1 + 1.6)*np.tan(th), th*180/np.pi, 1.2, "#8c6d1f", "polarizer", (0.0, -0.9))
            _ray(ax, [(z1, 0.0), (8.5, (8.5 - z1)*np.tan(th))], color="0.25", arrow_at=0)
            _ray(ax, [(z1, 0.0), (8.5, (8.5 - z1)*np.tan(4*th))], color="#d6604d", arrow_at=0)
            _beam_element(ax, 7.4, (7.4 - z1)*np.tan(4*th), 4*th*180/np.pi, 1.0, "#8c6d1f", "analyzer", (0.0, 0.8))
            label(ax, 8.7, (8.5 - z1)*np.tan(th), "white light, unchanged", fontsize=8, ha="left")
            label(ax, 8.7, (8.5 - z1)*np.tan(4*th), "λ(f), other polarization", fontsize=8, ha="left")
            label(ax, 2.5, -1.25, "TeO₂: anisotropic Bragg diffraction", fontsize=8)
            _finish(ax, (-2.9, 12.0), (-2.6, 2.8), title)
    else:
        raise ValueError("kind must be 'pockels', 'mzm', 'lc_cell', 'tn_cell', 'aom' or 'aotf'")


PUMP = "#5aa469"


def _level(ax, x0, x1, y, text=None, lw=2.0, color="0.2", fontsize=8, side="right"):
    ax.plot([x0, x1], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=4)
    if text:
        if side == "right":
            label(ax, x1 + 0.12, y, text, fontsize=fontsize, ha="left")
        else:
            label(ax, x0 - 0.12, y, text, fontsize=fontsize, ha="right")


def _population(ax, x0, x1, y, n, color="0.35"):
    for x in np.linspace(x0 + 0.15, x1 - 0.15, n) if n else []:
        ax.plot(x, y + 0.09, "o", color=color, ms=3.2, zorder=5)


def _mirror_block(ax, z, h, width=0.18, color="0.3", text=None, text_y=None, fontsize=8, coated=False):
    mpatches = _patches()
    ax.add_patch(mpatches.Rectangle((z - width/2, -h), width, 2*h, facecolor=GLASS if coated else color,
                                    edgecolor=EDGE if coated else color, zorder=4))
    if coated:
        ax.plot([z - width/2, z - width/2], [-h, h], color="#c9a227", lw=2.5, zorder=5)
    if text:
        label(ax, z, -h - 0.25 if text_y is None else text_y, text, fontsize=fontsize, va="top")


def laser_layout(ax, kind="end_pumped", title=None):
    """Sketch of laser level schemes and layouts (notebooks
    700 (laser fundamentals), 702 (Q-switching and mode-locking) and 703 (laser diodes)).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"levels", "end_pumped", "q_switched", "mode_locked", "diode"}, optional
        "levels": three and four level schemes side by side, pump and laser
        transitions and the populations at threshold. "end_pumped": a diode
        pumped solid-state laser, pump optics, a gain crystal with a
        dichroic coating, the cavity mode and the output coupler.
        "q_switched": the same cavity with a polarizer and a Pockels cell
        that hold the loss high until the switch opens. "mode_locked": a
        cavity with a saturable absorber mirror and the pulse that bounces
        in it, the output pulse train at the round-trip time. "diode": an
        edge emitting laser diode chip: p-i-n layers, the active stripe,
        cleaved facets and the elliptical, diverging output.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "levels":
        for x0, name, levels in ((0.0, "three level (ruby)", 3), (5.2, "four level (Nd:YAG)", 4)):
            ys = {3: (0.0, 2.2, 3.2), 4: (0.0, 0.7, 2.2, 3.2)}[levels]
            names = {3: ("1 ground = lower laser level", "2 upper laser level", "3 pump band"),
                     4: ("0 ground", "1 lower laser level", "2 upper laser level", "3 pump band")}[levels]
            for y, nm in zip(ys, names):
                _level(ax, x0, x0 + 1.8, y, nm, lw=6 if y == ys[-1] else 2)
            # pump
            arrow(ax, x0 + 0.35, 0.05, x0 + 0.35, ys[-1] - 0.05, color=PUMP, lw=2.0)
            label(ax, x0 + 0.2, ys[-1]/2, "pump", fontsize=8, color=PUMP, rotation=90, ha="right")
            # fast decay
            arrow(ax, x0 + 1.0, ys[-1] - 0.05, x0 + 1.0, ys[-2] + 0.05, color="0.4", lw=1.0)
            label(ax, x0 + 1.12, (ys[-1] + ys[-2])/2, "fast", fontsize=7, color="0.4", ha="left")
            lo = ys[0] if levels == 3 else ys[1]
            arrow(ax, x0 + 1.45, ys[-2] - 0.05, x0 + 1.45, lo + 0.05, color=LASER, lw=2.4)
            label(ax, x0 + 1.58, (ys[-2] + lo)/2 + 0.2, "laser", fontsize=8, color=LASER, ha="left")
            if levels == 4:
                arrow(ax, x0 + 1.0, ys[1] - 0.05, x0 + 1.0, 0.05, color="0.4", lw=1.0)
                label(ax, x0 + 1.12, 0.35, "fast", fontsize=7, color="0.4", ha="left")
                _population(ax, x0, x0 + 1.8, ys[2], 2)
                _population(ax, x0, x0 + 1.8, ys[0], 7)
                label(ax, x0 + 0.9, -0.55, "gain from the first excited atom on", fontsize=7)
            else:
                _population(ax, x0, x0 + 1.8, ys[1], 5)
                _population(ax, x0, x0 + 1.8, ys[0], 4)
                label(ax, x0 + 0.9, -0.55, "gain only after half the atoms are pumped", fontsize=7)
            label(ax, x0 + 0.9, 3.75, name, fontsize=9)
        _finish(ax, (-0.6, 9.9), (-0.9, 4.1), title)
        return
    if kind == "diode":
        # perspective-free side view of the chip and the output beam
        layers = [(-0.9, -0.25, "#d9c48a", "n-InP substrate"), (-0.25, -0.07, "#e9dcb3", "n cladding"),
                  (-0.07, 0.07, LASER, "active layer (MQW)"), (0.07, 0.3, "#d8e6c4", "p cladding"),
                  (0.3, 0.42, "#c9a227", "p contact")]
        for y0, y1, c, nm in layers:
            ax.add_patch(mpatches.Rectangle((0.0, y0), 5.0, y1 - y0, facecolor=c, edgecolor="0.4", lw=0.6,
                                            zorder=3))
        for y0, y1, c, nm in layers:
            label(ax, -0.15, (y0 + y1)/2, nm, fontsize=7, ha="right")
        ax.plot([0.0, 0.0], [-0.9, 0.42], color="0.15", lw=2.2, zorder=4)
        ax.plot([5.0, 5.0], [-0.9, 0.42], color="0.15", lw=2.2, zorder=4)
        label(ax, 0.0, -1.1, "cleaved facet\nR ≈ 0.32 (or HR)", fontsize=7, va="top")
        label(ax, 5.0, -1.1, "cleaved facet\nR ≈ 0.32", fontsize=7, va="top")
        label(ax, 2.5, -1.15, "L = 250 µm", fontsize=8, va="top")
        for x in np.linspace(0.3, 4.7, 23):
            ax.plot([x, x + 0.1], [-0.12, -0.08], color="0.25", lw=0.8, zorder=5)
        label(ax, 2.5, -0.5, "DFB: grating next to the active layer", fontsize=7, color="0.2")
        arrow(ax, 2.5, 0.95, 2.5, 0.45, color="0.3", lw=1.0)
        label(ax, 2.5, 1.12, "current I", fontsize=8)
        z = np.linspace(5.0, 7.8, 60)
        band(ax, z, 0.07 + 0.3*(z - 5.0), z, -0.07 - 0.3*(z - 5.0), color=LASER, alpha=0.25)
        label(ax, 6.9, -1.25, "fast axis: ≈ 35° FWHM\n(slow axis ≈ 10°)", fontsize=7)
        _finish(ax, (-2.6, 8.6), (-1.7, 1.6), title)
        return
    # cavities: z from 0 (rear mirror) to 8 (output coupler)
    h = 0.8
    if kind == "mode_locked":
        z_end = 8.0
    else:
        z_end = 8.0
    w0, zR = 0.18, 3.0
    z = np.linspace(0.6, z_end, 100)
    w = w0*np.sqrt(1 + ((z - 0.6)/zR)**2)
    band(ax, z, w, z, -w, color=LASER, alpha=0.22)
    if kind in ("end_pumped", "q_switched"):
        laser(ax, -1.6, 0.0, length=1.2, height=0.6, text="pump\ndiode", fontsize=7, color="0.35")
        zp = np.linspace(-1.6, 0.6, 30)
        band(ax, zp, 0.25 + 0*zp - 0.2*(zp + 1.6)/2.2, zp, -0.25 + 0.2*(zp + 1.6)/2.2, color=PUMP, alpha=0.3)
        lens(ax, -0.6, 0.45)
        label(ax, -1.0, -0.75, "808 nm", fontsize=7, color=PUMP)
        _block(ax, [(0.6, -0.45), (1.8, -0.45), (1.8, 0.45), (0.6, 0.45)], color="#f2d7d0", edge="0.4")
        ax.plot([0.6, 0.6], [-0.45, 0.45], color="#c9a227", lw=3.0, zorder=5)
        label(ax, 1.2, 0.75, "Nd:YVO₄", fontsize=8)
        label(ax, 0.6, -0.65, "HR 1064 nm,\nAR 808 nm", fontsize=7, va="top")
    else:
        _mirror_block(ax, 0.5, h, color="0.25", text="saturable absorber\nmirror (SESAM)", fontsize=7)
        _block(ax, [(2.2, -0.45), (3.6, -0.45), (3.6, 0.45), (2.2, 0.45)], color="#f2d7d0", edge="0.4")
        label(ax, 2.9, 0.75, "gain (Ti:sapphire,\nNd, Yb, Er)", fontsize=7, va="bottom")
        # bouncing pulse
        zz = np.linspace(4.2, 5.4, 60)
        ax.plot(zz, 0.6*np.exp(-((zz - 4.8)/0.18)**2), color=LASER, lw=1.5, zorder=6)
        arrow(ax, 5.3, 0.45, 6.0, 0.45, color=LASER, lw=1.0)
    if kind == "q_switched":
        _beam_element(ax, 3.6, 0.0, 0.0, 1.4, "#8c6d1f", "polarizer", (0.0, -0.95))
        _block(ax, [(4.6, -0.5), (6.0, -0.5), (6.0, 0.5), (4.6, 0.5)])
        label(ax, 5.3, -0.95, "Pockels cell", fontsize=8)
        label(ax, 5.3, 0.85, "V: high loss → 0 V: switch open", fontsize=7)
    ax.plot([z_end, z_end], [-h, h], color=EDGE, lw=1.0)
    _mirror_block(ax, z_end, h, width=0.16, coated=True, text="output coupler\nT = 2 to 20 %"
                  if kind != "mode_locked" else "output coupler", fontsize=7)
    if kind == "mode_locked":
        for k in range(4):
            zz = np.linspace(8.6 + 0.8*k, 9.0 + 0.8*k, 30)
            ax.plot(zz, 0.6*np.exp(-((zz - 8.8 - 0.8*k)/0.06)**2), color=LASER, lw=1.3)
        ax.plot([8.4, 11.6], [0, 0], color="0.6", lw=0.6)
        arrow(ax, 8.8, -0.35, 9.6, -0.35, color="0.3", style="<|-|>")
        label(ax, 9.2, -0.6, "T_rt = 2L/c", fontsize=7, va="top")
        _finish(ax, (-0.6, 11.9), (-1.6, 1.6), title)
    else:
        arrow(ax, 8.2, 0.0, 10.0, 0.0, color=LASER, lw=2.0)
        label(ax, 9.2, 0.3, "1064 nm", fontsize=8, color=LASER)
        _finish(ax, (-2.9, 10.3), (-1.7, 1.6), title)


def _photon(ax, z0, y0, z1, y1, color, n_waves=3.0, amplitude=0.07, lw=1.2, zorder=6):
    """A wiggly arrow from (z0, y0) to (z1, y1): a photon."""
    L = np.hypot(z1 - z0, y1 - y0)
    s = np.linspace(0, 1, 120)
    u = np.array([z1 - z0, y1 - y0])/L
    nrm = np.array([-u[1], u[0]])
    w = amplitude*np.sin(2*np.pi*n_waves*s)*np.clip(np.minimum(s, 1 - s)*8, 0, 1)
    z = z0 + (z1 - z0)*s*0.92 + nrm[0]*w
    y = y0 + (y1 - y0)*s*0.92 + nrm[1]*w
    ax.plot(z, y, color=color, lw=lw, zorder=zorder)
    ax.annotate("", xy=(z1, y1), xytext=(z[-1], y[-1]),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw), zorder=zorder)


def detector_layout(ax, kind="pin", title=None):
    """Sketch of photodetectors and photon experiments (notebook 730,
    detectors and photon statistics).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"pin", "hom"}, optional
        "pin": cross section of a reverse biased PIN photodiode with the
        anti-reflection coating, the thin p layer, the depleted intrinsic
        layer and the n substrate; blue light is absorbed near the surface,
        red light deep inside, infrared light beyond the cutoff passes; the
        photocurrent flows through the load resistor. "hom": the
        Hong-Ou-Mandel experiment, a pair of photons from a nonlinear
        crystal, one delayed by tau, meeting at a 50:50 beam splitter with
        two single-photon detectors and a coincidence counter.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "pin":
        layers = [(2.6, 2.75, "#cfe3f3", "AR coating"), (2.25, 2.6, "#e7b9b0", "p⁺ (thin, 'dead')"),
                  (0.6, 2.25, "#f7f1e1", "i: depleted, field E"), (-0.4, 0.6, "#c6d7ec", "n⁺ substrate")]
        for y0, y1, c, nm in layers:
            ax.add_patch(mpatches.Rectangle((0.0, y0), 5.0, y1 - y0, facecolor=c, edgecolor="0.4",
                                            lw=0.6, zorder=3))
            label(ax, 5.15, (y0 + y1)/2, nm, fontsize=8, ha="left")
        for zc, depth, col, nm in ((0.8, 2.45, "#3b6fb6", "450 nm"), (2.0, 1.3, "#d6604d", "800 nm"),
                                   (3.2, 0.25, "#8e3b2f", "1000 nm")):
            _photon(ax, zc, 4.0, zc, depth, col)
            label(ax, zc, 4.2, nm, fontsize=8, color=col)
            ax.plot(zc - 0.12, depth - 0.08, "o", ms=5, color="0.15", zorder=7)
            ax.plot(zc + 0.12, depth - 0.08, "o", ms=5, mfc="white", mec="0.15", zorder=7)
        _photon(ax, 4.3, 4.0, 4.3, -0.9, "#6a3d9a")
        label(ax, 4.3, 4.2, "1300 nm", fontsize=8, color="#6a3d9a")
        label(ax, 4.45, -0.8, "below the gap:\npasses", fontsize=7, ha="left", color="#6a3d9a")
        arrow(ax, 1.4, 2.0, 1.4, 0.8, color="0.3", lw=0.9)
        label(ax, 1.5, 1.4, "e⁻", fontsize=8, ha="left")
        arrow(ax, 2.6, 0.9, 2.6, 2.1, color="0.3", lw=0.9)
        label(ax, 2.7, 1.5, "h⁺", fontsize=8, ha="left")
        # circuit: top contact, bias, load
        ax.plot([0.0, -0.9, -0.9], [2.68, 2.68, 1.9], color="0.2", lw=1.0)
        ax.add_patch(mpatches.Rectangle((-1.1, 0.9), 0.4, 1.0, facecolor="white", edgecolor="0.2",
                                        zorder=4))
        label(ax, -1.25, 1.4, "R_L", fontsize=8, ha="right")
        ax.plot([-0.9, -0.9, 0.0], [0.9, -0.4, -0.4], color="0.2", lw=1.0)
        label(ax, -0.95, -0.6, "reverse bias", fontsize=7, ha="left", va="top")
        _finish(ax, (-2.0, 7.6), (-1.2, 4.5), title)
        return
    if kind == "hom":
        _block(ax, [(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)], color="#f2d7d0", edge="0.4")
        label(ax, 0.0, -0.55, "χ⁽²⁾ crystal\n(SPDC)", fontsize=8, va="top")
        arrow(ax, -2.2, 0.0, -0.32, 0.0, color="#6a3d9a", lw=1.6)
        label(ax, -1.3, 0.3, "pump 405 nm", fontsize=8, color="#6a3d9a")
        # signal up, idler down, mirrors to the beam splitter at (5, 0)
        ax.plot([0.3, 2.2, 5.0], [0.12, 1.6, 0.0], color=LASER, lw=1.0, ls=":")
        ax.plot([0.3, 2.2, 5.0], [-0.12, -1.6, 0.0], color=LASER, lw=1.0, ls=":")
        _photon(ax, 0.5, 0.3, 1.9, 1.4, LASER, n_waves=2)
        _photon(ax, 0.5, -0.3, 1.9, -1.4, LASER, n_waves=2)
        mirror(ax, 2.2, 1.6, 0.6, 0.0, text=None)
        mirror(ax, 2.2, -1.6, 0.6, 0.0, text=None)
        _block(ax, [(2.0, 1.75), (2.4, 1.75), (2.4, 1.95), (2.0, 1.95)], color="0.6", edge="0.3")
        arrow(ax, 1.9, 2.15, 2.5, 2.15, color="0.3", style="<|-|>")
        label(ax, 2.2, 2.35, "delay τ", fontsize=8)
        beam_splitter(ax, 5.0, 0.0, 0.9, orientation="/", text="50:50", text_dy=-0.55)
        for s in (1, -1):
            ax.plot([5.0, 6.5], [0.0, 1.5*s], color=LASER, lw=1.0, ls=":")
            ax.add_patch(mpatches.FancyBboxPatch((6.5, 1.5*s - 0.25), 0.7, 0.5,
                                                 boxstyle="round,pad=0.02", facecolor="0.35",
                                                 edgecolor="0.2", zorder=4))
            label(ax, 6.85, 1.5*s, "SPAD", fontsize=7, color="white", zorder=5)
            ax.plot([7.2, 8.0, 8.0], [1.5*s, 1.5*s, 0.3*s], color="0.3", lw=1.0)
        ax.add_patch(mpatches.FancyBboxPatch((7.4, -0.3), 1.2, 0.6, boxstyle="round,pad=0.02",
                                             facecolor="white", edgecolor="0.3", zorder=4))
        label(ax, 8.0, 0.0, "coinc.", fontsize=8, zorder=5)
        label(ax, 5.0, 2.3, "identical photons leave together:\n|1,1⟩ → (|2,0⟩ + |0,2⟩)/√2",
              fontsize=8)
        _finish(ax, (-2.4, 9.0), (-2.2, 2.9), title)
        return
    raise ValueError("unknown kind " + repr(kind))


HYBRID_COLORS = {"blue": "#2a7ab9", "green": "#5aa469", "red": "#d6604d"}


def _kinoform_profile(z0, h, n_zones, depth, side=1.0, n=2001):
    """Outline (z, y) of a kinoform on the plane z = z0 between -h and h:
    sawtooth zones of the given depth with edges at h*sqrt(j/n_zones), the
    teeth towards +z (side=1) or -z."""

    y = np.linspace(-h, h, n)
    u = (y/h)**2*n_zones  # phase in zones
    frac = u - np.minimum(np.floor(u), n_zones - 1)

    return z0 + side*depth*(1 - frac), y


def _kinoform_plate(ax, z0, h, n_zones, depth, thickness, side=1.0, color=GLASS, zorder=3,
                    front=None):
    """A plate whose back (side=1, at z0) carries a kinoform; front: optional
    sag function of the front surface (a refracting lens) at z0 - thickness."""

    mpatches = _patches()
    zk, yk = _kinoform_profile(z0, h, n_zones, depth, side)
    yf = np.linspace(h, -h, 80)
    zf = z0 - thickness + (np.zeros_like(yf) if front is None else front(yf))
    poly = np.column_stack([np.concatenate([zk, zf]), np.concatenate([yk, yf])])
    ax.add_patch(mpatches.Polygon(poly, closed=True, facecolor=color, edgecolor=EDGE, lw=1.0,
                                  zorder=zorder))


def hybrid_lens_layout(ax, kind="hybrid", title=None):
    """Sketch of diffractive and hybrid lenses
    (notebook 422, hybrid diffractive lenses).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"refractive", "diffractive", "hybrid", "kinoform", "sweatt", "orders"}, optional
        "refractive": a glass lens focuses blue in front of red (normal
        dispersion, V > 0). "diffractive": a kinoform on a plate focuses red
        in front of blue, much more strongly (f ~ 1/lambda, V = -3.45).
        "hybrid": a plano-convex lens with a weak kinoform on its plane side
        brings blue and red to one focus. "kinoform": the zones of a
        diffractive lens, depth lambda_0/(n - 1), radii sqrt(2 j lambda_0 f),
        the local period and the local grating equation. "sweatt": the
        kinoform and its Sweatt model, a thin lens of a huge index N whose
        thickness gives the same optical path. "orders": the orders 0, 1 and
        2 of a kinoform focus at infinity, f and f/2.
    title : str, optional
    """

    mpatches = _patches()
    C = HYBRID_COLORS
    h = 1.2

    def converge(z_lens, foci, z_end, heights=(-h*0.85, h*0.85), lw=1.2):
        for col, zf in foci:
            for y0 in heights:
                ax.plot([-1.2, z_lens], [y0, y0], color="0.55", lw=0.9, zorder=1)
                s = -y0/(zf - z_lens)
                ax.plot([z_lens, z_end], [y0, y0 + s*(z_end - z_lens)], color=col, lw=lw,
                        alpha=0.9, zorder=2)
            ax.plot(zf, 0.0, "o", color=col, ms=4, zorder=4)

    if kind == "refractive":
        lens(ax, 0.0, h, thickness=0.35)
        converge(0.0, [(C["blue"], 4.0), (C["green"], 4.35), (C["red"], 4.6)], 5.6)
        label(ax, 0.0, -1.55, "glass lens, V > 0", fontsize=9)
        label(ax, 4.3, 0.55, "blue first", fontsize=8)
        _finish(ax, (-1.4, 5.8), (-1.9, 1.6), title)
    elif kind == "diffractive":
        _kinoform_plate(ax, 0.06, h, 6, 0.1, 0.12)
        converge(0.06, [(C["red"], 3.3), (C["green"], 4.35), (C["blue"], 5.4)], 5.8)
        label(ax, 0.0, -1.55, "kinoform, V = −3.45", fontsize=9)
        label(ax, 4.3, 0.55, "red first, f ∝ 1/λ", fontsize=8)
        _finish(ax, (-1.4, 6.0), (-1.9, 1.6), title)
    elif kind == "hybrid":
        R = 2.6
        front = lambda y: (R - np.sqrt(R**2 - y**2)) - (R - np.sqrt(R**2 - h**2))
        _kinoform_plate(ax, 0.1, h, 3, 0.07, 0.42, front=front)
        converge(0.1, [(C["blue"], 4.35), (C["green"], 4.35), (C["red"], 4.35)], 5.6)
        label(ax, 0.0, -1.55, "glass + weak kinoform", fontsize=9)
        label(ax, 4.35, 0.55, "one focus", fontsize=8)
        _finish(ax, (-1.4, 5.8), (-1.9, 1.6), title)
    elif kind == "kinoform":
        H = 2.0
        n_z = 5
        _kinoform_plate(ax, 0.6, H, n_z, 0.25, 0.5)
        edges = H*np.sqrt(np.arange(n_z + 1)/n_z)
        for r in edges[1:-1]:
            ax.plot([0.75, 1.15], [r, r], color="0.5", lw=0.6, ls=":")
        label(ax, 1.25, edges[1], "r₁ = √(2λ₀f)", fontsize=8, ha="left")
        label(ax, 1.25, edges[3], "r_j = √(2jλ₀f)", fontsize=8, ha="left")
        ax.annotate("", xy=(1.05, edges[-2]), xytext=(1.05, edges[-1]),
                    arrowprops=dict(arrowstyle="<->", color="0.3", lw=0.8))
        label(ax, 1.25, 0.5*(edges[-2] + edges[-1]), "local period Λ(r) = 2π/|φ′(r)|",
              fontsize=8, ha="left")
        ax.annotate("", xy=(0.6, -edges[-2] + 0.02), xytext=(0.95, -edges[-2] + 0.02),
                    arrowprops=dict(arrowstyle="<->", color="0.3", lw=0.8))
        label(ax, 1.05, -edges[-2], "depth λ₀/(n − 1)", fontsize=8, ha="left")
        label(ax, 4.3, -0.4, "local grating equation:\nn′ sin θ′ = n sin θ + mλ/Λ(r)",
              fontsize=9)
        label(ax, 4.3, 0.6, "phase φ(r) = Σ A_k (r/r_n)^(2k),\nwrapped to steps of 2π",
              fontsize=9)
        _finish(ax, (-0.5, 6.2), (-2.4, 2.4), title)
    elif kind == "sweatt":
        H = 1.6
        _kinoform_plate(ax, 0.6, H, 4, 0.3, 0.4)
        label(ax, 0.4, -2.0, "kinoform:\nzones of 2π", fontsize=8)
        arrow(ax, 1.4, 0.0, 2.4, 0.0, text="N → ∞", text_pos=(1.9, 0.25))
        # thin lens of huge index on the plate: (N - 1) t(r) = m lambda phi / 2 pi + const
        y = np.linspace(-H, H, 101)
        t = 0.18*(1 - (y/H)**2)
        ax.add_patch(mpatches.Polygon(np.column_stack([np.r_[3.0 + 0*y, (3.0 + t)[::-1]],
                                                       np.r_[y, y[::-1]]]), closed=True,
                                      facecolor="#f3d9c6", edgecolor=EDGE, lw=1.0, zorder=4))
        ax.add_patch(mpatches.Rectangle((2.6, -H), 0.4, 2*H, facecolor=GLASS, edgecolor=EDGE,
                                        lw=1.0, zorder=3))
        label(ax, 3.2, -2.0, "Sweatt model: a thin lens\nof index N(λ) − n ∝ λ", fontsize=8)
        label(ax, 4.9, 0.0, "(N − n) t(r) = mλφ(r)/2π\nsame rays, Seidel sums\nand colour",
              fontsize=8, ha="left")
        _finish(ax, (-0.3, 7.4), (-2.6, 2.0), title)
    elif kind == "orders":
        _kinoform_plate(ax, 0.06, h, 5, 0.1, 0.12)
        f = 2.6
        for m, col, zf in ((0, "0.55", None), (1, C["green"], f), (2, "#8e5ba8", f/2)):
            for y0 in (-h*0.85, h*0.85):
                ax.plot([-1.2, 0.06], [y0, y0], color="0.55", lw=0.9, zorder=1)
                if zf is None:
                    ax.plot([0.06, 5.6], [y0, y0], color=col, lw=1.0, ls="--", zorder=1)
                else:
                    s = -y0/(zf - 0.06)
                    z_end = min(5.6, 0.06 + 1.8*(zf - 0.06))
                    ax.plot([0.06, z_end], [y0, y0 + s*(z_end - 0.06)], color=col, lw=1.2,
                            zorder=2)
            if zf is not None:
                ax.plot(zf, 0.0, "o", color=col, ms=4, zorder=4)
                label(ax, zf, -1.6, "m = {}: f/{}".format(m, m) if m > 1 else "m = 1: f",
                      fontsize=8, color=col)
        label(ax, 4.8, 1.45, "m = 0: no power", fontsize=8, color="0.45")
        label(ax, 0.0, 1.6, "η_m = sinc²(α − m)", fontsize=8)
        _finish(ax, (-1.4, 5.8), (-2.0, 1.9), title)
    else:
        raise ValueError("kind must be 'refractive', 'diffractive', 'hybrid', 'kinoform', "
                         "'sweatt' or 'orders'")


# ------------------ notebook 832, litho stochastics, flare and focus blur

LITHO_COLORS = {"photon": "#7b4fb3", "acid": "#d6604d", "quencher": "#2a7ab9",
                "resist": "#f2e3b3", "resist_edge": "#a88a3c", "substrate": "#9a9a9a",
                "flare": "#e0a000", "blue": "#2a7ab9", "green": "#5aa469", "red": "#d6604d"}


def _rough_edge(y, x0, amplitude, seed, smooth=6):
    """A smoothed random edge x(y) about x0 (for drawings)."""

    rng = np.random.default_rng(seed)
    e = rng.standard_normal(len(y) + 2*smooth)
    k = np.exp(-0.5*(np.arange(-2*smooth, 2*smooth + 1)/smooth)**2)
    e = np.convolve(e, k/np.sqrt(np.sum(k**2)), mode="same")[smooth:-smooth]

    return x0 + amplitude*e/np.std(e)


def litho_stochastics_layout(ax, kind="shot_noise", title=None):
    """Sketch of stochastic effects, flare and focus blur in lithography
    (notebook 832, litho stochastics, flare and focus blur).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"shot_noise", "roughness", "contacts", "flare", "focus_blur"}, optional
        "shot_noise": photons arrive at random with a density that follows
        the aerial image, the absorbed ones turn acid generator into acid,
        the quencher is spread at random as well; the bake blurs both over
        the diffusion length. "roughness": a line seen from the top with
        rough edges, its CD, LER and LWR, and the PSD of the edge (flat
        below 1/(2 pi xi), falling with the exponent 2H + 1 above).
        "contacts": an array of contact holes with varying sizes (local
        CDU), a missing and two merged holes. "flare": a rough lens surface
        scatters a little of the light into a wide halo around every image
        point; the halo adds a background that grows with the open area of
        the mask. "focus_blur": the laser line spreads the wavelength, the
        axial colour of the lens turns it into a spread of foci, the stage
        moves the wafer up and down (z MSD) and sideways (xy MSD).
    title : str, optional
    """

    mpatches = _patches()
    C = LITHO_COLORS
    rng = np.random.default_rng(7)

    if kind == "shot_noise":
        u = np.linspace(-3.0, 3.0, 400)
        I = 0.5 - 0.45*np.cos(2*np.pi*u/3.0)
        ax.plot(u, 2.6 + 0.9*I, color="0.2", lw=1.3)
        label(ax, 3.25, 3.0, "aerial image I(x)", fontsize=8, ha="left")
        # photons with a density following I
        n = 70
        x_ph = rng.uniform(-3.0, 3.0, 4*n)
        keep = rng.uniform(0, 1, 4*n) < 0.5 - 0.45*np.cos(2*np.pi*x_ph/3.0)
        x_ph = x_ph[keep][:n]
        y_ph = rng.uniform(1.25, 2.35, len(x_ph))
        ax.plot(x_ph, y_ph, ".", color=C["photon"], ms=4)
        label(ax, 3.25, 1.85, "photons:\nPoisson, D/E_ph\nper area", fontsize=8, ha="left",
              color=C["photon"])
        # resist with acid and quencher
        ax.add_patch(mpatches.Rectangle((-3.0, 0.0), 6.0, 1.0, facecolor=C["resist"],
                                        edgecolor=C["resist_edge"], lw=1.0, zorder=1))
        ax.add_patch(mpatches.Rectangle((-3.0, -0.35), 6.0, 0.35, facecolor=C["substrate"],
                                        edgecolor="0.4", lw=0.8, zorder=1))
        x_a = x_ph[:int(0.6*len(x_ph))]
        y_a = rng.uniform(0.12, 0.88, len(x_a))
        ax.plot(x_a, y_a, "o", color=C["acid"], ms=3.5, zorder=3)
        x_q, y_q = rng.uniform(-2.9, 2.9, 14), rng.uniform(0.12, 0.88, 14)
        ax.plot(x_q, y_q, "s", color=C["quencher"], ms=3, zorder=3)
        for xa, ya in zip(x_a[:3], y_a[:3]):
            ax.add_patch(mpatches.Circle((xa, ya), 0.32, facecolor="none", edgecolor=C["acid"],
                                         lw=0.7, ls="--", zorder=2))
        label(ax, 3.25, 0.75, "acid (H⁺)", fontsize=8, ha="left", color=C["acid"])
        label(ax, 3.25, 0.35, "quencher", fontsize=8, ha="left", color=C["quencher"])
        label(ax, 3.25, -0.05, "- - diffusion\n    length", fontsize=8, ha="left", va="top",
              color=C["acid"])
        label(ax, 0.0, -0.6, "resist on the wafer: a few acids per nm² column", fontsize=8)
        _finish(ax, (-3.4, 5.4), (-0.85, 3.7), title)
    elif kind == "roughness":
        y = np.linspace(-2.0, 2.0, 300)
        left = _rough_edge(y, -0.6, 0.09, 1)
        right = _rough_edge(y, 0.6, 0.09, 2)
        ax.fill_betweenx(y, left, right, color=C["resist"], zorder=1)
        ax.plot(left, y, color=C["resist_edge"], lw=1.2, zorder=2)
        ax.plot(right, y, color=C["resist_edge"], lw=1.2, zorder=2)
        for x0 in (-0.6, 0.6):
            ax.plot([x0, x0], [-2.0, 2.0], color="0.4", lw=0.7, ls=":", zorder=3)
        arrow(ax, -0.6, -2.3, 0.6, -2.3, style="<|-|>", text="CD", text_pos=(0.0, -2.55))
        ax.annotate("", xy=(-0.6 - 0.27, 1.2), xytext=(-0.6 + 0.27, 1.2),
                    arrowprops=dict(arrowstyle="<->", color=C["acid"], lw=0.9))
        label(ax, -1.0, 1.2, "LER = 3σ\nof an edge", fontsize=8, ha="right", color=C["acid"])
        label(ax, 1.0, -1.0, "LWR = 3σ\nof the width", fontsize=8, ha="left", color=C["quencher"])
        label(ax, 0.0, 2.3, "line of resist, top view", fontsize=8)
        # PSD inset
        f = np.logspace(-1.5, 1.0, 100)
        p = 1/(1 + f**2)**1.0
        X, Y = 2.4 + 0.75*np.log10(f/10**-1.5), -1.6 + 0.7*(np.log10(p) + 2.0)*1.3
        ax.plot([2.4, 4.4], [-1.7, -1.7], color="0.3", lw=0.8)
        ax.plot([2.4, 2.4], [-1.7, 0.6], color="0.3", lw=0.8)
        ax.plot(X, Y, color="0.15", lw=1.4)
        label(ax, 3.4, -1.95, "log f", fontsize=8)
        label(ax, 2.25, -0.4, "log PSD", fontsize=8, rotation=90, ha="right")
        label(ax, 3.0, 0.55, "PSD(0)", fontsize=8)
        label(ax, 4.0, -0.3, "~ f^-(2H+1)", fontsize=8)
        x_c = 2.4 + 0.75*1.5
        ax.plot([x_c, x_c], [-1.7, 0.2], color="0.5", lw=0.7, ls=":")
        label(ax, x_c, -2.2, "1/(2πξ)", fontsize=8)
        _finish(ax, (-2.0, 4.8), (-2.8, 2.6), title)
    elif kind == "contacts":
        p = 1.0
        sizes = 0.3 + 0.06*rng.standard_normal((4, 4))
        sizes[0, 3] = 0.0
        for i in range(4):
            for j in range(4):
                x, y = i*p, j*p
                ax.add_patch(mpatches.Rectangle((x - 0.5, y - 0.5), 1.0, 1.0, facecolor=C["resist"],
                                                edgecolor="none", zorder=0))
                if (i, j) == (0, 3):
                    ax.add_patch(mpatches.Circle((x, y), 0.3, facecolor="none", edgecolor=C["acid"],
                                                 lw=1.0, ls="--", zorder=2))
                elif (i, j) in ((2, 0), (3, 0)):
                    continue
                else:
                    t = np.linspace(0, 2*np.pi, 60)
                    r = sizes[i, j]*(1 + 0.08*np.sin(3*t + i + 2*j) + 0.05*np.cos(5*t + j))
                    ax.add_patch(mpatches.Polygon(np.column_stack([x + r*np.cos(t), y + r*np.sin(t)]),
                                                  facecolor="white", edgecolor=C["resist_edge"],
                                                  lw=1.0, zorder=2))
        # merged pair
        t = np.linspace(0, 2*np.pi, 80)
        ax.add_patch(mpatches.Ellipse((2.5, 0.0), 1.55, 0.62, facecolor="white",
                                      edgecolor=C["resist_edge"], lw=1.0, zorder=2))
        label(ax, 1.0, 2.0 + 0.0, "", fontsize=8)
        arrow(ax, -0.9, 4.0, -0.25, 3.3, color=C["acid"], text="missing", text_pos=(-1.0, 4.2))
        arrow(ax, 2.5, -1.1, 2.5, -0.4, color=C["quencher"], text="merged",
              text_pos=(2.5, -1.3))
        label(ax, 4.0, 1.5, "local CDU =\n3σ of the\nhole CDs", fontsize=8, ha="left")
        _finish(ax, (-1.6, 5.2), (-1.6, 4.4), title)
    elif kind == "flare":
        lens(ax, 0.0, 1.3, thickness=0.4)
        lens(ax, 1.6, 1.3, thickness=0.4)
        y = np.linspace(-1.2, 1.2, 200)
        ax.plot(0.95 + 0.04*np.sin(37*y) + 0.02*np.sin(91*y), y, color=C["flare"], lw=1.0, zorder=4)
        label(ax, 0.95, -1.75, "rough surface, σ", fontsize=8, color=C["flare"])
        for y0 in (-0.9, 0.9):
            ax.plot([-1.6, 0.0], [y0, y0], color=IMAGING, lw=1.0)
            ax.plot([1.6, 5.0], [y0, 0.0 - 0.0*y0], color=IMAGING, lw=1.0)
            ax.plot([0.0, 1.6], [y0, y0], color=IMAGING, lw=1.0)
        for ang in (-0.35, -0.2, 0.15, 0.3, 0.45):
            ax.plot([0.95, 5.0], [0.4, 0.4 + 4.05*np.tan(ang)*0.6], color=C["flare"], lw=0.7,
                    ls="--")
        ax.plot([5.0, 5.0], [-1.6, 1.6], color="0.3", lw=2.0)
        label(ax, 5.0, -1.85, "wafer", fontsize=8)
        # image with halo
        r = np.linspace(-1.5, 1.5, 300)
        ax.plot(5.2 + 0.9*np.exp(-(r/0.08)**2) + 0.12, r, color="0.15", lw=1.0)
        ax.fill_betweenx(r, 5.2, 5.32, color=C["flare"], alpha=0.35)
        label(ax, 6.3, 0.8, "image\npeak", fontsize=8, ha="left")
        label(ax, 6.3, -0.9, "flare halo\nPSF ~ r^-β,\ntotal = TIS", fontsize=8, ha="left",
              color=C["flare"])
        label(ax, 1.2, 1.85, "TIS = (2π(n − 1)σ/λ)² per lens surface, (4πσ/λ)² per mirror",
              fontsize=8)
        _finish(ax, (-1.8, 7.9), (-2.2, 2.2), title)
    elif kind == "focus_blur":
        # laser line
        lam = np.linspace(-1.0, 1.0, 200)
        ax.plot(-3.4 + 1.2*lam, -0.9 + 1.1/(1 + (lam/0.2)**2), color="0.2", lw=1.2)
        for lv, col in ((-0.35, C["blue"]), (0.0, C["green"]), (0.35, C["red"])):
            ax.plot([-3.4 + 1.2*lv], [-0.9 + 1.1/(1 + (lv/0.2)**2)], "o", color=col, ms=4)
        label(ax, -3.4, -1.25, "laser line, FWHM Δλ", fontsize=8)
        lens(ax, 0.0, 1.3, thickness=0.4, text="lens with\naxial colour", text_y=-1.75)
        foci = ((C["blue"], 3.6), (C["green"], 3.9), (C["red"], 4.2))
        for col, zf in foci:
            for y0 in (-1.0, 1.0):
                ax.plot([-1.6, 0.0], [y0, y0], color="0.6", lw=0.8)
                ax.plot([0.0, 4.9], [y0, y0 - y0/zf*4.9], color=col, lw=1.0, alpha=0.9)
            ax.plot(zf, 0.0, "o", color=col, ms=3.5, zorder=5)
        arrow(ax, 3.6, 1.6, 4.2, 1.6, style="<|-|>", text="Δz = (dz/dλ) Δλ", text_pos=(3.9, 1.9))
        for zf in (3.6, 4.2):
            ax.plot([zf, zf], [0.1, 1.6], color="0.5", lw=0.6, ls=":")
        ax.plot([3.9, 3.9], [-1.4, 1.4], color="0.3", lw=2.0)
        arrow(ax, 4.45, -1.2, 3.35, -1.2, style="<|-|>", color=C["acid"])
        label(ax, 3.9, -1.5, "stage z MSD", fontsize=8, color=C["acid"])
        arrow(ax, 5.1, 0.35, 5.1, -0.35, style="<|-|>", color=C["quencher"])
        label(ax, 5.25, 0.0, "xy MSD", fontsize=8, ha="left", color=C["quencher"])
        _finish(ax, (-4.8, 6.4), (-2.0, 2.2), title)
    else:
        raise ValueError("kind must be 'shot_noise', 'roughness', 'contacts', 'flare' or "
                         "'focus_blur'")


# ------------------ notebook 411, multi-configuration optimization

MULTICONFIG_COLORS = {"shared": "#2a7ab9", "config": ("#d6604d", "#5aa469", "#8e5ba8"),
                      "merit": "#e0a000", "zero": "#f4f4f2"}


def multiconfig_layout(ax, kind="configurations", title=None):
    """Sketch of the optimization of several configurations of one lens
    (notebook 411, multi-configuration optimization).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"configurations", "jacobian", "overrides"}, optional
        "configurations": one prescription (radii, thicknesses, glasses) at
        three zoom positions that differ only in the air spaces; the
        residuals of all three enter one merit function. "jacobian": the
        block structure of the Jacobian: the shared variables act on the
        residuals of every configuration, a spacing of one configuration only
        on its own rows. "overrides": what a configuration may change: the
        zoom spacings, the object distance (focusing), the wavelength band
        (with a refocus) and the temperature (indices and spacings).
    title : str, optional
    """

    mpatches = _patches()
    C = MULTICONFIG_COLORS
    if kind == "configurations":
        h = 0.5
        row = 1.55
        gaps = (2.1, 1.2, 0.45)
        backs = (1.6, 2.0, 2.55)
        names = ("wide", "middle", "tele")
        for k, (g, b) in enumerate(zip(gaps, backs)):
            y0 = -k*row
            col = C["config"][k]
            zi = 4.3                  # the image plane stays, both groups move
            z2 = zi - b
            z1 = z2 - g
            ax.plot([-1.0, zi], [y0, y0], color="0.85", lw=0.6, zorder=1)
            p = _negative_lens(ax, z1, 0.95*h)
            p.set_xy(p.get_xy() + np.array([0.0, y0]))
            p = lens(ax, z2, 0.8*h)
            p.set_xy(p.get_xy() + np.array([0.0, y0]))
            # an axial beam: diverged by the front group, focused by the rear one
            y_in, y_rear = 0.28, 0.28 + 0.12*g
            for s in (1, -1):
                ax.plot([-1.0, z1, z2, zi], [y0 + s*y_in, y0 + s*y_in, y0 + s*y_rear, y0],
                        color=IMAGING, lw=0.9, zorder=2)
            ax.plot([zi, zi], [y0 - 0.45, y0 + 0.45], color="0.3", lw=1.5)
            arrow(ax, z1 + 0.12, y0 - 0.62, z2 - 0.12, y0 - 0.62, style="<|-|>", color=col)
            label(ax, 0.5*(z1 + z2), y0 - 0.85, "d{}".format(k + 1), fontsize=8, color=col)
            label(ax, -1.2, y0, names[k], fontsize=8, ha="right", color=col)
            arrow(ax, zi + 0.25, y0, 5.15, -row, color=col, lw=0.9)
        _box(ax, 6.65, -row, 2.9, 1.3, "one merit function",
             ["Σ_k w_k Σ_i r_ik²", "(all configurations)"], edgecolor=C["merit"],
             color="#fdf3dc")
        label(ax, 1.4, 0.95, "shared: radii, glass thicknesses, glasses", fontsize=8,
              color=C["shared"])
        label(ax, 1.4, -2*row - 1.25, "per configuration: spacings d_k, focus, aperture, field",
              fontsize=8, color=C["config"][0])
        _finish(ax, (-2.3, 8.4), (-2*row - 1.5, 1.25), title)
    elif kind == "jacobian":
        n_rows, n_shared, n_conf = 3, 5, 3
        w, hh = 0.42, 0.85            # cell width, height of a block of rows
        x0, y0 = 0.0, 0.0
        for k in range(n_rows):
            y = y0 - (k + 1)*hh
            for j in range(n_shared):
                ax.add_patch(mpatches.Rectangle((x0 + j*w, y), w, hh, facecolor=C["shared"],
                                                alpha=0.55, edgecolor="white", lw=1.0))
            for j in range(n_conf):
                on = j == k
                ax.add_patch(mpatches.Rectangle((x0 + (n_shared + j)*w, y), w, hh,
                                                facecolor=C["config"][k] if on else C["zero"],
                                                alpha=0.75 if on else 1.0,
                                                edgecolor="white" if on else "0.85", lw=1.0))
                if not on:
                    label(ax, x0 + (n_shared + j + 0.5)*w, y + hh/2, "0", fontsize=8,
                          color="0.6")
            label(ax, x0 - 0.15, y + hh/2, "residuals of\nconfiguration {}".format(k + 1),
                  fontsize=8, ha="right", color=C["config"][k])
        ax.add_patch(mpatches.Rectangle((x0, y0 - n_rows*hh), (n_shared + n_conf)*w, n_rows*hh,
                                        fill=False, edgecolor="0.3", lw=1.0))
        label(ax, x0 + n_shared*w/2, y0 + 0.3, "shared variables\n(radii, glasses...)",
              fontsize=8, color=C["shared"], va="bottom")
        label(ax, x0 + (n_shared + n_conf/2)*w, y0 + 0.3, "spacings\nd1  d2  d3", fontsize=8,
              color="0.25", va="bottom")
        label(ax, x0 + (n_shared + n_conf)*w + 0.3, y0 - n_rows*hh/2,
              "J = ∂r/∂x:\na shared column\nchanges every\nconfiguration,\na spacing only\nits own",
              fontsize=8, ha="left")
        _finish(ax, (-2.3, x0 + (n_shared + n_conf)*w + 2.4), (y0 - n_rows*hh - 0.3, 1.3),
                title)
    elif kind == "overrides":
        h = 0.42
        panels = (("zoom position", "air spaces d_k"), ("focus", "object distance, focus group"),
                  ("wavelength band", "λ set, refocus"), ("temperature", "n(T), spacings"))
        for k, (name, what) in enumerate(panels):
            x = 3.0*k
            col = C["config"][k % 3] if k < 3 else "#e0a000"
            if k == 0:
                _negative_lens(ax, x - 0.5, h)
                lens(ax, x + 0.1, h)
                lens(ax, x + 0.45, h, color="#f6d7d0", edgecolor=col)
                arrow(ax, x + 0.15, -0.7, x + 0.5, -0.7, color=col)
            elif k == 1:
                lens(ax, x, h)
                for y in (-0.3, 0.3):
                    ax.plot([x - 1.1, x], [0.0, y], color=IMAGING, lw=0.8)
                ax.plot(x - 1.1, 0.0, "o", color=col, ms=3)
                for y in (-0.3, 0.3):
                    ax.plot([x, x + 1.0], [y, 0.0], color=IMAGING, lw=0.8)
            elif k == 2:
                lens(ax, x - 0.3, h)
                for c, zf in (("#2a7ab9", 0.75), ("#d6604d", 1.05)):
                    for y in (-0.3, 0.3):
                        ax.plot([x - 1.1, x - 0.3, x - 0.3 + zf], [y, y, 0.0], color=c, lw=0.8)
                ax.plot([x + 0.45, x + 0.45], [-0.35, 0.35], color="#2a7ab9", lw=1.2)
                ax.plot([x + 0.75, x + 0.75], [-0.35, 0.35], color="#d6604d", lw=1.2)
            else:
                lens(ax, x, h, color="#fbe3c4", edgecolor=col)
                label(ax, x + 0.6, 0.25, "T₁ … T₃", fontsize=8, ha="left", color=col)
                label(ax, x + 0.6, -0.2, "dn/dT, α", fontsize=8, ha="left", color=col)
            label(ax, x, 0.85, name, fontsize=9)
            label(ax, x, -1.05, what, fontsize=8, color="0.3")
        _finish(ax, (-1.4, 10.4), (-1.35, 1.15), title)
    else:
        raise ValueError("kind must be 'configurations', 'jacobian' or 'overrides'")


EUV_COLORS = {"mo": "#5a6f8f", "si": "#e8d7a8", "ru": "#b07a3a", "absorber": "#3a3a3a",
              "substrate": "#c9c9c9", "light": "#7b4fb3", "reflected": "#2a7ab9",
              "shadow": "#d6604d", "plane": "#1baf7a"}


def euv_layout(ax, kind="multilayer", title=None):
    """Sketches of EUV optics.

    Used in notebooks 840 (EUV multilayers and reflective masks) and
    841 (EUV projector and pupil).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"multilayer", "mask", "anamorphic"}, optional
        "multilayer": a Mo/Si stack with a Ru capping layer on a substrate;
        an incident wave is reflected a little at every interface, and the
        partial waves add up in phase when the period is half the
        wavelength along the normal (Bragg). "mask": a reflective mask lit
        at the chief ray angle of 6 degrees; the absorber casts shadows on
        the multilayer, more for lines across the plane of incidence than
        for lines along it, and the reflection seems to come from an
        effective mirror plane inside the multilayer. "anamorphic": the
        cones of illumination and imaging at the mask for NA 0.33 with 4x,
        NA 0.55 with 4x (overlapping at 6 degrees) and NA 0.55 with 4x in x
        and 8x in y (elliptical cones that fit at about 5.4 degrees), and
        the field on the mask.
    title : str, optional
    """

    mpatches = _patches()
    C = EUV_COLORS

    if kind == "multilayer":
        w, h_mo, h_si = 7.0, 0.16, 0.24
        y = 0.0
        ax.add_patch(mpatches.Rectangle((0, -0.6), w, 0.6, facecolor=C["substrate"], edgecolor="0.4",
                                        lw=0.8))
        tops = []
        for k in range(8):
            ax.add_patch(mpatches.Rectangle((0, y), w, h_mo, facecolor=C["mo"], lw=0))
            y += h_mo
            ax.add_patch(mpatches.Rectangle((0, y), w, h_si, facecolor=C["si"], lw=0))
            y += h_si
            tops.append(y)
        ax.add_patch(mpatches.Rectangle((0, y), w, 0.12, facecolor=C["ru"], lw=0))
        y_top = y + 0.12
        label(ax, -0.15, -0.3, "substrate\n(low expansion glass)", fontsize=8, ha="right")
        label(ax, -0.15, 1.6, "40 pairs\nMo / Si,\nperiod d ≈ 6.9 nm", fontsize=8, ha="right")
        label(ax, -0.15, y_top + 0.05, "Ru cap 2.5 nm", fontsize=8, ha="right", color=C["ru"])
        # incident and partial reflected waves
        z_hit = [1.6 + 0.35*k for k in range(6)]
        for k, zh in enumerate(z_hit):
            yy = y_top - 0.4*k
            ax.plot([zh - 1.0, zh], [yy + 1.0*2.0, yy], color=C["light"], lw=1.0, alpha=0.9 if k == 0 else 0.45)
            ax.plot([zh, zh + 1.0], [yy, yy + 1.0*2.0], color=C["reflected"], lw=2.0 - 0.25*k,
                    alpha=0.9)
        label(ax, 0.6, y_top + 2.3, "incident 13.5 nm", fontsize=8, color=C["light"])
        label(ax, 3.9, y_top + 2.4, "partial reflections\nadd in phase:\n2 d cos θ ≈ λ", fontsize=8,
              color=C["reflected"], ha="left")
        arrow(ax, w + 0.25, tops[3] - h_si - h_mo, w + 0.25, tops[3], color="0.2", style="<|-|>")
        label(ax, w + 0.4, tops[3] - 0.2, "d", fontsize=9, ha="left")
        _finish(ax, (-3.2, 8.4), (-0.8, y_top + 2.9), title)

    elif kind == "mask":
        w = 9.0
        ax.add_patch(mpatches.Rectangle((0, -1.4), w, 1.4, facecolor=C["si"], edgecolor="0.4", lw=0.8))
        for k in range(6):
            ax.plot([0, w], [-1.4 + 0.23*k, -1.4 + 0.23*k], color=C["mo"], lw=1.2)
        z_eff = -0.75
        ax.plot([0, w], [z_eff, z_eff], color=C["plane"], ls="--", lw=1.2)
        label(ax, w + 0.1, z_eff, "effective\nmirror plane", fontsize=8, ha="left", color=C["plane"])
        label(ax, w + 0.1, -1.25, "multilayer", fontsize=8, ha="left")
        t_abs = 0.9
        for x0 in (1.5, 5.0):
            ax.add_patch(mpatches.Rectangle((x0, 0), 1.5, t_abs, facecolor=C["absorber"], lw=0))
        label(ax, 2.25, t_abs + 0.25, "absorber\n(TaBN 60 nm)", fontsize=8)
        a = np.radians(14.0)          # exaggerated chief ray angle
        L = 3.4
        for x0 in (3.6, 4.4, 7.4):
            ax.plot([x0 - L*np.sin(a), x0], [L*np.cos(a), 0], color=C["light"], lw=1.0)
            ax.plot([x0, x0 + L*np.sin(a)], [0, L*np.cos(a)], color=C["reflected"], lw=1.0)
        # shadow behind the right edge of the first absorber
        s = t_abs*np.tan(a)
        ax.add_patch(mpatches.Polygon([(3.0, 0), (3.0 + s, 0), (3.0, t_abs)], closed=True,
                                      facecolor=C["shadow"], alpha=0.5, lw=0))
        ax.add_patch(mpatches.Polygon([(5.0, 0), (5.0 - s, 0), (5.0, t_abs)], closed=True,
                                      facecolor=C["shadow"], alpha=0.5, lw=0))
        label(ax, 4.0, -1.75, "shadowed: 2 t tan(CRA) per line", fontsize=8, color=C["shadow"])
        ax.plot([4.4, 4.4], [0, 3.2], color="0.5", lw=0.6, ls=":")
        label(ax, 4.0, 3.45, "CRA 6°", fontsize=8)
        label(ax, 0.6, 3.0, "illumination", fontsize=8, color=C["light"])
        label(ax, 8.4, 3.0, "to the\nprojector", fontsize=8, color=C["reflected"])
        _finish(ax, (-0.4, 11.0), (-2.0, 3.8), title)

    elif kind == "anamorphic":
        t = np.linspace(0, 2*np.pi, 200)
        cases = [("NA 0.33, 4x", 0.33/4, 0.33/4, 6.0, 0.0),
                 ("NA 0.55, 4x", 0.55/4, 0.55/4, 6.0, 0.36),
                 ("NA 0.55, 4x / 8x", 0.55/4, 0.55/8, 5.355, 0.72)]
        for name, ax_x, ax_y, cra, x0 in cases:
            c = np.sin(np.radians(cra))
            ax.fill(x0 + ax_x*np.cos(t), c + ax_y*np.sin(t), color=C["reflected"], alpha=0.3)
            ax.fill(x0 + ax_x*np.cos(t), -c + ax_y*np.sin(t), color=C["light"], alpha=0.3)
            ax.plot(x0 + ax_x*np.cos(t), c + ax_y*np.sin(t), color=C["reflected"], lw=1.0)
            ax.plot(x0 + ax_x*np.cos(t), -c + ax_y*np.sin(t), color=C["light"], lw=1.0)
            ax.plot([x0], [0], "+", color="0.3")
            label(ax, x0, 0.3, name, fontsize=9)
            if ax_y > c:
                label(ax, x0 + ax_x + 0.02, 0.0, "overlap", fontsize=8, color=C["shadow"], ha="left")
        label(ax, -0.2, 0.105, "imaging", fontsize=8, color=C["reflected"], ha="right")
        label(ax, -0.2, -0.105, "illumination", fontsize=8, color=C["light"], ha="right")
        label(ax, 0.36, -0.3, "direction cosines at the mask (y: plane of incidence)", fontsize=8)
        _finish(ax, (-0.45, 0.95), (-0.36, 0.36), title)
    else:
        raise ValueError("unknown kind {!r}".format(kind))


# ------------------ notebook 462, local plane interface approximation


def mask_making_layout(ax, kind="process", title=None):
    """Sketches of mask making and its effects on the wafer (notebook 816,
    mask making effects).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"process", "scattering", "corners", "chain", "alt_psm"}, optional
        "process": cross sections of the binary mask process: blank with
        chrome and resist, e-beam write, develop, chrome etch, strip.
        "scattering": electron paths in the resist and the blank, the
        forward blur alpha and the backscatter range beta, and the double
        Gaussian point spread function on a log scale. "corners": the top
        view of a drawn rectangle, an L shape and a small contact against
        the made shapes: corner pullback, filled concave corner, a contact
        that becomes nearly round, a line end that pulls back. "chain":
        drawn CD, writer (mask linearity), mask CD error map over the plate,
        4x projection (MEEF) and the wafer CD error map. "alt_psm": the two
        writes of an alternating PSM: chrome openings, then the second
        write over the shifter openings and the quartz etch, with the CD
        and etch depth errors of the second pass.
    title : str, optional
    """

    mp = _patches()
    C = LITHO_COLORS
    QUARTZ, CHROME, RESIST, EBEAM = GLASS, "0.3", C["resist"], "#2a7ab9"
    rng = np.random.default_rng(3)

    def blank(z0, w, chrome=None, resist=None, y0=0.0):
        # quartz with optional chrome and resist strips [(a, b), ...] on top
        ax.add_patch(mp.Rectangle((z0, y0 - 0.7), w, 0.7, facecolor=QUARTZ, edgecolor=EDGE, lw=0.7))
        for a, b in (chrome or ()):
            ax.add_patch(mp.Rectangle((z0 + a, y0), b - a, 0.14, facecolor=CHROME, edgecolor="0.2", lw=0.5))
        for a, b in (resist or ()):
            ax.add_patch(mp.Rectangle((z0 + a, y0 + 0.14), b - a, 0.3, facecolor=RESIST,
                                      edgecolor=C["resist_edge"], lw=0.6))

    if kind == "process":
        w, gap = 2.2, 0.55
        steps = [("1  blank: quartz,\nchrome, e-beam resist", [(0, w)], [(0, w)], False),
                 ("2  e-beam write\n(the openings)", [(0, w)], [(0, w)], True),
                 ("3  develop", [(0, w)], [(0, 0.7), (1.5, w)], False),
                 ("4  chrome etch", [(0, 0.7), (1.5, w)], [(0, 0.7), (1.5, w)], False),
                 ("5  strip: the mask", [(0, 0.7), (1.5, w)], [], False)]
        for k, (text, cr, rs, write) in enumerate(steps):
            z0 = k*(w + gap)
            blank(z0, w, cr, rs)
            if write:
                ax.add_patch(mp.Rectangle((z0 + 0.7, 0.14), 0.8, 0.3, facecolor="#e8b07a",
                                          edgecolor="none", alpha=0.8))
                for zz in (z0 + 0.85, z0 + 1.1, z0 + 1.35):
                    arrow(ax, zz, 1.25, zz, 0.5, color=EBEAM, lw=1.2)
                label(ax, z0 + 1.1, 1.45, "e⁻ beam", fontsize=8, color=EBEAM)
            label(ax, z0 + w/2, -0.95, text, fontsize=8, va="top")
            if k < len(steps) - 1:
                arrow(ax, z0 + w + 0.08, 0.0, z0 + w + gap - 0.08, 0.0, color="0.5")
        z0 = 4*(w + gap)
        label(ax, z0 + 1.1, 0.75, "opening: CD,\ncorners, errors", fontsize=8, color=C["red"])
        _finish(ax, (-0.2, 5*w + 4*gap + 0.2), (-2.0, 1.75), title)
    elif kind == "scattering":
        # electron paths: a narrow forward cone in the resist, wide backscatter in the blank
        ax.add_patch(mp.Rectangle((-3.0, -2.6), 6.0, 2.6, facecolor=QUARTZ, edgecolor=EDGE, lw=0.7))
        ax.add_patch(mp.Rectangle((-3.0, 0.0), 6.0, 0.12, facecolor=CHROME, edgecolor="0.2", lw=0.5))
        ax.add_patch(mp.Rectangle((-3.0, 0.12), 6.0, 0.4, facecolor=RESIST, edgecolor=C["resist_edge"],
                                  lw=0.6))
        arrow(ax, 0.0, 1.6, 0.0, 0.55, color=EBEAM, lw=2.0)
        label(ax, 0.1, 1.45, "50 kV beam", fontsize=8, ha="left", color=EBEAM)
        for _ in range(26):
            p = np.array([rng.normal(0, 0.03), 0.52])
            d = np.array([rng.normal(0, 0.08), -1.0])
            pts = [p.copy()]
            for _ in range(40):
                d = d + rng.normal(0, 0.35 if p[1] < 0 else 0.06, 2)
                d /= np.linalg.norm(d)
                p = p + 0.12*d
                pts.append(p.copy())
                if p[1] > 0.52 or p[1] < -2.55 or abs(p[0]) > 2.9:
                    break
            pts = np.array(pts)
            ax.plot(pts[:, 0], pts[:, 1], color=C["red"], lw=0.5, alpha=0.6)
        ax.annotate("", (-0.25, 0.32), (-1.3, 0.85), arrowprops=dict(arrowstyle="-|>", color="0.15", lw=0.8))
        label(ax, -1.35, 0.95, "α: forward blur in the resist (~30 nm)", fontsize=8, ha="right", va="bottom")
        ax.annotate("", (-2.3, -2.0), (2.3, -2.0), arrowprops=dict(arrowstyle="<->", color="0.15", lw=0.8))
        label(ax, 0.0, -2.2, "β: backscatter range (~10 µm at 50 kV)", fontsize=8, va="top")
        label(ax, 2.95, -0.4, "blank", fontsize=8, ha="right")
        # the PSF on a log scale
        z0 = 4.0
        r = np.linspace(-2.6, 2.6, 400)
        a, b, eta = 0.12, 1.2, 0.7
        psf = (np.exp(-r**2/a**2)/a**2 + eta*np.exp(-r**2/b**2)/b**2)/(1 + eta)
        y = np.log10(psf/psf.max())
        ax.plot(z0 + 2.6 + r, -2.6 + 3.6*(y + 4)/4, color="0.2", lw=1.3)
        ax.plot([z0, z0 + 5.2], [-2.6, -2.6], color="0.5", lw=0.6)
        label(ax, z0 + 2.6, 1.25, "PSF = [G_α + η G_β]/(1 + η)", fontsize=8.5)
        label(ax, z0 + 3.0, 0.6, "forward peak", fontsize=8, ha="left")
        label(ax, z0 + 4.35, -1.3, "backscatter\nshoulder η", fontsize=8, ha="left")
        label(ax, z0 + 2.6, -2.8, "distance r from the beam (dose on a log scale)", fontsize=8, va="top")
        _finish(ax, (-3.3, 9.6), (-3.1, 1.8), title)
    elif kind == "corners":
        def outline(P, **kw):
            P = np.vstack([P, P[:1]])
            ax.plot(P[:, 0], P[:, 1], **kw)

        def rounded_rect(x0, y0, a, b, r, n=12):
            pts = []
            for cx, cy, a0 in ((x0 + a/2 - r, y0 + b/2 - r, 0), (x0 - a/2 + r, y0 + b/2 - r, 90),
                               (x0 - a/2 + r, y0 - b/2 + r, 180), (x0 + a/2 - r, y0 - b/2 + r, 270)):
                t = np.radians(a0 + np.linspace(0, 90, n))
                pts.extend(np.column_stack([cx + r*np.cos(t), cy + r*np.sin(t)]))
            return np.array(pts)

        # a line end
        ax.add_patch(mp.Rectangle((-0.4, -1.8), 0.8, 3.4, facecolor="0.88", edgecolor="0.6", lw=0.6))
        P = rounded_rect(0.0, -0.13, 0.8, 3.2, 0.3)
        outline(P, color=C["red"], lw=1.6)
        label(ax, 0.0, 2.05, "line end: rounded,\npulls back", fontsize=8)
        # an L shape
        L = np.array([[1.5, -1.8], [3.9, -1.8], [3.9, -1.0], [2.3, -1.0], [2.3, 1.6], [1.5, 1.6]])
        ax.add_patch(mp.Polygon(L, facecolor="0.88", edgecolor="0.6", lw=0.6))
        t = np.linspace(0, 1, 200)
        # made: convex corners cut, the concave corner filled (a sketch, not a simulation)
        made = []
        for k in range(len(L)):
            A, B, Cc = L[k - 1], L[k], L[(k + 1) % len(L)]
            u, v = (B - A)/np.linalg.norm(B - A), (Cc - B)/np.linalg.norm(Cc - B)
            r = 0.28
            T1, T2 = B - r*u, B + r*v
            c = T1 + r*v
            a1 = np.arctan2(*(T1 - c)[::-1])
            da = (np.arctan2(*(T2 - c)[::-1]) - a1 + np.pi) % (2*np.pi) - np.pi
            aa = a1 + da*np.linspace(0, 1, 10)
            made.extend(np.column_stack([c[0] + r*np.cos(aa), c[1] + r*np.sin(aa)]))
        outline(np.array(made), color=C["red"], lw=1.6)
        label(ax, 3.2, 1.35, "L: outer corners cut,\ninner corner filled", fontsize=8)
        ax.annotate("", (2.3 + 0.08, -1.0 + 0.08), (2.85, -0.45),
                    arrowprops=dict(arrowstyle="-|>", color="0.2", lw=0.8))
        label(ax, 2.9, -0.4, "fill", fontsize=8, ha="left")
        # a contact
        ax.add_patch(mp.Rectangle((4.8, -0.45), 0.9, 0.9, facecolor="0.88", edgecolor="0.6", lw=0.6))
        P = rounded_rect(5.25, 0.0, 0.88, 0.88, 0.38)
        outline(P, color=C["red"], lw=1.6)
        label(ax, 5.25, 0.85, "small contact:\nnearly round,\nless area", fontsize=8, va="bottom")
        # a corner in detail
        z0, y0, s_, R = 7.0, -1.6, 2.4, 1.1
        ax.add_patch(mp.Rectangle((z0, y0), s_, s_, facecolor="0.88", edgecolor="0.6", lw=0.6))
        c = np.array([z0 + s_ - R, y0 + s_ - R])
        t = np.linspace(np.pi/2, 0, 40)
        arc = np.column_stack([c[0] + R*np.cos(t), c[1] + R*np.sin(t)])
        P = np.vstack([[z0, y0 + s_], arc, [z0 + s_, y0]])
        ax.plot(P[:, 0], P[:, 1], color=C["red"], lw=1.6)
        corner = np.array([z0 + s_, y0 + s_])
        on_arc = c + R*np.array([1, 1])/np.sqrt(2)
        ax.plot([corner[0], on_arc[0]], [corner[1], on_arc[1]], color="0.15", lw=1.0)
        label(ax, corner[0] + 0.05, corner[1] + 0.1, "pullback 0.77σ", fontsize=8, ha="left")
        q = c + R*np.array([np.cos(np.radians(20)), np.sin(np.radians(20))])
        ax.plot([c[0], q[0]], [c[1], q[1]], color="0.15", lw=0.8, ls="--")
        ax.plot(*c, "o", color="0.15", ms=2.5)
        label(ax, c[0] - 0.1, c[1] - 0.2, "equivalent radius 1.86σ", fontsize=8, ha="center", va="top")
        label(ax, z0 + 1.2, y0 - 0.3, "a corner: blur σ", fontsize=8, va="top")
        ax.plot([], [], color="0.6", lw=4, label="drawn")
        ax.plot([], [], color=C["red"], lw=1.6, label="made")
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        _finish(ax, (-0.8, 10.6), (-2.3, 2.6), title)
    elif kind == "chain":
        boxes = [(0.0, "drawn CD", "layout"), (2.6, "made mask CD", "writer: blur, PEC,\nlinearity, corners"),
                 (5.2, "mask CD error\nmap", "signature, loading,\nrandom"), (7.8, "wafer CD", "4x projection:\n× MEEF")]
        for z, top, bottom in boxes:
            ax.add_patch(mp.FancyBboxPatch((z, -0.4), 1.9, 0.8, boxstyle="round,pad=0.05",
                                           facecolor="#eef4fa", edgecolor=EDGE, lw=0.8))
            label(ax, z + 0.95, 0.0, top, fontsize=8.5)
            label(ax, z + 0.95, -0.7, bottom, fontsize=8, va="top", color="0.35")
        for z in (1.95, 4.55, 7.15):
            arrow(ax, z, 0.0, z + 0.6, 0.0, color="0.4")
        # small field maps: mask and wafer, same pattern, wafer scaled by the MEEF
        x, y = np.meshgrid(np.linspace(-1, 1, 40), np.linspace(-1, 1, 50))
        f = 0.3*(x**2 + y**2) + 0.15*np.sin(3*x + 1)*np.cos(2*y)
        for z, scale, text in ((5.35, 1.0, "mask: δCD"), (7.95, 3.0, "wafer: MEEF × δCD")):
            ax.imshow(scale*(f - f.mean()), extent=(z, z + 1.6, 1.0, 2.6), cmap="RdBu_r", vmin=-1.0,
                      vmax=1.0, origin="lower", zorder=2)
            label(ax, z + 0.8, 2.75, text, fontsize=8, va="bottom")
        label(ax, 1.5, 1.8, "lines: MEEF ≈ 1–2\ncontacts: MEEF ≈ 4–5", fontsize=8.5, color=C["red"])
        _finish(ax, (-0.3, 10.0), (-1.6, 3.2), title)
    elif kind == "alt_psm":
        w, gap = 3.0, 0.7
        # 1: chrome openings written and etched; 2: second write over the shifter; 3: quartz etch
        z0 = 0.0
        blank(z0, w, [(0, 0.6), (1.2, 1.8), (2.4, w)], [])
        label(ax, z0 + 0.9, 0.45, "0°", fontsize=8)
        label(ax, z0 + 2.1, 0.45, "180°", fontsize=8)
        label(ax, z0 + w/2, -0.95, "1  first write: all openings\nin the chrome", fontsize=8, va="top")
        z0 = w + gap
        blank(z0, w, [(0, 0.6), (1.2, 1.8), (2.4, w)], [(0, 1.5), (2.7, w)])
        for zz in (z0 + 1.75, z0 + 2.1, z0 + 2.45):
            arrow(ax, zz, 1.3, zz, 0.55, color=EBEAM, lw=1.2)
        ax.annotate("", (z0 + 1.5, 0.62), (z0 + 2.7, 0.62),
                    arrowprops=dict(arrowstyle="<->", color="0.2", lw=0.7))
        label(ax, z0 + 2.75, 0.95, "oversized:\nchrome sets the CD", fontsize=7.5, ha="left")
        label(ax, z0 + w/2, -0.95, "2  second write: resist opened\nover the shifter (oversized)",
              fontsize=8, va="top")
        z0 = 2*(w + gap)
        ax.add_patch(mp.Rectangle((z0, -0.7), w, 0.7, facecolor=QUARTZ, edgecolor=EDGE, lw=0.7))
        ax.add_patch(mp.Rectangle((z0 + 1.8, -0.4), 0.6, 0.4, facecolor="white", edgecolor=EDGE, lw=0.7))
        for a, b in ((0, 0.6), (1.2, 1.8), (2.4, w)):
            ax.add_patch(mp.Rectangle((z0 + a, 0), b - a, 0.14, facecolor=CHROME, edgecolor="0.2", lw=0.5))
        ax.annotate("", (z0 + 2.55, 0.0), (z0 + 2.55, -0.4),
                    arrowprops=dict(arrowstyle="<->", color=C["red"], lw=0.8))
        label(ax, z0 + 2.6, -0.2, "depth d:\nphase error", fontsize=8, ha="left", color=C["red"])
        ax.annotate("", (z0 + 1.82, -0.25), (z0 + 1.2, -0.45), arrowprops=dict(arrowstyle="-|>", color=C["red"], lw=0.8))
        label(ax, z0 + 1.15, -0.5, "trench CD,\nundercut", fontsize=7.5, ha="right", color=C["red"])
        label(ax, z0 + w/2, -0.95, "3  quartz etch, strip:\n180° spaces", fontsize=8, va="top")
        for k in range(2):
            arrow(ax, (k + 1)*w + k*gap + 0.08, 0.0, (k + 1)*(w + gap) - 0.08, 0.0, color="0.5")
        _finish(ax, (-0.2, 3*w + 2*gap + 1.0), (-1.9, 1.6), title)
    else:
        raise ValueError("kind must be 'process', 'scattering', 'corners', 'chain' or 'alt_psm'")


def _surface_hits(h_fun, dh_fun, z0, y, d=np.array([1.0, 0.0]), n1=1.5, n2=1.0):
    """Ray (z0, y) along d meets z = h_fun(y) (fixed point iteration);
    returns the hit point, the unit normal (towards -z) and the refracted
    direction."""
    p = np.array([z0, y], dtype=float)
    s = 0.0
    for _ in range(50):
        q = p + s*d
        s = s + (h_fun(q[1]) - q[0])/(d[0] - dh_fun(q[1])*d[1])
    q = p + s*d
    nrm = np.array([-1.0, dh_fun(q[1])])
    nrm = nrm/np.linalg.norm(nrm)
    k = 1 - (n1/n2)**2*(1 - np.dot(nrm, d)**2)
    d2 = _refract(d, nrm, n1, n2) if k > 0 else None
    return q, nrm, d2


def lpia_principle(ax, kind="lpia", title=None):
    """Sketch of a structured interface (glass on the left, air on the
    right, light along z) in the thin element approximation (kind="tea":
    the rays cross the profile straight and get its optical thickness as a
    phase in one plane) or in the local plane interface approximation
    (kind="lpia": every local plane wave is refracted at the tangent plane
    where it meets the surface, with the Fresnel coefficients of that
    plane, and goes straight on to an output plane behind the profile).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"lpia", "tea"}, optional
    title : str, optional
    """

    mpatches = _patches()
    P, d = 2.0, 0.55
    h_fun = lambda y: d/2*(1 + np.cos(2*np.pi*y/P))
    dh_fun = lambda y: -d/2*2*np.pi/P*np.sin(2*np.pi*y/P)
    ys = np.linspace(-2.1, 2.1, 300)
    z_in, z_out, z_end = -1.6, d + 0.05, 2.3
    poly = np.r_[np.c_[np.full(2, z_in - 0.4), [-2.1, 2.1]][::-1], np.c_[h_fun(ys), ys]]
    poly = np.r_[np.c_[h_fun(ys), ys], [[z_in - 0.4, 2.1], [z_in - 0.4, -2.1]]]
    ax.add_patch(mpatches.Polygon(poly, closed=True, facecolor=GLASS, edgecolor="none", zorder=1))
    ax.plot(h_fun(ys), ys, color=EDGE, lw=1.6, zorder=3)
    label(ax, z_in - 0.15, -2.35, "glass, $n$", fontsize=9, ha="left")
    label(ax, 1.9, -2.35, "air", fontsize=9)
    y_rays = np.linspace(-1.75, 1.75, 9)
    if kind == "tea":
        ax.plot([0.0, 0.0], [-2.1, 2.1], color=FIELD_COLOR, lw=2.2, zorder=4)
        label(ax, -0.2, 2.35, "one plane:\n$t = e^{ik_0(n-1)h}$", fontsize=8, color=FIELD_COLOR,
              va="bottom")
        for y in y_rays:
            ax.plot([z_in, z_end - 0.1], [y, y], color=RAY_COLOR, lw=1.0, zorder=3)
            ax.annotate("", xy=(z_end, y), xytext=(z_in, y),
                        arrowprops=dict(arrowstyle="-|>", color=RAY_COLOR, lw=1.0), zorder=3)
        label(ax, 1.45, -2.65, "no deflection,\nno angle dependence", fontsize=8, color="0.35",
              va="top")
    else:
        for y in y_rays:
            q, nrm, d2 = _surface_hits(h_fun, dh_fun, z_in, y)
            t = np.array([-nrm[1], nrm[0]])
            ax.plot([q[0] - 0.35*t[0], q[0] + 0.35*t[0]], [q[1] - 0.35*t[1], q[1] + 0.35*t[1]],
                    color="0.25", lw=1.6, zorder=4)
            ax.plot([z_in, q[0]], [y, y], color=RAY_COLOR, lw=1.0, zorder=3)
            s = (z_end - q[0])/d2[0]
            ax.annotate("", xy=q + s*d2, xytext=q,
                        arrowprops=dict(arrowstyle="-|>", color=RAY_COLOR, lw=1.0), zorder=3)
        ax.plot([z_out, z_out], [-2.1, 2.1], color="0.35", lw=1.0, ls="--", zorder=2)
        label(ax, z_out + 0.05, 2.35, "output plane:\nray field summation", fontsize=8,
              va="bottom", ha="left", color="0.3")
        label(ax, -0.9, 2.35, "tangent planes:\nSnell, $t_s$, $t_p$", fontsize=8, va="bottom",
              color="0.25")
    ax.plot([z_in, z_in], [-2.1, 2.1], color="0.55", lw=0.8, ls=":", zorder=2)
    label(ax, z_in, -2.6, "input field", fontsize=8, color="0.4")
    _finish(ax, (z_in - 0.45, z_end + 0.15), (-2.8, 3.05), title)


def lpia_output_plane(ax, plane="behind", title=None):
    """Sketch of a strongly focusing interface (glass on the left) and two
    choices of the output plane of the LPIA step. plane="behind": the
    refracted rays are carried geometrically to a plane behind the surface
    and cross on the way (geometrical optics fails at the caustic).
    plane="input": the transmitted field is carried back to the input plane
    (virtual rays that diverge backwards, nothing crosses), and the
    spectrum of plane waves takes it forward through the caustic.

    Parameters
    ----------
    ax : matplotlib Axes
    plane : {"behind", "input"}, optional
    title : str, optional
    """

    mpatches = _patches()
    R, n = 1.6, 1.5
    z_in = 0.0
    zc = z_in + 0.25
    h_fun = lambda y: zc + np.sqrt(np.maximum(R**2 - y**2, 0.0))
    dh_fun = lambda y: -y/np.sqrt(np.maximum(R**2 - y**2, 1E-9))
    ys = np.linspace(-1.35, 1.35, 200)
    poly = np.r_[np.c_[h_fun(ys), ys], [[z_in - 0.3, 1.35], [z_in - 0.3, -1.35]]]
    ax.add_patch(mpatches.Polygon(poly, closed=True, facecolor=GLASS, edgecolor="none", zorder=1))
    ax.plot(h_fun(ys), ys, color=EDGE, lw=1.6, zorder=3)
    z_v = zc + R
    rays = []
    for y in np.linspace(-0.9, 0.9, 9):
        q, nrm, d2 = _surface_hits(h_fun, dh_fun, z_in, y, n1=n, n2=1.0)
        rays.append((y, q, d2))
        ax.plot([z_in, q[0]], [y, y], color=RAY_COLOR, lw=1.0, zorder=3)
    if plane == "behind":
        z_o = z_v + 2.0
        for y, q, d2 in rays:
            s = (z_o - q[0])/d2[0]
            ax.plot([q[0], q[0] + s*d2[0]], [q[1], q[1] + s*d2[1]], color=RAY_COLOR, lw=1.0,
                    zorder=3)
        ax.plot([z_o, z_o], [-1.5, 1.5], color="0.35", lw=1.2, ls="--", zorder=4)
        label(ax, z_o, 1.75, "output plane", fontsize=8, color="0.3")
        # where the outermost rays cross the axis
        y, q, d2 = rays[0]
        s = -q[1]/d2[1]
        zx = q[0] + s*d2[0]
        ax.plot(zx, 0.0, "x", color=STRAY, ms=9, mew=2, zorder=5)
        label(ax, zx, -1.75, "rays cross:\ngeometrical optics fails", fontsize=8, color=STRAY,
              va="top")
        z_lim = z_o + 0.4
    else:
        z_o = z_in
        for y, q, d2 in rays:
            s = (z_o - q[0])/d2[0]
            ax.plot([q[0], q[0] + s*d2[0]], [q[1], q[1] + s*d2[1]], color=RAY_COLOR, lw=0.9,
                    ls=":", zorder=3)
            ax.plot([q[0], q[0] + 0.35/d2[0]*d2[0]], [q[1], q[1] + 0.35/d2[0]*d2[1]],
                    color=RAY_COLOR, lw=1.0, zorder=3)
        ax.add_patch(mpatches.Rectangle((z_o, -1.5), z_v + 2.4 - z_o, 3.0, facecolor=WAVE_COLOR,
                                        alpha=0.08, edgecolor="none", zorder=0))
        ax.plot([z_o, z_o], [-1.5, 1.5], color="0.35", lw=1.2, ls="--", zorder=4)
        label(ax, z_o, 1.75, "output plane = input plane\n(virtual rays, dotted)", fontsize=8,
              color="0.3", va="bottom")
        label(ax, z_v + 1.3, -1.75, "Propagate (spectrum of plane\nwaves) through the caustic",
              fontsize=8, color=WAVE_COLOR, va="top")
        z_lim = z_v + 2.4
    label(ax, z_in + 0.3, -1.2, "glass", fontsize=8, ha="left")
    _finish(ax, (z_in - 0.35, z_lim), (-2.45, 2.35), title)


def rod_lens_lpia_chain(ax, title=None):
    """Sketch of the LPIA chain through a dielectric rod: the front surface
    (LocalPlaneInterface, output plane just behind it), the spectrum of
    plane waves through the glass to the axis, the back surface with its
    output plane back on the axis, and the spectrum of plane waves through
    the focus to the observation plane.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    a, n = 1.0, 1.5
    t = np.linspace(0, 2*np.pi, 200)
    ax.add_patch(mpatches.Polygon(np.c_[a*np.cos(t), a*np.sin(t)], closed=True,
                                  facecolor=GLASS, edgecolor=EDGE, lw=1.2, zorder=2))
    z_obs = 2.1
    for h in np.linspace(-0.6, 0.6, 9):
        z1 = -np.sqrt(a**2 - h**2)
        p1 = np.array([z1, h])
        d1 = _refract(np.array([1.0, 0.0]), p1/a, 1.0, n)
        s = -2*np.dot(p1, d1)
        p2 = p1 + s*d1
        d2 = _refract(d1, -p2/a, n, 1.0)
        s3 = (z_obs - p2[0])/d2[0]
        ax.plot([-1.6, z1], [h, h], color=RAY_COLOR, lw=0.9, zorder=3)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=RAY_COLOR, lw=0.9, zorder=3)
        ax.plot([p2[0], p2[0] + s3*d2[0]], [p2[1], p2[1] + s3*d2[1]], color=RAY_COLOR, lw=0.9,
                zorder=3)
    z_f1 = -np.sqrt(a**2 - 0.6**2)
    for z, text in ((-a, "input\n$z=-a$"), (z_f1 + 0.02, None), (0.0, "axis"),
                    (z_obs, "observation\nplane")):
        ax.plot([z, z], [-1.25, 1.25], color="0.4", lw=1.0, ls="--", zorder=4)
        if text:
            label(ax, z, -1.35, text, fontsize=8, va="top", color="0.3")
    ax.add_patch(mpatches.Rectangle((z_f1 + 0.02, -1.25), -z_f1 - 0.02, 2.5, facecolor=WAVE_COLOR,
                                    alpha=0.10, edgecolor="none", zorder=1))
    ax.add_patch(mpatches.Rectangle((0.0, -1.25), z_obs, 2.5, facecolor=WAVE_COLOR, alpha=0.06,
                                    edgecolor="none", zorder=0))
    y_box = 1.75
    boxes = ((-1.0, 0.6, "LPIA\nfront", RAY_COLOR), (-0.35, 0.45, "SPW", WAVE_COLOR),
             (0.55, 0.6, "LPIA\nback", RAY_COLOR), (1.6, 0.45, "SPW", WAVE_COLOR))
    for z, w, text, color in boxes:
        _operator_box(ax, z, y_box, text, color, width=w, height=0.5, fontsize=8)
    for (z0, w0, _, _), (z1, w1, _, _) in zip(boxes[:-1], boxes[1:]):
        ax.annotate("", xy=(z1 - w1/2 - 0.02, y_box), xytext=(z0 + w0/2 + 0.02, y_box),
                    arrowprops=dict(arrowstyle="-|>", color="0.4", lw=0.8), zorder=6)
    _finish(ax, (-1.65, 2.6), (-2.0, 2.15), title)


def plano_convex_orientation(ax, face="front", title=None):
    """Sketch of a plano-convex lens focusing a collimated beam, with the
    curved face towards the light (face="front", the refraction shared by
    both faces, little spherical aberration) or behind (face="back", all
    the refraction at the curved face, the marginal rays focus much
    shorter). Rays are traced exactly.

    Parameters
    ----------
    ax : matplotlib Axes
    face : {"front", "back"}, optional
    title : str, optional
    """

    mpatches = _patches()
    R, n, half, base = 2.0, 1.5, 1.0, 0.08
    sag = R - np.sqrt(R**2 - half**2)
    t_c = sag + base
    ys = np.linspace(-half, half, 200)
    if face == "front":
        curve = np.c_[R - np.sqrt(R**2 - ys**2), ys]
        poly = np.r_[curve, [[t_c, half], [t_c, -half]]]
        surfaces = [("sphere", 0.0), ("plane", t_c)]
    else:
        curve = np.c_[t_c - (R - np.sqrt(R**2 - ys**2)), ys]
        poly = np.r_[[[0.0, -half], [0.0, half]], curve[::-1]]
        surfaces = [("plane", 0.0), ("sphere", t_c)]
    ax.add_patch(mpatches.Polygon(poly, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1.2,
                                  zorder=2))
    f = R/(n - 1)
    z_end = t_c + f + 0.8
    for y in np.linspace(-0.9, 0.9, 11):
        p, d = np.array([-0.8, y]), np.array([1.0, 0.0])
        pts = [p]
        media = [(1.0, n), (n, 1.0)]
        for (kind, z_s), (n1, n2) in zip(surfaces, media):
            if kind == "plane":
                s = (z_s - p[0])/d[0]
                q = p + s*d
                nrm = np.array([-1.0, 0.0])
            else:
                # sphere with its vertex at z_s, convex towards the light
                # (front) or towards the image (back)
                c = np.array([z_s + R, 0.0]) if face == "front" else np.array([z_s - R, 0.0])
                o = p - c
                b = np.dot(o, d)
                disc = b**2 - (np.dot(o, o) - R**2)
                s = -b - np.sqrt(disc) if face == "front" else -b + np.sqrt(disc)
                q = p + s*d
                nrm = (q - c)/R
                if np.dot(nrm, d) > 0:
                    nrm = -nrm
            d = _refract(d, nrm, n1, n2)
            p = q
            pts.append(p)
        s = (z_end - p[0])/d[0]
        pts.append(p + s*d)
        pts = np.array(pts)
        marginal = abs(y) > 0.8
        ax.plot(pts[:, 0], pts[:, 1], color=STRAY if marginal else RAY_COLOR, lw=0.9, zorder=3)
        if marginal and y < 0:
            z_m = p[0] - p[1]*d[0]/d[1]          # where the marginal ray crosses the axis
    ax.plot(z_m, 0.0, "x", color=STRAY, ms=7, mew=1.8, zorder=5)
    ax.plot([z_m, z_m], [0.08, 0.95], color=STRAY, lw=0.6, zorder=1)
    label(ax, z_m, 1.0, "marginal\nfocus", fontsize=8, va="bottom", color=STRAY)
    z_f = t_c + (f - t_c/n if face == "front" else f)    # paraxial back focal distance
    ax.plot([z_f, z_f], [-0.9, 0.9], color="0.45", lw=0.8, ls=":", zorder=1)
    label(ax, z_f, -1.05, "paraxial focus", fontsize=8, va="top", color="0.35")
    label(ax, 0.3, 1.45, "curved face towards the light" if face == "front"
          else "flat face towards the light", fontsize=9, va="bottom")
    _finish(ax, (-0.85, z_end + 0.05), (-1.35, 1.85), title)


def relief_grating_orders(ax, kind="sinusoidal", title=None):
    """Sketch of a surface relief grating etched into glass (light from the
    glass at normal incidence) and its transmitted orders: a sinusoidal
    profile (several orders) or a blazed sawtooth of depth lambda/(n - 1)
    (ideally all light in order +1).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"sinusoidal", "blazed"}, optional
    title : str, optional
    """

    mpatches = _patches()
    P, d = 1.0, 0.35
    ys = np.linspace(-2.0, 2.0, 600)
    if kind == "blazed":
        prof = d*np.mod(ys + 2.0, P)/P
    else:
        prof = d/2*(1 + np.cos(2*np.pi*ys/P))
    poly = np.r_[np.c_[prof, ys], [[-1.6, 2.0], [-1.6, -2.0]]]
    ax.add_patch(mpatches.Polygon(poly, closed=True, facecolor=GLASS, edgecolor="none", zorder=1))
    ax.plot(prof, ys, color=EDGE, lw=1.4, zorder=3)
    for y in np.linspace(-1.5, 1.5, 7):
        ax.plot([-1.5, -0.32], [y, y], color=RAY_COLOR, lw=0.9)
        ax.annotate("", xy=(-0.25, y), xytext=(-1.5, y),
                    arrowprops=dict(arrowstyle="-|>", color=RAY_COLOR, lw=0.9))
    label(ax, -1.05, -2.25, "plane wave\nin the glass", fontsize=8, va="top")
    orders = (-1, 0, 1, 2) if kind == "sinusoidal" else (1,)
    widths = {-1: 1.6, 0: 0.8, 1: 1.6, 2: 1.2} if kind == "sinusoidal" else {1: 2.6}
    sin1 = 0.35
    for m in orders:
        s = m*sin1
        c = np.sqrt(1 - s**2)
        ax.plot([d + 0.3, d + 0.3 + 1.8*c], [0.0, 1.8*s], color=WAVE_COLOR, lw=widths[m])
        ax.annotate("", xy=(d + 0.3 + 1.9*c, 1.9*s), xytext=(d + 0.3, 0.0),
                    arrowprops=dict(arrowstyle="-|>", color=WAVE_COLOR, lw=widths[m]))
        label(ax, d + 0.3 + 2.15*c, 2.15*s, "{:+d}".format(m) if m else "0", fontsize=9,
              color=WAVE_COLOR)
    label(ax, 0.17, 2.2, "period $\\Lambda$, depth $d$", fontsize=8, va="bottom")
    label(ax, 2.0, -2.25, "transmitted orders\n$\\sin\\theta_m = m\\lambda/\\Lambda$", fontsize=8,
          va="top", color=WAVE_COLOR)
    _finish(ax, (-1.65, 2.9), (-2.85, 2.6), title)


def polishing_layout(ax, kind="tool", title=None):
    """Sketches of sub-aperture polishing and the errors it leaves (all
    proportions exaggerated).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"tool", "paths", "ripple", "edge"}, optional
        "tool": a bonnet tool on a spindle polishes an asphere in a small
        contact spot whose removal profile is the tool influence function
        (TIF). "paths": raster and spiral tool paths in a top view of the
        surface, with the pitch p. "ripple": the removal of neighbouring
        tracks (Gaussian TIF of width w, pitch p) adds up to a mean removal
        with a periodic residual. "edge": a tool that overhangs the rim
        presses harder on the remaining contact area and turns the edge
        down.
    title : str, optional
    """

    mpatches = _patches()
    tool_color, removal_color = "#e0a000", "#c0392b"
    if kind == "tool":
        z = np.linspace(-2.6, 2.6, 300)
        top = 1.0 - 0.11*z**2
        ax.add_patch(mpatches.Polygon(np.r_[np.c_[z, top], [[2.6, -0.4], [-2.6, -0.4]]], closed=True,
                                      facecolor=GLASS, edgecolor=EDGE, lw=1.2, zorder=2))
        z0 = 0.9
        y0 = 1.0 - 0.11*z0**2
        nz, ny = 0.22*z0, 1.0
        nn = np.hypot(nz, ny)
        nz, ny = nz/nn, ny/nn
        rb = 0.55
        cz, cy = z0 + rb*nz, y0 + rb*ny
        ax.add_patch(mpatches.Circle((cz, cy), rb, facecolor=tool_color, edgecolor="0.3", lw=1,
                                     zorder=4))
        # spindle, tilted by the precession angle against the local normal
        a = np.radians(20.0)
        sz, sy = nz*np.cos(a) - ny*np.sin(a), nz*np.sin(a) + ny*np.cos(a)
        ax.plot([cz, cz + 1.4*sz], [cy, cy + 1.4*sy], color="0.3", lw=7, solid_capstyle="butt",
                zorder=3)
        label(ax, cz + 1.55*sz + 0.1, cy + 1.55*sy, "spindle (precessed)", fontsize=8, ha="left")
        label(ax, cz + 0.75, cy - 0.05, "bonnet", fontsize=8, ha="left")
        # contact spot
        zz = np.linspace(z0 - 0.3, z0 + 0.3, 40)
        ax.plot(zz, 1.0 - 0.11*zz**2 - 0.015, color=removal_color, lw=3, zorder=5)
        arrow(ax, z0 - 0.7, y0 + 0.45, z0 - 1.9, y0 + 0.45 + 0.11*(z0**2 - (z0 - 1.2)**2),
              color="0.25", text="traverse along\nthe tool path", text_pos=(z0 - 1.6, y0 + 1.0),
              fontsize=8)
        # TIF below the part
        u = np.linspace(-0.9, 0.9, 200)
        ax.plot(z0 + u, -0.75 - 0.45*np.exp(-u**2/(2*0.22**2)), color=removal_color, lw=1.4)
        ax.plot(z0 + u, -0.75 + 0*u, color="0.5", lw=0.6)
        label(ax, z0 + 1.05, -1.0, "removal profile of the spot\n(tool influence function,\n"
              "FWHM $w$)", fontsize=8, ha="left", color=removal_color)
        label(ax, -1.6, 0.25, "asphere", fontsize=9)
        _finish(ax, (-2.8, 4.0), (-1.5, 3.4), title)
    elif kind == "paths":
        t = np.linspace(0, 2*np.pi, 200)
        for zc, name in ((-1.4, "raster"), (1.4, "spiral")):
            ax.add_patch(mpatches.Circle((zc, 0), 1.15, facecolor=GLASS, edgecolor=EDGE, lw=1.2))
            if name == "raster":
                ys = np.arange(-1.05, 1.06, 0.15)
                pts = []
                for k, y in enumerate(ys):
                    h = np.sqrt(max(1.15**2 - y**2, 0)) - 0.05
                    seg = [(zc - h, y), (zc + h, y)]
                    pts += seg if k % 2 == 0 else seg[::-1]
                pts = np.array(pts)
                ax.plot(pts[:, 0], pts[:, 1], color=tool_color, lw=1.1)
                arrow(ax, zc + 1.3, ys[6], zc + 1.3, ys[7], color="0.2", style="<|-|>")
                label(ax, zc + 1.45, 0.5*(ys[6] + ys[7]), "$p$", fontsize=9, ha="left")
            else:
                th = np.linspace(0, 7*2*np.pi, 1500)
                r = 1.1*(1 - th/th[-1])
                ax.plot(zc + r*np.cos(th), r*np.sin(th), color=tool_color, lw=1.1)
                arrow(ax, zc + 0.943, 0.0, zc + 1.1, 0.0, color="0.2", style="<|-|>")
                label(ax, zc + 1.02, 0.12, "$p$", fontsize=9, va="bottom")
            label(ax, zc, -1.35, name, fontsize=9, va="top")
        _finish(ax, (-2.8, 3.0), (-1.7, 1.35), title)
    elif kind == "ripple":
        p, w = 1.0, 0.9
        s = w/(2*np.sqrt(2*np.log(2)))
        x = np.linspace(-3.2, 3.2, 800)
        total = 0*x
        for k in range(-6, 7):
            g = 0.55*np.exp(-(x - k*p)**2/(2*s**2))
            total += g
            if abs(k) <= 2:
                ax.plot(x, -g, color=removal_color, lw=0.8, ls="--")
        mean = total[(x > -2) & (x < 2)].mean()
        ax.plot(x, 0*x, color="0.5", lw=0.8)
        ax.plot(x, -total, color=EDGE, lw=1.8)
        ax.plot(x, -mean + 0*x, color="0.4", lw=0.8, ls=":")
        label(ax, -3.3, 0.12, "surface before", fontsize=8, ha="left", va="bottom")
        label(ax, 3.3, -mean - 0.12, "mean removal $D$", fontsize=8, ha="right", va="top")
        label(ax, -3.3, -1.6, "after: ripple $\\propto 2D\\,e^{-2\\pi^2 s^2/p^2}$, "
              "$s = w/2.355$", fontsize=8, ha="left", color=EDGE)
        arrow(ax, 0, 0.35, p, 0.35, color="0.2", style="<|-|>", text="$p$", text_pos=(0.5*p, 0.5),
              fontsize=9)
        label(ax, -2.1, -0.75, "one track\n(TIF across it)", fontsize=8, color=removal_color)
        _finish(ax, (-3.4, 3.4), (-1.8, 0.75), title)
    elif kind == "edge":
        ax.add_patch(mpatches.Rectangle((-2.5, -0.8), 4.0, 0.8, facecolor=GLASS, edgecolor="none"))
        z = np.linspace(-2.5, 1.5, 300)
        prof = -0.22*np.clip((z - 0.5)/1.0, 0, None)**2
        ax.plot(z, prof, color=EDGE, lw=1.6)
        ax.plot([1.5, 1.5], [prof[-1], -0.8], color=EDGE, lw=1.2)
        ax.plot(z[z > 0.4], 0*z[z > 0.4], color="0.5", lw=0.8, ls=":")
        ax.add_patch(mpatches.Rectangle((0.3, 0.05), 2.0, 0.3, facecolor=tool_color, edgecolor="0.3",
                                        lw=1, alpha=0.9))
        label(ax, 1.3, 0.55, "tool overhangs the rim", fontsize=8)
        for zp in np.linspace(0.45, 1.4, 6):
            hgt = 0.12 + 0.45*((zp - 0.4)/1.0)**3
            y_top = -0.22*max(zp - 0.5, 0)**2
            arrow(ax, zp, y_top, zp, y_top - hgt, color=removal_color)
        label(ax, 0.2, -0.45, "pressure rises\ntowards the edge", fontsize=8, color=removal_color,
              ha="right")
        label(ax, 1.65, -0.35, "turned-\ndown\nedge", fontsize=8, ha="left", color=EDGE)
        _finish(ax, (-2.6, 2.6), (-1.0, 0.9), title)
    else:
        raise ValueError("kind must be 'tool', 'paths', 'ripple' or 'edge'.")


# ---------------------------------------------------------------------------
# notebook 461 (source models in field tracing) and
# notebook 701 (laser resonator modes)
# ---------------------------------------------------------------------------

_MODE_COLORS = ("#2a7ab9", "#5aa469", "#d6604d")


def _hg(n, xi):
    """Hermite-Gaussian function of order n (unnormalized, peak about 1)."""

    h = [np.ones_like(xi), 2*xi]
    for k in range(1, n):
        h.append(2*xi*h[k] - 2*k*h[k - 1])
    u = h[n]*np.exp(-xi**2/2)
    return u/np.abs(u).max()


def _profile(ax, z, y, s, values, width, height, color, lw=1.2, ls="-", baseline=True,
             zorder=5):
    """A transverse profile drawn sideways: z + width*values(s), y + height*s."""

    if baseline:
        ax.plot([z, z], [y - height, y + height], color="0.75", lw=0.6, zorder=zorder - 1)
    ax.plot(z + width*values, y + height*s, color=color, lw=lw, ls=ls, zorder=zorder)


def _flow_box(ax, z, y, w, h, text, color="0.94", fontsize=8):
    ax.add_patch(_patches().FancyBboxPatch((z - w/2, y - h/2), w, h, boxstyle="round,pad=0.04",
                                           facecolor=color, edgecolor="0.35", lw=0.9, zorder=3))
    label(ax, z, y, text, fontsize=fontsize)


def mode_decomposition(ax, kind="incoherent", title=None):
    """Sketch of a source decomposed into modes that a field tracing chain
    traces one by one (notebook 461, source models in field tracing).

    - "incoherent": the coherent modes of a partially coherent beam
      (Hermite-Gaussians with the weights w_j); each is traced through the
      chain, and the detector adds the irradiances w_j abs(E_j)^2.
    - "pulse": the spectral components of a pulse at the frequencies
      omega_j; the detector adds the fields with their complex amplitudes
      a_j, and the sum is a short pulse.

    Parameters
    ----------
    ax : matplotlib Axes
    kind : str, optional
        "incoherent" or "pulse".
    title : str, optional
    """

    if kind not in ("incoherent", "pulse"):
        raise ValueError("kind must be 'incoherent' or 'pulse'.")
    rows = [1.5, 0.0, -1.5]
    s = np.linspace(-1, 1, 201)
    z_in, z_chain, z_out, z_sum = 0.0, 2.1, 3.7, 5.9
    weights = [0.6, 0.27, 0.13]
    for j, (y, col) in enumerate(zip(rows, _MODE_COLORS)):
        if kind == "incoherent":
            _profile(ax, z_in, y, s, _hg(j, 2.6*s), 0.45, 0.6, col)
            label(ax, z_in - 0.5, y, f"$E_{j}$", fontsize=9, ha="right", color=col)
            label(ax, z_in + 0.55, y + 0.62, f"$w_{j}$ = {weights[j]:.2f}", fontsize=8,
                  ha="left", color=col)
            _profile(ax, z_out, y, s, _hg(j, 3.0*s)**2, 0.55, 0.6, col)
            label(ax, z_out + 0.6, y + 0.62, f"$|E_{j}'|^2$", fontsize=8, ha="left", color=col)
        else:
            # one spectral component: a harmonic field and its oscillation in time
            _profile(ax, z_in, y, s, np.exp(-(2.2*s)**2), 0.45, 0.6, col)
            label(ax, z_in - 0.5, y, f"$\\omega_{j}$", fontsize=9, ha="right", color=col)
            t = np.linspace(-1, 1, 300)
            w_j = 7.0 + 2.2*(j - 1)
            ax.plot(z_out + 0.55*t + 0.55, y + 0.3*np.cos(w_j*np.pi*t), color=col, lw=1.0,
                    zorder=5)
            label(ax, z_out + 0.55, y + 0.62, f"$a_{j} E_{j}' e^{{-i\\omega_{j} t}}$",
                  fontsize=8, color=col)
        arrow(ax, z_in + 0.65, y, z_chain - 0.65, y, color="0.35")
        _flow_box(ax, z_chain, y, 1.1, 0.7, "chain\n(one λ)" if kind == "pulse" else "chain")
        arrow(ax, z_chain + 0.65, y, z_out - 0.15, y, color="0.35")
        arrow(ax, z_out + 1.2, y, z_sum - 0.35, 0.0 + 0.25*np.sign(y), color="0.35")
    ax.add_patch(_patches().Circle((z_sum, 0.0), 0.28, facecolor="white", edgecolor="0.2", lw=1.2,
                                   zorder=4))
    label(ax, z_sum, 0.0, "+", fontsize=14, zorder=6)
    z_res = z_sum + 0.6
    if kind == "incoherent":
        total = sum(w*_hg(j, 3.0*s)**2 for j, w in enumerate(weights))
        _profile(ax, z_res, 0.0, s, total/total.max(), 0.6, 0.9, "k", lw=1.8)
        label(ax, z_res + 0.35, -1.15, "$I = \\sum_j w_j |E_j'|^2$", fontsize=9, va="top")
        label(ax, z_in + 0.2, -2.35, "mutually incoherent modes: irradiances add",
              fontsize=9, ha="left", va="top")
    else:
        t = np.linspace(-1, 1, 400)
        env = np.exp(-(3.2*t)**2)
        ax.plot(z_res + 0.7 + 0.8*t, 0.9*env*np.cos(7*np.pi*t), color="k", lw=1.2, zorder=5)
        ax.plot(z_res + 0.7 + 0.8*t, 0.9*env, color="k", lw=0.8, ls="--", zorder=5)
        label(ax, z_res + 0.7, -1.15, "$E(t) = \\sum_j a_j E_j' e^{-i\\omega_j t}$", fontsize=9,
              va="top")
        label(ax, z_in + 0.2, -2.35, "mutually coherent frequencies: fields add",
              fontsize=9, ha="left", va="top")
    label(ax, z_in + 0.2, 2.45, "source = modes", fontsize=9, va="bottom")
    label(ax, z_chain, 2.45, "each traced\non its own", fontsize=9, va="bottom")
    label(ax, z_sum + 0.6, 2.45, "detector", fontsize=9, va="bottom")
    _finish(ax, (-1.1, z_res + 1.7), (-2.75, 3.2), title)


def multimode_fibre(ax, M2=2.0, title=None):
    """Sketch of a multimode laser beam focused into a single-mode fibre
    (notebook 461, source models in field tracing).

    The beam (shaded) has the second-moment radius W and the divergence of
    M^2 times a Gaussian beam's; its fundamental mode, the embedded Gaussian
    (dashed), is narrower by sqrt(M^2) everywhere. A fibre matched to the
    focus of the embedded Gaussian takes the power of that mode and nothing
    else: the higher order modes are orthogonal to the fibre mode. The bars
    show the thermal mode powers p_n, proportional to kappa^n.

    Parameters
    ----------
    ax : matplotlib Axes
    M2 : number, optional
        Beam quality factor drawn.
    title : str, optional
    """

    P = _patches()
    m = np.sqrt(M2)
    W, f, z_l = 0.62, 2.6, 1.6
    z_f = z_l + f
    w0 = 0.09*m                                   # waist of the real beam
    z = np.linspace(z_l, z_f + 0.9, 200)
    w = np.sqrt(w0**2 + (W*(z - z_f)/f)**2)
    we = w/m
    # the beam before the lens and behind it
    band(ax, [0.0, z_l], [W, W], [0.0, z_l], [-W, -W], color=LASER, alpha=0.22, edges=False)
    band(ax, z, w, z, -w, color=LASER, alpha=0.22, edges=False)
    ax.plot([0.0, z_l], [W, W], color=LASER, lw=0.9)
    ax.plot([0.0, z_l], [-W, -W], color=LASER, lw=0.9)
    ax.plot(z, w, color=LASER, lw=0.9)
    ax.plot(z, -w, color=LASER, lw=0.9)
    for sgn in (1, -1):
        ax.plot([0.0, z_l], [sgn*W/m, sgn*W/m], color=REFERENCE, lw=1.1, ls="--", zorder=4)
        ax.plot(z, sgn*we, color=REFERENCE, lw=1.1, ls="--", zorder=4)
    lens(ax, z_l, 0.95, text="lens f", text_y=-1.05)
    # the fibre: cladding and core, the core matched to the embedded Gaussian
    ax.add_patch(P.Rectangle((z_f, -0.38), 1.6, 0.76, facecolor=CLADDING, edgecolor=FIBRE_EDGE,
                             lw=0.8, zorder=2))
    ax.add_patch(P.Rectangle((z_f, -w0/m), 1.6, 2*w0/m, facecolor="#f6d7b0", edgecolor="none",
                             zorder=2.5))
    s = np.linspace(-1, 1, 101)
    _profile(ax, z_f + 1.95, 0.0, s, np.exp(-2*(0.45*s/(w0/m))**2), 0.4, 0.45, REFERENCE,
             baseline=False)
    label(ax, z_f + 0.8, -0.5, "single-mode fibre", fontsize=8, va="top")
    label(ax, z_f + 2.15, 0.55, "fibre mode", fontsize=8, va="bottom", color=REFERENCE)
    label(ax, 0.8, W + 0.1, f"beam, radius W, $M^2$ = {M2:g}", fontsize=8, va="bottom",
          color=LASER)
    label(ax, 0.6, -W - 0.1, "embedded Gaussian (dashed),\nradius $W/\\sqrt{M^2}$", fontsize=8,
          va="top", color=REFERENCE)
    # thermal mode powers
    kappa = (M2 - 1)/(M2 + 1)
    p = (1 - kappa)*kappa**np.arange(6)
    z_b, y_b = 0.0, 1.35
    for n, pn in enumerate(p):
        ax.add_patch(P.Rectangle((z_b + 0.28*n, y_b), 0.2, 1.1*pn,
                                 facecolor=REFERENCE if n == 0 else "0.7", edgecolor="none",
                                 zorder=3))
        label(ax, z_b + 0.28*n + 0.1, y_b - 0.05, str(n), fontsize=7, va="top")
    label(ax, z_b + 1.85, y_b + 0.55, "mode powers\n$p_n \\propto \\kappa^n$", fontsize=8,
          ha="left")
    label(ax, z_f + 0.8, 1.2,
          "coupled: only $p_0 = (1-\\kappa)^2$\n" + f"= {(1 - kappa)**2:.2f} for both axes",
          fontsize=8, color=REFERENCE)
    _finish(ax, (-0.2, z_f + 2.6), (-1.45, 2.75), title)


def led_behind_collimator(ax, title=None):
    """Sketch of an LED die in the front focal plane of a collimator, and a
    screen far behind it (notebook 461, source models in field tracing).

    Every emitter of the die becomes a plane wave tilted by its height over
    the focal length, cut by the lens aperture. The emitters are mutually
    incoherent, so the screen shows the sum of the shifted copies of the
    aperture (black): the aperture convolved with the image of the die,
    without the diffraction ripples of a single emitter. Directly behind
    the lens the coherence width is about lambda f/D for a die of width D
    (van Cittert-Zernike with the distance replaced by f).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f, r, z_s = 1.6, 0.55, 5.4
    ys = [0.2, 0.0, -0.2]
    colours = [STAR, IMAGING, STAR2]
    ax.add_patch(_patches().Rectangle((-0.06, -0.24), 0.12, 0.48, facecolor="#fbe7b0",
                                      edgecolor=ILLUMINATION, lw=1, zorder=3))
    for y0, col in zip(ys, colours):
        point_source(ax, 0.0, y0, color=col, size=40)
        u = -y0/f                                       # tilt behind the lens
        top, bot = r + u*(z_s - f), -r + u*(z_s - f)
        band(ax, [f, z_s], [r, top], [f, z_s], [-r, bot], color=col, alpha=0.12, edges=False)
        for h in (r, -r):
            ax.plot([0.0, f, z_s], [y0, h, h + u*(z_s - f)], color=col, lw=0.8, alpha=0.9,
                    zorder=2)
    lens(ax, f, 0.75, text="collimator f,\naperture", text_y=-0.95)
    stop(ax, f + 0.1, 0.75, openings=((0.0, r),), width=0.05)
    ax.plot([z_s, z_s], [-1.1, 1.1], color="0.35", lw=2.5, zorder=4)
    label(ax, z_s, -1.2, "screen", va="top")
    # irradiance: the sum of the shifted aperture copies (a trapezoid)
    y = np.linspace(-1.1, 1.1, 400)
    shifts = np.linspace(-0.2, 0.2, 31)/f*(z_s - f)
    total = np.mean([(np.abs(y + d) < r).astype(float) for d in shifts], axis=0)
    for y0, col in zip(ys, colours):
        d = y0/f*(z_s - f)
        ax.plot(z_s + 0.12 + 0.3*(np.abs(y + d) < r), y, color=col, lw=0.8, zorder=5)
    ax.plot(z_s + 0.12 + 0.6*total, y, color="k", lw=1.6, zorder=6)
    label(ax, z_s + 0.5, 1.2, "one emitter (colour)\nall of them (black)", fontsize=8,
          va="bottom")
    label(ax, 0.0, -0.35, "LED die,\nwidth D", fontsize=8, va="top")
    arrow(ax, 0.0, -0.95, f - 0.1, -0.95, style="<|-|>", color="0.4", text="f",
          text_pos=(f/2, -1.03), va="top")
    label(ax, (f + z_s)/2 + 0.3, 1.15, "each emitter: a plane wave tilted by y/f", fontsize=8,
          va="bottom")
    label(ax, f, 0.85, "coherence width\n≈ λf/D", fontsize=8, va="bottom", color=STRAY)
    _finish(ax, (-0.5, z_s + 1.2), (-1.55, 1.75), title)


def young_broadband(ax, title=None):
    """Sketch of Young's double slit in broadband light
    (notebook 461, source models in field tracing). Every wavelength makes fringes with a
    period lambda L/d; they agree at the centre of the screen and drift
    apart where the path difference d y/L approaches the coherence length
    lambda^2/Delta lambda, and the sum (black) loses its visibility.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    d, L = 0.5, 4.0
    for z0 in (-1.2, -0.8, -0.4):
        ax.plot([z0, z0], [-0.9, 0.9], color="0.4", lw=1.1)
    label(ax, -0.8, -1.0, "broadband\nplane wave", fontsize=8, va="top")
    stop(ax, 0.0, 1.0, openings=((d/2 - 0.03, d/2 + 0.03),), width=0.05)
    label(ax, 0.0, 1.1, "slits, d apart", fontsize=8, va="bottom")
    ax.plot([L, L], [-1.3, 1.3], color="0.35", lw=2.5, zorder=4)
    label(ax, L, -1.4, "screen", va="top", fontsize=8)
    y_p = 1.0
    for ys in (d/2, -d/2):
        ax.plot([0.0, L], [ys, y_p], color="0.3", lw=0.8)
        ax.plot([0.0, L], [ys, 0.0], color="0.6", lw=0.6, ls=":")
    ax.plot([L], [y_p], "o", color="k", ms=4, zorder=6)
    label(ax, L - 0.1, y_p + 0.1, "OPD = d y/L", fontsize=8, ha="right", va="bottom")
    y = np.linspace(-1.3, 1.3, 600)
    lams = [0.8, 1.0, 1.25]
    cols = [_SPECTRUM["blue"], _SPECTRUM["green"], _SPECTRUM["red"]]
    period0 = 0.3
    for lam, col in zip(lams, cols):
        _fringe_curve(ax, L + 0.12, y, 0.0, period0*lam, 0.18, color=col, lw=0.7)
    lam = np.linspace(0.7, 1.4, 25)
    total = np.mean([1 + np.cos(2*np.pi*y/(period0*la)) for la in lam], axis=0)
    ax.plot(L + 0.6 + 0.2*total, y, color="k", lw=1.5, zorder=6)
    label(ax, L + 0.45, 1.45, "each λ, and the sum", fontsize=8, va="bottom")
    label(ax, L + 1.3, 0.0, "fringes\nagree", fontsize=8, ha="left")
    label(ax, L + 1.3, 1.0, "OPD ≈ λ²/Δλ:\nwashed out", fontsize=8, ha="left", color=STRAY)
    _finish(ax, (-1.5, L + 2.4), (-1.75, 1.8), title)


def _transit_profile(t, s):
    """Field amplitude after a few transits of a Fox-Li iteration: from a
    uniform start with edge ripples (t = 0) towards the smooth mode (t = 1)."""

    flat = np.ones_like(s) + 0.3*(1 - t)*np.cos(14*(1 - np.abs(s)))*np.abs(s)**6
    mode = np.cos(0.47*np.pi*s)
    return np.where(np.abs(s) <= 1, (1 - t)*flat + t*mode, 0.0)


def fox_li_unfolded(ax, transits=5, title=None):
    """Sketch of the Fox-Li iteration (notebook 701, laser resonator modes).

    Top: two plane mirrors of half width a, a distance L apart. Bottom: the
    same resonator unfolded into a row of apertures; a uniform field enters,
    each transit diffracts it and the next aperture cuts off the light that
    spills past the edge (the diffraction loss). After many transits the
    field no longer changes its shape: it is the lowest-loss mode, an
    eigenfunction of the round trip.

    Parameters
    ----------
    ax : matplotlib Axes
    transits : int, optional
        Number of transits drawn.
    title : str, optional
    """

    a, L = 0.6, 1.3
    y_top = 2.0
    # the resonator
    for z_m in (0.0, L):
        ax.plot([z_m, z_m], [y_top - a, y_top + a], color="0.25", lw=3.0, zorder=4)
    band(ax, [0.0, L], [y_top + a, y_top + a], [0.0, L], [y_top - a, y_top - a], color=LASER,
         alpha=0.15, edges=False)
    arrow(ax, -0.25, y_top - a, -0.25, y_top + a, style="<|-|>", color="0.4")
    label(ax, -0.32, y_top, "2a", fontsize=8, ha="right")
    arrow(ax, 0.0, y_top + a + 0.15, L, y_top + a + 0.15, style="<|-|>", color="0.4", text="L",
          text_pos=(L/2, y_top + a + 0.28), va="bottom")
    label(ax, L + 0.4, y_top + 0.2, "plane mirrors, Fresnel number $N = a^2/(\\lambda L)$",
          fontsize=9, ha="left")
    label(ax, L + 0.4, y_top - 0.25, "unfolded: one aperture per transit", fontsize=9,
          ha="left")
    # the unfolded row of apertures
    s = np.linspace(-1.0, 1.0, 301)
    ts = np.r_[0.0, 1 - 0.55**np.arange(1, transits)]
    for k in range(transits + 1):
        stop(ax, k*L, 1.0, openings=((0.0, a),), width=0.05)
    for k, t in enumerate(ts):
        z0 = k*L + 0.12
        prof = _transit_profile(t, s)
        ax.plot([z0, z0], [-a, a], color="0.75", lw=0.6)
        ax.plot(z0 + 0.45*prof, a*s, color=LASER, lw=1.2, zorder=5)
        if k > 0:
            for sgn in (1, -1):
                arrow(ax, k*L - 0.35, sgn*(a - 0.05), k*L - 0.05, sgn*(a + 0.28), color=STRAY,
                      lw=0.8)
    label(ax, 0.12, -1.15, "uniform\nstart", fontsize=8, va="top")
    label(ax, transits*L - L + 0.3, -1.15, "lowest-loss\nmode", fontsize=8, va="top")
    label(ax, 1.5*L, 1.1, "light spilling past the edge: diffraction loss", fontsize=8,
          color=STRAY, va="bottom")
    label(ax, transits*L + 0.25, 0.0, "$K E = \\gamma E$", fontsize=10, ha="left")
    _finish(ax, (-0.6, transits*L + 1.2), (-1.55, y_top + a + 0.55), title)


def aperture_selection(ax, ratio=1.4, title=None):
    """Sketch of mode selection with an aperture in a half-symmetric
    resonator (notebook 701, laser resonator modes): a plane mirror with an
    aperture of radius a = ratio*w in front of it, a concave mirror, the
    TEM00 mode (radius w on the plane mirror) and the wider TEM01 mode. The
    profiles on the left show how much of each mode the aperture cuts off
    (red).

    Parameters
    ----------
    ax : matplotlib Axes
    ratio : number, optional
        Aperture radius in units of the TEM00 radius on the plane mirror.
    title : str, optional
    """

    L, R2, wl = 3.0, 6.0, 0.06
    z_R = np.sqrt(L*(R2 - L))                     # waist on the plane mirror
    w0 = np.sqrt(wl*z_R/np.pi)
    z = np.linspace(0.0, L, 101)
    w = w0*np.sqrt(1 + (z/z_R)**2)
    band(ax, z, np.sqrt(3)*w, z, -np.sqrt(3)*w, color=REFERENCE, alpha=0.12, edges=False)
    band(ax, z, w, z, -w, color=LASER, alpha=0.3, edges=False)
    ax.plot([0.0, 0.0], [-1.0, 1.0], color="0.25", lw=3.0, zorder=4)
    _mirror_arc(ax, L, -R2, -1.0, 1.0)
    a = ratio*w0
    stop(ax, 0.15, 1.0, openings=((0.0, a),), width=0.06)
    # profiles at the aperture, drawn to the left of the plane mirror
    y = np.linspace(-1.0, 1.0, 401)
    for k, (prof, col, name) in enumerate([
            (np.exp(-2*y**2/w0**2), LASER, "TEM$_{00}$"),
            ((2*y**2/w0**2)*np.exp(1 - 2*y**2/w0**2), REFERENCE, "TEM$_{01}$")]):
        zb = -0.45 - 0.95*k
        ax.plot([zb, zb], [-1.0, 1.0], color="0.75", lw=0.6)
        ax.plot(zb - 0.6*prof, y, color=col, lw=1.2, zorder=5)
        out = np.abs(y) > a
        for sgn in (1, -1):
            sel = out & (sgn*y > 0)
            ax.fill_betweenx(y[sel], zb, zb - 0.6*prof[sel], color=STRAY, alpha=0.5, lw=0,
                             zorder=4)
        label(ax, zb - 0.3, 1.1, name, fontsize=8, color=col, va="bottom")
    for sgn in (1, -1):
        ax.plot([-2.15, 0.15], [sgn*a, sgn*a], color="0.4", lw=0.6, ls=":")
    label(ax, 0.15, -1.15, f"aperture\na ≈ {ratio:g} w", fontsize=8, va="top")
    label(ax, L, -1.15, "concave\nmirror R", fontsize=8, va="top")
    label(ax, L/2, 0.9, "TEM$_{01}$ is wider:\nthe aperture costs it more", fontsize=8,
          color=REFERENCE, va="bottom")
    label(ax, -1.0, -1.15, "clipped (red)", fontsize=8, color=STRAY, va="top")
    _finish(ax, (-2.3, L + 0.4), (-1.55, 1.55), title)


def _lens_guide_mode(f, d, wl):
    """Radius w(z) of the Gaussian mode between two plane mirrors a
    distance 2d apart with a thin lens f in the middle, sampled over the
    resonator, or None if unstable."""

    def P(L):
        return np.array([[1.0, L], [0.0, 1.0]])

    T = np.array([[1.0, 0.0], [-1/f, 1.0]])
    M = P(d) @ T @ P(d) @ P(d) @ T @ P(d)          # from mirror 1 round trip
    A, B, C, D = M.ravel()
    if abs((A + D)/2) >= 1:
        return None
    # self-consistent q at mirror 1: 1/q = (D - A)/(2B) - i sqrt(1 - m^2)/|B|
    m = (A + D)/2
    inv_q = (D - A)/(2*B) - 1j*np.sqrt(1 - m**2)/abs(B)
    q = 1/inv_q
    z = np.linspace(0.0, 2*d, 201)
    w = np.empty_like(z)
    for i, zi in enumerate(z):
        Mz = P(zi) if zi <= d else P(zi - d) @ T @ P(d)
        qz = (Mz[0, 0]*q + Mz[0, 1])/(Mz[1, 0]*q + Mz[1, 1])
        w[i] = np.sqrt(-wl/(np.pi*np.imag(1/qz)))
    return z, w


def thermal_lens_resonator(ax, f=30.0, title=None):
    """Sketch of a resonator with two plane mirrors and a pumped laser rod
    in the middle whose thermal lens (focal length f) makes it stable
    (notebook 701, laser resonator modes). The shaded mode follows from
    the ABCD round trip: a weak lens (long f) gives a large mode that the
    rod aperture and the mirrors clip; near the far edge of stability
    (f -> L/4) the mode is focused onto the mirrors and spreads out at the
    rod.

    Parameters
    ----------
    ax : matplotlib Axes
    f : number, optional
        Focal length of the thermal lens; the resonator length is 4 (stable
        for f > 1).
    title : str, optional
    """

    P = _patches()
    L, h_rod, l_rod = 4.0, 0.42, 0.9
    res = _lens_guide_mode(f, L/2, 0.07)
    if res is None:
        raise ValueError("the resonator is unstable for f <= L/4 = 1.")
    z, w = res
    band(ax, z, w, z, -w, color=LASER, alpha=0.3, edges=True)
    for z_m in (0.0, L):
        ax.plot([z_m, z_m], [-0.75, 0.75], color="0.25", lw=3.0, zorder=4)
    ax.add_patch(P.Rectangle((L/2 - l_rod/2, -h_rod), l_rod, 2*h_rod, facecolor=GLASS,
                             edgecolor=EDGE, lw=1, alpha=0.8, zorder=2))
    for sgn in (1, -1):
        for zp in np.linspace(L/2 - 0.3, L/2 + 0.3, 3):
            arrow(ax, zp, sgn*0.95, zp, sgn*(h_rod + 0.04), color=ILLUMINATION, lw=1.0)
    # where the mode is wider than the rod, the rod clips it
    inside = np.abs(z - L/2) <= l_rod/2
    if np.any(w[inside] > 0.9*h_rod):
        for sgn in (1, -1):
            ax.fill_between(z[inside], sgn*0.9*h_rod, sgn*np.maximum(w[inside], 0.9*h_rod),
                            color=STRAY, alpha=0.45, lw=0, zorder=3)
        label(ax, L/2 + l_rod/2 + 0.1, h_rod + 0.1, "clipped\nby the rod", fontsize=8,
              ha="left", va="bottom", color=STRAY)
    # the thermal lens: a parabolic index profile in the rod
    yy = np.linspace(-h_rod, h_rod, 41)
    ax.plot(L/2 + 0.25*(1 - (yy/h_rod)**2) - 0.12, yy, color=STRAY, lw=1.0, zorder=3)
    label(ax, L/2, 1.0, "pump", fontsize=8, va="bottom", color=ILLUMINATION)
    label(ax, L/2, -1.0, f"rod: thermal lens f = {f:g}\n(index highest on the axis)",
          fontsize=8, va="top")
    label(ax, 0.0, -0.85, "plane\nmirror", fontsize=8, va="top")
    label(ax, L, -0.85, "plane\nmirror", fontsize=8, va="top")
    _finish(ax, (-0.4, L + 0.4), (-1.6, 1.35), title)


def unstable_resonator(ax, M=2.0, title=None):
    """Sketch of a positive-branch confocal unstable resonator
    (notebook 701, laser resonator modes). A large concave mirror and a small convex
    mirror share their focal point F (behind the small mirror). A
    collimated ray that hits the small mirror seems to come from F, and the
    large mirror sends it back collimated, M = R1/abs(R2) times further from
    the axis. Rays that pass the edge of the small mirror leave the cavity
    as an annular (for strips: two-strip) output beam; the geometric output
    coupling is 1 - 1/M for strips and 1 - 1/M^2 for round mirrors.

    Parameters
    ----------
    ax : matplotlib Axes
    M : number, optional
        Magnification (larger than 1).
    title : str, optional
    """

    f1 = 4.0
    f2 = f1/M                       # |focal length| of the convex mirror
    L = f1 - f2
    z_F = f1
    a = 0.35                        # half width of the small mirror
    h1 = 1.05*M*a
    _mirror_arc(ax, 0.0, 2*f1, -h1, h1)
    _mirror_arc(ax, L, 2*f2, -a, a)
    z_out = L + 1.6
    # the output beam between a and M a
    for sgn in (1, -1):
        band(ax, [L, z_out], [sgn*M*a, sgn*M*a], [L, z_out], [sgn*a, sgn*a], color=LASER,
             alpha=0.25, edges=False)
    # rays: collimated towards the small mirror, diverging back as from F
    ys = a/M**np.arange(3)[::-1]
    for y in ys:
        for sgn in (1, -1):
            yy = sgn*y
            ax.plot([0.0, L], [yy, yy], color=LASER, lw=1.0, zorder=3)
            ax.plot([L, 0.0], [yy, yy*z_F/(z_F - L)], color=LASER, lw=1.0, zorder=3)
            ax.plot([L, z_F], [yy, 0.0], color=LASER, lw=0.6, ls=":", zorder=2)
    for sgn in (1, -1):
        ax.plot([0.0, z_out], [sgn*M*a, sgn*M*a], color=LASER, lw=1.0, zorder=3)
        arrow(ax, z_out - 0.3, sgn*0.75*(M + 1)/2*a, z_out, sgn*0.75*(M + 1)/2*a, color=LASER)
    ax.plot([z_F], [0.0], "o", color="k", ms=4, zorder=6)
    label(ax, z_F, -0.12, "F", fontsize=9, va="top")
    ax.axhline(0.0, color="0.6", lw=0.6, ls="-.", zorder=0)
    label(ax, 0.0, -h1 - 0.1, "concave $R_1$", fontsize=8, va="top")
    label(ax, L, -a - 0.1, "convex $R_2$", fontsize=8, va="top")
    label(ax, z_out + 0.1, (M + 1)/2*a, "output\nbeam", fontsize=8, ha="left", color=LASER)
    label(ax, L/2, h1 + 0.15, f"each round trip ×M, M = $R_1/|R_2|$ = {M:g}", fontsize=8,
          va="bottom")
    label(ax, (L + z_F)/2 + 0.3, -h1 - 0.1, "output coupling\n1 − 1/M (strips)",
          fontsize=8, va="top", color=STRAY)
    _finish(ax, (-0.4, z_out + 0.9), (-h1 - 0.6, h1 + 0.5), title)




def eyepiece_layout(ax, kind="telescope", title=None):
    """Sketches of an eyepiece in a telescope (notebook 432, eyepieces).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"telescope", "reversed", "pupil"}, optional
        "telescope": a Keplerian telescope, objective, field stop in the
        common focal plane, eyepiece, exit pupil (the image of the
        objective) at the eye relief behind the eyepiece, the real field
        angle and the apparent field angle. "reversed": the same eyepiece
        traced backwards, as it is designed: the eye pupil is the aperture
        stop, parallel beams at the apparent field angles come to a focus
        in the field stop. "pupil": spherical aberration of the exit pupil,
        the chief rays of the outer field cross the axis closer to the
        eyepiece; an eye at the paraxial pupil loses parts of the outer
        field (kidney beans).
    title : str, optional
    """

    f_o, f_e = 6.0, 1.5
    z_e = f_o + f_e
    z_xp = z_e + f_e*(f_o + f_e)/f_o
    lenses = [(0.0, f_o), (z_e, f_e)]
    if kind == "telescope":
        D = 1.2
        lens(ax, 0.0, 1.45, text="objective\n$f_\\mathrm{o}$, diameter $D$", text_y=-1.65)
        lens(ax, z_e, 0.95, text="eyepiece\n$f_\\mathrm{e}$", text_y=-1.65)
        w = 0.085
        stop(ax, f_o, 0.95, openings=((0.0, f_o*w*1.05),), width=0.06)
        label(ax, f_o, -1.15, "field stop", fontsize=8, va="top")
        for y0 in (-D/2, 0.0, D/2):
            draw_ray(ax, lenses, -1.8, y0, 0.0, z_xp + 1.5, color=IMAGING, lw=1.0, arrow=y0 == 0)
            draw_ray(ax, lenses, -1.8, y0 - 1.8*w, w, z_xp + 1.5, color=STRAY, lw=1.0,
                     arrow=y0 == 0)
        ax.plot([-1.6, 0], [0, 0], color="0.5", lw=0.6)
        label(ax, -1.2, 0.75, "real field\nangle $\\omega$", fontsize=8, color=STRAY)
        label(ax, z_xp + 1.25, -0.95, "apparent field\nangle $\\omega'$", fontsize=8, color=STRAY)
        ax.plot([z_xp, z_xp + 1.5], [0, 0], color="0.5", lw=0.6)
        stop(ax, z_xp, 0.6, openings=((0.0, D/2*f_e/f_o*1.05),), width=0.05, color="0.55")
        label(ax, z_xp, 0.72, "exit pupil\n$D' = D f_\\mathrm{e}/f_\\mathrm{o}$", fontsize=8,
              va="bottom")
        arrow(ax, z_e, -1.0, z_xp, -1.0, style="<|-|>", text="eye relief", text_pos=(
            0.5*(z_e + z_xp), -1.15), fontsize=8, va="top")
        _finish(ax, (-2.3, z_xp + 2.0), (-2.3, 1.9), title)
    elif kind == "reversed":
        z0 = 0.0
        zl = 1.0
        fz = zl + f_e
        stop(ax, z0, 0.7, openings=((0.0, 0.22),), width=0.05)
        label(ax, z0 - 0.3, -0.85, "eye pupil\n= aperture stop", fontsize=8, va="top")
        lens(ax, zl, 1.0, text="eyepiece", text_y=-1.45)
        stop(ax, fz, 0.9, openings=((0.0, 0.8),), width=0.05)
        label(ax, fz, -1.05, "field stop\n(image plane)", fontsize=8, va="top")
        cols = [IMAGING, "#5aa469", STRAY]
        for ang, c in zip((0.0, 0.25, 0.5), cols):
            for p in (-0.2, 0.0, 0.2):
                draw_ray(ax, [(zl, f_e)], z0 - 0.9, p - 0.9*ang, ang, fz, color=c, lw=0.9,
                         arrow=p == 0.0)
        label(ax, z0 - 0.5, 0.85, "parallel beams at the\napparent field angles", fontsize=8)
        arrow(ax, z0 - 1.2, 1.35, fz + 0.4, 1.35, text="trace direction (reversed)",
              text_pos=(0.5*(z0 - 1.2 + fz + 0.4), 1.5), fontsize=8, va="bottom")
        _finish(ax, (-1.4, fz + 0.6), (-1.6, 1.75), title)
    elif kind == "pupil":
        zl = 0.0
        lens(ax, zl, 1.2, text="eyepiece", text_y=-1.35)
        xs = [2.0, 1.75, 1.35]
        cols = [IMAGING, "#5aa469", STRAY]
        for (h, zc, c) in zip((0.25, 0.6, 0.95), xs, cols):
            for s in (1, -1):
                ax.plot([-1.2, zl], [s*h*0.55 + s*0.0, s*h], color=c, lw=0.9, alpha=0.6)
                ax.plot([zl, zc + 0.9], [s*h, s*h - s*h/zc*(zc + 0.9)], color=c, lw=1.1)
        ax.plot([2.0, 2.0], [-0.55, 0.55], color="0.3", lw=2)
        label(ax, 2.0, 0.65, "eye pupil at the\nparaxial eye relief", fontsize=8, va="bottom")
        label(ax, 1.15, -0.95, "outer chief rays\ncross the axis earlier", fontsize=8, color=STRAY)
        _finish(ax, (-1.3, 3.1), (-1.6, 1.5), title)
    else:
        raise ValueError("kind must be 'telescope', 'reversed' or 'pupil'.")


def binocular_layout(ax, kind="porro", title=None):
    """Sketches of the two kinds of binoculars
    (notebook 433, binoculars and erecting prisms).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"porro", "roof", "kepler"}, optional
        "kepler": objective and eyepiece alone, the image upside down.
        "porro": a Porro prism system between objective and eyepiece; the
        path is folded twice (the two prisms are crossed in reality and
        drawn in one plane here), the objectives sit further apart than
        the eyepieces. "roof": a Schmidt-Pechan roof prism, objective and
        eyepiece on one axis.
    title : str, optional
    """

    mpatches = _patches()
    prism_face, prism_edge = "#cfe3f3", EDGE
    if kind == "kepler":
        f_o, f_e = 5.0, 1.25
        lens(ax, 0, 1.0, text="objective", text_y=-1.25)
        lens(ax, f_o + f_e, 0.6, text="eyepiece", text_y=-1.25)
        lenses = [(0, f_o), (f_o + f_e, f_e)]
        for y0 in (-0.6, 0, 0.6):
            draw_ray(ax, lenses, -1.0, y0 + 0.08, -0.08, 8.2, color=IMAGING, lw=0.9, arrow=y0 == 0)
        ax.annotate("", xy=(f_o, -0.45), xytext=(f_o, 0.0),
                    arrowprops=dict(arrowstyle="-|>", color=STRAY, lw=1.6))
        label(ax, f_o + 0.1, -0.7, "inverted\nimage", fontsize=8, color=STRAY)
        _finish(ax, (-1.2, 8.4), (-1.6, 1.3), title)
    elif kind == "porro":
        lens(ax, 0, 1.0, text="objective", text_y=-1.3)
        tri1 = np.array([[2.0, -0.9], [3.6, 0.7], [2.0, 2.3]])
        tri2 = np.array([[1.4, 1.0], [1.4, 4.2], [-0.2, 2.6]])
        for tri in (tri1, tri2):
            ax.add_patch(mpatches.Polygon(tri, closed=True, facecolor=prism_face,
                                          edgecolor=prism_edge, lw=1, zorder=2))
        path = np.array([[-1.0, 0.0], [2.9, 0.0], [2.9, 1.4], [1.0, 1.4], [1.0, 3.8], [5.6, 3.8]])
        ax.plot(path[:, 0], path[:, 1], color=IMAGING, lw=1.3, zorder=3)
        ax.add_patch(mpatches.Ellipse((4.8, 3.8), 0.22, 1.1, facecolor=GLASS, edgecolor=EDGE,
                                      lw=1, zorder=3))
        label(ax, 4.8, 3.05, "eyepiece", fontsize=9, va="top")
        label(ax, 3.75, 0.0, "Porro\nprism 1", fontsize=8, ha="left")
        label(ax, -0.35, 3.6, "Porro\nprism 2", fontsize=8, ha="right")
        label(ax, 2.2, -2.0, "two TIR reflections in each prism; the prisms are\ncrossed "
              "(drawn in one plane), together they turn the image by 180°", fontsize=8)
        _finish(ax, (-1.6, 6.0), (-2.6, 4.5), title)
    elif kind == "roof":
        from . import prisms as _prisms
        lens(ax, 0, 1.0, text="objective", text_y=-1.3)
        sp = _prisms.schmidt_pechan(0.7)
        z0 = 1.2
        for pr_ in sp:
            pr_.section = pr_.section + np.array([z0, 0.0])
        _prisms.draw_section(ax, sp, start=(-1.0, 0.0), direction=(1.0, 0.0),
                             ray_color=IMAGING)
        pts, _ = _prisms.section_trace(sp, (-1.0, 0.0), (1.0, 0.0))
        ax.plot([pts[-2][0], 9.2], [0, 0], color=IMAGING, lw=1.4)
        lens(ax, 8.6, 0.55, text="eyepiece", text_y=-1.3)
        label(ax, 3.6, 1.5, "Schmidt–Pechan prism: half-penta prism and\nSchmidt roof prism "
              "(dashed: the roof edge)", fontsize=8)
        _finish(ax, (-1.6, 9.4), (-3.2, 2.1), title)
    else:
        raise ValueError("kind must be 'kepler', 'porro' or 'roof'.")


def imaging_pupil(ax, title=None):
    """Sketch of scalar imaging through a 4f system with a pupil
    (notebooks 301 (imaging and Zernikes) and 302 (PSF, MTF and Strehl)): a point in the
    object plane, the first lens turns its spherical wave into a plane wave
    in the pupil (the common focal plane), the stop of radius f NA cuts the
    plane waves to ``|k_perp| <= k NA``, a wavefront error W tilts and bends the
    wave there, and the second lens focuses it into the amplitude point
    spread function h = F^-1[P] with P = A exp(i Phi), Phi = 2 pi W/lambda.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f, h = 2.0, 1.0
    lenses = [(f, f), (3*f, f)]
    for z in (f, 3*f):
        lens(ax, z, 1.35*h)
    label(ax, f, -1.55*h, "lens 1", fontsize=9, va="top")
    label(ax, 3*f, -1.55*h, "lens 2", fontsize=9, va="top")
    stop(ax, 2*f, 1.4*h, openings=((0.0, h),))
    # the cone from the axial object point, cut by the pupil
    for u in np.linspace(-h/f, h/f, 7):
        draw_ray(ax, lenses, 0.0, 0.0, u, 4*f, color=IMAGING, lw=0.9, alpha=0.75,
                 arrow=abs(u) > 0.99*h/f)
    plane(ax, 0.0, 1.5*h)
    plane(ax, 4*f, 1.5*h)
    point_source(ax, 0.0, 0.0, color=ILLUMINATION, size=40)
    label(ax, 0.0, -1.75*h, "object plane", fontsize=9, va="top")
    label(ax, 4*f, -1.75*h, "image plane", fontsize=9, va="top")
    # aberrated wavefront in the pupil
    yy = np.linspace(-h, h, 60)
    W = 0.12*((yy/h)**4 - (yy/h)**2) + 0.05*yy/h
    ax.plot(2*f - 0.45 + W, yy, color=STRAY, lw=1.4, zorder=6)
    ax.plot([2*f - 0.45]*2, [-h, h], color="0.4", lw=0.8, ls=":", zorder=6)
    label(ax, 2*f - 0.75, 1.15*h, "W(P$_x$, P$_y$)", fontsize=9, color=STRAY, ha="right")
    label(ax, 2*f, 1.62*h, "pupil, radius f·NA", fontsize=9, va="bottom")
    # NA angle at the object
    a = np.linspace(0, np.arctan(h/f), 20)
    ax.plot(0.9*np.cos(a), 0.9*np.sin(a), color="0.3", lw=0.8)
    label(ax, 1.15, 0.22, "θ", fontsize=10)
    label(ax, 0.2, 1.15*h, "NA = n sin θ", fontsize=9, ha="left")
    # PSF profile at the image plane
    yp = np.linspace(-0.9, 0.9, 200)
    v = 7.0*yp
    from scipy.special import j1
    vs = np.where(np.abs(v) < 1e-9, 1e-9, v)
    airy = (2*j1(vs)/vs)**2
    ax.fill_betweenx(yp, 4*f, 4*f + 0.8*airy, color=IMAGING, alpha=0.35, lw=0, zorder=5)
    ax.plot(4*f + 0.8*airy, yp, color=IMAGING, lw=1.0, zorder=5)
    label(ax, 4*f + 0.95, 0.55, "|h|²", fontsize=9, ha="left", color=IMAGING)
    label(ax, 2*f, -2.25*h,
          "pupil function P = A exp(iΦ), Φ = 2πW/λ, on |k$_⊥$| ≤ k NA\n"
          "amplitude PSF h = F$^{-1}$[P]:  the image of a point", fontsize=9, va="top")
    _finish(ax, (-0.6, 4*f + 1.6), (-3.0*h, 1.9*h), title)


def otf_overlap(ax, f=0.7, title=None):
    """Sketch of the optical transfer function as the overlap of two
    shifted pupils (notebook 302, PSF, MTF and Strehl), with frequencies in
    units of NA/lambda. Left: the pupil P(k) and its copy shifted by the
    spatial frequency f; the shaded overlap, normalized by the pupil area,
    is the OTF of an aberration free circular pupil (with aberrations the
    phases in the overlap add with opposite signs and lower it). It
    vanishes at the incoherent cutoff f = 2 NA/lambda. Right: the resulting
    MTF with the frequency of the left panel marked.

    Parameters
    ----------
    ax : matplotlib Axes
    f : number, optional
        Spatial frequency in units of NA/lambda, between 0 and 2.
    title : str, optional
    """

    mp = _patches()
    xs = np.linspace(-1.6, 2.9, 900)
    X, Y = np.meshgrid(xs, np.linspace(-1.3, 1.3, 600))
    over = (np.hypot(X, Y) < 1) & (np.hypot(X - f, Y) < 1)
    ax.contourf(X, Y, over.astype(float), levels=[0.5, 1.5], colors=[IMAGING], alpha=0.55, zorder=1)
    ax.add_patch(mp.Circle((0, 0), 1.0, facecolor="none", edgecolor=IMAGING, lw=1.5, zorder=3))
    ax.add_patch(mp.Circle((f, 0), 1.0, facecolor="none", edgecolor=EMISSION, lw=1.5, ls="--",
                           zorder=3))
    ax.plot([0, f], [0, 0], "o", ms=3, color="0.2", zorder=4)
    arrow(ax, 0, -1.12, f, -1.12, color="0.2", lw=1.0, style="<|-|>")
    label(ax, f/2, -1.3, "f", fontsize=10, va="top")
    label(ax, -0.75, 1.05, "P(k)", fontsize=9, color=IMAGING, ha="right")
    label(ax, f + 0.75, 1.05, "P(k − f)", fontsize=9, color=EMISSION, ha="left")
    arrow(ax, f/2 + 1.25, -0.75, f/2 + 0.1, -0.3, color="0.2", lw=0.8)
    label(ax, f/2 + 1.3, -0.8, "overlap", fontsize=8, ha="left")
    label(ax, f/2, -1.65,
          "OTF(f) = ∫ P(k) P*(k − f) d²k / ∫ |P|² d²k\n"
          "(the autocorrelation of the pupil; cutoff at f = 2 NA/λ)", fontsize=9, va="top")
    # MTF curve
    z0, w, hgt = 3.4, 2.6, 2.0
    nu = np.linspace(0, 1, 200)
    mtf = 2/np.pi*(np.arccos(nu) - nu*np.sqrt(1 - nu**2))
    ax.plot([z0, z0 + w], [-1.0, -1.0], color="0.3", lw=0.8)
    ax.plot([z0, z0], [-1.0, -1.0 + hgt], color="0.3", lw=0.8)
    ax.plot(z0 + w*nu, -1.0 + hgt*mtf, color=IMAGING, lw=1.6)
    m = 2/np.pi*(np.arccos(f/2) - f/2*np.sqrt(1 - (f/2)**2))
    ax.plot([z0 + w*f/2]*2, [-1.0, -1.0 + hgt*m], color="0.4", ls=":", lw=0.9)
    ax.plot(z0 + w*f/2, -1.0 + hgt*m, "o", ms=4, color=IMAGING)
    label(ax, z0 - 0.08, -1.0 + hgt, "1", fontsize=8, ha="right")
    label(ax, z0, -1.12, "0", fontsize=8, va="top")
    label(ax, z0 + w, -1.12, "2 NA/λ", fontsize=8, va="top")
    label(ax, z0 + w/2, -1.45, "spatial frequency", fontsize=8, va="top")
    label(ax, z0 + 0.12, -1.0 + hgt + 0.15, "MTF", fontsize=9, ha="left", color=IMAGING)
    _finish(ax, (-1.7, z0 + w + 0.3), (-2.3, 1.45), title)


def fresnel_zones(ax, n_zones=4, title=None):
    """Sketch of the Fresnel zones of an opening
    (notebook 100, free-space propagation): a plane wave falls on a slit or a square opening of half
    width a, and an observation point P lies on the axis at the distance z.
    The edge of zone m is where the path to P is longer by m lambda/2 than
    the axial path, at the height rho_m = sqrt(m lambda z) (paraxially).
    Neighbouring zones send light of opposite phase to P, so the number of
    zones in the opening, the Fresnel number N_F = a^2/(lambda z), decides
    whether P sees the geometric shadow with fringes (N_F >> 1) or the far
    field (N_F <~ 1). The heights are drawn to scale for the given number of
    zones; the wavelength is exaggerated.

    Parameters
    ----------
    ax : matplotlib Axes
    n_zones : int, optional
        Fresnel number of the drawn opening.
    title : str, optional
    """

    mp = _patches()
    a, z = 1.5, 5.0
    lz = a**2/n_zones
    rho = np.sqrt(lz*np.arange(n_zones + 1))
    for y_a, y_b in ((a, 2.1), (-2.1, -a)):
        ax.add_patch(mp.Rectangle((-0.06, y_a), 0.12, y_b - y_a, facecolor=METAL,
                                  edgecolor="none", zorder=3))
    for m in range(n_zones):
        col = IMAGING if m % 2 == 0 else STRAY
        for s in (1, -1):
            ax.add_patch(mp.Rectangle((-0.05, s*rho[m] if s > 0 else -rho[m + 1]), 0.1,
                                      rho[m + 1] - rho[m], facecolor=col, alpha=0.6,
                                      edgecolor="none", zorder=4))
        label(ax, -0.18, (rho[m] + rho[m + 1])/2, "+" if m % 2 == 0 else "−", fontsize=10,
              ha="right", color=col)
    for zz in (-2.0, -1.5, -1.0, -0.5):
        ax.plot([zz, zz], [-1.8, 1.8], color=ILLUMINATION, lw=1.0)
    arrow(ax, -2.3, 2.05, -1.2, 2.05, color="#8a6300", lw=1.2)
    label(ax, -1.75, 2.3, "plane wave", fontsize=9, color="#8a6300")
    P = np.array([z, 0.0])
    ax.plot(*P, "o", color=LASER, ms=6, zorder=6)
    label(ax, z + 0.15, 0.12, "P", fontsize=10, ha="left", color=LASER)
    for m in range(1, n_zones + 1):
        ax.plot([0, z], [rho[m], 0], color="0.45", lw=0.7, alpha=0.8)
    label(ax, 1.2, rho[1] - 0.05, "z + λ/2", fontsize=7.5, ha="left", va="top", color="0.3")
    label(ax, 1.2, 0.8*rho[-1] + 0.12, f"z + {n_zones}λ/2", fontsize=7.5, ha="left",
          va="bottom", color="0.3")
    ax.plot([0, z], [0, 0], color="0.2", lw=0.9)
    label(ax, z/2, -0.18, "z", fontsize=10, va="top", style="italic")
    arrow(ax, -0.75, 0, -0.75, a, color="0.2", lw=0.9, style="<|-|>")
    label(ax, -0.95, a/2 + 0.2, "a", fontsize=10, ha="right", style="italic")
    label(ax, 2.6, -1.2,
          "zone edges: ρ$_m$ = √(m λ z)\n"
          "neighbouring zones (+, −) arrive at P in antiphase\n"
          f"Fresnel number N$_F$ = a²/(λz) = number of zones (here {n_zones})",
          fontsize=9, va="center")
    _finish(ax, (-2.6, 6.6), (-2.3, 2.6), title)


def iso_caustic(ax, title=None):
    """Sketch of a beam caustic and an ISO 11146 measurement
    (notebook 112, beam quality): the second moment diameter d(z) = d0 sqrt(1 + ((z -
    z0)/z_R)^2) around the waist, its asymptotes with the full divergence
    angle Theta, the Rayleigh length z_R, and the measurement planes of the
    standard: at least ten, about half of them within one Rayleigh length of
    the waist and about half beyond two Rayleigh lengths. A hyperbola fitted
    to d^2(z) gives d0, z0, Theta and M^2 = pi d0 Theta/(4 lambda).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    d0, zr = 0.5, 1.0
    z = np.linspace(-4.2, 4.2, 300)
    d = d0*np.sqrt(1 + (z/zr)**2)
    ax.fill_between(z, -d/2, d/2, color=LASER, alpha=0.22, lw=0)
    ax.plot(z, d/2, color=LASER, lw=1.4)
    ax.plot(z, -d/2, color=LASER, lw=1.4)
    th = d0/zr/2
    for s in (1, -1):
        ax.plot(z, s*th*z, color="0.45", lw=0.8, ls="--")
    ax.plot([-4.4, 4.4], [0, 0], color="0.6", lw=0.7, ls="-.")
    arrow(ax, 0, -d0/2, 0, d0/2, color="0.15", lw=0.9, style="<|-|>")
    label(ax, 0.0, -d0/2 - 0.08, "d$_0$", fontsize=10, va="top")
    for s in (1, -1):
        ax.plot([s*zr]*2, [-1.55, 1.55], color="0.5", lw=0.7, ls=":")
        ax.plot([s*2*zr]*2, [-1.55, 1.55], color="0.5", lw=0.7, ls=":")
    label(ax, zr, 1.65, "z$_R$", fontsize=9, va="bottom")
    label(ax, 2*zr, 1.65, "2z$_R$", fontsize=9, va="bottom")
    label(ax, -zr, 1.65, "−z$_R$", fontsize=9, va="bottom")
    label(ax, -2*zr, 1.65, "−2z$_R$", fontsize=9, va="bottom")
    arc = np.linspace(-np.arctan(th), np.arctan(th), 30)
    ax.plot(3.0*np.cos(arc), 3.0*np.sin(arc), color="0.3", lw=0.8)
    label(ax, 3.15, 0.0, "Θ", fontsize=10, ha="left")
    zin = np.array([-0.9, -0.55, -0.25, 0.25, 0.55, 0.9])
    zout = np.array([-4.0, -3.2, -2.4, 2.4, 3.2, 4.0])
    for zz in np.r_[zin, zout]:
        dd = d0*np.sqrt(1 + (zz/zr)**2)
        ax.plot([zz, zz], [-dd/2, dd/2], color=IMAGING, lw=1.6, zorder=4)
        ax.plot([zz], [dd/2], "o", ms=3.5, color=IMAGING, zorder=5)
    label(ax, 0.0, -1.85, "ISO 11146: ≥ 10 planes, about half within ±z$_R$ of the waist,\n"
          "about half beyond 2 z$_R$; fit d²(z) = a + bz + cz²", fontsize=9, va="top", color=IMAGING)
    label(ax, -3.0, 1.3, "d(z) = d$_0$ √(1 + (z/z$_R$)²)", fontsize=9)
    label(ax, 2.9, -1.25, "M² = π d$_0$ Θ / (4λ)", fontsize=9)
    _finish(ax, (-4.6, 4.6), (-2.7, 2.1), title)


def tir_beam_shifts(ax, kind="goos_haenchen", theta=50.0, n=1.5, title=None):
    """Sketch of a beam at total internal reflection
    (notebook 202, stacks as transfer functions).

    kind="goos_haenchen": a beam in glass (index n) hits the interface to
    air beyond the critical angle. Each plane wave of the beam is reflected
    completely, but with a phase that depends on its angle; the reflected
    beam therefore leaves shifted along the interface by the Goos-Hänchen
    shift, of the order of a wavelength, and the field reaches into the air
    as an evanescent wave that decays like ``exp(-kappa |z|)``.

    kind="ftir": a second glass block a distance d below the first one
    catches the evanescent wave before it has decayed, and part of the light
    tunnels through the gap (frustrated total internal reflection), with a
    transmission that falls roughly like exp(-2 kappa d).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"goos_haenchen", "ftir"}, optional
    theta : number, optional
        Angle of incidence in degrees (beyond the critical angle).
    n : number, optional
        Index of the glass.
    title : str, optional
    """

    mp = _patches()
    ti = np.radians(theta)
    w = 0.32
    L = 2.2

    def clipped_band(clip, *args, **kwargs):
        # a beam band cut off at an interface: clip its new artists to the glass
        before = set(map(id, ax.patches + ax.collections + ax.lines))
        band(ax, *args, **kwargs)
        rect = mp.Rectangle(clip[0], clip[1], clip[2], transform=ax.transData,
                            facecolor="none", edgecolor="none")
        for art in ax.patches + ax.collections + ax.lines:
            if id(art) not in before:
                art.set_clip_path(rect)
    d_in = np.array([np.sin(ti), -np.cos(ti)])
    d_r = np.array([np.sin(ti), np.cos(ti)])
    nrm = lambda d: np.array([-d[1], d[0]])
    gap = 0.55 if kind == "ftir" else None
    ax.add_patch(mp.Rectangle((-2.8, 0), 5.6, 2.3, facecolor=GLASS, edgecolor="none"))
    ax.plot([-2.8, 2.8], [0, 0], color=EDGE, lw=1.2)
    if gap is not None:
        ax.add_patch(mp.Rectangle((-2.8, -gap - 1.6), 5.6, 1.6, facecolor=GLASS, edgecolor="none"))
        ax.plot([-2.8, 2.8], [-gap, -gap], color=EDGE, lw=1.2)
    # evanescent field below the interface
    depth = gap if gap is not None else 1.2
    zz = np.linspace(0, -depth, 40)
    for k in range(len(zz) - 1):
        ax.add_patch(mp.Rectangle((-0.9, zz[k + 1]), 1.8, zz[k] - zz[k + 1], facecolor=LASER,
                                  alpha=0.45*np.exp(-3.0*abs(zz[k])), edgecolor="none", zorder=1))
    shift = 0.0 if kind == "ftir" else 0.45
    p0 = -L*d_in
    # incident beam as a band
    o = w*nrm(d_in)
    clipped_band(((-3.0, 0.0), 6.0, 3.0), [p0[0] + o[0], o[0]], [p0[1] + o[1], o[1]],
         [p0[0] - o[0], -o[0]], [p0[1] - o[1], -o[1]], color=LASER, alpha=0.3)
    arrow(ax, *(0.6*p0), *(0.3*p0), color=LASER, lw=1.4)
    # reflected beam, shifted along the interface
    q0 = np.array([shift, 0.0])
    q1 = q0 + L*d_r
    o = w*nrm(d_r)
    clipped_band(((-3.0, 0.0), 6.0, 3.0), [q0[0] + o[0], q1[0] + o[0]], [q0[1] + o[1], q1[1] + o[1]],
         [q0[0] - o[0], q1[0] - o[0]], [q0[1] - o[1], q1[1] - o[1]],
         color=LASER, alpha=0.3 if kind == "goos_haenchen" else 0.22)
    arrow(ax, *(q0 + 0.55*L*d_r), *(q0 + 0.8*L*d_r), color=LASER, lw=1.4)
    if kind == "goos_haenchen":
        ax.plot([0, 0], [0, 1.4], color="0.4", lw=0.7, ls=":")
        ax.plot([shift, shift], [0, 1.4], color="0.4", lw=0.7, ls=":")
        arrow(ax, 0, 1.3, shift, 1.3, color="0.15", lw=0.9, style="<|-|>")
        label(ax, shift/2, 1.45, "Δ$_{GH}$", fontsize=9, va="bottom")
        label(ax, 0.0, -1.45, "evanescent field ~ exp(−κ|z|),  κ = k$_0$√(n² sin²θ − 1)\n"
              "|r| = 1, but the phase of r depends on the angle:\n"
              "the reflected beam is shifted by Δ$_{GH}$ ≈ λ", fontsize=8.5, va="top")
        lo = -2.6
    else:
        t0 = np.array([0.0, -gap])
        t1 = t0 + 1.4*d_in
        o = w*nrm(d_in)
        clipped_band(((-3.0, -gap - 2.0), 6.0, 2.0), [t0[0] + o[0], t1[0] + o[0]], [t0[1] + o[1], t1[1] + o[1]],
             [t0[0] - o[0], t1[0] - o[0]], [t0[1] - o[1], t1[1] - o[1]], color=LASER, alpha=0.12)
        arrow(ax, *(t0 + 0.6*d_in), *(t0 + 1.0*d_in), color=LASER, lw=1.0)
        arrow(ax, -2.0, 0, -2.0, -gap, color="0.15", lw=0.9, style="<|-|>")
        label(ax, -2.15, -gap/2, "d", fontsize=10, ha="right", style="italic")
        label(ax, 2.4, -gap/2, "air gap", fontsize=8, ha="right", color="0.35")
        label(ax, 0.0, -gap - 1.75, "the second block catches the evanescent wave:\n"
              "T ~ exp(−2κd) for κd ≫ 1, R = 1 − T", fontsize=8.5, va="top")
        lo = -gap - 2.5
    label(ax, -2.7, 2.05, f"glass, n = {n:g}", fontsize=8.5, ha="left")
    label(ax, -2.7, -0.2, "air", fontsize=8.5, ha="left", va="top")
    tc = np.degrees(np.arcsin(1/n))
    label(ax, 1.6, 2.05, f"θ = {theta:g}° > θ$_c$ = {tc:.1f}°", fontsize=8.5, ha="center")
    _finish(ax, (-2.9, 2.9), (lo, 2.35), title)


def _loop_box(ax, z, y, w, h, text, color="0.2", face="white", fontsize=9):
    mp = _patches()
    ax.add_patch(mp.FancyBboxPatch((z - w/2, y - h/2), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                   facecolor=face, edgecolor=color, lw=1.2, zorder=3))
    label(ax, z, y, text, fontsize=fontsize, color="0.1", zorder=4)


def alternating_projections(ax, kind="fienup", title=None):
    """Diagram of the iterative Fourier transform algorithms as alternating
    projections between two planes.

    kind="fienup": support based phase retrieval (notebook 532, phase retrieval). The
    current object estimate g_k is Fourier transformed, its modulus is
    replaced by the measured ``|F|`` (the phase is kept), and the result is
    transformed back; in the object plane the support and positivity
    constraints give the next estimate (error reduction or hybrid
    input-output).

    kind="gs": Gerchberg-Saxton design of a phase-only element
    (notebook 534, IFTA beam shaping). In the element plane the known
    input amplitude A_in is imposed and the phase kept; in the far field the
    target amplitude sqrt(I_target) is imposed and the phase kept.

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"fienup", "gs"}, optional
    title : str, optional
    """

    if kind == "gs":
        left = "element plane\n(DOE)"
        right = "far field\n(focal plane of a lens)"
        lc = "impose the input amplitude:\nu ← A$_{in}$ exp(i arg u)\n(the element is phase only)"
        rc = "impose the target:\nU ← √I$_{target}$ exp(i arg U)"
        top = "U = F{u}"
        bottom = "u = F$^{-1}${U}"
        result = "result: the phase φ = arg u of the element"
    else:
        left = "object plane"
        right = "detector\n(far field)"
        lc = "object constraints:\nsupport (and positivity);\nER: g = 0 outside,\nHIO: g$_k$ − β g′ outside"
        rc = "measured modulus:\nG ← |F| exp(i arg G)\n(keep the phase)"
        top = "G = F{g$_k$}"
        bottom = "g′ = F$^{-1}${G}"
        result = "result: g with |F{g}| = |F| inside the constraints"
    _loop_box(ax, -2.0, 0.0, 2.2, 1.0, left, color=IMAGING, face="#eaf2fa")
    _loop_box(ax, 2.0, 0.0, 2.2, 1.0, right, color=LASER, face="#fbeeec")
    # the two transforms as arcs with arrow heads
    t = np.linspace(-0.85, 0.85, 40)
    for sgn in (1, -1):
        ax.plot(t, sgn*(0.35 + 0.45*(1 - (t/0.85)**2)), color="0.2", lw=1.3)
        tip = 0.85*sgn
        arrow(ax, tip - 0.12*sgn, sgn*0.39, tip, sgn*0.35, color="0.2", lw=1.3, mutation_scale=12)
    label(ax, 0.0, 1.05, top, fontsize=9)
    label(ax, 0.0, -1.05, bottom, fontsize=9)
    for zc, col in ((-2.0, IMAGING), (2.0, LASER)):
        ax.plot([zc, zc], [-0.54, -0.9], color=col, lw=1.0)
    label(ax, -2.0, -1.0, lc, fontsize=8.5, va="top", color=IMAGING)
    label(ax, 2.0, -1.0, rc, fontsize=8.5, va="top", color=LASER)
    label(ax, 0.0, 1.55, result, fontsize=8.5, color="0.35")
    _finish(ax, (-3.4, 3.4), (-2.45, 1.85), title)


def doe_beam_shaper(ax, title=None):
    """Sketch of beam shaping with a diffractive optical element (notebook 534,
    IFTA beam shaping): a collimated Gaussian laser beam passes a phase-only
    element with the phase phi(x, y) and a lens of focal length f; the
    focal plane holds the Fourier transform of the field behind the
    element, u(x') ~ F{A_in exp(i phi)} at k_x = 2 pi x'/(lambda f), here a
    letter. The element only redistributes the light, so the efficiency
    and the uniformity of the pattern are the design goals.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    w = 0.7
    laser(ax, 0.3, 0.0, length=1.2, height=0.5)
    ax.fill_between([0.3, 2.0], [-w, -w], [w, w], color=LASER, alpha=0.2, lw=0)
    for s in (1, -1):
        ax.plot([0.3, 2.0], [s*w, s*w], color=LASER, lw=0.8)
    # the DOE: a plate with a stepped surface
    zz = np.linspace(-0.95, 0.95, 20)
    rng = np.random.default_rng(3)
    steps = 0.06*rng.integers(0, 4, len(zz) - 1)
    for k in range(len(zz) - 1):
        ax.add_patch(mp.Rectangle((2.0, zz[k]), 0.12 + steps[k], zz[k + 1] - zz[k], facecolor=GLASS,
                                  edgecolor="none", zorder=3))
    ax.plot([2.0, 2.0], [-0.95, 0.95], color=EDGE, lw=1.0, zorder=4)
    label(ax, 2.1, -1.2, "DOE: phase φ(x, y)", fontsize=9, va="top")
    lens(ax, 3.4, 1.0)
    label(ax, 3.4, -1.2, "lens, f", fontsize=9, va="top")
    # diffracted light towards the pattern
    for yt in (-0.55, -0.2, 0.25, 0.6):
        for s in (1, -1):
            ax.plot([3.4, 5.4], [s*w*0.9, yt], color=LASER, lw=0.6, alpha=0.5)
    ax.plot([5.4, 5.4], [-1.0, 1.0], color="0.4", lw=1.0, ls=":")
    # the focal plane seen from the front: the target letter F
    ax.add_patch(mp.Rectangle((5.75, -0.6), 1.2, 1.2, facecolor="white", edgecolor="0.4", lw=0.8,
                              zorder=3))
    for (z0, y0, dz, dy) in ((6.1, -0.4, 0.14, 0.8), (6.1, 0.26, 0.5, 0.14), (6.1, -0.04, 0.38, 0.13)):
        ax.add_patch(mp.Rectangle((z0, y0), dz, dy, facecolor=LASER, edgecolor="none", zorder=4))
    label(ax, 6.35, 0.75, "front view", fontsize=8, va="bottom", color="0.35")
    ax.plot([5.42, 5.75], [0.6, 0.6], color="0.6", lw=0.6, ls=":")
    ax.plot([5.42, 5.75], [-0.6, -0.6], color="0.6", lw=0.6, ls=":")
    label(ax, 5.4, -1.2, "focal plane:\n|F{A$_{in}$ e$^{iφ}$}|² ≈ I$_{target}$", fontsize=9, va="top")
    arrow(ax, 3.45, 1.3, 5.4, 1.3, color="0.3", lw=0.8, style="<|-|>", text="f",
          text_pos=(4.4, 1.45), fontsize=9)
    label(ax, 0.9, 1.0, "Gaussian beam, A$_{in}$", fontsize=9, color=LASER)
    _finish(ax, (-1.1, 7.1), (-2.0, 1.7), title)


def tie_planes(ax, title=None):
    """Sketch of the transport-of-intensity equation (notebook 533, TIE): a
    plane wave of uniform intensity passes a transparent phase object (a
    bump that delays the light, like a weak lens). In focus, z = 0, the
    intensity is still uniform; behind it the bump focuses the light (bright
    centre), in front of it (the back propagated field) the intensity has a
    dip. The difference of the two defocused images, (I+ - I-)/(2 dz), is the
    axial derivative that the TIE turns into the phase.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    yy = np.linspace(-1.0, 1.0, 100)
    bump = 0.25*np.exp(-yy**2/0.12)
    ax.add_patch(mp.Polygon(np.c_[np.r_[-0.05 - 0.0*yy, (0.05 + bump)[::-1]],
                                  np.r_[yy, yy[::-1]]], closed=True, facecolor=GLASS,
                            edgecolor=EDGE, lw=1.0, zorder=3))
    label(ax, 0.05, 1.1, "phase object φ(x, y)", fontsize=9, va="bottom")
    for yr in np.linspace(-0.9, 0.9, 13):
        ax.plot([-3.2, 0.0], [yr, yr], color=ILLUMINATION, lw=0.8)
        slope = -0.5*yr*np.exp(-yr**2/0.12)
        ax.plot([0.15, 3.6], [yr, yr + slope*3.45], color=ILLUMINATION, lw=0.8)
    label(ax, -2.6, 1.15, "uniform intensity I$_0$", fontsize=9, color="#8a6300")
    dz = 1.6
    prof = {-dz: 1 - 0.55*np.exp(-yy**2/0.05), 0.0: np.ones_like(yy), dz: 1 + 1.1*np.exp(-yy**2/0.03)}
    names = {-dz: "z = −Δz\nI$_−$ (back propagated)", 0.0: "z = 0\nI (in focus)", dz: "z = +Δz\nI$_+$"}
    for zc in (-dz, 0.0, dz):
        zp = zc + 0.45 if zc == 0.0 else zc
        ax.plot([zc, zc], [-1.0, 1.0], color="0.5", lw=0.8, ls="--" if zc < 0 else ":")
        p = prof[zc]
        ax.fill_betweenx(yy, zp, zp + 0.35*p, color=IMAGING, alpha=0.3, lw=0, zorder=4)
        ax.plot(zp + 0.35*p, yy, color=IMAGING, lw=1.1, zorder=4)
        label(ax, zp + 0.2, -1.2 if zc else -1.75, names[zc], fontsize=8.5, va="top")
    label(ax, 2.6, 1.2, "intensity profiles", fontsize=8.5, color=IMAGING)
    label(ax, 0.2, -2.35, r"k ∂I/∂z = −$\nabla_\perp$·(I $\nabla_\perp$φ),   ∂I/∂z ≈ (I$_+$ − I$_−$)/(2Δz)",
          fontsize=9.5, va="top")
    _finish(ax, (-3.3, 3.8), (-2.8, 1.5), title)


def source_pupil_orders(ax, pitch=1.4, title=None):
    """Sketch of Abbe imaging of dense lines in the pupil
    (notebook 830, source optimization), in units of NA/lambda (pupil radius 1): a source point at
    s sends the diffraction orders of lines of pitch p to s + m lambda/(p NA).
    Only orders inside the pupil reach the wafer, and at least two must pass
    to form an image. For a dense pitch (lambda/(p NA) > 1) an on-axis source
    point passes only the zeroth order; a point at s_x = lambda/(2 p NA)
    puts the zeroth and the -1st order symmetrically into the pupil
    (two-beam imaging, no focus dependence). The image is an incoherent sum
    over source points, linear in their weights, which is what source
    optimization exploits.

    Parameters
    ----------
    ax : matplotlib Axes
    pitch : number, optional
        lambda/(p NA) in units of the pupil radius, the order spacing.
    title : str, optional
    """

    mp = _patches()
    ax.add_patch(mp.Circle((0, 0), 1.0, facecolor=GLASS, edgecolor=EDGE, lw=1.4, zorder=1))
    label(ax, 0.0, 1.12, "pupil, NA", fontsize=9, va="bottom", color=EDGE)
    for s, col, name in ((0.0, "0.45", "source point s = 0"),
                         (pitch/2, LASER, "source point s = λ/(2p NA)")):
        for m in (-2, -1, 0, 1, 2):
            f = s - m*pitch
            if abs(f) > 2.6:
                continue
            inside = abs(f) < 1.0
            y = 0.25 if s else -0.25
            ax.plot([f], [y], "o", ms=8 if m == 0 else 6, color=col,
                    mfc=col if inside else "white", mew=1.3, zorder=4)
            label(ax, f, y + (0.2 if s else -0.2), f"{-m:+d}" if m else "0", fontsize=8,
                  color=col)
        label(ax, 2.75, 0.25 if s else -0.25, name, fontsize=8.5, ha="left", color=col)
    arrow(ax, -pitch/2, -0.85, pitch/2, -0.85, color="0.2", lw=0.9, style="<|-|>")
    label(ax, 0.0, -1.0, "λ/(p NA)", fontsize=8.5, va="top")
    label(ax, 0.6, -1.55, "filled: order passes the pupil, open: blocked\n"
          "s = 0 passes only the 0th order (no image); s = λ/(2p NA) passes 0 and −1\n"
          "image I(x) = Σ$_s$ W$_s$ I$_s$(x): linear in the source weights", fontsize=8.5, va="top")
    _finish(ax, (-2.8, 5.6), (-2.6, 1.5), title)


GREEN = "#2ca02c"


def _sketch_curve(ax, z0, y0, x, y, sx, sy, **kwargs):
    """Plot y(x) with the origin at (z0, y0), scaled by sx and sy."""

    ax.plot(z0 + sx*np.asarray(x), y0 + sy*np.asarray(y), **kwargs)


def _time_axes(ax, z0, y0, length, height, xlabel="t", ylabel=None, fontsize=8.5):
    arrow(ax, z0, y0, z0 + length, y0, color="0.35", lw=0.8)
    label(ax, z0 + length, y0 - 0.12, xlabel, fontsize=fontsize, va="top", color="0.35")
    if ylabel is not None:
        arrow(ax, z0, y0, z0, y0 + height, color="0.35", lw=0.8)
        label(ax, z0 - 0.08, y0 + height, ylabel, fontsize=fontsize, ha="right", color="0.35")


def shg_phase_matching(ax, title=None):
    """Sketch of phase matching in second harmonic generation
    (notebook 710, second harmonic generation and phase matching). Left: the wave vectors.
    Two photons of the fundamental carry 2 k(omega), the harmonic k(2 omega);
    dispersion makes n(2 omega) > n(omega), so the two differ by
    Delta k = k(2 omega) - 2 k(omega). Right: the harmonic field along the
    crystal. Phase matched (Delta k = 0) it grows linearly (the power
    quadratically); mismatched it grows only over the coherence length
    L_c = pi/Delta k and then flows back; with the sign of chi(2) flipped
    every L_c (quasi-phase matching, the poled domains drawn below the
    curves) it keeps growing in a staircase, on average 2/pi as fast.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    # wave vectors
    k1 = 1.1
    for j in range(2):
        arrow(ax, -4.6 + j*k1, 0.6, -4.6 + (j + 1)*k1, 0.6, color=LASER, lw=1.8, mutation_scale=12)
    label(ax, -4.6 + k1, 0.85, "2 k(ω)", fontsize=9, color=LASER)
    arrow(ax, -4.6, -0.1, -4.6 + 2*k1 + 0.45, -0.1, color=GREEN, lw=1.8, mutation_scale=12)
    label(ax, -4.6 + k1, -0.35, "k(2ω)", fontsize=9, color=GREEN)
    ax.plot([-4.6 + 2*k1]*2, [0.6, -0.25], color="0.5", lw=0.7, ls=":")
    ax.plot([-4.6 + 2*k1 + 0.45]*2, [0.6, -0.25], color="0.5", lw=0.7, ls=":")
    arrow(ax, -4.6 + 2*k1, 0.25, -4.6 + 2*k1 + 0.45, 0.25, color="0.2", lw=0.8, style="<|-|>")
    label(ax, -4.6 + 2*k1 + 0.6, 0.25, "Δk", fontsize=9, ha="left")
    label(ax, -3.5, -0.85, "n(2ω) > n(ω):\nthe harmonic outruns\nthe polarization that makes it",
          fontsize=8.5, va="top")
    # harmonic field along the crystal
    z0, y0, L, H = -0.6, -1.1, 5.4, 2.4
    _time_axes(ax, z0, y0, L + 0.3, H, xlabel="z", ylabel="harmonic field")
    Lc = 0.6
    z = np.linspace(0, L, 600)
    pm = z/L
    mis = np.abs(np.sin(np.pi*z/(2*Lc)))*2*Lc/(np.pi*L)
    # quasi-phase matched: field ~ |sum over domains of sign * exp(i dk z)|
    dk = np.pi/Lc
    sign = np.where(np.floor(z/Lc) % 2 == 0, 1.0, -1.0)
    qpm = np.abs(np.cumsum(sign*np.exp(1j*dk*z))*(z[1] - z[0]))/L
    ax.plot(z0 + z, y0 + H*0.95*pm, color=GREEN, lw=1.6)
    ax.plot(z0 + z, y0 + H*0.95*qpm, color=IMAGING, lw=1.4)
    ax.plot(z0 + z, y0 + H*0.95*mis, color=LASER, lw=1.2)
    label(ax, z0 + L - 0.1, y0 + H*0.95 + 0.05, "phase matched, Δk = 0", fontsize=8.5, ha="right",
          va="bottom", color=GREEN)
    label(ax, z0 + L + 0.05, y0 + H*0.95*qpm[-1], "quasi-phase\nmatched", fontsize=8.5, ha="left",
          color=IMAGING)
    label(ax, z0 + L + 0.05, y0 + 0.25, "mismatched:\ngrows over L$_c$ = π/Δk only", fontsize=8.5,
          ha="left", color=LASER)
    # poled domains
    for j in range(int(L/Lc)):
        ax.add_patch(mp.Rectangle((z0 + j*Lc, y0 - 0.55), Lc, 0.28,
                                  facecolor=GLASS if j % 2 == 0 else "#9fc3e0", edgecolor=EDGE, lw=0.5))
        label(ax, z0 + (j + 0.5)*Lc, y0 - 0.41, "+" if j % 2 == 0 else "−", fontsize=8)
    label(ax, z0 + L/2, y0 - 0.65, "poled crystal: sign of χ$^{(2)}$ flipped every L$_c$, period Λ = 2π/Δk",
          fontsize=8.5, va="top")
    _finish(ax, (-4.9, 7.2), (-2.2, 1.6), title)


def parametric_processes(ax, title=None):
    """Sketch of parametric amplification
    (notebook 711, parametric amplification and OPOs). Left: energy diagram, a pump photon omega_p
    splits at a virtual level into a signal omega_s and an idler omega_i,
    omega_p = omega_s + omega_i. Middle: momentum, the phase matching
    k_p = k_s + k_i (+ 2 pi/Lambda in a poled crystal). Right: a singly
    resonant optical parametric oscillator: the pump passes a nonlinear
    crystal between two mirrors that reflect only the signal; the idler
    leaves after one pass.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    # energy diagram
    ax.plot([-5.6, -3.8], [-1.0, -1.0], color="0.2", lw=1.4)
    ax.plot([-5.6, -3.8], [1.0, 1.0], color="0.45", lw=1.0, ls="--")
    label(ax, -3.75, 1.0, "virtual\nlevel", fontsize=8, ha="left", color="0.45")
    label(ax, -3.75, -1.0, "ground", fontsize=8, ha="left", color="0.3")
    arrow(ax, -5.3, -1.0, -5.3, 1.0, color=GREEN, lw=2.2, mutation_scale=12)
    label(ax, -5.4, 0.0, "ω$_p$", fontsize=10, ha="right", color=GREEN)
    arrow(ax, -4.7, 1.0, -4.7, -0.15, color=LASER, lw=2.0, mutation_scale=12)
    label(ax, -4.62, 0.45, "ω$_s$", fontsize=10, ha="left", color=LASER)
    arrow(ax, -4.7, -0.15, -4.7, -1.0, color="#8c564b", lw=1.6, mutation_scale=12)
    label(ax, -4.62, -0.6, "ω$_i$", fontsize=10, ha="left", color="#8c564b")
    label(ax, -4.6, -1.4, "energy: ω$_p$ = ω$_s$ + ω$_i$", fontsize=9, va="top")
    # momentum triangle
    p0 = np.array([-2.6, -0.8])
    ks, ki = np.array([1.3, 0.75]), np.array([0.9, -0.35])
    arrow(ax, *p0, *(p0 + ks + ki), color=GREEN, lw=1.8, mutation_scale=12)
    arrow(ax, *p0, *(p0 + ks), color=LASER, lw=1.6, mutation_scale=12)
    arrow(ax, *(p0 + ks), *(p0 + ks + ki), color="#8c564b", lw=1.4, mutation_scale=12)
    label(ax, *(p0 + ks/2 + [-0.15, 0.2]), "k$_s$", fontsize=10, color=LASER)
    label(ax, *(p0 + ks + ki/2 + [0.25, 0.1]), "k$_i$", fontsize=10, color="#8c564b")
    label(ax, *(p0 + (ks + ki)/2 + [0.1, -0.3]), "k$_p$", fontsize=10, color=GREEN)
    label(ax, -1.5, -1.4, "momentum: k$_p$ = k$_s$ + k$_i$\n(+ 2π/Λ with poling)", fontsize=9, va="top")
    # singly resonant OPO
    zc = 2.8
    for zm, txt in ((0.8, "M1: HR signal,\nHT pump"), (4.8, "M2: 98 % signal,\nHT idler")):
        ax.add_patch(mp.Rectangle((zm - 0.06, -0.9), 0.12, 1.8, facecolor=GLASS, edgecolor=EDGE, lw=1.0))
        label(ax, zm, -1.0, txt, fontsize=8, va="top")
    ax.add_patch(mp.Rectangle((zc - 0.9, -0.35), 1.8, 0.7, facecolor="#f0e6f6", edgecolor="0.4", lw=1.0,
                              zorder=3))
    for j in range(6):
        ax.plot([zc - 0.9 + j*0.3]*2, [-0.35, 0.35], color="0.6", lw=0.5, zorder=4)
    label(ax, zc, 0.5, "PPLN crystal", fontsize=8.5, va="bottom")
    arrow(ax, -0.2, 0.0, 0.75, 0.0, color=GREEN, lw=2.0, text="pump", text_pos=(0.1, 0.18),
          fontsize=8.5)
    ax.plot([0.86, 4.74], [0.0, 0.0], color=GREEN, lw=1.6, alpha=0.8)
    for y in (0.65, 0.75):
        ax.plot([0.86, 4.74], [y, y], color=LASER, lw=1.2)
    label(ax, 1.6, 0.82, "signal resonates", fontsize=8.5, va="bottom", color=LASER)
    arrow(ax, 4.86, 0.7, 5.9, 0.7, color=LASER, lw=1.2, text="signal", text_pos=(5.4, 0.85),
          fontsize=8.5)
    arrow(ax, 4.86, -0.15, 5.9, -0.15, color="#8c564b", lw=1.6, text="idler", text_pos=(5.4, 0.0),
          fontsize=8.5)
    arrow(ax, 4.86, -0.45, 5.9, -0.45, color=GREEN, lw=1.0, text="residual pump",
          text_pos=(5.4, -0.6), fontsize=8)
    _finish(ax, (-5.9, 6.3), (-1.8, 1.4), title)


def kerr_self_focusing(ax, title=None):
    """Sketch of self-focusing (notebook 712, Kerr effect and self-focusing).
    A Gaussian beam enters a Kerr medium, n = n0 + n2 I. The index is
    highest on the axis, where the intensity is, so the medium acts as a
    positive lens that the beam writes itself. Below the critical power
    P_cr = 3.77 lambda^2/(8 pi n0 n2) diffraction wins and the beam spreads;
    above it the lens gets stronger as the beam contracts and the beam
    collapses at a finite distance.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    ax.add_patch(mp.Rectangle((0.0, -1.3), 5.2, 2.6, facecolor=GLASS, edgecolor=EDGE, lw=1.0, alpha=0.6))
    label(ax, 2.6, 1.42, "Kerr medium: n = n$_0$ + n$_2$I", fontsize=9, va="bottom", color=EDGE)
    # incoming Gaussian profile
    yy = np.linspace(-1.1, 1.1, 120)
    prof = np.exp(-2*yy**2/0.5**2)
    ax.fill_betweenx(yy, -1.6, -1.6 + 0.6*prof, color=LASER, alpha=0.3, lw=0)
    ax.plot(-1.6 + 0.6*prof, yy, color=LASER, lw=1.1)
    label(ax, -1.3, -1.35, "intensity I(r)", fontsize=8.5, va="top", color=LASER)
    # index profile inside the medium
    ax.plot(0.25 + 0.5*prof, yy, color=EDGE, lw=1.1)
    label(ax, 0.55, -1.15, "n(r)", fontsize=8.5, color=EDGE)
    # rays below and above P_cr
    z_c = 4.2
    for y0 in np.linspace(-0.6, 0.6, 7):
        ax.plot([-1.6, 0.0], [y0, y0], color=LASER, lw=0.8)
        zz = np.linspace(0, z_c, 60)
        ax.plot(zz, y0*(1 - (zz/z_c)**1.6), color=LASER, lw=0.8)
    ax.plot([z_c], [0], "*", ms=11, color=LASER, zorder=5)
    label(ax, z_c, -0.35, "collapse", fontsize=8.5, va="top", color=LASER)
    label(ax, 2.0, 0.85, "P > P$_{cr}$: the beam writes\nitself a positive lens", fontsize=8.5,
          color="0.2")
    # comparison: linear diffraction (dashed envelope)
    zz = np.linspace(0, 5.2, 60)
    for s in (1, -1):
        ax.plot(zz, s*0.6*np.sqrt(1 + (zz/4.0)**2), color="0.45", lw=0.9, ls="--")
    label(ax, 5.3, 0.9, "P < P$_{cr}$:\ndiffraction wins", fontsize=8.5, ha="left", color="0.4")
    label(ax, 2.6, -1.55, "P$_{cr}$ = 3.77 λ²/(8π n$_0$ n$_2$), independent of the beam size",
          fontsize=9, va="top")
    _finish(ax, (-1.9, 7.0), (-2.0, 1.8), title)


def _chirped_pulse(ax, z0, y0, t, env, inst, sx, sy, cmap="coolwarm_r"):
    """Draw a pulse envelope coloured by its instantaneous frequency
    (red = low, blue = high)."""

    import matplotlib.pyplot as plt
    cm = plt.get_cmap(cmap)
    for k in range(len(t) - 1):
        c = cm(0.5 + 0.5*np.clip(inst[k], -1, 1))
        ax.fill_between(z0 + sx*t[k:k + 2], y0, y0 + sy*env[k:k + 2], color=c, alpha=0.55, lw=0)
    ax.plot(z0 + sx*t, y0 + sy*env, color="0.2", lw=1.0)


def dispersion_broadening(ax, title=None):
    """Sketch of a pulse in a dispersive fibre
    (notebook 723, pulse broadening). The input pulse is short and unchirped. Its frequencies
    travel at different group velocities: with the anomalous dispersion of
    silica at 1550 nm (beta2 < 0) blue runs ahead and red falls behind.
    After the length L the pulse is longer, lower and chirped,
    T1 = T0 sqrt(1 + (L/L_D)^2) with L_D = T0^2/abs(beta2); once it leaks
    into the neighbouring bit slots the ones and zeros can no longer be
    told apart. Colour shows the instantaneous frequency.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    t = np.linspace(-1.5, 1.5, 200)
    _time_axes(ax, -4.6, -0.6, 3.2, 1.5, ylabel="power")
    _chirped_pulse(ax, -3.0, -0.6, t, np.exp(-t**2/0.12), 0*t, 1.0, 1.3)
    label(ax, -3.0, -0.95, "input: T$_0$, unchirped", fontsize=8.5, va="top")
    # fibre
    ax.add_patch(mp.FancyBboxPatch((-1.0, -0.18), 2.6, 0.36, boxstyle="round,pad=0.02,rounding_size=0.15",
                                   facecolor="#f4f0e2", edgecolor="0.4", lw=1.0))
    ax.plot([-1.0, 1.6], [0, 0], color="#e8b84a", lw=2.0)
    label(ax, 0.3, 0.35, "fibre, length L, β$_2$ < 0", fontsize=8.5, va="bottom")
    arrow(ax, -1.3, 0, -1.05, 0, color="0.3", lw=0.8)
    arrow(ax, 1.65, 0, 1.9, 0, color="0.3", lw=0.8)
    # output
    _time_axes(ax, 2.0, -0.6, 3.6, 1.5, ylabel="power")
    w = 0.12*3.0**2
    _chirped_pulse(ax, 3.8, -0.6, t, 0.42*np.exp(-t**2/w), -t/1.2, 1.0, 1.3)
    label(ax, 3.8, -0.95, "output: T$_1$ = T$_0$√(1 + (L/L$_D$)²)", fontsize=8.5, va="top")
    label(ax, 2.6, 0.25, "blue\nahead", fontsize=8, color="#3b6fb6")
    label(ax, 5.0, 0.25, "red\nbehind", fontsize=8, color="#b8473c")
    # bit slots
    for tb in (-1.2, 1.2):
        ax.plot([3.8 + tb]*2, [-0.6, 0.85], color="0.55", lw=0.7, ls=":")
    label(ax, 3.8, 0.95, "bit slot", fontsize=8, va="bottom", color="0.45")
    label(ax, 0.3, -1.45, "L$_D$ = T$_0$²/|β$_2$|: 18 km for a 20 ps pulse in standard fibre at 1550 nm",
          fontsize=9, va="top")
    _finish(ax, (-4.9, 6.0), (-1.9, 1.3), title)


def spm_chirp(ax, title=None):
    """Sketch of self-phase modulation and the soliton
    (notebook 726, SPM and solitons in fibres). Left: the Kerr effect gives the pulse a nonlinear
    phase that follows its power, phi_NL(t) = gamma P(t) z. Its slope is a
    frequency shift, delta omega = -d phi_NL/dt: the leading edge is shifted
    to the red, the trailing edge to the blue, and the spectrum broadens.
    Right: anomalous dispersion (beta2 < 0) chirps the pulse the opposite
    way. When the two balance, N^2 = L_D/L_NL = 1, the pulse keeps its shape:
    the fundamental soliton.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    t = np.linspace(-1.5, 1.5, 200)
    env = np.exp(-t**2/0.25)
    d_om = 2*t/0.25*env
    d_om = d_om/np.abs(d_om).max()
    # SPM
    _time_axes(ax, -5.2, 0.0, 3.4, 1.3, ylabel="P(t), φ$_{NL}$(t)")
    _chirped_pulse(ax, -3.5, 0.0, t, env, d_om, 1.0, 1.1)
    label(ax, -3.5, 1.35, "SPM: φ$_{NL}$ = γ P(t) z", fontsize=9, va="bottom")
    _time_axes(ax, -5.2, -1.6, 3.4, 0.0)
    ax.plot([-5.2, -1.8], [-1.6, -1.6], color="0.35", lw=0.8)
    ax.plot(-3.5 + t, -1.6 + 0.6*d_om, color="0.2", lw=1.2)
    label(ax, -5.25, -1.6, "δω", fontsize=9, ha="right")
    label(ax, -4.3, -1.1, "red\nfront", fontsize=8, color="#b8473c")
    label(ax, -2.7, -2.1, "blue\nback", fontsize=8, color="#3b6fb6")
    label(ax, -3.5, -2.55, "δω = −∂φ$_{NL}$/∂t", fontsize=9, va="top")
    # anomalous dispersion
    _time_axes(ax, -0.8, 0.0, 3.4, 1.3)
    _chirped_pulse(ax, 0.9, 0.0, t, env, -d_om, 1.0, 1.1)
    label(ax, 0.9, 1.35, "dispersion, β$_2$ < 0", fontsize=9, va="bottom")
    label(ax, 0.9, -0.45, "blue runs ahead,\nred falls behind", fontsize=8.5, va="top")
    # balance
    label(ax, -1.3, 0.55, "+", fontsize=16)
    label(ax, 3.0, 0.55, "=", fontsize=16)
    _time_axes(ax, 3.4, 0.0, 3.0, 1.3)
    _chirped_pulse(ax, 4.9, 0.0, t, 1/np.cosh(t/0.35), 0*t, 1.0, 1.1)
    label(ax, 4.9, 1.35, "soliton: shape kept", fontsize=9, va="bottom")
    for zc in (-3.5, 0.9, 4.9):
        ax.plot([zc, zc], [0.0, 1.2], color="0.55", lw=0.6, ls=":")
    label(ax, 4.9, -0.45, "P$_0$ = |β$_2$|/(γ T$_0$²),\nN² = L$_D$/L$_{NL}$ = 1", fontsize=8.5, va="top")
    _finish(ax, (-5.6, 6.6), (-2.9, 1.8), title)


def high_na_focus(ax, theta_max=55.0, title=None):
    """Sketch of a high NA focus (notebook 104, vectorial diffraction). An
    aplanatic lens bends each ray of an x polarized collimated beam towards
    the focus. The field stays perpendicular to the ray (k . E = 0), so on
    the tilted rays it gets a component along z: E_z = -E_x tan(theta) for
    one plane wave. Near the axis the E_z of opposite rays cancel, off axis
    they add up to two lobes along x. A scalar theory, which treats E_x on
    its own, misses this once sin(theta) is no longer small.

    Parameters
    ----------
    ax : matplotlib Axes
    theta_max : number, optional
        Half angle of the marginal ray in degrees, NA = n sin(theta_max).
    title : str, optional
    """

    h, zf = 1.4, 2.0
    lens(ax, 0.0, h + 0.15)
    label(ax, 0.0, -h - 0.3, "aplanatic lens", fontsize=9, va="top")
    th = np.deg2rad(theta_max)
    R = h/np.sin(th)
    zf = R*np.cos(th)
    for y0 in np.linspace(-h, h, 7):
        a = np.arcsin(y0/R)
        z1 = zf - R*np.cos(a)
        ax.plot([-2.2, 0.0], [y0, y0], color=IMAGING, lw=0.9)
        ax.plot([0.0, zf], [y0, 0.0], color=IMAGING, lw=0.9)
        # E field before the lens: along x (up in the drawing)
        ax.annotate("", xy=(-1.4, y0 + 0.17), xytext=(-1.4, y0 - 0.17),
                    arrowprops=dict(arrowstyle="-|>", color=LASER, lw=1.1, mutation_scale=8))
        # after the lens: perpendicular to the ray
        zm, ym = 0.45*zf, 0.55*y0
        d = np.array([zf, -y0])/np.hypot(zf, y0)
        e = np.array([d[1], -d[0]])*(-1)
        ax.annotate("", xy=(zm + 0.17*e[0], ym + 0.17*e[1]), xytext=(zm - 0.17*e[0], ym - 0.17*e[1]),
                    arrowprops=dict(arrowstyle="-|>", color=LASER, lw=1.1, mutation_scale=8))
    ax.plot([zf], [0], "o", color=IMAGING, ms=4)
    ax.plot([0.0, zf + 0.6], [0, 0], color="0.6", lw=0.6, ls="-.")
    # marginal angle
    arc = np.linspace(np.pi - th, np.pi, 30)
    ax.plot(zf + 0.6*np.cos(arc), 0.6*np.sin(arc), color="0.3", lw=0.8)
    label(ax, zf - 0.75, 0.22, "θ", fontsize=10)
    label(ax, -1.4, h + 0.5, "E along x", fontsize=9, color=LASER)
    label(ax, 0.9*zf, h + 0.5, r"E $\perp$ k: tilted rays carry E$_z$", fontsize=9, color=LASER, ha="left")
    # decomposition of the marginal field
    z0, y0 = zf + 1.4, 0.2
    e = np.array([np.sin(th), np.cos(th)])
    arrow(ax, z0, y0, z0 + 0.9*e[0], y0 + 0.9*e[1], color=LASER, lw=1.6)
    arrow(ax, z0, y0, z0, y0 + 0.9*e[1], color="0.45", lw=1.0)
    arrow(ax, z0, y0, z0 + 0.9*e[0], y0, color="0.45", lw=1.0)
    ax.plot([z0 + 0.9*e[0]]*2, [y0, y0 + 0.9*e[1]], color="0.6", lw=0.6, ls=":")
    label(ax, z0 - 0.08, y0 + 0.45*e[1], "E$_x$", fontsize=9, ha="right")
    label(ax, z0 + 0.45*e[0], y0 - 0.15, "E$_z$", fontsize=9, va="top")
    label(ax, z0 + 0.45, y0 - 0.55, "marginal ray:\nE$_z$/E$_x$ = ±tan θ", fontsize=8.5, va="top")
    label(ax, 1.0, -h - 0.75, "NA = n sin θ$_{max}$; scalar optics fails when sin θ is not small",
          fontsize=9, va="top")
    _finish(ax, (-2.4, zf + 2.6), (-h - 1.2, h + 0.8), title)


def tilted_plane(ax, theta=35.0, title=None):
    """Sketch of propagation onto a tilted plane (notebook 102, tilted planes).
    The field is known on the plane z = 0; the observation plane passes
    through r0 = (0, 0, z0) and is rotated by R, here by theta about the y
    axis, with its own axes x_hat and normal n_hat. A plane wave with the
    wave vector k arrives with the transverse wave numbers of
    k_hat = R^T k, which are no longer on a uniform grid. The beam's
    footprint on the plane grows by 1/cos(theta), and the two halves of the
    plane see the beam at different distances.

    Parameters
    ----------
    ax : matplotlib Axes
    theta : number, optional
        Tilt in degrees.
    title : str, optional
    """

    th = np.deg2rad(theta)
    z0 = 4.0
    # source plane
    ax.plot([0, 0], [-1.6, 1.6], color="0.3", lw=1.6)
    label(ax, 0.0, -1.8, "source plane z = 0\nfield u(x, y, 0)", fontsize=9, va="top")
    # beam
    zz = np.linspace(0, 5.6, 50)
    w = 0.45*np.sqrt(1 + (zz/4.0)**2)
    band(ax, zz, w, zz, -w, color=LASER, alpha=0.18)
    ax.plot([0, 5.8], [0, 0], color="0.6", lw=0.6, ls="-.")
    label(ax, 5.9, 0.0, "z", fontsize=9, ha="left")
    # tilted plane
    L = 1.7
    xh = np.array([np.sin(th), np.cos(th)])          # in-plane axis (z, x components)
    nh = np.array([np.cos(th), -np.sin(th)])
    ax.plot([z0 - L*xh[0], z0 + L*xh[0]], [-L*xh[1], L*xh[1]], color=EDGE, lw=2.0)
    ax.plot([z0, z0], [-1.6, 1.6], color="0.6", lw=0.8, ls=":")
    label(ax, z0, -1.8, "parallel plane", fontsize=8, va="top", color="0.5")
    arrow(ax, z0, 0, z0 + 0.9*xh[0], 0.9*xh[1], color=EDGE, lw=1.3)
    label(ax, z0 + 0.9*xh[0] + 0.1, 0.9*xh[1], r"$\hat{x}$", fontsize=10, ha="left", color=EDGE)
    arrow(ax, z0, 0, z0 + 0.9*nh[0], 0.9*nh[1], color=EDGE, lw=1.3)
    label(ax, z0 + 0.9*nh[0] + 0.1, 0.9*nh[1] - 0.1, r"$\hat{n}$", fontsize=10, ha="left", color=EDGE)
    arc = np.linspace(np.pi/2 - th, np.pi/2, 20)
    ax.plot(z0 + 1.2*np.cos(arc), 1.2*np.sin(arc), color="0.3", lw=0.8)
    label(ax, z0 + 0.4, 1.4, "θ", fontsize=10)
    ax.plot([z0], [0], "o", color=EDGE, ms=4)
    label(ax, z0 + 0.15, -0.25, "r$_0$", fontsize=9, ha="left")
    label(ax, z0 + 1.4, -1.55, "tilted plane, axes R e$_x$, R e$_y$,\nnormal R e$_z$", fontsize=9,
          color=EDGE)
    # a plane wave
    arrow(ax, 0.6, 1.1, 1.8, 1.4, color=IMAGING, lw=1.3, text="k", text_pos=(1.3, 1.5),
          fontsize=10)
    label(ax, 2.2, 2.0, r"on the tilted plane: $\hat{k} = R^T k$, a non-uniform set of $(\hat{k}_x, \hat{k}_y)$",
          fontsize=9, color=IMAGING)
    _finish(ax, (-0.6, 6.3), (-2.5, 2.3), title)


def wpm_slices(ax, title=None):
    """Sketch of the wave propagation method
    (notebook 105, wave propagation method). The medium
    with the index n(x, z), here a lens shaped inclusion, is cut into thin
    slices dz. In each slice the field is decomposed into plane waves
    (an FFT), and each plane wave advances at each point x by the local
    k_z(x) = sqrt(n(x)^2 k0^2 - k_x^2). Inside the glass the phase advances
    faster, so the plane wave entering the slices leaves with a curved
    wavefront.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    yy = np.linspace(-1.2, 1.2, 80)
    th = 0.55*(1 - (yy/1.25)**2)
    ax.add_patch(mp.Polygon(np.c_[np.r_[2.0 - th, (2.0 + th)[::-1]], np.r_[yy, yy[::-1]]],
                            closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1.0, zorder=1))
    label(ax, 2.0, 1.55, "n(x, z)", fontsize=9, color=EDGE)
    zs = np.arange(0.4, 4.0, 0.3)
    for z in zs:
        ax.plot([z, z], [-1.5, 1.5], color="0.6", lw=0.6, ls=":")
    arrow(ax, 1.9, -1.75, 2.2, -1.75, color="0.3", lw=0.8, style="<|-|>")
    label(ax, 2.05, -1.9, "Δz", fontsize=9, va="top")
    # wavefronts: flat before, curved behind
    for z in (-0.2, 0.15):
        ax.plot([z, z], [-1.3, 1.3], color=IMAGING, lw=1.4)
    for dz in (0.0, 0.35, 0.7):
        ax.plot(4.0 + dz + 0.9*(yy/1.25)**2*0.6, yy, color=IMAGING, lw=1.4)
    arrow(ax, -0.9, 0, -0.35, 0, color=IMAGING, lw=1.2)
    label(ax, -0.1, -1.55, "plane wave", fontsize=9, color=IMAGING)
    label(ax, 4.7, -1.55, "curved wavefront", fontsize=9, color=IMAGING)
    # one slice explained
    label(ax, 5.9, 0.75, "in each slice:", fontsize=9, ha="left")
    label(ax, 5.9, 0.45, "Ũ(k$_x$) = FFT of the field\n"
          "U(x, z + Δz) = Σ Ũ(k$_x$) e$^{ik_x x}$ e$^{ik_z(x)Δz}$\n"
          "k$_z$(x) = √(n(x)²k$_0$² − k$_x$²)", fontsize=9, ha="left", va="top")
    _finish(ax, (-1.0, 9.6), (-2.2, 1.8), title)


def gaussian_beam(ax, title=None):
    """Sketch of a Gaussian beam (notebook 110, Gaussian beams): the beam radius
    w(z) = w0 sqrt(1 + (z/z_R)^2) with the waist w0 at z = 0 and the
    Rayleigh length z_R = pi w0^2/lambda, where the area has doubled; the
    wavefronts, flat at the waist, most curved at z = +-z_R, spherical in
    the far field; the divergence theta = lambda/(pi w0); and the Gouy phase
    psi(z) = arctan(z/z_R), which adds up to pi from one far field to the
    other.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    zR, w0 = 1.2, 0.45
    zz = np.linspace(-3.6, 3.6, 200)
    w = w0*np.sqrt(1 + (zz/zR)**2)
    band(ax, zz, w, zz, -w, color=LASER, alpha=0.2, lw=1.4)
    ax.plot([-3.8, 3.9], [0, 0], color="0.6", lw=0.6, ls="-.")
    label(ax, 4.0, 0.0, "z", fontsize=9, ha="left")
    # asymptotes
    for s in (1, -1):
        ax.plot([-3.6, 3.6], [-3.6*w0/zR*s, 3.6*w0/zR*s], color="0.5", lw=0.7, ls="--")
    # wavefronts
    for z in (-2.6, -1.2, 0.0, 1.2, 2.6):
        R = z*(1 + (zR/z)**2) if z else np.inf
        wz = w0*np.sqrt(1 + (z/zR)**2)
        y = np.linspace(-wz, wz, 40)
        zc = z - (y**2/(2*R) if np.isfinite(R) else 0*y)
        ax.plot(zc + (y**2/(2*R)*2 if np.isfinite(R) else 0*y), y, color=IMAGING, lw=1.1)
    # waist and Rayleigh length
    arrow(ax, 0.0, 0.0, 0.0, w0, color="0.2", lw=0.9, style="<|-|>")
    label(ax, 0.1, w0/2, "w$_0$", fontsize=9, ha="left")
    for z in (-zR, zR):
        ax.plot([z, z], [-1.4, -w0*np.sqrt(2) - 0.05], color="0.5", lw=0.6, ls=":")
    arrow(ax, 0.0, -1.3, zR, -1.3, color="0.2", lw=0.9, style="<|-|>")
    label(ax, zR/2, -1.45, "z$_R$ = πw$_0$²/λ", fontsize=9, va="top")
    label(ax, 3.0, 1.75, "θ = λ/(πw$_0$)", fontsize=9, color="0.4")
    label(ax, -2.6, 1.6, "w(z) = w$_0$√(1 + (z/z$_R$)²)", fontsize=9, color=LASER)
    label(ax, 0.0, 1.55, "wavefronts: flat at the waist,\nmost curved at ±z$_R$", fontsize=9,
          color=IMAGING)
    label(ax, 0.0, -2.0, "Gouy phase ψ(z) = arctan(z/z$_R$): π from far field to far field",
          fontsize=9, va="top")
    _finish(ax, (-3.9, 4.3), (-2.5, 2.1), title)


def layer_stack(ax, title=None):
    """Sketch of a thin film stack (notebook 201, layer stacks). Light from the
    ambient medium 0 meets layers j = 1, 2, 3 with the indices n_j and the
    thicknesses d_j on a substrate. Each interface splits the light; the
    partial waves reflected at all interfaces interfere, with the phase
    delta_j = k0 n_j d_j cos(theta_j) per pass through layer j. The transfer
    matrix method adds them all up and gives R, T and the absorptance
    A = 1 - R - T. A quarter wave layer (n_j d_j = lambda/4) sends back
    the reflections of its two faces in antiphase (anti-reflection) or, in
    a stack of alternating indices, all in phase (Bragg mirror).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    tops = [0.0, -0.5, -0.85, -1.45]
    cols = ["#e3eef8", "#b9d3ea", "#e3eef8"]
    for j in range(3):
        ax.add_patch(mp.Rectangle((-0.5, tops[j + 1]), 6.0, tops[j] - tops[j + 1], facecolor=cols[j],
                                  edgecolor=EDGE, lw=0.8))
        label(ax, 5.7, (tops[j] + tops[j + 1])/2, f"n$_{j + 1}$, d$_{j + 1}$", fontsize=9, ha="left")
    ax.add_patch(mp.Rectangle((-0.5, -2.3), 6.0, 0.85, facecolor="0.85", edgecolor=EDGE, lw=0.8))
    label(ax, 5.7, -1.85, "substrate", fontsize=9, ha="left")
    label(ax, 5.7, 0.4, "medium 0", fontsize=9, ha="left")
    # zig-zag ray through the stack
    t = np.tan(np.deg2rad(35))
    z, y = 0.0, 1.0
    zi = z + (y - 0)*t
    ax.plot([0.0, zi], [1.0, 0.0], color=IMAGING, lw=1.6)
    pts = [(zi, 0.0)]
    tt = [0.45, 0.6, 0.45]
    for k in range(3):
        z0, y0 = pts[-1]
        j = k % 3
        pts.append((z0 + (tops[j] - tops[j + 1])*tt[j], tops[j + 1]))
    # forward path
    zz, yy = zip(*pts)
    ax.plot(zz, yy, color=IMAGING, lw=1.3)
    ax.plot([zz[-1], zz[-1] + 0.85*0.4], [tops[3], -2.3], color=IMAGING, lw=1.1)
    # reflections from each interface go back up
    for k, (zk, yk) in enumerate(pts):
        zu, yu = zk, yk
        for j in range(k - 1, -1, -1):
            zn = zu + (tops[j] - tops[j + 1])*tt[j]
            ax.plot([zu, zn], [yu, tops[j]], color=STRAY, lw=0.9, alpha=0.8)
            zu, yu = zn, tops[j]
        ax.plot([zu, zu + 1.0*t*0.8], [0.0, 0.8], color=STRAY, lw=1.1 - 0.15*k, alpha=0.9)
    label(ax, 0.2, 1.2, "incident", fontsize=9, color=IMAGING, ha="left")
    label(ax, 3.3, 1.0, "partial reflections interfere: R", fontsize=9, color=STRAY)
    label(ax, 1.9, -2.5, "transmitted: T", fontsize=9, color=IMAGING, va="top")
    label(ax, 2.5, -3.0, "phase per pass δ$_j$ = k$_0$n$_j$d$_j$cos θ$_j$,   A = 1 − R − T", fontsize=9,
          va="top")
    _finish(ax, (-0.7, 7.0), (-3.4, 1.5), title)


def mask_models(ax, title=None):
    """Sketch of the four mask models of notebook 811 (mask models compared),
    a line of absorber on a mask blank, each with the transmission it
    assumes below. Kirchhoff: an infinitely thin absorber with the nominal
    transmission and phase, cut off sharply at the edge. Film: the same
    shape, but with the transmission of the real absorber film, which
    depends on the angle and the polarization. Boundary layer: the film
    model plus a strip of width w at each edge with its own complex
    transmission, fitted to rigorous results. RCWA: the absorber with its
    real thickness, Maxwell's equations solved for each source point; light
    is shadowed and diffracted at the walls.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    names = ["Kirchhoff", "film", "boundary layer", "RCWA"]
    for k, name in enumerate(names):
        z0 = 4.0*k
        ax.add_patch(mp.Rectangle((z0, 0.6), 3.2, 0.25, facecolor=GLASS, edgecolor=EDGE, lw=0.8))
        thick = 0.45 if k == 3 else 0.06
        col = "0.25" if k == 0 else "#7d6a55"
        ax.add_patch(mp.Rectangle((z0 + 1.0, 0.6 - thick), 1.2, thick, facecolor=col, edgecolor="0.2",
                                  lw=0.6))
        if k == 2:
            for ze in (z0 + 0.85, z0 + 2.2):
                ax.add_patch(mp.Rectangle((ze, 0.6 - thick), 0.15, thick, facecolor=LASER,
                                          edgecolor="none", alpha=0.8))
        label(ax, z0 + 1.6, 1.35, name, fontsize=10)
        # illumination
        for zi in (z0 + 0.4, z0 + 1.6, z0 + 2.8):
            ax.annotate("", xy=(zi + 0.1, 0.9), xytext=(zi - 0.1, 1.15),
                        arrowprops=dict(arrowstyle="-|>", color=ILLUMINATION, lw=0.9, mutation_scale=7))
        # transmission profile
        zz = np.linspace(z0, z0 + 3.2, 300)
        inside = (zz > z0 + 1.0) & (zz < z0 + 2.2)
        base = -0.4
        if k == 0:
            t = np.where(inside, 0.25, 1.0)
        elif k == 1:
            t = np.where(inside, 0.3, 1.0)
        elif k == 2:
            t = np.where(inside, 0.3, 1.0)
            edge = ((zz > z0 + 0.85) & (zz < z0 + 1.0)) | ((zz > z0 + 2.2) & (zz < z0 + 2.35))
            t = np.where(edge, 0.6, t)
        else:
            s = 0.08
            t = 1 - 0.72*(0.5*(np.tanh((zz - z0 - 1.0)/s) - np.tanh((zz - z0 - 2.2)/s)))
            t = t + 0.12*np.exp(-((zz - z0 - 0.75)/0.15)**2) + 0.12*np.exp(-((zz - z0 - 2.45)/0.15)**2)
        ax.plot([z0, z0 + 3.2], [base - 0.75, base - 0.75], color="0.6", lw=0.6)
        ax.plot(zz, base - 0.75 + 0.75*t, color=IMAGING, lw=1.3)
        sub = ["nominal t, sharp edge", "t(θ, pol.) of the film", "film + edge strips\nfitted to RCWA",
               "thick absorber,\nMaxwell per source point"][k]
        label(ax, z0 + 1.6, -1.4, sub, fontsize=8.5, va="top")
    label(ax, -0.3, -0.75, "|t|", fontsize=9, ha="right", color=IMAGING)
    _finish(ax, (-0.8, 15.5), (-2.2, 1.7), title)


def _hatched_box(ax, z, y, w, h, text=None, fontsize=8.5, color="#9aa7b3"):
    ax.add_patch(_patches().Rectangle((z, y), w, h, facecolor="#eef1f4", edgecolor=color, hatch="////",
                                      lw=0.8, zorder=1))
    if text:
        label(ax, z + w/2, y + h/2, text, fontsize=fontsize, color="0.3", zorder=4,
              bbox=dict(facecolor="white", edgecolor="none", pad=1.0))


def fdtd_cell(ax, kind="periodic", title=None):
    """Sketch of an FDTD simulation cell.

    kind="periodic": one period of a grating or mask
    (notebooks 222 (FDTD periodic structures) and 812 (FDTD mask for lithography)). Bloch-periodic
    boundaries on the left and right replace the neighbouring periods (one drawn dashed): a field leaving
    on one side comes back on the other with the phase exp(i k_x L). Absorbing layers (PML) at
    the top and bottom swallow the outgoing light. A line source launches the plane wave, a
    monitor above it collects the reflected orders and one below the structure the transmitted
    orders, k_m = k_x + 2 pi m/L.

    kind="scatterer": an isolated object, here a sphere
    (notebook 225, 3D FDTD and nanojet). The cell is closed by PML on all sides. The plane wave
    is injected on the surface of a total-field/scattered-field (TFSF) box: inside, the total
    field; outside, only the scattered field, which flux planes around the box collect.

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"periodic", "scatterer"}, optional
    title : str, optional
    """

    mp = _patches()
    if kind == "periodic":
        L, H, d = 2.4, 4.4, 0.45
        for s in (-1,):
            ax.add_patch(mp.Rectangle((s*L, 0), L, H, facecolor="none", edgecolor="0.7", lw=0.8, ls="--"))
            ax.add_patch(mp.Rectangle((s*L + 0.8, 1.7), 0.8, 0.5, facecolor="0.85", edgecolor="0.6", lw=0.6,
                                      ls="--"))
        label(ax, -L/2, H + 0.15, "neighbour period\n(not simulated)", fontsize=8, va="bottom", color="0.5")
        _hatched_box(ax, 0, H - d, L, d, "PML")
        _hatched_box(ax, 0, 0, L, d, "PML")
        ax.add_patch(mp.Rectangle((0, d), L, 1.25 - d, facecolor="#f3f8fc", edgecolor="none"))
        label(ax, L - 0.1, 0.9, "exit medium", fontsize=8, ha="right", color="0.4")
        ax.add_patch(mp.Rectangle((0.7, 1.7), 1.0, 0.5, facecolor="#7d6a55", edgecolor="0.2", lw=0.8))
        label(ax, 1.2, 1.95, "structure", fontsize=7.5, color="white")
        ax.add_patch(mp.Rectangle((0, 2.2), L, 1.7 - 0.0, facecolor=GLASS, edgecolor="none", alpha=0.5))
        ax.plot([0, L], [3.4, 3.4], color=LASER, lw=2.0)
        label(ax, L + 0.1, 3.4, "source line, e$^{ik_x x}$", fontsize=8.5, ha="left", color=LASER)
        for z in (0.5, 1.2, 1.9):
            arrow(ax, z, 3.35, z + 0.15, 2.65, color=LASER, lw=1.0)
        ax.plot([0, L], [3.75, 3.75], color=IMAGING, lw=1.4, ls="--")
        label(ax, L + 0.1, 3.75, "monitor: reflected orders", fontsize=8.5, ha="left", color=IMAGING)
        ax.plot([0, L], [1.35, 1.35], color=IMAGING, lw=1.4, ls="--")
        label(ax, L + 0.1, 1.35, "monitor: transmitted orders", fontsize=8.5, ha="left", color=IMAGING)
        for z in (0, L):
            ax.plot([z, z], [0, H], color=EMISSION, lw=2.2)
        arrow(ax, L - 0.05, 3.0, L + 0.6, 3.0, color=EMISSION, lw=1.0)
        arrow(ax, -0.6, 3.0, 0.05, 3.0, color=EMISSION, lw=1.0)
        label(ax, L/2, -0.25, "one period L, Bloch boundaries: F(x + L) = F(x) e$^{ik_x L}$", fontsize=9,
              va="top", color=EMISSION)
        _finish(ax, (-L - 0.1, L + 2.9), (-0.7, H + 0.8), title)
    elif kind == "scatterer":
        W, d = 4.4, 0.45
        _hatched_box(ax, 0, 0, W, W)
        ax.add_patch(mp.Rectangle((d, d), W - 2*d, W - 2*d, facecolor="white", edgecolor="none", zorder=1))
        label(ax, W/2, W - d/2, "PML on all sides", fontsize=8.5, color="0.3")
        ax.add_patch(mp.Rectangle((0.9, 0.9), W - 1.8, W - 1.8, facecolor="none", edgecolor=IMAGING, lw=1.3,
                                  ls="--", zorder=3))
        label(ax, W/2, 0.7, "flux planes: scattered power", fontsize=8, color=IMAGING)
        ax.add_patch(mp.Rectangle((1.35, 1.35), W - 2.7, W - 2.7, facecolor="#fbeeec", edgecolor=LASER, lw=1.4,
                                  zorder=2))
        label(ax, W/2, 1.5, "TFSF box: total field", fontsize=8, color=LASER)
        ax.add_patch(mp.Circle((W/2, W/2 + 0.1), 0.45, facecolor=GLASS, edgecolor=EDGE, lw=1.2, zorder=4))
        ax.plot([d, W - d], [W/2 + 0.1]*2, color="0.6", lw=0.6, ls="-.", zorder=3)
        for s_ in (1, -1):
            ax.plot([W/2 + 0.45, W/2 + 1.0], [W/2 + 0.1 + s_*0.3, W/2 + 0.1 + s_*0.06], color=LASER, lw=0.9,
                    zorder=3)
        for y in (1.75, 2.3, 2.85):
            arrow(ax, 1.4, y, 1.75, y, color=LASER, lw=1.0)
        label(ax, W + 0.15, 2.6, "plane wave injected on the\nTFSF surface, travelling along +z;\n"
              "outside the box only the\nscattered field remains", fontsize=8.5, ha="left")
        label(ax, W + 0.15, 1.4, "sphere: compare with Mie", fontsize=8.5, ha="left", color=EDGE)
        _finish(ax, (-0.2, W + 3.4), (-0.3, W + 0.3), title)
    else:
        raise ValueError("kind must be 'periodic' or 'scatterer'")
