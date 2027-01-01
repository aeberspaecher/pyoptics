# Examples

The example notebooks illustrate the modules with examples whose physics
is easy to follow, and compare the numerics with analytic results wherever
an analytic solution exists. They are shown here with their stored outputs;
to run them yourself, see [Running the notebooks](#running-the-notebooks).

The notebooks are numbered in reading order: the hundreds digit is the
part, the tens digit the chapter, the last digit the place in the chapter.
Reading a chapter from its first notebook to its last is a good default; for
routes across the parts by background and interest, see {doc}`learning_paths`.

## 0xx Start here

Where everything fits, and a first course in rays for readers new to optics.

### Orientation (000–002)

From Maxwell's equations down to rays with the modules for each level of approximation and checks of all sign conventions, a first course in geometrical optics, and where the optical constants of matter come from.

- {doc}`000 Foundations and conventions <notebooks/000_foundations_conventions>`
- {doc}`001 Introduction to geometrical optics <notebooks/001_geometrical_optics_intro>`
- {doc}`002 Optical constants and Kramers-Kronig <notebooks/002_optical_constants_kramers_kronig>`

```{toctree}
:hidden:
:caption: 0xx Start here

notebooks/000_foundations_conventions
notebooks/001_geometrical_optics_intro
notebooks/002_optical_constants_kramers_kronig
```

## 1xx Waves: propagation, beams and coherence

Fields between planes, from the angular spectrum to tilted planes and inhomogeneous media; Gaussian and structured beams; coherence.

### Free-space propagation (100–107)

Scalar and vectorial propagation of fields between planes, onto tilted planes and through inhomogeneous media, the diffraction integrals compared against a rigorous solution, and diffraction gratings.

- {doc}`100 Free-space propagation <notebooks/100_propagation>`
- {doc}`101 Chirp-z transform <notebooks/101_chirp_z_transform>`
- {doc}`102 Tilted planes <notebooks/102_tilted_planes>`
- {doc}`103 Analytic phase propagation <notebooks/103_analytic_phase_propagation>`
- {doc}`104 Vectorial diffraction <notebooks/104_vectorial_diffraction>`
- {doc}`105 Wave propagation method <notebooks/105_wave_propagation_method>`
- {doc}`106 Diffraction integrals compared <notebooks/106_diffraction_integrals_compared>`
- {doc}`107 Diffraction gratings <notebooks/107_diffraction_gratings>`

### Beams and modes (110–118)

Gaussian and structured beams, ABCD matrices and resonators, beam quality, mode decompositions, ultrashort pulses and how to measure them.

- {doc}`110 Gaussian beams <notebooks/110_gaussian_beams>`
- {doc}`111 ABCD matrices <notebooks/111_abcd_matrices>`
- {doc}`112 Beam quality <notebooks/112_beam_quality>`
- {doc}`113 Mode analysis <notebooks/113_mode_analysis>`
- {doc}`114 Ince-Gaussian beams <notebooks/114_ince_gaussian_beams>`
- {doc}`115 Bessel and Airy beams <notebooks/115_bessel_airy_self_healing>`
- {doc}`116 Optical vortices <notebooks/116_optical_vortices>`
- {doc}`117 Ultrashort pulses <notebooks/117_ultrashort_pulses_lenses>`
- {doc}`118 Measuring ultrashort pulses <notebooks/118_measuring_ultrashort_pulses>`

### Coherence (120–121)

Spatial and temporal coherence, and how they measure stars; two-beam interference, fringe visibility and speckle.

- {doc}`120 Two-beam interference <notebooks/120_two_beam_interference>`
- {doc}`121 Coherence and stellar interferometry <notebooks/121_coherence_stellar_interferometry>`

```{toctree}
:hidden:
:caption: 1xx Waves: propagation, beams and coherence

notebooks/100_propagation
notebooks/101_chirp_z_transform
notebooks/102_tilted_planes
notebooks/103_analytic_phase_propagation
notebooks/104_vectorial_diffraction
notebooks/105_wave_propagation_method
notebooks/106_diffraction_integrals_compared
notebooks/107_diffraction_gratings
notebooks/110_gaussian_beams
notebooks/111_abcd_matrices
notebooks/112_beam_quality
notebooks/113_mode_analysis
notebooks/114_ince_gaussian_beams
notebooks/115_bessel_airy_self_healing
notebooks/116_optical_vortices
notebooks/117_ultrashort_pulses_lenses
notebooks/118_measuring_ultrashort_pulses
notebooks/120_two_beam_interference
notebooks/121_coherence_stellar_interferometry
```

## 2xx Light in matter

Interfaces, thin films and polarization; anisotropic crystals and the modulators built from them; full-wave Maxwell solvers (FDTD and FDFD) for structures on the scale of the wavelength.

### Interfaces and thin films (200–204)

Fresnel coefficients, multilayer stacks and coatings.

- {doc}`200 Interfaces and thin films <notebooks/200_interfaces_thin_films>`
- {doc}`201 Layer stacks <notebooks/201_layer_stacks>`
- {doc}`202 Stacks as transfer functions <notebooks/202_stack_transfer_functions>`
- {doc}`203 Coated laser mirror <notebooks/203_coated_laser_mirror>`
- {doc}`204 Light from an OLED <notebooks/204_light_from_an_oled>`

### Polarization, crystals and modulators (210–214)

Jones and Mueller calculus, anisotropic and gyrotropic media, and the devices that switch and steer light with them.

- {doc}`210 Jones and Mueller calculus <notebooks/210_jones_mueller_calculus>`
- {doc}`211 Crystal optics <notebooks/211_crystal_optics>`
- {doc}`212 Electro-optic modulators <notebooks/212_electro_optic_modulators>`
- {doc}`213 Liquid crystals <notebooks/213_liquid_crystals>`
- {doc}`214 Acousto-optics <notebooks/214_acousto_optics>`

### FDTD (220–225)

Full-wave solutions of Maxwell's equations on the Yee grid in the time domain (`fdtd`).

- {doc}`220 FDTD basics <notebooks/220_fdtd_basics>`
- {doc}`221 FDTD metals and plasmons <notebooks/221_fdtd_metals_plasmons>`
- {doc}`222 FDTD periodic structures <notebooks/222_fdtd_periodic_structures>`
- {doc}`223 FDTD photonic circuits <notebooks/223_fdtd_photonic_circuits>`
- {doc}`224 FDTD devices <notebooks/224_fdtd_devices>`
- {doc}`225 3D FDTD and nanojet <notebooks/225_fdtd_3d_nanojet>`

### FDFD and nanophotonics (230–235)

Maxwell's equations one frequency at a time (`fdfd`): resonances, microcavities and a carpet cloak; scattering by spheres (Mie theory); metasurface lenses from a library of nanopillars.

- {doc}`230 FDFD basics <notebooks/230_fdfd_basics>`
- {doc}`231 Limaçon microcavity <notebooks/231_fdfd_limacon_microcavity>`
- {doc}`232 Husimi functions and ray chaos <notebooks/232_phase_space_husimi_chaos>`
- {doc}`233 Carpet cloak <notebooks/233_carpet_cloak>`
- {doc}`234 Mie scattering <notebooks/234_mie_scattering>`
- {doc}`235 Metasurface lenses <notebooks/235_metasurface_lenses>`

```{toctree}
:hidden:
:caption: 2xx Light in matter

notebooks/200_interfaces_thin_films
notebooks/201_layer_stacks
notebooks/202_stack_transfer_functions
notebooks/203_coated_laser_mirror
notebooks/204_light_from_an_oled
notebooks/210_jones_mueller_calculus
notebooks/211_crystal_optics
notebooks/212_electro_optic_modulators
notebooks/213_liquid_crystals
notebooks/214_acousto_optics
notebooks/220_fdtd_basics
notebooks/221_fdtd_metals_plasmons
notebooks/222_fdtd_periodic_structures
notebooks/223_fdtd_photonic_circuits
notebooks/224_fdtd_devices
notebooks/225_fdtd_3d_nanojet
notebooks/230_fdfd_basics
notebooks/231_fdfd_limacon_microcavity
notebooks/232_phase_space_husimi_chaos
notebooks/233_carpet_cloak
notebooks/234_mie_scattering
notebooks/235_metasurface_lenses
```

## 3xx Imaging and microscopy

How an image forms and how good it is: diffraction orders and the pupil, PSF, MTF and Strehl, Zernike aberrations, image processing; then the microscope and its contrast methods.

### Image formation and quality (300–307)

Abbe's diffraction orders and the pupil, PSF, MTF and Strehl ratio, Zernike and other bases, image processing and restoration, and the 4f system with spatial filtering.

- {doc}`300 Abbe image formation <notebooks/300_abbe_image_formation>`
- {doc}`301 4f systems and spatial filtering <notebooks/301_4f_spatial_filtering>`
- {doc}`302 Imaging and Zernikes <notebooks/302_imaging_zernikes>`
- {doc}`303 PSF, MTF and Strehl <notebooks/303_psf_mtf_strehl>`
- {doc}`304 Zernike aberration gallery <notebooks/304_zernike_aberration_gallery>`
- {doc}`305 Basis functions <notebooks/305_basis_functions>`
- {doc}`306 Image processing <notebooks/306_image_processing>`
- {doc}`307 Image restoration and PSF deconvolution <notebooks/307_image_restoration_deconvolution>`

### Microscopy (310–317)

Contrast methods, fluorescence, confocal and super-resolution microscopy, Fourier ptychography and optical traps.

- {doc}`310 Phase contrast and DIC <notebooks/310_phase_contrast_dic>`
- {doc}`311 Fluorescence microscopy <notebooks/311_fluorescence_microscopy>`
- {doc}`312 Confocal microscopy <notebooks/312_confocal_microscopy>`
- {doc}`313 Light-sheet and two-photon microscopy <notebooks/313_light_sheet_two_photon>`
- {doc}`314 Super-resolution microscopy <notebooks/314_super_resolution_microscopy>`
- {doc}`315 Fourier ptychography <notebooks/315_fourier_ptychography>`
- {doc}`316 Optical tweezers <notebooks/316_optical_tweezers>`
- {doc}`317 Light in tissue <notebooks/317_light_in_tissue>`

```{toctree}
:hidden:
:caption: 3xx Imaging and microscopy

notebooks/300_abbe_image_formation
notebooks/301_4f_spatial_filtering
notebooks/302_imaging_zernikes
notebooks/303_psf_mtf_strehl
notebooks/304_zernike_aberration_gallery
notebooks/305_basis_functions
notebooks/306_image_processing
notebooks/307_image_restoration_deconvolution
notebooks/310_phase_contrast_dic
notebooks/311_fluorescence_microscopy
notebooks/312_confocal_microscopy
notebooks/313_light_sheet_two_photon
notebooks/314_super_resolution_microscopy
notebooks/315_fourier_ptychography
notebooks/316_optical_tweezers
notebooks/317_light_in_tissue
```

## 4xx Ray tracing and lens design

Sequential ray tracing and aberration theory, optimization and tolerancing, aspheres and diffractive surfaces, complete lens systems, stray light, and the bridge between rays and waves.

### Ray tracing basics (400–409)

Sequential ray tracing to the wavefront, Seidel aberrations, the sine and Herschel conditions, telecentricity, glasses, Delano diagrams, polarization ray tracing, GRIN media, stops, pupils and vignetting, and the microscope to first order.

- {doc}`400 Ray tracing to OPD <notebooks/400_ray_tracing_opd>`
- {doc}`401 Stops, pupils and vignetting <notebooks/401_stops_pupils_vignetting>`
- {doc}`402 Seidel aberrations <notebooks/402_seidel_caldwell_lens>`
- {doc}`403 Sine and Herschel conditions <notebooks/403_sine_herschel_lagrange>`
- {doc}`404 Magnification, distortion and telecentricity <notebooks/404_magnification_distortion_telecentricity>`
- {doc}`405 The microscope to first order <notebooks/405_microscope_first_order>`
- {doc}`406 Delano diagrams <notebooks/406_litho_delano_lens_design>`
- {doc}`407 Glass catalogues <notebooks/407_glass_catalogues>`
- {doc}`408 Polarization ray tracing <notebooks/408_polarization_raytrace>`
- {doc}`409 GRIN optics <notebooks/409_grin_optics>`

### Optimization and tolerancing (410–419)

Damped least squares, several configurations, the landscape of local minima, Monte Carlo tolerancing, polishing errors, CAD export, and lens specifications with glass substitution and thermal analysis; starting points from the third-order sums of thin lenses, and lenses with few elements and many aspheres compared under tolerances; mounts and manipulators of a finished lens.

- {doc}`410 Lens optimization <notebooks/410_lens_optimization>`
- {doc}`411 Multi-configuration optimization <notebooks/411_multiconfig_optimization>`
- {doc}`412 Global optimization and saddle points <notebooks/412_global_optimization_saddle_points>`
- {doc}`413 Monte Carlo tolerancing <notebooks/413_monte_carlo_tolerancing>`
- {doc}`414 Polishing errors <notebooks/414_polishing_errors>`
- {doc}`415 CAD export of lens systems <notebooks/415_cad_export_lens_systems>`
- {doc}`416 Athermal lens design <notebooks/416_athermal_lens_design>`
- {doc}`417 Thin-lens predesign <notebooks/417_thin_lens_predesign>`
- {doc}`418 Elements or aspheres <notebooks/418_elements_or_aspheres>`
- {doc}`419 Lens mounts <notebooks/419_lens_mounts>`

### Aspheres and special surfaces (420–422)

Forbes Q polynomials, Fresnel lenses and diffractive surfaces.

- {doc}`420 Forbes Q aspheres <notebooks/420_forbes_q_aspheres>`
- {doc}`421 Fresnel lenses <notebooks/421_fresnel_lenses>`
- {doc}`422 Hybrid diffractive lenses <notebooks/422_hybrid_diffractive_lenses>`

### Lens systems (430–439)

Complete designs: a phone camera lens, zoom lenses, eyepieces and binoculars, scan lenses, spectacle lenses, off-axis mirror systems, a fisheye lens and a microscope objective built point by point with the SMS method, and a cemented achromat designed by hand.

- {doc}`430 Designing an achromat by hand <notebooks/430_achromat_by_hand>`
- {doc}`431 Eyepieces <notebooks/431_eyepieces>`
- {doc}`432 Binoculars and erecting prisms <notebooks/432_binoculars_erecting_prisms>`
- {doc}`433 Scan lenses <notebooks/433_scan_lenses>`
- {doc}`434 Progressive spectacle lenses <notebooks/434_progressive_lenses>`
- {doc}`435 Zoom lenses <notebooks/435_zoom_lenses>`
- {doc}`436 Fisheye lenses <notebooks/436_fisheye_lenses>`
- {doc}`437 Phone camera lens with Forbes Q polynomials <notebooks/437_phone_camera_lens_forbes_q>`
- {doc}`438 Off-axis mirrors and nodal aberrations <notebooks/438_off_axis_mirrors_nodal_aberrations>`
- {doc}`439 SMS microscope objective <notebooks/439_sms_microscope_objective>`

### Stray light (440–442)

Non-sequential ray tracing, ghosts and scatter.

- {doc}`440 Non-sequential ray tracing <notebooks/440_non_sequential_ray_tracing>`
- {doc}`441 Stray light in Caldwell's lens <notebooks/441_stray_light_caldwell_lens>`
- {doc}`442 Surface scatter and BSDF <notebooks/442_surface_scatter_bsdf>`

### Rays and waves (450–455)

Converting between ray ensembles and wave fields: ray field summation, foci of real lenses, Gaussian beamlets, DOEs and the eye.

- {doc}`450 Rays and waves <notebooks/450_rays_and_waves>`
- {doc}`451 Lens focus from rays to waves <notebooks/451_lens_focus_waves>`
- {doc}`452 Gaussian beam decomposition <notebooks/452_gaussian_beam_decomposition>`
- {doc}`453 Laser head DOE <notebooks/453_laser_head_doe>`
- {doc}`454 Eye aberrometer <notebooks/454_eye_aberrometer>`
- {doc}`455 The eye and visual optics <notebooks/455_eye_visual_optics>`

### Field tracing (460–463)

Rays through the lenses, waves where diffraction matters: chains of propagation operators chosen step by step.

- {doc}`460 Field tracing <notebooks/460_field_tracing>`
- {doc}`461 Source models in field tracing <notebooks/461_source_models_field_tracing>`
- {doc}`462 Local plane interface approximation <notebooks/462_local_plane_interface_approximation>`
- {doc}`463 Field tracing applications <notebooks/463_field_tracing_applications>`

### Optomechanics (470)

Mechanisms that move and bend lens elements to correct a finished lens; notebook 419 (lens mounts) holds them.

- {doc}`470 Lens manipulators <notebooks/470_lens_manipulators>`

```{toctree}
:hidden:
:caption: 4xx Ray tracing and lens design

notebooks/400_ray_tracing_opd
notebooks/401_stops_pupils_vignetting
notebooks/402_seidel_caldwell_lens
notebooks/403_sine_herschel_lagrange
notebooks/404_magnification_distortion_telecentricity
notebooks/405_microscope_first_order
notebooks/406_litho_delano_lens_design
notebooks/407_glass_catalogues
notebooks/408_polarization_raytrace
notebooks/409_grin_optics
notebooks/410_lens_optimization
notebooks/411_multiconfig_optimization
notebooks/412_global_optimization_saddle_points
notebooks/413_monte_carlo_tolerancing
notebooks/414_polishing_errors
notebooks/415_cad_export_lens_systems
notebooks/416_athermal_lens_design
notebooks/417_thin_lens_predesign
notebooks/418_elements_or_aspheres
notebooks/419_lens_mounts
notebooks/420_forbes_q_aspheres
notebooks/421_fresnel_lenses
notebooks/422_hybrid_diffractive_lenses
notebooks/430_achromat_by_hand
notebooks/431_eyepieces
notebooks/432_binoculars_erecting_prisms
notebooks/433_scan_lenses
notebooks/434_progressive_lenses
notebooks/435_zoom_lenses
notebooks/436_fisheye_lenses
notebooks/437_phone_camera_lens_forbes_q
notebooks/438_off_axis_mirrors_nodal_aberrations
notebooks/439_sms_microscope_objective
notebooks/440_non_sequential_ray_tracing
notebooks/441_stray_light_caldwell_lens
notebooks/442_surface_scatter_bsdf
notebooks/450_rays_and_waves
notebooks/451_lens_focus_waves
notebooks/452_gaussian_beam_decomposition
notebooks/453_laser_head_doe
notebooks/454_eye_aberrometer
notebooks/455_eye_visual_optics
notebooks/460_field_tracing
notebooks/461_source_models_field_tracing
notebooks/462_local_plane_interface_approximation
notebooks/463_field_tracing_applications
notebooks/470_lens_manipulators
```

## 5xx Metrology and computational imaging

Measuring phase, surfaces and films: interferometers, wavefront sensors, ellipsometry and scatterometry, holography, phase retrieval and imaging without lenses.

### Interferometry (500–509)

Phase from fringes, unwrapping, optical testing of spheres and aspheres, white light interferometry and OCT, and absolute tests that separate the part from the reference.

- {doc}`500 Interferometry <notebooks/500_interferometry>`
- {doc}`501 Phase unwrapping <notebooks/501_phase_unwrapping>`
- {doc}`502 Radius interferometer <notebooks/502_radius_interferometer>`
- {doc}`503 CGH null testing of aspheres <notebooks/503_cgh_null_testing_aspheres>`
- {doc}`504 Coherence scanning interferometry <notebooks/504_coherence_scanning_interferometry>`
- {doc}`505 OCT <notebooks/505_optical_coherence_tomography>`
- {doc}`506 Measuring polishing errors <notebooks/506_fizeau_polishing_errors>`
- {doc}`507 Photothermal common-path interferometry <notebooks/507_photothermal_common_path_interferometry>`
- {doc}`508 Displacement interferometry and encoders <notebooks/508_displacement_interferometry_encoders>`
- {doc}`509 Absolute testing <notebooks/509_absolute_testing>`

### Wavefront, slope and roughness sensing (510–514)

Shack-Hartmann, phase diversity, Schlieren and deflectometry, and the roughness of polished surfaces measured with interferometers, AFMs and scatter.

- {doc}`510 Shack-Hartmann vs phase diversity <notebooks/510_shack_hartmann_vs_phase_diversity>`
- {doc}`511 Schlieren and knife-edge <notebooks/511_schlieren_knife_edge>`
- {doc}`512 Deflectometry <notebooks/512_deflectometry>`
- {doc}`514 Roughness metrology <notebooks/514_roughness_metrology>`

### Polarimetric and coating metrology (520–523)

Ellipsometry and scatterometry of films and gratings, overlay from stacked gratings, and the reflectance and transmittance of finished coatings, from spectrophotometry to cavity ring-down.

- {doc}`520 Ellipsometry <notebooks/520_ellipsometry>`
- {doc}`521 Scatterometry <notebooks/521_scatterometry>`
- {doc}`522 Diffraction-based overlay <notebooks/522_diffraction_based_overlay>`
- {doc}`523 Coating reflectance and transmittance <notebooks/523_coating_reflectance_transmittance>`

### Holography, phase retrieval and computational imaging (530–536)

Recovering phase from intensities, shaping intensities with phase, focusing through scattering media and imaging without lenses.

- {doc}`530 Digital holography <notebooks/530_digital_holography>`
- {doc}`531 Holographic microscopy <notebooks/531_holographic_microscopy>`
- {doc}`532 Phase retrieval <notebooks/532_phase_retrieval>`
- {doc}`533 TIE <notebooks/533_tie>`
- {doc}`534 IFTA beam shaping <notebooks/534_ifta_beam_shaping>`
- {doc}`535 Wavefront shaping <notebooks/535_wavefront_shaping>`
- {doc}`536 Lensless imaging <notebooks/536_lensless_coded_aperture_imaging>`

### System metrology (540–542)

Measuring a finished lens: the apodization, Jones pupil and wavefront of a projection lens in the scanner, and the MTF, focal length and distortion of a lens on the MTF bench.

- {doc}`540 Measuring the Jones pupil <notebooks/540_measuring_jones_pupil>`
- {doc}`541 Lateral shearing interferometry <notebooks/541_lateral_shearing_interferometry>`
- {doc}`542 MTF bench <notebooks/542_mtf_bench>`

### Metrology in optics production (550–559)

Along the production of a lens: the index and the stress of the blank, plates, surfaces measured with white light interferometers, point sensors and profilometers, centre thickness, centring, surface defects, and the uncertainty that decides whether a part is accepted.

- {doc}`550 Testing glass blanks <notebooks/550_testing_glass_blanks>`
- {doc}`551 Plane-parallel plates <notebooks/551_plane_parallel_plates>`
- {doc}`552 CSI in practice <notebooks/552_csi_in_practice>`
- {doc}`553 Chromatic confocal sensors <notebooks/553_chromatic_confocal_sensors>`
- {doc}`554 Asphere profilometry <notebooks/554_asphere_profilometry>`
- {doc}`555 Lens thickness and air gaps <notebooks/555_lens_thickness_air_gaps>`
- {doc}`556 Centring lenses and assemblies <notebooks/556_centring_lenses_assemblies>`
- {doc}`557 Measuring asphere decentre <notebooks/557_measuring_asphere_decentre>`
- {doc}`558 Surface defects <notebooks/558_surface_defects>`
- {doc}`559 Measurement uncertainty <notebooks/559_measurement_uncertainty>`

```{toctree}
:hidden:
:caption: 5xx Metrology and computational imaging

notebooks/500_interferometry
notebooks/501_phase_unwrapping
notebooks/502_radius_interferometer
notebooks/503_cgh_null_testing_aspheres
notebooks/504_coherence_scanning_interferometry
notebooks/505_optical_coherence_tomography
notebooks/506_fizeau_polishing_errors
notebooks/507_photothermal_common_path_interferometry
notebooks/508_displacement_interferometry_encoders
notebooks/509_absolute_testing
notebooks/510_shack_hartmann_vs_phase_diversity
notebooks/511_schlieren_knife_edge
notebooks/512_deflectometry
notebooks/514_roughness_metrology
notebooks/520_ellipsometry
notebooks/521_scatterometry
notebooks/522_diffraction_based_overlay
notebooks/523_coating_reflectance_transmittance
notebooks/530_digital_holography
notebooks/531_holographic_microscopy
notebooks/532_phase_retrieval
notebooks/533_tie
notebooks/534_ifta_beam_shaping
notebooks/535_wavefront_shaping
notebooks/536_lensless_coded_aperture_imaging
notebooks/540_measuring_jones_pupil
notebooks/541_lateral_shearing_interferometry
notebooks/542_mtf_bench
notebooks/550_testing_glass_blanks
notebooks/551_plane_parallel_plates
notebooks/552_csi_in_practice
notebooks/553_chromatic_confocal_sensors
notebooks/554_asphere_profilometry
notebooks/555_lens_thickness_air_gaps
notebooks/556_centring_lenses_assemblies
notebooks/557_measuring_asphere_decentre
notebooks/558_surface_defects
notebooks/559_measurement_uncertainty
```

## 6xx Illumination, radiometry and cameras

Watts and lumens, étendue and the design of illumination optics; the optics of cameras and photography.

### Radiometry and illumination (600–609)

Radiometry and photometry, étendue, nonimaging concentrators, Köhler illumination, homogenizers, speckle, LEDs, freeform beam shaping and colour.

- {doc}`600 Radiometry and photometry <notebooks/600_radiometry_photometry>`
- {doc}`601 Colour and colorimetry <notebooks/601_colour_colorimetry>`
- {doc}`602 Radiometry of images <notebooks/602_radiometry_of_images>`
- {doc}`603 Étendue <notebooks/603_etendue_brightness_theorem>`
- {doc}`604 Nonimaging concentrators <notebooks/604_nonimaging_concentrators>`
- {doc}`605 Köhler and critical illumination <notebooks/605_koehler_critical_illumination>`
- {doc}`606 Homogenizers <notebooks/606_homogenizers>`
- {doc}`607 Speckle reduction <notebooks/607_speckle_reduction>`
- {doc}`608 LED optics <notebooks/608_led_optics_monte_carlo>`
- {doc}`609 Freeform beam shaping <notebooks/609_freeform_beam_shaping>`

### Cameras and photography (610–616)

The sensor, bokeh, sunstars, flare, depth of field, image correction and the light field camera.

- {doc}`610 The sensor <notebooks/610_sensor>`
- {doc}`611 Bokeh <notebooks/611_bokeh>`
- {doc}`612 Sunstars <notebooks/612_sunstars>`
- {doc}`613 Flare and ghosts <notebooks/613_flare_ghosts>`
- {doc}`614 Depth of field and tilt-shift <notebooks/614_tilt_shift_depth_of_field>`
- {doc}`615 Distortion, lateral colour and lens shading correction <notebooks/615_distortion_shading_correction>`
- {doc}`616 Light field camera <notebooks/616_light_field_camera>`

```{toctree}
:hidden:
:caption: 6xx Illumination, radiometry and cameras

notebooks/600_radiometry_photometry
notebooks/601_colour_colorimetry
notebooks/602_radiometry_of_images
notebooks/603_etendue_brightness_theorem
notebooks/604_nonimaging_concentrators
notebooks/605_koehler_critical_illumination
notebooks/606_homogenizers
notebooks/607_speckle_reduction
notebooks/608_led_optics_monte_carlo
notebooks/609_freeform_beam_shaping
notebooks/610_sensor
notebooks/611_bokeh
notebooks/612_sunstars
notebooks/613_flare_ghosts
notebooks/614_tilt_shift_depth_of_field
notebooks/615_distortion_shading_correction
notebooks/616_light_field_camera
```

## 7xx Lasers, nonlinear optics, fibres and detectors

How lasers work, light that changes the medium it travels in, light guided in fibres, the detectors at the end of the line, and light as photons: correlations, multiphoton interference and quantum key distribution.

### Lasers (700–704)

Gain, threshold and modes, Q-switching and mode-locking, laser diodes and frequency combs.

- {doc}`700 Laser fundamentals <notebooks/700_laser_fundamentals>`
- {doc}`701 Laser resonator modes <notebooks/701_laser_resonator_modes>`
- {doc}`702 Q-switching and mode-locking <notebooks/702_q_switching_mode_locking>`
- {doc}`703 Laser diodes <notebooks/703_laser_diodes>`
- {doc}`704 Frequency combs <notebooks/704_frequency_combs>`

### Nonlinear optics (710–712)

Second harmonic generation, parametric amplification and the Kerr effect.

- {doc}`710 Second harmonic generation and phase matching <notebooks/710_second_harmonic_generation>`
- {doc}`711 Parametric amplification and OPOs <notebooks/711_parametric_amplification_opo>`
- {doc}`712 Kerr effect and self-focusing <notebooks/712_kerr_effect_self_focusing>`

### Fibre optics (720–728)

Light guided in glass fibres and planar waveguides, and the basics of sending bits through them.

- {doc}`720 Slab waveguides <notebooks/720_slab_waveguides>`
- {doc}`721 Light in a fibre <notebooks/721_fibre_rays_step_graded>`
- {doc}`722 Fibre modes <notebooks/722_fibre_modes>`
- {doc}`723 Dispersion in fibres <notebooks/723_fibre_dispersion>`
- {doc}`724 Pulse broadening <notebooks/724_fibre_pulse_broadening>`
- {doc}`725 Fibre Bragg gratings <notebooks/725_fibre_bragg_gratings>`
- {doc}`726 Fibre link <notebooks/726_fibre_link>`
- {doc}`727 SPM and solitons in fibres <notebooks/727_fibre_spm_solitons>`
- {doc}`728 Optical communication systems <notebooks/728_optical_communication_systems>`

### Detectors (730)

Where the numbers of a detector come from and what photons do to them.

- {doc}`730 Detectors and photon statistics <notebooks/730_detectors_photon_statistics>`

### Quantum optics (740–742)

Photon correlations and squeezed light, interference of several photons, and quantum key distribution.

- {doc}`740 Antibunching and squeezed light <notebooks/740_antibunching_squeezing>`
- {doc}`741 Multiphoton interference <notebooks/741_multiphoton_interference>`
- {doc}`742 Quantum key distribution <notebooks/742_quantum_key_distribution>`

```{toctree}
:hidden:
:caption: 7xx Lasers, nonlinear optics, fibres and detectors

notebooks/700_laser_fundamentals
notebooks/701_laser_resonator_modes
notebooks/702_q_switching_mode_locking
notebooks/703_laser_diodes
notebooks/704_frequency_combs
notebooks/710_second_harmonic_generation
notebooks/711_parametric_amplification_opo
notebooks/712_kerr_effect_self_focusing
notebooks/720_slab_waveguides
notebooks/721_fibre_rays_step_graded
notebooks/722_fibre_modes
notebooks/723_fibre_dispersion
notebooks/724_fibre_pulse_broadening
notebooks/725_fibre_bragg_gratings
notebooks/726_fibre_link
notebooks/727_fibre_spm_solitons
notebooks/728_optical_communication_systems
notebooks/730_detectors_photon_statistics
notebooks/740_antibunching_squeezing
notebooks/741_multiphoton_interference
notebooks/742_quantum_key_distribution
```

## 8xx Lithography

Projection lithography from the mask to the resist: imaging and resist models, rigorous masks, the projection lens and the illuminator, source and mask optimization, stochastics, and EUV; and printing without a lens in a mask aligner.

### Imaging and resist (800–808)

Vectorial and Hopkins imaging, process windows, resist, arbitrary layouts and double patterning.

- {doc}`800 Vectorial imaging in lithography <notebooks/800_vectorial_imaging_lithography>`
- {doc}`801 Lithography toolbox <notebooks/801_lithography_toolbox>`
- {doc}`802 Hopkins imaging and SOCS <notebooks/802_hopkins_socs>`
- {doc}`803 Fourier interpolation of aerial images <notebooks/803_litho_fourier_interpolation_cd>`
- {doc}`804 Resist and swing curves <notebooks/804_litho_resist_swing>`
- {doc}`805 Arbitrary mask layouts <notebooks/805_litho_arbitrary_layouts>`
- {doc}`806 Double patterning and pitch walk <notebooks/806_litho_double_patterning>`
- {doc}`807 3D resist profiles for contacts <notebooks/807_litho_resist_3d_contacts>`
- {doc}`808 Wafer topography <notebooks/808_litho_wafer_topography>`

### Masks (810–816)

Rigorous mask diffraction with RCWA (1D and 2D) and FDTD, compared with thin mask models; masks with more than two levels (alternating PSM, tri-tone), a quasi-rigorous edge library model, and what mask making (e-beam blur, corner rounding, CD errors) does to the wafer.

- {doc}`810 Rigorous mask <notebooks/810_litho_rigorous_mask>`
- {doc}`811 Mask models compared <notebooks/811_litho_mask_models>`
- {doc}`812 FDTD mask for lithography <notebooks/812_litho_fdtd_mask>`
- {doc}`813 2D RCWA for contacts <notebooks/813_litho_rcwa_2d>`
- {doc}`814 Multi-level masks <notebooks/814_litho_multilevel_masks>`
- {doc}`815 Quasi-rigorous mask model <notebooks/815_litho_quasi_rigorous_mask>`
- {doc}`816 Mask making effects <notebooks/816_litho_mask_making>`

### Projection lens and illuminator (820–826)

The ray traced projection lens across the slit, Jones pupils, telecentricity, the illuminator, lens tolerances, lens heating, and the étendue budget of microlens array illuminators for DUV and EUV.

- {doc}`820 Lens aberrations across the slit <notebooks/820_litho_lens_aberrations>`
- {doc}`821 Jones pupils <notebooks/821_litho_jones_pupil>`
- {doc}`822 Telecentricity across the slit <notebooks/822_litho_telecentricity>`
- {doc}`823 KrF illuminator <notebooks/823_litho_illuminator>`
- {doc}`824 Lens tolerances and wafer yield <notebooks/824_lens_tolerances_wafer_yield>`
- {doc}`825 Lens heating <notebooks/825_litho_lens_heating>`
- {doc}`826 Microlens homogenizers and étendue <notebooks/826_litho_mla_homogenizer_etendue>`

### Optimization and stochastics (830–834)

Source optimization, OPC, PV bands and hotspots, inverse lithography with source and mask optimization, and the noise of photons and acids.

- {doc}`830 Source optimization <notebooks/830_litho_source_optimization>`
- {doc}`831 OPC <notebooks/831_litho_opc>`
- {doc}`832 Litho stochastics, flare and focus blur <notebooks/832_litho_stochastics_flare_focus_blur>`
- {doc}`833 PV bands and hotspots <notebooks/833_litho_pv_bands_hotspots>`
- {doc}`834 Inverse lithography <notebooks/834_litho_inverse_lithography>`

### EUV (840–843)

Multilayer mirrors, reflective masks, anamorphic pupils and EUV stochastics.

- {doc}`840 EUV multilayers and reflective masks <notebooks/840_euv_multilayers_reflective_masks>`
- {doc}`841 EUV projector and pupil <notebooks/841_euv_projector_pupil>`
- {doc}`842 EUV stochastics and flare <notebooks/842_euv_stochastics_flare>`
- {doc}`843 Six-mirror EUV projector <notebooks/843_six_mirror_euv_projector>`

### Proximity printing (850–851)

Lensless printing in a mask aligner: Fresnel diffraction over the gap, illumination angles and filter plates, Talbot and displacement Talbot lithography, and masks corrected for the gap, up to phase-only holograms.

- {doc}`850 Proximity and Talbot lithography <notebooks/850_proximity_talbot_lithography>`
- {doc}`851 Mask correction for proximity printing <notebooks/851_proximity_mask_correction>`

```{toctree}
:hidden:
:caption: 8xx Lithography

notebooks/800_vectorial_imaging_lithography
notebooks/801_lithography_toolbox
notebooks/802_hopkins_socs
notebooks/803_litho_fourier_interpolation_cd
notebooks/804_litho_resist_swing
notebooks/805_litho_arbitrary_layouts
notebooks/806_litho_double_patterning
notebooks/807_litho_resist_3d_contacts
notebooks/808_litho_wafer_topography
notebooks/810_litho_rigorous_mask
notebooks/811_litho_mask_models
notebooks/812_litho_fdtd_mask
notebooks/813_litho_rcwa_2d
notebooks/814_litho_multilevel_masks
notebooks/815_litho_quasi_rigorous_mask
notebooks/816_litho_mask_making
notebooks/820_litho_lens_aberrations
notebooks/821_litho_jones_pupil
notebooks/822_litho_telecentricity
notebooks/823_litho_illuminator
notebooks/824_lens_tolerances_wafer_yield
notebooks/825_litho_lens_heating
notebooks/826_litho_mla_homogenizer_etendue
notebooks/830_litho_source_optimization
notebooks/831_litho_opc
notebooks/832_litho_stochastics_flare_focus_blur
notebooks/833_litho_pv_bands_hotspots
notebooks/834_litho_inverse_lithography
notebooks/840_euv_multilayers_reflective_masks
notebooks/841_euv_projector_pupil
notebooks/842_euv_stochastics_flare
notebooks/843_six_mirror_euv_projector
notebooks/850_proximity_talbot_lithography
notebooks/851_proximity_mask_correction
```

## 9xx Instruments

Telescopes and the atmosphere, spectrometers, AR/VR and head-up displays, and 3D sensing.

### Telescopes, atmosphere and astronomy (900–907)

Telescope designs, segmented mirrors, the atmosphere and adaptive optics, coronagraphs, gravitational lenses and rainbows.

- {doc}`900 Telescope zoo <notebooks/900_telescope_zoo>`
- {doc}`901 Segmented mirrors <notebooks/901_segmented_mirrors>`
- {doc}`902 Atmospheric dispersion corrector <notebooks/902_atmospheric_dispersion_corrector>`
- {doc}`903 Twinkling stars and AO <notebooks/903_twinkling_stars_adaptive_optics>`
- {doc}`904 Coronagraphs <notebooks/904_coronagraphs>`
- {doc}`905 Einstein rings <notebooks/905_einstein_rings>`
- {doc}`906 Rainbows and glories <notebooks/906_rainbows_and_glories>`
- {doc}`907 Ice crystal halos <notebooks/907_ice_crystal_halos>`

### Spectroscopy (910–915)

Spectrometers and what they measure.

- {doc}`910 Grating and prism spectrometers <notebooks/910_grating_prism_spectrometers>`
- {doc}`911 Fourier transform spectroscopy <notebooks/911_fourier_transform_spectroscopy>`
- {doc}`912 Fabry–Perot and filters <notebooks/912_fabry_perot_filters>`
- {doc}`913 Spectral lines and absorption <notebooks/913_spectral_lines_absorption>`
- {doc}`914 Echelle spectrograph <notebooks/914_echelle_spectrograph>`
- {doc}`915 Imaging spectroscopy <notebooks/915_imaging_spectroscopy>`

### AR/VR and head-up displays (920–923)

Waveguide combiners, volume gratings, pancake lenses and windshield HUDs.

- {doc}`920 AR waveguide combiners <notebooks/920_ar_waveguide_combiners>`
- {doc}`921 Volume holographic gratings <notebooks/921_volume_holographic_gratings>`
- {doc}`922 Pancake lenses <notebooks/922_pancake_lenses>`
- {doc}`923 Head-up displays <notebooks/923_head_up_displays>`

### 3D sensing and LiDAR (930–933)

Time-of-flight and FMCW LiDAR, beam scanners and structured light.

- {doc}`930 Time-of-flight LiDAR <notebooks/930_time_of_flight_lidar>`
- {doc}`931 FMCW LiDAR <notebooks/931_fmcw_lidar>`
- {doc}`932 Beam scanning <notebooks/932_beam_scanning>`
- {doc}`933 Triangulation and structured light <notebooks/933_triangulation_structured_light>`

### Motion and rotation (940–941)

Gyroscopes with the Sagnac effect, and the speed of flows and surfaces from Doppler shifts.

- {doc}`940 Optical gyroscopes <notebooks/940_optical_gyroscopes>`
- {doc}`941 Laser Doppler velocimetry <notebooks/941_laser_doppler_velocimetry>`

```{toctree}
:hidden:
:caption: 9xx Instruments

notebooks/900_telescope_zoo
notebooks/901_segmented_mirrors
notebooks/902_atmospheric_dispersion_corrector
notebooks/903_twinkling_stars_adaptive_optics
notebooks/904_coronagraphs
notebooks/905_einstein_rings
notebooks/906_rainbows_and_glories
notebooks/907_ice_crystal_halos
notebooks/910_grating_prism_spectrometers
notebooks/911_fourier_transform_spectroscopy
notebooks/912_fabry_perot_filters
notebooks/913_spectral_lines_absorption
notebooks/914_echelle_spectrograph
notebooks/915_imaging_spectroscopy
notebooks/920_ar_waveguide_combiners
notebooks/921_volume_holographic_gratings
notebooks/922_pancake_lenses
notebooks/923_head_up_displays
notebooks/930_time_of_flight_lidar
notebooks/931_fmcw_lidar
notebooks/932_beam_scanning
notebooks/933_triangulation_structured_light
notebooks/940_optical_gyroscopes
notebooks/941_laser_doppler_velocimetry
```

## Running the notebooks

```{include} ../notebooks/README.md
:start-after: <!-- docs:running-start -->
:end-before: <!-- docs:running-end -->
```
