# Atmosphere, astronomy and spectroscopy

The tier of each module is in {doc}`../modules`, every class and function in
{doc}`../api/index`.

- `rainbow`: new, tested: rays through a spherical drop with any number of
  internal reflections (exact vector trace, Fresnel factors for s and p),
  Descartes' angles, the geometric cross section of every order, Airy's
  theory of the bow, and the drop as a sequential `raytrace.System` (one
  tilted surface per intersection); checked against the deviation
  formula, the envelope theorem, a Monte Carlo of traced rays, energy
  conservation and the Mie series (notebook 906, rainbows and glories)
- `mie`: new, tested: scattering by a sphere. Efficiencies for
  extinction, scattering, absorption and backscattering, the asymmetry
  parameter, electric and magnetic multipole contributions, the Rayleigh
  limit and anomalous diffraction, phase function and degree of
  polarization, Henyey-Greenstein, and the Fröhlich condition of small
  metal spheres (notebook 234, Mie scattering)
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
- `billiard`: new, tested: ray dynamics in convex 2D billiards bounded by
  an `fdtd.PolarShape` (limaçon, `fdtd.Stadium`, circle); the bounce map
  in Birkhoff coordinates (area preserving and time reversible to 10⁻⁷ and
  10⁻¹⁰), Poincaré surfaces of section, the open dielectric billiard with
  Fresnel losses (steady probability distribution, escape directions and
  the ray far field) and boundary Husimi functions of a wave from its
  values and normal derivatives (Hentschel, Schomerus and Schubert),
  checked against analytic whispering gallery waves (notebook 232, Husimi functions and ray chaos)
- `cloak`: new, tested: carpet cloaks from quasi-conformal maps (Li and
  Pendry): the map above a bump on a mirror from two Laplace solves on a
  boundary-fitted grid with sliding, mirror-sliding or fixed boundaries,
  the isotropic index n² = det K and the dropped anisotropy, first-order
  theory of the index, the index as an FDFD permittivity and a `grin`
  medium with rays reflected on the bump and refracted at the cloak's
  edge; a line of FDFD sources that launches a Gaussian beam with the
  grid's dispersion, and angular spectra (notebook 233, carpet cloak)
- `spectroscopy`: tested: line shapes (Lorentz, Gauss, Voigt), absorption of
  a Lorentz oscillator and the Kramers-Kronig relations, instrument
  functions, interferograms and spectra of Fourier transform spectrometers
  (apodization, phase correction), Fabry-Perot interferometers and Lyot
  filters (notebooks 911, Fourier transform spectroscopy, 912, Fabry–Perot
  and filters, and 913, spectral lines and absorption)
- `spectrometers`: tested: ray traced Czerny-Turner and Offner imaging
  spectrometers as `raytrace.System` objects, their dispersion, smile and
  keystone (notebooks 910, grating and prism spectrometers, and 915, imaging
  spectroscopy)
