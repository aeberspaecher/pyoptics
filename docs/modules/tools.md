# Mathematics, utilities and sketches

The tier of each module is in {doc}`../modules`, every class and function in
{doc}`../api/index`.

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
- `plot_tools`: helpers for figures, tested for running: images with title
  and colorbar (`show()`), complex fields as colour (`complex_to_rgb()`),
  amplitude and phase, image stacks through focus
