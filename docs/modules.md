# Modules

What each module does and how mature it is. Planned work is listed in
[`WIP.md`](https://github.com/aeberspaecher/pyoptics/blob/master/WIP.md),
finished work in
[`CHANGELOG.md`](https://github.com/aeberspaecher/pyoptics/blob/master/CHANGELOG.md).

## Maturity

Every module has tests, but they differ in
how settled their API is and how widely they are used. Each module belongs
to one of four tiers:

| Tier | Meaning | Modules |
|---|---|---|
| Core | API unlikely to change; broad tests against analytic results; used by most notebooks | `propagators`, `fft`, `utils`, `masks`, `geometry`, `analytical`, `bases`, `beams`, `abcd`, `interfaces`, `thin_films`, `polarization.jones`, `polarization.mueller`, `imaging`, `raytrace` |
| Tested | Numerics checked against analytic or published results; the API may still change | all modules not listed in another tier |
| Showcase | Written for one or two notebooks; tested, but narrow and not designed as a general API | `rainbow`, `schlieren`, `billiard`, `cloak`, `tweezers`, `eyepieces`, `prisms`, `phone_lens`, `spectacles`, `polishing`, `sensor`, `lightfield`, `telescopes`, `segmented`, `lensing`, `echelle`, `adc`, `arvr`, `lidar`, `structured_light`, `photothermal`, `displacement`, `overlay`, `surface_scatter`, `roughness`, `lightsheet`, `halos`, `sketch` |
| Unfinished | Stubs or known gaps | the functions in `polarization._polarization` |

The labels "new" and "mature" on the topic pages say how long a module has
been around; the tier says what to build on.

## Modules by topic

Each page describes what its modules do and which notebook shows them.

| Topic | Modules |
|---|---|
| {doc}`Propagation, diffraction and beams <modules/propagation>` | `propagators`, `diffraction_integrals`, `gratings`, `tilted`, `analytic_phase`, `fieldtrace`, `source_modes`, `raywave`, `wpm`, `beams`, `beam_quality`, `modes`, `ince`, `vortices`, `abcd`, `resonators`, `ultrafast`, `pulse_measurement`, `polygons` |
| {doc}`Maxwell solvers <modules/maxwell>` | `fdtd`, `fdfd`, `metalens`, `fdfd.phase_space`, `fdtd.storage` |
| {doc}`Interfaces, materials, polarization and crystals <modules/matter>` | `interfaces`, `thin_films`, `optical_constants`, `materials`, `glasses`, `polarization.mueller`, `polarization.jones`, `polarization`, `vectorial_imaging`, `crystals`, `electrooptics`, `liquid_crystals`, `acoustooptics` |
| {doc}`Imaging, microscopy and coherence <modules/imaging>` | `imaging`, `fourier_optics`, `microscopy`, `microscope_optics`, `tweezers`, `superresolution`, `fluorescence`, `lightsheet`, `lensless`, `holography`, `coherence`, `two_beam`, `speckle`, `oct`, `wavefront_shaping` |
| {doc}`Ray tracing, lens design and optomechanics <modules/lens_design>` | `raytrace`, `lens_files`, `fifth_order`, `cad`, `nsrt`, `achromats`, `predesign`, `lens_landscape`, `lens_optimization`, `merit`, `off_axis`, `nodal`, `tolerancing`, `path_derivatives`, `specs`, `thermal`, `lens_mounts`, `manipulators`, `delano`, `stops`, `sms`, `qaspheres`, `fresnel`, `freeform`, `grin`, `phone_lens`, `zoom`, `spectacles`, `scan_lenses`, `fisheye`, `eyepieces`, `visual_optics`, `prisms`, `lens_catalog`, `ray_derivatives` |
| {doc}`Illumination, radiometry and cameras <modules/photography>` | `illumination`, `radiometry`, `bsdf`, `surface_scatter`, `colour`, `photography`, `sensor`, `restoration`, `lens_correction`, `lightfield`, `lidar`, `structured_light`, `arvr` |
| {doc}`Metrology and phase retrieval <modules/metrology>` | `interferometry`, `unwrap`, `TIE`, `ifta`, `phase_retrieval`, `shack_hartmann`, `shearing`, `polarimetry`, `cgh`, `csi`, `lci`, `chromatic_confocal`, `glass_testing`, `absolute_testing`, `profilometry`, `centring`, `mtf_bench`, `surface_defects`, `uncertainty`, `displacement`, `overlay`, `roughness`, `photothermal`, `spectrophotometry`, `ellipsometry`, `scatterometry`, `deflectometry`, `polishing`, `processing` |
| {doc}`Lithography <modules/lithography>` | `litho` |
| {doc}`Lasers, fibres, nonlinear and quantum optics <modules/lasers>` | `lasers`, `frequency_combs`, `nonlinear`, `splitstep`, `fibres`, `fibrecomm`, `optical_comms`, `slab_waveguides`, `detectors`, `quantum_states`, `multiphoton`, `qkd` |
| {doc}`Atmosphere, astronomy and spectroscopy <modules/nature>` | `rainbow`, `mie`, `halos`, `schlieren`, `turbulence`, `coronagraph`, `telescopes`, `segmented`, `lensing`, `echelle`, `adc`, `billiard`, `cloak`, `spectroscopy`, `spectrometers` |
| {doc}`Mathematics, utilities and sketches <modules/tools>` | `fft`, `utils`, `masks`, `geometry`, `analytical`, `bases`, `interpolator`, `sketch`, `plot_tools` |

```{toctree}
:hidden:

modules/propagation
modules/maxwell
modules/matter
modules/imaging
modules/lens_design
modules/photography
modules/metrology
modules/lithography
modules/lasers
modules/nature
modules/tools
```

## Tests

The core is tested: a suite of more than 3000 pytest tests checks the numerics
against analytical results (Fresnel and Fraunhofer diffraction, Gaussian beam
propagation, Mahajan's on-axis intensity, Airy pattern and OTF, Fresnel
equations, thin film stacks, Goos-Hänchen shift, beam widths and M² of
Hermite-Gaussian beams, Mueller and Jones calculus, FFT conventions,
Richards-Wolf integrals for high NA foci, two-beam interference of TE and
TM waves, in air and in a resist, standing waves in a resist on silicon,
threshold CDs and process windows of analytic images, apodized two-beam
images, ABCD matrices against lens and resonator formulas and the Collins
integral against Gaussian beams, fields on tilted planes against plane
waves and Gaussian beams at the plane's 3D points, power flux through
tilted planes, phase unwrapping of wrapped Zernike
wavefronts, vortices and noisy wavefronts, phase-shifting and Fourier
fringe analysis of known Zernike phases, holograms of known objects
reconstructed, refocused and autofocused, exact ray traces against Snell's
law, perfect conics, Seidel sums and the Airy pattern, tilted plates and
fold mirrors, Fienup's HIO and phase diversity recovering known objects and
Zernike pupil phases, HG/LG mode decompositions and M² from the mode content
against ISO caustic fits, LP fibre modes against cutoffs and the Marcuse
mode field radius, fibre coupling against the Gaussian formulas) and runs in GitHub
Actions on Python 3.9, 3.11 and 3.13 for every push and pull request. A
consistent phase convention is used throughout (see {doc}`conventions`).
