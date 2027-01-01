# Maxwell solvers

The tier of each module is in {doc}`../modules`, every class and function in
{doc}`../api/index`.

- `fdtd`: new, tested: finite-difference time-domain
  solver for Maxwell's equations in 1D, 2D and 3D (2D polarizations Ez and Hz,
  with the TE/TM naming explained in the module docstring), NumPy kernels
  and compiled numba kernels (optional, about ten times faster, identical
  results), shapes with sub-cell permittivity averaging (anisotropic for
  the Hz mode), conductive and dispersive media (Drude, Lorentz, Debye,
  fits to n + ik data),
  convolutional PML, PEC and periodic boundaries, point and line current
  sources and a total-field/scattered-field plane wave, probes, snapshots
  (float16, ring buffer, streaming to HDF5), running DFTs and flux
  monitors, plots and animations (also of the steady state from one DFT);
  tilted line sources for oblique beams; checked against `thin_films`
  (Bragg mirror, lossy, Drude, Lorentz and Debye films) and the exact
  cylinder series in both polarizations (also for a Drude metal);
  waveguides: a mode solver that is exact on the Yee grid, one-way mode
  sources (TFSF), mode monitors with forward/backward amplitudes and
  S-parameters, waveguide shapes (paths, S-bends, bends, rings) and
  resonance analysis by the matrix pencil method (Q factors), checked
  against the analytic slab waveguide, supermodes of coupled waveguides and
  the Fabry-Perot modes of a slab; periodic structures: Bloch boundaries
  (oblique incidence at a fixed transverse wave number), diffraction
  orders of gratings and band structures of photonic crystals
  (`bloch_modes`), checked against `thin_films`, RCWA (`litho.rcwa`), the
  analytic bands of a Bragg stack and the band gap of a rod lattice;
  devices: lattices with defects (`Lattice`), photonic-crystal
  waveguides (supercell bands, transmission through a sharp bend) and
  cavities (Q against the crystal size), a fibre-to-chip grating coupler,
  complex transmission of unit cells (`DiffractionOrders.coefficient`)
  for a metasurface phase library and a metalens; 3D: all six components
  (float32 and numba by default, CPML stored only in the layers), 3D
  shapes (`Sphere`, `Box`, `Cylinder`, `Prism` extrusions of 2D shapes),
  plane sources, a TFSF plane wave along z with the incident spectrum
  recorded, plane monitors, flux through planes and section plots,
  checked against the vector Mie series (near field and scattering cross
  section of a sphere); the photonic nanojet; diffraction orders (m, n) of 3D periodic cells;
  `Medium.from_index` for metals at one wavelength (an exact Drude match);
  the rigorous FDTD mask model `litho.FDTDMask`
- `fdfd`: new, tested: finite-difference frequency-domain solver in 2D
  (Ez and Hz) on the Yee grid of `fdtd` with its shapes and media (and a
  graded background permittivity given as a function, e.g. a GRIN lens;
  checked against the exact field of Maxwell's fish-eye), a
  stretched-coordinate PML and Bloch boundaries; driven solves (line
  currents, plane waves injected on a total-field box without leakage),
  resonances (quasi-normal modes and Q by shift-invert Arnoldi) and mode
  tracing through a change of the structure by field overlap; far fields
  from outgoing cylindrical waves and the directionality of the emission;
  checked against the cylinder series and the exact microdisk modes
  (`analytical.disk_resonance`), the slab under oblique incidence and the
  FDTD (notebooks 230 (FDFD basics) and 231 (limaçon microcavity)); Husimi functions of Ez modes on the cavity
  boundary in Birkhoff coordinates (`husimi_birkhoff()`, notebook 232, Husimi functions and ray chaos)
- `metalens`: new, tested: metasurface lenses. The hyperbolic lens phase
  and its sampling limit, unit cell libraries of square dielectric pillars
  by 2D RCWA (`litho.rcwa2d`), assignment of pillars to the lens phase
  (local periodic approximation), phase quantization and the sinc² law of
  multilevel lenses, encircled power and the 1/λ focal length; checked
  against equal optical paths, Fresnel transmission of a bare interface
  and sinc²(1/N) for quantized lenses (notebook 235, metasurface lenses)
- `fdfd.phase_space`: tested: Husimi functions of FDFD modes in the
  Birkhoff coordinates of the ray picture (`husimi_birkhoff()`), to compare
  a mode with the phase space of `billiard` (notebook 232,
  Husimi functions and ray chaos)
- `fdtd.storage`: tested: saving and loading monitor data as compressed
  .npz or HDF5, and streaming of snapshot frames to disk during a run
