# Lithography

The tier of each module is in {doc}`../modules`, every class and function in
{doc}`../api/index`.

- `litho`: lithography imaging toolbox built on `vectorial_imaging`,
  tested: illumination sources (conventional, annular, dipole, quadrupole,
  quasar, multipole with sector or circular poles, freeform maps) for any
  sigma and any polarization (x, y, TE/azimuthal, TM/radial, unpolarized,
  Jones, Stokes, degree of polarization); mask layouts with analytic
  diffraction orders (lines and spaces, isolated lines, trenches, dense,
  isolated and staggered contact holes, any rectangles, clear or dark
  field; polygons at any angle with exact Fourier coefficients from
  `polygons.polygon_ft()`, and `MaskLayout.from_gds()` for the cells,
  polygons and dicts of gdstk and gdspy with layer selection, a window as
  the period and a unit scale, without a GDSII reader of its own); mask stacks in the thin mask approximation (binary, attenuated
  PSM), with absorber transmissions from `thin_films` (angle and TE/TM
  dependent) and an optional boundary layer model for thick mask edges;
  projector with immersion (or dry), vectorial or scalar model, Fringe
  Zernike aberrations and pupil apodization (amplitude transmission
  1 + sum of Fringe Zernikes, optionally as log amplitude, or any
  transmission function); images in the resist on a thin film wafer stack (BARC, top
  coat, substrate; TE/TM Fresnel transmission, standing waves); metrics
  (contrast, ILS/NILS, threshold CD with linear or Fourier interpolation,
  dose to size, MEEF, focus-exposure
  matrix, Bossung curves, process window, exposure latitude vs. depth of
  focus, Gaussian resist blur) and plots (source, mask, pupil fill, images,
  Bossung curves, process windows); `litho.lens` hands a ray traced lens
  (`raytrace`) to the projector (Fringe Zernikes on the projector's pupil,
  distortion, telecentricity, placement of a small feature), computes CD,
  placement and best focus across a scanner slit with scan averaging and
  the linear scanner correction, and Zernike sensitivities with a quick
  aberration budget; `litho.budget` chains lens tolerances to the wafer
  (Zernikes and placements across the slit as a performance vector for
  `tolerancing`, sensitivities about the nominal lens per slit position, a
  lithographic error vector for the compensators, CD, placement and best
  focus changes, their statistics and the yield; notebook 824,
  lens tolerances and wafer yield) `litho.heating` models lens heating (absorbed
  power from the pupil fill and the reticle's orders, heat flow in each
  element, the Zernike and placement drift across the slit during a lot,
  and its correction with axial and wavefront manipulators, per wafer from
  a model or continuously; notebook 825, lens heating); `litho.element_heating` replaces
  its flat plates by 3D finite elements of the real lens shapes, with the
  thermal expansion of the surfaces and the change of the index by stress
  (`LensHeating(fem=True)`, scikit-fem; fused silica and CaF₂ at 193 nm); `litho.stochastics` runs the resist
  chain with Poisson photons, binomial or Poisson acids from the acid yield
  per photon, discrete quencher and protecting groups on a top-down grid
  (any wavelength and photon energy), and measures LER, LWR, edge PSDs
  (model fit and random edges), local CDU and missing or merged contacts;
  `litho.flare` gives power-law flare PSFs or ones from an ABC roughness PSD
  (TIS of lens surfaces and mirrors), the flare level from the pattern
  density and a die map; `litho.focus_blur` averages images over laser
  bandwidth times axial colour (`litho.lens.axial_colour()`) and stage MSD
  (notebook 832, litho stochastics, flare and focus blur), with a secondary
  electron blur for EUV resists (`electron_blur`); `litho.euv` holds 13.5 nm
  optical constants, Mo/Si multilayer mirrors (reflectance, bandwidth,
  effective depth, graded coatings and Jones pupils), reflective masks at a
  chief ray angle through the reflected orders of `litho.rcwa` (shadowing, mask
  3D phase, pattern shift), anamorphic and obscured pupils, a Schwarzschild
  mirror objective (notebooks 840, EUV multilayers and reflective masks, to
  842, EUV stochastics and flare) and a six-mirror NA 0.33 ring field projector
  designed from the y-ybar diagram (`six_mirror_projector()`, notebook 843,
  six-mirror EUV projector); `litho.proximity` prints without a lens, as a mask
  aligner does: the mask's field propagated over the gap with the exact angular
  spectrum, incoherent sums over filter plate sources (disk, ring, cross,
  Maltese cross), Talbot lengths and displacement Talbot exposures (notebook
  850, proximity and Talbot lithography), and mask correction for one gap or a
  range of gaps with binary, alternating or phase-only pixels, plus
  Gerchberg-Saxton Fresnel hologram masks (notebook 851, mask correction for
  proximity printing); `litho.hopkins` computes transmission cross
  coefficients (TCC) and their SOCS decomposition, equal to Abbe's method
  for thin masks and fast for many masks with the same optics; swing
  curves and BARC optimization (`litho.wafer`, absorbed energy exact
  against `thin_films`) and `litho.resist`, a chemically amplified resist
  in an x-z cross section (exposure, PEB with acid diffusion, quencher and
  amplification, Mack development with a fast marching front; profile, CD
  at top/middle/bottom, sidewall angle, top loss, dose to size, E0);
  `litho.resist3d`: the same resist chain in 3D for contact holes and
  pillars (diffusion in x, y and z, the development front in 3D, hole
  outlines through the resist, equivalent diameter, CDs in x and y,
  whether a hole clears; notebook 807, 3D resist profiles for contacts);
  `litho.rcwa`: rigorous mask diffraction of 1D layouts by RCWA (Li's
  factorization, conical incidence, enhanced transmittance matrices; exact
  against `thin_films`, energy conserving), `RigorousMask` for Abbe and
  Hopkins imaging and a calibration of the boundary layer model;
  `litho.rcwa2d`: RCWA of crossed gratings of rectangles with Li's
  factorization for crossed gratings (exact against the 1D RCWA in its 1D
  limit, against the FDTD for contacts), used by `RigorousMask` for 2D
  layouts (notebook 813, 2D RCWA for contacts); `litho.multilevel`: masks
  with more than two levels (`LevelLayout`, alternating PSMs with an etched
  shifter, tri-tone masks, undercut), one material description
  (`LevelStack`) as Kirchhoff film model or rigorously in 1D and 2D
  (notebook 814, multi-level masks); `litho.quasi_rigorous`:
  `QuasiRigorousMask`, Kirchhoff plus a library of rigorous edge spectra
  (edge domain decomposition, our best guess at quasi-rigorous models such
  as HyperLith's QuasiRig; notebook 815, quasi-rigorous mask model);
  `litho.topography`: exposure over wafer topography (steps, sloped
  walls, patterns under a planarizing resist or BARC) with the 2D RCWA on
  the wafer side, the field inside the resist for every source point,
  reflective notching and the swing over topography (notebook 808, wafer
  topography);
  `litho.mask_making`: mask making effects, the proximity blur of the
  e-beam writer (double Gaussian, backscatter by pattern density, PEC) as a
  made layout with shrunk small features and rounded corners
  (`EBeamWriter`), geometric corner rounding, mask CD error maps over the
  field (`MaskCDErrorMap`) and their way to the wafer through the MEEF
  (notebook 816, mask making effects);
  `litho.multipatterning`: double exposure, LELE with overlay, SADP and
  SAQP spacer flows on 1D line patterns, with CDs, the space classes and
  the pitch walk (notebook 806, double patterning and pitch walk);
  `litho.FDTDMask`: rigorous mask diffraction of any 1D or 2D layout
  (contact holes, line ends) with the 3D FDTD, the same interface as
  `RigorousMask`, checked against RCWA for lines (orders, images, CD);
  `litho.jones_pupil`: polarization of the lens as Jones pupils in the
  representations of the literature (Pauli-Zernike, polar decomposition,
  retardance and diattenuation in orientation Zernike polynomials) with
  fits, used by `Projector(jones_pupil=...)` in Abbe and Hopkins imaging,
  and a polarization ray trace of coated or uncoated lenses with optional
  CaF2 elements and their intrinsic birefringence
  (`litho.lens.lens_jones_pupil` on top of `raytrace.System.trace_polarization`,
  `materials.CubicCrystal`);
  `litho.source_opt`: source optimization of a pixelated source with
  symmetry, pupil fill and common dose constraints, maximizing the worst
  NILS over clips and foci by linear programming on the Abbe responses;
  `litho.opc`: optical proximity correction of Manhattan polygons
  (`MaskLayout.from_polygons`, exact unions of rectangles): bias tables
  through pitch, SRAF rules with a printability check, fragmentation, edge
  placement errors and model-based OPC with a regularized Jacobian update
  (Abbe, Hopkins or SOCS imaging); `litho.pvband`: PV bands of the
  corrected mask over focus, dose and mask bias, hotspot checks (pinch,
  bridge, missing and extra features by distance transforms on a periodic
  raster) and a loop of OPC, PV check and local retargeting; `litho.ilt`:
  inverse lithography, pixelated masks optimized by gradients through the
  SOCS kernels with a sigmoid resist, through focus and dose, with a
  minimum feature size (blur, projection and the robust formulation),
  total variation and grey level penalties, a mask rule check, and joint
  source and mask optimization;
  `litho.illuminator`: a ray traced KrF
  illuminator for the Caldwell lens (zoom-axicon of US 5,675,401 adapted
  to fused silica, diffuser, glass rod, REMA objective of US 5,982,558):
  sigma 0.32 to 0.83 and annular settings, pupil fill per field point as
  an `Illumination`, field uniformity, telecentricity against the lens
