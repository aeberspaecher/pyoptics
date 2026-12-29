"""Lithography imaging toolbox.

The building blocks of a lithographic imaging simulation, each one
exchangeable:

- illumination: `Illumination` sources (coherent, conventional, annular,
  dipole, quadrupole, quasar, custom maps) for any sigma and any polarization
  (x, y, TE/azimuthal, TM/radial, unpolarized, Jones or Stokes vectors,
  partially polarized via a degree of polarization),
- mask: a `MaskLayout` (geometry of one period: lines and spaces, isolated
  lines, dense and isolated contact holes, any set of rectangles, Manhattan
  polygons via `MaskLayout.from_polygons`, polygons at any angle with exact
  Fourier coefficients, polygons from gdstk/gdspy via
  `MaskLayout.from_gds`) and a mask
  stack (`ThinMask`: Kirchhoff transmissions such as binary or attenuated
  PSM; `FilmMask`: transmissions of the absorber computed with
  `pyoptics.thin_films`, angle and polarization dependent; `RigorousMask`:
  RCWA of the patterned absorber for 1D and 2D layouts), the thin ones optionally
  with a polarization dependent boundary layer at the edges (`BoundaryLayer`)
  as an approximation to thick mask effects,
- `Projector`: the projection lens (NA, wavelength, immersion, vectorial or
  scalar model, Zernike aberrations, apodization (e.g. apodization
  Zernikes), a Jones pupil, defocus),
- `WaferStack`: optional resist on a thin film stack (BARC, substrate, top
  coat), computed with `pyoptics.thin_films` for TE and TM, with standing
  waves; without it the aerial image in the immersion medium is computed,
- `LithoSimulation`: puts them together and computes images (Abbe's method,
  exact sum over diffraction orders on any rectilinear grid), focus-exposure
  matrices and process windows,
- `metrics`: contrast, ILS/NILS, threshold CDs, dose to size, Bossung
  curves, exposure latitude vs. depth of focus, MEEF,
- `lens`: aberrations of a ray traced lens (`pyoptics.raytrace`) as
  Zernikes, distortion and telecentricity per field point, CD, placement
  and best focus across a scanner slit, Zernike sensitivities; geometric
  and energetic telecentricity and the real (apodized) pupil of a coated
  lens,
- `budget`: lens tolerances to the wafer: Zernikes and placements across
  the slit as a performance vector for `pyoptics.tolerancing`, Zernike
  sensitivities per slit position, CD, placement and best focus changes of
  Monte Carlo lenses, their statistics and the yield, with scanner
  compensators,
- `heating`: lens heating: absorbed power per element from the pupil fill
  and the reticle's diffraction orders, heat flow in disk eigenmodes, the
  drift of Zernikes and placements across the slit during a lot, and its
  correction with manipulators (per wafer or continuous),
- `hopkins`: Hopkins imaging with transmission cross coefficients (`TCC`)
  and their SOCS decomposition, exact against Abbe for thin masks and fast
  for many masks with the same optics,
- `wafer`: also swing curves (reflectance, absorbed energy through resist
  thickness) and BARC optimization over the angles of the image,
- `resist`: a chemically amplified resist in an x-z cross section:
  exposure, post-exposure bake (acid diffusion, quencher, amplification),
  Mack development with a fast marching front, resist profiles, dose to
  size and dose to clear,
- `resist3d`: the same resist chain in 3D (x, y and z) for contact holes
  and pillars: diffusion in all directions, the development front in 3D,
  hole outlines through the resist, equivalent diameter, CDs in x and y,
  sidewall angle and whether a hole clears,
- `rcwa`: rigorous mask diffraction of 1D layouts (RCWA), `RigorousMask`
  for Abbe and Hopkins imaging, calibration of the boundary layer model,
- `rcwa2d`: RCWA of crossed (2D periodic) gratings of rectangles with Li's
  factorization (contact holes, line ends), used by `RigorousMask` for 2D
  layouts,
- `multilevel`: masks with more than two levels (alternating PSM with an
  etched shifter, tri-tone masks): `LevelLayout`, and the same materials
  (`LevelStack`) as a Kirchhoff film model (`FilmLevelMask`) or rigorously
  (`RigorousLevelMask`, 1D or 2D RCWA); `ThinLevelMask` with given
  transmissions,
- `quasi_rigorous`: `QuasiRigorousMask`, Kirchhoff plus a library of
  rigorous edge spectra (edge domain decomposition), a best guess at fast
  "quasi-rigorous" mask models such as HyperLith's QuasiRig,
- `topography`: exposure over wafer topography (steps, sloped walls,
  patterns of earlier layers under a planarizing resist or BARC): the
  field inside the resist from the 2D RCWA of the wafer for every source
  point, reflective notching and the swing over topography, and the resist
  chain of `resist` on such images,
- `fdtd_mask`: rigorous mask diffraction with the FDTD (`FDTDMask`, the
  same interface as `RigorousMask`) for 1D and 2D layouts (contact holes),
  per source point or at normal incidence,
- `jones_pupil`: polarization of the lens as Jones pupils, in the
  representations of the literature (Jones-Zernike, Pauli-Zernike,
  retardance and diattenuation in orientation Zernike polynomials), with
  the polar decomposition; `lens.lens_jones_pupil` traces it through a
  coated or uncoated lens, optionally with CaF2 elements
  (`materials.CubicCrystal`), on top of `raytrace.System.trace_polarization`,
- `source_opt`: source optimization of a pixelated (freeform) source for
  a set of clips by linear programming on the Abbe responses,
- `opc`: optical proximity correction of Manhattan polygons: bias tables
  through pitch, SRAF rules, fragments and edge placement errors,
  model-based OPC,
- `pvband`: process variability bands of a corrected mask over focus,
  dose and mask bias, hotspot checks (pinching, bridging, missing and
  extra features) and a loop of OPC, PV check and local retargeting,
- `ilt`: inverse lithography: a pixelated mask optimized by gradients
  through the SOCS kernels, with a minimum feature size (blur and
  projection), total variation and grey level penalties, a mask rule
  check, and joint source and mask optimization with `source_opt` pixels,
- `illuminator`: a ray traced KrF illuminator (`KrFIlluminator`) for the
  Caldwell lens: zoom-axicon (US 5,675,401), glass rod and REMA objective
  (US 5,982,558); conventional and annular settings, the pupil fill at any
  field point as an `Illumination`, field uniformity and the telecentricity
  against the projection lens,
- `stochastics`: photon shot noise and discrete acid, quencher and
  protecting groups on a top-down grid (the resist chain of `resist` with
  counts, any wavelength and photon energy), line edge and width
  roughness and their power spectra, local CD uniformity, missing and
  merged contact holes,
- `flare`: long-range scattered light, a power-law PSF or one from a
  surface roughness PSD (total integrated scatter ~ 1/wavelength**2), the
  flare level from the pattern density of a die,
- `focus_blur`: images averaged over the focus spread of the laser
  bandwidth times the axial colour of the lens (`lens.axial_colour()`)
  and the vertical stage MSD, blurred by the lateral MSD,
- `euv`: EUV lithography at 13.5 nm: optical constants, Mo/Si
  `Multilayer` mirrors (reflectance over angle and wavelength, effective
  mirror plane, graded coatings for ray traced mirrors), the
  `ReflectiveMask` (RCWA of a patterned absorber on a multilayer at an
  oblique chief ray, also for anamorphic projectors), the mask-side cones
  and chief ray angle, obscured pupils, a Schwarzschild objective and the
  RLS figure of merit,
- `mask_making`: what the mask shop makes of the drawn layout: the
  proximity blur of the e-beam writer (double Gaussian, backscatter by
  pattern density, PEC) as a made layout with shrunk small features and
  rounded corners (`EBeamWriter`), geometric corner rounding
  (`rounded_layout`), mask CD error maps over the field (`MaskCDErrorMap`:
  signature, density loading, correlated random part) and their way to the
  wafer through the MEEF (`wafer_cd_errors`, `mask_linearity`,
  `made_meef`),
- `multipatterning`: double exposure (sum of images), litho-etch-litho-etch
  with overlay, self-aligned double and quadruple patterning (spacers on
  mandrels) on 1D line patterns: CDs, spaces and the pitch walk from CD,
  film thickness and overlay errors,
- `plot`: source, mask, pupil fill, images, Bossung plots, process windows,
- `proximity`: lensless proximity and contact printing in a mask aligner
  (the mask's field propagated over the gap, angular spectra of filter
  plates, `Source`), Talbot and displacement Talbot lithography, mask
  correction for a gap or a range of gaps (binary, alternating, phase-only)
  and Fresnel hologram masks; it works at 1x with its own grid, not with
  `LithoSimulation`.

All lengths are image-side (wafer scale) values; mask dimensions are given
at wafer scale as well (1x), the reduction ratio of the projector is only
used to obtain the angles of incidence at the mask.

Convention: fields vary as exp(i(k.r - omega*t)).

References
----------
C. Mack, "Fundamental Principles of Optical Lithography: The Science of
Microfabrication", Wiley (2007).

H. J. Levinson, "Principles of Lithography", 4th ed., SPIE Press (2019).

A. Erdmann, "Optical and EUV Lithography: A Modeling Perspective", SPIE Press
(2021).

A. K.-K. Wong, "Resolution Enhancement Techniques in Optical Lithography", SPIE
Press (2001).
"""

from .illumination import Illumination
from .mask import MaskLayout, ThinMask, FilmMask, BoundaryLayer
from .wafer import WaferStack
from . import wafer
from .imaging import Projector, LithoSimulation
from . import metrics
from . import lens
from . import hopkins
from . import resist
from . import resist3d
from . import rcwa
from . import jones_pupil
from . import source_opt
from . import opc
from . import pvband
from . import ilt
from . import illuminator
from . import budget
from . import heating
from . import stochastics
from . import flare
from . import focus_blur
from . import euv
from .rcwa import RigorousMask
from .fdtd_mask import FDTDMask
from . import rcwa2d
from . import multilevel
from . import quasi_rigorous
from . import topography
from . import multipatterning
from .multilevel import (LevelLayout, LevelStack, ThinLevelMask, FilmLevelMask, RigorousLevelMask,
                         etch_depth_for_phase)
from .quasi_rigorous import QuasiRigorousMask
from . import mask_making
from .mask_making import EBeamWriter, MaskCDErrorMap
from . import proximity
