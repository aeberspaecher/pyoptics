# Interfaces, materials, polarization and crystals

The tier of each module is in {doc}`../modules`, every class and function in
{doc}`../api/index`.

- `interfaces`, `thin_films`: mature and tested (Fresnel coefficients,
  coherent multilayer stacks; `stack_transfer_functions()` gives r and t on
  the angular spectrum grid of a field)
- `optical_constants`: new, tested: Lorentz and Drude oscillators
  (`lorentz_oscillator()`, `drude()`), the Lorentz-Drude fits of Rakić et
  al. for Ag, Au, Cu and Al (`metal_permittivity()`), plasma energy and
  electron density, the Sellmeier formula read as oscillators
  (`sellmeier_resonances()`), the Wemple-DiDomenico single oscillator and
  a linear Drude fit, the causal response of an oscillator
  (`lorentz_response()`), the Kramers-Kronig relations in both directions
  (`kramers_kronig_real()`, `kramers_kronig_imag()`) and the partial f-sum
  rule (`effective_electrons()`) (notebook 002, optical constants and
  Kramers-Kronig)
- `materials`: Abbe (n_d, V_d) dispersion model via a two-term Cauchy
  formula, the index of water (Daimon and Masumura, 20 deg C) and of
  standard air (Ciddor), and of GeO₂-doped silica (Fleming's Sellmeier
  data for SiO₂ and GeO₂ with a linear mixing rule), and of the infrared
  materials ZnSe (Tatian) and germanium (Icenogle), tested
- `glasses`: optical glass catalogues of SCHOTT, OHARA, HOYA, CDGM, SUMITA
  and HIKARI (about 1600 glasses with the vendors' Sellmeier and power
  series formulas, from the refractiveindex.info database, CC0), tested:
  a `Glass` is a material n(wavelength_nm) for `raytrace.Surface`, Abbe
  numbers and relative partial dispersions for any lines, the normal line
  and dP_gF, catalogue search by n_d/V_d (and dP_gF), filters by status,
  index and Abbe number, secondary spectrum of thin achromats; real glasses
  for `lens_optimization.DampedLeastSquares.snap_glasses()` (notebook 407, glass catalogues);
  the SCHOTT dn/dT constants, reference temperature and CTE of every glass
  for `thermal` (notebook 416, athermal lens design)
- `polarization.mueller`, `polarization.jones`: Mueller calculus and basic
  Jones vectors and matrices, tested
- `polarization`: TE/TM bases, Stokes to Jones decomposition, DOP and IPS
- `vectorial_imaging`: vectorial, partially coherent imaging (Abbe's method)
  of 1D and 2D masks with conventional, annular, dipole and quasar sources,
  TE/TM/unpolarized/partially polarized illumination, contrast and NILS,
  tested (two-beam contrast of TE and TM waves)
- `crystals`: new, tested: crystal optics. Dielectric tensors of uniaxial,
  biaxial and gyrotropic media (`uniaxial_eps()`, `biaxial_eps()`,
  `gyrotropic_eps()`, `faraday_g()`, `director()`, `rotate_eps()`),
  dispersion of calcite, quartz, its rotatory power and the Verdet
  constant of TGG; plane waves for any direction from the index
  ellipsoid with walk-off (`wave_indices()`, `walkoff()`); the 4×4
  (Berreman) matrix method for stacks of anisotropic layers at any angle
  and azimuth, coherent or forward-only (`delta_matrix()`, `modes()`,
  `stack_jones()`); refraction into o and e waves at crystal surfaces
  and through prisms (`refract()`, `trace_interfaces()`,
  `glan_prism()`, `wollaston()`, `rochon()`); rotators, elliptical
  retarders and isolators as Jones matrices; checked against
  `thin_films`, energy conservation, Jones wave plates and the
  non-reciprocity of Faraday rotation (notebook 211, crystal optics)
- `electrooptics`: new, tested: the Pockels effect with the r tensors of
  3m and −42m crystals (`r_3m()`, `r_42m()`, `pockels_eps()`) for
  LiNbO₃ and KDP, half-wave voltages, the Kerr effect and phase
  modulation sidebands; the Mach–Zehnder modulator (`mzm_field()`,
  `mzm_power()`, `mzm_extinction()`, `mzm_chirp()`), NRZ transmitters
  with chirp and finite extinction in the conventions of `fibrecomm`
  (`mzm_nrz()`) and the travelling-wave response with velocity mismatch
  and electrode loss (`travelling_wave_response()`, `bandwidth_3db()`);
  the field of coplanar electrodes on LiNbO₃ with a buffer layer and thick
  metal, its microwave index and impedance (`CoplanarElectrodes`), the
  mode of a Ti diffused waveguide (`DiffusedWaveguide`) and their
  `overlap()` by finite elements (scikit-fem), checked against conformal
  mapping and finite differences (notebook 212, electro-optic modulators)
- `liquid_crystals`: new, tested: nematic cells. E7 constants and
  indices, the Fréedericksz threshold, director profiles minimizing the
  Frank and dielectric energy at a fixed voltage with an analytic
  gradient (`director_profile()`), retardance, slices for
  `crystals.stack_jones()` (`cell_layers()`), Gooch–Tarry and the
  Mauguin parameter, response times; checked against the threshold, the
  sin profile above it and Gooch–Tarry (notebook 213, liquid crystals)
- `acoustooptics`: new, tested: the Klein–Cook parameter, coupled orders
  of Raman–Nath and Bragg diffraction (`coupled_orders()`), two-wave
  Bragg efficiency with mismatch, index amplitude from acoustic power and
  the figure of merit (`MATERIALS`), AOM rise time, AOD deflection and
  resolvable spots, AOTF tuning, passband and transmission with TeO₂
  dispersion; checked against Bessel functions, the Bragg limit and
  Chang's passband (notebook 214, acousto-optics)
- `dipole_emission`: new, tested: a dipole emitter in a stack of films, for OLEDs
  and molecules near a mirror (`DipoleStack`): the change of the emission
  rate, the shares of the energy in air, substrate, guided modes and plasmon,
  the radiation pattern; checked against the closed form for a perfect mirror and
  the conservation of energy (notebook 204, light from an OLED)
- Unfinished stubs: the functions in `polarization._polarization` are empty
