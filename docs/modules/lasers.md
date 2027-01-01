# Lasers, fibres, nonlinear and quantum optics

The tier of each module is in {doc}`../modules`, every class and function in
{doc}`../api/index`.

- `lasers`: new, tested: gain, threshold, modes and pulses. Einstein
  coefficients, line shapes and cross sections (`GAIN_MEDIA` for Nd:YAG,
  Nd:YVO₄, ruby, Ti:sapphire, Yb:YAG, Er:glass and HeNe), saturation,
  the saturated amplifier (`amplifier_gain()`, `frantz_nodvik()`),
  three- and four-level inversion, the normalized rate equations with
  active and passive Q switches (`rate_equations()`,
  `relaxation_oscillation()`, `q_switch()`), threshold, photon lifetime,
  output power, optimum output coupling and Rigrod, slope efficiency,
  longitudinal and transverse modes of `abcd` resonators, Schawlow–Townes,
  locked modes and combs (`mode_locked_field()`), Kuizenga–Siegman and
  the Haus master equation with gain saturation, modulation, a saturable
  loss (the hook for Kerr-lens mode-locking, see `nonlinear.kerr_lens_loss()`), dispersion and SPM
  (`master_equation()`); `DiodeLaser`: rate equations of a laser diode
  with gain compression, the L–I curve, modulation response, chirp
  (α_H), RIN, the Henry linewidth, Langevin simulations, NRZ fields for
  `fibrecomm` and multimode spectra; checked against ODE solutions,
  Wagner–Birnbaum, the master equation and Langevin noise (notebooks
  700 (laser fundamentals) to 703 (laser diodes))
- `frequency_combs`: new, tested: optical frequency combs. The comb
  equation, carrier-envelope phase slip from dispersion, synthetic pulse
  trains, the beat notes of f-2f self-referencing, mode number and sign of
  a beat for absolute frequency measurement, the fixed point of the comb
  and the n² scaling of phase noise; checked against the comb spectrum of
  a pulse train and the f-2f identity (notebook 704, frequency combs)
- `nonlinear`: new, tested: second- and third-order nonlinear optics.
  Sellmeier equations and d coefficients of BBO, KDP and (MgO:)LN
  (`CRYSTALS`), n₂ of common materials (`N2`); phase mismatch for any
  polarizations from the `crystals` index ellipsoid, type I and II phase
  matching angles, d_eff, quasi phase matching periods and orders,
  coherence length and acceptance bandwidths in angle, wavelength and
  temperature; SHG undepleted, depleted (tanh²) and along z
  (`shg()`), the three-wave equations with a z-dependent d for domain
  patterns (`three_wave()`), Boyd–Kleinman focusing with walk-off
  (`boyd_kleinman_h()`), SHG of short pulses with group velocity mismatch
  (`shg_pulse()`); parametric gain, OPA gain and bandwidth, SRO and DRO
  thresholds, SRO pump depletion and QPM tuning; Kerr phase and lens,
  critical power, Marburger's self-focusing distance and the Kerr-lens
  mode and loss of a cavity for `lasers.master_equation()`
  (`kerr_lens_mode()`, `kerr_lens_loss()`); checked against Manley–Rowe,
  the analytic SHG and OPA solutions, 2/π for QPM and Boyd–Kleinman's
  optimum (notebooks 710 (second harmonic generation and phase matching)
  to 712 (Kerr effect and self-focusing))
- `splitstep`: new, tested: nonlinear pulse and beam propagation. The
  nonlinear Schrödinger equation by symmetric split-step Fourier
  (`nlse()`), the fourth-order Runge–Kutta interaction picture method
  with adaptive steps for any linear and nonlinear operators and coupled
  fields (`rk4ip()`), the generalized NLSE with self-steepening and the
  Blow–Wood Raman response (`gnlse()`), paraxial Kerr beam propagation in
  1D and 2D with multiphoton absorption and step control by the nonlinear
  phase (`beam_propagate()`); dispersion and nonlinear lengths, soliton
  order, period and fission length, SPM phase and broadening and the
  soliton self-frequency shift; checked against the SPM broadening
  formula, the fundamental and higher-order solitons, the convergence
  orders dz² and dz⁴, Gordon's shift and free Gaussian beams (notebooks
  727 (SPM and solitons in fibres) and 712 (Kerr effect and self-focusing))
- `fibres`: new, tested: optical fibres in practical units (µm, km, ps,
  ps/(nm km)); radial index profiles (step, graded with any exponent,
  triangular, W, GeO₂-doped silica after Fleming and a G.652 standard fibre
  model `smf28()`), the NA, V number and acceptance angle; ray classes
  (bound, tunnelling, refracting), meridional and skew rays in a step core,
  graded cores as `grin.IndexField` for `grin.trace()`; a radial finite
  volume scalar mode solver (LP modes of any profile, checked against the
  characteristic equation and the parabolic analytic modes), exact vector
  modes of the step fibre, Petermann II mode field diameter and Marcuse's
  bend loss; effective and group index, dispersion D and slope by finite
  differences, material and waveguide dispersion (Gloge), WKB group delays
  and delay spreads of multimode fibres and the optimal profile exponent
  (Olshansky and Keck), PMD of random birefringent sections; loss spectrum
  of silica (Rayleigh, UV, IR and OH); fibre Bragg gratings by coupled mode
  theory (uniform analytic, piecewise uniform transfer matrices with
  apodization, chirp and phase shifts; checked against `thin_films`), group
  delay and the Bragg shift with strain and temperature (notebooks 721 (light in a fibre) to
  726 (fibre link))
- `fibrecomm`: new, tested: a basic intensity modulated fibre link; PRBS
  patterns, NRZ transmitters with extinction ratio, rise time and transient
  chirp, linear pulse propagation with β₂, β₃ and loss (checked against
  the Gaussian formulas), PIN and APD receivers with shot and thermal noise
  and a Gaussian filter, Q factor, BER and sensitivity (Agrawal), optimum
  APD gain, eye diagrams and openings, power and rise-time budgets and the
  Bellcore dispersion penalty, laser intensity noise (`rin_noise()`, the
  `rin_db_hz` of `detect()`) (notebooks 724 (pulse broadening) to 726 (fibre link));
  nonlinear propagation is in `splitstep`
- `optical_comms`: new, tested: amplified, coherent and WDM links. ASE
  power and the OSNR of a chain of amplified spans (`osnr_db()`, checked
  against the 58 dB rule), Gray coded BPSK to 64QAM constellations with
  bit mapping and minimum distance decisions, BER in white Gaussian noise
  (checked by Monte Carlo through root raised cosine pulses and the
  matched filter), the 90 degree hybrid with balanced detection, digital
  compensation of chromatic dispersion, Wiener laser phase noise and
  Viterbi-Viterbi carrier recovery, the GN model of nonlinear
  interference with the optimum launch power, and the Shannon capacity
  (notebook 728, optical communication systems)
- `slab_waveguides`: new, tested: planar waveguides. Guided modes of the
  asymmetric slab from the transverse resonance (TE and TM), Kogelnik's
  normalized b-V curves and cutoffs, mode fields, confinement factor and
  effective thickness, multilayer slabs by the transfer matrix (slot
  waveguide), the directional coupler from supermodes and from coupled
  mode theory, and the effective index method for rib waveguides checked
  against a 2D finite-difference solver (notebook 720, slab waveguides)
- `detectors`: new, tested: photodetectors and photon statistics in SI
  units. Responsivity and quantum efficiency, band gaps (Varshni for Si
  and InGaAs, Hansen for HgCdTe) and cutoffs, absorption coefficients
  (Green's table for Si, direct gap and Kane region models with Urbach
  tails) and the quantum efficiency of a layer, junction capacitance, RC
  and transit time bandwidth, shot, thermal, RIN and APD excess noise,
  NEP, D*, the background limited and R₀A limited detectivity, Q, BER,
  sensitivity and the optimum APD gain (wrapped by `fibrecomm`, whose
  receiver functions keep their units; `lidar.excess_noise()` comes from
  here), the quantum limit of photon counting; SPAD click probability,
  paralyzable and non-paralyzable dead time with simulation and
  correction; Poisson, thermal (negative binomial) and number state
  distributions, Mandel Q, g2, binomial thinning, chaotic light and
  counts in windows; number states on a beam splitter, HBT cross
  correlation and the Hong–Ou–Mandel dip; checked against the closed
  forms by Monte Carlo (notebook 730, detectors and photon statistics)
- `quantum_states`: new, tested: one mode of light in a truncated Fock
  basis. Number, coherent, thermal, squeezed and displaced squeezed
  states, photon statistics and g2(0), quadrature variances, homodyne
  distributions and samples, Wigner functions; g2(tau) of chaotic light,
  single emitters and resonance fluorescence, background correction, a
  Monte Carlo of the Hanbury Brown and Twiss measurement with jitter and
  dark counts; squeezing with losses and the OPO spectrum (notebook 740,
  antibunching and squeezed light)
- `multiphoton`: new, tested: photons in linear networks. Permanents by
  Ryser's formula, beam splitters, Fourier and Haar-random multiports,
  output probabilities of identical, distinguishable and partially
  distinguishable photons (Gram matrix), the Hong-Ou-Mandel coincidence,
  joint spectral amplitudes of down-conversion and their Schmidt
  decomposition, Mach-Zehnder and NOON states (notebook 741, multiphoton
  interference)
- `qkd`: new, tested: quantum key distribution. A Monte Carlo of BB84
  with intercept and resend, the Shor-Preskill secret fraction, fibre
  links with dark counts, key rates of weak coherent pulses without
  decoys (GLLP), with infinite decoys and with the vacuum + weak decoy
  bounds, and the CHSH value of entangled pairs (notebook 742, quantum key
  distribution)
