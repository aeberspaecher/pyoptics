"""Optional parameters that change the physics, against independent
calculations: the refractive index of the medium must act as a change of the
wavelength to lambda/n, and offsets, losses, noise and dispersion must agree
with closed formulas, direct integration or a simulation."""

import numpy as np
import pytest

from pyoptics import (abcd, analytic_phase, analytical, coherence, crystals, detectors, electrooptics,
                      ellipsometry, fibrecomm, fibres, gratings, holography, illumination, lasers, lensing,
                      lidar, lightsheet, liquid_crystals, microscope_optics, microscopy, mie, modes,
                      multiphoton, nonlinear, optical_comms, propagators, pulse_measurement, qkd,
                      quantum_states, raywave, resonators, schlieren, sensor, slab_waveguides,
                      source_modes, spectroscopy, splitstep, surface_scatter, tilted, turbulence,
                      tweezers, two_beam)

WL, N_MED = 0.8, 1.37
X = (np.arange(96) - 48)*0.6
XX, YY = np.meshgrid(X, X)
FIELD = np.exp(-((XX - 3)**2/60 + (YY + 2)**2/90))*np.exp(0.1j*XX)


def close(a, b, rtol=1E-6):
    """Maximum error relative to the largest value of b."""
    a, b = np.asarray(a), np.asarray(b)
    return np.max(np.abs(a - b)) <= rtol*np.max(np.abs(b))


# ---------------------------------------------------------------- index of the medium

@pytest.mark.parametrize("name", ["rayleigh_sommerfeld_I_IR", "rayleigh_sommerfeld_I_DI",
                                  "rayleigh_sommerfeld_I_TF", "fresnel_IR", "fresnel_TF",
                                  "fresnel_rescaling", "fraunhofer"])
def test_propagators_in_a_medium(name):
    f = getattr(propagators, name)
    a, b = f(FIELD, X, X, 90.0, WL, n=N_MED), f(FIELD, X, X, 90.0, WL/N_MED)
    assert close(a[0], b[0]) and close(a[1], b[1])


@pytest.mark.parametrize("name", ["shifted_angular_spectrum", "fresnel_scaled", "fraunhofer_scaled"])
def test_scaled_propagators_in_a_medium(name):
    f = getattr(propagators, name)
    xo = np.linspace(-10, 20, 40)
    assert close(f(FIELD, X, X, 90.0, WL, xo, xo, n=N_MED)[0], f(FIELD, X, X, 90.0, WL/N_MED, xo, xo)[0])


@pytest.mark.parametrize("name", ["vectorial_mansuripur", "vectorial_fresnel",
                                  "vectorial_rayleigh_sommerfeld_TF"])
def test_vectorial_propagators_in_a_medium(name):
    f = getattr(propagators, name)
    V = np.stack([FIELD, 0.3j*FIELD], -1)
    assert close(f(V, X, X, 90.0, WL, n=N_MED)[0], f(V, X, X, 90.0, WL/N_MED)[0])


def test_tilted_plane_and_geometric_propagation_in_a_medium():
    a = tilted.tilted_plane(FIELD, X, X, 40.0, WL, n=N_MED, angles=(0.3, 0.1))[0]
    assert close(a, tilted.tilted_plane(FIELD, X, X, 40.0, WL/N_MED, angles=(0.3, 0.1))[0])
    A = np.exp(-(XX**2 + YY**2)/50)
    phase = -2*np.pi*N_MED/WL*(np.sqrt(XX**2 + YY**2 + 200**2) - 200)
    for u, v in zip(analytic_phase.geometric_propagation(A, phase, X, X, 50.0, WL, n=N_MED),
                    analytic_phase.geometric_propagation(A, phase, X, X, 50.0, WL/N_MED)):
        assert close(u, v)


def test_gaussian_beam_in_a_medium_against_propagation():
    x = (np.arange(128) - 64)*0.5
    q0 = 1j*np.pi*6**2*N_MED/WL
    E = propagators.rayleigh_sommerfeld_I_TF(abcd.gaussian_field(x, x, q0, WL, N_MED), x, x, 100.0, WL,
                                             n=N_MED)[0]
    q = abcd.transform_q(abcd.free_space(100.0, N_MED), q0, N_MED, N_MED)
    ref = abcd.gaussian_field(x, x, q, WL, N_MED)
    assert close(np.abs(E), np.abs(ref), 2E-3)


def test_mie_in_a_medium():
    th, R, ns = np.linspace(0.1, 3, 20), 1.3, 1.6 + 0.01j
    for f in (analytical.mie_amplitudes, mie.phase_function, mie.degree_of_polarization):
        assert close(f(th, R, ns, WL, N_MED), f(th, R, ns/N_MED, WL/N_MED))
    assert close(analytical.mie_efficiencies(R, ns, WL, N_MED),
                 analytical.mie_efficiencies(R, ns/N_MED, WL/N_MED))


@pytest.mark.parametrize("polarization", ["E", "H"])
def test_cylinder_in_a_medium(polarization):
    x, y = np.linspace(0.1, 3, 30), np.full(30, 0.7)
    a = analytical.cylinder_field(x, y, 1.3, 1.6, WL, N_MED, polarization=polarization)
    assert close(a, analytical.cylinder_field(x, y, 1.3, 1.6/N_MED, WL/N_MED, polarization=polarization))


def test_holography_in_a_medium():
    angle, shifts = (0.2, 0.05), np.arange(4)*np.pi/2
    frames = holography.phase_shifted_holograms(FIELD, X, X, WL, shifts, ref_angle=angle, ref_amp=1.3,
                                                n=N_MED)
    assert close(holography.reconstruct_phase_shifting(frames, shifts, X, X, WL, angle, 1.3, N_MED), FIELD)
    for p in ("asm", "fresnel"):
        assert close(holography.refocus(FIELD, X, X, 30.0, WL, n=N_MED, propagator=p),
                     holography.refocus(FIELD, X, X, 30.0, WL/N_MED, propagator=p))


def test_mode_coupling_in_a_medium():
    w = 5.0
    g = np.exp(-(XX**2 + YY**2)/w**2)
    tilt, dz = np.array([0, 0.02, 0.05]), np.array([0, 30, 90.0])
    k = 2*np.pi*N_MED/WL
    assert close(modes.coupling_vs_tilt(g, g, X, X, WL, tilt, n=N_MED),
                 np.exp(-(k*np.sin(tilt)*w)**2/4), 1E-4)
    assert close(modes.coupling_vs_defocus(g, g, X, X, WL, dz, n=N_MED),
                 1/(1 + (dz/(k*w**2))**2), 5E-3)


def test_partially_coherent_beams_in_a_medium():
    x = np.linspace(-60, 60, 801)

    def rms(ensemble):
        intensity = sum(w*f.irradiance().ravel() for f, w in ensemble)
        return np.sqrt(np.sum(x**2*intensity)/np.sum(intensity))

    e = source_modes.gaussian_schell(5.0, 4.0, WL, x, n=N_MED, distance=200.0)
    assert rms(e) == pytest.approx(source_modes.gsm_width(5.0, 4.0, 200.0, WL, N_MED), rel=0.01)
    e = source_modes.multimode_laser(10.0, (3.0, 1.0), WL, x, n=N_MED, distance=200.0)
    w = 10*np.sqrt(1 + (200*3*WL/N_MED/np.pi/100)**2)
    assert 2*rms(e) == pytest.approx(w, rel=0.01)


def test_rays_and_microscopy_in_a_medium():
    a, b = raywave.field_to_rays(FIELD, X, X, WL, n=N_MED), raywave.field_to_rays(FIELD, X, X, WL/N_MED)
    assert close(a.directions, b.directions) and close(a.power, b.power)
    z, x = np.linspace(-2, 2, 5), (np.arange(64) - 32)*0.1
    assert close(microscopy.mirror_response(z, 0.5, 1.2, n=1.5), microscopy.mirror_response(z, 0.5/1.5, 0.8))
    assert close(microscopy.pupil(x, x, 0.5, 1.2, n=1.5, defocus=0.4),
                 microscopy.pupil(x, x, 0.5/1.5, 0.8, defocus=0.4))
    assert close(lightsheet.scanned_beam_profile(z, 0.5, 0.3, 0.2, n=1.33),
                 lightsheet.scanned_beam_profile(z, 0.5/1.33, 0.3/1.33, 0.2/1.33, n=1.0), 1E-3)
    assert close(resonators.fresnel_number(1.0, 100.0, 1E-3, 1.5), resonators.fresnel_number(1.0, 100.0, 1E-3/1.5))


# ---------------------------------------------------------------- receivers and fibres

@pytest.mark.parametrize("k_A", [0.2, 0.7])
@pytest.mark.parametrize("gain", [1.0, 5.0, 20.0])
def test_sensitivity_reproduces_q(gain, k_A):
    # the ones carry twice the average power, the zeros none
    R, B, Q = 0.8, 1E9, 6.0
    P = detectors.sensitivity(Q, B, R, gain, k_A)
    s1, sT = detectors.noise_currents(2*P, B, R, gain, k_A)
    s0, _ = detectors.noise_currents(0.0, B, R, gain, k_A)
    assert detectors.q_factor(gain*R*2*P, 0, np.hypot(s1, sT), np.hypot(s0, sT)) == pytest.approx(Q)


def test_optimum_apd_gain_closed_form():
    Q, B, R, k_A = 6.0, 7E9, 0.9, 0.7
    M, P = detectors.optimum_apd_gain(Q, B, R, k_A)
    sT = detectors.thermal_noise(B, 50.0, 300.0, 3.0)
    assert M == pytest.approx(np.sqrt((sT/(Q*detectors.Q_E*B) + k_A - 1)/k_A), rel=3E-3)
    assert fibrecomm.optimum_apd_gain(Q, B/1E9, R, k_A)[1] == pytest.approx(P*1E3)


def test_uv_absorption_of_germania_doped_silica():
    # 6 mol% GeO2 at 0.7 µm: 1.10 dB/km (worked example in Keiser's book)
    assert fibres.attenuation_components(0.7, x_ge=0.06)["uv"] == pytest.approx(1.10, abs=0.005)
    # data sheet limits of standard fibre
    a = fibres.attenuation(np.array([1.31, 1.55]))
    assert 0.31 < a[0] < 0.35 and 0.17 < a[1] < 0.20


def test_fbg_index_offset():
    wl, z = np.linspace(1.549, 1.551, 51), np.linspace(0, 4000, 21)
    a = fibres.fbg_transfer_matrix(wl, z, 1.447, 0.535, 1E-4, dn_dc=2E-4)
    for u, v, w in zip(a, fibres.fbg_transfer_matrix(wl, z, 1.4472, 0.535, 1E-4),
                       fibres.fbg_uniform(wl, 4000, 1.447, 1E-4, period=0.535, dn_dc=2E-4)):
        assert close(u, v) and close(u, w)


def test_osnr_reference_bandwidth_and_lidar_down_chirp():
    d = optical_comms.osnr_db(0, 20, 5, 10) - optical_comms.osnr_db(0, 20, 5, 10, ref_bandwidth_ghz=50.0)
    assert d == pytest.approx(10*np.log10(50/12.5), abs=1E-6)
    B, T, R, v, wl = 1E9, 4E-5, 30.0, 5.0, 1.3E-6
    t = np.linspace(0, T, 50000, endpoint=False)
    f = np.fft.fftfreq(8*len(t), t[1] - t[0])
    for down, f_ref in zip((False, True), lidar.fmcw_beat_frequencies(R, B, T, v, wl)):
        b = lidar.fmcw_beat_signal(t, R, B, T, v, wl, down=down)
        assert abs(f[np.argmax(np.abs(np.fft.fft(b, 8*len(t))))]) == pytest.approx(abs(f_ref), abs=0.1/T)


# ---------------------------------------------------------------- pulses and nonlinear optics

def test_nlse_with_loss_and_higher_dispersion():
    t = np.linspace(-10, 10, 1024, endpoint=False)
    A = np.exp(-t**2/2)
    B = splitstep.nlse(t, A, 1.0, (0,), 1.5, alpha=0.7)
    L_eff = (1 - np.exp(-0.7))/0.7
    assert close(B, A*np.exp(-0.35)*np.exp(1.5j*A**2*L_eff), 1E-5)
    assert close(splitstep.nlse(t, A, 1.0, (0.5, 0.2, 0.1)), splitstep.gnlse(t, A, 1.0, (0.5, 0.2, 0.1), steps=50))


def test_spectrum_phase_origin():
    t = np.linspace(-10, 10, 1024, endpoint=False)
    Om, S = splitstep.spectrum(t, np.exp(-(t - 1)**2/2))
    ref = np.sqrt(2*np.pi)*np.exp(-Om**2/2 + 1j*Om)
    assert close(S*np.exp(1j*Om*t[0]), ref)


def test_raman_response_times():
    t = np.linspace(-10, 10, 4096, endpoint=False)
    h = splitstep.raman_response(t, 0.05, 0.09)
    assert np.sum(h)*(t[1] - t[0]) == pytest.approx(1, rel=2E-3)


def test_third_order_phase_delays_the_pulse():
    t = (np.arange(4096) - 2048)*0.5
    E = pulse_measurement.gaussian_pulse(t, 20.0)
    I = np.abs(pulse_measurement.add_spectral_phase(E, t, tod=5E3))**2
    w, S = pulse_measurement.frequencies(t), np.abs(pulse_measurement.spectrum(E))**2
    assert np.sum(t*I)/np.sum(I) == pytest.approx(5E3/2*np.sum(w**2*S)/np.sum(S), rel=1E-3)


def test_three_wave_mixing_with_mismatch():
    lam, n, dk = (1.5E-6, 1.0E-6, 0.6E-6), (2.2, 2.21, 2.25), 300.0
    z = np.linspace(0, 0.01, 101)
    I = np.abs(nonlinear.three_wave(z, (1E5, np.sqrt(3E10), 0), lam, n, 5E-12, dk=dk))**2
    assert np.ptp(I.sum(1)) < 1E-6*I.sum(1)[0]
    photons = I*np.array(lam)
    assert close(photons[:, 0] + photons[:, 2], np.full(len(z), photons[0, 0]))    # Manley-Rowe
    u = nonlinear.three_wave(z, (1.0, 0, 1E6), lam, n, 5E-12, dk=dk)
    G = nonlinear.parametric_gain_coefficient(1E12, 5E-12, lam, n)
    assert close(np.abs(u[:, 0])**2, nonlinear.opa_gain(G, z, dk), 1E-4)


def test_shg_pulse_seed_mismatch_and_walk_off():
    t = np.linspace(-1, 1, 32, endpoint=False)
    one = np.ones(32, complex)
    a1, a2 = nonlinear.shg_pulse(t, one, 1.0, 1.3, dk=2.0, A2=0.3j*one, steps=400)
    k = nonlinear.shg_kappa(1, 1E-6, 1.5, 1.6)
    s1, s2 = nonlinear.shg(np.linspace(0, 1, 5), 1.0, 1E-6, 1.5, 1.6, 1.3/k, dk=2.0, a2_0=0.3j)
    assert abs(a2[0])**2 == pytest.approx(abs(s2[-1])**2, rel=1E-6)
    assert abs(a1[0])**2 == pytest.approx(abs(s1[-1])**2, rel=1E-6)
    # the harmonic alone: delay gvm z and dispersive broadening
    t = np.linspace(-40, 40, 1024, endpoint=False)
    p = np.exp(-t**2/8).astype(complex)
    I = np.abs(nonlinear.shg_pulse(t, 0*p, 3.0, 0.0, gvm=2.0, beta2=(0, 5.0), A2=p, steps=20)[1])**2
    c = np.sum(t*I)/np.sum(I)
    assert c == pytest.approx(6, rel=1E-6)
    assert np.sqrt(2*np.sum((t - c)**2*I)/np.sum(I)) == pytest.approx(2*np.sqrt(1 + (15/4)**2), rel=1E-6)


def test_boyd_kleinman_with_walk_off():
    xi, B, sg = 2.0, 1.5, 0.6
    T = np.linspace(-xi, xi, 601)
    d = T[:, None] - T
    f = np.exp(1j*sg*d - B**2*d**2/xi)/((1 + 1j*T[:, None])*(1 - 1j*T))
    ref = np.trapezoid(np.trapezoid(f, T), T).real/(4*xi)
    assert nonlinear.boyd_kleinman_h(xi, sg, B) == pytest.approx(ref, rel=1E-4)


def test_master_equation_soliton_and_ring_modes():
    t = np.linspace(-20, 20, 1024, endpoint=False)
    A, _ = lasers.master_equation(t, 1/np.cosh(t), 500, 0.0, 1.0, 1E9, 0.0, gdd=-0.02, spm=0.02)
    assert np.max(np.abs(np.abs(A) - 1/np.cosh(t))) < 3E-3
    f = lasers.mode_frequencies(0.3, 5E14, 5.0001E14, n=1.5, ring=True)[0]
    assert f[1] - f[0] == pytest.approx(299792458/0.45, rel=1E-6)


# ---------------------------------------------------------------- waveguides, modulators, crystals

@pytest.mark.parametrize("polarization", ["TE", "TM"])
def test_slab_cutoff_and_confinement(polarization):
    nf, ns, nc, wl, d = 2.0, 1.5, 1.0, 0.8, 0.9
    for m in range(3):
        dc = slab_waveguides.cutoff_thickness(m, nf, ns, nc, wl, polarization)
        counts = [len(slab_waveguides.slab_modes(dc*s, nf, ns, nc, wl, polarization)) for s in (0.999, 1.001)]
        assert counts == [m, m + 1]
    z = np.linspace(-8, 9, 200001)
    n = np.where(z < 0, ns, np.where(z > d, nc, nf))
    for N in slab_waveguides.slab_modes(d, nf, ns, nc, wl, polarization)[:2]:
        u2 = slab_waveguides.mode_field(z, d, nf, ns, nc, wl, N, polarization)**2
        if polarization == "TM":
            u2 = u2/n**2
        inside = (z >= 0) & (z <= d)
        ref = np.trapezoid(u2[inside], z[inside])/np.trapezoid(u2, z)
        assert slab_waveguides.confinement_factor(d, nf, ns, nc, wl, N, polarization) == pytest.approx(ref, rel=1E-3)


def test_travelling_wave_electrode_loss():
    f, L = np.array([5.0, 20.0, 40.0]), 0.03
    z = (np.arange(5000) + 0.5)/5000*L
    a = 0.6*np.sqrt(f)*100/(20/np.log(10))                       # field loss, 0.6 dB/(cm sqrt(GHz))
    b = 2*np.pi*f*1E9*(4.2 - 2.18)/299792458
    H = np.mean(np.exp((1j*b - a)[:, None]*z), 1)
    assert close(electrooptics.travelling_wave_response(f, L, alpha0_db=0.6), H, 1E-5)


def test_faraday_rotation_follows_the_field_direction():
    wl, rho, n, d = 0.6, 0.3, 1.9, 5.0
    g = crystals.faraday_g(rho, wl, n)
    for s in (1, -1):
        eps = crystals.gyrotropic_eps(n**2*np.eye(3), g, direction=(0, 0, s))
        t, _ = crystals.stack_jones([(eps, d)], wl, n_in=n, n_out=n)
        assert np.arctan((t[1, 0]/t[0, 0]).real) == pytest.approx(np.arctan(np.tan(s*rho*d)), abs=1E-3)
    e = 0.05
    assert np.allclose(crystals.isolator(input_angle=0.4, rotation=np.pi/4 + e), (np.cos(e)**2, np.sin(e)**2))


def test_freedericksz_threshold_and_first_integral():
    kw = dict(K11=8E-12, K22=5E-12, K33=20E-12, eps_par=12.0, eps_perp=4.0)
    V_t = liquid_crystals.threshold_voltage(8E-12, 12.0, 4.0)
    below, above = (liquid_crystals.director_profile(f*V_t, pretilt=1E-4, **kw)[1].max() for f in (0.97, 1.03))
    assert below < 0.01 and above > 0.1
    V = 1.5*V_t
    z, th = liquid_crystals.director_profile(V, n_nodes=201, pretilt=1E-3, **kw)[:2]
    eps = 4 + 8*np.sin(th)**2
    D = liquid_crystals.EPS0*V/np.trapezoid(1/eps, z)
    K = 8E-12*np.cos(th)**2 + 20E-12*np.sin(th)**2
    inv = (K*np.gradient(th, z)**2/2 - D**2/(2*liquid_crystals.EPS0*eps))[5:-5]
    assert np.ptp(inv) < 3E-3*np.abs(inv).mean()


# ---------------------------------------------------------------- quantum optics

def test_squeezing_angle():
    th, r, N = 0.45, 0.6, 80
    st = quantum_states.squeezed_vacuum(r, N, 2*th)
    assert quantum_states.quadrature_variance(st, th) == pytest.approx(np.exp(-2*r), rel=1E-5)
    assert close((quantum_states.squeeze(r, N, 2*th)@quantum_states.fock(0, N))[:30], st[:30], 1E-5)


def test_hom_and_mach_zehnder_with_unbalanced_splitters():
    T, R = 0.7, 0.3
    U = multiphoton.mach_zehnder(0.8, T)
    assert abs(U[0, 0])**2 == pytest.approx(T**2 + R**2 - 2*T*R*np.cos(0.8))
    assert np.allclose(U@U.conj().T, np.eye(2))
    P = multiphoton.hom_coincidence_probability(np.sqrt(0.9), T)
    assert detectors.hom_coincidence(0.0, 1E12, T, 0.9) == pytest.approx(P/(T**2 + R**2))


def test_qkd_dark_counts_and_misalignment():
    rng = np.random.default_rng(0)
    # small dark counts: the formula neglects coincidences with the signal
    k, mu, eta, dark, mis = 4000000, 0.5, 0.1, 1E-3, 0.03
    light, click = rng.poisson(mu*eta, k) > 0, rng.random(k) < dark
    got = light | click
    err = np.where(light, rng.random(k) < mis, rng.random(k) < 0.5)[got].mean()
    gain, qber = qkd.wcp_gain_error(mu, eta, dark, mis)
    assert gain == pytest.approx(got.mean(), rel=0.01) and qber == pytest.approx(err, rel=0.05)
    # intercept-resend on 40 % of the photons adds 10 % errors
    assert qkd.bb84(400000, error_rate=0.05, intercept=0.4, loss=0.3, rng=1)["qber"] == \
        pytest.approx(0.05 + 0.1 - 2*0.05*0.1, abs=0.005)


# ---------------------------------------------------------------- the rest

def test_lorentz_background_index_and_kramers_kronig():
    nu = np.linspace(1, 4000, 20000)
    n = spectroscopy.lorentz_index(nu, 1000.0, 0.05, 60.0, eps_inf=2.25)
    assert np.max(np.abs(spectroscopy.kramers_kronig(nu, n.imag) + 1.5 - n.real)) < 2E-3
    # rho = 1 is a mirror image: the pseudo-dielectric function is that of the ambient times sin(theta)**2
    assert ellipsometry.pseudo_dielectric(1 + 0j, 60.0, 1.33) == pytest.approx(1.33**2*0.75)


def test_young_fringes_with_extended_source_and_slits():
    x, d, src, R, L, lam, b = np.linspace(-4E-3, 4E-3, 400), 2E-4, 1E-3, 0.5, 1.0, 5E-7, 5E-5
    s = np.linspace(-src/2, src/2, 2001)[:, None]
    ref = np.mean((1 + np.cos(2*np.pi*d/lam*(x/L + s/R)))/2, 0)*np.sinc(b*x/lam/L)**2
    assert close(two_beam.young_fringes(x, lam, d, L, b, src, R), ref, 1E-3)


@pytest.mark.parametrize("shape", list(coherence.SHAPES))
def test_coherence_time_of_line_shapes(shape):
    f = np.linspace(-200, 200, 400001)
    S = coherence.line_spectrum(f, 1.0, shape)
    S = S/np.trapezoid(S, f)
    assert np.trapezoid(S**2, f) == pytest.approx(coherence.coherence_time_analytic(1.0, shape), rel=5E-3)


def test_grating_orders_in_glass():
    sines = {m: 1.5*np.sin(0.4) + m*0.5/0.9 for m in range(-9, 10)}
    orders = gratings.propagating_orders(0.5, 0.9, 0.4, 1.5, 1.0)
    assert sorted(int(m) for m in orders) == [m for m, s in sines.items() if abs(s) < 1]


def test_turbulence_outer_scale_and_aperture():
    assert turbulence.noll_variance(1, 3.0)/turbulence.noll_variance(1) == pytest.approx(3**(5/3))
    screens = [turbulence.phase_screen(128, 0.04, 0.2, L0=2.0, l0=0.0, rng=i) for i in range(60)]
    r, D = turbulence.structure_function(screens, 0.04, 20)
    assert np.allclose(D[[4, 9, 19]], turbulence.structure_function_theory(r, 0.2, 2.0)[[4, 9, 19]], rtol=0.1)


@pytest.mark.parametrize("angle", [0.0, 0.6, 2.0])
def test_rotated_schlieren_knife(angle):
    N, L, wl, f = 128, 0.1, 5E-7, 1.0
    x = (np.arange(N) - N//2)*L/N
    U, V = np.meshgrid(x, x)
    W = 2E-9*np.cos(2*np.pi*(4*U + 6*V)/L)
    E = schlieren.filtered_image(np.exp(2j*np.pi*W/wl), x, x, wl, f,
                                 lambda a, b: schlieren.knife_edge(a, b, 0.0, angle))
    I = np.abs(E)**2
    assert close(I/I.mean() - 1, schlieren.knife_edge_transfer(W, x, x, wl, f, angle=angle), 0.02)


def test_scatter_with_reflectance_integrates_to_tis():
    wl, ti = 0.6, 0.5
    th, ph = np.linspace(0, np.pi/2, 1200), np.linspace(0, 2*np.pi, 360, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")

    def psd(f):
        return surface_scatter.k_correlation_psd(f, 1E-9, 30.0, 1.8)

    B = surface_scatter.rayleigh_rice_bsdf(psd, wl, ti, T, P, reflectance=0.8)
    total = np.trapezoid((B*np.cos(T)*np.sin(T)).sum(1)*ph[1], th)
    assert total == pytest.approx(surface_scatter.tis_from_psd(psd, wl, ti, 0.8), rel=2E-3)


def test_small_sphere_in_other_polarizations():
    r = np.array([0.15, 0.05, 0.1])
    for pol in ("circular", "y"):
        waves = tweezers.focus_plane_waves(1.2, 1.33, 40, 64, 1.0, pol)
        F = tweezers.MieTrap(0.03, 1.57, 1.064, 1.2, polarization=pol).force(r)
        assert close(F, tweezers.dipole_force(r, 0.03, 1.57, 1.064, waves), 0.01)


def test_schwarzschild_radius_scaling_and_light_pipe_indices():
    b = np.array([50.0, 200.0])
    assert close(lensing.schwarzschild_deflection(3*b, 3.0), lensing.schwarzschild_deflection(b, 1.0))
    P, d = illumination.tilted_beam(2000, 1.0, 0.3, azimuth=0.7, rng=1)[:2]
    P = np.column_stack([P[:, :2]*0.3, P[:, 2]])
    out = illumination.light_pipe(P, d, 1.0, 7.3, height=0.8, n_pipe=1.5, n_in=1.2, n_out=1.3)
    k = out[1][np.isfinite(out[1][:, 0])]
    # parallel walls keep n |sin| along each axis
    assert np.allclose(1.3*np.abs(k[:, :2]), 1.2*np.abs(d[0, :2]))


def test_beam_displacer_thickness_and_microscope_tube_lens():
    T = sensor.olpf_thickness(0.003, 2.3124, 2.2238, 0.6)
    p = sensor.poynting_direction(2.3124, 2.2238, np.array([np.sin(0.6), 0, np.cos(0.6)]), [0, 0, 1])
    assert abs(p[0]/p[2]*T) == pytest.approx(0.003)
    named, _ = microscope_optics.microscope_system(20, 0.5, tube_lens="Olympus")
    number, _ = microscope_optics.microscope_system(20, 0.5, tube_lens=microscope_optics.TUBE_LENSES["Olympus"])
    assert [e.z for e in named] == [e.z for e in number]
