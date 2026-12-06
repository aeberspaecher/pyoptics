"""Amplified, coherent and wavelength-multiplexed fibre links: the
optical signal to noise ratio, modulation formats, the coherent receiver
and its digital signal processing, the nonlinear limit and capacity.

This module goes beyond the single unamplified span of `pyoptics.fibrecomm`
(intensity modulation, direct detection) to the long-haul systems of
today. Units: power in W or dBm as named, frequencies in Hz or GHz as
named, time in ps for waveforms (as in `fibrecomm`), lengths in km,
beta_2 in ps**2/km, gamma in 1/(W km), attenuation in dB/km.

Amplified spontaneous emission
------------------------------
An optical amplifier of gain G adds amplified spontaneous emission (ASE)
with the power spectral density n_sp h nu (G - 1) per polarization; the
noise figure is NF = 2 n_sp (for G >> 1), at best 3 dB. In a reference
bandwidth B (both polarizations) the ASE power of one amplifier is
NF h nu (G - 1) B (`ase_power()`). A chain of N spans, each with a loss
compensated by an amplifier of the same gain, has the optical signal to
noise ratio (`osnr_db()`) ::

    OSNR = P_ch/(N NF h nu (G - 1) B_ref),

in dB for B_ref = 12.5 GHz (0.1 nm at 1550 nm) the well known rule
OSNR = 58 + P_ch[dBm] - L_span[dB] - NF[dB] - 10 log10 N.

Modulation formats
------------------
`constellation()` gives the symbols of BPSK, QPSK, 8PSK, 16QAM and 64QAM
(unit mean energy, Gray coded); `modulate()` and `demodulate()` map bits
to symbols and back (minimum distance decisions). `ber_awgn()` is the bit
error rate in additive white Gaussian noise against the SNR per symbol
Es/N0 (exact for BPSK and QPSK, the usual nearest-neighbour approximation
with Gray coding for the others), and `required_snr_db()` inverts it,
e.g. at the threshold 3.8e-3 of hard-decision forward error correction.
`add_awgn()` adds complex Gaussian noise of a given SNR.

Coherent receiver
-----------------
`hybrid_90()` mixes the signal field with a local oscillator in a 90
degree hybrid; the differences of its four outputs (balanced detection)
are proportional to Re and Im of E_s E_LO*, the signal field itself,
while the direct-detection terms abs(E_s)**2 and abs(E_LO)**2 cancel.
`rrc_taps()` is the root raised cosine pulse, `pulse_shape()` and
`matched_filter()` apply it. `compensate_dispersion()` undoes chromatic
dispersion in the receiver by the inverse all-pass filter of the fibre.
`phase_noise()` is the Wiener phase of lasers with a given linewidth
(sum of transmitter and local oscillator), and `viterbi_viterbi()`
estimates and removes it from QPSK by the fourth power method.

Nonlinear limit
---------------
The Kerr effect adds nonlinear interference (NLI) between and within the
channels of a WDM comb. In the Gaussian noise model (Poggiolini et al.)
its power in a channel grows as eta P**3; for Nyquist WDM of total
bandwidth B_tot, symbol rate R_s, per span (`gn_eta()`) ::

    eta = (8/27) gamma**2 L_eff**2 asinh(pi**2/2 abs(beta_2) L_eff,a B_tot**2)/(pi abs(beta_2) L_eff,a R_s**2),

with L_eff = (1 - exp(-alpha L))/alpha and L_eff,a = 1/alpha (alpha the
power attenuation in 1/km), added incoherently over the spans. The SNR
P/(P_ASE + eta P**3) is largest at the launch power (`optimum_launch()`)
P_opt = (P_ASE/(2 eta))**(1/3), where the NLI is half the ASE.
`shannon_capacity()` is log2(1 + SNR) per symbol and polarization.

References
----------
G. P. Agrawal, "Fiber-Optic Communication Systems", 4th ed., Wiley
(2010), chapters 7, 10 and 11.

E. Desurvire, "Erbium-Doped Fiber Amplifiers", Wiley (1994).

K. Kikuchi, "Fundamentals of coherent optical fiber communications", J.
Lightwave Technol. 34, 157 (2016).

S. J. Savory, "Digital coherent optical receivers: algorithms and
subsystems", IEEE J. Sel. Top. Quantum Electron. 16, 1164 (2010).

A. J. Viterbi and A. M. Viterbi, "Nonlinear estimation of PSK-modulated
carrier phase with application to burst digital transmission", IEEE
Trans. Inf. Theory 29, 543 (1983).

P. Poggiolini, G. Bosco, A. Carena, V. Curri, Y. Jiang and F. Forghieri,
"The GN-model of fiber non-linear propagation and its applications", J.
Lightwave Technol. 32, 694 (2014).

R.-J. Essiambre, G. Kramer, P. J. Winzer, G. J. Foschini and B. Goebel,
"Capacity limits of optical fiber networks", J. Lightwave Technol. 28, 662
(2010).

J. G. Proakis and M. Salehi, "Digital Communications", 5th ed.,
McGraw-Hill (2008), chapter 4.
"""

import numpy as np
from scipy.special import erfc

from . import fibrecomm

__all__ = ["H_PLANCK", "C_LIGHT", "ase_power", "osnr_db", "osnr_to_snr_db", "constellation",
           "modulate", "demodulate", "ber_awgn", "required_snr_db", "add_awgn", "hybrid_90", "rrc_taps",
           "pulse_shape", "matched_filter", "compensate_dispersion", "phase_noise", "viterbi_viterbi",
           "gn_eta", "optimum_launch", "shannon_capacity"]

H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8

FORMATS = {"bpsk": 2, "qpsk": 4, "8psk": 8, "16qam": 16, "64qam": 64}


def ase_power(gain_db, nf_db, bandwidth_ghz=12.5, wavelength_nm=1550.0):
    """ASE power (W) of one amplifier in the bandwidth, both
    polarizations: NF h nu (G - 1) B."""

    nu = C_LIGHT/(wavelength_nm*1e-9)
    G = 10**(np.asarray(gain_db, float)/10)
    return 10**(np.asarray(nf_db, float)/10)*H_PLANCK*nu*(G - 1)*bandwidth_ghz*1e9


def osnr_db(launch_dbm, span_loss_db, nf_db, n_spans, ref_bandwidth_ghz=12.5, wavelength_nm=1550.0):
    """OSNR (dB, in the reference bandwidth) after n_spans spans, each
    followed by an amplifier that compensates its loss."""

    p = 10**(np.asarray(launch_dbm, float)/10)*1e-3
    ase = np.asarray(n_spans)*ase_power(span_loss_db, nf_db, ref_bandwidth_ghz, wavelength_nm)
    return 10*np.log10(p/ase)


def osnr_to_snr_db(osnr, symbol_rate_gbd, ref_bandwidth_ghz=12.5):
    """SNR per symbol (Es/N0 of both polarizations together, dB) of a
    Nyquist signal: OSNR + 10 log10(B_ref/R_s)."""

    return np.asarray(osnr, float) + 10*np.log10(ref_bandwidth_ghz/symbol_rate_gbd)


def _gray(n):
    return n ^ (n >> 1)


def constellation(fmt):
    """Symbols (complex, unit mean energy) of a format; symbol k carries
    the bits of the integer k (Gray coded: neighbours differ in one bit)."""

    fmt = fmt.lower()
    M = FORMATS[fmt]
    if fmt.endswith("psk"):
        pts = np.empty(M, complex)
        offset = np.pi/4 if M == 4 else 0.0
        for k in range(M):
            pts[_gray(k)] = np.exp(1j*(2*np.pi*k/M + offset))
        return pts
    m = int(np.sqrt(M))
    levels = np.arange(-(m - 1), m, 2, dtype=float)
    bits_axis = int(np.log2(m))
    pts = np.empty(M, complex)
    for i in range(m):
        for q in range(m):
            k = (_gray(i) << bits_axis) | _gray(q)
            pts[k] = levels[i] + 1j*levels[q]
    return pts/np.sqrt(np.mean(np.abs(pts)**2))


def modulate(bits, fmt):
    """Symbols for a bit array (length a multiple of log2 M)."""

    pts = constellation(fmt)
    k = int(np.log2(len(pts)))
    b = np.asarray(bits, int).reshape(-1, k)
    idx = b @ (1 << np.arange(k - 1, -1, -1))
    return pts[idx]


def demodulate(symbols, fmt):
    """Minimum distance decisions; returns the bits."""

    pts = constellation(fmt)
    k = int(np.log2(len(pts)))
    s = np.asarray(symbols).ravel()
    idx = np.empty(len(s), int)
    for a in range(0, len(s), 65536):
        idx[a:a + 65536] = np.argmin(np.abs(s[a:a + 65536, None] - pts[None, :]), axis=1)
    return ((idx[:, None] >> np.arange(k - 1, -1, -1)) & 1).ravel()


def _q(x):
    return 0.5*erfc(x/np.sqrt(2))


def ber_awgn(snr_db, fmt):
    """Bit error rate against Es/N0 (dB) in additive white Gaussian noise."""

    fmt = fmt.lower()
    M = FORMATS[fmt]
    k = np.log2(M)
    es = 10**(np.asarray(snr_db, float)/10)
    if fmt == "bpsk":
        return _q(np.sqrt(2*es))
    if fmt == "qpsk":
        return _q(np.sqrt(es))
    if fmt.endswith("psk"):
        return 2/k*_q(np.sqrt(2*es)*np.sin(np.pi/M))
    m = np.sqrt(M)
    return 4/k*(1 - 1/m)*_q(np.sqrt(3*es/(M - 1)))


def required_snr_db(fmt, ber=3.8e-3):
    """Es/N0 (dB) at which ber_awgn() reaches the given BER."""

    from scipy.optimize import brentq

    return brentq(lambda s: np.log(np.maximum(ber_awgn(s, fmt), 1e-300)) - np.log(ber), -10.0, 40.0)


def add_awgn(x, snr_db, rng=None, signal_power=None):
    """Add complex white Gaussian noise for the SNR (dB) relative to the
    mean power of x (or signal_power)."""

    rng = np.random.default_rng(rng)
    p = np.mean(np.abs(x)**2) if signal_power is None else signal_power
    n0 = p/10**(snr_db/10)
    return x + np.sqrt(n0/2)*(rng.standard_normal(np.shape(x)) + 1j*rng.standard_normal(np.shape(x)))


def hybrid_90(Es, Elo, responsivity=1.0):
    """Photocurrents of the four outputs of a 90 degree hybrid,
    abs(E_s + j**k E_LO)**2/4 for k = 0, 2, 1, 3 (times the responsivity),
    and the balanced I and Q currents (out0 - out1, out2 - out3), which are
    R Re(E_s E_LO*) and R Im(E_s E_LO*) with this hybrid."""

    Es, Elo = np.asarray(Es), np.asarray(Elo)
    outs = [responsivity*np.abs(Es + ph*Elo)**2/4 for ph in (1, -1, 1j, -1j)]
    return outs, outs[0] - outs[1], outs[2] - outs[3]


def rrc_taps(beta, sps, span=32):
    """Root raised cosine impulse response with the roll-off beta, sps
    samples per symbol and span symbols long, unit energy."""

    t = np.arange(-span*sps//2, span*sps//2 + 1)/sps
    h = np.empty_like(t)
    for i, ti in enumerate(t):
        if np.isclose(ti, 0.0):
            h[i] = 1 + beta*(4/np.pi - 1)
        elif beta > 0 and np.isclose(abs(ti), 1/(4*beta)):
            h[i] = beta/np.sqrt(2)*((1 + 2/np.pi)*np.sin(np.pi/(4*beta)) + (1 - 2/np.pi)*np.cos(np.pi/(4*beta)))
        else:
            h[i] = (np.sin(np.pi*ti*(1 - beta)) + 4*beta*ti*np.cos(np.pi*ti*(1 + beta)))/(
                np.pi*ti*(1 - (4*beta*ti)**2))
    return h/np.sqrt(np.sum(h**2))


def _cconv(x, h):
    """Circular convolution, h centred."""

    n = len(x)
    H = np.zeros(n, complex)
    c = len(h)//2
    H[:len(h)] = h
    H = np.roll(H, -c)
    return np.fft.ifft(np.fft.fft(x)*np.fft.fft(H))


def pulse_shape(symbols, sps, beta=0.1, span=32):
    """Upsample the symbols by sps and filter with the RRC pulse (periodic)."""

    x = np.zeros(len(symbols)*sps, complex)
    x[::sps] = symbols
    return _cconv(x, rrc_taps(beta, sps, span))*np.sqrt(sps)


def matched_filter(x, sps, beta=0.1, span=32):
    """Filter with the RRC pulse; sample every sps-th value for the
    symbols (periodic)."""

    return _cconv(x, rrc_taps(beta, sps, span))/np.sqrt(sps)


def compensate_dispersion(t, x, length_km, beta2):
    """Undo the dispersion beta2 (ps**2/km) of length_km: propagation with
    -beta2 (`fibrecomm.propagate()`)."""

    return fibrecomm.propagate(t, x, length_km, beta2=-beta2)


def phase_noise(n, dt_ps, linewidth_hz, rng=None):
    """Wiener phase (rad) of n samples dt_ps apart for the combined
    linewidth: increments of variance 2 pi linewidth dt."""

    rng = np.random.default_rng(rng)
    return np.cumsum(np.sqrt(2*np.pi*linewidth_hz*dt_ps*1e-12)*rng.standard_normal(n))


def viterbi_viterbi(symbols, block=32):
    """Remove the carrier phase of QPSK symbols by the fourth power method:
    the phase of the sum of -s**4 over a sliding block, unwrapped and
    divided by 4 (the ambiguity of a multiple of pi/2 that remains is
    resolved by pilot symbols or differential coding in practice; here the
    phase is assumed to start near zero). Returns the
    corrected symbols and the phase estimate."""

    s = np.asarray(symbols)
    s4 = -(s**4)                           # QPSK at pi/4 + k pi/2: s**4 = -|s|**4
    k = np.ones(block)
    avg = np.convolve(s4, k, mode="same")
    est = np.unwrap(np.angle(avg))/4
    return s*np.exp(-1j*est), est


def gn_eta(span_km, alpha_db=0.2, gamma=1.3, D=17.0, symbol_rate_gbd=32.0, total_bandwidth_ghz=4000.0,
           wavelength_nm=1550.0):
    """NLI coefficient eta (1/W**2) of one span for the centre channel of
    Nyquist WDM (GN model): P_NLI = eta P_ch**3 in the channel bandwidth."""

    alpha = alpha_db/(10*np.log10(np.e))/1e3          # 1/m (power)
    L = span_km*1e3
    leff = (1 - np.exp(-alpha*L))/alpha
    leffa = 1/alpha
    beta2 = abs(fibrecomm.beta2_from_D(D, wavelength_nm))*1e-27   # s**2/m
    g = gamma*1e-3                                      # 1/(W m)
    Rs = symbol_rate_gbd*1e9
    B = total_bandwidth_ghz*1e9
    return 8/27*g**2*leff**2*np.arcsinh(np.pi**2/2*beta2*leffa*B**2)/(np.pi*beta2*leffa*Rs**2)


def optimum_launch(p_ase, eta):
    """Launch power (W) of the best SNR, (P_ASE/(2 eta))**(1/3), and that
    SNR (linear), for the total ASE power and NLI coefficient."""

    p = (p_ase/(2*eta))**(1/3)
    return p, p/(p_ase + eta*p**3)


def shannon_capacity(snr):
    """Shannon capacity log2(1 + SNR) in bits per symbol and polarization
    (SNR linear)."""

    return np.log2(1 + np.asarray(snr, float))
