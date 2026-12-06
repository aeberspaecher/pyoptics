"""Measuring ultrashort pulses: intensity and interferometric
autocorrelation, frequency-resolved optical gating (SHG FROG) with its
retrieval, and spectral phase interferometry (SPIDER).

A femtosecond pulse is too short for any photodiode, so it is measured with
itself. All functions work on an envelope E(t) sampled on a uniform time
grid t (fs), centred on t = 0, with the carrier frequency omega_0 removed;
`spectrum()` and `from_spectrum()` convert to the spectral envelope
E(w) on the matching FFT frequency grid w = omega - omega_0 (rad/fs).

Pulses
------
`gaussian_pulse()` and `sech2_pulse()` give pulses of a given intensity
FWHM with an optional spectral phase (GDD, TOD); `add_spectral_phase()`
applies any phase polynomial. Their time-bandwidth products (FWHM of
intensity times FWHM of the spectrum in Hz) are 0.441 and 0.315 at the
Fourier limit (`TIME_BANDWIDTH`).

Autocorrelation
---------------
A noncollinear second harmonic autocorrelator records
A(tau) = int I(t) I(t - tau) dt (`intensity_autocorrelation()`), which
is always symmetric and wider than the pulse by the deconvolution factor
(sqrt(2) for a Gaussian, 1.543 for sech**2, `DECONVOLUTION`). A collinear
one records the fringes of E(t) e^(-i omega_0 t) + E(t - tau)
e^(-i omega_0 (t - tau)) through the second harmonic
(`interferometric_autocorrelation()`), with the peak-to-background ratio
8:1; chirp shows as a narrowing of the fringe region against the envelope.
Neither determines the pulse: different pulses have the same
autocorrelation.

FROG
----
SHG FROG resolves the autocorrelation spectrally,
I_FROG(w, tau) = abs(int E(t) E(t - tau) exp(i w t) dt)**2
(`shg_frog_trace()`). The trace determines the pulse up to the trivial
ambiguities of SHG FROG: a constant phase, a time shift and the direction
of time. The time reverse conj(E(-t)) has the opposite spectral phase, so
SHG FROG cannot tell the sign of the chirp. `pcgpa()` retrieves E(t) with the principal components
generalized projections algorithm of Kane: the signal field is written
as an outer product of E with itself, the measured magnitudes are imposed
in the Fourier domain, and the outer product is projected back onto a
rank-one matrix with the power method. `frog_error()` is the rms
difference G between the measured and the retrieved trace.

SPIDER
------
Two replicas of the pulse, delayed by tau, are upconverted with two
different quasi-monochromatic slices of a strongly chirped copy, so that
they are sheared in frequency by Omega. Their interference spectrum
S(w) = abs(E(w))**2 + abs(E(w - Omega))**2 + 2 abs(E(w) E(w - Omega))
cos(phi(w) - phi(w - Omega) + w tau) (`spider_interferogram()`) contains
the phase difference, which the Fourier filter method of Takeda extracts;
concatenating the differences gives phi(w) (`spider_reconstruct()`).

Units: times in fs, angular frequencies in rad/fs, GDD in fs**2 and TOD
in fs**3.

References
----------
R. Trebino, "Frequency-Resolved Optical Gating: The Measurement of
Ultrashort Laser Pulses", Kluwer (2000), chapters 2 to 8.

J.-C. Diels and W. Rudolph, "Ultrashort Laser Pulse Phenomena", 2nd ed.,
Academic Press (2006), chapter 9.

D. J. Kane, "Recent progress toward real-time measurement of ultrashort
laser pulses", IEEE J. Quantum Electron. 35, 421 (1999).

C. Iaconis and I. A. Walmsley, "Spectral phase interferometry for direct
electric-field reconstruction of ultrashort optical pulses", Opt. Lett.
23, 792 (1998).

M. Takeda, H. Ina and S. Kobayashi, "Fourier-transform method of
fringe-pattern analysis for computer-based topography and
interferometry", J. Opt. Soc. Am. 72, 156 (1982).
"""

import numpy as np
from . import fft as _fft

__all__ = ["TIME_BANDWIDTH", "DECONVOLUTION", "time_grid", "frequencies", "spectrum", "from_spectrum",
           "gaussian_pulse", "sech2_pulse", "add_spectral_phase", "intensity_fwhm", "spectral_fwhm",
           "intensity_autocorrelation", "interferometric_autocorrelation", "shg_frog_trace", "pcgpa",
           "frog_error", "align_pulse", "spider_interferogram", "spider_reconstruct"]

TIME_BANDWIDTH = {"gaussian": 2*np.log(2)/np.pi, "sech2": 0.3148}
"""Time-bandwidth products dt dnu (intensity FWHMs) at the Fourier limit."""

DECONVOLUTION = {"gaussian": np.sqrt(2), "sech2": 1.5427}
"""FWHM of the intensity autocorrelation over the FWHM of the pulse."""


def time_grid(n, dt):
    """Time axis of n points spaced by dt, with t = 0 at index n//2."""

    return (np.arange(n) - n//2)*dt


def frequencies(t):
    """Angular frequency offsets w = omega - omega_0 (rad/fs) matching the
    time grid t, in ascending order with w = 0 at index n//2."""

    n, dt = len(t), t[1] - t[0]
    return 2*np.pi*(np.arange(n) - n//2)/(n*dt)


def spectrum(E):
    """Spectral envelope E(w) on `frequencies()`, for the convention
    E(t) = int E(w) exp(-i w t) dw/(2 pi) (up to a constant)."""

    return np.fft.fftshift(_fft.ifft(np.fft.ifftshift(E)))*len(E)


def from_spectrum(Ew):
    """Inverse of `spectrum()`."""

    return np.fft.fftshift(_fft.fft(np.fft.ifftshift(Ew)))/len(Ew)


def add_spectral_phase(E, t, gdd=0.0, tod=0.0, fod=0.0):
    """Add the spectral phase gdd w**2/2 + tod w**3/6 + fod w**4/24."""

    w = frequencies(t)
    return from_spectrum(spectrum(E)*np.exp(1j*(gdd*w**2/2 + tod*w**3/6 + fod*w**4/24)))


def gaussian_pulse(t, tau_fwhm, gdd=0.0, tod=0.0, delay=0.0):
    """Gaussian pulse exp(-2 ln 2 (t - delay)**2/tau**2) with an added
    spectral phase."""

    E = np.exp(-2*np.log(2)*((t - delay)/tau_fwhm)**2).astype(complex)
    return add_spectral_phase(E, t, gdd, tod) if (gdd or tod) else E


def sech2_pulse(t, tau_fwhm, gdd=0.0, tod=0.0, delay=0.0):
    """Pulse with the intensity sech**2(1.7627 (t - delay)/tau) and an added
    spectral phase."""

    E = (1/np.cosh(2*np.arccosh(np.sqrt(2))*(t - delay)/tau_fwhm)).astype(complex)
    return add_spectral_phase(E, t, gdd, tod) if (gdd or tod) else E


def _fwhm(x, y):
    y = np.asarray(y, dtype=float)
    h = y.max()/2
    above = np.flatnonzero(y >= h)
    i0, i1 = above[0], above[-1]

    def cross(i, j):
        return x[i] + (h - y[i])*(x[j] - x[i])/(y[j] - y[i])

    left = cross(i0 - 1, i0) if i0 > 0 else x[0]
    right = cross(i1, i1 + 1) if i1 < len(y) - 1 else x[-1]
    return right - left


def intensity_fwhm(E, t):
    """FWHM of abs(E(t))**2 (fs)."""

    return _fwhm(t, np.abs(E)**2)


def spectral_fwhm(E, t):
    """FWHM of the power spectrum in angular frequency (rad/fs); divide by
    2 pi for the bandwidth in PHz."""

    return _fwhm(frequencies(t), np.abs(spectrum(E))**2)


def intensity_autocorrelation(E, t):
    """Background-free intensity autocorrelation A(tau) = int I(t) I(t - tau) dt
    on the delays tau = t, normalized to 1 at its peak."""

    I = np.abs(E)**2
    A = np.real(np.fft.fftshift(_fft.ifft(np.abs(_fft.fft(np.fft.ifftshift(I)))**2)))
    A = np.clip(A, 0, None)
    return A/A.max()


def interferometric_autocorrelation(E, t, omega0, taus=None):
    """Interferometric (fringe-resolved) second harmonic autocorrelation,
    int abs((F(t) + F(t - tau))**2)**2 dt with F(t) = E(t) exp(-i omega0 t),
    normalized to 1 at large delays (peak 8).

    Parameters
    ----------
    E : array
        Envelope on t.
    t : array
    omega0 : number
        Carrier angular frequency (rad/fs).
    taus : array, optional
        Delays (default t); sampled finely enough for the fringes
        (period 2 pi/omega0).

    Returns
    -------
    taus, G2 : arrays
    """

    taus = t if taus is None else np.asarray(taus, dtype=float)
    F = E*np.exp(-1j*omega0*t)
    out = np.empty(taus.size)
    for k, tau in enumerate(taus):
        Ed = np.interp(t - tau, t, E.real, left=0, right=0) + 1j*np.interp(t - tau, t, E.imag, left=0, right=0)
        Fd = Ed*np.exp(-1j*omega0*(t - tau))
        out[k] = np.sum(np.abs((F + Fd)**2)**2)
    bg = 2*np.sum(np.abs(E)**4)
    return taus, out/bg


def shg_frog_trace(E, t):
    """SHG FROG trace I(w, tau) = abs(int E(t) E(t - tau) exp(i w t) dt)**2 on
    the frequency axis `frequencies(t)` (rows) and the delays tau = t
    (columns), normalized to a maximum of 1.

    The signal frequencies w are offsets from 2 omega_0.
    """

    return np.abs(_frog_field(E, E))**2/np.max(np.abs(_frog_field(E, E))**2)


def _frog_field(E, G):
    """E_sig(w, tau) for the gate G (G = E for SHG) on the FFT grids, by
    shifting the gate with integer samples (tau = t)."""

    n = len(E)
    k = np.arange(n) - n//2                       # delay in samples
    idx = (np.arange(n)[:, None] - k[None, :])    # t_i - tau_k
    valid = (idx >= 0) & (idx < n)
    gate = np.where(valid, G[np.clip(idx, 0, n - 1)], 0)
    sig = E[:, None]*gate                         # E(t_i) G(t_i - tau_k), shape (t, tau)
    return np.fft.fftshift(_fft.ifft(np.fft.ifftshift(sig, axes=0), axis=0), axes=0)*n


def _outer_from_signal(sig_t):
    """Map E_sig(t_i, tau_k) back to the outer product matrix O[i, j] ~ E_i G_j
    with j = i - tau_k (the inverse of the shift in `_frog_field()`)."""

    n = sig_t.shape[0]
    k = np.arange(n) - n//2
    O = np.zeros((n, n), dtype=complex)
    i = np.repeat(np.arange(n)[:, None], n, axis=1)
    j = i - k[None, :]
    valid = (j >= 0) & (j < n)
    O[i[valid], j[valid]] = sig_t[valid]
    return O


def frog_error(measured, retrieved):
    """FROG error G = sqrt(mean((I_meas - mu I_ret)**2)) with the best scale
    mu, both traces normalized to a maximum of 1."""

    a = measured/np.max(measured)
    b = retrieved/np.max(retrieved)
    mu = np.sum(a*b)/np.sum(b*b)
    return float(np.sqrt(np.mean((a - mu*b)**2)))


def pcgpa(trace, t, iterations=300, initial=None, rng=None, tol=1e-8):
    """Retrieve a pulse from an SHG FROG trace with the principal components
    generalized projections algorithm.

    Parameters
    ----------
    trace : (n, n) array
        Measured trace on the grids of `shg_frog_trace()` (rows:
        frequencies, columns: delays).
    t : array
        Time axis (n points).
    iterations : int, optional
        Maximum number of iterations.
    initial : array, optional
        Initial guess (default: a Gaussian with random phase noise).
    rng : seed or Generator, optional
    tol : number, optional
        Stop when the FROG error has changed by less than this per iteration
        over the last 20 iterations.

    Returns
    -------
    E : array
        Retrieved envelope with the lowest FROG error, normalized to a peak
        amplitude of 1.
    errors : array
        FROG error per iteration.
    """

    rng = np.random.default_rng(rng)
    n = len(t)
    amp = np.sqrt(np.clip(trace, 0, None)/np.max(trace))
    if initial is None:
        width = (t[-1] - t[0])/10
        E = np.exp(-(t/width)**2)*np.exp(1j*0.5*rng.standard_normal(n))
    else:
        E = np.asarray(initial, dtype=complex).copy()
    errors, best, best_err = [], E, np.inf
    for it in range(iterations):
        sig_w = _frog_field(E, E)
        err = frog_error(amp**2, np.abs(sig_w)**2)
        errors.append(err)
        if err < best_err:
            best, best_err = E, err
        if it >= 20 and abs(errors[-21] - err) < 20*tol:
            break
        sig_w = amp*np.exp(1j*np.angle(sig_w))
        sig_t = np.fft.fftshift(_fft.fft(np.fft.ifftshift(sig_w, axes=0), axis=0), axes=0)/n
        O = _outer_from_signal(sig_t)
        # power method for the dominant singular vectors; SHG: gate = pulse
        E1 = O @ (O.conj().T @ E)
        G1 = O.conj().T @ (O @ E)
        E = E1/np.linalg.norm(E1) + np.conj(G1)/np.linalg.norm(G1)
        E = E/np.max(np.abs(E))
    return best, np.array(errors)


def align_pulse(E, reference, t):
    """Remove the trivial ambiguities of SHG FROG for a comparison: choose
    between E and its time reverse conj(E(-t)), shift it in time for the
    best overlap with the reference (to a fraction of a sample), scale it to
    the reference's peak and set the constant phase.

    Returns
    -------
    array
    """

    n = len(t)
    dt = t[1] - t[0]
    w = frequencies(t)
    Rw = spectrum(reference)
    best, score = None, -1.0
    rev = np.conj(E[::-1]) if n % 2 else np.conj(np.roll(E[::-1], 1))
    for cand in (E, rev):
        Cw = spectrum(cand)
        # overlap as a function of the shift s: sum conj(R(t)) C(t - s)
        shifts = np.linspace(-n//2, n//2, 4*n + 1)*dt
        ov = np.abs(np.exp(1j*np.outer(shifts, w)) @ (np.conj(Rw)*Cw))
        s = shifts[np.argmax(ov)]
        c = from_spectrum(Cw*np.exp(1j*w*s))
        c = c*np.max(np.abs(reference))/np.max(np.abs(c))
        o = np.abs(np.vdot(reference, c))
        if o > score:
            best, score = c*np.exp(1j*np.angle(np.vdot(c, reference))), o
    return best


def spider_interferogram(Ew, w, delay, shear):
    """SPIDER interferogram of two frequency-sheared, delayed replicas.

    Parameters
    ----------
    Ew : array
        Spectral envelope on w.
    w : array
        Uniform angular frequency axis (rad/fs).
    delay : number
        tau between the replicas (fs).
    shear : number
        Omega (rad/fs).

    Returns
    -------
    S : array
        abs(E(w) + E(w - Omega) exp(i w tau))**2.
    """

    Es = np.interp(w - shear, w, Ew.real, left=0, right=0) + 1j*np.interp(w - shear, w, Ew.imag, left=0, right=0)
    return np.abs(Ew + Es*np.exp(1j*w*delay))**2


def spider_reconstruct(S, w, delay, shear, calibration=None):
    """Spectral phase from a SPIDER interferogram (Takeda's Fourier filter
    and concatenation of the phase differences).

    Parameters
    ----------
    S : array
        Interferogram on the uniform axis w.
    w : array
    delay, shear : numbers
        tau (fs) and Omega (rad/fs).
    calibration : array, optional
        Phase w tau of the delay, normally measured from the interferogram
        of the unsheared replicas (default: the exact w delay).

    Returns
    -------
    phi : array
        Spectral phase phi(w), up to a constant and a linear term, at the
        frequencies w - Omega/2 (the midpoints of the sheared pairs),
        interpolated back onto w.
    dphi : array
        Phase difference phi(w) - phi(w - Omega).
    """

    n = len(w)
    dw = w[1] - w[0]
    tt = np.fft.fftfreq(n, dw/(2*np.pi))         # conjugate time axis
    F = _fft.fft(S)
    # the cross term E(w) conj(E(w - Omega)) exp(-i w tau) sits at the time
    # -tau in numpy's FFT convention
    window = np.abs(tt + delay) < delay/2
    side = _fft.ifft(np.where(window, F, 0))
    dphi = np.unwrap(np.angle(side)) + (w*delay if calibration is None else calibration)
    # concatenate: phi(w) - phi(w - Omega) ~ Omega dphi/dw at w - Omega/2
    phi = np.concatenate(([0.0], np.cumsum(dphi[1:] + dphi[:-1])/2))*dw/shear     # trapezoid rule
    phi = np.interp(w, w - shear/2, phi)
    return phi, dphi
