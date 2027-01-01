"""Quantum states of a single mode of light and photon correlations: number,
coherent, thermal and squeezed states in a truncated Fock basis, their
photon statistics, quadratures and Wigner functions, the intensity
correlation g2(tau) measured in a Hanbury Brown and Twiss experiment, and
squeezed light with losses.

States and operators
--------------------
A state is a vector psi (pure) or a density matrix rho in the Fock basis
``|0>, ..., |N - 1>``; N must be large enough that the populations at the top
are negligible (`truncation_error()`). `annihilation()` is the matrix of a,
with ``a|n> = sqrt(n)|n - 1>``; `displacement()` and `squeeze()` are
D(alpha) = exp(alpha a+ - alpha* a) and S(xi) = exp((xi* a**2 -
xi a+**2)/2) with xi = r exp(i phi). `coherent()` is ``D(alpha)|0>``, with a
Poisson photon number; `squeezed_vacuum()` is ``S(r)|0>``, with only even
photon numbers; `thermal()` the Bose-Einstein mixture.

The quadratures are X_theta = (a exp(-i theta) + a+ exp(i theta))/sqrt(2)
(hbar = 1), so that X_0 = x and X_(pi/2) = p and the vacuum has the
variance 1/2. `quadrature_variance()` returns the variance in units of the
vacuum (shot) noise: 1 for coherent states, exp(-2r) and exp(2r) for the
squeezed and the anti-squeezed quadrature of ``S(r)|0>``.
`quadrature_distribution()` is the histogram a balanced homodyne detector
records at the phase theta, ``<x|rho|x>`` rotated by theta, and
`homodyne_samples()` draws from it. `wigner()` is the Wigner function
W(x, p), normalized to 1, from the Laguerre recurrence of the Fock matrix
elements.

Photon correlations
-------------------
The normalized intensity correlation g2(tau) = <I(t) I(t + tau)>/<I>**2
(for photons <a+ a+(tau) a(tau) a>/<a+ a>**2) is 1 for coherent light at
all delays. For chaotic light the Siegert relation gives
g2(tau) = 1 + abs(g1(tau))**2, 2 at tau = 0 (bunching,
`g2_chaotic()`). For a single emitter g2(0) = 0: after one photon the
emitter must be excited again before it can emit the next (antibunching).
With incoherent pumping at the rate R and the decay rate Gamma,
g2(tau) = 1 - exp(-(R + Gamma) abs(tau)) (`g2_single_emitter()`); a
two-level atom driven resonantly with the Rabi frequency Omega shows the
Rabi oscillation (`g2_resonance_fluorescence()`). For a state in one
mode g2(0) = <n(n - 1)>/<n>**2 (`g2_zero()`): 1 - 1/n for n photons. An
uncorrelated background with the fraction 1 - rho of the counts lifts the
dip, g2 = 1 + rho**2 (g2_signal - 1) (`g2_with_background()`).

`hbt_coincidences()` simulates the measurement: photons of a single emitter
(or of a Poisson source) are split at a 50:50 beam splitter onto two
detectors with efficiency, timing jitter, dark counts and a dead time, and
the histogram of the delays between the clicks of the two detectors is
normalized by the coincidences expected for uncorrelated clicks.

Squeezed light
--------------
Loss mixes vacuum into the beam: a quadrature variance V becomes
eta V + 1 - eta (`lossy_variance()`), so that the measured squeezing can
never exceed -10 log10(1 - eta) dB. An optical parametric oscillator below
threshold squeezes the output in a band set by its cavity decay rate
gamma: V(Omega) = 1 -+ eta 4x/((1 +- x)**2 + (Omega/gamma)**2) for the
squeezed and the anti-squeezed quadrature with the pump parameter
x = sqrt(P/P_threshold) (`opo_spectrum()`).

Conventions: hbar = 1; times and rates in any consistent unit.

References
----------
R. Loudon, "The Quantum Theory of Light", 3rd ed., Oxford University
Press (2000), chapters 3, 5 and 6.

C. C. Gerry and P. L. Knight, "Introductory Quantum Optics", Cambridge
University Press (2005), chapters 2, 3, 5 and 7.

M. Fox, "Quantum Optics: An Introduction", Oxford University Press
(2006), chapters 6 and 7.

H. J. Kimble, M. Dagenais and L. Mandel, "Photon antibunching in resonance
fluorescence", Phys. Rev. Lett. 39, 691 (1977).

A. I. Lvovsky, "Squeezed light", in "Photonics, Volume 1", Wiley (2015);
arXiv:1401.4118.

U. Leonhardt, "Measuring the Quantum State of Light", Cambridge University
Press (1997), chapter 5 (Wigner functions in the Fock basis).
"""

from math import lgamma

import numpy as np
from scipy.linalg import expm
from scipy.special import eval_hermite, gammaln
from .utils import keyword_options

__all__ = ["annihilation", "number_operator", "fock", "coherent", "thermal", "squeezed_vacuum",
           "displacement", "squeeze", "displaced_squeezed", "density", "expect", "photon_distribution",
           "truncation_error", "g2_zero", "mean_photons", "quadrature_variance", "quadrature_distribution",
           "homodyne_samples", "wigner", "g2_chaotic", "g2_single_emitter", "g2_resonance_fluorescence",
           "g2_with_background", "hbt_coincidences", "lossy_variance", "to_db", "opo_spectrum"]


# states and operators

def annihilation(N):
    """Annihilation operator a on the Fock states 0 ... N - 1."""

    return np.diag(np.sqrt(np.arange(1, N, dtype=float)), 1).astype(complex)


def number_operator(N):
    """Photon number operator a+ a."""

    return np.diag(np.arange(N, dtype=float)).astype(complex)


def fock(n, N):
    """Number state ``|n>`` as a vector of length N."""

    psi = np.zeros(N, dtype=complex)
    psi[n] = 1.0
    return psi


def coherent(alpha, N):
    """Coherent state ``|alpha>``: amplitudes exp(-abs(alpha)**2/2) alpha**n/sqrt(n!)."""

    n = np.arange(N)
    alpha = complex(alpha)
    if alpha == 0:
        return fock(0, N)
    logc = n*np.log(abs(alpha)) - 0.5*gammaln(n + 1) - abs(alpha)**2/2
    return np.exp(logc)*np.exp(1j*n*np.angle(alpha))


def thermal(mean, N):
    """Density matrix of thermal light with the mean photon number `mean`,
    p(n) = mean**n/(1 + mean)**(n + 1)."""

    n = np.arange(N)
    p = mean**n/(1 + mean)**(n + 1) if mean > 0 else (n == 0).astype(float)
    return np.diag(p).astype(complex)


def squeezed_vacuum(r, N, phi=0.0):
    """Squeezed vacuum ``S(r exp(i phi))|0>``: only even photon numbers, with
    amplitudes (-exp(i phi) tanh r)**m sqrt((2m)!)/(2**m m! sqrt(cosh r))
    at n = 2m. For phi = 0 the x quadrature is squeezed."""

    psi = np.zeros(N, dtype=complex)
    m = np.arange((N + 1)//2)
    t = np.tanh(r)
    with np.errstate(divide="ignore"):
        logc = 0.5*gammaln(2*m + 1) - m*np.log(2) - gammaln(m + 1) - 0.5*np.log(np.cosh(r)) + m*np.log(abs(t))
    c = np.exp(logc)*(-np.exp(1j*phi)*np.sign(t))**m if t != 0 else (m == 0).astype(complex)
    psi[2*m] = c
    return psi


def displacement(alpha, N):
    """Displacement operator D(alpha) = exp(alpha a+ - alpha* a), truncated.
    Accurate on states well inside the truncation."""

    a = annihilation(N)
    return expm(alpha*a.conj().T - np.conj(alpha)*a)


def squeeze(r, N, phi=0.0):
    """Squeeze operator S(xi) = exp((xi* a**2 - xi a+**2)/2), xi = r exp(i phi)."""

    a = annihilation(N)
    xi = r*np.exp(1j*phi)
    return expm(0.5*(np.conj(xi)*a @ a - xi*a.conj().T @ a.conj().T))


def displaced_squeezed(alpha, r, N, phi=0.0, pad=40):
    """Displaced squeezed state ``D(alpha) S(r exp(i phi))|0>``, computed in a
    basis larger by `pad` and cut to N."""

    M = N + pad
    psi = displacement(alpha, M) @ squeezed_vacuum(r, M, phi)
    return psi[:N]


def density(state):
    """Density matrix of a state vector (a density matrix is returned as it is)."""

    s = np.asarray(state)
    return np.outer(s, s.conj()) if s.ndim == 1 else s


def expect(op, state):
    """Expectation value <op> in a state vector or density matrix."""

    s = np.asarray(state)
    if s.ndim == 1:
        return np.vdot(s, op @ s)
    return np.trace(op @ s)


def photon_distribution(state):
    """Photon number distribution ``p(n) = <n|rho|n>``."""

    s = np.asarray(state)
    return np.abs(s)**2 if s.ndim == 1 else np.real(np.diag(s))


def truncation_error(state, top=2):
    """Population of the `top` highest Fock states: a check that the basis is
    large enough."""

    return float(np.sum(photon_distribution(state)[-top:]))


def mean_photons(state):
    """Mean photon number <a+ a>."""

    p = photon_distribution(state)
    return float(np.sum(np.arange(len(p))*p))


def g2_zero(state):
    """g2(0) = <a+ a+ a a>/<a+ a>**2 = <n(n - 1)>/<n>**2 of a single-mode state."""

    p = photon_distribution(state)
    n = np.arange(len(p))
    m = np.sum(n*p)
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.sum(n*(n - 1)*p)/m**2)


def quadrature_variance(state, theta=0.0):
    """Variance of X_theta = (a exp(-i theta) + a+ exp(i theta))/sqrt(2) in
    units of the vacuum noise (vacuum: 1).

    Parameters
    ----------
    state : array
        Vector or density matrix.
    theta : number or array
        Homodyne phase.

    Returns
    -------
    number or array
    """

    a = annihilation(len(state))
    th = np.atleast_1d(np.asarray(theta, dtype=float))
    out = []
    for t in th:
        X = (a*np.exp(-1j*t) + a.conj().T*np.exp(1j*t))/np.sqrt(2)
        m = expect(X, state).real
        out.append((expect(X @ X, state).real - m**2)/0.5)
    out = np.array(out)
    return out[0] if np.ndim(theta) == 0 else out


def _fock_wavefunctions(N, x):
    """``<x|n>`` for n < N, the Hermite functions with x = (a + a+)/sqrt(2)."""

    x = np.asarray(x, dtype=float)
    out = np.empty((N, x.size))
    for n in range(N):
        lognorm = -0.25*np.log(np.pi) - 0.5*(n*np.log(2) + lgamma(n + 1))
        out[n] = np.exp(lognorm - x**2/2)*eval_hermite(n, x)
    return out


def quadrature_distribution(state, x, theta=0.0):
    """Probability density of the quadrature X_theta, what a balanced
    homodyne detector at the local oscillator phase theta records:
    ``<x|U(theta) rho U(theta)+|x>`` with U(theta) = exp(-i theta a+ a).

    Parameters
    ----------
    state : array
        Vector or density matrix (N < about 150 for the Hermite functions).
    x : array
    theta : number, optional

    Returns
    -------
    array
    """

    rho = density(state)
    N = rho.shape[0]
    n = np.arange(N)
    ph = np.exp(-1j*theta*n)
    rho = (ph[:, None]*rho)*ph.conj()[None, :]     # U rho U+, since U+ x U = X_theta
    psi = _fock_wavefunctions(N, x)
    return np.real(np.einsum("mx,mn,nx->x", psi, rho, psi))


def homodyne_samples(state, theta, size, x_max=8.0, points=4001, rng=None):
    """Random quadrature values X_theta drawn from
    `quadrature_distribution()` (inverse transform sampling on a grid).

    Parameters
    ----------
    state : array
    theta : number
    size : int
    x_max : number, optional
        Half width of the grid.
    points : int, optional
    rng : seed or Generator, optional

    Returns
    -------
    array
    """

    rng = np.random.default_rng(rng)
    x = np.linspace(-x_max, x_max, points)
    P = np.clip(quadrature_distribution(state, x, theta), 0, None)
    cdf = np.cumsum(P)
    cdf /= cdf[-1]
    return np.interp(rng.random(size), cdf, x)


def wigner(state, x, p):
    """Wigner function W(x, p) of a state in the Fock basis, normalized so
    that its integral over x and p is 1 (the vacuum is exp(-x**2 - p**2)/pi).

    Parameters
    ----------
    state : array
        Vector or density matrix.
    x, p : arrays
        Grid axes.

    Returns
    -------
    W : array, shape (len(p), len(x))
    """

    rho = density(state)
    N = rho.shape[0]
    X, P = np.meshgrid(np.asarray(x, dtype=float), np.asarray(p, dtype=float))
    A2 = np.sqrt(2)*(X + 1j*P)                     # 2 alpha, alpha = (x + i p)/sqrt(2)
    # recurrence for the Wigner functions W_mn of |m><n| (Leonhardt, chapter 5)
    Wl = [np.exp(-np.abs(A2)**2/2)/np.pi*(1 + 0j)]
    W = np.real(rho[0, 0])*np.real(Wl[0])
    for n in range(1, N):
        Wl.append(A2*Wl[n - 1]/np.sqrt(n))
        W = W + 2*np.real(rho[0, n]*Wl[n])
    for m in range(1, N):
        temp = Wl[m].copy()
        Wl[m] = (np.conj(A2)*temp - np.sqrt(m)*Wl[m - 1])/np.sqrt(m)
        W = W + np.real(rho[m, m]*Wl[m])
        for n in range(m + 1, N):
            temp2 = (A2*Wl[n - 1] - np.sqrt(m)*temp)/np.sqrt(n)
            temp = Wl[n].copy()
            Wl[n] = temp2
            W = W + 2*np.real(rho[m, n]*Wl[n])
    return W


# photon correlations

def g2_chaotic(tau, coherence_time, spectrum="lorentzian"):
    """g2(tau) = 1 + abs(g1(tau))**2 of chaotic light (Siegert relation).

    Parameters
    ----------
    tau : number or array
    coherence_time : number
        tau_c = int abs(g1)**2 dtau.
    spectrum : {"lorentzian", "gaussian"}, optional
        Lorentzian: abs(g1) = exp(-abs(tau)/tau_c); Gaussian:
        abs(g1) = exp(-pi tau**2/(2 tau_c**2)).

    Returns
    -------
    number or array
    """

    t = np.asarray(tau, dtype=float)/coherence_time
    if spectrum == "lorentzian":
        return 1 + np.exp(-2*np.abs(t))
    if spectrum == "gaussian":
        return 1 + np.exp(-np.pi*t**2)
    raise ValueError("spectrum must be 'lorentzian' or 'gaussian'")


def g2_single_emitter(tau, decay_rate, pump_rate=0.0):
    """g2(tau) = 1 - exp(-(Gamma + R) abs(tau)) of an incoherently pumped
    two-level emitter (decay rate Gamma, pump rate R)."""

    return 1 - np.exp(-(decay_rate + pump_rate)*np.abs(np.asarray(tau, dtype=float)))


def g2_resonance_fluorescence(tau, decay_rate, rabi):
    """g2(tau) of the fluorescence of a two-level atom driven on resonance
    with the Rabi frequency Omega (decay rate Gamma, no dephasing):
    1 - exp(-3 Gamma abs(tau)/4) (cos(mu tau) + 3 Gamma/(4 mu) sin(mu abs(tau))),
    mu = sqrt(Omega**2 - Gamma**2/16) (Kimble, Dagenais and Mandel 1977)."""

    t = np.abs(np.asarray(tau, dtype=float))
    G = decay_rate
    mu = np.sqrt(complex(rabi**2 - G**2/16))
    if abs(mu) < 1e-12*G:
        return 1 - np.exp(-3*G*t/4)*(1 + 3*G*t/4)
    return np.real(1 - np.exp(-3*G*t/4)*(np.cos(mu*t) + 3*G/(4*mu)*np.sin(mu*t)))


def g2_with_background(g2_signal, signal_fraction):
    """g2 of a signal mixed with uncorrelated (Poissonian) background counts:
    1 + rho**2 (g2_signal - 1), rho = S/(S + B)."""

    return 1 + signal_fraction**2*(np.asarray(g2_signal) - 1)


@keyword_options
def hbt_coincidences(duration, rate, decay_rate=None, efficiency=1.0, dark_rate=0.0, *, jitter=0.0,
                     dead_time=0.0, window=None, bins=101, rng=None):
    """Monte Carlo of a Hanbury Brown and Twiss measurement.

    The source emits photons with the mean rate `rate`: a Poisson process
    if `decay_rate` is None, otherwise a single two-level emitter pumped
    incoherently, whose photons are separated by an exponential pump time
    (rate R) plus an exponential decay time (rate Gamma) and whose rate is
    R Gamma/(R + Gamma) = `rate`. Each photon goes to detector A or B with
    probability 1/2 and is detected with `efficiency`; both detectors add
    Poisson dark counts, Gaussian timing jitter (rms) and a dead time.

    Parameters
    ----------
    duration : number
        Measurement time.
    rate : number
        Mean photon rate of the source.
    decay_rate : number, optional
        Gamma of the emitter (must exceed `rate`).
    efficiency, dark_rate, jitter, dead_time : numbers, optional
    window : number, optional
        Half range of the delay histogram (default 5/Gamma, or 5/rate).
    bins : int, optional
    rng : seed or Generator, optional

    Returns
    -------
    tau : array
        Bin centres (delay t_B - t_A).
    counts : array
        Coincidences per bin.
    g2 : array
        Counts normalized by r_A r_B T dtau, the coincidences of
        independent detectors.
    """

    rng = np.random.default_rng(rng)
    if decay_rate is None:
        n = rng.poisson(rate*duration)
        t = np.sort(rng.uniform(0, duration, n))
    else:
        if decay_rate <= rate:
            raise ValueError("decay_rate must exceed rate")
        R = rate*decay_rate/(decay_rate - rate)          # pump rate for the given photon rate
        n = int(rate*duration*1.1) + 100
        dt = rng.exponential(1/R, n) + rng.exponential(1/decay_rate, n)
        t = np.cumsum(dt)
        t = t[t < duration]
    det = rng.random(t.size) < efficiency
    side = rng.random(t.size) < 0.5
    out = []
    for s in (side, ~side):
        ts = t[det & s]
        dark = rng.uniform(0, duration, rng.poisson(dark_rate*duration))
        ts = np.sort(np.concatenate([ts, dark]))
        if jitter > 0:
            ts = np.sort(ts + rng.normal(0, jitter, ts.size))
        if dead_time > 0 and ts.size:
            keep = [0]
            for i in range(1, ts.size):
                if ts[i] - ts[keep[-1]] >= dead_time:
                    keep.append(i)
            ts = ts[keep]
        out.append(ts)
    tA, tB = out
    if window is None:
        window = 5/(decay_rate if decay_rate is not None else rate)
    edges = np.linspace(-window, window, bins + 1)
    lo = np.searchsorted(tB, tA - window)
    hi = np.searchsorted(tB, tA + window)
    k = hi - lo
    start = np.repeat(lo - np.cumsum(k) + k, k)
    d = tB[start + np.arange(k.sum())] - np.repeat(tA, k)
    counts = np.histogram(d, edges)[0]
    tau = 0.5*(edges[1:] + edges[:-1])
    norm = tA.size*tB.size/duration*(edges[1] - edges[0])
    return tau, counts, counts/norm


# squeezed light

def lossy_variance(variance, efficiency):
    """Quadrature variance (vacuum units) after a loss with transmission
    eta: eta V + 1 - eta."""

    return efficiency*np.asarray(variance) + 1 - efficiency


def to_db(variance):
    """Noise relative to the vacuum in dB, 10 log10(V) (negative: squeezed)."""

    return 10*np.log10(np.asarray(variance))


def opo_spectrum(frequency, cavity_decay_rate, pump_parameter, efficiency=1.0):
    """Squeezed and anti-squeezed noise spectra of an optical parametric
    oscillator below threshold (vacuum units).

    Parameters
    ----------
    frequency : number or array
        Sideband frequency Omega (same unit as the decay rate).
    cavity_decay_rate : number
        gamma, the half width of the cavity (field decay rate).
    pump_parameter : number
        x = sqrt(P/P_threshold), 0 <= x < 1.
    efficiency : number, optional
        Escape efficiency times detection efficiency.

    Returns
    -------
    V_minus, V_plus : arrays
        1 - eta 4x/((1 + x)**2 + (Omega/gamma)**2) and
        1 + eta 4x/((1 - x)**2 + (Omega/gamma)**2).
    """

    w = np.asarray(frequency, dtype=float)/cavity_decay_rate
    x = pump_parameter
    return (1 - efficiency*4*x/((1 + x)**2 + w**2), 1 + efficiency*4*x/((1 - x)**2 + w**2))
