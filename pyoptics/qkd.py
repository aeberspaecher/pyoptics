"""Quantum key distribution with photons: the BB84 protocol, its error rate
under attack, the secret key rate of real links with weak laser pulses
and decoy states, and the CHSH test of entanglement-based schemes.

BB84
----
Alice sends single photons, each in one of two bases (rectilinear H/V or
diagonal D/A) chosen at random, with a random bit value. Bob measures in a
random basis; after the transmission they announce the bases and keep the
bits where the bases agree (sifting, half of the detections). An
eavesdropper who measures and resends in a random basis (intercept and
resend) causes an error rate of 25 % on the photons she touches, so she
cannot learn the key without being noticed (`bb84()`, a Monte Carlo of the
protocol).

From the quantum bit error rate (QBER) Q, error correction and privacy
amplification distil a secret key of the fraction 1 - 2 h(Q) of the
sifted bits for ideal single photons (Shor and Preskill), with the binary
entropy h (`binary_entropy()`); it vanishes at Q = 11 %
(`secret_fraction()`).

Real links
----------
A fibre of length L and attenuation alpha (dB/km) transmits
eta_ch = 10**(-alpha L/10) (`channel_transmittance()`); with the detector
efficiency eta_d the overall transmittance is eta = eta_ch eta_d. A
pulse with n photons is detected with the yield
Y_n = Y_0 + 1 - (1 - eta)**n, where Y_0 is the dark count probability per
pulse, with the error rate e_n = (e_0 Y_0 + e_d (Y_n - Y_0))/Y_n,
e_0 = 1/2 for dark counts and e_d for the misalignment of the optics.
Weak laser pulses with the mean photon number mu are Poissonian; their
gain is Q_mu = Y_0 + 1 - exp(-eta mu), their error rate
E_mu = (e_0 Y_0 + e_d (1 - exp(-eta mu)))/Q_mu (`wcp_gain_error()`).

Pulses with two or more photons are open to the photon number splitting
attack: the eavesdropper keeps one photon and forwards the rest over a
lossless line. Only the single-photon detections can be trusted, and the
key rate per pulse is (Gottesman, Lo, Lütkenhaus and Preskill, GLLP)

    R = q [Q_1 (1 - h(e_1)) - f Q_mu h(E_mu)],

with the sifting factor q = 1/2, the error correction inefficiency f and
the gain Q_1 and error rate e_1 of the single-photon pulses
(`key_rate()`). Without decoy states the worst case assumes that all
multiphoton pulses arrived (`method="gllp"`), which forces mu ~ eta and
a key rate that falls as eta**2. Decoy states, pulses of other intensities
mixed in at random, let Alice and Bob measure Q_1 and e_1 (Hwang; Lo, Ma
and Chen): with infinitely many decoys (`method="decoy"`) the rate falls
only as eta; with one weak decoy nu and the vacuum the lower bound of Ma,
Qi, Zhao and Lo (`decoy_bounds()`, `method="vacuum+weak"`) comes close.

Entanglement
------------
A source of polarization-entangled pairs with the visibility V gives the
CHSH value S = 2 sqrt(2) V for the optimal analyser angles
(`chsh()`), and a QBER of (1 - V)/2 between matching bases. S > 2
violates the Bell inequality and certifies the entanglement (Ekert 1991).

References
----------
C. H. Bennett and G. Brassard, "Quantum cryptography: public key
distribution and coin tossing", Proc. IEEE International Conference on
Computers, Systems and Signal Processing, Bangalore, 175 (1984).

A. K. Ekert, "Quantum cryptography based on Bell's theorem", Phys. Rev.
Lett. 67, 661 (1991).

P. W. Shor and J. Preskill, "Simple proof of security of the BB84 quantum
key distribution protocol", Phys. Rev. Lett. 85, 441 (2000).

D. Gottesman, H.-K. Lo, N. Lütkenhaus and J. Preskill, "Security of
quantum key distribution with imperfect devices", Quantum Inf. Comput. 4,
325 (2004).

W.-Y. Hwang, "Quantum key distribution with high loss: toward global
secure communication", Phys. Rev. Lett. 91, 057901 (2003).

H.-K. Lo, X. Ma and K. Chen, "Decoy state quantum key distribution",
Phys. Rev. Lett. 94, 230504 (2005).

X. Ma, B. Qi, Y. Zhao and H.-K. Lo, "Practical decoy state for quantum key
distribution", Phys. Rev. A 72, 012326 (2005).

N. Gisin, G. Ribordy, W. Tittel and H. Zbinden, "Quantum cryptography",
Rev. Mod. Phys. 74, 145 (2002).

V. Scarani, H. Bechmann-Pasquinucci, N. J. Cerf, M. Dušek, N. Lütkenhaus
and M. Peev, "The security of practical quantum key distribution", Rev.
Mod. Phys. 81, 1301 (2009).
"""

import numpy as np
from scipy.optimize import minimize_scalar

__all__ = ["binary_entropy", "bb84", "secret_fraction", "channel_transmittance", "wcp_gain_error",
           "single_photon_gain_error", "decoy_bounds", "key_rate", "optimal_key_rate", "chsh"]


def binary_entropy(x):
    """h(x) = -x log2 x - (1 - x) log2(1 - x), with h(0) = h(1) = 0."""

    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -x*np.log2(x) - (1 - x)*np.log2(1 - x)
    return np.nan_to_num(h)


def bb84(n, error_rate=0.0, intercept=0.0, loss=0.0, rng=None):
    """Monte Carlo of the BB84 protocol with single photons.

    Parameters
    ----------
    n : int
        Photons sent.
    error_rate : number, optional
        Probability that the channel flips a bit (misalignment).
    intercept : number, optional
        Fraction of the photons that an eavesdropper measures in a random
        basis and resends.
    loss : number, optional
        Probability that a photon is lost.
    rng : seed or Generator, optional

    Returns
    -------
    dict
        alice_bits, alice_bases, bob_bits, bob_bases (arrays, -1 where
        nothing was detected), detected, sifted (boolean masks), qber
        (error rate of the sifted bits), eve_information (fraction of the
        sifted bits Eve knows).
    """

    rng = np.random.default_rng(rng)
    a_bits = rng.integers(0, 2, n)
    a_bases = rng.integers(0, 2, n)
    # Eve
    eve = rng.random(n) < intercept
    e_bases = rng.integers(0, 2, n)
    e_bits = np.where(e_bases == a_bases, a_bits, rng.integers(0, 2, n))
    bits = np.where(eve, e_bits, a_bits)
    bases = np.where(eve, e_bases, a_bases)
    # channel
    bits = bits ^ (rng.random(n) < error_rate)
    detected = rng.random(n) >= loss
    b_bases = rng.integers(0, 2, n)
    b_bits = np.where(b_bases == bases, bits, rng.integers(0, 2, n))
    b_bits = np.where(detected, b_bits, -1)
    b_bases = np.where(detected, b_bases, -1)
    sifted = detected & (b_bases == a_bases)
    qber = float(np.mean(b_bits[sifted] != a_bits[sifted])) if sifted.any() else np.nan
    eve_info = float(np.mean(eve[sifted] & (e_bases[sifted] == a_bases[sifted]))) if sifted.any() else np.nan
    return dict(alice_bits=a_bits, alice_bases=a_bases, bob_bits=b_bits, bob_bases=b_bases,
                detected=detected, sifted=sifted, qber=qber, eve_information=eve_info)


def secret_fraction(qber, ec_efficiency=1.0):
    """Secret fraction 1 - f h(Q) - h(Q) of the sifted bits for single
    photons (Shor-Preskill), clipped at 0."""

    return np.maximum(1 - (ec_efficiency + 1)*binary_entropy(qber), 0.0)


def channel_transmittance(distance_km, attenuation_db_km=0.2, extra_loss_db=0.0):
    """Transmittance 10**(-(alpha L + extra)/10) of a fibre link."""

    return 10**(-(attenuation_db_km*np.asarray(distance_km, dtype=float) + extra_loss_db)/10)


def wcp_gain_error(mu, eta, dark=1e-6, misalignment=0.01):
    """Gain Q_mu and error rate E_mu of weak coherent pulses.

    Parameters
    ----------
    mu : number or array
        Mean photon number per pulse.
    eta : number or array
        Overall transmittance (channel times Bob's detection efficiency).
    dark : number, optional
        Y_0, dark count (background) probability per pulse.
    misalignment : number, optional
        e_d.

    Returns
    -------
    Q, E : arrays
    """

    det = -np.expm1(-np.asarray(eta)*np.asarray(mu))
    Q = dark + det
    return Q, (0.5*dark + misalignment*det)/Q


def single_photon_gain_error(eta, dark=1e-6, misalignment=0.01):
    """Yield Y_1 = Y_0 + eta (to first order in Y_0) and error rate e_1 of
    single-photon pulses."""

    eta = np.asarray(eta, dtype=float)
    Y1 = dark + eta
    return Y1, (0.5*dark + misalignment*eta)/Y1


def decoy_bounds(mu, nu, Q_mu, Q_nu, E_nu, Y0):
    """Lower bound on Y_1 and upper bound on e_1 from a signal mu, one weak
    decoy nu < mu and the vacuum decoy (Ma, Qi, Zhao and Lo 2005, eqs. 34
    and 37).

    Returns
    -------
    Y1_lower, e1_upper : numbers or arrays
    """

    Y1 = mu/(mu*nu - nu**2)*(Q_nu*np.exp(nu) - Q_mu*np.exp(mu)*nu**2/mu**2 - (mu**2 - nu**2)/mu**2*Y0)
    Y1 = np.maximum(Y1, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        e1 = np.clip((E_nu*Q_nu*np.exp(nu) - 0.5*Y0)/(Y1*nu), 0.0, 0.5)
    return Y1, e1


def key_rate(mu, eta, dark=1e-6, misalignment=0.01, ec_efficiency=1.16, method="decoy", nu=0.1,
             sifting=0.5):
    """Secret key rate per pulse of BB84 with weak coherent pulses (or
    single photons).

    Parameters
    ----------
    mu : number or array
        Mean photon number of the signal pulses (ignored for
        "single-photon").
    eta : number or array
        Overall transmittance.
    dark, misalignment : numbers, optional
        Y_0 and e_d.
    ec_efficiency : number, optional
        f >= 1 of the error correction.
    method : {"decoy", "vacuum+weak", "gllp", "single-photon"}, optional
        decoy: Q_1 and e_1 known exactly (infinitely many decoys);
        vacuum+weak: bounds from the vacuum and one weak decoy nu;
        gllp: no decoys, all multiphoton pulses assumed to be detected;
        single-photon: an ideal single-photon source.
    nu : number, optional
        Weak decoy intensity for "vacuum+weak".
    sifting : number, optional
        q.

    Returns
    -------
    R : array, clipped at 0
    """

    mu = np.asarray(mu, dtype=float)
    eta = np.asarray(eta, dtype=float)
    f = ec_efficiency
    if method == "single-photon":
        Y1, e1 = single_photon_gain_error(eta, dark, misalignment)
        return np.maximum(sifting*Y1*(1 - f*binary_entropy(e1) - binary_entropy(e1)), 0.0)
    Q, E = wcp_gain_error(mu, eta, dark, misalignment)
    if method == "decoy":
        Y1, e1 = single_photon_gain_error(eta, dark, misalignment)
        Q1 = Y1*mu*np.exp(-mu)
    elif method == "vacuum+weak":
        Q_nu, E_nu = wcp_gain_error(nu, eta, dark, misalignment)
        Y1, e1 = decoy_bounds(mu, nu, Q, Q_nu, E_nu, dark)
        Q1 = Y1*mu*np.exp(-mu)
    elif method == "gllp":
        p_multi = 1 - (1 + mu)*np.exp(-mu)
        Q1 = np.maximum(Q - p_multi, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            e1 = np.clip(np.where(Q1 > 0, E*Q/Q1, 0.5), 0, 0.5)
    else:
        raise ValueError("method must be 'decoy', 'vacuum+weak', 'gllp' or 'single-photon'")
    return np.maximum(sifting*(Q1*(1 - binary_entropy(e1)) - f*Q*binary_entropy(E)), 0.0)


def optimal_key_rate(eta, mu_range=(1e-6, 1.5), **kwargs):
    """Key rate maximized over the signal intensity mu, for each
    transmittance.

    Returns
    -------
    R, mu_opt : arrays
    """

    eta = np.atleast_1d(np.asarray(eta, dtype=float))
    R, M = [], []
    for e in eta:
        grid = np.geomspace(*mu_range, 80)
        vals = key_rate(grid, e, **kwargs)
        k = int(np.argmax(vals))
        if vals[k] <= 0:
            R.append(0.0)
            M.append(np.nan)
            continue
        lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
        res = minimize_scalar(lambda m: -key_rate(m, e, **kwargs), bounds=(lo, hi), method="bounded")
        R.append(-res.fun)
        M.append(res.x)
    return np.array(R), np.array(M)


def chsh(visibility=1.0, angles=(0.0, np.pi/4, np.pi/8, 3*np.pi/8)):
    """CHSH value S = E(a, b) - E(a, b') + E(a', b) + E(a', b') for
    polarization-entangled pairs (Phi+) with the visibility V,
    E(x, y) = V cos(2(x - y)).

    Parameters
    ----------
    visibility : number or array
    angles : (a, a', b, b'), optional
        Analyser angles; the default gives S = 2 sqrt(2) V.

    Returns
    -------
    number or array
    """

    a, a2, b, b2 = angles
    V = np.asarray(visibility, dtype=float)

    def E(x, y):
        return V*np.cos(2*(x - y))

    return E(a, b) - E(a, b2) + E(a2, b) + E(a2, b2)
