"""Interference of several photons in linear optical networks: permanents,
partial distinguishability, spectral purity of heralded photons, NOON
states and boson sampling.

Photons in a network
--------------------
A lossless linear network of m modes (beam splitters, phase shifters, an
integrated multiport) is a unitary m x m matrix U that maps the creation
operators of the inputs to those of the outputs, a_j+ -> sum_k U_kj b_k+.
For single photons in the input modes s and photon numbers t at the
outputs, the amplitude is a permanent: with M the n x n matrix of the
elements U_kj (rows: output modes repeated t_k times, columns: input modes
repeated s_j times),

    P_indistinguishable = abs(perm M)**2/(prod s_j! prod t_k!),
    P_distinguishable   = perm(abs(M)**2)/prod t_k!

(`output_probability()`). The permanent is the determinant without the
signs; Ryser's formula takes 2**n n steps (`permanent()`), and no
efficient algorithm is known, which is the basis of boson sampling
(Aaronson and Arkhipov). `beam_splitter()`, `fourier_unitary()` (the
symmetric multiport, a "tritter" for m = 3) and `haar_unitary()` (a
random network) build networks; `embed()` places a smaller unitary into
more modes.

Partial distinguishability
--------------------------
Photons that differ in a hidden degree of freedom (arrival time,
spectrum, polarization) interfere only in part. With the internal states
phi_j of the input photons and their Gram matrix S_ij = <phi_i|phi_j>, the
probability of an output is (Tichy 2015, Shchesnovich 2015)

    P = sum over permutations sigma of prod_j S_(j, sigma(j))
        perm(M * conj(M)[:, sigma])/(prod_j perm(S_j) prod t_k!)

(`output_probability()` with `gram`), with S_j the block of S of the s_j
photons that share the input mode j; its permanent normalizes the input
state and goes from 1 (distinguishable photons) to s_j! (identical ones). For two photons on a 50:50 beam
splitter the coincidence probability is (1 - abs(S_12)**2)/2, the
Hong-Ou-Mandel dip. For three or more photons the probabilities also
depend on the collective phases of products such as S_12 S_23 S_31, not
only on the pairwise overlaps (Menssen et al. 2017).

Heralded photons
----------------
Spontaneous parametric down-conversion makes photon pairs with the joint
spectral amplitude f(w_s, w_i), the product of the pump envelope and the
phase matching function (`gaussian_jsa()`). Heralding one photon of a pair
leaves the other in a mixed state unless f factorizes; the Schmidt
decomposition f = sum sqrt(lambda_k) u_k(w_s) v_k(w_i) (`schmidt()`, from
the singular values) gives the purity sum lambda_k**2 = 1/K with the
Schmidt number K. Two heralded photons from independent sources interfere
with the Hong-Ou-Mandel visibility equal to their purity.

NOON states
-----------
Two photons that leave a Hong-Ou-Mandel beam splitter together are in the
NOON state ``(|2, 0> - |0, 2>)/sqrt(2)``. In a Mach-Zehnder interferometer it
picks up twice the phase of one photon, and the coincidences oscillate as
cos(2 phi) (`mach_zehnder()`): phase super-resolution.

References
----------
C. K. Hong, Z. Y. Ou and L. Mandel, "Measurement of subpicosecond time
intervals between two photons by interference", Phys. Rev. Lett. 59,
2044 (1987).

H. J. Ryser, "Combinatorial Mathematics", Mathematical Association of
America (1963), chapter 2.

S. Aaronson and A. Arkhipov, "The computational complexity of linear
optics", Theory of Computing 9, 143 (2013).

M. C. Tichy, "Sampling of partially distinguishable bosons and the
relation to the multidimensional permanent", Phys. Rev. A 91, 022316
(2015).

V. S. Shchesnovich, "Partial indistinguishability theory for multiphoton
experiments in multiport devices", Phys. Rev. A 91, 013844 (2015).

A. J. Menssen, A. E. Jones, B. J. Metcalf, M. C. Tichy, S. Barz, W. S.
Kolthammer and I. A. Walmsley, "Distinguishability and many-particle
interference", Phys. Rev. Lett. 118, 153603 (2017).

W. P. Grice, A. B. U'Ren and I. A. Walmsley, "Eliminating frequency and
space-time correlations in multiphoton states", Phys. Rev. A 64, 063815
(2001).

J. P. Dowling, "Quantum optical metrology - the lowdown on high-N00N
states", Contemporary Physics 49, 125 (2008).
"""

from itertools import permutations
from math import factorial

import numpy as np

__all__ = ["permanent", "beam_splitter", "phase_shift", "fourier_unitary", "haar_unitary", "embed",
           "mach_zehnder", "output_probability", "output_distribution", "hom_coincidence_probability",
           "gaussian_jsa", "schmidt", "bunching_probability"]


def permanent(M):
    """Permanent of a square matrix by Ryser's formula with Gray code order,
    2**n n operations.

    Parameters
    ----------
    M : (n, n) array

    Returns
    -------
    complex or float
    """

    M = np.asarray(M)
    n = M.shape[0]
    if n == 0:
        return 1.0
    if n == 1:
        return M[0, 0]
    total = 0.0
    row_sums = np.zeros(n, dtype=M.dtype if np.iscomplexobj(M) else float)
    sign = -1.0 if n % 2 else 1.0           # (-1)**(n - |S|) with |S| = 0 at the start
    gray_prev = 0
    for k in range(1, 2**n):
        gray = k ^ (k >> 1)
        changed = gray ^ gray_prev
        j = changed.bit_length() - 1
        if gray & changed:
            row_sums = row_sums + M[:, j]
        else:
            row_sums = row_sums - M[:, j]
        sign = -sign
        total = total + sign*np.prod(row_sums)
        gray_prev = gray
    return total


def beam_splitter(transmittance=0.5, phase=0.0):
    """2 x 2 unitary of a beam splitter, [[t, i r], [i r, t]] with t =
    sqrt(T), r = sqrt(1 - T), and an extra phase on input 2."""

    t, r = np.sqrt(transmittance), np.sqrt(1 - transmittance)
    return np.array([[t, 1j*r], [1j*r, t]]) @ np.diag([1.0, np.exp(1j*phase)])


def phase_shift(phi, m=2, mode=0):
    """Diagonal unitary with the phase phi on one mode."""

    d = np.ones(m, dtype=complex)
    d[mode] = np.exp(1j*phi)
    return np.diag(d)


def fourier_unitary(m):
    """Symmetric multiport, U_kj = exp(2 pi i j k/m)/sqrt(m) (a "tritter" for
    m = 3)."""

    k = np.arange(m)
    return np.exp(2j*np.pi*np.outer(k, k)/m)/np.sqrt(m)


def haar_unitary(m, rng=None):
    """Random m x m unitary distributed by the Haar measure (QR of a complex
    Gaussian matrix with the phases of R fixed)."""

    rng = np.random.default_rng(rng)
    Z = (rng.standard_normal((m, m)) + 1j*rng.standard_normal((m, m)))/np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    d = np.diag(R)
    return Q*(d/np.abs(d))


def embed(U, modes, m):
    """Place a k x k unitary acting on `modes` into an m x m identity."""

    out = np.eye(m, dtype=complex)
    idx = np.asarray(modes)
    out[np.ix_(idx, idx)] = U
    return out


def mach_zehnder(phi, transmittance=0.5):
    """Mach-Zehnder interferometer: beam splitter, the phase phi in arm 1,
    beam splitter."""

    B = beam_splitter(transmittance)
    return B @ phase_shift(phi, 2, 0) @ B


def _occupation_to_modes(occ):
    return np.repeat(np.arange(len(occ)), occ)


def output_probability(U, inputs, outputs, gram=None, distinguishable=False):
    """Probability of the output photon numbers `outputs` for the input photon
    numbers `inputs` in the network U.

    Parameters
    ----------
    U : (m, m) array
        Unitary, U[k, j] from input j to output k.
    inputs, outputs : sequences of int, length m
        Photon numbers per mode (same total).
    gram : (n, n) array, optional
        Overlaps S_ij = <phi_i|phi_j> of the internal states of the n input
        photons, in the order of the occupied input modes (each photon
        listed once). Identity: distinguishable, all ones: identical.
    distinguishable : bool, optional
        Shortcut for gram = identity.

    Returns
    -------
    float
    """

    inputs, outputs = np.asarray(inputs), np.asarray(outputs)
    n = int(inputs.sum())
    if outputs.sum() != n:
        return 0.0
    cols = _occupation_to_modes(inputs)
    rows = _occupation_to_modes(outputs)
    M = np.asarray(U)[np.ix_(rows, cols)]
    norm = np.prod([factorial(int(k)) for k in outputs])
    if gram is None and not distinguishable:
        return float(abs(permanent(M))**2/(norm*np.prod([factorial(int(k)) for k in inputs])))
    if distinguishable:
        return float(np.real(permanent(np.abs(M)**2))/norm)
    S = np.asarray(gram)
    # norm of the input state: photons in the same input mode are bosons
    for j in np.unique(cols):
        same = np.flatnonzero(cols == j)
        norm = norm*np.real(permanent(S[np.ix_(same, same)]))
    total = 0.0
    for sigma in permutations(range(n)):
        w = np.prod(S[np.arange(n), sigma])
        if w == 0:
            continue
        total += w*permanent(M*np.conj(M[:, list(sigma)]))
    return float(np.real(total)/norm)


def _compositions(n, m):
    """All occupations of m modes with n photons."""

    if m == 1:
        yield (n,)
        return
    for k in range(n, -1, -1):
        for rest in _compositions(n - k, m - 1):
            yield (k,) + rest


def output_distribution(U, inputs, gram=None, distinguishable=False):
    """Probabilities of all output occupations.

    Returns
    -------
    outputs : list of tuples
    p : array
    """

    n = int(np.sum(inputs))
    outs = list(_compositions(n, len(inputs)))
    p = np.array([output_probability(U, inputs, o, gram, distinguishable) for o in outs])
    return outs, p


def bunching_probability(U, inputs, gram=None, distinguishable=False):
    """Probability that some output mode receives more than one photon."""

    outs, p = output_distribution(U, inputs, gram, distinguishable)
    return float(sum(pp for o, pp in zip(outs, p) if max(o) > 1))


def hom_coincidence_probability(overlap, transmittance=0.5):
    """Coincidence probability of two photons on a beam splitter,
    T**2 + R**2 - 2 T R abs(<phi_1|phi_2>)**2."""

    T, R = transmittance, 1 - transmittance
    return T**2 + R**2 - 2*T*R*np.abs(overlap)**2


def gaussian_jsa(ws, wi, pump_bandwidth, tau_s, tau_i, chirp=0.0):
    """Joint spectral amplitude of type-II down-conversion in the Gaussian
    approximation of the phase matching function.

    f = exp(-(ws + wi)**2/(2 sigma_p**2)) exp(-0.193 ((tau_s ws + tau_i wi)/2)**2),
    with the frequency detunings ws, wi from the centre frequencies and the
    group delay mismatches tau = (k_p' - k')L of signal and idler against the
    pump; the factor 0.193 matches the Gaussian to the width of sinc(x)
    = sin(x)/x, the amplitude.
    `chirp` adds a spectral phase chirp (ws + wi)**2/2 of the pump.

    Parameters
    ----------
    ws, wi : arrays
        Angular frequency axes (rad/s).
    pump_bandwidth : number
        sigma_p (rad/s), rms of the pump amplitude spectrum.
    tau_s, tau_i : numbers
        s.
    chirp : number, optional
        s**2.

    Returns
    -------
    f : array, shape (len(ws), len(wi)), normalized to sum abs(f)**2 = 1
    """

    S, I = np.meshgrid(np.asarray(ws, dtype=float), np.asarray(wi, dtype=float), indexing="ij")
    f = (np.exp(-(S + I)**2/(2*pump_bandwidth**2) + 0.5j*chirp*(S + I)**2)
         * np.exp(-0.193*((tau_s*S + tau_i*I)/2)**2))
    return f/np.sqrt(np.sum(np.abs(f)**2))


def schmidt(jsa):
    """Schmidt decomposition of a sampled joint spectral amplitude.

    Parameters
    ----------
    jsa : (n_s, n_i) array

    Returns
    -------
    lambdas : array
        Schmidt coefficients (sum 1), descending.
    purity : float
        sum lambda**2, the purity of the heralded photon.
    K : float
        Schmidt number 1/purity.
    """

    s = np.linalg.svd(np.asarray(jsa), compute_uv=False)
    lam = s**2/np.sum(s**2)
    P = float(np.sum(lam**2))
    return lam, P, 1/P

