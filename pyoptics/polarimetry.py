"""Imaging polarimetry: Mueller and Jones matrices measured with a
polarization state generator and analyzer, their calibration, and the
measurement of the Jones pupil and the apodization of a lens.

Polarimeter
-----------
A Mueller polarimeter prepares N_g polarization states with a generator
(here a linear polarizer followed by a retarder) and analyzes the light
leaving the sample with N_a analyzer settings (a retarder followed by a
linear polarizer). With the Stokes vectors S_g of the generated states as
the columns of W (4 x N_g) and the analyzer vectors as the rows of A
(N_a x 4), the measured intensities are ::

    I = A M W,

so that M = A^+ I W^+ with the pseudo inverses (`mueller_from_intensities()`).
The noise of M is the noise of I amplified by about cond(A)*cond(W): a
complete analyzer of four states reaches the lowest condition number
sqrt(3) when its states form a regular tetrahedron on the Poincare sphere,
for instance with a retarder of 132 degrees at +-15.1 and +-51.7 degrees
(Sabatke et al. 2000, Tyo 2002); a quarter wave plate at 0, 45, 90 and 135
degrees never reaches the -45 degree and the circular states together and
is singular.

A lens does not depolarize (apart from stray light), so its Mueller
matrix belongs to a Jones matrix, which `jones_from_mueller()` recovers by
the coherency matrix method of Cloude: the coherency matrix of a
non-depolarizing Mueller matrix has rank one, and its eigenvector is the
Jones matrix up to a phase. The ratio of its largest eigenvalue to the sum
of all is the polarized fraction (1 for a pure Jones matrix). Intensities
cannot see the phase common to both polarizations, the wavefront: it has
to come from an interferometer (`attach_phase()`).

Calibration
-----------
Real retarders have retardance errors, and the elements sit at angles that
are known to a fraction of a degree only. The eigenvalue calibration
method of Compain, Poirier and Drevillon (1999, `eigenvalue_calibration()`)
finds A and W of a polarimeter with four generator and four analyzer states
from measurements without a sample (B_0 = A W) and with reference samples
whose parameters need not be known: the matrices C_i = B_0^-1 B_i =
W^-1 M_i W have the eigenvalues of M_i, which give the transmission and
retardance of each reference, and W follows as the solution of the linear
equations M_i W = W C_i, with the orientations of the references fitted on
the way. Usual references are a polarizer at about 0 and 90 degrees and a
retarder at about 30 degrees.

Pupil measurements
------------------
To measure a projection lens, a pinhole in the object plane is lit through
the generator, and a sensor in the image plane images the pupil through
its analyzer onto a camera: every camera pixel sees one pupil point. The
pinhole's emission over the pupil (`pinhole_emission()`, the diffraction
pattern of the pinhole averaged over the illumination angles) and the
angular response of the sensor multiply the transmission of the lens; the
sensor's own optics, which have to collect the full image side NA, add
their own Jones pupil. Rotating the sensor about the axis
(`rotated_pupil()`) and averaging (`polar_mean()`) separates all parts of
the sensor's contribution that are not invariant under the rotation; the
invariant part (rotationally symmetric, and with four rotations by 90
degrees also the parts of fourfold symmetry) has to come from a separate
calibration of the sensor.

Conventions: fields vary as exp(i(k.r - omega*t)); Jones vectors and
Stokes vectors as in `pyoptics.polarization` (S_3 > 0 for E = [1, i]),
Mueller matrices from Jones matrices as `polarization.mueller.M_from_jones()`.
Angles are in radians. A retarder of retardance delta with its fast axis at
angle theta has the Jones matrix R(theta) diag(1, exp(i*delta)) R(-theta).

References
----------
R. M. A. Azzam, "Photopolarimetric measurement of the Mueller matrix by
Fourier analysis of a single detected signal", Opt. Lett. 2, 148-150 (1978).

S. R. Cloude, "Group theory and polarisation algebra", Optik 75, 26-36
(1986).

E. Compain, S. Poirier and B. Drevillon, "General and self-consistent
method for the calibration of polarization modulators, polarimeters, and
Mueller-matrix ellipsometers", Appl. Opt. 38, 3490-3502 (1999).

D. S. Sabatke, M. R. Descour, E. L. Dereniak, W. C. Sweatt, S. A. Kemme and
G. S. Phipps, "Optimization of retardance for a complete Stokes
polarimeter", Opt. Lett. 25, 802-804 (2000).

J. S. Tyo, "Design of optimal polarimeters: maximization of
signal-to-noise ratio and minimization of systematic error", Appl. Opt. 41,
619-630 (2002).

R. A. Chipman, W.-S. T. Lam and G. Young, "Polarized Light and Optical
Systems", CRC Press (2018).
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import j1

from .litho.jones_pupil import compose, decompose


_A = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1j, -1j, 0]])
_A_INV = np.linalg.inv(_A)


# elements and states:

def rotation(angle):
    """Rotation matrices of Jones vectors by an angle (counterclockwise,
    from x towards y).

    Parameters
    ----------
    angle : number or array
        Angle in radians.

    Returns
    -------
    R : array
        Shape np.shape(angle) + (2, 2).
    """

    c, s = np.cos(angle), np.sin(angle)

    return np.moveaxis(np.array([[c, -s], [s, c]]), (0, 1), (-2, -1))


def rotate_element(J, angle):
    """Jones matrices of elements rotated by an angle about the axis,
    R(angle) J R(-angle).

    Parameters
    ----------
    J : array
        Jones matrices, shape (..., 2, 2).
    angle : number or array
        Rotation angle in radians (broadcast against J's leading axes).

    Returns
    -------
    array
        Shape (..., 2, 2).
    """

    R = rotation(angle)

    return R @ J @ np.swapaxes(R, -1, -2)


def retarder(retardance, angle=0.0):
    """Jones matrix of a linear retarder.

    Parameters
    ----------
    retardance : number or array
        Retardance delta in radians (pi/2: quarter wave plate).
    angle : number or array, optional
        Angle of the fast axis in radians.

    Returns
    -------
    J : array
        Shape np.broadcast(retardance, angle).shape + (2, 2).
    """

    retardance, angle = np.broadcast_arrays(np.asarray(retardance, dtype=float),
                                            np.asarray(angle, dtype=float))
    J = np.zeros(retardance.shape + (2, 2), dtype=complex)
    J[..., 0, 0] = 1.0
    J[..., 1, 1] = np.exp(1j*retardance)

    return rotate_element(J, angle)


def diattenuator(t_x, t_y, angle=0.0, retardance=0.0):
    """Jones matrix of a linear diattenuator (and retarder) with its axes at an
    angle: R(angle) diag(t_x, t_y exp(i*retardance)) R(-angle).

    Parameters
    ----------
    t_x, t_y : numbers
        Amplitude transmissions along the axes (t_y = 0: ideal polarizer).
    angle : number, optional
        Angle of the first axis in radians.
    retardance : number, optional
        Phase of the second axis against the first, in radians.

    Returns
    -------
    J : (2, 2) array
    """

    J = np.diag([t_x, t_y*np.exp(1j*retardance)]).astype(complex)

    return rotate_element(J, angle)


def generator_states(angles, retardance=np.pi/2, polarizer=0.0):
    """Jones vectors of a polarization state generator: a linear polarizer
    followed by a retarder at several angles.

    Parameters
    ----------
    angles : array
        Angles of the retarder's fast axis in radians.
    retardance : number, optional
        Retardance of the retarder in radians.
    polarizer : number, optional
        Angle of the polarizer in radians.

    Returns
    -------
    E : array
        Shape (len(angles), 2).
    """

    E0 = np.array([np.cos(polarizer), np.sin(polarizer)], dtype=complex)

    return retarder(retardance, np.asarray(angles, dtype=float)) @ E0


def analyzer_states(angles, retardance=np.pi/2, polarizer=0.0):
    """Analyzer settings of a polarization state analyzer: a retarder at
    several angles followed by a linear polarizer in front of the detector.

    Parameters
    ----------
    angles : array
        Angles of the retarder's fast axis in radians.
    retardance : number, optional
        Retardance in radians.
    polarizer : number, optional
        Angle of the polarizer in radians.

    Returns
    -------
    a : array
        Shape (len(angles), 2): the detected amplitude of a field E is a @ E,
        the intensity abs(a @ E)**2.
    """

    p = np.array([np.cos(polarizer), np.sin(polarizer)], dtype=complex)

    return p @ retarder(retardance, np.asarray(angles, dtype=float))


def stokes(E):
    """Stokes vectors of Jones vectors.

    Parameters
    ----------
    E : array
        Jones vectors, shape (..., 2).

    Returns
    -------
    S : array
        Shape (..., 4); S_3 > 0 for E = [1, i].
    """

    E = np.asarray(E, dtype=complex)
    Ex, Ey = E[..., 0], E[..., 1]
    c = Ex*np.conj(Ey)

    return np.stack([np.abs(Ex)**2 + np.abs(Ey)**2, np.abs(Ex)**2 - np.abs(Ey)**2, 2*c.real,
                     -2*c.imag], axis=-1)


def generator_matrix(E):
    """Generator matrix W: the Stokes vectors of the generated states as
    columns.

    Parameters
    ----------
    E : array
        Generated Jones vectors, shape (N_g, 2).

    Returns
    -------
    W : (4, N_g) array
    """

    return stokes(E).T


def analyzer_matrix(a):
    """Analyzer matrix A: the measured intensity of a Stokes vector S is A @ S.

    abs(a @ E)**2 = stokes(conj(a)) @ stokes(E)/2.

    Parameters
    ----------
    a : array
        Analyzer settings from analyzer_states(), shape (N_a, 2).

    Returns
    -------
    A : (N_a, 4) array
    """

    return stokes(np.conj(a))/2


def condition_number(matrix):
    """Condition number of an analyzer or generator matrix (2-norm, the ratio
    of the largest to the smallest singular value); sqrt(3) is the lowest
    possible for a complete Stokes polarimeter. The noise of a measured
    Mueller matrix grows with cond(A)*cond(W).

    Parameters
    ----------
    matrix : array
        A of shape (N_a, 4) or W of shape (4, N_g).

    Returns
    -------
    number
    """

    return float(np.linalg.cond(matrix))


# Mueller and Jones matrices:

def mueller_from_jones(J):
    """Mueller matrices of Jones matrices (vectorized
    polarization.mueller.M_from_jones()).

    Parameters
    ----------
    J : array
        Shape (..., 2, 2).

    Returns
    -------
    M : array
        Shape (..., 4, 4), real.
    """

    J = np.asarray(J, dtype=complex)
    K = np.einsum("...ij,...kl->...ikjl", J, np.conj(J)).reshape(J.shape[:-2] + (4, 4))

    return np.real(_A @ K @ _A_INV)


def jones_from_mueller(M, return_polarized_fraction=False):
    """Jones matrices from (measured) Mueller matrices, by the coherency
    matrix (Cloude).

    The coherency matrix of a Mueller matrix is Hermitian; for a
    non-depolarizing one it has rank one and its eigenvector is vec(J). For a
    measured, noisy or slightly depolarizing matrix the eigenvector of the
    largest eigenvalue is the closest Jones matrix. The phase common to both
    polarizations is lost; it is fixed such that the trace of J is real and
    positive.

    Parameters
    ----------
    M : array
        Shape (..., 4, 4).
    return_polarized_fraction : bool, optional
        Also return the largest eigenvalue over the sum of all (1 for a
        non-depolarizing matrix).

    Returns
    -------
    J : array
        Shape (..., 2, 2).
    polarized_fraction : array, optional
        Shape (...).
    """

    M = np.asarray(M, dtype=float)
    K = _A_INV @ M @ _A  # = kron(J, conj(J)): K[2i+k, 2j+l] = J_ij conj(J_kl)
    K = K.reshape(M.shape[:-2] + (2, 2, 2, 2))  # i, k, j, l
    C = np.swapaxes(K, -3, -2).reshape(M.shape[:-2] + (4, 4))  # [(i, j), (k, l)]
    C = (C + np.conj(np.swapaxes(C, -1, -2)))/2
    w, v = np.linalg.eigh(C)
    J = (np.sqrt(np.clip(w[..., -1], 0, None))[..., None]*v[..., :, -1]).reshape(M.shape[:-2] + (2, 2))
    tr = J[..., 0, 0] + J[..., 1, 1]
    J = J*np.exp(-1j*np.angle(tr))[..., None, None]
    if return_polarized_fraction:
        total = np.sum(w, axis=-1)
        return J, w[..., -1]/np.where(total > 0, total, 1.0)

    return J


def polarimeter_intensities(J, a, E, photons=None, rng=None):
    """Intensities measured by a polarimeter, abs(a @ J @ E)**2 for every
    analyzer setting and generated state.

    Parameters
    ----------
    J : array
        Jones matrices of the sample, shape (..., 2, 2).
    a : array
        Analyzer settings, shape (N_a, 2) (analyzer_states()).
    E : array
        Generated states, shape (N_g, 2) (generator_states()).
    photons : number, optional
        Detected photons for an intensity of 1 (a unit transmission and a
        fully transmitting analyzer); with it the intensities are Poisson
        distributed photon counts divided by photons.
    rng : numpy Generator, optional
        For the photon noise.

    Returns
    -------
    I : array
        Shape (..., N_a, N_g).
    """

    J = np.asarray(J, dtype=complex)
    I = np.abs(np.einsum("ai,...ij,gj->...ag", a, J, E))**2
    if photons is not None:
        rng = np.random.default_rng() if rng is None else rng
        I = rng.poisson(I*photons)/photons

    return I


def mueller_from_intensities(I, A, W):
    """Least squares Mueller matrices from polarimeter intensities, A^+ I W^+.

    Parameters
    ----------
    I : array
        Shape (..., N_a, N_g).
    A : (N_a, 4) array
        Analyzer matrix (as assumed or as calibrated).
    W : (4, N_g) array
        Generator matrix.

    Returns
    -------
    M : array
        Shape (..., 4, 4).
    """

    return np.linalg.pinv(A) @ I @ np.linalg.pinv(W)


def attach_phase(J, wavefront_x, wavefront_y=None):
    """Give Jones matrices measured by polarimetry (phase unknown) the
    wavefront measured by an interferometer.

    A non-polarizing interferometer lit with x (y) polarized light measures
    approximately the phase of J_xx (J_yy). The phase of J is set such that
    the mean of the phases of J_xx and J_yy equals the mean of the two
    measured wavefronts.

    Parameters
    ----------
    J : array
        Jones matrices up to a phase, shape (..., 2, 2).
    wavefront_x : array
        Wavefront in radians measured with x polarized light, shape (...).
    wavefront_y : array, optional
        The same with y polarized light; default wavefront_x (a wavefront
        measured with unpolarized light or with one polarization only).

    Returns
    -------
    array
        Shape (..., 2, 2).
    """

    J = np.asarray(J, dtype=complex)
    W_x = np.asarray(wavefront_x, dtype=float)
    W_y = W_x if wavefront_y is None else np.asarray(wavefront_y, dtype=float)
    # means of two phases, each taken across their (small) difference, so that 2 pi jumps do not matter
    measured = W_x + np.angle(np.exp(1j*(W_y - W_x)))/2
    own = np.angle(J[..., 0, 0]) + np.angle(J[..., 1, 1]*np.conj(J[..., 0, 0]))/2

    return J*np.exp(1j*(measured - own))[..., None, None]


# calibration:

def _parameters_from_eigenvalues(C):
    """Amplitude transmissions t_1 >= t_2 and retardance (radians, >= 0) of a
    linear diattenuating retarder from the eigenvalues of C = W^-1 M W."""

    lam = np.linalg.eigvals(C)
    order = np.argsort(np.abs(lam.imag))
    real, cplx = lam[order[:2]].real, lam[order[2:]]
    t_1, t_2 = np.sqrt(np.clip(np.sort(real)[::-1], 0, None))
    c = cplx[np.argmax(cplx.imag)]
    retardance = abs(np.angle(c)) if abs(c) > 1e-3*max(t_1**2, 1e-30) else 0.0

    return t_1, t_2, retardance


def _ecm_matrix(Ms, Cs):
    I4 = np.eye(4)
    K = np.zeros((16, 16))
    for M, C in zip(Ms, Cs):
        H = np.kron(I4, M) - np.kron(C.T, I4)
        K += H.T @ H

    return K


def eigenvalue_calibration(B0, B, angles=None):
    """Eigenvalue calibration (ECM) of a polarimeter with four generator and
    four analyzer states.

    Parameters
    ----------
    B0 : (4, 4) array
        Intensities without a sample (I = A W).
    B : sequence of (4, 4) arrays
        Intensities with each reference sample, linear diattenuators or
        retarders (polarizers, wave plates) with unknown transmissions and
        retardances, at roughly known angles.
    angles : sequence of numbers, optional
        Starting values of the reference angles in radians; the first one
        defines the x axis of the calibrated polarimeter and stays fixed.
        Default: 0, pi/2, pi/6, ... (polarizer, crossed polarizer, retarder).

    Returns
    -------
    dict
        "W" (4 x 4 generator matrix) and "A" (analyzer matrix, A W = B0), both
        scaled such that W[0] has a mean of 1; "angles" (fitted angles of
        the references), "references" (t_1, t_2, retardance of each from the
        eigenvalues), "residual" (smallest over second smallest eigenvalue of
        the ECM matrix: near 0 for a consistent calibration).
    """

    B0 = np.asarray(B0, dtype=float)
    Cs = [np.linalg.solve(B0, np.asarray(b, dtype=float)) for b in B]
    params = [_parameters_from_eigenvalues(C) for C in Cs]
    if angles is None:
        angles = [0.0, np.pi/2, np.pi/6, np.pi/3][:len(Cs)]
    angles = np.asarray(angles, dtype=float)

    def samples(free):
        th = np.concatenate([angles[:1], free])
        return [mueller_from_jones(diattenuator(t1, t2, a, r)) for (t1, t2, r), a in zip(params, th)]

    def cost(free):
        w = np.linalg.eigvalsh(_ecm_matrix(samples(free), Cs))
        return w[0]/w[1]

    res = minimize(cost, angles[1:], method="Nelder-Mead",
                   options={"xatol": 1e-9, "fatol": 1e-16, "maxiter": 4000})
    th = np.concatenate([angles[:1], res.x])
    w, v = np.linalg.eigh(_ecm_matrix(samples(res.x), Cs))
    W = v[:, 0].reshape(4, 4, order="F")
    W = W/np.mean(W[0])
    A = B0 @ np.linalg.inv(W)

    return {"W": W, "A": A, "angles": th, "references": params, "residual": float(w[0]/w[1])}


# pupil measurements:

def airy_intensity(v):
    """Diffraction pattern of a circular aperture, (2 J_1(v)/v)**2 (1 at 0).

    Parameters
    ----------
    v : array
        pi*d*sin(theta)/lambda.

    Returns
    -------
    array
    """

    v = np.asarray(v, dtype=float)
    safe = np.where(np.abs(v) > 1e-8, v, 1.0)

    return np.where(np.abs(v) > 1e-8, (2*j1(safe)/safe)**2, 1.0)


def pinhole_emission(P_x, P_y, diameter, NA_object, wavelength, sigma=1.0, n_sigma=24, illumination=None):
    """Relative intensity that a pinhole lit by a partially coherent
    illumination sends into the pupil of a lens.

    Each illumination direction sigma (pupil units, a uniformly filled disk
    of radius sigma) gives the Airy pattern of the pinhole centred on it; the
    illumination directions are mutually incoherent, so the intensities add.
    Normalized to 1 at the centre of the pupil.

    Parameters
    ----------
    P_x, P_y : arrays
        Normalized pupil coordinates.
    diameter : number
        Pinhole diameter.
    NA_object : number
        Object side NA of the lens (image side NA times the reduction ratio
        1/M), in the medium of the pinhole (sin(theta) at the rim).
    wavelength : number
        Wavelength, in the units of the diameter, in the medium of the
        pinhole.
    sigma : number, optional
        Radius of the illumination disk in pupil units (0: one plane wave).
    n_sigma : int, optional
        Illumination directions across the disk diameter.
    illumination : callable, optional
        Relative intensity illumination(s_x, s_y) of the illumination
        directions (default uniform). A large pinhole passes this
        distribution on to the lens; a small one blurs it with its broad
        diffraction pattern.

    Returns
    -------
    array
        np.broadcast(P_x, P_y).shape.
    """

    P_x, P_y = np.broadcast_arrays(np.asarray(P_x, dtype=float), np.asarray(P_y, dtype=float))
    k = np.pi*diameter*NA_object/wavelength
    if sigma > 0:
        s = np.linspace(-sigma, sigma, n_sigma)
        SX, SY = np.meshgrid(s, s)
        keep = SX**2 + SY**2 <= sigma**2
        SX, SY = SX[keep], SY[keep]
    else:
        SX, SY = np.zeros(1), np.zeros(1)
    weights = np.ones(len(SX)) if illumination is None else np.asarray(illumination(SX, SY), dtype=float)

    def emission(x, y):
        r = np.hypot(x[..., None] - SX, y[..., None] - SY)
        return airy_intensity(k*r) @ weights/np.sum(weights)

    return emission(P_x, P_y)/emission(np.zeros(1), np.zeros(1))[0]


def rotated_pupil(jones_pupil, angle):
    """Jones pupil of an element rotated about the axis by an angle (a sensor
    turned on its stage), J'(P) = R J(R^-1 P) R^-1.

    Parameters
    ----------
    jones_pupil : callable
        J(P_x, P_y) returning (..., 2, 2) Jones matrices.
    angle : number
        Rotation angle in radians.

    Returns
    -------
    callable
        The rotated Jones pupil.
    """

    c, s = np.cos(angle), np.sin(angle)

    def J(P_x, P_y):
        P_x, P_y = np.broadcast_arrays(np.asarray(P_x, dtype=float), np.asarray(P_y, dtype=float))
        return rotate_element(jones_pupil(c*P_x + s*P_y, -s*P_x + c*P_y), angle)

    return J


def polar_mean(J, axis=0):
    """Mean of Jones matrices in their polar decomposition: the transmissions,
    retardances and diattenuations are averaged, and the phases as unit
    phasors. For small retardances and diattenuations this averages the
    orientator fields, which is how measurements with a rotated sensor are
    combined.

    Parameters
    ----------
    J : array
        Jones matrices, shape (..., 2, 2) with the measurements along axis.
    axis : int, optional
        Axis of the measurements (of the leading axes).

    Returns
    -------
    array
        The mean Jones matrices.
    """

    parts = decompose(np.asarray(J, dtype=complex))
    g = np.mean(parts["retardance"], axis=axis + 1)
    d = np.mean(parts["diattenuation"], axis=axis + 1)
    T = np.mean(parts["transmission"], axis=axis)
    phase = np.angle(np.mean(np.exp(1j*parts["phase"]), axis=axis))

    return compose(g, d, T, phase)


__all__ = ["rotation", "rotate_element", "retarder", "diattenuator", "generator_states",
           "analyzer_states", "stokes", "generator_matrix", "analyzer_matrix", "condition_number",
           "mueller_from_jones", "jones_from_mueller", "polarimeter_intensities",
           "mueller_from_intensities", "attach_phase", "eigenvalue_calibration", "airy_intensity",
           "pinhole_emission", "rotated_pupil", "polar_mean"]
