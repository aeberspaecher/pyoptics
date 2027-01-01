#!/usr/bin/env python

"""Measuring the reflectance and transmittance of coatings.

What a coating shop measures to check a coating against its design, from a
spectrophotometer for anti-reflection coatings and filters to cavity
ring-down for laser mirrors (notebook 523, coating reflectance and
transmittance):

* Photometric ratio of a spectrophotometer from the sample, baseline
  (100 %) and dark (0 %) signals (`photometric_ratio()`) and the
  propagation of their noise (`photometric_noise()`).
* The instrument: a spectrum averaged over the slit function (triangle of
  FWHM ``bandwidth``), a wavelength offset, the cone of a converging beam
  at the sample (every ray with its own angle and plane of incidence), a
  partly polarized instrument and stray light (`instrument_spectrum()`).
* Coated plates: front coating, thick substrate and back coating or bare
  back surface, with the multiple reflections in the substrate added in
  intensity (`coated_plate()`); the reflectance of a single surface from a
  measurement of the whole plate (`front_reflectance()`).
* Absolute reflectance: relative to a reference mirror (`relative_reflectance()`,
  the "VN" accessory) and Strong's VW method (`vw_reflectance()`).
* Cavity ring-down for mirrors with R > 99.9 %: the decay time of a
  cavity (`ringdown_time()`), simulated decays with shot or detector noise
  (`ringdown_signal()`), the fit of the decay time (`fit_ringdown()`) and
  the losses from it (`cavity_loss()`, `mirror_loss()`).
* Fits of layer thicknesses (or any model parameters) to measured spectra
  with uncertainties and correlations (`fit_spectrum()`).

Units: wavelengths and thicknesses in one length unit of your choice
(the notebook uses nm), angles in radians, times in seconds, cavity
lengths in metres.

References
----------
H. A. Macleod, "Thin-Film Optical Filters", 3rd ed., Institute of Physics
Publishing (2001), chapter 11 (measurements).

J. Strong, "Procedures in Experimental Physics", Prentice-Hall (1938) (the
VW reflectometer).

D. Z. Anderson, J. C. Frisch and C. S. Masser, "Mirror reflectometer based
on optical cavity decay time", Appl. Opt. 23, 1238-1245 (1984).

C. C. Katsidis and D. I. Papadopoulos, "Analysis of the optical response of
multilayers with coherent and incoherent layers", Appl. Opt. 41, 3978-3987
(2002).
"""

from collections import namedtuple

import numpy as np
from numpy.lib.scimath import sqrt as complex_sqrt
from scipy.optimize import least_squares

from .thin_films import _r_t, _power_factor
from .utils import keyword_options


C_LIGHT = 299792458.0  # m/s


# --- spectrophotometer -------------------------------------------------------

def photometric_ratio(sample, baseline, dark=0.0):
    """Transmittance or reflectance from the detector signals of a
    spectrophotometer: (sample - dark)/(baseline - dark).

    Parameters
    ----------
    sample : number or array
        Signal with the sample in the beam.
    baseline : number or array
        Signal of the 100 % line (empty beam for transmittance, the
        reference mirror for reflectance).
    dark : number or array, optional
        Signal of the 0 % line (beam blocked).

    Returns
    -------
    ratio : number or array
    """

    sample, baseline, dark = (np.asarray(a, dtype=float) for a in (sample, baseline, dark))

    return ((sample - dark)/(baseline - dark))[()]


def photometric_noise(ratio, sigma_baseline, sigma_dark=0.0, drift=0.0):
    """Standard deviation of a photometric ratio from the relative noise of
    the signals.

    The sample signal carries the noise ``sigma_baseline*sqrt(ratio)`` (shot
    noise scales with the square root of the signal) on top of the dark
    noise; the baseline its full ``sigma_baseline``. A drift of the lamp
    or detector between the baseline and the sample scan adds
    ``drift*ratio``. All sigmas relative to the baseline signal.

    Parameters
    ----------
    ratio : number or array
        Measured transmittance or reflectance.
    sigma_baseline : number
        Relative noise of the baseline signal (e.g. 1e-3).
    sigma_dark : number, optional
        Noise of the dark signal relative to the baseline signal (detector
        and amplifier noise, the floor at low transmittance).
    drift : number, optional
        Relative change of the source or detector between baseline and
        sample measurement.

    Returns
    -------
    sigma : number or array
    """

    ratio = np.asarray(ratio, dtype=float)
    var = (sigma_baseline**2*ratio + sigma_dark**2*(1 + ratio**2) + sigma_baseline**2*ratio**2
           + (drift*ratio)**2)

    return np.sqrt(var)[()]


def _slit_samples(bandwidth, n):
    """Offsets and weights of a triangular slit function of FWHM bandwidth."""

    if not bandwidth or n <= 1:
        return np.zeros(1), np.ones(1)
    x = np.linspace(-1, 1, 2*(n//2) + 1)*bandwidth
    w = 1 - np.abs(x)/bandwidth
    keep = w > 0

    return x[keep], w[keep]/w[keep].sum()


def _cone_samples(angle, cone_half_angle, n):
    """Incidence angles, polarization rotation angles and weights of rays in
    a circular cone (uniform in the pupil, half angle cone_half_angle in the
    embedding medium) around a central ray at `angle` in the x-z plane."""

    if not cone_half_angle or n <= 1:
        return np.array([angle]), np.zeros(1), np.ones(1)
    na = np.sin(cone_half_angle)
    u = np.linspace(-1, 1, n)*na
    U, V = np.meshgrid(u, u, indexing="ij")
    inside = U**2 + V**2 <= na**2*(1 + 1E-12)
    U, V = U[inside], V[inside]
    W = np.sqrt(np.clip(1 - U**2 - V**2, 0, None))
    # ray directions around z, then tilted by `angle` about y
    c, s = np.cos(angle), np.sin(angle)
    d = np.stack([c*U + s*W, V, -s*U + c*W])
    theta = np.arccos(np.clip(d[2], -1, 1))
    # s direction of each ray: z x d, normalized (central ray: +y direction)
    s_dir = np.stack([-d[1], d[0], np.zeros_like(d[0])])
    norm = np.linalg.norm(s_dir, axis=0)
    small = norm < 1E-12
    s_dir[:, small] = np.array([[0.0], [1.0], [0.0]])
    norm[small] = 1.0
    s_dir /= norm
    # the instrument's s axis (the central ray's s direction, +y), carried
    # along with the ray: the rotation angle psi of the local s direction
    # against it, measured in the plane normal to the ray
    e_s0 = np.array([0.0, 1.0, 0.0])
    e_s0 = e_s0[:, None] - d*(d[1])[None, :]
    e_s0 /= np.linalg.norm(e_s0, axis=0)
    cos_psi = np.sum(e_s0*s_dir, axis=0)
    psi = np.arccos(np.clip(np.abs(cos_psi), 0, 1))

    return theta, psi, np.full(theta.shape, 1.0/theta.size)


@keyword_options
def instrument_spectrum(model, wavelength, bandwidth=0.0, wavelength_offset=0.0, angle=0.0,
                        *, cone_half_angle=0.0, s_fraction=0.5, stray_light=0.0, n_slit=9, n_cone=9):
    """The spectrum that a spectrophotometer reports for a sample with the
    true spectrum ``model(wavelength, angle, pol)``.

    The instrument averages over its slit function (a triangle of FWHM
    `bandwidth`, the image of the entrance slit on an equal exit slit),
    reads the wavelength scale with an offset (the instrument reports at
    ``wavelength`` what it measured at ``wavelength + wavelength_offset``),
    illuminates the sample with a cone of rays (uniform circular pupil of
    half angle `cone_half_angle` around the central angle `angle`), and is
    partly polarized: the fraction `s_fraction` of its power is polarized
    along the s direction of the central ray (0.5: unpolarized). Each ray in
    the cone has its own angle of incidence and plane of incidence, so its
    s and p powers are those of the instrument's s and p axes rotated by
    the angle between the two planes. Stray light adds the fraction
    `stray_light` of the baseline signal to sample and baseline alike:
    ``(X + stray)/(1 + stray)``.

    Parameters
    ----------
    model : callable
        model(wavelength, angle, pol) with pol "s" or "p", returning the
        true reflectance or transmittance for an array of wavelengths (and
        a scalar angle).
    wavelength : array
        The wavelengths at which the instrument reports. Wavelength in the unit
        of the other lengths.
    bandwidth : number, optional
        Spectral bandwidth (FWHM of the triangular slit function).
    wavelength_offset : number, optional
        Error of the wavelength scale.
    angle : number, optional
        Angle of incidence of the central ray (radians).
    cone_half_angle : number, optional
        Half angle of the illuminating cone in the embedding medium.
    s_fraction : number, optional
        Fraction of the instrument's power in s polarization (relative to
        the plane of incidence of the central ray).
    stray_light : number, optional
        Stray light relative to the baseline signal.
    n_slit : int, optional
        Number of samples across the slit function.
    n_cone : int, optional
        Number of pupil samples across the cone diameter.

    Returns
    -------
    measured : array
        With the shape of `wavelength`.
    """

    wavelength = np.asarray(wavelength, dtype=float)
    dl, w_l = _slit_samples(bandwidth, n_slit)
    theta, psi, w_c = _cone_samples(angle, cone_half_angle, n_cone)
    wl = (wavelength.ravel()[:, None] + wavelength_offset + dl[None, :]).ravel()
    out = np.zeros(wl.shape)
    for th, ps, wc in zip(theta, psi, w_c):
        f_s = s_fraction*np.cos(ps)**2 + (1 - s_fraction)*np.sin(ps)**2
        X_s = np.asarray(model(wl, th, "s"), dtype=float)*np.ones(wl.shape)
        X_p = np.asarray(model(wl, th, "p"), dtype=float)*np.ones(wl.shape)
        out += wc*(f_s*X_s + (1 - f_s)*X_p)
    out = (out.reshape(-1, dl.size)*w_l[None, :]).sum(axis=1).reshape(wavelength.shape)

    return (out + stray_light)/(1 + stray_light)


# --- coated plates -------------------------------------------------------------

def _indices(layers, wavelength):
    """Complex indices of layers given as numbers, arrays or callables of
    the wavelength."""

    return [np.asarray(n(wavelength) if callable(n) else n, dtype=complex)*np.ones(np.shape(wavelength))
            for n in layers]


def _stack_RT(sin_0, complex_n, t, pol, wavelength):
    """Power R and T of a coherent stack (complex_n with embedding medium
    and substrate), incidence from the first medium."""

    if len(t) == 0:  # bare interface: one layer of thickness 0
        complex_n = [complex_n[0], complex_n[0], complex_n[-1]]
        t = [0.0]
    complex_n = np.asarray(np.broadcast_arrays(*complex_n))
    r, tt = _r_t(sin_0, complex_n, t, pol, wavelength)
    cos_0 = complex_sqrt(1.0 - sin_0**2 + 0j)
    cos_s = complex_sqrt(1.0 - (complex_n[0]*sin_0/complex_n[-1])**2)
    T = np.abs(tt)**2*_power_factor(complex_n[-1], cos_s, pol)/_power_factor(complex_n[0], cos_0, pol)

    return np.abs(r)**2, T


@keyword_options
def coated_plate(wavelength, angle, pol, front, front_thicknesses, substrate, thickness,
                 *, back=(), back_thicknesses=(), ambient=1.0):
    """Reflectance and transmittance of a plate with a coating on either
    face, the multiple reflections in the plate added in intensity.

    Parameters
    ----------
    wavelength : number or array
        Vacuum wavelength (same unit as the thicknesses).
    angle : number
        Angle of incidence in the ambient medium (radians).
    pol : str
        "s" or "p".
    front, back : sequences
        Complex indices of the layers of the front coating (from the
        ambient medium towards the plate) and of the back coating (from the
        plate towards the ambient medium); numbers, arrays over the
        wavelength or callables of the wavelength. Empty: a bare surface.
    front_thicknesses, back_thicknesses : sequences
        Physical thicknesses of the layers.
    substrate : number, array or callable
        Complex index of the plate (n + i k with k > 0 for absorption).
    thickness : number
        Thickness of the plate.
    ambient : number, optional
        Index of the medium on both sides.

    Returns
    -------
    R, T : arrays
        With the shape of `wavelength`.
    R_front, T_front, R_front_inside : arrays
        Reflectance and transmittance of the front coating alone (on a
        plate of infinite thickness), and its reflectance seen from inside
        the plate.

    Notes
    -----
    With the front coating R_1, T_1 (R_1' from inside), the back surface
    R_2, T_2 and the single pass internal transmittance tau of the plate,

        R = R_1 + T_1**2 tau**2 R_2/(1 - R_1' R_2 tau**2),
        T = T_1 tau T_2/(1 - R_1' R_2 tau**2)

    (T_1 is the same from both sides by reciprocity); this is the
    incoherent limit of thin_films.R_T_A_coeffs with the plate flagged
    incoherent.
    """

    wavelength = np.asarray(wavelength, dtype=float)
    sin_0 = np.sin(angle)*np.ones(wavelength.shape)
    n_sub = _indices([substrate], wavelength)[0]
    n_amb = np.full(wavelength.shape, ambient, dtype=complex)
    nf = _indices(front, wavelength)
    nb = _indices(back, wavelength)
    tf, tb = list(front_thicknesses), list(back_thicknesses)
    R1, T1 = _stack_RT(sin_0, [n_amb] + nf + [n_sub], tf, pol, wavelength)
    sin_in = ambient*sin_0/n_sub
    R1i, _ = _stack_RT(sin_in, [n_sub] + nf[::-1] + [n_amb], tf[::-1], pol, wavelength)
    R2, T2 = _stack_RT(sin_in, [n_sub] + nb + [n_amb], tb, pol, wavelength)
    cos_sub = complex_sqrt(1.0 - sin_in**2)
    tau = np.exp(-2*np.abs(np.imag(2*np.pi/wavelength*n_sub*cos_sub*thickness)))
    den = 1 - R1i*R2*tau**2
    R = R1 + T1**2*tau**2*R2/den
    T = T1*tau*T2/den

    return R[()], T[()], R1[()], T1[()], R1i[()]


def front_reflectance(R_measured, R_back, tau=1.0):
    """Reflectance of the front coating of a plate from the measured
    reflectance of the whole plate, for a known back surface reflectance
    and internal transmittance.

    Solves R = R_1 + (1 - R_1)**2 tau**2 R_2/(1 - R_1 R_2 tau**2) for R_1,
    which gives R_1 = (R - b)/(1 + R b - 2 b) with b = R_2 tau**2. This
    assumes a lossless front coating (T_1 = 1 - R_1) whose reflectance is
    the same from both sides.

    Parameters
    ----------
    R_measured : number or array
        Reflectance of the plate (both faces).
    R_back : number or array
        Reflectance of the back surface from inside the plate.
    tau : number or array, optional
        Single pass internal transmittance of the plate.

    Returns
    -------
    R_front : number or array
    """

    R = np.asarray(R_measured, dtype=float)
    b = np.asarray(R_back, dtype=float)*np.asarray(tau, dtype=float)**2
    # (R - x)(1 - x b) = (1 - x)**2 b: the x**2 terms cancel
    x = (R - b)/(1 + R*b - 2*b)

    return x[()]


# --- absolute reflectance ----------------------------------------------------------

def relative_reflectance(ratio, R_reference):
    """Reflectance of a sample measured against a reference mirror (a "VN"
    accessory): the photometric ratio sample/reference times the known
    reflectance of the reference.

    Parameters
    ----------
    ratio : number or array
        Signal ratio sample/reference.
    R_reference : number or array
        Reflectance of the reference mirror at the same angle and
        polarization.

    Returns
    -------
    R : number or array
    """

    return (np.asarray(ratio, dtype=float)*np.asarray(R_reference, dtype=float))[()]


def vw_reflectance(signal_w, signal_v):
    """Absolute reflectance with Strong's VW reflectometer.

    In the V position the beam goes over three auxiliary mirrors; in the W
    position the sample is put in, the middle mirror moves, and the beam
    reflects twice off the sample and once more off the same auxiliary
    mirrors. The ratio of the signals is R_sample**2, with no reference
    reflectance.

    Parameters
    ----------
    signal_w, signal_v : numbers or arrays
        Signals in the W (sample in) and V (calibration) positions.

    Returns
    -------
    R : number or array
    """

    return np.sqrt(np.asarray(signal_w, dtype=float)/np.asarray(signal_v, dtype=float))[()]


# --- cavity ring-down --------------------------------------------------------------

def ringdown_time(length, R1, R2=None, extra_loss=0.0):
    """Decay time of the power in a linear two mirror cavity.

    Per round trip (time 2 L/c) the power falls by R1 R2 (1 - extra_loss),
    so tau = -2 L/(c ln(R1 R2 (1 - extra_loss))), about
    L/(c (1 - R)) for two equal mirrors with R close to 1.

    Parameters
    ----------
    length : number
        Cavity length (m).
    R1, R2 : numbers or arrays
        Mirror reflectances (R2 = R1 if not given).
    extra_loss : number, optional
        Additional loss per round trip (absorption in the gas, a window).

    Returns
    -------
    tau : number or array
        Decay time (s).
    """

    R2 = R1 if R2 is None else R2
    log_rt = np.log(np.asarray(R1, dtype=float)*np.asarray(R2, dtype=float)*(1 - extra_loss))

    return (-2*length/(C_LIGHT*log_rt))[()]


def cavity_loss(tau, length):
    """Total loss per round trip -ln(R1 R2 ...) of a linear cavity from its
    ring-down time, 2 L/(c tau); the sum of the mirror losses 1 - R for
    small losses.

    Parameters
    ----------
    tau : number or array
        Decay time (s).
    length : number
        Cavity length (m).

    Returns
    -------
    loss : number or array
    """

    return (2*length/(C_LIGHT*np.asarray(tau, dtype=float)))[()]


def mirror_loss(tau_test, tau_reference, length, length_reference=None):
    """Loss 1 - R of a test mirror from two ring-down times: a reference
    cavity of two equal reference mirrors (tau_reference), and the same
    cavity with one of them replaced by the test mirror (tau_test).

    -ln R_test = loss(test cavity) - loss(reference)/2.

    Parameters
    ----------
    tau_test : number or array
        Decay time with the test mirror (s).
    tau_reference : number or array
        Decay time of the reference cavity (s).
    length : number
        Length of the test cavity (m).
    length_reference : number, optional
        Length of the reference cavity, if it differs.

    Returns
    -------
    loss : number or array
        1 - R of the test mirror.
    """

    length_reference = length if length_reference is None else length_reference
    log_R = -(cavity_loss(tau_test, length) - cavity_loss(tau_reference, length_reference)/2)

    return (1 - np.exp(log_R))[()]


def ringdown_signal(t, tau, amplitude=1.0, offset=0.0, noise=0.0, shot_noise=0.0, rng=None):
    """A ring-down transient amplitude exp(-t/tau) + offset with additive
    detector noise (standard deviation `noise`) and signal dependent noise
    (standard deviation shot_noise*sqrt(signal)).

    Parameters
    ----------
    t : array
        Times (s), starting at the shut-off of the laser.
    tau : number
        Decay time (s).
    amplitude, offset : numbers, optional
        Start value and baseline of the detector signal.
    noise : number, optional
        Additive noise.
    shot_noise : number, optional
        Noise per square root of the signal.
    rng : numpy.random.Generator, optional

    Returns
    -------
    signal : array
    """

    rng = np.random.default_rng() if rng is None else rng
    t = np.asarray(t, dtype=float)
    clean = amplitude*np.exp(-t/tau)
    sigma = np.sqrt(noise**2 + shot_noise**2*np.clip(clean, 0, None))

    return clean + offset + sigma*rng.standard_normal(t.shape)


RingdownFit = namedtuple("RingdownFit", ["tau", "tau_std", "amplitude", "offset", "chi2"])


def fit_ringdown(t, signal, tau0=None, sigma=None, offset=True):
    """Fit amplitude exp(-t/tau) + offset to a ring-down transient by least
    squares.

    Parameters
    ----------
    t, signal : arrays
        Times (s) and detector signal.
    tau0 : number, optional
        Start value of the decay time (default: from the time the signal
        falls to 1/e of its range).
    sigma : number or array, optional
        Noise of the samples (for the uncertainty and chi2; default: from
        the residuals).
    offset : bool, optional
        Fit a baseline offset (default) or fix it at 0.

    Returns
    -------
    RingdownFit
        tau, its standard deviation, amplitude, offset and the reduced
        chi2 (without `sigma`: the variance of the residuals).
    """

    t = np.asarray(t, dtype=float)
    y = np.asarray(signal, dtype=float)
    if tau0 is None:
        lo, hi = np.min(y[-len(y)//10:]), y[0]
        below = np.nonzero(y < lo + (hi - lo)/np.e)[0]
        tau0 = t[below[0]] - t[0] if below.size and below[0] > 0 else (t[-1] - t[0])/3
    off0 = np.mean(y[-len(y)//10:]) if offset else 0.0
    p0 = [y[0] - off0, np.log(tau0)] + ([off0] if offset else [])
    s = np.ones_like(y) if sigma is None else np.asarray(sigma, dtype=float)*np.ones_like(y)

    def residuals(p):
        model = p[0]*np.exp(-(t - t[0])/np.exp(p[1])) + (p[2] if offset else 0.0)
        return (model - y)/s

    res = least_squares(residuals, p0, x_scale="jac")
    dof = max(len(y) - len(p0), 1)
    chi2 = np.sum(res.fun**2)/dof
    J = res.jac
    cov = np.linalg.pinv(J.T @ J)
    if sigma is None:
        cov *= chi2
    tau = np.exp(res.x[1])
    amplitude = res.x[0]*np.exp((t[0])/tau) if t[0] != 0 else res.x[0]

    return RingdownFit(tau, tau*np.sqrt(cov[1, 1]), amplitude, res.x[2] if offset else 0.0, chi2)


# --- model fits ---------------------------------------------------------------------

SpectrumFit = namedtuple("SpectrumFit", ["params", "std", "correlation", "chi2", "model", "nfev"])


def fit_spectrum(model, p0, data, sigma, bounds=(-np.inf, np.inf), x_scale="jac"):
    """Weighted least squares fit of model parameters (e.g. layer
    thicknesses) to one or several measured spectra.

    Parameters
    ----------
    model : callable
        model(p) returning the model spectra; an array, or a tuple of arrays
        that matches `data`.
    p0 : sequence
        Start values.
    data : array or tuple of arrays
        Measured spectra.
    sigma : number, array or tuple
        Standard deviations of the data (same structure as data).
    bounds : tuple, optional
        Lower and upper bounds, as in scipy.optimize.least_squares.
    x_scale : optional
        Passed to scipy.optimize.least_squares.

    Returns
    -------
    SpectrumFit
        params, their standard deviations (from the Jacobian, scaled with
        the reduced chi2 when it exceeds 1), the correlation matrix, the
        reduced chi2, the model spectra at the best fit and the number of
        model evaluations.
    """

    data_t = data if isinstance(data, (tuple, list)) else (data,)
    sigma_t = sigma if isinstance(sigma, (tuple, list)) else (sigma,)*len(data_t)
    y = np.concatenate([np.ravel(d) for d in data_t])
    s = np.concatenate([np.ravel(np.asarray(si, dtype=float)*np.ones(np.shape(d)))
                        for si, d in zip(sigma_t, data_t)])

    def flat(p):
        m = model(p)
        m_t = m if isinstance(m, (tuple, list)) else (m,)
        return np.concatenate([np.ravel(mi) for mi in m_t])

    res = least_squares(lambda p: (flat(p) - y)/s, np.asarray(p0, dtype=float), bounds=bounds,
                        x_scale=x_scale)
    dof = max(len(y) - len(p0), 1)
    chi2 = np.sum(res.fun**2)/dof
    cov = np.linalg.pinv(res.jac.T @ res.jac)*max(chi2, 1.0)
    std = np.sqrt(np.diag(cov))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov/np.outer(std, std)

    return SpectrumFit(res.x, std, corr, chi2, model(res.x), res.nfev)
