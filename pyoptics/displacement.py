"""Displacement interferometry and grating encoders: how a stage knows where
it is.

A wafer stage, a coordinate measuring machine or a machine tool measures
its position with light in one of two ways:

- a **displacement interferometer** counts fringes of a laser beam
  reflected by a mirror on the moving part. The phase grows by
  2 pi n passes x/lambda for a displacement x (`phase_from_displacement()`,
  `displacement_from_phase()`): passes = 2 for a retroreflector (linear
  interferometer), 4 for a plane mirror interferometer. The scale is the
  wavelength in air, so the refractive index n of the air along the beam
  enters directly.
- a **grating encoder** reads the position of a grating against a read
  head. The +1 and -1 diffraction orders pick up the phases +-2 pi x/p,
  and their interference gives 4 pi x/p (`encoder_phase()`), twice that
  for a double pass head. The scale is the grating period p, and the beam
  paths are millimetres short.

Homodyne interferometers measure two signals in quadrature, cos phi and
sin phi (`quadrature_signals()`). Offsets, unequal gains and a quadrature
angle error turn the circle of (I, Q) into an ellipse and the phase into
phi plus a periodic error; Heydemann's correction fits the ellipse and
undoes it (`heydemann_fit()`, `heydemann_correct()`).

Heterodyne interferometers use two optical frequencies f1, f2 in
orthogonal polarizations (a Zeeman laser, or an acousto-optic shifter).
Measurement and reference beams beat at the split frequency f1 - f2, and
the displacement appears as a phase of that beat, which a phase meter
reads against a reference beat. Polarization leakage, light of the wrong
frequency in either arm, adds the periodic nonlinearity of
`heterodyne_phase()`: an error of the order of eps lambda/(2 pi passes)
that repeats with every fringe. The Doppler shift passes n v/lambda must
stay below the split frequency (`max_velocity()`).

The refractive index of air changes with temperature, pressure and
humidity (`air_index_sensitivity()`, from `adc.edlen_index()`): about
-0.9 ppm per kelvin and 2.7 ppm per kPa at 633 nm, nanometres per
millikelvin over a path of a metre. Temperature fluctuations along the
beam add noise that grows with the square root of the path
(`air_path_noise()`).

Two geometric errors matter for any of them: the Abbe error, offset times
tilt, when the measuring axis does not pass through the point of interest
(`abbe_error()`), and the cosine error of a beam that is not parallel to
the motion (`cosine_error()`).

Conventions: lengths in metres unless stated, phases in radians, the
wavelength in vacuum.

References
----------
N. Bobroff, "Recent advances in displacement measuring interferometry",
Meas. Sci. Technol. 4, 907-926 (1993).

P. L. M. Heydemann, "Determination and correction of quadrature fringe
measurement errors in interferometers", Appl. Opt. 20, 3382-3384 (1981).

W. Hou and G. Wilkening, "Investigation and compensation of the
nonlinearity of heterodyne interferometers", Precis. Eng. 14, 91-98
(1992).

C. M. Wu and R. D. Deslattes, "Analytical modeling of the periodic
nonlinearity in heterodyne interferometry", Appl. Opt. 37, 6696-6700
(1998).

G. Bönsch and E. Potulski, "Measurement of the refractive index of air and
comparison with modified Edlén's formulae", Metrologia 35, 133-139 (1998).

A. Teimel, "Technology and applications of grating interferometers in
high-precision measurement", Precis. Eng. 14, 147-154 (1992).

W. Gao, S. W. Kim, H. Bosse, H. Haitjema, Y. L. Chen, X. D. Lu, W. Knapp,
A. Weckenmann, W. T. Estler and H. Kunzmann, "Measurement technologies for
precision positioning", CIRP Ann. 64, 773-796 (2015).
"""

import numpy as np

from .adc import edlen_index

__all__ = ["phase_from_displacement", "displacement_from_phase", "encoder_phase",
           "encoder_displacement", "quadrature_signals", "heydemann_fit", "heydemann_correct",
           "heterodyne_phase", "periodic_error", "max_velocity", "air_index_sensitivity",
           "air_path_noise", "abbe_error", "cosine_error"]


def phase_from_displacement(x, wavelength, passes=2, n=1.0):
    """Interferometer phase 2 pi n passes x/wavelength of a displacement x.

    Parameters
    ----------
    x : number or array
        Displacement (same unit as the wavelength).
    wavelength : number
        Vacuum wavelength in m.
    passes : int, optional
        2 for a linear (retroreflector) interferometer, 4 for a plane
        mirror interferometer.
    n : number, optional
        Refractive index of the medium in the measurement path.

    Returns
    -------
    phi : number or array
    """

    return 2*np.pi*n*passes*np.asarray(x, float)/wavelength


def displacement_from_phase(phi, wavelength, passes=2, n=1.0):
    """Displacement from an (unwrapped) interferometer phase; the inverse of
    `phase_from_displacement()`.

    Parameters
    ----------
    phi : number or array
    wavelength : number
        Vacuum wavelength in m.
    passes : int, optional
    n : number, optional

    Returns
    -------
    x : number or array
    """

    return np.asarray(phi, float)*wavelength/(2*np.pi*n*passes)


def encoder_phase(x, period, passes=1):
    """Phase of a grating encoder that interferes the +1 and -1 orders:
    4 pi passes x/period.

    Parameters
    ----------
    x : number or array
        Displacement of the grating along its grating vector.
    period : number
        Grating period.
    passes : int, optional
        1 for a single diffraction at the scale, 2 for a double pass read
        head.

    Returns
    -------
    phi : number or array
    """

    return 4*np.pi*passes*np.asarray(x, float)/period


def encoder_displacement(phi, period, passes=1):
    """Displacement from an encoder phase; the inverse of `encoder_phase()`.

    Parameters
    ----------
    phi : number or array
    period : number
    passes : int, optional

    Returns
    -------
    x : number or array
    """

    return np.asarray(phi, float)*period/(4*np.pi*passes)


def quadrature_signals(phi, offsets=(0.0, 0.0), gain=1.0, quadrature_error=0.0, noise=0.0, rng=None):
    """The two signals of a homodyne interferometer or an encoder,
    I = p + cos(phi) and Q = q + gain sin(phi + quadrature_error).

    Parameters
    ----------
    phi : array
        True phase.
    offsets : (number, number), optional
        Offsets p, q (in units of the I amplitude).
    gain : number, optional
        Amplitude of Q relative to I.
    quadrature_error : number, optional
        Departure of the phase difference from 90 degrees (radians).
    noise : number, optional
        Standard deviation of additive Gaussian noise on both signals.
    rng : numpy Generator, optional

    Returns
    -------
    I, Q : arrays
    """

    phi = np.asarray(phi, float)
    rng = np.random.default_rng(rng)
    I = offsets[0] + np.cos(phi)
    Q = offsets[1] + gain*np.sin(phi + quadrature_error)
    if noise:
        I = I + noise*rng.standard_normal(phi.shape)
        Q = Q + noise*rng.standard_normal(phi.shape)
    return I, Q


def heydemann_fit(I, Q):
    """Fit the ellipse of a pair of quadrature signals (Heydemann 1981).

    The conic A I^2 + B Q^2 + C I Q + D I + E Q = 1 is fitted by linear
    least squares, and its coefficients are turned into the offsets, the
    gain ratio and the quadrature error of `quadrature_signals()`. The
    samples are centred and scaled for the fit, so the offsets may be of
    any size (raw photodiode signals never change sign).

    Parameters
    ----------
    I, Q : arrays
        Samples covering a good part of the ellipse.

    Returns
    -------
    params : dict
        "offsets" (p, q), "gain" r and "quadrature_error" alpha.
    """

    I = np.ravel(np.asarray(I, float))
    Q = np.ravel(np.asarray(Q, float))
    # the mean lies inside the ellipse; with the origin outside it the
    # conic normalized to 1 has A, B < 0, with the origin on it none exists
    I_m, Q_m = np.mean(I), np.mean(Q)
    scale = np.sqrt(np.var(I) + np.var(Q))
    I, Q = (I - I_m)/scale, (Q - Q_m)/scale
    M = np.column_stack([I**2, Q**2, I*Q, I, Q])
    A, B, C, D, E = np.linalg.lstsq(M, np.ones_like(I), rcond=None)[0]
    alpha = np.arcsin(-C/(2*np.sqrt(A*B)))
    r = np.sqrt(A/B)
    p = (2*B*D - E*C)/(C**2 - 4*A*B)
    q = (2*A*E - D*C)/(C**2 - 4*A*B)
    return {"offsets": (I_m + scale*p, Q_m + scale*q), "gain": r, "quadrature_error": alpha}


def heydemann_correct(I, Q, params):
    """Corrected phase from quadrature signals and the parameters of
    `heydemann_fit()`.

    Parameters
    ----------
    I, Q : arrays
    params : dict
        From `heydemann_fit()`.

    Returns
    -------
    phi : array
        Wrapped phase in (-pi, pi].
    """

    p, q = params["offsets"]
    r, alpha = params["gain"], params["quadrature_error"]
    c = np.asarray(I, float) - p
    s = ((np.asarray(Q, float) - q)/r - c*np.sin(alpha))/np.cos(alpha)
    return np.arctan2(s, c)


def heterodyne_phase(phi, leak_measurement=0.0, leak_reference=0.0):
    """Phase that a heterodyne phase meter reads when light of the wrong
    frequency leaks into the arms.

    The measurement arm carries f1 with the phase phi and a fraction
    `leak_measurement` (field amplitude) of f2, which picks up phi as
    well; the reference arm carries f2 and a fraction `leak_reference` of
    f1. The beat at f1 - f2 has the phase

        arg[(exp(i phi) + eps_r) (1 + eps_m exp(i phi))^*]
          = phi + arg[1 + (eps_r + eps_m^*) exp(-i phi) + eps_r eps_m^* exp(-2 i phi)],

    which deviates from phi by a first order error, of amplitude about
    abs(eps_r + eps_m^*) and one period per fringe, and a much smaller second
    order error with two periods per fringe. Leakages of opposite phase
    cancel the first order term and leave the second.

    Parameters
    ----------
    phi : array
        True phase.
    leak_measurement, leak_reference : complex, optional
        Leakage field amplitudes.

    Returns
    -------
    phase : array
        Measured phase, unwrapped like phi.
    """

    phi = np.asarray(phi, float)
    a1 = np.exp(1j*phi) + leak_reference
    a2 = 1 + leak_measurement*np.exp(1j*phi)
    return phi + np.angle(a1*np.conj(a2)*np.exp(-1j*phi))


def periodic_error(measured, true):
    """Peak-to-valley/2 and rms of the periodic error, measured minus true phase.

    Parameters
    ----------
    measured, true : arrays
        Phases (any unit).

    Returns
    -------
    amplitude, rms : numbers
    """

    d = np.asarray(measured, float) - np.asarray(true, float)
    d = d - d.mean()
    return 0.5*(d.max() - d.min()), np.sqrt(np.mean(d**2))


def max_velocity(split_frequency, wavelength, passes=2, n=1.0):
    """Highest velocity a heterodyne interferometer can follow: the Doppler
    shift passes n v/wavelength must stay below the split frequency.

    Parameters
    ----------
    split_frequency : number
        f1 - f2 (Hz).
    wavelength : number
        Vacuum wavelength (m).
    passes : int, optional
    n : number, optional

    Returns
    -------
    v : number
        Velocity (m/s).
    """

    return split_frequency*wavelength/(passes*n)


def air_index_sensitivity(wavelength_nm=632.99, t=20.0, p=101325.0, f=1000.0):
    """The refractive index of air (Edlén after Birch and Downs, via
    `adc.edlen_index()`) and its derivatives with respect to temperature,
    pressure and water vapour pressure.

    Parameters
    ----------
    wavelength_nm : number, optional
        Vacuum wavelength (nm).
    t : number, optional
        Temperature (degrees C).
    p : number, optional
        Pressure (Pa).
    f : number, optional
        Partial pressure of water vapour (Pa).

    Returns
    -------
    sens : dict
        "n", "dn_dT" (1/K), "dn_dp" (1/Pa) and "dn_df" (1/Pa).
    """

    h_t, h_p = 1e-3, 1.0
    return {"n": edlen_index(wavelength_nm, t, p, f),
            "dn_dT": (edlen_index(wavelength_nm, t + h_t, p, f) - edlen_index(wavelength_nm, t - h_t, p, f))/(2*h_t),
            "dn_dp": (edlen_index(wavelength_nm, t, p + h_p, f) - edlen_index(wavelength_nm, t, p - h_p, f))/(2*h_p),
            "dn_df": (edlen_index(wavelength_nm, t, p, f + h_p) - edlen_index(wavelength_nm, t, p, f - h_p))/(2*h_p)}


def air_path_noise(length, sigma_T, correlation_length, dn_dT=-0.93e-6, n_samples=1, rng=None):
    """Optical path errors of a beam through air with temperature
    fluctuations.

    The temperature along the beam is a Gaussian random process with the
    standard deviation sigma_T and an exponential correlation of length
    `correlation_length`. The optical path error dn_dT times the integral
    of the temperature along the path has, for paths much longer than the
    correlation length, the standard deviation
    abs(dn_dT) sigma_T sqrt(2 length correlation_length): it grows with the
    square root of the path.

    Parameters
    ----------
    length : number
        Path length in air (m).
    sigma_T : number
        Standard deviation of the temperature (K).
    correlation_length : number
        Correlation length of the temperature (m).
    dn_dT : number, optional
        Temperature coefficient of the index (1/K).
    n_samples : int, optional
        Number of independent paths to draw.
    rng : numpy Generator, optional

    Returns
    -------
    errors : array
        Optical path errors (m), one per sample.
    sigma : number
        The analytic standard deviation for comparison.
    """

    rng = np.random.default_rng(rng)
    dz = correlation_length/20
    N = max(int(np.ceil(length/dz)), 2)
    dz = length/N
    a = np.exp(-dz/correlation_length)
    T = np.empty((n_samples, N))
    T[:, 0] = sigma_T*rng.standard_normal(n_samples)
    w = sigma_T*np.sqrt(1 - a**2)
    for k in range(1, N):
        T[:, k] = a*T[:, k - 1] + w*rng.standard_normal(n_samples)
    errors = dn_dT*T.sum(axis=1)*dz
    L, lc = length, correlation_length
    var = 2*sigma_T**2*lc*(L - lc*(1 - np.exp(-L/lc)))
    return errors, abs(dn_dT)*np.sqrt(var)


def abbe_error(offset, tilt):
    """Abbe error: the displacement error offset*tan(tilt) of a measuring
    axis that misses the point of interest by `offset` while the part
    tilts by `tilt` (radians).

    Parameters
    ----------
    offset : number or array
    tilt : number or array

    Returns
    -------
    error : number or array
    """

    return np.asarray(offset, float)*np.tan(tilt)


def cosine_error(x, angle):
    """Cosine error x (1 - cos(angle)) of a measuring beam inclined by
    `angle` (radians) to the motion: the measured displacement is too
    short by this amount.

    Parameters
    ----------
    x : number or array
        Displacement.
    angle : number

    Returns
    -------
    error : number or array
    """

    return np.asarray(x, float)*(1 - np.cos(angle))
