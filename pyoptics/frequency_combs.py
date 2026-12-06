"""Optical frequency combs: the comb equation, the carrier-envelope offset,
f-2f self-referencing, absolute frequency measurement and the noise of the
comb modes.

A mode-locked laser emits a train of pulses at the repetition rate f_rep.
From pulse to pulse the carrier slips against the envelope by the phase
Delta phi, because the phase and group velocities in the cavity differ
(`cavity_phase_slip()`). The spectrum of the train is a comb of sharp
lines at

    f_n = n f_rep + f_ceo,    f_ceo = f_rep Delta phi/(2 pi) (mod f_rep)

(`mode_frequencies()`, `ceo_frequency()`, `ceo_phase_slip()`).
`pulse_train()` synthesizes such a train for illustrations, in scaled
units.

f_rep is counted directly with a photodiode; f_ceo is measured by
self-referencing. If the spectrum spans an octave, the frequency doubled
mode n, 2 n f_rep + 2 f_ceo, beats with mode 2n at f_ceo
(`f2f_beat_frequencies()` lists all beat notes of the f-2f photodiode).
With both locked to a radio frequency reference every mode is known
absolutely, and the beat f_b of a laser with its nearest mode gives the
laser frequency once the mode number n and the sign of the beat are found
(`identify_mode()`).

A change of a control parameter (cavity length, pump power) moves f_rep
and f_ceo together; the comb then breathes about a fixed point
(`fixed_point()`). `phase_noise_scaling()` gives the factor (n)**2 by
which the phase noise power of f_rep is multiplied into an optical mode,
or divided when an optical reference stabilizes the comb.

Units: frequencies in Hz, lengths in m unless stated otherwise.

References
----------
T. Udem, R. Holzwarth and T. W. Hänsch, "Optical frequency metrology",
Nature 416, 233 (2002).

D. J. Jones, S. A. Diddams, J. K. Ranka, A. Stentz, R. S. Windeler,
J. L. Hall and S. T. Cundiff, "Carrier-envelope phase control of
femtosecond mode-locked lasers and direct optical frequency synthesis",
Science 288, 635 (2000).

H. R. Telle, G. Steinmeyer, A. E. Dunlop, J. Stenger, D. H. Sutter and
U. Keller, "Carrier-envelope offset phase control: a novel concept for
absolute optical frequency measurement and ultrashort pulse generation",
Appl. Phys. B 69, 327 (1999).

N. R. Newbury and W. C. Swann, "Low-noise fiber-laser frequency combs",
J. Opt. Soc. Am. B 24, 1756 (2007).

S. T. Cundiff and J. Ye, "Colloquium: femtosecond optical frequency
combs", Rev. Mod. Phys. 75, 325 (2003).
"""

import numpy as np

__all__ = ["C", "mode_frequencies", "ceo_frequency", "ceo_phase_slip", "cavity_phase_slip", "pulse_train",
           "f2f_beat_frequencies", "identify_mode", "fixed_point", "phase_noise_scaling"]

C = 299792458.0
"""Speed of light (m/s)."""


def mode_frequencies(n, f_rep, f_ceo):
    """Frequencies n f_rep + f_ceo of the comb modes n."""

    return np.asarray(n)*f_rep + f_ceo


def ceo_frequency(f_rep, phase_slip):
    """Offset frequency f_rep Delta phi/(2 pi), reduced to [0, f_rep), from the
    carrier-envelope phase slip per round trip Delta phi (rad)."""

    return np.mod(np.asarray(phase_slip)/(2*np.pi), 1.0)*f_rep


def ceo_phase_slip(f_rep, f_ceo):
    """Carrier-envelope phase slip 2 pi f_ceo/f_rep per pulse, in [0, 2 pi)."""

    return np.mod(2*np.pi*np.asarray(f_ceo)/f_rep, 2*np.pi)


def cavity_phase_slip(length, n_phase, n_group, wavelength):
    """Carrier-envelope phase slip 2 pi L (n_g - n)/lambda (rad) of a pulse
    passing a length L of material with the phase index n and the group
    index n_g at the vacuum wavelength lambda (L and lambda in the same
    unit), the difference of group and phase delay times omega."""

    return 2*np.pi*np.asarray(length)*(np.asarray(n_group) - np.asarray(n_phase))/wavelength


def pulse_train(t, f_rep, f_carrier, duration, phase_slip, n_pulses, first=0):
    """Field of a train of Gaussian pulses with a carrier-envelope phase slip.

    E(t) = sum_k A(t - k T) exp(i 2 pi f_carrier (t - k T)) exp(i k Delta phi),
    k = first .. first + n_pulses - 1, T = 1/f_rep, with the Gaussian
    intensity envelope abs(A)**2 of FWHM `duration`. Its spectrum is a comb
    of lines at m f_rep + f_ceo with f_ceo = `ceo_frequency(f_rep,
    phase_slip)`, under the envelope of the pulse spectrum centred at
    f_carrier. Any consistent units (e.g. f_rep = 1).

    Returns
    -------
    E : complex array, shape of t
    """

    t = np.asarray(t, dtype=float)
    T = 1/f_rep
    E = np.zeros(t.shape, dtype=complex)
    for k in range(first, first + n_pulses):
        s = t - k*T
        E += np.exp(-2*np.log(2)*(s/duration)**2 + 1j*(2*np.pi*f_carrier*s + k*phase_slip))
    return E


def f2f_beat_frequencies(f_rep, f_ceo, f_max):
    """Beat notes below f_max on the photodiode of an f-2f interferometer.

    The doubled comb has its lines at m f_rep + 2 f_ceo, the fundamental at
    m f_rep + f_ceo; their beats lie at abs(k f_rep + f_ceo), the beats
    within each comb at k f_rep.

    Returns
    -------
    ceo : array
        Frequencies of the offset beats, ascending (f_ceo, f_rep - f_ceo,
        f_rep + f_ceo, ...).
    rep : array
        Harmonics k f_rep (k >= 1).
    """

    k = np.arange(-int(f_max/f_rep) - 2, int(f_max/f_rep) + 3)
    ceo = np.unique(np.abs(k*f_rep + f_ceo))
    rep = np.arange(1, int(f_max/f_rep) + 1)*f_rep
    return ceo[ceo < f_max], rep[rep < f_max]


def identify_mode(estimate, f_rep, f_ceo, f_beat):
    """Mode number and sign of a beat note from a coarse estimate of the
    laser frequency (e.g. a wavemeter).

    The laser frequency is nu = n f_rep + f_ceo + s f_beat with s = +1 or
    -1. Returns the candidates (n, s, nu), sorted by their distance from
    the estimate; the first is unique if the estimate is better than
    about f_rep/4 and f_beat is not close to 0 or f_rep/2.

    Returns
    -------
    list of (int, int, float)
    """

    out = []
    for s in (+1, -1):
        n = int(np.round((estimate - f_ceo - s*f_beat)/f_rep))
        for m in (n - 1, n, n + 1):
            out.append((m, s, m*f_rep + f_ceo + s*f_beat))
    out.sort(key=lambda c: abs(c[2] - estimate))
    return out


def fixed_point(f_rep, f_ceo, df_rep, df_ceo):
    """Fixed point of a comb whose f_rep and f_ceo change by df_rep and df_ceo
    with the same control parameter: the mode number n_fix = -df_ceo/df_rep
    that does not move, and its frequency n_fix f_rep + f_ceo.

    Returns
    -------
    n_fix, nu_fix : floats
    """

    n_fix = -df_ceo/df_rep
    return n_fix, n_fix*f_rep + f_ceo


def phase_noise_scaling(nu, f_rep):
    """Factor (nu/f_rep)**2 between the phase noise power spectral densities
    of an optical mode at nu and of the repetition rate (in dB:
    20 log10(nu/f_rep)), for a comb with a stabilized f_ceo."""

    return (np.asarray(nu, dtype=float)/f_rep)**2
