"""Laser Doppler velocimetry and vibrometry: speeds from the colour shift of
scattered light.

A particle that moves with v scatters light from the direction k1 into k2 with
the frequency shifted by (k2 - k1).v/(2 pi). The shift is some MHz in 5e14 Hz; only
beating with other light shows it.

- Two crossed beams (`DualBeam`): the shifts by the two beams differ by
  f = 2 v sin(theta/2)/wavelength wherever the detector stands. The same follows
  from the fringes in the crossing, spaced by wavelength/(2 sin(theta/2)), which the
  particle crosses. `size()` and `fringes()` describe the crossing volume,
  `burst()` simulates the signal of one particle, `burst_frequency()` evaluates it,
  `frequency_bound()` is the limit that noise sets.
- A frequency shift of one beam (Bragg cell) lets the fringes move and shows the sign of
  the velocity.
- `visibility()`: large particles average over the fringes.
- `transit_weights()` against the velocity bias: fast particles come more often.
- Vibrometer: `vibrometer_signal()` of a heterodyne interferometer and
  `demodulate_vibration()` back to the displacement.

SI units: m, s, Hz.

Notebook 941 (laser Doppler velocimetry).

References
----------
Y. Yeh and H. Z. Cummins, "Localized fluid flow measurements with an He-Ne laser
spectrometer", Appl. Phys. Lett. 4, 176-178 (1964).

H.-E. Albrecht, M. Borys, N. Damaschke and C. Tropea, "Laser Doppler and Phase
Doppler Measurement Techniques", Springer (2003).

D. K. McLaughlin and W. G. Tiederman, "Biasing correction for individual
realization of laser anemometer measurements in turbulent flows", Phys. Fluids
16, 2082-2088 (1973).

D. C. Rife and R. R. Boorstyn, "Single-tone parameter estimation from
discrete-time observations", IEEE Trans. Inf. Theory 20, 591-598 (1974).
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import hilbert
from scipy.special import j1

from .utils import keyword_options


__all__ = ["doppler_shift", "DualBeam", "burst_frequency", "frequency_bound", "transit_weights", "vibrometer_signal",
           "demodulate_vibration"]


def doppler_shift(velocity, k_in, k_out, wavelength):
    """Frequency shift of light scattered by a moving particle (v << c).

    Parameters
    ----------
    velocity : array (3,) or (n, 3)
        [m/s]
    k_in, k_out : arrays (3,)
        Directions of the incident and the scattered light (normalized here).
    wavelength : number
        In the medium [m].

    Returns
    -------
    number or array
        (e_out - e_in).v/wavelength [Hz].
    """

    a, b = (np.asarray(k, dtype=float)/np.linalg.norm(k) for k in (k_in, k_out))

    return np.asarray(velocity, dtype=float) @ (b - a)/wavelength


@dataclass
class DualBeam:
    """Two equal Gaussian beams that cross in their waists.

    The fringes are perpendicular to x, the bisector of the beams is z.

    Attributes
    ----------
    wavelength : number
        In the fluid [m].
    angle : number
        Between the beams [rad].
    waist : number
        Radius (1/e^2) of the beams [m].
    shift : number, optional
        Frequency difference of the beams [Hz]: the fringes run towards -x at
        shift times the fringe spacing.
    """

    wavelength: float
    angle: float
    waist: float
    shift: float = 0.0

    @classmethod
    def from_lens(cls, wavelength, spacing, focal_length, beam_radius, shift=0.0, n=1.0):
        """Two parallel beams focused by a lens, as in most instruments.

        Parameters
        ----------
        wavelength : number
            In vacuum [m].
        spacing : number
            Of the two beams at the lens [m].
        focal_length : number
            [m]
        beam_radius : number
            1/e^2 radius at the lens [m].
        shift : number, optional
            [Hz]
        n : number, optional
            Index of the fluid behind a plane window. It shortens the
            wavelength and flattens the angle, and the fringe spacing stays.

        Returns
        -------
        DualBeam
        """

        s = np.sin(np.arctan(0.5*spacing/focal_length))/n

        return cls(wavelength/n, 2*np.arcsin(s), wavelength*focal_length/(np.pi*beam_radius), shift)

    @property
    def fringe_spacing(self):
        """wavelength/(2 sin(angle/2)) [m]: velocity per frequency.

        Returns
        -------
        number
        """

        return self.wavelength/(2*np.sin(0.5*self.angle))

    def size(self):
        """Full 1/e^2 width of the crossing along x, y, z [m].

        Returns
        -------
        tuple of 3 numbers
        """

        return 2*self.waist/np.cos(0.5*self.angle), 2*self.waist, 2*self.waist/np.sin(0.5*self.angle)

    def fringes(self):
        """Number of fringes across the 1/e^2 width.

        Returns
        -------
        number
        """

        return self.size()[0]/self.fringe_spacing

    def frequency(self, velocity):
        """Signal frequency [Hz] for the velocity component along x; with a shift
        its sign is kept as long as the sum is positive.

        Parameters
        ----------
        velocity : number or array
            [m/s]

        Returns
        -------
        number or array
        """

        return np.abs(self.shift + np.asarray(velocity)/self.fringe_spacing)

    def velocity(self, frequency):
        """Inverse of `frequency()` (for a shift larger than the Doppler frequency).

        Parameters
        ----------
        frequency : number or array
            [Hz]

        Returns
        -------
        number or array
            [m/s]
        """

        return (np.asarray(frequency) - self.shift)*self.fringe_spacing

    def visibility(self, diameter):
        """Contrast of the signal of a sphere that scatters in proportion to the
        light on its cross section: 2 J1(q)/q with q = pi diameter/fringe spacing. Negative:
        bright where the centre is on a dark fringe.

        Parameters
        ----------
        diameter : number or array
            [m]

        Returns
        -------
        number or array
        """

        q = np.maximum(np.pi*np.asarray(diameter, dtype=float)/self.fringe_spacing, 1e-9)

        return 2*j1(q)/q

    def burst(self, t, velocity, offset=(0.0, 0.0), *, t0=0.0, amplitude=1.0, visibility=1.0, phase=0.0):
        """Signal of one particle: fringes under a Gaussian envelope.

        Parameters
        ----------
        t : array
            [s]
        velocity : number or sequence of 3
            (v_x, v_y, v_z) [m/s], a number: v_x alone.
        offset : pair of numbers, optional
            y and z at the time t0 [m].
        t0 : number, optional
            Time of the passage x = 0 [s].
        amplitude : number, optional
            Mean signal in the centre of the crossing.
        visibility : number, optional
        phase : number, optional
            Of the fringes.

        Returns
        -------
        array
        """

        v = np.zeros(3)
        v[:np.size(velocity)] = velocity
        s = np.asarray(t, dtype=float) - t0
        x, y, z = v[0]*s, offset[0] + v[1]*s, offset[1] + v[2]*s
        c, d = np.cos(0.5*self.angle), np.sin(0.5*self.angle)
        I1, I2 = (np.exp(-2*((c*x - q*d*z)**2 + y**2)/self.waist**2) for q in (1, -1))

        return 0.5*amplitude*(I1 + I2 + 2*visibility*np.sqrt(I1*I2)
                              * np.cos(2*np.pi*(x/self.fringe_spacing + self.shift*s) + phase))


def burst_frequency(signal, dt, f_min=0.0, f_max=None, pad=4, window=None):
    """Frequency of a burst: the peak of the spectrum, refined by a parabola
    through the logarithm of three points (exact for a Gaussian envelope).

    Parameters
    ----------
    signal : array (..., n)
    dt : number
        Time between samples [s].
    f_min, f_max : numbers, optional
        Search range [Hz]; f_min keeps the slow envelope out.
    pad : int, optional
        Zero padding factor.
    window : array (n,), optional
        Weights of the samples. With the shape of the envelope of the burst the
        error reaches the Cramer-Rao bound (matched filter); without weights
        the samples before and after the burst only add noise.

    Returns
    -------
    number or array
        [Hz]
    """

    s = np.atleast_2d(signal)
    n = pad*s.shape[-1]
    s = s - s.mean(axis=-1, keepdims=True)
    S = np.abs(np.fft.rfft(s if window is None else s*window, n, axis=-1))**2
    f = np.fft.rfftfreq(n, dt)
    ok = (f >= f_min) & (f <= (f[-1] if f_max is None else f_max))
    k = np.clip(np.argmax(np.where(ok, S, -1.0), axis=-1), 1, len(f) - 2)
    row = np.arange(len(s))
    a, b, c = (np.log(np.maximum(S[row, k + j], 1e-300)) for j in (-1, 0, 1))
    out = f[1]*(k + 0.5*(a - c)/(a - 2*b + c))

    return out if np.ndim(signal) > 1 else float(out[0])


def frequency_bound(snr, n, dt):
    """Smallest standard deviation with which any method can find the frequency
    of a sine in white noise (Cramer-Rao): sqrt(12/(snr n (n^2 - 1)))/(2 pi dt).

    Parameters
    ----------
    snr : number or array
        Power of the sine over the variance of the noise, A^2/(2 sigma^2).
    n : int
        Samples.
    dt : number
        [s]

    Returns
    -------
    number or array
        [Hz]
    """

    return np.sqrt(12/(np.asarray(snr, dtype=float)*n*(n**2 - 1.0)))/(2*np.pi*dt)


def transit_weights(velocity):
    """Weights against the velocity bias: in a uniformly seeded flow the
    number of particles per time grows with the speed, so each counts with its
    transit time, ``1/|v|`` (McLaughlin and Tiederman).

    Parameters
    ----------
    velocity : array (n,) or (n, 3)

    Returns
    -------
    array (n,)
        Normalized to the sum 1.
    """

    v = np.asarray(velocity, dtype=float)
    w = 1/np.maximum(np.abs(v) if v.ndim == 1 else np.linalg.norm(v, axis=1), 1e-12)

    return w/w.sum()


@keyword_options
def vibrometer_signal(t, displacement, wavelength, carrier, *, contrast=1.0, noise=0.0, rng=None):
    """Detector signal of a heterodyne vibrometer: a carrier whose phase is
    4 pi x(t)/wavelength.

    Parameters
    ----------
    t : array
        [s]
    displacement : array
        Towards the instrument [m].
    wavelength, carrier : numbers
        [m], [Hz] (Bragg cell, usually 40 MHz).
    contrast : number, optional
    noise : number, optional
        Standard deviation relative to the mean power.
    rng : numpy.random.Generator, optional

    Returns
    -------
    array
    """

    t = np.asarray(t, dtype=float)
    s = 1 + contrast*np.cos(2*np.pi*carrier*t + 4*np.pi*np.asarray(displacement)/wavelength)
    if noise:
        s = s + noise*(np.random.default_rng() if rng is None else rng).standard_normal(len(t))

    return s


def demodulate_vibration(signal, t, wavelength, carrier, bandwidth=None):
    """Displacement from `vibrometer_signal()`: the phase of the analytic
    signal minus that of the carrier.

    Parameters
    ----------
    signal, t : arrays
    wavelength, carrier : numbers
    bandwidth : number, optional
        Only the signal within carrier +- bandwidth is used [Hz]. This has to
        include the modulation, the highest frequency of the vibration plus the largest
        Doppler shift, and keeps the noise of the rest from causing jumps of the phase.

    Returns
    -------
    array
        [m], zero on average. The first and last few periods of the carrier are
        not exact.
    """

    t = np.asarray(t, dtype=float)
    z = hilbert(signal - np.mean(signal))*np.exp(-2j*np.pi*carrier*t)
    if bandwidth is not None:
        f = np.fft.fftfreq(len(t), t[1] - t[0])
        z = np.fft.ifft(np.fft.fft(z)*(np.abs(f) <= bandwidth))
    phase = np.unwrap(np.angle(z))
    x = phase*wavelength/(4*np.pi)

    return x - x.mean()
