"""Optical gyroscopes: rotation measured by the Sagnac effect.

Two waves run around the same loop in opposite directions. If the loop turns
while they are on their way, the one that runs with the rotation has the
longer way to the point where they meet. Their phase difference

    phi = 8 pi N A.Omega/(wavelength c)

depends on the enclosed area A (N turns) and the rotation rate Omega along its
normal, not on the centre of the rotation, the shape of the loop, or a glass
that fills it.

- `sagnac_phase()`, `rate_from_phase()`, `earth_rate()`.
- Fibre gyroscope (interferometer, `FibreGyro`): the phase of a long coil,
  the phase modulation that makes the cosine sensitive at zero rate
  (`modulated_signal()`, `demodulate()`), the noise by the photons
  (`angle_random_walk()`) and the best length (`best_length()`).
- Ring laser gyroscope (`RingLaserGyro`): in a laser the two waves differ in
  frequency by 4 A.Omega/(wavelength P), P the perimeter. Scattering at the
  mirrors couples them and locks them together at low rates (Adler's
  equation); mechanical dither gets around it (`locked_beat()`,
  `simulate_beat()`).
- `allan_deviation()` tells white noise from drift.

SI units: m, s, rad, W; rotation rates in rad/s (`EARTH_RATE`), 1 deg/h =
4.848e-6 rad/s (`DEG_PER_HOUR`).

Notebook 940 (optical gyroscopes).

References
----------
G. Sagnac, "L'ether lumineux demontre par l'effet du vent relatif d'ether
dans un interferometre en rotation uniforme", C. R. Acad. Sci. 157, 708-710
(1913).

A. A. Michelson, H. G. Gale and F. Pearson, "The effect of the Earth's rotation
on the velocity of light, II", Astrophys. J. 61, 140-145 (1925).

E. J. Post, "Sagnac effect", Rev. Mod. Phys. 39, 475-493 (1967).

W. W. Chow et al., "The ring laser gyro", Rev. Mod. Phys. 57, 61-104 (1985).

H. C. Lefevre, "The Fiber-Optic Gyroscope", 3rd ed., Artech House (2022).
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import jv


__all__ = ["C", "EARTH_RATE", "DEG_PER_HOUR", "sagnac_phase", "rate_from_phase", "earth_rate", "modulated_signal",
           "demodulate", "FibreGyro", "RingLaserGyro", "allan_deviation"]

C = 299792458.0
#: Rotation rate of the Earth against the stars [rad/s], 15.04 deg/h.
EARTH_RATE = 7.292115e-5
DEG_PER_HOUR = np.pi/180/3600


def sagnac_phase(area, rate, wavelength, turns=1):
    """Phase difference of two waves that run around a loop in opposite
    directions, 8 pi N A Omega/(wavelength c).

    Parameters
    ----------
    area : number
        Area of the loop [m^2], projected on the plane of the rotation.
    rate : number or array
        Rotation rate [rad/s] along the normal.
    wavelength : number
        In vacuum [m].
    turns : number, optional

    Returns
    -------
    number or array
        [rad]
    """

    return 8*np.pi*turns*area*np.asarray(rate)/(wavelength*C)


def rate_from_phase(phase, area, wavelength, turns=1):
    """Inverse of `sagnac_phase()`.

    Parameters
    ----------
    phase : number or array
    area, wavelength, turns :
        See `sagnac_phase()`.

    Returns
    -------
    number or array
        [rad/s]
    """

    return np.asarray(phase)*wavelength*C/(8*np.pi*turns*area)


def earth_rate(latitude, normal="up", azimuth=0.0):
    """Part of the Earth's rotation that a gyroscope sees.

    Parameters
    ----------
    latitude : number or array
        [rad]
    normal : {"up", "horizontal"}, optional
        Direction of the sensitive axis.
    azimuth : number, optional
        Direction of a horizontal axis from north [rad].

    Returns
    -------
    number or array
        [rad/s]. A horizontal axis that is turned finds north where the rate
        is largest (gyrocompass).
    """

    if normal == "up":
        return EARTH_RATE*np.sin(latitude)
    if normal == "horizontal":
        return EARTH_RATE*np.cos(latitude)*np.cos(azimuth)
    raise ValueError("normal is 'up' or 'horizontal'")


def modulated_signal(phase, depth, t, frequency, power=1.0, contrast=1.0):
    """Power at the detector of an interferometer whose phase difference is
    modulated by depth sin(2 pi f t):
    ``P/2 (1 + V cos(phase + depth sin(2 pi f t)))``.

    Parameters
    ----------
    phase : number or array
        Sagnac phase [rad].
    depth : number
        Amplitude of the modulated phase difference [rad].
    t : array
        [s]
    frequency : number
        [Hz]
    power, contrast : numbers, optional
        Largest power [W] and fringe contrast.

    Returns
    -------
    array
        [W]
    """

    return 0.5*power*(1 + contrast*np.cos(phase + depth*np.sin(2*np.pi*frequency*np.asarray(t))))


def demodulate(signal, t, frequency, depth):
    """Phase from the first and second harmonic of `modulated_signal()`:
    S_1 = -P V J_1(depth) sin(phase), S_2 = P V J_2(depth) cos(phase).

    Parameters
    ----------
    signal, t : arrays
        Whole periods of the modulation, evenly sampled.
    frequency, depth : numbers
        Of the modulation.

    Returns
    -------
    number
        [rad], between -pi and pi; power and contrast drop out.
    """

    w = 2*np.pi*frequency*np.asarray(t)
    s1, s2 = 2*np.mean(signal*np.sin(w)), 2*np.mean(signal*np.cos(2*w))

    return float(np.arctan2(-s1/jv(1, depth), s2/jv(2, depth)))


@dataclass
class FibreGyro:
    """Fibre-optic gyroscope: an interferometer with a coil.

    Attributes
    ----------
    length : number
        Of the fibre [m].
    diameter : number
        Of the coil [m].
    wavelength : number, optional
        [m]
    power : number, optional
        Largest power on the detector without the loss of the coil [W].
    attenuation : number, optional
        Of the fibre [dB/km].
    n : number, optional
        Group index of the fibre.
    efficiency : number, optional
        Quantum efficiency of the detector.
    """

    length: float
    diameter: float
    wavelength: float = 1550e-9
    power: float = 100e-6
    attenuation: float = 0.5
    n: float = 1.468
    efficiency: float = 0.8

    @property
    def scale(self):
        """Phase per rate [rad/(rad/s)], 2 pi L D/(wavelength c).

        Returns
        -------
        number
        """

        return 2*np.pi*self.length*self.diameter/(self.wavelength*C)

    @property
    def transit_time(self):
        """Time of the light in the coil [s]. The modulation works best at the
        frequency 1/(2 tau), the eigenfrequency of the coil.

        Returns
        -------
        number
        """

        return self.n*self.length/C

    @property
    def unambiguous_rate(self):
        """Rate at which the phase reaches pi [rad/s].

        Returns
        -------
        number
        """

        return np.pi/self.scale

    @property
    def detected_power(self):
        """Largest power on the detector with the loss of the coil [W].

        Returns
        -------
        number
        """

        return self.power*10**(-0.1*self.attenuation*self.length/1e3)

    def angle_random_walk(self, bias=np.pi/2):
        """Noise by the counting of photons, for a phase bias between the
        two halves of a square modulation.

        Parameters
        ----------
        bias : number, optional
            [rad]. Near pi the signal per phase falls more slowly than the noise.

        Returns
        -------
        number
            Standard deviation of the rate after the time T is this over sqrt(T)
            [rad/s*sqrt(s) = rad/sqrt(s)].
        """

        photon = 6.62607015e-34*C/self.wavelength
        P = self.detected_power
        slope = 0.5*P*np.sin(bias)
        mean = 0.5*P*(1 + np.cos(bias))

        return np.sqrt(mean*photon/self.efficiency)/slope/self.scale

    def best_length(self):
        """Length with the least photon noise for the given loss [m]: a longer
        coil has more phase but less light, noise ~ exp(a L/2)/L, so L = 2/a.

        Returns
        -------
        number
        """

        return 2e4/(self.attenuation*np.log(10))


@dataclass
class RingLaserGyro:
    """Ring laser gyroscope.

    Attributes
    ----------
    area, perimeter : numbers
        Of the light path [m^2], [m].
    wavelength : number, optional
        [m]
    lock_in : number, optional
        Rate below which the two waves lock [rad/s].
    """

    area: float
    perimeter: float
    wavelength: float = 632.8e-9
    lock_in: float = 0.0

    @classmethod
    def triangle(cls, side, **kwargs):
        """Equilateral triangle.

        Parameters
        ----------
        side : number
            [m]
        **kwargs
            wavelength, lock_in.

        Returns
        -------
        RingLaserGyro
        """

        return cls(np.sqrt(3)/4*side**2, 3*side, **kwargs)

    @classmethod
    def square(cls, side, **kwargs):
        """Square.

        Parameters
        ----------
        side : number
            [m]
        **kwargs
            wavelength, lock_in.

        Returns
        -------
        RingLaserGyro
        """

        return cls(side**2, 4*side, **kwargs)

    @property
    def scale(self):
        """Beat frequency per rate [Hz/(rad/s)], 4 A/(wavelength P). The number of
        fringes per radian of turned angle.

        Returns
        -------
        number
        """

        return 4*self.area/(self.wavelength*self.perimeter)

    def beat(self, rate):
        """Beat frequency without locking [Hz].

        Parameters
        ----------
        rate : number or array
            [rad/s]

        Returns
        -------
        number or array
        """

        return self.scale*np.asarray(rate)

    def locked_beat(self, rate):
        """Mean beat frequency with locking: 0 below the lock-in rate, then
        scale sign(rate) sqrt(rate^2 - lock_in^2).

        Parameters
        ----------
        rate : number or array
            [rad/s]

        Returns
        -------
        number or array
            [Hz]
        """

        rate = np.asarray(rate, dtype=float)

        return self.scale*np.sign(rate)*np.sqrt(np.maximum(rate**2 - self.lock_in**2, 0.0))

    def simulate_beat(self, rate, duration, dither=0.0, dither_frequency=400.0, *, noise=0.0, steps_per_period=200,
                      rng=None):
        """Phase of the beat from Adler's equation,
        d psi/dt = 2 pi scale (rate + dither sin(2 pi f t) - lock_in sin(psi)).

        Parameters
        ----------
        rate : number or array
            True rates [rad/s], solved together.
        duration : number
            [s], rounded to whole periods of the dither.
        dither : number, optional
            Amplitude of the dithered rate [rad/s].
        dither_frequency : number, optional
            [Hz]
        noise : number, optional
            Relative random change of the dither amplitude from period to period,
            which breaks the locking that returns at the zero crossings.
        steps_per_period : int, optional
            Runge-Kutta steps per period of the dither.
        rng : numpy.random.Generator, optional

        Returns
        -------
        array
            Mean beat frequency over the duration over the scale: the rate that the
            gyroscope reports [rad/s].
        """

        rng = np.random.default_rng(0) if rng is None else rng
        rate = np.atleast_1d(np.asarray(rate, dtype=float))
        periods = max(1, int(round(duration*dither_frequency)))
        h = 1/(dither_frequency*steps_per_period)
        k = 2*np.pi*self.scale
        psi = np.zeros(len(rate))

        def slope(p, s, a):
            return k*(rate + a*s - self.lock_in*np.sin(p))

        sine = np.sin(np.pi*np.arange(2*steps_per_period + 1)/steps_per_period)
        for _ in range(periods):
            a = dither*(1 + noise*rng.standard_normal())
            for i in range(steps_per_period):
                s0, s1, s2 = sine[2*i:2*i + 3]
                k1 = slope(psi, s0, a)
                k2 = slope(psi + 0.5*h*k1, s1, a)
                k3 = slope(psi + 0.5*h*k2, s1, a)
                k4 = slope(psi + h*k3, s2, a)
                psi = psi + h/6*(k1 + 2*k2 + 2*k3 + k4)

        return psi/(k*periods/dither_frequency)

    def quantum_random_walk(self, loss, power):
        """Smallest angle random walk, by the spontaneous emission of the laser
        (Schawlow-Townes width of the two modes).

        Parameters
        ----------
        loss : number
            Of the ring per round trip (all mirrors together).
        power : number
            Lost by each wave in the ring [W].

        Returns
        -------
        number
            [rad/sqrt(s)]; standard deviation of the rate after T over sqrt(T).
        """

        photon = 6.62607015e-34*C/self.wavelength
        rate = loss*C/self.perimeter                    # of the energy in the ring [1/s]

        return rate*self.wavelength*self.perimeter/(8*np.pi*self.area)*np.sqrt(2*photon/power)


def allan_deviation(rate, dt, n_points=25):
    """Allan deviation of a rate signal (overlapping).

    Falls as 1/sqrt(tau) for white noise, is flat for a flicker of the bias and rises
    for drift.

    Parameters
    ----------
    rate : array
        Samples.
    dt : number
        Time between samples.
    n_points : int, optional
        Averaging times, spread logarithmically.

    Returns
    -------
    tau, deviation : arrays
    """

    rate = np.asarray(rate, dtype=float)
    N = len(rate)
    theta = np.concatenate([[0.0], np.cumsum(rate)*dt])
    m = np.unique(np.geomspace(1, N//3, n_points).astype(int))
    sigma = [np.sqrt(np.mean((theta[2*k:] - 2*theta[k:-k] + theta[:-2*k])**2)/2)/(k*dt) for k in m]

    return m*dt, np.array(sigma)
