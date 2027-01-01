import numpy as np
import pytest

from pyoptics import gyroscopes as gy


def test_michelson_gale_and_the_large_ring():
    """Clearing 1925: 0.236 fringes expected (0.230 measured); G ring, Wettzell: 348.5 Hz."""

    area = 2010*0.3048*1113*0.3048
    phase = gy.sagnac_phase(area, gy.earth_rate(np.radians(41.77)), 570e-9)
    assert phase/(2*np.pi) == pytest.approx(0.236, abs=0.003)
    assert gy.rate_from_phase(phase, area, 570e-9) == pytest.approx(gy.earth_rate(np.radians(41.77)))
    ring = gy.RingLaserGyro.square(4.0)
    assert ring.beat(gy.earth_rate(np.radians(49.144))) == pytest.approx(348.5, abs=0.5)


def test_demodulation():
    t = np.arange(1000)/1000*1e-4
    for phase in (-2.5, 0.0, 1e-4, 0.7):
        s = gy.modulated_signal(phase, 1.8, t, 1e5, power=3.0, contrast=0.6)
        assert gy.demodulate(s, t, 1e5, 1.8) == pytest.approx(phase, abs=1e-9)


def test_lock_in():
    unit = gy.DEG_PER_HOUR
    ring = gy.RingLaserGyro.triangle(0.1, lock_in=3000*unit)
    rate = np.array([1000.0, 3500.0, 6000.0])*unit
    got = ring.simulate_beat(rate, 1.0)
    assert got == pytest.approx(ring.locked_beat(rate)/ring.scale, abs=5*unit)
    assert np.all(ring.locked_beat(-rate) == -ring.locked_beat(rate))


def test_dither_lets_small_rates_through():
    unit = gy.DEG_PER_HOUR
    ring = gy.RingLaserGyro.triangle(0.1, lock_in=100*unit)
    assert ring.locked_beat(50*unit) == 0
    got = ring.simulate_beat(50*unit, 1.0, dither=np.radians(100), noise=0.05)[0]
    assert got == pytest.approx(50*unit, rel=0.1)


def test_fibre_gyro_noise():
    """Photon noise against a simulation of counts; the best length is a minimum."""

    g = gy.FibreGyro(1000.0, 0.1)
    photon = 6.62607015e-34*gy.C/g.wavelength
    counts = 0.5*g.detected_power/photon*g.efficiency          # per second at the bias pi/2
    assert g.angle_random_walk() == pytest.approx(1/np.sqrt(counts)/g.scale)
    L = g.best_length()
    w = [gy.FibreGyro(v, 0.1).angle_random_walk() for v in (0.9*L, L, 1.1*L)]
    assert w[1] < min(w[0], w[2])


def test_allan_deviation():
    rng = np.random.default_rng(2)
    tau, s = gy.allan_deviation(rng.standard_normal(20000), 0.01)
    assert s[0] == pytest.approx(1.0, rel=0.03)
    assert s[:12] == pytest.approx(np.sqrt(0.01/tau[:12]), rel=0.1)
    tau, s = gy.allan_deviation(3.0*np.arange(1000)*0.1, 0.1)   # a drift rises as rate tau/sqrt(2)
    assert s == pytest.approx(3.0*tau/np.sqrt(2))
