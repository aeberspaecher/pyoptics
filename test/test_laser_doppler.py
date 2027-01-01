import numpy as np
import pytest

from pyoptics import laser_doppler as ld


def test_fringes_and_doppler_shifts_agree():
    """The difference of the two Doppler shifts does not depend on the detector
    and is the passage of the fringes; an index n leaves the spacing."""

    b = ld.DualBeam.from_lens(632.8e-9, 0.05, 0.3, 0.5e-3)
    s, c = np.sin(0.5*b.angle), np.cos(0.5*b.angle)
    v = np.array([2.0, -0.7, 0.4])
    for out in ([0.3, 0.2, 0.9], [0, 0, -1]):
        d = ld.doppler_shift(v, [-s, 0, c], out, b.wavelength) - ld.doppler_shift(v, [s, 0, c], out, b.wavelength)
        assert d == pytest.approx(v[0]/b.fringe_spacing)
    assert ld.DualBeam.from_lens(632.8e-9, 0.05, 0.3, 0.5e-3, n=1.33).fringe_spacing == pytest.approx(b.fringe_spacing)


def test_burst():
    b = ld.DualBeam.from_lens(632.8e-9, 0.05, 0.3, 0.5e-3, shift=2e6)
    t = (np.arange(4096) - 2048)*2e-8
    for v in (-3.0, 0.5, 4.0):
        f = ld.burst_frequency(b.burst(t, [v, 0.3, 0.0]), 2e-8, f_min=5e5)
        assert b.velocity(f) == pytest.approx(v, abs=2e-3)


def test_frequency_bound():
    """A windowless sine in noise: the peak of the periodogram reaches the bound."""

    rng = np.random.default_rng(4)
    n, dt, f, sigma = 256, 1e-6, 123.4e3, 0.3
    t = np.arange(n)*dt
    s = np.cos(2*np.pi*f*t + rng.uniform(0, 2*np.pi, (300, 1))) + sigma*rng.standard_normal((300, n))
    got = ld.burst_frequency(s, dt, pad=16)
    bound = ld.frequency_bound(0.5/sigma**2, n, dt)
    assert got.mean() == pytest.approx(f, abs=5*bound)
    assert 0.85 < got.std()/bound < 1.35


def test_visibility_and_weights():
    b = ld.DualBeam(633e-9, 0.2, 1e-4)
    x = np.linspace(-1, 1, 2001)[1:-1]
    D = 0.7*b.fringe_spacing
    w = np.sqrt(1 - x**2)
    want = np.sum(w*np.cos(np.pi*D/b.fringe_spacing*x))/np.sum(w)
    assert b.visibility(D) == pytest.approx(want, abs=1e-4)
    # particles arrive in proportion to |v|: the weights bring back the mean of the flow
    rng = np.random.default_rng(3)
    v = 1 + 0.25*rng.standard_normal(200000)
    seen = v[rng.random(len(v)) < np.abs(v)/3]
    assert seen.mean() > 1.05
    assert np.sum(ld.transit_weights(seen)*seen) == pytest.approx(1.0, abs=0.01)


def test_vibrometer():
    t = np.arange(20000)/50e6
    x = 30e-9*np.sin(2*np.pi*20e3*t)
    s = ld.vibrometer_signal(t, x, 632.8e-9, 10e6)
    got = ld.demodulate_vibration(s, t, 632.8e-9, 10e6)
    assert np.abs(got - x + x.mean())[200:-200].max() < 0.5e-9


def test_vibrometer_with_much_noise_needs_the_bandwidth():
    t = np.arange(100000)/160e6
    x = 5e-9*np.sin(2*np.pi*8000*t)
    s = ld.vibrometer_signal(t, x, 633e-9, 40e6, contrast=0.5, noise=0.3, rng=np.random.default_rng(1))
    y = ld.demodulate_vibration(s, t, 633e-9, 40e6, bandwidth=80e3)
    assert np.std((y - x)[2000:-2000]) < 2e-9
    assert np.std(ld.demodulate_vibration(s, t, 633e-9, 40e6) - x) > 1e-7


def test_matched_window_reaches_the_bound():
    beam = ld.DualBeam(532e-9, 0.2, 70e-6)
    n, dt, sigma = 1024, 2e-7, 0.3
    t = (np.arange(n) - n/2)*dt
    a = np.exp(-2*(t*np.cos(0.1)/70e-6)**2)
    s = beam.burst(t, 1.0) + sigma*np.random.default_rng(0).standard_normal((400, n))
    bound = np.sqrt(2*sigma**2/np.sum(a**2*t**2))/(2*np.pi)
    f = beam.frequency(1.0)
    plain, best = (np.sqrt(np.mean((ld.burst_frequency(s, dt, f_min=1e5, window=w) - f)**2)) for w in (None, a))
    assert best == pytest.approx(bound, rel=0.15)
    assert plain > 1.5*best
