import numpy as np
import pytest

from pyoptics.dipole_emission import DipoleStack, ray_outcoupling


def test_unbounded_medium():
    s = DipoleStack(1.5, [], [], 1.5, 1.5, d_above=50.0, d_below=50.0, wavelength=500.0, n_out=1.5)
    for horizontal in (0.0, 2/3, 1.0):
        c = s.channels(horizontal)
        assert c["total"] == pytest.approx(1.0, abs=1e-5)
        assert c["air"] == pytest.approx(0.5, abs=1e-5)


@pytest.mark.parametrize("d", (30.0, 80.0, 200.0))
def test_perfect_mirror(d):
    """Closed forms of Chance, Prock and Silbey."""

    n, wavelength = 1.7, 520.0
    s = DipoleStack(n, [], [], n, 1e6j, d_above=10.0, d_below=d, wavelength=wavelength, n_out=n)
    x = 4*np.pi*n*d/wavelength
    vertical = 1 - 3*(np.cos(x)/x**2 - np.sin(x)/x**3)
    horizontal = 1 - 1.5*(np.sin(x)/x + np.cos(x)/x**2 - np.sin(x)/x**3)
    assert s.channels(0.0)["total"] == pytest.approx(vertical, rel=1e-4)
    assert s.channels(1.0)["total"] == pytest.approx(horizontal, rel=1e-4)


def test_energy_without_absorption():
    """Slab in glass: what does not leave on the two sides is guided; the same with the slab turned over."""

    films = ([(1.9, 120.0)], [(1.6, 80.0)])
    a = DipoleStack(1.7, *films, 1.5, 1.0, d_above=20.0, d_below=30.0, wavelength=520.0, n_out=1.0)
    c = a.channels()
    assert min(c[k] for k in ("air", "substrate", "absorbed", "guided")) > 0.05
    assert abs(c["plasmon"]) < 1e-6
    assert c["air"] + c["substrate"] == pytest.approx(a.far_field_power(medium="substrate"), rel=1e-4)
    assert c["air"] == pytest.approx(a.far_field_power(), rel=1e-4)
    b = DipoleStack(1.7, films[1], films[0], 1.0, 1.5, d_above=30.0, d_below=20.0, wavelength=520.0, n_out=1.0)
    d = b.channels()
    assert d["total"] == pytest.approx(c["total"], rel=1e-4)
    assert d["air"] + d["substrate"] < c["absorbed"] + 1e-6       # (the light below, the critical angle of air)


def test_efficiency_and_plasmon():
    """Near silver the plasmon takes most of a vertical dipole and almost none of s light."""

    s = DipoleStack(1.75, [(1.9 + 0.01j, 120.0)], [], 1.5, 0.77 + 6.2j, d_above=40.0, d_below=30.0, wavelength=520.0)
    vertical, horizontal = s.channels(0.0), s.channels(1.0)
    assert vertical["plasmon"] > 0.6*vertical["total"] and vertical["air"] < 0.05*vertical["total"]
    assert horizontal["air"] > 5*vertical["air"]
    e = s.efficiency(quantum_yield=0.6)
    assert sum(e.values()) == pytest.approx(1.0)
    F = s.channels()["total"]
    assert e["nonradiative"] == pytest.approx(0.4/(0.4 + 0.6*F))
    # the dissipated power is the integrand of the channels: numbers on the real axis against the path below the poles
    u = np.linspace(1.0005, 8.0, 400001)
    p = s.dissipation(u, 0.0)
    assert np.sum(0.5*(p[1:] + p[:-1])*np.diff(u)) == pytest.approx(vertical["plasmon"], rel=0.02)


def test_ray_estimate():
    assert ray_outcoupling(1.7) == pytest.approx(1/(2*1.7**2), rel=0.12)
    assert ray_outcoupling(1.0) == pytest.approx(1.0)
