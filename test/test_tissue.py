import numpy as np
import pytest

from pyoptics import tissue as ts
from pyoptics.utils import trapezoid


def test_slab_of_van_de_hulst():
    """MCML's test: albedo 0.9, optical thickness 2, g = 0.75, matched index."""

    r = ts.monte_carlo([ts.Layer(1.0, 9.0, 0.75, 1.0, 0.2)], 40000)
    assert r.reflectance == pytest.approx(0.09739, abs=0.005)
    assert r.transmittance == pytest.approx(0.66096, abs=0.008)
    assert r.reflectance + r.transmittance + r.absorbed.sum() + r.specular == pytest.approx(1.0, abs=1e-3)


def test_half_space_of_giovanelli():
    """Isotropic scattering, albedo 0.9, n = 1.5: 0.2600 in total."""

    r = ts.monte_carlo([ts.Layer(1.0, 9.0, 0.0, 1.5)], 40000)
    assert r.specular == pytest.approx(0.04)
    assert r.specular + r.reflectance == pytest.approx(0.2600, abs=0.006)


def test_absorbing_layers_follow_beer():
    """No scattering: exp(-sum mu d) behind two layers, the fluence falls alike."""

    layers = [ts.Layer(0.5, 0.0, 0.0, 1.0, 1.0), ts.Layer(1.0, 0.0, 0.0, 1.0, 0.5)]
    r = ts.monte_carlo(layers, 50000, z_max=1.5, bins=(15, 4))
    assert r.transmittance == pytest.approx(np.exp(-1.0), abs=0.01)
    z = 0.5*(r.z[1:] + r.z[:-1])
    want = np.exp(-np.where(z < 1, 0.5*z, 0.5 + (z - 1)))
    assert r.fluence_depth() == pytest.approx(want, rel=0.06)
    assert np.all(r.bottom["path"] == pytest.approx(1.5))


def test_scattering_cosines():
    rng = np.random.default_rng(1)
    for g in (-0.3, 0.0, 0.9):
        c = ts.scattering_cosines(g, 100000, rng)
        assert c.mean() == pytest.approx(g, abs=0.006)
        assert np.mean(1.5*c**2 - 0.5) == pytest.approx(g**2, abs=0.008)      # of Henyey and Greenstein


def test_diffusion_against_monte_carlo():
    r = ts.monte_carlo([ts.Layer(0.05, 10.0, 0.9, 1.37)], 20000)
    edges = np.array([1.5, 3.0, 5.0])
    want = [trapezoid(2*np.pi*x*ts.diffuse_reflectance(x, 0.05, 1.0), x)/(np.pi*(b**2 - a**2))
            for a, b in zip(edges[:-1], edges[1:]) for x in [np.linspace(a, b, 60)]]
    assert r.radial(edges) == pytest.approx(want, rel=0.12)
    assert r.reflectance == pytest.approx(ts.total_reflectance(0.05, 1.0), abs=0.03)
    # Haskell et al.: R_eff = 0.493 for n = 1.4
    assert ts.boundary_parameter(1.4) == pytest.approx(1.493/0.507, rel=2e-3)
    assert ts.boundary_parameter(1.0) == pytest.approx(1.0)


def test_pulse_oximeter():
    for S in (0.7, 0.97):
        R = ts.blood_absorption(660.0, S)/ts.blood_absorption(940.0, S)
        assert ts.oxygen_saturation(R) == pytest.approx(S)
    assert ts.blood_absorption(660.0, 1.0) == pytest.approx(0.1*2.302585*150/64500*319.6, rel=1e-6)
    with pytest.raises(ValueError):
        ts.blood_absorption(0.66)
