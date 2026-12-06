"""Tests for the colorimetry of pyoptics.colour."""

import numpy as np
import pytest


def test_chromaticity_conversions():
    from pyoptics import colour as col
    XYZ = np.array([0.4, 0.5, 0.3])
    xy = col.xyz_to_xy(XYZ)
    np.testing.assert_allclose(col.xy_to_xyz(xy, Y=0.5), XYZ)
    wl = np.arange(380.0, 781.0, 1.0)
    np.testing.assert_allclose(col.xyz_to_xy(col.spectrum_to_xyz(wl, np.ones_like(wl))), [1/3, 1/3], atol=2e-3)
    # u', v' and u, v of the equal energy white
    np.testing.assert_allclose(col.xyz_to_uv(np.ones(3)), [4/19, 9/19])
    np.testing.assert_allclose(col.xyz_to_uv(np.ones(3), uniform=1960), [4/19, 6/19])


def test_planckian_locus_and_cct():
    from pyoptics import colour as col
    # illuminant A (2856 K) and the locus near D65
    np.testing.assert_allclose(col.planckian_xy(2856)[0], [0.4476, 0.4074], atol=3e-3)
    for T in (2000.0, 3500.0, 6500.0, 15000.0):
        Tc, duv = col.cct(col.planckian_xy(T)[0])
        assert Tc == pytest.approx(T, rel=1e-4)
        assert abs(duv) < 1e-6
    T, duv = col.cct(col.D65)
    assert T == pytest.approx(6504, abs=30)
    assert duv == pytest.approx(0.0032, abs=5e-4)      # D65 lies above the locus
    T, duv = col.cct(np.array([0.30, 0.28]))              # pinkish: below the locus
    assert duv < 0


def test_lab_delta_e_and_adaptation():
    from pyoptics import colour as col
    white = col.xy_to_xyz(col.D65)
    np.testing.assert_allclose(col.xyz_to_lab(white, white), [100, 0, 0], atol=1e-9)
    np.testing.assert_allclose(col.xyz_to_lab(0.18*white, white)[0], 49.5, atol=0.1)
    assert col.delta_e([50, 3, 4], [50, 0, 0]) == pytest.approx(5)
    white_A = col.xy_to_xyz([0.4476, 0.4074])
    for method in ("bradford", "von_kries"):
        np.testing.assert_allclose(col.adapt(white_A, white_A, white, method=method), white, atol=1e-12)
        np.testing.assert_allclose(col.adapt(0.3*white_A, white_A, white, method=method), 0.3*white, atol=1e-12)


def test_adapt_rejects_unknown_method():
    from pyoptics import colour as col
    with pytest.raises(ValueError):
        col.adapt([0.5, 0.5, 0.5], [0.95, 1.0, 1.09], [1.1, 1.0, 0.36], method="cat02")
