"""Tests for pyoptics.achromats."""

import numpy as np
import pytest

from pyoptics import achromats as ac
from pyoptics import glasses as gl
from pyoptics import raytrace as rt


def test_power_split_and_curvatures():
    p1, p2 = ac.achromat_powers(0.01, 64.17, 36.43)
    assert p1 + p2 == pytest.approx(0.01)
    assert p1/64.17 + p2/36.43 == pytest.approx(0, abs=1e-15)
    c1, c2, c3 = ac.doublet_curvatures(0.01, 1.5168, 64.17, 1.62005, 36.43, 0.0)
    assert c1 == pytest.approx(-c2)                          # X = 0: equiconvex crown
    assert (1.5168 - 1)*(c1 - c2) + (1.62005 - 1)*(c2 - c3) == pytest.approx(0.01)


def test_thin_seidel_matches_raytrace():
    # a nearly thin doublet: the Seidel sums of the traced system approach the thin-lens values
    BK7, F2 = gl.get("N-BK7"), gl.get("N-F2")
    wl = 587.56e-6
    args = (0.01, BK7(587.56), BK7.V_d, F2(587.56), F2.V_d)
    for X in (-0.5, 0.0, 0.4):
        c1, c2, c3 = ac.doublet_curvatures(*args, X)
        s = rt.System([rt.Surface(1/c1, 1e-4, material=BK7), rt.Surface(1/c2, 1e-4, material=F2),
                       rt.Surface(1/c3, 100.0, n_after=1.0)], 0, wl, entrance_pupil_radius=1.0,
                      field_angle=0.01)
        S = s.seidel().total
        S_I, S_II = ac.thin_doublet_seidel(*args, X, semi_aperture=1.0, field_angle=0.01)
        assert S[0] == pytest.approx(S_I, rel=1e-3, abs=1e-12)
        assert S[1] == pytest.approx(S_II, rel=1e-3, abs=1e-12)


def test_aplanatic_shapes_and_glass_pairs():
    BK7, F2, SF6 = gl.get("N-BK7"), gl.get("N-F2"), gl.get("N-SF6")
    sols = ac.aplanatic_shapes(0.01, BK7.n_d, BK7.V_d, F2.n_d, F2.V_d)
    assert len(sols) == 2
    (x1, _, k1), (x2, _, k2) = sols
    assert x1 < x2 and k1*k2 < 0                             # coma changes sign between them
    assert x2 == pytest.approx(-0.032, abs=2e-3)             # Fraunhofer form
    rows = ac.glass_pairs(BK7, [F2, SF6, gl.get("N-FK51A")], power=0.01)
    assert [r["name"] for r in rows] == ["N-F2", "N-SF6"]    # FK51A is no flint for BK7
    assert rows[1]["shapes"] == []                           # N-SF6: S_I never vanishes
    # secondary spectrum of a normal pair is about f/600 at g, behind the F/C focus
    assert rows[0]["secondary"] == pytest.approx(0.19, abs=0.01)     # mm, for f = 100 mm
    assert np.isclose(rows[0]["secondary"], gl.secondary_spectrum(BK7, F2, 100))
