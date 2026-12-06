"""Tests for pyoptics.microscope_optics."""

import numpy as np
import pytest

from pyoptics import microscope_optics as mo
from pyoptics import stops as st


def test_basic_formulas():
    assert mo.magnifier_magnification(25.0) == 10
    assert mo.magnifier_magnification(25.0, relaxed=False) == 11
    assert mo.objective_focal_length(40) == 5.0
    assert mo.objective_focal_length(20, "Olympus") == 9.0
    assert mo.back_aperture_diameter(0.5, 10.0) == 10.0
    assert mo.exit_pupil_diameter(0.25, 100) == pytest.approx(1.25)
    assert mo.field_of_view(22, 10) == pytest.approx(2.2)
    assert mo.lateral_resolution(0.5, 1.0) == pytest.approx(0.305)
    assert mo.lateral_resolution(0.5, 1.0, "abbe") == pytest.approx(0.25)
    assert mo.depth_of_field(0.5, 0.5) == pytest.approx(2.0)
    assert mo.useful_magnification(1.4) == (700, 1400)
    assert mo.nyquist_pixel(0.52, 1.3, 40) == pytest.approx(4.0)
    assert mo.relative_brightness(1.3, 40, "fluorescence")/mo.relative_brightness(0.65, 40, "fluorescence") \
        == pytest.approx(16)


def test_paraxial_layout_matches_formulas():
    for M, NA in ((10, 0.25), (40, 0.75), (100, 1.4)):
        els, z0 = mo.microscope_system(M, NA, M_eyepiece=10, field_number=22)
        P = st.pupils(els, z0)
        assert np.isinf(P["z_ep"])                            # object-side telecentric
        assert 2*P["r_xp"] == pytest.approx(mo.exit_pupil_diameter(NA, 10*M))
        lim = st.field_limits(els, z0)
        assert 2*lim["chief"] == pytest.approx(mo.field_of_view(22, M))
        assert sorted(els, key=lambda e: e.z)[lim["field_stop"]].label == "field stop"
        assert st.vignetting(els, z0, 0.9*lim["chief"]) == 1.0
