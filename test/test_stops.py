"""Tests for pyoptics.stops: aperture stop, pupils, vignetting."""

import numpy as np

from pyoptics import stops as st


ELS = [st.lens(0, 60, 25), st.aperture(24, 10), st.lens(60, 60, 25)]


def test_aperture_stop_switches_with_object_distance():
    els = [st.aperture(-30, 10), st.lens(0, 100, 20)]
    assert st.aperture_stop(els, -45)[0] == 1          # lens rim
    assert st.aperture_stop(els, -1000)[0] == 0        # diaphragm
    assert st.aperture_stop(els)[0] == 0               # object at infinity
    # the marginal ray grazes the stop
    i, u, _ = st.aperture_stop(els, -45)
    y, _ = st.trace(els, -45, 0.0, u)
    assert np.isclose(abs(y[i]), 20.0)


def test_pupils_thin_lens_formula():
    P = st.pupils(ELS, -100)
    assert P["stop"] == 1
    # stop 24 mm behind lens 1 (f = 60): virtual image 40 mm behind it, magnified 40/24
    assert np.isclose(P["z_ep"], 40.0) and np.isclose(P["r_ep"], 10*40/24)
    # stop 36 mm in front of lens 2: virtual image 90 mm in front, magnified 90/36
    assert np.isclose(P["z_xp"], -30.0) and np.isclose(P["r_xp"], 25.0)
    assert np.isclose(st.chief_ray(ELS, -100, 20.0)[0][1], 0.0)
    # telecentric: stop in the focal plane
    tele = [st.lens(0, 50, 20), st.aperture(50, 4), st.lens(100, 50, 20)]
    Pt = st.pupils(tele, -50)
    assert np.isinf(Pt["z_ep"]) and np.isinf(Pt["z_xp"])
    y, u = st.chief_ray(tele, -50, 10.0)
    assert np.isclose(y[0], 10.0) and np.isclose(u, 0.0)


def test_circle_overlap_area():
    assert np.isclose(st.circle_overlap_area(0, 1, 2), np.pi)
    assert st.circle_overlap_area(3.5, 1, 2) == 0
    # equal circles: the lens formula
    d = 0.7
    lens_area = 2*np.arccos(d/2) - d/2*np.sqrt(4 - d**2)
    assert np.isclose(st.circle_overlap_area(d, 1, 1), lens_area)


def test_vignetting_circles_match_traced_rays():
    lim = st.field_limits(ELS, -100)
    assert np.isclose(lim["unvignetted"], 41.666666, rtol=1e-6)
    assert np.isclose(lim["chief"], 58.333333, rtol=1e-6)
    assert lim["field_stop"] == 2
    assert st.vignetting(ELS, -100, 0.95*lim["unvignetted"]) == 1.0
    assert st.vignetting(ELS, -100, 1.05*lim["unvignetted"]) < 1.0
    for h in (50, 58, 65):
        assert abs(st.vignetting(ELS, -100, h) - st.vignetting_rays(ELS, -100, h, n=40000)) < 3e-3
    # object at infinity, and a telescope whose field lens removes the vignetting
    plain = [st.lens(0, 200, 20), st.lens(225, 25, 8)]
    with_fl = plain + [st.lens(200, 40, 10)]
    w = 0.04
    assert st.vignetting(plain, -np.inf, w) < 0.6
    assert st.vignetting(with_fl, -np.inf, w) == 1.0
    assert abs(st.vignetting(plain, -np.inf, w) - st.vignetting_rays(plain, -np.inf, w, n=40000)) < 3e-3
    assert np.isclose(st.pupils(with_fl)["z_xp"] - 225, 12.5)
