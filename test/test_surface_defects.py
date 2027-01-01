#!/usr/bin/env python

"""Tests of pyoptics.surface_defects."""

import numpy as np
from numpy.testing import assert_allclose

from pyoptics import surface_defects as sd


WL = 0.55e-3


def test_scattered_power_against_fourier_optics():
    # a groove across a periodic line of 0.4 mm: all light outside of the zero order
    n, L = 2**15, 0.4
    x = (np.arange(n) - n/2)*L/n
    w = 1024*L/n
    for depth in (20e-6, 137e-6):
        phi = sd.defect_phase(depth, WL)
        t = np.where(np.abs(x) < w/2, np.exp(1j*phi), 1.0)
        inside = np.sum(np.abs(np.fft.fft(t - 1))**2)/n*(L/n)
        width = np.sum(np.abs(x) < w/2)*L/n
        assert_allclose(sd.scattered_area(width, phi), inside, rtol=1e-12)
        # and the part collected by an aperture
        f = np.abs(np.fft.fftfreq(n, L/n))*WL
        s = np.abs(np.fft.fft(t - 1))**2
        frac = s[(f >= 0.1) & (f <= 0.4)].sum()/s.sum()
        assert_allclose(sd.collected_fraction(width, WL, 0.1, 0.4), frac, rtol=0.05)


def test_dig_collects_the_airy_pattern():
    assert_allclose(sd.collected_fraction(0.01, WL, 0.0, 1.22*WL/0.01, "dig"), 0.838, atol=1e-3)


def test_opaque():
    assert sd.scattered_area(2.0) == 2.0
    # rough: the mean over all phases
    phases = np.linspace(0, 2*np.pi, 64, endpoint=False)
    assert np.isclose(sd.scattered_area(2.0, "rough"), sd.scattered_area(2.0, phases).mean())


def test_darkfield_response():
    n, dx = 4096, 0.1e-3
    flat = np.ones(n)
    assert_allclose(sd.darkfield_response(flat, dx, WL, 0.05, 0.4), 0, atol=1e-20)
    assert_allclose(sd.darkfield_response(flat, dx, WL, 0.0, 0.4), 1)
    x = (np.arange(n) - n/2)*dx
    t = np.where(np.abs(x) < 1e-3, np.exp(1j*1.0), 1.0)
    img = sd.darkfield_response(t, dx, WL, 0.05, 0.4)
    assert abs(x[np.argmax(img)]) < 1.5e-3
    w = np.sum(np.abs(x) < 1e-3)*dx
    assert_allclose(img.sum()*dx, sd.scattered_area(w, 1.0)*sd.collected_fraction(w, WL, 0.05, 0.4), rtol=0.05)


def test_render_and_detect():
    g = np.arange(-2, 2, 0.01)
    D = [sd.Defect(0.5, -0.3, 0.004, 1.2, np.radians(30)), sd.Defect(-1.0, 0.8, 0.02), sd.Defect(-0.5, -1.2, 0.05)]
    img = sd.render_darkfield(D, g, g, WL, 0.03)
    # the image holds the collected power of all defects
    p = [sd.scattered_area(d.area, "rough")*sd.collected_fraction(d.width, WL, 0.1, 0.5, "scratch" if d.length else "dig") for d in D]
    assert_allclose(img.sum()*0.01**2, sum(p), rtol=2e-3)
    found = sd.detect(img, g, g, 0.02*img.max())
    assert len(found) == 3
    s = [f for f in found if f["kind"] == "scratch"]
    assert len(s) == 1
    assert_allclose((s[0]["x"], s[0]["y"], s[0]["angle"]), (0.5, -0.3, np.radians(30)), atol=0.01)
    assert_allclose(s[0]["length"], 1.2, rtol=0.03)
    assert_allclose(s[0]["power"], p[0], rtol=0.05)


def test_iso10110_7():
    one = sd.Defect(0, 0, 0.0, 0.0)
    one.width = 0.25*2/np.sqrt(np.pi)              # grade 0.25
    assert_allclose(one.grade, 0.25)
    assert sd.iso10110_7([one]*2, 2, 0.25)["passed"]
    assert not sd.iso10110_7([one]*3, 2, 0.25)["passed"]
    assert not sd.iso10110_7([one], 4, 0.16)["passed"]
    small = sd.Defect(0, 0, 0.03)
    r = sd.iso10110_7([small]*500, 1, 0.25)
    assert r["passed"] and r["ignored"] == 500
    long = sd.Defect(0, 0, 0.01, 5.0)
    assert sd.iso10110_7([long], 1, 0.1, long_number=1, long_width=0.01)["passed"]
    r = sd.iso10110_7([long]*2, 1, 0.1, long_number=1, long_width=0.006)
    assert len(r["reasons"]) == 2


def test_shadow():
    assert_allclose(sd.shadow_contrast(0.1, [1.0, 0.1, 0.01]), [0.01, 1, 1])
