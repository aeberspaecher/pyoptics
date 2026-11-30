#!/usr/bin/env python

"""Tests for the ice crystal halo ray tracer."""

import numpy as np
import pytest

from pyoptics import halos as h

N = h.ice_index(550.0)


def test_index_and_minimum_deviation():
    assert h.ice_index(589.3) == pytest.approx(1.3091, abs=2e-4)
    assert h.ice_index(450.0) > h.ice_index(650.0)
    d60, d90 = h.min_deviation([60.0, 90.0], N)
    assert d60 == pytest.approx(21.86, abs=0.05)
    assert d90 == pytest.approx(45.8, abs=0.1)
    assert np.isnan(h.min_deviation(120.0, N))


def test_rotations_are_orthonormal():
    rng = np.random.default_rng(0)
    for kind in ("random", "plate", "column"):
        R = h.crystal_rotations(50, kind, tilt=2.0, rng=rng)
        assert np.allclose(R @ np.transpose(R, (0, 2, 1)), np.eye(3), atol=1e-12)
    plate = h.crystal_rotations(50, "plate", rng=rng)
    assert np.allclose(plate[:, :, 2], [0, 0, 1])
    column = h.crystal_rotations(50, "column", rng=rng)
    assert np.allclose(column[:, 2, 2], 0)


def test_face_sampling_lies_on_faces():
    c = h.HexPrism(0.5)
    rng = np.random.default_rng(1)
    faces = np.arange(8).repeat(100)
    p = c.sample_face(faces, rng)
    on = np.abs(np.sum(p*c.normals[faces], axis=1) - c.offsets[faces])
    assert on.max() < 1e-12
    assert np.all(p @ c.normals.T <= c.offsets + 1e-12)


def test_rays_conserved_and_unit():
    o = h.trace_crystals(20.0, N, 20000, rng=2)
    assert len(o["direction"]) > 0.999*20000
    assert np.allclose(np.linalg.norm(o["direction"], axis=1), 1)


def test_22_and_46_degree_halos():
    o = h.trace_crystals(20.0, N, 200000, rng=3)
    _, _, dist = h.sky_coordinates(o["direction"], 20.0)
    inside = np.sum((dist > 15) & (dist < 21))
    edge = np.sum((dist > 22) & (dist < 23))
    assert edge > 10*inside/6
    h46 = np.sum((dist > 46) & (dist < 47))
    below = np.sum((dist > 44) & (dist < 45))
    assert h46 > 1.5*below


def test_sundogs_and_circumzenithal_arc():
    e = 20.0
    o = h.trace_crystals(e, N, 200000, "plate", tilt=0.5, aspect=0.2, rng=4)
    az, el, _ = h.sky_coordinates(o["direction"], e)
    band = (np.abs(el - e) < 1) & (np.abs(az) < 40)
    hist, edges = np.histogram(np.abs(az[band]), bins=np.arange(15, 35, 0.25))
    assert edges[np.argmax(hist)] == pytest.approx(h.parhelion_azimuth(e, N), abs=0.5)
    cza = (o["entry"] == 6) & (o["exit"] < 6) & (o["reflections"] == 0)
    assert np.median(el[cza]) == pytest.approx(h.circumzenithal_elevation(e, N), abs=0.3)
    assert np.isnan(h.circumzenithal_elevation(35.0, N))
