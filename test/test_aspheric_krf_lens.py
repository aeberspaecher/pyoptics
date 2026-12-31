#!/usr/bin/env python

"""Test the KrF lenses with Q-bfs aspheres of notebook 418 (elements or
aspheres) against their specification."""

import numpy as np
import pytest

from pyoptics import raytrace as rt


@pytest.mark.parametrize("elements, aspheres, NA, bi_aspheres, rms_centre, rms_edge",
                         [(15, 8, 0.7, None, 0.035, 0.037), (15, 10, 0.7, None, 0.026, 0.030),
                          (21, 8, 0.7, None, 0.033, 0.033), (21, 10, 0.7, None, 0.020, 0.022),
                          (15, 8, 0.8, None, 0.055, 0.058), (15, 8, 0.8, False, 0.055, 0.062)])
def test_aspheric_krf_lens_meets_the_specification(elements, aspheres, NA, bi_aspheres, rms_centre,
                                                   rms_edge):
    system = rt.aspheric_krf_lens(elements, aspheres, NA, bi_aspheres)
    system.ray_aiming = True
    assert np.isclose(system.paraxial().magnification, -0.25, atol=2e-4)
    assert np.isclose(system.object_distance + system.image_z, 1000.0)
    els = system.elements()
    assert len(els) == elements
    asph = [s.is_aspheric for s in system.surfaces]
    assert sum(asph) == aspheres
    assert any(asph[a] and asph[b] for a, b in els) == (bi_aspheres is not False)
    assert min(system.surfaces[a].thickness for a, _ in els) > 9.99
    # the real NA on axis (not the paraxial one)
    b = system.trace(system.rays(0.0, np.array([0.0, 0.0]), np.array([0.0, 1.0])), clip=False)
    D = system._image_hits(b)[1]
    assert np.isclose(np.linalg.norm(np.cross(D[1], D[0])), NA, atol=1e-3)
    # the clear apertures pass the full beam of the full field
    px, py = np.meshgrid(np.linspace(-1, 1, 15), np.linspace(-1, 1, 15))
    inside = px**2 + py**2 <= 1
    for f in (0.0, 1.0, -1.0):
        P = system.trace(system.rays(f*system.max_field, px[inside], py[inside])).points[-1]
        assert np.all(np.isfinite(P))
    # wavefront, distortion and telecentricity
    assert system.rms_opd(field=0.0, N=24) < rms_centre
    assert system.rms_opd(field=system.max_field, N=24) < rms_edge
    I, D = system._image_hits(system.trace(system.rays(system.max_field, 0.0, 0.0), clip=False))
    assert abs(I[0, 1] + 0.25*system.max_field) < 1e-5
    assert abs(D[0, 1]/D[0, 2]) < 5e-4


def test_aspheric_krf_lens_design_is_checked():
    with pytest.raises(ValueError):
        rt.aspheric_krf_lens(17)
    with pytest.raises(ValueError):
        rt.aspheric_krf_lens(21, 8, 0.8)
