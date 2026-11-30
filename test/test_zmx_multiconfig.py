"""Tests of the multi-configuration, solve and pickup data of Zemax files
(pyoptics.lens_files.read_zmx(config=...), read_zmx_configs(), write_zmx()
of a list of systems).

The file below is written by hand in the layout of the multi-configuration
editor rows "OP int1 config value status int2 ..." that follow MNUM.
"""

import warnings

import numpy as np
import pytest

from pyoptics import lens_files as lf
from pyoptics import raytrace as rt
from pyoptics import zoom


# A positive and a negative singlet with a variable air space (a two group
# "zoom"). The current configuration is 2. Surface 2 picks up the
# thickness of surface 1 (scale 1, offset 1); surface 4 picks up the glass
# of surface 1; the last thickness is a marginal ray height solve (height
# 0: the paraxial focus) whose value the file holds for configuration 2.
ZOOM = """VERS 190000 0 0
MODE SEQ
NAME Two group test
UNIT MM X W X CM MR CPMM
ENPD 10
GCAT SCHOTT
FTYP 0 0 2 2 0 0 0
XFLN 0 0 0 0 0 0 0 0 0 0 0 0
YFLN 0 3 0 0 0 0 0 0 0 0 0 0
FWGN 1 1 0 0 0 0 0 0 0 0 0 0
WAVM 1 0.5876 1
WAVM 2 0.6563 1
PWAV 1
SURF 0
  TYPE STANDARD
  CURV 0.0 0 0 0 0 ""
  DISZ INFINITY
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.025 0 0 0 0 ""
  DISZ 4
  GLAS N-BK7 0 0 1.5168 64.17 0 0 0 0 0 0
  DIAM 6 1 0 0 1 ""
SURF 2
  TYPE STANDARD
  CURV -0.01 0 0 0 0 ""
  DISZ 5
  PZUP 1 1 1 0
SURF 3
  TYPE STANDARD
  CURV -0.01 0 0 0 0 ""
  DISZ 2
  GLAS N-SF5 0 0 1.6727 32.25 0 0 0 0 0 0
SURF 4
  TYPE STANDARD
  CURV 0.0 0 0 0 0 ""
  DISZ 1
  GLAS N-BK7 2 1 1.5168 64.17 0 0 0 0 0 0
SURF 5
  TYPE STANDARD
  CURV 0.01 0 0 0 0 ""
  DISZ 112.33985025428636
  MAZH 0 0
SURF 6
  TYPE STANDARD
  CURV 0.0 0 0 0 0 ""
  DISZ 0
TOL TOFF 0 0 0 0 0 0 0
MNUM 3 2
LTTL 0 1 "short" 0 0 0 1 1 0 0.0 "" 0
LTTL 0 2 "middle" 0 0 0 1 1 0 0.0 "" 0
LTTL 0 3 "long" 0 0 0 1 1 0 0.0 "" 0
MOFF 0 1 "" 0 0 0 1 1 0 0.0 "" 0
THIC 1 1 3.0 0 0 0 1 1 1.0 0.0 0 "" 0
THIC 1 2 4.0 0 0 0 1 1 1.0 0.0 0 "" 0
THIC 1 3 4.0 0 0 0 1 1 1.0 0.0 0 "" 0
CRVT 3 1 -0.01 0 0 0 1 1 1.0 0.0 0 "" 0
CRVT 3 2 -0.01 0 0 0 1 1 1.0 0.0 0 "" 0
CRVT 3 3 -0.0125 0 0 0 1 1 1.0 0.0 0 "" 0
GLSS 1 1 "N-BK7" 0 0 0 1 1 1.0 0.0 0 "" 0
GLSS 1 2 "N-BK7" 0 0 0 1 1 1.0 0.0 0 "" 0
GLSS 1 3 "N-SK16" 0 0 0 1 1 1.0 0.0 0 "" 0
APER 0 1 8 0 0 0 1 1 1.0 0.0 0 "" 0
APER 0 2 10 0 0 0 1 1 1.0 0.0 0 "" 0
APER 0 3 12 0 0 0 1 1 1.0 0.0 0 "" 0
YFIE 2 1 4 0 0 0 1 1 1.0 0.0 0 "" 0
YFIE 2 2 3 0 0 0 1 1 1.0 0.0 0 "" 0
YFIE 2 3 2 0 0 0 1 1 1.0 0.0 0 "" 0
WAVE 2 1 0.6563 0 0 0 1 1 1.0 0.0 0 "" 0
WAVE 2 2 0.6563 0 0 0 1 1 1.0 0.0 0 "" 0
WAVE 2 3 0.4861 0 0 0 1 1 1.0 0.0 0 "" 0
"""


def _expected(config):
    """The lens of a configuration, built directly."""

    t1 = {1: 3.0, 2: 4.0, 3: 4.0}[config]
    g1 = lf.find_glass("N-SK16" if config == 3 else "N-BK7")
    c3 = -0.0125 if config == 3 else -0.01
    s = [rt.Surface(40.0, t1, material=g1, semi_diameter=6.0),
         rt.Surface(-100.0, t1 + 1.0, n_after=1.0),
         rt.Surface(1/c3, 2.0, material=lf.find_glass("N-SF5")),
         rt.Surface(np.inf, 1.0, material=g1),
         rt.Surface(100.0, 1.0, n_after=1.0)]
    epd = {1: 8.0, 2: 10.0, 3: 12.0}[config]
    system = rt.System(s, 0, 587.6e-6, entrance_pupil_radius=epd/2)

    return system.at_paraxial_focus(), epd


def test_read_current_configuration():
    p = lf.read_zmx(ZOOM)
    assert (p.config, p.n_configs, p.config_title) == (2, 3, "middle")
    expected, epd = _expected(2)
    assert p.epd == epd
    system = p.system()
    # the file holds configuration 2: its thicknesses are read as they are
    assert [s.thickness for s in system.surfaces] == [4.0, 5.0, 2.0, 1.0, 112.33985025428636]
    assert system.surfaces[3].material.name == system.surfaces[0].material.name


@pytest.mark.parametrize("config", [1, 2, 3])
def test_configurations_solves_and_pickups(config):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = lf.read_zmx(ZOOM, config=config)
    expected, epd = _expected(config)
    system = p.system()
    assert p.config_title == ["short", "middle", "long"][config - 1]
    assert p.epd == epd
    assert system.surfaces[1].thickness == pytest.approx(expected.surfaces[1].thickness)
    assert system.surfaces[2].R == pytest.approx(expected.surfaces[2].R)
    assert system.surfaces[0].material.name == expected.surfaces[0].material.name
    assert system.surfaces[3].material.name == system.surfaces[0].material.name
    assert p.fields[1][1] == pytest.approx(np.radians({1: 4, 2: 3, 3: 2}[config]))
    assert p.wavelengths[1] == pytest.approx({3: 486.1e-6}.get(config, 656.3e-6))
    # the marginal ray height solve puts the image into the paraxial focus
    assert system.surfaces[-1].thickness == pytest.approx(expected.surfaces[-1].thickness,
                                                          rel=1e-9)
    assert system.paraxial().image_distance == pytest.approx(system.surfaces[-1].thickness,
                                                             rel=1e-9)


def test_solve_mismatch_in_current_configuration_keeps_file_value():
    text = ZOOM.replace("DISZ 112.33985025428636", "DISZ 1")
    with pytest.warns(UserWarning, match="marginal ray height solve gives"):
        p = lf.read_zmx(text, config=2)
    assert p.surfaces[-1].thickness == 1.0
    text = ZOOM.replace("PZUP 1 1 1 0", "PZUP 1 2 0 0")
    with pytest.warns(UserWarning, match="thickness pickup"):
        p = lf.read_zmx(text, config=2)
    assert p.surfaces[1].thickness == 5.0


def test_read_zmx_configs_and_dispatch(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ps = lf.read_zmx_configs(ZOOM)
        path = tmp_path / "zoom.zmx"
        path.write_text(ZOOM)
        p3 = lf.read(path, config=3)
    assert [p.config for p in ps] == [1, 2, 3]
    assert p3.surfaces[2].R == ps[2].surfaces[2].R == -80.0
    with pytest.raises(ValueError, match="Configuration 4"):
        lf.read_zmx(ZOOM, config=4)


def test_unknown_operand_is_reported():
    text = ZOOM + 'TEMP 0 1 25 0 0 0 1 1 1.0 0.0 0 "" 0\n'
    with pytest.warns(UserWarning, match="TEMP"):
        lf.read_zmx(text, config=1)


def test_curvature_solve_is_flagged_in_other_configurations():
    text = ZOOM.replace('CURV -0.01 0 0 0 0 ""', 'CURV -0.01 4 1 -1 0 ""')
    with pytest.warns(UserWarning, match="curvature solve"):
        lf.read_zmx(text, config=1)


def test_single_configuration_files_unchanged():
    single = ZOOM[:ZOOM.index("MNUM")] + 'MNUM 1 1\nMOFF 0 1 "" 0 0 0 1 1 0 0.0 ""\n'
    single = single.replace("  MAZH 0 0\n", "")
    p = lf.read_zmx(single)
    assert (p.config, p.n_configs, p.config_title) == (1, 1, "")
    assert p.surfaces[0].thickness == 4.0 and p.surfaces[-1].thickness == 112.33985025428636


def test_write_multiconfig_zoom_round_trip(tmp_path):
    Z = zoom.olympus_zoom_us7583450()
    systems = [Z.system(k) for k in range(3)]
    path = tmp_path / "zoom.zmx"
    text = lf.write_zmx(systems, path, titles=["wide", "middle", "tele"])
    assert "MNUM 3 1" in text and "THIC 5 3 " in text
    ps = lf.read_zmx_configs(path)
    for system, p in zip(systems, ps):
        q = p.system()
        assert q.paraxial().efl == pytest.approx(system.paraxial().efl, rel=1e-12)
        assert q.image_z == pytest.approx(system.image_z, rel=1e-12)
        b0, b1 = system.trace_pupil(0.0, 0.0, 1.0), q.trace_pupil(0.0, 0.0, 1.0)
        np.testing.assert_allclose(b1.points[-1], b0.points[-1], atol=1e-9)
    assert [p.config_title for p in ps] == ["wide", "middle", "tele"]


def test_write_multiconfig_needs_same_surfaces():
    a = rt.System([rt.Surface(50.0, 5.0, n_after=1.5, semi_diameter=5),
                   rt.Surface(-50.0, 40.0, n_after=1.0)], 0, 550e-6)
    b = rt.System([rt.Surface(50.0, 45.0, n_after=1.0, semi_diameter=5)], 0, 550e-6)
    with pytest.raises(ValueError, match="same surfaces"):
        lf.write_zmx([a, b])
