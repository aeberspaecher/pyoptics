import numpy as np
import pytest

from pyoptics import lens_optimization as lo
from pyoptics import merit, specs
from pyoptics import raytrace as rt

F_LINE, D_LINE, C_LINE = 486.1327e-6, 587.5618e-6, 656.2725e-6


def ideal(f=100.0, epr=5.0):
    S = [rt.IdealLens(f, f, semi_diameter=epr)]
    return rt.System(S, 0, D_LINE, field_angle=np.deg2rad(2.0))


def doublet(f=100.0):
    crown, flint = (1.5168, 64.17), (1.62005, 36.43)
    (n1, V1), (n2, V2) = crown, flint
    p1, p2 = V1/(V1 - V2)/f, -V2/(V1 - V2)/f
    c1 = p1/(n1 - 1)/2
    c3 = -c1 - p2/(n2 - 1)
    S = [rt.Surface(1/c1, 5.0, material=crown), rt.Surface(-1/c1, 2.5, material=flint),
         rt.Surface(1/c3, 95.0, n_after=1.0)]
    return rt.System(S, 0, D_LINE, field_angle=np.deg2rad(1.0),
                     entrance_pupil_radius=10.0).at_paraxial_focus()


def test_mtf_of_a_perfect_lens_is_the_diffraction_mtf():
    system = ideal()
    na = system.paraxial().na
    cutoff = 2*na/D_LINE
    for v in (0.1, 0.3, 0.6):
        m = specs.mtf(v*cutoff, fields=(0.0,), N=128)(system)
        exact = 2/np.pi*(np.arccos(v) - v*np.sqrt(1 - v**2))
        assert m == pytest.approx(exact, abs=0.01)
    assert specs.mtf(1.05*cutoff, fields=(0.0,), direction="tangential")(system)[0] < 1e-9


def test_mtf_with_lateral_colour():
    """Two colours of a lens without other errors: |cos(pi v d)| times the
    MTF of one, d the distance of the two images."""

    d, v, h = 0.004, 50.0, 100*np.tan(np.deg2rad(2.0))

    class TwoColours(rt.System):
        def with_wavelength(self, wl):
            """Focal length and image distance grow by d/h: the magnification changes alone."""
            f = 100.0*(1 + d/h)
            return rt.System([rt.IdealLens(f, f, semi_diameter=5.0)], 0, wl, field_angle=np.deg2rad(2.0))

    one = ideal()
    two = TwoColours(one.surfaces, 0, D_LINE, field_angle=np.deg2rad(2.0))
    wl = (D_LINE, D_LINE*(1 + 1e-9))
    options = dict(fields=(0.0, 1.0), wavelengths=wl)
    t0, t1, s0, s1 = specs.mtf(v, **options)(two)
    a, b, _, _ = specs.mtf(v, fields=(0.0, 1.0))(one)
    assert t0 == pytest.approx(a, abs=1e-3)
    assert t1 == pytest.approx(b*abs(np.cos(np.pi*v*d)), abs=2e-3)
    assert specs.mtf(v, lateral_colour=False, **options)(two)[1] == pytest.approx(b, abs=1e-3)


def test_phase_of_the_otf_is_the_centroid():
    """The sign of the shift: the OTF of a comatic image about the chief ray
    falls by 2 pi v times the centroid of the rays."""

    s = doublet()
    fd = s.max_field
    pup = s.pupil(fd, 48)
    v = 1.0
    phase = np.angle(specs._otf(pup, (0.0, v*s.wavelength/pup.NA), 128))
    g = (np.arange(64) + 0.5)/32 - 1
    PX, PY = (q.ravel() for q in np.meshgrid(g, g))
    ok = np.hypot(PX, PY) < 1
    hit = s._image_hits(s.trace_pupil(fd, PX[ok], PY[ok]))[0][:, 1]
    chief = s._image_hits(s.trace_pupil(fd, 0.0, 0.0))[0][0, 1]
    assert abs(hit.mean() - chief) > 1e-4
    assert phase == pytest.approx(-2*np.pi*v*(hit.mean() - chief), rel=0.05)


def test_check_reports_margins_and_failures():
    system = doublet()
    efl = system.paraxial().efl
    spec = specs.LensSpec([
        specs.Requirement("EFL", merit.efl(), 99.0, 101.0, unit="mm"),
        specs.Requirement("track", merit.total_length(), upper=50.0, unit="mm"),
        specs.Requirement("spot", specs.spot_rms(fields=(0.0, 1.0)), upper=1.0, unit="mm"),
        specs.Requirement("WFE", specs.rms_wavefront(fields=(0.0, 1.0)), upper=1e-3),
    ], name="doublet")
    report = spec.check(system)
    assert report["EFL"].passed and report["EFL"].margin == pytest.approx(min(101 - efl, efl - 99))
    assert report["EFL"].relative_margin == pytest.approx(report["EFL"].margin/2.0)
    assert not report["track"].passed                 # 7.5 mm glass + 95 mm image distance
    assert report["track"].margin < 0
    assert report["spot"].passed and len(report["spot"].values) == 2
    assert not report["WFE"].passed
    assert report.failed == ["track", "WFE"] and not report.passed
    assert report.worst.name in ("track", "WFE")
    text = str(report)
    assert "FAIL" in text and "2 of 4 requirements met" in text


def test_equality_requirement_and_constraints():
    r = specs.Requirement("f", merit.efl(), 100.0, 100.0, tolerance=0.01)
    assert np.all(r.margins([100.005, 100.02]) == pytest.approx([0.005, -0.01]))
    c = r.constraint()
    assert c.equality and c.tolerance == 0.01
    with pytest.raises(ValueError):
        specs.Requirement("x", merit.efl())
    with pytest.raises(ValueError):
        specs.LensSpec([r, r])


def test_optimizer_from_spec_meets_it():
    """A doublet with a wrong focal length and too much colour: the
    optimizer built from the spec (EFL held as a constraint, the colour a
    penalty) meets every requirement."""

    system = doublet(90.0)
    spec = specs.LensSpec([
        specs.Requirement("EFL", merit.efl(), 99.5, 100.5, unit="mm"),
        specs.Requirement("colour", abs(merit.focal_shift(F_LINE, C_LINE)), upper=0.005,
                          unit="mm"),
        specs.Requirement("spot", specs.spot_rms(fields=(0.0, 1.0),
                                                 wavelengths=(F_LINE, D_LINE, C_LINE)),
                          upper=0.015, unit="mm"),
    ])
    assert not spec.check(system).passed
    opt = spec.optimizer(system, lo.curvatures(system),
                         operands=[lo.spot_rms(fields=(0.0, 1.0),
                                               wavelengths=(F_LINE, D_LINE, C_LINE),
                                               tolerance=0.01)],
                         solves=[lo.solve_paraxial_focus()])
    assert [c.name for c in opt.constraints] == ["EFL", "colour"]
    opt.run()
    report = spec.check(opt.system)
    assert report.passed, str(report)
