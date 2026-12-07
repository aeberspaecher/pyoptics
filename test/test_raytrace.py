#!/usr/bin/env python

"""Test sequential ray tracing against paraxial optics (abcd), Snell's law,
Seidel sums and wave optics.
"""

import numpy as np
import pytest

from pyoptics import abcd
from pyoptics import raytrace as rt
from pyoptics.analytical import airy_pattern
from pyoptics.utils import grid1d


WL = 0.55e-3  # mm
N_GLASS = 1.5168


def singlet(R1=51.68, R2=np.inf, d=4.0, n=N_GLASS, sd=10.0, field=0.0, image=None):
    """Singlet in air with the stop at the first surface."""

    surfaces = [rt.Surface(R1, d, n_after=n, semi_diameter=sd),
                rt.Surface(R2, 100.0 if image is None else image, n_after=1.0)]
    system = rt.System(surfaces, 0, WL, field_angle=field)

    return system.at_paraxial_focus() if image is None else system


# paraxial optics:
def test_singlet_matches_abcd_thick_lens():
    R1, R2, d = 60.0, -80.0, 6.0
    system = singlet(R1, R2, d)
    M = abcd.thick_lens(R1, R2, d, N_GLASS)
    assert np.allclose(system.paraxial().matrix, M)
    assert np.allclose(system.abcd_matrix(), M)

    cp = abcd.cardinal_points(M, d)
    p = system.paraxial()
    assert p.efl == pytest.approx(cp.f_prime)
    assert p.bfl == pytest.approx(cp.bfl)
    assert p.ffl == pytest.approx(cp.ffl)
    # the paraxial focus is the rear focal point:
    assert d + p.image_distance == pytest.approx(cp.F_prime)
    assert p.f_number == pytest.approx(cp.f_prime/20.0)


def test_paraxial_trace_matches_abcd_with_mirrors_and_ideal_lenses():
    surfaces = [rt.Surface(40.0, 5.0, n_after=1.6), rt.Surface(-30.0, 20.0, n_after=1.0),
                rt.IdealLens(50.0, 30.0, semi_diameter=5.0),
                rt.Surface(-100.0, -40.0, mirror=True, conic=-0.5),
                rt.Surface(60.0, -10.0, mirror=True)]
    system = rt.System(surfaces, 2, WL)
    assert np.allclose(system.paraxial().matrix, system.abcd_matrix())
    # the unfolded abcd.OpticalSystem images onto the same plane:
    M = system.to_abcd().matrix
    p = system.paraxial()
    assert np.allclose(M, abcd.compose(system.abcd_matrix(),
                                       abcd.free_space(abs(surfaces[-1].thickness))))
    assert p.image_distance == pytest.approx(-system.sigma[-1]*system.n[-1]
                                             * system.abcd_matrix()[0, 0]/system.abcd_matrix()[1, 0])


def test_finite_object_image_and_magnification():
    f, s = 50.0, 150.0
    system = rt.System([rt.IdealLens(f, 1.0, semi_diameter=5.0)], 0, WL, object_distance=s,
                       object_height=2.0).at_paraxial_focus()
    p = system.paraxial()
    assert p.image_distance == pytest.approx(1/(1/f - 1/s))
    assert p.magnification == pytest.approx(-0.5)
    assert p.image_height == pytest.approx(-1.0)
    # a perfect lens at finite conjugates still forms a sharp on-axis image:
    spot = system.spot_diagram(0.0)
    assert spot.rms < 1e-12


def test_exit_pupil_is_image_of_stop():
    # stop 20 mm in front of a lens with f = 50: the exit pupil is the
    # virtual image of the stop, 33.3 mm in front of the lens, magnified 1.67x:
    surfaces = [rt.Surface(np.inf, 20.0, semi_diameter=4.0), rt.IdealLens(50.0, 50.0)]
    system = rt.System(surfaces, 0, WL)
    p = system.paraxial()
    s_prime, m = abcd.image(abcd.thin_lens(50.0), 20.0)
    assert p.xp_z - 20.0 == pytest.approx(s_prime)
    assert p.xp_radius == pytest.approx(4.0*abs(m))
    assert p.ep_z == 0.0 and p.ep_radius == 4.0

    # stop behind the lens: the entrance pupil is its image in object space
    surfaces = [rt.IdealLens(50.0, 20.0), rt.Surface(np.inf, 30.0, semi_diameter=4.0)]
    p = rt.System(surfaces, 1, WL).paraxial()
    s_prime, m = abcd.image(abcd.thin_lens(50.0), 20.0)  # by symmetry
    assert p.ep_z == pytest.approx(-s_prime)
    assert p.ep_radius == pytest.approx(4.0*abs(m))


def test_entrance_pupil_radius_sets_stop():
    surfaces = [rt.IdealLens(50.0, 20.0), rt.Surface(np.inf, 30.0)]
    system = rt.System(surfaces, 1, WL, entrance_pupil_radius=5.0)
    assert system.paraxial().ep_radius == pytest.approx(5.0)


# exact ray tracing:
def test_flat_interface_follows_snell():
    n1, n2 = 1.0, 1.7
    system = rt.System([rt.Surface(np.inf, 10.0, n_after=n2, semi_diameter=5.0)], 0, WL)
    for theta in np.radians([0.0, 10.0, 30.0, 60.0]):
        bundle = system.trace_pupil(theta, 0.0, np.linspace(-1, 1, 7))
        d = bundle.directions[1]
        assert np.allclose(n2*d[:, 1], n1*np.sin(theta))
        assert np.allclose(np.sum(d**2, axis=1), 1.0)


def test_total_internal_reflection_and_misses():
    # glass to air at 50 deg (beyond the critical angle of 41.3 deg):
    system = rt.System([rt.Surface(np.inf, 5.0, n_after=1.5, semi_diameter=5.0),
                        rt.Surface(np.inf, 5.0, n_after=1.0)], 0, WL, n_object=1.5)
    bundle = system.trace_pupil(np.radians(50.0), 0.0, [0.0, 0.5])
    assert not np.any(bundle.valid)
    assert np.all(np.isnan(bundle.points[-1]))

    # a small sphere misses rays beyond its radius:
    surfaces = [rt.Surface(np.inf, 1.0, semi_diameter=10.0), rt.Surface(5.0, 10.0, n_after=1.5)]
    bundle = rt.System(surfaces, 0, WL).trace_pupil(0.0, 0.0, [0.0, 0.3, 0.8])
    assert list(bundle.valid) == [True, True, False]


def test_vignetting():
    surfaces = [rt.Surface(np.inf, 10.0, semi_diameter=5.0),
                rt.Surface(np.inf, 10.0, semi_diameter=5.5), rt.IdealLens(50.0, 50.0)]
    system = rt.System(surfaces, 0, WL)
    assert np.all(system.trace_pupil(0.0, 0.0, np.linspace(-1, 1, 11)).valid)
    bundle = system.trace_pupil(np.radians(5.0), 0.0, np.linspace(-1, 1, 11))
    # rays above y = 5.5 - 10 tan(5 deg) = 4.625 at the stop are clipped:
    assert list(bundle.valid) == list(np.linspace(-5, 5, 11) <= 4.625)
    m = system.opd(np.radians(5.0), 21)
    assert np.array_equal(np.isnan(m.W[:, 10]), m.py > 4.625/5)


def test_intersection_lies_on_asphere():
    s = rt.Surface(30.0, 10.0, n_after=1.5, conic=-0.7, aspheric=(1e-5, -2e-8, 1e-11),
                   semi_diameter=8.0)
    system = rt.System([s], 0, WL)
    bundle = system.trace_pupil(np.radians(10.0), *np.random.default_rng(0).uniform(-0.7, 0.7, (2, 50)))
    Q = bundle.points[1]
    assert np.allclose(Q[:, 2], s.sag(Q[:, 0]**2 + Q[:, 1]**2), atol=1e-13, rtol=0)


def test_ray_aiming_hits_stop():
    # stop between two lenses (pupil aberrations):
    surfaces = [rt.Surface(30.0, 4.0, n_after=1.6), rt.Surface(-200.0, 8.0, n_after=1.0),
                rt.Surface(np.inf, 8.0, semi_diameter=3.0),
                rt.Surface(40.0, 4.0, n_after=1.6), rt.Surface(-60.0, 40.0, n_after=1.0)]
    system = rt.System(surfaces, 2, WL, field_angle=np.radians(15.0))
    px, py = np.array([0.0, 1.0, 0.0, -1.0, 0.5]), np.array([0.0, 0.0, 1.0, -0.0, -0.5])
    bundle = system.trace_pupil(None, px, py)
    stop = bundle.points[3]
    assert np.allclose(stop[:, 0], 3.0*px, atol=1e-10)
    assert np.allclose(stop[:, 1], 3.0*py, atol=1e-10)
    # without aiming, the chief ray misses the centre of the stop at 15 deg:
    system.ray_aiming = False
    assert abs(system.trace_pupil(None, 0.0, 0.0).points[3, 0, 1]) > 1e-3



@pytest.mark.parametrize("finite", [False, True])
def test_fields_aimed_together_as_one_at_a_time(finite):
    # all fields in one Newton iteration: the same rays as field by field,
    # also where rays at the rim need the continuation (bit-identical with
    # numba; the NumPy trace can round the last bit differently in longer
    # arrays)
    from pyoptics.phone_lens import phone_lens

    system = phone_lens()
    if finite:
        system = rt.System(system.surfaces, system.stop_index, system.wavelength,
                           object_distance=300.0, object_height=150.0)
    fields = [0.0, 0.4*system.max_field, (0.3*system.max_field, 0.8*system.max_field),
              system.max_field]
    phi = np.linspace(0, 2*np.pi, 25)
    px, py = np.concatenate([0.5*np.sin(phi), np.sin(phi)]), np.concatenate([0.5*np.cos(phi), np.cos(phi)])
    together = system._rays_fields(fields, px, py, aim=True)
    for f, r in zip(fields, together):
        alone = rt.System.__new__(rt.System)
        alone.__dict__.update({k: v for k, v in system.__dict__.items() if k != "_aim_cache"})
        one = alone.rays(f, px, py, aim=True)
        assert np.allclose(r.points, one.points, rtol=0, atol=1e-13, equal_nan=True)
        assert np.allclose(r.directions, one.directions, rtol=0, atol=1e-13, equal_nan=True)


# wavefronts:
def test_parabolic_mirror_is_perfect_on_axis():
    system = rt.System([rt.Surface(-200.0, -100.0, conic=-1.0, mirror=True, semi_diameter=25.0)],
                       0, WL)
    assert np.nanmax(np.abs(system.opd(0.0, 33).W)) < 1e-6
    assert system.strehl(0.0) == pytest.approx(1.0, abs=1e-10)
    # paraboloid: conic and sphere contributions to S_I cancel
    assert system.seidel().total[0] == pytest.approx(0.0, abs=1e-15)
    # a spherical mirror is not perfect; its W040 matches the Seidel sum:
    sphere = rt.System([rt.Surface(-200.0, -100.0, mirror=True, semi_diameter=10.0)], 0, WL)
    c = sphere.zernike(0.0, 9)
    assert c[8]*6 == pytest.approx(sphere.seidel().W040, rel=1e-2)


def test_refracting_ellipsoid_is_perfect():
    # collimated light focused into glass by an ellipsoid with K = -1/n**2:
    n, R = 1.8, 20.0
    surface = rt.Surface(R, n*R/(n - 1), n_after=n, conic=-1/n**2, semi_diameter=10.0)
    system = rt.System([surface], 0, WL)
    assert np.nanmax(np.abs(system.opd(0.0, 33).W)) < 1e-6


def test_ideal_lens_is_perfect_at_any_field():
    system = rt.System([rt.IdealLens(100.0, 100.0, semi_diameter=10.0)], 0, WL,
                       field_angle=np.radians(10.0))
    for field in np.radians([0.0, 5.0, 10.0]):
        assert np.nanmax(np.abs(system.opd(field, 21).W)) < 1e-8
        spot = system.spot_diagram(field)
        assert spot.rms < 1e-10
    assert system.trace_pupil(None).points[-1, 0, 1] == pytest.approx(100*np.tan(np.radians(10)))


def test_defocus_matches_angular_spectrum_phase():
    # image plane dz behind the focus of a perfect system: the pupil phase is
    # that of the angular spectrum propagator, k n dz (cos(alpha) - 1)
    f, dz, a = 100.0, 0.05, 20.0
    system = rt.System([rt.IdealLens(f, f + dz, semi_diameter=a)], 0, WL)
    m = system.opd(0.0, 41, units="length")
    PX, PY = np.meshgrid(m.px, m.py)
    sin_alpha = np.sin(np.arctan(a*np.hypot(PX, PY)/f))
    expected = dz*(np.sqrt(1 - sin_alpha**2) - 1)
    ok = np.isfinite(m.W)
    assert np.allclose(m.W[ok], expected[ok], atol=1e-3*dz*np.max(sin_alpha)**2)


def test_plano_convex_spherical_aberration_against_seidel():
    for R1, R2 in ((51.68, np.inf), (np.inf, -51.68)):
        system = singlet(R1, R2, 2.0, sd=4.0)
        seidel = system.seidel(0.0)
        m = system.opd(0.0, 41)
        PX, PY = np.meshgrid(m.px, m.py)
        ok = np.isfinite(m.W)
        r2 = PX[ok]**2 + PY[ok]**2
        c = np.linalg.lstsq(np.column_stack([np.ones_like(r2), r2, r2**2]), m.W[ok], rcond=None)[0]
        assert c[2] == pytest.approx(seidel.W040, rel=0.02)
        assert seidel.W040 < 0  # undercorrected

        # thin lens formula (Welford, Aberrations of Optical Systems, 7.4):
        n, h = N_GLASS, 4.0
        c1 = 0 if np.isinf(R1) else 1/R1
        c2 = 0 if np.isinf(R2) else 1/R2
        K = (n - 1)*(c1 - c2)
        B = (c1 + c2)/(c1 - c2)
        C = -1.0  # object at infinity
        S_I = h**4*K**3/4*((n/(n - 1))**2 + (n + 2)/(n*(n - 1)**2)*(B + 2*(n**2 - 1)/(n + 2)*C)**2
                           - n/(n + 2)*C**2)
        assert seidel.total[0] == pytest.approx(S_I, rel=0.05)
    # convex side towards the object is much better:
    assert singlet(51.68, np.inf, 2.0).seidel(0.0).total[0] < \
        0.3*singlet(np.inf, -51.68, 2.0).seidel(0.0).total[0]


def test_field_aberrations_against_seidel():
    # stop 15 mm in front of a meniscus, small aperture and field
    surfaces = [rt.Surface(np.inf, 15.0, semi_diameter=1.0),
                rt.Surface(-40.0, 3.0, n_after=N_GLASS), rt.Surface(-20.0, 80.0, n_after=1.0)]
    field = np.radians(3.0)
    system = rt.System(surfaces, 0, WL, field_angle=field).at_paraxial_focus()
    seidel = system.seidel()
    m = system.opd(field, 41)
    PX, PY = np.meshgrid(m.px, m.py)
    ok = np.isfinite(m.W)
    x, y = PX[ok], PY[ok]
    r2 = x**2 + y**2
    A = np.column_stack([np.ones_like(x), r2, r2**2, r2*y, y**2, y])
    c = np.linalg.lstsq(A, m.W[ok], rcond=None)[0]
    assert c[2] == pytest.approx(seidel.W040, rel=0.05)
    assert c[3] == pytest.approx(seidel.W131, rel=0.05)
    assert c[4] == pytest.approx(seidel.W222, rel=0.05)
    assert c[1] == pytest.approx(seidel.W220, rel=0.05)
    # distortion: the real chief ray misses the paraxial image height by
    # eps = -dW311/drho/(n' u') with the marginal ray slope u':
    p = system.paraxial()
    eps = system.trace_pupil(field).points[-1, 0, 1] - p.image_height
    u = p.marginal[-1, 1]
    assert eps == pytest.approx(-seidel.W311*WL/u, rel=0.05)


def test_asphere_corrects_spherical_aberration():
    system = singlet(51.68, np.inf, 2.0, sd=8.0)
    S_I = system.seidel(0.0).total[0]
    # A4 r**4 on the first surface adds 8 A4 (n' - n) h**4 to S_I:
    A4 = -S_I/(8*(N_GLASS - 1)*8.0**4)
    corrected = system.copy()
    corrected.surfaces[0].aspheric = (A4,)
    assert corrected.seidel(0.0).total[0] == pytest.approx(0.0, abs=1e-12)
    assert corrected.rms_opd(0.0) < 0.05*system.rms_opd(0.0)


def test_zernike_fit_of_defocus():
    f, dz, a = 100.0, 0.02, 5.0
    system = rt.System([rt.IdealLens(f, f + dz, semi_diameter=a)], 0, WL)
    c = system.zernike(0.0, 9)
    # paraxial defocus -n dz NA**2 rho**2/2 = -dz NA**2/4 (2 rho**2 - 1) + piston
    NA = a/np.hypot(a, f)
    assert c[3] == pytest.approx(-dz*NA**2/4/WL, rel=1e-2)
    assert np.allclose(c[[1, 2, 4, 5, 6, 7]], 0, atol=1e-9)


# hand-off to imaging:
def test_perfect_lens_psf_is_airy():
    a, f = 5.0, 100.0
    system = rt.System([rt.Surface(-2*f, -f, conic=-1.0, mirror=True, semi_diameter=a)], 0, WL)
    NA = system.pupil(0.0).NA
    assert NA == pytest.approx(np.sin(np.arctan(a/(f - a**2/(4*f)))), rel=1e-3)
    x = grid1d(-0.1, 0.1, 128)
    psf = system.psf(x, x, 0.0)
    assert np.abs(psf[64, 64])**2 == pytest.approx(1.0, abs=1e-3)
    assert np.allclose(np.abs(psf[64])**2, airy_pattern(x, NA, WL), atol=2e-3)
    assert system.strehl(0.0) == pytest.approx(1.0)


def test_psf_centroid_matches_spot_centroid():
    # coma: the PSF is offset from the chief ray in the same direction and by
    # the same amount as the ray centroid (exact for a uniform pupil)
    surfaces = [rt.Surface(np.inf, 30.0, semi_diameter=3.0), rt.Surface(40.0, 3.0, n_after=1.7),
                rt.Surface(np.inf, 60.0, n_after=1.0)]
    field = np.radians(4.0)
    system = rt.System(surfaces, 0, WL, field_angle=field).at_paraxial_focus()
    spot = system.spot_diagram(field, 61)
    x = grid1d(-0.08, 0.08, 256)
    I = np.abs(system.psf(x, x, field, N=64))**2
    X, Y = np.meshgrid(x, x)
    cy = np.sum(Y*I)/np.sum(I)
    assert abs(spot.centroid[1]) > 2e-3
    assert cy == pytest.approx(spot.centroid[1], rel=0.1)


def test_strehl_matches_imaging():
    from pyoptics import imaging
    system = singlet(51.68, np.inf, 2.0, sd=5.0)
    pupil = system.pupil(0.0, 64)
    x = grid1d(-0.1, 0.1, 128)
    S = imaging.strehl_ratio(x, x, pupil.NA, pupil.k, pupil.mask, pupil.phase)
    assert 0.2 < S < 0.95
    assert S == pytest.approx(system.strehl(0.0), rel=0.03)


def test_dispersion_from_material():
    surfaces = [rt.Surface(50.0, 4.0, material=(N_GLASS, 64.17), semi_diameter=5.0),
                rt.Surface(-50.0, 50.0, n_after=1.0)]
    system = rt.System(surfaces, 0, 587.5618e-6)
    assert system.n[1] == pytest.approx(N_GLASS)
    efl_F = system.with_wavelength(486.1327e-6).paraxial().efl
    efl_C = system.with_wavelength(656.2725e-6).paraxial().efl
    # thin lens: longitudinal colour f/V
    assert efl_C - efl_F == pytest.approx(system.paraxial().efl/64.17, rel=0.02)


# tilts and decentres:
def doublet_surfaces(first_thickness=10.0):
    return [rt.Surface(np.inf, first_thickness, semi_diameter=3.0),
            rt.Surface(40.0, 3.0, n_after=1.7), rt.Surface(np.inf, 55.0, n_after=1.0)]


def test_tilting_the_whole_system_equals_a_field_angle():
    theta = np.radians(3.0)
    system = rt.System(doublet_surfaces(), 0, WL).at_paraxial_focus()
    tilted = rt.System([rt.CoordinateBreak(tilt=(theta, 0, 0))] + system.surfaces, 1, WL)
    assert tilted.tilted and not system.tilted
    W0 = system.opd(theta, 21).W
    W1 = tilted.opd(0.0, 21).W
    assert np.nanmax(np.abs(W0)) > 0.1
    assert np.allclose(W0, W1, atol=1e-6, equal_nan=True)
    # a decentre of everything by dy is invisible for collimated light:
    shifted = rt.System([rt.CoordinateBreak(decenter=(0, 2.0))] + system.surfaces, 1, WL)
    assert np.allclose(system.opd(theta, 21).W, shifted.opd(theta, 21).W, atol=1e-6,
                       equal_nan=True)
    assert np.allclose(shifted.trace_pupil(theta).points[-1, 0, 1],
                       system.trace_pupil(theta).points[-1, 0, 1] + 2.0)


def test_x_field_is_a_rotated_y_field():
    a = np.radians(3.0)
    system = rt.System(doublet_surfaces(), 0, WL).at_paraxial_focus()
    W_y = system.opd(a, 21).W
    W_x = system.opd((a, 0.0), 21).W
    assert np.allclose(W_x, W_y.T, atol=1e-8, equal_nan=True)
    assert system.trace_pupil((a, 0.0)).points[-1, 0, 0] == \
        pytest.approx(system.trace_pupil(a).points[-1, 0, 1])


def test_fold_mirror_does_not_change_the_image():
    theta = np.radians(2.0)
    system = rt.System(doublet_surfaces(), 0, WL).at_paraxial_focus()
    d_img = system.surfaces[-1].thickness
    # fold the beam by 90 deg with a 45 deg mirror 20 mm behind the lens:
    folded = system.copy().surfaces
    folded[-1].thickness = 20.0
    folded += [rt.CoordinateBreak(tilt=(np.pi/4, 0, 0)), rt.Surface(np.inf, 0.0, mirror=True),
               rt.CoordinateBreak(tilt=(np.pi/4, 0, 0), thickness=-(d_img - 20.0))]
    folded = rt.System(folded, 0, WL)
    assert folded.paraxial().efl == pytest.approx(system.paraxial().efl)
    assert -folded.paraxial().image_distance + 20.0 == pytest.approx(d_img)
    assert np.allclose(folded.opd(theta, 21).W, system.opd(theta, 21).W, atol=1e-6,
                       equal_nan=True)
    # a_x > 0 turns +z towards -y, so the mirror sends the beam to +y and the
    # final local z axis points to -y (light travels in local -z):
    origin, R = folded.frames()[1]
    assert origin[1] == pytest.approx(d_img - 20.0)
    assert np.allclose(R[:, 2], [0, -1, 0], atol=1e-12)
    spot = folded.spot_diagram(0.0)
    assert spot.rms == pytest.approx(system.spot_diagram(0.0).rms)


def test_decentred_ideal_lens_moves_the_focus():
    dy = 1.5
    system = rt.System([rt.Surface(np.inf, 1.0, semi_diameter=4.0),
                        rt.IdealLens(50.0, 50.0, decenter=(0.0, dy))], 0, WL)
    bundle = system.trace_pupil(0.0, *np.random.default_rng(1).uniform(-0.7, 0.7, (2, 20)))
    assert np.allclose(bundle.points[-1, :, 1], dy, atol=1e-12)
    assert system.spot_diagram(0.0).rms < 1e-12


def test_tilted_plate_shifts_rays_laterally():
    # a plane parallel plate of thickness d tilted by theta displaces a ray by
    # d sin(theta) (1 - cos(theta)/sqrt(n**2 - sin(theta)**2))
    n, d, theta = 1.5, 10.0, np.radians(30.0)
    surfaces = [rt.Surface(np.inf, 5.0, semi_diameter=2.0),
                rt.Surface(np.inf, d/np.cos(theta), n_after=n, tilt=(theta, 0, 0)),
                rt.Surface(np.inf, 30.0, n_after=1.0, tilt=(theta, 0, 0))]
    # thickness along the axis: the second face is d/cos(theta) further in z
    system = rt.System(surfaces, 0, WL)
    ray = system.trace_pupil(0.0, 0.0, 0.0)
    shift = d*np.sin(theta)*(1 - np.cos(theta)/np.sqrt(n**2 - np.sin(theta)**2))
    assert np.allclose(ray.directions[-1, 0], [0, 0, 1])
    assert abs(ray.points[-1, 0, 1]) == pytest.approx(shift, rel=1e-10)


def test_tilted_image_plane():
    # a perfect lens at field theta images onto a plane through the focus
    # tilted by beta about x (normal (0, -sin(beta), cos(beta))): the chief
    # ray y = z tan(theta) meets the plane z = f + y tan(beta) at
    # y = f tan(theta)/(1 - tan(beta) tan(theta))
    f, beta, theta = 100.0, np.radians(10.0), np.radians(5.0)
    system = rt.System([rt.IdealLens(f, f, semi_diameter=10.0)], 0, WL,
                       image_tilt=(beta, 0, 0))
    chief = system.trace_pupil(theta)
    y = f*np.tan(theta)/(1 - np.tan(beta)*np.tan(theta))
    assert chief.points[-1, 0, 1] == pytest.approx(y)
    assert chief.points[-1, 0, 2] == pytest.approx(f + y*np.tan(beta))
    assert abs(system.to_image_frame(chief.points[-1])[0, 2]) < 1e-12
    # on axis, the focus lies in the plane; off axis the tilted plane defocuses
    assert system.spot_diagram(0.0).rms < 1e-12
    assert system.spot_diagram(theta).rms > 1e-3


def test_object_space_telecentric_system():
    # 4f relay with the stop in the common focal plane: chief rays are parallel
    # to the axis in object space, the entrance pupil lies at infinity
    f1, f2 = 100.0, 50.0
    system = rt.System([rt.IdealLens(f1, f1), rt.Surface(np.inf, f2, semi_diameter=5.0),
                        rt.IdealLens(f2, f2)], 1, WL, object_distance=f1, object_height=3.0)
    assert np.isinf(system.paraxial().ep_z)
    assert system.paraxial().magnification == pytest.approx(-f2/f1)
    chief = system.trace_pupil(3.0)
    assert np.allclose(chief.directions[0, 0], [0, 0, 1])
    assert chief.points[-1, 0, 1] == pytest.approx(-1.5)
    assert system.spot_diagram(3.0).rms < 1e-12
    # the rim rays fill the stop:
    rim = system.trace_pupil(3.0, [1.0, 0.0], [0.0, -1.0])
    assert np.allclose(np.hypot(rim.points[2, :, 0], rim.points[2, :, 1]), 5.0)


def test_fused_silica_index():
    # Malitson: n = 1.4585 at the d line, about 1.5084 at KrF
    assert rt.fused_silica(587.6) == pytest.approx(1.4585, abs=1e-4)
    assert rt.fused_silica(248.3) == pytest.approx(1.5084, abs=1e-4)


def test_caldwell_lithography_lens():
    lens = rt.caldwell_krf_lens()
    p = lens.paraxial()
    length = 107.954 + sum(s.thickness for s in lens.surfaces)
    assert length == pytest.approx(1000.0, abs=0.05)
    assert p.magnification == pytest.approx(-0.25, abs=1e-4)
    assert lens.pupil(0.0, 33).NA == pytest.approx(0.56, abs=2e-3)
    for h in (0.0, 23.4, 46.8):
        chief = lens.trace_pupil(h)
        # telecentric on both sides and the image at -h/4:
        assert abs(chief.directions[0, 0, 1]) < 5e-3
        assert abs(chief.directions[-1, 0, 1]) < 5e-3
        assert chief.points[-1, 0, 1] == pytest.approx(-h/4, abs=2e-3)
        # nearly diffraction limited (Marechal: 0.07 waves RMS)
        assert lens.rms_opd(h, 33) < 0.1
    assert lens.rms_opd(0.0, 33) < 0.05


def test_axial_shift_of_an_element():
    # a thin lens f = 50 between object and image plane 200 mm apart; moving
    # it changes the image distance as the lens equation says
    f, s = 50.0, 100.0
    system = rt.System([rt.IdealLens(f, 100.0, semi_diameter=5.0)], 0, WL, object_distance=s)
    moved = system.with_axial_shift(0, 0, 10.0)
    assert moved.object_distance + moved.surfaces[-1].thickness == pytest.approx(200.0)
    s1 = s + 10.0
    assert moved.paraxial().image_distance == pytest.approx(1/(1/f - 1/s1))
    # a lens inside a system: the gaps around it change, the rest stays
    lens = rt.caldwell_krf_lens()
    moved = lens.with_axial_shift(4, 5, 0.01)
    assert moved.vertex_z[4] - lens.vertex_z[4] == pytest.approx(0.01)
    assert moved.vertex_z[6] == pytest.approx(lens.vertex_z[6])
    assert moved.image_z == pytest.approx(lens.image_z)


def test_radius_change_of_a_surface():
    # thick singlet: the paraxial matrix follows the thick lens with the new radius
    R1, R2, d = 60.0, -80.0, 6.0
    system = singlet(R1, R2, d)
    for i, dR in ((0, 0.5), (1, -1.0)):
        changed = system.with_radius_change(i, dR)
        R = [R1, R2]
        R[i] += dR
        assert np.allclose(changed.paraxial().matrix, abcd.thick_lens(R[0], R[1], d, N_GLASS))
        assert system.surfaces[i].R == [R1, R2][i]  # the original is unchanged
    # a flatter front surface weakens the lens: the focus moves behind the
    # fixed image plane, and the real rays see the same defocus as an image
    # plane moved towards the lens
    changed = system.with_radius_change(0, 0.5)
    assert changed.image_z == pytest.approx(system.image_z)
    assert changed.paraxial().image_distance > changed.surfaces[-1].thickness
    dZ4 = changed.zernike(0.0, 9, N=33)[3] - system.zernike(0.0, 9, N=33)[3]
    assert dZ4 != 0.0
    assert np.sign(dZ4) == np.sign(system.with_image_distance(
        system.surfaces[-1].thickness - 0.1).zernike(0.0, 9, N=33)[3] - system.zernike(0.0, 9, N=33)[3])
    # a central difference of the power against the thick lens formula
    h = 1e-3

    def P(R):
        return -abcd.thick_lens(R, R2, d, N_GLASS)[1, 0]

    dP = (system.with_radius_change(0, h).power() - system.with_radius_change(0, -h).power())/(2*h)
    assert dP == pytest.approx((P(R1 + h) - P(R1 - h))/(2*h), rel=1e-6)
    assert dP == pytest.approx(-(N_GLASS - 1)/R1**2, rel=0.05)
    # planes and ideal lenses have no radius to change
    with pytest.raises(ValueError):
        singlet(R2=np.inf).with_radius_change(1, 1.0)
    ideal = rt.System([rt.IdealLens(50.0, 50.0, semi_diameter=5.0)], 0, WL)
    with pytest.raises(ValueError):
        ideal.with_radius_change(0, 1.0)


def test_index_change_of_a_medium():
    R1, R2, d, dn = 60.0, -80.0, 6.0, 1e-3
    system = singlet(R1, R2, d)
    changed = system.with_index_change(0, dn)
    assert changed.n[1] == pytest.approx(N_GLASS + dn)
    assert changed.n[2] == pytest.approx(1.0)
    assert np.allclose(changed.paraxial().matrix, abcd.thick_lens(R1, R2, d, N_GLASS + dn))
    # real rays: the same as a system built with the changed index
    rebuilt = rt.System([rt.Surface(R1, d, n_after=N_GLASS + dn, semi_diameter=10.0),
                         rt.Surface(R2, system.surfaces[-1].thickness, n_after=1.0)], 0, WL)
    assert changed.rms_opd(0.0, 33) == pytest.approx(rebuilt.rms_opd(0.0, 33), rel=1e-9)
    assert np.allclose(changed.trace_pupil(0.0).points[-1], rebuilt.trace_pupil(0.0).points[-1])
    # the change carries through dummy surfaces inside the medium and applies
    # at every wavelength (dispersion of a glass (n_d, V_d) unchanged)
    surfaces = [rt.Surface(R1, d/2, material=(N_GLASS, 64.2), semi_diameter=10.0),
                rt.Surface(np.inf, d/2),
                rt.Surface(R2, 100.0, n_after=1.0)]
    glass = rt.System(surfaces, 0, WL)
    assert np.allclose(glass.with_index_change(0, dn).n - glass.n, [0.0, dn, dn, 0.0])
    other = glass.with_wavelength(0.45e-3)
    assert np.allclose(other.with_index_change(0, dn).n - other.n, [0.0, dn, dn, 0.0])
    # repeated changes add up
    twice = glass.with_index_change(0, dn).with_index_change(0, dn)
    assert twice.n[1] == pytest.approx(glass.n[1] + 2*dn)
    # a surface that does not start a new medium
    with pytest.raises(ValueError):
        glass.with_index_change(1, dn)
    with pytest.raises(ValueError):
        rt.Surface(R1, d, index_offset=dn)
    # one element of the Caldwell lens: only its glass changes
    lens = rt.caldwell_krf_lens()
    diff = lens.with_index_change(4, 1e-5).n - lens.n
    assert diff[5] == pytest.approx(1e-5)
    assert np.allclose(np.delete(diff, 5), 0.0)


# double pass and ray maps:
def test_rays_from_the_centre_of_curvature_hit_the_vertex_branch():
    # all rays start in the centre of curvature (b = 0 in the quadric):
    s = rt.Surface(-30.0, semi_diameter=10.0)
    d = np.array([[0.0, 0.1, 1.0], [0.0, -0.2, 1.0], [0.1, 0.1, 1.0]])
    d /= np.linalg.norm(d, axis=1)[:, None]
    P = np.tile([0.0, 0.0, -30.0], (3, 1))
    t = s.intersect(P, d)
    np.testing.assert_allclose(t, 30.0)
    Q = P + t[:, None]*d
    np.testing.assert_allclose(Q[:, 2], s.sag(Q[:, 0]**2 + Q[:, 1]**2), atol=1e-12)


def fizeau(z_vertex, R_test, decenter=(0.0, 0.0), reference=False):
    """Fizeau with a transmission sphere made of a refracting ellipsoid
    (perfect focus in glass) and a reference surface concentric with the
    focus; a test sphere with the vertex at z_vertex."""

    n, R1, t = 1.5, 20.0, 5.0
    R2 = n*R1/(n - 1) - t
    front = [rt.Surface(R1, t, n_after=n, conic=-1/n**2, semi_diameter=8.0)]
    if reference:
        front.append(rt.Surface(R2, mirror=True))
    else:
        front += [rt.Surface(R2, z_vertex - t, n_after=1.0),
                  rt.Surface(R_test, mirror=True, decenter=decenter)]

    return rt.System(rt.double_pass(front, image_distance=-5.0), 0, WL), n*R1/(n - 1)


def test_double_pass_media_and_thicknesses():
    system, F = fizeau(50.0, 20.0)
    assert len(system.surfaces) == 5
    np.testing.assert_allclose(system.n, [1, 1.5, 1, 1, 1.5, 1])
    np.testing.assert_allclose(system.vertex_z, [0, 5, 50, 5, 0])
    assert system.image_z == -5.0
    with pytest.raises(ValueError):
        rt.double_pass([rt.Surface(10.0, 5.0, n_after=1.5)])


@pytest.mark.parametrize("R_test", [20.0, -15.0])
def test_fizeau_nulls_in_confocal_and_cats_eye(R_test):
    ref, F = fizeau(None, None, reference=True)
    x = np.linspace(-9, 9, 64)
    W_ref = ref.ray_map(x, x, 0.0, N=48)
    for z in (F - R_test, F):
        W = fizeau(z, R_test)[0].ray_map(x, x, 0.0, N=48)
        m = W.mask & W_ref.mask
        assert np.sum(m) > 0.5*m.size
        dW = (W.opl - W_ref.opl)[m]
        assert np.ptp(dW) < 1e-8
    # the test beam and the reference both return collimated:
    np.testing.assert_allclose(np.abs(W_ref.directions[W_ref.mask][:, 2]), 1.0, atol=1e-12)


def test_ray_map_of_a_displaced_test_sphere():
    from pyoptics.interferometry import fit_sphere_displacement

    ref, F = fizeau(None, None, reference=True)
    x = np.linspace(-9, 9, 96)
    W_ref = ref.ray_map(x, x, 0.0, N=64)
    d = np.array([1e-3, -0.5e-3, 2e-3])
    R_test = 20.0
    W = fizeau(F - R_test + d[2], R_test, decenter=d[:2])[0].ray_map(x, x, 0.0, N=64, surface=1)
    phase = 2*np.pi*(W.opl - W_ref.opl)/WL
    d_fit, res = fit_sphere_displacement(phase, W.directions, WL, mask=W.mask & W_ref.mask)
    np.testing.assert_allclose(d_fit, d, atol=2e-6)


# Zernike surfaces (freeform departures):
def _zernike_window(zernike, R=np.inf, n=N_GLASS):
    """Plane window with a Zernike departure on its front face, collimated beam."""

    front = rt.ZernikeSurface(R, 3.0, n_after=n, semi_diameter=12.0, zernike=zernike,
                              norm_radius=10.0)
    return rt.System([front, rt.Surface(np.inf, 5.0, n_after=1.0, semi_diameter=12.0)], 0, WL,
                     entrance_pupil_radius=10.0)


def test_zernike_surface_without_departure_is_the_base_surface():
    plain = singlet(R1=60.0, R2=-80.0)
    zs = plain.copy()
    s = zs.surfaces[0]
    zs.surfaces[0] = rt.ZernikeSurface(s.R, s.thickness, n_after=s.n_after, semi_diameter=s.semi_diameter)
    p = np.linspace(-1, 1, 11)
    a, b = plain.trace_pupil(0.0, 0.3*p, p), zs.trace_pupil(0.0, 0.3*p, p)
    assert np.array_equal(a.valid, b.valid)
    assert np.allclose(a.points, b.points, atol=1e-10, equal_nan=True)
    assert np.allclose(a.opl, b.opl, atol=1e-10, equal_nan=True)


@pytest.mark.parametrize("j", [5, 8, 11, 12, 15])
def test_zernike_surface_sag_and_optical_path(j):
    from pyoptics.bases import fringe_zernike

    c = 2e-4
    system = _zernike_window({j: c})
    rng = np.random.default_rng(j)
    r, phi = np.sqrt(rng.random(50)), 2*np.pi*rng.random(50)
    px, py = 0.95*r*np.cos(phi), 0.95*r*np.sin(phi)
    b = system.trace_pupil(0.0, px, py)
    Q = b.points[1]
    s = system.surfaces[0]
    # the intersections lie on the surface:
    assert np.allclose(Q[:, 2], s.sag_xy(Q[:, 0], Q[:, 1]), atol=1e-13)
    assert np.allclose(Q[:, 2], c*fringe_zernike(j, Q[:, 0]/10.0, Q[:, 1]/10.0), atol=1e-13)
    # thin element in a collimated beam: OPL changes by -(n - 1) times the departure
    # (up to the tiny walk-off of the rays in the window, second order in the slopes)
    opl = b.opl[2] - system.trace_pupil(0.0, 0.0, 0.0).opl[2, 0]
    dep = c*(fringe_zernike(j, px, py) - fringe_zernike(j, 0.0, 0.0))
    assert np.allclose(opl, -(N_GLASS - 1)*dep, atol=1e-3*c)


def test_zernike_surface_normal_matches_finite_differences():
    s = rt.ZernikeSurface(40.0, conic=-0.5, aspheric=(1e-6,), zernike={7: 1e-3, 10: -5e-4},
                          norm_radius=8.0)
    x, y = np.array([0.0, 1.3, -4.0, 6.5]), np.array([0.0, -2.2, 3.1, 0.4])
    h = 1e-5
    gx = (s.sag_xy(x + h, y) - s.sag_xy(x - h, y))/(2*h)
    gy = (s.sag_xy(x, y + h) - s.sag_xy(x, y - h))/(2*h)
    N = np.stack([-gx, -gy, np.ones_like(x)], axis=-1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    Q = np.column_stack([x, y, s.sag_xy(x, y)])
    assert np.allclose(s.normal(Q), N, atol=1e-8)


def test_zernike_surface_wavefront_fit():
    # trefoil on the window: the Fringe fit of the OPD finds it (and nothing else)
    c = 3e-4
    system = _zernike_window({10: c})
    system.surfaces[-1].thickness = 0.0
    lens = rt.System(system.surfaces + [rt.IdealLens(100.0, 100.0)], 0, WL, entrance_pupil_radius=10.0)
    coeffs = lens.zernike(0.0, 16, 48)
    expected = -(N_GLASS - 1)*c/WL
    assert coeffs[9] == pytest.approx(expected, rel=0.02)
    others = np.delete(coeffs, [0, 9])
    assert np.max(np.abs(others)) < 1e-3*abs(expected)


@pytest.mark.parametrize("ordering", ["noll", "standard"])
def test_zernike_surface_noll_ordering_sag(ordering):
    # Zemax "Zernike Standard Sag": Noll ordering, RMS-normalized terms
    c5, c8, c11 = 2e-4, -1e-4, 5e-5
    zs = {5: c5, 8: c8, 11: c11}
    system = _zernike_window(zs)
    system.surfaces[0] = rt.ZernikeSurface(np.inf, 3.0, n_after=N_GLASS, semi_diameter=12.0,
                                           zernike=zs, norm_radius=10.0, ordering=ordering)
    s = system.surfaces[0]
    assert s.ordering == "noll"
    rng = np.random.default_rng(7)
    r, phi = np.sqrt(rng.random(40)), 2*np.pi*rng.random(40)
    b = system.trace_pupil(0.0, 0.95*r*np.cos(phi), 0.95*r*np.sin(phi))
    Q = b.points[1]
    rho, p = np.hypot(Q[:, 0], Q[:, 1])/10.0, np.arctan2(Q[:, 1], Q[:, 0])
    expected = (c5*np.sqrt(6)*rho**2*np.sin(2*p) + c8*np.sqrt(8)*(3*rho**3 - 2*rho)*np.cos(p)
                + c11*np.sqrt(5)*(6*rho**4 - 6*rho**2 + 1))
    assert np.allclose(Q[:, 2], expected, atol=1e-13)


def test_zernike_surface_noll_equals_rescaled_fringe():
    # Noll Z11 = sqrt(5) Fringe Z9, Noll Z7 = sqrt(8) Fringe Z8, Noll Z6 = sqrt(6) Fringe Z5
    noll = {11: 1e-4, 7: -2e-4, 6: 3e-4}
    fringe = {9: np.sqrt(5)*1e-4, 8: -np.sqrt(8)*2e-4, 5: np.sqrt(6)*3e-4}
    kw = dict(R=40.0, conic=-0.3, norm_radius=8.0)
    a = rt.ZernikeSurface(zernike=noll, ordering="noll", **kw)
    b = rt.ZernikeSurface(zernike=fringe, **kw)
    x, y = np.meshgrid(np.linspace(-7, 7, 9), np.linspace(-7, 7, 9))
    assert np.allclose(a.sag_xy(x, y), b.sag_xy(x, y), atol=1e-15)
    Q = np.column_stack([x.ravel(), y.ravel(), a.sag_xy(x, y).ravel()])
    assert np.allclose(a.normal(Q), b.normal(Q), atol=1e-14)
    with pytest.raises(ValueError):
        rt.ZernikeSurface(zernike={4: 1e-4}, ordering="ansi")


def test_zernike_surface_noll_wavefront_fit():
    # Noll Z5 (sqrt(6) rho^2 sin 2 phi) on the window shows up as Fringe Z6 in System.zernike()
    c = 2e-4
    system = _zernike_window({})
    system.surfaces[0] = rt.ZernikeSurface(np.inf, 3.0, n_after=N_GLASS, semi_diameter=12.0,
                                           zernike={5: c}, norm_radius=10.0, ordering="noll")
    system.surfaces[-1].thickness = 0.0
    lens = rt.System(system.surfaces + [rt.IdealLens(100.0, 100.0)], 0, WL, entrance_pupil_radius=10.0)
    coeffs = lens.zernike(0.0, 16, 48)
    expected = -(N_GLASS - 1)*np.sqrt(6)*c/WL
    assert coeffs[5] == pytest.approx(expected, rel=0.02)
    # (the walk-off of the rays in the window leaves a little secondary astigmatism, Z13)
    assert np.max(np.abs(np.delete(coeffs, [0, 5]))) < 5e-3*abs(expected)


def test_zernike_surface_tilted_and_decentred_intersections():
    # the intersections lie on the departure in the local (displaced) frame
    zs = rt.ZernikeSurface(-60.0, 5.0, n_after=N_GLASS, semi_diameter=12.0, norm_radius=10.0,
                           zernike={6: 3e-3, 7: -2e-3, 22: 1e-3}, ordering="noll",
                           decenter=(0.4, -0.7), tilt=(0.02, -0.01, 0.3))
    system = rt.System([zs, rt.Surface(np.inf, 20.0, n_after=1.0, semi_diameter=14.0)], 0, WL,
                       entrance_pupil_radius=9.0)
    p = np.linspace(-0.9, 0.9, 7)
    PX, PY = np.meshgrid(p, p)
    b = system.trace_pupil(0.0, PX.ravel(), PY.ravel())
    origin, Rm = system.frames()[0][0]
    s = system.surfaces[0]
    Q = b.points[1]
    L = (Q - origin) @ Rm
    ok = np.all(np.isfinite(L), axis=1)
    assert ok.sum() > 30
    assert np.allclose(L[ok, 2], s.sag_xy(L[ok, 0], L[ok, 1]), atol=1e-12)


def test_draw_xz_plane_of_a_rotated_system():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def build(dec):
        return rt.System([rt.Surface(np.inf, 5.0, semi_diameter=8.0),
                          rt.Surface(50.0, 5.0, n_after=N_GLASS, semi_diameter=12.0, decenter=dec),
                          rt.Surface(-50.0, 90.0, n_after=1.0, semi_diameter=12.0, decenter=dec)],
                         0, WL)

    fig, (a, b) = plt.subplots(1, 2)
    build((0.0, 0.7)).draw(a, plane="yz")
    build((0.7, 0.0)).draw(b, plane="xz")
    for la, lb in zip(a.get_lines(), b.get_lines()):
        assert np.allclose(la.get_xydata(), lb.get_xydata(), atol=1e-9, equal_nan=True)
    assert b.get_ylabel() == "x"
    with pytest.raises(ValueError):
        build((0.0, 0.0)).draw(a, plane="xy")
    plt.close(fig)



def test_draw_shows_a_dummy_stop_as_diaphragm_blades():
    """A flat stop without a material is drawn as two blades outside its
    aperture, not as a line across it, and no lens rim is drawn through it,
    even in a liquid (the iris between cornea and lens of an eye)."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    system = rt.System([rt.Surface(8.0, 0.5, n_after=1.376, semi_diameter=6.0),
                        rt.Surface(6.5, 3.0, n_after=1.336, semi_diameter=6.0),
                        rt.Surface(np.inf, 0.0, semi_diameter=2.0),
                        rt.Surface(10.0, 4.0, n_after=1.42, semi_diameter=5.0),
                        rt.Surface(-6.0, 16.0, n_after=1.336, semi_diameter=5.0)], 2, WL)
    fig, ax = plt.subplots()
    system.draw(ax, fields=[0.0], n_rays=3)
    z_stop = 3.5
    at_stop = [ln.get_xydata() for ln in ax.get_lines() if ln.get_color() == "k"
               and np.allclose(ln.get_xydata()[:, 0], z_stop)]
    spans = sorted(tuple(sorted(np.abs(xy[:, 1]))) for xy in at_stop)
    assert spans == [(2.0, 6.0), (2.0, 6.0)]
    plt.close(fig)

# Lagrange invariant, sine and Herschel conditions:
def test_lagrange_invariants_constant_through_a_lens():
    system = rt.System([rt.Surface(40.0, 5.0, n_after=1.6, semi_diameter=10.0),
                        rt.Surface(-60.0, 3.0, n_after=1.0),
                        rt.Surface(np.inf, 4.0, semi_diameter=5.0),
                        rt.Surface(-30.0, 3.0, n_after=1.5),
                        rt.Surface(-45.0, 50.0, n_after=1.0)],
                       2, WL, object_distance=120.0, object_height=3.0)
    H = system.lagrange_invariants()
    p = system.paraxial()
    assert H.shape == (5,)
    assert np.allclose(H, p.lagrange, rtol=1e-12)
    # Helmholtz form between the conjugate planes: n u eta = n' u' eta'
    u0 = system._object_slopes()[0]
    assert np.isclose(p.lagrange, -u0*3.0, rtol=1e-12)


def test_sine_condition_of_a_paraboloid():
    # h = 2 f tan(U'/2) instead of f sin U': OSC = tan^2(U'/2), and OSC*eta' is the sagittal coma
    f, D = 100.0, 160.0
    system = rt.System([rt.Surface(-2*f, -f, conic=-1.0, mirror=True, semi_diameter=D/2)], 0, WL)
    sc = system.sine_condition(N=8)
    U = np.arcsin(np.abs(sc.sin_u_prime))
    assert np.allclose(sc.osc, np.tan(U/2)**2, atol=1e-12)
    assert np.allclose(sc.sine_defect, sc.osc)        # no spherical aberration
    assert np.allclose(np.abs(sc.height), sc.py*D/2)
    assert np.all(np.isnan(sc.herschel_defect))       # object at infinity
    field = 1e-5
    bundle = system.trace_pupil(field, sc.py, 0.0)    # sagittal rays
    eta = system.paraxial(field).image_height
    assert np.allclose((bundle.points[-1][:, 1] - eta)/eta, sc.osc, atol=1e-6)


def test_sine_condition_of_the_aplanatic_sphere():
    # object in glass at R/n beyond the centre: stigmatic, sin U/sin U' = n, m = n^2
    n, R = 1.5, 2.0
    system = rt.System([rt.Surface(-R, 0.0, n_after=1.0, semi_diameter=0.99*R)], 0, WL,
                       object_distance=R + R/n, object_height=1e-3, n_object=n).at_paraxial_focus()
    assert np.isclose(system.paraxial().magnification, n**2)
    sc = system.sine_condition(N=10)
    assert np.allclose(sc.sin_u/sc.sin_u_prime, n)
    assert np.max(np.abs(sc.osc)) < 1e-12
    # Herschel defect of an aplanat with sin U' = c sin U
    c = 1/n
    U, Up = np.arcsin(sc.sin_u), np.arcsin(c*sc.sin_u)
    assert np.allclose(sc.herschel_defect, c**2*np.sin(U/2)**2/np.sin(Up/2)**2 - 1, atol=1e-12)
    assert sc.herschel_defect[-1] > 0.1


def test_symmetric_stigmatic_pair_satisfies_sine_and_herschel():
    # two plano-hyperbolic lenses (K = -n^2) at unit magnification: U' = -U for every ray
    n, f, a = 1.5, 50.0, 25.0
    Rh, K = (n - 1)*f, -n**2
    system = rt.System([rt.Surface(Rh, 12.0, n_after=n, conic=K, semi_diameter=a),
                        rt.Surface(np.inf, 5.0, n_after=1.0, semi_diameter=a),
                        rt.Surface(np.inf, 5.0, semi_diameter=a),
                        rt.Surface(np.inf, 12.0, n_after=n, semi_diameter=a),
                        rt.Surface(-Rh, f, n_after=1.0, conic=K, semi_diameter=a)],
                       2, WL, object_distance=f, object_height=0.1).at_paraxial_focus()
    sc = system.sine_condition(N=10)
    assert np.isclose(system.paraxial().magnification, -1.0)
    assert np.allclose(sc.sin_u_prime, -sc.sin_u, atol=1e-12)
    assert np.max(np.abs(sc.osc)) < 1e-10
    assert np.max(np.abs(sc.herschel_defect)) < 1e-10


def test_osc_matches_sagittal_coma_of_a_singlet_with_spherical_aberration():
    system = singlet(R1=51.68, R2=np.inf, sd=12.5)
    sc = system.sine_condition(py=[0.5, 1.0])
    field = 1e-5
    bundle = system.trace_pupil(field, sc.py, 0.0)
    eta = system.paraxial(field).image_height
    coma = (bundle.points[-1][:, 1] - eta)/eta
    assert np.allclose(coma, sc.osc, atol=5e-4)
    assert np.all(np.abs(sc.sine_defect - sc.osc) > 1e-3)   # the spherical aberration factor matters


def test_hyperbolic_lens_is_stigmatic():
    # plano-hyperbolic lens (K = -n^2): no spherical aberration of any order on axis
    system = rt.hyperbolic_lens(10.0, 40.0, n=1.6, wavelength=550e-6)
    coeffs = system.zernike(0.0, n_terms=25)
    assert np.max(np.abs(coeffs[1:])) < 1e-8
    assert system.surfaces[1].conic == pytest.approx(-1.6**2)


# --- toroidal and biconic surfaces -------------------------------------------

def _random_points(n=200, r=4.0, seed=1):
    rng = np.random.default_rng(seed)
    return rng.uniform(-r, r, n), rng.uniform(-r, r, n)


@pytest.mark.parametrize("surface", [
    rt.ToroidalSurface(12.0, R_x=-20.0, conic=-0.5, aspheric=(1e-4, 2e-6)),
    rt.ToroidalSurface(np.inf, R_x=8.0),
    rt.BiconicSurface(12.0, R_x=-20.0, conic=-0.5, conic_x=1.3, aspheric=(1e-4,),
                      aspheric_x=(-2e-4, 3e-6))])
def test_anamorphic_gradient_and_hessian(surface):
    x, y = _random_points()
    h = 1e-5
    z, zx, zy, zxx, zxy, zyy = surface._sag_derivatives(x, y, 2)
    sag = surface.sag_xy
    assert np.allclose(zx, (sag(x + h, y) - sag(x - h, y))/(2*h), atol=1e-9)
    assert np.allclose(zy, (sag(x, y + h) - sag(x, y - h))/(2*h), atol=1e-9)
    gp, gm = surface._gradient(x + h, y), surface._gradient(x - h, y)
    assert np.allclose(zxx, (gp[0] - gm[0])/(2*h), atol=1e-8)
    gp, gm = surface._gradient(x, y + h), surface._gradient(x, y - h)
    assert np.allclose(zxy, (gp[0] - gm[0])/(2*h), atol=1e-8)
    assert np.allclose(zyy, (gp[1] - gm[1])/(2*h), atol=1e-8)


def test_toroid_sections_are_circles_and_special_cases():
    x, y = _random_points(r=3.0)
    # equal radii: a sphere; equal conic sections: a conic of revolution
    assert np.allclose(rt.ToroidalSurface(15.0, R_x=15.0).sag_xy(x, y),
                       rt.Surface(15.0).sag(x**2 + y**2), atol=1e-14)
    b = rt.BiconicSurface(15.0, R_x=15.0, conic=-0.7, conic_x=-0.7)
    assert np.allclose(b.sag_xy(x, y), rt.Surface(15.0, conic=-0.7).sag(x**2 + y**2),
                       atol=1e-14)
    # every section y = const of a toroid is a circle about the axis z = R_x
    t = rt.ToroidalSurface(-25.0, R_x=10.0, conic=-1.0)
    for y0 in (0.0, 2.0, -3.0):
        zy = rt.Surface(-25.0, conic=-1.0).sag(np.array([y0**2]))[0]
        z = t.sag_xy(x, y0 + 0*x)
        assert np.allclose(x**2 + (z - 10.0)**2, (10.0 - zy)**2, atol=1e-10)
    # the y-z section is that of Surface (paraxial data, drawings)
    assert np.allclose(t.sag_xy(0*y, y), t.sag(y**2), atol=1e-15)


@pytest.mark.parametrize("surface", [rt.ToroidalSurface(12.0, R_x=-20.0),
                                     rt.ToroidalSurface(np.inf, R_x=6.0),
                                     rt.BiconicSurface(-9.0, R_x=30.0, conic_x=-2.0)])
def test_anamorphic_intersections(surface):
    rng = np.random.default_rng(2)
    x, y = _random_points(r=3.0)
    P = np.c_[x, y, np.full(len(x), -5.0)]
    d = np.c_[rng.normal(0, 0.15, (len(x), 2)), np.ones(len(x))]
    d /= np.linalg.norm(d, axis=1)[:, None]
    t = surface.intersect(P, d)
    Q = P + t[:, None]*d
    assert np.all(np.isfinite(t))
    assert np.allclose(Q[:, 2], surface.sag_xy(Q[:, 0], Q[:, 1]), atol=1e-12)


def test_cylinder_and_toric_lenses_focus_each_section():
    n, wl = 1.5168, 0.55e-3
    # plano-convex cylinder lens with power in y: a line focus along x at the
    # focal length R/(n - 1), and no power in x
    R = 51.68
    cyl = rt.System([rt.ToroidalSurface(R, 3.0, R_x=np.inf, n_after=n, semi_diameter=5.0),
                     rt.Surface(np.inf, 98.0, n_after=1.0)], 0, wl)
    f = R/(n - 1)
    cyl.surfaces[-1].thickness = f - 3.0/n
    b = cyl.trace_pupil(0.0, np.array([0.0, 0.0, 0.3, 0.6]), np.array([0.05, 0.1, 0.0, 0.0]))
    I = b.points[-1]
    assert np.allclose(I[:2, 1], 0.0, atol=3e-5)          # y rays focus (+ spherical)
    assert np.allclose(I[2:, 0], [0.3*5, 0.6*5], rtol=1e-12)  # x rays go straight
    # the same as a rotated cylinder (R = inf, R_x = R) with the tilt a_z
    # (behind an unrotated stop: ray aiming works in the local frame of the stop)
    rot = rt.System([rt.Surface(np.inf, 0.0, semi_diameter=5.0),
                     rt.ToroidalSurface(np.inf, 3.0, R_x=R, n_after=n, tilt=(0.0, 0.0, np.pi/2)),
                     rt.Surface(np.inf, f - 3.0/n, n_after=1.0)], 0, wl)
    b2 = rot.trace_pupil(0.0, np.array([0.0, 0.3]), np.array([0.1, 0.0]))
    assert np.allclose(b2.points[-1], b.points[-1][[1, 2]], atol=1e-12)
    # a toric lens has two line foci at the focal lengths of its sections
    toric = rt.System([rt.ToroidalSurface(50.0, 3.0, R_x=40.0, n_after=n, semi_diameter=5.0),
                       rt.Surface(np.inf, 90.0, n_after=1.0)], 0, wl)
    for rx, ry, fs in ((0.0, 0.05, 50.0), (0.05, 0.0, 40.0)):
        b = toric.trace_pupil(0.0, np.array([rx]), np.array([ry]))
        P, d = b.points[-2][0], b.directions[-1][0]
        z_focus = P[2] - P[0 if rx else 1]*d[2]/d[0 if rx else 1]
        assert np.isclose(z_focus, 3.0 + fs/(n - 1) - 3.0/n, rtol=1e-3)


def test_is_aspheric_and_asphere_marks():
    from pyoptics import qaspheres

    assert not rt.Surface(50.0).is_aspheric
    assert not rt.Surface(np.inf, conic=-1.0).is_aspheric  # a plane stays a plane
    assert rt.Surface(50.0, conic=-1.0).is_aspheric
    assert rt.Surface(50.0, aspheric=(1e-6,)).is_aspheric
    assert not rt.Surface(50.0, aspheric=(0.0, 0.0)).is_aspheric
    assert not rt.Axicon(0.1).is_aspheric  # drawn as its cone, unmarked
    assert not rt.ZernikeSurface(50.0).is_aspheric
    assert rt.ZernikeSurface(50.0, zernike={9: 1e-3}, norm_radius=5.0).is_aspheric
    assert rt.BiconicSurface(50.0, R_x=40.0, conic_x=-0.5).is_aspheric
    assert not rt.ToroidalSurface(50.0, R_x=40.0).is_aspheric
    assert not qaspheres.QbfsSurface(50.0, norm_radius=5.0).is_aspheric
    assert qaspheres.QconSurface(50.0, q=(1e-4,), norm_radius=5.0).is_aspheric
    assert qaspheres.Q2DSurface(50.0, cos={(2, 0): 1e-4}, norm_radius=5.0).is_aspheric

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def n_lines(system, **kwargs):
        fig, ax = plt.subplots()
        system.draw(ax, n_rays=3, **kwargs)
        n = len(ax.lines)
        plt.close(fig)
        return n

    def singlet(aspheric):
        return rt.System([rt.Surface(50.0, 4.0, n_after=1.5, semi_diameter=10.0, aspheric=aspheric),
                          rt.Surface(-50.0, 45.0, n_after=1.0, semi_diameter=10.0)], 0, 550e-6)

    # a pair of strokes on each side of the axis per asphere, none on spheres or when switched off
    assert n_lines(singlet((1e-5,))) == n_lines(singlet(())) + 2
    assert n_lines(singlet((1e-5,)), mark_aspheres=False) == n_lines(singlet(()))
