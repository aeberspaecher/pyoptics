import copy

import numpy as np
import pytest

from pyoptics import glasses, thermal
from pyoptics import raytrace as rt

D_LINE = 587.5618e-6


def singlet(glass, f=100.0, t=2.0):
    """Equi-convex singlet of a catalogue glass, image plane in focus."""

    n = glass.n("d")
    R = 2*(n - 1)*f
    S = [rt.Surface(R, t, material=glass, semi_diameter=6.0),
         rt.Surface(-R, f, n_after=1.0, semi_diameter=6.0)]

    return rt.System(S, 0, D_LINE, entrance_pupil_radius=5.0).at_paraxial_focus()


def thin_doublet(g1, g2, p1, p2, t=1.0):
    """Nearly thin, air-spaced doublet (each element expands with its own
    glass, as in the thin lens theory; a cemented surface takes the CTE of
    the glass behind it)."""

    n1, n2 = g1.n("d"), g2.n("d")
    c1 = p1/(n1 - 1)/2
    c3 = -c1 - p2/(n2 - 1)
    S = [rt.Surface(1/c1, t, material=g1), rt.Surface(-1/c1, 0.05, n_after=1.0),
         rt.Surface(-1/c1, t, material=g2), rt.Surface(1/c3, 100.0, n_after=1.0)]

    return rt.System(S, 0, D_LINE, entrance_pupil_radius=5.0).at_paraxial_focus()


def test_catalogues_carry_thermal_data():
    g = glasses.get("N-BK7")
    assert g.dndT == pytest.approx((1.86e-6, 1.31e-8, -1.37e-11, 4.34e-7, 6.27e-10, 0.17))
    assert g.T0 == 20.0 and g.cte == pytest.approx(7.1e-6)
    assert glasses.get("S-BSL7", "ohara").T0 == 25.0


@pytest.mark.parametrize("name, vendor", [("N-BK7", "schott"), ("N-SF6", "schott"),
                                          ("S-BSL7", "ohara"), ("H-K9L", "cdgm")])
def test_index_at_catalogue_conditions_is_catalogue_index(name, vendor):
    g = glasses.get(name, vendor)
    w = np.array([450.0, 587.56, 800.0])
    assert np.allclose(thermal.glass_index(g, w, g.T0, 1.0), g.n(w), rtol=0, atol=2e-10)


def test_schott_dn_dT_of_n_bk7():
    """Absolute dn/dT from TIE-19 by hand, and the relative one with the
    air index derivative."""

    g = glasses.get("N-BK7")
    D0, D1, D2, E0, E1, ltk = g.dndT
    lam = 0.5875618
    n = g.n(587.5618)
    by_hand = (n**2 - 1)/(2*n)*(D0 + E0/(lam**2 - ltk**2))
    dabs = (thermal.glass_index(g, 587.5618, 20.5, 0.0)
            - thermal.glass_index(g, 587.5618, 19.5, 0.0))
    assert dabs == pytest.approx(by_hand, rel=2e-3)
    drel = g.at(20.5)(587.5618) - g.at(19.5)(587.5618)
    dair = thermal.air_index(587.5618, 20.5) - thermal.air_index(587.5618, 19.5)
    # plus a small term from the dispersion: the wavelength in air changes
    assert drel == pytest.approx(dabs - n*dair, rel=2e-2)


def test_air_index():
    assert thermal.air_index("d") == pytest.approx(1.000272, abs=2e-6)
    assert thermal.air_index("d", pressure=0.0) == 1.0


def test_uniform_expansion_scales_the_lens():
    """No dn/dT, one CTE everywhere, vacuum: the lens scales as a whole,
    focal length by 1 + alpha dT, and stays in focus."""

    base = glasses.get("N-BK7")
    alpha = 10e-6
    fake = glasses.Glass("fake", "test", base.formula, base.coefficients, base.range_um,
                         dndT=(0, 0, 0, 0, 0, 0.17), T0=20.0, cte=alpha)
    system = singlet(fake)
    r = thermal.thermal_focus_shift(system, [20.0, 70.0], pressure=0.0, mount_cte=alpha)
    assert r.efl[1]/r.efl[0] == pytest.approx(1 + 50*alpha, rel=1e-12)
    assert r.image_distance[1]/r.image_distance[0] == pytest.approx(1 + 50*alpha, rel=1e-12)
    hot = thermal.system_at(system, 70.0, 0.0, mount_cte=alpha)
    assert hot.surfaces[0].R == pytest.approx(system.surfaces[0].R*(1 + 50*alpha))
    assert hot.surfaces[0].semi_diameter == pytest.approx(system.surfaces[0].semi_diameter*(1 + 50*alpha))


def test_singlet_focal_length_drift_is_thermal_glass_constant():
    g = glasses.get("N-SF6")
    system = singlet(g, t=1.0)
    r = thermal.thermal_focus_shift(system, [10.0, 30.0], mount_cte=0.0)
    dfdT = (r.efl[1] - r.efl[0])/20.0
    x = thermal.thermal_glass_constant(g)
    assert dfdT == pytest.approx(x*r.efl.mean(), rel=0.02)
    # with mount_cte = 0 the detector stays: defocus = focal length change
    assert (r.defocus[1] - r.defocus[0])/20.0 == pytest.approx(dfdT, rel=0.02)


def test_athermal_achromat_matches_trace():
    g1, g2 = glasses.get("N-PK52A"), glasses.get("N-KZFS5")
    a = thermal.athermal_achromat(g1, g2, 100.0, mount_cte=0.0)
    assert sum(a.phi) == pytest.approx(0.01)
    assert a.phi[0]/a.V[0] + a.phi[1]/a.V[1] == pytest.approx(0.0, abs=1e-15)
    system = thin_doublet(g1, g2, *a.phi, t=0.5)
    r = thermal.thermal_focus_shift(system, [10.0, 30.0], mount_cte=0.0)
    assert (r.efl[1] - r.efl[0])/20.0 == pytest.approx(a.dfdT, rel=0.05, abs=2e-6)


def test_refocus_and_warning_for_model_glass():
    system = singlet(glasses.get("N-BK7"))
    hot = thermal.system_at(system, 60.0, refocus=True)
    p = hot.paraxial()
    assert p.image_distance == pytest.approx(hot.surfaces[-1].thickness, abs=1e-9)
    S = [rt.Surface(103.0, 2.0, material=(1.5168, 64.17), semi_diameter=6.0),
         rt.Surface(-103.0, 100.0, n_after=1.0, semi_diameter=6.0)]
    model = rt.System(S, 0, D_LINE, entrance_pupil_radius=5.0)
    with pytest.warns(UserWarning, match="dn/dT"):
        hot = thermal.system_at(model, 60.0)
    assert hot.surfaces[0].material == (1.5168, 64.17)
    # the original is untouched
    assert type(system.surfaces[0].material) is glasses.Glass


def test_scaled_surfaces_have_scaled_sags():
    from pyoptics.qaspheres import QconSurface

    s = 1.002
    surfaces = [rt.Surface(40.0, conic=-0.7, aspheric=(1e-6, -2e-9, 3e-12)),
                QconSurface(40.0, 0.0, q=(1e-3, -2e-4, 5e-5), norm_radius=12.0, conic=-0.5)]
    r = np.linspace(0.0, 11.0, 12)
    for surface in surfaces:
        scaled = copy.deepcopy(surface)
        thermal._scale_surface(scaled, s)
        assert np.allclose(scaled.sag((s*r)**2), s*surface.sag(r**2), rtol=1e-12, atol=1e-14)


def test_copy_does_not_keep_cached_results():
    from pyoptics import lens_optimization as lo

    system = singlet(glasses.get("N-BK7"))
    op = lo.spot_rms(fields=(0.0,), tolerance=1.0)
    cold = op(system)[0]       # caches traces on the system
    hot = thermal.system_at(system, 80.0)
    assert op(hot)[0] > cold + 1e-3
