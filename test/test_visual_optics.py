"""Tests for pyoptics.visual_optics."""

import numpy as np
import pytest

from pyoptics import visual_optics as vo


def test_eye_first_order():
    eye = vo.navarro_eye()
    p = eye.paraxial()
    n = vo.ocular_index("vitreous", 555.0)
    assert n/p.efl*1e3 == pytest.approx(60.6, abs=1.0)        # about 60 dioptres
    assert vo.retinal_scale(eye) == pytest.approx(0.288, abs=0.01)
    # in focus at 543 nm, the design wavelength
    assert abs(vo.focus_vergence(vo.navarro_eye(wavelength_nm=543.0))) < 0.02
    # entrance pupil: the iris magnified by the cornea
    assert 2*p.ep_radius/4.0 == pytest.approx(1.13, abs=0.03)


def test_accommodation_and_vergence():
    v = [vo.focus_vergence(vo.navarro_eye(accommodation=A)) for A in (0, 2, 5, 10)]
    assert np.all(np.diff(v) > 0)
    eye, A = vo.eye_for_vergence(3.0)
    assert vo.focus_vergence(vo.navarro_eye(accommodation=A)) == pytest.approx(3.0, abs=1e-6)
    assert eye.paraxial().image_distance == pytest.approx(16.3203, abs=1e-6)
    # myopic eye: longer by 1 mm, about 2.7 D
    assert vo.focus_vergence(vo.navarro_eye(axial_error=1.0)) == pytest.approx(2.7, abs=0.3)


def test_chromatic_aberration_close_to_chromatic_eye():
    wl = np.array([450.0, 500.0, 600.0, 650.0])
    model = np.array([-vo.focus_vergence(vo.navarro_eye(wavelength_nm=w)) for w in wl])
    model = model + vo.focus_vergence(vo.navarro_eye(wavelength_nm=555.0))
    thibos = vo.lca_thibos(wl) - vo.lca_thibos(555.0)
    assert np.allclose(model, thibos, atol=0.1)
    assert vo.lca_thibos(589.0) == pytest.approx(0.0, abs=0.01)


def test_small_pupil_otf_is_diffraction_limited():
    eye = vo.navarro_eye(pupil_diameter=1.5)
    f = np.linspace(0, 60, 13)
    D = 2*eye.paraxial().ep_radius
    nu = np.clip(f/(D/eye.wavelength*np.pi/180), 0, 1)
    dl = 2/np.pi*(np.arccos(nu) - nu*np.sqrt(1 - nu**2))
    assert np.allclose(vo.otf(eye, f), dl, atol=0.01)


def test_defocus_sign_and_sce():
    eye = vo.navarro_eye(pupil_diameter=3.0)
    f = [15.0]
    # an eye made myopic by its length is corrected by the opposite defocus
    myope = vo.navarro_eye(pupil_diameter=3.0, axial_error=0.3)
    dv = vo.focus_vergence(myope) - vo.focus_vergence(eye)
    assert vo.otf(myope, f, defocus=-dv)[0] == pytest.approx(vo.otf(eye, f)[0], abs=0.03)
    assert vo.otf(myope, f)[0] < 0.5*vo.otf(eye, f)[0]
    # Stiles-Crawford apodization helps a large, aberrated pupil
    big = vo.navarro_eye(pupil_diameter=6.0)
    assert vo.otf(big, f, sce_rho=0.05)[0] > vo.otf(big, f)[0]
    assert vo.stiles_crawford(3.0) == pytest.approx(10**-0.45)


def test_polychromatic_otf_below_monochromatic():
    f = [10.0, 30.0]
    mono = vo.otf(vo.navarro_eye(pupil_diameter=3.0), f)
    poly = vo.otf(lambda wl: vo.navarro_eye(pupil_diameter=3.0, wavelength_nm=wl), f,
                  wavelengths_nm=np.linspace(450, 650, 9))
    assert np.all(poly < mono)


def test_retinal_image_and_optotype():
    e = vo.tumbling_e(4, "up")
    assert e.shape == (60, 60) and e.sum() == 17*16
    img = vo.retinal_image(e, 0.25, [0, 1000], [1, 1])
    assert np.allclose(img, e)
    blur = vo.retinal_image(e, 0.25, [0, 30, 60], [1, 0.5, 0])
    assert blur.sum() == pytest.approx(e.sum())
    assert blur.max() < 1


def test_cones_csf_and_presbyopia():
    pts = vo.cone_mosaic(1.0, 10.0)
    density = len(pts)/400.0
    assert density == pytest.approx(2/np.sqrt(3), rel=0.05)
    assert vo.cone_nyquist(2.5e-3)*0.29 == pytest.approx(67, abs=2)
    f = np.linspace(0.5, 80, 400)
    S = vo.csf_barten(f)
    assert 2 < f[np.argmax(S)] < 6
    assert 40 < f[np.argmin(np.abs(S - 1))] < 60
    assert vo.accommodation_amplitude(20) == pytest.approx(12.5)
    assert vo.accommodation_amplitude(70) == 0.0


def test_photopic_v():
    wl = np.linspace(400, 700, 301)
    V = vo.photopic_v(wl)
    assert V.shape == wl.shape
    assert wl[np.argmax(V)] == pytest.approx(556, abs=4)
