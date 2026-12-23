"""The eye as an optical instrument: a schematic eye, its retinal image and
what the retina and the brain make of it.

Schematic eye
-------------
`navarro_eye()` is the eye of Navarro, Santamaria and Bescos (1985) in the
form of Escudero-Sanz and Navarro (1999): a conic anterior cornea, a
spherical posterior cornea, the iris at the front of a conic crystalline
lens of homogeneous index, and the retina 16.32 mm behind the lens (a
plane here; the model is meant for the axis and small fields). Its
indices are those of the 1999 eye at 543 nm. Navarro's accommodation A
changes the lens as in the 1985 paper (R and Q of both lens surfaces, the
depth of the anterior chamber and the lens thickness as functions of
ln(1 + A), the lens index by 9e-5 (10 A + A**2)).

Each medium has the dispersion of the 1985 eye (a Cauchy term B/lambda**2
through Navarro's indices at the F and C lines), added to its index at
543 nm. The resulting longitudinal chromatic aberration can be compared
with `lca_thibos()`, the "chromatic eye" of Thibos et al. (1992), a
reduced eye of water whose chromatic aberration fits measurements of many
eyes.

Navarro's accommodation A is a parameter of the lens, fitted to the
refractive power of accommodated eyes; it is not the vergence that the
eye then focuses. `focus_vergence()` gives that vergence (paraxially), and
`eye_for_vergence()` finds the A that focuses a given object distance.

Retinal image
-------------
`pupil_function()` turns the traced OPD over the entrance pupil into the
complex pupil function, with an extra defocus in dioptres and the
Stiles-Crawford apodization (`stiles_crawford()`: cones accept light
from the centre of the pupil better than from its edge, 10**(-rho r**2)
with rho about 0.05/mm**2). `otf()` is its autocorrelation, as a function
of the spatial frequency in cycles per degree of visual angle, the unit of
vision science; with several wavelengths it is the polychromatic OTF,
weighted by the photopic luminous efficiency V(lambda) (`photopic_v()`).
The eye is rotationally symmetric, so the OTF is real and depends on the
radial frequency only; negative values are contrast reversals.
`retinal_image()` filters an image (in arcminutes per pixel) with it.

Retina and vision
-----------------
`retinal_scale()` is the size of one degree on the retina.
`cone_mosaic()` places cones on a jittered hexagonal lattice;
`cone_nyquist()` is the highest grating frequency such a lattice can
represent without aliasing. `csf_barten()` is Barten's (1999) contrast
sensitivity of the visual system (optics, retina and brain together).
`accommodation_amplitude()` is Hofstetter's fit of the amplitude of
accommodation against age (presbyopia). `tumbling_e()` draws the optotype
of eye charts.

Units: lengths in mm, wavelengths in nm where a function says so,
dioptres (1/m) for vergences, angles in arcminutes or degrees as stated.

References
----------
R. Navarro, J. Santamaria and J. Bescos, "Accommodation-dependent model of
the human eye with aspherics", J. Opt. Soc. Am. A 2, 1273 (1985).

I. Escudero-Sanz and R. Navarro, "Off-axis aberrations of a wide-angle
schematic eye model", J. Opt. Soc. Am. A 16, 1881 (1999).

L. N. Thibos, M. Ye, X. Zhang and A. Bradley, "The chromatic eye: a new
reduced-eye model of ocular chromatic aberration in humans", Appl. Opt.
31, 3594 (1992).

W. S. Stiles and B. H. Crawford, "The luminous efficiency of rays entering
the eye pupil at different points", Proc. R. Soc. Lond. B 112, 428
(1933).

F. W. Campbell and R. W. Gubisch, "Optical quality of the human eye", J.
Physiol. 186, 558 (1966).

C. A. Curcio, K. R. Sloan, R. E. Kalina and A. E. Hendrickson, "Human
photoreceptor topography", J. Comp. Neurol. 292, 497 (1990).

D. R. Williams, "Aliasing in human foveal vision", Vision Res. 25, 195
(1985).

P. G. J. Barten, "Contrast Sensitivity of the Human Eye and Its Effects on
Image Quality", SPIE Press (1999).

H. W. Hofstetter, "Useful age-amplitude formula", Optom. World 38, 42
(1950).

D. A. Atchison and G. Smith, "Optics of the Human Eye",
Butterworth-Heinemann (2000).
"""

import numpy as np

from .raytrace import System, Surface

__all__ = ["INDEX_543", "water_index", "ocular_index", "DISPERSION_FC", "navarro_eye", "focus_vergence", "eye_for_vergence", "retinal_scale", "lca_thibos",
           "stiles_crawford", "photopic_v", "pupil_function", "otf", "retinal_image", "cone_mosaic",
           "cone_nyquist", "csf_barten", "accommodation_amplitude", "tumbling_e"]

INDEX_543 = {"cornea": 1.3777, "aqueous": 1.3391, "lens": 1.4222, "vitreous": 1.3377}
"""Indices of the ocular media at 543 nm (Escudero-Sanz and Navarro 1999)."""


DISPERSION_FC = {"cornea": 1.3807 - 1.37405, "aqueous": 1.3422 - 1.3354, "lens": 1.42625 - 1.4175,
                 "vitreous": 1.3407 - 1.3341}
"""n_F - n_C of the ocular media (Navarro et al. 1985, Table 2)."""


def water_index(wavelength_nm):
    """Refractive index of water at 20 degrees C, a Cauchy fit
    1.3240 + 3089/wavelength_nm**2 to the tabulated values (within 1e-3
    from 400 to 700 nm)."""

    return 1.3240 + 3089.0/np.asarray(wavelength_nm, float)**2


def ocular_index(medium, wavelength_nm, dn=0.0):
    """Index of an ocular medium ("cornea", "aqueous", "lens", "vitreous"):
    its value at 543 nm plus dn, with the dispersion B/lambda**2 through
    n_F - n_C of Navarro's eye."""

    B = DISPERSION_FC[medium]/(1/486.13**2 - 1/656.27**2)
    return INDEX_543[medium] + dn + B*(1/np.asarray(wavelength_nm, float)**2 - 1/543.0**2)


def _medium(name, dn=0.0):
    return lambda wl_nm: ocular_index(name, wl_nm, dn)


def navarro_eye(accommodation=0.0, pupil_diameter=4.0, wavelength_nm=555.0, object_distance=np.inf,
                axial_error=0.0):
    """The Navarro schematic eye as a `raytrace.System`.

    Parameters
    ----------
    accommodation : number, optional
        Accommodation A in dioptres (Navarro et al. 1985).
    pupil_diameter : number, optional
        Diameter of the iris (mm), the aperture stop. The entrance pupil
        seen through the cornea is about 13 % larger.
    wavelength_nm : number, optional
        Wavelength of the system.
    object_distance : number, optional
        Distance of the object from the cornea (mm), np.inf by default.
    axial_error : number, optional
        Extra axial length (mm) of the vitreous; positive values make the
        eye myopic (about 2.7 dioptres per mm).

    Returns
    -------
    System
        Surfaces: anterior and posterior cornea, iris (stop, index 2),
        anterior and posterior lens; the image plane is the retina.
    """

    L = np.log1p(accommodation)
    dn = 9e-5*(10*accommodation + accommodation**2)
    surfaces = [Surface(7.72, 0.55, material=_medium("cornea"), conic=-0.26, semi_diameter=6.0, label="cornea"),
                Surface(6.5, 3.05 - 0.05*L, material=_medium("aqueous"), semi_diameter=6.0),
                Surface(np.inf, 0.0, semi_diameter=pupil_diameter/2, label="iris"),
                Surface(10.2 - 1.75*L, 4.0 + 0.1*L, material=_medium("lens", dn), conic=-3.1316 - 0.34*L,
                        semi_diameter=5.0, label="lens"),
                Surface(-6.0 + 0.2294*L, 16.3203 + axial_error, material=_medium("vitreous"),
                        conic=-1.0 - 0.125*L, semi_diameter=5.0)]
    return System(surfaces, 2, wavelength_nm*1e-6, object_distance=object_distance)


def focus_vergence(eye):
    """Vergence (dioptres, positive for near objects) of the object that
    the eye focuses on the retina, paraxially: 1000/d with d the distance
    of that object from the cornea (mm); 0 for infinity, negative if no
    real object is in focus (a hyperopic eye)."""

    # paraxial matrix (y, n u) from the cornea to the last surface, then the
    # vitreous to the retina; a ray from the axial object at the distance d
    # in air has y = d u at the cornea and must reach the retina at y = 0
    (A, B), (C, D) = eye.paraxial().matrix
    n_ret = ocular_index("vitreous", eye.wavelength*1e6)
    t = eye.surfaces[-1].thickness
    a, b = A + t*C/n_ret, B + t*D/n_ret
    d = -b/a
    return 1000/d


def eye_for_vergence(vergence, **kwargs):
    """The Navarro eye (`navarro_eye()`) accommodated such that it
    focuses the vergence (dioptres) on the retina; the object is placed at
    that distance (at infinity for a vergence <= 0).

    An eye can only accommodate to vergences above that of its relaxed
    state: a hyperopic eye accommodates for distant objects as well, a
    myopic eye sees everything beyond its far point blurred. For such a
    vergence the relaxed eye (A = 0) is returned, the best it can do;
    `focus_vergence()` tells what it focuses.

    Parameters
    ----------
    vergence : number
        Vergence of the object in dioptres (0: infinity).
    **kwargs
        For `navarro_eye()`.

    Returns
    -------
    eye : System
    A : float
        Accommodation parameter.

    Raises
    ------
    ValueError
        If the object is too near for the largest accommodation of the
        model, A = 15.
    """

    from scipy.optimize import brentq

    kw = {k: v for k, v in kwargs.items() if k != "object_distance"}

    def err(A):
        return focus_vergence(navarro_eye(accommodation=A, **kw)) - vergence

    if err(0.0) >= 0:
        A = 0.0
    elif err(15.0) < 0:
        raise ValueError("The eye cannot focus {:.4g} D: at A = 15 it focuses {:.4g} D.".format(
            vergence, err(15.0) + vergence))
    else:
        A = brentq(err, 0.0, 15.0)
    d = 1000/vergence if vergence > 0 else np.inf
    return navarro_eye(accommodation=A, object_distance=d, **kw), A


def retinal_scale(eye):
    """Size of one degree of visual angle on the retina (mm), from the
    object space focal length of the eye (efl/n_vitreous)."""

    n_image = ocular_index("vitreous", eye.wavelength*1e6)
    return eye.paraxial().efl/n_image*np.pi/180


def lca_thibos(wavelength_nm):
    """Longitudinal chromatic aberration of the eye (dioptres) relative to
    589 nm, the chromatic eye of Thibos et al. (1992),
    1.68524 - 633.46/(wavelength_nm - 214.102). Negative: the eye is
    myopic for short wavelengths, about -1.7 D at 400 nm."""

    return 1.68524 - 633.46/(np.asarray(wavelength_nm, float) - 214.102)


def stiles_crawford(r_mm, rho=0.05):
    """Relative luminous efficiency of light entering the pupil at the
    distance r_mm from its centre, 10**(-rho r**2) (rho in 1/mm**2)."""

    return 10.0**(-rho*np.asarray(r_mm, float)**2)


def photopic_v(wavelength_nm):
    """Photopic luminous efficiency V(lambda), the CIE 1931 y-bar of
    `colour.cie_xyz()`."""

    from .colour import cie_xyz

    return cie_xyz(wavelength_nm)[1]


def pupil_function(eye, N=96, defocus=0.0, sce_rho=None):
    """Complex pupil function of the eye on the entrance pupil, on axis.

    Parameters
    ----------
    eye : System
        E.g. from `navarro_eye()`.
    N : int, optional
        Samples across the pupil diameter.
    defocus : number, optional
        Extra defocus (dioptres); positive values focus in front of the
        retina, as in a myopic eye: W = -defocus r**2/2.
    sce_rho : number, optional
        Stiles-Crawford coefficient (1/mm**2); None: no apodization.

    Returns
    -------
    dx : float
        Sample spacing on the entrance pupil (mm).
    P : 2d array
        Pupil function, amplitude times exp(2 pi i W/lambda); zero outside.
    """

    opd = eye.opd(field=0.0, N=N, units="length")
    W = np.array(opd.W, float)
    r_ep = eye.paraxial().ep_radius
    u = np.linspace(-1, 1, N)
    X, Y = np.meshgrid(u*r_ep, u*r_ep)
    R2 = X**2 + Y**2
    inside = np.isfinite(W) & (R2 <= r_ep**2)
    W = np.where(inside, W, 0.0) - defocus*R2*1e-3/2
    amp = inside.astype(float)
    if sce_rho is not None:
        amp = amp*np.sqrt(stiles_crawford(np.sqrt(R2), sce_rho))
    P = amp*np.exp(2j*np.pi*W/eye.wavelength)
    return u[1]*r_ep - u[0]*r_ep, P


def _otf_one(eye, freqs_cpd, N, defocus, sce_rho, pad):
    dx, P = pupil_function(eye, N, defocus, sce_rho)
    M = pad*N
    F = np.fft.fft2(P, s=(M, M))
    ac = np.fft.ifft2(np.abs(F)**2)
    ac = ac/ac[0, 0]
    # shift s (mm) <-> frequency s/lambda (cycles/rad) in object space
    k = np.arange(M//2)
    f = k*dx/eye.wavelength*np.pi/180
    prof = 0.5*(ac[0, :M//2] + ac[:M//2, 0]).real
    return np.interp(freqs_cpd, f, prof, right=0.0)


def otf(eye, freqs_cpd, defocus=0.0, sce_rho=None, wavelengths_nm=None, weights=None, N=96, pad=4):
    """Radial OTF of the eye on axis, against the frequency in cycles per
    degree of visual angle.

    Parameters
    ----------
    eye : System or callable
        A system, or a function wavelength_nm -> system (needed for
        `wavelengths_nm`: the chromatic defocus comes from the dispersion
        of its media).
    freqs_cpd : array
        Spatial frequencies (cycles/degree).
    defocus, sce_rho, N : optional
        See `pupil_function()`.
    wavelengths_nm : array, optional
        Wavelengths of a polychromatic OTF.
    weights : array, optional
        Spectral weights; default `photopic_v()` (an equal energy source
        seen by the photopic eye).
    pad : int, optional
        Zero padding factor of the FFT.

    Returns
    -------
    array
        Real OTF, 1 at zero frequency.
    """

    freqs_cpd = np.asarray(freqs_cpd, float)
    if wavelengths_nm is None:
        e = eye if isinstance(eye, System) else eye(555.0)
        return _otf_one(e, freqs_cpd, N, defocus, sce_rho, pad)
    wl = np.atleast_1d(np.asarray(wavelengths_nm, float))
    w = photopic_v(wl) if weights is None else np.asarray(weights, float)
    total = sum(wi*_otf_one(eye(l), freqs_cpd, N, defocus, sce_rho, pad) for l, wi in zip(wl, w))
    return total/np.sum(w)


def retinal_image(image, arcmin_per_pixel, freqs_cpd, otf_values):
    """Filter an image with a radial OTF given at the frequencies
    freqs_cpd (cycles/degree); the image is periodic (FFT)."""

    ny, nx = image.shape
    fy = np.fft.fftfreq(ny, arcmin_per_pixel/60)
    fx = np.fft.fftfreq(nx, arcmin_per_pixel/60)
    f = np.hypot(*np.meshgrid(fx, fy))
    H = np.interp(f, freqs_cpd, otf_values, right=0.0)
    return np.fft.ifft2(np.fft.fft2(image)*H).real


def cone_mosaic(spacing, extent, jitter=0.0, rng=None):
    """Cone centres on a hexagonal lattice with the given centre spacing,
    in the square [-extent, extent]**2, each moved by a Gaussian jitter
    (standard deviation jitter*spacing). Returns an (n, 2) array."""

    rng = np.random.default_rng(rng)
    dy = spacing*np.sqrt(3)/2
    rows = np.arange(-np.ceil(extent/dy), np.ceil(extent/dy) + 1)
    pts = []
    for j in rows:
        x = np.arange(-np.ceil(extent/spacing) - 1, np.ceil(extent/spacing) + 2)*spacing + (j % 2)*spacing/2
        pts.append(np.c_[x, np.full_like(x, j*dy)])
    pts = np.vstack(pts)
    pts = pts + jitter*spacing*rng.standard_normal(pts.shape)
    keep = np.all(np.abs(pts) <= extent, axis=1)
    return pts[keep]


def cone_nyquist(spacing):
    """Nyquist frequency of a hexagonal lattice with the centre spacing s
    (cycles per unit of s) for gratings along its rows' normal, 1/(sqrt(3) s)."""

    return 1/(np.sqrt(3)*spacing)


def csf_barten(freqs_cpd, luminance=100.0, field_deg=10.0):
    """Contrast sensitivity of the human visual system, Barten's simple
    formula (1999),

        S(u) = 5200 exp(-0.0016 u**2 (1 + 100/L)**0.08)
               / sqrt((1 + 144/X0**2 + 0.64 u**2) (63/L**0.83 + 1/(1 - exp(-0.02 u**2)))),

    with u in cycles/degree, the luminance L in cd/m**2 and the field size
    X0 in degrees."""

    u = np.asarray(freqs_cpd, float)
    L, X0 = luminance, field_deg
    with np.errstate(divide="ignore"):
        num = 5200*np.exp(-0.0016*u**2*(1 + 100/L)**0.08)
        den = np.sqrt((1 + 144/X0**2 + 0.64*u**2)*(63/L**0.83 + 1/(1 - np.exp(-0.02*u**2))))
    return num/den


def accommodation_amplitude(age, which="mean"):
    """Amplitude of accommodation (dioptres) against age (years),
    Hofstetter (1950): "min" 15 - 0.25 age, "mean" 18.5 - 0.3 age,
    "max" 25 - 0.4 age, not below zero."""

    a, b = {"min": (15.0, 0.25), "mean": (18.5, 0.3), "max": (25.0, 0.4)}[which]
    return np.maximum(a - b*np.asarray(age, float), 0.0)


def tumbling_e(stroke_px, orientation="right", margin_px=None):
    """The letter E of tumbling-E charts: 5 x 5 strokes, opening to
    "right", "left", "up" or "down". White letter (1) on black (0), with
    a margin (default one letter height) around it."""

    s = int(stroke_px)
    e = np.zeros((5*s, 5*s))
    e[:, :s] = 1
    for k in (0, 2, 4):
        e[k*s:(k + 1)*s, :] = 1
    turns = {"right": 0, "up": 1, "left": 2, "down": 3}[orientation]
    e = np.rot90(e, turns)
    m = 5*s if margin_px is None else int(margin_px)
    return np.pad(e, m)
