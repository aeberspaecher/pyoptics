"""Testing glass blanks: refractive index and stress birefringence.

Refractometers
--------------
- *Minimum deviation*: a prism of the apex angle A is turned until the
  deviation delta of the beam is smallest; the ray then passes it
  symmetrically and ::

      n = sin((A + delta)/2)/sin(A/2)

  (`minimum_deviation()`, `index_from_minimum_deviation()`), the most
  accurate method (1e-6), at the price of a polished prism.
  `minimum_deviation_uncertainty()` gives the error budget.
- *V-block*: a sample with two ground faces at 90 degrees lies in the
  V-shaped groove of a block of the known index N, with a drop of index
  matching oil. A collimated beam that enters the block at normal incidence
  leaves it at the angle theta with ::

      n**2 = N**2 + sin(theta) sqrt(N**2 - sin(theta)**2)

  (`vblock_angle()`, `index_from_vblock()`), the shop method (1e-5).
- `fit_melt_dispersion()` turns indices measured at a few spectral lines
  into the dispersion of the melt: the catalogue curve plus a smooth
  correction.

Stress birefringence
--------------------
Glass under stress is birefringent. For light along z and the principal
stresses s1, s2 in the plane of the blank the path difference is
OPD = K (s1 - s2) t, with the stress optical coefficient K (N-BK7:
2.77e-6 mm**2/N, `stress_opd()`). `disk_compression_stress()` is the
exact stress of a disk squeezed along a diameter, the standard way to
calibrate K; `annealing_stress()` the parabolic residual stress that a
blank keeps when it cools too fast.

A *circular polariscope* reads the retardance delta = 2 pi OPD/lambda and
the direction theta of the fast axis: circularly polarized light, the
sample, and a rotating linear analyser at the angle beta give ::

      I(beta) = I0/2 (1 + sin(delta) sin(2(beta - theta)))

(`polariscope_frames()`, from Jones matrices); four analyser angles 45
degrees apart yield sin(delta) and theta (`polariscope_evaluate()`).

Lengths are in mm, stresses in N/mm**2 (MPa).

References
----------
P. Hartmann, "Optical Glass", SPIE Press (2014).

SCHOTT AG, TIE-27 "Stress in optical glass" and TIE-29 "Refractive index
and dispersion".

S. P. Timoshenko and J. N. Goodier, "Theory of Elasticity", 3rd ed.,
McGraw-Hill (1970) (disk under diametral compression).
"""

import numpy as np

from .polarimetry import retarder


# --- refractometers ---

def minimum_deviation(n, apex):
    """Minimum deviation (rad) of a prism of the index n and the apex angle
    `apex` (rad) in air."""

    return 2*np.arcsin(np.asarray(n)*np.sin(apex/2)) - apex


def index_from_minimum_deviation(deviation, apex):
    """Index of a prism from its minimum deviation, both angles in rad."""

    return np.sin((apex + np.asarray(deviation))/2)/np.sin(apex/2)


def prism_deviation(n, apex, incidence):
    """Deviation (rad) of a ray that hits the first face of a prism at the
    angle `incidence` (rad); nan where it is totally reflected inside."""

    r1 = np.arcsin(np.sin(incidence)/n)
    s = n*np.sin(apex - r1)
    with np.errstate(invalid="ignore"):
        return incidence + np.arcsin(np.where(np.abs(s) <= 1, s, np.nan)) - apex


def minimum_deviation_uncertainty(n, apex, u_apex, u_deviation):
    """Standard uncertainty of the index from those of the two angles (rad).

    Returns
    -------
    u_n, u_from_apex, u_from_deviation : numbers
        The combined uncertainty and its two contributions.
    """

    delta = minimum_deviation(n, apex)
    c_dev = np.cos((apex + delta)/2)/(2*np.sin(apex/2))
    c_apex = c_dev - n/(2*np.tan(apex/2))
    a, d = np.abs(c_apex)*u_apex, np.abs(c_dev)*u_deviation

    return np.hypot(a, d), a, d


def vblock_angle(n, n_block):
    """Exit angle (rad) of the beam of a V-block refractometer for a sample
    of the index n in a block of the index n_block."""

    a = np.sqrt(np.asarray(n)**2 - n_block**2/2)       # n cos(r), with the refraction at 45 degrees

    return np.arcsin((a - np.sqrt(n_block**2 - a**2))/np.sqrt(2))


def index_from_vblock(theta, n_block):
    """Index of the sample from the exit angle theta (rad) of a V-block."""

    s = np.sin(theta)

    return np.sqrt(n_block**2 + s*np.sqrt(n_block**2 - s**2))


def fit_melt_dispersion(wavelengths, indices, catalogue, terms=2):
    """Dispersion of a melt from the indices at a few lines: the catalogue
    curve plus a0 + a1/lambda**2 + ... fitted to the differences.

    Parameters
    ----------
    wavelengths, indices : arrays
        Vacuum wavelength in mm.
    catalogue : callable
        n(wavelength).
    terms : int, optional
        Number of correction terms.

    Returns
    -------
    n : callable
        n(wavelength) of the melt.
    coefficients : array
        In powers of (lambda_0/lambda)**2 with the mean wavelength lambda_0.
    """

    wl = np.asarray(wavelengths, dtype=float)
    wl0 = wl.mean()

    def basis(w):
        return np.stack([(wl0/np.asarray(w, dtype=float))**(2*j) for j in range(terms)], axis=-1)

    a = np.linalg.lstsq(basis(wl), np.asarray(indices) - catalogue(wl), rcond=None)[0]

    return (lambda w: catalogue(w) + basis(w) @ a), a


# --- stress ---

def disk_compression_stress(x, y, force, radius, thickness):
    """Plane stress of a disk squeezed by two opposite point forces along the
    y axis (tension positive).

    Returns
    -------
    s_x, s_y, t_xy : arrays
        Stress components, nan outside of the disk.
    """

    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = radius - y, radius + y
        r1, r2 = (x**2 + a**2)**2, (x**2 + b**2)**2
        c = -2*force/(np.pi*thickness)
        s_x = c*(a*x**2/r1 + b*x**2/r2 - 1/(2*radius))
        s_y = c*(a**3/r1 + b**3/r2 - 1/(2*radius))
        t_xy = c*(b**2*x/r2 - a**2*x/r1)
    out = x**2 + y**2 >= radius**2

    return tuple(np.where(out, np.nan, s) for s in (s_x, s_y, t_xy))


def annealing_stress(x, y, radius, edge_stress):
    """Residual stress of a round blank that cooled too fast: a radial
    temperature parabola frozen in, sigma_r = s (rho**2 - 1)/2 and
    sigma_phi = s (3 rho**2 - 1)/2 with the hoop stress s = `edge_stress` at
    the rim (negative: compression).

    Returns
    -------
    s_x, s_y, t_xy : arrays
    """

    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    rho2, phi = (x**2 + y**2)/radius**2, np.arctan2(y, x)
    s_r, s_p = edge_stress*(rho2 - 1)/2, edge_stress*(3*rho2 - 1)/2
    c, s = np.cos(phi), np.sin(phi)
    parts = (s_r*c**2 + s_p*s**2, s_r*s**2 + s_p*c**2, (s_r - s_p)*c*s)

    return tuple(np.where(rho2 > 1, np.nan, p) for p in parts)


def stress_opd(s_x, s_y, t_xy, thickness, K=2.77e-6):
    """Path difference and axis of the birefringence of a stressed plate.

    Parameters
    ----------
    s_x, s_y, t_xy : arrays
        Stress in N/mm**2.
    thickness : number
        In mm.
    K : number, optional
        Stress optical coefficient in mm**2/N (default N-BK7).

    Returns
    -------
    opd : array
        The absolute value of K (s1 - s2) t, in mm.
    axis : array
        Fast axis (rad, modulo pi): the direction of the smaller principal
        stress s2 (compression) for a positive K.
    """

    return (K*thickness*np.hypot(s_x - s_y, 2*t_xy),
            np.mod(0.5*np.arctan2(-2*t_xy, s_y - s_x), np.pi))


def polariscope_frames(retardance, axis, analysers=(0.0, np.pi/4, np.pi/2, 3*np.pi/4), quarter_wave_error=0.0):
    """Intensities of a circular polariscope: a polarizer at 45 degrees and a
    quarter wave plate, the sample, and a linear analyser.

    Parameters
    ----------
    retardance, axis : arrays
        Of the sample (rad).
    analysers : sequence, optional
        Analyser angles (rad).
    quarter_wave_error : number, optional
        Error of the retardance of the quarter wave plate (rad).

    Returns
    -------
    array (n_analysers, ...)
        For unit intensity on the sample.
    """

    E0 = retarder(np.pi/2 + quarter_wave_error, np.pi/2) @ (np.array([1.0, 1.0])/np.sqrt(2))
    E = retarder(retardance, axis) @ E0

    return np.stack([np.abs(np.cos(b)*E[..., 0] + np.sin(b)*E[..., 1])**2 for b in analysers])


def polariscope_evaluate(frames, background=None):
    """Retardance and axis from the four frames at the analyser angles 0, 45,
    90 and 135 degrees.

    Parameters
    ----------
    frames : array (4, ...)
    background : array (4, ...), optional
        Frames without a sample. Their residual signal, from an imperfect
        quarter wave plate, is subtracted.

    Returns
    -------
    retardance : array
        In [0, pi/2] (rad); larger retardances fold back.
    axis : array
        Fast axis (rad, modulo pi).
    """

    def contrast(f):
        f = np.asarray(f, dtype=float)
        return (f[0] - f[2])/(f[0] + f[2]), (f[1] - f[3])/(f[1] + f[3])

    c0, c45 = contrast(frames)
    if background is not None:
        b0, b45 = contrast(background)
        c0, c45 = c0 - b0, c45 - b45
    # I = (1 + sin(delta) sin(2 (beta - theta)))/2: c0 = -sin(delta) sin(2 theta), c45 = sin(delta) cos(2 theta)

    return np.arcsin(np.clip(np.hypot(c0, c45), 0, 1)), np.mod(0.5*np.arctan2(-c0, c45), np.pi)
