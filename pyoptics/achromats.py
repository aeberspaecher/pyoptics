"""Designing a cemented achromat by hand: power split, glass choice,
secondary spectrum and the bending for spherical aberration and coma.

A thin lens of power phi in a glass of Abbe number V focuses blue and red
light phi/V apart in power. Two thin lenses in contact, a crown (high V)
and a flint (low V), cancel this primary colour when

    phi_1/V_1 + phi_2/V_2 = 0,   phi_1 + phi_2 = phi,

so phi_1 = phi V_1/(V_1 - V_2) and phi_2 = -phi V_2/(V_1 - V_2)
(`achromat_powers()`): the larger the difference of the Abbe numbers, the
weaker the two elements. F and C then share a focus, but the other
wavelengths do not: the secondary spectrum, f (P_1 - P_2)/(V_1 - V_2) with
the partial dispersions P (`pyoptics.glasses.secondary_spectrum()`). Glass
pairs on the normal line P = a + b V all leave about f/2000; an apochromat
needs a pair with the same P and different V (`glass_pairs()`).

The power split leaves one free parameter for a cemented doublet, the
bending (the shape factor X = (c_1 + c_2)/(c_1 - c_2) of the crown). The
third-order spherical aberration S_I is a quadratic in X, the coma S_II
linear (`thin_doublet_seidel()`, from the surface contributions of the
paraxial marginal and chief rays with zero thickness, the stop at the
lens). The zeros of S_I are the two classic solutions, crown-in-front
Fraunhofer form with a nearly equiconvex crown and a second form with a
steep cemented surface (`aplanatic_shapes()`). The coma changes sign between
them; the closer the two zeros, the smaller the coma, and where they merge
(a flint of high enough index) the doublet is aplanatic. The thin design
is then thickened (`pyoptics.delano.achromat()`) and checked with real
rays.

Units: lengths and wavelengths in mm, unless a name ends in _nm.

References
----------
W. T. Welford, "Aberrations of Optical Systems", Adam Hilger (1986),
chapters 7 and 9.

R. Kingslake and R. B. Johnson, "Lens Design Fundamentals", 2nd ed.,
Academic Press (2010), chapters 5 and 8.

W. J. Smith, "Modern Optical Engineering", 4th ed., McGraw-Hill (2008),
chapters 10 and 12.

A. E. Conrady, "Applied Optics and Optical Design", Part One, Dover
(1957), chapter 5.
"""

import numpy as np
from scipy.optimize import brentq

__all__ = ["achromat_powers", "doublet_curvatures", "thin_doublet_seidel", "aplanatic_shapes",
           "glass_pairs"]


def achromat_powers(power, V_1, V_2):
    """Powers of the two elements of a thin achromat.

    Parameters
    ----------
    power : number
        Total power 1/f.
    V_1, V_2 : numbers
        Abbe numbers of the first (crown) and the second (flint) glass.

    Returns
    -------
    phi_1, phi_2 : numbers
    """

    return power*V_1/(V_1 - V_2), -power*V_2/(V_1 - V_2)


def doublet_curvatures(power, n_1, V_1, n_2, V_2, shape):
    """Curvatures of a thin cemented achromat.

    Parameters
    ----------
    power : number
    n_1, V_1, n_2, V_2 : numbers
        Index and Abbe number of the first and the second element.
    shape : number or array
        Shape factor X = (c_1 + c_2)/(c_1 - c_2) of the first element:
        X = 0 is equiconvex, X = 1 makes the cemented surface flat and
        X = -1 the front surface.

    Returns
    -------
    c_1, c_2, c_3 : numbers or arrays
        Curvatures of the front, the cemented and the back surface.
    """

    phi_1, phi_2 = achromat_powers(power, V_1, V_2)
    d1 = phi_1/(n_1 - 1)                 # c1 - c2
    c1 = d1*(np.asarray(shape) + 1)/2
    c2 = c1 - d1
    c3 = c2 - phi_2/(n_2 - 1)
    return c1, c2, c3


def thin_doublet_seidel(power, n_1, V_1, n_2, V_2, shape, semi_aperture=1.0, field_angle=1.0):
    """Third-order spherical aberration and coma of a thin cemented
    achromat for an object at infinity, with the stop at the lens.

    The Seidel sums S_I = -sum A**2 h Delta(u/n) and S_II = -sum A Abar h
    Delta(u/n) of the three surfaces (A = n(u + h c), Abar = n ubar), for
    the marginal ray of height `semi_aperture` and the chief ray of slope
    `field_angle`; the convention of `pyoptics.raytrace.System.seidel()`.

    Parameters
    ----------
    power, n_1, V_1, n_2, V_2 : numbers
    shape : number or array
        Shape factor of the first element.
    semi_aperture, field_angle : numbers, optional

    Returns
    -------
    S_I, S_II : numbers or arrays
    """

    cs = doublet_curvatures(power, n_1, V_1, n_2, V_2, shape)
    ns = (1.0, n_1, n_2, 1.0)
    h = semi_aperture
    u, ub = 0.0, field_angle
    S_I = 0.0
    S_II = 0.0
    for i, c in enumerate(cs):
        n1, n2 = ns[i], ns[i + 1]
        A = n1*(u + h*c)
        Ab = n1*ub
        u2 = (n1*u - h*c*(n2 - n1))/n2
        ub2 = n1*ub/n2
        d = u2/n2 - u/n1
        S_I = S_I - A**2*h*d
        S_II = S_II - A*Ab*h*d
        u, ub = u2, ub2
    return S_I, S_II


def aplanatic_shapes(power, n_1, V_1, n_2, V_2, shapes=(-6.0, 6.0)):
    """Shape factors of the first element at which the spherical aberration
    of the thin cemented achromat vanishes, with the coma there.

    Parameters
    ----------
    power, n_1, V_1, n_2, V_2 : numbers
    shapes : (number, number), optional
        Search range of the shape factor.

    Returns
    -------
    list of (shape, S_I = 0, S_II)
        Zero, one or two solutions, sorted by shape. S_II for unit
        semi-aperture and field angle.
    """

    X = np.linspace(*shapes, 2001)
    S1 = thin_doublet_seidel(power, n_1, V_1, n_2, V_2, X)[0]
    out = []
    for i in np.flatnonzero(np.sign(S1[:-1]) != np.sign(S1[1:])):
        x0 = brentq(lambda x: thin_doublet_seidel(power, n_1, V_1, n_2, V_2, x)[0], X[i], X[i + 1],
                    xtol=1e-13)
        out.append((x0, 0.0, thin_doublet_seidel(power, n_1, V_1, n_2, V_2, x0)[1]))
    return out


def glass_pairs(crown, flints, power=1.0):
    """Thin cemented achromats of one crown with each of a list of flints:
    the element powers, the secondary spectrum and the coma of the
    aplanatic (S_I = 0) solutions.

    Parameters
    ----------
    crown : pyoptics.glasses.Glass
    flints : sequence of pyoptics.glasses.Glass
    power : number, optional

    Returns
    -------
    list of dict
        name, phi_1, phi_2, secondary (focus of g behind the common focus
        of F and C, in the length unit of 1/power), shapes and comas of the
        aplanatic solutions (empty if none).
    """

    from .glasses import secondary_spectrum

    out = []
    for fl in flints:
        if fl.V_d >= crown.V_d:
            continue
        p1, p2 = achromat_powers(power, crown.V_d, fl.V_d)
        sol = aplanatic_shapes(power, crown.n_d, crown.V_d, fl.n_d, fl.V_d)
        out.append(dict(name=fl.name, phi_1=p1, phi_2=p2, secondary=secondary_spectrum(crown, fl, 1/power),
                        shapes=[s[0] for s in sol], comas=[s[2] for s in sol]))
    return out
