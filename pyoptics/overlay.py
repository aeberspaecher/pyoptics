"""Diffraction-based overlay: the shift between two patterned layers from
the asymmetry of the first diffraction orders of stacked gratings.

Overlay is the placement error of one lithography layer against the one
below it. Diffraction-based overlay (DBO) measures it on a target of two
line gratings of the same period p, one in the current resist layer and
one in a processed layer below, separated by the films in between. If the
top grating is shifted by x against the bottom one, the +1 and -1 orders
reflected by the stack are no longer equally bright: the asymmetry

    A = R(+1) - R(-1) ~ K sin(2 pi x/p) ~ K 2 pi x/p

is odd in x and vanishes for a symmetric stack at x = 0. The stack
sensitivity K depends on the wavelength, the polarization and the films
between the gratings, so it is calibrated on the wafer with two pads
programmed with the shifts x = OV + d and OV - d (`overlay_from_asymmetries()`):

    OV = d (A(+d) + A(-d))/(A(+d) - A(-d))    (linear model), or
    tan(2 pi OV/p) = tan(2 pi d/p) (A(+d) + A(-d))/(A(+d) - A(-d))    (sinusoidal).

Anything else that makes the stack asymmetric, a tilted sidewall or floor
of the etched bottom grating, adds an asymmetry that the formula reads as
overlay: the process-induced error, worst where K swings through zero.

`dbo_layers()` builds the stack for the RCWA of `litho.rcwa` (from the top:
the resist grating, uniform films, the bottom grating cut into slices by
`scatterometry.trapezoid_slices()`), `first_orders()` returns the
efficiencies of the +1 and -1 orders, and `dbo_asymmetry()` their
difference for a given shift.

Conventions: lengths in micrometres, as in `scatterometry`; lines along
y, the grating vector along x; TE is E along the lines.

References
----------
J. Bischoff, R. Brunner, J. Bauer and U. Haak, "Light diffraction based
overlay measurement", Proc. SPIE 4344, 222-233 (2001).

W. Yang, R. Lowe-Webb, S. Rabello, J. Hu, J.-Y. Lin, J. D. Heaton,
M. V. Dusa, A. J. den Boef, M. van der Schaar and A. Hunter, "Novel
diffraction-based spectroscopic method for overlay metrology", Proc. SPIE
5038, 200-207 (2003).

A. J. den Boef, "Optical wafer metrology sensors for process-robust CD and
overlay control in semiconductor device manufacturing", Surf. Topogr.:
Metrol. Prop. 4, 023001 (2016).
"""

import numpy as np

from .litho.rcwa import Layer, rcwa
from .scatterometry import trapezoid_slices

__all__ = ["dbo_layers", "first_orders", "dbo_asymmetry", "overlay_from_asymmetries",
           "stack_sensitivity"]


def _index(n, wavelength):
    return complex(n(wavelength) if callable(n) else n)


def _segment(center, width, period, n):
    return [(center, min(width, period*(1 - 1e-9)), n)] if width > 0 else []


def dbo_layers(wavelength, period, shift=0.0, top=(0.4, 0.1, 1.6), films=(),
               bottom=(0.4, 0.06, 90.0, 3.9), n_bottom_space=1.46, bottom_asymmetry=0.0,
               n_slices=6):
    """RCWA layers of a diffraction-based overlay target.

    Parameters
    ----------
    wavelength : number
    period : number
        Common period of the two gratings.
    shift : number, optional
        Position of the top grating against the bottom one (overlay plus
        the programmed bias).
    top : (cd, height, index), optional
        Rectangular lines of the top (resist) grating in air.
    films : sequence of (index, thickness), optional
        Uniform films between the gratings, from the top down.
    bottom : (cd, height, swa, index), optional
        Trapezoidal lines of the bottom grating.
    n_bottom_space : number or callable, optional
        Index between the bottom lines (the fill).
    bottom_asymmetry : number, optional
        Difference of the two sidewall angles of the bottom lines
        (degrees), see `scatterometry.trapezoid_slices()`.
    n_slices : int, optional
        Slices of the bottom trapezoid.

    Returns
    -------
    list of litho.rcwa.Layer
        From the top down; the substrate is given to `first_orders()`.
    """

    cd_t, h_t, n_t = top
    layers = [Layer(h_t, 1.0, _segment(shift, cd_t, period, _index(n_t, wavelength)))]
    layers += [Layer(d, _index(n, wavelength)) for n, d in films]
    cd_b, h_b, swa_b, n_b = bottom
    _, c, w, t = trapezoid_slices(cd_b, h_b, swa_b, n_slices, asymmetry=bottom_asymmetry)
    n_b, n_s = _index(n_b, wavelength), _index(n_bottom_space, wavelength)
    layers += [Layer(ti, n_s, _segment(ci, wi, period, n_b)) for ci, wi, ti in zip(c, w, t)]
    return layers


def first_orders(period, layers, wavelength, substrate, polarization="TE", angle=0.0,
                 n_orders=10):
    """Reflected efficiencies of the +1 and -1 orders of a stack.

    Parameters
    ----------
    period : number
    layers : list of litho.rcwa.Layer
    wavelength : number
    substrate : number or callable of the wavelength
    polarization : {"TE", "TM", "unpolarized"}, optional
    angle : number, optional
        Angle of incidence (degrees) in the plane across the lines.
    n_orders : int, optional

    Returns
    -------
    R_plus, R_minus : numbers
        Zero for an order that does not propagate.
    """

    res = rcwa(period, layers, wavelength, k_x=np.sin(np.radians(angle)), n_in=1.0,
               n_out=_index(substrate, wavelength), n_orders=n_orders)
    pols = {"TE": [(0, 1)], "TM": [(1, 0)], "unpolarized": [(0, 1), (1, 0)]}[polarization]
    R = np.mean([res.efficiencies(np.array(j, complex))[0][0] for j in pols], axis=0)
    i0 = res.i0
    return R[i0 + 1], R[i0 - 1]


def dbo_asymmetry(period, wavelength, shift, substrate, polarization="TE", n_orders=10, **stack):
    """Asymmetry R(+1) - R(-1) of a target with the top grating shifted by
    `shift`; `stack` is passed to `dbo_layers()`."""

    layers = dbo_layers(wavelength, period, shift=shift, **stack)
    rp, rm = first_orders(period, layers, wavelength, substrate, polarization, n_orders=n_orders)
    return rp - rm


def overlay_from_asymmetries(a_plus, a_minus, bias, period=None):
    """Overlay from the asymmetries of two pads with the biases +d and -d.

    Parameters
    ----------
    a_plus, a_minus : numbers or arrays
        Asymmetries of the pads with the shifts OV + d and OV - d.
    bias : number
        d.
    period : number, optional
        If given, the sinusoidal model A = K sin(2 pi x/p) is inverted
        exactly; otherwise the linear model A = K x.

    Returns
    -------
    overlay : number or array
    """

    ratio = (np.asarray(a_plus) + a_minus)/(np.asarray(a_plus) - a_minus)
    if period is None:
        return bias*ratio
    q = 2*np.pi/period
    return np.arctan(np.tan(q*bias)*ratio)/q


def stack_sensitivity(a_plus, a_minus, bias, period=None):
    """Stack sensitivity K of the model A = K x (or K sin(2 pi x/p) with
    `period`) from the asymmetries of the two biased pads."""

    if period is None:
        return (np.asarray(a_plus) - a_minus)/(2*bias)
    q = 2*np.pi/period
    ov = overlay_from_asymmetries(a_plus, a_minus, bias, period)
    return (np.asarray(a_plus) - a_minus)/(2*np.cos(q*ov)*np.sin(q*bias))
