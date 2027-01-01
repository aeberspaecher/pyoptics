"""Diffraction gratings: the grating equation, thin-grating efficiencies and
rigorous efficiencies of surface relief gratings.

A periodic structure of period Lambda splits a plane wave into discrete
orders m. Their directions follow from the periodicity alone, the
**grating equation** (`order_angles()`, `propagating_orders()`)::

    n_out sin(theta_m) = n_in sin(theta_i) + m lambda/Lambda,

and an order with abs(n_out sin theta_m) > n_out is evanescent; where an order
just turns evanescent (a Rayleigh wavelength) the efficiencies of the
others jump (Wood's anomalies, `rayleigh_wavelengths()`). In the Littrow
mount the order m goes back along the incident beam,
sin theta = m lambda/(2 Lambda) (`littrow_angle()`). A grating of N
illuminated periods resolves lambda/dlambda = m N (`resolving_power()`).

How much light goes into each order depends on the shape of the period.
For a **thin** grating (period >> wavelength, shallow profile) the
transmission t(x) of one period is a Fourier series and the efficiency of
order m is abs(c_m)**2 (`thin_grating_efficiencies()` for any sampled
period; closed forms in `binary_phase_efficiency()`,
`sinusoidal_phase_efficiency()`, `blazed_efficiency()`,
`amplitude_grating_efficiency()`). For periods of a few wavelengths the
thin model fails and the efficiencies depend on the polarization: the
rigorous coupled-wave analysis (RCWA) of `pyoptics.litho.rcwa` solves
Maxwell's equations for the relief, sliced into lamellar layers
(`relief_layers()`, `rcwa_efficiencies()`).

Conventions: lengths in the same unit (micrometres in the examples); the
grooves run along y, the grating vector along x; TE has E along the grooves
(y), TM has H along the grooves. Angles in radians.

References
----------
E. G. Loewen and E. Popov, "Diffraction Gratings and Applications",
Marcel Dekker (1997).

C. Palmer and E. Loewen, "Diffraction Grating Handbook", 8th ed., MKS
Newport (2020).

M. G. Moharam, E. B. Grann, D. A. Pommet and T. K. Gaylord, "Formulation
for stable and efficient implementation of the rigorous coupled-wave
analysis of binary gratings", J. Opt. Soc. Am. A 12, 1068-1076 (1995).

D. A. Pommet, M. G. Moharam and E. B. Grann, "Limits of scalar diffraction
theory for diffractive phase elements", J. Opt. Soc. Am. A 11, 1827-1834
(1994).

J. W. Goodman, "Introduction to Fourier Optics", 4th ed., W. H. Freeman
(2017), section 4.4.
"""

import numpy as np
from scipy.special import jv

__all__ = ["order_angles", "propagating_orders", "littrow_angle", "rayleigh_wavelengths", "resolving_power",
           "angular_dispersion", "thin_grating_efficiencies", "amplitude_grating_efficiency",
           "binary_phase_efficiency", "sinusoidal_phase_efficiency", "blazed_efficiency",
           "relief_layers", "rcwa_efficiencies"]


def order_angles(wavelength, period, orders, angle_in=0.0, n_in=1.0, n_out=1.0):
    """Directions of the diffraction orders from the grating equation
    n_out sin(theta_m) = n_in sin(theta_i) + m lambda/Lambda.

    Parameters
    ----------
    wavelength : number or array
        Vacuum wavelength in the unit of the other lengths.
    period : number
    orders : int or array of int
    angle_in : number, optional
        Angle of incidence (radians) in the medium n_in.
    n_in, n_out : numbers, optional
        Indices of the incidence medium and of the medium of the orders
        (n_out = n_in for reflected orders).

    Returns
    -------
    array
        Angles theta_m (radians), NaN for evanescent orders.
    """

    s = (n_in*np.sin(angle_in) + np.asarray(orders)*np.asarray(wavelength)/period)/n_out
    with np.errstate(invalid="ignore"):
        return np.where(np.abs(s) <= 1, np.arcsin(np.clip(s, -1, 1)), np.nan)


def propagating_orders(wavelength, period, angle_in=0.0, n_in=1.0, n_out=1.0):
    """The orders that propagate in the medium n_out.

    Parameters
    ----------
    wavelength, period : numbers
        Vacuum wavelength in the unit of the other lengths.
    angle_in : number, optional
    n_in, n_out : numbers, optional

    Returns
    -------
    array of int
    """

    a = n_in*np.sin(angle_in)
    m_lo = int(np.ceil((-n_out - a)*period/wavelength - 1e-12))
    m_hi = int(np.floor((n_out - a)*period/wavelength + 1e-12))
    return np.arange(m_lo, m_hi + 1)


def littrow_angle(wavelength, period, order=1):
    """Littrow angle: the order goes back along the incident beam,
    sin(theta) = m lambda/(2 Lambda).

    Parameters
    ----------
    wavelength, period : numbers or arrays
        Vacuum wavelength in the unit of the other lengths.
    order : int, optional

    Returns
    -------
    array
        Angle (radians), NaN if no Littrow mount exists.
    """

    s = order*np.asarray(wavelength)/(2*period)
    with np.errstate(invalid="ignore"):
        return np.where(np.abs(s) <= 1, np.arcsin(np.clip(s, -1, 1)), np.nan)


def rayleigh_wavelengths(period, angle_in=0.0, n_in=1.0, n_out=1.0, max_order=5):
    """Wavelengths at which an order grazes the grating in the medium n_out
    (Rayleigh anomalies): n_in sin(theta_i) + m lambda/Lambda = +-n_out.

    Parameters
    ----------
    period : number
    angle_in : number, optional
    n_in, n_out : numbers, optional
    max_order : int, optional

    Returns
    -------
    dict
        {m: wavelength} for the orders up to max_order with a positive
        wavelength. For n_in sin(theta_i) > n_out (beyond total internal
        reflection of the zero order) a negative order grazes at two
        wavelengths and propagates between them; its value is then the
        array of both, ascending.
    """

    a = n_in*np.sin(angle_in)
    out = {}
    for m in range(-max_order, max_order + 1):
        if m == 0:
            continue
        lam = np.sort([(sgn*n_out - a)*period/m for sgn in (1, -1)])
        lam = lam[lam > 0]
        if len(lam):
            out[m] = lam[0] if len(lam) == 1 else lam
    return out


def resolving_power(order, n_periods):
    """Resolving power lambda/dlambda = m N of a grating with N illuminated
    periods in the order m.

    Parameters
    ----------
    order : int
    n_periods : number

    Returns
    -------
    number
    """

    return abs(order)*n_periods


def angular_dispersion(wavelength, period, order, angle_out):
    """Angular dispersion d(theta_m)/d(lambda) = m/(Lambda cos(theta_m)) (in
    air).

    Parameters
    ----------
    wavelength : number
        Not needed for the formula; kept for symmetry with the other functions.
    period : number
    order : int
    angle_out : number
        Diffraction angle theta_m (radians).

    Returns
    -------
    number
        Radians per unit of wavelength.
    """

    return order/(period*np.cos(angle_out))


def thin_grating_efficiencies(transmission, orders):
    """Efficiencies abs(c_m)**2 of a thin grating from the complex
    transmission (or reflection) of one period, sampled at equidistant
    points: the Fourier coefficients c_m = <t exp(-2 pi i m x/Lambda)>.

    Parameters
    ----------
    transmission : 1D complex array
        t(x) over one period (without the end point).
    orders : array of int

    Returns
    -------
    array
        Efficiencies of the orders.
    """

    t = np.asarray(transmission, dtype=complex)
    n = len(t)
    x = np.arange(n)/n
    c = np.array([np.mean(t*np.exp(-2j*np.pi*m*x)) for m in np.atleast_1d(orders)])
    return np.abs(c)**2


def amplitude_grating_efficiency(order, duty=0.5):
    """Ronchi (binary amplitude) grating, open fraction `duty`:
    eta_0 = D**2, eta_m = (sin(pi m D)/(pi m))**2.

    Parameters
    ----------
    order : int or array
    duty : number, optional

    Returns
    -------
    array
    """

    m = np.asarray(order, dtype=float)
    return np.where(m == 0, duty**2, (duty*np.sinc(m*duty))**2)


def binary_phase_efficiency(order, phase, duty=0.5):
    """Binary phase grating with the phase step `phase` over the fraction
    `duty` of the period: eta_0 = 1 - 2 D (1 - D)(1 - cos phi),
    eta_m = 2 (1 - cos phi)(sin(pi m D)/(pi m))**2.

    Parameters
    ----------
    order : int or array
    phase : number
        Phase step (radians); pi suppresses the zero order at D = 1/2.
    duty : number, optional

    Returns
    -------
    array
    """

    m = np.asarray(order, dtype=float)
    return np.where(m == 0, 1 - 2*duty*(1 - duty)*(1 - np.cos(phase)),
                    2*(1 - np.cos(phase))*(duty*np.sinc(m*duty))**2)


def sinusoidal_phase_efficiency(order, amplitude):
    """Sinusoidal phase grating t = exp(i a sin(2 pi x/Lambda)):
    eta_m = J_m(a)**2.

    Parameters
    ----------
    order : int or array
    amplitude : number
        Phase amplitude a (radians), half the peak-to-valley phase.

    Returns
    -------
    array
    """

    return jv(np.asarray(order), amplitude)**2


def blazed_efficiency(order, wavelength, blaze_wavelength, blaze_order=1):
    """Thin blazed (sawtooth phase) grating whose ramp is blaze_order
    waves deep at the blaze wavelength: eta_m = sinc(m - alpha)**2 with
    alpha = blaze_order*blaze_wavelength/wavelength (material dispersion
    neglected).

    Parameters
    ----------
    order : int or array
    wavelength : number or array
        Vacuum wavelength in the unit of the other lengths.
    blaze_wavelength : number
    blaze_order : int, optional

    Returns
    -------
    array
    """

    alpha = blaze_order*blaze_wavelength/np.asarray(wavelength, dtype=float)
    return np.sinc(np.asarray(order) - alpha)**2


def relief_layers(profile, period, depth, n_grating, n_ambient=1.0, n_layers=20, substrate=None):
    """A surface relief sliced into lamellar RCWA layers (staircase).

    Parameters
    ----------
    profile : callable
        Height h(x)/depth in [0, 1] over one period, x in [0, period).
        Material (n_grating) lies below the surface.
    period, depth : numbers
    n_grating : complex
        Index of the grating material.
    n_ambient : complex, optional
        Index above the relief.
    n_layers : int, optional
    substrate : number, optional
        Thickness of a uniform layer of n_grating added below the relief
        (none by default; the exit medium is usually the substrate).

    Returns
    -------
    list of rcwa.Layer
        From the top (incidence side) down.
    """

    from .litho.rcwa import Layer

    x = (np.arange(2000) + 0.5)/2000*period
    h = np.clip(profile(x), 0, 1)
    layers = []
    for k in range(n_layers):
        level = 1 - (k + 0.5)/n_layers          # from the top down
        inside = h >= level
        # runs of material as (centre, width) segments
        segs = []
        if inside.all():
            layers.append(Layer(depth/n_layers, n_grating))
            continue
        edges = np.flatnonzero(np.diff(np.r_[False, inside, False].astype(int)))
        starts, ends = edges[::2], edges[1::2]
        if inside[0] and inside[-1] and len(starts) > 1:     # wraps around the period
            starts, ends = starts[1:], np.r_[ends[1:-1], ends[0] + len(x)]
        dx = period/len(x)
        for s, e in zip(starts, ends):
            w = (e - s)*dx
            segs.append(((s*dx + w/2) % period, w, n_grating))
        layers.append(Layer(depth/n_layers, n_ambient, segs))
    if substrate:
        layers.append(Layer(substrate, n_grating))
    return layers


def rcwa_efficiencies(period, layers, wavelength, angle_in=0.0, n_in=1.0, n_out=1.0, polarization="TE",
                      n_orders=15):
    """Reflected and transmitted efficiencies of the orders from the RCWA
    of `pyoptics.litho.rcwa`, in the plane of incidence perpendicular to
    the grooves.

    Parameters
    ----------
    period : number
    layers : sequence of rcwa.Layer
        From the incidence side.
    wavelength : number or array
        Vacuum wavelength(s), computed one by one, in the unit of the other
        lengths.
    angle_in : number, optional
        Angle of incidence (radians) in n_in.
    n_in, n_out : numbers, optional
    polarization : {"TE", "TM"}, optional
        TE: E along the grooves; TM: H along the grooves.
    n_orders : int, optional
        Orders -n_orders..n_orders are kept.

    Returns
    -------
    orders : array of int
    R, T : arrays
        Efficiencies, shape (len(wavelength), 2 n_orders + 1) (or
        (2 n_orders + 1,) for a single wavelength).
    """

    from .litho.rcwa import rcwa

    jones = (0.0, 1.0) if polarization == "TE" else (1.0, 0.0)
    lam = np.atleast_1d(np.asarray(wavelength, dtype=float))
    R, T = [], []
    for wl in lam:
        res = rcwa(period, layers, wl, k_x=n_in*np.sin(angle_in), n_in=n_in, n_out=n_out, n_orders=n_orders)
        r, t = res.efficiencies(jones)
        R.append(r[0])
        T.append(t[0])
        m = res.m
    R, T = np.array(R), np.array(T)
    if np.ndim(wavelength) == 0:
        R, T = R[0], T[0]
    return m, R, T
