"""Thermal analysis of lenses: glasses, air and the geometry of a
`raytrace.System` at another temperature and pressure.

A lens designed at 20 deg C and 1 atm changes when it gets warm or cold, or
goes into vacuum: the glasses change their index (dn/dT), the lenses and
their mount expand, and so does the air around them. `system_at()` builds a
copy of a system at another temperature and pressure, which can then be
traced and analysed like any other; `thermal_focus_shift()` gives the
paraxial defocus and focal length change over a range of temperatures,
`thermal_glass_constant()` the change of the power of a thin lens, and
`athermal_achromat()` the thin doublet that is achromatic *and* keeps its
focus on a detector held by a mount of a given expansion.

Glass index
-----------
The catalogues of `pyoptics.glasses` carry the SCHOTT model of the
temperature coefficient of the absolute index (SCHOTT TIE-19) with the
constants D0, D1, D2, E0, E1 and lambda_TK of every glass ::

    dn_abs(lambda, dT) = (n**2 - 1)/(2 n) (D0 dT + D1 dT**2 + D2 dT**3
                                          + (E0 dT + E1 dT**2)/(lambda**2 - lambda_TK**2))

with dT = T - T0 from the reference temperature T0 of the catalogue data
(20 deg C for most vendors, 25 deg C for OHARA) and lambda in um (the sign
of lambda_TK is kept in front of lambda_TK**2, as in the catalogues of lens
design programs). Catalogue indices are relative to air at T0 and 1 atm;
`glass_index()` follows the usual chain (the one of Zemax OpticStudio):

1. the wavelength of the system is a wavelength in the air around the lens
   (at T, P); it is turned into the vacuum wavelength and then into the
   wavelength in air at the catalogue's conditions,
2. the catalogue index there times the air index is the absolute index at
   T0,
3. plus dn_abs from above is the absolute index at T,
4. divided by the index of air at (T, P) is the index relative to the air
   around the lens, which is what the ray tracer uses (air spaces have
   index 1).

At the catalogue's own conditions this is the catalogue index, exactly. In
vacuum (P = 0) the index of air is 1 and the result is the absolute index.

The index of air is the formula of Kohlrausch with Edlen's dispersion, as
used for thermal analysis in lens design programs ::

    n_air = 1 + (n_ref - 1) P/(1 + 3.4785e-3 (T - 15)),
    n_ref = 1 + 1e-8 (6432.8 + 2949810 l**2/(146 l**2 - 1) + 25540 l**2/(41 l**2 - 1))

(l in um, T in deg C, P in atm), `air_index()`. For precise standard air
see `materials.air_index()` (Ciddor).

Geometry
--------
Every surface scales isotropically by ``1 + alpha dT`` with the coefficient
of thermal expansion (CTE) alpha of its material: the glass behind the
surface if there is one, else the glass in front of it, else the mount (a
mirror: its substrate, ``cte={index: alpha}``). Scaling a surface by s
multiplies its radii, semi diameter, decentre, normalization radius and
departure coefficients (Zernike, Q) by s and an aspheric coefficient A_2k
by s**(1 - 2k); conics stay. A glass thickness grows with the glass, an air
space with the mount (the spacers hold the vertices), including the image
distance (the detector sits in the mount) unless ``refocus=True``. Every
CTE can be overridden per surface. Model glasses (n_d, V_d) and functions
n(wavelength) have no thermal data: they keep their index (a warning lists
them) and their thicknesses use the mount's CTE, unless ``cte`` gives one.

The CTE of the catalogues is the mean value from -30 to +70 deg C. Common
mounts: aluminium 23.6e-6/K, stainless steel 17.3e-6/K, titanium 8.6e-6/K,
Invar 1.3e-6/K, carbon fibre composite about 0 to 2e-6/K (`MOUNTS`).

Thin lens and athermal achromat
-------------------------------
The power phi = (n - 1)(c1 - c2) of a thin lens changes with temperature as
dphi/dT = -x phi, with the thermal glass constant (also thermo-optical
coefficient) ::

    x = alpha - (dn/dT)/(n - 1),

dn/dT relative to the surrounding air. Its focal length grows by x f per
kelvin. A lens in a mount of CTE alpha_h keeps its focus on the detector if
x = alpha_h. A thin doublet with the powers phi_1 + phi_2 = phi is
achromatic for phi_1/V_1 + phi_2/V_2 = 0 and athermal for
x_1 phi_1 + x_2 phi_2 = alpha_h phi; in a plot of x over 1/V the two
glasses of an athermal achromat lie on a straight line through
(0, alpha_h). `athermal_achromat()` gives the powers for a pair of glasses
from the first two conditions and the residual focus drift of the third.

Notebook 416 (athermal lens design).

References
----------
SCHOTT AG, "Temperature coefficient of the refractive index", Technical
Information TIE-19 (2016).

B. Edlen, "The dispersion of standard air", J. Opt. Soc. Am. 43, 339-344
(1953).

T. H. Jamieson, "Thermal effects in optical systems", Opt. Eng. 20,
156-160 (1981).

P. J. Rogers, "Athermalization of IR optical systems", Proc. SPIE CR38,
69-94 (1991).
"""

import warnings
from collections import namedtuple

import numpy as np

from .glasses import Glass, LINES
from .utils import check_unit

# Mean CTE (1/K) of common mount materials around room temperature.
MOUNTS = {"aluminium": 23.6e-6, "stainless steel": 17.3e-6, "brass": 19.0e-6,
          "titanium": 8.6e-6, "invar": 1.3e-6, "carbon fibre": 0.5e-6}

REFERENCE_TEMPERATURE = 20.0   # deg C
REFERENCE_PRESSURE = 1.0       # atm

__all__ = ["MOUNTS", "air_index", "glass_index", "ThermalGlass", "system_at",
           "ThermalFocus", "thermal_focus_shift", "thermal_glass_constant", "AthermalAchromat",
           "athermal_achromat"]


def _um(wavelength_nm):
    w = LINES[wavelength_nm] if isinstance(wavelength_nm, str) else wavelength_nm
    return np.asarray(w, float)*1e-3


def air_index(wavelength_nm, temperature=REFERENCE_TEMPERATURE, pressure=REFERENCE_PRESSURE):
    """Index of air (Kohlrausch, Edlen 1953) at a temperature and pressure.

    Parameters
    ----------
    wavelength_nm : number, array or str
        Wavelength in nm (or a line name).
    temperature : number, optional
        Temperature in deg C.
    pressure : number, optional
        Pressure in atm (1 atm = 101325 Pa); 0 is vacuum (index 1). Values
        above 1000 raise an error, they are probably in Pa.

    Returns
    -------
    number or array
        1.000272 at 587.6 nm, 20 deg C, 1 atm.
    """

    check_unit(pressure, 0.0, 1000.0, "the pressure in atm")
    l2 = _um(wavelength_nm)**2
    n_ref = 1.0 + 1e-8*(6432.8 + 2949810.0*l2/(146.0*l2 - 1.0) + 25540.0*l2/(41.0*l2 - 1.0))

    return (1.0 + (n_ref - 1.0)*pressure/(1.0 + 3.4785e-3*(temperature - 15.0)))[()]


def _thermal_data(glass):
    D = getattr(glass, "dndT", None)
    if D is None:
        raise ValueError("Glass {} has no dn/dT data.".format(glass.name))
    T0 = glass.T0 if glass.T0 is not None else REFERENCE_TEMPERATURE
    return np.asarray(D, float), T0


def glass_index(glass, wavelength_nm, temperature=REFERENCE_TEMPERATURE,
                pressure=REFERENCE_PRESSURE):
    """Index of a catalogue glass at a temperature and pressure, relative to
    the air around it (see the module docstring).

    Parameters
    ----------
    glass : glasses.Glass
        A glass with dn/dT data (``glass.dndT``).
    wavelength_nm : number, array or str
        Wavelength in nm in the air at (temperature, pressure).
    temperature : number, optional
        deg C.
    pressure : number, optional
        atm; 0 for vacuum (then the absolute index).

    Returns
    -------
    number or array
    """

    (D0, D1, D2, E0, E1, l_tk), T0 = _thermal_data(glass)
    lam = _um(wavelength_nm)
    # the indices of air at the wavelength given (the dispersion of air over
    # the small shifts of the wavelength is negligible)
    n_air = air_index(lam*1e3, temperature, pressure)
    n_air0 = air_index(lam*1e3, T0, REFERENCE_PRESSURE)
    lam_vac = lam*n_air
    n_rel0 = glass.n(lam_vac/n_air0*1e3)
    dT = temperature - T0
    dn = (n_rel0**2 - 1.0)/(2.0*n_rel0)*(D0*dT + D1*dT**2 + D2*dT**3
                                         + (E0*dT + E1*dT**2)/(lam_vac**2 - np.sign(l_tk)*l_tk**2))

    return ((n_rel0*n_air0 + dn)/n_air)[()]


class ThermalGlass:
    """A catalogue glass at a fixed temperature and pressure, as a material
    of `raytrace.Surface` (a callable n(wavelength_nm)).

    Parameters
    ----------
    glass : glasses.Glass
    temperature : number
        deg C.
    pressure : number, optional
        atm.
    """

    def __init__(self, glass, temperature, pressure=REFERENCE_PRESSURE):
        _thermal_data(glass)
        self.glass, self.temperature, self.pressure = glass, float(temperature), float(pressure)

    def __call__(self, wavelength_nm):
        return glass_index(self.glass, wavelength_nm, self.temperature, self.pressure)

    n = __call__

    @property
    def name(self):
        """Name of the glass."""

        return self.glass.name

    @property
    def cte(self):
        """Thermal expansion coefficient of the glass."""

        return self.glass.cte

    def __repr__(self):
        return "ThermalGlass({!r}, {} C, {} atm)".format(self.glass.name, self.temperature,
                                                         self.pressure)


def _base_glass(material):
    if isinstance(material, ThermalGlass):
        return material.glass
    if isinstance(material, Glass):
        return material
    return None


def _scale_surface(surface, s):
    """Scale a surface (in place) isotropically by s about its vertex."""

    for name in ("R", "R_x", "semi_diameter", "norm_radius"):
        v = getattr(surface, name, None)
        if v is not None and np.isfinite(v):
            setattr(surface, name, v*s)
    for name in ("aspheric", "aspheric_x"):
        a = getattr(surface, name, None)
        if a:
            setattr(surface, name, tuple(A*s**(1 - 2*k) for k, A in enumerate(a, start=2)))
    for name in ("q", "cos", "sin"):
        a = getattr(surface, name, None)
        if a is not None and len(a):
            setattr(surface, name, type(a)(np.asarray(a, float)*s) if not isinstance(a, tuple)
                    else tuple(np.asarray(a, float)*s))
    if getattr(surface, "zernike", None):
        surface.zernike = tuple((j, c*s) for j, c in surface.zernike)
    if getattr(surface, "centre", None) is not None:
        surface.centre = tuple(float(c)*s for c in surface.centre)
    surface.decenter = tuple(d*s for d in surface.decenter)


def system_at(system, temperature, pressure=REFERENCE_PRESSURE, mount_cte=MOUNTS["aluminium"],
              reference_temperature=REFERENCE_TEMPERATURE, cte=None, refocus=False):
    """Copy of a system at another temperature and pressure.

    Glasses of `pyoptics.glasses` become `ThermalGlass` materials at
    (temperature, pressure), surfaces and thicknesses expand from
    reference_temperature (the temperature of the design) as described in
    the module docstring. The system passed in is not changed.

    Parameters
    ----------
    system : raytrace.System
        The lens as designed at reference_temperature.
    temperature : number
        deg C.
    pressure : number, optional
        atm (0: vacuum).
    mount_cte : number, optional
        CTE (1/K) of the mount, which sets the air spaces (and mirrors
        without a ``cte`` entry). Default aluminium.
    reference_temperature : number, optional
        deg C at which the geometry of ``system`` is valid.
    cte : dict, optional
        {surface index: CTE} overrides: for a surface the CTE of its
        geometry and of the thickness behind it (a mirror substrate, a model
        glass, a spacer of another material).
    refocus : bool, optional
        Put the image plane into the paraxial focus of the copy (a focus
        mechanism) instead of letting the image distance expand with the
        mount.

    Returns
    -------
    raytrace.System
    """

    cte = dict(cte or {})
    dT = temperature - reference_temperature
    out = system.copy()
    for key in ("_operand_cache", "_constants"):   # results cached for the nominal lens
        out.__dict__.pop(key, None)
    S = out.surfaces
    no_data = []

    media = [None]*len(S)     # CTE of the solid behind each surface (None: air)
    current = None
    for i, s in enumerate(S):
        if s.changes_medium:
            g = _base_glass(s.material)
            if s.material is None and abs(s.n_after - 1.0) < 1e-9:
                current = None
            elif i in cte:
                current = cte[i]
            elif g is not None and g.cte is not None:
                current = g.cte
            else:
                current = mount_cte
        media[i] = current

    for i, s in enumerate(S):
        if i in cte:
            alpha = cte[i]
        elif media[i] is not None:
            alpha = media[i]
        elif i > 0 and media[i - 1] is not None:
            alpha = media[i - 1]
        else:
            alpha = mount_cte
        _scale_surface(s, 1.0 + alpha*dT)
        gap_alpha = media[i] if media[i] is not None else cte.get(i, mount_cte)
        s.thickness = s.thickness*(1.0 + gap_alpha*dT)
        if s.changes_medium:
            g = _base_glass(s.material)
            if g is not None and getattr(g, "dndT", None) is not None:
                s.material = ThermalGlass(g, temperature, pressure)
            elif media[i] is not None:
                no_data.append(i)
    if not np.isinf(out.object_distance):
        out.object_distance = out.object_distance*(1.0 + mount_cte*dT)
    if no_data:
        warnings.warn("Surfaces {} have materials without dn/dT data; their index is kept."
                      .format(no_data), stacklevel=2)
    if refocus:
        S[-1].thickness = 0.0
        S[-1].thickness = out.paraxial().image_distance
    return out


ThermalFocus = namedtuple("ThermalFocus", ["temperature", "defocus", "efl", "image_distance"])
ThermalFocus.__doc__ = """Result of `thermal_focus_shift()`.

Attributes
----------
temperature : array (deg C)
defocus : array, paraxial focus minus image plane, relative to the value at
    the reference temperature (> 0: focus behind the detector)
efl : array, effective focal length
image_distance : array, paraxial image distance from the last vertex
"""


def thermal_focus_shift(system, temperatures, pressure=REFERENCE_PRESSURE,
                        mount_cte=MOUNTS["aluminium"], reference_temperature=REFERENCE_TEMPERATURE,
                        cte=None):
    """Paraxial defocus and focal length over temperature.

    Parameters
    ----------
    system : raytrace.System
    temperatures : sequence
        deg C.
    pressure, mount_cte, reference_temperature, cte : optional
        See `system_at()`.

    Returns
    -------
    ThermalFocus
    """

    def state(T):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = system_at(system, T, pressure, mount_cte, reference_temperature, cte)
        p = s.paraxial()
        return p.image_distance - s.surfaces[-1].thickness, p.efl, p.image_distance

    T = np.asarray(temperatures, float)
    d0 = state(reference_temperature)[0]
    rows = np.array([state(t) for t in T])

    return ThermalFocus(T, rows[:, 0] - d0, rows[:, 1], rows[:, 2])


def thermal_glass_constant(glass, wavelength_nm="d", temperature=REFERENCE_TEMPERATURE,
                           pressure=REFERENCE_PRESSURE, dT=1.0):
    """Thermal glass constant x = alpha - (dn/dT)/(n - 1) (1/K): a thin
    lens's focal length grows by x f per kelvin.

    Parameters
    ----------
    glass : glasses.Glass
    wavelength_nm : number or str, optional
        Vacuum wavelength in nm.
    temperature, pressure : number, optional
    dT : number, optional
        Half step of the central difference of n.

    Returns
    -------
    float
    """

    n = glass_index(glass, wavelength_nm, temperature, pressure)
    dndT = (glass_index(glass, wavelength_nm, temperature + dT, pressure)
            - glass_index(glass, wavelength_nm, temperature - dT, pressure))/(2*dT)

    return float(glass.cte - dndT/(n - 1.0))


AthermalAchromat = namedtuple("AthermalAchromat", ["phi", "x", "V", "dfdT", "dfdT_mount",
                                                   "residual"])
AthermalAchromat.__doc__ = """Thin doublet of `athermal_achromat()`.

Attributes
----------
phi : (phi_1, phi_2), element powers of the achromat
x : (x_1, x_2), thermal glass constants
V : (V_1, V_2), Abbe numbers
dfdT : focal length drift of the doublet (length/K)
dfdT_mount : drift of the detector, alpha_h f (length/K)
residual : dfdT - dfdT_mount, the thermal defocus per kelvin
"""


def athermal_achromat(glass_a, glass_b, focal_length=100.0, mount_cte=MOUNTS["aluminium"],
                      temperature=REFERENCE_TEMPERATURE, pressure=REFERENCE_PRESSURE):
    """Thin achromat of two glasses and its thermal defocus in a mount.

    Parameters
    ----------
    glass_a, glass_b : glasses.Glass
    focal_length : number, optional
    mount_cte : number, optional
        CTE of the mount between lens and detector.
    temperature, pressure : number, optional

    Returns
    -------
    AthermalAchromat
    """

    phi = 1.0/focal_length
    V = np.array([glass_a.V_d, glass_b.V_d])
    x = np.array([thermal_glass_constant(g, "d", temperature, pressure)
                  for g in (glass_a, glass_b)])
    p1 = phi*V[0]/(V[0] - V[1])
    p = np.array([p1, phi - p1])
    dfdT = focal_length*np.dot(x, p)/phi

    return AthermalAchromat(tuple(p), tuple(x), tuple(V), dfdT, mount_cte*focal_length,
                            dfdT - mount_cte*focal_length)
