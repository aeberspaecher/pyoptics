"""Optical constants: Lorentz and Drude oscillators, causality and the
Kramers-Kronig relations.

The refractive index n + ik of a material is the square root of its
relative permittivity eps = eps_1 + i eps_2 = 1 + chi. With the time
dependence exp(-i omega t) of pyoptics, absorption means eps_2 > 0 and
k > 0.

Models
------
- **Lorentz oscillator** (a bound electron on a spring with damping)::

      chi(E) = S E0**2/(E0**2 - E**2 - i gamma E)

  with the resonance energy E0, the damping gamma (the FWHM of the
  absorption line) and the static strength S = chi(0)
  (`lorentz_oscillator()`). Far from the resonance the damping does not
  matter: a sum of undamped oscillators is the Sellmeier formula of
  optical glass, n**2 = 1 + sum B_i l**2/(l**2 - C_i), with the resonance
  wavelengths sqrt(C_i) (`sellmeier_resonances()`).
- **Drude model** (free electrons, E0 = 0)::

      chi(E) = -E_p**2/(E**2 + i gamma E)

  with the plasma energy E_p = hbar sqrt(N e**2/(eps_0 m)): below E_p a
  metal has eps_1 < 0 and reflects (`drude()`, `plasma_energy()`).
- **Lorentz-Drude** fits of real metals: one Drude term plus a few Lorentz
  terms for the interband transitions, with the parameters of Rakic et al.
  (1998) for silver, gold, copper and aluminium (`METALS`,
  `metal_permittivity()`). The interband edge of gold near 2.4 eV, which
  absorbs blue light, is what makes gold yellow.
- **Single effective oscillator** of Wemple and DiDomenico: for a
  transparent material 1/(n**2 - 1) is linear in E**2, which gives the
  mean UV resonance E0 and the dispersion energy E_d
  (`single_oscillator_fit()`); `fit_drude()` fits a Drude term to an
  infrared permittivity.

Causality and the Kramers-Kronig relations
------------------------------------------
The polarization cannot precede the field: the response function chi(t)
vanishes for t < 0 (`lorentz_response()`). Its Fourier transform chi(E)
is then analytic in the upper half plane, and its real and imaginary
parts are Hilbert transforms of each other::

    eps_1(E) - 1 = (2/pi) P int_0^inf E' eps_2(E')/(E'**2 - E**2) dE'
    eps_2(E)     = -(2E/pi) P int_0^inf (eps_1(E') - 1)/(E'**2 - E**2) dE'

(`kramers_kronig_real()`, `kramers_kronig_imag()`; the principal value is
taken with the singularity subtracted). The absorption spectrum alone
determines the dispersion, and vice versa. At high energy every material
behaves like a free electron gas, eps -> 1 - E_p**2/E**2, which gives the
f-sum rule (2/pi) int_0^inf E eps_2 dE = E_p**2 with the plasma energy of
*all* electrons; the integral up to E counts the electrons that take part
up to that energy (`effective_electrons()`).

Conventions: photon energies in eV, wavelengths in micrometres
(E = 1.23984/lambda, `photon_energy()`), times in femtoseconds.

References
----------
A. D. Rakic, A. B. Djurisic, J. M. Elazar and M. L. Majewski, "Optical
properties of metallic films for vertical-cavity optoelectronic devices",
Appl. Opt. 37, 5271-5283 (1998).

F. Wooten, "Optical Properties of Solids", Academic Press (1972),
chapters 3 and 6.

M. Fox, "Optical Properties of Solids", 2nd ed., Oxford University Press
(2010), chapters 2 and 7.

S. H. Wemple and M. DiDomenico, "Behavior of the electronic dielectric
constant in covalent and ionic materials", Phys. Rev. B 3, 1338-1351
(1971).

V. Lucarini, J. J. Saarinen, K.-E. Peiponen and E. M. Vartiainen,
"Kramers-Kronig Relations in Optical Materials Research", Springer (2005).
"""

import numpy as np
from .utils import trapezoid as _trapezoid

__all__ = ["HC_EV_UM", "HBAR_EV_FS", "METALS", "photon_energy", "lorentz_oscillator", "drude",
           "lorentz_drude", "metal_permittivity", "plasma_energy", "electron_density", "sellmeier_resonances",
           "permittivity_to_index", "normal_reflectance", "lorentz_response", "kramers_kronig_real",
           "kramers_kronig_imag", "effective_electrons", "single_oscillator_fit", "fit_drude"]

HC_EV_UM = 1.2398419843320026  # h c in eV um
HBAR_EV_FS = 0.6582119569   # hbar in eV fs
_EPS0_M_E2 = 8.8541878128e-12*9.1093837015e-31/1.602176634e-19**2   # eps_0 m/e**2 (SI)

# Lorentz-Drude parameters of Rakic et al. (1998), table 1 (energies in eV):
# plasma energy E_p, strengths f_j, dampings gamma_j and resonances E_j;
# the first term (E_0 = 0) is the Drude term of the free electrons.
METALS = {
    "Ag": dict(E_p=9.01, f=(0.845, 0.065, 0.124, 0.011, 0.840, 5.646),
               gamma=(0.048, 3.886, 0.452, 0.065, 0.916, 2.419),
               E0=(0.0, 0.816, 4.481, 8.185, 9.083, 20.29)),
    "Au": dict(E_p=9.03, f=(0.760, 0.024, 0.010, 0.071, 0.601, 4.384),
               gamma=(0.053, 0.241, 0.345, 0.870, 2.494, 2.214),
               E0=(0.0, 0.415, 0.830, 2.969, 4.304, 13.32)),
    "Cu": dict(E_p=10.83, f=(0.575, 0.061, 0.104, 0.723, 0.638),
               gamma=(0.030, 0.378, 1.056, 3.213, 4.305),
               E0=(0.0, 0.291, 2.957, 5.300, 11.18)),
    "Al": dict(E_p=14.98, f=(0.523, 0.227, 0.050, 0.166, 0.030),
               gamma=(0.047, 0.333, 0.312, 1.351, 3.382),
               E0=(0.0, 0.162, 1.544, 1.808, 3.473)),
}


def photon_energy(wavelength):
    """Photon energy (eV) of a vacuum wavelength (um), and vice versa.

    Parameters
    ----------
    wavelength : number or array
        Vacuum wavelength in um (or energy in eV).

    Returns
    -------
    number or array
        1.23984/wavelength.
    """

    return HC_EV_UM/np.asarray(wavelength, dtype=float)


def lorentz_oscillator(E, E0, gamma, strength):
    """Susceptibility of a damped Lorentz oscillator,
    chi = S E0**2/(E0**2 - E**2 - i gamma E).

    Parameters
    ----------
    E : number or array
        Photon energy (eV).
    E0 : number
        Resonance energy (eV).
    gamma : number
        Damping (eV), the FWHM of the absorption line for gamma << E0.
    strength : number
        Static susceptibility S = chi(0).

    Returns
    -------
    complex array
    """

    E = np.asarray(E, dtype=float)
    return strength*E0**2/(E0**2 - E**2 - 1j*gamma*E)


def drude(E, E_p, gamma):
    """Susceptibility of a free electron gas, chi = -E_p**2/(E**2 + i gamma E).

    Parameters
    ----------
    E : number or array
        Photon energy (eV), > 0.
    E_p : number
        Plasma energy (eV).
    gamma : number
        Damping (eV), hbar over the collision time.

    Returns
    -------
    complex array
    """

    E = np.asarray(E, dtype=float)
    return -E_p**2/(E**2 + 1j*gamma*E)


def lorentz_drude(E, E_p, f, gamma, E0):
    """Lorentz-Drude permittivity in the form of Rakic et al. (1998),
    eps = 1 - f_0 E_p**2/(E**2 + i gamma_0 E)
    + sum_j f_j E_p**2/(E_j**2 - E**2 - i gamma_j E).

    Parameters
    ----------
    E : number or array
        Photon energy (eV), > 0.
    E_p : number
        Plasma energy (eV).
    f, gamma, E0 : sequences
        Strengths, dampings (eV) and resonance energies (eV); the first
        term is the Drude term (its E0 is ignored).

    Returns
    -------
    complex array
    """

    E = np.asarray(E, dtype=float)
    eps = 1 + f[0]*drude(E, E_p, gamma[0])
    for fj, gj, Ej in zip(f[1:], gamma[1:], E0[1:]):
        eps = eps + fj*E_p**2/(Ej**2 - E**2 - 1j*gj*E)
    return eps


def metal_permittivity(metal, wavelength, drude_only=False):
    """Permittivity of Ag, Au, Cu or Al from the Lorentz-Drude fits of
    Rakic et al. (1998), valid from about 0.2 to 5 um (Ag, Au from 0.25 um).

    Parameters
    ----------
    metal : {"Ag", "Au", "Cu", "Al"}
    wavelength : number or array
        Vacuum wavelength (um).
    drude_only : bool, optional
        Only the free electron term (no interband transitions).

    Returns
    -------
    complex array
    """

    p = METALS[metal]
    E = photon_energy(wavelength)
    if drude_only:
        return 1 + p["f"][0]*drude(E, p["E_p"], p["gamma"][0])
    return lorentz_drude(E, p["E_p"], p["f"], p["gamma"], p["E0"])


def plasma_energy(electron_density):
    """Plasma energy hbar omega_p = hbar sqrt(N e**2/(eps_0 m)) of a free
    electron gas.

    Parameters
    ----------
    electron_density : number or array
        Electrons per m**3.

    Returns
    -------
    number or array
        Plasma energy (eV).
    """

    omega = np.sqrt(np.asarray(electron_density, dtype=float)/_EPS0_M_E2)
    return omega*HBAR_EV_FS*1e-15


def electron_density(plasma_energy):
    """Electron density N = eps_0 m (E_p/hbar)**2/e**2 of a plasma energy,
    the inverse of `plasma_energy()`.

    Parameters
    ----------
    plasma_energy : number or array
        Plasma energy (eV).

    Returns
    -------
    number or array
        Electrons per m**3.
    """

    omega = np.asarray(plasma_energy, dtype=float)/(HBAR_EV_FS*1e-15)
    return omega**2*_EPS0_M_E2


def sellmeier_resonances(B, C):
    """Read the Sellmeier formula n**2 = 1 + sum B_i l**2/(l**2 - C_i) as a
    sum of undamped Lorentz oscillators.

    Parameters
    ----------
    B : sequence
        Strengths (each the static susceptibility of its oscillator).
    C : sequence
        Squared resonance wavelengths (um**2).

    Returns
    -------
    wavelengths, energies : arrays
        Resonance wavelengths (um) and photon energies (eV) of the terms.
    """

    lam0 = np.sqrt(np.asarray(C, dtype=float))
    return lam0, photon_energy(lam0)


def permittivity_to_index(eps):
    """Complex refractive index n + ik = sqrt(eps) with k >= 0.

    Parameters
    ----------
    eps : complex number or array

    Returns
    -------
    complex array
    """

    n = np.sqrt(np.asarray(eps, dtype=complex))
    return np.where(n.imag < 0, -n, n)


def normal_reflectance(index, n_ambient=1.0):
    """Reflectance at normal incidence, abs((n - n0)/(n + n0))**2.

    Parameters
    ----------
    index : complex number or array
        Complex refractive index of the medium.
    n_ambient : number, optional

    Returns
    -------
    array
    """

    index = np.asarray(index, dtype=complex)
    return np.abs((index - n_ambient)/(index + n_ambient))**2


def lorentz_response(t, E0, gamma, strength):
    """Response function chi(t) of a Lorentz oscillator (per fs): the
    polarization after a delta pulse of the field, zero before it,
    chi(t) = S w0**2/w1 exp(-g t/2) sin(w1 t) for t > 0 with
    w1 = sqrt(w0**2 - g**2/4) (angular frequencies in rad/fs).

    Its Fourier transform int chi(t) exp(i w t) dt is `lorentz_oscillator()`.

    Parameters
    ----------
    t : number or array
        Time (fs).
    E0, gamma, strength : numbers
        As in `lorentz_oscillator()` (eV), gamma < 2 E0.

    Returns
    -------
    array
    """

    t = np.asarray(t, dtype=float)
    w0, g = E0/HBAR_EV_FS, gamma/HBAR_EV_FS
    w1 = np.sqrt(w0**2 - g**2/4)
    with np.errstate(over="ignore", invalid="ignore"):
        r = strength*w0**2/w1*np.exp(-g*t/2)*np.sin(w1*t)
    return np.where(t > 0, r, 0.0)


def _pv_integral(E, g):
    """P int_0^{E[-1]} g(E')/(E'**2 - E_i**2) dE' at every E_i, with g held
    at g(E[0]) below the first sample. The singularity is subtracted: the
    remainder (g(E') - g(E_i))/(E'**2 - E_i**2) is smooth and integrated by
    the trapezoidal rule, P int_0^b dE'/(E'**2 - E_i**2) =
    ln(abs((b - E_i)/(b + E_i)))/(2 E_i) analytically."""

    E = np.asarray(E, dtype=float)
    a, b = E[0], E[-1]
    dg = np.gradient(g, E)
    out = np.empty(len(E), dtype=np.result_type(g, float))
    for i, Ei in enumerate(E):
        with np.errstate(divide="ignore", invalid="ignore"):
            f = (g - g[i])/(E**2 - Ei**2)
            below = (g[0] - g[i])*np.log(abs((Ei - a)/(Ei + a)))/(2*Ei) if i > 0 else 0.0
        f[i] = dg[i]/(2*Ei)
        full = np.log(abs((b - Ei)/(b + Ei)))/(2*Ei) if Ei != b else np.log(0.5*abs(E[-1] - E[-2])/(2*b))/(2*b)
        out[i] = _trapezoid(f, E) + below + g[i]*full
    return out


def kramers_kronig_real(E, eps2, eps_inf=1.0):
    """Real part of the permittivity from its imaginary part by the
    Kramers-Kronig relation ::

        eps_1(E) = eps_inf + (2/pi) P int E' eps_2(E')/(E'^2 - E^2) dE'

    The integral runs over the sampled range only; absorption outside it
    shows up as a missing slowly varying background (put it into eps_inf).

    Parameters
    ----------
    E : array
        Photon energies (eV), increasing, > 0.
    eps2 : array
        Imaginary part of the permittivity at E.
    eps_inf : number, optional
        Constant added (1 for the vacuum).

    Returns
    -------
    array
    """

    E = np.asarray(E, dtype=float)
    eps2 = np.asarray(eps2, dtype=float)
    return eps_inf + 2/np.pi*_pv_integral(E, E*eps2)


def kramers_kronig_imag(E, eps1, eps_inf=1.0):
    """Imaginary part of the permittivity of an insulator from its real
    part by the Kramers-Kronig relation ::

        eps_2(E) = -(2E/pi) P int (eps_1(E') - eps_inf)/(E'^2 - E^2) dE'

    The integral runs over the sampled range only.

    Parameters
    ----------
    E : array
        Photon energies (eV), increasing, > 0.
    eps1 : array
        Real part of the permittivity at E.
    eps_inf : number, optional
        High energy limit of eps_1 (1 if the range covers all absorption).

    Returns
    -------
    array
    """

    E = np.asarray(E, dtype=float)
    eps1 = np.asarray(eps1, dtype=float)
    return -2*E/np.pi*_pv_integral(E, eps1 - eps_inf)


def effective_electrons(E, eps2):
    """Partial f-sum rule: the squared plasma energy of the electrons that
    absorb up to E, E_p,eff(E)**2 = (2/pi) int_0^E E' eps_2(E') dE'.

    Parameters
    ----------
    E : array
        Photon energies (eV), increasing.
    eps2 : array

    Returns
    -------
    array
        E_p,eff**2 (eV**2); plasma_energy() converts densities.
    """

    E = np.asarray(E, dtype=float)
    y = E*np.asarray(eps2, dtype=float)
    cum = np.concatenate([[0.0], np.cumsum(0.5*(y[1:] + y[:-1])*np.diff(E))])
    return 2/np.pi*cum


def single_oscillator_fit(wavelength, n):
    """Wemple-DiDomenico single effective oscillator,
    n**2 - 1 = E_d E0/(E0**2 - E**2), fitted to transparent data:
    1/(n**2 - 1) is linear in E**2.

    Parameters
    ----------
    wavelength : array
        Vacuum wavelengths (um).
    n : array
        Refractive index.

    Returns
    -------
    E0, E_d : numbers
        Oscillator energy and dispersion energy (eV).
    """

    E2 = photon_energy(wavelength)**2
    y = 1/(np.asarray(n, dtype=float)**2 - 1)
    slope, offset = np.polyfit(E2, y, 1)
    E0 = np.sqrt(-offset/slope)
    return E0, E0/offset


def fit_drude(E, eps):
    """Fit eps_inf - E_p**2/(E**2 + i gamma E) to a complex permittivity by
    linear least squares: (eps_inf - eps)(E**2 + i gamma E) = E_p**2 is
    linear in eps_inf, i gamma, i gamma eps_inf and E_p**2.

    Parameters
    ----------
    E : array
        Photon energies (eV).
    eps : complex array

    Returns
    -------
    eps_inf, E_p, gamma : numbers
    """

    E = np.asarray(E, dtype=float)
    eps = np.asarray(eps, dtype=complex)
    # eps_inf E**2 - eps E**2 + i g E eps_inf - i g E eps - E_p**2 = 0, unknowns
    # x = (eps_inf, g, g eps_inf, E_p**2); real and imaginary rows
    A = np.column_stack([E**2, -1j*E*eps, 1j*E, -np.ones_like(E)])
    b = eps*E**2
    M = np.vstack([A.real, A.imag])
    x = np.linalg.lstsq(M, np.concatenate([b.real, b.imag]), rcond=None)[0]
    eps_inf, g, _, Ep2 = x
    return eps_inf, np.sqrt(Ep2), g
