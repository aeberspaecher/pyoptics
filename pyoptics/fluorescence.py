"""Fluorescence microscopy: dye spectra and filter sets, the photon budget of
a fluorophore (excitation, saturation, photobleaching), collection
efficiency, camera noise and widefield image formation.

Spectra and filters
-------------------
`dye_spectra()` gives model absorption and emission spectra: Gaussians in
wavenumber with a vibronic shoulder, mirror images of each other around
the Stokes shift. `bandpass()`, `longpass()` and `shortpass()` are model
interference filters with a peak transmission, a finite edge width and an
out-of-band blocking given as optical density. `overlap()` integrates
products of spectra.

Photon budget
-------------
A molecule with the absorption cross section sigma (`cross_section()`
from the molar extinction coefficient) in the intensity I is excited at the
rate sigma I/(h nu) (`excitation_rate()`). With the excited-state lifetime
tau it saturates at I_sat = h nu/(sigma tau) (`saturation_intensity()`),
and emits at most QY/tau photons per second (`emission_rate()`). Every
excitation bleaches the molecule with the small probability Phi_b, so a
molecule emits QY/Phi_b photons on average before it is destroyed
(`photons_before_bleaching()`). The objective collects the fraction
(1 - cos alpha)/2 of the isotropic emission (`collection_efficiency()`).

Detection
---------
`snr()` is the signal-to-noise ratio of a pixel with shot noise of the
signal and background, dark counts, read noise and the excess noise of an
electron-multiplying gain.

Imaging
-------
Fluorescence is incoherent: the image is the object convolved with the
intensity PSF at the emission wavelength (`widefield_psf()`,
`widefield_image()`), and out-of-focus planes add blurred light.

Units: wavelengths in nm for spectra, lengths in µm for imaging,
intensities in W/cm**2, cross sections in cm**2, times in s.

References
----------
J. R. Lakowicz, "Principles of Fluorescence Spectroscopy", 3rd ed.,
Springer (2006), chapters 1 and 2.

J. B. Pawley (ed.), "Handbook of Biological Confocal Microscopy", 3rd ed.,
Springer (2006), chapters 2, 12 and 16.

J. W. Lichtman and J.-A. Conchello, "Fluorescence microscopy", Nat.
Methods 2, 910 (2005).

J. Mertz, "Introduction to Optical Microscopy", 2nd ed., Cambridge
University Press (2019), chapter 13.
"""

import numpy as np
from . import fft as _fft
from .utils import trapezoid as _trapezoid

__all__ = ["H", "C", "dye_spectra", "bandpass", "longpass", "shortpass", "overlap", "photon_energy",
           "cross_section", "excitation_rate", "saturation_intensity", "emission_rate",
           "photons_before_bleaching", "collection_efficiency", "snr", "widefield_psf", "widefield_image"]

H = 6.62607015e-34
"""Planck constant (J s)."""

C = 299792458.0
"""Speed of light (m/s)."""


def dye_spectra(wavelength, absorption_peak, emission_peak, width=1100.0, shoulder=0.35, vibronic=1300.0):
    """Model absorption and emission spectra of a dye.

    Each spectrum is a Gaussian in wavenumber at the peak plus a weaker
    vibronic band, shifted by `vibronic` (1/cm) to higher energy for the
    absorption and to lower energy for the emission (mirror image rule).

    Parameters
    ----------
    wavelength : array
        Wavelengths (nm).
    absorption_peak, emission_peak : numbers
        Peak wavelengths (nm).
    width : number, optional
        Standard deviation of each band in wavenumber (1/cm).
    shoulder : number, optional
        Relative height of the vibronic band.
    vibronic : number, optional
        Vibrational spacing (1/cm).

    Returns
    -------
    absorption, emission : arrays
        Normalized to a maximum of 1 (absorption) and to unit area per nm
        (emission, a probability density over wavelength).
    """

    nu = 1e7/np.asarray(wavelength, dtype=float)

    def band(nu0, sign):
        return np.exp(-(nu - nu0)**2/(2*width**2)) + shoulder*np.exp(-(nu - nu0 - sign*vibronic)**2/(2*width**2))

    absorption = band(1e7/absorption_peak, +1)
    emission = band(1e7/emission_peak, -1)*nu**2           # density per wavenumber -> per wavelength
    absorption = absorption/absorption.max()
    emission = emission/_trapezoid(emission, wavelength)
    return absorption, emission


def _edge(x):
    return 0.5*(1 + np.tanh(x))


def bandpass(wavelength, center, width, transmission=0.95, od=6.0, edge=2.0):
    """Model bandpass filter: transmission between center -/+ width/2 with
    edges of the 10 to 90 % width ~ edge (nm), blocking 10**-od outside."""

    wl = np.asarray(wavelength, dtype=float)
    s = edge/2.2
    T = transmission*_edge((wl - center + width/2)/s)*_edge((center + width/2 - wl)/s)
    return np.maximum(T, 10.0**-od)


def longpass(wavelength, cut_on, transmission=0.95, od=6.0, edge=2.0):
    """Model longpass filter (or dichroic mirror in transmission) with the
    50 % point at cut_on."""

    wl = np.asarray(wavelength, dtype=float)
    return np.maximum(transmission*_edge((wl - cut_on)/(edge/2.2)), 10.0**-od)


def shortpass(wavelength, cut_off, transmission=0.95, od=6.0, edge=2.0):
    """Model shortpass filter with the 50 % point at cut_off."""

    wl = np.asarray(wavelength, dtype=float)
    return np.maximum(transmission*_edge((cut_off - wl)/(edge/2.2)), 10.0**-od)


def overlap(wavelength, *spectra):
    """Integral of the product of the spectra over the wavelength."""

    p = np.ones_like(np.asarray(wavelength, dtype=float))
    for s in spectra:
        p = p*s
    return float(_trapezoid(p, wavelength))


def photon_energy(wavelength_nm):
    """h c/lambda (J)."""

    return H*C/(np.asarray(wavelength_nm, dtype=float)*1e-9)


def cross_section(extinction):
    """Absorption cross section (cm**2) from the molar extinction coefficient
    (1/(M cm)): sigma = ln(10) epsilon/N_A x 1000 cm**3/L = 3.82e-21 epsilon."""

    return np.log(10)*1000*np.asarray(extinction, dtype=float)/6.02214076e23


def excitation_rate(intensity, sigma, wavelength_nm):
    """Excitation rate sigma I/(h nu) (1/s) for the intensity I (W/cm**2)."""

    return sigma*np.asarray(intensity, dtype=float)/photon_energy(wavelength_nm)


def saturation_intensity(sigma, lifetime, wavelength_nm):
    """Intensity h nu/(sigma tau) (W/cm**2) at which the excitation rate equals
    the decay rate 1/tau."""

    return photon_energy(wavelength_nm)/(sigma*lifetime)


def emission_rate(intensity, sigma, lifetime, quantum_yield, wavelength_nm):
    """Photon emission rate of one molecule (1/s), a two-level system,
    QY k/(1 + k tau) with the excitation rate k: linear in I below, and
    QY/tau above the saturation intensity."""

    k = excitation_rate(intensity, sigma, wavelength_nm)
    return quantum_yield*k/(1 + k*lifetime)


def photons_before_bleaching(quantum_yield, bleaching_yield):
    """Mean number QY/Phi_b of photons emitted before photobleaching."""

    return quantum_yield/bleaching_yield


def collection_efficiency(NA, n=1.0):
    """Fraction (1 - cos alpha)/2 of isotropic emission inside the cone of
    the objective, sin alpha = NA/n."""

    return 0.5*(1 - np.sqrt(1 - (np.asarray(NA, dtype=float)/n)**2))


def snr(signal, background=0.0, dark=0.0, read_noise=0.0, excess=1.0):
    """Signal-to-noise ratio of a pixel: S/sqrt(F**2 (S + B + D) + sigma_r**2),
    with the detected photoelectrons S (signal) and B (background), dark
    electrons D, read noise sigma_r (rms electrons, referred to the input)
    and the excess noise factor F (sqrt(2) for an EMCCD at high gain)."""

    signal = np.asarray(signal, dtype=float)
    return signal/np.sqrt(excess**2*(signal + background + dark) + read_noise**2)


def widefield_psf(x, y, wavelength, NA, n=1.0, defocus=0.0):
    """Intensity PSF of a widefield fluorescence microscope (scalar), on the
    grid x, y (µm), normalized to unit sum, for the emission wavelength
    (µm) and an optional defocus (µm, in the medium n)."""

    from .microscopy import pupil
    P = pupil(x, y, wavelength, NA, n=n, defocus=defocus)
    h = np.fft.fftshift(_fft.ifft2(np.fft.ifftshift(P)))
    I = np.abs(h)**2
    return I/I.sum()


def widefield_image(objects, x, y, wavelength, NA, n=1.0, defoci=(0.0,)):
    """Widefield fluorescence image of fluorophore densities in several planes.

    Parameters
    ----------
    objects : array or sequence of arrays
        Fluorophore density per plane (Ny, Nx).
    x, y : 1d arrays
    wavelength, NA, n : numbers
    defoci : sequence of numbers, optional
        Distance of each plane from the focal plane (µm), one per plane
        or one for all.

    Returns
    -------
    image : array
        Sum over the planes of the density convolved (circularly) with the
        PSF at that defocus, with the same total signal as the objects.
    """

    objects = [objects] if np.ndim(objects) == 2 else list(objects)
    defoci = np.atleast_1d(np.asarray(defoci, dtype=float))
    if defoci.size == 1:
        defoci = np.repeat(defoci, len(objects))
    if len(defoci) != len(objects):
        raise ValueError("Give one defocus per plane (or one for all).")
    image = np.zeros(np.shape(objects[0]))
    for obj, dz in zip(objects, defoci):
        psf = widefield_psf(x, y, wavelength, NA, n=n, defocus=dz)
        otf = _fft.fft2(np.fft.ifftshift(psf))
        image += np.real(_fft.ifft2(_fft.fft2(obj)*otf))
    return np.clip(image, 0, None)
