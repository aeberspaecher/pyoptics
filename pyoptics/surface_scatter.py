"""Scatter from surface roughness: from the power spectral density (PSD) of
a polished surface to its BSDF and total integrated scatter (TIS).

A rough surface is a superposition of sinusoidal gratings, one for every
spatial frequency f = (f_x, f_y) of its height. Each grating diffracts a
little light into the direction given by the grating equation in
direction cosines,

    beta_s = beta_i + wavelength f,

so the angular distribution of the scatter is a map of the surface's
PSD. For a smooth surface (rms height sigma much smaller than the
wavelength) the first order perturbation theory of Rayleigh and Rice
makes this exact (`rayleigh_rice_bsdf()`):

    BSDF = (16 pi^2/wavelength^4) cos(theta_i) cos(theta_s) Q PSD(f),

with Q the reflectance (a polarization factor in the full theory, close
to the reflectance for small angles). The scattered fraction, the TIS,
is the integral over the hemisphere (`tis_from_psd()`) and reduces to
the Davies-Bennett formula TIS = R (4 pi sigma cos(theta_i)/wavelength)^2
for the part of the roughness whose frequencies propagate (below
1/wavelength).

Polished surfaces are often described by the K-correlation or ABC model
of the PSD (`k_correlation_psd()`), A/(1 + (B f)^2)^((C+1)/2): flat
below the corner frequency 1/B, a power law f^-(C+1) above it. Its
Rayleigh-Rice BSDF has the shape of Harvey's ABg model,
A'/(B' + abs(beta - beta_0)^g) with g = C + 1, which stray light codes use
(`abg_from_k_correlation()` returns a `bsdf.ABg`).

`kirchhoff_scatter()` computes the scatter of a sampled height map
without the smooth surface approximation: the reflected field is
exp(i 4 pi h/wavelength) (normal incidence, a thin phase screen), its
Fourier transform the angular spectrum. For small roughness it agrees
with Rayleigh-Rice; for rough surfaces it shows the decay of the
specular beam, exp(-(4 pi sigma/wavelength)^2), and the broadening of the
lobe that first order theory misses.

Conventions: lengths in one unit (micrometres in the notebook), the PSD
two-sided and two-dimensional, normalized so that its integral over the
frequency plane is the variance of the height (as in `polishing`).

References
----------
J. C. Stover, "Optical Scattering: Measurement and Analysis", 3rd ed., SPIE
Press (2012).

E. L. Church, H. A. Jenkinson and J. M. Zavada, "Relationship between
surface scattering and microtopographic features", Opt. Eng. 18, 125-136
(1979).

J. M. Elson and J. M. Bennett, "Relation between the angular dependence of
scattering and the statistical properties of optical surfaces", J. Opt.
Soc. Am. 69, 31-47 (1979).

H. E. Bennett and J. O. Porteus, "Relation between surface roughness and
specular reflectance at normal incidence", J. Opt. Soc. Am. 51, 123-129
(1961).

J. E. Harvey, S. Schröder, N. Choi and A. Duparré, "Total integrated
scatter from surfaces with arbitrary roughness, correlation widths, and
incident angles", Opt. Eng. 51, 013402 (2012).
"""

import numpy as np

from .bsdf import ABg
from . import fft as _fft

__all__ = ["k_correlation_psd", "k_correlation_rms", "scatter_frequency", "rayleigh_rice_bsdf",
           "tis_from_psd", "abg_from_k_correlation", "kirchhoff_scatter", "radial_average"]


def k_correlation_psd(f, A, B, C):
    """K-correlation (ABC) PSD A/(1 + (B f)^2)^((C + 1)/2).

    Parameters
    ----------
    f : array
        Radial spatial frequency.
    A : number
        Level of the flat part (length^4).
    B : number
        Correlation length (1/B is the corner frequency).
    C : number
        Slope parameter; the PSD falls as f^-(C+1) above the corner (C > 1
        for a finite variance).

    Returns
    -------
    psd : array
    """

    return A/(1 + (B*np.asarray(f, float))**2)**((C + 1)/2)


def k_correlation_rms(A, B, C, f_min=0.0, f_max=np.inf):
    """RMS height of the K-correlation PSD in the band f_min..f_max."""

    def cum(f):
        if np.isinf(f):
            return 0.0
        return -(1 + (B*f)**2)**((1 - C)/2)

    var = 2*np.pi*A/(B**2*(C - 1))*(cum(f_max) - cum(f_min))
    return np.sqrt(var)


def scatter_frequency(wavelength, theta_i, theta_s, phi_s=0.0):
    """Spatial frequency (f_x, f_y) that scatters from theta_i (in the x-z
    plane) into the direction (theta_s, phi_s) (radians); the grating
    equation in direction cosines."""

    fx = (np.sin(theta_s)*np.cos(phi_s) - np.sin(theta_i))/wavelength
    fy = np.sin(theta_s)*np.sin(phi_s)/wavelength
    return fx, fy


def rayleigh_rice_bsdf(psd, wavelength, theta_i, theta_s, phi_s=0.0, reflectance=1.0):
    """BSDF (1/sr) of a smooth surface by first order (Rayleigh-Rice)
    perturbation theory.

    Parameters
    ----------
    psd : callable
        Isotropic 2D PSD of the radial frequency.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    theta_i : number
        Angle of incidence (radians).
    theta_s, phi_s : arrays
        Scatter direction: polar angle and azimuth against the plane of
        incidence (phi_s = 0 is forward in the plane of incidence).
    reflectance : number, optional
        Q, approximated by the reflectance of the surface.

    Returns
    -------
    bsdf : array
    """

    fx, fy = scatter_frequency(wavelength, theta_i, theta_s, phi_s)
    return (16*np.pi**2/wavelength**4*np.cos(theta_i)*np.cos(theta_s)*reflectance
            *psd(np.hypot(fx, fy)))


def tis_from_psd(psd, wavelength, theta_i=0.0, reflectance=1.0, beta_min=0.0, n_r=400, n_phi=180):
    """Total integrated scatter of the Rayleigh-Rice BSDF over the
    hemisphere (or outside the cone abs(beta - beta_0) > beta_min).

    Parameters
    ----------
    psd : callable
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    theta_i : number, optional
        Angle of incidence (radians).
    reflectance : number, optional
    beta_min : number, optional
        Leave out the scatter within this distance of the specular
        direction (the acceptance of the specular detector).
    n_r, n_phi : int, optional
        Quadrature points in abs(beta - beta_0) and its azimuth.

    Returns
    -------
    tis : number
    """

    b0 = np.sin(theta_i)
    # polar grid around the specular direction, d^2 beta = rho drho dphi
    rho = np.geomspace(max(beta_min, 1e-6), 1 + b0, n_r)
    phi = (np.arange(n_phi) + 0.5)*2*np.pi/n_phi
    R, PHI = np.meshgrid(rho, phi, indexing="ij")
    bx, by = b0 + R*np.cos(PHI), R*np.sin(PHI)
    s2 = bx**2 + by**2
    inside = s2 < 1
    cos_s = np.sqrt(np.clip(1 - s2, 0, None))
    f = R/wavelength
    val = np.where(inside, 16*np.pi**2/wavelength**4*np.cos(theta_i)*cos_s*reflectance*psd(f), 0.0)
    # integrand times d^2 beta; trapezoids in rho, midpoints in phi
    g = np.sum(val, axis=1)*(2*np.pi/n_phi)*rho
    return float(np.sum(0.5*(g[1:] + g[:-1])*np.diff(rho)))


def abg_from_k_correlation(A, B, C, wavelength, reflectance=1.0):
    """Harvey's ABg model that matches the small angle Rayleigh-Rice BSDF
    of a K-correlation PSD at both ends: the flat top near the specular
    direction and the power law fall-off with g = C + 1.

    Returns
    -------
    bsdf.ABg
    """

    g = C + 1
    Bp = (wavelength/B)**g
    Ap = 16*np.pi**2/wavelength**4*reflectance*A*Bp
    return ABg(Ap, Bp, g)


def kirchhoff_scatter(Z, dx, wavelength, reflectance=1.0):
    """BSDF of a sampled height map at normal incidence in the thin phase
    screen (Kirchhoff) approximation.

    Parameters
    ----------
    Z : 2d array
        Heights on a square grid (periodic over the window).
    dx : number
        Grid spacing; dx <= wavelength/2 to cover all propagating
        directions.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    reflectance : number, optional

    Returns
    -------
    fx, fy : 1d arrays
        Spatial frequencies (fftshifted); the direction cosines are
        wavelength times these.
    bsdf : 2d array
        BSDF (1/sr) of every frequency cell, zero for evanescent cells.
        The specular cell holds the specular power divided by the cell
        area, so it is better read from `specular`.
    specular : number
        Fraction of the reflected power in the specular direction.
    """

    Z = np.asarray(Z, float)
    ny, nx = Z.shape
    U = np.fft.fftshift(_fft.fft2(np.exp(4j*np.pi*Z/wavelength)))/(nx*ny)
    P = reflectance*np.abs(U)**2
    fx = np.fft.fftshift(np.fft.fftfreq(nx, dx))
    fy = np.fft.fftshift(np.fft.fftfreq(ny, dx))
    FX, FY = np.meshgrid(fx, fy)
    df2 = (fx[1] - fx[0])*(fy[1] - fy[0])
    beta2 = (wavelength**2)*(FX**2 + FY**2)
    # power per cell -> per d^2 beta; the obliquity of the phase screen is
    # ignored (cos theta_s ~ 1 for the small angles where it is valid)
    bsdf = np.where(beta2 < 1, P/(wavelength**2*df2), 0.0)
    specular = P[ny//2, nx//2]
    return fx, fy, bsdf, specular


def radial_average(fx, fy, values, edges):
    """Average of a 2D map over rings of the radial frequency.

    Parameters
    ----------
    fx, fy : 1d arrays
    values : 2d array
    edges : 1d array
        Ring edges in radial frequency.

    Returns
    -------
    centres, means : arrays
        Empty rings give nan.
    """

    FX, FY = np.meshgrid(fx, fy)
    r = np.hypot(FX, FY).ravel()
    idx = np.digitize(r, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    s = np.bincount(idx[ok], values.ravel()[ok], minlength=len(edges) - 1)
    n = np.bincount(idx[ok], minlength=len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5*(edges[1:] + edges[:-1]), s/n
