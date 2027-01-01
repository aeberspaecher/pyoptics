"""Measuring the roughness of polished surfaces: what each instrument sees.

The RMS roughness of a surface is not a property of the surface alone. It
is the square root of the integral of the power spectral density (PSD)
over a band of spatial frequencies,

    sigma**2 = integral over f_low < abs(f) < f_high of PSD(f) d^2f,

and every instrument has its own band: the longest period it sees is set
by its field of view (and by the form that is removed from the data), the
shortest by its lateral resolution, its sampling or its noise. A white
light interferometer with a 50x objective, an AFM with a 10 um scan and a
scatterometer at 633 nm look at bands that barely overlap, and for a
surface whose PSD falls as a power law they report different numbers that
are all correct (Duparré et al. 2002). This module provides the pieces to
model those bands and to combine the measurements into one PSD:

- `psd_band_rms()`: the RMS of an isotropic 2D PSD in a band.
- `psd_profile()`, `profile_psd()`: the 1D PSD of profiles (a stylus or
  one line of a map) from the isotropic 2D PSD, and estimated from data.
  A profile sees every frequency f_y across it, so its PSD at f_x
  collects the 2D PSD at all frequencies >= f_x.
- `gaussian_filter_transmission()`, `iso_filter()`: the Gaussian
  filters of ISO 16610-21 and -61 that separate roughness from waviness
  (lambda_c, the L-filter) and from noise (lambda_s, the S-filter); the
  low pass transmits 50 % at its cutoff wavelength.
- `csi_itf()`: the instrument transfer function of a coherence scanning
  interferometer for small heights, the incoherent OTF of its pupil
  averaged over the source spectrum (de Groot and Colonna de Lega), which
  goes to zero at 2 NA/wavelength.
- `measure_map()`: a map seen through a linear transfer function, then
  integrated and sampled by camera pixels and given white noise.
- `tip_dilation()`: the image of a scanning probe (AFM or stylus) as the
  grey scale dilation of the surface by the tip (Villarrubia), a sphere of
  the tip radius on a cone; `tip_limit_frequency()` says where a
  sinusoid of a given amplitude becomes sharper than the tip.
- `psd_from_bsdf()`, `rms_from_tis()`, `tis_band()`: the inverse of the
  Rayleigh-Rice formula of `surface_scatter`, from a measured BSDF to the
  PSD, and the RMS and the band of a TIS measurement (ISO 13696).
- `noise_floor_psd()`: the flat 2D PSD of white measurement noise.
- `combine_psds()`, `fit_k_correlation()`: one PSD from the overlapping
  bands of several instruments, and the K-correlation (ABC) model fitted
  to it.

Conventions as in `polishing` and `surface_scatter`: lengths in one unit
(micrometres in the notebook), the PSD two-sided and isotropic, normalized
so that its integral over the frequency plane is the variance of the
height; the 1D profile PSD is two-sided too (its integral over all f_x is
the variance). Maps are periodic over their window.

Notebook 514 (roughness metrology) compares the instruments on one
simulated surface.

References
----------
A. Duparré, J. Ferre-Borrull, S. Gliech, G. Notni, J. Steinert and J. M.
Bennett, "Surface characterization techniques for determining the
root-mean-square roughness and power spectral densities of optical
components", Appl. Opt. 41, 154-171 (2002).

P. de Groot and X. Colonna de Lega, "Interpreting interferometric height
measurements using the instrument transfer function", in: W. Osten (ed.),
Fringe 2005, Springer, 30-37 (2006).

J. S. Villarrubia, "Algorithms for scanned probe microscope image
simulation, surface reconstruction, and tip estimation", J. Res. Natl.
Inst. Stand. Technol. 102, 425-454 (1997).

E. L. Church and P. Z. Takacs, "Effects of the nonvanishing tip size in
mechanical profile measurements", Proc. SPIE 1332, 504-514 (1991).

ISO 16610-21:2011, Geometrical product specifications (GPS), Filtration,
Part 21: Linear profile filters: Gaussian filters.

ISO 13696:2022, Optics and photonics, Test method for total scattering by
optical components.
"""

import numpy as np

from . import fft as _fft

__all__ = ["psd_band_rms", "psd_profile", "random_profile", "profile_psd", "gaussian_filter_transmission",
           "iso_filter", "csi_itf", "measure_map", "tip_dilation", "tip_limit_frequency",
           "psd_from_bsdf", "rms_from_tis", "tis_band", "noise_floor_psd", "combine_psds",
           "fit_k_correlation"]

_ALPHA = np.sqrt(np.log(2)/np.pi)   # ISO 16610-21: 50 % transmission at the cutoff


def psd_band_rms(psd, f_low, f_high, n=4000):
    """RMS height of an isotropic 2D PSD in the band f_low <= f < f_high.

    Parameters
    ----------
    psd : callable
        psd(f) of the radial frequency.
    f_low, f_high : numbers
        Band limits (f_low > 0; f_high finite).
    n : int, optional
        Quadrature points, logarithmically spaced.

    Returns
    -------
    rms : number
    """

    f = np.geomspace(f_low, f_high, n)
    g = 2*np.pi*f*np.asarray(psd(f), dtype=float)
    return float(np.sqrt(np.sum(0.5*(g[1:] + g[:-1])*np.diff(f))))


def psd_profile(psd, fx, f_max=np.inf, n=2000):
    """1D (profile) PSD of a surface with an isotropic 2D PSD.

    A profile along x contains the 2D spectrum integrated over f_y,
    PSD_1(f_x) = integral of PSD(sqrt(f_x**2 + f_y**2)) d f_y.

    Parameters
    ----------
    psd : callable
        Isotropic 2D PSD of the radial frequency.
    fx : array
        Frequencies along the profile (> 0).
    f_max : number, optional
        Radial frequencies above this one are left out (the lateral
        resolution of the instrument that took the profile).
    n : int, optional
        Quadrature points.

    Returns
    -------
    psd_1 : array
        Two-sided 1D PSD (length**3).
    """

    fx = np.atleast_1d(np.asarray(fx, dtype=float))
    out = np.empty_like(fx)
    for i, a in enumerate(fx):
        top = 1e6*a if np.isinf(f_max) else np.sqrt(max(f_max**2 - a**2, 0.0))
        if top <= 0:
            out[i] = 0.0
            continue
        # f_y = a sinh(u): dense near f_y = 0 and logarithmic further out
        u = np.linspace(0.0, np.arcsinh(top/a), n)
        fy = a*np.sinh(u)
        g = np.asarray(psd(np.hypot(a, fy)), dtype=float)*a*np.cosh(u)
        out[i] = 2*np.sum(0.5*(g[1:] + g[:-1])*np.diff(u))
    return out


def random_profile(x, psd, n_profiles=1, seed=None):
    """Gaussian random profiles along x of a surface with an isotropic 2D
    PSD (independent of each other, periodic over the window).

    Parameters
    ----------
    x : 1d array
        Equidistant positions.
    psd : callable
        Isotropic 2D PSD of the radial frequency; it is converted with
        `psd_profile()`.
    n_profiles : int, optional
    seed : int or numpy Generator, optional

    Returns
    -------
    z : 2d array, shape (n_profiles, len(x))
        Zero mean profiles.
    """

    rng = np.random.default_rng(seed)
    n = len(x)
    dx = x[1] - x[0]
    f = np.fft.fftfreq(n, dx)
    p1 = np.zeros(n)
    p1[1:] = psd_profile(psd, np.abs(f[1:]))
    amp = np.sqrt(p1/(n*dx))
    c = (rng.standard_normal((n_profiles, n)) + 1j*rng.standard_normal((n_profiles, n)))/np.sqrt(2)
    # as in polishing.random_surface: the real part keeps half the variance
    z = np.real(_fft.ifft(c*amp, axis=-1))*n*np.sqrt(2)
    return z - z.mean(axis=1, keepdims=True)


def profile_psd(x, z, window=True):
    """1D PSD of profiles, averaged over the rows of a 2D array.

    Parameters
    ----------
    x : 1d array
        Equidistant positions.
    z : 1d or 2d array
        A profile, or one profile per row (the mean of each is removed).
    window : bool, optional
        Hann window (power loss compensated) against leakage.

    Returns
    -------
    f : array
        Positive frequencies up to Nyquist.
    psd_1 : array
        Two-sided 1D PSD (length**3), so that the sum of psd_1 df over
        positive and negative f is the variance.
    """

    z = np.atleast_2d(np.asarray(z, dtype=float))
    z = z - z.mean(axis=1, keepdims=True)
    n = z.shape[1]
    dx = x[1] - x[0]
    if window:
        w = np.hanning(n)
        z = z*w/np.sqrt(np.mean(w**2))
    P = np.mean(np.abs(_fft.fft(z, axis=-1))**2, axis=0)*dx/n
    f = np.fft.fftfreq(n, dx)
    keep = slice(1, n//2)
    return f[keep], P[keep]


def gaussian_filter_transmission(f, cutoff):
    """Transmission of the Gaussian low pass filter of ISO 16610-21 (and of
    its areal form, ISO 16610-61), exp(-pi (alpha cutoff f)**2) with
    alpha = sqrt(ln 2/pi): 50 % at the cutoff wavelength.

    The roughness band between an S-filter lambda_s and an L-filter
    lambda_c transmits ``g(f, lambda_s)*(1 - g(f, lambda_c))``.

    Parameters
    ----------
    f : array
        Spatial frequency.
    cutoff : number
        Cutoff wavelength (a period, in length units); 0 transmits all.

    Returns
    -------
    t : array
    """

    return np.exp(-np.pi*(_ALPHA*cutoff*np.asarray(f, dtype=float))**2)


def iso_filter(x, y, Z, lambda_s=0.0, lambda_c=None):
    """Roughness of a map: the Gaussian S-filter (cutoff lambda_s) and
    L-filter (lambda_c) applied in the Fourier domain (periodic window).

    Parameters
    ----------
    x, y : 1d arrays
        Equidistant grid.
    Z : 2d array
    lambda_s : number, optional
        Short cutoff wavelength (removes noise and the finest structure).
    lambda_c : number, optional
        Long cutoff wavelength (removes waviness); None keeps it.

    Returns
    -------
    Z_r : 2d array
        Zero mean.
    """

    Z = np.asarray(Z, dtype=float) - np.mean(Z)
    FX, FY = np.meshgrid(np.fft.fftfreq(len(x), x[1] - x[0]), np.fft.fftfreq(len(y), y[1] - y[0]))
    f = np.hypot(FX, FY)
    t = gaussian_filter_transmission(f, lambda_s)
    if lambda_c is not None:
        t = t*(1 - gaussian_filter_transmission(f, lambda_c))
    return np.real(_fft.ifft2(_fft.fft2(Z)*t))


def csi_itf(f, NA, wavelength, weights=None, dim=2):
    """Instrument transfer function of a coherence scanning (or any
    Köhler illuminated, phase measuring) microscope interferometer for
    small heights: the incoherent OTF of the pupil, averaged over the
    source spectrum.

    For heights much smaller than the wavelength the measured height map
    is linear in the surface, and with a filled illumination pupil its
    transfer function is the autocorrelation of the pupil, the incoherent
    OTF with the cutoff 2 NA/wavelength (de Groot and Colonna de Lega).

    Parameters
    ----------
    f : array
        Spatial frequency on the surface.
    NA : number
        Numerical aperture of the objective (and of the illumination).
    wavelength : number or array
        Wavelength(s) of the source, in the unit of the other lengths.
    weights : array, optional
        Spectral weights of the wavelengths (default: equal).
    dim : {2, 1}, optional
        2: circular pupil (a map); 1: a one-dimensional pupil, the
        triangle 1 - f/f_c (as in `csi.profile_scan()`).

    Returns
    -------
    itf : array
    """

    f = np.asarray(f, dtype=float)
    lam = np.atleast_1d(np.asarray(wavelength, dtype=float))
    w = np.ones_like(lam) if weights is None else np.asarray(weights, dtype=float)
    out = np.zeros(np.shape(f))
    for li, wi in zip(lam, w):
        nu = np.clip(np.abs(f)*li/(2*NA), 0.0, 1.0)
        if dim == 1:
            otf = 1 - nu
        else:
            otf = 2/np.pi*(np.arccos(nu) - nu*np.sqrt(1 - nu**2))
        out = out + wi*otf
    return out/np.sum(w)


def measure_map(x, y, Z, transfer=None, binning=1, noise_rms=0.0, seed=None):
    """A height map as an instrument records it: a linear transfer
    function, integration over camera pixels of binning x binning grid
    cells (with the aliasing of the coarser sampling), and white noise.

    Parameters
    ----------
    x, y : 1d arrays
        Equidistant grid of the true surface.
    Z : 2d array
        True heights, shape (len(y), len(x)).
    transfer : callable, optional
        transfer(f) of the radial frequency (e.g. a partial of
        `csi_itf()`).
    binning : int, optional
        Grid cells per pixel along each axis.
    noise_rms : number, optional
        RMS of the white noise added per pixel.
    seed : int or numpy Generator, optional

    Returns
    -------
    xm, ym : 1d arrays
        Pixel centres.
    Zm : 2d array
    """

    Z = np.asarray(Z, dtype=float)
    if transfer is not None:
        FX, FY = np.meshgrid(np.fft.fftfreq(len(x), x[1] - x[0]),
                             np.fft.fftfreq(len(y), y[1] - y[0]))
        Z = np.real(_fft.ifft2(_fft.fft2(Z)*transfer(np.hypot(FX, FY))))
    b = int(binning)
    ny, nx = (Z.shape[0]//b)*b, (Z.shape[1]//b)*b
    Zm = Z[:ny, :nx].reshape(ny//b, b, nx//b, b).mean(axis=(1, 3))
    xm = np.asarray(x[:nx], dtype=float).reshape(-1, b).mean(axis=1)
    ym = np.asarray(y[:ny], dtype=float).reshape(-1, b).mean(axis=1)
    if noise_rms:
        Zm = Zm + noise_rms*np.random.default_rng(seed).standard_normal(Zm.shape)
    return xm, ym, Zm


def _tip_height(r, tip_radius, half_angle):
    """Height of the tip surface above its apex at the distance r: a sphere
    that continues tangentially into a cone of the given half angle."""

    if half_angle is None:
        rs = tip_radius
    else:
        rs = tip_radius*np.cos(half_angle)
    sphere = tip_radius - np.sqrt(np.clip(tip_radius**2 - np.minimum(r, rs)**2, 0.0, None))
    if half_angle is None:
        return np.where(r <= tip_radius, sphere, np.inf)
    cone = sphere + (r - np.minimum(r, rs))/np.tan(half_angle)
    return cone


def tip_dilation(x, y, Z, tip_radius, half_angle=None):
    """Image of a scanning probe: the grey scale dilation of the surface by
    the tip (the envelope of the tip apex heights where the tip touches).

    image(r) = max over u of [Z(r + u) - t(u)], with t the height of the
    tip surface above its apex. The window is periodic.

    Parameters
    ----------
    x : 1d array
        Equidistant positions.
    y : 1d array or None
        Equidistant positions of a map, or None for a profile Z(x).
    Z : 1d or 2d array
    tip_radius : number
    half_angle : number, optional
        Half angle of the cone that continues the spherical apex
        (radians); None for a sphere alone.

    Returns
    -------
    image : array, like Z
    """

    Z = np.asarray(Z, dtype=float)
    dx = x[1] - x[0]
    depth = np.ptp(Z)   # the tip cannot touch deeper than the range of Z
    # radius beyond which the tip surface is higher than the range
    r = np.arange(0, 10*len(x))*dx
    t = _tip_height(r, tip_radius, half_angle)
    reach = r[t <= depth]
    m = int(np.floor(reach[-1]/dx)) if len(reach) else 0
    out = Z.copy()
    if y is None:
        for i in range(-m, m + 1):
            ti = _tip_height(abs(i)*dx, tip_radius, half_angle)
            if np.isfinite(ti) and ti <= depth:
                out = np.maximum(out, np.roll(Z, -i) - ti)
        return out
    dy = y[1] - y[0]
    my = int(np.floor(reach[-1]/dy)) if len(reach) else 0
    for j in range(-my, my + 1):
        Zj = np.roll(Z, -j, axis=0)
        for i in range(-m, m + 1):
            ti = _tip_height(np.hypot(i*dx, j*dy), tip_radius, half_angle)
            if np.isfinite(ti) and ti <= depth:
                out = np.maximum(out, np.roll(Zj, -i, axis=1) - ti)
    return out


def tip_limit_frequency(tip_radius, amplitude):
    """Spatial frequency above which a sinusoid of the given amplitude has
    valleys sharper than the tip, a (2 pi f)**2 = 1/R (Church and Takacs):
    beyond it the tip no longer reaches the bottom of the valleys.

    Parameters
    ----------
    tip_radius : number
    amplitude : number
        Amplitude of the sinusoid (half its peak to valley).

    Returns
    -------
    f : number
    """

    return 1/(2*np.pi*np.sqrt(tip_radius*amplitude))


def psd_from_bsdf(bsdf, wavelength, theta_s, theta_i=0.0, reflectance=1.0):
    """PSD from a BSDF measured in the plane of incidence, the inverse of
    the Rayleigh-Rice formula (`surface_scatter.rayleigh_rice_bsdf()`).

    Parameters
    ----------
    bsdf : array
        Measured BSDF (1/sr), background subtracted.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    theta_s : array
        Scatter angles in the plane of incidence (radians; the sign as
        sin(theta_s) - sin(theta_i) gives the frequency).
    theta_i : number, optional
        Angle of incidence.
    reflectance : number, optional
        Q, approximated by the reflectance.

    Returns
    -------
    f : array
        Spatial frequencies abs(sin(theta_s) - sin(theta_i))/wavelength.
    psd : array
    """

    theta_s = np.asarray(theta_s, dtype=float)
    f = np.abs(np.sin(theta_s) - np.sin(theta_i))/wavelength
    psd = np.asarray(bsdf, dtype=float)*wavelength**4/(16*np.pi**2*np.cos(theta_i)
                                                       *np.cos(theta_s)*reflectance)
    return f, psd


def rms_from_tis(tis, wavelength, reflectance=1.0, theta_i=0.0):
    """RMS roughness from a TIS measurement by the Davies-Bennett formula,
    sigma = wavelength/(4 pi cos(theta_i)) sqrt(TIS/R); it is the RMS in
    the band of `tis_band()`.

    Parameters
    ----------
    tis : number or array
        Scattered power relative to the incident power.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    reflectance : number, optional
    theta_i : number, optional

    Returns
    -------
    sigma : number or array
    """

    return wavelength/(4*np.pi*np.cos(theta_i))*np.sqrt(np.asarray(tis)/reflectance)


def tis_band(wavelength, theta_min=np.radians(2), theta_max=np.radians(85)):
    """Band of spatial frequencies collected by a TIS instrument at normal
    incidence between the polar angles theta_min and theta_max (ISO
    13696: 2 to 85 degrees).

    Returns
    -------
    f_low, f_high : numbers
    """

    return np.sin(theta_min)/wavelength, np.sin(theta_max)/wavelength


def noise_floor_psd(noise_rms, dx, dy=None):
    """Flat 2D PSD of white noise of the given RMS per sample on a grid
    with the spacings dx, dy: noise_rms**2 dx dy (spread evenly up to the
    Nyquist frequencies).

    Returns
    -------
    level : number
    """

    dy = dx if dy is None else dy
    return noise_rms**2*dx*dy


def combine_psds(f, segments):
    """One PSD from several measurements, each valid in its own band.

    Each segment is interpolated (linearly in log-log) onto f inside its
    band; where several overlap, their geometric mean is taken.

    Parameters
    ----------
    f : 1d array
        Common frequencies.
    segments : sequence of (f_i, psd_i, f_low, f_high)
        Measured PSDs and the band in which each is trusted.

    Returns
    -------
    psd : array
        NaN where no segment covers f.
    count : array of int
        Number of segments at each frequency.
    """

    f = np.asarray(f, dtype=float)
    log_sum = np.zeros_like(f)
    count = np.zeros(f.shape, dtype=int)
    for fi, pi, lo, hi in segments:
        fi, pi = np.asarray(fi, dtype=float), np.asarray(pi, dtype=float)
        ok = (fi > 0) & (pi > 0) & np.isfinite(pi)
        fi, pi = fi[ok], pi[ok]
        order = np.argsort(fi)
        fi, pi = fi[order], pi[order]
        lo, hi = max(lo, fi[0]), min(hi, fi[-1])
        use = (f >= lo) & (f <= hi)
        log_sum[use] += np.interp(np.log(f[use]), np.log(fi), np.log(pi))
        count[use] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        psd = np.where(count > 0, np.exp(log_sum/np.maximum(count, 1)), np.nan)
    return psd, count


def fit_k_correlation(f, psd, p0=None):
    """Least squares fit of the K-correlation PSD A/(1 + (B f)**2)**((C+1)/2)
    to a measured PSD, in log-log.

    Parameters
    ----------
    f, psd : arrays
        NaN or non-positive values are skipped.
    p0 : (A, B, C), optional
        Start values (default from the data: the low frequency level, the
        inverse of the median frequency and C = 1.5).

    Returns
    -------
    A, B, C : numbers
    """

    from scipy.optimize import least_squares

    f, psd = np.asarray(f, dtype=float), np.asarray(psd, dtype=float)
    ok = np.isfinite(psd) & (psd > 0) & (f > 0)
    f, psd = f[ok], psd[ok]
    if p0 is None:
        p0 = (psd[np.argmin(f)], 1/np.median(f), 1.5)

    def resid(p):
        logA, logB, C = p
        return (logA - (C + 1)/2*np.log1p((np.exp(logB)*f)**2)) - np.log(psd)

    r = least_squares(resid, [np.log(p0[0]), np.log(p0[1]), p0[2]])
    return float(np.exp(r.x[0])), float(np.exp(r.x[1])), float(r.x[2])
