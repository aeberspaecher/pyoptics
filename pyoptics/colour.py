"""Colours of spectra: CIE 1931 XYZ and sRGB.

A spectral power distribution S(lambda) is seen as the tristimulus values ::

    X = int S xbar dlambda,  Y = int S ybar dlambda,  Z = int S zbar dlambda

with the CIE 1931 2 degree colour matching functions xbar, ybar, zbar, here
in the analytic multi-lobe Gaussian approximation of Wyman, Sloan and Shirley
(within the scatter of the tabulated functions). `spectrum_to_rgb()` turns
a spectrum (or a stack of spectra) into sRGB: XYZ to linear sRGB (D65 white
point), clipping of out-of-gamut colours, and the sRGB transfer curve.
`planck()` gives the black body spectrum, e.g. the Sun (about 5800 K).

Colorimetry: `xyz_to_xy()` and `xy_to_xyz()` convert to and from the
chromaticity coordinates x, y, `xyz_to_uv()` to the CIE 1960 (u, v) and
1976 (u', v') diagrams. `planckian_xy()` is the Planckian locus and
`cct()` the correlated colour temperature with the distance Duv from the
locus. `xyz_to_lab()` gives CIELAB and `delta_e()` the colour difference
Delta E*ab (about 1 to 2.3 is just noticeable). `adapt()` is a von Kries
type chromatic adaptation (Bradford or von Kries cone space), the model of
white balance. `SRGB_PRIMARIES` and `D65` are the chromaticities of the
sRGB primaries and white point.

Spectra are sampled at wavelengths in nm.

References
----------
C. Wyman, P.-P. Sloan and P. Shirley, "Simple analytic approximations to the
CIE XYZ color matching functions", J. Comput. Graph. Tech. 2, 1-11 (2013).

IEC 61966-2-1:1999, "Multimedia systems and equipment - Colour measurement
and management - Part 2-1: Default RGB colour space - sRGB".

CIE 015:2018, "Colorimetry", 4th ed., International Commission on
Illumination (2018).

G. Wyszecki and W. S. Stiles, "Color Science", 2nd ed., Wiley (1982),
chapters 3 and 5.

K. M. Lam, "Metamerism and colour constancy", PhD thesis, University of
Bradford (1985) (the Bradford adaptation matrix).
"""

import numpy as np


__all__ = ["cie_xyz", "planck", "spectrum_to_xyz", "xyz_to_linear_srgb",
           "srgb_gamma", "spectrum_to_rgb", "SRGB_PRIMARIES", "D65", "xyz_to_xy", "xy_to_xyz",
           "xyz_to_uv", "planckian_xy", "cct", "xyz_to_lab", "delta_e", "adapt"]


# XYZ -> linear sRGB (D65)
M_XYZ_TO_SRGB = np.array([[3.2406, -1.5372, -0.4986],
                          [-0.9689, 1.8758, 0.0415],
                          [0.0557, -0.2040, 1.0570]])


def _g(lam, mu, s1, s2):
    """Gaussian with the widths s1 below and s2 above its centre mu."""

    s = np.where(lam < mu, s1, s2)

    return np.exp(-0.5*(lam - mu)**2/s**2)


def cie_xyz(wavelength_nm):
    """CIE 1931 colour matching functions xbar, ybar, zbar.

    Parameters
    ----------
    wavelength_nm : array
        Wavelengths in nm.

    Returns
    -------
    cmf : array (3, ...)
        xbar, ybar, zbar (ybar peaks at 1 near 555 nm).
    """

    lam = np.asarray(wavelength_nm, dtype=float)
    xb = (1.056*_g(lam, 599.8, 37.9, 31.0) + 0.362*_g(lam, 442.0, 16.0, 26.7)
          - 0.065*_g(lam, 501.1, 20.4, 26.2))
    yb = 0.821*_g(lam, 568.8, 46.9, 40.5) + 0.286*_g(lam, 530.9, 16.3, 31.1)
    zb = 1.217*_g(lam, 437.0, 11.8, 36.0) + 0.681*_g(lam, 459.0, 26.0, 13.8)

    return np.array([xb, yb, zb])


def planck(wavelength_nm, T):
    """Black body spectral radiance (relative), normalized to 1 at 560 nm.

    Parameters
    ----------
    wavelength_nm : array
        Wavelengths in nm.
    T : number
        Temperature in K.

    Returns
    -------
    S : array
    """

    c2 = 1.438777e7   # h c/k_B in nm K
    lam = np.asarray(wavelength_nm, dtype=float)

    def B(l):
        return l**-5/np.expm1(c2/(l*T))

    return B(lam)/B(560.0)


def spectrum_to_xyz(wavelength_nm, S, axis=-1):
    """Tristimulus values of spectra sampled at wavelength_nm.

    Parameters
    ----------
    wavelength_nm : array (L,)
        Equidistant wavelengths in nm.
    S : array
        Spectra, wavelength along axis.
    axis : int, optional

    Returns
    -------
    XYZ : array
        X, Y, Z along the last axis, normalized such that S = 1 everywhere
        (equal energy white) gives Y = 1.
    """

    cmf = cie_xyz(wavelength_nm)
    S = np.moveaxis(np.asarray(S, dtype=float), axis, -1)

    return S @ cmf.T/np.sum(cmf[1])


def xyz_to_linear_srgb(XYZ):
    """Linear sRGB (not clipped) of XYZ values along the last axis."""

    return np.asarray(XYZ) @ M_XYZ_TO_SRGB.T


def srgb_gamma(rgb):
    """sRGB transfer curve of linear values in [0, 1]."""

    rgb = np.clip(rgb, 0, 1)

    return np.where(rgb <= 0.0031308, 12.92*rgb, 1.055*rgb**(1/2.4) - 0.055)


def spectrum_to_rgb(wavelength_nm, S, gain=1.0, axis=-1, desaturate=False):
    """sRGB colours of spectra.

    Parameters
    ----------
    wavelength_nm : array (L,)
        Equidistant wavelengths in nm.
    S : array
        Spectra, wavelength along axis.
    gain : number, optional
        Brightness factor applied to the linear sRGB values before clipping.
    axis : int, optional
        Wavelength axis of S.
    desaturate : bool, optional
        Bring out-of-gamut colours (a negative linear component) into the
        gamut by adding white (keeping the hue) instead of clipping.

    Returns
    -------
    rgb : array
        sRGB values in [0, 1] along the last axis.
    """

    rgb = gain*xyz_to_linear_srgb(spectrum_to_xyz(wavelength_nm, S, axis))
    if desaturate:
        rgb = rgb - np.minimum(rgb.min(axis=-1, keepdims=True), 0)

    return srgb_gamma(rgb)


SRGB_PRIMARIES = np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]])
"""Chromaticities x, y of the sRGB (and Rec. 709) red, green and blue."""

D65 = np.array([0.3127, 0.3290])
"""Chromaticity of the D65 white point (daylight, about 6500 K)."""

BRADFORD = np.array([[0.8951, 0.2664, -0.1614],
                     [-0.7502, 1.7135, 0.0367],
                     [0.0389, -0.0685, 1.0296]])
VON_KRIES = np.array([[0.40024, 0.70760, -0.08081],
                      [-0.22630, 1.16532, 0.04570],
                      [0.0, 0.0, 0.91822]])


def xyz_to_xy(XYZ):
    """Chromaticity x = X/(X + Y + Z), y = Y/(X + Y + Z) (last axis)."""

    XYZ = np.asarray(XYZ, dtype=float)
    return XYZ[..., :2]/np.sum(XYZ, axis=-1, keepdims=True)


def xy_to_xyz(xy, Y=1.0):
    """XYZ of the chromaticity xy (last axis) with the luminance Y."""

    xy = np.asarray(xy, dtype=float)
    x, y = xy[..., 0], xy[..., 1]
    Y = np.broadcast_to(Y, x.shape)
    return np.stack([x*Y/y, Y, (1 - x - y)*Y/y], axis=-1)


def xyz_to_uv(XYZ, uniform=1976):
    """CIE 1976 (u', v') or, with uniform=1960, CIE 1960 (u, v) coordinates
    (v = 2 v'/3), which are more nearly perceptually uniform than x, y."""

    XYZ = np.asarray(XYZ, dtype=float)
    X, Y, Z = XYZ[..., 0], XYZ[..., 1], XYZ[..., 2]
    d = X + 15*Y + 3*Z
    u, v = 4*X/d, 9*Y/d
    if uniform == 1960:
        v = 2*v/3
    return np.stack([u, v], axis=-1)


def planckian_xy(T, wavelength_nm=None):
    """Chromaticities of black bodies at the temperatures T (K), shape
    T.shape + (2,)."""

    wl = np.arange(360.0, 831.0, 1.0) if wavelength_nm is None else np.asarray(wavelength_nm, dtype=float)
    T = np.atleast_1d(np.asarray(T, dtype=float))
    S = np.array([planck(wl, t) for t in T.ravel()])
    return xyz_to_xy(spectrum_to_xyz(wl, S)).reshape(T.shape + (2,))


def cct(xy):
    """Correlated colour temperature: the temperature of the closest point of
    the Planckian locus in the CIE 1960 (u, v) diagram.

    Parameters
    ----------
    xy : array (2,)
        Chromaticity.

    Returns
    -------
    T : float
        CCT in K (searched between 1000 and 40000 K).
    duv : float
        Signed distance from the locus in (u, v), positive above it
        (towards green).
    """

    from scipy.optimize import minimize_scalar

    uv = xyz_to_uv(xy_to_xyz(xy), uniform=1960)

    def locus_uv(T):
        return xyz_to_uv(xy_to_xyz(planckian_xy(T)), uniform=1960)

    Ts = np.geomspace(1000, 40000, 200)
    d = np.linalg.norm(locus_uv(Ts) - uv, axis=-1)
    k = int(np.argmin(d))
    lo, hi = Ts[max(k - 1, 0)], Ts[min(k + 1, len(Ts) - 1)]
    res = minimize_scalar(lambda lt: np.linalg.norm(locus_uv(np.exp(lt))[0] - uv),
                          bounds=(np.log(lo), np.log(hi)), method="bounded", options=dict(xatol=1e-7))
    T = float(np.exp(res.x))
    p = locus_uv(T)[0]
    tangent = locus_uv(T*1.001)[0] - locus_uv(T/1.001)[0]
    sign = np.sign(tangent[0]*(uv[1] - p[1]) - tangent[1]*(uv[0] - p[0]))
    # the locus runs from red to blue with increasing T (u decreasing): flip
    # so that points above the locus (larger v) are positive
    sign = -sign if tangent[0] < 0 else sign
    return T, float(sign*np.linalg.norm(uv - p))


def xyz_to_lab(XYZ, white):
    """CIELAB L*, a*, b* of XYZ (last axis) relative to the white XYZ."""

    t = np.asarray(XYZ, dtype=float)/np.asarray(white, dtype=float)
    d = 6/29
    f = np.where(t > d**3, np.cbrt(t), t/(3*d**2) + 4/29)
    L = 116*f[..., 1] - 16
    a = 500*(f[..., 0] - f[..., 1])
    b = 200*(f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def delta_e(lab1, lab2):
    """CIE 1976 colour difference Delta E*ab (Euclidean distance in CIELAB)."""

    return np.linalg.norm(np.asarray(lab1) - np.asarray(lab2), axis=-1)


def adapt(XYZ, white_from, white_to, method="bradford"):
    """Chromatic adaptation (white balance) of XYZ values seen under the
    white white_from to the white white_to: the cone-like responses are
    scaled channel by channel (von Kries).

    Parameters
    ----------
    XYZ : array (..., 3)
    white_from, white_to : arrays (3,)
        XYZ of the two whites.
    method : "bradford" or "von_kries", optional
        The cone space.

    Returns
    -------
    array (..., 3)
    """

    if method not in ("bradford", "von_kries"):
        raise ValueError("method is 'bradford' or 'von_kries'.")
    M = BRADFORD if method == "bradford" else VON_KRIES
    gain = (M @ np.asarray(white_to, dtype=float))/(M @ np.asarray(white_from, dtype=float))
    A = np.linalg.inv(M) @ np.diag(gain) @ M
    return np.asarray(XYZ, dtype=float) @ A.T
