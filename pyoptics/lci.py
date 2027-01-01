"""Low-coherence interferometry (LCI) of lenses: centre thicknesses and
air gaps along the axis of single lenses and assembled lens systems.

A superluminescent diode (SLD) feeds a fibre Michelson interferometer; the
probe beam is focused onto the axis of the lens, the reference arm has a
scanned delay. Every surface of the lens reflects a little light back into
the fibre, and the detector shows a burst of fringes whenever the
reference delay matches the group path to one of the surfaces, as in
time-domain optical coherence tomography (`oct`, notebook 505, OCT). The
spacings of the bursts are the group optical thicknesses n_g t of the
glasses and air gaps; divided by the group index they give the centre
thicknesses and air gaps of the lens, to a micrometre over tens of
millimetres, without touching the surfaces and through the mounts of an
assembled objective.

Signal
------
A lens system of m surfaces with the radii R_1 .. R_m, the media
n_0 (in front) .. n_m (behind) and the axial thicknesses t_1 .. t_{m-1}
reflects the field ::

    E_S(k) = sum_j a_j exp(2 i k sum_{i<j} n_i(k) t_i),

with the Fresnel coefficient r_j = (n_{j-1} - n_j)/(n_{j-1} + n_j) of
surface j, the transmissions of the surfaces in front of it, twice, and
the fraction eta_j of the reflected light that couples back into the fibre
(`stack_response()`). The time-domain signal is that of `oct` with this
response (`oct.time_domain_signal()`, `fringes()`), and its envelope comes
from an FFT of S(k) E_S(k) (`a_scan()`); a burst sits at the reference delay
z_j = sum_{i<j} n_g,i t_i, with the group index n_g = n - lambda dn/dlambda
(`group_index()`), and its width grows with the group delay dispersion of
the glass in front of the surface. `burst_positions()` finds the bursts
in the envelope, `thicknesses()` converts their spacings with the group
indices.

Group index
-----------
Converting with the phase index n instead of n_g gives thicknesses that
are wrong by (n_g - n)/n, more than a per cent for glass. The catalogue
group index carries the tolerance of the melt (a few 1e-4 in n_d) and
depends on temperature; for an unknown glass, `index_and_thickness()`
gets both n_g and t of a plate or lens from two measurements: the group
thickness n_g t between its surfaces, and the shift (n_g - 1) t of a
reference surface behind it when the sample is put in the beam.

Focusing
--------
A curved surface sends the light back into the single-mode fibre only if
the probe focus sits at its centre of curvature (the reflected beam then
retraces itself) or on its vertex (the cat's eye), both as seen through the
surfaces in front of it. `fibre_coupling()` computes the coupling of the
Gaussian probe beam after the double pass with the ABCD law (`abcd`),
`focus_for_surface()` gives the focus positions in front of the lens at
which surface j returns the most light. Instruments either scan the focus
and record one surface at a time, or use a low numerical aperture whose
long focal depth returns some light from all surfaces at once.

Lengths are in any unit; materials are numbers or callables n(wavelength)
in the same unit (`as_index()` wraps a `glasses.Glass`, whose argument is
in nm).

References
----------
SCHOTT AG, TIE-29 "Refractive Index and Dispersion" (group index,
tolerances of the melt).

J. A. Izatt and M. A. Choma, "Theory of optical coherence tomography",
in W. Drexler and J. G. Fujimoto (eds.), "Optical Coherence Tomography",
Springer (2008), 47-72.

H. Kogelnik and T. Li, "Laser beams and resonators", Appl. Opt. 5,
1550-1567 (1966) (ABCD law of Gaussian beams).
"""

import numpy as np

from . import abcd
from .oct import time_domain_signal, demodulate


def as_index(material, nm_per_unit=1e6):
    """A refractive index as a callable of the wavelength in the length unit
    of the calculation.

    Parameters
    ----------
    material : number, callable or glasses.Glass
        A number, or n(wavelength_nm) such as a `glasses.Glass`.
    nm_per_unit : number, optional
        Nanometres per length unit (1e6 for mm, 1e3 for um, 1 for nm).

    Returns
    -------
    callable
        n(wavelength) with the wavelength in the length unit.
    """

    if callable(material):
        return lambda wl: np.asarray(material(np.asarray(wl)*nm_per_unit), dtype=float)
    return lambda wl: np.full(np.shape(wl), float(material))


def group_index(n, wavelength, rel_step=1e-4):
    """Group index n_g = n - lambda dn/dlambda (central difference).

    Parameters
    ----------
    n : number or callable
        Phase index, n(wavelength).
    wavelength : number or array
        Vacuum wavelength in the unit of the other lengths.
    rel_step : number, optional
        Relative step of the difference.

    Returns
    -------
    number or array
    """

    if not callable(n):
        return np.asarray(float(n)) + 0*np.asarray(wavelength, dtype=float)
    wl = np.asarray(wavelength, dtype=float)
    h = rel_step*wl
    return n(wl) - wl*(n(wl + h) - n(wl - h))/(2*h)


def _n(n, wl):
    return n(wl) if callable(n) else np.full(np.shape(wl), float(n))


def surface_amplitudes(indices, wavelength):
    """Amplitudes of the reflections of all surfaces at normal incidence,
    r_j times the double pass transmission of the surfaces in front of it.

    Parameters
    ----------
    indices : sequence
        n_0 (in front) .. n_m (behind), numbers or callables.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.

    Returns
    -------
    array, shape (m,)
    """

    n = np.array([float(_n(x, wavelength)) for x in indices])
    r = (n[:-1] - n[1:])/(n[:-1] + n[1:])
    t2 = np.concatenate([[1.0], np.cumprod(1 - r**2)[:-1]])
    return r*t2


def stack_response(k, indices, thicknesses, coupling=None):
    """Reflected field E_S(k) of the surfaces of a lens system on its axis.

    Parameters
    ----------
    k : array
        Vacuum wavenumbers 2 pi/lambda.
    indices : sequence
        n_0 .. n_m, numbers or callables of the wavelength.
    thicknesses : sequence
        t_1 .. t_{m-1}, axial distances between consecutive surfaces.
    coupling : sequence, optional
        Power coupling eta_j of each reflection back into the fibre
        (`fibre_coupling()`); the amplitude is scaled by sqrt(eta_j).
        Default 1.

    Returns
    -------
    complex array, shape (len(k),)
        Referred to the first surface.
    """

    k = np.asarray(k, dtype=float)
    wl = 2*np.pi/k
    m = len(indices) - 1
    if len(thicknesses) != m - 1:
        raise ValueError("need one thickness fewer than surfaces")
    eta = np.ones(m) if coupling is None else np.asarray(coupling, dtype=float)
    n = [_n(x, wl) for x in indices]
    r = [(n[j] - n[j + 1])/(n[j] + n[j + 1]) for j in range(m)]
    E = np.zeros(k.shape, dtype=complex)
    phase = np.zeros(k.shape)
    trans = np.ones(k.shape)
    for j in range(m):
        E += np.sqrt(eta[j])*r[j]*trans*np.exp(1j*phase)
        if j < m - 1:
            trans = trans*(1 - r[j]**2)
            phase = phase + 2*k*n[j + 1]*thicknesses[j]
    return E


def a_scan(k, spectrum, indices, thicknesses, coupling=None, n_fft=None):
    """Envelope of the LCI signal against the reference delay.

    The complex envelope of the time-domain signal is
    A(z) = sum_k S(k) E_S(k) exp(-2 i k z)/sum_k S(k), evaluated by an FFT
    on the delays z = m pi/(n_fft delta_k), m = -n_fft/2 .. n_fft/2 - 1
    (the lens must be shorter than pi/(2 delta_k) in group path, or its
    bursts wrap around); a surface gives abs(a_j) at its
    burst (times r_ref in the detector signal). `fringes()` gives the
    detector signal itself on a short range of delays.

    Parameters
    ----------
    k, spectrum : arrays
        Equidistant wavenumbers and power spectrum of the source.
    indices, thicknesses, coupling :
        As in `stack_response()`.
    n_fft : int, optional
        FFT length (zero padding for a finer grid of delays), default len(k).

    Returns
    -------
    z, A : arrays
        Delays (single pass, in air, from the first surface) and the
        complex envelope.
    """

    k = np.asarray(k, dtype=float)
    S = np.asarray(spectrum, dtype=float)
    n_fft = len(k) if n_fft is None else int(n_fft)
    dk = k[1] - k[0]
    E = stack_response(k, indices, thicknesses, coupling)
    A = np.fft.fftshift(np.fft.fft(S*E, n_fft))/np.sum(S)
    z = (np.arange(n_fft) - n_fft//2)*np.pi/(n_fft*dk)
    return z, A


def fringes(z, k, spectrum, indices, thicknesses, coupling=None, r_ref=1.0):
    """Detector signal of the time-domain LCI at the reference delays z
    (`oct.time_domain_signal()` with the response of the lens).

    Parameters
    ----------
    z : array
        Reference delays (keep the range short: the cost is len(z) len(k)).
    k, spectrum, indices, thicknesses, coupling :
        As in `a_scan()`.
    r_ref : number, optional

    Returns
    -------
    signal, envelope : arrays
    """

    E = stack_response(k, indices, thicknesses, coupling)
    sig = time_domain_signal(k, spectrum, E, z, r_ref=r_ref)
    return sig, np.abs(demodulate(sig))


def burst_positions(z, envelope, threshold=1e-3, min_distance=None):
    """Positions of the bursts in an envelope: local maxima above
    threshold*max, refined by a parabola through the logarithm of the
    three samples around each.

    Parameters
    ----------
    z : array
        Equidistant delays.
    envelope : array
    threshold : number, optional
        Relative to the largest burst (1e-3 is -60 dB in power).
    min_distance : number, optional
        Minimum spacing of two bursts, in the unit of z (default: 5
        samples).

    Returns
    -------
    positions, heights : arrays
    """

    from scipy.signal import find_peaks

    z = np.asarray(z, dtype=float)
    env = np.asarray(envelope, dtype=float)
    dz = z[1] - z[0]
    dist = 5 if min_distance is None else max(1, int(round(min_distance/dz)))
    idx, _ = find_peaks(env, height=threshold*env.max(), distance=dist)
    pos, hts = [], []
    for i in idx:
        if 0 < i < len(env) - 1:
            a, b, c = np.log(np.clip(env[i - 1:i + 2], 1e-300, None))
            den = a - 2*b + c
            off = 0.5*(a - c)/den if den < 0 else 0.0
            pos.append(z[i] + off*dz)
            hts.append(np.exp(b - 0.25*(a - c)*off))
        else:
            pos.append(z[i])
            hts.append(env[i])
    return np.array(pos), np.array(hts)


def thicknesses(positions, group_indices):
    """Axial thicknesses from the burst positions: the spacings of
    consecutive bursts divided by the group indices of the media between
    them.

    Parameters
    ----------
    positions : array, shape (m,)
        Burst positions (group paths), in order along the axis.
    group_indices : array, shape (m - 1,)

    Returns
    -------
    array, shape (m - 1,)
    """

    return np.diff(np.asarray(positions, dtype=float))/np.asarray(group_indices, dtype=float)


def index_and_thickness(group_thickness, shift):
    """Group index and thickness of a sample from its group thickness
    n_g t (the spacing of its two bursts) and the shift (n_g - 1) t of a
    reference surface behind it when the sample is inserted.

    Parameters
    ----------
    group_thickness, shift : numbers or arrays

    Returns
    -------
    n_g, t : numbers or arrays
        t = group_thickness - shift, n_g = group_thickness/t.
    """

    t = np.asarray(group_thickness) - np.asarray(shift)
    return np.asarray(group_thickness)/t, t


def _system_matrix(radii, indices, thicknesses, j, focus):
    """ABCD matrix (reduced) of the double pass from the focus plane, a
    distance `focus` in front of surface 1 (in medium n_0), to surface j,
    reflection there, and back to the focus plane (unfolded)."""

    n = [float(x) for x in indices]
    M = abcd.free_space(focus, n[0])
    for i in range(j):
        M = abcd.refraction(radii[i], n[i], n[i + 1]) @ M
        M = abcd.free_space(thicknesses[i], n[i + 1]) @ M
    # surface j as a mirror seen from medium n_j-1: a surface with R > 0
    # (centre behind it) is convex towards the light
    M = abcd.mirror(-radii[j], n=n[j]) @ M
    for i in range(j - 1, -1, -1):
        M = abcd.free_space(thicknesses[i], n[i + 1]) @ M
        M = abcd.refraction(-radii[i], n[i + 1], n[i]) @ M
    M = abcd.free_space(focus, n[0]) @ M
    return M


def fibre_coupling(radii, indices, thicknesses, focus, NA, wavelength):
    """Power coupling of the reflection of every surface back into the
    single-mode fibre of the probe (paraxial Gaussian beam, ABCD law).

    The probe is a Gaussian beam with its waist at the distance `focus`
    in front of the first surface (negative: behind it, a virtual focus
    seen through the surfaces), with the divergence NA (w0 = lambda/(pi
    NA)). After the double pass to surface j the returned beam is compared
    with the incident one travelling backwards.

    Parameters
    ----------
    radii : sequence
        R_1 .. R_m (np.inf for flat surfaces), R > 0 with the centre of
        curvature behind the surface.
    indices : sequence of numbers
        n_0 .. n_m at the wavelength.
    thicknesses : sequence
        t_1 .. t_{m-1}.
    focus : number or array
        Distance of the probe waist in front of surface 1.
    NA : number
        Divergence half angle of the probe (1/e**2 of the intensity).
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.

    Returns
    -------
    array, shape focus.shape + (m,)
    """

    focus = np.asarray(focus, dtype=float)
    n0 = float(indices[0])
    w0 = wavelength/(np.pi*NA)
    q_in = abcd.q_from_waist(w0, 0.0, wavelength, n0)
    out = np.empty(focus.shape + (len(radii),))
    for idx, f in np.ndenumerate(focus):
        for j in range(len(radii)):
            M = _system_matrix(radii, indices, thicknesses, j, f)
            q_out = abcd.transform_q(M, q_in, n0, n0)
            # the incident beam travelling backwards, in the unfolded frame
            out[idx + (j,)] = abcd.coupling_efficiency(q_out, -np.conj(q_in), wavelength, n0)
    return out


def focus_for_surface(radii, indices, thicknesses, j, target="centre"):
    """Distance in front of surface 1 at which the probe must focus so
    that, seen through the surfaces in front of surface j, the focus lies
    at its centre of curvature (or on its vertex, the cat's eye).

    Parameters
    ----------
    radii, indices, thicknesses :
        As in `fibre_coupling()`.
    j : int
        Surface, counted from 0.
    target : {"centre", "vertex"}, optional

    Returns
    -------
    number
        Positive: a real focus in front of the lens; negative: the focus
        of the probe lens lies behind surface 1 (in air coordinates).
    """

    n = [float(x) for x in indices]
    M = np.eye(2)
    for i in range(j):
        M = abcd.refraction(radii[i], n[i], n[i + 1]) @ M
        M = abcd.free_space(thicknesses[i], n[i + 1]) @ M
    d = radii[j] if target == "centre" else 0.0
    M = abcd.free_space(d, n[j]) @ M
    # object at the distance s in front of surface 1: B(M @ free(s)) = 0
    (A, B), _ = M
    return -B*n[0]/A
