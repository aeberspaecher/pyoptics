"""Lateral shearing interferometry: wavefront differences from a grating
shearing interferometer, phase stepping, and wavefront reconstruction.

A lateral shearing interferometer lets a wavefront interfere with a copy
of itself shifted sideways by the shear s. It needs no reference wave, and
both copies travel the same path, which is why scanners measure the
wavefront of their projection lens with one: a grating in the image plane
splits the light that converges onto it into diffraction orders, and a
camera in the far field (a pupil plane) sees the copies of the pupil, one
per order, shifted against each other.

Shear
-----
The grating equation is exact in direction cosines: order m of a grating
of pitch p leaves with sin(theta_m) = sin(theta_0) + m*lambda/p (in the
medium of the image space times its index). In the normalized pupil
coordinates P = n*sin(theta)/NA every order is therefore shifted by the
same amount, ::

    s = lambda/(p*NA)  (pupil radii),

across the whole pupil and at any NA (`shear_from_pitch()`).

Interferogram
-------------
With the amplitudes a_m of the grating orders (`grating_orders()`) the
camera sees at the pupil point P ::

    I(P) = sum_mn a_m conj(a_n) gamma(m - n) E(P - m s) conj(E(P - n s)) exp(i (m - n) delta),

where delta = 2 pi x/p is the phase step set by the grating position x and
gamma(m - n) the mutual coherence of pupil points m - n shears apart. A
point source is coherent (gamma = 1). An extended source in the object plane
shaped as a grating whose image matches the shearing grating keeps the
coherence only between points separated by whole shears; gamma(k) is
then the k-th Fourier coefficient of the source grating over the zeroth,
and a source grating with a duty cycle of 1/2 suppresses the second
harmonic (`grating_orders()` gives both).

The part of I that varies as exp(i delta), the first harmonic, comes from
the pairs (m, n) = (1, 0) and (0, -1). For equal amplitudes of the +-1
orders its phase is exactly ::

    phi(P) = [W(P - s) - W(P + s)]/2

(in radians, the mean of two phasors), so `difference_from_frames()` returns
the central difference D(P) = W(P + s) - W(P - s) = -2*phi over twice the
shear. An N-step algorithm with steps 2 pi k/N (the first Fourier
coefficient of the frames) rejects harmonics 2 ... N - 2; harmonic 3,
present with the third orders, aliases onto the first for N = 4.

Reconstruction
--------------
The differences in x and y determine the wavefront up to a piston.
`fit_zernikes_from_differences()` fits Zernikes to them through the
differences of the Zernikes (modal reconstruction). `integrate_differences()`
solves for the wavefront on the camera pixels by least squares (zonal
reconstruction, Fried); with a shear of k pixels it cannot see wavefront
components periodic with 2k pixels in both directions, the frequencies where
the shear's transfer function 2 sin(2 pi f s) vanishes (`transfer_function()`);
a second shear closes these gaps (Elster and Weingartner).

Conventions: wavefronts W in waves (the field is exp(2 pi i W)) unless a
function says radians; pupil coordinates normalized to the NA.

Units: all lengths, the wavelength included, in one unit of your choice.

References
----------
M. V. Mantravadi and D. Malacara, "Lateral shearing interferometers", in
D. Malacara (ed.), "Optical Shop Testing", 3rd ed., Wiley (2007).

J. Braat and A. J. E. M. Janssen, "Improved Ronchi test with extended
source", J. Opt. Soc. Am. A 16, 131-140 (1999).

D. L. Fried, "Least-square fitting a wave-front distortion estimate to an
array of phase-difference measurements", J. Opt. Soc. Am. 67, 370-375
(1977).

G. Harbers, P. J. Kunst and G. W. R. Leibbrandt, "Analysis of lateral
shearing interferograms by use of Zernike polynomials", Appl. Opt. 35,
6162-6172 (1996).

C. Elster and I. Weingartner, "Exact wave-front reconstruction from two
lateral shearing interferograms", J. Opt. Soc. Am. A 16, 2281-2285 (1999).
"""

import numpy as np
from scipy.sparse import coo_matrix, vstack
from scipy.sparse.linalg import lsqr

from .bases import fringe_zernike


def shear_from_pitch(pitch, wavelength, NA):
    """Shear of a grating in normalized pupil coordinates, lambda/(p NA).

    Parameters
    ----------
    pitch : number
        Grating pitch.
    wavelength : number
        Vacuum wavelength (same unit as the pitch).
    NA : number
        Image side numerical aperture.

    Returns
    -------
    number
        Shear in pupil radii.
    """

    return wavelength/(pitch*NA)


def pitch_from_shear(shear, wavelength, NA):
    """Grating pitch for a shear (in pupil radii), lambda/(s NA).

    Parameters
    ----------
    shear : number
        Shear in pupil radii.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    NA : number
        Image side numerical aperture.

    Returns
    -------
    number
        Pitch, in the unit of the wavelength.
    """

    return wavelength/(shear*NA)


def grating_orders(orders, duty=0.5):
    """Amplitudes of the diffraction orders of a binary amplitude grating
    (the Fourier coefficients of its transmission), also the coherence factors
    gamma(k) times duty of a source grating of this duty cycle.

    Parameters
    ----------
    orders : int or array of int
        Order numbers m.
    duty : number, optional
        Open fraction of the period.

    Returns
    -------
    array
        duty for m = 0, sin(pi m duty)/(pi m) otherwise.
    """

    m = np.asarray(orders, dtype=float)
    safe = np.where(m == 0, 1.0, m)

    return np.where(m == 0, duty, np.sin(np.pi*safe*duty)/(np.pi*safe))


def shearing_frames(field, P_x, P_y, shear, steps, direction="x", orders=range(-5, 6), duty=0.5,
                    coherence=None):
    """Camera frames of a grating lateral shearing interferometer.

    Parameters
    ----------
    field : callable
        field(P_x, P_y): the complex field in the pupil (zero outside), scalar
        or Jones vectors with a last axis of length 2 (polarizations add in
        intensity).
    P_x, P_y : arrays
        Pupil coordinates of the camera pixels.
    shear : number
        Shear in pupil radii (shear_from_pitch()).
    steps : array
        Phase steps delta = 2 pi x/p of the grating position x.
    direction : {"x", "y"}, optional
        Direction of the grating vector.
    orders : sequence of int, optional
        Diffraction orders taken into account.
    duty : number, optional
        Duty cycle of the shearing grating.
    coherence : callable, optional
        gamma(k), the mutual coherence of pupil points k shears apart; default
        1 (a point source). For a source grating of duty cycle q use
        ``lambda k: grating_orders(k, q)/q``.

    Returns
    -------
    I : array
        Shape (len(steps),) + np.shape(P_x).
    """

    orders = np.asarray(list(orders))
    a = grating_orders(orders, duty)
    dx, dy = (shear, 0.0) if direction == "x" else (0.0, shear)
    E = np.array([field(P_x - m*dx, P_y - m*dy) for m in orders])  # (orders, ...)
    vector = E.ndim > np.ndim(P_x) + 1
    steps = np.asarray(steps, dtype=float)
    I = np.zeros(steps.shape + np.shape(P_x))
    for i, m in enumerate(orders):
        for j, n in enumerate(orders):
            g = 1.0 if coherence is None else coherence(m - n)
            if a[i]*a[j]*g == 0:
                continue
            product = E[i]*np.conj(E[j])
            if vector:
                product = product.sum(axis=-1)
            phase = np.exp(1j*(m - n)*steps).reshape(steps.shape + (1,)*np.ndim(P_x))
            I = I + np.real(a[i]*a[j]*g*product*phase)

    return I


def difference_from_frames(frames, steps=None, return_modulation=False):
    """Central difference W(P + s) - W(P - s) in radians from phase stepped
    frames, by the first Fourier coefficient over the steps.

    Parameters
    ----------
    frames : array
        Shape (N,) + image shape.
    steps : array, optional
        Phase steps in radians; default 2 pi k/N.
    return_modulation : bool, optional
        Also return the modulation (twice the first Fourier coefficient's
        magnitude over the mean): low where the difference changes quickly
        across the shear or where a sheared copy leaves the pupil.

    Returns
    -------
    D : array
        Difference in radians, wrapped to (-pi, pi].
    modulation : array, optional
    """

    frames = np.asarray(frames, dtype=float)
    N = len(frames)
    steps = 2*np.pi*np.arange(N)/N if steps is None else np.asarray(steps, dtype=float)
    c = np.tensordot(np.exp(-1j*steps), frames, axes=(0, 0))/N
    D = np.angle(np.exp(-2j*np.angle(c)))
    if return_modulation:
        mean = frames.mean(axis=0)
        return D, 2*np.abs(c)/np.where(mean > 0, mean, 1.0)

    return D


def valid_region(P_x, P_y, shear, direction="x"):
    """Pupil points whose two sheared neighbours P +- s both lie inside the
    unit circle (where the central difference is defined).

    Parameters
    ----------
    P_x, P_y : arrays
        Pupil coordinates.
    shear : number
        Shear in pupil radii.
    direction : {"x", "y"}, optional

    Returns
    -------
    array of bool
    """

    dx, dy = (shear, 0.0) if direction == "x" else (0.0, shear)

    return ((P_x + dx)**2 + (P_y + dy)**2 <= 1) & ((P_x - dx)**2 + (P_y - dy)**2 <= 1)


def difference_matrix(P_x, P_y, shear, direction="x", terms=range(2, 37)):
    """Central differences Z_j(P + s) - Z_j(P - s) of Fringe Zernikes, as
    columns.

    Parameters
    ----------
    P_x, P_y : 1d arrays
        Pupil points (inside the valid region).
    shear : number
        Shear in pupil radii.
    direction : {"x", "y"}, optional
    terms : sequence of int, optional
        Fringe indices (piston has no difference).

    Returns
    -------
    array
        Shape (len(P_x), len(terms)).
    """

    dx, dy = (shear, 0.0) if direction == "x" else (0.0, shear)

    return np.column_stack([fringe_zernike(j, P_x + dx, P_y + dy) - fringe_zernike(j, P_x - dx, P_y - dy)
                            for j in terms])


def fit_zernikes_from_differences(differences, terms=range(2, 37), return_covariance=False):
    """Modal wavefront reconstruction: Fringe Zernikes fitted to measured
    central differences in one or more directions and shears.

    Parameters
    ----------
    differences : sequence of (P_x, P_y, shear, direction, D)
        Each a set of valid pupil points (1d arrays), the shear, the
        direction ("x" or "y") and the measured differences D in waves.
    terms : sequence of int, optional
        Fringe indices to fit.
    return_covariance : bool, optional
        Also return the covariance of the coefficients for a unit noise of
        the differences (multiply by the variance of D).

    Returns
    -------
    coefficients : dict
        {j: c} in waves.
    covariance : array, optional
        Shape (len(terms), len(terms)).
    """

    terms = list(terms)
    A = np.vstack([difference_matrix(P_x, P_y, s, d, terms) for P_x, P_y, s, d, _ in differences])
    b = np.concatenate([np.ravel(D) for *_, D in differences])
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    coefficients = dict(zip(terms, (float(v) for v in c)))
    if return_covariance:
        return coefficients, np.linalg.inv(A.T @ A)

    return coefficients


def transfer_function(frequency, shear):
    """Magnitude of the response of the central difference over 2 shears to a
    sinusoidal wavefront ripple, abs(2 sin(2 pi f s)).

    Parameters
    ----------
    frequency : array
        Spatial frequency of the ripple in cycles per pupil radius.
    shear : number
        Shear in pupil radii.

    Returns
    -------
    array
        Zero at f = k/(2 s): such ripples are invisible.
    """

    return np.abs(2*np.sin(2*np.pi*np.asarray(frequency)*shear))


def integrate_differences(differences, mask, smoothness=1e-2, damp=0.0):
    """Zonal wavefront reconstruction on a pixel grid by sparse least squares.

    Each measured difference D[i, j] = W[i + k_y, j + k_x] - W[i - k_y, j - k_x]
    with an integer shear of k pixels enters as one equation; the wavefront
    on the pixels of mask is the least squares solution with zero mean.
    Central differences over 2k pixels connect only pixels on the same
    sub-lattice of spacing 2k, so the differences alone leave one piston per
    sub-lattice, (2k)**2 of them for one shear: these are the wavefront
    components at the zeros of the transfer function. Weak equations
    smoothness*(second difference of W) = 0 in x and y fix them to the
    smoothest choice (and do not bias tilts); a second shear with a different
    k determines all but the pistons common to both.

    Parameters
    ----------
    differences : sequence of (k, direction, D, valid)
        Shear in pixels, direction ("x": along the second axis, "y": along
        the first), the measured differences (2d array, any unit) and a
        boolean array of the pixels where D was measured.
    mask : 2d bool array
        Pixels to solve for.
    smoothness : number, optional
        Weight of the second differences against the measured ones.
    damp : number, optional
        Damping of lsqr.

    Returns
    -------
    W : 2d array
        nan outside mask.
    """

    mask = np.asarray(mask, dtype=bool)
    index = -np.ones(mask.shape, dtype=int)
    index[mask] = np.arange(mask.sum())
    blocks, rhs = [], []
    for k, direction, D, valid in differences:
        iy, ix = np.nonzero(valid)
        dy, dx = (0, k) if direction == "x" else (k, 0)
        ok = (iy + dy < mask.shape[0]) & (ix + dx < mask.shape[1]) & (iy - dy >= 0) & (ix - dx >= 0)
        iy, ix = iy[ok], ix[ok]
        plus, minus = index[iy + dy, ix + dx], index[iy - dy, ix - dx]
        ok = (plus >= 0) & (minus >= 0)
        plus, minus, iy, ix = plus[ok], minus[ok], iy[ok], ix[ok]
        n = len(plus)
        rows = np.concatenate([np.arange(n), np.arange(n)])
        cols = np.concatenate([plus, minus])
        vals = np.concatenate([np.ones(n), -np.ones(n)])
        blocks.append(coo_matrix((vals, (rows, cols)), shape=(n, mask.sum())))
        rhs.append(np.asarray(D)[iy, ix])
    if smoothness:
        for dy, dx in ((0, 1), (1, 0)):
            c = index[dy:mask.shape[0] - dy, dx:mask.shape[1] - dx]
            lo = index[:mask.shape[0] - 2*dy, :mask.shape[1] - 2*dx]
            hi = index[2*dy:, 2*dx:]
            ok = (c >= 0) & (lo >= 0) & (hi >= 0)
            n = ok.sum()
            rows = np.tile(np.arange(n), 3)
            cols = np.concatenate([lo[ok], c[ok], hi[ok]])
            vals = smoothness*np.concatenate([np.ones(n), -2*np.ones(n), np.ones(n)])
            blocks.append(coo_matrix((vals, (rows, cols)), shape=(n, mask.sum())))
            rhs.append(np.zeros(n))
    A = vstack(blocks).tocsr()
    w = lsqr(A, np.concatenate(rhs), damp=damp, atol=1e-12, btol=1e-12, iter_lim=20000)[0]
    w = w - w.mean()
    W = np.full(mask.shape, np.nan)
    W[mask] = w

    return W


def defocus_wavefront(P_x, P_y, dz, wavelength, NA, n=1.0):
    """Wavefront (waves) of a focus shift dz in the image space, exact for
    high NA: n dz (1 - cos(theta))/lambda with n sin(theta) = NA*abs(P), up to
    a piston. A shearing grating dz behind the focus sees this wavefront on
    top of the lens's.

    Parameters
    ----------
    P_x, P_y : arrays
        Pupil coordinates.
    dz : number
        Focus shift (unit of the wavelength).
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    NA : number
        Numerical aperture.
    n : number, optional
        Index of the image space.

    Returns
    -------
    array
    """

    s2 = np.clip((NA/n)**2*(np.asarray(P_x)**2 + np.asarray(P_y)**2), 0, 1)

    return n*dz*(1 - np.sqrt(1 - s2))/wavelength


__all__ = ["shear_from_pitch", "pitch_from_shear", "grating_orders", "shearing_frames",
           "difference_from_frames", "valid_region", "difference_matrix", "fit_zernikes_from_differences",
           "transfer_function", "integrate_differences", "defocus_wavefront"]
