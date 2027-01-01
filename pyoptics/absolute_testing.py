"""Absolute testing of flats and spheres, and stitching of subapertures.

An interferometer compares two surfaces; its map is the sum of the errors
of both. *Absolute* tests separate them by measuring the surfaces in
several combinations and orientations.

Fringe Zernike coefficients make the bookkeeping linear. Turning a surface
by an angle, or flipping it over to face another one (x -> -x), is a
matrix on its coefficients (`rotation_matrix()`, `flip_matrix()`), so a
set of measurements is one linear system for the coefficients of all
surfaces (`absolute_flats()`), and its null space (`unobservable()`) lists
exactly what the chosen set of measurements cannot see.

- *Three flats*: A, B and C are compared in pairs. Without rotation only the
  parts even in x are found; one more measurement with a rotated flat
  adds the rest, except terms of the symmetry of the rotation.
- *Two-sphere test* (Jensen): a sphere is measured in the confocal position,
  again turned by 180 degrees, and in the cat's eye position; the three
  maps give the sphere alone (`two_sphere_test()`).
- *Averaging* (random ball test): the mean of maps of many patches of a good
  ball is the error of the reference, with the residual falling as
  1/sqrt(N).
- *Subaperture stitching* (`stitch_subapertures()`): a large surface is
  covered by overlapping maps; piston and tilt of each, and optionally the
  error of the reference common to all, are solved from the overlaps.
  With free tilts, a quadratic error of the reference cannot be told
  from a curvature of the surface.

References
----------
G. Schulz and J. Schwider, "Interferometric testing of smooth surfaces",
Prog. Opt. 13, 93-167 (1976).

B. S. Fritz, "Absolute calibration of an optical flat", Opt. Eng. 23,
379-383 (1984).

A. E. Jensen, "Absolute calibration method for laser Twyman-Green wave-front
testing interferometers", J. Opt. Soc. Am. 63, 1313A (1973).

C. J. Evans and R. N. Kestner, "Test optics error removal", Appl. Opt. 35,
1015-1021 (1996).
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr

from .bases import fringe_to_n_m


def _partner(j):
    """Fringe index of the term with the same n and |m| and the other
    azimuthal parity (None for m = 0)."""

    n, m = fringe_to_n_m(j)
    if m == 0:
        return None
    for k in (j - 1, j + 1):
        if k >= 1 and tuple(fringe_to_n_m(k)) == (n, -m):
            return k
    raise ValueError(f"no partner of Fringe term {j}")


def _check(indices):
    indices = [int(j) for j in indices]
    for j in indices:
        p = _partner(j)
        if p is not None and p not in indices:
            raise ValueError(f"the terms must come in pairs, {p} is missing")
    return indices


def rotation_matrix(indices, angle):
    """Matrix that turns Fringe Zernike coefficients of a surface by `angle`
    (rad, counterclockwise): the new surface is f(rotation(-angle) r).

    `indices` must hold both terms of every azimuthal pair.
    """

    indices = _check(indices)
    M = np.zeros((len(indices), len(indices)))
    for a, j in enumerate(indices):
        m = fringe_to_n_m(j)[1]
        c, s = np.cos(abs(m)*angle), np.sin(abs(m)*angle)
        M[a, a] = c
        if m != 0:
            # cos(m (phi - t)) = cos cos + sin sin; sin(m (phi - t)) = sin cos - cos sin
            M[indices.index(_partner(j)), a] = s if m > 0 else -s

    return M


def flip_matrix(indices):
    """Matrix (diagonal) that mirrors the coefficients at the y axis,
    x -> -x, as seen when a surface is turned over to face another."""

    signs = []
    for j in _check(indices):
        m = fringe_to_n_m(j)[1]
        signs.append((-1)**abs(m) if m >= 0 else -(-1)**abs(m))

    return np.diag(np.array(signs, dtype=float))


def _design(indices, measurements, names):
    indices = list(indices)
    n = len(indices)
    F = flip_matrix(indices)
    rows = []
    for upper, lower, angle in measurements:
        row = np.zeros((n, n*len(names)))
        a, b = names.index(upper)*n, names.index(lower)*n
        row[:, a:a + n] += F
        row[:, b:b + n] += rotation_matrix(indices, angle)
        rows.append(row)
    return np.vstack(rows)


def _names(measurements):
    return sorted({s for m in measurements for s in m[:2]})


def flat_measurements(surfaces, indices, measurements, noise=0.0, rng=None, sags=None):
    """Coefficients that an interferometer measures for pairs of flats.

    Parameters
    ----------
    surfaces : dict
        Name -> coefficients of each flat, seen from its front.
    indices : sequence of int
        Fringe indices (complete pairs).
    measurements : sequence of (upper, lower, angle)
        The upper flat faces down and is seen flipped, x -> -x; the lower
        flat is turned by the angle (rad).
    noise : number, optional
        Standard deviation added to every coefficient.
    sags : dict, optional
        Name -> coefficients of the downward deflection of a flat by its
        weight, in the frame of the interferometer (the supports do not turn
        with the flat). The lower flat loses height by it, the upper one,
        which faces down, gains: pairs see the difference of the sags.

    Returns
    -------
    array (n_measurements, n_indices)
    """

    names = _names(measurements)
    v = _design(indices, measurements, names) @ np.concatenate([np.asarray(surfaces[k], dtype=float) for k in names])
    if noise:
        v = v + noise*(np.random.default_rng() if rng is None else rng).standard_normal(v.shape)
    v = v.reshape(len(measurements), -1)
    if sags is not None:
        v = v + np.array([np.asarray(sags[up], dtype=float) - np.asarray(sags[low], dtype=float)
                          for up, low, _ in measurements])

    return v


def absolute_flats(data, indices, measurements, rcond=1e-9):
    """Coefficients of all flats from the measured pairs, by least squares.

    Terms that the set of measurements cannot determine come out with the
    smallest norm; see `unobservable()`.

    Returns
    -------
    dict
        Name -> coefficients.
    """

    names = _names(measurements)
    v = np.linalg.lstsq(_design(indices, measurements, names), np.ravel(data), rcond=rcond)[0]

    return dict(zip(names, v.reshape(len(names), -1)))


def unobservable(indices, measurements, tol=1e-9):
    """Terms that a set of measurements cannot determine.

    Returns
    -------
    dict
        Fringe index -> number of undetermined combinations in this term
        (and its azimuthal partner, listed under the smaller index).
    """

    names = _names(measurements)
    n = len(indices)
    D = _design(indices, measurements, names)
    out = {}
    for a, j in enumerate(indices):
        p = _partner(j)
        if p is not None and p < j:
            continue
        cols = [k*n + i for k in range(len(names)) for i in ([a] if p is None else [a, list(indices).index(p)])]
        s = np.linalg.svd(D[:, cols], compute_uv=False)
        null = len(cols) - int(np.sum(s > tol*max(s.max(), 1)))
        if null:
            out[int(j)] = null

    return out


def two_sphere_test(confocal_0, confocal_180, cats_eye):
    """Error of a sphere from three maps on a centred, symmetric grid: the
    confocal position, the same after turning the sphere by 180 degrees,
    and the cat's eye position (maps as measured, all in the same units).

    Returns
    -------
    sphere, reference : arrays
        The map of the sphere, and that of the instrument in the confocal
        position.
    """

    def turn(m):
        return np.asarray(m)[::-1, ::-1]

    sphere = 0.5*(confocal_0 + turn(confocal_180)) - 0.5*(cats_eye + turn(cats_eye))

    return sphere, confocal_0 - sphere


def stitch_subapertures(maps, x, y, centers, reference_basis=None):
    """Stitch overlapping maps, optionally with self-calibration.

    Parameters
    ----------
    maps : array (n_maps, ny, nx)
        Maps on the common grid of the large surface, nan outside of each
        subaperture.
    x, y : arrays
        The common grid (1D).
    centers : array (n_maps, 2)
        Centres of the subapertures.
    reference_basis : sequence of callables f(u, v), optional
        Shapes of the reference error in coordinates relative to the centre
        of a subaperture. Their coefficients, common to all maps, are
        solved together with piston and tilt.

    Returns
    -------
    surface : array (ny, nx)
        Mean of the corrected maps, relative to the piston and tilt of the
        first.
    coefficients : array
        Of the reference basis (empty without).
    mismatch : number
        RMS difference between the corrected maps in the overlaps.

    Notes
    -----
    Every pixel seen by several maps gives one equation per map: the
    corrected value equals the mean of the corrected values. Piston and tilt
    of the first map are fixed to zero.
    """

    maps = np.asarray(maps, dtype=float)
    n = len(maps)
    X, Y = np.meshgrid(x, y)
    scale = max(np.ptp(x), np.ptp(y))
    basis = [] if reference_basis is None else list(reference_basis)
    n_par = 3*n + len(basis)
    valid = np.isfinite(maps)
    count = valid.sum(axis=0)
    X, Y = X/scale, Y/scale

    def columns(i, sel):
        """Correction terms of the map i (what has to be subtracted)."""
        u, v = X[sel]*scale - centers[i][0], Y[sel]*scale - centers[i][1]
        cols = [(3*i, np.ones(sel.sum())), (3*i + 1, X[sel]), (3*i + 2, Y[sel])]
        return cols + [(3*n + k, f(u, v)) for k, f in enumerate(basis)]

    overlap = count > 1
    pix = -np.ones(count.shape, dtype=int)
    pix[overlap] = np.arange(overlap.sum())
    n_pix = int(overlap.sum())
    # S: the mean over the maps at every pixel, C: correction terms at every sample
    rows, cols, vals, data, pixel = [], [], [], [], []
    start = 0
    for i in range(n):
        sel = valid[i] & overlap
        m = int(sel.sum())
        for c, v in columns(i, sel):
            rows.append(start + np.arange(m))
            cols.append(np.full(m, c))
            vals.append(v)
        data.append(maps[i][sel])
        pixel.append(pix[sel])
        start += m
    data, pixel = np.concatenate(data), np.concatenate(pixel)
    C = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(start, n_par))
    S = sparse.csr_matrix((1.0/count[overlap][pixel], (pixel, np.arange(start))), shape=(n_pix, start))
    P = sparse.csr_matrix((np.ones(start), (np.arange(start), pixel)), shape=(start, n_pix))
    A = (C - P @ (S @ C))[:, 3:]
    b = data - P @ (S @ data)
    if A.shape[1] <= 600:
        A_dense = (A.T @ A).toarray()
        p = np.linalg.lstsq(A_dense, A.T @ b, rcond=1e-11)[0]
    else:
        p = lsqr(A, b, atol=1e-12, btol=1e-12, iter_lim=20000)[0]
    p = np.concatenate([np.zeros(3), p])

    total = np.zeros(count.shape)
    for i in range(n):
        sel = valid[i]
        total[sel] += maps[i][sel] - sum(p[c]*v for c, v in columns(i, sel))
    with np.errstate(invalid="ignore", divide="ignore"):
        surface = np.where(count > 0, total/count, np.nan)

    return surface, p[3*n:], np.sqrt(np.mean((b - A @ p[3:])**2))
