"""Operands of the merit function.
"""

import numpy as np

from ._helpers import (
    FAILED, _at_wavelength, _chief_bundle, _clean, _fields, _linearized_rays_at,
    _paraxial_linearize, _pupil_rings, _rays_at,
)


def polychromatic_ray_errors(wavelengths, fields=(0.0, 0.7, 1.0), rings=(0.4, 0.7, 0.9, 1.0),
                             spokes=6, tolerance=1e-3, weights=None):
    """Transverse ray errors at several wavelengths, relative to the chief
    ray of the system's own wavelength (so that lateral colour counts).

    Parameters
    ----------
    wavelengths : sequence
        Wavelengths in the length unit.
    fields : sequence, optional
        Fractions of the maximum field.
    rings, spokes : optional
        Pupil sampling, see `ray_errors()`.
    tolerance : number, optional
        In the length unit.
    weights : sequence, optional
        Weight per wavelength (default 1).

    Returns
    -------
    operand : callable
        operand(system) returns the x and y errors / tolerance;
        operand.linearize(lin) also their analytic Jacobian
        (`ray_derivatives`).
    """

    px, py = _pupil_rings(rings, spokes)
    weights = np.ones(len(wavelengths)) if weights is None else np.asarray(weights, float)

    def operand(system):
        chief = {f: I[0, :2] for _, f, I, _ in _rays_at(system, fields, None, px, py)}
        out = []
        for k, w in enumerate(wavelengths):
            for _, f, I, _ in _rays_at(system, fields, [w], px, py):
                e = weights[k]*(I[1:, :2] - chief[f])/tolerance
                out.append(_clean(e).ravel())

        return np.concatenate(out)

    def linearize(lin):
        from ..ray_derivatives import clean

        chief = {f: (I[0, :2], dI[:, 0, :2])
                 for _, f, I, dI in _linearized_rays_at(lin, fields, None, np.zeros(0), np.zeros(0))}
        r, J = [], []
        for k, w in enumerate(wavelengths):
            for _, f, I, dI in _linearized_rays_at(lin, fields, [w], px, py):
                c, dc = chief[f]
                r.append(weights[k]*((I[1:, :2] - c)/tolerance).ravel())
                d = weights[k]*(dI[:, 1:, :2] - dc[:, None, :])/tolerance
                J.append(d.reshape(len(d), -1).T)

        return clean(np.concatenate(r), np.concatenate(J))

    operand.linearize = linearize

    return operand


def spot_rms(fields=(0.0, 0.7, 1.0), wavelengths=None, rings=(0.4, 0.7, 0.9, 1.0), spokes=6,
             tolerance=1e-3, about="centroid"):
    """RMS spot radius per field (all wavelengths together), one residual
    per field.

    Fewer residuals than `ray_errors()`, so the Jacobian carries less
    information, but the merit function reads directly as a spot size.
    The rings are weighted by their share of the pupil area (a ring at
    radius r for the annulus around it).

    Parameters
    ----------
    fields : sequence, optional
        Fractions of the maximum field.
    wavelengths : sequence, optional
        In mm. Default: the wavelength of the system.
    rings, spokes : optional
        Pupil sampling.
    tolerance : number, optional
        In the length unit.
    about : {"centroid", "chief"}, optional
        Reference of the spot: centroid of all rays or the chief ray of the
        system's wavelength.

    Returns
    -------
    operand : callable
        operand(system) returns the RMS radii / tolerance;
        operand.linearize(lin) also their analytic Jacobian
        (`ray_derivatives`).
    """

    px, py = _pupil_rings(rings, spokes)
    r = np.hypot(px, py)
    radii = np.sort(np.unique(np.round(rings, 12)))
    edges = np.concatenate([[0.0], (radii[1:] + radii[:-1])/2, [1.0]])
    area = {float(round(rk, 12)): e1**2 - e0**2 for rk, e0, e1 in zip(radii, edges[:-1], edges[1:])}
    w_ray = np.array([area[float(round(rk, 12))] for rk in r])
    for rk in radii:
        on = np.isclose(r, rk)
        w_ray[on] /= on.sum()

    def operand(system):
        chief = {f: I[0, :2] for _, f, I, _ in _rays_at(system, fields, None, px, py)}
        hits = {f: [] for f in fields}
        for _, f, I, _ in _rays_at(system, fields, wavelengths, px, py):
            hits[f].append(I[1:, :2])
        out = []
        for f in fields:
            P = np.concatenate(hits[f])
            w = np.tile(w_ray, len(hits[f]))
            ok = np.all(np.isfinite(P), axis=1)
            if not np.all(ok):
                out.append(FAILED)
                continue
            ref = (w @ P)/w.sum() if about == "centroid" else chief[f]
            out.append(np.sqrt(w @ np.sum((P - ref)**2, axis=1)/w.sum())/tolerance)

        return _clean(np.array(out))

    def linearize(lin):
        chief = {f: (I[0, :2], dI[:, 0, :2])
                 for _, f, I, dI in _linearized_rays_at(lin, fields, None, np.zeros(0), np.zeros(0))}
        hits = {f: [] for f in fields}
        for _, f, I, dI in _linearized_rays_at(lin, fields, wavelengths, px, py):
            hits[f].append((I[1:, :2], dI[:, 1:, :2]))
        out, J = [], []
        for f in fields:
            P = np.concatenate([h[0] for h in hits[f]])
            dP = np.concatenate([h[1] for h in hits[f]], axis=1)
            w = np.tile(w_ray, len(hits[f]))
            if not (np.all(np.isfinite(P)) and np.all(np.isfinite(dP))):
                out.append(FAILED)
                J.append(np.zeros(lin.n_parameters))
                continue
            if about == "centroid":
                ref, dref = (w @ P)/w.sum(), np.einsum("i,vij->vj", w, dP)/w.sum()
            else:
                ref, dref = chief[f]
            D, dD = P - ref, dP - dref[:, None, :]
            rms = np.sqrt(w @ np.sum(D**2, axis=1)/w.sum())
            out.append(rms/tolerance)
            J.append(np.einsum("i,ij,vij->v", w, D, dD)/(w.sum()*max(rms, 1e-300)*tolerance))

        return _clean(np.array(out)), np.array(J)

    operand.linearize = linearize

    return operand


def wavefront(fields=(0.0, 0.7, 1.0), wavelengths=None, rings=(0.4, 0.7, 0.9, 1.0), spokes=6,
              tolerance=0.05):
    """Optical path differences of the rays relative to the chief ray, on
    the reference sphere about the chief ray image point, in waves.

    Parameters
    ----------
    fields : sequence, optional
        Fractions of the maximum field.
    wavelengths : sequence, optional
        In mm. Default: the wavelength of the system. The OPD at each is in
        waves of that wavelength.
    rings, spokes : optional
        Pupil sampling.
    tolerance : number, optional
        In waves.

    Returns
    -------
    operand : callable
        With operand.linearize(lin) for the analytic Jacobian
        (`ray_derivatives`).
    """

    px, py = _pupil_rings(rings, spokes)
    px1, py1 = np.concatenate([[0.0], px]), np.concatenate([[0.0], py])

    def operand(system):
        out = []
        for w in ([None] if wavelengths is None else wavelengths):
            s = _at_wavelength(system, w)
            for f in _fields(s, fields):
                bundle = s.trace(s.rays(f, px1, py1), clip=False)
                chief = _chief_bundle(bundle)
                W = s._opd(bundle, chief)[1:]/s.wavelength
                out.append(_clean(W/tolerance))

        return np.concatenate(out)

    def linearize(lin):
        from ..ray_derivatives import clean

        K = len(px1)
        r, J = [], []
        for w in ([None] if wavelengths is None else wavelengths):
            lw = lin if w is None else lin.mapped(lambda s, w=w: _at_wavelength(s, w))
            s = lw.system
            rd = lw.trace_fields(_fields(s, fields), px1, py1)
            for j in range(len(fields)):
                W, dW = lw.opd(rd, j*K, K)
                r.append(W[1:]/s.wavelength/tolerance)
                J.append(dW[:, 1:].T/s.wavelength/tolerance)

        return clean(np.concatenate(r), np.concatenate(J))

    operand.linearize = linearize

    return operand

_SEIDEL_TERMS = {"SI": 0, "SII": 1, "SIII": 2, "SIV": 3, "SV": 4,
                 "W040": 0, "W131": 1, "W222": 2, "W220": 3, "W311": 4}


def seidel(term, value=0.0, tolerance=0.01, surfaces=None, field=None):
    """A Seidel sum against a target: one residual.

    Parameters
    ----------
    term : str
        "SI" ... "SV" (Welford's sums S_I...S_V in the length unit) or the
        wavefront coefficients "W040", "W131", "W222", "W220", "W311" in
        waves (see `raytrace.Seidel`).
    value : number, optional
        Target.
    tolerance : number, optional
    surfaces : sequence of int, optional
        Sum only over these surfaces (default: all), e.g. the share of one
        group.
    field : number, optional
        Field of the chief ray (default: the maximum field).

    Returns
    -------
    operand : callable
    """

    k = _SEIDEL_TERMS[term.upper()]
    waves = term.upper().startswith("W")

    def operand(system):
        sd = system.seidel(field)
        M = sd.W if waves else sd.S
        idx = slice(None) if surfaces is None else list(surfaces)
        v = np.nansum(M[idx, k])

        return np.array([(v - value)/tolerance])

    return _paraxial_linearize(operand)


def chromatic(kind, d_wavelength, value=0.0, tolerance=1e-3, field=None):
    """Primary axial or lateral colour from the paraxial rays (see
    `System.chromatic_seidel()`): one residual.

    Parameters
    ----------
    kind : {"axial", "lateral"}
        Axial colour: shift of the paraxial focus between the two ends of
        the band (length unit); lateral colour: difference of the paraxial
        chief ray heights.
    d_wavelength : number
        Width of the band, e.g. F - C (486.1 - 656.3 nm).
    value, tolerance : number, optional
    field : number, optional

    Returns
    -------
    operand : callable
    """

    def operand(system):
        c = system.chromatic_seidel(d_wavelength, field)

        return np.array([(getattr(c, kind) - value)/tolerance])

    return _paraxial_linearize(operand)


def focal_shift(wavelength_a, wavelength_b, value=0.0, tolerance=1e-3):
    """Paraxial image distance at wavelength_a minus that at wavelength_b
    (exact paraxial traces at both, not the first order estimate of
    `chromatic()`); e.g. F minus C for an achromat, or the secondary
    spectrum d minus F.

    Parameters
    ----------
    wavelength_a, wavelength_b : number
        Wavelengths in the length unit.
    value, tolerance : number, optional

    Returns
    -------
    operand : callable
    """

    def operand(system):
        za = _at_wavelength(system, wavelength_a).paraxial().image_distance
        zb = _at_wavelength(system, wavelength_b).paraxial().image_distance

        return np.array([(za - zb - value)/tolerance])

    return _paraxial_linearize(operand)
