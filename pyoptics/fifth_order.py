"""Fifth order (sixth order wavefront) aberration sums of the surfaces.

The Seidel sums of `raytrace.System.seidel()` are the fourth order terms of
the wavefront aberration W(H, rho, theta) of a rotationally symmetric
system; the next terms of the expansion are the nine fifth order (in the
ray aberrations; sixth order in the wavefront) coefficients ::

    W6 = W060 rho**6 + W151 H rho**5 cos(theta) + W242 H**2 rho**4 cos(theta)**2
         + W240 H**2 rho**4 + W333 H**3 rho**3 cos(theta)**3
         + W331 H**3 rho**3 cos(theta) + W422 H**4 rho**2 cos(theta)**2
         + W420 H**4 rho**2 + W511 H**5 rho cos(theta),

oblique spherical aberration (W240, W242), elliptical coma (W331, W333),
fifth order astigmatism and field curvature (W422, W420) and distortion
(W511), in the notation of Sasian. `fifth_order()` (also
`raytrace.System.fifth_order()`) gives them for every surface and their
sums, next to the fourth order terms, in waves and in the OPD convention of
`raytrace` (W040 = -S_I/8 etc., see `raytrace.Seidel`).

Definition and method
---------------------
H is the field normalized to the given field, with the paraxial chief ray
slope (object at infinity) or the object height linear in H; rho, theta
are the normalized coordinates in the paraxial entrance pupil, theta
measured from the y axis. W is the optical path of a ray minus that of the
chief ray (rho = 0), measured to the reference sphere centred on the
Gaussian (paraxial) image of the object point that passes through the
paraxial exit pupil on the axis.

The contribution of a surface is the change of W that it causes (Hopkins):
behind every surface the rays are referred to the Gaussian image of the
object point in that space (the paraxial image formed by the surfaces up to
there) and to a sphere around it through the paraxial image of the stop in
that space, and the contribution of surface k is W_k - W_(k-1). The sums
telescope to the aberration of the whole system. The fourth order terms of
the contributions are the Seidel terms of the surfaces (a test of the
method); at sixth order the contributions also contain the terms that the
aberrations of the earlier surfaces induce at surface k (Sasian's
"extrinsic" terms) and depend on the choice of the intermediate reference
spheres, but their sum does not. An intermediate image at infinity is
referred to a plane, an intermediate pupil at infinity to a sphere through
the vertex of the surface.

The coefficients are not evaluated from closed formulas but from real rays:
W of every space is traced on a grid of fields H <= s and pupil points rho
<= s (s = ``scale``) and fitted with all rotationally invariant polynomials
of H**2, rho**2 and H rho cos(theta) up to the tenth order in the
wavefront; the terms of order 2j are divided by s**(2j). This gives the
Taylor coefficients (derivatives at H = rho = 0) up to the higher order
terms that the fit cannot separate, which shrink with s (relative error
about s**6 for the sixth order terms). The second order terms W020, W111
are zero up to rounding (they are reported as a check).

Centred systems only (no coordinate breaks, decentres or tilts).

Units: lengths and wavelengths in mm, unless a name ends in _nm.

References
----------
H. H. Hopkins, "Wave Theory of Aberrations", Clarendon Press (1950)
(surface contributions to the wave aberration).
J. Sasian, "Theory of sixth-order wave aberrations", Appl. Opt. 49, D69
(2010), and "Introduction to Aberrations in Optical Imaging Systems",
Cambridge University Press (2013), ch. 13 (the nine sixth order terms and
their names; intrinsic and extrinsic contributions).
H. A. Buchdahl, "Optical Aberration Coefficients", Oxford University Press
(1954) (the fifth order ray aberration coefficients).
"""

from collections import namedtuple

import numpy as np

__all__ = ["FifthOrder", "fifth_order", "FOURTH_ORDER_TERMS", "SIXTH_ORDER_TERMS"]

#: Names of the fourth order (Seidel) and sixth order wavefront terms, and
#: their exponents (i, j, k) of H**2, rho**2 and H rho cos(theta).
FOURTH_ORDER_TERMS = ("W040", "W131", "W222", "W220", "W311")
SIXTH_ORDER_TERMS = ("W060", "W151", "W242", "W240", "W333", "W331", "W422", "W420", "W511")
_EXPONENTS = {
    "W020": (0, 1, 0), "W111": (0, 0, 1),
    "W040": (0, 2, 0), "W131": (0, 1, 1), "W222": (0, 0, 2), "W220": (1, 1, 0),
    "W311": (1, 0, 1),
    "W060": (0, 3, 0), "W151": (0, 2, 1), "W242": (0, 1, 2), "W240": (1, 2, 0),
    "W333": (0, 0, 3), "W331": (1, 1, 1), "W422": (1, 0, 2), "W420": (2, 1, 0),
    "W511": (2, 0, 1),
}

FifthOrder = namedtuple("FifthOrder", ["W", "total", "W4", "total4", "W2", "names", "names4",
                                       "residual"])
FifthOrder.__doc__ = """Sixth order wavefront (fifth order ray) aberration
coefficients, see `fifth_order()`.

Attributes
----------
W : (S, 9) array, the contributions of the surfaces in waves, columns
    W060, W151, W242, W240, W333, W331, W422, W420, W511 (`names`)
total : (9,) array, their sums, the sixth order aberration of the system
W4 : (S, 5) array, the fourth order terms W040, W131, W222, W220, W311
    (`names4`) of the same fits; equal to `raytrace.Seidel.W` up to the
    accuracy of the fit
total4 : (5,) array, their sums
W2 : (S, 2) array, the second order terms W020, W111 of the fits (zero up
    to rounding: a check)
names, names4 : the column names
residual : (S,) array, RMS residual of the fit of each surface in waves
"""


def _monomials(max_degree):
    """Exponents (i, j, k) of a**i b**j c**k with 1 <= i + j + k <= max_degree
    and j + k > 0 (a = H**2, b = rho**2, c = H rho cos(theta))."""

    out = []
    for d in range(1, max_degree + 1):
        for i in range(d + 1):
            for j in range(d - i + 1):
                k = d - i - j
                if j + k > 0:
                    out.append((i, j, k))

    return out


def _space_references(system, H):
    """Per space behind each surface: (kind, centre, anchor) of the reference
    sphere for the field fraction H, in global coordinates (y-z plane).

    kind "sphere": centre C and a point E it passes through; kind "plane":
    a point E and the normal m.
    """

    (y_m, u_m), (y_c, u_c) = system._paraxial_rays()
    ym, um = system._paraxial_trace(y_m, u_m)
    yc, uc = system._paraxial_trace(y_c, u_c)
    vz = system.vertex_z
    size = max(np.sum(np.abs([s.thickness for s in system.surfaces])), 1.0)
    refs = []
    for i in range(len(system.surfaces)):
        z_E = vz[i] - yc[i]/uc[i] if uc[i] != 0 and abs(yc[i]/uc[i]) < 1e8*size else None
        E = np.array([0.0, 0.0, vz[i] if z_E is None else z_E])
        if um[i] != 0 and abs(ym[i]/um[i]) < 1e8*size:
            z_P = vz[i] - ym[i]/um[i]
            C = np.array([0.0, H*(yc[i] + uc[i]*(z_P - vz[i])), z_P])
            refs.append(("sphere", C, E))
        else:
            m = np.array([0.0, H*uc[i], 1.0])
            refs.append(("plane", m/np.linalg.norm(m), E))

    return refs


def _path_to_reference(Q, d, opl, n, ref):
    """Optical path of the rays (points Q, directions d, path opl so far, in a
    medium of index n) extended to the reference surface."""

    kind, a, E = ref
    if kind == "plane":
        with np.errstate(invalid="ignore", divide="ignore"):
            t = ((E - Q) @ a)/(d @ a)
        return opl + n*t
    C = a
    R2 = np.sum((E - C)**2)
    w = Q - C
    wd = np.sum(w*d, axis=-1)
    with np.errstate(invalid="ignore"):
        root = np.sqrt(wd**2 - np.sum(w*w, axis=-1) + R2)
    t1, t2 = -wd + root, -wd - root
    # the intersection on the side of the sphere where the pupil point lies
    side = E - C
    X1 = Q + t1[:, None]*d
    t = np.where((X1 - C) @ side >= 0, t1, t2)

    return opl + n*t


def fifth_order(system, field=None, scale=0.3, n_field=7, n_rho=8, n_theta=12, max_order=10):
    """Fourth and sixth order wavefront coefficients of the surfaces of a
    centred system, see `FifthOrder` and the module docstring.

    Parameters
    ----------
    system : raytrace.System
        Centred (no coordinate breaks).
    field : number, optional
        The field that H = 1 stands for (angle in radians or object height,
        y direction; default: the maximum field). Coefficients at another
        field follow from W_ijk ~ H**i.
    scale : number, optional
        Fraction s of the field and the pupil that the fit samples (see the
        module docstring); smaller s: closer to the Taylor coefficients, but
        smaller path differences to fit.
    n_field, n_rho, n_theta : int, optional
        Samples in H, rho and theta (theta in [0, pi]: the wavefront is
        symmetric about the y-z plane).
    max_order : int, optional
        Highest order of the wavefront polynomial fitted (even, >= 6).

    Returns
    -------
    FifthOrder
    """

    from .raytrace import CoordinateBreak, _field_xy

    if any(isinstance(s, CoordinateBreak) or any(getattr(s, "decenter", (0, 0)))
           or any(getattr(s, "tilt", (0, 0, 0))) for s in system.surfaces):
        raise NotImplementedError("fifth_order() needs a centred system.")
    field = _field_xy(system.max_field if field is None else field)[1]
    if field == 0:
        raise ValueError("Needs a field (the system has max_field = 0).")
    if max_order < 6 or max_order % 2:
        raise ValueError("max_order must be even and at least 6.")
    sys1 = system.copy()
    sys1.max_field = field
    sys1.ray_aiming = False

    H_all = scale*np.linspace(0.0, 1.0, n_field)
    rho = scale*np.linspace(0.0, 1.0, n_rho + 1)[1:]
    theta = np.linspace(0.0, np.pi, n_theta)
    RHO, TH = np.meshgrid(rho, theta)
    px, py = (RHO*np.sin(TH)).ravel(), (RHO*np.cos(TH)).ravel()
    n_surf = len(sys1.surfaces)
    n_abs = np.abs(sys1.n)
    W_rows, X_rows = [], []
    for H in H_all:
        if sys1.infinite_object:
            f = np.arctan(H*np.tan(field))   # chief ray slope linear in H
        else:
            f = H*field
        rays = sys1.rays(f, px, py, aim=False)
        chief = sys1.rays(f, 0.0, 0.0, aim=False)
        b = sys1.trace(rays, clip=False)
        bc = sys1.trace(chief, clip=False)
        refs = _space_references(sys1, H)
        W = np.zeros((n_surf, len(px)))
        for i in range(n_surf):
            Q, d, opl = b.points[i + 1], b.directions[i + 1], b.opl[i + 1]
            o_r = _path_to_reference(Q, d, opl, n_abs[i + 1], refs[i])
            o_c = _path_to_reference(bc.points[i + 1], bc.directions[i + 1], bc.opl[i + 1],
                                     n_abs[i + 1], refs[i])
            W[i] = o_r - o_c
        W_rows.append(W)
        X_rows.append(np.stack([np.full_like(px, H), RHO.ravel(), np.cos(TH).ravel()], axis=-1))
    W = np.concatenate(W_rows, axis=1)                    # (S, N): cumulative W_k
    X = np.concatenate(X_rows, axis=0)
    if not np.all(np.isfinite(W)):
        raise ValueError("Rays were lost; try a smaller scale.")
    dW = np.diff(np.vstack([np.zeros((1, W.shape[1])), W]), axis=0)/sys1.wavelength

    Hs, r, ct = X[:, 0]/scale, X[:, 1]/scale, X[:, 2]
    a, bb, c = Hs**2, r**2, Hs*r*ct
    mons = _monomials(max_order//2)
    A = np.stack([a**i*bb**j*c**k for i, j, k in mons], axis=-1)
    # scaled coordinates: a coefficient of order 2d is divided by scale**(2d)
    coef, *_ = np.linalg.lstsq(A, dW.T, rcond=None)      # (M, S)
    resid = np.sqrt(np.mean((A @ coef - dW.T)**2, axis=0))
    index = {m: q for q, m in enumerate(mons)}

    def pick(names):
        return np.stack([coef[index[_EXPONENTS[nm]]]/scale**(2*sum(_EXPONENTS[nm]))
                         for nm in names], axis=-1)

    W6, W4 = pick(SIXTH_ORDER_TERMS), pick(FOURTH_ORDER_TERMS)
    W2 = pick(("W020", "W111"))

    return FifthOrder(W6, W6.sum(axis=0), W4, W4.sum(axis=0), W2, SIXTH_ORDER_TERMS,
                      FOURTH_ORDER_TERMS, resid)
