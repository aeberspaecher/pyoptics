"""Simultaneous multiple surface (SMS) design of two rotationally symmetric surfaces.

The SMS method of Miñano, Benítez and co-workers constructs optical
surfaces point by point instead of optimizing them. Two surfaces are
designed together so that two given incoming wavefronts are turned exactly
into two given outgoing wavefronts. In imaging, the wavefronts are the
spherical waves of two object points and of their image points (or plane
waves for an object or image at infinity): the two points are imaged
without any aberration, and points in between nearly so.

This module does the meridional (2D) construction for rotationally
symmetric systems. The two designed surfaces S1 and S2 may be separated by
fixed surfaces (e.g. the other surfaces of the lenses in between); the
object and image spaces are homogeneous. The wavefront pairs are those of
an off-axis point A and its mirror image B (y -> -y), so the result is
symmetric about the axis.

Construction
------------
All rays of pair A carry the same optical path L from the source to the
target, and so do those of pair B (the same L by symmetry). With a point
P on S1 and the normal there, the ray of A through P is refracted, passes
the fixed surfaces and meets S2 at the point Q where its optical path
reaches L; the normal at Q follows from the direction to the target of A
(Snell's law backwards). The ray of B that leaves Q towards the target of
B, traced backwards, gives the next point of S1 in the same way. The
alternation (the *SMS chain*) walks outwards over both surfaces:
P0 -> Q0 -> P1 -> Q1 -> ...

The chain starts at the vertex P0 of S1 (normal along the axis); its ray
of A meets S2 at Q0, at the height r0. By symmetry the ray of B through P0
meets S2 at the mirror point of Q0, so the part of S2 between -r0 and r0 is
free: the *seed*. Here it is z2 + c2 r**2/2 + b r**4 with the vertex
curvature c2 of a start system and b such that the seed has the normal of
Q0 at Q0. Every seed point spawns its own chain (rays of B back to S1, rays
of A forward to S2, ...), and the chains together fill both surfaces
without gaps or overlaps (*skinning*). The optical path L is the one for
which the seed passes through Q0 (bisection). The vertex curvature of S1
is not imposed; with c2 from a start system it comes out close to that of
the start, so the first order properties of the start stay nearly the same.

The surfaces are continuous in slope; their curvature jumps slightly at
the ends of the links (the seed meets Q0 with the right normal but not with
the curvature of the continuation). The points and normals of both
surfaces are interpolated (cubic Hermite in r): `SMSDesign.profile_surface()`
traces that interpolation directly, `SMSDesign.surface()` fits it with
Forbes Q-bfs polynomials, which `raytrace` (and `lens_optimization`) treat
like any other asphere.

The construction is two dimensional: the meridional rays of the two design
points are perfect, the sagittal rays are not (astigmatism at the design
points remains, and the Petzval sum stays nearly that of the start).

Coordinates are (z, y) in the meridional plane, z along the axis.

References
----------
P. Benítez, J. C. Miñano et al., "Simultaneous multiple surface optical
design method in three dimensions", Opt. Eng. 43, 1489-1502 (2004).

J. C. Miñano, P. Benítez, W. Lin, J. Infante, F. Muñoz and A. Santamaría,
"An application of the SMS method for imaging designs", Opt. Express 17,
24036-24044 (2009).

R. Winston, J. C. Miñano and P. Benítez, "Nonimaging Optics", Elsevier
(2005), the chapters on the SMS method.
"""

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from . import qaspheres, raytrace
from .utils import keyword_options


def _unit(v):
    return v/np.linalg.norm(v, axis=-1, keepdims=True)


def _orient(N):
    """Normals pointing into +z."""

    return N*np.where(N[..., :1] < 0, -1.0, 1.0)


def refract(d, N, n1, n2):
    """Refract unit directions d (..., 2) at unit normals N from index n1 to n2
    (NaN under total internal reflection)."""

    cos_i = np.sum(d*N, axis=-1, keepdims=True)
    N = N*np.sign(cos_i)
    cos_i = np.abs(cos_i)
    mu = n1/n2
    with np.errstate(invalid="ignore"):
        cos_t = np.sqrt(1 - mu**2*(1 - cos_i**2))

    return mu*d + (cos_t - mu*cos_i)*N


def normal_between(d_in, d_out, n_in, n_out):
    """Unit normal (into +z) of the surface that refracts d_in (index n_in)
    into d_out (index n_out): parallel to n_in d_in - n_out d_out."""

    return _orient(_unit(n_in*d_in - n_out*d_out))


class Wavefront:
    """Spherical or plane wavefront in a homogeneous medium.

    Parameters
    ----------
    point : (z, y), optional
        Centre of a spherical wave: the source of an incoming wave or the
        focus of an outgoing one (real points only).
    angle : number, optional
        Instead of a point: direction of a plane wave, the angle of its rays
        with the axis in radians (positive: rays rising, +y).
    n : number, optional
        Refractive index of the medium.
    """

    def __init__(self, point=None, angle=None, n=1.0):
        if (point is None) == (angle is None):
            raise ValueError("Give either a point or an angle.")
        self.point = None if point is None else np.asarray(point, dtype=float)
        self.angle = None if angle is None else float(angle)
        self.n = float(n)

    def __repr__(self):
        where = ("point=({:.6g}, {:.6g})".format(*self.point) if self.point is not None
                 else "angle={:.6g}".format(self.angle))
        return "Wavefront({}, n={})".format(where, self.n)

    def mirrored(self):
        """The wavefront of the mirror point (y -> -y)."""

        if self.point is not None:
            return Wavefront(point=self.point*[1, -1], n=self.n)
        return Wavefront(angle=-self.angle, n=self.n)

    @property
    def _k(self):
        return np.array([np.cos(self.angle), np.sin(self.angle)])

    def direction_from(self, P):
        """Direction of the rays of an incoming wave at the points P (N, 2)."""

        if self.point is None:
            return np.broadcast_to(self._k, np.shape(P)).copy()
        return _unit(P - self.point)

    def direction_to(self, P):
        """Direction of the rays of an outgoing wave at the points P."""

        if self.point is None:
            return np.broadcast_to(self._k, np.shape(P)).copy()
        return _unit(self.point - P)

    def opl_from(self, P):
        """Optical path from the source (or a plane through the origin normal
        to the rays) to P."""

        if self.point is None:
            return self.n*(P @ self._k)
        return self.n*np.linalg.norm(P - self.point, axis=-1)

    def opl_to(self, P):
        """Optical path from P to the focus (or to a plane through the origin
        normal to the rays)."""

        if self.point is None:
            return -self.n*(P @ self._k)
        return self.n*np.linalg.norm(self.point - P, axis=-1)

    def solve(self, X, d, n, R, outgoing):
        """Distance s >= 0 along the lines X + s d (index n) at which
        n s + opl(X + s d) = R, with opl = opl_to (outgoing) or opl_from.

        Parameters
        ----------
        X, d : (N, 2) arrays
            Points and unit directions of the lines.
        n : number
            Index along the lines.
        R : (N,) array
            Optical path to spend.
        outgoing : bool
            Whether the wave is the outgoing (target) one.

        Returns
        -------
        s : (N,) array, NaN where there is no solution.
        """

        if self.point is None:
            sign = -1.0 if outgoing else 1.0
            k = self._k
            with np.errstate(invalid="ignore", divide="ignore"):
                s = (R - sign*self.n*(X @ k))/(n + sign*self.n*(d @ k))
            return np.where(s >= -1e-9, s, np.nan)
        W = X - self.point
        nw2 = self.n**2
        a = nw2 - n**2
        b = 2*(nw2*np.sum(W*d, axis=-1) + n*R)
        c = nw2*np.sum(W*W, axis=-1) - R**2
        with np.errstate(invalid="ignore", divide="ignore"):
            if abs(a) < 1e-14:
                roots = [-c/b]
            else:
                D = np.sqrt(b**2 - 4*a*c)
                roots = [(-b - D)/(2*a), (-b + D)/(2*a)]
        best = np.full(np.shape(R), np.nan)
        for s in roots:
            ok = (s >= -1e-9) & (R - n*s >= -1e-9)
            best = np.where(ok & ~(best <= s), s, best)

        return best


class FixedSurfaces:
    """Fixed surfaces between S1 and S2.

    Parameters
    ----------
    surfaces : sequence of raytrace.Surface
        The surfaces (centred, not displaced) in the order the light meets them.
    z : sequence of numbers
        Vertex positions.
    n : sequence of numbers
        Indices of the media, one more than surfaces: n[0] behind S1,
        n[-1] in front of S2.
    """

    def __init__(self, surfaces=(), z=(), n=(1.0,)):
        self.surfaces = list(surfaces)
        self.z = [float(v) for v in z]
        self.n = [float(v) for v in n]
        if len(self.z) != len(self.surfaces) or len(self.n) != len(self.surfaces) + 1:
            raise ValueError("One vertex position per surface and one index more than surfaces.")
        if any(getattr(s, "displaced", False) for s in self.surfaces):
            raise ValueError("The fixed surfaces must be centred.")

    @staticmethod
    def _to3(P):
        return np.stack([np.zeros(len(P)), P[:, 1], P[:, 0]], axis=-1)

    def _pass(self, P, d, order):
        """Propagate the lines P + s d through the surfaces in `order`; the
        returned direction is that of travel, the path is optical."""

        P3, d3 = self._to3(P), self._to3(d)
        opl = np.zeros(len(P))
        for i in order:
            s, zv = self.surfaces[i], self.z[i]
            n_in, n_out = (self.n[i], self.n[i + 1]) if order[0] == 0 else (self.n[i + 1], self.n[i])
            local = P3 - [0.0, 0.0, zv]
            t = s.intersect(local, d3)
            Q = local + t[:, None]*d3
            opl = opl + n_in*t
            d3 = s.deflect(Q, d3, n_in, n_out)[0]
            P3 = Q + [0.0, 0.0, zv]
        return P3[:, [2, 1]], d3[:, [2, 1]], opl

    def forward(self, P, d):
        """Rays leaving S1 at P in the direction d: their points on the last
        fixed surface, the directions in front of S2 and the optical path
        from P."""

        if not self.surfaces:
            return P, d, np.zeros(len(P))
        return self._pass(P, d, list(range(len(self.surfaces))))

    def backward(self, Q, d):
        """Rays arriving at S2 at Q with the direction d (of travel):
        their points on the first fixed surface, their directions (of travel)
        behind S1 and the optical path to Q."""

        if not self.surfaces:
            return Q, d, np.zeros(len(Q))
        X, back, opl = self._pass(Q, -d, list(range(len(self.surfaces)))[::-1])
        return X, -back, opl


class SMSDesign:
    """Two surfaces from the SMS construction (see the module docstring).

    Parameters
    ----------
    source, target : Wavefront
        Incoming wavefront in object space and outgoing one in image space
        of the off-axis point A; those of B are their mirror images.
    n_object, n1, n2, n_image : numbers
        Indices of object space, behind S1, in front of S2 and of image
        space (n1 and n2 are those of `fixed` if given).
    z1, z2 : numbers
        Vertex positions of S1 and S2.
    c2 : number
        Vertex curvature of S2 (that of the seed). The vertex curvature of
        S1 follows (attribute c1); with c2 from a start system it comes out
        close to that of the start, so the first order properties stay
        nearly those of the start.
    fixed : FixedSurfaces, optional
        Surfaces between S1 and S2 (none: S2 follows S1 in the medium n1 = n2).
    r_max : number, optional
        Height up to which both surfaces are constructed (default: until
        the chains fail or `links` links are done).
    n_seed : int, optional
        Number of seed points on each half of the seed.
    links : int, optional
        Largest number of links of the chain.

    Attributes
    ----------
    L : number
        Optical path from the source to the target of A (and of B).
    r1, z1s, slope1 : arrays
        Height, sag (z - z1) and dz/dr of the points of S1, sorted by r.
    r2, z2s, slope2 : arrays
        The same for S2 (relative to z2).
    chain : (K, 2) array
        The first chain P0, Q0, P1, Q1, ... as (z, y) (for plots).
    seed : dict
        The seed polynomial z2 + c2 r**2/2 + b r**4 on S2 up to
        r0 = ``|y(Q0)|``.
    """

    @keyword_options
    def __init__(self, source, target, n_object, n1, n2, n_image, z1, z2, c2, *, fixed=None,
                 r_max=None, n_seed=100, links=60):
        self.A, self.Ap = source, target
        self.B, self.Bp = source.mirrored(), target.mirrored()
        self.n_object, self.n1, self.n2, self.n_image = (float(v) for v in
                                                          (n_object, n1, n2, n_image))
        if fixed is None:
            if self.n1 != self.n2:
                raise ValueError("Without fixed surfaces between them, n1 and n2 are one medium.")
            fixed = FixedSurfaces(n=(self.n1,))
        elif fixed.n[0] != self.n1 or fixed.n[-1] != self.n2:
            raise ValueError("n1 and n2 must be the first and last index of the fixed surfaces.")
        self.fixed = fixed
        self.z1, self.z2 = float(z1), float(z2)
        self.c2 = float(c2)
        self.r_max = r_max
        self.n_seed = n_seed
        self.links = links
        self.L = self._find_L()
        self._build()

    @classmethod
    def from_system(cls, system, first, second, field, **kwargs):
        """SMS design of two surfaces of a centred system that keeps its
        first order properties.

        The design points are the object points at +-field (or the plane
        waves at +-field for an object at infinity) and their paraxial
        images in the image plane of the system; the vertex positions and
        curvatures of the two surfaces, the surfaces between them and all
        media are those of the system. Object and image space must be
        homogeneous: `first` is the first surface that changes the medium,
        no surface behind `second` does (a stop or dummy surfaces may be
        there).

        Parameters
        ----------
        system : raytrace.System
            Start system (finite image distance).
        first, second : int
            Indices of S1 and S2.
        field : number
            Object height (or field angle in radians for an object at
            infinity) of the design point A.
        **kwargs
            Passed on (r_max, n_seed, links).

        Returns
        -------
        SMSDesign
        """

        S = system.surfaces
        n = system.n
        if system.tilted or any(s.mirror for s in S):
            raise ValueError("Only centred refracting systems.")
        if any(s.changes_medium and n[i + 1] != n[i] for i, s in enumerate(S[:first])):
            raise ValueError("Surfaces in front of S1 must not change the medium.")
        if any(s.changes_medium and n[i + 1] != n[i] for i, s in enumerate(S[second + 1:],
                                                                         second + 1)):
            raise ValueError("Surfaces behind S2 must not change the medium.")
        p = system.paraxial()
        z0 = 0.0 if system.infinite_object else system.object_distance
        zv = z0 + np.asarray(system.vertex_z)
        z_image = z0 + system.image_z
        if system.infinite_object:
            source = Wavefront(angle=field, n=n[0])
        else:
            source = Wavefront(point=(0.0, field), n=n[0])
        y_image = p.image_height*field/system.max_field if system.max_field else None
        if y_image is None or not np.isfinite(z_image):
            raise ValueError("The system needs a finite image and a maximum field.")
        target = Wavefront(point=(z_image, y_image), n=n[-1])
        between = [i for i in range(first + 1, second) if S[i].changes_medium or S[i].c != 0
                   or S[i].aspheric]
        fixed = FixedSurfaces([S[i] for i in between], [zv[i] for i in between],
                              [n[first + 1]] + [n[i + 1] for i in between])

        return cls(source, target, n[first], n[first + 1], n[second], n[second + 1], zv[first],
                   zv[second], S[second].c, fixed=fixed, **kwargs)

    # the two steps of the chain:
    def _forward(self, P, N, src, tgt, L):
        """From points P with normals N on S1, the points and normals on S2
        reached by the rays of the pair (src, tgt)."""

        d0 = src.direction_from(P)
        c0 = src.opl_from(P)
        d1 = refract(d0, N, self.n_object, self.n1)
        X, d2, c1 = self.fixed.forward(P, d1)
        s = tgt.solve(X, d2, self.n2, L - c0 - c1, outgoing=True)
        Q = X + s[:, None]*d2
        NQ = normal_between(d2, tgt.direction_to(Q), self.n2, self.n_image)
        return Q, NQ

    def _backward(self, Q, N, src, tgt, L):
        """From points Q with normals N on S2, the points and normals on S1
        of the rays of (src, tgt) that pass Q."""

        e3 = tgt.direction_to(Q)
        c3 = tgt.opl_to(Q)
        e2 = -refract(-e3, N, self.n_image, self.n2)
        X, e1, c2 = self.fixed.backward(Q, e2)
        s = src.solve(X, -e1, self.n1, L - c3 - c2, outgoing=False)
        P = X - s[:, None]*e1
        NP = normal_between(src.direction_from(P), e1, self.n_object, self.n1)
        return P, NP

    def _seed(self, L):
        """The first link P0 -> Q0 and the seed polynomial
        z2 + c2 r**2/2 + b r**4 on S2 through Q0 and its mirror image with
        the normal of Q0 at Q0; mismatch is the height error at Q0 (zero for
        the right L)."""

        P0 = np.array([[self.z1, 0.0]])
        Q0, NQ0 = self._forward(P0, np.array([[1.0, 0.0]]), self.A, self.Ap, L)
        r0 = abs(Q0[0, 1])
        if not np.isfinite(r0) or r0 == 0:
            return None
        slope0 = -NQ0[0, 1]/NQ0[0, 0]*np.sign(Q0[0, 1])
        b = (slope0 - self.c2*r0)/(4*r0**3)
        mismatch = self.z2 + self.c2*r0**2/2 + b*r0**4 - Q0[0, 0]
        return dict(P0=P0[0], Q0=Q0[0], r0=r0, b=b, mismatch=mismatch)

    def _seed_points(self, seed, r=None):
        if r is None:
            r = seed["r0"]*np.linspace(-1, 1, 2*self.n_seed + 1)
        z = self.z2 + self.c2*r**2/2 + seed["b"]*r**4
        slope = self.c2*r + 4*seed["b"]*r**3
        N = _orient(_unit(np.stack([np.ones_like(r), -slope], axis=-1)))
        return np.stack([z, r], axis=-1), N

    def _mismatch(self, L):
        seed = self._seed(L)
        return np.nan if seed is None else seed["mismatch"]

    def _find_L(self):
        """L for which the seed meets Q0 (bracketed bisection)."""

        P0 = np.array([[self.z1, 0.0]])
        guess = (self.A.opl_from(P0)[0] + self.n1*(self.z2 - self.z1)
                 + self.Ap.opl_to(np.array([[self.z2, 0.0]]))[0])
        scale = max(abs(self.z2 - self.z1), 1e-3*abs(guess))
        for span in (1.0, 4.0, 16.0):
            Ls = guess + span*scale*np.linspace(-1.0, 1.0, 401)
            f = np.array([self._mismatch(L) for L in Ls])
            ok = np.isfinite(f)
            k = np.where(ok[:-1] & ok[1:] & (np.sign(f[:-1]) != np.sign(f[1:])))[0]
            if len(k):
                break
        else:
            raise ValueError("No optical path L lets the seed meet the chain; check the layout.")
        k = k[np.argmin(abs(Ls[k] - guess))]
        lo, hi, flo = Ls[k], Ls[k + 1], f[k]
        for _ in range(200):
            mid = 0.5*(lo + hi)
            fm = self._mismatch(mid)
            if not np.isfinite(fm):
                raise ValueError("The SMS chain fails inside the bracket of L.")
            if np.sign(fm) == np.sign(flo):
                lo, flo = mid, fm
            else:
                hi = mid
            if hi - lo < 4e-16*abs(mid):
                break
        return 0.5*(lo + hi)

    @property
    def c1(self):
        """Vertex curvature of S1 that the construction gives (from the
        points next to the vertex)."""

        k = self.slope1[1:6]/self.r1[1:6]
        return k[0] - (k[1] - k[0])*self.r1[1]/(self.r1[2] - self.r1[1])

    def _build(self):
        L = self.L
        seed = self._seed(L)
        self.seed = seed
        Q, NQ = self._seed_points(seed)
        pts1, pts2 = [], [(Q, NQ)]
        # the first chain, for plots (P0, Q0, P1, ...):
        cq, cnq = self._seed_points(seed, np.array([seed["Q0"][1]]))
        chain = [seed["P0"], seed["Q0"]]
        r_lim = np.inf if self.r_max is None else self.r_max
        for _ in range(self.links):
            P, NP = self._backward(Q, NQ, self.B, self.Bp, L)
            cp, cnp = self._backward(cq, cnq, self.B, self.Bp, L)
            ok = np.isfinite(P).all(axis=1) & np.isfinite(NP).all(axis=1)
            if not ok.any():
                break
            P, NP = P[ok], NP[ok]
            pts1.append((P, NP))
            if np.isfinite(cp).all():
                chain.append(cp[0])
            Q, NQ = self._forward(P, NP, self.A, self.Ap, L)
            cq, cnq = self._forward(cp, cnp, self.A, self.Ap, L)
            ok = np.isfinite(Q).all(axis=1) & np.isfinite(NQ).all(axis=1)
            if not ok.any():
                break
            Q, NQ = Q[ok], NQ[ok]
            pts2.append((Q, NQ))
            if np.isfinite(cq).all():
                chain.append(cq[0])
            if np.min(abs(P[:, 1])) > r_lim and np.min(abs(Q[:, 1])) > r_lim:
                break
        self.chain = np.array(chain)
        self.r1, self.z1s, self.slope1 = self._profile(pts1, self.z1)
        self.r2, self.z2s, self.slope2 = self._profile(pts2, self.z2)

    @staticmethod
    def _profile(pts, z_vertex):
        P = np.concatenate([p for p, _ in pts])
        N = np.concatenate([n for _, n in pts])
        r = np.abs(P[:, 1])
        slope = -N[:, 1]/N[:, 0]*np.sign(P[:, 1])
        o = np.argsort(r)
        r, z, slope = r[o], P[o, 0] - z_vertex, slope[o]
        tol = 1e-9*max(r[-1], 1.0)
        keep = np.concatenate([[True], np.diff(r) > tol]) & (r > tol)
        # the vertex, where the surface is normal to the axis:
        return np.r_[0.0, r[keep]], np.r_[0.0, z[keep]], np.r_[0.0, slope[keep]]

    def sag(self, surface, r):
        """Sag (z - vertex) of surface 1 or 2 at the heights r (cubic Hermite
        interpolation of the points and slopes; NaN beyond the points)."""

        rr, z, s = ((self.r1, self.z1s, self.slope1) if surface == 1 else
                    (self.r2, self.z2s, self.slope2))
        spline = CubicHermiteSpline(rr, z, s, extrapolate=False)
        return spline(np.abs(np.asarray(r, dtype=float)))

    def max_height(self, surface):
        """Height up to which the points of surface 1 or 2 reach."""

        return (self.r1 if surface == 1 else self.r2)[-1]

    def surface(self, surface, norm_radius=None, n_terms=14, **kwargs):
        """Q-bfs fit of surface 1 or 2 (`qaspheres.fit_qbfs`).

        Parameters
        ----------
        surface : {1, 2}
        norm_radius : number, optional
            Normalization radius (default: the height of the points).
        n_terms : int, optional
            Number of Q-bfs terms.
        **kwargs
            Attributes to set on the surface (thickness, material, n_after,
            semi_diameter, label, ...).

        Returns
        -------
        qaspheres.QbfsSurface
        """

        top = self.max_height(surface)
        rn = top if norm_radius is None else norm_radius
        if rn > top*(1 + 1e-12):
            raise ValueError("norm_radius beyond the constructed points ({:.4g}).".format(top))
        s = qaspheres.fit_qbfs(lambda r: self.sag(surface, np.minimum(r, top)), rn, n_terms)
        for k, v in kwargs.items():
            setattr(s, k, v)
        return s

    def profile_surface(self, surface, **kwargs):
        """Surface that traces the constructed profile itself (the cubic
        Hermite interpolation of the points and normals, no fit), e.g. to
        separate the error of a fit from that of the construction. Rays
        beyond the points are lost (NaN).

        Parameters
        ----------
        surface : {1, 2}
        **kwargs
            Passed on to `raytrace.Surface` (thickness, material, n_after,
            semi_diameter, label, ...).

        Returns
        -------
        ProfileSurface
        """

        rr, z, s = ((self.r1, self.z1s, self.slope1) if surface == 1 else
                    (self.r2, self.z2s, self.slope2))
        return ProfileSurface(rr, z, s, **kwargs)


class ProfileSurface(raytrace.Surface):
    """Rotationally symmetric surface given by heights, sags and slopes
    (cubic Hermite interpolation in r), traced by Newton's method.

    Parameters
    ----------
    r, z, slope : arrays
        Increasing heights from 0, sags (z(0) = 0) and dz/dr.
    **kwargs
        Passed on to `raytrace.Surface`; the vertex curvature (for the
        paraxial data) is that of the profile.
    """

    def __init__(self, r, z, slope, **kwargs):
        r, z, slope = (np.asarray(v, dtype=float) for v in (r, z, slope))
        k = slope[1:4]/r[1:4]
        c = k[0] - (k[1] - k[0])*r[1]/(r[2] - r[1])
        kwargs.pop("R", None)
        super().__init__(1/c if c else np.inf, **kwargs)
        self.profile = (r, z, slope)
        self._spline = CubicHermiteSpline(r, z, slope, extrapolate=False)
        self._dspline = self._spline.derivative()

    def __repr__(self):
        return "ProfileSurface({} points to r = {:.6g}, thickness={})".format(
            len(self.profile[0]), self.profile[0][-1], self.thickness)

    def fourth_order_departure(self):
        r, z, _ = self.profile
        # z ~ c r^2/2 + a4 r^4 near the vertex: the departure from the sphere
        # (whose r^4 term is c^3 r^4/8) from the first points:
        j = slice(1, 6)
        a4 = np.polyfit(r[j]**2, (z[j] - self.c*r[j]**2/2)/r[j]**2, 1)[0]
        return a4 - self.c**3/8

    def sag(self, r2):
        r = np.sqrt(np.asarray(r2, dtype=float))
        return self._spline(r)

    def _slope_over_r(self, r2):
        r = np.sqrt(np.asarray(r2, dtype=float))
        with np.errstate(invalid="ignore", divide="ignore"):
            out = self._dspline(r)/r
        return np.where(r > 0, out, self.c)

    def intersect(self, P, d):
        x, y, z = P.T
        dx, dy, dz = d.T
        with np.errstate(invalid="ignore", divide="ignore"):
            t = -z/dz
        for _ in range(60):
            Q = P + t[:, None]*d
            r2 = Q[:, 0]**2 + Q[:, 1]**2
            G = Q[:, 2] - self.sag(r2)
            dG = dz - self._slope_over_r(r2)*(Q[:, 0]*dx + Q[:, 1]*dy)
            with np.errstate(invalid="ignore", divide="ignore"):
                step = G/dG
            t = t - step
            with np.errstate(invalid="ignore"):
                if np.all(~np.isfinite(step) | (np.abs(step) < 1e-14*(1 + np.abs(t)))):
                    break
        return t
