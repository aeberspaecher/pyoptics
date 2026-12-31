"""Change of the wavefront of a lens by small errors, from the rays of the
nominal lens alone.

Fermat's principle makes the optical path of a ray stationary against small
moves of the points where it is refracted. A small change of the lens
therefore changes the path by what happens along the unperturbed ray:

- a surface that moves by delta at the point where the ray hits it adds
  (n d - n' d') . delta (d, d': ray directions in front of and behind the
  surface; the bracket is parallel to the normal). Decentre, tilt, wedge,
  thickness, power and figure errors are all displacements of a surface;
- an index change dn adds dn times the length of the ray in the medium.

The wavefront refers to the image point of the chief ray, which moves too.
Its lateral shift is the slope of the path change at the chief ray, its
axial shift that of the image plane.

One trace of the nominal lens serves all errors, where `ray_derivatives`
follows each of them through the whole lens. For a lithography lens with
hundreds of errors this takes seconds instead of minutes
(`tolerancing.ToleranceAnalysis` with ``jac="paths"``). Left out are the
products of the errors with the aberrations of the nominal lens (its wavefront
moves with the beam across the exit pupil), so the method is meant for well
corrected lenses; it does not give ray positions (spots, distortion).

References
----------
H. H. Hopkins and H. J. Tiziani, "A theoretical and experimental study of lens
centring errors and their influence on optical image quality," Br. J. Appl.
Phys. 17, 33-54 (1966).
M. Rimmer, "Analysis of perturbed lens systems," Appl. Opt. 9, 533-537 (1970).
"""

import numpy as np

from . import raytrace as rt
from .ray_derivatives import _FRAME, _IGNORED, _INDEX, _SYSTEM_OK, _differs, _public, _sag_gradient

__all__ = ["PathDerivatives"]

_PUPIL_STEP = 0.01  # rays next to the chief ray that give the slope there


def _supported(surface):
    """Refracting or reflecting surfaces with a sag, without a phase."""

    from .ray_derivatives import _shape_types
    types = _shape_types()

    return type(surface) in types or (isinstance(surface, rt.ZernikeSurface) and isinstance(surface, types))


class PathDerivatives:
    """Rays of a nominal lens, prepared for the path changes by small errors.

    Parameters
    ----------
    system : raytrace.System
    fields : sequence
        Field points as in `raytrace.System.rays()`.
    px, py : arrays
        Pupil coordinates of the rays (the same for all fields).

    Raises
    ------
    NotImplementedError
        For surfaces that are more than a sag (gratings, kinoforms, ideal
        lenses).
    """

    def __init__(self, system, fields, px, py):
        self.system = system
        if not all(isinstance(s, rt.CoordinateBreak) or _supported(s) for s in system.surfaces):
            raise NotImplementedError("PathDerivatives needs surfaces that are given by their sag.")
        px, py = np.atleast_1d(px), np.atleast_1d(py)
        self.n_rays = len(px)
        h = _PUPIL_STEP
        px = np.concatenate([px, [0.0, h, -h, 0.0, 0.0]])
        py = np.concatenate([py, [0.0, 0.0, 0.0, h, -h]])
        P, D, I = [], [], []
        o, R = system.frames()[1]
        for f in fields:
            b = system.trace(system.rays(f, px, py), clip=False)
            P.append(b.points)
            D.append(b.directions)
            p, d = b.points[-1], b.directions[-1]
            I.append(p - ((p - o) @ R[:, 2]/(d @ R[:, 2]))[:, None]*d)
        # (surface, field, ray, xyz); point 0 is the start of the ray
        self.P = np.array(P).transpose(1, 0, 2, 3)
        self.D = np.array(D).transpose(1, 0, 2, 3)
        self.I = np.array(I)  # on the image plane
        self.finite = np.all(np.isfinite(self.P)) and np.all(np.isfinite(self.D))
        n = np.asarray(system.n, float)
        self.n = n
        self.frames, self.image_frame = system.frames()
        self._attributes = _public(system)
        self._surface_attributes = [_public(s) for s in system.surfaces]
        # weight w of a residual z - sag(x, y) in the frame of the surface:
        # the path changes by -w (z - sag)
        self.sag, self.weight = [], []
        for i, s in enumerate(system.surfaces):
            if isinstance(s, rt.CoordinateBreak):
                self.sag.append(None)
                self.weight.append(None)
                continue
            o, R = self.frames[i]
            q = (self.P[i + 1] - o) @ R
            z, zx, zy = _sag_gradient(s, q[..., 0], q[..., 1])
            v = (n[i]*self.D[i] - n[i + 1]*self.D[i + 1]) @ R
            self.sag.append(q[..., 2] - z)
            self.weight.append((v[..., 2] - v[..., 0]*zx - v[..., 1]*zy)/(1 + zx**2 + zy**2))
        # the four rays around the chief ray: directions along the image plane
        d = self.D[-1] @ self.image_frame[1]
        m = self.n_rays
        self._along = d
        A = np.stack([d[:, m + 1, :2] - d[:, m + 2, :2], d[:, m + 3, :2] - d[:, m + 4, :2]], axis=1)
        self._slope = np.linalg.inv(A)

    def path_change(self, other):
        """Path change of all rays (first order) if the lens turns into
        `other`, a slightly changed copy of it.

        Parameters
        ----------
        other : raytrace.System

        Returns
        -------
        (n_fields, n_rays) array or None
            Change of the OPD against the chief ray in length units; None if
            the method does not cover the change.
        """

        S = self.system
        if len(other.surfaces) != len(S.surfaces) or other.stop_index != S.stop_index:
            return None
        attributes = _public(other)
        if any(_differs(attributes.get(k), v) for k, v in self._attributes.items()
               if k != "surfaces" and k not in _SYSTEM_OK):
            return None
        dn = np.asarray(other.n, float) - self.n
        if dn[0] != 0 or dn[-1] != 0:
            return None
        W = np.zeros(self.P.shape[1:3])
        moved = False
        dL = other.object_distance - S.object_distance if not S.infinite_object else 0.0
        if S.infinite_object and _differs(other.object_distance, S.object_distance):
            return None
        if dL:
            W += self.n[0]*dL*self.D[0][..., 2]
        frames, image = other.frames()
        for i, (s, t) in enumerate(zip(S.surfaces, other.surfaces)):
            if self.weight[i] is None:
                continue
            (o, R), (o1, R1) = self.frames[i], frames[i]
            a, b = self._surface_attributes[i], _public(t)
            shape = type(s) is not type(t) or any(
                _differs(a.get(k), b.get(k)) for k in (set(a) | set(b)) - _FRAME - _INDEX - _IGNORED)
            if isinstance(t, rt.ZernikeSurface) and isinstance(s, rt.ZernikeSurface):
                shape = shape or _differs(s._terms, t._terms)
            if not shape and np.array_equal(o, o1) and np.array_equal(R, R1):
                continue
            if shape and (not _supported(t) or getattr(s, "mirror", False) != getattr(t, "mirror", False)):
                return None
            q = (self.P[i + 1] - o1) @ R1
            x, y = q[..., 0], q[..., 1]
            z = t.sag_xy(x, y) if hasattr(t, "sag_xy") else t.sag(x**2 + y**2)
            W -= self.weight[i]*((q[..., 2] - z) - self.sag[i])
            moved = True
        for i in np.flatnonzero(dn):
            W += dn[i]*np.linalg.norm(self.P[i + 1] - self.P[i], axis=-1)
        # the image plane moves the reference point along the chief ray
        chief = self.n_rays
        (o, R), (o1, R1) = self.image_frame, image
        if not (np.array_equal(o, o1) and np.array_equal(R, R1)):
            Ic, dc = self.I[:, chief], self.D[-1][:, chief]
            t = -((Ic - o1) @ R1[:, 2] - (Ic - o) @ R[:, 2])/(dc @ R[:, 2])
            W += self.n[-1]*t[:, None]*np.sum(self.D[-1]*dc[:, None, :], axis=-1)
        elif not moved and not dL and not np.any(dn):
            return np.zeros((len(W), self.n_rays))
        # and the chief ray moves it sideways: no slope at the chief ray
        dW = np.stack([W[:, chief + 1] - W[:, chief + 2], W[:, chief + 3] - W[:, chief + 4]], axis=1)
        g = np.einsum("fij,fj->fi", self._slope, dW)
        W = W - np.einsum("fk,frk->fr", g, self._along[..., :2])

        return W[:, :chief] - W[:, chief:chief + 1]
