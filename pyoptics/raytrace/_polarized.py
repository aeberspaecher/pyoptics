"""Polarization ray tracing matrices.
"""

import numpy as np

from ._base import _dot
from ._diffractive import _sp_basis


def _refraction_prt(k1, k2, normal, n1, n2, coating, wavelength, wavelength_nm=None, x=None, y=None):
    """Polarization ray tracing matrices (N, 3, 3) of the refraction k1 -> k2
    at a surface with the unit normals (bare, or through a Coating), for the
    transmitted amplitude: ``|P E|**2`` is the transmitted power fraction."""

    from ..coatings import Coating

    cos_i = np.abs(_dot(k1, normal))
    cos_t = np.abs(_dot(k2, normal))
    coating = Coating() if coating is None else coating
    _, _, t_s, t_p = coating.amplitudes(cos_i, n1, n2, wavelength, wavelength_nm, x, y)
    t_p = t_p*cos_i/cos_t  # tangential -> full field
    power = np.sqrt(n2*cos_t/(n1*cos_i))
    s, p1, p2 = _sp_basis(k1, k2, normal)

    return power[:, None, None]*(t_s[:, None, None]*s[:, :, None]*s[:, None, :]
                                 + t_p[:, None, None]*p2[:, :, None]*p1[:, None, :])


def _reflection_prt(k1, k2, normal, n1, coating, wavelength, wavelength_nm=None, x=None, y=None):
    """Polarization ray tracing matrices of the reflection k1 -> k2 on a
    mirror with an optional Coating (with substrate); without a coating a
    perfect reflector (r_s = r_p = -1 for the tangential fields)."""

    if coating is None:
        r_s = r_p = -np.ones(len(k1))
    else:
        if coating.substrate is None:
            raise ValueError("The coating of a mirror needs a substrate.")
        r_s, r_p = coating.amplitudes(np.abs(_dot(k1, normal)), n1, None, wavelength,
                                      wavelength_nm, x, y)[:2]
    s, p1, p2 = _sp_basis(k1, k2, normal)
    # the tangential part of p flips on reflection, so the full p field
    # is reflected with -r_p:
    return (r_s[:, None, None]*s[:, :, None]*s[:, None, :]
            - r_p[:, None, None]*p2[:, :, None]*p1[:, None, :])


def _rotation_prt(k1, k2):
    """Rotations (N, 3, 3) about k1 x k2 that turn k1 into k2 (lossless
    deflection, e.g. by an ideal lens)."""

    v = np.cross(k1, k2)
    c = _dot(k1, k2)
    V = np.zeros((len(k1), 3, 3))
    V[:, 0, 1], V[:, 0, 2], V[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    V = V - np.transpose(V, (0, 2, 1))

    return np.eye(3) + V + V @ V/(1 + c)[:, None, None]


def _aplanatic_basis(d):
    """Aplanatic bases (N, 3, 2) of the directions d (of -d for d_z < 0)."""

    from ..propagators import aplanatic_rotation

    sign = np.where(d[:, 2] < 0, -1.0, 1.0)

    return np.transpose(aplanatic_rotation(sign*d[:, 0], sign*d[:, 1]), (2, 0, 1))


class PolarizedBundle:
    """Rays traced with their polarization (System.trace_polarization()).

    Attributes
    ----------
    bundle : RayBundle
        The traced rays.
    P : (S + 2, N, 3, 3) complex array
        Accumulated polarization ray tracing matrices (global frame) from
        the start of the rays to each plane of the bundle (the start, behind
        each surface, the image plane), including the media in between. NaN
        for lost rays.
    image_rotation : (3, 3) array
        Rotation R of the image frame (global = R @ local).
    """

    def __init__(self, bundle, P, image_rotation):
        self.bundle, self.P, self.image_rotation = bundle, P, image_rotation

    def __len__(self):
        return self.P.shape[1]

    @property
    def valid(self):
        """Mask of the rays that reached the image."""

        return self.bundle.valid

    @property
    def basis_in(self):
        """Aplanatic bases (N, 3, 2) of the object space ray directions
        (global frame), the basis of the input Jones vectors."""

        return _aplanatic_basis(self.bundle.directions[0])

    @property
    def basis_out(self):
        """Aplanatic bases (N, 3, 2) of the image space ray directions in the
        image frame, the basis of the output Jones vectors."""

        return _aplanatic_basis(self.bundle.directions[-1] @ self.image_rotation)

    def _inputs(self, E_in):
        """Input fields (N, 3, m): two orthogonal states (unpolarized) or the
        Jones vectors E_in (2,) or (N, 2) on basis_in."""

        B = self.basis_in
        if E_in is None:
            return B/np.sqrt(2)
        E_in = np.broadcast_to(np.asarray(E_in, dtype=complex), (len(self), 2))
        E_in = E_in/np.linalg.norm(E_in, axis=-1)[:, None]

        return np.einsum("nij,nj->ni", B, E_in)[:, :, None]

    def power(self, E_in=None):
        """Power fractions (S + 2, N) of the rays at each plane: 1 at the
        start, then after every surface (and the medium in front of it).

        E_in : Jones vector (2,) or (N, 2) on basis_in, optional
            Input polarization (normalized here); None: unpolarized.
        """

        E = np.einsum("pnij,njm->pnim", self.P, self._inputs(E_in))

        return np.sum(np.abs(E)**2, axis=(-2, -1))

    def transmittance(self, E_in=None):
        """Power transmittance (N,) of the rays to the image plane."""

        return self.power(E_in)[-1]

    def field(self, E_in):
        """Output fields (N, 3) in the image frame for the input Jones
        vectors E_in (2,) or (N, 2) on basis_in (not normalized)."""

        E_in = np.broadcast_to(np.asarray(E_in, dtype=complex), (len(self), 2))
        E = np.einsum("nij,nj->ni", self.basis_in, E_in)

        return np.einsum("ji,njk,nk->ni", self.image_rotation, self.P[-1], E)

    def jones(self):
        """Jones matrices (N, 2, 2) from basis_in to basis_out (see
        litho.jones_pupil.decompose() for diattenuation and retardance)."""

        P_img = np.einsum("ji,njk->nik", self.image_rotation, self.P[-1])

        return np.einsum("nji,njk,nkl->nil", self.basis_out, P_img, self.basis_in)
