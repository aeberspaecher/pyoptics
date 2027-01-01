"""Rigorous coupled wave analysis (RCWA, Fourier modal method) of crossed
(2D periodic) gratings, for contact holes, crossed gratings and other 2D
mask layouts.

Geometry: the grating is periodic along x and y (periods P_x, P_y). Each
layer holds a background material and non-overlapping axis-parallel
rectangles of other materials (Manhattan geometry), which covers contact
and pillar arrays, line ends, brick patterns and every MaskLayout made of
rectangles. Incidence, exit media, the enhanced transmittance stacking of
the layers and the Jones matrix results are those of the 1D RCWA
(`pyoptics.litho.rcwa`); only the modes of a patterned layer differ.

Orders (m, n), m = -M..M along x and n = -N..N along y, are kept on a
rectangular grid and flattened with n as the slow index, k = (n + N)*(2M + 1)
+ (m + M); K_x,k = k_x/k_0 + m*lambda/P_x and K_y,k = k_y/k_0 +
n*lambda/P_y. Maxwell's equations take the same form as for 1D gratings
(see `pyoptics.litho.rcwa`) ::

    P = [[K_x E_z^-1 K_y,     I - K_x E_z^-1 K_x],
         [K_y E_z^-1 K_y - I, -K_y E_z^-1 K_x   ]],
    Q = [[-K_x K_y,           K_x^2 - E_yy      ],
         [E_xx - K_y^2,       K_y K_x           ]],

but there are three permittivity matrices instead of two. Li's
factorization for crossed gratings (L. Li, J. Opt. A 5, 345 (2003); the
"⌈⌊eps⌋⌉" rule of his 1997 paper) builds them from the two continuity
properties of each field component:

- E_xx (D_x = eps E_x): D_x is continuous across the interfaces normal to
  x, E_x along y. So along x the inverse rule is used, along y Laurent's
  rule: for every slab of constant y-profile, the inverse of the Toeplitz
  matrix of 1/eps along x, then the Fourier series of these matrices along
  y.
- E_yy (D_y = eps E_y): the same with x and y exchanged.
- E_z = [eps] (Laurent along both; D_z = eps E_z with E_z tangential to
  all vertical walls).

For rectangles the slabs and their Fourier coefficients are exact (no
staircase or pixel map), so the matrices are exact functions of the
geometry. With rectangles that fill the period along y the layer is a 1D
grating and the matrices reduce to those of the 1D RCWA with Li's rules
(test_litho_rcwa2d checks this for planar and conical incidence).

Laurent's rule for all three matrices (factorization="laurent") is kept for
comparison: it converges slowly for TM-like fields and metals, as for 1D
gratings.

The modes of a layer are the eigenvectors of P Q (gamma**2), a 2N x 2N
problem for N = (2M + 1)(2N + 1) orders; unlike the 1D case there is no
split into TE and TM. The cost grows as N**3: 11 x 11 orders (N = 121)
take milliseconds per layer and incidence, 21 x 21 (N = 441) about a
second.

Units: lengths and wavelengths in nm (any other unit works if it is used
throughout).

References
----------
L. Li, "New formulation of the Fourier modal method for crossed
surface-relief gratings", J. Opt. Soc. Am. A 14, 2758-2767 (1997).

L. Li, "Fourier modal method for crossed anisotropic gratings with
arbitrary permittivity and permeability tensors", J. Opt. A: Pure Appl.
Opt. 5, 345-355 (2003).

E. Popov and M. Nevière, "Maxwell equations in Fourier space: fast-converging
formulation for diffraction by arbitrary shaped, periodic, anisotropic
media", J. Opt. Soc. Am. A 18, 2886-2894 (2001).
"""

import numpy as np

from .mask import _rect_coeffs
from .rcwa import RCWAResult, _solve, _sqrt_branch, _toeplitz
from ..utils import keyword_options


class Layer2D:
    """A layer of a crossed grating: background and rectangles.

    Parameters
    ----------
    thickness : number
    background : complex
        Refractive index n + i*k outside the rectangles.
    rectangles : sequence of (x0, y0, w_x, w_y, index)
        Centers, sizes and refractive indices of the rectangles (must not
        overlap; repeated periodically, so they may cross the cell border).
        A size equal to the period fills that direction.
    """

    def __init__(self, thickness, background, rectangles=()):
        self.thickness = float(thickness)
        self.background = complex(background)
        self.rectangles = [(float(x0), float(y0), float(a), float(b), complex(n))
                           for x0, y0, a, b, n in rectangles]

    @property
    def is_uniform(self):
        """True if the layer has no pattern."""

        return len(self.rectangles) == 0

    def permittivity(self, x, y, period_x, period_y):
        """Permittivity on points (x, y) (e.g. for plots)."""

        X, Y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        eps = np.full(X.shape, self.background**2, dtype=complex)
        for x0, y0, a, b, n in self.rectangles:
            inside = (_covers(X, x0, a, period_x)) & (_covers(Y, y0, b, period_y))
            eps[inside] = n**2

        return eps

    def coefficients(self, period_x, period_y, p, q, inverse=False):
        """2D Fourier coefficients of eps (or 1/eps) for the order
        differences p (along x) and q (along y), shape (len(q), len(p))."""

        f = (lambda n: 1/n**2) if inverse else (lambda n: n**2)
        p, q = np.atleast_1d(p), np.atleast_1d(q)
        c = f(self.background)*np.outer(q == 0, p == 0).astype(complex)
        for x0, y0, a, b, n in self.rectangles:
            c = c + (f(n) - f(self.background))*np.outer(_rect_coeffs(q, period_y, y0, b),
                                                         _rect_coeffs(p, period_x, x0, a))

        return c

    def _slabs(self, period, axis):
        """Slabs of constant profile across the given axis (0: slabs along
        x, bounded by the y edges; 1: bounded by the x edges): list of
        (center, width, [(center_across, width_across, index), ...])."""

        edges = []
        for x0, y0, a, b, n in self.rectangles:
            c, w = (y0, b) if axis == 0 else (x0, a)
            if w < period:
                edges += [(c - w/2) % period, (c + w/2) % period]
        edges = np.unique(np.round(np.array(edges or [0.0]) % period, 12))
        edges = np.append(edges, edges[0] + period)
        slabs = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            if hi - lo <= 1e-12*period:
                continue
            mid = (lo + hi)/2
            segs = []
            for x0, y0, a, b, n in self.rectangles:
                c, w, c_across, w_across = (y0, b, x0, a) if axis == 0 else (x0, a, y0, b)
                if _covers(mid, c, w, period):
                    segs.append((c_across, w_across, n))
            slabs.append((mid, hi - lo, segs))

        return slabs

    def matrices(self, period_x, period_y, M, N, factorization="li"):
        """Permittivity matrices E_z, E_xx and E_yy on the orders
        (2N + 1)(2M + 1).

        Parameters
        ----------
        period_x, period_y : numbers
        M, N : ints
            Orders -M..M along x and -N..N along y.
        factorization : "li" or "laurent"

        Returns
        -------
        E, E_xx, E_yy : arrays
        """

        p, q = np.arange(-2*M, 2*M + 1), np.arange(-2*N, 2*N + 1)
        Nx, Ny = 2*M + 1, 2*N + 1
        c = self.coefficients(period_x, period_y, p, q)
        i, j = np.arange(Nx), np.arange(Ny)
        dp = i[:, None] - i[None, :] + 2*M  # (Nx, Nx)
        dq = j[:, None] - j[None, :] + 2*N
        E = c[dq[:, None, :, None], dp[None, :, None, :]].reshape(Nx*Ny, Nx*Ny)
        if factorization == "laurent":
            return E, E, E
        if factorization != "li":
            raise ValueError("factorization must be 'li' or 'laurent'")

        def inverse_rule(segs, background, period, K):
            """inv(Toeplitz(1/eps)) of a 1D profile with orders -K..K."""
            d = np.arange(-2*K, 2*K + 1)
            c1 = (1/background**2)*(d == 0).astype(complex)
            for cc, w, n in segs:
                c1 = c1 + (1/n**2 - 1/background**2)*_rect_coeffs(d, period, cc, w)
            return np.linalg.inv(_toeplitz(c1, 2*K + 1))

        E_xx = np.zeros((Ny, Nx, Ny, Nx), dtype=complex)
        for center, width, segs in self._slabs(period_y, axis=0):  # slabs along x
            A = inverse_rule(segs, self.background, period_x, M)  # (Nx, Nx)
            Ty = _toeplitz(_rect_coeffs(q, period_y, center, width), Ny)
            E_xx += Ty[:, None, :, None]*A[None, :, None, :]
        E_yy = np.zeros((Ny, Nx, Ny, Nx), dtype=complex)
        for center, width, segs in self._slabs(period_x, axis=1):  # slabs along y
            A = inverse_rule(segs, self.background, period_y, N)  # (Ny, Ny)
            Tx = _toeplitz(_rect_coeffs(p, period_x, center, width), Nx)
            E_yy += A[:, None, :, None]*Tx[None, :, None, :]

        return E, E_xx.reshape(Nx*Ny, Nx*Ny), E_yy.reshape(Nx*Ny, Nx*Ny)


def _covers(x, center, width, period):
    """Points x inside the periodically repeated interval."""

    if width >= period:
        return np.ones(np.shape(x), dtype=bool)
    return np.abs((np.asarray(x) - center + period/2) % period - period/2) < width/2


def _layer_modes_2d(layer, period_x, period_y, M, N, Kx, Ky, factorization):
    """W, V, gamma of a patterned layer of a crossed grating (batched over
    the directions of incidence)."""

    E, E_xx, E_yy = layer.matrices(period_x, period_y, M, N, factorization)
    E_inv = np.linalg.inv(E)
    n = E.shape[0]
    I = np.eye(n)
    # the K matrices are diagonal: products with them are row and column
    # scalings (kx[:, None]*M = diag(kx) @ M, M*kx[None, :] = M @ diag(kx))
    kxr, kyr = Kx[:, :, None], Ky[:, :, None]  # rows
    kxc, kyc = Kx[:, None, :], Ky[:, None, :]  # columns
    KXe, KYe = kxr*E_inv, kyr*E_inv
    KXKY = (Kx*Ky)[:, :, None]*I
    P = np.concatenate([np.concatenate([KXe*kyc, I - KXe*kxc], axis=2),
                        np.concatenate([KYe*kyc - I, -KYe*kxc], axis=2)], axis=1)
    Q = np.concatenate([np.concatenate([-KXKY, (Kx**2)[:, :, None]*I - E_yy], axis=2),
                        np.concatenate([E_xx - (Ky**2)[:, :, None]*I, KXKY], axis=2)], axis=1)
    g2, W = np.linalg.eig(P @ Q)
    gamma = _sqrt_branch(g2)
    V = (Q @ W)/gamma[:, None, :]

    return W, V, gamma


class RCWA2DResult(RCWAResult):
    """Result of rcwa2d(): as RCWAResult, with the orders m (along x) and
    n (along y) of each flattened order (both shape (N,)), K_x and K_y of
    shape (B, N), and r, t of shape (B, N, 2, 2). grid() reshapes an
    order array (..., N, ...) to (..., 2N_y + 1, 2M + 1, ...)."""

    def __init__(self, m, n, Kx, Ky, Kz_in, Kz_out, r, t, n_in, n_out, i0):
        super().__init__(m, Kx, Ky, Kz_in, Kz_out, r, t, n_in, n_out, i0=i0)
        self.n = n
        self.shape = (len(np.unique(n)), len(np.unique(m)))

    def grid(self, a, axis=1):
        """Reshape the order axis of a to (orders along y, orders along x)."""

        a = np.asarray(a)
        return a.reshape(a.shape[:axis] + self.shape + a.shape[axis + 1:])

    def order(self, m, n):
        """Flat index of the order (m, n)."""

        return int(np.flatnonzero((self.m == m) & (self.n == n))[0])


@keyword_options
def rcwa2d(period_x, period_y, layers, wavelength, k_x=0.0, k_y=0.0, *, n_in=1.0, n_out=1.0,
           n_orders=(7, 7), factorization="li"):
    """Diffraction of plane waves by a stack of crossed grating layers.

    Parameters
    ----------
    period_x, period_y : numbers
    layers : sequence of Layer2D (or rcwa.Layer without segments)
        From the incidence side to the exit side; layers without
        rectangles are uniform films.
    wavelength : number
        Vacuum wavelength in nm.
    k_x, k_y : numbers or 1D arrays
        Transverse wave vector of the incident waves in units of k_0.
    n_in, n_out : numbers
    n_orders : int or (M, N), optional
        Orders -M..M along x and -N..N along y.
    factorization : "li" or "laurent", optional

    Returns
    -------
    RCWA2DResult
    """

    M, N = (n_orders, n_orders) if np.isscalar(n_orders) else n_orders
    m1, n1 = np.arange(-M, M + 1), np.arange(-N, N + 1)
    m = np.tile(m1, len(n1))
    n = np.repeat(n1, len(m1))
    k_x, k_y = np.broadcast_arrays(np.atleast_1d(np.asarray(k_x, dtype=float)),
                                   np.atleast_1d(np.asarray(k_y, dtype=float)))
    Kx = k_x[:, None] + m[None, :]*wavelength/period_x
    Ky = k_y[:, None] + n[None, :]*wavelength/period_y
    k0 = 2*np.pi/wavelength
    i0 = N*(2*M + 1) + M

    def modes(layer):
        return _layer_modes_2d(layer, period_x, period_y, M, N, Kx, Ky, factorization)

    r, t, Kz_in, Kz_out = _solve(layers, modes, Kx, Ky, i0, n_in, n_out, k0)

    return RCWA2DResult(m, n, Kx, Ky, Kz_in, Kz_out, r, t, n_in, n_out, i0)


__all__ = ["Layer2D", "rcwa2d", "RCWA2DResult"]
