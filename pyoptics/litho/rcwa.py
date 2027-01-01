"""Rigorous coupled wave analysis (RCWA, Fourier modal method) of 1D
lamellar gratings, for rigorous (thick) mask diffraction.

Geometry: the grating is periodic along x (period P) and invariant along y.
A plane wave comes from the incidence medium (z < 0, refractive index
n_in, the mask blank), passes the layers in the given order (each one
lamellar: a background permittivity with rectangular segments of other
permittivities) and leaves into the exit medium (n_out, air below the
mask). Any direction of incidence is allowed (conical diffraction for
k_y != 0).

Method: in each layer the tangential fields are expanded into the orders
m = -M..M with the transverse wave numbers (normalized to k_0)
K_x,m = k_x/k_0 + m*lambda/P and K_y = k_y/k_0. With z' = k_0*z,
h = Z_0*H and the convention exp(i(k.r - omega*t)), Maxwell's equations
become ::

    d/dz' [E_x, E_y] = i*P [h_x, h_y],   d/dz' [h_x, h_y] = i*Q [E_x, E_y],

    P = [[K_x e^-1 K_y,     I - K_x e^-1 K_x],
         [K_y e^-1 K_y - I, -K_y e^-1 K_x   ]],
    Q = [[-K_x K_y,         K_x^2 - [eps]   ],
         [[1/eps]^-1 - K_y^2, K_y K_x        ]],

with the Toeplitz matrices [eps] and [1/eps] of the Fourier coefficients of
the permittivity and its inverse and e = [eps]. The factorization follows
Li's rules (Laurent's rule for E_y and E_z, which are continuous across the
vertical interfaces, the inverse rule for E_x, whose D_x is), which makes
TM and metallic gratings converge quickly. The modes of a layer vary as
exp(+-i*gamma*z') with gamma**2 the eigenvalues of P Q (Im(gamma) >= 0),
eigenvectors W (E) and V = Q W/gamma (h). The layers are stacked with the
enhanced transmittance matrix method (Moharam et al., JOSA A 12, 1077
(1995)), which is stable for thick and absorbing layers. Plane (uniform)
layers below the last patterned one do not couple the orders and are
stacked order by order with 2 x 2 blocks, so a multilayer of many layers
under an absorber (the EUV mask blank of euv.ReflectiveMask) costs little.

calibrate_boundary_layer() fits the boundary layer model of the thin and
film masks (mask.BoundaryLayer) to the rigorous orders.

RigorousMask is a mask stack for LithoSimulation and hopkins.TCC that uses
rcwa() for 1D layouts (lines along x or y) and `pyoptics.litho.rcwa2d`
for 2D layouts made of rectangles (contacts, line ends; through
`pyoptics.litho.multilevel.level_order_jones`): the absorber layers take the
shape of the layout (features and field), and every source point gets its
own diffracted orders, so the mask diffraction depends on the angle of
incidence and the polarization as it should (Abbe). The Hopkins TCC uses
the orders at normal incidence.

Results are Jones matrices of each transmitted and reflected order: they map
the tangential field (E_x, E_y) of the incident wave at the top of the
layers to the tangential field of the order at the bottom of the layers
(transmission) or at the top (reflection). Diffraction efficiencies are
``Re(K_z,m)*|E_m|**2/(Re(K_z,inc)*|E_inc|**2)`` with the full fields (E_z from
transversality).

Units: lengths and wavelengths in nm (any other unit works if it is used
throughout).

References
----------
M. G. Moharam and T. K. Gaylord, "Rigorous coupled-wave analysis of
planar-grating diffraction", J. Opt. Soc. Am. 71, 811-818 (1981).

M. G. Moharam, D. A. Pommet, E. B. Grann and T. K. Gaylord, "Stable
implementation of the rigorous coupled-wave analysis for surface-relief
gratings: enhanced transmittance matrix approach", J. Opt. Soc. Am. A 12,
1077-1086 (1995).

P. Lalanne and G. M. Morris, "Highly improved convergence of the coupled-wave
method for TM polarization", J. Opt. Soc. Am. A 13, 779-784 (1996).

L. Li, "Use of Fourier series in the analysis of discontinuous periodic
structures", J. Opt. Soc. Am. A 13, 1870-1876 (1996).
"""

import numpy as np

from .mask import FilmMask, _rect_coeffs
from ..utils import keyword_options


class Layer:
    """A lamellar layer.

    Parameters
    ----------
    thickness : number
    background : complex
        Refractive index n + i*k of the layer outside the segments.
    segments : sequence of (center, width, index), optional
        Segments of other refractive indices (must not overlap, width < P).
    """

    def __init__(self, thickness, background, segments=()):
        self.thickness = float(thickness)
        self.background = complex(background)
        self.segments = [(float(c), float(w), complex(n)) for c, w, n in segments]

    def coefficients(self, period, m, inverse=False):
        """Fourier coefficients of the permittivity (or its inverse).

        Parameters
        ----------
        period : number
            Period of the grating.
        m : int or array
            Order indices.
        inverse : bool, optional
            Coefficients of 1/eps instead of eps.

        Returns
        -------
        c : complex array
        """

        f = (lambda n: 1/n**2) if inverse else (lambda n: n**2)
        c = f(self.background)*(np.asarray(m) == 0).astype(complex)
        for center, width, n in self.segments:
            c = c + (f(n) - f(self.background))*_rect_coeffs(m, period, center, width)

        return c

    @property
    def is_uniform(self):
        """True if the layer has no pattern."""

        return len(self.segments) == 0


def _toeplitz(c, N):
    """Toeplitz matrix T[i, j] = c[i - j] from coefficients c of the orders
    -(N - 1)..(N - 1)."""

    i = np.arange(N)
    return c[(i[:, None] - i[None, :]) + N - 1]


def _sqrt_branch(g2, tol=1e-10):
    """sqrt with Im >= 0 (decaying for exp(i*gamma*z)), and Re >= 0 for
    real arguments. An imaginary part below tol*|gamma| counts as zero: the
    eigenvalues of a lossless layer pick up rounding errors of either sign,
    which must not reverse the direction of a propagating mode."""

    g = np.sqrt(g2.astype(complex))
    tiny = np.abs(g.imag) <= tol*np.abs(g)
    flip = np.where(tiny, g.real < 0, g.imag < 0)

    return np.where(flip, -g, g)


def _ky(Ky, Kx):
    """K_y on the shape (B, N) of K_x: K_y is (B,) for 1D gratings (the same
    for all orders) or (B, N) for 2D gratings."""

    Ky = np.asarray(Ky)
    return np.broadcast_to(Ky if Ky.ndim == 2 else Ky[:, None], Kx.shape)


def _homogeneous(eps, Kx, Ky):
    """W, V, gamma of a homogeneous medium (batched over the leading axis):
    W = I, gamma = K_z, V = Q/gamma."""

    B, N = Kx.shape
    Ky = _ky(Ky, Kx)
    Kz = _sqrt_branch(eps - Kx**2 - Ky**2)
    gamma = np.concatenate([Kz, Kz], axis=1)
    V = np.zeros((B, 2*N, 2*N), dtype=complex)
    d = np.arange(N)
    # Q = [[-Kx Ky, Kx^2 - eps], [eps - Ky^2, Ky Kx]] (diagonal blocks), V = Q/gamma
    V[:, d, d] = -Kx*Ky/Kz
    V[:, d, N + d] = (Kx**2 - eps)/Kz
    V[:, N + d, d] = (eps - Ky**2)/Kz
    V[:, N + d, N + d] = Ky*Kx/Kz
    W = np.broadcast_to(np.eye(2*N, dtype=complex), (B, 2*N, 2*N))

    return W, V, gamma, Kz


def _homogeneous_blocks(eps, Kx, Ky):
    """The V of _homogeneous() as 2 x 2 blocks per order, shape (B, N, 2, 2),
    and K_z (B, N)."""

    ky = _ky(Ky, Kx)
    Kz = _sqrt_branch(eps - Kx**2 - ky**2)
    V = np.stack([np.stack([-Kx*ky, Kx**2 - eps], axis=-1),
                  np.stack([eps - ky**2, ky*Kx], axis=-1)], axis=-2)/Kz[..., None, None]

    return V, Kz


def _blocks_to_full(F):
    """(B, N, 2, 2) blocks to the (B, 2N, 2N) matrix on (E_x of all orders,
    E_y of all orders)."""

    B, N = F.shape[:2]
    out = np.zeros((B, 2*N, 2*N), dtype=complex)
    d = np.arange(N)
    for i in range(2):
        for j in range(2):
            out[:, i*N + d, j*N + d] = F[:, :, i, j]

    return out


def _uniform_run(layers, eps_out, Kx, Ky, k0, steps):
    """Enhanced transmittance recursion through uniform layers on the exit
    medium, order by order (the orders do not couple). Appends the block
    steps a^-1 X to steps and returns f, g as full matrices."""

    B, N = Kx.shape
    V_out, _ = _homogeneous_blocks(eps_out, Kx, Ky)
    f = np.broadcast_to(np.eye(2, dtype=complex), (B, N, 2, 2))
    g = V_out
    for layer in reversed(layers):
        V, Kz = _homogeneous_blocks(layer.background**2, Kx, Ky)
        X = np.exp(1j*Kz*k0*layer.thickness)[..., None, None]  # same for E_x and E_y
        Vg = np.linalg.solve(V, g)
        a, b = (f + Vg)/2, (f - Vg)/2
        a_inv_X = np.linalg.inv(a)*X
        XbaX = X*(b @ a_inv_X)
        f = np.eye(2) + XbaX
        g = V - V @ XbaX
        steps.append(("block", a_inv_X))

    return _blocks_to_full(f), _blocks_to_full(g)


def _layer_modes(layer, period, m_all, Kx, Ky, factorization):
    """W, V, gamma of a lamellar layer (batched).

    The modes of a 1D grating are the TE and TM modes of the planar problem
    in the plane spanned by x and the direction of propagation in the y-z
    plane, with propagation constants beta**2 from two N x N eigenproblems
    that depend on k_x only: TE (E perpendicular to x, tangential field
    (0, u)) from E - K_x**2, TM (h perpendicular to x, tangential h (0, v))
    from [1/eps]^-1 (I - K_x [eps]^-1 K_x). Then gamma**2 = beta**2 - k_y**2,
    V_TE = Q W_TE/gamma and W_TM = P V_TM/gamma. Source points that share
    k_x share the eigenproblems."""

    B, N = Kx.shape
    if layer.is_uniform:
        W, V, gamma, _ = _homogeneous(layer.background**2, Kx, Ky)
        return W, V, gamma
    E = _toeplitz(layer.coefficients(period, m_all), N)
    E_inv = np.linalg.inv(E)
    E_x = np.linalg.inv(_toeplitz(layer.coefficients(period, m_all, inverse=True), N)) \
        if factorization == "li" else E
    I = np.eye(N)

    # eigenproblems for the distinct k_x
    # (the K matrices are diagonal: products with them are row and column
    # scalings, kx[:, None]*M = diag(kx) @ M and M*kx[None, :] = M @ diag(kx))
    kx_unique, index = np.unique(np.round(Kx[:, 0], 12), return_inverse=True)
    kxu = Kx[np.unique(index, return_index=True)[1]]
    b2_TE, U = np.linalg.eig(E - (kxu**2)[:, :, None]*I)
    b2_TM, Vh = np.linalg.eig(E_x @ (I - kxu[:, :, None]*E_inv*kxu[:, None, :]))
    b2_TE, U, b2_TM, Vh = b2_TE[index], U[index], b2_TM[index], Vh[index]

    ky = Ky[:, None]
    g_TE, g_TM = _sqrt_branch(b2_TE - ky**2), _sqrt_branch(b2_TM - ky**2)
    kx = Kx[:, :, None]
    k3 = Ky[:, None, None]
    # V_TE = Q [0; u]/gamma, W_TM = P [0; v]/gamma
    V_TE = np.concatenate([kx**2*U - E @ U, k3*(kx*U)], axis=1)/g_TE[:, None, :]
    W_TM = np.concatenate([Vh - kx*(E_inv @ (kx*Vh)), -k3*(E_inv @ (kx*Vh))],
                          axis=1)/g_TM[:, None, :]
    zeros = np.zeros_like(U)
    W = np.concatenate([np.concatenate([zeros, U], axis=1), W_TM], axis=2)
    V = np.concatenate([V_TE, np.concatenate([zeros, Vh], axis=1)], axis=2)

    return W, V, np.concatenate([g_TE, g_TM], axis=1)


class RCWAResult:
    """Result of rcwa(): orders m, K_x (shape (B, N)), K_y (B,), K_z in the
    incidence and exit media (B, N), and the Jones matrices of the
    reflected and transmitted orders, r and t of shape (B, N, 2, 2) (out
    component, in component; tangential E_x, E_y). B is the number of
    directions of incidence."""

    @keyword_options
    def __init__(self, m, Kx, Ky, Kz_in, Kz_out, r, t, n_in, n_out, *, i0=None):
        self.m, self.Kx, self.Ky = m, Kx, Ky
        self.i0 = int(np.argmin(np.abs(m))) if i0 is None else i0
        self.Kz_in, self.Kz_out = Kz_in, Kz_out
        self.r, self.t = r, t
        self.n_in, self.n_out = n_in, n_out

    def _efficiency(self, J, Kz, jones):
        jones = np.asarray(jones, dtype=complex)
        E = np.einsum("bnij,j->bni", J, jones)
        Ky = _ky(self.Ky, self.Kx)
        E_z = -(self.Kx*E[..., 0] + Ky*E[..., 1])/Kz
        power = np.abs(E[..., 0])**2 + np.abs(E[..., 1])**2 + np.abs(E_z)**2
        i0 = self.i0
        Kz0 = self.Kz_in[:, i0]
        E_inc_z = -(self.Kx[:, i0]*jones[0] + Ky[:, i0]*jones[1])/Kz0
        p_inc = np.sum(np.abs(jones)**2) + np.abs(E_inc_z)**2

        return np.where(np.abs(Kz.imag) < 1e-12, Kz.real, 0.0)*power/(Kz0.real*p_inc)[:, None]

    def efficiencies(self, jones):
        """Diffraction efficiencies (R, T) of all orders, shape (B, N) each,
        for the incident tangential field jones = (E_x, E_y) (lossless
        incidence and exit media)."""

        return self._efficiency(self.r, self.Kz_in, jones), self._efficiency(self.t, self.Kz_out, jones)


def rcwa(period, layers, wavelength, k_x=0.0, k_y=0.0, n_in=1.0, n_out=1.0, n_orders=10,
         factorization="li"):
    """Diffraction of plane waves by a stack of lamellar layers.

    Parameters
    ----------
    period : number
    layers : sequence of Layer
        From the incidence side to the exit side.
    wavelength : number
        Vacuum wavelength in nm.
    k_x, k_y : numbers or 1D arrays
        Transverse wave vector components of the incident waves, in units of
        k_0 (n_in*sin(theta)*cos(phi), ...); arrays are computed together.
    n_in, n_out : numbers
        Refractive indices of the incidence and exit media.
    n_orders : int, optional
        Orders -n_orders..n_orders are kept.
    factorization : "li" or "laurent", optional
        Li's rules (default) or Laurent's rule for all components (slower
        convergence for TM, for comparison).

    Returns
    -------
    RCWAResult
    """

    m = np.arange(-n_orders, n_orders + 1)
    m_all = np.arange(-2*n_orders, 2*n_orders + 1)
    k_x, k_y = np.broadcast_arrays(np.atleast_1d(np.asarray(k_x, dtype=float)),
                                   np.atleast_1d(np.asarray(k_y, dtype=float)))
    Kx = k_x[:, None] + m[None, :]*wavelength/period
    Ky = np.asarray(k_y, dtype=float)
    k0 = 2*np.pi/wavelength

    def modes(layer):
        return _layer_modes(layer, period, m_all, Kx, Ky, factorization)

    r, t, Kz_in, Kz_out = _solve(layers, modes, Kx, Ky, n_orders, n_in, n_out, k0)

    return RCWAResult(m, Kx, Ky, Kz_in, Kz_out, r, t, n_in, n_out)


def _modes_key(layer):
    """Key of the eigenmodes of a layer: its permittivity (background and
    segments or rectangles), not its thickness; other layer types by
    identity."""

    for attr in ("segments", "rectangles"):
        if hasattr(layer, attr) and hasattr(layer, "background"):
            return (type(layer), layer.background, tuple(getattr(layer, attr)))

    return ("id", id(layer))


def _solve(layers, modes, Kx, Ky, i0, n_in, n_out, k0):
    """Enhanced transmittance matrix solution of a stack of layers.

    Parameters
    ----------
    layers : sequence of layers
        With .thickness, .background and .is_uniform.
    modes : callable
        modes(layer) -> W, V, gamma of a patterned layer (batched).
    Kx, Ky : arrays
        Normalized transverse wave numbers of the orders, (B, N) and (B,)
        or (B, N).
    i0 : int
        Index of the zeroth (incident) order.
    n_in, n_out : complex
    k0 : number

    Returns
    -------
    r, t : arrays (B, N, 2, 2)
        Jones matrices of the reflected and transmitted orders.
    Kz_in, Kz_out : arrays (B, N)
    """

    B, N = Kx.shape
    W_I, V_I, _, Kz_in = _homogeneous(complex(n_in)**2, Kx, Ky)
    _, V_II, _, Kz_out = _homogeneous(complex(n_out)**2, Kx, Ky)

    # enhanced transmittance matrices from the exit side up. Uniform layers
    # at the bottom of the stack (e.g. the multilayer of an EUV mask) do not
    # couple the orders: they are done order by order with 2 x 2 blocks.
    layers = list(layers)
    n_uniform = 0
    while n_uniform < len(layers) and layers[len(layers) - 1 - n_uniform].is_uniform:
        n_uniform += 1
    steps = []
    if n_uniform:
        f, g = _uniform_run(layers[len(layers) - n_uniform:], complex(n_out)**2, Kx, Ky, k0, steps)
        layers = layers[:len(layers) - n_uniform]
    else:
        f, g = np.broadcast_to(np.eye(2*N, dtype=complex), (B, 2*N, 2*N)), V_II
    solved = {}  # the modes do not depend on the thickness: slices of one profile share them
    for layer in reversed(layers):
        key = _modes_key(layer)
        if key not in solved:
            solved[key] = modes(layer)
        W, V, gamma = solved[key]
        X = np.exp(1j*gamma*k0*layer.thickness)  # (B, 2N), |X| <= 1
        Wf, Vg = np.linalg.solve(W, f), np.linalg.solve(V, g)
        a, b = (Wf + Vg)/2, (Wf - Vg)/2
        a_inv_X = np.linalg.inv(a)*X[:, None, :]  # a^-1 X
        XbaX = X[:, :, None]*(b @ a_inv_X)
        f = W + W @ XbaX
        g = V - V @ XbaX
        steps.append(("full", a_inv_X))

    # top: e_inc + W_I r = f T_1, h_inc - V_I r = g T_1, for unit E_x and E_y of order 0
    e_inc = np.zeros((B, 2*N, 2), dtype=complex)
    e_inc[:, i0, 0] = 1.0
    e_inc[:, N + i0, 1] = 1.0
    h_inc = V_I @ e_inc
    A = np.concatenate([np.concatenate([-W_I, f], axis=2),
                        np.concatenate([V_I, g], axis=2)], axis=1)
    sol = np.linalg.solve(A, np.concatenate([e_inc, h_inc], axis=1))
    r, T = sol[:, :2*N], sol[:, 2*N:]
    for kind, a_inv_X in reversed(steps):  # T_{l+1} = a_l^-1 X_l T_l, from the top layer down
        if kind == "full":
            T = a_inv_X @ T
        else:  # per order: (B, N, 2, 2) blocks acting on (E_x, E_y) of each order
            Tb = T.reshape(B, 2, N, 2).transpose(0, 2, 1, 3)
            T = (a_inv_X @ Tb).transpose(0, 2, 1, 3).reshape(B, 2*N, 2)

    def jones(F):  # (B, 2N, 2) -> (B, N, 2, 2)
        return F.reshape(B, 2, N, 2).transpose(0, 2, 1, 3)

    return jones(r), jones(T), Kz_in, Kz_out


class RigorousMask:
    """Mask stack computed rigorously (RCWA) for 1D and 2D layouts.

    2D layouts (rectangles, e.g. contact holes) use the crossed grating
    RCWA of `pyoptics.litho.rcwa2d`, with n_orders (or the class attribute
    n_orders_2d) orders per direction; by default as many as those
    that propagate in the blank, at least 5 (the convergence check is
    in notebook 813, 2D RCWA for contacts). Its cost grows as the cube of
    the number of orders, so 2D layouts with many source points are slow;
    `pyoptics.litho.multilevel.RigorousLevelMask` with incidence="normal"
    or the quasi-rigorous model are the cheaper alternatives.

    The absorber is a stack of layers on the mask blank, as for FilmMask,
    but patterned: in every layer the absorber regions of the layout (the
    features for tone="clear", the field for tone="dark") have the
    absorber material and the clear regions the clear material of that
    layer (the exit medium by default).

    Parameters
    ----------
    layers : sequence of (n_absorber, thickness) or (n_absorber, n_clear, thickness)
        Complex refractive indices and thicknesses (mask scale) from the
        blank outwards.
    substrate_n : number, optional
        Mask blank (fused silica at 193 nm: about 1.563).
    exit_n : number, optional
        Medium between mask and projection lens.
    n_orders : int, optional
        Orders -n_orders..n_orders of the RCWA (default: about twice those
        that propagate in the blank, at least 10).
    factorization : "li" or "laurent", optional
    normalize : bool, optional
        Normalize to the clear area (the unpatterned stack of the clear
        materials) at the same angle of incidence, as FilmMask does, so that
        the open frame transmits 1.
    name : str, optional
    """

    def __init__(self, layers, substrate_n=1.563, exit_n=1.0, n_orders=None, factorization="li",
                 normalize=True, name=None):
        self.layers = []
        for layer in layers:
            if len(layer) == 2:
                layer = (layer[0], exit_n, layer[1])
            self.layers.append((complex(layer[0]), complex(layer[1]), float(layer[2])))
        self.substrate_n, self.exit_n = substrate_n, exit_n
        self.n_orders, self.factorization = n_orders, factorization
        self.normalize = normalize
        self.boundary_layer = None
        self.name = name or "rigorous mask"
        self._cache = {}

    # orders of the 2D RCWA (per direction) when n_orders is None; None: from the period
    n_orders_2d = None

    # RCWA results of the last calls (source points, layouts), since images, cuts and
    # focus-exposure matrices of one simulation need the same orders again
    cache_size = 16

    @property
    def thickness(self):
        """Total thickness of the absorber layers."""

        return sum(t for _, _, t in self.layers)

    def film_mask(self):
        """The FilmMask of the same layers (laterally infinite films)."""

        n_abs = np.array([a for a, _, _ in self.layers])
        if any(c != self.exit_n for _, c, _ in self.layers):
            raise ValueError("film_mask() needs the exit medium as the clear material")
        return FilmMask(n_abs.real, n_abs.imag, [t for _, _, t in self.layers],
                        substrate_n=np.real(self.substrate_n), substrate_k=np.imag(self.substrate_n),
                        exit_n=self.exit_n, normalize=self.normalize)

    def jones(self, s_x, s_y, NA, wavelength, magnification):
        """Jones matrices of laterally infinite films.

        For the open frame and as a film approximation: the clear area is the
        identity (normalized mask), the absorber that of the film stack; the
        patterned mask is `order_jones()`.

        Parameters
        ----------
        s_x, s_y : numbers or arrays
            Source point coordinates (sigma).
        NA : number
            Numerical aperture (image side).
        wavelength : number
            Vacuum wavelength in nm.
        magnification : number
            Reduction ratio of the projector.

        Returns
        -------
        J_clear, J_absorber : arrays
            Shape np.shape(s_x) + (2, 2); the absorber is NaN if the layers are
            not plain films.

        Raises
        ------
        NotImplementedError
            For normalize=False.
        """

        eye = np.broadcast_to(np.eye(2, dtype=complex), np.shape(s_x) + (2, 2))
        J_abs = (self.film_mask().jones(s_x, s_y, NA, wavelength, magnification)[1]
                 if all(c == self.exit_n for _, c, _ in self.layers) else np.full_like(eye, np.nan))
        if self.normalize:
            return eye, J_abs
        raise NotImplementedError("jones() of a RigorousMask with normalize=False")

    def _rcwa_layers(self, layout, magnification):
        """Layers across the lines of a layout periodic along x, at mask
        scale."""

        segments = [(magnification*x0, magnification*a) for x0, y0, a, b in layout.features]
        absorber_features = layout.tone == "clear"
        out = []
        for n_abs, n_clear, t in self.layers:
            n_feat, n_field = (n_abs, n_clear) if absorber_features else (n_clear, n_abs)
            out.append(Layer(t, n_field, [(c, w, n_feat) for c, w in segments]))

        return out

    def order_jones(self, layout, m, n, s_x, s_y, NA, wavelength, magnification):
        """Jones matrices of the diffraction orders of a 1D layout.

        The results of the last calls are cached.

        Parameters
        ----------
        layout : MaskLayout
            1D layout (lines along x or y) or 2D layout of rectangles.
        m, n : int or arrays
            Order indices in x and y.
        s_x, s_y : numbers or arrays
            Source point coordinates (sigma).
        NA : number
            Numerical aperture (image side).
        wavelength : number
            Vacuum wavelength in nm.
        magnification : number
            Reduction ratio of the projector.

        Returns
        -------
        J : array
            Shape (len(s_x), 2, 2, len(n), len(m)).
        """

        s_x, s_y = np.atleast_1d(np.asarray(s_x, dtype=float)), np.atleast_1d(np.asarray(s_y, dtype=float))
        key = (layout.pitch_x, layout.pitch_y, tuple(map(tuple, layout.features)), layout.tone,
               tuple(np.atleast_1d(m)), tuple(np.atleast_1d(n)), s_x.tobytes(), s_y.tobytes(), NA,
               wavelength, magnification)
        if key not in self._cache:
            if len(self._cache) >= self.cache_size:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = self._order_jones(layout, m, n, s_x, s_y, NA, wavelength, magnification)

        return self._cache[key]

    def _order_jones(self, layout, m, n, s_x, s_y, NA, wavelength, magnification):
        if not layout.is_1d:  # crossed grating: 2D RCWA via the level stack of the layers
            from .multilevel import LevelLayout, LevelStack, level_order_jones

            stack = LevelStack.binary([(a, c, t) for a, c, t in self.layers], self.substrate_n,
                                      self.exit_n, normalize=self.normalize)
            n_orders = self.n_orders if self.n_orders is not None else self.n_orders_2d
            return level_order_jones(stack, LevelLayout.from_layout(layout), m, n, s_x, s_y, NA,
                                     wavelength, magnification, n_orders=n_orders, factorization=self.factorization)
        axis = 0 if layout.pitch_x is not None else 1
        orders = np.atleast_1d(m if axis == 0 else n)
        M = magnification
        period = M*(layout.pitch_x if axis == 0 else layout.pitch_y)
        n_orders = self.n_orders
        if n_orders is None:
            n_orders = max(10, 2*int(np.ceil(period*(abs(self.substrate_n) + NA/M)/wavelength)))
        n_orders = max(n_orders, int(np.abs(orders).max()))
        k_par, k_perp = (np.asarray(s_x, dtype=float), np.asarray(s_y, dtype=float))
        if axis == 1:
            k_par, k_perp = k_perp, k_par
        k_par, k_perp = NA*np.atleast_1d(k_par)/M, NA*np.atleast_1d(k_perp)/M
        geometry = layout if axis == 0 else _transposed(layout)
        res = rcwa(period, self._rcwa_layers(geometry, M), wavelength, k_par, k_perp,
                   n_in=self.substrate_n, n_out=self.exit_n, n_orders=n_orders,
                   factorization=self.factorization)
        t = res.t[:, orders + n_orders]  # (B, orders, 2, 2)
        if self.normalize:
            clear = [Layer(t_l, n_clear) for _, n_clear, t_l in self.layers]
            ref = rcwa(period, clear, wavelength, k_par, k_perp, n_in=self.substrate_n,
                       n_out=self.exit_n, n_orders=0).t[:, 0]
            t = t @ np.linalg.inv(ref)[:, None]
        if axis == 1:  # back from the transposed geometry: swap x and y components
            t = t[..., ::-1, ::-1]
            out = t.transpose(0, 2, 3, 1)[..., :, None]  # (B, 2, 2, n, 1)
        else:
            out = t.transpose(0, 2, 3, 1)[..., None, :]  # (B, 2, 2, 1, m)

        return out


class Calibration:
    """Result of calibrate_boundary_layer(): the boundary_layer, the stack
    with the boundary layer, the scanned widths, the relative rms residual
    of the order amplitudes for each width (TE and TM together) and the
    residual of the base stack without a boundary layer
    (residual_base)."""

    def __init__(self, boundary_layer, stack, widths, residual, residual_base):
        self.boundary_layer, self.stack = boundary_layer, stack
        self.widths, self.residual = widths, residual
        self.residual_base = residual_base


def calibrate_boundary_layer(rigorous, layouts, NA, wavelength, magnification=4.0, base=None,
                             widths=None):
    """Fit a boundary layer model to rigorous mask diffraction.

    The boundary layer model (mask.BoundaryLayer) adds strips of width w
    with the transmissions t_TE (E along the edge) and t_TM (E across) at
    the edges of the absorber of a thin or film mask. For a given width the
    order amplitudes are linear in t_TE and t_TM, so these follow by linear
    least squares from the rigorous orders at normal incidence; the width is
    scanned.

    Parameters
    ----------
    rigorous : RigorousMask
    layouts : sequence of MaskLayout
        1D layouts with lines along y (pitch_x), e.g. several pitches and
        CDs; all orders that can reach the pupil (``|m|*lambda/p <= 2*NA``) are
        fitted.
    NA, wavelength, magnification : numbers
        Of the projector. Wavelength in nm.
    base : ThinMask or FilmMask, optional
        The stack that gets the boundary layer (default: the FilmMask of the
        layers of the rigorous mask).
    widths : array, optional
        Widths to scan (wafer scale; default 0.5 to 15 nm).

    Returns
    -------
    Calibration
    """

    import copy

    from .mask import BoundaryLayer

    base = rigorous.film_mask() if base is None else base
    widths = np.linspace(0.5, 15.0, 30) if widths is None else np.asarray(widths, dtype=float)
    zero = np.zeros(1)
    J_clear, J_abs = (np.asarray(J)[0] for J in base.jones(zero, zero, NA, wavelength, magnification))
    data = []
    for layout in layouts:
        if layout.pitch_x is None or layout.pitch_y is not None:
            raise ValueError("calibrate_boundary_layer expects 1D layouts with lines along y")
        M = int(np.floor(2*NA*layout.pitch_x/wavelength))
        m = np.arange(-M, M + 1)
        J_o = rigorous.order_jones(layout, m, [0], zero, zero, NA, wavelength, magnification)[0][:, :, 0]
        J_region = ({"field": J_clear, "feature": J_abs} if layout.tone == "clear"
                    else {"field": J_abs, "feature": J_clear})
        data.append((layout, m, J_o, J_region))

    def fit(w):
        t, res2, norm2 = {}, 0.0, 0.0
        for comp, pol in ((0, "TM"), (1, "TE")):  # E_x across the lines along y: TM
            A, b = [], []
            for layout, m, J_o, J_region in data:
                c = layout.region_coefficients(m, [0], w)
                known = sum(c[r][0]*J_region[r][comp, comp] for r in ("field", "feature"))
                A.append(c["edge_y"][0])
                b.append(J_o[comp, comp] - known)
            A, b = np.concatenate(A), np.concatenate(b)
            t[pol] = np.vdot(A, b)/np.vdot(A, A).real
            res2 += np.sum(np.abs(b - A*t[pol])**2)
            norm2 += np.sum(np.abs(np.concatenate([J_o[comp, comp] for _, _, J_o, _ in data]))**2)
        return t, np.sqrt(res2/norm2)

    results = [fit(w) for w in widths]
    base_res2, norm2 = 0.0, 0.0
    for layout, m, J_o, J_region in data:
        c = layout.region_coefficients(m, [0])
        for comp in (0, 1):
            known = sum(c[r][0]*J_region[r][comp, comp] for r in ("field", "feature"))
            base_res2 += np.sum(np.abs(J_o[comp, comp] - known)**2)
            norm2 += np.sum(np.abs(J_o[comp, comp])**2)
    residual = np.array([r for _, r in results])
    i = int(np.argmin(residual))
    bl = BoundaryLayer(widths[i], results[i][0]["TE"], results[i][0]["TM"])
    stack = copy.copy(base)
    stack.boundary_layer = bl

    return Calibration(bl, stack, widths, residual, np.sqrt(base_res2/norm2))


def _transposed(layout):
    """The layout with x and y exchanged."""

    from .mask import MaskLayout

    return MaskLayout(layout.pitch_y, layout.pitch_x, [(y0, x0, b, a) for x0, y0, a, b in layout.features],
                      tone=layout.tone, name=layout.name)


def is_rigorous(stack):
    """True for mask stacks that give the Jones matrices of the orders
    themselves (order_jones())."""

    return hasattr(stack, "order_jones")


__all__ = ["Layer", "rcwa", "RCWAResult", "RigorousMask", "is_rigorous", "Calibration",
           "calibrate_boundary_layer"]
