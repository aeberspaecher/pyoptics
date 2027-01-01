"""Inverse lithography: a pixelated mask (and optionally a pixelated source)
optimized by gradients through the SOCS kernels.

Model-based OPC (opc.model_opc) moves the edges of the target polygons.
Inverse lithography (ILT) instead treats the mask as an image: one period
is cut into n_y x n_x pixels, each with a clear fraction p in [0, 1], and
the pixels are found by minimizing the difference between the printed and
the target pattern. The mask can take any shape, so SRAFs, serifs and
hammerheads appear by themselves, but so do shapes that a mask writer
cannot make; the regularization below keeps the mask manufacturable.

Forward model
-------------
The Fourier coefficients of a mask of constant pixels are exact sums over
the pixels (no aliasing, any order)::

    C[n, m] = sinc(m/n_x) sinc(n/n_y)/(n_x n_y) sum_{j, l} p[l, j] exp(-i (f_m x_j + f_n y_l)),

with the pixel centers x_j, y_l, i.e. C = A_y p A_x^T. The mask spectrum is
a = a_absorber + Delta*C with the Jones matrix difference Delta of clear and
absorber (ThinMask, FilmMask at normal incidence, as in hopkins.TCC). The
image at the pixel centers is that of truncated SOCS (hopkins.SOCS)::

    I(r) = sum_k lambda_k |E_k(r)|^2,  E_k = W_y (phi_k * a) W_x^T,

normalized by the open frame. A sigmoid resist Z = 1/(1 + exp(-s (d I - t)))
(steepness s, dose d, threshold t) turns it into a printed pattern between
0 (resist stays) and 1 (cleared), compared with the target T (1 where the
target is bright: the clear area of a clear field layout, the features of a
dark field layout).

Gradients
---------
With g = dC/dI on the grid, the gradient of the cost with respect to the
real pixels is (Wirtinger calculus, the adjoint of every linear map)::

    dC/dp = 2 Re sum_k lambda_k A_y^H [conj(Delta phi_k) * W_y^H (g E_k) conj(W_x)] conj(A_x),

one coherent image and one back projection per kernel: the cost of a
gradient is about twice that of an image, whatever the number of pixels.
For joint source and mask optimization the image is a sum over the
symmetry groups of a pixelated source (source_opt.SourcePixels), each with
its own TCC and kernels, I = sum_g w_g I_g / sum_g w_g O_g (O_g the open
frame of group g), linear in the weights up to the normalization, so the
gradient with respect to w_g is sum_r g(r) (I_g(r) - I(r) O_g)/sum w O.

Cost and regularization
-----------------------
All terms are lengths in nm (an area divided by the perimeter of the
target), so that the weights compare directly:

- fidelity: sum over foci and doses of the squared pattern error
  sum (Z - T)^2 times the pixel area, divided by the target perimeter (the
  mean edge error of the sigmoid pattern);
- total variation: weight times the perimeter of the mask divided by that
  of the target (smoothed TV of p): penalizes jagged and complex masks;
- grey levels: weight times sum 4 p (1 - p) times the pixel area divided
  by the target perimeter: drives the pixels to 0 or 1;
- minimum feature size: the optimized variables theta in [0, 1] are
  blurred with a Gaussian (standard deviation blur, periodic), then
  projected with a smoothed Heaviside step of increasing steepness beta
  (continuation over betas). Features and spaces narrower than about the
  blur length cannot appear (density filter and projection of topology
  optimization).

L-BFGS-B minimizes the cost for each beta. The result is binarized at
p = 0.5; mask_rule_check() counts what still violates a minimum width and
space, and PixelMask.layout() turns the binary mask into a MaskLayout of
rectangles that every other part of the toolbox images (Abbe's method,
resist, process windows).

References
----------
Y. Granik, "Fast pixel-based mask optimization for inverse lithography",
J. Micro/Nanolith. MEMS MOEMS 5, 043002 (2006).

A. Poonawala and P. Milanfar, "Mask design for optical microlithography: an
inverse imaging problem", IEEE Trans. Image Process. 16, 774-788 (2007).

X. Ma and G. R. Arce, "Computational Lithography", Wiley (2010).

F. Wang, B. S. Lazarov and O. Sigmund, "On projection methods, convergence
and robust formulations in topology optimization", Struct. Multidisc. Optim.
43, 767-784 (2011).

A. E. Rosenbluth et al., "Optimum mask and source patterns to print a given
shape", J. Microlith. Microfab. Microsyst. 1, 13-30 (2002).
"""

from collections import namedtuple

import numpy as np

from .hopkins import TCC
from .imaging import LithoSimulation
from .mask import MaskLayout
from .. import _numba
from .. import fft as _fft
from ..utils import keyword_options


class PixelMask:
    """Pixel grid of one period of a mask.

    Parameters
    ----------
    pitch_x, pitch_y : numbers
        Periods (both directions periodic).
    n_x : int
        Pixels along x.
    n_y : int, optional
        Pixels along y; default: square pixels (rounded).

    Attributes
    ----------
    x, y : arrays
        Pixel centers, from -pitch/2 + dx/2 to pitch/2 - dx/2.
    dx, dy : numbers
        Pixel sizes.
    """

    def __init__(self, pitch_x, pitch_y, n_x, n_y=None):
        if pitch_x is None or pitch_y is None:
            raise ValueError("pixel masks need a 2D periodic layout")
        self.pitch_x, self.pitch_y = float(pitch_x), float(pitch_y)
        self.n_x = int(n_x)
        self.n_y = int(round(n_x*pitch_y/pitch_x)) if n_y is None else int(n_y)
        self.dx, self.dy = self.pitch_x/self.n_x, self.pitch_y/self.n_y
        self.x = -self.pitch_x/2 + (np.arange(self.n_x) + 0.5)*self.dx
        self.y = -self.pitch_y/2 + (np.arange(self.n_y) + 0.5)*self.dy

    @property
    def shape(self):
        """Number of pixels (n_y, n_x)."""

        return self.n_y, self.n_x

    @property
    def area(self):
        """Area of a pixel."""

        return self.dx*self.dy

    def analysis(self, m, n):
        """Matrices A_x (len(m), n_x) and A_y (len(n), n_y) with the Fourier
        coefficients C = A_y p A_x^T of a pixel mask p."""

        m, n = np.atleast_1d(m), np.atleast_1d(n)
        A_x = np.sinc(m/self.n_x)[:, None]/self.n_x*np.exp(-2j*np.pi*np.outer(m, self.x)/self.pitch_x)
        A_y = np.sinc(n/self.n_y)[:, None]/self.n_y*np.exp(-2j*np.pi*np.outer(n, self.y)/self.pitch_y)

        return A_x, A_y

    def coefficients(self, p, m, n):
        """Fourier coefficients (len(n), len(m)) of the clear fraction p."""

        A_x, A_y = self.analysis(m, n)

        return A_y @ np.asarray(p, dtype=float) @ A_x.T

    def rasterize(self, layout, supersample=4):
        """Clear fraction of each pixel for a layout (area fraction from
        supersample^2 points per pixel)."""

        if layout.pitch_x != self.pitch_x or layout.pitch_y != self.pitch_y:
            raise ValueError("the layout must have the pitches of the pixel grid")
        k = (np.arange(supersample) + 0.5)/supersample - 0.5
        xs = (self.x[:, None] + k[None, :]*self.dx).ravel()
        ys = (self.y[:, None] + k[None, :]*self.dy).ravel()
        t = layout.transmission(xs, ys, t_clear=1.0, t_absorber=0.0).real

        return t.reshape(self.n_y, supersample, self.n_x, supersample).mean(axis=(1, 3))

    def layout(self, p, tone="dark", name=None):
        """MaskLayout of the binary mask p > 0.5: runs of pixels along x,
        merged across rows where they agree, as rectangles.

        Parameters
        ----------
        p : array (n_y, n_x)
            Clear fraction.
        tone : {"dark", "clear"}, optional
            "dark": the rectangles are the clear pixels in an absorber
            field; "clear": the absorber pixels in a clear field. Both image
            the same; the one with fewer rectangles is cheaper.
        name : str, optional

        Returns
        -------
        MaskLayout
        """

        B = np.asarray(p) > 0.5
        if tone == "clear":
            B = ~B
        elif tone != "dark":
            raise ValueError("tone must be 'clear' or 'dark'")
        rects, open_runs = [], {}
        for i in range(self.n_y + 1):
            runs = set()
            if i < self.n_y:
                row = np.concatenate([[False], B[i], [False]]).astype(int)
                d = np.diff(row)
                runs = set(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
            for run in list(open_runs):
                if run not in runs:
                    rects.append((run, open_runs.pop(run), i))
            for run in runs:
                open_runs.setdefault(run, i)
        features = []
        for (j_a, j_b), i_a, i_b in rects:
            features.append((-self.pitch_x/2 + 0.5*(j_a + j_b)*self.dx,
                             -self.pitch_y/2 + 0.5*(i_a + i_b)*self.dy,
                             (j_b - j_a)*self.dx, (i_b - i_a)*self.dy))

        return MaskLayout(self.pitch_x, self.pitch_y, features, tone=tone, name=name)


def perimeter(B, dx, dy):
    """Perimeter of a binary pattern on a periodic pixel grid (edges between
    pixels that differ, in units of length)."""

    B = np.asarray(B, dtype=bool)

    return dy*np.sum(B != np.roll(B, 1, axis=1)) + dx*np.sum(B != np.roll(B, 1, axis=0))


def _disk(radius_x, radius_y):
    rx, ry = int(np.floor(radius_x)), int(np.floor(radius_y))
    j, i = np.meshgrid(np.arange(-rx, rx + 1), np.arange(-ry, ry + 1))

    return (j/max(radius_x, 1E-9))**2 + (i/max(radius_y, 1E-9))**2 <= 1 + 1E-9


def mask_rule_check(p, pixels, min_width, min_space=None, shape="square"):
    """Pixels that violate a minimum width or space of a binary mask.

    A shape passes the width rule where it survives a morphological opening
    with a square of side min_width (or a disk of that diameter): it is a
    union of such squares; a space passes where the absorber survives the
    opening with min_space. The grid is periodic. Squares suit Manhattan
    masks (rectangles pass whole); disks also flag the corners of shapes,
    which no mask writer makes sharp.

    Parameters
    ----------
    p : array (n_y, n_x)
        Clear fraction (binarized at 0.5).
    pixels : PixelMask
    min_width : number
        Minimum width of the clear shapes.
    min_space : number, optional
        Minimum width of the absorber between clear shapes; default:
        min_width.
    shape : {"square", "disk"}, optional
        Structuring element.

    Returns
    -------
    width, space : bool arrays (n_y, n_x)
        Clear pixels in features narrower than min_width; absorber pixels in
        spaces narrower than min_space.
    """

    from scipy import ndimage

    B = np.asarray(p) > 0.5
    min_space = min_width if min_space is None else min_space

    if shape not in ("square", "disk"):
        raise ValueError("shape must be 'square' or 'disk'")

    def opening(A, d):
        if shape == "square":
            S = np.ones((max(1, int(round(d/pixels.dy))), max(1, int(round(d/pixels.dx)))), dtype=bool)
        else:
            S = _disk(0.5*d/pixels.dx - 0.5, 0.5*d/pixels.dy - 0.5)
        r_y, r_x = S.shape[0]//2, S.shape[1]//2
        pad = ((2*r_y, 2*r_y), (2*r_x, 2*r_x))
        Ap = np.pad(A, pad, mode="wrap")
        O = ndimage.binary_dilation(ndimage.binary_erosion(Ap, S), S)

        return O[2*r_y:2*r_y + A.shape[0], 2*r_x:2*r_x + A.shape[1]]

    return B & ~opening(B, min_width), ~B & ~opening(~B, min_space)


class _FixedOrders(LithoSimulation):
    """A simulation with given diffraction orders (common orders for the
    TCCs of all source groups)."""

    def __init__(self, sim, orders):
        LithoSimulation.__init__(self, sim.layout, sim.stack, sim.illumination, sim.projector,
                                 sim.wafer, sim.normalize)
        self._orders = orders

    def orders(self):
        return self._orders


def _blur_kernel(shape, dx, dy, sigma):
    """Fourier transform of a periodic Gaussian blur (standard deviation
    sigma) on the pixel grid."""

    if not sigma:
        return None
    k_x = 2*np.pi*np.fft.fftfreq(shape[1], dx)
    k_y = 2*np.pi*np.fft.fftfreq(shape[0], dy)

    return np.exp(-0.5*sigma**2*(k_y[:, None]**2 + k_x[None, :]**2))


def _blur(u, K):
    return u if K is None else _fft.ifft2(_fft.fft2(u)*K).real


def _project(u, beta, eta=0.5):
    """Smoothed Heaviside step (Wang, Lazarov and Sigmund 2011) and its
    derivative."""

    if beta is None or beta <= 0:
        return u, np.ones_like(u)
    a, b = np.tanh(beta*eta), np.tanh(beta*(1 - eta))
    t = np.tanh(beta*(u - eta))

    return (a + t)/(a + b), beta*(1 - t**2)/(a + b)


def _tv(p, dx, dy, eps):
    """Smoothed total variation sum sqrt(|grad p|^2 + eps^2) times the pixel
    area (a perimeter in units of length) and its gradient."""

    gx = (np.roll(p, -1, axis=1) - p)/dx
    gy = (np.roll(p, -1, axis=0) - p)/dy
    r = np.sqrt(gx**2 + gy**2 + eps**2)
    ux, uy = gx/r, gy/r
    grad = (np.roll(ux, 1, axis=1) - ux)/dx + (np.roll(uy, 1, axis=0) - uy)/dy

    return dx*dy*np.sum(r - eps), dx*dy*grad


ILTResult = namedtuple("ILTResult", ["mask", "binary", "theta", "weights", "illumination", "cost",
                                     "history"])
ILTResult.__doc__ = """Result of MaskOptimizer.optimize().

mask : clear fraction p (n_y, n_x) after blur and projection
binary : p > 0.5
theta : the optimized variables (before blur and projection)
weights : source group weights (sum 1), None without a source
illumination : the (optimized) Illumination
cost : dict of the terms of the cost at the end (nm)
history : total cost after each beta of the continuation
"""


@_numba.jit(parallel=True)
def _weighted_intensity_kernel(E, lam, out):  # pragma: no cover - compiled
    G, F, K, N_y, N_x = E.shape
    for idx in _numba.prange(G*F*N_y):
        g, r = idx//(F*N_y), idx % (F*N_y)
        f, y = r//N_y, r % N_y
        for x in range(N_x):
            out[g, f, y, x] = 0.0
        for k in range(K):
            lam_k = lam[g, f, k]
            for x in range(N_x):
                e = E[g, f, k, y, x]
                out[g, f, y, x] += lam_k*(e.real*e.real + e.imag*e.imag)


@_numba.jit(parallel=True)
def _scale_fields_kernel(E, s, out):  # pragma: no cover - compiled
    G, F, K, N_y, N_x = E.shape
    for idx in _numba.prange(G*F*K*N_y):
        g, r = idx//(F*K*N_y), idx % (F*K*N_y)
        f, r = r//(K*N_y), r % (K*N_y)
        k, y = r//N_y, r % N_y
        for x in range(N_x):
            out[g, f, k, y, x] = s[f, y, x]*E[g, f, k, y, x]


def _weighted_intensity(E, lam):
    """sum_k lam[g, f, k] |E[g, f, k]|**2, shape (groups, foci, n_y, n_x)
    (with numba in parallel and without the temporary arrays)."""

    if not _numba.available:
        return np.einsum("gfk,gfkyx->gfyx", lam, E.real**2 + E.imag**2)
    out = np.empty(E.shape[:2] + E.shape[3:])
    _weighted_intensity_kernel(np.ascontiguousarray(E), np.ascontiguousarray(lam, dtype=float), out)

    return out


def _scale_fields(E, s):
    """s[f, y, x]*E[g, f, k, y, x]."""

    if not _numba.available:
        return s[None, :, None]*E
    out = np.empty(E.shape, dtype=complex)
    _scale_fields_kernel(np.ascontiguousarray(E), np.ascontiguousarray(s, dtype=float), out)

    return out


class MaskOptimizer:
    """Inverse lithography: pixel mask (and source) optimization through
    the SOCS kernels.

    Parameters
    ----------
    sim : LithoSimulation
        Projector, mask stack (ThinMask or FilmMask without boundary
        layer), wafer stack, illumination and the target layout (2D
        periodic; its pitches are the period of the mask).
    n_pixels : int, optional
        Pixels along x (square pixels).
    foci : sequence, optional
        Foci at which the pattern counts.
    doses : sequence, optional
        Doses (factors of the normalized image) at which the pattern
        counts, e.g. the dose to size times (0.95, 1, 1.05) for a process
        window.
    threshold : number, optional
        Threshold of the resist (normalized intensity times dose).
    steepness : number, optional
        Steepness s of the sigmoid resist (per unit intensity).
    weights : array (foci, doses), optional
        Weights of the foci and doses in the fidelity (default: equal,
        summing to 1).
    target : array (n_y, n_x), optional
        Target pattern, 1 where the image should be bright; default: the
        clear area of the layout of sim at the pixel centers.
    source : SourcePixels, optional
        A pixelated source for joint source and mask optimization; the
        illumination of sim (whose points must lie on its grid) is the
        starting point.
    energy : number, optional
        Energy of the kept SOCS kernels (of each source group); None keeps
        all (exact Hopkins images).
    """

    @keyword_options
    def __init__(self, sim, n_pixels=64, foci=(0.0,), doses=(1.0,), threshold=0.3, *, steepness=50.0,
                 weights=None, target=None, source=None, energy=0.9999):
        stack = sim.stack
        if getattr(stack, "boundary_layer", None) is not None or hasattr(stack, "order_jones") \
                or hasattr(stack, "region_jones"):
            raise ValueError("pixel masks need a two-level mask stack without boundary layer "
                             "(ThinMask or FilmMask)")
        self.sim = sim
        self.pixels = PixelMask(sim.layout.pitch_x, sim.layout.pitch_y, n_pixels)
        self.foci = np.atleast_1d(np.asarray(foci, dtype=float))
        self.doses = np.atleast_1d(np.asarray(doses, dtype=float))
        self.threshold, self.steepness = threshold, steepness
        W = np.ones((len(self.foci), len(self.doses))) if weights is None else np.asarray(weights, float)
        self.fd_weights = W/W.sum()
        px = self.pixels
        if target is None:
            target = (px.rasterize(sim.layout, supersample=1) > 0.5).astype(float)
        self.target = np.asarray(target, dtype=float)
        self.target_perimeter = perimeter(self.target > 0.5, px.dx, px.dy)
        self.source = source

        sigma_max = sim.illumination.sigma_max if source is None else max(
            source.sigma_max, sim.illumination.sigma_max)
        P = sim.projector
        M, N = sim.layout.max_orders(P.NA, P.wavelength, sigma_max)
        m, n = np.arange(-M, M + 1), np.arange(-N, N + 1)
        orders = (m, n, 2*np.pi*m/px.pitch_x, 2*np.pi*n/px.pitch_y)
        self.m, self.n = m, n
        A_x, A_y = px.analysis(m, n)
        self._A_x, self._A_y = A_x, A_y
        W_x = np.exp(1j*np.outer(px.x, orders[2]))
        W_y = np.exp(1j*np.outer(px.y, orders[3]))
        self._W_x, self._W_y = W_x, W_y

        if source is None:
            sims, self.weights0 = [sim], np.ones(1)
            self.groups = None
        else:
            pol, dop = sim.illumination.polarization, sim.illumination.dop
            sims = [sim.with_(illumination=source.group_illumination(g, pol, dop), normalize=False)
                    for g in range(len(source))]
            self.weights0 = self.project(sim.illumination)
        kernels, eigenvalues, opens = [], [], []
        for s in sims:
            tcc = TCC(_FixedOrders(s, orders), self.foci)
            J = s._region_jones(np.zeros(1), np.zeros(1))
            J = {r: np.asarray(v)[0] for r, v in J.items()}
            J_abs = J["feature"] if s.layout.tone == "clear" else J["field"]
            jones = {"clear": J["clear"], "absorber": J_abs}
            n_y, n_x, n_c = tcc.shape
            delta = np.zeros((n_y, n_x), dtype=complex)
            delta[n_y//2, n_x//2] = 1.0
            a_abs = tcc.mask_vector({"absorber": delta}, jones).reshape(n_y, n_x, n_c)
            diff = tcc.mask_vector({"clear": np.ones((n_y, n_x)), "absorber": -np.ones((n_y, n_x))},
                                   jones).reshape(n_y, n_x, n_c)[0, 0]
            socs = tcc.socs(energy=energy)
            phi = socs.kernels.reshape(len(self.foci), n_y, n_x, n_c, -1)
            # psi_k = sum_c Delta_c phi_k[c], and the order amplitudes of the absorber
            psi = np.einsum("c,fnmck->fknm", diff, phi)
            b0 = np.einsum("nmc,fnmck->fknm", a_abs, phi)
            kernels.append((psi, b0))
            eigenvalues.append(socs.eigenvalues)
            opens.append(tcc.open_frame())
        K = max(e.shape[1] for e in eigenvalues)
        G, F = len(sims), len(self.foci)
        self._psi = np.zeros((G, F, K, len(n), len(m)), dtype=complex)
        self._b0 = np.zeros_like(self._psi)
        self._lam = np.zeros((G, F, K))
        for g, ((psi, b0), lam) in enumerate(zip(kernels, eigenvalues)):
            k = lam.shape[1]
            self._psi[g, :, :k], self._b0[g, :, :k], self._lam[g, :, :k] = psi, b0, lam
        self._open = np.array(opens)  # (groups, foci)

    # source:

    def project(self, illumination):
        """Group weights of an Illumination whose points lie on the grid of
        the source pixels."""

        px = self.source
        ij = px._ij(illumination.s_x, illumination.s_y)
        lookup = {tuple(p): k for k, p in enumerate(px._ij(px.s_x, px.s_y))}
        step = 2.0/(px.n_samples - 1)
        if not np.allclose(ij*step, np.column_stack([illumination.s_x, illumination.s_y])):
            raise ValueError("the source points are not on the pixel grid of the source")
        W = np.zeros(len(px))
        for p, w in zip(map(tuple, ij), illumination.weights):
            if p not in lookup:
                raise ValueError("source point outside sigma_max of the source pixels")
            W[px.group_of[lookup[p]]] += w

        return W/W.sum()

    def illumination(self, weights=None):
        """Illumination for source group weights (default: the start)."""

        if self.source is None:
            return self.sim.illumination
        w = self.weights0 if weights is None else weights
        ill = self.sim.illumination

        return self.source.illumination(w, ill.polarization, ill.dop)

    # imaging:

    def _fields(self, p, groups=slice(None)):
        """Coherent fields of the kernels of the groups, (groups, foci,
        kernels, n_y, n_x)."""

        C = self._A_y @ p @ self._A_x.T
        B = self._b0[groups] + self._psi[groups]*C

        return self._W_y @ B @ self._W_x.T

    def _images(self, p, w, groups=slice(None)):
        E = self._fields(p, groups)
        I_g = _weighted_intensity(E, self._lam[groups])
        D = np.einsum("g,gf->f", w, self._open)
        I = np.einsum("g,gfyx->fyx", w[groups], I_g)/D[:, None, None]

        return E, I_g, I, D

    def image(self, p, weights=None):
        """Normalized image at the pixel centers, (foci, n_y, n_x), of the
        clear fraction p."""

        w = self.weights0 if weights is None else np.asarray(weights, dtype=float)

        return self._images(np.asarray(p, dtype=float), w, np.flatnonzero(w > 0))[2]

    def printed(self, p, weights=None, sigmoid=False):
        """Printed pattern (foci, doses, n_y, n_x): 1 where the resist is
        cleared (threshold resist, or the sigmoid of the cost)."""

        I = self.image(p, weights)
        u = self.doses[None, :, None, None]*I[:, None] - self.threshold
        if sigmoid:
            return 0.5*(1 + np.tanh(0.5*self.steepness*u))

        return (u > 0).astype(float)

    def pattern_error(self, p, weights=None):
        """Area of the pixels printed wrong divided by the target perimeter
        (a mean edge placement error in units of length), (foci, doses),
        with a threshold resist."""

        Z = self.printed(p, weights)
        A = np.sum(Z != self.target[None, None], axis=(-2, -1))*self.pixels.area

        return A/self.target_perimeter

    # cost and gradient:

    def _cost(self, p, w, tv=0.0, grey=0.0, tv_eps=None, source_gradient=True):
        """Cost terms (nm) and the gradients with respect to p and w
        (source_gradient=False: only the groups with w > 0 are imaged, and
        the gradient with respect to w is None)."""

        px = self.pixels
        groups = slice(None) if source_gradient else np.flatnonzero(w > 0)
        E, I_g, I, D = self._images(p, w, groups)
        u = self.doses[None, :, None, None]*I[:, None] - self.threshold
        Z = 0.5*(1 + np.tanh(0.5*self.steepness*u))
        R = Z - self.target[None, None]
        scale = px.area/self.target_perimeter
        Wfd = self.fd_weights[:, :, None, None]
        fidelity = scale*np.sum(Wfd*R**2)
        dZ = self.steepness*Z*(1 - Z)
        g = scale*np.sum(Wfd*2*R*dZ*self.doses[None, :, None, None], axis=1)  # dC/dI, (foci, y, x)

        # mask: dI/dp through the kernels of every group, weights w_g/D_f
        gD = g/D[:, None, None]
        G = self._W_y.conj().T @ _scale_fields(E, gD) @ self._W_x.conj()
        lam = self._lam[groups]*w[groups, None, None]
        X = np.einsum("gfk,gfknm->nm", lam, self._psi[groups].conj()*G)
        grad_p = 2*(self._A_y.conj().T @ X @ self._A_x.conj()).real
        # source: (I_g - I O_g)/D
        grad_w = None
        if source_gradient:
            grad_w = (np.einsum("fyx,gfyx->g", gD, I_g)
                      - np.einsum("fyx,fyx,gf->g", gD, I, self._open))

        terms = {"fidelity": fidelity}
        cost = fidelity
        if tv:
            eps = 0.1/min(px.dx, px.dy) if tv_eps is None else tv_eps
            T, dT = _tv(p, px.dx, px.dy, eps)
            terms["tv"] = tv*T/self.target_perimeter
            cost = cost + terms["tv"]
            grad_p = grad_p + tv*dT/self.target_perimeter
        if grey:
            terms["grey"] = grey*scale*np.sum(4*p*(1 - p))
            cost = cost + terms["grey"]
            grad_p = grad_p + grey*scale*4*(1 - 2*p)
        terms["total"] = cost

        return terms, grad_p, grad_w

    def mask_from_theta(self, theta, blur=0.0, beta=None):
        """Clear fraction p from the variables theta (blur, projection)."""

        K = _blur_kernel(self.pixels.shape, self.pixels.dx, self.pixels.dy, blur)

        return _project(_blur(theta, K), beta)[0]

    @keyword_options
    def optimize(self, theta0=None, weights0=None, blur=0.0, betas=(2.0, 8.0, 32.0), tv=0.0,
                 *, grey=0.0, robust=0.0, max_iter=60, optimize_mask=True, optimize_source=None,
                 alternations=2, callback=None):
        """Minimize the cost.

        Parameters
        ----------
        theta0 : array (n_y, n_x), optional
            Start of the mask variables in [0, 1]; default: the target.
        weights0 : array, optional
            Start of the source group weights (default: the illumination
            of sim).
        blur : number, optional
            Standard deviation of the Gaussian filter of the mask variables
            (length): sets the minimum feature size, roughly 2-3 blur.
        betas : sequence, optional
            Steepness of the projection, one L-BFGS-B run each; None in it
            (or an empty sequence) means no projection.
        tv, grey : numbers, optional
            Weights of the total variation and the grey level penalty (nm).
        robust : number, optional
            Robust formulation (Wang, Lazarov and Sigmund 2011): the cost is
            the mean over the masks projected at the levels 0.5 - robust,
            0.5 and 0.5 + robust of the blurred variables, a dilated, the
            nominal and an eroded mask (their edges about
            blur*sqrt(2)*erfinv(2*robust) apart). The mask must print
            the target in all three versions: this gives the blur a true
            minimum length scale (a thin feature or gap that is right in one
            version vanishes or merges in another) and makes the mask
            robust against mask CD errors. Needs blur > 0.
        max_iter : int, optional
            Iterations of L-BFGS-B per beta.
        optimize_mask : bool, optional
            False keeps the mask at theta0 (source optimization only).
        optimize_source : bool, optional
            Default: True with source pixels.
        alternations : int, optional
            Joint source and mask optimization alternates, for each beta,
            between mask steps and source steps (alternations times, then a
            last mask step); each step lowers the cost, and the two kinds
            of variables need no common scaling.
        callback : callable, optional
            Called with (beta, terms) after each beta.

        Returns
        -------
        ILTResult
        """

        from scipy.optimize import minimize

        px = self.pixels
        theta = (self.target if theta0 is None else np.asarray(theta0, dtype=float)).copy()
        w = (self.weights0 if weights0 is None else np.asarray(weights0, dtype=float)).copy()
        if optimize_source is None:
            optimize_source = self.source is not None
        if optimize_source and self.source is None:
            raise ValueError("source optimization needs source pixels")
        if not optimize_mask and not optimize_source:
            raise ValueError("nothing to optimize")
        K = _blur_kernel(px.shape, px.dx, px.dy, blur)
        if robust and not blur:
            raise ValueError("the robust formulation needs a blur")
        etas = (0.5 - robust, 0.5, 0.5 + robust) if robust else (0.5,)
        history = []
        betas = list(betas) if betas else [None]

        def run(beta, mask, source):
            """One L-BFGS-B run over the mask variables, the source weights or
            both; returns the new theta and w."""

            n_m = theta.size if mask else 0

            def fun(v):
                th = v[:n_m].reshape(px.shape) if mask else theta
                ww = v[n_m:] if source else w
                u = _blur(th, K)
                total, g_u, g_w = 0.0, 0.0, 0.0
                for eta in etas:
                    p, dp = _project(u, beta, eta)
                    terms, gp, gw = self._cost(p, ww, tv, grey, source_gradient=source)
                    total, g_u = total + terms["total"], g_u + gp*dp
                    if source:
                        g_w = g_w + gw
                grad = []
                if mask:
                    grad.append(_blur(g_u, K).ravel()/len(etas))  # the Gaussian blur is self-adjoint
                if source:
                    grad.append(g_w/len(etas))

                return total/len(etas), np.concatenate(grad)

            v0, bounds = [], []
            if mask:
                v0.append(theta.ravel())
                bounds += [(0.0, 1.0)]*n_m
            if source:  # scale invariant: the largest weight is 1
                v0.append(w/w.max())
                bounds += [(0.0, 1.0)]*len(w)
            res = minimize(fun, np.concatenate(v0), jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": max_iter})
            th = res.x[:n_m].reshape(px.shape) if mask else theta
            ww = res.x[n_m:]/res.x[n_m:].sum() if source else w

            return th, ww

        for beta in betas:
            if optimize_mask and optimize_source:  # alternate: each step lowers the cost
                for _ in range(alternations):
                    theta, w = run(beta, True, False)
                    theta, w = run(beta, False, True)
                theta, w = run(beta, True, False)
            else:
                theta, w = run(beta, optimize_mask, optimize_source)
            p = _project(_blur(theta, K), beta)[0]
            terms = self._cost(p, w, tv, grey)[0]
            history.append(terms["total"])
            if callback is not None:
                callback(beta, terms)

        p = _project(_blur(theta, K), betas[-1])[0]
        terms = self._cost(p, w, tv, grey)[0]
        weights = w if self.source is not None else None

        return ILTResult(p, p > 0.5, theta, weights, self.illumination(w), terms, history)


__all__ = ["PixelMask", "MaskOptimizer", "ILTResult", "mask_rule_check", "perimeter"]
