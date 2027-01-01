"""A quasi-rigorous mask model: Kirchhoff plus a library of rigorous edge
spectra (edge domain decomposition).

What this is a guess at
-----------------------
HyperLith (Panoramic Technology) offers, between its Kirchhoff and its
rigorous (TEMPEST FDTD) mask models, a fast "QuasiRig" model. Its method is
not published. This module implements our best guess, the textbook way to
get close to rigorous mask diffraction at a fraction of its cost, and it
should not be read as a description of the commercial product: the
**edge domain decomposition method** (edge-DDM) of Adam and Neureuther,
the basis of most fast 3D mask models in OPC tools. The rigorous near
field of a mask is split into the thin mask (Kirchhoff) field and
corrections that live within about a wavelength of each edge. The
corrections depend on the materials on both sides of the edge, the
polarization (field along or across the edge) and the direction of
incidence, but not on the rest of the layout, so they are computed once,
rigorously, for isolated edges and then pasted onto every edge of any
layout. The boundary layer model (`pyoptics.litho.mask.BoundaryLayer`) is
the crudest version of the idea: a strip with one complex transmission per
polarization. The edge library keeps the full spectrum of the correction.

The model
---------
For an edge parallel to y at x_e, with level A on its left and B on its
right, the rigorous orders of a 1D layout of period P are (per
polarization, TE: E along the edge, TM: E across) ::

    J_rig(nu_m) = J_Kirchhoff(nu_m) + sum_edges exp(-2 pi i nu_m x_e)/P * D_AB(nu_m),

with nu_m = m/P and the Kirchhoff orders of the film model
(`multilevel.FilmLevelMask`: every level a laterally infinite film stack
at the angle of incidence). D_AB(nu) is the spectrum of the near field
correction of the edge, with its phase referred to the edge position; it
is smooth in nu because the correction is localized. It is calibrated
from 1D RCWA runs of a large period P_cal with one feature of level B in
the background A at several widths: for every order this gives a small
linear least squares problem for D_AB and D_BA (the left and the right
edge of the feature). At nu = 0 only their sum is determined and it is
split evenly (exact at normal incidence by mirror symmetry).

For a 2D layout of rectangles the edges are cut into segments between
regions of different levels (`LevelLayout.edges()`). A segment parallel to
y at x_e from y_a to y_b adds ::

    D_AB(nu_x) exp(-2 pi i nu_x x_e)/P_x * (1/P_y) int_{y_a}^{y_b} exp(-2 pi i nu_y y) dy,

to the TM channel (E_x) and the TE part to E_y; segments parallel to x
the same with x and y exchanged (the library is rotated by 90 degrees).

Incidence: the library is computed for source points along the edge
normal (sigma values `angles`, default only normal incidence, the
Hopkins approximation of the mask) and interpolated linearly in the
component of the source point across each edge. The component along the
edge (conical incidence) is ignored.

What it misses (and the notebook 815 (quasi-rigorous mask model) measures):
the interaction of edges closer than about a wavelength at mask scale
(the near fields of both edges of a narrow line or space overlap), the
corners of 2D features (the edge segments overlap there and corner
diffraction is not in the library), and conical incidence. Corner
corrections from a 2D rigorous library of corners would be the next step
of an edge-DDM.

Units: lengths and wavelengths in nm (any other unit works if it is used
throughout).

References
----------
K. Adam and A. R. Neureuther, "Domain decomposition methods for the rapid
electromagnetic simulation of photomask scattering", J. Microlith.
Microfab. Microsyst. 1, 253-269 (2002).

K. Adam, "Domain decomposition methods for the electromagnetic simulation
of scattering from three-dimensional structures with applications in
lithography", PhD thesis, University of California, Berkeley (2001).

J. Tirapu-Azpiroz, P. Burchard and E. Yablonovitch, "Boundary layer model
to account for thick mask effects in photolithography", Proc. SPIE 5040,
1611-1619 (2003).
"""

import numpy as np

from .mask import _rect_coeffs
from .multilevel import FilmLevelMask, LevelLayout, LevelStack, level_order_jones
from ..utils import keyword_options


class EdgeSpectrum:
    """Calibrated edge correction D_AB(nu) of one ordered pair of levels.

    Attributes
    ----------
    pair : (str, str)
        Levels left (A) and right (B) of an edge parallel to y.
    nu : array (n_nu,)
        Spatial frequencies (wafer scale, cycles per length unit).
    angles : array (n_s,)
        Source point coordinate across the edge (sigma).
    D : array (n_s, 2, n_nu)
        TE (index 0) and TM (1) corrections, unit of length (wafer scale).
    residual : array (n_s,)
        Relative rms residual of the least squares fit over the calibration
        widths.
    """

    def __init__(self, pair, nu, angles, D, residual):
        self.pair, self.nu, self.angles, self.D, self.residual = pair, nu, angles, D, residual

    def __call__(self, nu, s):
        """D at the frequencies nu (n,) for the source points s (B,):
        shape (B, 2, n)."""

        nu = np.asarray(nu, dtype=float)
        s = np.atleast_1d(np.asarray(s, dtype=float))
        Dn = np.empty((len(self.angles), 2, len(nu)), dtype=complex)
        for i in range(len(self.angles)):
            for p in range(2):
                Dn[i, p] = (np.interp(nu, self.nu, self.D[i, p].real)
                            + 1j*np.interp(nu, self.nu, self.D[i, p].imag))
        if len(self.angles) == 1:
            return np.broadcast_to(Dn[0], (len(s),) + Dn.shape[1:])
        idx = np.arange(len(self.angles), dtype=float)
        u = np.interp(s, self.angles, idx)
        i0 = np.clip(np.floor(u).astype(int), 0, len(self.angles) - 2)
        w = (u - i0)[:, None, None]

        return (1 - w)*Dn[i0] + w*Dn[i0 + 1]


class QuasiRigorousMask(LevelStack):
    """Kirchhoff (film) model plus rigorous edge corrections (edge-DDM),
    for 1D and 2D layouts of any number of levels.

    Our best guess at a "quasi-rigorous" mask model such as HyperLith's
    QuasiRig; see the module documentation.

    Parameters
    ----------
    slices, levels, substrate_n, exit_n, reference, normalize, name
        Materials, see `multilevel.LevelStack`.
    angles : sequence of numbers, optional
        Source point coordinates (sigma, across the edge) of the library;
        default (0,): normal incidence only.
    calibration_pitch : number, optional
        Period of the calibration gratings (wafer scale), default
        8*wavelength/NA.
    widths : sequence of numbers, optional
        Feature widths of the calibration as fractions of the period
        (default 0.231, 0.377, 0.533: their differences times
        the order index must stay away from integers, where the left and
        right edges cannot be told apart).
    n_orders : int, optional
        Orders of the calibration RCWA (default from the period).
    factorization : "li" or "laurent", optional
    """

    boundary_layer = None

    @keyword_options
    def __init__(self, slices, levels, substrate_n=1.563, exit_n=1.0, reference="clear", *, normalize=True,
                 angles=(0.0,), calibration_pitch=None, widths=(0.231, 0.377, 0.533), n_orders=None,
                 factorization="li", name=None):
        super().__init__(slices, levels, substrate_n, exit_n, reference, normalize,
                                                name)
        self.angles = np.sort(np.atleast_1d(np.asarray(angles, dtype=float)))
        self.calibration_pitch = calibration_pitch
        self.widths = tuple(widths)
        self.n_orders, self.factorization = n_orders, factorization
        self._library = {}
        self.calibration_runs = 0

    def film(self):
        """The Kirchhoff (film) part of the model."""

        return FilmLevelMask(**self._args())

    def region_jones(self, s_x, s_y, NA, wavelength, magnification):
        """Only "clear" (the open frame): the orders come from order_jones()."""

        return {"clear": np.broadcast_to(np.eye(2, dtype=complex), np.shape(s_x) + (2, 2))}

    def jones(self, s_x, s_y, NA, wavelength, magnification):
        """Jones matrices (clear, absorber) for the interface of the stacks: 1
        for the clear field, NaN for the absorber; the diffraction comes from
        `order_jones()`."""

        eye = np.broadcast_to(np.eye(2, dtype=complex), np.shape(s_x) + (2, 2))
        return eye, np.full_like(eye, np.nan)

    # the library:

    def _pitch(self, NA, wavelength):
        return 8*wavelength/NA if self.calibration_pitch is None else self.calibration_pitch

    def edge_spectrum(self, A, B, NA, wavelength, magnification):
        """Edge correction of an edge with level A on the left (x < x_e) and
        B on the right (calibrated on first use, together with (B, A)).

        Parameters
        ----------
        A, B : str
            Levels.
        NA, wavelength, magnification : numbers
            Of the projector. Wavelength in nm.

        Returns
        -------
        EdgeSpectrum
        """

        key = (A, B, NA, wavelength, magnification)
        if key not in self._library:
            self._calibrate(A, B, NA, wavelength, magnification)

        return self._library[key]

    def _calibrate(self, A, B, NA, wavelength, magnification):
        P = self._pitch(NA, wavelength)
        K = int(np.ceil(3*NA*P/wavelength))
        m = np.arange(-K, K + 1)
        nu = m/P
        s = self.angles
        film = self.film()
        R, X = [], []
        for frac in self.widths:
            W = frac*P
            layout = LevelLayout(P, None, [(0.0, 0.0, W, 0.0, B)], background=A)
            J_rig = level_order_jones(self, layout, m, [0], s, np.zeros_like(s), NA, wavelength,
                                      magnification, n_orders=self.n_orders, factorization=self.factorization)[..., 0, :]
            J_film = film.orders(layout, m, [0], s, np.zeros_like(s), NA, wavelength, magnification)[..., 0, :]
            self.calibration_runs += 1
            res = J_rig - J_film  # (n_s, 2, 2, n_m)
            R.append(np.stack([res[:, 1, 1], res[:, 0, 0]], axis=1))  # TE: E_y, TM: E_x
            X.append(np.stack([np.exp(2j*np.pi*nu*W/2), np.exp(-2j*np.pi*nu*W/2)], axis=-1)/P)
        R = np.array(R)  # (widths, n_s, 2, n_m)
        X = np.array(X)  # (widths, n_m, 2): left edge at -W/2 (A|B), right edge at +W/2 (B|A)
        Xp = np.linalg.pinv(X.transpose(1, 0, 2), rcond=1e-3)  # (n_m, 2, widths); min-norm split at nu = 0
        D = np.einsum("mew,wspm->espm", Xp, R)  # (2 edges, n_s, 2 pols, n_m)
        fit = np.einsum("wme,espm->wspm", X, D)
        residual = np.sqrt(np.sum(np.abs(fit - R)**2, axis=(0, 2, 3))/np.sum(np.abs(R)**2, axis=(0, 2, 3)))
        self._library[(A, B, NA, wavelength, magnification)] = EdgeSpectrum((A, B), nu, s, D[0], residual)
        self._library[(B, A, NA, wavelength, magnification)] = EdgeSpectrum((B, A), nu, s, D[1], residual)

    # orders:

    def order_jones(self, layout, m, n, s_x, s_y, NA, wavelength, magnification):
        """Jones matrices of the diffraction orders of a layout (1D or 2D).

        Parameters
        ----------
        layout : LevelLayout or MaskLayout
        m, n : int or arrays
            Order indices in x and y.
        s_x, s_y : numbers or arrays
            Source point coordinates (sigma).
        NA, wavelength, magnification : numbers
            Of the projector. Wavelength in nm.

        Returns
        -------
        J : array
            Shape (len(s_x), 2, 2, len(n), len(m)).
        """

        L = self.level_layout(layout)
        m, n = np.atleast_1d(m), np.atleast_1d(n)
        s_x, s_y = np.atleast_1d(np.asarray(s_x, dtype=float)), np.atleast_1d(np.asarray(s_y, dtype=float))
        J = np.array(self.film().orders(L, m, n, s_x, s_y, NA, wavelength, magnification), dtype=complex)
        J = J + self.edge_orders(L, m, n, s_x, s_y, NA, wavelength, magnification)

        return J

    def edge_orders(self, layout, m, n, s_x, s_y, NA, wavelength, magnification):
        """The edge corrections alone, shape (len(s_x), 2, 2, len(n), len(m))."""

        L = self.level_layout(layout)
        m, n = np.atleast_1d(m), np.atleast_1d(n)
        s_x, s_y = np.atleast_1d(np.asarray(s_x, dtype=float)), np.atleast_1d(np.asarray(s_y, dtype=float))
        Px, Py = L.pitch_x, L.pitch_y
        J = np.zeros((len(s_x), 2, 2, len(n), len(m)), dtype=complex)
        vertical, horizontal = L.edges()
        for x_e, y_c, length, A, B in vertical:
            D = self.edge_spectrum(A, B, NA, wavelength, magnification)(m/Px, s_x)  # (B, 2, n_m)
            phase = np.exp(-2j*np.pi*m*x_e/Px)/Px
            c = np.ones(len(n)) if Py is None else _rect_coeffs(n, Py, y_c, length)
            J[:, 1, 1] += c[None, :, None]*(D[:, 0]*phase)[:, None, :]  # TE: E_y along the edge
            J[:, 0, 0] += c[None, :, None]*(D[:, 1]*phase)[:, None, :]  # TM: E_x across
        for y_e, x_c, length, A, B in horizontal:
            D = self.edge_spectrum(A, B, NA, wavelength, magnification)(n/Py, s_y)  # (B, 2, n_n)
            phase = np.exp(-2j*np.pi*n*y_e/Py)/Py
            c = np.ones(len(m)) if Px is None else _rect_coeffs(m, Px, x_c, length)
            J[:, 0, 0] += (D[:, 0]*phase)[:, :, None]*c[None, None, :]  # TE: E_x along the edge
            J[:, 1, 1] += (D[:, 1]*phase)[:, :, None]*c[None, None, :]  # TM: E_y across

        return J


__all__ = ["QuasiRigorousMask", "EdgeSpectrum"]
