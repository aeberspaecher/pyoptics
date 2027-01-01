"""Exposure over wafer topography: the image inside a resist that covers
steps and patterns of earlier layers, computed rigorously with the RCWA.

`pyoptics.litho.wafer.WaferStack` treats the wafer as a stack of plane
films, so each image-forming plane wave stays one plane wave and the
standing waves are the only effect of the substrate. Real wafers carry the
patterns of the earlier layers: steps (mesas, trenches, isolation), lines
of polysilicon or metal under a planarizing film. They scatter the light
sideways. Two classic effects follow:

- Reflective notching: the sloped sidewall of a reflective step mirrors
  light sideways into a region of the resist that the mask keeps dark, and
  a resist line that runs across or along the step gets a notch.
- Swing over topography: a resist that planarizes is thinner over a mesa
  than next to it, so the energy coupled into the resist, and with it the
  CD, follows the swing curve from one region to the next.

Geometry: the wafer is periodic along x and y with the periods of the
topography (a supercell; a direction in which the topography is invariant
takes the period of the mask layout). Each period of the topography must be
an integer multiple of the mask pitch in that direction, so that every
diffraction order of the mask is an order of the wafer grating. The stack
is a sequence of layers from the top, each a `rcwa2d.Layer2D` (a background
index and axis-parallel rectangles, repeated periodically; sloped walls are
staircases of thin layers), between the medium of the projector (immersion
water or air) and the substrate.

Method: for each source point and polarization state the projector gives
the tangential field (E_x, E_y) of all image-forming plane waves at the top
of the stack (in the medium, with focus, aberrations and the obliquity of
`LithoSimulation`). They share the transverse wave vector of the source
point up to multiples of 2*pi/period, so they are the incident orders of a
single crossed grating problem, which is solved with the 2D RCWA of
`pyoptics.litho.rcwa2d` (Li's factorization, enhanced transmittance
matrices; notebook 813, 2D RCWA for contacts). Unlike `rcwa2d.rcwa2d()`,
the solver here keeps the mode amplitudes c+ and c- of every layer, so the
field inside the layers follows from ::

    E_t(z) = W (exp(i*gamma*k_0*z) c+ + exp(i*gamma*k_0*(d - z)) c-),
    h_t(z) = V (exp(i*gamma*k_0*z) c+ - exp(i*gamma*k_0*(d - z)) c-),

with z below the top of the layer of thickness d. E_x and E_y are
synthesized from D_x = E_xx E_x and D_y = E_yy E_y (Li's matrices, so the
components normal to a wall keep their jump) and E_z from
D_z = -(K_x h_y - K_y h_x), each divided by the local permittivity. The
intensity ``|E|**2`` is summed over the source with the weights of the
illumination and normalized to the aerial open frame in the medium, as
`resist.intensity_in_resist()` does. For a topography of plane films it
equals that of a `WaferStack` (test_litho_topography checks this). The
wafer side is always vectorial; a scalar projector (vectorial=False) only
changes the fields it delivers to the top of the stack.

develop_over_topography() runs the resist chain of `pyoptics.litho.resist`
(exposure, bake, Mack development with fast marching) on such an image:
the acid is generated only in the resist, the developer passes the medium
at once and does not attack the other materials. Acid that diffuses out of
the resist during the bake is lost, a simple approximation of the walls.

Cost: one crossed grating problem per batch of source points, with
(2M + 1)(2N + 1) orders; 1D topographies (N = 0) are cheap even with
periods of several micrometres, 2D ones need modest orders.

Convention: fields vary as exp(i(k.r - omega*t)), absorbing media have
n + i*k with k > 0.

Units: lengths and wavelengths in nm (any other unit works if it is used
throughout).

References
----------
T. Matsuzawa, A. Moniwa, N. Hasegawa and H. Sunami, "Two-dimensional
simulation of photolithography on reflective stepped substrate", IEEE
Trans. Comput.-Aided Des. 6, 446-451 (1987).

K. H. Tadros, A. R. Neureuther, J. K. Gamelin and R. Guerrieri,
"Investigation of reflective notching with massively parallel simulation",
Proc. SPIE 1264, 322-333 (1990).

T. V. Pistor and A. R. Neureuther, "Simulation of reflective notching with
TEMPEST", Proc. SPIE 3051 (1997).

A. Erdmann, C. K. Kalus, T. Schmoeller, Y. Klyonova, T. Sato, A. Endo,
T. Shibata and Y. Kobayashi, "Rigorous simulation of exposure over
nonplanar wafers", Proc. SPIE 5040 (2003).

F. Shao, P. Evanschitzky, T. Fühner and A. Erdmann, "Rigorous diffraction
simulations of topographic wafer stacks in double patterning",
Microelectron. Eng. 86, 289 (2009).

L. Li, "New formulation of the Fourier modal method for crossed
surface-relief gratings", J. Opt. Soc. Am. A 14, 2758-2767 (1997).

C. Mack, "Fundamental Principles of Optical Lithography: The Science of
Microfabrication", Wiley (2007).

A. Erdmann, "Optical and EUV Lithography: A Modeling Perspective", SPIE Press
(2021).
"""

import numpy as np

from .rcwa import _homogeneous
from .rcwa2d import Layer2D, _layer_modes_2d
from .resist import _edges, develop
from ..utils import keyword_options


MEDIUM = complex(-1.0)  # placeholder for the medium of the projector (above a conformal resist)


def _complex(nk):
    """(n, k) or a complex number -> complex index."""

    if np.ndim(nk) == 0:
        return complex(nk)
    return complex(nk[0]) + 1j*float(nk[1])


class Topography:
    """A wafer with topography: layers between the medium and the substrate.

    Parameters
    ----------
    layers : sequence of rcwa2d.Layer2D
        From the top of the wafer down. A rectangle size of np.inf (or at
        least the period) fills that direction.
    substrate : complex or (n, k)
    resist : complex or (n, k)
        Index of the resist (marks the resist in the images).
    period_x, period_y : numbers or None
        Periods of the topography; None: invariant in that direction (all
        rectangles must then fill it).
    name : str, optional
    """

    def __init__(self, layers, substrate, resist, period_x=None, period_y=None, name=None):
        self.layers = list(layers)
        self.substrate = _complex(substrate)
        self.resist = _complex(resist)
        self.period_x, self.period_y = period_x, period_y
        self.name = name or "topography"
        for layer in self.layers:
            for x0, y0, a, b, n in layer.rectangles:
                if (period_x is None and a < np.inf) or (period_y is None and b < np.inf):
                    raise ValueError("rectangles must fill a direction without a period")

    @property
    def height(self):
        """Total thickness of the layers."""

        return float(sum(layer.thickness for layer in self.layers))

    @property
    def interfaces(self):
        """Depths of the layer boundaries below the top, from 0 to height."""

        return np.concatenate([[0.0], np.cumsum([layer.thickness for layer in self.layers])])

    def _layers_for(self, period_x, period_y, n_medium=1.0):
        """Layer2D with the rectangle sizes clipped to the supercell periods
        and the medium placeholder replaced by n_medium."""

        def sub(n):
            return complex(n_medium) if n == MEDIUM else n

        out = []
        for layer in self.layers:
            rects = [(x0, y0, min(a, period_x), min(b, period_y), sub(n)) for x0, y0, a, b, n in layer.rectangles]
            out.append(Layer2D(layer.thickness, sub(layer.background), rects))

        return out

    def index(self, x, y, z, period_x=None, period_y=None, n_medium=1.0):
        """Complex refractive index on the grid z (depth below the top,
        values beyond the stack give the substrate), y, x; shape
        (len(z), len(y), len(x)); n_medium above a conformal resist."""

        Px = self.period_x or period_x or 1.0
        Py = self.period_y or period_y or 1.0
        x, y, z = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (x, y, z))
        edges = self.interfaces
        out = np.full((len(z), len(y), len(x)), self.substrate, dtype=complex)
        X, Y = np.meshgrid(x, y)
        for k, layer in enumerate(self._layers_for(Px, Py, n_medium)):
            rows = (z >= edges[k]) & (z < edges[k + 1])
            if np.any(rows):
                out[rows] = np.sqrt(layer.permittivity(X, Y, Px, Py))
        out[z < 0] = np.nan

        return out

    # builders:

    @classmethod
    def flat(cls, wafer):
        """Plane films of a `WaferStack` (no topography), e.g. as a check."""

        films = [(n + 1j*k, t) for n, k, t in wafer.above] + [(wafer.resist_n, wafer.thickness)] \
            + [(n + 1j*k, t) for n, k, t in wafer.below]
        layers = [Layer2D(t, n) for n, t in films]

        return cls(layers, wafer.substrate, wafer.resist_n, name=wafer.name)

    @classmethod
    @keyword_options
    def mesa(cls, resist, height, width, period=None, material=None, *, substrate=(0.883, 2.778), below=(),
             sidewall_angle=90.0, n_slices=None, planarized=True, barc=None, length=np.inf,
             period_y=None, center=(0.0, 0.0), name=None):
        """Resist over mesas (lines or islands of a material) on a substrate.

        The mesas are repeated with the periods; a wide mesa at a long
        period is a step up and a step down, narrow ones at a short period
        are a pattern of an earlier layer (e.g. polysilicon lines).

        Parameters
        ----------
        resist : (n, k, thickness)
            Thickness of the resist in the field (between the mesas). Without
            a BARC a planarized resist is thinner over the mesas by their
            height; on a planarizing BARC it is the same everywhere.
        height : number
            Height of the mesas.
        width, length : numbers
            Size of the mesas at their base along x and y; np.inf: invariant
            in that direction (width=np.inf with a finite length are lines
            along x, the default length=np.inf lines along y).
        period, period_y : numbers
            Periods along x and y (None for an invariant direction).
        material : complex or (n, k), optional
            Material of the mesas (default: the substrate).
        substrate : (n, k), optional
            Default: silicon at 193 nm.
        below : sequence of (n, k, thickness), optional
            Plane films between the mesas and the substrate, from the top.
        sidewall_angle : number, optional
            Angle of the walls to the substrate in degrees (90: vertical).
            Sloped walls become a staircase of n_slices layers.
        n_slices : int, optional
            Default: 1 for vertical walls, otherwise one per 10 nm of height
            (at least 4).
        planarized : bool, optional
            True: the resist (and the BARC) fill up to a plane top. False:
            conformal resist of the same thickness everywhere, whose top
            steps up by the height above the base of the mesa (no BARC).
        barc : (n, k, thickness), optional
            A planarizing BARC that fills between the mesas and covers them
            with the given thickness (only for planarized=True).
        center : (x, y), optional
            Center of a mesa.
        name : str, optional

        Returns
        -------
        Topography
        """

        n_r = _complex(resist[:2])
        d = float(resist[2])
        n_m = _complex(material) if material is not None else _complex(substrate)
        x0, y0 = center
        if n_slices is None:
            n_slices = 1 if sidewall_angle >= 90.0 else max(4, int(np.ceil(height/10.0)))
        slope = 0.0 if sidewall_angle >= 90.0 else 1/np.tan(np.radians(sidewall_angle))
        h = height/n_slices
        if min(width, length) - 2*height*slope <= 0:
            raise ValueError("the walls meet below the top of the mesa")
        if barc is not None and not planarized:
            raise ValueError("a BARC needs planarized=True")
        fill = n_r if barc is None else _complex(barc[:2])
        if d <= height and (barc is None or not planarized):
            raise ValueError("the resist must be thicker than the mesas")
        if not planarized:  # the resist top steps up by the height above the mesa base
            layers = [Layer2D(height, MEDIUM, [(x0, y0, width, length, n_r)]), Layer2D(d - height, n_r)]
        elif barc is None:
            layers = [Layer2D(d - height, n_r)]
        else:
            layers = [Layer2D(d, n_r), Layer2D(barc[2], fill)]
        for i in range(n_slices):  # from the top of the mesa down
            grow = 2*slope*(height - h*(i + 0.5))  # base size minus the size at this slice
            layers.append(Layer2D(h, fill, [(x0, y0, width - grow, length - grow, n_m)]))
        layers += [Layer2D(t, _complex((n, k))) for n, k, t in below]

        return cls(layers, substrate, n_r, period, period_y, name=name or "mesa")


def _solve_fields(layers, period_x, period_y, M, N, Kx, Ky, n_in, n_out, k0, e_inc,
                  factorization="li"):
    """Enhanced transmittance solution of a crossed grating stack for given
    incident orders, keeping the mode amplitudes of all layers.

    Parameters
    ----------
    layers : list of Layer2D (clipped to the periods)
    Kx, Ky : arrays (B, N_o)
    e_inc : array (B, 2 N_o, S)
        Tangential E (E_x of all orders, then E_y) of the incident orders,
        for S incident fields per batch entry.

    Returns
    -------
    list of dicts per layer (from the top): W, V, gamma, c_plus, c_minus,
    E (E_z matrix or eps), E_xx, E_yy, uniform; and r (B, 2N_o, S).
    """

    B, No = Kx.shape
    W_I, V_I, _, _ = _homogeneous(complex(n_in)**2, Kx, Ky)
    _, V_II, _, _ = _homogeneous(complex(n_out)**2, Kx, Ky)
    f = np.broadcast_to(np.eye(2*No, dtype=complex), (B, 2*No, 2*No))
    g = V_II
    store = []
    for layer in reversed(layers):
        if layer.is_uniform:
            eps = layer.background**2
            W, V, gamma, _ = _homogeneous(eps, Kx, Ky)
            mats = (eps, eps, eps)
        else:
            mats = layer.matrices(period_x, period_y, M, N, factorization)
            W, V, gamma = _layer_modes_2d(layer, period_x, period_y, M, N, Kx, Ky, factorization)
        X = np.exp(1j*gamma*k0*layer.thickness)
        Wf, Vg = np.linalg.solve(W, f), np.linalg.solve(V, g)
        a, b = (Wf + Vg)/2, (Wf - Vg)/2
        a_inv_X = np.linalg.inv(a)*X[:, None, :]
        XbaX = X[:, :, None]*(b @ a_inv_X)
        f = W + W @ XbaX
        g = V - V @ XbaX
        store.append(dict(W=W, V=V, gamma=gamma, b=b, a_inv_X=a_inv_X, mats=mats,
                          uniform=layer.is_uniform, thickness=layer.thickness))

    h_inc = V_I @ e_inc
    A = np.concatenate([np.concatenate([-W_I, f], axis=2),
                        np.concatenate([V_I, g], axis=2)], axis=1)
    sol = np.linalg.solve(A, np.concatenate([e_inc, h_inc], axis=1))
    r, T = sol[:, :2*No], sol[:, 2*No:]
    out = []
    for s in reversed(store):  # top down
        T_next = s["a_inv_X"] @ T
        s["c_plus"], s["c_minus"] = T, s["b"] @ T_next
        T = T_next
        out.append(s)

    return out, r


def _layer_field_coefficients(s, Kx, Ky, z, k0):
    """Fourier coefficients of D_x, D_y, D_z in a layer at the local depths
    z, shape (B, S, 3, N_o, len(z))."""

    W, V, gamma = s["W"], s["V"], s["gamma"]
    phi_p = np.exp(1j*gamma[:, :, None]*k0*z[None, None, :])  # (B, 2N_o, Z)
    phi_m = np.exp(1j*gamma[:, :, None]*k0*(s["thickness"] - z)[None, None, :])
    cp, cm = s["c_plus"], s["c_minus"]  # (B, 2N_o, S)
    u_p = cp[:, :, :, None]*phi_p[:, :, None, :]
    u_m = cm[:, :, :, None]*phi_m[:, :, None, :]
    E = np.einsum("bij,bjsz->bisz", W, u_p + u_m)
    h = np.einsum("bij,bjsz->bisz", V, u_p - u_m)
    No = Kx.shape[1]
    E_x, E_y = E[:, :No], E[:, No:]
    h_x, h_y = h[:, :No], h[:, No:]
    eps, E_xx, E_yy = s["mats"]
    if s["uniform"]:
        D_x, D_y = eps*E_x, eps*E_y
    else:
        D_x = np.einsum("ij,bjsz->bisz", E_xx, E_x)
        D_y = np.einsum("ij,bjsz->bisz", E_yy, E_y)
    D_z = -(Kx[:, :, None, None]*h_y - Ky[:, :, None, None]*h_x)

    return np.stack([D_x, D_y, D_z], axis=2).transpose(0, 3, 2, 1, 4)  # (B, S, 3, N_o, Z)


class TopographyImage:
    """Intensity over topography on a grid: x, y, z (depth below the top
    of the stack) and I of shape (len(z), len(y), len(x)), relative to the
    aerial open frame in the medium. index is the refractive index on the
    grid, in_resist marks the resist, medium the medium of the projector
    (above a conformal resist). I_xyz are the three components."""

    def __init__(self, x, y, z, I_xyz, index, resist, medium_index, period_x, period_y):
        self.x, self.y, self.z = x, y, z
        self.I_xyz = I_xyz
        self.I = I_xyz.sum(axis=0)
        self.index = index
        self.in_resist = np.isclose(index, resist)
        self.medium = np.isclose(index, medium_index) & ~self.in_resist
        self.period_x, self.period_y = period_x, period_y

    def resist_image(self):
        """I in the resist, nan elsewhere."""

        return np.where(self.in_resist, self.I, np.nan)

    @property
    def dx(self):
        """Grid step along x."""

        return self.x[1] - self.x[0] if len(self.x) > 1 else self.period_x

    @property
    def dz(self):
        """Grid step along z."""

        return self.z[1] - self.z[0] if len(self.z) > 1 else 1.0


def _supercell(topo, layout, axis):
    """Period of the supercell along an axis and the factor q (topography
    period / mask pitch)."""

    P_t = topo.period_x if axis == 0 else topo.period_y
    P_m = layout.pitch_x if axis == 0 else layout.pitch_y
    if P_t is None:
        return (P_m if P_m is not None else 1.0), 1
    if P_m is None:
        return P_t, 0
    q = P_t/P_m
    if abs(q - round(q)) > 1e-6 or round(q) < 1:
        raise ValueError("the topography period must be an integer multiple of the mask pitch "
                         f"({P_t} vs. {P_m})")

    return P_t, int(round(q))


@keyword_options
def image_over_topography(sim, topography, x, z, y=0.0, *, focus=0.0, n_orders=None, batch=None,
                          factorization="li", field_bytes=64*2**20):
    """Image inside a wafer with topography.

    Parameters
    ----------
    sim : LithoSimulation
        Layout, mask stack, illumination and projector (its wafer is ignored).
    topography : Topography
    x, y : arrays or numbers
        Lateral positions (wafer scale, same coordinates as the layout).
    z : array
        Depths below the top of the stack (within the stack).
    focus : number, optional
        Position of the top of the stack relative to the focal plane.
    n_orders : (M, N), optional
        Orders -M..M along x and -N..N along y of the wafer RCWA; default:
        enough for the mask orders and 1.5 times the orders that propagate
        in the densest material along the topography.
    batch : int, optional
        Source points per RCWA batch.
    factorization : "li" or "laurent", optional
    field_bytes : int, optional
        Memory for the fields of a batch on the grid (the depths are done
        in chunks).

    Returns
    -------
    TopographyImage
    """

    P = sim.projector
    layout = sim.layout
    wl, k0, n_in = P.wavelength, P.k0, P.n
    x, y, z = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (x, y, z))
    Px, q_x = _supercell(topography, layout, 0)
    Py, q_y = _supercell(topography, layout, 1)
    m_mask, n_mask, f_x, f_y = sim.orders()
    if n_orders is None:
        layers = topography.layers
        n_max = max([abs(complex(topography.substrate).real)]
                    + [abs(l.background.real) for l in layers]
                    + [abs(r[4].real) for l in layers for r in l.rectangles])

        def default(P_t, q, m):
            if P_t is None:
                return q*np.max(np.abs(m))
            return max(q*np.max(np.abs(m)) + 2, int(np.ceil(1.5*n_max*P_t/wl)))

        n_orders = (default(topography.period_x, q_x, m_mask), default(topography.period_y, q_y, n_mask))
    M, N = n_orders
    if q_x*np.max(np.abs(m_mask)) > M or q_y*np.max(np.abs(n_mask)) > N:
        raise ValueError("n_orders too small for the orders of the mask")
    m_w = np.tile(np.arange(-M, M + 1), 2*N + 1)
    n_w = np.repeat(np.arange(-N, N + 1), 2*M + 1)
    No = len(m_w)
    # flat wafer order index of each mask order (n, m)
    idx = ((q_y*n_mask[:, None] + N)*(2*M + 1) + (q_x*m_mask[None, :] + M)).ravel()

    layers = topography._layers_for(Px, Py, n_in)
    edges = topography.interfaces
    index = topography.index(x, y, z, Px, Py, n_in)

    # the projector's fields of the orders at the top of the stack (no wafer)
    aerial = sim.with_(wafer=None, normalize=False)
    rigorous = hasattr(sim.stack, "order_jones")
    if not rigorous:
        coeffs = sim._region_coefficients(layout, m_mask, n_mask)
        regions = list(coeffs)
        C = np.array([coeffs[r] for r in regions])
    weights, jones = sim._polarization_table()
    ill = sim.illumination
    if batch is None:
        batch = max(1, int(2**27//(16*(2*No)**2*max(1, len(layers)))))
    Wx = np.exp(2j*np.pi*np.outer(x, m_w[:2*M + 1])/Px)  # (len(x), 2M + 1)
    Wy = np.exp(2j*np.pi*np.outer(y, np.arange(-N, N + 1))/Py)  # (len(y), 2N + 1)
    I_xyz = np.zeros((3, len(z), len(y), len(x)))
    eps_grid = index**2

    for start in range(0, len(ill.s_x), batch):
        sl = slice(start, start + batch)
        s_x, s_y = ill.s_x[sl], ill.s_y[sl]
        passed, pupil, G = aerial._transfer(s_x, s_y, f_x, f_y, [focus], 0.0)
        if not np.any(passed):
            continue
        if rigorous:
            J_o = sim.stack.order_jones(layout, m_mask, n_mask, s_x, s_y, P.NA, wl, P.magnification)
            E_pupil = np.einsum("pijnm,psj->psinm", J_o, jones[sl])
        else:
            J = sim._region_jones(s_x, s_y)
            J = np.stack([J[r] for r in regions], axis=1)
            V_ = np.einsum("prij,psj->psri", J, jones[sl])
            E_pupil = np.einsum("psri,rnm->psinm", V_, C)
        H = np.einsum("ijpnm,psjnm->psinm", G, E_pupil)  # (points, states, 3, n_y, n_x)
        F = pupil[0][:, None, None]*H  # (points, states, 3, n_y, n_x)
        B, S = F.shape[:2]
        w = weights[sl]  # (points, states)
        e_inc = np.zeros((B, 2*No, S), dtype=complex)
        Ft = F[:, :, :2].reshape(B, S, 2, -1)  # tangential, mask orders flattened (n, m)
        e_inc[:, idx, :] = Ft[:, :, 0].transpose(0, 2, 1)
        e_inc[:, No + idx, :] = Ft[:, :, 1].transpose(0, 2, 1)

        Kx = P.NA*s_x[:, None] + m_w[None, :]*wl/Px
        Ky = P.NA*s_y[:, None] + n_w[None, :]*wl/Py
        stack, _ = _solve_fields(layers, Px, Py, M, N, Kx, Ky, n_in, topography.substrate, k0, e_inc,
                                 factorization)
        for k, s in enumerate(stack):
            rows = np.flatnonzero((z >= edges[k]) & ((z < edges[k + 1]) | ((k == len(stack) - 1)
                                                                          & (z <= edges[k + 1]))))
            # depths in chunks, so that the fields of a chunk stay within field_bytes
            chunk = max(1, int(field_bytes//(16*B*S*3*len(y)*len(x))))
            for c in range(0, len(rows), chunk):
                r = rows[c:c + chunk]
                D = _layer_field_coefficients(s, Kx, Ky, z[r] - edges[k], k0)  # (B, S, 3, No, Z)
                D = D.reshape(B, S, 3, 2*N + 1, 2*M + 1, len(r))
                E = np.einsum("yn,bscnmz,xm->bsczyx", Wy, D, Wx, optimize=True)/eps_grid[r][None, None, None]
                I_xyz[:, r] += np.einsum("bs,bsczyx->czyx", w, E.real**2 + E.imag**2)

    I_0 = aerial.open_frame(focus)

    return TopographyImage(x, y, z, I_xyz/I_0, index, topography.resist, n_in, Px, Py)


class TopographyResist:
    """Result of develop_over_topography(): the image, the dose, the acid
    after exposure and bake, the inhibitor m, the development rate, the
    arrival times T and resist (True where resist remains); arrays of shape
    (len(z), len(x)) of an x-z cut."""

    def __init__(self, image, dose, acid_0, acid, inhibitor, rate, arrival, develop_time, resist):
        self.image, self.dose = image, dose
        self.acid_0, self.acid, self.inhibitor = acid_0, acid, inhibitor
        self.rate, self.arrival, self.develop_time = rate, arrival, develop_time
        self.resist = resist

    def cd(self, row, x_center, opening=False):
        """Width of the resist line (or of the opening) around x_center in a
        row of the grid, with the development front interpolated between
        the cells as in `resist.profile()` (periodic in x; nan if the
        feature is absent or not closed). Other materials count as
        developed for a line and as resist for an opening."""

        x, P = self.image.x, self.image.period_x
        n = len(x)
        i_c = int(np.argmin(np.abs((x - x_center + P/2) % P - P/2)))
        shift = n//2 - i_c
        in_resist = np.roll(self.image.in_resist[row, 0], shift)
        T = np.roll(self.arrival[row], shift)
        T = np.where(in_resist, T, 1e30 if opening else 0.0)
        rate = np.where(in_resist, np.roll(self.rate[row], shift), 1.0)
        xs = x[i_c] + (np.arange(n) - n//2)*self.image.dx
        left, right = _edges(xs, T, rate, self.develop_time, n//2, opening)

        return right - left


def develop_over_topography(model, image, dose, open_rate=1e4, inert_rate=1e-6):
    """Exposure, bake and development of the resist over topography.

    Parameters
    ----------
    model : resist.ResistModel
    image : TopographyImage
        An x-z cut (one y) on a uniform x grid over one period (periodic,
        endpoint excluded) and uniform z cells from the top of the stack
        (cell centers, e.g. (arange(N_z) + 0.5)*height/N_z).
    dose : number
        mJ/cm**2.
    open_rate, inert_rate : numbers, optional
        Development rates (nm/s) in the medium (developer present) and in
        the other materials (not developed).

    Returns
    -------
    TopographyResist
    """

    I = image.I[:, 0]
    in_resist = image.in_resist[:, 0]
    medium = image.medium[:, 0]
    acid_0 = np.where(in_resist, model.expose(I, dose), 0.0)
    acid, m = model.bake(acid_0, image.dx, image.dz)
    m = np.where(in_resist, m, 1.0)
    rate = np.where(in_resist, model.rate(m), np.where(medium, open_rate, inert_rate))
    T = develop(rate, image.dx, image.dz)
    resist = in_resist & (T > model.develop_time)

    return TopographyResist(image, dose, acid_0, acid, m, rate, T, model.develop_time, resist)


__all__ = ["Topography", "TopographyImage", "image_over_topography", "develop_over_topography",
           "TopographyResist"]
