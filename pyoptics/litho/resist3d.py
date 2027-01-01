"""Chemically amplified resist in three dimensions: contact holes and pillars.

The resist chain of `pyoptics.litho.resist` (exposure, post-exposure bake
with acid diffusion, quencher and amplification, Mack development with an
eikonal development front) on an x-y-z grid that spans one period of a
layout periodic in x and y (x and y periodic) and the resist thickness (z,
cell centers below the resist top):

1. Image in the resist (intensity_in_resist_3d()): ``|E|**2`` of a
   LithoSimulation with a WaferStack in every plane of the grid, relative
   to the open frame intensity incident on the stack, as in
   resist.intensity_in_resist().

2. Exposure: ``h_0 = 1 - exp(-C*D*I)`` (ResistModel.expose()).

3. PEB (bake_3d()): the reaction-diffusion equations of
   ResistModel.bake() with diffusion in x, y and z (FFT along x and y,
   cosine transform along z: no flux through the top and the bottom of the
   resist).

4. Development (develop_3d()): Mack rate and the arrival times of the
   development front from ``|grad T| = 1/r`` with T = 0 at the resist top.
   The same first order upwind (Godunov) discretization as resist.develop(),
   solved by vectorized iteration to its fixed point: each sweep updates
   all cells from their neighbours with the upwind formula, starting from
   T = infinity. The discrete solution is unique and causal (a cell
   depends only on earlier neighbours), so the iteration ends with the
   solution of fast marching after at most as many sweeps as the longest
   chain of cells the front passes.

5. Profile (profile_3d()): the outline of the first feature (an opening:
   a contact hole for a bright feature; or a pillar of resist for a dark
   one) in every plane of the grid, from rays through the feature center
   on which the development front at the develop time is found by
   bilinear interpolation of T. Per plane: the area, the equivalent
   diameter ``2*sqrt(area/pi)``, the CDs along x and y; through the resist:
   CDs at top, middle and bottom, sidewall angle, top loss, and whether a
   contact hole clears down to the bottom.

The x-z model of `pyoptics.litho.resist` is the cut through the contact
center, with the intensity and the chemistry taken as constant along y,
i.e. a trench instead of a hole. LatentImage3D.cut() gives that cut for a
comparison.

Lengths in nm, times in s, doses in mJ/cm**2.

References
----------
C. Mack, "Fundamental Principles of Optical Lithography: The Science of
Microfabrication", Wiley (2007).

J. A. Sethian, "Level Set Methods and Fast Marching Methods", 2nd ed.,
Cambridge University Press (1999).

H.-K. Zhao, "A fast sweeping method for Eikonal equations", Math. Comp. 74,
603-627 (2005).
"""

import numpy as np
from ..fft import dct, fft, idct, ifft, irfft, rfft
from .. import _numba
from scipy.ndimage import label
from scipy.optimize import brentq

from .resist import LatentImage, _front, _neutralize


class LatentImage3D:
    """Intensity in the resist on the grid x, y (one period each, periodic),
    z (cell centers of the resist thickness); I has shape
    (len(z), len(y), len(x)). center is the feature center (x, y), opening
    True if the feature is an opening in the resist (a bright feature on
    the mask)."""

    def __init__(self, x, y, z, I, center, opening, thickness, pitch_x, pitch_y):
        self.x, self.y, self.z, self.I = x, y, z, I
        self.center, self.opening = tuple(center), opening
        self.thickness, self.pitch_x, self.pitch_y = thickness, pitch_x, pitch_y

    @property
    def dx(self):
        """Grid step along x."""

        return self.pitch_x/len(self.x)

    @property
    def dy(self):
        """Grid step along y."""

        return self.pitch_y/len(self.y)

    @property
    def dz(self):
        """Grid step along z."""

        return self.thickness/len(self.z)

    def center_index(self):
        """Indices (i_x, i_y) of the grid point at the feature center."""

        return (int(np.argmin(np.abs(self.x - self.center[0]))),
                int(np.argmin(np.abs(self.y - self.center[1]))))

    def cut(self, direction="x"):
        """The cut through the feature center as a 2D resist.LatentImage.

        The x-z model of pyoptics.litho.resist on this cut takes the
        intensity as constant along the other direction.

        Parameters
        ----------
        direction : {"x", "y"}, optional
            Direction of the cut.

        Returns
        -------
        LatentImage
        """

        i_x, i_y = self.center_index()
        if direction == "x":
            return LatentImage(self.x, self.z, self.I[:, i_y, :], self.center[0], self.opening, self.thickness,
                               self.pitch_x)
        if direction == "y":
            return LatentImage(self.y, self.z, self.I[:, :, i_x], self.center[1], self.opening, self.thickness,
                               self.pitch_y)
        raise ValueError("direction must be 'x' or 'y'")


def intensity_in_resist_3d(sim, focus=0.0, N_x=64, N_y=None, N_z=32):
    """Image in the resist in 3D, over one period in x and y.

    Parameters
    ----------
    sim : LithoSimulation
        With a WaferStack and a layout periodic in x and y.
    focus : number, optional
        Position of the resist top relative to the focal plane.
    N_x, N_y : int, optional
        Grid points across one period in x and y (N_y default: the same
        spacing as in x).
    N_z : int, optional
        Cells through the resist thickness.

    Returns
    -------
    LatentImage3D
        Intensity relative to the open frame intensity incident on the
        stack.
    """

    if sim.wafer is None:
        raise ValueError("intensity_in_resist_3d needs a LithoSimulation with a WaferStack")
    L = sim.layout
    if L.pitch_x is None or L.pitch_y is None:
        raise ValueError("intensity_in_resist_3d needs a layout periodic in x and y")
    if N_y is None:
        N_y = max(2, int(round(N_x*L.pitch_y/L.pitch_x)))
    x0, y0 = L.features[0][:2]
    x = x0 + L.pitch_x*(np.arange(N_x)/N_x - 0.5)
    y = y0 + L.pitch_y*(np.arange(N_y)/N_y - 0.5)
    d = sim.wafer.thickness
    z = (np.arange(N_z) + 0.5)*d/N_z
    raw = sim.with_(normalize=False)
    I_0 = sim.with_(wafer=None, normalize=False).open_frame(focus)
    I = np.array([raw.image(x, y, focus, depth) for depth in z])/I_0

    return LatentImage3D(x, y, z, I, (x0, y0), L.feature_is_bright, d, L.pitch_x, L.pitch_y)


def _wavenumbers(shape, dx, dy, dz):
    """Squared wave numbers of the diffusion transforms (z: cosine, y: FFT,
    x: real FFT), broadcastable to the transformed array."""

    N_z, N_y, N_x = shape
    kz2 = (np.pi*np.arange(N_z)/(N_z*dz))**2
    ky2 = (2*np.pi*np.fft.fftfreq(N_y, dy))**2
    kx2 = (2*np.pi*np.fft.rfftfreq(N_x, dx))**2

    return kz2[:, None, None] + ky2[None, :, None] + kx2[None, None, :]


def _diffuse_3d(u, k2, s2):
    """Gaussian blur with variance s2, periodic in x and y, no flux through
    the top and the bottom."""

    if s2 == 0:
        return u
    U = fft(rfft(dct(u, type=2, axis=0, norm="ortho"), axis=2), axis=1)*np.exp(-0.5*s2*k2)

    return idct(irfft(ifft(U, axis=1), n=u.shape[2], axis=2), type=2, axis=0, norm="ortho")


def bake_3d(model, acid, dx, dy, dz):
    """Post exposure bake in 3D: acid diffusion, quenching, amplification.

    The equations and parameters of resist.ResistModel.bake(), with
    diffusion along x, y (periodic) and z.

    Parameters
    ----------
    model : resist.ResistModel
        The resist.
    acid : (N_z, N_y, N_x) array
        Acid after exposure.
    dx, dy : numbers
        Grid spacings in x and y.
    dz : number
        Spacing of the cell centers in z.

    Returns
    -------
    acid : (N_z, N_y, N_x) array
        Acid after the bake.
    m : (N_z, N_y, N_x) array
        Relative inhibitor concentration.
    """

    h = np.array(acid, dtype=float)
    k2 = _wavenumbers(h.shape, dx, dy, dz)
    dtau = 1.0/model.n_steps
    s2_h = model.diffusion_length**2*dtau
    s2_q = model.quencher_diffusion_length**2*dtau
    q = np.full_like(h, float(model.quencher))
    m = np.ones_like(h)
    has_q = model.quencher > 0
    if has_q and model.neutralization is None:
        h, q = _neutralize(h, q, None, 0.0)
    for _ in range(model.n_steps):
        m *= np.exp(-0.5*model.amplification*h*dtau)
        h = _diffuse_3d(h, k2, s2_h)
        if has_q:
            q = _diffuse_3d(q, k2, s2_q)
            h, q = _neutralize(h, q, model.neutralization, dtau)
        m *= np.exp(-0.5*model.amplification*h*dtau)

    return h, m


def _upwind(T, slowness, dx, dy, dz):
    """One Jacobi sweep of the Godunov upwind update of ``|grad T| = f``
    for all cells (periodic in x and y, T = 0 half a cell above the first
    row)."""

    inf = np.inf
    a = np.minimum(np.roll(T, 1, axis=2), np.roll(T, -1, axis=2))
    b = np.minimum(np.roll(T, 1, axis=1), np.roll(T, -1, axis=1))
    above = np.concatenate([np.zeros_like(T[:1]), T[:-1]])
    below = np.concatenate([T[1:], np.full_like(T[:1], inf)])
    h_above = np.full(T.shape[0], dz)
    h_above[0] = dz/2
    h_above = h_above[:, None, None]
    take_above = above + slowness*h_above <= below + slowness*dz
    c = np.where(take_above, above, below)
    h_c = np.where(take_above, h_above, dz)

    # sort the three neighbour values (with their spacings) by compare-exchange
    v = [a, b, c]
    h = [np.full_like(a, dx), np.full_like(b, dy), h_c]
    for i, j in ((0, 1), (1, 2), (0, 1)):
        swap = v[j] < v[i]
        v[i], v[j] = np.where(swap, v[j], v[i]), np.where(swap, v[i], v[j])
        h[i], h[j] = np.where(swap, h[j], h[i]), np.where(swap, h[i], h[j])
    v, h = np.array(v), np.array(h)
    w = 1/h**2
    f2 = slowness**2
    with np.errstate(invalid="ignore"):
        t = v[0] + slowness*h[0]
        for k in (2, 3):
            A = w[:k].sum(axis=0)
            B = (w[:k]*v[:k]).sum(axis=0)
            C = (w[:k]*v[:k]**2).sum(axis=0) - f2
            disc = B**2 - A*C
            t_k = (B + np.sqrt(np.maximum(disc, 0.0)))/A
            use = (t > v[k - 1]) & np.isfinite(v[k - 1]) & (disc >= 0) & (t_k >= v[k - 1])
            t = np.where(use, t_k, t)

    return t


@_numba.jit(parallel=True)
def _upwind_kernel(T, slowness, dx, dy, dz, out):  # pragma: no cover - compiled
    """`_upwind()` cell by cell (the same arithmetic), in parallel over z."""

    N_z, N_y, N_x = T.shape
    inf = np.inf
    for k in _numba.prange(N_z):
        h_above = dz/2 if k == 0 else dz
        for j in range(N_y):
            for i in range(N_x):
                s = slowness[k, j, i]
                a = min(T[k, j, i - 1], T[k, j, (i + 1) % N_x])
                b = min(T[k, j - 1, i], T[k, (j + 1) % N_y, i])
                above = 0.0 if k == 0 else T[k - 1, j, i]
                below = inf if k == N_z - 1 else T[k + 1, j, i]
                if above + s*h_above <= below + s*dz:
                    c, h_c = above, h_above
                else:
                    c, h_c = below, dz
                v0, v1, v2 = a, b, c
                h0, h1, h2 = dx, dy, h_c
                if v1 < v0:
                    v0, v1, h0, h1 = v1, v0, h1, h0
                if v2 < v1:
                    v1, v2, h1, h2 = v2, v1, h2, h1
                if v1 < v0:
                    v0, v1, h0, h1 = v1, v0, h1, h0
                w0, w1, w2 = 1/h0**2, 1/h1**2, 1/h2**2
                f2 = s**2
                t = v0 + s*h0
                if t > v1 and np.isfinite(v1):
                    A = w0 + w1
                    B = w0*v0 + w1*v1
                    C = w0*v0**2 + w1*v1**2 - f2
                    disc = B**2 - A*C
                    t_k = (B + np.sqrt(max(disc, 0.0)))/A
                    if disc >= 0 and t_k >= v1:
                        t = t_k
                if t > v2 and np.isfinite(v2):
                    A = w0 + w1 + w2
                    B = w0*v0 + w1*v1 + w2*v2
                    C = w0*v0**2 + w1*v1**2 + w2*v2**2 - f2
                    disc = B**2 - A*C
                    t_k = (B + np.sqrt(max(disc, 0.0)))/A
                    if disc >= 0 and t_k >= v2:
                        t = t_k
                out[k, j, i] = t


def develop_3d(rate, dx, dy, dz, max_sweeps=None):
    """Arrival times T of the development front in 3D.

    Solves ``|grad T| = 1/rate`` with T = 0 at the resist top (half a cell
    above the first row), periodic along x (axis 2) and y (axis 1), with the
    first order upwind scheme of resist.develop(), by Jacobi sweeps until
    nothing changes.

    Parameters
    ----------
    rate : array, shape (N_z, N_y, N_x)
        Development rate in the cells (positive).
    dx, dy, dz : numbers
        Grid spacings.
    max_sweeps : int, optional
        Upper limit of the sweeps (default: 4*(N_x + N_y + N_z)).

    Returns
    -------
    T : array, shape (N_z, N_y, N_x)
    """

    slowness = 1.0/np.asarray(rate, dtype=float)
    N_z, N_y, N_x = slowness.shape
    if max_sweeps is None:
        max_sweeps = 4*(N_x + N_y + N_z)
    T = np.full(slowness.shape, np.inf)
    U = np.empty_like(T)
    for _ in range(max_sweeps):
        if _numba.available:
            _upwind_kernel(T, slowness, float(dx), float(dy), float(dz), U)
        else:
            U = _upwind(T, slowness, dx, dy, dz)
        T_new = np.minimum(T, U)
        changed = T_new < T*(1 - 1e-13)
        T = T_new
        if not changed.any():
            break

    return T


class Profile3D:
    """Resist profile of a contact hole or pillar.

    Attributes: z (planes), theta (directions of the rays from the feature
    center, from the x axis), radius (shape (len(z), len(theta)), distance
    of the edge from the center, nan where the feature is not resolved in
    that plane or touches its neighbours), area, cd (equivalent diameter
    ``2*sqrt(area/pi)``), cd_x and cd_y (widths through the center), cd_top,
    cd_middle and cd_bottom (equivalent diameters at 10, 50 and 90 % of the
    thickness), sidewall_angle (degrees, 90 for vertical walls, < 90 for an
    opening that narrows towards the bottom or a pillar that widens),
    top_loss, cleared (a contact hole developed down to the bottom of the
    resist, or a pillar standing down to it) and opening."""

    def __init__(self, z, theta, radius, center, thickness, top_loss, opening):
        self.z, self.theta, self.radius = z, theta, radius
        self.center, self.thickness = center, thickness
        self.top_loss, self.opening = top_loss, opening
        dtheta = 2*np.pi/len(theta)
        self.area = 0.5*np.sum(radius**2, axis=1)*dtheta
        self.cd = 2*np.sqrt(self.area/np.pi)
        n = len(theta)
        self.cd_x = radius[:, 0] + radius[:, n//2]
        self.cd_y = radius[:, n//4] + radius[:, 3*n//4]
        self.cd_top, self.cd_middle, self.cd_bottom = (self.cd_at(f*thickness) for f in (0.1, 0.5, 0.9))

    @property
    def cleared(self):
        """True if the contact is open at the bottom."""

        return bool(np.isfinite(self.cd[-1]))

    def cd_at(self, z, which="cd"):
        """CD at the depth z (linear interpolation, nan if not resolved).

        Parameters
        ----------
        z : number or array
            Depth below the resist top.
        which : {"cd", "cd_x", "cd_y"}, optional
            Equivalent diameter or the width along x or y.

        Returns
        -------
        cd : number or array
        """

        return np.interp(z, self.z, getattr(self, which))

    def outline(self, z):
        """Edge of the feature in the plane nearest to the depth z.

        Parameters
        ----------
        z : number
            Depth below the resist top.

        Returns
        -------
        x, y : arrays
            Closed outline (nan if not resolved).
        """

        j = int(np.argmin(np.abs(self.z - z)))
        r = np.append(self.radius[j], self.radius[j, 0])
        th = np.append(self.theta, self.theta[0])

        return self.center[0] + r*np.cos(th), self.center[1] + r*np.sin(th)

    @property
    def sidewall_angle(self):
        """Mean angle of the sidewalls in degrees between 10 and 90 % of the
        height (90: vertical)."""

        rows = (self.z >= 0.1*self.thickness) & (self.z <= 0.9*self.thickness) & np.isfinite(self.cd)
        if rows.sum() < 2:
            return np.nan
        slope = np.polyfit(self.z[rows], self.cd[rows]/2, 1)[0]  # d(radius)/dz

        return 90.0 - np.degrees(np.arctan(-slope if self.opening else slope))


def _fronts(u_a, u_b, T_a, T_b, r_a, r_b, t):
    """resist._front() for arrays: position of the development front at the
    time t between the developed samples a and the undeveloped samples b."""

    tau_a, tau_b = 1/r_a, 1/r_b
    t_mid = T_a + (T_b - T_a)*tau_a/(tau_a + tau_b)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(t <= t_mid, 0.5*(t - T_a)/(t_mid - T_a), 0.5 + 0.5*(t - t_mid)/(T_b - t_mid))

    return u_a + np.clip(np.nan_to_num(f), 0.0, 1.0)*(u_b - u_a)


def _plane_edges(latent, T, rate, t, theta):
    """Distances of the edge of the feature from its center in the
    directions theta in one plane (all nan if the center is not inside the
    feature or the feature reaches the border of the unit cell, i.e. merges
    with its neighbours).

    The edge points are found between neighbouring cells along x and y as
    in the x-z model (resist._front(), which accounts for the development
    rate jumping by orders of magnitude across the edge); the distances in
    the directions theta are interpolated between them over the angle."""

    inside = T <= t if latent.opening else T > t
    i_x, i_y = latent.center_index()
    nan = np.full(len(theta), np.nan)
    if not inside[i_y, i_x]:
        return nan
    labels = label(inside)[0]
    feature = labels == labels[i_y, i_x]
    if feature[0].any() or feature[-1].any() or feature[:, 0].any() or feature[:, -1].any():
        return nan

    x_c, y_c = latent.center
    X, Y = latent.x - x_c, latent.y - y_c
    points = []
    for axis in (1, 0):  # neighbours along x, then along y
        sl_0 = (slice(None), slice(None, -1)) if axis == 1 else (slice(None, -1), slice(None))
        sl_1 = (slice(None), slice(1, None)) if axis == 1 else (slice(1, None), slice(None))
        F_0, F_1 = feature[sl_0], feature[sl_1]
        edge = F_0 != F_1
        jj, ii = np.nonzero(edge)
        # the developed side a and the resist side b of each edge
        dev_0 = (F_0 if latent.opening else ~F_0)[edge]
        T_0, T_1 = T[sl_0][edge], T[sl_1][edge]
        r_0, r_1 = rate[sl_0][edge], rate[sl_1][edge]
        if axis == 1:
            u_0, u_1, other = X[ii], X[ii + 1], Y[jj]
        else:
            u_0, u_1, other = Y[jj], Y[jj + 1], X[ii]
        pos = _fronts(np.where(dev_0, u_0, u_1), np.where(dev_0, u_1, u_0), np.where(dev_0, T_0, T_1),
                      np.where(dev_0, T_1, T_0), np.where(dev_0, r_0, r_1), np.where(dev_0, r_1, r_0), t)
        points.append(np.column_stack([pos, other] if axis == 1 else [other, pos]))
    points = np.concatenate(points)
    phi = np.arctan2(points[:, 1], points[:, 0]) % (2*np.pi)
    r = np.hypot(points[:, 0], points[:, 1])
    order = np.argsort(phi)

    return np.interp(theta, phi[order], r[order], period=2*np.pi)


def profile_3d(latent, arrival, develop_time, rate=None, n_theta=72):
    """Resist profile of the first feature from the arrival times of the
    development front.

    Parameters
    ----------
    latent : LatentImage3D
        Grid and feature of the simulation.
    arrival : (N_z, N_y, N_x) array
        Arrival times of the development front at the cell centers.
    develop_time : number
        Develop time (s).
    rate : (N_z, N_y, N_x) array, optional
        Development rate (nm/s), used for the top loss as in
        resist.profile().
    n_theta : int, optional
        Number of rays from the feature center (a multiple of 4).

    Returns
    -------
    Profile3D
    """

    if n_theta % 4:
        raise ValueError("n_theta must be a multiple of 4")
    theta = 2*np.pi*np.arange(n_theta)/n_theta
    if rate is None:
        rate = np.ones_like(arrival)
    radius = np.array([_plane_edges(latent, T, r, develop_time, theta) for T, r in zip(arrival, rate)])

    # top loss in the column farthest from the openings (the corner of the cell), or at the
    # center of a pillar
    i_x, i_y = (0, 0) if latent.opening else latent.center_index()
    z = latent.z
    zs, Ts = np.concatenate([[0.0], z]), np.concatenate([[0.0], arrival[:, i_y, i_x]])
    rs = np.concatenate([[rate[0, i_y, i_x]], rate[:, i_y, i_x]])
    if Ts[-1] <= develop_time:
        top_loss = latent.thickness
    else:
        k = int(np.argmax(Ts > develop_time))
        top_loss = _front(zs[k - 1], zs[k], Ts[k - 1], Ts[k], rs[k - 1], rs[k], develop_time)

    return Profile3D(z, theta, radius, latent.center, latent.thickness, top_loss, latent.opening)


class ResistResult3D:
    """Result of process_3d(): the latent image, the dose, the acid after
    exposure (acid_0) and after the bake (acid), the inhibitor concentration
    m, the development rate, the arrival times of the development front,
    the develop time and the profile; all arrays of shape
    (N_z, N_y, N_x)."""

    def __init__(self, latent, dose, acid_0, acid, inhibitor, rate, arrival, develop_time, profile):
        self.latent, self.dose = latent, dose
        self.acid_0, self.acid, self.inhibitor = acid_0, acid, inhibitor
        self.rate, self.arrival, self.develop_time = rate, arrival, develop_time
        self.profile = profile

    @property
    def resist(self):
        """True where resist remains after development."""

        return self.arrival > self.develop_time


def process_3d(model, latent, dose, n_theta=72):
    """Expose, bake and develop in 3D.

    Parameters
    ----------
    model : resist.ResistModel
        The resist.
    latent : LatentImage3D
        From intensity_in_resist_3d().
    dose : number
        mJ/cm**2.
    n_theta : int, optional
        Rays of the profile, see profile_3d().

    Returns
    -------
    ResistResult3D
    """

    acid_0 = model.expose(latent.I, dose)
    acid, m = bake_3d(model, acid_0, latent.dx, latent.dy, latent.dz)
    rate = model.rate(m)
    T = develop_3d(rate, latent.dx, latent.dy, latent.dz)

    return ResistResult3D(latent, dose, acid_0, acid, m, rate, T, model.develop_time,
                          profile_3d(latent, T, model.develop_time, rate, n_theta))


def dose_to_size_3d(model, latent, cd_target, depth=0.5, which="cd", doses=(1.0, 300.0), n_scan=16,
                    n_theta=24):
    """Dose that prints cd_target at a relative depth of the resist, in 3D.

    A geometric scan of n_scan doses brackets the solution, refined by root
    finding; the lowest dose found is returned.

    Parameters
    ----------
    model : resist.ResistModel
        The resist.
    latent : LatentImage3D
        From intensity_in_resist_3d().
    cd_target : number
        Target CD (nm).
    depth : number, optional
        Relative depth, 0: top, 1: bottom of the resist.
    which : {"cd", "cd_x", "cd_y"}, optional
        Equivalent diameter or the width along x or y.
    doses : (number, number), optional
        Range of doses in mJ/cm**2.
    n_scan : int, optional
        Doses of the initial scan.
    n_theta : int, optional
        Rays of the profile during the search.

    Returns
    -------
    dose : number
        Dose in mJ/cm**2; nan if no dose in the range prints cd_target.
    """

    z = depth*latent.thickness

    def error(dose):
        return process_3d(model, latent, dose, n_theta).profile.cd_at(z, which) - cd_target

    scan = np.geomspace(doses[0], doses[1], n_scan)
    e_prev = error(scan[0])
    for k in range(1, n_scan):
        e = error(scan[k])
        if np.isfinite(e_prev) and np.isfinite(e) and e_prev*e <= 0:
            return brentq(error, scan[k - 1], scan[k], xtol=1e-4*scan[k - 1])
        if np.isfinite(e_prev) != np.isfinite(e):
            # the feature appears or disappears at this depth between the two doses: bisect for
            # the edge of the window, then look for the root on the resolved side
            lo, hi = scan[k - 1], scan[k]
            for _ in range(12):
                mid = np.sqrt(lo*hi)
                if np.isfinite(error(mid)) == np.isfinite(e_prev):
                    lo = mid
                else:
                    hi = mid
            a, b = (scan[k - 1], lo) if np.isfinite(e_prev) else (hi, scan[k])
            e_a, e_b = error(a), error(b)
            if np.isfinite(e_a) and np.isfinite(e_b) and e_a*e_b <= 0:
                return brentq(error, a, b, xtol=1e-4*a)
        e_prev = e

    return np.nan


__all__ = ["LatentImage3D", "intensity_in_resist_3d", "bake_3d", "develop_3d", "Profile3D", "profile_3d",
           "ResistResult3D", "process_3d", "dose_to_size_3d"]
