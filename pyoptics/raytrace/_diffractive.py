"""Gratings, diffractive optical elements and their Sweatt models.
"""

import copy
import warnings

import numpy as np
from numpy import pi

from ..bases import zernike_indices, zernike_nm, zernike_nm_gradient
from ..materials import transverse_basis
from ._base import _dot, _norm
from ._surfaces import Surface


class GratingSurface(Surface):
    """Ruled diffraction grating on a plane or curved surface.

    The grooves are the intersections of the surface with the planes
    ``u = j*period`` (j integer) of the local frame, where u is the local
    coordinate along the grating vector ``(cos(groove_angle'),
    sin(groove_angle'))`` and groove_angle' = groove_angle + pi/2: with the
    default groove_angle = 0 the grooves run along x and the grating
    disperses in the y-z plane. This is how gratings are ruled (equal
    spacing in projection, as on a Rowland or Offner grating).

    A ray of unit direction d meeting the surface at Q with the unit normal
    N leaves in the direction d' given by the vector grating equation on the
    tangent plane ::

        n' (d' - (d'.N) N) = n (d - (d.N) N) + m*wavelength/period * g_t,

    with g_t the projection of the local grating vector onto the tangent
    plane (the surface gradient of u, i.e. of the phase 2*pi*m*u/period).
    The normal component follows from the unit length of d': on the same side as d for a
    transmission grating, on the other side for a reflection grating
    (mirror=True). Orders that do not propagate give NaN (lost rays). For a
    plane transmission grating in the y-z plane this is ::

        n' sin(beta) = n sin(alpha) + m*wavelength/period,

    with alpha, beta the angles of the rays from the normal, positive for
    rays travelling towards +y of the local frame: order m > 0 is bent
    towards +y. A reflection grating uses the sign of m of the classical
    grating equation (as `echelle`) ::

        m*wavelength = period*(sin(alpha) + sin(beta)),

    with beta > 0 on the same side of the normal as alpha: the order m
    replaces the tangential term by n*(d.u) - m*wavelength/period, so that
    m = 0 is the specular ray and the Littrow order (alpha = beta, the light
    sent back) has m > 0 for light travelling towards +y. The optical path
    gains the grating phase (+-m*wavelength*u/period, the sign as for the
    direction), so that OPDs, spot diagrams and ray maps behind a grating
    are those of the diffracted wave.

    Only the directions are traced, not the efficiency (see
    `litho.rcwa` or `echelle.Echelle.efficiency()` for the power in an
    order). Paraxial data (pupils, powers, Seidel sums) treat the grating
    as its base mirror or refracting surface, without the anamorphic
    magnification of the grating; place a `CoordinateBreak` behind it to
    follow the diffracted beam. Polarization ray tracing treats it as the
    base surface. The compiled kernel does not cover gratings; systems
    with gratings are traced with NumPy.

    Parameters
    ----------
    R, thickness, ... : optional
        As for `Surface` (all keyword arguments are passed on), e.g.
        mirror=True for a reflection grating.
    period : number
        Groove spacing d in the length unit of the system (e.g. 1/1200 mm).
    order : int, optional
        Diffraction order m.
    groove_angle : number, optional
        Angle (radians) of the grooves with the local x axis.
    """

    has_seidel = False

    def __init__(self, R=np.inf, thickness=0.0, period=1e-3, order=1, groove_angle=0.0,
                 **kwargs):
        super().__init__(R, thickness, **kwargs)
        if not period > 0:
            raise ValueError("The grating period must be positive.")
        self.period = float(period)
        self.order = int(order)
        self.groove_angle = float(groove_angle)

    def __repr__(self):
        kind = "reflection" if self.mirror else "transmission"
        return ("GratingSurface(R={}, thickness={}, period={}, order={}, groove_angle={}, "
                "{})".format(self.R, self.thickness, self.period, self.order,
                             self.groove_angle, kind))

    @property
    def grating_vector(self):
        """Unit vector (local frame) across the grooves."""

        a = self.groove_angle + pi/2

        return np.array([np.cos(a), np.sin(a), 0.0])

    def with_order(self, order):
        """Copy of the grating in another diffraction order."""

        other = copy.copy(self)
        other.order = int(order)

        return other

    def deflect(self, Q, d, n1, n2, wavelength=None):
        """Diffract the directions d at the points Q into the order m.

        Parameters
        ----------
        Q : (N, 3) array
            Intersection points in the local frame of the surface.
        d : (N, 3) array
            Unit directions of the incident rays.
        n1, n2 : numbers
            Refractive indices in front of and behind the surface.
        wavelength : number
            Vacuum wavelength in the length unit of the system (passed by
            `System.trace()`).

        Returns
        -------
        d2 : array
            New unit directions, NaN for evanescent orders.
        dopl : array
            Optical path m*wavelength*u/period of the grating phase.
        """

        if wavelength is None:
            raise ValueError("A grating needs the wavelength.")
        N = self.normal(Q)
        g = self.grating_vector
        mu = self.order*wavelength/self.period
        cos_i = _dot(d, N)
        # tangential parts (in units of k_0):
        t_in = n1*(d - cos_i[:, None]*N)
        g_t = g[None, :] - _dot(np.broadcast_to(g, N.shape), N)[:, None]*N
        n_out = n1 if self.mirror else n2
        if self.mirror:
            mu = -mu
        t_out = t_in + mu*g_t
        with np.errstate(invalid="ignore"):
            normal = np.sqrt(n_out**2 - _dot(t_out, t_out))
        side = np.sign(cos_i)*(-1.0 if self.mirror else 1.0)
        d2 = (t_out + (side*normal)[:, None]*N)/n_out
        dopl = mu*_dot(Q, np.broadcast_to(g, Q.shape))

        return d2, dopl


class DiffractiveSurface(Surface):
    """Rotationally symmetric diffractive surface (kinoform, hybrid lens).

    A phase function ::

        phi(r) = sum_k A_k (r/norm_radius)**(2 k),   k = 1, 2, ...

    in radians, on a refracting (or reflecting) base surface of `Surface`
    (sphere, conic, aspheric terms). This is Zemax's "Binary 2" surface:
    phi describes the zone structure, its zones lie where phi passes
    multiples of 2*pi, and it does not depend on the wavelength. A ray of
    vacuum wavelength lambda in the diffraction order m leaves by the local
    grating equation on the tangent plane (as `GratingSurface`, whose
    grating phase is 2*pi*u/period) ::

        n' d'_t = n d_t + m*lambda/(2*pi) grad_t(phi),

    and the optical path gains m*lambda*phi(r)/(2*pi), so that OPDs and PSFs
    behind it are those of the diffracted wave. For a reflecting surface
    (mirror=True) the sign of m flips as for `GratingSurface`.

    Paraxially the phase adds the power ::

        phi_D = -m*lambda*A_1/(pi*norm_radius**2)

    to the power c*(n' - n) of the base surface (A_1 < 0 converges). It is
    proportional to the wavelength: the Abbe number of a diffractive lens is
    lambda_d/(lambda_F - lambda_C) = -3.45 (`fresnel.diffractive_abbe_number()`),
    strong and of the opposite sign to glass, and its partial dispersion
    P_gF = (lambda_g - lambda_F)/(lambda_F - lambda_C) = 0.296 lies far
    below the normal line of the glasses. A_2, A_3, ... act like aspheric
    terms whose strength also scales with the wavelength.

    The Seidel sums of `System.seidel()` are those of the Sweatt model, a
    thin lens of a very high index N that follows N - n ~ lambda, in the
    limit N -> infinity (`System.sweatt_model()` builds it for a check): no
    Petzval sum, a fourth order term -8*m*lambda*A_2/(2*pi*norm_radius**4)
    like an asphere (plus -c**2*phi_D on a substrate of curvature c, since
    phi(x, y) is spread over the arc of the surface), and the bending terms
    of a thin lens whose surfaces both have the curvature of the substrate.
    `System.chromatic_seidel()` adds the change of phi_D across the band.

    The diffraction efficiency is that of a kinoform with the groove depth
    of design_order waves at the design wavelength between the two media
    of the surface (`System.diffraction_efficiency()`); only the order m is
    traced, the other orders are lost light (or ghosts).

    The compiled kernel does not cover diffractive surfaces; systems with
    them are traced with NumPy. Polarization ray tracing treats the surface
    as its base surface.

    Parameters
    ----------
    R, thickness, ... : optional
        As for `Surface` (all keyword arguments are passed on).
    phase : sequence, optional
        Coefficients (A_1, A_2, ...) of the phase (radians) in powers
        rho**2, rho**4, ... of rho = r/norm_radius.
    norm_radius : number, optional
        Normalization radius of the phase.
    order : int, optional
        Diffraction order m that is traced.
    design_wavelength : number, optional
        Wavelength (length unit of the system) at which the kinoform depth
        gives a step of design_order waves; None: the wavelength of the
        system.
    design_order : int, optional
        Step of the kinoform in waves at the design wavelength (1: an
        ordinary kinoform; p > 1: a multi-order or harmonic diffractive
        lens, used in the order m = p). Default: order.
    """

    has_seidel = True

    def __init__(self, R=np.inf, thickness=0.0, phase=(), norm_radius=1.0, order=1,
                 design_wavelength=None, design_order=None, **kwargs):
        super().__init__(R, thickness, **kwargs)
        if not norm_radius > 0:
            raise ValueError("norm_radius must be positive.")
        self.phase = tuple(float(a) for a in phase)
        self.norm_radius = float(norm_radius)
        self.order = int(order)
        self.design_wavelength = design_wavelength
        self.design_order = self.order if design_order is None else int(design_order)

    def __repr__(self):
        return ("DiffractiveSurface(R={}, thickness={}, n_after={}, material={}, phase={}, "
                "norm_radius={}, order={}, semi_diameter={})".format(
                    self.R, self.thickness, self.n_after, self.material, self.phase,
                    self.norm_radius, self.order, self.semi_diameter))

    @classmethod
    def from_power(cls, power, wavelength, R=np.inf, thickness=0.0, norm_radius=1.0, order=1,
                   **kwargs):
        """Diffractive surface whose phase adds the paraxial power `power`
        at `wavelength` (in the order `order`).

        Parameters
        ----------
        power : number
            Diffractive power phi_D (1/length) at wavelength.
        wavelength : number
            Vacuum wavelength in the length unit of the system.
        R, thickness, norm_radius, order, **kwargs
            As for the constructor (e.g. further phase terms are not set;
            give design_wavelength for the efficiency).

        Returns
        -------
        DiffractiveSurface
        """

        A1 = -power*pi*norm_radius**2/(order*wavelength)

        return cls(R, thickness, phase=(A1,), norm_radius=norm_radius, order=order, **kwargs)

    @property
    def _sign(self):
        return -1.0 if self.mirror else 1.0

    def phase_at(self, r):
        """Phase phi(r) in radians at the radius r (not wrapped)."""

        rho2 = (np.asarray(r, dtype=float)/self.norm_radius)**2
        phi = np.zeros_like(rho2)
        for k, A in enumerate(self.phase, start=1):
            phi = phi + A*rho2**k

        return phi

    def _dphase_over_r(self, r2):
        """(dphi/dr)/r at the squared radius r2."""

        rn2 = self.norm_radius**2
        rho2 = np.asarray(r2, dtype=float)/rn2
        g = np.zeros_like(rho2)
        for k, A in enumerate(self.phase, start=1):
            g = g + 2*k*A*rho2**(k - 1)/rn2

        return g

    def local_period(self, r):
        """Local grating period 2*pi/abs(dphi/dr) of the zones at the radius r
        (infinite where the phase is stationary). Its smallest value over
        the aperture decides whether the kinoform can be made."""

        r = np.asarray(r, dtype=float)
        with np.errstate(divide="ignore"):
            return 2*pi/np.abs(r*self._dphase_over_r(r**2))

    def zone_radii(self, n_zones=None, r_max=None):
        """Radii at which abs(phi) passes 2*pi, 4*pi, ... (the zone edges of the
        kinoform), up to r_max (default: the semi diameter) or n_zones.

        Returns
        -------
        r : array
            Increasing radii, assuming abs(phi) grows monotonically.
        """

        r_max = self.semi_diameter if r_max is None else r_max
        if r_max is None:
            raise ValueError("Give r_max (the surface has no semi_diameter).")
        r = np.linspace(0.0, r_max, 20001)
        phi = np.abs(self.phase_at(r))/(2*pi)
        k = np.arange(1, int(np.floor(phi.max())) + 1)
        if n_zones is not None:
            k = k[:n_zones]
        if not np.all(np.diff(phi) >= 0):
            warnings.warn("|phi| is not monotonic, zone radii are those of its running maximum.", stacklevel=2)
            phi = np.maximum.accumulate(phi)

        return np.interp(k, phi, r)

    def diffractive_power(self, wavelength):
        """Paraxial power -m*lambda*A_1/(pi*norm_radius**2) of the phase
        alone (sign flipped on a mirror).

        Parameters
        ----------
        wavelength : number
            Vacuum wavelength in the length unit of the system.

        Returns
        -------
        power : number
        """

        A1 = self.phase[0] if self.phase else 0.0

        return -self._sign*self.order*wavelength*A1/(pi*self.norm_radius**2)

    def diffractive_departure(self, wavelength):
        """Coefficient of r**4 in the optical path m*lambda*phi/(2*pi) that
        the phase adds (sign flipped on a mirror)."""

        A2 = self.phase[1] if len(self.phase) > 1 else 0.0

        return self._sign*self.order*wavelength*A2/(2*pi*self.norm_radius**4)

    def paraxial_power(self, n1, n2, wavelength=None):
        """Paraxial power c*(n2 - n1) of the base surface plus the
        diffractive power at the wavelength.

        Parameters
        ----------
        n1, n2 : numbers
            Signed refractive indices in front of and behind the surface.
        wavelength : number
            Vacuum wavelength in the length unit of the system (`System`
            passes it).

        Returns
        -------
        power : number
        """

        if wavelength is None:
            raise ValueError("A diffractive surface needs the wavelength.")

        return super().paraxial_power(n1, n2) + self.diffractive_power(wavelength)

    def abcd_matrix(self, n1, n2, sigma, wavelength=None):
        """ABCD matrix of the base surface times that of a thin lens with the
        diffractive power (reduced angles).

        Parameters
        ----------
        n1, n2 : numbers
            Refractive indices in front of and behind the surface.
        sigma : {1, -1}
            Direction of the light along z.
        wavelength : number
            Vacuum wavelength in the length unit of the system.

        Returns
        -------
        M : 2x2 array
        """

        if wavelength is None:
            raise ValueError("A diffractive surface needs the wavelength.")
        M = super().abcd_matrix(n1, n2, sigma)

        return np.array([[1.0, 0.0], [-self.diffractive_power(wavelength), 1.0]]) @ M

    def deflect(self, Q, d, n1, n2, wavelength=None):
        """Diffract the directions d at the points Q into the order m.

        Parameters
        ----------
        Q : (N, 3) array
            Intersection points in the local frame of the surface.
        d : (N, 3) array
            Unit directions of the incident rays.
        n1, n2 : numbers
            Refractive indices in front of and behind the surface.
        wavelength : number
            Vacuum wavelength in the length unit of the system (passed by
            `System.trace()`).

        Returns
        -------
        d2 : array
            New unit directions, NaN where the local order is evanescent.
        dopl : array
            Optical path m*lambda*phi(r)/(2*pi) of the phase.
        """

        if wavelength is None:
            raise ValueError("A diffractive surface needs the wavelength.")
        N = self.normal(Q)
        r2 = Q[:, 0]**2 + Q[:, 1]**2
        mu = self._sign*self.order*wavelength/(2*pi)
        # gradient of phi(x, y) (independent of z), projected onto the tangent plane:
        gr = self._dphase_over_r(r2)
        G = np.stack([Q[:, 0]*gr, Q[:, 1]*gr, np.zeros(len(Q))], axis=-1)
        G_t = G - _dot(G, N)[:, None]*N
        cos_i = _dot(d, N)
        t_out = n1*(d - cos_i[:, None]*N) + mu*G_t
        n_out = n1 if self.mirror else n2
        with np.errstate(invalid="ignore"):
            normal = np.sqrt(n_out**2 - _dot(t_out, t_out))
        side = np.sign(cos_i)*(-1.0 if self.mirror else 1.0)
        d2 = (t_out + (side*normal)[:, None]*N)/n_out
        dopl = mu*self.phase_at(np.sqrt(r2))

        return d2, dopl


class ZernikePhaseSurface(Surface):
    """Diffractive surface with a linear carrier plus a Zernike phase
    (computer-generated holograms, CGHs, for null tests).

    A phase function ::

        phi(x, y) = 2*pi*(f_x x + f_y y) + sum_j c_j Z_j((x - x0)/r_norm, (y - y0)/r_norm)

    in radians on a refracting (or reflecting) base surface of `Surface`,
    like Zemax's "Zernike Standard Phase" surface with an added grating
    carrier of the spatial frequency (f_x, f_y) (cycles per length unit).
    Unlike `DiffractiveSurface`, phi need not be rotationally symmetric: a
    null hologram for an asphere is usually written with a tilt carrier
    that sends the measuring order off axis, away from the other orders,
    and the phase that compensates the asphere in that tilted geometry has
    every Zernike term. A ray of vacuum wavelength lambda in the order m
    leaves by the local grating equation on the tangent plane ::

        n' d'_t = n d_t + m*lambda/(2*pi) grad_t(phi),

    and the optical path gains m*lambda*phi/(2*pi) (sign of m flipped on
    a mirror, as for `GratingSurface`), so ray maps and OPDs behind it are
    those of the diffracted wave. One order is traced per trace
    (`with_order()` for the others, `cgh.order_paths()` for all
    combinations of a double pass).

    The phase enters only the real ray trace; paraxial data, Seidel sums
    and draw() treat the surface as its base surface (a Zernike defocus in
    phi is not counted as power). The compiled kernel does not cover it.
    Polarization ray tracing treats the surface as its base surface.

    Parameters
    ----------
    R, thickness, ... : optional
        As for `Surface` (all keyword arguments are passed on).
    carrier : (f_x, f_y), optional
        Spatial frequency of the linear carrier, in cycles per length unit
        (e.g. (0, 50) for 50 lines/mm, the order m = +1 bent towards +y).
    zernike : dict, optional
        {j: c_j}, Zernike index in `ordering` and phase coefficient in
        radians.
    norm_radius : number, optional
        Normalization radius r_norm of the Zernikes.
    ordering : {"noll", "standard", "fringe"}, optional
        Index ordering and normalization of the Zernikes (see
        `ZernikeSurface`); Noll by default, since a null phase needs
        high radial orders beyond the 37 Fringe terms in common use.
    centre : (x0, y0), optional
        Centre of the Zernikes in the local frame.
    order : int, optional
        Diffraction order m that is traced.
    """

    has_seidel = False

    def __init__(self, R=np.inf, thickness=0.0, carrier=(0.0, 0.0), zernike=None,
                 norm_radius=1.0, ordering="noll", centre=(0.0, 0.0), order=1, **kwargs):
        super().__init__(R, thickness, **kwargs)
        if not norm_radius > 0:
            raise ValueError("norm_radius must be positive.")
        self.carrier = (float(carrier[0]), float(carrier[1]))
        self.norm_radius = float(norm_radius)
        ordering = ordering.lower()
        self.ordering = "noll" if ordering == "standard" else ordering
        self.centre = (float(centre[0]), float(centre[1]))
        self.order = int(order)
        self.set_zernike(zernike or {}, replace=True)

    def set_zernike(self, coefficients, replace=False):
        """Change Zernike phase coefficients (in place).

        Parameters
        ----------
        coefficients : dict
            {j: c_j}, Zernike index in `ordering` and coefficient (radians).
        replace : bool, optional
            Replace all coefficients instead of updating them.
        """

        terms = {} if replace else dict(self.zernike)
        terms.update({int(j): float(c) for j, c in coefficients.items()})
        self.zernike = tuple(sorted(terms.items()))
        self._terms = tuple((n, m, scale*c) for (n, m, scale), c in
                            ((zernike_indices(j, self.ordering), c) for j, c in self.zernike))

    def __repr__(self):
        return ("ZernikePhaseSurface(R={}, thickness={}, carrier={}, {} Zernike terms, "
                "norm_radius={}, ordering={!r}, order={})".format(
                    self.R, self.thickness, self.carrier, len(self.zernike), self.norm_radius,
                    self.ordering, self.order))

    def with_order(self, order):
        """Copy of the surface that diffracts into another order."""

        other = copy.copy(self)
        other.order = int(order)

        return other

    @property
    def _sign(self):
        return -1.0 if self.mirror else 1.0

    def _normalized(self, x, y):
        x0, y0 = self.centre

        return ((np.asarray(x, dtype=float) - x0)/self.norm_radius,
                (np.asarray(y, dtype=float) - y0)/self.norm_radius)

    def phase_at(self, x, y, carrier=True):
        """Phase phi(x, y) in radians (not wrapped) at points of the local
        frame; carrier=False leaves out the linear carrier."""

        u, v = self._normalized(x, y)
        phi = np.zeros(np.broadcast(u, v).shape)
        for n, m, c in self._terms:
            phi = phi + c*zernike_nm(n, m, u, v)
        if carrier:
            phi = phi + 2*pi*(self.carrier[0]*np.asarray(x) + self.carrier[1]*np.asarray(y))

        return phi

    def phase_gradient(self, x, y, carrier=True):
        """Analytic (dphi/dx, dphi/dy) in radians per length unit."""

        u, v = self._normalized(x, y)
        gx = np.zeros(np.broadcast(u, v).shape)
        gy = np.zeros_like(gx)
        for n, m, c in self._terms:
            zx, zy = zernike_nm_gradient(n, m, u, v)
            gx, gy = gx + c*zx, gy + c*zy
        gx, gy = gx/self.norm_radius, gy/self.norm_radius
        if carrier:
            gx, gy = gx + 2*pi*self.carrier[0], gy + 2*pi*self.carrier[1]

        return gx, gy

    def local_period(self, x, y):
        """Local period ``2*pi/abs(grad phi)`` of the fringes (infinite where the
        phase is stationary); its smallest value over the aperture decides
        whether the hologram can be written."""

        gx, gy = self.phase_gradient(x, y)
        with np.errstate(divide="ignore"):
            return 2*pi/np.hypot(gx, gy)

    def deflect(self, Q, d, n1, n2, wavelength=None):
        """Diffract the directions d at the points Q into the order m.

        Parameters
        ----------
        Q : (N, 3) array
            Intersection points in the local frame of the surface.
        d : (N, 3) array
            Unit directions of the incident rays.
        n1, n2 : numbers
            Refractive indices in front of and behind the surface.
        wavelength : number
            Vacuum wavelength in the length unit of the system (passed by
            `System.trace()`).

        Returns
        -------
        d2 : array
            New unit directions, NaN where the local order is evanescent.
        dopl : array
            Optical path m*lambda*phi/(2*pi) of the phase.
        """

        if wavelength is None:
            raise ValueError("A diffractive surface needs the wavelength.")
        N = self.normal(Q)
        mu = self._sign*self.order*wavelength/(2*pi)
        gx, gy = self.phase_gradient(Q[:, 0], Q[:, 1])
        G = np.stack([gx, gy, np.zeros(len(Q))], axis=-1)
        G_t = G - _dot(G, N)[:, None]*N
        cos_i = _dot(d, N)
        t_out = n1*(d - cos_i[:, None]*N) + mu*G_t
        n_out = n1 if self.mirror else n2
        with np.errstate(invalid="ignore"):
            normal = np.sqrt(n_out**2 - _dot(t_out, t_out))
        side = np.sign(cos_i)*(-1.0 if self.mirror else 1.0)
        d2 = (t_out + (side*normal)[:, None]*N)/n_out
        dopl = mu*self.phase_at(Q[:, 0], Q[:, 1])

        return d2, dopl


class _SweattSurface(Surface):
    """Front surface of the Sweatt layer of `System.sweatt_model()`: the base
    surface moved along its normal by the polynomial sum_k b_k r**(2k), to
    first order in the b_k (the sag gains Delta(r)*sqrt(1 + z'(r)**2))."""

    def __init__(self, base, extra, thickness, **kwargs):
        c = base.c + 2*(extra[0] if extra else 0.0)
        super().__init__(np.inf if c == 0 else 1/c, thickness, **kwargs)
        self._base = copy.copy(base)
        self.extra = tuple(extra)
        self.conic = base.conic

    @property
    def is_aspheric(self):
        return super().is_aspheric or any(self.extra[1:])

    def _delta(self, r2):
        D = np.zeros_like(np.asarray(r2, dtype=float))
        dD = np.zeros_like(D)  # (dDelta/dr)/r
        for k, b in enumerate(self.extra, start=1):
            D = D + b*r2**k
            dD = dD + 2*k*b*r2**(k - 1)

        return D, dD

    def sag(self, r2):
        D, _ = self._delta(r2)
        s0 = self._base._slope_over_r(r2)

        return self._base.sag(r2) + D*np.sqrt(1 + r2*s0**2)

    def _slope_over_r(self, r2):
        r2 = np.asarray(r2, dtype=float)
        D, dD = self._delta(r2)
        s0 = self._base._slope_over_r(r2)
        w = np.sqrt(1 + r2*s0**2)
        # d(r*s0)/dr by a central difference in r (the term is of the order of b_k):
        r = np.sqrt(r2)
        h = 1e-6*(1 + r)
        g = lambda rr: rr*self._base._slope_over_r(rr**2)
        dg = (g(r + h) - g(np.abs(r - h))*np.sign(r - h + 1e-300))/(2*h)
        dw_over_r = s0*dg/w

        return s0 + dD*w + D*dw_over_r

    def fourth_order_departure(self):
        b = self.extra
        c0 = self._base.c
        b1 = b[0] if b else 0.0
        b2 = b[1] if len(b) > 1 else 0.0
        r4 = ((1 + self._base.conic)*c0**3/8 + (self._base.aspheric[0] if self._base.aspheric
                                                 else 0.0) + b2 + b1*c0**2/2)

        return r4 - self.c**3/8

    def intersect(self, P, d):
        t = self._base.intersect(P, d)
        t = np.where(np.isfinite(t), t, -P[:, 2]/d[:, 2])
        for _ in range(50):
            Q = P + t[:, None]*d
            r2 = Q[:, 0]**2 + Q[:, 1]**2
            G = Q[:, 2] - self.sag(r2)
            dG = d[:, 2] - self._slope_over_r(r2)*(Q[:, 0]*d[:, 0] + Q[:, 1]*d[:, 1])
            with np.errstate(invalid="ignore", divide="ignore"):
                step = G/dG
            t = t - step
            with np.errstate(invalid="ignore"):
                if np.all(~np.isfinite(step) | (np.abs(step) < 1e-15*(1 + np.abs(t)))):
                    break
        Q = P + t[:, None]*d
        t = np.where(np.isfinite(self.sag(Q[:, 0]**2 + Q[:, 1]**2)), t, np.nan)

        return t


def _sp_basis(k1, k2, normal):
    """s = k1 x normal (normalized; any perpendicular vector at normal
    incidence) and the p vectors k1 x s, k2 x s of the rays k1 -> k2."""

    s = np.cross(k1, normal)
    small = _norm(s) < 1e-12
    s[small] = transverse_basis(k1[small])[:, :, 0]
    s = s/_norm(s)[:, None]

    return s, np.cross(k1, s), np.cross(k2, s)
