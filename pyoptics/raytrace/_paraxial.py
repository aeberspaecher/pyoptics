"""Paraxial optics, aberration sums, powers and pupils of a `System`.
"""

import warnings

import numpy as np
from numpy import pi

from .. import abcd
from ._base import _field_xy
from ._diffractive import DiffractiveSurface, _SweattSurface
from ._results import (
    ChromaticSeidel, Footprints, Paraxial, Seidel, SineCondition, ThirdOrder, _hull_area,
    _seidel_waves,
)
from ._surfaces import IdealLens, Surface


class ParaxialMixin:
    """Paraxial optics, aberration sums, powers and pupils."""

    # paraxial optics:
    def _surface_power(self, s, n1, n2):
        """Paraxial power of the surface s, at the wavelength of the system
        for diffractive surfaces."""

        if isinstance(s, DiffractiveSurface):
            return s.paraxial_power(n1, n2, self.wavelength)

        return s.paraxial_power(n1, n2)

    def _surface_abcd(self, s, n1, n2, sigma):
        if isinstance(s, DiffractiveSurface):
            return s.abcd_matrix(n1, n2, sigma, self.wavelength)

        return s.abcd_matrix(n1, n2, sigma)

    def _paraxial_trace(self, y, u, first=0, last=None):
        """Trace a paraxial ray (y, u) given in the vertex plane of surface
        `first` (in front of it) through surfaces first...last - 1.

        Returns heights at the vertices and slopes behind the surfaces.
        """

        last = len(self.surfaces) if last is None else last
        n_s = self.n*self.sigma
        ys, us = [], []
        for i in range(first, last):
            s = self.surfaces[i]
            u = (n_s[i]*u - y*self._surface_power(s, n_s[i], n_s[i + 1]))/n_s[i + 1]
            ys.append(y)
            us.append(u)
            y = y + u*s.thickness

        return np.array(ys), np.array(us)

    def abcd_matrix(self):
        """ABCD matrix from the first to the last vertex, assembled from
        `pyoptics.abcd` elements (reduced angles, mirrors unfolded)."""

        n, sigma = self.n, self.sigma
        elements = []
        for i, s in enumerate(self.surfaces):
            if i > 0:
                elements.append(abcd.free_space(abs(self.surfaces[i - 1].thickness), n[i]))
            elements.append(self._surface_abcd(s, n[i], n[i + 1], sigma[i]))

        return abcd.compose(*elements)

    def to_abcd(self):
        """Equivalent `abcd.OpticalSystem` from the first vertex to the
        image plane (unfolded)."""

        n = self.n
        system = abcd.OpticalSystem(n=self.n_object)
        for i, s in enumerate(self.surfaces):
            system.element(self._surface_abcd(s, n[i], n[i + 1], self.sigma[i]), n=n[i + 1],
                           label=s.label)
            system.free_space(abs(s.thickness))

        return system

    def _matrix(self, first=0, last=None):
        """Matrix (reduced, unfolded) of the surfaces first...last - 1 from the
        vertex plane of `first` to the vertex plane of last - 1, from two
        paraxial traces."""

        n_s = self.n*self.sigma
        cols = []
        for y, nu in ((1.0, 0.0), (0.0, 1.0)):
            ys, us = self._paraxial_trace(y, nu/n_s[first], first, last)
            last_ = len(self.surfaces) if last is None else last
            cols.append([ys[-1], n_s[last_]*us[-1]])

        return np.array(cols).T

    def _ep_matrix(self):
        """(A, B) of the paraxial map (y, u) at z = 0 -> stop height, with
        true slopes u in object space."""

        memo = self.__dict__.get("_aim_memo") if self.__dict__.get("_constants") else None
        if memo is not None and "ep" in memo:  # fixed while rays are aimed
            return memo["ep"]
        ys1, _ = self._paraxial_trace(1.0, 0.0, 0, self.stop_index + 1)
        ys2, _ = self._paraxial_trace(0.0, 1.0, 0, self.stop_index + 1)
        if memo is not None:
            memo["ep"] = ys1[-1], ys2[-1]

        return ys1[-1], ys2[-1]

    def _pupils(self):
        a_s = self.surfaces[self.stop_index].semi_diameter
        A, B = self._ep_matrix()
        if A == 0:  # object space telecentric
            ep_z, ep_r = np.inf, np.inf
        else:
            ep_z = B/A
            ep_r = abs(a_s/A)
        # exit pupil: image of the stop through the surfaces behind it
        z_last = self.vertex_z[-1]
        ys, us = self._paraxial_trace(0.0, 1.0, self.stop_index)
        y_L, u_L = ys[-1], us[-1]
        if u_L == 0:
            return ep_z, ep_r, np.inf, np.inf
        xp_z = z_last - y_L/u_L
        ys, us = self._paraxial_trace(a_s, 0.0, self.stop_index)
        xp_r = abs(ys[-1] + us[-1]*(xp_z - z_last))

        return ep_z, ep_r, xp_z, xp_r

    def _object_slopes(self):
        """Finite object: object space slopes of the paraxial marginal ray
        (to the rim of the stop) and of the chief ray per unit object height."""

        a_s = self.surfaces[self.stop_index].semi_diameter
        A, B = self._ep_matrix()
        D = A*self.object_distance + B

        return a_s/D, -A/D

    def _paraxial_rays(self, field=None):
        """Paraxial marginal and chief rays: start (y, u) at z = 0. Paraxial
        data use the y component of the field."""

        field = _field_xy(self.max_field if field is None else field)[1]
        if self.infinite_object:
            ep_z, ep_r = self._pupils()[:2]
            if not np.isfinite(ep_z):
                raise NotImplementedError("Object at infinity and object space telecentric.")
            marginal = (ep_r, 0.0)
            u = np.tan(field)
            chief = (-u*ep_z, u)
        else:
            s = self.object_distance
            u_m, u_c = self._object_slopes()
            marginal = (u_m*s, u_m)
            u = u_c*field
            chief = (field + u*s, u)

        return marginal, chief

    def paraxial(self, field=None):
        """First order properties, see `Paraxial`.

        field : number, optional
            Field for the chief ray (default: the maximum field).
        """

        n = self.n
        n_s = n*self.sigma
        M = self._matrix()
        length = np.sum(np.abs([s.thickness for s in self.surfaces[:-1]]))
        try:
            cp = abcd.cardinal_points(M, length, n[0], n[-1])
            efl = cp.f_prime
        except ValueError:
            cp, efl = None, np.inf
        ep_z, ep_r, xp_z, xp_r = self._pupils()
        (y_m, u_m), (y_c, u_c) = self._paraxial_rays(field)
        ym, um = self._paraxial_trace(y_m, u_m)
        yc, uc = self._paraxial_trace(y_c, u_c)
        image_distance = -ym[-1]/um[-1] if um[-1] != 0 else np.inf
        image_height = yc[-1] + uc[-1]*image_distance
        if self.infinite_object:
            magnification = 0.0
        else:
            magnification = abcd.image(M, self.object_distance, n[0], n[-1])[1]
        bfl = cp.bfl*self.sigma[-1] if cp is not None else np.inf
        ffl = cp.ffl if cp is not None else np.inf
        na = abs(n_s[-1]*um[-1])
        f_number = efl/(2*ep_r) if self.infinite_object else 1/(2*na)
        lagrange = n_s[0]*(u_c*y_m - u_m*y_c)

        return Paraxial(efl, bfl, ffl, cp, ep_z, ep_r, xp_z, xp_r, image_distance, image_height,
                        magnification, f_number, na, lagrange, np.column_stack([ym, um]),
                        np.column_stack([yc, uc]), M)

    def seidel(self, field=None):
        """Seidel sums of the surfaces for the paraxial marginal ray at full
        aperture and the chief ray at field (default: maximum field).

        Ideal lenses have no Seidel sums (NaN). See `Seidel`.
        """

        (y_m, u_m), (y_c, u_c) = self._paraxial_rays(field)
        ym, um = self._paraxial_trace(y_m, u_m)
        yc, uc = self._paraxial_trace(y_c, u_c)
        n_s = self.n*self.sigma
        u_in = np.concatenate([[u_m], um[:-1]])
        ub_in = np.concatenate([[u_c], uc[:-1]])
        H = n_s[0]*(u_c*y_m - u_m*y_c)
        S = np.zeros((len(self.surfaces), 5))
        S_asph = np.zeros_like(S)
        for i, s in enumerate(self.surfaces):
            if isinstance(s, IdealLens) or not getattr(s, "has_seidel", True):
                S[i] = S_asph[i] = np.nan
                continue
            n1, n2 = n_s[i], n_s[i + 1]
            c, y, yb = s.c, ym[i], yc[i]
            A = n1*(u_in[i] + y*c)
            Ab = n1*(ub_in[i] + yb*c)
            diffractive = isinstance(s, DiffractiveSurface)
            if diffractive:
                if s.mirror:
                    S[i] = S_asph[i] = np.nan
                    continue
                # slopes behind the refraction alone, before the phase:
                phi_D = s.diffractive_power(self.wavelength)
                u_r = um[i] + y*phi_D/n2
            else:
                u_r = um[i]
            d_u = u_r/n2 - u_in[i]/n1
            d_1n = 1/n2 - 1/n1
            d_1n2 = 1/n2**2 - 1/n1**2
            S_I = -A**2*y*d_u
            S_II = -A*Ab*y*d_u
            S_III = -Ab**2*y*d_u
            S_IV = -H**2*c*d_1n
            S_V = -Ab**3*y*d_1n2 + c*d_1n*Ab*yb*(2*y*Ab - yb*A)
            # departure of the surface from the sphere to fourth order:
            a4 = s.fourth_order_departure()
            dS = 8*a4*(n2 - n1)
            if diffractive:
                # Sweatt model: a thin lens of index N -> infinity in the medium n2,
                # both surfaces with the curvature c (A, Ab are invariant under the
                # refraction; primes: behind the phase):
                Ap, Abp = A - y*phi_D, Ab - yb*phi_D
                S_I += -y/n2*(Ap**2*um[i] - A**2*u_r)
                S_II += -y/n2*(Ap*Abp*um[i] - A*Ab*u_r)
                S_III += -y/n2*(Abp**2*um[i] - Ab**2*u_r)
                S_V += (-y/n2**2*(Abp**3 - Ab**3)
                        + c/n2*yb*(Abp*(2*y*Abp - yb*Ap) - Ab*(2*y*Ab - yb*A)))
                # the r**4 term of the phase acts like an asphere; on a curved
                # substrate the phase phi(x, y) is spread over the longer arc of
                # the surface, which adds -c**2 phi_D to the r**4 term:
                dS += -8*s.diffractive_departure(self.wavelength) - c**2*phi_D
            S[i] = [S_I + dS*y**4, S_II + dS*y**3*yb, S_III + dS*y**2*yb**2, S_IV,
                    S_V + dS*y*yb**3]
            S_asph[i] = [dS*y**4, dS*y**3*yb, dS*y**2*yb**2, 0.0, dS*y*yb**3]
        tot = S.sum(axis=0)

        # Welford's sums are positive for undercorrected systems, whose OPD
        # (OPL_ray - OPL_chief) is negative at the rim:
        W = _seidel_waves(S, self.wavelength)
        W_tot = _seidel_waves(tot, self.wavelength)

        return Seidel(S, tot, *W_tot, W, S_asph)

    def fifth_order(self, field=None, **kwargs):
        """Fifth order (sixth order wavefront) aberration coefficients of the
        surfaces and their sums, W060 ... W511, next to the fourth order
        (Seidel) ones, from real rays; see `pyoptics.fifth_order`.

        Parameters
        ----------
        field : number, optional
            Default: the maximum field.
        **kwargs
            For `pyoptics.fifth_order.fifth_order()` (scale, samples).

        Returns
        -------
        pyoptics.fifth_order.FifthOrder
        """

        from ..fifth_order import fifth_order

        return fifth_order(self, field, **kwargs)

    def _check_seidel_field(self, field):
        f = _field_xy(self.max_field if field is None else field)[1]
        if f == 0:
            raise ValueError("Needs a field (the system has max_field = 0).")

    def third_order(self, field=None):
        """Petzval sum, third order image surfaces and distortion, see
        `ThirdOrder`.

        Parameters
        ----------
        field : number, optional
            Field for the chief ray (default: the maximum field). The radii
            do not depend on it, the relative distortion grows with field**2.

        Returns
        -------
        ThirdOrder
        """

        self._check_seidel_field(field)
        sd = self.seidel(field)
        p = self.paraxial(field)
        n_k = (self.n*self.sigma)[-1]
        H2 = p.lagrange**2
        S_III, S_IV, S_V = sd.total[2:]
        P = S_IV/H2

        def radius(curvature):
            return np.inf if curvature == 0 else 1/curvature

        nu = n_k*p.marginal[-1, 1]

        return ThirdOrder(P, radius(-n_k*P), radius(-n_k*(S_III + S_IV)/H2),
                          radius(-n_k*(3*S_III + S_IV)/H2), radius(-n_k*(2*S_III + S_IV)/H2),
                          S_V/(2*nu*p.image_height))

    def lagrange_invariants(self, field=None):
        """Lagrange invariant H = n (u_chief y_marginal - u_marginal y_chief)
        behind every surface, from the paraxial marginal and chief rays.

        Parameters
        ----------
        field : number, optional
            Field of the chief ray (default: the maximum field).

        Returns
        -------
        H : (S,) array
            Equal to `paraxial().lagrange` behind every surface (the
            paraxial trace conserves it to rounding).
        """

        (y_m, u_m), (y_c, u_c) = self._paraxial_rays(field)
        ym, um = self._paraxial_trace(y_m, u_m)
        yc, uc = self._paraxial_trace(y_c, u_c)
        n_s = (self.n*self.sigma)[1:]

        return n_s*(uc*ym - um*yc)

    def sine_condition(self, py=None, N=20, clip=True):
        """Abbe's sine condition and Herschel's condition along real rays
        from the axial object point, see `SineCondition`.

        Parameters
        ----------
        py : array, optional
            Normalized pupil coordinates of the meridional rays (default:
            N points in (0, 1]).
        N : int, optional
            Number of rays if py is not given.
        clip : bool, optional
            Vignette rays outside the semi diameters.

        Returns
        -------
        SineCondition

        Notes
        -----
        For centred systems (the axis crossing and the pupils are those of
        the unfolded nominal axis). The paraxial reference rays are the
        marginal ray of `paraxial()`.
        """

        py = np.linspace(0.0, 1.0, N + 1)[1:] if py is None else np.atleast_1d(np.asarray(py, float))
        bundle = self.trace_pupil(0.0, 0.0, py, clip=clip)
        d0, dL = bundle.directions[0], bundle.directions[-1]
        P = bundle.points[-1]
        sign = self.sigma[-1]
        p = self.paraxial(0.0)
        (y_m, u_m), _ = self._paraxial_rays(0.0)
        u_p = sign*p.marginal[-1, 1]  # image space slope along the direction of travel
        sin_up = dL[:, 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            crossing = P[:, 2] - P[:, 1]*dL[:, 2]/dL[:, 1]
            if self.infinite_object:
                height = bundle.points[0][:, 1]
                sin_u = np.zeros_like(height)
                M = (height/sin_up)/(y_m/u_p)
                herschel = np.full_like(M, np.nan)
            else:
                sin_u = d0[:, 1]
                height = bundle.points[1][:, 1]
                M = (sin_u/sin_up)/(u_m/u_p)
                U, U_p = np.arcsin(sin_u), np.arcsin(sin_up)
                herschel = (np.sin(U/2)**2/np.sin(U_p/2)**2)/(u_m**2/u_p**2) - 1
            l_p = self.vertex_z[-1] + p.image_distance
            if np.isfinite(p.xp_z):
                factor = (l_p - p.xp_z)/(crossing - p.xp_z)
            else:
                factor = np.ones_like(M)

        return SineCondition(py, height, sin_u, sin_up, crossing, M*factor - 1, M - 1, herschel)

    def chromatic_seidel(self, d_wavelength, field=None):
        """Primary axial and lateral colour from the paraxial rays, see
        `ChromaticSeidel`.

        Parameters
        ----------
        d_wavelength : number
            Width of the band (in the length unit), the indices are taken at
            wavelength -+ d_wavelength/2 (e.g. 486.1 - 656.3 nm for F - C).
        field : number, optional
            Field for the chief ray (default: the maximum field).

        Returns
        -------
        ChromaticSeidel
        """

        n_short = self.with_wavelength(self.wavelength - d_wavelength/2).n
        n_long = self.with_wavelength(self.wavelength + d_wavelength/2).n
        sigma = self.sigma
        n_s = self.n*sigma
        dn_s = (n_short - n_long)*sigma
        (y_m, u_m), (y_c, u_c) = self._paraxial_rays(field)
        ym, um = self._paraxial_trace(y_m, u_m)
        yc, uc = self._paraxial_trace(y_c, u_c)
        u_in = np.concatenate([[u_m], um[:-1]])
        ub_in = np.concatenate([[u_c], uc[:-1]])
        C = np.zeros((len(self.surfaces), 2))
        for i, s in enumerate(self.surfaces):
            if isinstance(s, IdealLens) or (isinstance(s, DiffractiveSurface) and s.mirror):
                C[i] = np.nan
                continue
            n1, n2 = n_s[i], n_s[i + 1]
            A = n1*(u_in[i] + ym[i]*s.c)
            Ab = n1*(ub_in[i] + yc[i]*s.c)
            if isinstance(s, DiffractiveSurface):
                # Sweatt limit: the medium behind sees the invariants behind the
                # phase, the phase adds the change of its power over the band
                phi = s.diffractive_power(self.wavelength)
                d_phi = (s.diffractive_power(self.wavelength - d_wavelength/2)
                         - s.diffractive_power(self.wavelength + d_wavelength/2))
                Ap, Abp = A - ym[i]*phi, Ab - yc[i]*phi
                C[i] = [ym[i]*(Ap*dn_s[i + 1]/n2 - A*dn_s[i]/n1) + ym[i]**2*d_phi,
                        ym[i]*(Abp*dn_s[i + 1]/n2 - Ab*dn_s[i]/n1) + ym[i]*yc[i]*d_phi]
                continue
            d = dn_s[i + 1]/n2 - dn_s[i]/n1
            C[i] = [A*ym[i]*d, Ab*ym[i]*d]
        tot = C.sum(axis=0)
        nu = n_s[-1]*um[-1]

        return ChromaticSeidel(C, tot, -tot[0]/(nu*um[-1]), tot[1]/nu, n_short - n_long)

    # diffractive surfaces:
    def _diffractive_indices(self):
        return [i for i, s in enumerate(self.surfaces) if isinstance(s, DiffractiveSurface)]

    def kinoform_depth(self, surface):
        """Groove depth of the kinoform on a diffractive surface:
        design_order*lambda_0/abs(n' - n) with the indices on both sides at the
        design wavelength lambda_0 (`fresnel.kinoform_depth()`).

        Parameters
        ----------
        surface : int
            Index of a `DiffractiveSurface`.

        Returns
        -------
        depth : number
            In the length unit of the system.
        """

        s = self.surfaces[surface]
        if not isinstance(s, DiffractiveSurface):
            raise ValueError("Surface {} is not a DiffractiveSurface.".format(surface))
        wl0 = self.wavelength if s.design_wavelength is None else s.design_wavelength
        n = self.with_wavelength(wl0).n
        dn = abs(n[surface + 1] - n[surface]) if not s.mirror else 2*n[surface]

        return s.design_order*wl0/dn

    def diffraction_efficiency(self, wavelengths=None, surfaces=None):
        """Scalar efficiency of the traced orders of the diffractive surfaces.

        A kinoform with the groove depth of `kinoform_depth()` delays by
        alpha = p*lambda_0*Dn(lambda)/(lambda*Dn(lambda_0)) waves at the
        wavelength lambda (Dn: index step across the surface, p:
        design_order); the order m receives sinc**2(alpha - m) of the power
        (`fresnel.kinoform_efficiency()`), the rest goes into the other orders.
        Shadowing by the zone walls and the polarization are ignored (scalar
        thin element, good for zones much wider than the wavelength).

        Parameters
        ----------
        wavelengths : number or array, optional
            Vacuum wavelengths in the length unit (default: the system's).
        surfaces : sequence of int, optional
            Diffractive surfaces to include (default: all).

        Returns
        -------
        eta : array
            Product of the efficiencies of the surfaces, shape of wavelengths.
        """

        wls = np.atleast_1d(np.asarray(self.wavelength if wavelengths is None else wavelengths,
                                       dtype=float))
        surfaces = self._diffractive_indices() if surfaces is None else list(surfaces)
        eta = np.ones(len(wls))
        for i in surfaces:
            s = self.surfaces[i]
            depth = self.kinoform_depth(i)
            for j, wl in enumerate(wls):
                n = self.with_wavelength(wl).n
                dn = abs(n[i + 1] - n[i]) if not s.mirror else 2*n[i]
                alpha = depth*dn/wl
                eta[j] *= np.sinc(alpha - s.order)**2
        eta = eta.reshape(np.shape(self.wavelength if wavelengths is None else wavelengths))

        return eta

    def sweatt_model(self, index=1e4):
        """Copy of the system with every diffractive surface replaced by its
        Sweatt model.

        The phase of a `DiffractiveSurface` is turned into a thin layer of
        the index N(lambda) = n'(lambda) + index*lambda/lambda_s (lambda_s:
        the wavelength of the system), in front of the base surface: the
        front surface of the layer is the base surface moved along its
        normal by -m*lambda_s*phi(r)/(2*pi*index), the back surface is the
        base surface, so that the layer adds the optical path
        m*lambda*phi/(2*pi) + O(1/index) at every wavelength. For a large
        index the rays, the Seidel sums and the colour of the Sweatt model
        approach those of the diffractive surface (W. C. Sweatt, 1977).

        Parameters
        ----------
        index : number, optional
            Index step of the layer at the wavelength of the system.

        Returns
        -------
        System
            With two surfaces for every diffractive one (the stop index is
            moved accordingly; the layer has zero thickness).
        """

        other = self.copy()
        new, stop = [], other.stop_index
        wl_s_nm = self.wavelength_nm
        for i, s in enumerate(other.surfaces):
            if not isinstance(s, DiffractiveSurface):
                new.append(s)
                continue
            if s.mirror:
                raise ValueError("No Sweatt model for diffractive mirrors.")
            # index behind the surface as a function of the wavelength:
            j = max([k for k in range(i + 1) if other.surfaces[k].changes_medium], default=None)
            if j is None:
                n_obj = other.n_object
                medium = (lambda wl, n_obj=n_obj: n_obj)
            else:
                ref = other.surfaces[j]
                medium = (lambda wl, ref=ref: ref.index(wl, 1.0))
            K = float(index)
            layer = (lambda wl, medium=medium, K=K: medium(wl) + K*wl/wl_s_nm)
            scale = -s.order*self.wavelength/(2*pi*K)
            rn2 = s.norm_radius**2
            extra = tuple(scale*A/rn2**k for k, A in enumerate(s.phase, start=1))
            base = Surface(s.R, 0.0, conic=s.conic, aspheric=s.aspheric)
            front = _SweattSurface(base, extra, 0.0, material=layer,
                                   semi_diameter=s.semi_diameter, decenter=s.decenter,
                                   tilt=s.tilt, label=s.label)
            back = Surface(s.R, s.thickness, conic=s.conic, aspheric=s.aspheric,
                           material=medium, semi_diameter=s.semi_diameter, decenter=s.decenter,
                           tilt=s.tilt, coating=s.coating)
            if i < self.stop_index:
                stop += 1
            new.extend([front, back])
        other.surfaces = new
        other.stop_index = stop
        other.__dict__.pop("_constants", None)
        other.__dict__.pop("_aim_memo", None)

        return other

    # powers:
    def power(self):
        """Power of the system, n'/f' (reciprocal of the efl in air), from
        the paraxial matrix."""

        return -self._matrix()[1, 0]

    def surface_powers(self):
        """Paraxial powers c*(n' - n) of the surfaces (signed indices, so
        -2 n c for a mirror in a medium n), shape (S,)."""

        n_s = self.n*self.sigma

        return np.array([self._surface_power(s, n_s[i], n_s[i + 1])
                         for i, s in enumerate(self.surfaces)])

    def power_contributions(self):
        """Share of each surface in the power of the system: y_i phi_i/y_1
        for a ray that enters parallel to the axis (heights y_i at the
        vertices). The contributions add up to power() exactly. A surface far
        from the axis ray (large y) weighs more than its own power phi_i."""

        ys, _ = self._paraxial_trace(1.0, 0.0)

        return ys*self.surface_powers()

    def elements(self):
        """Index ranges (first, last) of the elements: runs of surfaces from
        a surface with glass behind it to the next one with air (or the
        background gas) behind it (cemented groups are one element). A
        mirror or ideal lens in air is an element of its own."""

        n = self.n
        out, first = [], None
        for i, s in enumerate(self.surfaces):
            if first is None:
                if not self._is_gap(n[i + 1]):
                    first = i
                elif s.mirror or isinstance(s, IdealLens):
                    out.append((i, i))
            elif self._is_gap(n[i + 1]):
                out.append((first, i))
                first = None

        return out

    def element_powers(self):
        """Powers of the elements() (thick lens powers in their surrounding
        media, phi = phi_1 + phi_2 - (t/n) phi_1 phi_2 for a singlet in air),
        shape (number of elements,)."""

        return np.array([-self._matrix(a, b + 1)[1, 0] for a, b in self.elements()])

    # pupil and field surfaces:
    def pupil_closeness(self, field=None):
        """Paraxial closeness of the surfaces to a pupil, the sub aperture
        ratio ``|y_m|/(|y_m| + |y_c|)`` of the marginal ray height y_m (full
        aperture) and the chief ray height y_c (field, default: the maximum
        field) at each vertex, shape (S,).

        1 at a pupil (stop, y_c = 0), 0 at a field surface (object, image
        or an intermediate image, y_m = 0). Near a pupil a surface acts on
        all fields alike (spherical aberration, power), near a field on each
        field point separately (distortion, field curvature; dust and
        defects there are imaged sharply). The ratio does not depend on the
        field to first order: y_c is linear in the field, but its sign is
        lost, so a surface on either side of the stop gets the same value.
        See `footprints()` for the real ray version.
        """

        self._check_seidel_field(field)
        (y_m, u_m), (y_c, u_c) = self._paraxial_rays(field)
        ym, _ = self._paraxial_trace(y_m, u_m)
        yc, _ = self._paraxial_trace(y_c, u_c)
        a, b = np.abs(ym), np.abs(yc)
        with np.errstate(invalid="ignore"):
            return np.where(a + b > 0, a/(a + b), np.nan)

    def footprints(self, fields=None, N=15, n_rim=64, relative_to="footprint", clip=True):
        """Footprints of the ray bundles of field points on the surfaces and
        the closeness of the surfaces to a pupil from real rays.

        For each field, a grid of rays over the entrance pupil (with its rim)
        is traced. On each surface (in its local frame) the footprint of the
        bundle (convex hull of the ray hits) has an area A and the radius
        sqrt(A/pi) of the circle of equal area. The ratio of that radius to
        the semi diameter r that the rays of all fields fill (the largest
        distance of any ray from the vertex), i.e. (A/(pi r**2))**0.5, tells
        how much of the surface a single field point lights up: 1 at a
        pupil, where all bundles overlap, and near 0 at a field surface,
        where each field point lights a small patch. ratio**2 is the share
        of the used area (the disc of radius r) that a single field fills;
        the ratio lies between 0 and 1. For a rotationally symmetric system the total radius
        is centre + radius of the bundle of the largest field, and the ratio
        of that field matches the paraxial `pupil_closeness()`.

        Parameters
        ----------
        fields : sequence, optional
            Fields (numbers for y fields or (x, y) pairs). Default: 0, 0.5
            and 1 times the maximum field; with rotational symmetry the
            fields of opposite sign light up mirrored footprints of equal
            reach.
        N : int, optional
            Rays across the pupil diameter of the grid.
        n_rim : int, optional
            Rays on the rim of the pupil, which outline the footprints.
        relative_to : "footprint" or "aperture", optional
            Divide by the semi diameter that all fields fill (default) or
            by the semi diameter of the surface (y_max/y_max_possible with
            the clear aperture, smaller where the apertures have margins;
            NaN for surfaces without one).
        clip : bool, optional
            Vignette rays outside the semi diameters.

        Returns
        -------
        Footprints
        """

        if fields is None:
            fx, fy = _field_xy(self.max_field)
            if fx == 0 and fy == 0:
                raise ValueError("Needs a field (the system has max_field = 0).")
            fields = [(t*fx, t*fy) for t in (0.0, 0.5, 1.0)]
        if relative_to not in ("footprint", "aperture"):
            raise ValueError("relative_to must be 'footprint' or 'aperture'.")
        _, PX, PY, inside = self._pupil_grid(N)
        phi = 2*np.pi*np.arange(n_rim)/n_rim
        px = np.concatenate([PX[inside], np.sin(phi)])
        py = np.concatenate([PY[inside], np.cos(phi)])
        frames = self.frames()[0]
        S = len(self.surfaces)
        centre = np.full((len(fields), S, 2), np.nan)
        radius = np.full((len(fields), S), np.nan)
        reach = np.zeros(S)
        for k, f in enumerate(fields):
            bundle = self.trace_pupil(f, px, py, clip=clip)
            ok = bundle.valid
            if not np.any(ok):
                continue
            for i, (o, R) in enumerate(frames):
                Q = ((bundle.points[i + 1, ok] - o) @ R)[:, :2]
                centre[k, i] = 0.5*(Q.min(axis=0) + Q.max(axis=0))
                radius[k, i] = np.sqrt(_hull_area(Q)/np.pi)
                reach[i] = max(reach[i], np.max(np.hypot(*Q.T)))
        if relative_to == "aperture":
            reach = np.array([np.nan if s.semi_diameter is None else s.semi_diameter
                              for s in self.surfaces])
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all rays lost: NaN
            ratio = radius/reach
            closeness = np.nanmean(ratio, axis=0)

        return Footprints(list(fields), centre, radius, reach, ratio, closeness)
