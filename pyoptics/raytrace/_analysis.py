"""Wavefronts, pupils, images and ray fans of a `System`.
"""

import numpy as np
from numpy import pi

from .. import imaging
from ..bases import fringe_zernike
from ..fft import inv_FT
from ..utils import freq_grid
from ._base import _dot, _norm
from ._results import OPDMap, Pupil, RayFan, RayMap, SpotDiagram


class AnalysisMixin:
    """Wavefront, pupil function, images and geometrical aberrations."""

    # OPD:
    def _reference(self, chief):
        """Centre, radius and side of the reference sphere (image frame)."""

        Ic, dc = (v[0] for v in self._image_hits(chief))
        xp_z = self._pupils()[2]
        size = max(np.sum(np.abs([s.thickness for s in self.surfaces])), 1.0)
        if np.isfinite(xp_z) and abs(xp_z) < 1e8*size:
            # exit pupil plane, nominally xp_z - image_z from the image plane:
            Qc = Ic + (xp_z - self.image_z - Ic[2])/dc[2]*dc
        else:
            Qc = self.to_image_frame(chief.points[-2, 0])
        L = _dot(Ic - Qc, dc)

        return Ic, _norm(Ic - Qc), np.sign(L) if L != 0 else 1.0

    def _opd(self, bundle, chief):
        """OPD (length units) of the rays of bundle relative to the chief ray."""

        Ic, R, side = self._reference(chief)
        n_img = self.n[-1]
        (I, d), opl = self._image_hits(bundle), bundle.opl[-1]
        w = I - Ic
        wd = _dot(w, d)
        # sqrt(R**2 + a) - R as a/(sqrt(R**2 + a) + R): the direct difference
        # loses the OPD to rounding for an exit pupil near infinity
        a = wd**2 - _dot(w, w)
        with np.errstate(invalid="ignore"):
            ds = wd + side*a/(np.sqrt(R**2 + a) + R)

        return opl - n_img*ds - chief.opl[-1, 0]

    @staticmethod
    def _pupil_grid(N):
        p = np.linspace(-1.0, 1.0, N)
        PX, PY = np.meshgrid(p, p)
        inside = PX**2 + PY**2 <= 1.0 + 1e-12

        return p, PX, PY, inside

    def opd(self, field=None, N=64, units="waves"):
        """OPD map over the pupil.

        Parameters
        ----------
        field : number, optional
            Default: maximum field.
        N : int, optional
            Samples across the pupil (a grid on [-1, 1]**2).
        units : {"waves", "length"}, optional

        Returns
        -------
        OPDMap
        """

        p, PX, PY, inside = self._pupil_grid(N)
        bundle = self.trace_pupil(field, PX[inside], PY[inside])
        chief = self.trace_pupil(field, 0.0, 0.0)
        W = np.full(PX.shape, np.nan)
        W[inside] = self._opd(bundle, chief)
        if units == "waves":
            W /= self.wavelength
        elif units != "length":
            raise ValueError("units must be 'waves' or 'length'")

        return OPDMap(p, p, W)

    def zernike(self, field=None, n_terms=16, N=64):
        """Fringe Zernike fit to the OPD map.

        Least squares fit of Z_1...Z_n_terms on the unit disk of pupil
        coordinates, i.e. normalized positions in the entrance pupil. Note
        that `imaging` (and `litho`) parametrize the pupil by the image space
        ray directions instead (see `pupil()`); for a lens that forms a real
        image the two are point-mirrored, and the coefficients of Zernikes
        that are odd in the azimuth (Z2, Z3, Z7, Z8, Z10, Z11, ...) change
        sign. Fit `pupil().phase` (or use `litho.lens.lens_aberrations()`)
        for coefficients to hand to `imaging`.

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        n_terms : int, optional
            Number of Fringe Zernikes.
        N : int, optional
            Samples across the pupil, see `opd()`.

        Returns
        -------
        coeffs : array
            Coefficients in waves, coeffs[j - 1] belongs to Z_j.
        """

        m = self.opd(field, N)
        PX, PY = np.meshgrid(m.px, m.py)
        ok = np.isfinite(m.W)
        A = np.column_stack([fringe_zernike(j, PX[ok], PY[ok])
                             for j in range(1, n_terms + 1)])

        return np.linalg.lstsq(A, m.W[ok], rcond=None)[0]

    def _valid_opd(self, field, N, remove_tilt):
        m = self.opd(field, N)
        PX, PY = np.meshgrid(m.px, m.py)
        ok = np.isfinite(m.W)
        W = m.W[ok]
        if remove_tilt:
            A = np.column_stack([np.ones_like(W), PX[ok], PY[ok]])
            W = W - A @ np.linalg.lstsq(A, W, rcond=None)[0]

        return W

    def rms_opd(self, field=None, N=64, remove_tilt=True):
        """RMS OPD over the (vignetted) pupil with uniform weighting.

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        N : int, optional
            Samples across the pupil.
        remove_tilt : bool, optional
            Remove the best fitting tilt (piston is always removed).

        Returns
        -------
        rms : number
            RMS OPD in waves; NaN if no ray reaches the image (e.g. all
            rays miss a surface).
        """

        W = self._valid_opd(field, N, remove_tilt)
        if W.size == 0:
            return np.nan

        return np.sqrt(np.mean((W - W.mean())**2))

    def strehl(self, field=None, N=64, remove_tilt=True):
        """Strehl ratio ``|<exp(2*pi*i*W)>|**2`` over the (vignetted) pupil.

        With remove_tilt (default), the best fitting tilt is removed, i.e.
        the reference point is moved close to the diffraction focus. Without,
        it is the intensity at the chief ray image point, which is the centre
        of `psf()`.

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        N : int, optional
            Samples across the pupil.
        remove_tilt : bool, optional

        Returns
        -------
        strehl : number
            NaN if no ray reaches the image.
        """

        W = self._valid_opd(field, N, remove_tilt)
        if W.size == 0:
            return np.nan

        return np.abs(np.mean(np.exp(2j*pi*W)))**2

    # hand-off to imaging:
    def pupil(self, field=None, N=64):
        """Exit pupil in the coordinates of `pyoptics.imaging`.

        The imaging pupil is parametrized by the transverse wave vector,
        (P_x, P_y) = n' (d_x, d_y)/NA with the image space ray directions d
        taken relative to the chief ray. The OPD of the traced rays is
        interpolated there; vignetted and unsampled regions are masked. NA is
        the largest ``n'|d - d_chief|`` of all rays. If surfaces have energy
        maps, the mask is the amplitude sqrt(`ray_power()`) of the rays
        (apodization), interpolated likewise; otherwise it is 0 or 1.
        Fresnel and coating losses are not included (they need
        `trace_polarization()`, e.g. `litho.lens.lens_apodization()`).

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        N : int, optional
            Samples across the pupil.

        Returns
        -------
        Pupil
            NA, vacuum wavenumber, phase and mask for `imaging.get_psf()`.
        """

        from scipy.interpolate import griddata

        _, PX, PY, inside = self._pupil_grid(N)
        # grid points plus a ring of rays on the rim:
        phi = np.linspace(0, 2*pi, 4*N, endpoint=False)
        px = np.concatenate([PX[inside], np.cos(phi)])
        py = np.concatenate([PY[inside], np.sin(phi)])
        bundle = self.trace_pupil(field, px, py)
        chief = self.trace_pupil(field, 0.0, 0.0)
        W = self._opd(bundle, chief)
        ok = bundle.valid
        n_img = self.n[-1]
        d, d_c = self._image_hits(bundle)[1], self._image_hits(chief)[1]
        q = n_img*(d[ok, :2] - d_c[0, :2])
        NA = np.max(_norm(q))
        q = q/NA
        phase_rays = 2*pi*W[ok]/self.wavelength
        if self._energy_surfaces():
            amplitude = np.sqrt(self.ray_power(bundle)[-1, ok])
        else:
            amplitude = None

        def phase(P_x, P_y):
            val = griddata(q, phase_rays, (P_x, P_y), method="linear")
            return np.nan_to_num(val)

        def mask(P_x, P_y):
            if amplitude is not None:
                return np.nan_to_num(griddata(q, amplitude, (P_x, P_y), method="linear"))
            val = griddata(q, phase_rays, (P_x, P_y), method="linear")
            return np.isfinite(val).astype(float)

        return Pupil(NA, 2*pi/self.wavelength, phase, mask)

    def psf(self, x, y, field=None, N=64, normalization="peak"):
        """Amplitude PSF on an image plane grid, centred on the chief ray.

        Computed with `imaging.get_psf()` from the traced pupil. With
        normalization="peak", ``|psf|**2`` is relative to the peak of the
        aberration-free PSF of the same pupil (Strehl ratio at the centre).

        Parameters
        ----------
        x, y : arrays
            Image plane coordinates relative to the chief ray.
        field : number or pair, optional
            See `rays()`.
        N : int, optional
            Samples across the pupil.
        normalization : str, optional
            See `imaging.get_psf()`.

        Returns
        -------
        psf : 2d array
            Complex amplitude PSF.
        """

        pup = self.pupil(field, N)

        return imaging.get_psf(x, y, pup.NA, pup.k, pup.mask, pup.phase, normalization)

    def mtf(self, x, y, field=None, N=64):
        """MTF from `imaging.get_mtf()` with the traced pupil.

        Parameters
        ----------
        x, y : arrays
            Image plane grid; the MTF is given on its frequency grid.
        field : number or pair, optional
            See `rays()`.
        N : int, optional
            Samples across the pupil.

        Returns
        -------
        mtf : 2d array
        """

        pup = self.pupil(field, N)

        return imaging.get_mtf(x, y, pup.NA, pup.k, pup.mask, pup.phase)

    def vectorial_focus(self, x, y, z=0.0, field=None, E_in=(1.0, 0.0), N=64, coatings=None,
                        media=None, normalization="peak"):
        """Vectorial focus (Debye-Wolf integral) of the polarization traced
        rays.

        Every image space ray is a plane wave in the direction d of the ray
        with the field of trace_polarization() (coatings, media, the
        transmittance of the surfaces) and the phase 2*pi*OPD/wavelength. The
        fields and OPDs are interpolated on the plane wave grid of the window
        x, y, weighted by 1/sqrt(``|d_z|``) as in
        propagators.vectorial_mansuripur() (uniform amplitude over the pupil,
        as in psf(), and energy conservation for an aplanatic system) and
        summed by an FFT. The field stays the same when the light travels in
        -z of the image frame (behind an odd number of mirrors); the plane
        waves then have k_z < 0.

        Parameters
        ----------
        x, y : arrays
            Linear coordinates (centred, as pyoptics.fft expects) in the
            image plane relative to the chief ray image point. The window
            sets the sampling of the pupil: its radius spans
            ``n'*NA*L/wavelength`` samples for a window of width L.
        z : number, optional
            Distance from the image plane along the z axis of the image frame.
        field : number or pair, optional
            Default: maximum field.
        E_in : Jones vector (2,), optional
            Input polarization on PolarizedBundle.basis_in (normalized here).
        N : int, optional
            Rays across the pupil.
        coatings, media : dict, optional
            See trace_polarization().
        normalization : {"peak", None}, optional
            "peak": relative to the peak amplitude of the scalar focus of the
            same, lossless and aberration-free pupil, so that ``|E|**2`` at
            the centre is the Strehl ratio times the transmittance (for
            small NA). None: unnormalized.

        Returns
        -------
        E : array
            Field [E_x, E_y, E_z] of shape (Ny, Nx, 3) in the image frame.
        """

        from scipy.interpolate import LinearNDInterpolator

        _, PX, PY, inside = self._pupil_grid(N)
        # grid points plus a ring of rays on the rim:
        phi = np.linspace(0, 2*pi, 4*N, endpoint=False)
        px = np.concatenate([PX[inside], np.cos(phi)])
        py = np.concatenate([PY[inside], np.sin(phi)])
        traced = self.trace_pupil_polarization(field, px, py, coatings=coatings, media=media)
        chief = self.trace_pupil(field, 0.0, 0.0)
        ok = traced.valid
        E_in = np.asarray(E_in, dtype=complex)
        W = self._opd(traced.bundle, chief)[ok]
        E = traced.field(E_in/np.linalg.norm(E_in))[ok]*np.exp(2j*pi*W/self.wavelength)[:, None]
        d = self._image_hits(traced.bundle)[1][ok]
        side = np.sign(np.mean(d[:, 2]))

        k = 2*pi*self.n[-1]/self.wavelength
        K_x, K_y = freq_grid(x, y, wavenumbers=True, normal_order=True)
        S_x, S_y = K_x/k, K_y/k
        # query points pulled towards the centre of the ray directions by
        # 1e-10: points on the edge of the convex hull of the rays (e.g. on
        # the rim of a symmetric pupil) are then inside, independent of the
        # rounding of the traced directions
        c = np.mean(d[:, :2], axis=0)
        E_s = LinearNDInterpolator(d[:, :2], E)(c[0] + (1 - 1e-10)*(S_x - c[0]),
                                                  c[1] + (1 - 1e-10)*(S_y - c[1]))
        pupil = np.isfinite(E_s[..., 0]) & (S_x**2 + S_y**2 < 1.0)
        S_z = side*np.sqrt(np.where(pupil, 1.0 - S_x**2 - S_y**2, 1.0))
        s = np.stack([S_x, S_y, S_z], axis=-1)
        E_s = np.where(pupil[..., None], E_s, 0.0)
        E_s = E_s - np.sum(E_s*s, axis=-1)[..., None]*s  # transverse to the plane waves
        weight = np.where(pupil, 1/np.sqrt(np.abs(S_z)), 0.0)
        E_f = np.stack([inv_FT(weight*np.exp(1j*k*z*S_z)*E_s[..., j]) for j in range(3)], axis=-1)
        if normalization == "peak":
            E_f = E_f/np.abs(inv_FT(weight)).max()
        elif normalization is not None:
            raise ValueError("normalization must be 'peak' or None")

        return E_f

    # geometrical aberrations:
    def ray_map(self, x, y, field=None, N=128, surface=None, clip=True):
        """Optical path and ray data on a grid of the image plane.

        Traces an N x N grid of rays over the entrance pupil and interpolates
        (linearly between the rays) the optical path of the rays arriving at
        the image plane onto the grid x, y of its local frame. Unlike opd(),
        this needs no reference sphere: the field on the image plane is
        proportional to exp(i*k_0*opl). Use it for afocal and double pass
        systems (interferometers, see `double_pass()`), whose output beam
        is (nearly) collimated, or wherever the image plane is a detector.

        Parameters
        ----------
        x, y : arrays
            Linear coordinates of the grid in the image plane.
        field : number or pair, optional
            Default: maximum field.
        N : int, optional
            Rays across the pupil diameter.
        surface : int, optional
            Surface whose ray intersections and directions are returned as
            well (default: the image plane).
        clip : bool, optional
            Vignette rays outside the semi diameters.

        Returns
        -------
        RayMap
        """

        from scipy.interpolate import griddata

        _, PX, PY, inside = self._pupil_grid(N)
        bundle = self.trace_pupil(field, PX[inside], PY[inside], clip=clip)
        ok = bundle.valid
        I = self.to_image_frame(bundle.points[-1, ok])
        plane = -1 if surface is None else surface + 1
        values = np.column_stack([bundle.opl[-1, ok], bundle.points[plane, ok],
                                  bundle.directions[plane, ok]])
        X, Y = np.meshgrid(x, y)
        V = griddata(I[:, :2], values, (X, Y), method="linear")
        mask = np.all(np.isfinite(V), axis=-1)
        directions = V[..., 4:]
        with np.errstate(invalid="ignore"):
            directions = directions/np.linalg.norm(directions, axis=-1, keepdims=True)

        return RayMap(np.asarray(x), np.asarray(y), V[..., 0], V[..., 1:4], directions, mask)

    def spot_diagram(self, field=None, N=31):
        """Spot diagram relative to the chief ray.

        Image plane intersections of a square grid of N x N pupil rays inside the
        unit disk.

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        N : int, optional
            Rays across the pupil.

        Returns
        -------
        SpotDiagram
            Intersections, RMS spot radius and centroid.
        """

        _, PX, PY, inside = self._pupil_grid(N)
        bundle = self.trace_pupil(field, PX[inside], PY[inside])
        chief = self.trace_pupil(field, 0.0, 0.0)
        I = self._image_hits(bundle)[0][bundle.valid] - self._image_hits(chief)[0][0]
        x, y = I[:, 0], I[:, 1]
        centroid = (x.mean(), y.mean())
        rms = np.sqrt(np.mean((x - centroid[0])**2 + (y - centroid[1])**2))

        return SpotDiagram(x, y, rms, centroid)

    def ray_fan(self, field=None, N=51):
        """Transverse ray aberrations of the tangential and sagittal fans.

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        N : int, optional
            Rays per fan.

        Returns
        -------
        RayFan
            Pupil coordinates and the aberrations relative to the chief ray.
        """

        p = np.linspace(-1.0, 1.0, N)
        hits = lambda px, py: self._image_hits(self.trace_pupil(field, px, py))[0]
        chief = hits(0.0, 0.0)[0]
        tan = hits(0.0*p, p)
        sag = hits(p, 0.0*p)

        return RayFan(p, tan[:, 1] - chief[1], sag[:, 0] - chief[0])
