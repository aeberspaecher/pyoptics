"""Ray launching, aiming and tracing of a `System`.
"""

import numpy as np
from scipy.spatial import cKDTree

from .. import _raytrace_numba
from ..materials import Material
from ._base import (
    _RayFields, _SharedCache, _dot, _field_xy, _launch_basis, _norm, _sub, field_direction,
)
from ._diffractive import DiffractiveSurface, GratingSurface, ZernikePhaseSurface
from ._polarized import PolarizedBundle, _reflection_prt, _refraction_prt, _rotation_prt
from ._results import RayBundle, Rays, RealPupil
from ._surfaces import CoordinateBreak, IdealLens, _kernel_types


def _use_numba():
    """The switch `raytrace.use_numba`, which can be changed at any time."""

    from .. import raytrace

    return raytrace.use_numba


class TraceMixin:
    """Launching, aiming and tracing of rays."""

    # real rays:
    def rays(self, field=None, px=0.0, py=0.0, aim=None):
        """Rays from an object point through points of the entrance pupil.

        With ``wide_angle``, the rays start on a plane normal to their
        direction, at the points (a, b) along the axes (e1, e2) of
        `field_direction()` from the point where the plane meets the axis
        (the paraxial entrance pupil plane on the axis). The chief ray is
        aimed at the centre of the stop by continuation in the field angle
        from the axis, and the start of the other rays is the linear map of
        their stop targets around it (its Jacobian), which follows an
        entrance pupil that moves, tilts and grows with the field; without
        ray aiming that linear estimate is used as it is.

        Parameters
        ----------
        field : number or pair, optional
            Field angle in radians (object at infinity) or object height; a number
            is a y field, a pair (x, y). Default: the maximum field.
        px, py : numbers or arrays, optional
            Normalized entrance pupil coordinates (broadcast against each other).
        aim : bool, optional
            Ray aiming at the real stop (default: self.ray_aiming).

        Returns
        -------
        Rays
            Start points, directions and optical paths for `trace()`.
        """

        field = self.max_field if field is None else field

        return self._rays_fields([field], px, py, aim)[0]

    def _rays_fields(self, fields, px=0.0, py=0.0, aim=None):
        """`rays()` of the same pupil points at several fields: a list of
        Rays, one per field. With ray aiming, the rays of all fields are
        aimed together (one Newton iteration for all of them; the same rays
        as one field at a time)."""

        px, py = np.broadcast_arrays(np.atleast_1d(np.asarray(px, float)),
                                     np.atleast_1d(np.asarray(py, float)))
        px, py = px.ravel(), py.ravel()
        guesses = []
        ep_z = None
        if self.infinite_object:
            ep_z, ep_r = self._pupils()[:2]
        if not self._wide:
            if not self.infinite_object:
                u_m, u_c = self._object_slopes()
        for field in fields:
            if self._wide:
                guesses.append(self._wide_guess(field, px, py))
            elif self.infinite_object:
                guesses.append((px*ep_r, py*ep_r))
            else:
                fx, fy = _field_xy(field)
                guesses.append((u_c*fx + px*u_m, u_c*fy + py*u_m))
        if self.ray_aiming if aim is None else aim:
            if self._wide:
                guesses = [self._aim(f, a, b, px, py) for f, (a, b) in zip(fields, guesses)]
            else:
                guesses = self._aim_fields(fields, guesses, px, py)

        return [self._launch(f, a, b, ep_z) for f, (a, b) in zip(fields, guesses)]

    @property
    def _wide(self):
        return getattr(self, "wide_angle", False) and self.infinite_object

    def _launch_distance(self, ep_z):
        """Distance of the start plane of wide angle rays from the axis
        point of the launch plane: beyond the first surface for any
        direction."""

        s = self.surfaces[0]
        h = s.semi_diameter
        if h is None:
            h = max(np.sum(np.abs([t.thickness for t in self.surfaces])), 1.0)
        sag = np.nan_to_num(s.sag(np.array([h*h]))[0], nan=abs(s.R) if np.isfinite(s.R) else h)

        return 1.1*np.hypot(h, abs(ep_z) + abs(sag)) + 0.05*h

    def _launch(self, field, a, b, ep_z=None):
        """Rays through the points (a, b) of the paraxial entrance pupil plane
        (object at infinity) or from the object point with the slopes
        (a, b) = (dx/dz, dy/dz) (finite object); wide angle: through the
        points (a, b) of the plane normal to the rays at the axis point of
        the paraxial entrance pupil. ep_z: the entrance pupil, if known."""

        n0 = self.n_object
        fx, fy = _field_xy(field)
        if ep_z is None and self.infinite_object:
            ep_z = self._constants[2] if self.__dict__.get("_constants") else self._pupils()[0]
        if self._wide:
            d = field_direction(field)
            e1, e2 = _launch_basis(d)
            a, b = np.asarray(a, float), np.asarray(b, float)
            E = np.array([0.0, 0.0, ep_z]) + a[:, None]*e1 + b[:, None]*e2
            L = self._launch_distance(ep_z)
            P = E - L*d
            d = np.tile(d, (len(a), 1))
            opl = np.full(len(a), -n0*L)
        elif self.infinite_object:
            E = np.stack([a, b, np.full(len(a), ep_z)], axis=-1)
            if isinstance(field, _RayFields):
                d = np.stack([np.tan(fx), np.tan(fy), np.ones(len(a))], axis=-1)
                d = d/_norm(d)[:, None]
            else:
                d = np.array([np.tan(fx), np.tan(fy), 1.0])
                d = np.tile(d/_norm(d), (len(a), 1))
            scale = max(np.sum(np.abs([s.thickness for s in self.surfaces])), 1.0)
            z0 = min(0.0, ep_z) - 0.1*scale
            P = E - ((ep_z - z0)/d[:, 2])[:, None]*d
            opl = n0*_dot(P - [0.0, 0.0, ep_z], d)
        else:
            d = np.stack([a, b, np.ones(len(a))], axis=-1)
            d /= _norm(d)[:, None]
            if isinstance(field, _RayFields):
                P = np.stack([fx, fy, np.full(len(a), -self.object_distance)], axis=-1)
            else:
                P = np.tile(np.array([fx, fy, -self.object_distance]), (len(a), 1))
            opl = np.zeros(len(a))

        return Rays(P, d, opl)

    def _wide_chief(self, field):
        """Launch parameters (a, b) of the wide angle chief ray through the
        centre of the stop and the inverse Jacobian of its stop hit with
        respect to (a, b), by continuation in the field angle from the axis
        (cached for the state of the system; with aim_warm_start the cached
        ray of a changed system is tried first)."""

        cache = self.__dict__.get("_aim_cache")
        if cache is None:
            cache = self.__dict__["_aim_cache"] = _SharedCache()
        fx, fy = _field_xy(field)
        key = ("wide chief", fx, fy)
        state = self._state_key()
        entry = cache.get(key)
        if entry is not None and entry[0] == state:
            return entry[1]
        a_s = self.surfaces[self.stop_index].semi_diameter
        zero = np.zeros(1)
        a = b = None
        if entry is not None and self.aim_warm_start:
            a, b, done = self._newton_aim(field, np.array([entry[1][0]]), np.array([entry[1][1]]),
                                          zero, zero, iterations=8, polish=True)
            if not done[0]:
                a = b = None
        if a is None:
            n = max(1, int(np.ceil(np.hypot(fx, fy)/self.wide_angle_step - 1e-9)))
            a, b = zero.copy(), zero.copy()
            for k in range(1, n + 1):
                a_k, b_k, done = self._newton_aim((fx*k/n, fy*k/n), a, b, zero, zero,
                                                  iterations=12)
                if not done[0]:
                    raise ValueError("Wide angle aiming of the chief ray failed at the field "
                                     "({:.4g}, {:.4g}) rad.".format(fx*k/n, fy*k/n))
                a, b = a_k, b_k
        # Jacobian of the stop hit by central differences:
        h = 1e-6*max(a_s, 1e-12)
        A = np.array([a[0] + h, a[0] - h, a[0], a[0]])
        B = np.array([b[0], b[0], b[0] + h, b[0] - h])
        hx, hy = self._stop_hits(field, A, B)
        J = np.array([[hx[0] - hx[1], hx[2] - hx[3]], [hy[0] - hy[1], hy[2] - hy[3]]])/(2*h)
        result = (float(a[0]), float(b[0]), np.linalg.inv(J))
        if len(cache) >= 256:
            cache.pop(next(iter(cache)))
        cache.pop(key, None)
        cache[key] = (state, result)

        return result

    def _wide_guess(self, field, px, py):
        """Start (a, b) of wide angle rays: the linear map of the stop around
        the chief ray."""

        a_c, b_c, Jinv = self._wide_chief(field)
        a_s = self.surfaces[self.stop_index].semi_diameter
        sign = np.sign(self._ep_matrix()[0])
        tx, ty = sign*px*a_s, sign*py*a_s

        return a_c + Jinv[0, 0]*tx + Jinv[0, 1]*ty, b_c + Jinv[1, 0]*tx + Jinv[1, 1]*ty

    def real_entrance_pupil(self, field=None, n_rim=64):
        """The real entrance pupil of a field point (object at infinity).

        The bundle of parallel rays that fills the stop, seen from the field
        point: its position (where the chief ray crosses the axis) and its
        area in a plane normal to the rays. In a wide angle lens both change
        with the field: the pupil moves forwards and turns towards the
        field, and its projected area can grow (notebook 436, fisheye
        lenses). The rim rays are aimed at the rim of the stop.

        Parameters
        ----------
        field : number or pair, optional
            Default: the maximum field.
        n_rim : int, optional
            Rays on the rim.

        Returns
        -------
        RealPupil
        """

        if not self.infinite_object:
            raise NotImplementedError("The real entrance pupil needs an object at infinity.")
        field = self.max_field if field is None else field
        phi = 2*np.pi*np.arange(n_rim)/n_rim
        chief = self.rays(field, 0.0, 0.0, aim=True)
        rim = self.rays(field, np.sin(phi), np.cos(phi), aim=True)
        d = chief.directions[0]
        e1, e2 = _launch_basis(d)
        Q = rim.points - chief.points[0]
        uv = np.stack([_dot(Q, e1), _dot(Q, e2)], axis=-1)
        u, v = uv.T
        area = 0.5*abs(np.sum(u*np.roll(v, -1) - np.roll(u, -1)*v))
        # crossing of the chief ray with the axis (closest approach):
        P = chief.points[0]
        r2 = d[0]**2 + d[1]**2
        if r2 < 1e-24:
            z = self._pupils()[0]
        else:
            t = -(P[0]*d[0] + P[1]*d[1])/r2
            z = P[2] + t*d[2]

        return RealPupil(field, float(z), float(area), float(np.ptp(u)), float(np.ptp(v)), uv,
                         chief)

    def _stop_hits(self, field, a, b):
        """Ray hits on the stop in its local frame."""

        bundle = self.trace(self._launch(field, a, b), clip=False, last=self.stop_index)
        o, R = self.frames()[0][self.stop_index]
        Q = (bundle.points[-1] - o) @ R

        return Q[:, 0], Q[:, 1]

    def _aim(self, field, a, b, px, py):
        """Launch parameters (a, b) of the rays that hit the stop at (px, py)
        times its semi diameter: Newton's method from the paraxial guess.
        Rays for which that fails (a strong pupil aberration, as in high NA
        lenses, sends the paraxial guess outside the aspheres or the spheres
        of the lens, or Newton's method converges to a ray that passes the
        stop on a folded path far outside the clear apertures) are aimed by
        continuation: in steps from the nearest aimed ray (or the chief ray)
        to the target, each step starting from the previous solution, with
        the steps halved where Newton's method still fails. The rays are
        aimed outwards in rings, each from the rays aimed before.

        The surface frames and indices are computed once for all traces."""

        # aimed rays of the same field and pupil points: returned again for
        # the same state of the system; with aim_warm_start also the start
        # of Newton's method for a changed system (an optimizer aims the
        # same rays of slightly changed systems over and over). The cache
        # is shared by the copies of the system.
        return self._aim_fields([field], [(a, b)], px, py)[0]

    def _aim_fields(self, fields, guesses, px, py):
        """`_aim()` of the same pupil points at several fields, from the
        guesses [(a, b), ...] of each field: the fields not in the cache are
        aimed together, one Newton iteration for the rays of all of them.
        Returns [(a, b), ...]."""

        cache = self.__dict__.get("_aim_cache")
        if cache is None:
            cache = self.__dict__["_aim_cache"] = _SharedCache()
        state = self._state_key()
        out = [None]*len(fields)
        cold, warm = [], []
        for j, field in enumerate(fields):
            key = (tuple(float(v) for v in _field_xy(field)), px.tobytes(), py.tobytes())
            entry = cache.get(key)
            if entry is not None and entry[0] == state:
                out[j] = entry[1].copy(), entry[2].copy()
            elif entry is not None and self.aim_warm_start:
                warm.append((j, key, entry[1:]))
            else:
                cold.append((j, key, None))
        if cold or warm:
            self._constants = None
            self._constants = self.frames(), self.n, self._pupils()[0]
            self._aim_memo = {}
            try:
                # wide angle rays start from planes that turn with the
                # field: one field at a time
                batches = [[m] for m in cold + warm] if self._wide else [cold, warm]
                for group in batches:
                    if not group:
                        continue
                    n = len(px)
                    if self._wide:
                        field = fields[group[0][0]]
                    else:
                        xy = [_field_xy(fields[j]) for j, _, _ in group]
                        field = _RayFields(np.repeat([f[0] for f in xy], n),
                                           np.repeat([f[1] for f in xy], n))
                    a = np.concatenate([np.asarray(guesses[j][0], float) for j, _, _ in group])
                    b = np.concatenate([np.asarray(guesses[j][1], float) for j, _, _ in group])
                    w = None
                    if group[0][2] is not None:
                        w = tuple(np.concatenate([e[k] for _, _, e in group]) for k in range(2))
                    a, b = self._aim_rays(field, a, b, np.tile(px, len(group)), np.tile(py, len(group)),
                                          w, np.repeat(np.arange(len(group)), n))
                    for g, (j, key, _) in enumerate(group):
                        sl = slice(g*n, (g + 1)*n)
                        out[j] = a[sl].copy(), b[sl].copy()
                        if len(cache) >= 256:
                            cache.pop(next(iter(cache)))
                        cache.pop(key, None)
                        cache[key] = (state, a[sl].copy(), b[sl].copy())
            finally:
                self._constants = None
                self._aim_memo = None

        return out

    def _aim_rays(self, field, a, b, px, py, warm=None, groups=None):
        """Aim the rays: field is the field of all rays or their fields
        (`_RayFields`), groups the field of each ray (an index; each group
        is aimed as if alone: its own spread, outliers, chief ray and rings
        of the continuation)."""

        a_s = self.surfaces[self.stop_index].semi_diameter
        sign = np.sign(self._ep_matrix()[0]) if self.infinite_object else 1.0
        tx, ty = sign*px*a_s, sign*py*a_s
        a0, b0 = np.asarray(a, float), np.asarray(b, float)
        if groups is None:
            groups = np.zeros(len(a0), int)
        members = [np.flatnonzero(groups == g) for g in range(groups.max() + 1 if len(groups) else 0)]
        if warm is not None:
            # from the aimed rays of a nearby system; where they fail, from the paraxial guess
            a_w, b_w = (np.where(np.isfinite(w), w, g) for w, g in zip(warm, (a0, b0)))
            a, b, done = self._newton_aim(field, a_w, b_w, tx, ty, iterations=6, polish=True)
            if not np.all(done):
                a_p, b_p, done_p = self._newton_aim(_sub(field, ~done), a0[~done], b0[~done],
                                                    tx[~done], ty[~done], iterations=6)
                a, b = a.copy(), b.copy()
                a[~done], b[~done] = a_p, b_p
                done = done.copy()
                done[~done] = done_p
        else:
            a, b, done = self._newton_aim(field, a, b, tx, ty, iterations=6)
        # a solution far from the paraxial guess (more than twice the spread
        # of the guesses over the pupil of its field away) passes the stop on
        # a folded path: aim it by continuation instead
        spread = np.zeros(len(a0))
        for m in members:
            sp = np.max(np.hypot(a0[m] - np.mean(a0[m]), b0[m] - np.mean(b0[m])), initial=0.0)
            if not self.infinite_object:
                sp = max(sp, abs(self._object_slopes()[0]))
            spread[m] = sp
        with np.errstate(invalid="ignore"):
            done = done & ((spread <= 0) | (np.hypot(a - a0, b - b0) <= 2*spread))
        for m in members:
            done[m] = done[m] & ~self._aim_outliers(a[m], b[m], tx[m], ty[m], done[m], a_s)
        if np.all(done):
            return a, b
        a, b = a.copy(), b.copy()
        # aimed rays of each field: their targets and launch parameters
        known_t = [np.stack([tx[m][done[m]], ty[m][done[m]]], axis=-1) for m in members]
        known_ab = [np.stack([a[m][done[m]], b[m][done[m]]], axis=-1) for m in members]
        # fields without an aimed ray: from the chief ray
        empty = [g for g, m in enumerate(members) if len(m) and not np.any(done[m])]
        if empty:
            first = np.array([members[g][0] for g in empty])
            f_c = _sub(field, first)
            if self._wide:
                a_c, b_c = (np.array([v]) for v in self._wide_chief(field)[:2])
            elif self.infinite_object:
                a_c, b_c = np.zeros(len(empty)), np.zeros(len(empty))
            else:
                u_c = self._object_slopes()[1]
                fx, fy = _field_xy(f_c)
                a_c, b_c = u_c*np.broadcast_to(fx, len(empty)), u_c*np.broadcast_to(fy, len(empty))
            a_c, b_c, _ = self._newton_aim(f_c, a_c, b_c, np.zeros(len(empty)), np.zeros(len(empty)))
            for k, g in enumerate(empty):
                known_t[g], known_ab[g] = np.zeros((1, 2)), np.array([[a_c[k], b_c[k]]])
        lost = [m[~done[m]] for m in members]
        # small steps keep the rays on the physical branch (large ones can
        # converge to rays that pass the stop on folded paths outside the
        # clear apertures):
        h = a_s/8
        while any(len(lo) for lo in lost):
            # this ring of each field: the lost rays within one step of its
            # aimed region, from the nearest aimed ray of the field
            # (a k-d tree: a brute force search costs len(lost)*len(known),
            # quadratic in the number of rays)
            ring_i, ring_t0, ring_ab, ring_steps, ring_g = [], [], [], [], []
            for g, lo in enumerate(lost):
                if not len(lo):
                    continue
                dist, nearest = cKDTree(known_t[g]).query(np.stack([tx[lo], ty[lo]], axis=-1))
                ring = dist <= dist.min() + h
                steps = max(1, int(np.ceil((dist.min() + h)/h - 1e-9)))
                k = nearest[ring]
                ring_i.append(lo[ring])
                ring_t0.append(known_t[g][k])
                ring_ab.append(known_ab[g][k])
                ring_steps.append(np.full(len(k), steps))
                ring_g.append(np.full(len(k), g))
                lost[g] = lo[~ring]
            i, t0, ab = np.concatenate(ring_i), np.concatenate(ring_t0), np.concatenate(ring_ab)
            st, rg = np.concatenate(ring_steps), np.concatenate(ring_g)
            a_r, b_r = ab[:, 0].copy(), ab[:, 1].copy()
            for steps in np.unique(st):
                q = st == steps
                iq = i[q]
                a_q, b_q = a_r[q], b_r[q]
                for j in range(steps):
                    a_q, b_q = self._continue_aim(_sub(field, iq), a_q, b_q, t0[q, 0], t0[q, 1],
                                                  tx[iq], ty[iq], j/steps, (j + 1)/steps)
                a_r[q], b_r[q] = a_q, b_q
            ok = np.isfinite(a_r + b_r)
            a[i[ok]], b[i[ok]] = a_r[ok], b_r[ok]
            for g in np.unique(rg):
                q = ok & (rg == g)
                known_t[g] = np.concatenate([known_t[g], np.stack([tx[i[q]], ty[i[q]]], axis=-1)])
                known_ab[g] = np.concatenate([known_ab[g], np.stack([a_r[q], b_r[q]], axis=-1)])

        return a, b

    @staticmethod
    def _aim_outliers(a, b, tx, ty, done, a_s):
        """Rays whose launch parameters leave the smooth map from stop hits
        to launch parameters of the others: a folded path that reaches the
        stop point through another part of a surface in front of it, close
        enough to the paraxial guess to pass the spread test. The map is a
        least squares cubic over the converged rays (twice, without the
        outliers of the first fit); a ray is an outlier when it is more than
        20 times the median residual and 1e-6 off."""

        out = np.zeros(len(a), bool)
        idx = np.flatnonzero(done & np.isfinite(a + b))
        if len(idx) < 30:
            return out
        u, v = tx[idx]/a_s, ty[idx]/a_s
        M = np.stack([u**i*v**j for i in range(4) for j in range(4 - i)], axis=-1)
        keep = np.ones(len(idx), bool)
        for _ in range(2):
            coef = np.linalg.lstsq(M[keep], np.stack([a[idx], b[idx]], -1)[keep], rcond=None)[0]
            res = np.hypot(*(M @ coef - np.stack([a[idx], b[idx]], -1)).T)
            keep = res <= max(20*np.median(res[keep]), 1e-6)
        out[idx[~keep]] = True

        return out

    def _continue_aim(self, field, a, b, tx0, ty0, tx1, ty1, s0, s1, depth=0):
        """Aim from the solutions (a, b) for the stop hits t0 + s0*(t1 - t0)
        to those for t0 + s1*(t1 - t0), bisecting the step for the rays that
        fail (NaN where they still fail after 6 bisections)."""

        a_n, b_n, done = self._newton_aim(field, a, b, tx0 + s1*(tx1 - tx0), ty0 + s1*(ty1 - ty0),
                                          iterations=5)
        if np.all(done):
            return a_n, b_n
        a_n, b_n = a_n.copy(), b_n.copy()
        bad = ~done
        if depth == 6:
            a_n[bad], b_n[bad] = np.nan, np.nan
            return a_n, b_n
        s_m = (s0 + s1)/2
        sub = (tx0[bad], ty0[bad], tx1[bad], ty1[bad])
        f_bad = _sub(field, bad)
        a_m, b_m = self._continue_aim(f_bad, a[bad], b[bad], *sub, s0, s_m, depth + 1)
        ok = np.isfinite(a_m + b_m)
        a_m[ok], b_m[ok] = self._continue_aim(_sub(f_bad, ok), a_m[ok], b_m[ok],
                                              *(v[ok] for v in sub), s_m, s1, depth + 1)
        a_n[bad], b_n[bad] = a_m, b_m

        return a_n, b_n

    def _newton_aim(self, field, a, b, tx, ty, iterations=30, polish=False):
        """Newton's method for the stop hits (tx, ty); also returns which
        rays converged. Rays that converged (or failed) drop out of the
        iteration; the finite difference rays are traced together with the
        rays themselves."""

        a_s = self.surfaces[self.stop_index].semi_diameter
        scale = max(a_s, 1e-12)
        eps = 1e-6*scale if self.infinite_object else 1e-6*max(abs(self._object_slopes()[0]), 1e-12)
        a, b = np.array(a, dtype=float), np.array(b, dtype=float)
        tx, ty = np.broadcast_to(tx, a.shape), np.broadcast_to(ty, a.shape)
        hit = np.zeros(len(a), dtype=bool)  # residual known to be below the tolerance
        active = np.arange(len(a))
        for it in range(iterations + 1):
            n = len(active)
            if n == 0:
                break
            a_i, b_i = a[active], b[active]
            last = it == iterations
            if last:  # only the residual
                hx, hy = self._stop_hits(_sub(field, active), a_i, b_i)
            else:
                h_x, h_y = self._stop_hits(_sub(field, np.tile(active, 3)),
                                           np.concatenate([a_i, a_i + eps, a_i]),
                                           np.concatenate([b_i, b_i, b_i + eps]))
                hx, hy = h_x[:n], h_y[:n]
            rx, ry = hx - tx[active], hy - ty[active]
            res = np.hypot(rx, ry)
            hit[active] = res < 1e-9*scale
            # converged, or no finite residual: done iterating
            # (polish: at least one step, from a start that is already close,
            # so that the result is as accurate as from a far start)
            stop = ~np.isfinite(rx + ry) | ((res < 1e-13*scale) & (it > 0 or not polish))
            if last:
                break
            h1x, h1y, h2x, h2y = h_x[n:2*n], h_y[n:2*n], h_x[2*n:], h_y[2*n:]
            J00, J10 = (h1x - hx)/eps, (h1y - hy)/eps
            J01, J11 = (h2x - hx)/eps, (h2y - hy)/eps
            with np.errstate(invalid="ignore", divide="ignore"):
                det = J00*J11 - J01*J10
                da = (J11*rx - J01*ry)/det
                db = (-J10*rx + J00*ry)/det
                ok = np.isfinite(da + db) & ~stop
            a[active[ok]] -= da[ok]
            b[active[ok]] -= db[ok]
            # rays that took no step keep their residual
            active = active[ok]
        done = hit
        # a solution far outside the clear apertures passes the stop on a
        # folded path (a wrong branch of the aspheres or spheres):
        if np.any(done):
            done[done] = self._inside_apertures(_sub(field, done), a[done], b[done], 1.05)

        return a, b, done

    def _inside_apertures(self, field, a, b, margin):
        """Whether the rays stay within margin times the semi diameters of
        all surfaces."""

        bundle = self.trace(self._launch(field, a, b), clip=False, last=len(self.surfaces) - 1)
        inside = np.ones(len(a), dtype=bool)
        frames = self.frames()[0]
        for i, s in enumerate(self.surfaces):
            if s.semi_diameter is None or isinstance(s, CoordinateBreak):
                continue
            o, R = frames[i]
            Q = (bundle.points[i + 1] - o) @ R
            with np.errstate(invalid="ignore"):
                inside &= ~(np.hypot(Q[:, 0], Q[:, 1]) > margin*s.semi_diameter)

        return inside

    def trace(self, rays, clip=True, last=None):
        """Trace rays through the system.

        Geometry and optical path only: the rays keep their power at every
        surface (no Fresnel or coating losses; use `trace_polarization()`
        for those, and `ray_power()` for energy maps).

        Parameters
        ----------
        rays : Rays
            Start points (in object space, in front of the first surface),
            unit directions and optical path, e.g. from `rays()`.
        clip : bool, optional
            Vignette rays outside the semi diameters.
        last : int, optional
            Stop at this surface (no image plane); default: trace to the
            image plane.

        Returns
        -------
        RayBundle
        """

        P = np.array(rays.points, dtype=float).reshape(-1, 3)
        d = np.array(rays.directions, dtype=float).reshape(-1, 3)
        opl = np.array(rays.opl, dtype=float).reshape(-1)
        n = self.n
        frames, (o_img, R_img) = self.frames()
        valid = np.ones(len(P), dtype=bool)
        points, directions, opls = [P], [d], [opl]
        n_surf = len(self.surfaces) if last is None else last + 1
        # the kernel's surface parameters: packed once while the system is
        # fixed (while rays are aimed: many traces of few rays each)
        cache = self.__dict__.get("_aim_memo") if self.__dict__.get("_constants") else None
        packed = cache.get(("pack", n_surf)) if cache is not None else None
        if packed is None:
            kinds = [_raytrace_numba.surface_kind(s, _kernel_types()) for s in self.surfaces[:n_surf]]
            if _use_numba() and _raytrace_numba.available and None not in kinds:
                packed = _raytrace_numba.pack(frames[:n_surf], self.surfaces[:n_surf], kinds)
                if cache is not None:
                    cache[("pack", n_surf)] = packed
        if packed is not None and _use_numba() and _raytrace_numba.available:
            points, directions, opls, valid = _raytrace_numba.run(packed, P, d, opl, n, clip)
            P, d, opl = points[-1], directions[-1], opls[-1]
            points, directions, opls = list(points), list(directions), list(opls)
            n_surf = 0  # traced
        for i in range(n_surf):
            s = self.surfaces[i]
            if isinstance(s, CoordinateBreak):
                points.append(P)
                directions.append(d)
                opls.append(opl)
                continue
            o, R = frames[i]
            # local coordinates (row vectors: x @ R = R.T x):
            P_l, d_l = (P - o) @ R, d @ R
            t = s.intersect(P_l, d_l)
            Q = P_l + t[:, None]*d_l
            opl = opl + n[i]*t
            if clip and s.semi_diameter is not None:
                valid &= np.hypot(Q[:, 0], Q[:, 1]) <= s.semi_diameter*(1 + 1e-9)
            if isinstance(s, (GratingSurface, DiffractiveSurface, ZernikePhaseSurface)):
                d_l, dopl = s.deflect(Q, d_l, n[i], n[i + 1], self.wavelength)
            else:
                d_l, dopl = s.deflect(Q, d_l, n[i], n[i + 1])
            P, d = o + Q @ R.T, d_l @ R.T
            opl = opl + dopl
            valid &= np.isfinite(t) & np.all(np.isfinite(d), axis=-1)
            P, d, opl = self._lose(P, d, opl, valid)
            points.append(P)
            directions.append(d)
            opls.append(opl)
        if last is None:
            normal = R_img[:, 2]
            with np.errstate(invalid="ignore", divide="ignore"):
                t = _dot(o_img - P, normal)/_dot(d, normal)
            P = P + t[:, None]*d
            opl = opl + n[-1]*t
            valid &= np.isfinite(t)
            P, d, opl = self._lose(P, d, opl, valid)
            points.append(P)
            directions.append(d)
            opls.append(opl)

        return RayBundle(np.array(points), np.array(directions), np.array(opls), valid, n)

    @staticmethod
    def _lose(P, d, opl, valid):
        P, d, opl = P.copy(), d.copy(), opl.copy()
        P[~valid] = np.nan
        d[~valid] = np.nan
        opl[~valid] = np.nan

        return P, d, opl

    def _energy_surfaces(self):
        return [i for i, s in enumerate(self.surfaces)
                if getattr(s, "energy_map", None) is not None and not isinstance(s, CoordinateBreak)]

    def ray_power(self, bundle):
        """Power fractions of traced rays from the energy maps of the
        surfaces (``energy_map`` of `Surface`).

        Every surface with an energy map multiplies the power of a ray by
        the value of its map where the ray hits it (local coordinates). Other
        losses (Fresnel, coatings, absorption) are those of
        `trace_polarization()`, which includes the energy maps as well.

        Parameters
        ----------
        bundle : RayBundle
            From `trace()`.

        Returns
        -------
        power : (S + 2, N) array
            1 at the start, then the power behind each surface and at the
            image plane; NaN for lost rays.
        """

        frames = self.frames()[0]
        n_planes, N = bundle.points.shape[:2]
        T = np.ones(N)
        planes = [T.copy()]
        for i, s in enumerate(self.surfaces[:n_planes - 1]):
            m = getattr(s, "energy_map", None)
            if m is not None and not isinstance(s, CoordinateBreak):
                o, R = frames[i]
                Q = (bundle.points[i + 1] - o) @ R
                T = T*np.clip(m(Q[:, 0], Q[:, 1]), 0.0, None)
            planes.append(T.copy())
        if len(planes) < n_planes:
            planes.append(T.copy())
        power = np.array(planes)
        power[:, ~bundle.valid] = np.nan

        return power

    def trace_pupil(self, field=None, px=0.0, py=0.0, clip=True):
        """Trace rays through the pupil points (px, py) at field.

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        px, py : numbers or arrays, optional
            Normalized entrance pupil coordinates.
        clip : bool, optional
            Vignette rays outside the semi diameters.

        Returns
        -------
        RayBundle
        """

        return self.trace(self.rays(field, px, py), clip=clip)

    def trace_polarization(self, rays, clip=True, coatings=None, media=None):
        """Trace rays with their polarization and power (see the module
        docstring).

        The only sequential trace with Fresnel losses: every refracting
        surface transmits with the s and p Fresnel coefficients of the bare
        interface or of its coating, mirrors reflect through their coating
        (perfectly without one), and absorbing media and energy maps reduce
        the power. `trace()` is lossless.

        Parameters
        ----------
        rays : Rays
        clip : bool, optional
            Vignette rays outside the semi diameters.
        coatings : dict {i: Coating or None}, optional
            Coatings that replace those of the surfaces i.
        media : dict {i: Material}, optional
            Media behind the surfaces i for the polarization (e.g. a
            materials.CubicCrystal); the refractive index of the rays stays
            that of the system.

        Returns
        -------
        PolarizedBundle
        """

        bundle = self.trace(rays, clip=clip)
        ok = bundle.valid
        n, wl, wl_nm = bundle.n, self.wavelength, self.wavelength_nm
        frames, (_, R_img) = self.frames()
        coatings, media = coatings or {}, media or {}
        P = np.full((len(ok), 3, 3), np.nan, dtype=complex)
        P[ok] = np.eye(3)
        planes = [P.copy()]
        medium, R_medium = None, np.eye(3)

        def propagate(j):
            # through the medium from plane j - 1 to plane j
            if medium is None:
                return
            L = _norm(bundle.points[j][ok] - bundle.points[j - 1][ok])
            k = bundle.directions[j - 1][ok] @ R_medium
            M = medium.propagation(k, L, wl, wl_nm)
            P[ok] = R_medium @ M @ R_medium.T @ P[ok]

        for i, s in enumerate(self.surfaces):
            propagate(i + 1)
            o, R = frames[i]
            k1, k2 = bundle.directions[i][ok], bundle.directions[i + 1][ok]
            coating = coatings.get(i, s.coating)
            if isinstance(s, CoordinateBreak):
                M = None
            elif isinstance(s, IdealLens):
                M = _rotation_prt(k1, k2)
            elif s.mirror or n[i] != n[i + 1] or coating is not None:
                Q = (bundle.points[i + 1][ok] - o) @ R
                normal = s.normal(Q) @ R.T
                if s.mirror:
                    M = _reflection_prt(k1, k2, normal, n[i], coating, wl, wl_nm, Q[:, 0], Q[:, 1])
                else:
                    M = _refraction_prt(k1, k2, normal, n[i], n[i + 1], coating, wl, wl_nm,
                                        Q[:, 0], Q[:, 1])
            else:
                M = None
            if M is not None:
                P[ok] = M @ P[ok]
            emap = getattr(s, "energy_map", None)
            if emap is not None and not isinstance(s, CoordinateBreak):
                o, R = frames[i]
                Q = (bundle.points[i + 1][ok] - o) @ R
                P[ok] = np.sqrt(np.clip(emap(Q[:, 0], Q[:, 1]), 0.0, None))[:, None, None]*P[ok]
            if i in media:
                medium, R_medium = media[i], R
            elif s.changes_medium and not isinstance(s, CoordinateBreak):
                medium = s.material if isinstance(s.material, Material) else None
                R_medium = R
            planes.append(P.copy())
        propagate(len(self.surfaces) + 1)
        planes.append(P.copy())

        return PolarizedBundle(bundle, np.array(planes), R_img)

    def trace_pupil_polarization(self, field=None, px=0.0, py=0.0, clip=True, coatings=None,
                                 media=None):
        """`trace_polarization()` of the rays through the pupil points (px, py).

        Parameters
        ----------
        field : number or pair, optional
            See `rays()`.
        px, py : numbers or arrays, optional
            Normalized entrance pupil coordinates.
        clip : bool, optional
            Vignette rays outside the semi diameters.
        coatings, media : dicts, optional
            See `trace_polarization()`.

        Returns
        -------
        PolarizedBundle
        """

        return self.trace_polarization(self.rays(field, px, py), clip, coatings, media)

    def _image_hits(self, bundle):
        """Image plane points and directions in the local image frame."""

        return self.to_image_frame(bundle.points[-1], bundle.directions[-1])
