"""Third-order predesign with thin lenses: starting points from the Seidel
sums of the whole system.

Before any real ray is traced, a lens designer writes the system as thin
lenses in air and solves the third-order (Seidel) and primary colour sums
for the free parameters: the powers and spacings fix the first order
properties, the Petzval sum and the colour; the bendings, which change
nothing at first order, fix spherical aberration, coma and astigmatism.
The thin lens model makes this algebra:

- The paraxial rays meet a thin lens at one height, so the bending of a
  lens (the Coddington shape factor X = (c1 + c2)/(c1 - c2)) changes none
  of the paraxial rays and none of the other lenses. Every Seidel sum of a
  lens is a quadratic in its own shape factor; the sums of the system are
  sums of such quadratics.
- The Petzval sum (phi/n of each lens) and the primary axial and lateral
  colour (y**2 phi/V and y ybar phi/V) do not depend on the bending at all.

`ThinLenses` holds such a layout (powers, spaces, stop, glasses, shapes,
object and aperture) with its paraxial rays (`ThinLenses.paraxial()`), its
Seidel and colour sums lens by lens (`ThinLenses.seidel()`, in the
convention of `raytrace.System.seidel()` and
`raytrace.System.chromatic_seidel()`: the zero thickness system of
`ThinLenses.system(thickness=0)` has exactly these sums) and builds real
systems: `ThinLenses.system()` with lenses of finite thickness whose
principal planes sit where the thin lenses were, so that the first order
properties are kept. `ThinLenses.from_diagram()` takes the layout of a
Delano diagram (`pyoptics.delano`), `ThinLenses.from_system()` the thin
lens equivalent of a system of singlets.

`solve()` varies the shapes, and optionally powers, spaces and model glasses
(n_d, V_d), for targets of the third-order sums, the colour, the focal
length, the Petzval sum and the track, by least squares from many starts
(cheap: no ray is traced), and returns the distinct solutions. Bending all
lenses together is what a system of lenses that correct each other needs;
bending each lens for its own least spherical aberration
(`least_spherical_shape()`, the classical rule for a lens that corrects
alone) is not. The singlet formulas of Welford (`singlet_seidel()`, stop at
the lens) show the structure: S_I is a parabola in X, S_II a straight line,
S_III = H**2 phi and S_IV = H**2 phi/n do not depend on X.

The system is in air (index 1 between the lenses); lengths are in the unit
of the wavelength (mm by default). Notebook 417 (thin-lens predesign).

References
----------
W. T. Welford, "Aberrations of Optical Systems", Adam Hilger (1986)
(thin lenses, the stop shift equations).

R. Kingslake and R. B. Johnson, "Lens Design Fundamentals", 2nd ed.,
Academic Press (2010).

J. Sasian, "Introduction to Aberrations in Optical Imaging Systems",
Cambridge University Press (2013) (structural aberration
coefficients).

R. V. Shack, "Analytic system design with pencil and ruler", Proc. SPIE 39,
127 (1973).
"""

from collections import namedtuple
import copy

import numpy as np
from scipy.optimize import least_squares

from . import raytrace
from .materials import LAMBDA_F, LAMBDA_C
from .utils import keyword_options


__all__ = ["ThinLenses", "ThinParaxial", "ThinSeidel", "Solution", "solve", "singlet_seidel",
           "least_spherical_shape", "conjugate_factor", "thick_corrected", "TARGETS"]


ThinParaxial = namedtuple("ThinParaxial", ["y", "u_in", "u_out", "ybar", "ubar_in", "ubar_out",
                                           "lagrange", "efl", "image_distance", "image_height",
                                           "petzval_sum", "track"])
ThinParaxial.__doc__ = """Paraxial marginal (y, u) and chief (ybar, ubar)
rays at the thin lenses, slopes in front of (in) and behind (out) each
lens; the Lagrange invariant H = u_c y_m - u_m y_c (as `raytrace`), the
focal length (inf for an afocal system), the distance from the last lens
to the paraxial image, the paraxial image height, the Petzval sum
sum(phi/n) and the track from the first lens to the image."""

ThinSeidel = namedtuple("ThinSeidel", ["S", "C", "total", "chromatic"])
ThinSeidel.__doc__ = """Seidel sums S_I ... S_V of the lenses, shape (L, 5),
and primary axial and lateral colour C_L, C_T, shape (L, 2), with their
sums over the lenses (`total`, `chromatic`); conventions of
`raytrace.System.seidel()` and `raytrace.System.chromatic_seidel()`."""

Solution = namedtuple("Solution", ["lenses", "merit", "residuals", "count"])
Solution.__doc__ = """A solution of `solve()`: the `ThinLenses`, its merit
(sum of squared residuals, regularization included), the residuals of the
targets by name and how many starts ended in it."""


def _surface_medium(material):
    """Keyword arguments of `raytrace.Surface` for a medium: a number, a pair
    (n_d, V_d), a callable or a Material."""

    if np.isscalar(material):
        return {"n_after": float(material)}
    return {"material": material}


def _index(material, wavelength_nm):
    return raytrace.Surface(**_surface_medium(material)).index(wavelength_nm, 1.0)


class ThinLenses:
    """Thin lenses in air.

    Parameters
    ----------
    powers : sequence of numbers
        Powers 1/f of the L lenses.
    spaces : sequence of numbers
        The L - 1 distances between consecutive lenses.
    materials : number, pair, callable or list of these
        Glass of each lens (or one for all): an index, a model glass
        (n_d, V_d) or a function n(wavelength_nm), as for `raytrace.Surface`.
        A plain index has no dispersion (V = inf).
    wavelength : number
        Design wavelength in the length unit.
    stop : int or (int, number), optional
        Aperture stop: k (at lens k) or (k, d), a distance d behind lens k
        (k = -1: d in front of the first lens). Default 0 (at the first lens).
    object_distance : number, optional
        Distance of the object in front of the first lens, np.inf (default)
        for an object at infinity.
    field : number, optional
        Field angle in radians (object at infinity) or object height.
    aperture : number, optional
        Entrance pupil radius (object at infinity) or object space marginal
        ray slope u (finite object), default 1.
    shapes : number or sequence, optional
        Shape factors X = (c1 + c2)/(c1 - c2) (see
        `delano.thick_lens_curvatures()`), default 0 (equiconvex).
    units : str, optional
        Length unit.
    band : (number, number), optional
        Wavelengths in nm of the colour band (default F and C), for the
        Abbe numbers and the primary colour.
    labels : sequence of str, optional
    """

    @keyword_options
    def __init__(self, powers, spaces, materials, wavelength, stop=0, *, object_distance=np.inf,
                 field=0.0, aperture=1.0, shapes=0.0, units="mm", band=(LAMBDA_F, LAMBDA_C),
                 labels=None):
        self.powers = np.array(powers, dtype=float)
        L = len(self.powers)
        if L == 0:
            raise ValueError("Needs at least one lens.")
        self.spaces = np.array(spaces, dtype=float).reshape(-1)
        if len(self.spaces) != L - 1:
            raise ValueError("Needs L - 1 = {} spaces.".format(L - 1))
        self.materials = list(materials) if isinstance(materials, list) else [materials]*L
        if len(self.materials) != L:
            raise ValueError("One material per lens or one for all.")
        self.wavelength = float(wavelength)
        self.stop = (int(stop), 0.0) if np.isscalar(stop) else (int(stop[0]), float(stop[1]))
        self.object_distance = float(object_distance)
        self.field = float(field)
        self.aperture = float(aperture)
        self.shapes = np.broadcast_to(np.asarray(shapes, dtype=float), (L,)).copy()
        self.units = units
        self.band = tuple(float(b) for b in band)
        self.labels = (list(labels) if labels is not None
                       else ["L{}".format(k + 1) for k in range(L)])

    def __len__(self):
        return len(self.powers)

    def __repr__(self):
        return "ThinLenses({} lenses, efl {:.6g})".format(len(self), self.paraxial().efl)

    def copy(self, **changes):
        """Copy, with attributes changed (e.g. ``copy(shapes=X)``)."""

        new = copy.copy(self)
        for a in ("powers", "spaces", "shapes"):
            setattr(new, a, getattr(self, a).copy())
        new.materials = list(self.materials)
        new.__dict__.pop("_glass_cache", None)
        for k, v in changes.items():
            if not hasattr(self, k):
                raise AttributeError(k)
            if k in ("powers", "spaces", "shapes"):
                v = np.broadcast_to(np.asarray(v, dtype=float), getattr(self, k).shape).copy()
            setattr(new, k, v)
        return new

    @property
    def infinite_object(self):
        """True if the object lies at infinity."""

        return np.isinf(self.object_distance)

    # glass data:
    @property
    def wavelength_nm(self):
        """Design wavelength in nm."""

        return self.wavelength*raytrace.NM_PER_UNIT[self.units]

    def _glass_data(self):
        """Indices at the wavelength and Abbe numbers, cached per materials."""

        key = (tuple(id(m) if callable(m) else m for m in self.materials), self.wavelength_nm,
               self.band)
        cache = getattr(self, "_glass_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        n = np.array([_index(m, self.wavelength_nm) for m in self.materials])
        dn = np.array([_index(m, self.band[0]) - _index(m, self.band[1]) for m in self.materials])
        V = np.full_like(n, np.inf)
        V[dn != 0] = (n[dn != 0] - 1)/dn[dn != 0]
        self._glass_cache = (key, (n, V))
        return n, V

    def indices(self):
        """Index of every lens at the design wavelength."""

        return self._glass_data()[0].copy()

    def abbe_numbers(self):
        """Abbe numbers (n - 1)/(n_blue - n_red) over the band (inf without
        dispersion)."""

        return self._glass_data()[1].copy()

    # first order:
    def _trace(self, y, u):
        """Heights at the lenses and slopes in front of and behind them."""

        L = len(self)
        ys, u_in, u_out = np.zeros(L), np.zeros(L), np.zeros(L)
        for k in range(L):
            if k > 0:
                y = y + u*self.spaces[k - 1]
            ys[k], u_in[k] = y, u
            u = u - y*self.powers[k]
            u_out[k] = u
        return ys, u_in, u_out

    def _stop_height(self, y0, u0):
        k, d = self.stop
        ys, _, u_out = self._trace(y0, u0)
        if k < 0:
            return y0 - u0*d
        return ys[k] + u_out[k]*d

    def paraxial(self):
        """Paraxial marginal and chief rays at the lenses, see `ThinParaxial`."""

        s = self.object_distance
        # marginal ray, at the first lens:
        if self.infinite_object:
            ym, um = self.aperture, 0.0
        else:
            ym, um = s*self.aperture, self.aperture
        # chief ray: through the centre of the stop; y_stop is linear in the
        # start height (or slope):
        if self.infinite_object:
            uc = np.tan(self.field)
            a, b = self._stop_height(1.0, 0.0), self._stop_height(0.0, uc)
            yc = -b/a
        else:
            # from the object point at height field, slope v: y0 = field + v s
            a = self._stop_height(s, 1.0)
            b = self._stop_height(self.field, 0.0)
            uc = -b/a
            yc = self.field + uc*s
        y, u_in, u_out = self._trace(ym, um)
        yb, ub_in, ub_out = self._trace(yc, uc)
        H = uc*ym - um*yc
        image_distance = -y[-1]/u_out[-1] if u_out[-1] != 0 else np.inf
        image_height = yb[-1] + ub_out[-1]*image_distance
        # focal length from a ray parallel to the axis:
        _, _, uo1 = self._trace(1.0, 0.0)
        efl = -1.0/uo1[-1] if uo1[-1] != 0 else np.inf
        petzval = np.sum(self.powers/self.indices())
        track = np.sum(self.spaces) + image_distance

        return ThinParaxial(y, u_in, u_out, yb, ub_in, ub_out, H, efl, image_distance, image_height,
                            petzval, track)

    # third order:
    def curvatures(self):
        """Curvatures (c1, c2) of the thin lenses, shape (L, 2)."""

        n = self.indices()
        d = self.powers/(n - 1)
        return np.column_stack([d*(self.shapes + 1)/2, d*(self.shapes - 1)/2])

    def seidel(self):
        """Seidel sums and primary colour of every lens, see `ThinSeidel`.

        The sums of the two surfaces of each lens at zero thickness, with
        the surface formulas of `raytrace.System.seidel()` (A = n(u + y c),
        Abar = n(ubar + ybar c), S_I = -A**2 y Delta(u/n), ...).
        """

        p = self.paraxial()
        n = self.indices()
        V = self.abbe_numbers()
        c = self.curvatures()
        y, yb, H = p.y, p.ybar, p.lagrange
        S = np.zeros((len(self), 5))
        u, ub = p.u_in, p.ubar_in
        for j, (n1, n2) in enumerate([(np.ones_like(n), n), (n, np.ones_like(n))]):
            cj = c[:, j]
            A = n1*(u + y*cj)
            Ab = n1*(ub + yb*cj)
            u2 = (n1*u - y*cj*(n2 - n1))/n2
            ub2 = (n1*ub - yb*cj*(n2 - n1))/n2
            d_u = u2/n2 - u/n1
            d_1n = 1/n2 - 1/n1
            d_1n2 = 1/n2**2 - 1/n1**2
            S[:, 0] += -A**2*y*d_u
            S[:, 1] += -A*Ab*y*d_u
            S[:, 2] += -Ab**2*y*d_u
            S[:, 3] += -H**2*cj*d_1n
            S[:, 4] += -Ab**3*y*d_1n2 + cj*d_1n*Ab*yb*(2*y*Ab - yb*A)
            u, ub = u2, ub2
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_V = np.where(np.isfinite(V), 1/V, 0.0)
        C = np.column_stack([y**2*self.powers*inv_V, y*yb*self.powers*inv_V])

        return ThinSeidel(S, C, S.sum(axis=0), C.sum(axis=0))

    def seidel_quadratics(self):
        """The Seidel and colour sums of every lens as quadratics in its own
        shape factor, S = a X**2 + b X + c.

        The paraxial rays do not depend on the bendings, so each sum of a
        lens depends only on its own shape factor, as a parabola (S_I, and
        with the stop away from the lens S_III and S_V) or a straight line
        (S_II at the stop); S_IV and the colour do not depend on it.

        Returns
        -------
        (L, 7, 3) array
            a, b, c of S_I ... S_V, C_L, C_T of every lens.
        """

        f = []
        for X in (-1.0, 0.0, 1.0):
            sd = self.copy(shapes=X).seidel()
            f.append(np.column_stack([sd.S, sd.C]))
        fm, f0, fp = f
        return np.stack([(fp + fm)/2 - f0, (fp - fm)/2, f0], axis=-1)

    def values(self):
        """All quantities that `solve()` can target, by name (see `TARGETS`)."""

        p = self.paraxial()
        sd = self.seidel()
        out = dict(zip(("SI", "SII", "SIII", "SIV", "SV"), sd.total))
        out.update(CL=sd.chromatic[0], CT=sd.chromatic[1], efl=p.efl, petzval=p.petzval_sum,
                   track=p.track, image_distance=p.image_distance,
                   power=1/p.efl if np.isfinite(p.efl) else 0.0)
        if not self.infinite_object:
            out["magnification"] = p.image_height/self.field if self.field != 0 else np.nan
        return out

    def scaled(self, factor):
        """The layout with all lengths scaled by factor at the same aperture
        (F-number or NA), field angle or object height, and shapes: spaces
        and object distance times factor, powers divided by it (the Seidel
        sums scale with the factor)."""

        new = self.copy(spaces=self.spaces*factor, powers=self.powers/factor)
        if self.infinite_object:
            new.aperture = self.aperture*factor
        else:
            new.object_distance = self.object_distance*factor
        return new

    def for_length(self, thickness, length):
        """The layout scaled (`scaled()`) such that `system(thickness)` has
        the given length from the object to the image (finite object) or from
        the first vertex to the image (object at infinity)."""

        t = np.broadcast_to(np.asarray(thickness, dtype=float), (len(self),))
        ln = self
        for _ in range(50):
            sys = ln.system(t)
            thick = (np.sum([x.thickness for x in sys.surfaces])
                     + (0.0 if ln.infinite_object else sys.object_distance))
            p = ln.paraxial()
            thin = np.sum(ln.spaces) + p.image_distance + (0.0 if ln.infinite_object
                                                           else ln.object_distance)
            hiatus = thick - thin
            factor = (length - hiatus)/thin
            if abs(factor - 1) < 1e-13:
                break
            ln = ln.scaled(factor)
        return ln

    # real systems:
    def system(self, thickness=None, image_distance=None, margin=None, ray_aiming=True):
        """`raytrace.System` of thick singlets with the first order
        properties of the thin lenses.

        Each lens gets the given centre thickness, its power and shape factor
        (`delano.thick_lens_curvatures()`), and is placed so that its front
        principal plane is where the thin lens is reached from the front and
        its rear principal plane where the thin lens is left: the paraxial
        rays outside the glass, the stop, the pupils and the image stay those
        of the thin lenses (the track grows by the hiatus of the lenses).
        With thickness 0 the system is the thin lens system itself (two
        surfaces of zero thickness per lens), with exactly the sums of
        `seidel()`.

        Parameters
        ----------
        thickness : number or sequence, optional
            Centre thicknesses (default 0).
        image_distance : number, optional
            Distance from the last vertex to the image plane (default: the
            paraxial image).
        margin : number, optional
            Semi diameters ``margin*(|y| + |ybar|)`` of the paraxial rays;
            None (default): only the stop limits the aperture.
        ray_aiming : bool, optional

        Returns
        -------
        raytrace.System
        """

        from .delano import thick_lens_curvatures, principal_planes, _set_apertures

        L = len(self)
        t = np.broadcast_to(np.asarray(0.0 if thickness is None else thickness, dtype=float),
                            (L,))
        n = self.indices()
        curv, front, rear = [], np.zeros(L), np.zeros(L)
        for k in range(L):
            if t[k] == 0 or self.powers[k] == 0:
                c1, c2 = self.curvatures()[k]
                if self.powers[k] == 0 and t[k] != 0:
                    c1 = c2 = 0.0
            else:
                c1, c2 = thick_lens_curvatures(self.powers[k], n[k], t[k], self.shapes[k])
                _, front[k], rear[k] = principal_planes(c1, c2, n[k], t[k])
            curv.append((c1, c2))
        # air between the rear vertex of lens k - 1 and the front vertex of lens k:
        air = self.spaces + rear[:-1] - front[1:]
        k_stop, d_stop = self.stop
        surfaces, stop_index = [], None

        def radius(c):
            return 1/c if c != 0 else np.inf

        if k_stop < 0:
            surfaces.append(raytrace.Surface(np.inf, d_stop - front[0], semi_diameter=1.0,
                                             label="stop"))
            stop_index = 0
        for k in range(L):
            lens = [raytrace.Surface(radius(curv[k][0]), t[k], label=self.labels[k] + "a",
                                     **_surface_medium(self.materials[k])),
                    raytrace.Surface(radius(curv[k][1]), 0.0, n_after=1.0,
                                     label=self.labels[k] + "b")]
            after = air[k] if k < L - 1 else 0.0
            if k == k_stop and d_stop == 0.0:
                stop_index = len(surfaces)
                lens[0].semi_diameter = 1.0
            surfaces += lens
            if k == k_stop and d_stop != 0.0:
                d = d_stop + rear[k]
                surfaces[-1].thickness = d
                stop_index = len(surfaces)
                surfaces.append(raytrace.Surface(np.inf, after - d, semi_diameter=1.0,
                                                 label="stop"))
            else:
                surfaces[-1].thickness = after
        kw = dict(units=self.units, ray_aiming=ray_aiming)
        if self.infinite_object:
            sys = raytrace.System(surfaces, stop_index, self.wavelength, field_angle=self.field,
                                  entrance_pupil_radius=self.aperture, **kw)
        else:
            # object to the first surface (the front vertex, or the stop in front):
            od = self.object_distance - (front[0] if k_stop >= 0 else d_stop)
            sys = raytrace.System(surfaces, stop_index, self.wavelength, object_distance=od,
                                  object_height=self.field, **kw)
        if image_distance is None:
            sys.surfaces[-1].thickness = sys.paraxial().image_distance
        else:
            sys.surfaces[-1].thickness = float(image_distance)
        if not self.infinite_object:
            _set_apertures(sys, self.aperture, margin)
        elif margin is not None:
            pp = sys.paraxial()
            for i, s in enumerate(sys.surfaces):
                if i != sys.stop_index:
                    s.semi_diameter = margin*(abs(pp.marginal[i, 0]) + abs(pp.chief[i, 0]))
        return sys

    @classmethod
    def from_diagram(cls, diagram, materials, wavelength, stop=None, shapes=0.0, units="mm",
                     band=(LAMBDA_F, LAMBDA_C)):
        """Thin lenses of a Delano diagram (object first, image last, inner
        points the lenses, spaces in air).

        Parameters
        ----------
        diagram : delano.DelanoDiagram
        materials, wavelength, shapes, units, band
            As for `ThinLenses`.
        stop : int, optional
            Which crossing of the y axis is the stop (default: the first).

        Returns
        -------
        ThinLenses
        """

        K = len(diagram)
        if diagram.y[0] != 0 or diagram.y[-1] != 0:
            raise ValueError("The first and the last point must be object and image (y = 0).")
        if np.any(diagram.n != 1.0):
            raise ValueError("Thin lenses in air only (all spaces of index 1).")
        yb = diagram.ybar
        crossings = [k for k in range(1, K - 2) if yb[k] == 0 or yb[k]*yb[k + 1] < 0]
        crossings += [K - 2] if yb[K - 2] == 0 else []
        if not crossings:
            raise ValueError("The polygon does not cross the y axis between the lenses: no stop.")
        k = crossings[0 if stop is None else stop]
        if yb[k] == 0:
            st = (k - 1, 0.0)
        else:
            st = (k - 1, yb[k]/(yb[k] - yb[k + 1])*diagram.thickness[k])
        t = diagram.thickness
        u0 = diagram.slopes[0, 1]
        return cls(diagram.power, t[1:-1], materials, wavelength, stop=st, object_distance=t[0],
                   field=diagram.ybar[0], aperture=u0, shapes=shapes, units=units, band=band,
                   labels=diagram.labels[1:-1])

    @classmethod
    def from_system(cls, system, band=(LAMBDA_F, LAMBDA_C)):
        """Thin lens equivalent of a system of singlets in air: each element
        becomes a thin lens of its power at its principal planes, with the
        shape factor of its curvatures; the stop and the aperture are kept.

        Parameters
        ----------
        system : raytrace.System
            Singlets (two surfaces with glass between them) in air, and plane
            dummy surfaces (e.g. the stop) in air.
        band : (number, number), optional

        Returns
        -------
        ThinLenses
        """

        from .delano import principal_planes

        S = system.surfaces
        elements = system.elements()
        z = system.vertex_z
        powers, mats, shapes, front, rear, labels = [], [], [], [], [], []
        for a, b in elements:
            if b != a + 1:
                raise ValueError("Singlets only (element {}-{}).".format(a, b))
            s1, s2 = S[a], S[b]
            n = system.n[a + 1]
            c1, c2 = s1.c, s2.c
            phi, delta, delta_p = principal_planes(c1, c2, n, s1.thickness)
            powers.append(phi)
            shapes.append((c1 + c2)/(c1 - c2) if c1 != c2 else np.inf)
            mats.append(s1.material if s1.material is not None else s1.n_after)
            front.append(z[a] + delta)
            rear.append(z[b] + delta_p)
            labels.append(s1.label.rstrip("a") if s1.label else "L{}".format(len(labels) + 1))
        front, rear = np.array(front), np.array(rear)
        # thin positions: lens k at front[k] seen from the front, at rear[k]
        # from the back; spaces between rear of k and front of k + 1:
        spaces = front[1:] - rear[:-1]
        # the stop:
        i_stop = system.stop_index
        zs = z[i_stop]
        k_stop = None
        for k, (a, b) in enumerate(elements):
            if a <= i_stop <= b:
                k_stop, d = k, 0.0
        if k_stop is None:
            before = [k for k, (a, b) in enumerate(elements) if b < i_stop]
            if before:
                k_stop, d = before[-1], zs - rear[before[-1]]
            else:
                k_stop, d = -1, front[0] - zs
        if system.infinite_object:
            p = system.paraxial()
            # entrance pupil radius: the stop is reached by the same ray in the
            # thin model, so take that of the system
            aperture = p.ep_radius
            field = raytrace._field_xy(system.max_field)[1]
            od = np.inf
        else:
            (y0, u0), _ = system._paraxial_rays(0.0)
            aperture = u0
            field = raytrace._field_xy(system.max_field)[1]
            od = system.object_distance + front[0]
        return cls(powers, spaces, mats, system.wavelength, stop=(k_stop, d), object_distance=od,
                   field=field, aperture=aperture, shapes=shapes, units=system.units, band=band,
                   labels=labels)


# singlet formulas:
def conjugate_factor(u_in, u_out):
    """Conjugate factor Y = (u + u')/(u - u') of a thin lens from the
    paraxial marginal ray slopes in front of and behind it (Y = -1 for an
    object at infinity, +1 for an image at infinity, 0 at unit
    magnification)."""

    return (u_in + u_out)/(u_in - u_out)


def singlet_seidel(power, n, shape, conjugate, y=1.0, H=1.0):
    """Seidel sums of a thin lens in air with the stop at the lens
    (Welford).

    ::

        S_I = y**4 phi**3/4 [(n/(n - 1))**2 + (n + 2)/(n (n - 1)**2)
                             (X + 2 (n**2 - 1)/(n + 2) Y)**2 - n/(n + 2) Y**2]
        S_II = y**2 phi**2 H/2 [(n + 1)/(n (n - 1)) X + (2 n + 1)/n Y]
        S_III = H**2 phi,  S_IV = H**2 phi/n,  S_V = 0

    with the shape factor X and the conjugate factor Y
    (`conjugate_factor()`). Signs as `raytrace.System.seidel()` (positive
    S_I: undercorrected) with the Lagrange invariant H = u_chief y -
    u y_chief of `raytrace` (S_II changes sign with the sign convention of
    H).

    Parameters
    ----------
    power, n, shape, conjugate : numbers or arrays
    y : number, optional
        Height of the marginal ray at the lens.
    H : number, optional
        Lagrange invariant.

    Returns
    -------
    (5,) tuple of numbers or arrays
    """

    phi, X, Y = power, np.asarray(shape, dtype=float), np.asarray(conjugate, dtype=float)
    S1 = y**4*phi**3/4*((n/(n - 1))**2 + (n + 2)/(n*(n - 1)**2)*(X + 2*(n**2 - 1)/(n + 2)*Y)**2
                        - n/(n + 2)*Y**2)
    S2 = y**2*phi**2*H/2*((n + 1)/(n*(n - 1))*X + (2*n + 1)/n*Y)
    S3 = H**2*phi + 0*X
    S4 = H**2*phi/n + 0*X
    return S1, S2, S3, S4, 0*X


def least_spherical_shape(n, conjugate):
    """Shape factor of the least spherical aberration of a thin lens,
    X = -2 (n**2 - 1) Y/(n + 2) (e.g. X = 0.71 for n = 1.5 and an object at
    infinity, Y = -1: nearly plano-convex, the curved side to the object).
    """

    return -2*(n**2 - 1)*np.asarray(conjugate, dtype=float)/(n + 2)


# solving:
TARGETS = ("SI", "SII", "SIII", "SIV", "SV", "CL", "CT", "efl", "power", "petzval", "track",
           "image_distance", "magnification")


def _default_tolerance(name, lenses):
    lam = lenses.wavelength
    if name in ("SI", "SII", "SIII", "SIV", "SV", "CL", "CT"):
        return lam
    p = lenses.paraxial()
    f = abs(p.efl) if np.isfinite(p.efl) else max(np.sum(np.abs(lenses.spaces)), 1.0)
    if name in ("efl", "track", "image_distance"):
        return 1e-4*f
    if name in ("power", "petzval"):
        return 1e-4/f
    return 1e-5


@keyword_options
def solve(lenses, targets, vary="shapes", bounds=None, starts=20, *, rng=None, regularization=1.0,
          shape_range=(-3.0, 3.0), glass_map=None, max_nfev=2000, xtol=1e-3):
    """Solve a thin lens layout for third-order, colour and first order
    targets, from many starts; returns the distinct solutions.

    Least squares of the residuals ``(value - target)/tolerance`` of the
    targets plus ``regularization*X`` for every shape factor (so that of
    several bendings with the same sums the mildest wins and an
    underdetermined problem has a solution). Starts: the shapes uniform in
    `shape_range` (the first start is the given layout); powers, spaces and
    glasses start where they are.

    Parameters
    ----------
    lenses : ThinLenses
        Start (its powers, spaces, glasses, stop, object and aperture).
    targets : dict
        name -> value or (value, tolerance); names from `TARGETS`: the
        Seidel sums "SI" ... "SV", the colour "CL", "CT" (sums of
        `ThinLenses.seidel()`), "efl", "power", "petzval", "track" (first
        lens to image), "image_distance", "magnification" (finite object).
        Default tolerances: the wavelength for the sums, 1e-4 of the focal
        length (or its inverse) for the first order quantities.
    vary : str or sequence of str, optional
        What varies: "shapes" (always), "powers", "spaces", "glasses"
        (model glasses (n_d, V_d) in place of the materials; the design
        wavelength should be the d line and the band F, C). A name may be
        followed by indices, e.g. ``("shapes", ("powers", [0, 2]))``.
    bounds : dict, optional
        name -> (lower, upper) per kind (arrays or numbers): defaults shapes
        (-6, 6), powers unbounded (but a start never changes sign of a
        power: the bounds are 0 on the other side), spaces (0, inf),
        glasses n_d in (1.45, 2.0) and V_d in (18, 95).
    starts : int, optional
        Number of starts.
    rng : int or numpy Generator, optional
    regularization : number, optional
        Weight of the shape factors: a shape factor of 1 costs as much as a
        residual of 1 (default 1: one wavelength of a Seidel sum).
    shape_range : (number, number), optional
    glass_map : (M, 2) array, optional
        Outline of the glass map (n_d, V_d) as `lens_optimization.GLASS_MAP`
        (the default with "glasses"): model glasses outside are penalized.
    max_nfev : int, optional
        Per start.
    xtol : number, optional
        Two end points are the same solution if no variable differs by more
        than xtol (shapes; relative for the others) and the merits agree to
        1 %.

    Returns
    -------
    list of Solution
        Distinct solutions, best (lowest merit) first.
    """

    from .lens_optimization import glass_map_distance, GLASS_MAP

    rng = np.random.default_rng(rng)
    L = len(lenses)
    items = [vary] if isinstance(vary, str) else list(vary)
    kinds = {}
    for it in items:
        if isinstance(it, str):
            kinds[it] = np.arange(L if it != "spaces" else L - 1)
        else:
            kinds[it[0]] = np.atleast_1d(np.asarray(it[1], dtype=int))
    kinds.setdefault("shapes", np.arange(L))
    unknown = set(kinds) - {"shapes", "powers", "spaces", "glasses"}
    if unknown:
        raise ValueError("Cannot vary {}.".format(sorted(unknown)))
    tg = {}
    for name, v in targets.items():
        if name not in TARGETS:
            raise ValueError("Unknown target {!r}; one of {}.".format(name, TARGETS))
        value, tol = (v if isinstance(v, (tuple, list)) else (v, None))
        tg[name] = (float(value),
                    float(tol) if tol is not None else _default_tolerance(name, lenses))
    if "glasses" in kinds:
        glass_map = GLASS_MAP if glass_map is None else glass_map
        mats = []
        for k, m in enumerate(lenses.materials):
            if k in kinds["glasses"] and not (isinstance(m, tuple) and len(m) == 2):
                n = _index(m, 587.5618)
                dn = _index(m, LAMBDA_F) - _index(m, LAMBDA_C)
                m = (n, (n - 1)/dn if dn != 0 else 90.0)
            mats.append(m)
        lenses = lenses.copy(materials=mats)

    # variable vector:
    bnd = {"shapes": (-6.0, 6.0), "spaces": (0.0, np.inf), "n_d": (1.45, 2.0), "V_d": (18.0, 95.0)}
    if bounds:
        for k, v in bounds.items():
            if k == "glasses":
                bnd["n_d"], bnd["V_d"] = v
            else:
                bnd[k] = v
    slots, lo, hi = [], [], []

    def add(kind, idx, lower, upper):
        lower = np.broadcast_to(np.asarray(lower, dtype=float), (L,))
        upper = np.broadcast_to(np.asarray(upper, dtype=float), (L,))
        for i in idx:
            slots.append((kind, i))
            lo.append(lower[i])
            hi.append(upper[i])

    add("shapes", kinds["shapes"], *bnd["shapes"])
    if "powers" in kinds:
        if "powers" in bnd:
            pl, ph = bnd["powers"]
        else:
            pl = np.where(lenses.powers > 0, 0.0, -np.inf)
            ph = np.where(lenses.powers > 0, np.inf, 0.0)
        add("powers", kinds["powers"], pl, ph)
    if "spaces" in kinds:
        sl, sh = (np.broadcast_to(np.asarray(b, dtype=float), (L - 1,)) for b in bnd["spaces"])
        add("spaces", kinds["spaces"], np.append(sl, 0.0), np.append(sh, 0.0))
    if "glasses" in kinds:
        add("n_d", kinds["glasses"], *bnd["n_d"])
        add("V_d", kinds["glasses"], *bnd["V_d"])
    lo, hi = np.array(lo), np.array(hi)

    def get(ln):
        out = []
        for kind, i in slots:
            if kind in ("shapes", "powers", "spaces"):
                out.append(getattr(ln, kind)[i])
            else:
                out.append(ln.materials[i][0 if kind == "n_d" else 1])
        return np.array(out)

    def put(x):
        ln = lenses.copy()
        mats = list(ln.materials)
        for (kind, i), v in zip(slots, x):
            if kind in ("shapes", "powers", "spaces"):
                getattr(ln, kind)[i] = v
            else:
                n_d, V_d = mats[i]
                mats[i] = (v, V_d) if kind == "n_d" else (n_d, v)
        ln.materials = mats
        return ln

    shape_slots = np.array([k == "shapes" for k, _ in slots])
    names = list(tg)

    def residuals(x):
        ln = put(x)
        v = ln.values()
        r = [(v[nm] - tg[nm][0])/tg[nm][1] for nm in names]
        r += list(regularization*x[shape_slots])
        if "glasses" in kinds:
            for i in kinds["glasses"]:
                dist = glass_map_distance(*ln.materials[i], outline=glass_map)
                r.append(10.0*max(dist, 0.0))
        r = np.array(r, dtype=float)
        return np.where(np.isfinite(r), r, 1e12)

    jac = "2-point"
    if set(kinds) == {"shapes"}:
        # only bendings: the sums are quadratics in the shapes, the first
        # order quantities constants
        Q = lenses.seidel_quadratics()
        const = lenses.values()
        rows = {nm: i for i, nm in enumerate(("SI", "SII", "SIII", "SIV", "SV", "CL", "CT"))}
        idx = kinds["shapes"]
        fixed = np.ones(L, bool)
        fixed[idx] = False
        X_fixed = lenses.shapes

        def residuals(x):
            r = []
            for nm in names:
                if nm in rows:
                    q = Q[:, rows[nm]]
                    X = X_fixed.copy()
                    X[idx] = x
                    v = np.sum(q[:, 0]*X**2 + q[:, 1]*X + q[:, 2])
                else:
                    v = const[nm]
                r.append((v - tg[nm][0])/tg[nm][1])
            return np.concatenate([r, regularization*x])

        def jac(x):
            J = np.zeros((len(names) + len(x), len(x)))
            for k, nm in enumerate(names):
                if nm in rows:
                    q = Q[idx, rows[nm]]
                    J[k] = (2*q[:, 0]*x + q[:, 1])/tg[nm][1]
            J[len(names):] = regularization*np.eye(len(x))
            return J

    x0 = np.clip(get(lenses), lo, hi)
    runs = []
    for s in range(max(int(starts), 1)):
        x = x0.copy()
        if s > 0:
            x[shape_slots] = rng.uniform(*shape_range, size=shape_slots.sum())
        x = np.clip(x, lo, hi)
        try:
            res = least_squares(residuals, x, jac=jac, bounds=(lo, hi), x_scale="jac",
                                max_nfev=max_nfev,
                                xtol=1e-12, ftol=1e-12, gtol=1e-12)
        except ValueError:
            continue
        runs.append((2*res.cost, res.x))
    runs.sort(key=lambda r: r[0])
    scale = np.where(shape_slots, 1.0, np.maximum(np.abs(x0), 1e-12))
    out = []
    for merit, x in runs:
        for k, (m, xs, count) in enumerate(out):
            if (np.all(np.abs(x - xs)/scale <= xtol)
                    and abs(merit - m) <= 0.01*max(abs(m), 1e-12) + 1e-9):
                out[k] = (m, xs, count + 1)
                break
        else:
            out.append((merit, x, 1))
    sols = []
    for merit, x, count in out:
        ln = put(x)
        v = ln.values()
        sols.append(Solution(ln, merit, {nm: (v[nm] - tg[nm][0])/tg[nm][1] for nm in names}, count))
    return sols


_SEIDEL_NAMES = ("SI", "SII", "SIII", "SIV", "SV", "CL", "CT")


def _raytrace_sums(system, band_nm):
    """Seidel sums at the design wavelength, primary colour over the band
    (centred on its middle, as `chromatic_seidel()` takes it)."""

    sd = system.seidel().total
    nm = raytrace.NM_PER_UNIT[system.units]
    d = (band_nm[1] - band_nm[0])/nm
    if d != 0:
        ch = system.with_wavelength((band_nm[0] + band_nm[1])/2/nm).chromatic_seidel(d).total
    else:
        ch = np.zeros(2)
    return dict(zip(_SEIDEL_NAMES, np.concatenate([sd, ch])))


def thick_corrected(lenses, targets, thickness, length=None, iterations=6, rtol=1e-3,
                    relaxation=1.0, **kwargs):
    """Solve the thin lenses again so that the *thick* system meets the
    third-order targets.

    Thickening a lens keeps its first order properties but changes its
    Seidel sums: the rays meet the two surfaces at different heights. In
    every iteration the system with the given thicknesses is built
    (`ThinLenses.system()`, scaled to `length` if given), the difference
    of its sums from those of the thin lenses is subtracted from the targets
    of the sums, and the thin lenses are solved again from where they are
    (`solve()` with one start). A fixed point iteration: it converges when
    the thickness corrections change slowly with the bendings.

    Parameters
    ----------
    lenses : ThinLenses
        Start, e.g. a solution of `solve()`.
    targets : dict
        As for `solve()`; the targets of the Seidel and colour sums are met
        by the thick system.
    thickness : number or sequence
        Centre thicknesses.
    length : number, optional
        Length of the thick system (see `ThinLenses.for_length()`).
    iterations : int, optional
    rtol : number, optional
        Stop when no correction changes by more than rtol of its size (or
        of the wavelength).
    relaxation : number, optional
        Fraction of the change of the corrections applied in each iteration
        (1: all; less damps an iteration that overshoots and oscillates).
    **kwargs
        For `solve()` (vary, bounds, regularization, ...).

    Returns
    -------
    lenses : ThinLenses
        The thin lenses (scaled to the length).
    system : raytrace.System
        The thick system.
    history : list of dict
        The sums of the thick system (names of `TARGETS`) at each
        iteration, the first for the start.
    """

    kwargs = dict(kwargs)
    kwargs["starts"] = 1
    ln = lenses
    history = []
    delta_old = None
    for it in range(iterations + 1):
        if length is not None:
            ln = ln.for_length(thickness, length)
        sys = ln.system(thickness)
        thick = _raytrace_sums(sys, ln.band)
        thin = _raytrace_sums(ln.system(0.0), ln.band)
        history.append(thick)
        if it == iterations:
            break
        delta = {k: thick[k] - thin[k] for k in thick}
        if delta_old is not None:
            if all(abs(delta[k] - delta_old[k]) <= rtol*max(abs(delta[k]), ln.wavelength)
                   for k in delta):
                break
            delta = {k: delta_old[k] + relaxation*(delta[k] - delta_old[k]) for k in delta}
        delta_old = delta
        tg = {}
        for name, v in targets.items():
            value, tol = (v if isinstance(v, (tuple, list)) else (v, None))
            if name in delta:
                value = value - delta[name]
            tg[name] = (value, tol) if tol is not None else value
        ln = solve(ln, tg, **kwargs)[0].lenses
    return ln, sys, history
