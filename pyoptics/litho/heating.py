"""Lens heating of a scanner lens: absorbed laser power, the temperature
in each element, the drift of the Zernikes and placements across the slit
during a lot, and its correction with the scanner's manipulators.

The model follows the light through the ray traced lens (`pyoptics.raytrace`)
and stays physically transparent, with textbook parameters:

1. **Where the power goes.** `pupil_fill()` gives the light distribution in
   the pupil of the projection lens: the source points of the illumination
   (zero order) and, for a mask layout, its diffraction orders, weighted
   with their intensities. `LensHeating` traces these rays from points
   spread over the exposed slit and records, per element, where each ray
   crosses it and its path length L in the glass. A ray carrying the power
   fraction w deposits ``alpha*L*w*P`` (absorption coefficient alpha,
   power P passing the lens). Near a pupil the deposit has the shape of the
   pupil fill (a dipole heats two spots), near the mask and the wafer the
   shape of the slit.
2. **Heat flow.** Each element is a plate of its mean thickness t (radius
   R: its largest semi diameter) whose temperature is uniform through the
   thickness and held at the mount temperature at the rim; optionally its
   faces lose heat to the purge gas (heat transfer coefficient h). The
   temperature is expanded in the eigenmodes of the disk,
   ``J_m(j_mn r/R) {cos, sin}(m phi)``; each mode a_k relaxes to its
   steady state on its own time constant,

       da_k/dt = (g_k P(t) - a_k)/tau_k,
       tau_k = rho c_p/(k (j_mn/R)**2 + 2 h/t),

   so wide, smooth temperature profiles are slow (tens of minutes for a
   lens 200 mm across) and fine structure is fast.
3. **Optical path.** A ray crossing the element at the temperature T gains
   the optical path ``dS/dT*L*T`` (dS/dT = dn/dT + (n - 1)*CTE of the
   glass). Summed over the elements and fitted with Fringe Zernikes over the
   pupil, per slit position and scan position, every mode a_k becomes a
   column of an aberration vector in the format of `budget.SlitAberrations`
   (Zernike changes in waves, then the placement as an equivalent tilt,
   averaged over the scan, after the scanner's linear placement
   correction). The drift is linear in the mode amplitudes, so a lot of
   thousands of time steps is a matrix product.
4. **Correction.** `Manipulators` holds the Jacobians of the manipulators
   (`lens_optimization.Variable` compensators of a ray traced lens, as in
   `tolerancing`, plus idealized `ZernikeManipulator` actuators that add
   one Zernike uniformly across the slit) and adjusts them like the
   compensators of `tolerancing.ToleranceAnalysis`: damped least squares
   on the lithographic error vector `budget.LithoErrors`. `per_wafer()`
   holds the settings fixed during each wafer (feed forward from a model
   that predicts the drift, as scanners do), `continuous()` corrects every
   time step. `budget.wafer_errors()` turns the residual vectors into CD,
   placement and best focus changes.

The plate leaves out the change of the surface shapes by thermal expansion
(only the path term (n - 1)*CTE*L), axial heat flow and the radial variation
of the thickness. `LensHeating(fem=...)` replaces it, for chosen elements or
all, by `element_heating.HeatedElement`: 3D finite elements of the real lens
shape (scikit-fem), heated along the rays, with the thermal expansion of the
surfaces and the change of the index by the thermal stress.

Neglected in both: the attenuation of the beam along the lens (absorbed fractions
are small), coating absorption and the light that the aperture stop
removes (`pupil_fill()` keeps the orders inside the pupil and normalizes
them to the power P that passes the lens).

Notebook 825 (lens heating).

References
----------
A. Erdmann, "Optical and EUV Lithography: A Modeling Perspective", SPIE
Press (2021), section 6.4 (lens heating).

T. Nakashima, Y. Ohmura, T. Ogata, Y. Uehara, H. Nishinaga and T. Matsuyama,
"Thermal aberration control in projection lens", Proc. SPIE 6924, 69241V
(2008).

J. H. Burnett, S. G. Kaplan, E. L. Shirley, P. J. Tompkins and J. E. Webb,
"High-index materials for 193 nm immersion lithography", Proc. SPIE 5754,
611-621 (2005) (constants of calcium fluoride).

H. S. Carslaw and J. C. Jaeger, "Conduction of Heat in Solids", 2nd ed.,
Oxford (1959), chapter 7 (the cylinder, eigenfunction expansions).
"""

from collections import namedtuple

import numpy as np
from scipy.special import jn_zeros, jv

from ..bases import fringe_zernike
from .. import fft as _fft
from ..manipulators import FUSED_SILICA_STRESS_INDEX
from ..utils import keyword_options, trapezoid



Material = namedtuple("Material", ["conductivity", "density", "heat_capacity", "dsdt", "absorption",
                                   "cte", "youngs_modulus", "poisson_ratio", "stress_index"],
                      defaults=(None, None, None, None))
Material.__doc__ = """Thermal and optical constants of a lens material.

Attributes
----------
conductivity : W/(m K)
density : kg/m^3
heat_capacity : J/(kg K)
dsdt : 1/K, change of the optical path per length and kelvin,
    dn/dT + (n - 1)*CTE
absorption : 1/cm, bulk absorption coefficient at the laser wavelength
cte : 1/K, thermal expansion (this and the next two: for finite elements)
youngs_modulus : N/mm^2
poisson_ratio : number
stress_index : pair, mm^2/N, change of the index by a stress along and across
    the polarization (for finite elements; None: left out)
"""

#: Fused silica at 248 nm: dn/dT about 1.5e-5/K in the deep UV (twice the
#: visible value), CTE 0.5e-6/K, and a bulk absorption of 0.1 %/cm, typical of
#: excimer grade material under KrF irradiation (with coatings and
#: induced absorption, a few tenths of a per cent per centimetre).
FUSED_SILICA_KRF = Material(conductivity=1.38, density=2201.0, heat_capacity=740.0,
                            dsdt=1.5e-5 + 0.508*0.52e-6, absorption=1e-3, cte=0.52e-6,
                            youngs_modulus=73.0e3, poisson_ratio=0.17, stress_index=FUSED_SILICA_STRESS_INDEX)

#: Fused silica at 193.4 nm: dn/dT = 20.6e-6/K and k = 1.30 W/(m K) (Corning
#: HPFS 7980 ArF grade), n = 1.5602. The absorption is an assumption, 0.2 %/cm
#: (the internal transmission is specified above 99.5 %/cm with the scattering).
FUSED_SILICA_ARF = FUSED_SILICA_KRF._replace(conductivity=1.30, dsdt=20.6e-6 + 0.5602*0.52e-6, absorption=2e-3)

#: Calcium fluoride at 193.4 nm: the index falls with the temperature, dn/dT =
#: -2.9e-6/K (Burnett et al.), but the crystal expands 35 times as much as
#: fused silica, n = 1.5014, and conducts seven times better (Nikon data
#: sheet, 99.8 %/cm internal transmission; assumed absorption 0.1 %/cm).
#: Young's modulus is 146 GPa along <100> and 91 GPa along <111>: here the
#: value for <111> with the mean Poisson ratio, an isotropic stand-in. The
#: change of the index by stress depends on the crystal directions, too, and is
#: left out.
CALCIUM_FLUORIDE_ARF = Material(conductivity=9.7, density=3180.0, heat_capacity=893.0,
                                dsdt=-2.9e-6 + 0.5014*18.4e-6, absorption=1e-3, cte=18.4e-6,
                                youngs_modulus=91.0e3, poisson_ratio=0.28)


def pupil_fill(illumination, layout=None, NA=None, wavelength=None, t_clear=1.0, t_absorber=0.0,
               max_order=3, n=128):
    """Light distribution in the pupil of the projection lens.

    Without a layout, the source points (the zero order of an open
    reticle). With a layout, every source point carries the diffraction
    orders of a thin mask, shifted by ``(m*wavelength/(pitch_x*NA),
    n*wavelength/(pitch_y*NA))`` and weighted with their intensities. Orders
    outside the pupil are dropped and the weights normalized to 1.

    Parameters
    ----------
    illumination : Illumination
    layout : MaskLayout, optional
    NA, wavelength : numbers
        Needed with a layout (wavelength in the units of the layout).
    t_clear, t_absorber : complex, optional
        Thin mask transmissions.
    max_order : int, optional
        Largest order index per direction.
    n : int, optional
        Samples per period for the Fourier coefficients.

    Returns
    -------
    px, py, w : arrays
        Normalized pupil coordinates and power fractions.
    """

    sx, sy, ws = illumination.s_x, illumination.s_y, illumination.weights
    if layout is None:
        return sx.copy(), sy.copy(), ws/ws.sum()
    if NA is None or wavelength is None:
        raise ValueError("NA and wavelength are needed with a layout")
    periods = [layout.pitch_x, layout.pitch_y]
    u = [(np.arange(n) + 0.5)/n*(p if p is not None else 1.0) for p in periods]   # cell centres
    t = layout.transmission(u[0] - (periods[0] or 0)/2, u[1] - (periods[1] or 0)/2, t_clear,
                            t_absorber)
    c = _fft.fft2(t)/t.size  # (y, x)
    orders = [np.arange(-max_order, max_order + 1) if p is not None else np.array([0])
              for p in periods]
    px, py, w = [], [], []
    for my in orders[1]:
        for mx in orders[0]:
            I = abs(c[my % n, mx % n])**2
            if I < 1e-12:
                continue
            dx = mx*wavelength/(periods[0]*NA) if periods[0] is not None else 0.0
            dy = my*wavelength/(periods[1]*NA) if periods[1] is not None else 0.0
            px.append(sx + dx)
            py.append(sy + dy)
            w.append(ws*I)
    px, py, w = (np.concatenate(v) for v in (px, py, w))
    inside = np.hypot(px, py) <= 1.0
    if not np.any(inside):
        raise ValueError("No light inside the pupil")

    return px[inside], py[inside], w[inside]/w[inside].sum()


def _element_crossings(system, bundle, first, last, frames):
    """Lateral positions (local frame of the first surface) and path
    lengths in the glass of the rays of a bundle through an element."""

    P = bundle.points[first + 1:last + 2]         # entry ... exit points (system units)
    L = np.sum(np.linalg.norm(np.diff(P, axis=0), axis=-1), axis=0)
    o, R = frames[first]
    Q = (0.5*(P[0] + P[-1]) - o) @ R

    return Q[:, 0], Q[:, 1], L


def _element_segments(system, bundle, first, last, frames):
    """Rays inside a singlet: entry and exit points, and the change of the
    optical path per unit shift of the front and the back surface along the
    axis-side normal (Fermat: n cos(i) before minus after the surface), as
    vectors whose scalar product with the displacement is the path change."""

    if last != first + 1:
        raise ValueError("finite elements need elements of two surfaces")
    o, R = frames[first]
    points, shifts = [], []
    for i in (first, last):
        points.append((bundle.points[i + 1] - o) @ R)
        # Snell: n d - n' d' is along the normal, so only the normal part of a displacement counts
        shifts.append((system.n[i]*bundle.directions[i] - system.n[i + 1]*bundle.directions[i + 1]) @ R)

    return points, shifts


def _mean_thickness(system, first, last, radius):
    """Area averaged axial thickness of an element (system units) inside
    the smallest semi diameter of its surfaces."""

    sd = [system.surfaces[i].semi_diameter for i in range(first, last + 1)]
    r = np.linspace(0.0, min([v for v in sd if v] or [radius]), 64)
    t = sum(system.surfaces[i].thickness for i in range(first, last))
    t = t + system.surfaces[last].sag(r**2) - system.surfaces[first].sag(r**2)

    return float(np.maximum(trapezoid(t*r, r)/trapezoid(r, r), 1e-3*radius))


class DiskModes:
    """Dirichlet eigenmodes of a disk of radius R:
    J_m(j_mn r/R) cos(m phi) and, for m > 0, J_m(j_mn r/R) sin(m phi),
    with j_mn the n-th zero of J_m (eigenvalue of -laplace: (j_mn/R)**2).

    Parameters
    ----------
    radius : number
    m_max, n_max : int
        Largest azimuthal order and number of radial orders.

    Calling it with points (x, y) gives the mode values, shape
    (n_points, n_modes).
    """

    def __init__(self, radius, m_max, n_max):
        self.radius = radius
        m, n, kind, zeros = [], [], [], []
        for mm in range(m_max + 1):
            z = jn_zeros(mm, n_max)
            for kk in (0, 1) if mm > 0 else (0,):
                m += [mm]*n_max
                n += list(range(1, n_max + 1))
                kind += [kk]*n_max
                zeros += list(z)
        self.m, self.n, self.kind = np.array(m), np.array(n), np.array(kind)
        self.zeros = np.array(zeros)
        # norms: integral of the mode squared over the disk
        self.norm = (np.pi*radius**2/2*jv(self.m + 1, self.zeros)**2*np.where(self.m == 0, 2.0, 1.0))

    def __len__(self):
        return len(self.m)

    def __call__(self, x, y):
        """Mode values at points, shape (n_points, n_modes)."""

        r = np.minimum(np.hypot(x, y), self.radius)[:, None]
        phi = np.arctan2(y, x)[:, None]
        ang = np.where(self.kind == 0, np.cos(self.m*phi), np.sin(self.m*phi))

        return jv(self.m, self.zeros*r/self.radius)*ang


def disk_response(modes, x, y, q, thickness, material, h=0.0, system_unit=1e-3):
    """Time constants and steady state amplitudes of the temperature modes
    of a plate heated at points.

    The plate (thickness t, temperature uniform through it, held at zero
    at the rim, faces cooled with h) obeys
    ``rho c_p t dT/dt = k t laplace(T) - 2 h T + sum_i q_i P delta(r - r_i)``;
    with ``T = sum_k a_k phi_k`` each mode follows
    ``da_k/dt = (g_k P - a_k)/tau_k``.

    Parameters
    ----------
    modes : DiskModes
    x, y : arrays
        Points where the power is absorbed (system units).
    q : array
        Absorbed power at each point per watt of P.
    thickness : number
        Plate thickness (system units).
    material : Material
    h : number, optional
        Heat transfer coefficient of each face, W/(m^2 K).
    system_unit : number, optional
        Metres per system unit.

    Returns
    -------
    tau : array (n_modes,), s
    g : array (n_modes,), K per W
    """

    s = modes(x, y).T @ q/(modes.norm*system_unit**2)     # W/m^2 per mode and watt
    lam = (modes.zeros/(modes.radius*system_unit))**2
    t = thickness*system_unit
    loss = material.conductivity*lam + 2*h/t             # W/(m^3 K)

    return material.density*material.heat_capacity/loss, s/(t*loss)


Drift = namedtuple("Drift", ["times", "power", "states", "vectors", "zernikes", "placement",
                             "magnification"])
Drift.__doc__ = """Lens heating drift at sample times.

Attributes
----------
times : array (n_t,), s
power : array (n_t,), W, the power at the sample times
states : array (n_t, n_modes), mode amplitudes (K)
vectors : array (n_t, m), aberration vectors in the format of
    `budget.SlitAberrations` (changes against the cold lens)
zernikes : array (n_t, n_x, n_terms), the scan averaged Zernike changes
    (waves, terms of the SlitAberrations)
placement : array (n_t, n_y, n_x, 2), the placement changes before the
    scanner's linear correction (length unit of the simulation)
magnification : array (n_t,), the magnification change along x in ppm,
    fitted to the raw placements (the scanner corrects it)
"""


class LensHeating:
    """Lens heating model of a ray traced projection lens.

    Parameters
    ----------
    system : raytrace.System
        The cold lens.
    aberrations : budget.SlitAberrations
        Slit positions, scan positions, terms, NA, wavelength and the
        scanner correction of the aberration vectors.
    fill : tuple (px, py, w)
        Pupil fill from `pupil_fill()`.
    exposed_x, exposed_y : pairs, optional
        The exposed slit on the wafer (system units), over which the heating
        rays start; default: the range of the slit and scan positions of
        aberrations, and +-4 mm along the scan.
    n_field : pair, optional
        Heating field points along x and y (centres of equal cells of the
        exposed area).
    material : Material or sequence of Material, optional
        One for all elements or one per element.
    h : number, optional
        Heat transfer coefficient of each face to the gas, W/(m^2 K).
    m_max, n_max : int, optional
        Azimuthal and radial orders of the disk modes.
    N : int, optional
        Rays across the pupil for the Zernike fit.
    n_fit : int, optional
        Fringe terms of the fit (default: the largest term of
        aberrations, at least 36).
    system_unit : number, optional
        Metres per length unit of the system (1e-3 for mm).
    fem : sequence of int or True, optional
        Elements (indices into `elements`, True: all) modelled by 3D finite
        elements (`element_heating.HeatedElement`) instead of a plate; needs
        scikit-fem, a system in mm and the elastic constants in the material.
    fem_options : dict, optional
        Arguments of `HeatedElement` (rings, layers, ...).

    Attributes
    ----------
    modes : list of DiskModes or element_heating.HeatedElement
    B : array
        Aberration vector per unit amplitude of every mode.
    B_surfaces : array
        The part of B from the thermal expansion: the displaced surfaces
        (finite elements) or (n - 1)*CTE*L*T (plates; zero without a CTE).
    B_stress : array
        The part of B from the change of the index by stress (finite
        elements of a material with `stress_index`).
    """

    @keyword_options
    def __init__(self, system, aberrations, fill, exposed_x=None, exposed_y=None, *, n_field=(9, 3),
                 material=FUSED_SILICA_KRF, h=0.0, m_max=10, n_max=8, N=16, n_fit=None,
                 system_unit=1e-3, fem=None, fem_options=None):
        ab = aberrations
        self.aberrations = ab
        self.system = system
        self.elements = system.elements()
        ne = len(self.elements)
        mats = [material]*ne if isinstance(material, Material) else list(material)
        if len(mats) != ne:
            raise ValueError("One material per element")
        self.materials = mats
        self.system_unit = system_unit
        self.h = float(h)
        n_fit = max(36, int(ab.terms.max())) if n_fit is None else n_fit
        frames = system.frames()[0]
        m = system.paraxial().magnification
        if exposed_x is None:
            exposed_x = (ab.x.min(), ab.x.max())
        if exposed_y is None:
            exposed_y = (min(ab.y.min(), -4.0), max(ab.y.max(), 4.0))
        self.exposed = (tuple(exposed_x), tuple(exposed_y))

        # heating rays: field points over the exposed slit times the pupil fill
        px, py, w = (np.asarray(v, dtype=float) for v in fill)
        # centres of n_field cells over the exposed area
        fx, fy = ((lo + (np.arange(n) + 0.5)/n*(hi - lo)) for (lo, hi), n in
                  zip((exposed_x, exposed_y), n_field))
        hits = [[] for _ in range(ne)]
        fem = range(ne) if fem is True else (() if fem is None else fem)
        self.fem = tuple(int(e) % ne for e in fem)
        if self.fem and system_unit != 1e-3:
            raise ValueError("finite elements need a system in mm")
        segments = {e: [] for e in self.fem}
        w_all = []
        for yy in fy:
            for xx in fx:
                b = system.trace_pupil(np.array([xx, yy])/m, px, py)
                ok = b.valid
                w_all.append(np.where(ok, w, 0.0))
                for e, (a, c) in enumerate(self.elements):
                    hits[e].append(_element_crossings(system, b, a, c, frames))
                    if e in segments:
                        segments[e].append(_element_segments(system, b, a, c, frames)[0])
        w_all = np.concatenate(w_all)
        w_all = w_all/np.sum(w_all)
        self.fill = (px, py, w)

        # modes, time constants and steady state per watt
        self.modes, self.thickness, self.radius = [], [], []
        g, tau, owner = [], [], []
        self.heating_rays = []
        for e, (a, c) in enumerate(self.elements):
            R = max(system.surfaces[i].semi_diameter or 0.0 for i in range(a, c + 1))
            x = np.concatenate([v[0] for v in hits[e]])
            y = np.concatenate([v[1] for v in hits[e]])
            L = np.concatenate([v[2] for v in hits[e]])
            ok = np.isfinite(x) & np.isfinite(L)
            if R <= 0:
                R = 1.05*np.max(np.hypot(x[ok], y[ok]))
            t = _mean_thickness(system, a, c, R)
            mat = mats[e]
            # absorbed power per watt of the lens, per ray (W/W)
            q = np.where(ok, w_all*mat.absorption*1e2*np.nan_to_num(L)*system_unit, 0.0)
            self.heating_rays.append((x[ok], y[ok], q[ok]))
            if e in segments:
                from .element_heating import HeatedElement

                entry, exit_ = (np.concatenate([v[j] for v in segments[e]])[ok] for j in (0, 1))
                modes = HeatedElement.from_surfaces(system.surfaces[a], system.surfaces[c], mat, entry, exit_, q[ok],
                                                    h=self.h, rim=R, **(fem_options or {}))
                tau_e, g_e = modes.tau, modes.gain
            else:
                modes = DiskModes(R, m_max, n_max)
                tau_e, g_e = disk_response(modes, x[ok], y[ok], q[ok], t, mat, self.h, system_unit)
            tau.append(tau_e)
            g.append(g_e)
            owner.append(np.full(len(modes), e))
            self.modes.append(modes)
            self.thickness.append(t)
            self.radius.append(R)
        self.tau, self.gain = np.concatenate(tau), np.concatenate(g)
        self.owner = np.concatenate(owner)
        self.absorbed = np.array([r[2].sum() for r in self.heating_rays])  # fraction per element
        self._offsets = np.concatenate([[0], np.cumsum([len(md) for md in self.modes])])

        # aberrations per mode: Zernike fit at every slit and scan position
        terms = list(ab.terms)
        nx, ny, K = len(ab.x), len(ab.y), len(self.tau)
        self._Z = np.zeros((ny, nx, len(terms), K))
        self._P = np.zeros((ny, nx, 2, K))
        Z_s, P_s = np.zeros_like(self._Z), np.zeros_like(self._P)     # the part of the surfaces
        Z_t, P_t = np.zeros_like(self._Z), np.zeros_like(self._P)     # and of the stress
        lam_sys = system.wavelength
        p, PX, PY, inside = system._pupil_grid(N)
        for i, yy in enumerate(ab.y):
            for k, xx in enumerate(ab.x):
                b = system.trace_pupil(np.array([xx, yy])/m, PX[inside], PY[inside])
                chief = system.trace_pupil(np.array([xx, yy])/m, 0.0, 0.0)
                d = system._image_hits(b)[1]
                d_c = system._image_hits(chief)[1][0]
                ok = b.valid
                q = system.n[-1]*(d[ok, :2] - d_c[:2])/ab.NA
                use = np.hypot(q[:, 0], q[:, 1]) <= 1.0
                A = np.column_stack([fringe_zernike(j, q[use, 0], q[use, 1])
                                     for j in range(1, n_fit + 1)])
                A_pinv = np.linalg.pinv(A)
                cols, cols_s, cols_t = [], [], []
                for e, (a, c) in enumerate(self.elements):
                    mat, dn = self.materials[e], system.n[a + 1] - 1
                    if e in self.fem:
                        ends, shifts = _element_segments(system, b, a, c, frames)
                        ends, shifts = ([v[ok][use] for v in u] for u in (ends, shifts))
                        W = (mat.dsdt - dn*mat.cte)*self.modes[e].path_integral(*ends)/lam_sys     # waves/K
                        W_s = self.modes[e].surface_path(ends, shifts)/lam_sys
                        W_t = 0.0*W if mat.stress_index is None else self.modes[e].stress_path(*ends)/lam_sys
                        W = W + W_s + W_t
                    else:
                        x, y, L = _element_crossings(system, b, a, c, frames)
                        x, y, L = x[ok][use], y[ok][use], L[ok][use]
                        W = mat.dsdt*L[:, None]*self.modes[e](x, y)/lam_sys  # waves/K
                        W_s = dn*(mat.cte or 0.0)/mat.dsdt*W
                        W_t = 0.0*W
                    cols.append(A_pinv @ W)
                    cols_s.append(A_pinv @ W_s)
                    cols_t.append(A_pinv @ W_t)
                for columns, Z, P in ((cols, self._Z, self._P), (cols_s, Z_s, P_s), (cols_t, Z_t, P_t)):
                    C = np.hstack(columns)   # (n_fit, K)
                    Z[i, k] = C[np.array(terms) - 1]
                    # placement as tilt waves: placement*NA/wavelength = -c_2, -c_3
                    P[i, k] = -C[1:3]
        self.n_modes = K

        self.B = self._aberration_vectors(self._Z, self._P)
        self.B_surfaces = self._aberration_vectors(Z_s, P_s)
        self.B_stress = self._aberration_vectors(Z_t, P_t)

    def _aberration_vectors(self, Z, P):
        """Aberration vectors per unit mode amplitude, (m, n_modes)."""

        ab = self.aberrations
        ny, nx, _, K = Z.shape
        if ab._proj is not None:
            P = np.stack([np.einsum("ij,jk->ik", ab._proj[dd],
                                    P[:, :, dd, :].reshape(ny*nx, K)).reshape(ny, nx, K)
                          for dd in (0, 1)], axis=2)
        Zm, Pm = Z.mean(axis=0), P.mean(axis=0)     # (nx, nt, K), (nx, 2, K)

        return np.concatenate([np.concatenate([Zm[k], Pm[k]], axis=0) for k in range(nx)], axis=0)

    def element_slice(self, e):
        """Indices of the modes of element e."""

        return slice(self._offsets[e], self._offsets[e + 1])

    def steady_state(self, power):
        """Mode amplitudes after a long exposure at constant power (W)."""

        return self.gain*power

    def states(self, times, schedule, initial=None):
        """Mode amplitudes at sample times, integrated exactly over the
        piecewise constant power of a schedule.

        Parameters
        ----------
        times : array
            Increasing sample times (s).
        schedule : PowerSchedule
        initial : array, optional
            Mode amplitudes at the start of the schedule (default: the cold
            lens).

        Returns
        -------
        array (n_t, n_modes)
        """

        times = np.asarray(times, dtype=float)
        if np.any(np.diff(times) < 0):
            raise ValueError("times must be increasing")
        a = np.zeros(self.n_modes) if initial is None else np.array(initial, dtype=float)
        events = np.unique(np.concatenate([schedule.edges, times]))
        t0 = min(events[0], schedule.edges[0])
        out = np.zeros((len(times), self.n_modes))
        j = 0
        t_prev = t0
        while j < len(times) and times[j] <= t_prev:
            out[j] = a
            j += 1
        for t in events:
            if t <= t_prev:
                continue
            P = schedule.power_at(0.5*(t_prev + t))
            e = np.exp(-(t - t_prev)/self.tau)
            a = a*e + self.gain*P*(1 - e)
            t_prev = t
            while j < len(times) and times[j] <= t:
                out[j] = a
                j += 1

        return out

    def vectors(self, states):
        """Aberration vectors (format of budget.SlitAberrations) from mode
        amplitudes, shape (n, m)."""

        return np.atleast_2d(states) @ self.B.T

    def drift(self, times, schedule, initial=None):
        """The drift of the lens during a schedule.

        Parameters
        ----------
        times : array
            Sample times (s).
        schedule : PowerSchedule
        initial : array, optional
            Initial mode amplitudes.

        Returns
        -------
        Drift
        """

        S = self.states(times, schedule, initial)
        Z = np.einsum("yxtk,nk->nxt", self._Z, S)/len(self.aberrations.y)
        P = np.einsum("yxdk,nk->nyxd", self._P, S)*self.aberrations.wavelength/self.aberrations.NA
        X = np.broadcast_to(self.aberrations.x[None, :], P.shape[1:3]).ravel()
        A = np.column_stack([np.ones_like(X), X])
        mag = np.linalg.lstsq(A, P[..., 0].reshape(len(S), -1).T, rcond=None)[0][1]
        # placement in the length unit of the simulation per system unit of x:
        mag = mag*self.aberrations.length_unit*1e6

        return Drift(np.asarray(times, float), schedule.power_at(times), S, self.vectors(S), Z, P, mag)

    def temperature(self, element, states, x, y):
        """Temperature rise of an element, averaged through its thickness, at points (local coordinates of its
        first surface, system units).

        Parameters
        ----------
        element : int
            Index into `elements`.
        states : array (n_modes,) or (n, n_modes)
        x, y : arrays of the same shape

        Returns
        -------
        array, shape of x (or (n,) + shape of x), K
        """

        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        phi = self.modes[element](x.ravel(), y.ravel())
        S = np.atleast_2d(states)[:, self.element_slice(element)]
        T = (S @ phi.T).reshape((len(S),) + x.shape)
        outside = np.hypot(x, y) > self.radius[element]
        T[:, outside] = np.nan

        return T[0] if np.ndim(states) == 1 else T

    def time_constants(self, threshold=0.01):
        """Time constants of the modes that matter, with their weight in the
        steady state drift.

        Parameters
        ----------
        threshold : number, optional
            Smallest share of the steady state aberration vector (norm) to
            keep a mode.

        Returns
        -------
        tau : array (s)
        share : array
            ``norm(B_k g_k)/sum(norm(B_k g_k))``.
        """

        size = np.linalg.norm(self.B*self.gain, axis=0)
        share = size/size.sum()
        keep = np.argsort(share)[::-1]
        keep = keep[share[keep] >= threshold]

        return self.tau[keep], share[keep]


class PowerSchedule:
    """Piecewise constant laser power on the lens.

    Parameters
    ----------
    edges : array (n + 1,)
        Times (s) where the power changes.
    power : array (n,)
        Power (W) on each interval; zero before the first and after the
        last edge.
    exposures : array (n_w, 2), optional
        Start and end of each wafer exposure.
    """

    def __init__(self, edges, power, exposures=None):
        self.edges = np.asarray(edges, dtype=float)
        self.power = np.asarray(power, dtype=float)
        if len(self.edges) != len(self.power) + 1 or np.any(np.diff(self.edges) < 0):
            raise ValueError("edges must be increasing and one longer than power")
        self.exposures = (np.zeros((0, 2)) if exposures is None
                          else np.asarray(exposures, dtype=float).reshape(-1, 2))

    @classmethod
    def lot(cls, n_wafers=25, wafer_time=60.0, exchange_time=10.0, power=10.0, start=0.0):
        """A lot: wafers exposed at a mean power, separated by wafer
        exchanges without light.

        Parameters
        ----------
        n_wafers : int, optional
        wafer_time : number, optional
            Exposure time of one wafer (s), including the steps between
            fields; the power is its mean over the wafer.
        exchange_time : number, optional
            Time between wafers (s).
        power : number, optional
            Mean power on the lens during a wafer (W).
        start : number, optional

        Returns
        -------
        PowerSchedule
        """

        s = start + np.arange(n_wafers)*(wafer_time + exchange_time)
        exposures = np.column_stack([s, s + wafer_time])
        edges = exposures.ravel()
        P = np.zeros(len(edges) - 1)
        P[::2] = power

        return cls(edges, P, exposures)

    def then(self, other, gap=0.0):
        """This schedule followed by another one after a pause.

        Parameters
        ----------
        other : PowerSchedule
        gap : number, optional
            Pause (s) between the end of this one and the start of the other.

        Returns
        -------
        PowerSchedule
        """

        shift = self.edges[-1] + gap - other.edges[0]
        edges = np.concatenate([self.edges, other.edges + shift])
        power = np.concatenate([self.power, [0.0], other.power])

        return PowerSchedule(edges, power, np.vstack([self.exposures, other.exposures + shift]))

    @property
    def end(self):
        """Time at which the schedule ends."""

        return float(self.edges[-1])

    def power_at(self, t):
        """Power (W) at times t."""

        t = np.asarray(t, dtype=float)
        i = np.searchsorted(self.edges, t, side="right") - 1
        inside = (i >= 0) & (i < len(self.power))

        return np.where(inside, self.power[np.clip(i, 0, len(self.power) - 1)], 0.0)

    def wafer_index(self, t):
        """Index of the wafer exposed at times t (-1 between wafers)."""

        t = np.asarray(t, dtype=float)
        out = np.full(t.shape, -1)
        for k, (a, b) in enumerate(self.exposures):
            out[(t >= a) & (t < b)] = k

        return out

    def sample_times(self, per_wafer=12, between=2, before=0.0, after=0.0):
        """Sample times: per_wafer points inside each exposure, and some in
        the pauses.

        Parameters
        ----------
        per_wafer : int, optional
        between : int, optional
            Samples in each pause between exposures.
        before, after : numbers, optional
            Extra time (s) before the start and after the end, sampled at the
            spacing of the pauses.

        Returns
        -------
        array
        """

        t = []
        for a, b in self.exposures:
            t.append(a + (np.arange(per_wafer) + 0.5)/per_wafer*(b - a))
        for (a0, b0), (a1, b1) in zip(self.exposures[:-1], self.exposures[1:]):
            t.append(b0 + (np.arange(between) + 1)/(between + 1)*(a1 - b0))
        if before > 0:
            t.append(np.linspace(self.edges[0] - before, self.edges[0], 20, endpoint=False))
        if after > 0:
            t.append(np.linspace(self.edges[-1], self.edges[-1] + after, 40))

        return np.unique(np.concatenate(t))


class ZernikeManipulator:
    """An idealized wavefront manipulator: adds one Fringe Zernike, the same
    at every slit position (as a deformable or locally heated element near the
    pupil does). Its value is in waves.

    Parameters
    ----------
    term : int
        Fringe index.
    """

    def __init__(self, term):
        self.term = int(term)
        self.name = "Z{}".format(self.term)

    def column(self, aberrations):
        """Its column of the aberration vector per wave."""

        ab = aberrations
        col = np.zeros((len(ab.x), ab.block_size))
        if self.term in (2, 3):
            col[:, len(ab.terms) + self.term - 2] = -1.0
        elif self.term in list(ab.terms):
            col[:, list(ab.terms).index(self.term)] = 1.0
        else:
            raise ValueError("Z{} is not a term of the aberration vector".format(self.term))

        return col.ravel()


class Manipulators:
    """Scanner manipulators that correct the drift of the aberration vector.

    The settings u minimize ``|E (v + C u)|**2 + sum_c (u_c/r_c)**2``, with E
    the linear map of `budget.LithoErrors` (specification units), v the
    aberration vector and r_c the soft ranges, the objective of the
    compensators in `tolerancing.ToleranceAnalysis`.

    Parameters
    ----------
    errors : budget.LithoErrors
    C : array (m, n_c)
        Columns of the aberration vector per unit setting.
    names : sequence of str
    ranges : sequence, optional
        Soft range per manipulator (None: free).
    """

    def __init__(self, errors, C, names, ranges=None):
        self.errors = errors
        self.C = np.asarray(C, dtype=float)
        self.names = list(names)
        m = self.C.shape[0]
        self.E = np.column_stack([errors.from_aberrations(col) for col in np.eye(m)])
        A = self.E @ self.C
        r = [None]*self.C.shape[1] if ranges is None else list(ranges)
        if len(r) != self.C.shape[1]:
            raise ValueError("One range per manipulator")
        self.ranges = r
        d = np.array([0.0 if v is None or not np.isfinite(v) else 1/v for v in r])
        # columns scaled to unit norm (the settings have very different
        # units), the stroke penalty as extra rows:
        S = 1/np.where(np.linalg.norm(A, axis=0) > 0, np.linalg.norm(A, axis=0), 1.0)
        aug = np.vstack([A*S, np.diag(d*S)])
        rhs = np.vstack([self.E, np.zeros((len(d), m))])
        self._solve = -S[:, None]*(np.linalg.pinv(aug, rcond=1e-10) @ rhs)

    @classmethod
    def from_system(cls, errors, system, manipulators, steps=None, ranges=None):
        """Manipulators of a ray traced lens, with Jacobians by central
        differences.

        Parameters
        ----------
        errors : budget.LithoErrors
        system : raytrace.System
            The nominal lens of errors.aberrations.
        manipulators : sequence
            `lens_optimization.Variable` compensators (e.g. AirSpace,
            tolerancing.LateralShift, ElementTilt, Wavelength,
            lens_optimization.Thickness(-1) for the wafer focus) and
            `ZernikeManipulator`.
        steps : sequence, optional
            Steps of the Variables (default: 1e-4 of their typical change).
        ranges : sequence, optional

        Returns
        -------
        Manipulators
        """

        ab = errors.aberrations
        cols, names = [], []
        for k, v in enumerate(manipulators):
            if isinstance(v, ZernikeManipulator):
                cols.append(v.column(ab))
            else:
                h = 1e-4*v.typical(system) if steps is None or steps[k] is None else steps[k]
                cols.append((ab(v.perturbed(system, h)) - ab(v.perturbed(system, -h)))/(2*h))
            names.append(v.name)

        return cls(errors, np.column_stack(cols), names, ranges)

    def subset(self, indices):
        """The same manipulators restricted to some of them."""

        idx = list(indices)
        return Manipulators(self.errors, self.C[:, idx], [self.names[i] for i in idx],
                            [self.ranges[i] for i in idx])

    def settings(self, vectors):
        """Best settings for aberration vectors, shape (n, n_c)."""

        return np.atleast_2d(vectors) @ self._solve.T

    def apply(self, vectors, settings):
        """Aberration vectors with the manipulators set."""

        return np.atleast_2d(vectors) + np.atleast_2d(settings) @ self.C.T

    def merit(self, vectors):
        """RMS over the slit positions of the block norms of the
        lithographic error vector (specification units), per vector."""

        Y = np.atleast_2d(vectors) @ self.E.T
        nb = len(self.errors.fields)
        return np.sqrt(np.mean(np.sum(Y.reshape(len(Y), nb, -1)**2, axis=-1), axis=-1))

    def continuous(self, vectors):
        """Correction at every sample (the ideal of a continuously updated
        model). Returns the settings and the corrected vectors."""

        u = self.settings(vectors)
        return u, self.apply(vectors, u)

    def per_wafer(self, times, vectors, schedule, predicted=None):
        """Feed forward correction set before each wafer and held during it.

        The setting of a wafer corrects the mean predicted drift over its
        exposure; between wafers the last setting stays.

        Parameters
        ----------
        times : array (n_t,)
        vectors : array (n_t, m)
            The true drift at the times.
        schedule : PowerSchedule
        predicted : array (n_t, m) or callable, optional
            The drift predicted by the scanner's model, at the times, or a
            function ``predicted(t) -> (n, m)`` evaluated on a fine grid of
            each exposure (default: the true drift at the samples).

        Returns
        -------
        settings : array (n_t, n_c)
        corrected : array (n_t, m)
        """

        times = np.asarray(times, dtype=float)
        vectors = np.atleast_2d(vectors)
        src = vectors if predicted is None or callable(predicted) else np.atleast_2d(predicted)
        per = [np.zeros(self.C.shape[1])]
        for a, b in schedule.exposures:
            if callable(predicted):
                v = np.mean(predicted(a + (np.arange(16) + 0.5)/16*(b - a)), axis=0)
            else:
                inside = (times >= a) & (times < b)
                v = src[inside].mean(axis=0) if np.any(inside) else np.zeros(src.shape[1])
            per.append(self.settings(v)[0])
        # the setting of the last wafer started at or before each time
        k = np.searchsorted(schedule.exposures[:, 0], times, side="right")
        u = np.array(per)[k]

        return u, self.apply(vectors, u)
