"""A lens element heated by light, in 3D finite elements: heat flow in the
real lens shape, thermal expansion of its surfaces, and the optical path of
rays through both.

`heating.LensHeating` treats an element as a flat plate by default. This
module replaces the plate by the lens between its two spheres
(`manipulators.ElementFEM`: quadratic tetrahedra, scikit-fem):

1. **Heat.** Every ray deposits its absorbed power along its segment in the
   glass. The rim is held at the temperature of the mount, the optical
   surfaces lose heat to the gas (film coefficient h, 0: insulated). In
   finite elements this is ``C dT/dt + K T = f P(t)``.
2. **Few modes.** The plate has analytic eigenmodes. Here a small basis is
   built from the load itself: ``(K + s C)^-1 f`` and its repeated
   solves for a few rates s, a rational Krylov space. The steady state lies in
   it exactly, and the eigenmodes of the problem projected on it have single
   time constants, so that the exact integration over a power schedule of
   `heating.LensHeating.states()` still holds. The modes belong to one
   distribution of the light: another pupil fill needs a new model.
3. **Expansion.** Every temperature mode deforms the element (linear
   thermo-elasticity). It rests on three points of the back edge that hold it
   axially and tangentially and leave the radial expansion free: a statically
   determinate mount, which adds no stress of its own.
4. **Optical path.** The index term is the integral of T along the ray. A
   surface displaced by u changes the path by ``u . (n d - n' d')`` with the
   ray directions d, d' before and after it (Fermat's principle: the change
   of the ray's own route is of second order).

Lengths are in mm, forces in N, temperatures in K, power in W.

5. **Stress.** Warm glass inside cold glass is pressed, and stress changes the
   index. With ``stress_index`` in the material, `stress_path()` integrates this
   change along the rays (mean of the two polarizations). In fused silica it is
   of the order of the path change by the expansion, 2 % of that by dn/dT.

Glasses and crystals are taken as elastically isotropic.

Notebook 825 (lens heating).

References
----------
E. L. Wilson, M.-W. Yuan and J. M. Dickens, "Dynamic analysis by direct
superposition of Ritz vectors", Earthquake Engineering & Structural Dynamics
10(6), 813-821 (1982) (bases made from the load instead of eigenmodes).

B. A. Boley and J. H. Weiner, "Theory of Thermal Stresses", Wiley (1960).
"""

from functools import cached_property

import numpy as np

from ..manipulators import ElementFEM, _sag_function
from ..utils import keyword_options


class HeatedElement:
    """Temperature modes of a lens element heated along rays, and their
    effect on the optical path.

    Parameters
    ----------
    R1, R2 : numbers
        Radii of the front and back surface [mm] (inf: plane).
    thickness : number
        Centre thickness.
    rim : number
        Radius of the element, where it has the temperature of the mount.
    material : heating.Material
        With cte, youngs_modulus and poisson_ratio.
    entry, exit : arrays (n, 3)
        Ends of the ray segments in the glass, in the frame of the front
        vertex.
    q : array (n,)
        Power absorbed along each segment, per watt of the lens.
    h : number, optional
        Heat transfer coefficient of the optical surfaces [W/(m^2 K)].
    clear : pair of numbers, optional
        Radii where the spheres end and plane shoulders begin.
    rings, layers : int, optional
        Mesh, see `manipulators.lens_mesh()`.
    times : sequence of numbers, optional
        Times 1/s [s] of the rates s of the basis, besides the steady state.
    order : int, optional
        Repeated solves per rate.

    Attributes
    ----------
    tau : array (n_modes,) [s]
        Time constants.
    gain : array (n_modes,)
        Steady amplitudes per watt.
    T : array (n_dofs, n_modes)
        Temperature modes at the degrees of freedom (largest value 1 K).
    U : array (3, n_dofs, n_modes)
        Displacements [mm] made by them.
    fem : manipulators.ElementFEM
    """

    @keyword_options
    def __init__(self, R1, R2, thickness, rim, material, entry, exit, q, *, h=0.0, clear=None, rings=8, layers=2,
                 times=(300.0, 20.0), order=6):
        if None in (material.cte, material.youngs_modulus, material.poisson_ratio):
            raise ValueError("the material needs cte, youngs_modulus and poisson_ratio")
        self.material, self.h, self.radius = material, float(h), rim
        self.thickness = thickness
        self._clear = (rim, rim) if clear is None else tuple(clear)
        self._sags = _sag_function(R1), _sag_function(R2)
        self.fem = ElementFEM(R1, R2, thickness, rim, E=material.youngs_modulus, nu=material.poisson_ratio,
                              rho=1e-12*material.density, rings=rings, layers=layers, clear=self._clear)
        self._rings = rings
        self._assemble()
        # many points: a few would be point sources, whose peaks the rays of the image would meet again
        self.load = self._along(entry, exit, lambda P, w: P.T @ (w*q), n=8*layers)
        self._make_modes(times, order)

    @classmethod
    def from_surfaces(cls, front, back, material, entry, exit, q, rim=None, **options):
        """Element between two surfaces of a ray traced lens.

        Parameters
        ----------
        front, back : raytrace.Surface
            Two spheres; they end at their semi-diameters.
        material, entry, exit, q
            As in `HeatedElement`.
        rim : number, optional
            Default: the larger semi-diameter.
        **options
            Further arguments of `HeatedElement`.

        Returns
        -------
        HeatedElement
        """

        if front.is_aspheric or back.is_aspheric:
            raise ValueError("spherical surfaces only")
        clear = [s.semi_diameter for s in (front, back)]
        rim = max(c or 0.0 for c in clear) if rim is None else rim

        return cls(front.R, back.R, front.thickness, rim, material, entry, exit, q,
                   clear=[min(c or rim, rim) for c in clear], **options)

    # --- finite elements ---

    def _assemble(self):
        from skfem import Basis, BilinearForm, ElementTetP2, FacetBasis, MeshTet, asm

        fem, mat = self.fem, self.material
        e = ElementTetP2()
        self.basis = Basis(fem.mesh, e)
        facets = fem.mesh.boundary_facets()
        at_rim = np.all(fem._r[fem.mesh.facets[:, facets]] > fem.rim*(1 - 1e-6), axis=0)

        mass = BilinearForm(lambda u, v, w: u*v)
        # mm -> m: k grad.grad dV has a factor 1e-3, rho c dV 1e-9, h dA 1e-6
        K = asm(BilinearForm(lambda u, v, w: sum(u.grad[i]*v.grad[i] for i in range(3))), self.basis)
        self.K = 1e-3*mat.conductivity*K
        if self.h:
            self.K = self.K + 1e-6*self.h*asm(mass, FacetBasis(fem.mesh, e, facets=facets[~at_rim]))
        self.K = self.K.tocsc()
        self.C = (1e-9*mat.density*mat.heat_capacity*asm(mass, self.basis)).tocsc()
        self.free = np.setdiff1d(np.arange(self.basis.N), self.basis.get_dofs(facets[at_rim]).all())

        # the same tetrahedra between two planes: a point is found there by its relative height
        p = fem.mesh.p.copy()
        n = len(fem.front)
        p[2] = np.repeat(np.linspace(0.0, 1.0, p.shape[1]//n), n)*fem.rim
        self._flat = Basis(MeshTet(p, fem.mesh.t, sort_t=fem.mesh.sort_t), e)
        if not np.array_equal(self._flat.element_dofs, self.basis.element_dofs):
            raise RuntimeError("the two meshes number their nodes differently")

    def heights(self, x, y):
        """z of the front and the back surface at points (x, y), shoulders
        included."""

        r = np.hypot(x, y)
        z1, z2 = (s(np.minimum(r, c)) for s, c in zip(self._sags, self._clear))

        return z1, self.thickness + z2

    def _probe(self, x, y, s):
        """Interpolation matrix from the nodes to points at the relative
        height s (0 front, 1 back) in the element."""

        # the rim of the mesh is a polygon: points beyond it go to its edge
        lim = self.radius*np.cos(np.pi/(6*self._rings))*(1 - 1e-6)
        f = np.minimum(1.0, lim/np.maximum(np.hypot(x, y), 1e-12))
        s = np.clip(s, 1e-7, 1 - 1e-7)

        return self._flat.probes(np.vstack([x*f, y*f, s*self.radius])).tocsr()

    def _along(self, entry, exit, what, n=4):
        """Sum of what(interpolation matrix, weight) over Gauss points
        along segments (weights of sum 1)."""

        out = 0.0
        for g, w in zip(*np.polynomial.legendre.leggauss(n)):
            x, y, z = (0.5*(1 - g)*np.asarray(entry) + 0.5*(1 + g)*np.asarray(exit)).T
            z1, z2 = self.heights(x, y)
            out = out + what(self._probe(x, y, (z - z1)/(z2 - z1)), 0.5*w)

        return out

    def _make_modes(self, times, order):
        from scipy.linalg import eigh
        from scipy.sparse.linalg import splu

        i = self.free
        K, C, f = self.K[i][:, i], self.C[i][:, i], self.load[i]
        V = []
        for s in [0.0] + [1.0/t for t in times]:
            lu = splu((K + s*C).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                      options={"SymmetricMode": True})
            v = f
            for _ in range(order):
                v = lu.solve(v)
                for _ in range(2):      # Gram-Schmidt, twice, in the scalar product of C
                    for u in V:
                        v = v - u*(u @ (C @ v))
                V.append(v/np.sqrt(v @ (C @ v)))
                v = C @ V[-1]
        V = np.array(V).T
        rate, Y = eigh(V.T @ (K @ V))
        V = V @ Y
        amplitude = V.T @ f/rate
        size = np.abs(V).max(axis=0)
        self.tau, self.gain = 1.0/rate, amplitude*size
        self.T = np.zeros((self.basis.N, len(rate)))
        self.T[i] = V/size

    @cached_property
    def U(self):
        return self._expand(self.T)

    @cached_property
    def stress(self):
        """Stress of the modes at the degrees of freedom [N/mm^2], shape
        (n_dofs, 3, 3, n_modes), linear in every finite element."""

        from skfem import Basis

        fem, out = self.fem, []
        scalar = Basis(fem.mesh, self.basis.elem, quadrature=fem.basis.quadrature)
        for k in range(len(self)):
            u = np.zeros(fem.basis.N)
            for d in range(3):
                u[fem._component[d]] = self.U[d, :, k]
            expansion = self.material.cte*np.asarray(scalar.interpolate(self.T[:, k]))
            out.append(fem._at_vertices(fem._stress(u, expansion)))
        out = np.array(out).transpose(3, 1, 2, 0)

        return np.concatenate([out, out[fem.mesh.edges].mean(axis=0)])     # (the nodes on the edges)

    def _expand(self, T):
        """Displacement (3, n_dofs, k) by temperature fields (n_dofs, k)."""

        from scipy.sparse.linalg import splu
        from skfem import Basis, BilinearForm, asm

        fem, mat = self.fem, self.material
        a = mat.youngs_modulus/(1 - 2*mat.poisson_ratio)*mat.cte
        scalar = Basis(fem.mesh, self.basis.elem, quadrature=fem.basis.quadrature)
        G = asm(BilinearForm(lambda t, v, w: a*t*(v.grad[0, 0] + v.grad[1, 1] + v.grad[2, 2])), scalar, fem.basis)
        stiff = (0.0, 1e5, 1e5)     # held tangentially and axially, free radially
        pads = [(angle, stiff, (0.0, 0.0, 0.0), 1e-6, "back") for angle in np.deg2rad([0.0, 120.0, 240.0])]     # (nodes of every mesh)
        B, k, _ = fem._springs(pads)
        lu = splu(fem._sprung(B, k).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                  options={"SymmetricMode": True})
        u = lu.solve(np.asarray(G @ T))

        return np.array([u[d] for d in fem._component])

    # --- results ---

    def __len__(self):
        return len(self.tau)

    def __call__(self, x, y):
        """Modes averaged through the thickness at points (x, y), shape
        (n_points, n_modes), like `heating.DiskModes`."""

        g, w = np.polynomial.legendre.leggauss(4)

        return sum(0.5*wi*(self._probe(x, y, np.full(len(x), 0.5 + 0.5*gi)) @ self.T) for gi, wi in zip(g, w))

    def temperature(self, amplitudes, x, y, s):
        """Temperature [K] at the relative heights s (0: front surface, 1:
        back surface) over points x, y (arrays of one shape).

        Parameters
        ----------
        amplitudes : array (n_modes,)
        x, y, s : arrays

        Returns
        -------
        array
        """

        x, y, s = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (x, y, s)))

        return (self._probe(x.ravel(), y.ravel(), s.ravel()) @ (self.T @ amplitudes)).reshape(x.shape)

    def displacement(self, amplitudes, x, y, s):
        """Displacement [mm], shape (3,) + x.shape; arguments as in
        `temperature()`."""

        x, y, s = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (x, y, s)))
        P = self._probe(x.ravel(), y.ravel(), s.ravel())

        return np.array([(P @ (u @ amplitudes)).reshape(x.shape) for u in self.U])

    def path_integral(self, entry, exit):
        """Integral of the temperature modes along ray segments [K mm],
        shape (n_rays, n_modes)."""

        L = np.linalg.norm(np.asarray(exit) - np.asarray(entry), axis=1)

        return L[:, None]*self._along(entry, exit, lambda P, w: w*(P @ self.T))

    def stress_path(self, entry, exit):
        """Optical path by the change of the index by the stress of the
        modes [mm], shape (n_rays, n_modes), mean of the two polarizations.

        A ray along d sees ``(c1 + c2)/2 (tr s - d.s.d) + c2 d.s.d`` with
        (c1, c2) the `stress_index` of the material.
        """

        c1, c2 = self.material.stress_index
        v = np.asarray(exit) - np.asarray(entry)
        L = np.linalg.norm(v, axis=1)
        d = v/L[:, None]
        S = self.stress
        trace = 0.5*(c1 + c2)*np.trace(S, axis1=1, axis2=2)

        def dn(P, w):
            out = P @ trace
            for i in range(3):
                for j in range(3):
                    out = out + 0.5*(c2 - c1)*(d[:, i]*d[:, j])[:, None]*(P @ S[:, i, j])
            return w*out

        return L[:, None]*self._along(entry, exit, dn)

    def surface_path(self, ends, shifts, U=None):
        """Optical path by the displaced surfaces [mm], shape
        (n_rays, n_modes).

        Parameters
        ----------
        ends : pair of arrays (n_rays, 3)
            Where the rays cross the front and the back surface.
        shifts : pair of arrays (n_rays, 3)
            n d - n' d' of the rays at the two surfaces.
        U : array (3, n_dofs, k), optional
            Displacements (default: those of the modes).
        """

        U = self.U if U is None else U
        out = 0.0
        for s, p, c in zip((0.0, 1.0), ends, shifts):
            P = self._probe(p[:, 0], p[:, 1], np.full(len(p), s))
            out = out + sum(c[:, [i]]*(P @ U[i]) for i in range(3))

        return out
