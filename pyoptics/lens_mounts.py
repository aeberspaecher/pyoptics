"""Mounts of lens elements: how the mechanics around a lens deforms it.

A mount touches a lens at a number of pads on its rim. `LensMount` reduces
it to three springs per pad (radial, tangential, axial) between the glass
and the cell, and `LensMount.deform()` puts these springs around a finite
element model of the lens (`manipulators.ElementFEM`). Every load is then
either a force on the glass (weight, shock) or a motion of the cell ends of
the springs (a cell that expands, a seat that is too high, a cell ring that
an actuator bends). The surface figure, the wavefront
(`manipulators.deformed_system()`) and the stress birefringence follow.

Concepts:

- `clamped_ring()`: the lens held stiffly all around its rim (the bad
  example),
- `three_bipods()`: six thin struts, exactly as many constraints as a rigid
  body has freedoms (radially soft: the lens may expand),
- `blade_ring()`: many thin blades that are soft along the radius and stiff
  along the axis,
- `elastomer_ring()`: a glue gap whose thickness cancels the radial
  expansion (`athermal_gap()`),
- `seats_and_springs()`: three seats for the position, many soft preloaded
  springs that carry most of the weight.

`CellRing` is the metal ring around the lens (a finite element model of a
ring with a rectangular section): what the actuators of a manipulator, its
guides and the weight do to the ring is what the mount passes on.

Dynamics: `LensMount.eigenfrequencies()` (rigid lens, all six modes) and
`LensMount.modes()` (elastic lens), `softest_mount()` for the weakest design
that keeps a minimum of the lowest eigenfrequency, `LensMount.on_cell()` for
the lens on its mount on a cell on its actuators, `LensMount.shock()` for a
half-sine pulse of the cell, and `BondedPad` for the tension in the glass
at the edge of a glued pad.

The springs act on the mean displacement of a pad, so bending moments at
the pads and friction in contacts are left out, and linear elasticity has
no gaps that open.

Notebooks 419 (lens mounts) and 470 (lens manipulators). Units: mm, N, MPa, t, s.

References
----------
P. R. Yoder and D. Vukobratovich, "Opto-Mechanical Systems Design", 4th
ed., CRC Press (2015) (elastomeric and flexure mounts, kinematic supports).

K. B. Doyle and M. A. Kahan, "Design strength of optical glass", Proc. SPIE
5176, 14-25 (2003) (why 1000 psi is only a rule of thumb).

D. Vukobratovich and R. M. Richard, "Flexure mounts for high-resolution
optical elements", Proc. SPIE 959, 18-36 (1988).
"""

from dataclasses import dataclass

import numpy as np

from .manipulators import ElementFEM, FUSED_SILICA_CTE, FUSED_SILICA_E, FUSED_SILICA_NU, GRAVITY
from .utils import keyword_options


STEEL_E, STEEL_NU, STEEL_RHO = 200.0e3, 0.29, 7.9e-9
STEEL_CTE = 16.0e-6          # austenitic stainless steel [1/K]
INVAR_CTE = 1.3e-6
SILICONE_CTE = 250.0e-6
EPOXY_E, EPOXY_NU = 3.0e3, 0.35
GLASS_TENSION = 6.9          # rule of thumb for the tension in mounted glass, 1000 psi [N/mm^2]


@dataclass
class LensMount:
    """Pads around the rim of a lens, each tied to the cell by springs.

    Parameters
    ----------
    name : str
    angles : array (N,)
        Azimuths of the pads [rad].
    stiffness : array (N, 3)
        Radial, tangential and axial stiffness of each pad [N/mm].
    width : number
        Angular width of a pad [rad].
    gap_expansion : number
        Growth of the gap between cell and glass per kelvin (an elastomer
        that expands towards the lens) [mm/K].
    relief : array (N,), optional
        Constant axial force of each pad as a fraction of the weight (soft
        preloaded springs).
    pad : (width, height), optional
        Size of the bond of a pad along the tangent and the axis [mm].
    damping : number, optional
        Damping ratio of the modes (1: critical).
    """

    name: str
    angles: np.ndarray
    stiffness: np.ndarray
    width: float
    gap_expansion: float = 0.0
    relief: object = None
    pad: tuple = (12.0, 8.0)
    damping: float = 0.02

    def total_stiffness(self):
        """Stiffness against a rigid motion of the lens.

        Returns
        -------
        lateral, axial : numbers [N/mm]
        """

        k = self.stiffness

        return 0.5*(k[:, 0] + k[:, 1]).sum(), k[:, 2].sum()

    def springs(self, displacement=None):
        """The pads as springs for `ElementFEM.solve()`.

        Parameters
        ----------
        displacement : array (N, 3), optional
            Of the cell ends of the springs.

        Returns
        -------
        list
        """

        d = np.zeros((len(self.angles), 3)) if displacement is None else displacement

        return [(a, k, q, self.width) for a, k, q in zip(self.angles, self.stiffness, d)]

    def _rigid(self, fem):
        # stiffness and mass for the six rigid motions of the lens
        B, k, _ = fem._springs(self.springs())
        G = fem.rigid_motions
        g = B.T @ G

        return g.T @ (k[:, None]*g), G.T @ (fem.M @ G)

    def eigenfrequencies(self, fem):
        """Eigenfrequencies of the lens as a rigid body on its mount: three
        shifts and three rotations, coupled.

        Parameters
        ----------
        fem : manipulators.ElementFEM

        Returns
        -------
        array (6,) [Hz], ascending
        """

        from scipy.linalg import eigh

        K, M = self._rigid(fem)

        return np.sqrt(eigh(K, M, eigvals_only=True))/(2*np.pi)

    def modes(self, fem, n=12):
        """Eigenmodes of the elastic lens on its mount, see
        `manipulators.ElementFEM.modes()`.

        Parameters
        ----------
        fem : manipulators.ElementFEM
        n : int, optional

        Returns
        -------
        frequencies : array (n,) [Hz]
        shapes : array (N, n)
        """

        # kept on the lens model: every shock on the same mount needs them again
        store = fem.__dict__.setdefault("_mount_modes", {})
        key = np.asarray(self.angles).tobytes(), np.asarray(self.stiffness).tobytes(), self.width, n
        if key not in store:
            store[key] = fem.modes(self.springs(), n)

        return store[key]

    def energy_shares(self, fem, frequencies, shapes):
        """Where the elastic energy of eigenmodes is stored: the lowest mode
        is the motion with the least energy per moving mass.

        Parameters
        ----------
        fem : manipulators.ElementFEM
        frequencies, shapes : arrays
            From `modes()`.

        Returns
        -------
        array (n, 4)
            Shares in the radial, tangential and axial springs of the pads
            and in the glass (sum 1 for every mode).
        """

        B, k, _ = fem._springs(self.springs())
        w2 = (2*np.pi*np.asarray(frequencies))**2      # twice the energy at a modal mass of 1
        e = k[:, None]*(B.T @ shapes)**2
        parts = np.array([e[c::3].sum(axis=0) for c in range(3)])/w2

        return np.vstack([parts, 1 - parts.sum(axis=0)]).T

    def pad_expansion(self, fem, temperature=1.0, pad_cte=STEEL_CTE, lens_cte=FUSED_SILICA_CTE, glue=0.1,
                      pad_thickness=3.0, pad_E=STEEL_E, glue_shear=EPOXY_E/(2*(1 + EPOXY_NU))):
        """Bending of the lens by metal pads that expand more than the glass
        they are glued to (see `pad_dipole()`).

        Away from a pad only the force dipoles along its width and height
        matter. They act here as opposite forces between the rim nodes next
        to the pad and between the edges of the two faces.

        Parameters
        ----------
        fem : manipulators.ElementFEM
        temperature : number, optional
        pad_cte, lens_cte, glue, pad_thickness, pad_E, glue_shear : numbers, optional
            See `pad_dipole()`.

        Returns
        -------
        manipulators.ElementDeformation
        """

        along, up = pad_dipole(self.pad, temperature*(pad_cte - lens_cte), glue, pad_thickness, pad_E, glue_shear)
        step = 2*np.pi/np.sum(fem._r[fem.front] > fem.rim*(1 - 1e-6))
        front, back = (fem.mesh.p[2, i[np.argmax(fem._r[i])]] for i in (fem.front, fem.back))
        loads = []
        for a in self.angles:
            P = along/(2*fem.rim*np.sin(step))
            t = np.array([-np.sin(a), np.cos(a), 0.0])
            loads += [(a + step, P*t, 1e-3), (a - step, -P*t, 1e-3)]
            Q = np.array([0.0, 0.0, up/(back - front)])
            loads += [(a, Q, 1e-3, "back"), (a, -Q, 1e-3, "front")]

        return fem.solve(forces=loads, springs=self.springs())

    def on_cell(self, fem, cell, supports):
        """Eigenfrequencies of the lens on its mount in a cell that itself
        stands on springs: actuators and guides (two rigid bodies).

        Parameters
        ----------
        fem : manipulators.ElementFEM
        cell : CellRing
        supports : sequence of (point, direction, stiffness)
            Springs between the cell and the frame.

        Returns
        -------
        array (12,) [Hz], ascending
        """

        from scipy.linalg import eigh

        K, M = self._rigid(fem)
        G = cell.rigid_motions
        S = np.zeros((6, 6))
        for p, n, k in supports:
            j = np.concatenate([n, np.cross(p, n)])
            S += k*np.outer(j, j)
        KK = np.block([[K, -K], [-K, K + S]])
        MM = np.block([[M, np.zeros((6, 6))], [np.zeros((6, 6)), G.T @ (cell.M @ G)]])

        return np.sqrt(np.maximum(eigh(KK, MM, eigvals_only=True), 0.0))/(2*np.pi)

    def _on_glass(self, U, fem, d):
        out = []
        for a, k, q in zip(self.angles, self.stiffness, d):
            u = U[:, fem.rim_pad(a, self.width)].mean(axis=1)
            c, s = np.cos(a), np.sin(a)
            out.append(k*(q - [c*u[0] + s*u[1], -s*u[0] + c*u[1], u[2]]))

        return np.array(out)

    def shock(self, fem, peak, duration, direction, n_modes=12, n_times=1500):
        """Response of the elastic lens to a half-sine pulse of the cell.

        The slow part of the response follows the load at once (a static
        solution), and the resonances of the lowest modes are added to it,
        so that a few modes are enough. The preload of a mount and the
        weight are not included.

        Parameters
        ----------
        fem : manipulators.ElementFEM
        peak : number
            Peak acceleration in units of g.
        duration : number
            Of the pulse [s].
        direction : 3 numbers
            Of the inertial load on the lens (a unit vector).
        n_modes, n_times : int, optional
            The time runs from 0 to three pulse durations.

        Returns
        -------
        ShockResponse
        """

        g = np.asarray(direction, dtype=float)
        zero = np.zeros((len(self.angles), 3))
        still = fem.solve(springs=self.springs(), gravity=g)       # 1 g
        F0 = self._on_glass(still.U, fem, zero)
        f, V = self.modes(fem, n_modes)
        gain = V.T @ (fem.M @ (fem.rigid_motions[:, :3] @ g))*GRAVITY     # modal force of 1 g
        t = np.linspace(0.0, 3*duration, n_times)
        pulse = peak*np.where(t < duration, np.sin(np.pi*t/duration), 0.0)
        # dynamic minus static answer of every mode, as modal displacement
        q = np.array([(half_sine_response(fi, duration, self.damping, t)*peak - pulse)*c/(2*np.pi*fi)**2
                      for fi, c in zip(f, gain)])
        nd = fem.basis.nodal_dofs
        F = pulse[:, None, None]*F0
        for qi, v in zip(q, V.T):
            F = F + qi[:, None, None]*self._on_glass(np.array([v[nd[k]] for k in range(3)]), fem, zero)
        worst = int(np.argmax(np.linalg.norm(F, axis=2).max(axis=1)))
        u = pulse[worst]*still.u + V @ q[:, worst]
        d = type(still)(fem, np.array([u[nd[k]] for k in range(3)]), u)

        return ShockResponse(t, pulse, F, d)

    def deform(self, fem, gravity=None, base=None, temperature=0.0, cell_cte=STEEL_CTE,
               lens_cte=FUSED_SILICA_CTE, gradient=None):
        """Deformation of the lens for one load case.

        Parameters
        ----------
        fem : manipulators.ElementFEM
        gravity : 3 numbers, optional
            Acceleration in units of g, e.g. (0, 0, 1) for the axis vertical.
        base : callable or array (N, 3), optional
            Displacement (radial, tangential, axial) of the cell at the
            pads, or a function of the azimuths returning it.
        temperature : number, optional
            Temperature change [K] of lens and cell. Only the difference of
            the expansions is applied; the lens growing like its own glass
            keeps its shape.
        cell_cte, lens_cte : numbers, optional
        gradient : callable, optional
            Temperature [K] in the glass as a function of x, y, z, on top of
            `temperature` and with a cell that stays as it is.

        Returns
        -------
        manipulators.ElementDeformation
            With ``pad_forces`` (N, 3): the force of each pad on the glass.
        """

        n = len(self.angles)
        d = np.zeros((n, 3))
        if base is not None:
            d += np.asarray(base(self.angles) if callable(base) else base, dtype=float)
        d[:, 0] += temperature*((cell_cte - lens_cte)*fem.rim - self.gap_expansion)
        if self.relief is not None and gravity is not None:
            # the preload is set once, for the weight along the axis
            d[:, 2] -= np.asarray(self.relief)*fem.mass*GRAVITY*np.sign(gravity[2])/self.stiffness[:, 2]
        out = fem.solve(springs=self.springs(d), gravity=gravity, temperature=gradient, cte=lens_cte)
        out.pad_forces = self._on_glass(out.U, fem, d)

        return out


@dataclass
class ShockResponse:
    """Result of `LensMount.shock()`.

    Attributes
    ----------
    t : array (T,) [s]
    pulse : array (T,)
        Acceleration of the cell [g].
    pad_forces : array (T, N, 3) [N]
        Force of every pad on the glass (radial, tangential, axial).
    worst : manipulators.ElementDeformation
        The lens at the time of the largest pad force.
    """

    t: np.ndarray
    pulse: np.ndarray
    pad_forces: np.ndarray
    worst: object

    @property
    def peak_force(self):
        """Largest force on any pad [N]."""

        return np.linalg.norm(self.pad_forces, axis=2).max()


def half_sine_response(frequency, duration, damping=0.02, t=None):
    """Oscillator whose base is shaken by a half-sine pulse of unit height.

    Parameters
    ----------
    frequency : number
        Eigenfrequency [Hz].
    duration : number
        Of the pulse [s].
    damping : number, optional
        Damping ratio.
    t : array, optional
        Equidistant times [s] from 0 (default: until three durations or
        three periods after the pulse).

    Returns
    -------
    array
        Spring force over mass, in units of the peak acceleration (a stiff
        spring returns the pulse itself). Its largest value is the shock
        response spectrum.
    """

    from scipy.signal import lsim

    if t is None:
        t = np.linspace(0.0, duration + max(2*duration, 3/frequency), 3000)
    w = 2*np.pi*frequency
    a = np.where(t < duration, np.sin(np.pi*t/duration), 0.0)

    return lsim(([w**2], [1.0, 2*damping*w, w**2]), a, t)[1]


def vibration_amplitude(frequency, psd, damping=0.02):
    """RMS motion of a lens against its cell under broadband vibration:
    sqrt(G/(8 zeta w^3)), a white spectrum around a sharp resonance
    (Miles' equation).

    Parameters
    ----------
    frequency : number or array
        Eigenfrequency [Hz].
    psd : number
        One-sided acceleration spectrum G of the cell [(mm/s^2)^2/Hz].
    damping : number, optional

    Returns
    -------
    number or array [mm]
    """

    return np.sqrt(psd/(8*damping*(2*np.pi*np.asarray(frequency, dtype=float))**3))


def softest_mount(make, fem, minimum, low, high):
    """The weakest mount of a family whose lowest eigenfrequency reaches a
    minimum (bisection).

    Parameters
    ----------
    make : callable
        Returns a `LensMount` for a design parameter that stiffens it (a
        blade thickness, a modulus).
    fem : manipulators.ElementFEM
    minimum : number
        Lowest eigenfrequency asked for [Hz].
    low, high : numbers
        Range of the parameter.

    Returns
    -------
    parameter : number
    mount : LensMount
    """

    from scipy.optimize import brentq

    def excess(p):
        return np.log(make(p).eigenfrequencies(fem)[0]/minimum)

    if excess(high) < 0:
        raise ValueError("no mount in this range reaches {:g} Hz".format(minimum))
    p = low if excess(low) >= 0 else brentq(excess, low, high, xtol=1e-6*high)

    return p, make(p)


def tripod_supports(radius, actuator=2.0e4, blade=(40.0, 8.0, 0.8), E=STEEL_E, z=0.0):
    """Actuators and tangential guide blades of a tripod as springs, for
    `LensMount.on_cell()`.

    Parameters
    ----------
    radius : number
        Of the attachment points.
    actuator : number, optional
        Axial stiffness of one actuator with its joints [N/mm].
    blade : (length, width, thickness), optional
        Thin along the axis.
    E : number, optional
    z : number, optional

    Returns
    -------
    list of (point, direction, stiffness)
    """

    L, b, h = blade
    out = []
    for a in _angles(3):
        p = np.array([radius*np.cos(a), radius*np.sin(a), z])
        r, t, ax = np.array([np.cos(a), np.sin(a), 0.0]), np.array([-np.sin(a), np.cos(a), 0.0]), np.eye(3)[2]
        out += [(p, ax, actuator + E*b*h**3/L**3), (p, t, E*b*h/L), (p, r, E*h*b**3/L**3)]

    return out


def pad_dipole(pad, mismatch, glue=0.1, thickness=3.0, E=STEEL_E, glue_shear=EPOXY_E/(2*(1 + EPOXY_NU))):
    """Force dipoles by which a glued metal pad stretches the glass when it
    expands more (Volkersen's shear lag, the glass taken as rigid):

        D = E A e L (1 - tanh(x)/x),  x = b L/2,  b^2 = G/(h t E)

    for a side L of the pad with the section A across it. A small pad on
    soft or thick glue only shears the glue, D ~ G e L^3/(12 h) times the
    other side; a large one pulls with its full stiffness.

    Parameters
    ----------
    pad : (width, height)
        [mm]
    mismatch : number
        Free expansion of the pad less that of the glass (strain).
    glue, thickness : numbers, optional
        Of the glue and of the pad [mm].
    E : number, optional
        Of the pad [N/mm^2].
    glue_shear : number, optional
        Shear modulus of the glue [N/mm^2].

    Returns
    -------
    along, up : numbers [N mm]
        Along the width and the height.
    """

    b = np.sqrt(glue_shear/(glue*thickness*E))
    w, h = pad

    return tuple(E*thickness*other*mismatch*L*(1 - np.tanh(b*L/2)/(b*L/2)) for L, other in ((w, h), (h, w)))


class BondedPad:
    """Local finite element model of the glass under one glued pad, for the
    stress that the coarse model of the whole lens cannot resolve.

    A small block of glass (hexahedra) under a rigid metal pad on an elastic
    glue layer. The layer gets softer over a fillet at its edge, which keeps
    the stress there finite. The pad moves without turning, so moments on
    the pad are left out, and so is the shrinkage of the glue. A quarter of
    the block is enough: the field is even or odd about the two planes
    through the axis of the pad.

    Parameters
    ----------
    pad : (width, height), optional
        [mm]
    glue : number, optional
        Thickness of the layer [mm].
    glue_E, glue_nu, E, nu : numbers, optional
        Of the glue and the glass.
    fillet : number, optional
        Width of the soft edge of the glue [mm].
    cell : number, optional
        Size of the finite elements at the pad [mm].

    Attributes
    ----------
    tension : array (3,) [N/mm^2 per N]
        Largest tension in the glass for a force that pulls the pad off,
        along its width and along its height.
    mesh : skfem.MeshHex
        The quarter block, the pad on the face z = 0.
    points : array (2, n)
        Midpoints x, y of the finite elements on the face z = 0.
    stretch, compression : lists of 3 arrays (n,) [N/mm^2 per N]
        Largest tension and compression there for the three forces. For the two shear forces, the compression in front of
        the pad is the tension at the mirrored place behind it.
    """

    def __init__(self, pad=(12.0, 8.0), glue=0.1, glue_E=EPOXY_E, glue_nu=EPOXY_NU, E=FUSED_SILICA_E,
                 nu=FUSED_SILICA_NU, fillet=0.5, cell=0.5):
        from scipy.sparse.linalg import splu
        from skfem import Basis, BilinearForm, ElementHex1, ElementVector, FacetBasis, LinearForm, MeshHex, asm
        from skfem.models.elasticity import lame_parameters, linear_elasticity

        # a quarter of the block: the field is even or odd about the planes x = 0, y = 0
        def axis(half, end):
            out = half + np.cumsum(cell*1.8**np.arange(1, 30))

            return np.concatenate([np.linspace(0, half, int(np.ceil(half/cell)) + 1), out[out < end - cell], [end]])

        (a, b), size = np.asarray(pad)/2, 1.5*max(pad)
        x, y = axis(a, a + size), axis(b, b + size)
        zs = np.cumsum(cell*0.5*1.6**np.arange(30))
        z = np.concatenate([[0.0], zs[zs < size], [size + cell]])
        mesh = MeshHex.init_tensor(x, y, z)
        e = ElementVector(ElementHex1())
        basis = Basis(mesh, e)
        K = asm(linear_elasticity(*lame_parameters(E, nu)), basis)
        top = FacetBasis(mesh, e, facets=mesh.facets_satisfying(lambda q: np.isclose(q[2], 0.0)))
        # the layer is confined: normal stiffness from the constrained modulus
        kn = glue_E*(1 - glue_nu)/((1 + glue_nu)*(1 - 2*glue_nu))/glue
        ks = glue_E/(2*(1 + glue_nu))/glue

        def weight(q):
            return np.clip((a - np.abs(q[0]))/fillet, 0, 1)*np.clip((b - np.abs(q[1]))/fillet, 0, 1)

        @BilinearForm
        def layer(u, v, w):
            return weight(w.x)*(ks*(u[0]*v[0] + u[1]*v[1]) + kn*u[2]*v[2])

        KK = (K + asm(layer, top)).tocsr()
        held = basis.get_dofs(lambda q: np.isclose(q[2], size + cell)).all()
        planes = [basis.get_dofs(lambda q, i=i: np.isclose(q[i], 0.0)) for i in (0, 1)]
        mu, lam = E/(2*(1 + nu)), E*nu/((1 + nu)*(1 - 2*nu))
        out, self.stretch, self.compression = [], [], []
        for q, k in ((2, kn), (0, ks), (1, ks)):
            @LinearForm
            def pull(v, w):
                return weight(w.x)*k*v[q]

            fixed = [held]
            for i, plane in enumerate(planes):      # odd in the coordinate along the force, even in the other
                odd = [c for c in range(3) if c != i] if i == q else [i]
                fixed += [plane.nodal["u^{}".format(c + 1)] for c in odd]
            free = np.setdiff1d(np.arange(basis.N), np.concatenate(fixed))
            lu = splu(KK[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                      options={"SymmetricMode": True})
            load = asm(pull, top)
            u = np.zeros(basis.N)
            u[free] = lu.solve(load[free])
            area = weight(top.global_coordinates().value)
            force = 4*np.sum(k*area*(1 - top.interpolate(u)[q])*top.dx)
            G = top.interpolate(u).grad
            eps = 0.5*(G + G.transpose(1, 0, 2, 3))
            s = 2*mu*eps + lam*np.trace(eps)*np.eye(3)[:, :, None, None]
            s = np.mean(s, axis=-1).transpose(2, 0, 1)
            e = np.linalg.eigvalsh(s)
            high, low = e[:, -1]/force, -e[:, 0]/force
            if q == 2:          # the unit load pushes along +z into the glass, a pull is the opposite
                high, low = low, high
            self.stretch.append(high)
            self.compression.append(low)
            # a shear force pulls behind the pad what it compresses in front of it
            out.append(high.max() if q == 2 else max(high.max(), low.max()))

        self.pad, self.mesh, self.tension = tuple(pad), mesh, np.array(out)
        self.points = mesh.p[:2, mesh.facets[:, top.find]].mean(axis=1)

    def peak(self, force):
        """Upper bound of the tension in the glass for forces on the pad: the
        peaks of the three directions added.

        Parameters
        ----------
        force : array (..., 3) [N]
            Radial, tangential and axial, as `ShockResponse.pad_forces`.

        Returns
        -------
        number or array [N/mm^2]
        """

        return np.abs(force) @ self.tension


@keyword_options
def plot_mesh(ax, mesh, color="#a9cdf2", marks=(), values=None, *, cmap="viridis", displacement=None, scale=1.0, low=None,
              elev=28.0, azim=-60.0, lw=0.3):
    """Draw the surface of a finite element mesh.

    Parameters
    ----------
    ax : matplotlib axes
        Replaced by three-dimensional axes at the same place.
    mesh : skfem mesh
        Of tetrahedra or hexahedra.
    color : color, optional
    marks : sequence of (function, color), optional
        The boundary facets whose midpoints (x, y, z) fulfil function get
        this color.
    values : array, optional
        One number per vertex or per element, shown as colors instead.
    cmap : str, optional
    displacement : array (3, n_vertices), optional
        Draw the mesh deformed by this, magnified by `scale`.
    scale : number, optional
    low : number, optional
        Value at the lower end of the colors (default: the smallest).
    elev, azim, lw : numbers, optional

    Returns
    -------
    matplotlib 3D axes
    """

    from matplotlib import colormaps
    from matplotlib.colors import Normalize, to_rgba
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig, place = ax.figure, ax.get_subplotspec()
    ax.remove()
    ax = fig.add_subplot(place, projection="3d")
    outside = mesh.boundary_facets()
    facets = mesh.facets[:, outside]
    if len(facets) == 4:        # skfem numbers the corners of a face crosswise or around: sort by angle
        P = mesh.p[:, facets]
        v = P - P.mean(axis=1, keepdims=True)
        n = np.cross(v[:, 0], v[:, 1], axis=0)
        flat = np.linalg.norm(n, axis=0) < 1e-9
        n[:, flat] = np.cross(v[:, 0], v[:, 2], axis=0)[:, flat]
        e1 = v[:, 0]/np.linalg.norm(v[:, 0], axis=0)
        e2 = np.cross(n/np.linalg.norm(n, axis=0), e1, axis=0)
        turn = np.arctan2(np.einsum("ijk,ik->jk", v, e2), np.einsum("ijk,ik->jk", v, e1))
        facets = np.take_along_axis(facets, np.argsort(turn, axis=0), axis=0)
    P = mesh.p[:, facets]
    mid = P.mean(axis=1)
    colors = np.tile(to_rgba(color), (facets.shape[1], 1))
    for inside, c in marks:
        colors[inside(*mid)] = to_rgba(c)
    if values is not None:
        v = np.asarray(values, dtype=float)
        v = v[facets].mean(axis=0) if len(v) == mesh.p.shape[1] else v[mesh.f2t[0, outside]]
        colors = colormaps[cmap](Normalize(vmin=low)(v))
    shown = mesh.p if displacement is None else mesh.p + scale*np.asarray(displacement)
    P = shown[:, facets]
    ax.add_collection3d(Poly3DCollection(P.transpose(2, 1, 0), facecolors=colors, edgecolors="0.25", linewidths=lw))
    first, last = np.minimum(mesh.p, shown).min(axis=1), np.maximum(mesh.p, shown).max(axis=1)
    ax.set_xlim(first[0], last[0])
    ax.set_ylim(first[1], last[1])
    ax.set_zlim(last[2], first[2])        # z along the light, downwards
    size = last - first
    ax.set_box_aspect(size, zoom=1.65*size.max()/np.linalg.norm(size))
    ax.patch.set_visible(False)
    ax.view_init(elev, azim)
    ax.axis("off")

    return ax


def _angles(n, first=np.pi/2):
    return first + 2*np.pi*np.arange(n)/n


def clamped_ring(n=48, stiffness=1e5):
    """A lens clamped all around its rim, practically rigid.

    Parameters
    ----------
    n : int, optional
        Number of pads (48: every rim node of the default mesh).
    stiffness : number, optional
        Of every pad in all directions [N/mm].

    Returns
    -------
    LensMount
    """

    return LensMount("clamped ring", _angles(n), np.full((n, 3), float(stiffness)), 1e-3)


def three_bipods(length=30.0, diameter=2.0, spread_deg=30.0, E=STEEL_E):
    """Three bipods of thin round struts in the tangential plane.

    A strut carries k = E A/L along its length; two of them at +-spread
    give 2 k cos^2 along the axis and 2 k sin^2 along the tangent. Along the
    radius they only bend, 2 x 12 E I/L^3.

    Parameters
    ----------
    length, diameter : numbers, optional
        Of the struts.
    spread_deg : number, optional
        Angle of the struts against the axis.
    E : number, optional

    Returns
    -------
    LensMount
    """

    k = E*np.pi*diameter**2/4/length
    bend = 12*E*np.pi*diameter**4/64/length**3
    c, s = np.cos(np.deg2rad(spread_deg)), np.sin(np.deg2rad(spread_deg))

    return LensMount("three bipods", _angles(3), np.tile([2*bend, 2*k*s**2, 2*k*c**2], (3, 1)),
                     np.deg2rad(8.0))


def blade_ring(n=24, length=20.0, width=6.0, thickness=0.5, E=STEEL_E):
    """Many axial blades around the rim, glued to the glass, thin along the
    radius.

    Parameters
    ----------
    n : int, optional
    length, width, thickness : numbers, optional
        Along the axis, along the tangent and along the radius.
    E : number, optional

    Returns
    -------
    LensMount
    """

    k = [E*width*thickness**3/length**3, E*thickness*width**3/length**3, E*width*thickness/length]

    return LensMount("ring of {} blades".format(n), _angles(n), np.tile(k, (n, 1)), 1e-3,
                     pad=(width, 8.0))


def athermal_gap(rim, cell_cte=STEEL_CTE, lens_cte=FUSED_SILICA_CTE, bond_cte=SILICONE_CTE):
    """Thickness of an elastomer ring that lets lens and cell expand without
    radial stress: h (a_bond - a_cell) = rim (a_cell - a_lens).

    The free expansion of the elastomer is used. A bond that is long
    against its thickness is confined and expands up to about three times
    as much along the radius, so the gap of a real design is thinner.

    Parameters
    ----------
    rim : number
        Radius of the lens.
    cell_cte, lens_cte, bond_cte : numbers, optional

    Returns
    -------
    number
    """

    return rim*(cell_cte - lens_cte)/(bond_cte - cell_cte)


def elastomer_ring(rim, height=15.0, gap=None, E=2.0, n=48, cell_cte=STEEL_CTE, bond_cte=SILICONE_CTE):
    """A ring of silicone between lens and cell.

    Shear stiffness G A/h along tangent and axis; along the radius the
    nearly incompressible strip has the modulus 4/3 E (1 + S^2) with the
    shape factor S = height/(2 h).

    Parameters
    ----------
    rim : number
    height : number, optional
        Axial length of the bond.
    gap : number, optional
        Thickness h (default: `athermal_gap()`).
    E : number, optional
        Young's modulus of the elastomer [MPa].
    n : int, optional
    cell_cte, bond_cte : numbers, optional

    Returns
    -------
    LensMount
    """

    h = athermal_gap(rim, cell_cte, bond_cte=bond_cte) if gap is None else gap
    A = 2*np.pi*rim*height/n
    kr = 4/3*E*(1 + (height/(2*h))**2)*A/h
    ks = E/3*A/h

    # the cell wall moves with its own radius rim + h, the bond grows inwards
    return LensMount("elastomer ring", _angles(n), np.tile([kr, ks, ks], (n, 1)), 1e-3,
                     gap_expansion=h*(bond_cte - cell_cte), pad=(2*np.pi*rim/n, height), damping=0.1)


def seats_and_springs(n_springs=24, share=0.9, seat=(140.0, 2.0e4, 5.0e4), spring=(0.1, 0.1, 1.0)):
    """Three seats that define the position, and soft preloaded springs that
    carry a share of the weight.

    Parameters
    ----------
    n_springs : int, optional
    share : number, optional
        Fraction of the weight on the springs.
    seat, spring : 3 numbers, optional
        Radial, tangential and axial stiffness [N/mm].

    Returns
    -------
    LensMount
    """

    k = np.vstack([np.tile(seat, (3, 1)), np.tile(spring, (n_springs, 1))]).astype(float)
    # the springs between the seats, also at the seats, all around the rim
    a = np.concatenate([_angles(3), _angles(n_springs)])
    relief = np.concatenate([np.zeros(3), np.full(n_springs, share/n_springs)])

    return LensMount("three seats, soft springs", a, k, np.deg2rad(8.0), relief=relief)


class CellRing(ElementFEM):
    """Finite element model of the metal ring that holds the mount.

    Parameters
    ----------
    inner, outer : numbers
        Radii.
    height : number
        Axial height.
    E, nu, rho : numbers, optional
    n : int, optional
        Nodes around the ring (a multiple of 24).
    """

    def __init__(self, inner, outer, height, E=STEEL_E, nu=STEEL_NU, rho=STEEL_RHO, n=48):
        from .manipulators import _extrude

        a = 2*np.pi*np.arange(n)/n
        radii = np.linspace(inner, outer, 3)
        xy = np.hstack([r*np.vstack([np.cos(a), np.sin(a)]) for r in radii])
        i, j = np.arange(n), (np.arange(n) + 1) % n
        tris = []
        for k in range(len(radii) - 1):
            p, q, r, s = k*n + i, k*n + j, (k + 1)*n + i, (k + 1)*n + j
            tris += [np.vstack([p, r, s]), np.vstack([p, s, q])]
        nv = xy.shape[1]
        self.inner = inner
        self._setup(*_extrude(xy, np.hstack(tris), np.zeros(nv), np.full(nv, float(height)), 2),
                    rim=outer, E=E, nu=nu, rho=rho)

    def motion_at(self, deformation, angles):
        """Displacement of the inner wall, averaged over the height.

        Parameters
        ----------
        deformation : manipulators.ElementDeformation
        angles : array

        Returns
        -------
        array (N, 3)
            Radial, tangential and axial displacement.
        """

        p, U = self.mesh.p, deformation.U
        wall = np.abs(np.hypot(p[0], p[1]) - self.inner) < 1e-6*self.inner
        phi = np.arctan2(p[1, wall], p[0, wall])
        c, s = np.cos(phi), np.sin(phi)
        ux, uy, uz = U[:, wall]
        parts = np.vstack([c*ux + s*uy, -s*ux + c*uy, uz])
        key = np.round(phi*1e6).astype(int)
        _, idx, inv = np.unique(key, return_index=True, return_inverse=True)
        mean = np.array([np.bincount(inv, q)/np.bincount(inv) for q in parts])

        return np.array([np.interp(angles, phi[idx], q, period=2*np.pi) for q in mean]).T

    def tripod_load(self, stroke, blade=(40.0, 8.0, 0.8), angles_deg=(90.0, 210.0, 330.0), offset_deg=40.0):
        """The ring pushed by the three actuators of a tripod against its
        guide blades (`manipulators.tripod_cell_model()`).

        Parameters
        ----------
        stroke : 3 numbers
            Axial strokes of the actuators; each blade is taken to bend by
            the stroke of the actuator next to it.
        blade : (length, width, thickness), optional
            Of the guide blades, clamped at both ends: 12 E I/L^3.
        angles_deg : 3 numbers, optional
        offset_deg : number, optional
            Azimuth of each blade behind its actuator.

        Returns
        -------
        manipulators.ElementDeformation
            The elastic deformation of the ring; its rigid motion is
            the wanted one and left out.
        """

        L, b, h = blade
        F = self.E*b*h**3/L**3*np.asarray(stroke, dtype=float)
        supports = [(np.deg2rad(a), "z", 1e-3, "back") for a in angles_deg]
        # the actuators are the supports, the blades pull back
        loads = [(np.deg2rad(a + offset_deg), (0.0, 0.0, -f), np.deg2rad(8.0)) for a, f in zip(angles_deg, F)]

        return self.solve(forces=loads, supports=supports)

    def lateral_load(self, stroke, rod=(30.0, 1.8)):
        """The ring pushed along x by one actuator against four rods at 45,
        135, 225 and 315 degrees (`manipulators.lateral_stage_model()`).

        Parameters
        ----------
        stroke : number
        rod : (length, diameter), optional
            Of the rods, clamped at both ends.

        Returns
        -------
        manipulators.ElementDeformation
        """

        L, d = rod
        F = 4*12*self.E*np.pi*d**4/64/L**3*stroke
        loads = [(np.pi, (F, 0.0, 0.0), 1e-3)]
        loads += [(np.deg2rad(a), (-F/4, 0.0, 0.0), 1e-3) for a in (45.0, 135.0, 225.0, 315.0)]

        return self.solve(forces=loads)

    def weight_load(self, load, angles_deg=(90.0, 210.0, 330.0)):
        """The ring lying on three points with its own weight and that of
        the lens, spread evenly.

        Parameters
        ----------
        load : number
            Weight of the lens [N].
        angles_deg : 3 numbers, optional

        Returns
        -------
        manipulators.ElementDeformation
        """

        a = _angles(24)

        return self.solve(gravity=(0, 0, 1), forces=[(q, (0, 0, load/24), 1e-3) for q in a],
                          supports=[(np.deg2rad(q), "z", 1e-3, "back") for q in angles_deg])


# --- CAD: schematic mounts around a lens ------------------------------------------------------

def mount_model(kind, R1, R2, thickness, rim):
    """Schematic CAD model of a mount (build123d), for `cad.plot_shaded()`.

    Parameters
    ----------
    kind : {"bipods", "blades", "elastomer", "seats"}
    R1, R2, thickness, rim : numbers
        The lens (front vertex at z = 0).

    Returns
    -------
    dict
        build123d shapes: "lens", "cell" and "springs" (list), "elastomer"
        or "seats" (list).
    """

    import build123d as bd

    from .manipulators import _cylinder_between, _lens_solid, _ring, _sag_function

    r = np.array(float(rim))
    z0 = float(_sag_function(R1)(r))
    z1 = float(thickness + _sag_function(R2)(r))
    zm = 0.5*(z0 + z1)
    out = {"lens": _lens_solid(R1, R2, thickness, rim)}
    if kind == "bipods":
        out["springs"], out["pads"] = [], []
        for a in _angles(3):
            e, t = np.array([np.cos(a), np.sin(a), 0.0]), np.array([-np.sin(a), np.cos(a), 0.0])
            top = (rim + 3.0)*e + [0, 0, zm]
            out["pads"].append(bd.Pos(*((rim + 2.0)*e + [0, 0, zm]))*bd.Rot(0, 0, np.degrees(a))*bd.Box(5.0, 12.0, 8.0))
            for q in (-1, 1):
                out["springs"].append(_cylinder_between(top + q*3.0*t, top + q*20.0*t + [0, 0, -30.0], 1.3))
        out["cell"] = _ring(rim - 3.0, rim + 12.0, zm - 36.0, zm - 30.0)
    elif kind == "blades":
        out["springs"] = [bd.Rot(0, 0, np.degrees(a))*bd.Pos(rim + 0.6, 0, zm - 8.0)*bd.Box(0.9, 6.0, 24.0)
                          for a in _angles(24)]
        out["cell"] = _ring(rim, rim + 14.0, zm - 26.0, zm - 18.0)
    elif kind == "elastomer":
        out["elastomer"] = _ring(rim, rim + 5.0, zm - 6.0, zm + 6.0)
        out["cell"] = _ring(rim + 5.0, rim + 14.0, zm - 9.0, zm + 9.0)
    elif kind == "seats":
        out["cell"] = _ring(rim - 6.0, rim + 14.0, z1 + 10.0, z1 + 16.0)
        out["seats"] = [bd.Rot(0, 0, np.degrees(a))*bd.Pos(rim - 3.0, 0, z1 + 5.0)*bd.Box(6.0, 12.0, 10.0)
                        for a in _angles(3)]
        out["springs"] = [_cylinder_between((*((rim - 3.0)*np.array([np.cos(a), np.sin(a)])), z1),
                                            (*((rim - 3.0)*np.array([np.cos(a), np.sin(a)])), z1 + 10.0), 1.6)
                          for i, a in enumerate(_angles(24)) if i % 8]
    else:
        raise ValueError("unknown kind: {!r}".format(kind))

    return out
