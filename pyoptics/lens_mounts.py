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

The springs act on the mean displacement of a pad, so bending moments at
the pads and friction in contacts are left out, and linear elasticity has
no gaps that open.

Notebook 419 (lens mounts and manipulators). Units: mm, N, MPa, t, s.

References
----------
P. R. Yoder and D. Vukobratovich, "Opto-Mechanical Systems Design", 4th
ed., CRC Press (2015) (elastomeric and flexure mounts, kinematic supports).

D. Vukobratovich and R. M. Richard, "Flexure mounts for high-resolution
optical elements", Proc. SPIE 959, 18-36 (1988).
"""

from dataclasses import dataclass

import numpy as np

from .manipulators import ElementFEM, GRAVITY


STEEL_E, STEEL_NU, STEEL_RHO = 200.0e3, 0.29, 7.9e-9
STEEL_CTE = 16.0e-6          # austenitic stainless steel [1/K]
INVAR_CTE = 1.3e-6
FUSED_SILICA_CTE = 0.51e-6
SILICONE_CTE = 250.0e-6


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
    pad_area : number, optional
        Contact area of a pad [mm^2], for the mean stress.
    """

    name: str
    angles: np.ndarray
    stiffness: np.ndarray
    width: float
    gap_expansion: float = 0.0
    relief: object = None
    pad_area: float = 25.0

    def total_stiffness(self):
        """Stiffness against a rigid motion of the lens.

        Returns
        -------
        lateral, axial : numbers [N/mm]
        """

        k = self.stiffness

        return 0.5*(k[:, 0] + k[:, 1]).sum(), k[:, 2].sum()

    def eigenfrequencies(self, mass):
        """Lowest eigenfrequencies of the rigid lens on its mount.

        Parameters
        ----------
        mass : number [t]

        Returns
        -------
        lateral, axial : numbers [Hz]
        """

        return tuple(np.sqrt(k/mass)/(2*np.pi) for k in self.total_stiffness())

    def deform(self, fem, gravity=None, base=None, temperature=0.0, cell_cte=STEEL_CTE,
               lens_cte=FUSED_SILICA_CTE):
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
        out = fem.solve(springs=[(a, k, q, self.width) for a, k, q in zip(self.angles, self.stiffness, d)],
                        gravity=gravity)
        forces = []
        for a, k, q in zip(self.angles, self.stiffness, d):
            u = out.U[:, fem.rim_pad(a, self.width)].mean(axis=1)
            c, s = np.cos(a), np.sin(a)
            forces.append(k*(q - [c*u[0] + s*u[1], -s*u[0] + c*u[1], u[2]]))
        out.pad_forces = np.array(forces)

        return out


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

    return LensMount("ring of {} blades".format(n), _angles(n), np.tile(k, (n, 1)), 1e-3)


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
                     gap_expansion=h*(bond_cte - cell_cte), pad_area=A)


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
