"""Lens manipulators: the kinematics of moving lens elements, what the
motions do to the wavefront, the errors of real mechanisms, and elements
that are bent instead of moved.

A manipulator moves an element of a finished lens to correct the errors
that are left after assembly (or that appear later, from lens heating or
a change of air pressure). This module covers the chain from the actuator
to the wavefront:

- **Kinematics.** `StrutMechanism` is a platform driven by N actuators
  (struts) that each change one length along a fixed direction: three
  axial actuators at 120 degrees (`StrutMechanism.tripod()`: focus shift
  and tip/tilt), two or three radial ones in the plane
  (`StrutMechanism.lateral()`: decentre), six legs of a hexapod or three
  bipods (`StrutMechanism.hexapod()`, `StrutMechanism.bipods()`: all six
  rigid body motions). Its `jacobian()` maps the small rigid body motion
  (x, y, z, rx, ry, rz) to the actuator strokes, `motion()` inverts it, and
  `singular_values()` says how well conditioned the mechanism is.
  `rigid_displacement()` moves points with a small rigid body motion.
- **Guides.** `parallel_spring_guide()`: the parasitic motion of a
  parallelogram of two leaf springs (the axial shortening 3s^2/(5L) and
  the tilt from unequal springs) and its stiffness;
  `tangential_blade_parasitics()`: the same for the three blades of a
  tripod, which mostly turn the lens about its axis;
  `quantize_strokes()` rounds actuator strokes to a step size.
- **Optics.** `move_element()` applies one rigid body motion to an element
  of a `raytrace.System` (tilts about any pivot on the axis, e.g. the
  centre of curvature of one of its surfaces), `element_jacobian()` gives
  the Fringe Zernike coefficients per unit motion over the field.
- **Non-rigid manipulators.** `alvarez_power()` and
  `alvarez_thickness()`: two cubic plates shifted against each other make
  a lens of variable power; `astigmatism_pair()`: two astigmatic plates
  turned against each other give astigmatism of any size and orientation.
  `ElementFEM` (needs scikit-fem, ``pip install pyoptics[fem]``) computes
  the elastic deformation of a lens element under rim forces, supports and
  gravity with tetrahedral finite elements, fits Zernikes to the
  deformation of its two surfaces, and `deformed_system()` puts the
  deformation into the ray trace.
- **CAD.** `tripod_cell_model()`, `lateral_stage_model()` and
  `hexapod_model()` build schematic build123d solids of the three classical
  mounts around a lens (needs build123d, ``pip install pyoptics[cad]``),
  to be drawn with `cad.plot_shaded()` or written to STEP.

Choosing manipulators from the tolerances of a lens is done with
`tolerancing.ToleranceAnalysis` (compensators `lens_optimization.AirSpace`,
`tolerancing.LateralShift`, `tolerancing.ElementTilt`);
`greedy_selection()` adds manipulators one by one under a cost (e.g. the
number of actuators). Notebook 470 (lens manipulators) uses all of it.

Units: lengths in the units of the lens (mm), angles in radians, forces
in N, moduli in N/mm^2 (MPa), densities in t/mm^3 (so that
mm, N, MPa and s are consistent).

References
----------
P. R. Yoder and D. Vukobratovich, "Opto-Mechanical Systems Design", 4th
ed., CRC Press (2015) (mounts, flexures, adjustment).

S. T. Smith, "Flexures: Elements of Elastic Mechanisms", Gordon and Breach
(2000) (leaf spring guides, parasitic motion).

D. Stewart, "A platform with six degrees of freedom", Proc. Inst. Mech.
Eng. 180, 371-386 (1965).

L. W. Alvarez, "Two-element variable-power spherical lens", US patent
3,305,294 (1967).

H. H. Hopkins and H. J. Tiziani, "A theoretical and experimental study of
lens centring errors and their influence on optical image quality", Br. J.
Appl. Phys. 17, 33-54 (1966).
"""

from functools import cached_property

import numpy as np

from .bases import fringe_zernike
from .utils import keyword_options


DOFS = ("x", "y", "z", "rx", "ry", "rz")

FUSED_SILICA_E = 73.0e3       # Young's modulus [N/mm^2]
FUSED_SILICA_NU = 0.17        # Poisson's ratio
FUSED_SILICA_RHO = 2.20e-9    # density [t/mm^3]
FUSED_SILICA_CTE = 0.51e-6    # thermal expansion [1/K]
FUSED_SILICA_KAPPA = 1.38     # thermal conductivity [W/(m K)]
FUSED_SILICA_STRESS_OPTIC = 3.5e-6   # stress-optical coefficient, visible light [mm^2/N]
# change of the index by a stress along and across the polarization [mm^2/N], from the
# strain-optical constants p11 = 0.121, p12 = 0.270 (Primak and Post, 1959)
FUSED_SILICA_STRESS_INDEX = (-0.65e-6, -4.2e-6)
GRAVITY = 9810.0              # [mm/s^2]


# --- rigid body kinematics ------------------------------------------------------

def rigid_displacement(points, motion):
    """Displacement of points by a small rigid body motion, u = t + theta x p.

    Parameters
    ----------
    points : array (..., 3)
    motion : 6 numbers
        (x, y, z, rx, ry, rz): translation and small rotation angles about
        the axes through the origin.

    Returns
    -------
    array (..., 3)
    """

    m = np.asarray(motion, dtype=float)

    return m[:3] + np.cross(m[3:], np.asarray(points, dtype=float))


class StrutMechanism:
    """A rigid platform moved by N actuators, each changing a length along
    a direction that is fixed to first order (struts, legs, axial pushers).

    The stroke of actuator i for a small rigid body motion (t, theta) of the
    platform is the displacement of its attachment point p_i along its
    direction n_i: ``l_i = n_i . (t + theta x p_i) = [n_i, p_i x n_i] . (t,
    theta)``. With fewer than six actuators the other motions are blocked by
    guides (flexures) and ``dofs`` names the motions the actuators drive.

    Parameters
    ----------
    points : array (N, 3)
        Attachment points on the platform (relative to its reference point,
        e.g. the vertex of the lens or its centre of mass).
    directions : array (N, 3)
        Directions of the actuators (normalized here).
    dofs : sequence of str, optional
        The motions driven, a subset of `DOFS` (default: all six).
    base : array (N, 3), optional
        The other ends of the struts, for drawings only.
    """

    def __init__(self, points, directions, dofs=DOFS, base=None):
        self.points = np.atleast_2d(np.asarray(points, dtype=float))
        d = np.atleast_2d(np.asarray(directions, dtype=float))
        self.directions = d/np.linalg.norm(d, axis=1, keepdims=True)
        unknown = set(dofs) - set(DOFS)
        if unknown:
            raise ValueError("unknown degrees of freedom: {}".format(sorted(unknown)))
        self.dofs = tuple(dofs)
        self.base = None if base is None else np.atleast_2d(np.asarray(base, dtype=float))

    @property
    def n_actuators(self):
        """Number of actuators."""

        return len(self.points)

    def full_jacobian(self):
        """Strokes per unit motion for all six rigid body motions.

        Returns
        -------
        array (N, 6)
            Columns in the order of `DOFS`.
        """

        return np.hstack([self.directions, np.cross(self.points, self.directions)])

    def jacobian(self):
        """Strokes per unit motion of the driven motions.

        Returns
        -------
        array (N, len(dofs))
        """

        idx = [DOFS.index(d) for d in self.dofs]

        return self.full_jacobian()[:, idx]

    def strokes(self, motion):
        """Actuator strokes for a motion of the driven degrees of freedom.

        Parameters
        ----------
        motion : sequence or dict
            Values in the order of ``dofs``, or {dof: value}.

        Returns
        -------
        array (N,)
        """

        if isinstance(motion, dict):
            unknown = set(motion) - set(self.dofs)
            if unknown:
                raise ValueError("not driven by this mechanism: {}".format(sorted(unknown)))
            motion = [motion.get(d, 0.0) for d in self.dofs]

        return self.jacobian() @ np.asarray(motion, dtype=float)

    def motion(self, strokes):
        """Motion of the driven degrees of freedom produced by actuator
        strokes (least squares if there are more actuators than motions,
        as in a redundant mechanism).

        Parameters
        ----------
        strokes : array (N,)

        Returns
        -------
        array (len(dofs),)
        """

        return np.linalg.lstsq(self.jacobian(), np.asarray(strokes, dtype=float), rcond=None)[0]

    def singular_values(self):
        """Singular values of the Jacobian (strokes per unit motion); their
        ratio is the condition number, a zero one a motion the actuators
        cannot drive or cannot hold.

        Returns
        -------
        array
        """

        return np.linalg.svd(self.jacobian(), compute_uv=False)

    @classmethod
    def tripod(cls, radius, angles_deg=(90.0, 210.0, 330.0), z=0.0):
        """Three axial actuators on a circle: focus shift z and tip/tilt rx,
        ry; x, y and rz are held by flexures.

        Parameters
        ----------
        radius : number
        angles_deg : 3 numbers, optional
            Azimuths of the actuators (counterclockwise from x).
        z : number, optional
            Axial position of the attachment points.

        Returns
        -------
        StrutMechanism
        """

        a = np.deg2rad(angles_deg)
        p = np.column_stack([radius*np.cos(a), radius*np.sin(a), np.full_like(a, z)])

        return cls(p, np.tile([0.0, 0.0, 1.0], (len(a), 1)), dofs=("z", "rx", "ry"),
                   base=p - [0.0, 0.0, 0.2*radius])

    @classmethod
    def lateral(cls, radius, angles_deg=(0.0, 90.0), z=0.0):
        """Actuators pushing radially in the plane at the rim: decentre x, y
        (z, tip/tilt and rz held by a parallel spring guide).

        Parameters
        ----------
        radius : number
            Radius of the attachment points.
        angles_deg : sequence, optional
            Azimuths of the actuators: two at 90 degrees, or three at 120
            degrees (redundant).
        z : number, optional

        Returns
        -------
        StrutMechanism
        """

        a = np.deg2rad(angles_deg)
        p = np.column_stack([radius*np.cos(a), radius*np.sin(a), np.full_like(a, z)])
        n = np.column_stack([np.cos(a), np.sin(a), np.zeros_like(a)])

        return cls(p, n, dofs=("x", "y"), base=p*1.3)

    @classmethod
    def hexapod(cls, base_radius, platform_radius, height, base_gap_deg=20.0,
                platform_gap_deg=20.0, z=0.0):
        """Six legs (a Stewart-Gough platform): pairs of base joints at
        0, 120, 240 degrees +- base_gap/2, pairs of platform joints at
        60, 180, 300 degrees +- platform_gap/2, each leg from a base joint to
        the nearest platform joint of the neighbouring pair. If the joints
        of both ends had the same azimuths (gaps adding up to 120 degrees),
        the legs would lie in planes through the axis and the platform could
        turn about it: a singular mechanism.

        Parameters
        ----------
        base_radius, platform_radius : numbers
        height : number
            Axial distance of the platform joints above the base joints.
        base_gap_deg, platform_gap_deg : numbers, optional
            Angular spacing of the joints of a pair.
        z : number, optional
            Axial position of the platform joints relative to the platform's
            reference point.

        Returns
        -------
        StrutMechanism
        """

        hb, hp = np.deg2rad(base_gap_deg)/2, np.deg2rad(platform_gap_deg)/2
        base, plat = [], []
        for k in range(3):
            c = np.deg2rad(120.0*k)
            for s in (-1, 1):
                ab = c + s*hb
                ap = c + s*(np.deg2rad(60.0) - hp)
                base.append([base_radius*np.cos(ab), base_radius*np.sin(ab), z - height])
                plat.append([platform_radius*np.cos(ap), platform_radius*np.sin(ap), z])
        base, plat = np.array(base), np.array(plat)

        return cls(plat, plat - base, base=base)

    @classmethod
    def bipods(cls, radius, height, spread_deg=30.0, angles_deg=(90.0, 210.0, 330.0), z=0.0):
        """Three bipods (pairs of struts in the tangential plane, meeting at
        one point on the rim): the kinematic mount of a mirror or lens,
        six struts for six rigid body motions.

        Parameters
        ----------
        radius : number
            Radius of the apexes.
        height : number
            Axial length of the struts below the apex.
        spread_deg : number, optional
            Angle of each strut against the axis, in the tangential plane.
        angles_deg : 3 numbers, optional
            Azimuths of the bipods.
        z : number, optional

        Returns
        -------
        StrutMechanism
        """

        sp = np.deg2rad(spread_deg)
        pts, dirs, base = [], [], []
        for a in np.deg2rad(angles_deg):
            p = np.array([radius*np.cos(a), radius*np.sin(a), z])
            t = np.array([-np.sin(a), np.cos(a), 0.0])
            for s in (-1, 1):
                d = np.array([0.0, 0.0, 1.0])*np.cos(sp) + s*t*np.sin(sp)
                pts.append(p)
                dirs.append(d)
                base.append(p - height/np.cos(sp)*d)

        return cls(np.array(pts), np.array(dirs), base=np.array(base))


# --- guides and actuators -------------------------------------------------------------

def parallel_spring_guide(length, deflection, length_mismatch=0.0, spacing=None, E=None,
                          width=None, thickness=None):
    """Parasitic motion and stiffness of a parallel leaf spring guide.

    Two equal leaf springs (clamped at both ends) form a parallelogram that
    lets the platform move by s across the springs. Each spring bends in an
    S shape and its projected length shortens by 3 s^2/(5 L) (a rigid link
    with pivots would shorten by s^2/(2 L)); the platform follows, along the
    springs. Springs of unequal length shorten unequally, and the platform
    turns by the difference over their spacing.

    Parameters
    ----------
    length : number
        Free length L of the springs.
    deflection : number or array
        Stroke s.
    length_mismatch : number, optional
        Difference of the free lengths of the two springs.
    spacing : number, optional
        Distance between the springs (needed for the rotation).
    E, width, thickness : numbers, optional
        Young's modulus, width and thickness of each spring, for the
        stiffness.

    Returns
    -------
    dict
        "shortening": parasitic motion along the springs,
        "rotation": parasitic rotation (0 without spacing),
        "stiffness": force per stroke of the pair, 2 E b h^3 / L^3 (None
        without E, width and thickness).
    """

    s = np.asarray(deflection, dtype=float)
    shortening = 0.6*s**2/length
    rotation = 0.0
    if spacing is not None and length_mismatch:
        rotation = 0.6*s**2*(1/length - 1/(length + length_mismatch))/spacing
    stiffness = None
    if E is not None and width is not None and thickness is not None:
        stiffness = 2*E*width*thickness**3/length**3

    return {"shortening": shortening, "rotation": rotation, "stiffness": stiffness}


def tangential_blade_parasitics(strokes, length, radius, angles_deg=(90.0, 210.0, 330.0)):
    """Parasitic motion of a ring on three tangential blades (the guide of
    an axial tripod).

    A blade whose end moves by s along the axis shortens by 3 s^2/(5 L)
    and pulls the ring along its length, i.e. tangentially. Equal strokes
    therefore turn the ring about its axis, which does nothing to a
    rotationally symmetric lens; only unequal strokes (a tilt) decentre it.

    Parameters
    ----------
    strokes : 3 numbers
        Axial motion of the ring at the blades.
    length : number
        Free length of the blades.
    radius : number
        Radius of the circle on which the blades touch the ring.
    angles_deg : 3 numbers, optional
        Azimuths of the attachments, 120 degrees apart.

    Returns
    -------
    x, y : numbers
        Decentre.
    rz : number
        Rotation about the axis [rad].
    """

    pull = 0.6*np.asarray(strokes, dtype=float)**2/length
    a = np.deg2rad(angles_deg)
    A = np.column_stack([-np.sin(a), np.cos(a), np.full(3, float(radius))])
    x, y, rz = np.linalg.solve(A, pull)

    return x, y, rz


def quantize_strokes(strokes, step):
    """Round actuator strokes to multiples of the step size (resolution).

    Parameters
    ----------
    strokes : array
    step : number
        Step size; 0 leaves the strokes as they are.

    Returns
    -------
    array
    """

    strokes = np.asarray(strokes, dtype=float)
    if step == 0:
        return strokes

    return step*np.round(strokes/step)


# --- optics: rigid body motions of elements ----------------------------------------------

MOTIONS = ("z", "x", "y", "rx", "ry")


def move_element(system, first, last, dof, value, pivot=None):
    """Move an element (surfaces first...last) of a lens as a rigid body, in
    place.

    Parameters
    ----------
    system : raytrace.System
    first, last : int
    dof : {"z", "x", "y", "rx", "ry"}
        Axial shift (the gaps in front and behind change, the rest of the
        lens stays), decentre, or tilt about the x or y axis through a pivot
        on the axis. With a positive rx the points behind the pivot move
        towards -y.
    value : number
        Shift in length units or angle in radians.
    pivot : number, optional
        Tilts only: axial position of the pivot behind the first vertex
        (default: midway between the first and the last vertex; the radius
        of the first surface puts it into its centre of curvature).

    Returns
    -------
    raytrace.System
        The same system.
    """

    from .tolerancing import _tilt_element

    if dof == "z":
        if first == 0:
            if not system.infinite_object:
                system.object_distance += value
        else:
            system.surfaces[first - 1].thickness += value
        system.surfaces[last].thickness -= value
    elif dof in ("x", "y"):
        k = 0 if dof == "x" else 1
        for i in range(first, last + 1):
            d = list(system.surfaces[i].decenter)
            d[k] += value
            system.surfaces[i].decenter = tuple(d)
    elif dof in ("rx", "ry"):
        _tilt_element(system, first, last, value, dof[1], pivot)
    else:
        raise ValueError("dof must be one of {}".format(MOTIONS))

    return system


def element_jacobian(system, first, last, fields, dofs=("z", "y", "rx"), steps=None, pivot=None,
                     n_terms=16, N=32):
    """Fringe Zernike coefficients of the wavefront per unit motion of an
    element, over the field (central differences of full traces).

    Parameters
    ----------
    system : raytrace.System
    first, last : int
        Surfaces of the element.
    fields : sequence
        Field points as fractions of the maximum field: numbers (y) or
        pairs (x, y).
    dofs : sequence of str, optional
        Motions, see `move_element()`.
    steps : sequence, optional
        Finite difference steps (default 1e-3 length units for shifts,
        1e-5 rad for tilts).
    pivot : number, optional
        Pivot of the tilts, see `move_element()`.
    n_terms : int, optional
        Number of Fringe Zernikes.
    N : int, optional
        Pupil samples across, see `raytrace.System.opd()`.

    Returns
    -------
    array (len(dofs), len(fields), n_terms)
        Waves per length unit (shifts) or per radian (tilts).
    """

    if steps is None:
        steps = [1e-5 if d.startswith("r") else 1e-3 for d in dofs]
    pts = []
    for f in fields:
        if np.ndim(f) == 0:
            pts.append(float(f)*system.max_field)
        else:
            pts.append((f[0]*system.max_field, f[1]*system.max_field))
    out = np.zeros((len(dofs), len(pts), n_terms))
    for i, (d, h) in enumerate(zip(dofs, steps)):
        sp = move_element(system.copy(), first, last, d, h, pivot)
        sm = move_element(system.copy(), first, last, d, -h, pivot)
        for j, f in enumerate(pts):
            out[i, j] = (sp.zernike(f, n_terms, N) - sm.zernike(f, n_terms, N))/(2*h)

    return out


# --- non-rigid manipulators: Alvarez plates and rotating astigmatic plates -----------------

def alvarez_thickness(x, y, A, shift):
    """Combined thickness profile of an Alvarez pair.

    Plate 1 has the thickness A (x y^2 + x^3/3) (plus a constant), plate 2
    the opposite profile; shifting them by +shift and -shift along x gives
    t(x - d, y) - t(x + d, y) = -2 A d (x^2 + y^2) - 2 A d^3/3: a thin lens
    whose power is linear in the shift, with no other aberration (for thin
    plates in contact).

    Parameters
    ----------
    x, y : arrays
    A : number
        Cubic coefficient (1/length^2).
    shift : number
        Shift d of each plate (they move in opposite directions).

    Returns
    -------
    array
        Thickness difference relative to the centred plates.
    """

    def t(u, v):
        return A*(u*v**2 + u**3/3)

    return t(x - shift, y) - t(x + shift, y)


def alvarez_power(A, shift, n):
    """Power of an Alvarez pair (thin plates in contact).

    Parameters
    ----------
    A : number
        Cubic coefficient of the plates (1/length^2).
    shift : number
        Shift of each plate.
    n : number
        Refractive index.

    Returns
    -------
    number
        Power 1/f = 4 (n - 1) A d.
    """

    return 4*(n - 1)*A*shift


def astigmatism_pair(amplitude, angle1, angle2):
    """Astigmatism of two plates with the same astigmatic profile, turned
    about the axis to angle1 and angle2.

    Each plate adds amplitude * Z5 turned by its angle; astigmatism is a
    spin-2 quantity, so the sum is a e^{2i angle1} + a e^{2i angle2} =
    2a cos(angle1 - angle2) e^{i (angle1 + angle2)}: turning the plates
    against each other sets the size, turning both together the
    orientation.

    Parameters
    ----------
    amplitude : number
        Z5 coefficient of one plate at angle 0.
    angle1, angle2 : numbers or arrays
        Angles of the plates in radians.

    Returns
    -------
    z5, z6 : numbers or arrays
        Fringe Z5 (r^2 cos 2 phi) and Z6 (r^2 sin 2 phi) coefficients.
    """

    c = amplitude*(np.exp(2j*np.asarray(angle1)) + np.exp(2j*np.asarray(angle2)))

    return c.real, c.imag


# --- choosing manipulators ---------------------------------------------------------------

def greedy_selection(score, candidates, cost=None, budget=None, n=None, start=()):
    """Choose candidates one by one, each time the one that lowers the
    score most per unit cost.

    Parameters
    ----------
    score : callable
        score(list of chosen indices) -> number to minimize.
    candidates : int
        Number of candidates (indices 0...candidates - 1).
    cost : sequence, optional
        Cost of each candidate (default 1), e.g. its number of actuators.
    budget : number, optional
        Stop before the total cost exceeds it.
    n : int, optional
        Stop after n choices.
    start : sequence, optional
        Indices chosen from the start.

    Returns
    -------
    chosen : list of int
    scores : list of number
        Score before the first choice and after each one.
    costs : list of number
        Total cost after each choice (0 at the start).
    """

    cost = np.ones(candidates) if cost is None else np.asarray(cost, dtype=float)
    chosen = list(start)
    scores, costs = [score(chosen)], [float(sum(cost[i] for i in chosen))]
    while True:
        if n is not None and len(chosen) - len(start) >= n:
            break
        rest = [i for i in range(candidates) if i not in chosen and
                (budget is None or costs[-1] + cost[i] <= budget + 1e-12)]
        if not rest:
            break
        gains = [(scores[-1] - score(chosen + [i]))/cost[i] for i in rest]
        if max(gains) <= 0:
            break
        best = rest[int(np.argmax(gains))]
        chosen.append(best)
        scores.append(score(chosen))
        costs.append(costs[-1] + cost[best])

    return chosen, scores, costs


# --- finite elements: deformation of a lens element ---------------------------------------

def _sag_function(R, conic=0.0):
    c = 0.0 if R is None or np.isinf(R) or R == 0 else 1.0/R

    def sag(r):
        if c == 0.0:
            return np.zeros_like(r)
        return c*r**2/(1 + np.sqrt(1 - (1 + conic)*c**2*r**2))

    return sag


def _sag_slope(R):
    """dz/dr of the sphere of `_sag_function()`."""

    c = 0.0 if R is None or np.isinf(R) or R == 0 else 1.0/R

    return lambda r: c*r/np.sqrt(1 - c**2*r**2)


def _disk_mesh(rings):
    """Points (2, n) and triangles (3, m) of a unit disk: 6 k equally spaced
    points on ring k, so that the mesh keeps the symmetry of loads at
    multiples of 60 degrees (and of 90 degrees for an even number of rings)."""

    from scipy.spatial import Delaunay

    pts = [np.zeros((1, 2))]
    for k in range(1, rings + 1):
        a = 2*np.pi*np.arange(6*k)/(6*k)
        pts.append(k/rings*np.column_stack([np.cos(a), np.sin(a)]))
    pts = np.vstack(pts)
    tri = Delaunay(pts).simplices
    v = pts[tri]
    e1, e2 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    area = 0.5*np.abs(e1[:, 0]*e2[:, 1] - e1[:, 1]*e2[:, 0])

    return pts.T, tri[area > 1e-9].T


def lens_mesh(R1, R2, thickness, rim, rings=8, layers=2, clear=None):
    """Tetrahedral mesh of a lens element with spherical surfaces.

    A triangulated disk of radius rim (concentric rings of points) is
    extruded through the element in `layers` layers between the two
    surface sags, and every prism is split into three tetrahedra (along
    diagonals chosen by the node numbers, so that the mesh is conforming).

    Parameters
    ----------
    R1, R2 : numbers
        Radii of the front and back surface (inf or 0: plane).
    thickness : number
        Centre thickness.
    rim : number
        Mechanical semi-diameter.
    rings : int, optional
        Rings of the disk; the rim has 6 rings nodes (an even number puts
        nodes at all multiples of 30 degrees).
    layers : int, optional
        Layers through the thickness.
    clear : pair of numbers, optional
        Radii where the spheres of the front and the back surface end; a
        plane shoulder continues them to the rim (default: spheres to the
        rim).

    Returns
    -------
    mesh : skfem.MeshTet
    front, back : arrays of int
        Vertex indices on the front and the back surface (same order, the
        nodes of the disk).
    """

    xy, tris = _disk_mesh(rings)
    xy = xy*rim
    r = np.hypot(*xy)
    c1, c2 = (rim, rim) if clear is None else clear
    z1 = _sag_function(R1)(np.minimum(r, c1))
    z2 = thickness + _sag_function(R2)(np.minimum(r, c2))
    if not np.all(z2 - z1 > 0):      # (also nan: a sphere that ends inside the rim)
        raise ValueError("The surfaces cross or end inside the rim.")

    return _extrude(xy, tris, z1, z2, layers)


def _extrude(xy, tris, z1, z2, layers):
    """Tetrahedra between two height fields over a triangulated area, see
    `lens_mesh()`."""

    from skfem import MeshTet

    nv = xy.shape[1]
    P = []
    for k in range(layers + 1):
        P.append(np.vstack([xy, z1 + (z2 - z1)*k/layers]))
    P = np.hstack(P)
    T = []
    for k in range(layers):
        o0, o1 = k*nv, (k + 1)*nv
        for tri in tris.T:
            a, b, c = np.sort(tri)
            T += [(a + o0, b + o0, c + o0, c + o1),
                  (a + o0, b + o0, b + o1, c + o1),
                  (a + o0, a + o1, b + o1, c + o1)]
    T = np.array(T).T
    # positive orientation
    v = P[:, T]
    vol = np.einsum("ij,ij->j", np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], axis=0),
                    v[:, 3] - v[:, 0])
    neg = vol < 0
    T[1, neg], T[2, neg] = T[2, neg].copy(), T[1, neg].copy()

    return MeshTet(np.ascontiguousarray(P), np.ascontiguousarray(T)), np.arange(nv), np.arange(layers*nv, (layers + 1)*nv)


class ElementFEM:
    """Linear elastic deformation of a lens element (finite elements).

    The element (spherical surfaces, a cylindrical rim) is meshed with
    quadratic tetrahedra (`lens_mesh()`, scikit-fem's `ElementTetP2`).
    Loads are forces on pads of the rim (point loads spread over the rim
    nodes within an angular window) and gravity; supports fix chosen
    displacement components on rim pads. The result gives the change of the
    sag of the two surfaces (`ElementDeformation.surface()`) and its
    Fringe Zernike fits, ready for `deformed_system()`.

    Parameters
    ----------
    R1, R2 : numbers
        Radii of the surfaces (inf: plane).
    thickness : number
        Centre thickness.
    rim : number
        Mechanical semi-diameter.
    E, nu : numbers, optional
        Young's modulus [N/mm^2] and Poisson's ratio (default: fused silica).
    rho : number, optional
        Density [t/mm^3].
    rings, layers : int, optional
        Mesh, see `lens_mesh()`.
    clear : pair of numbers, optional
        Radii where plane shoulders begin, see `lens_mesh()`.
    """

    @keyword_options
    def __init__(self, R1, R2, thickness, rim, E=FUSED_SILICA_E, *, nu=FUSED_SILICA_NU,
                 rho=FUSED_SILICA_RHO, rings=8, layers=2, clear=None):
        self.R1, self.R2, self.thickness = R1, R2, thickness
        self._setup(*lens_mesh(R1, R2, thickness, rim, rings, layers, clear), rim=rim, E=E, nu=nu, rho=rho)
        # slopes dz/dr of the spheres at the vertices (0 on a plane shoulder)
        ends = (rim, rim) if clear is None else clear
        self._slopes = [np.where(r <= c*(1 + 1e-9), _sag_slope(R)(np.minimum(r, c)), 0.0)
                        for R, c, r in zip((R1, R2), ends, (self._r[self.front], self._r[self.back]))]

    def _setup(self, mesh, front, back, rim, E, nu, rho):
        from skfem import Basis, ElementTetP2, ElementVector, asm
        from skfem.models.elasticity import lame_parameters, linear_elasticity

        self.mesh, self.front, self.back, self.rim = mesh, front, back, rim
        self.E, self.nu, self.rho = E, nu, rho
        self.basis = Basis(self.mesh, ElementVector(ElementTetP2()))
        self.K = asm(linear_elasticity(*lame_parameters(E, nu)), self.basis)
        p = self.mesh.p
        self._r = np.hypot(p[0], p[1])
        self._phi = np.arctan2(p[1], p[0])
        self._slopes = [np.zeros(len(front)), np.zeros(len(back))]      # dz/dr of the two faces

    @property
    def mass(self):
        """Mass of the element [t]."""

        from skfem import Basis, ElementTetP1, Functional, asm

        one = Functional(lambda w: 1.0 + 0.0*w.x[0])

        return self.rho*asm(one, Basis(self.mesh, ElementTetP1()))

    def rim_pad(self, angle, width=np.deg2rad(4.0), face=None):
        """Vertex indices of a pad on the rim cylinder.

        Parameters
        ----------
        angle : number
            Azimuth of the pad centre [rad].
        width : number, optional
            Angular width of the pad [rad].
        face : {None, "front", "back"}, optional
            Only the rim nodes on the front or back surface edge (None: the
            whole height of the rim).

        Returns
        -------
        array of int
        """

        d = np.angle(np.exp(1j*(self._phi - angle)))
        sel = (self._r > self.rim*(1 - 1e-6)) & (np.abs(d) <= width/2 + 1e-9)
        if face == "front":
            sel &= np.isin(np.arange(len(sel)), self.front)
        elif face == "back":
            sel &= np.isin(np.arange(len(sel)), self.back)
        idx = np.nonzero(sel)[0]
        if len(idx) == 0:
            raise ValueError("no rim nodes at this angle: widen the pad or refine the mesh")

        return idx

    def _springs(self, springs):
        """Springs of `solve()` as a matrix: B[:, i] picks the mean pad
        displacement that spring i sees. Returns B, stiffnesses,
        displacements of the far ends."""

        from scipy.sparse import coo_matrix

        nd = self.basis.nodal_dofs
        rows, cols, vals, ks, ds = [], [], [], [], []
        for item in springs:
            angle = item[0]
            idx = self.rim_pad(angle, item[3] if len(item) > 3 else np.deg2rad(4.0),
                               item[4] if len(item) > 4 else None)
            c, s = np.cos(angle), np.sin(angle)
            for e, k, d in zip(((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0)), item[1], item[2]):
                dof = np.concatenate([nd[q, idx] for q in range(3)])
                rows.append(dof)
                cols.append(np.full(len(dof), len(ks)))
                vals.append(np.concatenate([np.full(len(idx), e[q]/len(idx)) for q in range(3)]))
                ks.append(k)
                ds.append(d)
        B = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(self.basis.N, len(ks))).tocsr()

        return B, np.array(ks, dtype=float), np.array(ds, dtype=float)

    def _at_points(self, temperature):
        """A temperature at the quadrature points of the elasticity."""

        if isinstance(temperature, TemperatureField):
            from skfem import Basis

            b = temperature.basis
            same = Basis(b.mesh, b.elem, quadrature=self.basis.quadrature)
            return np.asarray(same.interpolate(temperature.T))

        return temperature(*np.asarray(self.basis.global_coordinates()))

    def _stress(self, u, expansion=0.0):
        """Stress at the quadrature points, (3, 3, elements, points), by the
        nodal displacements u and a free expansion at the same points."""

        mu, lam = self.E/(2*(1 + self.nu)), self.E*self.nu/((1 + self.nu)*(1 - 2*self.nu))
        G = self.basis.interpolate(u).grad
        one = np.eye(3)[:, :, None, None]
        eps = 0.5*(G + G.transpose(1, 0, 2, 3)) - expansion*one

        return 2*mu*eps + lam*np.trace(eps)*one

    @cached_property
    def _linear(self):
        from scipy.sparse.linalg import splu
        from skfem import Basis, BilinearForm, ElementTetP1, asm

        b = Basis(self.mesh, ElementTetP1(), quadrature=self.basis.quadrature)

        return b, splu(asm(BilinearForm(lambda u, v, w: u*v), b).tocsc())

    def _at_vertices(self, q):
        """Least squares fit of quantities at the quadrature points, shape
        (..., elements, points), by functions linear in every finite element:
        their values at the vertices, shape (..., n_vertices)."""

        b, lu = self._linear
        q = np.asarray(q)
        rows = []
        for v in q.reshape((-1,) + q.shape[-2:]):
            load = [np.sum(v*np.asarray(phi[0])*b.dx, axis=1) for phi in b.basis]
            rows.append(lu.solve(np.bincount(b.element_dofs.ravel(), np.concatenate(load), b.N)))

        return np.array(rows).reshape(q.shape[:-2] + (b.N,))

    def _sprung(self, B, k):
        from scipy.sparse import diags

        return (self.K.tocsr() + B @ diags(k) @ B.T).tocsr()

    @cached_property
    def M(self):
        """Consistent mass matrix [t]."""

        from skfem import BilinearForm, asm

        @BilinearForm
        def inertia(u, v, w):
            return self.rho*(u[0]*v[0] + u[1]*v[1] + u[2]*v[2])

        return asm(inertia, self.basis).tocsr()

    @cached_property
    def rigid_motions(self):
        """Unit shifts along and rotations about x, y, z as displacement
        fields, array (N, 6)."""

        x = self.basis.doflocs
        n = self.basis.N
        out = np.zeros((n, 6))
        for q in range(3):
            dofs = self._component[q]
            out[dofs, q] = 1.0
            for j, axis in enumerate(np.eye(3)):
                out[dofs, 3 + j] = np.cross(axis, x[:, dofs].T)[:, q]

        return out

    @cached_property
    def _component(self):
        """Degrees of freedom of the x, y and z displacement."""

        b = self.basis

        return [np.concatenate([b.nodal_dofs[q], b.edge_dofs[q]]) for q in range(3)]

    def modes(self, springs, n=12):
        """Eigenmodes of the elastic element on springs.

        Parameters
        ----------
        springs : sequence
            As in `solve()` (the displacements do not matter).
        n : int, optional
            Number of modes, from the lowest.

        Returns
        -------
        frequencies : array (n,) [Hz]
        shapes : array (N, n)
            Displacement fields, normalized to a modal mass of 1.
        """

        from scipy.sparse.linalg import eigsh

        B, k, _ = self._springs(springs)
        # a shift of the order of the first elastic mode: at 0 the matrix is nearly singular for
        # soft springs, and the elastic modes lose digits; the fixed start vector makes runs equal
        x, y, z = self.mesh.p
        radius, height = 0.5*max(np.ptp(x), np.ptp(y)), np.ptp(z)
        K = self._sprung(B, k).tocsc()
        w2, V = eigsh(K, n, self.M.tocsc(), sigma=-self.E*height**2/(self.rho*radius**4),
                      v0=np.random.default_rng(0).standard_normal(K.shape[0]))
        order = np.argsort(w2)

        return np.sqrt(np.maximum(w2[order], 0.0))/(2*np.pi), V[:, order]

    def heat(self, film, gas, rim_film=0.0, rim_temperature=0.0, source=0.0, conductivity=FUSED_SILICA_KAPPA):
        """Steady temperature of the element: -div(kappa grad T) = source,
        with the heat flux film (T - T_outside) through its surfaces.

        Parameters
        ----------
        film : number
            Heat transfer coefficient of the two optical surfaces
            [W/(m^2 K)].
        gas : callable
            Temperature of the gas at a surface, as a function of x, y, z.
        rim_film, rim_temperature : numbers, optional
            The same for the rim, against the cell (0: insulated).
        source : number, optional
            Absorbed power density [W/mm^3].
        conductivity : number, optional
            [W/(m K)]

        Returns
        -------
        TemperatureField
            T(x, y, z), for the argument temperature of `solve()`.
        """

        from scipy.sparse.linalg import spsolve
        from skfem import Basis, BilinearForm, ElementTetP2, FacetBasis, LinearForm, asm

        e = ElementTetP2()
        basis = Basis(self.mesh, e)
        facets = self.mesh.boundary_facets()
        at_rim = np.all(self._r[self.mesh.facets[:, facets]] > self.rim*(1 - 1e-6), axis=0)
        K = asm(BilinearForm(lambda u, v, w: 1e-3*conductivity*sum(u.grad[i]*v.grad[i] for i in range(3))), basis)
        f = asm(LinearForm(lambda v, w: source*v), basis)
        for part, h, outside in ((facets[~at_rim], film, gas),
                                 (facets[at_rim], rim_film, lambda x, y, z: rim_temperature + 0*x)):
            side = FacetBasis(self.mesh, e, facets=part)
            K = K + asm(BilinearForm(lambda u, v, w: 1e-6*h*u*v), side)
            f = f + asm(LinearForm(lambda v, w: 1e-6*h*outside(*w.x)*v), side)
        T = spsolve(K.tocsc(), f)

        return TemperatureField(basis, T)

    def solve(self, forces=(), supports=(), gravity=None, springs=(), temperature=None, cte=FUSED_SILICA_CTE):
        """Displacement under rim forces and gravity.

        Parameters
        ----------
        forces : sequence of (angle, force vector, width, face)
            Each a force [N] spread equally over the vertices of a rim pad
            (`rim_pad()`); width and face may be left out.
        supports : sequence of (angle, components, width, face)
            Rim pads whose displacement components ("x", "y", "z" or a
            string of several, "xyz") are held at zero. A pad of several
            nodes also resists rotation (a clamp). Without supports the
            loads must balance, and six displacement components are pinned
            at three single nodes, which takes out the rigid body motion
            without any reaction force; the mean rigid body motion is then
            subtracted. Supports that hold only z ("z") are
            completed the same way by pins in the plane.
        gravity : 3 numbers, optional
            Direction of gravity (scaled by `GRAVITY`), e.g. (0, 0, 1) for a
            lens with its axis vertical and the light going down.
        springs : sequence of (angle, stiffness, displacement, width, face)
            Elastic supports: the mean displacement of a rim pad is tied to
            a base point by three springs, stiffness (k_r, k_t, k_z) along
            the radial, tangential and axial direction [N/length], whose
            other ends move by displacement (d_r, d_t, d_z). They must hold
            the element unless supports do. See `lens_mounts`.
        temperature : callable, optional
            Temperature change [K] as a function of x, y, z in the glass
            (arrays), for the stress and the bending by a gradient.
        cte : number, optional
            Thermal expansion coefficient [1/K] of the element.

        Returns
        -------
        ElementDeformation
        """

        from scipy.sparse.linalg import splu
        from skfem import LinearForm, asm

        f = np.zeros(self.basis.N)
        nd = self.basis.nodal_dofs
        for item in forces:
            angle, F = item[0], np.asarray(item[1], dtype=float)
            width = item[2] if len(item) > 2 else np.deg2rad(4.0)
            face = item[3] if len(item) > 3 else None
            idx = self.rim_pad(angle, width, face)
            for k in range(3):
                f[nd[k, idx]] += F[k]/len(idx)
        if gravity is not None:
            g = np.asarray(gravity, dtype=float)*GRAVITY*self.rho

            @LinearForm
            def body(v, w):
                return g[0]*v[0] + g[1]*v[1] + g[2]*v[2]

            f += asm(body, self.basis)
        if temperature is not None:
            a = self.E/(1 - 2*self.nu)*cte

            @LinearForm
            def expansion(v, w):
                return a*w["T"]*(v.grad[0, 0] + v.grad[1, 1] + v.grad[2, 2])

            f += asm(expansion, self.basis, T=self._at_points(temperature))
        fixed = []
        p = self.mesh.p
        K_all = self.K.tocsr()
        if springs:
            B, k, d = self._springs(springs)
            f += B @ (k*d)
            K_all = self._sprung(B, k)
        if springs or (any(set(item[1]) != {"z"} for item in supports) and supports):
            pins = ()
        else:
            rim = self.back[self._r[self.back] > self.rim*(1 - 1e-6)]

            def node(angle):
                return rim[np.argmin(np.abs(np.angle(np.exp(1j*(self._phi[rim] - angle)))))]

            pins = [(0, node(0.0)), (1, node(0.0)), (1, node(np.pi))]
            if not supports:
                pins += [(2, node(0.0)), (2, node(np.pi)), (2, node(np.pi/2))]
                total = np.abs(self.rigid_motions.T @ f)
                size = np.abs(f).sum()
                if gravity is not None or total[:3].max() > 1e-9*size or total[3:].max() > 1e-9*size*self.rim:
                    raise ValueError("no supports, and the loads do not balance")
        for k, i in pins:
            fixed.append(np.array([nd[k, i]]))
        for item in supports:
            angle, comps = item[0], item[1]
            width = item[2] if len(item) > 2 else np.deg2rad(4.0)
            face = item[3] if len(item) > 3 else None
            idx = self.rim_pad(angle, width, face)
            for c in comps:
                fixed.append(nd["xyz".index(c), idx])
        D = np.unique(np.concatenate(fixed)) if fixed else np.zeros(0, dtype=int)
        free = np.setdiff1d(np.arange(self.basis.N), D)
        K = K_all[free][:, free].tocsc()
        lu = splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                  options={"SymmetricMode": True})
        u = np.zeros(self.basis.N)
        u[free] = lu.solve(f[free])
        U = np.vstack([u[nd[k, :self.mesh.p.shape[1]]] for k in range(3)])
        if not supports and not springs:    # the pins leave an arbitrary rigid body motion
            G = np.vstack([np.tile(row, (p.shape[1], 1)).ravel() for row in np.eye(3)]
                          + [np.cross(row, p.T).ravel() for row in np.eye(3)]).T
            m = np.linalg.lstsq(G, U.T.ravel(), rcond=None)[0]
            U = U - (G @ m).reshape(-1, 3).T

        return ElementDeformation(self, U, u, None if temperature is None else (temperature, cte))


class TemperatureField:
    """Temperature from `ElementFEM.heat()`, callable as T(x, y, z).

    Parameters
    ----------
    basis : skfem.Basis
        Scalar quadratic basis on the mesh of the element.
    T : array
        Values at its degrees of freedom.
    """

    def __init__(self, basis, T):
        self.basis, self.T = basis, T

    @cached_property
    def _interpolators(self):
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

        return [make(self.basis.doflocs.T, self.T) for make in (LinearNDInterpolator, NearestNDInterpolator)]

    def __call__(self, x, y, z):
        inside, near = self._interpolators
        v = inside(x, y, z)

        return np.where(np.isfinite(v), v, near(x, y, z))


class ElementDeformation:
    """Displacement field of an `ElementFEM` solution.

    Attributes
    ----------
    U : array (3, n_vertices)
        Displacement of the mesh vertices.
    fem : ElementFEM
    path_figure : array (n_front,) or None
        Extra figure of the front surface that stands for a change of the
        index (`with_index_change()`, `with_stress_index()`); not a motion of
        the glass.
    """

    def __init__(self, fem, U, u=None, thermal=None, path_figure=None):
        self.fem, self.U, self.u, self.thermal = fem, U, u, thermal
        self.path_figure = path_figure

    def scaled(self, factor):
        """The deformation multiplied by a factor (the elasticity is linear).

        Parameters
        ----------
        factor : number

        Returns
        -------
        ElementDeformation
        """

        T = self.thermal
        if T is not None:
            T = (lambda x, y, z: factor*self.thermal[0](x, y, z), T[1])

        return ElementDeformation(self.fem, factor*self.U, None if self.u is None else factor*self.u, T,
                                  None if self.path_figure is None else factor*self.path_figure)

    def rigid_motion(self, radii=None):
        """Best fitting rigid body motion of the two optical surfaces.

        Parameters
        ----------
        radii : pair of numbers, optional
            Radii of the disks on the front and the back surface whose
            vertices enter the fit (default: the rim).

        Returns
        -------
        array (6,)
            (x, y, z, rx, ry, rz) as in `rigid_displacement()`, rotations
            about the axes through the origin (the front vertex).
        """

        fem = self.fem
        radii = (fem.rim, fem.rim) if radii is None else radii
        idx = np.concatenate([q[fem._r[q] <= rad*(1 + 1e-9)] for q, rad in zip((fem.front, fem.back), radii)])
        p = fem.mesh.p[:, idx].T
        A = np.stack([rigid_displacement(p, m) for m in np.eye(6)], axis=-1)

        return np.linalg.lstsq(A.reshape(-1, 6), self.U[:, idx].T.ravel(), rcond=None)[0]

    def without_rigid_motion(self, radii=None):
        """The deformation without the best fitting rigid body motion: what
        is left when the element is aligned again.

        Parameters
        ----------
        radii : pair of numbers, optional
            See `rigid_motion()`.

        Returns
        -------
        ElementDeformation
        """

        m = self.rigid_motion(radii)
        U = self.U - rigid_displacement(self.fem.mesh.p.T, m).T
        u = None if self.u is None else self.u - self.fem.rigid_motions @ m

        return ElementDeformation(self.fem, U, u, self.thermal, self.path_figure)

    def rms(self, which="front", radius=None):
        """RMS surface figure over a disk (see `figure()`), every part of
        the area with the same weight.

        Parameters
        ----------
        which : {"front", "back"}
        radius : number, optional
            Radius of the disk (default: the rim).

        Returns
        -------
        number
        """

        radius = self.fem.rim if radius is None else radius
        u, v, w = self.without_rigid_motion((radius, radius))._on_disk(which, radius)
        A = np.column_stack([np.ones_like(u), u, v])

        return np.sqrt(np.mean((w - A @ np.linalg.lstsq(A, w, rcond=None)[0])**2))

    def _on_disk(self, which, radius):
        """Change of the sag on equal area rings of a disk, in units of the
        radius: independent of how many mesh nodes lie in it."""

        from scipy.interpolate import CloughTocher2DInterpolator

        x, y, dz = self.surface(which)
        r = np.sqrt((np.arange(24) + 0.5)/24)
        a = 2*np.pi*np.arange(72)/72
        u, v = np.outer(r, np.cos(a)).ravel(), np.outer(r, np.sin(a)).ravel()
        scale = np.abs(dz).max() or 1.0
        w = scale*CloughTocher2DInterpolator(np.column_stack([x, y])/radius, dz/scale)(u, v)
        ok = np.isfinite(w)     # (the rim of the mesh is a polygon)

        return u[ok], v[ok], w[ok]

    def with_index_change(self, n, dndT):
        """The change of the index by the temperature field of this
        deformation, added as the figure of the front surface that makes the
        same optical path: -dn/dT/(n - 1) times the integral of T along z.

        Parameters
        ----------
        n : number
            Index of the element.
        dndT : number
            [1/K]

        Returns
        -------
        ElementDeformation
        """

        x, y, z1 = self.fem.mesh.p[:, self.fem.front]
        z2 = self.fem.mesh.p[2, self.fem.back]
        g, w = np.polynomial.legendre.leggauss(6)
        path = sum(0.5*(z2 - z1)*wi*self.thermal[0](x, y, 0.5*(z1 + z2) + 0.5*(z2 - z1)*gi) for gi, wi in zip(g, w))
        figure = -dndT/(n - 1)*path + (0.0 if self.path_figure is None else self.path_figure)

        return ElementDeformation(self.fem, self.U, self.u, self.thermal, figure)

    def with_stress_index(self, n, stress_index=FUSED_SILICA_STRESS_INDEX):
        """The change of the index by the stress in the glass, added as the
        figure of the front surface that makes the same optical path for
        light along the axis.

        Light polarized along e sees the change
        ``c1 s_ee + c2 (s_11 + s_22 + s_33 - s_ee)`` (Maxwell, Neumann).
        Taken is the mean over the two polarizations,
        ``(c1 + c2)/2 (s_xx + s_yy) + c2 s_zz``, whose integral along z acts
        like a change of thickness. Their difference is the birefringence,
        `retardance()`. Bending alone cancels in the integral: one half of
        the glass is pulled, the other pressed.

        Parameters
        ----------
        n : number
            Index of the element.
        stress_index : pair of numbers, optional
            c1, c2 [mm^2/N], the change of the index by a stress along and
            across the polarization.

        Returns
        -------
        ElementDeformation
        """

        c1, c2 = stress_index
        s = self._stress()
        dn = 0.5*(c1 + c2)*(s[0, 0] + s[1, 1]) + c2*s[2, 2]
        figure = -self._column_integral(dn)/(n - 1) + (0.0 if self.path_figure is None else self.path_figure)

        return ElementDeformation(self.fem, self.U, self.u, self.thermal, figure)

    def _column_integral(self, q):
        """Integral along z of a quantity at the quadrature points, over the
        vertices of the front surface."""

        nv = len(self.fem.front)
        q, z = self.fem._at_vertices(q).reshape(-1, nv), self.fem.mesh.p[2].reshape(-1, nv)

        return np.sum(0.5*(q[1:] + q[:-1])*np.diff(z, axis=0), axis=0)

    def stress(self):
        """Mean stress of every finite element.

        The mesh is coarse against a glued pad: near the pads this is the
        stress of the lens as a whole, not the peak under the glue
        (`lens_mounts.BondedPad`).

        Returns
        -------
        centres : array (3, n)
            Centroids of the elements.
        sigma : array (n, 3, 3) [N/mm^2]
        """

        mesh, w = self.fem.mesh, self.fem.basis.dx
        s = np.sum(self._stress()*w, axis=-1)/w.sum(axis=-1)

        return mesh.p[:, mesh.t].mean(axis=1), s.transpose(2, 0, 1)

    def _stress(self):
        expansion = 0.0
        if self.thermal is not None:
            temperature, cte = self.thermal
            expansion = cte*self.fem._at_points(temperature)

        return self.fem._stress(self.u, expansion)

    def figure(self, which="front", radius=None, remove_power=False):
        """Surface figure: the change of the sag over a disk without the
        rigid motion of the element (`without_rigid_motion()`) and without
        piston and tilt. A lens that only moves has no figure error.

        Parameters
        ----------
        which : {"front", "back"}
        radius : number, optional
            Radius of the disk (default: the rim).
        remove_power : bool, optional
            Remove the best r^2 term too.

        Returns
        -------
        x, y, w : arrays
            Vertices in the disk and the figure error there. They are not
            evenly spread; `rms()` weights the disk uniformly.
        """

        radius = self.fem.rim if radius is None else radius
        x, y, dz = self.without_rigid_motion((radius, radius)).surface(which)
        ok = np.hypot(x, y) <= radius*(1 + 1e-9)
        x, y, dz = x[ok], y[ok], dz[ok]
        A = [np.ones_like(x), x, y] + ([x**2 + y**2] if remove_power else [])
        A = np.column_stack(A)

        return x, y, dz - A @ np.linalg.lstsq(A, dz, rcond=None)[0]

    def retardance(self, stress_optic=FUSED_SILICA_STRESS_OPTIC):
        """Stress birefringence seen along the axis: C times the
        length of the vector integral of (s_xx - s_yy, 2 s_xy) dz, at the
        disk nodes.

        Parameters
        ----------
        stress_optic : number, optional
            Stress-optical coefficient C [mm^2/N].

        Returns
        -------
        x, y, retardance : arrays
            In length units.
        """

        fem, s = self.fem, self._stress()
        I1, I2 = self._column_integral(s[0, 0] - s[1, 1]), self._column_integral(2*s[0, 1])

        return fem.mesh.p[0, fem.front], fem.mesh.p[1, fem.front], stress_optic*np.hypot(I1, I2)

    def surface(self, which="front"):
        """Change of the sag of a surface at the positions of its vertices.

        A point of the surface z(x, y) that moves by (u_x, u_y, u_z)
        changes the sag at a fixed position by
        ``u_z - dz/dx u_x - dz/dy u_y`` (first order). On a curved surface
        the in-plane terms are as large as the axial one: a sphere that
        turns about its centre of curvature moves, but keeps its sag.

        Parameters
        ----------
        which : {"front", "back"}

        Returns
        -------
        x, y, dz : arrays
        """

        fem = self.fem
        front = which == "front"
        idx, slope = (fem.front, fem._slopes[0]) if front else (fem.back, fem._slopes[1])
        x, y = fem.mesh.p[:2, idx]
        u_r = np.cos(fem._phi[idx])*self.U[0, idx] + np.sin(fem._phi[idx])*self.U[1, idx]
        dz = self.U[2, idx] - slope*u_r
        if front and self.path_figure is not None:
            dz = dz + self.path_figure

        return x, y, dz

    def zernike(self, which="front", radius=None, n_terms=25):
        """Fringe Zernike fit of the change of the sag of a surface
        (`surface()`) over a disk.

        Parameters
        ----------
        which : {"front", "back"}
        radius : number, optional
            Normalization radius (default: the rim).
        n_terms : int, optional

        Returns
        -------
        array (n_terms,)
            Coefficients in length units, [j - 1] for Z_j.
        """

        radius = self.fem.rim if radius is None else radius
        u, v, w = self._on_disk(which, radius)
        A = np.column_stack([fringe_zernike(j, u, v) for j in range(1, n_terms + 1)])

        return np.linalg.lstsq(A, w, rcond=None)[0]


def deformed_system(system, first, last, deformation, n_terms=25, rigid=True):
    """Copy of a lens with the deformation of one element added to its two
    surfaces as Fringe Zernike departures (normalized to each surface's
    semi-diameter, the fits over the clear apertures).

    The change of the sag includes the displacement along the surface
    (`ElementDeformation.surface()`), and the changes of the index that were
    added to it with `ElementDeformation.with_index_change()` and
    `ElementDeformation.with_stress_index()`.

    Parameters
    ----------
    system : raytrace.System
    first, last : int
        The two surfaces of the element (last = first + 1).
    deformation : ElementDeformation
    n_terms : int, optional
    rigid : bool, optional
        Keep the rigid body motion of the element. False removes the best
        fitting one (`ElementDeformation.without_rigid_motion()`, over the
        clear apertures), leaving the bending alone.

    Returns
    -------
    raytrace.System
    """

    from .tolerancing import _add_departure

    if last != first + 1:
        raise ValueError("an element of two surfaces")
    out = system.copy()
    if not rigid:
        deformation = deformation.without_rigid_motion([out.surfaces[s].semi_diameter for s in (first, last)])
    for s, which in ((first, "front"), (last, "back")):
        rad = out.surfaces[s].semi_diameter
        c = deformation.zernike(which, rad, n_terms)
        for j in range(1, n_terms + 1):
            if c[j - 1] != 0.0:
                _add_departure(out, s, j, c[j - 1], rad)

    return out


def plate_deflection_simply_supported(radius, thickness, E=FUSED_SILICA_E, nu=FUSED_SILICA_NU,
                                      rho=FUSED_SILICA_RHO, r=0.0):
    """Sag of a thin circular plate under its own weight on a ring support
    at the rim (Kirchhoff plate theory, Timoshenko and Woinowsky-Krieger).

    w(r) = q/(64 D) (a^2 - r^2) ((5 + nu)/(1 + nu) a^2 - r^2), with q = rho g h
    and D = E h^3 / (12 (1 - nu^2)).

    Parameters
    ----------
    radius, thickness : numbers
    E, nu, rho : numbers, optional
    r : number or array, optional
        Radial position (default: the centre).

    Returns
    -------
    number or array
        Deflection (positive along gravity).
    """

    a, h = radius, thickness
    q = rho*GRAVITY*h
    D = E*h**3/(12*(1 - nu**2))
    r = np.asarray(r, dtype=float)

    return q/(64*D)*(a**2 - r**2)*((5 + nu)/(1 + nu)*a**2 - r**2)


def plate_astigmatism(force, radius, thickness, E=FUSED_SILICA_E, nu=FUSED_SILICA_NU):
    """The cos(2 phi) bending of a free thin circular plate under four
    axial point forces at the rim, +F at 0 and 180 degrees, -F at 90 and 270
    degrees (Kirchhoff plate theory, minimum of the elastic energy).

    Parameters
    ----------
    force, radius, thickness : numbers
    E, nu : numbers, optional

    Returns
    -------
    A, B : numbers
        w = (A r^2 + B r^4) cos(2 phi); over a disk of radius rho the
        Fringe coefficients are Z5 = A rho^2 + 3/4 B rho^4 and Z12 = B rho^4/4.
    """

    a = radius
    k = 4*force*a**2/(np.pi*E*thickness**3/(12*(1 - nu**2)))
    m = 1 - nu
    al, be = np.linalg.solve([[8*m, 12*m], [12*m, 24 + 12*m]], [k, k])

    return al/a**2, be/a**4


# --- CAD: schematic mounts --------------------------------------------------------------------

def _lens_solid(R1, R2, thickness, rim):
    """A lens solid (spherical surfaces) with its front vertex at z = 0."""

    import build123d as bd

    def arc_pts(R, z0, n=24):
        r = np.linspace(0, rim, n)
        return [(float(ri), float(z0 + _sag_function(R)(np.array(ri)))) for ri in r]

    front = arc_pts(R1, 0.0)
    back = arc_pts(R2, thickness)
    pts = front + back[::-1]
    with bd.BuildSketch(bd.Plane.XZ) as sk:
        with bd.BuildLine():
            bd.Polyline(*pts, close=True)
        bd.make_face()
    return bd.revolve(sk.sketch, bd.Axis.Z)


def _cylinder_between(p0, p1, radius):
    import build123d as bd

    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    plane = bd.Plane(origin=tuple(p0), z_dir=tuple(d/L))

    return plane*bd.Cylinder(radius, L, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))


def _ring(r_in, r_out, z0, z1):
    import build123d as bd

    return bd.Pos(0, 0, z0)*(bd.Cylinder(r_out, z1 - z0, align=(bd.Align.CENTER, bd.Align.CENTER,
                                                                    bd.Align.MIN))
                             - bd.Cylinder(r_in, z1 - z0, align=(bd.Align.CENTER, bd.Align.CENTER,
                                                                  bd.Align.MIN)))


def tripod_cell_model(R1, R2, thickness, rim, radius=None, angles_deg=(90.0, 210.0, 330.0)):
    """Schematic CAD model of an axial manipulator: a lens in an inner ring
    carried by three axial actuators at 120 degrees, guided by three
    tangential leaf springs to an outer ring (which hold x, y and the
    rotation about the axis).

    Parameters
    ----------
    R1, R2, thickness, rim : numbers
        The lens (front vertex at z = 0).
    radius : number, optional
        Radius of the actuators (default: rim + 12).
    angles_deg : 3 numbers, optional

    Returns
    -------
    dict
        build123d shapes: "lens", "inner ring", "outer ring", "actuators"
        (list), "springs" (list).
    """

    import build123d as bd

    radius = rim + 12.0 if radius is None else radius
    zc = 0.5*thickness
    lens = _lens_solid(R1, R2, thickness, rim)
    inner = _ring(rim, rim + 6.0, zc - 5.0, zc + 5.0)
    for a in np.deg2rad(angles_deg):   # lugs for the actuators
        inner = inner + bd.Pos(radius*np.cos(a), radius*np.sin(a), zc - 5.0)*bd.Cylinder(
            7.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    outer = _ring(radius + 14.0, radius + 22.0, zc - 25.0, zc + 5.0)
    base = _ring(rim + 4.0, radius + 22.0, zc - 29.0, zc - 25.0)
    actuators, springs = [], []
    for a in np.deg2rad(angles_deg):
        p = np.array([radius*np.cos(a), radius*np.sin(a)])
        actuators.append(_cylinder_between((*p, zc - 25.0), (*p, zc - 5.0), 4.0))
        # tangential blade, thin along the axis: soft in z, tip and tilt, stiff
        # along its length; three of them hold x, y and rz
        b = a + np.deg2rad(40.0)
        r0, r1 = rim + 10.0, radius + 15.0
        L = np.sqrt(r1**2 - r0**2)
        turn = bd.Rot(0, 0, np.degrees(b))
        inner = inner + turn*bd.Pos(rim + 9.0, 0, zc)*bd.Box(10.0, 8.0, 6.0)
        springs.append(turn*bd.Pos(r0, L/2, zc)*bd.Box(8.0, L, 0.8))

    return {"lens": lens, "inner ring": inner, "outer ring": outer + base,
            "actuators": actuators, "springs": springs}


def lateral_stage_model(R1, R2, thickness, rim, spring_length=30.0):
    """Schematic CAD model of a lateral manipulator: the lens cell stands on
    four thin axial rods, which bend in x and in y (blades would each block
    one of the two directions), and two actuators at 90 degrees push it
    across the axis. The rods hold z, tip and tilt; the rotation about the
    axis is held only by their bending stiffness.

    Parameters
    ----------
    R1, R2, thickness, rim : numbers
    spring_length : number, optional

    Returns
    -------
    dict
        "lens", "cell", "frame", "springs" (list), "actuators" (list).
    """

    import build123d as bd

    zc = 0.5*thickness
    lens = _lens_solid(R1, R2, thickness, rim)
    cell = _ring(rim, rim + 6.0, zc - 5.0, zc + 5.0)
    R = rim + 20.0
    frame = _ring(R, R + 8.0, zc - 5.0 - spring_length - 4.0, zc + 5.0) \
        + _ring(rim + 4.0, R + 8.0, zc - 5.0 - spring_length - 4.0, zc - 5.0 - spring_length)
    springs, actuators = [], []
    for a in np.deg2rad([45.0, 135.0, 225.0, 315.0]):
        p = (rim + 9.0)*np.array([np.cos(a), np.sin(a)])
        springs.append(_cylinder_between((*p, zc - 5.0 - spring_length), (*p, zc - 5.0), 0.9))
        cell = cell + bd.Pos(*p, zc - 5.0)*bd.Cylinder(4.0, 5.0, align=(
            bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    for a in np.deg2rad([0.0, 90.0]):
        d = np.array([np.cos(a), np.sin(a), 0.0])
        actuators.append(_cylinder_between(d*(rim + 6.0) + [0, 0, zc], d*(R + 16.0) + [0, 0, zc], 4.0))

    return {"lens": lens, "cell": cell, "frame": frame, "springs": springs, "actuators": actuators}


def hexapod_model(R1, R2, thickness, rim, mechanism=None):
    """Schematic CAD model of a lens on a hexapod (or bipods): a ring
    around the lens on six legs with ball joints.

    Parameters
    ----------
    R1, R2, thickness, rim : numbers
    mechanism : StrutMechanism, optional
        Default: `StrutMechanism.hexapod(rim + 20, rim + 10, 45)` with the
        platform joints at the lens ring.

    Returns
    -------
    dict
        "lens", "ring", "base", "legs" (list), "joints" (list).
    """

    import build123d as bd

    zc = 0.5*thickness
    if mechanism is None:
        mechanism = StrutMechanism.hexapod(rim + 20.0, rim + 10.0, 45.0, z=zc - 5.0)
    lens = _lens_solid(R1, R2, thickness, rim)
    ring = _ring(rim, rim + 14.0, zc - 5.0, zc + 5.0)
    zb = float(mechanism.base[:, 2].min())
    rb = float(np.hypot(mechanism.base[:, 0], mechanism.base[:, 1]).max())
    base = _ring(rim + 2.0, rb + 10.0, zb - 6.0, zb)
    legs, joints = [], []
    for p, b in zip(mechanism.points, mechanism.base):
        p_ = p - [0, 0, 0.0]
        legs.append(_cylinder_between(b, p_, 2.5))
        joints += [bd.Pos(*b)*bd.Sphere(4.0), bd.Pos(*p_)*bd.Sphere(4.0)]

    return {"lens": lens, "ring": ring, "base": base, "legs": legs, "joints": joints}
