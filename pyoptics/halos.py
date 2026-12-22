"""Ice crystal halos: sunlight refracted by hexagonal ice prisms.

Cirrus clouds and diamond dust consist of small hexagonal prisms of ice:
thin plates and long columns, with six side faces (prism faces) and two
basal faces. A ray that enters one side face and leaves through the next
but one passes a prism of 60 degrees; one that enters a basal face and
leaves through a side face, a prism of 90 degrees. Each prism deviates
light by at least its minimum deviation (`min_deviation()`),

    D_min = 2 arcsin(n sin(A/2)) - A,

about 22 degrees for A = 60 and 46 degrees for A = 90 with the index of
ice (`ice_index()`). Many rays leave close to the minimum, and the sky
lights up there: the 22 and 46 degree halos for randomly oriented
crystals, with a sharp, reddish inner edge and no refracted light inside.

Large plates fall with their basal faces horizontal, and columns with
their long axis horizontal. Oriented crystals concentrate the light
further: plates give the sundogs (parhelia) beside the sun, the
circumzenithal arc high above it and the parhelic circle through the
sun; columns give the tangent arcs.

`trace_crystals()` traces rays through hexagonal prisms in any of these
orientations by Monte Carlo: each ray enters a face (chosen in proportion
to its projected area; a crystal is hit in proportion to its whole
projected area), and at every face it is reflected or transmitted
at random with the Fresnel probabilities (unpolarized), until it leaves
the crystal. `sky_coordinates()` turns the outgoing directions into the
positions on the sky where an observer sees the light.

Conventions: world frame with z up; the sun at azimuth 0 and elevation e,
so the sunlight travels along (-cos e, 0, -sin e). The crystal frame has
its c-axis (the axis of the hexagon) along z, the side face normals at the
azimuths 0, 60, ..., 300 degrees.

References
----------
W. Tape, "Atmospheric Halos", American Geophysical Union (1994).

R. Greenler, "Rainbows, Halos, and Glories", Cambridge University Press
(1980).

W. Tape and J. Moilanen, "Atmospheric Halos and the Search for Angle x",
American Geophysical Union (2006).

D. K. Lynch and W. Livingston, "Color and Light in Nature", 2nd ed.,
Cambridge University Press (2001).

P. V. Hobbs, "Ice Physics", Oxford University Press (1974) (the refractive
index of ice).
"""

import numpy as np

__all__ = ["ice_index", "min_deviation", "HexPrism", "random_rotations", "crystal_rotations",
           "trace_crystals", "sky_coordinates", "parhelion_azimuth", "circumzenithal_elevation"]


def ice_index(wavelength_nm):
    """Ordinary refractive index of ice Ih in the visible, a Cauchy fit
    1.3007 + 2914/wavelength_nm^2 to the values near 405 and 589 nm (the
    birefringence of 0.0014 is neglected; within about 1e-3 from 400 to
    700 nm)."""

    return 1.3007 + 2914.0/np.asarray(wavelength_nm, float)**2


def min_deviation(apex_deg, n):
    """Minimum deviation (degrees) of a prism with the apex angle A,
    2 arcsin(n sin(A/2)) - A; nan if the prism has no transmitted rays."""

    a = np.radians(apex_deg)
    s = np.asarray(n, float)*np.sin(a/2)
    with np.errstate(invalid="ignore"):
        return np.degrees(np.where(s <= 1, 2*np.arcsin(np.clip(s, -1, 1)) - a, np.nan))


def parhelion_azimuth(sun_elevation_deg, n):
    """Azimuth (degrees from the sun) of the sundog of horizontal plates:
    the 60 degree prism of minimum deviation with the effective index
    sqrt(n^2 - sin^2 e)/cos e of the inclined rays (Bravais)."""

    e = np.radians(sun_elevation_deg)
    n_eff = np.sqrt(np.asarray(n, float)**2 - np.sin(e)**2)/np.cos(e)
    return min_deviation(60.0, n_eff)


def circumzenithal_elevation(sun_elevation_deg, n):
    """Elevation (degrees) of the circumzenithal arc of horizontal plates,
    arcsin(sqrt(n^2 - cos^2 e)): light enters the upper basal face and
    leaves through a side face. nan where the arc does not exist (sun
    higher than about 32 degrees)."""

    e = np.radians(sun_elevation_deg)
    s2 = np.asarray(n, float)**2 - np.cos(e)**2
    with np.errstate(invalid="ignore"):
        return np.degrees(np.where(s2 <= 1, np.arcsin(np.sqrt(np.clip(s2, 0, 1))), np.nan))


class HexPrism:
    """A hexagonal ice prism in its own frame (c-axis along z).

    Parameters
    ----------
    aspect : number, optional
        Length along the c-axis divided by the diameter across the corners
        of the hexagon (< 1 for plates, > 1 for columns).

    Attributes
    ----------
    normals : array (8, 3)
        Outward normals: the six side faces (0 to 5), the upper (6) and
        lower (7) basal face.
    offsets : array (8,)
        Distances of the faces from the centre.
    areas : array (8,)
    """

    def __init__(self, aspect=1.0):
        self.radius = 1.0                    # centre to corner
        self.apothem = np.sqrt(3)/2
        self.half_length = aspect*self.radius
        a = np.radians(60.0*np.arange(6))
        side = np.stack([np.cos(a), np.sin(a), np.zeros(6)], -1)
        self.normals = np.vstack([side, [[0, 0, 1], [0, 0, -1]]])
        self.offsets = np.array([self.apothem]*6 + [self.half_length]*2)
        hexagon = 1.5*np.sqrt(3)*self.radius**2
        self.areas = np.array([self.radius*2*self.half_length]*6 + [hexagon]*2)

    def projected_area(self, d):
        """Area of the shadow of the prism for light along the unit
        directions d (n, 3) in the crystal frame."""

        return np.clip(-(np.asarray(d) @ self.normals.T), 0, None) @ self.areas

    @property
    def max_projected_area(self):
        """Upper bound of `projected_area()`: the basal face and the
        largest side view (diameter times length) under the best angle."""

        return np.hypot(self.areas[6], 4*self.radius*self.half_length)

    def sample_face(self, face, rng):
        """Random points, uniform on the faces given by the index array
        `face`."""

        face = np.asarray(face)
        p = np.zeros((len(face), 3))
        side = face < 6
        k = face[side]
        a = np.radians(60.0*k)
        u = (rng.random(len(k)) - 0.5)*self.radius
        z = (rng.random(len(k)) - 0.5)*2*self.half_length
        p[side] = np.stack([self.apothem*np.cos(a) - u*np.sin(a), self.apothem*np.sin(a) + u*np.cos(a),
                            z], -1)
        basal = np.flatnonzero(~side)
        todo = basal
        while len(todo):
            xy = (rng.random((len(todo), 2)) - 0.5)*2*np.array([self.radius, self.apothem])
            ok = np.all(np.abs(xy @ self.normals[:6, :2].T) <= self.apothem, axis=1)
            idx = todo[ok]
            p[idx, :2] = xy[ok]
            todo = todo[~ok]
        p[basal, 2] = np.where(face[basal] == 6, self.half_length, -self.half_length)
        return p


def _rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    R = np.zeros((len(angle), 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1
    return R


def _rotation_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    R = np.zeros((len(angle), 3, 3))
    R[:, 0, 0], R[:, 1, 1], R[:, 1, 2], R[:, 2, 1], R[:, 2, 2] = 1, c, -s, s, c
    return R


def random_rotations(n, rng):
    """n rotation matrices, uniformly distributed (from random unit
    quaternions)."""

    q = rng.standard_normal((n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)], -1),
        np.stack([2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)], -1),
        np.stack([2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)], -1)], 1)


def crystal_rotations(n, orientation="random", tilt=0.0, rng=None):
    """Rotations from the crystal frame to the world frame.

    Parameters
    ----------
    n : int
    orientation : {"random", "plate", "column"}
        "random": uniform; "plate": c-axis vertical; "column": c-axis
        horizontal at a random azimuth. Plates and columns spin freely
        about their c-axis.
    tilt : number, optional
        Standard deviation (degrees) of a random tilt of the c-axis away
        from its preferred direction (plates and columns).
    rng : numpy Generator, optional

    Returns
    -------
    R : array (n, 3, 3)
    """

    rng = np.random.default_rng(rng)
    if orientation == "random":
        return random_rotations(n, rng)
    spin = _rotation_z(rng.uniform(0, 2*np.pi, n))
    wobble = _rotation_x(np.radians(tilt)*rng.standard_normal(n))
    turn = _rotation_z(rng.uniform(0, 2*np.pi, n))
    if orientation == "plate":
        return turn @ wobble @ spin
    if orientation == "column":
        lay = _rotation_x(np.full(n, np.pi/2))
        return turn @ wobble @ lay @ spin
    raise ValueError("orientation must be 'random', 'plate' or 'column'")


def _fresnel_unpolarized(cos_i, n1, n2):
    sin_t2 = (n1/n2)**2*(1 - cos_i**2)
    tir = sin_t2 >= 1
    cos_t = np.sqrt(np.clip(1 - sin_t2, 0, None))
    rs = (n1*cos_i - n2*cos_t)/(n1*cos_i + n2*cos_t)
    rp = (n2*cos_i - n1*cos_t)/(n2*cos_i + n1*cos_t)
    R = np.where(tir, 1.0, 0.5*(rs**2 + rp**2))
    return R, cos_t


def _refract(d, normal, cos_i, cos_t, eta):
    # d: incident unit directions, normal: unit normals against d (d.normal < 0), eta = n1/n2
    return eta*d + (eta*cos_i - cos_t)[:, None]*normal


def _hit_rotations(crystal, d_world, n, orientation, tilt, rng):
    """Rotations of n crystals that a ray has hit: the orientations of
    `crystal_rotations()`, accepted in proportion to the projected area."""

    kept, missing, batch = [], n, n
    while missing > 0:
        R = crystal_rotations(batch, orientation, tilt, rng)
        area = crystal.projected_area(np.einsum("nji,j->ni", R, d_world))
        R = R[rng.random(batch)*crystal.max_projected_area < area][:missing]
        kept.append(R)
        missing -= len(R)
    return np.concatenate(kept) if kept else np.zeros((0, 3, 3))


def trace_crystals(sun_elevation, n, n_rays, orientation="random", tilt=0.0, aspect=1.0,
                   rng=None, max_events=30):
    """Monte Carlo ray trace of sunlight through hexagonal ice prisms.

    Parameters
    ----------
    sun_elevation : number
        Degrees.
    n : number
        Refractive index of ice.
    n_rays : int
        One ray per crystal. The sunlight is uniform, so a crystal is hit
        with a probability proportional to its projected area: the
        orientations are those of `crystal_rotations()` weighted with it,
        and every ray carries the same power.
    orientation, tilt : optional
        See `crystal_rotations()`.
    aspect : number, optional
        See `HexPrism`.
    rng : numpy Generator or seed, optional
    max_events : int, optional
        Rays still inside after this many internal reflections are
        dropped (a negligible fraction).

    Returns
    -------
    out : dict
        "direction" (m, 3): outgoing directions in the world frame;
        "entry", "exit": face indices (0-5 side, 6 upper, 7 lower basal;
        -1 entry for rays reflected outside); "reflections": number of
        internal reflections; "rotation": the crystal rotations.
    """

    rng = np.random.default_rng(rng)
    crystal = HexPrism(aspect)
    e = np.radians(sun_elevation)
    d_world = np.array([-np.cos(e), 0.0, -np.sin(e)])
    R = _hit_rotations(crystal, d_world, n_rays, orientation, tilt, rng)
    d = np.einsum("nji,j->ni", R, d_world)            # R^T d: into the crystal frame
    # entry face, in proportion to the projected area
    proj = np.clip(-(d @ crystal.normals.T), 0, None)*crystal.areas
    cdf = np.cumsum(proj, axis=1)
    face = np.sum(cdf < rng.random(n_rays)[:, None]*cdf[:, -1:], axis=1)
    p = crystal.sample_face(face, rng)
    nrm = crystal.normals[face]
    cos_i = -np.sum(d*nrm, axis=1)
    Rf, cos_t = _fresnel_unpolarized(cos_i, 1.0, n)
    refl = rng.random(n_rays) < Rf
    out_dir = np.zeros((n_rays, 3))
    entry = np.where(refl, -1, face)
    exit_face = np.where(refl, face, -1)
    n_refl = np.zeros(n_rays, int)
    out_dir[refl] = d[refl] + 2*cos_i[refl, None]*nrm[refl]
    inside = np.flatnonzero(~refl)
    d_in = _refract(d[inside], nrm[inside], cos_i[inside], cos_t[inside], 1/n)
    p_in = p[inside]
    done = np.zeros(n_rays, bool)
    done[refl] = True
    for _ in range(max_events):
        if not len(inside):
            break
        dn = d_in @ crystal.normals.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(dn > 1e-12, (crystal.offsets - p_in @ crystal.normals.T)/dn, np.inf)
        f = np.argmin(t, axis=1)
        p_in = p_in + t[np.arange(len(f)), f][:, None]*d_in
        nrm = crystal.normals[f]
        cos_i = np.sum(d_in*nrm, axis=1)
        Rf, cos_t = _fresnel_unpolarized(cos_i, n, 1.0)
        refl = rng.random(len(f)) < Rf
        leave = ~refl
        idx = inside[leave]
        out_dir[idx] = _refract(d_in[leave], -nrm[leave], cos_i[leave], cos_t[leave], n)
        exit_face[idx] = f[leave]
        done[idx] = True
        d_in = d_in[refl] - 2*cos_i[refl, None]*nrm[refl]
        p_in = p_in[refl]
        inside = inside[refl]
        n_refl[inside] += 1
    keep = done
    world = np.einsum("nij,nj->ni", R, out_dir)
    return {"direction": world[keep], "entry": entry[keep], "exit": exit_face[keep],
            "reflections": n_refl[keep], "rotation": R[keep]}


def sky_coordinates(directions, sun_elevation):
    """Where an observer sees light that travels along `directions`.

    Parameters
    ----------
    directions : array (m, 3)
        World frame, z up.
    sun_elevation : number
        Degrees.

    Returns
    -------
    azimuth, elevation, distance : arrays
        Azimuth from the sun and elevation of the apparent source (degrees),
        and its angular distance from the sun.
    """

    v = -np.asarray(directions, float)
    az = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    el = np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))
    e = np.radians(sun_elevation)
    sun = np.array([np.cos(e), 0.0, np.sin(e)])
    dist = np.degrees(np.arccos(np.clip(v @ sun, -1, 1)))
    return az, el, dist
