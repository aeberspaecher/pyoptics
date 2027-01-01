"""Results of traces and analyses (named tuples).
"""

from collections import namedtuple

import numpy as np


# results:
Rays = namedtuple("Rays", ["points", "directions", "opl"])

Rays.__doc__ = """Rays: start points and unit directions, shape (N, 3), and
the optical path already accumulated, shape (N,)."""

RayBundle = namedtuple("RayBundle", ["points", "directions", "opl", "valid", "n"])

RayBundle.__doc__ = """Rays traced through a System.

points : (S + 2, N, 3) array
    Start points (plane 0), intersections with the S surfaces and with the
    image plane (plane S + 1). NaN after a ray was lost.
directions : (S + 2, N, 3) array
    Unit directions behind each plane.
opl : (S + 2, N) array
    Accumulated optical path length.
valid : (N,) bool array
    Rays that reached the image plane (not vignetted, no misses, no TIR).
n : (S + 1,) array
    Refractive indices in front of the first surface and behind each surface.
"""

Paraxial = namedtuple("Paraxial", ["efl", "bfl", "ffl", "cardinal_points", "ep_z", "ep_radius",
                                   "xp_z", "xp_radius", "image_distance", "image_height",
                                   "magnification", "f_number", "na", "lagrange", "marginal",
                                   "chief", "matrix"])

Paraxial.__doc__ = """Paraxial (first order) properties of a System.

Attributes
----------
efl, bfl, ffl : effective, back and front focal length (bfl from the last
    vertex, ffl in front of the first vertex)
cardinal_points : abcd.CardinalPoints along the unfolded axis, z = 0 at the
    first vertex
ep_z, ep_radius : z position and radius of the entrance pupil
xp_z, xp_radius : z position (global) and radius of the exit pupil
image_distance : signed z distance of the paraxial image from the last vertex
image_height : paraxial chief ray height in the paraxial image plane
magnification : lateral magnification (0 for an object at infinity)
f_number : efl/(2*ep_radius) (working F-number 1/(2*na) for finite objects)
na : image space numerical aperture ``n'*|u'|`` of the marginal ray
lagrange : Lagrange invariant H = n*(u_chief*y_marginal - u_marginal*y_chief)
marginal, chief : (S, 2) arrays of the ray height y at each vertex and the
    slope u = dy/dz behind each surface
matrix : ABCD matrix (reduced angles n*theta, unfolded) from the first to
    the last vertex
"""

OPDMap = namedtuple("OPDMap", ["px", "py", "W"])

OPDMap.__doc__ = """OPD over the pupil: W[i, j] at (P_x, P_y) = (px[j], py[i]),
NaN outside the pupil and for vignetted rays."""

Pupil = namedtuple("Pupil", ["NA", "k", "phase", "mask"])

Pupil.__doc__ = """Exit pupil for pyoptics.imaging: image space NA, vacuum
wavenumber k and callables phase(P_x, P_y) (radians) and mask(P_x, P_y) of
the normalized imaging pupil coordinates, e.g.
imaging.get_psf(x, y, pupil.NA, pupil.k, pupil.mask, pupil.phase)."""

Seidel = namedtuple("Seidel", ["S", "total", "W040", "W131", "W222", "W220", "W311", "W",
                               "aspheric"])

Seidel.__doc__ = """Seidel sums.

Attributes
----------
S : (S_surfaces, 5) array of the contributions S_I...S_V of each surface
total : the five sums S_I (spherical aberration), S_II (coma), S_III
    (astigmatism), S_IV (Petzval curvature), S_V (distortion)
W040, W131, W222, W220, W311 : wavefront coefficients in waves at full
    aperture and the given field, in the OPD convention of this module
    (Welford's sums S_I...S_V are positive for undercorrected systems, which
    have W040 < 0 here)::

        W = W040 rho**4 + W131 H rho**3 cos(theta) + W222 H**2 rho**2 cos(theta)**2
            + W220 H**2 rho**2 + W311 H**3 rho cos(theta),
        W040 = -S_I/8, W131 = -S_II/2, W222 = -S_III/2, W220 = -(S_III + S_IV)/4,
        W311 = -S_V/2

    (divided by the wavelength), theta measured from the y axis.
W : (S_surfaces, 5) array of the per surface wavefront coefficients W040,
    W131, W222, W220, W311 in waves (they add up to the totals)
aspheric : (S_surfaces, 5) array, the part of S that comes from the
    departure of the surface from its vertex sphere (conic and A4 r**4);
    S - aspheric is the contribution of the vertex sphere

The contributions of a surface depend on the paraxial marginal and chief
rays that reach it, i.e. on the surfaces in front of it and on the stop;
only their sum is a property of the system (Welford).
"""

ThirdOrder = namedtuple("ThirdOrder", ["petzval_sum", "petzval_radius", "sagittal_radius",
                                       "tangential_radius", "medial_radius", "distortion"])

ThirdOrder.__doc__ = """Image surfaces and distortion from the Seidel sums.

Attributes
----------
petzval_sum : sum of c*(n' - n)/(n n') = sum(phi/(n n')) over the surfaces,
    i.e. S_IV/H**2 (for thin lenses in air sum(phi_k/n_k))
petzval_radius : radius of the Petzval surface, -1/(n'_k*petzval_sum),
    with the sign convention of the radii (R < 0: centre of curvature in
    -z, the image surface bends towards the lens, as for a positive singlet)
sagittal_radius, tangential_radius, medial_radius : radii of the third
    order sagittal, tangential and medial (best, midway) image surfaces,
    1/R_s = -n'_k (S_III + S_IV)/H**2, 1/R_t = -n'_k (3 S_III + S_IV)/H**2,
    1/R_m = -n'_k (2 S_III + S_IV)/H**2 (np.inf for a flat surface)
distortion : relative third order distortion at the field, (real chief ray
    height - paraxial image height)/paraxial image height = S_V/(2 n'_k u'_k
    eta'), with the paraxial marginal ray slope u'_k and image height eta'
    (> 0: pincushion, < 0: barrel)

n'_k is the image space index (signed, -n' behind an odd number of
mirrors). The astigmatic surfaces lie on the same side of the Petzval
surface, the tangential one three times as far away (Welford;
Kingslake and Johnson, ch. 4).
"""

SineCondition = namedtuple("SineCondition", ["py", "height", "sin_u", "sin_u_prime",
                                             "axis_crossing", "osc", "sine_defect",
                                             "herschel_defect"])

SineCondition.__doc__ = """Abbe's sine condition and Herschel's condition along real
rays from the axial object point (see `System.sine_condition()`).

Attributes
----------
py : (N,) array of the normalized pupil coordinates of the rays
height : (N,) array, the ray heights y in object space (object at
    infinity: the height of the collimated ray, otherwise the height at the
    first vertex plane)
sin_u, sin_u_prime : (N,) arrays of the direction sines (y direction
    cosines) in object and image space; sin_u = 0 for an object at infinity
axis_crossing : (N,) array, the z position where the image space ray
    crosses the axis (global z)
osc : (N,) array, Conrady's offence against the sine condition, the
    relative sagittal coma, coma_s = osc*eta' for small image heights
    eta'::

        osc = M/m * (l' - z_xp)/(L' - z_xp) - 1,

    with the "marginal magnification" M/m = (sin U/sin U')/(u/u') (finite
    object) or (h/sin U')/(h_p/u'_p) (object at infinity, h_p and u'_p of
    the paraxial marginal ray), the paraxial image l', the paraxial exit
    pupil z_xp and the axis crossing L' of the ray (the second factor
    accounts for the spherical aberration; 1 for an image space
    telecentric system)
sine_defect : (N,) array, M/m - 1 alone: zero at every aperture if the
    sine condition n h sin U = n' h' sin U' holds
herschel_defect : (N,) array, (sin^2(U/2)/sin^2(U'/2))/(u^2/u'^2) - 1,
    zero at every aperture if Herschel's condition
    n dz sin^2(U/2) = n' dz' sin^2(U'/2) holds, i.e. if the axial point
    stays sharp when the object moves along the axis (NaN for an object at
    infinity)

The direction sines and paraxial slopes are taken along the direction of
travel, so mirrors need no special treatment; the refractive indices
cancel in the ratios.
"""

ChromaticSeidel = namedtuple("ChromaticSeidel", ["C", "total", "axial", "lateral", "delta_n"])

ChromaticSeidel.__doc__ = """Primary (first order) chromatic aberrations.

Attributes
----------
C : (S_surfaces, 2) array of the contributions C_I (axial colour) and C_II
    (lateral colour) of each surface, C_I = A y Delta(dn/n), C_II = Abar y
    Delta(dn/n), with dn = n(short) - n(long) of the medium (Welford)
total : the two sums
axial : z position of the short wavelength paraxial image minus that of the
    long one, -C_I/(n'_k u'_k**2) (< 0 for an undercorrected positive lens)
lateral : paraxial chief ray height at the short wavelength minus that at
    the long one, in the image plane of the system, C_II/(n'_k u'_k) (with the
    slope u = dy/dz of this module; Welford's -C_II/(n'u') in his angle
    convention)
delta_n : (S + 1,) array of dn in object space and behind each surface
"""

Footprints = namedtuple("Footprints", ["fields", "centre", "radius", "total_radius", "ratio",
                                       "closeness"])

Footprints.__doc__ = """Ray footprints on the surfaces (local frames), see
`System.footprints()`.

Attributes
----------
fields : the fields traced
centre : (F, S, 2) array, centre (x, y) of the bounding box of the bundle of
    each field on each surface
radius : (F, S) array, radius sqrt(A/pi) of the circle with the area A of the
    footprint (convex hull of the ray hits)
total_radius : (S,) array, semi diameter filled by the rays of all fields
    (largest distance of a ray from the vertex), or the semi diameters of the
    surfaces (relative_to="aperture")
ratio : (F, S) array radius/total_radius, 1 at a pupil, near 0 at a field
    surface; ratio**2 is the share of the area that one field fills
closeness : (S,) array, the ratio averaged over the fields (NaN where all
    rays were lost)

Coordinate breaks report the footprint in their own frame.
"""

RealPupil = namedtuple("RealPupil", ["field", "z", "area", "width", "height", "rim", "chief"])

RealPupil.__doc__ = """The real entrance pupil of one field point, see
`System.real_entrance_pupil()`.

Attributes
----------
field : the field
z : where the object space chief ray (extended) crosses the axis; the
    paraxial entrance pupil position on the axis
area : area of the bundle that fills the stop, in a plane normal to the
    rays (the projected pupil that the field point sees)
width, height : sagittal (e1) and meridional (e2) extent of the bundle in
    that plane
rim : (n_rim, 2) array, the rim of the bundle in that plane, coordinates
    along e1 and e2 (the x and y axes turned with the rays, see
    `field_direction()`) relative to the chief ray
chief : Rays, the object space chief ray
"""

SpotDiagram = namedtuple("SpotDiagram", ["x", "y", "rms", "centroid"])

SpotDiagram.__doc__ = """Image plane intersections x, y relative to the chief
ray, RMS radius about the centroid and the centroid (x, y)."""

RayFan = namedtuple("RayFan", ["p", "ey", "ex"])

RayFan.__doc__ = """Transverse ray aberrations relative to the chief ray:
tangential fan ey(P_y = p, P_x = 0) and sagittal fan ex(P_x = p, P_y = 0)."""

RayMap = namedtuple("RayMap", ["x", "y", "opl", "points", "directions", "mask"])

RayMap.__doc__ = """Ray data interpolated onto a grid (x, y) of the image
plane (in its local frame): opl[i, j] at (x[j], y[i]) is the optical path of
the ray that arrives there, i.e. the phase of the field is k_0*opl
(geometrical optics). points and directions (shape opl.shape + (3,)) are the
global intersections with and unit directions behind the selected surface
of the same rays. NaN and mask False where no ray arrives."""


def _seidel_waves(S, wavelength):
    """Wavefront coefficients W040, W131, W222, W220, W311 (waves) of Seidel
    sums S_I...S_V (last axis), in the OPD convention of this module."""

    S = np.asarray(S, dtype=float)
    k = np.array([-1/8, -1/2, -1/2, 0.0, -1/2])/wavelength
    W = S*k
    W[..., 3] = -(S[..., 2] + S[..., 3])/4/wavelength

    return W


def _hull_area(Q):
    """Area of the convex hull of the points Q, shape (N, 2) (monotone chain)."""

    Q = np.unique(np.round(Q, 12), axis=0)
    if len(Q) < 3:
        return 0.0
    Q = Q[np.lexsort((Q[:, 1], Q[:, 0]))]

    def turn(o, a, b):
        return (a[0] - o[0])*(b[1] - o[1]) - (a[1] - o[1])*(b[0] - o[0])

    def half(points):
        h = []
        for q in points:
            while len(h) >= 2 and turn(h[-2], h[-1], q) <= 0:
                h.pop()
            h.append(q)
        return h[:-1]

    H = np.array(half(Q) + half(Q[::-1]))
    x, y = H[:, 0], H[:, 1]

    return 0.5*abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def asphere_strokes(ax, curve, at, size=7.0, color="k", lw=1.0):
    """Mark an aspheric surface in a drawn section: at each position in `at`
    a pair of short strokes across the surface line (the mark of the Zeiss
    lens sections, used by `System.draw()` and `off_axis.draw_layout()`).

    The strokes are a marker: their size is in points, the same at any scale
    of the drawing. Their direction is the normal of the drawn line for an
    equal aspect ratio of the axes.

    Parameters
    ----------
    ax : matplotlib axis
    curve : callable
        curve(t) -> (z, y), the drawn point of the surface at the parameter
        t (a length along the section, e.g. the height).
    at : sequence of numbers
        Parameters t of the marks.
    size : number, optional
        Length of the strokes in points; they are size/3 apart.
    color, lw : optional
    """

    from matplotlib.markers import MarkerStyle
    from matplotlib.path import Path
    from matplotlib.transforms import Affine2D

    pair = Path([(-0.5, -1/6), (0.5, -1/6), (-0.5, 1/6), (0.5, 1/6)],
                [Path.MOVETO, Path.LINETO, Path.MOVETO, Path.LINETO])
    for t0 in at:
        eps = 1e-4*max(abs(t0), 1e-9)
        p = np.asarray(curve(t0), float)
        dz, dy = np.asarray(curve(t0 + eps), float) - np.asarray(curve(t0 - eps), float)
        angle = np.arctan2(dz, -dy)  # direction of the normal of the drawn line
        marker = MarkerStyle(pair, transform=Affine2D().rotate(angle))
        ax.plot([p[0]], [p[1]], linestyle="none", marker=marker, markersize=size,
                markeredgewidth=lw, color=color)
