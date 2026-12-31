"""Centring of lenses and assemblies: what an autocollimator on a rotary
table sees, and how the centring errors follow from it.

Every spherical surface is described by its centre of curvature. A centred
system has all centres on one line, the optical axis; a centring error is
the lateral distance of a centre from an axis. The autocollimator projects
a reticle into the centre of curvature of a surface; the light hits the
surface at normal incidence and returns on itself, and when the lens turns
about the spindle axis, the image runs around a circle. Its radius is
proportional to the distance of the *image* of that centre, as seen
through all surfaces in front of it, from the spindle axis.

All relations are paraxial and linear. A surface of the curvature c between
the indices n and n' with its vertex at z and its centre of curvature at the
height d refracts a ray of the height y and the slope u as ::

    n' u' = n u - (n' - n) c (y - d)

(`trace_decentred()`). `centre_images()` images the centre of every surface
to the front of the system: the position z' of its image, where the
autocollimator has to be focused, and the matrix M with h' = M d for the
heights of the images. M is lower triangular, because the image of a
centre depends only on the surfaces in front of it, so `solve_centres()`
finds the real centres from the measured ones, front to back;
`noise_amplification()` tells how the reading noise grows on the way.

From the centres to errors on a drawing: `best_axis()` fits the optical
axis, `element_errors()` gives the decentre and the tilt of every element
or group relative to an axis, and `surface_tilt()` the tilt of a single
surface, `edge_wedge()` the difference in edge thickness that a mechanic
measures with a dial gauge. `runout()` and `fit_circle()` simulate and
evaluate the circle on the camera.

Lengths are in mm, angles in rad. Decentres may be complex numbers x + iy,
which carry both directions.

References
----------
H. H. Hopkins and H. J. Tiziani, "A theoretical and experimental study of
lens centring errors and their influence on optical image quality", Br. J.
Appl. Phys. 17, 33-54 (1966).

P. Langehanenberg et al., "Smart and precise alignment of optical systems",
Proc. SPIE 8884, 88842E (2013).

ISO 10110-6, Optics and photonics: Preparation of drawings for optical
elements and systems, Part 6: Centring tolerances.
"""

import numpy as np


class Stack:
    """Surfaces along an axis.

    Parameters
    ----------
    radii : sequence
        Radii of curvature (np.inf: plane), positive with the centre behind
        the vertex.
    thicknesses : sequence
        Distances between the vertices, one less than radii.
    indices : sequence
        Refractive index in front of the first and behind every surface,
        one more than radii.
    """

    def __init__(self, radii, thicknesses, indices):
        self.R = np.asarray(radii, dtype=float)
        self.n = np.asarray(indices, dtype=float)
        self.z = np.concatenate([[0.0], np.cumsum(thicknesses)])
        if len(self.z) != len(self.R) or len(self.n) != len(self.R) + 1:
            raise ValueError("need one thickness less and one index more than radii")
        if np.any(np.isinf(self.R)):
            raise ValueError("a plane has no centre of curvature; use a very large radius")
        self.c = 1/self.R
        self.centres = self.z + self.R

    def __len__(self):
        return len(self.R)


def trace_decentred(stack, y, u, z, d, first, last, backwards=False):
    """Paraxial ray through the surfaces first to last (inclusive), against the
    light (last <= first) with `backwards`.

    Parameters
    ----------
    stack : Stack
    y, u, z : numbers
        Height and slope dy/dz of the ray at the position z.
    d : array
        Heights of the centres of curvature.
    first, last : int
    backwards : bool, optional

    Returns
    -------
    y, u, z
        Behind the last surface, at its vertex.
    """

    step = -1 if backwards else 1
    for i in range(first, last + step, step):
        y = y + u*(stack.z[i] - z)
        z = stack.z[i]
        n1, n2 = stack.n[i], stack.n[i + 1]
        if step == 1:
            u = (n1*u - (n2 - n1)*stack.c[i]*(y - d[i]))/n2
        else:
            u = (n2*u + (n2 - n1)*stack.c[i]*(y - d[i]))/n1

    return y, u, z


def centre_images(stack):
    """Images of all centres of curvature as seen from the front.

    Returns
    -------
    z_image : array
        Axial positions of the images; a virtual or real position on the
        same axis as stack.z (inf if the image is at infinity).
    M : array (n, n)
        Heights of the images: h' = M d.

    Notes
    -----
    Light that goes to the image of the centre j hits the surface j at normal
    incidence.
    """

    n = len(stack)
    z_image = np.empty(n)
    M = np.zeros((n, n))
    for j in range(n):
        zc = stack.centres[j]
        if j == 0:
            z_image[0], M[0, 0] = zc, 1.0
            continue
        zero = np.zeros(n)
        # two rays through the centre on the axis, for the position and the magnification
        y, u, z = trace_decentred(stack, 0.0, 1.0, zc, zero, j - 1, 0, True)
        with np.errstate(divide="ignore"):
            z_image[j] = z - y/u
        # a ray from the off-axis centre with zero slope, and unit decentres in front
        def height(d, y0):
            yy, uu, zz = trace_decentred(stack, y0, 0.0, zc, d, j - 1, 0, True)
            return yy + uu*(z_image[j] - zz)
        M[j, j] = height(zero, 1.0)
        for i in range(j):
            e = zero.copy()
            e[i] = 1.0
            M[j, i] = height(e, 0.0)

    return z_image, M


def solve_centres(stack, heights):
    """Heights of the centres of curvature from those of their images."""

    return np.linalg.solve(centre_images(stack)[1].astype(complex if np.iscomplexobj(heights) else float), heights)


def noise_amplification(stack):
    """Standard deviation of every solved centre for a unit standard
    deviation of all measured image heights."""

    return np.sqrt(np.sum(np.linalg.inv(centre_images(stack)[1])**2, axis=1))


# --- the circle on the camera ---

def runout(height, angles, magnification=1.0, offset=0.0, noise=0.0, rng=None):
    """Positions of the reflected reticle on the camera while the table turns.

    Parameters
    ----------
    height : complex
        Height x + iy of the image of the centre at the table angle 0.
    angles : array
        Table angles (rad).
    magnification : number, optional
        Camera image over the height of the centre. Reflection doubles the
        displacement: 2 times the ratio of the focal lengths of the
        autocollimator and its head lens.
    offset : complex, optional
        Where the spindle axis falls on the camera.
    noise : number, optional
        Standard deviation per direction on the camera.

    Returns
    -------
    complex array
    """

    angles = np.asarray(angles, dtype=float)
    p = offset + magnification*height*np.exp(1j*angles)
    if noise:
        rng = np.random.default_rng() if rng is None else rng
        p = p + noise*(rng.standard_normal(angles.shape) + 1j*rng.standard_normal(angles.shape))

    return p


def fit_circle(positions, angles, magnification=1.0):
    """Height of the centre (complex) and the offset from the positions."""

    A = np.column_stack([magnification*np.exp(1j*np.asarray(angles)), np.ones(len(angles))])
    h, offset = np.linalg.lstsq(A, np.asarray(positions, dtype=complex), rcond=None)[0]

    return h, offset


# --- from centres to errors ---

def best_axis(z_centres, d, weights=None):
    """Line d = a + b z through the centres of curvature (least squares).

    Returns
    -------
    a, b : numbers
        Height at z = 0 and slope.
    """

    w = np.ones(len(d)) if weights is None else np.sqrt(np.asarray(weights, dtype=float))
    A = np.column_stack([np.ones(len(d)), z_centres])*w[:, None]
    a, b = np.linalg.lstsq(A.astype(np.asarray(d).dtype), np.asarray(d)*w, rcond=None)[0]

    return a, b


def element_errors(stack, d, first, last, axis=(0.0, 0.0)):
    """Decentre and tilt of a lens or group relative to an axis.

    The axis of the element is the line through the centres of curvature of
    its first and last surface.

    Parameters
    ----------
    stack : Stack
    d : array
        Heights of the centres.
    first, last : int
        Surfaces of the element.
    axis : (a, b), optional
        The reference axis a + b z.

    Returns
    -------
    decentre, tilt : numbers
        Height of the element axis over the reference axis at the middle of
        the element, and its slope against it.
    """

    z1, z2 = stack.centres[first], stack.centres[last]
    slope = (d[last] - d[first])/(z2 - z1)
    zm = 0.5*(stack.z[first] + stack.z[last])
    a, b = axis

    return d[first] + slope*(zm - z1) - (a + b*zm), slope - b


def surface_tilt(stack, d, index, axis=(0.0, 0.0)):
    """Tilt of a surface (the angle of its normal at the axis) against the
    axis a + b z."""

    a, b = axis

    return (d[index] - (a + b*stack.centres[index]))/stack.R[index]


def edge_wedge(stack, d, first, last, diameter):
    """Difference in edge thickness (full amplitude over the diameter) of the
    element between two surfaces, for a rim that is centred on the axis of
    the stack."""

    # each surface z = z_v + ((y - d)^2 - d^2)/(2 R): slope at the axis -d/R
    return np.abs(-d[last]/stack.R[last] + d[first]/stack.R[first])*diameter


def lens_displacement(stack, first, last, shift, tilt, pivot):
    """Changes of the heights of all centres when the lens first..last is moved
    by `shift` and turned by `tilt` about the axial position `pivot`."""

    d = np.zeros(len(stack), dtype=np.result_type(shift, tilt, float))
    i = slice(first, last + 1)
    d[i] = shift + tilt*(stack.centres[i] - pivot)

    return d
