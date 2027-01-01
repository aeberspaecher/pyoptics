"""Form measurement of aspheres with a scanning probe.

A profilometer moves a probe across the surface, or turns the lens on a
spindle under a probe that moves radially, and records heights. The
result is compared with the design after two corrections: for the size of
the probe tip, and for the position of the part on the machine.

- `Asphere` is the design, z(r) = c r**2/(1 + sqrt(1 - (1 + K) c**2 r**2))
  + A4 r**4 + A6 r**6 + ...
- A tactile probe ends in a ball of the radius rho. It touches the surface
  not under its lowest point but where the slopes agree, so the machine
  records the path of the ball centre, the surface shifted by rho along
  its normal (`ball_path()`); `ball_correction()` goes back from the
  recorded path to the surface.
- `fit_position()` finds the position of the part (shift along x, y and z,
  tilt about x and y) for which the design fits the points best, and
  returns the form error that is left. For a surface near a sphere the
  shift and the tilt look almost the same; the condition number tells how
  well they can be separated.
- `spiral()` gives the points of a scan on a spindle, `spindle_error()` a
  radial and axial error motion of the spindle.
- `radius_error_signature()` is the residual left by a wrong tip radius.

Lengths are in mm, angles in rad.

References
----------
D. Malacara (ed.), "Optical Shop Testing", 3rd ed., Wiley (2007),
chapters on asphere testing and on contact profilometry.

ISO 10110-5 and ISO 10110-12, Optics and photonics: Preparation of
drawings, Surface form tolerances; Aspheric surfaces.
"""

import numpy as np


class Asphere:
    """Rotationally symmetric asphere.

    Parameters
    ----------
    R : number
        Vertex radius.
    conic : number, optional
    coefficients : sequence, optional
        A4, A6, ... of r**4, r**6, ...
    """

    def __init__(self, R, conic=0.0, coefficients=()):
        self.R, self.conic, self.coefficients = R, conic, tuple(coefficients)

    def sag(self, r):
        """Sag at the distance r from the axis."""

        r2 = np.asarray(r, dtype=float)**2
        c = 1/self.R
        z = c*r2/(1 + np.sqrt(1 - (1 + self.conic)*c**2*r2))
        return z + sum(a*r2**(j + 2) for j, a in enumerate(self.coefficients))

    def slope(self, r):
        """dz/dr."""
        r = np.asarray(r, dtype=float)
        c = 1/self.R
        s = c*r/np.sqrt(1 - (1 + self.conic)*c**2*r**2)
        return s + sum((2*j + 4)*a*r**(2*j + 3) for j, a in enumerate(self.coefficients))

    def best_fit_sphere(self, r_max):
        """Radius of the sphere through the vertex and the rim."""
        z = self.sag(r_max)
        return (r_max**2 + z**2)/(2*z)


def ball_path(surface, r, radius):
    """Path of the centre of a ball that rolls over the surface (above it, at
    larger z), minus the ball radius.

    Parameters
    ----------
    surface : Asphere
    r : array
        Contact points.
    radius : number

    Returns
    -------
    r_probe, z_probe : arrays
        Position of the lowest point of the ball for a ball at rest.
    """

    s = surface.slope(r)
    q = np.sqrt(1 + s**2)

    return np.asarray(r) - radius*s/q, surface.sag(r) + radius/q - radius


def ball_correction(r_probe, z_probe, radius):
    """Surface points from the path of the ball centre, from the slope of the
    recorded path itself (parallel curves have parallel tangents)."""

    s = np.gradient(z_probe, r_probe, edge_order=2)
    q = np.sqrt(1 + s**2)

    return r_probe + radius*s/q, z_probe + radius - radius/q


def radius_error_signature(surface, r, error):
    """Height error left when the true tip radius is larger than the assumed one by
    `error`: the surface is offset along its normal and shifted back at the
    vertex, error (sqrt(1 + slope**2) - 1) in z."""

    return error*(np.sqrt(1 + surface.slope(r)**2) - 1)


def spiral(r_max, n_turns, n_points):
    """Points (x, y, phi) of a spiral from the rim to the centre, for a part
    on a spindle and a probe that moves at a constant speed."""

    t = np.linspace(1, 0, n_points)
    phi = 2*np.pi*n_turns*(1 - t)

    return r_max*t*np.cos(phi), r_max*t*np.sin(phi), phi


def spindle_error(surface, x, y, phi, axial=0.0, radial=0.0, harmonic=2):
    """Height error of an imperfect spindle: an axial motion
    axial*cos(harmonic*phi), and a motion of the part along the radius under the probe,
    radial*cos(harmonic*phi), which acts through the slope."""

    c = np.cos(harmonic*np.asarray(phi))

    return axial*c + radial*c*surface.slope(np.hypot(x, y))


def place(surface, x, y, shift=(0.0, 0.0, 0.0), tilt=(0.0, 0.0), form=None):
    """Heights of a part that is shifted by (dx, dy, dz) and tilted by
    (a_x, a_y), small angles about the x and y axis, at the machine
    coordinates x, y.

    form : callable f(x, y), optional
        Form error in the coordinates of the part, added to its sag.
    """

    dx, dy, dz = shift
    ax, ay = tilt
    u, v = np.asarray(x, dtype=float) - dx, np.asarray(y, dtype=float) - dy
    f = (lambda a, b: 0.0) if form is None else form
    # a part rotated by small angles: x' = u + ay w, y' = v - ax w, z' = w - ay u + ax v
    w = surface.sag(np.hypot(u, v))
    for _ in range(8):
        # solve for the part coordinates (a, b) of the point above (u, v)
        a, b = u - ay*w, v + ax*w
        w = surface.sag(np.hypot(a, b)) + f(a, b)

    return dz + w - ay*a + ax*b


def fit_position(surface, x, y, z, fit_radius=False, iterations=6):
    """Position of a part from measured points, by nonlinear least squares.

    Parameters
    ----------
    surface : Asphere
    x, y, z : arrays
    fit_radius : bool, optional
        Fit also the curvature.
    iterations : int, optional

    Notes
    -----
    Combinations of shift and tilt that the data cannot determine (a sphere)
    get the smallest possible values.

    Returns
    -------
    dict
        shift (dx, dy, dz), tilt (a_x, a_y), curvature_error, residual (the
        form error in z), condition (condition number of the
        scaled problem).
    """

    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    scale = np.sqrt(np.mean(x**2 + y**2))
    n = 6 if fit_radius else 5
    p = np.zeros(6)
    steps = np.array([1e-4, 1e-4, 1.0, 1e-6, 1e-6, 1e-7/abs(surface.R)])

    def model(q):
        s = surface
        if q[5]:
            s = Asphere(1/(1/surface.R + q[5]), surface.conic, surface.coefficients)
        return place(s, x, y, q[:3], q[3:5])

    # units in which the parameters have heights of comparable size
    slope = scale/abs(surface.R)
    unit = np.array([1/slope, 1/slope, 1, 1/scale, 1/scale, 2/scale**2])
    for _ in range(iterations):
        J = np.empty((z.size, n))
        for k in range(n):
            e = np.zeros(6)
            e[k] = steps[k]
            J[:, k] = ((model(p + e) - model(p - e))/(2*steps[k])*unit[k]).ravel()
        dp = np.linalg.lstsq(J, (z - model(p)).ravel(), rcond=1e-7)[0]*unit[:n]
        p[:n] += dp
        if np.all(np.abs(dp/unit[:n]) < 1e-12):
            break

    return {"shift": p[:3].copy(), "tilt": p[3:5].copy(), "curvature_error": p[5],
            "residual": z - model(p), "condition": np.linalg.cond(J)}
