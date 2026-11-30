"""Fisheye lenses: projections, image heights and relative illumination.

A fisheye lens sees a hemisphere or more: its field angle theta, measured
from the axis, goes to 90 degrees and beyond (a full field of 180 to 220
degrees). The rectilinear law h = f*tan(theta) of ordinary lenses cannot
do that (the image height diverges at 90 degrees), so a fisheye maps the
angle to the image height with another projection (`image_height()`):

- equidistant h = f*theta (also the F-theta law of scan lenses),
- equisolid angle h = 2f*sin(theta/2): equal solid angles on equal image
  areas, the usual law of photographic fisheyes,
- stereographic h = 2f*tan(theta/2): conformal (small circles stay circles),
- orthographic h = f*sin(theta): the law of an aplanatic lens, only to 90
  degrees,
- rectilinear h = f*tan(theta), for comparison.

All have h = f*theta to first order, they differ in the barrel distortion
that they build in. Locally a projection scales the image by dh/dtheta in
the radial (meridional) direction and by h/sin(theta) in the sagittal
direction (`local_scales()`): equisolid keeps their product, the area per
solid angle, at f**2 over the whole field, stereographic keeps their ratio
at 1.

Rays from beyond 90 degrees come from behind the front vertex plane and
travel towards -z; a strongly curved negative front meniscus bends them
into the lens. The real entrance pupil moves forwards and turns towards
the field, and its area seen from the field point grows; this is what
`raytrace.System(..., wide_angle=True)` follows when it aims the rays
(`raytrace.field_direction()` and `System.real_entrance_pupil()`).

`relative_illumination()` gives the image irradiance of a uniform scene
from conservation of etendue: the power from the solid angle dOmega
through the projected pupil area A(theta) lands on the image area h dh
dphi, so E(theta) is proportional to A(theta) sin(theta)/(h dh/dtheta),
exact for unvignetted bundles and lossless surfaces. For the equisolid
law sin(theta)/(h dh/dtheta) = 1/f**2 and the illumination is the
projected pupil area alone: a fisheye whose pupil grows as 1/cos(theta)
would show no fall-off at all, instead of the cos**4 of a rectilinear
lens.

`fisheye_lens()` is the 190 degree equisolid lens (f = 8 mm, f/4, six
elements in five groups, a 23.6 mm image circle) designed in notebook 437
(fisheye lenses) with `lens_optimization.projection()`.

Lengths in the unit of the system (mm), angles in radians.

References
----------
K. Miyamoto, "Fish eye lens", J. Opt. Soc. Am. 54, 1060-1061 (1964).

R. Kingslake, "A History of the Photographic Lens", Academic Press
(1989), chapter on wide angle and fisheye lenses.

W. J. Smith, "Modern Lens Design", 2nd ed., McGraw-Hill (2005), section
on fisheye lenses.

J. Kumler and M. Bauer, "Fish-eye lens designs and their relative
performance", Proc. SPIE 4093, 360-369 (2000).
"""

import numpy as np

from .raytrace import Rays

__all__ = ["PROJECTIONS", "image_height", "field_angle", "local_scales", "chief_ray_heights",
           "projection_error", "projection_distortion", "relative_illumination",
           "fisheye_lens", "DESIGN"]

PROJECTIONS = ("rectilinear", "equidistant", "equisolid", "stereographic", "orthographic")


def _check(projection):
    if projection not in PROJECTIONS:
        raise ValueError("projection must be one of {}".format(", ".join(PROJECTIONS)))


def image_height(theta, f, projection="equisolid"):
    """Image height of the field angle theta in a projection.

    Parameters
    ----------
    theta : number or array
        Field angle(s) in radians.
    f : number
        Focal length.
    projection : str, optional
        One of `PROJECTIONS`.

    Returns
    -------
    h : number or array
        Image height (NaN where the projection does not reach: rectilinear
        at and beyond 90 degrees, orthographic beyond).
    """

    _check(projection)
    t = np.asarray(theta, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        if projection == "rectilinear":
            h = np.where(np.abs(t) < np.pi/2, f*np.tan(t), np.nan)
        elif projection == "equidistant":
            h = f*t
        elif projection == "equisolid":
            h = 2*f*np.sin(t/2)
        elif projection == "stereographic":
            h = 2*f*np.tan(t/2)
        else:
            h = np.where(np.abs(t) <= np.pi/2, f*np.sin(t), np.nan)

    return h[()] if h.ndim == 0 else h


def field_angle(h, f, projection="equisolid"):
    """Field angle of the image height h in a projection (the inverse of
    `image_height()`).

    Parameters
    ----------
    h : number or array
        Image height(s).
    f : number
        Focal length.
    projection : str, optional
        One of `PROJECTIONS`.

    Returns
    -------
    theta : number or array
        Field angle in radians (NaN beyond the reach of the projection).
    """

    _check(projection)
    x = np.asarray(h, float)/f
    with np.errstate(invalid="ignore"):
        if projection == "rectilinear":
            t = np.arctan(x)
        elif projection == "equidistant":
            t = x
        elif projection == "equisolid":
            t = 2*np.arcsin(x/2)
        elif projection == "stereographic":
            t = 2*np.arctan(x/2)
        else:
            t = np.arcsin(x)

    return t[()] if t.ndim == 0 else t


def local_scales(theta, f, projection="equisolid"):
    """Radial and sagittal scale of a projection at the field angle theta.

    Parameters
    ----------
    theta : number or array
        Field angle(s) in radians.
    f : number
        Focal length.
    projection : str, optional
        One of `PROJECTIONS`.

    Returns
    -------
    radial : number or array
        dh/dtheta, image length per radian along the meridian.
    sagittal : number or array
        h/sin(theta), image length per radian across it (f on the axis).
    """

    _check(projection)
    t = np.asarray(theta, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        if projection == "rectilinear":
            radial = f/np.cos(t)**2
            sagittal = f/np.cos(t)
        elif projection == "equidistant":
            radial = np.full_like(t, f)
            sagittal = np.where(t == 0, f, f*t/np.sin(t))
        elif projection == "equisolid":
            radial = f*np.cos(t/2)
            sagittal = f/np.cos(t/2)
        elif projection == "stereographic":
            radial = f/np.cos(t/2)**2
            sagittal = f/np.cos(t/2)**2
        else:
            radial = f*np.cos(t)
            sagittal = np.full_like(t, f)
    if radial.ndim == 0:
        return radial[()], sagittal[()]

    return radial, sagittal


def _chief_hits(system, fields):
    """Image plane points and directions of the chief rays at the y fields."""

    fields = np.atleast_1d(np.asarray(fields, float))
    rays = [system.rays(float(f), 0.0, 0.0) for f in fields]
    joined = Rays(np.concatenate([np.reshape(r.points, (-1, 3)) for r in rays]),
                  np.concatenate([np.reshape(r.directions, (-1, 3)) for r in rays]),
                  np.concatenate([np.reshape(r.opl, -1) for r in rays]))

    return system._image_hits(system.trace(joined, clip=False))


def chief_ray_heights(system, fields):
    """Real chief ray image heights.

    Parameters
    ----------
    system : raytrace.System
        Lens with the object at infinity (``wide_angle=True`` for fields
        near and beyond 90 degrees).
    fields : number or array
        y field angles in radians.

    Returns
    -------
    array
        y image heights in the image plane.
    """

    return _chief_hits(system, fields)[0][:, 1]


def projection_error(system, fields, projection="equisolid", efl=None):
    """Deviation of the chief ray image height from a projection.

    Parameters
    ----------
    system : raytrace.System
    fields : number or array
        y field angles in radians.
    projection : str, optional
        One of `PROJECTIONS`.
    efl : number, optional
        Focal length of the projection. Default: the paraxial focal length
        of the system.

    Returns
    -------
    array
        h(theta) - h_projection(theta).
    """

    f = system.paraxial(0.0).efl if efl is None else efl
    fields = np.atleast_1d(np.asarray(fields, float))

    return chief_ray_heights(system, fields) - image_height(fields, f, projection)


def projection_distortion(system, fields, projection="equisolid", efl=None):
    """Distortion against a projection in per cent.

    Parameters
    ----------
    system : raytrace.System
    fields : number or array
        y field angles in radians (nonzero).
    projection : str, optional
        One of `PROJECTIONS`.
    efl : number, optional
        Default: the paraxial focal length.

    Returns
    -------
    array
        100*(h - h_projection)/h_projection.
    """

    f = system.paraxial(0.0).efl if efl is None else efl
    fields = np.atleast_1d(np.asarray(fields, float))

    return 100*projection_error(system, fields, projection, f)/image_height(fields, f, projection)


def relative_illumination(system, fields, n_rim=64, step=None):
    """Image irradiance of a uniform (Lambertian) scene, relative to the axis.

    From conservation of etendue: E(theta) is proportional to
    A(theta)*sin(theta)/(h*dh/dtheta), with the area A of the real entrance
    pupil normal to the rays (`raytrace.System.real_entrance_pupil()`) and
    the real chief ray height h (derivative by central differences). On
    the axis the limit is A(0)/f**2. Unvignetted bundles that fill the
    stop and lossless surfaces (no Fresnel losses).

    Parameters
    ----------
    system : raytrace.System
        Rotationally symmetric lens with the object at infinity.
    fields : number or array
        y field angles in radians.
    n_rim : int, optional
        Rays on the rim of the pupil.
    step : number, optional
        Field step of the derivative (default: 0.1 degrees).

    Returns
    -------
    ri : array
        Relative illumination, 1 on the axis.
    area : array
        Projected pupil areas A(theta).
    """

    step = np.radians(0.1) if step is None else step
    fields = np.atleast_1d(np.asarray(fields, float))
    area = np.array([system.real_entrance_pupil(float(t), n_rim).area for t in fields])
    a0 = system.real_entrance_pupil(0.0, n_rim).area
    f = system.paraxial(0.0).efl
    ri = np.empty(len(fields))
    for k, t in enumerate(fields):
        if abs(t) < step:
            ri[k] = area[k]/a0
            continue
        h, hp, hm = chief_ray_heights(system, [t, t + step, t - step])
        dh = (hp - hm)/(2*step)
        ri[k] = area[k]*np.sin(t)/(h*dh)*f**2/a0

    return ri, area


# DESIGN: the lens of notebook 437 (fisheye lenses): (R, thickness, glass,
# semi diameter) per surface, glass None for air, "stop" for the stop.
# Optimized in field stages from 40 to 95 degrees (monochromatic, f/6),
# then at f/4 with the F, d and C lines; the rear of the front meniscus is
# used almost to its equator (20.1 of R = 20.2 mm).
DESIGN = (
    (74.25208833245235, 5.609252991205524, 'N-LAK9', 43.9),
    (20.206695356771235, 16.27808479506223, None, 20.2),
    (40.22996281267203, 3.769484045220684, 'N-LAK9', 17.9),
    (11.760762659721596, 18.36515619545489, None, 11.3),
    (31.208052767650972, 13.997821416355025, 'N-SF6', 8.0),
    (-68.54355877089331, 2.3066296665768498, None, 4.5),
    (np.inf, 5.2256329576951925, 'stop', 2.827944),
    (28.795568754606798, 5.7186048945905466, 'N-PSK53A', 6.8),
    (-9.712649794618574, 4.225451457805505, 'N-SF6', 7.2),
    (-39.512185166814206, 0.6555633867138526, None, 9.1),
    (22.020512812166828, 3.744305377043978, 'N-LAK9', 10.7),
    (42.81873390549965, 15.104012816278763, None, 10.6),
)


def fisheye_lens(wavelength=587.56e-6, field_angle=np.radians(95.0)):
    """The 190 degree equisolid fisheye lens of notebook 437 (fisheye lenses).

    f = 8 mm, f/4, six elements of SCHOTT glasses (two negative N-LAK9
    menisci, a thick N-SF6 lens, the stop, a cemented N-PSK53A/N-SF6
    doublet and an N-LAK9 meniscus), 95 mm long, a 23.6 mm image circle
    (a full frame circular fisheye).

    Parameters
    ----------
    wavelength : number, optional
        Wavelength in mm (default: the helium d line).
    field_angle : number, optional
        Maximum field angle (radians) of the system.

    Returns
    -------
    raytrace.System
        With ``wide_angle=True``.
    """

    from . import glasses
    from .raytrace import Surface, System

    surfaces, stop = [], None
    for i, (R, t, glass, sd) in enumerate(DESIGN):
        if glass == "stop":
            stop = i
            surfaces.append(Surface(R, t, semi_diameter=sd, label="stop"))
        elif glass is None:
            surfaces.append(Surface(R, t, n_after=1.0, semi_diameter=sd))
        else:
            surfaces.append(Surface(R, t, material=glasses.get(glass), semi_diameter=sd))

    return System(surfaces, stop, wavelength, field_angle=field_angle, wide_angle=True)
