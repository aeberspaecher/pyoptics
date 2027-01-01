"""The light microscope to first order: magnification, pupils, field,
resolution, depth of field, sampling and brightness.

A magnifier of focal length f shows an object under the angle h/f instead
of h/250 mm, the closest comfortable viewing distance: the angular
magnification is 250 mm/f (`magnifier_magnification()`). The compound
microscope adds a real intermediate image. Modern objectives are corrected
for infinity: the specimen sits in the front focal plane of the objective
(focal length f_obj), and a tube lens (f_tube = 200 mm for Nikon, Leica
and Thorlabs, 180 mm for Olympus, 165 mm for Zeiss) forms the intermediate
image with the magnification M_obj = f_tube/f_obj
(`objective_focal_length()`). An eyepiece of magnification 250 mm/f_eye
magnifies it once more (`total_magnification()`), or a camera records it.

The aperture stop sits in the back focal plane of the objective, a disk of
diameter 2 f_obj NA (`back_aperture_diameter()`); its image through the
tube lens and eyepiece is the exit pupil, the eyepoint or Ramsden disk,
of diameter 2 x 250 mm x NA/M_total (`exit_pupil_diameter()`). The field
stop of the eyepiece, in the intermediate image, has the diameter of the
field number FN; the object field is FN/M_obj (`field_of_view()`).

The lateral resolution is about 0.61 lambda/NA (Rayleigh), the depth of
field lambda n/NA**2 plus the term of the detector or the eye
(`depth_of_field()`). The eye resolves about one minute of arc at 250 mm,
so magnifications between 500 NA and 1000 NA show all the detail without
straining the eye; more is empty magnification (`useful_magnification()`).
A camera samples the image correctly when its pixel, referred to the
specimen, is at most lambda/(4 NA), half the period of the finest
frequency that the incoherent imaging passes (`nyquist_pixel()`). The
image brightness scales as (NA/M)**2 in transmitted light and as
NA**4/M**2 in epi-fluorescence (`relative_brightness()`).

Lengths in mm unless stated; wavelengths in µm where the docstring says
so.

References
----------
E. Hecht, "Optics", 5th ed., Pearson (2017), section 5.7.

M. Born and E. Wolf, "Principles of Optics", 7th ed., Cambridge
University Press (1999), section 6.6.

D. B. Murphy and M. W. Davidson, "Fundamentals of Light Microscopy and
Electronic Imaging", 2nd ed., Wiley-Blackwell (2013), chapters 4 to 6.

J. B. Pawley (ed.), "Handbook of Biological Confocal Microscopy", 3rd
ed., Springer (2006), chapter 4 (sampling).

ISO 10934:2020, "Microscopes - Vocabulary for light microscopy".
"""

import numpy as np

__all__ = ["NEAR_POINT", "TUBE_LENSES", "magnifier_magnification", "objective_focal_length",
           "total_magnification", "back_aperture_diameter", "exit_pupil_diameter", "field_of_view",
           "lateral_resolution", "depth_of_field", "useful_magnification", "nyquist_pixel",
           "relative_brightness", "microscope_system"]

NEAR_POINT = 250.0
"""Conventional viewing distance (mm) of the angular magnification."""

TUBE_LENSES = {"Nikon": 200.0, "Leica": 200.0, "Thorlabs": 200.0, "Olympus": 180.0, "Zeiss": 165.0}
"""Focal lengths (mm) of the tube lenses of infinity-corrected systems."""


def magnifier_magnification(f, relaxed=True, near_point=NEAR_POINT):
    """Angular magnification of a magnifier (loupe, eyepiece) of focal
    length f: near_point/f with the image at infinity (relaxed eye), or
    near_point/f + 1 with the image at the near point.

    Parameters
    ----------
    f : number or array
    relaxed : bool, optional
    near_point : number, optional

    Returns
    -------
    number or array
    """

    return near_point/np.asarray(f) + (0.0 if relaxed else 1.0)


def objective_focal_length(magnification, tube_lens=200.0):
    """Focal length of an infinity-corrected objective, f_tube/M_obj.

    Parameters
    ----------
    magnification : number or array
    tube_lens : number or str, optional
        Focal length (mm) or a maker from TUBE_LENSES.

    Returns
    -------
    number or array
    """

    f_t = TUBE_LENSES[tube_lens] if isinstance(tube_lens, str) else tube_lens
    return f_t/np.asarray(magnification, dtype=float)


def total_magnification(M_objective, M_eyepiece=10.0, tube_factor=1.0):
    """Visual magnification of a compound microscope.

    Parameters
    ----------
    M_objective, M_eyepiece : numbers or arrays
    tube_factor : number, optional
        Intermediate magnification of the tube (1 without a zoom changer).

    Returns
    -------
    number or array
    """

    return np.asarray(M_objective)*tube_factor*np.asarray(M_eyepiece)


def back_aperture_diameter(NA, f_objective):
    """Diameter of the back focal plane (pupil) of an objective, 2 f NA
    (Abbe's sine condition).

    Parameters
    ----------
    NA, f_objective : numbers or arrays

    Returns
    -------
    number or array
    """

    return 2*np.asarray(f_objective)*np.asarray(NA)


def exit_pupil_diameter(NA, M_total, near_point=NEAR_POINT):
    """Diameter of the exit pupil (eyepoint) of a visual microscope,
    2 near_point NA/M_total.

    Parameters
    ----------
    NA, M_total : numbers or arrays
    near_point : number, optional

    Returns
    -------
    number or array
    """

    return 2*near_point*np.asarray(NA)/np.asarray(M_total)


def field_of_view(field_number, M_objective, tube_factor=1.0):
    """Diameter of the object field, FN/(M_obj tube_factor).

    Parameters
    ----------
    field_number : number
        Diameter of the field stop of the eyepiece (mm), typically 18 to 26.
    M_objective : number or array
    tube_factor : number, optional

    Returns
    -------
    number or array
    """

    return field_number/(np.asarray(M_objective)*tube_factor)


def lateral_resolution(wavelength, NA, criterion="rayleigh", NA_condenser=None):
    """Lateral resolution of a microscope.

    Parameters
    ----------
    wavelength : number or array
        In any unit; the result has the same unit.
    NA : number or array
    criterion : {"rayleigh", "abbe", "sparrow"}, optional
        Rayleigh: 0.61 lambda/NA (two incoherent points, the first zero of
        the Airy pattern on the other point); Abbe: lambda/(NA + NA_cond),
        the finest grating period (lambda/(2 NA) with a full condenser);
        Sparrow: 0.47 lambda/NA (the dip between two points vanishes).
    NA_condenser : number, optional
        For Abbe's criterion; default: equal to NA.

    Returns
    -------
    number or array
    """

    wl, NA = np.asarray(wavelength, dtype=float), np.asarray(NA, dtype=float)
    if criterion == "rayleigh":
        return 0.61*wl/NA
    if criterion == "sparrow":
        return 0.47*wl/NA
    if criterion == "abbe":
        return wl/(NA + (NA if NA_condenser is None else NA_condenser))
    raise ValueError("criterion must be 'rayleigh', 'abbe' or 'sparrow'")


def depth_of_field(wavelength, NA, n=1.0, M=None, e=None):
    """Depth of field, lambda n/NA**2 + n e/(M NA): the wave-optical term
    and, with a magnification M and the smallest resolvable distance e of
    the detector in the image plane (a pixel), the geometrical term.

    Parameters
    ----------
    wavelength : number or array
        (µm, as e.)
    NA : number or array
    n : number, optional
        Immersion index.
    M, e : numbers, optional
        Lateral magnification onto the detector and its resolution (µm).

    Returns
    -------
    number or array
        Same unit as the wavelength.
    """

    NA = np.asarray(NA, dtype=float)
    d = np.asarray(wavelength)*n/NA**2
    if M is not None and e is not None:
        d = d + n*e/(np.asarray(M)*NA)
    return d


def useful_magnification(NA):
    """Range of useful visual magnification, 500 NA to 1000 NA: the eye then
    sees the resolved detail under 2 to 4 minutes of arc.

    Parameters
    ----------
    NA : number or array

    Returns
    -------
    (low, high)
    """

    NA = np.asarray(NA, dtype=float)
    return 500*NA, 1000*NA


def nyquist_pixel(wavelength, NA, M=1.0):
    """Largest pixel that samples the incoherent image without aliasing:
    lambda/(4 NA) in the specimen (the cutoff frequency is 2 NA/lambda),
    times the magnification on the sensor.

    Parameters
    ----------
    wavelength : number or array
        Emission wavelength in the unit of the other lengths.
    NA : number or array
    M : number or array, optional

    Returns
    -------
    number or array
        Same unit as the wavelength.
    """

    return np.asarray(wavelength)/(4*np.asarray(NA))*np.asarray(M)


def relative_brightness(NA, M, mode="transmitted"):
    """Image brightness up to a constant: (NA/M)**2 for transmitted light
    (the étendue of a pixel), NA**4/M**2 for epi-fluorescence (the objective
    collects with NA**2 and concentrates the excitation with NA**2).

    Parameters
    ----------
    NA, M : numbers or arrays
    mode : {"transmitted", "fluorescence"}, optional

    Returns
    -------
    number or array
    """

    NA, M = np.asarray(NA, dtype=float), np.asarray(M, dtype=float)
    if mode == "transmitted":
        return (NA/M)**2
    if mode == "fluorescence":
        return NA**4/M**2
    raise ValueError("mode must be 'transmitted' or 'fluorescence'")


def microscope_system(M_objective, NA, M_eyepiece=10.0, field_number=22.0, tube_lens=200.0,
                      tube_gap=100.0):
    """Paraxial layout of an infinity-corrected visual microscope as a list
    of `pyoptics.stops` elements: objective (thin lens, the specimen in its
    front focal plane at z = 0), aperture stop in its back focal plane of
    radius f_obj NA, tube lens tube_gap behind the stop, field stop of
    diameter FN in the intermediate image, eyepiece one focal length
    behind it. The rims of the lenses are made large enough not to clip.

    Parameters
    ----------
    M_objective, NA : numbers
    M_eyepiece : number, optional
    field_number : number, optional
    tube_lens : number or str, optional
        Focal length (mm) or a maker from TUBE_LENSES.
    tube_gap : number, optional
        Distance from the back focal plane of the objective to the tube
        lens.

    Returns
    -------
    elements : list of pyoptics.stops.Element
    z_object : number
        Position of the specimen (0).
    """

    from . import stops as st

    if isinstance(tube_lens, str):
        tube_lens = TUBE_LENSES[tube_lens]
    f_o = objective_focal_length(M_objective, tube_lens)
    f_e = NEAR_POINT/M_eyepiece
    z_o = f_o
    z_stop = 2*f_o
    z_t = z_stop + tube_gap
    z_img = z_t + tube_lens
    z_e = z_img + f_e
    big = 1e3
    els = [st.lens(z_o, f_o, big, "objective"), st.aperture(z_stop, f_o*NA, "back aperture"),
           st.lens(z_t, tube_lens, big, "tube lens"), st.aperture(z_img, field_number/2, "field stop"),
           st.lens(z_e, f_e, big, "eyepiece")]
    return els, 0.0
