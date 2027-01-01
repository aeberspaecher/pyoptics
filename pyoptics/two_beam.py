"""Two-beam interference: fringes, their visibility, and the step from two
beams to many (speckle).

Two mutually coherent beams of intensities I_1 and I_2 superpose to ::

    I = I_1 + I_2 + 2 sqrt(I_1 I_2) abs(mu) cos(psi) cos(phi),

with the phase difference phi, the degree of coherence mu of the two beams
and the angle psi between their (linear) polarizations. The **visibility**
of the fringes, V = (I_max - I_min)/(I_max + I_min), is ::

    V = 2 sqrt(I_1 I_2)/(I_1 + I_2) abs(mu) cos(psi)

(`visibility()`, `two_beam_intensity()`). Two plane waves crossing at the
full angle theta make fringes of the period lambda/(2 sin(theta/2))
(`fringe_period()`).

Two ways to make two coherent beams from one source:

- **Division of the wavefront** (Young's double slit, Fresnel's biprism,
  Lloyd's mirror): two parts of the same wavefront. Fringes of the period
  lambda L/d at the distance L behind two slits d apart; an incoherent
  source of width s at the distance R reduces their visibility to
  abs(sinc(d s/(lambda R))) (`young_fringes()`, `young_visibility()`), the
  van Cittert-Zernike theorem for a slit source.
- **Division of the amplitude** (Michelson, Mach-Zehnder, thin films):
  a beam splitter. A Michelson interferometer with the mirror distance
  difference d shows rings of equal inclination, 2 d cos(theta) = m lambda
  (`michelson_rings()`, `michelson_ring_radii()`); a thin wedge or a lens
  on a plate fringes of equal thickness (`newton_rings()`,
  `newton_ring_radii()`).

A finite bandwidth limits the path difference over which fringes are
visible to the coherence length, about lambda**2/dlambda; notebook 121
(coherence and stellar interferometry) treats coherence in depth with
`pyoptics.coherence`.

The sum of many beams with random phases is **speckle**: its intensity
follows the exponential distribution for many beams, the arcsine
distribution for two equal ones (`random_phasor_intensities()`,
`two_phasor_pdf()`).

Conventions: intensities in arbitrary units; lengths in the same unit.

References
----------
E. Hecht, "Optics", 5th ed., Pearson (2017), chapter 9.

M. Born and E. Wolf, "Principles of Optics", 7th ed., Cambridge University
Press (1999), chapter 7.

J. W. Goodman, "Speckle Phenomena in Optics", 2nd ed., SPIE Press (2020),
chapter 2.

J. W. Goodman, "Statistical Optics", 2nd ed., Wiley (2015), chapter 5.
"""

import numpy as np

__all__ = ["fringe_period", "visibility", "two_beam_intensity", "young_fringes", "young_visibility",
           "michelson_rings", "michelson_ring_radii", "newton_rings", "newton_ring_radii",
           "random_phasor_intensities", "two_phasor_pdf"]


def fringe_period(wavelength, angle):
    """Period lambda/(2 sin(theta/2)) of the fringes of two plane waves
    crossing at the full angle theta.

    Parameters
    ----------
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    angle : number or array
        Full angle between the beams (radians).

    Returns
    -------
    array
    """

    return wavelength/(2*np.sin(np.asarray(angle)/2))


def visibility(I1, I2, mu=1.0, polarization_angle=0.0):
    """Fringe visibility 2 sqrt(I1 I2)/(I1 + I2) abs(mu) abs(cos(psi)).

    Parameters
    ----------
    I1, I2 : numbers or arrays
        Intensities of the two beams.
    mu : complex, optional
        Degree of coherence between the beams.
    polarization_angle : number, optional
        Angle psi between the linear polarizations (radians).

    Returns
    -------
    array
    """

    I1, I2 = np.asarray(I1, dtype=float), np.asarray(I2, dtype=float)
    return 2*np.sqrt(I1*I2)/(I1 + I2)*np.abs(mu)*np.abs(np.cos(polarization_angle))


def two_beam_intensity(I1, I2, phase, mu=1.0, polarization_angle=0.0):
    """Intensity of two superposed beams,
    I1 + I2 + 2 sqrt(I1 I2) abs(mu) cos(psi) cos(phase + arg(mu)).

    Parameters
    ----------
    I1, I2 : numbers or arrays
    phase : number or array
        Phase difference (radians).
    mu : complex, optional
    polarization_angle : number, optional

    Returns
    -------
    array
    """

    return (I1 + I2 + 2*np.sqrt(np.asarray(I1)*I2)*np.abs(mu)*np.cos(polarization_angle)
            * np.cos(np.asarray(phase) + np.angle(mu)))


def young_fringes(x, wavelength, slit_distance, screen_distance, slit_width=0.0, source_width=0.0,
                  source_distance=np.inf):
    """Far-field intensity behind two slits (Fraunhofer, small angles): the
    single slit envelope times the two-beam fringes,
    sinc(w x/(lambda L))**2 (1 + V cos(2 pi d x/(lambda L))), with the
    visibility V of `young_visibility()` for a uniform incoherent slit
    source; normalized to 1 at x = 0 for a point source.

    Parameters
    ----------
    x : array
        Position on the screen.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    slit_distance : number
        Centre distance d of the slits.
    screen_distance : number
        Distance L to the screen.
    slit_width : number, optional
        Width w of each slit (0: narrow slits, no envelope).
    source_width : number, optional
        Width s of a uniform, spatially incoherent source (parallel to the
        slits' separation).
    source_distance : number, optional
        Distance R from the source to the slits.

    Returns
    -------
    array
    """

    x = np.asarray(x, dtype=float)
    u = x/(wavelength*screen_distance)
    V = young_visibility(slit_distance, source_width, source_distance, wavelength, signed=True)
    return np.sinc(slit_width*u)**2*(1 + V*np.cos(2*np.pi*slit_distance*u))/2


def young_visibility(slit_distance, source_width, source_distance, wavelength, signed=False):
    """Visibility abs(sinc(d s/(lambda R))) of Young's fringes with a uniform,
    spatially incoherent slit source of width s at the distance R (the van
    Cittert-Zernike theorem).

    Parameters
    ----------
    slit_distance : number or array
    source_width : number or array
    source_distance : number
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    signed : bool, optional
        Return the sinc with its sign (negative: the fringes are shifted by
        half a period).

    Returns
    -------
    array
    """

    v = np.sinc(np.asarray(slit_distance)*np.asarray(source_width)/(wavelength*source_distance))
    return v if signed else np.abs(v)


def michelson_rings(r, wavelength, mirror_distance, focal_length, I1=0.5, I2=0.5):
    """Fringes of equal inclination of a Michelson interferometer, seen in
    the focal plane of a lens of focal length f: the path difference is
    2 d cos(theta) with tan(theta) = r/f.

    Parameters
    ----------
    r : array
        Radius in the focal plane.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    mirror_distance : number
        Difference d of the arm lengths.
    focal_length : number
    I1, I2 : numbers, optional

    Returns
    -------
    array
    """

    theta = np.arctan(np.asarray(r, dtype=float)/focal_length)
    return two_beam_intensity(I1, I2, 4*np.pi*mirror_distance*np.cos(theta)/wavelength)


def michelson_ring_radii(wavelength, mirror_distance, focal_length, n_rings=5):
    """Radii of the bright rings (2 d cos(theta) = m lambda) from the centre
    outwards.

    Parameters
    ----------
    wavelength, mirror_distance, focal_length : numbers
        Vacuum wavelength in the unit of the other lengths.
    n_rings : int, optional

    Returns
    -------
    array
    """

    m_max = np.floor(2*mirror_distance/wavelength)
    m = m_max - np.arange(n_rings)
    if 2*mirror_distance/wavelength == m_max:     # a bright centre is ring 0
        m = m[1:]
    cos_t = m*wavelength/(2*mirror_distance)
    return focal_length*np.tan(np.arccos(cos_t))


def newton_rings(r, wavelength, radius, n_lens=1.5, n_plate=1.5):
    """Newton's rings in reflection: a spherical surface of radius R on a
    flat plate, air gap h = r**2/(2R); the reflection at the plate has the
    extra phase pi, so the centre is dark. The two reflections have the
    Fresnel intensities of the glass-air and air-glass surfaces.

    Parameters
    ----------
    r : array
        Radius from the contact point.
    wavelength : number
        Vacuum wavelength in the unit of the other lengths.
    radius : number
        Radius of curvature R of the lens surface.
    n_lens, n_plate : numbers, optional

    Returns
    -------
    array
        Reflected intensity for unit incident intensity.
    """

    h = np.asarray(r, dtype=float)**2/(2*radius)
    r1 = ((n_lens - 1)/(n_lens + 1))**2
    r2 = ((n_plate - 1)/(n_plate + 1))**2
    return two_beam_intensity(r1, (1 - r1)**2*r2, 4*np.pi*h/wavelength + np.pi)


def newton_ring_radii(wavelength, radius, n_rings=5, dark=True):
    """Radii of Newton's rings in reflection: dark at sqrt(m lambda R),
    bright at sqrt((m + 1/2) lambda R), m = 0, 1, ...

    Parameters
    ----------
    wavelength, radius : numbers
        Vacuum wavelength in the unit of the other lengths.
    n_rings : int, optional
    dark : bool, optional

    Returns
    -------
    array
    """

    m = np.arange(n_rings) + (0.0 if dark else 0.5)
    return np.sqrt(m*wavelength*radius)


def random_phasor_intensities(n_beams, n_samples, rng=None, amplitudes=None):
    """Intensities abs(sum a_k exp(i phi_k))**2 of sums of n_beams phasors with
    independent, uniformly distributed phases.

    Parameters
    ----------
    n_beams : int
    n_samples : int
    rng : numpy Generator, optional
    amplitudes : array, optional
        Amplitudes a_k; default 1/sqrt(n_beams) (mean intensity 1).

    Returns
    -------
    array (n_samples,)
    """

    rng = np.random.default_rng(rng)
    a = np.full(n_beams, 1/np.sqrt(n_beams)) if amplitudes is None else np.asarray(amplitudes, dtype=float)
    phi = rng.uniform(0, 2*np.pi, (n_samples, n_beams))
    return np.abs(np.exp(1j*phi) @ a)**2


def two_phasor_pdf(I, mean=1.0):
    """Probability density of the intensity of two equal phasors with a
    random phase difference, the arcsine law 1/(pi sqrt(I (2<I> - I))) on
    0 < I < 2<I>.

    Parameters
    ----------
    I : array
    mean : number, optional

    Returns
    -------
    array
    """

    I = np.asarray(I, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = 1/(np.pi*np.sqrt(I*(2*mean - I)))
    return np.where((I > 0) & (I < 2*mean), p, 0.0)
