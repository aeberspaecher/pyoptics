"""Example lens designs for `pyoptics.raytrace`.

Each function returns a list of surfaces (or a `raytrace.System`): a
hyperbolic singlet (`hyperbolic_lens`), Caldwell's all fused silica KrF
projection lens (`caldwell_krf_lens`), an ArF immersion objective
(`zeiss_arfi_lens`), a KrF REMA objective (`zeiss_krf_rema`), a zoom axicon
illuminator (`zeiss_zoom_axicon`) and the KrF lenses of notebook 405
(Delano diagrams) (`delano_krf_lens`), with the refractive indices of fused
silica they use. All are also available from `pyoptics.raytrace` under
their old names.

References
----------
J. B. Caldwell, "All-fused-silica 248-nm lithographic projection lens", Optics
& Photonics News 9(11), 40-41 (1998).

H.-J. Rostalski, A. Dodoc, A. Epple and H. Beierl, "Refractive projection
objective for immersion lithography", US 7,187,503 B2 (2007).

G. Fürter, J. Wangler, U. Dinger and G. Ittner, "REMA objective for
microlithographic projection exposure systems", US 5,982,558 (1999).

J. Wangler and J. Liegel, "Illuminating arrangement including a zoom objective
incorporating two axicons", US 5,675,401 (1997).

I. H. Malitson, "Interspecimen comparison of the refractive index of fused
silica", J. Opt. Soc. Am. 55, 1205-1209 (1965).
"""

import numpy as np

from .materials import abbe_dispersion
from .raytrace import Axicon, Rays, Surface, System


def fused_silica(wavelength_nm):
    """Refractive index of fused silica (Malitson's Sellmeier formula, valid
    from 0.21 to 3.7 um)."""

    l2 = (np.asarray(wavelength_nm, dtype=float)*1e-3)**2

    return np.sqrt(1 + 0.6961663*l2/(l2 - 0.0684043**2) + 0.4079426*l2/(l2 - 0.1162414**2)
                   + 0.8974794*l2/(l2 - 9.896161**2))


# Caldwell's lens: surface, radius, thickness to the next surface, medium
# behind ("S": fused silica, "A": air), semi diameter, all in mm.
_CALDWELL_KRF = """
 1  -617.8800 30.375 S  61.30
 2  -207.0830  0.934 A  64.20
 3   201.9739 68.636 S  64.75
 4  -416.6217  0.865 A  59.60
 5   460.0439  7.061 S  55.25
 6   179.6999 15.608 A  55.25
 7  -373.0162  6.952 S  54.90
 8   249.4960 30.983 A  54.35
 9 -2591.2000 11.541 S  55.90
10   229.2357 33.165 A  56.85
11   -82.3025 11.524 S  57.45
12   569.8191  9.159 A  74.85
13  5523.6000 36.703 S  79.45
14  -156.8200  0.889 A  85.05
15   610.3354 41.168 S 100.20
16  -221.8862  0.883 A 101.90
17   528.5938 26.903 S 104.20
18  -570.2004  0.883 A 104.05
19   423.5775 21.883 S 101.00
20 -1396.3000  0.883 A 100.00
21   203.9075 22.715 S  91.85
22   835.4548 67.972 A  89.70
23  -735.8990  8.386 S  57.50
24   104.6386 23.616 A  50.55
25  -184.6683 11.034 S  49.95
26   288.7053 58.171 A  46.10
27   -74.5663 11.343 S  51.85
28  2319.0000 11.371 A  63.05
29  -283.4504 22.211 S  64.75
30  -142.5176  1.323 A  69.90
31 -5670.5000 39.484 S  81.85
32  -146.6908  0.883 A  86.45
33   654.7531 37.168 S  94.75
34  -347.7071  0.883 A  96.35
35   254.9142 31.600 S  96.45
36  2133.2000  0.883 A  94.50
37   164.8042 27.885 S  89.95
38   349.3775  0.884 A  86.00
39   108.9816 73.045 S  77.70
40    75.6698 54.069 A  46.50
41    46.2841 16.956 S  25.70
42    99.3161 13.168 A  19.85
"""


def hyperbolic_lens(semi_diameter, focal_length, n=1.5, wavelength=550e-6, edge=2.0):
    """Plano-convex lens with a hyperbolic back surface, flat side towards
    a collimated beam: stigmatic on the axis (no spherical aberration of any
    order) for a non-dispersive index n.

    Behind the flat face the beam is still collimated in the glass; the
    hyperboloid of radius R = -(n - 1) f and conic K = -n**2 refracts it to a
    perfect point at the distance f behind its vertex (Descartes' ovals for
    an object at infinity).

    Parameters
    ----------
    semi_diameter : number
        Clear aperture radius of both surfaces.
    focal_length : number
        Back focal length f, from the hyperbolic vertex to the focus.
    n : number, optional
        Constant refractive index.
    wavelength : number, optional
        In the system's units (mm by default).
    edge : number, optional
        Edge thickness: the centre thickness is the sag of the hyperboloid at
        the rim plus this.

    Returns
    -------
    System
        Stop at the flat face, image plane at the focus.
    """

    R, K = -(n - 1)*focal_length, -n**2
    c = 1/R
    sag = c*semi_diameter**2/(1 + np.sqrt(1 - (1 + K)*c**2*semi_diameter**2))
    return System([Surface(np.inf, abs(sag) + edge, n_after=n, semi_diameter=semi_diameter),
                   Surface(R, focal_length, n_after=1.0, conic=K)], 0, wavelength)


def caldwell_krf_lens(wavelength=248.3e-6, aperture_margin=1.02, refocus=True):
    """All fused silica KrF lithography projection lens by J. B. Caldwell.

    J. Brian Caldwell, "All-fused-silica 248-nm lithographic projection
    lens", Optics & Photonics News 9(11), 40-41 (1998). Reduction 4x
    (magnification -0.25), image side NA 0.56, image field diameter 23.4 mm
    (object height up to 46.8 mm), 1 m from object to image, telecentric on
    both sides. The prescription is that of the paper as reproduced in the
    COMSOL application "Microlithography Lens" (lens data in mm).

    The aperture stop is not marked in the published table; it is placed at
    surface 30 (index 29), whose clear aperture limits the axial beam to the
    design NA 0.56 and which makes the chief rays telecentric to a few mrad.
    The other semi diameters of the table clip the rim of the full field
    beam by about 1%; they are enlarged by aperture_margin.

    Parameters
    ----------
    wavelength : number, optional
        Vacuum wavelength in mm (default: KrF, 248.3 nm). The index of fused
        silica follows Malitson's formula, n = 1.5084 at 248.3 nm.
    aperture_margin : number, optional
        Factor for the semi diameters of all surfaces but the stop.
    refocus : bool, optional
        Put the image plane into the paraxial image at this wavelength
        (default). The lens has a large axial colour (about 0.25 um per pm),
        so the image distance of the table (13.168 mm, for n = 1.5084)
        changes by micrometres with the wavelength.

    Returns
    -------
    System
        Lengths in mm, object 107.954 mm in front of the first surface,
        maximum field object_height = 46.8 mm.
    """

    stop = 29
    surfaces = []
    for i, line in enumerate(_CALDWELL_KRF.strip().splitlines()):
        _, R, t, medium, sd = line.split()
        surfaces.append(Surface(float(R), float(t),
                                material=fused_silica if medium == "S" else None,
                                n_after=None if medium == "S" else 1.0,
                                semi_diameter=float(sd)*(1 if i == stop else aperture_margin),
                                label=str(i + 1)))

    system = System(surfaces, stop, wavelength, object_distance=107.954, object_height=46.8)

    return system.at_paraxial_focus() if refocus else system


# Water immersion ArF lens: surface, radius, thickness to the next surface,
# medium behind ("A": air, "S": fused silica, "H": helium, "W": water), semi
# diameter, all in mm; numbered as in the patent (surface 0 is the object).
_ZEISS_ARFI = """
 1     0.000000000   -0.016913454 A  61.135
 2 -1424.443154673    9.987985063 S  61.131
 3   531.050343653    9.225587631 H  62.641
 4 -1315.866097532    9.986132305 S  63.624
 5   143.128482593   40.559989076 H  67.531
 6   641.321043150   49.240502472 S  81.211
 7  -218.977712869    0.998798945 H  87.963
 8 -1092.677562181   19.902882081 S  90.014
 9  -311.840626623    0.998466971 H  91.145
10   231.495479260    9.997963953 S  91.384
11   136.424871433   14.583455774 H  88.174
12   207.612238848   41.794232842 S  89.096
13  -342.405731396    0.999019752 H  88.753
14    88.460595521   57.657980357 S  76.562
15    95.574785628   11.929831887 H  56.768
16   143.800783044    9.998912890 S  54.565
17    54.871822384   37.580075846 H  43.961
18   -91.160542057   26.385017659 S  43.259
19   145.971856718   33.207912138 H  47.597
20   -63.479146081   10.065790428 S  48.739
21   566.741654029   18.182386924 H  69.201
22  -295.688670061   40.326191169 S  75.940
23  -137.879376820    1.058510991 H  90.451
24  -234.461401510   32.298714405 S 101.105
25  -155.870582526    2.467573485 H 108.928
26  -457.573287328   34.513989921 S 128.678
27  -256.328309848    0.999233259 H 133.138
28 -7362.805157612   33.881595936 S 143.939
29  -433.193106668    0.999119988 H 145.845
30   733.950029037   33.171028525 S 150.039
31  -797.700668581    0.999523145 H 149.920
32   628.671569204   54.808414933 S 149.124
33  -421.327827135   40.550671041 H 148.061
34  -183.041534671   14.245361502 S 146.048
35  -590.419446395    0.999852843 H 153.746
36   420.004155385   46.911699389 S 156.958
37 -1311.368773664   30.643333522 H 155.907
38     0.000000000  -29.650615857 H 149.419
39   302.808388697   60.633906849 S 148.251
40 -1328.310374037    0.997714230 H 145.494
41   124.075249887   53.974430752 S 102.260
42   598.110457937    0.995860546 H  92.898
43    59.889952115   60.109366540 S  54.202
44     0.000000000    1.000052369 W   9.767
"""

# aspheric constants C1 ... C6 (C7 ... C9 and the conic constants are zero)
_ZEISS_ARFI_ASPHERES = {
    2: (2.26821920e-07, -4.48881873e-11, 2.12450788e-15, 8.08450652e-19, -3.44540449e-22,
        4.10209860e-26),
    5: (-3.11728384e-07, 2.80630147e-12, 1.91939883e-15, -8.18512919e-19, 1.50584700e-22,
        -8.32448975e-27),
    6: (-1.40214999e-07, 1.58684255e-11, -8.63321874e-16, -3.40279126e-20, 1.56369475e-23,
        -9.12764213e-28),
    11: (-4.72454704e-08, 3.46416480e-12, -1.09160042e-16, -9.56055803e-21, 1.67190428e-24,
         -7.08525660e-29),
    19: (-2.76571892e-07, -1.85643840e-11, -1.36453442e-15, 3.50300729e-19, -1.87275583e-22,
         5.25847463e-26),
    26: (4.80486857e-09, 8.75328485e-13, -1.21918811e-17, 1.75313663e-22, -1.92362253e-26,
         9.56346186e-31),
    31: (1.19764229e-08, 1.91699881e-13, -7.05272499e-18, 1.33971804e-22, -4.92635133e-27,
         6.37372485e-32),
    34: (1.71472327e-08, 4.46253272e-14, 5.49240286e-18, -2.26404865e-22, 1.06225351e-26,
         2.30721400e-31),
    37: (-2.25392291e-09, 8.74411421e-13, -4.61128670e-17, 9.65794382e-22, 4.85877680e-27,
         -2.79511512e-31),
    40: (-1.45855175e-08, 5.45064648e-14, 5.13932305e-17, -3.50786399e-21, 9.44625063e-26,
         -9.23548061e-31),
    42: (4.95488619e-08, -1.77810485e-12, 1.38634050e-16, -2.17059559e-21, 1.34695165e-25,
         -9.49441000e-30),
}

ARF_WAVELENGTH_NM = 193.368
SIO2_ARF = 1.56078570  # fused silica at 193.368 nm (SIO2V of the patent)
HELIUM_ARF = 1.00003289
WATER_ARF = 1.43662694  # H2OV193B of the patent


def fused_silica_arf(wavelength_nm):
    """Fused silica for ArF lenses: Malitson's dispersion shifted to the
    index 1.56078570 at 193.368 nm of the Zeiss designs (Malitson's formula
    itself gives 1.56019 there); dn/dlambda = -1.58e-3 per nm."""

    return fused_silica(wavelength_nm) - fused_silica(ARF_WAVELENGTH_NM) + SIO2_ARF


def zeiss_arfi_lens(wavelength=ARF_WAVELENGTH_NM*1e-6, aperture_margin=1.01, refocus=True,
                    n_water=WATER_ARF):
    """Dioptric water immersion ArF projection lens, NA 1.35, by Carl Zeiss.

    US patent 7,187,503 B2, "Refractive projection objective for immersion
    lithography" (H.-J. Rostalski, A. Dodoc, A. Epple, H. Beierl; Carl Zeiss
    SMT AG, 2007), second embodiment (FIG. 4, Tables 6 and 7). Reduction 8x
    (magnification -0.125), image side NA 1.35 in water, image field radius
    7 mm (object height up to 56 mm), 960 mm from object to image; all lenses
    of fused silica, filled with helium, 11 even aspheres (no conics), 1 mm
    of water between the last lens (a plane surface) and the wafer. The
    image side chief rays are not telecentric: up to 40 mrad (in water) at
    the rim of the field.

    The aperture stop is the plane surface 38 of the patent (index 37 of
    the system, in the air space in front of lens 39, which it reaches back
    into with the negative thickness); with the semi diameter of the table
    the real NA is 1.35 and all other semi diameters of the table are met by
    the rim rays of the full field to 0.1%. They are enlarged by
    aperture_margin. On axis the RMS wavefront error is about 16 mwaves, at
    the rim of the field about 24 mwaves.

    The first embodiment of the patent (NA 1.3, 5x, Tables 1 and 2) is not
    included: its aspheric constants are printed without decimal points and,
    read as d.dddddddd, leave several waves of spherical aberration.

    Parameters
    ----------
    wavelength : number, optional
        Vacuum wavelength in mm (default: 193.368 nm, the design wavelength
        of the patent). Fused silica follows fused_silica_arf(); helium
        (1.00003289) and water (n_water) are taken as constant, so the axial
        colour (about 0.3 um per pm) is that of the glass only.
    aperture_margin : number, optional
        Factor for the semi diameters of all surfaces but the stop.
    refocus : bool, optional
        Move the image plane by the change of the paraxial image distance
        relative to 193.368 nm, so that it stays at the best focus of the
        design (the table's image distance, 20 nm behind the paraxial image).
    n_water : number, optional
        Index of the immersion water (patent: 1.43662694 at 193.368 nm).

    Returns
    -------
    System
        Lengths in mm, object 29.960 mm in front of the first (dummy)
        surface, maximum field object_height = 56 mm, background helium (the
        gaps are drawn as such). Surface labels are the surface numbers of
        the patent.
    """

    stop = 37
    media = {"A": 1.0, "H": HELIUM_ARF, "W": n_water}

    def build(wl):
        surfaces = []
        for i, line in enumerate(_ZEISS_ARFI.strip().splitlines()):
            number, R, t, medium, sd = line.split()
            R = float(R)
            surfaces.append(Surface(R if R != 0 else np.inf, float(t),
                                    material=fused_silica_arf if medium == "S" else None,
                                    n_after=None if medium == "S" else media[medium],
                                    aspheric=_ZEISS_ARFI_ASPHERES.get(int(number), ()),
                                    semi_diameter=float(sd)*(1 if i == stop else aperture_margin),
                                    label=number))

        return System(surfaces, stop, wl, object_distance=29.959527308, object_height=56.0,
                      background=HELIUM_ARF)

    system = build(wavelength)
    if refocus and wavelength != ARF_WAVELENGTH_NM*1e-6:
        design = build(ARF_WAVELENGTH_NM*1e-6)
        dz = system.paraxial().image_distance - design.paraxial().image_distance
        system = system.with_image_distance(system.surfaces[-1].thickness + dz)

    return system


# REMA (reticle masking) objective of a KrF illuminator: surface, radius,
# thickness to the next surface, medium behind ("S": fused silica, "A":
# air), in mm; numbered as in the patent (surface 1 is the object plane,
# the masking blades at the exit of the glass rod; 14 is the diaphragm,
# there is no surface 15). Thickness 19 is reconstructed, see
# zeiss_krf_rema().
_ZEISS_KRF_REMA = """
 2    -86.28  13.81 S
 3    -44.80  18.11 A
 4    -39.93  55.00 S
 5    -76.61   1.00 A
 6  -1047.19  43.85 S
 7   -153.10   2.00 A
 8    326.10  38.48 S
 9   -396.62  43.07 A
10    164.06  45.00 S
11    117.72  28.67 A
12       inf   1.50 S
13       inf   2.00 A
14       inf  67.45 A
16   -108.16  37.23 S
17   -165.92   1.06 A
18    494.18  55.65 S
19   -345.37  91.56 A
20    369.96  30.69 S
21   -685.05   2.57 A
22    183.76  12.67 S
23    107.14 127.91 A
24       inf 239.33 A
25     87.96  27.87 S
26    111.57  16.73 A
27    744.34   8.60 S
28     87.96  35.54 A
29   -105.49  11.35 S
30    -89.35   1.31 A
31    403.64  14.72 S
32   -313.72  94.55 A
"""

KRF_REMA_WAVELENGTH_NM = 248.38
KRF_REMA_MAGNIFICATION = -4.457  # paraxial, with the reconstructed thickness 19


def zeiss_krf_rema(wavelength=KRF_REMA_WAVELENGTH_NM*1e-6, na_object=0.6, object_height=10.5,
                   thickness_19=91.56):
    """REMA objective of a KrF illuminator (Carl Zeiss, US 5,982,558).

    G. Fürter, J. Wangler, U. Dinger, G. Ittner, "REMA objective for
    microlithographic projection exposure systems", US 5,982,558 (1999),
    Table 1. The reticle masking (REMA) objective images the exit face of
    the glass rod of the illuminator, where the masking blades sit, onto the
    reticle: magnification -4.44, object side NA 0.6 (image side about
    0.135), 1200 mm long, all fused silica, spherical. A pupil plane with a
    plane plate (filters, diaphragms) lies in the diaphragm plane 14; the
    deflection mirror of the patent at plane 24 is unfolded here. The image
    side is telecentric (chief rays within a few mrad), matched to a
    projection lens whose entrance pupil lies almost at infinity, e.g.
    caldwell_krf_lens(): object side NA 0.56/4 = 0.14, so the REMA carries a
    pupil fill up to sigma = 0.135/0.14, about 0.96.

    The printed thickness behind surface 19 (36.53 mm) is a misprint: with
    it, the sines of the angles of incidence that the patent lists for the
    marginal, chief and coma rays at every surface agree only up to surface
    19 and the paraxial image lies 19 mm behind the reticle plane. With
    91.56 mm, 115 of the 116 listed sines agree to within the rounding of
    the table (0.01; the remaining one differs in sign only), the length
    from object to reticle is the 1200 mm of the text, the magnification is
    -4.457 and the best focus (on axis) lies at the printed 94.55 mm behind
    the last surface.

    Parameters
    ----------
    wavelength : number, optional
        Vacuum wavelength in mm (default: 248.38 nm, the design wavelength).
    na_object : number, optional
        Sine of the object side marginal ray (on axis) that the semi
        diameter of the stop (diaphragm plane 14) passes; the patent's NA is
        0.6.
    object_height : number, optional
        Maximum object (rod exit) height: 10.5 mm (default) is the corner of
        a square of 14.8 mm, which the REMA images onto the 66 mm square
        that Caldwell's lens (46.8 mm object field radius) takes.
    thickness_19 : number, optional
        Air space behind surface 19, see above.

    Returns
    -------
    System
        Lengths in mm, object (rod exit) 30.72 mm in front of surface 2,
        reticle 94.55 mm behind surface 32. Surface labels are the surface
        numbers of the patent; no clear apertures are given except the stop.
    """

    surfaces = []
    for line in _ZEISS_KRF_REMA.strip().splitlines():
        number, R, t, medium = line.split()
        t = thickness_19 if number == "19" else float(t)
        surfaces.append(Surface(float(R), t,
                                material=fused_silica if medium == "S" else None,
                                n_after=None if medium == "S" else 1.0, label=number))
    stop = 12
    surfaces[stop].semi_diameter = 1e3
    system = System(surfaces, stop, wavelength, object_distance=30.72,
                    object_height=object_height)
    # stop semi diameter from the real axial marginal ray:
    s = np.asarray(na_object, dtype=float)
    rays = Rays(np.array([[0.0, 0.0, -30.72]]), np.array([[0.0, s, np.sqrt(1 - s**2)]]),
                np.zeros(1))
    h = system.trace(rays, clip=False).points[stop + 1, 0, 1]
    system.surfaces[stop].semi_diameter = abs(h)

    return system


# Zoom-axicon objective of an illuminator (Carl Zeiss, US 5,675,401, Table
# 2): surface, radius ("cone": axicon), thickness to the next surface,
# medium behind ("Q": quartz, i.e. fused silica, "F": FK5, "A": air), in mm.
# Zoom spaces: d210 = 0.2...130.5 and d212 = 130.6 - d210 (second element
# 2121/2120), d232 = 143.1...0.2 and d240 = 166.2 - d232 (zoom lens
# 2410/2420); "gap" is the axicon distance.
_ZEISS_ZOOM_AXICON = """
2110    -48.0   24.3 Q
2111    -40.1    0.6 A
2112    -94.4   14.6 F
2113    -56.6   d210 A
2121    -56.6   37.4 F
2120   -101.5   d212 A
2150    578.8   21.8 F
2160   -254.8    2.1 A
2170      inf    2.2 F
2180      inf    2.1 A
2210    154.0    8.0 F
2220     cone    gap A
2310     cone   46.0 F
2320  -2512.0   d232 A
2410  -2512.0    9.1 F
2420    128.6   d240 A
"""

ZOOM_AXICON_CONE_ANGLE = np.radians(62.0)  # between the cone and the axis


def _fk5(wavelength_nm):
    return abbe_dispersion(wavelength_nm, 1.48749, 70.41)


def zeiss_zoom_axicon(zoom=0.0, axicon_gap=0.0, wavelength=KRF_REMA_WAVELENGTH_NM*1e-6,
                      original=False, source_radius=1.0):
    """Zoom-axicon objective of a lithography illuminator (Carl Zeiss,
    US 5,675,401), adapted to KrF.

    J. Wangler, J. Liegel, "Illuminating arrangement including a zoom
    objective incorporating two axicons", US 5,675,401 (1997), Table 2
    (Figs. 5 and 6). The objective takes the light from a secondary source
    (plane 130 of the patent, here the object plane, 35 mm in front of the
    first surface) to the pupil intermediate plane 30 (the image plane of
    the system) and sets the size and shape of the illuminated area there,
    i.e. the pupil fill (sigma) of the illuminator:

    - zoom: two elements move. 2121/2120 (zoom[0]) from next to 2113
      (d210 = 0.2) to next to 2150, the zoom lens 2410/2420 (zoom[1]) from
      143.1 mm behind the axicon (d232) to next to it. 0 is the small sigma
      end, 1 the large one; the scale of the pupil grows about threefold
      (sigma 0.3 ... 0.8 in the patent).
    - axicon_gap: the convex axicon 2310/2320 moves away from the concave
      one (cone angle 62°, which they meet at gap 0, where they act as a
      plate). The light is shifted outwards into a ring, the dark centre
      grows with the gap (annular illumination). The gap is taken from the
      space d232 in front of the zoom lens, and from d240 once d232 has
      reached 0.2 mm, so that plane 30 stays where it is.

    The patent's design is for the i-line of a mercury lamp (quartz and
    Schott FK5). For 248 nm the FK5 elements are made of fused silica too,
    and the radii of every element are scaled by (n - 1)/(n_i - 1) so that
    each element keeps its power (n: fused silica at 248.38 nm; n_i: its
    glass at 365 nm, FK5 from its n_d and V_d). The cones are kept.

    Parameters
    ----------
    zoom : number or pair, optional
        Positions in [0, 1] of the two zoom elements; a number moves both.
    axicon_gap : number, optional
        Distance of the axicons in mm (0: in contact).
    wavelength : number, optional
        Vacuum wavelength in mm.
    original : bool, optional
        The patent's prescription with its glasses (for 365 nm) instead of
        the KrF adaptation.
    source_radius : number, optional
        Radius of the secondary source (object height of the system).

    Returns
    -------
    System
        Lengths in mm; stop at the first surface (the aperture is set by
        the source, not by the objective). Surface labels are the surface
        numbers of the patent.
    """

    z1, z2 = (zoom, zoom) if np.ndim(zoom) == 0 else zoom
    if not (0 <= z1 <= 1 and 0 <= z2 <= 1):
        raise ValueError("zoom positions must lie in [0, 1]")
    d232 = 143.1 - z2*142.9
    from_d232 = min(axicon_gap, d232 - 0.2)
    d240 = 166.2 - d232 - (axicon_gap - from_d232)
    if axicon_gap < 0 or d240 < 0.2:
        raise ValueError("axicon_gap out of range")
    spaces = {"d210": 0.2 + z1*130.3, "d212": 130.4 - z1*130.3, "d232": d232 - from_d232,
              "d240": d240, "gap": axicon_gap}
    if original:
        glass = {"Q": fused_silica, "F": _fk5}
    else:
        glass = {"Q": fused_silica, "F": fused_silica}
    n_design = fused_silica(KRF_REMA_WAVELENGTH_NM)
    slope = 1/np.tan(ZOOM_AXICON_CONE_ANGLE)
    surfaces = []
    medium_in = "A"
    for line in _ZEISS_ZOOM_AXICON.strip().splitlines():
        number, R, t, medium = line.split()
        t = spaces[t] if t in spaces else float(t)
        lens = medium if medium != "A" else medium_in  # glass of the element
        material = glass[medium] if medium != "A" else None
        n_after = None if medium != "A" else 1.0
        if R == "cone":
            surfaces.append(Axicon(slope, t, material=material, n_after=n_after, label=number))
        else:
            R = float(R)
            if not original and lens != "A" and np.isfinite(R):
                n_i = (fused_silica if lens == "Q" else _fk5)(365.0)
                R = R*(n_design - 1)/(n_i - 1)
            surfaces.append(Surface(R, t, material=material, n_after=n_after,
                                    semi_diameter=60.0 if number == "2110" else None,
                                    label=number))
        medium_in = medium

    return System(surfaces, 0, wavelength, object_distance=35.0, object_height=source_radius)


# KrF lenses of notebook 405 (Delano diagrams), corrected with
# pyoptics.lens_optimization from the layout drawn in the y-ybar diagram
# (pyoptics.delano, "delano") and from Caldwell's lens ("caldwell"), with 5
# or 10 aspheres: surface, radius, thickness to the next surface, medium
# behind ("S": fused silica, "A": air), clear semi diameter (the real ray
# footprints of the full field and NA, rounded up to 0.1 mm; the stop: its
# semi diameter), all in mm; the index of the stop surface; aspheric
# coefficients (r**4, r**6, r**8) by surface number.
_DELANO_KRF = {
    ("delano", 10): dict(stop=30, object_distance=31.649475821, table="""
 1    -127.720511528   10.000000000 S   57.7
 2     496.353795842    1.807394093 A   64.9
 3     135.491022331   37.210086818 S   75.3
 4    -264.893761336    3.444415454 A   75.6
 5     435.141404715   49.219530486 S   76.8
 6    -239.874789509    1.795257319 A   76.8
 7     113.282718904   42.697713792 S   68.7
 8    -491.939853617    7.203348735 A   62.8
 9    -401.381376662   10.088550749 S   57.2
10      89.191779061   44.709832367 A   47.0
11    -100.291244273   10.000000000 S   42.0
12     122.624915660   22.549770528 A   45.2
13    -108.339793237   10.000000000 S   46.8
14     347.454081818   25.631353077 A   56.5
15    -401.608611752   31.128122515 S   69.3
16    -153.462594871    1.000000000 A   76.9
17    2837.486390511   64.365791489 S   89.5
18    -182.002829063    1.000000000 A   99.2
19     619.975262434   30.391960163 S  104.0
20   -1178.401514577    1.000000000 A  104.4
21     426.713033320   32.915431558 S  104.6
22   -2625.770614536   17.967399262 A  103.1
23    -401.910149555   10.000000000 S  102.2
24    -810.920644824   13.940989186 A  102.1
25    -322.038625242   10.000000000 S  101.9
26     246.493193562   38.232727624 A  105.2
27   -1427.097260833   36.387125500 S  109.4
28    -243.403701266    1.000000000 A  113.1
29     649.209121891   24.035445138 S  120.2
30  -14303.788715514    1.000000000 A  120.5
31               inf   99.241870709 A 120.512532848
32     539.215558956   45.605649112 S  140.0
33    -781.235275776   11.090037091 A  140.3
34     248.507616518   50.986749376 S  135.8
35    1892.155332490    2.849945441 A  131.9
36     180.926597259   41.662468257 S  117.1
37     497.064726564    3.807987810 A  111.4
38     133.281652824   31.061006105 S   92.3
39     274.323558015   17.604800519 A   85.8
40   -2686.232715711   11.034749162 S   83.9
41  -15414.352511717   62.683014745 A   77.4
""", aspheres={
        1: (6.874361521e-08, -2.630125746e-12, -4.478282546e-17),
        2: (-6.083370492e-08, 4.731369590e-12, -2.836716805e-16),
        4: (2.010638866e-07, 2.370906424e-12, 2.489124863e-16),
        6: (-2.740404410e-08, 2.284855276e-12, -3.012868727e-16),
        11: (-8.699232181e-07, -3.593269969e-11, -1.509172670e-14),
        12: (-3.759108282e-07, 2.318091925e-11, 2.245640123e-15),
        16: (-9.166419513e-08, 7.639638879e-13, -1.724184356e-16),
        20: (4.136295851e-08, -2.138292568e-12, 8.259509736e-18),
        29: (7.092269482e-09, 1.036359427e-14, 1.902846063e-18),
        39: (1.187879874e-08, 1.327096930e-13, 1.353866543e-18)}),
    ("caldwell", 10): dict(stop=29, object_distance=30.000000000, table="""
 1     -94.418991781   16.148324496 S   56.8
 2    -115.701158367    1.000000000 A   62.0
 3     120.963301548   43.529118351 S   70.2
 4    -175.115458395    1.000000000 A   69.0
 5     150.220899767   19.708620169 S   62.5
 6      79.686932467    7.411007887 A   53.6
 7     105.569528167   12.693032422 S   53.5
 8      98.035981081   33.951461775 A   51.3
 9    -305.155617041   10.338081712 S   47.8
10     277.808554075   38.305218538 A   46.6
11     -65.429742826   10.000000000 S   46.4
12     216.935679957   42.245950596 A   57.6
13    -259.072066103   31.618061481 S   75.7
14    -157.695964373    1.191183327 A   86.1
15    -617.169559177   31.888917711 S   96.9
16    -215.178425866    1.000000000 A  102.5
17     748.244901869   40.870462222 S  115.1
18    -342.690120277    1.000000000 A  117.0
19     367.650657716   66.230048525 S  119.9
20    -284.634500932    1.208191089 A  118.3
21     294.814374801   33.237699162 S  104.1
22     486.475494850   33.665571168 A   95.9
23    -683.883836540   10.000000000 S   88.1
24     148.829115695   38.820434988 A   79.7
25    -680.068366917   14.152139768 S   79.5
26    -751.607903087   24.275122445 A   80.0
27    -163.261182433   10.070236708 S   79.9
28     420.051890599   19.338520078 A   86.9
29   -1428.258426408   34.661908290 S   89.5
30    -212.731744967   52.566059348 A 94.382251322
31    1705.721095707   53.043596517 S  127.4
32    -259.624787421    1.000000000 A  130.5
33     399.183739266   47.739266876 S  134.6
34    -780.545077862    1.000000000 A  133.6
35     196.303590001   44.931334358 S  122.2
36     757.968230124    1.000000000 A  117.7
37     122.128637062   38.227779756 S   97.0
38     227.006333392    1.224103737 A   90.6
39      66.035189620   14.045874059 S   63.1
40      52.520291699   62.787403901 A   51.3
41     120.604806432   12.475874848 S   29.8
42     307.723927029   10.399393693 A   24.0
""", aspheres={
        1: (3.363598181e-07, -3.705176416e-11, 3.610490259e-15),
        2: (3.127048405e-07, -3.869709563e-11, 2.465766146e-15),
        4: (2.094878327e-07, -1.826540594e-12, -1.663165282e-16),
        8: (-4.564671758e-07, 1.580113140e-11, -6.198106411e-15),
        11: (-1.032735310e-09, 6.573857566e-13, -7.561377496e-16),
        20: (1.453706667e-08, -1.459843977e-13, 3.188817310e-18),
        29: (-2.101770892e-08, 5.370885846e-13, -7.676841227e-19),
        38: (-1.425339004e-08, 9.443930335e-13, 2.648902248e-18),
        41: (3.792155836e-07, 4.490450495e-11, -4.199090921e-15),
        42: (3.499946707e-07, -1.022989352e-10, -3.746297993e-14)}),
    ("delano", 5): dict(stop=30, object_distance=29.085731065, table="""
 1    -116.218464394    9.770996664 S   57.0
 2    -547.007123115    1.601436205 A   63.4
 3    -473.797442302   31.485325113 S   63.8
 4    -133.624525224    0.276593803 A   69.0
 5     139.140897937   48.418291361 S   76.4
 6    -314.692306121    0.377357529 A   74.6
 7     131.151985942   42.243234689 S   66.1
 8    -602.353685512    8.447364068 A   57.5
 9    -194.009555851    9.500959003 S   54.9
10      65.152260822   46.466696607 A   44.7
11    -126.783372278    9.136840113 S   44.7
12     178.487154960   26.576584892 A   47.7
13    -192.302740526    9.628928792 S   52.4
14     506.523991861   34.556742003 A   59.3
15    -332.584498476   36.321356102 S   74.3
16    -162.205718824    0.791694373 A   84.6
17    2929.212588659   67.702002965 S   96.2
18    -187.109816320    0.635041973 A  105.1
19     688.610157317   32.089375723 S  108.2
20   -1155.424649135    0.757465058 A  108.1
21     397.809574088   34.606222988 S  106.6
22   -3633.391742271   19.545679875 A  103.9
23    -389.307774640    9.713964261 S  102.2
24    -868.062061598   15.624485436 A  101.3
25    -320.024538080    9.688198401 S  100.6
26     241.135254655   40.644732570 A  101.6
27   -1572.649568366   38.755487229 S  105.9
28    -269.147931885    0.611619469 A  110.0
29     712.632048463   24.051686282 S  113.6
30   -5211.171572149    0.579983127 A  113.8
31               inf   97.441330046 A 113.725525124
32     504.685070366   45.153584081 S  130.3
33    -701.710662322    9.539034214 A  130.3
34     242.240276139   51.279479889 S  125.1
35    2647.712152221    0.800284266 A  120.2
36     181.107959280   45.147018268 S  107.7
37     505.766602514    0.736383437 A   98.3
38     124.118573012   37.600832451 S   83.0
39     216.909643219   14.639748118 A   69.9
40    4153.996846758    9.818685058 S   66.4
41    1980.464538588   48.151542435 A   60.8
""", aspheres={
        4: (1.125751860e-09, 8.220988874e-14, -5.862952812e-18),
        11: (-4.580441971e-10, 3.868771173e-13, -5.063230964e-16),
        20: (3.136809808e-10, -1.858503599e-13, -1.089603560e-17),
        29: (-2.804974055e-10, 6.689732659e-14, 1.967402039e-18),
        39: (7.539916355e-09, -2.588298240e-13, 8.464808171e-17)}),
    ("caldwell", 5): dict(stop=29, object_distance=29.785132981, table="""
 1    -113.536304955   15.754350517 S   57.0
 2    -117.886530841    0.823684923 A   61.2
 3     120.885849881   39.811339883 S   67.3
 4    -555.003439666    0.899712029 A   65.4
 5     127.207049738   18.734978398 S   60.5
 6     115.619803866    2.756963455 A   54.6
 7     125.747475498    9.990064101 S   54.3
 8      90.911748207   32.147197106 A   50.1
 9    -243.332479821    9.877884235 S   48.0
10     594.792737994   36.909156958 A   47.3
11     -71.507124892    9.789313174 S   46.9
12     186.636036387   45.110089103 A   56.1
13    -238.011005418   35.614420585 S   73.8
14    -145.917492212    0.932788949 A   85.1
15    -477.561826125   33.942924469 S   94.4
16    -217.364100927    0.918832256 A  101.5
17    1260.701919530   42.256045859 S  111.5
18    -372.563439850    0.907357104 A  114.9
19     409.604481916   67.092060215 S  118.6
20    -278.738464611    0.951515189 A  117.7
21     243.480786022   33.498405768 S  101.6
22     617.713658967   33.279625547 A   94.8
23    -365.775508805    9.920196956 S   87.1
24     145.548341427   40.042201421 A   78.3
25   -1436.544166437   15.557705594 S   78.4
26    -507.255886010   25.609849106 A   78.6
27    -147.590690139    9.916361426 S   78.2
28     385.859654760   17.077057344 A   85.4
29   -1255.080735063   33.071539080 S   87.3
30    -218.667135685   54.891206232 A 91.757081312
31    1374.984487376   54.248714546 S  125.1
32    -268.183303912    0.945906186 A  128.6
33     379.900003197   48.230029723 S  132.8
34    -735.537341065    0.916140097 A  131.8
35     198.522763908   49.052290958 S  120.2
36     764.428319658    0.893501690 A  113.7
37     125.103357658   47.937807954 S   94.9
38     209.042351876    0.882450788 A   80.4
39      64.865644916   18.118407606 S   59.6
40      51.246473868   51.194133753 A   47.3
41     100.113672347   11.997109626 S   26.8
42     205.558339795    7.713547109 A   20.9
""", aspheres={
        4: (2.337774323e-09, 7.219595406e-13, -1.354523617e-17),
        11: (-5.876521755e-09, 3.416306171e-12, -1.207499712e-15),
        20: (8.622378813e-11, -6.223268568e-14, 5.345356508e-18),
        29: (-1.140873939e-09, 2.716287629e-13, 1.396376798e-17),
        38: (1.770983261e-09, 1.184454461e-13, 4.059084881e-17)}),
}


def delano_krf_lens(wavelength=248.3e-6, start="delano", aspheres=10):
    """All fused silica KrF projection lens of 20 (or 21) elements, NA 0.7,
    4x, 1 m, with 10 (or 5) aspheres.

    Designed in notebook 405 (Delano diagrams). Magnification -0.25, image
    side NA 0.7 (the real marginal ray on axis, not the paraxial one), image
    field radius 13.6 mm (a 26 x 8 mm slit), object to image 1000 mm, at
    least 30 mm in front of the reticle and 8 mm working distance, an air
    space of at least 40 mm for the NA stop. Real KrF lenses of NA 0.7 have
    about 30 elements: an example of a first order layout and its
    correction, not a production design.

    The correction: `lens_optimization.LensOptimizer` with analytic
    Jacobians, the aperture and the field opened in stages, r**4 to r**8
    aspheres on 5 surfaces spread from the reticle to the wafer, the
    clearances as penalties, the paraxial NA raised until the real NA is
    0.7, and a last phase on the wavefront (aspheres=5); then 5 more
    aspheres where `DampedLeastSquares.predicted_gain()` ranks them highest,
    and `DampedLeastSquares` with the clearances as constraints, checked at
    the real rim of the beam (aspheres=10).

    Parameters
    ----------
    wavelength : number, optional
        Vacuum wavelength in mm (default: KrF, 248.3 nm, the design
        wavelength). Fused silica after Malitson.
    start : {"delano", "caldwell"}, optional
        The starting design. "delano": the 20 thick singlets of the layout
        drawn in the y-ybar diagram; with 10 aspheres corrected to 0.03 to
        0.08 waves RMS over the field, distortion below 30 nm, telecentric
        to 1.1 mrad on the reticle side and 0.3 mrad on the wafer side; with
        5 aspheres 0.22 to 0.64 waves. "caldwell": Caldwell's corrected 21
        element lens of NA 0.56 (`caldwell_krf_lens()`), opened to the field
        and NA of the specification: with 10 aspheres 0.01 to 0.05 waves,
        distortion below 20 nm, 0.7 and 0.3 mrad; with 5 aspheres 0.11 to
        0.24 waves. The Marechal limit is 0.07 waves.
    aspheres : {10, 5}, optional
        The final design (10) or the one before the second set of aspheres
        (5), whose clearances were penalties and are not held exactly.

    Returns
    -------
    System
        Lengths in mm, maximum field object_height = 54.4 mm. All surfaces
        have the clear semi diameter of the real ray footprints of the full
        field and NA.
    """

    if (start, aspheres) not in _DELANO_KRF:
        raise ValueError(f"(start, aspheres) is one of {sorted(_DELANO_KRF)}.")
    design = _DELANO_KRF[start, aspheres]
    surfaces = []
    for line in design["table"].strip().splitlines():
        number, R, t, medium, sd = line.split()
        surfaces.append(Surface(float(R), float(t),
                                material=fused_silica if medium == "S" else None,
                                n_after=None if medium == "S" else 1.0,
                                aspheric=design["aspheres"].get(int(number), ()),
                                semi_diameter=float(sd), label=number))

    return System(surfaces, design["stop"], wavelength, object_distance=design["object_distance"],
                  object_height=54.4)
