"""Example lens designs for `pyoptics.raytrace`.

Each function returns a list of surfaces (or a `raytrace.System`): a
hyperbolic singlet (`hyperbolic_lens`), Caldwell's all fused silica KrF
projection lens (`caldwell_krf_lens`), an ArF immersion objective
(`zeiss_arfi_lens`), a KrF REMA objective (`zeiss_krf_rema`), a zoom axicon
illuminator (`zeiss_zoom_axicon`), the KrF lenses of notebook 406
(Delano diagrams) (`delano_krf_lens`) and those with Q-bfs aspheres of
notebook 418 (elements or aspheres) (`aspheric_krf_lens`), with the refractive
indices of fused silica they use. All are also available from `pyoptics.raytrace` under
their old names.

Units: lengths and wavelengths in mm, unless a name ends in _nm.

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


# KrF lenses of notebook 406 (Delano diagrams), corrected with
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

    Designed in notebook 406 (Delano diagrams). Magnification -0.25, image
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


# KrF lenses with Q-bfs aspheres of notebook 418 (elements or aspheres):
# (elements, aspheres, NA, bi-aspheres): number, radius (of the best fit sphere
# for an asphere), thickness, medium behind, clear semi diameter; and the
# aspheres: number: normalization radius, Q-bfs coefficients, all in mm.
_ASPHERIC_KRF = {
    (15, 8, 0.7, True): dict(stop=21, object_distance=30.000000000, table="""
 1    -126.652405900   10.000000000 S   57.4
 2     643.406805421   26.082306797 A   64.9
 3     229.764635989   51.148774376 S   85.6
 4    -218.455371109    1.000000000 A   88.1
 5     160.923129751   51.220366471 S   90.6
 6    -967.610564412  126.965051488 A   86.9
 7    -101.845960618   10.000000000 S   45.5
 8     129.800965530   10.830421373 A   45.5
 9    -916.610866094   10.177256106 S   45.8
10     231.327614901   16.990581904 A   48.3
11    -219.888062126   24.609469757 S   50.5
12    -274.543315773    2.646675404 A   58.2
13    -461.731523027   28.577004929 S   60.1
14    -223.400782183   22.462153417 A   66.5
15    -148.830575567   10.000000000 S   70.6
16     713.519288146   15.887042887 A   82.3
17  -24957.342925533   10.000000000 S   90.2
18     771.651203304    8.391190871 A   97.0
19    4737.391954777   54.953231707 S  100.0
20    -206.017149524    2.809509016 A  110.5
21               inf   16.031240392 A 124.351647002
22   24579.882468238  122.837348895 S  133.7
23    -227.602674580    2.747392155 A  155.5
24     412.272270305   61.331855490 S  166.3
25   -1211.839945563    3.263661757 A  165.2
26     212.592005001   79.851924619 S  150.5
27     800.718587479    8.867676017 A  137.9
28     183.265748141   38.608377397 S  115.9
29     488.817307094   17.740928936 A  109.5
30   -1603.807929159   65.514212651 S  107.8
31    -660.541232689   58.454345187 A   76.7
""", aspheres={
        1: (59.002537507, (-2.6314841346e-01, -7.3230222470e-02, -2.5961673079e-02,
             -9.6114982251e-04, -8.2850622091e-04, 1.0599292155e-04)),
        3: (87.825214173, (1.0336567007e+00, -8.0043996410e-02, 1.3301303453e-01,
             -3.4957654358e-03, 9.3979664218e-03, 1.2481472430e-03)),
        4: (90.542353358, (-3.0942534088e+00, -4.2485076810e-02, 1.6095910976e-01,
             -5.6444543903e-02, 1.4245478071e-02, -2.3809805422e-03)),
        7: (46.715442555, (2.0752879431e+00, 3.4705508902e-02, -6.4764823867e-03,
             1.0598146799e-03, -1.4927250603e-04, 3.3499817950e-05)),
        20: (113.652551977, (5.9817822471e-01, -3.0114683886e-01, 7.5186001762e-02,
             -1.6571113712e-02, 3.3918089426e-03, -4.7166384831e-04)),
        22: (137.573875764, (3.6033490903e+00, 2.0678010445e-02, -1.9741463447e-02,
             2.0791228160e-03, -5.0251837550e-04, 1.6688989294e-04)),
        29: (112.504059888, (-3.6942572247e-01, -5.4074621520e-01, 9.9596150296e-02,
             -2.2044509467e-02, 3.4679081603e-03, -1.9391968768e-04)),
        31: (78.546587945, (-1.6054351484e+00, 2.5098559412e-02, -7.7634079808e-03,
             3.4591522981e-03, 7.6692756740e-04, 2.2790830505e-04))}),
    (15, 10, 0.7, True): dict(stop=21, object_distance=30.000000000, table="""
 1    -133.616716123   10.000000000 S   57.5
 2     375.732758822   26.189081119 A   65.4
 3     234.827364620   50.995135532 S   87.1
 4    -195.968458738    1.000000000 A   89.0
 5     167.177487444   51.137110376 S   92.6
 6    -714.729414612  126.930511831 A   89.6
 7    -101.118018567   10.034978622 S   45.5
 8     130.237794217   10.898875339 A   45.5
 9   -1027.954521806   10.213380235 S   45.8
10     229.148023024   17.066116964 A   48.2
11    -222.927946410   24.593364175 S   50.4
12    -275.553341541    2.716931678 A   58.0
13    -456.596711813   28.577497248 S   59.8
14    -224.289531776   22.553970022 A   66.2
15    -148.496053900   10.013093570 S   70.2
16     702.477200515   15.359383950 A   81.5
17  -17817.230125257   10.000000000 S   88.7
18     770.838424302   10.936445315 A   95.4
19    4842.720781877   54.794039069 S  100.6
20    -206.217783273    2.809967703 A  110.7
21               inf   16.049256404 A 124.394593899
22   31684.741077118  122.786299415 S  133.5
23    -227.855682320    2.741673077 A  155.1
24     412.622739575   61.292904392 S  165.3
25   -1214.977639202    3.227460623 A  164.0
26     212.689770171   79.638979989 S  149.4
27     799.565245534    8.639160895 A  136.5
28     183.337435513   38.225247999 S  115.0
29     488.807544638   17.502969227 A  108.5
30   -1617.621003706   65.281980875 S  106.7
31    -652.181087141   57.794184355 A   75.8
""", aspheres={
        1: (59.139501224, (2.0708727895e-01, 1.4803310303e-01, -1.5424690243e-02,
             -2.0853482299e-03, -4.6618599037e-04, 1.6283978732e-04)),
        3: (89.282740016, (-1.6470634290e+00, 9.0233382258e-02, -1.8947712977e-01,
             3.8600518030e-02, -2.0765018807e-03, 1.9332855584e-03)),
        4: (91.397926639, (-8.3902831802e+00, 7.4824733671e-01, -2.1374893343e-01,
             7.7522964633e-02, -1.6062987090e-02, 1.3672041551e-03)),
        6: (91.950693309, (1.7880391607e+00, 4.6648850851e-01, 3.7051804502e-02,
             1.4328787259e-02, -2.5874701957e-03, -1.8460084083e-04)),
        7: (46.732496142, (2.3511799464e+00, 3.4523023561e-02, -4.7211483711e-03,
             1.0524530560e-03, -4.4888070515e-04, 1.2870146591e-04)),
        14: (68.105560599, (4.7892280340e-01, -5.6156372506e-02, 1.2328074737e-02,
             -3.2584706618e-03, 4.0257204126e-04, -7.2458240757e-05)),
        20: (113.892940091, (-5.3193451517e-01, -1.6642070015e-01, 2.5833206141e-02,
             -2.1002121065e-03, 4.9940714666e-05, 3.5487651129e-05)),
        22: (137.471755816, (3.4562923752e+00, -4.6608177150e-02, -3.3549370652e-02,
             6.5377793643e-04, -3.1403541991e-04, 7.2416184735e-05)),
        29: (111.808228457, (-1.7859516712e-01, -5.0233973821e-01, 9.4298367813e-02,
             -1.6466194767e-02, 3.4040425376e-03, -3.1249238001e-04)),
        31: (78.122805410, (-1.6640377265e+00, 1.4453122244e-02, -7.9181776049e-03,
             2.4788939057e-03, 1.5488248290e-04, 4.6314672106e-05))}),
    (21, 8, 0.7, True): dict(stop=30, object_distance=30.000000000, table="""
 1    -102.346435833   16.088879903 S   56.6
 2    -162.154738431    1.000000000 A   62.4
 3     124.079069454   44.437161197 S   72.3
 4    -268.146857078    1.000000000 A   71.4
 5     116.337456506   19.747337658 S   64.7
 6      86.212161784    7.283633753 A   56.9
 7     104.631199115   12.962211514 S   56.6
 8     120.851105198   33.958466250 A   53.9
 9    -353.153796767   10.225215300 S   49.5
10     271.535448643   38.213452711 A   47.5
11     -63.604430233   10.000000000 S   46.4
12     217.894312863   40.895391298 A   57.0
13    -257.365240838   30.577218670 S   73.2
14    -160.160298959    1.000000000 A   83.1
15    -616.262510880   31.509890991 S   92.2
16    -217.457846902    1.000000000 A   98.1
17     750.360688492   40.790983781 S  108.8
18    -347.511681462    1.000000000 A  111.1
19     366.216039697   66.177663345 S  113.7
20    -316.779780352    1.184608860 A  111.9
21     293.718519808   33.234984694 S  100.2
22     483.020888410   33.678212760 A   92.3
23    -670.645936558   10.001697353 S   84.8
24     149.512413083   38.783981520 A   77.5
25    -655.331437915   14.087569450 S   77.5
26    -781.745145706   24.238653012 A   78.1
27    -163.336454918   10.010252183 S   78.2
28     420.635893818   19.483104935 A   85.3
29   -1012.369167174   34.655712103 S   88.2
30    -212.845082986   52.404638463 A 93.262508250
31    1704.530064879   52.897395694 S  127.2
32    -259.814325428    1.000000000 A  130.4
33     398.496399688   47.602643087 S  135.3
34    -778.973508085    1.000000000 A  134.4
35     196.545302903   44.886766986 S  123.4
36     753.653877003    1.000000000 A  119.2
37     122.271869103   38.932836809 S   98.3
38     229.631289090    1.259368391 A   92.0
39      66.015504786   14.059275311 S   63.8
40      52.935957574   59.836430611 A   52.1
41     129.758380452   13.377530296 S   34.6
42     427.558795481   14.516831111 A   28.7
""", aspheres={
        1: (58.243785169, (-4.3869997712e+00, -4.3637316627e-01, -1.8814803782e-01,
             -7.7556703231e-03, 3.4790654120e-03, -5.0236470107e-05)),
        2: (64.174522872, (-4.0505262621e+00, -5.1131547893e-01, -2.4520753982e-01,
             -2.2949335085e-02, 7.2001989264e-03, 1.1111805387e-03)),
        4: (73.301959557, (-4.4165963970e+00, -3.6261055578e-01, -1.8042698378e-03,
             1.8416915867e-02, 3.5260700607e-03, -3.1029591265e-04)),
        8: (55.244928068, (2.9474952163e+00, 1.0008739547e-02, 6.3649496228e-02,
             -6.1458271419e-03, 1.6575719860e-03, -1.6085488686e-04)),
        20: (115.401515233, (-2.0036323142e+00, -1.0928987340e-01, -7.9035637533e-03,
             -3.5150367747e-04, 1.0802068193e-04, -6.1461901837e-05)),
        29: (90.805291150, (5.8299498223e-01, 1.0232050941e-01, -3.5097260380e-03,
             2.9008219049e-04, 9.2560008548e-05, -4.0377410592e-05)),
        38: (94.571969285, (-8.6496037827e-01, 2.4203378685e-01, -9.8929999862e-03,
             2.3812535950e-03, 7.3023354851e-05, -1.6058798430e-04)),
        41: (35.395371453, (-3.4271273789e-01, 3.2769296634e-02, -4.7361511462e-03,
             4.5363827181e-04, 7.0661733366e-05, -1.8511085077e-05))}),
    (21, 10, 0.7, True): dict(stop=30, object_distance=30.000000000, table="""
 1    -101.077603289   16.138191050 S   56.6
 2    -135.856521690    1.000000000 A   62.0
 3     121.486820716   43.960763705 S   71.1
 4    -263.342574304    1.000000000 A   70.0
 5     134.302570277   19.751466298 S   63.4
 6      81.164811188    7.416864745 A   54.9
 7     106.508911946   12.822834979 S   54.7
 8     124.043062869   34.000522603 A   52.4
 9    -304.017976942   10.334330818 S   48.5
10     287.052403655   38.321216759 A   47.0
11     -65.216730538   10.000000000 S   46.4
12     215.432800528   42.117979087 A   57.3
13    -257.580675021   31.406280936 S   75.0
14    -158.222268110    1.126586067 A   85.3
15    -613.361611164   31.803934578 S   95.6
16    -215.578635603    1.000000000 A  101.3
17     754.623758684   40.883868788 S  113.4
18    -343.866868535    1.000000000 A  115.4
19     368.425240144   66.188974620 S  118.3
20    -314.574914869    1.179085732 A  116.6
21     295.976836648   33.186441087 S  103.0
22     483.416861174   33.630761570 A   94.9
23    -680.316911683   10.000000000 S   87.1
24     148.573875251   38.808470233 A   79.1
25    -674.688188780   14.130511095 S   78.9
26    -757.083087737   24.263347539 A   79.4
27    -163.314672197   10.064037578 S   79.3
28     419.288536167   19.408626072 A   86.3
29   -1028.940760382   34.681070939 S   89.0
30    -212.397130477   52.512686845 A 93.922033147
31    1698.590366143   52.989170656 S  127.3
32    -259.376958431    1.000000000 A  130.4
33     398.486443423   47.677665341 S  134.7
34    -777.488146175    1.000000000 A  133.8
35     196.097587840   44.833777911 S  122.4
36     762.720406713    1.000000000 A  118.1
37     122.077402832   38.531272760 S   97.3
38     232.196426578    1.051471166 A   90.9
39      65.976991597   14.053250160 S   63.3
40      52.666015558   62.168472414 A   51.6
41     117.182882163   12.538410746 S   30.8
42     324.374190911   11.017655123 A   24.9
""", aspheres={
        1: (58.221689984, (-3.6810161520e+00, -1.3950536052e-01, -1.0866803882e-01,
             -2.0145922545e-02, 6.1176374888e-04, 2.0075435503e-04)),
        2: (63.707550860, (-3.7089170909e+00, -1.5394564184e-01, -1.2621241051e-01,
             -3.3947431676e-02, -1.3724854655e-05, 9.0923245555e-04)),
        4: (71.852278798, (-4.3994543427e+00, -4.4890538854e-01, -7.0744561622e-02,
             -4.7394002231e-03, 2.4513716464e-03, 5.8544177369e-04)),
        8: (53.723142138, (3.7046417061e+00, 1.2467468138e-01, 4.5987694257e-02,
             6.4451132946e-03, 3.0187810089e-05, 1.4558568782e-04)),
        11: (47.677592166, (6.3854272336e-01, 7.4969447364e-03, -1.0305843368e-02,
             3.6813276309e-03, -9.7522520022e-04, 1.8056150719e-04)),
        20: (120.212315161, (-1.8052694467e+00, 1.1798078515e-03, 3.9751841559e-03,
             1.4166398850e-03, 1.4881902318e-04, -1.0714344882e-05)),
        29: (91.697768775, (1.0180810313e+00, 1.2156036646e-01, -9.4688534930e-04,
             9.4975153723e-04, -2.2656055961e-04, 7.6344885759e-05)),
        38: (93.484482058, (-3.3854892691e-01, 2.3336245426e-01, 1.6333339796e-03,
             3.1761694864e-03, -5.2991865904e-04, 1.3881271438e-05)),
        41: (31.313294409, (-4.3859925936e-01, 3.3764590015e-02, -1.0125961053e-02,
             4.3685844711e-03, -7.8907804613e-04, 6.6080559740e-05)),
        42: (25.291851055, (-8.8541147943e-02, 5.2669202304e-03, -5.4309834110e-03,
             2.0952272189e-03, -5.7100593913e-05, -1.7848541975e-05))}),
    (15, 8, 0.8, True): dict(stop=21, object_distance=30.000000000, table="""
 1    -127.865834321   10.000000000 S   57.8
 2     459.793921475   24.464443107 A   66.4
 3     275.306633295   54.698252994 S   87.2
 4    -183.178226043    1.018574093 A   91.0
 5     151.822898618   53.860745095 S   96.0
 6   -1073.120213236  127.529891338 A   92.8
 7     -85.369926667   10.000000000 S   48.5
 8     154.743174004   12.977023529 A   50.2
 9    -424.035413215   10.000000000 S   50.6
10     226.932122675   15.531422482 A   55.0
11    -227.506582199   25.141925581 S   55.9
12    -234.222257048    1.321136062 A   65.7
13    -660.624762371   28.575689556 S   69.3
14    -211.575741962   21.246388300 A   75.8
15    -142.369842087   10.000000000 S   79.6
16     865.031903974   15.350517101 A   97.5
17    6490.820824848   10.290197335 S  107.7
18     862.779976268    7.651807629 A  116.5
19    2790.751935840   58.717030025 S  119.3
20    -209.089898105    3.173762829 A  126.8
21               inf   14.270867891 A 150.662085659
22   13208.651108083  123.235724405 S  160.9
23    -223.613299889    1.654458102 A  176.0
24     435.524258857   65.699647814 S  185.1
25   -1483.605609391    2.202580652 A  183.7
26     210.171099841   80.818985329 S  162.4
27     798.978733876    7.030297970 A  152.8
28     178.226385392   47.503660534 S  123.2
29     534.367336363   17.368850108 A  114.8
30   -2039.465362413   69.778588103 S  112.4
31    -772.429273367   38.887532038 A   71.3
""", aspheres={
        1: (59.416671615, (8.6348408368e-02, -3.0835283752e-01, -2.6759252853e-02,
             -4.6910319310e-03, -1.8004965471e-03, 2.6407627717e-04)),
        3: (89.351771841, (2.6443356106e+00, -1.4392933398e-01, 2.8354157452e-01,
             1.4978354302e-03, 1.6286360582e-02, 3.8277842612e-03)),
        4: (93.521979983, (-1.9476379493e-01, -4.4094673999e-01, 3.1640858620e-01,
             -1.1962380209e-01, 3.2695278826e-02, -5.5531980875e-03)),
        7: (49.896790164, (1.6207074956e+00, 1.7096857407e-01, -2.0668507997e-02,
             3.5088326236e-03, -7.3066680858e-04, 1.8640249132e-04)),
        20: (130.493008424, (-4.5117412651e+00, 3.4814727402e-01, 3.2248381155e-02,
             -2.4788256758e-02, 7.2071567306e-03, -1.1082204356e-03)),
        22: (165.668126095, (6.4291488435e+00, 1.9872894806e-01, -3.9839209496e-02,
             8.6737914480e-03, -7.1105354408e-04, 5.6834078390e-04)),
        29: (118.243509862, (4.5729581416e-01, -5.2836401177e-01, 1.5373009321e-01,
             -2.3998296807e-02, 6.2760993293e-03, -5.0623157090e-04)),
        31: (73.353517793, (-1.6290837029e+00, -3.9922224434e-02, -2.0375263677e-02,
             -3.2454713767e-04, -1.2966859485e-04, -2.4356123458e-05))}),
    (15, 8, 0.8, False): dict(stop=21, object_distance=29.999999982, table="""
 1    -137.285677608   10.000000144 S   58.0
 2     375.234848895   24.529873016 A   66.5
 3     284.051207558   54.672694753 S   86.9
 4    -189.409034585    0.999999982 A   91.1
 5     143.184809931   53.877941044 S   96.4
 6   -1292.980108935  127.521519995 A   93.5
 7     -84.210249685    9.999999980 S   48.5
 8     158.172151397   12.972460454 A   50.2
 9    -409.695781833   10.012729960 S   50.6
10     230.705243117   15.601035954 A   54.9
11    -221.585953897   25.149533996 S   55.9
12    -237.386830572    1.365353639 A   65.8
13    -651.593850191   28.587228300 S   69.4
14    -210.993556464   21.255673459 A   75.9
15    -143.437531407   10.070783789 S   79.8
16     861.785213812   14.968934130 A   97.5
17    6886.723793181   10.365093105 S  107.4
18     860.835127418    7.912096809 A  116.1
19    2854.772741307   58.789739791 S  119.3
20    -208.467656695    3.112018280 A  126.8
21               inf   14.107180712 A 150.938651869
22   15899.646498009  123.097772537 S  161.0
23    -223.821869342    1.605553376 A  176.1
24     436.028750191   65.648957268 S  185.3
25   -1487.940479512    2.141149951 A  183.9
26     210.334258022   80.598708583 S  162.6
27     794.951042742    6.745500358 A  153.2
28     178.216167980   47.169732187 S  123.6
29     528.912216019   18.046447235 A  115.6
30   -1998.450715845   69.607324613 S  112.8
31    -749.465093868   39.466962618 A   72.1
""", aspheres={
        1: (59.629016812, (7.6879367260e-01, -1.8087981617e-01, 1.5864829374e-02,
             -2.4230739176e-03, -9.0957081338e-05, 4.0352183507e-05)),
        3: (89.418588178, (6.1299828305e-01, -5.3881562486e-01, -9.1028360872e-02,
             -1.4855757461e-02, -2.1647159640e-03, -8.2838375061e-04)),
        5: (99.193756776, (2.2958126624e+00, 4.0200069302e-01, 6.0693807321e-02,
             5.0416863741e-03, 3.0767153369e-03, 4.1011544185e-04)),
        7: (49.806700453, (1.6396685449e+00, 1.9317043387e-01, -1.8280886851e-02,
             2.0028861340e-03, -2.5112363313e-04, 4.7301250418e-05)),
        20: (130.461356508, (-5.3036201737e+00, 4.7959521765e-01, 8.2294764396e-03,
             -2.4852049011e-02, 7.3844892147e-03, -1.0328045160e-03)),
        22: (165.772762936, (5.7038981661e+00, 1.4299443746e-01, -3.6176288751e-02,
             5.8856966389e-03, -1.7003078839e-03, 2.7028976780e-04)),
        29: (118.973422899, (2.9322342002e-01, -5.3377732501e-01, 1.7819821634e-01,
             -2.4212609248e-02, 5.2872341653e-03, 2.3397515263e-05)),
        31: (74.153962773, (-1.7006286999e+00, -4.2029525551e-02, -2.4439011609e-02,
             -2.2273353717e-03, -6.7673125664e-04, -1.1482733807e-04))})}


def aspheric_krf_lens(elements=15, aspheres=8, NA=0.7, bi_aspheres=None, wavelength=248.3e-6):
    """All fused silica KrF projection lens of 15 or 21 elements with 8 or 10
    Q-bfs aspheres.

    The lenses of notebook 418 (elements or aspheres), designed for the
    specification of `delano_krf_lens()`, but without its air space of 40 mm
    for the stop: magnification -0.25, image field radius 13.6 mm (a
    26 x 8 mm slit), object to image 1000 mm, centre thicknesses of at least
    10 mm. The 15 elements started from a layout in the y-ybar diagram, the
    21 elements are `delano_krf_lens(start="caldwell")` with its aspheres in
    Q-bfs form; all got the same optimization of the wavefront with 6 terms
    per asphere and the clearances as constraints. RMS wavefront over the
    slit (13 x 5 points), mean and worst, in waves:

    ======== ======== ==== ============ ===== =====
    elements aspheres NA   bi-aspheres  mean  worst
    ======== ======== ==== ============ ===== =====
    15       8        0.7  yes          0.031 0.035
    15       10       0.7  yes          0.025 0.027
    21       8        0.7  yes          0.027 0.031
    21       10       0.7  yes          0.018 0.020
    15       8        0.8  yes          0.046 0.056
    15       8        0.8  no           0.052 0.059
    ======== ======== ==== ============ ===== =====

    Local optima for a comparison, not production designs.

    Parameters
    ----------
    elements : {15, 21}, optional
    aspheres : {8, 10}, optional
        Number of aspheric surfaces.
    NA : {0.7, 0.8}, optional
        Image side NA of the real marginal ray on axis.
    bi_aspheres : bool, optional
        Whether an element may be aspheric on both sides. False only for
        15 elements, 8 aspheres and NA 0.8 (default: True).
    wavelength : number, optional
        Vacuum wavelength in mm (default: KrF, 248.3 nm, the design
        wavelength).

    Returns
    -------
    System
        Lengths in mm, maximum field object_height = 54.4 mm. All surfaces
        have the clear semi diameter of the real ray footprints of the full
        field and NA.
    """

    from .qaspheres import QbfsSurface

    key = (elements, aspheres, NA, True if bi_aspheres is None else bool(bi_aspheres))
    if key not in _ASPHERIC_KRF:
        raise ValueError("(elements, aspheres, NA, bi_aspheres) is one of "
                         f"{sorted(_ASPHERIC_KRF)}.")
    design = _ASPHERIC_KRF[key]
    surfaces = []
    for line in design["table"].strip().splitlines():
        number, R, t, medium, sd = line.split()
        kw = dict(material=fused_silica if medium == "S" else None,
                  n_after=None if medium == "S" else 1.0, semi_diameter=float(sd), label=number)
        if int(number) in design["aspheres"]:
            norm_radius, q = design["aspheres"][int(number)]
            surfaces.append(QbfsSurface(float(R), float(t), q=q, norm_radius=norm_radius, **kw))
        else:
            surfaces.append(Surface(float(R), float(t), **kw))

    return System(surfaces, design["stop"] - 1, wavelength,
                  object_distance=design["object_distance"], object_height=54.4)
