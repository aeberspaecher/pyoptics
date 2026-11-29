"""Sketches of the foundations and conventions, illumination optics, and further instruments. See pyoptics.sketch."""

import numpy as np
from ._primitives import (
    EDGE,
    GLASS,
    ILLUMINATION,
    IMAGING,
    METAL,
    STRAY,
    _finish,
    _patches,
    detector,
    draw_ray,
    label,
    lens,
    mirror,
    paraxial_ray,
    plane,
    point_source,
    prism,
    stop,
)


# ---------------------------------------------------------------------------
# Foundations and conventions (notebook 000)
# ---------------------------------------------------------------------------

def _box(ax, x, y, w, h, title, lines=(), modules=None, color="#eef4fa", edgecolor=EDGE,
         fontsize=8.5):
    """A rounded box with a bold title, some lines of text and a line of
    module names in a monospaced font (the approximation map)."""

    mpatches = _patches()
    ax.add_patch(mpatches.FancyBboxPatch((x - w/2, y - h/2), w, h,
                                         boxstyle="round,pad=0.02,rounding_size=0.15",
                                         facecolor=color, edgecolor=edgecolor, lw=1.1, zorder=3))
    rows = [(title, dict(weight="bold", fontsize=fontsize + 0.5))]
    rows += [(t, dict(fontsize=fontsize)) for t in lines]
    if modules:
        rows.append((modules, dict(fontsize=fontsize - 0.5, family="monospace", color="#1d4f7a")))
    n = len(rows)
    for i, (t, kw) in enumerate(rows):
        yy = y + h/2*(0.62 - 1.24*i/max(n - 1, 1)) if n > 1 else y
        ax.text(x, yy, t, ha="center", va="center", zorder=4, **kw)


def approximation_map(ax, title=None):
    """The levels of approximation from Maxwell's equations down to rays and
    Fraunhofer diffraction, with the pyoptics modules that work on each
    level (notebook 000, foundations and conventions).

    Every arrow names the assumption that leads from one level to the next.
    Polarization (Jones and Stokes vectors) branches off where the field is
    a sum of transverse plane waves, interfaces and thin films where the
    medium is piecewise homogeneous in planar layers; both are exact
    solutions of Maxwell's equations under these assumptions.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    W, H = 4.7, 1.25
    boxes = {
        "maxwell": (8.0, 10.0, "Maxwell's equations",
                    ("∇×E = −∂B/∂t,  ∇×H = J + ∂D/∂t",),
                    "fdtd  (time domain, any structure)"),
        "vector": (8.0, 7.9, "vector Helmholtz equation",
                   ("∇×∇×E − k₀² n²(r) E = 0",),
                   "fdfd  litho.rcwa  analytical (Mie)"),
        "layers": (2.2, 7.9, "planar interfaces and layers",
                   ("Fresnel coefficients, 2×2 matrices",),
                   "interfaces  thin_films  coatings"),
        "jones": (13.6, 7.9, "polarization",
                  ("E⊥ = (E_x, E_y): Jones, Stokes, Mueller",),
                  "polarization  litho.jones_pupil"),
        "scalar": (8.0, 5.8, "scalar Helmholtz equation",
                   ("(∇² + k₀² n²(r)) U = 0",),
                   "wpm  fdfd (2D: Ez or Hz exactly)"),
        "angular": (4.6, 3.7, "angular spectrum = Rayleigh-Sommerfeld",
                    ("U = Σ A(k⊥) exp(i(k⊥·r⊥ + k_z z))",),
                    "propagators (also vectorial)  tilted"),
        "eikonal": (11.4, 3.7, "eikonal and rays",
                    ("|∇S|² = n²,  d/ds(n dr/ds) = ∇n",),
                    "raytrace  grin  raywave"),
        "fresnel": (4.6, 1.6, "Fresnel (paraxial) diffraction",
                    ("2ik ∂_z u + ∇⊥² u = 0: Gaussian beams",),
                    "propagators.fresnel_*  beams  modes"),
        "abcd": (11.4, 1.6, "paraxial rays",
                 ("(y, nu) → ABCD,  q-law for beams",),
                 "abcd  delano  raytrace.paraxial()"),
        "fraun": (4.6, -0.5, "Fraunhofer diffraction, imaging",
                  ("far field = Fourier transform of the pupil",),
                  "propagators.fraunhofer  imaging  litho"),
    }
    colors = {"maxwell": "#fde9c9", "layers": "#e6f2e3", "jones": "#efe6f5"}
    widths = {"layers": 4.2, "jones": 4.2}
    for key, (x, y, t, lines, mods) in boxes.items():
        _box(ax, x, y, widths.get(key, W), H, t, lines, mods,
             color=colors.get(key, "#eef4fa"))

    def link(a, b, text, side="right", dx=0.0, ls="-", rad=0.0, fontsize=7.8):
        xa, ya = boxes[a][:2]
        xb, yb = boxes[b][:2]
        if abs(ya - yb) < 1e-9:      # horizontal link
            sgn = np.sign(xb - xa)
            p0, p1 = (xa + sgn*widths.get(a, W)/2, ya), (xb - sgn*widths.get(b, W)/2, yb)
        else:
            p0, p1 = (xa + dx, ya - H/2), (xb + dx, yb + H/2)
        ax.annotate("", xy=p1, xytext=p0, zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color="0.3", lw=1.0, ls=ls,
                                    mutation_scale=10, shrinkA=1, shrinkB=1,
                                    connectionstyle="arc3,rad=%g" % rad))
        xm, ym = (p0[0] + p1[0])/2, (p0[1] + p1[1])/2
        if abs(ya - yb) < 1e-9:
            ax.text(xm, ym - 0.1, text, fontsize=fontsize, color="0.25", style="italic",
                    ha="center", va="top", zorder=4)
            return
        off = 0.12 if side == "right" else -0.12
        ax.text(xm + off, ym, text, fontsize=fontsize, color="0.25", style="italic",
                ha="left" if side == "right" else "right", va="center", zorder=4)

    link("maxwell", "vector", "time harmonic exp(−iωt),\nlinear isotropic medium")
    link("maxwell", "jones", "transverse plane waves", rad=-0.15)
    link("vector", "layers", "planar\nlayers")
    link("vector", "scalar", "n varies slowly over λ:\ncomponents decouple")
    link("scalar", "angular", "homogeneous n", side="left")
    link("scalar", "eikonal", "λ → 0:  U = A exp(ik₀S)")
    link("angular", "fresnel", "paraxial: k_z ≈ k − k⊥²/2k", side="left")
    link("eikonal", "abcd", "small angles and heights")
    link("fresnel", "fraun", "far field: N_F = a²/λz ≪ 1\n(or the focal plane of a lens)",
         side="left")
    ax.annotate("", xy=(11.4 - W/2, 1.6), xytext=(4.6 + W/2, 1.6), zorder=2,
                arrowprops=dict(arrowstyle="<|-|>", color="0.45", lw=1.0, ls="--",
                                mutation_scale=10))
    ax.text(8.0, 1.75, "same matrices", fontsize=7.8, color="0.35", style="italic",
            ha="center", va="bottom")
    ax.annotate("", xy=(11.4 - W/2, 3.7), xytext=(4.6 + W/2, 3.7), zorder=2,
                arrowprops=dict(arrowstyle="<|-|>", color="0.45", lw=1.0, ls="--",
                                mutation_scale=10))
    ax.text(8.0, 3.85, "rays ↔ waves:\nstationary phase", fontsize=7.8, color="0.35",
            style="italic", ha="center", va="bottom")
    _finish(ax, (-0.1, 16.1), (-1.4, 10.9), title)


def sign_conventions(ax, title=None):
    """Coordinates and sign conventions of pyoptics in one meridional
    section (notebook 000, foundations and conventions): the axes, the direction of propagation, the
    signs of radii, thicknesses, ray angles and field angles, and the two
    mirror conventions of `abcd` (unfolded) and `raytrace` (real geometry).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    # axes
    z0, y0 = -1.7, -1.85
    arrow(ax, z0, y0, z0 + 1.0, y0, color="0.1", lw=1.4)
    arrow(ax, z0, y0, z0, y0 + 1.0, color="0.1", lw=1.4)
    ax.add_patch(mpatches.Circle((z0, y0), 0.09, facecolor="white", edgecolor="0.1", lw=1.2,
                                 zorder=5))
    ax.plot(z0, y0, "o", color="0.1", ms=2.5, zorder=6)
    label(ax, z0 + 1.12, y0, "z", fontsize=11, ha="left")
    label(ax, z0, y0 + 1.15, "y", fontsize=11, va="bottom")
    label(ax, z0 - 0.15, y0 - 0.2, "x (towards you)", fontsize=8, ha="right", va="top")
    ax.plot([-1.2, 13.3], [0, 0], color="0.6", lw=0.8, ls="-.", zorder=1)
    label(ax, 9.6, 0.12, "optical axis", fontsize=8, ha="right", va="bottom", color="0.4")
    # incoming plane wave with tilted field
    field = np.deg2rad(12)
    for yy in (0.55, 1.0, 1.45):
        ax.plot([-1.0, 1.4], [yy - 0.9 - 2.4*np.tan(field), yy - 0.9], color=ILLUMINATION, lw=1.0)
    label(ax, 0.6, -1.15, "field > 0: rays go up (+y)", fontsize=8, color="#8a6300")
    # wave crest moving in +z
    zz = np.linspace(-1.0, 1.5, 200)
    ax.plot(zz, 1.85 + 0.18*np.cos(2*np.pi*zz/0.5), color=IMAGING, lw=1.0)
    arrow(ax, 0.9, 2.25, 1.6, 2.25, color=IMAGING, lw=1.2)
    label(ax, 0.25, 2.55, "exp(i(kz − ωt)) travels in +z", fontsize=8.5, color=IMAGING)
    # biconvex lens with its two centres of curvature
    zv1, zv2, h, R1, R2 = 3.0, 3.9, 1.3, 2.2, -2.2
    yy = np.linspace(-h, h, 61)
    s1 = zv1 + R1 - np.sqrt(R1**2 - yy**2)
    s2 = zv2 + R2 + np.sqrt(R2**2 - yy**2)
    ax.add_patch(mpatches.Polygon(np.r_[np.c_[s1, yy], np.c_[s2[::-1], yy[::-1]]], closed=True,
                                  facecolor=GLASS, edgecolor=EDGE, lw=1.1, zorder=3))
    for zv, R, name, yl in ((zv1, R1, "R₁ > 0", -0.45), (zv2, R2, "R₂ < 0", -0.95)):
        c = zv + R
        ax.plot(c, 0, "+", color="0.2", ms=8, mew=1.2, zorder=5)
        arrow(ax, zv, yl, c, yl, color="0.3", lw=0.9)
        label(ax, (zv + c)/2, yl - 0.18, name, fontsize=8.5, va="top")
    label(ax, zv1 + R1, 0.2, "C₁", fontsize=8, va="bottom")
    label(ax, zv2 + R2, 0.2, "C₂", fontsize=8, va="bottom")
    label(ax, 3.45, 1.75, "R > 0: centre of\ncurvature in +z", fontsize=8.5)
    # thickness
    arrow(ax, zv1, -1.55, zv2, -1.55, style="<->", color="0.3", lw=0.9)
    label(ax, 3.45, -1.75, "d > 0", fontsize=8.5, va="top")
    # a ray with positive slope behind the lens
    zr0, zr1 = 6.0, 8.2
    ax.plot([zr0, zr1], [-0.3, 0.7], color=IMAGING, lw=1.4, zorder=4)
    ax.plot([zr0, zr0 + 1.2], [-0.3, -0.3], color="0.5", lw=0.7, ls=":")
    a = np.arctan2(1.0, zr1 - zr0)
    arc = np.linspace(0, a, 20)
    ax.plot(zr0 + 0.9*np.cos(arc), -0.3 + 0.9*np.sin(arc), color=IMAGING, lw=0.8)
    label(ax, 7.4, 1.25, "u = dy/dz > 0\n(ABCD: reduced angle n·u)", fontsize=8, color=IMAGING)
    # concave mirror at the end: two conventions
    zm, Rm, hm = 12.2, -2.6, 1.3
    ym = np.linspace(-hm, hm, 61)
    sm = zm + Rm + np.sqrt(Rm**2 - ym**2)
    ax.plot(sm, ym, color="0.2", lw=2.4, zorder=4)
    for yh in np.linspace(-hm, hm, 9):
        zs = zm + Rm + np.sqrt(Rm**2 - yh**2)
        ax.plot([zs, zs + 0.15], [yh, yh + 0.1], color="0.2", lw=0.7)
    for yb in (-0.8, 0.8):
        zs = zm + Rm + np.sqrt(Rm**2 - yb**2)
        ax.plot([9.6, zs], [yb, yb], color=LASER, lw=1.0)
        ax.plot([zs, zm + Rm/2], [yb, 0], color=LASER, lw=1.0, ls="--")
    ax.plot(zm + Rm, 0, "+", color="0.2", ms=8, mew=1.2, zorder=5)
    label(ax, zm + Rm, -0.2, "C", fontsize=8, va="top")
    label(ax, 11.4, 2.0, "concave mirror:\nraytrace R < 0 (real geometry,\nthicknesses behind it < 0)\n"
          "abcd R > 0 (unfolded, f = R/2)", fontsize=8)
    _finish(ax, (-3.2, 13.5), (-2.4, 2.9), title)


def diffraction_geometry(ax, title=None):
    """Geometry of the Rayleigh-Sommerfeld diffraction integral (notebook
    000, foundations and conventions): a plane wave on an aperture in the plane z = 0, secondary wavelets
    exp(ikr)/r from its points, the distance r and the angle theta from a
    point Q of the aperture to the observation point P.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    a = 1.0
    # screen with an opening
    for y_a, y_b in ((a, 2.0), (-2.0, -a)):
        ax.add_patch(_patches().Rectangle((-0.06, y_a), 0.12, y_b - y_a, facecolor=METAL,
                                          edgecolor="none", zorder=3))
    # incident plane wave
    for z in (-2.2, -1.7, -1.2, -0.7):
        ax.plot([z, z], [-1.6, 1.6], color=ILLUMINATION, lw=1.0)
    arrow(ax, -2.4, 1.85, -1.3, 1.85, color="#8a6300", lw=1.2)
    label(ax, -1.85, 2.1, "U₀ exp(ikz)", fontsize=9, color="#8a6300")
    # wavelets
    for yq in np.linspace(-0.8, 0.8, 5):
        for rr in (0.35, 0.7, 1.05):
            th = np.linspace(-np.pi/2, np.pi/2, 60)
            ax.plot(rr*np.cos(th), yq + rr*np.sin(th), color=IMAGING, lw=0.6, alpha=0.45)
    # Q, P, r, theta
    Q, P = np.array([0.0, -0.45]), np.array([5.2, 1.4])
    ax.plot(*Q, "o", color="0.1", ms=4, zorder=6)
    ax.plot(*P, "o", color=LASER, ms=6, zorder=6)
    arrow(ax, Q[0], Q[1], P[0], P[1], color="0.2", lw=1.1)
    label(ax, Q[0] - 0.15, Q[1] - 0.05, "Q = (x′, y′, 0)", fontsize=9, ha="right")
    label(ax, P[0] + 0.15, P[1] + 0.05, "P = (x, y, z)", fontsize=9, ha="left", color=LASER)
    label(ax, 2.5, 0.8, "r", fontsize=11, style="italic")
    ax.plot([Q[0], Q[0] + 2.0], [Q[1], Q[1]], color="0.5", lw=0.8, ls=":")
    th = np.arctan2(P[1] - Q[1], P[0] - Q[0])
    arc = np.linspace(0, th, 20)
    ax.plot(Q[0] + 1.4*np.cos(arc), Q[1] + 1.4*np.sin(arc), color="0.3", lw=0.8)
    label(ax, Q[0] + 1.65, Q[1] + 0.2, "θ", fontsize=10)
    label(ax, 0.0, -2.25, "aperture, z = 0", fontsize=9, va="top")
    ax.plot([-2.6, 6.4], [0, 0], color="0.6", lw=0.7, ls="-.", zorder=1)
    label(ax, 6.4, -0.15, "z", fontsize=10, ha="right", va="top")
    label(ax, 3.1, -1.25, "U(P) = (1/iλ) ∫ U(Q) cos θ exp(ikr)/r dA\n"
          "(Rayleigh-Sommerfeld I, kr ≫ 1)", fontsize=9)
    label(ax, 3.1, -1.95, "Green's function of (∇² + k²): exp(ikr)/(4πr)", fontsize=8.5, color="0.35")
    _finish(ax, (-2.8, 6.6), (-2.5, 2.4), title)


def eikonal_wavefronts(ax, n2=1.5, title=None):
    """Rays and wavefronts of a point source in front of a glass block
    (notebook 000, foundations and conventions): the wavefronts are the surfaces of constant optical path
    S, computed along the refracted rays, and the rays are their normals
    (grad S = n s). In the glass the wavefronts are closer by 1/n, and they
    are no longer spheres: the virtual source of the refracted rays is
    smeared out (spherical aberration of a plane surface).

    Parameters
    ----------
    ax : matplotlib Axes
    n2 : number, optional
        Index of the block.
    title : str, optional
    """

    zs, zi, z_end, h = 0.0, 2.0, 6.0, 1.7
    ax.add_patch(_patches().Rectangle((zi, -h - 0.15), z_end - zi, 2*h + 0.3, facecolor=GLASS,
                                      edgecolor=EDGE, lw=1.0, zorder=1))
    point_source(ax, zs, 0.0, color=ILLUMINATION, size=50)
    angles = np.deg2rad(np.linspace(-38, 38, 13))
    rays = []
    for a in angles:
        y_i = (zi - zs)*np.tan(a)
        a2 = np.arcsin(np.sin(a)/n2)
        y_e = y_i + (z_end - zi)*np.tan(a2)
        rays.append((a, y_i, a2, y_e))
        ax.plot([zs, zi, z_end], [0, y_i, y_e], color=IMAGING, lw=0.8, alpha=0.8, zorder=2)
    # wavefronts: points of equal optical path S along the rays
    step = 0.45
    for S in np.arange(step, 8.0, step):
        pts = []
        for a, y_i, a2, y_e in rays:
            L1 = (zi - zs)/np.cos(a)
            if S <= L1:
                pts.append((zs + S*np.cos(a), S*np.sin(a)))
            else:
                s2 = (S - L1)/n2
                if zi + s2*np.cos(a2) > z_end:
                    pts = None
                    break
                pts.append((zi + s2*np.cos(a2), y_i + s2*np.sin(a2)))
        if pts is None:
            continue
        pts = np.array(pts)
        th = np.linspace(angles[0], angles[-1], 60)
        L1 = (zi - zs)/np.cos(th)
        if S <= (zi - zs):          # whole wavefront still in air: a circle arc
            ax.plot(zs + S*np.cos(th), S*np.sin(th), color="0.25", lw=1.0, zorder=3)
        else:
            ax.plot(pts[:, 0], pts[:, 1], color="0.25", lw=1.0, zorder=3)
    label(ax, 1.0, 1.85, "S = const", fontsize=9)
    label(ax, 4.0, 1.95, "n = %.1f: wavefronts closer by 1/n" % n2, fontsize=9, va="bottom")
    label(ax, 4.0, -1.95, "rays ⊥ wavefronts:  ∇S = n ŝ,  |∇S| = n", fontsize=9, va="top")
    _finish(ax, (-0.5, 6.3), (-2.6, 2.5), title)


# ---------------------------------------------------------------------------
# illumination optics: étendue and nonimaging concentrators (notebooks 602 (étendue) and 603 (nonimaging concentrators))

SOURCE_COLORS = ("#3b4cc0", "0.45", "#b40426")   # bottom, centre and top of a source
ABSORBER = "0.12"


def _clip_x(poly, lo, hi):
    """Clip a polygon (N, 2) to lo <= x <= hi (Sutherland-Hodgman)."""

    def clip(pts, keep, x0):
        out = []
        for i in range(len(pts)):
            p, q = pts[i - 1], pts[i]
            cut = p + (x0 - p[0])/(q[0] - p[0])*(q - p) if q[0] != p[0] else q
            if keep(q):
                if not keep(p):
                    out.append(cut)
                out.append(q)
            elif keep(p):
                out.append(cut)
        return out

    pts = [np.asarray(p, float) for p in poly]
    pts = clip(pts, lambda p: p[0] >= lo, lo)
    if pts:
        pts = clip(pts, lambda p: p[0] <= hi, hi)
    return np.array(pts).reshape(-1, 2)


def _mirror_trace(p, d, walls, z_min, z_max, max_bounces=60):
    """Trace a ray in the (z, y) plane from p along d, reflected at the
    polyline mirrors walls, until it crosses z_min or z_max.

    Returns the vertices (M, 2) and the number of reflections.
    """

    p = np.asarray(p, float)
    d = np.asarray(d, float)/np.hypot(*d)
    segs = np.concatenate([np.stack([w[:-1], w[1:]], axis=1) for w in walls])
    A, E = segs[:, 0], segs[:, 1] - segs[:, 0]
    pts = [p]
    for k in range(max_bounces + 1):
        den = d[0]*E[:, 1] - d[1]*E[:, 0]
        AP = A - p
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (AP[:, 0]*E[:, 1] - AP[:, 1]*E[:, 0])/den
            s = (AP[:, 0]*d[1] - AP[:, 1]*d[0])/den
        ok = (np.abs(den) > 1e-14) & (t > 1e-7) & (s >= 0) & (s <= 1)
        if d[0] > 0:
            t_end = (z_max - p[0])/d[0]
        elif d[0] < 0:
            t_end = (z_min - p[0])/d[0]
        else:
            t_end = 1e3
        if not ok.any() or t[ok].min() >= t_end*(1 - 5e-3) or k == max_bounces:
            pts.append(p + t_end*d)
            break
        i = np.flatnonzero(ok)[np.argmin(t[ok])]
        p = p + t[i]*d
        nrm = np.array([-E[i, 1], E[i, 0]])/np.hypot(*E[i])
        d = d - 2*(d @ nrm)*nrm
        pts.append(p)
    return np.array(pts), k


def _cpc_wall(theta, a_exit, n=300, phi=None):
    """Upper wall of a 2D CPC with the entrance at z = 0 and the exit at z = L.

    The wall is a parabola with its focus on the lower exit rim and its axis
    tilted by theta, r = 2f/(1 - cos(phi)) with f = (1 + sin(theta)) a_exit,
    from phi = 2 theta (entrance) to theta + pi/2 (exit); other phi continue
    the parabola. Returns z, y, the entrance half width a and the length L.
    """

    f = a_exit*(1 + np.sin(theta))
    a = a_exit/np.sin(theta)
    L = (a + a_exit)/np.tan(theta)
    if phi is None:
        phi = np.linspace(2*theta, theta + np.pi/2, n)
    r = 2*f/(1 - np.cos(phi))
    return L - r*np.cos(phi - theta), r*np.sin(phi - theta) - a_exit, a, L


def _hyperbolic_lens(a, f, n=1.5, edge=0.04):
    """Plano-convex lens, flat front at z = 0, hyperbolic back (K = -n^2).

    Returns the sag function, its derivative and the back vertex z_v; the
    axial focus is at z_v + f.
    """

    c, K = -1/((n - 1)*f), -n**2

    def sag(y):
        return c*y**2/(1 + np.sqrt(1 - (1 + K)*c**2*y**2))

    def dsag(y):
        return c*y/np.sqrt(1 - (1 + K)*c**2*y**2)

    return sag, dsag, edge - sag(a)


def _lens_ray(y0, angle, a, f, n=1.5, z_start=-1.0):
    """A meridional ray through the hyperbolic lens of _hyperbolic_lens():
    it meets the flat front at the height y0 with the angle (radians) to the
    axis. Returns the vertices (start, front, back) and the exit direction."""

    sag, dsag, z_v = _hyperbolic_lens(a, f, n)
    sb = np.sin(angle)/n
    d = np.array([np.sqrt(1 - sb**2), sb])
    lo, hi = 0.0, 4*(z_v + a)
    for _ in range(80):
        t = 0.5*(lo + hi)
        if t*d[0] - z_v - sag(y0 + t*d[1]) < 0:
            lo = t
        else:
            hi = t
    q = np.array([0.0, y0]) + lo*d
    N = np.array([1.0, -dsag(q[1])])
    N /= np.hypot(*N)
    ci = d @ N
    st2 = n**2*(1 - ci**2)
    e = n*d + (np.sqrt(max(1 - st2, 0.0)) - n*ci)*N
    p0 = np.array([z_start, y0 + z_start*np.tan(angle)])
    return np.array([p0, [0.0, y0], q]), e/np.hypot(*e)


def _draw_hyperbolic_lens(ax, a, f, n=1.5, z=0.0, y=0.0, text=None, fontsize=9):
    sag, _, z_v = _hyperbolic_lens(a, f, n)
    yy = np.linspace(-a, a, 81)
    pts = np.r_[np.c_[np.zeros(2), [-a, a]], np.c_[z_v + sag(yy[::-1]), yy[::-1]]]
    ax.add_patch(_patches().Polygon(pts + [z, y], closed=True, facecolor=GLASS,
                                    edgecolor=EDGE, lw=1, zorder=3))
    if text:
        label(ax, z + z_v/2, y - a - 0.12, text, va="top", fontsize=fontsize)
    return z_v


def _phase_axes(ax, z0, y0, ex, ey, xlabel="x", ylabel="p"):
    arrow(ax, z0 - ex, y0, z0 + ex, y0, color="0.45", lw=0.8)
    arrow(ax, z0, y0 - ey, z0, y0 + ey, color="0.45", lw=0.8)
    label(ax, z0 + ex + 0.06, y0, xlabel, ha="left", fontsize=8, color="0.3")
    label(ax, z0, y0 + ey + 0.04, ylabel, va="bottom", fontsize=8, color="0.3")


def _phase_poly(ax, z0, y0, sx, sy, xp, color, filled=True, zorder=4):
    pts = np.c_[z0 + sx*xp[:, 0], y0 + sy*xp[:, 1]]
    if filled:
        ax.add_patch(_patches().Polygon(pts, closed=True, facecolor=color, edgecolor=color,
                                        alpha=0.55, lw=0.6, zorder=zorder))
    else:
        ax.add_patch(_patches().Polygon(pts, closed=True, facecolor="none", edgecolor="0.4",
                                        ls="--", lw=0.8, zorder=zorder))


def phase_space_portraits(ax, title=None):
    """Sketch of the three systems of notebook 602 (étendue), section 1, and what they
    do to the phase space of a strip source.

    A strip source (width w, every point emitting into abs(p) <= NA, the
    colours mark its bottom, centre and top) followed by free space, by a
    singlet observed in its back focal plane, and by a glass rod. Next to
    each the phase space (x, p) at the end, over the source rectangle
    (dashed): free space shears it, the lens turns it by 90 degrees, the rod
    cuts the sheared strip into pieces and folds them back into its width.
    Paraxial and not to scale.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    h, na, n_rod = 0.5, 0.3, 1.5
    t_air, t_rod = np.tan(np.arcsin(na)), np.tan(np.arcsin(na/n_rod))
    D, F, L_rod = 2.5, 3.2, 6.4
    rows = [(0.0, "free space"), (-3.5, "singlet, observed in its back focal plane"),
            (-6.8, "glass rod (n = 1.5), as wide as the source")]
    z_ps, sx, sy = 8.4, 0.62, 2.0
    pp = np.linspace(-na, na, 41)
    src = np.array([[-h, -na], [h, -na], [h, na], [-h, na]])
    for k, (y0, name) in enumerate(rows):
        ax.plot([0, 0], [y0 - h, y0 + h], color=ILLUMINATION, lw=5, solid_capstyle="butt",
                zorder=4)
        label(ax, -0.3, y0 + 1.55, name, ha="left", fontsize=9)
        ys = (-h, 0.0, h)
        if k == 0:
            for y_s, col in zip(ys, SOURCE_COLORS):
                for u in np.linspace(-t_air, t_air, 5):
                    ax.plot([0, D], [y0 + y_s, y0 + y_s + D*u], color=col, lw=0.9, zorder=2)
            plane(ax, D, 1.4, color="0.5")
            ax.plot([D, D], [y0 - 1.4, y0 + 1.4], color="0.55", ls=":", lw=1)
            shape = np.r_[np.c_[-h + D*pp/np.sqrt(1 - pp**2), pp],
                          np.c_[h + D*pp[::-1]/np.sqrt(1 - pp[::-1]**2), pp[::-1]]]
            shapes = [shape]
        elif k == 1:
            lens(ax, F, 1.3, thickness=0.3)
            ax.patches[-1].set_xy(ax.patches[-1].get_xy() + [0, y0])
            for y_s, col in zip(ys, SOURCE_COLORS):
                for u in np.linspace(-t_air, t_air, 5):
                    zz, yy = paraxial_ray([(F, F)], 0.0, y_s, u, 2*F)
                    ax.plot(zz, y0 + yy, color=col, lw=0.9, zorder=2)
            ax.plot([2*F]*2, [y0 - 1.4, y0 + 1.4], color="0.55", ls=":", lw=1)
            label(ax, 2*F, y0 - 1.5, "back focal plane", va="top", fontsize=8, color="0.4")
            shapes = [np.array([[-F*na, -h/F], [F*na, -h/F], [F*na, h/F], [-F*na, h/F]])]
        else:
            ax.add_patch(mpatches.Rectangle((0, y0 - h), L_rod, 2*h, facecolor=GLASS,
                                            edgecolor=EDGE, lw=1, zorder=1))
            zz = np.linspace(0, L_rod, 300)
            for y_s, col in zip(ys, SOURCE_COLORS):
                for u in np.linspace(-t_rod, t_rod, 5):
                    ax.plot(zz, y0 + _fold(0.999*y_s + u*zz, h), color=col, lw=0.9, zorder=2)
            unf = np.r_[np.c_[-h + L_rod*np.tan(np.arcsin(pp/n_rod)), pp],
                        np.c_[h + L_rod*np.tan(np.arcsin(pp[::-1]/n_rod)), pp[::-1]]]
            shapes = []
            for m in range(-6, 7):
                piece = _clip_x(unf, (2*m - 1)*h, (2*m + 1)*h)
                if len(piece) > 2:
                    sgn = (-1)**m
                    shapes.append((np.c_[sgn*(piece[:, 0] - 2*m*h), sgn*piece[:, 1]],
                                   "#7aa6c8" if m % 2 == 0 else "#c9a64a"))
        _phase_axes(ax, z_ps, y0, 1.25, 0.8)
        _phase_poly(ax, z_ps, y0, sx, sy, src, None, filled=False)
        for s in shapes:
            s, col = s if isinstance(s, tuple) else (s, "#7aa6c8")
            _phase_poly(ax, z_ps, y0, sx, sy, s, col)
    label(ax, z_ps, rows[0][0] + 1.55, "phase space at the end\n(dashed: the source)",
          fontsize=8, va="bottom", color="0.3")
    label(ax, z_ps, rows[0][0] - 1.0, "sheared", fontsize=8, va="top", color="0.3")
    label(ax, z_ps, rows[1][0] - 1.0, "turned by 90°", fontsize=8, va="top", color="0.3")
    label(ax, z_ps, rows[2][0] - 1.0, "cut and folded\n(brown: pieces flipped)", fontsize=8,
          va="top", color="0.3")
    label(ax, -0.15, rows[2][0] - 0.75, "source: width w, |p| ≤ NA", ha="left", va="top",
          fontsize=8, color="0.3")
    _finish(ax, (-0.5, z_ps + 1.6), (rows[2][0] - 1.7, 2.4), title)


def liouville_lens(ax, text="reduction lens (Caldwell's KrF lens, 4×)", title=None):
    """Sketch of Liouville's theorem in a reducing lens (notebook 602, étendue, section 2).

    Three points of an object field of radius h each emit into a cone of
    numerical aperture NA; the lens images the field 4x reduced, and the
    image cones have 4x the NA, so h NA = h' NA' and the étendue
    pi^2 (h NA)^2 is the same on both sides.

    Parameters
    ----------
    ax : matplotlib Axes
    text : str, optional
        Label of the lens.
    title : str, optional
    """

    mpatches = _patches()
    h, m = 1.6, 0.25
    u = np.arcsin(0.16)
    up = np.arcsin(0.16/m)
    z_obj, z1, z2, z_img = 0.0, 2.4, 5.4, 7.6
    ax.plot([z_obj]*2, [-h, h], color="0.3", lw=1.5, zorder=4)
    ax.plot([z_img]*2, [-m*h, m*h], color="0.3", lw=1.5, zorder=4)
    for y, col in zip((-h, 0.0, h), SOURCE_COLORS):
        L1 = 1.7
        band(ax, [z_obj, z_obj + L1], [y, y + L1*np.tan(u)], [z_obj, z_obj + L1],
             [y, y - L1*np.tan(u)], color=col, alpha=0.25)
        L2 = 1.25
        yi = -m*y
        band(ax, [z_img - L2, z_img], [yi + L2*np.tan(up), yi], [z_img - L2, z_img],
             [yi - L2*np.tan(up), yi], color=col, alpha=0.25)
        ax.plot(z_obj, y, "o", color=col, ms=4, zorder=5)
        ax.plot(z_img, yi, "o", color=col, ms=4, zorder=5)
    zs = np.linspace(z1 + 0.25, z2 - 0.25, 6)
    hs = np.interp(zs, [z1, z2], [1.7, 1.0])
    for z_, h_ in zip(zs, hs):
        lens(ax, z_, h_, thickness=0.28)
    ax.add_patch(mpatches.FancyBboxPatch((z1, -1.9), z2 - z1, 3.8, boxstyle="round,pad=0.02",
                                         facecolor="none", edgecolor="0.6", ls="--", lw=0.8))
    label(ax, (z1 + z2)/2, -2.0, text, va="top", fontsize=8)
    label(ax, z_obj, -h - 0.15, "object field\nradius h, NA", va="top", fontsize=8)
    label(ax, z_img, -m*h - 0.9, "image: h′ = h/4,\nNA′ = 4 NA", va="top", fontsize=8)
    label(ax, (z_obj + z_img)/2, 2.25, "h NA = h′ NA′: the étendue π²(h NA)² is the same on "
          "both sides", fontsize=9, va="bottom")
    label(ax, (z_obj + z_img)/2, -2.75, "conserved ray by ray: the 4D phase space volume "
          "(det J = 1) and the skew invariant n(xM − yL)", fontsize=8, va="top", color="0.3")
    _finish(ax, (-0.8, z_img + 0.8), (-3.2, 2.7), title)


def burning_glass(ax, lens="hyperbolic", title=None):
    """Sketch of a lens as a burning glass (notebook 602, étendue, sections 3 and 4).

    lens="ideal": the paraxial ideal lens of lens design programs sends
    every parallel bundle to the point where its chief ray meets the focal
    plane, x' = f tan(theta); the map from the lens to the focal plane
    compresses phase space by det J = cos^4 theta'.

    lens="hyperbolic": sunlight (the cone of the solar disk, half angle
    alpha, exaggerated) through a plano-convex lens with a hyperbolic back
    at f/0.5. The axial bundle meets in a perfect focus; the bundle from the
    edge of the Sun is smeared by coma because the lens does not obey the
    sine condition. A round absorber sits in the focal plane on the image of
    the Sun (radius f alpha); the converging cone has the NA' of the
    marginal ray. The rays are traced exactly through the hyperbola.

    Parameters
    ----------
    ax : matplotlib Axes
    lens : {"hyperbolic", "ideal"}, optional
    title : str, optional
    """

    if lens == "ideal":
        f, hl, th = 2.4, 1.5, np.radians(16)
        ax.plot([0, 0], [-hl, hl], color=EDGE, lw=1.5, zorder=4)
        for s in (1, -1):
            arrow(ax, 0, s*(hl - 0.2), 0, s*hl, color=EDGE, lw=1.5)
        for ang, col in ((0.0, ILLUMINATION), (th, "#b40426")):
            yf = f*np.tan(ang)
            for y in np.linspace(-0.92*hl, 0.92*hl, 7):
                ax.plot([-1.4, 0, f], [y - 1.4*np.tan(ang), y, yf], color=col, lw=0.9,
                        zorder=2)
        ax.plot([f, f], [-hl, hl + 0.2], color="0.55", ls=":", lw=1)
        label(ax, f + 0.08, f*np.tan(th), "x′ = f tan θ", ha="left", fontsize=9)
        ax.plot([0, f], [0, 0], color="0.5", lw=0.6, ls="-.")
        aa = np.linspace(0, th, 20)
        z_a, y_a = -1.4, -1.4*np.tan(th)
        ax.plot(z_a + 0.8*np.cos(aa), y_a + 0.8*np.sin(aa), color="0.3", lw=0.8)
        ax.plot([z_a, z_a + 1.0], [y_a, y_a], color="0.3", lw=0.6)
        label(ax, z_a + 0.95, y_a + 0.12, "θ", fontsize=9, ha="left")
        label(ax, 0, -hl - 0.12, "ideal (paraxial) lens", va="top", fontsize=8)
        label(ax, f, -hl - 0.12, "focal plane", va="top", fontsize=8, color="0.4")
        label(ax, f/2, hl + 0.55, "every bundle to a perfect point, but\n"
              "det J = cos⁴θ′ < 1: phase space compressed", fontsize=8, va="bottom",
              color="0.3")
        _finish(ax, (-1.6, f + 1.3), (-hl - 0.5, hl + 1.3), title)
        return

    a, f, n = 1.0, 1.0, 1.5
    alpha = np.radians(2.5)
    z_v = _draw_hyperbolic_lens(ax, a, f, n, text="hyperbolic lens, f/0.5")
    z_f = z_v + f
    for ang, col in ((0.0, ILLUMINATION), (alpha, "#b40426")):
        for y0 in np.linspace(-0.95*a, 0.95*a, 9):
            V, e = _lens_ray(y0, -ang, a, f, n, z_start=-1.6)
            t = (z_f + 0.35 - V[-1, 0])/e[0]
            V = np.r_[V, [V[-1] + t*e]]
            ax.plot(V[:, 0], V[:, 1], color=col, lw=0.8, zorder=2)
    _sun(ax, -2.1, 0.0, r=0.22)
    ax.plot([z_f, z_f], [-0.65, 0.65], color="0.55", ls=":", lw=1)
    r_sun = f*alpha
    ax.plot([z_f, z_f], [-r_sun, r_sun], color=ABSORBER, lw=4, solid_capstyle="butt",
            zorder=5)
    label(ax, z_f + 0.1, -0.35, "absorber on the\nimage of the Sun,\nradius f α", ha="left",
          va="top", fontsize=8)
    V, e = _lens_ray(0.999*a, 0.0, a, f, n)
    na = abs(e[1])
    label(ax, z_f + 0.1, 0.32, "NA′ = {:.2f}".format(na), ha="left", fontsize=8)
    label(ax, -1.0, 1.15, "sunlight: cone of half\nangle α (exaggerated)", fontsize=8,
          va="bottom")
    label(ax, z_f - 0.2, 0.75, "edge of the Sun:\ncoma", fontsize=8, va="bottom",
          color="#b40426")
    _finish(ax, (-2.5, z_f + 1.1), (-1.35, 1.6), title)


def etendue_diffuser(ax, title=None):
    """Sketch of a diffuser in a Gaussian beam (notebook 602, étendue, section 5).

    Two cases: the diffuser at the waist, and further on where the beam is
    wider. A diffuser adds the rms spread sigma_d to the direction sines;
    the phase space ellipse (right; dashed: before the diffuser) grows in p
    by the same amount in both cases, but its area, the étendue
    4 pi sqrt(det Sigma), grows with the beam width at the diffuser.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    sx, sp, sd = 0.45, 0.08, 0.08
    z_end, z_ps = 6.0, 8.2
    y_2 = -4.2
    for y0, z_d, name in ((0.0, 0.0, r"Gaussian beam (waist $\sigma_x$, spread $\sigma_p$), "
                                     "diffuser at the waist"),
                          (y_2, 4.6, "diffuser further on, where the beam is wider")):
        zz = np.linspace(-0.6, z_end, 200)
        Sxx = sx**2 + sp**2*zz**2
        S0 = np.array([[sx**2 + sp**2*z_d**2, sp**2*z_d], [sp**2*z_d, sp**2]])
        S1 = S0 + np.diag([0.0, sd**2])
        dz = zz - z_d
        Sxx1 = S1[0, 0] + 2*S1[0, 1]*dz + S1[1, 1]*dz**2
        w = 2*np.sqrt(np.where(zz < z_d, Sxx, Sxx1))
        band(ax, zz, y0 + w, zz, y0 - w, color=ILLUMINATION, alpha=0.25)
        wd = 2*np.sqrt(S0[0, 0])
        ax.add_patch(_patches().Rectangle((z_d - 0.05, y0 - 1.25*wd), 0.1, 2.5*wd,
                                          facecolor="0.85", edgecolor="0.4", lw=0.8,
                                          hatch="....", zorder=4))
        for yy in np.linspace(-wd, wd, 5):
            slope = S0[0, 1]/S0[0, 0]*yy
            for ang in np.linspace(-2*sd, 2*sd, 5):
                ax.plot([z_d, z_d + 0.9], [y0 + yy, y0 + yy + 0.9*(slope + ang)],
                        color="#b40426", lw=0.6, alpha=0.8, zorder=3)
        label(ax, -0.6, y0 + 1.75, name, ha="left", fontsize=9)
        label(ax, z_d, y0 - 1.25*wd - 0.1, "diffuser", va="top", fontsize=8)
        _phase_axes(ax, z_ps, y0, 1.25, 1.25)
        t = np.linspace(0, 2*np.pi, 100)
        for S, filled in ((S0, False), (S1, True)):
            Lc = np.linalg.cholesky(S)
            xp = 2*(Lc @ np.array([np.cos(t), np.sin(t)])).T
            _phase_poly(ax, z_ps, y0, 1.0, 4.0, xp, "#7aa6c8", filled=filled)
    label(ax, z_ps, 1.45, "phase space behind\nthe diffuser", fontsize=8, va="bottom",
          color="0.3")
    label(ax, z_ps, y_2 - 1.45, r"$G = 4\pi\sqrt{\det\Sigma}$ grows by" "\n"
          r"$\sigma_d^2\,\sigma_x^2$ at the diffuser", va="top", fontsize=8, color="0.3")
    _finish(ax, (-0.8, z_ps + 1.6), (y_2 - 2.3, 2.4), title)


def light_pipe_images(ax, title=None):
    """Sketch of a light pipe and its mirror images (notebook 602, étendue, section 6).

    A lens focuses a small spot on the entrance of a glass rod. Inside, the
    rays are reflected at the walls (solid); unfolded (dashed), they run
    straight through mirror copies of the rod and come from virtual images
    of the spot, spaced by the rod width. The exit face is filled evenly,
    but the directions there form a comb, one per virtual source, which a
    lens behind the rod turns into a grid of spots in its pupil.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    h, L, n_rod = 0.4, 8.0, 1.5
    t_in = np.tan(np.arcsin(0.3/n_rod))
    z_l = -1.4
    lens(ax, z_l, 0.75, text="lens", text_y=-0.95, fontsize=8)
    for u in np.linspace(-0.4, 0.4, 7):
        ax.plot([z_l - 0.8, z_l, 0], [-u*z_l, -u*z_l, 0.0], color=ILLUMINATION, lw=0.8,
                zorder=2)
    for m in range(-2, 3):
        y0 = 2*m*h
        if m:
            ax.add_patch(mpatches.Rectangle((0, y0 - h), L, 2*h, facecolor="none",
                                            edgecolor="0.6", ls="--", lw=0.7, zorder=1))
            ax.plot(0, y0, "o", mfc="white", mec="#b40426", ms=5, zorder=5)
    ax.add_patch(mpatches.Rectangle((0, -h), L, 2*h, facecolor=GLASS, edgecolor=EDGE, lw=1,
                                    zorder=1))
    ax.plot(0, 0, "o", color="#b40426", ms=5, zorder=5)
    zz = np.linspace(0, L, 400)
    for u in np.linspace(-t_in, t_in, 7):
        ax.plot(zz, _fold(u*zz, h), color=ILLUMINATION, lw=1.0, zorder=3)
        ax.plot(zz, u*zz, color="0.5", lw=0.6, ls="--", zorder=2)
    label(ax, -0.15, 4*h + 0.25, "virtual images of the spot", fontsize=8, ha="right",
          va="bottom", color="#b40426")
    label(ax, L/2, -5*h - 0.1, "glass rod: reflections at the walls (solid), unfolded "
          "into mirror copies (dashed)", va="top", fontsize=8)
    label(ax, L + 0.15, 0.0, "exit evenly filled;\ndirections: a comb,\none per virtual source",
          ha="left", fontsize=8)
    label(ax, -0.2, -0.95, "spot", fontsize=8, va="top", color="#b40426")
    _finish(ax, (z_l - 1.0, L + 2.4), (-5*h - 0.6, 5*h + 0.6), title)


def _cpc_walls(theta, a_exit, z0=0.0, y0=0.0, truncation=None, n=300):
    z, y, a, L = _cpc_wall(theta, a_exit, n)
    keep = y <= (a if truncation is None else truncation) + 1e-12
    up = np.c_[z0 + z[keep], y0 + y[keep]]
    lo = np.c_[up[:, 0], 2*y0 - up[:, 1]]
    return up, lo, a, L, np.c_[z0 + z, y0 + y]


def cpc_edge_rays(ax, acceptance=20.0, ray_angle=None, n=1.0, truncation=None, title=None):
    """Sketch of a 2D compound parabolic concentrator (notebook 603, nonimaging concentrators).

    Each wall is a parabola (dashed: its continuation to the vertex) whose
    axis is tilted by the acceptance angle theta_a and whose focus lies on
    the opposite exit rim; a = a'/sin(theta_a), L = (a + a')/tan(theta_a).
    A fan of parallel rays (traced, with exact reflections at the walls) at
    the edge angle converges onto the focus; at smaller angles all rays
    reach the absorber at the exit, at larger ones they turn back.

    Parameters
    ----------
    ax : matplotlib Axes
    acceptance : number, optional
        Acceptance half angle in degrees (in air, outside the CPC).
    ray_angle : number, optional
        Angle of the ray fan in degrees, defaults to just inside the
        acceptance angle.
    n : number, optional
        Refractive index of a dielectric (solid) CPC, which refracts the
        rays at its flat entrance, reflects them by TIR and has the absorber
        in optical contact.
    truncation : number, optional
        Entrance half width of a truncated CPC (in units of the exit half
        width); the removed top of the walls is drawn dashed.
    title : str, optional
    """

    mpatches = _patches()
    th_a = np.radians(acceptance)
    th = np.arcsin(np.sin(th_a)/n)
    a1 = 1.0
    up, lo, a, L, full = _cpc_walls(th, a1, truncation=truncation, n=3000)
    z_in, a_in = up[0, 0], up[0, 1]
    if n > 1:
        ax.add_patch(mpatches.Polygon(np.r_[up, lo[::-1]], closed=True, facecolor=GLASS,
                                      edgecolor="none", zorder=0))
        ax.plot([z_in, z_in], [-a_in, a_in], color=EDGE, lw=1, zorder=3)
    if truncation is not None:
        for s in (1, -1):
            ax.plot(full[:, 0], s*full[:, 1], color="0.6", ls="--", lw=1, zorder=1)
        ax.plot([z_in]*2, [-a_in, a_in], color="0.5", ls=":", lw=1)
        label(ax, z_in, a_in + 0.2, "cut", fontsize=8, va="bottom", color="0.4")
    for w in (up, lo):
        ax.plot(w[:, 0], w[:, 1], color=EDGE if n > 1 else "0.2", lw=2.0, zorder=4)
    # continuation of the upper parabola to its vertex, and its axis
    zx, yx, _, _ = _cpc_wall(th, a1, phi=np.linspace(th + np.pi/2, np.pi, 100))
    ax.plot(zx, yx, color="0.55", ls="--", lw=0.9, zorder=1)
    f = a1*(1 + np.sin(th))
    z_vx, y_vx = L + f*np.cos(th), f*np.sin(th) - a1
    ax.plot([L, z_vx + 0.5*np.cos(th)], [-a1, y_vx + 0.5*np.sin(th)], color="0.5", lw=0.8,
            ls="-.", zorder=1)
    label(ax, z_vx + 0.6*np.cos(th), y_vx + 0.6*np.sin(th) + 0.05, "axis of the\nupper "
          "parabola", fontsize=8, ha="left", va="bottom", color="0.4")
    ax.plot([L + 0.04]*2, [-a1, a1], color=ABSORBER, lw=5, solid_capstyle="butt", zorder=5)
    for s, txt in ((-1, "F₁"), (1, "F₂")):
        ax.plot(L, s*a1, "o", color="#2ca02c", ms=5, zorder=6)
        label(ax, L + 0.22, s*(a1 + 0.22), txt, fontsize=9, color="#2ca02c")
    # rays
    ang = 0.999*th_a if ray_angle is None else np.radians(ray_angle)
    ang_in = np.arcsin(np.sin(ang)/n)
    d = np.array([np.cos(ang_in), np.sin(ang_in)])
    z_far = z_in - 2.0
    for y_in in np.linspace(-0.97*a_in, 0.97*a_in, 9):
        V, _ = _mirror_trace([z_in, y_in], d, [up, lo], z_in - 1e-9, L)
        if V[-1, 0] <= z_in + 1e-6:
            e = V[-1] - V[-2]
            e /= np.hypot(*e)
            e = np.array([-np.sqrt(1 - (n*e[1])**2), n*e[1]]) if abs(n*e[1]) < 1 else e
            V = np.r_[V, [V[-1] + 1.8*e]]
        start = [z_far, y_in - (z_in - z_far)*np.tan(ang)]
        ax.plot(np.r_[start[0], V[:, 0]], np.r_[start[1], V[:, 1]], color=ILLUMINATION,
                lw=0.9, zorder=2)
    # dimensions
    arrow(ax, z_in - 0.35, -a_in, z_in - 0.35, a_in, style="<|-|>", color="0.3")
    label(ax, z_in - 0.5, 0.0, "2a" if truncation is None else "2aₜ", ha="right", fontsize=9)
    arrow(ax, L + 0.75, -a1, L + 0.75, a1, style="<|-|>", color="0.3")
    label(ax, L + 0.9, 0.0, "2a′", ha="left", fontsize=9)
    y_dim = -a_in - 0.45
    arrow(ax, z_in, y_dim, L, y_dim, style="<|-|>", color="0.3")
    label(ax, (z_in + L)/2, y_dim - 0.1, "L" if truncation is None else "Lₜ", va="top",
          fontsize=9)
    zr, yr = z_far + 0.3, -0.97*a_in - (z_in - z_far - 0.3)*np.tan(ang)
    aa = np.linspace(0, ang, 20)
    ax.plot(zr + 0.9*np.cos(aa), yr + 0.9*np.sin(aa), color="0.3", lw=0.8)
    ax.plot([zr, zr + 1.1], [yr, yr], color="0.3", lw=0.6)
    label(ax, zr + 1.2, yr + 0.18, "{:.0f}°".format(np.degrees(ang)), ha="left", fontsize=8)
    notes = ["absorber"]
    if n > 1:
        notes = ["absorber in optical contact"]
        label(ax, (z_in + L)/2, 0.15 + a*0.05, "n = {:g}: TIR at the walls".format(n),
              fontsize=8, color=EDGE)
    label(ax, L + 0.12, -a1 - 0.45, notes[0], ha="left", va="top", fontsize=8)
    _finish(ax, (z_far - 0.2, z_vx + 2.4), (y_dim - 0.6, a_in + 0.6), title)


def cpc_skew_ray(ax, acceptance=20.0, title=None):
    """Sketch of a skew ray in a 3D CPC, seen along the axis (notebook 603, nonimaging concentrators,
    section 3).

    The entrance (radius a) and exit (radius a') circles; a meridional ray
    runs through the axis. A skew ray entering at the radius rho with its
    azimuth at the angle psi to the radius vector carries the skew invariant
    h = rho sin(theta) sin(psi); its track (straight between the wall
    reflections, which conserve h) keeps the distance h/sin(theta) >= h from
    the axis. When h > a', the ray can never get inside the exit circle and
    turns back.

    Parameters
    ----------
    ax : matplotlib Axes
    acceptance : number, optional
        Acceptance half angle in degrees, sets a'/a.
    title : str, optional
    """

    mpatches = _patches()
    a = 1.0
    a1 = a*np.sin(np.radians(acceptance))
    ax.add_patch(mpatches.Circle((0, 0), a, facecolor="#f2f6f9", edgecolor="0.2", lw=1.5,
                                 zorder=0))
    ax.add_patch(mpatches.Circle((0, 0), a1, facecolor="0.8", edgecolor=ABSORBER, lw=1.5,
                                 zorder=1))
    hmin = 0.375*a
    ax.add_patch(mpatches.Circle((0, 0), hmin, facecolor="none", edgecolor="#b40426",
                                 ls="--", lw=0.9, zorder=2))
    # meridional ray
    p1 = 0.8*a*np.array([np.cos(np.radians(200)), np.sin(np.radians(200))])
    ax.plot([p1[0], 0.5*a1*np.cos(np.radians(20))], [p1[1], 0.5*a1*np.sin(np.radians(20))],
            color=IMAGING, lw=1.3, zorder=3)
    label(ax, p1[0] - 0.02, p1[1] - 0.07, "meridional ray, h = 0", fontsize=8, va="top",
          color=IMAGING)
    # skew ray
    rho, phi0 = 0.8*a, np.radians(70)
    d_k = np.array([0.5, 0.46, 0.43, 0.41, 0.40, 0.40, 0.41])*a
    r_k = np.array([0.85, 0.72, 0.6, 0.5, 0.45, 0.47, 0.56, 0.7])*a
    ur = np.array([np.cos(phi0), np.sin(phi0)])
    uphi = np.array([-np.sin(phi0), np.cos(phi0)])
    sin_psi = d_k[0]/rho
    psi = np.pi - np.arcsin(sin_psi)
    e = np.cos(psi)*ur + np.sin(psi)*uphi
    P = rho*ur
    b = P @ e
    t = -b + np.sqrt(b**2 - (rho**2 - r_k[0]**2))
    Q = P + t*e
    pts = [P, Q]
    ang = np.arctan2(Q[1], Q[0])
    for k in range(1, len(d_k)):
        ang = ang + np.arccos(d_k[k]/r_k[k - 1]) + np.arccos(d_k[k]/r_k[k])
        pts.append(r_k[k]*np.array([np.cos(ang), np.sin(ang)]))
    pts = np.array(pts)
    ax.plot(pts[:, 0], pts[:, 1], color=ILLUMINATION, lw=1.4, zorder=4)
    arrow(ax, *pts[-2], *(pts[-2] + 0.9*(pts[-1] - pts[-2])), color=ILLUMINATION, lw=1.4)
    ax.plot(pts[1:, 0], pts[1:, 1], "o", color=ILLUMINATION, ms=3, zorder=5)
    ax.plot(*P, "o", color="0.2", ms=4, zorder=5)
    ax.plot([0, P[0]], [0, P[1]], color="0.4", lw=0.8, ls="-.")
    label(ax, 0.5*P[0] - 0.08, 0.5*P[1], "ρ", fontsize=9, ha="right")
    aa = np.linspace(phi0, phi0 + psi, 30)
    rr = 0.12*a
    ax.plot(P[0] + rr*np.cos(aa), P[1] + rr*np.sin(aa), color="0.3", lw=0.8)
    label(ax, P[0] + 0.17*a*np.cos(phi0 + psi/2), P[1] + 0.17*a*np.sin(phi0 + psi/2), "ψ",
          fontsize=9)
    label(ax, 0, -a - 0.06, "entrance, radius a", va="top", fontsize=8)
    label(ax, 0, -a1 + 0.05, "exit, a′", va="bottom", fontsize=8)
    label(ax, 1.08*a, 0.55*a, "skew ray: h = ρ sinθ sinψ\nis conserved; its track\n"
          "keeps h/sinθ ≥ h from\nthe axis", ha="left", fontsize=8, color="#9a6b00")
    label(ax, 1.08*a, -0.45*a, "dashed: radius h.\nh > a′: the ray never\n"
          "reaches the exit and\nturns back", ha="left", fontsize=8, color="#b40426")
    _finish(ax, (-1.15*a, 2.0*a), (-1.2*a, 1.12*a), title)


def cpc_secondary(ax, title=None):
    """Sketch of a CPC secondary behind a lens (notebook 603, nonimaging concentrators, section 6).

    Sunlight (the edge of the Sun exaggerated) through the hyperbolic lens of
    notebook 602 (étendue) at f/0.5; a CPC in the focal plane with the rim angle of the
    lens as its acceptance angle collects the coma-blurred image of the Sun
    and concentrates it on a smaller absorber at its exit (magnified in the
    inset).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    a, f, n = 1.6, 1.6, 1.5
    alpha = np.radians(1.2)
    z_v = _draw_hyperbolic_lens(ax, a, f, n, text="primary: hyperbolic lens, f/0.5")
    z_f = z_v + f
    _, e = _lens_ray(0.999*a, 0.0, a, f, n)
    beta = np.arcsin(abs(e[1]))
    a_c = 3.8*f*alpha
    a_x = a_c*np.sin(beta)
    up, lo, _, L, _ = _cpc_walls(beta, a_x, n=200)
    shift = z_f - up[0, 0]
    up[:, 0] += shift
    lo[:, 0] += shift
    z_x = z_f + L

    def draw(axx, lw):
        for ang, col in ((0.0, ILLUMINATION), (alpha, "#b40426")):
            for y0 in np.linspace(-0.97*a, 0.97*a, 7):
                V, e = _lens_ray(y0, -ang, a, f, n, z_start=-2.0)
                q = V[-1] + (z_f - V[-1, 0])/e[0]*e
                if abs(q[1]) > a_c:      # spills past the entrance of the CPC
                    VV = np.r_[V, [q]]
                else:
                    W, _ = _mirror_trace(q, e, [up, lo], z_f, z_x)
                    VV = np.r_[V, W]
                axx.plot(VV[:, 0], VV[:, 1], color=col, lw=lw, zorder=2)
        for w in (up, lo):
            axx.plot(w[:, 0], w[:, 1], color="0.2", lw=2*lw + 0.4, zorder=4)
        axx.plot([z_x + 0.004]*2, [-a_x, a_x], color=ABSORBER, lw=4, solid_capstyle="butt",
                 zorder=5)

    draw(ax, 0.7)
    _sun(ax, -2.6, 0.0, r=0.25)
    label(ax, -1.3, a + 0.15, "sunlight", fontsize=8, va="bottom")
    label(ax, z_f + 0.1, -0.3, "CPC secondary in the\nfocal plane, acceptance\nangle = rim "
          "angle\nof the lens ({:.0f}°)".format(np.degrees(beta)), fontsize=8, va="top",
          ha="left")
    ins = ax.inset_axes([0.64, 0.5, 0.35, 0.48])
    draw(ins, 0.8)
    ins.set_xlim(z_f - 0.8*L, z_x + 0.6*L)
    ins.set_ylim(-1.6*a_c, 1.6*a_c)
    ins.set_aspect("equal")
    ins.set_xticks([])
    ins.set_yticks([])
    for s in ins.spines.values():
        s.set_color("0.6")
    ins.text(z_x + 0.05*L, -a_x, "absorber", fontsize=7, va="top", ha="left")
    ins.text(z_f, 1.15*a_c, "spill", fontsize=7, ha="center", color="#b40426")
    ax.indicate_inset_zoom(ins, edgecolor="0.6")
    _finish(ax, (-3.0, z_f + 3.6), (-a - 0.6, a + 0.9), title)


def koehler_critical(ax, mode="koehler", title=None):
    """Sketch of a microscope illuminator with Köhler or critical
    illumination (notebook 604, Köhler and critical illumination).

    Lamp filament, collector, field diaphragm, aperture diaphragm (in the
    front focal plane of the condenser), condenser and specimen. Rays from
    two points of the filament (paraxial, clipped by the diaphragms).
    mode="koehler": the lamp sits close to the collector, which images the
    filament into the aperture diaphragm; every point of the specimen
    receives light from the whole filament and the field is even.
    mode="critical": the lamp sits further back and the filament is imaged
    into the field diaphragm and so onto the specimen, whose irradiance
    shows the filament. The curve right of the specimen sketches the
    irradiance across the field.

    Parameters
    ----------
    ax : matplotlib Axes
    mode : {"koehler", "critical"}, optional
    title : str, optional
    """

    f_col, f_cond = 1.0, 1.0
    z_col, z_fd = 0.0, 2.3
    z_ad = z_col + 1/(1/f_col - 1/1.17)        # image of the filament for the Köhler lamp position
    z_cond = z_ad + f_cond
    z_spec = z_cond + 1/(1/f_cond - 1/(z_cond - z_fd))
    s_lamp = 1.17 if mode == "koehler" else 1/(1/f_col - 1/(z_fd - z_col))
    z_lamp = z_col - s_lamp
    r_fd, r_ad, h = 0.5, 0.55, 0.95
    lenses = [(z_col, f_col), (z_cond, f_cond)]
    z_end = z_spec + 0.35

    ax.add_patch(_patches().Rectangle((z_lamp - 0.06, -0.3), 0.12, 0.6, facecolor="none",
                                      edgecolor="0.5", lw=0.8, zorder=3))
    for y_r in np.linspace(-0.2, 0.2, 5):
        ax.plot([z_lamp - 0.04, z_lamp + 0.04], [y_r, y_r], color=ILLUMINATION, lw=2.2, zorder=4)
    label(ax, z_lamp, -0.4, "filament", va="top", fontsize=8)
    lens(ax, z_col, h, text="collector", fontsize=8)
    stop(ax, z_fd, h, openings=((0, r_fd),), width=0.05, text="field\ndiaphragm", fontsize=8)
    stop(ax, z_ad, h, openings=((0, r_ad),), width=0.05, text="aperture\ndiaphragm", fontsize=8)
    lens(ax, z_cond, h, text="condenser", fontsize=8)
    ax.plot([z_spec]*2, [-0.6, 0.6], color="#8fbf8f", lw=4, solid_capstyle="butt", zorder=3)
    label(ax, z_spec, -0.7, "specimen", va="top", fontsize=8)

    # rays from two points of the filament that pass both diaphragms and both lenses
    for y_s, col in ((0.07, SOURCE_COLORS[2]), (-0.07, SOURCE_COLORS[0])):
        passing = []
        for hc in np.linspace(-h, h, 801):
            zz, yy = paraxial_ray(lenses, z_lamp, y_s, (hc - y_s)/(z_col - z_lamp), z_end)
            if all(abs(np.interp(z_p, zz, yy)) <= r for z_p, r in
                   ((z_fd, r_fd), (z_ad, r_ad), (z_col, h), (z_cond, h))):
                passing.append((zz, yy))
        for k in np.linspace(0, len(passing) - 1, 7).round().astype(int):
            ax.plot(*passing[k], color=col, lw=0.8, alpha=0.85, zorder=2)

    # irradiance across the field, sketched next to the specimen
    m_field = 0.55                             # drawn magnified
    yy = np.linspace(-m_field, m_field, 200)
    if mode == "koehler":
        E = np.ones_like(yy)
        text = "filament imaged into the aperture diaphragm:\nevery specimen point sees the " \
               "whole filament, an even field"
    else:
        E = 0.45 + 0.55*np.cos(2*np.pi*yy/(4/3*m_field))**2
        text = "filament imaged into the field diaphragm\nand onto the specimen: its " \
               "structure shows"
    z_E = z_spec + 0.7
    ax.plot([z_E, z_E], [-m_field, m_field], color="0.6", lw=0.6)
    ax.plot(z_E + 0.45*E, yy, color="#b40426", lw=1.4)
    label(ax, z_E + 0.25, m_field + 0.08, "irradiance\nin the field", fontsize=8, va="bottom",
          color="#b40426")
    z_img = z_fd if mode == "critical" else z_ad
    label(ax, z_img, h + 0.12, "filament\nimage", fontsize=8, va="bottom", color="#9a6b00")
    label(ax, (z_lamp + z_E)/2, -1.55, text, fontsize=9, va="top")
    _finish(ax, (z_col - 1.95, z_E + 0.8), (-2.05, h + 0.6), title)


def _lens_at(ax, z, y, h, thickness=None, zorder=3):
    patch = lens(ax, z, h, thickness=thickness, zorder=zorder)
    patch.set_xy(patch.get_xy() + [0, y])
    return patch


def fly_eye_homogenizer(ax, imaging=True, tilt=0.0, title=None):
    """Sketch of a fly's eye (lenslet array) homogenizer (notebook 605, homogenizers).

    A beam with a bell-shaped profile meets an array of lenslets of pitch p
    and focal length f; with imaging=True a second array sits in the focal
    plane of the first, and a condenser of focal length F follows. Each
    channel sends its part of the beam over the whole field in the focal
    plane of the condenser, where the parts overlap into a flat top of
    width p F/f. In the imaging homogenizer the second array images the
    apertures of the first onto the field, which then stays in place when
    the input beam tilts (as long as the foci stay inside their lenslets);
    with one array the field moves by F times the tilt.

    Parameters
    ----------
    ax : matplotlib Axes
    imaging : bool, optional
        Two arrays (imaging) or one (non-imaging).
    tilt : number, optional
        Tilt of the input beam in radians (sketch scale, try 0.1).
    title : str, optional
    """

    p, n_l, f = 0.5, 5, 1.0
    z1, z2 = 0.0, f
    z_c = (z2 if imaging else z1) + 0.6
    F = 3.2
    z_fp = z_c + F
    half = n_l*p/2
    centers = (np.arange(n_l) - (n_l - 1)/2)*p
    # input profile
    yy = np.linspace(-half, half, 100)
    ax.plot(-1.6 - 0.5*np.exp(-yy**2/(2*0.5**2)), yy, color=ILLUMINATION, lw=1.4)
    label(ax, -1.85, half + 0.15, "input beam\nprofile", fontsize=8, va="bottom")
    for c in centers:
        _lens_at(ax, z1, c, p/2*0.96, thickness=0.12)
        if imaging:
            _lens_at(ax, z2, c, p/2*0.96, thickness=0.12)
    lens(ax, z_c, half + 0.5, thickness=0.25)
    ax.plot([z_fp, z_fp], [-half - 0.5, half + 0.5], color="0.55", ls=":", lw=1)
    cols = {0: SOURCE_COLORS[2], n_l//2: SOURCE_COLORS[1], n_l - 1: SOURCE_COLORS[0]}
    t0 = np.tan(tilt)
    W = p*F/(2*f)
    for k, col in cols.items():
        c = centers[k]
        for y in c + np.array([-0.45, 0.0, 0.45])*p:
            zs, ys = [-1.2, z1], [y - 1.2*t0, y]
            t = t0 - (y - c)/f
            if imaging:
                y2 = y + f*t
                zs.append(z2)
                ys.append(y2)
                t = t - (y2 - c)/f
                y_c = y2 + t*(z_c - z2)
            else:
                y_c = y + t*(z_c - z1)
            zs.append(z_c)
            ys.append(y_c)
            t = t - y_c/F
            zs.append(z_fp)
            ys.append(y_c + t*F)
            ax.plot(zs, ys, color=col, lw=0.9, alpha=0.9, zorder=2)
    # field profile
    shift = 0.0 if imaging else F*t0
    yy = np.linspace(-W - 0.3, W + 0.3, 200)
    E = (np.abs(yy - shift) <= W).astype(float)
    ax.plot(z_fp + 0.25 + 0.5*E, yy, color="#b40426", lw=1.4)
    label(ax, z_fp + 0.5, W + 0.45, "field: flat top,\nwidth p F/f", fontsize=8, va="bottom",
          color="#b40426")
    label(ax, z1 if not imaging else (z1 + z2)/2, -half - 0.12,
          "two lenslet arrays,\nf apart" if imaging else "one lenslet\narray", va="top",
          fontsize=8)
    label(ax, z_c, -half - 0.62, "condenser F", va="top", fontsize=8)
    label(ax, z_fp, -half - 0.62, "field plane", va="top", fontsize=8, color="0.4")
    if tilt:
        label(ax, -0.6, half + 0.15, "tilted input", fontsize=8, va="bottom", color="0.3")
    _finish(ax, (-2.3, z_fp + 1.6), (-half - 1.1, half + 0.9), title)


SCREEN = "0.82"


def _speckle_image(n=48, NA_ratio=0.0, M=1, polarizations=1, seed=0, grain=6.0):
    # a small speckle pattern for the sketches: M diffuser positions with an
    # illumination of NA_ratio times the observer NA, and one or two
    # independent polarizations
    from .. import speckle
    rng = np.random.default_rng(seed)
    lam, dx = 1.0, 1.0
    NA = lam/grain
    I = 0.0
    for _ in range(polarizations):
        r = np.exp(2j*np.pi*rng.random((n, n)))
        for _ in range(M):
            u = speckle.diffuser_field(n, dx, NA_ratio*NA, lam, rng)
            I = I + np.abs(speckle.coherent_image(r*u, dx, NA, lam))**2
    return I


def _gray_image(ax, z, y, size, image, vmax=None, text=None, fontsize=8):
    I = image/(np.mean(image)*2.5 if vmax is None else vmax)
    ax.imshow(np.clip(I, 0, 1), extent=[z - size/2, z + size/2, y - size/2, y + size/2],
              origin="lower", cmap="gray", vmin=0, vmax=1, zorder=6, interpolation="bilinear")
    ax.add_patch(_patches().Rectangle((z - size/2, y - size/2), size, size, facecolor="none",
                                      edgecolor="0.4", lw=0.8, zorder=7))
    if text:
        label(ax, z, y - size/2 - 0.08, text, va="top", fontsize=fontsize)


def _rough_profile(z0, y_lo, y_hi, amplitude, n=60, seed=1):
    rng = np.random.default_rng(seed)
    y = np.linspace(y_lo, y_hi, n)
    return z0 + amplitude*(rng.random(n) - 0.5), y


def _rough_screen(ax, z, h, amplitude=0.07, depth=0.25, seed=1, text=None, fontsize=8):
    # a rough surface at z with its body of the given depth behind it (to the
    # left for depth > 0, to the right for depth < 0)
    zr, yr = _rough_profile(z, -h, h, amplitude, seed=seed)
    mpatches = _patches()
    pts = np.r_[np.c_[zr, yr], [[z - depth, h], [z - depth, -h]]]
    ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=SCREEN, edgecolor="0.35", lw=0.8,
                                  zorder=4))
    if text:
        label(ax, z - depth/2, -h - 0.1, text, va="top", fontsize=fontsize)
    return zr, yr


def speckle_formation(ax, title=None):
    """Sketch of how speckle forms (notebook 606, speckle reduction).

    Laser light falls on a rough surface; every point reflects it with a
    random phase 4 pi h/lambda. A lens of numerical aperture NA images the
    surface: each image point collects the light of one resolution cell,
    about lambda/NA across, and the random phasors add to a random sum, the
    grains of the speckle pattern in the image.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    h_s, z_l = 1.5, 3.2    # lens at 2f from the surface: image at 2f behind it
    z_i = 2*z_l
    _rough_screen(ax, 0.0, h_s, amplitude=0.12, depth=0.35, text="rough surface,\nheights h")
    # illumination from the laser at the upper right
    laser(ax, 1.5, 1.9, length=0.9, height=0.28, rotate=-140, text="laser", fontsize=8)
    band(ax, [1.5 - 0.1, 0.06], [1.9 + 0.08, 1.0], [1.5 + 0.08, 0.06], [1.9 - 0.1, -0.95],
         color=LASER, alpha=0.15, edges=False)
    # random phasors on the surface
    rng = np.random.default_rng(3)
    for y0 in np.linspace(-0.8, 0.8, 6):
        r = 0.16 + 0.12*rng.random()
        t = np.linspace(-0.45*np.pi, 0.45*np.pi, 30)
        ax.plot(0.06 + r*np.cos(t), y0 + r*np.sin(t), color=LASER, lw=0.8, zorder=5)
    # one resolution cell imaged onto one image point
    y0, cell = 0.45, 0.22
    lens(ax, z_l, 1.2)
    for ys in (y0 - cell/2, y0, y0 + cell/2):
        for yl in (-1.1, 0.0, 1.1):
            ax.plot([0.06, z_l, z_i], [ys, yl, -y0],
                    color=IMAGING, lw=0.6, alpha=0.7, zorder=2)
    ax.plot([0.25, 0.25], [y0 - cell/2, y0 + cell/2], color="0.15", lw=2.0, zorder=6)
    label(ax, 0.32, y0 + cell/2 + 0.12, "one resolution\ncell, about λ/NA", ha="left",
          va="bottom", fontsize=8)
    # numerical aperture of the imaging lens
    ax.plot([0.06, z_l], [0.0, 1.2], color="0.4", ls="--", lw=0.8)
    ax.plot([0.06, z_l], [0.0, 0.0], color="0.4", ls=":", lw=0.8)
    label(ax, 2.0, 0.42, "NA", fontsize=9, color="0.3")
    label(ax, z_l, -1.35, "imaging lens", va="top", fontsize=8)
    # the speckle image
    _gray_image(ax, z_i + 0.75, 0.0, 1.5, _speckle_image(seed=5), text="image: speckle,\ngrain ≈ λ/NA")
    ax.plot([z_i, z_i], [-1.2, 1.2], color="0.55", ls=":", lw=1)
    label(ax, z_i - 0.05, 1.32, "image\nplane", fontsize=8, color="0.4", va="bottom")
    label(ax, 3.6, -2.35, "the phasors exp(4πih/λ) of one cell add to a random sum",
          fontsize=8, color="0.3")
    _finish(ax, (-0.8, z_i + 1.7), (-2.6, 2.8), title)


def speckle_diversity(ax, method="angle", title=None):
    """Sketches of the three ways to make uncorrelated speckle patterns
    (notebook 606, speckle reduction).

    - "polarization": a depolarizing screen scatters polarized light into
      two orthogonal polarizations with independent speckle; a detector
      without polarizer adds them (C = 1/sqrt(2)).
    - "wavelength": the phase 4 pi h/lambda of a rough surface changes with
      the wavelength by 2 dk h; when 2 dk sigma_h ~ 1 the speckle changes.
    - "angle": a moving diffuser in front of a condenser illuminates the
      screen from a cone of numerical aperture NA_ill, an observer of
      numerical aperture NA_obs looks at it; every diffuser position gives
      another speckle pattern, and many positions average about
      (NA_ill/NA_obs)**2 of them.

    Parameters
    ----------
    ax : matplotlib Axes
    method : {"polarization", "wavelength", "angle"}, optional
    title : str, optional
    """

    mpatches = _patches()
    if method == "polarization":
        laser(ax, 0.0, 0.0, length=1.0, height=0.3, text="laser", fontsize=8)
        ax.plot([0.0, 1.9], [0.0, 0.0], color=LASER, lw=2, zorder=2)
        ax.annotate("", xy=(0.95, 0.38), xytext=(0.95, -0.38),
                    arrowprops=dict(arrowstyle="<->", color="#8c6d1f", lw=1.2))
        label(ax, 0.95, 0.5, "polarized", fontsize=8, va="bottom")
        _rough_screen(ax, 2.2, 0.9, depth=0.3, text="depolarizing\nscreen")
        for a in np.linspace(-0.5, 0.5, 5):
            ax.plot([2.25, 3.4], [0.0, 1.15*a*2], color=LASER, lw=0.7, alpha=0.7, zorder=2)
        # two polarizations: in-plane arrow and dot
        ax.annotate("", xy=(3.15, 0.95), xytext=(3.15, 0.55),
                    arrowprops=dict(arrowstyle="<->", color="#8c6d1f", lw=1.0))
        ax.plot([3.35], [0.75], "o", color="#8c6d1f", ms=4)
        label(ax, 3.25, 1.05, "both\npolarizations", fontsize=8, va="bottom")
        I1 = _speckle_image(seed=11)
        I2 = _speckle_image(seed=12)
        vmax = 2.5*np.mean(I1)
        _gray_image(ax, 4.4, 0.0, 1.1, I1, vmax=vmax, text="∥ polarization")
        label(ax, 5.15, 0.0, "+", fontsize=14)
        _gray_image(ax, 5.9, 0.0, 1.1, I2, vmax=vmax, text="⊥ polarization")
        label(ax, 6.65, 0.0, "=", fontsize=14)
        _gray_image(ax, 7.4, 0.0, 1.1, I1 + I2, vmax=2*vmax, text="detector,\nC = 1/√2")
        _finish(ax, (-1.2, 8.1), (-1.25, 1.55), title)
    elif method == "wavelength":
        zr = np.linspace(0.0, 4.0, 200)
        rng = np.random.default_rng(4)
        w = np.exp(-np.linspace(-3, 3, 31)**2)
        hr = np.convolve(rng.standard_normal(230), w, "valid")[:200]
        hr = 0.3*hr/hr.std()
        ax.add_patch(mpatches.Polygon(np.r_[np.c_[zr, hr], [[4.0, -0.9], [0.0, -0.9]]],
                                      closed=True, facecolor=SCREEN, edgecolor="none", zorder=3))
        ax.plot(zr, hr, color="0.35", lw=0.8, zorder=3.5)
        ax.plot([0.0, 4.0], [0.0, 0.0], color="0.45", ls=":", lw=0.8, zorder=4)
        i_hi = np.argmax(hr[40:160]) + 40
        i_lo = np.argmin(hr[40:160]) + 40
        for i in (i_hi, i_lo):
            for col, dz in (("#1a9850", -0.06), ("#a6d96a", 0.06)):
                ax.annotate("", xy=(zr[i] + dz, hr[i]), xytext=(zr[i] + dz, 1.6),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2))
        label(ax, zr[i_hi] - 0.2, 1.25, r"$\lambda_1$", ha="right", fontsize=9, color="#1a9850")
        label(ax, zr[i_hi] + 0.2, 1.25, r"$\lambda_2$", ha="left", fontsize=9, color="#7fbf3f")
        z_m = zr[i_lo] + 0.3
        ax.plot([zr[i_lo], z_m + 0.08], [hr[i_lo], hr[i_lo]], color="0.25", lw=0.6, zorder=5)
        ax.annotate("", xy=(z_m, hr[i_lo]), xytext=(z_m, 0.0),
                    arrowprops=dict(arrowstyle="<->", color="0.25", lw=0.8, shrinkA=0, shrinkB=0),
                    zorder=6)
        label(ax, z_m + 0.1, hr[i_lo]/2 + 0.12, "h", ha="left", fontsize=9, zorder=6)
        label(ax, 2.0, 1.95, "phase 4πh/λ: two wavelengths differ by 2Δk·h",
              fontsize=8, color="0.25")
        label(ax, 2.0, -1.05, r"rough surface, rms height $\sigma_h$", va="top", fontsize=8)
        # two speckle images from the same surface at two wavelengths, partly correlated
        n, grain = 48, 6.0
        from .. import speckle
        r = speckle.rough_surface(n, 1.0, 1.0, 0.0, rng=7)
        NA = 1/grain
        Ia = np.abs(speckle.coherent_image(np.exp(1j*r*6.0), 1.0, NA, 1.0))**2
        Ib = np.abs(speckle.coherent_image(np.exp(1j*r*6.6), 1.0, NA, 1.0))**2
        vmax = 2.5*np.mean(Ia)
        _gray_image(ax, 5.2, 0.4, 1.1, Ia, vmax=vmax, text=r"$\lambda_1$")
        _gray_image(ax, 6.5, 0.4, 1.1, Ib, vmax=vmax, text=r"$\lambda_2$")
        label(ax, 5.85, 1.25, "partly changed\nspeckle", fontsize=8, va="bottom")
        _finish(ax, (-0.3, 7.2), (-1.45, 2.2), title)
    elif method == "angle":
        laser(ax, 0.0, 0.0, length=1.0, height=0.3, text="laser", fontsize=8)
        ax.plot([0.0, 0.8], [0.0, 0.0], color=LASER, lw=2, zorder=2)
        # rotating diffuser (edge-on disk) with a rotation arrow
        ax.add_patch(mpatches.Rectangle((0.8, -0.9), 0.08, 1.8, facecolor="0.85",
                                        edgecolor="0.4", lw=0.8, hatch="....", zorder=4))
        ax.add_patch(mpatches.FancyArrowPatch((0.65, 0.95), (1.05, 0.95),
                                              connectionstyle="arc3,rad=-0.6",
                                              arrowstyle="-|>", mutation_scale=8,
                                              color="0.3", lw=0.9))
        label(ax, 0.84, -1.0, "moving\ndiffuser", va="top", fontsize=8)
        z_c, z_s = 1.9, 3.4
        lens(ax, z_c, 0.8)
        label(ax, z_c, -1.0, "condenser", va="top", fontsize=8)
        for a in np.linspace(-0.3, 0.3, 5):
            ax.plot([0.88, z_c], [0.0, a*2.5], color=LASER, lw=0.6, alpha=0.6, zorder=2)
        band(ax, [z_c, z_s], [0.75, 0.05], [z_c, z_s], [-0.75, -0.05], color=LASER,
             alpha=0.18, edges=True)
        _rough_screen(ax, z_s + 0.1, 1.0, depth=0.1, text="rough\nscreen")
        label(ax, (z_c + z_s)/2 - 0.1, 0.65, r"NA$_\mathrm{ill}$", fontsize=9, color=LASER)
        z_o = 6.0
        band(ax, [z_s + 0.15, z_o], [0.0, 0.32], [z_s + 0.15, z_o], [0.0, -0.32],
             color=IMAGING, alpha=0.2, edges=True)
        lens(ax, z_o, 0.4)
        label(ax, (z_s + z_o)/2 + 0.2, 0.42, r"NA$_\mathrm{obs}$", fontsize=9, color=IMAGING)
        label(ax, z_o, -0.55, "observer\n(eye, camera)", va="top", fontsize=8)
        imgs = ((1, "1 position"), (4, "4 positions"), (40, "40 positions"))
        for k, (M, txt) in enumerate(imgs):
            I = _speckle_image(NA_ratio=3.0, M=M, seed=21)
            I = I/np.mean(I)
            _gray_image(ax, 7.3 + 1.25*k, 0.0, 1.05, I, vmax=2.5, text=txt)
        _finish(ax, (-1.2, 7.3 + 2*1.25 + 0.7), (-1.45, 1.4), title)
    else:
        raise ValueError("method must be 'polarization', 'wavelength' or 'angle'")


def laser_projector(ax, title=None):
    """Sketch of a laser projector, its screen and a viewer (notebook 606, speckle reduction).

    The projection lens of aperture D illuminates a point of the screen at
    the distance z from the cone NA_ill = D/(2z) (when a moving diffuser
    fills its pupil); the eye pupil d sees it within NA_obs = d/(2z). Their
    ratio sets how far angle diversity can lower the speckle contrast.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    z_s = 8.0
    _rough_screen(ax, z_s, 2.0, amplitude=0.06, depth=-0.2)
    label(ax, z_s + 0.1, -2.15, "screen (rough,\ndepolarizing)", va="top", fontsize=8)
    # projector
    y_p, D = -0.9, 0.6
    ax.add_patch(mpatches.Rectangle((-1.3, y_p - 0.45), 1.15, 0.9, facecolor="0.3",
                                    edgecolor="none", zorder=4))
    label(ax, -0.72, y_p, "laser\nprojector", color="white", fontsize=8, zorder=5)
    _lens_at(ax, -0.05, y_p, D/2, thickness=0.14)
    y_t = 0.5
    band(ax, [-0.05, z_s], [y_p + D/2, y_t], [-0.05, z_s], [y_p - D/2, y_t],
         color=LASER, alpha=0.2)
    label(ax, 3.4, -1.2, r"NA$_\mathrm{ill}$ = D/(2z)", fontsize=9, color=LASER)
    label(ax, -0.05, y_p - D/2 - 0.12, "D", va="top", fontsize=9)
    # eye
    y_e, d = 1.4, 0.16
    ax.add_patch(mpatches.Circle((-0.35, y_e), 0.3, facecolor="white", edgecolor="0.3", lw=1.0,
                                 zorder=4))
    ax.add_patch(mpatches.Circle((-0.1, y_e), 0.07, facecolor="0.15", edgecolor="none",
                                 zorder=5))
    band(ax, [z_s, -0.06], [y_t, y_e + d/2], [z_s, -0.06], [y_t, y_e - d/2],
         color=IMAGING, alpha=0.25)
    label(ax, 3.4, 1.35, r"NA$_\mathrm{obs}$ = d/(2z)", fontsize=9, color=IMAGING)
    label(ax, -0.35, y_e + 0.42, "eye, pupil d", va="bottom", fontsize=8)
    arrow(ax, 0.0, -2.0, z_s - 0.2, -2.0, style="<->", text="z", text_pos=(4.0, -2.15),
          fontsize=9, va="top")
    _finish(ax, (-1.5, z_s + 0.6), (-2.6, 2.3), title)


LED_COLOR = "#e0a000"


def _lobe(ax, z, y, m, scale, direction=-90.0, color=LED_COLOR, alpha=0.25, zorder=2):
    # polar intensity lobe cos(theta)**m about the given direction (degrees)
    t = np.linspace(-np.pi/2, np.pi/2, 181)
    r = scale*np.cos(t)**m
    a = np.deg2rad(direction) + t
    pts = np.c_[z + r*np.cos(a), y + r*np.sin(a)]
    ax.add_patch(_patches().Polygon(pts, closed=True, facecolor=color, edgecolor=color, lw=0.8,
                                    alpha=alpha, zorder=zorder))


def led_above_plane(ax, n_leds=1, spacing=1.6, m=1.0, title=None):
    """Sketch of LEDs above a plane and the irradiance they make (notebook
    607, LED optics).

    One LED at the height h with the intensity pattern I_0 cos(theta)**m
    lights a point of the plane at the distance r = h/cos(theta) under the
    angle theta: E = I(theta) cos(theta)/r**2 = I_0 cos(theta)**(m + 3)/h**2.
    With several LEDs (n_leds > 1, spacing in units of h) the patterns add;
    below the plane, the irradiance of each LED (dashed) and the sum.

    Parameters
    ----------
    ax : matplotlib Axes
    n_leds : int, optional
    spacing : number, optional
        Distance between neighbouring LEDs over their height.
    m : number, optional
        Exponent of the intensity pattern.
    title : str, optional
    """

    h = 2.0
    xs = (np.arange(n_leds) - (n_leds - 1)/2)*spacing*h
    half = max(3.2, xs.max() + 2.6) if n_leds > 1 else 3.2
    ax.plot([-half, half], [0, 0], color="0.3", lw=1.5, zorder=3)
    ax.add_patch(_patches().Rectangle((-half, -0.12), 2*half, 0.12, facecolor="0.88",
                                      edgecolor="none", zorder=2))
    xx = np.linspace(-half, half, 400)
    E_tot = 0
    Es = []
    for x0 in xs:
        _lobe(ax, x0, h, m, 1.0)
        ax.add_patch(_patches().Rectangle((x0 - 0.14, h), 0.28, 0.12, facecolor="0.25",
                                          edgecolor="none", zorder=6))
        E = (h/np.sqrt((xx - x0)**2 + h**2))**(m + 3)
        Es.append(E)
        E_tot = E_tot + E
    scale = 1.2/np.max(E_tot)
    y0 = -0.35
    for E in Es if n_leds > 1 else ():
        ax.plot(xx, y0 - scale*E, color="#b40426", lw=0.8, ls="--", zorder=4)
    ax.plot(xx, y0 - scale*E_tot, color="#b40426", lw=1.6, zorder=4)
    label(ax, half - 0.05, y0 - 0.15, "irradiance E(x)", ha="right", va="top", fontsize=8,
          color="#b40426")
    if n_leds == 1:
        x_p = 2.2
        ax.plot([0, x_p], [h, 0], color="0.2", lw=1.0, zorder=5)
        ax.plot([0, 0], [h, 0], color="0.4", ls=":", lw=0.9, zorder=5)
        ax.plot([x_p, x_p], [0, 0.9], color="0.4", ls=":", lw=0.9, zorder=5)
        t = np.linspace(-np.pi/2, -np.pi/2 + np.arctan2(x_p, h), 30)
        ax.plot(0.6*np.cos(t), h + 0.6*np.sin(t), color="0.2", lw=0.8)
        label(ax, 0.22, h - 0.8, "θ", fontsize=10)
        t2 = np.linspace(np.pi/2, np.pi/2 + np.arctan2(x_p, h), 30)
        ax.plot(x_p + 0.5*np.cos(t2), 0.5*np.sin(t2), color="0.2", lw=0.8)
        label(ax, x_p - 0.2, 0.62, "θ", fontsize=10)
        label(ax, 1.25, 1.2, "r = h/cos θ", fontsize=9, ha="left")
        label(ax, -0.1, 1.0, "h", fontsize=10, ha="right")
        label(ax, 0.0, h + 0.3, r"LED, $I(\theta) = I_0\cos^m\theta$", fontsize=9, va="bottom")
        label(ax, -half + 0.05, -2.0, r"$E = I(\theta)\cos\theta/r^2 = I_0\cos^{m+3}\theta/h^2$",
              ha="left", fontsize=9)
    else:
        arrow(ax, xs[0], h + 0.45, xs[1], h + 0.45, style="<->", text="d",
              text_pos=((xs[0] + xs[1])/2, h + 0.6), fontsize=9, va="bottom")
        label(ax, xs[0] - 0.35, h/2, "h", fontsize=10, ha="right")
        ax.plot([xs[0], xs[0]], [h, 0], color="0.4", ls=":", lw=0.9, zorder=5)
    _finish(ax, (-half - 0.2, half + 0.2), (-2.3, h + 1.0), title)


def photometric_distance(ax, title=None):
    """Sketch of the inverse square law and its limit (notebook 607, LED optics).

    A Lambertian disk of radius a and radiance L gives on its axis the
    irradiance pi L a**2/(a**2 + d**2); a point source of the same intensity
    pi L a**2 would give pi L a**2/d**2. The two agree to 1 % at d = 10 a,
    five diameters: the photometric distance.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    a, d = 0.9, 5.0
    mpatches = _patches()
    ax.add_patch(mpatches.Rectangle((-0.12, -a), 0.12, 2*a, facecolor=LED_COLOR,
                                    edgecolor="0.3", lw=0.8, zorder=4))
    for y in np.linspace(-a, a, 7):
        ax.plot([0, d], [y, 0], color=LED_COLOR, lw=0.7, alpha=0.8, zorder=2)
    ax.add_patch(mpatches.Rectangle((d, -0.3), 0.08, 0.6, facecolor="0.3", edgecolor="none",
                                    zorder=4))
    label(ax, d + 0.05, -0.42, "detector", va="top", fontsize=8)
    arrow(ax, -0.35, -a, -0.35, a, style="<->", text="2a", text_pos=(-0.45, 0.0), ha="right",
          fontsize=9)
    arrow(ax, 0.0, -a - 0.35, d, -a - 0.35, style="<->", text="d", text_pos=(d/2, -a - 0.5),
          va="top", fontsize=9)
    label(ax, -0.1, a + 0.15, "Lambertian disk,\nradiance L", va="bottom", fontsize=8)
    label(ax, d/2 + 0.3, a + 0.55,
          r"$E = \pi L a^2/(a^2 + d^2)$, inverse square law: $\pi L a^2/d^2$",
          fontsize=9)
    label(ax, d/2 + 0.3, a + 0.15, "1 % apart at d = 5 × 2a", fontsize=8, color="0.35")
    _finish(ax, (-1.2, d + 0.9), (-a - 1.0, a + 0.9), title)


def led_collimator(ax, kind="hybrid", title=None):
    """Sketch of LED collimators (notebook 607, LED optics), drawn to scale (mm) for the
    design of the notebook: a 1 mm die, a stigmatic (hyperbolic) lens with
    the focal length 10 mm and the semi-diameter 8 mm, and a paraboloid
    with the focal length 4 mm whose rim ends where the lens takes over.

    - "lens": the lens collects the light within 29° of the axis, a
      quarter of a Lambertian LED's flux.
    - "reflector": the paraboloid catches the light beyond 29° (the lens
      drawn grey).
    - "hybrid": both together, as a TIR collimator does in one piece of
      plastic.

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"hybrid", "lens", "reflector"}, optional
    title : str, optional
    """

    from .. import raytrace as rt
    if kind not in ("hybrid", "lens", "reflector"):
        raise ValueError("kind must be 'hybrid', 'lens' or 'reflector'")
    f, n, a, F = 10.0, 1.5, 8.0, 4.0
    R, K = (n - 1)*f, -n**2
    c = 1/R
    sag = c*a**2/(1 + np.sqrt(1 - (1 + K)*c**2*a**2))
    t_lens = sag + 1.5
    theta_L = np.arctan(a/(f + sag))
    rho = 2*F/(1 - np.cos(theta_L))
    z_rim, r_rim = rho*np.cos(theta_L), rho*np.sin(theta_L)
    z_end = z_rim + 12.0
    use_lens, use_refl = kind in ("hybrid", "lens"), kind in ("hybrid", "reflector")
    # the lens, its vertex f in front of the die
    r = np.linspace(-a, a, 81)
    z_front = f + c*r**2/(1 + np.sqrt(1 - (1 + K)*c**2*r**2))
    pts = np.r_[np.c_[z_front, r], [[f + t_lens, a], [f + t_lens, -a]]]
    ax.add_patch(_patches().Polygon(pts, closed=True, facecolor=GLASS if use_lens else "0.93",
                                    edgecolor=EDGE if use_lens else "0.7", lw=1, zorder=3))
    # the paraboloid
    rr = np.linspace(-r_rim, r_rim, 400)
    ax.plot(rr**2/(4*F) - F, rr, color="0.25" if use_refl else "0.8", lw=2.2, zorder=4)
    # the die
    ax.add_patch(_patches().Rectangle((-0.6, -0.5), 0.6, 1.0, facecolor=LED_COLOR,
                                      edgecolor="0.3", lw=0.6, zorder=5))
    if use_lens:
        S = rt.System([rt.Surface(R, t_lens, n_after=n, semi_diameter=a, conic=K),
                       rt.Surface(np.inf, z_end - t_lens, n_after=1.0, semi_diameter=a)],
                      0, 550e-6, object_distance=f, object_height=0.5)
        ang = np.deg2rad(np.linspace(-27, 27, 9))
        P = np.column_stack([np.zeros_like(ang), np.zeros_like(ang), np.full_like(ang, -f)])
        d = np.column_stack([np.sin(ang), np.zeros_like(ang), np.cos(ang)])
        B = S.trace(rt.Rays(P, d, np.zeros(len(ang))))
        zs = np.array([p[:, 2] for p in B.points]) + f
        ys = np.array([p[:, 0] for p in B.points])
        for k in range(len(ang)):
            ax.plot(zs[:, k], ys[:, k], color=IMAGING, lw=0.8, zorder=2)
    if use_refl:
        for s in (1, -1):
            for phi in np.deg2rad([33, 45, 60, 75, 89]):
                rh = 2*F/(1 - np.cos(phi))
                zh, yh = rh*np.cos(phi), s*rh*np.sin(phi)
                ax.plot([0, zh, z_end], [0, yh, yh], color=ILLUMINATION, lw=0.8, zorder=2)
    if kind == "hybrid":
        ax.plot([0, z_rim], [0, r_rim], color="0.5", ls=":", lw=0.8)
        label(ax, z_rim*0.55, r_rim*0.55 + 2.5, "29°: lens | reflector", fontsize=8,
              color="0.4", rotation=np.degrees(theta_L))
    arrow(ax, -9.0, 4.5, -0.8, 0.4, color="0.3", lw=0.8)
    label(ax, -9.2, 4.6, "LED die,\n1 mm", va="bottom", fontsize=8)
    if use_lens:
        label(ax, f + t_lens/2, -a - 1.2, "hyperbolic lens\nf = 10 mm", va="top", fontsize=8)
    if use_refl:
        label(ax, z_rim, -r_rim - 1.5, "paraboloid,\nF = 4 mm", va="top", fontsize=8)
    _finish(ax, (-13.0, z_end + 1.0), (-r_rim - 7.0, r_rim + 4.0), title)


def beam_shaping_ray_map(ax, title=None):
    """Sketch of the ray map of a beam shaper (notebook 608, freeform beam shaping).

    A Gaussian beam is cut into rings (here: strips) of equal power, dense
    in the centre, sparse in the wings; the shaper sends each of them to a
    ring of equal power of the target, here a flat top, where they are
    evenly spaced: int I_in dA = int E_out dA, ring by ring.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    from scipy.special import erfinv
    n = 9
    q = (np.arange(n) + 0.5)/n
    w, R0, L = 1.0, 2.0, 5.0
    y_in = w/np.sqrt(2)*np.sqrt(2)*erfinv(2*q - 1)*0.9      # equal power strips of a Gaussian
    y_out = R0*(2*q - 1)
    yy = np.linspace(-2.4, 2.4, 200)
    ax.plot(-1.4 - 0.9*np.exp(-2*yy**2/w**2), yy, color=ILLUMINATION, lw=1.5)
    ax.fill_betweenx(yy, -1.4 - 0.9*np.exp(-2*yy**2/w**2), -1.4, color=ILLUMINATION, alpha=0.2)
    label(ax, -1.85, 2.6, "Gaussian input", fontsize=8)
    E = (np.abs(yy) <= R0).astype(float)
    ax.plot(L + 1.4 + 0.5*E, yy, color="#b40426", lw=1.5)
    label(ax, L + 1.7, 2.6, "flat-top target", fontsize=8, color="#b40426")
    for a_, b_ in zip(y_in, y_out):
        ax.plot([-1.2, 0.0, L, L + 1.2], [a_, a_, b_, b_], color=IMAGING, lw=0.9)
    ax.plot([0, 0], [-2.4, 2.4], color="0.55", ls=":", lw=1)
    ax.plot([L, L], [-2.4, 2.4], color="0.55", ls=":", lw=1)
    label(ax, 0.0, -2.6, "input plane", va="top", fontsize=8, color="0.4")
    label(ax, L, -2.6, "target plane", va="top", fontsize=8, color="0.4")
    label(ax, L/2, 3.0, "equal power between neighbouring rays", fontsize=8, color="0.3")
    label(ax, L/2, -3.15, r"$I_\mathrm{in}(x)\,dx = E_\mathrm{out}(T(x))\,dT$", fontsize=10)
    _finish(ax, (-2.6, L + 2.3), (-3.5, 3.3), title)


def flattop_beam_shaper(ax, title=None):
    """Sketch of the two-lens refractive Gaussian to flat-top shaper
    (notebook 608, freeform beam shaping): a plano-aspheric lens spreads the centre of the beam and
    bends the wings in, a second lens at the distance D collimates the rays
    again. The equal optical path of all rays keeps the output wavefront
    plane. The sags are exaggerated.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    from scipy.special import erfinv
    mpatches = _patches()
    n_r = 7
    q = (np.arange(n_r) + 0.5)/n_r
    w, R0, D = 0.8, 1.6, 4.0
    y_in = w*np.sqrt(2)*erfinv(2*q - 1)*0.75
    y_out = R0*(2*q - 1)*0.95
    h = 2.0
    yy = np.linspace(-h, h, 101)
    # surface shapes drawn from the ray slopes (exaggerated)
    prof = 0.5*(yy/h)**2 - 0.45*(yy/h)**4         # concave centre, wings turned back
    z1 = 0.45 + prof
    z2 = D - 0.45 - prof
    ax.add_patch(mpatches.Polygon(np.r_[[[-0.6, -h], [-0.6, h]], np.c_[z1[::-1], yy[::-1]]],
                                  closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
    ax.add_patch(mpatches.Polygon(np.r_[np.c_[z2, yy], [[D + 0.6, h], [D + 0.6, -h]]],
                                  closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
    z1f = lambda y: np.interp(y, yy, z1)
    z2f = lambda y: np.interp(y, yy, z2)
    for a_, b_ in zip(y_in, y_out):
        ax.plot([-1.6, z1f(a_), z2f(b_), D + 1.6], [a_, a_, b_, b_], color=IMAGING, lw=0.9,
                zorder=4)
    yp = np.linspace(-h, h, 200)
    ax.plot(-2.0 - 0.7*np.exp(-2*yp**2/w**2), yp, color=ILLUMINATION, lw=1.5)
    label(ax, -2.35, h + 0.15, "Gaussian,\ncollimated", va="bottom", fontsize=8)
    ax.plot(D + 2.0 + 0.45*(np.abs(yp) <= R0), yp, color="#b40426", lw=1.5)
    label(ax, D + 2.3, h + 0.15, "flat top,\ncollimated", va="bottom", fontsize=8, color="#b40426")
    arrow(ax, 0.6, -h - 0.3, D - 0.6, -h - 0.3, style="<->", text="D", text_pos=(D/2, -h - 0.45),
          va="top", fontsize=9)
    label(ax, 0.0, h + 0.15, "lens 1", va="bottom", fontsize=8)
    label(ax, D, h + 0.15, "lens 2", va="bottom", fontsize=8)
    label(ax, D/2, h + 0.7, "equal optical path for all rays: plane wavefront out",
          fontsize=8, color="0.3")
    _finish(ax, (-3.0, D + 3.0), (-h - 1.0, h + 1.1), title)


def freeform_projection(ax, image=None, title=None):
    """Sketch of a plano-freeform lens that projects a prescribed
    irradiance (notebook 608, freeform beam shaping): a collimated beam, the lens with its freeform
    exit surface and the rays to the target plane at the distance L, where
    an image (optional 2D array) forms.

    Parameters
    ----------
    ax : matplotlib Axes
    image : 2d array, optional
        Irradiance drawn on the target plane (axis 0 horizontal).
    title : str, optional
    """

    mpatches = _patches()
    a, L, H = 1.2, 6.0, 2.4
    yy = np.linspace(-a, a, 101)
    rng = np.random.default_rng(2)
    bumps = 0.08*np.sin(3.1*yy + 0.4) + 0.05*np.cos(5.3*yy) + 0.12*(yy/a)**2
    z_s = 0.5 + bumps
    ax.add_patch(mpatches.Polygon(np.r_[[[0.0, -a], [0.0, a]], np.c_[z_s[::-1], yy[::-1]]],
                                  closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
    ys = np.linspace(-0.9*a, 0.9*a, 11)
    targets = np.sort(rng.uniform(-H, H, len(ys)))
    targets = 0.5*targets + 0.5*np.linspace(-H, H, len(ys))
    for y0, yt in zip(ys, targets):
        zs = np.interp(y0, yy, z_s)
        ax.plot([-1.5, zs, L], [y0, y0, yt], color=IMAGING, lw=0.8, zorder=2)
    ax.plot([L, L], [-H - 0.3, H + 0.3], color="0.3", lw=1.5)
    if image is not None:
        img = np.asarray(image, float)
        ax.imshow(img.T, extent=[L + 0.3, L + 0.3 + 2*H, -H, H], origin="lower", cmap="inferno",
                  zorder=5)
        label(ax, L + 0.3 + H, -H - 0.15, "target irradiance", va="top", fontsize=8)
        x_max = L + 0.6 + 2*H
    else:
        x_max = L + 0.8
    label(ax, -1.5, a + 0.2, "collimated\nbeam", va="bottom", fontsize=8)
    label(ax, 0.25, -a - 0.15, "plano-freeform\nlens", va="top", fontsize=8)
    label(ax, L, -H - 0.45, "target plane", va="top", fontsize=8)
    arrow(ax, 0.5, H + 0.15, L, H + 0.15, style="<->", text="L", text_pos=(L/2 + 0.2, H + 0.3),
          va="bottom", fontsize=9)
    _finish(ax, (-2.0, x_max), (-H - 1.1, H + 0.9), title)


BACKGROUND_COLOR = "#2a7ab9"
FOREGROUND_COLOR = "#d6604d"
SUBJECT_COLOR = "0.2"


def _blur_bar(ax, z, y0, y1, color, width=0.12):
    """A blur disk on a sensor, drawn as a bar beside it."""

    lo, hi = min(y0, y1), max(y0, y1)
    ax.add_patch(_patches().Rectangle((z + 0.08, lo), width, hi - lo, facecolor=color,
                                      edgecolor="none", alpha=0.85, zorder=5))


def bokeh_formation(ax, title=None):
    """Sketch of the blur of points in front of and behind the focused
    distance (notebook 611, bokeh): a lens focused on a subject images it sharply
    onto the sensor; a point farther away (background) comes to a focus in
    front of the sensor, a nearer one (foreground) behind it, and both cut
    the sensor in a blur disk, the circle of confusion. Thin lens, f = 2.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f, h = 2.0, 1.0
    z_sensor = 1/(1/f - 1/5.0)          # subject 5 in front of the lens
    lens(ax, 0.0, h, text="lens\n(the pupil)", text_y=-1.3)
    detector(ax, z_sensor, 1.15, text="sensor", width=0.08, text_y=-1.3)
    for z_obj, y_obj, color, name in ((-10.0, 0.9, BACKGROUND_COLOR, "background"),
                                      (-5.0, 0.0, SUBJECT_COLOR, "subject"),
                                      (-3.3, -0.8, FOREGROUND_COLOR, "foreground")):
        z_img = 1/(1/f + 1/z_obj)
        hits = []
        for y_l in (h, -h):
            u = (y_l - y_obj)/(0.0 - z_obj)
            z, y = draw_ray(ax, [(0.0, f)], z_obj, y_obj, u, z_sensor, color=color, lw=0.9,
                            arrow=False)
            hits.append(y[-1])
            if z_img > z_sensor:  # continue to the focus behind the sensor, dashed
                u2 = (y[-1] - y[-2])/(z[-1] - z[-2])
                ax.plot([z_sensor, z_img], [y[-1], y[-1] + u2*(z_img - z_sensor)], color=color,
                        lw=0.8, ls=":")
        point_source(ax, z_obj, y_obj, color=color, size=70, text=name, text_dy=-0.22,
                     fontsize=8)
        if abs(hits[0] - hits[1]) > 0.05:
            _blur_bar(ax, z_sensor, hits[0], hits[1], color)
    label(ax, z_sensor + 0.35, 1.0, "blur disks\n(circles of\nconfusion)", fontsize=8,
          ha="left", va="bottom")
    _finish(ax, (-10.8, z_sensor + 2.2), (-1.85, 1.95), title)


def spherical_aberration_bokeh(ax, title=None):
    """Sketch of why spherical aberration makes the blur bright edged on one
    side of the focus and soft on the other (notebook 611, bokeh). A lens with
    undercorrected spherical aberration focuses the marginal rays short of
    the paraxial focus. In front of the foci (the sensor plane of a
    foreground point, whose image lies behind the sensor) the outer rays
    crowd towards the rim of the blur; behind them (a background point) they
    spread out. Tick marks show where rays equally spaced in the pupil
    cross each plane.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    h, F, k = 1.0, 6.0, 0.9                       # paraxial focus F, marginal focus F - k
    lens(ax, 0.0, h, thickness=0.3)
    ys = np.linspace(-h, h, 15)
    z_end = F + 2.2
    planes = ((F - 2.4, FOREGROUND_COLOR, "foreground:\nbright rim"),
              (F + 1.6, BACKGROUND_COLOR, "background:\nsoft edge"))
    for y in ys:
        zf = F - k*y**2/h**2
        u = -y/zf
        ax.plot([-1.2, 0.0, z_end], [y, y, y + u*z_end], color="0.45", lw=0.6, zorder=2)
    ax.plot([F, F], [-0.08, 0.08], color="k", lw=1)
    label(ax, F, -0.18, "paraxial\nfocus", fontsize=7, va="top")
    ax.plot([F - k, F - k], [-0.08, 0.08], color="k", lw=1)
    label(ax, F - k, 0.18, "marginal\nfocus", fontsize=7, va="bottom")
    for zp, color, text in planes:
        ax.plot([zp, zp], [-0.85, 0.85], color=color, lw=1.2, zorder=3)
        for y in np.linspace(-h, h, 41):
            zf = F - k*y**2/h**2
            yp = y*(1 - zp/zf)
            if abs(yp) < 0.85:
                ax.plot([zp + 0.04, zp + 0.24], [yp, yp], color=color, lw=0.7, zorder=4)
        label(ax, zp, -0.95, text, fontsize=8, va="top", color=color)
    label(ax, 0.0, -1.2, "undercorrected\nlens", fontsize=8, va="top")
    _finish(ax, (-1.5, z_end + 0.3), (-1.75, 1.25), title)


def cats_eye_vignetting(ax, angle=0.22, title=None):
    """Sketch of mechanical vignetting (notebook 611, bokeh): a lens with a front
    group, a stop and a rear group. The axial beam fills the stop; an
    oblique beam is cut at the top by the front rim and at the bottom by
    the rear rim (rays lost there dashed). Seen from the off-axis point,
    the pupil is the intersection of the stop with the images of the two
    rims, which are shifted in opposite directions: the cat's eye (inset).

    Parameters
    ----------
    ax : matplotlib Axes
    angle : number, optional
        Field angle of the oblique beam (radians).
    title : str, optional
    """

    mp = _patches()
    elements = [(0.0, 1.0, 9.0), (2.0, 0.62, None), (4.0, 0.9, 7.0)]  # z, half height, f
    lenses = [(z, f) for z, _, f in elements if f is not None]
    for z, hh, f in elements:
        if f is None:
            stop(ax, z, 1.05, openings=((0.0, hh),), text="stop", text_y=-1.2)
        else:
            lens(ax, z, hh, thickness=0.25)
    label(ax, 0.0, -1.2, "front rim", fontsize=8, va="top")
    label(ax, 4.0, -1.2, "rear rim", fontsize=8, va="top")
    z0, z_end = -2.5, 7.0
    for field, color in ((0.0, "0.55"), (angle, BACKGROUND_COLOR)):
        u0 = np.tan(field)
        for y_front in np.linspace(-1.35, 1.35, 19):
            y0 = y_front - u0*(0.0 - z0)          # height at z0 for the height y_front at the front lens
            zz, yy = paraxial_ray(lenses, z0, y0, u0, z_end)
            lost_at = None
            for z, hh, f in elements:
                if abs(np.interp(z, zz, yy)) > hh*(1 + 1e-9):
                    lost_at = z
                    break
            if lost_at is None:
                ax.plot(zz, yy, color=color, lw=0.8, zorder=2)
            elif field != 0.0 and lost_at > 0.0 or (field != 0.0 and abs(y_front) <= 1.2):
                m = zz < lost_at
                zc = np.r_[zz[m], lost_at]
                yc = np.r_[yy[m], np.interp(lost_at, zz, yy)]
                ax.plot(zc, yc, color=color, lw=0.7, ls="--", alpha=0.6, zorder=2)
    # inset: the pupil seen from the oblique point
    cz, cy, s = 9.3, 0.0, 0.75
    t = np.tan(angle)
    circles = [((2.0 - 0.0)*t, 1.0, "0.35", "front rim"), (0.0, 0.62, "k", "stop"),
               ((2.0 - 4.0)*t, 0.9, "0.35", "rear rim")]
    X, Y = np.meshgrid(np.linspace(-1, 1, 301), np.linspace(-1, 1, 301))
    inside = np.ones(X.shape, bool)
    for c, r, col, name in circles:
        inside &= (X**2 + (Y - c)**2) <= r**2
    ax.contourf(cz + s*X, cy + s*Y, inside.astype(float), levels=[0.5, 1.5],
                colors=[BACKGROUND_COLOR], alpha=0.5, zorder=3)
    for c, r, col, name in circles:
        ax.add_patch(mp.Circle((cz, cy + s*c), s*r, fill=False, edgecolor=col, lw=1.0,
                               ls="-" if name == "stop" else "--", zorder=4))
    label(ax, cz, -1.2, "pupil seen from\nthe oblique point", fontsize=8, va="top")
    _finish(ax, (z0 - 0.2, cz + 1.3), (-1.65, 1.6), title)


def rippled_asphere(ax, title=None):
    """Sketch of onion rings (notebook 611, bokeh): a lens surface with a small
    radial ripple (exaggerated) tilts the rays a little, alternately
    inwards and outwards. Near the focus that does not matter, but on a
    sensor far from the focus (a strongly blurred point) the rays have
    bunched into rings; the irradiance across the blur is drawn beside it.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    h, f, n_r, amp = 1.0, 5.0, 3.0, 1.2e-4
    yy = np.linspace(-h, h, 400)
    ripple = 300*amp*np.cos(2*np.pi*n_r*yy/h)  # drawn exaggerated
    front = 0.12*(1 - yy**2) + ripple
    mp = _patches()
    pts = np.r_[np.c_[-front, yy], np.c_[np.full(len(yy), 0.15), yy[::-1]]]
    ax.add_patch(mp.Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
    z_sensor = f + 2.4
    ys = np.linspace(-0.97, 0.97, 41)
    slope = -amp*2*np.pi*n_r/h*np.sin(2*np.pi*n_r*ys/h)
    u = -ys/f + 0.75*slope
    for y, ui in zip(ys, u):
        ax.plot([-1.0, 0.0, z_sensor + 0.6], [y, y, y + ui*(z_sensor + 0.6)], color="0.45",
                lw=0.55, zorder=2)
    ax.plot([z_sensor, z_sensor], [-0.75, 0.75], color=BACKGROUND_COLOR, lw=1.4, zorder=4)
    # irradiance from the ray density, 1/|d(hit)/dy|
    y_many = np.linspace(-h, h, 4001)
    sl = -amp*2*np.pi*n_r/h*np.sin(2*np.pi*n_r*y_many/h)
    hit = y_many + (-y_many/f + 0.75*sl)*z_sensor
    E = 1/np.abs(np.gradient(hit, y_many))
    keep = np.abs(hit) < 0.75
    yc, E = hit[keep], E[keep]/E[keep].max()
    ax.plot(z_sensor + 1.0 + 0.9*E, yc, color=BACKGROUND_COLOR, lw=1.0)
    ax.plot([z_sensor + 1.0]*2, [-0.75, 0.75], color="0.6", lw=0.6)
    label(ax, 0.0, -1.15, "rippled\nasphere", fontsize=8, va="top")
    label(ax, z_sensor, -0.85, "sensor\n(far from focus)", fontsize=8, va="top")
    label(ax, z_sensor + 1.45, 0.85, "irradiance:\nonion rings", fontsize=8, va="bottom")
    label(ax, f, 0.1, "focus", fontsize=7, va="bottom")
    _finish(ax, (-1.2, z_sensor + 2.2), (-1.5, 1.25), title)


def apodized_lens(ax, title=None):
    """Sketch of an apodized lens (notebook 611, bokeh): a radially graded neutral
    density filter at the stop, clear in the middle and dark towards the
    rim (as in the STF and APD portrait lenses). The blur of an
    out-of-focus point is a shadow of the pupil transmission: a flat disk
    with a hard edge for a clear lens, a soft Gaussian for the apodized one
    (profiles beside the sensor).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    h = 1.0
    lens(ax, -0.6, h, thickness=0.25)
    lens(ax, 0.6, h, thickness=0.25)
    for y in np.linspace(-h, h, 61)[:-1]:
        dy = 2*h/60
        T = np.exp(-((y + dy/2)/(0.55*h))**2)
        ax.add_patch(mp.Rectangle((-0.06, y), 0.12, dy, facecolor=str(0.15 + 0.8*T),
                                  edgecolor="none", zorder=4))
    label(ax, 0.0, 1.1, "apodizer at the stop", fontsize=8, va="bottom")
    z_s = 5.0
    for y in np.linspace(-0.9, 0.9, 13):
        T = np.exp(-(y/0.55)**2)
        ax.plot([-2.0, 0.6, z_s], [y, y, -0.25*y], color="0.3", lw=0.4 + 1.2*T, alpha=0.3 + 0.6*T,
                zorder=2)
    ax.plot([z_s, z_s], [-0.6, 0.6], color="0.35", lw=2.0, zorder=4)
    r = np.linspace(-0.4, 0.4, 201)
    clear = np.where(np.abs(r) < 0.25, 1.0, 0.0)
    apod = np.exp(-(r/(0.25*0.55))**2)*(np.abs(r) <= 0.25)
    ax.plot(z_s + 0.4 + 0.8*clear, r + 0.0, color="0.55", lw=1.0, ls="--")
    ax.plot(z_s + 0.4 + 0.8*apod, r, color=BACKGROUND_COLOR, lw=1.3)
    label(ax, z_s + 0.85, -0.5, "blur profile:\nclear (dashed),\napodized", fontsize=8, va="top")
    label(ax, z_s, 0.7, "sensor", fontsize=8, va="bottom")
    _finish(ax, (-2.2, z_s + 2.0), (-1.45, 1.4), title)


SPIKE_COLORS = ["#2a7ab9", "#d6604d", "#5aa469", "#e0a000", "#8e5ba8", "#3a9fa0", "#b5651d",
                "#c44e8a", "#6b8e23"]


def _iris_outline(n_blades, h, blade_radius=np.inf, rotation=np.pi/2, n_arc=40):
    """Outline of an iris opening as in photography.iris() (copied here so
    that the sketches do not import the photography module)."""

    phi = rotation + 2*np.pi*np.arange(n_blades)/n_blades
    if not np.isfinite(blade_radius):
        psi = rotation + (2*np.arange(n_blades) + 1)*np.pi/n_blades
        R = h/np.cos(np.pi/n_blades)

        return R*np.c_[np.cos(psi), np.sin(psi)]
    out = []
    for j in range(n_blades):
        c = -(blade_radius - h)*np.array([np.cos(phi[j]), np.sin(phi[j])])
        ends = []
        for s in (-1, 1):
            u = np.array([np.cos(phi[j] + s*np.pi/n_blades), np.sin(phi[j] + s*np.pi/n_blades)])
            cu = c @ u
            p = (cu + np.sqrt(max(cu**2 - c @ c + blade_radius**2, 0.0)))*u - c
            ends.append(np.arctan2(p[1], p[0]))
        a1 = ends[0] + np.mod(ends[1] - ends[0], 2*np.pi)
        a = np.linspace(ends[0], a1, n_arc, endpoint=False)
        out.append(c + blade_radius*np.c_[np.cos(a), np.sin(a)])

    return np.concatenate(out)


def _star(ax, z, y, angles, length, color="0.2", lw=2.0, alpha=0.9, zorder=3):
    for a in angles:
        ax.plot([z, z + length*np.cos(a)], [y, y + length*np.sin(a)], color=color, lw=lw,
                alpha=alpha, solid_capstyle="round", zorder=zorder)


def iris_diffraction(ax, title=None):
    """Sketch of how an iris makes a star (notebook 612, sunstars): a plane wave from a
    distant point passes the lens and its iris diaphragm (front view
    above); in the focal plane the light is the Fraunhofer diffraction
    pattern of the opening, abs(FT of the opening)**2, a bright core with
    streaks perpendicular to the straight edges of the blades.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    h = 1.0
    for y in np.linspace(-0.8, 0.8, 7):
        ax.plot([-3.0, 0.0, 3.6], [y, y, 0.0], color=ILLUMINATION, lw=1.0, alpha=0.8, zorder=2)
    lens(ax, 0.0, h, thickness=0.25)
    stop(ax, 0.3, h, openings=((0.0, 0.82),), text="iris", text_y=-1.2)
    v = _iris_outline(7, 0.5)
    ax.add_patch(_patches().Polygon(v + [0.15, 2.0], closed=True, facecolor="#fff6dc",
                                    edgecolor=METAL, lw=1.5, zorder=3))
    ax.add_patch(_patches().Circle((0.15, 2.0), 0.72, facecolor="none", edgecolor=METAL, lw=6,
                                   alpha=0.5, zorder=2))
    label(ax, 1.2, 2.0, "iris, 7 blades\n(front view)", fontsize=8, ha="left")
    plane(ax, 3.6, 1.1, text="focal plane", text_y=-1.25)
    _star(ax, 3.6, 2.0, np.pi/2 + np.pi/7 + 2*np.pi*np.arange(14)/14, 0.55, color=ILLUMINATION,
          lw=1.6)
    ax.add_patch(_patches().Circle((3.6, 2.0), 0.12, color=ILLUMINATION, zorder=4))
    arrow(ax, 3.6, 1.3, 3.6, 0.15, color="0.4")
    label(ax, 4.35, 2.0, "14 spikes", fontsize=8, ha="left")
    label(ax, -1.6, 1.15, "plane wave from\na distant point", fontsize=8)
    _finish(ax, (-3.2, 5.6), (-1.6, 2.9), title)


def iris_spikes(ax, n_blades=7, title=None):
    """Sketch of which spike comes from which blade (notebook 612, sunstars): each
    straight edge of the iris (left) diffracts light into a streak along its
    normal, in both directions (right, same colours). For an odd number of
    blades no two edges are parallel and the iris makes 2 n spikes; for an
    even number opposite edges are parallel, their streaks fall on top of
    each other, and there are n spikes.

    Parameters
    ----------
    ax : matplotlib Axes
    n_blades : int, optional
    title : str, optional
    """

    mp = _patches()
    N = int(n_blades)
    h = 0.9
    v = _iris_outline(N, h, rotation=0.0)
    z0 = -1.6
    ax.add_patch(mp.Polygon(v + [z0, 0.0], closed=True, facecolor="#fff6dc", edgecolor="none",
                            zorder=2))
    for j in range(N):
        a, b = v[j - 1], v[j]
        c = SPIKE_COLORS[j % N % len(SPIKE_COLORS)] if N % 2 else SPIKE_COLORS[j % (N//2)]
        ax.plot([z0 + a[0], z0 + b[0]], [a[1], b[1]], color=c, lw=3, solid_capstyle="round",
                zorder=3)
        phi = 2*np.pi*j/N
        m = 0.5*(a + b)
        arrow(ax, z0 + m[0], m[1], z0 + m[0] + 0.35*np.cos(phi), m[1] + 0.35*np.sin(phi), color=c)
        _star(ax, 1.9, 0.0, [phi, phi + np.pi], 1.1, color=c, lw=2.2, alpha=0.85)
    ax.add_patch(mp.Circle((1.9, 0.0), 0.1, color=ILLUMINATION, zorder=4))
    n_spikes = N if N % 2 == 0 else 2*N
    label(ax, z0, -1.45, "iris, {} blades".format(N), fontsize=9)
    label(ax, 1.9, -1.45, "{} spikes".format(n_spikes), fontsize=9)
    _finish(ax, (-3.0, 3.3), (-1.7, 1.4), title)


def rounded_iris(ax, title=None):
    """Sketch of an iris with rounded blades (notebook 612, sunstars): every blade edge
    is an arc of radius rho (dashed circles); the opening is where all the
    disks overlap, a circle of radius rho at the opening the blades are made
    for and a polygon with bulged sides when closed further (left; straight
    blades dotted). A rounded edge has a range of normals, about L/rho wide,
    so its streak spreads into a fan (right) that fades faster than the
    spike of a straight edge.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    N, h, rho = 9, 0.9, 3.0
    z0 = -1.7
    v = _iris_outline(N, h, rho, rotation=0.0)
    vs = _iris_outline(N, h, rotation=0.0)
    for j in (0, 3, 6):
        phi = 2*np.pi*j/N
        c = -(rho - h)*np.array([np.cos(phi), np.sin(phi)])
        ax.add_patch(mp.Arc((z0 + c[0], c[1]), 2*rho, 2*rho, theta1=np.degrees(phi) - 13,
                            theta2=np.degrees(phi) + 13, edgecolor="0.4", lw=1.0, ls="--", zorder=3))
        ax.plot([z0, z0 + 1.15*np.cos(phi)], [0, 1.15*np.sin(phi)], color="0.55", lw=0.6, ls="--", zorder=3)
    ax.add_patch(mp.Polygon(v + [z0, 0.0], closed=True, facecolor="#fff6dc", edgecolor=METAL, lw=1.6,
                            zorder=2))
    ax.add_patch(mp.Polygon(vs + [z0, 0.0], closed=True, facecolor="none", edgecolor="0.4", lw=0.8,
                            ls=":", zorder=3))
    L = 2*np.hypot(*v[0])*np.sin(np.pi/N)
    fan = np.degrees(L/rho)
    for j in range(N):
        phi = np.degrees(2*np.pi*j/N)
        for d in (0, 180):
            ax.add_patch(mp.Wedge((2.0, 0.0), 1.15, phi + d - fan/2, phi + d + fan/2,
                                  facecolor=ILLUMINATION, alpha=0.35, edgecolor="none", zorder=2))
        _star(ax, 2.0, 0.0, [np.radians(phi), np.radians(phi) + np.pi], 0.55, color=ILLUMINATION,
              lw=1.5)
    ax.add_patch(mp.Circle((2.0, 0.0), 0.1, color=ILLUMINATION, zorder=4))
    label(ax, z0, -1.85, "rounded blades: arcs of radius rho (dashed)", fontsize=8)
    label(ax, 2.0, -1.85, "spikes fade into fans ~ L/rho wide", fontsize=8)
    _finish(ax, (-3.6, 3.7), (-2.1, 1.75), title)


def iris_stop_down(ax, title=None):
    """Sketch of an iris with rounded blades being stopped down (notebook
    612, sunstars): round at the opening the blades are made for (here f/2.8), with
    corners and nearly straight sides at f/8 and f/16, where the arcs are
    long compared to the opening; and the star grows: its spikes reach out
    the farther, the smaller the opening.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    N, rho = 9, 1.0
    for z, f_number, spikes in ((-2.6, 2.8, 0.0), (0.0, 8, 0.55), (2.6, 16, 0.8)):
        h0 = rho*2.8/f_number
        # area of the rounded opening, scaled to that of a circle of diameter f/N
        v = _iris_outline(N, h0, rho, rotation=np.pi/2)
        ax.add_patch(mp.Circle((z, 0.0), 1.05, facecolor="0.3", edgecolor="none", zorder=1))
        ax.add_patch(mp.Polygon(v + [z, 0.0], closed=True, facecolor="#fff6dc", edgecolor="none",
                                zorder=2))
        label(ax, z, -1.3, "f/{:g}".format(f_number), fontsize=10)
        if spikes:
            _star(ax, z, 1.95, np.pi/2 + np.pi/N + 2*np.pi*np.arange(2*N)/(2*N), spikes,
                  color=ILLUMINATION, lw=1.4)
        ax.add_patch(mp.Circle((z, 1.95), 0.12 + 0.05*(f_number > 3), color=ILLUMINATION, alpha=0.9,
                               zorder=4))
    label(ax, -3.9, 1.95, "star", fontsize=9, ha="left")
    label(ax, -3.9, 0.0, "iris", fontsize=9, ha="left")
    _finish(ax, (-4.0, 3.8), (-1.55, 2.9), title)


def sunstar_scene(ax, title=None):
    """Sketch of a sunstar (notebook 612, sunstars): the Sun, 0.53 deg across, is imaged
    by a wide angle lens stopped down to a small iris as a disk a few
    hundred micrometres across, far brighter than the rest of the scene
    (about 10^5 times the white of a sunlit page); the diffraction streaks
    of the iris edges are faint copies of that disk, and those parts of
    them that are still brighter than the white level make the star.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    ax.add_patch(mp.Circle((-3.4, 0.0), 0.45, color="#ffd23f", zorder=3))
    for a in np.linspace(0, 2*np.pi, 12, endpoint=False):
        ax.plot([-3.4 + 0.55*np.cos(a), -3.4 + 0.75*np.cos(a)], [0.55*np.sin(a), 0.75*np.sin(a)],
                color="#ffd23f", lw=1.5)
    label(ax, -3.4, -0.95, "Sun, 0.53 deg", fontsize=8)
    for y in np.linspace(-0.6, 0.6, 5):
        ax.plot([-2.5, 0.0, 2.4], [y, y, 0.0], color=ILLUMINATION, lw=1.0, alpha=0.8, zorder=2)
    lens(ax, 0.0, 0.9, thickness=0.22)
    stop(ax, 0.25, 0.9, openings=((0.0, 0.3),), text="iris at f/16", text_y=-1.05)
    detector(ax, 2.4, 0.9, text="sensor", text_y=-1.05)
    _star(ax, 3.6, 0.0, np.pi/2 + np.pi/7 + 2*np.pi*np.arange(14)/14, 0.7, color=ILLUMINATION,
          lw=1.8)
    ax.add_patch(mp.Circle((3.6, 0.0), 0.2, color="#fff2b0", ec=ILLUMINATION, zorder=4))
    arrow(ax, 2.5, 0.0, 3.3, 0.0, color="0.4")
    label(ax, 3.6, 0.95, "image: disk + spikes", fontsize=8)
    _finish(ax, (-4.3, 4.5), (-1.35, 1.15), title)


GHOST_COLOR = "#8e5ba8"


def ghost_reflections(ax, title=None):
    """Sketch of a ghost path in a camera lens (notebook 613, flare and ghosts): most of the
    light passes the lens to its image on the sensor; a little is reflected
    at a surface j, travels back, is reflected forward again at an earlier
    surface i and reaches the sensor as a second, out-of-focus image, the
    ghost. Every pair i < j of reflecting surfaces (and the sensor) makes
    one.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    zs = (-1.6, -0.2, 1.2)
    for z in zs:
        lens(ax, z, 1.0, thickness=0.3)
    stop(ax, 0.5, 1.0, openings=((0.0, 0.7),))
    detector(ax, 3.6, 1.1, text="sensor", text_y=-1.3)
    for y in (0.6, -0.6):
        ax.plot([-3.2, -1.6, 3.6], [y, y, 0.0], color=ILLUMINATION, lw=1.4, alpha=0.9, zorder=2)
    # the ghost: forward to j (rear lens), back to i (front lens), forward again
    y0 = 0.45
    zj, zi = zs[2] + 0.15, zs[0] - 0.15
    ax.plot([-3.2, zj], [y0, y0*0.62], color=GHOST_COLOR, lw=1.3, zorder=3)
    ax.plot([zj, zi], [y0*0.62, 0.95*y0], color=GHOST_COLOR, lw=1.3, ls="--", zorder=3)
    ax.plot([zi, 3.6], [0.95*y0, -0.95], color=GHOST_COLOR, lw=1.3, zorder=3)
    arrow(ax, 0.5*(zj + zi) + 0.3, 0.5*(0.62 + 0.95)*y0 + 0.02, 0.5*(zj + zi) - 0.3,
          0.5*(0.62 + 0.95)*y0 + 0.05, color=GHOST_COLOR)
    ax.plot([zj], [y0*0.62], "o", color=GHOST_COLOR, ms=4, zorder=4)
    ax.plot([zi], [0.95*y0], "o", color=GHOST_COLOR, ms=4, zorder=4)
    label(ax, zj + 0.1, -1.25, "reflection\nat j", fontsize=8, color=GHOST_COLOR)
    label(ax, zi - 0.1, -1.25, "reflection\nat i < j", fontsize=8, color=GHOST_COLOR)
    label(ax, 4.45, 0.0, "image", fontsize=8, ha="left")
    label(ax, 4.45, -0.85, "ghost", fontsize=8, ha="left", color=GHOST_COLOR)
    _finish(ax, (-3.4, 5.4), (-1.6, 1.3), title)


def ar_coating_layers(ax, title=None):
    """Sketch of an antireflection coating (notebook 613, flare and ghosts): thin films on the
    glass, each a fraction of a wavelength thick; the weak reflections at
    their interfaces come back with phases that nearly cancel, over a band
    of wavelengths for a multilayer. A ghost is reflected twice, so it
    scales with the square of the reflectance.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    layers = (("MgF$_2$, n = 1.38", "#e8f2fa", 0.35), ("ZrO$_2$, n = 2.05", "#b9d4ea", 0.45),
              ("Al$_2$O$_3$, n = 1.63", "#d4e5f2", 0.55))
    y = 0.0
    for name, col, h in layers:
        ax.add_patch(mp.Rectangle((-2.0, y - h), 4.0, h, facecolor=col, edgecolor=EDGE, lw=0.8))
        label(ax, 2.15, y - h/2, name, fontsize=8, ha="left")
        y -= h
    ax.add_patch(mp.Rectangle((-2.0, y - 0.9), 4.0, 0.9, facecolor=GLASS, edgecolor=EDGE, lw=0.8))
    label(ax, 2.15, y - 0.45, "glass, n = 1.69", fontsize=8, ha="left")
    ax.plot([-1.8, -0.9], [1.3, 0.0], color=ILLUMINATION, lw=1.6)
    ax.plot([-0.9, -0.55, -0.25, 0.05], [0.0, -0.35, -0.8, -1.35], color=ILLUMINATION, lw=1.4)
    ax.plot([0.05, 0.35], [-1.35, -2.25], color=ILLUMINATION, lw=1.4)
    for zr, yr, ls in ((-0.9, 0.0, "-"), (-0.55, -0.35, "--"), (-0.25, -0.8, "--"), (0.05, -1.35, "--")):
        ax.plot([zr, zr + 0.9 - 0.4*yr], [yr, 1.3], color=GHOST_COLOR, lw=1.0, ls=ls, alpha=0.8)
    label(ax, 0.6, 1.45, "reflected waves interfere\n(nearly cancel)", fontsize=8, color=GHOST_COLOR)
    label(ax, -1.9, 1.45, "light", fontsize=8, ha="left")
    _finish(ax, (-2.3, 4.4), (-2.5, 1.9), title)


def ghost_focus(ax, title=None):
    """Sketch of the paraxial ghost analysis (notebook 613, flare and ghosts): a beam of height
    y_in through a ghost path ends as a blur of radius abs(a) y_in on the
    sensor. A ghost focused near the sensor (a close to 0, top) piles its
    light into a small, bright spot; a ghost focused far from it (bottom)
    spreads the light thin. The ghost irradiance is R_i R_j T/a**2 times the
    irradiance of the source at the lens, whatever the aperture.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    for z0, a, txt in ((0.0, 0.05, "near-focused ghost:\nsmall and bright"),
                       (6.2, 0.42, "defocused ghost:\nlarge and faint")):
        lens(ax, z0 - 1.0, 0.75, thickness=0.22)
        detector(ax, z0 + 3.0, 0.8, text="sensor", text_y=-0.95)
        for y in (0.6, -0.6):
            ax.plot([z0 - 2.4, z0 - 1.0, z0 + 3.0], [y, y, a*np.sign(y)], color=GHOST_COLOR, lw=1.2)
        ax.add_patch(_patches().Rectangle((z0 + 3.1, -a), 0.16, 2*a, facecolor=GHOST_COLOR,
                                          alpha=min(1.0, 0.05/a), edgecolor="none"))
        label(ax, z0 + 0.6, 1.05, txt, fontsize=8)
    arrow(ax, -2.2, 0.0, -2.2, 0.6, style="<->", color="0.3", text="y$_{in}$", text_pos=(-2.55, 0.3))
    arrow(ax, 9.55, 0.0, 9.55, 0.42, style="<->", color="0.3")
    label(ax, 9.7, 0.21, "|a| y$_{in}$", fontsize=8, ha="left")
    _finish(ax, (-2.9, 10.6), (-1.3, 1.5), title)


def flare_scene(ax, title=None):
    """Sketch of where ghosts appear (notebook 613, flare and ghosts): for a centred lens, every
    ghost of a bright source lies on the line through the source's image and
    the centre of the frame, on either side of the centre, as copies of the
    iris (when the ghost path passes the stop) of different sizes and
    brightness.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    ax.add_patch(mp.Rectangle((-3.6, -2.4), 7.2, 4.8, facecolor="0.12", edgecolor="0.3", zorder=1))
    sx, sy = -2.2, 1.5
    ax.plot([sx, -sx*1.3], [sy, -sy*1.3], color="0.6", lw=0.8, ls=":", zorder=2)
    ax.add_patch(mp.Circle((sx, sy), 0.22, color="#fff2b0", zorder=5))
    for t, r, a in ((-0.35, 0.18, 0.7), (0.25, 0.55, 0.35), (0.6, 0.3, 0.55), (0.9, 0.8, 0.2),
                    (1.15, 0.12, 0.9)):
        v = _iris_outline(7, r, rotation=np.pi/2)
        ax.add_patch(mp.Polygon(v + [-sx*t, -sy*t], closed=True, facecolor=GHOST_COLOR, alpha=a,
                                edgecolor="none", zorder=3))
    ax.plot([0], [0], "+", color="0.8", ms=8, zorder=4)
    label(ax, sx, sy + 0.45, "Sun", fontsize=8, color="0.9")
    label(ax, 0.0, -2.75, "ghosts on the line through the Sun and the centre", fontsize=8)
    _finish(ax, (-3.8, 3.8), (-3.0, 2.6), title)


BAYER_COLORS = {"R": "#d6604d", "G": "#5aa469", "B": "#2a7ab9"}


def pixel_sampling(ax, title=None):
    """Sketch of sampling by pixels (notebook 610, the sensor): each pixel integrates the
    irradiance over its aperture and reports one value; a pattern finer than
    two pixels per period (above the Nyquist frequency 1/2p) gives the same
    values as a coarser one, its alias.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    n, f = 10, 0.8                       # pixels, frequency in cycles per pixel
    for k in range(n):
        ax.add_patch(mp.Rectangle((k, -1.6), 0.96, 0.35, facecolor=GLASS, edgecolor=EDGE, lw=0.8))
    x = np.linspace(0, n, 800)
    ax.plot(x, 0.6*np.cos(2*np.pi*f*x), color=IMAGING, lw=1.3)
    xc = np.arange(n) + 0.5
    vals = 0.6*np.cos(2*np.pi*f*xc)*np.sinc(f)
    ax.plot(x, 0.6*np.sinc(f)*np.cos(2*np.pi*(1 - f)*x), color=STRAY, lw=1.2, ls="--")
    ax.plot(xc, vals, "o", color=STRAY, ms=5, zorder=4)
    for k in range(n):
        ax.plot([xc[k], xc[k]], [vals[k], -1.25], color="0.75", lw=0.6, ls=":")
    label(ax, 0.0, -1.95, "pixels, pitch p", fontsize=8, ha="left")
    label(ax, n + 0.2, 0.6, "image: 0.8 cycles per pixel", fontsize=8, ha="left", color=IMAGING)
    label(ax, n + 0.2, -0.2, "pixel values = alias:\n0.2 cycles per pixel", fontsize=8, ha="left",
          color=STRAY)
    _finish(ax, (-0.3, n + 4.2), (-2.2, 1.0), title)


def bayer_cfa(ax, title=None):
    """Sketch of the Bayer colour filter array (notebook 610, the sensor): left, the
    mosaic of red, green and blue filters (RGGB); right, its frequency plane:
    luminance at the centre, the chrominance R - B on the carriers
    (1/2p, 0) and (0, 1/2p), and G - (R + B)/2 on the corners (1/2p, 1/2p),
    where fine grey detail turns into false colour.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    pat = ("RG", "GB")
    for i in range(6):
        for j in range(6):
            c = pat[i % 2][j % 2]
            ax.add_patch(mp.Rectangle((j*0.5, 2.5 - i*0.5), 0.46, 0.46, facecolor=BAYER_COLORS[c],
                                      edgecolor="white", lw=0.5, alpha=0.85))
    label(ax, 1.5, -0.35, "RGGB mosaic, pitch p", fontsize=8)
    cx, cy, q = 6.3, 1.5, 1.2
    ax.add_patch(mp.Rectangle((cx - q, cy - q), 2*q, 2*q, facecolor="none", edgecolor="0.5", lw=0.8,
                              ls="--"))
    ax.plot([cx - 1.6, cx + 1.6], [cy, cy], color="0.6", lw=0.6)
    ax.plot([cx, cx], [cy - 1.6, cy + 1.6], color="0.6", lw=0.6)
    ax.add_patch(mp.Circle((cx, cy), 0.35, color="0.45", alpha=0.6))
    label(ax, cx + 0.05, cy + 0.55, "luminance", fontsize=7.5)
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ax.add_patch(mp.Circle((cx + sx*q, cy + sy*q), 0.2, color="#b04a9a", alpha=0.75))
    for sx in (1, -1):
        for sy in (1, -1):
            ax.add_patch(mp.Circle((cx + sx*q, cy + sy*q), 0.2, color=BAYER_COLORS["G"], alpha=0.75))
    label(ax, cx + q + 0.3, cy - 0.3, "R - B", fontsize=7.5, ha="left", color="#b04a9a")
    label(ax, cx + q + 0.3, cy + q + 0.1, "G - (R+B)/2", fontsize=7.5, ha="left", color=BAYER_COLORS["G"])
    label(ax, cx, cy - q - 0.45, "frequency plane: Nyquist square 1/2p", fontsize=8)
    _finish(ax, (-0.2, 9.2), (-0.7, 3.3), title)


def olpf_plates(ax, title=None):
    """Sketch of a birefringent optical low pass filter (notebook 610, the sensor): the
    first plate splits a ray into an ordinary ray and an extraordinary ray
    displaced by d; a quarter wave plate turns both linear polarizations
    into circular ones, so that the second plate, its optic axis turned by
    90 degrees, splits each again: four spots on a square of side d.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    plates = ((0.0, 1.0, "plate 1:\nsplit in y"), (1.4, 0.35, "λ/4"), (2.15, 1.0, "plate 2:\nsplit in x"))
    for z, w, txt in plates:
        ax.add_patch(mp.Rectangle((z, -0.9), w, 2.1, facecolor=GLASS, edgecolor=EDGE, lw=0.8))
        label(ax, z + w/2, -1.25, txt, fontsize=8, va="top")
    for k in range(4):
        ax.plot([0.15 + 0.2*k, 0.35 + 0.2*k], [0.85, 1.05], color=EDGE, lw=0.6)
    label(ax, 0.5, 1.35, "optic axis at 45°", fontsize=7.5)
    ax.plot([2.65], [1.0], "o", mfc="none", mec=EDGE, ms=7)
    ax.plot([2.65], [1.0], ".", color=EDGE, ms=3)
    ax.plot([-1.0, 0.0], [0.0, 0.0], color=ILLUMINATION, lw=1.6)
    ax.plot([0.0, 1.0, 3.15, 4.0], [0.0, 0.0, 0.0, 0.0], color=ILLUMINATION, lw=1.4)
    ax.plot([0.0, 1.0, 3.15, 4.0], [0.0, 0.55, 0.55, 0.55], color=STRAY, lw=1.4)
    label(ax, 4.1, 0.0, "o", fontsize=8, ha="left", color=ILLUMINATION)
    label(ax, 4.1, 0.55, "e", fontsize=8, ha="left", color=STRAY)
    arrow(ax, 3.75, 0.0, 3.75, 0.55, style="<->", color="0.3")
    label(ax, 3.6, 0.28, "d", fontsize=8, ha="right")
    # front view of the four spots
    cx, cy, d = 5.6, 0.0, 0.55
    ax.add_patch(mp.Rectangle((cx - 0.5, cy - 0.5), 1.6, 1.6, facecolor="0.97", edgecolor="0.6", lw=0.6))
    for dx in (0, d):
        for dy in (0, d):
            ax.add_patch(mp.Circle((cx + dx, cy + dy), 0.12, color=GHOST_COLOR, alpha=0.85))
    label(ax, cx + 0.3, cy - 0.8, "four spots, 1/4 each", fontsize=8)
    _finish(ax, (-1.1, 7.0), (-1.9, 1.6), title)


def microlens_pixels(ax, title=None):
    """Sketch of pixels with microlenses (notebook 610, the sensor): each microlens images
    the exit pupil of the camera lens onto the photodiode below the colour
    filter. For light from the centre of the frame (left) the image lands
    on the photodiode; for a large chief ray angle (right) it walks off,
    the pixel loses light and some of it reaches the neighbour (crosstalk).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    cols = ("G", "R", "G", "R")
    for k, c in enumerate(cols):
        x0 = 2.0*k
        ax.add_patch(mp.Rectangle((x0, 0.0), 2.0, 0.35, facecolor=BAYER_COLORS[c], alpha=0.6,
                                  edgecolor="white", lw=0.5))
        th = np.linspace(0, np.pi, 50)
        ax.fill(x0 + 1.0 + 1.0*np.cos(th), 0.35 + 0.45*np.sin(th), facecolor=GLASS, edgecolor=EDGE,
                lw=0.8)
        ax.add_patch(mp.Rectangle((x0, -3.0), 2.0, 3.0, facecolor="#eef3f7", edgecolor="none"))
        ax.add_patch(mp.Rectangle((x0 + 0.5, -3.3), 1.0, 0.3, facecolor="0.3", edgecolor="none"))
        for y in (-1.0, -2.0):
            ax.add_patch(mp.Rectangle((x0 - 0.15, y), 0.3, 0.15, facecolor="0.65", edgecolor="none"))
    label(ax, 8.2, -3.15, "photodiodes", fontsize=8, ha="left")
    label(ax, 8.2, 0.2, "colour filters", fontsize=8, ha="left")
    label(ax, 8.2, 0.85, "microlenses", fontsize=8, ha="left")
    label(ax, 8.2, -1.5, "metal wiring", fontsize=8, ha="left")
    # on axis: converge onto the photodiode of pixel 0
    for x in (0.25, 1.0, 1.75):
        ax.plot([x, x, 1.0 + 0.4*(x - 1.0)], [1.9, 0.5, -3.0], color=ILLUMINATION, lw=1.0)
    # oblique: chief ray angle, focus walks off towards the neighbour
    sh = 1.0
    for x in (4.25, 5.0, 5.75):
        ax.plot([x - 0.8, x, 5.0 + sh + 0.4*(x - 5.0)], [1.9, 0.5, -3.0], color=STRAY, lw=1.0)
    label(ax, 1.0, 2.2, "centre of frame", fontsize=8)
    label(ax, 4.6, 2.2, "large chief ray angle", fontsize=8, color=STRAY)
    _finish(ax, (-0.3, 10.6), (-3.6, 2.5), title)


FOCUS_COLOR = "#5aa469"


def depth_of_field(ax, title=None):
    """Sketch of the depth of field (notebook 614, depth of field and tilt-shift): a lens focused on a point
    images a nearer point behind the sensor and a farther point in front of
    it; on the sensor both are disks. As long as the disks are smaller than
    the acceptable circle of confusion c, the points look sharp.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    zl, zs, D = 0.0, 3.0, 0.7
    lens(ax, zl, 0.85, thickness=0.25)
    detector(ax, zs, 0.75, text="sensor", text_y=-1.05)
    for zo, zi, col, txt in ((-5.0, 3.0, "0.3", "focused"), (-3.4, 3.65, STRAY, "near"),
                             (-7.5, 2.55, IMAGING, "far")):
        for y in (D, -D):
            ax.plot([zo, zl, zi], [0.0, y, 0.0], color=col, lw=1.0, alpha=0.9)
            if zi > zs:
                pass
            else:
                ax.plot([zi, zs], [0.0, -y*(zs - zi)/(zi - zl)], color=col, lw=1.0, alpha=0.9)
        ax.plot([zo], [0.0], "o", color=col, ms=4)
        label(ax, zo, 0.25, txt, fontsize=8, color=col)
    arrow(ax, -3.4, -1.1, -7.5, -1.1, style="<->", color=FOCUS_COLOR)
    label(ax, -5.45, -1.35, "depth of field", fontsize=8, color=FOCUS_COLOR)
    arrow(ax, zs + 0.35, -0.12, zs + 0.35, 0.12, style="<->", color="0.3")
    label(ax, zs + 0.5, 0.0, "c", fontsize=9, ha="left")
    _finish(ax, (-8.0, 4.4), (-1.6, 1.2), title)


def defocus_and_diffraction(ax, title=None):
    """Sketch of the optimum aperture (notebook 614, depth of field and tilt-shift): a point a little out of
    focus gives a geometric blur that shrinks as the aperture closes (the
    cone narrows), while the Airy disk of diffraction grows; their sum is
    smallest where the two are about equal.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    for z0, D, txt in ((0.0, 0.8, "wide open: large blur,\nsmall Airy disk"),
                       (5.2, 0.25, "stopped down: small blur,\nlarge Airy disk")):
        lens(ax, z0, 0.9, thickness=0.22)
        stop(ax, z0 + 0.3, 0.9, openings=((0.0, D),))
        zf, zs = z0 + 3.0, z0 + 3.6
        for y in (D, -D):
            ax.plot([z0 + 0.3, zf, zs], [y, 0.0, -y*0.6/2.7], color=ILLUMINATION, lw=1.0)
        detector(ax, zs, 0.6)
        ax.add_patch(mp.Ellipse((zs + 0.25, 0.0), 0.08, 2*D*0.6/2.7, color=ILLUMINATION, alpha=0.8))
        a = 0.05/D
        ax.add_patch(mp.Ellipse((zs + 0.42, 0.0), 0.08, 2*a, color=STRAY, alpha=0.8))
        label(ax, z0 + 1.7, 1.15, txt, fontsize=8)
    label(ax, 9.25, -0.85, "geometric blur", fontsize=7.5, color=ILLUMINATION, ha="right")
    label(ax, 9.25, -1.05, "Airy disk", fontsize=7.5, color=STRAY, ha="right")
    _finish(ax, (-0.6, 9.6), (-1.25, 1.55), title)


def scheimpflug_hinge(ax, title=None):
    """Sketch of a tilted lens (notebook 614, depth of field and tilt-shift), side view: the sensor plane,
    the lens plane and the plane of sharp focus meet in one line (the
    Scheimpflug line); the plane of focus also passes through the hinge
    line, where the front focal plane of the lens meets the plane through
    the lens parallel to the sensor, J = f/sin(tilt) below the lens.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    tilt = np.radians(25.0)
    f, v = 1.6, 1.9
    n = np.array([np.sin(tilt), np.cos(tilt)])          # (y, z) of the lens axis
    lp = np.array([np.cos(tilt), -np.sin(tilt)])        # along the lens plane (y, z)
    J = f/np.sin(tilt)
    yS = -v/np.tan(tilt)
    ax.plot([v, v], [yS - 0.4, 1.4], color="0.25", lw=2.2)
    label(ax, v + 0.15, 1.25, "sensor", fontsize=8, ha="left")
    t = np.array([-(abs(yS) + 0.5)/np.cos(tilt), 1.5])
    ax.plot(t*lp[1], t*lp[0], color=EDGE, lw=0.9, ls="--")
    ax.add_patch(_patches().Ellipse((0, 0), 0.22, 1.9, angle=np.degrees(tilt), facecolor=GLASS,
                                    edgecolor=EDGE, lw=1))
    label(ax, -0.75, 1.55, "lens plane", fontsize=8, color=EDGE, ha="right")
    c0 = -f*n
    t2 = np.array([-(J + 0.6)/np.cos(tilt), 1.6])
    ax.plot(c0[1] + t2*lp[1], c0[0] + t2*lp[0], color=ILLUMINATION, lw=1.0, ls=":")
    label(ax, -2.6, 1.05, "front focal plane", fontsize=8, color=ILLUMINATION, ha="right")
    ax.plot([0, 0], [-J - 0.5, 1.4], color="0.6", lw=0.8, ls="-.")
    label(ax, 0.15, 1.75, "parallel to the sensor", fontsize=8, color="0.45", ha="left")
    zz = np.array([-10.0, v])
    yy = -J + (yS + J)/v*zz
    ax.plot(zz, yy, color=FOCUS_COLOR, lw=2)
    label(ax, -7.5, -J + (yS + J)/v*(-7.5) + 0.35, "plane of sharp focus", fontsize=8.5, color=FOCUS_COLOR)
    ax.plot([0], [-J], "o", color="k", ms=5)
    label(ax, -0.2, -J - 0.4, "hinge line", fontsize=8, ha="right")
    ax.plot([v], [yS], "o", color="k", ms=5)
    label(ax, v + 0.2, yS - 0.15, "Scheimpflug line", fontsize=8, ha="left")
    arrow(ax, 0.3, 0.0, 0.3, -J, style="<->", color="0.3")
    label(ax, 0.45, -J/2 - 0.3, "J = f/sin(tilt)", fontsize=8, ha="left")
    _finish(ax, (-10.3, 4.6), (yS - 0.8, 2.0), title)


def dof_wedge(ax, title=None):
    """Sketch of the depth of field of a tilted lens (notebook 614, depth of field and tilt-shift): the near
    and far limits are planes through the hinge line too, so that the zone
    of sharp focus is a wedge, about J high above and below the plane of
    focus at the hyperfocal distance H; tall objects near the camera leave
    it.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    J, H, h = 1.0, 6.0, 1.0
    ax.plot([0.3, 0.3], [-0.35, 0.35], color="0.25", lw=2.0)
    ax.add_patch(mp.Ellipse((0.0, 0.0), 0.12, 0.6, angle=-8, facecolor=GLASS, edgecolor=EDGE))
    z = np.array([0.0, -11.0])
    ax.fill_between(z, -h + J/H*z, -h - J/H*z, color=FOCUS_COLOR, alpha=0.18, lw=0)
    ax.plot(z, -h + 0*z, color=FOCUS_COLOR, lw=2)
    ax.plot(z, -h - J/H*z, color=FOCUS_COLOR, lw=0.8, ls="--")
    ax.plot(z, -h + J/H*z, color=FOCUS_COLOR, lw=0.8, ls="--")
    ax.plot([-11.5, 0.6], [-h, -h], color="0.35", lw=0.8)
    ax.plot([0], [-h], "o", color="k", ms=4)
    label(ax, 0.2, -h - 0.25, "hinge", fontsize=8, ha="left")
    arrow(ax, -H, -h, -H, -h + J, style="<->", color="0.3")
    label(ax, -H + 0.15, -h + 0.5, "J", fontsize=9, ha="left")
    ax.plot([-H, -H], [-h - 0.05, -h - 1.25], color="0.6", lw=0.6, ls=":")
    label(ax, -H, -h - 1.45, "hyperfocal distance H", fontsize=8)
    for zp, hp in ((-2.0, 1.5), (-8.5, 1.5)):
        ax.add_patch(mp.Rectangle((zp - 0.1, -h), 0.2, hp, facecolor=STRAY, alpha=0.75, edgecolor="none"))
    label(ax, -2.0, -h + 1.75, "top of a near post\nleaves the wedge", fontsize=7.5, color=STRAY)
    label(ax, -10.5, -h + 0.35, "ground in focus", fontsize=8, color=FOCUS_COLOR, ha="left")
    _finish(ax, (-11.8, 1.2), (-h - 1.8, 1.0), title)


VIEW_COLORS = ("#d62728", "#5aa469", "#2a7ab9")


def _plenoptic_parts(ax, n_lenslets=5, h=1.0, z_mla=2.0, gap=0.5, labels=True):
    """Main lens, microlens array and sensor of the plenoptic sketches;
    returns the lenslet centres."""

    lens(ax, 0.0, 0.85, thickness=0.18)
    centres = lenslet_array(ax, z_mla, h, n_lenslets)
    zs = z_mla + gap
    ax.plot([zs, zs], [-h, h], color="0.3", lw=2.5, solid_capstyle="butt")
    if labels:
        label(ax, 0.0, -1.1, "main lens", fontsize=8)
        label(ax, z_mla, h + 0.15, "microlenses", fontsize=8)
        label(ax, zs + 0.1, -h - 0.2, "sensor", fontsize=8, ha="left")
    return centres


def _plenoptic_ray(ax, zo, yo, u, f, z_mla, gap, centres, color, lw=1.0, ls="-", pixel=True):
    """Ray from an object point (zo, yo) through the main lens (focal length
    f, at z = 0) at the height u, to the microlens array and the sensor;
    marks the pixel it lands on. Returns (x on the array, x on the sensor)."""

    so = -zo
    vi = 1/(1/f - 1/so)
    yi = -yo*vi/so
    x = u + (yi - u)*z_mla/vi
    pitch = centres[1] - centres[0]
    c = centres[np.argmin(np.abs(centres - x))]
    xs = c + gap*(x - u)/z_mla
    ax.plot([zo, 0.0, z_mla, z_mla + gap], [yo, u, x, xs], color=color, lw=lw, ls=ls, alpha=0.9)
    if pixel:
        ax.add_patch(_patches().Rectangle((z_mla + gap + 0.02, xs - pitch/8), 0.12, pitch/4,
                                          facecolor=color, edgecolor="none", zorder=4))
    return x, xs


def plenoptic_camera(ax, title=None):
    """Sketch of a plenoptic camera (notebook 616, light field camera): a microlens array in the
    image plane of the main lens and a sensor one microlens focal length
    behind it. Light from an object point in focus meets on one microlens,
    which spreads it over the pixels behind it by direction: each pixel
    sees one part of the main lens aperture (reversed). The microlens
    gives the position x, the pixel under it the aperture position u.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f, z_mla, gap = 1/(1/3.2 + 1/2.0), 2.0, 0.5
    centres = _plenoptic_parts(ax, z_mla=z_mla, gap=gap)
    for u, col in zip((0.75, 0.0, -0.75), VIEW_COLORS):
        _plenoptic_ray(ax, -3.2, 0.0, u, f, z_mla, gap, centres, col)
    ax.plot([-3.2], [0.0], "o", color="k", ms=4)
    label(ax, -3.2, 0.3, "object point\nin focus", fontsize=8)
    label(ax, 0.12, 0.85, "u", fontsize=9, ha="left", color=VIEW_COLORS[0])
    label(ax, z_mla + gap + 0.35, 0.0, "one pixel for each\npart of the aperture", fontsize=8,
          ha="left")
    label(ax, z_mla - 0.15, 0.62, "x", fontsize=9, ha="right")
    _finish(ax, (-3.7, 4.3), (-1.3, 1.3), title)


def subaperture_parallax(ax, title=None):
    """Sketch of sub-aperture views (notebook 616, light field camera): the pixels at the same
    place under every microlens see the scene through the same part of
    the aperture, they form one view. A point in focus (grey) is seen by
    all views on the same microlens; a point out of focus (here a near
    one, imaged behind the microlenses) lands on different microlenses in
    the views through the top and the bottom of the aperture: parallax.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f, z_mla, gap = 1/(1/3.2 + 1/2.0), 2.0, 0.5
    centres = _plenoptic_parts(ax, z_mla=z_mla, gap=gap)
    for u in (0.75, -0.75):
        _plenoptic_ray(ax, -3.2, 0.6, u, f, z_mla, gap, centres, "0.6", lw=0.9, pixel=False)
    ax.plot([-3.2], [0.6], "o", color="0.45", ms=4)
    label(ax, -3.2, 0.85, "in focus", fontsize=8, color="0.45")
    for u, col in zip((0.75, -0.75), (VIEW_COLORS[0], VIEW_COLORS[2])):
        _plenoptic_ray(ax, -2.0, 0.0, u, f, z_mla, gap, centres, col)
    ax.plot([-2.0], [0.0], "o", color="k", ms=4)
    label(ax, -2.0, -0.3, "near point", fontsize=8)
    label(ax, z_mla + gap + 0.3, 0.45, "view through the\ntop of the aperture", fontsize=7.5,
          ha="left", color=VIEW_COLORS[0])
    label(ax, z_mla + gap + 0.3, -0.45, "view through the\nbottom of the aperture", fontsize=7.5,
          ha="left", color=VIEW_COLORS[2])
    _finish(ax, (-3.7, 4.6), (-1.3, 1.3), title)


def light_field_refocus(ax, title=None):
    """Sketch of refocusing (notebook 616, light field camera): a far point is imaged in front of
    the microlenses; its rays meet in a virtual image plane and spread
    over several microlenses. Adding up the pixels that these rays reach,
    one from each view at a shifted position, gives the photograph a
    sensor in the virtual plane would have taken: shift and add.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f, z_mla, gap = 1/(1/3.2 + 1/2.0), 2.0, 0.5
    centres = _plenoptic_parts(ax, z_mla=z_mla, gap=gap)
    zo = -8.0
    vi = 1/(1/f - 1/(-zo))
    for u, col in zip((0.75, 0.0, -0.75), VIEW_COLORS):
        _plenoptic_ray(ax, zo, 0.0, u, f, z_mla, gap, centres, col)
    ax.plot([zo], [0.0], "o", color="k", ms=4)
    label(ax, zo, 0.3, "far point", fontsize=8)
    ax.plot([vi, vi], [-0.8, 0.8], color=FOCUS_COLOR, lw=1.5, ls="--")
    label(ax, vi, -1.05, "virtual\nsensor", fontsize=8, color=FOCUS_COLOR)
    label(ax, z_mla + gap + 0.3, 0.0, "add these pixels:\nthe same point\nin every view",
          fontsize=8, ha="left")
    _finish(ax, (-8.5, 4.4), (-1.3, 1.4), title)


def plenoptic_tradeoff(ax, title=None):
    """Sketch of the trade-off of a plenoptic camera (notebook 616, light field camera): the same
    sensor behind few large microlenses (many directions, few positions)
    or many small ones (many positions, few directions).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    h = 1.0
    for z0, n_l, txt in ((0.0, 3, "3 microlenses x 9 pixels:\nfew positions, many directions"),
                         (3.2, 9, "9 microlenses x 3 pixels:\nmany positions, few directions")):
        centres = lenslet_array(ax, z0, h, n_l)
        n_p = 27//n_l
        q = 2*h/27
        for k in range(27):
            ax.add_patch(mp.Rectangle((z0 + 0.5, -h + k*q), 0.15, q, facecolor=VIEW_COLORS[(k % n_p)*3//n_p],
                                      alpha=0.25 + 0.5*((k % n_p) + 0.5)/n_p, edgecolor="white",
                                      lw=0.4))
        p = 2*h/n_l
        for c in centres:
            ax.plot([z0 + 0.04, z0 + 0.5], [c, c - p/2], color="0.6", lw=0.5)
            ax.plot([z0 + 0.04, z0 + 0.5], [c, c + p/2], color="0.6", lw=0.5)
        label(ax, z0 + 0.3, -h - 0.35, txt, fontsize=7.5, va="top")
    _finish(ax, (-1.2, 4.6), (-2.0, 1.2), title)


STAR_COLOR = "#e0a000"
PLANET_COLOR = "#2a7ab9"


def coronagraph_layout(ax, mask="lyot", dm=False, title=None):
    """Sketch of a Lyot-style coronagraph (notebook 904, coronagraphs).

    The telescope (drawn as a lens, its aperture is the entrance pupil)
    focuses the star onto a focal plane mask; a second lens images the pupil
    onto the Lyot stop, and a third lens forms the final image. The mask
    takes the core of the star image out (an occulting disk) or turns it
    into a field that the second lens sends to the rim of the pupil image
    (a vortex); the Lyot stop, slightly smaller than the pupil image,
    blocks this light at the rim. The planet (blue) is focused beside the
    mask and passes.

    Parameters
    ----------
    ax : matplotlib Axes
    mask : str, optional
        "lyot" (an occulting disk) or "vortex" (a spiral phase mask).
    dm : bool, optional
        Draw a deformable mirror in front of the telescope (in a pupil
        plane), as used for the dark hole.
    title : str, optional
    """

    f1, f2, f3 = 3.0, 1.5, 1.5
    z1, zm = 0.0, 3.0
    z2 = zm + f2
    zl = z2 + 1/(1/f2 - 1/(z2 - z1))           # image of the entrance pupil
    z3 = zl + 0.75
    zd = z3 + f3
    lenses = [(z1, f1), (z2, f2), (z3, f3)]
    h = 0.9
    z0 = -1.6
    # the star: on axis, stopped at the mask
    zt, yt = paraxial_ray(lenses[:1], z0, h, 0.0, zm)
    zb, yb = paraxial_ray(lenses[:1], z0, -h, 0.0, zm)
    band(ax, zt, yt, zb, yb, color=STAR_COLOR, alpha=0.25)
    # the planet: off axis, focused beside the mask, passes the Lyot stop
    u0 = 0.075
    zt, yt = paraxial_ray(lenses, z0, 0.62*h - u0*(z1 - z0), u0, zd)
    zb, yb = paraxial_ray(lenses, z0, -0.62*h - u0*(z1 - z0), u0, zd)
    band(ax, zt, yt, zb, yb, color=PLANET_COLOR, alpha=0.18)
    # starlight sent to the rim of the pupil image, blocked by the Lyot stop
    r_img = h*f2/f1
    for sgn in (1, -1):
        for d in (0.0, 0.06):
            y_end = sgn*(r_img + d)
            ax.plot([zm, z2, zl], [0.0, y_end, y_end], color=STRAY, lw=0.9,
                    ls="--", zorder=2)
    lens(ax, z1, 1.05*h, text="telescope\n(entrance pupil)")
    lens(ax, z2, 0.75, text="collimator")
    lens(ax, z3, 0.75, text="camera\nlens")
    if mask == "vortex":
        _spiral_plate(ax, zm - 0.07, 0.35, step=0.14, base=0.04, text="vortex\nphase mask",
                      text_y=-0.62)
    else:
        ax.add_patch(_patches().Rectangle((zm - 0.04, -0.09), 0.08, 0.18, facecolor="k",
                                          edgecolor="none", zorder=5))
        plane(ax, zm, 0.55)
        label(ax, zm, -0.62, "occulting\ndisk", fontsize=9, va="top")
    stop(ax, zl, 0.75, openings=((0, 0.8*r_img),), width=0.06, text="Lyot stop\n(pupil image)",
         text_y=-0.85)
    detector(ax, zd, 0.5, text="final\nimage", width=0.08)
    if dm:
        zdm = -1.05
        yy = np.linspace(-h, h, 41)
        ax.plot(zdm + 0.04*np.sin(9*yy), yy, color="0.25", lw=2.2, zorder=4)
        label(ax, zdm + 0.3, 1.2*h, "deformable mirror", fontsize=8.5, ha="left", va="bottom")
    label(ax, z0 + 0.1, 1.1*h, "star (on axis)", fontsize=8, ha="left", color="#9a6d00")
    label(ax, z0 + 0.1, -1.1*h - 0.05, "planet (off axis)", fontsize=8, ha="left",
          color=PLANET_COLOR)
    label(ax, zl + 0.05, r_img + 0.38, "starlight at the\nrim of the pupil", fontsize=7.5,
          color=STRAY, va="bottom")
    _finish(ax, (z0 - 0.1, zd + 0.4), (-1.6, 1.45), title)


def _mirror_arc(ax, z_vertex, R, y0, y1, color="0.25", lw=3.0, zorder=4):
    """Draw a spherical mirror between the heights y0 and y1 (radius as in
    sphere(): the centre is at z_vertex + R)."""

    yy = np.linspace(y0, y1, 41)
    ax.plot(z_vertex + R - np.sign(R)*np.sqrt(R**2 - yy**2), yy, color=color, lw=lw,
            zorder=zorder)


def _sag(z_vertex, R, y):
    return z_vertex + R - np.sign(R)*np.sqrt(R**2 - y**2)


def telescope_layout(ax, kind="cassegrain", title=None):
    """Sketch of a reflecting telescope (notebook 900, telescope zoo).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : str, optional
        "newtonian": a paraboloid primary and a flat diagonal that sends the
        focus to the side of the tube; "cassegrain": a concave primary with a
        central hole and a convex secondary in front of its focus (classical
        Cassegrain and Ritchey-Chrétien differ only in the conic constants);
        "schmidt": a spherical mirror with an aspheric corrector plate at its
        centre of curvature, on and off axis beams, and the curved focal
        surface (a sphere concentric with the mirror).
    title : str, optional
    """

    h = 1.0
    if kind == "newtonian":
        f = 4.0
        zp = f
        zf = zp - f
        zd = zf + 1.6                     # diagonal, focus sent up to (zd, zd - zf)
        focus = (zd, zd - zf)
        for y in np.linspace(-0.85*h, 0.85*h, 5):
            z_m = zp + y**2/(4*f)
            ax.plot([-0.6, z_m], [y, y], color=STAR_COLOR, lw=1.0, zorder=2)
            # towards the axial focus until the diagonal y = -(z - zd)
            t = (zd - z_m - y)/((zf - z_m) - y)
            zq, yq = z_m + t*(zf - z_m), y - t*y
            ax.plot([z_m, zq, focus[0]], [y, yq, focus[1]], color=STAR_COLOR, lw=1.0, zorder=2)
        yy = np.linspace(-h, h, 41)
        ax.plot(zp + yy**2/(4*f), yy, color="0.25", lw=3, zorder=4)
        mirror(ax, zd, 0.0, 1.0, -np.pi/4)
        ax.plot([-0.6, zp + 0.3], [h + 0.05, h + 0.05], color="0.6", lw=1)
        ax.plot([-0.6, zp + 0.3], [-h - 0.05, -h - 0.05], color="0.6", lw=1)
        ax.plot([focus[0] - 0.25, focus[0] + 0.25], [focus[1], focus[1]], color="0.35", lw=3)
        label(ax, zp + 0.1, -h - 0.25, "paraboloid\nprimary", fontsize=9, va="top")
        label(ax, zd + 0.35, -0.35, "flat\ndiagonal", fontsize=9, ha="left")
        label(ax, focus[0] + 0.35, focus[1], "focus", fontsize=9, ha="left")
        _finish(ax, (-0.8, zp + 0.6), (-1.6, focus[1] + 0.4), title)
    elif kind == "cassegrain":
        f1, m, b = 3.0, 3.0, 0.7
        p = (f1 + b)/(m + 1)
        d = f1 - p
        q = d + b
        R2 = 2*p*q/(q - p)
        zp, zs = d, 0.0
        zf = zp + b
        hs = 1.05*h*p/f1
        hole = 0.18
        for y in (-0.9, -0.62, -0.38, 0.38, 0.62, 0.9):
            z_m = _sag(zp, -2*f1, y)
            ys = y*p/f1
            z_s = _sag(zs, -R2, ys)
            ax.plot([-1.0, z_m], [y, y], color=STAR_COLOR, lw=1.0, zorder=2)
            ax.plot([z_m, z_s, zf], [y, ys, 0.0], color=STAR_COLOR, lw=1.0, zorder=2)
        _mirror_arc(ax, zp, -2*f1, hole, h)
        _mirror_arc(ax, zp, -2*f1, -h, -hole)
        _mirror_arc(ax, zs, -R2, -hs, hs)
        ax.add_patch(_patches().Rectangle((zs - 0.25, -0.03), 0.22, 0.06, facecolor="0.5",
                                          edgecolor="none", zorder=3))
        ax.plot([zf, zf], [-0.25, 0.25], color="0.35", lw=3)
        label(ax, zp, -h - 0.2, "concave primary\n(hole in the centre, the stop)", fontsize=9,
              va="top")
        label(ax, zs, -0.6, "convex\nsecondary", fontsize=9, va="top")
        label(ax, zf, 0.4, "focus", fontsize=9, va="bottom")
        arrow(ax, zp, -0.12, zf, -0.12, text="b", text_pos=((zp + zf)/2, -0.22), fontsize=8,
              style="<->")
        arrow(ax, zs, 0.75, zp, 0.75, text="d", text_pos=((zs + zp)/2, 0.84), fontsize=8,
              style="<->", color="0.45")
        label(ax, -0.9, 1.25, "classical Cassegrain: paraboloid + hyperboloid;\n"
              "Ritchey-Chrétien: two hyperboloids (no coma)", fontsize=8, ha="left",
              va="bottom")
        _finish(ax, (-1.1, zf + 0.5), (-1.6, 1.75), title)
    elif kind == "schmidt":
        f = 2.0
        R = 2*f
        hm = 1.6
        theta = np.radians(7.0)
        for th, color, alpha in ((0.0, STAR_COLOR, 1.0), (theta, PLANET_COLOR, 1.0)):
            fz, fy = f*np.cos(th), f*np.sin(th)
            for y0 in np.linspace(-0.85*h, 0.85*h, 5):
                # ray through the plate at height y0 with the slope tan(th)
                k = np.tan(th)
                # intersection with the sphere z^2 + y^2 = R^2 (centre at the plate)
                a2 = 1 + k**2
                bq = 2*y0*k
                c = y0**2 - R**2
                z_m = (-bq + np.sqrt(bq**2 - 4*a2*c))/(2*a2)
                y_m = y0 + k*z_m
                z0 = -1.0
                ax.plot([z0, z_m], [y0 + k*z0, y_m], color=color, lw=0.9, zorder=2, alpha=alpha)
                ax.plot([z_m, fz], [y_m, fy], color=color, lw=0.9, zorder=2, alpha=alpha)
        _mirror_arc(ax, R, -R, -hm, hm)
        # corrector plate (profile exaggerated): thickness ~ r^4 - 1.5 r^2 + const
        yy = np.linspace(-h, h, 61)
        r = yy/h
        t = 0.05 + 0.12*(r**4 - 1.5*r**2 + 0.5625)
        pts = np.r_[np.c_[-t, yy], [[0.04, h], [0.04, -h]]]
        ax.add_patch(_patches().Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1,
                                        zorder=3))
        # curved focal surface, concentric with the mirror
        a = np.linspace(-0.3, 0.3, 41)
        ax.plot(f*np.cos(a), f*np.sin(a), color="0.35", lw=2.5, zorder=4)
        ax.plot([0, R], [0, 0], color="0.6", lw=0.6, ls=":", zorder=1)
        label(ax, 0.0, -h - 0.15, "aspheric\ncorrector plate\n(the stop)", fontsize=9, va="top")
        label(ax, R - 0.1, -hm - 0.12, "spherical\nmirror", fontsize=9, va="top")
        label(ax, f - 0.05, -0.75, "curved focal\nsurface (radius f)", fontsize=8.5, va="top")
        label(ax, 0.3, -0.04, "centre of\ncurvature", fontsize=7, ha="left", va="top",
              color="0.4")
        _finish(ax, (-1.1, R + 0.3), (-2.1, 1.75), title)
    else:
        raise ValueError("kind must be 'newtonian', 'cassegrain' or 'schmidt'")


def segment_phasing_layout(ax, method="dfs", title=None):
    """Sketch of the phasing of a segmented telescope (notebook 901, segmented mirrors).

    The segmented primary is drawn as a lens made of segments (one of them
    displaced: a piston error). A collimator forms an image of the pupil.

    Parameters
    ----------
    ax : matplotlib Axes
    method : str, optional
        "dfs": a mask in the pupil image selects two segments across the
        step, a grism disperses their image perpendicular to the baseline
        and the detector records fringes whose number across the spectrum
        is the piston in wavelengths. "pr": weak lenses of known defocus
        are put into the beam in turn and the detector records defocused
        images, from which phase retrieval finds the pupil phase.
    title : str, optional
    """

    mp = _patches()
    h = 1.0
    f1 = 3.0
    zf = f1
    zc = zf + 1.0                       # collimator, f = 1
    fc = 1.0
    zp = zc + fc*(f1 + fc)/f1           # image of the primary
    zcam, fcam = zp + 1.0, 1.2
    zd = zcam + fcam
    lenses = [(0.0, f1), (zc, fc), (zcam, fcam)]
    if method == "dfs":
        zt, yt = paraxial_ray(lenses, -1.0, 0.9*h, 0.0, zp)
        zb, yb = paraxial_ray(lenses, -1.0, -0.9*h, 0.0, zp)
        band(ax, zt, yt, zb, yb, color=STAR_COLOR, alpha=0.18)
        for y0, y1 in ((0.55*0.9*h, 1.02*0.9*h), (-1.02*0.9*h, -0.55*0.9*h)):
            zt, yt = paraxial_ray(lenses, zp, -y1*fc/f1, 0.0, zd)
            zb, yb = paraxial_ray(lenses, zp, -y0*fc/f1, 0.0, zd)
            band(ax, zt, yt, zb, yb, color=STAR_COLOR, alpha=0.3)
    else:
        zt, yt = paraxial_ray(lenses, -1.0, 0.9*h, 0.0, zd)
        zb, yb = paraxial_ray(lenses, -1.0, -0.9*h, 0.0, zd)
        band(ax, zt, yt, zb, yb, color=STAR_COLOR, alpha=0.18)
    # segmented primary: five segments, the top one pistoned
    edges = np.linspace(-h, h, 6)
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        dz = 0.12 if k == 4 else 0.0
        ax.add_patch(mp.Rectangle((-0.06 + dz, a + 0.02), 0.12, b - a - 0.04, facecolor=GLASS,
                                  edgecolor=EDGE, lw=1, zorder=3))
    arrow(ax, -0.25, 0.8, -0.13, 0.8, style="-|>", color=STRAY)
    label(ax, -0.3, 1.25, "segmented primary\n(one segment pistoned)", fontsize=8.5)
    plane(ax, zf, 0.35)
    label(ax, zf, -0.5, "focus", fontsize=8, va="top")
    lens(ax, zc, 0.75, text="collimator")
    r_img = 0.9*h*fc/f1
    if method == "dfs":
        stop(ax, zp, 0.6, openings=((0.55*r_img, 1.02*r_img),), width=0.05,
             text="pupil mask:\ntwo segments", text_y=-0.7)
        prism(ax, zp + 0.45, 0.4, width=0.22)
        label(ax, zp + 0.45, 0.5, "grism", fontsize=9, va="bottom")
        lens(ax, zcam, 0.5, text="camera")
        detector(ax, zd, 0.55, width=0.08)
        # dispersed fringes: wavelength up, position across
        yy = np.linspace(-0.55, 0.55, 80)
        xx = np.linspace(0, 0.9, 60)
        Xg, Yg = np.meshgrid(xx, yy)
        sig = 1/(1.4 + Yg)                       # wavenumber along the dispersion
        img = np.exp(-((Xg - 0.45)/0.3)**2)*(1 + np.cos(2*np.pi*(6*sig - 4*(Xg - 0.45))))
        ax.imshow(img, extent=(zd + 0.2, zd + 1.1, -0.55, 0.55), origin="lower", cmap="inferno",
                  aspect="auto", zorder=3)
        label(ax, zd + 0.65, -0.65, "dispersed fringes", fontsize=8, va="top")
        arrow(ax, zd + 1.22, -0.5, zd + 1.22, 0.5, style="-|>", text="λ", text_pos=(zd + 1.34, 0.0),
              fontsize=8)
        _finish(ax, (-1.1, zd + 1.5), (-1.25, 1.55), title)
    elif method == "pr":
        lens(ax, zp + 0.3, 0.45, text="weak lens\n(± defocus)", text_y=-0.6)
        lens(ax, zcam, 0.5, text="camera", text_y=0.75)
        detector(ax, zd, 0.55, width=0.08)
        t = np.linspace(0, 2*np.pi, 7)
        for k, (yc, r) in enumerate(((0.32, 0.2), (-0.32, 0.2))):
            ax.add_patch(mp.Circle((zd + 0.55, yc), r, facecolor="0.85", edgecolor="0.3", lw=0.8,
                                   zorder=3))
            ax.plot(zd + 0.55 + 0.12*np.cos(t + np.pi/6), yc + 0.12*np.sin(t + np.pi/6),
                    color="0.45", lw=0.6, zorder=4)
        label(ax, zd + 0.55, -0.65, "defocused\nimages", fontsize=8, va="top")
        _finish(ax, (-1.1, zd + 1.0), (-1.25, 1.55), title)
    else:
        raise ValueError("method must be 'dfs' or 'pr'")


def lensing_geometry(ax, ring=False, title=None):
    """Sketch of a thin gravitational lens (notebook 905, Einstein rings).

    The observer (left), the lens plane and the source plane; the rays of a
    point mass lens are bent in the lens plane by the angle alpha-hat and
    reach the observer from the image angles theta (two images, on both
    sides of the lens). The angles are exaggerated.

    Parameters
    ----------
    ax : matplotlib Axes
    ring : bool, optional
        Source exactly behind the lens: the rays arrive from a cone of half
        angle theta_E (drawn as two rays), the Einstein ring.
    title : str, optional
    """

    D_l, D_s = 4.0, 9.0
    D_ls = D_s - D_l
    tE = 0.17                                   # Einstein radius (rad, exaggerated)
    u = 0.0 if ring else 0.55
    beta = u*tE
    s = np.sqrt(u**2 + 4)
    thetas = [tE*(u + s)/2, tE*(u - s)/2]
    colors = [STAR_COLOR, "#c27c0e"]
    ax.plot([-0.4, D_s + 0.4], [0, 0], color="0.6", lw=0.7, ls=":")
    for th, col in zip(thetas, colors):
        y_l = th*D_l
        ax.plot([D_s, D_l, 0], [beta*D_s, y_l, 0], color=col, lw=1.4, zorder=3)
        # apparent direction, continued behind the lens plane
        ax.plot([D_l, D_s], [y_l, th*D_s], color=col, lw=0.9, ls="--", zorder=2)
        if not ring:
            point_source(ax, D_s, th*D_s, color=col, size=55)
    point_source(ax, D_s, beta*D_s, color="#e0a000", size=140)
    ax.plot([D_l], [0], "o", color="0.1", ms=9, zorder=4)
    plane(ax, D_l, 1.75)
    plane(ax, D_s, 1.75)
    ax.plot([0], [0], "o", color=PLANET_COLOR, ms=6, zorder=4)
    label(ax, -0.15, -0.25, "observer", fontsize=9, ha="center", va="top")
    label(ax, D_l, -1.95, "lens plane\n(mass M)", fontsize=9, va="top")
    label(ax, D_s, -1.95, "source plane", fontsize=9, va="top")
    # distances
    arrow(ax, 0, -1.25, D_l, -1.25, style="<->", text="$D_l$", text_pos=(D_l/2, -1.12), fontsize=9)
    arrow(ax, D_l, -1.25, D_s, -1.25, style="<->", text="$D_{ls}$", text_pos=(D_l + D_ls/2, -1.12),
          fontsize=9)
    arrow(ax, 0, -1.6, D_s, -1.6, style="<->", text="$D_s$", text_pos=(D_s/2, -1.47), fontsize=9)
    # angles at the observer
    t = np.linspace(0, thetas[0], 20)
    ax.plot(1.3*np.cos(t), 1.3*np.sin(t), color="0.3", lw=0.8)
    label(ax, 1.42, 0.5*thetas[0]*1.3 + 0.04, r"$\theta$", fontsize=10, ha="left")
    if not ring:
        t = np.linspace(0, beta, 20)
        ax.plot(2.2*np.cos(t), 2.2*np.sin(t), color="0.3", lw=0.8)
        ax.plot([0, D_s], [0, beta*D_s], color="0.5", lw=0.7, ls=":")
        label(ax, 2.32, 0.5*beta*2.2 + 0.02, r"$\beta$", fontsize=10, ha="left")
        label(ax, D_l + 0.25, thetas[0]*D_l + 0.12, r"$\hat\alpha$", fontsize=10, ha="left")
        label(ax, D_s + 0.25, thetas[0]*D_s, "image 1", fontsize=8, ha="left")
        label(ax, D_s + 0.25, thetas[1]*D_s, "image 2", fontsize=8, ha="left")
        label(ax, D_s + 0.25, beta*D_s, "source", fontsize=8, ha="left")
    else:
        label(ax, D_s + 0.25, tE*D_s, "ring of\nradius $\\theta_E$", fontsize=8, ha="left")
        label(ax, D_s + 0.25, 0.0, "source", fontsize=8, ha="left")
    _finish(ax, (-0.8, D_s + 1.4), (-2.4, 1.95), title)


def sine_herschel_conditions(ax, kind="sine", title=None):
    """Sketch of the sine condition or the Herschel condition (notebook 402, sine and Herschel conditions).

    A lens images the axial point P perfectly onto P'. kind="sine": the
    neighbouring point Q a small height eta above P is imaged onto Q' at
    eta' (inverted); along a ray at the angle U the optical path from Q
    differs from that from P by -n eta sin U, in the image by
    n' eta' sin U', and Q' is perfect for all rays only if
    n eta sin U = n' eta' sin U'. kind="herschel": Q lies a distance dz
    behind P on the axis; the path differences are n dz cos U and
    n' dz' cos U', and Q' stays perfect only if
    n dz sin^2(U/2) = n' dz' sin^2(U'/2).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"sine", "herschel"}, optional
    title : str, optional
    """

    if kind not in ("sine", "herschel"):
        raise ValueError("kind must be 'sine' or 'herschel'")
    z_p, z_l, z_pi = 0.0, 3.2, 7.0
    U, _Up = np.radians(26.0), np.radians(30.0)
    h_lens = z_l*np.tan(U)
    lens(ax, z_l, 1.6*h_lens, thickness=0.5)
    ax.plot([-0.9, z_pi + 0.9], [0, 0], color="0.6", lw=0.8, ls="-.", zorder=1)
    if kind == "sine":
        eta = 0.55
        q, qi = (z_p, eta), (z_pi, -eta*0.8)
    else:
        dz = 0.75
        q, qi = (z_p - dz, 0.0), (z_pi + dz*0.7, 0.0)
    # rays from P (blue) and Q (red) at the angle U, meeting the lens and converging to P', Q'
    for (z0, y0), (z1, y1), col in (((z_p, 0.0), (z_pi, 0.0), IMAGING), (q, qi, STRAY)):
        for sgn in (1, -1):
            yl = y0 + (z_l - z0)*np.tan(sgn*U)
            ax.plot([z0, z_l, z1], [y0, yl, y1], color=col, lw=1.1, zorder=2)
        ax.plot([z0, z_l, z1], [y0, y0, y1], color=col, lw=0.8, ls=":", zorder=2)
        ax.plot([z0, z1], [y0, y1], "o", color=col, ms=5, zorder=5)
    label(ax, z_p + 0.15, -0.28, "P", fontsize=10, color=IMAGING)
    label(ax, z_pi - 0.05, 0.3, "P′", fontsize=10, color=IMAGING)
    if kind == "sine":
        label(ax, q[0] - 0.3, q[1], "Q", fontsize=10, color=STRAY)
        label(ax, qi[0] + 0.3, qi[1], "Q′", fontsize=10, color=STRAY)
        # projection of PQ on the upper ray: eta sin U
        d = np.array([np.cos(U), np.sin(U)])
        foot = np.dot(np.array(q), d)*d
        ax.plot([q[0], foot[0]], [q[1], foot[1]], color="0.3", lw=0.8, ls="--")
        arrow(ax, -0.55, 0.0, -0.55, q[1], style="<|-|>", text="η", text_pos=(-0.8, q[1]/2),
              fontsize=10)
        label(ax, 0.6, 2.35, "path from Q shorter by n η sin U", fontsize=8, color="0.3")
        label(ax, (z_p + z_pi)/2, -2.9, "neighbour in the plane is sharp for all U:  "
              "n η sin U = n′ η′ sin U′  (Abbe's sine condition)", fontsize=9)
    else:
        label(ax, q[0], -0.3, "Q", fontsize=10, color=STRAY)
        label(ax, qi[0] + 0.05, -0.3, "Q′", fontsize=10, color=STRAY)
        arrow(ax, q[0], -0.62, z_p, -0.62, style="<|-|>", text="δz", text_pos=((q[0] + z_p)/2, -0.85),
              fontsize=10)
        arrow(ax, z_pi, -0.62, qi[0], -0.62, style="<|-|>", text="δz′",
              text_pos=((z_pi + qi[0])/2, -0.85), fontsize=10)
        label(ax, 0.6, 2.35, "path from Q longer by n δz cos U", fontsize=8, color="0.3")
        label(ax, (z_p + z_pi)/2, -2.9, "neighbour on the axis is sharp for all U:  "
              "n δz sin²(U/2) = n′ δz′ sin²(U′/2)  (Herschel)", fontsize=9)
    label(ax, 0.85, 0.16, "U", fontsize=9)
    label(ax, z_pi - 0.95, 0.2, "U′", fontsize=9)
    _finish(ax, (-1.4, z_pi + 1.4), (-3.1, 2.6), title)


def echelle_layout(ax, kind="instrument", title=None):
    """Sketch of an echelle spectrograph (notebook 914).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"instrument", "grooves"}, optional
        "instrument": slit, collimator, echelle, cross-disperser, camera and
        detector (unfolded, the echelle drawn in transmission), with the
        echellogram of stacked orders on the detector. "grooves": the
        right-angle grooves of an echelle in Littrow with the blaze angle
        theta_B, the period d, the facet width b = d cos(theta_B) and the
        step d sin(theta_B) along the beam.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "grooves":
        th = np.arctan(2.0)                             # R2
        d = 1.0
        n = 4
        pts = []
        for i in range(n):
            x0 = i*d
            pts += [(x0, 0.0), (x0 + d*np.cos(th)**2, -d*np.sin(th)*np.cos(th))]
        pts += [(n*d, 0.0), (n*d, -0.9), (0.0, -0.9)]
        ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor="#d9d9d9", edgecolor="0.3",
                                      lw=1.2, zorder=3))
        nrm = np.array([np.sin(th), np.cos(th)])
        ax.plot([-0.3, n*d + 0.3], [0.0, 0.0], color="0.6", lw=0.6, ls=":")       # grating plane
        # Littrow beam onto the facets: incident and returned along the facet normal
        for i in range(n):
            c = np.array([i*d + 0.5*d*np.cos(th)**2, -0.5*d*np.sin(th)*np.cos(th)])
            a = c + 1.9*nrm
            arrow(ax, a[0], a[1], c[0] + 0.05*nrm[0], c[1] + 0.05*nrm[1], color=ILLUMINATION,
                  lw=1.2, style="<|-|>")
        # grating normal and facet normal at facet 1
        c = np.array([d + 0.5*d*np.cos(th)**2, -0.5*d*np.sin(th)*np.cos(th)])
        ax.plot([c[0], c[0]], [c[1], c[1] + 1.3], color="0.4", lw=0.8, ls="--")
        t = np.linspace(0, th, 30)
        ax.plot(c[0] + 0.85*np.sin(t), c[1] + 0.85*np.cos(t), color="0.3", lw=0.8)
        label(ax, c[0] + 0.25, c[1] + 1.05, r"$\theta_B$", fontsize=10)
        label(ax, c[0] - 0.05, c[1] + 1.45, "grating\nnormal", fontsize=8, va="bottom")
        # period d
        arrow(ax, 2*d, 0.35, 3*d, 0.35, style="<->", text="$d$", text_pos=(2.5*d, 0.5),
              fontsize=10)
        ax.plot([2*d, 2*d], [0.0, 0.42], color="0.5", lw=0.6)
        ax.plot([3*d, 3*d], [0.0, 0.42], color="0.5", lw=0.6)
        # facet width b along the facet of groove 3
        p0 = np.array([3*d, 0.0])
        p1 = p0 + d*np.cos(th)*np.array([np.cos(th), -np.sin(th)])
        off = -0.28*nrm
        arrow(ax, *(p0 + off), *(p1 + off), style="<->")
        label(ax, p1[0] + off[0] + 0.1, p1[1] + off[1] - 0.12, r"facet $b = d\cos\theta_B$",
              fontsize=9, ha="left")
        label(ax, n*d + 0.2, 0.5, "light in and out\nalong the facet normal\n"
              "(Littrow): facets $d\\sin\\theta_B$ apart\nalong the beam,\n"
              r"$2 d \sin\theta_B = m\lambda$", fontsize=8, ha="left")
        _finish(ax, (-0.4, n*d + 2.6), (-1.1, 2.3), title)
        return
    if kind != "instrument":
        raise ValueError("kind must be 'instrument' or 'grooves'")
    h = 0.6
    z_slit, z_col, z_ech, z_cd, z_cam, z_det = 0.0, 2.0, 3.6, 5.0, 6.4, 8.4
    stop(ax, z_slit, 1.0, openings=((0.0, 0.06),), text="slit", text_y=-1.2)
    band(ax, [z_slit, z_col], [0.0, h], [z_slit, z_col], [0.0, -h], color="0.6", alpha=0.25)
    lens(ax, z_col, 0.8, text="collimator", text_y=-1.2)
    band(ax, [z_col, z_ech], [h, h], [z_col, z_ech], [-h, -h], color="0.6", alpha=0.25)
    # echelle drawn as a sawtooth in transmission (unfolded)
    yy = np.linspace(-0.8, 0.8, 9)
    zz = np.where(np.arange(9) % 2 == 0, z_ech - 0.08, z_ech + 0.08)
    ax.plot(zz, yy, color="0.25", lw=1.4, zorder=4)
    label(ax, z_ech, -1.2, "echelle\n(order m)", fontsize=9, va="top")
    cols = ["#3b5bdb", "#2f9e44", "#e03131"]
    tilts = [-0.12, 0.0, 0.12]
    for col, t in zip(cols, tilts):
        y_cd = np.array([h, -h]) + t*(z_cd - z_ech)
        y_cam = y_cd + t*(z_cam - z_cd)
        band(ax, [z_ech, z_cd, z_cam], [h, y_cd[0], y_cam[0]], [z_ech, z_cd, z_cam],
             [-h, y_cd[1], y_cam[1]], color=col, alpha=0.12, lw=0.6)
        ax.plot([z_cam, z_det], [y_cam.mean(), 3.2*t], color=col, lw=0.6)
        band(ax, [z_cam, z_det], [y_cam[0], 3.2*t], [z_cam, z_det], [y_cam[1], 3.2*t], color=col,
             alpha=0.15, lw=0.6)
    ax.add_patch(mpatches.Polygon([(z_cd - 0.3, -0.95), (z_cd + 0.3, -0.95), (z_cd, 0.95)],
                                  closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=4))
    label(ax, z_cd, -1.2, "cross-\ndisperser", fontsize=9, va="top")
    lens(ax, z_cam, 1.1, text="camera", text_y=-1.4)
    detector(ax, z_det, 0.9, width=0.08, text="detector", text_y=-1.2)
    # echellogram: stacked orders, longer and more widely spaced in the red
    x0 = z_det + 0.9
    ax.add_patch(mpatches.Rectangle((x0, -1.0), 2.2, 2.0, facecolor="0.12", edgecolor="0.3",
                                    zorder=3))
    lam = np.linspace(390, 680, 11)
    yo = -0.85 + 1.7*((lam/lam[0])**2 - 1)/((lam[-1]/lam[0])**2 - 1)
    for lm, y in zip(lam, yo):
        half = 0.45*lm/lam[-1]*2.0/2*1.6
        f = (lm - 390)/290
        col = (0.25 + 0.75*f, 0.35 + 0.4*np.sin(np.pi*f), 1.0 - 0.8*f)
        ax.plot([x0 + 1.1 - half, x0 + 1.1 + half], [y - 0.03, y + 0.03], color=col, lw=1.6,
                zorder=4)
    label(ax, x0 + 1.1, -1.2, "echellogram\n(orders stacked)", fontsize=9, va="top")
    arrow(ax, x0 + 2.35, -0.9, x0 + 2.35, 0.9, text="cross-\ndispersion", text_pos=(x0 + 2.75, 0.0),
          fontsize=7)
    arrow(ax, x0 + 0.1, 1.15, x0 + 2.1, 1.15, text=r"echelle dispersion $\lambda/m$ per order",
          text_pos=(x0 + 1.1, 1.35), fontsize=7)
    _finish(ax, (-0.5, x0 + 3.2), (-1.9, 1.6), title)


def adc_layout(ax, kind="adc", title=None):
    """Sketch of atmospheric refraction or of an atmospheric dispersion
    corrector (notebook 902, atmospheric dispersion corrector).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"adc", "refraction"}, optional
        "refraction": light of a star bent in a layered atmosphere above
        the curved Earth; the star appears higher (apparent zenith angle z)
        than it is, blue more than red (exaggerated). "adc": two Amici
        prisms (two glasses cemented with opposed wedges) in the beam,
        turned by +phi and -phi about the axis, and the addition of their
        dispersions to 2 delta cos(phi) along one direction.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "refraction":
        Rg = 6.0
        t = np.linspace(np.radians(60), np.radians(120), 200)
        ax.add_patch(mpatches.Polygon(np.r_[np.c_[Rg*np.cos(t), Rg*np.sin(t) - Rg],
                                            [[Rg*np.cos(t[-1]), -2.0], [Rg*np.cos(t[0]), -2.0]]],
                                      closed=True, facecolor="#c8b48a", edgecolor="0.4", zorder=2))
        for k, h in enumerate(np.linspace(0.3, 2.4, 7)):
            ax.plot((Rg + h)*np.cos(t), (Rg + h)*np.sin(t) - Rg, color="#7fb7d9",
                    lw=2.2*np.exp(-h/1.2), alpha=0.8, zorder=1)
        label(ax, 3.4, 2.15, "atmosphere\n(n - 1 ~ exp(-h/H))", fontsize=8, ha="left")
        # ray from the star, bending towards the ground
        z_app = np.radians(55.0)
        s = np.linspace(0, 3.6, 200)
        for col, k in (("#3b5bdb", 0.11), ("#e03131", 0.075)):
            ang = z_app + k*(1 - np.exp(-s/1.4))*1.0
            dx = np.cumsum(np.sin(ang))*(s[1] - s[0])
            dy = np.cumsum(np.cos(ang))*(s[1] - s[0])
            ax.plot(-dx, dy, color=col, lw=1.4, zorder=3)
        ax.plot([0, -3.4*np.sin(z_app)], [0, 3.4*np.cos(z_app)], color="0.3", lw=0.8, ls="--")
        z_true = z_app + 0.1
        ax.plot([-2.4*np.sin(z_true), -3.6*np.sin(z_true)], [2.4*np.cos(z_true), 3.6*np.cos(z_true)],
                color="0.5", lw=0.8, ls=":")
        ax.plot([0, 0], [0, 3.4], color="0.5", lw=0.7, ls="-.")
        label(ax, 0.1, 3.5, "zenith", fontsize=8, ha="left")
        tt = np.linspace(0, z_app, 30)
        ax.plot(-1.1*np.sin(tt), 1.1*np.cos(tt), color="0.3", lw=0.8)
        label(ax, -0.45, 1.3, "$z$", fontsize=10)
        point_source(ax, -2.9, 2.1, color="#e0a000", size=90)
        label(ax, -3.0, 1.85, "star", fontsize=8, ha="right", va="top")
        label(ax, -2.75, 2.85, "apparent\ndirection", fontsize=8, ha="right", color="0.3")
        label(ax, -1.9, 3.4, "blue is lifted\nmore than red", fontsize=8, ha="right")
        ax.plot([0], [0], "o", color="0.15", ms=5, zorder=4)
        label(ax, 0.15, -0.3, "telescope", fontsize=8, ha="left")
        _finish(ax, (-4.4, 4.8), (-0.9, 3.9), title)
        return
    if kind != "adc":
        raise ValueError("kind must be 'adc' or 'refraction'")
    h = 0.75
    z0, z1, z2, zl, zf = 0.0, 2.0, 3.3, 5.2, 7.2
    band(ax, [z0, z1 - 0.3], [h, h], [z0, z1 - 0.3], [-h, -h], color="0.6", alpha=0.25)
    for zc, sgn in ((z1, 1), (z2, -1)):
        w = 0.55
        ax.add_patch(mpatches.Polygon([(zc - w/2, -0.95), (zc + w/2, -0.95), (zc - w/2, 0.95)],
                                      closed=True, facecolor="#cfe3f3", edgecolor=EDGE, lw=1,
                                      zorder=3))
        ax.add_patch(mpatches.Polygon([(zc + w/2, -0.95), (zc + w/2, 0.95), (zc - w/2, 0.95)],
                                      closed=True, facecolor="#e8d9f3", edgecolor="#6a4c93", lw=1,
                                      zorder=3))
        t = np.linspace(-0.9, 0.9, 30)*sgn
        ax.plot(zc + 0.35*np.sin(t), 1.25 + 0.12*np.cos(t), color="0.3", lw=0.9)
        arrow(ax, zc + 0.35*np.sin(t[-2]), 1.25 + 0.12*np.cos(t[-2]), zc + 0.35*np.sin(t[-1]),
              1.25 + 0.12*np.cos(t[-1]))
        label(ax, zc, 1.55, r"$+\varphi$" if sgn > 0 else r"$-\varphi$", fontsize=10)
    label(ax, (z1 + z2)/2, -1.2, "two Amici prisms\n(glass 1 | glass 2)", fontsize=9, va="top")
    cols = ["#3b5bdb", "#2f9e44", "#e03131"]
    for col, dy in zip(cols, (0.05, 0.0, -0.05)):
        band(ax, [z2 + 0.3, zl], [h, h + dy*3], [z2 + 0.3, zl], [-h, -h + dy*3], color=col,
             alpha=0.08, lw=0.5)
        band(ax, [zl, zf], [h + dy*3, 0.0], [zl, zf], [-h + dy*3, 0.0], color=col, alpha=0.1,
             lw=0.5)
    band(ax, [z1 + 0.3, z2 - 0.3], [h, h], [z1 + 0.3, z2 - 0.3], [-h, -h], color="0.6", alpha=0.25)
    lens(ax, zl, 0.95, text="camera /\ntelescope", text_y=-1.2)
    detector(ax, zf, 0.6, width=0.08, text="focus:\none spot", text_y=-0.8)
    label(ax, z0 + 0.2, -1.2, "starlight,\ndispersed by\nthe air", fontsize=9, va="top")
    # vector addition of the two deviations
    xo, yo = zf + 1.2, -0.2
    L = 1.0
    phi = np.radians(40.0)
    for sgn, col in ((1, "#1f77b4"), (-1, "#d62728")):
        arrow(ax, xo, yo, xo + L*np.cos(phi), yo + sgn*L*np.sin(phi), color=col)
    arrow(ax, xo, yo, xo + 2*L*np.cos(phi), yo, color="0.15", lw=1.3)
    ax.plot([xo + L*np.cos(phi), xo + 2*L*np.cos(phi)], [yo + L*np.sin(phi), yo], color="#d62728",
            lw=0.7, ls=":")
    ax.plot([xo + L*np.cos(phi), xo + 2*L*np.cos(phi)], [yo - L*np.sin(phi), yo], color="#1f77b4",
            lw=0.7, ls=":")
    label(ax, xo + 0.9, yo + 1.0, r"dispersions $\delta$ at $\pm\varphi$", fontsize=8)
    label(ax, xo + 1.0, yo - 1.0, r"sum $2\delta\cos\varphi$", fontsize=8)
    _finish(ax, (-0.4, xo + 2.2), (-2.0, 1.9), title)


# names from the other parts, imported at the end: the parts import each other
# and use these names only when their functions are called
from ._instruments import (  # noqa: E402
    LASER,
    _fold,
    _spiral_plate,
    _sun,
    arrow,
    band,
    laser,
    lenslet_array,
)
