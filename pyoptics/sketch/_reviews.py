"""Sketches of the notebook reviews, field tracing, fibres, spectroscopy and AR/VR. See pyoptics.sketch."""

import numpy as np

from ..geometry import refract
from ._primitives import (
    EDGE,
    EMISSION,
    GLASS,
    ILLUMINATION,
    IMAGING,
    METAL,
    STRAY,
    _finish,
    _patches,
    detector,
    label,
    lens,
    mirror,
    paraxial_ray,
    point_source,
    polarizer,
    stop,
)


# ------------------------------------------------- notebook review: basics


def fresnel_interface(ax, theta=50.0, n1=1.0, n2=1.5, title=None):
    """Sketch of a plane wave at an interface (notebooks 200 (interfaces and thin films) and 202 (stacks as transfer functions)): the
    plane of incidence (the drawing plane) holds the incident, reflected and
    transmitted rays and the normal. s polarization is normal to it (dots,
    out of the drawing), p polarization lies in it (arrows across each ray).
    Angles are measured from the normal; Snell's law n1 sin(theta_i) =
    n2 sin(theta_t) fixes the transmitted ray.

    Parameters
    ----------
    ax : matplotlib Axes
    theta : number, optional
        Angle of incidence in degrees.
    n1, n2 : numbers, optional
        Refractive indices above and below the interface.
    title : str, optional
    """

    mp = _patches()
    ti = np.radians(theta)
    tt = np.arcsin(np.clip(n1*np.sin(ti)/n2, -1, 1))
    ax.add_patch(mp.Rectangle((-2.6, -2.1), 5.2, 2.1, facecolor=GLASS, edgecolor="none"))
    ax.plot([-2.6, 2.6], [0, 0], color=EDGE, lw=1.2)
    ax.plot([0, 0], [-2.0, 2.0], color="0.5", ls=":", lw=0.9)
    label(ax, 0.05, 2.1, "normal", fontsize=8, ha="left", va="bottom", color="0.4")
    L = 2.0
    d_in = np.array([np.sin(ti), -np.cos(ti)])
    d_r = np.array([np.sin(ti), np.cos(ti)])
    d_t = np.array([np.sin(tt), -np.cos(tt)])
    rays = (("incident", -L*d_in, np.zeros(2), 1.0),
            ("reflected", np.zeros(2), L*d_r, 0.75),
            ("transmitted", np.zeros(2), L*d_t, 0.75))
    for name, p0, p1, alpha in rays:
        ax.annotate("", p1, p0, arrowprops=dict(arrowstyle="-|>", color=ILLUMINATION, lw=1.6,
                                                alpha=alpha, mutation_scale=12))
        mid = 0.55*p0 + 0.45*p1 if name == "incident" else 0.4*p0 + 0.6*p1
        d = (p1 - p0)/np.linalg.norm(p1 - p0)
        nrm = np.array([-d[1], d[0]])
        ax.annotate("", mid + 0.32*nrm, mid - 0.32*nrm,
                    arrowprops=dict(arrowstyle="<|-|>", color=IMAGING, lw=1.0, mutation_scale=7))
        ax.plot(*(mid + 0.35*d), "o", ms=7, mfc="white", mec=STRAY, mew=1.0)
        ax.plot(*(mid + 0.35*d), ".", ms=3, color=STRAY)
    a_i = np.linspace(np.pi/2, np.pi/2 + ti, 30)
    ax.plot(0.75*np.cos(a_i), 0.75*np.sin(a_i), color="0.3", lw=0.8)
    label(ax, -0.32, 0.95, "θ$_i$", fontsize=10)
    a_r = np.linspace(np.pi/2 - ti, np.pi/2, 30)
    ax.plot(0.6*np.cos(a_r), 0.6*np.sin(a_r), color="0.3", lw=0.8)
    label(ax, 0.3, 0.8, "θ$_r$ = θ$_i$", fontsize=9, ha="left")
    a_t = np.linspace(-np.pi/2, -np.pi/2 + tt, 30)
    ax.plot(0.75*np.cos(a_t), 0.75*np.sin(a_t), color="0.3", lw=0.8)
    label(ax, 0.22, -1.0, "θ$_t$", fontsize=10)
    label(ax, -2.5, 0.25, f"n$_1$ = {n1:g}", fontsize=9, ha="left")
    label(ax, -2.5, -0.25, f"n$_2$ = {n2:g}", fontsize=9, ha="left")
    label(ax, 0.0, -2.35, "n$_1$ sin θ$_i$ = n$_2$ sin θ$_t$", fontsize=9)
    ax.plot([2.75], [1.25], "o", ms=7, mfc="white", mec=STRAY, mew=1.0)
    ax.plot([2.75], [1.25], ".", ms=3, color=STRAY)
    label(ax, 2.95, 1.25, "s: normal to the plane\nof incidence (out of\nthe drawing)", fontsize=8,
          ha="left", color=STRAY)
    ax.annotate("", (2.75, 0.55), (2.75, 0.05),
                arrowprops=dict(arrowstyle="<|-|>", color=IMAGING, lw=1.0, mutation_scale=7))
    label(ax, 2.95, 0.3, "p: in the plane\nof incidence", fontsize=8, ha="left", color=IMAGING)
    _finish(ax, (-2.7, 5.0), (-2.6, 2.4), title)


def kretschmann(ax, theta=68.0, title=None):
    """Sketch of surface plasmon resonance in the Kretschmann configuration
    (notebook 221, FDTD metals and plasmons), not to scale: p-polarized light in a glass prism is
    totally reflected at a thin gold film; at the angle where the parallel
    wavenumber in the glass matches that of the surface plasmon on the
    water side, the evanescent field excites the plasmon and the reflected
    light drops.

    Parameters
    ----------
    ax : matplotlib Axes
    theta : number, optional
        Angle of incidence in the prism (degrees).
    title : str, optional
    """

    ax.fill([-2.2, 2.2, 0], [0, 0, -2.2], color=GLASS, ec="0.4")
    ax.fill_between([-2.2, 2.2], 0, 0.08, color="#d4a017")
    ax.fill_between([-2.2, 2.2], 0.08, 1.0, color="#e6f2fa")
    th = np.radians(theta)
    d = np.array([np.sin(th), np.cos(th)])
    for s in (-0.12, 0.0, 0.12):
        o = s*np.array([np.cos(th), -np.sin(th)])
        ax.plot(*np.transpose([o - 2.6*d, o]), color=STRAY, lw=1.2)
        ax.plot(*np.transpose([o, o + 2.6*np.array([d[0], -d[1]])]), color=STRAY, lw=1.2, alpha=0.6)
    ax.annotate("", -1.2*d, -2.0*d, arrowprops=dict(arrowstyle="-|>", color=STRAY, lw=1.5))
    ax.annotate("", (2.0*d[0], -2.0*d[1]), (1.2*d[0], -1.2*d[1]),
                arrowprops=dict(arrowstyle="-|>", color=STRAY, lw=1.5, alpha=0.6))
    ax.plot([0, 0], [0, -1.2], "k:", lw=0.8)
    a = np.linspace(np.pi/2 + 0.05, np.pi/2 + th, 30)
    ax.plot(0.7*np.cos(a), -0.7*np.sin(a), "k", lw=0.8)
    label(ax, -0.25, -0.9, "θ", fontsize=13)
    xs = np.linspace(-1.2, 1.2, 200)
    ax.plot(xs, 0.2 + 0.06*np.sin(12*xs)*np.exp(-xs**2), color=STRAY)
    label(ax, 1.3, 0.25, "surface plasmon\n(evanescent in the water)", fontsize=9, ha="left")
    label(ax, -2.1, 0.6, "sample (water), n = 1.330 + Δn", fontsize=10, ha="left")
    label(ax, -2.1, 0.17, "50 nm gold", fontsize=9, ha="left")
    label(ax, 0, -1.45, "glass prism\nn = 1.515", fontsize=10)
    label(ax, -2.7, -1.25, "p-polarized\nlight", color=STRAY)
    label(ax, 2.7, -1.25, "detector:\nreflectance", color=STRAY)
    _finish(ax, (-3.3, 3.4), (-2.3, 1.0), title)


def yee_grid(ax, title=None):
    """Sketch of the 2D Yee grid of the FDTD (notebook 220, FDTD basics) for the Ez
    polarization: Ez on the cell corners, Hx (pointing along x) half a cell
    up, Hy (along y) half a cell to the right, so every curl in Maxwell's equations is a centred
    difference; on the right the leapfrog in time, E at whole steps and H
    half a step later, each updated from the other.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    n = 3
    for k in range(n + 1):
        ax.plot([0, n], [k, k], color="0.75", lw=0.8)
        ax.plot([k, k], [0, n], color="0.75", lw=0.8)
    for i in range(n + 1):
        for j in range(n + 1):
            ax.plot(i, j, "o", ms=7, color=STRAY, zorder=4)
            if j < n:   # Hx sits half a cell up and points along x
                ax.annotate("", (i + 0.17, j + 0.5), (i - 0.17, j + 0.5),
                            arrowprops=dict(arrowstyle="-|>", color=IMAGING, lw=1.4, mutation_scale=9))
            if i < n:   # Hy sits half a cell right and points along y
                ax.annotate("", (i + 0.5, j + 0.17), (i + 0.5, j - 0.17),
                            arrowprops=dict(arrowstyle="-|>", color=EMISSION, lw=1.4, mutation_scale=9))
    arrow(ax, 0, -0.35, 1, -0.35, style="<|-|>", color="0.3")
    label(ax, 0.5, -0.6, "Δx (here λ/20)", fontsize=9)
    label(ax, 3.3, 2.7, "E$_z$(i, j)", fontsize=10, color=STRAY, ha="left")
    label(ax, 3.3, 2.2, "H$_x$(i, j + ½)", fontsize=10, color=IMAGING, ha="left")
    label(ax, 3.3, 1.7, "H$_y$(i + ½, j)", fontsize=10, color=EMISSION, ha="left")
    z0 = 6.0
    ax.plot([z0, z0 + 4.4], [0.3, 0.3], color="0.3", lw=1.0)
    ax.annotate("", (z0 + 4.6, 0.3), (z0 + 4.3, 0.3),
                arrowprops=dict(arrowstyle="-|>", color="0.3", lw=1.0))
    label(ax, z0 + 4.7, 0.3, "t", fontsize=10, ha="left")
    for k in range(3):
        te, th_ = z0 + 0.3 + 1.6*k, z0 + 1.1 + 1.6*k
        ax.plot(te, 0.3, "o", ms=7, color=STRAY)
        label(ax, te, 0.0, f"n{'+' + str(k) if k else ''}", fontsize=8, va="top")
        if k < 2:
            ax.plot(th_, 0.3, "s", ms=6, color=IMAGING)
            label(ax, th_, 0.0, f"n+{2*k + 1}/2", fontsize=8, va="top")
            ax.annotate("", (th_, 1.05), (te, 1.05), arrowprops=dict(
                arrowstyle="-|>", color="0.4", lw=0.8, connectionstyle="arc3,rad=-0.5"))
            ax.annotate("", (te + 1.6, 1.05), (th_, 1.05), arrowprops=dict(
                arrowstyle="-|>", color="0.4", lw=0.8, connectionstyle="arc3,rad=-0.5"))
    label(ax, z0 + 2.2, 2.0, "leapfrog: H from curl E,\nthen E from curl H", fontsize=9)
    label(ax, z0 + 2.2, 0.75, "E (whole steps), H (half steps)", fontsize=8, color="0.35")
    _finish(ax, (-0.4, z0 + 5.2), (-0.9, 3.3), title)


# ------------------------------------------------- notebook review: lithography


def lithography_scanner(ax, title=None):
    """Sketch of an optical scanner for lithography (notebooks 800 (vectorial imaging in lithography) to 822 (telecentricity across the slit)):
    the illuminator shapes the source (sigma, poles, polarization) and lights
    a slit on the reticle; the projection lens images the reticle 4x reduced
    onto the resist on the wafer. Reticle and wafer move through the slit in
    opposite directions, the wafer at a quarter of the speed, so the field is
    exposed in one scan.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    laser(ax, 0.0, 0.0, length=1.3, height=0.5, text="ArF laser\n193 nm", fontsize=8)
    ax.add_patch(mp.FancyBboxPatch((1.0, -0.75), 2.6, 1.5, boxstyle="round,pad=0.05",
                                   facecolor="#f4f1e6", edgecolor="0.5", lw=0.8))
    for z in (1.5, 2.3, 3.1):
        lens(ax, z, 0.55, thickness=0.14)
    label(ax, 2.3, -1.0, "illuminator: source shape\n(σ, poles), polarization", fontsize=8,
          va="top")
    band(ax, [0.0, 1.0], [0.12, 0.12], [0.0, 1.0], [-0.12, -0.12], color=LASER)
    band(ax, [3.6, 4.55], [0.55, 0.25], [3.6, 4.55], [-0.55, -0.25], color=LASER)
    stop(ax, 4.0, 0.9, openings=((0.0, 0.25),), text="slit (REMA)", text_y=-1.15, fontsize=8)
    ax.add_patch(mp.Rectangle((4.55, -0.9), 0.12, 1.8, facecolor="#9fc5e0", edgecolor=EDGE, lw=0.8))
    for y in np.linspace(-0.7, 0.7, 8):
        ax.plot([4.67, 4.72], [y, y], color="0.15", lw=2.2)
    label(ax, 4.61, 1.15, "reticle (mask)", fontsize=8, va="bottom")
    arrow(ax, 4.95, 0.35, 4.95, 0.95, style="-|>", color=STRAY)
    label(ax, 5.05, 0.75, "v", fontsize=9, color=STRAY, ha="left")
    zl = np.linspace(5.6, 8.4, 7)
    hl = 0.55 + 0.35*np.sin(np.linspace(0.2, np.pi - 0.2, 7))
    ax.add_patch(mp.FancyBboxPatch((5.35, -1.2), 3.3, 2.4, boxstyle="round,pad=0.05",
                                   facecolor="none", edgecolor="0.6", lw=0.8, ls="--"))
    for z, h in zip(zl, hl):
        lens(ax, z, h, thickness=0.16)
    ax.fill([4.72, 5.6, 8.4, 9.2, 8.4, 5.6], [0.25, 0.6, 0.6, 0.0, -0.6, -0.6], color=LASER,
            alpha=0.12, zorder=1)
    ax.fill([4.72, 5.6, 5.6, 4.72], [0.25, 0.6, -0.6, -0.25], color=LASER, alpha=0.12, zorder=1)
    label(ax, 7.0, -1.45, "projection lens: 4× reduction,\nNA up to 1.35 (water immersion)",
          fontsize=8, va="top")
    ax.add_patch(mp.Rectangle((9.2, -0.9), 0.1, 1.8, facecolor="0.55", edgecolor="0.3", lw=0.8))
    ax.add_patch(mp.Rectangle((9.12, -0.9), 0.08, 1.8, facecolor="#e7a3a3", edgecolor="none"))
    label(ax, 9.25, 1.15, "wafer with resist", fontsize=8, va="bottom")
    arrow(ax, 9.6, 0.95, 9.6, 0.8, style="-|>", color=STRAY)
    label(ax, 9.7, 0.9, "v/4", fontsize=9, color=STRAY, ha="left")
    _finish(ax, (-1.5, 10.4), (-2.0, 1.5), title)


def tcc_overlap(ax, sigma=0.7, f1=0.75, f2=-0.6, title=None):
    """Sketch of the transmission cross coefficient (notebook 802, Hopkins imaging and SOCS) in the
    pupil plane, in units of NA/lambda: a source point s lets the orders f1
    and f2 pass if both s + f1 and s + f2 lie in the pupil, i.e. if s lies in
    the pupil shifted by -f1 and in the one shifted by -f2. TCC(f1, f2) is
    the source intensity integrated over that overlap; for a large source
    and orders far apart it shrinks, which is how partial coherence damps
    high frequencies.

    Parameters
    ----------
    ax : matplotlib Axes
    sigma : number, optional
        Radius of the (conventional) source relative to the NA.
    f1, f2 : numbers, optional
        Spatial frequencies of the two orders along x.
    title : str, optional
    """

    mp = _patches()
    xs = np.linspace(-2.2, 2.2, 801)
    X, Y = np.meshgrid(xs, xs)
    over = (np.hypot(X, Y) < sigma) & (np.hypot(X + f1, Y) < 1) & (np.hypot(X + f2, Y) < 1)
    ax.contourf(X, Y, over.astype(float), levels=[0.5, 1.5], colors=[ILLUMINATION], alpha=0.75,
                zorder=1)
    ax.add_patch(mp.Circle((0, 0), sigma, facecolor=ILLUMINATION, alpha=0.15, edgecolor=ILLUMINATION,
                           lw=1.5, zorder=2))
    for f, col, ls in ((f1, IMAGING, "-"), (f2, EMISSION, "--")):
        ax.add_patch(mp.Circle((-f, 0), 1.0, facecolor="none", edgecolor=col, lw=1.5, ls=ls,
                               zorder=3))
    ax.plot([0], [0], "k+", ms=8)
    for f, col in ((f1, IMAGING), (f2, EMISSION)):
        ax.plot([-f], [0], "o", ms=3, color=col)
    arrow(ax, 1.25, -1.05, 0.45, -0.5, color="#8a6400", lw=0.8)
    label(ax, 1.3, -1.05, "source, radius σ", fontsize=8, color="#8a6400", ha="left")
    label(ax, -f1 - 0.95, 0.95, "pupil shifted\nby −f$_1$", fontsize=8, color=IMAGING, ha="right")
    label(ax, -f2 + 0.95, 0.95, "pupil shifted\nby −f$_2$", fontsize=8, color=EMISSION, ha="left")
    label(ax, 0.0, -1.45, "TCC(f$_1$, f$_2$) = source light in the overlap (shaded):\n"
          "the source points for which both orders pass the pupil", fontsize=8, va="top")
    _finish(ax, (-2.6, 2.6), (-2.05, 1.45), title)


def mask_3d(ax, title=None):
    """Sketch of mask topography (notebooks 810 (rigorous mask), 811 (mask models compared) and 812 (FDTD mask for lithography)): the absorber is
    about as thick as the wavelength, so the light near an edge is not just
    cut off as in the thin (Kirchhoff) mask model: oblique light is shadowed
    by the absorber walls, the edges diffract and the transmitted phase
    depends on the angle of incidence.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    for k, (z0, name) in enumerate(((0.0, "thin mask (Kirchhoff)"), (5.2, "real mask: absorber ~ λ thick"))):
        ax.add_patch(mp.Rectangle((z0, 0.0), 4.2, 0.9, facecolor=GLASS, edgecolor=EDGE, lw=0.8))
        label(ax, z0 + 2.1, 0.45, "quartz blank", fontsize=8)
        h = 0.04 if k == 0 else 0.45
        for a in (0.4, 2.4):
            ax.add_patch(mp.Rectangle((z0 + a, -h), 1.4, h, facecolor="0.3", edgecolor="0.2", lw=0.6))
        for zz in np.linspace(z0 + 0.3, z0 + 3.9, 9):
            ax.annotate("", (zz - 0.25, 0.95), (zz - 0.55, 1.6), arrowprops=dict(
                arrowstyle="-|>", color=ILLUMINATION, lw=1.0, mutation_scale=8))
        label(ax, z0 + 2.1, 1.85, name, fontsize=9, va="bottom")
        yt = -1.5
        ax.plot([z0, z0 + 4.2], [yt - 0.5, yt - 0.5], color="0.6", lw=0.6)
        if k == 0:
            zs = [z0, z0 + 0.4, z0 + 0.4, z0 + 1.8, z0 + 1.8, z0 + 2.4, z0 + 2.4, z0 + 3.8, z0 + 3.8, z0 + 4.2]
            ys = [1, 1, 0, 0, 1, 1, 0, 0, 1, 1]
            ax.plot(zs, yt - 0.5 + 0.8*np.array(ys), color=IMAGING, lw=1.4)
            label(ax, z0 + 2.1, yt - 0.75, "transmission: sharp steps", fontsize=8, va="top")
        else:
            zz = np.linspace(z0, z0 + 4.2, 400)
            def edge(z, a):
                return 0.5*(1 + np.tanh((z - a)/0.08))
            t = 1 - edge(zz, z0 + 0.55) + edge(zz, z0 + 1.95) - edge(zz, z0 + 2.55) + edge(zz, z0 + 3.95)
            t = np.clip(t, 0, 1)*(1 + 0.12*np.sin(14*zz))
            ax.plot(zz, yt - 0.5 + 0.8*t, color=IMAGING, lw=1.4)
            ax.fill([z0 + 1.8, z0 + 1.8, z0 + 2.05], [0.0, -0.45, -0.45], color="0.5", alpha=0.35)
            label(ax, z0 + 2.15, -0.75, "shadow", fontsize=8, ha="left", color="0.3")
            label(ax, z0 + 2.1, yt - 0.75, "edges shifted and blurred, phase\ndepends on the angle",
                  fontsize=8, va="top")
    _finish(ax, (-0.3, 9.7), (-2.9, 2.2), title)


def radiance_geometry(ax, title=None):
    """Sketch of the definition of radiance (notebook 600, radiometry and photometry).

    A surface element dA sends the flux d^2 Phi into the small cone dOmega
    around a direction at the angle theta from its normal. Seen from that
    direction the element has the projected area dA cos(theta), and the
    radiance is the flux per projected area and solid angle,
    L = d^2 Phi/(dA cos(theta) dOmega). The right side shows why a
    Lambertian surface looks equally bright from every direction: its
    intensity falls as cos(theta), exactly as its projected area.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    P = _patches()
    # left: the element, its normal, the cone and the projected area
    w = 1.2
    ax.add_patch(P.Rectangle((-w/2, -0.08), w, 0.08, facecolor="0.8", edgecolor="0.3", lw=1.0,
                             zorder=3))
    label(ax, -w/2 - 0.1, -0.05, "dA", ha="right", fontsize=10)
    arrow(ax, 0, 0, 0, 2.3, color="0.3", text="normal", text_pos=(0.0, 2.45), fontsize=8)
    th = np.deg2rad(40.0)
    d = np.array([np.sin(th), np.cos(th)])
    L = 3.0
    half = np.deg2rad(7.0)
    for s in (-1, 1):
        a = th + s*half
        ax.plot([0, L*np.sin(a)], [0, L*np.cos(a)], color=ILLUMINATION, lw=1.0, zorder=4)
    tip = L*d
    ax.add_patch(P.Ellipse(tip, 2*L*np.tan(half), 0.16, angle=-np.rad2deg(th), facecolor=ILLUMINATION,
                           edgecolor=ILLUMINATION, alpha=0.35, zorder=4))
    label(ax, tip[0] + 0.35, tip[1] + 0.05, "dΩ", fontsize=10, ha="left")
    t = np.linspace(np.pi/2 - th, np.pi/2, 30)
    ax.plot(0.8*np.cos(t), 0.8*np.sin(t), color="0.2", lw=0.8)
    label(ax, 0.3, 1.0, "θ", fontsize=10)
    # projected area: the element seen along the direction
    c = 1.6*d
    ends = []
    for s in (-1, 1):
        e = np.array([s*w/2, 0.0])
        q = e + np.dot(c - e, d)*d
        ends.append(q)
        ax.plot([e[0], q[0]], [e[1], q[1]], color="#d6604d", lw=0.7, ls=":", zorder=4)
    ax.plot([ends[0][0], ends[1][0]], [ends[0][1], ends[1][1]], color="#d6604d", lw=2.5, zorder=5)
    label(ax, c[0] + 0.25, c[1] - 0.45, "dA cos θ", fontsize=9, ha="left", color="#d6604d")
    label(ax, -1.0, 3.3, r"$L = \dfrac{d^2\Phi}{dA\,\cos\theta\,d\Omega}$", fontsize=12, ha="left")
    # right: a Lambertian element, intensity lobe and projected area
    z0 = 5.0
    ax.add_patch(P.Rectangle((z0 - w/2, -0.08), w, 0.08, facecolor="0.8", edgecolor="0.3", lw=1.0,
                             zorder=3))
    tt = np.linspace(-np.pi/2, np.pi/2, 181)
    r = 2.2*np.cos(tt)
    ax.add_patch(P.Polygon(np.c_[z0 + r*np.sin(tt), r*np.cos(tt)], closed=True, facecolor="#e0a000",
                           edgecolor="#e0a000", alpha=0.25, zorder=2))
    for a in (0.0, 50.0, 75.0):
        ar = np.deg2rad(a)
        ax.plot([z0, z0 + 2.2*np.cos(ar)*np.sin(ar)], [0, 2.2*np.cos(ar)**2], color="0.3", lw=0.9,
                zorder=4)
    label(ax, z0, 2.45, r"Lambertian: $I(\theta) = I_0\cos\theta$", fontsize=9, va="bottom")
    label(ax, z0 + 1.4, -0.45, "L = I/(A cos θ) is the same in every direction:\n"
          "the surface looks equally bright from anywhere", fontsize=8, va="top")
    _finish(ax, (-1.8, 7.6), (-1.2, 3.8), title)


def cos4_law(ax, title=None):
    """Sketch of the cos^4 law of image irradiance (notebook 602, radiometry of images).

    A lens images a uniform Lambertian object at infinity. An off-axis
    image point at the field angle theta receives less light than the
    axis, for three reasons that multiply: the entrance pupil, seen from
    the field angle, is foreshortened to cos(theta) of its area; the image
    point is 1/cos(theta) farther from the exit pupil (cos^2 by the inverse
    square law); and the light falls obliquely onto the sensor (cos).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    zp, f = 0.0, 4.0
    h = 1.1
    lens(ax, zp, h, text="lens and pupil", text_y=-h - 0.25)
    th = np.deg2rad(32.0)
    # parallel beams: axial and oblique
    for y in (-0.8, 0.0, 0.8):
        ax.plot([-3.0, zp], [y, y], color=IMAGING, lw=1.0)
        ax.plot([zp, f], [y, 0.0], color=IMAGING, lw=1.0)
    yi = f*np.tan(th)
    for y in (-0.8, 0.0, 0.8):
        z0 = -3.0
        ax.plot([z0, zp], [y - (zp - z0)*np.tan(th), y], color=ILLUMINATION, lw=1.0)
        ax.plot([zp, f], [y, -yi], color=ILLUMINATION, lw=1.0)
    detector(ax, f, 2.6, text="sensor", text_y=2.85)
    label(ax, -1.6, 1.55, "① pupil seen obliquely:\n    area × cos θ", fontsize=9, ha="center",
          color=ILLUMINATION)
    label(ax, 2.0, 1.55, "② distance f/cos θ:\n    × cos² θ", fontsize=9, ha="center",
          color=ILLUMINATION)
    label(ax, f - 0.2, -yi - 0.15, "③ oblique incidence:\n    × cos θ", fontsize=9, ha="right",
          va="top", color=ILLUMINATION)
    ax.plot([zp, f], [0, -yi], color="0.3", lw=0.6, ls=":")
    t = np.linspace(-th, 0, 30)
    ax.plot(zp + 1.0*np.cos(t), 1.0*np.sin(t), color="0.2", lw=0.8)
    label(ax, zp + 1.15, -0.28, "θ", fontsize=10)
    label(ax, -3.1, -2.4, r"$E'(\theta) = E'(0)\,\cos^4\theta$  (no distortion, no vignetting)",
          fontsize=10, ha="left")
    _finish(ax, (-3.3, 6.6), (-3.2, 2.3), title)


# --------------------------------------------------------------------------
# field tracing (notebook 460)
# --------------------------------------------------------------------------

FIELD_COLOR = "#d6604d"
WAVE_COLOR = "#2a7ab9"
RAY_COLOR = "#e0a000"


def _operator_box(ax, z, y, text, color, width=1.0, height=0.36, fontsize=9):
    """A rounded box with an operator name."""
    mpatches = _patches()
    ax.add_patch(mpatches.FancyBboxPatch((z - width/2, y - height/2), width, height,
                                         boxstyle="round,pad=0.02,rounding_size=0.08",
                                         facecolor="white", edgecolor=color, lw=1.2, zorder=5))
    label(ax, z, y, text, fontsize=fontsize, color=color, zorder=6)


def field_tracing_chain(ax, title=None):
    """Sketch of a field tracing chain: a source field, free-space operators
    P between the components, component operators C, and a detector.

    The field travels from left to right. Every free-space step and every
    component is one operator acting on the field; the chain is their
    product, V_out = P3 C2 P2 C1 P1 V_source. Each free-space step chooses
    its own method (here: the spectrum of plane waves near the source, rays
    in the converging beam, the far field behind the pinhole).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    h = 0.6
    z_src, z_l, z_ap, z_det = 0.0, 2.6, 5.4, 8.6
    ax.add_patch(_patches().Rectangle((z_src - 0.5, -h), 0.5, 2*h, facecolor="0.3",
                                      edgecolor="none", zorder=4))
    label(ax, z_src - 0.25, 0.0, "source", color="white", rotation=90, fontsize=9, zorder=5)
    # beam: collimated, converging to a focus at the pinhole, diverging
    band(ax, [z_src, z_l], [h, h], [z_src, z_l], [-h, -h], color=FIELD_COLOR)
    band(ax, [z_l, z_ap], [h, 0.06], [z_l, z_ap], [-h, -0.06], color=FIELD_COLOR)
    band(ax, [z_ap, z_det], [0.06, 1.05], [z_ap, z_det], [-0.06, -1.05], color=FIELD_COLOR)
    lens(ax, z_l, 0.8)
    stop(ax, z_ap, 1.0, openings=((0.0, 0.08),), width=0.08)
    detector(ax, z_det, 1.15, width=0.12)
    # wavefronts: plane, converging, diverging
    for z in (0.8, 1.6):
        ax.plot([z, z], [-h + 0.05, h - 0.05], color="0.25", lw=1.0, zorder=5)
    for z in (3.5, 4.4):
        r = z_ap - z
        y = np.linspace(-(h*r/(z_ap - z_l)) + 0.03, h*r/(z_ap - z_l) - 0.03, 40)
        ax.plot(z_ap - np.sqrt(r**2 - y**2), y, color="0.25", lw=1.0, zorder=5)
    for z in (6.6, 7.7):
        r = z - z_ap
        ym = 1.0*r/(z_det - z_ap)
        y = np.linspace(-ym, ym, 40)
        ax.plot(z_ap + np.sqrt(r**2 - y**2), y, color="0.25", lw=1.0, zorder=5)
    # operators
    y_op = 1.45
    _operator_box(ax, (z_src + z_l)/2, y_op, "P₁: SPW", WAVE_COLOR)
    _operator_box(ax, z_l, y_op + 0.55, "C₁: lens", EDGE, width=0.95)
    _operator_box(ax, (z_l + z_ap)/2, y_op, "P₂: rays", RAY_COLOR)
    _operator_box(ax, z_ap, y_op + 0.55, "C₂: pinhole", EDGE, width=1.15)
    _operator_box(ax, (z_ap + z_det)/2, y_op, "P₃: far field", WAVE_COLOR, width=1.3)
    for z0, z1 in ((0.0, z_l), (z_l, z_ap), (z_ap, z_det)):
        arrow(ax, z0 + 0.1, 1.05, z1 - 0.1, 1.05, style="<|-|>", color="0.55", lw=0.7)
    label(ax, z_det + 0.06, -1.35, "detector:\n|E|², E_z, power …", va="top", fontsize=8)
    label(ax, z_src, -1.0, "V_source:\nE_x, E_y\non a grid", va="top", fontsize=8)
    label(ax, 4.3, -1.55, "V_out  =  P₃ · C₂ · P₂ · C₁ · P₁ · V_source", fontsize=11)
    _finish(ax, (-0.8, 9.6), (-1.85, 2.3), title)


def propagation_operators(ax, method="spw", title=None):
    """Sketch of what one free-space operator does.

    Parameters
    ----------
    ax : matplotlib Axes
    method : {"spw", "fresnel", "farfield", "geometric"}, optional
        "spw": the field is a sum of plane waves of all directions, each
        propagated exactly; "fresnel": the same for small angles only;
        "farfield": far away, every direction of the spectrum arrives at
        its own point; "geometric": every bit of the wavefront travels along
        its normal (a ray), which fails where rays cross.
    title : str, optional
    """

    if method not in ("spw", "fresnel", "farfield", "geometric"):
        raise ValueError("unknown method {!r}".format(method))
    a = 0.5
    stop(ax, 0.0, 1.4, openings=((0.0, a),), width=0.07)
    if method in ("spw", "fresnel"):
        angles = (np.radians([-35, -17, 0, 17, 35]) if method == "spw"
                  else np.radians([-8, -4, 0, 4, 8]))
        colors = ["#8e5ba8", "#2a7ab9", "0.2", "#2a7ab9", "#8e5ba8"]
        for th, c in zip(angles, colors):
            d = np.array([np.cos(th), np.sin(th)])
            for s in (1.3, 2.0, 2.7):
                # a short crest of the plane wave
                p = s*d
                t = np.array([-d[1], d[0]])
                ax.plot([p[0] - 0.14*t[0], p[0] + 0.14*t[0]], [p[1] - 0.14*t[1], p[1] + 0.14*t[1]],
                        color=c, lw=1.1)
            arrow(ax, 0.1, 0.0, 2.9*d[0], 2.9*d[1], color=c, lw=0.8)
        txt = ("all directions, exact:\nk_z = √(k² − k_x² − k_y²)" if method == "spw"
               else "small angles only:\nk_z ≈ k − (k_x² + k_y²)/2k")
        label(ax, 1.7, -1.75, txt, fontsize=9)
    elif method == "farfield":
        ax.plot([4.0*np.cos(t) for t in np.linspace(-0.45, 0.45, 50)],
                [4.0*np.sin(t) for t in np.linspace(-0.45, 0.45, 50)], color="0.3", lw=1.2, ls="--")
        for th, c in zip(np.radians([-20, -10, 0, 10, 20]),
                         ["#8e5ba8", "#2a7ab9", "0.2", "#2a7ab9", "#8e5ba8"]):
            arrow(ax, 0.1, 0.0, 3.95*np.cos(th), 3.95*np.sin(th), color=c, lw=0.9)
            ax.plot(4.0*np.cos(th), 4.0*np.sin(th), "o", color=c, ms=4, zorder=6)
        label(ax, 2.2, -1.75, "far away: each direction θ\nlands at its own point", fontsize=9)
    else:
        f = 3.0
        for y in np.linspace(-a + 0.05, a - 0.05, 7):
            ax.plot([0.0, f + 1.0], [y, y - (f + 1.0)*y/f], color=RAY_COLOR, lw=1.0)
        for s in (0.9, 1.9):
            r = f - s
            yy = np.linspace(-a*r/f, a*r/f, 30)
            ax.plot(f - np.sqrt(r**2 - yy**2), yy, color="0.25", lw=1.1)
        ax.plot(f, 0.0, "x", color="#c0392b", ms=8, mew=2)
        label(ax, f, 0.35, "rays cross:\nfails here", color="#c0392b", fontsize=8, va="bottom")
        label(ax, 1.7, -1.75, "each piece of the wavefront\nfollows its normal (a ray)", fontsize=9)
    names = {"spw": "spectrum of plane waves", "fresnel": "Fresnel",
             "farfield": "far field", "geometric": "geometrical optics"}
    _finish(ax, (-0.4, 4.4), (-2.2, 1.8), names[method] if title is None else title)


def ball_lens_handover(ax, n=1.5, gap=0.25, title=None):
    """Sketch of field tracing through a ball lens: rays through the glass
    (geometrical optics with Fresnel coefficients at both surfaces), a
    hand-over plane a short gap behind the sphere, and wave propagation
    through the aberrated focus, where the rays cross (the caustic).

    Parameters
    ----------
    ax : matplotlib Axes
    n : number, optional
        Refractive index of the sphere.
    gap : number, optional
        Distance of the hand-over plane behind the sphere (radius 1).
    title : str, optional
    """

    a = 1.0
    t = np.linspace(0, 2*np.pi, 200)
    ax.add_patch(_patches().Polygon(np.c_[a*np.cos(t), a*np.sin(t)], closed=True,
                                    facecolor=GLASS, edgecolor=EDGE, lw=1.2, zorder=2))
    z_hand = a + gap
    z_end = 3.4
    ax.add_patch(_patches().Rectangle((z_hand, -1.25), z_end - z_hand, 2.5, facecolor=WAVE_COLOR,
                                      alpha=0.08, edgecolor="none", zorder=0))
    for h in np.linspace(-0.62, 0.62, 11):
        z1 = -np.sqrt(a**2 - h**2)
        p1 = np.array([z1, h])
        d1 = refract(np.array([1.0, 0.0]), p1/a, 1.0, n)
        # second intersection with the sphere
        b = np.dot(p1, d1)
        s = -2*b
        p2 = p1 + s*d1
        d2 = refract(d1, -p2/a, n, 1.0)
        s3 = (z_hand - p2[0])/d2[0]
        p3 = p2 + s3*d2
        s4 = (z_end - p2[0])/d2[0]
        p4 = p2 + s4*d2
        ax.plot([-2.0, z1], [h, h], color=RAY_COLOR, lw=0.9, zorder=3)
        ax.plot([p1[0], p2[0], p3[0]], [p1[1], p2[1], p3[1]], color=RAY_COLOR, lw=0.9, zorder=3)
        ax.plot([p3[0], p4[0]], [p3[1], p4[1]], color=RAY_COLOR, lw=0.6, ls=":", zorder=3)
    ax.plot([z_hand, z_hand], [-1.25, 1.25], color="0.3", lw=1.2, ls="--", zorder=4)
    f_par = n*a/(2*(n - 1))
    ax.plot(f_par, 0.0, "o", color=WAVE_COLOR, ms=4, zorder=5)
    label(ax, f_par + 0.05, -0.9, "paraxial\nfocus", fontsize=8, va="top", color=WAVE_COLOR)
    ax.plot([f_par, f_par], [-0.9, -0.05], color=WAVE_COLOR, lw=0.6)
    label(ax, -1.0, 1.45, "Trace: rays through the glass\n(local plane waves, Fresnel at each surface)",
          fontsize=9, color="#a07000", va="bottom")
    label(ax, 2.35, 1.45, "Propagate: waves\nthrough the caustic", fontsize=9, color=WAVE_COLOR,
          va="bottom")
    label(ax, z_hand - 0.08, -1.0, "hand-over\nplane (gap)", fontsize=8, va="top", ha="right")
    _finish(ax, (-2.1, 3.5), (-1.9, 2.15), title)


def mach_zehnder_defect(ax, title=None):
    """Sketch of a Mach-Zehnder interferometer with a plate in the
    reference arm and a weak lens with a small defect in the test arm; the
    camera records the interference of both arms (Newton's rings of the
    lens, disturbed by the diffraction pattern of the defect).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    h = 0.3
    z_bs1, z_bs2, z_cam, y_ref = 1.0, 4.6, 5.8, 2.0
    ax.add_patch(_patches().Rectangle((-0.6, -h), 0.6, 2*h, facecolor="0.3", edgecolor="none",
                                      zorder=4))
    label(ax, -0.3, 0.0, "plane\nwave", color="white", fontsize=7, zorder=5)
    band(ax, [0.0, z_bs1], [h, h], [0.0, z_bs1], [-h, -h], color=LASER)
    # test arm: straight through
    band(ax, [z_bs1, z_bs2], [h, h], [z_bs1, z_bs2], [-h, -h], color=TEST)
    z_lens = 2.8
    lens(ax, z_lens, 0.45, thickness=0.12)
    ax.plot(z_lens + 0.06, 0.12, "o", color="0.1", ms=4, zorder=6)
    label(ax, z_lens, -0.6, "lens R = 1 m\nwith a small defect", va="top", fontsize=8, color=TEST)
    # reference arm: up, across, down
    band(ax, [z_bs1 - h, z_bs1 - h, z_bs2 + h, z_bs2 + h], [0.0, y_ref + h, y_ref + h, 0.0],
         [z_bs1 + h, z_bs1 + h, z_bs2 - h, z_bs2 - h], [0.0, y_ref - h, y_ref - h, 0.0],
         color=REFERENCE, alpha=0.15)
    ax.add_patch(_patches().Rectangle((z_lens - 0.07, y_ref - 0.42), 0.14, 0.84, facecolor=GLASS,
                                      edgecolor=EDGE, lw=1, zorder=4))
    label(ax, z_lens, y_ref + 0.5, "2 mm plate", va="bottom", fontsize=8, color=REFERENCE)
    mirror(ax, z_bs1, y_ref, 0.6, np.pi/4)
    mirror(ax, z_bs2, y_ref, 0.6, -np.pi/4)
    band(ax, [z_bs2, z_cam], [h, h], [z_bs2, z_cam], [-h, -h], color="#8e5ba8")
    beam_splitter(ax, z_bs1, 0.0, 0.6, "/", text="splitter", text_dy=-0.45)
    beam_splitter(ax, z_bs2, 0.0, 0.6, "\\", text="combiner", text_dy=-0.45)
    detector(ax, z_cam, 0.5, width=0.08)
    label(ax, z_cam + 0.04, -0.6, "camera", va="top", fontsize=8)
    label(ax, 2.8, y_ref + 0.95, "Parallel(reference arm, test arm)", fontsize=9, va="bottom")
    _finish(ax, (-0.8, 6.5), (-1.25, y_ref + 1.35), title)


def babinet_split(ax, title=None):
    """Sketch of Babinet's principle for a small obstruction: the field
    behind an opaque particle is the unobstructed field minus the field
    that would pass through a hole of the particle's shape. The second part
    is small and lives on its own fine grid.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    s = 1.6
    centers = (0.0, 2.6, 5.2)
    for zc in centers:
        ax.add_patch(mpatches.Rectangle((zc - s/2, -s/2), s, s, facecolor="white", edgecolor="0.6",
                                        lw=0.8, zorder=1))
    # 1: beam with an obstruction
    ax.add_patch(mpatches.Rectangle((centers[0] - 0.65, -0.65), 1.3, 1.3, facecolor=LASER,
                                    alpha=0.45, edgecolor="none", zorder=2))
    ax.add_patch(mpatches.Circle((centers[0] + 0.25, 0.15), 0.12, facecolor="0.1", zorder=3))
    # 2: unobstructed beam
    ax.add_patch(mpatches.Rectangle((centers[1] - 0.65, -0.65), 1.3, 1.3, facecolor=LASER,
                                    alpha=0.45, edgecolor="none", zorder=2))
    # 3: small part on its own fine grid
    zc = centers[2]
    g = 0.24
    for v in np.linspace(-g, g, 7):
        ax.plot([zc + 0.25 + v, zc + 0.25 + v], [0.15 - g, 0.15 + g], color="0.7", lw=0.5, zorder=2)
        ax.plot([zc + 0.25 - g, zc + 0.25 + g], [0.15 + v, 0.15 + v], color="0.7", lw=0.5, zorder=2)
    ax.add_patch(mpatches.Circle((zc + 0.25, 0.15), 0.12, facecolor=LASER, alpha=0.8, zorder=3))
    label(ax, 1.3, 0.0, "=", fontsize=18)
    label(ax, 3.9, 0.0, "−", fontsize=18)
    label(ax, centers[0], -1.0, "field behind\nthe defect", fontsize=8, va="top")
    label(ax, centers[1], -1.0, "unobstructed field\n(coarse grid)", fontsize=8, va="top")
    label(ax, centers[2], -1.0, "field on the defect\n(own fine grid)", fontsize=8, va="top")
    _finish(ax, (-1.0, 6.2), (-1.65, 1.0), title)


def _plano_convex_ray(y0, R, t, n=1.5):
    """A ray parallel to the axis at the height y0 through a spherical
    plano-convex lens, curved front (radius R, vertex at z = 0) and flat back
    at z = t. Returns the vertices (front, back) and the exit direction."""

    zf = R - np.sqrt(R**2 - y0**2)
    p1 = np.array([zf, y0])
    d1 = refract(np.array([1.0, 0.0]), (p1 - [R, 0.0])/R, 1.0, n)
    p2 = p1 + (t - zf)/d1[0]*d1
    d2 = refract(d1, np.array([-1.0, 0.0]), n, 1.0)
    return np.array([p1, p2]), d2


def diode_collimator(ax, astigmatism=True, title=None):
    """Sketch of a laser diode collimated by an asphere and focused by a
    second lens. The emitter radiates from a waist at its facet in one
    direction and from a waist a little in front of it in the other
    (astigmatism); the collimator, stigmatic for the first waist, leaves the
    beam from the second one slightly divergent, and the focusing lens images the two waists to two
    foci.

    Parameters
    ----------
    ax : matplotlib Axes
    astigmatism : bool, optional
        Draw the second waist and the split focus.
    title : str, optional
    """

    mpatches = _patches()
    n, f1, a1 = 1.5, 1.3, 0.85
    sag, _, z_v = _hyperbolic_lens(a1, f1, n, edge=0.06)
    # the collimator: hyperbolic face towards the emitter (mirror image of
    # _hyperbolic_lens), focus at z = 0
    z_flat = f1 + z_v
    yy = np.linspace(-a1, a1, 81)
    pts = np.r_[np.c_[z_flat - z_v - sag(yy), yy], np.c_[np.full(2, z_flat), [a1, -a1]]]
    ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1,
                                  zorder=3))
    z_l2, f2, z_end = 4.6, 1.9, 7.0
    lens(ax, z_l2, 0.9, thickness=0.16)
    ax.add_patch(mpatches.Rectangle((-0.75, -0.18), 0.75, 0.36, facecolor="0.8", edgecolor="0.4",
                                    lw=0.8, zorder=4))
    label(ax, -0.37, -0.25, "laser diode", fontsize=8, va="top")
    for h in np.linspace(-0.7, 0.7, 9):
        verts, e = _lens_ray(h, 0.0, a1, f1, n, z_start=0.0)
        # mirror the collimated-to-focus ray of _lens_ray about the lens
        zq, yq = z_flat - verts[2, 0], verts[2, 1]
        ax.plot([0.0, zq, z_flat, z_l2], [0.0, yq, h, h], color=LASER, lw=0.9, zorder=2)
        ax.plot([z_l2, z_l2 + f2], [h, 0.0], color=LASER, lw=0.9, zorder=2)
        ax.plot([z_l2 + f2, z_end], [0.0, -h*(z_end - z_l2 - f2)/f2], color=LASER, lw=0.6,
                ls=":", zorder=2)
    label(ax, f1 - 0.2, -a1 - 0.12, "asphere\n(collimator)", va="top", fontsize=8)
    label(ax, z_l2, -1.02, "focusing\nlens", va="top", fontsize=8)
    label(ax, (z_flat + z_l2)/2, 0.95, "collimated beam", fontsize=8, color=LASER)
    if astigmatism:
        d = 0.3
        ax.plot(0.0, 0.0, "o", color=REFERENCE, ms=4, zorder=7)
        ax.plot(d, 0.0, "o", color=LASER, ms=4, zorder=7)
        label(ax, -0.05, 0.42, "waist x", fontsize=8, color=REFERENCE, ha="right")
        label(ax, d + 0.05, 0.42, "waist y", fontsize=8, color=LASER, ha="left")
        arrow(ax, 0.0, -0.45, d, -0.45, color="0.2", style="<|-|>")
        label(ax, d/2, -0.58, "Δ", fontsize=8, va="top")
        zf = z_l2 + f2
        dd = 0.45
        ax.plot(zf, 0.0, "o", color=REFERENCE, ms=4, zorder=7)
        ax.plot(zf + dd, 0.0, "o", color=LASER, ms=4, zorder=7)
        arrow(ax, zf, -0.55, zf + dd, -0.55, color="0.2", style="<|-|>")
        label(ax, zf + dd/2, -0.68, "≈ Δ (f₂/f₁)²", fontsize=8, va="top")
        label(ax, zf - 0.05, 0.25, "x focus", fontsize=8, color=REFERENCE, ha="right")
        label(ax, zf + dd + 0.05, 0.25, "y focus", fontsize=8, color=LASER, ha="left")
    _finish(ax, (-0.9, 7.1), (-1.45, 1.15), title)


def fibre_coupling(ax, lens="aspheric", title=None):
    """Sketch of a collimated Gaussian beam focused into a single-mode
    fibre. A spherical lens focuses the outer rays short of the paraxial
    focus (spherical aberration), an asphere brings all of them to one
    point. The coupling efficiency is the overlap of the focused field with
    the fibre mode.

    Parameters
    ----------
    ax : matplotlib Axes
    lens : str, optional
        "aspheric" (a plano-convex lens with a hyperbolic back) or
        "spherical" (a plano-convex lens with the curved side towards the
        beam).
    title : str, optional
    """

    mpatches = _patches()
    n, f, a = 1.5, 2.0, 0.8
    z_lens, w = 1.4, 0.32
    s = np.linspace(-1.0, 1.0, 101)
    # Gaussian beam profile on the left
    ax.plot(0.25 + 0.35*np.exp(-2*s**2/(w/0.75)**2*0.75**2), 0.75*s, color=LASER, lw=1.1,
            zorder=4)
    rays = np.linspace(-0.65, 0.65, 11)
    if lens == "spherical":
        R, t = (n - 1)*f, 0.5
        zz = np.linspace(-a, a, 81)
        front = R - np.sqrt(R**2 - zz**2)
        z_back = z_lens + t
        pts = np.r_[np.c_[z_lens + front, zz], np.c_[np.full(2, z_back), [a, -a]]]
        ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1,
                                      zorder=3))
        z_focus = z_back + f - t/n
        for h in rays:
            verts, e = _plano_convex_ray(h, R, t, n)
            verts = verts + [z_lens, 0.0]
            p_end = verts[1] + (z_focus + 0.5 - verts[1, 0])/e[0]*e
            ax.plot([0.0, verts[0, 0], verts[1, 0], p_end[0]], [h, h, verts[1, 1], p_end[1]],
                    color=LASER, lw=0.9, zorder=2)
        label(ax, z_lens + 0.2, -a - 0.12, "spherical lens", va="top", fontsize=8)
        label(ax, z_focus - 0.75, 0.62, "outer rays focus\nshort (spherical\naberration)",
              fontsize=8, color=STRAY, va="bottom")
    else:
        sag, _, z_v = _hyperbolic_lens(a, f, n)
        yy = np.linspace(-a, a, 81)
        pts = np.r_[np.c_[np.full(2, z_lens), [-a, a]], np.c_[z_lens + z_v + sag(yy[::-1]), yy[::-1]]]
        ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1,
                                      zorder=3))
        z_focus = z_lens + z_v + f
        for h in rays:
            verts, e = _lens_ray(h, 0.0, a, f, n, z_start=0.0)
            verts = verts + [z_lens, 0.0]
            p_end = verts[2] + (z_focus + 0.5 - verts[2, 0])/e[0]*e
            ax.plot([0.0, verts[1, 0], verts[2, 0], p_end[0]], [h, h, verts[2, 1], p_end[1]],
                    color=LASER, lw=0.9, zorder=2)
        label(ax, z_lens + 0.2, -a - 0.12, "asphere", va="top", fontsize=8)
        label(ax, z_focus - 0.75, 0.62, "all rays meet\nin one point", fontsize=8,
              color=EMISSION, va="bottom")
    # fibre: cladding and core, the mode profile on its face
    z_f = z_focus
    ax.add_patch(mpatches.Rectangle((z_f, -0.42), 2.0, 0.84, facecolor="#eeeeee",
                                    edgecolor="0.5", lw=0.8, zorder=1))
    ax.add_patch(mpatches.Rectangle((z_f, -0.07), 2.0, 0.14, facecolor="#f6d7b0",
                                    edgecolor="0.5", lw=0.6, zorder=1.5))
    ax.plot(z_f + 1.25 + 0.35*np.exp(-2*(s*0.42)**2/0.07**2), s*0.42, color=REFERENCE, lw=1.1,
            zorder=4)
    label(ax, z_f + 1.0, -0.55, "single-mode fibre", va="top", fontsize=8)
    label(ax, z_f + 1.25, 0.55, "mode M", fontsize=8, color=REFERENCE, va="bottom")
    label(ax, 0.4, -0.9, "Gaussian\nbeam E", fontsize=8, color=LASER, va="top")
    label(ax, z_f + 1.0, 1.05, "η = |∫ E·M* dA|² / (P_E P_M)", fontsize=9)
    _finish(ax, (-0.1, z_f + 2.1), (-1.25, 1.25), title)


# ---------------------------------------------------------------- fibres (notebooks 721 (light in a fibre) to 726 (fibre link))

CORE = "#cfe3f3"
CLADDING = "#eef4f8"
FIBRE_EDGE = "#4a6f8a"
FIBRE_RAY = "#d6604d"


def _fibre_body(ax, z0, z1, a, b, y0=0.0, core=CORE, clad=CLADDING, zorder=1):
    """A longitudinal section of a fibre around y0: core |y - y0| < a,
    cladding a < |y - y0| < b."""
    P = _patches()
    ax.add_patch(P.Rectangle((z0, y0 - b), z1 - z0, 2*b, facecolor=clad, edgecolor=FIBRE_EDGE, lw=0.8,
                             zorder=zorder))
    ax.add_patch(P.Rectangle((z0, y0 - a), z1 - z0, 2*a, facecolor=core, edgecolor="none",
                             zorder=zorder))
    for s in (-1, 1):
        ax.plot([z0, z1], [y0 + s*a, y0 + s*a], color=FIBRE_EDGE, lw=0.6, ls="--", zorder=zorder + 1)


def _zigzag(z0, z1, y0, slope, a):
    """A meridional ray bouncing between y = -a and y = a."""
    z = np.linspace(z0, z1, 800)
    y = y0 + slope*(z - z0)
    return z, _fold(y, a)


def fibre_types(ax, title=None):
    """Sketch of the three classic fibres (notebook 721, light in a fibre).

    For a step-index multimode, a graded-index multimode and a step-index
    single-mode fibre: the cross section, the index profile n(r) and rays
    in a longitudinal section. In the step-index core rays zigzag at
    different angles and arrive at different times; in the graded core they
    are bent back smoothly, the steep ones travel through the faster outer
    glass and all arrive almost together; the single-mode core is so thin
    that only one mode (no ray picture) propagates.
    """

    P = _patches()
    rows = [("step-index multimode", 0.55, "step"), ("graded-index multimode", 0.55, "graded"),
            ("single mode", 0.12, "step")]
    for i, (name, a, kind) in enumerate(rows):
        y0 = -2.0*i
        b = 0.8
        # cross section
        ax.add_patch(P.Circle((0, y0), b, facecolor=CLADDING, edgecolor=FIBRE_EDGE, lw=0.8))
        if kind == "graded":
            for k, r in enumerate(np.linspace(a, 0.05, 8)):
                c = np.array([0xee, 0xf4, 0xf8]) + (np.array([0x8f, 0xb8, 0xd8]) - [0xee, 0xf4, 0xf8])*(k + 1)/8
                ax.add_patch(P.Circle((0, y0), r, facecolor="#%02x%02x%02x" % tuple(c.astype(int)),
                                      edgecolor="none"))
        else:
            ax.add_patch(P.Circle((0, y0), a, facecolor="#8fb8d8", edgecolor=FIBRE_EDGE, lw=0.6))
        label(ax, 0, y0 - 1.0, name, fontsize=9, va="top")
        # index profile n(r), r vertical
        zp = 1.4
        r = np.linspace(-b, b, 401)
        if kind == "graded":
            n = np.where(np.abs(r) < a, 1 - (r/a)**2, 0.0)
        else:
            n = (np.abs(r) < a).astype(float)
        ax.plot([zp, zp], [y0 - b, y0 + b], color="0.4", lw=0.7)
        ax.plot(zp + 0.5*n, y0 + r, color=FIBRE_EDGE, lw=1.4)
        label(ax, zp + 0.25, y0 + b + 0.12, "n(r)", fontsize=8)
        # longitudinal section with rays
        z0, z1 = 2.6, 8.6
        _fibre_body(ax, z0, z1, a, b*0.85 if a < 0.3 else b, y0)
        ax.plot([z0, z1], [y0, y0], color="0.6", lw=0.5, ls=":", zorder=2)
        if kind == "step" and a > 0.3:
            for s, c in ((0.0, IMAGING), (0.18, "#5aa469"), (0.36, FIBRE_RAY)):
                z, y = _zigzag(z0, z1, 0.0, s, a)
                ax.plot(z, y0 + y, color=c, lw=1.1, zorder=3)
        elif kind == "graded":
            z = np.linspace(z0, z1, 400)
            for amp, c in ((0.0, IMAGING), (0.25, "#5aa469"), (0.48, FIBRE_RAY)):
                ax.plot(z, y0 + amp*np.sin(2*np.pi*(z - z0)/2.0), color=c, lw=1.1, zorder=3)
        else:
            z = np.linspace(z0, z1, 400)
            ax.plot(z, y0 + 0*z, color=FIBRE_RAY, lw=2.0, zorder=3)
            ax.fill_between(z, y0 - 0.2, y0 + 0.2, color=FIBRE_RAY, alpha=0.15, lw=0, zorder=2)
            label(ax, (z0 + z1)/2, y0 + 0.5, "one mode, field wider than the core", fontsize=8)
        # pulses in and out
        zi, zo = z1 + 0.35, z1 + 1.6
        tt = np.linspace(-0.5, 0.5, 200)
        width = {"step": 0.22, "graded": 0.08}[kind] if a > 0.3 else 0.05
        ax.plot(zi + 0.4 + tt*0.9, y0 - 0.4 + 0.8*np.exp(-(tt/0.05)**2), color="0.3", lw=1.0)
        ax.plot(zo + 0.4 + tt*0.9, y0 - 0.4 + 0.8*0.05/width*np.exp(-(tt/width)**2)*min(1, 4*width),
                color="0.3", lw=1.0)
        label(ax, zi + 0.4, y0 - 0.65, "in", fontsize=7)
        label(ax, zo + 0.4, y0 - 0.65, "out", fontsize=7)
    _finish(ax, (-1.0, 11.0), (-5.3, 1.1), title)


def fibre_acceptance(ax, n0=1.0, n1=1.48, n2=1.46, title=None):
    """Sketch of the acceptance angle of a fibre (notebook 721, light in a fibre).

    A ray from the medium n0 hits the flat end face at the angle theta_0,
    is refracted into the core and meets the core-cladding interface at
    90° - theta_1. It is totally reflected if that angle exceeds the
    critical angle arcsin(n2/n1), which gives n0 sin(theta_max) =
    sqrt(n1**2 - n2**2) = NA. A steeper ray (dashed) is partly refracted
    into the cladding at every reflection and lost.
    """

    P = _patches()
    a, b = 1.0, 1.8
    _fibre_body(ax, 0.0, 9.0, a, b)
    ax.plot([0, 0], [-b, b], color=FIBRE_EDGE, lw=1.2, zorder=3)
    label(ax, 8.0, 0.0, "core  $n_1$", fontsize=9)
    label(ax, 8.0, 1.4, "cladding  $n_2$", fontsize=9)
    label(ax, -2.8, 0.4, "$n_0$", fontsize=10)
    # the acceptance cone (exaggerated angles for the drawing)
    th0 = np.radians(30.0)
    th1 = np.arcsin(np.sin(th0)/1.5)
    for s in (-1, 1):
        ax.plot([-3.0, 0], [s*3.0*np.tan(th0), 0], color=ILLUMINATION, lw=0.8, zorder=2)
    ax.add_patch(P.Polygon([[-3.0, 3.0*np.tan(th0)], [0, 0], [-3.0, -3.0*np.tan(th0)]],
                           facecolor=ILLUMINATION, alpha=0.15, edgecolor="none", zorder=1))
    # the edge ray: in at -theta0 from below, refracted, totally reflected
    z_hit = a/np.tan(th1)
    zs = [-3.0, 0.0]
    ys = [-3.0*np.tan(th0), 0.0]
    z, y = 0.0, 0.0
    s = 1
    while z < 9.0:
        z_new = min(z + 2*a/np.tan(th1) if z > 0 else z + z_hit, 9.0)
        y = y + s*np.tan(th1)*(z_new - z)
        z = z_new
        zs.append(z)
        ys.append(y)
        s = -s
    ax.plot(zs, ys, color=FIBRE_RAY, lw=1.4, zorder=4)
    # a steeper ray, refracted out at the first hit
    th0b = np.radians(50.0)
    th1b = np.arcsin(np.sin(th0b)/1.5)
    zb = a/np.tan(th1b)
    ax.plot([-2.0, 0, zb], [-2.0*np.tan(th0b), 0, a], color="0.4", lw=1.0, ls="--", zorder=4)
    ax.plot([zb, zb + 0.7], [a, b], color="0.4", lw=1.0, ls="--", zorder=4)
    label(ax, zb + 0.9, b + 0.2, "steeper: refracted into the cladding", fontsize=8, ha="left")
    # angles
    t = np.linspace(np.pi, np.pi + th0, 20)
    ax.plot(1.4*np.cos(t), 1.4*np.sin(t), color="0.2", lw=0.8)
    label(ax, -1.75, -0.4, r"$\theta_{max}$", fontsize=10)
    t = np.linspace(0, th1, 20)
    ax.plot(1.3*np.cos(t), 1.3*np.sin(t), color="0.2", lw=0.8)
    label(ax, 1.6, 0.2, r"$\theta_1$", fontsize=9)
    label(ax, zs[2], a - 0.3, r"$\geq\theta_c$", fontsize=9, va="top")
    label(ax, 4.5, -2.35, r"TIR for $\sin(90° - \theta_1) \geq n_2/n_1$:   "
          r"$n_0 \sin\theta_{max} = \sqrt{n_1^2 - n_2^2} = \mathrm{NA}$", fontsize=10)
    _finish(ax, (-3.3, 9.4), (-2.7, 2.4), title)


def skew_ray_end_view(ax, title=None):
    """Sketch of a meridional and a skew ray seen along the fibre axis
    (notebook 721, light in a fibre).

    The meridional ray passes through the axis and stays in one plane. The
    skew ray never meets the axis: its projection is a polygon of equal
    chords that touches an inner circle of radius r_min (its caustic). The
    angular momentum l_bar = n1 sin(theta_z) r_min/a is conserved, and
    together with beta_bar = n1 cos(theta_z) it decides whether the ray is
    bound, tunnelling or refracting.
    """

    P = _patches()
    a = 1.0
    for x0, name in ((0.0, "meridional"), (2.7, "skew")):
        ax.add_patch(P.Circle((x0, 0), 1.35, facecolor=CLADDING, edgecolor=FIBRE_EDGE, lw=0.8))
        ax.add_patch(P.Circle((x0, 0), a, facecolor=CORE, edgecolor=FIBRE_EDGE, lw=0.8))
        label(ax, x0, -1.6, name, fontsize=9)
    ax.plot([-a, a], [0.3*0, 0], color=FIBRE_RAY, lw=1.4)
    ax.plot([-0.7*a, 0.7*a], [-0.714*a, 0.714*a], color=FIBRE_RAY, lw=0.6, alpha=0.4)
    ax.plot(0, 0, "k+", ms=6)
    # skew ray: chords at the distance rmin
    rmin = 0.55
    phi0 = np.arccos(rmin)
    ang = np.arange(9)*2*phi0 + 0.3
    ax.plot(2.7 + a*np.cos(ang), a*np.sin(ang), color=FIBRE_RAY, lw=1.2)
    ax.add_patch(P.Circle((2.7, 0), rmin, facecolor="none", edgecolor="0.4", lw=0.7, ls=":"))
    ax.plot([2.7, 2.7 + rmin*np.cos(0.3 + phi0)], [0, rmin*np.sin(0.3 + phi0)], color="0.3", lw=0.8)
    label(ax, 2.7 + 0.1, 0.32, r"$r_{min}$", fontsize=9, ha="left")
    ax.plot(2.7, 0, "k+", ms=6)
    _finish(ax, (-1.6, 4.3), (-1.85, 1.5), title)


def slab_transverse_resonance(ax, title=None):
    """Sketch of a ray in a slab waveguide and the transverse resonance
    condition (notebook 722, fibre modes).

    A plane wave bounces between the two interfaces at the angle theta to
    the axis. After a round trip across the slab (thickness d) its phase has
    grown by 2 k n1 d sin(theta) minus the two phase shifts 2 phi of total
    internal reflection; the wave repeats itself (and is a mode) only when
    this is a multiple of 2 pi. The propagation constant is
    beta = k n1 cos(theta).
    """

    d = 1.0
    _fibre_body(ax, 0, 8.0, d/2, 1.2)
    th = np.radians(22.0)
    z, y = _zigzag(0.0, 8.0, -0.5, np.tan(th), d/2)
    ax.plot(z, y, color=FIBRE_RAY, lw=1.4, zorder=3)
    # wavefronts perpendicular to the upgoing ray
    for zc in (1.0, 1.3, 1.6):
        yc = -0.5 + np.tan(th)*(zc - 0.0)
        u = np.array([-np.sin(th), np.cos(th)])*0.22
        ax.plot([zc - u[0], zc + u[0]], [yc - u[1], yc + u[1]], color="0.3", lw=0.9, zorder=4)
    arrow(ax, 0.2, -0.95, 1.2, -0.95, color="0.3", text=r"$\beta = k n_1\cos\theta$",
          text_pos=(1.5, -0.95), ha="left")
    label(ax, 3.0, 0.0, r"$n_1$", fontsize=10)
    label(ax, 7.0, 0.85, r"$n_2$", fontsize=10)
    label(ax, 7.0, -0.85, r"$n_2$", fontsize=10)
    arrow(ax, 8.3, -0.5, 8.3, 0.5, style="<|-|>", color="0.3", text="d", text_pos=(8.5, 0.0))
    t = np.linspace(0, th, 20)
    ax.plot(0.0 + 0.7*np.cos(t) + 0.0, -0.5 + 0.7*np.sin(t), color="0.2", lw=0.8)
    label(ax, 0.85, -0.38, r"$\theta$", fontsize=9)
    label(ax, 4.0, 1.55, r"mode: $2 k n_1 d \sin\theta - 2\varphi_{TIR}(\theta) = 2\pi m$", fontsize=10)
    _finish(ax, (-0.2, 9.0), (-1.3, 1.9), title)


def dispersion_mechanisms(ax, title=None):
    """Sketch of the three ways a pulse spreads in a fibre (notebooks 723 (dispersion in fibres)
    and 724 (pulse broadening)).

    Intermodal: the same wavelength in different modes (ray angles) takes
    different times. Chromatic: different wavelengths of the source travel
    at different group velocities, through the glass (material dispersion)
    and through the change of the mode with the wavelength (waveguide
    dispersion). Polarization mode: the two polarizations of the single mode
    see a small random birefringence.
    """

    rows = [("intermodal", ("modes", (IMAGING, "#5aa469", FIBRE_RAY))),
            ("chromatic", ("wavelengths", ("#3b4cc0", "#5aa469", "#b40426"))),
            ("polarization mode", ("polarizations", ("#8e5ba8", "#e0a000")))]
    for i, (name, (what, colors)) in enumerate(rows):
        y0 = -1.6*i
        _fibre_body(ax, 1.5, 6.5, 0.25, 0.45, y0)
        tt = np.linspace(-0.4, 0.4, 200)
        ax.plot(0.5 + tt, y0 - 0.35 + 0.7*np.exp(-(tt/0.08)**2), color="0.25", lw=1.2)
        for k, c in enumerate(colors):
            shift = (k - (len(colors) - 1)/2)*0.22
            ax.plot(7.6 + shift + tt, y0 - 0.35 + 0.55*np.exp(-(tt/0.08)**2), color=c, lw=1.2)
        label(ax, -0.2, y0, name, fontsize=9, ha="right")
        label(ax, 4.0, y0 + 0.62, f"different {what}, different group delays", fontsize=8)
    _finish(ax, (-2.8, 8.6), (-3.9, 1.0), title)


def fibre_bragg_grating(ax, title=None):
    """Sketch of a fibre Bragg grating (notebook 725, fibre Bragg gratings).

    A periodic index modulation of period Lambda in the core reflects the
    narrow band around the Bragg wavelength lambda_B = 2 n_eff Lambda, where
    the reflections from all grating planes add in phase, and transmits the
    rest: a broadband input leaves a line in reflection and a notch in
    transmission.
    """

    P = _patches()
    a, b = 0.35, 0.8
    _fibre_body(ax, 0.0, 9.0, a, b)
    for z in np.arange(3.0, 6.0, 0.18):
        ax.add_patch(P.Rectangle((z, -a), 0.09, 2*a, facecolor="#4a87b8", edgecolor="none", alpha=0.8,
                                 zorder=2))
    arrow(ax, 3.0, -a - 0.2, 3.36, -a - 0.2, style="<|-|>", color="0.3")
    label(ax, 3.2, -a - 0.45, r"$2\Lambda$", fontsize=8)
    label(ax, 4.5, b + 0.25, r"$\lambda_B = 2 n_{eff}\Lambda$", fontsize=10)

    def spectrum(z0, y0, kind, text):
        x = np.linspace(-0.8, 0.8, 300)
        line = np.exp(-(x/0.06)**2)
        s = {"in": 0.6*np.exp(-(x/0.6)**2), "r": 0.6*np.exp(-(x/0.6)**2)*line,
             "t": 0.6*np.exp(-(x/0.6)**2)*(1 - line)}[kind]
        ax.plot([z0 - 0.85, z0 + 0.85], [y0, y0], color="0.5", lw=0.6)
        ax.plot(z0 + x, y0 + s, color=FIBRE_RAY, lw=1.2)
        label(ax, z0, y0 - 0.2, text, fontsize=8)

    spectrum(0.9, 1.3, "in", "input")
    spectrum(0.9, -1.9, "r", "reflected")
    spectrum(8.0, 1.3, "t", "transmitted")
    arrow(ax, 0.1, 0.0, 1.6, 0.0, color=FIBRE_RAY, lw=1.4)
    arrow(ax, 3.0, -0.15, 1.6, -0.15, color="#3b4cc0", lw=1.2)
    arrow(ax, 6.2, 0.0, 8.0, 0.0, color=FIBRE_RAY, lw=1.4)
    _finish(ax, (-0.3, 9.3), (-2.4, 2.1), title)


def fibre_link(ax, title=None):
    """Sketch of a basic intensity modulated fibre link (notebook 726).

    A laser driven by the bit pattern (directly or through an external
    modulator), connectors and splices, fibre spans, a photodiode (PIN or
    APD) with a transimpedance amplifier, a filter and the decision circuit
    that samples the eye at the bit centre against a threshold.
    """

    P = _patches()

    def box(z, y, w, h, text, color="0.92"):
        ax.add_patch(P.FancyBboxPatch((z, y - h/2), w, h, boxstyle="round,pad=0.05", facecolor=color,
                                      edgecolor="0.3", lw=0.9))
        label(ax, z + w/2, y, text, fontsize=8)

    # bits
    bits = [1, 0, 1, 1, 0, 0, 1, 0]
    zb = np.repeat(np.arange(len(bits) + 1)*0.18, 2)[1:-1] - 0.1
    yb = np.repeat(bits, 2)*0.4 + 0.9
    ax.plot(zb, yb, color="0.2", lw=1.0)
    label(ax, 0.6, 1.55, "data 1011 0010", fontsize=8)
    arrow(ax, 0.6, 0.85, 0.6, 0.35, color="0.3")
    box(0.0, 0.0, 1.3, 0.6, "laser +\nmodulator", "#fde2d6")
    # fibre spans with a splice and connectors
    z = 1.4
    ax.plot([z, 2.0], [0, 0], color=FIBRE_EDGE, lw=2.0)
    ax.add_patch(P.Rectangle((2.0, -0.12), 0.15, 0.24, facecolor="0.4"))
    label(ax, 2.07, -0.35, "connector", fontsize=7)
    for zc in (3.2, 4.6):
        ax.add_patch(P.Circle((zc, 0), 0.4, facecolor="none", edgecolor=FIBRE_EDGE, lw=1.6))
        ax.add_patch(P.Circle((zc, 0), 0.32, facecolor="none", edgecolor=FIBRE_EDGE, lw=1.0))
    ax.plot([2.15, 2.8], [0, 0], color=FIBRE_EDGE, lw=2.0)
    ax.plot([3.6, 4.2], [0, 0], color=FIBRE_EDGE, lw=2.0)
    ax.plot(3.9, 0, "x", color="0.2", ms=6)
    label(ax, 3.9, -0.35, "splice", fontsize=7)
    label(ax, 3.9, 0.7, "fibre: loss, dispersion", fontsize=8)
    ax.plot([5.0, 5.6], [0, 0], color=FIBRE_EDGE, lw=2.0)
    ax.add_patch(P.Rectangle((5.6, -0.12), 0.15, 0.24, facecolor="0.4"))
    box(5.85, 0.0, 1.2, 0.6, "PIN / APD\n+ amplifier", "#d9e8f5")
    arrow(ax, 7.1, 0, 7.4, 0, color="0.3")
    box(7.45, 0.0, 0.8, 0.6, "filter", "#e5f0e2")
    arrow(ax, 8.3, 0, 8.6, 0, color="0.3")
    box(8.65, 0.0, 1.1, 0.6, "decision\n(sample, threshold)", "#efe6f4")
    # eye
    t = np.linspace(0, 2, 200)
    for b0, b1 in ((0, 0), (0, 1), (1, 0), (1, 1)):
        y = b0 + (b1 - b0)*(0.5 - 0.5*np.cos(np.pi*np.clip(t - 0.5, 0, 1)))
        y2 = b1 + (b0 - b1)*(0.5 - 0.5*np.cos(np.pi*np.clip(t - 1.5, 0, 1)))
        yy = np.where(t < 1.5, y, y2)
        ax.plot(8.3 + 0.5*t, 0.95 + 0.45*yy, color="#2a7ab9", lw=0.8)
    label(ax, 8.8, 1.65, "eye diagram", fontsize=8)
    _finish(ax, (-0.3, 10.0), (-0.65, 1.85), title)


def _two_mirror_mode(L, R1, R2, wavelength):
    """Waist position z0 (from mirror 1) and Rayleigh length of the eigenmode
    of a two mirror resonator (Kogelnik and Li)."""

    g1, g2 = 1 - L/R1, 1 - L/R2
    s = g1 + g2 - 2*g1*g2
    z_R = L*np.sqrt(g1*g2*(1 - g1*g2))/abs(s)
    z0 = L*g2*(1 - g1)/s
    return z0, z_R


def _mode_wavefront(ax, z, z0, z_R, h, color="0.3", lw=0.9, zorder=3):
    """Spherical phase front of a Gaussian beam through the axial point z."""

    dz = z - z0
    yy = np.linspace(-h, h, 41)
    if abs(dz) < 1e-9:
        ax.plot(np.full_like(yy, z), yy, color=color, lw=lw, zorder=zorder)
        return
    R = dz*(1 + (z_R/dz)**2)
    yy = yy[np.abs(yy) < 0.98*abs(R)]
    ax.plot(z - np.sign(R)*(abs(R) - np.sqrt(R**2 - yy**2)), yy, color=color, lw=lw,
            zorder=zorder)


RESONATORS = {"plane-parallel": (40.0, 40.0), "plane-concave": (np.inf, 4.0),
              "confocal": (2.04, 2.04), "concentric": (1.04, 1.04)}


def resonator_types(ax, kind="confocal", title=None):
    """Sketch of a two mirror resonator of length 2 with its Gaussian
    eigenmode (shaded, the radius w(z)), phase fronts that fit the mirrors
    and the centres of curvature C1 and C2 of the mirrors (notebook 111, ABCD matrices).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : str, optional
        "plane-parallel" (nearly flat mirrors, R = 20 L), "plane-concave"
        (R2 = 2 L), "confocal" (R = 1.02 L) or "concentric" (R = 0.52 L):
        the four resonators of notebook 111 (ABCD matrices) in units of L/2.
    title : str, optional
    """

    L, h, wl = 2.0, 0.85, 0.15
    R1, R2 = RESONATORS[kind]
    g1, g2 = 1 - L/R1, 1 - L/R2
    z0, z_R = _two_mirror_mode(L, R1, R2, wl)
    w0 = np.sqrt(wl*z_R/np.pi)
    z = np.linspace(0.0, L, 201)
    w = w0*np.sqrt(1 + ((z - z0)/z_R)**2)
    band(ax, z, w, z, -w, color=LASER, alpha=0.25, edges=True)
    for zw in np.linspace(0.12, L - 0.12, 6):
        _mode_wavefront(ax, zw, z0, z_R, 1.15*w0*np.sqrt(1 + ((zw - z0)/z_R)**2),
                        color=LASER, lw=0.8)
    for z_v, R in ((0.0, R1), (L, -R2)):
        if np.isinf(R):
            ax.plot([z_v, z_v], [-h, h], color="0.25", lw=3.0, zorder=4)
        else:
            _mirror_arc(ax, z_v, R, -h, h)
    centres = [(R1, "C₁", 1), (L - R2, "C₂", -1)]
    if kind == "concentric":
        ax.plot([R1, L - R2], [0.0, 0.0], "o", color=REFERENCE, ms=4, zorder=6)
        label(ax, L/2, -0.18, "C₁ ≈ C₂", fontsize=8, color=REFERENCE, va="top")
    else:
        for zc, name, side in centres:
            if -0.7 < zc < L + 0.7:
                ax.plot(zc, 0.0, "o", color=REFERENCE, ms=4, zorder=6)
                label(ax, zc + side*0.1, 0.0, name, fontsize=8, color=REFERENCE,
                      ha="left" if side > 0 else "right")
    far = [name for zc, name, side in centres if np.isfinite(zc) and not -0.7 < zc < L + 0.7]
    if far:
        label(ax, L/2, -1.2, " and ".join(far) + " far outside", fontsize=8, color=REFERENCE)
    label(ax, 0.0, h + 0.12, "M₁", fontsize=8, va="bottom")
    label(ax, L, h + 0.12, "M₂", fontsize=8, va="bottom")
    label(ax, L/2, 1.25, f"$g_1$ = {g1:.2f}, $g_2$ = {g2:.2f}", fontsize=8)
    _finish(ax, (-0.95, L + 0.95), (-1.45, 1.45), title if title is not None else kind)


def resonator_unfolded(ax, R=3.0, L=1.6, round_trips=3, title=None):
    """Sketch of a two mirror resonator and the same resonator unfolded into
    a periodic sequence of lenses with f = R/2 (notebook 111, ABCD matrices). One ray is
    traced through both: the bounces inside the resonator are the passes
    through the lenses, and one round trip is one period of the lens guide.

    Parameters
    ----------
    ax : matplotlib Axes
    R : number, optional
        Radius of both mirrors.
    L : number, optional
        Resonator length.
    round_trips : int, optional
        Number of round trips drawn.
    title : str, optional
    """

    f, h = R/2, 0.75
    z_end = 2*L*round_trips
    lenses = [(k*L, f) for k in range(1, 2*round_trips)]
    z_u, y_u = paraxial_ray(lenses, 0.0, 0.42, -0.12, z_end)
    y_top = 2.6
    # top: the resonator, the ray folded back between the mirrors
    for z_v, Rm in ((0.0, R), (L, -R)):
        yy = np.linspace(-h, h, 41)
        ax.plot(_sag(z_v, Rm, yy), y_top + yy, color="0.25", lw=3.0, zorder=4)
    z_fold = z_u - 2*L*np.floor(z_u/(2*L))
    z_fold = np.where(z_fold > L, 2*L - z_fold, z_fold)
    ax.plot(z_fold, y_top + y_u, color=IMAGING, lw=1.0, zorder=3)
    label(ax, 0.0, y_top + h + 0.12, "M₁", fontsize=8, va="bottom")
    label(ax, L, y_top + h + 0.12, "M₂", fontsize=8, va="bottom")
    arrow(ax, 0.0, y_top - h - 0.2, L, y_top - h - 0.2, style="<|-|>", text="L",
          text_pos=(L/2, y_top - h - 0.36))
    label(ax, L + 0.45, y_top + 0.35, "a ray bouncing between two mirrors of radius R …",
          fontsize=9, ha="left")
    label(ax, L + 0.45, y_top - 0.15, "… is a ray through lenses with f = R/2 at the distance L:",
          fontsize=9, ha="left")
    label(ax, L + 0.45, y_top - 0.6,
          r"round trip $M = M_1\,P(L)\,M_2\,P(L)$, stable for $|A + D|/2 < 1$",
          fontsize=9, ha="left")
    # bottom: the unfolded lens guide
    for k, (zl, _) in enumerate(lenses):
        lens(ax, zl, h, thickness=0.12, text="M₂" if k % 2 == 0 else "M₁", text_y=-h - 0.08)
    lens(ax, 0.0, h, thickness=0.12, color="#e6eef5", text="M₁", text_y=-h - 0.08)
    ax.plot(z_u, y_u, color=IMAGING, lw=1.0, zorder=3)
    ax.axhline(0.0, color="0.6", lw=0.6, ls="-.", zorder=0)
    for k in range(round_trips + 1):
        ax.plot([2*k*L, 2*k*L], [h + 0.05, h + 0.3], color="0.4", lw=0.8)
    for k in range(round_trips):
        arrow(ax, 2*k*L, h + 0.18, 2*(k + 1)*L, h + 0.18, style="<|-|>", color="0.4", lw=0.8)
        label(ax, (2*k + 1)*L, h + 0.33, f"round trip {k + 1}", fontsize=8, va="bottom",
              color="0.3")
    _finish(ax, (-0.3, z_end + 0.3), (-h - 0.45, y_top + h + 0.4), title)


def folded_resonator(ax, theta=20.0, title=None):
    """Sketch of a folded three mirror resonator (notebook 111, ABCD matrices): a plane end
    mirror M1, the distance d1 to a concave folding mirror hit at the angle
    of incidence theta, and the arm d to a second plane end mirror M2. The
    plane of the drawing is the tangential plane; the sagittal direction
    points out of it. The folding mirror focuses with R cos(theta)/2 in the
    tangential and R/(2 cos(theta)) in the sagittal plane.

    Parameters
    ----------
    ax : matplotlib Axes
    theta : number, optional
        Angle of incidence on the folding mirror in degrees.
    title : str, optional
    """

    th = np.deg2rad(theta)
    d1, d, R = 3.4, 3.0, 5.0
    P = np.array([d1, 0.0])                     # vertex of the folding mirror
    u2 = np.array([-np.cos(2*th), np.sin(2*th)])  # direction of the second arm
    Q = P + d*u2                                 # second end mirror
    nrm = np.array([-np.cos(th), np.sin(th)])    # mirror normal, towards the beams
    # beams: a thick translucent line and the axis
    for A, B in (((0.0, 0.0), P), (P, Q)):
        ax.plot([A[0], B[0]], [A[1], B[1]], color=LASER, lw=7, alpha=0.25,
                solid_capstyle="butt", zorder=1)
        ax.plot([A[0], B[0]], [A[1], B[1]], color=LASER, lw=1.0, zorder=2)
    # end mirrors, perpendicular to the beams
    h = 0.45
    ax.plot([0.0, 0.0], [-h, h], color="0.25", lw=3.0, zorder=4)
    t2 = np.array([-u2[1], u2[0]])
    ax.plot([Q[0] - h*t2[0], Q[0] + h*t2[0]], [Q[1] - h*t2[1], Q[1] + h*t2[1]], color="0.25",
            lw=3.0, zorder=4)
    # concave folding mirror: arc of radius R about P + R*nrm
    C = P + R*nrm
    phi0 = np.arctan2(-nrm[1], -nrm[0])
    phi = phi0 + np.linspace(-0.6, 0.6, 41)/R
    ax.plot(C[0] + R*np.cos(phi), C[1] + R*np.sin(phi), color="0.25", lw=3.0, zorder=4)
    # normal and angles
    ax.plot([P[0], P[0] + 1.3*nrm[0]], [P[1], P[1] + 1.3*nrm[1]], color="0.4", lw=0.8, ls="--",
            zorder=2)
    for a0, a1, txt in ((np.pi, np.pi - th, "θ"), (np.pi - th, np.pi - 2*th, "θ")):
        aa = np.linspace(a0, a1, 20)
        ax.plot(P[0] + 0.85*np.cos(aa), P[1] + 0.85*np.sin(aa), color="0.2", lw=0.8, zorder=5)
        am = (a0 + a1)/2
        label(ax, P[0] + 1.12*np.cos(am), P[1] + 1.12*np.sin(am), txt, fontsize=9)
    label(ax, 0.0, -h - 0.1, "M₁ (plane)", fontsize=8, va="top")
    label(ax, Q[0] - 0.1, Q[1] + 0.45, "M₂ (plane)", fontsize=8, va="bottom")
    label(ax, P[0] + 0.2, -0.7, f"folding mirror, radius R\nhit at θ = {theta:.0f}°",
          fontsize=8, va="top", ha="left")
    label(ax, d1/2, -0.28, "d₁", fontsize=9, va="top")
    label(ax, (P[0] + Q[0])/2 + 0.35*t2[0], (P[1] + Q[1])/2 + 0.35*t2[1], "d",
          fontsize=9)
    # tangential and sagittal directions on the first arm
    zt = 0.7
    arrow(ax, zt, -0.42, zt, 0.42, style="<|-|>", color=REFERENCE)
    label(ax, zt + 0.12, 0.3, "t", fontsize=9, color=REFERENCE, ha="left")
    zs = 1.5
    ax.plot(zs, 0.0, "o", ms=9, mfc="white", mec=STRAY, mew=1.2, zorder=6)
    ax.plot(zs, 0.0, "o", ms=2.5, color=STRAY, zorder=7)
    label(ax, zs + 0.18, 0.3, "s", fontsize=9, color=STRAY, ha="left")
    x0 = P[0] + 1.6
    label(ax, x0, 1.55, "tangential (t, in the plane of the drawing):", fontsize=9, ha="left",
          color=REFERENCE)
    label(ax, x0 + 0.2, 1.15, r"$f_t = R\cos\theta/2$  (shorter)", fontsize=9, ha="left",
          color=REFERENCE)
    label(ax, x0, 0.6, "sagittal (s, out of the plane):", fontsize=9, ha="left", color=STRAY)
    label(ax, x0 + 0.2, 0.2, r"$f_s = R/(2\cos\theta)$  (longer)", fontsize=9, ha="left",
          color=STRAY)
    _finish(ax, (-0.5, x0 + 3.6), (-1.35, Q[1] + 0.8), title)


# ---------------------------------------------------------------------------
# spectroscopy (notebooks 910 (grating and prism spectrometers), 911 (Fourier transform spectroscopy), 912 (Fabry–Perot and filters), 913 (spectral lines and absorption) and 915 (imaging spectroscopy))
# ---------------------------------------------------------------------------

_SPECTRUM = {"blue": "#3b5bdb", "green": "#2f9e44", "red": "#e03131"}


def _arc_through(ax, p0, p1, bulge, color="0.25", lw=3.0, zorder=4, n=41):
    """Draw a circular arc from p0 to p1 whose middle is displaced by bulge
    along the left normal of p0 -> p1 (a curved mirror seen edge on)."""

    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = np.linspace(0.0, 1.0, n)
    v = p1 - p0
    nrm = np.array([-v[1], v[0]])/np.hypot(*v)
    pts = p0[None] + t[:, None]*v[None] + (4*bulge*t*(1 - t))[:, None]*nrm[None]
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, zorder=zorder, solid_capstyle="butt")
    return pts


def _sawtooth(ax, p0, p1, n=9, depth=0.06, color="0.25", lw=1.4, zorder=4):
    """A ruled grating seen edge on: a sawtooth from p0 to p1 with teeth on
    the left of p0 -> p1."""

    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    v = p1 - p0
    nrm = np.array([-v[1], v[0]])/np.hypot(*v)
    pts = [p0]
    for i in range(n):
        b = p0 + v*(i + 0.75)/n + depth*nrm
        c = p0 + v*(i + 1)/n
        pts += [b, c]
    pts = np.array(pts)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, zorder=zorder)
    back = np.array([p0, p1, p1 - 0.08*nrm, p0 - 0.08*nrm])
    ax.add_patch(_patches().Polygon(back, closed=True, facecolor="#d9d9d9", edgecolor="0.4",
                                    lw=0.6, zorder=zorder - 0.5))


def _reflect(d, nrm):
    return d - 2*np.dot(d, nrm)*nrm


def _circle_hit(p, d, c, R, far=False):
    """Intersection of the ray p + t d (t > 0) with the circle (c, R)."""
    q = p - c
    b = np.dot(q, d)
    disc = b*b - (np.dot(q, q) - R*R)
    if disc < 0:
        return None
    ts = sorted([-b - np.sqrt(disc), -b + np.sqrt(disc)])
    ts = [t for t in ts if t > 1e-9]
    if not ts:
        return None
    return p + (ts[-1] if far else ts[0])*d


def _segment_hit(p, d, a, b):
    """Intersection of the ray p + t d with the segment a-b (or None)."""
    v = b - a
    m = np.array([[d[0], -v[0]], [d[1], -v[1]]])
    if abs(np.linalg.det(m)) < 1e-12:
        return None
    t, s = np.linalg.solve(m, a - p)
    if t <= 1e-9 or s < 0 or s > 1:
        return None
    return p + t*d


def spectrometer_layout(ax, kind="czerny_turner", title=None):
    """Sketch of a dispersive spectrometer (notebook 910, grating and prism spectrometers).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"czerny_turner", "prism_grating"}, optional
        "czerny_turner": the folded (W) Czerny-Turner with entrance slit,
        collimating mirror, plane grating, camera mirror and detector, three
        wavelengths dispersed. "prism_grating": a prism refracting the
        colours by different angles (blue most) next to a reflection grating
        with the angles alpha and beta of m lambda = d (sin alpha + sin beta)
        and the orders 0 and 1 (red most).
    title : str, optional
    """

    mpatches = _patches()
    cols = [_SPECTRUM["blue"], _SPECTRUM["green"], _SPECTRUM["red"]]
    if kind == "prism_grating":
        # prism: an apex-up triangle, rays traced with the law of refraction
        apex, base_l, base_r = np.array([1.2, 1.1]), np.array([0.2, -0.6]), np.array([2.2, -0.6])
        ax.add_patch(mpatches.Polygon([apex, base_l, base_r], closed=True, facecolor=GLASS,
                                      edgecolor=EDGE, lw=1.2, zorder=3))
        p0 = np.array([-1.0, -0.35])
        d0 = np.array([np.cos(0.32), np.sin(0.32)])
        hit = _segment_hit(p0, d0, base_l, apex)
        ax.plot([p0[0], hit[0]], [p0[1], hit[1]], color="0.3", lw=2.0, zorder=4)
        label(ax, -0.95, -0.15, "white\nlight", fontsize=8, ha="left", va="bottom")
        for n_glass, c in zip((1.72, 1.66, 1.60), cols):
            v = apex - base_l
            nrm = np.array([-v[1], v[0]])/np.hypot(*v)      # outward, against d0
            d1 = refract(d0, nrm, 1.0, n_glass)
            h2 = _segment_hit(hit, d1, apex, base_r)
            v2 = base_r - apex
            nrm2 = np.array([-v2[1], v2[0]])/np.hypot(*v2)  # outward
            d2 = refract(d1, -nrm2, n_glass, 1.0)
            ax.plot([hit[0], h2[0]], [hit[1], h2[1]], color=c, lw=1.0, zorder=5)
            ax.plot([h2[0], h2[0] + 2.0*d2[0]], [h2[1], h2[1] + 2.0*d2[1]], color=c, lw=1.6,
                    zorder=5)
        arrow(ax, 0.2, -0.85, 2.2, -0.85, style="<->", text="base $b$", text_pos=(1.2, -1.05),
              fontsize=9)
        label(ax, 1.2, -1.45, r"prism: $R = b\,dn/d\lambda$, blue bent most", fontsize=9)
        # grating: horizontal, rays meet at g
        g = np.array([6.2, 0.0])
        _sawtooth(ax, (4.9, 0.0), (7.5, 0.0), n=12, depth=0.07)
        ax.plot([g[0], g[0]], [0.0, 2.0], color="0.4", lw=0.8, ls="--")
        label(ax, g[0] + 0.08, 1.9, "normal", fontsize=8, ha="left", rotation=90, va="top")
        alpha = np.radians(35)
        d_in = np.array([np.sin(alpha), -np.cos(alpha)])
        p_in = g - 2.0*d_in
        ax.plot([p_in[0], g[0]], [p_in[1], g[1]], color="0.3", lw=2.0, zorder=4)
        t = np.linspace(-alpha, 0, 20)
        ax.plot(g[0] + 0.9*np.sin(t), 0.9*np.cos(t), color="0.3", lw=0.8)
        label(ax, g[0] - 0.42, 1.05, r"$\alpha$", fontsize=10)
        # order 0: specular
        d0r = np.array([np.sin(alpha), np.cos(alpha)])
        ax.plot([g[0], g[0] + 2.0*d0r[0]], [0, 2.0*d0r[1]], color="0.55", lw=1.6, zorder=4)
        label(ax, g[0] + 2.1*d0r[0] + 0.05, 2.1*d0r[1], "$m = 0$", fontsize=8, ha="left")
        # order 1: m lambda/d = sin(alpha) + sin(beta), beta on the side of alpha when > 0
        for lam_d, c in zip((0.45, 0.62, 0.80), cols):
            sb = lam_d - np.sin(alpha)
            beta = np.arcsin(sb)
            d1 = np.array([-np.sin(beta), np.cos(beta)])
            ax.plot([g[0], g[0] + 2.0*d1[0]], [0, 2.0*d1[1]], color=c, lw=1.6, zorder=5)
        label(ax, g[0] - 0.55, 2.2, "$m = 1$", fontsize=8, ha="right")
        bb = np.arcsin(0.80 - np.sin(alpha))
        t = np.linspace(0, bb, 20)
        ax.plot(g[0] - 1.25*np.sin(t), 1.25*np.cos(t), color=_SPECTRUM["red"], lw=0.8)
        label(ax, g[0] - 0.45*np.sin(bb) - 0.55, 1.45, r"$\beta$", fontsize=10,
              color=_SPECTRUM["red"])
        label(ax, 6.2, -0.55, "reflection grating, period $d$", fontsize=9, va="top")
        label(ax, 6.2, -1.45, r"$m\lambda = d(\sin\alpha + \sin\beta)$, $R = mN$, red bent most",
              fontsize=9)
        _finish(ax, (-1.2, 8.7), (-1.8, 2.6), title)
        return
    if kind != "czerny_turner":
        raise ValueError("kind must be 'czerny_turner' or 'prism_grating'")
    s = np.array([0.35, 0.0])
    ma, mb = np.array([-0.65, 3.0]), np.array([0.65, 3.3])
    v = np.array([2.35, -2.8])
    ga, gb = ma + v, mb + v
    # slit to collimator: diverging cone
    band(ax, [s[0], ma[0]], [s[1], ma[1]], [s[0], mb[0]], [s[1], mb[1]], color="0.55", alpha=0.25)
    band(ax, [ma[0], ga[0]], [ma[1], ga[1]], [mb[0], gb[0]], [mb[1], gb[1]], color="0.55",
         alpha=0.25)
    _arc_through(ax, ma, mb, -0.12)
    label(ax, -1.05, 3.55, "collimating\nmirror", fontsize=9, va="bottom")
    ax.plot([s[0] - 0.4, s[0] - 0.04], [0.0, 0.0], color=METAL, lw=4, solid_capstyle="butt")
    ax.plot([s[0] + 0.04, s[0] + 0.4], [0.0, 0.0], color=METAL, lw=4, solid_capstyle="butt")
    label(ax, s[0], -0.35, "entrance\nslit", fontsize=9, va="top")
    _sawtooth(ax, ga, gb, n=8, depth=0.06)
    label(ax, (ga[0] + gb[0])/2, -0.35, "plane grating", fontsize=9, va="top")
    # dispersed collimated beams to the camera mirror and the foci: the
    # mirror is an arc spanning the beams, and every beam edge ends on it
    w0 = np.array([2.6, 2.75])
    foci = [np.array([5.45, 0.15]), np.array([4.95, 0.15]), np.array([4.45, 0.15])]
    dirs = []
    for k in range(len(cols)):
        ang = np.radians((k - 1)*6.0)
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        dirs.append(rot @ w0)
    ends = np.array([p + w for w in dirs for p in (ga, gb)])
    lo, hi = ends[np.argmin(ends[:, 0])], ends[np.argmax(ends[:, 0])]
    p0, p1 = lo - np.array([0.05, 0.0]), hi + np.array([0.05, 0.0])
    t = np.linspace(0.0, 1.0, 201)
    chord = p1 - p0
    nrm = np.array([-chord[1], chord[0]])/np.hypot(*chord)
    arc = p0[None] + t[:, None]*chord[None] + (4*(-0.15)*t*(1 - t))[:, None]*nrm[None]

    def on_mirror(p, d):
        """First crossing of the ray p + s d (s > 0) with the arc polyline."""
        best = None
        for q0, q1 in zip(arc[:-1], arc[1:]):
            e = q1 - q0
            m = np.array([[d[0], -e[0]], [d[1], -e[1]]])
            if abs(np.linalg.det(m)) < 1e-12:
                continue
            sv, uv = np.linalg.solve(m, q0 - p)
            if sv > 0 and -1e-9 <= uv <= 1 + 1e-9 and (best is None or sv < best):
                best = sv
        return p + best*d

    for c, f, w in zip(cols, foci, dirs):
        a2, b2 = on_mirror(ga, w), on_mirror(gb, w)
        band(ax, [ga[0], a2[0]], [ga[1], a2[1]], [gb[0], b2[0]], [gb[1], b2[1]], color=c,
             alpha=0.10, lw=0.6)
        band(ax, [a2[0], f[0]], [a2[1], f[1]], [b2[0], f[0]], [b2[1], f[1]], color=c, alpha=0.15,
             lw=0.6)
    ax.plot(arc[:, 0], arc[:, 1], color="0.25", lw=3.0, zorder=4, solid_capstyle="butt")
    label(ax, hi[0] + 0.35, hi[1] + 0.25, "camera\nmirror", fontsize=9, va="bottom")
    ax.add_patch(mpatches.Rectangle((4.2, 0.0), 1.5, 0.1, facecolor="0.35", edgecolor="none",
                                    zorder=4))
    label(ax, 4.95, -0.35, "detector: spectrum\nalong the row", fontsize=9, va="top")
    label(ax, 2.7, 3.9, "the slit lies across the page; its images\n"
          "at each wavelength form the spectrum", fontsize=8, va="bottom")
    _finish(ax, (-1.6, 7.0), (-1.2, 4.6), title)


def fts_layout(ax, kind="michelson", title=None):
    """Sketch of a Fourier transform spectrometer (notebook 911, Fourier transform spectroscopy).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"michelson", "jacquinot"}, optional
        "michelson": a Michelson with an infrared source, a scanned mirror
        and a He-Ne reference laser through the same optics, whose fringes
        (zero crossings) trigger the sampling of the infrared interferogram.
        "jacquinot": the unfolded Michelson as an air plate of thickness x/2
        between one mirror and the image of the other; a ray at the angle
        theta behind the field stop (J-stop) sees the path difference
        x cos(theta), which sets the largest stop for a resolving power R.
    title : str, optional
    """

    if kind == "jacquinot":
        f = 1.6
        stop(ax, 0.0, 0.9, openings=((0.0, 0.32),), width=0.08)
        label(ax, 0.0, -1.0, "J-stop\n(field stop)", fontsize=9, va="top")
        point_source(ax, -0.8, 0.0, size=80, text="source", text_dy=-0.3)
        lens(ax, f, 0.9, text="collimator", text_y=-1.0)
        th = np.arctan(0.32/f)
        z_m1, gap = 3.6, 0.45
        for y0, c in ((0.0, ILLUMINATION), (0.32, _SPECTRUM["red"])):
            ax.plot([0.0, f], [y0, 0.0 if y0 == 0 else -0.0], color=c, lw=0) if False else None
        # axial beam
        band(ax, [f, z_m1], [0.5, 0.5], [f, z_m1], [-0.5, -0.5], color=ILLUMINATION, alpha=0.15)
        ax.plot([0, f], [0.0, 0.0], color=ILLUMINATION, lw=1.2)
        # off-axis ray from the edge of the stop, through the lens centre
        z_end = z_m1 + gap
        ax.plot([0, f, z_end], [0.32, 0.0, -th*(z_end - f)], color=_SPECTRUM["red"], lw=1.2)
        ax.plot([z_m1, z_m1], [-1.0, 1.0], color="0.3", lw=3)
        ax.plot([z_end, z_end], [-1.0, 1.0], color="0.3", lw=3, ls=(0, (2, 1)))
        label(ax, z_m1, 1.1, "mirror 1", fontsize=8, va="bottom")
        label(ax, z_end + 0.05, 1.1, "image of\nmirror 2", fontsize=8, va="bottom", ha="left")
        arrow(ax, z_m1, -1.15, z_end, -1.15, style="<->", text="$x/2$",
              text_pos=((z_m1 + z_end)/2, -1.4), fontsize=9)
        t = np.linspace(0, th, 10)
        ax.plot(f + 0.9*np.cos(t), -0.9*np.sin(t), color=_SPECTRUM["red"], lw=0.8)
        label(ax, f + 1.05, -0.12, r"$\theta$", fontsize=10, color=_SPECTRUM["red"])
        label(ax, z_end + 0.4, 0.15, "path difference\non axis: $x$\nat $\\theta$: $x\\cos\\theta$",
              fontsize=9, ha="left")
        label(ax, 2.0, -1.85, r"stop solid angle $\Omega$ shifts and widens the line by "
              r"$\tilde\nu\Omega/2\pi$: $\Omega \leq 2\pi/R$", fontsize=9)
        _finish(ax, (-1.3, 7.2), (-2.2, 1.6), title)
        return
    if kind != "michelson":
        raise ValueError("kind must be 'michelson' or 'jacquinot'")
    w, z_bs, off = 0.3, 2.4, 0.62
    point_source(ax, -0.6, 0.0, color=ILLUMINATION, size=90, text="infrared\nsource",
                 text_dy=-0.3)
    for y0 in (w, -w):
        ax.plot([-0.6, 0.4], [0.0, y0], color=ILLUMINATION, lw=0.8)
    lens(ax, 0.4, 0.45)
    band(ax, [0.4, z_bs], [w, w], [0.4, z_bs], [-w, -w], color=ILLUMINATION)
    band(ax, [z_bs - w, z_bs - w], [0.0, 2.0], [z_bs + w, z_bs + w], [0.0, 2.0], color=ILLUMINATION)
    band(ax, [z_bs, 4.6], [w, w], [z_bs, 4.6], [-w, -w], color=ILLUMINATION)
    band(ax, [z_bs - w, z_bs - w], [0.0, -1.6], [z_bs + w, z_bs + w], [0.0, -1.6], color="#8e5ba8")
    # He-Ne reference along a parallel path
    laser(ax, 1.3, off, length=0.9, height=0.22, text="He-Ne", fontsize=7)
    red = _SPECTRUM["red"]
    zr = z_bs + off
    ax.plot([1.3, 4.6], [off, off], color=red, lw=1.0, zorder=5)
    ax.plot([zr, zr], [off, 2.0], color=red, lw=1.0, zorder=5)
    ax.plot([zr, zr], [off, -1.05], color=red, lw=1.0, zorder=5)
    mirror(ax, z_bs + 0.15, 2.05, 1.6, np.pi/2, text="fixed mirror", text_dy=0.35)
    mirror(ax, 4.65, 0.15, 1.6, 0.0)
    label(ax, 4.65, -0.75, "scanned\nmirror", va="top")
    arrow(ax, 4.85, 0.6, 5.35, 0.6, style="<|-|>", color="0.3")
    label(ax, 5.1, 0.68, "$x/2$", va="bottom")
    beam_splitter(ax, z_bs + 0.15, 0.15, 1.9, "/")
    label(ax, z_bs + 1.25, -0.55, "beam splitter", fontsize=9)
    rotated_detector(ax, z_bs, -1.7, 0.35)
    rotated_detector(ax, zr, -1.12, 0.12)
    label(ax, z_bs - 0.5, -1.75, "infrared\ndetector", ha="right", fontsize=8)
    label(ax, zr + 0.2, -1.1, "reference\ndetector", ha="left", fontsize=8)
    # interferogram sampled at the zero crossings of the reference fringes
    xs = np.linspace(-1.0, 1.0, 600)
    zc = 4.2
    ax.plot(zc + xs, -1.75 + 0.3*np.exp(-(xs/0.25)**2)*np.cos(2*np.pi*xs/0.18), color="#8e5ba8",
            lw=0.8)
    ax.plot(zc + xs, -2.35 + 0.08*np.sin(2*np.pi*xs/0.1), color=red, lw=0.6)
    for xk in np.arange(-1.0, 1.0001, 0.1):
        ax.plot([zc + xk, zc + xk], [-2.35, -1.75 + 0.3*np.exp(-(xk/0.25)**2)*np.cos(2*np.pi*xk/0.18)],
                color="0.6", lw=0.4)
    label(ax, zc, -2.55, "samples at the zero crossings\nof the 632.8 nm fringes", fontsize=8,
          va="top")
    _finish(ax, (-1.1, 5.7), (-3.1, 2.6), title)


def fabry_perot_layout(ax, kind="etalon", title=None):
    """Sketch of a Fabry-Perot etalon or a Lyot filter (notebook 912, Fabry–Perot and filters).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"etalon", "lyot"}, optional
        "etalon": a ray bouncing between two mirrors of reflectance R a
        distance d apart, the transmitted beams (each weaker by R**2)
        collected by a lens into one point of a ring; the round trip phase
        4 pi n d cos(theta)/lambda. "lyot": a Lyot filter of three stages,
        plates of thickness d, 2d and 4d with their axes at 45° between
        parallel polarizers, each with its cos² transmission, and their
        product.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "lyot":
        zs, h = [0.0, 1.0, 2.4, 4.6], 0.8
        widths = [0.18, 0.36, 0.72]
        lam = np.linspace(0, 1, 400)
        for z in zs:
            polarizer(ax, z, h, direction="vertical")
        prod = np.ones_like(lam)
        for k, (za, zb, wd) in enumerate(zip(zs[:-1], zs[1:], widths)):
            zc = (za + zb)/2
            ax.add_patch(mpatches.Rectangle((zc - wd/2, -h), wd, 2*h, facecolor="#e8d9f3",
                                            edgecolor="#6a4c93", lw=1, zorder=3))
            ax.plot([zc - 0.12, zc + 0.12], [-0.12, 0.12], color="#6a4c93", lw=1.2, zorder=4)
            label(ax, zc, -h - 0.2, ["$d$", "$2d$", "$4d$"][k], fontsize=10, va="top")
            T = np.cos(np.pi*2**k*3*(lam - 0.5))**2
            prod *= T
            ax.plot(zc - 0.45 + 0.9*lam, 1.45 + 0.45*T, color="#6a4c93", lw=0.9)
            ax.plot([zc - 0.45, zc + 0.45], [1.45, 1.45], color="0.6", lw=0.5)
        ax.add_patch(mpatches.Rectangle((-0.6, -0.12), 0.4, 0.24, facecolor=ILLUMINATION,
                                        alpha=0.3, edgecolor="none"))
        arrow(ax, -0.9, 0.0, -0.1, 0.0, color=ILLUMINATION, lw=1.5)
        arrow(ax, 4.7, 0.0, 5.4, 0.0, color=_SPECTRUM["red"], lw=1.5)
        ax.plot(5.6 + 1.4*lam, 1.45 + 0.45*prod, color=_SPECTRUM["red"], lw=1.1)
        ax.plot([5.6, 7.0], [1.45, 1.45], color="0.6", lw=0.5)
        label(ax, 6.3, 1.25, "product: one narrow peak\n(FWHM set by the thickest plate,\n"
              "free spectral range by the thinnest)", fontsize=8, va="top")
        label(ax, 2.3, 2.15, r"each stage: $\cos^2(\pi\,\Delta n\,d_k/\lambda)$ against $\lambda$",
              fontsize=9, va="bottom")
        label(ax, 2.3, -1.4, "parallel polarizers; birefringent plates with axes at 45°",
              fontsize=9, va="top")
        _finish(ax, (-1.1, 7.3), (-1.9, 2.6), title)
        return
    if kind != "etalon":
        raise ValueError("kind must be 'etalon' or 'lyot'")
    z1, z2, h = 1.0, 2.2, 1.4
    for z, sgn in ((z1, -1), (z2, 1)):
        ax.add_patch(mpatches.Rectangle((z if sgn > 0 else z - 0.25, -h), 0.25, 2*h,
                                        facecolor=GLASS, edgecolor=EDGE, lw=1, zorder=3))
        ax.plot([z, z], [-h, h], color="0.25", lw=2.5, zorder=4)
    th = np.radians(11)
    t = np.tan(th)*(z2 - z1)
    y = -1.2
    ax.plot([-0.4, z1], [y - t*(z1 + 0.4)/(z2 - z1), y], color=ILLUMINATION, lw=2.0, zorder=5)
    z_lens, z_scr = 4.0, 5.4
    f = z_scr - z_lens
    y_focus = np.tan(th)*f
    for k in range(4):
        y_in = y + 2*k*t
        alpha = 0.95*0.72**k
        ax.plot([z1, z2], [y_in, y_in + t], color=ILLUMINATION, lw=1.4, alpha=alpha, zorder=5)
        if k < 3:
            ax.plot([z2, z1], [y_in + t, y_in + 2*t], color=ILLUMINATION, lw=1.4, alpha=alpha*0.85,
                    zorder=5)
        y_out = y_in + t
        y_l = y_out + np.tan(th)*(z_lens - z2)
        ax.plot([z2, z_lens, z_scr], [y_out, y_l, y_focus], color=_SPECTRUM["red"], lw=1.0,
                alpha=alpha, zorder=5)
    lens(ax, z_lens, 1.5)
    ax.plot([z_scr, z_scr], [-1.5, 1.5], color="0.4", lw=1.5)
    arrow(ax, z1, h + 0.2, z2, h + 0.2, style="<->", text="$d$", text_pos=((z1 + z2)/2, h + 0.42),
          fontsize=10)
    label(ax, z1 - 0.15, -h - 0.15, "mirror $R$", fontsize=8, va="top")
    label(ax, z2 + 0.15, -h - 0.15, "mirror $R$", fontsize=8, va="top")
    label(ax, -0.2, -1.65, r"$\theta$", fontsize=10, color=ILLUMINATION)
    label(ax, 3.6, -2.15, r"round trip phase $\delta = 4\pi n d\cos\theta/\lambda$; "
          "each pass weaker by $R^2$", fontsize=9, va="top")
    # ring pattern
    zc, _r0 = 7.0, 0.0
    for r in np.sqrt(np.arange(1, 6)*0.35):
        ax.add_patch(mpatches.Circle((zc, 0.0), r, fill=False, edgecolor=_SPECTRUM["red"], lw=1.4))
    label(ax, zc, -1.65, "rings in the focal plane\n(one per order)", fontsize=8, va="top")
    _finish(ax, (-0.8, 8.6), (-2.6, 2.0), title)


def absorption_layout(ax, kind="cell", title=None):
    """Sketch of an absorption measurement or of the rotational structure of
    a vibrational band (notebook 913, spectral lines and absorption).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"cell", "levels"}, optional
        "cell": a lamp, a gas cell of length L, and a spectrometer whose
        instrument function I smooths the transmittance exp(-sigma N L).
        "levels": rotational levels B J(J + 1) of the lower and upper
        vibrational state of a linear molecule (even J below, odd J above, as
        for the CO2 nu3 band), the R (J -> J + 1) and P (J -> J - 1)
        transitions, and the resulting stick spectrum with the gap at nu0.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "levels":
        B, _s = 0.03, 1.0
        lower = [0, 2, 4, 6, 8]
        upper = [1, 3, 5, 7, 9]
        y0, y1 = 0.0, 2.9
        for J in lower:
            y = y0 + B*J*(J + 1)
            ax.plot([0.0, 6.4], [y, y], color="0.3", lw=1.0)
            if J >= 4:
                label(ax, -0.1, y, "$J = {}$".format(J), fontsize=8, ha="right")
        label(ax, -0.1, 0.09, "$J = 0, 2$", fontsize=8, ha="right")
        for J in upper:
            y = y1 + 0.95*B*J*(J + 1)
            ax.plot([0.0, 6.4], [y, y], color="0.3", lw=1.0)
            label(ax, 6.5, y, "$J' = {}$".format(J), fontsize=8, ha="left")
        label(ax, -1.4, 1.0, "$v = 0$\n(even $J$)", fontsize=9)
        label(ax, -1.4, 4.0, "$v = 1$\n(odd $J$)", fontsize=9)
        for k, J in enumerate(lower):
            z = 3.4 + 0.42*k
            arrow(ax, z, y0 + B*J*(J + 1), z, y1 + 0.95*B*(J + 1)*(J + 2), color=_SPECTRUM["blue"],
                  lw=1.1)
            if J > 0:
                z = 2.8 - 0.42*k
                arrow(ax, z, y0 + B*J*(J + 1), z, y1 + 0.95*B*(J - 1)*J, color=_SPECTRUM["red"],
                      lw=1.1)
        label(ax, 5.3, -1.2, "R branch, $J \\to J + 1$", fontsize=8, color=_SPECTRUM["blue"])
        label(ax, 1.1, -1.2, "P branch, $J \\to J - 1$", fontsize=8, color=_SPECTRUM["red"])
        # stick spectrum
        yb = -2.2
        ax.plot([0.0, 6.4], [yb, yb], color="0.3", lw=0.8)
        nu0 = 3.2
        for J in range(0, 30, 2):
            S = (J + 1)*np.exp(-J*(J + 1)/180)
            zr = nu0 + 0.11*(J + 1)
            if zr < 6.3:
                ax.plot([zr, zr], [yb, yb + 0.07*S], color=_SPECTRUM["blue"], lw=1.2)
            if J > 0:
                zp = nu0 - 0.11*J - 0.05
                if zp > 0.1:
                    ax.plot([zp, zp], [yb, yb + 0.07*J*np.exp(-J*(J + 1)/180)],
                            color=_SPECTRUM["red"], lw=1.2)
        arrow(ax, nu0, yb - 0.45, nu0, yb - 0.05, color="0.3")
        label(ax, nu0, yb - 0.6, r"$\nu_0$ (no line)", fontsize=8, va="top")
        label(ax, 6.5, yb, r"$\tilde\nu$", fontsize=10, ha="left")
        label(ax, 3.2, yb - 1.15, "lines $4B$ apart: the odd $J$ of the ground state are missing",
              fontsize=8)
        _finish(ax, (-2.1, 7.4), (-3.7, 5.9), title)
        return
    if kind != "cell":
        raise ValueError("kind must be 'cell' or 'levels'")
    point_source(ax, -0.6, 0.0, size=90, text="lamp", text_dy=-0.35)
    for yy in (0.35, -0.35):
        ax.plot([-0.6, 0.4], [0.0, yy], color=ILLUMINATION, lw=0.8)
    lens(ax, 0.4, 0.55)
    band(ax, [0.4, 4.4], [0.35, 0.35], [0.4, 4.4], [-0.35, -0.35], color=ILLUMINATION, alpha=0.2)
    ax.add_patch(mpatches.Rectangle((1.0, -0.6), 2.8, 1.2, facecolor="#eef6ee", edgecolor="0.35",
                                    lw=1.2, zorder=2))
    for zw in (1.0, 3.8):
        ax.add_patch(mpatches.Rectangle((zw - 0.05, -0.6), 0.1, 1.2, facecolor=GLASS,
                                        edgecolor=EDGE, lw=1, zorder=3))
    rng = np.random.default_rng(4)
    ax.scatter(rng.uniform(1.15, 3.65, 40), rng.uniform(-0.5, 0.5, 40), s=6, color="#2f9e44",
               zorder=4)
    arrow(ax, 1.0, -0.85, 3.8, -0.85, style="<->", text="$L$", text_pos=(2.4, -1.05), fontsize=10)
    label(ax, 2.4, 0.8, "gas: $N$ molecules/cm³, cross section $\\sigma(\\nu)$", fontsize=8,
          va="bottom")
    lens(ax, 4.4, 0.55)
    ax.plot([4.4, 5.2], [0.35, 0.0], color=ILLUMINATION, lw=0.8)
    ax.plot([4.4, 5.2], [-0.35, 0.0], color=ILLUMINATION, lw=0.8)
    ax.add_patch(mpatches.FancyBboxPatch((5.2, -0.55), 1.7, 1.1, boxstyle="round,pad=0.05",
                                         facecolor="#f3f0e6", edgecolor="0.35", lw=1.2, zorder=3))
    label(ax, 6.05, 0.0, "spectrometer\ninstrument\nfunction $I$", fontsize=8, zorder=4)
    label(ax, 3.3, -1.5, r"$T(\nu) = e^{-\sigma(\nu) N L}$,   measured: "
          r"$T_\mathrm{meas} = T \otimes I \neq e^{-(\sigma \otimes I) N L}$", fontsize=9)
    _finish(ax, (-1.0, 7.2), (-1.9, 1.3), title)


def imaging_spectrometer_layout(ax, kind="pushbroom", title=None):
    """Sketch of an imaging spectrometer (notebook 915, imaging spectroscopy).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"pushbroom", "offner", "cassi"}, optional
        "pushbroom": an aircraft images one line of the ground through a
        slit; each frame is that line against the wavelength, and the motion
        stacks the frames into the cube (x, y, lambda). "offner": the
        concentric Offner spectrometer, traced: slit, concave primary,
        convex grating (the stop, radius R/2), the same concave mirror again
        and the dispersed image of the slit, three wavelengths.
        "cassi": objective, coded mask in the image plane, relay, prism and
        detector, which sees the masked bands sheared against each other.
    title : str, optional
    """

    mpatches = _patches()
    cols = [_SPECTRUM["blue"], _SPECTRUM["green"], _SPECTRUM["red"]]
    if kind == "pushbroom":
        # ground in oblique projection: x across track (to the right), y along track (up-right)
        ox, oy = np.array([1.0, 0.0]), np.array([0.55, 0.35])
        P = lambda x, y, h=0.0: np.array([0.0, 0.0]) + x*ox + y*oy + np.array([0.0, h])
        ground = np.array([P(0, 0), P(4, 0), P(4, 4), P(0, 4)])
        ax.add_patch(mpatches.Polygon(ground, closed=True, facecolor="#e6efe0", edgecolor="0.5",
                                      lw=0.8, zorder=1))
        for yy in np.arange(0.4, 4.0, 0.4):
            a, b = P(0, yy), P(4, yy)
            ax.plot([a[0], b[0]], [a[1], b[1]], color="0.75", lw=0.4, zorder=1.5)
        line_y = 2.4
        a, b = P(0, line_y), P(4, line_y)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=_SPECTRUM["red"], lw=2.5, zorder=3)
        plane = P(2.0, line_y, 3.0)
        ax.add_patch(mpatches.Polygon([plane + [-0.5, 0.05], plane + [0.5, 0.05], plane + [0.0, 0.35]],
                                      closed=True, facecolor="0.3", zorder=4))
        ax.add_patch(mpatches.Polygon([a, b, plane], closed=True, facecolor=_SPECTRUM["red"],
                                      alpha=0.12, edgecolor="none", zorder=2))
        label(ax, plane[0], plane[1] + 0.55, "imaging spectrometer\n(slit across track)",
              fontsize=8, va="bottom")
        arrow(ax, *P(4.4, 1.0), *P(4.4, 3.4), color="0.3", lw=1.2, text="flight",
              text_pos=P(4.75, 2.2), fontsize=8)
        label(ax, *P(2.0, -0.45), "ground: one line per frame", fontsize=8)
        # data cube
        o = np.array([7.0, 0.3])
        cx, cy, cl = np.array([2.2, 0.0]), np.array([0.9, 0.6]), np.array([0.0, 2.0])
        faces = [[o, o + cx, o + cx + cl, o + cl], [o + cx, o + cx + cy, o + cx + cy + cl, o + cx + cl],
                 [o + cl, o + cx + cl, o + cx + cy + cl, o + cy + cl]]
        for fc, colr in zip(faces, ("#dbe7f3", "#c9dbec", "#eef4fa")):
            ax.add_patch(mpatches.Polygon(fc, closed=True, facecolor=colr, edgecolor="0.4",
                                          lw=0.8, zorder=2))
        k = 0.62
        sl = [o + k*cy, o + k*cy + cx, o + k*cy + cx + cl, o + k*cy + cl]
        ax.add_patch(mpatches.Polygon(sl, closed=True, facecolor=_SPECTRUM["red"], alpha=0.3,
                                      edgecolor=_SPECTRUM["red"], lw=1.0, zorder=3))
        label(ax, *(o + 0.5*cx - [0, 0.3]), "$x$ (along the slit)", fontsize=8, va="top")
        label(ax, *(o + cx + 0.5*cy + [0.35, -0.1]), "$y$ (time)", fontsize=8, ha="left")
        label(ax, *(o - [0.25, -1.0]), r"$\lambda$", fontsize=10, ha="right")
        label(ax, *(o + 0.5*cx + k*cy + 0.5*cl), "one frame:\n$x$ × λ", fontsize=8)
        label(ax, 8.4, 3.5, "data cube", fontsize=9)
        _finish(ax, (-0.4, 10.6), (-0.8, 5.0), title)
        return
    if kind == "offner":
        R = 4.0
        c = np.array([0.0, 0.0])
        th = np.linspace(-0.75, 0.75, 80)
        ax.plot(R*np.cos(th), R*np.sin(th), color="0.25", lw=3, zorder=4)
        tg = np.linspace(-0.28, 0.28, 30)
        ax.plot(R/2*np.cos(tg), R/2*np.sin(tg), color="0.25", lw=2.5, zorder=4)
        for t in np.linspace(-0.26, 0.26, 9):
            p = R/2*np.array([np.cos(t), np.sin(t)])
            ax.plot([p[0], p[0] - 0.08*np.cos(t)], [p[1], p[1] - 0.08*np.sin(t)], color="0.25",
                    lw=0.8, zorder=4)
        ax.plot([0, 0], [-2.6, 2.6], color="0.6", lw=0.6, ls=":")
        ax.plot([0], [0], "+", color="0.3", ms=8)
        label(ax, -0.15, 0.0, "common\ncentre", fontsize=8, ha="right")
        ys = 1.3
        stop(ax, 0.0, 0.25, openings=((ys, 0.04),), width=0.06) if False else None
        ax.plot([-0.08, 0.08], [ys, ys], color="0.2", lw=3)
        label(ax, -0.15, ys, "slit", fontsize=9, ha="right")
        for k, col in enumerate(cols):
            shift = (k - 1)*0.07
            for ang in (-0.06, 0.0, 0.06):
                p = np.array([0.0, ys])
                d = np.array([np.cos(ang), np.sin(ang)])
                q = _circle_hit(p, d, c, R, far=True)
                nrm = (q - c)/R
                d = _reflect(d, nrm)
                pts = [p, q]
                q2 = _circle_hit(q, d, c, R/2)
                if q2 is None:
                    continue
                n2 = (q2 - c)/(R/2)
                d = _reflect(d, n2)
                tng = np.array([-n2[1], n2[0]])
                d = d + shift*tng
                d = d/np.hypot(*d)
                q3 = _circle_hit(q2, d, c, R, far=True)
                n3 = (q3 - c)/R
                d = _reflect(d, n3)
                tz = -q3[0]/d[0]
                q4 = q3 + tz*d
                pts += [q2, q3, q4]
                pts = np.array(pts)
                if k == 1 or ang == 0.0:
                    ax.plot(pts[:2, 0], pts[:2, 1], color="0.5", lw=0.6, zorder=3)
                ax.plot(pts[1:, 0], pts[1:, 1], color=col, lw=0.7, zorder=3, alpha=0.9)
        label(ax, R*np.cos(0.55) + 0.15, R*np.sin(0.55) + 0.2, "concave mirror\n(primary)",
              fontsize=8, ha="left")
        label(ax, R*np.cos(-0.55) + 0.15, R*np.sin(-0.55) - 0.2, "same mirror\n(tertiary)",
              fontsize=8, ha="left", va="top")
        label(ax, R/2 - 0.2, 0.75, "convex grating,\nradius $R/2$ (stop)", fontsize=8, ha="right")
        label(ax, -0.15, -1.3, "spectrum\n(image of the slit,\ndispersed)", fontsize=8, ha="right")
        _finish(ax, (-2.0, 5.6), (-3.2, 3.2), title)
        return
    if kind != "cassi":
        raise ValueError("kind must be 'pushbroom', 'offner' or 'cassi'")
    label(ax, -0.9, 0.0, "scene", fontsize=9)
    for yy in (0.5, -0.5):
        ax.plot([-0.5, 0.6], [yy, -yy*0.3], color="0.5", lw=0.8)
    lens(ax, 0.6, 0.7, text="objective", text_y=-0.95)
    ax.plot([0.6, 1.8], [0.15, -0.0], color="0.5", lw=0.8)
    ax.plot([0.6, 1.8], [-0.15, 0.0], color="0.5", lw=0.8)
    # coded mask: random binary column
    rng = np.random.default_rng(2)
    cells = rng.random(10) < 0.5
    for i, op in enumerate(cells):
        ax.add_patch(mpatches.Rectangle((1.75, -0.6 + 0.12*i), 0.1, 0.12,
                                        facecolor="white" if op else "0.15", edgecolor="0.4",
                                        lw=0.4, zorder=4))
    label(ax, 1.8, -0.95, "coded mask\n(image plane)", fontsize=8, va="top")
    band(ax, [1.85, 2.9], [0.0, 0.45], [1.85, 2.9], [0.0, -0.45], color="0.6", alpha=0.2)
    lens(ax, 2.9, 0.6, text="relay", text_y=-0.95)
    band(ax, [2.9, 3.8], [0.45, 0.45], [2.9, 3.8], [-0.45, -0.45], color="0.6", alpha=0.2)
    ax.add_patch(mpatches.Polygon([(3.75, -0.65), (4.45, -0.65), (4.1, 0.65)], closed=True,
                                  facecolor=GLASS, edgecolor=EDGE, lw=1.2, zorder=4))
    label(ax, 4.1, -0.95, "prism", fontsize=8, va="top")
    for k, col in enumerate(cols):
        t = (1 - k)*0.08
        band(ax, [4.4, 5.3], [0.45, 0.45 + 0.9*t], [4.4, 5.3], [-0.45, -0.45 + 0.9*t], color=col,
             alpha=0.12, lw=0.5)
        ax.plot([5.3, 6.4], [0.45 + 0.9*t, 1.9*t], color=col, lw=0.6)
        ax.plot([5.3, 6.4], [-0.45 + 0.9*t, 1.9*t], color=col, lw=0.6)
    lens(ax, 5.3, 0.65, text="relay", text_y=-0.95)
    detector(ax, 6.4, 0.6, width=0.08, text="detector", text_y=-0.95)
    # the detector picture: mask copies sheared per band
    x0 = 7.0
    for k, col in enumerate(cols):
        for i, op in enumerate(cells):
            if op:
                ax.add_patch(mpatches.Rectangle((x0 + 0.25*k, -0.6 + 0.12*i), 0.25, 0.12,
                                                facecolor=col, alpha=0.35, edgecolor="none",
                                                zorder=4))
    ax.add_patch(mpatches.Rectangle((x0, -0.6), 0.75, 1.2, fill=False, edgecolor="0.3", lw=0.8,
                                    zorder=5))
    label(ax, x0 + 0.4, -0.95, "detector: bands\nshifted and summed", fontsize=8, va="top")
    _finish(ax, (-1.3, 8.2), (-1.6, 1.0), title)


# --------------------------------------------------------------------------
# AR/VR and head-up displays (notebooks 920 (AR waveguide combiners) to 923 (head-up displays))
# --------------------------------------------------------------------------

AR_IMAGE = "#2f9e44"
AR_WORLD = "0.55"
AR_GHOST = "#d6604d"


def _eye_icon(ax, z, y, size=0.35, facing="left", zorder=6):
    """A schematic eye (ball, cornea and pupil) looking left, right, up or
    down."""

    mpatches = _patches()
    u = {"left": (-1, 0), "right": (1, 0), "up": (0, 1), "down": (0, -1)}[facing]
    ax.add_patch(mpatches.Circle((z, y), size, facecolor="white", edgecolor="0.3", lw=1.0,
                                 zorder=zorder))
    w, h = (0.22*size, 0.75*size) if u[1] == 0 else (0.75*size, 0.22*size)
    ax.add_patch(mpatches.Ellipse((z + u[0]*0.78*size, y + u[1]*0.78*size), w, h,
                                  facecolor="#9fc5e0", edgecolor="0.3", lw=0.8, zorder=zorder + 0.1))
    v = (-u[1], u[0])
    c = np.array([z + u[0]*size, y + u[1]*size])
    ax.plot([c[0] - 0.28*size*v[0], c[0] + 0.28*size*v[0]],
            [c[1] - 0.28*size*v[1], c[1] + 0.28*size*v[1]], color="0.15", lw=1.6,
            zorder=zorder + 0.2)


def waveguide_combiner(ax, kind="side", title=None):
    """Sketch of a diffractive waveguide combiner (notebook 920, AR waveguide combiners).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"side", "epe2d"}, optional
        "side": a projector, the in-coupling grating, the guided zigzag by
        total internal reflection and the out-coupling grating that
        replicates the pupil towards the eye, with the light of the world
        passing through. "epe2d": the plate seen from the front with the
        in-coupler, the fold grating that expands the pupil along one
        direction and the out-coupler that expands it along the other,
        with their grating vectors summing to zero.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "epe2d":
        ax.add_patch(mpatches.FancyBboxPatch((0.0, 0.0), 6.0, 3.6, boxstyle="round,pad=0.05",
                                             facecolor=GLASS, edgecolor=EDGE, lw=1.0, alpha=0.6))
        ic = mpatches.Circle((0.8, 2.8), 0.45, facecolor="#f1d48a", edgecolor="0.3", lw=0.9)
        ax.add_patch(ic)
        fold = mpatches.Polygon([[1.6, 2.4], [5.6, 2.4], [5.6, 3.3], [1.6, 3.3]], closed=True,
                                facecolor="#cfe8cf", edgecolor="0.3", lw=0.9)
        ax.add_patch(fold)
        oc = mpatches.Rectangle((1.6, 0.25), 4.0, 1.95, facecolor="#e8d9f3", edgecolor="0.3", lw=0.9)
        ax.add_patch(oc)
        for x in np.linspace(0.45, 1.15, 6):            # in-coupler grooves (vertical)
            h = np.sqrt(max(0.45**2 - (x - 0.8)**2, 0.0))
            ax.plot([x, x], [2.8 - h, 2.8 + h], color="0.35", lw=0.6)
        for t in np.linspace(1.0, 6.6, 18):              # fold grooves at 45°
            line, = ax.plot([t - 1.0, t + 1.0], [3.85, 1.85], color="0.45", lw=0.5)
            line.set_clip_path(fold)
        for y in np.linspace(0.4, 2.05, 9):              # out-coupler grooves (horizontal)
            ax.plot([1.65, 5.55], [y, y], color="0.45", lw=0.5)
        arrow(ax, 0.8, 2.8, 2.0, 2.8, color=AR_IMAGE, lw=1.6)
        for x in np.linspace(2.2, 5.2, 4):
            arrow(ax, x, 2.85, x, 2.2, color=AR_IMAGE, lw=1.1)
            for y in (1.7, 1.1, 0.5):
                ax.add_patch(mpatches.Circle((x, y), 0.08, facecolor=AR_IMAGE, edgecolor="none",
                                             alpha=0.6))
        label(ax, 0.8, 3.45, "in-coupler", fontsize=8)
        label(ax, 3.6, 3.5, "fold grating: expands along x, turns the light down", fontsize=8)
        label(ax, 3.6, 0.05, "out-coupler: expands along y, sends the copies to the eye",
              fontsize=8, va="top")
        # k-space triangle
        o = np.array([7.4, 1.4])
        G1 = np.array([1.2, 0.0])
        G2 = np.array([-0.6, -1.04])
        G3 = -(G1 + G2)
        for start, G, txt in ((o, G1, r"$\mathbf{G}_\mathrm{in}$"), (o + G1, G2, r"$\mathbf{G}_\mathrm{fold}$"),
                              (o + G1 + G2, G3, r"$\mathbf{G}_\mathrm{out}$")):
            arrow(ax, *start, *(start + G), color="0.25", lw=1.3)
            mid = start + G/2 + 0.25*np.array([-G[1], G[0]])/np.hypot(*G)
            label(ax, *mid, txt, fontsize=9)
        label(ax, 8.0, 2.35, "grating vectors\nsum to zero:\nthe image leaves\nas it came in",
              fontsize=8)
        _finish(ax, (-0.3, 9.2), (-0.5, 3.9), title)
        return
    if kind != "side":
        raise ValueError("kind must be 'side' or 'epe2d'")
    t = 0.6
    ax.add_patch(mpatches.Rectangle((0.0, 0.0), 9.0, t, facecolor=GLASS, edgecolor=EDGE, lw=1.0))
    _sawtooth(ax, (0.3, t), (1.5, t), n=6, depth=0.07)
    for x in np.linspace(3.2, 8.6, 28):
        ax.plot([x, x], [t, t + 0.06], color="0.3", lw=0.8)
    ax.plot([3.15, 8.65], [t, t], color="0.3", lw=0.8)
    # projector above the in-coupler, light from the top
    ax.add_patch(mpatches.FancyBboxPatch((0.3, 2.1), 1.2, 0.6, boxstyle="round,pad=0.03",
                                         facecolor="0.85", edgecolor="0.35", lw=0.9))
    label(ax, 0.9, 2.4, "projector", fontsize=8)
    band(ax, [0.5, 0.5], [2.1, t], [1.3, 1.3], [2.1, t], color=AR_IMAGE, alpha=0.25)
    # zigzag inside, coming out at the bottom (eye side)
    zz = [0.9, 1.6]
    y = [t, 0.0]
    while zz[-1] < 8.6:
        zz.append(zz[-1] + 0.7)
        y.append(t if y[-1] == 0.0 else 0.0)
    zz, y = np.array(zz), np.array(y)
    ax.plot(zz, y, color=AR_IMAGE, lw=1.4)
    hits = zz[(y == t) & (zz > 3.1) & (zz < 8.7)]
    for k, x in enumerate(hits):
        a = 0.85*0.86**k
        arrow(ax, x, 0.0, x, -1.0, color=AR_IMAGE, lw=1.2*a + 0.3)
        ax.plot([x, x], [t, 0.0], color=AR_IMAGE, lw=0.6, ls=":", alpha=0.7)
    label(ax, 2.2, 0.3, "TIR", fontsize=8, color=AR_IMAGE)
    label(ax, 0.9, -0.12, "in-coupler", fontsize=8, va="top")
    label(ax, 5.9, 0.85, "out-coupler: a little light leaves at every hit", fontsize=8,
          va="bottom")
    _eye_icon(ax, 5.8, -1.75, size=0.32, facing="up")
    ax.plot([4.6, 7.0], [-1.25, -1.25], color="0.4", lw=0.8, ls="--")
    label(ax, 7.1, -1.25, "eye box", fontsize=8, ha="left")
    for x in (4.0, 7.6):
        arrow(ax, x, 1.9, x, -0.9, color=AR_WORLD, lw=1.0)
    label(ax, 7.7, 1.6, "world", fontsize=8, ha="left", color=AR_WORLD)
    _finish(ax, (-0.2, 9.4), (-2.3, 2.9), title)


def volume_grating_layout(ax, kind="transmission", title=None):
    """Sketch of a thick volume holographic grating (notebook 921, volume holographic gratings).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"transmission", "reflection"}, optional
        Fringes nearly perpendicular to the surface (the diffracted beam
        leaves through the back) or nearly parallel to it (the diffracted
        beam leaves through the front), with the incident wave R, the
        signal S and the grating vector K = R - S at the Bragg angle.
    title : str, optional
    """

    mpatches = _patches()
    if kind not in ("transmission", "reflection"):
        raise ValueError("kind must be 'transmission' or 'reflection'")
    d, w = 1.6, 4.0
    ax.add_patch(mpatches.Rectangle((0.0, 0.0), w, d, facecolor="#f3ead9", edgecolor="0.4", lw=1.0))
    phi = np.radians(80.0 if kind == "transmission" else 15.0)   # angle of K to the normal (y)
    K = np.array([np.sin(phi), -np.cos(phi)])                     # normal along -y (into the slab)
    t = np.array([K[1], -K[0]])                                    # along the fringes
    spacing = 0.28 if kind == "transmission" else 0.2
    for s in np.arange(-12, 13)*spacing:
        c = np.array([w/2, d/2]) + s*K
        p0, p1 = c - 5*t, c + 5*t
        # clip to the slab
        ts = np.linspace(0, 1, 400)
        pts = p0[None, :] + ts[:, None]*(p1 - p0)[None, :]
        m = (pts[:, 0] > 0) & (pts[:, 0] < w) & (pts[:, 1] > 0) & (pts[:, 1] < d)
        if m.sum() > 1:
            ax.plot(pts[m, 0], pts[m, 1], color="#b5651d", lw=0.8, alpha=0.7)
    # Bragg geometry: R makes the same angle with the fringes as S
    beta = 1.0
    Kmag = 0.7 if kind == "transmission" else 1.6
    cos_arg = Kmag/(2*beta)
    th = phi - np.arccos(cos_arg)                    # Kogelnik's theta from the normal
    R = beta*np.array([np.sin(th), -np.cos(th)])
    S = R - Kmag*K
    entry = np.array([w/2 - 0.5*np.tan(th)*d, d])
    hit = np.array([w/2, d/2])
    ax.plot([entry[0] - 1.2*R[0], hit[0]], [entry[1] - 1.2*R[1], hit[1]], color=AR_IMAGE, lw=1.8)
    arrow(ax, entry[0] - 1.2*R[0], entry[1] - 1.2*R[1], entry[0] - 0.6*R[0], entry[1] - 0.6*R[1],
          color=AR_IMAGE, lw=1.8)
    zero = hit + 1.6*R
    ax.plot([hit[0], zero[0]], [hit[1], zero[1]], color=AR_IMAGE, lw=1.0, ls="--", alpha=0.6)
    out = hit + 1.6*S/np.hypot(*S)
    arrow(ax, *hit, *out, color=AR_GHOST, lw=1.8)
    label(ax, entry[0] - 1.25*R[0] - 0.1, entry[1] - 1.25*R[1], "R", fontsize=10, color=AR_IMAGE,
          ha="right")
    label(ax, out[0] + 0.15*np.sign(S[0] + 1e-9), out[1], "S", fontsize=10, color=AR_GHOST,
          ha="left" if S[0] >= 0 else "right")
    # vector triangle, labels pushed away from its centroid
    o = np.array([w + 1.5, 1.7 if kind == "transmission" else 0.3])
    cen = o + (R + S)/3
    for p0, p1, color, txt in ((o, o + R, AR_IMAGE, r"$\mathbf{k}_R$"), (o, o + S, AR_GHOST, r"$\mathbf{k}_S$"),
                               (o + S, o + R, "#b5651d", r"$\mathbf{K}$")):
        mid = (p0 + p1)/2
        off = mid - cen
        arrow(ax, *p0, *p1, color=color, lw=1.4, text=txt,
              text_pos=mid + 0.28*off/np.hypot(*off))
    label(ax, w/2, d + 1.55, r"Bragg: $\mathbf{k}_S = \mathbf{k}_R - \mathbf{K}$ with "
          r"$|\mathbf{k}_S| = |\mathbf{k}_R|$", fontsize=9)
    label(ax, w, -0.15, "thickness $d$, index $n_0 + n_1\\cos(\\mathbf{K}\\cdot\\mathbf{r})$",
          fontsize=8, va="top", ha="right")
    _finish(ax, (-1.6, w + 2.9), (-1.8, d + 1.9), title)


def pancake_lens(ax, ghost=True, title=None):
    """Sketch of a pancake (polarization folded) VR lens (notebook 922, pancake lenses).

    Display with a polarizer and a quarter wave plate (circular light), a
    curved half mirror, a quarter wave plate and a reflective polarizer;
    the image light passes the cavity three times (unfolded drawing of the
    three passes side by side), the direct leak through the reflective
    polarizer is the ghost.

    Parameters
    ----------
    ax : matplotlib Axes
    ghost : bool, optional
        Also draw the ghost path.
    title : str, optional
    """

    mpatches = _patches()
    h = 1.5
    z_d, z_hm, z_q, z_rp, z_eye = 0.0, 1.2, 2.4, 2.8, 4.6
    ax.add_patch(mpatches.Rectangle((z_d - 0.2, -h), 0.2, 2*h, facecolor="0.3", edgecolor="0.2"))
    label(ax, z_d - 0.1, -h - 0.15, "display\n+ polarizer\n+ QWP", fontsize=8, va="top")
    yy = np.linspace(-h, h, 50)
    ax.plot(z_hm + 0.25*(1 - (yy/h)**2), yy, color="#5b7fa6", lw=3)
    label(ax, z_hm + 0.1, -h - 0.15, "half mirror\n(curved)", fontsize=8, va="top")
    ax.add_patch(mpatches.Rectangle((z_q - 0.06, -h), 0.12, 2*h, facecolor="#e8d9f3",
                                    edgecolor="#6a4c93", lw=0.8))
    label(ax, z_q, h + 0.15, "QWP", fontsize=8, va="bottom")
    ax.plot([z_rp, z_rp], [-h, h], color="0.25", lw=3)
    for y in np.linspace(-h + 0.2, h - 0.2, 7):
        ax.plot([z_rp + 0.03, z_rp + 0.12], [y, y], color="0.25", lw=0.8)
    label(ax, z_rp + 0.1, -h - 0.15, "reflective\npolarizer", fontsize=8, va="top")
    _eye_icon(ax, z_eye, 0.0, size=0.35, facing="left")
    # the three passes, drawn at three heights
    ys = (0.9, 0.55, 0.2)
    zh = z_hm + 0.25*(1 - (ys[0]/h)**2)
    arrow(ax, z_d + 0.05, ys[0], zh, ys[0], color=AR_IMAGE, lw=1.6)
    ax.plot([zh, z_rp], [ys[0], ys[0]], color=AR_IMAGE, lw=1.6)
    ax.plot([z_rp, z_rp], [ys[0], ys[1]], color=AR_IMAGE, lw=1.0)
    zh1 = z_hm + 0.25*(1 - (ys[1]/h)**2)
    arrow(ax, z_rp, ys[1], zh1 + 0.02, ys[1], color=AR_IMAGE, lw=1.6)
    ax.plot([zh1, zh1], [ys[1], ys[2]], color=AR_IMAGE, lw=1.0)
    arrow(ax, zh1, ys[2], z_eye - 0.4, ys[2], color=AR_IMAGE, lw=1.6)
    label(ax, (z_d + zh)/2, ys[0] + 0.12, "circular", fontsize=7, va="bottom", color=AR_IMAGE)
    label(ax, (z_q + z_rp)/2, ys[0] + 0.12, "x", fontsize=7, va="bottom", color=AR_IMAGE)
    label(ax, (z_q + zh1)/2 - 0.2, ys[1] + 0.1, "reflected", fontsize=7, va="bottom",
          color=AR_IMAGE)
    label(ax, (z_rp + z_eye)/2, ys[2] + 0.1, "y: passes", fontsize=7, va="bottom", color=AR_IMAGE)
    if ghost:
        yg = -0.6
        zg = z_hm + 0.25*(1 - (yg/h)**2)
        ax.plot([z_d + 0.05, zg], [yg, yg], color=AR_GHOST, lw=1.2, ls="--")
        arrow(ax, zg, yg, z_eye - 0.4, yg, color=AR_GHOST, lw=1.2, style="-|>")
        ax.plot([zg, z_eye - 0.4], [yg, yg], color=AR_GHOST, lw=1.2, ls="--")
        label(ax, (z_rp + z_eye)/2, yg - 0.12,
              "ghost: leaks through\nwhen the QWP is not\nexactly a quarter wave", fontsize=7,
              va="top", color=AR_GHOST)
    label(ax, 2.3, h + 0.6, "three passes through the cavity: power of a mirror, length of one third",
          fontsize=8)
    _finish(ax, (-0.8, 5.3), (-h - 1.0, h + 0.9), title)


def hud_layout(ax, kind="layout", title=None):
    """Sketch of a windshield head-up display (notebook 923, head-up displays).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"layout", "double_image"}, optional
        "layout": picture generating unit, fold mirror and concave (freeform)
        mirror in the dashboard, the windshield as the last, off-axis
        mirror, the eye box and the virtual image in front of the car.
        "double_image": a windshield cross-section with the reflections at
        the inner and outer surface, which give two images, and a wedge
        that brings them together.
    title : str, optional
    """

    mpatches = _patches()

    def unit(v):
        v = np.asarray(v, dtype=float)
        return v/np.hypot(*v)

    def refl(d, nrm):
        return d - 2*np.dot(d, nrm)*nrm

    def refr(d, nrm, n1, n2):
        nrm = -nrm if np.dot(d, nrm) > 0 else nrm
        c = -np.dot(d, nrm)
        r = n1/n2
        return r*d + (r*c - np.sqrt(1 - r**2*(1 - c**2)))*nrm

    def hit_line(p, d, q, t):
        s_, _ = np.linalg.solve(np.array([[d[0], -t[0]], [d[1], -t[1]]]), q - p)
        return p + s_*d

    if kind == "double_image":
        t_ws = unit([-0.62, 0.78])                 # along the windshield, upwards towards the roof
        n_ws = np.array([t_ws[1], -t_ws[0]])       # outwards (to the car's front)
        q0 = np.array([1.0, 1.0])
        thick, n_g, wedge = 0.45, 1.5, np.radians(3.5)
        rot = np.array([[np.cos(wedge), -np.sin(wedge)], [np.sin(wedge), np.cos(wedge)]])
        t_out = rot @ t_ws
        q1 = q0 + thick*n_ws
        poly = [q0 - 1.9*t_ws, q0 + 2.1*t_ws, q1 + 2.1*t_out, q1 - 1.9*t_out]
        ax.add_patch(mpatches.Polygon(poly, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1.0))
        eye = np.array([-2.6, 1.3])
        _eye_icon(ax, *eye, size=0.28, facing="right")
        start = eye + [0.3, 0.0]
        # primary: eye ray to the inner surface
        d = unit(q0 - start)
        r = refl(d, n_ws)
        ax.plot(*np.c_[start, q0], color=AR_IMAGE, lw=1.6)
        ax.plot(*np.c_[q0, q0 + 2.6*r], color=AR_IMAGE, lw=1.6)
        arrow(ax, *(q0 + 1.6*r), *(q0 + 1.2*r), color=AR_IMAGE, lw=1.6)
        # secondary: a parallel eye ray slightly lower, through the glass
        d2 = d
        p_in = hit_line(start + np.array([0.0, -0.12]), d2, q0, t_ws)
        d_g = refr(d2, n_ws, 1.0, n_g)
        n_out = np.array([t_out[1], -t_out[0]])
        p_back = hit_line(p_in, d_g, q1, t_out)
        d_g2 = refl(d_g, n_out)
        p_out = hit_line(p_back, d_g2, q0, t_ws)
        d_out = refr(d_g2, n_ws, n_g, 1.0)
        pts = np.array([start + [0.0, -0.12], p_in, p_back, p_out])
        ax.plot(pts[:, 0], pts[:, 1], color=AR_GHOST, lw=1.1, ls="--")
        ax.plot(*np.c_[p_out, p_out + 2.6*d_out], color=AR_GHOST, lw=1.1, ls="--")
        arrow(ax, *(p_out + 1.6*d_out), *(p_out + 1.2*d_out), color=AR_GHOST, lw=1.1)
        label(ax, *(q0 + 2.75*r + np.array([0.0, -0.1])), "from the HUD mirror", fontsize=8,
              va="top", color=AR_IMAGE)
        label(ax, eye[0], eye[1] - 0.45, "eye", fontsize=8, va="top")
        label(ax, *(q0 + 1.6*t_ws + 0.9*n_ws), "inner surface: image\nouter surface: ghost",
              fontsize=8, ha="left")
        label(ax, *(q1 - 1.2*t_out + 0.35*n_ws), "wedge (PVB interlayer)\nturns the ghost\n"
              "onto the image", fontsize=8, ha="left", va="top")
        _finish(ax, (-3.2, 4.6), (-2.0, 3.4), title)
        return
    if kind != "layout":
        raise ValueError("kind must be 'layout' or 'double_image'")
    ws0, ws1 = np.array([1.6, 1.2]), np.array([-1.0, 4.4])
    t_ws = unit(ws1 - ws0)
    n_ws = np.array([t_ws[1], -t_ws[0]])
    ax.add_patch(mpatches.Polygon([[-1.6, 0.0], [1.7, 0.0], [1.7, 1.2], [-1.6, 1.2]], closed=True,
                                  facecolor="0.93", edgecolor="0.6", lw=0.8))
    label(ax, -1.5, 0.08, "dashboard", fontsize=7, ha="left", va="bottom", color="0.4")
    ax.plot(*np.c_[ws0, ws1], color=EDGE, lw=4, alpha=0.6)
    label(ax, ws1[0] - 0.1, ws1[1] + 0.1, "windshield", fontsize=8, va="bottom")
    eye = np.array([-3.0, 2.75])
    hit = ws0 + 0.42*(ws1 - ws0)
    d = unit(hit - (eye + [0.3, 0.0]))
    r = refl(d, n_ws)                       # direction from the hit towards the HUD mirror
    m = hit + 1.45*(-r) if (hit + 1.45*(-r))[1] < 1.2 else hit + 1.45*r
    fold = np.array([-0.9, 0.55])
    pgu = np.array([0.6, 0.3])

    def draw_mirror(c, a, b, half, curve):
        nrm = unit(unit(a - c) + unit(b - c))
        tan = np.array([nrm[1], -nrm[0]])
        s_ = np.linspace(-1, 1, 30)
        pts = c[None, :] + half*s_[:, None]*tan[None, :] - curve*(1 - s_[:, None]**2)*nrm[None, :]
        ax.plot(pts[:, 0], pts[:, 1], color="0.3", lw=3, solid_capstyle="round")

    draw_mirror(m, fold, hit, 0.4, 0.08)
    draw_mirror(fold, pgu, m, 0.3, 0.0)
    ax.add_patch(mpatches.Rectangle((pgu[0] - 0.3, pgu[1] - 0.12), 0.6, 0.12, facecolor="0.3"))
    for p, q in ((pgu, fold), (fold, m), (m, hit), (hit, eye + [0.3, 0.0])):
        ax.plot(*np.c_[p, q], color=AR_IMAGE, lw=1.5)
    arrow(ax, *(0.5*(hit + eye + [0.3, 0.0]) + 0.1*d), *(0.5*(hit + eye + [0.3, 0.0]) - 0.1*d),
          color=AR_IMAGE, lw=1.5)
    label(ax, pgu[0] + 0.4, pgu[1] - 0.08, "display (PGU)", fontsize=8, ha="left", va="center")
    label(ax, fold[0], fold[1] + 0.35, "fold\nmirror", fontsize=8, va="bottom")
    label(ax, m[0] - 0.4, m[1] + 0.5, "concave freeform\nmirror", fontsize=8, ha="right")
    _eye_icon(ax, *eye, size=0.3, facing="right")
    ax.add_patch(mpatches.Rectangle((eye[0] - 0.15, eye[1] - 0.45), 0.3, 0.9, fill=False,
                                    edgecolor="0.4", lw=0.8, ls="--"))
    label(ax, eye[0], eye[1] - 0.55, "eye box", fontsize=8, va="top")
    vi = hit + 4.6*d
    ax.plot(*np.c_[hit, vi], color=AR_IMAGE, lw=1.0, ls=":")
    ax.add_patch(mpatches.Rectangle((vi[0] - 0.05, vi[1] - 0.35), 0.1, 0.7, facecolor=AR_IMAGE,
                                    alpha=0.35, edgecolor=AR_IMAGE))
    label(ax, vi[0], vi[1] + 0.45, "virtual image\n2 to 15 m ahead", fontsize=8, va="bottom",
          color=AR_IMAGE)
    _finish(ax, (-3.6, 6.4), (-0.3, 5.0), title)


# names from the other parts, imported at the end: the parts import each other
# and use these names only when their functions are called
from ._foundations import (  # noqa: E402
    _hyperbolic_lens,
    _lens_ray,
    _mirror_arc,
    _sag,
)
from ._instruments import (  # noqa: E402
    LASER,
    REFERENCE,
    TEST,
    _fold,
    arrow,
    band,
    beam_splitter,
    laser,
    rotated_detector,
)
