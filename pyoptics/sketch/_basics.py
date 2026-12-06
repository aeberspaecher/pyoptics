"""Sketches for the textbook basics: oscillator models of matter, the
geometry of the diffraction integrals, grating orders, two-beam
interferometers, the 4f system and stops and pupils. See pyoptics.sketch."""

import numpy as np

from ._primitives import (EDGE, GLASS, ILLUMINATION, IMAGING, METAL, STRAY, _finish, _patches, label, lens,
                          paraxial_ray, stop)
from ._instruments import arrow, beam_splitter


def oscillator_models(ax, title=None):
    """Sketch of the two models of optical constants (notebook 002, optical
    constants and Kramers-Kronig), not to scale.

    Left: a bound electron on a spring (Lorentz oscillator) driven by the
    field of the light wave; resonance E0 and damping gamma. Middle: free
    electrons in a metal (Drude model), accelerated by the field between
    collisions with the ions. Right: causality, the polarization responds
    only after the field pulse that drives it.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    # Lorentz: nucleus, spring, electron
    ax.add_patch(mp.Circle((0.0, 0.0), 0.32, facecolor="#f4c7c3", edgecolor=STRAY, lw=1.2))
    label(ax, 0.0, 0.0, "+", fontsize=13, color=STRAY)
    zs = np.linspace(0.32, 1.75, 200)
    ax.plot(zs, 0.12*np.sin((zs - 0.32)/(1.75 - 0.32)*2*np.pi*6), color="0.35", lw=1.2)
    ax.add_patch(mp.Circle((1.95, 0.0), 0.2, facecolor="#c9dff2", edgecolor=IMAGING, lw=1.2))
    label(ax, 1.95, 0.0, "−", fontsize=13, color=IMAGING)
    ax.add_patch(mp.Rectangle((2.25, -0.18), 0.35, 0.36, facecolor="0.85", edgecolor="0.5"))
    label(ax, 2.42, -0.38, "damping γ", fontsize=8, va="top")
    arrow(ax, 1.2, 0.85, 2.7, 0.85, color=ILLUMINATION, style="<|-|>")
    label(ax, 1.95, 1.08, "field E cos ωt", fontsize=8, color=ILLUMINATION)
    label(ax, 0.9, -0.38, "spring: E₀", fontsize=8, va="top")
    label(ax, 1.3, -1.25, "bound electron: Lorentz oscillator\nglass, absorption lines", fontsize=9)

    # Drude: ion lattice with free electrons
    x0 = 4.0
    for i in range(4):
        for j in range(3):
            ax.add_patch(mp.Circle((x0 + 0.6*i, -0.6 + 0.6*j), 0.13, facecolor="#f4c7c3",
                                   edgecolor=STRAY, lw=0.8))
    path = np.array([(x0 - 0.2, 0.3), (x0 + 0.45, 0.05), (x0 + 0.95, 0.55), (x0 + 1.55, 0.25),
                     (x0 + 1.95, -0.35), (x0 + 2.2, 0.15)])
    ax.plot(path[:, 0], path[:, 1], color=IMAGING, lw=1.0, ls="--")
    for p in path[1:-1]:
        ax.plot(*p, "x", color="0.3", ms=5)
    ax.add_patch(mp.Circle(tuple(path[-1]), 0.11, facecolor="#c9dff2", edgecolor=IMAGING, lw=1.2))
    label(ax, x0 + 0.9, 0.95, "collisions: γ = ħ/τ", fontsize=8)
    label(ax, x0 + 0.9, -1.25, "free electrons: Drude model\nmetals, plasma energy E_p", fontsize=9)

    # causality
    x1 = 7.6
    t = np.linspace(0, 2.6, 300)
    ax.plot([x1, x1 + 2.8], [-0.45, -0.45], color="0.4", lw=0.8)
    label(ax, x1 + 2.85, -0.45, "t", fontsize=9, ha="left")
    ax.plot([x1 + 0.3, x1 + 0.3], [-0.45, 0.9], color=ILLUMINATION, lw=2.2)
    label(ax, x1 + 0.3, 1.08, "field pulse", fontsize=8, color=ILLUMINATION)
    ax.plot(x1 + 0.3 + t, -0.45 + 0.55*np.exp(-t/0.9)*np.sin(2*np.pi*t/0.55), color=IMAGING, lw=1.3)
    ax.plot([x1 - 0.1, x1 + 0.3], [-0.45, -0.45], color=IMAGING, lw=2.0)
    label(ax, x1 + 1.6, 0.45, "polarization χ(t)", fontsize=8, color=IMAGING)
    label(ax, x1 + 1.3, -1.25, "causality: χ(t) = 0 for t < 0\n→ Kramers-Kronig", fontsize=9)
    _finish(ax, (-0.6, 10.8), (-1.8, 1.4), title)


def aperture_diffraction(ax, title=None):
    """Sketch of the diffraction integrals (notebook 106, diffraction
    integrals compared), not to scale.

    Left: a plane wave on a screen with an aperture; the field at P is an
    integral over the aperture with the distance r and the angle theta to
    the normal. The boundary values each theory assumes are listed. Right:
    the regimes along the axis behind an aperture of half width a.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    # screen along y at z = 0
    a = 0.8
    ax.add_patch(_patches().Rectangle((-0.06, a), 0.12, 1.6, facecolor=METAL))
    ax.add_patch(_patches().Rectangle((-0.06, -a - 1.6), 0.12, 1.6, facecolor=METAL))
    for z in (-1.6, -1.1, -0.6):
        ax.plot([z, z], [-2.1, 2.1], color=ILLUMINATION, lw=1.0)
    arrow(ax, -2.0, 1.9, -1.7, 1.9, color=ILLUMINATION)
    label(ax, -1.1, -2.35, "incident\nplane wave", fontsize=8, va="top", color=ILLUMINATION)
    P = (2.9, 1.05)
    Q = (0.0, 0.35)
    ax.plot(*P, "o", color="k", ms=4)
    label(ax, P[0] + 0.15, P[1] + 0.1, "P", fontsize=10, ha="left")
    ax.plot([Q[0], P[0]], [Q[1], P[1]], color=IMAGING, lw=1.2)
    ax.plot(*Q, "o", color=IMAGING, ms=3)
    label(ax, 1.5, 0.95, "r", fontsize=10, color=IMAGING)
    ax.plot([0, 1.1], [Q[1], Q[1]], color="0.5", lw=0.8, ls=":")
    th = np.arctan2(P[1] - Q[1], P[0] - Q[0])
    phi = np.linspace(0, th, 20)
    ax.plot(0.75*np.cos(phi), Q[1] + 0.75*np.sin(phi), color="0.3", lw=0.8)
    label(ax, 0.9, 0.48, "θ", fontsize=9)
    arrow(ax, 0.25, -a, 0.25, a, color="0.3", style="<|-|>")
    label(ax, 0.35, -0.35, "2a", fontsize=9, ha="left")
    label(ax, 0.45, -0.75, "Kirchhoff: u and ∂u/∂z of the incident\nwave in the aperture, 0 on the screen\n"
          "RS I: only u (cos θ obliquity)\nRS II: only ∂u/∂z (obliquity 1)", fontsize=8, ha="left", va="top")

    # regimes along z
    x0, x1 = 4.4, 10.4
    ax.plot([x0, x1], [0, 0], color="0.4", lw=1.0)
    arrow(ax, x1 - 0.2, 0, x1 + 0.1, 0, color="0.4")
    label(ax, x1 + 0.2, 0, "z", fontsize=10, ha="left")
    bounds = [x0, 5.2, 6.8, 8.6, x1]
    names = ["rigorous\n(~λ)", "Rayleigh-\nSommerfeld", "Fresnel\nz³ ≫ a⁴/λ", "Fraunhofer\nz ≫ a²/λ"]
    cols = ["#f4c7c3", "#fbe3b4", "#d6e9c6", "#c9dff2"]
    for (za, zb), name, c in zip(zip(bounds[:-1], bounds[1:]), names, cols):
        ax.add_patch(_patches().Rectangle((za, 0.15), zb - za, 0.9, facecolor=c, edgecolor="white"))
        label(ax, (za + zb)/2, 0.6, name, fontsize=8)
    ax.add_patch(_patches().Rectangle((x0 - 0.06, -0.5), 0.12, 0.35, facecolor=METAL))
    label(ax, x0, -0.7, "aperture", fontsize=8, va="top")
    label(ax, (x0 + x1)/2, 1.5, "more approximate →", fontsize=8, color="0.4")
    _finish(ax, (-2.3, 11.0), (-2.6, 2.3), title)


def grating_orders(ax, title=None):
    """Sketch of a diffraction grating (notebook 107, diffraction gratings),
    not to scale.

    Left: a plane wave at the angle theta_i on a grating of period Lambda;
    neighbouring grooves add the path difference Lambda (sin theta_m -
    sin theta_i) which must be m wavelengths: the reflected and transmitted
    orders. Right: a blazed (sawtooth) grating whose facets reflect the
    chosen order specularly.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    # binary grating along x at y = 0, substrate below
    period = 0.7
    ax.add_patch(mp.Rectangle((-2.6, -1.8), 5.2, 1.8, facecolor=GLASS, edgecolor=EDGE, lw=0.8))
    for i in range(-3, 4):
        ax.add_patch(mp.Rectangle((i*period - period/4, 0), period/2, 0.18, facecolor=GLASS, edgecolor=EDGE,
                                  lw=0.8))
    arrow(ax, -2*period - period/4, 0.42, -period - period/4, 0.42, color="0.3", style="<|-|>")
    label(ax, -1.5*period - period/4, 0.62, "Λ", fontsize=10)
    ti = np.radians(25)
    L = 2.4
    arrow(ax, -L*np.sin(ti), L*np.cos(ti), 0, 0.18, color=ILLUMINATION, lw=1.8)
    label(ax, -L*np.sin(ti) - 0.1, L*np.cos(ti) + 0.15, "θ_i", fontsize=9, color=ILLUMINATION)
    lam_over = 0.55
    n_sub = 1.5
    for m, c in ((0, "0.3"), (1, IMAGING), (-1, STRAY), (-2, "#5aa469")):
        s = np.sin(ti) + m*lam_over
        if abs(s) < 1:
            t = np.arcsin(s)
            arrow(ax, 0, 0.18, 2.0*np.sin(t), 0.18 + 2.0*np.cos(t), color=c)
            label(ax, 2.2*np.sin(t), 0.18 + 2.25*np.cos(t), "m = %+d" % m if m else "0 (specular)",
                  fontsize=8, color=c)
        s_t = (np.sin(ti) + m*lam_over)/n_sub
        if abs(s_t) < 1:
            t = np.arcsin(s_t)
            arrow(ax, 0, 0, 1.6*np.sin(t), -1.6*np.cos(t), color=c, lw=0.8)
    label(ax, 0.0, -2.1, "sin θ_m = sin θ_i + m λ/Λ  (reflected; transmitted: n sin θ_m)", fontsize=8, va="top")

    # blazed grating on the right
    x0 = 5.2
    d = 0.9
    tb = np.radians(20)
    h = d*np.tan(tb)
    xs, ys = [x0 - 1.8], [-0.4]
    for i in range(4):
        xa = x0 - 1.8 + i*d
        xs += [xa + d, xa + d]
        ys += [-0.4 + h, -0.4]
    poly = np.column_stack([xs + [xs[-1], xs[0]], ys + [-1.8, -1.8]])
    ax.add_patch(mp.Polygon(poly, closed=True, facecolor="0.8", edgecolor="0.3", lw=0.8))
    xa = x0 - 1.8 + 2*d
    nrm = np.array([-np.sin(tb), np.cos(tb)])
    c = np.array([xa + d/2, -0.4 + h/2])
    ax.plot([c[0], c[0] + 1.4*nrm[0]], [c[1], c[1] + 1.4*nrm[1]], color="0.4", lw=0.8, ls=":")
    label(ax, c[0] + 1.55*nrm[0], c[1] + 1.55*nrm[1], "facet normal", fontsize=8)
    ang = np.linspace(0, tb, 20)
    ax.plot(xa + 0.55*np.cos(ang), -0.4 + 0.55*np.sin(ang), color="0.3", lw=0.8)
    label(ax, xa + 0.75, -0.3, "θ_B", fontsize=9)
    arrow(ax, c[0] + 1.6*np.sin(tb + 0.15) * -1, c[1] + 1.6*np.cos(tb + 0.15), c[0] - 0.02, c[1] + 0.02,
          color=ILLUMINATION, lw=1.5)
    label(ax, x0, -2.1, "blazed: the facets mirror light into one order", fontsize=8, va="top")
    _finish(ax, (-2.9, 7.4), (-2.5, 2.7), title)


def two_beam_setups(ax, title=None):
    """Sketch of the two ways to make two beams interfere (notebook 121,
    two-beam interference), not to scale.

    Left: division of the wavefront, Young's double slit with a point
    source, the fringes on a screen with the period lambda L/d. Right:
    division of the amplitude, a Michelson interferometer with a beam
    splitter, a fixed and a movable mirror, and a detector or screen.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    from ._primitives import mirror, point_source

    mp = _patches()
    # Young
    point_source(ax, -1.0, 0.0)
    d = 0.6
    ax.add_patch(mp.Rectangle((0.45, -1.6), 0.1, 1.6 - d/2 - 0.06, facecolor=METAL))
    ax.add_patch(mp.Rectangle((0.45, -d/2 + 0.06), 0.1, d - 0.12, facecolor=METAL))
    ax.add_patch(mp.Rectangle((0.45, d/2 + 0.06), 0.1, 1.6 - d/2 - 0.06, facecolor=METAL))
    for y in (d/2, -d/2):
        ax.plot([-1.0, 0.5], [0.0, y], color=ILLUMINATION, lw=0.9)
        ax.plot([0.5, 3.4], [y, 0.9], color=IMAGING, lw=0.9)
    ax.plot([3.4, 3.4], [-1.6, 1.6], color="0.3", lw=2)
    yy = np.linspace(-1.5, 1.5, 300)
    ax.fill_betweenx(yy, 3.5, 3.5 + 0.35*(1 + np.cos(2*np.pi*yy/0.45))/2, color=IMAGING, alpha=0.6, lw=0)
    arrow(ax, 0.7, -d/2, 0.7, d/2, color="0.3", style="<|-|>")
    label(ax, 0.82, 0.0, "d", fontsize=9, ha="left")
    arrow(ax, 0.5, -1.85, 3.4, -1.85, color="0.3", style="<|-|>")
    label(ax, 1.95, -2.05, "L", fontsize=9)
    label(ax, 3.7, 1.85, "fringes,\nperiod λL/d", fontsize=8)
    label(ax, 1.3, 2.3, "division of the wavefront: Young", fontsize=9)

    # Michelson
    x0 = 7.2
    point_source(ax, x0 - 2.4, 0.0)
    ax.plot([x0 - 2.4, x0], [0, 0], color=ILLUMINATION, lw=1.2)
    beam_splitter(ax, x0, 0.0, 0.7)
    ax.plot([x0, x0 + 1.8], [0, 0], color=ILLUMINATION, lw=1.0)
    mirror(ax, x0 + 1.85, 0.0, 0.9, 0.0)
    label(ax, x0 + 2.05, 0.6, "mirror M1\n(movable)", fontsize=8, ha="left")
    arrow(ax, x0 + 2.05, -0.55, x0 + 2.55, -0.55, color="0.3", style="<|-|>")
    ax.plot([x0, x0], [0, 1.5], color=ILLUMINATION, lw=1.0)
    mirror(ax, x0, 1.55, 0.9, np.pi/2)
    label(ax, x0 + 0.55, 1.75, "mirror M2", fontsize=8, ha="left")
    ax.plot([x0, x0], [0, -1.5], color=IMAGING, lw=1.4)
    ax.add_patch(mp.Rectangle((x0 - 0.4, -1.75), 0.8, 0.18, facecolor="0.35"))
    label(ax, x0 + 0.55, -1.66, "screen or detector", fontsize=8, ha="left")
    label(ax, x0 - 0.1, 2.3, "division of the amplitude: Michelson", fontsize=9)
    _finish(ax, (-1.5, 10.6), (-2.3, 2.6), title)


def four_f_system(ax, title=None):
    """Sketch of the 4f system (notebook 307, 4f systems and spatial
    filtering), not to scale.

    An object in the front focal plane of the first lens; each plane wave
    (direction) leaving the object focuses to one point of the back focal
    plane, the Fourier plane, where a filter acts on the spectrum; the
    second lens transforms back and forms an inverted image at unit
    magnification in its back focal plane.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f = 2.0
    zs = [0.0, f, 2*f, 3*f, 4*f]
    lenses = [(zs[1], f), (zs[3], f)]
    lens(ax, zs[1], 1.4)
    lens(ax, zs[3], 1.4)
    # axial point bundle (imaging rays)
    for u in (-0.3, 0.3):
        z, y = paraxial_ray(lenses, 0.0, 0.0, u, 4*f)
        ax.plot(z, y, color=IMAGING, lw=1.0)
    # an off-axis object point
    for u in (-0.25, 0.15):
        z, y = paraxial_ray(lenses, 0.0, 0.7, u, 4*f)
        ax.plot(z, y, color=IMAGING, lw=0.7, alpha=0.6)
    # a plane wave leaving the object at an angle: focuses on the Fourier plane
    for y0 in (-0.6, 0.0, 0.6):
        z, y = paraxial_ray(lenses, 0.0, y0, 0.35, 2*f)
        ax.plot(z, y, color=ILLUMINATION, lw=1.0)
    ax.plot([0, 0], [-1.3, 1.3], color="0.3", lw=1.5)
    label(ax, 0, -1.6, "object\nt(x)", fontsize=8, va="top")
    ax.plot([2*f, 2*f], [-1.3, 1.3], color="0.5", lw=1.0, ls=":")
    stop(ax, 2*f, 1.3, openings=((0.0, 0.45),), width=0.08)
    label(ax, 2*f, -1.6, "Fourier plane\nfilter H(f_x)", fontsize=8, va="top")
    label(ax, 2*f + 0.05, f*0.35 + 0.15, "f_x = x/(λf)", fontsize=8, ha="left", color=ILLUMINATION)
    ax.plot([4*f, 4*f], [-1.3, 1.3], color="0.3", lw=1.5)
    label(ax, 4*f, -1.6, "image\nt(−x) ⊛ h", fontsize=8, va="top")
    for za, zb in zip(zs[:-1], zs[1:]):
        arrow(ax, za, 1.65, zb, 1.65, color="0.4", style="<|-|>")
        label(ax, (za + zb)/2, 1.85, "f", fontsize=9)
    _finish(ax, (-0.6, 8.6), (-2.3, 2.1), title)


def stops_and_pupils(ax, title=None):
    """Sketch of stops and pupils (notebook 408, stops, pupils and
    vignetting), not to scale.

    Two thin lenses with an aperture stop between them. The entrance pupil
    is the image of the stop through the first lens, the exit pupil its
    image through the second; the marginal ray from the axial object point
    grazes the rim of the stop, the chief ray from the edge of the field
    passes its centre (and so the centres of the pupils). A field stop in
    the image plane limits the field. Positions are traced paraxially.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    z1, f1, z2, f2, zs, rs = 0.0, 3.0, 3.0, 3.0, 1.2, 0.45
    lenses = [(z1, f1), (z2, f2)]
    z_obj, h_obj = -4.5, 0.9
    lens(ax, z1, 1.3)
    lens(ax, z2, 1.3)
    stop(ax, zs, 1.2, openings=((0.0, rs),), width=0.07)
    label(ax, zs, 1.4, "aperture\nstop", fontsize=8, va="bottom")
    # entrance pupil: image of the stop in lens 1 (seen from the object side)
    s = zs - z1
    zep = z1 + 1/(1/s - 1/f1) if s != f1 else np.inf
    mep = (zep - z1)/s
    # exit pupil: image of the stop in lens 2
    s2 = z2 - zs
    xp = z2 - 1/(1/s2 - 1/f2)
    mxp = (z2 - xp)/s2
    # image plane
    s_o = z1 - z_obj
    zi1 = z1 + 1/(1/f1 - 1/s_o)
    s_o2 = z2 - zi1
    zi = z2 + 1/(1/f2 - 1/s_o2)
    # marginal ray: from the axial object point to the rim of the stop
    u_m = rs/(zs - z_obj - (zs - z1)*(z1 - z_obj)/f1)
    z, y = paraxial_ray(lenses, z_obj, 0.0, u_m, zi)
    ax.plot(z, y, color=IMAGING, lw=1.3)
    ax.plot(z, -y, color=IMAGING, lw=1.3)
    # chief ray: from the edge of the object through the centre of the stop
    u_c = (0.0 - h_obj*(1 - (zs - z1)/f1))/(zs - z_obj - (zs - z1)*(z1 - z_obj)/f1)
    z, y = paraxial_ray(lenses, z_obj, h_obj, u_c, zi)
    ax.plot(z, y, color=STRAY, lw=1.3)
    # extend the object space chief ray to the entrance pupil (virtual)
    ax.plot([z_obj, zep], [h_obj, h_obj + u_c*(zep - z_obj)], color=STRAY, lw=0.8, ls="--")
    ax.plot([zep, zep], [-rs*abs(mep), rs*abs(mep)], color="#5aa469", lw=3)
    label(ax, zep, rs*abs(mep) + 0.15, "entrance\npupil", fontsize=8, va="bottom", color="#5aa469")
    ax.plot([xp, xp], [-rs*abs(mxp), rs*abs(mxp)], color="#8e5ba8", lw=3)
    label(ax, xp, -rs*abs(mxp) - 0.15, "exit\npupil", fontsize=8, va="top", color="#8e5ba8")
    ax.annotate("", (z_obj, h_obj), (z_obj, 0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.4))
    label(ax, z_obj, -0.25, "object", fontsize=8, va="top")
    y_img = paraxial_ray(lenses, z_obj, h_obj, u_c, zi)[1][-1]
    ax.annotate("", (zi, y_img), (zi, 0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.4))
    stop(ax, zi, 1.3, openings=((0.0, abs(y_img) + 0.05),), width=0.07, color="0.55")
    label(ax, zi, 1.45, "field\nstop", fontsize=8, va="bottom")
    label(ax, -2.0, -1.55, "marginal ray (blue): rim of the stop\nchief ray (red): centre of the stop",
          fontsize=8, va="top")
    ax.axhline(0, color="0.6", lw=0.6, ls="-.")
    _finish(ax, (z_obj - 0.4, zi + 0.6), (-2.3, 2.3), title)
