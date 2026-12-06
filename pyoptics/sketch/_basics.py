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
    """Sketch of the two ways to make two beams interfere (notebook 120,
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
    """Sketch of the 4f system (notebook 301, 4f systems and spatial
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
    """Sketch of stops and pupils (notebook 401, stops, pupils and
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


def rib_waveguide(ax, title=None):
    """Sketch of a rib waveguide and the effective index method (notebook
    720, slab waveguides), not to scale.

    Left: the cross section, a film of index n_f on a substrate n_s under a
    cover n_c, thickness H under the rib of width W and T beside it. Middle:
    first step, the vertical slabs under the rib and beside it, solved as
    three-layer slabs, give the effective indices N_I and N_II. Right:
    second step, a horizontal slab of width W and index N_I between
    claddings N_II gives the effective index of the rib.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    film, sub, cov = "#9ec3e6", "#e8e2d0", "#fbfbfb"
    W, H, T = 1.2, 0.7, 0.3

    def box(x0, y0, w, h, fc, **kw):
        ax.add_patch(mp.Rectangle((x0, y0), w, h, facecolor=fc, edgecolor=EDGE, lw=0.8, **kw))

    # cross section
    box(-2.0, -1.0, 4.0, 1.0, sub)
    box(-2.0, 0.0, 4.0, T, film)
    box(-W/2, T, W, H - T, film)
    label(ax, 0.0, -0.5, "substrate n_s", fontsize=8)
    label(ax, 1.3, 0.15, "n_f", fontsize=8)
    label(ax, 1.35, 1.05, "cover n_c", fontsize=8)
    arrow(ax, -W/2, H + 0.15, W/2, H + 0.15, color="0.3", style="<|-|>")
    label(ax, 0.0, H + 0.32, "W", fontsize=8)
    arrow(ax, -0.85, 0.0, -0.85, H, color="0.3", style="<|-|>")
    label(ax, -1.0, H/2, "H", fontsize=8, ha="right")
    arrow(ax, 1.75, 0.0, 1.75, T, color="0.3", style="<|-|>")
    label(ax, 1.9, T/2, "T", fontsize=8, ha="left")
    for xx in (-W/2, W/2):
        ax.plot([xx, xx], [-1.0, 1.4], color=STRAY, lw=0.8, ls=":")
    label(ax, -1.4, 0.9, "II", fontsize=9, color=STRAY)
    label(ax, 0.0, 0.5, "I", fontsize=9, color=STRAY)
    label(ax, 1.4, 0.9, "II", fontsize=9, color=STRAY)
    # step 1: vertical slabs
    x1 = 3.2
    for dx, h, name in ((0.0, H, "N_I"), (1.2, T, "N_II")):
        box(x1 + dx, -1.0, 0.6, 1.0, sub)
        box(x1 + dx, 0.0, 0.6, h, film)
        box(x1 + dx, h, 0.6, 1.3 - h, cov)
        label(ax, x1 + dx + 0.3, -1.25, name, fontsize=9, color=IMAGING)
    label(ax, x1 + 0.9, 1.6, "1. vertical slabs", fontsize=9)
    arrow(ax, 2.25, 0.2, 2.95, 0.2, color="0.4")
    arrow(ax, 5.1, 0.0, 5.7, 0.0, color="0.4")
    # step 2: horizontal slab
    x2 = 5.9
    box(x2, -0.3, 0.9, 0.6, "#cfe2f3")
    box(x2 + 0.9, -0.3, W, 0.6, film)
    box(x2 + 0.9 + W, -0.3, 0.9, 0.6, "#cfe2f3")
    label(ax, x2 + 0.45, 0.0, "N_II", fontsize=8)
    label(ax, x2 + 0.9 + W/2, 0.0, "N_I", fontsize=8)
    label(ax, x2 + 1.35 + W, 0.0, "N_II", fontsize=8)
    label(ax, x2 + 0.9 + W/2, 1.6, "2. horizontal slab of width W", fontsize=9)
    label(ax, x2 + 0.9 + W/2, -0.65, "→ effective index of the rib", fontsize=8, va="top", color=IMAGING)
    _finish(ax, (-2.2, x2 + 3.2), (-1.5, 1.9), title)


def mie_geometry(ax, title=None):
    """Sketch of scattering by a sphere (notebook 234, Mie scattering), not
    to scale.

    A plane wave travels to the right onto a sphere of radius a; the
    scattered wave leaves in the direction theta from the forward
    direction, in the scattering plane (the plane of incident and scattered
    directions). S1 is the amplitude for light polarized perpendicular to
    that plane, S2 for light polarized in it.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    for y in np.linspace(-0.9, 0.9, 7):
        arrow(ax, -3.0, y, -1.6, y, color=ILLUMINATION)
    for xw in (-2.6, -2.2, -1.8):
        ax.plot([xw, xw], [-1.05, 1.05], color=ILLUMINATION, lw=0.6, alpha=0.5)
    label(ax, -2.3, 1.3, "plane wave, λ", fontsize=9, color=ILLUMINATION)
    ax.add_patch(mp.Circle((0, 0), 0.6, facecolor=GLASS, edgecolor=EDGE, lw=1.2))
    ax.plot([0, 0.6*np.cos(np.radians(-35))], [0, 0.6*np.sin(np.radians(-35))], color="0.3", lw=0.8)
    label(ax, 0.32, -0.12, "a", fontsize=9)
    label(ax, 0.0, -0.85, "n_sphere in n_medium", fontsize=8)
    ax.plot([0, 2.6], [0, 0], color="0.6", lw=0.8, ls="--")
    th = np.radians(40)
    arrow(ax, 0.65*np.cos(th), 0.65*np.sin(th), 2.4*np.cos(th), 2.4*np.sin(th), color=IMAGING)
    t = np.linspace(0, th, 50)
    ax.plot(1.2*np.cos(t), 1.2*np.sin(t), color=IMAGING, lw=0.8)
    label(ax, 1.38, 0.42, "θ", fontsize=10, color=IMAGING)
    # polarizations at the end of the scattered ray
    xe, ye = 2.6*np.cos(th), 2.6*np.sin(th)
    d = np.array([-np.sin(th), np.cos(th)])*0.35
    arrow(ax, xe - d[0], ye - d[1], xe + d[0], ye + d[1], color=STRAY, style="<|-|>")
    label(ax, xe + 0.55, ye + 0.25, "S2: in the\nscattering plane", fontsize=8, color=STRAY, ha="left")
    ax.add_patch(mp.Circle((xe, ye), 0.07, facecolor="white", edgecolor="#5aa469", lw=1.2))
    ax.plot([xe], [ye], ".", color="#5aa469", ms=3)
    label(ax, xe + 0.55, ye - 0.35, "S1: perpendicular\n(out of the page)", fontsize=8, color="#5aa469", ha="left")
    # backscattering and forward
    arrow(ax, -0.65, 0.0, -1.3, -0.45, color=IMAGING, style="-|>")
    label(ax, -1.25, -0.75, "θ = 180°: back", fontsize=8, color=IMAGING)
    label(ax, 2.75, -0.15, "θ = 0: forward", fontsize=8, color="0.4", ha="left")
    _finish(ax, (-3.2, 4.6), (-1.4, 2.4), title)


def _spherical_element(ax, z0, t, c1, c2, h, color=GLASS, edgecolor=EDGE, zorder=3):
    """Element between two spherical surfaces of curvatures c1 and c2, front
    vertex at z0, centre thickness t, semi-diameter h."""

    mp = _patches()
    y = np.linspace(-h, h, 61)

    def sag(c):
        return c*y**2/(1 + np.sqrt(1 - (c*y)**2))

    pts = np.r_[np.c_[z0 + sag(c1), y], np.c_[z0 + t + sag(c2)[::-1], y[::-1]]]
    ax.add_patch(mp.Polygon(pts, closed=True, facecolor=color, edgecolor=edgecolor, lw=1.1, zorder=zorder))


def achromat_doublet(ax, title=None):
    """Sketch of a singlet and a cemented achromat (notebook 430, designing
    an achromat by hand), not to scale.

    Left: a positive singlet bends blue light more than red, so the blue
    focus lies closer to the lens (longitudinal colour, f/V). Right: a
    cemented doublet of a positive crown (high Abbe number) and a weaker
    negative flint (low Abbe number); the flint cancels the colour of the
    crown, F (blue) and C (red) share one focus, and only a small secondary
    spectrum remains (the g line, violet, focuses a little behind it).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    blue, red, violet = "#2a7ab9", "#d6604d", "#8e5ba8"
    # singlet
    lens(ax, 0.0, 1.1, thickness=0.35)
    for color, zf in ((blue, 3.0), (red, 3.6)):
        for y in (0.85, -0.85):
            ax.plot([-1.6, 0.0, zf + 0.5], [y, y, y - (zf + 0.5)*y/zf], color=color, lw=1.2)
    ax.plot([3.0, 3.6], [-0.6, -0.6], color="0.3", lw=0.8)
    for z in (3.0, 3.6):
        ax.plot([z, z], [-0.68, -0.52], color="0.3", lw=0.8)
    label(ax, 3.3, -0.85, "f/V", fontsize=9)
    label(ax, 3.0, 0.25, "F", fontsize=9, color=blue)
    label(ax, 3.6, 0.25, "C", fontsize=9, color=red)
    label(ax, 0.0, -1.45, "singlet: blue focuses short", fontsize=9)
    # doublet: crown (equiconvex) and flint (plano-concave-ish) cemented
    z0 = 6.5
    c = 0.35
    _spherical_element(ax, z0, 0.75, c, -c, 1.1)
    _spherical_element(ax, z0 + 0.75, 0.2, -c, -0.03, 1.1, color="#e6d3ec", edgecolor="#6b4a80")
    label(ax, z0 + 0.2, 1.35, "crown\nhigh V, φ₁ > 0", fontsize=8, va="bottom")
    label(ax, z0 + 1.6, 1.35, "flint\nlow V, φ₂ < 0", fontsize=8, va="bottom", color="#6b4a80")
    zf = 3.4
    zb = z0 + 0.95
    zg = zf + 0.5
    for y in (0.85, -0.85):
        ax.plot([z0 - 1.6, z0 + 0.4, zb + zf + 0.5], [y, y, y - (zf + 0.5)*y/zf], color=blue, lw=1.6)
        ax.plot([z0 - 1.6, z0 + 0.4, zb + zf + 0.5], [y, y, y - (zf + 0.5)*y/zf], color=red, lw=1.0, ls=(0, (4, 3)))
        ax.plot([z0 - 1.6, z0 + 0.4, zb + zg + 0.4], [y + 0.04*np.sign(y), y + 0.04*np.sign(y),
                y - (zg + 0.4)*y/zg], color=violet, lw=0.9)
    label(ax, zb + zf - 0.1, -0.35, "F = C", fontsize=9)
    label(ax, zb + zg, 0.3, "g", fontsize=9, color=violet)
    label(ax, z0 + 0.3, -1.45, "cemented achromat: F and C meet,\nsecondary spectrum remains", fontsize=9,
          va="top")
    ax.axhline(0, color="0.6", lw=0.6, ls="-.")
    _finish(ax, (-1.8, z0 + 5.2), (-2.0, 2.0), title)


def _box(ax, z, y, w, h, text, fontsize=8, color="0.93"):
    mp = _patches()
    ax.add_patch(mp.FancyBboxPatch((z - w/2, y - h/2), w, h, boxstyle="round,pad=0.04", facecolor=color,
                                   edgecolor="0.4", lw=0.9, zorder=4))
    label(ax, z, y, text, fontsize=fontsize, zorder=5)


def hbt_and_homodyne(ax, title=None):
    """Sketch of the two measurements of quantum light (notebook 740,
    antibunching and squeezed light), not to scale.

    Left: Hanbury Brown and Twiss. The light of a single emitter is split
    by a 50:50 beam splitter onto two single-photon detectors; a time
    tagger histograms the delays tau between their clicks, which is
    proportional to g2(tau) and shows a dip at tau = 0 for a single emitter.
    Right: balanced homodyne detection. The signal and a strong local
    oscillator of phase theta meet at a 50:50 beam splitter; the difference
    of the two photocurrents is proportional to the quadrature X_theta of
    the signal, and its noise shows the squeezing.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    from ._primitives import point_source

    mp = _patches()
    # HBT
    point_source(ax, -2.6, 0.0, color=STRAY, size=110)
    label(ax, -2.6, -0.35, "single\nemitter", fontsize=8, va="top")
    ax.plot([-2.4, 0.0], [0, 0], color=STRAY, lw=1.3)
    beam_splitter(ax, 0.0, 0.0, 0.7, orientation="\\")
    ax.plot([0.0, 1.6], [0, 0], color=STRAY, lw=1.3)
    ax.plot([0.0, 0.0], [0, -1.4], color=STRAY, lw=1.3)
    ax.add_patch(mp.Rectangle((1.6, -0.25), 0.25, 0.5, facecolor="0.35", zorder=4))
    ax.add_patch(mp.Rectangle((-0.25, -1.65), 0.5, 0.25, facecolor="0.35", zorder=4))
    label(ax, 1.72, 0.45, "SPAD A", fontsize=8)
    label(ax, -0.55, -1.53, "SPAD B", fontsize=8, ha="right")
    ax.plot([1.85, 2.6, 2.6], [0, 0, -0.95], color="0.4", lw=0.8)
    ax.plot([0.25, 2.1], [-1.53, -1.53], color="0.4", lw=0.8)
    _box(ax, 2.6, -1.45, 1.4, 0.75, "time tagger:\nhistogram of\nt_B − t_A", fontsize=7)
    tt = np.linspace(-1, 1, 200)
    gg = 1 - np.exp(-np.abs(tt)/0.18)
    ax.plot(1.9 + 0.7*(tt + 1), -2.6 + 0.55*gg, color=IMAGING, lw=1.3)
    ax.plot([1.9, 3.3], [-2.6, -2.6], color="0.5", lw=0.6)
    label(ax, 2.6, -2.85, "g2(τ): dip at τ = 0", fontsize=8, color=IMAGING, va="top")
    label(ax, 0.0, 1.5, "Hanbury Brown and Twiss", fontsize=9)

    # homodyne
    x0 = 7.6
    ax.plot([x0 - 2.6, x0], [0, 0], color=STRAY, lw=1.6)
    label(ax, x0 - 2.6, 0.25, "signal\n(squeezed)", fontsize=8, va="bottom", ha="left")
    ax.plot([x0, x0], [1.9, 0], color=ILLUMINATION, lw=3.0)
    label(ax, x0 + 0.15, 1.75, "local oscillator,\nphase θ", fontsize=8, ha="left")
    beam_splitter(ax, x0, 0.0, 0.7, orientation="\\")
    ax.plot([x0, x0 + 1.5], [0, 0], color="#e07a3a", lw=2.0)
    ax.plot([x0, x0], [0, -1.4], color="#e07a3a", lw=2.0)
    ax.add_patch(mp.Rectangle((x0 + 1.5, -0.25), 0.25, 0.5, facecolor="0.35", zorder=4))
    ax.add_patch(mp.Rectangle((x0 - 0.25, -1.65), 0.5, 0.25, facecolor="0.35", zorder=4))
    label(ax, x0 + 1.62, 0.45, "PD 1", fontsize=8)
    label(ax, x0 - 0.4, -1.53, "PD 2", fontsize=8, ha="right")
    ax.plot([x0 + 1.75, x0 + 2.5, x0 + 2.5], [0, 0, -1.1], color="0.4", lw=0.8)
    ax.plot([x0 + 0.25, x0 + 2.0], [-1.53, -1.53], color="0.4", lw=0.8)
    ax.add_patch(mp.Circle((x0 + 2.5, -1.53), 0.38, facecolor="white", edgecolor="0.4", lw=0.9, zorder=4))
    label(ax, x0 + 2.5, -1.53, "−", fontsize=12, zorder=5)
    arrow(ax, x0 + 2.5, -1.92, x0 + 2.5, -2.4)
    label(ax, x0 + 2.5, -2.55, "i₁ − i₂ ∝ X_θ:\nnoise below shot noise", fontsize=8, va="top")
    label(ax, x0, 2.55, "balanced homodyne detection", fontsize=9)
    _finish(ax, (-3.3, x0 + 4.0), (-3.4, 3.0), title)


def multiphoton_interference(ax, title=None):
    """Sketch of two- and three-photon interference (notebook 741,
    multiphoton interference), not to scale.

    Left: two photons meet at a 50:50 beam splitter. For a coincidence both
    must be transmitted (amplitude t**2 = 1/2) or both reflected
    ((i r)**2 = -1/2); the two amplitudes cancel if the photons are
    identical, and both leave together (Hong-Ou-Mandel). Right: three
    photons in a multiport of three modes (a mesh of beam splitters and
    phase shifters), counted at the outputs; the amplitudes are
    permanents of the 3 x 3 unitary.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    c1, c2 = STRAY, IMAGING
    # HOM: two small panels with the two paths
    for k, (lab, amp) in enumerate((("both transmitted", "t·t = +1/2"), ("both reflected", "(ir)·(ir) = −1/2"))):
        z0 = 3.2*k
        beam_splitter(ax, z0, 0.0, 0.8, orientation="/")
        ax.plot([z0 - 1.2, z0], [0, 0], color=c1, lw=1.4)
        ax.plot([z0, z0], [-1.2, 0], color=c2, lw=1.4)
        if k == 0:
            ax.plot([z0, z0 + 1.2], [0, 0], color=c1, lw=1.4)
            ax.plot([z0, z0], [0, 1.2], color=c2, lw=1.4)
        else:
            ax.plot([z0, z0], [0, 1.2], color=c1, lw=1.4)
            ax.plot([z0, z0 + 1.2], [0, 0], color=c2, lw=1.4)
        ax.scatter([z0 - 1.0, z0], [0, -1.0], s=40, color=[c1, c2], zorder=6)
        ax.add_patch(mp.Rectangle((z0 + 1.2, -0.2), 0.2, 0.4, facecolor="0.35", zorder=4))
        ax.add_patch(mp.Rectangle((z0 - 0.2, 1.2), 0.4, 0.2, facecolor="0.35", zorder=4))
        label(ax, z0, -1.55, f"{lab}\n{amp}", fontsize=8, va="top")
    label(ax, 1.6, 0.0, "+", fontsize=16)
    label(ax, 1.6, 2.0, "coincidence amplitude: the two paths cancel", fontsize=9)

    # multiport
    x0, w, ys = 7.2, 3.0, (0.9, 0.0, -0.9)
    ax.add_patch(mp.FancyBboxPatch((x0, -1.3), w, 2.6, boxstyle="round,pad=0.05", facecolor="#eef3f8",
                                   edgecolor="0.5", lw=0.9))
    for y, c in zip(ys, (STRAY, IMAGING, "#5aa469")):
        ax.plot([x0 - 1.0, x0], [y, y], color=c, lw=1.4)
        ax.scatter([x0 - 0.8], [y], s=40, color=c, zorder=6)
        ax.plot([x0 + w, x0 + w + 0.8], [y, y], color="0.4", lw=1.2)
        ax.add_patch(mp.Rectangle((x0 + w + 0.8, y - 0.17), 0.2, 0.34, facecolor="0.35", zorder=4))
    # mesh of couplers
    for zc, pair in ((x0 + 0.6, (0, 1)), (x0 + 1.5, (1, 2)), (x0 + 2.4, (0, 1))):
        ya, yb = ys[pair[0]], ys[pair[1]]
        ax.plot([zc - 0.35, zc + 0.35], [ya, yb], color="0.45", lw=1.0)
        ax.plot([zc - 0.35, zc + 0.35], [yb, ya], color="0.45", lw=1.0)
    for y in ys:
        ax.plot([x0, x0 + w], [y, y], color="0.75", lw=0.6, zorder=1)
    label(ax, x0 + w/2, -1.6, "multiport U (m = 3)", fontsize=8, va="top")
    label(ax, x0 + w + 1.0, -1.6, "photon\ncounters", fontsize=8, va="top")
    label(ax, x0 + w/2, 2.0, "three photons: amplitudes are permanents", fontsize=9)
    _finish(ax, (-1.6, x0 + w + 1.6), (-2.5, 2.4), title)


def bb84_setup(ax, title=None):
    """Sketch of a BB84 link with polarization encoding (notebook 742,
    quantum key distribution), not to scale.

    Alice attenuates a pulsed laser to well below one photon per pulse and
    sets each pulse to one of four polarizations, H or V (rectilinear
    basis) or D or A (diagonal basis). The pulses travel through a fibre,
    where an eavesdropper may tap them. Bob chooses the basis passively
    with a 50:50 beam splitter: one arm analyses H/V with a polarizing beam
    splitter, the other D/A behind a half-wave plate at 22.5 degrees; four
    single-photon detectors register the bits.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    beam = STRAY
    # Alice
    ax.add_patch(mp.FancyBboxPatch((-0.2, -1.1), 4.4, 2.2, boxstyle="round,pad=0.05", facecolor="#f6f1e8",
                                   edgecolor="0.6", lw=0.8))
    label(ax, 2.0, 1.35, "Alice", fontsize=10)
    _box(ax, 0.5, 0.0, 0.8, 0.5, "laser", fontsize=8)
    _box(ax, 1.75, 0.0, 0.9, 0.5, "attenuator\nμ ≈ 0.5", fontsize=7)
    _box(ax, 3.3, 0.0, 1.0, 0.5, "polarization\nmodulator", fontsize=7)
    for z0, z1 in ((0.9, 1.3), (2.2, 2.8)):
        ax.plot([z0, z1], [0, 0], color=beam, lw=1.2)
    # the four states
    for k, (ang, txt) in enumerate(((0, "H"), (90, "V"), (45, "D"), (135, "A"))):
        zc, yc = 0.6 + 0.9*k, -0.7
        d = 0.18*np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        arrow(ax, zc - d[0], yc - d[1], zc + d[0], yc + d[1], color="0.25", style="<|-|>")
        label(ax, zc + 0.3, yc, txt, fontsize=8)
    # fibre and Eve
    zf = np.linspace(4.2, 8.0, 200)
    ax.plot(zf, 0.08*np.sin(2*np.pi*(zf - 4.2)/0.6), color=beam, lw=1.2)
    label(ax, 6.1, 0.35, "fibre, 0.2 dB/km", fontsize=8)
    ax.plot([6.1, 6.1], [-0.1, -0.9], color="0.3", lw=0.9, ls="--")
    _box(ax, 6.1, -1.2, 0.9, 0.45, "Eve?", fontsize=8, color="#f4dede")
    # Bob
    zb = 8.2
    ax.add_patch(mp.FancyBboxPatch((zb - 0.1, -2.5), 4.6, 3.9, boxstyle="round,pad=0.05", facecolor="#eaf1f7",
                                   edgecolor="0.6", lw=0.8))
    label(ax, zb + 2.2, 1.65, "Bob", fontsize=10)
    ax.plot([8.0, zb + 0.6], [0, 0], color=beam, lw=1.2)
    beam_splitter(ax, zb + 0.6, 0.0, 0.5, orientation="\\")
    label(ax, zb + 0.6, 0.45, "50:50:\nbasis", fontsize=7, va="bottom")
    # arm 1: H/V
    ax.plot([zb + 0.6, zb + 2.4], [0, 0], color=beam, lw=1.2)
    ax.add_patch(mp.Rectangle((zb + 2.2, -0.2), 0.4, 0.4, facecolor="#9fc5e0", edgecolor="0.4", zorder=4))
    ax.plot([zb + 2.2, zb + 2.6], [-0.2, 0.2], color="0.4", lw=0.8, zorder=5)
    label(ax, zb + 2.4, -0.35, "PBS", fontsize=7, va="top")
    ax.plot([zb + 2.6, zb + 3.6], [0, 0], color=beam, lw=1.0)
    ax.plot([zb + 2.4, zb + 2.4], [0.2, 0.9], color=beam, lw=1.0)
    ax.add_patch(mp.Rectangle((zb + 3.6, -0.15), 0.2, 0.3, facecolor="0.35", zorder=4))
    ax.add_patch(mp.Rectangle((zb + 2.25, 0.9), 0.3, 0.2, facecolor="0.35", zorder=4))
    label(ax, zb + 3.95, 0.0, "H", fontsize=8, ha="left")
    label(ax, zb + 2.75, 1.0, "V", fontsize=8, ha="left")
    # arm 2: D/A
    ax.plot([zb + 0.6, zb + 0.6], [0, -1.6], color=beam, lw=1.2)
    ax.add_patch(mp.Rectangle((zb + 0.4, -0.95), 0.4, 0.08, facecolor="#c9b3d9", edgecolor="0.4", zorder=4))
    label(ax, zb + 0.95, -0.9, "λ/2 at 22.5°", fontsize=7, ha="left")
    ax.add_patch(mp.Rectangle((zb + 0.4, -1.8), 0.4, 0.4, facecolor="#9fc5e0", edgecolor="0.4", zorder=4))
    ax.plot([zb + 0.4, zb + 0.8], [-1.8, -1.4], color="0.4", lw=0.8, zorder=5)
    ax.plot([zb + 0.8, zb + 1.8], [-1.6, -1.6], color=beam, lw=1.0)
    ax.plot([zb + 0.6, zb + 0.6], [-1.8, -2.2], color=beam, lw=1.0)
    ax.add_patch(mp.Rectangle((zb + 1.8, -1.75), 0.2, 0.3, facecolor="0.35", zorder=4))
    ax.add_patch(mp.Rectangle((zb + 0.45, -2.4), 0.3, 0.2, facecolor="0.35", zorder=4))
    label(ax, zb + 2.15, -1.6, "D", fontsize=8, ha="left")
    label(ax, zb + 0.95, -2.3, "A", fontsize=8, ha="left")
    label(ax, 6.1, -2.3, "public channel: bases, error correction,\nprivacy amplification", fontsize=8)
    _finish(ax, (-0.6, zb + 4.8), (-2.8, 2.0), title)


def pulse_measurement_setups(ax, title=None):
    """Sketch of two ways to measure an ultrashort pulse with itself
    (notebook 118, measuring ultrashort pulses), not to scale.

    Left: a noncollinear second harmonic autocorrelator. A beam splitter
    makes two copies of the pulse, one of them is delayed by tau on a
    translation stage, and a lens crosses both in a thin SHG crystal. The
    second harmonic generated by one photon from each beam leaves along the
    bisector; a detector behind an iris records the intensity
    autocorrelation, a spectrometer the SHG FROG trace. Right: SPIDER. Two
    replicas of the pulse, delayed by tau, are mixed in a crystal with a
    strongly chirped copy. Each replica meets a different, almost
    monochromatic part of the chirped pulse, so the two upconverted
    replicas are sheared in frequency by Omega; a spectrometer records
    their interference.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    beam, shg = "#d6604d", "#2a7ab9"
    # --- left: autocorrelator / FROG
    label(ax, 2.9, 1.55, "SHG autocorrelator / FROG", fontsize=10)
    ax.plot([-0.6, 1.0], [0.5, 0.5], color=beam, lw=1.4)
    arrow(ax, -0.6, 0.5, -0.1, 0.5, color=beam)
    label(ax, -0.4, 0.75, "pulse", fontsize=8)
    ax.plot([1.0, 3.5], [0.5, 0.5], color=beam, lw=1.4)
    ax.plot([1.0, 1.0], [0.5, -0.5], color=beam, lw=1.4)
    ax.plot([1.0, 3.5], [-0.5, -0.5], color=beam, lw=1.4)
    beam_splitter(ax, 1.0, 0.5, 0.45, orientation="\\")
    beam_splitter(ax, 1.0, -0.5, 0.45, orientation="\\", color="0.55")
    ax.add_patch(mp.Rectangle((1.75, -0.75), 0.7, 0.5, facecolor="0.93", edgecolor="0.4", lw=0.9, zorder=4))
    label(ax, 2.1, -0.5, "delay", fontsize=7, zorder=5)
    arrow(ax, 1.75, -0.95, 2.45, -0.95, color="0.25", style="<|-|>")
    label(ax, 2.1, -1.15, "τ", fontsize=9)
    lens(ax, 3.5, 0.75)
    ax.plot([3.5, 4.6], [0.5, 0.0], color=beam, lw=1.4)
    ax.plot([3.5, 4.6], [-0.5, 0.0], color=beam, lw=1.4)
    ax.plot([4.6, 5.3], [0.0, -0.32], color=beam, lw=1.0, alpha=0.5)
    ax.plot([4.6, 5.3], [0.0, 0.32], color=beam, lw=1.0, alpha=0.5)
    ax.add_patch(mp.Rectangle((4.53, -0.35), 0.14, 0.7, facecolor="#c9b3d9", edgecolor="0.4", lw=0.8, zorder=4))
    label(ax, 4.6, -0.55, "SHG\ncrystal", fontsize=7, va="top")
    ax.plot([4.67, 5.9], [0, 0], color=shg, lw=1.6)
    stop(ax, 5.4, 0.45, openings=((0.0, 0.1),))
    _box(ax, 6.55, 0.0, 1.3, 0.75, "detector (AC)\nor\nspectrometer\n(FROG)", fontsize=7)
    # --- right: SPIDER
    z0 = 8.6
    label(ax, z0 + 3.0, 1.55, "SPIDER", fontsize=10)
    ax.plot([z0 - 0.6, z0 + 0.4], [0.7, 0.7], color=beam, lw=1.4)
    arrow(ax, z0 - 0.6, 0.7, z0 - 0.1, 0.7, color=beam)
    beam_splitter(ax, z0 + 0.4, 0.7, 0.45, orientation="\\")
    ax.plot([z0 + 0.4, z0 + 1.2], [0.7, 0.7], color=beam, lw=1.4)
    _box(ax, z0 + 2.0, 0.7, 1.6, 0.55, "etalon: two replicas,\ndelay τ", fontsize=7)
    ax.plot([z0 + 2.8, z0 + 4.4], [0.7, 0.08], color=beam, lw=1.4)
    for dz in (0.0, 0.18):
        ax.plot([z0 + 3.2 + dz, z0 + 3.2 + dz], [0.48, 0.66], color=beam, lw=2.2)
    ax.plot([z0 + 0.4, z0 + 0.4], [0.7, -0.7], color=beam, lw=1.4)
    beam_splitter(ax, z0 + 0.4, -0.7, 0.45, orientation="\\", color="0.55")
    ax.plot([z0 + 0.4, z0 + 1.2], [-0.7, -0.7], color=beam, lw=1.4)
    _box(ax, z0 + 2.0, -0.7, 1.6, 0.55, "stretcher:\nlarge GDD", fontsize=7)
    zc = np.linspace(z0 + 2.9, z0 + 3.9, 120)
    ax.plot(zc, -0.7 + 0.08*np.sin(2*np.pi*(zc - zc[0])*(2 + 6*(zc - zc[0]))), color=beam, lw=1.0)
    ax.plot([z0 + 3.9, z0 + 4.4], [-0.7, -0.08], color=beam, lw=1.4)
    ax.add_patch(mp.Rectangle((z0 + 4.4, -0.35), 0.16, 0.7, facecolor="#c9b3d9", edgecolor="0.4", lw=0.8,
                              zorder=4))
    label(ax, z0 + 4.48, -0.55, "SFG\ncrystal", fontsize=7, va="top")
    ax.plot([z0 + 4.56, z0 + 5.6], [0, 0], color=shg, lw=1.6)
    _box(ax, z0 + 6.2, 0.0, 1.2, 0.55, "spectrometer", fontsize=7)
    label(ax, z0 + 3.0, -1.45, "the replicas meet the chirped pulse at frequencies\n"
          "ω₁ and ω₁ + Ω: upconverted copies sheared by Ω", fontsize=7)
    _finish(ax, (-0.9, z0 + 7.0), (-1.8, 1.9), title)


def metalens_pillars(ax, title=None):
    """Sketch of a metalens (notebook 235, metasurface lenses), not to
    scale.

    Left: one unit cell, a square dielectric pillar of width w and height H
    on a glass substrate, repeated with the lattice period P. Right: a
    metalens in cross section. The pillars grow wider towards the centre,
    in rings that repeat with every 2 pi of the lens phase, so that the
    plane wave from the substrate leaves as a converging spherical wave.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    pillar, sub = "#8fb8d8", "#e8eef2"
    # --- unit cell
    ax.add_patch(mp.Rectangle((-0.2, -1.6), 3.0, 0.6, facecolor=sub, edgecolor="0.5", lw=0.8))
    label(ax, 1.3, -1.3, "glass substrate", fontsize=8)
    for z0 in (0.0, 1.0, 2.0):
        ax.add_patch(mp.Rectangle((z0 + 0.25, -1.0), 0.3, 1.6, facecolor=pillar, edgecolor="0.35", lw=0.8))
    ax.plot([0.9, 0.9], [-1.0, 1.0], color="0.5", lw=0.6, ls=":")
    ax.plot([1.9, 1.9], [-1.0, 1.0], color="0.5", lw=0.6, ls=":")
    arrow(ax, 0.9, 0.95, 1.9, 0.95, color="0.25", style="<|-|>")
    label(ax, 1.4, 1.15, "P", fontsize=9)
    arrow(ax, 1.25, 0.72, 1.55, 0.72, color="0.25", style="<|-|>", mutation_scale=6)
    label(ax, 1.4, 0.82, "w", fontsize=9, va="bottom")
    arrow(ax, 2.75, -1.0, 2.75, 0.6, color="0.25", style="<|-|>")
    label(ax, 2.9, -0.2, "H", fontsize=9, ha="left")
    for z0 in (0.4, 1.4, 2.4):
        arrow(ax, z0, -2.3, z0, -1.7, color=ILLUMINATION, lw=1.2)
    label(ax, 1.4, -2.55, "plane wave from the substrate", fontsize=8)
    label(ax, 1.4, 1.65, "unit cell: a short\nwaveguide, phase set by w", fontsize=8)
    # --- lens
    z0 = 8.6
    n_p = 41
    xs = np.linspace(-4.0, 4.0, n_p)
    f = 5.0
    lam = 0.6
    ph = np.mod(-2*np.pi/lam*(np.sqrt(xs**2 + f**2) - f), 2*np.pi)
    ax.add_patch(mp.Rectangle((z0 + xs[0] - 0.15, -1.6), xs[-1] - xs[0] + 0.3, 0.6, facecolor=sub, edgecolor="0.5",
                              lw=0.8))
    for xp, p in zip(xs, ph):
        wd = 0.04 + 0.14*p/(2*np.pi)
        ax.add_patch(mp.Rectangle((z0 + xp - wd/2, -1.0), wd, 0.55, facecolor=pillar, edgecolor="0.35", lw=0.4))
    for xp in np.linspace(-3.6, 3.6, 7):
        arrow(ax, z0 + xp, -2.3, z0 + xp, -1.7, color=ILLUMINATION, lw=1.2)
    focus = (z0, 2.6)
    for xp in np.linspace(-3.6, 3.6, 7):
        ax.plot([z0 + xp, focus[0]], [-0.45, focus[1]], color=IMAGING, lw=0.9)
    ax.plot(*focus, "o", color=IMAGING, ms=4)
    label(ax, focus[0] + 0.25, focus[1], "focus", fontsize=8, ha="left")
    arrow(ax, z0 + 4.4, -0.45, z0 + 4.4, 2.6, color="0.25", style="<|-|>")
    label(ax, z0 + 4.55, 1.1, "f", fontsize=9, ha="left")
    label(ax, z0, -2.55, "metalens: pillar widths follow the wrapped lens phase", fontsize=8)
    _finish(ax, (-0.5, z0 + 5.0), (-2.8, 3.0), title)


def fluorescence_basics(ax, title=None):
    """Sketch of fluorescence and the epi-fluorescence microscope (notebook
    311, fluorescence microscopy), not to scale.

    Left: a Jablonski diagram. Absorption lifts the molecule from the
    ground state S0 to a vibrational level of S1, it relaxes within
    picoseconds to the bottom of S1 and emits after nanoseconds, at a
    longer wavelength (Stokes shift). Rarely it crosses to the triplet T1,
    from where it can react and bleach. Right: the filter cube. The
    excitation filter selects the blue band of the source, the dichroic
    mirror reflects it into the objective and transmits the green
    emission, and the emission filter blocks the remaining excitation
    light before the camera.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    blue, green = "#2a7ab9", "#5aa469"
    # --- Jablonski diagram
    for y0, name in ((0.0, "S₀"), (3.0, "S₁")):
        ax.plot([0.0, 2.6], [y0, y0], color="0.2", lw=1.6)
        for k in range(1, 4):
            ax.plot([0.0, 2.6], [y0 + 0.28*k, y0 + 0.28*k], color="0.6", lw=0.7)
        label(ax, -0.3, y0 + 0.3, name, fontsize=10, ha="right")
    ax.plot([3.4, 4.6], [2.2, 2.2], color="0.2", lw=1.6)
    label(ax, 4.85, 2.2, "T₁", fontsize=10, ha="left")
    arrow(ax, 0.5, 0.0, 0.5, 3.84, color=blue, lw=2.0)
    label(ax, 0.42, 1.6, "absorption\n~fs", fontsize=7, ha="right", color=blue)
    zz = np.linspace(3.84, 3.0, 40)
    ax.plot(0.85 + 0.06*np.sin(np.linspace(0, 10*np.pi, 40)), zz, color="0.4", lw=0.9)
    label(ax, 1.0, 3.6, "relaxation, ps", fontsize=7, ha="left")
    arrow(ax, 1.6, 3.0, 1.6, 0.56, color=green, lw=2.0)
    label(ax, 1.7, 1.3, "fluorescence\n~ns", fontsize=7, ha="left", color=green)
    arrow(ax, 2.3, 3.0, 3.6, 2.25, color="0.4", lw=0.9, style="-|>")
    label(ax, 3.3, 2.85, "intersystem\ncrossing", fontsize=7, ha="left")
    arrow(ax, 4.0, 2.2, 4.0, 1.2, color="#8e5ba8", lw=1.0)
    label(ax, 4.1, 1.0, "reactions:\nbleaching", fontsize=7, ha="left", color="#8e5ba8")
    label(ax, 2.0, -0.6, "Jablonski diagram", fontsize=9)
    # --- epi-fluorescence filter cube
    z0 = 7.0
    _box(ax, z0 - 1.6, 1.6, 1.0, 0.6, "LED or\nlamp", fontsize=7)
    ax.plot([z0 - 1.1, z0 + 1.0], [1.6, 1.6], color=blue, lw=2.0)
    ax.add_patch(mp.Rectangle((z0 - 0.35, 1.3), 0.12, 0.6, facecolor="#b7d3ea", edgecolor="0.4", lw=0.7, zorder=4))
    label(ax, z0 - 0.3, 2.05, "excitation\nfilter", fontsize=7, va="bottom")
    ax.plot([z0 + 1.0, z0 + 1.0], [1.6, 0.25], color=blue, lw=2.0)
    beam_splitter(ax, z0 + 1.0, 1.6, 0.7, orientation="\\", color="#cfe3c8")
    label(ax, z0 + 1.55, 1.25, "dichroic", fontsize=7, ha="left")
    ax.add_patch(mp.FancyBboxPatch((z0 + 0.65, -0.25), 0.7, 0.5, boxstyle="round,pad=0.03", facecolor="0.85",
                                   edgecolor="0.4", lw=0.8, zorder=4))
    label(ax, z0 + 1.55, 0.0, "objective", fontsize=7, ha="left")
    ax.add_patch(mp.Rectangle((z0 + 0.3, -0.75), 1.4, 0.12, facecolor="#eef3f6", edgecolor="0.5", lw=0.6))
    ax.plot([z0 + 1.0], [-0.55], "o", color=green, ms=5, zorder=5)
    label(ax, z0 + 1.85, -0.7, "sample", fontsize=7, ha="left")
    ax.plot([z0 + 1.08, z0 + 1.08], [0.25, 3.3], color=green, lw=2.0)
    ax.add_patch(mp.Rectangle((z0 + 0.78, 2.55), 0.6, 0.12, facecolor="#cfe3c8", edgecolor="0.4", lw=0.7, zorder=4))
    label(ax, z0 + 1.55, 2.6, "emission filter", fontsize=7, ha="left")
    _box(ax, z0 + 1.05, 3.55, 1.0, 0.45, "camera", fontsize=7)
    label(ax, z0 + 0.5, -1.25, "epi-fluorescence filter cube", fontsize=9)
    _finish(ax, (-1.0, z0 + 3.2), (-1.5, 4.2), title)


def frequency_comb_f2f(ax, title=None):
    """Sketch of an optical frequency comb and f-2f self-referencing
    (notebook 704, frequency combs), not to scale.

    The modes of a mode-locked laser lie at f_n = n f_rep + f_ceo: equally
    spaced by the repetition rate, but offset from the multiples of f_rep
    by f_ceo. If the spectrum spans an octave, mode n frequency doubled,
    2 n f_rep + 2 f_ceo, lies f_ceo above mode 2n, and the two beat at
    f_ceo on a photodiode.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    blue, red, green = "#2a7ab9", "#d6604d", "#5aa469"
    f_rep, f_ceo = 1.0, 0.4
    ax.axhline(0, color="0.2", lw=1.0)
    arrow(ax, 0, 0, 13.0, 0, color="0.2", lw=1.0)
    label(ax, 13.1, -0.25, "f", fontsize=10, ha="left")
    # extrapolated grid near zero
    for m in range(0, 4):
        ax.plot([m*f_rep + f_ceo]*2, [0, 0.35], color="0.6", lw=1.0, ls=":")
    label(ax, 0.0, -0.3, "0", fontsize=9)
    arrow(ax, 0.0, 0.5, f_ceo, 0.5, color="0.2", style="<|-|>", mutation_scale=7)
    label(ax, f_ceo/2, 0.75, "f_ceo", fontsize=9)
    # the comb: two clusters joined by a broad envelope (an octave)
    ns = np.arange(4, 13)
    f = ns*f_rep + f_ceo
    env = 0.4 + 1.6*np.exp(-((f - 6.0)/1.6)**2) + 1.3*np.exp(-((f - 10.5)/1.6)**2)
    for fi, a in zip(f, env):
        ax.plot([fi, fi], [0, a], color=red, lw=1.6)
    ff = np.linspace(3.6, 12.9, 300)
    ax.plot(ff, 0.4 + 1.6*np.exp(-((ff - 6.0)/1.6)**2) + 1.3*np.exp(-((ff - 10.5)/1.6)**2), color="0.5", lw=0.8,
            ls="--")
    arrow(ax, f[2], 2.25, f[3], 2.25, color="0.2", style="<|-|>", mutation_scale=7)
    label(ax, (f[2] + f[3])/2, 2.5, "f_rep", fontsize=9)
    # doubled mode
    n = 5
    f_n, f_2n = n*f_rep + f_ceo, 2*n*f_rep + f_ceo
    f_dbl = 2*f_n
    ax.plot([f_dbl, f_dbl], [0, 1.25], color=blue, lw=2.0)
    ax.annotate("", xy=(f_dbl, 1.3), xytext=(f_n, env[n - 4] + 0.05),
                arrowprops=dict(arrowstyle="-|>", color=blue, lw=1.0, connectionstyle="arc3,rad=-0.35"))
    label(ax, (f_n + f_dbl)/2, 3.05, "×2 (SHG)", fontsize=9, color=blue)
    label(ax, f_n, -0.35, "n", fontsize=9)
    label(ax, f_2n, -0.35, "2n", fontsize=9)
    arrow(ax, f_2n, 0.9, f_dbl, 0.9, color=green, style="<|-|>", mutation_scale=7)
    label(ax, f_dbl + 0.1, 0.9, "beat at f_ceo", fontsize=9, color=green, ha="left")
    label(ax, (f_n + f_2n)/2, -0.85, "one octave: f_n to f_2n", fontsize=9)
    arrow(ax, f_n, -0.6, f_2n, -0.6, color="0.3", style="<|-|>", mutation_scale=7)
    label(ax, 6.5, 3.6, "f_n = n f_rep + f_ceo", fontsize=11)
    _finish(ax, (-0.5, 13.8), (-1.1, 3.9), title)
