"""Sketches of source models in field tracing, laser resonators and the rest. See pyoptics.sketch."""

import numpy as np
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
    draw_ray,
    label,
    lens,
    plane,
    point_source,
    stop,
)


# ---------------------------------------------------------------------------
# notebook 461 (source models in field tracing) and
# notebook 701 (laser resonator modes)
# ---------------------------------------------------------------------------

_MODE_COLORS = ("#2a7ab9", "#5aa469", "#d6604d")


def _hg(n, xi):
    """Hermite-Gaussian function of order n (unnormalized, peak about 1)."""

    h = [np.ones_like(xi), 2*xi]
    for k in range(1, n):
        h.append(2*xi*h[k] - 2*k*h[k - 1])
    u = h[n]*np.exp(-xi**2/2)
    return u/np.abs(u).max()


def _profile(ax, z, y, s, values, width, height, color, lw=1.2, ls="-", baseline=True,
             zorder=5):
    """A transverse profile drawn sideways: z + width*values(s), y + height*s."""

    if baseline:
        ax.plot([z, z], [y - height, y + height], color="0.75", lw=0.6, zorder=zorder - 1)
    ax.plot(z + width*values, y + height*s, color=color, lw=lw, ls=ls, zorder=zorder)


def _flow_box(ax, z, y, w, h, text, color="0.94", fontsize=8):
    ax.add_patch(_patches().FancyBboxPatch((z - w/2, y - h/2), w, h, boxstyle="round,pad=0.04",
                                           facecolor=color, edgecolor="0.35", lw=0.9, zorder=3))
    label(ax, z, y, text, fontsize=fontsize)


def mode_decomposition(ax, kind="incoherent", title=None):
    """Sketch of a source decomposed into modes that a field tracing chain
    traces one by one (notebook 461, source models in field tracing).

    - "incoherent": the coherent modes of a partially coherent beam
      (Hermite-Gaussians with the weights w_j); each is traced through the
      chain, and the detector adds the irradiances w_j abs(E_j)^2.
    - "pulse": the spectral components of a pulse at the frequencies
      omega_j; the detector adds the fields with their complex amplitudes
      a_j, and the sum is a short pulse.

    Parameters
    ----------
    ax : matplotlib Axes
    kind : str, optional
        "incoherent" or "pulse".
    title : str, optional
    """

    if kind not in ("incoherent", "pulse"):
        raise ValueError("kind must be 'incoherent' or 'pulse'.")
    rows = [1.5, 0.0, -1.5]
    s = np.linspace(-1, 1, 201)
    z_in, z_chain, z_out, z_sum = 0.0, 2.1, 3.7, 5.9
    weights = [0.6, 0.27, 0.13]
    for j, (y, col) in enumerate(zip(rows, _MODE_COLORS)):
        if kind == "incoherent":
            _profile(ax, z_in, y, s, _hg(j, 2.6*s), 0.45, 0.6, col)
            label(ax, z_in - 0.5, y, f"$E_{j}$", fontsize=9, ha="right", color=col)
            label(ax, z_in + 0.55, y + 0.62, f"$w_{j}$ = {weights[j]:.2f}", fontsize=8,
                  ha="left", color=col)
            _profile(ax, z_out, y, s, _hg(j, 3.0*s)**2, 0.55, 0.6, col)
            label(ax, z_out + 0.6, y + 0.62, f"$|E_{j}'|^2$", fontsize=8, ha="left", color=col)
        else:
            # one spectral component: a harmonic field and its oscillation in time
            _profile(ax, z_in, y, s, np.exp(-(2.2*s)**2), 0.45, 0.6, col)
            label(ax, z_in - 0.5, y, f"$\\omega_{j}$", fontsize=9, ha="right", color=col)
            t = np.linspace(-1, 1, 300)
            w_j = 7.0 + 2.2*(j - 1)
            ax.plot(z_out + 0.55*t + 0.55, y + 0.3*np.cos(w_j*np.pi*t), color=col, lw=1.0,
                    zorder=5)
            label(ax, z_out + 0.55, y + 0.62, f"$a_{j} E_{j}' e^{{-i\\omega_{j} t}}$",
                  fontsize=8, color=col)
        arrow(ax, z_in + 0.65, y, z_chain - 0.65, y, color="0.35")
        _flow_box(ax, z_chain, y, 1.1, 0.7, "chain\n(one λ)" if kind == "pulse" else "chain")
        arrow(ax, z_chain + 0.65, y, z_out - 0.15, y, color="0.35")
        arrow(ax, z_out + 1.2, y, z_sum - 0.35, 0.0 + 0.25*np.sign(y), color="0.35")
    ax.add_patch(_patches().Circle((z_sum, 0.0), 0.28, facecolor="white", edgecolor="0.2", lw=1.2,
                                   zorder=4))
    label(ax, z_sum, 0.0, "+", fontsize=14, zorder=6)
    z_res = z_sum + 0.6
    if kind == "incoherent":
        total = sum(w*_hg(j, 3.0*s)**2 for j, w in enumerate(weights))
        _profile(ax, z_res, 0.0, s, total/total.max(), 0.6, 0.9, "k", lw=1.8)
        label(ax, z_res + 0.35, -1.15, "$I = \\sum_j w_j |E_j'|^2$", fontsize=9, va="top")
        label(ax, z_in + 0.2, -2.35, "mutually incoherent modes: irradiances add",
              fontsize=9, ha="left", va="top")
    else:
        t = np.linspace(-1, 1, 400)
        env = np.exp(-(3.2*t)**2)
        ax.plot(z_res + 0.7 + 0.8*t, 0.9*env*np.cos(7*np.pi*t), color="k", lw=1.2, zorder=5)
        ax.plot(z_res + 0.7 + 0.8*t, 0.9*env, color="k", lw=0.8, ls="--", zorder=5)
        label(ax, z_res + 0.7, -1.15, "$E(t) = \\sum_j a_j E_j' e^{-i\\omega_j t}$", fontsize=9,
              va="top")
        label(ax, z_in + 0.2, -2.35, "mutually coherent frequencies: fields add",
              fontsize=9, ha="left", va="top")
    label(ax, z_in + 0.2, 2.45, "source = modes", fontsize=9, va="bottom")
    label(ax, z_chain, 2.45, "each traced\non its own", fontsize=9, va="bottom")
    label(ax, z_sum + 0.6, 2.45, "detector", fontsize=9, va="bottom")
    _finish(ax, (-1.1, z_res + 1.7), (-2.75, 3.2), title)


def multimode_fibre(ax, M2=2.0, title=None):
    """Sketch of a multimode laser beam focused into a single-mode fibre
    (notebook 461, source models in field tracing).

    The beam (shaded) has the second-moment radius W and the divergence of
    M^2 times a Gaussian beam's; its fundamental mode, the embedded Gaussian
    (dashed), is narrower by sqrt(M^2) everywhere. A fibre matched to the
    focus of the embedded Gaussian takes the power of that mode and nothing
    else: the higher order modes are orthogonal to the fibre mode. The bars
    show the thermal mode powers p_n, proportional to kappa^n.

    Parameters
    ----------
    ax : matplotlib Axes
    M2 : number, optional
        Beam quality factor drawn.
    title : str, optional
    """

    P = _patches()
    m = np.sqrt(M2)
    W, f, z_l = 0.62, 2.6, 1.6
    z_f = z_l + f
    w0 = 0.09*m                                   # waist of the real beam
    z = np.linspace(z_l, z_f + 0.9, 200)
    w = np.sqrt(w0**2 + (W*(z - z_f)/f)**2)
    we = w/m
    # the beam before the lens and behind it
    band(ax, [0.0, z_l], [W, W], [0.0, z_l], [-W, -W], color=LASER, alpha=0.22, edges=False)
    band(ax, z, w, z, -w, color=LASER, alpha=0.22, edges=False)
    ax.plot([0.0, z_l], [W, W], color=LASER, lw=0.9)
    ax.plot([0.0, z_l], [-W, -W], color=LASER, lw=0.9)
    ax.plot(z, w, color=LASER, lw=0.9)
    ax.plot(z, -w, color=LASER, lw=0.9)
    for sgn in (1, -1):
        ax.plot([0.0, z_l], [sgn*W/m, sgn*W/m], color=REFERENCE, lw=1.1, ls="--", zorder=4)
        ax.plot(z, sgn*we, color=REFERENCE, lw=1.1, ls="--", zorder=4)
    lens(ax, z_l, 0.95, text="lens f", text_y=-1.05)
    # the fibre: cladding and core, the core matched to the embedded Gaussian
    ax.add_patch(P.Rectangle((z_f, -0.38), 1.6, 0.76, facecolor=CLADDING, edgecolor=FIBRE_EDGE,
                             lw=0.8, zorder=2))
    ax.add_patch(P.Rectangle((z_f, -w0/m), 1.6, 2*w0/m, facecolor="#f6d7b0", edgecolor="none",
                             zorder=2.5))
    s = np.linspace(-1, 1, 101)
    _profile(ax, z_f + 1.95, 0.0, s, np.exp(-2*(0.45*s/(w0/m))**2), 0.4, 0.45, REFERENCE,
             baseline=False)
    label(ax, z_f + 0.8, -0.5, "single-mode fibre", fontsize=8, va="top")
    label(ax, z_f + 2.15, 0.55, "fibre mode", fontsize=8, va="bottom", color=REFERENCE)
    label(ax, 0.8, W + 0.1, f"beam, radius W, $M^2$ = {M2:g}", fontsize=8, va="bottom",
          color=LASER)
    label(ax, 0.6, -W - 0.1, "embedded Gaussian (dashed),\nradius $W/\\sqrt{M^2}$", fontsize=8,
          va="top", color=REFERENCE)
    # thermal mode powers
    kappa = (M2 - 1)/(M2 + 1)
    p = (1 - kappa)*kappa**np.arange(6)
    z_b, y_b = 0.0, 1.35
    for n, pn in enumerate(p):
        ax.add_patch(P.Rectangle((z_b + 0.28*n, y_b), 0.2, 1.1*pn,
                                 facecolor=REFERENCE if n == 0 else "0.7", edgecolor="none",
                                 zorder=3))
        label(ax, z_b + 0.28*n + 0.1, y_b - 0.05, str(n), fontsize=7, va="top")
    label(ax, z_b + 1.85, y_b + 0.55, "mode powers\n$p_n \\propto \\kappa^n$", fontsize=8,
          ha="left")
    label(ax, z_f + 0.8, 1.2,
          "coupled: only $p_0 = (1-\\kappa)^2$\n" + f"= {(1 - kappa)**2:.2f} for both axes",
          fontsize=8, color=REFERENCE)
    _finish(ax, (-0.2, z_f + 2.6), (-1.45, 2.75), title)


def led_behind_collimator(ax, title=None):
    """Sketch of an LED die in the front focal plane of a collimator, and a
    screen far behind it (notebook 461, source models in field tracing).

    Every emitter of the die becomes a plane wave tilted by its height over
    the focal length, cut by the lens aperture. The emitters are mutually
    incoherent, so the screen shows the sum of the shifted copies of the
    aperture (black): the aperture convolved with the image of the die,
    without the diffraction ripples of a single emitter. Directly behind
    the lens the coherence width is about lambda f/D for a die of width D
    (van Cittert-Zernike with the distance replaced by f).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f, r, z_s = 1.6, 0.55, 5.4
    ys = [0.2, 0.0, -0.2]
    colours = [STAR, IMAGING, STAR2]
    ax.add_patch(_patches().Rectangle((-0.06, -0.24), 0.12, 0.48, facecolor="#fbe7b0",
                                      edgecolor=ILLUMINATION, lw=1, zorder=3))
    for y0, col in zip(ys, colours):
        point_source(ax, 0.0, y0, color=col, size=40)
        u = -y0/f                                       # tilt behind the lens
        top, bot = r + u*(z_s - f), -r + u*(z_s - f)
        band(ax, [f, z_s], [r, top], [f, z_s], [-r, bot], color=col, alpha=0.12, edges=False)
        for h in (r, -r):
            ax.plot([0.0, f, z_s], [y0, h, h + u*(z_s - f)], color=col, lw=0.8, alpha=0.9,
                    zorder=2)
    lens(ax, f, 0.75, text="collimator f,\naperture", text_y=-0.95)
    stop(ax, f + 0.1, 0.75, openings=((0.0, r),), width=0.05)
    ax.plot([z_s, z_s], [-1.1, 1.1], color="0.35", lw=2.5, zorder=4)
    label(ax, z_s, -1.2, "screen", va="top")
    # irradiance: the sum of the shifted aperture copies (a trapezoid)
    y = np.linspace(-1.1, 1.1, 400)
    shifts = np.linspace(-0.2, 0.2, 31)/f*(z_s - f)
    total = np.mean([(np.abs(y + d) < r).astype(float) for d in shifts], axis=0)
    for y0, col in zip(ys, colours):
        d = y0/f*(z_s - f)
        ax.plot(z_s + 0.12 + 0.3*(np.abs(y + d) < r), y, color=col, lw=0.8, zorder=5)
    ax.plot(z_s + 0.12 + 0.6*total, y, color="k", lw=1.6, zorder=6)
    label(ax, z_s + 0.5, 1.2, "one emitter (colour)\nall of them (black)", fontsize=8,
          va="bottom")
    label(ax, 0.0, -0.35, "LED die,\nwidth D", fontsize=8, va="top")
    arrow(ax, 0.0, -0.95, f - 0.1, -0.95, style="<|-|>", color="0.4", text="f",
          text_pos=(f/2, -1.03), va="top")
    label(ax, (f + z_s)/2 + 0.3, 1.15, "each emitter: a plane wave tilted by y/f", fontsize=8,
          va="bottom")
    label(ax, f, 0.85, "coherence width\n≈ λf/D", fontsize=8, va="bottom", color=STRAY)
    _finish(ax, (-0.5, z_s + 1.2), (-1.55, 1.75), title)


def young_broadband(ax, title=None):
    """Sketch of Young's double slit in broadband light
    (notebook 461, source models in field tracing). Every wavelength makes fringes with a
    period lambda L/d; they agree at the centre of the screen and drift
    apart where the path difference d y/L approaches the coherence length
    lambda^2/Delta lambda, and the sum (black) loses its visibility.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    d, L = 0.5, 4.0
    for z0 in (-1.2, -0.8, -0.4):
        ax.plot([z0, z0], [-0.9, 0.9], color="0.4", lw=1.1)
    label(ax, -0.8, -1.0, "broadband\nplane wave", fontsize=8, va="top")
    stop(ax, 0.0, 1.0, openings=((d/2 - 0.03, d/2 + 0.03),), width=0.05)
    label(ax, 0.0, 1.1, "slits, d apart", fontsize=8, va="bottom")
    ax.plot([L, L], [-1.3, 1.3], color="0.35", lw=2.5, zorder=4)
    label(ax, L, -1.4, "screen", va="top", fontsize=8)
    y_p = 1.0
    for ys in (d/2, -d/2):
        ax.plot([0.0, L], [ys, y_p], color="0.3", lw=0.8)
        ax.plot([0.0, L], [ys, 0.0], color="0.6", lw=0.6, ls=":")
    ax.plot([L], [y_p], "o", color="k", ms=4, zorder=6)
    label(ax, L - 0.1, y_p + 0.1, "OPD = d y/L", fontsize=8, ha="right", va="bottom")
    y = np.linspace(-1.3, 1.3, 600)
    lams = [0.8, 1.0, 1.25]
    cols = [_SPECTRUM["blue"], _SPECTRUM["green"], _SPECTRUM["red"]]
    period0 = 0.3
    for lam, col in zip(lams, cols):
        _fringe_curve(ax, L + 0.12, y, 0.0, period0*lam, 0.18, color=col, lw=0.7)
    lam = np.linspace(0.7, 1.4, 25)
    total = np.mean([1 + np.cos(2*np.pi*y/(period0*la)) for la in lam], axis=0)
    ax.plot(L + 0.6 + 0.2*total, y, color="k", lw=1.5, zorder=6)
    label(ax, L + 0.45, 1.45, "each λ, and the sum", fontsize=8, va="bottom")
    label(ax, L + 1.3, 0.0, "fringes\nagree", fontsize=8, ha="left")
    label(ax, L + 1.3, 1.0, "OPD ≈ λ²/Δλ:\nwashed out", fontsize=8, ha="left", color=STRAY)
    _finish(ax, (-1.5, L + 2.4), (-1.75, 1.8), title)


def _transit_profile(t, s):
    """Field amplitude after a few transits of a Fox-Li iteration: from a
    uniform start with edge ripples (t = 0) towards the smooth mode (t = 1)."""

    flat = np.ones_like(s) + 0.3*(1 - t)*np.cos(14*(1 - np.abs(s)))*np.abs(s)**6
    mode = np.cos(0.47*np.pi*s)
    return np.where(np.abs(s) <= 1, (1 - t)*flat + t*mode, 0.0)


def fox_li_unfolded(ax, transits=5, title=None):
    """Sketch of the Fox-Li iteration (notebook 701, laser resonator modes).

    Top: two plane mirrors of half width a, a distance L apart. Bottom: the
    same resonator unfolded into a row of apertures; a uniform field enters,
    each transit diffracts it and the next aperture cuts off the light that
    spills past the edge (the diffraction loss). After many transits the
    field no longer changes its shape: it is the lowest-loss mode, an
    eigenfunction of the round trip.

    Parameters
    ----------
    ax : matplotlib Axes
    transits : int, optional
        Number of transits drawn.
    title : str, optional
    """

    a, L = 0.6, 1.3
    y_top = 2.0
    # the resonator
    for z_m in (0.0, L):
        ax.plot([z_m, z_m], [y_top - a, y_top + a], color="0.25", lw=3.0, zorder=4)
    band(ax, [0.0, L], [y_top + a, y_top + a], [0.0, L], [y_top - a, y_top - a], color=LASER,
         alpha=0.15, edges=False)
    arrow(ax, -0.25, y_top - a, -0.25, y_top + a, style="<|-|>", color="0.4")
    label(ax, -0.32, y_top, "2a", fontsize=8, ha="right")
    arrow(ax, 0.0, y_top + a + 0.15, L, y_top + a + 0.15, style="<|-|>", color="0.4", text="L",
          text_pos=(L/2, y_top + a + 0.28), va="bottom")
    label(ax, L + 0.4, y_top + 0.2, "plane mirrors, Fresnel number $N = a^2/(\\lambda L)$",
          fontsize=9, ha="left")
    label(ax, L + 0.4, y_top - 0.25, "unfolded: one aperture per transit", fontsize=9,
          ha="left")
    # the unfolded row of apertures
    s = np.linspace(-1.0, 1.0, 301)
    ts = np.r_[0.0, 1 - 0.55**np.arange(1, transits)]
    for k in range(transits + 1):
        stop(ax, k*L, 1.0, openings=((0.0, a),), width=0.05)
    for k, t in enumerate(ts):
        z0 = k*L + 0.12
        prof = _transit_profile(t, s)
        ax.plot([z0, z0], [-a, a], color="0.75", lw=0.6)
        ax.plot(z0 + 0.45*prof, a*s, color=LASER, lw=1.2, zorder=5)
        if k > 0:
            for sgn in (1, -1):
                arrow(ax, k*L - 0.35, sgn*(a - 0.05), k*L - 0.05, sgn*(a + 0.28), color=STRAY,
                      lw=0.8)
    label(ax, 0.12, -1.15, "uniform\nstart", fontsize=8, va="top")
    label(ax, transits*L - L + 0.3, -1.15, "lowest-loss\nmode", fontsize=8, va="top")
    label(ax, 1.5*L, 1.1, "light spilling past the edge: diffraction loss", fontsize=8,
          color=STRAY, va="bottom")
    label(ax, transits*L + 0.25, 0.0, "$K E = \\gamma E$", fontsize=10, ha="left")
    _finish(ax, (-0.6, transits*L + 1.2), (-1.55, y_top + a + 0.55), title)


def aperture_selection(ax, ratio=1.4, title=None):
    """Sketch of mode selection with an aperture in a half-symmetric
    resonator (notebook 701, laser resonator modes): a plane mirror with an
    aperture of radius a = ratio*w in front of it, a concave mirror, the
    TEM00 mode (radius w on the plane mirror) and the wider TEM01 mode. The
    profiles on the left show how much of each mode the aperture cuts off
    (red).

    Parameters
    ----------
    ax : matplotlib Axes
    ratio : number, optional
        Aperture radius in units of the TEM00 radius on the plane mirror.
    title : str, optional
    """

    L, R2, wl = 3.0, 6.0, 0.06
    z_R = np.sqrt(L*(R2 - L))                     # waist on the plane mirror
    w0 = np.sqrt(wl*z_R/np.pi)
    z = np.linspace(0.0, L, 101)
    w = w0*np.sqrt(1 + (z/z_R)**2)
    band(ax, z, np.sqrt(3)*w, z, -np.sqrt(3)*w, color=REFERENCE, alpha=0.12, edges=False)
    band(ax, z, w, z, -w, color=LASER, alpha=0.3, edges=False)
    ax.plot([0.0, 0.0], [-1.0, 1.0], color="0.25", lw=3.0, zorder=4)
    _mirror_arc(ax, L, -R2, -1.0, 1.0)
    a = ratio*w0
    stop(ax, 0.15, 1.0, openings=((0.0, a),), width=0.06)
    # profiles at the aperture, drawn to the left of the plane mirror
    y = np.linspace(-1.0, 1.0, 401)
    for k, (prof, col, name) in enumerate([
            (np.exp(-2*y**2/w0**2), LASER, "TEM$_{00}$"),
            ((2*y**2/w0**2)*np.exp(1 - 2*y**2/w0**2), REFERENCE, "TEM$_{01}$")]):
        zb = -0.45 - 0.95*k
        ax.plot([zb, zb], [-1.0, 1.0], color="0.75", lw=0.6)
        ax.plot(zb - 0.6*prof, y, color=col, lw=1.2, zorder=5)
        out = np.abs(y) > a
        for sgn in (1, -1):
            sel = out & (sgn*y > 0)
            ax.fill_betweenx(y[sel], zb, zb - 0.6*prof[sel], color=STRAY, alpha=0.5, lw=0,
                             zorder=4)
        label(ax, zb - 0.3, 1.1, name, fontsize=8, color=col, va="bottom")
    for sgn in (1, -1):
        ax.plot([-2.15, 0.15], [sgn*a, sgn*a], color="0.4", lw=0.6, ls=":")
    label(ax, 0.15, -1.15, f"aperture\na ≈ {ratio:g} w", fontsize=8, va="top")
    label(ax, L, -1.15, "concave\nmirror R", fontsize=8, va="top")
    label(ax, L/2, 0.9, "TEM$_{01}$ is wider:\nthe aperture costs it more", fontsize=8,
          color=REFERENCE, va="bottom")
    label(ax, -1.0, -1.15, "clipped (red)", fontsize=8, color=STRAY, va="top")
    _finish(ax, (-2.3, L + 0.4), (-1.55, 1.55), title)


def _lens_guide_mode(f, d, wl):
    """Radius w(z) of the Gaussian mode between two plane mirrors a
    distance 2d apart with a thin lens f in the middle, sampled over the
    resonator, or None if unstable."""

    def P(L):
        return np.array([[1.0, L], [0.0, 1.0]])

    T = np.array([[1.0, 0.0], [-1/f, 1.0]])
    M = P(d) @ T @ P(d) @ P(d) @ T @ P(d)          # from mirror 1 round trip
    A, B, C, D = M.ravel()
    if abs((A + D)/2) >= 1:
        return None
    # self-consistent q at mirror 1: 1/q = (D - A)/(2B) - i sqrt(1 - m^2)/|B|
    m = (A + D)/2
    inv_q = (D - A)/(2*B) - 1j*np.sqrt(1 - m**2)/abs(B)
    q = 1/inv_q
    z = np.linspace(0.0, 2*d, 201)
    w = np.empty_like(z)
    for i, zi in enumerate(z):
        Mz = P(zi) if zi <= d else P(zi - d) @ T @ P(d)
        qz = (Mz[0, 0]*q + Mz[0, 1])/(Mz[1, 0]*q + Mz[1, 1])
        w[i] = np.sqrt(-wl/(np.pi*np.imag(1/qz)))
    return z, w


def thermal_lens_resonator(ax, f=30.0, title=None):
    """Sketch of a resonator with two plane mirrors and a pumped laser rod
    in the middle whose thermal lens (focal length f) makes it stable
    (notebook 701, laser resonator modes). The shaded mode follows from
    the ABCD round trip: a weak lens (long f) gives a large mode that the
    rod aperture and the mirrors clip; near the far edge of stability
    (f -> L/4) the mode is focused onto the mirrors and spreads out at the
    rod.

    Parameters
    ----------
    ax : matplotlib Axes
    f : number, optional
        Focal length of the thermal lens; the resonator length is 4 (stable
        for f > 1).
    title : str, optional
    """

    P = _patches()
    L, h_rod, l_rod = 4.0, 0.42, 0.9
    res = _lens_guide_mode(f, L/2, 0.07)
    if res is None:
        raise ValueError("the resonator is unstable for f <= L/4 = 1.")
    z, w = res
    band(ax, z, w, z, -w, color=LASER, alpha=0.3, edges=True)
    for z_m in (0.0, L):
        ax.plot([z_m, z_m], [-0.75, 0.75], color="0.25", lw=3.0, zorder=4)
    ax.add_patch(P.Rectangle((L/2 - l_rod/2, -h_rod), l_rod, 2*h_rod, facecolor=GLASS,
                             edgecolor=EDGE, lw=1, alpha=0.8, zorder=2))
    for sgn in (1, -1):
        for zp in np.linspace(L/2 - 0.3, L/2 + 0.3, 3):
            arrow(ax, zp, sgn*0.95, zp, sgn*(h_rod + 0.04), color=ILLUMINATION, lw=1.0)
    # where the mode is wider than the rod, the rod clips it
    inside = np.abs(z - L/2) <= l_rod/2
    if np.any(w[inside] > 0.9*h_rod):
        for sgn in (1, -1):
            ax.fill_between(z[inside], sgn*0.9*h_rod, sgn*np.maximum(w[inside], 0.9*h_rod),
                            color=STRAY, alpha=0.45, lw=0, zorder=3)
        label(ax, L/2 + l_rod/2 + 0.1, h_rod + 0.1, "clipped\nby the rod", fontsize=8,
              ha="left", va="bottom", color=STRAY)
    # the thermal lens: a parabolic index profile in the rod
    yy = np.linspace(-h_rod, h_rod, 41)
    ax.plot(L/2 + 0.25*(1 - (yy/h_rod)**2) - 0.12, yy, color=STRAY, lw=1.0, zorder=3)
    label(ax, L/2, 1.0, "pump", fontsize=8, va="bottom", color=ILLUMINATION)
    label(ax, L/2, -1.0, f"rod: thermal lens f = {f:g}\n(index highest on the axis)",
          fontsize=8, va="top")
    label(ax, 0.0, -0.85, "plane\nmirror", fontsize=8, va="top")
    label(ax, L, -0.85, "plane\nmirror", fontsize=8, va="top")
    _finish(ax, (-0.4, L + 0.4), (-1.6, 1.35), title)


def unstable_resonator(ax, M=2.0, title=None):
    """Sketch of a positive-branch confocal unstable resonator
    (notebook 701, laser resonator modes). A large concave mirror and a small convex
    mirror share their focal point F (behind the small mirror). A
    collimated ray that hits the small mirror seems to come from F, and the
    large mirror sends it back collimated, M = R1/abs(R2) times further from
    the axis. Rays that pass the edge of the small mirror leave the cavity
    as an annular (for strips: two-strip) output beam; the geometric output
    coupling is 1 - 1/M for strips and 1 - 1/M^2 for round mirrors.

    Parameters
    ----------
    ax : matplotlib Axes
    M : number, optional
        Magnification (larger than 1).
    title : str, optional
    """

    f1 = 4.0
    f2 = f1/M                       # |focal length| of the convex mirror
    L = f1 - f2
    z_F = f1
    a = 0.35                        # half width of the small mirror
    h1 = 1.05*M*a
    _mirror_arc(ax, 0.0, 2*f1, -h1, h1)
    _mirror_arc(ax, L, 2*f2, -a, a)
    z_out = L + 1.6
    # the output beam between a and M a
    for sgn in (1, -1):
        band(ax, [L, z_out], [sgn*M*a, sgn*M*a], [L, z_out], [sgn*a, sgn*a], color=LASER,
             alpha=0.25, edges=False)
    # rays: collimated towards the small mirror, diverging back as from F
    ys = a/M**np.arange(3)[::-1]
    for y in ys:
        for sgn in (1, -1):
            yy = sgn*y
            ax.plot([0.0, L], [yy, yy], color=LASER, lw=1.0, zorder=3)
            ax.plot([L, 0.0], [yy, yy*z_F/(z_F - L)], color=LASER, lw=1.0, zorder=3)
            ax.plot([L, z_F], [yy, 0.0], color=LASER, lw=0.6, ls=":", zorder=2)
    for sgn in (1, -1):
        ax.plot([0.0, z_out], [sgn*M*a, sgn*M*a], color=LASER, lw=1.0, zorder=3)
        arrow(ax, z_out - 0.3, sgn*0.75*(M + 1)/2*a, z_out, sgn*0.75*(M + 1)/2*a, color=LASER)
    ax.plot([z_F], [0.0], "o", color="k", ms=4, zorder=6)
    label(ax, z_F, -0.12, "F", fontsize=9, va="top")
    ax.axhline(0.0, color="0.6", lw=0.6, ls="-.", zorder=0)
    label(ax, 0.0, -h1 - 0.1, "concave $R_1$", fontsize=8, va="top")
    label(ax, L, -a - 0.1, "convex $R_2$", fontsize=8, va="top")
    label(ax, z_out + 0.1, (M + 1)/2*a, "output\nbeam", fontsize=8, ha="left", color=LASER)
    label(ax, L/2, h1 + 0.15, f"each round trip ×M, M = $R_1/|R_2|$ = {M:g}", fontsize=8,
          va="bottom")
    label(ax, (L + z_F)/2 + 0.3, -h1 - 0.1, "output coupling\n1 − 1/M (strips)",
          fontsize=8, va="top", color=STRAY)
    _finish(ax, (-0.4, z_out + 0.9), (-h1 - 0.6, h1 + 0.5), title)




def eyepiece_layout(ax, kind="telescope", title=None):
    """Sketches of an eyepiece in a telescope (notebook 432, eyepieces).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"telescope", "reversed", "pupil"}, optional
        "telescope": a Keplerian telescope, objective, field stop in the
        common focal plane, eyepiece, exit pupil (the image of the
        objective) at the eye relief behind the eyepiece, the real field
        angle and the apparent field angle. "reversed": the same eyepiece
        traced backwards, as it is designed: the eye pupil is the aperture
        stop, parallel beams at the apparent field angles come to a focus
        in the field stop. "pupil": spherical aberration of the exit pupil,
        the chief rays of the outer field cross the axis closer to the
        eyepiece; an eye at the paraxial pupil loses parts of the outer
        field (kidney beans).
    title : str, optional
    """

    f_o, f_e = 6.0, 1.5
    z_e = f_o + f_e
    z_xp = z_e + f_e*(f_o + f_e)/f_o
    lenses = [(0.0, f_o), (z_e, f_e)]
    if kind == "telescope":
        D = 1.2
        lens(ax, 0.0, 1.45, text="objective\n$f_\\mathrm{o}$, diameter $D$", text_y=-1.65)
        lens(ax, z_e, 0.95, text="eyepiece\n$f_\\mathrm{e}$", text_y=-1.65)
        w = 0.085
        stop(ax, f_o, 0.95, openings=((0.0, f_o*w*1.05),), width=0.06)
        label(ax, f_o, -1.15, "field stop", fontsize=8, va="top")
        for y0 in (-D/2, 0.0, D/2):
            draw_ray(ax, lenses, -1.8, y0, 0.0, z_xp + 1.5, color=IMAGING, lw=1.0, arrow=y0 == 0)
            draw_ray(ax, lenses, -1.8, y0 - 1.8*w, w, z_xp + 1.5, color=STRAY, lw=1.0,
                     arrow=y0 == 0)
        ax.plot([-1.6, 0], [0, 0], color="0.5", lw=0.6)
        label(ax, -1.2, 0.75, "real field\nangle $\\omega$", fontsize=8, color=STRAY)
        label(ax, z_xp + 1.25, -0.95, "apparent field\nangle $\\omega'$", fontsize=8, color=STRAY)
        ax.plot([z_xp, z_xp + 1.5], [0, 0], color="0.5", lw=0.6)
        stop(ax, z_xp, 0.6, openings=((0.0, D/2*f_e/f_o*1.05),), width=0.05, color="0.55")
        label(ax, z_xp, 0.72, "exit pupil\n$D' = D f_\\mathrm{e}/f_\\mathrm{o}$", fontsize=8,
              va="bottom")
        arrow(ax, z_e, -1.0, z_xp, -1.0, style="<|-|>", text="eye relief", text_pos=(
            0.5*(z_e + z_xp), -1.15), fontsize=8, va="top")
        _finish(ax, (-2.3, z_xp + 2.0), (-2.3, 1.9), title)
    elif kind == "reversed":
        z0 = 0.0
        zl = 1.0
        fz = zl + f_e
        stop(ax, z0, 0.7, openings=((0.0, 0.22),), width=0.05)
        label(ax, z0 - 0.3, -0.85, "eye pupil\n= aperture stop", fontsize=8, va="top")
        lens(ax, zl, 1.0, text="eyepiece", text_y=-1.45)
        stop(ax, fz, 0.9, openings=((0.0, 0.8),), width=0.05)
        label(ax, fz, -1.05, "field stop\n(image plane)", fontsize=8, va="top")
        cols = [IMAGING, "#5aa469", STRAY]
        for ang, c in zip((0.0, 0.25, 0.5), cols):
            for p in (-0.2, 0.0, 0.2):
                draw_ray(ax, [(zl, f_e)], z0 - 0.9, p - 0.9*ang, ang, fz, color=c, lw=0.9,
                         arrow=p == 0.0)
        label(ax, z0 - 0.5, 0.85, "parallel beams at the\napparent field angles", fontsize=8)
        arrow(ax, z0 - 1.2, 1.35, fz + 0.4, 1.35, text="trace direction (reversed)",
              text_pos=(0.5*(z0 - 1.2 + fz + 0.4), 1.5), fontsize=8, va="bottom")
        _finish(ax, (-1.4, fz + 0.6), (-1.6, 1.75), title)
    elif kind == "pupil":
        zl = 0.0
        lens(ax, zl, 1.2, text="eyepiece", text_y=-1.35)
        xs = [2.0, 1.75, 1.35]
        cols = [IMAGING, "#5aa469", STRAY]
        for (h, zc, c) in zip((0.25, 0.6, 0.95), xs, cols):
            for s in (1, -1):
                ax.plot([-1.2, zl], [s*h*0.55 + s*0.0, s*h], color=c, lw=0.9, alpha=0.6)
                ax.plot([zl, zc + 0.9], [s*h, s*h - s*h/zc*(zc + 0.9)], color=c, lw=1.1)
        ax.plot([2.0, 2.0], [-0.55, 0.55], color="0.3", lw=2)
        label(ax, 2.0, 0.65, "eye pupil at the\nparaxial eye relief", fontsize=8, va="bottom")
        label(ax, 1.15, -0.95, "outer chief rays\ncross the axis earlier", fontsize=8, color=STRAY)
        _finish(ax, (-1.3, 3.1), (-1.6, 1.5), title)
    else:
        raise ValueError("kind must be 'telescope', 'reversed' or 'pupil'.")


def binocular_layout(ax, kind="porro", title=None):
    """Sketches of the two kinds of binoculars
    (notebook 433, binoculars and erecting prisms).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"porro", "roof", "kepler"}, optional
        "kepler": objective and eyepiece alone, the image upside down.
        "porro": a Porro prism system between objective and eyepiece; the
        path is folded twice (the two prisms are crossed in reality and
        drawn in one plane here), the objectives sit further apart than
        the eyepieces. "roof": a Schmidt-Pechan roof prism, objective and
        eyepiece on one axis.
    title : str, optional
    """

    mpatches = _patches()
    prism_face, prism_edge = "#cfe3f3", EDGE
    if kind == "kepler":
        f_o, f_e = 5.0, 1.25
        lens(ax, 0, 1.0, text="objective", text_y=-1.25)
        lens(ax, f_o + f_e, 0.6, text="eyepiece", text_y=-1.25)
        lenses = [(0, f_o), (f_o + f_e, f_e)]
        for y0 in (-0.6, 0, 0.6):
            draw_ray(ax, lenses, -1.0, y0 + 0.08, -0.08, 8.2, color=IMAGING, lw=0.9, arrow=y0 == 0)
        ax.annotate("", xy=(f_o, -0.45), xytext=(f_o, 0.0),
                    arrowprops=dict(arrowstyle="-|>", color=STRAY, lw=1.6))
        label(ax, f_o + 0.1, -0.7, "inverted\nimage", fontsize=8, color=STRAY)
        _finish(ax, (-1.2, 8.4), (-1.6, 1.3), title)
    elif kind == "porro":
        lens(ax, 0, 1.0, text="objective", text_y=-1.3)
        tri1 = np.array([[2.0, -0.9], [3.6, 0.7], [2.0, 2.3]])
        tri2 = np.array([[1.4, 1.0], [1.4, 4.2], [-0.2, 2.6]])
        for tri in (tri1, tri2):
            ax.add_patch(mpatches.Polygon(tri, closed=True, facecolor=prism_face,
                                          edgecolor=prism_edge, lw=1, zorder=2))
        path = np.array([[-1.0, 0.0], [2.9, 0.0], [2.9, 1.4], [1.0, 1.4], [1.0, 3.8], [5.6, 3.8]])
        ax.plot(path[:, 0], path[:, 1], color=IMAGING, lw=1.3, zorder=3)
        ax.add_patch(mpatches.Ellipse((4.8, 3.8), 0.22, 1.1, facecolor=GLASS, edgecolor=EDGE,
                                      lw=1, zorder=3))
        label(ax, 4.8, 3.05, "eyepiece", fontsize=9, va="top")
        label(ax, 3.75, 0.0, "Porro\nprism 1", fontsize=8, ha="left")
        label(ax, -0.35, 3.6, "Porro\nprism 2", fontsize=8, ha="right")
        label(ax, 2.2, -2.0, "two TIR reflections in each prism; the prisms are\ncrossed "
              "(drawn in one plane), together they turn the image by 180°", fontsize=8)
        _finish(ax, (-1.6, 6.0), (-2.6, 4.5), title)
    elif kind == "roof":
        from .. import prisms as _prisms
        lens(ax, 0, 1.0, text="objective", text_y=-1.3)
        sp = _prisms.schmidt_pechan(0.7)
        z0 = 1.2
        for pr_ in sp:
            pr_.section = pr_.section + np.array([z0, 0.0])
        _prisms.draw_section(ax, sp, start=(-1.0, 0.0), direction=(1.0, 0.0),
                             ray_color=IMAGING)
        pts, _ = _prisms.section_trace(sp, (-1.0, 0.0), (1.0, 0.0))
        ax.plot([pts[-2][0], 9.2], [0, 0], color=IMAGING, lw=1.4)
        lens(ax, 8.6, 0.55, text="eyepiece", text_y=-1.3)
        label(ax, 3.6, 1.5, "Schmidt–Pechan prism: half-penta prism and\nSchmidt roof prism "
              "(dashed: the roof edge)", fontsize=8)
        _finish(ax, (-1.6, 9.4), (-3.2, 2.1), title)
    else:
        raise ValueError("kind must be 'kepler', 'porro' or 'roof'.")


def imaging_pupil(ax, title=None):
    """Sketch of scalar imaging through a 4f system with a pupil
    (notebooks 301 (imaging and Zernikes) and 302 (PSF, MTF and Strehl)): a point in the
    object plane, the first lens turns its spherical wave into a plane wave
    in the pupil (the common focal plane), the stop of radius f NA cuts the
    plane waves to ``|k_perp| <= k NA``, a wavefront error W tilts and bends the
    wave there, and the second lens focuses it into the amplitude point
    spread function h = F^-1[P] with P = A exp(i Phi), Phi = 2 pi W/lambda.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    f, h = 2.0, 1.0
    lenses = [(f, f), (3*f, f)]
    for z in (f, 3*f):
        lens(ax, z, 1.35*h)
    label(ax, f, -1.55*h, "lens 1", fontsize=9, va="top")
    label(ax, 3*f, -1.55*h, "lens 2", fontsize=9, va="top")
    stop(ax, 2*f, 1.4*h, openings=((0.0, h),))
    # the cone from the axial object point, cut by the pupil
    for u in np.linspace(-h/f, h/f, 7):
        draw_ray(ax, lenses, 0.0, 0.0, u, 4*f, color=IMAGING, lw=0.9, alpha=0.75,
                 arrow=abs(u) > 0.99*h/f)
    plane(ax, 0.0, 1.5*h)
    plane(ax, 4*f, 1.5*h)
    point_source(ax, 0.0, 0.0, color=ILLUMINATION, size=40)
    label(ax, 0.0, -1.75*h, "object plane", fontsize=9, va="top")
    label(ax, 4*f, -1.75*h, "image plane", fontsize=9, va="top")
    # aberrated wavefront in the pupil
    yy = np.linspace(-h, h, 60)
    W = 0.12*((yy/h)**4 - (yy/h)**2) + 0.05*yy/h
    ax.plot(2*f - 0.45 + W, yy, color=STRAY, lw=1.4, zorder=6)
    ax.plot([2*f - 0.45]*2, [-h, h], color="0.4", lw=0.8, ls=":", zorder=6)
    label(ax, 2*f - 0.75, 1.15*h, "W(P$_x$, P$_y$)", fontsize=9, color=STRAY, ha="right")
    label(ax, 2*f, 1.62*h, "pupil, radius f·NA", fontsize=9, va="bottom")
    # NA angle at the object
    a = np.linspace(0, np.arctan(h/f), 20)
    ax.plot(0.9*np.cos(a), 0.9*np.sin(a), color="0.3", lw=0.8)
    label(ax, 1.15, 0.22, "θ", fontsize=10)
    label(ax, 0.2, 1.15*h, "NA = n sin θ", fontsize=9, ha="left")
    # PSF profile at the image plane
    yp = np.linspace(-0.9, 0.9, 200)
    v = 7.0*yp
    from scipy.special import j1
    vs = np.where(np.abs(v) < 1e-9, 1e-9, v)
    airy = (2*j1(vs)/vs)**2
    ax.fill_betweenx(yp, 4*f, 4*f + 0.8*airy, color=IMAGING, alpha=0.35, lw=0, zorder=5)
    ax.plot(4*f + 0.8*airy, yp, color=IMAGING, lw=1.0, zorder=5)
    label(ax, 4*f + 0.95, 0.55, "|h|²", fontsize=9, ha="left", color=IMAGING)
    label(ax, 2*f, -2.25*h,
          "pupil function P = A exp(iΦ), Φ = 2πW/λ, on |k$_⊥$| ≤ k NA\n"
          "amplitude PSF h = F$^{-1}$[P]:  the image of a point", fontsize=9, va="top")
    _finish(ax, (-0.6, 4*f + 1.6), (-3.0*h, 1.9*h), title)


def otf_overlap(ax, f=0.7, title=None):
    """Sketch of the optical transfer function as the overlap of two
    shifted pupils (notebook 302, PSF, MTF and Strehl), with frequencies in
    units of NA/lambda. Left: the pupil P(k) and its copy shifted by the
    spatial frequency f; the shaded overlap, normalized by the pupil area,
    is the OTF of an aberration free circular pupil (with aberrations the
    phases in the overlap add with opposite signs and lower it). It
    vanishes at the incoherent cutoff f = 2 NA/lambda. Right: the resulting
    MTF with the frequency of the left panel marked.

    Parameters
    ----------
    ax : matplotlib Axes
    f : number, optional
        Spatial frequency in units of NA/lambda, between 0 and 2.
    title : str, optional
    """

    mp = _patches()
    xs = np.linspace(-1.6, 2.9, 900)
    X, Y = np.meshgrid(xs, np.linspace(-1.3, 1.3, 600))
    over = (np.hypot(X, Y) < 1) & (np.hypot(X - f, Y) < 1)
    ax.contourf(X, Y, over.astype(float), levels=[0.5, 1.5], colors=[IMAGING], alpha=0.55, zorder=1)
    ax.add_patch(mp.Circle((0, 0), 1.0, facecolor="none", edgecolor=IMAGING, lw=1.5, zorder=3))
    ax.add_patch(mp.Circle((f, 0), 1.0, facecolor="none", edgecolor=EMISSION, lw=1.5, ls="--",
                           zorder=3))
    ax.plot([0, f], [0, 0], "o", ms=3, color="0.2", zorder=4)
    arrow(ax, 0, -1.12, f, -1.12, color="0.2", lw=1.0, style="<|-|>")
    label(ax, f/2, -1.3, "f", fontsize=10, va="top")
    label(ax, -0.75, 1.05, "P(k)", fontsize=9, color=IMAGING, ha="right")
    label(ax, f + 0.75, 1.05, "P(k − f)", fontsize=9, color=EMISSION, ha="left")
    arrow(ax, f/2 + 1.25, -0.75, f/2 + 0.1, -0.3, color="0.2", lw=0.8)
    label(ax, f/2 + 1.3, -0.8, "overlap", fontsize=8, ha="left")
    label(ax, f/2, -1.65,
          "OTF(f) = ∫ P(k) P*(k − f) d²k / ∫ |P|² d²k\n"
          "(the autocorrelation of the pupil; cutoff at f = 2 NA/λ)", fontsize=9, va="top")
    # MTF curve
    z0, w, hgt = 3.4, 2.6, 2.0
    nu = np.linspace(0, 1, 200)
    mtf = 2/np.pi*(np.arccos(nu) - nu*np.sqrt(1 - nu**2))
    ax.plot([z0, z0 + w], [-1.0, -1.0], color="0.3", lw=0.8)
    ax.plot([z0, z0], [-1.0, -1.0 + hgt], color="0.3", lw=0.8)
    ax.plot(z0 + w*nu, -1.0 + hgt*mtf, color=IMAGING, lw=1.6)
    m = 2/np.pi*(np.arccos(f/2) - f/2*np.sqrt(1 - (f/2)**2))
    ax.plot([z0 + w*f/2]*2, [-1.0, -1.0 + hgt*m], color="0.4", ls=":", lw=0.9)
    ax.plot(z0 + w*f/2, -1.0 + hgt*m, "o", ms=4, color=IMAGING)
    label(ax, z0 - 0.08, -1.0 + hgt, "1", fontsize=8, ha="right")
    label(ax, z0, -1.12, "0", fontsize=8, va="top")
    label(ax, z0 + w, -1.12, "2 NA/λ", fontsize=8, va="top")
    label(ax, z0 + w/2, -1.45, "spatial frequency", fontsize=8, va="top")
    label(ax, z0 + 0.12, -1.0 + hgt + 0.15, "MTF", fontsize=9, ha="left", color=IMAGING)
    _finish(ax, (-1.7, z0 + w + 0.3), (-2.3, 1.45), title)


def fresnel_zones(ax, n_zones=4, title=None):
    """Sketch of the Fresnel zones of an opening
    (notebook 100, free-space propagation): a plane wave falls on a slit or a square opening of half
    width a, and an observation point P lies on the axis at the distance z.
    The edge of zone m is where the path to P is longer by m lambda/2 than
    the axial path, at the height rho_m = sqrt(m lambda z) (paraxially).
    Neighbouring zones send light of opposite phase to P, so the number of
    zones in the opening, the Fresnel number N_F = a^2/(lambda z), decides
    whether P sees the geometric shadow with fringes (N_F >> 1) or the far
    field (N_F <~ 1). The heights are drawn to scale for the given number of
    zones; the wavelength is exaggerated.

    Parameters
    ----------
    ax : matplotlib Axes
    n_zones : int, optional
        Fresnel number of the drawn opening.
    title : str, optional
    """

    mp = _patches()
    a, z = 1.5, 5.0
    lz = a**2/n_zones
    rho = np.sqrt(lz*np.arange(n_zones + 1))
    for y_a, y_b in ((a, 2.1), (-2.1, -a)):
        ax.add_patch(mp.Rectangle((-0.06, y_a), 0.12, y_b - y_a, facecolor=METAL,
                                  edgecolor="none", zorder=3))
    for m in range(n_zones):
        col = IMAGING if m % 2 == 0 else STRAY
        for s in (1, -1):
            ax.add_patch(mp.Rectangle((-0.05, s*rho[m] if s > 0 else -rho[m + 1]), 0.1,
                                      rho[m + 1] - rho[m], facecolor=col, alpha=0.6,
                                      edgecolor="none", zorder=4))
        label(ax, -0.18, (rho[m] + rho[m + 1])/2, "+" if m % 2 == 0 else "−", fontsize=10,
              ha="right", color=col)
    for zz in (-2.0, -1.5, -1.0, -0.5):
        ax.plot([zz, zz], [-1.8, 1.8], color=ILLUMINATION, lw=1.0)
    arrow(ax, -2.3, 2.05, -1.2, 2.05, color="#8a6300", lw=1.2)
    label(ax, -1.75, 2.3, "plane wave", fontsize=9, color="#8a6300")
    P = np.array([z, 0.0])
    ax.plot(*P, "o", color=LASER, ms=6, zorder=6)
    label(ax, z + 0.15, 0.12, "P", fontsize=10, ha="left", color=LASER)
    for m in range(1, n_zones + 1):
        ax.plot([0, z], [rho[m], 0], color="0.45", lw=0.7, alpha=0.8)
    label(ax, 1.2, rho[1] - 0.05, "z + λ/2", fontsize=7.5, ha="left", va="top", color="0.3")
    label(ax, 1.2, 0.8*rho[-1] + 0.12, f"z + {n_zones}λ/2", fontsize=7.5, ha="left",
          va="bottom", color="0.3")
    ax.plot([0, z], [0, 0], color="0.2", lw=0.9)
    label(ax, z/2, -0.18, "z", fontsize=10, va="top", style="italic")
    arrow(ax, -0.75, 0, -0.75, a, color="0.2", lw=0.9, style="<|-|>")
    label(ax, -0.95, a/2 + 0.2, "a", fontsize=10, ha="right", style="italic")
    label(ax, 2.6, -1.2,
          "zone edges: ρ$_m$ = √(m λ z)\n"
          "neighbouring zones (+, −) arrive at P in antiphase\n"
          f"Fresnel number N$_F$ = a²/(λz) = number of zones (here {n_zones})",
          fontsize=9, va="center")
    _finish(ax, (-2.6, 6.6), (-2.3, 2.6), title)


def iso_caustic(ax, title=None):
    """Sketch of a beam caustic and an ISO 11146 measurement
    (notebook 112, beam quality): the second moment diameter d(z) = d0 sqrt(1 + ((z -
    z0)/z_R)^2) around the waist, its asymptotes with the full divergence
    angle Theta, the Rayleigh length z_R, and the measurement planes of the
    standard: at least ten, about half of them within one Rayleigh length of
    the waist and about half beyond two Rayleigh lengths. A hyperbola fitted
    to d^2(z) gives d0, z0, Theta and M^2 = pi d0 Theta/(4 lambda).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    d0, zr = 0.5, 1.0
    z = np.linspace(-4.2, 4.2, 300)
    d = d0*np.sqrt(1 + (z/zr)**2)
    ax.fill_between(z, -d/2, d/2, color=LASER, alpha=0.22, lw=0)
    ax.plot(z, d/2, color=LASER, lw=1.4)
    ax.plot(z, -d/2, color=LASER, lw=1.4)
    th = d0/zr/2
    for s in (1, -1):
        ax.plot(z, s*th*z, color="0.45", lw=0.8, ls="--")
    ax.plot([-4.4, 4.4], [0, 0], color="0.6", lw=0.7, ls="-.")
    arrow(ax, 0, -d0/2, 0, d0/2, color="0.15", lw=0.9, style="<|-|>")
    label(ax, 0.0, -d0/2 - 0.08, "d$_0$", fontsize=10, va="top")
    for s in (1, -1):
        ax.plot([s*zr]*2, [-1.55, 1.55], color="0.5", lw=0.7, ls=":")
        ax.plot([s*2*zr]*2, [-1.55, 1.55], color="0.5", lw=0.7, ls=":")
    label(ax, zr, 1.65, "z$_R$", fontsize=9, va="bottom")
    label(ax, 2*zr, 1.65, "2z$_R$", fontsize=9, va="bottom")
    label(ax, -zr, 1.65, "−z$_R$", fontsize=9, va="bottom")
    label(ax, -2*zr, 1.65, "−2z$_R$", fontsize=9, va="bottom")
    arc = np.linspace(-np.arctan(th), np.arctan(th), 30)
    ax.plot(3.0*np.cos(arc), 3.0*np.sin(arc), color="0.3", lw=0.8)
    label(ax, 3.15, 0.0, "Θ", fontsize=10, ha="left")
    zin = np.array([-0.9, -0.55, -0.25, 0.25, 0.55, 0.9])
    zout = np.array([-4.0, -3.2, -2.4, 2.4, 3.2, 4.0])
    for zz in np.r_[zin, zout]:
        dd = d0*np.sqrt(1 + (zz/zr)**2)
        ax.plot([zz, zz], [-dd/2, dd/2], color=IMAGING, lw=1.6, zorder=4)
        ax.plot([zz], [dd/2], "o", ms=3.5, color=IMAGING, zorder=5)
    label(ax, 0.0, -1.85, "ISO 11146: ≥ 10 planes, about half within ±z$_R$ of the waist,\n"
          "about half beyond 2 z$_R$; fit d²(z) = a + bz + cz²", fontsize=9, va="top", color=IMAGING)
    label(ax, -3.0, 1.3, "d(z) = d$_0$ √(1 + (z/z$_R$)²)", fontsize=9)
    label(ax, 2.9, -1.25, "M² = π d$_0$ Θ / (4λ)", fontsize=9)
    _finish(ax, (-4.6, 4.6), (-2.7, 2.1), title)


def tir_beam_shifts(ax, kind="goos_haenchen", theta=50.0, n=1.5, title=None):
    """Sketch of a beam at total internal reflection
    (notebook 202, stacks as transfer functions).

    kind="goos_haenchen": a beam in glass (index n) hits the interface to
    air beyond the critical angle. Each plane wave of the beam is reflected
    completely, but with a phase that depends on its angle; the reflected
    beam therefore leaves shifted along the interface by the Goos-Hänchen
    shift, of the order of a wavelength, and the field reaches into the air
    as an evanescent wave that decays like ``exp(-kappa |z|)``.

    kind="ftir": a second glass block a distance d below the first one
    catches the evanescent wave before it has decayed, and part of the light
    tunnels through the gap (frustrated total internal reflection), with a
    transmission that falls roughly like exp(-2 kappa d).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"goos_haenchen", "ftir"}, optional
    theta : number, optional
        Angle of incidence in degrees (beyond the critical angle).
    n : number, optional
        Index of the glass.
    title : str, optional
    """

    mp = _patches()
    ti = np.radians(theta)
    w = 0.32
    L = 2.2

    def clipped_band(clip, *args, **kwargs):
        # a beam band cut off at an interface: clip its new artists to the glass
        before = set(map(id, ax.patches + ax.collections + ax.lines))
        band(ax, *args, **kwargs)
        rect = mp.Rectangle(clip[0], clip[1], clip[2], transform=ax.transData,
                            facecolor="none", edgecolor="none")
        for art in ax.patches + ax.collections + ax.lines:
            if id(art) not in before:
                art.set_clip_path(rect)
    d_in = np.array([np.sin(ti), -np.cos(ti)])
    d_r = np.array([np.sin(ti), np.cos(ti)])
    nrm = lambda d: np.array([-d[1], d[0]])
    gap = 0.55 if kind == "ftir" else None
    ax.add_patch(mp.Rectangle((-2.8, 0), 5.6, 2.3, facecolor=GLASS, edgecolor="none"))
    ax.plot([-2.8, 2.8], [0, 0], color=EDGE, lw=1.2)
    if gap is not None:
        ax.add_patch(mp.Rectangle((-2.8, -gap - 1.6), 5.6, 1.6, facecolor=GLASS, edgecolor="none"))
        ax.plot([-2.8, 2.8], [-gap, -gap], color=EDGE, lw=1.2)
    # evanescent field below the interface
    depth = gap if gap is not None else 1.2
    zz = np.linspace(0, -depth, 40)
    for k in range(len(zz) - 1):
        ax.add_patch(mp.Rectangle((-0.9, zz[k + 1]), 1.8, zz[k] - zz[k + 1], facecolor=LASER,
                                  alpha=0.45*np.exp(-3.0*abs(zz[k])), edgecolor="none", zorder=1))
    shift = 0.0 if kind == "ftir" else 0.45
    p0 = -L*d_in
    # incident beam as a band
    o = w*nrm(d_in)
    clipped_band(((-3.0, 0.0), 6.0, 3.0), [p0[0] + o[0], o[0]], [p0[1] + o[1], o[1]],
         [p0[0] - o[0], -o[0]], [p0[1] - o[1], -o[1]], color=LASER, alpha=0.3)
    arrow(ax, *(0.6*p0), *(0.3*p0), color=LASER, lw=1.4)
    # reflected beam, shifted along the interface
    q0 = np.array([shift, 0.0])
    q1 = q0 + L*d_r
    o = w*nrm(d_r)
    clipped_band(((-3.0, 0.0), 6.0, 3.0), [q0[0] + o[0], q1[0] + o[0]], [q0[1] + o[1], q1[1] + o[1]],
         [q0[0] - o[0], q1[0] - o[0]], [q0[1] - o[1], q1[1] - o[1]],
         color=LASER, alpha=0.3 if kind == "goos_haenchen" else 0.22)
    arrow(ax, *(q0 + 0.55*L*d_r), *(q0 + 0.8*L*d_r), color=LASER, lw=1.4)
    if kind == "goos_haenchen":
        ax.plot([0, 0], [0, 1.4], color="0.4", lw=0.7, ls=":")
        ax.plot([shift, shift], [0, 1.4], color="0.4", lw=0.7, ls=":")
        arrow(ax, 0, 1.3, shift, 1.3, color="0.15", lw=0.9, style="<|-|>")
        label(ax, shift/2, 1.45, "Δ$_{GH}$", fontsize=9, va="bottom")
        label(ax, 0.0, -1.45, "evanescent field ~ exp(−κ|z|),  κ = k$_0$√(n² sin²θ − 1)\n"
              "|r| = 1, but the phase of r depends on the angle:\n"
              "the reflected beam is shifted by Δ$_{GH}$ ≈ λ", fontsize=8.5, va="top")
        lo = -2.6
    else:
        t0 = np.array([0.0, -gap])
        t1 = t0 + 1.4*d_in
        o = w*nrm(d_in)
        clipped_band(((-3.0, -gap - 2.0), 6.0, 2.0), [t0[0] + o[0], t1[0] + o[0]], [t0[1] + o[1], t1[1] + o[1]],
             [t0[0] - o[0], t1[0] - o[0]], [t0[1] - o[1], t1[1] - o[1]], color=LASER, alpha=0.12)
        arrow(ax, *(t0 + 0.6*d_in), *(t0 + 1.0*d_in), color=LASER, lw=1.0)
        arrow(ax, -2.0, 0, -2.0, -gap, color="0.15", lw=0.9, style="<|-|>")
        label(ax, -2.15, -gap/2, "d", fontsize=10, ha="right", style="italic")
        label(ax, 2.4, -gap/2, "air gap", fontsize=8, ha="right", color="0.35")
        label(ax, 0.0, -gap - 1.75, "the second block catches the evanescent wave:\n"
              "T ~ exp(−2κd) for κd ≫ 1, R = 1 − T", fontsize=8.5, va="top")
        lo = -gap - 2.5
    label(ax, -2.7, 2.05, f"glass, n = {n:g}", fontsize=8.5, ha="left")
    label(ax, -2.7, -0.2, "air", fontsize=8.5, ha="left", va="top")
    tc = np.degrees(np.arcsin(1/n))
    label(ax, 1.6, 2.05, f"θ = {theta:g}° > θ$_c$ = {tc:.1f}°", fontsize=8.5, ha="center")
    _finish(ax, (-2.9, 2.9), (lo, 2.35), title)


def _loop_box(ax, z, y, w, h, text, color="0.2", face="white", fontsize=9):
    mp = _patches()
    ax.add_patch(mp.FancyBboxPatch((z - w/2, y - h/2), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                   facecolor=face, edgecolor=color, lw=1.2, zorder=3))
    label(ax, z, y, text, fontsize=fontsize, color="0.1", zorder=4)


def alternating_projections(ax, kind="fienup", title=None):
    """Diagram of the iterative Fourier transform algorithms as alternating
    projections between two planes.

    kind="fienup": support based phase retrieval (notebook 532, phase retrieval). The
    current object estimate g_k is Fourier transformed, its modulus is
    replaced by the measured ``|F|`` (the phase is kept), and the result is
    transformed back; in the object plane the support and positivity
    constraints give the next estimate (error reduction or hybrid
    input-output).

    kind="gs": Gerchberg-Saxton design of a phase-only element
    (notebook 534, IFTA beam shaping). In the element plane the known
    input amplitude A_in is imposed and the phase kept; in the far field the
    target amplitude sqrt(I_target) is imposed and the phase kept.

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"fienup", "gs"}, optional
    title : str, optional
    """

    if kind == "gs":
        left = "element plane\n(DOE)"
        right = "far field\n(focal plane of a lens)"
        lc = "impose the input amplitude:\nu ← A$_{in}$ exp(i arg u)\n(the element is phase only)"
        rc = "impose the target:\nU ← √I$_{target}$ exp(i arg U)"
        top = "U = F{u}"
        bottom = "u = F$^{-1}${U}"
        result = "result: the phase φ = arg u of the element"
    else:
        left = "object plane"
        right = "detector\n(far field)"
        lc = "object constraints:\nsupport (and positivity);\nER: g = 0 outside,\nHIO: g$_k$ − β g′ outside"
        rc = "measured modulus:\nG ← |F| exp(i arg G)\n(keep the phase)"
        top = "G = F{g$_k$}"
        bottom = "g′ = F$^{-1}${G}"
        result = "result: g with |F{g}| = |F| inside the constraints"
    _loop_box(ax, -2.0, 0.0, 2.2, 1.0, left, color=IMAGING, face="#eaf2fa")
    _loop_box(ax, 2.0, 0.0, 2.2, 1.0, right, color=LASER, face="#fbeeec")
    # the two transforms as arcs with arrow heads
    t = np.linspace(-0.85, 0.85, 40)
    for sgn in (1, -1):
        ax.plot(t, sgn*(0.35 + 0.45*(1 - (t/0.85)**2)), color="0.2", lw=1.3)
        tip = 0.85*sgn
        arrow(ax, tip - 0.12*sgn, sgn*0.39, tip, sgn*0.35, color="0.2", lw=1.3, mutation_scale=12)
    label(ax, 0.0, 1.05, top, fontsize=9)
    label(ax, 0.0, -1.05, bottom, fontsize=9)
    for zc, col in ((-2.0, IMAGING), (2.0, LASER)):
        ax.plot([zc, zc], [-0.54, -0.9], color=col, lw=1.0)
    label(ax, -2.0, -1.0, lc, fontsize=8.5, va="top", color=IMAGING)
    label(ax, 2.0, -1.0, rc, fontsize=8.5, va="top", color=LASER)
    label(ax, 0.0, 1.55, result, fontsize=8.5, color="0.35")
    _finish(ax, (-3.4, 3.4), (-2.45, 1.85), title)


def doe_beam_shaper(ax, title=None):
    """Sketch of beam shaping with a diffractive optical element (notebook 534,
    IFTA beam shaping): a collimated Gaussian laser beam passes a phase-only
    element with the phase phi(x, y) and a lens of focal length f; the
    focal plane holds the Fourier transform of the field behind the
    element, u(x') ~ F{A_in exp(i phi)} at k_x = 2 pi x'/(lambda f), here a
    letter. The element only redistributes the light, so the efficiency
    and the uniformity of the pattern are the design goals.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    w = 0.7
    laser(ax, 0.3, 0.0, length=1.2, height=0.5)
    ax.fill_between([0.3, 2.0], [-w, -w], [w, w], color=LASER, alpha=0.2, lw=0)
    for s in (1, -1):
        ax.plot([0.3, 2.0], [s*w, s*w], color=LASER, lw=0.8)
    # the DOE: a plate with a stepped surface
    zz = np.linspace(-0.95, 0.95, 20)
    rng = np.random.default_rng(3)
    steps = 0.06*rng.integers(0, 4, len(zz) - 1)
    for k in range(len(zz) - 1):
        ax.add_patch(mp.Rectangle((2.0, zz[k]), 0.12 + steps[k], zz[k + 1] - zz[k], facecolor=GLASS,
                                  edgecolor="none", zorder=3))
    ax.plot([2.0, 2.0], [-0.95, 0.95], color=EDGE, lw=1.0, zorder=4)
    label(ax, 2.1, -1.2, "DOE: phase φ(x, y)", fontsize=9, va="top")
    lens(ax, 3.4, 1.0)
    label(ax, 3.4, -1.2, "lens, f", fontsize=9, va="top")
    # diffracted light towards the pattern
    for yt in (-0.55, -0.2, 0.25, 0.6):
        for s in (1, -1):
            ax.plot([3.4, 5.4], [s*w*0.9, yt], color=LASER, lw=0.6, alpha=0.5)
    ax.plot([5.4, 5.4], [-1.0, 1.0], color="0.4", lw=1.0, ls=":")
    # the focal plane seen from the front: the target letter F
    ax.add_patch(mp.Rectangle((5.75, -0.6), 1.2, 1.2, facecolor="white", edgecolor="0.4", lw=0.8,
                              zorder=3))
    for (z0, y0, dz, dy) in ((6.1, -0.4, 0.14, 0.8), (6.1, 0.26, 0.5, 0.14), (6.1, -0.04, 0.38, 0.13)):
        ax.add_patch(mp.Rectangle((z0, y0), dz, dy, facecolor=LASER, edgecolor="none", zorder=4))
    label(ax, 6.35, 0.75, "front view", fontsize=8, va="bottom", color="0.35")
    ax.plot([5.42, 5.75], [0.6, 0.6], color="0.6", lw=0.6, ls=":")
    ax.plot([5.42, 5.75], [-0.6, -0.6], color="0.6", lw=0.6, ls=":")
    label(ax, 5.4, -1.2, "focal plane:\n|F{A$_{in}$ e$^{iφ}$}|² ≈ I$_{target}$", fontsize=9, va="top")
    arrow(ax, 3.45, 1.3, 5.4, 1.3, color="0.3", lw=0.8, style="<|-|>", text="f",
          text_pos=(4.4, 1.45), fontsize=9)
    label(ax, 0.9, 1.0, "Gaussian beam, A$_{in}$", fontsize=9, color=LASER)
    _finish(ax, (-1.1, 7.1), (-2.0, 1.7), title)


def tie_planes(ax, title=None):
    """Sketch of the transport-of-intensity equation (notebook 533, TIE): a
    plane wave of uniform intensity passes a transparent phase object (a
    bump that delays the light, like a weak lens). In focus, z = 0, the
    intensity is still uniform; behind it the bump focuses the light (bright
    centre), in front of it (the back propagated field) the intensity has a
    dip. The difference of the two defocused images, (I+ - I-)/(2 dz), is the
    axial derivative that the TIE turns into the phase.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    yy = np.linspace(-1.0, 1.0, 100)
    bump = 0.25*np.exp(-yy**2/0.12)
    ax.add_patch(mp.Polygon(np.c_[np.r_[-0.05 - 0.0*yy, (0.05 + bump)[::-1]],
                                  np.r_[yy, yy[::-1]]], closed=True, facecolor=GLASS,
                            edgecolor=EDGE, lw=1.0, zorder=3))
    label(ax, 0.05, 1.1, "phase object φ(x, y)", fontsize=9, va="bottom")
    for yr in np.linspace(-0.9, 0.9, 13):
        ax.plot([-3.2, 0.0], [yr, yr], color=ILLUMINATION, lw=0.8)
        slope = -0.5*yr*np.exp(-yr**2/0.12)
        ax.plot([0.15, 3.6], [yr, yr + slope*3.45], color=ILLUMINATION, lw=0.8)
    label(ax, -2.6, 1.15, "uniform intensity I$_0$", fontsize=9, color="#8a6300")
    dz = 1.6
    prof = {-dz: 1 - 0.55*np.exp(-yy**2/0.05), 0.0: np.ones_like(yy), dz: 1 + 1.1*np.exp(-yy**2/0.03)}
    names = {-dz: "z = −Δz\nI$_−$ (back propagated)", 0.0: "z = 0\nI (in focus)", dz: "z = +Δz\nI$_+$"}
    for zc in (-dz, 0.0, dz):
        zp = zc + 0.45 if zc == 0.0 else zc
        ax.plot([zc, zc], [-1.0, 1.0], color="0.5", lw=0.8, ls="--" if zc < 0 else ":")
        p = prof[zc]
        ax.fill_betweenx(yy, zp, zp + 0.35*p, color=IMAGING, alpha=0.3, lw=0, zorder=4)
        ax.plot(zp + 0.35*p, yy, color=IMAGING, lw=1.1, zorder=4)
        label(ax, zp + 0.2, -1.2 if zc else -1.75, names[zc], fontsize=8.5, va="top")
    label(ax, 2.6, 1.2, "intensity profiles", fontsize=8.5, color=IMAGING)
    label(ax, 0.2, -2.35, r"k ∂I/∂z = −$\nabla_\perp$·(I $\nabla_\perp$φ),   ∂I/∂z ≈ (I$_+$ − I$_−$)/(2Δz)",
          fontsize=9.5, va="top")
    _finish(ax, (-3.3, 3.8), (-2.8, 1.5), title)


def source_pupil_orders(ax, pitch=1.4, title=None):
    """Sketch of Abbe imaging of dense lines in the pupil
    (notebook 830, source optimization), in units of NA/lambda (pupil radius 1): a source point at
    s sends the diffraction orders of lines of pitch p to s + m lambda/(p NA).
    Only orders inside the pupil reach the wafer, and at least two must pass
    to form an image. For a dense pitch (lambda/(p NA) > 1) an on-axis source
    point passes only the zeroth order; a point at s_x = lambda/(2 p NA)
    puts the zeroth and the -1st order symmetrically into the pupil
    (two-beam imaging, no focus dependence). The image is an incoherent sum
    over source points, linear in their weights, which is what source
    optimization exploits.

    Parameters
    ----------
    ax : matplotlib Axes
    pitch : number, optional
        lambda/(p NA) in units of the pupil radius, the order spacing.
    title : str, optional
    """

    mp = _patches()
    ax.add_patch(mp.Circle((0, 0), 1.0, facecolor=GLASS, edgecolor=EDGE, lw=1.4, zorder=1))
    label(ax, 0.0, 1.12, "pupil, NA", fontsize=9, va="bottom", color=EDGE)
    for s, col, name in ((0.0, "0.45", "source point s = 0"),
                         (pitch/2, LASER, "source point s = λ/(2p NA)")):
        for m in (-2, -1, 0, 1, 2):
            f = s - m*pitch
            if abs(f) > 2.6:
                continue
            inside = abs(f) < 1.0
            y = 0.25 if s else -0.25
            ax.plot([f], [y], "o", ms=8 if m == 0 else 6, color=col,
                    mfc=col if inside else "white", mew=1.3, zorder=4)
            label(ax, f, y + (0.2 if s else -0.2), f"{-m:+d}" if m else "0", fontsize=8,
                  color=col)
        label(ax, 2.75, 0.25 if s else -0.25, name, fontsize=8.5, ha="left", color=col)
    arrow(ax, -pitch/2, -0.85, pitch/2, -0.85, color="0.2", lw=0.9, style="<|-|>")
    label(ax, 0.0, -1.0, "λ/(p NA)", fontsize=8.5, va="top")
    label(ax, 0.6, -1.55, "filled: order passes the pupil, open: blocked\n"
          "s = 0 passes only the 0th order (no image); s = λ/(2p NA) passes 0 and −1\n"
          "image I(x) = Σ$_s$ W$_s$ I$_s$(x): linear in the source weights", fontsize=8.5, va="top")
    _finish(ax, (-2.8, 5.6), (-2.6, 1.5), title)


GREEN = "#2ca02c"


def _sketch_curve(ax, z0, y0, x, y, sx, sy, **kwargs):
    """Plot y(x) with the origin at (z0, y0), scaled by sx and sy."""

    ax.plot(z0 + sx*np.asarray(x), y0 + sy*np.asarray(y), **kwargs)


def _time_axes(ax, z0, y0, length, height, xlabel="t", ylabel=None, fontsize=8.5):
    arrow(ax, z0, y0, z0 + length, y0, color="0.35", lw=0.8)
    label(ax, z0 + length, y0 - 0.12, xlabel, fontsize=fontsize, va="top", color="0.35")
    if ylabel is not None:
        arrow(ax, z0, y0, z0, y0 + height, color="0.35", lw=0.8)
        label(ax, z0 - 0.08, y0 + height, ylabel, fontsize=fontsize, ha="right", color="0.35")


def shg_phase_matching(ax, title=None):
    """Sketch of phase matching in second harmonic generation
    (notebook 710, second harmonic generation and phase matching). Left: the wave vectors.
    Two photons of the fundamental carry 2 k(omega), the harmonic k(2 omega);
    dispersion makes n(2 omega) > n(omega), so the two differ by
    Delta k = k(2 omega) - 2 k(omega). Right: the harmonic field along the
    crystal. Phase matched (Delta k = 0) it grows linearly (the power
    quadratically); mismatched it grows only over the coherence length
    L_c = pi/Delta k and then flows back; with the sign of chi(2) flipped
    every L_c (quasi-phase matching, the poled domains drawn below the
    curves) it keeps growing in a staircase, on average 2/pi as fast.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    # wave vectors
    k1 = 1.1
    for j in range(2):
        arrow(ax, -4.6 + j*k1, 0.6, -4.6 + (j + 1)*k1, 0.6, color=LASER, lw=1.8, mutation_scale=12)
    label(ax, -4.6 + k1, 0.85, "2 k(ω)", fontsize=9, color=LASER)
    arrow(ax, -4.6, -0.1, -4.6 + 2*k1 + 0.45, -0.1, color=GREEN, lw=1.8, mutation_scale=12)
    label(ax, -4.6 + k1, -0.35, "k(2ω)", fontsize=9, color=GREEN)
    ax.plot([-4.6 + 2*k1]*2, [0.6, -0.25], color="0.5", lw=0.7, ls=":")
    ax.plot([-4.6 + 2*k1 + 0.45]*2, [0.6, -0.25], color="0.5", lw=0.7, ls=":")
    arrow(ax, -4.6 + 2*k1, 0.25, -4.6 + 2*k1 + 0.45, 0.25, color="0.2", lw=0.8, style="<|-|>")
    label(ax, -4.6 + 2*k1 + 0.6, 0.25, "Δk", fontsize=9, ha="left")
    label(ax, -3.5, -0.85, "n(2ω) > n(ω):\nthe harmonic outruns\nthe polarization that makes it",
          fontsize=8.5, va="top")
    # harmonic field along the crystal
    z0, y0, L, H = -0.6, -1.1, 5.4, 2.4
    _time_axes(ax, z0, y0, L + 0.3, H, xlabel="z", ylabel="harmonic field")
    Lc = 0.6
    z = np.linspace(0, L, 600)
    pm = z/L
    mis = np.abs(np.sin(np.pi*z/(2*Lc)))*2*Lc/(np.pi*L)
    # quasi-phase matched: field ~ |sum over domains of sign * exp(i dk z)|
    dk = np.pi/Lc
    sign = np.where(np.floor(z/Lc) % 2 == 0, 1.0, -1.0)
    qpm = np.abs(np.cumsum(sign*np.exp(1j*dk*z))*(z[1] - z[0]))/L
    ax.plot(z0 + z, y0 + H*0.95*pm, color=GREEN, lw=1.6)
    ax.plot(z0 + z, y0 + H*0.95*qpm, color=IMAGING, lw=1.4)
    ax.plot(z0 + z, y0 + H*0.95*mis, color=LASER, lw=1.2)
    label(ax, z0 + L - 0.1, y0 + H*0.95 + 0.05, "phase matched, Δk = 0", fontsize=8.5, ha="right",
          va="bottom", color=GREEN)
    label(ax, z0 + L + 0.05, y0 + H*0.95*qpm[-1], "quasi-phase\nmatched", fontsize=8.5, ha="left",
          color=IMAGING)
    label(ax, z0 + L + 0.05, y0 + 0.25, "mismatched:\ngrows over L$_c$ = π/Δk only", fontsize=8.5,
          ha="left", color=LASER)
    # poled domains
    for j in range(int(L/Lc)):
        ax.add_patch(mp.Rectangle((z0 + j*Lc, y0 - 0.55), Lc, 0.28,
                                  facecolor=GLASS if j % 2 == 0 else "#9fc3e0", edgecolor=EDGE, lw=0.5))
        label(ax, z0 + (j + 0.5)*Lc, y0 - 0.41, "+" if j % 2 == 0 else "−", fontsize=8)
    label(ax, z0 + L/2, y0 - 0.65, "poled crystal: sign of χ$^{(2)}$ flipped every L$_c$, period Λ = 2π/Δk",
          fontsize=8.5, va="top")
    _finish(ax, (-4.9, 7.2), (-2.2, 1.6), title)


def parametric_processes(ax, title=None):
    """Sketch of parametric amplification
    (notebook 711, parametric amplification and OPOs). Left: energy diagram, a pump photon omega_p
    splits at a virtual level into a signal omega_s and an idler omega_i,
    omega_p = omega_s + omega_i. Middle: momentum, the phase matching
    k_p = k_s + k_i (+ 2 pi/Lambda in a poled crystal). Right: a singly
    resonant optical parametric oscillator: the pump passes a nonlinear
    crystal between two mirrors that reflect only the signal; the idler
    leaves after one pass.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    # energy diagram
    ax.plot([-5.6, -3.8], [-1.0, -1.0], color="0.2", lw=1.4)
    ax.plot([-5.6, -3.8], [1.0, 1.0], color="0.45", lw=1.0, ls="--")
    label(ax, -3.75, 1.0, "virtual\nlevel", fontsize=8, ha="left", color="0.45")
    label(ax, -3.75, -1.0, "ground", fontsize=8, ha="left", color="0.3")
    arrow(ax, -5.3, -1.0, -5.3, 1.0, color=GREEN, lw=2.2, mutation_scale=12)
    label(ax, -5.4, 0.0, "ω$_p$", fontsize=10, ha="right", color=GREEN)
    arrow(ax, -4.7, 1.0, -4.7, -0.15, color=LASER, lw=2.0, mutation_scale=12)
    label(ax, -4.62, 0.45, "ω$_s$", fontsize=10, ha="left", color=LASER)
    arrow(ax, -4.7, -0.15, -4.7, -1.0, color="#8c564b", lw=1.6, mutation_scale=12)
    label(ax, -4.62, -0.6, "ω$_i$", fontsize=10, ha="left", color="#8c564b")
    label(ax, -4.6, -1.4, "energy: ω$_p$ = ω$_s$ + ω$_i$", fontsize=9, va="top")
    # momentum triangle
    p0 = np.array([-2.6, -0.8])
    ks, ki = np.array([1.3, 0.75]), np.array([0.9, -0.35])
    arrow(ax, *p0, *(p0 + ks + ki), color=GREEN, lw=1.8, mutation_scale=12)
    arrow(ax, *p0, *(p0 + ks), color=LASER, lw=1.6, mutation_scale=12)
    arrow(ax, *(p0 + ks), *(p0 + ks + ki), color="#8c564b", lw=1.4, mutation_scale=12)
    label(ax, *(p0 + ks/2 + [-0.15, 0.2]), "k$_s$", fontsize=10, color=LASER)
    label(ax, *(p0 + ks + ki/2 + [0.25, 0.1]), "k$_i$", fontsize=10, color="#8c564b")
    label(ax, *(p0 + (ks + ki)/2 + [0.1, -0.3]), "k$_p$", fontsize=10, color=GREEN)
    label(ax, -1.5, -1.4, "momentum: k$_p$ = k$_s$ + k$_i$\n(+ 2π/Λ with poling)", fontsize=9, va="top")
    # singly resonant OPO
    zc = 2.8
    for zm, txt in ((0.8, "M1: HR signal,\nHT pump"), (4.8, "M2: 98 % signal,\nHT idler")):
        ax.add_patch(mp.Rectangle((zm - 0.06, -0.9), 0.12, 1.8, facecolor=GLASS, edgecolor=EDGE, lw=1.0))
        label(ax, zm, -1.0, txt, fontsize=8, va="top")
    ax.add_patch(mp.Rectangle((zc - 0.9, -0.35), 1.8, 0.7, facecolor="#f0e6f6", edgecolor="0.4", lw=1.0,
                              zorder=3))
    for j in range(6):
        ax.plot([zc - 0.9 + j*0.3]*2, [-0.35, 0.35], color="0.6", lw=0.5, zorder=4)
    label(ax, zc, 0.5, "PPLN crystal", fontsize=8.5, va="bottom")
    arrow(ax, -0.2, 0.0, 0.75, 0.0, color=GREEN, lw=2.0, text="pump", text_pos=(0.1, 0.18),
          fontsize=8.5)
    ax.plot([0.86, 4.74], [0.0, 0.0], color=GREEN, lw=1.6, alpha=0.8)
    for y in (0.65, 0.75):
        ax.plot([0.86, 4.74], [y, y], color=LASER, lw=1.2)
    label(ax, 1.6, 0.82, "signal resonates", fontsize=8.5, va="bottom", color=LASER)
    arrow(ax, 4.86, 0.7, 5.9, 0.7, color=LASER, lw=1.2, text="signal", text_pos=(5.4, 0.85),
          fontsize=8.5)
    arrow(ax, 4.86, -0.15, 5.9, -0.15, color="#8c564b", lw=1.6, text="idler", text_pos=(5.4, 0.0),
          fontsize=8.5)
    arrow(ax, 4.86, -0.45, 5.9, -0.45, color=GREEN, lw=1.0, text="residual pump",
          text_pos=(5.4, -0.6), fontsize=8)
    _finish(ax, (-5.9, 6.3), (-1.8, 1.4), title)


def kerr_self_focusing(ax, title=None):
    """Sketch of self-focusing (notebook 712, Kerr effect and self-focusing).
    A Gaussian beam enters a Kerr medium, n = n0 + n2 I. The index is
    highest on the axis, where the intensity is, so the medium acts as a
    positive lens that the beam writes itself. Below the critical power
    P_cr = 3.77 lambda^2/(8 pi n0 n2) diffraction wins and the beam spreads;
    above it the lens gets stronger as the beam contracts and the beam
    collapses at a finite distance.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    ax.add_patch(mp.Rectangle((0.0, -1.3), 5.2, 2.6, facecolor=GLASS, edgecolor=EDGE, lw=1.0, alpha=0.6))
    label(ax, 2.6, 1.42, "Kerr medium: n = n$_0$ + n$_2$I", fontsize=9, va="bottom", color=EDGE)
    # incoming Gaussian profile
    yy = np.linspace(-1.1, 1.1, 120)
    prof = np.exp(-2*yy**2/0.5**2)
    ax.fill_betweenx(yy, -1.6, -1.6 + 0.6*prof, color=LASER, alpha=0.3, lw=0)
    ax.plot(-1.6 + 0.6*prof, yy, color=LASER, lw=1.1)
    label(ax, -1.3, -1.35, "intensity I(r)", fontsize=8.5, va="top", color=LASER)
    # index profile inside the medium
    ax.plot(0.25 + 0.5*prof, yy, color=EDGE, lw=1.1)
    label(ax, 0.55, -1.15, "n(r)", fontsize=8.5, color=EDGE)
    # rays below and above P_cr
    z_c = 4.2
    for y0 in np.linspace(-0.6, 0.6, 7):
        ax.plot([-1.6, 0.0], [y0, y0], color=LASER, lw=0.8)
        zz = np.linspace(0, z_c, 60)
        ax.plot(zz, y0*(1 - (zz/z_c)**1.6), color=LASER, lw=0.8)
    ax.plot([z_c], [0], "*", ms=11, color=LASER, zorder=5)
    label(ax, z_c, -0.35, "collapse", fontsize=8.5, va="top", color=LASER)
    label(ax, 2.0, 0.85, "P > P$_{cr}$: the beam writes\nitself a positive lens", fontsize=8.5,
          color="0.2")
    # comparison: linear diffraction (dashed envelope)
    zz = np.linspace(0, 5.2, 60)
    for s in (1, -1):
        ax.plot(zz, s*0.6*np.sqrt(1 + (zz/4.0)**2), color="0.45", lw=0.9, ls="--")
    label(ax, 5.3, 0.9, "P < P$_{cr}$:\ndiffraction wins", fontsize=8.5, ha="left", color="0.4")
    label(ax, 2.6, -1.55, "P$_{cr}$ = 3.77 λ²/(8π n$_0$ n$_2$), independent of the beam size",
          fontsize=9, va="top")
    _finish(ax, (-1.9, 7.0), (-2.0, 1.8), title)


def _chirped_pulse(ax, z0, y0, t, env, inst, sx, sy, cmap="coolwarm_r"):
    """Draw a pulse envelope coloured by its instantaneous frequency
    (red = low, blue = high)."""

    import matplotlib.pyplot as plt
    cm = plt.get_cmap(cmap)
    for k in range(len(t) - 1):
        c = cm(0.5 + 0.5*np.clip(inst[k], -1, 1))
        ax.fill_between(z0 + sx*t[k:k + 2], y0, y0 + sy*env[k:k + 2], color=c, alpha=0.55, lw=0)
    ax.plot(z0 + sx*t, y0 + sy*env, color="0.2", lw=1.0)


def dispersion_broadening(ax, title=None):
    """Sketch of a pulse in a dispersive fibre
    (notebook 723, pulse broadening). The input pulse is short and unchirped. Its frequencies
    travel at different group velocities: with the anomalous dispersion of
    silica at 1550 nm (beta2 < 0) blue runs ahead and red falls behind.
    After the length L the pulse is longer, lower and chirped,
    T1 = T0 sqrt(1 + (L/L_D)^2) with L_D = T0^2/abs(beta2); once it leaks
    into the neighbouring bit slots the ones and zeros can no longer be
    told apart. Colour shows the instantaneous frequency.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    t = np.linspace(-1.5, 1.5, 200)
    _time_axes(ax, -4.6, -0.6, 3.2, 1.5, ylabel="power")
    _chirped_pulse(ax, -3.0, -0.6, t, np.exp(-t**2/0.12), 0*t, 1.0, 1.3)
    label(ax, -3.0, -0.95, "input: T$_0$, unchirped", fontsize=8.5, va="top")
    # fibre
    ax.add_patch(mp.FancyBboxPatch((-1.0, -0.18), 2.6, 0.36, boxstyle="round,pad=0.02,rounding_size=0.15",
                                   facecolor="#f4f0e2", edgecolor="0.4", lw=1.0))
    ax.plot([-1.0, 1.6], [0, 0], color="#e8b84a", lw=2.0)
    label(ax, 0.3, 0.35, "fibre, length L, β$_2$ < 0", fontsize=8.5, va="bottom")
    arrow(ax, -1.3, 0, -1.05, 0, color="0.3", lw=0.8)
    arrow(ax, 1.65, 0, 1.9, 0, color="0.3", lw=0.8)
    # output
    _time_axes(ax, 2.0, -0.6, 3.6, 1.5, ylabel="power")
    w = 0.12*3.0**2
    _chirped_pulse(ax, 3.8, -0.6, t, 0.42*np.exp(-t**2/w), -t/1.2, 1.0, 1.3)
    label(ax, 3.8, -0.95, "output: T$_1$ = T$_0$√(1 + (L/L$_D$)²)", fontsize=8.5, va="top")
    label(ax, 2.6, 0.25, "blue\nahead", fontsize=8, color="#3b6fb6")
    label(ax, 5.0, 0.25, "red\nbehind", fontsize=8, color="#b8473c")
    # bit slots
    for tb in (-1.2, 1.2):
        ax.plot([3.8 + tb]*2, [-0.6, 0.85], color="0.55", lw=0.7, ls=":")
    label(ax, 3.8, 0.95, "bit slot", fontsize=8, va="bottom", color="0.45")
    label(ax, 0.3, -1.45, "L$_D$ = T$_0$²/|β$_2$|: 18 km for a 20 ps pulse in standard fibre at 1550 nm",
          fontsize=9, va="top")
    _finish(ax, (-4.9, 6.0), (-1.9, 1.3), title)


def spm_chirp(ax, title=None):
    """Sketch of self-phase modulation and the soliton
    (notebook 726, SPM and solitons in fibres). Left: the Kerr effect gives the pulse a nonlinear
    phase that follows its power, phi_NL(t) = gamma P(t) z. Its slope is a
    frequency shift, delta omega = -d phi_NL/dt: the leading edge is shifted
    to the red, the trailing edge to the blue, and the spectrum broadens.
    Right: anomalous dispersion (beta2 < 0) chirps the pulse the opposite
    way. When the two balance, N^2 = L_D/L_NL = 1, the pulse keeps its shape:
    the fundamental soliton.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    t = np.linspace(-1.5, 1.5, 200)
    env = np.exp(-t**2/0.25)
    d_om = 2*t/0.25*env
    d_om = d_om/np.abs(d_om).max()
    # SPM
    _time_axes(ax, -5.2, 0.0, 3.4, 1.3, ylabel="P(t), φ$_{NL}$(t)")
    _chirped_pulse(ax, -3.5, 0.0, t, env, d_om, 1.0, 1.1)
    label(ax, -3.5, 1.35, "SPM: φ$_{NL}$ = γ P(t) z", fontsize=9, va="bottom")
    _time_axes(ax, -5.2, -1.6, 3.4, 0.0)
    ax.plot([-5.2, -1.8], [-1.6, -1.6], color="0.35", lw=0.8)
    ax.plot(-3.5 + t, -1.6 + 0.6*d_om, color="0.2", lw=1.2)
    label(ax, -5.25, -1.6, "δω", fontsize=9, ha="right")
    label(ax, -4.3, -1.1, "red\nfront", fontsize=8, color="#b8473c")
    label(ax, -2.7, -2.1, "blue\nback", fontsize=8, color="#3b6fb6")
    label(ax, -3.5, -2.55, "δω = −∂φ$_{NL}$/∂t", fontsize=9, va="top")
    # anomalous dispersion
    _time_axes(ax, -0.8, 0.0, 3.4, 1.3)
    _chirped_pulse(ax, 0.9, 0.0, t, env, -d_om, 1.0, 1.1)
    label(ax, 0.9, 1.35, "dispersion, β$_2$ < 0", fontsize=9, va="bottom")
    label(ax, 0.9, -0.45, "blue runs ahead,\nred falls behind", fontsize=8.5, va="top")
    # balance
    label(ax, -1.3, 0.55, "+", fontsize=16)
    label(ax, 3.0, 0.55, "=", fontsize=16)
    _time_axes(ax, 3.4, 0.0, 3.0, 1.3)
    _chirped_pulse(ax, 4.9, 0.0, t, 1/np.cosh(t/0.35), 0*t, 1.0, 1.1)
    label(ax, 4.9, 1.35, "soliton: shape kept", fontsize=9, va="bottom")
    for zc in (-3.5, 0.9, 4.9):
        ax.plot([zc, zc], [0.0, 1.2], color="0.55", lw=0.6, ls=":")
    label(ax, 4.9, -0.45, "P$_0$ = |β$_2$|/(γ T$_0$²),\nN² = L$_D$/L$_{NL}$ = 1", fontsize=8.5, va="top")
    _finish(ax, (-5.6, 6.6), (-2.9, 1.8), title)


def high_na_focus(ax, theta_max=55.0, title=None):
    """Sketch of a high NA focus (notebook 104, vectorial diffraction). An
    aplanatic lens bends each ray of an x polarized collimated beam towards
    the focus. The field stays perpendicular to the ray (k . E = 0), so on
    the tilted rays it gets a component along z: E_z = -E_x tan(theta) for
    one plane wave. Near the axis the E_z of opposite rays cancel, off axis
    they add up to two lobes along x. A scalar theory, which treats E_x on
    its own, misses this once sin(theta) is no longer small.

    Parameters
    ----------
    ax : matplotlib Axes
    theta_max : number, optional
        Half angle of the marginal ray in degrees, NA = n sin(theta_max).
    title : str, optional
    """

    h, zf = 1.4, 2.0
    lens(ax, 0.0, h + 0.15)
    label(ax, 0.0, -h - 0.3, "aplanatic lens", fontsize=9, va="top")
    th = np.deg2rad(theta_max)
    R = h/np.sin(th)
    zf = R*np.cos(th)
    for y0 in np.linspace(-h, h, 7):
        ax.plot([-2.2, 0.0], [y0, y0], color=IMAGING, lw=0.9)
        ax.plot([0.0, zf], [y0, 0.0], color=IMAGING, lw=0.9)
        # E field before the lens: along x (up in the drawing)
        ax.annotate("", xy=(-1.4, y0 + 0.17), xytext=(-1.4, y0 - 0.17),
                    arrowprops=dict(arrowstyle="-|>", color=LASER, lw=1.1, mutation_scale=8))
        # after the lens: perpendicular to the ray
        zm, ym = 0.45*zf, 0.55*y0
        d = np.array([zf, -y0])/np.hypot(zf, y0)
        e = np.array([d[1], -d[0]])*(-1)
        ax.annotate("", xy=(zm + 0.17*e[0], ym + 0.17*e[1]), xytext=(zm - 0.17*e[0], ym - 0.17*e[1]),
                    arrowprops=dict(arrowstyle="-|>", color=LASER, lw=1.1, mutation_scale=8))
    ax.plot([zf], [0], "o", color=IMAGING, ms=4)
    ax.plot([0.0, zf + 0.6], [0, 0], color="0.6", lw=0.6, ls="-.")
    # marginal angle
    arc = np.linspace(np.pi - th, np.pi, 30)
    ax.plot(zf + 0.6*np.cos(arc), 0.6*np.sin(arc), color="0.3", lw=0.8)
    label(ax, zf - 0.75, 0.22, "θ", fontsize=10)
    label(ax, -1.4, h + 0.5, "E along x", fontsize=9, color=LASER)
    label(ax, 0.9*zf, h + 0.5, r"E $\perp$ k: tilted rays carry E$_z$", fontsize=9, color=LASER, ha="left")
    # decomposition of the marginal field
    z0, y0 = zf + 1.4, 0.2
    e = np.array([np.sin(th), np.cos(th)])
    arrow(ax, z0, y0, z0 + 0.9*e[0], y0 + 0.9*e[1], color=LASER, lw=1.6)
    arrow(ax, z0, y0, z0, y0 + 0.9*e[1], color="0.45", lw=1.0)
    arrow(ax, z0, y0, z0 + 0.9*e[0], y0, color="0.45", lw=1.0)
    ax.plot([z0 + 0.9*e[0]]*2, [y0, y0 + 0.9*e[1]], color="0.6", lw=0.6, ls=":")
    label(ax, z0 - 0.08, y0 + 0.45*e[1], "E$_x$", fontsize=9, ha="right")
    label(ax, z0 + 0.45*e[0], y0 - 0.15, "E$_z$", fontsize=9, va="top")
    label(ax, z0 + 0.45, y0 - 0.55, "marginal ray:\nE$_z$/E$_x$ = ±tan θ", fontsize=8.5, va="top")
    label(ax, 1.0, -h - 0.75, "NA = n sin θ$_{max}$; scalar optics fails when sin θ is not small",
          fontsize=9, va="top")
    _finish(ax, (-2.4, zf + 2.6), (-h - 1.2, h + 0.8), title)


def tilted_plane(ax, theta=35.0, title=None):
    """Sketch of propagation onto a tilted plane (notebook 102, tilted planes).
    The field is known on the plane z = 0; the observation plane passes
    through r0 = (0, 0, z0) and is rotated by R, here by theta about the y
    axis, with its own axes x_hat and normal n_hat. A plane wave with the
    wave vector k arrives with the transverse wave numbers of
    k_hat = R^T k, which are no longer on a uniform grid. The beam's
    footprint on the plane grows by 1/cos(theta), and the two halves of the
    plane see the beam at different distances.

    Parameters
    ----------
    ax : matplotlib Axes
    theta : number, optional
        Tilt in degrees.
    title : str, optional
    """

    th = np.deg2rad(theta)
    z0 = 4.0
    # source plane
    ax.plot([0, 0], [-1.6, 1.6], color="0.3", lw=1.6)
    label(ax, 0.0, -1.8, "source plane z = 0\nfield u(x, y, 0)", fontsize=9, va="top")
    # beam
    zz = np.linspace(0, 5.6, 50)
    w = 0.45*np.sqrt(1 + (zz/4.0)**2)
    band(ax, zz, w, zz, -w, color=LASER, alpha=0.18)
    ax.plot([0, 5.8], [0, 0], color="0.6", lw=0.6, ls="-.")
    label(ax, 5.9, 0.0, "z", fontsize=9, ha="left")
    # tilted plane
    L = 1.7
    xh = np.array([np.sin(th), np.cos(th)])          # in-plane axis (z, x components)
    nh = np.array([np.cos(th), -np.sin(th)])
    ax.plot([z0 - L*xh[0], z0 + L*xh[0]], [-L*xh[1], L*xh[1]], color=EDGE, lw=2.0)
    ax.plot([z0, z0], [-1.6, 1.6], color="0.6", lw=0.8, ls=":")
    label(ax, z0, -1.8, "parallel plane", fontsize=8, va="top", color="0.5")
    arrow(ax, z0, 0, z0 + 0.9*xh[0], 0.9*xh[1], color=EDGE, lw=1.3)
    label(ax, z0 + 0.9*xh[0] + 0.1, 0.9*xh[1], r"$\hat{x}$", fontsize=10, ha="left", color=EDGE)
    arrow(ax, z0, 0, z0 + 0.9*nh[0], 0.9*nh[1], color=EDGE, lw=1.3)
    label(ax, z0 + 0.9*nh[0] + 0.1, 0.9*nh[1] - 0.1, r"$\hat{n}$", fontsize=10, ha="left", color=EDGE)
    arc = np.linspace(np.pi/2 - th, np.pi/2, 20)
    ax.plot(z0 + 1.2*np.cos(arc), 1.2*np.sin(arc), color="0.3", lw=0.8)
    label(ax, z0 + 0.4, 1.4, "θ", fontsize=10)
    ax.plot([z0], [0], "o", color=EDGE, ms=4)
    label(ax, z0 + 0.15, -0.25, "r$_0$", fontsize=9, ha="left")
    label(ax, z0 + 1.4, -1.55, "tilted plane, axes R e$_x$, R e$_y$,\nnormal R e$_z$", fontsize=9,
          color=EDGE)
    # a plane wave
    arrow(ax, 0.6, 1.1, 1.8, 1.4, color=IMAGING, lw=1.3, text="k", text_pos=(1.3, 1.5),
          fontsize=10)
    label(ax, 2.2, 2.0, r"on the tilted plane: $\hat{k} = R^T k$, a non-uniform set of $(\hat{k}_x, \hat{k}_y)$",
          fontsize=9, color=IMAGING)
    _finish(ax, (-0.6, 6.3), (-2.5, 2.3), title)


def wpm_slices(ax, title=None):
    """Sketch of the wave propagation method
    (notebook 105, wave propagation method). The medium
    with the index n(x, z), here a lens shaped inclusion, is cut into thin
    slices dz. In each slice the field is decomposed into plane waves
    (an FFT), and each plane wave advances at each point x by the local
    k_z(x) = sqrt(n(x)^2 k0^2 - k_x^2). Inside the glass the phase advances
    faster, so the plane wave entering the slices leaves with a curved
    wavefront.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    yy = np.linspace(-1.2, 1.2, 80)
    th = 0.55*(1 - (yy/1.25)**2)
    ax.add_patch(mp.Polygon(np.c_[np.r_[2.0 - th, (2.0 + th)[::-1]], np.r_[yy, yy[::-1]]],
                            closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1.0, zorder=1))
    label(ax, 2.0, 1.55, "n(x, z)", fontsize=9, color=EDGE)
    zs = np.arange(0.4, 4.0, 0.3)
    for z in zs:
        ax.plot([z, z], [-1.5, 1.5], color="0.6", lw=0.6, ls=":")
    arrow(ax, 1.9, -1.75, 2.2, -1.75, color="0.3", lw=0.8, style="<|-|>")
    label(ax, 2.05, -1.9, "Δz", fontsize=9, va="top")
    # wavefronts: flat before, curved behind
    for z in (-0.2, 0.15):
        ax.plot([z, z], [-1.3, 1.3], color=IMAGING, lw=1.4)
    for dz in (0.0, 0.35, 0.7):
        ax.plot(4.0 + dz + 0.9*(yy/1.25)**2*0.6, yy, color=IMAGING, lw=1.4)
    arrow(ax, -0.9, 0, -0.35, 0, color=IMAGING, lw=1.2)
    label(ax, -0.1, -1.55, "plane wave", fontsize=9, color=IMAGING)
    label(ax, 4.7, -1.55, "curved wavefront", fontsize=9, color=IMAGING)
    # one slice explained
    label(ax, 5.9, 0.75, "in each slice:", fontsize=9, ha="left")
    label(ax, 5.9, 0.45, "Ũ(k$_x$) = FFT of the field\n"
          "U(x, z + Δz) = Σ Ũ(k$_x$) e$^{ik_x x}$ e$^{ik_z(x)Δz}$\n"
          "k$_z$(x) = √(n(x)²k$_0$² − k$_x$²)", fontsize=9, ha="left", va="top")
    _finish(ax, (-1.0, 9.6), (-2.2, 1.8), title)


def gaussian_beam(ax, title=None):
    """Sketch of a Gaussian beam (notebook 110, Gaussian beams): the beam radius
    w(z) = w0 sqrt(1 + (z/z_R)^2) with the waist w0 at z = 0 and the
    Rayleigh length z_R = pi w0^2/lambda, where the area has doubled; the
    wavefronts, flat at the waist, most curved at z = +-z_R, spherical in
    the far field; the divergence theta = lambda/(pi w0); and the Gouy phase
    psi(z) = arctan(z/z_R), which adds up to pi from one far field to the
    other.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    zR, w0 = 1.2, 0.45
    zz = np.linspace(-3.6, 3.6, 200)
    w = w0*np.sqrt(1 + (zz/zR)**2)
    band(ax, zz, w, zz, -w, color=LASER, alpha=0.2, lw=1.4)
    ax.plot([-3.8, 3.9], [0, 0], color="0.6", lw=0.6, ls="-.")
    label(ax, 4.0, 0.0, "z", fontsize=9, ha="left")
    # asymptotes
    for s in (1, -1):
        ax.plot([-3.6, 3.6], [-3.6*w0/zR*s, 3.6*w0/zR*s], color="0.5", lw=0.7, ls="--")
    # wavefronts
    for z in (-2.6, -1.2, 0.0, 1.2, 2.6):
        R = z*(1 + (zR/z)**2) if z else np.inf
        wz = w0*np.sqrt(1 + (z/zR)**2)
        y = np.linspace(-wz, wz, 40)
        zc = z - (y**2/(2*R) if np.isfinite(R) else 0*y)
        ax.plot(zc + (y**2/(2*R)*2 if np.isfinite(R) else 0*y), y, color=IMAGING, lw=1.1)
    # waist and Rayleigh length
    arrow(ax, 0.0, 0.0, 0.0, w0, color="0.2", lw=0.9, style="<|-|>")
    label(ax, 0.1, w0/2, "w$_0$", fontsize=9, ha="left")
    for z in (-zR, zR):
        ax.plot([z, z], [-1.4, -w0*np.sqrt(2) - 0.05], color="0.5", lw=0.6, ls=":")
    arrow(ax, 0.0, -1.3, zR, -1.3, color="0.2", lw=0.9, style="<|-|>")
    label(ax, zR/2, -1.45, "z$_R$ = πw$_0$²/λ", fontsize=9, va="top")
    label(ax, 3.0, 1.75, "θ = λ/(πw$_0$)", fontsize=9, color="0.4")
    label(ax, -2.6, 1.6, "w(z) = w$_0$√(1 + (z/z$_R$)²)", fontsize=9, color=LASER)
    label(ax, 0.0, 1.55, "wavefronts: flat at the waist,\nmost curved at ±z$_R$", fontsize=9,
          color=IMAGING)
    label(ax, 0.0, -2.0, "Gouy phase ψ(z) = arctan(z/z$_R$): π from far field to far field",
          fontsize=9, va="top")
    _finish(ax, (-3.9, 4.3), (-2.5, 2.1), title)


def layer_stack(ax, title=None):
    """Sketch of a thin film stack (notebook 201, layer stacks). Light from the
    ambient medium 0 meets layers j = 1, 2, 3 with the indices n_j and the
    thicknesses d_j on a substrate. Each interface splits the light; the
    partial waves reflected at all interfaces interfere, with the phase
    delta_j = k0 n_j d_j cos(theta_j) per pass through layer j. The transfer
    matrix method adds them all up and gives R, T and the absorptance
    A = 1 - R - T. A quarter wave layer (n_j d_j = lambda/4) sends back
    the reflections of its two faces in antiphase (anti-reflection) or, in
    a stack of alternating indices, all in phase (Bragg mirror).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    tops = [0.0, -0.5, -0.85, -1.45]
    cols = ["#e3eef8", "#b9d3ea", "#e3eef8"]
    for j in range(3):
        ax.add_patch(mp.Rectangle((-0.5, tops[j + 1]), 6.0, tops[j] - tops[j + 1], facecolor=cols[j],
                                  edgecolor=EDGE, lw=0.8))
        label(ax, 5.7, (tops[j] + tops[j + 1])/2, f"n$_{j + 1}$, d$_{j + 1}$", fontsize=9, ha="left")
    ax.add_patch(mp.Rectangle((-0.5, -2.3), 6.0, 0.85, facecolor="0.85", edgecolor=EDGE, lw=0.8))
    label(ax, 5.7, -1.85, "substrate", fontsize=9, ha="left")
    label(ax, 5.7, 0.4, "medium 0", fontsize=9, ha="left")
    # zig-zag ray through the stack
    t = np.tan(np.deg2rad(35))
    z, y = 0.0, 1.0
    zi = z + (y - 0)*t
    ax.plot([0.0, zi], [1.0, 0.0], color=IMAGING, lw=1.6)
    pts = [(zi, 0.0)]
    tt = [0.45, 0.6, 0.45]
    for k in range(3):
        z0, y0 = pts[-1]
        j = k % 3
        pts.append((z0 + (tops[j] - tops[j + 1])*tt[j], tops[j + 1]))
    # forward path
    zz, yy = zip(*pts)
    ax.plot(zz, yy, color=IMAGING, lw=1.3)
    ax.plot([zz[-1], zz[-1] + 0.85*0.4], [tops[3], -2.3], color=IMAGING, lw=1.1)
    # reflections from each interface go back up
    for k, (zk, yk) in enumerate(pts):
        zu, yu = zk, yk
        for j in range(k - 1, -1, -1):
            zn = zu + (tops[j] - tops[j + 1])*tt[j]
            ax.plot([zu, zn], [yu, tops[j]], color=STRAY, lw=0.9, alpha=0.8)
            zu, yu = zn, tops[j]
        ax.plot([zu, zu + 1.0*t*0.8], [0.0, 0.8], color=STRAY, lw=1.1 - 0.15*k, alpha=0.9)
    label(ax, 0.2, 1.2, "incident", fontsize=9, color=IMAGING, ha="left")
    label(ax, 3.3, 1.0, "partial reflections interfere: R", fontsize=9, color=STRAY)
    label(ax, 1.9, -2.5, "transmitted: T", fontsize=9, color=IMAGING, va="top")
    label(ax, 2.5, -3.0, "phase per pass δ$_j$ = k$_0$n$_j$d$_j$cos θ$_j$,   A = 1 − R − T", fontsize=9,
          va="top")
    _finish(ax, (-0.7, 7.0), (-3.4, 1.5), title)


def mask_models(ax, title=None):
    """Sketch of the four mask models of notebook 811 (mask models compared),
    a line of absorber on a mask blank, each with the transmission it
    assumes below. Kirchhoff: an infinitely thin absorber with the nominal
    transmission and phase, cut off sharply at the edge. Film: the same
    shape, but with the transmission of the real absorber film, which
    depends on the angle and the polarization. Boundary layer: the film
    model plus a strip of width w at each edge with its own complex
    transmission, fitted to rigorous results. RCWA: the absorber with its
    real thickness, Maxwell's equations solved for each source point; light
    is shadowed and diffracted at the walls.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    names = ["Kirchhoff", "film", "boundary layer", "RCWA"]
    for k, name in enumerate(names):
        z0 = 4.0*k
        ax.add_patch(mp.Rectangle((z0, 0.6), 3.2, 0.25, facecolor=GLASS, edgecolor=EDGE, lw=0.8))
        thick = 0.45 if k == 3 else 0.06
        col = "0.25" if k == 0 else "#7d6a55"
        ax.add_patch(mp.Rectangle((z0 + 1.0, 0.6 - thick), 1.2, thick, facecolor=col, edgecolor="0.2",
                                  lw=0.6))
        if k == 2:
            for ze in (z0 + 0.85, z0 + 2.2):
                ax.add_patch(mp.Rectangle((ze, 0.6 - thick), 0.15, thick, facecolor=LASER,
                                          edgecolor="none", alpha=0.8))
        label(ax, z0 + 1.6, 1.35, name, fontsize=10)
        # illumination
        for zi in (z0 + 0.4, z0 + 1.6, z0 + 2.8):
            ax.annotate("", xy=(zi + 0.1, 0.9), xytext=(zi - 0.1, 1.15),
                        arrowprops=dict(arrowstyle="-|>", color=ILLUMINATION, lw=0.9, mutation_scale=7))
        # transmission profile
        zz = np.linspace(z0, z0 + 3.2, 300)
        inside = (zz > z0 + 1.0) & (zz < z0 + 2.2)
        base = -0.4
        if k == 0:
            t = np.where(inside, 0.25, 1.0)
        elif k == 1:
            t = np.where(inside, 0.3, 1.0)
        elif k == 2:
            t = np.where(inside, 0.3, 1.0)
            edge = ((zz > z0 + 0.85) & (zz < z0 + 1.0)) | ((zz > z0 + 2.2) & (zz < z0 + 2.35))
            t = np.where(edge, 0.6, t)
        else:
            s = 0.08
            t = 1 - 0.72*(0.5*(np.tanh((zz - z0 - 1.0)/s) - np.tanh((zz - z0 - 2.2)/s)))
            t = t + 0.12*np.exp(-((zz - z0 - 0.75)/0.15)**2) + 0.12*np.exp(-((zz - z0 - 2.45)/0.15)**2)
        ax.plot([z0, z0 + 3.2], [base - 0.75, base - 0.75], color="0.6", lw=0.6)
        ax.plot(zz, base - 0.75 + 0.75*t, color=IMAGING, lw=1.3)
        sub = ["nominal t, sharp edge", "t(θ, pol.) of the film", "film + edge strips\nfitted to RCWA",
               "thick absorber,\nMaxwell per source point"][k]
        label(ax, z0 + 1.6, -1.4, sub, fontsize=8.5, va="top")
    label(ax, -0.3, -0.75, "|t|", fontsize=9, ha="right", color=IMAGING)
    _finish(ax, (-0.8, 15.5), (-2.2, 1.7), title)


def _hatched_box(ax, z, y, w, h, text=None, fontsize=8.5, color="#9aa7b3"):
    ax.add_patch(_patches().Rectangle((z, y), w, h, facecolor="#eef1f4", edgecolor=color, hatch="////",
                                      lw=0.8, zorder=1))
    if text:
        label(ax, z + w/2, y + h/2, text, fontsize=fontsize, color="0.3", zorder=4,
              bbox=dict(facecolor="white", edgecolor="none", pad=1.0))


def fdtd_cell(ax, kind="periodic", title=None):
    """Sketch of an FDTD simulation cell.

    kind="periodic": one period of a grating or mask
    (notebooks 222 (FDTD periodic structures) and 812 (FDTD mask for lithography)). Bloch-periodic
    boundaries on the left and right replace the neighbouring periods (one drawn dashed): a field leaving
    on one side comes back on the other with the phase exp(i k_x L). Absorbing layers (PML) at
    the top and bottom swallow the outgoing light. A line source launches the plane wave, a
    monitor above it collects the reflected orders and one below the structure the transmitted
    orders, k_m = k_x + 2 pi m/L.

    kind="scatterer": an isolated object, here a sphere
    (notebook 225, 3D FDTD and nanojet). The cell is closed by PML on all sides. The plane wave
    is injected on the surface of a total-field/scattered-field (TFSF) box: inside, the total
    field; outside, only the scattered field, which flux planes around the box collect.

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"periodic", "scatterer"}, optional
    title : str, optional
    """

    mp = _patches()
    if kind == "periodic":
        L, H, d = 2.4, 4.4, 0.45
        for s in (-1,):
            ax.add_patch(mp.Rectangle((s*L, 0), L, H, facecolor="none", edgecolor="0.7", lw=0.8, ls="--"))
            ax.add_patch(mp.Rectangle((s*L + 0.8, 1.7), 0.8, 0.5, facecolor="0.85", edgecolor="0.6", lw=0.6,
                                      ls="--"))
        label(ax, -L/2, H + 0.15, "neighbour period\n(not simulated)", fontsize=8, va="bottom", color="0.5")
        _hatched_box(ax, 0, H - d, L, d, "PML")
        _hatched_box(ax, 0, 0, L, d, "PML")
        ax.add_patch(mp.Rectangle((0, d), L, 1.25 - d, facecolor="#f3f8fc", edgecolor="none"))
        label(ax, L - 0.1, 0.9, "exit medium", fontsize=8, ha="right", color="0.4")
        ax.add_patch(mp.Rectangle((0.7, 1.7), 1.0, 0.5, facecolor="#7d6a55", edgecolor="0.2", lw=0.8))
        label(ax, 1.2, 1.95, "structure", fontsize=7.5, color="white")
        ax.add_patch(mp.Rectangle((0, 2.2), L, 1.7 - 0.0, facecolor=GLASS, edgecolor="none", alpha=0.5))
        ax.plot([0, L], [3.4, 3.4], color=LASER, lw=2.0)
        label(ax, L + 0.1, 3.4, "source line, e$^{ik_x x}$", fontsize=8.5, ha="left", color=LASER)
        for z in (0.5, 1.2, 1.9):
            arrow(ax, z, 3.35, z + 0.15, 2.65, color=LASER, lw=1.0)
        ax.plot([0, L], [3.75, 3.75], color=IMAGING, lw=1.4, ls="--")
        label(ax, L + 0.1, 3.75, "monitor: reflected orders", fontsize=8.5, ha="left", color=IMAGING)
        ax.plot([0, L], [1.35, 1.35], color=IMAGING, lw=1.4, ls="--")
        label(ax, L + 0.1, 1.35, "monitor: transmitted orders", fontsize=8.5, ha="left", color=IMAGING)
        for z in (0, L):
            ax.plot([z, z], [0, H], color=EMISSION, lw=2.2)
        arrow(ax, L - 0.05, 3.0, L + 0.6, 3.0, color=EMISSION, lw=1.0)
        arrow(ax, -0.6, 3.0, 0.05, 3.0, color=EMISSION, lw=1.0)
        label(ax, L/2, -0.25, "one period L, Bloch boundaries: F(x + L) = F(x) e$^{ik_x L}$", fontsize=9,
              va="top", color=EMISSION)
        _finish(ax, (-L - 0.1, L + 2.9), (-0.7, H + 0.8), title)
    elif kind == "scatterer":
        W, d = 4.4, 0.45
        _hatched_box(ax, 0, 0, W, W)
        ax.add_patch(mp.Rectangle((d, d), W - 2*d, W - 2*d, facecolor="white", edgecolor="none", zorder=1))
        label(ax, W/2, W - d/2, "PML on all sides", fontsize=8.5, color="0.3")
        ax.add_patch(mp.Rectangle((0.9, 0.9), W - 1.8, W - 1.8, facecolor="none", edgecolor=IMAGING, lw=1.3,
                                  ls="--", zorder=3))
        label(ax, W/2, 0.7, "flux planes: scattered power", fontsize=8, color=IMAGING)
        ax.add_patch(mp.Rectangle((1.35, 1.35), W - 2.7, W - 2.7, facecolor="#fbeeec", edgecolor=LASER, lw=1.4,
                                  zorder=2))
        label(ax, W/2, 1.5, "TFSF box: total field", fontsize=8, color=LASER)
        ax.add_patch(mp.Circle((W/2, W/2 + 0.1), 0.45, facecolor=GLASS, edgecolor=EDGE, lw=1.2, zorder=4))
        ax.plot([d, W - d], [W/2 + 0.1]*2, color="0.6", lw=0.6, ls="-.", zorder=3)
        for s_ in (1, -1):
            ax.plot([W/2 + 0.45, W/2 + 1.0], [W/2 + 0.1 + s_*0.3, W/2 + 0.1 + s_*0.06], color=LASER, lw=0.9,
                    zorder=3)
        for y in (1.75, 2.3, 2.85):
            arrow(ax, 1.4, y, 1.75, y, color=LASER, lw=1.0)
        label(ax, W + 0.15, 2.6, "plane wave injected on the\nTFSF surface, travelling along +z;\n"
              "outside the box only the\nscattered field remains", fontsize=8.5, ha="left")
        label(ax, W + 0.15, 1.4, "sphere: compare with Mie", fontsize=8.5, ha="left", color=EDGE)
        _finish(ax, (-0.2, W + 3.4), (-0.3, W + 0.3), title)
    else:
        raise ValueError("kind must be 'periodic' or 'scatterer'")


# names from the other parts, imported at the end: the parts import each other
# and use these names only when their functions are called
from ._foundations import (  # noqa: E402
    _mirror_arc,
)
from ._instruments import (  # noqa: E402
    LASER,
    REFERENCE,
    STAR,
    STAR2,
    _fringe_curve,
    arrow,
    band,
    laser,
)
from ._reviews import (  # noqa: E402
    CLADDING,
    FIBRE_EDGE,
    _SPECTRUM,
)
