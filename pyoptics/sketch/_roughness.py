"""Sketches of roughness metrology (notebook 514, roughness metrology): the
instruments, the band each of them sees, the tip of a scanning probe and a
profile across an areal map. See pyoptics.sketch."""

import numpy as np

from ._primitives import EDGE, GLASS, ILLUMINATION, IMAGING, METAL, STRAY, _finish, _patches, label
from ._instruments import arrow, beam_splitter, rotated_lens


def _rough(x, seed, scales=((1.0, 0.18), (0.25, 0.06), (0.06, 0.02))):
    """A smooth random profile with components at several scales
    (correlation length, amplitude), deterministic for a seed."""

    rng = np.random.default_rng(seed)
    out = np.zeros_like(x)
    for corr, amp in scales:
        n = max(int((x[-1] - x[0])/corr*4), 8)
        knots = np.linspace(x[0] - corr, x[-1] + corr, n)
        vals = rng.standard_normal(n)
        y = np.interp(x, knots, vals)
        # smooth the piecewise linear curve over about one correlation length
        k = max(int(corr/(x[1] - x[0])/2), 1)
        y = np.convolve(np.pad(y, k, mode="edge"), np.ones(2*k + 1)/(2*k + 1), mode="same")[k:-k]
        out += amp*y/np.std(y)
    return out


def _surface(ax, x0, x1, y0, seed=1, amp=1.0, depth=0.35, color="0.82"):
    x = np.linspace(x0, x1, 400)
    h = y0 + amp*_rough(x - x0, seed, ((0.6, 0.05), (0.15, 0.025), (0.04, 0.01)))
    ax.fill_between(x, y0 - depth, h, color=color, lw=0)
    ax.plot(x, h, color="0.3", lw=0.9)
    return x, h


def roughness_instruments(ax, title=None):
    """Sketch of four instruments that measure roughness (notebook 514,
    roughness metrology), not to scale.

    From left to right: a white light interferometer with a Mirau objective
    (field of view and NA set its band), an atomic force microscope (a tip
    on a cantilever whose deflection a laser reads on a quadrant diode; scan
    size, pixels and tip), a stylus profilometer (a diamond tip of a few
    micrometres dragged along a line), and a scatterometer (the BSDF on a
    goniometer arc, or all the scatter collected by a hemisphere for the
    TIS; the angles set the band through the grating equation).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()

    # 1: white light interferometer with a Mirau objective
    z0 = 0.0
    ax.add_patch(mpatches.Rectangle((z0 - 0.45, 3.55), 0.9, 0.28, facecolor="0.35"))
    label(ax, z0, 4.05, "camera", fontsize=8)
    rotated_lens(ax, z0, 3.05, 0.5)
    beam_splitter(ax, z0, 2.4, 0.6, orientation="\\")
    ax.add_patch(mpatches.Rectangle((z0 - 1.75, 2.25), 0.45, 0.3, facecolor="#fde9b8",
                                    edgecolor="0.3", lw=0.8))
    label(ax, z0 - 1.52, 2.75, "LED", fontsize=8)
    ax.plot([z0 - 1.3, z0], [2.4, 2.4], color=ILLUMINATION, lw=1.0)
    ax.add_patch(mpatches.FancyBboxPatch((z0 - 0.7, 0.75), 1.4, 1.15, boxstyle="round,pad=0.04",
                                         facecolor="0.93", edgecolor="0.4", lw=0.8))
    rotated_lens(ax, z0, 1.6, 0.6)
    ax.plot([z0 - 0.6, z0 + 0.6], [1.0, 1.0], color="#9fc5e0", lw=2.2)        # beam splitter plate
    ax.plot([z0 - 0.1, z0 + 0.1], [1.33, 1.33], color="0.2", lw=3)              # reference spot
    for s in (-1, 1):
        ax.plot([z0 + s*0.5, z0 + s*0.08, z0 + s*0.0], [1.6, 1.0, 0.42], color=ILLUMINATION, lw=0.9)
    arrow(ax, z0 + 0.95, 1.0, z0 + 0.95, 1.8, style="<|-|>", color="0.3")
    label(ax, z0 + 1.08, 1.4, "scan z", fontsize=8, ha="left")
    _surface(ax, z0 - 1.2, z0 + 1.2, 0.35, seed=2)
    arrow(ax, z0 - 1.2, -0.25, z0 + 1.2, -0.25, style="<|-|>", color="0.3")
    label(ax, z0, -0.45, "field of view: longest period", fontsize=8)
    label(ax, z0, -0.75, "NA, pixel: shortest period", fontsize=8)
    label(ax, z0, 4.5, "white light interferometer", fontsize=9, fontweight="bold")

    # 2: atomic force microscope
    z1 = 4.3
    x, h = _surface(ax, z1 - 1.3, z1 + 1.3, 0.35, seed=5)
    tip_x = z1 + 0.1
    tip_y = np.interp(tip_x, x, h) + 0.02
    ax.add_patch(mpatches.Polygon([[tip_x, tip_y], [tip_x - 0.12, tip_y + 0.45],
                                   [tip_x + 0.12, tip_y + 0.45]], closed=True,
                                  facecolor=METAL, edgecolor="0.3", lw=0.8))
    ax.plot([tip_x - 0.1, z1 + 1.3], [tip_y + 0.5, tip_y + 0.62], color="0.3", lw=3)  # cantilever
    ax.add_patch(mpatches.Rectangle((z1 + 1.15, tip_y + 0.5), 0.5, 0.35, facecolor="0.55"))
    # laser and quadrant diode
    spot = np.array([tip_x + 0.25, tip_y + 0.53])
    ax.plot([z1 - 0.9, spot[0]], [3.1, spot[1]], color=STRAY, lw=1.2)
    ax.plot([spot[0], z1 + 0.9], [spot[1], 3.1], color=STRAY, lw=1.2)
    ax.add_patch(mpatches.Rectangle((z1 - 1.25, 3.05), 0.6, 0.25, facecolor="0.3"))
    label(ax, z1 - 0.95, 3.5, "laser", fontsize=8)
    ax.add_patch(mpatches.Rectangle((z1 + 0.7, 3.05), 0.4, 0.4, facecolor="0.85", edgecolor="0.3"))
    ax.plot([z1 + 0.9, z1 + 0.9], [3.05, 3.45], color="0.3", lw=0.6)
    ax.plot([z1 + 0.7, z1 + 1.1], [3.25, 3.25], color="0.3", lw=0.6)
    label(ax, z1 + 0.9, 3.65, "quadrant diode", fontsize=8)
    label(ax, z1 + 1.4, tip_y + 1.05, "cantilever", fontsize=8)
    label(ax, tip_x - 0.5, tip_y + 0.3, "tip, R ≈ 10 nm", fontsize=8, ha="right")
    arrow(ax, z1 - 1.3, -0.25, z1 + 1.3, -0.25, style="<|-|>", color="0.3")
    label(ax, z1, -0.45, "scan size: longest period", fontsize=8)
    label(ax, z1, -0.75, "pixel, tip, noise: shortest", fontsize=8)
    label(ax, z1, 4.5, "atomic force microscope", fontsize=9, fontweight="bold")

    # 3: stylus profilometer
    z2 = 8.5
    x, h = _surface(ax, z2 - 1.3, z2 + 1.3, 0.35, seed=7)
    tip_x = z2 - 0.2
    tip_y = np.interp(tip_x, x, h) + 0.03
    r = 0.12
    ang = np.linspace(np.radians(210), np.radians(330), 30)
    cx, cy = tip_x, tip_y + r
    cone = np.r_[np.c_[cx + r*np.cos(ang), cy + r*np.sin(ang)],
                 [[cx + 0.35, cy + 0.6], [cx - 0.35, cy + 0.6]]]
    ax.add_patch(mpatches.Polygon(cone, closed=True, facecolor="#cfe3f2", edgecolor="0.3", lw=0.8))
    ax.plot([cx, cx], [cy + 0.6, cy + 1.2], color="0.3", lw=2)
    ax.plot([cx - 0.05, z2 + 1.4], [cy + 1.2, cy + 1.2], color="0.3", lw=3)
    ax.plot([z2 + 0.6], [cy + 1.2], "o", color="0.2", ms=6)
    label(ax, z2 + 0.6, cy + 1.45, "pivot, transducer", fontsize=8)
    label(ax, cx - 0.45, cy + 0.2, "diamond, R = 2 µm", fontsize=8, ha="right")
    arrow(ax, z2 + 0.3, cy + 0.85, z2 + 1.1, cy + 0.85, color="0.3", text="drag along x",
          text_pos=(z2 + 0.7, cy + 1.0))
    arrow(ax, z2 - 1.3, -0.25, z2 + 1.3, -0.25, style="<|-|>", color="0.3")
    label(ax, z2, -0.45, "λc filter: longest period", fontsize=8)
    label(ax, z2, -0.75, "tip, λs filter: shortest", fontsize=8)
    label(ax, z2, 4.5, "stylus profilometer", fontsize=9, fontweight="bold")

    # 4: scatterometer: goniometer arc (ARS) and hemisphere (TIS)
    z3 = 12.9
    _surface(ax, z3 - 1.3, z3 + 1.3, 0.35, seed=9, amp=0.5)
    R = 1.6
    a = np.linspace(0, np.pi, 100)
    ax.plot(z3 + R*np.cos(a), 0.37 + R*np.sin(a), color="0.55", lw=1.0, ls="--")
    ti = np.radians(15)
    p0 = np.array([z3, 0.37])
    arrow(ax, *(p0 + 1.9*np.array([-np.sin(ti), np.cos(ti)])), *p0, color=ILLUMINATION, lw=1.8)
    arrow(ax, *p0, *(p0 + 1.9*np.array([np.sin(ti), np.cos(ti)])), color=ILLUMINATION, lw=1.6)
    for ts in np.radians([-70, -40, 35, 50, 70]):
        arrow(ax, *p0, *(p0 + 1.15*np.array([np.sin(ts), np.cos(ts)])), color=IMAGING, lw=0.8)
    ts = np.radians(55)
    det = p0 + R*np.array([np.sin(ts), np.cos(ts)])
    ax.add_patch(mpatches.Rectangle((det[0] - 0.12, det[1] - 0.12), 0.24, 0.24, angle=0,
                                    facecolor="0.3"))
    label(ax, det[0] + 0.25, det[1] + 0.2, "detector on\nan arc: BSDF(θs)", fontsize=8, ha="left")
    label(ax, z3 - 1.2, 2.25, "hemisphere: TIS", fontsize=8, color="0.45")
    label(ax, z3 + 0.75, 2.4, "specular", fontsize=8)
    label(ax, z3, -0.45, "f = sin θs / λ:", fontsize=8)
    label(ax, z3, -0.75, "angles set the band", fontsize=8)
    label(ax, z3, 4.5, "scatterometer", fontsize=9, fontweight="bold")
    _finish(ax, (-2.0, 15.0), (-1.0, 4.8), title)


def bandlimited_roughness(ax, title=None):
    """Sketch of why instruments disagree (notebook 514, roughness
    metrology), not to scale.

    Top: a long profile with roughness on several scales, as an instrument
    with a large field and coarse resolution sees it (a smooth curve
    through the long periods). A box marks a short section that is shown
    magnified below, as an instrument with a small field and fine
    resolution sees it: the long periods are gone (they are tilt or form in
    this window, and are removed), the fine ones appear. Each reports the
    RMS of what it sees.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    x = np.linspace(0, 12, 4000)
    scales = ((2.0, 0.45), (0.5, 0.15), (0.12, 0.06), (0.03, 0.025))
    h = _rough(x, 11, scales)
    k = 60
    smooth = np.convolve(np.pad(h, k, mode="edge"), np.ones(2*k + 1)/(2*k + 1), mode="same")[k:-k]
    y_top = 3.0
    ax.plot(x, y_top + h, color="0.75", lw=0.8)
    ax.plot(x, y_top + smooth, color=ILLUMINATION, lw=2.0)
    label(ax, 12.2, y_top + 0.5, "large field,\ncoarse resolution:\nsees the long periods",
          fontsize=8, ha="left", color=ILLUMINATION)
    # zoom window
    x0, x1 = 5.0, 6.5
    sel = (x >= x0) & (x <= x1)
    lo, hi = (y_top + h[sel]).min() - 0.08, (y_top + h[sel]).max() + 0.08
    ax.add_patch(mpatches.Rectangle((x0, lo), x1 - x0, hi - lo, fill=False, edgecolor="0.2", lw=1.0))
    # magnified section, tilt removed
    xs = x[sel]
    hs = (h - smooth)[sel]                        # the long periods are form in this window
    xm = (xs - x0)/(x1 - x0)*12
    ym = 0.6 + hs/np.ptp(hs)*1.4
    ax.plot(xm, ym, color=IMAGING, lw=1.3)
    ax.plot([x0, 0], [lo, ym.max() + 0.1], color="0.6", lw=0.7, ls=":")
    ax.plot([x1, 12], [lo, ym.max() + 0.1], color="0.6", lw=0.7, ls=":")
    label(ax, 12.2, 0.6, "small field,\nfine resolution:\nsees the short periods\n(form removed, magnified)",
          fontsize=8, ha="left", color=IMAGING)
    label(ax, 6.0, -0.6, "same surface, two bands of spatial frequency, two different RMS values",
          fontsize=9)
    _finish(ax, (-0.3, 15.5), (-0.9, max(hi, (y_top + h).max()) + 0.2), title)


def tip_dilation_geometry(ax, title=None):
    """Sketch of the image of a scanning probe (notebook 514, roughness
    metrology), not to scale.

    A tip (a sphere of radius R on a cone of half angle alpha) is drawn at
    several positions over a profile with a wide valley, a narrow pit and a
    sharp peak; the path of its apex is the dilation of the profile by the
    tip: peaks are broadened, valleys narrower than the tip are bridged.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    x = np.linspace(0, 10, 2001)
    z = 0.25*np.sin(2*np.pi*x/5.0)
    z -= 0.9*np.clip(1 - np.abs(x - 3.6)/0.25, 0, None)           # narrow pit
    z += 0.7*np.clip(1 - np.abs(x - 7.0)/0.35, 0, None)           # sharp peak
    z -= 0.5*np.exp(-((x - 1.3)/0.6)**2)                          # wide valley
    R, half = 0.3, np.radians(25)
    dx = x[1] - x[0]
    r = np.arange(0, 3.0, dx)
    rs = R*np.cos(half)
    t = np.where(r <= rs, R - np.sqrt(np.clip(R**2 - r**2, 0, None)),
                 R - np.sqrt(R**2 - rs**2) + (r - rs)/np.tan(half))
    img = z.copy()
    for i in range(1, len(r)):
        img[:-i] = np.maximum(img[:-i], z[i:] - t[i])
        img[i:] = np.maximum(img[i:], z[:-i] - t[i])
    ax.fill_between(x, -1.75, z, color="0.85", lw=0)
    ax.plot(x, z, color="0.3", lw=1.0)
    ax.plot(x, img, color=STRAY, lw=2.0)

    def tip(xc):
        yc = np.interp(xc, x, img)
        a = np.linspace(-np.pi/2 - (np.pi/2 - half), -np.pi/2 + (np.pi/2 - half), 40)
        cx, cy = xc, yc + R
        top = 1.2
        pts = np.r_[np.c_[cx + R*np.cos(a), cy + R*np.sin(a)],
                    [[cx + rs + top*np.tan(half), cy + top], [cx - rs - top*np.tan(half), cy + top]]]
        ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=0.8,
                                      alpha=0.7, zorder=4))
        ax.plot([xc], [yc], "o", color=STRAY, ms=3, zorder=5)

    for xc in (1.3, 3.6, 7.0, 8.9):
        tip(xc)
    label(ax, 3.6, -1.45, "narrow pit: bridged", fontsize=8)
    label(ax, 7.0, -0.55, "sharp peak:\nbroadened", fontsize=8)
    label(ax, 1.3, -1.25, "wide valley:\nfollowed", fontsize=8)
    label(ax, 10.2, np.interp(9.8, x, img) + 0.1, "image (path of the apex)", fontsize=8,
          ha="left", color=STRAY)
    label(ax, 10.2, np.interp(9.8, x, z) - 0.25, "surface", fontsize=8, ha="left", color="0.3")
    label(ax, 8.9, 1.55, "tip: sphere R\non a cone α", fontsize=8)
    _finish(ax, (-0.2, 13.0), (-1.75, 2.45), title)


def profile_across_map(ax, title=None):
    """Sketch of a profile taken across an areal map (notebook 514,
    roughness metrology), not to scale.

    The crests of one Fourier component of the surface (period Lambda)
    cross the line of the profile at the angle phi; along the profile the
    component has the longer period Lambda/cos(phi), and a profile filter
    treats it as that longer period. The 1D PSD at f_x collects all
    components with abs(f) >= f_x.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    L = 4.0
    ax.add_patch(mpatches.Rectangle((0, 0), L, L, facecolor="0.95", edgecolor="0.3", lw=1.0))
    phi = np.radians(60)
    period = 0.7
    n = np.array([np.cos(phi), np.sin(phi)])       # wave vector direction
    tdir = np.array([-n[1], n[0]])
    c = np.array([L/2, L/2])
    for k in range(-8, 9):
        p = c + k*period*n
        # clip to the square
        s = np.linspace(-6, 6, 400)
        pts = p[None, :] + s[:, None]*tdir[None, :]
        ok = (pts[:, 0] >= 0) & (pts[:, 0] <= L) & (pts[:, 1] >= 0) & (pts[:, 1] <= L)
        if ok.any():
            ax.plot(pts[ok, 0], pts[ok, 1], color=IMAGING, lw=0.9, alpha=0.8)
    y_p = 1.2
    ax.plot([0, L], [y_p, y_p], color=STRAY, lw=2.2)
    label(ax, L + 0.1, y_p, "profile", fontsize=8, ha="left", color=STRAY)
    arrow(ax, c[0], c[1], c[0] + period*n[0], c[1] + period*n[1], color="0.1", lw=1.2,
          style="<|-|>")
    label(ax, c[0] + 0.05, c[1] + 0.45, "Λ", fontsize=10)
    # period along the profile
    x0 = 0.6
    arrow(ax, x0, y_p - 0.3, x0 + period/np.cos(phi), y_p - 0.3, style="<|-|>", color=STRAY)
    label(ax, x0 + period/np.cos(phi)/2, y_p - 0.55, "Λ / cos φ", fontsize=9, color=STRAY)
    a = np.linspace(0, phi, 30)
    label(ax, L/2, L + 0.3, "crests of one Fourier component", fontsize=8, color=IMAGING)
    ax.plot([c[0], c[0] + 0.6], [c[1], c[1]], color="0.3", lw=0.8)
    ax.plot(c[0] + 0.45*np.cos(a), c[1] + 0.45*np.sin(a), color="0.3", lw=0.8)
    label(ax, c[0] + 0.62*np.cos(phi/2), c[1] + 0.62*np.sin(phi/2) - 0.05, "φ", fontsize=9)
    label(ax, L/2, -0.4, "along the profile every component looks longer", fontsize=8)
    _finish(ax, (-0.3, 5.3), (-0.7, L + 0.5), title)
