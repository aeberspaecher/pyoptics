"""Sketches of lens design classics, 3D sensing and LiDAR, lithography and local plane interfaces. See pyoptics.sketch."""

import numpy as np

from ..geometry import refract
from ._instruments import LASER
from ._primitives import (
    EDGE,
    EMISSION,
    GLASS,
    ILLUMINATION,
    IMAGING,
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
    stop,
)


# ----------------------------------------------------------------------------
# lens design classics: zoom lenses, Q aspheres, progressive spectacle lenses
# ----------------------------------------------------------------------------

def _negative_lens(ax, z, h, thickness=None, color=GLASS, edgecolor=EDGE, zorder=3):
    """Draw a thin biconcave lens of half height h at z."""

    mpatches = _patches()
    t = 0.22*h if thickness is None else thickness
    yy = np.linspace(-h, h, 41)
    bulge = t/2*(0.25 + (yy/h)**2)
    pts = np.r_[np.c_[z + bulge, yy], np.c_[z - bulge[::-1], yy[::-1]]]
    patch = mpatches.Polygon(pts, closed=True, facecolor=color, edgecolor=edgecolor, lw=1,
                             zorder=zorder)
    ax.add_patch(patch)
    return patch


def zoom_cams(ax, positions=(20.0, 30.0, 36.5), title=None):
    """Mechanically compensated afocal zoom of four thin groups at three
    zoom positions, with the cam paths of variator and compensator.

    The groups (f = 60, -12, 30, 40 layout units) come from
    `zoom.four_group_zoom()`: the variator (group 2) moves linearly, the
    compensator (group 3) follows the curved cam that keeps the beam
    behind it collimated, so the prime lens (group 4) always focuses into
    the same image plane.

    Parameters
    ----------
    ax : matplotlib Axes
    positions : three numbers, optional
        Variator positions (layout units) of the three rows.
    title : str, optional
    """

    from ..zoom import four_group_zoom

    f1, f2, f3, f4, z4 = 60.0, -12.0, 30.0, 40.0, 110.0
    s = 0.05                     # layout units -> drawing units
    row = 2.0                    # vertical distance of the rows
    h = 0.55
    z2_cam = np.linspace(positions[0], positions[-1], 60)
    four_group_zoom(f1, f2, f3, f4, z2_cam, z4=z4)[0]
    names = ("wide", "middle", "tele")
    rows = []
    for k, z2 in enumerate(positions):
        y0 = -k*row
        z3, efl, zi = [v[0] for v in four_group_zoom(f1, f2, f3, f4, [z2], z4=z4)]
        rows.append((z2, z3))
        ax.axhline(y0, color="0.75", lw=0.6, zorder=1)
        lens(ax, 0.0, h, text=None)
        _negative_lens(ax, s*z2, 0.8*h)
        lens(ax, s*z3, 0.8*h)
        lens(ax, s*z4, 0.8*h)
        for p in ax.patches[-4:]:
            p.set_xy(p.get_xy() + np.array([0.0, y0]))
        # marginal ray of an axial beam (height 0.4) in units of the layout
        L = [(0.0, f1), (z2, f2), (z3, f3), (z4, f4)]
        zz, yy = paraxial_ray(L, -12.0, 0.35/s*0.5, 0.0, zi + 10)
        ax.plot(s*zz, y0 + s*yy*0.8, color=IMAGING, lw=1.0, zorder=2)
        ax.plot(s*zz, y0 - s*yy*0.8, color=IMAGING, lw=1.0, zorder=2)
        label(ax, -1.0, y0, "{}\nf = {:.0f}".format(names[k], efl), fontsize=8, ha="right")
        plane(ax, s*zi, 0.35)
        ax.plot([s*zi, s*zi], [y0 - 0.35, y0 + 0.35], color="0.3", lw=1.5)
    # cam paths
    ys = -np.arange(len(positions))*row
    ax.plot([s*r[0] for r in rows], ys, color="#d6604d", ls="--", lw=1.0, zorder=1)
    zcam = np.interp(np.linspace(0, len(positions) - 1, 60), np.arange(len(positions)),
                     np.arange(len(positions)))
    z2c = np.interp(zcam, np.arange(len(positions)), positions)
    z3c = four_group_zoom(f1, f2, f3, f4, z2c, z4=z4)[0]
    ax.plot(s*z3c, -zcam*row, color="#5aa469", ls="--", lw=1.0, zorder=1)
    y_top = 0.95
    label(ax, 0.2, y_top, "G1 (fixed,\nfocusing)", fontsize=8, va="bottom", ha="right")
    label(ax, s*positions[0] - 0.1, y_top, "G2\nvariator", fontsize=8, va="bottom",
          color="#d6604d", ha="right")
    label(ax, s*rows[0][1] + 0.1, y_top, "G3\ncompensator", fontsize=8, va="bottom",
          color="#5aa469", ha="left")
    label(ax, s*z4, y_top, "G4 (fixed)", fontsize=8, va="bottom")
    label(ax, s*(z4 + f4), y_top, "image", fontsize=8, va="bottom")
    _finish(ax, (-2.2, s*(z4 + f4) + 0.8), (-(len(positions) - 1)*row - 1.0, 1.6), title)


def qbfs_geometry(ax, title=None):
    """A strong asphere, its best fit sphere through vertex and rim and the
    departure measured along the normal of the sphere (Forbes' Q-bfs).

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    r = np.linspace(-1.0, 1.0, 301)
    c_bfs = 0.75
    u2 = r**2
    dep = 0.55*u2*(1 - u2)*(1 - 1.4*u2)
    zs = c_bfs*u2/(1 + np.sqrt(1 - c_bfs**2*u2))
    # departure along the sphere normal
    n_r = -c_bfs*r
    n_z = np.sqrt(1 - c_bfs**2*u2)
    za, ra = zs + dep*n_z, r + dep*n_r
    ax.plot(zs, r, color="0.55", ls="--", lw=1.2)
    ax.plot(za, ra, color=EDGE, lw=2.2)
    for rr in (-0.75, -0.55, -0.35, 0.3, 0.45, 0.6, 0.75):
        k = np.argmin(np.abs(r - rr))
        arrow(ax, zs[k], r[k], za[k], ra[k], color="#d6604d", lw=1.0)
    label(ax, zs[-1] + 0.05, 1.07, "rim: sphere and asphere meet (u = 1)", fontsize=8, ha="left")
    label(ax, -0.08, 0.0, "vertex (u = 0)", fontsize=8, ha="right")
    label(ax, 0.5, -0.95, "best fit sphere $c_\\mathrm{bfs}$", fontsize=8, color="0.4",
          ha="left")
    label(ax, 0.32, 0.42, "departure along\nthe normal", fontsize=8, color="#d6604d", ha="left")
    label(ax, -0.12, -0.62, "asphere", fontsize=8, color=EDGE, ha="right")
    ax.plot([0, 0], [-1.1, 1.1], color="0.8", lw=0.6)
    ax.plot([-0.2, 0.9], [0, 0], color="0.6", lw=0.6, ls="-.")
    label(ax, 0.9, 0.06, "z", fontsize=8)
    label(ax, 0.03, 1.12, "r", fontsize=8)
    _finish(ax, (-0.6, 1.5), (-1.25, 1.3), title)


def progressive_lens_layout(ax, view="front", title=None):
    """A progressive addition spectacle lens.

    Parameters
    ----------
    ax : matplotlib Axes
    view : {"front", "side"}, optional
        "front": the zones on the lens (distance zone, corridor, near zone,
        astigmatic flanks; fitting cross and prism reference point).
        "side": the eye turning about its centre of rotation behind the
        lens, looking straight ahead into the distance zone and down
        through the corridor to a page at 40 cm.
    title : str, optional
    """

    mpatches = _patches()
    if view == "front":
        R = 1.0
        ax.add_patch(mpatches.Ellipse((0, 0), 2.6*R, 2.0*R, facecolor="#f4f8fb",
                                      edgecolor=EDGE, lw=1.5, zorder=1))
        th = np.linspace(0, np.pi, 60)
        ax.fill_between(1.25*np.cos(th), 0.08 + 0.05*np.sin(th), 0.08 + 0.92*np.sin(th),
                        color="#cfe3f3", zorder=2)
        label(ax, 0.0, 0.5, "distance zone", fontsize=9)
        # corridor
        yy = np.linspace(-0.62, 0.1, 40)
        w = 0.06 + 0.02*(yy - 0.1)**2
        ax.fill_betweenx(yy, -w, w, color="#9fc5e0", zorder=2)
        label(ax, 0.17, -0.25, "corridor", fontsize=8, ha="left")
        ax.add_patch(mpatches.Ellipse((-0.1, -0.72), 0.55, 0.28, facecolor="#9fc5e0",
                                      edgecolor="none", zorder=2))
        label(ax, -0.1, -0.72, "near", fontsize=8)
        # schematic iso-astigmatism lines: zero along the corridor, growing
        # sideways in proportion to the power gradient (Minkwitz)
        X, Y = np.meshgrid(np.linspace(-1.3, 1.3, 261), np.linspace(-1.0, 0.1, 111))
        grad = np.exp(-((Y + 0.3)/0.3)**2) + 0.4*np.exp(-((Y + 0.75)/0.25)**2)
        A = 2.2*np.abs(X)*grad*(1 + 0.6*np.abs(X))
        A[(X/1.3)**2 + Y**2 > 0.98] = np.nan
        ax.contour(X, Y, A, levels=[0.5, 1.0, 1.5], colors="#d6604d", linewidths=0.8, zorder=3)
        for sgn in (-1, 1):
            label(ax, sgn*0.85, -0.55, "astigmatism", fontsize=8, color="#d6604d")
        ax.plot([-0.1, 0.1], [0.15, 0.15], color="0.2", lw=1)
        ax.plot([0, 0], [0.05, 0.25], color="0.2", lw=1)
        label(ax, 0.3, 0.2, "fitting cross", fontsize=7, ha="left")
        _finish(ax, (-1.5, 1.5), (-1.15, 1.15), title)
        return
    if view != "side":
        raise ValueError("view must be 'front' or 'side'")
    # side view: lens at z = 0, eye's centre of rotation at z = 2.5 (27 mm scaled)
    zc = 2.6
    t = np.linspace(-1.1, 1.1, 50)
    ax.plot(0.12*t**2, t, color=EDGE, lw=2)
    ax.plot(0.12*t**2 + 0.12, t, color=EDGE, lw=2)
    ax.add_patch(mpatches.Circle((zc, 0.0), 1.15, facecolor="white", edgecolor="0.4", lw=1.2,
                                 zorder=1))
    ax.plot([zc], [0], "k+", ms=6)
    label(ax, zc + 0.15, 0.25, "centre of\nrotation", fontsize=7, ha="left", va="bottom")
    for ang, text in ((0.0, "distance: straight ahead"), (-0.42, "near: 40 cm, eye turned down")):
        d = np.array([-np.cos(ang), np.sin(ang)])
        p_lens = np.array([zc, 0]) + d*(zc/np.cos(ang))
        ax.plot([zc, p_lens[0]], [0, p_lens[1]], color=IMAGING, lw=1.0)
        q = p_lens + d*2.2
        ax.plot([p_lens[0], q[0]], [p_lens[1], q[1]], color=IMAGING, lw=1.0, ls="--")
        label(ax, q[0] - 0.05, q[1] + (0.15 if ang == 0 else -0.12), text, fontsize=8, ha="right")
        # pupil
        e = np.array([zc, 0]) + d*1.1
        nn = np.array([-d[1], d[0]])*0.22
        ax.plot([e[0] - nn[0], e[0] + nn[0]], [e[1] - nn[1], e[1] + nn[1]], color="0.2", lw=2.5)
    label(ax, 0.06, 1.25, "progressive surface\n(front)", fontsize=8)
    ax.annotate("", xy=(0.0, -1.35), xytext=(zc, -1.35),
                arrowprops=dict(arrowstyle="<->", color="0.4", lw=0.8))
    label(ax, zc/2, -1.5, "≈ 27 mm (vertex distance + 13.5 mm)", fontsize=7)
    _finish(ax, (-4.6, 4.0), (-1.9, 1.6), title)


# --------------------------------------------------------------------------
# 3D sensing and LiDAR (notebooks 930, time-of-flight LiDAR, to 133, triangulation and
# structured light)
# --------------------------------------------------------------------------

NIR = "#b2182b"
LO_COLOR = "#2a7ab9"


def _lidar_box(ax, z, y, w, h, text, color="0.92", fontsize=8):
    ax.add_patch(_patches().FancyBboxPatch((z, y - h/2), w, h, boxstyle="round,pad=0.05",
                                           facecolor=color, edgecolor="0.3", lw=0.9, zorder=4))
    label(ax, z + w/2, y, text, fontsize=fontsize, zorder=5)


def _pulse(ax, z, y, width=0.5, height=0.35, color=NIR, sigma=0.06):
    t = np.linspace(-width/2, width/2, 80)
    ax.plot(z + t, y + height*np.exp(-t**2/(2*sigma**2)), color=color, lw=1.2)


def lidar_layout(ax, kind="tof", title=None):
    """Sketch of a LiDAR (notebooks 930, time-of-flight LiDAR, and 931,
    FMCW LiDAR).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"tof", "fmcw"}, optional
        "tof": a pulsed laser and a scanner send a pulse to a Lambertian
        target in sunlight; the echo passes a lens, a narrow band filter
        and reaches an APD or SPAD, whose timing gives the range. "fmcw":
        a chirped narrow line laser is split into the transmitted beam and
        the local oscillator; the echo and the LO beat on a balanced
        receiver, and the beat frequency gives range and Doppler.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "tof":
        _lidar_box(ax, 0.0, 1.6, 1.4, 0.6, "pulsed laser\n905 / 1550 nm", "#fde2d6")
        mirror(ax, 2.2, 1.6, 0.6, np.pi/4 + 0.15)
        label(ax, 2.2, 2.2, "scanner", fontsize=8)
        arrow(ax, 1.45, 1.6, 2.1, 1.6, color=NIR, lw=1.4)
        _pulse(ax, 1.75, 1.75, 0.3, 0.25, sigma=0.04)
        # outgoing beam to target
        ax.plot([2.2, 8.0], [1.6, 1.05], color=NIR, lw=1.4)
        ax.add_patch(mpatches.Rectangle((8.0, -0.3), 0.25, 2.2, facecolor="#d8cfc4",
                                        edgecolor="0.4", lw=0.9))
        label(ax, 8.12, -0.55, "Lambertian target\nreflectivity ρ, range R", fontsize=8,
              va="top")
        # scattered light
        for a in np.radians(np.linspace(110, 250, 8)):
            ax.plot([8.0, 8.0 + 0.6*np.cos(a)], [1.05, 1.05 + 0.6*np.sin(a)], color=NIR, lw=0.6,
                    alpha=0.7)
        band(ax, [8.0, 3.2], [1.05, 0.55], [8.0, 3.2], [1.05, -0.35], color=NIR, alpha=0.12)
        # sun
        ax.add_patch(mpatches.Circle((6.0, 3.0), 0.3, facecolor="#f6c945", edgecolor="#e0a000"))
        for a in np.linspace(0, 2*np.pi, 12, endpoint=False):
            ax.plot([6.0 + 0.38*np.cos(a), 6.0 + 0.52*np.cos(a)],
                    [3.0 + 0.38*np.sin(a), 3.0 + 0.52*np.sin(a)], color="#e0a000", lw=1)
        arrow(ax, 6.3, 2.7, 7.95, 1.4, color="#e0a000", lw=1.0)
        label(ax, 7.3, 2.6, "sunlight: background", fontsize=8, color="#b07800")
        # receiver
        lens(ax, 3.1, 0.5, text=None)
        ax.add_patch(mpatches.Rectangle((2.45, -0.35), 0.1, 0.9, facecolor="#b9d7a8",
                                        edgecolor="0.3", lw=0.8))
        label(ax, 2.5, 0.75, "filter Δλ", fontsize=8)
        label(ax, 3.1, -0.6, "aperture D", fontsize=8, va="top")
        ax.plot([3.1, 1.6], [0.5, 0.1], color=NIR, lw=0.8)
        ax.plot([3.1, 1.6], [-0.4, 0.1], color=NIR, lw=0.8)
        detector(ax, 1.5, 0.25)
        label(ax, 1.3, -0.55, "APD / SPAD\nfield of view θ", fontsize=8, va="top")
        _lidar_box(ax, -0.1, 0.1, 1.2, 0.5, "timing\nt = 2R/c", "#efe6f4")
        _pulse(ax, 4.6, 0.25, 0.3, 0.15, sigma=0.04)
        label(ax, 4.6, 0.65, "weak echo", fontsize=8, color=NIR)
        _finish(ax, (-0.4, 9.0), (-1.2, 3.6), title)
        return
    if kind != "fmcw":
        raise ValueError("kind must be 'tof' or 'fmcw'")
    _lidar_box(ax, 0.0, 1.6, 1.5, 0.6, "chirped laser\nν(t): ramp B in T", "#fde2d6")
    # chirp inset
    t = np.linspace(0, 1, 50)
    ax.plot(0.1 + 1.2*t, 2.25 + 0.4*np.abs(((2*t) % 2) - 1)[::-1], color=NIR, lw=1.0)
    label(ax, 0.75, 2.85, "triangular chirp", fontsize=8)
    ax.plot([1.55, 2.4], [1.6, 1.6], color=NIR, lw=1.4)
    beam_splitter(ax, 2.6, 1.6, 0.4)
    label(ax, 2.6, 2.05, "tap", fontsize=8)
    ax.plot([2.8, 3.8], [1.6, 1.6], color=NIR, lw=1.4)
    ax.add_patch(mpatches.Circle((4.1, 1.6), 0.3, facecolor="white", edgecolor="0.3", lw=1.0))
    ax.annotate("", xy=(4.25, 1.75), xytext=(3.95, 1.75),
                arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-0.6", color="0.3"))
    label(ax, 4.1, 2.15, "circulator", fontsize=8)
    ax.plot([4.4, 5.1], [1.6, 1.6], color=NIR, lw=1.4)
    ax.add_patch(mpatches.Ellipse((5.2, 1.6), 0.16, 0.9, facecolor=GLASS, edgecolor=EDGE, lw=1.0))
    ax.plot([5.3, 8.0], [1.6, 1.6], color=NIR, lw=1.4)
    ax.add_patch(mpatches.Rectangle((8.0, 0.6), 0.25, 2.0, facecolor="#d8cfc4", edgecolor="0.4",
                                    lw=0.9))
    arrow(ax, 8.6, 1.6, 8.3, 1.6, color="0.3", text="v", text_pos=(8.7, 1.85))
    label(ax, 8.12, 0.4, "target: R, v", fontsize=8, va="top")
    ax.plot([5.3, 7.9], [1.45, 1.45], color=NIR, lw=0.8, ls="--")
    label(ax, 6.6, 1.2, "echo, delayed by τ = 2R/c,\nDoppler shifted 2v/λ", fontsize=8,
          va="top")
    # echo down to the combiner
    ax.plot([4.1, 4.1], [1.3, 0.2], color=NIR, lw=1.0, ls="--")
    # LO path
    ax.plot([2.6, 2.6], [1.4, 0.2], color=LO_COLOR, lw=1.4)
    label(ax, 2.35, 0.8, "LO", fontsize=8, color=LO_COLOR, ha="right")
    ax.plot([2.6, 3.2], [0.2, 0.2], color=LO_COLOR, lw=1.4)
    ax.plot([4.1, 3.6], [0.2, 0.2], color=NIR, lw=1.0, ls="--")
    _lidar_box(ax, 3.2, 0.2, 0.4, 0.4, "2×2", "#e8eef6")
    for dy in (0.35, 0.05):
        ax.plot([3.6, 4.6], [0.2 + (dy - 0.2), -0.5 + dy], color="0.4", lw=1.0)
    detector(ax, 4.6, 0.15, width=0.08)
    ax.add_patch(mpatches.Rectangle((4.6, -0.6), 0.08, 0.3, facecolor="0.35"))
    label(ax, 5.1, -0.3, "balanced\nphotodiodes", fontsize=8, ha="left")
    t = np.linspace(0, 1, 300)
    ax.plot(6.3 + 1.6*t, -0.25 + 0.25*np.sin(2*np.pi*9*t), color="0.25", lw=0.8)
    label(ax, 7.1, -0.75, "beat f_b = κτ ∓ 2v/λ → FFT", fontsize=8)
    _finish(ax, (-0.3, 9.1), (-1.0, 3.1), title)


def beam_scanner(ax, kind="galvo", title=None):
    """Sketch of a beam scanner (notebook 932, beam scanning).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"galvo", "polygon", "mems", "opa", "risley"}, optional
        "galvo": two galvanometer mirrors one behind the other. "polygon":
        a rotating polygon mirror, each facet sweeping the beam. "mems": a
        resonant MEMS mirror on torsion springs and its sinusoidal angle.
        "opa": an optical phased array, emitters with a phase gradient
        and the tilted wavefront. "risley": two rotating wedge prisms.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "galvo":
        ax.plot([0, 2.0], [0, 0], color=NIR, lw=1.4)
        mirror(ax, 2.2, 0.0, 0.8, np.pi/4)
        ax.plot([2.2, 2.2], [0.0, 1.6], color=NIR, lw=1.4)
        mirror(ax, 2.2, 1.8, 0.8, -np.pi/4 + 0.1)
        for a in np.radians([-12, 0, 12]):
            ax.plot([2.2, 2.2 + 4*np.cos(a)], [1.8, 1.8 + 4*np.sin(a)], color=NIR, lw=1.0,
                    alpha=0.8)
        ax.add_patch(mpatches.Arc((2.2, 0.0), 1.0, 1.0, theta1=20, theta2=70, color="0.3"))
        label(ax, 2.95, -0.2, "x mirror\n(axis ⊥ page)", fontsize=8)
        label(ax, 1.3, 2.2, "y mirror", fontsize=8)
        label(ax, 4.9, -0.75, "deflection = 2 × mechanical angle;\nthe x lever changes with y: bow",
              fontsize=8)
        _finish(ax, (-0.2, 6.8), (-1.2, 3.0), title)
    elif kind == "polygon":
        n = 6
        a = np.linspace(0, 2*np.pi, n + 1) + 0.25
        R = 1.0
        ax.add_patch(mpatches.Polygon(np.c_[R*np.cos(a), R*np.sin(a)], closed=True,
                                      facecolor="0.85", edgecolor="0.3", lw=1.2))
        ax.annotate("", xy=(0.45, 0.3), xytext=(0.45, -0.3),
                    arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=0.6",
                                    color="0.3"))
        ax.plot([4.0, 0.88], [0.3, 0.3], color=NIR, lw=1.4)
        for ang in np.radians([-50, -20, 10, 40]):
            ax.plot([0.88, 0.88 + 3.5*np.cos(ang)], [0.3, 0.3 + 3.5*np.sin(ang)], color=NIR,
                    lw=0.9, alpha=0.75)
        label(ax, 3.0, -1.6, "each facet sweeps 720°/N;\nfast, uniform speed, one axis",
              fontsize=8)
        _finish(ax, (-1.3, 4.6), (-2.3, 2.6), title)
    elif kind == "mems":
        ax.add_patch(mpatches.Rectangle((-1.6, -0.9), 3.2, 1.8, facecolor="0.9",
                                        edgecolor="0.4", lw=0.9))
        ax.add_patch(mpatches.Circle((0, 0), 0.55, facecolor="#cfd8e3", edgecolor="0.3", lw=1.2))
        for s in (-1, 1):
            zz = np.linspace(0.55, 1.6, 40)*s
            ax.plot(zz, 0.05*np.sin(np.linspace(0, 8*np.pi, 40)), color="0.3", lw=1.0)
        label(ax, 0, -1.2, "mirror on torsion springs, at resonance", fontsize=8)
        t = np.linspace(0, 1, 200)
        ax.plot(2.3 + 2.4*t, 0.6*np.sin(2*np.pi*2*t), color=NIR, lw=1.2)
        ax.plot([2.3, 4.7], [0, 0], color="0.6", lw=0.6)
        label(ax, 3.5, 1.0, "angle(t) = A sin(2π f t)", fontsize=8)
        label(ax, 3.5, -1.0, "slow at the edges:\nmore points there", fontsize=8)
        _finish(ax, (-1.8, 5.0), (-1.5, 1.4), title)
    elif kind == "opa":
        N = 9
        d = 0.4
        for j in range(N):
            z = j*d
            ax.add_patch(mpatches.Rectangle((z - 0.08, -0.15), 0.16, 0.15, facecolor="#cfd8e3",
                                            edgecolor="0.3", lw=0.8))
            ph = (0.25*j) % 1
            ax.add_patch(mpatches.Rectangle((z - 0.08, -0.55), 0.16, 0.3*ph + 0.02,
                                            facecolor="#e0a000", edgecolor="none"))
        label(ax, (N - 1)*d/2, -0.8, "phase shifters: φ_j = −2π j d sinθ₀/λ (mod 2π)",
              fontsize=8)
        th = np.radians(25)
        for m in range(4):
            r = 0.6 + 0.6*m
            zz = np.linspace(-0.2, (N - 1)*d + 0.2, 2)
            ax.plot(zz, r/np.cos(th) - (zz - (N - 1)*d/2)*np.tan(th) + 0.0, color="0.4", lw=0.8)
        arrow(ax, (N - 1)*d/2, 0.3, (N - 1)*d/2 + 2.8*np.sin(th), 0.3 + 2.8*np.cos(th),
              color=NIR, lw=1.4)
        label(ax, (N - 1)*d/2 - 2.0, 3.2, "tilted wavefront:\nbeam at θ₀", fontsize=8)
        label(ax, (N - 1)*d + 1.1, 0.0, "pitch d > λ/2:\ngrating lobes", fontsize=8)
        _finish(ax, (-1.6, (N - 1)*d + 2.2), (-1.1, 3.6), title)
    elif kind == "risley":
        w = 0.35
        for z0, flip in ((0.0, False), (1.4, True)):
            if not flip:
                pts = [[z0, -1], [z0, 1], [z0 + 0.3 + w, 1], [z0 + 0.3, -1]]
            else:
                pts = [[z0 + w, -1], [z0, 1], [z0 + 0.65, 1], [z0 + 0.65, -1]]
            ax.add_patch(mpatches.Polygon(pts, closed=True, facecolor=GLASS, edgecolor=EDGE,
                                          lw=1.0))
            ax.add_patch(mpatches.Arc((z0 + 0.32, -1.25), 0.6, 0.25, theta1=200, theta2=340,
                                      color="0.3"))
        ax.plot([-1.2, 0.0], [0.0, 0.0], color=NIR, lw=1.4)
        ax.plot([0.0, 2.05, 4.2], [0.0, 0.16, 0.6], color=NIR, lw=1.4)
        label(ax, 0.9, -1.6, "two wedges rotating at ω₁ and ω₂", fontsize=8)
        label(ax, 3.4, 1.2, "deviations add as vectors:\n0 to 2(n−1)α", fontsize=8)
        _finish(ax, (-1.4, 4.6), (-1.9, 1.7), title)
    else:
        raise ValueError("kind must be 'galvo', 'polygon', 'mems', 'opa' or 'risley'")


def scan_lens_layout(ax, kind="ftheta", title=None):
    """Sketch of a scan lens behind a scanner (notebook 433, scan lenses).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"head", "ftheta", "telecentric", "two_mirrors"}, optional
        "head": a laser processing head, laser, beam expander, two galvo
        mirrors, the scan lens and the workpiece, with the bowed lines of
        the scan field. "ftheta": the scanner in front of an F-theta lens,
        beams at three angles focused to h = f*theta on a flat field, the
        chief rays oblique at the workpiece. "telecentric": the scanner in
        the front focal plane, the chief rays leave parallel to the axis,
        the last lens is as large as the field. "two_mirrors": the two
        mirrors unfolded along the axis, their pivots in front of and
        behind the focal plane, the beams of each tilted at the workpiece.
    title : str, optional
    """

    mpatches = _patches()
    cols = (IMAGING, NIR, EMISSION)

    def beams(lenses, z_pivot, angles, half_width, z_end, z_start, lw=1.0):
        for a, col in zip(angles, cols):
            for dy in (-half_width, 0.0, half_width):
                y0 = dy - (z_pivot - z_start)*a
                draw_ray(ax, lenses, z_start, y0, a, z_end, color=col, lw=lw if dy else lw*1.3,
                         alpha=0.9 if dy == 0 else 0.55, arrow=dy == 0)

    if kind == "head":
        laser(ax, 1.0, 4.0, length=1.4, height=0.4, text="laser")
        ax.plot([1.0, 3.3], [4.0, 4.0], color=NIR, lw=2.2, alpha=0.7)
        rotated_lens(ax, 1.5, 4.0, 0.18, rotate=0)
        rotated_lens(ax, 2.1, 4.0, 0.35, rotate=0)
        label(ax, 1.8, 4.65, "beam expander", fontsize=8)
        ax.add_patch(mpatches.Ellipse((2.75, 4.0), 0.16, 0.55, facecolor="0.4", edgecolor="0.2"))
        label(ax, 2.65, 3.3, "x mirror", fontsize=8)
        mirror(ax, 3.3, 4.0, 0.7, -np.pi/4)
        label(ax, 3.95, 4.45, "y mirror", fontsize=8)
        zl, yl, f, w = 3.3, 2.4, 2.4, 0.13
        ax.add_patch(mpatches.FancyBboxPatch((zl - 1.3, yl - 0.18), 2.6, 0.36,
                                             boxstyle="round,pad=0.02", facecolor=GLASS,
                                             edgecolor=EDGE, lw=1.0, zorder=3))
        label(ax, zl + 2.0, yl, "scan lens", fontsize=8)
        for a, col in zip((-0.3, 0.0, 0.3), cols):
            z_hit = zl + (4.0 - yl)*np.tan(a)
            focus = zl + f*a*1.05
            for dz in (-w, 0.0, w):
                ax.plot([3.3 + dz, z_hit + dz, focus], [4.0, yl, 0.0], color=col,
                        lw=1.3 if dz == 0 else 0.7, alpha=0.95 if dz == 0 else 0.6)
        ax.add_patch(mpatches.Rectangle((1.2, -0.25), 4.2, 0.25, facecolor="0.8",
                                        edgecolor="0.4", lw=0.8))
        label(ax, 3.3, -0.55, "workpiece (flat field)", fontsize=8)
        # inset: the scan field with bowed lines
        zc, yc, R = 7.6, 2.0, 1.5
        t = np.linspace(-1, 1, 41)
        for c in np.linspace(-1, 1, 5):
            ax.plot(zc + R*c*(1 + 0.09*t**2), yc + R*t, color=NIR, lw=0.9)
            ax.plot(zc + R*t, yc + R*c*(1 - 0.06*t**2), color=IMAGING, lw=0.9)
        ax.add_patch(mpatches.Rectangle((zc - R, yc - R), 2*R, 2*R, fill=False, ls=":",
                                        edgecolor="0.5", lw=0.8))
        label(ax, zc, yc + R + 0.45, "scan field seen from above", fontsize=8)
        label(ax, zc, yc - R - 0.55, "lines of constant mirror angle bow;\n"
              "a lookup table of angles corrects", fontsize=8)
        _finish(ax, (-1.0, 9.6), (-1.1, 5.0), title)
    elif kind == "ftheta":
        zl, f = 2.0, 4.0
        lenses = [(zl, f)]
        stop(ax, 0.0, 0.6, openings=((0.0, 0.3),), text="scanner\n(pupil)", text_y=-0.9)
        beams(lenses, 0.0, (-0.28, 0.0, 0.28), 0.22, zl + f, -1.0)
        lens(ax, zl, 1.25, text="F-theta lens", text_y=1.55)
        plane(ax, zl + f, 1.6, text="flat field", text_y=1.8)
        label(ax, zl + f + 1.0, f*0.28, "h = f·θ", fontsize=9)
        ax.add_patch(mpatches.Arc((0.0, 0.0), 1.4, 1.4, theta1=0, theta2=np.degrees(0.28),
                                  color="0.3"))
        label(ax, 0.9, 0.12, "θ", fontsize=9)
        label(ax, zl + f - 0.9, -1.45, "chief rays oblique\nat the workpiece", fontsize=8)
        _finish(ax, (-1.2, 7.6), (-2.0, 2.1), title)
    elif kind == "telecentric":
        zl, f = 3.0, 3.0
        lenses = [(zl, f)]
        stop(ax, 0.0, 0.6, openings=((0.0, 0.3),), text="scanner in the\nfront focal plane",
             text_y=-1.25)
        beams(lenses, 0.0, (-0.3, 0.0, 0.3), 0.2, zl + f, -1.0)
        lens(ax, zl, 1.3, text="telecentric lens", text_y=1.6)
        plane(ax, zl + f, 1.5, text="flat field", text_y=1.75)
        label(ax, zl + 1.6, -1.35, "chief rays ∥ axis:\nnormal incidence everywhere",
              fontsize=8)
        label(ax, zl + 0.95, 0.55, "lens ≥ field", fontsize=8)
        _finish(ax, (-1.2, 6.8), (-2.0, 2.1), title)
    elif kind == "two_mirrors":
        zl, f, d = 3.0, 3.0, 0.45
        lenses = [(zl, f)]
        plane(ax, 0.0, 1.0, text="front focal plane\n(pupil half way)", text_y=1.35)
        for zp, a, col, name in ((-d, 0.28, NIR, "x mirror"), (d, -0.28, IMAGING, "y mirror")):
            ax.plot(zp, 0.0, "o", color=col, ms=5, zorder=5)
            label(ax, zp, -0.4, name, fontsize=8, color=col)
            draw_ray(ax, lenses, -1.0, -(zp + 1.0)*a, a, zl + f + 0.6, color=col, lw=1.3)
            draw_ray(ax, lenses, -1.0, 0.0, 0.0, zl + f + 0.6, color="0.6", lw=0.8, arrow=False)
        lens(ax, zl, 1.3)
        plane(ax, zl + f, 1.3, text="workpiece", text_y=-1.55)
        label(ax, zl + f + 1.7, 0.0, "pivot a distance d\nfrom the focal plane:\n"
              "tilt ≈ h·d/f²", fontsize=8)
        _finish(ax, (-1.4, 8.2), (-1.9, 1.9), title)
    else:
        raise ValueError("kind must be 'head', 'ftheta', 'telecentric' or 'two_mirrors'")


def structured_light_layout(ax, kind="triangulation", title=None):
    """Sketch of a triangulation sensor
    (notebook 933, triangulation and structured light).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"triangulation", "fringe", "dots"}, optional
        "triangulation": a laser at the baseline b from a camera; a spot at
        two depths images to two positions on the sensor. "fringe": a
        projector casts sinusoidal fringes onto an object, which a camera
        at the baseline sees distorted. "dots": a VCSEL array, a
        collimator and a fan-out grating project a dot pattern; the camera
        sees the dots shifted by the disparity d against a reference plane.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "triangulation":
        ax.add_patch(mpatches.Rectangle((-0.5, -0.8), 0.12, 0.8, facecolor="0.35"))
        lens(ax, 0.8, 0.5)
        label(ax, -0.45, -0.9, "sensor", fontsize=8, va="top")
        label(ax, 0.8, -0.65, "camera lens", fontsize=8, va="top")
        _lidar_box(ax, 0.3, 3.0, 1.0, 0.45, "laser", "#fde2d6")
        z1, z2 = 6.0, 8.0
        th = np.radians(8)
        y = lambda z: 3.0 - (z - 0.8)*np.tan(th)
        ax.plot([1.3, z2 + 0.5], [3.0, y(z2 + 0.5)], color=NIR, lw=1.3)
        for z, c in ((z1, IMAGING), (z2, "#5aa469")):
            ax.plot([z, z], [y(z) - 0.7, y(z) + 0.7], color="0.4", lw=2.0)
            ax.plot(z, y(z), "o", color=NIR, ms=5)
            yi = -y(z)*1.3/(z - 0.8)
            ax.plot([z, 0.8, -0.38], [y(z), 0.0, yi], color=c, lw=0.9)
            ax.plot(-0.38, yi, "o", color=c, ms=4)
        ax.annotate("", xy=(0.3, 3.0), xytext=(0.3, 0.0),
                    arrowprops=dict(arrowstyle="<->", color="0.3"))
        label(ax, 0.15, 1.5, "b", fontsize=10, ha="right")
        label(ax, 2.4, 3.15, "θ", fontsize=10)
        label(ax, 4.6, -0.9, "dZ/dx = Z²/(f b): resolution falls with distance squared",
              fontsize=8)
        _finish(ax, (-1.0, 9.0), (-1.3, 3.6), title)
    elif kind == "fringe":
        _lidar_box(ax, 0.0, 2.6, 0.9, 0.5, "projector", "#fde2d6")
        ax.add_patch(mpatches.Rectangle((0.0, -0.25), 0.9, 0.5, facecolor="0.85",
                                        edgecolor="0.3", lw=0.9))
        label(ax, 0.45, 0.0, "camera", fontsize=8)
        yy = np.linspace(-0.2, 3.6, 400)
        zz = 6.0 - 1.0*np.exp(-(yy - 1.6)**2/0.5)
        ax.fill_betweenx(yy, zz, 7.0, color="#e8e2d8")
        ax.plot(zz, yy, color="0.35", lw=1.2)
        for k in range(9):
            y0 = 0.1 + 0.42*k
            ax.plot([0.9, 6.0], [2.6, y0 + 0.0], color="#e0a000", lw=0.6, alpha=0.8)
        ax.plot([0.9, 5.2], [0.0, 1.6], color=IMAGING, lw=1.2)
        ax.plot([0.9, 5.4], [2.6, 1.6], color=NIR, lw=1.2, ls="--")
        label(ax, 3.2, 3.4, "fringes I_k = a + b cos(2π u_p/p − δ_k)", fontsize=8)
        label(ax, 3.4, -0.6, "the camera reads the phase → projector column → plane of light",
              fontsize=8)
        _finish(ax, (-0.3, 7.2), (-0.9, 3.8), title)
    elif kind == "dots":
        for y in np.linspace(-0.35, 0.35, 6):
            ax.add_patch(mpatches.Rectangle((0.0, y - 0.03), 0.12, 0.06, facecolor=NIR))
        label(ax, 0.06, -0.7, "VCSEL\narray", fontsize=8, va="top")
        lens(ax, 1.0, 0.55)
        label(ax, 1.0, -0.7, "collimator", fontsize=8, va="top")
        ax.add_patch(mpatches.Rectangle((1.6, -0.55), 0.08, 1.1, facecolor="#cfe8cf",
                                        edgecolor="0.3", lw=0.8))
        label(ax, 1.65, -0.7, "fan-out\nDOE", fontsize=8, va="top")
        rng = np.random.default_rng(4)
        for a in np.radians(np.linspace(-25, 25, 7)):
            ax.plot([1.7, 6.0], [0.0, 4.3*np.tan(a)], color=NIR, lw=0.6, alpha=0.6)
        ax.plot([6.0, 6.0], [-2.3, 2.3], color="0.4", lw=1.6)
        ys = rng.uniform(-2.1, 2.1, 40)
        ax.plot(6.0 + 0*ys, ys, ".", color=NIR, ms=3)
        label(ax, 6.0, -2.55, "reference plane Z_ref", fontsize=8, va="top")
        ax.add_patch(mpatches.Rectangle((0.0, -2.0), 0.6, 0.5, facecolor="0.85", edgecolor="0.3",
                                        lw=0.9))
        label(ax, 0.3, -1.75, "IR cam", fontsize=7)
        ax.annotate("", xy=(0.3, -0.75), xytext=(0.3, -1.5),
                    arrowprops=dict(arrowstyle="<->", color="0.3"))
        label(ax, 0.45, -1.15, "b", fontsize=10, ha="left")
        ax.plot([0.6, 4.4], [-1.75, 0.4], color=IMAGING, lw=0.9)
        ax.add_patch(mpatches.Ellipse((4.4, 0.4), 0.6, 1.4, facecolor="#e8e2d8", edgecolor="0.4"))
        label(ax, 3.4, 2.4, "closer object: dots shift by\nd = f b (1/Z − 1/Z_ref)",
              fontsize=8)
        _finish(ax, (-0.4, 7.0), (-2.9, 2.9), title)
    else:
        raise ValueError("kind must be 'triangulation', 'fringe' or 'dots'")


def _beam_element(ax, z, y, angle, size, color, text=None, text_offset=(0.0, 0.0), fontsize=8,
                  rotating=False):
    """A thin plate across a beam running at `angle` (degrees) through (z, y)."""
    a = np.radians(angle + 90.0)
    dz, dy = 0.5*size*np.cos(a), 0.5*size*np.sin(a)
    ax.plot([z - dz, z + dz], [y - dy, y + dy], color=color, lw=4.0, solid_capstyle="butt",
            zorder=4)
    if rotating:
        ax.add_patch(_patches().Arc((z, y), 0.9*size, 0.9*size, angle=angle, theta1=200,
                                    theta2=340, color="0.3", lw=0.9, zorder=5))
    if text:
        label(ax, z + text_offset[0], y + text_offset[1], text, fontsize=fontsize)


def metrology_layout(ax, kind="csi", title=None):
    """Sketch of a surface, thin film or lens metrology instrument
    (notebooks 504, coherence scanning interferometry, 520, ellipsometry,
    521, scatterometry, 512, deflectometry, 540, measuring the Jones pupil,
    and 541, lateral shearing interferometry).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"csi", "ellipsometer", "scatterometry", "deflectometry", "pupil_polarimeter", "shearing"}, optional
        "csi": a microscope with a Mirau objective, an LED and a camera,
        scanned along its axis over a surface with a step. "ellipsometer":
        a light source, polarizer, rotating compensator, the sample under
        an oblique angle, analyzer and spectrometer. "scatterometry": the
        cross section of a line grating with its CD, height and sidewall
        angle on a film, lit obliquely; only the zero order leaves.
        "deflectometry": a camera sees a fringe screen reflected in a
        specular surface; the normal bisects the line of sight and the ray
        to the screen. "pupil_polarimeter": a pinhole in the object plane
        of a projection lens lit through a polarization state generator,
        and a sensor in the image plane (high NA collimator, analyzer,
        camera in a pupil plane) that can be turned about the axis
        (notebook 540, measuring the Jones pupil). "shearing": a lateral
        shearing interferometer: a source grating in the object plane, a
        shearing grating in the image plane that is stepped sideways, and a
        camera in the far field where the sheared copies of the pupil
        overlap (notebook 541, lateral shearing interferometry).
    title : str, optional
    """

    mpatches = _patches()
    if kind == "csi":
        # camera, tube lens, beam splitter, Mirau objective, sample (vertical axis = y)
        ax.add_patch(mpatches.Rectangle((-0.6, 5.2), 1.2, 0.35, facecolor="0.35"))
        label(ax, 0.9, 5.37, "camera", fontsize=8, ha="left")
        rotated_lens(ax, 0.0, 4.4, 0.7)
        label(ax, 0.9, 4.4, "tube lens", fontsize=8, ha="left")
        beam_splitter(ax, 0.0, 3.3, 0.9, orientation="\\")
        ax.add_patch(mpatches.Rectangle((-3.4, 3.1), 0.7, 0.4, facecolor="#fde9b8",
                                        edgecolor="0.3", lw=0.9))
        label(ax, -3.05, 3.75, "white LED", fontsize=8)
        rotated_lens(ax, -1.8, 3.3, 0.45, rotate=0)
        for dy in (-0.25, 0.25):
            ax.plot([-2.7, -1.8, dy], [3.3 + dy*0.6, 3.3 + dy, 3.3 + dy], color=ILLUMINATION,
                    lw=0.9)
            ax.plot([dy, dy], [3.3 + dy, 2.25], color=ILLUMINATION, lw=0.9)
            ax.plot([dy, dy], [3.3 - dy, 4.4], color=IMAGING, lw=0.9, alpha=0.8)
            ax.plot([dy, 0.0], [4.4, 5.2], color=IMAGING, lw=0.9, alpha=0.8)
        # Mirau objective body
        ax.add_patch(mpatches.FancyBboxPatch((-1.0, 1.0), 2.0, 1.6, boxstyle="round,pad=0.05",
                                             facecolor="0.93", edgecolor="0.4", lw=0.9))
        rotated_lens(ax, 0.0, 2.25, 0.85)
        ax.plot([-0.08, 0.08], [1.75, 1.75], color="0.15", lw=4)  # reference spot
        ax.plot([-0.9, 0.9], [1.12, 1.12], color="#9fc5e0", lw=2.0)  # Mirau beam splitter
        label(ax, -1.15, 1.75, "reference\nmirror", fontsize=7, ha="right")
        label(ax, -1.15, 1.12, "beam splitter\nplate", fontsize=7, ha="right")
        label(ax, 1.15, 2.25, "Mirau\nobjective", fontsize=8, ha="left")
        for x0 in (-0.25, 0.25):
            ax.plot([x0, 0.0], [2.25, 0.45], color=ILLUMINATION, lw=0.8)
            ax.plot([x0*0.38, 0.0], [1.12, 1.75], color=REFERENCE, lw=0.8, ls="--")
        ax.annotate("", xy=(1.6, 1.4), xytext=(1.6, 0.6),
                    arrowprops=dict(arrowstyle="<->", color="0.3"))
        label(ax, 1.75, 1.0, "piezo scan z", fontsize=8, ha="left")
        # sample with a step
        xs = np.array([-2.5, 0.1, 0.1, 2.5])
        ys = np.array([0.25, 0.25, 0.45, 0.45])
        ax.fill_between(xs, ys, -0.3, step=None, color="#e8e2d8")
        ax.plot(xs, ys, color="0.35", lw=1.2)
        label(ax, -1.6, -0.05, "surface h(x, y)", fontsize=8)
        # correlogram inset
        zz = np.linspace(-1.2, 1.2, 300)
        sig = 0.35*np.exp(-zz**2/0.12)*np.cos(2*np.pi*zz/0.22)
        ax.plot(3.0 + 0.0*zz + sig, 2.8 + zz, color=IMAGING, lw=0.8)
        label(ax, 3.0, 4.25, "correlogram\nof one pixel", fontsize=8)
        label(ax, 3.55, 2.8, "← peak at z = h", fontsize=7, ha="left")
        _finish(ax, (-4.2, 5.2), (-0.5, 5.8), title)
    elif kind == "ellipsometer":
        th = np.radians(65.0)
        L = 4.0
        src = (-L*np.sin(th), L*np.cos(th))
        det = (L*np.sin(th), L*np.cos(th))
        ax.fill_between([-3.8, 3.8], [0, 0], [-0.5, -0.5], color="#d9d0e8")
        ax.plot([-3.8, 3.8], [0, 0], color="0.3", lw=1.2)
        ax.add_patch(mpatches.Rectangle((-3.8, 0.0), 7.6, 0.08, facecolor="#9fc5e0", lw=0))
        label(ax, 2.6, -0.28, "substrate", fontsize=8)
        label(ax, -2.6, 0.22, "film", fontsize=8)
        ax.plot([src[0], 0, det[0]], [src[1], 0, det[1]], color=LASER, lw=1.4)
        ax.plot([0, 0], [0, 1.5], color="0.5", lw=0.8, ls=":")
        ax.add_patch(mpatches.Arc((0, 0), 1.6, 1.6, theta1=90, theta2=90 + 65, color="0.3", lw=0.8))
        label(ax, -0.35, 1.0, "φ", fontsize=10)
        f = lambda s: (src[0]*s, src[1]*s)
        g = lambda s: (det[0]*s, det[1]*s)
        _lidar_box(ax, src[0] - 0.55, src[1], 1.1, 0.5, "source", "#fde9b8")
        _beam_element(ax, *f(0.78), -65, 0.6, "#8c6d1f", "P", (-0.35, 0.15))
        _beam_element(ax, *f(0.58), -65, 0.6, "#5aa469", "C", (-0.35, 0.1), rotating=True)
        _beam_element(ax, *g(0.62), 65, 0.6, "#8c6d1f", "A", (0.35, 0.1))
        _lidar_box(ax, det[0] - 0.7, det[1], 1.4, 0.5, "spectrometer", "0.88")
        label(ax, 0.0, 4.3, "ρ = r_p/r_s = tan Ψ exp(iΔ)", fontsize=9)
        label(ax, 0.0, 3.75, "rotating compensator: I(t) = a₀ + Σ a₂ₙcos 2nωt + b₂ₙsin 2nωt → N, C, S",
              fontsize=7)
        _finish(ax, (-5.6, 5.6), (-0.6, 4.6), title)
    elif kind == "scatterometry":
        P = 1.8
        ax.add_patch(mpatches.Rectangle((-4.5, -1.2), 9.0, 0.7, facecolor="#d9d0e8", lw=0))
        ax.add_patch(mpatches.Rectangle((-4.5, -0.5), 9.0, 0.5, facecolor="#9fc5e0", lw=0))
        label(ax, 3.9, -0.9, "Si", fontsize=8)
        label(ax, 3.9, -0.25, "film", fontsize=8)
        for c in np.arange(-2, 3)*P:
            xs = np.array([c - 0.55, c - 0.4, c + 0.4, c + 0.55])
            ax.add_patch(mpatches.Polygon(np.c_[xs, [0, 1.3, 1.3, 0]], closed=True,
                                          facecolor="#f4c99a", edgecolor="0.35", lw=0.9))
        ax.annotate("", xy=(-0.55, -0.12), xytext=(0.55, -0.12),
                    arrowprops=dict(arrowstyle="<->", color="0.2", lw=0.8))
        label(ax, 0.0, 0.25, "CD", fontsize=8)
        ax.annotate("", xy=(0.75, 0.0), xytext=(0.75, 1.3),
                    arrowprops=dict(arrowstyle="<->", color="0.2", lw=0.8))
        label(ax, 0.95, 0.65, "h", fontsize=8, ha="left")
        ax.add_patch(mpatches.Arc((-1.8 + 0.55, 0.0), 0.7, 0.7, theta1=97, theta2=180,
                                  color="0.2", lw=0.8))
        label(ax, -1.75, 0.5, "SWA", fontsize=7, ha="right")
        ax.annotate("", xy=(1.8, 1.55), xytext=(3.6, 1.55),
                    arrowprops=dict(arrowstyle="<->", color="0.2", lw=0.8))
        label(ax, 2.7, 1.75, "pitch", fontsize=8)
        th = np.radians(60)
        ax.annotate("", xy=(0.0, 1.35), xytext=(-3.0*np.sin(th), 1.35 + 3.0*np.cos(th)),
                    arrowprops=dict(arrowstyle="-|>", color=LASER, lw=1.3))
        ax.annotate("", xy=(3.0*np.sin(th), 1.35 + 3.0*np.cos(th)), xytext=(0.0, 1.35),
                    arrowprops=dict(arrowstyle="-|>", color=LASER, lw=1.3))
        for a in (-35, 20):
            ax.annotate("", xy=(0.8*np.sin(np.radians(a)), 1.35 + 0.35), xytext=(0.0, 1.35),
                        arrowprops=dict(arrowstyle="-|>", color="0.55", lw=0.8, ls="--"))
        label(ax, -2.9, 3.2, "polarized white light", fontsize=8)
        label(ax, 2.9, 3.2, "zero order: Ψ(λ), Δ(λ)", fontsize=8)
        label(ax, 0.0, 2.15, "higher orders evanescent (pitch < λ/2)", fontsize=7, color="0.45")
        _finish(ax, (-4.6, 4.6), (-1.3, 3.5), title)
    elif kind == "deflectometry":
        # mirror surface at the bottom, camera upper left, screen upper right
        xs = np.linspace(-2.5, 2.5, 200)
        ys = 0.04*xs**2 + 0.03*np.sin(6*xs)
        ax.fill_between(xs, ys, -0.6, color="#cfd8e0")
        ax.plot(xs, ys, color="0.25", lw=1.6)
        label(ax, 2.1, -0.35, "specular surface", fontsize=8)
        C = np.array([-2.6, 4.0])
        ax.add_patch(mpatches.Rectangle((C[0] - 0.7, C[1] - 0.22), 0.7, 0.45, facecolor="0.35",
                                        transform=_rotation_about(ax, C, -55)))
        label(ax, C[0] - 0.9, C[1] + 0.45, "camera", fontsize=8, ha="right")
        # screen with fringes, tilted
        s0, s1 = np.array([1.6, 4.6]), np.array([4.0, 3.2])
        n_str = 14
        for i in range(n_str):
            a, b = s0 + (s1 - s0)*i/n_str, s0 + (s1 - s0)*(i + 1)/n_str
            g = 0.5 + 0.45*np.cos(2*np.pi*i/4.0)
            ax.plot([a[0], b[0]], [a[1], b[1]], color=str(round(1 - 0.85*g, 2)), lw=6,
                    solid_capstyle="butt")
        label(ax, 3.4, 4.5, "screen: phase-shifted\nfringes in u and v", fontsize=8,
              ha="left")
        P = np.array([0.2, 0.04*0.2**2 + 0.03*np.sin(1.2)])
        S = s0 + 0.55*(s1 - s0)
        ax.plot([C[0], P[0]], [C[1], P[1]], color=IMAGING, lw=1.2)
        ax.plot([P[0], S[0]], [P[1], S[1]], color=ILLUMINATION, lw=1.2)
        c = (C - P)/np.linalg.norm(C - P)
        s = (S - P)/np.linalg.norm(S - P)
        n = (c + s)/np.linalg.norm(c + s)
        ax.annotate("", xy=P + 1.6*n, xytext=P, arrowprops=dict(arrowstyle="-|>", color="0.2"))
        label(ax, P[0] + 1.7*n[0] + 0.15, P[1] + 1.7*n[1], "n", fontsize=10, ha="left")
        ax.plot(*P, "o", color="0.15", ms=4)
        label(ax, P[0] - 0.1, P[1] - 0.3, "P", fontsize=9)
        ax.plot(*S, "o", color="0.15", ms=4)
        label(ax, S[0] - 0.05, S[1] - 0.35, "S", fontsize=9)
        label(ax, C[0] + 0.55, C[1] - 0.35, "C", fontsize=9)
        label(ax, 0.2, 5.4, "n ∝ (C − P)/|C − P| + (S − P)/|S − P|", fontsize=8)
        label(ax, -3.5, 0.9, "P anywhere on the line of sight:\nheight-slope ambiguity",
              fontsize=7, color="0.4", ha="left")
        _finish(ax, (-3.6, 5.6), (-0.7, 5.8), title)
    elif kind in ("pupil_polarimeter", "shearing"):
        polar = kind == "pupil_polarimeter"
        z_obj, z_lens, z_img, z_col, z_cam = 2.6, 5.4, 8.2, 9.2, 11.4
        _lidar_box(ax, -0.4, 0.0, 1.3, 0.8, "illuminator", "#fde9b8")
        if polar:
            _beam_element(ax, 1.3, 0.0, 0.0, 1.0, "#8c6d1f", "P", (0.0, 0.75))
            _beam_element(ax, 1.85, 0.0, 0.0, 1.0, "#5aa469", "R", (0.0, 0.75), rotating=True)
            label(ax, 1.6, -0.95, "generator", fontsize=7)
            stop(ax, z_obj, 1.4, openings=((0.0, 0.05),), width=0.08)
            label(ax, z_obj, 1.75, "pinhole", fontsize=8)
        else:
            for y in np.arange(-1.3, 1.31, 0.2):
                ax.plot([z_obj, z_obj], [y - 0.05, y + 0.05], color="0.25", lw=3, solid_capstyle="butt")
            label(ax, z_obj, 1.75, "source grating", fontsize=8)
        ax.plot([0.9, z_obj], [0.0, 0.0], color=ILLUMINATION, lw=1.0)
        ax.add_patch(_patches().FancyBboxPatch((z_lens - 1.2, -1.6), 2.4, 3.2, boxstyle="round,pad=0.08",
                                               facecolor="#e6eef6", edgecolor="0.35", lw=0.9, zorder=2))
        for dz in (-0.7, 0.0, 0.7):
            lens(ax, z_lens + dz, 1.35, zorder=3)
        label(ax, z_lens, -2.0, "projection lens J_L(P)", fontsize=8)
        for y in (-1.25, 1.25):
            ax.plot([z_obj, z_lens - 1.2], [0.0, y], color=IMAGING, lw=0.9)
            ax.plot([z_lens + 1.2, z_img], [y, 0.0], color=IMAGING, lw=0.9)
        ax.plot([z_obj, z_img], [0.0, 0.0], color=IMAGING, lw=0.6, ls=":")
        if polar:
            plane(ax, z_img, 1.4, text="image plane", fontsize=7)
            lens(ax, z_col, 1.2, thickness=0.5, text="high NA\ncollimator", fontsize=7, text_y=-1.5)
            for y in (-1.0, 1.0):
                ax.plot([z_img, z_col], [0.0, y], color=IMAGING, lw=0.9)
                ax.plot([z_col, z_cam], [y, y], color=IMAGING, lw=0.9)
            _beam_element(ax, 10.0, 0.0, 0.0, 2.3, "#5aa469", "R", (0.0, 1.4))
            _beam_element(ax, 10.6, 0.0, 0.0, 2.3, "#8c6d1f", "P", (0.0, 1.4))
            label(ax, 10.3, -1.5, "analyzer", fontsize=7)
            detector(ax, z_cam, 1.2, text="camera in a\npupil plane", fontsize=7, text_y=-1.5)
            ax.add_patch(_patches().FancyBboxPatch((z_img + 0.2, -2.35), z_cam - z_img + 0.3, 4.6,
                                                   boxstyle="round,pad=0.05", facecolor="none",
                                                   edgecolor="0.5", lw=0.8, ls="--", zorder=1))
            label(ax, (z_img + z_cam)/2 + 0.4, 2.55, "sensor on the wafer stage, turned about the axis",
                  fontsize=7)
            ax.annotate("", xy=(12.3, 0.9), xytext=(12.3, -0.9),
                        arrowprops=dict(arrowstyle="<->", color="0.3", connectionstyle="arc3,rad=0.6"))
            label(ax, 6.0, -2.75, "I = S(P) R(P) |a · J_S(P) J_L(P) E|²", fontsize=9)
            _finish(ax, (-0.6, 12.9), (-3.0, 2.9), title)
        else:
            for y in np.arange(-1.3, 1.31, 0.2):
                ax.plot([z_img, z_img], [y - 0.05, y + 0.05], color="0.25", lw=3, solid_capstyle="butt")
            label(ax, z_img, 1.75, "shearing grating", fontsize=8)
            ax.annotate("", xy=(z_img + 0.35, -1.75), xytext=(z_img - 0.35, -1.75),
                        arrowprops=dict(arrowstyle="<->", color="0.3"))
            label(ax, z_img, -2.05, "stepped by Δx", fontsize=7)
            for m, color in ((-1, "#5aa469"), (0, IMAGING), (1, "#c05050")):
                for y in (-1.1, 1.1):
                    ax.plot([z_img, z_cam], [0.0, y + 0.45*m], color=color, lw=0.8, alpha=0.9)
            detector(ax, z_cam, 1.7, text="camera", fontsize=7, text_y=-1.95)
            for m, color in ((-1, "#5aa469"), (0, IMAGING), (1, "#c05050")):
                ax.add_patch(_patches().Circle((13.6 + 0.35*m, 0.0), 1.1, facecolor="none",
                                               edgecolor=color, lw=1.2))
            label(ax, 13.6, 1.5, "sheared pupils\n(orders −1, 0, +1)", fontsize=7)
            label(ax, 6.0, -2.75, "phase of order m stepped by 2π m Δx/p; shear s = λ/(p NA)", fontsize=8)
            _finish(ax, (-0.6, 15.0), (-3.0, 2.4), title)
    else:
        raise ValueError("kind must be 'csi', 'ellipsometer', 'scatterometry' or 'deflectometry'")


def _rotation_about(ax, center, angle):
    """Transform that rotates by `angle` degrees about `center` (data
    coordinates), for patches."""
    import matplotlib.transforms as mtransforms
    return mtransforms.Affine2D().rotate_deg_around(center[0], center[1], angle) + ax.transData


CRYSTAL = "#d8ecf3"
CRYSTAL_EDGE = "#4a6f8a"
LC_ROD = "#8e5ba8"


def _pol_icon(ax, z, y, state, r=0.28, color="0.15", lw=1.2):
    """Polarization seen looking towards the source: a circle with a double
    line at `state` degrees from the horizontal (x), "dot" for none and
    "circ" for circular, "x" for blocked."""
    mpatches = _patches()
    ax.add_patch(mpatches.Circle((z, y), r, facecolor="white", edgecolor="0.55", lw=0.7, zorder=6))
    if state == "dot":
        return
    if state == "circ":
        ax.add_patch(mpatches.Arc((z, y), 1.2*r, 1.2*r, theta1=30, theta2=330, color=color, lw=lw,
                                  zorder=7))
        return
    if state == "x":
        for s in (1, -1):
            ax.plot([z - 0.6*r, z + 0.6*r], [y - 0.6*s*r, y + 0.6*s*r], color="#c0392b", lw=lw, zorder=7)
        return
    if state == "unpol":
        for a in (0, 60, 120):
            ar = np.radians(a)
            ax.plot([z - 0.8*r*np.cos(ar), z + 0.8*r*np.cos(ar)], [y - 0.8*r*np.sin(ar), y + 0.8*r*np.sin(ar)],
                    color=color, lw=0.9, zorder=7)
        return
    a = np.radians(state)
    ax.annotate("", xy=(z + 0.85*r*np.cos(a), y + 0.85*r*np.sin(a)),
                xytext=(z - 0.85*r*np.cos(a), y - 0.85*r*np.sin(a)),
                arrowprops=dict(arrowstyle="<->", color=color, lw=lw, shrinkA=0, shrinkB=0), zorder=7)


def _block(ax, poly, color=CRYSTAL, edge=CRYSTAL_EDGE, lw=1.0, alpha=1.0, zorder=2):
    ax.add_patch(_patches().Polygon(np.asarray(poly), closed=True, facecolor=color, edgecolor=edge,
                                    lw=lw, alpha=alpha, zorder=zorder))


def _ray(ax, pts, color=LASER, lw=1.4, arrow_at=None, ls="-", zorder=5):
    pts = np.asarray(pts, dtype=float)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, ls=ls, zorder=zorder)
    if arrow_at is not None:
        i = arrow_at
        p, q = pts[i], pts[i + 1]
        m = p + 0.55*(q - p)
        ax.annotate("", xy=m + 0.01*(q - p), xytext=m - 0.01*(q - p),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=12), zorder=zorder)


def crystal_optics_layout(ax, kind="calcite", title=None):
    """Sketch of crystal optics and polarization devices (notebook 211,
    crystal optics).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"calcite", "glan_taylor", "wollaston", "isolator"}, optional
        "calcite": double refraction in a calcite plate cut at 45° to the
        optic axis; the ordinary ray passes straight, the extraordinary one
        walks off in the plane of the axis and leaves parallel, displaced.
        "glan_taylor": two calcite prisms with an air gap; the ordinary ray
        is totally reflected at the gap, the extraordinary passes.
        "wollaston": two cemented calcite wedges with crossed axes split
        the beam symmetrically. "isolator": polarizer, 45° Faraday rotator
        in a magnet and analyzer at 45°; the light coming back ends at 90°
        and is blocked. The circles show the polarization looking towards
        the source, with the plane of the drawing vertical.
    title : str, optional
    """

    if kind == "calcite":
        _block(ax, [(0, -1.4), (3.0, -1.4), (3.0, 1.4), (0, 1.4)])
        # optic axis direction (in the plane, 45 degrees)
        for c in np.linspace(0.2, 2.0, 4):
            ax.plot([c, c + 0.8], [-1.3, -0.5], color=CRYSTAL_EDGE, lw=0.7, ls=":", zorder=3)
        label(ax, 2.4, -1.05, "optic axis", fontsize=8, color=CRYSTAL_EDGE)
        rho = np.radians(6.2)*2.5
        _ray(ax, [(-2.6, 0.7), (0, 0.7)], arrow_at=0)
        _ray(ax, [(0, 0.7), (3.0, 0.7), (5.4, 0.7)], color="#2a7ab9", arrow_at=1)
        ye = 0.7 - 3.0*np.tan(rho)
        _ray(ax, [(0, 0.7), (3.0, ye), (5.4, ye)], color="#d6604d", arrow_at=1)
        _pol_icon(ax, -1.6, 0.7, "unpol")
        _pol_icon(ax, 4.6, 0.7, 0)
        _pol_icon(ax, 4.6, ye, 90)
        label(ax, 5.6, 0.7, "o: E ⊥ axis, n_o", fontsize=8, ha="left")
        label(ax, 5.6, ye, "e: E in the plane\nof the axis", fontsize=8, ha="left")
        ax.add_patch(_patches().Arc((0, 0.7), 2.4, 2.4, theta1=-np.degrees(rho), theta2=0, color="0.3", lw=0.8))
        label(ax, 1.5, 0.48, "walk-off ρ", fontsize=8, ha="left")
        label(ax, 1.5, 1.65, "calcite", fontsize=9)
        label(ax, -1.6, 1.25, "unpolarized", fontsize=8)
        _finish(ax, (-2.8, 8.0), (-1.7, 2.0), title)
    elif kind == "glan_taylor":
        w, h = 2.0, 1.4
        a = np.degrees(np.arctan(w/(2*h)))
        _block(ax, [(0, -h), (w - 0.06, -h), (0.0, h)])
        _block(ax, [(w, -h), (w, h), (0.06, h)])
        label(ax, 0.5, 1.75, "calcite", fontsize=8)
        label(ax, 1.55, 1.75, "calcite", fontsize=8)
        label(ax, 1.75, 0.95, "air\ngap", fontsize=7)
        _ray(ax, [(-2.4, 0.0), (1.0, 0.0)], arrow_at=0)
        _ray(ax, [(1.0, 0.0), (4.4, 0.0)], color="#d6604d", arrow_at=0)
        # o: total internal reflection at the gap, out through the side
        gap_dir = np.array([-w, 2*h])/np.hypot(w, 2*h)
        nrm = np.array([2*h, w])/np.hypot(w, 2*h)
        d = np.array([1.0, 0.0])
        r = d - 2*(d @ nrm)*nrm
        p_end = np.array([1.0, 0.0]) + r*(-h - 0.0)/r[1] if r[1] < 0 else np.array([1.0, 0.0]) + r*1.6
        _ray(ax, [(1.0, 0.0), tuple(p_end), tuple(p_end + r*0.8)], color="#2a7ab9", arrow_at=0)
        _pol_icon(ax, -1.4, 0.0, "unpol")
        _pol_icon(ax, 3.5, 0.0, 90)
        label(ax, 3.5, 0.55, "e (p at the gap)", fontsize=8)
        label(ax, p_end[0] + r[0]*0.8 + 0.1, p_end[1] + r[1]*0.8 - 0.2, "o: total internal\nreflection", fontsize=8,
              ha="left")
        for c in (0.3, 1.7):
            ax.annotate("", xy=(c, -0.7), xytext=(c, -1.3),
                        arrowprops=dict(arrowstyle="<->", color=CRYSTAL_EDGE, lw=0.9))
        label(ax, -0.5, -1.0, "optic axes", fontsize=8, color=CRYSTAL_EDGE)
        _finish(ax, (-2.6, 5.4), (-2.4, 2.1), title)
        del a, gap_dir
    elif kind == "wollaston":
        w, h = 2.4, 1.4
        _block(ax, [(0, -h), (w, -h), (0, h)])
        _block(ax, [(w, -h), (w, h), (0, h)], color="#e4f0e0")
        ax.annotate("", xy=(0.6, -0.9), xytext=(0.6, -0.3), arrowprops=dict(arrowstyle="<->", color=CRYSTAL_EDGE))
        ax.plot([1.9], [0.8], "o", color=CRYSTAL_EDGE, ms=4)
        label(ax, 0.6, -1.15, "axis", fontsize=8, color=CRYSTAL_EDGE)
        label(ax, 1.9, 1.05, "axis ⊥ page", fontsize=8, color=CRYSTAL_EDGE)
        _ray(ax, [(-2.2, 0.0), (1.2, 0.0)], arrow_at=0)
        s = np.radians(12.0)
        _ray(ax, [(1.2, 0.0), (w, 0.35), (5.0, 0.35 + (5.0 - w)*np.tan(s))], color="#2a7ab9", arrow_at=1)
        _ray(ax, [(1.2, 0.0), (w, -0.35), (5.0, -0.35 - (5.0 - w)*np.tan(s))], color="#d6604d", arrow_at=1)
        _pol_icon(ax, -1.3, 0.0, "unpol")
        _pol_icon(ax, 4.6, 0.35 + 2.2*np.tan(s) + 0.45, 0)
        _pol_icon(ax, 4.6, -0.35 - 2.2*np.tan(s) - 0.45, 90)
        label(ax, 2.6, -1.65, "split ≈ 2 (n_o − n_e) tan(wedge)", fontsize=8, ha="left")
        _finish(ax, (-2.4, 5.6), (-2.0, 1.9), title)
    elif kind == "isolator":
        mpatches = _patches()
        _ray(ax, [(-1.0, 0.45), (8.4, 0.45)], arrow_at=0)
        _ray(ax, [(8.4, -0.45), (0.9, -0.45)], color="#2a7ab9", arrow_at=0, ls="--")
        for z, txt in ((0.9, "polarizer 0°"), (6.6, "polarizer 45°")):
            _beam_element(ax, z, 0.0, 0.0, 2.0, "#8c6d1f", txt, (0.0, -1.95))
        # Faraday rotator: rod in a ring magnet
        ax.add_patch(mpatches.Rectangle((2.6, -1.25), 2.6, 0.35, facecolor="0.55", edgecolor="0.3"))
        ax.add_patch(mpatches.Rectangle((2.6, 0.9), 2.6, 0.35, facecolor="0.55", edgecolor="0.3"))
        ax.add_patch(mpatches.Rectangle((2.8, -0.8), 2.2, 1.6, facecolor="#e8f0d8", edgecolor="#5a7a3a", zorder=2))
        label(ax, 3.9, 1.5, "ring magnet, B →", fontsize=8)
        label(ax, 3.9, -1.95, "TGG rod, 45°", fontsize=8)
        _pol_icon(ax, 0.0, 1.25, "unpol", r=0.25)
        _pol_icon(ax, 1.9, 1.25, 0, r=0.25)
        _pol_icon(ax, 5.9, 1.25, 45, r=0.25)
        _pol_icon(ax, 7.6, 1.25, 45, r=0.25)
        label(ax, 8.6, 0.45, "forward: passes", fontsize=8, ha="left")
        _pol_icon(ax, 7.6, -1.25, 45, r=0.25)
        _pol_icon(ax, 5.9, -1.25, 45, r=0.25)
        _pol_icon(ax, 1.9, -1.25, 90, r=0.25)
        _pol_icon(ax, 0.3, -1.25, "x", r=0.25)
        label(ax, 8.6, -0.45, "backward: 45° + 45° = 90°,\nblocked", fontsize=8, ha="left")
        _finish(ax, (-1.2, 11.4), (-2.3, 2.0), title)
    else:
        raise ValueError("kind must be 'calcite', 'glan_taylor', 'wollaston' or 'isolator'")


def modulator_layout(ax, kind="pockels", title=None):
    """Sketch of an electro-optic, liquid crystal or acousto-optic light
    modulator (notebooks 212, electro-optic modulators, 213, liquid
    crystals, and 214, acousto-optics).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"pockels", "mzm", "lc_cell", "tn_cell", "aom", "aotf"}, optional
        "pockels": a longitudinal KDP Pockels cell with ring electrodes
        between crossed polarizers. "mzm": top view of a LiNbO3
        Mach-Zehnder modulator with Y branches and a travelling-wave
        electrode. "lc_cell": side view of a nematic cell, the director
        planar at 0 V and tilted up above the threshold. "tn_cell": a
        twisted nematic cell between crossed polarizers, the director
        turning by 90° and guiding the polarization. "aom": an acousto-optic
        modulator, transducer, sound wave, the Bragg angle and the orders 0
        and +1. "aotf": a TeO2 tunable filter: the matched wavelength is
        diffracted into the other polarization and separated by angle.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "pockels":
        _ray(ax, [(-1.4, 0.0), (8.0, 0.0)], arrow_at=0)
        _beam_element(ax, 0.6, 0.0, 0.0, 2.0, "#8c6d1f", "polarizer x", (0.0, -1.4))
        _beam_element(ax, 6.4, 0.0, 0.0, 2.0, "#8c6d1f", "analyzer y", (0.0, -1.4))
        _block(ax, [(2.0, -0.8), (5.0, -0.8), (5.0, 0.8), (2.0, 0.8)])
        for z in (2.15, 4.85):
            ax.add_patch(mpatches.Rectangle((z - 0.08, -0.95), 0.16, 1.9, facecolor="#c9a227", edgecolor="0.3", zorder=4))
        ax.plot([2.15, 2.15, 4.85, 4.85], [0.95, 1.6, 1.6, 0.95], color="0.3", lw=0.9)
        ax.add_patch(mpatches.Circle((3.5, 1.6), 0.22, facecolor="white", edgecolor="0.3", zorder=5))
        label(ax, 3.5, 1.6, "V", fontsize=8, zorder=6)
        label(ax, 3.5, -1.2, "KDP, optic axis and field along the beam", fontsize=8)
        label(ax, 3.5, 0.45, "ring electrodes", fontsize=7, color="0.4")
        _pol_icon(ax, 1.3, 1.15, 0, r=0.25)
        _pol_icon(ax, 5.7, 1.15, "circ", r=0.25)
        label(ax, 5.7, 1.65, "V = V_π/2", fontsize=7)
        _pol_icon(ax, 7.3, 1.15, 90, r=0.25)
        label(ax, 7.3, 1.65, "V = V_π", fontsize=7)
        _finish(ax, (-1.6, 8.4), (-1.9, 2.1), title)
    elif kind == "mzm":
        z = np.linspace(0, 10, 400)
        def arm(sign):
            y = np.where(z < 2, sign*0.6*(1 - np.cos(np.pi*z/2))/2, sign*0.6)
            return np.where(z > 8, sign*0.6*(1 - np.cos(np.pi*(10 - z)/2))/2, y)
        ax.add_patch(mpatches.Rectangle((-1.5, -1.9), 13.0, 3.8, facecolor="#f3efe2", edgecolor="0.6", zorder=1))
        for s in (1, -1):
            ax.plot(z, arm(s), color=LASER, lw=2.2, zorder=4)
        ax.plot([-1.5, 0], [0, 0], color=LASER, lw=2.2)
        ax.plot([10, 11.5], [0, 0], color=LASER, lw=2.2)
        ax.add_patch(mpatches.Rectangle((2.4, -0.25), 5.2, 0.5, facecolor="#e2b84a", edgecolor="0.35", zorder=3))
        ax.add_patch(mpatches.Rectangle((2.4, 0.95), 5.2, 0.6, facecolor="#d9c48a", edgecolor="0.35", zorder=3))
        ax.add_patch(mpatches.Rectangle((2.4, -1.55), 5.2, 0.6, facecolor="#d9c48a", edgecolor="0.35", zorder=3))
        label(ax, 5.0, 1.25, "ground", fontsize=7)
        label(ax, 5.0, -1.25, "ground", fontsize=7)
        label(ax, 5.0, 0.0, "signal V(t)", fontsize=7)
        ax.annotate("", xy=(7.6, 2.2), xytext=(2.4, 2.2), arrowprops=dict(arrowstyle="-|>", color="0.3"))
        label(ax, 5.0, 2.5, "RF wave travels with the light (n_m ≠ n_g)", fontsize=8)
        label(ax, 9.1, 1.0, "bias", fontsize=7)
        ax.add_patch(mpatches.Rectangle((8.4, 0.75), 0.6, 0.25, facecolor="0.7", edgecolor="0.35", zorder=3))
        label(ax, 1.0, -0.65, "Y branch", fontsize=7)
        label(ax, 9.0, -0.65, "Y branch", fontsize=7)
        label(ax, -0.8, 0.35, "laser in", fontsize=8)
        label(ax, 10.8, 0.35, "out", fontsize=8)
        label(ax, 5.0, -2.25, "LiNbO₃ (x-cut, push-pull: arms see ±E along z)", fontsize=8)
        _finish(ax, (-1.8, 11.8), (-2.6, 2.8), title)
    elif kind == "lc_cell":
        for x0, V, tilt in ((0.0, "0 V: planar", lambda s: np.radians(3) + 0*s),
                            (5.0, "V > V_th: tilted", lambda s: np.radians(3) + np.radians(80)*np.sin(np.pi*s))):
            ax.add_patch(mpatches.Rectangle((x0, 1.5), 4.0, 0.35, facecolor=GLASS, edgecolor=EDGE))
            ax.add_patch(mpatches.Rectangle((x0, -1.85), 4.0, 0.35, facecolor=GLASS, edgecolor=EDGE))
            ax.plot([x0, x0 + 4.0], [1.5, 1.5], color="#c9a227", lw=2)
            ax.plot([x0, x0 + 4.0], [-1.5, -1.5], color="#c9a227", lw=2)
            for s in np.linspace(0.08, 0.92, 7):
                y = -1.5 + 3.0*s
                th = tilt(s)
                for xc in np.linspace(x0 + 0.5, x0 + 3.5, 5):
                    dx, dy = 0.28*np.cos(th), 0.28*np.sin(th)
                    ax.add_patch(mpatches.Ellipse((xc, y), 0.55, 0.14, angle=np.degrees(th), facecolor=LC_ROD,
                                                  edgecolor="none", alpha=0.8))
                    del dx, dy
            label(ax, x0 + 2.0, 2.2, V, fontsize=9)
        label(ax, 9.3, 1.5, "ITO + rubbed\npolyimide", fontsize=7, ha="left")
        label(ax, 9.3, 0.0, "nematic\n(E7, d ≈ 5 µm)", fontsize=7, ha="left")
        _finish(ax, (-0.3, 11.2), (-2.1, 2.5), title)
    elif kind == "tn_cell":
        _ray(ax, [(-1.0, 0.0), (9.0, 0.0)], arrow_at=0)
        _beam_element(ax, 0.6, 0.0, 0.0, 2.2, "#8c6d1f", "polarizer x", (0.0, -1.5))
        _beam_element(ax, 7.6, 0.0, 0.0, 2.2, "#8c6d1f", "analyzer y", (0.0, -1.5))
        ax.add_patch(mpatches.Rectangle((1.8, -1.1), 0.25, 2.2, facecolor=GLASS, edgecolor=EDGE))
        ax.add_patch(mpatches.Rectangle((6.15, -1.1), 0.25, 2.2, facecolor=GLASS, edgecolor=EDGE))
        for i, s in enumerate(np.linspace(0, 1, 8)):
            z = 2.35 + 3.5*s
            phi = np.pi/2*s
            # projection of a rod twisting from x (in the page, vertical here) to y (out of the page)
            L = 0.9*np.cos(phi) + 0.12
            ax.add_patch(mpatches.Ellipse((z, 0.0), 0.16, L*2, facecolor=LC_ROD, edgecolor="none", alpha=0.85,
                                          zorder=4))
        label(ax, 4.1, 1.45, "director twists by 90°", fontsize=8)
        _pol_icon(ax, 1.25, 1.55, 90, r=0.25)
        _pol_icon(ax, 7.0, 1.55, 0, r=0.25)
        label(ax, 4.1, -2.0, "0 V: polarization guided (u ≫ 1), bright;  V ≫ V_th: rods stand up, dark",
              fontsize=8)
        _finish(ax, (-1.2, 9.4), (-2.3, 2.0), title)
    elif kind in ("aom", "aotf"):
        _block(ax, [(0, -1.6), (5.0, -1.6), (5.0, 1.6), (0, 1.6)],
               color="#e9f2e5" if kind == "aom" else "#f2e8f4")
        ax.add_patch(mpatches.Rectangle((0.0, -2.0), 5.0, 0.4, facecolor="#c9a227", edgecolor="0.3"))
        ax.add_patch(mpatches.Rectangle((0.0, 1.6), 5.0, 0.3, facecolor="0.3", edgecolor="0.3"))
        label(ax, 2.5, -2.35, "piezo transducer, RF at f", fontsize=8)
        label(ax, 2.5, 2.15, "absorber", fontsize=8)
        for y in np.arange(-1.4, 1.5, 0.35):
            ax.plot([0.1, 4.9], [y, y], color="0.6", lw=0.7, ls="--", zorder=3)
        ax.annotate("", xy=(5.4, 1.0), xytext=(5.4, -1.0), arrowprops=dict(arrowstyle="-|>", color="0.35"))
        label(ax, 5.55, 0.0, "sound, v", fontsize=8, ha="left")
        th = np.radians(7.0)
        z0, z1 = -2.6, 2.5
        y_in = -(z1 - z0)*np.tan(th)
        _ray(ax, [(z0, y_in), (z1, 0.0)], arrow_at=0, color="0.25" if kind == "aotf" else LASER)
        if kind == "aom":
            _ray(ax, [(z1, 0.0), (8.0, (8.0 - z1)*np.tan(th))], color=LASER, arrow_at=0)
            _ray(ax, [(z1, 0.0), (8.0, (8.0 - z1)*np.tan(3*th))], color="#2a7ab9", arrow_at=0)
            label(ax, 8.2, (8.0 - z1)*np.tan(th), "0 (ν)", fontsize=8, ha="left")
            label(ax, 8.2, (8.0 - z1)*np.tan(3*th), "+1 (ν + f), 2θ_B", fontsize=8, ha="left")
            label(ax, -1.2, y_in - 0.35, "θ_B = λf/(2nv)", fontsize=8)
            _finish(ax, (-2.9, 11.0), (-2.6, 2.6), title)
        else:
            _beam_element(ax, -1.6, -(z1 + 1.6)*np.tan(th), th*180/np.pi, 1.2, "#8c6d1f", "polarizer", (0.0, -0.9))
            _ray(ax, [(z1, 0.0), (8.5, (8.5 - z1)*np.tan(th))], color="0.25", arrow_at=0)
            _ray(ax, [(z1, 0.0), (8.5, (8.5 - z1)*np.tan(4*th))], color="#d6604d", arrow_at=0)
            _beam_element(ax, 7.4, (7.4 - z1)*np.tan(4*th), 4*th*180/np.pi, 1.0, "#8c6d1f", "analyzer", (0.0, 0.8))
            label(ax, 8.7, (8.5 - z1)*np.tan(th), "white light, unchanged", fontsize=8, ha="left")
            label(ax, 8.7, (8.5 - z1)*np.tan(4*th), "λ(f), other polarization", fontsize=8, ha="left")
            label(ax, 2.5, -1.25, "TeO₂: anisotropic Bragg diffraction", fontsize=8)
            _finish(ax, (-2.9, 12.0), (-2.6, 2.8), title)
    else:
        raise ValueError("kind must be 'pockels', 'mzm', 'lc_cell', 'tn_cell', 'aom' or 'aotf'")


PUMP = "#5aa469"


def _level(ax, x0, x1, y, text=None, lw=2.0, color="0.2", fontsize=8, side="right"):
    ax.plot([x0, x1], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=4)
    if text:
        if side == "right":
            label(ax, x1 + 0.12, y, text, fontsize=fontsize, ha="left")
        else:
            label(ax, x0 - 0.12, y, text, fontsize=fontsize, ha="right")


def _population(ax, x0, x1, y, n, color="0.35"):
    for x in np.linspace(x0 + 0.15, x1 - 0.15, n) if n else []:
        ax.plot(x, y + 0.09, "o", color=color, ms=3.2, zorder=5)


def _mirror_block(ax, z, h, width=0.18, color="0.3", text=None, text_y=None, fontsize=8, coated=False):
    mpatches = _patches()
    ax.add_patch(mpatches.Rectangle((z - width/2, -h), width, 2*h, facecolor=GLASS if coated else color,
                                    edgecolor=EDGE if coated else color, zorder=4))
    if coated:
        ax.plot([z - width/2, z - width/2], [-h, h], color="#c9a227", lw=2.5, zorder=5)
    if text:
        label(ax, z, -h - 0.25 if text_y is None else text_y, text, fontsize=fontsize, va="top")


def laser_layout(ax, kind="end_pumped", title=None):
    """Sketch of laser level schemes and layouts (notebooks
    700 (laser fundamentals), 702 (Q-switching and mode-locking) and 703 (laser diodes)).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"levels", "end_pumped", "q_switched", "mode_locked", "diode"}, optional
        "levels": three and four level schemes side by side, pump and laser
        transitions and the populations at threshold. "end_pumped": a diode
        pumped solid-state laser, pump optics, a gain crystal with a
        dichroic coating, the cavity mode and the output coupler.
        "q_switched": the same cavity with a polarizer and a Pockels cell
        that hold the loss high until the switch opens. "mode_locked": a
        cavity with a saturable absorber mirror and the pulse that bounces
        in it, the output pulse train at the round-trip time. "diode": an
        edge emitting laser diode chip: p-i-n layers, the active stripe,
        cleaved facets and the elliptical, diverging output.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "levels":
        for x0, name, levels in ((0.0, "three level (ruby)", 3), (5.2, "four level (Nd:YAG)", 4)):
            ys = {3: (0.0, 2.2, 3.2), 4: (0.0, 0.7, 2.2, 3.2)}[levels]
            names = {3: ("1 ground = lower laser level", "2 upper laser level", "3 pump band"),
                     4: ("0 ground", "1 lower laser level", "2 upper laser level", "3 pump band")}[levels]
            for y, nm in zip(ys, names):
                _level(ax, x0, x0 + 1.8, y, nm, lw=6 if y == ys[-1] else 2)
            # pump
            arrow(ax, x0 + 0.35, 0.05, x0 + 0.35, ys[-1] - 0.05, color=PUMP, lw=2.0)
            label(ax, x0 + 0.2, ys[-1]/2, "pump", fontsize=8, color=PUMP, rotation=90, ha="right")
            # fast decay
            arrow(ax, x0 + 1.0, ys[-1] - 0.05, x0 + 1.0, ys[-2] + 0.05, color="0.4", lw=1.0)
            label(ax, x0 + 1.12, (ys[-1] + ys[-2])/2, "fast", fontsize=7, color="0.4", ha="left")
            lo = ys[0] if levels == 3 else ys[1]
            arrow(ax, x0 + 1.45, ys[-2] - 0.05, x0 + 1.45, lo + 0.05, color=LASER, lw=2.4)
            label(ax, x0 + 1.58, (ys[-2] + lo)/2 + 0.2, "laser", fontsize=8, color=LASER, ha="left")
            if levels == 4:
                arrow(ax, x0 + 1.0, ys[1] - 0.05, x0 + 1.0, 0.05, color="0.4", lw=1.0)
                label(ax, x0 + 1.12, 0.35, "fast", fontsize=7, color="0.4", ha="left")
                _population(ax, x0, x0 + 1.8, ys[2], 2)
                _population(ax, x0, x0 + 1.8, ys[0], 7)
                label(ax, x0 + 0.9, -0.55, "gain from the first excited atom on", fontsize=7)
            else:
                _population(ax, x0, x0 + 1.8, ys[1], 5)
                _population(ax, x0, x0 + 1.8, ys[0], 4)
                label(ax, x0 + 0.9, -0.55, "gain only after half the atoms are pumped", fontsize=7)
            label(ax, x0 + 0.9, 3.75, name, fontsize=9)
        _finish(ax, (-0.6, 9.9), (-0.9, 4.1), title)
        return
    if kind == "diode":
        # perspective-free side view of the chip and the output beam
        layers = [(-0.9, -0.25, "#d9c48a", "n-InP substrate"), (-0.25, -0.07, "#e9dcb3", "n cladding"),
                  (-0.07, 0.07, LASER, "active layer (MQW)"), (0.07, 0.3, "#d8e6c4", "p cladding"),
                  (0.3, 0.42, "#c9a227", "p contact")]
        for y0, y1, c, nm in layers:
            ax.add_patch(mpatches.Rectangle((0.0, y0), 5.0, y1 - y0, facecolor=c, edgecolor="0.4", lw=0.6,
                                            zorder=3))
        for y0, y1, c, nm in layers:
            label(ax, -0.15, (y0 + y1)/2, nm, fontsize=7, ha="right")
        ax.plot([0.0, 0.0], [-0.9, 0.42], color="0.15", lw=2.2, zorder=4)
        ax.plot([5.0, 5.0], [-0.9, 0.42], color="0.15", lw=2.2, zorder=4)
        label(ax, 0.0, -1.1, "cleaved facet\nR ≈ 0.32 (or HR)", fontsize=7, va="top")
        label(ax, 5.0, -1.1, "cleaved facet\nR ≈ 0.32", fontsize=7, va="top")
        label(ax, 2.5, -1.15, "L = 250 µm", fontsize=8, va="top")
        for x in np.linspace(0.3, 4.7, 23):
            ax.plot([x, x + 0.1], [-0.12, -0.08], color="0.25", lw=0.8, zorder=5)
        label(ax, 2.5, -0.5, "DFB: grating next to the active layer", fontsize=7, color="0.2")
        arrow(ax, 2.5, 0.95, 2.5, 0.45, color="0.3", lw=1.0)
        label(ax, 2.5, 1.12, "current I", fontsize=8)
        z = np.linspace(5.0, 7.8, 60)
        band(ax, z, 0.07 + 0.3*(z - 5.0), z, -0.07 - 0.3*(z - 5.0), color=LASER, alpha=0.25)
        label(ax, 6.9, -1.25, "fast axis: ≈ 35° FWHM\n(slow axis ≈ 10°)", fontsize=7)
        _finish(ax, (-2.6, 8.6), (-1.7, 1.6), title)
        return
    # cavities: z from 0 (rear mirror) to 8 (output coupler)
    h = 0.8
    if kind == "mode_locked":
        z_end = 8.0
    else:
        z_end = 8.0
    w0, zR = 0.18, 3.0
    z = np.linspace(0.6, z_end, 100)
    w = w0*np.sqrt(1 + ((z - 0.6)/zR)**2)
    band(ax, z, w, z, -w, color=LASER, alpha=0.22)
    if kind in ("end_pumped", "q_switched"):
        laser(ax, -1.6, 0.0, length=1.2, height=0.6, text="pump\ndiode", fontsize=7, color="0.35")
        zp = np.linspace(-1.6, 0.6, 30)
        band(ax, zp, 0.25 + 0*zp - 0.2*(zp + 1.6)/2.2, zp, -0.25 + 0.2*(zp + 1.6)/2.2, color=PUMP, alpha=0.3)
        lens(ax, -0.6, 0.45)
        label(ax, -1.0, -0.75, "808 nm", fontsize=7, color=PUMP)
        _block(ax, [(0.6, -0.45), (1.8, -0.45), (1.8, 0.45), (0.6, 0.45)], color="#f2d7d0", edge="0.4")
        ax.plot([0.6, 0.6], [-0.45, 0.45], color="#c9a227", lw=3.0, zorder=5)
        label(ax, 1.2, 0.75, "Nd:YVO₄", fontsize=8)
        label(ax, 0.6, -0.65, "HR 1064 nm,\nAR 808 nm", fontsize=7, va="top")
    else:
        _mirror_block(ax, 0.5, h, color="0.25", text="saturable absorber\nmirror (SESAM)", fontsize=7)
        _block(ax, [(2.2, -0.45), (3.6, -0.45), (3.6, 0.45), (2.2, 0.45)], color="#f2d7d0", edge="0.4")
        label(ax, 2.9, 0.75, "gain (Ti:sapphire,\nNd, Yb, Er)", fontsize=7, va="bottom")
        # bouncing pulse
        zz = np.linspace(4.2, 5.4, 60)
        ax.plot(zz, 0.6*np.exp(-((zz - 4.8)/0.18)**2), color=LASER, lw=1.5, zorder=6)
        arrow(ax, 5.3, 0.45, 6.0, 0.45, color=LASER, lw=1.0)
    if kind == "q_switched":
        _beam_element(ax, 3.6, 0.0, 0.0, 1.4, "#8c6d1f", "polarizer", (0.0, -0.95))
        _block(ax, [(4.6, -0.5), (6.0, -0.5), (6.0, 0.5), (4.6, 0.5)])
        label(ax, 5.3, -0.95, "Pockels cell", fontsize=8)
        label(ax, 5.3, 0.85, "V: high loss → 0 V: switch open", fontsize=7)
    ax.plot([z_end, z_end], [-h, h], color=EDGE, lw=1.0)
    _mirror_block(ax, z_end, h, width=0.16, coated=True, text="output coupler\nT = 2 to 20 %"
                  if kind != "mode_locked" else "output coupler", fontsize=7)
    if kind == "mode_locked":
        for k in range(4):
            zz = np.linspace(8.6 + 0.8*k, 9.0 + 0.8*k, 30)
            ax.plot(zz, 0.6*np.exp(-((zz - 8.8 - 0.8*k)/0.06)**2), color=LASER, lw=1.3)
        ax.plot([8.4, 11.6], [0, 0], color="0.6", lw=0.6)
        arrow(ax, 8.8, -0.35, 9.6, -0.35, color="0.3", style="<|-|>")
        label(ax, 9.2, -0.6, "T_rt = 2L/c", fontsize=7, va="top")
        _finish(ax, (-0.6, 11.9), (-1.6, 1.6), title)
    else:
        arrow(ax, 8.2, 0.0, 10.0, 0.0, color=LASER, lw=2.0)
        label(ax, 9.2, 0.3, "1064 nm", fontsize=8, color=LASER)
        _finish(ax, (-2.9, 10.3), (-1.7, 1.6), title)


def _photon(ax, z0, y0, z1, y1, color, n_waves=3.0, amplitude=0.07, lw=1.2, zorder=6):
    """A wiggly arrow from (z0, y0) to (z1, y1): a photon."""
    L = np.hypot(z1 - z0, y1 - y0)
    s = np.linspace(0, 1, 120)
    u = np.array([z1 - z0, y1 - y0])/L
    nrm = np.array([-u[1], u[0]])
    w = amplitude*np.sin(2*np.pi*n_waves*s)*np.clip(np.minimum(s, 1 - s)*8, 0, 1)
    z = z0 + (z1 - z0)*s*0.92 + nrm[0]*w
    y = y0 + (y1 - y0)*s*0.92 + nrm[1]*w
    ax.plot(z, y, color=color, lw=lw, zorder=zorder)
    ax.annotate("", xy=(z1, y1), xytext=(z[-1], y[-1]),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw), zorder=zorder)


def detector_layout(ax, kind="pin", title=None):
    """Sketch of photodetectors and photon experiments (notebook 730,
    detectors and photon statistics).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"pin", "hom"}, optional
        "pin": cross section of a reverse biased PIN photodiode with the
        anti-reflection coating, the thin p layer, the depleted intrinsic
        layer and the n substrate; blue light is absorbed near the surface,
        red light deep inside, infrared light beyond the cutoff passes; the
        photocurrent flows through the load resistor. "hom": the
        Hong-Ou-Mandel experiment, a pair of photons from a nonlinear
        crystal, one delayed by tau, meeting at a 50:50 beam splitter with
        two single-photon detectors and a coincidence counter.
    title : str, optional
    """

    mpatches = _patches()
    if kind == "pin":
        layers = [(2.6, 2.75, "#cfe3f3", "AR coating"), (2.25, 2.6, "#e7b9b0", "p⁺ (thin, 'dead')"),
                  (0.6, 2.25, "#f7f1e1", "i: depleted, field E"), (-0.4, 0.6, "#c6d7ec", "n⁺ substrate")]
        for y0, y1, c, nm in layers:
            ax.add_patch(mpatches.Rectangle((0.0, y0), 5.0, y1 - y0, facecolor=c, edgecolor="0.4",
                                            lw=0.6, zorder=3))
            label(ax, 5.15, (y0 + y1)/2, nm, fontsize=8, ha="left")
        for zc, depth, col, nm in ((0.8, 2.45, "#3b6fb6", "450 nm"), (2.0, 1.3, "#d6604d", "800 nm"),
                                   (3.2, 0.25, "#8e3b2f", "1000 nm")):
            _photon(ax, zc, 4.0, zc, depth, col)
            label(ax, zc, 4.2, nm, fontsize=8, color=col)
            ax.plot(zc - 0.12, depth - 0.08, "o", ms=5, color="0.15", zorder=7)
            ax.plot(zc + 0.12, depth - 0.08, "o", ms=5, mfc="white", mec="0.15", zorder=7)
        _photon(ax, 4.3, 4.0, 4.3, -0.9, "#6a3d9a")
        label(ax, 4.3, 4.2, "1300 nm", fontsize=8, color="#6a3d9a")
        label(ax, 4.45, -0.8, "below the gap:\npasses", fontsize=7, ha="left", color="#6a3d9a")
        arrow(ax, 1.4, 2.0, 1.4, 0.8, color="0.3", lw=0.9)
        label(ax, 1.5, 1.4, "e⁻", fontsize=8, ha="left")
        arrow(ax, 2.6, 0.9, 2.6, 2.1, color="0.3", lw=0.9)
        label(ax, 2.7, 1.5, "h⁺", fontsize=8, ha="left")
        # circuit: top contact, bias, load
        ax.plot([0.0, -0.9, -0.9], [2.68, 2.68, 1.9], color="0.2", lw=1.0)
        ax.add_patch(mpatches.Rectangle((-1.1, 0.9), 0.4, 1.0, facecolor="white", edgecolor="0.2",
                                        zorder=4))
        label(ax, -1.25, 1.4, "R_L", fontsize=8, ha="right")
        ax.plot([-0.9, -0.9, 0.0], [0.9, -0.4, -0.4], color="0.2", lw=1.0)
        label(ax, -0.95, -0.6, "reverse bias", fontsize=7, ha="left", va="top")
        _finish(ax, (-2.0, 7.6), (-1.2, 4.5), title)
        return
    if kind == "hom":
        _block(ax, [(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)], color="#f2d7d0", edge="0.4")
        label(ax, 0.0, -0.55, "χ⁽²⁾ crystal\n(SPDC)", fontsize=8, va="top")
        arrow(ax, -2.2, 0.0, -0.32, 0.0, color="#6a3d9a", lw=1.6)
        label(ax, -1.3, 0.3, "pump 405 nm", fontsize=8, color="#6a3d9a")
        # signal up, idler down, mirrors to the beam splitter at (5, 0)
        ax.plot([0.3, 2.2, 5.0], [0.12, 1.6, 0.0], color=LASER, lw=1.0, ls=":")
        ax.plot([0.3, 2.2, 5.0], [-0.12, -1.6, 0.0], color=LASER, lw=1.0, ls=":")
        _photon(ax, 0.5, 0.3, 1.9, 1.4, LASER, n_waves=2)
        _photon(ax, 0.5, -0.3, 1.9, -1.4, LASER, n_waves=2)
        mirror(ax, 2.2, 1.6, 0.6, 0.0, text=None)
        mirror(ax, 2.2, -1.6, 0.6, 0.0, text=None)
        _block(ax, [(2.0, 1.75), (2.4, 1.75), (2.4, 1.95), (2.0, 1.95)], color="0.6", edge="0.3")
        arrow(ax, 1.9, 2.15, 2.5, 2.15, color="0.3", style="<|-|>")
        label(ax, 2.2, 2.35, "delay τ", fontsize=8)
        beam_splitter(ax, 5.0, 0.0, 0.9, orientation="/", text="50:50", text_dy=-0.55)
        for s in (1, -1):
            ax.plot([5.0, 6.5], [0.0, 1.5*s], color=LASER, lw=1.0, ls=":")
            ax.add_patch(mpatches.FancyBboxPatch((6.5, 1.5*s - 0.25), 0.7, 0.5,
                                                 boxstyle="round,pad=0.02", facecolor="0.35",
                                                 edgecolor="0.2", zorder=4))
            label(ax, 6.85, 1.5*s, "SPAD", fontsize=7, color="white", zorder=5)
            ax.plot([7.2, 8.0, 8.0], [1.5*s, 1.5*s, 0.3*s], color="0.3", lw=1.0)
        ax.add_patch(mpatches.FancyBboxPatch((7.4, -0.3), 1.2, 0.6, boxstyle="round,pad=0.02",
                                             facecolor="white", edgecolor="0.3", zorder=4))
        label(ax, 8.0, 0.0, "coinc.", fontsize=8, zorder=5)
        label(ax, 5.0, 2.3, "identical photons leave together:\n|1,1⟩ → (|2,0⟩ + |0,2⟩)/√2",
              fontsize=8)
        _finish(ax, (-2.4, 9.0), (-2.2, 2.9), title)
        return
    raise ValueError("unknown kind " + repr(kind))


HYBRID_COLORS = {"blue": "#2a7ab9", "green": "#5aa469", "red": "#d6604d"}


def _kinoform_profile(z0, h, n_zones, depth, side=1.0, n=2001):
    """Outline (z, y) of a kinoform on the plane z = z0 between -h and h:
    sawtooth zones of the given depth with edges at h*sqrt(j/n_zones), the
    teeth towards +z (side=1) or -z."""

    y = np.linspace(-h, h, n)
    u = (y/h)**2*n_zones  # phase in zones
    frac = u - np.minimum(np.floor(u), n_zones - 1)

    return z0 + side*depth*(1 - frac), y


def _kinoform_plate(ax, z0, h, n_zones, depth, thickness, side=1.0, color=GLASS, zorder=3,
                    front=None):
    """A plate whose back (side=1, at z0) carries a kinoform; front: optional
    sag function of the front surface (a refracting lens) at z0 - thickness."""

    mpatches = _patches()
    zk, yk = _kinoform_profile(z0, h, n_zones, depth, side)
    yf = np.linspace(h, -h, 80)
    zf = z0 - thickness + (np.zeros_like(yf) if front is None else front(yf))
    poly = np.column_stack([np.concatenate([zk, zf]), np.concatenate([yk, yf])])
    ax.add_patch(mpatches.Polygon(poly, closed=True, facecolor=color, edgecolor=EDGE, lw=1.0,
                                  zorder=zorder))


def hybrid_lens_layout(ax, kind="hybrid", title=None):
    """Sketch of diffractive and hybrid lenses
    (notebook 422, hybrid diffractive lenses).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"refractive", "diffractive", "hybrid", "kinoform", "sweatt", "orders"}, optional
        "refractive": a glass lens focuses blue in front of red (normal
        dispersion, V > 0). "diffractive": a kinoform on a plate focuses red
        in front of blue, much more strongly (f ~ 1/lambda, V = -3.45).
        "hybrid": a plano-convex lens with a weak kinoform on its plane side
        brings blue and red to one focus. "kinoform": the zones of a
        diffractive lens, depth lambda_0/(n - 1), radii sqrt(2 j lambda_0 f),
        the local period and the local grating equation. "sweatt": the
        kinoform and its Sweatt model, a thin lens of a huge index N whose
        thickness gives the same optical path. "orders": the orders 0, 1 and
        2 of a kinoform focus at infinity, f and f/2.
    title : str, optional
    """

    mpatches = _patches()
    C = HYBRID_COLORS
    h = 1.2

    def converge(z_lens, foci, z_end, heights=(-h*0.85, h*0.85), lw=1.2):
        for col, zf in foci:
            for y0 in heights:
                ax.plot([-1.2, z_lens], [y0, y0], color="0.55", lw=0.9, zorder=1)
                s = -y0/(zf - z_lens)
                ax.plot([z_lens, z_end], [y0, y0 + s*(z_end - z_lens)], color=col, lw=lw,
                        alpha=0.9, zorder=2)
            ax.plot(zf, 0.0, "o", color=col, ms=4, zorder=4)

    if kind == "refractive":
        lens(ax, 0.0, h, thickness=0.35)
        converge(0.0, [(C["blue"], 4.0), (C["green"], 4.35), (C["red"], 4.6)], 5.6)
        label(ax, 0.0, -1.55, "glass lens, V > 0", fontsize=9)
        label(ax, 4.3, 0.55, "blue first", fontsize=8)
        _finish(ax, (-1.4, 5.8), (-1.9, 1.6), title)
    elif kind == "diffractive":
        _kinoform_plate(ax, 0.06, h, 6, 0.1, 0.12)
        converge(0.06, [(C["red"], 3.3), (C["green"], 4.35), (C["blue"], 5.4)], 5.8)
        label(ax, 0.0, -1.55, "kinoform, V = −3.45", fontsize=9)
        label(ax, 4.3, 0.55, "red first, f ∝ 1/λ", fontsize=8)
        _finish(ax, (-1.4, 6.0), (-1.9, 1.6), title)
    elif kind == "hybrid":
        R = 2.6
        front = lambda y: (R - np.sqrt(R**2 - y**2)) - (R - np.sqrt(R**2 - h**2))
        _kinoform_plate(ax, 0.1, h, 3, 0.07, 0.42, front=front)
        converge(0.1, [(C["blue"], 4.35), (C["green"], 4.35), (C["red"], 4.35)], 5.6)
        label(ax, 0.0, -1.55, "glass + weak kinoform", fontsize=9)
        label(ax, 4.35, 0.55, "one focus", fontsize=8)
        _finish(ax, (-1.4, 5.8), (-1.9, 1.6), title)
    elif kind == "kinoform":
        H = 2.0
        n_z = 5
        _kinoform_plate(ax, 0.6, H, n_z, 0.25, 0.5)
        edges = H*np.sqrt(np.arange(n_z + 1)/n_z)
        for r in edges[1:-1]:
            ax.plot([0.75, 1.15], [r, r], color="0.5", lw=0.6, ls=":")
        label(ax, 1.25, edges[1], "r₁ = √(2λ₀f)", fontsize=8, ha="left")
        label(ax, 1.25, edges[3], "r_j = √(2jλ₀f)", fontsize=8, ha="left")
        ax.annotate("", xy=(1.05, edges[-2]), xytext=(1.05, edges[-1]),
                    arrowprops=dict(arrowstyle="<->", color="0.3", lw=0.8))
        label(ax, 1.25, 0.5*(edges[-2] + edges[-1]), "local period Λ(r) = 2π/|φ′(r)|",
              fontsize=8, ha="left")
        ax.annotate("", xy=(0.6, -edges[-2] + 0.02), xytext=(0.95, -edges[-2] + 0.02),
                    arrowprops=dict(arrowstyle="<->", color="0.3", lw=0.8))
        label(ax, 1.05, -edges[-2], "depth λ₀/(n − 1)", fontsize=8, ha="left")
        label(ax, 4.3, -0.4, "local grating equation:\nn′ sin θ′ = n sin θ + mλ/Λ(r)",
              fontsize=9)
        label(ax, 4.3, 0.6, "phase φ(r) = Σ A_k (r/r_n)^(2k),\nwrapped to steps of 2π",
              fontsize=9)
        _finish(ax, (-0.5, 6.2), (-2.4, 2.4), title)
    elif kind == "sweatt":
        H = 1.6
        _kinoform_plate(ax, 0.6, H, 4, 0.3, 0.4)
        label(ax, 0.4, -2.0, "kinoform:\nzones of 2π", fontsize=8)
        arrow(ax, 1.4, 0.0, 2.4, 0.0, text="N → ∞", text_pos=(1.9, 0.25))
        # thin lens of huge index on the plate: (N - 1) t(r) = m lambda phi / 2 pi + const
        y = np.linspace(-H, H, 101)
        t = 0.18*(1 - (y/H)**2)
        ax.add_patch(mpatches.Polygon(np.column_stack([np.r_[3.0 + 0*y, (3.0 + t)[::-1]],
                                                       np.r_[y, y[::-1]]]), closed=True,
                                      facecolor="#f3d9c6", edgecolor=EDGE, lw=1.0, zorder=4))
        ax.add_patch(mpatches.Rectangle((2.6, -H), 0.4, 2*H, facecolor=GLASS, edgecolor=EDGE,
                                        lw=1.0, zorder=3))
        label(ax, 3.2, -2.0, "Sweatt model: a thin lens\nof index N(λ) − n ∝ λ", fontsize=8)
        label(ax, 4.9, 0.0, "(N − n) t(r) = mλφ(r)/2π\nsame rays, Seidel sums\nand colour",
              fontsize=8, ha="left")
        _finish(ax, (-0.3, 7.4), (-2.6, 2.0), title)
    elif kind == "orders":
        _kinoform_plate(ax, 0.06, h, 5, 0.1, 0.12)
        f = 2.6
        for m, col, zf in ((0, "0.55", None), (1, C["green"], f), (2, "#8e5ba8", f/2)):
            for y0 in (-h*0.85, h*0.85):
                ax.plot([-1.2, 0.06], [y0, y0], color="0.55", lw=0.9, zorder=1)
                if zf is None:
                    ax.plot([0.06, 5.6], [y0, y0], color=col, lw=1.0, ls="--", zorder=1)
                else:
                    s = -y0/(zf - 0.06)
                    z_end = min(5.6, 0.06 + 1.8*(zf - 0.06))
                    ax.plot([0.06, z_end], [y0, y0 + s*(z_end - 0.06)], color=col, lw=1.2,
                            zorder=2)
            if zf is not None:
                ax.plot(zf, 0.0, "o", color=col, ms=4, zorder=4)
                label(ax, zf, -1.6, "m = {}: f/{}".format(m, m) if m > 1 else "m = 1: f",
                      fontsize=8, color=col)
        label(ax, 4.8, 1.45, "m = 0: no power", fontsize=8, color="0.45")
        label(ax, 0.0, 1.6, "η_m = sinc²(α − m)", fontsize=8)
        _finish(ax, (-1.4, 5.8), (-2.0, 1.9), title)
    else:
        raise ValueError("kind must be 'refractive', 'diffractive', 'hybrid', 'kinoform', "
                         "'sweatt' or 'orders'")


# ------------------ notebook 832, litho stochastics, flare and focus blur

LITHO_COLORS = {"photon": "#7b4fb3", "acid": "#d6604d", "quencher": "#2a7ab9",
                "resist": "#f2e3b3", "resist_edge": "#a88a3c", "substrate": "#9a9a9a",
                "flare": "#e0a000", "blue": "#2a7ab9", "green": "#5aa469", "red": "#d6604d"}


def _rough_edge(y, x0, amplitude, seed, smooth=6):
    """A smoothed random edge x(y) about x0 (for drawings)."""

    rng = np.random.default_rng(seed)
    e = rng.standard_normal(len(y) + 2*smooth)
    k = np.exp(-0.5*(np.arange(-2*smooth, 2*smooth + 1)/smooth)**2)
    e = np.convolve(e, k/np.sqrt(np.sum(k**2)), mode="same")[smooth:-smooth]

    return x0 + amplitude*e/np.std(e)


def litho_stochastics_layout(ax, kind="shot_noise", title=None):
    """Sketch of stochastic effects, flare and focus blur in lithography
    (notebook 832, litho stochastics, flare and focus blur).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"shot_noise", "roughness", "contacts", "flare", "focus_blur"}, optional
        "shot_noise": photons arrive at random with a density that follows
        the aerial image, the absorbed ones turn acid generator into acid,
        the quencher is spread at random as well; the bake blurs both over
        the diffusion length. "roughness": a line seen from the top with
        rough edges, its CD, LER and LWR, and the PSD of the edge (flat
        below 1/(2 pi xi), falling with the exponent 2H + 1 above).
        "contacts": an array of contact holes with varying sizes (local
        CDU), a missing and two merged holes. "flare": a rough lens surface
        scatters a little of the light into a wide halo around every image
        point; the halo adds a background that grows with the open area of
        the mask. "focus_blur": the laser line spreads the wavelength, the
        axial colour of the lens turns it into a spread of foci, the stage
        moves the wafer up and down (z MSD) and sideways (xy MSD).
    title : str, optional
    """

    mpatches = _patches()
    C = LITHO_COLORS
    rng = np.random.default_rng(7)

    if kind == "shot_noise":
        u = np.linspace(-3.0, 3.0, 400)
        I = 0.5 - 0.45*np.cos(2*np.pi*u/3.0)
        ax.plot(u, 2.6 + 0.9*I, color="0.2", lw=1.3)
        label(ax, 3.25, 3.0, "aerial image I(x)", fontsize=8, ha="left")
        # photons with a density following I
        n = 70
        x_ph = rng.uniform(-3.0, 3.0, 4*n)
        keep = rng.uniform(0, 1, 4*n) < 0.5 - 0.45*np.cos(2*np.pi*x_ph/3.0)
        x_ph = x_ph[keep][:n]
        y_ph = rng.uniform(1.25, 2.35, len(x_ph))
        ax.plot(x_ph, y_ph, ".", color=C["photon"], ms=4)
        label(ax, 3.25, 1.85, "photons:\nPoisson, D/E_ph\nper area", fontsize=8, ha="left",
              color=C["photon"])
        # resist with acid and quencher
        ax.add_patch(mpatches.Rectangle((-3.0, 0.0), 6.0, 1.0, facecolor=C["resist"],
                                        edgecolor=C["resist_edge"], lw=1.0, zorder=1))
        ax.add_patch(mpatches.Rectangle((-3.0, -0.35), 6.0, 0.35, facecolor=C["substrate"],
                                        edgecolor="0.4", lw=0.8, zorder=1))
        x_a = x_ph[:int(0.6*len(x_ph))]
        y_a = rng.uniform(0.12, 0.88, len(x_a))
        ax.plot(x_a, y_a, "o", color=C["acid"], ms=3.5, zorder=3)
        x_q, y_q = rng.uniform(-2.9, 2.9, 14), rng.uniform(0.12, 0.88, 14)
        ax.plot(x_q, y_q, "s", color=C["quencher"], ms=3, zorder=3)
        for xa, ya in zip(x_a[:3], y_a[:3]):
            ax.add_patch(mpatches.Circle((xa, ya), 0.32, facecolor="none", edgecolor=C["acid"],
                                         lw=0.7, ls="--", zorder=2))
        label(ax, 3.25, 0.75, "acid (H⁺)", fontsize=8, ha="left", color=C["acid"])
        label(ax, 3.25, 0.35, "quencher", fontsize=8, ha="left", color=C["quencher"])
        label(ax, 3.25, -0.05, "- - diffusion\n    length", fontsize=8, ha="left", va="top",
              color=C["acid"])
        label(ax, 0.0, -0.6, "resist on the wafer: a few acids per nm² column", fontsize=8)
        _finish(ax, (-3.4, 5.4), (-0.85, 3.7), title)
    elif kind == "roughness":
        y = np.linspace(-2.0, 2.0, 300)
        left = _rough_edge(y, -0.6, 0.09, 1)
        right = _rough_edge(y, 0.6, 0.09, 2)
        ax.fill_betweenx(y, left, right, color=C["resist"], zorder=1)
        ax.plot(left, y, color=C["resist_edge"], lw=1.2, zorder=2)
        ax.plot(right, y, color=C["resist_edge"], lw=1.2, zorder=2)
        for x0 in (-0.6, 0.6):
            ax.plot([x0, x0], [-2.0, 2.0], color="0.4", lw=0.7, ls=":", zorder=3)
        arrow(ax, -0.6, -2.3, 0.6, -2.3, style="<|-|>", text="CD", text_pos=(0.0, -2.55))
        ax.annotate("", xy=(-0.6 - 0.27, 1.2), xytext=(-0.6 + 0.27, 1.2),
                    arrowprops=dict(arrowstyle="<->", color=C["acid"], lw=0.9))
        label(ax, -1.0, 1.2, "LER = 3σ\nof an edge", fontsize=8, ha="right", color=C["acid"])
        label(ax, 1.0, -1.0, "LWR = 3σ\nof the width", fontsize=8, ha="left", color=C["quencher"])
        label(ax, 0.0, 2.3, "line of resist, top view", fontsize=8)
        # PSD inset
        f = np.logspace(-1.5, 1.0, 100)
        p = 1/(1 + f**2)**1.0
        X, Y = 2.4 + 0.75*np.log10(f/10**-1.5), -1.6 + 0.7*(np.log10(p) + 2.0)*1.3
        ax.plot([2.4, 4.4], [-1.7, -1.7], color="0.3", lw=0.8)
        ax.plot([2.4, 2.4], [-1.7, 0.6], color="0.3", lw=0.8)
        ax.plot(X, Y, color="0.15", lw=1.4)
        label(ax, 3.4, -1.95, "log f", fontsize=8)
        label(ax, 2.25, -0.4, "log PSD", fontsize=8, rotation=90, ha="right")
        label(ax, 3.0, 0.55, "PSD(0)", fontsize=8)
        label(ax, 4.0, -0.3, "~ f^-(2H+1)", fontsize=8)
        x_c = 2.4 + 0.75*1.5
        ax.plot([x_c, x_c], [-1.7, 0.2], color="0.5", lw=0.7, ls=":")
        label(ax, x_c, -2.2, "1/(2πξ)", fontsize=8)
        _finish(ax, (-2.0, 4.8), (-2.8, 2.6), title)
    elif kind == "contacts":
        p = 1.0
        sizes = 0.3 + 0.06*rng.standard_normal((4, 4))
        sizes[0, 3] = 0.0
        for i in range(4):
            for j in range(4):
                x, y = i*p, j*p
                ax.add_patch(mpatches.Rectangle((x - 0.5, y - 0.5), 1.0, 1.0, facecolor=C["resist"],
                                                edgecolor="none", zorder=0))
                if (i, j) == (0, 3):
                    ax.add_patch(mpatches.Circle((x, y), 0.3, facecolor="none", edgecolor=C["acid"],
                                                 lw=1.0, ls="--", zorder=2))
                elif (i, j) in ((2, 0), (3, 0)):
                    continue
                else:
                    t = np.linspace(0, 2*np.pi, 60)
                    r = sizes[i, j]*(1 + 0.08*np.sin(3*t + i + 2*j) + 0.05*np.cos(5*t + j))
                    ax.add_patch(mpatches.Polygon(np.column_stack([x + r*np.cos(t), y + r*np.sin(t)]),
                                                  facecolor="white", edgecolor=C["resist_edge"],
                                                  lw=1.0, zorder=2))
        # merged pair
        t = np.linspace(0, 2*np.pi, 80)
        ax.add_patch(mpatches.Ellipse((2.5, 0.0), 1.55, 0.62, facecolor="white",
                                      edgecolor=C["resist_edge"], lw=1.0, zorder=2))
        label(ax, 1.0, 2.0 + 0.0, "", fontsize=8)
        arrow(ax, -0.9, 4.0, -0.25, 3.3, color=C["acid"], text="missing", text_pos=(-1.0, 4.2))
        arrow(ax, 2.5, -1.1, 2.5, -0.4, color=C["quencher"], text="merged",
              text_pos=(2.5, -1.3))
        label(ax, 4.0, 1.5, "local CDU =\n3σ of the\nhole CDs", fontsize=8, ha="left")
        _finish(ax, (-1.6, 5.2), (-1.6, 4.4), title)
    elif kind == "flare":
        lens(ax, 0.0, 1.3, thickness=0.4)
        lens(ax, 1.6, 1.3, thickness=0.4)
        y = np.linspace(-1.2, 1.2, 200)
        ax.plot(0.95 + 0.04*np.sin(37*y) + 0.02*np.sin(91*y), y, color=C["flare"], lw=1.0, zorder=4)
        label(ax, 0.95, -1.75, "rough surface, σ", fontsize=8, color=C["flare"])
        for y0 in (-0.9, 0.9):
            ax.plot([-1.6, 0.0], [y0, y0], color=IMAGING, lw=1.0)
            ax.plot([1.6, 5.0], [y0, 0.0 - 0.0*y0], color=IMAGING, lw=1.0)
            ax.plot([0.0, 1.6], [y0, y0], color=IMAGING, lw=1.0)
        for ang in (-0.35, -0.2, 0.15, 0.3, 0.45):
            ax.plot([0.95, 5.0], [0.4, 0.4 + 4.05*np.tan(ang)*0.6], color=C["flare"], lw=0.7,
                    ls="--")
        ax.plot([5.0, 5.0], [-1.6, 1.6], color="0.3", lw=2.0)
        label(ax, 5.0, -1.85, "wafer", fontsize=8)
        # image with halo
        r = np.linspace(-1.5, 1.5, 300)
        ax.plot(5.2 + 0.9*np.exp(-(r/0.08)**2) + 0.12, r, color="0.15", lw=1.0)
        ax.fill_betweenx(r, 5.2, 5.32, color=C["flare"], alpha=0.35)
        label(ax, 6.3, 0.8, "image\npeak", fontsize=8, ha="left")
        label(ax, 6.3, -0.9, "flare halo\nPSF ~ r^-β,\ntotal = TIS", fontsize=8, ha="left",
              color=C["flare"])
        label(ax, 1.2, 1.85, "TIS = (2π(n − 1)σ/λ)² per lens surface, (4πσ/λ)² per mirror",
              fontsize=8)
        _finish(ax, (-1.8, 7.9), (-2.2, 2.2), title)
    elif kind == "focus_blur":
        # laser line
        lam = np.linspace(-1.0, 1.0, 200)
        ax.plot(-3.4 + 1.2*lam, -0.9 + 1.1/(1 + (lam/0.2)**2), color="0.2", lw=1.2)
        for lv, col in ((-0.35, C["blue"]), (0.0, C["green"]), (0.35, C["red"])):
            ax.plot([-3.4 + 1.2*lv], [-0.9 + 1.1/(1 + (lv/0.2)**2)], "o", color=col, ms=4)
        label(ax, -3.4, -1.25, "laser line, FWHM Δλ", fontsize=8)
        lens(ax, 0.0, 1.3, thickness=0.4, text="lens with\naxial colour", text_y=-1.75)
        foci = ((C["blue"], 3.6), (C["green"], 3.9), (C["red"], 4.2))
        for col, zf in foci:
            for y0 in (-1.0, 1.0):
                ax.plot([-1.6, 0.0], [y0, y0], color="0.6", lw=0.8)
                ax.plot([0.0, 4.9], [y0, y0 - y0/zf*4.9], color=col, lw=1.0, alpha=0.9)
            ax.plot(zf, 0.0, "o", color=col, ms=3.5, zorder=5)
        arrow(ax, 3.6, 1.6, 4.2, 1.6, style="<|-|>", text="Δz = (dz/dλ) Δλ", text_pos=(3.9, 1.9))
        for zf in (3.6, 4.2):
            ax.plot([zf, zf], [0.1, 1.6], color="0.5", lw=0.6, ls=":")
        ax.plot([3.9, 3.9], [-1.4, 1.4], color="0.3", lw=2.0)
        arrow(ax, 4.45, -1.2, 3.35, -1.2, style="<|-|>", color=C["acid"])
        label(ax, 3.9, -1.5, "stage z MSD", fontsize=8, color=C["acid"])
        arrow(ax, 5.1, 0.35, 5.1, -0.35, style="<|-|>", color=C["quencher"])
        label(ax, 5.25, 0.0, "xy MSD", fontsize=8, ha="left", color=C["quencher"])
        _finish(ax, (-4.8, 6.4), (-2.0, 2.2), title)
    else:
        raise ValueError("kind must be 'shot_noise', 'roughness', 'contacts', 'flare' or "
                         "'focus_blur'")


# ------------------ notebook 411, multi-configuration optimization

MULTICONFIG_COLORS = {"shared": "#2a7ab9", "config": ("#d6604d", "#5aa469", "#8e5ba8"),
                      "merit": "#e0a000", "zero": "#f4f4f2"}


def multiconfig_layout(ax, kind="configurations", title=None):
    """Sketch of the optimization of several configurations of one lens
    (notebook 411, multi-configuration optimization).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"configurations", "jacobian", "overrides"}, optional
        "configurations": one prescription (radii, thicknesses, glasses) at
        three zoom positions that differ only in the air spaces; the
        residuals of all three enter one merit function. "jacobian": the
        block structure of the Jacobian: the shared variables act on the
        residuals of every configuration, a spacing of one configuration only
        on its own rows. "overrides": what a configuration may change: the
        zoom spacings, the object distance (focusing), the wavelength band
        (with a refocus) and the temperature (indices and spacings).
    title : str, optional
    """

    mpatches = _patches()
    C = MULTICONFIG_COLORS
    if kind == "configurations":
        h = 0.5
        row = 1.55
        gaps = (2.1, 1.2, 0.45)
        backs = (1.6, 2.0, 2.55)
        names = ("wide", "middle", "tele")
        for k, (g, b) in enumerate(zip(gaps, backs)):
            y0 = -k*row
            col = C["config"][k]
            zi = 4.3                  # the image plane stays, both groups move
            z2 = zi - b
            z1 = z2 - g
            ax.plot([-1.0, zi], [y0, y0], color="0.85", lw=0.6, zorder=1)
            p = _negative_lens(ax, z1, 0.95*h)
            p.set_xy(p.get_xy() + np.array([0.0, y0]))
            p = lens(ax, z2, 0.8*h)
            p.set_xy(p.get_xy() + np.array([0.0, y0]))
            # an axial beam: diverged by the front group, focused by the rear one
            y_in, y_rear = 0.28, 0.28 + 0.12*g
            for s in (1, -1):
                ax.plot([-1.0, z1, z2, zi], [y0 + s*y_in, y0 + s*y_in, y0 + s*y_rear, y0],
                        color=IMAGING, lw=0.9, zorder=2)
            ax.plot([zi, zi], [y0 - 0.45, y0 + 0.45], color="0.3", lw=1.5)
            arrow(ax, z1 + 0.12, y0 - 0.62, z2 - 0.12, y0 - 0.62, style="<|-|>", color=col)
            label(ax, 0.5*(z1 + z2), y0 - 0.85, "d{}".format(k + 1), fontsize=8, color=col)
            label(ax, -1.2, y0, names[k], fontsize=8, ha="right", color=col)
            arrow(ax, zi + 0.25, y0, 5.15, -row, color=col, lw=0.9)
        _box(ax, 6.65, -row, 2.9, 1.3, "one merit function",
             ["Σ_k w_k Σ_i r_ik²", "(all configurations)"], edgecolor=C["merit"],
             color="#fdf3dc")
        label(ax, 1.4, 0.95, "shared: radii, glass thicknesses, glasses", fontsize=8,
              color=C["shared"])
        label(ax, 1.4, -2*row - 1.25, "per configuration: spacings d_k, focus, aperture, field",
              fontsize=8, color=C["config"][0])
        _finish(ax, (-2.3, 8.4), (-2*row - 1.5, 1.25), title)
    elif kind == "jacobian":
        n_rows, n_shared, n_conf = 3, 5, 3
        w, hh = 0.42, 0.85            # cell width, height of a block of rows
        x0, y0 = 0.0, 0.0
        for k in range(n_rows):
            y = y0 - (k + 1)*hh
            for j in range(n_shared):
                ax.add_patch(mpatches.Rectangle((x0 + j*w, y), w, hh, facecolor=C["shared"],
                                                alpha=0.55, edgecolor="white", lw=1.0))
            for j in range(n_conf):
                on = j == k
                ax.add_patch(mpatches.Rectangle((x0 + (n_shared + j)*w, y), w, hh,
                                                facecolor=C["config"][k] if on else C["zero"],
                                                alpha=0.75 if on else 1.0,
                                                edgecolor="white" if on else "0.85", lw=1.0))
                if not on:
                    label(ax, x0 + (n_shared + j + 0.5)*w, y + hh/2, "0", fontsize=8,
                          color="0.6")
            label(ax, x0 - 0.15, y + hh/2, "residuals of\nconfiguration {}".format(k + 1),
                  fontsize=8, ha="right", color=C["config"][k])
        ax.add_patch(mpatches.Rectangle((x0, y0 - n_rows*hh), (n_shared + n_conf)*w, n_rows*hh,
                                        fill=False, edgecolor="0.3", lw=1.0))
        label(ax, x0 + n_shared*w/2, y0 + 0.3, "shared variables\n(radii, glasses...)",
              fontsize=8, color=C["shared"], va="bottom")
        label(ax, x0 + (n_shared + n_conf/2)*w, y0 + 0.3, "spacings\nd1  d2  d3", fontsize=8,
              color="0.25", va="bottom")
        label(ax, x0 + (n_shared + n_conf)*w + 0.3, y0 - n_rows*hh/2,
              "J = ∂r/∂x:\na shared column\nchanges every\nconfiguration,\na spacing only\nits own",
              fontsize=8, ha="left")
        _finish(ax, (-2.3, x0 + (n_shared + n_conf)*w + 2.4), (y0 - n_rows*hh - 0.3, 1.3),
                title)
    elif kind == "overrides":
        h = 0.42
        panels = (("zoom position", "air spaces d_k"), ("focus", "object distance, focus group"),
                  ("wavelength band", "λ set, refocus"), ("temperature", "n(T), spacings"))
        for k, (name, what) in enumerate(panels):
            x = 3.0*k
            col = C["config"][k % 3] if k < 3 else "#e0a000"
            if k == 0:
                _negative_lens(ax, x - 0.5, h)
                lens(ax, x + 0.1, h)
                lens(ax, x + 0.45, h, color="#f6d7d0", edgecolor=col)
                arrow(ax, x + 0.15, -0.7, x + 0.5, -0.7, color=col)
            elif k == 1:
                lens(ax, x, h)
                for y in (-0.3, 0.3):
                    ax.plot([x - 1.1, x], [0.0, y], color=IMAGING, lw=0.8)
                ax.plot(x - 1.1, 0.0, "o", color=col, ms=3)
                for y in (-0.3, 0.3):
                    ax.plot([x, x + 1.0], [y, 0.0], color=IMAGING, lw=0.8)
            elif k == 2:
                lens(ax, x - 0.3, h)
                for c, zf in (("#2a7ab9", 0.75), ("#d6604d", 1.05)):
                    for y in (-0.3, 0.3):
                        ax.plot([x - 1.1, x - 0.3, x - 0.3 + zf], [y, y, 0.0], color=c, lw=0.8)
                ax.plot([x + 0.45, x + 0.45], [-0.35, 0.35], color="#2a7ab9", lw=1.2)
                ax.plot([x + 0.75, x + 0.75], [-0.35, 0.35], color="#d6604d", lw=1.2)
            else:
                lens(ax, x, h, color="#fbe3c4", edgecolor=col)
                label(ax, x + 0.6, 0.25, "T₁ … T₃", fontsize=8, ha="left", color=col)
                label(ax, x + 0.6, -0.2, "dn/dT, α", fontsize=8, ha="left", color=col)
            label(ax, x, 0.85, name, fontsize=9)
            label(ax, x, -1.05, what, fontsize=8, color="0.3")
        _finish(ax, (-1.4, 10.4), (-1.35, 1.15), title)
    else:
        raise ValueError("kind must be 'configurations', 'jacobian' or 'overrides'")


EUV_COLORS = {"mo": "#5a6f8f", "si": "#e8d7a8", "ru": "#b07a3a", "absorber": "#3a3a3a",
              "substrate": "#c9c9c9", "light": "#7b4fb3", "reflected": "#2a7ab9",
              "shadow": "#d6604d", "plane": "#1baf7a"}


def euv_layout(ax, kind="multilayer", title=None):
    """Sketches of EUV optics.

    Used in notebooks 840 (EUV multilayers and reflective masks) and
    841 (EUV projector and pupil).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"multilayer", "mask", "anamorphic"}, optional
        "multilayer": a Mo/Si stack with a Ru capping layer on a substrate;
        an incident wave is reflected a little at every interface, and the
        partial waves add up in phase when the period is half the
        wavelength along the normal (Bragg). "mask": a reflective mask lit
        at the chief ray angle of 6 degrees; the absorber casts shadows on
        the multilayer, more for lines across the plane of incidence than
        for lines along it, and the reflection seems to come from an
        effective mirror plane inside the multilayer. "anamorphic": the
        cones of illumination and imaging at the mask for NA 0.33 with 4x,
        NA 0.55 with 4x (overlapping at 6 degrees) and NA 0.55 with 4x in x
        and 8x in y (elliptical cones that fit at about 5.4 degrees), and
        the field on the mask.
    title : str, optional
    """

    mpatches = _patches()
    C = EUV_COLORS

    if kind == "multilayer":
        w, h_mo, h_si = 7.0, 0.16, 0.24
        y = 0.0
        ax.add_patch(mpatches.Rectangle((0, -0.6), w, 0.6, facecolor=C["substrate"], edgecolor="0.4",
                                        lw=0.8))
        tops = []
        for k in range(8):
            ax.add_patch(mpatches.Rectangle((0, y), w, h_mo, facecolor=C["mo"], lw=0))
            y += h_mo
            ax.add_patch(mpatches.Rectangle((0, y), w, h_si, facecolor=C["si"], lw=0))
            y += h_si
            tops.append(y)
        ax.add_patch(mpatches.Rectangle((0, y), w, 0.12, facecolor=C["ru"], lw=0))
        y_top = y + 0.12
        label(ax, -0.15, -0.3, "substrate\n(low expansion glass)", fontsize=8, ha="right")
        label(ax, -0.15, 1.6, "40 pairs\nMo / Si,\nperiod d ≈ 6.9 nm", fontsize=8, ha="right")
        label(ax, -0.15, y_top + 0.05, "Ru cap 2.5 nm", fontsize=8, ha="right", color=C["ru"])
        # incident and partial reflected waves
        z_hit = [1.6 + 0.35*k for k in range(6)]
        for k, zh in enumerate(z_hit):
            yy = y_top - 0.4*k
            ax.plot([zh - 1.0, zh], [yy + 1.0*2.0, yy], color=C["light"], lw=1.0, alpha=0.9 if k == 0 else 0.45)
            ax.plot([zh, zh + 1.0], [yy, yy + 1.0*2.0], color=C["reflected"], lw=2.0 - 0.25*k,
                    alpha=0.9)
        label(ax, 0.6, y_top + 2.3, "incident 13.5 nm", fontsize=8, color=C["light"])
        label(ax, 3.9, y_top + 2.4, "partial reflections\nadd in phase:\n2 d cos θ ≈ λ", fontsize=8,
              color=C["reflected"], ha="left")
        arrow(ax, w + 0.25, tops[3] - h_si - h_mo, w + 0.25, tops[3], color="0.2", style="<|-|>")
        label(ax, w + 0.4, tops[3] - 0.2, "d", fontsize=9, ha="left")
        _finish(ax, (-3.2, 8.4), (-0.8, y_top + 2.9), title)

    elif kind == "mask":
        w = 9.0
        ax.add_patch(mpatches.Rectangle((0, -1.4), w, 1.4, facecolor=C["si"], edgecolor="0.4", lw=0.8))
        for k in range(6):
            ax.plot([0, w], [-1.4 + 0.23*k, -1.4 + 0.23*k], color=C["mo"], lw=1.2)
        z_eff = -0.75
        ax.plot([0, w], [z_eff, z_eff], color=C["plane"], ls="--", lw=1.2)
        label(ax, w + 0.1, z_eff, "effective\nmirror plane", fontsize=8, ha="left", color=C["plane"])
        label(ax, w + 0.1, -1.25, "multilayer", fontsize=8, ha="left")
        t_abs = 0.9
        for x0 in (1.5, 5.0):
            ax.add_patch(mpatches.Rectangle((x0, 0), 1.5, t_abs, facecolor=C["absorber"], lw=0))
        label(ax, 2.25, t_abs + 0.25, "absorber\n(TaBN 60 nm)", fontsize=8)
        a = np.radians(14.0)          # exaggerated chief ray angle
        L = 3.4
        for x0 in (3.6, 4.4, 7.4):
            ax.plot([x0 - L*np.sin(a), x0], [L*np.cos(a), 0], color=C["light"], lw=1.0)
            ax.plot([x0, x0 + L*np.sin(a)], [0, L*np.cos(a)], color=C["reflected"], lw=1.0)
        # shadow behind the right edge of the first absorber
        s = t_abs*np.tan(a)
        ax.add_patch(mpatches.Polygon([(3.0, 0), (3.0 + s, 0), (3.0, t_abs)], closed=True,
                                      facecolor=C["shadow"], alpha=0.5, lw=0))
        ax.add_patch(mpatches.Polygon([(5.0, 0), (5.0 - s, 0), (5.0, t_abs)], closed=True,
                                      facecolor=C["shadow"], alpha=0.5, lw=0))
        label(ax, 4.0, -1.75, "shadowed: 2 t tan(CRA) per line", fontsize=8, color=C["shadow"])
        ax.plot([4.4, 4.4], [0, 3.2], color="0.5", lw=0.6, ls=":")
        label(ax, 4.0, 3.45, "CRA 6°", fontsize=8)
        label(ax, 0.6, 3.0, "illumination", fontsize=8, color=C["light"])
        label(ax, 8.4, 3.0, "to the\nprojector", fontsize=8, color=C["reflected"])
        _finish(ax, (-0.4, 11.0), (-2.0, 3.8), title)

    elif kind == "anamorphic":
        t = np.linspace(0, 2*np.pi, 200)
        cases = [("NA 0.33, 4x", 0.33/4, 0.33/4, 6.0, 0.0),
                 ("NA 0.55, 4x", 0.55/4, 0.55/4, 6.0, 0.36),
                 ("NA 0.55, 4x / 8x", 0.55/4, 0.55/8, 5.355, 0.72)]
        for name, ax_x, ax_y, cra, x0 in cases:
            c = np.sin(np.radians(cra))
            ax.fill(x0 + ax_x*np.cos(t), c + ax_y*np.sin(t), color=C["reflected"], alpha=0.3)
            ax.fill(x0 + ax_x*np.cos(t), -c + ax_y*np.sin(t), color=C["light"], alpha=0.3)
            ax.plot(x0 + ax_x*np.cos(t), c + ax_y*np.sin(t), color=C["reflected"], lw=1.0)
            ax.plot(x0 + ax_x*np.cos(t), -c + ax_y*np.sin(t), color=C["light"], lw=1.0)
            ax.plot([x0], [0], "+", color="0.3")
            label(ax, x0, 0.3, name, fontsize=9)
            if ax_y > c:
                label(ax, x0 + ax_x + 0.02, 0.0, "overlap", fontsize=8, color=C["shadow"], ha="left")
        label(ax, -0.2, 0.105, "imaging", fontsize=8, color=C["reflected"], ha="right")
        label(ax, -0.2, -0.105, "illumination", fontsize=8, color=C["light"], ha="right")
        label(ax, 0.36, -0.3, "direction cosines at the mask (y: plane of incidence)", fontsize=8)
        _finish(ax, (-0.45, 0.95), (-0.36, 0.36), title)
    else:
        raise ValueError("unknown kind {!r}".format(kind))


# ------------------ notebook 462, local plane interface approximation


def mask_making_layout(ax, kind="process", title=None):
    """Sketches of mask making and its effects on the wafer (notebook 816,
    mask making effects).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"process", "scattering", "corners", "chain", "alt_psm"}, optional
        "process": cross sections of the binary mask process: blank with
        chrome and resist, e-beam write, develop, chrome etch, strip.
        "scattering": electron paths in the resist and the blank, the
        forward blur alpha and the backscatter range beta, and the double
        Gaussian point spread function on a log scale. "corners": the top
        view of a drawn rectangle, an L shape and a small contact against
        the made shapes: corner pullback, filled concave corner, a contact
        that becomes nearly round, a line end that pulls back. "chain":
        drawn CD, writer (mask linearity), mask CD error map over the plate,
        4x projection (MEEF) and the wafer CD error map. "alt_psm": the two
        writes of an alternating PSM: chrome openings, then the second
        write over the shifter openings and the quartz etch, with the CD
        and etch depth errors of the second pass.
    title : str, optional
    """

    mp = _patches()
    C = LITHO_COLORS
    QUARTZ, CHROME, RESIST, EBEAM = GLASS, "0.3", C["resist"], "#2a7ab9"
    rng = np.random.default_rng(3)

    def blank(z0, w, chrome=None, resist=None, y0=0.0):
        # quartz with optional chrome and resist strips [(a, b), ...] on top
        ax.add_patch(mp.Rectangle((z0, y0 - 0.7), w, 0.7, facecolor=QUARTZ, edgecolor=EDGE, lw=0.7))
        for a, b in (chrome or ()):
            ax.add_patch(mp.Rectangle((z0 + a, y0), b - a, 0.14, facecolor=CHROME, edgecolor="0.2", lw=0.5))
        for a, b in (resist or ()):
            ax.add_patch(mp.Rectangle((z0 + a, y0 + 0.14), b - a, 0.3, facecolor=RESIST,
                                      edgecolor=C["resist_edge"], lw=0.6))

    if kind == "process":
        w, gap = 2.2, 0.55
        steps = [("1  blank: quartz,\nchrome, e-beam resist", [(0, w)], [(0, w)], False),
                 ("2  e-beam write\n(the openings)", [(0, w)], [(0, w)], True),
                 ("3  develop", [(0, w)], [(0, 0.7), (1.5, w)], False),
                 ("4  chrome etch", [(0, 0.7), (1.5, w)], [(0, 0.7), (1.5, w)], False),
                 ("5  strip: the mask", [(0, 0.7), (1.5, w)], [], False)]
        for k, (text, cr, rs, write) in enumerate(steps):
            z0 = k*(w + gap)
            blank(z0, w, cr, rs)
            if write:
                ax.add_patch(mp.Rectangle((z0 + 0.7, 0.14), 0.8, 0.3, facecolor="#e8b07a",
                                          edgecolor="none", alpha=0.8))
                for zz in (z0 + 0.85, z0 + 1.1, z0 + 1.35):
                    arrow(ax, zz, 1.25, zz, 0.5, color=EBEAM, lw=1.2)
                label(ax, z0 + 1.1, 1.45, "e⁻ beam", fontsize=8, color=EBEAM)
            label(ax, z0 + w/2, -0.95, text, fontsize=8, va="top")
            if k < len(steps) - 1:
                arrow(ax, z0 + w + 0.08, 0.0, z0 + w + gap - 0.08, 0.0, color="0.5")
        z0 = 4*(w + gap)
        label(ax, z0 + 1.1, 0.75, "opening: CD,\ncorners, errors", fontsize=8, color=C["red"])
        _finish(ax, (-0.2, 5*w + 4*gap + 0.2), (-2.0, 1.75), title)
    elif kind == "scattering":
        # electron paths: a narrow forward cone in the resist, wide backscatter in the blank
        ax.add_patch(mp.Rectangle((-3.0, -2.6), 6.0, 2.6, facecolor=QUARTZ, edgecolor=EDGE, lw=0.7))
        ax.add_patch(mp.Rectangle((-3.0, 0.0), 6.0, 0.12, facecolor=CHROME, edgecolor="0.2", lw=0.5))
        ax.add_patch(mp.Rectangle((-3.0, 0.12), 6.0, 0.4, facecolor=RESIST, edgecolor=C["resist_edge"],
                                  lw=0.6))
        arrow(ax, 0.0, 1.6, 0.0, 0.55, color=EBEAM, lw=2.0)
        label(ax, 0.1, 1.45, "50 kV beam", fontsize=8, ha="left", color=EBEAM)
        for _ in range(26):
            p = np.array([rng.normal(0, 0.03), 0.52])
            d = np.array([rng.normal(0, 0.08), -1.0])
            pts = [p.copy()]
            for _ in range(40):
                d = d + rng.normal(0, 0.35 if p[1] < 0 else 0.06, 2)
                d /= np.linalg.norm(d)
                p = p + 0.12*d
                pts.append(p.copy())
                if p[1] > 0.52 or p[1] < -2.55 or abs(p[0]) > 2.9:
                    break
            pts = np.array(pts)
            ax.plot(pts[:, 0], pts[:, 1], color=C["red"], lw=0.5, alpha=0.6)
        ax.annotate("", (-0.25, 0.32), (-1.3, 0.85), arrowprops=dict(arrowstyle="-|>", color="0.15", lw=0.8))
        label(ax, -1.35, 0.95, "α: forward blur in the resist (~30 nm)", fontsize=8, ha="right", va="bottom")
        ax.annotate("", (-2.3, -2.0), (2.3, -2.0), arrowprops=dict(arrowstyle="<->", color="0.15", lw=0.8))
        label(ax, 0.0, -2.2, "β: backscatter range (~10 µm at 50 kV)", fontsize=8, va="top")
        label(ax, 2.95, -0.4, "blank", fontsize=8, ha="right")
        # the PSF on a log scale
        z0 = 4.0
        r = np.linspace(-2.6, 2.6, 400)
        a, b, eta = 0.12, 1.2, 0.7
        psf = (np.exp(-r**2/a**2)/a**2 + eta*np.exp(-r**2/b**2)/b**2)/(1 + eta)
        y = np.log10(psf/psf.max())
        ax.plot(z0 + 2.6 + r, -2.6 + 3.6*(y + 4)/4, color="0.2", lw=1.3)
        ax.plot([z0, z0 + 5.2], [-2.6, -2.6], color="0.5", lw=0.6)
        label(ax, z0 + 2.6, 1.25, "PSF = [G_α + η G_β]/(1 + η)", fontsize=8.5)
        label(ax, z0 + 3.0, 0.6, "forward peak", fontsize=8, ha="left")
        label(ax, z0 + 4.35, -1.3, "backscatter\nshoulder η", fontsize=8, ha="left")
        label(ax, z0 + 2.6, -2.8, "distance r from the beam (dose on a log scale)", fontsize=8, va="top")
        _finish(ax, (-3.3, 9.6), (-3.1, 1.8), title)
    elif kind == "corners":
        def outline(P, **kw):
            P = np.vstack([P, P[:1]])
            ax.plot(P[:, 0], P[:, 1], **kw)

        def rounded_rect(x0, y0, a, b, r, n=12):
            pts = []
            for cx, cy, a0 in ((x0 + a/2 - r, y0 + b/2 - r, 0), (x0 - a/2 + r, y0 + b/2 - r, 90),
                               (x0 - a/2 + r, y0 - b/2 + r, 180), (x0 + a/2 - r, y0 - b/2 + r, 270)):
                t = np.radians(a0 + np.linspace(0, 90, n))
                pts.extend(np.column_stack([cx + r*np.cos(t), cy + r*np.sin(t)]))
            return np.array(pts)

        # a line end
        ax.add_patch(mp.Rectangle((-0.4, -1.8), 0.8, 3.4, facecolor="0.88", edgecolor="0.6", lw=0.6))
        P = rounded_rect(0.0, -0.13, 0.8, 3.2, 0.3)
        outline(P, color=C["red"], lw=1.6)
        label(ax, 0.0, 2.05, "line end: rounded,\npulls back", fontsize=8)
        # an L shape
        L = np.array([[1.5, -1.8], [3.9, -1.8], [3.9, -1.0], [2.3, -1.0], [2.3, 1.6], [1.5, 1.6]])
        ax.add_patch(mp.Polygon(L, facecolor="0.88", edgecolor="0.6", lw=0.6))
        t = np.linspace(0, 1, 200)
        # made: convex corners cut, the concave corner filled (a sketch, not a simulation)
        made = []
        for k in range(len(L)):
            A, B, Cc = L[k - 1], L[k], L[(k + 1) % len(L)]
            u, v = (B - A)/np.linalg.norm(B - A), (Cc - B)/np.linalg.norm(Cc - B)
            r = 0.28
            T1, T2 = B - r*u, B + r*v
            c = T1 + r*v
            a1 = np.arctan2(*(T1 - c)[::-1])
            da = (np.arctan2(*(T2 - c)[::-1]) - a1 + np.pi) % (2*np.pi) - np.pi
            aa = a1 + da*np.linspace(0, 1, 10)
            made.extend(np.column_stack([c[0] + r*np.cos(aa), c[1] + r*np.sin(aa)]))
        outline(np.array(made), color=C["red"], lw=1.6)
        label(ax, 3.2, 1.35, "L: outer corners cut,\ninner corner filled", fontsize=8)
        ax.annotate("", (2.3 + 0.08, -1.0 + 0.08), (2.85, -0.45),
                    arrowprops=dict(arrowstyle="-|>", color="0.2", lw=0.8))
        label(ax, 2.9, -0.4, "fill", fontsize=8, ha="left")
        # a contact
        ax.add_patch(mp.Rectangle((4.8, -0.45), 0.9, 0.9, facecolor="0.88", edgecolor="0.6", lw=0.6))
        P = rounded_rect(5.25, 0.0, 0.88, 0.88, 0.38)
        outline(P, color=C["red"], lw=1.6)
        label(ax, 5.25, 0.85, "small contact:\nnearly round,\nless area", fontsize=8, va="bottom")
        # a corner in detail
        z0, y0, s_, R = 7.0, -1.6, 2.4, 1.1
        ax.add_patch(mp.Rectangle((z0, y0), s_, s_, facecolor="0.88", edgecolor="0.6", lw=0.6))
        c = np.array([z0 + s_ - R, y0 + s_ - R])
        t = np.linspace(np.pi/2, 0, 40)
        arc = np.column_stack([c[0] + R*np.cos(t), c[1] + R*np.sin(t)])
        P = np.vstack([[z0, y0 + s_], arc, [z0 + s_, y0]])
        ax.plot(P[:, 0], P[:, 1], color=C["red"], lw=1.6)
        corner = np.array([z0 + s_, y0 + s_])
        on_arc = c + R*np.array([1, 1])/np.sqrt(2)
        ax.plot([corner[0], on_arc[0]], [corner[1], on_arc[1]], color="0.15", lw=1.0)
        label(ax, corner[0] + 0.05, corner[1] + 0.1, "pullback 0.77σ", fontsize=8, ha="left")
        q = c + R*np.array([np.cos(np.radians(20)), np.sin(np.radians(20))])
        ax.plot([c[0], q[0]], [c[1], q[1]], color="0.15", lw=0.8, ls="--")
        ax.plot(*c, "o", color="0.15", ms=2.5)
        label(ax, c[0] - 0.1, c[1] - 0.2, "equivalent radius 1.86σ", fontsize=8, ha="center", va="top")
        label(ax, z0 + 1.2, y0 - 0.3, "a corner: blur σ", fontsize=8, va="top")
        ax.plot([], [], color="0.6", lw=4, label="drawn")
        ax.plot([], [], color=C["red"], lw=1.6, label="made")
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        _finish(ax, (-0.8, 10.6), (-2.3, 2.6), title)
    elif kind == "chain":
        boxes = [(0.0, "drawn CD", "layout"), (2.6, "made mask CD", "writer: blur, PEC,\nlinearity, corners"),
                 (5.2, "mask CD error\nmap", "signature, loading,\nrandom"), (7.8, "wafer CD", "4x projection:\n× MEEF")]
        for z, top, bottom in boxes:
            ax.add_patch(mp.FancyBboxPatch((z, -0.4), 1.9, 0.8, boxstyle="round,pad=0.05",
                                           facecolor="#eef4fa", edgecolor=EDGE, lw=0.8))
            label(ax, z + 0.95, 0.0, top, fontsize=8.5)
            label(ax, z + 0.95, -0.7, bottom, fontsize=8, va="top", color="0.35")
        for z in (1.95, 4.55, 7.15):
            arrow(ax, z, 0.0, z + 0.6, 0.0, color="0.4")
        # small field maps: mask and wafer, same pattern, wafer scaled by the MEEF
        x, y = np.meshgrid(np.linspace(-1, 1, 40), np.linspace(-1, 1, 50))
        f = 0.3*(x**2 + y**2) + 0.15*np.sin(3*x + 1)*np.cos(2*y)
        for z, scale, text in ((5.35, 1.0, "mask: δCD"), (7.95, 3.0, "wafer: MEEF × δCD")):
            ax.imshow(scale*(f - f.mean()), extent=(z, z + 1.6, 1.0, 2.6), cmap="RdBu_r", vmin=-1.0,
                      vmax=1.0, origin="lower", zorder=2)
            label(ax, z + 0.8, 2.75, text, fontsize=8, va="bottom")
        label(ax, 1.5, 1.8, "lines: MEEF ≈ 1–2\ncontacts: MEEF ≈ 4–5", fontsize=8.5, color=C["red"])
        _finish(ax, (-0.3, 10.0), (-1.6, 3.2), title)
    elif kind == "alt_psm":
        w, gap = 3.0, 0.7
        # 1: chrome openings written and etched; 2: second write over the shifter; 3: quartz etch
        z0 = 0.0
        blank(z0, w, [(0, 0.6), (1.2, 1.8), (2.4, w)], [])
        label(ax, z0 + 0.9, 0.45, "0°", fontsize=8)
        label(ax, z0 + 2.1, 0.45, "180°", fontsize=8)
        label(ax, z0 + w/2, -0.95, "1  first write: all openings\nin the chrome", fontsize=8, va="top")
        z0 = w + gap
        blank(z0, w, [(0, 0.6), (1.2, 1.8), (2.4, w)], [(0, 1.5), (2.7, w)])
        for zz in (z0 + 1.75, z0 + 2.1, z0 + 2.45):
            arrow(ax, zz, 1.3, zz, 0.55, color=EBEAM, lw=1.2)
        ax.annotate("", (z0 + 1.5, 0.62), (z0 + 2.7, 0.62),
                    arrowprops=dict(arrowstyle="<->", color="0.2", lw=0.7))
        label(ax, z0 + 2.75, 0.95, "oversized:\nchrome sets the CD", fontsize=7.5, ha="left")
        label(ax, z0 + w/2, -0.95, "2  second write: resist opened\nover the shifter (oversized)",
              fontsize=8, va="top")
        z0 = 2*(w + gap)
        ax.add_patch(mp.Rectangle((z0, -0.7), w, 0.7, facecolor=QUARTZ, edgecolor=EDGE, lw=0.7))
        ax.add_patch(mp.Rectangle((z0 + 1.8, -0.4), 0.6, 0.4, facecolor="white", edgecolor=EDGE, lw=0.7))
        for a, b in ((0, 0.6), (1.2, 1.8), (2.4, w)):
            ax.add_patch(mp.Rectangle((z0 + a, 0), b - a, 0.14, facecolor=CHROME, edgecolor="0.2", lw=0.5))
        ax.annotate("", (z0 + 2.55, 0.0), (z0 + 2.55, -0.4),
                    arrowprops=dict(arrowstyle="<->", color=C["red"], lw=0.8))
        label(ax, z0 + 2.6, -0.2, "depth d:\nphase error", fontsize=8, ha="left", color=C["red"])
        ax.annotate("", (z0 + 1.82, -0.25), (z0 + 1.2, -0.45), arrowprops=dict(arrowstyle="-|>", color=C["red"], lw=0.8))
        label(ax, z0 + 1.15, -0.5, "trench CD,\nundercut", fontsize=7.5, ha="right", color=C["red"])
        label(ax, z0 + w/2, -0.95, "3  quartz etch, strip:\n180° spaces", fontsize=8, va="top")
        for k in range(2):
            arrow(ax, (k + 1)*w + k*gap + 0.08, 0.0, (k + 1)*(w + gap) - 0.08, 0.0, color="0.5")
        _finish(ax, (-0.2, 3*w + 2*gap + 1.0), (-1.9, 1.6), title)
    else:
        raise ValueError("kind must be 'process', 'scattering', 'corners', 'chain' or 'alt_psm'")


def _surface_hits(h_fun, dh_fun, z0, y, d=np.array([1.0, 0.0]), n1=1.5, n2=1.0):
    """Ray (z0, y) along d meets z = h_fun(y) (fixed point iteration);
    returns the hit point, the unit normal (towards -z) and the refracted
    direction."""
    p = np.array([z0, y], dtype=float)
    s = 0.0
    for _ in range(50):
        q = p + s*d
        s = s + (h_fun(q[1]) - q[0])/(d[0] - dh_fun(q[1])*d[1])
    q = p + s*d
    nrm = np.array([-1.0, dh_fun(q[1])])
    nrm = nrm/np.linalg.norm(nrm)
    k = 1 - (n1/n2)**2*(1 - np.dot(nrm, d)**2)
    d2 = refract(d, nrm, n1, n2) if k > 0 else None
    return q, nrm, d2


def lpia_principle(ax, kind="lpia", title=None):
    """Sketch of a structured interface (glass on the left, air on the
    right, light along z) in the thin element approximation (kind="tea":
    the rays cross the profile straight and get its optical thickness as a
    phase in one plane) or in the local plane interface approximation
    (kind="lpia": every local plane wave is refracted at the tangent plane
    where it meets the surface, with the Fresnel coefficients of that
    plane, and goes straight on to an output plane behind the profile).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"lpia", "tea"}, optional
    title : str, optional
    """

    mpatches = _patches()
    P, d = 2.0, 0.55
    h_fun = lambda y: d/2*(1 + np.cos(2*np.pi*y/P))
    dh_fun = lambda y: -d/2*2*np.pi/P*np.sin(2*np.pi*y/P)
    ys = np.linspace(-2.1, 2.1, 300)
    z_in, z_out, z_end = -1.6, d + 0.05, 2.3
    poly = np.r_[np.c_[np.full(2, z_in - 0.4), [-2.1, 2.1]][::-1], np.c_[h_fun(ys), ys]]
    poly = np.r_[np.c_[h_fun(ys), ys], [[z_in - 0.4, 2.1], [z_in - 0.4, -2.1]]]
    ax.add_patch(mpatches.Polygon(poly, closed=True, facecolor=GLASS, edgecolor="none", zorder=1))
    ax.plot(h_fun(ys), ys, color=EDGE, lw=1.6, zorder=3)
    label(ax, z_in - 0.15, -2.35, "glass, $n$", fontsize=9, ha="left")
    label(ax, 1.9, -2.35, "air", fontsize=9)
    y_rays = np.linspace(-1.75, 1.75, 9)
    if kind == "tea":
        ax.plot([0.0, 0.0], [-2.1, 2.1], color=FIELD_COLOR, lw=2.2, zorder=4)
        label(ax, -0.2, 2.35, "one plane:\n$t = e^{ik_0(n-1)h}$", fontsize=8, color=FIELD_COLOR,
              va="bottom")
        for y in y_rays:
            ax.plot([z_in, z_end - 0.1], [y, y], color=RAY_COLOR, lw=1.0, zorder=3)
            ax.annotate("", xy=(z_end, y), xytext=(z_in, y),
                        arrowprops=dict(arrowstyle="-|>", color=RAY_COLOR, lw=1.0), zorder=3)
        label(ax, 1.45, -2.65, "no deflection,\nno angle dependence", fontsize=8, color="0.35",
              va="top")
    else:
        for y in y_rays:
            q, nrm, d2 = _surface_hits(h_fun, dh_fun, z_in, y)
            t = np.array([-nrm[1], nrm[0]])
            ax.plot([q[0] - 0.35*t[0], q[0] + 0.35*t[0]], [q[1] - 0.35*t[1], q[1] + 0.35*t[1]],
                    color="0.25", lw=1.6, zorder=4)
            ax.plot([z_in, q[0]], [y, y], color=RAY_COLOR, lw=1.0, zorder=3)
            s = (z_end - q[0])/d2[0]
            ax.annotate("", xy=q + s*d2, xytext=q,
                        arrowprops=dict(arrowstyle="-|>", color=RAY_COLOR, lw=1.0), zorder=3)
        ax.plot([z_out, z_out], [-2.1, 2.1], color="0.35", lw=1.0, ls="--", zorder=2)
        label(ax, z_out + 0.05, 2.35, "output plane:\nray field summation", fontsize=8,
              va="bottom", ha="left", color="0.3")
        label(ax, -0.9, 2.35, "tangent planes:\nSnell, $t_s$, $t_p$", fontsize=8, va="bottom",
              color="0.25")
    ax.plot([z_in, z_in], [-2.1, 2.1], color="0.55", lw=0.8, ls=":", zorder=2)
    label(ax, z_in, -2.6, "input field", fontsize=8, color="0.4")
    _finish(ax, (z_in - 0.45, z_end + 0.15), (-2.8, 3.05), title)


def lpia_output_plane(ax, plane="behind", title=None):
    """Sketch of a strongly focusing interface (glass on the left) and two
    choices of the output plane of the LPIA step. plane="behind": the
    refracted rays are carried geometrically to a plane behind the surface
    and cross on the way (geometrical optics fails at the caustic).
    plane="input": the transmitted field is carried back to the input plane
    (virtual rays that diverge backwards, nothing crosses), and the
    spectrum of plane waves takes it forward through the caustic.

    Parameters
    ----------
    ax : matplotlib Axes
    plane : {"behind", "input"}, optional
    title : str, optional
    """

    mpatches = _patches()
    R, n = 1.6, 1.5
    z_in = 0.0
    zc = z_in + 0.25
    h_fun = lambda y: zc + np.sqrt(np.maximum(R**2 - y**2, 0.0))
    dh_fun = lambda y: -y/np.sqrt(np.maximum(R**2 - y**2, 1E-9))
    ys = np.linspace(-1.35, 1.35, 200)
    poly = np.r_[np.c_[h_fun(ys), ys], [[z_in - 0.3, 1.35], [z_in - 0.3, -1.35]]]
    ax.add_patch(mpatches.Polygon(poly, closed=True, facecolor=GLASS, edgecolor="none", zorder=1))
    ax.plot(h_fun(ys), ys, color=EDGE, lw=1.6, zorder=3)
    z_v = zc + R
    rays = []
    for y in np.linspace(-0.9, 0.9, 9):
        q, nrm, d2 = _surface_hits(h_fun, dh_fun, z_in, y, n1=n, n2=1.0)
        rays.append((y, q, d2))
        ax.plot([z_in, q[0]], [y, y], color=RAY_COLOR, lw=1.0, zorder=3)
    if plane == "behind":
        z_o = z_v + 2.0
        for y, q, d2 in rays:
            s = (z_o - q[0])/d2[0]
            ax.plot([q[0], q[0] + s*d2[0]], [q[1], q[1] + s*d2[1]], color=RAY_COLOR, lw=1.0,
                    zorder=3)
        ax.plot([z_o, z_o], [-1.5, 1.5], color="0.35", lw=1.2, ls="--", zorder=4)
        label(ax, z_o, 1.75, "output plane", fontsize=8, color="0.3")
        # where the outermost rays cross the axis
        y, q, d2 = rays[0]
        s = -q[1]/d2[1]
        zx = q[0] + s*d2[0]
        ax.plot(zx, 0.0, "x", color=STRAY, ms=9, mew=2, zorder=5)
        label(ax, zx, -1.75, "rays cross:\ngeometrical optics fails", fontsize=8, color=STRAY,
              va="top")
        z_lim = z_o + 0.4
    else:
        z_o = z_in
        for y, q, d2 in rays:
            s = (z_o - q[0])/d2[0]
            ax.plot([q[0], q[0] + s*d2[0]], [q[1], q[1] + s*d2[1]], color=RAY_COLOR, lw=0.9,
                    ls=":", zorder=3)
            ax.plot([q[0], q[0] + 0.35/d2[0]*d2[0]], [q[1], q[1] + 0.35/d2[0]*d2[1]],
                    color=RAY_COLOR, lw=1.0, zorder=3)
        ax.add_patch(mpatches.Rectangle((z_o, -1.5), z_v + 2.4 - z_o, 3.0, facecolor=WAVE_COLOR,
                                        alpha=0.08, edgecolor="none", zorder=0))
        ax.plot([z_o, z_o], [-1.5, 1.5], color="0.35", lw=1.2, ls="--", zorder=4)
        label(ax, z_o, 1.75, "output plane = input plane\n(virtual rays, dotted)", fontsize=8,
              color="0.3", va="bottom")
        label(ax, z_v + 1.3, -1.75, "Propagate (spectrum of plane\nwaves) through the caustic",
              fontsize=8, color=WAVE_COLOR, va="top")
        z_lim = z_v + 2.4
    label(ax, z_in + 0.3, -1.2, "glass", fontsize=8, ha="left")
    _finish(ax, (z_in - 0.35, z_lim), (-2.45, 2.35), title)


def rod_lens_lpia_chain(ax, title=None):
    """Sketch of the LPIA chain through a dielectric rod: the front surface
    (LocalPlaneInterface, output plane just behind it), the spectrum of
    plane waves through the glass to the axis, the back surface with its
    output plane back on the axis, and the spectrum of plane waves through
    the focus to the observation plane.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    a, n = 1.0, 1.5
    t = np.linspace(0, 2*np.pi, 200)
    ax.add_patch(mpatches.Polygon(np.c_[a*np.cos(t), a*np.sin(t)], closed=True,
                                  facecolor=GLASS, edgecolor=EDGE, lw=1.2, zorder=2))
    z_obs = 2.1
    for h in np.linspace(-0.6, 0.6, 9):
        z1 = -np.sqrt(a**2 - h**2)
        p1 = np.array([z1, h])
        d1 = refract(np.array([1.0, 0.0]), p1/a, 1.0, n)
        s = -2*np.dot(p1, d1)
        p2 = p1 + s*d1
        d2 = refract(d1, -p2/a, n, 1.0)
        s3 = (z_obs - p2[0])/d2[0]
        ax.plot([-1.6, z1], [h, h], color=RAY_COLOR, lw=0.9, zorder=3)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=RAY_COLOR, lw=0.9, zorder=3)
        ax.plot([p2[0], p2[0] + s3*d2[0]], [p2[1], p2[1] + s3*d2[1]], color=RAY_COLOR, lw=0.9,
                zorder=3)
    z_f1 = -np.sqrt(a**2 - 0.6**2)
    for z, text in ((-a, "input\n$z=-a$"), (z_f1 + 0.02, None), (0.0, "axis"),
                    (z_obs, "observation\nplane")):
        ax.plot([z, z], [-1.25, 1.25], color="0.4", lw=1.0, ls="--", zorder=4)
        if text:
            label(ax, z, -1.35, text, fontsize=8, va="top", color="0.3")
    ax.add_patch(mpatches.Rectangle((z_f1 + 0.02, -1.25), -z_f1 - 0.02, 2.5, facecolor=WAVE_COLOR,
                                    alpha=0.10, edgecolor="none", zorder=1))
    ax.add_patch(mpatches.Rectangle((0.0, -1.25), z_obs, 2.5, facecolor=WAVE_COLOR, alpha=0.06,
                                    edgecolor="none", zorder=0))
    y_box = 1.75
    boxes = ((-1.0, 0.6, "LPIA\nfront", RAY_COLOR), (-0.35, 0.45, "SPW", WAVE_COLOR),
             (0.55, 0.6, "LPIA\nback", RAY_COLOR), (1.6, 0.45, "SPW", WAVE_COLOR))
    for z, w, text, color in boxes:
        _operator_box(ax, z, y_box, text, color, width=w, height=0.5, fontsize=8)
    for (z0, w0, _, _), (z1, w1, _, _) in zip(boxes[:-1], boxes[1:]):
        ax.annotate("", xy=(z1 - w1/2 - 0.02, y_box), xytext=(z0 + w0/2 + 0.02, y_box),
                    arrowprops=dict(arrowstyle="-|>", color="0.4", lw=0.8), zorder=6)
    _finish(ax, (-1.65, 2.6), (-2.0, 2.15), title)


def plano_convex_orientation(ax, face="front", title=None):
    """Sketch of a plano-convex lens focusing a collimated beam, with the
    curved face towards the light (face="front", the refraction shared by
    both faces, little spherical aberration) or behind (face="back", all
    the refraction at the curved face, the marginal rays focus much
    shorter). Rays are traced exactly.

    Parameters
    ----------
    ax : matplotlib Axes
    face : {"front", "back"}, optional
    title : str, optional
    """

    mpatches = _patches()
    R, n, half, base = 2.0, 1.5, 1.0, 0.08
    sag = R - np.sqrt(R**2 - half**2)
    t_c = sag + base
    ys = np.linspace(-half, half, 200)
    if face == "front":
        curve = np.c_[R - np.sqrt(R**2 - ys**2), ys]
        poly = np.r_[curve, [[t_c, half], [t_c, -half]]]
        surfaces = [("sphere", 0.0), ("plane", t_c)]
    else:
        curve = np.c_[t_c - (R - np.sqrt(R**2 - ys**2)), ys]
        poly = np.r_[[[0.0, -half], [0.0, half]], curve[::-1]]
        surfaces = [("plane", 0.0), ("sphere", t_c)]
    ax.add_patch(mpatches.Polygon(poly, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1.2,
                                  zorder=2))
    f = R/(n - 1)
    z_end = t_c + f + 0.8
    for y in np.linspace(-0.9, 0.9, 11):
        p, d = np.array([-0.8, y]), np.array([1.0, 0.0])
        pts = [p]
        media = [(1.0, n), (n, 1.0)]
        for (kind, z_s), (n1, n2) in zip(surfaces, media):
            if kind == "plane":
                s = (z_s - p[0])/d[0]
                q = p + s*d
                nrm = np.array([-1.0, 0.0])
            else:
                # sphere with its vertex at z_s, convex towards the light
                # (front) or towards the image (back)
                c = np.array([z_s + R, 0.0]) if face == "front" else np.array([z_s - R, 0.0])
                o = p - c
                b = np.dot(o, d)
                disc = b**2 - (np.dot(o, o) - R**2)
                s = -b - np.sqrt(disc) if face == "front" else -b + np.sqrt(disc)
                q = p + s*d
                nrm = (q - c)/R
                if np.dot(nrm, d) > 0:
                    nrm = -nrm
            d = refract(d, nrm, n1, n2)
            p = q
            pts.append(p)
        s = (z_end - p[0])/d[0]
        pts.append(p + s*d)
        pts = np.array(pts)
        marginal = abs(y) > 0.8
        ax.plot(pts[:, 0], pts[:, 1], color=STRAY if marginal else RAY_COLOR, lw=0.9, zorder=3)
        if marginal and y < 0:
            z_m = p[0] - p[1]*d[0]/d[1]          # where the marginal ray crosses the axis
    ax.plot(z_m, 0.0, "x", color=STRAY, ms=7, mew=1.8, zorder=5)
    ax.plot([z_m, z_m], [0.08, 0.95], color=STRAY, lw=0.6, zorder=1)
    label(ax, z_m, 1.0, "marginal\nfocus", fontsize=8, va="bottom", color=STRAY)
    z_f = t_c + (f - t_c/n if face == "front" else f)    # paraxial back focal distance
    ax.plot([z_f, z_f], [-0.9, 0.9], color="0.45", lw=0.8, ls=":", zorder=1)
    label(ax, z_f, -1.05, "paraxial focus", fontsize=8, va="top", color="0.35")
    label(ax, 0.3, 1.45, "curved face towards the light" if face == "front"
          else "flat face towards the light", fontsize=9, va="bottom")
    _finish(ax, (-0.85, z_end + 0.05), (-1.35, 1.85), title)


def relief_grating_orders(ax, kind="sinusoidal", title=None):
    """Sketch of a surface relief grating etched into glass (light from the
    glass at normal incidence) and its transmitted orders: a sinusoidal
    profile (several orders) or a blazed sawtooth of depth lambda/(n - 1)
    (ideally all light in order +1).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"sinusoidal", "blazed"}, optional
    title : str, optional
    """

    mpatches = _patches()
    P, d = 1.0, 0.35
    ys = np.linspace(-2.0, 2.0, 600)
    if kind == "blazed":
        prof = d*np.mod(ys + 2.0, P)/P
    else:
        prof = d/2*(1 + np.cos(2*np.pi*ys/P))
    poly = np.r_[np.c_[prof, ys], [[-1.6, 2.0], [-1.6, -2.0]]]
    ax.add_patch(mpatches.Polygon(poly, closed=True, facecolor=GLASS, edgecolor="none", zorder=1))
    ax.plot(prof, ys, color=EDGE, lw=1.4, zorder=3)
    for y in np.linspace(-1.5, 1.5, 7):
        ax.plot([-1.5, -0.32], [y, y], color=RAY_COLOR, lw=0.9)
        ax.annotate("", xy=(-0.25, y), xytext=(-1.5, y),
                    arrowprops=dict(arrowstyle="-|>", color=RAY_COLOR, lw=0.9))
    label(ax, -1.05, -2.25, "plane wave\nin the glass", fontsize=8, va="top")
    orders = (-1, 0, 1, 2) if kind == "sinusoidal" else (1,)
    widths = {-1: 1.6, 0: 0.8, 1: 1.6, 2: 1.2} if kind == "sinusoidal" else {1: 2.6}
    sin1 = 0.35
    for m in orders:
        s = m*sin1
        c = np.sqrt(1 - s**2)
        ax.plot([d + 0.3, d + 0.3 + 1.8*c], [0.0, 1.8*s], color=WAVE_COLOR, lw=widths[m])
        ax.annotate("", xy=(d + 0.3 + 1.9*c, 1.9*s), xytext=(d + 0.3, 0.0),
                    arrowprops=dict(arrowstyle="-|>", color=WAVE_COLOR, lw=widths[m]))
        label(ax, d + 0.3 + 2.15*c, 2.15*s, "{:+d}".format(m) if m else "0", fontsize=9,
              color=WAVE_COLOR)
    label(ax, 0.17, 2.2, "period $\\Lambda$, depth $d$", fontsize=8, va="bottom")
    label(ax, 2.0, -2.25, "transmitted orders\n$\\sin\\theta_m = m\\lambda/\\Lambda$", fontsize=8,
          va="top", color=WAVE_COLOR)
    _finish(ax, (-1.65, 2.9), (-2.85, 2.6), title)


def polishing_layout(ax, kind="tool", title=None):
    """Sketches of sub-aperture polishing and the errors it leaves (all
    proportions exaggerated).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"tool", "paths", "ripple", "edge"}, optional
        "tool": a bonnet tool on a spindle polishes an asphere in a small
        contact spot whose removal profile is the tool influence function
        (TIF). "paths": raster and spiral tool paths in a top view of the
        surface, with the pitch p. "ripple": the removal of neighbouring
        tracks (Gaussian TIF of width w, pitch p) adds up to a mean removal
        with a periodic residual. "edge": a tool that overhangs the rim
        presses harder on the remaining contact area and turns the edge
        down.
    title : str, optional
    """

    mpatches = _patches()
    tool_color, removal_color = "#e0a000", "#c0392b"
    if kind == "tool":
        z = np.linspace(-2.6, 2.6, 300)
        top = 1.0 - 0.11*z**2
        ax.add_patch(mpatches.Polygon(np.r_[np.c_[z, top], [[2.6, -0.4], [-2.6, -0.4]]], closed=True,
                                      facecolor=GLASS, edgecolor=EDGE, lw=1.2, zorder=2))
        z0 = 0.9
        y0 = 1.0 - 0.11*z0**2
        nz, ny = 0.22*z0, 1.0
        nn = np.hypot(nz, ny)
        nz, ny = nz/nn, ny/nn
        rb = 0.55
        cz, cy = z0 + rb*nz, y0 + rb*ny
        ax.add_patch(mpatches.Circle((cz, cy), rb, facecolor=tool_color, edgecolor="0.3", lw=1,
                                     zorder=4))
        # spindle, tilted by the precession angle against the local normal
        a = np.radians(20.0)
        sz, sy = nz*np.cos(a) - ny*np.sin(a), nz*np.sin(a) + ny*np.cos(a)
        ax.plot([cz, cz + 1.4*sz], [cy, cy + 1.4*sy], color="0.3", lw=7, solid_capstyle="butt",
                zorder=3)
        label(ax, cz + 1.55*sz + 0.1, cy + 1.55*sy, "spindle (precessed)", fontsize=8, ha="left")
        label(ax, cz + 0.75, cy - 0.05, "bonnet", fontsize=8, ha="left")
        # contact spot
        zz = np.linspace(z0 - 0.3, z0 + 0.3, 40)
        ax.plot(zz, 1.0 - 0.11*zz**2 - 0.015, color=removal_color, lw=3, zorder=5)
        arrow(ax, z0 - 0.7, y0 + 0.45, z0 - 1.9, y0 + 0.45 + 0.11*(z0**2 - (z0 - 1.2)**2),
              color="0.25", text="traverse along\nthe tool path", text_pos=(z0 - 1.6, y0 + 1.0),
              fontsize=8)
        # TIF below the part
        u = np.linspace(-0.9, 0.9, 200)
        ax.plot(z0 + u, -0.75 - 0.45*np.exp(-u**2/(2*0.22**2)), color=removal_color, lw=1.4)
        ax.plot(z0 + u, -0.75 + 0*u, color="0.5", lw=0.6)
        label(ax, z0 + 1.05, -1.0, "removal profile of the spot\n(tool influence function,\n"
              "FWHM $w$)", fontsize=8, ha="left", color=removal_color)
        label(ax, -1.6, 0.25, "asphere", fontsize=9)
        _finish(ax, (-2.8, 4.0), (-1.5, 3.4), title)
    elif kind == "paths":
        for zc, name in ((-1.4, "raster"), (1.4, "spiral")):
            ax.add_patch(mpatches.Circle((zc, 0), 1.15, facecolor=GLASS, edgecolor=EDGE, lw=1.2))
            if name == "raster":
                ys = np.arange(-1.05, 1.06, 0.15)
                pts = []
                for k, y in enumerate(ys):
                    h = np.sqrt(max(1.15**2 - y**2, 0)) - 0.05
                    seg = [(zc - h, y), (zc + h, y)]
                    pts += seg if k % 2 == 0 else seg[::-1]
                pts = np.array(pts)
                ax.plot(pts[:, 0], pts[:, 1], color=tool_color, lw=1.1)
                arrow(ax, zc + 1.3, ys[6], zc + 1.3, ys[7], color="0.2", style="<|-|>")
                label(ax, zc + 1.45, 0.5*(ys[6] + ys[7]), "$p$", fontsize=9, ha="left")
            else:
                th = np.linspace(0, 7*2*np.pi, 1500)
                r = 1.1*(1 - th/th[-1])
                ax.plot(zc + r*np.cos(th), r*np.sin(th), color=tool_color, lw=1.1)
                arrow(ax, zc + 0.943, 0.0, zc + 1.1, 0.0, color="0.2", style="<|-|>")
                label(ax, zc + 1.02, 0.12, "$p$", fontsize=9, va="bottom")
            label(ax, zc, -1.35, name, fontsize=9, va="top")
        _finish(ax, (-2.8, 3.0), (-1.7, 1.35), title)
    elif kind == "ripple":
        p, w = 1.0, 0.9
        s = w/(2*np.sqrt(2*np.log(2)))
        x = np.linspace(-3.2, 3.2, 800)
        total = 0*x
        for k in range(-6, 7):
            g = 0.55*np.exp(-(x - k*p)**2/(2*s**2))
            total += g
            if abs(k) <= 2:
                ax.plot(x, -g, color=removal_color, lw=0.8, ls="--")
        mean = total[(x > -2) & (x < 2)].mean()
        ax.plot(x, 0*x, color="0.5", lw=0.8)
        ax.plot(x, -total, color=EDGE, lw=1.8)
        ax.plot(x, -mean + 0*x, color="0.4", lw=0.8, ls=":")
        label(ax, -3.3, 0.12, "surface before", fontsize=8, ha="left", va="bottom")
        label(ax, 3.3, -mean - 0.12, "mean removal $D$", fontsize=8, ha="right", va="top")
        label(ax, -3.3, -1.6, "after: ripple $\\propto 2D\\,e^{-2\\pi^2 s^2/p^2}$, "
              "$s = w/2.355$", fontsize=8, ha="left", color=EDGE)
        arrow(ax, 0, 0.35, p, 0.35, color="0.2", style="<|-|>", text="$p$", text_pos=(0.5*p, 0.5),
              fontsize=9)
        label(ax, -2.1, -0.75, "one track\n(TIF across it)", fontsize=8, color=removal_color)
        _finish(ax, (-3.4, 3.4), (-1.8, 0.75), title)
    elif kind == "edge":
        ax.add_patch(mpatches.Rectangle((-2.5, -0.8), 4.0, 0.8, facecolor=GLASS, edgecolor="none"))
        z = np.linspace(-2.5, 1.5, 300)
        prof = -0.22*np.clip((z - 0.5)/1.0, 0, None)**2
        ax.plot(z, prof, color=EDGE, lw=1.6)
        ax.plot([1.5, 1.5], [prof[-1], -0.8], color=EDGE, lw=1.2)
        ax.plot(z[z > 0.4], 0*z[z > 0.4], color="0.5", lw=0.8, ls=":")
        ax.add_patch(mpatches.Rectangle((0.3, 0.05), 2.0, 0.3, facecolor=tool_color, edgecolor="0.3",
                                        lw=1, alpha=0.9))
        label(ax, 1.3, 0.55, "tool overhangs the rim", fontsize=8)
        for zp in np.linspace(0.45, 1.4, 6):
            hgt = 0.12 + 0.45*((zp - 0.4)/1.0)**3
            y_top = -0.22*max(zp - 0.5, 0)**2
            arrow(ax, zp, y_top, zp, y_top - hgt, color=removal_color)
        label(ax, 0.2, -0.45, "pressure rises\ntowards the edge", fontsize=8, color=removal_color,
              ha="right")
        label(ax, 1.65, -0.35, "turned-\ndown\nedge", fontsize=8, ha="left", color=EDGE)
        _finish(ax, (-2.6, 2.6), (-1.0, 0.9), title)
    else:
        raise ValueError("kind must be 'tool', 'paths', 'ripple' or 'edge'.")


# names from the other parts, imported at the end: the parts import each other
# and use these names only when their functions are called
from ._foundations import (  # noqa: E402
    _box,
)
from ._instruments import (  # noqa: E402
    REFERENCE,
    arrow,
    band,
    beam_splitter,
    laser,
    rotated_lens,
)
from ._reviews import (  # noqa: E402
    FIELD_COLOR,
    RAY_COLOR,
    WAVE_COLOR,
    _operator_box,
)
