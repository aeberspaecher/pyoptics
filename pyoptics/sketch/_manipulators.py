"""Sketches of lens manipulators. See pyoptics.sketch."""

import numpy as np

from ._primitives import EDGE, GLASS, _finish, _patches, label


_ACT, _SPRING, _FRAME = "#d95940", "#b98a2f", "0.72"


def _arrow(ax, p, q, color=_ACT, lw=1.8, style="-|>", rad=0.0):
    ax.add_patch(_patches().FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, color=color, lw=lw,
                                            shrinkA=0, shrinkB=0, zorder=6,
                                            connectionstyle="arc3,rad={}".format(rad)))


def _meniscus(R1, R2, t, h, angle=0.0, pivot=(0.0, 0.0)):
    """Outline (z, y) of a lens with its front vertex at the origin, turned
    by an angle about a pivot."""

    y = np.linspace(-h, h, 61)

    def sag(R):
        return y**2/R/(1 + np.sqrt(1 - (y/R)**2))

    P = np.vstack([np.column_stack([sag(R1), y]), np.column_stack([t + sag(R2), y])[::-1]])
    c, s = np.cos(angle), np.sin(angle)

    return (P - pivot) @ np.array([[c, s], [-s, c]]) + pivot


def _outline(ax, P, ghost=False):
    ax.add_patch(_patches().Polygon(P, closed=True, facecolor="none" if ghost else GLASS,
                                    edgecolor="0.55" if ghost else EDGE, lw=1.0,
                                    ls="--" if ghost else "-", zorder=2 if ghost else 3))


def manipulator_layout(ax, kind="freedoms", title=None):
    """Sketch of a lens manipulator principle (notebook 419, lens
    mounts and manipulators).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"freedoms", "centre", "leaf_spring", "bending", "plates", "alvarez"}, optional
        The five motions of a lens that matter and the one that does not; a
        surface that turns about its centre of curvature; a parallel spring
        guide with its parasitic shortening; the rim forces that bend an
        element into a saddle (seen along the axis); two astigmatic plates
        turned against each other; an Alvarez pair.
    title : str, optional
    """

    mp = _patches()
    if kind == "freedoms":
        _outline(ax, _meniscus(3.2, -3.2, 0.7, 1.2))
        ax.plot([-2.2, 3.0], [0, 0], "-.", color="0.6", lw=0.8)
        _arrow(ax, (0.35, 0), (1.9, 0))
        label(ax, 1.95, 0.22, "z", color=_ACT)
        _arrow(ax, (0.35, 1.25), (0.35, 2.1))
        label(ax, 0.35, 2.28, "x, y", color=_ACT)
        _arrow(ax, (1.0, 1.2), (1.45, 0.45), rad=-0.3)
        label(ax, 2.1, 1.0, "tip, tilt", color=_ACT)
        _arrow(ax, (-1.45, -0.35), (-1.45, 0.35), color="0.6", rad=-0.9)
        label(ax, -1.5, -0.75, "spin: no effect", color="0.5")
        _finish(ax, (-2.6, 3.1), (-1.8, 2.6), title)
    elif kind == "centre":
        R = 3.0
        _outline(ax, _meniscus(R, 40.0, 0.7, 1.2), ghost=True)
        a = np.deg2rad(12.0)
        _outline(ax, _meniscus(R, 40.0, 0.7, 1.2, a, (R, 0.0)))
        t = np.linspace(np.pi - 0.72, np.pi + 0.72, 60)
        ax.plot(R + R*np.cos(t), R*np.sin(t), color=_ACT, lw=1.4, zorder=5)
        for q in (np.pi - 0.62, np.pi + 0.62):
            ax.plot([R, R + R*np.cos(q)], [0, R*np.sin(q)], ":", color="0.5", lw=0.8)
        ax.plot([R], [0], "o", color=_ACT, ms=5)
        label(ax, R, -0.35, "centre of curvature\nof the front surface", va="top")
        label(ax, -0.1, -2.35, "front surface: onto itself", color=_ACT, ha="left")
        _finish(ax, (-0.6, 4.6), (-2.7, 2.2), title)
    elif kind == "leaf_spring":
        L, s = 2.4, 0.7
        u = np.linspace(0, 1, 50)
        drop = 0.6*s**2/L
        ax.add_patch(mp.Rectangle((-1.5, -0.35), 3.7, 0.35, facecolor=_FRAME, edgecolor="0.4"))
        for x0 in (-1.0, 1.0):
            ax.plot([x0, x0], [0, L], "--", color="0.6", lw=1)
            ax.plot(x0 + s*(3*u**2 - 2*u**3), (L - drop)*u, color=_SPRING, lw=2.6)
        ax.add_patch(mp.Rectangle((-1.3, L), 2.6, 0.4, facecolor="none", edgecolor="0.55", ls="--"))
        ax.add_patch(mp.Rectangle((-1.3 + s, L - drop), 2.6, 0.4, facecolor=GLASS, edgecolor=EDGE))
        _arrow(ax, (-2.3, L + 0.1), (-1.35 + s, L + 0.1))
        label(ax, -1.9, L + 0.35, "stroke s", color=_ACT)
        ax.plot([1.0 + s + 0.35, 3.0], [L, L], ":", color="0.5", lw=0.8)
        ax.plot([1.0 + s + 0.35, 3.0], [L - drop, L - drop], ":", color="0.5", lw=0.8)
        label(ax, 2.35, L - 0.55, "drops by\n3s²/(5L)", va="top", ha="left")
        label(ax, -1.25, 0.5*L, "L", ha="right")
        _finish(ax, (-2.6, 3.6), (-0.6, 3.3), title)
    elif kind == "bending":
        ax.add_patch(mp.Circle((0, 0), 1.3, facecolor=GLASS, edgecolor=EDGE))
        x, y = np.meshgrid(np.linspace(-1.3, 1.3, 121), np.linspace(-1.3, 1.3, 121))
        w = np.where(x**2 + y**2 < 1.69, x**2 - y**2, np.nan)
        ax.contour(x, y, w, levels=np.linspace(-1.4, 1.4, 9), colors="0.45", linewidths=0.8, zorder=4)
        for a, up in ((0, True), (90, False), (180, True), (270, False)):
            p = 1.55*np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])
            ax.add_patch(mp.Circle(p, 0.17, facecolor="white", edgecolor=_ACT, lw=1.6, zorder=5))
            ax.plot(*p, "o" if up else "x", color=_ACT, ms=4 if up else 7, mew=1.8, zorder=6)
        label(ax, 0, -2.1, "forces ⊙ towards, ⊗ away from you: a saddle")
        _finish(ax, (-2.4, 2.4), (-2.4, 2.0), title)
    elif kind == "plates":
        for z, a, txt in ((-1.1, 25, "+α"), (1.1, -25, "−α")):
            ax.add_patch(mp.Circle((z, 0), 0.95, facecolor=GLASS, edgecolor=EDGE))
            c, s = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
            ax.plot([z - 0.95*c, z + 0.95*c], [-0.95*s, 0.95*s], color=_ACT, lw=1.8)
            ax.plot([z - 0.95, z + 0.95], [0, 0], ":", color="0.5", lw=0.8)
            label(ax, z, 1.2, txt, color=_ACT)
        label(ax, 0, 0, "+", fontsize=14)
        label(ax, 0, -1.35, "same astigmatic plate twice:\nsum = 2a cos 2α", va="top")
        _finish(ax, (-2.3, 2.3), (-2.2, 1.6), title)
    elif kind == "alvarez":
        y = np.linspace(-1.2, 1.2, 60)
        f = 0.17*y**3
        for z0, sgn, d in ((-0.62, 1, 0.3), (0.62, -1, -0.3)):
            inner = z0 + sgn*0.28 + f     # both cubic faces run parallel at d = 0
            outer = np.full_like(y, z0 - sgn*0.25)
            P = np.vstack([np.column_stack([inner, y + d]), np.column_stack([outer, y + d])[::-1]])
            ax.add_patch(mp.Polygon(P, facecolor=GLASS, edgecolor=EDGE, zorder=3))
            _arrow(ax, (z0 - sgn*0.55, -0.35*np.sign(d)), (z0 - sgn*0.55, 0.45*np.sign(d)))
        ax.plot([-2.2, 2.2], [0, 0], "-.", color="0.6", lw=0.8)
        label(ax, 0, -1.75, "two cubic plates slid apart:\npower grows with the shift", va="top")
        _finish(ax, (-2.3, 2.3), (-2.6, 1.8), title)
    else:
        raise ValueError("unknown kind: {!r}".format(kind))


def lens_mount_layout(ax, kind="bipods", title=None):
    """Section through the rim of a lens in a low-stress mount: what is soft,
    what is stiff (notebook 419, lens mounts and manipulators).

    Parameters
    ----------
    ax : matplotlib Axes
    kind : {"bipods", "blades", "elastomer", "seats"}, optional
        The light goes down; the axis of the lens is on the left.
    title : str, optional
    """

    mp = _patches()

    def box(x, y, w, h, color, **kw):
        ax.add_patch(mp.Rectangle((x, y), w, h, facecolor=color, edgecolor="0.35", lw=1.0, zorder=3, **kw))

    x = np.linspace(-2.6, 0.0, 40)
    top, bottom = 0.5 - 0.05*(x + 2.6)**2, -0.5 + 0.03*(x + 2.6)**2
    ax.add_patch(mp.Polygon(np.vstack([np.column_stack([x, top]), np.column_stack([x, bottom])[::-1]]),
                            facecolor=GLASS, edgecolor=EDGE, zorder=3))
    ax.plot([-2.6, -2.6], [-1.9, 1.1], "-.", color="0.6", lw=0.8)
    soft = "soft along the radius"
    if kind == "bipods":
        box(0.0, -0.22, 0.25, 0.34, _FRAME)
        ax.plot([0.12, 0.12], [-0.22, -1.5], color=_SPRING, lw=3)
        box(-0.4, -1.75, 1.6, 0.25, _FRAME)
        label(ax, 0.35, -0.9, "strut pair, 3 times", ha="left")
        note = soft + ", six constraints"
    elif kind == "blades":
        ax.plot([0.07, 0.07], [0.12, -1.5], color=_SPRING, lw=3)
        box(-0.1, -1.75, 1.3, 0.25, _FRAME)
        label(ax, 0.3, -0.7, "thin blade,\n24 times", ha="left")
        note = soft + ", stiff along the axis"
    elif kind == "elastomer":
        box(0.0, -0.35, 0.4, 0.55, "#e8c9a0")
        box(0.4, -1.0, 0.7, 1.5, _FRAME)
        ax.annotate("silicone, gap h", (0.2, 0.2), (0.1, 0.8), fontsize=9, ha="center",
                    arrowprops=dict(arrowstyle="-", color="0.4"))
        note = "the gap makes up for the expansion of the cell"
    elif kind == "seats":
        box(-0.35, -1.3, 0.3, 1.0, "0.6")
        zz = np.linspace(-1.3, -0.33, 60)
        ax.plot(-0.85 + 0.09*np.sin(np.linspace(0, 12*np.pi, 60)), zz, color=_SPRING, lw=1.5)
        box(-1.4, -1.55, 2.5, 0.25, _FRAME)
        label(ax, 0.1, -0.8, "3 seats\nset the position", ha="left")
        label(ax, -1.1, -0.85, "24 springs\ncarry the weight", ha="right")
        note = "position and weight are separated"
    else:
        raise ValueError("unknown kind: {!r}".format(kind))
    label(ax, -0.7, -2.1, note, color=_ACT)
    _finish(ax, (-2.9, 1.9), (-2.35, 1.2), title)
