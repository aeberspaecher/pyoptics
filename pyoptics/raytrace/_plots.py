"""Plots of a `System`.
"""

import numpy as np

from ._results import asphere_strokes
from ._surfaces import CoordinateBreak, Surface, _AnamorphicSurface


class PlotMixin:
    """Drawings and plots."""

    # plots:
    def draw(self, ax=None, fields=None, n_rays=7, colors=None, lw=0.8, plane="yz",
             mark_aspheres=True):
        """Draw the meridional (or sagittal) section of the system with ray fans.

        Parameters
        ----------
        ax : matplotlib axis, optional
            Defaults to the current axis.
        fields : sequence, optional
            Fields to trace (default: 0 and the maximum field).
        n_rays : int, optional
            Rays per field across the pupil.
        colors : sequence of colors, optional
            One color per field.
        lw : number, optional
            Line width of the rays.
        plane : {"yz", "xz"}, optional
            Section to draw: the y-z plane (default) with fans of rays across
            P_y, or the x-z plane with fans across P_x (seen from +y, x up),
            e.g. for decentres, tilts or fields in x.
        mark_aspheres : bool, optional
            Mark every surface whose `Surface.is_aspheric` is true with a
            pair of short strokes across the surface line, on both sides of
            the axis at 62% of its height: the mark of aspheres in the lens
            sections of the Zeiss lithography patents (e.g. US 6,646,718).

        Returns
        -------
        ax : matplotlib axis
        """

        import matplotlib.pyplot as plt

        if plane not in ("yz", "xz"):
            raise ValueError("plane must be 'yz' or 'xz'")
        a = 1 if plane == "yz" else 0  # transverse coordinate drawn

        if ax is None:
            ax = plt.gca()
        if fields is None:
            fields = [0.0, self.max_field] if self.max_field else [0.0]
        p = np.linspace(-1, 1, n_rays)
        r_max = np.zeros(len(self.surfaces))
        for j, field in enumerate(fields):
            b = self.trace_pupil(field, *((0*p, p) if a == 1 else (p, 0*p)))
            pts = b.points
            color = colors[j] if colors is not None else "C{}".format(j)
            ax.plot(pts[:, :, 2], pts[:, :, a], color=color, lw=lw)
            heights = np.abs(pts[1:-1, :, a])
            # surfaces that no drawn ray reaches give -inf, which fmax ignores:
            r_max = np.fmax(r_max, np.max(np.where(np.isnan(heights), -np.inf, heights), axis=1))

        n = self.n
        frames, (o_img, R_img) = self.frames()

        def to_global(i, yy, zz):
            o, R = frames[i]
            q = np.stack([0*yy, yy, zz] if a == 1 else [yy, 0*yy, zz], axis=-1) @ R.T + o
            return q[..., 2], q[..., a]

        def section(s, yy):
            if isinstance(s, _AnamorphicSurface):  # the drawn section of x and y
                return s.sag_xy(0*yy, yy) if a == 1 else s.sag_xy(yy, 0*yy)
            return s.sag(yy**2)

        def is_open_stop(i):  # a flat dummy aperture stop: drawn as the blades of a diaphragm
            s = self.surfaces[i]
            return (i == self.stop_index and type(s) is Surface and np.isinf(s.R) and not s.mirror
                    and not s.changes_medium and not s.aspheric)

        heights = []
        for i, s in enumerate(self.surfaces):
            h = s.semi_diameter if s.semi_diameter is not None else 1.05*r_max[i]
            heights.append(h)
            if isinstance(s, CoordinateBreak) or is_open_stop(i):
                continue
            if hasattr(s, "section"):  # e.g. the facets of a fresnel.FresnelSurface
                yy, zz = s.section(h)
            else:
                yy = np.linspace(-h, h, 101)
                zz = section(s, yy)
            ax.plot(*to_global(i, yy, zz), color="k", lw=2.5 if s.mirror else 1.2)
        # lens edges between surfaces in glass (not in air or the background gas):
        for i in range(len(self.surfaces) - 1):
            s1, s2 = self.surfaces[i], self.surfaces[i + 1]
            if (not self._is_gap(n[i + 1]) and not s1.mirror and not isinstance(s2, CoordinateBreak)
                    and not is_open_stop(i) and not is_open_stop(i + 1)):
                # rims joined by a flat bevel on the smaller surface:
                h1, h2 = heights[i], heights[i + 1]
                for sgn in (-1, 1):
                    z1, y1 = to_global(i, np.array([sgn*h1]), section(s1, np.array([sgn*h1])))
                    z2, y2 = to_global(i + 1, np.array([sgn*h2]), section(s2, np.array([sgn*h2])))
                    corner = (z2, y1) if h1 > h2 else (z1, y2)
                    ax.plot([z1[0], corner[0][0], z2[0]], [y1[0], corner[1][0], y2[0]], color="k",
                            lw=1.2)
        if mark_aspheres:
            for i, s in enumerate(self.surfaces):
                h = heights[i]
                if (isinstance(s, CoordinateBreak) or not getattr(s, "is_aspheric", False)
                        or hasattr(s, "section")
                        or is_open_stop(i) or h is None or not np.isfinite(h) or h <= 0):
                    continue

                def curve(y, i=i, s=s):
                    yy = np.array([y])
                    return np.ravel(to_global(i, yy, section(s, yy)))

                asphere_strokes(ax, curve, (-0.62*h, 0.62*h))
        i = self.stop_index
        if is_open_stop(i):
            h = heights[i]
            near = [heights[j] for j in (i - 1, i + 1) if 0 <= j < len(heights)
                    and not isinstance(self.surfaces[j], CoordinateBreak)]
            h_out = max([1.25*h] + [x for x in near if np.isfinite(x)])
            for sgn in (-1, 1):
                ax.plot(*to_global(i, sgn*np.array([h, h_out]), np.zeros(2)), color="k", lw=2.5,
                        solid_capstyle="butt")
        h_img = 1.1*np.nanmax(np.abs(r_max)) if np.any(np.isfinite(r_max)) else 1.0
        corners = np.zeros((2, 3))
        corners[:, a] = (-h_img, h_img)
        corners = corners @ R_img.T + o_img
        ax.plot(corners[:, 2], corners[:, a], color="0.5", lw=1, ls="--")
        ax.axhline(0, color="0.6", lw=0.6, ls="-.")
        ax.set_xlabel("z")
        ax.set_ylabel(plane[0])
        ax.set_aspect("equal", adjustable="datalim")

        return ax

    def plot_spot_diagram(self, fields=None, N=31, axes=None, scale=None):
        """Spot diagrams for several fields side by side.

        Parameters
        ----------
        fields : sequence, optional
            Fields (default: 0 and the maximum field).
        N : int, optional
            Rays across the pupil.
        axes : sequence of matplotlib axes, optional
            One axis per field; created if omitted.
        scale : number, optional
            Half width of the plotted region; default: 1.1 times the largest spot.

        Returns
        -------
        axes : sequence of matplotlib axes
        """

        import matplotlib.pyplot as plt

        if fields is None:
            fields = [0.0, self.max_field] if self.max_field else [0.0]
        if axes is None:
            _, axes = plt.subplots(1, len(fields), figsize=(3*len(fields), 3), squeeze=False)
            axes = axes[0]
        spots = [self.spot_diagram(f, N) for f in fields]
        if scale is None:
            scale = 1.1*max(np.max(np.hypot(s.x, s.y)) for s in spots)
        for ax, f, s in zip(axes, fields, spots):
            ax.plot(s.x, s.y, ".", ms=2)
            ax.set_xlim(-scale, scale)
            ax.set_ylim(-scale, scale)
            ax.set_aspect("equal")
            ax.set_title("field {:.4g}\nRMS {:.3g}".format(f, s.rms), fontsize=9)

        return axes

    def plot_ray_fan(self, fields=None, N=51, axes=None):
        """Tangential and sagittal ray fans for several fields.

        Parameters
        ----------
        fields : sequence, optional
            Fields (default: 0 and the maximum field).
        N : int, optional
            Rays per fan.
        axes : pair of matplotlib axes, optional
            Axes for the tangential and sagittal fan; created if omitted.

        Returns
        -------
        axes : pair of matplotlib axes
        """

        import matplotlib.pyplot as plt

        if fields is None:
            fields = [0.0, self.max_field] if self.max_field else [0.0]
        if axes is None:
            _, axes = plt.subplots(1, 2, figsize=(8, 3))
        for j, f in enumerate(fields):
            fan = self.ray_fan(f, N)
            axes[0].plot(fan.p, fan.ey, color="C{}".format(j), label="field {:.4g}".format(f))
            axes[1].plot(fan.p, fan.ex, color="C{}".format(j))
        axes[0].set_xlabel("$P_y$")
        axes[0].set_ylabel(r"$\epsilon_y$")
        axes[0].set_title("tangential")
        axes[1].set_xlabel("$P_x$")
        axes[1].set_ylabel(r"$\epsilon_x$")
        axes[1].set_title("sagittal")
        axes[0].legend(fontsize=8)
        for ax in axes:
            ax.axhline(0, color="0.6", lw=0.6)

        return axes
