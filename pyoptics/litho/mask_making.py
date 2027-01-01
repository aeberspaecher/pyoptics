"""Mask making effects: what the mask shop writes is not what was drawn.

A mask is written with an electron beam (or a laser) into a resist on the
chrome or MoSi blank, developed and etched. Three effects of that process
reach the wafer:

- Proximity blur of the e-beam writer: the beam, forward scattering in the
  resist and acid diffusion blur the written pattern over a few tens of nm
  at mask scale. Small features lose dose and shrink, line ends pull back
  and the corners of rectangles round off. Backscattered electrons from
  the substrate add a background over ~10 um that depends on the local
  pattern density (the proximity effect of e-beam lithography), which the
  writer corrects by modulating the dose (proximity effect correction,
  PEC). `EBeamWriter` models this with the classic double Gaussian point
  spread function: a Gaussian of width alpha (forward blur) plus a
  fraction eta of backscattered energy. The backscatter range is far
  larger than the period of a simulated clip, so within the clip it is a
  constant eta*density. The developed mask is where the absorbed dose
  exceeds the resist threshold; `EBeamWriter.made_layout()` returns that
  contour as a layout (exact polygon Fourier coefficients, no
  pixelation).
- Corner rounding as a geometric model: convex and concave corners replaced
  by arcs of given radii (`round_corners()`, `rounded_layout()`), the
  usual way mask specifications state it; `EBeamWriter.corner_radius`
  gives the radius equivalent to a blur.
- Mask CD errors across the plate: the CD of a feature varies over the
  mask with the writer (beam drift, stitching), the develop and etch
  (loading by the local pattern density, radial signatures of the spin and
  etch tools) and at random. `MaskCDErrorMap` sums a polynomial signature,
  a density (loading) term and a correlated random field over the exposure
  field.

The wafer sees the mask CD errors multiplied by the mask error enhancement
factor: `cd_vs_mask_bias()` samples the printed CD against a mask bias,
`wafer_cd_errors()` maps mask CD errors through that curve (or through the
MEEF alone, the linear model), and `mask_linearity()` / `made_meef()` add
the writer: drawn CD -> made CD -> wafer CD, whose slope is the MEEF times
the slope of the mask linearity.

Units: layouts are at wafer scale (1x), as everywhere in
`pyoptics.litho`; the writer is specified at mask scale (blur in mask nm)
and converted with the reduction ratio `magnification`. CD errors of the
map are at wafer scale (a 4x mask CD error of 2 nm is 0.5 nm at 1x); the
field coordinates of the map are free (mm by default).

Made layouts of 2D features are curvilinear polygons: the Kirchhoff models
(ThinMask, FilmMask) and Hopkins imaging take them, the rigorous models
need rectangles. 1D layouts (lines) stay rectangles, so every mask model,
including the level masks of `multilevel` (alternating PSMs, tri-tone), can
image them.

References
----------
T. H. P. Chang, "Proximity effect in electron-beam lithography", J. Vac.
Sci. Technol. 12, 1271-1275 (1975).

M. Parikh, "Corrections to proximity effects in electron beam
lithography", J. Appl. Phys. 50, 4371-4377 (1979).

A. K. Wong, R. A. Ferguson, L. W. Liebmann, S. M. Mansfield, A. F. Molless
and M. O. Neisser, "Lithographic effects of mask critical dimension
error", Proc. SPIE 3334, 106-116 (1998).

S. Sheu et al., "Mask corner rounding and its impact on the lithographic
process", Proc. SPIE (2003); C. Mack, "Fundamental Principles of Optical
Lithography", Wiley (2007), on MEEF.
"""

import warnings

import numpy as np
from scipy.special import erf, ndtri

from .mask import MaskLayout, is_manhattan, counterclockwise, offset_polygon, polygon_rectangles
from .multilevel import LevelLayout
from ..polygons import clip_to_rectangle
from ..utils import keyword_options


__all__ = ["EBeamWriter", "round_corners", "rounded_layout", "MaskCDErrorMap", "cd_vs_mask_bias",
           "wafer_cd_errors", "mask_linearity", "made_meef", "pattern_density"]


# geometry helpers:

def _layout_polygons(layout):
    """Polygons of the features of a 2D layout (rectangles or Manhattan polygons)."""

    if layout.polygons is not None:
        if not layout.manhattan:
            raise ValueError("the writer model needs Manhattan polygons (rectangles); this layout "
                             "is already curvilinear")
        return [counterclockwise(P) for P in layout.polygons]

    return [np.array([[x0 - a/2, y0 - b/2], [x0 + a/2, y0 - b/2], [x0 + a/2, y0 + b/2],
                      [x0 - a/2, y0 + b/2]]) for x0, y0, a, b in layout.features]


def _direction_1d(layout):
    """Axis (0: x, 1: y) across the features of a 1D layout."""

    return 0 if layout.pitch_y is None else 1


def pattern_density(layout, level=None):
    """Fraction of the period covered by the features (the written area).

    Parameters
    ----------
    layout : MaskLayout or LevelLayout
    level : str, optional
        LevelLayout: the features of this level only.

    Returns
    -------
    density : float
    """

    feats = _level_features(layout, level)
    if layout.is_1d:
        ax = _direction_1d(layout)
        pitch = layout.pitch_x if ax == 0 else layout.pitch_y
        return float(sum(f[2 + ax] for f in feats)/pitch)
    if layout.polygons is not None and level is None:
        rects = polygon_rectangles(_layout_polygons(layout))
    else:
        rects = feats

    return float(sum(a*b for _, _, a, b in rects)/(layout.pitch_x*layout.pitch_y))


def _level_features(layout, level):
    if level is None:
        return list(layout.features)
    if not isinstance(layout, LevelLayout):
        raise ValueError("a level needs a LevelLayout")

    return [f for f, lvl in zip(layout.features, layout.feature_levels) if lvl == level]


def _remove_loops(P):
    """Cut the small self-intersection loops out of a closed polygon (they
    appear where the edges of neighbouring rays cross near a corner)."""

    P = [np.asarray(p, float) for p in P]
    changed = True
    while changed and len(P) > 3:
        changed = False
        N = len(P)
        A = np.array(P)
        B = np.roll(A, -1, axis=0)
        for i in range(N):
            p, r = A[i], B[i] - A[i]
            j = (i + np.arange(2, N//2 + 1)) % N  # the shorter side only
            j = j[j != (i - 1) % N]
            if len(j) == 0:
                continue
            q, s = A[j], B[j] - A[j]
            den = r[0]*s[:, 1] - r[1]*s[:, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((q[:, 0] - p[0])*s[:, 1] - (q[:, 1] - p[1])*s[:, 0])/den
                u = ((q[:, 0] - p[0])*r[1] - (q[:, 1] - p[1])*r[0])/den
            hit = (den != 0) & (t > 0) & (t < 1) & (u > 0) & (u < 1)
            if np.any(hit):
                k = np.nonzero(hit)[0][-1]  # the farthest crossing removes the whole loop
                X = p + t[k]*r
                jk = j[k]
                if jk > i:
                    P = P[:i + 1] + [X] + P[jk + 1:]
                else:  # the loop wraps around the start
                    P = [X] + P[jk + 1:i + 1]
                changed = True
                break

    return np.array(P)


def _inner_depth(P, pts, dirs):
    """Half the length of the chord of the polygon P along -dirs from pts
    (the depth into the feature up to its middle)."""

    A, B = P, np.roll(P, -1, axis=0)
    d = -dirs
    s = B - A  # edges
    q = A[None, :, :] - pts[:, None, :]
    den = d[:, None, 0]*s[None, :, 1] - d[:, None, 1]*s[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (q[..., 0]*s[None, :, 1] - q[..., 1]*s[None, :, 0])/den
        u = (q[..., 0]*d[:, None, 1] - q[..., 1]*d[:, None, 0])/den
    t = np.where((den != 0) & (u >= 0) & (u <= 1) & (t > 1e-9*np.ptp(P)), t, np.inf)

    return 0.5*t.min(axis=1)


def round_corners(polygon, radius, radius_concave=None, n_arc=8):
    """Replace the corners of a Manhattan polygon by circular arcs.

    The arcs are tangent to both edges of a corner; the radius is limited to
    half the shorter edge at that corner.

    Parameters
    ----------
    polygon : (N, 2) array
        Manhattan polygon.
    radius : number
        Radius of the convex (outer) corners.
    radius_concave : number, optional
        Radius of the concave (inner) corners, default `radius`. Mask
        specifications often give both (the inner one is typically larger
        for a dark field write).
    n_arc : int, optional
        Segments per arc.

    Returns
    -------
    polygon : (M, 2) array
        Counterclockwise.
    """

    P = counterclockwise(polygon)
    if not is_manhattan(P):
        raise ValueError("round_corners() needs a Manhattan polygon")
    radius_concave = radius if radius_concave is None else radius_concave
    N = len(P)
    out = []
    for i in range(N):
        V, prev, nxt = P[i], P[i - 1], P[(i + 1) % N]
        l_in, l_out = np.linalg.norm(V - prev), np.linalg.norm(nxt - V)
        u, v = (V - prev)/l_in, (nxt - V)/l_out
        convex = u[0]*v[1] - u[1]*v[0] > 0  # left turn of a counterclockwise polygon
        r = min(radius if convex else radius_concave, l_in/2, l_out/2)
        if r <= 0:
            out.append(V)
            continue
        T1, T2 = V - r*u, V + r*v
        C = T1 + r*v  # = V - r*u + r*v for a right angle
        a1, a2 = np.arctan2(*(T1 - C)[::-1]), np.arctan2(*(T2 - C)[::-1])
        da = (a2 - a1 + np.pi) % (2*np.pi) - np.pi
        a = a1 + da*np.linspace(0, 1, n_arc + 1)
        out.extend(C + r*np.column_stack([np.cos(a), np.sin(a)]))

    return np.array(out)


def rounded_layout(layout, radius, radius_concave=None, n_arc=8):
    """A 2D layout with rounded corners (see `round_corners()`).

    Parameters
    ----------
    layout : MaskLayout
        Rectangles or Manhattan polygons, not overlapping.
    radius : number
        Radius of the convex corners (wafer scale).
    radius_concave : number, optional
        Radius of the concave corners, default `radius`.
    n_arc : int, optional
        Segments per arc.

    Returns
    -------
    MaskLayout
        Curvilinear polygons (exact Fourier coefficients).
    """

    if layout.is_1d:
        raise ValueError("1D layouts have no corners")
    polys = [round_corners(P, radius, radius_concave, n_arc) for P in _layout_polygons(layout)]

    return MaskLayout.from_polygons(layout.pitch_x, layout.pitch_y, polys, layout.tone,
                                    "{} (corners r = {:g})".format(layout.name, radius))


# the e-beam writer:

class EBeamWriter:
    """Proximity blur of an e-beam mask writer (double Gaussian model).

    The absorbed dose of a pattern p(x, y) (1 where the beam writes) is ::

        E = D*(p * G_alpha + eta*density)/(1 + eta)

    with G_alpha a normalized Gaussian of standard deviation alpha (beam,
    forward scattering and resist blur together), eta the ratio of
    backscattered to forward deposited energy and density the pattern
    density within the backscatter range. The resist develops where E
    exceeds `threshold`. With PEC, the dose D is set so that the edges of
    large features stay at their drawn positions,
    D = (1 + eta)/(1 + 2*eta*density) for threshold 0.5; `dose` multiplies
    it (a dose error of the writer).

    The written area are the features of the layout (for a clear field mask
    the absorber is written in negative resist, for a dark field mask the
    openings in positive resist).

    Parameters
    ----------
    alpha : number, optional
        Forward blur (standard deviation, mask scale).
    eta : number, optional
        Backscatter ratio (about 0.5 to 1 for 50 kV on chrome blanks).
    magnification : number, optional
        Reduction ratio of the projector (mask scale / wafer scale).
    threshold : number, optional
        Resist threshold (fraction of the dose of a large open area without
        backscatter).
    pec : bool, optional
        Proximity effect correction of the dose by the pattern density.
    dose : number, optional
        Relative dose (1: nominal).
    process_bias : number, optional
        CD change of develop and etch (wafer scale, added to all feature
        sizes, each edge moves by half of it).
    """

    def __init__(self, alpha=25.0, eta=0.0, magnification=4.0, threshold=0.5, pec=True, dose=1.0,
                 process_bias=0.0):

        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha, self.eta = float(alpha), float(eta)
        self.magnification = float(magnification)
        self.threshold, self.pec, self.dose = float(threshold), bool(pec), float(dose)
        self.process_bias = float(process_bias)

    def with_(self, **kwargs):
        """Copy with some parameters changed."""

        p = dict(alpha=self.alpha, eta=self.eta, magnification=self.magnification,
                 threshold=self.threshold, pec=self.pec, dose=self.dose, process_bias=self.process_bias)
        p.update(kwargs)

        return EBeamWriter(**p)

    @property
    def blur(self):
        """Forward blur at wafer scale (alpha/magnification)."""

        return self.alpha/self.magnification

    def relative_dose(self, density):
        """Dose of the writer (with PEC for this pattern density)."""

        if self.pec:
            return self.dose*(1 + self.eta)/(1 + 2*self.eta*density)*2*self.threshold

        return self.dose

    def edge_level(self, density):
        """Forward exposure (0..1) at which the resist develops: an infinite
        straight edge sits where the blurred pattern equals this level."""

        return self.threshold*(1 + self.eta)/self.relative_dose(density) - self.eta*density

    @property
    def corner_pullback(self):
        """Pullback of a large convex corner along its diagonal, wafer scale
        (density 0, so with PEC the straight edges stay in place).

        The forward exposure at a distance s inside a corner along the
        diagonal is Phi(s/(sqrt(2)*sigma))**2, the edges sit at Phi(u) =
        level."""

        f0 = self.edge_level(0.0)
        s = self.blur

        return np.sqrt(2)*s*ndtri(np.sqrt(f0)) - np.sqrt(2)*s*ndtri(f0)

    @property
    def corner_radius(self):
        """Radius of the circular arc with the same diagonal pullback as
        `corner_pullback` (wafer scale): r*(sqrt(2) - 1) = pullback."""

        return self.corner_pullback/(np.sqrt(2) - 1)

    # exposure:

    def _exposure_function(self, layout, level=None):
        """f(x, y) -> forward exposure (0..1) of the written pattern."""

        s2 = np.sqrt(2)*self.blur
        reach = 6*self.blur
        feats = _level_features(layout, level)
        if layout.is_1d:
            ax = _direction_1d(layout)
            pitch = layout.pitch_x if ax == 0 else layout.pitch_y
            edges = [((f[ax] - f[2 + ax]/2), (f[ax] + f[2 + ax]/2)) for f in feats]
            ext = max([abs(e) for ab in edges for e in ab] + [0.0])
            K = int(np.ceil((ext + reach)/pitch)) + 1

            def f(x, y):
                u = np.asarray(x if ax == 0 else y, float)
                E = np.zeros(u.shape)
                for a, b in edges:
                    for k in range(-K, K + 1):
                        E += 0.5*(erf((u - a - k*pitch)/s2) - erf((u - b - k*pitch)/s2))
                return E
            return f

        if layout.polygons is not None and level is None:
            rects = polygon_rectangles(_layout_polygons(layout))
        else:
            rects = feats
        Px, Py = layout.pitch_x, layout.pitch_y
        ext_x = max([abs(x0) + a/2 for x0, _, a, _ in rects] + [0.0])
        ext_y = max([abs(y0) + b/2 for _, y0, _, b in rects] + [0.0])
        Kx = int(np.ceil((ext_x + reach)/Px)) + 1
        Ky = int(np.ceil((ext_y + reach)/Py)) + 1

        def f(x, y):
            x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
            E = np.zeros(x.shape)
            for x0, y0, a, b in rects:
                for i in range(-Kx, Kx + 1):
                    xc = x0 + i*Px
                    gx = 0.5*(erf((x - xc + a/2)/s2) - erf((x - xc - a/2)/s2))
                    if not np.any(gx > 1e-12):
                        continue
                    for j in range(-Ky, Ky + 1):
                        yc = y0 + j*Py
                        E += gx*0.5*(erf((y - yc + b/2)/s2) - erf((y - yc - b/2)/s2))
            return E

        return f

    def exposure(self, layout, x, y=0.0, density=None, level=None):
        """Absorbed dose relative to the resist threshold (> 1 develops).

        Parameters
        ----------
        layout : MaskLayout or LevelLayout
        x, y : arrays
            Positions (wafer scale), broadcast against each other.
        density : number, optional
            Pattern density within the backscatter range, default that of
            the layout (of the level).
        level : str, optional
            LevelLayout: the write of this level.

        Returns
        -------
        E : array
            Dose over threshold.
        """

        rho = pattern_density(layout, level) if density is None else density
        F = self._exposure_function(layout, level)(x, y)

        return self.relative_dose(rho)*(F + self.eta*rho)/(1 + self.eta)/self.threshold

    # the made mask:

    def _edges_along_rays(self, f, level, P, d, t_in, t_out, n_iter=50):
        """Distances t along the rays P + t*d to the first point, coming from
        -t_in (inside), where f falls below the level (a coarse scan, then
        bisection); 0 where f stays above it up to t_out (merged with a
        neighbour), -t_in where it is below already at -t_in (lost)."""

        n = len(P)
        t_in = np.broadcast_to(np.asarray(t_in, float), (n,)).copy()
        t_out = np.broadcast_to(np.asarray(t_out, float), (n,)).copy()
        K = int(max(16, np.ceil(np.max(t_in + t_out)/(self.blur/3)))) + 1
        T = -t_in[:, None] + (t_in + t_out)[:, None]*np.linspace(0, 1, K)[None, :]
        above = f(P[:, 0, None] + T*d[:, 0, None], P[:, 1, None] + T*d[:, 1, None]) >= level
        gone = ~above[:, 0]
        below = ~above
        below[:, 0] = False
        ok = ~gone & below.any(axis=1)
        k = np.argmax(below, axis=1)  # first sample below the level
        rows = np.arange(n)
        a, b = T[rows, np.maximum(k - 1, 0)], T[rows, k]
        for _ in range(n_iter):
            m = (a + b)/2
            up = f(P[:, 0] + m*d[:, 0], P[:, 1] + m*d[:, 1]) >= level
            a, b = np.where(up, m, a), np.where(up, b, m)
        t = (a + b)/2
        t[~ok & ~gone] = 0.0
        t[gone] = -t_in[gone]

        return t, ok, gone

    def made_layout(self, layout, density=None, spacing=None, n_fan=9):
        """The developed mask: the contour where the dose reaches the
        threshold, plus the process bias.

        Parameters
        ----------
        layout : MaskLayout or LevelLayout
            1D layouts (lines, also LevelLayouts such as alternating PSMs,
            each level a write of its own) stay rectangles with moved
            edges; 2D layouts of rectangles or Manhattan polygons (not
            overlapping) become curvilinear polygons.
        density : number or dict, optional
            Pattern density in the backscatter range (dict: per level),
            default that of the layout.
        spacing : number, optional
            Distance of the contour points along the edges (2D), default
            blur/2.
        n_fan : int, optional
            Rays through each corner (2D).

        Returns
        -------
        MaskLayout or LevelLayout
        """

        if layout.is_1d:
            return self._made_1d(layout, density)
        if isinstance(layout, LevelLayout) and len(set(layout.feature_levels)) > 1:
            raise NotImplementedError("2D level layouts need rectangles; made masks of 2D features "
                                      "are curvilinear")

        rho = pattern_density(layout) if density is None else density
        level = self.edge_level(rho)
        if not 0 < level < 1:
            raise ValueError("the dose does not print (edge level {:.3g})".format(level))
        f = self._exposure_function(layout)
        s = self.blur
        spacing = s/2 if spacing is None else spacing
        polys = []
        lost = merged = False
        for P in _layout_polygons(layout):
            pts, dirs, t_ins = [], [], []
            N = len(P)
            size = np.min(P.max(axis=0) - P.min(axis=0))
            t_in = 0.49*size
            lengths = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
            # corner zones: rays from the center C of an arc of radius r tangent
            # to both edges, so that the rays of a corner never cross
            r = np.minimum(np.minimum(lengths, np.roll(lengths, 1))/2, 4*s)
            for i in range(N):
                V = P[i]
                u = (V - P[i - 1])/lengths[i - 1]
                v = (P[(i + 1) % N] - V)/lengths[i]
                convex = u[0]*v[1] - u[1]*v[0] > 0
                C = V - r[i]*u + r[i]*v
                e1, e2 = (V - r[i]*u - C)/r[i], (V + r[i]*v - C)/r[i]  # C to the tangent points
                a1 = np.arctan2(e1[1], e1[0])
                da = (np.arctan2(e2[1], e2[0]) - a1 + np.pi) % (2*np.pi) - np.pi
                for a in a1 + da*np.linspace(0, 1, n_fan + 2):
                    e = np.array([np.cos(a), np.sin(a)])
                    if convex:  # from the arc outward; inside reaches C
                        pts.append(C + r[i]*e)
                        dirs.append(e)
                        t_ins.append(r[i])
                    else:  # C lies outside, in the notch: from the drawn corner towards C
                        pts.append(C + e*r[i]/max(e @ e1, e @ e2))
                        dirs.append(-e)
                        t_ins.append(np.nan)
                # the edge from V to the next vertex, between the corner zones
                _W, L = P[(i + 1) % N], lengths[i]
                n = np.array([v[1], -v[0]])  # outward normal of a counterclockwise polygon
                free = L - r[i] - r[(i + 1) % N]
                k = int(np.ceil(free/spacing))
                for frac in (np.arange(k) + 0.5)/max(k, 1):
                    pts.append(V + (r[i] + frac*free)*v)
                    dirs.append(n)
                    t_ins.append(np.nan)
            pts, dirs, t_ins = np.array(pts), np.array(dirs), np.array(t_ins)
            free = np.isnan(t_ins)
            t_ins[free] = np.minimum(_inner_depth(P, pts[free], dirs[free]), t_in)
            t_out = np.full(len(pts), 6*s)
            t, ok, gone = self._edges_along_rays(f, level, pts, dirs, t_ins, t_out)
            lost |= bool(np.any(gone))
            if np.all(gone):  # the feature does not develop at all
                continue
            on_border = ((np.abs(pts[:, 0]) > layout.pitch_x/2 - 4*s)
                         | (np.abs(pts[:, 1]) > layout.pitch_y/2 - 4*s))
            merged |= bool(np.any(~ok & ~gone & ~on_border))
            Q = pts + t[:, None]*dirs
            Q = Q[np.any(np.abs(Q - np.roll(Q, 1, axis=0)) > 1e-9*size, axis=1)]  # shared tangent points
            Q = _remove_loops(Q)
            if self.process_bias != 0:
                Q = offset_polygon(Q, self.process_bias/2)
            Q = clip_to_rectangle(Q, -layout.pitch_x/2, -layout.pitch_y/2, layout.pitch_x/2,
                                  layout.pitch_y/2)
            if Q is not None:
                polys.append(Q)
        if lost:
            warnings.warn("parts of features do not develop (too small for the blur and dose)", stacklevel=2)
        if merged:
            warnings.warn("features merge with their neighbours (gap too small for the blur)", stacklevel=2)

        if not polys:
            raise ValueError("nothing develops")

        return MaskLayout.from_polygons(layout.pitch_x, layout.pitch_y, polys, layout.tone,
                                        "{} (made)".format(layout.name))

    def _made_1d(self, layout, density):
        ax = _direction_1d(layout)
        levels = layout.feature_levels if isinstance(layout, LevelLayout) else [None]*len(layout.features)
        new = list(layout.features)
        for lvl in set(levels):
            rho = density.get(lvl) if isinstance(density, dict) else density
            rho = pattern_density(layout, lvl) if rho is None else rho
            level = self.edge_level(rho)
            if not 0 < level < 1:
                raise ValueError("the dose does not print (edge level {:.3g})".format(level))
            f = self._exposure_function(layout, lvl)
            idx = [i for i, l in enumerate(levels) if l == lvl]
            P, D, t_in = [], [], []
            for i in idx:
                c, w = layout.features[i][ax], layout.features[i][2 + ax]
                for sgn in (-1, 1):
                    p = [0.0, 0.0]
                    p[ax] = c + sgn*w/2
                    dvec = [0.0, 0.0]
                    dvec[ax] = sgn
                    P.append(p)
                    D.append(dvec)
                    t_in.append(0.49*w)
            P, D = np.array(P), np.array(D)
            t, ok, gone = self._edges_along_rays(f, level, P, D, np.array(t_in), 6*self.blur)
            if np.any(gone):
                warnings.warn("features do not develop (too small for the blur and dose)", stacklevel=2)
            for k, i in enumerate(idx):
                x0, y0, a, b = layout.features[i]
                lo = P[2*k, ax] - t[2*k]
                hi = P[2*k + 1, ax] + t[2*k + 1]
                w = max(hi - lo + self.process_bias, 0.0)
                c = (lo + hi)/2
                new[i] = (c, y0, w, b) if ax == 0 else (x0, c, a, w)
        name = "{} (made)".format(layout.name)
        if isinstance(layout, LevelLayout):
            return LevelLayout(layout.pitch_x, layout.pitch_y, [f + (l,) for f, l in zip(new, levels)],
                               layout.background, layout.tone, name)

        return MaskLayout(layout.pitch_x, layout.pitch_y, new, layout.tone, name)

    def __repr__(self):
        return ("EBeamWriter(alpha={:g}, eta={:g}, M={:g}, threshold={:g}, pec={}, dose={:g}, "
                "process_bias={:g})").format(self.alpha, self.eta, self.magnification, self.threshold,
                                             self.pec, self.dose, self.process_bias)


# CD errors over the mask:

class MaskCDErrorMap:
    """Mask CD errors over the exposure field.

    dCD(x, y) = mean + sum_ij c_ij P_i(x') P_j(y')            (signature)
                + loading*(density(x, y) - density_ref)       (develop/etch loading)
                + random field (rms, Gaussian correlation)

    with Legendre polynomials P_i of the field coordinates scaled to
    [-1, 1]. The random part is a Gaussian random field with the covariance
    rms**2*exp(-r**2/(2*correlation**2)) (random Fourier features: the same
    seed gives the same mask at any points).

    Parameters
    ----------
    field : (width, height), optional
        Size of the exposure field, centered on 0 (default 26 x 33 mm at
        wafer scale).
    mean : number, optional
        Mean to target (wafer scale, as all CD errors).
    signature : dict {(i, j): c}, optional
        Legendre coefficients, e.g. {(2, 0): 0.3, (0, 2): 0.3} for a bowl.
    loading : number, optional
        CD change per unit of pattern density.
    density : callable (x, y) -> density, optional
        Pattern density across the field.
    density_ref : number, optional
        The density at which the loading term vanishes (the density the
        process was tuned for).
    rms : number, optional
        Standard deviation of the random part.
    correlation : number, optional
        Correlation length of the random part (field units).
    seed : int, optional
    n_modes : int, optional
        Number of random Fourier features.
    """

    @keyword_options
    def __init__(self, field=(26.0, 33.0), mean=0.0, signature=None, loading=0.0, density=None,
                 *, density_ref=0.0, rms=0.0, correlation=2.0, seed=0, n_modes=400):

        self.field = (float(field[0]), float(field[1]))
        self.mean = float(mean)
        self.signature = dict(signature or {})
        self.loading, self.density, self.density_ref = float(loading), density, float(density_ref)
        self.rms, self.correlation = float(rms), float(correlation)
        rng = np.random.default_rng(seed)
        self._k = rng.normal(0.0, 1.0/self.correlation, (n_modes, 2))
        self._phi = rng.uniform(0, 2*np.pi, n_modes)

    def components(self, x, y):
        """The parts of the CD error.

        Parameters
        ----------
        x, y : arrays
            Field positions, broadcast against each other.

        Returns
        -------
        parts : dict of arrays
            "signature" (including the mean), "loading", "random".
        """

        from numpy.polynomial import legendre

        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        xs, ys = 2*x/self.field[0], 2*y/self.field[1]
        sig = np.full(x.shape, self.mean)
        for (i, j), c in self.signature.items():
            ci, cj = np.zeros(i + 1), np.zeros(j + 1)
            ci[i] = cj[j] = 1.0
            sig = sig + c*legendre.legval(xs, ci)*legendre.legval(ys, cj)
        load = np.zeros(x.shape)
        if self.density is not None and self.loading != 0:
            load = self.loading*(np.asarray(self.density(x, y), float) - self.density_ref)
        rnd = np.zeros(x.shape)
        if self.rms > 0:
            ph = x[..., None]*self._k[:, 0] + y[..., None]*self._k[:, 1] + self._phi
            rnd = self.rms*np.sqrt(2.0/len(self._phi))*np.cos(ph).sum(axis=-1)

        return {"signature": sig, "loading": load, "random": rnd}

    def __call__(self, x, y):
        """Total CD error at field positions (x, y)."""

        return sum(self.components(x, y).values())

    def grid(self, n_x=53, n_y=67):
        """Field positions and the CD errors on a grid.

        Parameters
        ----------
        n_x, n_y : int, optional
            Grid points.

        Returns
        -------
        x, y : 1D arrays
        dcd : (n_y, n_x) array
        """

        x = np.linspace(-self.field[0]/2, self.field[0]/2, n_x)
        y = np.linspace(-self.field[1]/2, self.field[1]/2, n_y)

        return x, y, self(x[None, :], y[:, None])


# into the wafer:

def cd_vs_mask_bias(sim, biases, level=None, threshold=0.3, dose=1.0, focus=0.0, N=801, direction=None):
    """Printed CD against a mask bias (a mask CD error, wafer scale).

    Parameters
    ----------
    sim : LithoSimulation
    biases : array
        Mask CD changes (wafer scale; each edge moves by half).
    level : str, optional
        LevelLayout: bias the features of this level only (e.g. the
        shifter openings of an alternating PSM, written in a second write).
    threshold, dose, focus, N, direction :
        See `LithoSimulation.cd()`.

    Returns
    -------
    cds : array
    """

    out = []
    for b in np.atleast_1d(biases):
        bias = {level: b} if level is not None else b
        out.append(sim.with_(layout=sim.layout.scaled(bias=bias)).cd(threshold, dose, focus, 0.0, N,
                                                                       direction))

    return np.array(out)


@keyword_options
def wafer_cd_errors(sim, mask_errors, level=None, threshold=0.3, dose=1.0, *, focus=0.0, linear=False,
                    n_samples=7, N=801, direction=None):
    """Wafer CD errors caused by mask CD errors.

    Parameters
    ----------
    sim : LithoSimulation
        The nominal mask.
    mask_errors : array
        Mask CD errors (wafer scale), e.g. from a `MaskCDErrorMap`.
    level : str, optional
        See `cd_vs_mask_bias()`.
    threshold, dose, focus, N, direction :
        See `LithoSimulation.cd()`.
    linear : bool, optional
        True: MEEF times the mask error (MEEF from the CD vs bias curve at
        zero); False: the CD vs bias curve sampled at `n_samples` biases over
        the range of the errors and interpolated with a cubic polynomial
        (the nonlinear MEEF of large errors).
    n_samples : int, optional

    Returns
    -------
    dcd_wafer : array
        Same shape as mask_errors.
    meef : float
        The MEEF at zero bias.
    """

    e = np.asarray(mask_errors, float)
    span = max(np.nanmax(np.abs(e)), 0.25)
    b = np.linspace(-span, span, n_samples if n_samples % 2 else n_samples + 1)
    cds = cd_vs_mask_bias(sim, b, level, threshold, dose, focus, N, direction)
    coef = np.polyfit(b, cds - cds[len(b)//2], min(3, len(b) - 1))
    meef = float(np.polyval(np.polyder(coef), 0.0))
    if linear:
        return meef*e, meef

    return np.polyval(coef, e), meef


def mask_linearity(writer, layout, biases, density=None, direction=None):
    """CD of the made mask against the drawn CD (both wafer scale).

    Parameters
    ----------
    writer : EBeamWriter
    layout : MaskLayout or LevelLayout
        The drawn layout; its first feature is measured.
    biases : array
        Changes of the drawn CDs.
    density : number, optional
        See `EBeamWriter.made_layout()`.
    direction : {"x", "y"}, optional
        Measure along this direction (default x, y for lines along x).

    Returns
    -------
    drawn, made : arrays
        CDs of the first feature.
    """

    if direction is None:
        direction = "y" if layout.pitch_x is None else "x"
    k = 2 if direction == "x" else 3
    drawn, made = [], []
    for b in np.atleast_1d(biases):
        L = layout.scaled(bias=b)
        drawn.append(L.features[0][k])
        made.append(writer.made_layout(L, density).features[0][k])

    return np.array(drawn), np.array(made)


def made_meef(sim, writer, delta=1.0, threshold=0.3, dose=1.0, focus=0.0, density=None, N=801,
              direction=None):
    """MEEF of the drawn and of the made mask.

    The drawn layout of `sim` is biased by -delta/2 and +delta/2 and
    written; the wafer CDs of the made masks give dCD_wafer/dCD_drawn, the
    made CDs dCD_made/dCD_drawn (the slope of the mask linearity), and their
    ratio the MEEF of the made mask, dCD_wafer/dCD_made.

    Parameters
    ----------
    sim : LithoSimulation
        With the drawn layout.
    writer : EBeamWriter
    delta : number, optional
        Total change of the drawn CD (wafer scale).
    threshold, dose, focus, N, direction :
        See `LithoSimulation.cd()`.
    density : number, optional
        See `EBeamWriter.made_layout()`.

    Returns
    -------
    result : dict
        "meef_drawn" (wafer CD per drawn CD through the writer),
        "linearity" (made CD per drawn CD), "meef_made" (wafer CD per made
        CD), "cd_made" and "cd_wafer" (at the nominal drawn CD).
    """

    if direction is None:
        direction = "y" if sim.layout.pitch_x is None else "x"
    k = 2 if direction == "x" else 3
    made, wafer = [], []
    for b in (-delta/2, 0.0, delta/2):
        L = writer.made_layout(sim.layout.scaled(bias=b), density)
        made.append(L.features[0][k])
        wafer.append(sim.with_(layout=L).cd(threshold, dose, focus, 0.0, N, direction))
    lin = (made[2] - made[0])/delta
    meef_drawn = (wafer[2] - wafer[0])/delta

    return {"meef_drawn": meef_drawn, "linearity": lin, "meef_made": meef_drawn/lin,
            "cd_made": made[1], "cd_wafer": wafer[1]}
