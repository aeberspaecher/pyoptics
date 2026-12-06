"""Concept sketches added by the notebook review: image placement and
telecentricity, the edge library mask model, the carpet cloak map, the
polarization states of a pancake lens, twisted beams, the tolerance chain of
a scanner lens and an unrolled deconvolution solver. See pyoptics.sketch."""

import numpy as np

from ._primitives import EDGE, GLASS, ILLUMINATION, IMAGING, METAL, STRAY, _finish, _patches, label
from ._instruments import arrow, band, beam_splitter, laser
from ._sources import _flow_box


def image_placement(ax, title=None):
    """Sketch of where an image lands (notebook 404, magnification, distortion
    and telecentricity), not to scale.

    Left: the image plane near one field point. The nominal image point m h
    (paraxial magnification times object height) and the real image point
    differ by the distortion; magnification errors are the part of this
    shift that is linear in the field. Right: the cone of light arriving
    tilted by the telecentricity angle; in a defocused plane the blur spot
    is centred a distance dz tan(theta) away, so defocus moves the image.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    # left panel: placement in the image plane
    ax.plot([-4.6, -0.6], [0, 0], color="0.3", lw=1.2)
    label(ax, -0.7, -0.25, "image plane", fontsize=8, ha="right")
    ax.plot([-4.3, -4.3], [-0.1, 0.1], color="0.3")
    label(ax, -4.3, -0.3, "axis", fontsize=8)
    xn, xr = -2.6, -1.9
    for x0, x1, col in ((-3.4, xn, "0.7"), (-1.2, xn, "0.7")):
        ax.plot([x0, x1], [2.6, 0], color=col, lw=0.8, ls="--")
    band(ax, np.array([-3.1, xr]), np.array([2.6, 0]), np.array([-0.7, xr]), np.array([2.6, 0]),
         color=IMAGING, alpha=0.18)
    ax.plot([xn], [0], "o", ms=6, mfc="white", mec="0.3", zorder=6)
    ax.plot([xr], [0], "o", ms=6, color=IMAGING, zorder=6)
    label(ax, xn, -0.32, "nominal\nm h", fontsize=8, va="top")
    label(ax, xr + 0.15, -0.32, "real\nimage", fontsize=8, va="top", color=IMAGING)
    arrow(ax, xn, 0.45, xr, 0.45, color=STRAY, style="<|-|>")
    label(ax, xn - 0.25, 0.45, "distortion\n(+ magnification\nerror)", fontsize=8, color=STRAY, ha="right")
    label(ax, -2.6, 3.0, "placement: where the focus lands", fontsize=9)

    # right panel: telecentricity
    zc = 3.2
    th = np.radians(14)
    for y in (0.0, -0.9):
        ax.plot([zc - 1.9, zc + 1.9], [y, y], color="0.3", lw=1.2)
    label(ax, zc + 2.0, 0.0, "best focus", fontsize=8, ha="left")
    label(ax, zc + 2.0, -0.9, "defocus dz", fontsize=8, ha="left")
    half = np.radians(16)
    top = 2.6
    for s in (-1, 1):
        a = th + s*half
        ax.plot([zc + top*np.tan(a), zc - 0.9*np.tan(a)], [top, -0.9], color=IMAGING, lw=0.9)
    ax.plot([zc + top*np.tan(th), zc - 0.9*np.tan(th)], [top, -0.9], color=ILLUMINATION, lw=1.4)
    label(ax, zc + top*np.tan(th) + 0.1, top - 0.2, "chief ray", fontsize=8, ha="left", color=ILLUMINATION)
    ax.plot([zc, zc], [-1.3, top], color="0.5", lw=0.8, ls=":")
    a = np.linspace(np.pi/2 - th, np.pi/2, 20)
    ax.plot(zc + 1.3*np.cos(a), 1.3*np.sin(a), "k", lw=0.8)
    label(ax, zc + 0.22, 1.55, "θ", fontsize=11)
    xs = zc - 0.9*np.tan(th)
    ax.plot([xs], [-0.9], "o", ms=6, color=IMAGING, zorder=6)
    arrow(ax, zc, -1.25, xs, -1.25, color=STRAY, style="<|-|>")
    label(ax, (zc + xs)/2, -1.55, "shift dz tan θ", fontsize=8, color=STRAY)
    label(ax, zc, 3.0, "telecentricity: the angle of arrival", fontsize=9)
    _finish(ax, (-4.8, 6.2), (-1.9, 3.3), title)


def energetic_telecentricity(ax, title=None):
    """Sketch of chief ray against energetic telecentricity (notebook 822,
    telecentricity across the slit), not to scale.

    The cone of light arrives at the wafer with its chief ray along the
    normal, but the light is not spread evenly over the cone: coatings,
    vignetting and a decentred pupil make one side brighter. The centroid
    of the light, not the chief ray, is the direction in which the image
    moves through focus.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mp = _patches()
    top = 3.0
    half = np.radians(30)
    n = 24
    edges = np.linspace(-half, half, n + 1)
    weights = 0.25 + 0.75*(edges[:-1] + edges[1:] + 2*half)/(4*half)
    for a0, a1, w in zip(edges[:-1], edges[1:], weights):
        ax.add_patch(mp.Polygon([[0, 0], [top*np.tan(a0), top], [top*np.tan(a1), top]], closed=True,
                                facecolor=IMAGING, alpha=0.08 + 0.5*w**2, edgecolor="none"))
    for a in (-half, half):
        ax.plot([0, top*np.tan(a)], [0, top], color=IMAGING, lw=0.9)
    centroid = np.sum(weights**2*(edges[:-1] + edges[1:])/2)/np.sum(weights**2)
    ax.plot([0, 0], [-1.0, top + 0.2], color=ILLUMINATION, lw=1.5)
    label(ax, -0.1, top + 0.35, "chief ray", fontsize=8, ha="right", color=ILLUMINATION)
    ax.plot([-1.0*np.tan(centroid), (top + 0.2)*np.tan(centroid)], [-1.0, top + 0.2], color=STRAY, lw=1.5,
            ls="--")
    label(ax, (top + 0.2)*np.tan(centroid) + 0.1, top + 0.35, "centroid of the light", fontsize=8,
          ha="left", color=STRAY)
    for y, text in ((0.0, "wafer, best focus"), (-1.0, "wafer, defocused")):
        ax.plot([-2.3, 2.6], [y, y], color="0.3", lw=1.2)
        label(ax, 2.7, y, text, fontsize=8, ha="left")
    x1 = -1.0*np.tan(centroid)
    ax.plot([x1], [-1.0], "o", ms=6, color=STRAY, zorder=6)
    arrow(ax, 0, -1.35, x1, -1.35, color=STRAY, style="<|-|>")
    label(ax, x1/2, -1.65, "image shift through focus", fontsize=8, color=STRAY)
    label(ax, -2.2, 2.2, "darker side:\nmore reflection loss\nat steep surfaces", fontsize=8, ha="left")
    label(ax, 1.9, 1.3, "brighter\nside", fontsize=8, ha="left")
    _finish(ax, (-2.5, 4.6), (-2.0, 3.6), title)


def edge_library_mask(ax, title=None):
    """Sketch of the edge library (edge domain decomposition) mask model
    (notebook 815, quasi-rigorous mask model), not to scale.

    Top: a thick absorber line on the mask blank and the rigorous near
    field below it, which deviates from the Kirchhoff step mainly within
    about a wavelength of each edge. Middle: the Kirchhoff transmission, a
    step function. Bottom: the correction of an isolated edge, computed
    once rigorously and stored, placed at every edge of the layout. The sum
    of the two approximates the rigorous field.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    x = np.linspace(-3, 3, 600)
    a, b = -1.0, 1.0

    def step(x):
        return np.where((x > a) & (x < b), 0.05, 1.0)

    def edge(x, x0, s):
        return s*0.28*np.exp(-((x - x0)/0.28)**2)*np.cos(5*(x - x0))

    rig = step(x) + edge(x, a, 1) + edge(x, b, -1)
    rig = np.convolve(rig, np.ones(15)/15, mode="same")
    rig[:8], rig[-8:] = 1.0, 1.0
    rows = [(3.1, "rigorous near field", rig, "0.15"), (1.6, "Kirchhoff: the drawn layout", step(x), IMAGING),
            (0.0, "edge library: one stored\ncorrection per edge", edge(x, a, 1) + edge(x, b, -1), STRAY)]
    mp = _patches()
    ax.add_patch(mp.Rectangle((-3, 4.55), 6, 0.35, facecolor=GLASS, edgecolor=EDGE))
    ax.add_patch(mp.Rectangle((a, 4.2), b - a, 0.35, facecolor=METAL, edgecolor="none"))
    label(ax, 3.15, 4.72, "blank", fontsize=8, ha="left")
    label(ax, 3.15, 4.37, "absorber", fontsize=8, ha="left")
    for xe in (a, b):
        ax.add_patch(mp.Rectangle((xe - 0.45, -0.75), 0.9, 5.0, facecolor=STRAY, alpha=0.06, edgecolor="none"))
    for y0, text, f, col in rows:
        ax.plot([-3, 3], [y0, y0], color="0.8", lw=0.6)
        ax.plot(x, y0 + 0.9*(f - (0 if col != STRAY else 0)), color=col, lw=1.3)
        label(ax, 3.15, y0 + 0.45, text, fontsize=8, ha="left", color=col)
    label(ax, -3.15, 1.05, "+", fontsize=16, ha="right")
    label(ax, 0, -0.55, "edge regions: about a wavelength at mask scale", fontsize=8, color=STRAY)
    _finish(ax, (-3.6, 6.6), (-0.9, 5.1), title)


def carpet_cloak_map(ax, title=None):
    """Sketch of the carpet cloak as a coordinate map (notebook 233, carpet
    cloak), not to scale.

    Left: the virtual plane, a flat mirror with a straight coordinate grid
    and a ray reflected as by a mirror. Right: the physical plane, where the
    mirror has a bump; the map w(x, y) bends the grid lines over the bump,
    and a graded index n^2 = abs(dw/dz)^2 in the cloak region makes the ray
    leave as if the mirror were flat.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    W, H = 3.0, 2.0
    h0 = 0.55

    def bump(x):
        return h0*np.exp(-(x/0.6)**2)

    for x0, phys in ((-3.6, False), (1.0, True)):
        xs = np.linspace(-W/2, W/2, 200)
        floor = bump(xs) if phys else 0*xs
        ax.fill_between(x0 + xs + W/2, -0.25, floor, color=METAL, alpha=0.8, lw=0)
        if phys:
            ax.fill_between(x0 + xs + W/2, floor, H, color=GLASS, alpha=0.6, lw=0)
        for k in range(1, 8):
            v = k/8
            y = floor + v*(H - floor)
            ax.plot(x0 + xs + W/2, y, color="0.55", lw=0.6)
        for u in np.linspace(-W/2, W/2, 11)[1:-1]:
            fl = bump(u) if phys else 0.0
            ax.plot([x0 + u + W/2, x0 + u + W/2], [fl, H], color="0.55", lw=0.6)
        # a ray as a flat mirror reflects it
        ax.plot([x0 + 0.1, x0 + W/2], [H, 0.0 if not phys else 0.0], color=STRAY, lw=1.4, alpha=0)
        zin, zout = x0 + 0.15, x0 + W - 0.15
        if not phys:
            ax.plot([zin, x0 + W/2, zout], [H, 0.0, H], color=STRAY, lw=1.4)
        else:
            t = np.linspace(0, 1, 60)
            xr = zin + (zout - zin)*t
            yr = np.abs(2*t - 1)*H
            yr = yr + bump(xr - x0 - W/2)*(1 - yr/H)
            ax.plot(xr, yr, color=STRAY, lw=1.4)
        label(ax, x0 + W/2, H + 0.3, "physical plane: bump + graded index" if phys
              else "virtual plane: flat mirror", fontsize=9)
    arrow(ax, -0.4, 1.0, 0.8, 1.0, color="0.2", lw=1.2, text="w(x, y)", text_pos=(0.2, 1.3), fontsize=9)
    label(ax, 2.5, -0.55, "n² = |dw/dz|²  (nearly conformal map)", fontsize=8)
    label(ax, -2.1, -0.55, "vacuum above a flat mirror", fontsize=8)
    _finish(ax, (-3.8, 4.2), (-0.8, 2.6), title)


def pancake_states(ax, title=None):
    """Sketch of the polarization states along the folded path of a pancake
    lens (notebook 922, pancake lenses), unfolded into three passes.

    The display light is linear (x), turned circular by the display's
    quarter wave plate (QWP at +45°). Pass 1: through the half mirror, the
    cavity QWP (-45°) turns it linear along x, and the reflective polarizer
    reflects x. Pass 2: back through the QWP (circular), reflected by the
    half mirror, which flips the handedness. Pass 3: the QWP turns it linear
    along y, and the reflective polarizer transmits it to the eye.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    elements = [(0.0, "display\n+ pol. x"), (1.0, "QWP\n+45°"), (2.2, "half\nmirror"), (3.4, "QWP\n−45°"),
                (4.6, "reflective\npolarizer")]
    rows = [(2.0, 1, "pass 1"), (1.0, -1, "pass 2"), (0.0, 1, "pass 3")]
    for z, text in elements:
        ax.plot([z, z], [-0.45, 2.45], color="0.6", lw=2.2 if z in (2.2, 4.6) else 1.2,
                ls="-" if z != 0 else ":")
        label(ax, z, 2.85, text, fontsize=8)

    def icon(z, y, kind):
        r = 0.17
        if kind == "x":
            ax.plot([z - r, z + r], [y, y], color=IMAGING, lw=2)
        elif kind == "y":
            ax.plot([z, z], [y - r, y + r], color=IMAGING, lw=2)
        else:
            t = np.linspace(0, 2*np.pi, 60)
            ax.plot(z + r*np.cos(t), y + r*np.sin(t), color=IMAGING, lw=1.4)
            s = 1 if kind == "L" else -1
            ax.annotate("", xy=(z + r, y + s*0.03), xytext=(z + r, y - s*0.03),
                        arrowprops=dict(arrowstyle="-|>", color=IMAGING, lw=1.2, mutation_scale=8))
    seq = [
        (2.0, 0.0, 4.6, [(0.5, "x"), (1.6, "L"), (2.8, "L"), (4.0, "x")]),
        (1.0, 4.6, 2.2, [(4.0, "x"), (2.8, "L")]),
        (0.0, 2.2, 5.6, [(2.8, "R"), (4.0, "y"), (5.2, "y")]),
    ]
    for y, z0, z1, icons in seq:
        arrow(ax, z0, y, z1, y, color=STRAY, lw=1.2)
        for z, k in icons:
            icon(z, y + 0.33, k)
    arrow(ax, 4.6, 2.0, 4.6, 1.0, color=STRAY, lw=1.0, style="-")
    arrow(ax, 2.2, 1.0, 2.2, 0.0, color=STRAY, lw=1.0, style="-")
    for y, _, text in rows:
        label(ax, -0.45, y, text, fontsize=8, ha="right")
    label(ax, 4.75, 1.5, "x is reflected", fontsize=7, ha="left")
    label(ax, 2.05, 0.5, "reflection flips\nthe handedness", fontsize=7, ha="right")
    label(ax, 5.25, -0.3, "eye: y passes", fontsize=8)
    label(ax, 2.6, -0.75, "L, R: circular polarization; the gap is crossed three times", fontsize=8)
    _finish(ax, (-1.2, 6.2), (-1.0, 3.2), title)


def twisted_beam(ax, title=None):
    """Sketch of simple astigmatic against general astigmatic (twisted)
    beams (notebook 112, beam quality).

    Top: behind a cylindrical lens aligned with x the intensity ellipse
    changes its aspect ratio along z, but its axes stay along x and y; each
    axis can be measured on its own. Bottom: behind a rotated cylindrical
    lens the ellipse turns as it propagates; the principal axes measured in
    one plane do not hold in the next, and the beam needs all ten second
    moments.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    zs = np.linspace(0, 6, 7)
    t = np.linspace(0, 2*np.pi, 80)
    for y0, rot, text in ((1.6, False, "simple astigmatic: axes stay along x and y"),
                          (0.0, True, "general astigmatic (twisted): the ellipse turns")):
        ax.plot([-0.5, 6.6], [y0, y0], color="0.7", lw=0.8, ls=":")
        for k, z in enumerate(zs):
            s = (z - 3)/3
            a, b = 0.42*np.sqrt(1 + (s + 0.6)**2)/1.3, 0.42*np.sqrt(1 + (s - 0.6)**2)/1.3
            phi = np.arctan(s)*0.9 if rot else 0.0
            x = a*np.cos(t)*0.45
            y = b*np.sin(t)
            xr = x*np.cos(phi) - y*np.sin(phi)*0.45
            yr = x*np.sin(phi)/0.45 + y*np.cos(phi)
            ax.fill(z + xr, y0 + yr*0.8, color=IMAGING, alpha=0.25, lw=0)
            ax.plot(z + xr, y0 + yr*0.8, color=IMAGING, lw=1.0)
        label(ax, -0.5, y0 + 0.75, text, fontsize=9, ha="left")
    arrow(ax, 5.2, -0.95, 6.6, -0.95, color="0.3", text="z", text_pos=(6.75, -0.95), fontsize=9)
    _finish(ax, (-0.8, 7.0), (-1.2, 2.5), title)


def tolerance_chain(ax, title=None):
    """Sketch of the budget chain from lens tolerances to wafer yield
    (notebook 824, lens tolerances and wafer yield).

    Tolerances of the lens (radius, thickness, index, decentre, tilt, wedge,
    irregularity, inhomogeneity) perturb the traced lens; its Zernikes and
    placement across the slit, multiplied with the Zernike sensitivities of
    each feature, give CD, best focus and overlay errors; the scanner's
    compensators remove what they can; the lenses that meet the
    specification count towards the yield.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    boxes = [(0.0, "lens tolerances\nradius, thickness,\nindex, decentre, tilt,\nwedge, irregularity"),
             (2.55, "perturbed lens,\nray traced across\nthe slit: Zernikes\nand placement"),
             (5.1, "× sensitivities\nof each feature:\nΔCD, Δ best focus,\noverlay"),
             (7.65, "compensators:\nfocus, levelling,\nwavelength,\nlens manipulators"),
             (10.2, "specification\nmet?\n→ yield")]
    for z, text in boxes:
        _flow_box(ax, z, 0, 2.1, 1.45, text, fontsize=8)
    for (z0, _), (z1, _) in zip(boxes[:-1], boxes[1:]):
        arrow(ax, z0 + 1.08, 0, z1 - 1.08, 0, color="0.3", lw=1.1)
    ax.plot([10.2, 10.2, 0.0, 0.0], [-0.73, -0.8, -0.8, -0.73], color=STRAY, lw=1.0)
    arrow(ax, 0.0, -0.78, 0.0, -0.74, color=STRAY, lw=1.0)
    label(ax, 5.1, -1.05, "the reverse question: which tolerances does a budget allow?", fontsize=8,
          color=STRAY)
    label(ax, 1.3, 1.0, "Monte Carlo: one lens per draw", fontsize=8, ha="left")
    _finish(ax, (-1.2, 11.4), (-1.35, 1.3), title)


def unrolled_solver(ax, steps=3, title=None):
    """Sketch of an unrolled deconvolution solver, half-quadratic splitting
    with a fixed number of steps (notebook 307, image restoration and PSF
    deconvolution).

    The blurred, noisy image y enters a chain of K identical steps. Each
    step solves the data problem with the PSF h and the coupling rho_k
    exactly (an FFT), then denoises with the threshold t_k. The 2K numbers
    (rho_k, t_k) are the trained weights.

    Parameters
    ----------
    ax : matplotlib Axes
    steps : int, optional
        Number of steps drawn.
    title : str, optional
    """

    _flow_box(ax, 0, 0, 1.2, 0.8, "blurred\nimage y", fontsize=8)
    z = 0.6
    for k in range(1, steps + 1):
        zd, zn = z + 1.25, z + 2.85
        _flow_box(ax, zd, 0, 1.5, 0.95, f"data step\nPSF h, ρ{k}\n(FFT)", color="#e8f1fa", fontsize=8)
        _flow_box(ax, zn, 0, 1.4, 0.95, f"denoise\nthreshold t{k}", color="#fdf0dc", fontsize=8)
        arrow(ax, z, 0, zd - 0.75, 0, color="0.3")
        arrow(ax, zd + 0.75, 0, zn - 0.7, 0, color="0.3")
        ax.annotate("", xy=(zd - 0.3, 0.48), xytext=(0.0, 0.42),
                    arrowprops=dict(arrowstyle="-|>", color="0.6", lw=0.7, connectionstyle="arc3,rad=-0.25",
                                    mutation_scale=7))
        label(ax, (zd + zn)/2, -0.75, f"step {k}", fontsize=8)
        z = zn + 0.7
    arrow(ax, z, 0, z + 0.6, 0, color="0.3")
    _flow_box(ax, z + 1.2, 0, 1.1, 0.8, "restored\nimage", fontsize=8)
    label(ax, (z + 1.2)/2, 1.3, "weights: (ρk, tk) for k = 1 … K, learned on training images", fontsize=8,
          color=STRAY)
    _finish(ax, (-0.8, z + 2.0), (-1.1, 1.55), title)


def stage_metrology(ax, title=None):
    """Sketch of the two ways a stage measures its position (notebook 508,
    displacement interferometry and encoders), not to scale.

    Left: a heterodyne linear interferometer. A two frequency laser sends
    f1 and f2 in orthogonal polarizations to a polarizing beam splitter;
    f2 goes to a fixed retroreflector, f1 to a retroreflector on the
    stage. Recombined behind a polarizer they beat at f1 - f2 plus the
    Doppler shift, and a phase meter compares that beat with the
    reference beat taken at the laser. The Abbe offset is the distance
    between the beam and the point of interest.

    Right: a grating encoder. The read head illuminates a scale grating of
    period p; the +1 and -1 diffraction orders pick up the phases
    +-2 pi x/p and interfere, one signal period for every p/2 of motion.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    w = 0.12
    # left: heterodyne interferometer
    laser(ax, 0.0, 0.0, length=1.4, height=0.5, text="f1, f2 laser", fontsize=8)
    ax.plot([0.0, 1.5], [0, 0], color="#8e5ba8", lw=1.4)
    beam_splitter(ax, 1.8, 0.0, 0.6, "/", cube=True, text="PBS", text_dy=-0.45, fontsize=8)
    # f1 to the moving retroreflector, f2 up to the fixed one
    for dy in (w, -w):
        ax.plot([2.1, 5.0], [dy, dy], color=STRAY, lw=1.2)
        ax.plot([1.8 + dy, 1.8 + dy], [0.3, 1.6], color=IMAGING, lw=1.2)
    label(ax, 3.5, 0.3, "f1, measurement", fontsize=8, color=STRAY)
    label(ax, 2.05, 1.0, "f2,\nreference", fontsize=8, color=IMAGING, ha="left")
    for z, y, ang in ((5.15, 0.0, 0.0), (1.8, 1.75, 90.0)):
        tri = np.array([[0.0, -0.35], [0.3, 0.0], [0.0, 0.35]])
        if ang:
            tri = tri[:, ::-1]
        ax.add_patch(mpatches.Polygon(tri + [z, y] - ([0.05, 0] if not ang else [0, 0.05]),
                                      closed=True, facecolor=GLASS, edgecolor=EDGE, zorder=3))
    label(ax, 1.8, 2.3, "fixed retroreflector (f2)", fontsize=8)
    ax.add_patch(mpatches.Rectangle((5.05, -0.9), 1.1, 1.8, facecolor="0.88", edgecolor="0.4",
                                    zorder=1))
    label(ax, 5.6, -1.15, "stage", fontsize=8)
    arrow(ax, 5.4, 1.15, 6.1, 1.15, color="0.3", style="<|-|>")
    label(ax, 5.75, 1.35, "x, v", fontsize=8)
    ax.plot([5.75], [-0.55], "x", color="0.2", ms=7)
    arrow(ax, 6.35, 0.0, 6.35, -0.55, color="0.4", style="<|-|>")
    label(ax, 6.45, -0.28, "Abbe\noffset", fontsize=7, ha="left")
    ax.plot([1.8, 1.8], [-0.3, -1.4], color="#8e5ba8", lw=1.4)
    _flow_box(ax, 1.8, -1.75, 1.7, 0.55, "polarizer, detector:\nbeat f1 - f2 + 2v/λ", fontsize=7)
    _flow_box(ax, 1.8, -2.7, 1.7, 0.55, "phase meter vs.\nreference beat f1 - f2", fontsize=7,
              color="#fdf0dc")
    arrow(ax, 1.8, -2.03, 1.8, -2.42, color="0.3")

    # right: grating encoder
    z0 = 9.5
    ax.add_patch(mpatches.Rectangle((z0 - 1.6, -1.6), 3.2, 0.25, facecolor="0.85", edgecolor="0.4"))
    for k in range(17):
        ax.plot([z0 - 1.55 + 0.19*k]*2, [-1.35, -1.25], color="0.3", lw=1.0)
    label(ax, z0, -1.85, "scale grating, period p", fontsize=8)
    arrow(ax, z0 - 0.35, -2.25, z0 + 0.35, -2.25, color="0.3", style="<|-|>")
    label(ax, z0 + 0.45, -2.25, "x", fontsize=8, ha="left")
    _flow_box(ax, z0, 1.3, 2.6, 0.7, "read head:\nsource, mirrors, detectors", fontsize=8)
    ax.plot([z0, z0], [0.95, -1.25], color=ILLUMINATION, lw=1.4)
    for s, col, txt in ((1, STRAY, "+1: +2πx/p"), (-1, IMAGING, "−1: −2πx/p")):
        ax.plot([z0, z0 + s*1.0], [-1.25, 0.95], color=col, lw=1.2)
        label(ax, z0 + s*1.25, -0.2, txt, fontsize=8, ha="left" if s > 0 else "right", color=col)
    label(ax, z0, 2.2, "interference of ±1: phase 4πx/p", fontsize=8)
    _finish(ax, (-1.6, 12.2), (-3.2, 2.6), title)


def dbo_target(ax, title=None):
    """Sketch of a diffraction-based overlay target (notebook 522,
    diffraction-based overlay), cross sections not to scale.

    Two pads, each a resist grating on top of a processed grating of the
    same period, with the films between them. The top grating is shifted
    by the overlay OV plus a programmed bias +d (left pad) or -d (right
    pad). Light at normal incidence is diffracted into the +1 and -1
    orders, whose intensities differ by the asymmetry A, proportional to
    the total shift.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    mpatches = _patches()
    period, n_lines = 1.2, 4
    for z0, sign, txt in ((0.0, 1, "pad 1: shift OV + d"), (6.6, -1, "pad 2: shift OV − d")):
        width = period*n_lines
        ax.add_patch(mpatches.Rectangle((z0, -1.6), width, 0.5, facecolor="0.55", edgecolor="none"))
        ax.add_patch(mpatches.Rectangle((z0, -1.1), width, 0.45, facecolor="#e8eef3", edgecolor="none"))
        ax.add_patch(mpatches.Rectangle((z0, -0.65), width, 0.65, facecolor=GLASS, edgecolor="none"))
        shift = 0.12 + sign*0.22
        for k in range(n_lines):
            zb = z0 + 0.3 + k*period
            ax.add_patch(mpatches.Polygon([(zb, -1.1), (zb + 0.6, -1.1), (zb + 0.55, -0.65),
                                           (zb + 0.05, -0.65)], closed=True, facecolor=METAL,
                                          edgecolor="none"))
            ax.add_patch(mpatches.Rectangle((zb + shift, 0.0), 0.6, 0.4, facecolor="#e9a597",
                                            edgecolor=STRAY, lw=0.8))
        zc = z0 + 0.3 + period + 0.3
        ax.plot([zc, zc], [-1.1, 0.55], color="0.2", lw=0.7, ls=":")
        ax.plot([zc + shift]*2, [0.0, 0.55], color=STRAY, lw=0.7, ls=":")
        arrow(ax, zc, 0.62, zc + shift, 0.62, color="0.2", lw=0.8)
        label(ax, z0 + width/2, -1.95, txt, fontsize=8)
        zm = z0 + width/2
        arrow(ax, zm, 2.6, zm, 0.5, color=ILLUMINATION, lw=1.6)
        big, small = (1.8, 1.0) if sign > 0 else (1.0, 1.8)
        arrow(ax, zm + 0.1, 0.5, zm + 1.7, 2.4, color=IMAGING, lw=big)
        arrow(ax, zm - 0.1, 0.5, zm - 1.7, 2.4, color=IMAGING, lw=small)
        label(ax, zm + 1.8, 2.55, "+1", fontsize=9, color=IMAGING)
        label(ax, zm - 1.8, 2.55, "−1", fontsize=9, color=IMAGING)
    label(ax, 5.7, 0.2, "resist grating", fontsize=8, ha="center")
    label(ax, 5.7, -0.33, "films", fontsize=8)
    label(ax, 5.7, -0.88, "processed grating", fontsize=8)
    label(ax, 5.7, -1.35, "substrate", fontsize=8)
    label(ax, 5.7, 2.0, "A = I(+1) − I(−1) ∝ shift", fontsize=9)
    _finish(ax, (-0.6, 12.0), (-2.2, 2.9), title)


def surface_scatter_geometry(ax, title=None):
    """Sketch of scatter from a rough surface (notebook 442, surface scatter
    and BSDF), not to scale.

    Left: a beam falls on a rough surface at theta_i and is reflected
    into the specular direction and a lobe of scattered light. Middle:
    one sinusoidal component of the roughness, of the spatial frequency
    f, acts as a grating and scatters into sin(theta_s) = sin(theta_i) +
    lambda f. Right: the BSDF against the distance abs(beta - beta_0) from
    the specular direction on log-log axes, flat near the specular
    direction and a power law of slope -g beyond the corner, the shape of
    the PSD of the roughness.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    rng = np.random.default_rng(3)
    # left: rough surface with specular beam and scatter lobe
    x = np.linspace(-2.2, 2.2, 300)
    h = np.convolve(rng.standard_normal(300), np.ones(9)/9, mode="same")*0.12
    ax.fill_between(x, h - 0.6, h, color="0.82", lw=0)
    ax.plot(x, h, color="0.3", lw=1.0)
    ti = np.radians(35)
    ax.annotate("", xy=(0, 0.05), xytext=(-2.0*np.sin(ti), 2.0*np.cos(ti)),
                arrowprops=dict(arrowstyle="-|>", color=ILLUMINATION, lw=2.2))
    ax.annotate("", xy=(2.0*np.sin(ti), 2.0*np.cos(ti)), xytext=(0, 0.05),
                arrowprops=dict(arrowstyle="-|>", color=ILLUMINATION, lw=2.2))
    for a in np.radians([-60, -30, -5, 15, 25, 45, 50, 65, 78]):
        L = 0.6 + 1.0*np.exp(-((a - ti)/np.radians(18))**2)
        ax.annotate("", xy=(L*np.sin(a), L*np.cos(a) + 0.05), xytext=(0, 0.05),
                    arrowprops=dict(arrowstyle="-|>", color=IMAGING, lw=0.8))
    ax.plot([0, 0], [0.05, 2.0], color="0.5", lw=0.7, ls=":")
    label(ax, -1.25, 1.95, "θi", fontsize=9)
    label(ax, 1.55, 2.0, "specular", fontsize=8)
    label(ax, -1.6, 0.55, "scatter", fontsize=8, color=IMAGING)
    label(ax, 0.0, -0.85, "rough surface: rms σ, PSD(f)", fontsize=8)

    # middle: one grating component
    z0 = 5.6
    xg = np.linspace(z0 - 1.8, z0 + 1.8, 300)
    ax.fill_between(xg, -0.6, 0.1*np.sin(2*np.pi*(xg - z0)/0.6),
                    color=GLASS, lw=0)
    ax.plot(xg, 0.1*np.sin(2*np.pi*(xg - z0)/0.6), color=EDGE, lw=1.0)
    arrow(ax, z0 - 0.3, -0.25, z0 + 0.3, -0.25, color="0.3", style="<|-|>")
    label(ax, z0, -0.42, "1/f", fontsize=8)
    ax.annotate("", xy=(z0, 0.15), xytext=(z0 - 1.6*np.sin(ti), 1.6*np.cos(ti)),
                arrowprops=dict(arrowstyle="-|>", color=ILLUMINATION, lw=1.8))
    ax.annotate("", xy=(z0 + 1.6*np.sin(ti), 1.6*np.cos(ti)), xytext=(z0, 0.15),
                arrowprops=dict(arrowstyle="-|>", color=ILLUMINATION, lw=1.8))
    ts = np.radians(62)
    ax.annotate("", xy=(z0 + 1.5*np.sin(ts), 1.5*np.cos(ts)), xytext=(z0, 0.15),
                arrowprops=dict(arrowstyle="-|>", color=IMAGING, lw=1.4))
    label(ax, z0 + 1.65, 0.5, "θs", fontsize=9, color=IMAGING)
    label(ax, z0, 2.05, "sin θs = sin θi + λ f", fontsize=9)
    label(ax, z0, -0.85, "one Fourier component: a grating", fontsize=8)

    # right: BSDF shape on log-log axes
    z1, w = 9.2, 3.0
    ax.plot([z1, z1 + w], [-0.4, -0.4], color="0.3", lw=1.0)
    ax.plot([z1, z1], [-0.4, 2.0], color="0.3", lw=1.0)
    u = np.linspace(0, 1, 100)
    rho = 10**(-4 + 4*u)
    y = np.log10(1/(1e-3 + rho**2.5))
    y = (y - y.min())/(y.max() - y.min())*2.0 - 0.3
    ax.plot(z1 + u*w, y, color=STRAY, lw=1.6)
    label(ax, z1 + w/2, -0.62, "log |β − β0|", fontsize=8)
    label(ax, z1 - 0.25, 0.8, "log BSDF", fontsize=8, rotation=90)
    label(ax, z1 + 0.55, 1.88, "flat top", fontsize=8, color=STRAY)
    label(ax, z1 + 2.75, 1.0, "slope −g", fontsize=8, color=STRAY, ha="left")
    label(ax, z1 + w/2, -0.85, "BSDF ∝ PSD(|β − β0|/λ)", fontsize=8)
    _finish(ax, (-2.4, 13.0), (-1.05, 2.3), title)


def light_sheet_layout(ax, title=None):
    """Sketch of light-sheet and two-photon excitation (notebook 313,
    light-sheet and two-photon microscopy), not to scale.

    Left: a cylindrical lens or illumination objective forms a thin sheet
    of light in the sample, thinnest at its waist and wider at the ends of
    the field of view; the detection objective at right angles images the
    illuminated plane onto a camera. Right: a focused beam in a
    fluorescent sample excites the whole double cone with one-photon
    absorption, but only the focus with two-photon absorption.

    Parameters
    ----------
    ax : matplotlib Axes
    title : str, optional
    """

    from ._primitives import EMISSION, EXCITATION, lens
    mpatches = _patches()
    # left: light sheet
    ax.add_patch(mpatches.Rectangle((0.6, -1.6), 4.6, 2.6, facecolor="#f2f6f2", edgecolor="0.6"))
    label(ax, 4.6, -1.45, "sample", fontsize=8)
    lens(ax, 0.0, 0.7)
    label(ax, 0.0, -0.95, "illumination\nlens", fontsize=8, va="top")
    xs = np.linspace(0.6, 5.2, 100)
    w = 0.08*np.sqrt(1 + ((xs - 2.9)/1.0)**2)
    ax.fill_between(xs, -w, w, color=EXCITATION, alpha=0.45, lw=0)
    ax.fill_between([-1.2, 0.0], [-0.55, -0.55], [0.55, 0.55], color=EXCITATION, alpha=0.2, lw=0)
    ax.fill_between([0.0, 0.6], [-0.55, -0.24], [0.55, 0.24], color=EXCITATION, alpha=0.2, lw=0)
    arrow(ax, 1.9, -0.55, 3.9, -0.55, color="0.3", style="<|-|>")
    label(ax, 2.9, -0.75, "field of view ~ 2 z_R", fontsize=8)
    arrow(ax, 2.9, 0.45, 2.9, 0.1, color="0.3")
    arrow(ax, 2.9, -0.4, 2.9, -0.1, color="0.3")
    label(ax, 3.05, 0.55, "thickness", fontsize=8, ha="left")
    # detection objective and camera above
    ax.add_patch(mpatches.Polygon([(2.3, 1.25), (3.5, 1.25), (3.2, 2.1), (2.6, 2.1)], closed=True,
                                  facecolor="0.75", edgecolor="0.4"))
    label(ax, 3.65, 1.65, "detection\nobjective", fontsize=8, ha="left")
    ax.fill_between([2.6, 3.2], [0.1, 0.1], [1.25, 1.25], color=EMISSION, alpha=0.15, lw=0)
    ax.add_patch(mpatches.Rectangle((2.45, 2.6), 0.9, 0.25, facecolor="0.3"))
    ax.plot([2.9, 2.9], [2.1, 2.6], color=EMISSION, lw=1.2)
    label(ax, 3.55, 2.72, "camera", fontsize=8, ha="left")

    # right: one-photon vs two-photon
    for z0, two, txt in ((7.2, False, "one-photon:\nthe whole cone fluoresces"),
                         (10.2, True, "two-photon:\nonly the focus")):
        ax.add_patch(mpatches.Rectangle((z0 - 1.2, -1.6), 2.4, 3.0, facecolor="#f2f6f2",
                                        edgecolor="0.6"))
        ax.add_patch(mpatches.Polygon([(z0 - 0.8, 1.4), (z0 + 0.8, 1.4), (z0, 0.0)], closed=True,
                                      facecolor=EMISSION if not two else "#f6d5d5", alpha=0.5,
                                      edgecolor="none"))
        ax.add_patch(mpatches.Polygon([(z0 - 0.8, -1.4), (z0 + 0.8, -1.4), (z0, 0.0)], closed=True,
                                      facecolor=EMISSION if not two else "#f6d5d5", alpha=0.5,
                                      edgecolor="none"))
        if two:
            ax.add_patch(mpatches.Ellipse((z0, 0.0), 0.18, 0.45, facecolor=EMISSION, edgecolor="none"))
        label(ax, z0, -1.95, txt, fontsize=8, va="top")
        label(ax, z0, 1.65, "488 nm" if not two else "920 nm", fontsize=8,
              color=EXCITATION if not two else STRAY)
    _finish(ax, (-1.4, 11.6), (-2.6, 3.0), title)


def ice_crystal_paths(ax, n=1.31, title=None):
    """Sketch of the two prisms of a hexagonal ice crystal (notebook 907, ice
    crystal halos).

    Left: a hexagonal plate seen along its c-axis; a ray enters a side face
    and leaves through the next but one, which form a 60 degree prism,
    deviated by at least 22 degrees. Right: a plate seen from the side; a
    ray enters the upper basal face and leaves through a side face, a 90
    degree prism (46 degree halo, circumzenithal arc). The rays are drawn
    at minimum deviation.

    Parameters
    ----------
    ax : matplotlib Axes
    n : number, optional
        Index of ice.
    title : str, optional
    """

    mpatches = _patches()

    def prism_path(apex):
        # symmetric passage: internal ray at apex/2 to each face normal
        r = np.radians(apex)/2
        i = np.arcsin(n*np.sin(r))
        return i, r

    # left: hexagon, faces with normals at 150 deg (entry) and 30 deg (exit): a 60 deg prism
    c0 = np.array([0.0, 0.0])
    ang = np.radians(np.arange(6)*60)
    hexagon = np.stack([np.cos(ang), np.sin(ang)], -1)
    ax.add_patch(mpatches.Polygon(c0 + hexagon, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=1.2))
    i, r = prism_path(60.0)
    n_in, n_out = np.radians(150.0), np.radians(30.0)
    a = np.sqrt(3)/2
    y0 = 0.45
    # entry point on the face with normal 150 deg, at height y0
    t_in = np.array([np.cos(n_in + np.pi/2), np.sin(n_in + np.pi/2)])
    mid_in = a*np.array([np.cos(n_in), np.sin(n_in)])
    p_in = mid_in + t_in*(y0 - mid_in[1])/t_in[1]
    mid_out = a*np.array([np.cos(n_out), np.sin(n_out)])
    t_out = np.array([np.cos(n_out + np.pi/2), np.sin(n_out + np.pi/2)])
    p_out = mid_out + t_out*(p_in[1] - mid_out[1])/t_out[1]
    # outside directions: bent away from the normals, towards the base of the prism
    dev = i - r
    d_before = np.array([np.cos(dev), np.sin(dev)])
    d_after = np.array([np.cos(dev), np.sin(-dev)])
    ax.plot(*np.stack([p_in - 1.4*d_before, p_in]).T, color=ILLUMINATION, lw=1.8)
    ax.plot(*np.stack([p_in, p_out]).T, color=ILLUMINATION, lw=1.4)
    ax.plot(*np.stack([p_out, p_out + 1.4*d_after]).T, color=ILLUMINATION, lw=1.8)
    ax.plot(*np.stack([p_out, p_out + 1.3*d_before]).T, color="0.5", lw=0.8, ls=":")
    label(ax, p_out[0] + 1.5, p_out[1] + 0.02, "22°", fontsize=9)
    label(ax, 0.0, -1.35, "plate or column along its axis:\nside faces 1 and 3 form a 60° prism",
          fontsize=8)

    # right: side view of a plate, top face and a side face: a 90 deg prism
    z0, w, hgt = 4.6, 2.0, 0.5
    ax.add_patch(mpatches.Rectangle((z0 - w/2, -hgt/2), w, hgt, facecolor=GLASS, edgecolor=EDGE,
                                    lw=1.2))
    i9, r9 = prism_path(90.0)
    # entry on the top face, normal +y; exit on the right face, normal +x; symmetric about 45 deg
    p1 = np.array([z0 + w/2 - 0.35, hgt/2])
    d_in_inside = np.array([np.cos(-np.pi/4), np.sin(-np.pi/4)])
    p2 = p1 + d_in_inside*(z0 + w/2 - p1[0])/d_in_inside[0]
    dev9 = i9 - r9
    d_pre = np.array([np.cos(-np.pi/4 + dev9), np.sin(-np.pi/4 + dev9)])
    d_post = np.array([np.cos(-np.pi/4 - dev9), np.sin(-np.pi/4 - dev9)])
    ax.plot(*np.stack([p1 - 1.3*d_pre, p1]).T, color=IMAGING, lw=1.8)
    ax.plot(*np.stack([p1, p2]).T, color=IMAGING, lw=1.4)
    ax.plot(*np.stack([p2, p2 + 1.2*d_post]).T, color=IMAGING, lw=1.8)
    ax.plot(*np.stack([p2, p2 + 1.1*d_pre]).T, color="0.5", lw=0.8, ls=":")
    label(ax, p2[0] + 1.0, p2[1] - 0.35, "46°", fontsize=9)
    label(ax, z0 - 0.3, -1.35, "plate from the side: basal face\nand side face form a 90° prism",
          fontsize=8)
    _finish(ax, (-2.0, 7.2), (-1.8, 1.8), title)
