"""Process variability bands and hotspot checks of (OPC corrected) layouts.

OPC (`opc.model_opc()`) puts the printed edges on the target at one focus,
one dose and the nominal mask. In production the corrected mask has to
print over a process window: focus and dose vary from field to field and
wafer to wafer, and the mask CD has its own error. This module images a
mask over a grid of such conditions and looks at the spread of the printed
shapes.

PV bands
--------
`pv_band()` images the mask for every combination of focus, relative dose
and mask bias (the change of the mask CD, half of it on every edge) and
thresholds the images. The *PV band* is the area that prints under some
conditions but not under all of them: between the innermost and the
outermost printed contour. Its width along the normals of the target edges
(the spread of the edge placement errors at the OPC sites) shows where the
layout is sensitive; line ends and corners usually are.

Hotspots
--------
`find_hotspots()` checks every condition for places where the printed
pattern comes too close to failing:

- *pinch*: a printed feature narrower than min_width somewhere (0 where
  it breaks apart, an "open"),
- *bridge*: two printed features closer than min_space (0 where they
  merge, a "short"),
- *missing*: a target feature that does not print at all,
- *extra*: a printed feature without a target feature (e.g. an assist
  feature that prints).

The checks work on the printed pattern sampled on a fine raster of one
period (periodic boundaries), with Euclidean distance transforms: the width
of a neck is the largest disk that passes through it (bisection on the
erosion of the feature), the space between two features the shortest
distance between them. Widths and spaces are therefore accurate to about
the raster spacing. Features are told apart by their connected components;
the target defines which printed features belong together.

Only thin masks imaged with Abbe or Hopkins (like `opc.model_opc()`) and the
threshold resist model are supported, and only Manhattan polygon layouts
can be biased.

Units: lengths and wavelengths in nm (any other unit works if it is used
throughout).

References
----------
J. A. Torres, C. N. Berglund, "Integrated circuit DFM framework for deep
sub-wavelength processes", Proc. SPIE 5756, 39-50 (2005).

J. Kim, M. Fan, "Hotspot detection on post-OPC layout using full chip
simulation based verification tool: a case study with aerial image
simulation", Proc. SPIE 5256, 919-925 (2003).

A. K.-K. Wong, "Resolution Enhancement Techniques in Optical Lithography",
SPIE Press (2001).
"""

from collections import namedtuple
from itertools import combinations, product

import numpy as np
from scipy import ndimage

from .mask import MaskLayout, offset_polygon
from . import hopkins
from .opc import FragmentedLayout, edge_placement_errors, image_grid, sample_image, model_opc
from ..utils import keyword_options


# process conditions and images:

def bias_layout(layout, bias):
    """Polygon layout with every edge moved out by bias/2.

    Parameters
    ----------
    layout : MaskLayout
        Made with MaskLayout.from_polygons() (Manhattan polygons).
    bias : number
        Change of the mask CD (wafer scale), positive: larger features.

    Returns
    -------
    MaskLayout
        Overlapping polygons are merged; a negative bias must not make
        any edge vanish.
    """

    if layout.polygons is None:
        raise ValueError("the layout must be made with MaskLayout.from_polygons()")
    if bias == 0:
        return layout

    return MaskLayout.from_polygons(layout.pitch_x, layout.pitch_y,
                                    [offset_polygon(P, bias/2) for P in layout.polygons],
                                    layout.tone, layout.name)


def process_conditions(foci=(0.0,), doses=(1.0,), biases=(0.0,)):
    """All combinations of focus, relative dose and mask bias.

    Returns
    -------
    array (n_biases*n_foci*n_doses, 3)
        Rows (focus, dose, bias), the bias varying slowest and the dose
        fastest (the order of `pv_band()`).
    """

    return np.array([(f, d, b) for b, f, d in product(biases, foci, doses)], dtype=float)


def process_images(sim, mask, foci=(0.0,), biases=(0.0,), spacing=2.0, imager="hopkins",
                   target=None):
    """Images of a mask over focus and mask bias on a grid of one period.

    Parameters
    ----------
    sim : LithoSimulation
        Stack, illumination, projector and wafer stack.
    mask : MaskLayout
        Polygon layout (e.g. `OPCResult.layout`).
    foci, biases : sequences of numbers, optional
        Foci and mask biases (change of the mask CD, see bias_layout()).
    spacing : number, optional
        Largest grid spacing.
    imager : "hopkins" or "abbe", optional
        Hopkins: the TCC for all foci is computed once (of `target`, or of
        the mask; only the pitches matter) and images every biased mask.
    target : MaskLayout, optional
        Layout for the TCC (default: mask).

    Returns
    -------
    x, y : arrays
        The grid (`opc.image_grid()`).
    images : array (n_biases, n_foci, len(y), len(x))
        Intensities relative to the open frame (times the dose gives what
        the threshold is compared with).
    """

    if imager not in ("abbe", "hopkins"):
        raise ValueError("imager must be 'abbe' or 'hopkins'")
    foci = np.atleast_1d(np.asarray(foci, dtype=float))
    x, y = image_grid(mask, spacing)
    if imager == "hopkins":
        tcc = hopkins.TCC(sim.with_(layout=mask if target is None else target), foci=foci)
    images = []
    for b in np.atleast_1d(biases):
        L = bias_layout(mask, b)
        if imager == "hopkins":
            images.append(tcc.image(x, y, layout=L))
        else:
            images.append(sim.with_(layout=L)._images(x, y, foci, 0.0)[0])

    return x, y, np.array(images)


# PV bands:

PVBand = namedtuple("PVBand", "conditions x y printed inner outer band area epe width target fragments")
PVBand.__doc__ = """Result of pv_band().

conditions : array (n, 3) of (focus, dose, bias) (process_conditions());
x, y : the fine raster; printed : bool array (n, len(y), len(x)), the
printed features (dark resist for a clear field, the holes for a dark
field) of every condition; inner, outer : printed under all and under any
condition; band : outer & ~inner; area : area of the band per period;
epe : array (n, n_fragments), edge placement errors at the OPC sites of
the target; width : the PV band width at the sites (max - min of the EPE
over the conditions); target, fragments : the target layout and its
FragmentedLayout (None without target).
"""


def raster(layout, spacing=1.0):
    """Fine raster of one period, like `opc.image_grid()`."""

    return image_grid(layout, spacing)


def rasterize(layout, x, y):
    """The features of a layout on a grid of one period (closed
    rectangles, so that rectangles that touch stay connected)."""

    X, Y = np.meshgrid(x, y)
    out = np.zeros(X.shape, dtype=bool)
    for x0, y0, a, b in layout.features:
        dx = (X - x0 + layout.pitch_x/2) % layout.pitch_x - layout.pitch_x/2
        dy = (Y - y0 + layout.pitch_y/2) % layout.pitch_y - layout.pitch_y/2
        out |= (np.abs(dx) <= a/2 + 1e-9) & (np.abs(dy) <= b/2 + 1e-9)

    return out


def printed_features(I, threshold, bright=False):
    """The printed features of an image (times the dose): below the
    threshold for dark features (clear field), above for bright ones."""

    return I > threshold if bright else I < threshold


@keyword_options
def pv_band(sim, mask, target=None, threshold=0.3, dose=1.0, *, foci=(0.0,), doses=(1.0,),
            biases=(0.0,), spacing=2.0, raster_spacing=1.0, imager="hopkins", max_length=40.0,
            corner_length=15.0, corner_site=0.75, search=30.0):
    """PV band of a mask over focus, dose and mask bias.

    Parameters
    ----------
    sim : LithoSimulation
    mask : MaskLayout
        Polygon layout, e.g. the OPC corrected mask (`OPCResult.layout`).
    target : MaskLayout, optional
        The design; its fragment sites (FragmentedLayout with max_length,
        corner_length, corner_site as in model_opc()) give the EPEs and the
        band widths. Default: no EPEs.
    threshold : number, optional
    dose : number, optional
        Nominal dose; `doses` are relative to it.
    foci, doses, biases : sequences of numbers, optional
        Process conditions (biases: change of the mask CD).
    spacing : number, optional
        Grid spacing of the images.
    raster_spacing : number, optional
        Spacing of the raster on which the printed features are sampled
        (periodic cubic interpolation of the images).
    imager : "hopkins" or "abbe", optional
    max_length, corner_length, corner_site, search : numbers, optional
        Fragments of the target and search range of the EPEs (see
        opc.model_opc()).

    Returns
    -------
    PVBand
    """

    conditions = process_conditions(foci, doses, biases)
    x, y, images = process_images(sim, mask, foci, biases, spacing, imager, target)
    xr, yr = raster(mask, raster_spacing)
    pts = np.stack(np.meshgrid(xr, yr), axis=-1)
    bright = mask.feature_is_bright
    frags = None if target is None else FragmentedLayout(target, max_length, corner_length, corner_site)
    step = min(0.25, spacing/4)
    printed, epe = [], []
    for images_b in images:
        for I in images_b:
            I_fine = sample_image(I, x, y, pts)
            for d in doses:
                printed.append(printed_features(dose*d*I_fine, threshold, bright))
                if frags is not None:
                    epe.append(edge_placement_errors(dose*d*I, x, y, frags.sites, frags.normal,
                                                     threshold, bright, search, step))
    printed = np.array(printed)
    inner, outer = printed.all(axis=0), printed.any(axis=0)
    band = outer & ~inner
    area = band.sum()*(xr[1] - xr[0])*(yr[1] - yr[0])
    if frags is None:
        epe = width = None
    else:
        epe = np.array(epe)
        width = epe.max(axis=0) - epe.min(axis=0)

    return PVBand(conditions, xr, yr, printed, inner, outer, band, area, epe, width, target, frags)


# periodic morphology:

def _pad(a, n):
    return np.pad(a, ((n[0], n[0]), (n[1], n[1])), mode="wrap")


def _crop(a, n):
    return a[n[0]:a.shape[0] - n[0], n[1]:a.shape[1] - n[1]]


def periodic_distance(mask, h, reach):
    """Distance of every pixel to the nearest pixel outside `mask`
    (Euclidean distance transform, periodic); 0 outside. Distances beyond
    `reach` may be too large (where no outside pixel is within reach) and
    are only meaningful as "at least reach"."""

    n = tuple(N if not np.isfinite(reach) else min(int(np.ceil(reach/hk)) + 1, N)
              for hk, N in zip(h, mask.shape))

    return _crop(ndimage.distance_transform_edt(_pad(mask, n), sampling=h), n)


def periodic_label(mask):
    """Connected components (4-connected) of a periodic binary image.

    Returns
    -------
    labels : int array
        0 outside the mask, 1..n for the components.
    n : int
    """

    labels, n = ndimage.label(mask)
    if n == 0:
        return labels, 0
    parent = np.arange(n + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in ((labels[0, :], labels[-1, :]), (labels[:, 0], labels[:, -1])):
        for i, j in zip(a, b):
            if i and j:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(n + 1)])
    _, new = np.unique(roots, return_inverse=True)  # 0 stays 0 (the smallest root)

    return new[labels], int(new.max())


def _gap(region, d_a, d_b):
    """Pixel of region with the smallest d_a + d_b, and that sum."""

    s = np.where(region, d_a + d_b, np.inf)
    k = np.unravel_index(np.argmin(s), s.shape)

    return k, s[k]


def _neck(component, dist, h, r):
    """Narrowest neck of a printed component: (pixel, width) or None.

    Erosion by r splits the component (or removes it) if a neck is
    narrower than 2*r; the width of the neck is twice the largest t for
    which {dist > t} still connects the pieces (bisection)."""

    pieces, n = periodic_label(component & (dist > r))
    if n == 0:
        k = np.unravel_index(np.argmax(np.where(component, dist, -1.0)), dist.shape)
        return k, 2*dist[k]
    if n == 1:
        return None
    lo, hi = 0.0, r  # {dist > lo} connects two pieces, {dist > hi} does not
    for _ in range(int(np.ceil(np.log2(r/(0.1*min(h))))) + 1):
        t = (lo + hi)/2
        lab, _ = periodic_label(component & (dist > t))
        ids = [np.unique(lab[pieces == p]) for p in range(1, n + 1)]
        if len(set(int(i[0]) for i in ids)) < n:
            lo = t
        else:
            hi = t
    # the neck: on the connecting set, the pixel of least clearance among
    # those on the shortest way between two pieces it joins
    lab, _ = periodic_label(component & (dist > lo))
    for p, q in combinations(range(1, n + 1), 2):
        if lab[pieces == p][0] == lab[pieces == q][0]:
            break
    d_p = periodic_distance(pieces != p, h, np.inf)
    d_q = periodic_distance(pieces != q, h, np.inf)
    connect = lab == lab[pieces == p][0]
    s = np.where(connect, d_p + d_q, np.inf)
    on_path = connect & (s <= s.min() + 2*max(h))
    k = np.unravel_index(np.argmin(np.where(on_path, dist, np.inf)), dist.shape)

    return k, 2*(lo + hi)/2


Hotspot = namedtuple("Hotspot", "kind x y size condition")
Hotspot.__doc__ = """A hotspot found by find_hotspots().

kind : "pinch", "bridge", "missing" or "extra"; x, y : position; size :
width of the neck (pinch) or space between the features (bridge), 0 for
an open or a short, nan for missing and extra features; condition :
index into the conditions (row of PVBand.conditions).
"""

HotspotReport = namedtuple("HotspotReport", "hotspots passed min_width min_space conditions")
HotspotReport.__doc__ = """Result of find_hotspots().

hotspots : list of Hotspot; passed : bool array (n_conditions,), no
hotspot at the condition; min_width, min_space : arrays (n_conditions,),
the narrowest neck below the width limit and the smallest space below
the space limit at every condition (nan where none is below the limit);
conditions : array (n_conditions, 3) of (focus, dose, bias).
"""


def find_hotspots(band, min_width, min_space, target=None):
    """Pinching, bridging, missing and extra features over the process
    conditions of a PV band.

    Parameters
    ----------
    band : PVBand
        From pv_band().
    min_width : number
        Printed features narrower than this somewhere are pinching.
    min_space : number
        Printed features closer than this are bridging.
    target : MaskLayout, optional
        The design, rasterized to tell which printed pieces belong to which
        target feature (default: band.target; without a target the printed
        pattern at the first condition is the reference).

    Returns
    -------
    HotspotReport
    """

    x, y = band.x, band.y
    h = (y[1] - y[0], x[1] - x[0])
    target = band.target if target is None else target
    if target is not None:
        ref = rasterize(target, x, y)
    else:
        ref = band.printed[0]
    ref_lab, n_ref = periodic_label(ref)
    reach = max(min_width, min_space) + 2*max(h)
    ref_dist = [periodic_distance(ref_lab != k, h, np.inf) for k in range(1, n_ref + 1)] if n_ref > 1 else []

    hotspots = []
    n_cond = len(band.printed)
    passed = np.ones(n_cond, dtype=bool)
    w_min, s_min = np.full(n_cond, np.nan), np.full(n_cond, np.nan)

    def add(kind, k, size, c):
        hotspots.append(Hotspot(kind, x[k[1]], y[k[0]], size, c))
        passed[c] = False
        if kind == "pinch":
            w_min[c] = np.nanmin([w_min[c], size])
        elif kind == "bridge":
            s_min[c] = np.nanmin([s_min[c], size])

    for c, P in enumerate(band.printed):
        lab, n = periodic_label(P)
        # which printed components cover which target features
        overlap = np.zeros((n + 1, n_ref + 1), dtype=int)
        np.add.at(overlap, (lab.ravel(), ref_lab.ravel()), 1)
        cover = overlap[1:, 1:] > 0
        for j in range(n_ref):  # missing target features and opens
            comps = np.nonzero(cover[:, j])[0]
            if len(comps) == 0:
                k = np.unravel_index(np.argmax(np.where(ref_lab == j + 1, 1, 0)), ref.shape)
                hotspots.append(Hotspot("missing", x[k[1]], y[k[0]], np.nan, c))
                passed[c] = False
            for a, b in zip(comps[:-1], comps[1:]):
                k, _ = _gap((ref_lab == j + 1) & ~P, periodic_distance(lab != a + 1, h, np.inf),
                            periodic_distance(lab != b + 1, h, np.inf))
                add("pinch", k, 0.0, c)
        for i in range(n):
            targets = np.nonzero(cover[i])[0]
            if len(targets) == 0:
                k = np.unravel_index(np.argmax(lab == i + 1), lab.shape)
                hotspots.append(Hotspot("extra", x[k[1]], y[k[0]], np.nan, c))
                passed[c] = False
            for a, b in zip(targets[:-1], targets[1:]):  # shorts
                k, _ = _gap((lab == i + 1) & ~ref, ref_dist[a], ref_dist[b])
                add("bridge", k, 0.0, c)
        # necks: the distance to the space, measured from the pixel centers
        # to the nearest space pixel center, less half a pixel
        dist = periodic_distance(P, h, reach) - 0.5*min(h)
        for i in range(n):
            neck = _neck(lab == i + 1, dist, h, min_width/2)
            if neck is not None:
                add("pinch", neck[0], max(neck[1], 0.0), c)
        # spaces: shortest distance between two printed features
        if n > 1:
            d = [periodic_distance(lab != i + 1, h, reach) for i in range(n)]
            for a, b in combinations(range(n), 2):
                if np.any(cover[a] & cover[b]):  # pieces of one target feature: an open
                    continue
                k, s = _gap(~P, d[a], d[b])
                s -= min(h)  # pixel centers to pixel centers, less half a pixel on each side
                if s < min_space:
                    add("bridge", k, max(s, 0.0), c)

    return HotspotReport(hotspots, passed, w_min, s_min, band.conditions)


def worst_hotspots(report, radius=20.0):
    """The hotspots of a report, merged over the conditions.

    Hotspots of the same kind within `radius` of each other (any
    condition) are one location; for each location the one with the
    smallest size is kept (the condition where it is worst).

    Returns
    -------
    list of (Hotspot, n_conditions)
        Sorted by kind and size; n_conditions: the number of conditions
        at which the location is a hotspot.
    """

    groups = []
    for hs in sorted(report.hotspots, key=lambda h: (h.kind, np.nan_to_num(h.size, nan=np.inf))):
        for g in groups:
            if g[0].kind == hs.kind and np.hypot(g[0].x - hs.x, g[0].y - hs.y) <= radius:
                g[1].add(hs.condition)
                break
        else:
            groups.append((hs, {hs.condition}))

    return [(g[0], len(g[1])) for g in groups]


def process_window_map(report, foci, doses, biases=(0.0,)):
    """Pass/fail of every condition as an array (n_biases, n_foci,
    n_doses), in the order of process_conditions()."""

    return np.asarray(report.passed).reshape(len(np.atleast_1d(biases)), len(np.atleast_1d(foci)),
                                             len(np.atleast_1d(doses)))


# closing the loop: retargeting

def _segment_distance(p, a, b):
    """Distances of the point p from the segments a[i]-b[i] (periodic
    images of p are not considered)."""

    d = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, d)/np.einsum("ij,ij->i", d, d), 0.0, 1.0)

    return np.linalg.norm(a + t[:, None]*d - p, axis=1)


def retarget(fragments, report, step=2.0, radius=40.0, offsets=None, pitch=None):
    """Move the target edges near hotspots (local retargeting).

    The fragments of the target within `radius` of a hotspot location
    (worst_hotspots()) move by `step` along their outward normals: out at a
    pinch (a wider target there), in at a bridge (a wider space).

    Parameters
    ----------
    fragments : FragmentedLayout
        Fragments of the design.
    report : HotspotReport
    step, radius : numbers, optional
    offsets : array, optional
        Current retarget offsets of the fragments (default: zeros).
    pitch : (pitch_x, pitch_y), optional
        Periods, to find fragments near the periodic images of a hotspot
        (default: those of the target).

    Returns
    -------
    offsets : array (n_fragments,)
        New retarget offsets; `fragments.layout(offsets)` is the new
        target.
    """

    offsets = np.zeros(len(fragments)) if offsets is None else np.array(offsets, dtype=float)
    T = fragments.target
    px, py = (T.pitch_x, T.pitch_y) if pitch is None else pitch
    sign = {"pinch": 1.0, "bridge": -1.0}
    move = np.zeros(len(fragments))
    for hs, _ in worst_hotspots(report, radius/2):
        if hs.kind not in sign:
            continue
        d = np.min([_segment_distance(np.array([hs.x + i*px, hs.y + j*py]), fragments.start,
                                      fragments.end) for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0)
        move[d <= radius] += sign[hs.kind]

    return offsets + step*np.sign(move)  # a fragment near a pinch and a bridge stays


PVOPCResult = namedtuple("PVOPCResult", "opc band report retarget target history")
PVOPCResult.__doc__ = """Result of pv_opc().

opc : OPCResult of the last round; band : its PVBand (EPEs against the
design); report : its HotspotReport; retarget : offsets of the design
fragments; target : the retargeted layout given to OPC; history : list of
(number of hotspot conditions, number of hotspot locations) per round.
"""


@keyword_options
def pv_opc(sim, layout=None, threshold=0.3, dose=1.0, foci=(0.0,), *, doses=(1.0,), biases=(0.0,),
           min_width=None, min_space=None, step=2.0, radius=40.0, max_rounds=5, spacing=2.0,
           raster_spacing=1.0, max_length=40.0, corner_length=15.0, corner_site=0.75, **opc_kwargs):
    """OPC, PV band check and local retargeting in a loop.

    Every round runs model_opc() on the design at nominal focus and dose,
    aiming at the retargeted edges (target_offsets), computes the PV band of the corrected mask
    (pv_band(), EPEs against the original design) and its hotspots
    (find_hotspots()). If there are hotspots, the design edges near them
    are moved by `step` (retarget()) and the next round starts.

    Parameters
    ----------
    sim : LithoSimulation
    layout : MaskLayout, optional
        Design (default: sim.layout).
    threshold, dose : numbers, optional
    foci, doses, biases : sequences, optional
        Process window, see pv_band().
    min_width, min_space : numbers
        Hotspot limits, see find_hotspots().
    step, radius : numbers, optional
        Retargeting, see retarget().
    max_rounds : int, optional
    spacing, raster_spacing : numbers, optional
    max_length, corner_length, corner_site : numbers, optional
        Fragmentation of the design (also for OPC).
    **opc_kwargs
        Further arguments of model_opc().

    Returns
    -------
    PVOPCResult
    """

    if min_width is None or min_space is None:
        raise ValueError("min_width and min_space are needed")
    design = sim.layout if layout is None else layout
    frags = FragmentedLayout(design, max_length, corner_length, corner_site)
    offsets = np.zeros(len(frags))
    history = []
    for k in range(max_rounds + 1):
        r = model_opc(sim, design, threshold, dose, spacing=spacing, max_length=max_length,
                      corner_length=corner_length, corner_site=corner_site, target_offsets=offsets,
                      **opc_kwargs)
        band = pv_band(sim, r.layout, design, threshold, dose, foci=foci, doses=doses, biases=biases, spacing=spacing,
                       raster_spacing=raster_spacing, max_length=max_length, corner_length=corner_length,
                       corner_site=corner_site)
        report = find_hotspots(band, min_width, min_space)
        history.append((int(np.sum(~report.passed)), len(worst_hotspots(report, radius/2))))
        if report.passed.all() or k == max_rounds:
            break
        offsets = retarget(frags, report, step, radius, offsets)

    return PVOPCResult(r, band, report, offsets, frags.layout(offsets), history)
