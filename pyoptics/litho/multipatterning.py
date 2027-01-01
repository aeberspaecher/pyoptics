"""Multiple exposure and multiple patterning of lines and spaces.

A single exposure cannot print a half pitch below k1 = 0.25 (pitch
lambda/(2 NA)): the lens passes no diffraction order of a finer grating. Two
ways around it, both bookkeeping of 1D line patterns once the images are
known:

- **Double exposure** into one resist adds the two images (`double_exposure`)
  before the threshold. Intensity is linear in the dose, so the sum of two
  images at pitch 2p shifted by p has no more contrast at pitch p than one
  exposure at pitch p: its fundamental cancels. Double exposure helps only
  with a nonlinear step between the exposures (or for two different
  orientations, e.g. x and y dipoles).
- **Litho-etch-litho-etch** (LELE, `lele`) thresholds each exposure into its
  own pattern (etched into a hard mask) and combines them. The second
  pattern lands with an overlay error: the pitches alternate p + dx, p - dx
  (pitch walk 2 dx) and a CD difference of the two exposures gives two
  populations of lines.
- **Self-aligned double and quadruple patterning** (SADP, SAQP; `spacer`,
  `sadp`, `saqp`) deposit a conformal film of thickness t on mandrel lines,
  etch it back to spacers on both sidewalls and remove the mandrel: two
  lines per mandrel, self aligned, so there is no overlay error. The spaces
  alternate between the former mandrel ("core", width CD_m) and the gap
  between neighbouring mandrels ("gap", 2p - CD_m - 2t): a mandrel CD or
  spacer thickness error gives a pitch walk 2 (dCD_m + dt), while all lines
  have the width t. SAQP repeats the spacer step on the first spacers and
  gets three space classes, alpha (inside the first mandrel), beta (inside a
  first spacer) and gamma (between first spacers of neighbouring mandrels).

`LinePattern` holds the lines of one period as intervals with labels (which
exposure or which sidewall made them) and gives CDs, spaces, pitches and the
pitch walk. `from_image` thresholds a periodic image cut into a pattern, so
the patterns can come from `LithoSimulation` images with dose and focus
errors.

The pitch walk is reported as the difference between the largest and the
smallest pitch (distance of neighbouring line centers) in the period; some
authors quote the difference between neighbouring spaces, which is the same
when all lines have the same width, or half of it.

References
----------
C. Mack, "Fundamental Principles of Optical Lithography", Wiley (2007),
chapter 10.

H. J. Levinson, "Principles of Lithography", 4th ed., SPIE Press (2019),
chapter 10 (multiple patterning).

A. Erdmann, "Optical and EUV Lithography: A Modeling Perspective", SPIE Press
(2021), chapter 6.

C. Bencher, Y. Chen, H. Dai, W. Montgomery, L. Huli, "22 nm half-pitch
patterning by CVD spacer self alignment double patterning (SADP)", Proc.
SPIE 6924 (2008).

M. Dusa et al., "Pitch doubling through dual-patterning lithography
challenges in integration and litho budgets", Proc. SPIE 6520 (2007).
"""

import numpy as np


class LinePattern:
    """Lines (intervals) in one period of a 1D pattern.

    Parameters
    ----------
    left, right : array_like
        Edges of the lines (left < right, width below the period). They may
        lie outside [0, period); lines are wrapped into the period by their
        centers and sorted.
    period : number
    labels : sequence of str, optional
        One label per line (e.g. the exposure or sidewall that made it).

    Overlapping lines are not merged here; use `merged()` (`lele` and
    `spacer` do).
    """

    def __init__(self, left, right, period, labels=None):
        left, right = np.atleast_1d(np.asarray(left, float)), np.atleast_1d(np.asarray(right, float))
        if left.shape != right.shape or left.ndim != 1:
            raise ValueError("left and right need the same 1D shape")
        if np.any(right <= left) or np.any(right - left >= period):
            raise ValueError("each line needs 0 < width < period")
        labels = [""]*len(left) if labels is None else [str(s) for s in labels]
        if len(labels) != len(left):
            raise ValueError("one label per line")
        shift = np.floor((left + right)/2/period)*period
        left, right = left - shift, right - shift
        order = np.argsort((left + right)/2, kind="stable")
        self.left, self.right = left[order], right[order]
        self.labels = [labels[i] for i in order]
        self.period = float(period)

    @classmethod
    def lines(cls, pitch, cd, n=1, offset=0.0, label=""):
        """n equal lines of width cd at the given pitch, centered at offset +
        k*pitch; the period is n*pitch."""

        c = offset + pitch*np.arange(n)

        return cls(c - cd/2, c + cd/2, n*pitch, [label]*n)

    def __len__(self):
        return len(self.left)

    def __repr__(self):
        return (f"LinePattern(period={self.period:g}, {len(self)} lines, "
                f"cd={np.round(self.cd, 3).tolist()}, spaces={np.round(self.spaces, 3).tolist()})")

    # geometry:

    @property
    def centers(self):
        """Centres of the lines."""

        return (self.left + self.right)/2

    @property
    def cd(self):
        """Line widths."""

        return self.right - self.left

    @property
    def spaces(self):
        """Space to the right of each line (to the next line, periodically)."""

        return np.roll(self.left, -1) + np.r_[np.zeros(len(self) - 1), self.period] - self.right

    @property
    def pitches(self):
        """Distance from each line center to the next one (periodically)."""

        c = self.centers

        return np.roll(c, -1) + np.r_[np.zeros(len(self) - 1), self.period] - c

    @property
    def pitch_walk(self):
        """Largest minus smallest pitch."""

        p = self.pitches

        return p.max() - p.min()

    @property
    def space_walk(self):
        """Largest minus smallest space."""

        s = self.spaces

        return s.max() - s.min()

    @property
    def mean_pitch(self):
        """Period divided by the number of lines."""

        return self.period/len(self)

    def has_bridges(self):
        """True if lines touch or overlap (merged lines, missing spaces)."""

        return bool(np.any(self.spaces <= 0.0))

    # operations:

    def shifted(self, dx):
        """All lines moved by dx (an overlay error)."""

        return LinePattern(self.left + dx, self.right + dx, self.period, self.labels)

    def biased(self, bias):
        """Every line wider by bias (bias/2 per edge), e.g. an etch bias."""

        return LinePattern(self.left - bias/2, self.right + bias/2, self.period, self.labels)

    def relabeled(self, label):
        """The same lines with another label."""

        return LinePattern(self.left, self.right, self.period, [label]*len(self))

    def merged(self):
        """Overlapping or touching lines joined into one (labels joined by
        '+'). A pattern whose lines cover the whole period raises."""

        if len(self) == 0:
            return self
        L, R, P = self.left.copy(), self.right.copy(), self.period
        lab = list(self.labels)
        out_l, out_r, out_lab = [L[0]], [R[0]], [lab[0]]
        for l, r, s in zip(L[1:], R[1:], lab[1:]):
            if l <= out_r[-1]:
                out_r[-1] = max(out_r[-1], r)
                out_lab[-1] = out_lab[-1] + "+" + s
            else:
                out_l.append(l); out_r.append(r); out_lab.append(s)
        if len(out_l) > 1 and out_r[-1] >= out_l[0] + P:  # wraps onto the first line
            out_l[0] = min(out_l[0], out_l[-1] - P)
            out_r[0] = max(out_r[0], out_r[-1] - P)
            out_lab[0] = out_lab[-1] + "+" + out_lab[0]
            out_l.pop(); out_r.pop(); out_lab.pop()
        if any(r - l >= P for l, r in zip(out_l, out_r)):
            raise ValueError("the lines cover the whole period")

        return LinePattern(out_l, out_r, P, out_lab)

    def union(self, other):
        """Lines of both patterns (same period), merged where they overlap."""

        if not np.isclose(self.period, other.period):
            raise ValueError("patterns need the same period")

        return LinePattern(np.r_[self.left, other.left], np.r_[self.right, other.right],
                           self.period, list(self.labels) + list(other.labels)).merged()

    def complement(self, label="space"):
        """Spaces as lines (tone reversal: e.g. spacer-is-dielectric SADP,
        where the metal fills the spaces between spacers)."""

        if len(self) == 0:
            raise ValueError("no lines")
        m = self.merged()
        return LinePattern(m.right, np.roll(m.left, -1) + np.r_[np.zeros(len(m) - 1), m.period],
                           m.period, [label]*len(m))

    def contains(self, x):
        """True where x (any shape) lies inside a line."""

        u = np.mod(np.asarray(x, float)[..., None] - self.left, self.period)

        return np.any(u < self.cd, axis=-1)

    def profile(self, x):
        """1.0 inside lines, 0.0 in spaces (e.g. for plots)."""

        return self.contains(x).astype(float)

    def space_centers(self):
        """Midpoints of the spaces (to the right of each line)."""

        return self.right + self.spaces/2


def from_image(x, I, threshold, period=None, bright=False, label=""):
    """Lines of a thresholded periodic image cut.

    Parameters
    ----------
    x, I : arrays
        Equidistant samples of one period (x[-1] + dx = x[0] + period).
    threshold : number
        Contour level (dose already applied to I).
    period : number, optional
        Default: len(x)*dx.
    bright : bool, optional
        False: lines where I < threshold (a positive resist leaves the dark
        parts), True: lines where I >= threshold.
    label : str, optional

    Returns
    -------
    LinePattern
        Empty if the image does not cross the threshold.
    """

    x, I = np.asarray(x, float), np.asarray(I, float)
    dx = x[1] - x[0]
    period = len(x)*dx if period is None else period
    f = (I - threshold) if bright else (threshold - I)  # > 0 inside lines
    f_next = np.roll(f, -1)
    up = np.nonzero((f <= 0) & (f_next > 0))[0]       # left edges between i and i+1
    down = np.nonzero((f > 0) & (f_next <= 0))[0]     # right edges
    if len(up) == 0:
        if np.all(f > 0):
            raise ValueError("the whole period prints as a line")
        return LinePattern(np.zeros(0), np.zeros(0), period)

    def edge(i):
        t = f[i]/(f[i] - f_next[i])
        return x[i] + t*dx

    left = np.array([edge(i) for i in up])
    right = np.array([edge(i) for i in down])
    right = np.where(right < left[0], right + period, right)
    right = np.sort(right)

    return LinePattern(left, right, period, [label]*len(left))


def double_exposure(images, doses=None):
    """Sum of images in one resist (no threshold in between).

    Parameters
    ----------
    images : sequence of arrays
        Images (normalized to the open frame) of the exposures.
    doses : sequence of numbers, optional
        Relative doses, default 1 each.

    Returns
    -------
    I : array
        sum(dose_i * image_i); print it with one threshold.
    """

    images = [np.asarray(I, float) for I in images]
    doses = np.ones(len(images)) if doses is None else np.asarray(doses, float)

    return sum(d*I for d, I in zip(doses, images))


def lele(first, second, overlay=0.0, labels=("A", "B")):
    """Litho-etch-litho-etch: the lines of two exposures, the second moved
    by the overlay error, merged where they touch.

    Parameters
    ----------
    first, second : LinePattern
        Printed lines of each exposure (same period), e.g. from
        `from_image()`; the second is usually the first shifted by half its
        period.
    overlay : number, optional
        Placement error of the second exposure.
    labels : (str, str) or None, optional
        Relabel the lines of each exposure; None keeps their labels.
    """

    if labels is not None:
        first, second = first.relabeled(labels[0]), second.relabeled(labels[1])

    return first.union(second.shifted(overlay))


def spacer(mandrel, thickness, keep_mandrel=False, sidewall_labels=("L", "R")):
    """Spacers of a conformal film on the sidewalls of mandrel lines.

    Parameters
    ----------
    mandrel : LinePattern
    thickness : number
        Film thickness (= spacer width at the foot).
    keep_mandrel : bool, optional
        False: the mandrel is removed (spacers only), True: mandrel plus
        spacers.
    sidewall_labels : (str, str), optional
        Appended to the mandrel's label for the left and right spacer.

    Returns
    -------
    LinePattern
        Spacers of neighbouring mandrels whose gap is below 2 thickness merge
        into one line (the gap fills).
    """

    t = float(thickness)
    if t <= 0:
        raise ValueError("thickness must be positive")
    lab = mandrel.labels
    left = np.r_[mandrel.left - t, mandrel.right]
    right = np.r_[mandrel.left, mandrel.right + t]
    labels = [s + sidewall_labels[0] for s in lab] + [s + sidewall_labels[1] for s in lab]
    spacers = LinePattern(left, right, mandrel.period, labels).merged()
    if keep_mandrel:
        return spacers.union(mandrel)

    return spacers


def sadp(mandrel, thickness):
    """Self-aligned double patterning (spacer is the line): two spacers per
    mandrel line, mandrel removed."""

    return spacer(mandrel, thickness)


def saqp(mandrel, thickness_1, thickness_2):
    """Self-aligned quadruple patterning: spacers (thickness_2) on the
    spacers (thickness_1) of the mandrel, both mandrels removed; four lines
    per mandrel line."""

    return spacer(spacer(mandrel, thickness_1, sidewall_labels=("l", "r")), thickness_2)


def classify_spaces(pattern, regions, default="gap"):
    """Name the space after each line by the region its midpoint lies in.

    Parameters
    ----------
    pattern : LinePattern
    regions : sequence of (name, LinePattern)
        Checked in order, e.g. [("core", mandrel)] for SADP or
        [("alpha", mandrel), ("beta", first_spacers)] for SAQP.
    default : str, optional
        Name of a space in none of the regions.

    Returns
    -------
    names : list of str
    """

    mid = pattern.space_centers()
    names = []
    for m in mid:
        for name, region in regions:
            if region.contains(m):
                names.append(name)
                break
        else:
            names.append(default)

    return names


def space_classes(pattern, regions, default="gap"):
    """Mean space per class of `classify_spaces()`, as a dict."""

    names = classify_spaces(pattern, regions, default)
    s = pattern.spaces

    return {n: float(np.mean([v for v, m in zip(s, names) if m == n])) for n in dict.fromkeys(names)}


# analytic results (first order, no merging):

def sadp_nominal(pitch, cd):
    """Mandrel CD and spacer thickness for lines of width cd at the final
    pitch (mandrel pitch 2 pitch): thickness = cd, mandrel CD = pitch - cd."""

    return pitch - cd, cd


def sadp_spaces(pitch, cd_mandrel, thickness):
    """Core and gap space of SADP at the final pitch (mandrel pitch 2
    pitch)."""

    return cd_mandrel, 2*pitch - cd_mandrel - 2*thickness


def saqp_nominal(pitch, cd):
    """Mandrel CD and both spacer thicknesses for lines of width cd at the
    final pitch (mandrel pitch 4 pitch): (pitch + cd, pitch - cd, cd)."""

    return pitch + cd, pitch - cd, cd


def saqp_spaces(pitch, cd_mandrel, thickness_1, thickness_2):
    """alpha, beta and gamma spaces of SAQP at the final pitch (mandrel pitch
    4 pitch): inside the mandrel, inside a first spacer and between first
    spacers of neighbouring mandrels."""

    return (cd_mandrel - 2*thickness_2, thickness_1,
            4*pitch - cd_mandrel - 2*thickness_1 - 2*thickness_2)


def lele_pitches(pitch, overlay):
    """The two pitches of LELE (pitch +- overlay); the pitch walk is
    2*|overlay| whatever the CDs of the two exposures."""

    return pitch + overlay, pitch - overlay
