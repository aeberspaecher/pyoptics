"""Masks with more than two transmission levels: alternating phase shift
masks (0/180 degree etch), tri-tone attenuated PSMs (clear, attenuated,
opaque) and any other mask whose layout has several kinds of region.

Layout
------
A LevelLayout is a MaskLayout whose rectangles carry a level name (e.g.
"clear", "shifter", "att", "absorber"); the rest of the period (the field)
has the background level. Binary layouts are LevelLayouts with the levels
"clear" and "absorber" (`LevelLayout.from_layout()`), so every mask stack
here also images ordinary MaskLayouts.

Mask stacks
-----------
Each level is a column of materials through the same slices (horizontal
layers, from the blank outwards), e.g. for an alternating PSM with a chrome
absorber of 70 nm and a shifter etched 171 nm into the blank ::

    slices = [171.0, 70.0]
    levels = {"absorber": [BLANK, CR],   # chrome on unetched glass
              "clear":    [BLANK, 1.0],  # opening, 0 degree
              "shifter":  [1.0,   1.0]}  # opening etched into the blank, 180 degree

The same description feeds three models:

- `FilmLevelMask` (Kirchhoff with film transmissions): every level is a
  laterally infinite film stack (thin films, per angle and polarization);
  the regions add up with their Fourier coefficients. Phase and amplitude
  of each level follow from the materials.
- `RigorousLevelMask`: RCWA of the patterned slices, 1D (`rcwa.rcwa`) or 2D
  (`rcwa2d.rcwa2d`), per source point or at normal incidence only.
- `pyoptics.litho.quasi_rigorous.QuasiRigorousMask`: Kirchhoff plus edge
  corrections from a library of rigorous edge spectra.

`ThinLevelMask` is the plain Kirchhoff model with given complex
transmissions per level (no materials).

All of them give the regions (or orders) relative to the reference level
("clear" by default), so that images are normalized to the open frame of
that level. In LithoSimulation the key "clear" of the region Jones
matrices is the reference (open frame).

The intensity imbalance of alternating PSMs: the light diffracted at the
walls of the etched trench is lost from the shifter openings, so with the
same CD the 180 degree spaces print smaller than the 0 degree spaces. The
Kirchhoff model knows nothing about it (both openings transmit 1); the
rigorous model shows it, and it is corrected by undercut (an isotropic
wet etch under the chrome) or by biasing the shifter openings
(`LevelLayout.scaled(bias={"shifter": ...})`).

Units: lengths and wavelengths in nm (any other unit works if it is used
throughout).

References
----------
M. D. Levenson, N. S. Viswanathan and R. A. Simpson, "Improving resolution
in photolithography with a phase-shifting mask", IEEE Trans. Electron
Devices 29, 1828-1836 (1982).

A. K. Wong and A. R. Neureuther, "Mask topography effects in projection
printing of phase-shifting masks", IEEE Trans. Electron Devices 41,
895-902 (1994).

C. Pierrat, A. Wong and S. Vaidya, "Phase-shifting mask topography
effects on lithographic image quality", Proc. IEEE IEDM, 53-56 (1992).
"""

import numpy as np

from .mask import MaskLayout, _rect_coeffs
from ..polarization import TE_TM_basis
from ..thin_films import _r_t
from ..utils import keyword_options


class LevelLayout(MaskLayout):
    """Layout of rectangles with level names on a background level.

    Parameters
    ----------
    pitch_x, pitch_y : numbers or None
        Periods (None: invariant direction, at most one).
    features : sequence of (x0, y0, w_x, w_y, level)
        Non-overlapping rectangles and their levels.
    background : str, optional
        Level of the rest of the period.
    tone : {"dark", "clear"}, optional
        For the CD metrics only: "dark" if the first feature is brighter
        than its surroundings (openings in an absorber), "clear" otherwise.
    name : str, optional
    """

    def __init__(self, pitch_x, pitch_y, features, background="absorber", tone="dark", name=None):
        features = [tuple(f) for f in features]
        super().__init__(pitch_x, pitch_y, [f[:4] for f in features], tone,
                                          name or "level layout")
        self.feature_levels = [str(f[4]) for f in features]
        self.background = str(background)

    @property
    def level_names(self):
        """The background level, then the levels of the features in order of
        appearance."""

        names = [self.background]
        for lvl in self.feature_levels:
            if lvl not in names:
                names.append(lvl)
        return names

    @classmethod
    def from_layout(cls, layout):
        """The LevelLayout of a binary MaskLayout (levels "clear" and
        "absorber"); LevelLayouts are returned unchanged."""

        if isinstance(layout, LevelLayout):
            return layout
        if not getattr(layout, "manhattan", True):
            raise NotImplementedError("level masks need rectangles (Manhattan layouts)")
        background, level = ("clear", "absorber") if layout.tone == "clear" else ("absorber", "clear")

        return cls(layout.pitch_x, layout.pitch_y, [f + (level,) for f in layout.features], background,
                   layout.tone, layout.name)

    # common layouts:

    @classmethod
    def alt_psm_lines(cls, pitch, cd, orientation="y", shifter="shifter", name=None):
        """Dark field lines and spaces of an alternating PSM.

        Clear spaces of width cd at the given pitch in an absorber,
        alternately unshifted ("clear") and shifted; the period of the
        layout is two pitches. The first feature is the unshifted space
        at -pitch/2.

        Parameters
        ----------
        pitch : number
            Pitch of the spaces (the printed pitch).
        cd : number
            Width of the clear spaces.
        orientation : {"y", "x"}, optional
            Direction of the spaces.
        shifter : str, optional
            Level name of the shifted spaces.
        name : str, optional

        Returns
        -------
        LevelLayout
        """

        name = name or "alt. PSM {:g}/{:g}".format(cd, pitch)
        if orientation == "y":
            feats = [(-pitch/2, 0.0, cd, 0.0, "clear"), (pitch/2, 0.0, cd, 0.0, shifter)]
            return cls(2*pitch, None, feats, "absorber", "dark", name)
        if orientation == "x":
            feats = [(0.0, -pitch/2, 0.0, cd, "clear"), (0.0, pitch/2, 0.0, cd, shifter)]
            return cls(None, 2*pitch, feats, "absorber", "dark", name)
        raise ValueError("orientation must be 'x' or 'y'")

    @classmethod
    def alt_psm_contacts(cls, pitch, cd, shifter="shifter", name=None):
        """Contact holes of an alternating PSM: square holes of size cd on a
        square grid of the given pitch, with the phases of a checkerboard
        (each hole has shifted neighbours along x and y). The period is two
        pitches in x and y; the first feature is an unshifted hole.

        Parameters
        ----------
        pitch, cd : numbers
        shifter : str, optional
        name : str, optional

        Returns
        -------
        LevelLayout
        """

        h = pitch/2
        feats = [(-h, -h, cd, cd, "clear"), (h, h, cd, cd, "clear"),
                 (h, -h, cd, cd, shifter), (-h, h, cd, cd, shifter)]

        return cls(2*pitch, 2*pitch, feats, "absorber", "dark",
                   name or "alt. PSM contacts {:g} @ {:g}".format(cd, pitch))

    @classmethod
    def tritone_lines(cls, pitch, cd, rim, orientation="y", name=None):
        """Clear field lines of a tri-tone mask: an opaque core with
        attenuating rims of width rim on both sides (total line width cd),
        on a clear background. The first feature is the core.

        Parameters
        ----------
        pitch, cd, rim : numbers
        orientation : {"y", "x"}, optional
        name : str, optional

        Returns
        -------
        LevelLayout
        """

        core = cd - 2*rim
        if core <= 0:
            raise ValueError("rim must be smaller than cd/2")
        u = (core + rim)/2
        if orientation == "y":
            feats = [(0.0, 0.0, core, 0.0, "absorber"), (-u, 0.0, rim, 0.0, "att"),
                     (u, 0.0, rim, 0.0, "att")]
            return cls(pitch, None, feats, "clear", "clear", name or "tri-tone {:g}/{:g}".format(cd, pitch))
        if orientation == "x":
            feats = [(0.0, 0.0, 0.0, core, "absorber"), (0.0, -u, 0.0, rim, "att"),
                     (0.0, u, 0.0, rim, "att")]
            return cls(None, pitch, feats, "clear", "clear", name or "tri-tone {:g}/{:g}".format(cd, pitch))
        raise ValueError("orientation must be 'x' or 'y'")

    # geometry:

    def scaled(self, factor_cd=1.0, bias=0.0):
        """Copy with scaled and biased features.

        Parameters
        ----------
        factor_cd : number, optional
            Factor for all feature sizes.
        bias : number or dict, optional
            Added to the feature sizes; a dict {level: bias} biases the
            features of some levels only (e.g. the shifter openings of an
            alternating PSM).

        Returns
        -------
        LevelLayout
        """

        feats = []
        for (x0, y0, a, b), lvl in zip(self.features, self.feature_levels):
            d = bias.get(lvl, 0.0) if isinstance(bias, dict) else bias
            feats.append((x0, y0, a*factor_cd + d, b*factor_cd + d, lvl))

        return LevelLayout(self.pitch_x, self.pitch_y, feats, self.background, self.tone, self.name)

    def transposed(self):
        """The layout with x and y exchanged."""

        return LevelLayout(self.pitch_y, self.pitch_x,
                           [(y0, x0, b, a, lvl) for (x0, y0, a, b), lvl in zip(self.features, self.feature_levels)],
                           self.background, self.tone, self.name)

    def level_map(self, x, y=0.0):
        """Index into level_names of the level at the points (x, y)."""

        X, Y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        names = self.level_names
        out = np.zeros(X.shape, dtype=int)
        for (x0, y0, a, b), lvl in zip(self.features, self.feature_levels):
            in_x = True if self.pitch_x is None else (
                np.abs((X - x0 + self.pitch_x/2) % self.pitch_x - self.pitch_x/2) < a/2)
            in_y = True if self.pitch_y is None else (
                np.abs((Y - y0 + self.pitch_y/2) % self.pitch_y - self.pitch_y/2) < b/2)
            out = np.where(in_x & in_y, names.index(lvl), out)

        return out

    def transmission(self, x, y=None, transmissions=None, t_clear=None, t_absorber=None):
        """Sample the thin mask transmission (e.g. for plots).

        Parameters
        ----------
        x : array
        y : array, optional
            None gives a cut at y = 0.
        transmissions : dict, optional
            Transmission of each level; default 1 for "clear", -1 for
            "shifter", 0 otherwise.

        Returns
        -------
        t : array
            Shape (len(y), len(x)), or (len(x),) for y=None.
        """

        defaults = {"clear": 1.0, "shifter": -1.0}
        t_lvl = np.array([complex((transmissions or defaults).get(name, 0.0)) for name in self.level_names])
        X, Y = np.meshgrid(np.atleast_1d(x), np.atleast_1d(0.0 if y is None else y))
        t = t_lvl[self.level_map(X, Y)]

        return t[0] if y is None else t

    def region_coefficients(self, m, n, boundary_width=0.0):
        """Fourier coefficients of the levels.

        Parameters
        ----------
        m, n : arrays of ints
            Order indices along x and y.
        boundary_width : number, optional
            Must be 0 (no boundary layer model for level layouts; see
            `pyoptics.litho.quasi_rigorous` for the edge corrections).

        Returns
        -------
        c : dict of arrays of shape (len(n), len(m))
            One entry per level; they add up to the delta of order 0.
        """

        if boundary_width > 0:
            raise ValueError("the boundary layer model is not available for level layouts")
        m, n = np.atleast_1d(m), np.atleast_1d(n)
        c = {name: np.zeros((len(n), len(m)), dtype=complex) for name in self.level_names}
        total = np.zeros((len(n), len(m)), dtype=complex)
        for (x0, y0, a, b), lvl in zip(self.features, self.feature_levels):
            r = np.outer(_rect_coeffs(n, self.pitch_y, y0, b), _rect_coeffs(m, self.pitch_x, x0, a))
            c[lvl] += r
            total += r
        c[self.background] += np.outer(n == 0, m == 0) - total

        return c

    def edges(self):
        """Edges between regions of different levels.

        Returns
        -------
        vertical : list of (x_e, y_center, length, left, right)
            Edges parallel to y at x_e, with the levels on their left (x <
            x_e) and right; for a layout invariant along y the length is
            None.
        horizontal : list of (y_e, x_center, length, below, above)
            Edges parallel to x.
        """

        names = self.level_names

        def cuts(pitch, centers, sizes):
            if pitch is None:
                return None
            c = [0.0]
            for x0, w in zip(centers, sizes):
                if w < pitch:
                    c += [(x0 - w/2) % pitch, (x0 + w/2) % pitch]
            return np.unique(np.round(np.array(c) % pitch, 9)).tolist()

        F = np.array(self.features) if self.features else np.zeros((0, 4))
        xs = cuts(self.pitch_x, F[:, 0], F[:, 2])
        ys = cuts(self.pitch_y, F[:, 1], F[:, 3])

        def mids(c, pitch):
            nxt = np.append(c[1:], c[0] + pitch)
            return (c + nxt)/2, nxt - c

        vertical, horizontal = [], []
        if ys is None:  # 1D along x
            xm, _ = mids(xs, self.pitch_x)
            lv = self.level_map(xm, 0.0)
            for i in range(len(xs)):
                a, b = lv[i - 1], lv[i]
                if a != b:
                    vertical.append((xs[i], 0.0, None, names[a], names[b]))
            return vertical, horizontal
        if xs is None:  # 1D along y
            ym, _ = mids(ys, self.pitch_y)
            lv = self.level_map(0.0, ym)
            for j in range(len(ys)):
                a, b = lv[j - 1], lv[j]
                if a != b:
                    horizontal.append((ys[j], 0.0, None, names[a], names[b]))
            return vertical, horizontal
        xm, wx = mids(xs, self.pitch_x)
        ym, wy = mids(ys, self.pitch_y)
        lv = self.level_map(xm[None, :], ym[:, None])  # (len(ys), len(xs))
        for j in range(len(ys)):
            for i in range(len(xs)):
                a, b = lv[j, i - 1], lv[j, i]
                if a != b:
                    vertical.append((xs[i], ym[j], wy[j], names[a], names[b]))
                a, b = lv[j - 1, i], lv[j, i]
                if a != b:
                    horizontal.append((ys[j], xm[i], wx[i], names[a], names[b]))

        return vertical, horizontal

    def __repr__(self):
        return "LevelLayout({}, pitch=({}, {}), levels={})".format(self.name, self.pitch_x, self.pitch_y,
                                                                    self.level_names)


# mask stacks:

class ThinLevelMask:
    """Kirchhoff (thin mask) model with given transmissions per level.

    Parameters
    ----------
    transmissions : dict
        Complex amplitude transmission of each level.
    reference : str, optional
        Level of the open frame (its transmission is that of "clear" in
        LithoSimulation).
    name : str, optional
    """

    boundary_layer = None

    def __init__(self, transmissions, reference="clear", name=None):
        self.transmissions = {k: complex(v) for k, v in transmissions.items()}
        self.reference = reference
        self.name = name or "thin level mask"

    @classmethod
    def alt_psm(cls, phase=180.0, shifter_transmission=1.0, absorber=0.0, **kwargs):
        """Alternating PSM: absorber, clear (0 degree) and shifter openings.

        Parameters
        ----------
        phase : number, optional
            Phase of the shifter in degrees.
        shifter_transmission : number, optional
            Amplitude transmission of the shifter (an imbalance < 1).
        absorber : complex, optional
            Transmission of the absorber.

        Returns
        -------
        ThinLevelMask
        """

        kwargs.setdefault("name", "alt. PSM (Kirchhoff)")
        return cls({"absorber": absorber, "clear": 1.0,
                    "shifter": shifter_transmission*np.exp(1j*np.radians(phase))}, **kwargs)

    @classmethod
    def tritone(cls, transmission=0.06, phase=180.0, **kwargs):
        """Tri-tone mask: clear, attenuated PSM ("att") and opaque ("absorber")."""

        kwargs.setdefault("name", "tri-tone (Kirchhoff)")
        return cls({"absorber": 0.0, "clear": 1.0,
                    "att": np.sqrt(transmission)*np.exp(1j*np.radians(phase))}, **kwargs)

    def region_jones(self, s_x, s_y, NA, wavelength, magnification):
        """Jones matrices of all levels (and "clear": the reference) for the
        source points, shape np.shape(s_x) + (2, 2) each."""

        eye = np.broadcast_to(np.eye(2), np.shape(s_x) + (2, 2))
        J = {k: t*eye for k, t in self.transmissions.items()}
        J["clear"] = self.transmissions[self.reference]*eye

        return J

    def jones(self, s_x, s_y, NA, wavelength, magnification):
        """Reference and "absorber" Jones matrices (binary interface)."""

        J = self.region_jones(s_x, s_y, NA, wavelength, magnification)
        return J["clear"], J.get("absorber", 0*J["clear"])


class LevelStack:
    """Materials of a multi-level mask (shared by its mask models).

    Parameters
    ----------
    slices : sequence of numbers
        Thicknesses (mask scale) of the horizontal slices, from the blank
        outwards.
    levels : dict
        Level name -> refractive indices (n + i*k) of the slices, one per
        slice.
    substrate_n : number, optional
        Mask blank (fused silica at 193 nm: about 1.563).
    exit_n : number, optional
        Medium between mask and projection lens.
    reference : str, optional
        Level that defines the open frame (normalization).
    normalize : bool, optional
        Relative to the reference level at the same angle of incidence.
    name : str, optional
    """

    def __init__(self, slices, levels, substrate_n=1.563, exit_n=1.0, reference="clear", normalize=True,
                 name=None):
        self.slices = [float(t) for t in slices]
        self.levels = {str(k): [complex(n) for n in v] for k, v in levels.items()}
        for k, v in self.levels.items():
            if len(v) != len(self.slices):
                raise ValueError("level {!r} needs one index per slice".format(k))
        if reference not in self.levels:
            raise ValueError("the reference level {!r} is not defined".format(reference))
        self.substrate_n, self.exit_n = complex(substrate_n), complex(exit_n)
        self.reference, self.normalize = reference, normalize
        self.name = name or self.__class__.__name__

    _model_kwargs = ()

    def _args(self):
        return dict(slices=self.slices, levels=self.levels, substrate_n=self.substrate_n,
                    exit_n=self.exit_n, reference=self.reference, normalize=self.normalize)

    # the same materials with another model:

    def kirchhoff(self, **kwargs):
        """FilmLevelMask of these materials."""

        kwargs.setdefault("name", self.name)
        return FilmLevelMask(**dict(self._args(), **kwargs))

    def rigorous(self, **kwargs):
        """RigorousLevelMask of these materials."""

        kwargs.setdefault("name", self.name)
        return RigorousLevelMask(**dict(self._args(), **kwargs))

    def quasi_rigorous(self, **kwargs):
        """QuasiRigorousMask (edge corrected Kirchhoff) of these materials."""

        from .quasi_rigorous import QuasiRigorousMask

        kwargs.setdefault("name", self.name)
        return QuasiRigorousMask(**dict(self._args(), **kwargs))

    @classmethod
    def alt_psm(cls, absorber=0.84 + 1.65j, absorber_thickness=70.0, substrate_n=1.563, wavelength=193.0,
                phase=180.0, etch_depth=None, **kwargs):
        """Alternating PSM: chrome on glass with shifter openings etched into
        the blank.

        Parameters
        ----------
        absorber : complex, optional
            Index of the absorber (chrome at 193 nm by default).
        absorber_thickness : number, optional
        substrate_n : number, optional
        wavelength : number, optional
            Vacuum wavelength in nm.
        phase : number, optional
            Target phase of the etch in degrees.
        etch_depth : number, optional
            Default: the depth of a laterally infinite etch with that phase,
            phase/360*lambda/(n - 1) (see `etch_depth_for_phase()`).

        Returns
        -------
        stack of this class
        """

        d = etch_depth_for_phase(substrate_n, wavelength, phase) if etch_depth is None else etch_depth
        kwargs.setdefault("name", "alt. PSM, Cr {:g} nm, etch {:.0f} nm".format(absorber_thickness, d))
        return cls([d, absorber_thickness],
                   {"absorber": [substrate_n, absorber], "clear": [substrate_n, 1.0], "shifter": [1.0, 1.0]},
                   substrate_n=substrate_n, **kwargs)

    @classmethod
    def tritone(cls, att=2.343 + 0.586j, att_thickness=68.0, absorber=0.84 + 1.65j, absorber_thickness=50.0,
                substrate_n=1.563, **kwargs):
        """Tri-tone mask: MoSi (attenuated PSM) with a chrome layer on top
        where the mask is opaque; levels "clear", "att", "absorber"."""

        kwargs.setdefault("name", "tri-tone MoSi/Cr")
        return cls([att_thickness, absorber_thickness],
                   {"clear": [1.0, 1.0], "att": [att, 1.0], "absorber": [att, absorber]},
                   substrate_n=substrate_n, **kwargs)

    @classmethod
    def binary(cls, layers, substrate_n=1.563, exit_n=1.0, **kwargs):
        """Two levels "absorber" and "clear" from RigorousMask-style layers
        (n_absorber, thickness) or (n_absorber, n_clear, thickness)."""

        slices, ab, cl = [], [], []
        for layer in layers:
            if len(layer) == 2:
                layer = (layer[0], exit_n, layer[1])
            ab.append(layer[0])
            cl.append(layer[1])
            slices.append(layer[2])

        return cls(slices, {"absorber": ab, "clear": cl}, substrate_n=substrate_n, exit_n=exit_n, **kwargs)

    @property
    def thickness(self):
        """Total thickness of the stack."""

        return sum(self.slices)

    def level_layout(self, layout):
        """The LevelLayout of a layout, checked against the levels."""

        L = LevelLayout.from_layout(layout)
        missing = set(L.level_names) - set(self.levels)
        if missing:
            raise ValueError("levels {} of the layout are not defined in the stack".format(sorted(missing)))
        return L

    def film_transmissions(self, level, sin_theta, wavelength):
        """TE and TM transmissions of a laterally infinite level.

        Parameters
        ----------
        level : str
        sin_theta : number or array
            Sine of the angle of incidence in the blank.
        wavelength : number
            Vacuum wavelength in nm.

        Returns
        -------
        t : array of shape (2,) + np.shape(sin_theta)
            [t_TE, t_TM] (not normalized).
        """

        sin_theta = np.asarray(sin_theta, dtype=float)
        n = np.array([self.substrate_n] + self.levels[level] + [self.exit_n], dtype=complex)

        return np.array([_r_t(sin_theta, n, self.slices, pol, wavelength)[1] for pol in ("TE", "TM")])

    def film_phase(self, level, wavelength):
        """Phase (degrees) and intensity transmission of a level relative to
        the reference, at normal incidence (film approximation)."""

        t = self.film_transmissions(level, 0.0, wavelength)[0]/self.film_transmissions(self.reference, 0.0,
                                                                                       wavelength)[0]
        return np.degrees(np.angle(t)), abs(t)**2

    def __repr__(self):
        return "{}({}, levels={})".format(self.__class__.__name__, self.name, list(self.levels))


def etch_depth_for_phase(substrate_n, wavelength, phase=180.0):
    """Etch depth that shifts the phase by `phase` degrees in the film
    approximation: phase/360*lambda/(n - 1)."""

    return phase/360.0*wavelength/(np.real(substrate_n) - 1.0)


class FilmLevelMask(LevelStack):
    """Kirchhoff model of a level stack: each level is a laterally
    infinite film stack (see LevelStack for the parameters)."""

    boundary_layer = None

    def region_jones(self, s_x, s_y, NA, wavelength, magnification):
        """Jones matrices of all levels (and "clear": the reference) for the
        source points, shape np.shape(s_x) + (2, 2) each."""

        s_x, s_y = np.broadcast_arrays(np.asarray(s_x, dtype=float), np.asarray(s_y, dtype=float))
        sin_theta = NA*np.hypot(s_x, s_y)/(magnification*np.real(self.substrate_n))
        t = {k: self.film_transmissions(k, sin_theta, wavelength) for k in self.levels}
        if self.normalize:
            ref = t[self.reference]
            t = {k: v/ref for k, v in t.items()}
        B = np.array(TE_TM_basis(s_x, s_y))

        def to_xy(tt):
            return np.einsum("ki...,k...,kj...->...ij", B, tt, B)

        J = {k: to_xy(v) for k, v in t.items()}
        J["clear"] = J[self.reference]

        return J

    def jones(self, s_x, s_y, NA, wavelength, magnification):
        """Reference and "absorber" Jones matrices (binary interface)."""

        J = self.region_jones(s_x, s_y, NA, wavelength, magnification)
        return J["clear"], J.get("absorber", 0*J["clear"])

    def orders(self, layout, m, n, s_x, s_y, NA, wavelength, magnification):
        """Jones matrices of the orders (Kirchhoff), shape (len(s_x), 2, 2,
        len(n), len(m)), as order_jones() of the rigorous models."""

        L = self.level_layout(layout)
        c = L.region_coefficients(m, n)
        s_x, s_y = np.atleast_1d(s_x).astype(float), np.atleast_1d(s_y).astype(float)
        J = self.region_jones(s_x, s_y, NA, wavelength, magnification)

        return sum(np.einsum("pij,nm->pijnm", J[k], c[k]) for k in c)


class RigorousLevelMask(LevelStack):
    """RCWA of a level stack, for 1D and 2D layouts (see LevelStack for the
    materials).

    Parameters
    ----------
    slices, levels, substrate_n, exit_n, reference, normalize, name
        See LevelStack.
    n_orders : int or (int, int), optional
        Orders kept by the RCWA (per direction for 2D layouts). Default:
        about twice (1D) or once (2D) the orders that propagate in the
        blank, at least 10 (1D) or 5 (2D).
    factorization : "li" or "laurent", optional
    incidence : "per_point" or "normal", optional
        "per_point": an RCWA for every source point (Abbe); "normal": the
        orders at normal incidence for all of them (the Hopkins
        approximation of the mask, much cheaper for 2D layouts).
    """

    cache_size = 16

    @keyword_options
    def __init__(self, slices, levels, substrate_n=1.563, exit_n=1.0, reference="clear", *, normalize=True,
                 n_orders=None, factorization="li", incidence="per_point", name=None):
        super().__init__(slices, levels, substrate_n, exit_n, reference, normalize,
                                                name)
        if incidence not in ("per_point", "normal"):
            raise ValueError("incidence must be 'per_point' or 'normal'")
        self.n_orders, self.factorization, self.incidence = n_orders, factorization, incidence
        self._cache = {}

    def region_jones(self, s_x, s_y, NA, wavelength, magnification):
        """Only "clear" (the open frame), the identity: the orders come from
        order_jones()."""

        return {"clear": np.broadcast_to(np.eye(2, dtype=complex), np.shape(s_x) + (2, 2))}

    def jones(self, s_x, s_y, NA, wavelength, magnification):
        """Jones matrices (clear, absorber) for the interface of the stacks: 1
        for the clear field, NaN for the absorber, which has no matrix of its
        own here; the diffraction comes from `order_jones()`."""

        eye = np.broadcast_to(np.eye(2, dtype=complex), np.shape(s_x) + (2, 2))
        return eye, np.full_like(eye, np.nan)

    def order_jones(self, layout, m, n, s_x, s_y, NA, wavelength, magnification):
        """Jones matrices of the diffraction orders of a layout (1D or 2D).

        Parameters
        ----------
        layout : LevelLayout or MaskLayout
        m, n : int or arrays
            Order indices in x and y.
        s_x, s_y : numbers or arrays
            Source point coordinates (sigma).
        NA, wavelength, magnification : numbers
            Of the projector. Wavelength in nm.

        Returns
        -------
        J : array
            Shape (len(s_x), 2, 2, len(n), len(m)).
        """

        L = self.level_layout(layout)
        s_x, s_y = np.atleast_1d(np.asarray(s_x, dtype=float)), np.atleast_1d(np.asarray(s_y, dtype=float))
        m, n = np.atleast_1d(m), np.atleast_1d(n)
        key = (L.pitch_x, L.pitch_y, tuple(map(tuple, L.features)), tuple(L.feature_levels), L.background,
               tuple(m), tuple(n), s_x.tobytes(), s_y.tobytes(), NA, wavelength, magnification, self.incidence)
        if key not in self._cache:
            if len(self._cache) >= self.cache_size:
                self._cache.pop(next(iter(self._cache)))
            if self.incidence == "normal":
                J0 = level_order_jones(self, L, m, n, np.zeros(1), np.zeros(1), NA, wavelength, magnification,
                                       n_orders=self.n_orders, factorization=self.factorization)
                J = np.broadcast_to(J0, (len(s_x),) + J0.shape[1:]).copy()
            else:
                J = level_order_jones(self, L, m, n, s_x, s_y, NA, wavelength, magnification, n_orders=self.n_orders,
                                      factorization=self.factorization)
            self._cache[key] = J

        return self._cache[key]


def default_orders(period, substrate_n, NA, magnification, wavelength, two_d=False):
    """Default number of RCWA orders for a period (mask scale)."""

    k = period*(abs(substrate_n) + NA/magnification)/wavelength
    if two_d:
        return max(5, int(np.ceil(k)))
    return max(10, 2*int(np.ceil(k)))


@keyword_options
def level_order_jones(stack, layout, m, n, s_x, s_y, NA, wavelength, magnification, *, n_orders=None,
                      factorization="li"):
    """Rigorous (RCWA) order Jones matrices of a LevelLayout on a level
    stack (slices, levels, substrate_n, exit_n, reference, normalize), shape
    (len(s_x), 2, 2, len(n), len(m))."""

    from .rcwa import Layer, rcwa
    from .rcwa2d import Layer2D, rcwa2d

    M = magnification
    m, n = np.atleast_1d(m), np.atleast_1d(n)
    k_x = NA*np.atleast_1d(np.asarray(s_x, dtype=float))/M
    k_y = NA*np.atleast_1d(np.asarray(s_y, dtype=float))/M
    sub, ex = stack.substrate_n, stack.exit_n

    def ref_t(k_par, k_perp):
        clear = [Layer(t, n_l) for t, n_l in zip(stack.slices, stack.levels[stack.reference])]
        return rcwa(1.0, clear, wavelength, k_par, k_perp, n_in=sub, n_out=ex, n_orders=0).t[:, 0]

    if layout.is_1d:
        axis = 0 if layout.pitch_x is not None else 1
        geometry = layout if axis == 0 else layout.transposed()
        orders = m if axis == 0 else n
        k_par, k_perp = (k_x, k_y) if axis == 0 else (k_y, k_x)
        period = M*geometry.pitch_x
        K = n_orders if n_orders is not None else default_orders(period, sub, NA, M, wavelength)
        K = max(int(np.max(np.atleast_1d(K))), int(np.abs(orders).max()))
        layers = []
        for i, t in enumerate(stack.slices):
            bg = stack.levels[geometry.background][i]
            segs = [(M*x0, M*a, stack.levels[lvl][i]) for (x0, y0, a, b), lvl
                    in zip(geometry.features, geometry.feature_levels) if stack.levels[lvl][i] != bg]
            layers.append(Layer(t, bg, segs))
        res = rcwa(period, layers, wavelength, k_par, k_perp, n_in=sub, n_out=ex, n_orders=K,
                   factorization=factorization)
        t = res.t[:, orders + K]  # (B, orders, 2, 2)
        if stack.normalize:
            t = t @ np.linalg.inv(ref_t(k_par, k_perp))[:, None]
        if axis == 1:
            t = t[..., ::-1, ::-1]
            return t.transpose(0, 2, 3, 1)[..., :, None]
        return t.transpose(0, 2, 3, 1)[..., None, :]

    Px, Py = M*layout.pitch_x, M*layout.pitch_y
    if n_orders is None:
        Kx = default_orders(Px, sub, NA, M, wavelength, two_d=True)
        Ky = default_orders(Py, sub, NA, M, wavelength, two_d=True)
    else:
        Kx, Ky = (n_orders, n_orders) if np.isscalar(n_orders) else n_orders
    Kx, Ky = max(Kx, int(np.abs(m).max())), max(Ky, int(np.abs(n).max()))
    layers = []
    for i, t in enumerate(stack.slices):
        bg = stack.levels[layout.background][i]
        rects = [(M*x0, M*y0, M*a, M*b, stack.levels[lvl][i]) for (x0, y0, a, b), lvl
                 in zip(layout.features, layout.feature_levels) if stack.levels[lvl][i] != bg]
        layers.append(Layer2D(t, bg, rects))
    res = rcwa2d(Px, Py, layers, wavelength, k_x, k_y, n_in=sub, n_out=ex, n_orders=(Kx, Ky),
                 factorization=factorization)
    t = res.grid(res.t)[:, (n + Ky)[:, None], (m + Kx)[None, :]]  # (B, n, m, 2, 2)
    if stack.normalize:
        t = t @ np.linalg.inv(ref_t(k_x, k_y))[:, None, None]

    return t.transpose(0, 3, 4, 1, 2)


__all__ = ["LevelLayout", "ThinLevelMask", "LevelStack", "FilmLevelMask", "RigorousLevelMask",
           "etch_depth_for_phase", "level_order_jones"]
