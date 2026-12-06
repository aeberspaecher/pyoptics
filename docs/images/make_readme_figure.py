"""Make the overview figure at the top of README.md.

Run from the repository root: python docs/images/make_readme_figure.py
(needs the cad extra, pip install build123d; takes about a minute)

Top row, light through Caldwell's KrF lithography lens: the CAD model with a
cut-away barrel and the traced rays, the wave field around the focus with
one element shifted for spherical aberration and the rays on top (as in
notebook 451, lens focus from rays to waves), and the aerial image of
contact holes. Bottom row: the patent zoom lens of notebook 435 (zoom
lenses) at its tele position, with cam barrel and moving cells, the Fringe
Zernike coefficients of the aberrated KrF lens above, and the diffraction
orders of the contact holes in the pupil under quasar illumination.

The zoom lens mechanics are not repeated here: the cells of notebook 435
(zoom lenses) that build them are run from the notebook file.
"""

import contextlib
import io
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import build123d as bd

from pyoptics import cad
from pyoptics import raytrace as rt
from pyoptics.propagators import rayleigh_sommerfeld_I_TF_planes
from pyoptics.litho import Illumination, MaskLayout, ThinMask, Projector, LithoSimulation
from pyoptics.litho.plot import plot_image, plot_pupil_fill

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
plt.rcParams.update({"font.size": 10, "image.origin": "lower"})
um = 1e-3  # mm
METAL, BRASS, GLASS = (0.5, 0.52, 0.56), (0.8, 0.62, 0.3), (0.55, 0.75, 0.95)
cut = bd.Box(1000, 1000, 4000, align=(bd.Align.MAX, bd.Align.CENTER, bd.Align.CENTER))  # x < 0


def zoom_tele():
    """CAD parts of the zoom lens at the tele position, built by the cells of
    notebook 435 (zoom lenses)."""

    with open(os.path.join(ROOT, "notebooks", "435_zoom_lenses.ipynb")) as f:
        cells = ["".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code"]

    def cell(marker):
        try:
            return next(c for c in cells if marker in c)
        except StopIteration:
            raise RuntimeError("notebook 435 (zoom lenses) has no cell with " + repr(marker)) from None

    ns = {"np": np, "plt": plt, "focus_gaps": (11, 13)}
    with contextlib.redirect_stdout(io.StringIO()):
        exec("from pyoptics import zoom", ns)
        exec(cell("Z = zoom.olympus_zoom_us7583450()"), ns)
        exec(cell("def with_apertures"), ns)
        exec(cell("def lens_model"), ns)
        src = cell("def mechanics")
        exec(src[:src.index("for k in range(3):")], ns)  # without the collision check
        out, turned = ns["mechanics"](2)
    s, m = ns["models"][2]
    return s, m, out, turned, ns["flange"]


fig = plt.figure(figsize=(16, 8.6))
gs = fig.add_gridspec(2, 3, width_ratios=[2.5, 1.35, 0.85], wspace=0.22, hspace=0.32)


# --- Caldwell's KrF lens: CAD model and ray trace ----------------------------

lens = rt.caldwell_krf_lens()
model = cad.system_model(lens, fields=[0.0, 46.8], n_rays=9, image_plane=False,
                         mechanics=cad.Mechanics(land="flat", bevel=0.5), mount=cad.Mount(wall=4.0))
ax_cad = [fig.add_subplot(gs[0, 0])]
cad.plot_shaded(ax_cad[0], [(p - cut, METAL, 1.0) for p in model.mount]
                + [(p - cut, GLASS, 0.45) for p in model.lenses],
                model.rays, elev=22, azim=-30, edges=[(p - cut, "0.15", 0.5) for p in model.lenses])
ax_cad[0].set_title("CAD model and ray trace: Caldwell's KrF projection lens, NA 0.56")


# --- wave field around the focus, with the rays ------------------------------

aberrated = lens.with_axial_shift(30, 31, 0.12).at_paraxial_focus()  # one element moved by 0.12 mm
x = 64*um/512*(np.arange(512) - 256)
zs = np.linspace(-20*um, 8*um, 225)
E0 = aberrated.psf(x, x, field=0.0, N=320)  # fine pupil sampling: the field must not wrap around
S = rayleigh_sommerfeld_I_TF_planes(E0, x, x, zs, lens.wavelength)[0][:, 256, :]  # xz section
I = np.abs(S.T)**2
ax = fig.add_subplot(gs[0, 1])
ax.imshow(10*np.log10(I/I.max() + 1e-12), extent=[zs[0]/um, zs[-1]/um, x[0]/um, x[-1]/um],
          aspect="auto", cmap="inferno", vmin=-45, vmax=0, interpolation="bicubic")
fan = np.linspace(-1, 1, 21)
b = aberrated.trace_pupil(0.0, fan, 0*fan)
P, d = aberrated.to_image_frame(b.points[-1], b.directions[-1])
zz = np.array([zs[0], zs[-1]])
for p, s in zip(P[b.valid, 0], d[b.valid, 0]/d[b.valid, 2]):
    ax.plot(zz/um, (p + s*zz)/um, color="#7fd4ff", lw=0.5, alpha=0.7)
ax.set_xlim(zs[0]/um, zs[-1]/um)
ax.set_ylim(-10, 10)
ax.set_title("Waves and rays at the focus, spherical aberration")
ax.set_xlabel("z [µm]")
ax.set_ylabel("x [µm]")


# --- aerial image of dense contact holes, ArF water immersion ----------------

sim = LithoSimulation(MaskLayout.contact_holes(130.0, 65.0), ThinMask.binary(),
                      Illumination.quasar(0.95, 0.7, polarization="TE"),
                      Projector(1.35, 193.0, n=1.437))
xs = np.linspace(-130, 130, 121)
ax_litho = fig.add_subplot(gs[0, 2])
plot_image(sim, xs, sim.image(xs, xs), xs, ax=ax_litho, threshold=0.3,
           dose=sim.dose_to_size(threshold=0.3), colorbar=False)
ax_litho.set_title("Aerial image, 65 nm contacts")
ax_litho.set_xlabel("x [nm]")
ax_litho.set_ylabel("y [nm]")


# --- zoom lens at the tele position ------------------------------------------

s_zoom, m, out, turned, flange = zoom_tele()
ax_cad.append(fig.add_subplot(gs[1, 0]))
cad.plot_shaded(ax_cad[1], [(p - cut, METAL, 1.0) for p in m.mount + out + [flange]]
                + [(turned - cut, BRASS, 1.0)] + [(p - cut, GLASS, 0.45) for p in m.lenses],
                m.rays, elev=22, azim=-30, edges=[(p - cut, "0.15", 0.5) for p in m.lenses])
ax_cad[1].set_title("Zoom lens with cam barrel, tele position (f = {:.0f} mm)".format(
    s_zoom.paraxial().efl))


# --- Fringe Zernikes of the aberrated KrF lens -------------------------------

n_terms = 25
c = aberrated.zernike(0.0, n_terms, 64)
j = np.arange(2, n_terms + 1)  # without piston
c = c[1:]
ax = fig.add_subplot(gs[1, 1])
ax.bar(j, c, color=np.where(np.abs(c) > 0.02, "#d6604d", "0.6"), width=0.7)
ax.axhline(0, color="0.3", lw=0.8)
span = np.ptp(np.r_[c, 0])
for k in np.flatnonzero(np.abs(c) > 0.1):
    ax.text(j[k], c[k] + np.sign(c[k])*0.03*span, "Z{}".format(j[k]), ha="center",
            va="bottom" if c[k] > 0 else "top", fontsize=8)
ax.set_xlim(1.3, n_terms + 0.7)
ax.set_ylim(min(c.min(), 0) - 0.12*span, max(c.max(), 0) + 0.12*span)
ax.set_xlabel("Fringe Zernike index")
ax.set_ylabel("coefficient [waves]")
ax.set_title("Wavefront of the same lens: Fringe Zernikes")
W = aberrated.opd(0.0, 128).W
W = W - np.nanmean(W)  # without piston, like the bars
inset = ax.inset_axes([0.6, 0.04, 0.38, 0.46])  # OPD map, where the bars leave room
v = np.nanmax(np.abs(W))
inset.imshow(W, cmap="RdBu_r", vmin=-v, vmax=v, extent=[-1, 1, -1, 1])
inset.set_axis_off()
inset.text(0, 1.12, "OPD map, ±{:.1f} waves".format(v), ha="center", fontsize=8)


# --- diffraction orders in the pupil -----------------------------------------

ax = fig.add_subplot(gs[1, 2])
plot_pupil_fill(sim, ax=ax, title="")
ax.set_title("Diffraction orders in the pupil")


# put the titles of the CAD panels (shrunk by their equal aspect) level with the others
fig.canvas.draw()
for ax, other in zip(ax_cad, (ax_litho, ax)):
    top, box = other.get_position().y1, ax.get_position()
    ax.title.set_y((top - box.y0)/box.height)

out = os.path.join(ROOT, "docs", "images", "readme_overview.png")
fig.savefig(out, dpi=110, bbox_inches="tight")
print("wrote", out)
