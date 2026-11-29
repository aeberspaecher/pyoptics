"""Make the overview figure at the top of README.md.

Run from the repository root: python docs/images/make_readme_figure.py
(needs the cad extra: pip install build123d)

Three panels follow light through Caldwell's KrF lithography lens: the CAD
model with a cut-away barrel and the traced rays, the wave field around the
focus with the same rays drawn on top (after the approach of notebook 451,
lens focus from rays to waves), and the aerial image of contact holes. The
CAD model is drawn with a small depth sorted renderer on top of matplotlib,
so no OpenGL is needed.
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
import build123d as bd

from pyoptics import cad
from pyoptics import raytrace as rt
from pyoptics.propagators import rayleigh_sommerfeld_I_TF_planes
from pyoptics.litho import Illumination, MaskLayout, ThinMask, Projector, LithoSimulation
from pyoptics.litho.plot import plot_image

plt.rcParams.update({"font.size": 10, "image.origin": "lower"})
um = 1e-3  # mm


# --- CAD rendering ------------------------------------------------------------

def view_matrix(elev, azim):
    """Rotation from the model frame (optical axis z, y up) to the screen
    frame (u right, v up, w towards the viewer)."""

    a, e = np.radians(azim), np.radians(elev)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    M = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    return Rx @ Ry @ M


def render(ax, parts, rays, R, edges=(), light=(-0.4, 0.6, 0.7)):
    """Draw (shape, rgb, alpha) parts as shaded triangles, sorted back to
    front, then the outline edges of `edges` and the rays on top."""

    L = np.array(light)/np.linalg.norm(light)
    H = (L + [0, 0, 1])/np.linalg.norm(L + [0, 0, 1])
    polys, colors, depth = [], [], []
    for shape, rgb, alpha in parts:
        V, T = shape.tessellate(0.2, 0.3)
        tri = (np.array([tuple(p) for p in V]) @ R.T)[np.array(T)]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        n *= np.sign(n[:, 2:3] + 1e-12)  # two-sided lighting
        diffuse = 0.4 + 0.6*np.clip(n @ L, 0, 1)
        specular = 0.4*np.clip(n @ H, 0, 1)**30
        c = np.clip(np.array(rgb)[None]*diffuse[:, None] + specular[:, None], 0, 1)
        polys.append(tri[:, :, :2])
        colors.append(np.c_[c, np.full(len(c), alpha)])
        depth.append(tri[:, :, 2].mean(axis=1))
    polys, colors = np.concatenate(polys), np.concatenate(colors)
    o = np.argsort(np.concatenate(depth))
    ax.add_collection(PolyCollection(polys[o], facecolors=colors[o], edgecolors=colors[o],
                                     linewidths=0.05, zorder=1))
    for shape, rgb, alpha in edges:
        for e in shape.edges():
            p = np.array([tuple(e.position_at(t)) for t in np.linspace(0, 1, 40)]) @ R.T
            ax.plot(*p[:, :2].T, color=rgb, lw=0.3, alpha=alpha, zorder=2)
    segs, cs = [], []
    for ray in rays:
        for e in ray.edges():
            segs.append((np.array([tuple(e.start_point()), tuple(e.end_point())]) @ R.T)[:, :2])
            cs.append(tuple(ray.color)[:3])
    ax.add_collection(LineCollection(segs, colors=cs, linewidths=0.6, alpha=0.9, zorder=3))
    P = np.concatenate([polys.reshape(-1, 2), np.concatenate(segs)])
    ax.set_xlim(P[:, 0].min(), P[:, 0].max())
    ax.set_ylim(P[:, 1].min(), P[:, 1].max())
    ax.set_aspect("equal")
    ax.set_axis_off()


lens = rt.caldwell_krf_lens()
fields = [0.0, 46.8]  # object heights in mm: axis and edge of the field
model = cad.system_model(lens, fields=fields, n_rays=9, image_plane=False,
                         mechanics=cad.Mechanics(land="flat", bevel=0.5), mount=cad.Mount(wall=4.0))
cut = bd.Box(1000, 1000, 4000, align=(bd.Align.MAX, bd.Align.CENTER, bd.Align.CENTER))  # x < 0

fig = plt.figure(figsize=(16, 4.4))
gs = fig.add_gridspec(1, 3, width_ratios=[2.5, 1.35, 0.85], wspace=0.22)
ax = fig.add_subplot(gs[0])
render(ax, [(p - cut, (0.5, 0.52, 0.56), 1.0) for p in model.mount]
       + [(p - cut, (0.55, 0.75, 0.95), 0.45) for p in model.lenses],
       model.rays, view_matrix(22, -30), edges=[(p - cut, "0.15", 0.5) for p in model.lenses])
ax.set_title("CAD model and ray trace: Caldwell's KrF projection lens, NA 0.56")
ax_cad = ax


# --- wave field around the focus, with the rays ----------------------------

aberrated = lens.with_axial_shift(30, 31, 0.12).at_paraxial_focus()  # one element moved by 0.12 mm
x = 64*um/512*(np.arange(512) - 256)
zs = np.linspace(-20*um, 8*um, 225)
E0 = aberrated.psf(x, x, field=0.0, N=320)  # fine pupil sampling: the field repeats beyond 0.16 N wl/NA
S = rayleigh_sommerfeld_I_TF_planes(E0, x, x, zs, lens.wavelength)[0][:, 256, :]  # xz section
I = np.abs(S.T)**2
ax = fig.add_subplot(gs[1])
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


# --- aerial image of dense contact holes, ArF water immersion ---------------

sim = LithoSimulation(MaskLayout.contact_holes(130.0, 65.0), ThinMask.binary(),
                      Illumination.quasar(0.95, 0.7, polarization="TE"),
                      Projector(1.35, 193.0, n=1.437))
xs = np.linspace(-130, 130, 121)
ax = fig.add_subplot(gs[2])
plot_image(sim, xs, sim.image(xs, xs), xs, ax=ax, threshold=0.3, dose=sim.dose_to_size(threshold=0.3),
           colorbar=False)
ax.set_title("Aerial image, 65 nm contacts")
ax.set_xlabel("x [nm]")
ax.set_ylabel("y [nm]")

# put the title of the CAD panel (shrunk by its equal aspect) level with the others
fig.canvas.draw()
top = ax.get_position().y1
box = ax_cad.get_position()
ax_cad.title.set_y((top - box.y0)/box.height)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "readme_overview.png")
fig.savefig(out, dpi=110, bbox_inches="tight")
print("wrote", out)
