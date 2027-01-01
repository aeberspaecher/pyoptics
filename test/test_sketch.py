#!/usr/bin/env python

"""Tests for the schematic drawings in pyoptics.sketch.

References
----------
E. Hecht, "Optics", 5th ed., Pearson (2017), section 5.2 (thin lenses).
"""

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyoptics import sketch


def test_paraxial_ray_focus():
    # a ray parallel to the axis crosses it in the back focal point, in both directions
    for direction in (1, -1):
        z, y = sketch.paraxial_ray([(0.0, 2.0)], -direction*1.0, 0.5, 0.0, direction*2.0)
        assert np.allclose(z, [-direction*1.0, 0.0, direction*2.0])
        assert abs(y[-1]) < 1e-12


def test_paraxial_ray_imaging():
    # thin lens equation: object at 3f is imaged at 1.5f with magnification -1/2
    f = 1.0
    for u in (-0.2, 0.0, 0.3):
        z, y = sketch.paraxial_ray([(0.0, f)], -3*f, 0.4, u, 1.5*f)
        assert np.isclose(y[-1], -0.2)
    # 4f system: point in the front focal plane is imaged inverted, unit magnification
    lenses = [(1.0, 1.0), (3.0, 1.0)]
    for u in (-0.3, 0.1):
        z, y = sketch.paraxial_ray(lenses, 0.0, 0.25, u, 4.0)
        assert len(z) == 4 and np.isclose(y[-1], -0.25)
    # lenses outside the traced range are ignored
    z, y = sketch.paraxial_ray(lenses, 0.0, 0.25, 0.0, 2.0)
    assert len(z) == 3


@pytest.mark.parametrize("draw", [
    sketch.koehler_microscope,
    lambda ax: sketch.koehler_microscope(ax, rays="imaging"),
    sketch.image_placement,
    sketch.energetic_telecentricity,
    sketch.edge_library_mask,
    sketch.carpet_cloak_map,
    sketch.pancake_states,
    sketch.twisted_beam,
    sketch.tolerance_chain,
    sketch.unrolled_solver,
    sketch.stage_metrology,
    sketch.dbo_target,
    sketch.surface_scatter_geometry,
    sketch.roughness_instruments,
    sketch.bandlimited_roughness,
    sketch.tip_dilation_geometry,
    sketch.profile_across_map,
    sketch.light_sheet_layout,
    sketch.ice_crystal_paths,
    sketch.abbe_4f,
    lambda ax: sketch.abbe_4f(ax, period_orders=3, blocked=(-1, 1)),
    sketch.phase_contrast_microscope,
    sketch.dic_microscope,
    sketch.confocal_microscope,
    sketch.fpm_microscope,
    sketch.twyman_green,
    sketch.fizeau_interferometer,
    sketch.fizeau_flat_test,
    lambda ax: sketch.fizeau_flat_test(ax, focus="reference"),
    lambda ax: sketch.fizeau_flat_test(ax, focus="both"),
    sketch.ripple_in_cavity,
    sketch.photothermal_cpi,
    sketch.cgh_null_test,
    lambda ax: sketch.cgh_null_test(ax, show="zones"),
    sketch.shack_hartmann_sensor,
    sketch.phase_diversity_setup,
    sketch.holography_setup,
    lambda ax: sketch.holography_setup(ax, microscope=True),
    sketch.fold_mirror,
    sketch.krf_illuminator,
    sketch.mla_illuminator,
    sketch.spatial_filter,
    lambda ax: sketch.spatial_filter(ax, pinhole=False),
    sketch.axicon_bessel,
    lambda ax: sketch.axicon_bessel(ax, obstacle=False),
    sketch.cubic_phase_airy,
    sketch.young_extended_source,
    sketch.vcz_setup,
    sketch.stellar_interferometer,
    sketch.michelson_interferometer,
    sketch.hbt_interferometer,
    sketch.vortex_interferometer,
    lambda ax: sketch.vortex_interferometer(ax, reference="spherical"),
    sketch.mode_converter,
    lambda ax: sketch.mode_converter(ax, images=(np.eye(8), np.ones((8, 8)))),
    sketch.wavefront_shaping_setup,
    lambda ax: sketch.wavefront_shaping_setup(ax, medium="slab"),
    lambda ax: sketch.wavefront_shaping_setup(ax, medium="fibre", feedback=False),
    lambda ax: sketch.wavefront_shaping_setup(ax, reference=True),
    sketch.optical_tweezers,
    sketch.ashkin_rays,
    lambda ax: sketch.ashkin_rays(ax, offset=(-0.6, 0.0)),
    lambda ax: sketch.ashkin_rays(ax, offset=(0.0, 0.6)),
    sketch.momentum_balance,
    sketch.lensless_camera,
    lambda ax: sketch.lensless_camera(ax, kind="coded"),
    lambda ax: sketch.lensless_camera(ax, kind="diffuser"),
    sketch.pulse_through_lens,
    lambda ax: sketch.pulse_through_lens(ax, achromat=True),
    sketch.pulse_front_tilt,
    lambda ax: sketch.pulse_front_tilt(ax, element="grating"),
    sketch.oct_setup,
    lambda ax: sketch.oct_setup(ax, kind="time"),
    sketch.twinkling_star,
    sketch.adaptive_optics_system,
    sketch.rainbow_observer,
    lambda ax: sketch.rainbow_observer(ax, sun_elevation=10.0),
    sketch.glory_aircraft,
    sketch.foucault_tester,
    lambda ax: sketch.foucault_tester(ax, test="wire"),
    lambda ax: sketch.foucault_tester(ax, test="ronchi"),
    sketch.schlieren_system,
    lambda ax: sketch.schlieren_system(ax, method="shadowgraph"),
    sketch.grin_rod_imaging,
    sketch.road_mirage,
    sketch.sim_microscope,
    sketch.sted_microscope,
    lambda ax: sketch.sted_microscope(ax, images=(np.ones((8, 8)), np.eye(8), np.eye(8))),
    sketch.approximation_map,
    sketch.sign_conventions,
    sketch.diffraction_geometry,
    sketch.eikonal_wavefronts,
    sketch.phase_space_portraits,
    sketch.liouville_lens,
    sketch.sine_herschel_conditions,
    lambda ax: sketch.sine_herschel_conditions(ax, "herschel"),
    sketch.burning_glass,
    lambda ax: sketch.burning_glass(ax, lens="ideal"),
    sketch.etendue_diffuser,
    sketch.light_pipe_images,
    sketch.cpc_edge_rays,
    lambda ax: sketch.cpc_edge_rays(ax, ray_angle=25.0),
    lambda ax: sketch.cpc_edge_rays(ax, truncation=2.0),
    lambda ax: sketch.cpc_edge_rays(ax, acceptance=30.0, n=1.5),
    sketch.cpc_skew_ray,
    sketch.cpc_secondary,
    sketch.koehler_critical,
    lambda ax: sketch.koehler_critical(ax, mode="critical"),
    sketch.fly_eye_homogenizer,
    lambda ax: sketch.fly_eye_homogenizer(ax, imaging=False, tilt=0.1),
    sketch.speckle_formation,
    lambda ax: sketch.speckle_diversity(ax, "polarization"),
    lambda ax: sketch.speckle_diversity(ax, "wavelength"),
    lambda ax: sketch.speckle_diversity(ax, "angle"),
    sketch.laser_projector,
    sketch.led_above_plane,
    lambda ax: sketch.led_above_plane(ax, n_leds=3, spacing=1.0, m=3.0),
    sketch.photometric_distance,
    lambda ax: sketch.led_collimator(ax, "lens"),
    lambda ax: sketch.led_collimator(ax, "reflector"),
    sketch.led_collimator,
    sketch.beam_shaping_ray_map,
    sketch.flattop_beam_shaper,
    sketch.freeform_projection,
    lambda ax: sketch.freeform_projection(ax, image=np.ones((8, 8))),
    sketch.bokeh_formation,
    sketch.spherical_aberration_bokeh,
    sketch.cats_eye_vignetting,
    sketch.rippled_asphere,
    sketch.apodized_lens,
    sketch.iris_diffraction,
    sketch.iris_spikes,
    lambda ax: sketch.iris_spikes(ax, 8),
    sketch.rounded_iris,
    sketch.iris_stop_down,
    sketch.sunstar_scene,
    sketch.ghost_reflections,
    sketch.ar_coating_layers,
    sketch.ghost_focus,
    sketch.flare_scene,
    sketch.pixel_sampling,
    sketch.bayer_cfa,
    sketch.olpf_plates,
    sketch.microlens_pixels,
    sketch.depth_of_field,
    sketch.defocus_and_diffraction,
    sketch.scheimpflug_hinge,
    sketch.dof_wedge,
    sketch.plenoptic_camera,
    sketch.subaperture_parallax,
    sketch.light_field_refocus,
    sketch.plenoptic_tradeoff,
    sketch.coronagraph_layout,
    lambda ax: sketch.coronagraph_layout(ax, mask="vortex", dm=True),
    lambda ax: sketch.telescope_layout(ax, "newtonian"),
    sketch.telescope_layout,
    lambda ax: sketch.telescope_layout(ax, "schmidt"),
    sketch.segment_phasing_layout,
    lambda ax: sketch.segment_phasing_layout(ax, "pr"),
    sketch.lensing_geometry,
    lambda ax: sketch.lensing_geometry(ax, ring=True),
    sketch.echelle_layout,
    lambda ax: sketch.echelle_layout(ax, kind="grooves"),
    sketch.adc_layout,
    lambda ax: sketch.adc_layout(ax, kind="refraction"),
    sketch.fresnel_interface,
    sketch.fresnel_zones,
    lambda ax: sketch.fresnel_zones(ax, n_zones=2),
    sketch.iso_caustic,
    sketch.tir_beam_shifts,
    sketch.high_na_focus,
    sketch.tilted_plane,
    sketch.wpm_slices,
    sketch.gaussian_beam,
    sketch.layer_stack,
    sketch.mask_models,
    sketch.fdtd_cell,
    lambda ax: sketch.fdtd_cell(ax, kind="scatterer"),
    lambda ax: sketch.tir_beam_shifts(ax, kind="ftir"),
    sketch.imaging_pupil,
    sketch.alternating_projections,
    lambda ax: sketch.alternating_projections(ax, kind="gs"),
    sketch.doe_beam_shaper,
    sketch.tie_planes,
    sketch.source_pupil_orders,
    sketch.shg_phase_matching,
    sketch.parametric_processes,
    sketch.kerr_self_focusing,
    sketch.dispersion_broadening,
    sketch.spm_chirp,
    sketch.otf_overlap,
    lambda ax: sketch.otf_overlap(ax, f=1.6),
    sketch.kretschmann,
    sketch.yee_grid,
    sketch.lithography_scanner,
    sketch.tcc_overlap,
    sketch.mask_3d,
    sketch.field_tracing_chain,
    sketch.propagation_operators,
    lambda ax: sketch.propagation_operators(ax, "fresnel"),
    lambda ax: sketch.propagation_operators(ax, "farfield"),
    lambda ax: sketch.propagation_operators(ax, "geometric"),
    sketch.ball_lens_handover,
    sketch.mach_zehnder_defect,
    sketch.lpia_principle,
    lambda ax: sketch.lpia_principle(ax, "tea"),
    sketch.lpia_output_plane,
    lambda ax: sketch.lpia_output_plane(ax, "input"),
    sketch.rod_lens_lpia_chain,
    sketch.plano_convex_orientation,
    lambda ax: sketch.plano_convex_orientation(ax, "back"),
    sketch.relief_grating_orders,
    lambda ax: sketch.relief_grating_orders(ax, "blazed"),
    sketch.babinet_split,
    sketch.diode_collimator,
    lambda ax: sketch.diode_collimator(ax, astigmatism=False),
    sketch.fibre_coupling,
    lambda ax: sketch.fibre_coupling(ax, lens="spherical"),
    sketch.fibre_types,
    sketch.fibre_acceptance,
    sketch.skew_ray_end_view,
    sketch.slab_transverse_resonance,
    sketch.dispersion_mechanisms,
    sketch.fibre_bragg_grating,
    sketch.fibre_link,
    sketch.resonator_unfolded,
    lambda ax: sketch.resonator_types(ax, "plane-parallel"),
    lambda ax: sketch.resonator_types(ax, "plane-concave"),
    sketch.resonator_types,
    lambda ax: sketch.resonator_types(ax, "concentric"),
    sketch.folded_resonator,
    lambda ax: sketch.folded_resonator(ax, theta=35),
    sketch.mode_decomposition,
    lambda ax: sketch.mode_decomposition(ax, "pulse"),
    sketch.multimode_fibre,
    sketch.led_behind_collimator,
    sketch.young_broadband,
    sketch.fox_li_unfolded,
    sketch.aperture_selection,
    sketch.thermal_lens_resonator,
    lambda ax: sketch.thermal_lens_resonator(ax, f=1.03),
    sketch.unstable_resonator,
])
def test_sketches_draw(draw):
    fig, ax = plt.subplots()
    draw(ax)
    assert len(ax.lines) + len(ax.patches) > 5
    assert ax.get_aspect() == 1.0
    plt.close(fig)


def test_resonator_sketch_mode_fits_mirrors():
    # the drawn eigenmode is that of abcd.eigenmode(), and its phase fronts
    # have the radii of the mirrors there
    from pyoptics import abcd
    L, wl = 2.0, 0.15
    for R1, R2 in sketch.RESONATORS.values():
        z0, z_R = sketch._two_mirror_mode(L, R1, R2, wl)
        M = abcd.compose(abcd.free_space(L), abcd.mirror(R2), abcd.free_space(L), abcd.mirror(R1))
        q = abcd.eigenmode(M)
        assert np.isclose(q, -z0 + 1j*z_R)
        for z, R in ((0.0, -R1), (L, R2)):
            dz = z - z0
            assert np.isclose(dz*(1 + (z_R/dz)**2), R) if np.isfinite(R) else abs(dz) < 1e-12


def test_fold_unfolds_light_pipe():
    # a ray in a light pipe of half width h stays inside and is mirrored at the walls
    h = 0.3
    y = np.linspace(-3, 3, 601)
    yf = sketch._fold(y, h)
    assert np.all(np.abs(yf) <= h + 1e-12)
    assert np.allclose(sketch._fold(np.array([0.1, 0.5, 0.7]), h), [0.1, 0.1, -0.1])


def test_cpc_wall_and_edge_rays():
    # the drawn CPC has a = a'/sin(theta), L = (a + a')/tan(theta), and the
    # edge rays reflected by the upper wall all meet the lower exit rim
    th = np.radians(20)
    z, y, a, L = sketch._cpc_wall(th, 1.0, n=4000)
    assert np.isclose(a, 1/np.sin(th)) and np.isclose(L, (a + 1)/np.tan(th))
    assert np.allclose([z[0], y[0], z[-1], y[-1]], [0, a, L, 1.0])
    up = np.c_[z, y]
    lo = np.c_[z, -y]
    d = np.array([np.cos(th), np.sin(th)])
    for y0 in np.linspace(0.2, 0.95, 5)*a:
        V, k = sketch._mirror_trace([0.0, y0], d, [up, lo], -1e-9, L)
        assert k == 1 and np.allclose(V[-1], [L, -1.0], atol=2e-3)
    # beyond the acceptance angle the rays turn back
    d = np.array([np.cos(1.3*th), np.sin(1.3*th)])
    V, k = sketch._mirror_trace([0.0, 0.0], d, [up, lo], -1e-9, L)
    assert V[-1, 0] < 1e-6


def test_hyperbolic_lens_is_stigmatic():
    a, f = 1.0, 1.0
    z_v = sketch._hyperbolic_lens(a, f)[2]
    for y0 in (0.1, 0.5, 0.95):
        V, e = sketch._lens_ray(y0, 0.0, a, f)
        y_f = V[-1, 1] + (z_v + f - V[-1, 0])/e[0]*e[1]
        assert abs(y_f) < 1e-9


def test_clip_x():
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    piece = sketch._clip_x(square, 0.0, 0.5)
    assert np.isclose(np.ptp(piece[:, 0]), 0.5) and np.isclose(np.ptp(piece[:, 1]), 2.0)
    assert len(sketch._clip_x(square, 2.0, 3.0)) == 0


def test_speckle_diversity_rejects_unknown_method():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        sketch.speckle_diversity(ax, "time")
    plt.close(fig)


def test_led_collimator_rejects_unknown_kind():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        sketch.led_collimator(ax, "tir")
    plt.close(fig)


def test_bokeh_formation_blur_disks():
    fig, ax = plt.subplots()
    sketch.bokeh_formation(ax)
    # two blur disks (background and foreground), the subject is sharp
    bars = [p for p in ax.patches if type(p).__name__ == "Rectangle" and p.get_alpha() == 0.85]
    assert len(bars) == 2
    plt.close(fig)


def test_text_scale_enlarges_labels_only_inside():
    sizes = []
    for factor in (1.0, 1.5, 1.0):
        fig, ax = plt.subplots()
        with sketch.text_scale(factor):
            sketch.fresnel_interface(ax, title="t")
        sizes.append(sorted(t.get_fontsize() for t in ax.texts))
        plt.close(fig)
    assert np.allclose(sizes[1], 1.5*np.array(sizes[0]))
    assert np.allclose(sizes[2], sizes[0])        # the factor does not leak out of the block


@pytest.mark.parametrize("draw, kinds", [
    (sketch.spectrometer_layout, ("czerny_turner", "prism_grating")),
    (sketch.fts_layout, ("michelson", "jacquinot")),
    (sketch.fabry_perot_layout, ("etalon", "lyot")),
    (sketch.absorption_layout, ("cell", "levels")),
    (sketch.imaging_spectrometer_layout, ("pushbroom", "offner", "cassi")),
])
def test_spectroscopy_sketches(draw, kinds):
    for kind in kinds:
        fig, ax = plt.subplots()
        draw(ax, kind, title=kind)
        assert ax.get_title() == kind and (ax.lines or ax.patches)
        plt.close(fig)
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        draw(ax, "unknown")
    plt.close(fig)


def test_prism_sketch_bends_blue_most():
    fig, ax = plt.subplots()
    sketch.spectrometer_layout(ax, "prism_grating")
    # the three exit rays of the prism: blue deviated most (lowest end point)
    ends = {}
    for line in ax.lines:
        c = line.get_color()
        z, y = line.get_data()
        if c in (sketch._SPECTRUM["blue"], sketch._SPECTRUM["red"]) and len(z) == 2 and z[0] < 4:
            ends.setdefault(c, []).append(y[-1])
    assert min(ends[sketch._SPECTRUM["blue"]]) < min(ends[sketch._SPECTRUM["red"]])
    plt.close(fig)


@pytest.mark.parametrize("draw, kinds", [
    (sketch.waveguide_combiner, ("side", "epe2d")),
    (sketch.volume_grating_layout, ("transmission", "reflection")),
    (sketch.hud_layout, ("layout", "double_image")),
    (sketch.manipulator_layout, ("freedoms", "centre", "leaf_spring", "bending", "plates", "alvarez")),
    (sketch.lens_mount_layout, ("bipods", "blades", "elastomer", "seats")),
])
def test_arvr_sketches(draw, kinds):
    for kind in kinds:
        fig, ax = plt.subplots()
        draw(ax, kind, title=kind)
        assert ax.get_title() == kind and (ax.lines or ax.patches)
        plt.close(fig)
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        draw(ax, "unknown")
    plt.close(fig)


def test_pancake_sketch():
    for ghost in (True, False):
        fig, ax = plt.subplots()
        sketch.pancake_lens(ax, ghost=ghost, title="p")
        assert ax.get_title() == "p" and ax.lines
        plt.close(fig)


@pytest.mark.parametrize("draw, kinds", [
    (sketch.lidar_layout, ("tof", "fmcw")),
    (sketch.beam_scanner, ("galvo", "polygon", "mems", "opa", "risley")),
    (sketch.scan_lens_layout, ("head", "ftheta", "telecentric", "two_mirrors")),
    (sketch.structured_light_layout, ("triangulation", "fringe", "dots")),
    (sketch.hybrid_lens_layout, ("refractive", "diffractive", "hybrid", "kinoform", "sweatt",
                                 "orders")),
    (sketch.litho_stochastics_layout, ("shot_noise", "roughness", "contacts", "flare",
                                       "focus_blur")),
    (sketch.multiconfig_layout, ("configurations", "jacobian", "overrides")),
    (sketch.mask_making_layout, ("process", "scattering", "corners", "chain", "alt_psm")),
])
def test_3d_sensing_sketches(draw, kinds):
    for kind in kinds:
        fig, ax = plt.subplots()
        draw(ax, kind, title=kind)
        assert ax.get_title() == kind and (ax.lines or ax.patches)
        plt.close(fig)
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        draw(ax, "unknown")
    plt.close(fig)


def test_metrology_sketches():
    for kind in ("csi", "ellipsometer", "scatterometry", "deflectometry", "pupil_polarimeter", "shearing"):
        fig, ax = plt.subplots()
        sketch.metrology_layout(ax, kind, title=kind)
        assert ax.get_title() == kind and (ax.lines or ax.patches)
        plt.close(fig)
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        sketch.metrology_layout(ax, "unknown")
    plt.close(fig)


def test_crystal_and_modulator_sketches():
    for draw, kinds in ((sketch.crystal_optics_layout, ("calcite", "glan_taylor", "wollaston", "isolator")),
                        (sketch.modulator_layout, ("pockels", "mzm", "lc_cell", "tn_cell", "aom", "aotf"))):
        for kind in kinds:
            fig, ax = plt.subplots()
            draw(ax, kind, title=kind)
            assert ax.get_title() == kind and (ax.lines or ax.patches)
            plt.close(fig)
        fig, ax = plt.subplots()
        with pytest.raises(ValueError):
            draw(ax, "unknown")
        plt.close(fig)


def test_thermal_lens_mode_matches_abcd():
    # the lens guide mode of the sketch is the abcd eigenmode of the round trip
    from pyoptics import abcd
    f, d, wl = 1.5, 2.0, 0.07
    z, w = sketch._lens_guide_mode(f, d, wl)
    M = abcd.compose(abcd.free_space(d), abcd.thin_lens(f), abcd.free_space(2*d),
                     abcd.thin_lens(f), abcd.free_space(d))
    assert w[0] == pytest.approx(abcd.beam_radius(abcd.eigenmode(M), wl), rel=1e-9)
    assert w[0] == pytest.approx(w[-1], rel=1e-9)          # symmetric resonator
    assert sketch._lens_guide_mode(0.9, d, wl) is None       # f < L/4: unstable
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        sketch.thermal_lens_resonator(ax, f=0.9)
    with pytest.raises(ValueError):
        sketch.mode_decomposition(ax, "coherent")
    plt.close(fig)


def test_eyepiece_and_binocular_sketches():
    for draw, kinds in ((sketch.eyepiece_layout, ("telescope", "reversed", "pupil")),
                        (sketch.binocular_layout, ("kepler", "porro", "roof"))):
        for kind in kinds:
            fig, ax = plt.subplots()
            draw(ax, kind, title=kind)
            assert ax.get_title() == kind and (ax.lines or ax.patches)
            plt.close(fig)
        fig, ax = plt.subplots()
        with pytest.raises(ValueError):
            draw(ax, "unknown")
        plt.close(fig)
