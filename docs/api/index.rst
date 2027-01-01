API reference
=============

All modules of pyoptics, grouped by topic. Each page starts with the module
docstring, followed by summary tables and the full documentation of every
public class and function. Names in docstrings refer to the conventions in
:doc:`../conventions`.

Propagation
-----------

.. autosummary::
   :toctree: generated

   pyoptics.propagators
   pyoptics.diffraction_integrals
   pyoptics.gratings
   pyoptics.tilted
   pyoptics.analytic_phase
   pyoptics.fieldtrace
   pyoptics.source_modes
   pyoptics.wpm
   pyoptics.fft

Rigorous electromagnetics (FDTD and FDFD)
-----------------------------------------

.. autosummary::
   :toctree: generated

   pyoptics.fdtd
   pyoptics.fdtd.grid
   pyoptics.fdtd.geometry
   pyoptics.fdtd.media
   pyoptics.fdtd.boundaries
   pyoptics.fdtd.sources
   pyoptics.fdtd.monitors
   pyoptics.fdtd.modes
   pyoptics.fdtd.analysis
   pyoptics.fdtd.periodic
   pyoptics.fdtd.simulation
   pyoptics.fdtd.storage
   pyoptics.fdtd.plot
   pyoptics.fdfd
   pyoptics.fdfd.solver
   pyoptics.fdfd.radiation
   pyoptics.fdfd.phase_space

Beams, modes and paraxial optics
--------------------------------

.. autosummary::
   :toctree: generated

   pyoptics.beams
   pyoptics.beam_quality
   pyoptics.modes
   pyoptics.vortices
   pyoptics.ince
   pyoptics.ultrafast
   pyoptics.pulse_measurement
   pyoptics.abcd

Fibre optics and optical communication
--------------------------------------

.. autosummary::
   :toctree: generated

   pyoptics.fibres
   pyoptics.fibrecomm
   pyoptics.optical_comms
   pyoptics.slab_waveguides

Imaging and ray tracing
-----------------------

.. autosummary::
   :toctree: generated

   pyoptics.imaging
   pyoptics.fourier_optics
   pyoptics.analytical
   pyoptics.bases
   pyoptics.vectorial_imaging
   pyoptics.microscopy
   pyoptics.microscope_optics
   pyoptics.fluorescence
   pyoptics.lightsheet
   pyoptics.tweezers
   pyoptics.tissue
   pyoptics.lensless
   pyoptics.superresolution
   pyoptics.schlieren
   pyoptics.raytrace
   pyoptics.stops
   pyoptics.lens_catalog
   pyoptics.cad
   pyoptics.lens_files
   pyoptics.fifth_order
   pyoptics.nsrt
   pyoptics.bsdf
   pyoptics.surface_scatter
   pyoptics.roughness
   pyoptics.raywave
   pyoptics.billiard
   pyoptics.grin
   pyoptics.cloak
   pyoptics.metalens
   pyoptics.fresnel
   pyoptics.illumination
   pyoptics.radiometry
   pyoptics.speckle
   pyoptics.freeform
   pyoptics.polishing
   pyoptics.displacement
   pyoptics.overlay
   pyoptics.photography
   pyoptics.sensor
   pyoptics.restoration
   pyoptics.lens_correction
   pyoptics.lightfield
   pyoptics.delano
   pyoptics.achromats
   pyoptics.predesign
   pyoptics.sms
   pyoptics.lens_optimization
   pyoptics.merit
   pyoptics.ray_derivatives
   pyoptics.path_derivatives
   pyoptics.lens_mounts
   pyoptics.manipulators
   pyoptics.lens_landscape
   pyoptics.off_axis
   pyoptics.nodal
   pyoptics.scan_lenses
   pyoptics.fisheye
   pyoptics.tolerancing
   pyoptics.specs
   pyoptics.thermal
   pyoptics.glasses
   pyoptics.qaspheres
   pyoptics.phone_lens
   pyoptics.zoom
   pyoptics.spectacles
   pyoptics.eyepieces
   pyoptics.visual_optics
   pyoptics.prisms
   pyoptics.arvr

Lithography
-----------

.. autosummary::
   :toctree: generated

   pyoptics.litho
   pyoptics.litho.illumination
   pyoptics.litho.mask
   pyoptics.litho.wafer
   pyoptics.litho.imaging
   pyoptics.litho.metrics
   pyoptics.litho.lens
   pyoptics.litho.budget
   pyoptics.litho.heating
   pyoptics.litho.element_heating
   pyoptics.litho.hopkins
   pyoptics.litho.resist
   pyoptics.litho.resist3d
   pyoptics.litho.rcwa
   pyoptics.litho.rcwa2d
   pyoptics.litho.multilevel
   pyoptics.litho.quasi_rigorous
   pyoptics.litho.topography
   pyoptics.litho.mask_making
   pyoptics.litho.multipatterning
   pyoptics.litho.proximity
   pyoptics.litho.euv
   pyoptics.litho.jones_pupil
   pyoptics.litho.source_opt
   pyoptics.litho.opc
   pyoptics.litho.pvband
   pyoptics.litho.ilt
   pyoptics.litho.stochastics
   pyoptics.litho.flare
   pyoptics.litho.focus_blur
   pyoptics.litho.fdtd_mask
   pyoptics.litho.illuminator
   pyoptics.litho.plot

Interfaces, thin films and polarization
---------------------------------------

.. autosummary::
   :toctree: generated

   pyoptics.interfaces
   pyoptics.thin_films
   pyoptics.coatings
   pyoptics.dipole_emission
   pyoptics.materials
   pyoptics.optical_constants
   pyoptics.polarization
   pyoptics.polarization.jones
   pyoptics.polarization.mueller

Atmospheric optics, astronomy, spectroscopy and colour
------------------------------------------------------

.. autosummary::
   :toctree: generated

   pyoptics.rainbow
   pyoptics.mie
   pyoptics.halos
   pyoptics.colour
   pyoptics.turbulence
   pyoptics.coronagraph
   pyoptics.telescopes
   pyoptics.segmented
   pyoptics.lensing
   pyoptics.echelle
   pyoptics.spectrometers
   pyoptics.spectroscopy
   pyoptics.adc

Measurement and phase retrieval
-------------------------------

.. autosummary::
   :toctree: generated

   pyoptics.interferometry
   pyoptics.cgh
   pyoptics.coherence
   pyoptics.two_beam
   pyoptics.oct
   pyoptics.holography
   pyoptics.unwrap
   pyoptics.phase_retrieval
   pyoptics.shack_hartmann
   pyoptics.shearing
   pyoptics.polarimetry
   pyoptics.TIE
   pyoptics.ifta
   pyoptics.wavefront_shaping
   pyoptics.processing

3D sensing and LiDAR
--------------------

.. autosummary::
   :toctree: generated

   pyoptics.lidar
   pyoptics.structured_light

Motion and rotation
-------------------

.. autosummary::
   :toctree: generated

   pyoptics.gyroscopes
   pyoptics.laser_doppler

Metrology of glass, lenses and systems
--------------------------------------

.. autosummary::
   :toctree: generated

   pyoptics.glass_testing
   pyoptics.centring
   pyoptics.mtf_bench
   pyoptics.uncertainty

Surface and thin-film metrology
-------------------------------

.. autosummary::
   :toctree: generated

   pyoptics.csi
   pyoptics.lci
   pyoptics.chromatic_confocal
   pyoptics.absolute_testing
   pyoptics.profilometry
   pyoptics.surface_defects
   pyoptics.photothermal
   pyoptics.ellipsometry
   pyoptics.spectrophotometry
   pyoptics.scatterometry
   pyoptics.deflectometry

Crystal optics and light modulators
-----------------------------------

.. autosummary::
   :toctree: generated

   pyoptics.crystals
   pyoptics.electrooptics
   pyoptics.liquid_crystals
   pyoptics.acoustooptics

Lasers
------

.. autosummary::
   :toctree: generated

   pyoptics.lasers
   pyoptics.resonators
   pyoptics.frequency_combs

Nonlinear optics
----------------

.. autosummary::
   :toctree: generated

   pyoptics.nonlinear
   pyoptics.splitstep

Detectors, photon statistics and quantum optics
-----------------------------------------------

.. autosummary::
   :toctree: generated

   pyoptics.detectors
   pyoptics.quantum_states
   pyoptics.multiphoton
   pyoptics.qkd

Utilities
---------

.. autosummary::
   :toctree: generated

   pyoptics.utils
   pyoptics.geometry
   pyoptics.polygons
   pyoptics.masks
   pyoptics.interpolator
   pyoptics.plot_tools
   pyoptics.sketch
