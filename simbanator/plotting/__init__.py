"""Figures: history plots, paper style, and particle rendering.

- ``figures``    paper style + saving, panel grids, labels, captions, axis spaces, robust limits, tracks, strips
- ``plots``      history and merger-track plots
- ``animation``  simple animations
- ``division``   view V2: the division picture (view_division + its draw_* pieces)
- ``gallery``    view V4: a gallery of chosen galaxies at chosen epochs (view_gallery, render_cell)
- ``movie``      one galaxy at every snapshot of its chain, as a GIF (render_frames, view_movie)
- ``ism_grid``   view V7: the ISM fractions against the cheap observables, a track per group (view_ism_grid)
- ``sequences``  view V6: the critical-point sequences of a division as a grid (view_sequence_grid)
- ``resolved``   view V3: a division in the resolved products (view_resolved + its draw_* pieces)
- ``radial``     view V9: dust and rotation across the annuli per side (view_radial: the age clock, the ladder, the profiles)
- ``feedback``   view V10: the feedback around the quenching event per side (view_feedback)
- ``ks_plane``   view V8: the quenched K-S tracks per column, binned into lines (the A_V test; view_ks_plane)
- ``rendering``  particle images (needs sphviewer, yt for some classes; loaded on first use)
"""
from .plots import HistoryPlots, plot_merger_rate_by_phase, plot_main_galaxy_track, plot_neighborhood_track
from .animation import create_animation
from .division import view_division
from .resolved import view_resolved, view_sequences, view_closeup
from .sequences import view_sequence_grid
from .ism_grid import view_ism_grid
from .ks_plane import view_ks_plane
from .radial import view_radial
from .feedback import view_feedback
from .quench_clock import view_quench_clock
from .gallery import view_gallery
from .movie import view_movie, render_frames
from .figures import *  # noqa: F401,F403  (the names listed in figures.__all__)
from .figures import __all__ as _figures_all

_LAZY = {n: "rendering" for n in ("ParticleProjectionRender", "plot_particle_projections", "RenderRGB",
                                    "SingleRender", "ReducedRender", "find_rot_ax", "rotation_matrices_from_angles",
                                    "get_normalized_image", "log_stretch", "apply_dust_screen", "gamma_correction",
                                    "make_camera", "render_image", "blend_gas_stars", "project_mass_weighted")}

def __getattr__(name):
    # Heavy modules load on first use, so importing this package stays light.
    sub = _LAZY.get(name)
    if sub is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    return getattr(importlib.import_module(f"{__name__}.{sub}"), name)

