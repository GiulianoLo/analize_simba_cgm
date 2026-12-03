"""Everything along a galaxy's branch through time.

- ``links``       merger-tree links from star-particle IDs (every contributor; the default tree links)
- ``trees``       progenitor tracks (star-ID links, or the caesar merger trees with links="progen")
- ``mergers``     mergers from the star-ID links (starid_mergers, branch_mergers); the older companion search
- ``properties``  per-snapshot property histories (mass, gas, dust, H2, Z, ...)
- ``sfh``         star-formation histories: smoothing, archaeological / region SFHs, delayed-bq fits
- ``sfh_fsps``    FSPS-based SFH recovery (needs yt + fsps; import it explicitly)
- ``events``      quenching events (SFT / QT), THE critical points (critical_points / events_table) and clocks
- ``branches``    view V1: the branch pass (event reads, raw series, window statistics, event-clock tracks)
- ``division``    view V2: the division picture's numbers (fan, axis profile, event points, walked planes)
- ``feedback``    view V10: the feedback around the quenching event per side (event ladder, values at the events,
                  clock contrasts, the scorecard)
- ``quench_clock`` view V11: the groups of a division on the quench clock (fans with the galaxy spread, values at
                  the track end, KS tests, compositions, the plane track, the comparison sample)
- ``gallery``     view V4: a gallery's epochs (each chosen galaxy's (snap, index) per column, z = 0 descendants, pickers)
                  and a movie's frames (chain_frames: every snapshot of one galaxy's chain)
- ``environment`` G5 (Q1): halo membership, central / satellite, satellite ISM, parent halo, local overdensity along the
                  chains (product environment_histories), infall time, CGM proxies, SHMR residual, matched twins
- ``dust_ledger`` (Q1 Part 5, Q3 dust_origin): the post-QT dust budget per branch (reservoir / mergers / CGM / stars /
                  grain growth); import it as ``simbanator.histories.dust_ledger``
"""
from .trees import (caesar_read_progen, read_progen, progen_tree_file, main_progenitors, main_descendants,
                    load_anchor_history, progenitor_index_matrix, align_by_ids)
from .links import (galaxy_star_ids, starid_contributions, links_from_contributions, build_links, links_path,
                    write_links, read_links, progenitor_links, starid_floor, nonreciprocal,
                    SKIP_KMAX, skip_links, skip_path, write_skips, read_skips, main_progenitor_steps)
from .mergers import (Progenitor, Galaxy, process_galaxies_with_tracks, analyze_mergers, starid_mergers,
                      branch_mergers, MERGER_COLS)
from .properties import (HDF5BuildHistory, find_property_threshold_crossings_from_hdf5, safe_ratio, gas_oh12,
                         dust_to_metal_devis, time_derivative, trace_main_branches,
                         ANCHOR_HISTORY_COLUMNS, ANCHOR_END_SNAP, read_history_columns, ladder_missing,
                         anchor_histories, write_anchor_histories)
from .sfh import (smooth_resample_sfh, recent_sfr, sfr_delayed_bq, fit_delayed_bq,
                  build_mfrac_lookup, mfrac_of, archaeological_sfh, projected_region_sfh,
                  formed_mass_sfh, cumulative_ssfr, load_sfh_archive, sfh_archive_attrs, sfh_shape_stats)
from .events import (find_quenching_times, load_quenching_events, ssfr_track, quench_event, quench_records,
                     track_start, first_downward_crossing, values_at_rows, ratio_at_rows, regrid, log_track,
                     aligned_stack, binned_event_profile, EVENTS, critical_points, dedup_branches, events_table)
from .branches import (BRANCH_QUANTITIES, BRANCH_DEFAULTS, TRACKED, EPOCHS, derived_quantities, branch_pass,
                       read_at, window_stats, tracks, clock_grid, FEEDBACK)
from .division import (V2_QUANTITIES, V2_DEFAULTS, TQT_EDGES, split_groups, boot_point, division_fan, axis_profile,
                       event_points, plane_walk, rejuvenation_walk, division_summary)
from .feedback import (V10_EVENTS, V10_DEFAULTS, event_ladder, event_track, clock_contrast, bin_means,
                       side_contrasts)
from .quench_clock import (V11_DEFAULTS, V11_QUANTITIES, Z_COLUMNS, CLOCK_GRID, add_anchor_z, track_end,
                           column_masks, clock_fan, values_at, group_tests, composition, plane_track, control_values,
                           group_summary)
from .gallery import (GALLERY_STAGES, gallery_epochs, z0_descendants, formation_redshifts, windows, pick_pairs,
                      distinct_rows, chain_frames, chain_mergers, merger_rank, cutout_path, cutout_plan)
from .ks_epochs import HIST_KEYS as KS_HIST_KEYS, stage_epochs, postsft_rows
from .environment import (ENVIRONMENT_COLUMNS, HALO_COLUMNS, ENV_DEFAULTS, ENV_QUANTITIES, ENV_TRACKED,
                          snapshot_environment, environment_histories, write_environment_histories, env_quantities,
                          infall_time, cgm_masses, shmr_residual, matched_twins, attach_environment)

__all__ = [
    "KS_HIST_KEYS", "stage_epochs", "postsft_rows",
    "caesar_read_progen", "read_progen", "progen_tree_file", "main_progenitors", "main_descendants",
    "load_anchor_history", "progenitor_index_matrix", "align_by_ids",
    "galaxy_star_ids", "starid_contributions", "links_from_contributions", "build_links", "links_path",
    "write_links", "read_links", "progenitor_links", "starid_floor", "nonreciprocal",
    "SKIP_KMAX", "skip_links", "skip_path", "write_skips", "read_skips", "main_progenitor_steps",
    "Progenitor", "Galaxy", "process_galaxies_with_tracks", "analyze_mergers", "starid_mergers",
    "branch_mergers", "MERGER_COLS",
    "HDF5BuildHistory", "find_property_threshold_crossings_from_hdf5", "safe_ratio", "gas_oh12",
    "dust_to_metal_devis", "time_derivative", "trace_main_branches",
    "ANCHOR_HISTORY_COLUMNS", "ANCHOR_END_SNAP", "read_history_columns", "ladder_missing", "anchor_histories",
    "write_anchor_histories",
    "smooth_resample_sfh", "recent_sfr", "sfr_delayed_bq", "fit_delayed_bq",
    "build_mfrac_lookup", "mfrac_of", "archaeological_sfh", "projected_region_sfh",
    "formed_mass_sfh", "cumulative_ssfr", "load_sfh_archive", "sfh_archive_attrs", "sfh_shape_stats",
    "find_quenching_times", "load_quenching_events", "ssfr_track", "quench_event", "quench_records",
    "track_start", "first_downward_crossing", "values_at_rows", "ratio_at_rows", "regrid", "log_track",
    "aligned_stack", "binned_event_profile", "EVENTS", "critical_points", "dedup_branches", "events_table",
    "BRANCH_QUANTITIES", "BRANCH_DEFAULTS", "TRACKED", "EPOCHS", "derived_quantities", "branch_pass",
    "read_at", "window_stats", "tracks", "clock_grid", "FEEDBACK",
    "V10_EVENTS", "V10_DEFAULTS", "event_ladder", "event_track", "clock_contrast", "bin_means", "side_contrasts",
    "V2_QUANTITIES", "V2_DEFAULTS", "TQT_EDGES", "split_groups", "boot_point", "division_fan", "axis_profile",
    "event_points", "plane_walk", "rejuvenation_walk", "division_summary",
    "GALLERY_STAGES", "gallery_epochs", "z0_descendants", "formation_redshifts", "windows", "pick_pairs",
    "distinct_rows", "chain_frames", "chain_mergers", "merger_rank", "cutout_path", "cutout_plan",
    "ENVIRONMENT_COLUMNS", "HALO_COLUMNS", "ENV_DEFAULTS", "ENV_QUANTITIES", "ENV_TRACKED", "snapshot_environment",
    "environment_histories", "write_environment_histories", "env_quantities", "infall_time", "cgm_masses",
    "shmr_residual", "matched_twins", "attach_environment",
]
