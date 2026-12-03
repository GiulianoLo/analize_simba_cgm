# simbanator

A Python toolkit for analysing SIMBA cosmological simulations, and the analysis built on it: the cold gas and dust
of quenched galaxies (QGs) in the m100n1024, m50n512 (+ feedback variants) and m25n512 boxes.

- `simbanator/`: the library, organised by task (io, histories, agn, particles, rt, photometry, obs, selection, stats,
  plotting). It covers caesar catalogues, star-ID merger trees, branch histories and critical points, particle cutouts,
  powderday RT, CIGALE fits and the plots.
- `projects/`: the notebooks, one folder per science question plus `pipeline/` (the shared products) and `visuals/`
  (see [Projects](#projects) and `projects/README.md`).
- `docs/products.md`: every shared product, who makes it, what it is built from, and the run order (generated from
  `simbanator/io/registry.py`). `docs/conventions.md`: units, frames, members, apertures, the event clock, AGN
  states, merger trees, divisions, knobs.

---

## Installation

```bash
# Editable install — recommended for active development on the cluster
git clone https://github.com/GiulianoLo/analize_simba_cgm.git
cd analize_simba_cgm
pip install -e .

# SED modelling (requires hyperion + caesar)
pip install -e ".[sed]"

# All optional features (yt, sphviewer, fsps, svo_filters)
pip install -e ".[full]"
```

> **Cluster note:** always use `pip install -e .` so source changes are picked up immediately.  
> `pip install .` copies files to site-packages and will serve stale code after edits.  
> If you hit import errors pointing to a wrong version, add this cell at the top of your notebook:
> ```python
> import sys; sys.path.insert(0, '/path/to/analize_simba_cgm')
> ```

> **Heavy dependencies** (`yt`, `caesar`, `py-sphviewer`) are easiest to install via conda.  
> Install them in your conda environment first, then `pip install -e .` for the rest.
> `environment.yml` describes the cluster kernel (`pd39`; note: it has no `statsmodels`).

---

## Quick start

```python
import simbanator as sb

# Register a simulation once per machine (writes config/simulations.json)
sb.add_simulation(
    "cis100",
    data_dir    = "/mnt/share/simbas/SIMBA_100",
    catalog_dir = "/mnt/share/simbas/SIMBA_100/Groups",
    file_format = "m100n1024_{snap:03d}.hdf5",
)

# Then use from any script or notebook
sim = sb.Simulation("cis100")
out = sb.OutputPaths(sim.name)   # output/cis100/<task>/ created on first access
```

---

## Projects

The notebooks, grouped by the question they answer (`projects/README.md` has the rules; each folder's README lists its
notebooks, what they read and what they write; every knob is in the folder's `params.toml`).

| folder | notebooks | question |
|---|---|---|
| `pipeline/` | `catalogue`, `m25_selection`, `m25_particles`, `m25_rt`, `m25_cigale`, `m25_reduced`, `boxcomp_plan`, `rt_campaign`; cluster jobs in `jobs/` | the shared products: catalogue rows, links, histories, critical points, samples, particle files, RT, CIGALE |
| `q1_environment/` | `environment` | environment and assembly history of the selected galaxies |
| `q2_scaling/` | `scaling`, `m25_resolved` | scaling relations between stellar and ISM properties at the critical points |
| `q3_agn_mergers/` | `feedback`, `nox`, `dust_origin` | AGN activity and mergers vs the post-quenching cold gas and dust |
| `q4_dgr_split/` | `the_split`, `origin`, `paper_figures` | what separates the high-DGR from the low-DGR QGs (the peel) and where it comes from |
| `q5_observable/` | `kinematic_selection`, `observer`, `box_comparison`, `number_counts`, `analogues_almac11` | an observable that makes that classification |
| `q6_radial_av/` | `av_test`, `red_cores`, `analogues_av` | radial A_V: do redder centres mean a higher DGR |
| `visuals/` | `gallery`, `galaxy_movie`, `qg_pair_movies`, `multiscale_figure` | renders, galleries, movies |

Run order: the products first, in the order of `docs/products.md` (cluster jobs are submitted from the repository
root, `sbatch projects/pipeline/jobs/submit_<x>.sh ...`; `projects/pipeline/README.md` has the m25 chain step by step),
then any project notebook. Notebooks pass results to each other only through registered products
(`simbanator.io.products`): a missing one raises, naming its producer.

---

## Package layout

```
simbanator/
├── io/                   # I/O: simulation handles, paths, the visible config, tables, catalogues
│   ├── simba.py          # Simulation – path resolution, Caesar/snapshot loading
│   ├── paths.py          # OutputPaths; repo_root / output_dir / data_file: locations from the package (or the
│   │                     #   config's "paths" section), never the working directory
│   ├── config.py         # config/simulations.json read/write helpers (see config/README.md)
│   ├── catalogs.py       # caesar catalogues read with h5py (no caesar): read_galaxy_columns (dicts/ or flat,
│   │                     #   index= subset, NaN for gaps), dataset, parent_halo_columns, sim_attributes,
│   │                     #   catalog_path / file_prefix (from the config); nearest_snapshot, z_tag,
│   │                     #   time_redshift_maps, softening_pkpc; findsatellites (caesar search)
│   ├── products.py       # the shared products: path / require (a missing file names its producer) / read,
│   │                     #   dependents; stamp / provenance / check (git, version, conventions -> ok / stale /
│   │                     #   unstamped / missing); table() -> docs/products.md; need, read_frame, read_selection
│   ├── params.py         # the projects' knob files (G8): load(project, section) = projects/<p>/params.toml
│   │                     #   [common] + [section] (printed; common=False = the section alone), read / sections / params_file; "None" -> None
│   ├── registry.py       # PRODUCTS (path template, producer, depends_on, params, known staleness) + CONVENTIONS
│   │                     #   (keep_zero, smooth_window, require_accretion, frame, h2_recipe, tree_links)
│   │                     #   + TREE_LINKS_BY_BOX / tree_links_for(box): progen for cis50 / cis50nox (no
│   │                     #   particle files on the cluster), starid_skip (star-ID links + skip links) elsewhere
│   ├── qc.py             # hdf5_status: ok / missing / no-perm / empty / no-keys / no:<grp> / corrupt:<Err>
│   ├── sysinfo.py        # print_ram_usage
│   └── tables.py         # as_str (explicit byte decoding: no silent '== "AGN"' failures), read_table (decodes
│                         #   every byte column at read time), write_table (temp file + rename: atomic, gvfs-safe),
│                         #   float_column, to_frame (native byte order), align_to_rows, galaxy_keys, tagged_path;
│                         #   convert_hdf5_fits – Caesar HDF5 → FITS (legacy)
├── histories/            # everything along a galaxy's branch through time
│   ├── links.py          # star-ID merger-tree links (the default, registry.tree_links_for(box)):
│   │                     #   galaxy_star_ids (an empty early catalogue = 0 galaxies), starid_contributions,
│   │                     #   build_links, write_links / read_links (product starid_links), progenitor_links
│   │                     #   (starid | progen), starid_floor (lowest snapshot a star-ID walk reaches; m25: 19)
│   │                     #   nonreciprocal (main progenitor whose main descendant is another galaxy)
│   │                     #   skip links (links='starid_skip'): skip_links (a non-reciprocal step matched 2..kmax
│   │                     #   snapshots back, reciprocal over the gap; k=-1 born here), write_skips / read_skips
│   │                     #   (product starid_skip_links), main_progenitor_steps (the walk's step + skips)
│   ├── continuity.py     # QC of the links: trace_posvel (branches with pos / vel / r_half), step_residuals
│   │                     #   (each step vs the displacement its velocity predicts, periodic), continuity_table
│   │                     #   (jumps = resid > max(floor, k r_half) AND |dlog M*| >= 0.3; same mass = off-track;
│   │                     #   breaks = massive chains that stop)
│   ├── trees.py          # caesar_read_progen, read_progen – merger-tree track FITS
│   │                     #   main_progenitors / main_descendants (links="starid" default, or "progen":
│   │                     #   caesar tree_data / progen_links sidecar),
│   │                     #   load_anchor_history, progenitor_index_matrix, align_by_ids
│   ├── mergers.py        # Progenitor, Galaxy, process_galaxies_with_tracks,
│   │                     #   analyze_mergers – companion detection & classification
│   │                     #   Units: positions Mpc/h, r_half kpc/h, masses M☉
│   │                     #   starid_mergers / branch_mergers – mergers from the star-ID links (every
│   │                     #   contributor whose stars end in the galaxy; mu at the satellite's peak mass
│   │                     #   over its OWN past; kind "fragment" = a clump split off the galaxy itself)
│   ├── properties.py     # HDF5BuildHistory – property histories from Caesar catalogs
│   │                     #   trace_main_branches (one pass over the snapshots, each catalogue read once),
│   │                     #   G4 anchor histories: anchor_histories (main branches on the star-ID links, or
│   │                     #   links="progen"), write_anchor_histories (one group snapNNN per anchor),
│   │                     #   read_history_columns (comoving radii -> physical), ladder_missing,
│   │                     #   ANCHOR_HISTORY_COLUMNS (masses, BH, Z, age + kappa / R50 / N on the same chain,
│   │                     #   and cat_idx = the chain's catalogue index), ANCHOR_END_SNAP,
│   │                     #   safe_ratio, gas_oh12, dust_to_metal_devis (De Vis+19), time_derivative
│   ├── sfh_fsps.py       # compute_sfh, bin_sfh, load_sfh_file – FSPS SFHs
│   ├── sfh.py            # smooth_resample_sfh, recent_sfr – de-burst snapshot-cadence
│   │                     #   SFR tracks (Gaussian kernel + uniform resample);
│   │                     #   sfr_delayed_bq, fit_delayed_bq – CIGALE sfhdelayedbq
│   │                     #   form + bounded fit (shared by 7b′ and aperture truth);
│   │                     #   build_mfrac_lookup/mfrac_of – powderday-consistent FSPS
│   │                     #   surviving-mass fraction (linear-Z snap, cached .npz);
│   │                     #   archaeological_sfh – formed-mass SFH on a fixed 0→t_obs
│   │                     #   grid (linear in weights: disjoint subsets sum exactly);
│   │                     #   projected_region_sfh – SFH of r_in<R≤r_out along a
│   │                     #   sightline (Hyperion aperture geometry, nstar_min skip)
│   │                     #   formed_mass_sfh (unsmoothed), cumulative_ssfr, load_sfh_archive,
│   │                     #   sfh_archive_attrs, sfh_shape_stats
│   ├── events.py         # find_quenching_times, load_quenching_events. SFT = crossing below 1/t,
│   │                     #   QT = the next crossing below 0.2/t, with the persistence rule.
│   │                     #   smooth_window DEFAULT 3 -> 1 (2026-09-02): a 3-snapshot boxcar on log sSFR is
│   │                     #   ~0.2 Gyr at SIMBA's cadence — the fast-quenching timescale — and it merged the
│   │                     #   fast quenchers into the slow mode (log10(tau_q/t_H) unimodal, BIC(1)-BIC(2)
│   │                     #   = -14 in m100n1024; at 1 it is bimodal, +693, trough -1.68). sSFR = 0 samples
│   │                     #   are not measurable: callers drop them (ssfr_track keep_zero=False; bimodality kept).
│   │                     #   Pass smooth_window=3 to reproduce products built before that date.
│   │                     #   ssfr_track / quench_event / quench_records (keep_zero=False default drops SFR = 0
│   │                     #   snapshots: not measurable; True keeps them), track_start,
│   │                     #   first_downward_crossing, values_at_rows, ratio_at_rows, regrid, log_track,
│   │                     #   aligned_stack, binned_event_profile
│   │                     #   THE CRITICAL POINTS (G3, one recipe = starburst_vs_aging Part 1): EVENTS (key ->
│   │                     #   column + definition: first / acc / ign / big / gate / jet / x1 / sft / qt / anc),
│   │                     #   critical_points (one anchor block -> one row per branch, Gyr, + broken-chain flag
│   │                     #   and the de-duplication fingerprint), dedup_branches (latest anchor per galaxy,
│   │                     #   apply after selecting), events_table (a whole anchor-histories file)
│   ├── ks_epochs.py      # stage_epochs: the KS critical epochs (STAGES_KS, build_stage_records) of the m25 RT sample
│   │                     #   on the anchor_histories chains (gx = cat_idx; agn_ign / jet_on = G3 t_ign / t_jet),
│   │                     #   postsft_rows: every branch snapshot from t_SFT - pre to the anchor (ks_tracks Parts 1, 2b)
│   ├── branches.py       # VIEW V1, the branch pass (starburst_vs_aging Part 1): branch_pass(box, sample) ->
│   │                     #   (F one row per branch: critical_points events + every TRACKED quantity at each
│   │                     #   EPOCH + burst diagnostics + dedup; R the raw series), derived_quantities
│   │                     #   (BRANCH_QUANTITIES), window_stats (the _pk/_mn/_w0/_w1/_dw window + C, on
│   │                     #   request), tracks (a quantity on an event clock), clock_grid, read_at; FEEDBACK
│   │                     #   (wjet, xcoup, lfgas, lfedd, lmdot, lmbh: V10's quantities)
│   └── division.py       # VIEW V2, the division picture's numbers (dusty_qgs_kappa_selection Part 6) on (F, R)
│                         #   and a caller's label column: division_fan, axis_profile, event_points, plane_walk,
│                         #   rejuvenation_walk, division_summary, split_groups, V2_QUANTITIES (drawn by
│                         #   plotting.division.view_division)
│   ├── feedback.py       # VIEW V10, the feedback around the event (powderday_flux Part 2d) per side: event_ladder,
│   │                     #   event_track (values at the critical points), clock_contrast, side_contrasts, bin_means
│   ├── quench_clock.py   # VIEW V11, a division's groups on the quench clock (ks_tracks Part 5 + paper_figures Part 2):
│   │                     #   add_anchor_z, track_end, column_masks, clock_fan (galaxy spread), values_at, group_tests
│   │                     #   (KS), composition, plane_track, control_values (comparison sample), group_summary
│   ├── gallery.py        # VIEW V4, a gallery's epochs (starburst_vs_aging Part 8): gallery_epochs (each chosen
│   │                     #   galaxy's (snap, cat_idx) per column on its own chain, collisions stepped forward),
│   │                     #   z0_descendants, formation_redshifts, pickers windows / pick_pairs / distinct_rows,
│   │                     #   cutout_path / cutout_plan (drawn by plotting.gallery.view_gallery); chain_frames =
│   │                     #   a movie's frames (every indexed snapshot of one chain, events tagged; plotting.movie);
│   │                     #   descendant_chains = its forward leg, anchor -> z0 on the z0 descendant's main branch;
│   │                     #   chain_mergers (a chain's major / minor mergers, star-ID links) + merger_rank (the
│   │                     #   sample by mergers per chain: galaxy_movie's GALAXIES = "mergers")
│   ├── environment.py    # G5 (Q1, residual_dust Part 8 + §7b + V.9): snapshot_environment (one catalogue: central /
│   │                     #   satellite, members + satellite ISM, parent halo, d_cen/R200c, 1+delta, Sigma_N on the
│   │                     #   catalogue's periodic box), environment_histories / write_environment_histories (the
│   │                     #   product on the anchor-histories chains), attach_environment (onto the branch pass, at
│   │                     #   the events, + t_infall / dlmh_<event>), env_quantities, infall_time, cgm_masses,
│   │                     #   shmr_residual, matched_twins; ENVIRONMENT_COLUMNS, ENV_QUANTITIES, ENV_DEFAULTS
│   ├── dust_ledger.py    # the post-QT dust budget per branch (Q1 environment Part 5, Q3 dust_origin): reservoir /
│   │                     #   mergers / CGM / stars / grain growth; env_raw, satellite_mass, formed_mass, budget,
│   │                     #   branch_mergers_table, ledger_rows (rows at the anchor + at t_QT + dt); CHANNELS
├── agn/                  # BH accretion and SIMBA's feedback modes (one module): JET_LOGMBH / JET_FEDD /
│                         #   XRAY_FGAS_MAX / W_FULL / MDOT_PER_MBH; eddington_ratio, mdot_from_fedd,
│                         #   bolometric_luminosity; jet_weight (require_accretion= / missing_bh= : the two
│                         #   conventions the notebooks used), xray_coupling (x_coup; gate= is the knob),
│                         #   xray_mode, agn_states (xray / choked / radiative / dormant + diagnostics),
│                         #   catalogue_agn_state; ignition_time, threshold_onset, relative_onset_time,
│                         #   onset_category, pre/post_event_mean; integrate_window, exposure_integrals
│                         #   (e_x, e_jet, t_gaspoor, f_x, r_x, ...), bh_window_metrics; bh_dataset_path,
│                         #   read_bh_history, build_bh_history
├── particles/            # radial and resolved analysis of particle files (incl. the K-S code: ks / kinematics /
│                         #   grains / profiles)
│   ├── cutouts.py        # extract_particles – per-galaxy/halo/aperture HDF5 subsets
│   │                     #   cutout_path, read_cutout, read_star_formation, reduced_path, load_reduced,
│   │                     #   reduced_has, parse_reduced_name, header_units, code_to_kpc/msun, write_extraction_plan,
│   │                     #   write_reduced_plan / read_reduced_plan (the build_reduced_particles_job plan files)
│   ├── profiles.py       # radial_profile – surface-density / mean radial profiles
│   │                     #   reduced-file Σ(R) of gas components / phases / stars, Σ and mass in apertures,
│   │                     #   temperature profile, member_radii, half_mass_radius, enclosed_radii,
│   │                     #   radius_from_curve_of_growth, annulus_surface_densities, the profile cache
│   ├── kinematics.py     # kappa_rot (Sales+12 K_rot/K), measure_zone_kinematics, KIN_ZONES, the isotropic
│   │                     #   null: KAPPA_ISO, kappa_sigma_iso (0.385/sqrt N), kappa_significance
│   ├── ks.py             # apertures, HE_FACTOR, sfr_window, measure_ks, ks_columns, ks_region,
│   │                     #   select_tracks, measure_files, sf_law_depletion_time_gyr
│   ├── resolved.py       # VIEW V3, a division in the m25 resolved products (dusty_qgs Part 7, agn_states
│   │                     #   Part 23 merged): annulus_table, radial_profiles, beam_match (the two-tier ALMA-C11
│   │                     #   rule), ks_table (+ core lsig_dust), ks_walk, ks_tail, ks_offsets, burst_contrast,
│   │                     #   label_map (labels keyed on anchor snap + gal_id; drawn by plotting.resolved)
│   │                     #   + VIEW V5 (starburst Part 7): zone_stages (core / outskirt per critical point, shared with
│   │                     #   V6), stage_sequences, almac11_bands, ks_regions
│   │                     #   + VIEW V6 (paper_figures Part 5): sequence_grid, interval_changes, kappa_age_tracks
│   │                     #   (any two splits: lines x columns)
│   │                     #   + VIEW V8 (paper_figures Part 3, the A_V test): ks_sample, value_bins, ks_panel_keys,
│   │                     #   ks_stage_medians, column_tests; ks_regions(censored="floor") = the K-S notebook's rule
│   │                     #   + VIEW V9 (paper_figures Part 4, the annuli): anchor_values, age_tracks (D),
│   │                     #   zone_ladder (E: zones + per-galaxy contrast), radial_profiles(boot_order=) (F)
│   ├── frames.py         # shrink_center, principal_axes, rotate_to_frame,
│   │                     #   sightline_unit_vectors, projected_radius (image-plane R)
│   │                     #   face_on_R / reduced_radius (pos @ evecs: the axes are the COLUMNS), select_gas,
│   │                     #   spin_unit
│   └── grains.py         # Z_to_OH12, Dust_to_Metal; gas_components (caesar H2 split, the 2026-08-27 recipe;
│                         #   H2_RECIPE stamp), nh_from_density, gas_temperature (the job recipes),
│                         #   growth_timescale, stellar_dust_budget, weighted/number_fraction,
│                         #   measure_zone_budget, nfw_concentration, nfw_vesc_kms
├── rt/                   # radiative transfer with powderday
│   ├── __init__.py       # MASTERS_DIR; MakeSED and friends load on first use (caesar + hyperion)
│   ├── masters/          # powderday parameter masters: parameters_master{,-nodust,-agn,-agn-nenkova,-nenkova-i30/60/90}.py
│   │                     #   + parameters_model.py (the arms of the RT campaigns)
│   ├── outputs.py        # tree layout (rtout_path, tree_rtout_path), sed_is_complete (Peeled SEDs are written
│   │                     #   last), log_phase, rt_census, source_types, count_bh_particles, parse_master,
│   │                     #   staged_master_values, check_bh_field_names, read_rt_sed (hyperion inside; aperture=,
│   │                     #   sightline=), on_log_grid, stack_seds, sed_to_flux_density, dust_opacity, grid_centres
│   ├── spectra.py        # G6, mock spectra of star particles (omega_feasibility lines.py + spectra.py, knobs as
│   │                     #   parameters, SPECTRA_DEFAULTS): particle_numbers, grid_pattern / grid_metallicity /
│   │                     #   grid_logU / check_grid_oh, particle_lines, galaxy_spectrum (continuum + young-star
│   │                     #   lines, C/N rescaled), measure (M_UV, beta, EW0, xi_ion, Balmer jump, blending), render,
│   │                     #   observed_frame, calzetti_k, diagnostics (PyNeb ne / Te / O/H / C/O / N/O / SFR(Ha)),
│   │                     #   icf_c, grid_nodes_test, calibrate_icf_c, ha_calibration (Synthesizer / PyNeb inside)
│   ├── makesed.py        # MakeSED – Powderday setup + flux extraction (needs hyperion)
│   │                     #   extract_flux_* take aperture= (Hyperion SED aperture index) and
│   │                     #   uncertainties= (MC errors → <filter>_err); list_sed_apertures QC;
│   │                     #   read_selection_centers – Stage-1 selection h5 → RT-grid centres
│   ├── campaign.py       # VIEW R1, an RT campaign (almac11_rt + cis100_rt_agn + m25_rt + multiscale §4):
│   │                     #   arm(name, tag, who=, stage=, reuse=) on ARM_PRESETS; preflight (powderday front end,
│   │                     #   BH field names, masters vs expect, CLUMPY / Hopkins round trip, arm homogeneity,
│   │                     #   snapshots + PartType5); verify_bh_cutouts; plan_runs -> Plan (done / reused / to_run /
│   │                     #   pending; .write = reuse or source map, .cost); stage_arms; verify_staged;
│   │                     #   submit_commands; Campaign = the same with the settings bound; write_keys / read_keys
│   │                     #   = the rt_keys product (a free-standing RT set: rt_campaign CAMPAIGN = galaxies)
│   └── masters/          # powderday parameter masters + cosmology_setup_all_{cluster.cis,local.pc39}.sh;
│                         #   MakeSED resolves a bare paramf name here (simbanator.rt.MASTERS_DIR):
│                         #   parameters_master.py / parameters_master-nodust.py / parameters_master-agn.py / parameters_master-agn-nenkova.py
│                         #   parameters_master-nenkova-i90.py / -i60.py / -i30.py
│                         #   SED_APERTURE_NAP/MIN_KPC/MAX_KPC – multi-aperture SEDs
│                         #   (read by the powderday patch documented in
│                         #    powderday_flux_quenched_m25.ipynb; stock powderday ignores them)
│                         #   -agn: dust_on + BH_SED=True (Hopkins+2007, BH_var=False;
│                         #    needs PartType5 in the Stage-0 cutouts)
│                         #   -agn-nenkova: as -agn but CLUMPY i=90 torus, 4 sightlines
│                         #    (provenance of the CEERS dusty_simdust_chab_agn_nenkova tree)
│                         #   -nenkova-i{90,60,30}: almac11 torus-inclination arms — CLUMPY
│                         #    i=90/60/30, SINGLE sightline THETA=[0] (findx=0 only); staged
│                         #    by analogues_specphot_almac11_rt.ipynb into
│                         #    output/cis100/sed_almac11/{dust_on,dust_off,nenkova_i90,i60,i30}
│                         #    (selection tables/maps in output/cis100/almac11_specphot/)
├── photometry/           # photometry from the RT SEDs and SED fitting with CIGALE
│   ├── __init__.py       # filters + attenuation eager; flux_extraction and friends load on first use (hyperion)
│   ├── attenuation.py    # av_from_pair, attenuation_curve, av_in_window, bolometric_from_nulnu,
│   │                     #   nulnu_to_fnu_factor, fnu_to_nulnu, mbb_flux_mjy, anchor_av, attenuation_table
│   ├── fluxes.py         # flux_extraction, get_svo_filters – SED → photometry
│   │                     #   flux_unc= propagates an SED uncertainty → mJy_err / mag_err
│   │                     #   annular_flux_table – F(<r_out)−F(<r_in) between two
│   │                     #   cumulative-aperture flux tables (non-positive → NaN)
│   │                     #   attenuation_mag – A_λ = −2.5 log10(F_on/F_off), NaN-safe
│   │                     #   dust_luminosity – L_dust [W] of a raw powderday SED
│   │                     #   (∫νLν dlnν beyond 3 µm; optional dust_on−dust_off)
│   ├── cigale.py         # write_sfhfromfile_multi, nearest_metallicity_node (from the notebooks);
│   │                     #   CIGALE 2025.0 end-to-end: write_cigale_input (flux table →
│   │                     #   data_file, DB band names incl. Subaru Suprime-Cam — SVO
│   │                     #   broad g/r/i/z map to CIGALE g+/r+/i+/z+),
│   │                     #   stack_cigale_inputs/parse_stacked_id (many catalogs → ONE
│   │                     #   data_file, ids re-keyed '<id>__<tag>': pcigale builds its
│   │                     #   model grid once per RUN and shares it across sources, so
│   │                     #   every SED sharing a pinned grid is a row, not a run;
│   │                     #   absent bands filled NaN, not the 0.0 FITS mask fill),
│   │                     #   prepare_run
│   │                     #   (pcigale.ini/.spec,
│   │                     #   replaces init+genconf; genconf-style docs as ini comments;
│   │                     #   fit_bands= manual fitted-band list, '<band>'/'<band>_err'
│   │                     #   mix ok — errors auto-paired, unselected bands predicted),
│   │                     #   MODULE_REGISTRY (configobj types per module: sfhdelayed(bq),
│   │                     #   sfhfromfile, bc03, nebular, dustatt_modified_CF00, dl2014,
│   │                     #   skirtor2016 — AGN torus, goes after the dust-emission module;
│   │                     #   free fracAGN incl. 0 for a no-AGN null test — restframe_
│   │                     #   parameters, redshifting),
│   │                     #   describe_run (module/param/variable reminder, full or compact),
│   │                     #   check/run/read_results/plot_seds wrappers, compare_results
│   │                     #   (truth vs bayes.*: per-galaxy print, offset/NMAD stats,
│   │                     #   one-to-one panels → <run_dir>/out/simba_vs_cigale.fits+.png),
│   │                     #   plot_parameter_priors (per gridded param: fitted distribution
│   │                     #   vs prior nodes + extend/refine/trim advice → param_priors.*),
│   │                     #   write_slurm_array (SLURM array over prepared run dirs; one task
│   │                     #   per dir by default, runs_per_task=N/max_array_tasks=M bundle a
│   │                     #   slice per task for thousands of small per-object runs — each run
│   │                     #   in its own subshell so one failure does not abort the slice;
│   │                     #   default re-fits with CIGALE-native timestamped out/ backups,
│   │                     #   skip_if_done=True for cheap resubmits),
│   │                     #   collect_results (vstack every <run_dir>/out/results.fits into
│   │                     #   one table + id_map= extra columns from the run name, broadcast
│   │                     #   over however many rows a run holds; missing/empty/truncated
│   │                     #   runs counted in .meta, never raised),
│   │                     #   validate_sfh_file (sfhfromfile contract: time from 0 in strict
│   │                     #   1 Myr steps, and the all-zero column that normalise=True turns
│   │                     #   into an all-NaN results.fits; called from prepare_run),
│   │                     #   write_sfhfromfile (smoothed SFH → run_dir/sfh.fits on the
│   │                     #   strict 1 Myr grid; shift_myr drops the OLDEST Myr so the
│   │                     #   recent end survives the age cap; refuses all-zero columns),
│   │                     #   pin_umin (dl2014 umin node whose emissivity matches a known
│   │                     #   L_dust/M_dust — anchors the fitted dust.mass to a truth
│   │                     #   value; returns node, target ε, offset_dex),
│   │                     #   grid_options/nearest_option/split_by_metallicity (per-galaxy
│   │                     #   metallicity priors: snap SIMBA Z to the strict CIGALE grids
│   │                     #   in log space, one sub-catalog+run per bc03 node),
│   │                     #   optical_only_run (clone a prepared run dir into its decoupled
│   │                     #   optical-only twin: no dl2014, IR bands unfitted but still
│   │                     #   predicted — the L_abs side of the energy-balance test),
│   │                     #   find_pcigale (executable from the dedicated conda env),
│   │                     #   sanitize_input_errors (abs() legacy negative errors in place),
│   │                     #   nmad (robust sigma).
│   │                     #   No simbanator imports — loadable standalone in a CIGALE env.
│   ├── dl2014_fit.py     # standalone Draine & Li (2014) fit of the IR residual (free
│   │                     #   normalization, no energy balance): subtracts the optical-only
│   │                     #   run's bayes.<band> stellar continuum, fits L_dust analytically
│   │                     #   per (qpah, umin, gamma) → <run_dir>/out/dl2014_results.fits.
│   │                     #   emissivity_table + --emissivity-out CLI export the DL2014
│   │                     #   ε(qpah, umin, gamma) [W/kg] table cigale.pin_umin consumes.
│   │                     #   Run under the CIGALE env python (needs pcigale.data).
│   └── filters.py        # download_svo_filters – fetch filter curves from SVO
├── obs/                  # comparative data: RELATIONS (K98, B08, RK19) + RELATIONS_EXTRA (VERTICO), relation,
│                         #   relation_y (shift_dex= for an IMF), IMF_TO_CHABRIER, tdep_ms_gyr (Tacconi+18);
│                         #   draw_relation, draw_ks_relations, overlay_ks_observations, draw_observed_points;
│                         #   read_cigale_best_model, read_observed_photometry; mahalanobis_cloud / _d2
│   └── analogues.py      # VIEW A1 compute: CEERS_BANDS / ALMAC11_BEST_BANDS, observed_sed, almac11_logmdust;
│                         #   tree / map / dict_resolver + sed_reader (cached, any sightline); stack_group (rest
│                         #   frame, mass rescale, per-sightline curves), sed_ratio, group_summary, av_of_pair,
│                         #   lbol_only_class, analogue_census
├── selection/            # M25_RULE + quenched_sample (mask + individual cuts), anchor_sample (view V1: the
│                         #   rule + mass / z / age cuts, anchor columns, the dust label), dust_label, dusty_from_av,
│                         #   mass_bins, sf_controls, ism_columns (V7: fdust / fh2 / fgas / ssfr / re / sig_e).
│   ├── peel.py           # THE selection of the dusty / dust-poor QGs (Q4, starburst_vs_aging Part 1b): peel, PEEL_DEFAULTS;
│   │                     #   projects read its result through the peel_labels product, never by re-running it
│   ├── rt_sample.py      # rt_sample: the m25 RT selection (powderday_selection) on anchor_histories + critical_points
│                         #   + the catalogue SF controls (continuous AGN columns only, no AGN class); window_mean, sf_pool
│   └── analogues.py      # analogues of observed targets in a (log M*, age) box (the RT campaigns): caesar_arrays,
│                         #   select_analogues (widening + L_bol-only fallback), analogue_union / write_union (rt_union.fits)
├── stats/                # statistics used across projects (one module, plain arrays, seeds for bootstraps):
│                         #   mw_auc, auc_rank, stratified_auc, cell_rank / auc_within_cells, auc_per_column, fdr_bh,
│                         #   cramers_v(_corrected), fisher_2x2; spearman, partial_spearman, partial_corr, theil_sen_ci;
│                         #   wilson (clamped to contain p), beta_interval; bootstrap_median, group_medians,
│                         #   grouped_bootstrap_median, cluster_bootstrap, median_band, running_median (keys= for a
│                         #   galaxy bootstrap), running_quantile, binned_median, binned_stats, log_band_with_floor,
│                         #   median_iqr, jackknife; weighted_quantile, time_weighted_mean, terciles, ridge_residual;
│                         #   scaled_kde, kde_dip, n_modes, critical_bandwidth, silverman_test, kde_levels;
│                         #   kaplan_meier, km_quantiles, log_rank
├── plotting/             # history plots, paper style, particle rendering
│   ├── __init__.py       # plots + figures eager; rendering classes load on first use (sphviewer, yt)
│   ├── figures.py        # PAPER_RC + paper_style(), save_figure (png+pdf), figure_path (prefix router),
│   │                     #   apply_font_floor, panel_grid / equalise_rows (common row limits + first-column frame),
│   │                     #   panel_letter, panel_label, zone_frame, quiet_legend, scalebar, caption_lines,
│   │                     #   wrap_caption, to/from_plot_space, robust_limits, clipped_limits, draw_track,
│   │                     #   stage_medians, draw_median_track, significance_strip, count_histogram_behind,
│   │                     #   kde_contour_or_scatter, ks_axes
│   ├── plots.py          # HistoryPlots – generic multi-panel history figure
│   │                     # plot_merger_rate_by_phase – bar chart of mergers by phase
│   │                     # plot_main_galaxy_track – single-galaxy trajectory (unwrapped)
│   │                     # plot_neighborhood_track – track + nearby galaxies + merger events
│   │                     # plot_all_galaxy_tracks – all galaxy tracks overlaid (unwrapped)
│   │                     #   All track plots: positions in Mpc/h, radius param in Mpc/h
│   ├── animation.py      # create_animation – GIF from x/y frame sequence
│   ├── division.py       # VIEW V2: view_division(runs, label, axis=, cut=, by=) – Fig 1 per box (the fan on
│   │                     #   t - t_QT + the quantity vs the division's axis), Figs 2-3 per box (the sides at the
│   │                     #   critical points, the walked dust-gas plane, the rejuvenation test); draw_* pieces
│   ├── feedback.py       # VIEW V10: view_feedback(runs, label, a=, b=) – per box the event ladder + the feedback
│   │                     #   tracks with the values at the critical points and the a-vs-b strip; the scorecard
│   ├── analogues.py      # VIEW A1: view_analogues(targets, analogues, observed, read, grid=, figures=, twins=,
│   │                     #   av_pair=) – one survey's sanity / SED stacks vs CIGALE / dust / A_V figures (per-target
│   │                     #   panels for few targets, one strip for many); draw_sed_panel / _group_strip / _target_strip
│   ├── quench_clock.py   # VIEW V11: view_quench_clock(runs, label, figures=, by=, controls=) – per box the figures
│   │                     #   timing / agn / dust / kinematics / extent (rows = panels, columns = anchor-z ranges);
│   │                     #   prepare, draw_* pieces, KS_REGIONS (Part 5's names / colours)
│   ├── gallery.py        # VIEW V4: view_gallery(rows, epochs, reduced_dir) – the caller's galaxies x columns from
│   │                     #   the reduced cutouts: the composite + one map per field (streamlines, R50 circle, ISM
│   │                     #   edge), every panel alone + tables (singles); render_cell, grid_white_points
│   ├── movie.py          # a galaxy's movie (agn_feedback_view §9 made efficient): render_frames (reduced cutouts,
│   │                     #   ONE orientation = the spin of frame_at, fields rgb / gallery maps / vr = radial_velocity,
│   │                     #   one row per view of spos: face-on / edge-on) + movie_scales (one colour scale per field
│   │                     #   over frames and views) + view_movie (GIF / mp4, timeline strip, mergers marked)
│   │                     #   + find_ffmpeg (ffmpeg off the kernel PATH: knob, env bin/, imageio-ffmpeg)
│   ├── resolved.py       # VIEW V3: view_resolved(labels, label, box=, F=, R=) – (A) the radial anatomy per
│   │                     #   annulus + SF controls, (B) the K-S plane with the beam-matched tracks, the tail and
│   │                     #   ALMA-C11, (C) printed offsets / tau_q / burst; draw_profile, draw_ks_walk
│   │                     #   + VIEW V5: view_closeup = view_sequences (draw_sequences) + view_resolved with
│   │                     #   galaxy_tracks / faint / regions
│   ├── ism_grid.py       # VIEW V7: view_ism_grid(groups, refs, obs) – M_dust/M* and M_H2 (M_gas)/M* against age,
│   │                     #   Sigma_e, sSFR: a running median per group, references dotted, the observed QGs by A_V,
│   │                     #   obs - track offsets; ISM_AXES, ISM_GRID, ism_track
│   ├── ks_plane.py       # VIEW V8: view_ks_plane(K, columns, lines= | values=) – the quenched K-S tracks per column,
│   │                     #   one median track per line (value bins: the same edges in every column) + the value
│   │                     #   ECDF row, split_min (small columns unsplit), regions vs ALMA-C11; draw_ks_tracks
│   ├── radial.py         # VIEW V9: view_radial(labels, label, box) – D (dust vs the annulus age), E (core /
│   │                     #   outskirt / 10-32 kpc ladder), F (the annuli, per mass sample); draw_age_tracks, draw_ladder
│   ├── sequences.py      # VIEW V6: view_sequence_grid(K, lines, columns) – A (kappa vs zone age), B (three
│   │                     #   sequence figures + the elapsed-time row), C (paired interval changes); draw_seq_panel
│   └── rendering.py      # ParticleProjectionRender, RenderRGB, SingleRender – from a snapshot;
│                         #   make_camera, render_image, blend_gas_stars, project_mass_weighted (from the notebooks);
│                         #   ReducedRender – from a reduced cutout; frame="H2_L" (2026-09-04) orients faceon /
│                         #   edgeon on the member H2 angular momentum inside frame_rmax (set_frame,
│                         #   angular_momentum), "stellar" = the stored inertia frame; tests/test_rendering_frame.py
│                         #   (yt + caesar + py-sphviewer; the yt/caesar imports are optional and
│                         #    the snapshot classes raise a clear error when they are absent)
│                         # ReducedRender – the same maps, RGB composites and mass-weighted gas
│                         #   VELOCITY FIELD from a reduced particle cutout (build_reduced_
│                         #   particles_job.py): needs only py-sphviewer + h5py, so a grid of many
│                         #   galaxies x epochs is cheap. .sigma_map (calibrated to Msun/kpc^2),
│                         #   .weighted_map ('vlos', 'temp', ...), .velocity_field -> streamplot,
│                         #   .rgb (RenderRGB's recipe), .totals, .from_epoch / .epoch_path.
│                         #   pos @ evecs frame: faceon = cols (0,1), edgeon = (0,2); every map is
│                         #   image[y,x] for imshow(..., extent, origin='lower')
└── data/                 # bundled reference data
    └── snap_z_maps/      # bundled snapshot → redshift tables per simulation box
```

The old import paths (`simbanator.analysis.*`, `simbanator.sed.*`, `simbanator.utils.*`,
`simbanator.visualization.*`, `simbanator.data.convert`) and `ks_tracks_lib.py` were removed in step 8
(2026-12-02); import from the task modules above.

Repository root (`simbanator/` above; the notebooks in `projects/`; `config/` = the visible machine config;
`docs/` = products, conventions, the restructure record; `tools/` = `docs/build_products_md.py`, the restructure
builders, the process map; `tests/` = the test suite; `obs_data/` = observed tables):

```
├── projects/                       # the notebooks by question (see Projects above; projects/README.md)
│   └── pipeline/jobs/              # the cluster jobs (moved from the root 2026-12-01): submit FROM THE REPOSITORY
│                                   #   ROOT (sbatch projects/pipeline/jobs/submit_<x>.sh ...: logs/ and relative plan
│                                   #   paths resolve there); every *.py puts the repo root first on sys.path, so a
│                                   #   job uses the simbanator beside it (staging copies included)
│       ├── build_profiles_job.py           # SLURM worker: fixed-binning Σ profiles from a shared plan;
│       │                                   #   the physics comes from simbanator.particles.grains
│       │                                   #   (gas_components = caesar HI/H2 split, H2 = 0.76·m·fH2 with
│       │                                   #   n_H ≥ 0.13 cut, HI = 0.76·m·min(nh, 1−fH2), stamped H2_RECIPE
│       │                                   #   — fixed 2026-08-27; nh_from_density, gas_temperature); keeps
│       │                                   #   the snapshot readers the reduced job shares (_to_kpc, _to_msun,
│       │                                   #   _detect, _components, _halo_of, _XH)
│       ├── build_reduced_particles_job.py  # SLURM worker: lean 100 kpc reduced particle files (ISM+CGM);
│       │                                   #   files carry attr h2_recipe; a stale/absent stamp gets
│       │                                   #   m_HI/m_H2 recomputed on the next run (backfill path)
│       │                                   #   star fields m_star/member/tform (tform = formation scale
│       │                                   #   factor, added 2026-08-27; older files are backfilled);
│       │                                   #   `vel` (n,3) km/s peculiar = Velocities x sqrt(a) in BOTH
│       │                                   #   groups (added 2026-08-28 for the per-zone kappa_rot of
│       │                                   #   the KS notebook; re-running a plan's sbatch backfills it)
│       │                                   #   `nh` [cm^-3] per gas particle (added 2026-09-02, the caesar
│       │                                   #   recipe of simbanator.particles.grains.nh_from_density, so rho = nh m_p / 0.76):
│       │                                   #   the density behind the THERMAL SPUTTERING timescale
│       │                                   #   tau_sp = 0.17 Gyr (a/0.1um)(1e-27/rho)[(2e6/T)^2.5 + 1] that
│       │                                   #   agn_states_dusty_vs_pure Part 19 measures per particle - the
│       │                                   #   files already carried temp, this was the missing ingredient;
│       │                                   #   backfills like the others (one snapshot column, no geometry)
│       │                                   #   Batched snapshot I/O: _catalog_pass (per-galaxy candidate
│       │                                   #   lists, halo-cached), _gather (slab-streamed reads at the
│       │                                   #   sorted union of indices; skips unneeded slabs), _Ctx (lazy
│       │                                   #   per-snapshot column store serving galaxies from memory).
│       │                                   #   Extensible field producers backfill new fields from the
│       │                                   #   stored idx without redoing geometry; datasets are lzf.
│       │                                   #   Env: DUST_PLAN, REDUCED_RMAX_KPC, REDUCED_PREFIX,
│       │                                   #        REDUCED_OVERWRITE, REDUCED_GATHER_MB
│       ├── submit_reduced_particles.sh     # sbatch wrapper (array over snapshots; plan = 1st script arg
│       │                                   #   or DUST_PLAN env, per anchor). Every submit_*.sh runs from
│       │                                   #   the directory sbatch was called in (the repo root:
│       │                                   #   sbatch projects/pipeline/jobs/submit_<x>.sh ...) and finds
│       │                                   #   conda under $CONDA_BASE (default ~/miniconda3)
│       ├── submit_starid_links.sh          # sbatch wrapper: sbatch .../jobs/submit_starid_links.sh <sim> (4-task array)
│       ├── build_starid_links_job.py       # star-ID tree links of one run -> output/<sim>/starid_links/
│       │                                   #   links_<snap>.hdf5 (h5py + numpy, runs locally too; resumable)
│       ├── submit_anchor_histories.sh      # sbatch wrapper: sbatch .../jobs/submit_anchor_histories.sh <box> [--links progen ...]
│       ├── build_anchor_histories_job.py   # the anchor histories of one box (G4; product anchor_histories; replaces
│       │                                   #   paper_ism_prediction_boxes Part 6a's build): main branches on the star-ID
│       │                                   #   links -> output/box_resolution/histories/anchor_histories_<box>.hdf5;
│       │                                   #   sample = the m25 quenched rule on the catalogue cache, or --galaxies csv
│       ├── submit_environment_histories.sh # sbatch wrapper: sbatch .../jobs/submit_environment_histories.sh <box> [--anchors ..]
│       ├── build_environment_histories_job.py # the environment on the anchor-histories chains of one box (G5; product
│       │                                   #   environment_histories): central / satellite, satellites, parent halo,
│       │                                   #   1+delta, Sigma_N -> output/box_resolution/histories/environment_histories_<box>.hdf5
│       ├── submit_starid_skip_links.sh    # sbatch wrapper: sbatch .../jobs/submit_starid_skip_links.sh <sim> (4-task array)
│       ├── build_starid_skip_links_job.py # skip links over the non-reciprocal star-ID main links of one run ->
│       │                                   #   output/<sim>/starid_links/skip_<snap>.hdf5 (resumable)
│       ├── submit_nonreciprocal_links.sh   # sbatch wrapper: sbatch .../jobs/submit_nonreciprocal_links.sh <box> [--mmin 1e8 ...]
│       ├── count_nonreciprocal_links_job.py # how many star-ID main links are non-reciprocal (satellite blended into its
│       │                                   #   host), per snapshot / redshift / central-satellite, and per anchor chain
│       │                                   #   (vs the continuity jumps) -> nonreciprocal_<box>_{snaps,chains}.csv
│       ├── plot_volume_tracks.py           # every galaxy in a sphere at one snapshot, followed back on each kind of links
│       │                                   #   (one row per kind): projected tracks + a coordinate vs time; link jumps in
│       │                                   #   orange with x, major mergers circled -> output/<box>/plots/galaxy_tracks/
│       ├── plot_galaxy_track.py            # one galaxy + its satellites (halo members at the anchor + what merged in)
│       │                                   #   across redshift: projected comoving tracks + distance vs time, link jumps
│       │                                   #   marked (QC of the links) -> output/<box>/plots/galaxy_tracks/
│       ├── submit_branch_continuity.sh     # sbatch wrapper: sbatch .../jobs/submit_branch_continuity.sh <box> [--links starid ...]
│       ├── check_branch_continuity_job.py  # spatial-continuity QC of a box's anchor histories on every kind of links it
│       │                                   #   has -> continuity_<box>_<links>_{chains,jumps}.csv + summary (product
│       │                                   #   branch_continuity)
│       ├── submit_critical_points.sh       # sbatch wrapper: sbatch .../jobs/submit_critical_points.sh <box> [--gate 0.6 ...]
│       ├── build_critical_points_job.py    # THE critical-points table of one box (G3; product critical_points) from
│       │                                   #   its anchor histories -> output/box_resolution/events/
│       │                                   #   critical_points_<box>.csv (stamped); also runs locally (--hist / --out)
│       ├── submit_find_progen_m25.sh       # sbatch wrapper (4-task array over disjoint sidecar ranges)
│       ├── find_progen_m25_job.py          # one-time cluster job: merger-tree links for the SIMBA_25
│       │                                   #   catalogs (they ship WITHOUT tree_data, unlike cis50/100).
│       │                                   #   The share is file-level read-only -> progen_finder(save=
│       │                                   #   False) + sidecar files output/cis25/progen_links/*.hdf5
│       │                                   #   ((ngal,2) progen_galaxy_star; readers fall back via
│       │                                   #   progen_tree_file). Needs both snapshots of each pair
│       │                                   #   (slist indices -> particle IDs); resumable per sidecar
├── peel_collage_kinms_model.py     # LOCAL, kinms-env: rebuilds the KinMS best-fit model cube of an ALMA-C11
│                                   #   source from the fitted table (Dynamics/kinms_out/<id>_out.fits; the
│                                   #   fitter set up as in kinms.ipynb: trim_32 cubelet, spectral_trim 25-89,
│                                   #   the skySampler clouds, nrings = the V_i rows) and writes the data + model
│                                   #   moment maps on the fitter's grid (x East, y North, 0.14"/pix), the beam,
│                                   #   the fitted centre / Vsys / inc / PA (receding side), the ring V's with an
│                                   #   `ring_ok` flag (rings beyond the clouds sit at the prior ceiling) ->
│                                   #   output/peel_collage/<id>_kinms_model.npz.  The fit is NOT redone.
├── peel_collage_hc3.py             # LOCAL, base env: the "peel" collage — a square N-up E-left field (--ext 16 kpc
│                                   #   half-size) cut into three 120° slices meeting at the fitted kinematic
│                                   #   centre, the SAME field through three lenses: JWST = the pure Lupton RGB of
│                                   #   the DJA NIRCam F115W/F277W/F444W cutouts (the 60" ones of Cycle 5/Data/
│                                   #   cutouts made by imaging_v1/cutouts.py, else the 20" Nextcloud dja ones;
│                                   #   core-normalised, --obs-gamma; no contours; hc3 has NO MIRI coverage —
│                                   #   F770W masked in COSMOS-Web, every F770W cutout a "no cutout found" stub,
│                                   #   also on the workstation), ALMA =
│                                   #   the KinMS best-fit model velocity field as it comes out of the model cube
│                                   #   (nothing convolved or smoothed beyond KinMS's own beam; a 5 %-of-peak
│                                   #   moment-0 mask, thin iso-velocity lines, --vel-contours 0 removes them),
│                                   #   SIMBA = the source's rank-1 companion (agn_states_companions.csv of
│                                   #   agn_states_dusty_vs_pure Part 27; its reduced cutout, local mirror or the
│                                   #   cluster mount) seen from the observed line of sight (Part 27's _view27 on
│                                   #   the --frame disc frame, default dust_L; i/PA from the table or --inc kin;
│                                   #   turned by 180° about the LOS so its receding side matches the KinMS PA)
│                                   #   as its log Sigma_dust SURFACE DENSITY with the dust-weighted gas flow as
│                                   #   streamlines coloured by v_LOS on the same RdBu scale as the ALMA slice.
│                                   #   --renderer sphviewer (default when it imports) = simbanator's own
│                                   #   ReducedRender (rendering.py loaded standalone, no yt) on the imposed frame
│                                   #   (set_evecs): the notebooks' sigma_map / velocity_field / weighted_map;
│                                   #   py-sphviewer comes from the cluster pd39 env's py_sphviewer + pykdtree
│                                   #   eggs (py3.9 x86_64) put on sys.path from output/peel_collage/
│                                   #   _sphviewer_egg/ (copied 2026-09-07) or from the cluster mount;
│                                   #   --renderer splat = own Gaussian kernels (sigma = --kernel 0.3 x the
│                                   #   --knn-th neighbour distance, signed weights kept).  Annotations are
│                                   #   outreach-style (the THESIS COVER): "Optical+mid-IR observations",
│                                   #   "Dynamics", "Cosmological simulations" WRAPPED around the galaxy, letter
│                                   #   by letter along a ring outside the fade ellipse (--label-r, --label-size,
│                                   #   --label-angles; upright, reading left to right), one kpc bar on the JWST
│                                   #   slice's own sky, plain seams — no title, colour bars, beam or
│                                   #   contours on the image.  --page white (default): the sky fades into a
│                                   #   white page outside an ELLIPSE hugging the galaxy (--fade-a 16.5 kpc along
│                                   #   the source's PA, --fade-q 0.52; fully white from --fade-r1 1.3 x it), the
│                                   #   frame is cropped to that ellipse's bounding box (landscape; --no-crop =
│                                   #   the square --ext field), black text, seams white on the sky / black on
│                                   #   the page — little ink to print; --page black = the all-black version.
│                                   #   --rot sets the seams
│                                   #   (105 = JWST holds the
│                                   #   whole East half, ALMA below with both velocity signs, SIMBA upper-right),
│                                   #   --tag names a variant -> output/peel_collage/peel_collage_<id>[tag].{png,
│                                   #   pdf} + _layers.png (the three layers uncut, the alignment check).
├── obs_data/almac11/               # observed tables the cluster notebooks read (ks_table.csv: KS
│                                   #   placement; almac11_gas_dust.csv: dust / CO detections + fiducial
│                                   #   CIGALE age, M*, M_dust, logDGR; age_sersic_sigma.csv: optical
│                                   #   R_e (COSMOS-Web / ACS), Sersic n, ALMA sizes; README:
│                                   #   conventions/provenance; committed, unlike output/)
└── obs_data/literature/            # published comparison samples (copied from the pilot_specphot
                                    #   tables, README = provenance): av_re_literature.csv = LEGA-C
                                    #   (de Graaff+21 MAGPHYS A_V, vdW+21 F814W R_e) + 3D-HST
                                    #   (Momcheva+16 FAST A_V, vdW+14 R_e) with log M*, SED ages, UVJ;
                                    #   spilker18_legac.csv = the 8 Spilker+18 CO(2-1) LEGA-C rows
```

---

## Configuration

Simulation paths live in `config/simulations.json` at the repository root: a plain, visible JSON file you can edit
by hand, never hardcoded in scripts. It is machine-specific, so it is not committed; start from
`config/simulations.example.json` (see `config/README.md`). `SIMBANATOR_CONFIG=/path/file.json` points elsewhere,
and the old hidden `~/.simbanator/config.json` is still read when the visible file does not exist
(`sb.config_path()` tells you which file is in use).

```python
import simbanator as sb

sb.add_simulation(
    "cis100",
    data_dir    = "/mnt/share/simbas/SIMBA_100",
    catalog_dir = "/mnt/share/simbas/SIMBA_100/Groups",
    file_format = "m100n1024_{snap:03d}.hdf5",
)

sb.list_simulations()        # show all registered simulations
sb.remove_simulation("cis100")
```

Example `config/simulations.json`:

```json
{
  "simulations": {
    "cis100": {
      "data_dir": "/mnt/share/simbas/SIMBA_100",
      "catalog_dir": "/mnt/share/simbas/SIMBA_100/Groups",
      "file_format": "m100n1024_{snap:03d}.hdf5"
    }
  }
}
```

---

## Workflows

### 1 — Simulation handle and output paths

```python
sim = sb.Simulation("cis100")
out = sb.OutputPaths(sim.name)

caesar_file = sim.get_caesar_file(snap=105)     # catalog HDF5
snap_file   = sim.get_snapshot_file(snap=105)   # particle snapshot
z           = sim.get_z_from_snap(105)           # redshift
cs          = sim.load_catalog(105)              # caesar.load(...)

out.progenitors           # output/cis100/progenitors/
out.filtered_snap(105)    # output/cis100/filtered_particles/snap_105/
out.sed                   # output/cis100/sed/
out.plots                 # output/cis100/plots/
out.subdir("custom_task") # output/cis100/custom_task/
```

---

### 2 — Build progenitor tracks

Loops through Caesar catalogs and writes a FITS table mapping each galaxy to its most-massive progenitor index at every snapshot.

```python
from simbanator.histories.trees import caesar_read_progen
import os

snaplist = list(range(151, 5, -1))   # z=0 first, descending

caesar_read_progen(
    ids        = galaxy_ids,          # GroupIDs at the base snapshot
    outname    = "tracks.fits",
    snaplist   = snaplist,
    sb         = sim,
    output_dir = out.progenitors,
)
# Output: output/cis100/progenitors/tracks.fits
# Shape: (N_galaxies, N_snaps), values are catalog row indices; -1 = absent
```

---

### 3 — Merger detection

`process_galaxies_with_tracks` reads Caesar HDF5 catalogs directly — **no FITS conversion** of the catalogs is needed.

```python
from simbanator.histories.mergers import process_galaxies_with_tracks, analyze_mergers
import os

track_path = os.path.join(out.progenitors, "tracks.fits")

galaxies = process_galaxies_with_tracks(
    track_fits_path      = track_path,
    box_size             = 100.0,        # Mpc/h — periodic box side length
    sb                   = sim,
    snaplist             = snaplist,     # must match the track column count
    search_radius_factor = 5.0,          # search sphere = factor × r_half
    mass_threshold       = 1e9,          # min neighbour stellar mass (M☉)
    rhalf_unit_factor    = 1e-3,         # kpc/h → Mpc/h unit conversion
)
# If len(snaplist) ≠ track column count, a warning is issued and the extra
# snapshots are skipped automatically — no crash.

major, minor = analyze_mergers(
    galaxies,
    array_size         = (len(snaplist), len(galaxies)),
    mass_threshold_maj = 0.25,   # mass ratio ≥ 0.25 → major merger
    mass_threshold_min = 0.10,   # 0.10 ≤ ratio < 0.25 → minor merger
)
# major, minor: integer arrays, shape (n_snaps, n_galaxies)
```

You can also pass explicit catalog paths instead of `sb` + `snaplist`:

```python
galaxies = process_galaxies_with_tracks(
    track_fits_path = track_path,
    box_size        = 100.0,
    caesar_paths    = [sim.get_caesar_file(s) for s in snaplist],
)
```

**Required Caesar HDF5 fields** (override at module level if your build differs):

| Module constant | Default path | Description |
|---|---|---|
| `_H5_POS` | `galaxy_data/pos` | Positions (N, 3), Mpc/h |
| `_H5_SMASS` | `galaxy_data/dicts/masses.stellar` | Stellar mass, M☉ |
| `_H5_RHALF` | `galaxy_data/dicts/radii.stellar_half_mass` | Half-mass radius, kpc/h |
| `_H5_H2` | `galaxy_data/dicts/masses.H2` | Molecular hydrogen, M☉ |
| `_H5_DUST` | `galaxy_data/dicts/masses.dust` | Dust mass, M☉ |

```python
import simbanator.histories.mergers as m
m._H5_SMASS = 'galaxy_data/dicts/masses.stellar'   # override if needed
```

---

### 4 — Particle extraction

Copies a galaxy's (or halo's, or aperture's) particles into a self-contained HDF5 file for Powderday.

```python
from simbanator.particles.cutouts import extract_particles

# Batch mode — one file per galaxy, snapshot opened once
extract_particles(
    cs         = sim.load_catalog(snap),
    simfile    = sim.get_snapshot_file(snap),
    snap       = snap,
    galaxy_ids = list_of_galaxy_ids,
    sim_name   = sim.name,
    prefix     = "m100n1024",    # prepended to filenames; omit for no prefix
    overwrite  = False,
)
# Output: output/<sim>/filtered_particles/snap_<NNN>/m100n1024_snap<NNN>_gal<GGGGGG>.h5

# Batch mode + radius — same files/names, but each holds ALL particles within a
# spherical region of `radius` (PROPER kpc) around the galaxy centre (CGM,
# satellites, ...) instead of the caesar member particles. Selection uses the
# periodic minimum image and Coordinates are unwrapped around the centre.
extract_particles(cs=cs, simfile=snap_file, snap=snap,
                  galaxy_ids=list_of_galaxy_ids, radius=100.0,
                  sim_name=sim.name, prefix="m100n1024")

# Single galaxy
extract_particles(cs=cs, simfile=snap_file, snap=snap,
                  galaxy_id=42, sim_name=sim.name)

# Spatial aperture (radius here in snapshot coordinate units, legacy behaviour)
extract_particles(cs=cs, simfile=snap_file, snap=snap,
                  center=[x, y, z], radius=50.0, sim_name=sim.name)
```

**Output filename pattern** (under `output/<sim>/filtered_particles/snap_<NNN>/`):

| Mode | With prefix | Without prefix |
|---|---|---|
| Galaxy | `<prefix>_snap<NNN>_gal<GGGGGG>.h5` | `snap<NNN>_gal<GGGGGG>.h5` |
| Halo | `<prefix>_snap<NNN>_halo<ID>.h5` | `snap<NNN>_halo<ID>.h5` |
| Aperture | `<prefix>_snap<NNN>_aperture.h5` | `snap<NNN>_aperture.h5` |

---

### 5 — SED modelling with Powderday

`MakeSED` manages the full Powderday loop: write parameter files, generate SLURM scripts, plot SEDs, and extract photometry.  
Requires `hyperion` and `caesar` (`pip install simbanator[sed]`).

```python
from simbanator.rt.makesed import MakeSED

makesed = MakeSED(
    sb             = sim,
    nnodes         = 1,
    model_run_name = "PSBG_dust_on",
    hydro_dir_base = out.filtered_particles,  # parent of snap_NNN/ dirs
    selection_file = "my_selection",
    run_tag        = "run_v1",                # subfolder under output/<sim>/sed/
)

# 1. Record the target galaxies
makesed.selection_gals(snaps=snaps, galaxyID=galaxy_ids)

# 2. Generate Powderday parameter files and job scripts
makesed.create_master(
    where       = "cluster",      # or "local"
    subset_type = "plist",        # or "region" (pass radius=...)
    partition   = "INTEL_PHI",
    prefix      = "m100n1024",    # must match extract_particles prefix
)

# 3. After Powderday finishes, plot a SED
makesed.plotsed(snap=105, gal=272)

# 4. Extract fluxes — single galaxy
makesed.extract_flux_single(snap=105, gal=272,
                             facility="HST", instrument="WFC3")

# 5. Batch flux extraction
flux_file, xmean_file = makesed.extract_flux_batch(
    snaps      = snap_array,
    gals       = gal_array,
    facility   = ["HST", "JWST", "Spitzer", "Herschel"],
    instrument = ["WFC3", "NIRCam", "IRAC",  "SPIRE"],
    wave_unit  = "micron",
    findx      = 0,           # inclination index
    aperture   = -1,          # Hyperion SED aperture index (-1 = largest/total);
                              #   loop 0..N-1 with distinct outname= for per-aperture catalogs
    uncertainties = True,     # Hyperion MC errors → <filter>_err columns (NaN if absent)
)
# Outputs: output/<sim>/sed/<run_tag>/sed_fluxes/all_galaxies_fluxes.fits
#          output/<sim>/sed/<run_tag>/sed_fluxes/all_xmean.fits
# With outname="fluxes_X.fits": companion files fluxes_X_xmean.fits /
# missing_sources_fluxes_X.txt, so per-aperture calls never overwrite each other.
```

Multi-aperture SEDs need the one-time powderday patch (reads `SED_APERTURE_*` from the
parameter master) documented in `powderday_flux_quenched_m25.ipynb`, which is the end-to-end
example: quenched (0.2/τ) log M*>10 galaxies with >20 gas particles in the high-res 25 Mpc box
(`cis25`) at z≈0.3–2, split by weak/strong AGN–ISM coupling over the quench window [SFT, QT],
run through dust_on/dust_off Powderday and extracted into per-aperture flux+error catalogs.

**Output directory tree under `output/<sim>/sed/<run_tag>/`:**

```
powderday_sed_out/
└── snap_<NNN>/
    ├── gal_<GGGGGG>/
    │   ├── snap<NNN>.galaxy<GGGGGG>.rtin
    │   └── snap<NNN>.galaxy<GGGGGG>.rtout.sed
    ├── master.snap<NNN>.job   (cluster) / run_local.sh (local)
    └── parameters_master.py
target_selection/
└── my_selection.h5
sed_fluxes/
    ├── all_galaxies_fluxes.fits
    └── all_xmean.fits
sed_plots/
└── snap_<NNN>/
    └── gal_<GGGGGG>.png
```

---

### 6 — Star-formation histories

```python
from simbanator.histories.properties import HDF5BuildHistory

sfh = HDF5BuildHistory(
    sb           = sim,
    progenitors  = out.progenitors,
    progfilename = "tracks.fits",
)
sfh.get_history_indx(galaxy_ids, start_snap=44, end_snap=151)
history = sfh.get_property_history(["sfr", "masses.stellar"])
```

---

### 7 — Radial profiles

```python
from simbanator.particles.profiles import radial_profile

radii, profiles = radial_profile(
    snapfile        = sim.get_snapshot_file(snap),
    catfile         = sim.get_caesar_file(snap),
    galaxy_id       = 42,
    properties_dict = {
        "PartType0": ["Masses", "Metallicity"],
        "PartType4": ["Masses"],
    },
    radii = np.arange(0, 100, 2),   # kpc
    dens  = True,                   # surface density; False → mean
)
```

---

### 8 — Photometric filters

```python
import simbanator as sb

# Download the default set (SDSS ugriz + GALEX FUV/NUV)
sb.download_default_svo_filters(output_dir="filters/")

# Download a single filter
sb.download_svo_filter("SLOAN/SDSS.r", output_dir="filters/")

# Or download a custom list
sb.download_svo_filters(
    {"HST/ACS.F606W": "HST_ACS_F606W.dat"},
    output_dir="filters/",
)
```

---

### 9 — Geometry utilities

```python
from simbanator.particles.frames import shrink_center, principal_axes, rotate_to_frame

center              = shrink_center(positions, masses=stellar_masses)
Ixx, e, evecs, axrat = principal_axes(positions - center, masses=stellar_masses)
pos_face_on         = rotate_to_frame(positions, inclination=0, evecs=evecs)
pos_edge_on         = rotate_to_frame(positions, inclination=0, evecs=evecs)[:, [0, 2, 1]]
```

---

## Tests

```bash
python -m pytest            # the whole suite (tests/), no cluster data needed, about 30 s
python tools/docs/build_products_md.py --check   # docs/products.md matches the registry
```

Heavy optional packages (yt, caesar, sphviewer, fsps) are not needed: tests that touch them stub them. The GitHub
workflow `.github/workflows/tests.yml` runs both commands on every push.

---

## Dependencies

| Group | Packages |
|---|---|
| Core (always) | `numpy`, `scipy`, `astropy`, `h5py`, `matplotlib`, `unyt`, `Pillow`, `psutil` |
| `[sed]` | `hyperion`, `caesar` |
| `[full]` | `yt`, `caesar`, `py-sphviewer`, `fsps`, `svo_filters` |

Heavy optional imports (`yt`, `sphviewer`, `fsps`) are lazy — they load only when explicitly imported and do not break the core package if absent:

```python
from simbanator.plotting.rendering import RenderRGB   # needs yt + sphviewer
from simbanator.histories.sfh_fsps import compute_sfh       # needs fsps
```

---

## License

MIT
