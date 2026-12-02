# Products

Generated from `simbanator/io/registry.py` by `tools/docs/build_products_md.py`; do not edit by hand.
Paths are relative to the output root (`config/simulations.json` `output_root`, `simbanator.io.paths.output_dir`).
Read them with `simbanator.io.products` (`path` / `require` / `read`; `check` compares a file's stamp with the
conventions below).

## Conventions in force

| key | value |
|---|---|
| `keep_zero` | `False` |
| `smooth_window` | `1` |
| `require_accretion` | `True` |
| `frame` | `'pos@evecs'` |
| `h2_recipe` | `'caesar-v1'` |
| `tree_links` | `'starid_skip'` |

Per-run exception to `tree_links`: `cis50` -> `progen`, `cis50nox` -> `progen` (no particle files there).

## Run order

Level 0 needs no other product; a product of level n is built from products of lower levels only. Rebuild
a product and everything under it in this order (`products.dependents(name)` lists what goes stale).

0. `progen_links`, `starid_links`, `filtered_particles`, `rt_analogue_union`, `rt_keys`, `rt_agnoff_map_ceers`, `ism_prediction_catalogue`
1. `starid_skip_links`, `rt_source_map_almac11`, `rt_source_map_galaxies`, `anchor_histories`
2. `environment_histories`, `branch_continuity`, `critical_points`
3. `dust_profile_plan`, `powderday_selection`, `peel_labels`
4. `dust_profiles`, `reduced_particles`, `rt_source_map_m25_arms`, `gallery_rows`, `attenuation_vs_ism`, `cigale_region_results`, `annulus_ism_truth`, `annulus_av_allincl`, `annulus_kinematics`, `aperture_truth`, `ks_track_epochs`
5. `ks_track_measurements`, `ks_stage_kinematics`, `kappa_m25_cgm_nodes`
6. `ks_stage_budget`, `ks_tracks`, `ks_postsft_map`

## Every product

| product | level | made by | where | built from | read into | conventions | known stale |
|---|---|---|---|---|---|---|---|
| `filtered_particles` | 0 | particles.cutouts (projects/pipeline/m25_particles.ipynb Part 4; rt_campaign.ipynb Stage 0) | pipeline notebook |  | `annulus_ism_truth`, `annulus_kinematics`, `aperture_truth`, `attenuation_vs_ism`, `rt_source_map_galaxies`, `rt_source_map_m25_arms` |  |  |
| `ism_prediction_catalogue` | 0 | projects/pipeline/catalogue.ipynb Part 1 | pipeline notebook |  | `anchor_histories`, `gallery_rows`, `peel_labels`, `powderday_selection` |  |  |
| `progen_links` | 0 | projects/pipeline/jobs/find_progen_m25_job.py (sbatch projects/pipeline/jobs/submit_find_progen_m25.sh) | cluster job |  |  |  |  |
| `rt_agnoff_map_ceers` | 0 | projects/pipeline/rt_campaign.ipynb Part 3, CAMPAIGN = ceers_agn | pipeline notebook |  |  |  |  |
| `rt_analogue_union` | 0 | projects/pipeline/rt_campaign.ipynb, CAMPAIGN = almac11 (selection.analogues) | pipeline notebook |  | `rt_source_map_almac11` |  |  |
| `rt_keys` | 0 | projects/visuals (gallery.ipynb Part 2 -> set ba_gallery, multiscale_figure.ipynb section 4 -> set multiscale) | visuals (gallery.ipynb Part 2 -> set ba_gallery, multiscale_figure.ipynb section 4 -> set multiscale) |  | `rt_source_map_galaxies` |  |  |
| `starid_links` | 0 | projects/pipeline/jobs/build_starid_links_job.py (sbatch projects/pipeline/jobs/submit_starid_links.sh; also runs locally) | cluster job |  | `anchor_histories`, `starid_skip_links` |  |  |
| `anchor_histories` | 1 | projects/pipeline/jobs/build_anchor_histories_job.py (sbatch projects/pipeline/jobs/submit_anchor_histories.sh; also runs locally) | cluster job | `ism_prediction_catalogue`, `starid_links` | `branch_continuity`, `critical_points`, `dust_profile_plan`, `environment_histories`, `gallery_rows`, `kappa_m25_cgm_nodes`, `ks_track_epochs`, `peel_labels`, `powderday_selection` | `tree_links` |  |
| `rt_source_map_almac11` | 1 | projects/pipeline/rt_campaign.ipynb Part 6, CAMPAIGN = almac11 (rt.campaign.plan_runs) | pipeline notebook | `rt_analogue_union` |  |  |  |
| `rt_source_map_galaxies` | 1 | projects/pipeline/rt_campaign.ipynb Part 6, CAMPAIGN = galaxies (rt.campaign.plan_runs) | pipeline notebook | `rt_keys`, `filtered_particles` |  |  |  |
| `starid_skip_links` | 1 | projects/pipeline/jobs/build_starid_skip_links_job.py (sbatch projects/pipeline/jobs/submit_starid_skip_links.sh; also runs locally) | cluster job | `starid_links` |  |  |  |
| `branch_continuity` | 2 | projects/pipeline/jobs/check_branch_continuity_job.py (sbatch projects/pipeline/jobs/submit_branch_continuity.sh; also runs locally) | cluster job | `anchor_histories` |  | `tree_links` |  |
| `critical_points` | 2 | projects/pipeline/jobs/build_critical_points_job.py (sbatch projects/pipeline/jobs/submit_critical_points.sh; also runs locally) | cluster job | `anchor_histories` | `dust_profile_plan`, `gallery_rows`, `ks_track_epochs`, `peel_labels`, `powderday_selection` | `keep_zero`, `smooth_window` |  |
| `environment_histories` | 2 | projects/pipeline/jobs/build_environment_histories_job.py (sbatch projects/pipeline/jobs/submit_environment_histories.sh; also runs locally) | cluster job | `anchor_histories` |  | `tree_links` |  |
| `dust_profile_plan` | 3 | the notebook that owns the plan tag: kstracks / kstracks_postsft -> projects/pipeline/m25_reduced.ipynb Parts 2 / 2b; boxcomp -> projects/pipeline/boxcomp_plan.ipynb | pipeline notebook | `anchor_histories`, `critical_points` | `dust_profiles`, `reduced_particles` | `keep_zero` |  |
| `peel_labels` | 3 | projects/q4_dgr_split/the_split.ipynb Part 1 (selection.peel) | q4_dgr_split | `anchor_histories`, `critical_points`, `ism_prediction_catalogue` | `gallery_rows` | `tree_links`, `keep_zero`, `smooth_window` |  |
| `powderday_selection` | 3 | projects/pipeline/m25_selection.ipynb (selection.rt_sample) | pipeline notebook | `anchor_histories`, `critical_points`, `ism_prediction_catalogue` | `annulus_av_allincl`, `annulus_ism_truth`, `annulus_kinematics`, `aperture_truth`, `attenuation_vs_ism`, `cigale_region_results`, `ks_track_epochs`, `rt_source_map_m25_arms` | `tree_links`, `keep_zero`, `require_accretion` | files from powderday_flux_quenched_m25 Parts 2-3 (unstamped): caesar-progen histories; D1: built with the SFR = 0 snapshots kept (keep_zero=True); D2: x_coup / jet weights gave an f_Edd = 0 BH weight 1 (require_accretion=False) |
| `annulus_av_allincl` | 4 | projects/q6_radial_av/red_cores.ipynb Part 8b | q6_radial_av | `powderday_selection` |  |  |  |
| `annulus_ism_truth` | 4 | projects/pipeline/m25_cigale.ipynb Part 8a | pipeline notebook | `powderday_selection`, `filtered_particles` |  |  |  |
| `annulus_kinematics` | 4 | projects/q6_radial_av/red_cores.ipynb Part 8j0 | q6_radial_av | `powderday_selection`, `filtered_particles` |  | `frame` |  |
| `aperture_truth` | 4 | projects/pipeline/m25_cigale.ipynb Part 7e | pipeline notebook | `powderday_selection`, `filtered_particles` |  |  |  |
| `attenuation_vs_ism` | 4 | projects/q6_radial_av/red_cores.ipynb Part 7a | q6_radial_av | `powderday_selection`, `filtered_particles` |  |  |  |
| `cigale_region_results` | 4 | projects/q6_radial_av/red_cores.ipynb Part 7f | q6_radial_av | `powderday_selection` |  |  |  |
| `dust_profiles` | 4 | projects/pipeline/jobs/build_profiles_job.py + merge_profiles.py (kind = dust_profiles / cgm_profiles / cgm_temperature) | cluster job | `dust_profile_plan` |  | `h2_recipe`, `frame` |  |
| `gallery_rows` | 4 | projects/visuals/gallery.ipynb Part 1 | visuals | `anchor_histories`, `critical_points`, `peel_labels`, `ism_prediction_catalogue` |  |  |  |
| `ks_track_epochs` | 4 | projects/pipeline/m25_reduced.ipynb Part 1 (WRITE_EPOCHS; star-ID chains) | pipeline notebook | `powderday_selection`, `anchor_histories`, `critical_points` | `ks_stage_kinematics`, `ks_track_measurements`, `ks_tracks` | `keep_zero` | D1: built with the SFR = 0 snapshots kept (keep_zero=True) |
| `reduced_particles` | 4 | projects/pipeline/jobs/build_reduced_particles_job.py (sbatch projects/pipeline/jobs/submit_reduced_particles.sh <plan>) | cluster job | `dust_profile_plan` | `kappa_m25_cgm_nodes`, `ks_stage_kinematics`, `ks_track_measurements` | `h2_recipe` |  |
| `rt_source_map_m25_arms` | 4 | projects/pipeline/rt_campaign.ipynb Part 6, CAMPAIGN = m25_arms (rt.campaign.plan_runs) | pipeline notebook | `powderday_selection`, `filtered_particles` |  |  |  |
| `kappa_m25_cgm_nodes` | 5 | projects/q4_dgr_split/origin.ipynb Part 13 | q4_dgr_split | `anchor_histories`, `reduced_particles` |  |  |  |
| `ks_stage_kinematics` | 5 | projects/pipeline/m25_reduced.ipynb Part 3b | pipeline notebook | `ks_track_epochs`, `reduced_particles` |  | `frame` |  |
| `ks_track_measurements` | 5 | projects/pipeline/m25_reduced.ipynb Part 3 | pipeline notebook | `ks_track_epochs`, `reduced_particles` | `ks_postsft_map`, `ks_stage_budget`, `ks_tracks` |  |  |
| `ks_postsft_map` | 6 | projects/pipeline/m25_reduced.ipynb Part 2b | pipeline notebook | `ks_track_measurements` |  |  |  |
| `ks_stage_budget` | 6 | projects/pipeline/m25_reduced.ipynb Part 3c | pipeline notebook | `ks_track_measurements` |  |  |  |
| `ks_tracks` | 6 | projects/pipeline/m25_reduced.ipynb Part 4a (WRITE_TRACKS) | pipeline notebook | `ks_track_epochs`, `ks_track_measurements` |  |  | its agn_ign / jet_on rows are Part 2d's windows (half-peak BHAR / w_jet >= 0.5), not G3's t_ign / t_jet, and it still carries the old agn_class column (ignored) |

## Paths and notes

- **`filtered_particles`**: `{sim}/filtered_particles/snap_{snap:03d}/{prefix}_snap{snap:03d}_gal{gal:06d}.h5`
- **`ism_prediction_catalogue`**: `box_resolution/ism_prediction/ism_prediction_catalogue.fits` — every galaxy with log M* > POOL_LOGM of every (box, anchor) catalogue; appended per missing pair
- **`progen_links`**: `{sim}/progen_links/{catalog}` — caesar catalogues with tree_data, when the shared ones are read-only (cis25)
- **`rt_agnoff_map_ceers`**: `{sim}/analogues_specphot/agnoff_source_map_chab.fits` — SNAPSHOT, GROUPID_SNAPSHOT, AGNOFF_TAG: where each CEERS analogue's AGN-off SED lives (dusty_simdust reused, dusty_simdust_chab_topup otherwise). Since 2026-12-01 reuse needs a COMPLETE SED (sed_is_complete), not only the file
- **`rt_analogue_union`**: `{sim}/almac11_specphot/rt_union.fits` — HDU UNION (one row per galaxy + AGN_ANY + RUN_* flags), HDU MEMBERS (target <-> galaxy); the per-target tables rt_selection_<tid>.fits sit beside it. 2026-12-01: the library selection reproduces the Aug-4 files on every column
- **`rt_keys`**: `{sim}/tables/rt_keys_{set}.csv` — the (snap, gal_id) a free-standing RT set needs (+ optional label columns): the input of projects/pipeline/rt_campaign.ipynb CAMPAIGN = galaxies, which stages them into output/<sim>/sed_<set>/ (rt.campaign.write_keys / read_keys)
- **`starid_links`**: `{sim}/starid_links/links_{snap}.hdf5` — pair snap-1 -> snap: every shared-star contributor, main / second progenitor, descendant (histories.links); the mergers are read from it (histories.mergers.starid_mergers)
- **`anchor_histories`**: `box_resolution/histories/anchor_histories_{box}.hdf5` — G4: replaces ism_prediction_histories (same layout, one group snapNNN per anchor); main branches on the star-ID links; default sample = the m25 quenched rule on the catalogue cache. Since V1 (2026-11-30) it also carries the kinematics / sizes on the same chain (kappa_gas, kappa_star, bt_star (V11, files before it: NaN), r_gas, r_star [physical kpc], mhi, ngas, nstar) and cat_idx (the catalogue index of the chain); files built before that lack them -> histories.branch_pass reports NaN kinematics
- **`rt_source_map_almac11`**: `{sim}/almac11_specphot/almac11_source_map.fits` — one row per (arm, galaxy): ARM, SNAPSHOT, GROUPID_SNAPSHOT, TREE_TAG, RTOUT_PATH, COMPLETE, STATUS; read only COMPLETE rows. Files before 2026-12-01 have no STATUS column
- **`rt_source_map_galaxies`**: `{sim}/tables/rt_{set}_source_map.fits` — dust_on / dust_off of one rt_keys set; same columns as rt_source_map_almac11
- **`starid_skip_links`**: `{sim}/starid_links/skip_{snap}.hdf5` — the non-reciprocal main links of snapshot snap (a satellite blended into its host, a blended near-equal pair) matched 2..kmax snapshots back (histories.links.skip_links); used by the walk with links='starid_skip'
- **`branch_continuity`**: `box_resolution/histories/continuity_{box}_{links}_chains.csv` — QC of the progenitor links: each step of every anchor branch vs the displacement its velocity predicts (histories.continuity); jumps = mislinks, breaks = massive chains that stop; a ..._jumps.csv beside it lists the flagged steps
- **`critical_points`**: `box_resolution/events/critical_points_{box}.csv` — G3: THE event times of every anchor branch (histories.events.EVENTS, Gyr): AGN onsets, SFT / QT, anchor, broken-chain flag, de-duplication fingerprint (dedup_branches)
- **`environment_histories`**: `box_resolution/histories/environment_histories_{box}.hdf5` — G5 (Q1): the environment on the anchor-histories chains (their cat_idx), same layout: central / satellite, halo members and satellite ISM, parent-halo masses / T_CGM / R200c, distance to the central, local overdensity 1+delta and Sigma_N (histories.environment.ENVIRONMENT_COLUMNS); read onto the branch pass with histories.environment.attach_environment
- **`dust_profile_plan`**: `{sim}/caesar_sfh/prof_{plan}/dust_profile_plan_{plan}.hdf5` — the sputtering / almamatch plans of agn_states_dusty_vs_pure Parts 19, 20, 27 have no producer since step 7 (sections deleted); their files on the cluster are not rebuilt
- **`peel_labels`**: `box_resolution/divisions/peel_labels.csv` — Q4: THE selection (a live division, D4: read only by an analysis that names it). One row per branch row of the V1 branch pass (box, snap, gal_id, gid, uniq, grp_peel = 'dusty QGs' / 'dust-poor QGs' / 'intermediate' / '' = no track after t0); the anchors of one galaxy share its gid. The peel knobs are in projects/q4_dgr_split/params.toml [the_split] and in the .prov.json. Replaces burst_aging/ba_peel_members.csv (starburst_vs_aging Part 1b, unique rows only)
- **`powderday_selection`**: `{sim}/tables/powderday_quenched_selection{variant}.fits` — 2026-12-01: rebuilt on the star-ID anchor histories + critical_points; the same 266 Q + 266 SF rows (the RT products stay valid), only the event / AGN columns move
- **`annulus_av_allincl`**: `{sim}/tables/annulus_av_allincl.fits`
- **`annulus_ism_truth`**: `{sim}/tables/annulus_ism_truth.fits`
- **`annulus_kinematics`**: `{sim}/tables/annulus_kinematics.fits`
- **`aperture_truth`**: `{sim}/tables/aperture_truth.fits`
- **`attenuation_vs_ism`**: `{sim}/tables/attenuation_vs_ism.fits`
- **`cigale_region_results`**: `{sim}/tables/cigale_region_results.fits`
- **`dust_profiles`**: `{sim}/caesar_sfh/{kind}_allcrit.hdf5`
- **`gallery_rows`**: `box_resolution/visuals/gallery/gallery_rows_{box}.csv` — the galaxies the gallery drew, in drawing order (snap, gal_id = the anchor; label, color, group and the row-label numbers); galaxy_movie reads it with GALAXIES = 'gallery'
- **`ks_track_epochs`**: `{sim}/ks_tracks/ks_track_epochs.fits`
- **`reduced_particles`**: `{sim}/reduced_particles/snap_{snap:03d}/{prefix}_snap{snap:03d}_gal{gal:06d}.h5`
- **`rt_source_map_m25_arms`**: `{sim}/tables/m25_arms_source_map.fits` — the six m25 arms (3 existing trees + 3 Nenkova); same columns as rt_source_map_almac11
- **`kappa_m25_cgm_nodes`**: `box_resolution/kappa_selection/kappa_m25_cgm_nodes.csv`
- **`ks_stage_kinematics`**: `{sim}/ks_tracks/ks_stage_kinematics.fits`
- **`ks_track_measurements`**: `{sim}/ks_tracks/ks_track_measurements.fits`
- **`ks_postsft_map`**: `{sim}/ks_tracks/ks_postsft_map.csv`
- **`ks_stage_budget`**: `{sim}/ks_tracks/ks_stage_budget.fits`
- **`ks_tracks`**: `{sim}/ks_tracks_pt/ks_tracks.fits` — the ks_tracks_pt directory name is historical (the run of 2026-08-28); nothing reads a class from it

## Retired

No producer and no reader left (their notebooks were deleted in steps 7-8). Listed so that a file met on
the cluster can be named; `products.path` refuses them.

| product | path | was made by |
|---|---|---|
| `progenitors_anchor` | `{sim}/progenitors/progenitors_anchor_{tag}.fits` | histories.trees (anchor progenitor index; powderday_flux / quench_mode / residual_dust Part 1) |
| `progenitors_most_mass` | `{sim}/progenitors/progenitors_most_mass.fits` | histories.trees (z = 0 progenitor index; residual_dust_quenching I.3) |
| `history_anchor` | `{sim}/caesar_sfh/history_anchor_{tag}.hdf5` | histories.properties save_history_to_hdf5 (powderday_flux / quench_mode / residual_dust Part 1) |
| `bh_history_anchor` | `{sim}/caesar_sfh/bh_history_anchor_{tag}.hdf5` | histories BH history (powderday_flux / quench_mode Part 1) |
| `history_passive_z0` | `{sim}/caesar_sfh/history_passive_z0.hdf5` | residual_dust_quenching I.3 (§1) |
| `bh_history_passive_z0` | `{sim}/caesar_sfh/bh_history_passive_z0.hdf5` | residual_dust_quenching I.3 (§1) |
| `dust_profile_plan_cis100` | `cis100/caesar_sfh/dust_profile_plan.hdf5` | residual_dust_quenching §5 (the original plan, no tag) |
| `reduced_profiles_cache` | `{sim}/tables/reduced_profiles_cache_{tag}.hdf5` | quench_mode_vs_sigma_gas Part 2 (Sigma-cache) |
| `ks_galaxies` | `{sim}/ks_tracks_pt/ks_galaxies.fits` | ks_tracks_quenched_m25 Part 5 |
| `ks_track_histories` | `{sim}/ks_tracks/ks_track_histories.fits` | ks_tracks_quenched_m25 Part 5 |
| `ism_prediction_histories` | `box_resolution/ism_prediction/ism_prediction_histories_{box}.hdf5` | paper_ism_prediction_boxes Part 6 (build_histories) |
| `ism_prediction_xray_exposure` | `box_resolution/ism_prediction/ism_prediction_xray_exposure.csv` | paper_ism_prediction_boxes Part 9 |
| `agn_states_kin_histories` | `box_resolution/agn_states/agn_states_kin_histories_{box}.hdf5` | agn_states_dusty_vs_pure Part 36 (kinematic sidecar) |
| `kappa_m25_branch_ids` | `box_resolution/kappa_selection/kappa_m25_branch_ids.csv` | dusty_qgs_kappa_selection Part 9 |
| `kappa_dust_regrowth_nodes` | `box_resolution/kappa_selection/kappa_{box}_dust_regrowth_nodes.csv` | dusty_qgs_kappa_selection Part 17 (an earlier version; the current Part 17 writes kappa_{box}_growable_gas_nodes.csv instead) |
