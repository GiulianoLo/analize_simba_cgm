# pipeline — the shared products

Everything here PRODUCES files other notebooks read; no science figures. Knobs in `params.toml`.

## The m25 RT chain (was `powderday_flux_quenched_m25.ipynb` Parts 0-7e + 8a, split 2026-12-01)

Multi-aperture dusty / dust-free / AGN mock photometry of the m25 quenched sample and its star-forming control, and
a CIGALE fit of it in which every stellar-population parameter is pinned per object, so that A_V is the measurand.
Shared setup in `_m25.py` (Part 0 derived values + Part 0b helpers), knobs in `params.toml [common]`.

| notebook | was | reads | writes |
|---|---|---|---|
| `m25_selection.ipynb` | Parts 1-3b | `anchor_histories`, `critical_points`, `ism_prediction_catalogue`, caesar radii | `powderday_selection` (+ stats) |
| `m25_particles.ipynb` | Parts 4, 4b, 4c | the selection, snapshots | `filtered_particles`, `annulus_particle_counts.fits`, `aperture_metallicities.fits` |
| `m25_rt.ipynb` | Parts 5, 6 | the selection, the cutouts | the RT trees under `sed_quenched_regions/<run_tag>/` |
| `m25_cigale.ipynb` | Parts 7, 7b (extraction), 7b2, 7c, 7c2, 8a, 7d0, 7d, 7e | the `.rtout.sed`, the cutouts | flux catalogs, CIGALE inputs, `sfh_smoothed_regions.h5`, `annulus_ism_truth`, `region_umin_pins.fits`, `aperture_truth`, the CIGALE run tree |

### Run order

1. **cluster** — the shared histories and events (repository root):
   `sbatch projects/pipeline/jobs/submit_anchor_histories.sh cis25`, then `sbatch projects/pipeline/jobs/submit_critical_points.sh cis25`.
2. `m25_selection` Parts 1-3 (compare with the table on disk; `WRITE_SELECTION = true` replaces it, keeping the
   old one as `*_pre_starid.fits`), then **Part 3b** on the cluster (caesar radii -> the size flags in the table).
3. **cluster** — `m25_particles` Part 4 (Stage 0 cutouts; skips existing ones), then 4b and 4c any time after.
4. **cluster** — `m25_rt` Part 5 (apply the powderday aperture patch once per install, see its markdown), then
   `bash submit_all_snaps.sh` in the three run trees (`dusty_simdust`, `nodust_1e-12`, `dusty_simdust_agn`).
   Part 6 when the first `.rtout.sed` exists (must show 5 apertures x 4 sightlines + MC uncertainties).
5. `m25_cigale`: Part 7 (rest-frame catalogs) -> 7b (observed-frame extraction) -> 7b2 (region inputs) -> 7c (the
   formed-mass SFH archive; needs `fsps`) -> 7c2 (closure QC) -> **cluster** 8a (`annulus_ism_truth`) -> 7d0 (umin
   pins) -> **cluster** 7e (`aperture_truth`; `OVERWRITE_APERTURE_TRUTH` once after a redesign) -> **cluster** 7d
   (prepare with `PILOT = true` + `cg.check()` + one `cg.run()`, then
   `sbatch cigale_runs_regions/submit_cigale_regions.job`; `SKIP_IF_DONE` makes a resubmit run only the gaps).
6. After a new RT: rebuild the caches with their OVERWRITE knobs (4b, 4c, 7e, 8a) and re-run 7-7d.

The analyses of these products moved out: A_V from dust_on / dust_off (old 7a), the fit recovery (7f) and the red
cores (8) are Q6; the classifier diagnostics (2b-2e) are Q3 (view V10) / rejected.

### What changed against `powderday_flux_quenched_m25.ipynb`

- Part 1's per-anchor caesar-progen histories (`BUILD_MULTI_Z` / `BUILD_BH`) are replaced by the G4 / G3 products
  on the star-ID chains; Part 2 is `selection.rt_sample`. Same 266 Q + 266 SF rows (2026-12-01 check on the cluster
  products), so the RT runs stay valid; SFT / QT differ on 49 rows (G3 events, D1), the AGN class on 17 (D2, chains).
- Part 7b's per-aperture CIGALE inputs (the abandoned cumulative campaign) are not written; its observed-frame
  extraction stays because 7b2 reads it.
- Part 8a moved here (a producer that 7d0 needs). Its build gate was broken by the step-5 conversion (69a252d: the
  build ran only when the RT opacity fell back, and a cached run stopped on `KAPPA_SRC`); fixed here.
- Knobs moved to `params.toml` with their comments; values unchanged.
- The notebooks are built by `tools/restructure/build_pipeline_m25.py` from the old notebook (outputs kept).

## The RT campaigns (`rt_campaign.ipynb`, 2026-12-01)

One notebook on `rt.campaign` (view R1) + `selection.analogues` replaces `analogues_specphot_almac11_rt`,
`analogues_specphot_cis100_rt_agn` and `powderday_flux_quenched_m25_rt`. `params.toml [rt_campaign] CAMPAIGN` picks
the campaign, `[rt_campaign_<CAMPAIGN>]` holds its knobs (block written by `tools/restructure/build_pipeline_rt.py`;
`build_pipeline_m25.py` keeps it).

| `CAMPAIGN` | reads | writes |
|---|---|---|
| `almac11` | the ALMA-C11 CSV, m100 caesar, `agnoff_source_map_chab.fits` (reuse) | `rt_selection_<tid>.fits`, `rt_analogue_union`, `reuse_map.fits`, `rt_source_map_almac11`, the `sed_almac11/<arm>` trees |
| `m25_arms` | `powderday_selection`, the region cutouts | `m25_arms_reuse_map.fits`, `rt_source_map_m25_arms`, the `sed_quenched_regions/nenkova_i*` trees |
| `ceers_agn` | m100 caesar, `dusty_simdust` (reuse) | `rt_selection_chab_<tid>.fits`, `rt_agnoff_map_ceers`, `ceers_agn_source_map.fits` |

Run order per campaign: Parts 0-3 (cheap; `WRITE_SELECTION = false` only compares the selection with the tables on
disk) -> read the plan and its cost -> **cluster** Part 4 (m100 extraction, then the PartType5 check) -> Part 5
(stage + verify; prints the `sbatch` lines, calibrate one galaxy first) -> after the RT, Parts 0-2 + Part 6 (the
source map). The three old notebooks stay at the root until the cluster cutover.

## The reduced particle files (`m25_reduced.ipynb`, `boxcomp_plan.ipynb`, 2026-12-01)

Built by `tools/restructure/build_pipeline_reduced.py`; knobs in `[m25_reduced]` / `[boxcomp_plan]`.

| notebook | was | reads | writes |
|---|---|---|---|
| `m25_reduced` | ks_tracks_quenched_m25 Parts 1-3c | `anchor_histories`, `critical_points`, `powderday_selection`, the reduced files | `ks_track_epochs`, the `kstracks{,_postsft}` plans + `ks_postsft_map.csv`, `ks_track_measurements`, `ks_stage_kinematics`, `ks_stage_budget` |
| `boxcomp_plan` | box_resolution_comparison Part 2 | `boxcomp_sample.fits` (that notebook's Part 1) | `boxcomp_extract_sample.fits`, the `boxcomp` plans (cis25, cis100) |

`m25_reduced` Part 1 now walks the star-ID chains (`histories.stage_epochs`); `WRITE_EPOCHS = false` compares the
new table with the cached one and keeps Parts 2-3 on the cached table (the one the files on disk were planned for).
`agn_ign` / `jet_on` are G3's `t_ign` / `t_jet`. Run order: Part 1 -> Part 2 (`BUILD_PLAN = true`) -> **cluster**
`sbatch --array=0-15%4 projects/pipeline/jobs/submit_reduced_particles.sh <plan>` (printed) -> Parts 3, 3b, 3c (incremental: they measure only
new files). ks_tracks Parts 4-5 stay in that notebook until Q2 moves.

## The cluster jobs (`jobs/`, moved from the repository root 2026-12-01)

Submit **from the repository root**: `sbatch projects/pipeline/jobs/submit_<x>.sh ...` (logs land in `logs/`, relative
plan paths resolve there). Every `*.py` puts the repository root first on `sys.path`, so a job uses the `simbanator`
beside it (a staging copy runs its own package, as before the move); they also run locally,
`python projects/pipeline/jobs/<x>.py --help`.

| submitter | job | product (registry) |
|---|---|---|
| `submit_starid_links.sh <sim>` | `build_starid_links_job.py` | `starid_links` |
| `submit_starid_skip_links.sh <sim>` | `build_starid_skip_links_job.py` | `starid_skip_links` |
| `submit_find_progen_m25.sh` | `find_progen_m25_job.py` | `progen_links` (one-time, cis25 caesar progen) |
| `submit_anchor_histories.sh <box>` | `build_anchor_histories_job.py` | `anchor_histories` |
| `submit_critical_points.sh <box>` | `build_critical_points_job.py` | `critical_points` |
| `submit_environment_histories.sh <box>` | `build_environment_histories_job.py` | `environment_histories` |
| `submit_reduced_particles.sh <plan>` | `build_reduced_particles_job.py` (+ helpers from `build_profiles_job.py`) | the reduced particle files |
| — | `build_profiles_job.py` | `dust_profiles` / `cgm_profiles` (residual_dust; its submitters and `merge_profiles.py` are gone) |
| `submit_branch_continuity.sh <box>` | `check_branch_continuity_job.py` | `branch_continuity` (QC) |
| `submit_nonreciprocal_links.sh <box>` | `count_nonreciprocal_links_job.py` | QC tables |
| — | `plot_galaxy_track.py`, `plot_volume_tracks.py` | QC plots of the links |

The root notebooks not yet moved (ks_tracks, box_resolution, starburst, dusty_qgs, ...) still PRINT the old
`sbatch submit_reduced_particles.sh` lines: put `projects/pipeline/jobs/` in front of the submitter. Not moved:
`submit_flux_extraction.{sh,py}` (its `run_extract_flux.py` no longer exists; step 8).
