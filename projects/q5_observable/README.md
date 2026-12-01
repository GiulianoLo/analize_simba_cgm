# q5_observable — an observable that makes the Q4 classification

Q5: is there a quantity an observer can measure — the gas kinematics, the stellar morphology, a surface density — that
separates the dusty from the dust-poor quenched galaxies of Q4 without measuring the dust, and what would a survey find?
Knobs in `params.toml` (one section per notebook). Built by `tools/restructure/build_q5.py` (2026-12-01: the process
map's proposed verdicts for Q5, accepted by the user).

| notebook | was | reads | writes |
|---|---|---|---|
| `kinematic_selection.ipynb` | dusty_qgs_kappa_selection Part 2 (+ noxray Part 4 merged), agn_states Part 34, noxray Parts 5, 5b | `ism_prediction_catalogue`; Part 4: cis25 `reduced_particles` | `output/box_resolution/q5_observable/kinematic_selection/` |
| `observer.ipynb` | starburst_vs_aging Parts 4, 9, 16, 16b, 16c (fixed), 19; paper_ism_prediction Part 7 (rewritten); residual_dust Part 7 (mined: the concentrations) | `ism_prediction_catalogue`, `anchor_histories`, `critical_points`, `peel_labels`, `ks_tracks` (cis25), `dust_profiles` (cis100) | `.../q5_observable/observer/` |
| `box_comparison.ipynb` | box_resolution_comparison Parts 0, 1, 1b, 1c, 3, 4, 4b, 4c | caesar catalogues (cis25, cis100), `boxcomp_extract_sample.fits`, the reduced files | `boxcomp_sample.fits` (read by `projects/pipeline/boxcomp_plan.ipynb`), `boxcomp_*` tables, figures in `.../q5_observable/box_comparison/` |
| `number_counts.ipynb` | residual_dust VII (§10a-§10e, mined whole) | caesar catalogues (m100, every snapshot), the census cache `dq_census_allsnaps.hdf5` | `.../q5_observable/number_counts/` (+ `tables/`) |
| `analogues_almac11.ipynb` | analogues_specphot_almac11 Parts 0-1 + analogues_specphot_cis100 Part 1 (CEERS observed side, merged) | the ALMA-C11 CSV, `almac11_specphot/` (selection, union, source map), the CEERS CIGALE outputs | — (the observed side, for Q6's attenuation parts) |

## Run order

1. `kinematic_selection` (anywhere the catalogue cache is; Part 4 only on the cluster, where the m25 reduced files are).
2. `observer`: the shared products (projects/pipeline) and `peel_labels` (projects/q4_dgr_split/the_split.ipynb with
   `WRITE_PEEL_LABELS = true`); Part 4 needs `ks_tracks` (cis25), Part 6 the `dust_profiles` product (stale: the June
   build predates the H2-recipe and face-on-frame fixes - rebuild with `build_profiles_job.py` to trust it).
3. `box_comparison`: **cluster** Part 1 -> `projects/pipeline/boxcomp_plan.ipynb` -> **cluster**
   `sbatch projects/pipeline/jobs/submit_reduced_particles.sh <plan>` -> **cluster** Parts 3-4 (Part 3 must be RE-RUN:
   the earlier measurement used the wrong face-on plane).
4. `number_counts`: **cluster** (the census cache is reused when present).
5. `analogues_almac11`: the cluster (the selection tables and the source map are there). Part 1b (the CEERS observed
   side) needs the Chabrier CIGALE run staged at `obs_data/pilot_specphot_cigale_chab/` (`CEERS_OBS_DIR`): it is NOT on the
   cluster (2026-12-01); the local copy is `first_spectral_analysis/pilot_specphot/cigale_ppxfprior_agn_chab/out/`
   (`719_best_model.fits`, `2962_best_model.fits`, `observations.fits`). Until then the part says so and skips.

## Not ported / changed (the user's rules of 2026-12-01)

- No galaxy size as an observable: noxray Part 4's Sigma_e / R_e rules and plane, starburst Part 9's mass-size warning,
  residual_dust Part 7's R50 tracks.
- No rejected division: agn Part 34's block (e) (Part 22's dose x geometry), ism Part 7's AGN-state / coupling-class
  populations; residual_dust Part 7's fast / slow split (D4: no default split).
- Deleted by the user: almac11 Parts 2, 4, 5, 6; agn Parts 26, 27.
