# q2_scaling — scaling relations at the evolutionary points

Q2: how the stellar and ISM properties of the quenched galaxies scale with each other at the points of their evolution
(MS departure = SFT, QT, the anchor) and against age, mass and the dust-to-gas ratio. Every figure is drawn under the
two live divisions (`DIVISIONS`): the quenching mode (fast / slow, G3 `critical_points`) and the Q4 peel
(`peel_labels`). Knobs in `params.toml` (`[scaling]`, `[m25_resolved]`). Built by `tools/restructure/build_q2.py`.

| notebook | was | reads | writes |
|---|---|---|---|
| `scaling.ipynb` | V7 (paper_ism_prediction Part 2 + copies), V11 (ks_tracks Part 5 + paper_figures Part 2), starburst Part 3b, agn_states Parts 17 + 18, residual_dust IV.4 (rewritten) | `anchor_histories`, `critical_points`, `ism_prediction_catalogue`, `peel_labels` | figures + CSVs in `output/box_resolution/q2_scaling/` |
| `m25_resolved.ipynb` | ks_tracks Part 4b-4 summary (AGN scheme -> the two divisions), V5 (starburst Part 7 + copies), V6 (paper_figures Part 5 + copies), ks_tracks conventions | `ks_tracks`, `critical_points` (cis25), `peel_labels`, `powderday_selection`, the m25 resolved products (`annulus_*`, `aperture_truth`, `ks_stage_kinematics`, ...) | `output/box_resolution/q2_scaling/m25_resolved/` |

Not ported (user decision 2026-12-01): quench_mode_vs_sigma_gas Parts 6-7 (coupling-split, or on the profile cache with
the face-on frame bug). ks_tracks Part 4a (the join that WRITES `ks_tracks`) is pipeline work: it stays in
ks_tracks_quenched_m25 until the pipeline takes it.

## Run order

1. The shared products (projects/pipeline) and `peel_labels` (projects/q4_dgr_split/the_split.ipynb with
   `WRITE_PEEL_LABELS = true`); without `peel_labels` the peel division is skipped.
2. `scaling.ipynb` (every box), `m25_resolved.ipynb` (cis25: needs the m25 reduced products and `ks_tracks`).
