# q1_environment — where the quenched galaxies live, and how they were assembled

Q1: the environment and the assembly history of the quenched galaxies, fast vs slow quenchers (the live division:
SIMBA's quenching mode from the G3 critical points). One notebook; knobs in `params.toml` (`[environment]`). Built by
`tools/restructure/build_q1.py`.

| notebook | was | reads | writes |
|---|---|---|---|
| `environment.ipynb` | residual_dust_quenching V.3 (§7b-7h), Part 8 (§7i, §7L, §7N), V.9 §8 setup / 8a / 8b / 8c / 8d and §8h's central / N_sat; merger_tracking's mergers as G2's star-ID mergers; quench_mode Part 4a = the branch pass's `uniq` | `anchor_histories`, `critical_points`, `environment_histories`, `ism_prediction_catalogue`; Part 5: `starid_links` | figures + CSVs in `output/box_resolution/q1_environment/` |

## Run order

1. The shared products of every box in `BOXES` (projects/pipeline): `submit_anchor_histories.sh`,
   `submit_critical_points.sh`, then `sbatch projects/pipeline/jobs/submit_environment_histories.sh <box>` (G5; needs
   the anchor histories with `cat_idx`). A box without `environment_histories` is skipped.
2. Part 5 needs the `starid_links` of the boxes in `MERGER_BOXES` (cis25 by default; cis100 has them too but reads
   every links file of the box).
3. `environment.ipynb`.
