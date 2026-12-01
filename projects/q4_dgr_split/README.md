# q4_dgr_split — what separates the high-DGR from the low-DGR quenched galaxies

Q4: long after quenching, what keeps the dust: the quenching time, the AGN mode, or the AGN-activation -> quenching
lead time? This project owns the two LIVE divisions (the peel, the gas kinematics) and writes the label product the
other projects read. Shared setup in `_ba.py` (starburst_vs_aging Parts 0-1 on the library, view V1, + the peel);
knobs in `params.toml` (`[common]` = sample, branch pass, THE PEEL; one section per notebook). Built by
`tools/restructure/build_q4.py`.

| notebook | was | reads | writes |
|---|---|---|---|
| `the_split.ipynb` | starburst_vs_aging Parts 0, 1, 1b, 1c, 2, 3; dusty_qgs_kappa Parts 6, 7 (+ agn_states 22, 23) as views V2 / V3 | `anchor_histories`, `critical_points`, `ism_prediction_catalogue`; V3: the m25 resolved products | **`peel_labels`** (only with `WRITE_PEEL_LABELS = true`), figures in `output/box_resolution/q4_dgr_split/` |
| `origin.ipynb` | (next) dusty_qgs_kappa Parts 4, 4b, 11, 14, 15, 16; agn_states Parts 16, 35 | | |
| `paper_figures.ipynb` | (next) starburst_vs_aging Parts 10, 10b, 10c, 11, 12, 12b | | |
| `rejected.ipynb` | (next) paper_xray_classes Section 5e (the AUC specificity: the AGN classes against every property) | | |

## Run order

1. The shared products exist (projects/pipeline: `submit_anchor_histories.sh`, `submit_critical_points.sh`, every box).
2. `the_split` with `WRITE_PEEL_LABELS = false` (compares with the file on disk), then `true` once to write
   `output/box_resolution/divisions/peel_labels.csv` (+ `.prov.json` with the peel knobs).
3. The other projects read the groups from `peel_labels` (D4: only an analysis that names the division).
