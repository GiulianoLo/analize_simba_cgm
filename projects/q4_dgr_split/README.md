# q4_dgr_split — what separates the high-DGR from the low-DGR quenched galaxies

Q4: long after quenching, what keeps the dust: the quenching time, the AGN mode, or the AGN-activation -> quenching
lead time? This project owns the two LIVE divisions (the peel, the gas kinematics) and writes the label product the
other projects read. Shared setup in `_ba.py` (starburst_vs_aging Parts 0-1 on the library, view V1, + the peel), `_kap.py` / `_agn.py`
(origin's two samples: dusty_qgs_kappa_selection Parts 0/2/3, agn_states_dusty_vs_pure Parts 0/2a);
knobs in `params.toml` (`[common]` = sample, branch pass, THE PEEL; one section per notebook). Built by
`tools/restructure/build_q4.py`.

| notebook | was | reads | writes |
|---|---|---|---|
| `the_split.ipynb` | starburst_vs_aging Parts 0, 1, 1b, 1c, 2, 3; dusty_qgs_kappa Parts 6, 7 (+ agn_states 22, 23) as views V2 / V3 | `anchor_histories`, `critical_points`, `ism_prediction_catalogue`; V3: the m25 resolved products | **`peel_labels`** (only with `WRITE_PEEL_LABELS = true`), figures in `output/box_resolution/q4_dgr_split/` |
| `origin.ipynb` | dusty_qgs_kappa Parts 4, 4b, 11, 14, 15 (decay fit removed), 16 on `_kap.py` (its Parts 0, 2, 3; `[origin]`); agn_states Parts 16, 35 on `_agn.py` (its Parts 0, 2a; `[origin_agn]`) | `anchor_histories`, `critical_points`, `ism_prediction_catalogue`; optional: the m25 `ks_tracks` products (Part 2), the anchor reduced particle files + the outflow cache in `box_resolution/kappa_selection/` (Part 4), `kappa_selection/kappa_m25_cgm_nodes.csv` (Part 5) | figures + CSVs in `output/box_resolution/q4_dgr_split/` |
| `paper_figures.ipynb` | starburst_vs_aging Parts 10, 10b, 10c, 11, 12, 12b (paper figures 1, 1b, 1c, 2, 3, 3b) on `_ba.py`; the peel re-run and checked against `peel_labels`, Part 2 under `P2_ADOPT = "peel"` in one cell | `anchor_histories`, `critical_points`, `ism_prediction_catalogue`, `peel_labels` (the check; `PF_PEEL_CHECK`) | figures + CSVs in `output/box_resolution/q4_dgr_split/` |
| `rejected.ipynb` | (next) paper_xray_classes Section 5e (the AUC specificity: the AGN classes against every property) | | |

## Run order

1. The shared products exist (projects/pipeline: `submit_anchor_histories.sh`, `submit_critical_points.sh`, every box).
2. `the_split` with `WRITE_PEEL_LABELS = false` (compares with the file on disk), then `true` once to write
   `output/box_resolution/divisions/peel_labels.csv` (+ `.prov.json` with the peel knobs).
3. The other projects read the groups from `peel_labels` (D4: only an analysis that names the division).
4. `paper_figures` after step 2: it stops if its re-run peel differs from `peel_labels` (`PF_PEEL_CHECK = true`).
5. `origin` (any time after step 1; it reads no label product: its classes are the source notebooks' own).
