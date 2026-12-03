# q3_agn_mergers — AGN activity and mergers against the post-quenching gas and dust

Q3: what the AGN feedback and the mergers do to the cold gas and the dust after quenching. Knobs in `params.toml`
(`[feedback]`, `[nox]`, `[dust_origin]`). Built by `tools/restructure/build_q3.py`. Shared code: `_q3.py` (`dose_table`: the continuous
AGN dose on the shared products, replacing the removed `ism_prediction_agn_classes` / `ism_prediction_xray_exposure`).

| notebook | was | reads | writes |
|---|---|---|---|
| `feedback.ipynb` | Part 1 = view V10 (powderday_flux 2d + 2e, paper_figures 1, paper_xray 1) under fast/slow and the peel; Part 2 = paper_ism_prediction Part 4 (the 50 Mpc variants) on view V7, no Sigma_e; Part 3 = NEW: G2 star-ID mergers after the QT vs the post-quench dust / H2 / D/G | `anchor_histories`, `critical_points`, `ism_prediction_catalogue`, `peel_labels`, `starid_links` | `output/box_resolution/q3_agn_mergers/feedback/` |
| `nox.ipynb` | noxray_analogues Parts 1, 2, 2b, 3 (rewritten: no class, onset as t_x1 - t_SFT), 6d; new Part 0 on `_q3.dose_table` (s50nox gets its would-be dose); no galaxy size | `ism_prediction_catalogue`, `anchor_histories`, `critical_points`, `ks_tracks` (6d B) | `output/box_resolution/q3_agn_mergers/nox/` |
| `dust_origin.ipynb` | NEW (2026-12-03): q1_environment Part 5 Fig 5b (`q1_dust_origin_dt`) under the peel instead of the anchor f_dust cut; the ledger is `simbanator.histories.dust_ledger` (`[dust_origin]`) | `ism_prediction_catalogue`, `anchor_histories`, `critical_points`, `environment_histories`, `peel_labels`, `starid_links` (`MERGER_BOXES`) | `output/box_resolution/q3_agn_mergers/dust_origin/` |

Not ported (user 2026-12-01; git keeps them): the m25 dust-fate parts (starburst 5, 6, 6b, 6c, 13-15, 18; dusty_qgs_kappa 10,
12b, 12c, 17, 18; agn_states 19, 20, 25), paper_ism_prediction 5 and 9 (+ paper_xray 5, noxray 9), paper_xray 5d,
residual_dust V.1 and §8j-8n, agn_states 9 and 11. dusty_qgs_kappa 9 / 12d / 13 and agn_states 8 / 21 are in
`projects/q4_dgr_split/origin.ipynb` (they run on its two samples).

## Run order

1. The shared products (projects/pipeline) and `peel_labels` (q4_dgr_split/the_split, `WRITE_PEEL_LABELS = true`).
2. `feedback.ipynb` (Part 3 needs the `starid_links` of `MERGER_BOXES`, cis25 by default); `nox.ipynb`;
   `dust_origin.ipynb` (needs `peel_labels`; the merger channel needs the `starid_links` of its `MERGER_BOXES`, cis100 + cis25).
