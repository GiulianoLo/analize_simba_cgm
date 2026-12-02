# visuals — the pictures of the galaxies

No science question of its own: the notebooks that draw galaxies (restructure step 7, 2026-12-01, process map
section *visuals*).

| notebook | from | inputs | outputs |
|---|---|---|---|
| `gallery.ipynb` | starburst_vs_aging Part 8 (view V4; kappa Part 8 + agn_states Part 24 merged) + Part 8s (the SEDs) | `ism_prediction_catalogue`, `anchor_histories`, `critical_points`, `peel_labels`, cis25 `reduced_particles`; Part 2 the SEDs of the `ba_gallery` RT set + `sed_quenched_regions` | `output/box_resolution/visuals/gallery/` (grids, singles, `gallery_rows_<box>.csv`, `gallery_z0_plan_<box>.hdf5`, `gallery_seds_<box>/`); Part 2 `rt_keys_ba_gallery.csv` |
| `galaxy_movie.ipynb` | agn_feedback_view section 9 (fix: an efficient time-GIF) + section 4 (the vr map) | as the gallery (+ `gallery_rows_<box>.csv` with `GALAXIES = "gallery"`) | `output/box_resolution/visuals/galaxy_movie/movie_a<anchor>_g<gal>_<box>.{gif,csv}`, `movie_plan_<box>.hdf5` |
| `qg_pair_movies.ipynb` | user request 2026-12-02: two QGs observed at z ~ 0.7-1.2, one disky (preferably dusty) and one spheroidal (preferably dust-poor), both with major + minor mergers in the movie | as `galaxy_movie` (+ cis25 `starid_links`) | `output/box_resolution/visuals/qg_pair_movies/qgpair_<class>_a<anchor>_g<gal>_<box>.mp4` (face-on + edge-on rows, from `PRE_JET` snapshots before the jet past the observation to the first gas-free snapshot, `TO_GAS_END`), `qgpair_candidates_<box>.csv`, `qgpair_plan_<box>.hdf5` |
| `multiscale_figure.ipynb` | multiscale_figure sections 1, 2, 5-9 (section 3 + 4 -> the RT campaign) | cis25 snapshot + caesar catalogue (`SNAP`), the SEDs of the `multiscale` RT set + `sed_quenched_regions` | `output/box_resolution/visuals/multiscale_figure/`; `rt_keys_multiscale.csv` |

`_vis.py`: the branch pass (view V1) on the Q4 sample with the peel groups, shared by gallery, galaxy_movie and
qg_pair_movies (+ `jet_window`, `gas_end_leg`, `pair_candidates`: the jet-to-observation window, its forward leg to the
first gas-free snapshot, and the disky / spheroidal candidates).
Knobs: `params.toml` (`[common]` = the Q4 sample values: keep them equal to `projects/q4_dgr_split/params.toml`).

**The RT of a picture** (gallery Part 2, multiscale section 3): the notebook writes its galaxies to the `rt_keys`
product (`output/<sim>/tables/rt_keys_<set>.csv`); `projects/pipeline/rt_campaign.ipynb` with
`CAMPAIGN = "galaxies"`, `SET = "<set>"` plans (done / reused from the m25 campaign / to run), extracts the region
cutouts and stages dust on + dust off (`rt.campaign`, the preflight checks every master).

**On the cluster**: every render needs py-sphviewer and the reduced cutouts; Part 2 of the gallery needs hyperion
(the pd39 kernel). The library: `histories.gallery` (epochs, pickers, `chain_frames`, `cutout_plan`),
`plotting.gallery.view_gallery`, `plotting.movie` (`render_frames`, `view_movie`), `rt.campaign.write_keys`.
