# visuals — the pictures of the galaxies

No science question of its own: the notebooks that draw galaxies (restructure step 7, 2026-12-01, process map
section *visuals*).

| notebook | from | inputs | outputs |
|---|---|---|---|
| `gallery.ipynb` | starburst_vs_aging Part 8 (view V4; kappa Part 8 + agn_states Part 24 merged) + Part 8s (the SEDs) | `ism_prediction_catalogue`, `anchor_histories`, `critical_points`, `peel_labels`, cis25 `reduced_particles`; Part 2 the SEDs of the `ba_gallery` RT set + `sed_quenched_regions` | `output/box_resolution/visuals/gallery/` (grids, singles, `gallery_rows_<box>.csv`, `gallery_z0_plan_<box>.hdf5`, `gallery_seds_<box>/`); Part 2 `rt_keys_ba_gallery.csv` |
| `galaxy_movie.ipynb` | agn_feedback_view section 9 (fix: an efficient time-GIF) + section 4 (the vr map) | as the gallery (+ `gallery_rows_<box>.csv` with `GALAXIES = "gallery"`) | `output/box_resolution/visuals/galaxy_movie/movie_a<anchor>_g<gal>_<box>.{gif,csv}`, `movie_plan_<box>.hdf5` |
| `multiscale_figure.ipynb` | multiscale_figure sections 1, 2, 5-9 (section 3 + 4 -> the RT campaign) | cis25 snapshot + caesar catalogue (`SNAP`), the SEDs of the `multiscale` RT set + `sed_quenched_regions` | `output/box_resolution/visuals/multiscale_figure/`; `rt_keys_multiscale.csv` |

`_vis.py`: the branch pass (view V1) on the Q4 sample with the peel groups, shared by gallery and galaxy_movie.
Knobs: `params.toml` (`[common]` = the Q4 sample values: keep them equal to `projects/q4_dgr_split/params.toml`).

**The RT of a picture** (gallery Part 2, multiscale section 3): the notebook writes its galaxies to the `rt_keys`
product (`output/<sim>/tables/rt_keys_<set>.csv`); `projects/pipeline/rt_campaign.ipynb` with
`CAMPAIGN = "galaxies"`, `SET = "<set>"` plans (done / reused from the m25 campaign / to run), extracts the region
cutouts and stages dust on + dust off (`rt.campaign`, the preflight checks every master).

**On the cluster**: every render needs py-sphviewer and the reduced cutouts; Part 2 of the gallery needs hyperion
(the pd39 kernel). The library: `histories.gallery` (epochs, pickers, `chain_frames`, `cutout_plan`),
`plotting.gallery.view_gallery`, `plotting.movie` (`render_frames`, `view_movie`), `rt.campaign.write_keys`.
