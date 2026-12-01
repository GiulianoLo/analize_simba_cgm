# q6_radial_av — radial A_V: do redder centres mean a higher DGR and a specific evolutionary path?

Q6: the attenuation of the m25 RT sample — dust_on / dust_off radiative transfer, the CIGALE fits of the mock
photometry — and what it says about where the surviving dust sits. The division is the Q4 peel (`peel_labels`); the
AGN coupling classes and the X-ray classes of the source notebooks are gone (user decision 2026-12-01). Shared setup in
`_q6.py` (the peel on the RT sample, the anchor-epoch ISM from the caesar catalogue). Knobs in `params.toml` (one
section per notebook; red_cores also reads the m25 chain's `[common]` of projects/pipeline/params.toml). Built by
`tools/restructure/build_q6.py`.

| notebook | was | reads | writes |
|---|---|---|---|
| `red_cores.ipynb` | powderday_flux Parts 7a, 7f, 8b-8g, 8i-8o, 8p0-8p2, 8p4-8p7 | the pipeline's selection, flux catalogs, `annulus_ism_truth`, `aperture_truth`, the CIGALE region runs, the Stage-0 cutouts, the anchor caesar catalogs, `peel_labels` | **`attenuation_vs_ism`** (7a), **`cigale_region_results`** (7f), **`annulus_av_allincl`** (8b), **`annulus_kinematics`** (8j0) in `output/cis25/tables/`; figures in `output/box_resolution/q6_radial_av/red_cores/` |
| `av_test.ipynb` | paper_figures Parts 3, 4 (views V8, V9); paper_xray Sections 2, 3, 6 (the same figures under the X-ray classes) | `ks_tracks`, `annulus_av_allincl`, `annulus_ism_truth`, `aperture_truth`, `annulus_kinematics`, `powderday_selection`, `peel_labels` | `output/box_resolution/q6_radial_av/av_test/` |
| `analogues_av.ipynb` | analogues_specphot_almac11 Parts 7, 8, 9a-9e (+ Part 0 setup, Part 5's dust-mass adoption) | the ALMA-C11 CSV, `almac11_specphot/` (selection, union, source map, the RT trees) | the CIGALE run tree + figures in `output/cis100/almac11_specphot/` |

## Run order

1. The m25 pipeline (projects/pipeline README: selection, cutouts, RT, `m25_cigale` incl. 8a / 7e / 7d) and
   `peel_labels` (projects/q4_dgr_split/the_split.ipynb with `WRITE_PEEL_LABELS = true`; until then every quenched
   galaxy is `unlabelled` / `other QGs`).
2. **cluster** `red_cores`: 7a (needs the caesar catalogs + the cutouts), 7f (after the CIGALE region runs), 8b
   (`OVERWRITE_ANNULUS_AV` after a new RT), 8j0 (the cutouts; cached), then 8c onwards in order (8c → 8e → 8i → 8j → 8m →
   8p0 ...: later cells check what they need in memory).
3. `av_test` (after `ks_tracks` and the 8b / 8j0 products).
4. `analogues_av`: the cluster (the selection tables, the source map, the RT trees); Part 9b writes the CIGALE run dirs
   and prints the `sbatch` line, 9c-9e after the array finishes.

## Not ported (the user's decisions of 2026-12-01)

- The AGN coupling-class and X-ray-class divisions (paper_figures Parts 3-4, paper_xray Sections 2, 3, 6, every class
  panel of powderday Part 8); powderday 8p3 (the coupling ladder) and 8p6a (the epoch coupling classifier).
- powderday Part 8h (T6, the shape clock); dust_attenuation_vs_bt_z03 (whole notebook, incl. Part 4).
