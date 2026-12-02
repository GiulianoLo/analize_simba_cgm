# Restructure plan: steps 4-9

Agreed target (2026-10-21): `simbanator/` organised by task; notebooks grouped in `pipeline/`
(shared cluster products), `projects/{ism_distribution, ism_history, divisions, observables,
visuals}` and `archive/`. Placement rule: used once -> stays in its notebook; reused inside one
project -> `projects/<p>/_helpers.py`; used by two projects -> library. The per-function and
per-section decisions live in the triage page (https://claude.ai/artifact/5y7gDUGPC3TL3WWPxPiuBb).

Done: steps 1-2 (repo clean-up, task layout, commit 70e87a3) and step 3 (notebook functions
lifted into the library, commits a01a845..f652e68, see `restructure_step3.md`). All work stays
on branch `restructure` until step 9.

## Decisions (2026-10-22)

| id | decision | affects |
|---|---|---|
| D1 | SFR = 0 snapshots do NOT count: a zero SFR is below resolution, not a measurement. Library default `keep_zero=False` (flipped 2026-10-22). Checked on the 2026-09-02 variants table (`qt_smoothing_variants.csv`): at `smooth_window=1` dropping the zeros keeps the log(tau_q/t_H) bimodality (dBIC cis100 +1560 vs +1465 kept; same modes and trough); the smoothing, not the zeros, is what decides the fast mode | step 5 |
| D2 | A non-accreting BH (f_Edd = 0) is DORMANT: `jet_weight(require_accretion=True)` (already the library default). The x_coup products of paper_ism_prediction Part 6 used the other convention and change when rebuilt | step 5 |
| D3 | No rebuilds now. The frame-bug products (`reduced_profiles_cache_*`, box_resolution Part 3) and the D1/D2-affected products are flagged stale in the registry and rebuilt later, in one pass | step 5, rebuild pass |
| D4 | NO default division. The divisions project holds named, optional schemes (e.g. by X-ray injection, by AGN activation); an analysis opts into one by name. The label table has one column per scheme and no default | step 6 |
| D5 | The uncommitted Aug-Sep work is what the final analysis used: it is integrated into the package. The cluster copies of the four modified notebooks are newer than the local ones and are the source of truth (see step 4) | step 4 |
| D6 | `restructure` merges into `main` only after the full reshaping, the regenerated outputs and the checks | step 9 |

## Step 4: products registry, repo root, job scripts

Status (2026-10-22): done except the cluster deploy (see the last bullet).
- Triage coverage: all 883 triaged names checked; the only notebook definitions the triage never saw are
  `_double_exp18` / `_fit_double_exp18` (dusty_qgs, single use: stay) and 4 in sph_visual (archived).
- The 4 old test failures fixed: `Simba(data_dir=...)` now loads the bundled snap -> z map (every SIMBA box
  shares it); the ks_tracks test fixture writes the 2026-09-02 `nh` / `zgas` fields.
- `io.paths.repo_root / output_dir / data_file` (config `"paths"` section optional); the task modules'
  `getcwd()` defaults now go through `output_dir()`.
- `io.registry` (38 products, CONVENTIONS) + `io.products` (path / require / read / dependents /
  stamp / provenance / check / table); the D1-D3 stale flags are on the affected entries.
- In-memory crossings: `docs/restructure_step4_crossings.md` (69 data, 38 style, 27 leaked names).
- Jobs: `build_profiles_job` imports gas_components / nh_from_density / gas_temperature / header_units /
  frames from the library (checked bit-identical against the committed copy); the reduced job imports the
  library directly; `find_progen_m25_job` reads the cis25 paths from the config; outputs via `output_dir`.
  `submit_*.sh` use `$SLURM_SUBMIT_DIR` and `$CONDA_BASE` (default ~/miniconda3). `submit_flux_extraction.sh`
  calls a `run_extract_flux.py` that no longer exists (legacy, archived in step 8).
- `pyproject.toml` 0.3.0 (+pandas, tqdm; astroquery in [sed]; package data = rt/masters), `setup.py` a
  shim, `environment.yml` for pd39.
- Not yet: writers do not call `products.stamp` (step 5, when the notebooks switch to the library);
  deploy of the package + jobs to the cluster (diff first).

- D5, done 2026-10-22 (uncommitted): every notebook whose cluster copy was newer was pulled
  (agn_states_dusty_vs_pure, box_resolution_comparison, dust_attenuation_vs_bt_z03, ks_tracks,
  noxray_analogues, paper_figures, paper_ism_prediction_boxes, paper_xray_classes,
  powderday_flux, starburst_vs_aging; the local copies are in `backups/notebooks/*.pre-clusterpull.bak.ipynb`).
  Code differences were knob values and commented-out titles only; dusty_qgs's cluster copy equals
  the committed one. Still to do: triage and lift the functions the triage has not seen
  (dusty_qgs Part 19: `_km19`, `_logrank19`, `_cross19`, ...; noxray Part 6 additions), and commit
  with the local-only work (analogues_specphot_cis100/_rt/cis25, peel_collage_*.py, the almac11
  orientation table, tests/test_rendering_frame.py).
- Fix the 4 tests that already failed before the restructure (test_io snapshot->z mapping x2,
  test_ks_tracks vel/backfill field sets x2).
- `io.paths.repo_root()` (from the config, not the working directory) and `io.paths.data_file(name)`
  for `obs_data/`, filter `.res` files and the RT masters. Required before any notebook moves:
  20 notebooks use `getcwd()`, 7 import `ks_tracks_lib` from the root, 9 read `obs_data/`
  relatively, 2 read `ALMA_band6.res` from the root.
- `io.products` registry: one entry per shared product with
  `name -> path template, producer (notebook part or job), depends_on, key parameters`.
  `products.path(name, **tags)`, `products.read(name, ...)`, and a missing file names its producer.
- Provenance: every writer stamps git hash, library version and the key parameters
  (`keep_zero`, `require_accretion`, gate, frame convention) into the file attributes;
  `products.check(name)` compares them with the current defaults and lists stale descendants
  through `depends_on`.
- Inventory the values that only live in memory but are read by another part
  (e.g. residual_dust's `t_infall`, `overdens`). Every one that crosses a future notebook boundary
  gets written as a product with a registry entry.
- Job scripts (`build_profiles_job.py`, `build_reduced_particles_job.py`, `find_progen_m25_job.py`)
  import the library (`build_profiles_job` still has its own `_components`) and resolve paths
  through the registry; the `submit_*.sh` wrappers lose their hard-coded root paths.
- `pandas` into the `pyproject.toml` dependencies; an `environment.yml` describing the pd39 kernel
  (and noting `statsmodels` as absent).

## Step 5: notebooks import the library (in place, no moves)

Resume checklist (written 2026-10-22, end of step 4):
- Nothing is deployed since step 3: the cluster package is the step-3 state (its `histories/events.py` is
  even pre-D1, `keep_zero=True`). Deploy steps 4 and 5 together, after diffing every file against the
  cluster copy (the cluster notebooks are edited live: knobs).
- Function map notebook -> library: the triage page CODE list (`dest` = `lib:<module>`) plus the renames
  in `restructure_step3.md` (e.g. `_ztag` -> `io.z_tag`, `paper_save` -> `plotting.save_figure`,
  `_silverman` -> `stats.silverman_test`). Project-level helpers (`dest = project:<p>`) are NOT
  library functions: they stay in the notebook until step 7 creates `_helpers.py`.
- Paths: replace `os.path.join(os.getcwd(), "output", ...)` with `products.path(...)` for registry
  products and `io.output_dir(...)` otherwise; `obs_data/...` and the `.res` files via `io.data_file`;
  `import ks_tracks_lib as kl` -> the library modules (`ks_tracks_lib.py` is a re-export).
- Every cell that writes a registry product calls `products.stamp(path, name, <conventions used>)`.
- D1 / D2 change results: a notebook that relied on `keep_zero=True` (paper_ism_prediction Part 6) or
  `require_accretion=False` (its x_coup) gets the new convention; its products stay flagged stale (D3).
- Order suggestion: pipeline producers first (powderday_flux, ks_tracks, quench_mode,
  paper_ism_prediction_boxes), then the readers.

- Follows D1-D3. Each notebook switches from its own copies to `simbanator` imports, one notebook
  per commit, backed up first (`backups/notebooks/<nb>.pre-step5.bak.ipynb`).
- Product regression check: a cluster-side script re-runs the pure-build parts with the library
  and compares the new product against the existing one (columns, values to tolerance). Expected
  differences are only the ones D1-D3 introduce, and they are listed per product.
- No rebuilds (D3): the products D1-D3 change are marked stale through the registry and rebuilt
  later in one pass, with everything `depends_on` lists below them.
- Cluster copies: diff each one immediately before deploying, merge live knob edits.

Progress (2026-10-23):
- Done, one commit each: powderday_flux_quenched_m25 (69a252d), ks_tracks_quenched_m25 (bdf6bf0),
  paper_ism_prediction_boxes (f25ee9b). Not yet run on the cluster.
- Pattern: a notebook function whose body is a library function with the notebook's own constants
  bound (N_BOOT, PLOTDIR, the cut values, ...) is kept under its name as a one-line call to the library,
  so the call sites and the cells that check for helper names (`for _need in (...)`) do not change;
  otherwise the def is removed and the call sites call the library. The x_coup / w_jet formulas go
  through one `XCOUP` dict per notebook (`agn.xray_coupling(..., **XCOUP)`).
- Skipped on purpose: quench_mode_vs_sigma_gas. 34 of its 48 sections are archive, including its
  Part 0 setup and Part 2 machinery, which its 7 live sections run on; converting it in place would
  rewrite code step 7 replaces (the live sections become pipeline / project notebooks on the library).
  Its profile cache keeps the frame-bug stale flag.
- Kept in their notebook (not config-driven): paper_ism_prediction's `cat_path` / `progen_main` /
  `_read_hist` (they follow the notebook's SIMBA_SHARE knob, so a local run can point at the mount).
- Registry fix: `ks_postsft_map` is `{sim}/ks_tracks/ks_postsft_map.csv` (no classifier suffix).
- Library: `particles.grains.hydrogen_fraction` + `T_HOT` / `T_COLD` (from build_profiles_job).
- Visible change: ks_tracks' ALMA-C11 legend second entry reads "unresolved: Sigma lower limits".
- Readers done (2026-10-23, one commit each, not yet run on the cluster): agn_states_dusty_vs_pure,
  dusty_qgs_kappa_selection, starburst_vs_aging, noxray_analogues, paper_figures_quenched_m25,
  paper_xray_classes_m25, box_resolution_comparison, analogues_specphot_almac11 (+ _rt),
  analogues_specphot_cis100_rt_agn, powderday_flux_quenched_m25_rt, multiscale_figure,
  agn_feedback_view, merger_tracking. The cluster copies were identical to the local ones when the
  conversion started.
- How they were checked: every notebook whose inputs are product tables was run cell by cell, old vs
  new, on local copies of the cluster products (scratchpad harness): all written tables identical
  (agn_states, kappa, starburst, noxray, paper_figures, paper_xray). Parts that need particle files,
  catalogues, hyperion or sphviewer were checked for parse + names and, where possible, side by side
  on synthetic inputs (the RT readers with a stand-in hyperion reader, the SFH archive, the grain
  clocks, box_resolution's read_cat on a real catalogue through the mount).
- Intended differences: box_resolution_comparison's face-on profiles are now in the right plane
  (pos @ evecs; re-run Part 3); multiscale_figure's full-box scale bar reads "5 Mpc"; wilson is the
  clamped library version (float rounding at k = n); agn_feedback_view's f_Edd uses the library's
  Msun (0.03 %). Library fix: photometry.anchor_av skips NaN sightlines (the notebooks' groupby did).
- Kept in their notebook on purpose: starburst's _ks_rel (draws its own KS_RELATIONS knob),
  paper_xray's auc_of (0.5 on a constant score; stats.mw_auc gives NaN), multiscale's panel_label and
  load_sed, the yt readers of agn_feedback_view, the almac11 source-map rtout_path.
- Registry: kappa_dust_regrowth_nodes (read by starburst 6b/6c/9) has no current producer: the
  current kappa Part 17 writes kappa_<box>_growable_gas_nodes instead; the cis25 file on the cluster
  is the only copy (decide: re-create the writer or move starburst to the growable-gas table).
- Found, pre-existing (not caused by the conversion): paper_xray_classes Part 0 asserts that
  tau_q / t_QT of the boxes' classes equals the m25 selection's; on the current cluster products it
  fails (max 0.44 dex over 257 galaxies), so the notebook stops there in both versions. Section 5d
  (cell 19) raises IndexError in both; starburst cell 55 needs PF7B_BT (undefined in both).
- Skipped on purpose (mostly / wholly archive; step 7-8 handle them): analogues_specphot_cis100,
  analogues_specphot_cis100_rt, analogues_specphot_cis25, sed_critical_epochs,
  dust_attenuation_vs_bt_z03, quench_mode_vs_sigma_gas; residual_dust_quenching still to confirm
  with the user (33 of 59 sections archive). They keep the legacy imports (the shims stay until step 8).
- Per notebook: back up to backups/notebooks/<nb>.pre-step5.bak.ipynb; write a transform script with
  asserted per-cell replacements (backups/step5_tools/, gitignored; step5_common.py holds the shared
  helpers); run `python backups/step5_tools/check.py <nb> <out.py>` (parse + pyflakes undefined
  names + leftover legacy imports) and pytest; one commit per notebook.
- Deploy: steps 4 + 5 together, after diffing every cluster copy (gvfs mount) and merging live knob
  edits; the cluster needs config/simulations.json (or keeps reading the old hidden file, with a notice).

## Process map (2026-11-27): steps 6-8 now follow its decisions

The process map (page https://claude.ai/artifact/1Gg99TUeC5tEE93y2T2EpP, sources in `tools/process_map/`,
export in `docs/process_map.md`) replaces the October triage for steps 6-8. It records one decision per item:
notebook sections, copied functions, tests, legacy files, gaps and stale products.
- Decided 2026-11-27: projects = the six science questions Q1-Q6 + `pipeline/` + `visuals/` (replaces the five
  projects below). Live divisions: quenching time / mode and kappa_gas / peel. AGN coupling / X-ray and
  dose x extent / routes are tested and rejected: one comparison panel each; their AGN quantities stay.
- residual_dust_quenching and quench_mode_vs_sigma_gas: mine the Q1 / multi-z pieces, then archive.
- The section-level copies become shared views V1-V11 (+ R1 RT staging, H1 anchor histories, A1 analogues):
  one function per view that takes the division label (D4).
- Re-run: `python tools/process_map/inventory.py && python tools/process_map/propose.py`, then republish the
  page. After the user decides, dump the `decisions` collection and run
  `python tools/process_map/export.py --decisions <dump>/decisions`.

### Decisions read 2026-11-28 (144 of 637 items; the rest stay as proposed; `docs/process_map.md`)

- Delete instead of archive almost everywhere: git history is the archive (no `archive/` folder for those).
- The five stale/rejected products leave the registry and the analyses; `powderday_selection` is REBUILT
  (on the star-ID branches, D1/D2 conventions). The old files on the cluster stay where they are.
- G2: mergers from particle links (every progenitor, not caesar's two). G3: one critical-point recipe, the
  newest one from starburst_vs_aging. G4: anchor histories as a job that also runs locally. A1: each
  analogue survey stays its own notebook. V4: a generic gallery (the caller picks the galaxies).
  agn_feedback_view: deleted, but an efficient time-GIF of one galaxy across snapshots goes to visuals.

### Progress 2026-11-28 (branch omega-feasibility, uncommitted, not deployed)

- G1 DONE: `simbanator/histories/links.py`, product `starid_links`, convention `tree_links = "starid"`;
  `main_progenitors` / `main_descendants` / `HDF5BuildHistory` take `links=` ("starid" default, "progen").
  A missing links file raises, naming the job. `progenitors_anchor` / `progenitors_most_mass` flagged
  stale (G1). Job `build_starid_links_job.py` + `submit_starid_links.sh <sim>`.
- G2 DONE: `histories.mergers.starid_mergers` / `branch_mergers` (merger = non-main contributor whose
  descendant is the galaxy; mu at the satellite's peak mass within `peak_window`, Rodriguez-Gomez 2015).
- Tests: `tests/test_starid_links.py` (toy run); 138 pass. NOT yet checked on real catalogues (the mount
  was down): run `sbatch submit_starid_links.sh cis25` and compare `cur/main` with the progen_links.
- G3 DONE: `histories.events.EVENTS` / `critical_points` / `dedup_branches` / `events_table`, product
  `critical_points` (`box_resolution/events/critical_points_<box>.csv`, params keep_zero + smooth_window, the
  AGN knobs stamped), job `build_critical_points_job.py <box>` + `submit_critical_points.sh`. The recipe is
  starburst_vs_aging Part 1 (AGN onsets, anchor, broken chains, fingerprint) with SFT / QT computed in place
  (quench_event, as Part 6a ran it), so the events no longer depend on `ism_prediction_agn_classes` (the
  rejected AGN-class division). Checked on the cluster's cis25 / cis50 / cis50nox histories: every AGN event,
  t_anchor / t_first, the jump and the fingerprint are bit-identical to Part 1 (2,422 branches); SFT / QT / tau_q
  are bit-identical to the cluster's Part 6a CSV with keep_zero=True, and under D1 (keep_zero=False, the
  default) 7 % / 27 % / 0.4 % of the rows move (median 1-2 Myr; 6 cis50 branches lose their event).
  `ism_prediction_histories` flagged stale (G1: walked on caesar progen). Tests: `tests/test_critical_points.py`.
  Not deployed, not run on the cluster; no notebook reads the product yet (that is the views / step 7).
- G4 CODE DONE (not verified on real data, not deployed): `histories.properties.anchor_histories` /
  `write_anchor_histories` / `read_history_columns` / `ladder_missing` (+ `ANCHOR_HISTORY_COLUMNS`,
  `ANCHOR_END_SNAP` = Part 6a's HIST_COLS / END_SNAP, the same ladder for every box), product `anchor_histories`
  (`box_resolution/histories/anchor_histories_<box>.hdf5`, same layout as `ism_prediction_histories`), job
  `build_anchor_histories_job.py <box> [--links progen] [--anchors ..] [--galaxies csv] [--out ..]` +
  `submit_anchor_histories.sh`; default sample = the Part 0 quenched rule on `ism_prediction_catalogue`.
  Test: `tests/test_starid_links.py::test_anchor_histories_on_starid_links` (143 pass).
  CHECKED 2026-11-28 on the cluster (staged copy `~/analize_simba_cgm/staging_g4`, live package untouched):
  `--links progen` reproduces `ism_prediction_histories_<box>.hdf5` bit for bit for cis25 / cis50nox / cis100
  (every anchor, every dataset; `cmp_histories.py`, needs `HDF5_USE_FILE_LOCKING=FALSE` on the login node).
  cis50 pending: the cluster config pointed it at `SIMBA_50/s50/Groups` (gone; the catalogues are in
  `SIMBA_50/Groups`).
  User decisions 2026-11-28: (a) cis50 / cis50nox have NO particle files on the cluster (no space) -> their
  main branches use caesar progen, as an explicit per-box default (`registry.TREE_LINKS_BY_BOX` /
  `tree_links_for`, stamped); star-ID links only for cis25 / cis100; (b) m25 has no snapshots 10-18 -> on
  star-ID links the walk STOPS at the earliest links file (`links.starid_floor`, 19 for m25): anchors 78-95 end
  at 19 instead of 10-17 (`end_snap` / `end_snap_requested` attrs per anchor group), no switch to progen.
  Fixed the same day in `build_starid_links_job.py` / `links.galaxy_star_ids`: pairs need both SNAPSHOTS (not
  only catalogues), and an empty early catalogue (no `galaxy_data`) = 0 galaxies (it crashed task 0 of the
  cis25 and cis100 runs).
  G4 VERIFIED 2026-11-30: all four boxes built on the cluster (`output/box_resolution/histories/
  anchor_histories_<box>.hdf5`, from staging_g4); star-ID vs progen: cis25 43/374 chains differ, cis100
  5/13,740, cis50 / cis50nox 0 (progen by design). Spatial-continuity QC (`histories.continuity`,
  `check_branch_continuity_job.py`, product `branch_continuity`; jump = step residual vs the velocity
  prediction > max(30 kpc, 5 r_half), typical step 1 kpc, p99 4-10 kpc): cis25 star-ID 0 % jumped chains vs
  progen 3.7 % (10 % of satellites; links to catalogue index 0-2 up to 1.5 Mpc away); cis100 0.2 % on both
  (0.7 % of satellites), cis50 0.1 %, cis50nox 0.7 % = the satellite blended into its host for one snapshot
  (residual 30-100 kpc, M* +0.7-1.2 dex one step back): both links follow the host; not fixed (open option:
  skip the blended snapshot).
  2026-11-30 fix in `mergers.starid_mergers` (G2): a "satellite" whose star-ID branch runs back into the
  main branch within peak_window is a FRAGMENT (a star clump caesar split off the galaxy for a few snapshots)
  - before, its peak mass was the galaxy's own, mu = 1, and one cis25 central at 134 had 2,744 "major
  mergers" in 24 steps; now kind = "fragment", mu from its own snapshots. Visual QC scripts:
  `plot_galaxy_track.py` (one galaxy + its satellites) and `plot_volume_tracks.py` (every galaxy in a
  sphere, both links, merged galaxies dashed).
  2026-11-30 non-reciprocal links: `links.nonreciprocal` + `count_nonreciprocal_links_job.py`. cis100: 0.58 % of
  main links (M* >= 1e9) non-reciprocal (satellites 1.96 % per step, centrals 0.03 %); 331 / 13,740 anchor chains
  cross one, only 24 of them caught by the continuity check (the rest = blended near-equal pairs, mass ratio ~2,
  too close to jump). FIX (opt-in, links="starid_skip"): `links.skip_links` matches each flagged galaxy 2..kmax
  (3) snapshots back, accepted only if reciprocal over the gap (k = -1: born here, the branch ends; 0: untestable,
  one-step link kept); `build_starid_skip_links_job.py` writes `skip_<snap>.hdf5` next to the links;
  `trace_main_branches` jumps over the blended rows (NaN), `continuity.step_residuals` measures across the gap.
  VALIDATED 2026-11-30 on cis25 + cis100 (continuity: ~0 mislinked chains; the one cis25 flag was a satellite
  at pericentre -> continuity now needs |dlog M*| >= 0.3 for a mislink, else "off-track"; volume plots clean)
  and made THE DEFAULT: CONVENTIONS tree_links = "starid_skip" (cis50 / cis50nox stay progen). Products built
  on plain starid (anchor_histories cis25 / cis100) now read stale -> rebuild, then critical_points.
  Old item: the star-ID links do not exist yet for any box (0 files on 2026-11-28) -> `sbatch submit_starid_links.sh
  <box>` for cis25 / cis50 / cis100 / cis50nox, then the default (`starid`) build and the starid-vs-progen diff.
- Next: the G4 checks above, then the views.

### Views (step 7) — progress 2026-11-30 (branch omega-feasibility, uncommitted, not deployed)

- H1 (anchor progenitor tables + histories) = G4, done: `anchor_histories` + `critical_points` are the producers.
- V1 (sample, census, branch pass; canonical starburst_vs_aging Part 1) DONE in the library, no new product:
  `selection.anchor_sample` (Part 0's QM: the quenched rule + mass / z / age cuts, anchor columns, the dust
  label `pop`), `histories.branch_pass(box, sample)` -> (F, R) reading `anchor_histories` + `critical_points`
  (events never recomputed), `histories.window_stats` (the P1_WIN / P1_WOFF window + C, computed on request
  instead of baked in), `histories.tracks` (any quantity on any event clock; replaces the T[q][clock] stacks),
  `particles.kinematics.kappa_significance` (the isotropic null). The members kap:P1 / kap:P3 / agn:P1 read the
  same functions (kap:P3's ldtm is the same budget, clipped at the floor there).
- The kinematics now live IN the anchor histories (`ANCHOR_HISTORY_COLUMNS` + kappa_gas / kappa_star / r_gas /
  r_star / mhi / ngas / nstar, radii converted to physical kpc; `cat_idx` = the chain's catalogue index), so they
  sit on the same star-ID chain. The old sidecar `agn_states_kin_histories` walked caesar progen by itself and was
  joined by (snap, anchor id): flagged stale. -> REBUILD anchor_histories for all four boxes (they are stale
  anyway: built on plain starid, the default is now starid_skip), then critical_points.
- Checked against the cluster's `burst_aging/ba_galaxies.csv` (Part 1 run of 2026-10-12) on cis25 + cis50, with
  the old histories + sidecar merged the way Part 1 joined them and its SFT / QT from `ism_prediction_agn_classes`:
  same 154 / 481 branches, 225 of 226 columns identical (rtol 1e-9, NaN = NaN); only `gid` of branches with an
  unmatchable fingerprint differs by name (library `box:snap:gal_id`, notebook `box:row<i>`), `uniq` identical.
  Harness: scratchpad v1/harness.py (not durable). Tests: tests/test_branches.py (160 pass).
- Deviation from Part 1: no P1_FALLBACK (Sigma_H2 never silently becomes f_H2; NaN + a printed warning instead).
- REBUILT 2026-11-30 on the cluster (staging_g4 = local V1 library; old files in
  output/box_resolution/histories/pre_v1_2026-11-30/): anchor_histories for the 4 boxes (cis25 / cis100 on
  starid_skip, cis50 / cis50nox on progen; kinematic columns present everywhere, only mbh / fedd absent at
  early snapshots as before), then critical_points (broken chains: cis25 0 (was 6 on progen), cis100 7, cis50 3,
  cis50nox 5). Checks: cis50 kappa / R50 / N_gas equal the old sidecar on 429,268 / 429,268 cells (the
  comoving -> physical conversion is right); cis25 on 94 % (the rest = chains the star-ID links re-route).
  branch_pass on the new products vs the Oct-12 Part 1: cis25 162 branches (154 before, all 154 still there),
  cis50 481 / 481; lfd_anc identical everywhere; every lsig_h2 / kappa_gas difference at the SFT is a row whose
  t_SFT moved under D1 (median 1-2 Myr) and is therefore read at the neighbouring snapshot.

- V2 (the division picture; canonical dusty_qgs_kappa_selection Part 6, agn:P22 merged, agn:P33 deleted) DONE
  2026-11-30 in the library, no new product: `histories.division` (split_groups / division_fan / axis_profile /
  event_points / plane_walk / rejuvenation_walk / division_summary, `V2_QUANTITIES` = TRACKED + lsig_dust +
  lsig_sfr, both new in `derived_quantities`) + `plotting.division.view_division(runs, label, axis=, cut=, by=)`
  (Fig 1 per box, Figs 2-3 per box in `detail`, paper style, numbers printed). User decisions 2026-11-30: Figs 2-3
  on the branch pass in EVERY box (galaxy-wide Sigma inside R50_gas, kz walked through the events; the 3 kpc core
  versions of the stale KS-track products go to V3), and the axis panel takes label + axis + by.
  Checked locally on the rebuilt cis25 / cis50 products vs the cluster's Part 6 (Sep 9) per-galaxy CSV: label,
  kz_cat and the anchor dust (ldh2 + log 1.36 = Part 6's dh2) identical on 100 % of the common galaxies; gap
  cis50 +1.83 dex (Part 6 +1.88), cis25 +1.59 (+1.70); rho(kz, dust) +0.19 / +0.31 (+0.21 / +0.33).
  FINDING: Part 6's own de-duplication (fingerprint to 5 decimals) kept 79 duplicate cis50 chains (451 vs 372
  galaxies; all 109 V1 merges are the same catalogue chain at every common snapshot): V1's dedup_branches is right.
  Deviations listed in the `histories.division` docstring. Tests: tests/test_division.py (169 pass).
  Not deployed; the notebook still draws its own Part 6 (step 7 replaces the cell).

- V3 (a division in the resolved products; canonical dusty_qgs_kappa_selection Part 7, agn:P23 merged) DONE
  2026-11-30 in the library, no new product: `particles.resolved` (annulus_table, radial_profiles, beam_match = the
  two-tier ALMA-C11 rule, ks_table with the core `lsig_dust`, ks_walk, ks_tail, ks_offsets, burst_contrast on V1's
  F/R) + `plotting.resolved.view_resolved(labels, label, box=, F=, R=)` ((A) radial anatomy, (B) K-S plane, (C)
  printed). The label is a TABLE keyed on (anchor snap, gal_id) - label the quenched anchors only (the view warns
  when a labelled galaxy is also an SF control).
  Checked locally on the cluster's cis25 products vs Part 7's Sep-9 CSV (kz_cat > 5, ROT_MASS off, every quenched
  anchor of powderday_selection): SF controls + rotating side identical on 100 % of the profile cells; the K-S
  walk, the unresolved fractions and the offsets identical except 'end' of the non-rotating side (187 vs 185);
  tail 9 = 9. The only difference: 4 non-rotating anchors ((134,70), (100,11), (100,33), (78,32)) had no event
  under the old finder, so Part 6's chains skipped them; under G3 they have an SFT and V3 labels them (dropping
  them gives 100 % identical profiles). Tests: tests/test_resolved.py (173 pass).
  Open: the resolved products are the m25 notebook's (powderday_selection, flagged D1/D2; the K-S stages are
  ks_track_epochs' own epochs, D1), so a rebuild of the K-S measurements at the G3 critical points changes the
  stage times, not the view. tau_q per side in (C) now reads the G3 events (rotating 0.19, non-rotating 0.06 Gyr).

- V4 (the gallery; canonical starburst_vs_aging Part 8, kap:P8 / agn:P24 merged) DONE 2026-11-30 in the library, no
  new product, GENERIC (the caller picks the rows): `histories.gallery` (gallery_epochs on V1's F/R - the chain's
  own snapshots and `cat_idx`, now carried in R by branch_pass; z0_descendants on the default links through
  trace_main_branches; formation_redshifts; optional pickers windows / pick_pairs (Part 8's "pairs") /
  distinct_rows; cutout_plan for the missing cutouts) + `plotting.gallery.view_gallery(rows, epochs, reduced_dir,
  **P8 knobs)` (composite + maps grids, singles + tables). Not ported: the "median" / "random" / "res"+P8_MATCH
  orders (a sort the caller does).
  Checked locally: the 4 galaxies of the Oct-12 Part 8 gallery get the SAME (snap, gx) at all 20 critical-point
  panels on the star-ID chains + G3 events; zform_age / zform_half identical; zform_first differs for 2 (it is
  the first snapshot of the chain, so bounded by ANCHOR_END_SNAP). Rendering checked only with a stub renderer (no
  sphviewer locally): layout, soft empty panel, singles, tables. Real renders + z0_descendants on star-ID links:
  cluster (not yet run). Tests: tests/test_gallery.py (177 pass).

- V5 (the m25 close-up; canonical starburst_vs_aging Part 7, kap:P5 / agn:P13 / nox:P7 merged) DONE 2026-11-30 in
  the library, no new product: (A) `particles.resolved.zone_stages` (per galaxy x critical point x core / outskirt
  zone; the table V6 will reuse) + `stage_sequences` + `almac11_bands`, drawn by `plotting.resolved.view_sequences`;
  (B) + (C) are V3's `view_resolved` (new options galaxy_tracks / faint / regions, + `ks_regions`);
  `view_closeup(labels, label, box)` = both with Part 7's settings. Walk arrows are now clipped to the axes (V3 too).
  Checked locally on the cluster's cis25 products with the Oct-12 peel labels (ba_peel_members.csv; 12 dusty / 8
  dust-poor are in the K-S tracks), against Part 7's OWN code exec'd on the same inputs: (A) 120 / 120 cells
  identical (medians and bands), (B) 72 / 72 cells identical in N and median (bands differ, up to 0.22 dex: Part 7
  drew one shared bootstrap stream), (C) the track medians and the end-region counts identical. Deviation: V3's
  stage markers (SFT square, QT diamond) instead of Part 7's (triangle, square). Tests: 178 pass.

- V6 (critical-point sequences as a grid; canonical paper_figures Part 5, nox:P8 / pxr:P4 merged) DONE 2026-11-30 in
  the library, no new product, on V5's `zone_stages` (now carries `t_gyr`, the event time): `particles.resolved`
  sequence_grid / interval_changes / kappa_age_tracks + `plotting.sequences.view_sequence_grid(K, lines, columns)`.
  D4: lines and columns are ANY two label maps (Part 5 drew the rejected AGN coupling classes x anchor-A_V terciles,
  per mass sample; the mass samples are now the caller's filter). Checked locally against the cluster's Aug-29 CSVs
  (paper_m25_pt: paper_kappa_sequence / _intervals / _vs_age) with the pt classes of ks_galaxies + A_V terciles:
  1080 / 1080, 432 / 432, 360 / 360 cells identical (medians AND bands); the only difference: frac_negative is now
  computed for the Delta t / t_cosmic rows (Part 5 wrote NaN). Figures paper-style (captions printed); figure B
  no longer shares x between the stage rows and the interval row (fixed a cut-off 'end' point), the Delta t row and
  figure C share y per row. Tests: 179 pass.

- V7 (the ISM grid; canonical paper_ism_prediction_boxes Part 2, nox:P10 / pfig:P6 / pxr:P5b merged) DONE 2026-11-30
  in the library, no new product: `selection.ism_columns` (Part 1's derive without the rejected jet proxy),
  `obs.ism_observations` (ALMA-C11 + controls, Spilker+18 LEGA-C, ADF22-QG1) and
  `plotting.ism_grid.view_ism_grid(groups, refs, obs, grid=, gas_row=, points_max=)`: any groups (boxes, classes,
  sides), references with their own binning, figure G = a one-panel grid; pxr 5b's small groups as points kept.
  Checked locally on the Aug-30 catalogue cache + the m25 pt selection against the cluster's Sep-2
  paper_ism_prediction_boxes.csv: 108 / 108 box-track points, 24 / 24 m25-reference points (medians AND bands,
  once the catalogue is sorted by box/snap/gal_id as Part 1 does - the row order sets the bootstrap draws), 179 /
  179 obs - track offsets identical. Deviation: the reference rows' n_gal is the bin count (Part 2 wrote the group
  size there). Not ported: paper_figures Part 6's model assembly (the m25 CIGALE / particle-aperture rows): that
  frame is the caller's (step 7). Tests: 181 pass.

- V8 (the A_V test on the K-S plane; canonical paper_figures Part 3, paper_xray Sections 2 + 6 merged) DONE 2026-11-30
  in the library, no new product: `particles.resolved` ks_sample (the quenched galaxies of `ks_table`; has_clock = an
  `sft` row, identical to ks_galaxies' column), value_bins (Part 3's terciles, the same edges in every column),
  ks_panel_keys, ks_stage_medians (Part 3's `paper_ks_av_bins.csv`), column_tests (KS + Mann-Whitney, pairs or vs a
  reference), ks_regions(censored="floor") (Section 6's rule: a censored SFR whose floor is below the band counts as
  below) + `plotting.ks_plane.view_ks_plane(K, columns, lines= | values=, split_min=, rows=, regions=)`. D4: the columns
  are ANY label map (Part 3 drew the rejected AGN coupling classes, Section 2 / 6 the rejected X-ray classes).
  Checked locally on the cluster's cis25 ks_tracks_pt + annulus_av_allincl: Part 3 = the Aug-29 CSV on 252 / 252 cells
  with the K-S run's own class labels (with powderday_selection's agn_class_pt the class columns differ: the selection
  was rebuilt on Sep 2, after the CSV); Sections 2 and 6 = their OWN cells exec'd on the same inputs with stand-in
  classes (one class below split_min): 273 / 273 and 75 / 75 cells, region counts per column and of ALMA-C11
  identical. Deviations: V3's stage markers; the long legend / caption of Part 3 replaced by a compact legend + the
  printout; Section 6's in-panel region text printed instead. Fixes on the way: `io.tables.as_str` of an EMPTY object
  column returned floats (an empty panel crashed the stage medians); `plotting.figures.draw_median_track` takes
  `ul_col` (it always read `is_ul`, wrong for the sfr25 / inst columns). Tests: tests/test_ks_plane.py (186 pass).

- V9 (dust and rotation across the annuli; canonical paper_figures Part 4, paper_xray Section 3 merged) DONE 2026-11-30
  in the library, no new product, on V3's `annulus_table` (now also `fgas_ap`, `sig_dust` with the ngas floor,
  `kappa_gas`, `gkey`, `av_join`): `particles.resolved` anchor_values (the anchor M* for the mass samples), age_tracks
  (figure D), zone_ladder (figure E + the per-galaxy core - outskirt contrast), radial_profiles(boot_order="gkey",
  `n_dropped`) = figure F, + `plotting.radial.view_radial(labels, label, box, mass=, mass_samples=)`. D4: any division
  (Part 4 drew the rejected AGN coupling classes, Section 3 the rejected X-ray classes).
  Checked locally on the cluster's cis25 products against the Aug-29 CSVs with the K-S run's own class labels
  (ks_galaxies; the Sep-2 selection relabelled them): paper_radial_profiles 1280 / 1280, paper_dust_vs_age_annuli
  1260 / 1260, paper_core_vs_outskirt 360 / 360 cells identical (medians AND bands, n_gal, n_dropped); Section 3's
  OWN cell exec'd with stand-in classes (one below F_NMIN): 1280 / 1280. Deviations: the kappa reference lines are
  V3's (dashed 1/3, dotted 0.5) instead of Part 4d's 0.3; the long captions printed, not drawn. Tests:
  tests/test_radial.py (189 pass).

- V10 (the feedback around the quenching event; canonical powderday_flux Part 2d, its Part 2e, paper_figures Part 1 and
  paper_xray Section 1 merged) DONE 2026-11-30 as a GENERIC view (user choice 2026-11-30: any division, the rejected
  AGN classifier is one possible label), on V1's branch pass, every box, no new product: `histories.branches.FEEDBACK`
  (wjet, xcoup, lmbh, lfedd floored at 1e-5 added to `derived_quantities`; lfgas, lmdot as before; V1 / V2 outputs
  unchanged), `histories.feedback` (event_ladder, event_track, clock_contrast, bin_means, side_contrasts, V10_EVENTS =
  ign / big / jet / sft / gate / x1 / qt / anc of G3) + `plotting.feedback.view_feedback(runs, label, a=, b=)`;
  `division.division_fan` gained `stat=` (default median). Deviations from Part 2d: G3's events (ignition = the
  first radiative state, ~1-4 Gyr before the SFT, not Part 2d's half-peak BHAR ~0.5 Gyr), D2 w_jet, star-ID chains;
  w_jet / x_coup drawn as side MEANS (0/1-like: the median only steps); markers joined in time order; the six rules,
  sweeps and purities not ported (a rule is now a label column). Not reproducible cell-for-cell (different events and
  chains), so checked for consistency on cis25 with Part 2d's 238 galaxies (-> 135 de-duplicated branches): the
  threshold rule rebuilt from V10's w_pre (mean w_jet over [SFT-1, SFT), 0.1 / 0.5) gives Part 2d's class for 107 /
  135; w_pre Spearman 0.80, 45 of the 51 galaxies with |dw_pre| > 0.05 also moved tau_q (D1 / chains); the story is
  Part 2d's (strong: jet criterion -2.3 Gyr before the SFT, weak -0.1; dw_jet before SFT +0.96, after 0.00; mass
  confound +0.44 dex). Tests: tests/test_feedback.py (192 pass).

- V11 (a division's groups on the quench clock; canonical ks_tracks Part 5 with its 5c, paper_figures Part 2 merged)
  DONE 2026-11-30 as a GENERIC view on V1's branch pass (V10's precedent: any label, every box; the K-S region of the
  track end is one label, read from `ks_galaxies`), no new product: `histories.quench_clock` (add_anchor_z, track_end
  = the anchor or the last snapshot with lfh2 > -4, column_masks, clock_fan with Part 5's galaxy SPREAD or V2's
  bootstrap, values_at "q@end" / "q@<event>" / "log:<col>", group_tests (KS), composition, plane_track,
  control_values = the comparison sample from catalogue rows through derived_quantities, group_summary = Part 5's
  ks_region_properties) + `plotting.quench_clock.view_quench_clock(runs, label, figures=, by=, controls=)`, figures
  timing / agn / dust / kinematics / extent = Part 5's Figs 4-8 and 5c's A / B / C. New branch quantities: `bt_star`
  (caesar stellar B/T, now in ANCHOR_HISTORY_COLUMNS: NaN until anchor_histories are REBUILT) and `lbhs` (log
  M_BH/M*). Checked on the cluster's cis25 products with ks_galaxies (pt) labels, SF controls = the powderday
  selection's SF rows from the catalogue: all 266 galaxies on V1 chains, track-end snapshot identical 266 / 266, the
  track-end medians AND KS p-values of f_dust, kappa_gas, f_Edd, f_H2, R50_gas identical on 16 / 16 cells; with Part
  5's own t_QT the f_dust-age clock tracks have median |d| = 0 (260 / 398 cells identical, the same counts; the rest
  within ~0.07 dex where N > 20, up to 0.45 in the N <= 15 tails: star-ID vs caesar-progen chains). With G3's events
  the timing moves: tau_q -0.44 dex (the same offset as paper_xray Part 0's failing assertion), no galaxy without a
  clock (Part 5: 28), dt_end below vs above p 2e-4 -> 5e-10. Not ported: Fig 8 (d, e), the particle R50(H2) at the
  stages (V8 / V9's products); the anchor kappa_H2 ECDF of annulus_kinematics (V3). unique=False by default (Part 5
  counts each anchor galaxy). Tests: tests/test_quench_clock.py (198 pass).

### Step 7 — pipeline/ (2026-12-01, branch omega-feasibility, uncommitted, not deployed)

User decisions 2026-12-01: pipeline/ first; folders `projects/{pipeline, q1_environment, q2_scaling, q3_agn_mergers,
q4_dgr_split, q5_observable, q6_radial_av, visuals}`.
- The cluster copies of the pipeline notebooks were checked first: code identical to the local ones (the cluster
  copies carry no outputs since the 2026-11-30 checkout). The cluster's nbstripout clean filter points at a missing
  `miniforge3/bin/python3.13`, so `git status` fails there (to fix: re-run `nbstripout --install` from pd39).
- G8: `simbanator.io.params` (`projects/<p>/params.toml`, `[common]` + one section per notebook; tomllib / tomli on
  the cluster's 3.9). `tools/restructure/nbsplit.py` moves top-level literal ALL_CAPS knobs (scalar / list /
  string-keyed dict, assigned once in the cell, not physical constants) to the file with their comments.
- `selection.rt_sample` = powderday_flux Part 2 on `anchor_histories` + `critical_points` + the catalogue cache.
  Checked on the cluster products: the same 266 Q + 266 SF rows; every column identical where the event is
  (81.6 %); t_sft differs on 49 rows (G3 / D1 / chains), agn_class on 17. Old tables kept as `*_pre_starid.fits`
  when `WRITE_SELECTION` is set (default False = compare only). Registry `powderday_selection` now depends on
  anchor_histories / critical_points / catalogue, params + tree_links.
- `projects/pipeline/`: `m25_selection` (Parts 1 -> status of the G4/G3 products, 2 -> rt_sample, 3 funnel, 3b),
  `m25_particles` (4, 4b, 4c), `m25_rt` (5, 6), `m25_cigale` (7, 7b extraction only, 7b2, 7c, 7c2, 8a, 7d0, 7e, 7d,
  caveats), `_m25.py` (Part 0 derived + 0b helpers + make_seds), `params.toml`, README (run order). Built by
  `tools/restructure/build_pipeline_m25.py`; every name resolves (static check), m25_selection Parts 1-3 executed
  locally on copies of the cluster products.
- Deviations: Part 7b's extraction kept (7b2 reads it); Part 8a moved into the pipeline (7d0 needs it); 7e before 7d.
- BUG found + fixed in the moved copy: the step-5 conversion of Part 8a (69a252d) put `if KAPPA_SRC == "fallback":`
  at top level around the whole build (cached run -> NameError; rebuild only on the fallback opacity). The root
  notebook still has it (it stays until its Q6 parts move).
- The root powderday_flux_quenched_m25.ipynb stays until Parts 2b-2e / 7a / 7f / 8 have their Q homes.
- RT campaign notebook DONE 2026-12-01 (uncommitted, not deployed): `projects/pipeline/rt_campaign.ipynb`, built by
  `tools/restructure/build_pipeline_rt.py`; `CAMPAIGN` = almac11 / m25_arms / ceers_agn replaces
  analogues_specphot_almac11_rt / powderday_flux_quenched_m25_rt / analogues_specphot_cis100_rt_agn (cluster copies =
  local, checked). New `selection.analogues` (caesar_arrays, select_analogues, analogue_union, write_union) = almac11
  Part 2; cis100_rt_agn Part 2 = the same with agn_min = 0, no widening. Checked over the mount: all 20 almac11
  rt_selection tables, rt_union (UNION + MEMBERS) and both rt_selection_chab tables reproduced on every column.
  Registry: rt_analogue_union, rt_source_map_almac11, rt_source_map_m25_arms, rt_agnoff_map_ceers.
  `params.load(..., common=False)`; params.toml gets a marked block (`nbsplit.upsert_block`, kept by write_params).
  `WRITE_SELECTION = false` (both m100 campaigns): compare with the tables on disk, write nothing. Deviations in the
  notebook's first cell (reuse by sed_is_complete, STATUS column, extraction rule, ceers selection-file names).
- Committed + pushed 2026-12-01 as e49cae6 (m25 chain + rt_campaign).
- Reduced-particle products DONE 2026-12-01 (uncommitted, not run): `projects/pipeline/m25_reduced.ipynb` (ks_tracks
  Parts 1, 1 QC, 2, 2b, cluster steps, 3, 3 QC, 3b, 3c) + `boxcomp_plan.ipynb` (box_resolution Part 2), built by
  `tools/restructure/build_pipeline_reduced.py` (cluster copies = local). New `histories.ks_epochs` (stage_epochs =
  Part 1 on the anchor_histories chains, gx = cat_idx; postsft_rows = Part 2b) and `particles.cutouts.
  write_reduced_plan / read_reduced_plan`. Part 1 changes: star-ID chains instead of caesar progen; agn_ign / jet_on =
  G3 t_ign / t_jet (V10 precedent; Part 2d's windows were the rejected classifier's); catalogue radii physical; no AGN
  relabel on load. `WRITE_EPOCHS = false`: compare with the cached epochs, Parts 2-3 stay on the cached table.
  The box plan reproduces Part 2's subsample (same SEED and loop order). Tests: tests/test_ks_epochs.py (233 pass).
- jobs/ DONE 2026-12-01 (uncommitted, not deployed): the 10 `*_job.py`, 9 `submit_*.sh` and the 2 link-QC plotters
  `git mv`-ed to `projects/pipeline/jobs/`. Submit from the repository root (`sbatch projects/pipeline/jobs/submit_<x>.sh`;
  logs/ and relative DUST_PLAN paths unchanged); each `*.py` inserts the repo root first on `sys.path` (the old
  `python <job>.py` from the root put the root there, so a staging copy such as `staging_g4` keeps running its own
  package instead of the editable install). Updated: registry producers, tests (233 pass), the pipeline notebooks +
  their builders, READMEs. Root legacy notebooks NOT edited (they still print the old sbatch lines; they move later).
  Left at the root for step 8: `submit_flux_extraction.{sh,py}` (dead: run_extract_flux.py is gone).

### Step 7 — Q4 q4_dgr_split/ (2026-12-01, branch omega-feasibility, not deployed, not run on the cluster)

User decisions 2026-12-01: three notebooks (the_split / origin / paper_figures) + rejected.ipynb = ONE panel
(paper_xray_classes Section 5e, the AUC specificity); the other rejected-division sections are deleted.
- DONE: `the_split.ipynb` (built by `tools/restructure/build_q4.py`; cluster copies of every Q4 source = local).
  `_ba.py` = starburst_vs_aging Parts 0-1 on V1 (anchor_sample + branch_pass + window_stats + tracks), the env-var
  knobs (XRAY_FGAS_MAX, BA_NBOOT, BA_TEST, BA_SILV) are params; output dir `box_resolution/q4_dgr_split`.
- `simbanator.selection.peel` = Part 1b line by line; checked on the cluster products (4 boxes): groups, region masks,
  stage maps, overlaps, restrictiveness table and grp_peel on every branch row IDENTICAL to the exec'd cell. Against
  the Oct-12 cluster run (old histories / events): 3734 galaxies in both, 21 change group (star-ID chains + D1).
  Tests: tests/test_peel.py (241 pass).
- New product `peel_labels` (box_resolution/divisions/peel_labels.csv; WRITE_PEEL_LABELS default false = compare).
- V2 drawn under the peel and under kz_cat > 5 (= the earlier V2 check: m50 +1.83 dex, m25 +1.59); V3 cell untested
  locally (resolved products only on the cluster).
- Fix in the moved Part 1c: error bars clipped at 0 (flat-prior Beta band excludes k/n at k = 0; new matplotlib raises).
- nbsplit: build() takes loaded notebooks; extract_knobs(allow=) for knobs a mode switch re-assigns; empty containers
  in tuple assignments are not knobs.
- Whole notebook runs locally in 39 s on copies of the cluster products (scratchpad run_nb.py, not durable).
- DONE (uncommitted, not deployed, not run on the cluster): `origin.ipynb` = kap Parts 4, 4b, 11, 14, 15, 16 (origin
  Parts 1-5) then agn Parts 16, 35 (Parts 6-7). Two samples, as in the sources: `_kap.py` (kap Part 0 sample, Part 2's
  rule + KCLS_OF, Part 3's `_pass3` line by line -> `H = branch_state()`; knobs `[origin]`) and, after a switch cell,
  `_agn.py` (agn Part 0 + Part 2a `dose_frame()`; knobs `[origin_agn]`). Both STANDALONE (`params.load(...,
  common=False)`): their DUSTY_CUT -4.5 / -4, AGE_MIN 1.5 / 3, P9_FLOOR -6.5 / -8.5 differ from [common]'s.
  Inputs switched to the shared products: anchor_histories (the kinematics from the same groups: `_kinread3` keeps
  its name and layout, the agn_states_kin_histories sidecar + its catalogue walk are gone), critical_points for
  t_SFT / t_QT / tau_q and agn Part 16's parent population (DROP_BROKEN knob). Part 15 FIX: the double exponential
  (knobs, _lslope15/_decay15/_dcurve15, the per-galaxy fit + decay-clock tracks, its contrast rows, block (E), FIG 3/4)
  cut by asserted line-marker cuts; its outputs cleared; its outflow cache still read from box_resolution/kappa_selection.
  agn Part 35's dose `f_x_post` came from Part 28 (Part 22's engine, both deleted): Part 2a now carries f_x_post
  (kap Part 3's definition). Optional blocks fed by kap Parts 9/10/13 (BR9, Z10, D13: Q3) skip themselves.
  Check: the sample / classes / chain counts = kap's last cluster outputs (5151 rows; 608/60/34 rotating), shifts only
  from the products (cis100 SFT 4264 vs 4266: D1; cis25 162 vs 160 chains: star-ID links). Whole notebook runs locally
  in 85 s on product copies (Part 2 / Part 4 outflow / Part 5 CGM skip: cluster-only products). the_split and
  [common] / [the_split] unchanged by the rebuild. 241 tests.
- DONE (uncommitted, not deployed): `paper_figures.ipynb` = sba Parts 10, 10b, 10c, 11, 12, 12b copied with their knobs
  ([paper_figures], PF1_SILV was env BA_PSILV) on `_ba.py`; one cell re-runs the peel (`run_peel`) and compares it with
  the `peel_labels` product (stops on any differing label unless PF_PEEL_CHECK = false; a missing product is not an
  error), then does Part 2 under P2_ADOPT = "peel" only (grp burst / aging / "" from grp_peel, GLAB / GSH = the peel's
  names, PFC = the peel's colours). Checked locally: grp and grp_peel = the_split's full Part 2 on 5136/5136 branch
  rows; the product check passes on a fresh peel_labels and stops on one changed label; 6 figures, 21 s.
- FIX `products.check`: `tree_links` is compared with `registry.tree_links_for(box)` (per run), a {box: links} stamp box
  by box, a list stamp against the links some run uses. Before, every cis50 / cis50nox product stamped "progen" (e.g.
  anchor_histories) and every peel_labels file (the_split stamps a per-box dict) read "stale". tests/test_products.py;
  242 tests.
- DECIDED 2026-12-01 (user): rdq P2 / SII.2 / SIV.5 "mine" are covered by G3 + Part 1c: not ported. rejected.ipynb
  DROPPED (see below). Q4 COMPLETE (the_split / origin / paper_figures). NEXT: the other projects (q1_environment,
  q2_scaling, q3_agn_mergers, q5_observable, q6_radial_av, visuals), then step 8.
- User decision 2026-12-01: NO trace of the AGN coupling-class division (strong / intermediate / weak) in the live
  code; this supersedes the "one comparison panel" of the 2026-11-27 and 2026-12-01 decisions (no rejected.ipynb).
  DONE (uncommitted): `selection.rt_sample` loses CLASSIFIERS / coupling_classes and the agn_class* columns + the
  class counts in its stats (xstr_quench / w_pre / agn_onset stay: continuous measurements); `histories.ks_epochs`
  loses the agn_class column; `particles.resolved` (ks_sample, ks_table, zone_stages) and `plotting.resolved` lose
  the class column and the `cls` path tag; registry: agn_classifier_windows / _tracks and ism_prediction_agn_classes
  removed (and from depends_on), ks_tracks / ks_galaxies read the fixed `{sim}/ks_tracks_pt/` (historical name,
  flagged stale: its agn_ign / jet_on rows are Part 2d's windows); pipeline params lose AGN_CLASSIFIER /
  PRE_THR_WEAK / PRE_THR_STRONG, `_m25.PLOTDIR` = plots/powderday_quenched (no class tag); m25_selection Part 3 =
  the funnel only; m25_cigale catalogue metadata and rt_campaign's census without the class; builders updated and
  checked (m25_selection / m25_cigale rebuild identically). Root legacy notebooks untouched (step 8).

### Step 7 — Q1 q1_environment/ (2026-12-01, branch omega-feasibility, uncommitted, not deployed, NOT run)

User decisions 2026-12-01: Q1 takes the ENVIRONMENT parts of residual_dust (V.3 §7b-7h, Part 8 §7i / §7L / §7N, V.9
§8 setup / 8a / 8b / 8c / 8d, §8h's central + N_sat); §8e-8g are views V1 / V11 (not ported), §8i waits for Q5,
§8j-8n for Q3. Mergers = G2's star-ID mergers (`histories.mergers.branch_mergers`), not merger_tracking's
search-sphere companions (merger_tracking.ipynb goes in step 8). quench_mode Part 4a = the branch pass's `uniq`.
- DONE: `projects/q1_environment/environment.ipynb` (13 cells) + `params.toml [environment]` (44 knobs) + README, built
  by `tools/restructure/build_q1.py` (new cells, no source cell copied whole: the sources ran on residual_dust's own
  progenitor index). Setup = V1's branch pass (TRACKED + FEEDBACK) per box + `attach_environment` (G5), one row per
  galaxy (`uniq`), `qmode` = fast / slow on ltauq < FAST_CUT, halo bins on lmhalo_anc (§7's edges). Parts: 1 the
  environment at ign / jet / sft / qt / anc per halo bin (fractions with the Beta band, else median + bootstrap;
  Mann-Whitney / Fisher table); 2 infall vs SFT (§7L indicators, Fisher, KS, backsplash); 3 SHMR residual (ridge at the
  event redshift) + twins + partial correlations; 4 stacks on t_ign / t_infall / t_qt (25-75 % band, lmhalo also
  relative to the trigger), lead-lags, by SHMR branch, M_halo at the triggers; 5 G2 mergers before / after the SFT.
- Deviations: every box and anchor (not m100 z = 0); G3 events (ignition = first radiative state, no sf_peak / z0);
  §7N overdensity not reproduced (the product's fixed box); §8b's E_AGN dropped, R_gas/R_* drawn as comp; paper style.
- Static check only (every name resolves, pyflakes clean): nothing was run, `environment_histories` is not built yet.
- NEXT: q2_scaling.

### Step 7 — Q2 q2_scaling/ (2026-12-01, branch omega-feasibility, uncommitted, not deployed, NOT run)

User decisions 2026-12-01: two notebooks (scaling = catalogue / branch level, every box; m25_resolved = the m25
particle products); the views under the quenching mode (fast / slow) AND the peel (`peel_labels`), knob DIVISIONS;
quench_mode Parts 6-7 NOT mined (coupling-split or on the face-on-bug profile cache).
- DONE: built by `tools/restructure/build_q2.py`; `params.toml` [scaling] 76 knobs, [m25_resolved] 26; README.
  `scaling.ipynb`: setup = V1 branch pass (TRACKED + FEEDBACK + V11_QUANTITIES; every anchor row, `uniq` kept) +
  qmode + grp_peel (merged by box, snap, gal_id); Part 1 V7 per box x division (catalogue rows of the sides through
  selection.ism_columns, obs.ism_observations); Part 2 V11 per division; Part 3 = sba Part 3b COPIED, looped over
  P3B_DIVISIONS via use_division() (GK / GLAB / GSH / GCOL, F["grp"]; T[q]["sft"] tracks built on demand); Parts 4-5
  = agn Parts 17 / 18 COPIED (they read the anchor_histories groups as HIST_FILE, agn Part 0's wrapper agn_states and
  floors as knobs); Part 6 = rdq IV.4 REWRITTEN on the branch pass (ledger at pk / sft / qt / anc, transition
  fractions, post-QT e-folding on snapshots with dust, standardised OLS with t-test p; no halo bins: Q1's).
  `m25_resolved.ipynb`: reads `ks_tracks` (Part 4a, the writer, stays in ks_tracks: pipeline work, the parallel
  pipeline edits were left alone); ks cells 18-27 COPIED with the AGN scheme replaced by `qmode` / `peel` schemes and
  Figure 2 fast vs slow (QMODE_OF / PEEL_OF on gkey "<anchor snap>_<gal_id>"); V5 (view_closeup) and V6
  (view_sequence_grid, ALMA-C11 bands) per division on the RT quenched anchors; ks conventions copied with the
  coupling-class passages replaced. No trace of the AGN coupling classes in either notebook (code, text, outputs).
- Static check only (every name resolves, pyflakes clean but for f-strings without placeholders in copied cells).
- User 2026-12-01: no Sigma_e (mass-size) axis in V7 - the simulated R_e (0.75 x 3-D stellar half-mass radius of a
  few-particle galaxy) is not the observed projected half-light R_e. Knob `V7_GRID` = age, sSFR columns only.
- User 2026-12-01 (sizes): NO galaxy size where an observer's definition is implied or the size is few-particle:
  Q1 Part 3 drops the `comp` driver; pipeline m25_selection Part 3b drops the van der Wel+14 R_e overlay (caesar R50 =
  3-D half-mass radius, used only for flag_too_large / flag_unresolved; its text said the radii came from the
  histories: they come from the Groups files; figure renamed r50_aperture_qc.png); the_split's displayed quantities
  lose comp / Sigma_H2 (built on R50(gas): caesar has no H2 radius): P1D_Q = kappa_gas, lfh2, lfgas, lssfr, age, lmdot;
  P2_SHOW = kappa_gas @ sft, lfh2 @ jet > sft : max, lfgas @ sft, ltauq; P3_TRK without lsig_h2 / comp (edits in
  build_q4.py). STILL size-based, untouched pending the user: [common] P1_TRK / P1_PKQ = lsig_h2 / P1_MNQ = lr_gas
  (window_stats), paper_figures Figure 3 / 3b (PF3_Q = kappa_gas, lsig_h2, comp; "the gas at the onset"), Q2
  m25_resolved's R50(H2) aperture and the sigdust scheme (R50*), V2's Sigma_dust - Sigma_H2 plane (V2_QUANTITIES).
- User 2026-12-01: the_split Part 2's axis browser (starburst Part 2: KDEs / dips / cuts of scalar axes) is NOT
  ported - its plot is useless; Part 2 is one cell adopting the peel (burst / aging = the peel's upper / lower group,
  names and colours GCOL from the peel). [the_split] loses every P2_* knob (40 -> 23).
- NEXT: q3_agn_mergers.

### Step 7 — Q3 q3_agn_mergers/ (2026-12-01, started)

User decisions 2026-12-01: THREE notebooks - feedback.ipynb (branch level, every box: V10 + its copies pdf 2d/2e,
pfig 1, pxr 1; the X-ray exposure after quenching ism 9 + pxr 5 + nox 9; agn 8 / 9 / 21; ism 4; kap 9 / 12d / 13;
rdq V.1 + the residual_dust §8j-8n AGN block deferred from Q1; a NEW G2 merger part: post-SFT/QT mergers vs the
post-quench gas and dust, fast/slow + peel, cis25 (+ cis100 by knob)); nox.ipynb (nox intro, 1, 2, 2b, 3, 6d);
dust_fate.ipynb (m25 particles: sba 5, 6, 6b, 6c, 13-15, 18; kap 10, 12b, 12c, 17 (+ agn 19 / 20), 18; agn 25 ->
sba 13). DELETED (rejected cuts): agn Part 11 (the three routes), ism Part 5 (AGN states per variant), ism Part 9's
class panels, pxr 5d.
- DONE (uncommitted, not run): `projects/q3_agn_mergers/_q3.py` (dose_table = the continuous AGN dose of B Parts 6a / 9
  on anchor_histories + critical_points with agn.exposure_integrals; t_x1 onset, D1 / D2; cis50nox = would-be dose) and
  `nox.ipynb` (14 cells, [nox] 33 knobs; built by `tools/restructure/build_q3.py`): new Part 0 (dose_table instead of
  the removed products; no size relation / Sigma_e / R_e), Parts 1 / 2 / 2b copied (size axes and agn_class removed:
  Part 1 loses the "extended" criterion, its CDF grid shows log M_gas/M* and log M_BH instead of dlog R_e / Sigma_e,
  Part 2's second plane is kappa* - kappa_gas), Part 3 rewritten (no class block, no onset categories: t_x1 - t_SFT as
  a number), Part 6d copied (anchor_histories, ks_tracks without the class tag) after a setup cell with 6c's quadrant
  helpers and Part 6's cuts. Static check clean; no class / size trace in sources or outputs.
- DECIDED 2026-12-01 (user): kap 9 / 12d / 13 and agn 8 / 21 go to Q4 origin.ipynb (they run on _kap.py / _agn.py);
  agn 9 (routes) and rdq §8j (coupling strength) DELETED; ism 9 (+ its merges pxr 5, nox 9), rdq V.1 and §8k-8n
  DELETED. feedback.ipynb = V10 (fast/slow + peel) + ism 4 (the 50 Mpc variants) + the G2 merger part.
- DONE 2026-12-01 (uncommitted, not run): feedback.ipynb (9 cells, [feedback] 42 knobs: V10 per division, ism 4 on V7
  without Sigma_e + the offsets table, Part 3 = G2 branch_mergers after MERGER_AFTER (qt): merged vs not on the change
  QT -> anchor of lfd / lfh2 / ldg, MW + AUC per division, tracks aligned on the first merger, major / minor). Q4
  origin.ipynb gained kappa 9 / 12d / 13 + agn 8 / 21 (32 cells; parts renumbered 1-12): kappa 9's branch index is now
  the anchor histories' cat_idx (was a caesar-progen walk over the progen_links sidecars, cached in
  kappa_m25_branch_ids: two different chains), a cell rebuilds kappa Part 12's ST12 + _leg12b for 12d, _kap.py gained
  _catcfg3 (Simulation's catalog_dir / file_format) for kappa 13's halo potential, agn 21 no longer selects agn_class.
- User 2026-12-01: dust_fate.ipynb NOT made - none of the m25 dust-fate parts is ported (starburst 5, 6, 6b, 6c,
  13-15, 18; kappa 10, 12b, 12c, 17, 18; agn 19, 20, 25). Q3 = feedback + nox + _q3.py. Q3 COMPLETE (static checks only).
- DONE 2026-12-01 (user): the routes stripped from Q4. origin Part 10 (agn 16) = the DGR under the quenching speed
  only + the r_q bimodality (panels (a) route split, route rows / pairs, best pair, cross-tab gone; outputs cleared);
  _agn.py no longer computes CATS / ROUTES / route_cat / route_grp / DOSE["cat"] / DOSE["grp"]; PF_EX / PF_TQ left
  [origin_agn].
- NEXT: q5_observable.

## Step 6: the divisions project

- D4: `projects/divisions/` defines named schemes (X-ray injection, AGN activation, ...; the
  Comparison sections become schemes or comparisons of them) and writes one label table
  (registry entry `division_labels`: box, snap, gal_id, one column per scheme, NO default).
  Analyses are undivided unless they opt into a scheme by name.

## Step 7: move the notebooks into projects

- Order: `pipeline/` first (it produces what everyone reads), then the projects, then `archive/`.
- Split and merge the 13 live notebooks along the triage's section map with a script working on
  the notebook JSON (nbformat), so cell outputs survive; `git mv` for whole-notebook moves so
  history follows.
- Per project: `_helpers.py` for code reused inside it, `README.md` with its notebooks, the
  products it reads and the ones it writes.
- Parameters (user requirement, 2026-10-22): every knob a notebook uses (thresholds, bins, gates,
  `XRAY_FGAS_MAX`, the P18_* fit limits, overwrite switches, ...) lives in ONE visible, hand-editable
  parameter file per project (`projects/<p>/params.toml` or `.json`, one section per notebook),
  read at the top of each notebook; no knob values buried in analysis cells, no environment
  variables. The values themselves are NOT reviewed during the restructure: they are carried over
  exactly as the cluster copies have them, and the user sets them at the end.
- Cluster cutover per project: freeze the cluster copies, diff, merge knob edits, move both sides
  in the same session; no copies left at the old paths.

## Step 8: archive and remove the legacy

- `archive/`: the May-June notebooks, the Archive / Drop sections, `modules/`, `plot_cgm_stats.py`,
  the old flux-extraction submitters, `notebook_restructure_plan.md` (the June plan for
  residual_dust only).
- Remove the shims (`simbanator/{analysis,sed,utils,visualization,data}`, `ks_tracks_lib.py`)
  once no live notebook or job imports them (grep check).
- Root clean-up: filter `.res` files into the data folder, figures and maps into `docs/`,
  `test_*.ipynb` into `archive/` or `tests/`, `notebooks_md/` regenerated or dropped.

### Step 8 done (2026-12-02, branch omega-feasibility)

User decisions: DELETE, no `archive/` (git history is the archive), also for the process map's "archive" items;
loose root files (filters, images, peel_collage scripts, ALMAC11 CSV) stay where they are.
- Checked first: the cluster checkout was at 555e803 = local HEAD and the CODE of all 40 root notebooks was identical
  to the local copies (no unported knob edits). Local copies with outputs: `backups/notebooks/step8_root_2026-12-02/`.
- Deleted: all 40 root notebooks (the 20 superseded by projects/ + the process map's delete/archive lists),
  `modules/`, the shims `simbanator/{analysis,sed,utils,visualization}` + `simbanator/data/convert.py`
  (`simbanator/data/` stays: it holds `snap_z_maps/`), `ks_tracks_lib.py`, `submit_flux_extraction.{py,sh}`,
  `plot_cgm_stats.py`, `notebook_restructure_plan.md`, `test_mpi.py`, `cleanup_stale_rt_outputs.sh`, the local
  `notebooks_md/` (untracked). Untracked: the committed root `__pycache__/` and `.ipynb_checkpoints/` files.
- Grep check before removal: no library module, project notebook code cell or job imported a shim; only docstrings,
  markdown and 4 tests named them. Docstrings / markdown now name the new modules; tests use the library
  (`test_ks_tracks` builds its `kl` namespace from the task modules; the re-export test is gone): 253 pass.
- README: the per-notebook entries of the 11 deleted root notebooks, the shim note and "Migration from modules/"
  removed; Workflows imports on the new paths (5137 -> ~960 lines). Full rewrite = step 9.
- `tools/restructure/build_*.py` read the root notebooks: they can no longer be re-run from the working tree
  (check out a pre-step-8 commit to re-run one).
- Cluster: back up the root notebooks there (their outputs live only in the working files), remove them, then pull.

## Step 9: documentation, tests, merge

- `docs/products.md` (generated from the registry: product, producer, dependencies, run order;
  replaces the run-order cheat sheets), one `docs/conventions.md` (frames, units, members,
  apertures; merges the notebooks' convention cells), README package layout and project map.
- Tests: the existing `tests/` run in one command; a small CI job for the parts that need no
  cluster data.
- Merge `restructure` into `main` (D6).

### Step 9 progress (2026-12-02, branch omega-feasibility)

- **Producer gap found and closed.** Step 8 deleted the only writers of products still read: 
  `ism_prediction_catalogue` (paper_ism_prediction Part 1, process map "keep -> pipeline", never ported) is now
  `projects/pipeline/catalogue.ipynb` (reader + cache verbatim; `SHARE` a knob instead of `SIMBA_SHARE`; knobs in
  `params.toml [catalogue]`; checked locally on a copy of the cluster cache: 178,860 rows, nothing re-read);
  `ks_tracks` (ks Part 4a, "stays in ks_tracks" in Q2) is `m25_reduced.ipynb` Part 4a (`WRITE_TRACKS = false`:
  build + compare with the file on disk; `agn_class*` columns dropped; node CSV without `agn_class`). Not run on
  the cluster yet.
- **Registry**: producers point at the project notebooks; dependencies fixed (`ks_track_epochs` on anchor_histories +
  critical_points, `dust_profiles` on `dust_profile_plan`, `kappa_m25_cgm_nodes` = origin Part 13 on anchor_histories
  + reduced_particles); 15 products with neither writer nor reader moved to `registry.RETIRED` (`products.path`
  refuses them, naming the old producer): progenitors_anchor / _most_mass, history_anchor, bh_history_anchor,
  history_passive_z0, bh_history_passive_z0, dust_profile_plan_cis100, reduced_profiles_cache, ks_galaxies,
  ks_track_histories, ism_prediction_histories, ism_prediction_xray_exposure, agn_states_kin_histories,
  kappa_m25_branch_ids, kappa_dust_regrowth_nodes. 34 live products.
- `docs/products.md` generated by `tools/docs/build_products_md.py` (`--check` for CI): conventions, run order
  (topological levels 0-6), per-product producer / inputs / readers / stale flags, paths, retired list.
- `docs/conventions.md`: identifiers, units / cosmology, frames / members / apertures, SFR + event clock, AGN states,
  merger trees, divisions, knobs + provenance.
- README: intro + project map + run order, `selection/peel.py` and `rt/masters/` in the tree, the old root-tree
  projects block replaced, quick start on `config/simulations.json`, a Tests section.
- Tests: `python -m pytest` (pyproject `testpaths`), 254 pass; `.github/workflows/tests.yml` (Python 3.9 + 3.11, core
  package only, tests + products.md check).
- Still open for the merge (D6): run the new producers and every project on the cluster, check, then merge into main.

- R1 (RT campaign staging; canonical analogues_specphot_almac11_rt Parts 1/3/5/5c/6, cis100_rt_agn Parts 1/3/4b/5,
  powderday_flux_quenched_m25_rt Parts 1-4, multiscale_figure section 4 merged) DONE 2026-11-30, commit 554290d:
  `rt.campaign` (arm presets + arm(); preflight -> Preflight with per-arm checks only where an arm needs them;
  verify_bh_cutouts; plan_runs -> Plan, statuses done / reused / to_run / pending, the same call is the census after
  the RT; stage_arms (refuses without a passed preflight); verify_staged (ids compared, not only counted);
  submit_commands; Campaign). Deviations in the module docstring (own tree checked first, reuse by sed_is_complete
  everywhere, reuse map = reused rows only). FINDING: multiscale_figure section 4 stages its dust_off run with
  parameters_master.py (the DUST-ON master) - the preflight now fails on that; check the cluster's multiscale
  dust_off SEDs. Tests: tests/test_rt_campaign.py. Real-data check vs almac11_source_map.fits / reuse_map.fits
  (scratchpad r1/cmp_almac11.py over the mount) - see the next entry when it finishes. Notebooks not edited.
- A1 (the analogue comparison; canonical analogues_specphot_almac11, members analogues_specphot_cis100 / _cis25;
  each survey KEEPS its own notebook, user decision) DONE 2026-11-30 (uncommitted, not deployed):
  `obs.analogues` (observed_sed, resolvers + sed_reader, stack_group, group_summary, av_of_pair, ...) +
  `plotting.analogues.view_analogues` (sanity / sed / dust / av; per-target panels for <= 4 targets, one strip for
  more). Survey-specific parts stay in their notebooks (almac11 Parts 4, 6-9; cis100 Part 6c/6g). Checks: the stacks
  equal cis100 Part 5 / almac11 Part 2 to rtol 1e-12 and cis25 Part 4 (observed-frame grid, per sightline) to 1e-6
  on synthetic SEDs (no hyperion locally); dust-mass summary = the cluster's cis100 dust_mass_summary.fits on 4/4
  rows. The cis25 cluster outputs (2026-07-30) predate the current notebook (restframe figures, AGN rows absent from
  the saved table) and cannot serve as a reference. Tests: tests/test_analogues.py (209 pass).
- G5 (environment and assembly measures, Q1) DONE 2026-11-30 (uncommitted, not deployed, not run on real data):
  `histories.environment` = residual_dust Part 8 (§7a satellites, §7i central, §7L infall, §7N overdensity), §7b
  (CGM proxies) and V.9 §8 / §8b (SHMR residual, matched twins), now ON THE ANCHOR-HISTORIES CHAINS (their
  `cat_idx`): `snapshot_environment` (one catalogue -> every galaxy), `environment_histories` -> product
  `environment_histories` (`box_resolution/histories/environment_histories_<box>.hdf5`, same layout), job
  `build_environment_histories_job.py <box>` + `submit_environment_histories.sh`; `attach_environment(F, R, box)`
  puts the series on the branch pass and reads them at the events (+ `t_infall`, `dt_sft_infall`, `dlmh_<event>`);
  `infall_time`, `cgm_masses`, `shmr_residual` (= stats.ridge_residual, §8's 7 mass bins), `matched_twins`
  (partial correlation = stats.partial_corr). New columns: caesar's own central flag beside §7a's
  most-massive-in-stars, d_cen / R200c, m200c, r200c (physical). FINDING: §7N's overdensity is wrong in the
  notebook: the periodic box was `BOX x 1000` "kpc/h" while caesar positions are h-less comoving kpc (m100:
  box 147 059, not 100 000; m25: 36 765, not 25 000) -> every galaxy beyond that edge (69 % of the volume) was
  folded onto the others, and the "2 Mpc/h" sphere was 2 cMpc. The library uses the catalogue's own boxsize; the
  old overdensities (and §8a/§8b's environment panels built on them) are not reproduced on purpose. Everything
  else = the notebook's code to the bit (tests/test_environment.py, toy catalogues). To run:
  `sbatch submit_environment_histories.sh <box>` per box (needs the anchor_histories with cat_idx).
- G6 (mock spectra) DONE 2026-11-30 (uncommitted, not deployed): `rt.spectra` = omega_feasibility lines.py +
  spectra.py, the config knobs as parameters (`SPECTRA_DEFAULTS` = config.py 2026-11-30): particle abundances,
  the grid's pattern / log U / O/H check, `particle_lines`, `galaxy_spectrum` (continuum of every star + lines of
  the young ones, C/N rescaled), the observer (`measure`, `render`, `observed_frame`, `calzetti_k`), the PyNeb
  `diagnostics` and the grid calibrations. Synthesizer / PyNeb imported inside the functions only. Checks
  (tests/test_spectra.py): defaults = config, measure / render / helpers bit-identical to the OMEGA code,
  `galaxy_spectrum` = spectra.build_snapshot's per-galaxy arrays (exact lines) on a fake Synthesizer (none
  installed locally). omega_feasibility/ still uses its own copies (not switched: live, uncommitted project).
  219 tests pass.

### Step 7 — Q5 q5_observable/ (2026-12-01, branch omega-feasibility, uncommitted, not deployed)

User decision 2026-12-01: accept the process map's PROPOSED verdicts for Q5. Built by `tools/restructure/build_q5.py`
(cluster copies of every source = local, checked). Five notebooks + params.toml + README:
- `kinematic_selection` = kap Part 2 (+ nox Part 4 merged: its cheap-axis AUCs, `P1_CHEAP`; its Sigma_e / R_e rules dropped)
  -> agn Part 34 (on this sample; `S32` / `_cv32` shim = Part 1's `_cv2`; block (e) = Part 22's dose x geometry removed)
  -> nox Parts 5, 5b (on this sample and label; `NOX_P5B_LIMIT` -> `P5B_LIMIT`). Sample = anchor_sample with Q4 [origin]'s
  values (ROT_SIG 5, ROT_MASS None, DUSTY_CUT -4.5). RUN LOCALLY (29 s, product copies): m100 rotating 608 = kap's last
  cluster output; 4909 rows = 5151 minus the s50nox rows. Part 4 skips off-cluster.
- `observer` = sba Parts 4, 9 (size warning removed), 16, 16b, 16c (FIX: PF7B_BT -> PF7_BT + PF7B_EDGES), 19 (registry
  ks_tracks), ism Part 7 REWRITTEN on V7 pieces (no Sigma_e column, no AGN-state / class populations, MW contrast table),
  rdq Part 7 MINED = R20/R80, R20/R50 per stage from `dust_profiles` (UNSTAMPED June build: warned; no R50 tracks, no
  clock view, no fast/slow). Groups of Parts 1/4 = `peel_labels` (burst = dusty QGs, aging = dust-poor). RUN LOCALLY (19 s)
  with a peel_labels made by the_split locally (WRITE_PEEL_LABELS) - peel_labels does NOT exist on the cluster yet.
- `box_comparison` = box Parts 0, 1, 1b, 1c, 3 (re-run needed: old run used pos @ evecs.T), 4, 4b, 4c; reads the
  pipeline's boxcomp_extract_sample.fits; figures to q5_observable/box_comparison. Static check only (catalogues).
- `number_counts` = rdq VII section 10 whole (cells 150-170), setup replaces section 0 (sim, COSMO, snaps, figpath,
  TABLEDIR, _wilson, EPS_R); census cache reused from output/cis100/caesar_sfh. Cell 162's FS_* stay in code (differ from
  155's). Static check only.
- `analogues_almac11` = a11 Parts 0-1 (hyperion import dropped) + Part 1b = cis100 Part 1's CEERS observed side via
  obs.analogues.observed_sed (checked on the local Chabrier CIGALE files: 22 bands each). FINDING: the CEERS CIGALE run is
  not on the cluster (obs_data/pilot_specphot_cigale_chab missing) - stage it; Part 1b skips until then.
- NEXT: q6_radial_av (incl. a11 Parts 3, 7-9), visuals, then step 8.

### Step 7 — Q6 q6_radial_av/ (2026-12-01, branch omega-feasibility, uncommitted, not deployed)

User decisions 2026-12-01: the AGN coupling classes AND the X-ray classes are removed, the Q4 peel (`peel_labels`)
replaces them; powderday Part 8 ported under the peel except 8p3 (coupling ladder) and 8p6a (epoch coupling
classifier); 8h (T6) DELETED (its target kappa 18 was not ported); dust_attenuation_vs_bt_z03 Part 4 DELETED.
Built by `tools/restructure/build_q6.py` (cluster copies of every source = local, checked). Three notebooks + `_q6.py`:
- `av_test` = paper_figures Part 3 (V8, A_V bins), paper_xray Section 6 (V8 unbinned, regions vs ALMA-C11), paper_figures
  Part 4 (V9); paper_xray Sections 2/3 collapse onto these under the peel. Columns = peel groups + `other QGs` (the RT
  quenched anchors the peel did not place; `SHOW_OTHER`). RUN LOCALLY on copies of the cluster's cis25 products with a
  STAND-IN peel (log M_dust/M* >= -4.5 above log M* 10.25): every part runs, 5 figures.
- `red_cores` = powderday 7a, 7f, 8b-8g, 8i-8o, 8p0-8p2, 8p4-8p7 on the pipeline's `_m25.py` (sys.path) + [red_cores];
  `GRP_OF` = peel / unlabelled / star_forming per RT galaxy, `P8["grp"]` replaces `agn_class`, G_HI / G_LO replace
  strong / weak; 7a writes no class column; 7a's anchor ISM = `_q6.anchor_row0` on the anchor caesar catalogue (the old
  SFHDIR histories are gone; anchor_histories holds only the quenched anchors, the SF controls need values too); 7f's
  ATTEN_BANDS renamed ATTEN_BANDS_TRUE (two values for one knob). Static check only (cluster: catalogs, cutouts, CIGALE).
- `analogues_av` = almac11 Parts 0 (setup), 7, 8, 9a-9e + Part 5's dust-mass adoption rule (LOGMD_OBS). Static check only.
- Registry producers updated: attenuation_vs_ism / cigale_region_results / annulus_av_allincl / annulus_kinematics ->
  red_cores; annulus_ism_truth / aperture_truth -> pipeline m25_cigale. 241 tests pass.
- NEXT: visuals, then step 8 (the root powderday_flux / paper_figures / paper_xray / almac11 notebooks can go).

### Step 7 — visuals/ (2026-12-01, branch omega-feasibility, uncommitted, not deployed)

Process-map decisions (section visuals) implemented by `tools/restructure/build_visuals.py`; three notebooks + `_vis.py`:
- `gallery` = view V4 (starburst_vs_aging Part 8; kap 8 / agn 24 merged) on `histories.gallery` + `view_gallery`, the rows
  from `_vis.branch_rows` (V1's branch pass on the Q4 sample, [common] = Q4's values, + the peel groups of `peel_labels`,
  catalogue kappa / ngas at the anchor, the three z_form); ORDER "pairs" (Part 8's) or PICK by hand under any names
  (user: generic). Part 2 = starburst_vs_aging Part 8s (the map put it under Q6, which did not take it), its staging
  (P8S_STAGE, MakeSED in the cell) replaced by the `rt_keys` set `ba_gallery`. New product `gallery_rows`.
- `galaxy_movie` = agn_feedback_view section 9 "fix" (user: an efficient time-GIF) + section 4's vr map: new
  `histories.chain_frames` (every indexed snapshot of one chain, events tagged) + `plotting.movie` (`render_frames`
  from the reduced cutouts, ONE orientation = the spin of `frame_at`, ONE colour scale per field, `radial_velocity`;
  `view_movie` builds the figure once and updates it, PillowWriter GIF / ffmpeg mp4, a timeline strip with the events);
  the frames without a cutout go to one plan (one array task per snapshot). Tests: tests/test_movie.py (stand-in
  renderer). Every other agn_feedback_view section deleted (user 2026-11-28).
- `multiscale_figure` = sections 1, 2, 5-9 as they were (knobs to params, figures to box_resolution/visuals/...);
  sections 3 + 4 -> `projects/pipeline/rt_campaign.ipynb` CAMPAIGN = "galaxies" (new: any `rt_keys` set, dust_on +
  dust_off, reuse of the m25 campaign trees, region cutouts extracted without overwriting). FIXES section 4's dust_off
  staged with the dust-on master (no output of it ever existed: output/cis25/sed/ is absent on the cluster). Its local
  panel_label kept (3 px stroke vs the library's 2.5).
- Library: `rt.campaign.write_keys` / `read_keys`, registry `rt_keys`, `rt_source_map_galaxies`, `gallery_rows`.
  245 tests pass.
- Checked locally (scratchpad harness: cis25 products copied from the cluster, reduced cutouts + SED trees over the
  mount, a stand-in peel at log M_dust/M* = -4.5): gallery Part 1 runs to the renders (87 galaxies, 32 with every
  non-z0 cutout, 20 in the windows, pairs ranked; (134, 68) = the Oct-12 gallery's anchor); Part 2 finds 9 of the 20
  epochs' SEDs (5 campaign, 4 sed_ba_gallery) and writes the keys; galaxy_movie Part 1 + the plan. Renders (sphviewer),
  hyperion reads, z0 descendants and rt_campaign "galaxies" need the cluster.
- NEXT: step 8 (archive / remove the root notebooks the projects replace).
