"""The shared products: every file one notebook (or job) writes and another reads.

One entry per product::

    name: dict(path=..., producer=..., depends_on=(...), params=(...), stale=..., note=...)

- ``path``       template under the output root (:func:`simbanator.io.paths.output_dir`); fields in
                 braces are filled by :func:`simbanator.io.products.path` (defaults in TAG_DEFAULTS)
- ``producer``   the notebook part or job that writes it (named in every "missing" error)
- ``depends_on`` the products it is built from (staleness propagates down these links)
- ``params``     the convention parameters its content depends on; writers stamp their values
                 (:func:`products.stamp`) and :func:`products.check` compares them with CONVENTIONS
- ``stale``      a known reason the existing files are out of date (decision D3: flagged, rebuilt
                 later in one pass); cleared by a rebuild stamped with the current conventions

Edit this file when a product is added, renamed or moved. ``docs/products.md`` is generated from it.
"""

# The conventions currently in force (restructure decisions, docs/restructure_plan.md).
CONVENTIONS = {
    "keep_zero": False,            # D1: SFR = 0 snapshots are below resolution, dropped by the quench finder
    "smooth_window": 1,            # quench finder boxcar (lesson 2026-09: 3 erased the fast mode)
    "require_accretion": True,     # D2: an f_Edd = 0 BH is dormant, jet weight 0
    "frame": "pos@evecs",          # principal-frame coordinates = pos @ evecs (columns = axes)
    "h2_recipe": "caesar-v1",      # build_profiles_job.H2_RECIPE (2026-08-27 fix)
    "tree_links": "starid_skip",   # G1 (2026-11-28) star-ID links, not caesar progen; 2026-11-30 + the skip links over
                                   # the non-reciprocal steps (blended satellites / pairs; validated on cis25 + cis100)
}

# Runs whose particle files are not on the cluster (no space): star-ID links cannot be built there, so their
# main branches use caesar's tree_data (user decision 2026-11-28). Every product stamps the links it used.
TREE_LINKS_BY_BOX = {"cis50": "progen", "cis50nox": "progen"}
# links kinds: "starid_skip" (the default: star-ID links + the skip links over the non-reciprocal steps),
# "starid" (one-step star-ID links only), "progen" (caesar tree_data)


def tree_links_for(box):
    """The progenitor links a run uses by default: :data:`TREE_LINKS_BY_BOX`, else ``CONVENTIONS["tree_links"]``."""
    return TREE_LINKS_BY_BOX.get(str(box), CONVENTIONS["tree_links"])


TAG_DEFAULTS = {"variant": ""}

_D1 = "D1: built with the SFR = 0 snapshots kept (keep_zero=True)"
_D2 = "D2: x_coup / jet weights gave an f_Edd = 0 BH weight 1 (require_accretion=False)"
_G1 = "G1: main branches walked on caesar progen links (mislink ~6 % of satellites per step); rebuild on starid_links"
_FRAME = "frame bug: profiles measured in pos @ evecs.T (wrong plane); rebuild"

PRODUCTS = {
    # ── pipeline: merger trees, histories, particle files (shared by every project) ────────────
    "progen_links": dict(
        path="{sim}/progen_links/{catalog}",
        producer="projects/pipeline/jobs/find_progen_m25_job.py (sbatch projects/pipeline/jobs/submit_find_progen_m25.sh)",
        note="caesar catalogues with tree_data, when the shared ones are read-only (cis25)"),
    "starid_links": dict(
        path="{sim}/starid_links/links_{snap}.hdf5",
        producer="projects/pipeline/jobs/build_starid_links_job.py (sbatch projects/pipeline/jobs/submit_starid_links.sh; also runs locally)",
        note="pair snap-1 -> snap: every shared-star contributor, main / second progenitor, descendant "
             "(histories.links); the mergers are read from it (histories.mergers.starid_mergers)"),
    "starid_skip_links": dict(
        path="{sim}/starid_links/skip_{snap}.hdf5",
        producer="projects/pipeline/jobs/build_starid_skip_links_job.py (sbatch projects/pipeline/jobs/submit_starid_skip_links.sh; also runs locally)",
        depends_on=("starid_links",),
        note="the non-reciprocal main links of snapshot snap (a satellite blended into its host, a blended "
             "near-equal pair) matched 2..kmax snapshots back (histories.links.skip_links); used by the walk "
             "with links='starid_skip'"),
    "dust_profile_plan": dict(
        path="{sim}/caesar_sfh/prof_{plan}/dust_profile_plan_{plan}.hdf5",
        producer="the notebook that owns the plan tag: kstracks / kstracks_postsft -> projects/pipeline/m25_reduced.ipynb "
                 "Parts 2 / 2b; boxcomp -> projects/pipeline/boxcomp_plan.ipynb",
        depends_on=("anchor_histories", "critical_points"), params=("keep_zero",),
        note="the sputtering / almamatch plans of agn_states_dusty_vs_pure Parts 19, 20, 27 have no producer since "
             "step 7 (sections deleted); their files on the cluster are not rebuilt"),
    "dust_profiles": dict(
        path="{sim}/caesar_sfh/{kind}_allcrit.hdf5",
        producer="projects/pipeline/jobs/build_profiles_job.py + merge_profiles.py (kind = dust_profiles / cgm_profiles / cgm_temperature)",
        depends_on=("dust_profile_plan",), params=("h2_recipe", "frame")),
    "reduced_particles": dict(
        path="{sim}/reduced_particles/snap_{snap:03d}/{prefix}_snap{snap:03d}_gal{gal:06d}.h5",
        producer="projects/pipeline/jobs/build_reduced_particles_job.py (sbatch projects/pipeline/jobs/submit_reduced_particles.sh <plan>)",
        depends_on=("dust_profile_plan",), params=("h2_recipe",)),
    "filtered_particles": dict(
        path="{sim}/filtered_particles/snap_{snap:03d}/{prefix}_snap{snap:03d}_gal{gal:06d}.h5",
        producer="particles.cutouts (projects/pipeline/m25_particles.ipynb Part 4; rt_campaign.ipynb Stage 0)"),

    # ── m25 sample, RT, attenuation (powderday_flux_quenched_m25) ──────────────────────────────
    "powderday_selection": dict(
        path="{sim}/tables/powderday_quenched_selection{variant}.fits",
        producer="projects/pipeline/m25_selection.ipynb (selection.rt_sample)",
        depends_on=("anchor_histories", "critical_points", "ism_prediction_catalogue"),
        params=("tree_links", "keep_zero", "require_accretion"),
        stale=f"files from powderday_flux_quenched_m25 Parts 2-3 (unstamped): caesar-progen histories; {_D1}; {_D2}",
        note="2026-12-01: rebuilt on the star-ID anchor histories + critical_points; the same 266 Q + 266 SF rows "
             "(the RT products stay valid), only the event / AGN columns move"),
    # ── RT campaigns (projects/pipeline/rt_campaign.ipynb on rt.campaign, view R1) ─────────────
    "rt_analogue_union": dict(
        path="{sim}/almac11_specphot/rt_union.fits",
        producer="projects/pipeline/rt_campaign.ipynb, CAMPAIGN = almac11 (selection.analogues)",
        note="HDU UNION (one row per galaxy + AGN_ANY + RUN_* flags), HDU MEMBERS (target <-> galaxy); the "
             "per-target tables rt_selection_<tid>.fits sit beside it. 2026-12-01: the library selection "
             "reproduces the Aug-4 files on every column"),
    "rt_source_map_almac11": dict(
        path="{sim}/almac11_specphot/almac11_source_map.fits",
        producer="projects/pipeline/rt_campaign.ipynb Part 6, CAMPAIGN = almac11 (rt.campaign.plan_runs)",
        depends_on=("rt_analogue_union",),
        note="one row per (arm, galaxy): ARM, SNAPSHOT, GROUPID_SNAPSHOT, TREE_TAG, RTOUT_PATH, COMPLETE, STATUS; "
             "read only COMPLETE rows. Files before 2026-12-01 have no STATUS column"),
    "rt_source_map_m25_arms": dict(
        path="{sim}/tables/m25_arms_source_map.fits",
        producer="projects/pipeline/rt_campaign.ipynb Part 6, CAMPAIGN = m25_arms (rt.campaign.plan_runs)",
        depends_on=("powderday_selection", "filtered_particles"),
        note="the six m25 arms (3 existing trees + 3 Nenkova); same columns as rt_source_map_almac11"),
    "gallery_rows": dict(
        path="box_resolution/visuals/gallery/gallery_rows_{box}.csv",
        producer="projects/visuals/gallery.ipynb Part 1",
        depends_on=("anchor_histories", "critical_points", "peel_labels", "ism_prediction_catalogue"),
        note="the galaxies the gallery drew, in drawing order (snap, gal_id = the anchor; label, color, group and the "
             "row-label numbers); galaxy_movie reads it with GALAXIES = 'gallery'"),
    "rt_keys": dict(
        path="{sim}/tables/rt_keys_{set}.csv",
        producer="projects/visuals (gallery.ipynb Part 2 -> set ba_gallery, multiscale_figure.ipynb section 4 -> set "
                 "multiscale)",
        depends_on=(),
        note="the (snap, gal_id) a free-standing RT set needs (+ optional label columns): the input of "
             "projects/pipeline/rt_campaign.ipynb CAMPAIGN = galaxies, which stages them into output/<sim>/sed_<set>/ "
             "(rt.campaign.write_keys / read_keys)"),
    "rt_source_map_galaxies": dict(
        path="{sim}/tables/rt_{set}_source_map.fits",
        producer="projects/pipeline/rt_campaign.ipynb Part 6, CAMPAIGN = galaxies (rt.campaign.plan_runs)",
        depends_on=("rt_keys", "filtered_particles"),
        note="dust_on / dust_off of one rt_keys set; same columns as rt_source_map_almac11"),
    "rt_agnoff_map_ceers": dict(
        path="{sim}/analogues_specphot/agnoff_source_map_chab.fits",
        producer="projects/pipeline/rt_campaign.ipynb Part 3, CAMPAIGN = ceers_agn",
        note="SNAPSHOT, GROUPID_SNAPSHOT, AGNOFF_TAG: where each CEERS analogue's AGN-off SED lives "
             "(dusty_simdust reused, dusty_simdust_chab_topup otherwise). Since 2026-12-01 reuse needs a "
             "COMPLETE SED (sed_is_complete), not only the file"),
    "attenuation_vs_ism": dict(
        path="{sim}/tables/attenuation_vs_ism.fits",
        producer="projects/q6_radial_av/red_cores.ipynb Part 7a",
        depends_on=("powderday_selection", "filtered_particles")),
    "cigale_region_results": dict(
        path="{sim}/tables/cigale_region_results.fits",
        producer="projects/q6_radial_av/red_cores.ipynb Part 7f",
        depends_on=("powderday_selection",)),
    "annulus_ism_truth": dict(
        path="{sim}/tables/annulus_ism_truth.fits",
        producer="projects/pipeline/m25_cigale.ipynb Part 8a",
        depends_on=("powderday_selection", "filtered_particles")),
    "annulus_av_allincl": dict(
        path="{sim}/tables/annulus_av_allincl.fits",
        producer="projects/q6_radial_av/red_cores.ipynb Part 8b",
        depends_on=("powderday_selection",)),
    "annulus_kinematics": dict(
        path="{sim}/tables/annulus_kinematics.fits",
        producer="projects/q6_radial_av/red_cores.ipynb Part 8j0",
        depends_on=("powderday_selection", "filtered_particles"), params=("frame",)),
    "aperture_truth": dict(
        path="{sim}/tables/aperture_truth.fits",
        producer="projects/pipeline/m25_cigale.ipynb Part 7e",
        depends_on=("powderday_selection", "filtered_particles")),

    # ── KS tracks (ks_tracks_quenched_m25) ───────────────────────────────────────────────────
    "ks_track_epochs": dict(
        path="{sim}/ks_tracks/ks_track_epochs.fits",
        producer="projects/pipeline/m25_reduced.ipynb Part 1 (WRITE_EPOCHS; star-ID chains)",
        depends_on=("powderday_selection", "anchor_histories", "critical_points"), params=("keep_zero",), stale=_D1),
    "ks_track_measurements": dict(
        path="{sim}/ks_tracks/ks_track_measurements.fits",
        producer="projects/pipeline/m25_reduced.ipynb Part 3",
        depends_on=("ks_track_epochs", "reduced_particles")),
    "ks_stage_kinematics": dict(
        path="{sim}/ks_tracks/ks_stage_kinematics.fits",
        producer="projects/pipeline/m25_reduced.ipynb Part 3b",
        depends_on=("ks_track_epochs", "reduced_particles"), params=("frame",)),
    "ks_stage_budget": dict(
        path="{sim}/ks_tracks/ks_stage_budget.fits",
        producer="projects/pipeline/m25_reduced.ipynb Part 3c",
        depends_on=("ks_track_measurements",)),
    "ks_tracks": dict(
        path="{sim}/ks_tracks_pt/ks_tracks.fits",
        producer="projects/pipeline/m25_reduced.ipynb Part 4a (WRITE_TRACKS)",
        depends_on=("ks_track_epochs", "ks_track_measurements"),
        stale="its agn_ign / jet_on rows are Part 2d's windows (half-peak BHAR / w_jet >= 0.5), not G3's t_ign / "
              "t_jet, and it still carries the old agn_class column (ignored)",
        note="the ks_tracks_pt directory name is historical (the run of 2026-08-28); nothing reads a class from it"),
    "ks_postsft_map": dict(
        path="{sim}/ks_tracks/ks_postsft_map.csv",
        producer="projects/pipeline/m25_reduced.ipynb Part 2b",
        depends_on=("ks_track_measurements",)),

    # ── box comparison: catalogue-level ISM prediction (paper_ism_prediction_boxes) ───────────
    "ism_prediction_catalogue": dict(
        path="box_resolution/ism_prediction/ism_prediction_catalogue.fits",
        producer="projects/pipeline/catalogue.ipynb Part 1",
        note="every galaxy with log M* > POOL_LOGM of every (box, anchor) catalogue; appended per missing pair"),
    "anchor_histories": dict(
        path="box_resolution/histories/anchor_histories_{box}.hdf5",
        producer="projects/pipeline/jobs/build_anchor_histories_job.py (sbatch projects/pipeline/jobs/submit_anchor_histories.sh; also runs locally)",
        depends_on=("ism_prediction_catalogue", "starid_links"), params=("tree_links",),
        note="G4: replaces ism_prediction_histories (same layout, one group snapNNN per anchor); main branches "
             "on the star-ID links; default sample = the m25 quenched rule on the catalogue cache. Since V1 "
             "(2026-11-30) it also carries the kinematics / sizes on the same chain (kappa_gas, kappa_star, bt_star (V11, "
             "files before it: NaN), "
             "r_gas, r_star [physical kpc], mhi, ngas, nstar) and cat_idx (the catalogue index of the chain); "
             "files built before that lack them -> histories.branch_pass reports NaN kinematics"),
    "environment_histories": dict(
        path="box_resolution/histories/environment_histories_{box}.hdf5",
        producer="projects/pipeline/jobs/build_environment_histories_job.py (sbatch projects/pipeline/jobs/submit_environment_histories.sh; also runs locally)",
        depends_on=("anchor_histories",), params=("tree_links",),
        note="G5 (Q1): the environment on the anchor-histories chains (their cat_idx), same layout: central / "
             "satellite, halo members and satellite ISM, parent-halo masses / T_CGM / R200c, distance to the "
             "central, local overdensity 1+delta and Sigma_N (histories.environment.ENVIRONMENT_COLUMNS); "
             "read onto the branch pass with histories.environment.attach_environment"),
    "branch_continuity": dict(
        path="box_resolution/histories/continuity_{box}_{links}_chains.csv",
        producer="projects/pipeline/jobs/check_branch_continuity_job.py (sbatch projects/pipeline/jobs/submit_branch_continuity.sh; also runs locally)",
        depends_on=("anchor_histories",), params=("tree_links",),
        note="QC of the progenitor links: each step of every anchor branch vs the displacement its velocity "
             "predicts (histories.continuity); jumps = mislinks, breaks = massive chains that stop; "
             "a ..._jumps.csv beside it lists the flagged steps"),
    "critical_points": dict(
        path="box_resolution/events/critical_points_{box}.csv",
        producer="projects/pipeline/jobs/build_critical_points_job.py (sbatch projects/pipeline/jobs/submit_critical_points.sh; also runs locally)",
        depends_on=("anchor_histories",), params=("keep_zero", "smooth_window"),
        note="G3: THE event times of every anchor branch (histories.events.EVENTS, Gyr): AGN onsets, "
             "SFT / QT, anchor, broken-chain flag, de-duplication fingerprint (dedup_branches)"),
    "peel_labels": dict(
        path="box_resolution/divisions/peel_labels.csv",
        producer="projects/q4_dgr_split/the_split.ipynb Part 1 (selection.peel)",
        depends_on=("anchor_histories", "critical_points", "ism_prediction_catalogue"),
        params=("tree_links", "keep_zero", "smooth_window"),
        note="Q4: THE selection (a live division, D4: read only by an analysis that names it). One row per branch "
             "row of the V1 branch pass (box, snap, gal_id, gid, uniq, grp_peel = 'dusty QGs' / 'dust-poor QGs' / "
             "'intermediate' / '' = no track after t0); the anchors of one galaxy share its gid. The peel knobs "
             "are in projects/q4_dgr_split/params.toml [the_split] and in the .prov.json. Replaces "
             "burst_aging/ba_peel_members.csv (starburst_vs_aging Part 1b, unique rows only)"),
    "kappa_m25_cgm_nodes": dict(
        path="box_resolution/kappa_selection/kappa_m25_cgm_nodes.csv",
        producer="projects/q4_dgr_split/origin.ipynb Part 13",
        depends_on=("anchor_histories", "reduced_particles")),
}

# Products with no producer and no reader left (step 9, 2026-12-02): their notebooks were deleted in steps 7-8 or
# replaced (anchor_histories, critical_points, star-ID chains). Kept so a file met on the cluster can be named;
# products.path / require refuse them.
RETIRED = {
    "progenitors_anchor": dict(
        path="{sim}/progenitors/progenitors_anchor_{tag}.fits",
        producer="histories.trees (anchor progenitor index; powderday_flux / quench_mode / residual_dust Part 1)",
        depends_on=("starid_links",), params=("tree_links",), stale=_G1),
    "progenitors_most_mass": dict(
        path="{sim}/progenitors/progenitors_most_mass.fits",
        producer="histories.trees (z = 0 progenitor index; residual_dust_quenching I.3)",
        depends_on=("starid_links",), params=("tree_links",), stale=_G1),
    "history_anchor": dict(
        path="{sim}/caesar_sfh/history_anchor_{tag}.hdf5",
        producer="histories.properties save_history_to_hdf5 (powderday_flux / quench_mode / residual_dust Part 1)",
        depends_on=("progenitors_anchor",)),
    "bh_history_anchor": dict(
        path="{sim}/caesar_sfh/bh_history_anchor_{tag}.hdf5",
        producer="histories BH history (powderday_flux / quench_mode Part 1)",
        depends_on=("progenitors_anchor",)),
    "history_passive_z0": dict(
        path="{sim}/caesar_sfh/history_passive_z0.hdf5",
        producer="residual_dust_quenching I.3 (§1)",
        depends_on=("progenitors_most_mass",)),
    "bh_history_passive_z0": dict(
        path="{sim}/caesar_sfh/bh_history_passive_z0.hdf5",
        producer="residual_dust_quenching I.3 (§1)",
        depends_on=("progenitors_most_mass",)),
    "dust_profile_plan_cis100": dict(
        path="cis100/caesar_sfh/dust_profile_plan.hdf5",
        producer="residual_dust_quenching §5 (the original plan, no tag)",
        depends_on=("history_passive_z0",), params=("keep_zero",)),
    "reduced_profiles_cache": dict(
        path="{sim}/tables/reduced_profiles_cache_{tag}.hdf5",
        producer="quench_mode_vs_sigma_gas Part 2 (Sigma-cache)",
        depends_on=("reduced_particles",), params=("frame",), stale=_FRAME),
    "ks_galaxies": dict(
        path="{sim}/ks_tracks_pt/ks_galaxies.fits",
        producer="ks_tracks_quenched_m25 Part 5",
        depends_on=("ks_tracks", "ks_track_histories")),
    "ks_track_histories": dict(
        path="{sim}/ks_tracks/ks_track_histories.fits",
        producer="ks_tracks_quenched_m25 Part 5",
        depends_on=("ks_track_epochs", "history_anchor")),
    "ism_prediction_histories": dict(
        path="box_resolution/ism_prediction/ism_prediction_histories_{box}.hdf5",
        producer="paper_ism_prediction_boxes Part 6 (build_histories)",
        depends_on=("ism_prediction_catalogue",), params=("tree_links",), stale=_G1),
    "ism_prediction_xray_exposure": dict(
        path="box_resolution/ism_prediction/ism_prediction_xray_exposure.csv",
        producer="paper_ism_prediction_boxes Part 9",
        depends_on=("ism_prediction_histories",)),
    "agn_states_kin_histories": dict(
        path="box_resolution/agn_states/agn_states_kin_histories_{box}.hdf5",
        producer="agn_states_dusty_vs_pure Part 36 (kinematic sidecar)",
        params=("frame",),
        stale=f"{_G1}; superseded by the kinematic columns of anchor_histories (view V1, the same chain)"),
    "kappa_m25_branch_ids": dict(
        path="box_resolution/kappa_selection/kappa_m25_branch_ids.csv",
        producer="dusty_qgs_kappa_selection Part 9",
        depends_on=("powderday_selection",)),
    "kappa_dust_regrowth_nodes": dict(
        path="box_resolution/kappa_selection/kappa_{box}_dust_regrowth_nodes.csv",
        producer="dusty_qgs_kappa_selection Part 17 (an earlier version; the current Part 17 writes "
                 "kappa_{box}_growable_gas_nodes.csv instead)",
        depends_on=("kappa_m25_cgm_nodes",),
        note="no current producer: the cis25 file on the cluster is the only copy (read by starburst_vs_aging Parts 6b/6c/9)"),
}
