"""Proposed verdicts for the process map: reads inventory.json, writes proposals.json.

Every proposal here is a starting point for the user's decision on the page, not a decision. The rules
encode the 2026-11-27 choices:
- live divisions: quenching time / mode, kappa_gas / peel
- AGN coupling / X-ray classes and dose x extent / routes: tested and rejected
- projects = the six questions + pipeline + visuals
- residual_dust_quenching / quench_mode_vs_sigma_gas: mine, then archive.

Usage: ``python tools/process_map/propose.py``
"""
import json
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INV = os.path.join(ROOT, "docs", "process_map", "inventory.json")
OUT = os.path.join(ROOT, "docs", "process_map", "proposals.json")

QUESTIONS = {
    "Q1": "Environment and assembly history of the selected galaxies",
    "Q2": "Scaling relations between stellar and ISM properties of QGs at evolutionary points "
          "(MS departure, DGR vs Z, age, mass, event alignment)",
    "Q3": "Impact of AGN activity and major/minor mergers on the post-quenching cold gas and dust",
    "Q4": "What separates the high-DGR from the low-DGR population long after quenching: quenching time, "
          "AGN mode, or the AGN-activation -> quenching lead time",
    "Q5": "An observable that makes that classification (gas kinematics proxy, stellar morphology, "
          "Sigma_gas / Sigma_SFR / Sigma_dust)",
    "Q6": "Radial A_V: do redder centres mean higher DGR and a specific evolutionary path",
}
PROJECTS = ["pipeline", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "visuals", "archive"]
DIVISIONS = {
    "quench_mode": dict(label="Quenching time / mode", live=True),
    "kappa_peel": dict(label="kappa_gas / peel", live=True),
    "agn_coupling_xray": dict(label="AGN coupling / X-ray class", live=False),
    "dose_routes": dict(label="Dose x extent / three routes", live=False),
}
VERDICTS = {
    "keep": "Keep where it is (moves with its notebook into the project)",
    "lift-lib": "Lift into a library module",
    "lift-project": "Lift into the project's _helpers.py",
    "view": "Becomes (or feeds) one shared view function, run per division label",
    "merge-into": "Merge into another item (the target), then delete this copy",
    "fix": "Wrong or broken: fix (or rebuild) before it is used again",
    "rejected": "Tested-and-rejected division: keep one short comparison panel, archive the rest",
    "mine": "Archive the notebook, but lift this piece first",
    "archive": "Move to archive/ (kept, not maintained)",
    "delete": "Delete",
}

# ── the views: sections that re-draw the same thing under different divisions ─────────────────────
VIEWS = {
    "V1": dict(title="Sample, census and the branch pass", canonical="sba:P1",
               members=["agn:P1", "kap:P1", "kap:P3", "sba:P1", "agn:the-agn-activation-histo",
                        "kap:dusty-quenched-galaxies-", "sba:quenched-galaxies-as-sta"],
               dest="pipeline", questions=["Q2", "Q4"],
               note="One producer writes the sample + branch table (registry product); the analyses read it"),
    "V2": dict(title="The division picture (the split, the gas left, the dust)", canonical="kap:P6",
               members=["kap:P6", "agn:P22", "agn:P33"], dest="Q4", questions=["Q4"],
               note="view_division(df, label=...) — kappa_peel and quench_mode labels; the dose x extent label as the rejected comparison"),
    "V3": dict(title="The division in the resolved (particle) products", canonical="kap:P7",
               members=["kap:P7", "agn:P23"], dest="Q4", questions=["Q4", "Q6"], note=""),
    "V4": dict(title="Gallery: one galaxy per class at each critical point", canonical="sba:P8",
               members=["sba:P8", "kap:P8", "agn:P24"], dest="visuals", questions=["Q3", "Q4"],
               note="sba:P8 is the newest (P8_SINGLES, z0 column, the SED companion 8s); the other two become a label"),
    "V5": dict(title="The m25 close-up: histories, critical points, radii, K-S", canonical="sba:P7",
               members=["sba:P7", "kap:P5", "agn:P13", "nox:P7"], dest="Q2", questions=["Q2", "Q6"], note=""),
    "V6": dict(title="Critical-point sequences (rotation, age, ISM at each event)", canonical="pfig:P5",
               members=["pfig:P5", "pxr:P4", "agn:P14", "nox:P8"], dest="Q2", questions=["Q2", "Q4"],
               note="pfig:P5 uses the coupling class: the view keeps its drawing, the label becomes an argument"),
    "V7": dict(title="The ISM grid: M_dust/M* and M_H2/M* against the observables", canonical="ism:P2",
               members=["ism:P2", "pxr:P5b", "agn:P15", "nox:P10", "pfig:P6"], dest="Q2", questions=["Q2", "Q5"],
               note=""),
    "V8": dict(title="The A_V test on the K-S plane", canonical="pfig:P3",
               members=["pfig:P3", "pxr:P2", "pxr:P6"], dest="Q6", questions=["Q6", "Q5"], note=""),
    "V9": dict(title="Radial profiles of dust, rotation and A_V per class", canonical="pfig:P4",
               members=["pfig:P4", "pxr:P3"], dest="Q6", questions=["Q6"],
               note="Related, not copies: sba:P17 (paper profiles), kap:P12 (profiles at the critical points)"),
    "V10": dict(title="Feedback tracks around the quenching event", canonical="pdf:P2d",
                members=["pdf:P2d", "pdf:P2e", "pfig:P1", "pxr:P1"], dest="Q3", questions=["Q3", "Q4"],
                note="The AGN quantities on the SFT clock stay (Q3); the classifier choice they were built for is rejected"),
    "V11": dict(title="K-S regions (below / on / above the relation) on the quench clock", canonical="ks:P5",
                members=["ks:P5", "pfig:P2"], dest="Q2", questions=["Q2", "Q5"],
                note="The K-S region was tried as a division: keep the plane (ks:P4), the region split becomes a comparison"),
    "R1": dict(title="RT campaign staging: preflight, stage arms, verify masters, census", canonical="nb:analogues_specphot_almac11_rt",
               members=["a11rt:P0", "a11rt:P1", "a11rt:P3", "a11rt:P5", "a11rt:P6", "pdfrt:P0", "pdfrt:P1", "pdfrt:P2",
                        "pdfrt:P3", "pdfrt:P3b", "pdfrt:P4", "a100agn:P0", "a100agn:P1", "a100agn:P3", "a100agn:P5",
                        "a100rt:cis100-correct-epoch-ana"],
               dest="pipeline", questions=[],
               note="One RT-campaign driver (rt module + a campaign config: targets, arms, masters); 4 notebooks -> 1"),
    "H1": dict(title="Anchor progenitor tables + property / BH histories", canonical="pdf:P1",
               members=["pdf:P1", "qm:P1", "rdq:SI.3", "rdq:SI.4"], dest="pipeline", questions=[],
               note="A cluster job on histories.trace_main_branches + build_bh_history; star-ID links (gap G1)"),
    "A1": dict(title="CEERS / ALMA-C11 analogue comparison", canonical="nb:analogues_specphot_almac11",
               members=["a100:simba-100-analogues-of-c", "a25:simba-25-analogues-of-ce"], dest="Q5", questions=["Q5"],
               note="The unified almac11 notebooks superseded the per-box copies"),
}

# ── per-section question tags and project (hand-reviewed) ─────────────────────────────────────────
Q = {
    # agn_states_dusty_vs_pure: the dose x extent / routes division (rejected) and the AGN-history physics (Q3)
    "agn:P2": "Q3", "agn:P3": "Q3", "agn:P4": "Q3", "agn:P8": "Q3", "agn:P9": "Q3", "agn:P11": "Q3",
    "agn:P16": "Q4", "agn:P17": "Q2", "agn:P18": "Q2", "agn:P19": "Q3", "agn:P20": "Q3", "agn:P21": "Q3",
    "agn:P25": "Q3", "agn:P26": "Q5", "agn:P27": "Q5", "agn:P28": "Q2", "agn:P29": "Q4", "agn:P30": "Q4",
    "agn:P31": "Q3", "agn:P32": "Q4", "agn:P34": "Q5", "agn:P35": "Q4", "agn:P36": "Q4",
    # dusty_qgs_kappa_selection: the kappa division (live) + the post-quench physics
    "kap:P2": "Q5", "kap:P4": "Q4", "kap:P4b": "Q4", "kap:P9": "Q3", "kap:P10": "Q3", "kap:P11": "Q4",
    "kap:P12": "Q6", "kap:P12b": "Q3", "kap:P12c": "Q3", "kap:P12d": "Q3", "kap:P13": "Q3", "kap:P14": "Q4",
    "kap:P15": "Q4", "kap:P16": "Q4", "kap:P17": "Q3", "kap:P18": "Q3",
    # starburst_vs_aging: the peel (live) — the most recent paper pass
    "sba:P1b": "Q4", "sba:P1c": "Q4", "sba:P2": "Q4", "sba:P3": "Q4", "sba:P3b": "Q2", "sba:P4": "Q5",
    "sba:P5": "Q3", "sba:P6": "Q3", "sba:P6b": "Q3", "sba:P6c": "Q3", "sba:P8s": "Q6", "sba:P9": "Q5",
    "sba:P10": "Q4", "sba:P10b": "Q4", "sba:P10c": "Q4", "sba:P11": "Q4", "sba:P12": "Q4", "sba:P12b": "Q4",
    "sba:P13": "Q3", "sba:P14": "Q3", "sba:P15": "Q3", "sba:P16": "Q5", "sba:P16b": "Q5", "sba:P16c": "Q5",
    "sba:P17": "Q6", "sba:P18": "Q3", "sba:P19": "Q5",
    # noxray_analogues
    "nox:the-no-x-ray-run-against": "Q3", "nox:P1": "Q3", "nox:P2": "Q3", "nox:P2b": "Q3", "nox:P3": "Q3",
    "nox:P4": "Q5", "nox:P5": "Q5", "nox:P5b": "Q5", "nox:P6": "Q4", "nox:P6b": "Q4", "nox:P6c": "Q4",
    "nox:P6d": "Q3", "nox:P9": "Q3",
    # paper notebooks
    "pfig:paper-figures-the-m25-qu": "Q4", "ism:the-ism-prediction-from-": "Q2", "ism:P3": "Q4", "ism:P4": "Q3",
    "ism:P5": "Q3", "ism:P6": "Q4", "ism:P7": "Q5", "ism:P8": "Q4", "ism:P9": "Q3",
    "pxr:paper-figures-under-the-": "Q4", "pxr:P5": "Q3", "pxr:P5c": "Q4", "pxr:P5d": "Q3", "pxr:P5e": "Q4",
    # ks tracks
    "ks:P4": "Q2", "ks:P4~2": "Q2",
    # powderday_flux analyses (the producers are pipeline below)
    "pdf:P2b": "Q4", "pdf:P2c": "Q4", "pdf:P7a": "Q6", "pdf:P7f": "Q6", "pdf:P8": "Q6", "pdf:P8h": "Q6",
    "pdf:P8p": "Q4",
    # box resolution (is the observable resolution-limited)
    "box:box-comparison-cis25-vs-": "Q5", "box:P1": "Q5", "box:P3": "Q5", "box:P4": "Q5",
    # analogues (observed galaxies)
    "a11:alma-c11-ceers-analogues": "Q5", "a11:P1": "Q5", "a11:P2": "Q5", "a11:P4": "Q5", "a11:P5": "Q5",
    "a11:P6": "Q5", "a11:P7": "Q6", "a11:P8": "Q6", "a11:P9": "Q6",
    "dabt:P4": "Q6",
    # residual_dust_quenching / quench_mode: the pieces to mine
    "rdq:P8": "Q1", "rdq:SV.9": "Q1", "rdq:SV.3": "Q1", "rdq:SII.2": "Q4", "rdq:P2": "Q4", "rdq:SIV.4": "Q2",
    "rdq:SIV.5": "Q4", "rdq:vii-10-from-simulation-t": "Q5", "rdq:P7": "Q5", "rdq:SV.1": "Q3",
    "qm:P6": "Q2", "qm:P7": "Q2", "qm:P4a": "Q1",
    "mrg:S3": "Q1", "mrg:S4": "Q1", "mrg:S6": "Q1", "mrg:S7": "Q1",
}

PIPELINE = {  # producers: they write what the questions read
    "pdf:powderday-flux-catalogs-", "pdf:P0", "pdf:P0b", "pdf:P1", "pdf:P2", "pdf:P3", "pdf:P3b", "pdf:P4",
    "pdf:P4b", "pdf:P4c", "pdf:P5", "pdf:P6", "pdf:P7", "pdf:P7b2", "pdf:P7c", "pdf:P7c2", "pdf:P7d0", "pdf:P7d",
    "pdf:P7e", "pdf:run-order-cheat-sheet",
    "ks:kennicutt-schmidt-evolut", "ks:P1", "ks:P2", "ks:P3", "ism:P1", "box:P2", "a11rt:P2", "a11rt:P4",
    "a100agn:P2", "a100agn:P4", "qm:P1~2", "qm:P4b", "rdq:SII-b.1", "mrg:galaxy-merger-tracking-s",
}

FIX = {  # known wrong / broken
    "pxr:paper-figures-under-the-": "Part 0 asserts tau_q / t_QT of the box classes equals the m25 selection's; fails by up to 0.44 dex over 257 galaxies on the current products, so the notebook stops there",
    "pxr:P5d": "cell 19 raises IndexError (both before and after the step-5 conversion)",
    "sba:P16c": "cell 55 needs PF7B_BT, which is not defined anywhere",
    "sba:P6b": "reads kappa_dust_regrowth_nodes, which has no current producer (kappa Part 17 writes *_growable_gas_nodes); the cis25 file on the cluster is the only copy",
    "sba:P6c": "reads kappa_dust_regrowth_nodes (no producer, see sba:P6b)",
    "sba:P18": "reads kappa_dust_regrowth_nodes (no producer, see sba:P6b)",
    "kap:P15": "the double-exponential decay fit is not identified (43 % of fits on a bound, 75 % f_slow < 1 %); Part 18's broken exponential replaces it — keep the state-at-jet-activation half, drop the fit",
    "box:P3": "was measured with pos @ evecs.T (wrong face-on plane); the converted notebook is fixed: re-run Part 3",
    "ism:P6": "x_coup with require_accretion=False (D2); the product ism_prediction_agn_classes is stale",
    "pdf:P2": "the selection product powderday_selection is stale (D1: built with keep_zero=True); nearly every analysis reads it",
}
FIX_REBUILD = "powderday_selection"

ARCHIVE_NB = {  # whole notebooks
    "residual_dust_quenching_1206": ("archive", "An older copy of residual_dust_quenching (June 12), never converted"),
    "sph_visual": ("archive", "Its rendering code was lifted into plotting.rendering in step 3"),
    "QG_evolution_selection": ("archive", "May scratch on the legacy simbanator.analysis API"),
    "sed_critical_epochs": ("archive", "June z=0 critical-epoch SED pipeline; superseded by powderday_flux + starburst 8s"),
    "cgm_main": ("archive", "May, built on modules/ (the pre-simbanator code)"),
    "visualize": ("archive", "May, built on modules/"),
    "radii_darko": ("archive", "June, built on modules/ (radial profiles; particles.profiles replaces it)"),
    "filter_particle_files": ("archive", "May, built on modules/ (particles.cutouts replaces it)"),
    "mock_SED": ("archive", "May, built on modules/ (rt.makesed replaces it)"),
    "render_rgb_images": ("archive", "May, built on modules/ (plotting.rendering replaces it)"),
    "test_cluster": ("delete", "Scratch import test on modules/"),
    "test_convert": ("delete", "Two-line call of the legacy convert_hdf5_fits"),
    "test_full_functions": ("delete", "Scratch call of extract_particles (legacy path)"),
    "test_full_functions_backup": ("delete", "Copy of test_full_functions"),
    "test_filter_particles": ("delete", "Scratch check of extract_particles; tests/test_particles_lifted covers the library"),
    "test_powderday": ("archive", "August PSB powderday walk-through on the legacy API; the RT campaigns replace it"),
    "test_sfh_caesar": ("archive", "May SFH scratch (772 lines) on the legacy API; histories.sfh replaces it"),
    "analogues_specphot_cis100_rt": ("archive", "Superseded by the unified almac11 RT campaign"),
    "analogues_specphot_cis25": ("archive", "Superseded by the unified almac11 analogues"),
    "dust_attenuation_vs_bt_z03": ("mine", "Its A_V vs B/T figure was merged into starburst Part 16b; the rest is archive"),
}

GAPS = [
    dict(id="gap:G1", title="Merger trees: star-ID main-branch links",
         reason="histories.trees walks the progen_links sidecar, which mislinks ~6 % of satellites per step (2nd contributor as main) and loses ~40 % of forward branches. The star-ID linking exists only in omega_feasibility/forward_epochs.py (galaxy_star_ids, starid_links).",
         proposal="lift-lib", target="histories.trees", project="pipeline", questions=["Q1", "Q3"]),
    dict(id="gap:G2", title="Mergers: one merger definition for the analyses",
         reason="The analyses count mergers with an ad-hoc stellar-mass jump (starburst PF4_JUMP = 0.04 dex). histories.mergers (companion search + classification, cis100) is used only by merger_tracking. Q3 needs major/minor mergers per branch in every box.",
         proposal="lift-lib", target="histories.mergers", project="pipeline", questions=["Q1", "Q3"]),
    dict(id="gap:G3", title="Critical points: one events table",
         reason="SFT / QT come from histories.events, but the canonical per-galaxy epoch table (SFT, QT, t_jet, t_x1, anchor) is built inside ks_tracks Part 1, and dusty_qgs / starburst / agn_states recompute their own. Should be one producer + registry product.",
         proposal="lift-lib", target="histories.events (+ agn onsets)", project="pipeline", questions=["Q2", "Q3", "Q4"]),
    dict(id="gap:G4", title="Anchor histories: a job, not a notebook part",
         reason="powderday_flux Part 1 (and quench_mode / residual_dust copies) build the anchor progenitor tables, property and BH histories from a notebook. See view H1.",
         proposal="lift-lib", target="histories (job script)", project="pipeline", questions=[]),
    dict(id="gap:G5", title="Environment and assembly measures (Q1)",
         reason="Nothing in the library: halo mass / overdensity / satellite counts / SHMR residual / infall time live only in residual_dust Part 8 and V.9 (t_infall and overdens were in-memory, never written).",
         proposal="lift-lib", target="new histories.environment (or selection)", project="Q1", questions=["Q1"]),
    dict(id="gap:G6", title="Mock spectra",
         reason="The pipeline promises mock spectra; the only spectra / emission-line code is omega_feasibility/spectra.py and lines.py (excluded from this map, but the capability is missing from the library).",
         proposal="lift-lib", target="rt (spectra)", project="pipeline", questions=[]),
    dict(id="gap:G7", title="Stamped products and the D3 rebuild",
         reason="Six registry products are flagged stale; powderday_selection (D1) feeds almost every analysis. Only 6 notebooks + 2 jobs stamp. The cluster still runs the step-3 package.",
         proposal="fix", target="deploy steps 4+5, then rebuild", project="pipeline", questions=[]),
    dict(id="gap:G8", title="Knobs in one parameter file per project",
         reason="Knobs live in analysis cells and are edited live on the cluster (DUSTY_CUT, XRAY_FGAS_MAX, P18_*, ...); results depend on unrecorded values. Planned in step 7.",
         proposal="fix", target="projects/<p>/params.toml", project="pipeline", questions=[]),
]

CAPABILITIES = [
    dict(id="cap:trees", title="Build merger trees", modules=["histories.trees", "find_progen_m25_job.py"],
         notebook=["pdf:P1", "qm:P1", "rdq:SI.3", "rdq:SI.4", "kap:P3", "sba:P1"], gaps=["gap:G1", "gap:G4"],
         products=["progen_links", "progenitors_anchor", "progenitors_most_mass"]),
    dict(id="cap:select", title="Select galaxies from catalogues", modules=["selection", "io.catalogs"],
         notebook=["pdf:P2", "ism:P1", "agn:P1", "kap:P1", "sba:P1b", "box:P1", "a11rt:P2"], gaps=[],
         products=["powderday_selection", "ism_prediction_catalogue"]),
    dict(id="cap:sfh", title="Map SFHs", modules=["histories.sfh", "histories.sfh_fsps"],
         notebook=["pdf:P7c", "nox:P6d"], gaps=[], products=[]),
    dict(id="cap:evolution", title="Map the evolution of quantities", modules=["histories.properties", "agn"],
         notebook=["pdf:P1", "kap:P3", "sba:P1", "agn:P2"], gaps=["gap:G4"],
         products=["history_anchor", "bh_history_anchor", "ism_prediction_histories"]),
    dict(id="cap:plots", title="Characteristic plots", modules=["plotting.figures", "plotting.plots", "stats"],
         notebook=["V1", "V2", "V5", "V6", "V7", "V8", "V9", "V10", "V11"], gaps=[], products=[]),
    dict(id="cap:particles", title="Radial and surface quantities from particle files",
         modules=["particles.cutouts", "particles.profiles", "particles.ks", "particles.kinematics", "particles.grains",
                  "build_reduced_particles_job.py", "build_profiles_job.py"],
         notebook=["ks:P2", "ks:P3", "box:P3", "kap:P12", "agn:P19"], gaps=[],
         products=["reduced_particles", "dust_profiles", "ks_track_measurements", "reduced_profiles_cache"]),
    dict(id="cap:images", title="Images and videos for outreach", modules=["plotting.rendering", "plotting.animation"],
         notebook=["msf", "afv", "V4"], gaps=[], products=[]),
    dict(id="cap:mergers", title="Find mergers", modules=["histories.mergers"],
         notebook=["mrg:S3", "mrg:S4", "sba:P13"], gaps=["gap:G2"], products=[]),
    dict(id="cap:events", title="Identify characteristic evolutionary points", modules=["histories.events", "agn"],
         notebook=["ks:P1", "pdf:P2", "rdq:SII.2", "kap:P16"], gaps=["gap:G3"], products=["ks_track_epochs"]),
    dict(id="cap:sed", title="Mock SEDs (powderday)", modules=["rt.makesed", "rt.outputs", "rt/masters"],
         notebook=["pdf:P5", "R1"], gaps=[], products=[]),
    dict(id="cap:spectra", title="Mock spectra", modules=[], notebook=[], gaps=["gap:G6"], products=[]),
    dict(id="cap:fluxes", title="Extract fluxes", modules=["photometry.fluxes", "photometry.filters", "photometry.attenuation"],
         notebook=["pdf:P7", "pdf:P7a"], gaps=[], products=["attenuation_vs_ism", "annulus_av_allincl"]),
    dict(id="cap:cigale", title="Fit with CIGALE", modules=["photometry.cigale", "photometry.dl2014_fit"],
         notebook=["pdf:P7b2", "pdf:P7d0", "pdf:P7d", "pdf:P7f", "a11:P9"], gaps=[], products=["cigale_region_results"]),
]

LEGACY_FILES = [
    ("modules/", "archive", "The pre-simbanator code; only the archived May notebooks import it"),
    ("simbanator/{analysis,sed,utils,visualization,data}", "delete", "Shim packages (step 8): delete once nothing imports them (6 skipped notebooks + 4 test files do)"),
    ("ks_tracks_lib.py", "delete", "Re-export of particles.* (step 3); delete with the shims"),
    ("plot_cgm_stats.py", "archive", "May script on modules/"),
    ("submit_flux_extraction.sh / .py", "delete", "Calls run_extract_flux.py, which no longer exists; powderday_flux Part 7 replaced it"),
    ("generate_capabilities_figure.py + CAPABILITIES.md + simbanator_map/pipeline.png", "fix", "Regenerate from this map (docs/) or delete"),
    ("notebook_restructure_plan.md", "archive", "The June plan for residual_dust only"),
    ("notebooks_md/", "delete", "Stale markdown dumps of the notebooks"),
    ("root *.res / *.dat filters", "fix", "Move into the data folder, read through io.data_file"),
    ("test_mpi.py, cleanup_stale_rt_outputs.sh", "archive", "One-off scripts"),
]


def main():
    inv = json.load(open(INV))
    secs = {s["id"]: s for s in inv["sections"]}
    view_of = {}
    for vid, v in VIEWS.items():
        for m in v["members"]:
            view_of[m] = vid
    nbmeta = {n["nb"]: n for n in inv["notebooks"]}
    pairs = {}
    for p in inv["section_pairs"]:
        pairs.setdefault(p["a"], []).append((p["b"], p["containment"]))
        pairs.setdefault(p["b"], []).append((p["a"], p["containment"]))

    # October triage ids (cell-based) -> the section ids used here
    old2new = {}
    tri_path = os.path.join(ROOT, "docs", "process_map", "triage_oct.json")
    if os.path.exists(tri_path):
        by_title = {(s["nb"], s["title"][:50]): s["id"] for s in inv["sections"]}
        for r in json.load(open(tri_path)):
            new = by_title.get((r["nb"], r["title"][:50]))
            if new:
                old2new[r["id"]] = new
    for s in inv["sections"]:
        t = s.get("triage")
        if t and t.get("target"):
            t["target"] = ",".join(old2new.get(x.strip(), x.strip()) for x in t["target"].split(","))

    items = []

    def add(**kw):
        kw.setdefault("questions", [])
        kw.setdefault("evidence", {})
        items.append(kw)

    # notebooks
    for n in inv["notebooks"]:
        v, why = ARCHIVE_NB.get(n["nb"], (None, None))
        if v is None:
            if n["nb"] in ("residual_dust_quenching", "quench_mode_vs_sigma_gas"):
                v, why = "mine", "Lift the Q1 / multi-z pieces (see its sections), then archive the notebook"
            elif n["nb"] in ("agn_states_dusty_vs_pure", "paper_xray_classes_m25"):
                v, why = "keep", "Split: its division (rejected) becomes one comparison panel; its physics sections move to Q3 / Q2"
            else:
                v, why = "keep", "Live: its sections are split across the projects (see the section rows)"
        add(id="nb:" + n["nb"], type="notebook", title=n["nb"], nb=n["nb"], verdict=v, reason=why,
            project="archive" if v in ("archive", "delete", "mine") else "",
            evidence=dict(modified=n["mtime"], code_lines=n["code_lines"], legacy_imports=n["legacy_imports"]))

    # sections
    for s in inv["sections"]:
        sid, nb = s["id"], s["nb"]
        nbv = ARCHIVE_NB.get(nb, (None,))[0]
        tri = s.get("triage", {})
        ev = dict(code_lines=s["code_lines"], cells=s["cells"], defs=len(s["defs"]), divisions=s["divisions"],
                  products=s["products"], copies=sorted(pairs.get(sid, []), key=lambda x: -x[1])[:5],
                  triage=tri.get("verdict", ""), triage_reason=tri.get("reason", ""))
        qs = [Q[sid]] if sid in Q else []
        dom = max(s["divisions"], key=s["divisions"].get) if s["divisions"] else None
        target, project = "", ""
        if nbv in ("archive", "delete"):
            verdict, reason, project = nbv, "Notebook-level: " + ARCHIVE_NB[nb][1], "archive"
        elif sid in FIX:
            verdict, reason = "fix", FIX[sid]
        elif sid in view_of:
            vid = view_of[sid]
            V = VIEWS[vid]
            qs = qs or V["questions"]
            if sid == V["canonical"]:
                verdict, reason, target = "view", f"Canonical member of {vid} ({V['title']}). {V['note']}", vid
            else:
                verdict, reason, target = "merge-into", f"Copy of {V['canonical']} under another division ({vid}: {V['title']})", V["canonical"]
            project = V["dest"]
        elif nb in ("residual_dust_quenching", "quench_mode_vs_sigma_gas"):
            if sid in Q:
                verdict, reason = "mine", "Lift into " + Q[sid] + " before the notebook is archived"
            else:
                verdict, reason, project = "archive", "Archive with the notebook" + (f" (triage: {tri.get('reason', '')})" if tri else ""), "archive"
        elif nbv == "mine":
            verdict, reason = ("mine", "Merged into starburst Part 16b; lift what 16b still lacks") if sid in Q else ("archive", "Archive with the notebook")
            project = project or ("archive" if verdict == "archive" else "")
        elif sid in PIPELINE:
            verdict, reason, project = "keep", "Producer: writes a product other parts read (pipeline/)", "pipeline"
        elif dom in ("agn_coupling_xray", "dose_routes") and qs and qs[0] == "Q4":
            verdict, reason = "rejected", f"Works under the {DIVISIONS[dom]['label']} division (rejected): keep one comparison panel in Q4"
        elif tri.get("verdict") == "Drop":
            verdict, reason, project = "delete", "Triage: " + tri.get("reason", ""), "archive"
        elif tri.get("verdict") == "Archive":
            verdict, reason, project = "archive", "Triage: " + tri.get("reason", ""), "archive"
        elif tri.get("verdict") == "Merge" and tri.get("target"):
            known = [t for t in tri["target"].split(",") if t in secs]
            verdict, reason, target = "merge-into", "Triage: " + tri.get("reason", ""), ",".join(known)
            if not known:
                verdict, reason = "keep", reason + f" (its triage target {tri['target']} no longer exists: decide)"
        else:
            verdict, reason = "keep", ("Triage: " + tri["reason"]) if tri.get("reason") else "Live analysis"
        if not project:
            project = qs[0] if qs else ("visuals" if nb in ("multiscale_figure", "agn_feedback_view") else
                                        "pipeline" if s["code_lines"] and nb.startswith(("powderday", "ks_tracks")) else "")
        if not project:  # intros / conventions follow their notebook's main question
            sib = [Q[k] for k in Q if k.split(":")[0] == sid.split(":")[0]]
            project = max(set(sib), key=sib.count) if sib else "archive"
        add(id=sid, type="section", title=s["title"], nb=nb, verdict=verdict, target=target, project=project,
            questions=qs, reason=reason, evidence=ev)

    # views
    for vid, V in VIEWS.items():
        add(id="view:" + vid, type="view", title=V["title"], nb="", verdict="view", target=V["canonical"],
            project=V["dest"], questions=V["questions"],
            reason=f"{len(V['members'])} sections draw this; build one function from {V['canonical']}, taking the division label. {V['note']}",
            evidence=dict(members=V["members"]))

    # function clusters
    for c in inv["def_clusters"]:
        nbs = c["notebooks"]
        live = [n for n in nbs if n not in ("residual_dust_quenching", "quench_mode_vs_sigma_gas", "dust_attenuation_vs_bt_z03")]
        if not live:
            verdict, reason = "archive", "All copies are in notebooks being archived"
        elif len(set(nbs)) > 1:
            verdict, reason = "lift-lib" if len(set(live)) > 1 else "lift-project", "Same function, modified copies in " + ", ".join(nbs)
        else:
            verdict, reason = "lift-project", "Copies inside one notebook"
        add(id=c["id"], type="function-cluster", title=c["id"][3:], nb=", ".join(nbs), verdict=verdict, project="",
            reason=reason, evidence=dict(members=c["members"], lines=c["lines"],
                                         jaccard=[p["jaccard"] for p in c["pairs"]]))

    # functions that shadow a library name, and big functions outside the clusters
    in_cluster = {m for c in inv["def_clusters"] for m in c["members"]}
    for d in inv["defs"]:
        nbv = ARCHIVE_NB.get(d["nb"], (None,))[0]
        if nbv in ("archive", "delete") or d["id"] in in_cluster:
            continue
        if d["shadows"] and not d["wrapper"]:
            add(id="fn:" + d["id"], type="function", title=d["name"], nb=d["nb"], verdict="merge-into",
                target="lib:" + d["shadows"], project="",
                reason=f"Defines its own {d['name']}, which the library also has ({d['shadows']}); call the library one (check the difference first)",
                evidence=dict(lines=d["lines"], section=d["section"], doc=d["doc"]))
        elif d["lines"] >= 40 and d["nb"] not in ("residual_dust_quenching", "quench_mode_vs_sigma_gas"):
            add(id="fn:" + d["id"], type="function", title=d["name"], nb=d["nb"], verdict="keep", project="",
                reason="Large notebook function used once: stays unless another project needs it",
                evidence=dict(lines=d["lines"], section=d["section"], doc=d["doc"]))

    # library names nobody calls
    for u in inv["library"]:
        if u["notebooks"] or u["scripts"]:
            continue
        add(id="lib:" + u["name"], type="library", title=u["name"], nb=u["module"], verdict="keep", project="pipeline",
            reason="Public library name that no notebook or script calls (may be used inside the library or be pipeline API)",
            evidence=dict(module=u["module"]))

    # tests
    for t in inv["tests"]:
        v = "fix" if t["legacy_imports"] else "keep"
        add(id="test:" + os.path.basename(t["file"]), type="test", title=t["file"], nb="", verdict=v, project="pipeline",
            reason=("Imports " + ", ".join(t["legacy_imports"]) + ": repoint to the task modules before the shims go") if v == "fix"
            else "Passes; covers the library on synthetic inputs",
            evidence=dict(tests=t["tests"], imports=t["imports"]))

    for path, v, why in LEGACY_FILES:
        add(id="file:" + path, type="file", title=path, nb="", verdict=v, project="archive" if v != "fix" else "pipeline",
            reason=why)
    for g in GAPS:
        add(id=g["id"], type="gap", title=g["title"], nb="", verdict=g["proposal"], target=g["target"],
            project=g["project"], questions=g["questions"], reason=g["reason"])
    for name, p in inv["products"].items():
        if p["stale"]:
            readers = [s["id"] for s in inv["sections"] if name in s["products"]]
            add(id="prod:" + name, type="product", title=name, nb="", verdict="fix", project="pipeline",
                reason="Stale: " + p["stale"] + " -> rebuild in the D3 pass", evidence=dict(producer=p["producer"], readers=readers))

    seen = set()
    for it in items:
        k = re.sub(r"[^A-Za-z0-9_\-.~:@+]", "_", it["id"])[:150]
        base, n = k, 2
        while k in seen:
            k, n = f"{base}~{n}", n + 1
        seen.add(k)
        it["key"] = k
    out = dict(questions=QUESTIONS, projects=PROJECTS, divisions=DIVISIONS, verdicts=VERDICTS, views=VIEWS,
               capabilities=CAPABILITIES, items=items, counts=inv["counts"],
               notebooks={n["nb"]: dict(mtime=n["mtime"], code_lines=n["code_lines"]) for n in inv["notebooks"]})
    json.dump(out, open(OUT, "w"), indent=1)
    page = os.path.join(os.path.dirname(OUT), "proposals.min.json")
    json.dump(out, open(page, "w"), separators=(",", ":"))
    import collections
    print(len(items), "items;", dict(collections.Counter(i["type"] for i in items)))
    print(dict(collections.Counter(i["verdict"] for i in items)))
    print(dict(collections.Counter(i["project"] for i in items if i["type"] == "section")))


if __name__ == "__main__":
    main()
