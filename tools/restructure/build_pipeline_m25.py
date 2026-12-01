"""Step 7, pipeline/: split powderday_flux_quenched_m25 into the four m25 producer notebooks (2026-12-01).

    python tools/restructure/build_pipeline_m25.py          # writes projects/pipeline/m25_*.ipynb + params.toml

Source = the local powderday_flux_quenched_m25.ipynb (code identical to the cluster copy on 2026-12-01; the local
one keeps the outputs). Cell map (process map decisions, docs/process_map.md):
  m25_selection  Part 1 -> the G4 jobs (status cell), Part 2 -> selection.rt_sample (fix: star-ID chains), Part 3
                 (funnel, written table), Part 3b
  m25_particles  Parts 4, 4b, 4c
  m25_rt         Parts 5, 6 (Part 5's MakeSED constructor -> _m25.make_seds)
  m25_cigale     Part 7, the observed-frame extraction of Part 7b (7b2 reads it; the rest of 7b = the deleted
                 cumulative campaign), Parts 7b2, 7c, 7c2, Part 8a (moved: 7d0 needs annulus_ism_truth), 7d0, 7e,
                 7d (7e before 7d: the region Z pins use its weights), the caveats of the run-order cell
Not here: Parts 2b-2e (Q3/Q4: V10 view, rejected classifiers), 7a / 7f / 8 (Q6), the run-order list (-> README).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from nbsplit import build, save, write_params, extract_knobs  # noqa: E402

SRC = {"pdf": ROOT / "powderday_flux_quenched_m25.ipynb"}
OUT = ROOT / "projects" / "pipeline"


def setup(section, extra=""):
    return ("code", "# ── setup: the knobs of this notebook (params.toml [common] + [" + section + "]) and the m25 "
            "chain's shared setup (_m25.py) ──\n"
            "from simbanator.io import params\n"
            f"globals().update(params.load(\"pipeline\", \"{section}\"))\n"
            "from _m25 import *\n" + extra)


# Part 0 knobs -> [common] (the Part 1 build knobs are dropped with Part 1)
import json  # noqa: E402
_pdf = json.load(open(SRC["pdf"]))
_src0, COMMON, _kept0 = extract_knobs("".join(_pdf["cells"][2]["source"]), "common")
DROP = {"TRACK_AGE_FRAC", "BUILD_MULTI_Z", "BUILD_BH"}
COMMON = [k for k in COMMON if k[0] not in DROP]

# ── edits on copied cells (exact, asserted) ────────────────────────────────────────────────────────
EDITS = [
    # Part 8a: the step-5 conversion (69a252d) put the fallback message at top level and swallowed the build
    ("pdf", 60, '''if ANNULUS_ISM is None:
    KAPPA, KAPPA_SRC = dust_opacity(KAPPA_UM, fallback_kappa_v=KAPPA_V_FALLBACK)
if KAPPA_SRC == "fallback":
    print(f"[kappa] RT dust file unreadable -> MW-like fallback "
          f"kappa_V={KAPPA_V_FALLBACK:g} cm2/g (A_U/A_V=1.55, A_J/A_V=0.28)")
    print(f"RT dust opacity''', '''if ANNULUS_ISM is None:
    KAPPA, KAPPA_SRC = dust_opacity(KAPPA_UM, fallback_kappa_v=KAPPA_V_FALLBACK)
    if KAPPA_SRC == "fallback":
        print(f"[kappa] RT dust file unreadable -> MW-like fallback "
              f"kappa_V={KAPPA_V_FALLBACK:g} cm2/g (A_U/A_V=1.55, A_J/A_V=0.28)")
    print(f"RT dust opacity'''),
    # Part 3b: says where its inputs come from now
    ("pdf", 26, "# Self-contained after Parts 0/0b: reads SELECTION_FITS + the anchor histories in SFHDIR.",
     "# Self-contained after the setup cell: reads SELECTION_FITS (Part 2 above) + the caesar radii."),
]

# ── m25_selection ─────────────────────────────────────────────────────────────────────────────────
SEL_INTRO = """# m25 pipeline 1/4 — the RT sample: quenched galaxies + a mass-matched star-forming control

The selection that every m25 RT / CIGALE product is built on (`powderday_selection`,
`output/cis25/tables/powderday_quenched_selection.fits`): at each of the `TARGET_REDSHIFTS` anchors, the quenched
galaxies (`log M* > 10`, `sSFR < 0.2/t_H`, `ngas > 20`, `nstar >= 20`, `M_dust >= 1e-4 M_H2`) and, for each, the
nearest-mass star-forming galaxy (`pop = 'SF'`, `match_gal_id`).

Split from `powderday_flux_quenched_m25.ipynb` Parts 1-3b (2026-12-01). What changed:
- **Part 1** (per-anchor caesar-progen histories, `BUILD_MULTI_Z` / `BUILD_BH`) is gone: the histories are the shared
  G4 product `anchor_histories` (star-ID chains) and the events the G3 product `critical_points`, both built by the
  jobs in `projects/pipeline/jobs/` (`submit_anchor_histories.sh`, `submit_critical_points.sh`; submit from the repository root).
- **Part 2** runs `selection.rt_sample` on them. Same galaxies as before (266 Q + 266 SF, checked 2026-12-01), so
  the RT products stay valid; the SFT / QT and AGN columns move with the chains, D1 and D2 (82 % of SFTs identical,
  the AGN class unchanged for 94 %).
- The three AGN classifiers are the coupling-class division that was **tested and rejected** (2026-11-27): their
  columns stay for the comparison panels, `agn_class` is not a default split of anything.
- Parts 2b-2e (classifier diagnostics) left the pipeline: 2d is view V10 (`plotting.view_feedback`, Q3).

Next: `m25_particles.ipynb` (Stage 0 cutouts), `m25_rt.ipynb` (Stage 1 RT), `m25_cigale.ipynb` (fluxes + CIGALE).
"""

P1 = """# Part 1 — the histories and the events (shared products, built by jobs)

`anchor_histories_cis25.hdf5` (G4: one group per anchor snapshot, the star-ID main branches of every galaxy that
passes the quenched rule without the dust/H2 cut, with the BH series on the same chains) and
`critical_points_cis25.csv` (G3: THE event times, D1). Both are built on the cluster:

```bash
sbatch projects/pipeline/jobs/submit_anchor_histories.sh cis25
sbatch projects/pipeline/jobs/submit_critical_points.sh cis25        # after the histories
```

This cell only reports their status; nothing is built here.
"""

P1_CODE = """# ── Part 1 — status of the shared inputs (nothing is built here) ──
import pandas as pd
for _name, _tags in (("anchor_histories", dict(box=SIM_NAME)), ("critical_points", dict(box=SIM_NAME)),
                     ("ism_prediction_catalogue", {})):
    _st = products.check(_name, **_tags)
    print(f"{_name:26s} {_st['status']:10s} {_st['path']}" + (f"  ({_st['why']})" if _st["why"] else ""))
HIST_FILE = str(products.path("anchor_histories", box=SIM_NAME))
EVENTS = pd.read_csv(products.path("critical_points", box=SIM_NAME))
CATALOGUE = Table.read(products.path("ism_prediction_catalogue"))
print(f"anchors {ANCHOR_SNAPS}")
"""

P2 = """# Part 2 — the selection, the events and the AGN columns (`selection.rt_sample`)

- **Selection** at the anchor row of `anchor_histories` (`selection.quenched_sample` with the `[common]` cuts).
- **SFT / QT** = the LAST event of `critical_points` (D1: SFR = 0 snapshots dropped); `tau_q_over_tH` = tau_q /
  Planck15 age(z_QT) as before.
- **AGN columns** on the same chains (`agn.xray_coupling`, D2: an f_Edd = 0 BH is dormant): `xstr_quench` = mean
  x_coup over [SFT, QT], `w_pre` = mean ungated w_jet over [SFT - `PRE_JET_WINDOW_GYR`, SFT], `agn_onset` = first
  x_coup >= `ONSET_THR` relative to [SFT, QT]; the three (rejected) classifiers `agn_class_qw / _pj / _pt`, and
  `agn_class` = the one named by `AGN_CLASSIFIER`.
- **SF control** from the catalogue cache: the `SF_MATCH_RATIO` nearest-mass galaxies with `sSFR >= 0.2/t_H` and the
  same gas / star / dust cuts, without replacement, most massive quenched galaxy first.

`WRITE_SELECTION = False` (params) only compares the new table with the one on disk; set it True to replace it.
The file it replaces is kept once as `powderday_quenched_selection_pre_starid.fits`.
"""

P2_CODE = """# ── Part 2 — the RT sample on the star-ID chains ──
import shutil
from simbanator.selection.rt_sample import rt_sample, RT_COLUMNS

_rows, _stats = rt_sample(HIST_FILE, EVENTS, ANCHOR_SNAPS, cat=CATALOGUE, box=SIM_NAME,
                          rule=dict(mass_floor=MASS_FLOOR, passive_factor=PASSIVE_FACTOR, ngas_min=NGAS_MIN,
                                    nstar_min=NSTAR_MIN, dust_to_h2_min=DUST_TO_H2_MIN),
                          sf_ratio=SF_MATCH_RATIO, xcoup=XCOUP, pre_window_gyr=PRE_JET_WINDOW_GYR,
                          onset_thr=ONSET_THR, thresholds=(PRE_THR_WEAK, PRE_THR_STRONG),
                          classifier=AGN_CLASSIFIER, age_of_z_gyr=lambda z: COSMO.age(z).value)
SEL = Table(rows=[[r[c] for c in RT_COLUMNS] for r in _rows], names=RT_COLUMNS)
SEL.meta["AGNCLASS"] = AGN_CLASSIFIER
STATS = Table(rows=[list(s.values()) for s in _stats], names=list(_stats[0]))
STATS.pprint(max_width=-1)
_popc = np.asarray(SEL["pop"], str)
print(f"\\n{len(SEL)} sources ({int((_popc == 'Q').sum())} Q + {int((_popc == 'SF').sum())} SF) "
      f"over {len(np.unique(SEL['snap']))} anchors")

# ── what changes against the table on disk ──
if os.path.exists(SELECTION_FITS):
    _old = Table.read(SELECTION_FITS)
    _ko = {(int(s), int(g), str(p)) for s, g, p in zip(_old["snap"], _old["gal_id"], np.asarray(_old["pop"], str))}
    _kn = {(int(s), int(g), str(p)) for s, g, p in zip(SEL["snap"], SEL["gal_id"], _popc)}
    print(f"rows: {len(_ko & _kn)} shared, {len(_kn - _ko)} new, {len(_ko - _kn)} gone")
    _io = {k: i for i, k in enumerate(zip(np.asarray(_old["snap"], int), np.asarray(_old["gal_id"], int),
                                          np.asarray(_old["pop"], str)))}
    _j = np.array([_io.get(k, -1) for k in zip(np.asarray(SEL["snap"], int), np.asarray(SEL["gal_id"], int), _popc)])
    _ok = _j >= 0
    for _c in RT_COLUMNS[5:]:
        if _c not in _old.colnames:
            continue
        _a, _b = np.asarray(SEL[_c])[_ok], np.asarray(_old[_c])[_j[_ok]]
        if _a.dtype.kind in "fi":
            _same = np.isclose(_a.astype(float), _b.astype(float), rtol=1e-9, atol=0, equal_nan=True)
        else:
            _same = _a.astype(str) == np.char.decode(_b, "utf-8") if _b.dtype.kind == "S" else _a.astype(str) == _b.astype(str)
        if not _same.all():
            print(f"  {_c:15s} differs on {int((~_same).sum()):3d} / {_ok.sum()} rows")

if WRITE_SELECTION:
    _stats_fits = os.path.join(TABLEDIR, "powderday_quenched_stats.fits")
    for _path in (SELECTION_FITS, _stats_fits):
        _keep = tagged_path(_path, "pre_starid")
        if os.path.exists(_path) and not products.provenance(_path).get("tree_links") and not os.path.exists(_keep):
            shutil.copy2(_path, _keep); print(f"kept the caesar-progen table -> {_keep}")
    SEL.write(SELECTION_FITS, overwrite=True)
    products.stamp(SELECTION_FITS, "powderday_selection", agn_classifier=AGN_CLASSIFIER)
    STATS.write(_stats_fits, overwrite=True)
    print(f"written -> {SELECTION_FITS}  (run Part 3b next: it adds the size flags)")
else:
    print("WRITE_SELECTION = False -> nothing written")
"""

P3_FIG = """# ── Part 3 — the funnel and the AGN columns per anchor ──
_tags = [z_tag(z) for z in STATS["z_target"]]
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
_steps = ["pool", "dust_h2_ok", "selected", "with_event", "sf_matched"]
_slbl = ["anchor_histories sample", "dust/H2 cut", "all cuts", "SFT/QT found", "SF matched"]
_x = np.arange(len(STATS)); _w = 0.16
for j, (st, sl) in enumerate(zip(_steps, _slbl)):
    axes[0].bar(_x + (j - 2) * _w, STATS[st], width=_w, label=sl)
axes[0].set_xticks(_x); axes[0].set_xticklabels(_tags)
axes[0].set_ylabel("N galaxies"); axes[0].legend(fontsize=10, frameon=False)
_bot = np.zeros(len(STATS))
for cl in ["strong", "intermediate", "weak", "no_AGN", "no_event", "unclassified"]:
    v = np.asarray(STATS[cl], float)
    axes[1].bar(_x, v, bottom=_bot, label=cl); _bot += v
axes[1].set_xticks(_x); axes[1].set_xticklabels(_tags)
axes[1].set_ylabel(f"N selected ({AGN_CLASSIFIER}, rejected division)"); axes[1].legend(fontsize=10, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(PLOTDIR, "sample_statistics.png"), dpi=150, bbox_inches="tight")
plt.show()
"""

P3_MD = """# Part 3 — Sample statistics

How many galaxies survive each cut per anchor. The pool is the `anchor_histories` sample (the quenched rule
without the dust/H2 cut), not the full catalogue: the old funnel's gas-content steps are part of that rule now.
"""

SPEC_SELECTION = [
    ("md", SEL_INTRO), setup("m25_selection"),
    ("md", P1), ("code", P1_CODE),
    ("md", P2), ("code", P2_CODE),
    ("md", P3_MD), ("code", P3_FIG),
    ("knobs", "pdf", 25, 26, "m25_selection"),
]

# ── m25_particles ─────────────────────────────────────────────────────────────────────────────────
PART_INTRO = """# m25 pipeline 2/4 — Stage 0: the per-galaxy particle files and their QC

Split from `powderday_flux_quenched_m25.ipynb` Parts 4, 4b, 4c (2026-12-01), unchanged apart from the knobs (now in
`params.toml [m25_particles]`). Reads the selection written by `m25_selection.ipynb`; writes the
`filtered_particles` cutouts (cluster), `annulus_particle_counts.fits` and `aperture_metallicities.fits`.
"""
SPEC_PARTICLES = [("md", PART_INTRO), setup("m25_particles"), ("knobs", "pdf", 27, 32, "m25_particles")]

# ── m25_rt ────────────────────────────────────────────────────────────────────────────────────────
RT_INTRO = """# m25 pipeline 3/4 — Stage 1: the RT runs (selection HDF5 + Slurm masters) and the aperture QC

Split from `powderday_flux_quenched_m25.ipynb` Parts 5-6 (2026-12-01). Part 5's MakeSED constructor cell is
`_m25.make_seds()` now (the CIGALE notebook needs the same handles). After Part 5: `bash submit_all_snaps.sh` in
each of the three run trees under `output/cis25/sed_quenched_regions/<run_tag>/powderday_sed_out/`.
"""
SPEC_RT = [("md", RT_INTRO), setup("m25_rt", "makeseds = make_seds()\n"),
           ("knobs", "pdf", 33, 33, "m25_rt"), ("knobs", "pdf", 35, 37, "m25_rt")]

# ── m25_cigale ────────────────────────────────────────────────────────────────────────────────────
CG_INTRO = """# m25 pipeline 4/4 — Stage 2: fluxes, CIGALE inputs, priors, runs and the SIMBA truth

Split from `powderday_flux_quenched_m25.ipynb` (2026-12-01): Part 7, Part 7b's observed-frame extraction (the
`cigale_fluxes_*` intermediates 7b2 differences; the per-aperture CIGALE inputs of the abandoned cumulative campaign
are not written any more), Parts 7b2, 7c, 7c2, **8a** (moved here: 7d0 needs `annulus_ism_truth`; its build gate
was broken by the step-5 conversion and is fixed), 7d0, 7d, 7e. The analyses of these products (7a / 7f / 8, A_V and
the red cores) are Q6's.

Order (as the cells): 7 -> 7b (extraction) -> 7b2 -> 7c -> 7c2 -> 8a (cluster) -> 7d0 -> 7e (cluster; the region Z
pins use its mass weights) -> 7d (cluster: prepare, then `sbatch cigale_runs_regions/submit_cigale_regions.job`).
"""
P7B_MD = """# Part 7b — observed-frame fluxes for CIGALE

CIGALE compares redshifted models to observed photometry, so Part 7b2 differences OBSERVED-frame rungs (the Part 7
catalogs stay rest-frame). Only the extraction is kept from the old Part 7b.
"""
P7B_CODE = """# ── Part 7b: observed-frame per-aperture fluxes (the cigale_fluxes_* intermediates Part 7b2 reads) ──
CIGALE_FLUX_FILES = extract_flux_set(redshift=True, prefix="cigale_fluxes")
print(f"{len(CIGALE_FLUX_FILES)} observed-frame flux tables")
"""


def _caveats():
    s = "".join(_pdf["cells"][90]["source"])
    i = s.index("**Caveats.**")
    return "# Conventions and caveats of the RT + CIGALE chain\n\n" + s[i:]


SPEC_CIGALE = [("md", CG_INTRO), setup("m25_cigale", "makeseds = make_seds()\n"),
               ("knobs", "pdf", 38, 40, "m25_cigale"), ("md", P7B_MD), ("code", P7B_CODE),
               ("knobs", "pdf", 45, 50, "m25_cigale"),
               ("md", "# Part 8a — per-aperture / annulus ISM truth (moved from the red-cores part: 7d0 needs it)\n\n"
                      "Dust, gas and cold-gas masses of each projected aperture / annulus / sightline from the Stage-0 "
                      "cutouts (`annulus_ism_truth`). Read by Part 7d0 here and by Q6's red-core tests."),
               ("knobs", "pdf", 60, 60, "m25_cigale"),
               ("knobs", "pdf", 51, 52, "m25_cigale"), ("knobs", "pdf", 55, 56, "m25_cigale"),
               ("knobs", "pdf", 53, 54, "m25_cigale"), ("md", None)]


def main():
    sections = {"common": COMMON}
    kept = {}
    for name, spec in (("m25_selection", SPEC_SELECTION), ("m25_particles", SPEC_PARTICLES),
                       ("m25_rt", SPEC_RT), ("m25_cigale", SPEC_CIGALE)):
        spec = [("md", _caveats()) if p == ("md", None) else p for p in spec]
        nb, kn, kp = build(spec, SRC, edits=EDITS)
        save(nb, OUT / f"{name}.ipynb")
        sec = list(kn.get(name, []))
        if name == "m25_selection":
            sec.insert(0, ("WRITE_SELECTION", False, ["replace powderday_quenched_selection.fits with the star-ID "
                                                       "rebuild (False: compare only)"]))
        sections[name] = sec
        kept[name] = kp.get(name, [])
        print(f"{name}: {len(nb['cells'])} cells, {len(sec)} knobs")
    write_params(OUT / "params.toml", sections, header=(
        "# Knobs of the pipeline notebooks (G8): [common] is read by every notebook (projects/pipeline/_m25.py),\n"
        "# each notebook reads its own section on top (simbanator.io.params.load). Values carried over from the\n"
        "# cluster copies on 2026-12-01; tune them here, never in the cells. TOML has no null: \"None\" = None."))
    for k, v in kept.items():
        if v:
            print(f"  [{k}] ALL_CAPS names left in the code (derived / not literal): {', '.join(sorted(set(v)))}")


if __name__ == "__main__":
    main()
