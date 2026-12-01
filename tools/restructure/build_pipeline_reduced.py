"""Step 7, pipeline/: the reduced-particle products (2026-12-01).

    python tools/restructure/build_pipeline_reduced.py   # writes projects/pipeline/m25_reduced.ipynb, boxcomp_plan.ipynb
                                                         # + their params blocks

m25_reduced  = ks_tracks_quenched_m25 Parts 1 (epochs, now on anchor_histories + critical_points), 1 QC, 2 (plan),
               2b (post-SFT plan), the cluster steps, 3 (Sigma_H2 / SFR), 3 QC, 3b (zone kinematics), 3c (budget).
               Parts 4-5 (the K-S plane, the regions on the quench clock) stay in the notebook (Q2 / view V11).
boxcomp_plan = box_resolution_comparison Part 2 (the subsample + the two plans). Parts 1, 3, 4 stay there (Q5).
Sources = the local notebooks (code identical to the cluster copies on 2026-12-01). Knobs -> params.toml.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from nbsplit import build, save, upsert_block, toml_value  # noqa: E402

SRC = {"ks": ROOT / "ks_tracks_quenched_m25.ipynb", "box": ROOT / "box_resolution_comparison.ipynb"}
OUT = ROOT / "projects" / "pipeline"

# ── m25_reduced ───────────────────────────────────────────────────────────────────────────────────
INTRO = r"""# m25 pipeline — the reduced particle files at the critical epochs, and what is measured on them

The quenched m25 sample (`powderday_selection`, 266 Q + 266 SF) followed through its **critical epochs** (sSFR peak,
sSFR minimum, SFT, QT, post-quench, H$_2$ trough, anchor, track end, AGN ignition, jet onset), the reduced particle
files of every epoch (`build_reduced_particles_job.py`: 100 kpc, stellar principal frame, CAESAR member flags), and the
particle measurements other notebooks read:

| part | writes | read by |
|---|---|---|
| 1 | `ks_track_epochs` (one row per anchor x galaxy x stage: snap, gx = the catalogue index of the main progenitor) | 2, 3, ks_tracks Parts 4-5, paper_figures |
| 2 / 2b | the plans `dust_profile_plan_kstracks{,_postsft}.hdf5` + `ks_postsft_map.csv` | the cluster job |
| 3 | `ks_track_measurements` (Sigma_H2 / SFR in 6 apertures, CAESAR members) | ks_tracks Part 4 |
| 3b | `ks_stage_kinematics` (kappa_rot gas / H2 / stars + stellar age in the core / outskirt / 10 kpc) | paper_figures Part 5 |
| 3c | `ks_stage_budget` (dust / H2 / gas + radial flows in shells to 100 kpc, escape speed) | agn_states Part 25 |

Split from `ks_tracks_quenched_m25.ipynb` Parts 1-3c (2026-12-01). What changed:
- **Part 1** walks the star-ID chains of `anchor_histories` (G4; `cat_idx` = gx) with the same stage recipe
  (`histories.stage_epochs` = `events.build_stage_records`), not the per-anchor caesar-progen histories + progenitor
  index (flagged stale, G1). SFT / QT are checked against `critical_points` (same finder: must agree). The AGN
  stages are G3's: `agn_ign` = `t_ign` (first radiative state), `jet_on` = `t_jet` (SIMBA's jet criterion), as in
  view V10, not Part 2d's half-peak BHAR / w_jet >= 0.5 (rejected-classifier product). The catalogue radii are
  physical kpc (the caesar-progen histories carried comoving ones).
- `WRITE_EPOCHS = false` (default): the star-ID table is built and **compared** with the cached one (same (snap, gx)
  per stage?), and Parts 2-3 keep running on the cached table — the one the reduced files on disk were planned for.
  `true` replaces it; then re-run Part 2 (`BUILD_PLAN = true`) and submit: the job extracts only the new (snap, gx).
- The epochs no longer carry a re-labelled AGN class on load: the class (a rejected division) is the selection's at
  build time; analyses join the selection table themselves.
- The plans are written by `particles.cutouts.write_reduced_plan`; Part 2b's rows come from
  `histories.postsft_rows` (the same chains, `critical_points`' SFT).
- Knobs in `params.toml [m25_reduced]` (values unchanged).
"""

SETUP = r"""# ── setup: knobs (params.toml [m25_reduced]), simulation, paths, stages ──
import os
import gc
import warnings
import numpy as np
import h5py
import pandas as pd
import matplotlib.pyplot as plt
from astropy.table import Table, join, vstack
from astropy.cosmology import Planck15 as COSMO      # same as the quenching machinery / histories

from simbanator.io import params, output_dir, z_tag, products
from simbanator.io.tables import as_str, write_table
from simbanator.io.simba import Simulation
from simbanator.io import catalogs
from simbanator.histories import events, stage_epochs, postsft_rows
from simbanator.particles import ks as pks, kinematics, grains, cutouts

globals().update(params.load("pipeline", "m25_reduced", common=False))

sim = Simulation(SIM_NAME)
PARTICLE_PREFIX = sim.file_format.split("_{")[0]     # 'm25n512' — reduced-file prefix (the job derives the same)
OUT = str(output_dir(SIM_NAME))
SFHDIR = os.path.join(OUT, "caesar_sfh")
KSDIR = os.path.join(OUT, "ks_tracks")               # caches (epochs, measurements, kinematics, budget)
FIGDIR = os.path.join(OUT, "plots", "ks_tracks")     # QC figures
PLAN_DIR = os.path.join(SFHDIR, "prof_kstracks")
PLAN_PATH = str(products.path("dust_profile_plan", sim=SIM_NAME, plan="kstracks"))
REDUCED_DIR = os.path.join(OUT, "reduced_particles")
REDUCED_PREFIX = PARTICLE_PREFIX
SELECTION_FITS = str(products.path("powderday_selection", sim=SIM_NAME))
EPOCHS_FITS = str(products.path("ks_track_epochs", sim=SIM_NAME))
MEAS_FITS = str(products.path("ks_track_measurements", sim=SIM_NAME))
for _d in (KSDIR, FIGDIR):
    os.makedirs(_d, exist_ok=True)

# the anchor ladder (snapshot nearest each target redshift)
_sall = np.array([s for s in range(152) if np.isfinite(float(sim.get_z_from_snap(s)))])
_zall = np.array([float(sim.get_z_from_snap(s)) for s in _sall])
ANCHORS = {}
for _zt in TARGET_REDSHIFTS:
    _snap = int(_sall[np.argmin(np.abs(_zall - _zt))])
    ANCHORS[_zt] = dict(z_target=_zt, tag=z_tag(_zt), snap=_snap, z=float(sim.get_z_from_snap(_snap)))

STAGES_KS = list(events.STAGES_KS)       # sf_peak, ssfr_min, sft, qt, post_quench, gas_min, anchor, end + agn_ign, jet_on
STAGES_BH = list(events.STAGES_BH)
STAGES_DRAW = ["sft", "qt", "end"]       # the drawn K-S track (ks_tracks Part 4); the QC of 3b / 3c reports these
FH2_MIN_END = events.FH2_MIN_END         # `end` = the anchor when M_H2/M* > 1e-4, else the last snapshot above it
STAGE_LABEL = {"sf_peak": "sSFR peak", "ssfr_min": "sSFR min", "sft": "SFT (quench start)", "qt": "QT (quench end)",
               "post_quench": "post-quench", "gas_min": r"H$_2$ trough", "anchor": "anchor", "end": "track end",
               "agn_ign": "AGN ignition", "jet_on": "jet-mode onset"}
STAGE_COLOR = {"sf_peak": "#1b9e77", "sft": "#e6ab02", "qt": "#d95f02", "post_quench": "#a6761d",
               "gas_min": "#7570b3", "anchor": "#1f1f1f", "end": "#1f1f1f", "ssfr_min": "0.5"}
FIXED_AP_KPC = tuple(pks.FIXED_AP_KPC)   # 1, 3.162, 10 kpc
AP_LABELS = list(pks.AP_LABELS)          # + R50_H2 / R50_star / R50_SFR
A_TO_T = catalogs.make_a_to_t(COSMO)     # star formation scale factor -> cosmic time [Gyr]
print(f"sim={sim.name}  prefix={PARTICLE_PREFIX}  anchors {[(A['snap'], A['z_target']) for A in ANCHORS.values()]}")
"""

MD1 = r"""## Part 1 — critical epochs of every quenched galaxy (star-ID chains)

One row per (anchor, galaxy, stage) with the snapshot + catalogue index of the main progenitor at that epoch (`gx`,
-1 when the chain has no catalogue entry there or the stage lies beyond the anchor), the epoch times and the catalogue
values at that row (for the Part 3 cross-check). Star-forming partners (`pop = SF`) get an `anchor` row only.
Inputs: `anchor_histories` + `critical_points` (cluster jobs `submit_anchor_histories.sh` / `submit_critical_points.sh`)
and the selection (`m25_selection`)."""

P1 = r"""# ── Part 1 — epochs table (star-ID chains; compared with the cached table unless WRITE_EPOCHS) ──
HIST_FILE = str(products.require("anchor_histories", box=SIM_NAME))
CP = pd.read_csv(products.require("critical_points", box=SIM_NAME))
SEL = Table.read(products.require("powderday_selection", sim=SIM_NAME))
_rows, _chk = stage_epochs(HIST_FILE, SEL, events=CP, include_sf=INCLUDE_SF_CONTROL, fh2_min=FH2_MIN_END,
                           age_of_z_gyr=lambda z: COSMO.age(z).value,
                           anchor_z={A["snap"]: A["z_target"] for A in ANCHORS.values()})
NEW_EPOCHS = Table(rows=_rows)
print(f"star-ID epochs: {len(NEW_EPOCHS)} rows for {_chk['n_q']} quenched galaxies; "
      f"{_chk['n_bh']} with an AGN stage on their branch")
print(f"  SFT / QT vs critical_points: {_chk['cp_pairs']} pairs, max |dt| = {_chk['cp_dmax_gyr']:.3g} Gyr, "
      f"{_chk['cp_nfin']} finiteness mismatches (same finder: expect 0 / 0)")
print(f"  t_qt vs the selection table: max |dt| = {_chk['sel_dmax_gyr']:.3g} Gyr, {_chk['sel_nfin']} finiteness mismatches "
      "(a selection written before the star-ID rebuild differs where the chains do)")
if _chk["cp_nfin"] or _chk["cp_dmax_gyr"] > 1e-6:
    warnings.warn("the stage recipe and critical_points disagree on SFT / QT: histories or finder changed since the job ran")

if os.path.exists(EPOCHS_FITS):
    OLD_EPOCHS = Table.read(EPOCHS_FITS)
    _key = lambda T: {(int(a), int(g), str(s)): (int(n), int(x)) for a, g, s, n, x in zip(
        T["anchor_snap"], T["gal_id"], as_str(T["stage"]), T["snap"], T["gx"])}
    _o, _n = _key(OLD_EPOCHS), _key(NEW_EPOCHS)
    print(f"\nagainst the cached {os.path.basename(EPOCHS_FITS)} ({len(OLD_EPOCHS)} rows): same (snap, gx) per stage")
    for st in STAGES_KS:
        ks_ = [k for k in _o if k[2] == st]
        both = [k for k in ks_ if k in _n]
        same = sum(_o[k] == _n[k] for k in both)
        print(f"  {st:12s} cached {len(ks_):4d}  in both {len(both):4d}  same file {same:4d}"
              f"  new only {sum(1 for k in _n if k[2] == st and k not in _o):4d}")
else:
    OLD_EPOCHS = None
if WRITE_EPOCHS or OLD_EPOCHS is None:
    write_table(NEW_EPOCHS, EPOCHS_FITS); products.stamp(EPOCHS_FITS, "ks_track_epochs")
    EPOCHS = NEW_EPOCHS
    print(f"wrote {len(EPOCHS)} rows -> {EPOCHS_FITS} (re-run Part 2 with BUILD_PLAN = true for the new files)")
else:
    EPOCHS = OLD_EPOCHS
    print("Parts 2-3 run on the CACHED table (WRITE_EPOCHS = true replaces it)")

_st_col, _pop_col = as_str(EPOCHS["stage"]), as_str(EPOCHS["pop"])
print("\nrows per stage (Q):", {st: int(((_st_col == st) & (_pop_col == "Q")).sum()) for st in STAGES_KS})
print("SF control rows:", int((_pop_col == "SF").sum()),
      "| Q stage rows with a tracked progenitor (gx>=0):", int(((_pop_col == "Q") & (np.asarray(EPOCHS["gx"]) >= 0)).sum()))
"""

P2B = r"""# ── Part 2b — the post-SFT plan (gated): every main-branch snapshot from just before SFT to the anchor ──
# Part 2's plan holds the CRITICAL POINTS only. The budget of Part 3c wants the FULL track after SFT — the core, the outskirt and
# the CGM shells at every snapshot between t_SFT - PLAN2B_PRE_GYR and the anchor — so this cell lists those (snap, gx) on the
# star-ID chains (histories.postsft_rows), writes them as a SECOND plan for build_reduced_particles_job.py (the same job, a second
# sbatch) and keeps the (anchor, gal_id) <-> (snap, gx) map with the times in ks_postsft_map.csv (Part 3c, agn_states Part 25).
PLAN2B_PATH = str(products.path("dust_profile_plan", sim=SIM_NAME, plan="kstracks_postsft"))
POSTSFT_MAP = str(products.path("ks_postsft_map", sim=SIM_NAME))
SBATCH_CMD_2B = ("cd /mnt/home/glorenzon/analize_simba_cgm && mkdir -p logs && sbatch --array=0-15%4 projects/pipeline/jobs/submit_reduced_particles.sh "
                 + os.path.relpath(PLAN2B_PATH, "/mnt/home/glorenzon/analize_simba_cgm"))
if BUILD_PLAN_POSTSFT:
    _M2B = pd.DataFrame(postsft_rows(str(products.require("anchor_histories", box=SIM_NAME)),
                                     Table.read(SELECTION_FITS), pd.read_csv(products.require("critical_points", box=SIM_NAME)),
                                     pre_gyr=PLAN2B_PRE_GYR))
    _M2B.to_csv(POSTSFT_MAP, index=False)
    _pairs2b = sorted(set(zip(_M2B["snap"].astype(int), _M2B["gx"].astype(int))))
    _have2b = sum(os.path.exists(cutouts.reduced_path(REDUCED_DIR, REDUCED_PREFIX, s, g)) for s, g in _pairs2b)
    cutouts.write_reduced_plan(PLAN2B_PATH, SIM_NAME, _pairs2b,
                               "m25_reduced Part 2b: every main-branch snapshot from t_SFT - %.2f Gyr to the anchor" % PLAN2B_PRE_GYR,
                               provenance={c: _M2B[c].to_numpy() for c in ("anchor_snap", "gal_id", "snap", "gx")},
                               rmax_kpc=100.0, stages="branch", selection_fits=SELECTION_FITS, n_epochs=int(len(_M2B)))
    products.stamp(PLAN2B_PATH, "dust_profile_plan")
    print(f"wrote plan -> {PLAN2B_PATH}: {len(_pairs2b)} unique (snap, gx) over {len(set(s for s, _ in _pairs2b))} snapshots, "
          f"{_have2b} cutouts already on disk; the map -> {POSTSFT_MAP} ({len(_M2B)} rows)")
    print("submit on the cluster (the same job as Part 2, this plan as its argument):\n  " + SBATCH_CMD_2B)
elif os.path.exists(PLAN2B_PATH):
    _pp2b = cutouts.read_reduced_plan(PLAN2B_PATH)
    _have2b = sum(os.path.exists(cutouts.reduced_path(REDUCED_DIR, REDUCED_PREFIX, s, g)) for s, g in _pp2b)
    print(f"post-SFT plan: {len(_pp2b)} entries, {_have2b} cutouts on disk"
          + ("" if _have2b == len(_pp2b) else " -> submit / resubmit with:\n  " + SBATCH_CMD_2B))
else:
    print("no post-SFT plan yet (Part 3c then measures the critical points only) -> BUILD_PLAN_POSTSFT = true and re-run this cell")
"""

PLAN_OLD = '''    os.makedirs(PLAN_DIR, exist_ok=True)
    _tmp = PLAN_PATH + ".part"
    with h5py.File(_tmp, "w") as f:
        f.attrs["sim_name"] = SIM_NAME
        f.attrs["note"] = "ks_tracks_quenched_m25.ipynb: quenched sample at its critical epochs (+ SF controls at the anchor)"
        f.attrs["rmax_kpc"] = 100.0
        f.attrs["stages"] = ",".join(STAGES_KS)
        f.attrs["selection_fits"] = SELECTION_FITS
        f.attrs["n_epochs"] = int(_ok.sum())
        f.create_dataset("entry_gx", data=np.array([g for _, g in _pairs], np.int64))
        f.create_dataset("entry_snap", data=np.array([s for s, _ in _pairs], np.int32))
        m = f.create_group("map")                        # provenance, ignored by the job
        _E = EPOCHS[_ok]
        for c in ("anchor_snap", "gal_id", "snap", "gx"):
            m.create_dataset(c, data=np.asarray(_E[c], np.int64))
        for c in ("pop", "stage"):
            m.create_dataset(c, data=np.asarray(as_str(_E[c]), dtype=object), dtype=h5py.string_dtype())
    os.replace(_tmp, PLAN_PATH)
'''
PLAN_NEW = '''    _E = EPOCHS[_ok]
    _prov = {c: np.asarray(_E[c], np.int64) for c in ("anchor_snap", "gal_id", "snap", "gx")}
    _prov.update({c: as_str(_E[c]) for c in ("pop", "stage")})
    cutouts.write_reduced_plan(PLAN_PATH, SIM_NAME, _pairs,
                               "m25_reduced Part 2: quenched sample at its critical epochs (+ SF controls at the anchor)",
                               provenance=_prov, rmax_kpc=100.0, stages=",".join(STAGES_KS),
                               selection_fits=SELECTION_FITS, n_epochs=int(_ok.sum()))
'''
PLAN_READ_OLD = '''    with h5py.File(PLAN_PATH, "r") as f:
        _pp = set(zip(f["entry_snap"][:].astype(int), f["entry_gx"][:].astype(int)))
'''
PLAN_READ_NEW = '''    _pp = set(cutouts.read_reduced_plan(PLAN_PATH))
'''

EDITS = [
    ("ks", 8, PLAN_OLD, PLAN_NEW),
    ("ks", 8, PLAN_READ_OLD, PLAN_READ_NEW),
    ("ks", 13, '# ── Part 3 QC', '# ── Part 3 QC (catalogue radii: physical kpc on the star-ID epochs, comoving on the cached table)'),
]

# knobs of the setup + Part 1 (values = ks_tracks Part 0)
REDUCED_KNOBS = [
    ("SIM_NAME", "cis25", ["SIMBA high-res 25 Mpc/h box (m25n512); must exist in config/simulations.json"]),
    ("TARGET_REDSHIFTS", [0.3, 0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.8, 2.0], ["the m25 anchor ladder"]),
    ("WRITE_EPOCHS", False, ["replace ks_track_epochs.fits with the star-ID table (False: compare only, Parts 2-3 on the cached one)"]),
    ("INCLUDE_SF_CONTROL", True, ["SF partners at their anchor as a reference cloud"]),
    ("MEMBER_ONLY", True, ["CAESAR glist / slist particles only"]),
    ("NGAS_MIN", 10, ["particle floors (aperture gas / R50_H2 / R50_star)"]),
    ("NH2_MIN", 5, []),
    ("NSTAR_MIN", 10, []),
    ("SFR_WINDOWS_MYR", [25.0, 100.0], []),
    ("BUILD_PLAN", False, ["Part 2: write the SLURM extraction plan"]),
    ("OVERWRITE_MEASUREMENTS", False, ["Part 3 cache"]),
]

SPEC = [
    ("md", INTRO),
    ("code", SETUP),
    ("md", MD1),
    ("code", P1),
    ("cells", "ks", 6, 6),            # Part 1 QC
    ("cells", "ks", 7, 7),            # Part 2 md
    ("knobs", "ks", 8, 8, "m25_reduced"),
    ("knobs", "ks", 9, 9, "m25_reduced"),   # placeholder, replaced below by P2B (knobs extracted from the original)
    ("cells", "ks", 10, 11),
    ("knobs", "ks", 12, 13, "m25_reduced"),
    ("cells", "ks", 14, 14),
    ("knobs", "ks", 15, 15, "m25_reduced"),
    ("cells", "ks", 16, 16),
    ("knobs", "ks", 17, 17, "m25_reduced"),
]

# ── boxcomp_plan ──────────────────────────────────────────────────────────────────────────────────
BOX_INTRO = r"""# Box comparison — the reduced-particle plans (cis25 + cis100)

`box_resolution_comparison.ipynb` Part 2, moved to the pipeline (2026-12-01): a capped random subsample per (box,
anchor, class, mass bin) of the box-comparison sample (written by that notebook's Part 1, `boxcomp_sample.fits`) ->
`boxcomp_extract_sample.fits` (read by its Part 3) and one plan per box for `build_reduced_particles_job.py` (the job
is idempotent: galaxies already extracted for other campaigns are skipped). Then, on the cluster:

```bash
cd /mnt/home/glorenzon/analize_simba_cgm && mkdir -p logs
for s in cis25 cis100; do
  sbatch --array=0-1 projects/pipeline/jobs/submit_reduced_particles.sh output/$s/caesar_sfh/prof_boxcomp/dust_profile_plan_boxcomp.hdf5
done
```

(2 array tasks = one per anchor snapshot; raise `--mem` if an m100 snapshot pass swaps.) The plan is the script's
first argument: the old `DUST_PLAN=... sbatch` form only works with the assignment on the same line as `sbatch`.
Knobs in `params.toml [boxcomp_plan]`; they must equal box_resolution_comparison Part 0 (the same SEED gives the same
subsample).
"""

BOX_CODE = r"""# ── the subsample + the plans ──
import os
import numpy as np
from astropy.table import Table
from simbanator.io import params, output_dir, products, catalogs
from simbanator.particles.cutouts import write_reduced_plan

globals().update(params.load("pipeline", "boxcomp_plan", common=False))
OUTDIR = str(output_dir("box_resolution"))
SAMPLE = Table.read(f"{OUTDIR}/boxcomp_sample.fits")          # box_resolution_comparison Part 1


def bin_label(lo, hi):
    return f"{lo:g}-{hi:g}"


def reduced_path(sim, snap, gx):
    return str(products.path("reduced_particles", sim=sim, snap=int(snap), gal=int(gx), prefix=catalogs.file_prefix(sim)))


rng = np.random.default_rng(SEED)
keep_idx = []
for sim in SIMS:
    for snap in ANCHORS:
        for cls in CLASSES:
            for lo, hi in MASS_BINS:
                idx = np.flatnonzero((SAMPLE["sim"] == sim) & (SAMPLE["snap"] == snap) & (SAMPLE["cls"] == cls)
                                     & (SAMPLE["massbin"] == bin_label(lo, hi)))
                if len(idx) > CAP_PER_CELL:
                    idx = rng.choice(idx, CAP_PER_CELL, replace=False)
                keep_idx.extend(idx.tolist())

EXTRACT = SAMPLE[sorted(keep_idx)]
EXTRACT.write(f"{OUTDIR}/boxcomp_extract_sample.fits", overwrite=True)

for sim in SIMS:
    sub = EXTRACT[EXTRACT["sim"] == sim]
    plan = str(products.path("dust_profile_plan", sim=sim, plan="boxcomp"))
    write_reduced_plan(plan, sim, zip(sub["snap"], sub["gal_id"]), "box_resolution_comparison statistical sample")
    products.stamp(plan, "dust_profile_plan")
    have = sum(os.path.exists(reduced_path(sim, r["snap"], r["gal_id"])) for r in sub)
    print(f"[{sim}] plan: {len(sub)} galaxies -> {plan}")
    print(f"        reduced files already on disk: {have}/{len(sub)}")
"""

BOX_KNOBS = [
    ("SIMS", ["cis25", "cis100"], []),
    ("ANCHORS", [134, 105], ["same snap <-> z mapping in both boxes"]),
    ("CLASSES", ["Q", "SF"], []),
    ("MASS_BINS", [[10.0, 10.4], [10.4, 10.8], [10.8, 11.6]], []),
    ("CAP_PER_CELL", 60, ["extraction subsample per (box, anchor, class, mass bin); number densities use the FULL selection"]),
    ("SEED", 42, []),
]


def _block(sections):
    out = []
    for name, knobs in sections.items():
        out.append(f"[{name}]")
        for k, v, c in knobs:
            out += [f"# {line}" if line else "#" for line in c]
            out.append(f"{k} = {toml_value(v)}")
        out.append("")
    return "\n".join(out)


def main():
    nb, knobs, kept = build(SPEC, SRC, edits=EDITS, template="ks")
    # the Part 2b cell: the original's knobs (BUILD_PLAN_POSTSFT, PLAN2B_PRE_GYR) are kept, its code replaced
    i2b = next(i for i, c in enumerate(nb["cells"]) if "".join(c["source"]).startswith("# ── Part 2b"))
    nb["cells"][i2b]["source"] = P2B.splitlines(keepends=True)
    nb["cells"][i2b]["outputs"], nb["cells"][i2b]["execution_count"] = [], None
    sec = REDUCED_KNOBS + [k for k in knobs.get("m25_reduced", []) if k[0] not in {x[0] for x in REDUCED_KNOBS}]
    save(nb, OUT / "m25_reduced.ipynb")
    upsert_block(OUT / "params.toml", "m25_reduced", _block({"m25_reduced": sec}))
    print(f"m25_reduced: {len(nb['cells'])} cells, {len(sec)} knobs; ALL_CAPS left in code: {sorted(set(kept.get('m25_reduced', [])))}")

    import nbformat
    bnb = nbformat.v4.new_notebook()
    bnb.metadata = json.load(open(SRC["box"]))["metadata"]
    bnb.cells = [nbformat.v4.new_markdown_cell(BOX_INTRO.strip("\n")), nbformat.v4.new_code_cell(BOX_CODE.strip("\n"))]
    nbformat.write(bnb, str(OUT / "boxcomp_plan.ipynb"))
    upsert_block(OUT / "params.toml", "boxcomp_plan", _block({"boxcomp_plan": BOX_KNOBS}))
    print("boxcomp_plan: 2 cells")


if __name__ == "__main__":
    main()
