"""Step 7, pipeline/: the RT campaign notebook on rt.campaign (view R1), 2026-12-01.

    python tools/restructure/build_pipeline_rt.py      # writes projects/pipeline/rt_campaign.ipynb + its params block

One notebook replaces three (cluster copies = local copies on 2026-12-01):
  analogues_specphot_almac11_rt     -> CAMPAIGN = "almac11"   (canonical: Parts 0-6)
  analogues_specphot_cis100_rt_agn  -> CAMPAIGN = "ceers_agn" (finished; kept so its tables can be re-derived)
  powderday_flux_quenched_m25_rt    -> CAMPAIGN = "m25_arms"
and (2026-12-01, the visuals project) CAMPAIGN = "galaxies" replaces the staging of starburst_vs_aging Part 8s and
multiscale_figure section 4: any set of (snap, gal_id) written as the rt_keys product, dust on + dust off.
The selection is selection.analogues (= almac11 Part 2; cis100_rt_agn Part 2 with the widening and the AGN fallback
off), the rest is rt.campaign. The knobs are the notebooks' values, in params.toml (marked block "rt_campaign").
"""
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from nbsplit import upsert_block  # noqa: E402

OUT = ROOT / "projects" / "pipeline"

PARAMS = r'''
[rt_campaign]
# which campaign the notebook prepares:
#   "almac11"   ALMA-C11 + CEERS analogues in m100, five arms (dust on/off, Nenkova i = 90/60/30)
#   "m25_arms"  the m25 RT sample (powderday_selection): three Nenkova arms beside the three existing trees
#   "ceers_agn" CEERS 719/2962 AGN-on (Hopkins) + AGN-off top-up in m100 (finished 2026-07; re-derives its tables)
#   "galaxies"  any free-standing set of galaxies (the rt_keys product a visuals notebook writes): dust on + dust off
CAMPAIGN = "almac11"
PARTITION = "INTEL_SKYLAKE,INTEL_CASCADE,INTEL_PHI,INTEL_HASWELL"

[rt_campaign_almac11]
SIM_NAME = "cis100"
PARTICLE_PREFIX = "m100n1024"
# repository-relative
ALMAC11_CSV = "ALMAC11_sed_ism_modeling_results.csv"
# per-target table in almac11_specphot/
SELECTION_NAME = "rt_selection_{tid}.fits"
# False: compare the selection with the tables on disk (rt_selection_*, rt_union) and write nothing
WRITE_SELECTION = false
PASSIVE_FACTOR = 0.2
NGAS_MIN = 21
NSTAR_MIN = 20
EPS_RAD = 0.1
AGN_FEDD_MIN = 0.02
AGN_LBOL_MIN = 1e43
# cap per (target, AGN class), nearest kept
MAX_PER_GROUP = 20
# below this, the L_bol-only fallback gate is used for that target
AGN_MIN_PER_TARGET = 5
DLOGM_DEFAULT = 0.3
DAGE_GYR_DEFAULT = 1.0
# auto-widen the age window until at least this many pass
MIN_ANALOGUES = 5
# Gyr per widening step
DAGE_WIDEN_STEP = 0.5
# Gyr, hard stop for the widening
DAGE_MAX = 3.5
# per-target window overrides (CEERS values reproduce the chab-run selection exactly)
OVERRIDES = { "719" = { dlogm = 0.3, dage_gyr = 0.85 }, "2962" = { dlogm = 0.4, dage_gyr = 1.0 } }
# CEERS pair (Chabrier values, analogues_specphot_cis100_rt_agn Part 0)
CEERS_TARGETS = { "719" = { z = 1.463, snap = 91, z_snap = 1.4584, logm = 10.29, age_gyr = 2.65 }, "2962" = { z = 1.266, snap = 96, z_snap = 1.278, logm = 10.68, age_gyr = 3.3 } }
EXTRACT_PTYPES = ["PartType0", "PartType4", "PartType5"]

[rt_campaign_ceers_agn]
SIM_NAME = "cis100"
PARTICLE_PREFIX = "m100n1024"
ALMAC11_CSV = "None"
# per-target table in analogues_specphot/ (the Salpeter-era rt_selection_{tid}.fits stay untouched)
SELECTION_NAME = "rt_selection_chab_{tid}.fits"
# False: compare with rt_selection_chab_* and agnoff_source_map_chab.fits on disk and write nothing
WRITE_SELECTION = false
PASSIVE_FACTOR = 0.2
NGAS_MIN = 21
NSTAR_MIN = 20
EPS_RAD = 0.1
AGN_FEDD_MIN = 0.02
AGN_LBOL_MIN = 1e43
# cap per (target, AGN class), nearest matches kept
MAX_PER_GROUP = 40
# 0 = never the L_bol-only fallback (the cis100_rt_agn selection)
AGN_MIN_PER_TARGET = 0
DLOGM_DEFAULT = "None"
DAGE_GYR_DEFAULT = "None"
# no age widening
MIN_ANALOGUES = 0
DAGE_WIDEN_STEP = 0.5
DAGE_MAX = "None"
# the selection windows, Chabrier (logm = CIGALE bayes log M* of the imf=1 re-run; age = mass-weighted, MC)
OVERRIDES = { "719" = { dlogm = 0.3, dage_gyr = 0.85 }, "2962" = { dlogm = 0.4, dage_gyr = 1.0 } }
CEERS_TARGETS = { "719" = { z = 1.463, snap = 91, z_snap = 1.4584, logm = 10.29, age_gyr = 2.65 }, "2962" = { z = 1.266, snap = 96, z_snap = 1.278, logm = 10.68, age_gyr = 3.3 } }
# re-extracted where a cutout is missing or lacks PartType5 (BH_SED=True needs PartType5)
EXTRACT_PTYPES = ["PartType0", "PartType4", "PartType5"]

[rt_campaign_m25_arms]
SIM_NAME = "cis25"
# "None" -> from the simulation's file_format ('m25n512')
PARTICLE_PREFIX = "None"
# Stage-0 region radius (m25_particles Part 4)
R_CUTOUT_KPC = 100.0

[rt_campaign_galaxies]
# the set: its keys are output/<SIM_NAME>/tables/rt_keys_<SET>.csv (product rt_keys), its runs go to
# output/<SIM_NAME>/sed_<SET>/ ("ba_gallery" = projects/visuals/gallery.ipynb Part 2, "multiscale" =
# projects/visuals/multiscale_figure.ipynb section 4)
SET = "ba_gallery"
SIM_NAME = "cis25"
# "None" -> from the simulation's file_format ('m25n512')
PARTICLE_PREFIX = "None"
# trees under output/<SIM_NAME>/ whose COMPLETE SEDs of the same arm stand in (same masters, same 100 kpc region):
# the m25 campaign's 532 galaxies
REUSE_TREES = ["sed_quenched_regions"]
# the m25 campaign's convention, so a reused SED and a new one are the same measurement: the 100 pkpc region
R_CUTOUT_KPC = 100.0
EXTRACT_PTYPES = ["PartType0", "PartType4", "PartType5"]
'''

MD0 = r'''# RT campaigns — preflight, sample, plan, cutouts, stage, census

Prepares a powderday campaign: which galaxies run through which **arm** (a parameter master in
`simbanator/rt/masters` + its run tree), what is already done or reusable, the particle cutouts, the staged jobs.
Jobs are written, **never submitted from here** (Part 5 prints the `sbatch` lines). Library: `rt.campaign` (view R1)
and `selection.analogues`. Knobs: `params.toml` `[rt_campaign]` (`CAMPAIGN`) + `[rt_campaign_<CAMPAIGN>]`.

| `CAMPAIGN` | box | sample | arms (tree) | was |
|---|---|---|---|---|
| `almac11` | m100 | 18 ALMA-C11 + CEERS 719/2962 analogues (union) | `dust_on`, `dust_off`, `nenkova_i90/60/30` (AGN hosts) under `sed_almac11/` | `analogues_specphot_almac11_rt` |
| `m25_arms` | m25 | `powderday_selection` (266 Q + 266 SF) | existing `dusty_simdust`, `nodust_1e-12`, `dusty_simdust_agn` (census only) + `nenkova_i90/60/30` (BH hosts) under `sed_quenched_regions/` | `powderday_flux_quenched_m25_rt` |
| `ceers_agn` | m100 | CEERS 719/2962 analogues, Chabrier window | `dusty_simdust_chab_agn` (Hopkins) + `dusty_simdust_chab_topup` (AGN-off, reusing `dusty_simdust`) under `sed_analogues/` | `analogues_specphot_cis100_rt_agn` |
| `galaxies` | any | a free-standing set: `rt_keys_<SET>.csv` (product `rt_keys`, written by a visuals notebook) | `dusty_simdust` + `nodust_1e-12` under `sed_<SET>/`, reusing the complete SEDs of `REUSE_TREES` (the m25 campaign) | starburst_vs_aging Part 8s (`P8S_STAGE`), multiscale_figure section 4 |

**Run order**: Parts 0-3 are cheap (read-only outside the selection tables, which `WRITE_SELECTION` guards) — read
the plan and its cost, then Part 4 (heavy: one ~265 GB snapshot read per new m100 snapshot), Part 5 (stage + verify +
the submit lines), Part 6 after the RT (re-run Parts 0-2 in a fresh kernel first). **Calibrate ONE galaxy first**:
submit one array index before an arm (edit its `master.snap*.job` plist to a single id).

**Locked decisions (carried over)**
- Torus (Nenkova) arms run a single sightline `THETA=[0]` (`i0p0`; the CLUMPY `i` only reshapes the injected
  spectrum, the 4-angle test agreed to < 0.5 %), only for AGN hosts (almac11) / galaxies with >= 1 BH particle in
  the cutout (m25). Compare them with sightline `findx=0` of the 4-sightline dust arms.
- almac11: `MAX_PER_GROUP` per (target, AGN class), union deduplicated on (snap, gid) (the `MEMBERS` HDU keeps the
  map). AGN gate `f_Edd >= 0.02 & L_bol >= 1e43`; a target with < 5 strict AGN uses the L_bol-only gate
  (`AGN_GATE`). Empty age windows widen by 0.5 Gyr up to ±3.5 Gyr (`dage_gyr_used`).
- almac11: `dust_off` is **never reused** from the old `nodust_chab_agn` tree (it had `BH_SED=True`: AGN light in the
  baseline). `dust_on` reuses the CEERS AGN-off SEDs through `agnoff_source_map_chab.fits`, `nenkova_i90` the
  4-sightline `dusty_simdust_chab_agn_nenkova` tree (the analysis uses its sightline mean).
- m25: the three existing trees are never restaged — an incomplete SED there means its own `submit_all_snaps.sh`
  needs (re)running (Part 5 prints it). Region cutouts (`zoom_box_len = 100` = the 100 pkpc cutout), so the
  1 -> 100 kpc aperture ladder is a real aperture set.
- ceers_agn: m100, not m25 (m25 has 0 AGN hosts for these targets: a volume limit); the Chabrier window (the
  Salpeter-era `rt_selection_{719,2962}.fits` are the provenance of `dusty_simdust` and stay untouched).

**Changes against the three notebooks** (rt.campaign docstring has the details)
- The plan checks the arm's own tree first, so a re-plan after a partial RT never restages a finished galaxy;
  reuse needs a COMPLETE SED (`sed_is_complete`) everywhere (cis100_rt_agn Part 3 took the file's existence).
- The source maps gain a `STATUS` column (done / reused / to_run / pending); the reuse maps list the rows that are
  not to run (reused / done / pending).
- The preflight runs each check where an arm needs it (CLUMPY for Nenkova, the Hopkins template round trip for
  Hopkins arms — now also for m25's existing `agn_hopkins` tree — PartType5 in the cutouts for BH arms).
- Extraction (cis100 campaigns) is always "missing or without PartType5" (cis100_rt_agn re-extracted everything).
- ceers_agn: the staged selection files are named `selection_chab_<arm>.h5` (were `selection_chab_agn.hdf5` /
  `selection_chab_off_topup.hdf5`); its tables gain IS_AGN_LBOL / AGN_GATE / TARGET_ID.
- galaxies (2026-12-01): replaces the staging cells of starburst_vs_aging Part 8s and multiscale_figure section 4.
  multiscale staged its `dust_off` arm with `parameters_master.py`, the DUST-ON master (its two "arms" were the same
  run; no output of it exists on the cluster: `output/cis25/sed/` was never written); here `dust_off` is the
  `parameters_master-nodust.py` arm and the preflight checks it. multiscale used `plist` cutouts; the set uses the m25
  campaign's 100 pkpc region (so a reused SED and a new one are the same measurement). Part 8s's trees and tags
  (`sed_ba_gallery/`, `dusty_simdust`, `nodust_1e-12`) are kept: its 9 finished SEDs count as done.
'''

P0 = r'''# ── Part 0 · configuration ───────────────────────────────────────────────────
import os
import re
from collections import defaultdict

import numpy as np
import h5py
import matplotlib.pyplot as plt
from astropy.table import Table
from astropy.cosmology import Planck13
import astropy.units as u

from simbanator.io import params, output_dir, repo_root, products
from simbanator.io.simba import Simulation
from simbanator.io.catalogs import has_catalog, nearest_snapshot
from simbanator.io.tables import read_table
from simbanator.selection import analogues as an
from simbanator.particles.cutouts import cutout_path
from simbanator.rt.campaign import arm, Campaign, BH_KEYS, ALLOWED_ARM_DIFFS
from simbanator.rt.outputs import count_bh_particles

globals().update(params.load("pipeline", "rt_campaign", common=False))
globals().update(params.load("pipeline", f"rt_campaign_{CAMPAIGN}", common=False))

sim = Simulation(SIM_NAME)
HOME = str(repo_root())
CUTS = str(output_dir(sim.name, "filtered_particles"))            # Stage-0 cutouts (shared)
PREFIX = PARTICLE_PREFIX or sim.file_format.split("_{")[0]
if CAMPAIGN == "almac11":
    OUTDIR = str(output_dir(sim.name, "almac11_specphot", create=True))   # selection tables, maps, figures
    SED_OUT = str(output_dir(sim.name, "sed_almac11"))                    # one tree per arm
    SED_ANALOGUES = str(output_dir(sim.name, "sed_analogues"))            # the CEERS trees (read only)
    REUSE_MAP = os.path.join(OUTDIR, "reuse_map.fits")
    SOURCE_MAP = str(products.path("rt_source_map_almac11", sim=sim.name))
elif CAMPAIGN == "ceers_agn":
    OUTDIR = str(output_dir(sim.name, "analogues_specphot", create=True))
    SED_OUT = str(output_dir(sim.name, "sed_analogues"))
    REUSE_MAP = None                                                      # -> agnoff_source_map_chab.fits (Part 3)
    SOURCE_MAP = os.path.join(OUTDIR, "ceers_agn_source_map.fits")
elif CAMPAIGN == "m25_arms":
    OUTDIR = str(output_dir(sim.name, "tables", create=True))
    SED_OUT = str(output_dir(sim.name, "sed_quenched_regions"))           # all six trees
    REUSE_MAP = os.path.join(OUTDIR, "m25_arms_reuse_map.fits")
    SOURCE_MAP = str(products.path("rt_source_map_m25_arms", sim=sim.name))
elif CAMPAIGN == "galaxies":
    OUTDIR = str(output_dir(sim.name, "tables", create=True))
    SED_OUT = str(output_dir(sim.name, f"sed_{SET}"))                     # this set's own trees
    REUSE_MAP = os.path.join(OUTDIR, f"rt_{SET}_reuse_map.fits")
    SOURCE_MAP = str(products.path("rt_source_map_galaxies", sim=sim.name, set=SET))
else:
    raise ValueError(f"CAMPAIGN = {CAMPAIGN!r}: almac11 | m25_arms | ceers_agn | galaxies")
os.makedirs(os.path.join(OUTDIR, "figures"), exist_ok=True)
print(f"campaign {CAMPAIGN}: {sim.name}, trees under {SED_OUT}, cutouts {CUTS} ({PREFIX})")
'''

MD1 = r'''## Part 1 · the sample

- **almac11 / ceers_agn**: the targets (ALMA-C11 CSV: `ID`, `z`, `log(Mstar/Msol)`, `Age(log/yr)`, anchor = the
  nearest-z snapshot **with a caesar catalogue**; the CEERS pair with their Chabrier values) -> `selection.analogues`:
  box windows in log M* and mass-weighted age, `sSFR < 0.2 / t_H(z_snap)`, resolution floors, the AGN class
  (`L_bol = 0.1 Mdot c^2`), the nearest `MAX_PER_GROUP` per class. Per-target tables + (almac11) `rt_union.fits`
  with HDUs `UNION` / `MEMBERS`. `WRITE_SELECTION = false` compares with the tables on disk instead (2026-12-01: the
  library reproduces the Aug-4 almac11 tables, the union and the chab tables on every column).
- **m25_arms**: the `powderday_selection` table (pipeline `m25_selection`) + a BH census of the region cutouts (the
  `bh` subset: only galaxies with >= 1 BH particle get the AGN arms; a galaxy without one would just reproduce
  `dust_on` at 2x the cost).
- **galaxies**: the keys of the set `SET` (`rt_keys`, written by the notebook that needs the SEDs), nothing selected
  here.
'''

P1 = r'''# ── Part 1 · the sample ──────────────────────────────────────────────────────
def _same_table(new, path):
    """Compare a freshly built table with the one on disk (its columns only) -> list of differing columns."""
    if not os.path.exists(path):
        return ["(no file on disk)"]
    old = read_table(path, hdu=1) if path.endswith("rt_union.fits") else read_table(path)
    if len(old) != len(new):
        return [f"rows {len(new)} vs {len(old)} on disk"]
    bad = []
    for c in old.colnames:
        if c not in new.colnames:
            bad.append(f"{c} (missing)")
            continue
        a, b = np.asarray(new[c]), np.asarray(old[c])
        same = (np.allclose(a, b, rtol=1e-12, equal_nan=True) if a.dtype.kind in "fc"
                else np.array_equal(a.astype(str), b.astype(str)) if a.dtype.kind in "SUO"
                else np.array_equal(a, b))
        if not same:
            bad.append(c)
    return bad


SUBSETS = {}
if CAMPAIGN in ("almac11", "ceers_agn"):
    TARGETS = {}
    if ALMAC11_CSV:
        def _has_catalog(snap):
            try:
                return has_catalog(sim.get_caesar_file(int(snap)))
            except Exception:
                return False
        _z_all = 1.0 / np.asarray(sim.scale_factors) - 1.0
        _usable = np.array([s for s in range(len(_z_all)) if _has_catalog(s)], int)
        for r in read_table(os.path.join(HOME, ALMAC11_CSV), format="csv"):
            tid = str(r["ID"]).strip()
            snap, z_snap = nearest_snapshot(float(r["z"]), _usable, _z_all[_usable])
            TARGETS[tid] = dict(z=float(r["z"]), snap=snap, z_snap=z_snap, logm=float(r["log(Mstar/Msol)"]),
                                age_gyr=10.0 ** float(r["Age(log/yr)"]) / 1e9, sample="almac11")
    for tid, T in CEERS_TARGETS.items():
        TARGETS[tid] = dict(T, sample="ceers")
    for tid, T in TARGETS.items():
        ov = OVERRIDES.get(tid, {})
        T["dlogm"] = ov.get("dlogm", DLOGM_DEFAULT)
        T["dage_gyr"] = ov.get("dage_gyr", DAGE_GYR_DEFAULT)
        T["tid_safe"] = re.sub(r"[^A-Za-z0-9_-]", "", tid)

    print(f"{len(TARGETS)} targets\n{'tid':8s} {'z':>7s} {'snap':>4s} {'z_snap':>7s} {'|dz|':>6s} "
          f"{'logM*':>6s} {'age':>5s} {'±dm':>5s} {'±da':>5s}")
    for tid, T in sorted(TARGETS.items(), key=lambda kv: kv[1]["z"]):
        print(f"{tid:8s} {T['z']:7.4f} {T['snap']:4d} {T['z_snap']:7.4f} {abs(T['z'] - T['z_snap']):6.4f} "
              f"{T['logm']:6.2f} {T['age_gyr']:5.2f} {T['dlogm']:5.2f} {T['dage_gyr']:5.2f}")
    _per_snap = defaultdict(int)
    for T in TARGETS.values():
        _per_snap[T["snap"]] += 1
    print("\nanchor snapshots (each NEW one costs a ~265 GB extraction read):")
    for s in sorted(_per_snap):
        new = not os.path.isdir(os.path.join(CUTS, f"snap_{s:03d}"))
        print(f"  snap {s:03d} (z={sim.get_z_from_snap(s):.4f}): {_per_snap[s]:2d} targets"
              + ("   <- NEW (extraction needed)" if new else ""))
    print()

    _cat = {}
    def caesar(snap):
        if snap not in _cat:
            _cat[snap] = an.caesar_arrays(sim, snap, eps_rad=EPS_RAD, fedd_min=AGN_FEDD_MIN, lbol_min=AGN_LBOL_MIN)
        return _cat[snap]

    SELECTED, EMPTY_TARGETS = {}, []
    for tid, T in TARGETS.items():
        tH = Planck13.age(T["z_snap"]).to(u.yr).value
        A, info = an.select_analogues(caesar(T["snap"]), T, t_hubble_yr=tH, tid=tid, passive_factor=PASSIVE_FACTOR,
                                      ngas_min=NGAS_MIN, nstar_min=NSTAR_MIN, max_per_group=MAX_PER_GROUP,
                                      agn_min=AGN_MIN_PER_TARGET, min_analogues=MIN_ANALOGUES,
                                      widen_step=DAGE_WIDEN_STEP, dage_max=DAGE_MAX)
        T["dage_gyr_used"], T["agn_gate"] = info["dage_used"], info["gate"]
        if A is None:
            print(f"  !! {tid}: NO analogues even at ±{info['dage_used']:.2f} Gyr — target SKIPPED\n")
            EMPTY_TARGETS.append(tid)
            continue
        SELECTED[tid] = A
        out = os.path.join(OUTDIR, SELECTION_NAME.format(tid=T["tid_safe"]))
        if WRITE_SELECTION:
            A.write(out, overwrite=True)
            print(f"  -> {out}")
        else:
            print(f"  vs {os.path.basename(out)} on disk: {_same_table(A, out) or 'identical'}")
    if EMPTY_TARGETS:
        print(f"targets with NO analogues (excluded from the union / RT): {EMPTY_TARGETS}")

    U, M = an.analogue_union(SELECTED)
    if CAMPAIGN == "almac11":
        _union = str(products.path("rt_analogue_union", sim=sim.name))
        if WRITE_SELECTION:
            an.write_union(U, M, _union)
        else:
            print(f"\nUNION vs rt_union.fits on disk: {_same_table(U, _union) or 'identical'}")
    KEYS = [(int(s), int(g)) for s, g in zip(U["SNAPSHOT"], U["GROUPID_SNAPSHOT"])]
    SUBSETS["agn"] = [k for k, a in zip(KEYS, np.asarray(U["AGN_ANY"], bool)) if a]
    print(f"\nunion: {len(U)} unique galaxies over snaps {sorted({k[0] for k in KEYS})} ({len(M)} member entries); "
          f"AGN hosts {len(SUBSETS['agn'])}")
    for s in sorted({k[0] for k in KEYS}):
        print(f"  snap {s:03d}: {sum(k[0] == s for k in KEYS):4d} unique | AGN {sum(k[0] == s for k in SUBSETS['agn']):3d}")

elif CAMPAIGN == "m25_arms":
    SEL = read_table(str(products.require("powderday_selection", sim=sim.name)))
    KEYS = [(int(s), int(g)) for s, g in zip(SEL["snap"], SEL["gal_id"])]
    print(f"sample: {len(SEL)} galaxies over snaps {sorted({k[0] for k in KEYS})}")
    for s in sorted({k[0] for k in KEYS}):
        m = np.asarray(SEL["snap"]) == s
        pops = dict(zip(*np.unique(np.asarray(SEL["pop"]).astype(str)[m], return_counts=True)))
        print(f"  snap {s:03d} (z={sim.get_z_from_snap(s):.3f}): {int(m.sum()):3d} gals  {pops}")
    NBH = {k: count_bh_particles(cutout_path(CUTS, PREFIX, *k)) for k in KEYS}
    _missing = [k for k, n in NBH.items() if n < 0]
    if _missing:
        raise RuntimeError(f"{len(_missing)} cutouts missing (e.g. {_missing[:3]}) — run m25_particles Part 4 first.")
    SUBSETS["bh"] = [k for k in KEYS if NBH[k] > 0]
elif CAMPAIGN == "galaxies":
    from simbanator.rt.campaign import read_keys
    _kf = str(products.require("rt_keys", sim=sim.name, set=SET))
    KEYS, KEYTAB = read_keys(_kf)
    print(f"set {SET!r}: {len(KEYS)} galaxies over snaps {sorted({k[0] for k in KEYS})}  ({_kf})")
    for s in sorted({k[0] for k in KEYS}):
        print(f"  snap {s:03d} (z={sim.get_z_from_snap(s):.3f}): {sum(k[0] == s for k in KEYS):3d} gals")
    print(f"BH census: {len(SUBSETS['bh'])}/{len(KEYS)} galaxies host >= 1 BH in the {R_CUTOUT_KPC:.0f} pkpc cutout "
          f"(max {max(NBH.values())}; the rest only get dust_on / dust_off)")
'''

P1B = r'''# ── Part 1b · selection planes (almac11: the windows and the staged analogues per snapshot) ──
if CAMPAIGN == "almac11":
    _agn_any = np.asarray(U["AGN_ANY"], bool)
    for s in sorted({k[0] for k in KEYS}):
        c = caesar(s)
        tH = Planck13.age(sim.get_z_from_snap(s)).to(u.yr).value
        qui = (c["ssfr"] < PASSIVE_FACTOR / tH) & (c["ngas"] >= NGAS_MIN) & (c["nstar"] >= NSTAR_MIN)
        fig, ax = plt.subplots(figsize=(7, 5.5))
        ax.plot(c["lm"][qui], c["age"][qui], ".", ms=2, color="0.7", label="quiescent + resolved")
        m_ = np.asarray(U["SNAPSHOT"]) == s
        ax.plot(np.asarray(U["LOG_MSTAR"])[m_ & ~_agn_any], np.asarray(U["AGE_STAR"])[m_ & ~_agn_any], "o", ms=4,
                color="tab:blue", mec="none", label="staged non-AGN")
        ax.plot(np.asarray(U["LOG_MSTAR"])[m_ & _agn_any], np.asarray(U["AGE_STAR"])[m_ & _agn_any], "o", ms=4,
                color="tab:orange", mec="none", label="staged AGN host")
        for tid, T in TARGETS.items():
            if T["snap"] != s:
                continue
            ax.add_patch(plt.Rectangle((T["logm"] - T["dlogm"], T["age_gyr"] - T["dage_gyr"]),
                                       2 * T["dlogm"], 2 * T["dage_gyr"], fill=False, ec="k", lw=0.8, alpha=0.6))
            ax.annotate(tid, (T["logm"], T["age_gyr"] + T["dage_gyr"]), fontsize=7, ha="center", va="bottom")
        ax.set(xlabel=r"$\log\,M_*\,[M_\odot]$", ylabel="mass-weighted age [Gyr]")
        print(f"snap {s:03d} (z={sim.get_z_from_snap(s):.4f}): windows + staged analogues")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(OUTDIR, "figures", f"selection_plane_snap{s:03d}.png"), dpi=180, bbox_inches="tight")
        plt.show()
'''

MD2 = r'''## Part 2 · the arms and the preflight

Read-only, never imports powderday (`rt.campaign.preflight`): (1) the powderday tree the jobs import
(`PD_FRONT_END` of the cluster setup script) with the gadget2pd BH field-name fix in place (malformed
`("bh','luminosity")` names crash every `BH_SED=True` job the moment a BH exists; fixed 2026-07-30, backups
`*.pre-bhfix-20260730.bak`); (2) each arm's master exists **in the imported simbanator** and carries its knobs
(`BH_var=False` for BH arms: `L_AGN = 0.1 Mdot c^2`, consistent with the f_Edd split); (3) the CLUMPY grid
(Nenkova) / the Hopkins template returns the `L_bol` it is given (catches an erg/s vs L_sun slip); (4) arm
homogeneity — masters may differ from `dust_on` only in BH / torus / sightline / dust-off knobs (ceers_agn: only the
BH knobs, the strict AGN-on vs AGN-off test); (5) catalogues + snapshots or cutouts for every anchor snapshot
(PartType5 in the cutouts when a BH arm exists). Nothing extracts or stages unless it passes.
'''

P2 = r'''# ── Part 2 · arms + preflight ────────────────────────────────────────────────
if CAMPAIGN == "almac11":
    _agnoff = {}
    _agnoff_f = str(products.path("rt_agnoff_map_ceers", sim=sim.name))
    if os.path.exists(_agnoff_f):
        for r in read_table(_agnoff_f):
            _agnoff[(int(r["SNAPSHOT"]), int(r["GROUPID_SNAPSHOT"]))] = str(r["AGNOFF_TAG"])

    def ceers_agn_off(key):
        """dust_on reuse: the CEERS AGN-off SED (dusty_simdust or the chab top-up), when the map lists the galaxy."""
        return (_agnoff[key], SED_ANALOGUES) if key in _agnoff else None

    ARMS = {
        "dust_on": arm("dust_on", reuse=[ceers_agn_off]),
        "dust_off": arm("dust_off"),            # never reused: nodust_chab_agn had BH_SED=True
        "nenkova_i90": arm("nenkova_i90", who="agn", reuse=[("dusty_simdust_chab_agn_nenkova", SED_ANALOGUES)]),
        "nenkova_i60": arm("nenkova_i60", who="agn"),
        "nenkova_i30": arm("nenkova_i30", who="agn"),
    }
    STAGE_KW = dict(subset="plist", radius=None, selection_prefix="rt_almac11")
    ALLOWED = ALLOWED_ARM_DIFFS
elif CAMPAIGN == "ceers_agn":
    ARMS = {
        "dust_on": arm("dust_on", tag="dusty_simdust_chab_topup", reuse=[("dusty_simdust", SED_OUT)]),
        "agn_hopkins": arm("agn_hopkins", tag="dusty_simdust_chab_agn"),
    }
    STAGE_KW = dict(subset="plist", radius=None, selection_prefix="selection_chab")
    ALLOWED = BH_KEYS                           # AGN-on vs AGN-off: nothing but the BH settings may differ
elif CAMPAIGN == "m25_arms":
    ARMS = {
        "dust_on": arm("dust_on", tag="dusty_simdust", stage=False),
        "dust_off": arm("dust_off", tag="nodust_1e-12", stage=False),
        "agn_hopkins": arm("agn_hopkins", tag="dusty_simdust_agn", stage=False, who="bh"),
        "nenkova_i90": arm("nenkova_i90", who="bh"),
        "nenkova_i60": arm("nenkova_i60", who="bh"),
        "nenkova_i30": arm("nenkova_i30", who="bh"),
    }
    STAGE_KW = dict(subset="region", radius=R_CUTOUT_KPC, selection_prefix="rt_m25")
    ALLOWED = ALLOWED_ARM_DIFFS
elif CAMPAIGN == "galaxies":
    _reuse = lambda tag: [(tag, str(output_dir(sim.name, t))) for t in REUSE_TREES]
    ARMS = {
        "dust_on": arm("dust_on", tag="dusty_simdust", reuse=_reuse("dusty_simdust")),
        "dust_off": arm("dust_off", tag="nodust_1e-12", reuse=_reuse("nodust_1e-12")),
    }
    STAGE_KW = dict(subset="region", radius=R_CUTOUT_KPC, selection_prefix=f"rt_{SET}")
    ALLOWED = ALLOWED_ARM_DIFFS

C = Campaign(sim, ARMS, KEYS, sed_out=SED_OUT, hydro_dir_base=CUTS, prefix=PREFIX, partition=PARTITION,
             subsets=SUBSETS, **STAGE_KW)
for a, spec in ARMS.items():
    print(f"{a:12s} -> {spec['tag']:34s} {spec['paramf']:34s} who={spec['who']:4s} "
          f"{'stage' if spec['stage'] else 'existing tree (census only)'}")
print()
PF = C.preflight(allowed=ALLOWED, reference="dust_on")     # raises on any FAIL
'''

MD3 = r'''## Part 3 · plan — done, reused, to run, pending

One row per (arm, galaxy), decided by `sed_is_complete` (a `.rtout.sed` on disk is not proof: hyperion writes the
`Peeled` SED groups last): **done** (own tree complete) > **reused** (a reuse source complete) > **to_run** (staged
in Part 5) or **pending** (an existing tree: resubmit its `submit_all_snaps.sh`). The cost is in dust_on-equivalent
galaxy runs (~9 cpu-h each at 1e6 photons; dust_off ~0.2, torus ~2, Hopkins ~8). Review it before Parts 4-5;
tighten `MAX_PER_GROUP` if too heavy.

Writes the reuse map (rows not to run) and, for ceers_agn, `agnoff_source_map_chab.fits` (where each analogue's
AGN-off SED lives: `dusty_simdust` when complete there, else the top-up tree), which almac11's `dust_on` reuse and
`analogues_specphot_cis100` read.
'''

P3 = r'''# ── Part 3 · plan (reconcile) ────────────────────────────────────────────────
PLAN = C.plan()
PLAN.report()
if REUSE_MAP:
    PLAN.write(REUSE_MAP, status=("reused", "done", "pending"))
    print(f"\nreuse map -> {REUSE_MAP}")
if CAMPAIGN == "ceers_agn":
    _map = Table(rows=sorted((r["SNAPSHOT"], r["GROUPID_SNAPSHOT"], r["TREE_TAG"])
                             for r in PLAN.rows if r["ARM"] == "dust_on"),
                 names=("SNAPSHOT", "GROUPID_SNAPSHOT", "AGNOFF_TAG"))
    _mapf = str(products.path("rt_agnoff_map_ceers", sim=sim.name))
    if WRITE_SELECTION:
        _map.write(_mapf, overwrite=True)
        print(f"\nAGN-off provenance map -> {_mapf}")
    else:
        print(f"\nAGN-off map vs {os.path.basename(_mapf)} on disk: {_same_table(_map, _mapf) or 'identical'}")
'''

MD4 = r'''## Part 4 · particle cutouts (**heavy** for m100: one ~265 GB snapshot read per snapshot with work)

m100 campaigns: one `extract_particles` call per snapshot, only for galaxies whose cutout is missing or lacks
`PartType5` (the BH arms build one point source per BH from `PartType5/BH_Mass`, `BH_Mdot`, `Coordinates`;
re-extraction is harmless for the dust arms — gas and stars are regenerated identically from the same caesar member
lists). Then Part 4b: every cutout's BH count equals caesar's `nbh` and (almac11) every AGN host carries a BH.

m25: the region cutouts come from `m25_particles` Part 4 (PartType5 since the 2026-07-28 re-extraction) and hold
every BH within 100 pkpc, so their count is not caesar's `nbh`; Part 1's BH census is the check.

galaxies: the 100 pkpc region cutout (`R_CUTOUT_KPC`, `EXTRACT_PTYPES`) of every galaxy of the set **without one**
(existing files are never overwritten: the folder is shared with the m25 campaign), one snapshot read per snapshot
with work. No BH arm, so no Part 4b.
'''

P4 = r'''# ── Part 4 · extraction (m100) ───────────────────────────────────────────────
PF.require()
if CAMPAIGN == "m25_arms":
    print("m25: nothing to extract here (m25_particles Part 4)")
elif CAMPAIGN == "galaxies":
    from simbanator.particles.cutouts import extract_particles
    need = defaultdict(list)
    for snap, gid in C.keys:
        if not os.path.exists(cutout_path(CUTS, PREFIX, snap, gid)):
            need[snap].append(gid)
    if not need:
        print("every galaxy of the set has its region cutout — nothing to extract")
    for snap in sorted(need):
        ids_here = np.unique(need[snap])
        print(f"snap {snap:03d}: region cutouts ({R_CUTOUT_KPC:g} pkpc) of {len(ids_here)} galaxies {ids_here.tolist()}")
        cs = sim.load_catalog(snap=snap)
        extract_particles(cs, sim.get_snapshot_file(snap), snap, galaxy_ids=ids_here, radius=R_CUTOUT_KPC,
                          ptypes=tuple(EXTRACT_PTYPES), sim_name=sim.name, prefix=PREFIX, overwrite=False, verbose=1)
        del cs
    print("\nextraction complete ->", CUTS)
else:
    from simbanator.particles.cutouts import extract_particles
    need = defaultdict(list)
    for snap, gid in C.keys:
        p = cutout_path(CUTS, PREFIX, snap, gid)
        ok = False
        if os.path.exists(p):
            try:
                with h5py.File(p, "r") as f:
                    ok = "PartType5" in f
            except OSError:
                ok = False
        if not ok:
            need[snap].append(gid)
    if not need:
        print("all cutouts present with PartType5 — nothing to extract")
    for snap in sorted(need):
        ids_here = np.unique(need[snap])
        simfile = sim.get_snapshot_file(snap)
        print(f"snap {snap:03d}: extracting {len(ids_here)} galaxies from {os.path.basename(simfile)}")
        cs = sim.load_catalog(snap=snap)
        extract_particles(cs, simfile, snap, galaxy_ids=ids_here, ptypes=tuple(EXTRACT_PTYPES),
                          sim_name=sim.name, prefix=PREFIX, overwrite=True, verbose=1)
        del cs
    print("\nextraction complete ->", CUTS)
'''

P4B = r'''# ── Part 4b · verify PartType5 against caesar nbh (cheap; do not skip) ───────
if CAMPAIGN == "m25_arms":
    print("m25: region cutouts (every BH within 100 pkpc) — Part 1's BH census is the check")
elif CAMPAIGN == "galaxies":
    print("galaxies: no BH arm — nothing to verify")
else:
    BH_CHECK = C.verify_cutouts(need_bh="agn" if CAMPAIGN == "almac11" else None)
'''

MD5 = r'''## Part 5 · stage, verify, submit lines

`MakeSED.selection_gals` + `create_master` per arm with galaxies to run (own `selection_file` per arm, so the
`target_selection/*.h5` files never collide). `create_master` copies the arm's master into every `snap_*` directory
as `parameters_master.py`, so the **staged copy** is checked: its knobs against the arm's, `ids.txt` against the
plan (ids compared, not only counted). Staging the AGN tree against the AGN-off master is the most expensive mistake
available here. The `sbatch` lines come cheap arms first; existing trees with pending SEDs get their resubmit line.
'''

P5 = r'''# ── Part 5 · stage + verify + submit lines ───────────────────────────────────
STAGED = C.stage(PLAN)
STAGE_OK, _ = C.verify(PLAN)
print("\n── submit with (calibrate ONE galaxy first!) ──" if STAGE_OK else "\n!! do not submit")
if STAGE_OK:
    print("\n".join(C.submit_commands(PLAN)))
'''

MD6 = r'''## Part 6 · after the RT — census and the source map

Re-run Parts 0-2 in a fresh kernel (cheap with `WRITE_SELECTION = false`), then this cell as the RT progresses:
the same plan, re-taken, written as the per-(arm, galaxy) source map the analysis notebooks read (only `COMPLETE`
rows): almac11 -> `almac11_source_map.fits` (`analogues_specphot_almac11`), galaxies -> `rt_<SET>_source_map.fits`
(where each SED of the set lives: its own tree or the reused one), m25 -> `m25_arms_source_map.fits`
(to pull the Nenkova arms through the m25 flux / CIGALE chain add them to `RUNS` there — single sightline `i0p0`).

**Checks before trusting an AGN arm** (cis100_rt_agn Part 6): `BH_SED=True` alone proves nothing (the first cis25
run carried it and emitted no AGN at all). In each galaxy directory: `bh_sed*.npz` exists (written whenever
nholes > 0); the `.LOG` never says `BH source creation failed`; `Number AGNs in the cutout` > 0; the rtout holds a
`point` source beside the stellar `point_collection`. Calibration galaxy: `dust_off >= dust_on` at every wavelength,
the Nenkova arms >= `dust_on` in the MIR, the UV suppressed at i = 90 relative to i = 30. In the AGN-on minus
AGN-off difference only AGN hosts should move; a non-zero difference for non-AGN hosts means low-f_Edd BHs still
radiate (an L_bol-only cut would reclassify them).

**Convergence**: every RT output carries `converged = 'no'`, stopped at the 7-iteration cap: the metric is flat at
1.07-1.24 against 1.01 with zero improvement from iteration 2 on — a Monte-Carlo noise floor in the sparsest
outskirt cells (the criterion is the worst 1 % of cells: negligible dust mass and SED). Do not raise the cap; the
lever, if ever needed, is `n_photons_initial` (1e7).

**Known caveat** (CEERS): neither box reaches the targets' mass-weighted ages (002962: oldest quiescent galaxy in
the mass window 3.21 Gyr vs 3.30; 000719: 4 of 330 reach 2.65 Gyr). SIMBA does not make quiescent galaxies that old
at that mass and epoch — report it, do not tune the window.
'''

P6 = r'''# ── Part 6 · census -> the source map ────────────────────────────────────────
CENSUS = C.plan()
CENSUS.report()
CENSUS.write(SOURCE_MAP)
print(f"\nsource map -> {SOURCE_MAP}  (the analysis reads only COMPLETE rows)")
'''


def main():
    nb = nbformat.v4.new_notebook()
    nb.metadata = {"kernelspec": {"display_name": "pd39", "language": "python", "name": "pd39"},
                   "language_info": {"name": "python"}}
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    nb.cells = [md(MD0), code(P0), md(MD1), code(P1), code(P1B), md(MD2), code(P2), md(MD3), code(P3),
                md(MD4), code(P4), code(P4B), md(MD5), code(P5), md(MD6), code(P6)]
    for c in nb.cells:
        c.source = c.source.strip("\n")
    nbformat.validate(nb)
    out = OUT / "rt_campaign.ipynb"
    nbformat.write(nb, str(out))
    upsert_block(OUT / "params.toml", "rt_campaign", PARAMS)
    print(f"{out}: {len(nb.cells)} cells; params block 'rt_campaign' -> {OUT / 'params.toml'}")


if __name__ == "__main__":
    main()
