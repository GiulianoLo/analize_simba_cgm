"""Step 7, visuals (projects/visuals): the pictures of the galaxies, no science question of their own (2026-12-01).

    python tools/restructure/build_visuals.py     # writes projects/visuals/*.ipynb + params.toml + README.md

Process-map decisions (docs/process_map.md, section visuals):
- view V4 (the gallery; canonical starburst_vs_aging Part 8, dusty_qgs_kappa_selection Part 8 and
  agn_states_dusty_vs_pure Part 24 merged): GENERIC, the user picks the galaxies (user note on view:V4) ->
  gallery.ipynb Part 1 on histories.gallery + plotting.gallery.view_gallery. starburst_vs_aging Part 8s (the SEDs of
  the gallery; the map put it under Q6, which did not take it: it reads the gallery's own epochs) -> gallery.ipynb
  Part 2, its staging (P8S_STAGE: MakeSED in the notebook) replaced by the rt_keys set "ba_gallery" that
  projects/pipeline/rt_campaign.ipynb CAMPAIGN = "galaxies" stages;
- agn_feedback_view: every section deleted (user, 2026-11-28) except section 4 (the mass-weighted projection: in the
  library since step 3, plotting.rendering.project_mass_weighted / ReducedRender.weighted_map) and section 9, "fix":
  "would be nice to be able to efficiently make a time-gif of a galaxy" -> galaxy_movie.ipynb on the new
  histories.chain_frames + plotting.movie (reduced cutouts, one orientation, one scale per field, the vr map of
  section 4);
- multiscale_figure: kept (sections 1, 2, 5-9 as they are); section 4 (Powderday masters) merged into the RT
  campaign (a11rt:P5 = rt_campaign): it writes the rt_keys set "multiscale" instead, which fixes the dust_off arm
  that section 4 staged with the DUST-ON master; section 3 (the Stage-0 cutouts) existed only for section 4 and
  goes with it (rt_campaign Part 4 extracts the region cutouts of the set). Its figures go to
  output/box_resolution/visuals/multiscale_figure/ instead of output/figures/.
"""
import json
import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "projects" / "visuals"
SBA = json.load(open(ROOT / "starburst_vs_aging.ipynb"))
MSF = json.load(open(ROOT / "multiscale_figure.ipynb"))

from simbanator.plotting.gallery import GALLERY_DEFAULTS  # noqa: E402
from simbanator.plotting.movie import MOVIE_DEFAULTS  # noqa: E402


def src(nb, i):
    return "".join(nb["cells"][i]["source"])


def rep(s, old, new, count=1):
    assert s.count(old) == count, f"{s.count(old)} matches (want {count}) for {old[:80]!r}"
    return s.replace(old, new)


def cut(s, start, end, new=""):
    """Replace from the line starting with ``start`` up to (not including) the line starting with ``end``."""
    L = s.split("\n")
    a = [k for k, l in enumerate(L) if l.strip().startswith(start)]
    b = [k for k, l in enumerate(L) if l.strip().startswith(end)]
    assert len(a) == 1 and len(b) == 1 and b[0] > a[0], f"cut {start[:40]!r} {len(a)} / {end[:40]!r} {len(b)}"
    return "\n".join(L[:a[0]] + ([new.rstrip("\n")] if new else []) + L[b[0]:])


# ── a tiny TOML writer for the view sections (every knob of the library defaults, editable) ──
def tv(v):
    if v is None:
        return '"None"'
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(tv(x) for x in v) + "]"
    if isinstance(v, dict):
        if not v:
            return "{}"
        return "{ " + ", ".join(f"{k if re.match(r'^[A-Za-z0-9_-]+$', k) else json.dumps(k)} = {tv(x)}"
                                for k, x in v.items()) + " }"
    raise TypeError(v)


def table(d, skip=()):
    return "\n".join(f"{k} = {tv(v)}" for k, v in d.items() if k not in skip)


# ════════════════════════════════════════ params.toml ════════════════════════════════════════
PARAMS = f'''# Knobs of the visuals notebooks (G8). [common] is read by gallery and galaxy_movie (the sample + the branch pass,
# projects/visuals/_vis.py); every notebook reads its own section on top. TOML has no null: "None" = None.
# Values carried over from the source notebooks on 2026-12-01; tune them here, never in the cells.

[common]
# the box drawn: the reduced particle cutouts exist for m25 only
BOX = "cis25"
PREFIX = "m25n512"
BOX_LABEL = {{ cis100 = "m100n1024", cis50 = "m50n512", cis25 = "m25n512" }}
# THE SAMPLE = the Q4 sample (projects/q4_dgr_split/params.toml [common], the same values): a galaxy here is the
# galaxy the peel labelled. Keep them equal to Q4's, or the peel groups go missing.
MASS_FLOOR = 10.0
PASSIVE_FACTOR = 0.2
NGAS_MIN = 50
NSTAR_MIN = 500
DUST_TO_H2_MIN = 1e-15
MASS_MIN = 10.25
Z_MAX = "None"
AGE_MIN = 1.5
AGE_MAX = "None"
DUSTY_CUT = -4.0
FLOOR = -6.5
SSFR_FLOOR = 1e-19
HE = 1.36
JET_LOGMBH = 7.5
JET_FEDD = 0.2
W_FULL = 0.999
XRAY_FGAS_MAX = 0.2
P1_TOL = 0.4
P1_BURST = 1.0
P1_PKW = 3.0
P1_NMIN = 3
P1_DROP_BROKEN = true
# the groups a gallery row / a movie can belong to: the Q4 peel's two (peel_labels), their colours and names.
# A hand-picked group (PICK) may have any name; one without a colour is drawn grey.
GROUPS = ["dusty QGs", "dust-poor QGs"]
GROUP_COLORS = {{ "dusty QGs" = "#d7191c", "dust-poor QGs" = "#2c7bb6" }}
GROUP_LABELS = {{ "dusty QGs" = "dusty QG", "dust-poor QGs" = "dust-poor QG" }}
PAPER_DPI = 300

[gallery]
# THE COLUMNS, in time order: the SF peak, the critical points, TODAY (z0 = the z = 0 descendant of the anchor).
# Any subset in any order.
STAGES = ["sfr_peak", "jet_on", "sft", "qt", "anchor", "z0"]
# what "sfr_peak" is: "sfr_max" (the SFR maximum over the chain) | "ssfr_pre" (Part 1's t_pk) | "ssfr_max"
SFPEAK = "sfr_max"
# the snapshot of "z0" (m25n512: 151 = z 0)
Z0SNAP = 151
# WHO GETS DRAWN. "pairs": every GROUPS[0] x GROUPS[1] pair inside the windows ranked by its distance in
# (log M*, age, z) at the observation (MATCH_TOL), the NPER tightest drawn, no galaxy twice (Part 8's default).
# "hand": the galaxies of PICK, in its order and under its names: {{ "<row name>" = [[anchor_snap, gal_id], ...] }}
# (any names, any number: the gallery is generic). A non-empty PICK wins over ORDER.
ORDER = "pairs"
PICK = {{}}
NPER = 2
SKIP = 0
# print this many of the ranked pairs (so a galaxy can be named in PICK)
LIST = 12
# the windows, at the anchor: (lo, hi), "None" = no bound
ZRANGE = [0.2, 0.9]
MRANGE = [10.0, 13.0]
AGERANGE = [1.5, 10.0]
SSFRANGE = [-19.0, -9.0]
# the anchor must hold at least this many gas particles (the dust carriers: SIMBA's dust rides on the gas)
NGASMIN = 50
# the pair distance: |d log M*| / 0.25 + |d age| / 0.75 Gyr + |dz| / 0.15 ("None" = the axis is not used)
MATCH_TOL = [0.25, 0.75, 0.15]
# the formation redshift on the row label: "first" (the chain's first snapshot) | "age" | "half"
ZFORM = "first"

[gallery_view]
# the P8_* knobs of starburst_vs_aging Part 8 (lower-case, no prefix), = plotting.gallery.GALLERY_DEFAULTS;
# their meaning is in the Part 8 markdown of gallery.ipynb. ismedge_ls stays the library's (0, (5, 3)).
{table(GALLERY_DEFAULTS, skip=("ismedge_ls",))}

[gallery_seds]
# Part 2 (starburst_vs_aging Part 8s): the aperture drawn and summarised (ap1kpc / ap3kpc / ap10kpc / ap32kpc /
# ap100kpc; 32 kpc ~ the 35 kpc frame) and the sightline ("median" + the four as a band, or i0p0 / i45p90 / ...)
P8S_AP = "ap32kpc"
P8S_INCL = "median"
P8S_FMT = ["fits", "csv"]
# [um, rest frame] the x range drawn; decades drawn below the brightest curve
P8S_WLIM = [0.09, 900.0]
P8S_YDEX = 5.0
P8S_PANEL_W = 5.6
P8S_PANEL_H = 3.0
P8S_ROWLAB = true
P8S_SINGLE_LEGEND = false
P8S_SINGLES = true
# THE RT SET of the gallery: its runs are output/<BOX>/sed_<P8S_SET>/ (the trees Part 8s staged: 9 SEDs done on
# 2026-12-01), the complete SEDs of P8S_REUSE_TREES (the m25 campaign) stand in
P8S_SET = "ba_gallery"
P8S_REUSE_TREES = ["sed_quenched_regions"]
# True: write every gallery epoch to the rt_keys set P8S_SET (output/<BOX>/tables/rt_keys_<set>.csv), then run
# projects/pipeline/rt_campaign.ipynb with CAMPAIGN = "galaxies", SET = P8S_SET (it stages only what is missing)
P8S_WRITE_KEYS = false

[galaxy_movie]
# WHICH GALAXIES: "gallery" = the rows gallery.ipynb drew (gallery_rows_<box>.csv), or a list of
# [anchor_snap, gal_id] (each becomes its own movie)
GALAXIES = "gallery"
# every n-th snapshot of the chain (the first, the last and every critical point always kept)
EVERY = 1
# [t_lo, t_hi] cosmic time [Gyr], "None" = the whole chain
T_RANGE = "None"
# True: write the reduced-particle plan of the frames that have no cutout (one array task per snapshot)
WRITE_PLAN = false
# the SLURM array throttle printed with the plan (the phi nodes OOM-kill each other otherwise)
ARRAY_THROTTLE = 8

[galaxy_movie_view]
# plotting.movie.MOVIE_DEFAULTS (its docstring has every knob): frame_at = "anchor" | "first" | an event (jet_on,
# sft, qt) | a snapshot | "None" (each frame its own spin); fields = "rgb", "vr" and any gallery map (dust, H2, temp ...)
{table(MOVIE_DEFAULTS)}

[multiscale_figure]
# z ~ 0.4 for m25n512
SNAP = 129
# the selection: quenched (sSFR [yr^-1]), massive (M* [Msun]), dust-rich (M_dust / M*)
SFR_MAX = 1e-10
MSTAR_MIN = 5e10
DUST_FRAC_MIN = 1e-4
# the dust-poor contrast rows: same cuts, M_dust / M* below this; the N_DUST_POOR most massive
DUST_FRAC_POOR_MAX = 1e-5
N_DUST_POOR = 3
# the scale half-extents [physical kpc] (the full box is derived from the snapshot header)
EXT_GALAXY = 30
EXT_CGM = 100
PIX_BOX = 800
PIX_CGM = 600
PIX_GALAXY = 500
# every n-th particle of the full-box panel
BOX_STRIDE = 8
# THE RT SET of the figure (section 3): output/cis25/sed_<SED_SET>/, the m25 campaign's complete SEDs stand in
SED_SET = "multiscale"
SED_REUSE_TREES = ["sed_quenched_regions"]
# True: write the selected galaxies to the rt_keys set SED_SET; then rt_campaign CAMPAIGN = "galaxies", SET = SED_SET
WRITE_KEYS = false
'''

# ════════════════════════════════════════ gallery.ipynb ════════════════════════════════════════
G_INTRO = r"""# The gallery: chosen galaxies at chosen epochs, and their SEDs

**What it is.** View V4 of the restructure: any set of galaxies, each drawn as one row of panels at the columns
`STAGES` — the peak of its star formation, the critical points (jet start, SFT, QT), the observation (its anchor) and
today (its $z = 0$ descendant) — from the **reduced particle cutouts**, the very particles the K-S and profile
products are measured from. One grid per figure: the stars + gas + dust composite, then one physical map per field
(`maps`), on one colour scale per figure. The gallery is **generic** (user decision 2026-11-28): the rows are the
tightest dusty / dust-poor pairs of the Q4 peel by default (`ORDER = "pairs"`), or any galaxies named in `PICK`
under any names.

1. **Part 1 — the gallery** (starburst_vs_aging Part 8; dusty_qgs_kappa_selection Part 8 and agn_states Part 24
   were older copies of it): who is drawn, where each column lands on the galaxy's own chain, the plan for the missing
   cutouts, the grids (+ every panel alone, for slides).
2. **Part 2 — the SEDs of the gallery** (starburst_vs_aging Part 8s): powderday with and without dust at every epoch
   drawn, read from the gallery's RT set and the m25 campaign.

**Inputs**: `ism_prediction_catalogue`, `anchor_histories` + `critical_points` (V1's branch pass, `_vis.py`),
`peel_labels` (the groups; without it, `PICK`), the cis25 `reduced_particles`; Part 2 the SEDs (hyperion).
**Outputs**: `output/box_resolution/visuals/gallery/`. **Knobs**: `params.toml` `[common]`, `[gallery]`,
`[gallery_view]` (every Part 8 knob), `[gallery_seds]`.

**What changed against the sources** (2026-12-01):
- the epochs are read on the star-ID chain of `anchor_histories` (`cat_idx`), not on the caesar-progen
  `kappa_m25_branch_ids` map; the events are V1's (G3 critical points, D1); z = 0 walks the default links
  (`histories.z0_descendants`); the rows are V1's sample with the peel groups of `peel_labels` (Part 8 re-ran the
  peel in the notebook);
- the pickers "median" / "random" / "res" + `P8_MATCH` (seeded partners) are gone: `ORDER = "pairs"` (Part 8's
  default) or the galaxies by hand;
- Part 2 no longer stages the RT itself (`P8S_STAGE`, MakeSED in the cell): `P8S_WRITE_KEYS` writes the epochs to the
  `rt_keys` set `ba_gallery` and `projects/pipeline/rt_campaign.ipynb` (`CAMPAIGN = "galaxies"`) plans, extracts and
  stages what is missing — the same trees (`sed_ba_gallery/`, `dusty_simdust`, `nodust_1e-12`), so the SEDs already
  run count as done;
- the files are named `gallery_*` (were `ba_gallery_*`).
"""

G_SETUP = r"""# ── setup: the knobs, V1's branch pass of BOX with the peel groups (_vis.py) ──
from simbanator.io import params
globals().update(params.load("visuals", "gallery"))
VIEW = {k: (tuple(v) if isinstance(v, list) else v) for k, v in params.load("visuals", "gallery_view", common=False,
                                                                              show=False).items()}
import os
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from simbanator.io import output_dir, products
from simbanator.io.simba import Simulation
from simbanator.histories import gallery as G
from simbanator.plotting import save_figure
from simbanator.plotting.gallery import GALLERY_DEFAULTS, STAGE_TITLE, ROW_NUMBERS, view_gallery
from simbanator.rt.campaign import write_keys, read_keys
from _vis import branch_rows, group_style

OUT = str(output_dir("box_resolution", "visuals", "gallery"))
os.makedirs(OUT, exist_ok=True)
REDUCED = str(output_dir(BOX, "reduced_particles"))


def paper_save(fig, stem):
    save_figure(fig, stem, OUT, dpi=PAPER_DPI)


F, R, CAT = branch_rows(BOX, params.load("visuals", "common", show=False))
print(f"reduced cutouts: {REDUCED}" + ("" if os.path.isdir(REDUCED) else "  <- MISSING here (cluster)"))
"""

G_P1_MD = r"""## Part 1 — the gallery: one row per galaxy, one column per epoch

**Where each column is.** Every event time goes to the nearest snapshot of the galaxy's **own chain** (the star-ID
chain of `anchor_histories`, whose `cat_idx` names the cutout); in the galaxy's own time order a point that lands on
the previous one's snapshot is pushed to the next, so no row shows the same picture twice (Part 8's rule; the cell
counts the moves). *SF peak* is the peak of the chain's star-formation history (`SFPEAK`); *today* is the lowest-index
$z = 0$ galaxy whose main branch passes through the anchor galaxy (`histories.z0_descendants`): a galaxy that merged
into a bigger one as the minor partner has no column there.

**Who is drawn.** The pool = the galaxies of the sample (one anchor per galaxy, `uniq`) with a cutout at every column
except the soft ones (`gallery_view.soft`, default `z0`: a missing z = 0 cutout gives an empty panel that names it),
inside the windows `ZRANGE` / `MRANGE` / `AGERANGE` / `SSFRANGE` and with `NGASMIN` gas particles. `ORDER = "pairs"`:
every (dusty, dust-poor) pair of the pool ranked by its distance in $(\log M_\star$, age, $z)$ at the observation, the
`NPER` tightest drawn after `SKIP`, no galaxy twice and no two drawn galaxies sharing a (snapshot, index) — the same
object under two anchors. `PICK` names the rows by hand, under any names: the gallery is generic.

**The missing cutouts** of the soft columns (the $z = 0$ descendants are in no plan run so far) go to
`gallery_z0_plan_<box>.hdf5` for the **whole pool**, so `SKIP` / `PICK` never need a second run: the cell prints the
`sbatch` line.

**The figures** (every knob in `[gallery_view]`, Part 8's): the composite (stars + gas + dust, Screen-blended; the gas
and dust white points shared by the grid, the stars per panel), one map per `maps` field on a shared log scale with the
gas velocity field as streamlines over `stream_on`; every panel carries its $z$ and $\delta_{\rm DGR}$, the galaxy's
own projected half-mass radius as an amber circle (`r50mark`), and the ISM/CGM edge (the member-gas contour,
`ismedge`). `singles`: every panel also alone + `gallery_singles_<box>.csv`. The drawn rows go to
`gallery_rows_<box>.csv` (product `gallery_rows`: what `galaxy_movie` reads with `GALAXIES = "gallery"`).

**This part needs the reduced cutouts and py-sphviewer** (the cluster): it says what is missing and stops otherwise.
"""

G_P1 = r"""# ── Part 1 — the gallery: the epochs, who is drawn, the plan for the missing cutouts, the grids ──
STY = group_style(list(dict.fromkeys(list(GROUPS) + list(PICK))), GROUP_COLORS, GROUP_LABELS)
SOFT = tuple(VIEW.get("soft", GALLERY_DEFAULTS["soft"]))
DESC = {}
if "z0" in STAGES:
    try:
        DESC = G.z0_descendants(Simulation(BOX), list(zip(F["snap"].astype(int), F["gal_id"].astype(int))), Z0SNAP)
        print(f"z = 0: {sum(v is not None for v in DESC.values())} of {len(DESC)} anchors have a descendant at snapshot "
              f"{Z0SNAP}; the rest merged into a bigger galaxy as the minor partner (no branch of their own)")
    except Exception as _e:
        print(f"z = 0: the descendants are not resolved here ({type(_e).__name__}: {_e}) - the z0 column stays empty")
E = G.gallery_epochs(F, R, stages=STAGES, sfpeak=SFPEAK, descendants=DESC, z0snap=Z0SNAP)
_nmv = E.groupby(["snap", "gal_id"])["moved"].any()
print(f"the epochs: {len(E)} (galaxy, column) points over {E[['snap', 'gal_id']].drop_duplicates().shape[0]} anchors; "
      f"{int(_nmv.sum())} galaxies had a point inside another's snapshot and were stepped forward")


def _cut(sn, gx):
    return gx >= 0 and os.path.exists(G.cutout_path(REDUCED, sn, gx, PREFIX))


def _drawable(key):
    d = E[(E["snap"] == key[0]) & (E["gal_id"] == key[1])].set_index("stage")
    return all(st in d.index and _cut(int(d.loc[st, "esnap"]), int(d.loc[st, "gx"])) for st in STAGES if st not in SOFT)


POOL = F[F["uniq"].to_numpy(bool)].copy()
POOL["drawable"] = [_drawable((int(s), int(g))) for s, g in zip(POOL["snap"], POOL["gal_id"])]
WIN, _ = G.windows(POOL[POOL["drawable"].to_numpy(bool)], verbose=False, z=ZRANGE, lms=MRANGE, age=AGERANGE,
                   lssfr=SSFRANGE)
WIN = WIN[WIN["ngas"].to_numpy(float) >= float(NGASMIN or 0)]
print(f"the pool: {len(POOL)} galaxies, {int(POOL['drawable'].sum())} with a cutout at every column but {SOFT}, "
      f"{len(WIN)} inside the windows (z {ZRANGE}, log M* {MRANGE}, age {AGERANGE}, log sSFR {SSFRANGE}, "
      f"n_gas >= {NGASMIN}): " + ", ".join(f"{g} {int((WIN['group'] == g).sum())}" for g in GROUPS))

# ── who is drawn ──
_keyed = F.set_index([F["snap"].astype(int), F["gal_id"].astype(int)])
PICKED = []                                                  # (row name, (anchor snap, gal_id))
if any(PICK.get(g) for g in PICK):
    for g, ks in PICK.items():
        for k in ks:
            k = (int(k[0]), int(k[1]))
            if k not in _keyed.index:
                print(f"  PICK['{g}'] = {k} is not a branch row of the sample - ignored")
                continue
            if not _drawable(k):
                print(f"  PICK['{g}'] = {k}: a non-soft column has no cutout - view_gallery will drop it")
            PICKED.append((g, k))
    print(f"by hand: {len(PICKED)} galaxies")
elif ORDER == "pairs":
    _A, _B = (WIN[WIN["group"] == g] for g in GROUPS[:2])
    PAIRS = G.pick_pairs(_A, _B, E, n=max(int(LIST), int(NPER) + int(SKIP)), cols=("lms", "age", "z"),
                         tol=tuple(MATCH_TOL))
    if not len(PAIRS):
        print(f"no pair: {len(_A)} {GROUPS[0]} x {len(_B)} {GROUPS[1]} in the windows (no peel_labels? then PICK)")
    else:
        print(f"the {len(PAIRS)} tightest pairs of {len(_A)} x {len(_B)} (distance = the offsets over {MATCH_TOL}), "
              f"drawn = [{SKIP}, {int(SKIP) + int(NPER)}):")
        for i, p in PAIRS.iterrows():
            print(f"  [{i:2d}] ({p['a_snap']}, {p['a_gal']}) -> ({p['b_snap']}, {p['b_gal']})  d log M* {p['d_lms']:+.2f}  "
                  f"d age {p['d_age']:+.2f} Gyr  dz {p['d_z']:+.2f}" + ("" if p["inside"] else "  <- outside the tolerances")
                  + ("  <- drawn" if int(SKIP) <= i < int(SKIP) + int(NPER) else ""))
        _D = PAIRS.iloc[int(SKIP):int(SKIP) + int(NPER)]
        PICKED = ([(GROUPS[0], (int(a), int(b))) for a, b in zip(_D["a_snap"], _D["a_gal"])]
                  + [(GROUPS[1], (int(a), int(b))) for a, b in zip(_D["b_snap"], _D["b_gal"])])
else:
    raise ValueError(f"ORDER = {ORDER!r}: 'pairs', or name the galaxies in PICK")

_ZF = {"first": "zform_first", "age": "zform_age", "half": "zform_half"}[ZFORM]
ROWS = pd.DataFrame([dict(snap=k[0], gal_id=k[1], label=STY.get(g, ("0.5", g))[1], color=STY.get(g, ("0.5", g))[0],
                          group=g, lms=_keyed.loc[k, "lms"], age=_keyed.loc[k, "age"], zform=_keyed.loc[k, _ZF],
                          lfd=_keyed.loc[k, "lfd"], kappa_gas=_keyed.loc[k, "kappa_gas"],
                          kappa_star=_keyed.loc[k, "kappa_star"], z=_keyed.loc[k, "z"], ngas=_keyed.loc[k, "ngas"],
                          zform_first=_keyed.loc[k, "zform_first"], zform_age=_keyed.loc[k, "zform_age"],
                          zform_half=_keyed.loc[k, "zform_half"])
                     for g, k in PICKED])
if len(ROWS):
    ROWS.to_csv(str(products.path("gallery_rows", box=BOX)), index=False)
    print(ROWS[["group", "snap", "gal_id", "z", "lms", "age", "lfd", "kappa_gas", "zform", "ngas"]].round(2).to_string(index=False))

# ── the plan for the soft columns' missing cutouts: the whole pool, so SKIP / PICK never need a second run ──
_EP = E[E.set_index(["snap", "gal_id"]).index.isin(list(zip(POOL["snap"], POOL["gal_id"])))
        | E.set_index(["snap", "gal_id"]).index.isin([k for _, k in PICKED])]
_plan = os.path.join(OUT, f"gallery_z0_plan_{BOX}.hdf5")
_miss = G.cutout_plan(_EP, _plan, REDUCED, PREFIX, BOX, stages=SOFT,
                      note=f"projects/visuals/gallery.ipynb Part 1: the {'/'.join(SOFT)} cutouts of the pool")
if _miss:
    print(f"{len(_miss)} {'/'.join(SOFT)} cutouts missing ({len({s for s, _ in _miss})} snapshot(s)) -> plan written:\n"
          f"  sbatch --array=0-{len({s for s, _ in _miss}) - 1} projects/pipeline/jobs/submit_reduced_particles.sh "
          f"{os.path.relpath(_plan, str(output_dir().parent))}")

# ── the grids ──
GAL = {}
if not len(ROWS):
    print("nothing to draw")
elif not os.path.isdir(REDUCED):
    print(f"{REDUCED} is missing - the reduced cutouts are on the cluster")
else:
    try:
        GAL = view_gallery(ROWS, E, REDUCED, prefix=PREFIX, stages=STAGES, box=BOX, outdir=OUT, stem="gallery", **VIEW)
    except ImportError as _e:
        print(f"the renders need py-sphviewer + h5py ({_e}) - run on the cluster")
"""

# ── Part 2: starburst_vs_aging Part 8s, its staging replaced by the rt_keys set ──
P8S_MD = src(SBA, 28)
P8S_MD = rep(P8S_MD, "## Part 8s — the SEDs of the gallery: with and without dust, at every epoch drawn",
             "## Part 2 — the SEDs of the gallery: with and without dust, at every epoch drawn")
P8S_MD = rep(P8S_MD, "The powderday SEDs of the very `(snap, galaxy)` pairs Part 8 renders",
             "The powderday SEDs of the very `(snap, galaxy)` pairs Part 1 renders")
P8S_MD = rep(P8S_MD, """first in the campaign (`output/cis25/sed_quenched_regions`: only the 10 anchors z = 0.3-2 were run there, so only gallery
**anchors** that were in that sample can be found), then in this part's own tree (`output/cis25/sed_ba_gallery`).""",
             """first in the campaign (`output/cis25/sed_quenched_regions`, `P8S_REUSE_TREES`: only the 10 anchors z = 0.3-2 were run
there, so only gallery **anchors** that were in that sample can be found), then in the gallery's own RT set
(`output/cis25/sed_ba_gallery`, `P8S_SET`).""")
P8S_MD = rep(P8S_MD, "(`OUT/ba_gallery_seds_<box>/`)", "(`OUT/gallery_seds_<box>/`)")
P8S_MD = rep(P8S_MD, "`ba_gallery_seds_<box>.csv` is the index", "`gallery_seds_<box>.csv` is the index")
P8S_MD = rep(P8S_MD, "(`ba_gallery_seds_<box>`, dust on", "(`gallery_seds_<box>`, dust on")
P8S_MD = cut(P8S_MD, "**The missing epochs**", "kernel); the cell says so", """**The missing epochs** (every non-anchor stage, and an anchor that was not in the campaign's sample): set
`P8S_WRITE_KEYS = True` once. It writes every epoch of the gallery to the `rt_keys` set `P8S_SET`
(`output/cis25/tables/rt_keys_ba_gallery.csv`, merged with what is there); then run
`projects/pipeline/rt_campaign.ipynb` with `CAMPAIGN = "galaxies"`, `SET = "ba_gallery"` on the cluster: its plan
says what is done (the 9 epochs Part 8s ran), reused (the campaign's) and to run; Part 4 cuts the missing region
cutouts, Part 5 stages both arms and prints the `sbatch` lines. Re-run this cell when the RT is done. Reading the SEDs
needs `hyperion` (the powderday""")
P8S_MD = rep(P8S_MD, "It reads `ROW8` when Part 8 ran in the session, else `ba_gallery_<box>.csv`.",
             "It reads Part 1's panels when it ran in the session, else `gallery_<box>.csv`.")

P8S = src(SBA, 29)
P8S = rep(P8S, "# ── Part 8s — THE SEDs OF THE GALLERY: dust on and dust off, at every epoch Part 8 draws ──",
          "# ── Part 2 — THE SEDs OF THE GALLERY: dust on and dust off, at every epoch Part 1 draws (starburst_vs_aging 8s) ──")
P8S = cut(P8S, "# P8S_STAGE = True (CLUSTER, once)", "_LSUN8S = 3.828e33", """# P8S_WRITE_KEYS = True: every epoch of the gallery goes to the rt_keys set P8S_SET; projects/pipeline/rt_campaign.ipynb
# (CAMPAIGN = "galaxies", SET = P8S_SET) then plans, extracts and stages what is missing, and this cell reads the result.
# The knobs: params.toml [gallery_seds].
globals().update(params.load("visuals", "gallery_seds", common=False))
P8S_BOX = BOX
P8S_TREENAMES = list(P8S_REUSE_TREES) + [f"sed_{P8S_SET}"]       # searched in this order: the campaign, then the set
P8S_TREES = [str(output_dir(P8S_BOX, t)) for t in P8S_TREENAMES]
P8S_ARMS = {"dust_on": dict(run_tag="dusty_simdust"), "dust_off": dict(run_tag="nodust_1e-12")}""")
P8S = rep(P8S, """#   P8S_TREES[0]  the campaign (output/<box>/sed_quenched_regions — the 10 anchors z = 0.3-2, 532 galaxies)
#   P8S_TREES[1]  this part's own tree (output/<box>/sed_ba_gallery — whatever P8S_STAGE staged and the cluster ran)""",
          """#   P8S_REUSE_TREES  the campaign (output/<box>/sed_quenched_regions — the 10 anchors z = 0.3-2, 532 galaxies)
#   sed_<P8S_SET>    the gallery's own RT set (output/<box>/sed_ba_gallery — what rt_campaign staged and the cluster ran)""")
P8S = rep(P8S, "#   OUT/ba_gallery_seds_<box>/sed_<group>_a<anchor>_g<gal>_<column><stage>.{fits,csv}   (the names of the singles)",
          "#   OUT/gallery_seds_<box>/sed_<group>_a<anchor>_g<gal>_<column><stage>.{fits,csv}   (the names of the singles)")
P8S = rep(P8S, "#   OUT/ba_gallery_seds_<box>/ba_gallery_seds_<box>.csv   one row per epoch",
          "#   OUT/gallery_seds_<box>/gallery_seds_<box>.csv   one row per epoch")
P8S = rep(P8S, "#   OUT/ba_gallery_seds_<box>.{png,pdf}", "#   OUT/gallery_seds_<box>.{png,pdf}")
P8S = rep(P8S, """_rows8s = [dict(r) for r in globals().get("ROW8", [])]
if not _rows8s:
    _csv8s = os.path.join(OUT, f"ba_gallery_{P8S_BOX}.csv")""", """_pan8s = globals().get("GAL", {}).get("panels")
_rows8s = _pan8s.to_dict("records") if _pan8s is not None and len(_pan8s) else []
if not _rows8s:
    _csv8s = os.path.join(OUT, f"gallery_{P8S_BOX}.csv")""")
P8S = rep(P8S, '_stg8s = list(globals().get("P8_STAGES", []))', "_stg8s = list(STAGES)")
P8S = rep(P8S, '_col8s = {k: v[0] for k, v in globals().get("_GINFO8", {}).items()}',
          '_col8s = {r["group"]: r["color"] for r in globals().get("GAL", {}).get("rows", [])}')
P8S = rep(P8S, '_stlab8s = globals().get("_stlab8", {})', "_stlab8s = STAGE_TITLE")
P8S = rep(P8S, '_SED8S = os.path.join(OUT, f"ba_gallery_seds_{P8S_BOX}")', '_SED8S = os.path.join(OUT, f"gallery_seds_{P8S_BOX}")')
P8S = rep(P8S, '    for _t, _nm in zip(P8S_TREES, ("campaign", "gallery")):', "    for _t, _nm in zip(P8S_TREES, P8S_TREENAMES):")
P8S = rep(P8S, '                      for a in P8S_ARMS for n in ("campaign", "gallery"))',
          "                      for a in P8S_ARMS for n in P8S_TREENAMES)")
P8S = rep(P8S, """    \"\"\"The first tree that holds this arm's FINISHED SED of (snap, gx): (path, 'campaign' | 'gallery'), else""",
          """    \"\"\"The first tree that holds this arm's FINISHED SED of (snap, gx): (path, its name in P8S_TREENAMES), else""")
P8S = cut(P8S, "# ── STAGING (cluster): the Stage-0 cutouts + the SLURM masters of the missing epochs ──",
          "# ── READ + WRITE: one file per epoch, every arm x aperture x sightline ──",
          """# ── THE MISSING EPOCHS -> the rt_keys set P8S_SET (rt_campaign CAMPAIGN = "galaxies" stages them) ──
    if P8S_WRITE_KEYS:
        _kf8s = str(products.path("rt_keys", sim=P8S_BOX, set=P8S_SET))
        _old8s = set(read_keys(_kf8s)[0]) if os.path.exists(_kf8s) else set()
        _n8s = write_keys(_kf8s, sorted(_old8s | set(_where8s)),
                          note=f"projects/visuals/gallery.ipynb Part 2: every epoch of the gallery ({P8S_BOX})")
        print(f"  rt_keys set {P8S_SET!r}: {_n8s} epochs ({len(set(_where8s) - _old8s)} new) -> {_kf8s}\\n"
              f"  then projects/pipeline/rt_campaign.ipynb with CAMPAIGN = 'galaxies', SET = '{P8S_SET}' (cluster)")
    elif _miss8s:
        print("  P8S_WRITE_KEYS = True writes them to the rt_keys set; rt_campaign (CAMPAIGN = 'galaxies') stages them.")
""")
P8S = P8S.replace("ba_gallery_seds_", "gallery_seds_")
assert "P8S_STAGE" not in P8S and "MakeSED" not in P8S and "ROW8" not in P8S and "_GINFO8" not in P8S, "8s residue"

# ════════════════════════════════════════ galaxy_movie.ipynb ════════════════════════════════════════
M_INTRO = r"""# A galaxy's movie: one galaxy at every snapshot of its chain

**What it is.** agn_feedback_view section 9 ("feedback across snapshots"), made efficient (user request 2026-11-28:
"would be nice to be able to efficiently make a time-gif of a galaxy"). The section loaded a full snapshot and
catalogue with yt for every frame and turned each frame to its own spin; here:

- **the frames** are the snapshots of the galaxy's own star-ID chain (`histories.chain_frames` on V1's branch pass),
  each read from its **reduced particle cutout** — one small file per frame, no snapshot, no catalogue. A snapshot
  without a cutout is left out of the movie; `WRITE_PLAN` writes the plan that builds them (one array task per
  snapshot of `projects/pipeline/jobs/submit_reduced_particles.sh`);
- **one camera**: the spin of one frame (`frame_at`, the anchor by default) orients every frame, so the galaxy turns,
  grows and loses its gas in front of a fixed camera instead of the camera chasing a spin that is noise in a gas-poor
  quenched galaxy; **one colour scale per field** over the whole movie, so a fading ISM fades;
- **the fields** (`fields`): the stars + gas + dust composite, any gallery map (Σ_dust, Σ_H2, temperature ...) and
  `vr` — the mass-weighted **radial velocity** of the gas about the centre, the member gas's bulk motion removed
  (+ = outflow): agn_feedback_view section 4's map, where a jet shows;
- **the timeline** under the images: the chain's own quantities (`strip`: log sSFR and log M_dust/M* by default)
  against cosmic time, the critical points (jet start, SFT, QT) as dashed lines, a cursor at the frame.

The figure is built once and only its images and the cursor change per frame, so the cost is one render per field per
frame. **Inputs**: as the gallery (`ism_prediction_catalogue`, `anchor_histories`, `critical_points`, `peel_labels`,
the cis25 `reduced_particles`). **Outputs**: `output/box_resolution/visuals/galaxy_movie/movie_a<anchor>_g<gal>_<box>.gif`
(+ `.csv`, one row per frame; `.mp4` with ffmpeg). **Knobs**: `params.toml` `[common]`, `[galaxy_movie]`,
`[galaxy_movie_view]`.

**What is not ported** from agn_feedback_view: sections 1-3 and 5-8 (deleted, user decision 2026-11-28); the
movie stops at the anchor (the chains end there; the gallery's `z0` column is the one look at today).
"""

M_SETUP = r"""# ── setup: the knobs, V1's branch pass of BOX (_vis.py) ──
from simbanator.io import params
globals().update(params.load("visuals", "galaxy_movie"))
VIEW = {k: (tuple(v) if isinstance(v, list) else v) for k, v in params.load("visuals", "galaxy_movie_view", common=False,
                                                                              show=False).items()}
import os
import numpy as np
import pandas as pd
from simbanator.io import output_dir, products
from simbanator.histories import gallery as G
from simbanator.plotting.movie import render_frames, view_movie
from _vis import branch_rows, group_style

OUT = str(output_dir("box_resolution", "visuals", "galaxy_movie"))
os.makedirs(OUT, exist_ok=True)
REDUCED = str(output_dir(BOX, "reduced_particles"))
F, R, CAT = branch_rows(BOX, params.load("visuals", "common", show=False),
                        quantities=tuple(dict.fromkeys(("lms", "lssfr", "lfd", "lfh2", "kappa_gas", "age")
                                                       + tuple(VIEW["strip"] or ()))))
"""

M_P1_MD = r"""## Part 1 — the galaxies and their frames

`GALAXIES = "gallery"` takes the rows `gallery.ipynb` drew (`gallery_rows_<box>.csv`), so the movie of a gallery row
is one knob away; a list of `[anchor_snap, gal_id]` names any galaxy of the sample. Per galaxy: the snapshots of its
chain with a catalogue index (`EVERY`, `T_RANGE` thin it; the first, the last and every critical point are kept), how
many have a cutout, and (`WRITE_PLAN`) the plan for the others — **all galaxies in one plan**, one array task per
snapshot.
"""

M_P1 = r"""# ── Part 1 — the galaxies, their frames, the plan for the frames without a cutout ──
if GALAXIES == "gallery":
    _G = pd.read_csv(products.require("gallery_rows", box=BOX))         # gallery.ipynb Part 1 writes it
    TARGETS = [((int(s), int(g)), f"{lab} ({s}, {g})") for s, g, lab in zip(_G["snap"], _G["gal_id"], _G["label"])]
else:
    _grp = dict(zip(zip(F["snap"].astype(int), F["gal_id"].astype(int)), F["group"]))
    TARGETS = [((int(k[0]), int(k[1])), f"{_grp.get((int(k[0]), int(k[1])), '') or 'galaxy'} ({k[0]}, {k[1]})")
               for k in GALAXIES]
FRAMES = {}
for key, lab in TARGETS:
    try:
        fr = G.chain_frames(F, R, key, quantities=list(VIEW["strip"] or ()), every=EVERY, t_range=T_RANGE)
    except KeyError:
        print(f"{lab}: not a branch row of the sample - skipped")
        continue
    have = [os.path.exists(G.cutout_path(REDUCED, s, g, PREFIX)) for s, g in zip(fr["esnap"], fr["gx"])]
    FRAMES[key] = (fr, lab)
    print(f"{lab}: {len(fr)} frames of {fr.attrs['n_chain']} chain snapshots (t {fr['t'].min():.2f}-{fr['t'].max():.2f} Gyr), "
          f"{sum(have)} with a cutout; events " + ", ".join(f"{e} {t:.2f}" for e, t in fr.attrs["events"].items()))
if FRAMES:
    _all = pd.concat([f for f, _ in FRAMES.values()], ignore_index=True)
    _plan = os.path.join(OUT, f"movie_plan_{BOX}.hdf5")
    _need = sorted({(int(s), int(g)) for s, g in zip(_all["esnap"], _all["gx"])
                    if not os.path.exists(G.cutout_path(REDUCED, s, g, PREFIX))})
    _ns = len({s for s, _ in _need})
    if _need and WRITE_PLAN:
        G.cutout_plan(_all, _plan, REDUCED, PREFIX, BOX, stages=("movie",),
                      note="projects/visuals/galaxy_movie.ipynb Part 1: the frames without a reduced cutout")
        print(f"\n{len(_need)} frames without a cutout over {_ns} snapshots -> plan written; on the cluster:\n"
              f"  sbatch --array=0-{_ns - 1}%{ARRAY_THROTTLE} projects/pipeline/jobs/submit_reduced_particles.sh "
              f"{os.path.relpath(_plan, str(output_dir().parent))}")
    elif _need:
        print(f"\n{len(_need)} frames without a cutout over {_ns} snapshots: WRITE_PLAN = true writes their plan "
              f"(one array task per snapshot)")
"""

M_P2_MD = r"""## Part 2 — the movies

One GIF per galaxy (`fmt`; `mp4` too where ffmpeg is installed), drawn by `plotting.movie.view_movie` with the knobs of
`[galaxy_movie_view]`; the cell prints the frame each movie is oriented on (and its spin's coherence: below ~0.3 there
is no disc to orient and any frame is a random tilt) and the colour scale of each field. **Needs the reduced cutouts
and py-sphviewer** (the cluster). `frames_png = true` also writes every frame as a PNG.
"""

M_P2 = r"""# ── Part 2 — the movies ──
MOVIES = {}
if not os.path.isdir(REDUCED):
    print(f"{REDUCED} is missing - the reduced cutouts are on the cluster")
else:
    for key, (fr, lab) in FRAMES.items():
        try:
            cells, info = render_frames(fr, REDUCED, prefix=PREFIX, **VIEW)
        except ImportError as _e:
            print(f"the renders need py-sphviewer + h5py ({_e}) - run on the cluster")
            break
        MOVIES[key] = view_movie(fr, cells, outdir=OUT, stem=f"movie_a{key[0]:03d}_g{key[1]:06d}", box=BOX, label=lab,
                                 info=info, **VIEW)
"""

# ════════════════════════════════════════ multiscale_figure.ipynb ════════════════════════════════════════
MS_INTRO = src(MSF, 0) + r"""

**Moved to projects/visuals (restructure step 7, 2026-12-01).** Changes against the root notebook:
- the knobs of section 1 are in `params.toml` `[multiscale_figure]`; the figures go to
  `output/box_resolution/visuals/multiscale_figure/` (were `output/figures/`);
- sections 3 (Stage-0 cutouts) and 4 (Powderday masters) are gone: section 3 writes the selected galaxies to the
  `rt_keys` set `multiscale` and `projects/pipeline/rt_campaign.ipynb` (`CAMPAIGN = "galaxies"`, `SET = "multiscale"`)
  extracts the region cutouts and stages the two arms. The old section 4 staged its `dust_off` run with
  `parameters_master.py`, the **dust-on** master (its two "arms" were the same run); the campaign's `dust_off` is the
  `parameters_master-nodust.py` arm, checked by its preflight. No output of the old staging exists on the cluster
  (`output/cis25/sed/` was never written). The cutouts are the m25 campaign's 100 pkpc regions (were `plist`), so a
  galaxy the m25 campaign already ran is reused, not re-run;
- the SEDs are read from the set's trees (`sed_multiscale/{dusty_simdust,nodust_1e-12}`), then from the m25 campaign's
  (`sed_quenched_regions`), the first COMPLETE one (`rt.outputs.sed_is_complete`).
"""

MS_IMPORTS = rep(src(MSF, 1), "from simbanator.rt.outputs import rtout_path",
                 "from simbanator.rt.outputs import tree_rtout_path, sed_is_complete\nfrom simbanator.io import params, products")
MS_IMPORTS = rep(MS_IMPORTS, "import os\n", "import os\n\nglobals().update(params.load(\"visuals\", \"multiscale_figure\", common=False))\n")
MS_IMPORTS += "\n\nOUT = str(output_dir('box_resolution', 'visuals', 'multiscale_figure'))\nos.makedirs(OUT, exist_ok=True)"

MS_CONF = src(MSF, 3)
MS_CONF = cut(MS_CONF, "# ── Snapshot ──", "# ── Load simulation handles ──", """# ── the knobs: params.toml [multiscale_figure] (SNAP, the selection cuts, the extents, the render sizes, the RT set) ──

# ── SED paths: the RT set SED_SET first, then the m25 campaign (SED_REUSE_TREES); the first COMPLETE SED wins ──
# <tree>/<arm tag>/powderday_sed_out/snap_NNN/gal_<id>/snapNNN.galaxyGGGGGG.rtout.sed
SED_TREES = [str(output_dir('cis25', f'sed_{SED_SET}'))] + [str(output_dir('cis25', t)) for t in SED_REUSE_TREES]
SED_DIR_ON = 'dusty_simdust'      # the arm tags (rt_campaign CAMPAIGN = "galaxies")
SED_DIR_OFF = 'nodust_1e-12'


def sed_path(tag, snap, gid):
    \"\"\"The first COMPLETE SED of this arm over SED_TREES, else the set's own (missing) path.\"\"\"
    for root in SED_TREES:
        p = tree_rtout_path(root, tag, snap, gid)
        if sed_is_complete(p):
            return p
    return tree_rtout_path(SED_TREES[0], tag, snap, gid)
""")

MS_S3_MD = "## 3 – The SEDs: the RT set (rt_campaign, CAMPAIGN = \"galaxies\")"
MS_S3 = r"""# ── 3 · the RT set of the figure: the selected galaxies -> rt_keys (set SED_SET) ──
# projects/pipeline/rt_campaign.ipynb with CAMPAIGN = "galaxies", SET = SED_SET then plans (done / reused from the m25
# campaign / to run), extracts the 100 pkpc region cutouts (Part 4) and stages dust_on + dust_off (Part 5).
from simbanator.rt.campaign import write_keys
_kf = str(products.path('rt_keys', sim=sb.name, set=SED_SET))
_grp = ['dust-rich'] * (len(selected_ids) - len(dust_poor_ids)) + ['dust-poor'] * len(dust_poor_ids)
for gid, g in zip(selected_ids, _grp):
    _st = {tag: ('found' if sed_is_complete(sed_path(tag, SNAP, gid)) else 'missing') for tag in (SED_DIR_ON, SED_DIR_OFF)}
    print(f"  galaxy {gid:5d} ({g}): dust on {_st[SED_DIR_ON]}, dust off {_st[SED_DIR_OFF]}")
if WRITE_KEYS:
    n = write_keys(_kf, [(SNAP, g) for g in selected_ids], group=_grp,
                   note=f"projects/visuals/multiscale_figure.ipynb section 3: snapshot {SNAP}, the figure's galaxies")
    print(f"rt_keys set {SED_SET!r}: {n} galaxies -> {_kf}\nthen projects/pipeline/rt_campaign.ipynb with "
          f"CAMPAIGN = 'galaxies', SET = '{SED_SET}' (cluster)")
else:
    print(f"WRITE_KEYS = true writes these {len(selected_ids)} galaxies to {_kf} for rt_campaign (CAMPAIGN = 'galaxies')")
"""

MS_CELLS = []
for i, c in enumerate(MSF["cells"]):
    s = src(MSF, i)
    if i == 0:
        MS_CELLS.append(("md", MS_INTRO))
    elif i == 1:
        MS_CELLS.append(("code", MS_IMPORTS))
    elif i == 3:
        MS_CELLS.append(("code", MS_CONF))
    elif i == 6:
        MS_CELLS += [("md", MS_S3_MD), ("code", MS_S3)]
    elif i in (7, 8, 9, 10):
        continue
    else:
        s = s.replace("str(output_dir('figures'))", "OUT")
        for a, b in (("## 5 – Load particles", "## 4 – Load particles"), ("## 6 – Render at three scales", "## 5 – Render at three scales"),
                     ("## 7 – Compose figure", "## 6 – Compose figure"), ("## 8 – Save individual panels", "## 7 – Save individual panels"),
                     ("## 9 – Paper composite", "## 8 – Paper composite")):
            s = s.replace(a, b)
        MS_CELLS.append(("md" if c["cell_type"] == "markdown" else "code", s))
assert not any("output_dir('figures')" in s or "GVFS" in s or "MakeSED" in s for _, s in MS_CELLS), "multiscale residue"

README = r"""# visuals — the pictures of the galaxies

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
"""


def _nb(cells):
    nb = nbformat.v4.new_notebook()
    nb.metadata = {"kernelspec": {"display_name": "pd39", "language": "python", "name": "pd39"},
                   "language_info": {"name": "python"}}
    nb.cells = [(nbformat.v4.new_markdown_cell if k == "md" else nbformat.v4.new_code_cell)(s.strip("\n"))
                for k, s in cells]
    nbformat.validate(nb)
    return nb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "params.toml").write_text(PARAMS)
    nbs = {
        "gallery": [("md", G_INTRO), ("code", G_SETUP), ("md", G_P1_MD), ("code", G_P1), ("md", P8S_MD),
                    ("code", P8S)],
        "galaxy_movie": [("md", M_INTRO), ("code", M_SETUP), ("md", M_P1_MD), ("code", M_P1), ("md", M_P2_MD),
                         ("code", M_P2)],
        "multiscale_figure": MS_CELLS,
    }
    for name, cells in nbs.items():
        nb = _nb(cells)
        nbformat.write(nb, str(OUT / f"{name}.ipynb"))
        print(f"{OUT / name}.ipynb: {len(nb.cells)} cells")
    (OUT / "README.md").write_text(README)
    print(f"{OUT / 'params.toml'}, {OUT / 'README.md'}")


if __name__ == "__main__":
    main()
