"""Step 7, Q5 (projects/q5_observable): an observable that makes the Q4 classification (2026-12-01).

    python tools/restructure/build_q5.py     # writes projects/q5_observable/*.ipynb + params.toml

User decision 2026-12-01: accept the process map's proposed verdicts for Q5 (docs/process_map.md). Five notebooks:

- kinematic_selection  dusty_qgs_kappa_selection Part 2 (+ noxray Part 4 merged into it, kap:P2), agn_states Part 34,
                       noxray Parts 5 and 5b - one sample (kap Part 0 = view V1's anchor_sample), one dust label;
- observer             starburst_vs_aging Parts 4, 9, 16, 16b, 16c (fixed: PF7B_BT), 19; paper_ism_prediction Part 7
                       (rewritten on view V7's pieces); residual_dust Part 7 (mined: the ISM concentration);
- box_comparison       box_resolution_comparison Parts 0, 1, 1b, 1c, 3 (fix = re-run on the corrected frame), 4, 4b, 4c
                       (its Part 2 is projects/pipeline/boxcomp_plan.ipynb);
- number_counts        residual_dust VII (section 10, mined whole: the census, the abundances and sub-mm counts, the
                       quiescent grid, the CO-AGN test and the jet-phase persistence);
- analogues_almac11    analogues_specphot_almac11 Parts 0-1, with analogues_specphot_cis100's CEERS observed side merged
                       in (a100 -> almac11); Parts 2 / 4 / 5 / 6 deleted by the user, Parts 7-9 are Q6.

Rules applied: no galaxy SIZE as an observable (the user's rule of 2026-12-01: caesar half-mass radii - noxray Part 4's
Sigma_e / R_e, starburst Part 9's mass-size residual, residual_dust Part 7's R50 tracks are dropped); no AGN coupling /
X-ray class or rejected division (agn Part 34's block (e) = Part 22's dose x geometry split, ism Part 7's class and
anchor-state cross-tabs are dropped); D4: no default split (residual_dust Part 7's fast / slow is gone).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from nbsplit import build, save, write_params, extract_knobs, NOT_KNOBS  # noqa: E402

SRC = {"kap": ROOT / "dusty_qgs_kappa_selection.ipynb", "nox": ROOT / "noxray_analogues.ipynb",
       "agn": ROOT / "agn_states_dusty_vs_pure.ipynb", "sba": ROOT / "starburst_vs_aging.ipynb",
       "ism": ROOT / "paper_ism_prediction_boxes.ipynb", "box": ROOT / "box_resolution_comparison.ipynb",
       "rdq": ROOT / "residual_dust_quenching.ipynb", "a11": ROOT / "analogues_specphot_almac11.ipynb"}
OUT = ROOT / "projects" / "q5_observable"
NBS = {k: json.load(open(p)) for k, p in SRC.items()}


def src(nb, i):
    return "".join(NBS[nb]["cells"][i]["source"])


def lines_cut(s, start, end, new=""):
    """Replace from the line starting with ``start`` up to (not including) the line starting with ``end`` by ``new``
    (each marker must start exactly one line, compared after stripping the indentation)."""
    L = s.split("\n")
    i = [k for k, l in enumerate(L) if l.strip().startswith(start)]
    j = [k for k, l in enumerate(L) if l.strip().startswith(end)]
    assert len(i) == 1 and len(j) == 1 and j[0] > i[0], f"cut markers {start[:40]!r} {len(i)} / {end[:40]!r} {len(j)}"
    return "\n".join(L[:i[0]] + ([new] if new else []) + L[j[0]:])


def cut_edit(nb, i, start, end, new=""):
    """An edit (nb, i, old, new) that replaces a whole line range of cell i (see lines_cut)."""
    s = src(nb, i)
    L = s.split("\n")
    a = [k for k, l in enumerate(L) if l.strip().startswith(start)]
    b = [k for k, l in enumerate(L) if l.strip().startswith(end)]
    assert len(a) == 1 and len(b) == 1 and b[0] > a[0], f"{nb}[{i}] cut markers {start[:40]!r} {len(a)} / {end[:40]!r} {len(b)}"
    return (nb, i, "\n".join(L[a[0]:b[0]]), new)


# ════════════════════════════════════════ kinematic_selection.ipynb ════════════════════════════════════════
KN_INTRO = """# Q5 — the gas kinematics as the observable: $\\kappa_{\\rm rot}$(gas) against isotropy

**The question (Q5).** Is there a quantity an observer can measure that makes the Q4 classification — dusty against
dust-poor quenched galaxies, long after quenching — *without measuring the dust*? This notebook tests the candidate the
earlier notebooks converged on: the **rotation of the cold gas** (CO / [CII] moment maps; the simulation's proxy is the
catalogue's whole-galaxy $\\kappa_{\\rm rot}$ of the member gas), measured against the isotropic null so that the
particle count is the uncertainty and never part of the indicator.

1. **Part 1 — the selection** (dusty_qgs_kappa_selection Part 2, with noxray_analogues Part 4 merged into it):
   $\\kappa_{\\rm gas} > 1/3 + $ `ROT_SIG` $\\,s_{\\rm iso}(N_{\\rm gas})$ (and $\\log M_\\star >$ `ROT_MASS` when set),
   its null, its outcome against the dust label, the cut on trial, the second axis; plus the AUC of the other cheap
   axes noxray Part 4 scored ($\\kappa_\\star$, age, sSFR).
2. **Part 2 — rotation or shot noise?** (agn_states_dusty_vs_pure Part 34): the axis against the particle count — the
   null, the signal inside bins of $N$, what any $N$-weighting can buy against the de-noising ceiling, every version.
3. **Part 3 — why the boxes differ** (noxray Part 5): statistics (pseudo-m25 draws from m100), the gas-mass composition
   (matched $M_{\\rm gas}$), the BH axis ($M_{\\rm BH}$ strata).
4. **Part 4 — the degradation experiment** (noxray Part 5b): the m25 galaxies' $\\kappa_{\\rm gas}$ re-measured from the
   reduced particle files at the particle count m100 would give them (cluster only).

**One sample, one label.** Every part runs on dusty_qgs_kappa_selection Part 0's sample — view V1's
`selection.anchor_sample` on the `ism_prediction_catalogue` (the m25 quenched rule, $\\log M_\\star >$ `MASS_MIN`, the
redshift / age cuts) — and its dust LABEL `pop` ($\\log M_{\\rm dust}/M_\\star \\geq$ `DUSTY_CUT`), which is only ever the
outcome. Inputs: `ism_prediction_catalogue`; Part 4 the cis25 `reduced_particles`. Outputs to
`output/box_resolution/q5_observable/kinematic_selection/`. Knobs in `params.toml [kinematic_selection]` (the values of
Q4's `[origin]`, the cluster copy's: `ROT_SIG = 5`, `ROT_MASS = None`, `DUSTY_CUT = -4.5`).

**What changed against the sources** (2026-12-01):
- noxray Part 4 is merged into Part 1: its cheap-axis AUCs are printed beside Part 2's; its $\\kappa_{\\rm gas} \\times
  \\Sigma_{\\rm e}$ two-cut rule, the $\\Sigma_{\\rm e}$ / $R_{\\rm e}$ / $\\Delta\\log R_{\\rm e}$ AUCs and its plane are
  dropped (no galaxy size as an observable: caesar half-mass radii), and so is its own label ($-3.5$, the ALMA-C11 locus).
- agn Part 34 ran on agn_states Part 32's frames (`S32`, deleted with Part 32): it now runs on this sample, with Part 1's
  out-of-fold logistic in place of `_cv32`; its block (e) (Part 22's dose x geometry split, a rejected division) is gone.
- noxray Parts 5 / 5b ran on noxray's own sample (log M* > 10.25, no age cut, label $-3.5$): they now run on this one,
  so their AUCs are of this label; the env variable `NOX_P5B_LIMIT` is the knob `P5B_LIMIT`.
"""

KN_KNOBS = """# ── the knobs of this notebook (moved to params.toml [kinematic_selection] by the builder) ──
BOXES = ["cis100", "cis50", "cis25"]
BOX_LABEL = {"cis100": "m100n1024 (sim100)", "cis50": "m50n512 s50 (sim50)", "cis25": "m25n512 (sim25)", "cis50nox": "m50n512 s50nox [X-ray off]"}
# the colours of noxray Parts 5 / 5b
BOX_STYLE = {"cis100": {"color": "#D55E00", "label": "m100n1024 (fiducial)"}, "cis50": {"color": "#009E73", "label": "m50n512 s50 (fiducial)"}, "cis25": {"color": "#0072B2", "label": "m25n512 (fiducial)"}}
# the m25 quenched rule on the catalogue (dusty_qgs_kappa_selection Part 0 = Q4 [origin])
MASS_FLOOR = 10.0
PASSIVE_FACTOR = 0.2
NGAS_MIN = 50
NSTAR_MIN = 500
DUST_TO_H2_MIN = 1e-15
# log M* strictly above this
MASS_MIN = 10.25
# anchors at or below this redshift (10 = every anchor of the ladder)
Z_MAX = 10
# Gyr, the mass-weighted stellar age at the anchor: at or above this
AGE_MIN = 1.5
AGE_MAX = None
# log M_dust/M*: at or above = a dusty QG. THE LABEL, never the selection
DUSTY_CUT = -4.5
# zero dust is kept at this log (never dropped)
P9_FLOOR = -6.5
SSFR_FLOOR = 1e-19
HE = 1.36
# THE CUT: rotating = kappa > 1/3 + ROT_SIG s_iso(N)
ROT_SIG = 5.0
# THE SECOND AXIS: log M* strictly above this, ANDed with the kinematic cut (None = off)
ROT_MASS = None
# the catalogue columns the axis is built from (whole-galaxy kappa_rot of the gas, and its particle count)
KAPPA_COL = "kappa_gas"
NGAS_COL = "ngas"
# the bootstrap of Part 2
NBOOT = 500
PAPER_DPI = 300
"""

KN_SETUP = """# ── setup: the sample (dusty_qgs_kappa_selection Part 0 = view V1's anchor_sample), the isotropic null, the rule ──
from simbanator.io import params
globals().update(params.load("q5_observable", "kinematic_selection"))
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from simbanator.io import output_dir, products
from simbanator.io.tables import read_table
from simbanator.particles import kinematics
from simbanator.particles.kinematics import KAPPA_ISO, KAPPA_VARF, KAPPA_WEFF, KAPPA_C, kappa_sigma_iso, kappa_significance
from simbanator.plotting import save_figure
from simbanator.selection import anchor_sample
from simbanator.stats import mw_auc, auc_rank, wilson

OUT = str(output_dir("box_resolution", "q5_observable", "kinematic_selection"))
os.makedirs(OUT, exist_ok=True)
KEY = ["box", "snap", "gal_id"]
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 9, "xtick.labelsize": 9.5,
                     "ytick.labelsize": 9.5, "axes.titleweight": "bold", "pdf.fonttype": 42})


def paper_save(fig, stem):
    save_figure(fig, stem, OUT, dpi=PAPER_DPI)


POPS = {"dusty": dict(color="#d7191c", lw=2.6, ls="-", label=rf"dusty QG  ($\\log M_{{\\rm dust}}/M_\\star \\geq {DUSTY_CUT:g}$)"),
        "pure":  dict(color="#2c7bb6", lw=2.2, ls="-", label=rf"dust-poor QG  ($\\log M_{{\\rm dust}}/M_\\star < {DUSTY_CUT:g}$)")}

# ── kappa_rot(gas) against the isotropic null: s_iso(N) = sqrt(4/45 / 0.6 N) = 0.385 / sqrt(N) ──
sig_iso   = kappa_sigma_iso
kappa_cut = lambda n, sig=None: KAPPA_ISO + (ROT_SIG if sig is None else sig) * sig_iso(n)
kappa_z   = kappa_significance                                   # (kappa - 1/3) / s_iso(N)


def rot_rule(kz, log_mstar=None, sig=None, mcut="default"):
    \"\"\"THE SELECTION, for any set of rows and in one place: the kinematic significance above ROT_SIG and, when the mass
    axis is on, log M* above ROT_MASS.\"\"\"
    m = np.asarray(kz, float) > (ROT_SIG if sig is None else float(sig))
    mc = ROT_MASS if mcut == "default" else mcut
    if mc is not None:
        m = m & (np.asarray(log_mstar, float) > float(mc))
    return m


_MTXT = "" if ROT_MASS is None else rf"  and  $\\log M_\\star > {ROT_MASS:g}$"
KCLS = {"rot": dict(color="#b2182b", lw=2.6, ls="-", short="rotating" + ("" if ROT_MASS is None else ", massive"),
                    label=rf"rotating gas  ($\\kappa_{{\\rm gas}} > 1/3 + {ROT_SIG:g}\\,s_{{\\rm iso}}(N_{{\\rm gas}})$)" + _MTXT),
        "iso": dict(color="#2166ac", lw=2.4, ls="-", short="not resolved as rotating" if ROT_MASS is None else "the rest",
                    label=(rf"no resolved rotation  ($\\kappa_{{\\rm gas}} \\leq 1/3 + {ROT_SIG:g}\\,s_{{\\rm iso}}$)"
                           if ROT_MASS is None else rf"the rest  (no resolved rotation, or $\\log M_\\star \\leq {ROT_MASS:g}$)"))}

# ── THE SAMPLE: the catalogue cache -> the m25 quenched rule -> the mass / redshift / age cuts -> the dust LABEL ──
CAT = read_table(products.require("ism_prediction_catalogue")).to_pandas()
for _c in ("snap", "gal_id"):
    CAT[_c] = CAT[_c].astype(int)
QM, _TOLLS = anchor_sample(CAT, rule=dict(mass_floor=MASS_FLOOR, passive_factor=PASSIVE_FACTOR, ngas_min=NGAS_MIN,
                                          nstar_min=NSTAR_MIN, dust_to_h2_min=DUST_TO_H2_MIN),
                           mass_min=MASS_MIN, z_max=Z_MAX, age_min=AGE_MIN, age_max=AGE_MAX, dusty_cut=DUSTY_CUT,
                           floor=P9_FLOOR, he=HE, ssfr_floor=SSFR_FLOOR)
QM = QM[QM["box"].isin(BOXES)].reset_index(drop=True)
with np.errstate(divide="ignore", invalid="ignore"):
    QM["lngas"] = np.log10(np.where(QM[NGAS_COL].to_numpy(float) > 0, QM[NGAS_COL].to_numpy(float), np.nan))
print("THE SAMPLE (dusty_qgs_kappa_selection Part 0): the m25 quenched rule on the catalogue cache, then "
      + ", ".join(l for l, _ in _TOLLS) + f"  ->  {len(QM)} rows"
      + ("  (" + ", ".join(f"{l}: -{n}" for l, n in _TOLLS if n) + ")" if any(n for _, n in _TOLLS) else ""))
print("  per box: " + ", ".join(f"{b} {int((QM['box'] == b).sum())}" for b in BOXES if (QM['box'] == b).any())
      + f";  the dust LABEL at log M_dust/M* = {DUSTY_CUT:g}: dusty {int((QM['pop'] == 'dusty').sum())}, "
        f"dust-poor {int((QM['pop'] == 'pure').sum())};  output -> {OUT}")
"""

KN_P2_SHIM = """# ── Part 2 setup — agn_states Part 32's frames rebuilt from THIS sample (Part 32 is not ported): S32[box] = the rows and
#    the dust label; _cv32 = Part 1's out-of-fold logistic (its spread is not computed: NaN) ──
P32_BOXES = list(BOXES)
S32 = {b: dict(Q=QM[QM["box"] == b].reset_index(drop=True), y=(QM.loc[QM["box"] == b, "pop"] == "dusty").to_numpy(bool))
       for b in BOXES if (QM["box"] == b).sum() >= 10}


def _cv32(X, y):
    return None, _cv2(X, y), np.nan
"""

KN_P1_MERGE_MD = """### noxray Part 4, merged: the other cheap axes

noxray_analogues Part 4 asked the same question with every structural quantity it had. What survives the size rule is
printed in block (d) above, beside the significance: the AUC toward the dust label of $\\kappa_{\\rm rot}(\\star)$, the
mass-weighted stellar age and the sSFR (`P1_CHEAP`). Its $\\kappa_{\\rm gas} \\times \\Sigma_{\\rm e}$ two-cut rule, its
$\\Sigma_{\\rm e}$ / $R_{\\rm e}$ / $\\Delta \\log R_{\\rm e}$ AUCs and its plane are not ported: they rest on the caesar
stellar half-mass radius, which is not an observer's size. Its one-cut rule ($\\kappa_{\\rm gas} \\geq 0.5$) is the
"rotation-supported" line of block (d).
"""

KN_P1_EDITS = [
    ('    _a = {"significance z": z, f"{KAPPA_COL} (raw)": k, "log N_gas (the control)": g["lngas"].to_numpy(float),\n'
     '          "log M* (the other axis)": _lm2}\n',
     '    _a = {"significance z": z, f"{KAPPA_COL} (raw)": k, "log N_gas (the control)": g["lngas"].to_numpy(float),\n'
     '          "log M* (the other axis)": _lm2}\n'
     '    _a.update({lab: g[c].to_numpy(float) for c, lab in P1_CHEAP if c in g.columns})     # noxray Part 4, merged\n'),
    ('P2_CVK     = 5             # folds of the out-of-fold score behind that figure\n',
     'P2_CVK     = 5             # folds of the out-of-fold score behind that figure\n'
     '# noxray Part 4 (merged): the other cheap axes scored toward the dust label in block (d) - (column, label)\n'
     'P1_CHEAP   = [["kappa_star", "kappa_rot stars"], ["age", "age [Gyr]"], ["lssfr", "log sSFR"]]\n'),
]

KN_P34_MD_EDITS = [
    ("Printed as well, block **(e)**: Part 22's geometry split at its median against *rotating* $= \\kappa > 1/3 + $ "
     "`P34_SIG` $s_{\\rm iso}(N)$ and against a **fixed** cut at the same average level — the size and the dusty share of "
     "the red group (low dose + rotating) under each.\n\n", ""),
    ("**What it says (2026-09-09, at `DUSTY_CUT` $=-4$).**",
     "**In this notebook** the part runs on Part 1's sample and label (`DUSTY_CUT` of this notebook), with Part 1's "
     "out-of-fold logistic for the scores; agn_states' block (e) (Part 22's dose x geometry split, a rejected division) is "
     "not ported, so the last two sentences below describe a block that is gone.\n\n**What it said in agn_states "
     "(2026-09-09, at `DUSTY_CUT` $=-4$).**"),
]


def kinematic():
    edits = ([("kap", 5, o, n) for o, n in KN_P1_EDITS] + [("agn", 62, o, n) for o, n in KN_P34_MD_EDITS]
             + [cut_edit("agn", 63, "# ── the practical block: Part 22's split", "FR34[_b] = _Q", "")]
             + [("nox", 12, "Part 4 left $\\kappa_{\\rm gas}$ an AUC-0.69 predictor of dust-rich membership in m25 and a "
                 "0.53–0.55 one in m50 / m100.",
                 "noxray Part 4 (on its own sample and its $-3.5$ label) left $\\kappa_{\\rm gas}$ an AUC-0.69 predictor of "
                 "dust-rich membership in m25 and a 0.53–0.55 one in m50 / m100; here the tests run on Part 1's sample "
                 "and label, so read the numbers the cell prints, not these."),
                ("nox", 15, 'P5B_LIMIT = int(os.environ.get("NOX_P5B_LIMIT", "0")) or None   # smoke test: only the first N galaxies',
                 "P5B_LIMIT = 0                      # smoke test: only the first N galaxies (0 = all)"),
                ("nox", 15, '        print(f"NOX_P5B_LIMIT = {P5B_LIMIT}: smoke test on the first {len(g25b)} galaxies only")',
                 '        print(f"P5B_LIMIT = {P5B_LIMIT}: smoke test on the first {len(g25b)} galaxies only")'),
                ("nox", 14, "`NOX_P5B_LIMIT` caps the galaxy count for a smoke test.",
                 "`P5B_LIMIT` caps the galaxy count for a smoke test.")])
    edits += [("kap", 4, "## Part 2 — the selection:", "## Part 1 — the selection (dusty_qgs_kappa_selection Part 2):"),
              ("kap", 5, "# ── Part 2 — THE SELECTION:", "# ── Part 1 (dusty_qgs_kappa_selection Part 2) — THE SELECTION:"),
              ("agn", 62, "## Part 34 — the geometry axis", "## Part 2 (agn_states_dusty_vs_pure Part 34) — the geometry axis"),
              ("agn", 63, "# ── Part 34 — THE GEOMETRY AXIS", "# ── Part 2 (agn_states Part 34) — THE GEOMETRY AXIS"),
              ("nox", 12, "## Part 5 — why does", "## Part 3 (noxray_analogues Part 5) — why does"),
              ("nox", 13, "# ── Part 5 — resolution", "# ── Part 3 (noxray Part 5) — resolution"),
              ("nox", 14, "## Part 5b — the degradation", "## Part 4 (noxray_analogues Part 5b) — the degradation"),
              ("nox", 15, "# ── Part 5b — kappa_gas", "# ── Part 4 (noxray Part 5b) — kappa_gas")]
    spec = [("md", KN_INTRO), ("code", None), ("code", KN_SETUP),
            ("knobs", "kap", 4, 5, "kinematic_selection"),
            ("md", KN_P1_MERGE_MD),
            ("code", KN_P2_SHIM),
            ("knobs", "agn", 62, 63, "kinematic_selection"),
            ("knobs", "nox", 12, 13, "kinematic_selection"),
            ("knobs", "nox", 14, 15, "kinematic_selection")]
    return spec, edits, KN_KNOBS


# ════════════════════════════════════════ observer.ipynb ════════════════════════════════════════
OB_INTRO = """# Q5 — the observer's view: what a survey of quenched galaxies would find, and how to pick the dusty ones

**The question (Q5)**, from the observer's side: given a quenched galaxy observed once, at some redshift, with a
morphology and maybe a gas measurement, how likely is it to be one of the dusty quenched galaxies — and does any of
them reach the dust fractions ALMA measures?

1. **Part 1 — the observer's question** (starburst_vs_aging Part 4): a quenched galaxy caught at one random moment of
   its quenched life with $f_{\\rm dust}$ above the cut — which of the Q4 groups is it from?
2. **Part 2 — the forecast** (starburst Part 9): disky quenched galaxies and their dust, redshift by redshift.
3. **Part 3 — the guidance** (starburst Part 16, paper figure 7): $P(\\text{dusty} \\mid \\text{disky QG})$ at every
   anchor; **3b** (Part 16b, figure 7b) the dusty fraction along the B/T sequence; **3c** (Part 16c) where "disky" begins.
4. **Part 4 — the K-S plane** (starburst Part 19, paper figure 10): the m25 tracks against the VERTICO relation.
5. **Part 5 — the dusty tail** (paper_ism_prediction_boxes Part 7): does any quenched galaxy reach the observed dust
   fractions, or does the running median hide them?
6. **Part 6 — the ISM concentration** (residual_dust_quenching Part 7, mined): $R_{20}/R_{80}$ and $R_{20}/R_{50}$ of
   dust, H$_2$, HI and stars across the critical stages, from the particle profiles.

**Samples.** Parts 2, 3 and 5 use the catalogue at every anchor (a forecast, not a selection); Parts 1 and 4 use view
V1's branch pass (`anchor_histories` + `critical_points`, the m25 rule of starburst Part 0) and the **peel** groups of Q4
(`peel_labels`, written by `projects/q4_dgr_split/the_split.ipynb`): "burst" = the peel's dusty QGs, "aging" = its
dust-poor QGs, the names and colours of the peel (as in Q4's paper_figures). Part 6 reads the `dust_profiles` product.
Outputs to `output/box_resolution/q5_observable/observer/`. Knobs in `params.toml [observer]`.

**What changed against the sources** (2026-12-01):
- starburst Part 16c needed `PF7B_BT`, defined nowhere: the cuts it marks are now Part 16's `PF7_BT` and Part 16b's class
  edges `PF7B_EDGES` (the fix the process map asked for).
- starburst Part 9's size warning (the mass-size residual from the caesar stellar half-mass radius) is gone: no galaxy
  size as an observable.
- starburst Part 19 reads the registry's `ks_tracks` (the same `ks_tracks_pt/` file); `BA_NDRAW` (Part 4) is a knob.
- paper_ism_prediction Part 7 is rewritten on view V7's pieces (`ISM_AXES`, `ism_track`, `obs.ism_observations`): the
  $\\Sigma_{\\rm e}$ column is not drawn, and the AGN-state / coupling-class populations and cross-tabs are gone (rejected
  divisions); the contrast of the tail against the rest is a Mann-Whitney table of the catalogue columns.
- residual_dust Part 7 keeps only the concentrations: the $R_{50}$ tracks and $R_{50}^{\\rm dust}/R_{50}^\\star$ are
  sizes, the quenching-clock view needed the notebook's own `records` (stage times), and the fast / slow split is not a
  default (D4) — the stages are drawn for the whole sample.
"""

OB_KNOBS = """# ── the knobs of this notebook (moved to params.toml [observer] by the builder) ──
BOXES = ["cis100", "cis50", "cis25"]
BOX_LABEL = {"cis100": "m100n1024", "cis50": "m50n512", "cis25": "m25n512", "cis50nox": "m50n512 s50nox (X-ray off)"}
# starburst_vs_aging Part 0 (= Q4 [common]): the m25 quenched rule, the cuts, the label
MASS_FLOOR = 10.0
PASSIVE_FACTOR = 0.2
NGAS_MIN = 50
NSTAR_MIN = 500
DUST_TO_H2_MIN = 1e-15
MASS_MIN = 10.25
Z_MAX = None
AGE_MIN = 1.5
AGE_MAX = None
# log M_dust/M*: THE observable threshold — the user's f_dust > 1e-4
DUSTY_CUT = -4.0
# zero dust is kept at this log (never dropped)
FLOOR = -6.5
SSFR_FLOOR = 1e-19
# helium correction on the simulated (hydrogen-only) M_H2
HE = 1.36
JET_LOGMBH = 7.5
JET_FEDD = 0.2
W_FULL = 0.999
XRAY_FGAS_MAX = 0.2
# "high kappa" in Part 1 = kappa > 1/3 + ROT_SIG s_iso(N) (starburst Part 0)
ROT_SIG = 3.0
# the branch pass (view V1): drop broken chains, the event tolerance [Gyr]
DROP_BROKEN = True
TOL = 0.4
SEED = 11
PAPER_DPI = 300
# the band on every fraction: the Beta posterior, a = 1 ("flat") or 1/2 ("jeffreys")
BETA_PRIOR = "flat"
# the peel's group names (Q4 the_split P1D_NAMES[:2]) -> starburst's "burst" / "aging", and their colours
PEEL_GROUPS = ["dusty QGs", "dust-poor QGs"]
PEEL_COLORS = {"dusty QGs": "#d7191c", "dust-poor QGs": "#2c7bb6"}
"""

OB_SETUP = """# ── setup: the catalogue, the sample, the branch pass (view V1) of every box, the peel groups (Q4 peel_labels) ──
from simbanator.io import params
globals().update(params.load("q5_observable", "observer"))
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
from simbanator.histories import branch_pass
from simbanator.io import output_dir, products
from simbanator.io.tables import read_table, as_str
from simbanator.particles.kinematics import KAPPA_ISO, KAPPA_VARF, KAPPA_WEFF
from simbanator.plotting import save_figure
from simbanator.selection import anchor_sample
from simbanator.stats import mw_auc, beta_interval, kde_levels

OUT = str(output_dir("box_resolution", "q5_observable", "observer"))
os.makedirs(OUT, exist_ok=True)
KEY = ["box", "snap", "gal_id"]
PAPER_RC = {"font.size": 18, "axes.labelsize": 21, "xtick.labelsize": 18, "ytick.labelsize": 18,
            "legend.fontsize": 17, "axes.titlesize": 18, "axes.grid": False}     # large, and no grids


def paper_save(fig, stem):
    save_figure(fig, stem, OUT, dpi=PAPER_DPI)


def frac_band(k, n, z=1.0, prior=None):
    \"\"\"(k/n, lo, hi): the observed fraction and its Beta-posterior credible band at +-z (68 % for z = 1).\"\"\"
    return beta_interval(k, n, z=z, prior=prior or BETA_PRIOR)


wilson = frac_band        # the sources call it by this name; the band it returns is the Beta one

CAT = read_table(products.require("ism_prediction_catalogue")).to_pandas()
for _c in ("snap", "gal_id"):
    CAT[_c] = CAT[_c].astype(int)
QM, _tolls = anchor_sample(CAT, rule=dict(mass_floor=MASS_FLOOR, passive_factor=PASSIVE_FACTOR, ngas_min=NGAS_MIN,
                                          nstar_min=NSTAR_MIN, dust_to_h2_min=DUST_TO_H2_MIN),
                           mass_min=MASS_MIN, z_max=Z_MAX, age_min=AGE_MIN, age_max=AGE_MAX, dusty_cut=DUSTY_CUT,
                           floor=FLOOR, he=HE, ssfr_floor=SSFR_FLOOR)
print(f"QM: {len(QM)} quenched anchors (" + ", ".join(f"{c}: -{n}" for c, n in _tolls) + ")")

# ── the peel (Q4): one label per branch row of the_split's branch pass -> "burst" (dusty QGs) / "aging" (dust-poor) ──
_pst = products.check("peel_labels")
PEEL = pd.read_csv(_pst["path"])[KEY + ["grp_peel"]].fillna({"grp_peel": ""}) if _pst["status"] != "missing" else None
if PEEL is None:
    print(f"peel_labels missing ({_pst['path']}): run projects/q4_dgr_split/the_split.ipynb with WRITE_PEEL_LABELS = true;"
          " Parts 1 and 4 (peel option) have no groups")
GK = ["burst", "aging"]
_GMAP = {PEEL_GROUPS[0]: "burst", PEEL_GROUPS[1]: "aging"}
GLAB = {"burst": PEEL_GROUPS[0], "aging": PEEL_GROUPS[1]}
GSH = dict(GLAB)
GCOL = {"burst": PEEL_COLORS[PEEL_GROUPS[0]], "aging": PEEL_COLORS[PEEL_GROUPS[1]]}
PFC = dict(GCOL)                                     # the paper colours = the peel's own

# ── the branch pass of every box (Part 1 reads the raw series R: t, q, lfd, kz) ──
B1, _BX1 = {}, []
for box in BOXES:
    st = {n: products.check(n, box=box) for n in ("anchor_histories", "critical_points")}
    if any(s["status"] == "missing" for s in st.values()):
        print(f"{box:9s} SKIPPED: " + ", ".join(f"{n} missing" for n, s in st.items() if s["status"] == "missing"))
        continue
    F, R = branch_pass(box, sample=QM, hist_file=st["anchor_histories"]["path"],
                       events=pd.read_csv(st["critical_points"]["path"]), quantities=("lfd", "kz", "lfh2", "lssfr"),
                       epochs=("jet", "sft", "x1", "qt", "anc"), drop_broken=DROP_BROKEN, verbose=False,
                       carry=["z", "age", "log_mstar", "lfd", "pop", "kz_cat"],
                       he=HE, floor=FLOOR, ssfr_floor=SSFR_FLOOR, passive_factor=PASSIVE_FACTOR, mass_floor=MASS_FLOOR,
                       tol=TOL, gate=XRAY_FGAS_MAX, jet_logmbh=JET_LOGMBH, jet_fedd=JET_FEDD, w_full=W_FULL)
    if not len(F):
        continue
    if PEEL is not None:
        F = F.merge(PEEL[PEEL["box"] == box][KEY + ["grp_peel"]], on=KEY, how="left").fillna({"grp_peel": ""})
        F["grp"] = [_GMAP.get(g, "") for g in F["grp_peel"]]
    else:
        F["grp"] = ""
    B1[box] = dict(F=F, R=R)
    _BX1.append(box)
    print(f"{box:9s} {len(F):5d} branch rows ({int(F['uniq'].sum())} galaxies): "
          + ", ".join(f"{GSH[g]} {int((F['grp'] == g).sum())}" for g in GK) + f", neither {int((F['grp'] == '').sum())}")
"""

OB_P7 = """# ── Part 5 (paper_ism_prediction_boxes Part 7) — the dusty tail: the individual galaxies behind the running medians;
#    who reaches the observed dust fractions? (rewritten on view V7's pieces) ──
#   (a) the distribution per box: percentiles of log f_dust (or f_H2) and the number / fraction at or above each P7_THR
#   (b) what the tail is: the galaxies at or above P7_TAIL against the rest of the same box, column by column
#   (c) the figure: every galaxy as a point, the tail in the box colour, the running median and the upper quantiles,
#       the observed galaxies as in view V7 (colour = A_V, arrows = upper limits)
from matplotlib.gridspec import GridSpec
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.stats import mannwhitneyu
from simbanator import obs as _obs7
from simbanator.obs import draw_observed_points
from simbanator.plotting.figures import to_plot_space, from_plot_space, draw_track
from simbanator.plotting.ism_grid import ISM_AXES, ism_track
from simbanator.selection import ism_columns, quenched_sample
from simbanator.stats import running_quantile
P7_Y         = "fdust"                # the expensive quantity looked at (fdust | fh2)
P7_THR       = [-3.5, -3.2, -3.0]     # log10 thresholds: the number / fraction of galaxies at or above each is tabulated
P7_TAIL      = -3.2                   # the "tail": log f_dust at or above this (the ALMA-C11 detections span -3.8 to -2.6, median -3.0)
P7_QUANT     = [0.84, 0.95]           # the running upper quantiles drawn with the median (same bins)
P7_BOXES     = ["cis100", "cis50", "cis25", "cis50nox"]      # tabulated (a box missing from the catalogue is skipped)
P7_FIG_BOXES = ["cis100", "cis50", "cis25"]                  # the rows of the figure
P7_XKEYS     = ["age", "ssfr"]        # the cheap observables (view V7's Sigma_e column is not drawn: no galaxy sizes)
P7_MIN_TAIL  = 5                      # a tail smaller than this is not contrasted
# paper_ism_prediction_boxes Part 0's m25 rule and its figure's mass cut (this part's own sample, as in the source)
P7_RULE      = {"mass_floor": 10.0, "passive_factor": 0.2, "ngas_min": 21, "nstar_min": 20, "dust_to_h2_min": 0.0001}
P7_MASS_MIN  = 10.25
P7_NBIN, P7_NMIN = 6, 30              # the tracks: equal-count x bins of >= P7_NMIN galaxies (Part 2's NBIN_X / NMIN_X) ...
P7_NBIN_SMALL, P7_NMIN_SMALL = 8, 3   # ... and for a box with fewer than 300 galaxies (Part 4's P4_NBIN / P4_NMIN)
P7_STYLE     = {"cis100": "#D55E00", "cis50": "#009E73", "cis25": "#0072B2", "cis50nox": "#CC79A7"}
P7_OBS_CLIM  = [0.0, 1.4]             # the colour range of the observed A_V
P7_COLS      = [["log_mstar", "log M*"], ["age", "age [Gyr]"], ["lssfr", "log sSFR"], ["lfh2", "log 1.36 M_H2/M*"],
                ["kappa_gas", "kappa_rot gas"], ["kappa_star", "kappa_rot stars"], ["z", "z"], ["central", "central"],
                ["lmgas", "log M_gas"], ["lfgas", "log M_gas/M*"], ["ngas", "N gas particles"]]

_ok7, _ = quenched_sample(CAT["mstar"], CAT["sfr"], CAT["t_H_gyr"].to_numpy(float) * 1e9, ngas=CAT["ngas"], nstar=CAT["nstar"],
                          mdust=CAT["mdust"], mh2=CAT["mh2"], **P7_RULE)
Q7 = ism_columns(CAT[_ok7], he=HE)
Q7 = Q7[Q7["log_mstar"] > P7_MASS_MIN].reset_index(drop=True)
with np.errstate(divide="ignore", invalid="ignore"):
    for _c, _r in (("fdust", "lfd7"), ("fh2", "lfh27")):
        Q7[_r] = np.log10(Q7[_c].to_numpy(float))
    Q7["lfh2"] = Q7["lfh27"]
    Q7["lssfr"] = np.log10(np.clip(Q7["ssfr"].to_numpy(float), SSFR_FLOOR, None))
    Q7["lmgas"] = np.log10(Q7["mgas"].to_numpy(float))
    Q7["lfgas"] = np.log10(Q7["fgas"].to_numpy(float))
_ys7 = dict(ISM_AXES[P7_Y])
_ycol = "lfd7" if P7_Y == "fdust" else "lfh27"
OBS7 = _obs7.ism_observations(verbose=False)
_det7 = np.log10(OBS7.loc[OBS7[_ys7["cens"]] == "det", _ys7["raw"]].dropna().to_numpy(float))
print(f"Part 5: {len(Q7)} quenched galaxies (the m25 rule, log M* > {P7_MASS_MIN:g});  observed {_ys7['short']} detections: "
      f"N = {len(_det7)}, log range {_det7.min():.2f} to {_det7.max():.2f}, median {np.median(_det7):.2f}; "
      f"the tail = log {_ys7['short']} >= {P7_TAIL:g}")

# (a) the distribution per box
_rows7 = []
for box in [b for b in P7_BOXES if (Q7["box"] == b).any()]:
    v = Q7.loc[Q7["box"] == box, _ycol].to_numpy(float)
    v = v[np.isfinite(v)]
    r = dict(population=f"{box} all", n_gal=int((Q7["box"] == box).sum()), n_finite=len(v))
    if len(v):
        for p in (50, 84, 95, 99, 100):
            r[f"p{p}"] = float(np.percentile(v, p))
        for t in P7_THR:
            r[f"n_ge_{t:g}"] = int((v >= t).sum()); r[f"frac_ge_{t:g}"] = float((v >= t).mean())
    _rows7.append(r)
TAIL = pd.DataFrame(_rows7)
print(f"\\n(a) log {_ys7['short']} per box: percentiles and the number (fraction) at or above each threshold")
print(f"  {'population':16s} {'N':>6s} {'p50':>6s} {'p84':>6s} {'p95':>6s} {'p99':>6s} {'max':>6s}  "
      + "  ".join(f"{'>= ' + f'{t:g}':>15s}" for t in P7_THR))
for _, r in TAIL.iterrows():
    if r["n_finite"] == 0:
        continue
    print(f"  {r['population']:16s} {int(r['n_gal']):6d} {r['p50']:6.2f} {r['p84']:6.2f} {r['p95']:6.2f} {r['p99']:6.2f} {r['p100']:6.2f}  "
          + "  ".join(f"{int(r[f'n_ge_{t:g}']):5d} ({100 * r[f'frac_ge_{t:g}']:5.1f} %)" for t in P7_THR))
TAIL.to_csv(os.path.join(OUT, "dusty_tail.csv"), index=False)

# (b) what the tail is: the tail against the rest of the same box, column by column (medians, Mann-Whitney p)
_crow7 = []
for box in [b for b in P7_BOXES if (Q7["box"] == b).any()]:
    g = Q7[Q7["box"] == box]
    tail, rest = g[g[_ycol] >= P7_TAIL], g[g[_ycol] < P7_TAIL]
    if len(tail) < P7_MIN_TAIL:
        print(f"\\n(b) {box}: {len(tail)} galaxies at or above log {_ys7['short']} = {P7_TAIL:g} — no contrast"); continue
    print(f"\\n(b) {box}: the dusty tail ({len(tail)}) against the rest ({len(rest)}) — medians, Mann-Whitney p")
    for col, lab in P7_COLS:
        if col not in g.columns:
            continue
        a, b_ = tail[col].astype(float).dropna(), rest[col].astype(float).dropna()
        if len(a) < 3 or len(b_) < 3:
            continue
        p = mannwhitneyu(a, b_).pvalue
        print(f"    {lab:22s} tail {np.median(a):9.3g}   rest {np.median(b_):9.3g}   p {p:8.2g}")
        _crow7.append(dict(box=box, column=col, label=lab, tail_median=float(np.median(a)), rest_median=float(np.median(b_)),
                           p_mw=float(p), n_tail=len(a), n_rest=len(b_)))
pd.DataFrame(_crow7).to_csv(os.path.join(OUT, "dusty_tail_contrast.csv"), index=False)

# (c) the figure
_figb = [b for b in P7_FIG_BOXES if (Q7["box"] == b).sum() >= 10]
CM7 = LinearSegmentedColormap.from_list("ism7", plt.get_cmap("YlGnBu")(np.linspace(0.2, 1.0, 256)))
NORM7 = Normalize(*P7_OBS_CLIM)
_cof7 = lambda v: CM7(NORM7(float(v))) if np.isfinite(v) else "white"
for _k, _spec in ISM_AXES.items():
    _r = _spec.get("obs_raw", _spec["raw"])
    if _r in OBS7:
        OBS7[f"_p_{_k}"] = to_plot_space(_spec, OBS7[_r])
_nr, _nc = len(_figb), len(P7_XKEYS)
fig = plt.figure(figsize=(4.9 * _nc + 1.6, 4.1 * _nr + 2.9))
gs = GridSpec(_nr + 1, _nc, height_ratios=[1.0] * _nr + [0.46], hspace=0.10, wspace=0.08, figure=fig)
axes = [[fig.add_subplot(gs[i, j]) for j in range(_nc)] for i in range(_nr)]
_tag = 0
for i, box in enumerate(_figb):
    g, col = Q7[Q7["box"] == box], P7_STYLE.get(box, "k")
    nb, nm = (P7_NBIN, P7_NMIN) if len(g) >= 300 else (P7_NBIN_SMALL, P7_NMIN_SMALL)
    for j, xk in enumerate(P7_XKEYS):
        ax, xs = axes[i][j], ISM_AXES[xk]
        ax.set_xscale("log" if xs["log"] else "linear"); ax.set_yscale("log" if _ys7["log"] else "linear")
        ax.set_xlim(*xs["lim"]); ax.set_ylim(*_ys7["lim"])
        x_raw, y_raw = g[xs["raw"]].to_numpy(float), g[_ys7["raw"]].to_numpy(float)
        ok = np.isfinite(to_plot_space(xs, x_raw)) & np.isfinite(to_plot_space(_ys7, y_raw))
        okt = ok & (g[_ycol].to_numpy(float) >= P7_TAIL)
        ax.scatter(x_raw[ok], y_raw[ok], s=5, c="0.72", alpha=0.45, lw=0, zorder=1, rasterized=True)
        ax.scatter(x_raw[okt], y_raw[okt], s=9, c=col, alpha=0.75, lw=0, zorder=2, rasterized=True)
        tr, xp, yp = ism_track(g, xs, _ys7, nbins=nb, nmin=nm, nmin_small=nm, nboot=200, seed=SEED)
        if len(tr):
            draw_track(ax, tr, xs, _ys7, col, lw=2.8, band=False, zorder=4)
        for q, ls in zip(P7_QUANT, [(0, (4.0, 1.6)), (0, (1.5, 1.2))]):
            tq = running_quantile(xp, yp, q, nbins=nb, nmin=nm)
            if len(tq):
                ax.plot(from_plot_space(xs, tq["x"]), from_plot_space(_ys7, tq["y"]), color=col, lw=1.6, ls=ls, zorder=3,
                        path_effects=[withStroke(linewidth=3.0, foreground="white")])
        ax.axhline(10 ** P7_TAIL if _ys7["log"] else P7_TAIL, color="0.3", lw=0.8, ls=":", zorder=0)
        draw_observed_points(ax, OBS7, f"_p_{xk}", f"_p_{P7_Y}", to_x=lambda v, s=xs: from_plot_space(s, v),
                             to_y=lambda v: from_plot_space(_ys7, v), color_of=lambda r: _cof7(r.get("av", np.nan)),
                             xcens=xs.get("cens"), ycens=_ys7.get("cens"))
        ax.text(0.03, 0.97, f"{BOX_LABEL.get(box, box)}: N = {int(ok.sum())}, {int(okt.sum())} "
                f"({100 * okt.sum() / max(int(ok.sum()), 1):.0f} %) at or above log {_ys7['short']} = {P7_TAIL:g}",
                transform=ax.transAxes, fontsize=8.3, color="0.25", ha="left", va="top", zorder=9)
        ax.set_xlabel(xs["label"] if i == _nr - 1 else "", fontsize=12); ax.set_ylabel(_ys7["label"] if j == 0 else "", fontsize=12)
        ax.tick_params(direction="in", top=True, right=True, which="both", labelsize=10, labelbottom=(i == _nr - 1), labelleft=(j == 0))
        for axis, spec in ((ax.yaxis, _ys7), (ax.xaxis, xs)):
            if spec["log"] and spec["lim"][0] >= 0.1 and spec["lim"][1] < 1e4:
                axis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
        ax.set_title(f"({'abcdefghijkl'[_tag]})", loc="left", fontsize=10.5, pad=6); _tag += 1
sm = plt.cm.ScalarMappable(cmap=CM7, norm=NORM7); sm.set_array([])
cb = fig.colorbar(sm, ax=[a for row in axes for a in row], pad=0.012, extend="max", fraction=0.02, aspect=40)
cb.set_label(ISM_AXES["av"]["label"] + " of the observed galaxies", fontsize=12)
lax = fig.add_subplot(gs[_nr, :]); lax.axis("off")
_h = [(Line2D([], [], marker="o", ls="", ms=4, mfc="0.72", mec="none"), "every quenched galaxy under the cuts (one point per galaxy)"),
      (Line2D([], [], marker="o", ls="", ms=5, mfc="0.3", mec="none"), f"the dusty tail: log {_ys7['short']} >= {P7_TAIL:g} (box colour)"),
      (Line2D([], [], color="0.3", lw=2.8), "running median (view V7's track)"),
      (Line2D([], [], color="0.3", lw=1.6, ls=(0, (4.0, 1.6))), f"running {100 * P7_QUANT[0]:.0f}th percentile (same bins)"),
      (Line2D([], [], color="0.3", lw=1.6, ls=(0, (1.5, 1.2))), f"running {100 * P7_QUANT[1]:.0f}th percentile"),
      (Line2D([], [], color="0.3", lw=0.8, ls=":"), f"log {_ys7['short']} = {P7_TAIL:g}")]
lax.legend([a for a, _ in _h], [b for _, b in _h], loc="upper left", ncol=2, frameon=False, fontsize=9, handlelength=2.2)
paper_save(fig, "dusty_tail")
plt.show()
"""

OB_P8 = """# ── Part 6 (residual_dust_quenching Part 7, mined) — the ISM concentration across the critical stages ──
# R20/R80 (overall) and R20/R50 (inner) of dust, H2, HI and stars from the particle profiles (the dust_profiles product:
# exact percentile radii per galaxy and stage), whole sample, median and 25-75 % per stage. Both ratios are < 1; smaller =
# more concentrated. A concentration is a ratio of radii of ONE component, not a size; the R50 tracks of the source and
# R50_dust / R50_star are not ported (sizes), nor its quenching-clock view (it needed the source's own records).
P8_SIM   = "cis100"
P8_COMPS = [["dust", "dust"], ["H2", "H_2"], ["HI", "HI"], ["star", "\\\\star"]]
P8_NMIN  = 3              # a stage needs this many galaxies with a finite ratio
P8_STEM  = "ism_concentration"
_st8 = products.check("dust_profiles", sim=P8_SIM, kind="dust_profiles")
if _st8["status"] == "missing":
    print(f"Part 6: {_st8['path']} missing — the profiles job (projects/pipeline/jobs/build_profiles_job.py) builds it. Skipped.")
else:
    if _st8["status"] != "ok":
        print(f"Part 6: dust_profiles is {_st8['status'].upper()} ({_st8.get('why', '')}) — the product predates the h2_recipe "
              f"fix and/or the face-on frame fix; the concentrations are drawn from it anyway, rebuild it to trust them")
    import h5py
    with h5py.File(_st8["path"], "r") as _f:
        DP_STAGES = list(_f.attrs["stages"].split(","))
        DP = {k: _f[k][:] for k in _f.keys() if k != "rmid" and not k.startswith("sigma_")}
    _have = all(f"R{p}_{c}" in DP for c, _ in P8_COMPS for p in (20, 50, 80))
    if not _have:
        print("Part 6: the product carries no R20 / R80 (an older build) — rebuild it with the concentration columns. Skipped.")
    else:
        C8 = {}
        with np.errstate(all="ignore"):
            for c, _ in P8_COMPS:
                C8[("2080", c)] = np.where(DP[f"R80_{c}"] > 0, DP[f"R20_{c}"] / DP[f"R80_{c}"], np.nan)
                C8[("2050", c)] = np.where(DP[f"R50_{c}"] > 0, DP[f"R20_{c}"] / DP[f"R50_{c}"], np.nan)
        xs8 = np.arange(len(DP_STAGES))
        fig, AX = plt.subplots(2, len(P8_COMPS), figsize=(4.2 * len(P8_COMPS), 7.6), sharex=True, sharey="row", squeeze=False)
        _rows8 = []
        for i, (kind, lab) in enumerate((("2080", "R_{20}/R_{80}"), ("2050", "R_{20}/R_{50}"))):
            for j, (c, sym) in enumerate(P8_COMPS):
                A = C8[(kind, c)]
                med, lo, hi = [], [], []
                for k, stg in enumerate(DP_STAGES):
                    v = A[:, k][np.isfinite(A[:, k])]
                    if len(v) < P8_NMIN:
                        med.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
                    med.append(np.median(v)); lo.append(np.percentile(v, 25)); hi.append(np.percentile(v, 75))
                    _rows8.append(dict(ratio=kind, comp=c, stage=stg, n=len(v), median=med[-1], p25=lo[-1], p75=hi[-1]))
                ax = AX[i, j]
                ax.plot(xs8, med, "-o", color="0.15", lw=2.0, ms=5)
                ax.fill_between(xs8, lo, hi, color="0.5", alpha=0.2, lw=0)
                ax.set_xticks(xs8); ax.set_xticklabels(DP_STAGES, rotation=30, ha="right", fontsize=9)
                if j == 0:
                    ax.set_ylabel(rf"${lab}$")
                if i == 0:
                    ax.set_title(rf"${sym}$" if c in ("H2", "star") else c, fontsize=12)
                ax.grid(alpha=0.2, lw=0.5)
        fig.tight_layout()
        paper_save(fig, P8_STEM)
        plt.show()
        R8 = pd.DataFrame(_rows8)
        R8.to_csv(os.path.join(OUT, f"{P8_STEM}.csv"), index=False)
        print(f"Part 6: {len(DP['gid'])} galaxies of {P8_SIM}, stages {DP_STAGES};  the medians -> {os.path.join(OUT, P8_STEM + '.csv')}")
        print(R8.pivot_table(index=["ratio", "comp"], columns="stage", values="median").round(3).to_string())
"""

# starburst Part 9: the size warning (the mass-size residual from r_half_star) goes
OB_P9_EDITS = [
    ('        _C9["lre9"] = np.log10(np.where(_C9["r_half_star"].to_numpy(float) > 0,\n'
     '                                        _C9["r_half_star"].to_numpy(float), np.nan))\n', ""),
    ("# WHAT IS NOT A SUBSTITUTE: the stellar size.  The mass-size residual is uncorrelated with kappa_* (rho 0.05)\n"
     "# and runs the OTHER way — the COMPACT quenched galaxies are the dusty ones — so \"extended = disky\" would\n"
     "# select the opposite population.  The cell prints that too, as a warning rather than an option.\n", ""),
]


def _p9_size_block():
    """starburst Part 9's mass-size block (the `with` that builds dre9 + its printout), up to the figure: removed."""
    L = src("sba", 31).split("\n")
    a = [k for k, l in enumerate(L) if "_mb9 = pd.cut(" in l]
    b = [k for k, l in enumerate(L) if l.strip().startswith("# ── the figure")]
    assert len(a) == 1 and len(b) == 1 and L[a[0] - 1].strip().startswith("with np.errstate"), "Part 9 size block moved"
    return ("sba", 31, "\n".join(L[a[0] - 1:b[0]]), "")


def observer():
    edits = ([("sba", 15, 'P4_NDRAW  = int(os.environ.get("BA_NDRAW", "2000"))', "P4_NDRAW  = 2000")]
             + [("sba", 31, o, n) for o, n in OB_P9_EDITS]
             + [_p9_size_block()]
             + [("sba", 30, "**What is *not* a substitute: the stellar size.** The mass–size residual is uncorrelated with "
                 "$\\kappa_\\star$\n($\\rho = +0.05$) and runs the *other* way — $P(\\rm dusty)$ is 13 % for the compact half of "
                 "the quenched\npopulation against 3 % for the extended one — so \"extended = disky\" would select the "
                 "opposite galaxies. The\ncell prints that as a warning rather than offering it as an option.\n\n", "")]
             + [("sba", 55, "PF7C_CUTS = sorted(set(list(PF7_BT) + [PF7B_BT]))     # the B/T cuts in play, marked on every panel",
                 "PF7C_CUTS = sorted(set(list(PF7_BT) + list(PF7B_EDGES)))     # the B/T cuts in play, marked on every panel:\n"
                 "                             # Part 16's PF7_BT and Part 16b's class edges (was PF7B_BT, defined nowhere)"),
                ("sba", 61, 'PF10_KS   = str(output_dir(PF10_BOX, "ks_tracks_pt", "ks_tracks.fits"))',
                 'PF10_KS   = str(products.path("ks_tracks", sim=PF10_BOX))          # the registry\'s ks_tracks (ks_tracks_pt/)')])
    edits += [("sba", 14, "## Part 4 — the observer's question", "## Part 1 (starburst_vs_aging Part 4) — the observer's question"),
              ("sba", 30, "## Part 9 — the observer's forecast", "## Part 2 (starburst_vs_aging Part 9) — the observer's forecast"),
              ("sba", 50, "## Part 16 — paper figure 7", "## Part 3 (starburst_vs_aging Part 16) — paper figure 7"),
              ("sba", 52, "## Part 16b — paper figure 7b", "## Part 3b (starburst_vs_aging Part 16b) — paper figure 7b"),
              ("sba", 54, "## Part 16c — where does", "## Part 3c (starburst_vs_aging Part 16c) — where does"),
              ("sba", 54, "with the B/T relabelling", "(fixed 2026-12-01: the cuts marked are Part 16's and Part 16b's class edges) with the B/T relabelling"),
              ("sba", 60, "## Part 19 — paper figure 10", "## Part 4 (starburst_vs_aging Part 19) — paper figure 10")]
    spec = [("md", OB_INTRO), ("code", None), ("code", OB_SETUP),
            ("knobs", "sba", 14, 15, "observer"),
            ("knobs", "sba", 30, 31, "observer"),
            ("knobs", "sba", 50, 55, "observer"),
            ("knobs", "sba", 60, 61, "observer"),
            ("md", "## Part 5 (paper_ism_prediction_boxes Part 7) — the dusty tail: does any quenched galaxy reach the observed "
                   "dust fractions, or does the running median hide them?\n\nEvery ISM-grid track is a running *median*: a "
                   "population whose typical quenched galaxy holds $M_{\\rm dust}/M_\\star \\sim 10^{-4.7}$ draws a track 1.6 dex "
                   "under the ALMA-C11 detections even when a minority of its galaxies sits right on them. This part looks at "
                   "the galaxies themselves: **(a)** per box, the percentiles of $\\log M_{\\rm dust}/M_\\star$ and the number "
                   "at or above each of `P7_THR`; **(b)** the tail ($\\geq$ `P7_TAIL`) against the rest of its box, column by "
                   "column; **(c)** the $M_{\\rm dust}/M_\\star$ row of the ISM grid with every galaxy as a point, the tail in "
                   "the box colour, the running median with the 84th / 95th percentiles, and the observed points. `P7_Y = "
                   "\"fh2\"` does the same for the H$_2$ fraction. Its own sample, as in the source: the m25 rule of "
                   "paper_ism_prediction_boxes Part 0 (`P7_RULE`) above `P7_MASS_MIN`, every anchor."),
            ("code", OB_P7),
            ("md", "## Part 6 (residual_dust_quenching Part 7, mined) — the ISM concentration across the critical stages\n\n"
                   "Where the ISM sits relative to itself: $R_{20}/R_{80}$ and $R_{20}/R_{50}$ of dust, H$_2$, HI and stars "
                   "from the particle profiles (the `dust_profiles` product of `build_profiles_job.py`: the m100 z = 0 "
                   "sample of residual_dust, its stages from the SF peak to z = 0), whole sample per stage. The product's "
                   "status is printed: the June build predates the H$_2$-recipe and face-on-frame fixes."),
            ("code", OB_P8)]
    return spec, edits, OB_KNOBS


# ════════════════════════════════════════ box_comparison.ipynb ════════════════════════════════════════
BX_KNOBS = """# ── the knobs of this notebook (moved to params.toml [box_comparison] by the builder) ──
SIMS = ["cis25", "cis100"]
# same snap <-> z mapping in both boxes
ANCHORS = [134, 105]
# selection
LOGM_MIN = 10.0
NSTAR_MIN = 20
MASS_BINS = [[10.0, 10.4], [10.4, 10.8], [10.8, 11.6]]
# quenched: sSFR <  0.2 / t_H(z)
PASSIVE_FACTOR = 0.2
# SF:       sSFR >= 0.5 / t_H(z)   (between the two = green valley, dropped)
SF_FACTOR = 0.5
# satellites carry part of the environment difference between boxes
CENTRALS_ONLY = False
SEED = 42
# cosmic-variance jackknife: box divided into N_JK_SIDE^3 sub-volumes
N_JK_SIDE = 2
# cis100 divided into N_CV_SIDE^3 sub-volumes of exactly the cis25 box size (100/25 = 4 per side): their scatter measures the
# cosmic variance of a 25 Mpc/h volume directly (Part 1c)
N_CV_SIDE = 4
# minimum gravitational softening, Plummer-equivalent [comoving kpc/h] (Dave+19); forces are Newtonian only beyond ~2.8 eps
EPS_MIN_CKPC_H = {"cis25": 0.25, "cis100": 0.5}
# measurement: the RT apertures [physical kpc]
APERTURES_KPC = [1.0, 3.162, 10.0, 31.62]
# False: all stars in the 100 kpc reduced aperture (same in both boxes)
STAR_MEMBER_ONLY = False
# Okabe-Ito, CVD-safe
COLORS = {"cis25": "#0072B2", "cis100": "#D55E00"}
BOXLAB = {"cis25": "cis25 (m25n512)", "cis100": "cis100 (m100n1024)"}
CLASSES = ["Q", "SF"]
CLSLAB = {"Q": "quenched", "SF": "star-forming"}
"""

BX_SETUP = """# ── Part 0 — configuration (the knobs: params.toml [box_comparison]) ──
from simbanator.io import params
globals().update(params.load("q5_observable", "box_comparison"))
import os, json, warnings
import numpy as np
import h5py
import matplotlib.pyplot as plt
from astropy.table import Table
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u
from simbanator.io import catalogs, output_dir, products
from simbanator.particles.profiles import annulus_surface_densities
from simbanator.stats import jackknife

MASS_BINS = [tuple(b) for b in MASS_BINS]
sim_prefix = catalogs.file_prefix          # m25n512 / m100n1024 (config/simulations.json)
caesar_file = catalogs.catalog_path


def eps_pkpc(sim, snap):
    '''Minimum softening in physical kpc at the snapshot (uses META from Part 1).'''
    m = META[(sim, snap)]
    return catalogs.softening_pkpc(EPS_MIN_CKPC_H[sim], m['h'], m['a'])


ANNULI_KPC = np.logspace(np.log10(0.5), np.log10(30.0), 11)   # physical kpc, face-on

# the products (boxcomp_*.fits / .hdf5) stay where the pipeline's boxcomp_plan reads them; the figures go to Q5
OUTDIR = str(output_dir('box_resolution'))
FIGDIR = str(output_dir('box_resolution', 'q5_observable', 'box_comparison'))
os.makedirs(FIGDIR, exist_ok=True)


def reduced_path(sim, snap, gx):
    return str(products.path('reduced_particles', sim=sim, snap=int(snap), gal=int(gx), prefix=sim_prefix(sim)))


def bin_label(lo, hi):
    return f'{lo:g}-{hi:g}'
"""

BX_P2 = """## Part 2 — the extraction plan: `projects/pipeline/boxcomp_plan.ipynb`

The capped random subsample per (box, anchor, class, mass bin) and the SLURM plans for the reduced particle files moved to
the pipeline (a producer). Run order: Part 1 here (`boxcomp_sample.fits`) -> `projects/pipeline/boxcomp_plan.ipynb`
(`boxcomp_extract_sample.fits` + the plans) -> **cluster** `sbatch projects/pipeline/jobs/submit_reduced_particles.sh
<plan>` (from the repository root) -> Parts 3-4 here.
"""

BX_P2_READ = """# ── Part 2 (read) — the extraction subsample written by projects/pipeline/boxcomp_plan.ipynb ──
EXTRACT = Table.read(f"{OUTDIR}/boxcomp_extract_sample.fits")
EXTRACT.convert_bytestring_to_unicode()
print(f"{len(EXTRACT)} galaxies in the extraction subsample ({OUTDIR}/boxcomp_extract_sample.fits)")
"""

BX_INTRO_NOTE = """

**Restructure (2026-12-01, Q5 `box_comparison`).** Parts 0, 1, 1b, 1c, 3, 4, 4b, 4c of box_resolution_comparison; Part 2
(the extraction plan) is `projects/pipeline/boxcomp_plan.ipynb` and this notebook reads its `boxcomp_extract_sample.fits`.
Part 3 measures face-on with `pos @ evecs` (the stored axes are the COLUMNS of `evecs`): the earlier measurement used
`pos @ evecs.T`, the wrong plane, so **re-run Part 3** (and Part 4) on the cluster before reading the profiles. Knobs in
`params.toml [box_comparison]`; figures in `output/box_resolution/q5_observable/box_comparison/`, the tables where they
were (`output/box_resolution/boxcomp_*`)."""


def box_comparison():
    edits = [("box", 0, "Runs on the cluster (`pd39` kernel). Created 2026-08-05.",
              "Runs on the cluster (`pd39` kernel). Created 2026-08-05." + BX_INTRO_NOTE),
             ("box", 8, "Face-on (stellar principal frame from the reduced file's `evecs`)",
              "**Re-run on the cluster** (the earlier run used `pos @ evecs.T`, the wrong face-on plane). Face-on (stellar "
              "principal frame from the reduced file's `evecs`)")]
    spec = [("knobs", "box", 0, 0, "box_comparison"), ("code", None), ("code", BX_SETUP),
            ("knobs", "box", 2, 5, "box_comparison"),
            ("md", BX_P2), ("code", BX_P2_READ),
            ("knobs", "box", 8, 14, "box_comparison")]
    return spec, edits, BX_KNOBS


# ════════════════════════════════════════ number_counts.ipynb ════════════════════════════════════════
NC_INTRO = """# Q5 — from the simulation to the observables: dusty-quiescent abundances, sub-mm counts, the CO–AGN test

residual_dust_quenching Part VII (§10), mined whole before that notebook is archived: the only number-count prediction
in the repository. Catalogue-level, m100 (`SIM_NAME`), every snapshot from `START_SNAP` back to `END_SNAP`; runs on the
cluster (the census reads one caesar catalogue per snapshot, then caches `dq_census_allsnaps.hdf5` under
`output/<SIM_NAME>/caesar_sfh/`, where the old notebook left it — the cache is reused).

- **§10a / 10b** — the full-box quiescent census, the comoving abundances of dusty quiescent galaxies, the sub-mm fluxes
  (an optically thin modified blackbody) and the counts $N(>S)$ per deg$^2$.
- **§10c** — the quiescent-galaxy grid at `Z_TARGET` (dust, gas and depletion time against $M_\\star$, age, sSFR), the
  depletion times, the group-environment medians across redshift + the FITS export for collaborators.
- **§10d** — is the molecular gas connected to the AGN in quiescent group galaxies (the observational analogue test) +
  export.
- **§10e** — is the $z \\approx 0.3$ jet phase steady (AGN-regime persistence around `SNAP_O`), the §10d panel with the
  integrated and the persistent AGN flags + export.

**What changed against the source** (2026-12-01): the cells are the source's, their knobs in `params.toml
[number_counts]`; the bootstrap the source's §0 gave them (`sim`, `COSMO`, the snapshot range, `MASS_FLOOR`,
`PASSIVE_FACTOR`, `EPS_R`, `_wilson`, `figpath`, `TABLEDIR`) is the setup cell; figures and tables go to
`output/box_resolution/q5_observable/number_counts/` (not `output/<sim>/plots/residual_dust/06_observables`). The AGN
classes of §10d / §10e are the instantaneous Eddington / luminosity / jet-mode states at the snapshot — not the rejected
coupling classes.
"""

NC_KNOBS = """# ── the knobs of this notebook (moved to params.toml [number_counts] by the builder) ──
SIM_NAME = "cis100"
# Mpc/h, used for sanity only
BOX = 100
# z ~ 0 end of the snapshot axis (snap 151 == z = 0; 150 ~ z < 0.01) and z ~ 4.8 start
START_SNAP = 150
END_SNAP = 44
# log10(M*/Msun) floor of the census
MASS_FLOOR = 9.5
# passive if sSFR < PASSIVE_FACTOR / t_H
PASSIVE_FACTOR = 0.2
# snapshot numbers known to be truncated / corrupt (grows at runtime)
CORRUPT_SNAPS = []
# radiative / feedback efficiency for the AGN energy proxy
EPS_R = 0.1
"""

NC_SETUP = """# ── setup: what residual_dust's §0 gave Part VII (the knobs: params.toml [number_counts]) ──
from simbanator.io import params
globals().update(params.load("q5_observable", "number_counts"))
import os
import numpy as np
import h5py
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy import units as u
from astropy import constants as const
from astropy.cosmology import Planck15 as COSMO   # matches the repo's quenching batch
from scipy.stats import spearmanr, fisher_exact
from simbanator.io import output_dir
from simbanator.io.simba import Simulation

sim = Simulation(SIM_NAME)
CORRUPT_SNAPS = set(int(s) for s in CORRUPT_SNAPS)
SFHDIR = str(output_dir(SIM_NAME, "caesar_sfh"))          # the census cache (dq_census_allsnaps.hdf5) lives here
OUT = str(output_dir("box_resolution", "q5_observable", "number_counts"))
TABLEDIR = os.path.join(OUT, "tables")
os.makedirs(TABLEDIR, exist_ok=True)


def figpath(name):
    \"\"\"Where a figure of this notebook goes.\"\"\"
    return os.path.join(OUT, os.path.basename(name))


def _wilson(k, n, zc=1.0):
    \"\"\"Wilson score interval for a binomial fraction (zc=1 -> ~68% band), the bounds clamped to bracket p.\"\"\"
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n; d = 1 + zc**2 / n
    centre = (p + zc**2 / (2 * n)) / d
    half = (zc / d) * np.sqrt(p * (1 - p) / n + zc**2 / (4 * n**2))
    return p, min(max(centre - half, 0.0), p), max(min(centre + half, 1.0), p)


print(f"{SIM_NAME}: snapshots {START_SNAP} -> {END_SNAP}, census cache in {SFHDIR}, output -> {OUT}")
"""


def number_counts():
    # §10d(a) re-sets the font sizes of §10c for its own figures: they stay in its code (the later cells use them)
    spec = [("md", NC_INTRO), ("code", None), ("code", NC_SETUP),
            ("knobs", "rdq", 150, 161, "number_counts"),
            ("knobs_code", src("rdq", 162), "number_counts", {"FS_LAB", "FS_TICK", "FS_LEG"}),
            ("knobs", "rdq", 163, 170, "number_counts")]
    return spec, [], NC_KNOBS


# ════════════════════════════════════════ analogues_almac11.ipynb ════════════════════════════════════════
A11_PARTS_NOTE = """**In Q5** (restructure 2026-12-01, `projects/q5_observable/analogues_almac11.ipynb`): Part 0 (config + resolvers) and
Part 1 (the observed side), with **analogues_specphot_cis100's CEERS observed side merged in** (the CIGALE best models and
the observed photometry of 719 and 2962; the process map's a100 -> almac11). Parts 2, 4, 5 and 6 were deleted by the user;
Parts 3 and 7-9 (attenuation) are Q6. The other parts of analogues_specphot_cis100 are covered by this unified notebook's
CEERS rows. Knobs in `params.toml [analogues_almac11]`.

"""

A11_KNOBS = """# ── the knobs of this notebook (moved to params.toml [analogues_almac11] by the builder) ──
# -> staged CIGALE observations.fits for the ALMA-C11 sample (optional; None = the CSV's best-model fluxes only)
OBS_PHOT_HOOK = None
ARMS = ["dust_on", "dust_off", "nenkova_i90", "nenkova_i60", "nenkova_i30"]
COL = {"no_AGN": "tab:blue", "AGN": "tab:orange", "obs": "k", "nenkova_i90": "#b30000", "nenkova_i60": "#e34a33", "nenkova_i30": "#fc8d59"}
# the CEERS targets' CIGALE fiducial outputs (analogues_specphot_cis100 Part 0: OBS_DIR, TARGETS[...]['best_model' / 'obs_id'])
CEERS_OBS_DIR = "obs_data/pilot_specphot_cigale_chab"
CEERS_FILES = {"719": ["719_best_model.fits", "719"], "2962": ["2962_best_model.fits", "2962"]}
"""

A11_CEERS = """# ── Part 1b — the CEERS observed side (analogues_specphot_cis100 Part 1, merged): CIGALE best model + photometry ──
# best_model.fits: wavelength [nm, observed frame], Fnu [mJy]; the galaxy-only curve removes the SKIRTOR AGN components
# (obs.analogues.observed_sed); observations.fits: the fitted bands with errors (CEERS_BANDS pivots).
from simbanator.obs.analogues import observed_sed, CEERS_BANDS
_cdir = os.path.join(HOME, CEERS_OBS_DIR)
for tid, (bm, oid) in CEERS_FILES.items():
    _bm, _ob = os.path.join(_cdir, bm), os.path.join(_cdir, "observations.fits")
    if tid not in TARGETS or not (os.path.exists(_bm) and os.path.exists(_ob)):
        print(f"{tid}: {_bm} / observations.fits not found — CEERS observed side skipped"); continue
    o = observed_sed(best_model=_bm, observations=_ob, obs_id=oid, bands=CEERS_BANDS)
    OBS[tid] = dict(wl=o["phot_wl"], fnu=o["phot_f"], err=o["phot_e"],
                    model_wl=o["model_wl"], model_tot=o["model_tot"], model_gal=o["model_gal"])
    print(f"{tid}: best-model {o['model_wl'].size} pts, photometry {o['phot_wl'].size} bands "
          f"({o['phot_wl'].min():.2f}-{o['phot_wl'].max():.1f} um)")
print(f"observed side ready for {len(OBS)} of {len(TARGETS)} targets")
"""


def analogues():
    edits = [cut_edit("a11", 0, "**Parts**: 1 observed side", "**Science questions**", A11_PARTS_NOTE.rstrip("\n") + "\n"),
             ("a11", 1, "# ── Part 0 · config + resolvers ──────────────────────────────────────────────\n",
              "# ── Part 0 · config + resolvers (the knobs: params.toml [analogues_almac11]) ──────────────────\n"
              "from simbanator.io import params\n"
              "globals().update(params.load(\"q5_observable\", \"analogues_almac11\"))\n"),
             ("a11", 1, "from hyperion.model import ModelOutput\n", ""),
             ("a11", 1, "ARMS = ('dust_on', 'dust_off', 'nenkova_i90', 'nenkova_i60', 'nenkova_i30')\n"
                        "COL = {'no_AGN': 'tab:blue', 'AGN': 'tab:orange', 'obs': 'k',\n"
                        "       'nenkova_i90': '#b30000', 'nenkova_i60': '#e34a33', 'nenkova_i30': '#fc8d59'}\n",
              "# ARMS, COL: params.toml [analogues_almac11]\n"),
             ("a11", 1, "OBS_PHOT_HOOK = None   # -> staged CIGALE observations.fits for the ALMA-C11 sample (optional)\n",
              "# OBS_PHOT_HOOK: params.toml [analogues_almac11]\n"),
             ("a11", 3, "        continue                       # CEERS: observed side lives in the cis100 notebook",
              "        continue                       # CEERS: Part 1b below (merged from the cis100 notebook)")]
    spec = [("knobs", "a11", 0, 0, "analogues_almac11"), ("code", None),
            ("knobs", "a11", 1, 3, "analogues_almac11"),
            ("code", A11_CEERS)]
    return spec, edits, A11_KNOBS


# ════════════════════════════════════════ assembly ════════════════════════════════════════
README = """# q5_observable — an observable that makes the Q4 classification

Q5: is there a quantity an observer can measure — the gas kinematics, the stellar morphology, a surface density — that
separates the dusty from the dust-poor quenched galaxies of Q4 without measuring the dust, and what would a survey find?
Knobs in `params.toml` (one section per notebook). Built by `tools/restructure/build_q5.py` (2026-12-01: the process
map's proposed verdicts for Q5, accepted by the user).

| notebook | was | reads | writes |
|---|---|---|---|
| `kinematic_selection.ipynb` | dusty_qgs_kappa_selection Part 2 (+ noxray Part 4 merged), agn_states Part 34, noxray Parts 5, 5b | `ism_prediction_catalogue`; Part 4: cis25 `reduced_particles` | `output/box_resolution/q5_observable/kinematic_selection/` |
| `observer.ipynb` | starburst_vs_aging Parts 4, 9, 16, 16b, 16c (fixed), 19; paper_ism_prediction Part 7 (rewritten); residual_dust Part 7 (mined: the concentrations) | `ism_prediction_catalogue`, `anchor_histories`, `critical_points`, `peel_labels`, `ks_tracks` (cis25), `dust_profiles` (cis100) | `.../q5_observable/observer/` |
| `box_comparison.ipynb` | box_resolution_comparison Parts 0, 1, 1b, 1c, 3, 4, 4b, 4c | caesar catalogues (cis25, cis100), `boxcomp_extract_sample.fits`, the reduced files | `boxcomp_sample.fits` (read by `projects/pipeline/boxcomp_plan.ipynb`), `boxcomp_*` tables, figures in `.../q5_observable/box_comparison/` |
| `number_counts.ipynb` | residual_dust VII (§10a-§10e, mined whole) | caesar catalogues (m100, every snapshot), the census cache `dq_census_allsnaps.hdf5` | `.../q5_observable/number_counts/` (+ `tables/`) |
| `analogues_almac11.ipynb` | analogues_specphot_almac11 Parts 0-1 + analogues_specphot_cis100 Part 1 (CEERS observed side, merged) | the ALMA-C11 CSV, `almac11_specphot/` (selection, union, source map), the CEERS CIGALE outputs | — (the observed side, for Q6's attenuation parts) |

## Run order

1. `kinematic_selection` (anywhere the catalogue cache is; Part 4 only on the cluster, where the m25 reduced files are).
2. `observer`: the shared products (projects/pipeline) and `peel_labels` (projects/q4_dgr_split/the_split.ipynb with
   `WRITE_PEEL_LABELS = true`); Part 4 needs `ks_tracks` (cis25), Part 6 the `dust_profiles` product (stale: the June
   build predates the H2-recipe and face-on-frame fixes - rebuild with `build_profiles_job.py` to trust it).
3. `box_comparison`: **cluster** Part 1 -> `projects/pipeline/boxcomp_plan.ipynb` -> **cluster**
   `sbatch projects/pipeline/jobs/submit_reduced_particles.sh <plan>` -> **cluster** Parts 3-4 (Part 3 must be RE-RUN:
   the earlier measurement used the wrong face-on plane).
4. `number_counts`: **cluster** (the census cache is reused when present).
5. `analogues_almac11`: the cluster (the selection tables and the source map are there). Part 1b (the CEERS observed
   side) needs the Chabrier CIGALE run staged at `obs_data/pilot_specphot_cigale_chab/` (`CEERS_OBS_DIR`): it is NOT on the
   cluster (2026-12-01); the local copy is `first_spectral_analysis/pilot_specphot/cigale_ppxfprior_agn_chab/out/`
   (`719_best_model.fits`, `2962_best_model.fits`, `observations.fits`). Until then the part says so and skips.

## Not ported / changed (the user's rules of 2026-12-01)

- No galaxy size as an observable: noxray Part 4's Sigma_e / R_e rules and plane, starburst Part 9's mass-size warning,
  residual_dust Part 7's R50 tracks.
- No rejected division: agn Part 34's block (e) (Part 22's dose x geometry), ism Part 7's AGN-state / coupling-class
  populations; residual_dust Part 7's fast / slow split (D4: no default split).
- Deleted by the user: almac11 Parts 2, 4, 5, 6; agn Parts 26, 27.
"""


def assemble(spec, edits, section):
    knobs, real = [], []
    for piece in spec:
        if piece[0] == "knobs_code":
            s, kn, _ = extract_knobs(piece[1], piece[2], exclude=set(NOT_KNOBS) | set(piece[3] if len(piece) > 3 else ()))
            knobs += kn
            real.append(("code", s))
        else:
            real.append(piece)
    nb, kn2, kept = build(real, NBS, edits=edits)
    return nb, knobs + kn2.get(section, []), kept.get(section, [])


def main():
    sections = {}
    for name, fn in (("kinematic_selection", kinematic), ("observer", observer), ("box_comparison", box_comparison),
                     ("number_counts", number_counts), ("analogues_almac11", analogues)):
        spec, edits, knob_text = fn()
        knobs_src, kn0, _ = extract_knobs(knob_text, name)
        spec = [("code", knobs_src) if (p[0] == "code" and p[1] is None) else p for p in spec]
        nb, kn, kept = assemble(spec, edits, name)
        allkn, kn, first = kn0 + kn, [], {}
        for k, v, com in allkn:
            if k in first:                                  # the same knob set again in a later cell: one entry if equal
                assert first[k] == v, f"[{name}] knob {k} set to {first[k]!r} and to {v!r}"
                continue
            first[k] = v
            kn.append((k, v, com))
        sections[name] = kn
        save(nb, OUT / f"{name}.ipynb")
        print(f"{name}: {len(nb['cells'])} cells; [{name}] {len(kn)} knobs" + (f"; kept in the code: {sorted(set(kept))}" if kept else ""))
    write_params(OUT / "params.toml", sections, header=(
        "# Knobs of the Q5 notebooks (G8): each notebook reads its own section (simbanator.io.params.load). Values carried\n"
        "# over from the source notebooks on 2026-12-01; tune them here, never in the cells. TOML has no null: \"None\" = None."))
    (OUT / "README.md").write_text(README)


if __name__ == "__main__":
    main()
