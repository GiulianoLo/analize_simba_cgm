"""Step 7, Q6 (projects/q6_radial_av): do redder centres mean a higher DGR and a specific evolutionary path (2026-12-01).

    python tools/restructure/build_q6.py     # writes projects/q6_radial_av/*.ipynb + params.toml + README.md

User decisions 2026-12-01: the AGN coupling classes and the X-ray classes are REMOVED, the Q4 peel replaces them
(`peel_labels`); powderday_flux Part 8 is ported under the peel except 8p3 (the coupling ladder) and 8p6a (the epoch
coupling classifier), which only existed for the class; Part 8h (T6) is DELETED (its merge target, kappa Part 18, was
not ported); dust_attenuation_vs_bt_z03 Part 4 is DELETED. Three notebooks:

- av_test       paper_figures Part 3 (view V8: the A_V test on the K-S plane), paper_xray Section 6 (V8 without the A_V
                bins: the fiducial plane against ALMA-C11), paper_figures Part 4 (view V9: the radial annuli); paper_xray
                Sections 2 and 3 were the same figures under the X-ray classes: under the peel they ARE these;
- red_cores     powderday_flux Parts 7a, 7f, 8b-8g, 8i-8o, 8p0-8p2, 8p4-8p7 (8a is in projects/pipeline m25_cigale);
- analogues_av  analogues_specphot_almac11 Parts 7, 8, 9a-9e (Part 0 = its setup, Part 5's dust-mass adoption kept as
                the observed dust masses Part 7 needs; Parts 1-2 / 4-6 are Q5 or deleted).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from nbsplit import build, save, write_params, extract_knobs, NOT_KNOBS  # noqa: E402

SRC = {"pdf": ROOT / "powderday_flux_quenched_m25.ipynb", "a11": ROOT / "analogues_specphot_almac11.ipynb"}
OUT = ROOT / "projects" / "q6_radial_av"
NBS = {k: json.load(open(p)) for k, p in SRC.items()}

RESIDUAL = re.compile(r"agn_class|AGN_COLORS|\bstrong|\bweak\b|intermediate|no_AGN|no_event|coupling|unclassified|"
                      r"HERO6_CLASSIFIER|_CLS6_EPOCH|_EPOCH_TX|anchor_row0\(GAS_KEYS\)|SFHDIR")
"""What must not survive in the red-cores cells (the coupling-class division and the old histories)."""


def src(nb, i):
    return "".join(NBS[nb]["cells"][i]["source"])


def put(nb, i, s):
    NBS[nb]["cells"][i]["source"] = s.splitlines(keepends=True)


def rep(nb, i, old, new, count=1):
    s = src(nb, i)
    assert s.count(old) == count, f"{nb}[{i}]: {s.count(old)} matches (want {count}) for {old[:70]!r}"
    put(nb, i, s.replace(old, new))


def cut(nb, i, start, end, new=""):
    """Replace from the line starting with ``start`` up to (not including) the line starting with ``end``."""
    L = src(nb, i).split("\n")
    a = [k for k, l in enumerate(L) if l.strip().startswith(start)]
    b = [k for k, l in enumerate(L) if l.strip().startswith(end)]
    assert len(a) == 1 and len(b) == 1 and b[0] > a[0], f"{nb}[{i}] cut {start[:40]!r} {len(a)} / {end[:40]!r} {len(b)}"
    put(nb, i, "\n".join(L[:a[0]] + ([new.rstrip("\n")] if new else []) + L[b[0]:]))


# ════════════════════════════════════════ av_test.ipynb ════════════════════════════════════════
AV_INTRO = """# Q6 — the $A_V$ test: the K-S plane and the radial annuli, dusty against dust-poor quenched galaxies

**The question (Q6).** Do redder (more attenuated) centres mean a higher dust-to-gas ratio, and do they mark a specific
evolutionary path? This notebook is the m25 RT sample seen through the two shared views of the attenuation:

1. **Part 1 — the $A_V$ test on the K-S plane** (view V8; paper_figures Part 3): the mass-limited quenched galaxies
   (`MASS_RANGE`, a quench event) binned by their anchor $A_V$ in `AV_APERTURE` (the core, median over the four
   sightlines; terciles of the sample, the same edges in every column), their tracks SFT → QT → track end on the K-S
   plane in the H$_2$ half-mass aperture, one column per peel group, + the $A_V$ ECDF row.
2. **Part 2 — the fiducial K-S plane** (V8 without the $A_V$ bins; paper_xray Section 6): the same tracks per peel
   group against the ALMA-C11 quiescent galaxies at full strength, and where each group's tracks end w.r.t. Bigiel+08.
3. **Part 3 — dust and rotation across the annuli** (view V9; paper_figures Part 4): $A_V$, dust fraction and dust
   column of each annulus against its stellar age (D), the core / outskirt / 10–32 kpc ladder (E), the radial trend in
   two mass samples with the star-forming controls (F).

**The division** is the Q4 peel (`peel_labels`: dusty QGs / dust-poor QGs). The quenched RT galaxies the peel does not
place (the intermediates, and the RT anchors outside its sample: log M* <= 10.25 or younger than 1.5 Gyr) are the
column `OTHER_NAME` when `SHOW_OTHER` (so the pooled first column is the whole mass-limited sample, as in Part 3), else
they are left out. Inputs: `ks_tracks`, `annulus_av_allincl` (or `attenuation_vs_ism`), `annulus_ism_truth`,
`aperture_truth`, `annulus_kinematics`, `powderday_selection`, `peel_labels`. Outputs to
`output/box_resolution/q6_radial_av/av_test/`. Knobs in `params.toml [av_test]`.

**What changed against the sources** (2026-12-01): the AGN coupling classes (Parts 3-4) and the X-ray classes
(Sections 2, 3, 6) are gone — the columns / lines are the peel groups; paper_xray Sections 2 and 3 were Parts 3 and 4
under the X-ray classes, so under the peel they are Parts 1 and 3 here (Section 2's `split_min` stays a knob). The
figures are the views' (V3's stage markers, compact legends, captions printed).
"""

AV_KNOBS = """# ── the knobs of this notebook (moved to params.toml [av_test] by the builder) ──
SIM_NAME = "cis25"
# the K-S aperture of the tracks (ks_tracks ap_label) and the SFR column
FIDUCIAL_AP = "R50_H2"
KS_SFR = "logSigmaSFR"
PEEL_GROUPS = ["dusty QGs", "dust-poor QGs"]
PEEL_COLORS = {"dusty QGs": "#d7191c", "dust-poor QGs": "#2c7bb6"}
# the quenched RT galaxies the peel does not place: their own column (True) or left out
SHOW_OTHER = True
OTHER_NAME = "other QGs"
OTHER_COLOR = "0.55"
# Part 1 (paper_figures Part 3): anchor log M* window, both exclusive
MASS_RANGE = [10.5, 11.2]
# the A_V aperture (any ap* / ann* label of annulus_av_allincl): the core r < 3.2 kpc
AV_APERTURE = "ap3kpc"
# None: AV_NBINS quantiles of the sample (the same edges in every column) | fixed edges [mag], e.g. [0.1, 0.5]
AV_EDGES = None
AV_NBINS = 3
# [[z_lo, z_hi, name], ...] rows of anchor redshift; None = one row (all anchors)
P1_ROWS = None
SHOW_INDIVIDUAL = True
# the ALMA-C11 points, faded in Part 1
OBS_ALPHA = 0.35
# uncensored galaxies needed for a stage median (else an upper limit)
NMIN_BIN = 4
# Part 2 (paper_xray Section 6): the mass window, the observed points at full strength, a column below SPLIT_MIN unsplit
P2_MASS = [10.25, 99.0]
P2_OBS_ALPHA = 1.0
P2_SPLIT_MIN = None
# Part 3 (paper_figures Part 4): an anchor log M* window for every figure (None = all) and the figure-F mass samples
P3_MASS = None
P3_MASS_SAMPLES = [["mgt10p25", [10.25, 99.0]], ["mlt10p25", [-99.0, 10.25]]]
P3_FIGS = ["age", "ladder", "profiles"]
"""

AV_SETUP = """# ── setup: the knobs, the K-S table, the anchor A_V, the peel on the RT sample ──
from simbanator.io import params
globals().update(params.load("q6_radial_av", "av_test"))
import os
import numpy as np
import pandas as pd
from simbanator.io import output_dir, products
from simbanator.io.tables import read_table, as_str
from simbanator.particles import resolved as RV
from simbanator.photometry.attenuation import anchor_av
from simbanator.plotting import view_ks_plane, view_radial
from _q6 import peel_groups

OUT = str(output_dir("box_resolution", "q6_radial_av", "av_test"))
os.makedirs(OUT, exist_ok=True)
K = RV.ks_table(SIM_NAME, aperture=FIDUCIAL_AP, sfr=KS_SFR)
AV_OF, AV_NOTE = anchor_av(AV_APERTURE, str(products.path("annulus_av_allincl", sim=SIM_NAME)),
                           str(products.path("attenuation_vs_ism", sim=SIM_NAME)))
print(f"A_V in {AV_APERTURE}: {AV_NOTE}; {sum(np.isfinite(v) for v in AV_OF.values())} galaxies with a value")

# the peel of every quenched RT anchor; the rest -> OTHER_NAME (SHOW_OTHER) or nothing
PEEL = peel_groups(SIM_NAME, PEEL_GROUPS)
_S = read_table(products.require("powderday_selection", sim=SIM_NAME)).to_pandas()
_S = _S[_S["pop"].astype(str).str.strip() == "Q"]
LAB = pd.DataFrame(dict(snap=_S["snap"].astype(int).to_numpy(), gal_id=_S["gal_id"].astype(int).to_numpy()))
LAB["grp"] = [PEEL.get((s, g), OTHER_NAME if SHOW_OTHER else None) for s, g in zip(LAB["snap"], LAB["gal_id"])]
GROUPS = list(PEEL_GROUPS) + ([OTHER_NAME] if SHOW_OTHER else [])
COLORS = dict(PEEL_COLORS, **{OTHER_NAME: OTHER_COLOR})
GRP_OF = RV.label_map(LAB, "grp")
print(f"RT quenched anchors: {len(LAB)}; " + ", ".join(f"{g} {sum(v == g for v in GRP_OF.values())}" for g in GROUPS)
      + ("" if SHOW_OTHER else f"; left out {len(LAB) - len(GRP_OF)}"))


def _columns(sample):
    \"\"\"{(snap, gal_id): group} of the galaxies of a ks_sample frame that have a group.\"\"\"
    return {k: GRP_OF[k] for k in zip(sample["snap"], sample["gal_id"]) if k in GRP_OF}
"""

AV_P1_MD = """## Part 1 — the $A_V$ test on the K-S plane (view V8; paper_figures Part 3)

Same edges in every column, so the question is twofold: (i) *within* a group, do the more attenuated quenched galaxies
end closer to the relation (dust as a proxy for surviving cold gas) or below it (dust outliving the SFR)? (ii)
*across* the columns, does the peel change that ordering — is the $A_V$ ordering a gas-content ordering or the
evolutionary path the peel picked out? The printout gives the counts per column and bin, the edges and the KS /
Mann-Whitney tests of the $A_V$ distributions between the groups; `V8_AV["tables"]["medians"]` holds the stage medians
(paper_figures' `paper_ks_av_bins.csv`, written beside the figure)."""

AV_P1 = """# ── Part 1 — V8: the mass-limited quenched galaxies binned by their anchor A_V, one column per peel group ──
S1 = RV.ks_sample(K, mass=tuple(MASS_RANGE))
COLS1 = _columns(S1)
print(f"{MASS_RANGE[0]} < log M* < {MASS_RANGE[1]} with a quench event: {len(S1)}; in a column: {len(COLS1)}, "
      f"of which with an A_V: {sum(np.isfinite(AV_OF.get(k, np.nan)) for k in COLS1)}")
V8_AV = view_ks_plane(K, COLS1, values=AV_OF, edges=AV_EDGES, nbins=AV_NBINS, column_order=GROUPS,
                      column_colors=COLORS, rows=P1_ROWS, sf_mass=tuple(MASS_RANGE), obs_alpha=OBS_ALPHA,
                      individual=SHOW_INDIVIDUAL, box=SIM_NAME, stem="av_test_ks_av_bins", outdir=OUT, nmin=NMIN_BIN)
V8_AV["tables"]["medians"].to_csv(os.path.join(OUT, "av_test_ks_av_bins.csv"), index=False)
print(V8_AV["tables"]["tests"].to_string() if len(V8_AV["tables"]["tests"]) else "no column pair with enough galaxies")
"""

AV_P2_MD = """## Part 2 — the fiducial K-S plane: which group ends where the observed galaxies are (paper_xray Section 6)

Part 1's tracks without the $A_V$ bins ($\\log M_\\star >$ `P2_MASS[0]`, a quench event): one median track per peel
group, the ALMA-C11 quiescent galaxies at full strength, and printed: where each group's track ends lie w.r.t.
Bigiel+08 (below / within / above the $\\pm 0.2$ dex band; `undef` = a censored SFR whose floor reaches the band) next to
the observed galaxies."""

AV_P2 = """# ── Part 2 — V8 without the A_V bins: one track per peel group, the end-point regions against ALMA-C11 ──
S2 = RV.ks_sample(K, mass=tuple(P2_MASS))
COLS2 = _columns(S2)
V8_FID = view_ks_plane(K, COLS2, column_order=GROUPS, column_colors=COLORS, split_min=P2_SPLIT_MIN,
                       sf_mass=tuple(P2_MASS), obs_alpha=P2_OBS_ALPHA, individual=SHOW_INDIVIDUAL, regions=True,
                       box=SIM_NAME, stem="av_test_ks_fiducial", outdir=OUT, nmin=NMIN_BIN)
print(V8_FID["tables"]["regions"].to_string())
"""

AV_P3_MD = """## Part 3 — dust and rotation across the annuli (view V9; paper_figures Part 4)

* **Figure D** — $A_V$, $M_{\\rm dust}/M_\\star$ and $\\Sigma_{\\rm dust}$ of each projected annulus against the
  mass-weighted stellar age of the same annulus, one colour per annulus, one column per group (+ the star-forming
  controls); rows are (galaxy, sightline, annulus), the band resamples galaxies.
* **Figure E** — the radial ladder (core 0–3.2 kpc, outskirt 3.2–10 kpc, 10–32 kpc): the per-galaxy value (median of
  its sightlines) per group with a galaxy-bootstrap 16–84 % interval; the tilt of a line is the radial gradient.
* **Figure F** — the four disjoint annuli along $x$: $A_V$, dust / gas / H$_2$ fractions, stellar age,
  $\\kappa_{\\rm rot}$ of gas / H$_2$ / stars, one line per group plus the star-forming controls, in the two
  `P3_MASS_SAMPLES` (a zero mass is dropped, not floored)."""

AV_P3 = """# ── Part 3 — V9 under the peel ──
V9 = view_radial(LAB, "grp", box=SIM_NAME, order=GROUPS, colors=COLORS, figs=tuple(P3_FIGS),
                 mass=None if P3_MASS is None else tuple(P3_MASS),
                 mass_samples=[(t, tuple(r)) for t, r in P3_MASS_SAMPLES], outdir=OUT, stem="av_test_radial")
for _n, _t in V9["tables"].items():
    if hasattr(_t, "to_csv"):
        _t.to_csv(os.path.join(OUT, f"av_test_radial_{_n}.csv"), index=False)
print("tables: " + ", ".join(f"{n} ({len(t)} rows)" for n, t in V9["tables"].items() if hasattr(t, "__len__")))
"""


def av_test():
    spec = [("md", AV_INTRO), ("code", None), ("code", AV_SETUP),
            ("md", AV_P1_MD), ("code", AV_P1), ("md", AV_P2_MD), ("code", AV_P2), ("md", AV_P3_MD), ("code", AV_P3)]
    return spec, AV_KNOBS


# ════════════════════════════════════════ red_cores.ipynb ════════════════════════════════════════
RC_CELLS = [(41, 42), (57, 58), (59, 59), (61, 66), (71, 79), (80, 83), (85, 86), (88, 89)]
"""powderday_flux cells: 7a, 7f, the Part 8 intro, 8b-8g, 8i-8o, 8p intro + 8p0-8p2, 8p4-8p5, 8p6-8p7 (8a is in the
pipeline; 8h, 8p3, 8p6a deleted)."""

RC_INTRO = """# Q6 — red cores: the attenuation from the RT, where the surviving dust sits, and what an observer can infer

The m25 RT sample's attenuation analysis, powderday_flux_quenched_m25 Parts 7a, 7f and 8 (`8a`, the annulus ISM truth,
is a pipeline product: projects/pipeline `m25_cigale`). The chain: SIMBA ISM truth (`annulus_ism_truth`) → RT
differential attenuation (dust_on − dust_off: Part 7a for the fiducial sightline, 8b for all four) → the observable
(the pinned-CIGALE $A_V$, Part 7f).

| part | what |
|---|---|
| 7a | $A_\\lambda$ from the matched dust_on / dust_off fluxes against the anchor ISM and the quenching (writes `attenuation_vs_ism`) |
| 7f | did the CIGALE fit recover $A_V$ and the anchored dust mass (writes `cigale_region_results`) |
| 8b | annular $A_V$ and $(U-V)$ for all four sightlines (writes `annulus_av_allincl`) |
| 8c-8g | T1 colour decomposition, T2 dust column, T3 observable clock, T4 structure, T5 dust clock |
| 8i, 8i-bis | T7 column vs fraction |
| 8j0 | per-aperture kinematics (writes `annulus_kinematics`) |
| 8j-8l | T8 rotation, dust and the clock per peel group |
| 8m-8o | T9 from the hard ISM quantities to the cheap observables |
| 8p0-8p2, 8p4-8p7 | the headline figures |

**The division** is the Q4 peel (`peel_labels`): every RT galaxy is in `dusty QGs`, `dust-poor QGs`, `unlabelled` (a
quenched galaxy the peel did not place: the intermediates and the anchors outside its sample) or `star_forming` (the
controls) — `GRP_OF` in the setup, the column `P8["grp"]` from 8c on. Figures to
`output/box_resolution/q6_radial_av/red_cores/` (`PLOTDIR`); the tables are the products in `TABLEDIR` (the pipeline's,
so the other notebooks find them). Knobs: the m25 chain's `[common]` (projects/pipeline/params.toml, read by `_m25.py`)
and `params.toml [red_cores]` here.

**What changed against the sources** (2026-12-01, user decisions):
- the AGN coupling class is gone everywhere: the colours, columns and tests are the peel groups (`G_HI` = dusty vs
  `G_LO` = dust-poor in place of strong vs weak); 7a no longer writes an `agn_class` column (the label is the reader's);
- **8p3** (the coupling ladder) and **8p6a** (the epoch coupling classifier) are not ported: they only existed for the
  class; 8p6's `HERO6_CLASSIFIER` switch went with 8p6a;
- **8h** (T6, the shape clock) is deleted;
- 7a's anchor-epoch ISM masses come from the anchor caesar catalogue (`_q6.anchor_row0`): the old per-anchor histories
  under `SFHDIR` are gone (row 0 of a history was that same catalogue entry).
"""

RC_KNOBS = """# ── the knobs of this notebook (moved to params.toml [red_cores] by the builder; the chain's own are [common] of
# projects/pipeline/params.toml) ──
PEEL_GROUPS = ["dusty QGs", "dust-poor QGs"]
PEEL_COLORS = {"dusty QGs": "#d7191c", "dust-poor QGs": "#2c7bb6"}
UNLABELLED_COLOR = "#bdc3c7"
SF_COLOR = "#16a085"
"""

RC_SETUP = """# ── setup: the m25 chain (projects/pipeline/_m25.py + its params [common]), the knobs of this notebook, the peel ──
import sys
from simbanator.io import params, repo_root, output_dir
sys.path.insert(0, str(repo_root() / "projects" / "pipeline"))
from _m25 import *
globals().update(params.load("q6_radial_av", "red_cores", common=False))
from _q6 import SF, UNLABELLED, peel_groups, rt_groups, anchor_row0

PLOTDIR = str(output_dir("box_resolution", "q6_radial_av", "red_cores"))     # figures here; the tables stay in TABLEDIR
os.makedirs(PLOTDIR, exist_ok=True)
PEEL = peel_groups(SIM_NAME, PEEL_GROUPS)
_SEL0, _SN0, _SG0 = load_selection()
GRP_OF = dict(zip(zip(np.asarray(_SN0, int).tolist(), np.asarray(_SG0, int).tolist()),
                  rt_groups(_SN0, _SG0, _SEL0["pop"], PEEL)))
G_HI, G_LO = PEEL_GROUPS[0], PEEL_GROUPS[1]
GRP_ORDER = list(PEEL_GROUPS) + [UNLABELLED, SF]
GRP_COLORS = dict(PEEL_COLORS, **{UNLABELLED: UNLABELLED_COLOR, SF: SF_COLOR})
print("RT groups: " + ", ".join(f"{g} {sum(v == g for v in GRP_OF.values())}" for g in GRP_ORDER)
      + f"; figures -> {PLOTDIR}")
"""

P8_MD_NEW = """# Part 8 — Red cores: surviving ISM dust, dusty against dust-poor quenched galaxies (the Q4 peel)

Where does dust survive quenching, and do the peel's dusty and dust-poor quenched galaxies end with different cores?"""

P8P_ROWS_OLD = "| **8p3** | the AGN–ISM coupling ladder: stronger coupling → less rotation, less attenuation |\n"

GENERIC = [
    ('P8["agn_class"]', 'P8["grp"]'), ("P8['agn_class']", "P8['grp']"), ("AGN_COLORS", "GRP_COLORS"),
    ('"unclassified"', "UNLABELLED"),
    ('"strong" in ', "G_HI in "), ('"weak" in ', "G_LO in "),
    ('("strong", _var)', "(G_HI, _var)"), ('("weak", _var)', "(G_LO, _var)"),
    ('_GALA["strong"]', "_GALA[G_HI]"), ('_GALA["weak"]', "_GALA[G_LO]"),
    ('== "strong")', "== G_HI)"), ('== "weak")', "== G_LO)"),
    ("strong-vs-weak", "dusty-vs-dust-poor"), ("strong vs weak", "dusty vs dust-poor"),
    ("strong med ", "dusty med "), ("weak med ", "dust-poor med "),
    ("(strong {len", "(dusty {len"), (", weak {len", ", dust-poor {len"),
    ("_by_coupling", "_by_peel"), ("AGN-ISM coupling class", "peel group"), ("coupling class", "peel group"),
]


def red_cores_edits():
    # ── 7a ──
    rep("pdf", 41, "$\\tau_q$, $\\tau_q/t_H$ and the AGN class.", "$\\tau_q$ and $\\tau_q/t_H$; the figures colour the "
        "galaxies by their Q4 peel group.")
    rep("pdf", 41, "Parts 0–3 (histories under `SFHDIR`)", "the m25 pipeline (the selection, the Part-7 catalogs; the "
        "anchor-epoch ISM is read from the anchor caesar catalogs)")
    rep("pdf", 42, 'AGN_COLORS  = {"strong": "#c0392b", "intermediate": "#e67e22", "weak": "#2980b9",\n'
                   '               "no_AGN": "#27ae60", "no_event": "#7f8c8d", "unclassified": "#bdc3c7"}\n', "")
    rep("pdf", 42, "_gasdb = anchor_row0(GAS_KEYS)                                   # row 0 = anchor epoch",
        "_SEL7, _SN7, _SG7 = load_selection()\n"
        "_gasdb = anchor_row0(GAS_KEYS, zip(_SN7, _SG7), sim)                # the anchor caesar entry (= row 0 of a history)")
    rep("pdf", 42, "rows from the anchor histories\")", "rows from the anchor caesar catalogs\")")
    cut("pdf", 42, "_agn = np.asarray(base[\"agn_class\"])", "# anchor-epoch stellar structure",
        "# the Q4 peel group of every row (figures only: the product carries no label)\n"
        "_grp7 = np.array([GRP_OF.get((int(s), int(g)), UNLABELLED) for s, g in zip(base[\"snap\"], base[\"gal_id\"])])\n")
    rep("pdf", 42, '_cls_present = [c for c in ["strong","intermediate","weak","no_AGN","no_event","unclassified"]\n'
                   '                if c in set(ATTEN["agn_class"])]', "_cls_present = [c for c in GRP_ORDER if c in set(_grp7)]")
    rep("pdf", 42, 'ATTEN["agn_class"] == cls', "_grp7 == cls", count=3)
    rep("pdf", 42, 'ax.set_title("by AGN class")', 'ax.set_title("by peel group")')
    # ── 7f: its own band map had 7a's name (two values for one knob in params.toml) ──
    put("pdf", 58, re.sub(r"\bATTEN_BANDS\b", "ATTEN_BANDS_TRUE", src("pdf", 58)))
    # ── Part 8 intro ──
    s = src("pdf", 59)
    a = s.index("# Part 8 — Red cores"); b = s.index(" The chain runs:")
    s = s[:a] + P8_MD_NEW + s[b:]
    s = s.replace("does the AGN's coupling to the ISM set how red the core\nends up?", "")
    s = s.replace("redshift anchors, coupling class.", "redshift anchors, peel group.")
    s = s.replace("If coupling clears dust faster, the strong track must\n  fall more steeply than the weak one — one "
                  "Theil–Sen slope per class,", "Does the dust-poor group clear its dust faster? Its track must\n  fall "
                  "more steeply than the dusty one — one Theil–Sen slope per group,")
    a = s.index("- **T6 (the shape clock, 8h)**"); b = s.index("- **T7 (column vs fraction, 8i)**")
    s = s[:a] + s[b:]
    s = s.replace("one column per coupling class + the SF control", "one column per peel group + the SF control")
    s = s.replace("(rotation, dust and the clock by coupling class, 8j–8l)", "(rotation, dust and the clock per peel group, 8j–8l)")
    s = s.replace("one column per class (star-forming control | weak | intermediate | strong)",
                  "one column per group (star-forming control | dusty QGs | dust-poor QGs)")
    s = s.replace("and does the coupling class change that?", "and does it differ between the peel groups?")
    s = s.replace("and the strong-vs-weak tests. The claim under test:\n  strong coupling ⇒ a dustier *and* rotation-supported "
                  "0–1 kpc core (the funnelled disc that fed\n  the jet), with $A_V$ as the direct observable.",
                  "and the dusty-vs-dust-poor tests. The claim under test:\n  the dusty group keeps a dustier *and* "
                  "rotation-supported 0–1 kpc core, with $A_V$ as the direct observable.")
    s = s.replace("one panel per class, BH-FDR flagged", "one panel per group, BH-FDR flagged")
    s = s.replace("Inputs: **8a** builds", "Inputs: **8a** (now projects/pipeline `m25_cigale`) builds")
    s = s.replace("8c–8h are pure reads of the caches.", "8c–8g are pure reads of the caches.")
    s = s.replace("The tiny `no_AGN`/`no_event` classes are dropped from every class-split panel.",
                  "The quenched galaxies the peel did not place (`unlabelled`) are dropped from the group panels.")
    put("pdf", 59, s)
    # ── 8c ──
    rep("pdf", 62, 'AGN_COLORS = {"strong": "#c0392b", "intermediate": "#e67e22", "weak": "#2980b9",\n'
                   '              "no_AGN": "#27ae60", "no_event": "#7f8c8d", "unclassified": "#bdc3c7",\n'
                   '              "star_forming": "#16a085"}\n'
                   'CLS4 = ["strong", "intermediate", "weak", "no_AGN"]',
        "CLS4 = list(PEEL_GROUPS)    # the group panels (unlabelled / star-forming drawn apart; colours: GRP_COLORS)")
    rep("pdf", 62, "# galaxy metadata (class labels, mass, size flags) from the selection catalog",
        "# galaxy metadata (mass, size flags) from the selection catalog; the group = the Q4 peel (GRP_OF, setup)")
    cut("pdf", 62, 'P8["agn_class"] = np.array(', "_z_of_snap = ",
        'P8["grp"] = np.array([GRP_OF.get(_k, UNLABELLED) for _k in _pk])')
    rep("pdf", 62, 'for c in ("strong", "no_AGN"))', "for c in (G_HI, G_LO))")
    rep("pdf", 62, 'f"Mann-Whitney f_dust_color strong vs no_AGN', 'f"Mann-Whitney f_dust_color {G_HI} vs {G_LO}')
    rep("pdf", 62, '_cls_present = [c for c in CLS4 + ["star_forming", "no_event", "unclassified"]',
        "_cls_present = [c for c in CLS4 + [SF, UNLABELLED]")
    # ── 8e / 8g ──
    rep("pdf", 64, 'CLS3          = ["strong", "intermediate", "weak"]  # no_AGN/no_event: too few for tracks',
        "CLS3          = list(PEEL_GROUPS)                   # the group tracks (unlabelled: not drawn)")
    rep("pdf", 64, "# (c) coupling class", "# (c) peel group")
    rep("pdf", 66, "# anchor epoch. If AGN coupling clears dust FASTER, the strong track must fall\n"
                   "# more steeply than the weak one — one readable Theil-Sen slope per class with",
        "# anchor epoch. If the dust-poor group clears its dust FASTER, its track must fall\n"
        "# more steeply than the dusty one — one readable Theil-Sen slope per group with")
    # ── 8j0 ──
    rep("pdf", 73, "0–1 kpc gas of a strong-coupling galaxy", "0–1 kpc gas of a dusty quenched galaxy")
    cut("pdf", 73, 'if "pop" in _selq.colnames:', "_kpop = ",
        '_popq = {(int(s), int(g)): str(p).strip() for s, g, p in zip(_selq["snap"], _selq["gal_id"], _selq["pop"])}')
    # ── 8j ──
    cut("pdf", 74, "# ── Part 8j", "# x axis, the rotation support",
        "# ── Part 8j — T8 Fig 1: rotation vs dust, per peel group — A_V, dust column and dust\n"
        "#              fraction of an aperture against the kappa_rot of that SAME aperture ──\n"
        "# Pure read on top of 8c (P8, _GKEY, galaxy-bootstrap helpers), 8e (_TT, track helpers), 8i (the\n"
        "# T7 vocabulary: T7_LABS, _T7_COL/_T7_NAME, _LSCR, _rho7, _nmad7) and the 8j0 cache\n"
        "# (tables/annulus_kinematics.fits, read from disk). The question: is a rotation-supported\n"
        "# aperture also the dusty one, and does that link differ between the peel groups? Columns =\n"
        "# star-forming control | dusty QGs | dust-poor QGs; rows = the three quantities on a common")
    rep("pdf", 74, 'CLS8       = ["star_forming", "weak", "intermediate", "strong"]   # one column each, in this order',
        "CLS8       = [SF] + list(PEEL_GROUPS)                   # one column each, in this order")
    rep("pdf", 74, '_CLS8_NAME = {"star_forming": "star-forming control", "weak": "weak coupling",\n'
                   '              "intermediate": "intermediate coupling", "strong": "strong coupling"}',
        '_CLS8_NAME = dict({SF: "star-forming control"}, **{g: g for g in PEEL_GROUPS})')
    # ── 8m ──
    rep("pdf", 77, "and does the answer depend on the AGN-ISM coupling class? ──",
        "and does the answer differ between the peel groups? ──")
    # ── 8p ──
    rep("pdf", 80, P8P_ROWS_OLD, "")
    rep("pdf", 80, "coloured by the AGN–ISM coupling class — the class centroids", "coloured by the peel group — the group centroids")
    rep("pdf", 80, "and to the coupling class as the colour.", "and to the peel group as the colour.")
    rep("pdf", 86, '"(is the split just the class ladder?):")', '"(is the split just the peel?):")')
    rep("pdf", 86, '("weak", "intermediate", "strong")', "tuple(PEEL_GROUPS)")
    cut("pdf", 88, "# ── Part 8p6", "HERO6_GAS    =",
        "# ── Part 8p6 — headline 5: gas surface density and gas rotation, by peel group ──\n"
        "# One panel per shell (inside -> out, the same three shells as 8p5). Two axes in physical units:\n"
        "# x = the rotation support of the gas in that shell (kappa_rot, spherical, 8j0), y = the gas\n"
        "# surface density of the same label (Msun kpc^-2, projected, the 8a annulus ISM, sightline median).\n"
        "# One dot per quenched galaxy coloured by its peel group; the star-forming control is the grey\n"
        "# background. The large marker per group is the group median in both axes with its 16-84 range as\n"
        "# whiskers. Galaxies whose kappa is censored (too few particles) still have a Sigma: they are drawn\n"
        "# as ticks on the left edge. HERO6_GAS picks the phase: \"gas\" = all gas (Sigma_gas, kappa_gas) |\n"
        "# \"H2\" = cold gas (Sigma_H2, kappa_H2).")
    rep("pdf", 88, 'HERO6_CLASSIFIER = "epoch"                         # "epoch" (8p6a) | "quench" (Part 2)\n', "")
    rep("pdf", 88, 'HERO6_CLS    = ["weak", "intermediate", "strong"]  # ladder order; the SF control is the background',
        "HERO6_CLS    = list(PEEL_GROUPS)                   # the SF control is the background")
    cut("pdf", 88, 'if HERO6_CLASSIFIER == "epoch":', "def _kgal6",
        '_C6, _C6_TX = _H["cls"], "the Q4 peel"\n')
    rep("pdf", 88, 'f"h6_{HERO6_GAS}_column_vs_rotation_by_{HERO6_CLASSIFIER}class"', 'f"h6_{HERO6_GAS}_column_vs_rotation_by_peel"')
    cut("pdf", 89, "# ── Part 8p7", "# into ROWS by how long",
        "# ── Part 8p7 — headline 5 in time: the (kappa_rot, Sigma) plane per shell, by peel group, in three\n"
        "#              slices of time since quenching ──\n"
        "# The 8p6 plane (same shells, axes, colours, centroids; HERO6_GAS picks the phase) with the quenched galaxies split")
    rep("pdf", 89, 'HERO7_CLS      = ["weak", "intermediate", "strong"]', "HERO7_CLS      = list(PEEL_GROUPS)")
    rep("pdf", 89, "# the Part 2 quench-window class, always", "# the Q4 peel group")
    rep("pdf", 89, 'title="coupling over the quench window"', 'title="the Q4 peel"')
    rep("pdf", 89, "per shell, quench-window class and time since QT", "per shell, peel group and time since QT")
    rep("pdf", 89, "no QT (no_event)", "no QT")
    rep("pdf", 89, "| unclassed in the rows", "| unlabelled in the rows")
    # ── the generic renames, then nothing of the class may survive ──
    for lo, hi in RC_CELLS:
        for i in range(lo, hi + 1):
            s = src("pdf", i)
            for o, n in GENERIC:
                s = s.replace(o, n)
            put("pdf", i, s)
    bad = [(i, k + 1, l.strip()[:110]) for lo, hi in RC_CELLS for i in range(lo, hi + 1)
           for k, l in enumerate(src("pdf", i).split("\n")) if RESIDUAL.search(l)]
    assert not bad, "class residue:\n" + "\n".join(f"  pdf[{i}] l{k}: {l}" for i, k, l in bad)


def red_cores():
    red_cores_edits()
    spec = [("md", RC_INTRO), ("code", None), ("code", RC_SETUP)]
    spec += [("knobs", "pdf", lo, hi, "red_cores") for lo, hi in RC_CELLS]
    return spec, RC_KNOBS


# ════════════════════════════════════════ analogues_av.ipynb ════════════════════════════════════════
A11_INTRO = """# Q6 — the ALMA-C11 analogues: does the attenuation follow the dust?

analogues_specphot_almac11 Parts 7-9: the simulated analogues of the ALMA-C11 quiescent galaxies (selected in the age-mass
windows where SIMBA predicts dusty sources) asked whether matching dust ratios give matching attenuation.

1. **Part 7** — the RT $A_V$ (dust_on − dust_off) against $\\log M_{\\rm dust}/M_\\star$ and $\\log M_{\\rm dust}/M_{\\rm gas}$,
   with the observed sources overplotted.
2. **Part 8** — the host viewing angle: $A_V$ across the four dust-arm sightlines.
3. **Part 9** — the consistent $A_V$: CIGALE fits of the mock dust_on photometry in the observed 19 bands (9a mock
   photometry, 9a2 the ALMA gate + the smoothed SFH archive, 9b the run dirs + one SLURM array, 9c the comparison and the
   estimator closure, 9d CIGALE $A_V$ vs RT $A_V$ and Part 7 redone, 9e fit quality vs dust content).

Setup = the source's Part 0 (config + resolvers); the observed dust masses Part 7 needs are Part 5's adoption rule (the
rest of Part 5 was deleted by the user). The observed SEDs (Part 1) and the analogue stacks are Q5
(projects/q5_observable/analogues_almac11.ipynb). Outputs stay in `output/cis100/almac11_specphot/` (the CIGALE run
tree is there). Knobs in `params.toml [analogues_av]`. No division: these are per-target analogue sets.
"""

A11_KNOBS = """# ── the knobs of this notebook (moved to params.toml [analogues_av] by the builder) ──
# -> staged CIGALE observations.fits for the ALMA-C11 sample (optional; None = the CSV's best-model fluxes only)
OBS_PHOT_HOOK = None
ARMS = ["dust_on", "dust_off", "nenkova_i90", "nenkova_i60", "nenkova_i30"]
COL = {"no_AGN": "tab:blue", "AGN": "tab:orange", "obs": "k", "nenkova_i90": "#b30000", "nenkova_i60": "#e34a33", "nenkova_i30": "#fc8d59"}
"""

A11_LOGMD = """# ── the observed dust masses (analogues_specphot_almac11 Part 5's adoption rule; its figure was deleted) ──
# raw is trustworthy only when it agrees with Mdust_sc within a factor of a few; else Mdust_sc
LOGMD_OBS = {}
for tid, T in TARGETS.items():
    if T['row'] is None:
        continue
    raw, sc, mbb = (float(T['row'].get(k_, np.nan)) for k_ in ('M_dust [Msun]', 'Mdust_sc', 'Mdust_mbb'))
    adopted = raw if (np.isfinite(raw) and np.isfinite(sc) and 0.3 < raw / sc < 3) else sc
    LOGMD_OBS[tid] = np.log10(adopted) if np.isfinite(adopted) and adopted > 0 else np.nan
print(f"observed dust masses for {sum(np.isfinite(v) for v in LOGMD_OBS.values())} of {len(LOGMD_OBS)} ALMA-C11 targets")
"""


def analogues_av():
    rep("a11", 1, "# ── Part 0 · config + resolvers ──────────────────────────────────────────────\n",
        "# ── Part 0 · config + resolvers (the knobs: params.toml [analogues_av]) ──────────────────\n"
        "from simbanator.io import params\n"
        "globals().update(params.load(\"q6_radial_av\", \"analogues_av\"))\n")
    rep("a11", 1, "from hyperion.model import ModelOutput\n", "")
    rep("a11", 1, "ARMS = ('dust_on', 'dust_off', 'nenkova_i90', 'nenkova_i60', 'nenkova_i30')\n"
                  "COL = {'no_AGN': 'tab:blue', 'AGN': 'tab:orange', 'obs': 'k',\n"
                  "       'nenkova_i90': '#b30000', 'nenkova_i60': '#e34a33', 'nenkova_i30': '#fc8d59'}\n",
        "# ARMS, COL: params.toml [analogues_av]\n")
    rep("a11", 1, "OBS_PHOT_HOOK = None   # -> staged CIGALE observations.fits for the ALMA-C11 sample (optional)\n",
        "# OBS_PHOT_HOOK: params.toml [analogues_av]\n")
    rep("a11", 13, "Depends on Part 5 (`LOGMD_OBS`).", "Depends on the setup's `LOGMD_OBS` (Part 5's adoption rule).")
    spec = [("md", A11_INTRO), ("code", None), ("knobs", "a11", 1, 1, "analogues_av"), ("code", A11_LOGMD),
            ("knobs", "a11", 13, 28, "analogues_av")]
    return spec, A11_KNOBS


# ════════════════════════════════════════ assembly ════════════════════════════════════════
README = """# q6_radial_av — radial A_V: do redder centres mean a higher DGR and a specific evolutionary path?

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
"""


def assemble(spec, section):
    nb, kn2, kept = build(spec, NBS)
    return nb, kn2.get(section, []), kept.get(section, [])


def main():
    sections = {}
    for name, fn in (("av_test", av_test), ("red_cores", red_cores), ("analogues_av", analogues_av)):
        spec, knob_text = fn()
        knobs_src, kn0, _ = extract_knobs(knob_text, name)
        spec = [("code", knobs_src) if (p[0] == "code" and p[1] is None) else p for p in spec]
        nb, kn, kept = assemble(spec, name)
        allkn, kn, first = kn0 + kn, [], {}
        for k, v, com in allkn:
            if k in first:
                assert first[k] == v, f"[{name}] knob {k} set to {first[k]!r} and to {v!r}"
                continue
            first[k] = v
            kn.append((k, v, com))
        sections[name] = kn
        save(nb, OUT / f"{name}.ipynb")
        print(f"{name}: {len(nb['cells'])} cells; [{name}] {len(kn)} knobs" + (f"; kept in the code: {sorted(set(kept))}" if kept else ""))
    write_params(OUT / "params.toml", sections, header=(
        "# Knobs of the Q6 notebooks (G8): each notebook reads its own section (simbanator.io.params.load). Values carried\n"
        "# over from the source notebooks on 2026-12-01; tune them here, never in the cells. TOML has no null: \"None\" = None."))
    (OUT / "README.md").write_text(README)


if __name__ == "__main__":
    main()
