"""Step 7, Q3 (projects/q3_agn_mergers): AGN activity and mergers against the post-quenching gas and dust (2026-12-01).

    python tools/restructure/build_q3.py     # writes projects/q3_agn_mergers/*.ipynb + params.toml

User decisions 2026-12-01: two notebooks - feedback (branch level, every box: V10, the 50 Mpc variants, a NEW merger part
on the G2 star-ID mergers) and nox (the no-X-ray run). NOT ported (git keeps them): the m25 dust-fate parts (starburst 5,
6, 6b, 6c, 13-15, 18; kappa 10, 12b, 12c, 17, 18; agn 19, 20, 25), ism 9 (+ pxr 5, nox 9), rdq V.1 and §8j-8n, agn 9 / 11,
ism 5, pxr 5d. kappa 9 / 12d / 13 and agn 8 / 21 moved to Q4's origin.ipynb.
The rejected AGN coupling / X-ray classes leave no trace (no class column, no class text); galaxy SIZES are not used as
observables (the user's rule of the same day: caesar half-mass radii of few-particle galaxies).
Shared code: projects/q3_agn_mergers/_q3.py (dose_table: the continuous AGN dose on the shared products, replacing the
removed ism_prediction_agn_classes / ism_prediction_xray_exposure).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from nbsplit import build, save, write_params, extract_knobs  # noqa: E402

SRC = {"nox": ROOT / "noxray_analogues.ipynb"}
OUT = ROOT / "projects" / "q3_agn_mergers"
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


# ════════════════════════════════════════ nox.ipynb ════════════════════════════════════════
NOX_INTRO = """# Q3 — the no-X-ray run against the fiducial one: the nox phenotype, its analogues, and their AGN history

paper_ism_prediction_boxes found that the quenched galaxies of **s50nox** (the m50n512 run without X-ray feedback) sit
on the observed dust fractions the fiducial run misses by ~1.6 dex. The comparison isolates one physics switch:

1. **Part 1 — what is a nox quenched galaxy?** s50nox against s50, quantity by quantity (age, $\\kappa_{\\rm rot}$ of
   stars and gas, dust / gas / H$_2$ fractions, sSFR, $M_{\\rm BH}$), plus a mass- and anchor-matched pairing. Is it an
   old rotating disc?
2. **Part 2 — do the AGN-on runs contain such sources?** A Mahalanobis match on (age, $\\log M_{\\rm dust}/M_\\star$):
   the **nox analogues** in s50 / m100 / m25.
3. **Part 2b** — the rest of the phenotype on the analogues (a prediction of the match, not its input).
4. **Part 3 — what AGN history do the analogues have?** The pre-quenching jet weight $w_{\\rm pre}$, the X-ray onset
   (G3's $t_{\\rm x1}$ against the SFT) and the post-SFT exposure ($E_x$, $f_x$, $T_{\\rm gas\\text{-}poor}$, the gate)
   of the analogues against the rest of the same box: little jet, or no exposure?
5. **Part 6d — the aligned star-formation history** of the four (age, $f_{\\rm dust}$) quadrants: is the dust fed by
   repeated bursts? (+ the m25 core vs outskirts from `ks_tracks`).

Inputs: `ism_prediction_catalogue`, `anchor_histories` + `critical_points` (the dose, `_q3.dose_table`; Part 6d reads
the histories directly), `ks_tracks` (6d B). Outputs to `output/box_resolution/q3_agn_mergers/nox/`.

**What changed against noxray_analogues** (2026-12-01): the AGN record is `_q3.dose_table` on the shared products
(the removed `ism_prediction_agn_classes` / `_xray_exposure` were B Parts 6a / 9 on the old chains): s50nox now HAS a
dose (its would-be dose) and every box is on G3's events (D1) and D2's jet weight; no AGN class and no onset category
is ported (Part 3 reads $w_{\\rm pre}$ and $t_{\\rm x1} - t_{\\rm SFT}$ as numbers); no galaxy size is used
(no $R_{\\rm e}$, $\\Delta \\log R_{\\rm e}$ or $\\Sigma_{\\rm e}$: caesar half-mass radii are not an observer's sizes) -
Part 1 loses the "extended" criterion; Parts 6 / 6b / 6c / 6e-6m / 7-10 are not ported (rejected divisions, or views
V5 / V6 / V7 / Part 9's exposure panels in feedback.ipynb); 6c's quadrant helpers and Part 6's cuts are a setup cell.
"""

NOX_KNOBS = """# ── the knobs of nox.ipynb (moved to params.toml [nox] by the builder) ──
NOX_BOX = "cis50nox"
FID_BOX = "cis50"
REF_BOX = "cis100"
# the AGN-on runs searched for nox analogues (cis25: mind its 8x lower gas-mass floor)
ANALOG_BOXES = ["cis50", "cis100", "cis25"]
BOX_STYLE = {"cis100": {"color": "#D55E00", "label": "m100n1024 (fiducial)"}, "cis50": {"color": "#009E73", "label": "m50n512 s50 (fiducial)"}, "cis25": {"color": "#0072B2", "label": "m25n512 (fiducial)"}, "cis50nox": {"color": "#CC79A7", "label": "m50n512 s50nox (no X-ray)"}}
# paper_ism_prediction_boxes Part 0's m25 rule on the catalogue
MASS_FLOOR = 10.0
PASSIVE_FACTOR = 0.2
NGAS_MIN = 21
NSTAR_MIN = 20
DUST_TO_H2_MIN = 1e-4
MASS_MIN = 10.25
HE = 1.36
SSFR_FLOOR = 1e-13
JET_LOGMBH = 7.5
JET_FEDD = 0.2
W_FULL = 0.999
XRAY_FGAS_MAX = 0.2
# zero dust sits at this log (never dropped)
P9_FLOOR = -6.5
# Gyr: w_pre = the mean jet weight over [t_SFT - PRE_WINDOW, t_SFT]
PRE_WINDOW = 1.0
DROP_BROKEN = True
PAPER_DPI = 300
"""

NOX_SETUP = """# ── setup: the knobs (params.toml [nox]), the quenched samples, the derived axes, the AGN dose (_q3.dose_table), helpers ──
from simbanator.io import params
globals().update(params.load("q3_agn_mergers", "nox"))
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, fisher_exact, wilcoxon
from simbanator import stats
from simbanator.io import output_dir, products
from simbanator.io.tables import read_table, as_str
from simbanator.obs import mahalanobis_cloud, mahalanobis_d2
from simbanator.plotting import save_figure
from simbanator.selection import quenched_sample
from simbanator.stats import mw_auc, auc_rank
from _q3 import dose_table, KEY

OUT = str(output_dir("box_resolution", "q3_agn_mergers", "nox"))
os.makedirs(OUT, exist_ok=True)
MSTAR_COL, SFR_COL = "mstar", "sfr"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 9, "xtick.labelsize": 9.5,
                     "ytick.labelsize": 9.5, "pdf.fonttype": 42})


def paper_save(fig, stem):
    save_figure(fig, stem, OUT, dpi=PAPER_DPI)


# the catalogue cache -> the quenched sample (the m25 rule on the catalogue columns, log M* > MASS_MIN)
CAT = read_table(products.require("ism_prediction_catalogue")).to_pandas()
for _c in ("snap", "gal_id"):
    CAT[_c] = CAT[_c].astype(int)
_all, _ = quenched_sample(CAT["mstar"], CAT["sfr"], CAT["t_H_gyr"].to_numpy(float) * 1e9, ngas=CAT["ngas"], nstar=CAT["nstar"],
                          mdust=CAT["mdust"], mh2=CAT["mh2"], mass_floor=MASS_FLOOR, passive_factor=PASSIVE_FACTOR,
                          ngas_min=NGAS_MIN, nstar_min=NSTAR_MIN, dust_to_h2_min=DUST_TO_H2_MIN)
QM = CAT[_all].copy()
with np.errstate(divide="ignore", invalid="ignore"):
    ms = QM[MSTAR_COL].to_numpy(float); ms = np.where(ms > 0, ms, np.nan)
    QM["log_mstar"] = np.log10(QM["mstar"].to_numpy(float))
    QM["fdust"] = QM["mdust"].to_numpy(float) / ms
    QM["fh2"] = HE * QM["mh2"].to_numpy(float) / ms
    QM["fgas"] = QM["mgas"].to_numpy(float) / ms
    QM["ssfr"] = np.maximum(QM[SFR_COL].to_numpy(float), 0.0) / ms
    mbh = QM["mbh"].to_numpy(float)
    QM["jet"] = (mbh > 0) & (np.log10(np.where(mbh > 0, mbh, 1.0)) > JET_LOGMBH) & (QM["fedd"].to_numpy(float) < JET_FEDD) & np.isfinite(QM["fedd"].to_numpy(float))
    QM["log_mbh"] = np.where(mbh > 0, np.log10(np.where(mbh > 0, mbh, 1.0)), np.nan)
    fd, mg, md, mh = QM["fdust"].to_numpy(float), QM["mgas"].to_numpy(float), QM["mdust"].to_numpy(float), QM["mh2"].to_numpy(float)
    QM["lfd"] = np.where(fd > 0, np.log10(np.where(fd > 0, fd, 1.0)), P9_FLOOR)                     # zero dust at the floor
    QM["ldg"] = np.where((md > 0) & (mg > 0), np.log10(np.where((md > 0) & (mg > 0), md / np.where(mg > 0, mg, 1.0), 1.0)), np.where(mg > 0, P9_FLOOR, np.nan))
    QM["ldh2"] = np.where((md > 0) & (mh > 0), np.log10(np.where((md > 0) & (mh > 0), md / np.where(mh > 0, mh, 1.0), 1.0)), np.where(mh > 0, P9_FLOOR, np.nan))
    QM["lfgas"] = np.log10(np.where(QM["fgas"] > 0, QM["fgas"], np.nan))
    QM["lfh2"] = np.log10(np.where(QM["fh2"] > 0, QM["fh2"], np.nan))
    QM["lssfr"] = np.log10(QM["ssfr"].clip(lower=SSFR_FLOOR))
QM = QM[QM["log_mstar"] > MASS_MIN].reset_index(drop=True)
QM["gkey"] = [f"{b}_{int(s)}_{int(g)}" for b, s, g in zip(QM["box"], QM["snap"], QM["gal_id"])]

# the AGN dose on the shared products (left join: a galaxy without a chain keeps NaN)
_boxes = list(dict.fromkeys([NOX_BOX, FID_BOX, REF_BOX] + ANALOG_BOXES))
DOSE = dose_table(QM[QM["box"].isin(_boxes)], boxes=_boxes, drop_broken=DROP_BROKEN, pre_window=PRE_WINDOW,
                  gate=XRAY_FGAS_MAX, jet_logmbh=JET_LOGMBH, jet_fedd=JET_FEDD, w_full=W_FULL)
QM = QM.merge(DOSE, on=KEY, how="left")


def med3(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return (np.nan, np.nan, np.nan) if not len(v) else tuple(np.percentile(v, [50, 16, 84]))


def ecdf(ax, v, **kw):
    v, F = stats.ecdf(v)
    if len(v):
        ax.step(np.r_[v[0], v], np.r_[0.0, F], where="post", **kw)


print(f"\\nthe quenched samples (log M* > {MASS_MIN:g}):")
print(f"  {'box':9s} {'N':>5s} {'anch':>4s} {'sat%':>5s} {'jet%':>5s} {'log M*':>7s} {'age':>5s} {'kap_s':>6s} {'kap_g':>6s} {'log f_d':>8s} {'log f_H2':>9s} {'with E_x':>8s}")
for b in _boxes:
    g = QM[QM["box"] == b]
    if not len(g):
        print(f"  {b:9s} MISSING from the cache"); continue
    print(f"  {b:9s} {len(g):5d} {g['snap'].nunique():4d} {100 * (1 - g['central'].mean()):4.0f}% {100 * g['jet'].mean():4.0f}% {g['log_mstar'].median():7.2f} {g['age'].median():5.2f} "
          f"{g['kappa_star'].median():6.2f} {g['kappa_gas'].median():6.2f} {g['lfd'].median():8.2f} {g['lfh2'].median():9.2f} {int(np.isfinite(g['e_x']).sum()):8d}")
print(f"  ({NOX_BOX}: E_x is the WOULD-BE dose: its jets fire, the X-ray energy is never injected)")
"""

NOX_P1_MD = """## Part 1 — the nox quenched population against the fiducial one: old rotating discs?

The two populations are the samples (m25 rule, $\\log M_\\star >$ `MASS_MIN`) of **s50nox** and **s50** - same box,
resolution and selection, one physics switch. (a) the distributions (medians 16-84 %, Mann-Whitney $p$, AUC = P(nox >
fiducial); m100 alongside); (b) the disc verdict: the fraction that is a rotating disc ($\\kappa_{\\rm rot} \\geq$
`DISC_KAPPA`, stars and gas), old (age $\\geq$ the fiducial median), central, in jet mode, with Fisher's $p$; (c) every
nox QG paired with the nearest-in-$\\log M_\\star$ s50 QG at the same anchor (within `MATCH_DM` dex): the paired
differences and Wilcoxon $p$. No galaxy size (2026-12-01). Figure `noxray_analogues_populations`: the CDFs of nine axes.
"""

NOX_P1_EDITS = [
    ('QTY1 = [("log_mstar", "log M*"), ("z", "redshift"), ("age", "age [Gyr]"), ("re", "R_e [kpc]"), ("dlre", "dlog R_e | M*,z"),\n'
     '        ("lsig", "log Sigma_e"), ("kappa_star", "kappa_rot stars"),',
     'QTY1 = [("log_mstar", "log M*"), ("z", "redshift"), ("age", "age [Gyr]"), ("kappa_star", "kappa_rot stars"),'),
    (',\n         ("dlre",       0.0, "extended (above the fiducial size relation)")]', "]"),
    ('          ("dlre", r"$\\Delta \\log R_{\\rm e}$ at fixed $M_\\star$, $z$"), ("lsig", r"$\\log \\Sigma_{\\rm e}$ [$M_\\odot$ kpc$^{-2}$]"),',
     '          ("lfgas", r"$\\log M_{\\rm gas}/M_\\star$"), ("log_mbh", r"$\\log M_{\\rm BH}$"),'),
]
NOX_P2_EDITS = [
    ('    for col in FEATS + ["log_mstar", "lssfr", "lsig", "z", "central", "re"]:',
     '    for col in FEATS + ["log_mstar", "lssfr", "z", "central"]:'),
    ('_outcols = KEY + ["z", "z_target", "log_mstar", "d2_nox", "nox_analog"] + FEATS + ["lssfr", "lsig", "central", "jet", "agn_class", "w_pre", "e_x", "f_x", "agn_onset"]',
     '_outcols = KEY + ["z", "z_target", "log_mstar", "d2_nox", "nox_analog"] + FEATS + ["lssfr", "central", "jet", "w_pre", "e_x", "f_x", "lag_onset"]'),
    ('                                          ("kappa_star", "dlre", r"$\\kappa_{\\rm rot}$ stars", r"$\\Delta \\log R_{\\rm e}$")]):',
     '                                          ("kappa_star", "kappa_gas", r"$\\kappa_{\\rm rot}$ stars", r"$\\kappa_{\\rm rot}$ gas")]):'),
    ('                                # ["age", "kappa_gas", "kappa_star", "dlre", "lfd", "lfgas"]',
     '                                # ["age", "kappa_gas", "kappa_star", "lfd", "lfgas"] (no size: 2026-12-01)'),
]

NOX_P3_MD = """## Part 3 — the AGN history of the nox analogues: little jet, or no exposure?

The analogues live in boxes with histories, so their AGN record exists (`_q3.dose_table`): the pre-SFT jet weight
$w_{\\rm pre}$, the X-ray onset $t_{\\rm x1} - t_{\\rm SFT}$ (G3), and the post-SFT exposure ($E_x$, $f_x$, $r_x$,
$T_{\\rm gas\\text{-}poor}$, the gate's lag). Per analogue box, analogues against the rest of the same quenched sample:
(a) the jet before the quenching ($w_{\\rm pre}$, as a number); (b) the exposure (the never-exposed fraction $E_x = 0$,
the onset lag); (c) the BH and the environment (the undergrown-BH flag, satellites, the jet at the anchor) and every
quantity's contrast; the chain check (a satellite's chain can run through its central: its $w_{\\rm pre}$ / $E_x$ are
upper limits) with centrals and satellites separately; the verdict: which of $w_{\\rm pre}$ or the exposure separates the
analogues more. Figure `noxray_analogues_agnhistory`: per box the CDFs of $w_{\\rm pre}$, $f_x$ and the onset lag.
"""

NOX_P3_CODE = """# ── Part 3 — the AGN history of the nox analogues: little jet, or no exposure? (continuous measurements only) ──
QTY3 = [("w_pre", "w_pre (pre-SFT jet weight)"), ("e_x", "E_x [Gyr]"), ("f_x", "f_x (duty since SFT)"), ("r_x", "r_x (jet wt while gas-poor)"),
        ("t_gaspoor", "T_gaspoor [Gyr]"), ("lag_gate", "t_gate - t_SFT [Gyr]"), ("lag_onset", "t_x1 - t_SFT [Gyr]"),
        ("dt_sft", "t_anchor - t_SFT [Gyr]"), ("tau_q", "tau_q [Gyr]"), ("log_mbh", "log M_BH (anchor)"), ("log_mstar", "log M*"), ("age", "age [Gyr]")]
MIN_AN = 5
rows3 = []

fig, axs = plt.subplots(len(ANALOG_BOXES), 3, figsize=(12.8, 3.9 * len(ANALOG_BOXES)), squeeze=False)
for i, b in enumerate(ANALOG_BOXES):
    g = QM[QM["box"] == b]; an = g["nox_analog"].to_numpy(bool); c = BOX_STYLE[b]["color"]
    hist = np.isfinite(g["e_x"].to_numpy(float))
    print(f"\\n{'=' * 100}\\n{b}: {int(an.sum())} analogues; history coverage (finite E_x): {100 * hist[an].mean():.0f} % of the analogues, "
          f"{100 * hist[~an].mean():.0f} % of the rest")
    if an.sum() < MIN_AN:
        print(f"  fewer than {MIN_AN} analogues: contrasts skipped")
        for j in range(3):
            axs[i, j].axis("off")
        continue

    # (b) the exposure: the never-exposed fraction and the onset lag
    ge = g[np.isfinite(g["e_x"])]; ane = ge["nox_analog"].to_numpy(bool); nev = (ge["e_x"] <= 0).to_numpy()
    p_nev = fisher_exact([[int((nev & ane).sum()), int((~nev & ane).sum())], [int((nev & ~ane).sum()), int((~nev & ~ane).sum())]])[1] if min(ane.sum(), (~ane).sum()) else np.nan
    print(f"  (b) never exposed (E_x = 0): analogues {100 * nev[ane].mean():.0f} % ({int(nev[ane].sum())}/{int(ane.sum())})  vs  rest {100 * nev[~ane].mean():.0f} % "
          f"({int(nev[~ane].sum())}/{int((~ane).sum())}); Fisher p = {p_nev:.2g}")
    la, lr = g.loc[an, "lag_onset"].dropna(), g.loc[~an, "lag_onset"].dropna()
    print(f"      X-ray onset t_x1 - t_SFT: analogues {la.median():+.2f} Gyr (N {len(la)}), rest {lr.median():+.2f} (N {len(lr)}); "
          f"never in the X-ray state: {100 * (1 - len(la) / max(int(an.sum()), 1)):.0f} % vs {100 * (1 - len(lr) / max(int((~an).sum()), 1)):.0f} %")

    # (c) the BH and the environment: undergrown BH, satellites, and every quantity's contrast
    lmbh = g["log_mbh"].to_numpy(float)
    low = ~np.isfinite(lmbh) | (lmbh <= JET_LOGMBH)
    p_low = fisher_exact([[int(low[an].sum()), int((~low)[an].sum())], [int(low[~an].sum()), int((~low)[~an].sum())]])[1]
    print(f"  (c) BH not grown (log M_BH <= {JET_LOGMBH:g} or none): analogues {100 * low[an].mean():.0f} %  vs  rest {100 * low[~an].mean():.0f} % (Fisher p = {p_low:.2g}); "
          f"satellites: analogues {100 * (1 - g.loc[an, 'central'].mean()):.0f} % vs rest {100 * (1 - g.loc[~an, 'central'].mean()):.0f} %; "
          f"jet at the anchor: {100 * g.loc[an, 'jet'].mean():.0f} % vs {100 * g.loc[~an, 'jet'].mean():.0f} %")
    print(f"      {'quantity':28s} {'analog med':>10s} {'rest med':>9s} {'delta':>7s} {'p':>9s} {'AUC':>5s}   (AUC = P(analogue > rest))")
    for col, lab in QTY3:
        auc, p, na_, nr_ = mw_auc(g[col], an)
        ma, mr = med3(g.loc[an, col])[0], med3(g.loc[~an, col])[0]
        rows3.append(dict(box=b, quantity=col, label=lab, n_analog=na_, n_rest=nr_, med_analog=ma, med_rest=mr, delta=ma - mr, p=p, auc=auc))
        print(f"      {lab:28s} {ma:10.2f} {mr:9.2f} {ma - mr:+7.2f} {p:9.2g} {auc:5.2f}")
    rows3.append(dict(box=b, quantity="frac_never", label="never exposed (E_x = 0)", n_analog=int(ane.sum()), n_rest=int((~ane).sum()),
                      med_analog=float(nev[ane].mean()), med_rest=float(nev[~ane].mean()), delta=float(nev[ane].mean() - nev[~ane].mean()), p=p_nev, auc=np.nan))
    rows3.append(dict(box=b, quantity="frac_lowbh", label="BH not grown at the anchor", n_analog=int(an.sum()), n_rest=int((~an).sum()),
                      med_analog=float(low[an].mean()), med_rest=float(low[~an].mean()), delta=float(low[an].mean() - low[~an].mean()), p=p_low, auc=np.nan))

    # the chain caveat and the centrals / satellites robustness
    inh = low & (g["e_x"].to_numpy(float) > 0)
    print(f"  chain check: BH below the jet threshold at the anchor yet E_x > 0 - analogues {100 * inh[an].mean():.0f} %, rest {100 * inh[~an].mean():.0f} %: "
          f"their w_pre / E_x are inherited along the chain (satellite exposures = upper limits)")
    cen = g["central"].to_numpy(float) > 0
    for sub, mm in [("centrals", cen), ("satellites", ~cen)]:
        hh = g[mm]; anh = hh["nox_analog"].to_numpy(bool)
        if anh.sum() < MIN_AN:
            print(f"      {sub} only: {int(anh.sum())} analogues - too few for the contrast"); continue
        fine = np.isfinite(hh["e_x"].to_numpy(float)); nevh = (hh["e_x"].to_numpy(float) <= 0) & fine
        s = f"      {sub} only ({int(anh.sum())} an.): never exp {100 * nevh[anh].sum() / max(fine[anh].sum(), 1):.0f} % vs {100 * nevh[~anh].sum() / max(fine[~anh].sum(), 1):.0f} %"
        for col in ("w_pre", "e_x", "f_x", "r_x"):
            auc_, _, _, _ = mw_auc(hh[col], anh)
            s += f"; {col} {med3(hh.loc[anh, col])[0]:.2f} vs {med3(hh.loc[~anh, col])[0]:.2f} (AUC {auc_:.2f})"
        print(s)

    # the verdict: which separates the analogues more - the jet before the quenching (w_pre) or the exposure after it?
    _auc = {q: next(r for r in rows3 if r["box"] == b and r["quantity"] == q)["auc"] for q in ("w_pre", "e_x", "f_x", "r_x")}
    _sep = {q: abs(a - 0.5) for q, a in _auc.items() if np.isfinite(a)}
    _sw = _sep.get("w_pre", np.nan)
    _qx = max((q for q in ("e_x", "f_x", "r_x") if q in _sep), key=lambda q: _sep[q], default=None)
    if _qx is None or not np.isfinite(_sw):
        print(f"  verdict {b}: too few analogues with histories for a verdict")
    else:
        lean = f"the EXPOSURE ({_qx}, |AUC-0.5| = {_sep[_qx]:.2f})" if _sep[_qx] > _sw else f"the PRE-SFT JET (w_pre, |AUC-0.5| = {_sw:.2f})"
        print(f"  verdict {b}: |AUC-0.5| w_pre {_sw:.2f} vs e_x {_sep.get('e_x', np.nan):.2f} / f_x {_sep.get('f_x', np.nan):.2f} / r_x {_sep.get('r_x', np.nan):.2f}"
              f" -> the stronger separator of the nox-like phenotype is {lean}")

    # the figure row: w_pre, f_x, the onset lag
    for j, (col, xl) in enumerate([("w_pre", r"$w_{\\rm pre}$ (mean jet weight over the Gyr before SFT)"),
                                   ("f_x", r"$f_x = E_x / (t_{\\rm anchor} - t_{\\rm SFT})$"),
                                   ("lag_onset", r"$t_{\\rm x1} - t_{\\rm SFT}$ [Gyr] (first X-ray state)")]):
        ax = axs[i, j]
        ecdf(ax, g.loc[~an, col], color="0.6", lw=1.8, label="rest")
        ecdf(ax, g.loc[an, col], color=c, lw=2.8, label="analogues")
        r_ = next(r for r in rows3 if r["box"] == b and r["quantity"] == col)
        ax.text(0.97, 0.06, f"p = {r_['p']:.1g}, AUC = {r_['auc']:.2f}", transform=ax.transAxes, ha="right", fontsize=8.5)
        ax.set_xlabel(xl); ax.set_ylim(0, 1); ax.grid(alpha=0.25, lw=0.5)
    axs[i, 0].set_ylabel("CDF")
    axs[i, 0].text(0.03, 0.96, f"{BOX_STYLE[b]['label']}: {int(an.sum())} analogues", transform=axs[i, 0].transAxes, va="top", fontsize=9.5)
    if i == 0:
        axs[0, 0].legend(loc="center right", fontsize=8)

HIST_CSV = os.path.join(OUT, "noxray_analogues_agnhistory.csv")
pd.DataFrame(rows3).to_csv(HIST_CSV, index=False)
print(f"\\ncontrasts -> {HIST_CSV}")
fig.tight_layout()
paper_save(fig, "noxray_analogues_agnhistory")
plt.show()
"""

NOX_6D_SETUP = """# ── Part 6d setup — the (age, f_dust) quadrants of noxray Parts 6 / 6c (their cuts and helpers; the parts themselves were
#    not ported) ──
import h5py
import warnings
from matplotlib.lines import Line2D

P6_AGE, P6_TAIL, P6_MIN = 2.0, -4.0, 5            # old (mass-weighted age [Gyr]), the dusty tail (log M_dust/M*), a group's minimum N
P6C_BOXES = ANALOG_BOXES + [NOX_BOX]
TG6C = np.arange(-3.0, 4.001, 0.25)
P6C_CLOCKS = [("t_agn", r"$t - t_{\\rm AGN\\,act}$ [Gyr]", r"AGN activation (first $f_{\\rm Edd} > 0$)"),
              ("t_jet", r"$t - t_{\\rm jet}$ [Gyr]", rf"jet activation ($\\log M_{{\\rm BH}} > {JET_LOGMBH:g}$, $f_{{\\rm Edd}} < {JET_FEDD:g}$)"),
              ("t_sft", r"$t - t_{\\rm SFT}$ [Gyr]", "SFT (quenching starts)")]
P6C_STYLE = {"old_dusty": ("#d7191c", 2.6), "young_dusty": ("#E69F00", 1.6), "old_dustpoor": ("#2c7bb6", 2.2), "young_dustpoor": ("0.55", 1.4)}
P6C_BAND = ("old_dusty", "old_dustpoor")
P6C_NBOOT = 500


def p6c_quad(gbox):
    # the plain 2x2 of the (age, lfd) plane at the Part 6 cuts
    old, dusty = gbox["age"].to_numpy(float) >= P6_AGE, gbox["lfd"].to_numpy(float) >= P6_TAIL
    return {"old_dusty": old & dusty, "young_dusty": ~old & dusty, "old_dustpoor": old & ~dusty, "young_dustpoor": ~old & ~dusty}


def interp6c(trel, y):
    ok = np.isfinite(trel) & np.isfinite(y)
    return np.interp(TG6C, trel[ok], y[ok], left=np.nan, right=np.nan) if ok.sum() >= 3 else np.full(len(TG6C), np.nan)
"""

NOX_6D_EDITS = [
    ('    path = str(products.path("ism_prediction_histories", box=b))\n'
     '    if not os.path.exists(path):\n'
     '        print(f"\\n{b}: {path} missing — paper_ism_prediction_boxes Part 6 builds it (cluster); skipped"); continue',
     '    path = str(products.path("anchor_histories", box=b))\n'
     '    if not os.path.exists(path):\n'
     '        print(f"\\n{b}: {path} missing — projects/pipeline/jobs/submit_anchor_histories.sh builds it (cluster); skipped"); continue'),
    ('KS6D = str(products.path("ks_tracks", sim="cis25", cls="_pt"))', 'KS6D = str(products.path("ks_tracks", sim="cis25"))'),
]


def nox():
    knobs_src, kn0, _ = extract_knobs(NOX_KNOBS, "nox")
    edits = ([("nox", 3, o, n) for o, n in NOX_P1_EDITS] + [("nox", 5, o, n) for o, n in NOX_P2_EDITS]
             + [("nox", 23, o, n) for o, n in NOX_6D_EDITS])
    spec = [("md", NOX_INTRO), ("code", knobs_src), ("code", NOX_SETUP),
            ("md", NOX_P1_MD), ("knobs", "nox", 3, 3, "nox"),
            ("knobs", "nox", 4, 7, "nox"),
            ("md", NOX_P3_MD), ("knobs_code", NOX_P3_CODE, "nox"),
            ("code", NOX_6D_SETUP), ("knobs", "nox", 22, 23, "nox")]
    return spec, edits, kn0


# ════════════════════════════════════════ feedback.ipynb ════════════════════════════════════════
FB_INTRO = """# Q3 — AGN feedback and mergers around the quenching (branch level, every box)

**The question (Q3).** What do the AGN and the mergers do to the cold gas and the dust after quenching?

- **Part 1 — the feedback around the quenching event** (view V10): the jet weight, the gated X-ray coupling, the gas
  gate and the Eddington ratio on the SFT clock and at G3's critical points (ignition, jet BH mass, jet criterion, SFT,
  gate, X-ray state, QT, anchor), under the two live divisions (fast / slow quenchers; the Q4 peel).
- **Part 2 — the 50 Mpc feedback variants**: the same box, resolution and selection with one AGN channel removed at a
  time (s50 / s50nox / s50noagn) on the ISM grid (view V7), and how far each variant's track sits from the observed
  detections.
- **Part 3 — the mergers** (new, G2): major / minor mergers from the star-ID links after the QT, and what they do to
  the post-quench dust, H$_2$ and dust-to-gas ratio: galaxies with and without a merger, and the tracks aligned on the
  merger.

Was: Part 1 = powderday_flux Part 2d (+ 2e, paper_figures Part 1, paper_xray Section 1, merged into V10); Part 2 =
paper_ism_prediction_boxes Part 4 on V7 (no $\\Sigma_{\\rm e}$ column: galaxy sizes are not used as observables). Not
ported (user 2026-12-01): ism Part 9 and its merges (pxr 5, nox 9), rdq V.1 and §8j-8n, agn Parts 9 / 11, ism Part 5,
pxr 5d (rejected divisions, or rewrites not wanted); agn 8 / 21 and kappa 9 / 12d / 13 are in Q4's origin.ipynb.
Inputs: `anchor_histories`, `critical_points`, `ism_prediction_catalogue`, `peel_labels`, `starid_links` (Part 3).
"""

FB_KNOBS = """# ── the knobs of feedback.ipynb (moved to params.toml [feedback] by the builder) ──
BOXES = ["cis100", "cis50", "cis25", "cis50nox"]
BOX_LABEL = {"cis100": "m100n1024", "cis50": "m50n512", "cis25": "m25n512", "cis50nox": "m50n512 s50nox (X-ray off)", "cis50noagn": "m50n512 s50noagn (AGN off)"}
# THE SAMPLE (view V1; Q2's values, no age cut)
MASS_FLOOR = 10.0
PASSIVE_FACTOR = 0.2
NGAS_MIN = 50
NSTAR_MIN = 500
DUST_TO_H2_MIN = 1e-15
MASS_MIN = 10.25
Z_MAX = None
AGE_MIN = None
DUSTY_CUT = -4.0
FLOOR = -6.5
SSFR_FLOOR = 1e-19
HE = 1.36
JET_LOGMBH = 7.5
JET_FEDD = 0.2
XRAY_FGAS_MAX = 0.2
W_FULL = 0.999
DROP_BROKEN = True
TOL = 0.4
# THE DIVISIONS (D4)
DIVISIONS = ["qmode", "peel"]
FAST_CUT = -1.25
QMODE_COLORS = {"fast": "#7b3294", "slow": "#a6761d"}
PEEL_GROUPS = ["dusty QGs", "dust-poor QGs"]
PEEL_COLORS = {"dusty QGs": "#d7191c", "dust-poor QGs": "#2c7bb6"}
PAPER_DPI = 300
# Part 1 (V10): the boxes drawn
V10_BOXES = ["cis100", "cis50", "cis25", "cis50nox"]
# Part 2: the 50 Mpc variants (cis50nojet is configured: add it here), the ISM-grid panels (no Sigma_e), the track bins
VARIANTS = ["cis50", "cis50nox", "cis50noagn"]
VARIANT_COLORS = {"cis50": "#009E73", "cis50nox": "#CC79A7", "cis50noagn": "#E69F00", "cis50nojet": "#56B4E9"}
P2_GRID = [[["age", "fdust"], ["ssfr", "fdust"]], [["age", "fh2"], ["ssfr", "fh2"]]]
P2_NBIN = 8
P2_NMIN = 3
P2_MIN_GAL = 6
# Part 3: the runs with star-ID links, the mass ratios, the window the mergers are counted in, the stack clock [Gyr]
MERGER_BOXES = ["cis25"]
MU_MINOR = 0.1
MU_MAJOR = 0.25
MERGER_AFTER = "qt"
MERGER_QS = ["lfd", "lfh2", "ldg"]
P3_LO = -1.0
P3_HI = 2.0
P3_STEP = 0.25
NMIN = 5
"""

FB_SETUP = """# ── setup: the knobs, the sample, the branch pass of every box (V1 + V10's events), the two divisions ──
from simbanator.io import params
globals().update(params.load("q3_agn_mergers", "feedback"))
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from simbanator import obs
from simbanator.histories import branch_pass
from simbanator.histories.branches import TRACKED, FEEDBACK, BRANCH_QUANTITIES
from simbanator.histories.events import regrid
from simbanator.histories.feedback import V10_EVENTS
from simbanator.io import output_dir, products
from simbanator.io.tables import read_table
from simbanator.plotting import save_figure
from simbanator.selection import anchor_sample, ism_columns
from simbanator.stats import mw_auc

OUT = str(output_dir("box_resolution", "q3_agn_mergers", "feedback"))
os.makedirs(OUT, exist_ok=True)
KEY = ["box", "snap", "gal_id"]


def paper_save(fig, stem):
    save_figure(fig, stem, OUT, prefix="q3_", dpi=PAPER_DPI)


CAT = read_table(products.require("ism_prediction_catalogue")).to_pandas()
for _c in ("snap", "gal_id"):
    CAT[_c] = CAT[_c].astype(int)
RULE = dict(mass_floor=MASS_FLOOR, passive_factor=PASSIVE_FACTOR, ngas_min=NGAS_MIN, nstar_min=NSTAR_MIN, dust_to_h2_min=DUST_TO_H2_MIN)
QM, _tolls = anchor_sample(CAT, rule=RULE, mass_min=MASS_MIN, z_max=Z_MAX, age_min=AGE_MIN, dusty_cut=DUSTY_CUT, floor=FLOOR,
                           he=HE, ssfr_floor=SSFR_FLOOR)
_pst = products.check("peel_labels")
PEEL = pd.read_csv(_pst["path"])[KEY + ["grp_peel"]] if _pst["status"] != "missing" else None
DIVS = {}
if "qmode" in DIVISIONS:
    DIVS["qmode"] = dict(col="qmode", order=["fast", "slow"], colors=QMODE_COLORS,
                         names={"fast": rf"fast quenchers ($\\log \\tau_q/t_{{\\rm QT}} < {FAST_CUT:g}$)", "slow": "slow quenchers"})
if "peel" in DIVISIONS and PEEL is not None:
    DIVS["peel"] = dict(col="grp_peel", order=list(PEEL_GROUPS), colors=PEEL_COLORS, names={g: g for g in PEEL_GROUPS})
elif "peel" in DIVISIONS:
    print("peel_labels missing: the peel division is skipped (the_split.ipynb with WRITE_PEEL_LABELS = true)")

RUNS = {}
for box in BOXES:
    st = {n: products.check(n, box=box) for n in ("anchor_histories", "critical_points")}
    if any(s["status"] == "missing" for s in st.values()):
        print(f"{box:9s} SKIPPED: " + ", ".join(f"{n} missing" for n, s in st.items() if s["status"] == "missing"))
        continue
    F, R = branch_pass(box, sample=QM, hist_file=st["anchor_histories"]["path"],
                       events=pd.read_csv(st["critical_points"]["path"]),
                       quantities=tuple(dict.fromkeys(TRACKED + FEEDBACK)), epochs=tuple(V10_EVENTS),
                       drop_broken=DROP_BROKEN, carry=["z", "age", "log_mstar", "lfd", "central"], he=HE, floor=FLOOR,
                       ssfr_floor=SSFR_FLOOR, passive_factor=PASSIVE_FACTOR, mass_floor=MASS_FLOOR, tol=TOL,
                       gate=XRAY_FGAS_MAX, jet_logmbh=JET_LOGMBH, jet_fedd=JET_FEDD, w_full=W_FULL)
    if not len(F):
        continue
    F["qmode"] = np.where(~np.isfinite(F["ltauq"]), None, np.where(F["ltauq"] < FAST_CUT, "fast", "slow"))
    if PEEL is not None:
        F = F.merge(PEEL[PEEL["box"] == box], on=KEY, how="left")
        F["grp_peel"] = F["grp_peel"].where(F["grp_peel"].isin(PEEL_GROUPS), None)
    RUNS[box] = (F, R)
    print(f"{box:9s} {len(F):5d} branch rows ({int(F['uniq'].sum())} galaxies): fast {int((F['qmode'] == 'fast').sum())}, "
          f"slow {int((F['qmode'] == 'slow').sum())}")
"""

FB_P1 = """# ── Part 1 — view V10: the feedback around the quenching event, under each division ──
from simbanator.plotting import view_feedback
V10_OUT = {}
for dv, D in DIVS.items():
    runs = {b: RUNS[b] for b in V10_BOXES if b in RUNS}
    V10_OUT[dv] = view_feedback(runs, D["col"], a=D["order"][0], b=D["order"][1], order=D["order"], names=D["names"],
                                colors=D["colors"], outdir=OUT, stem=f"q3_feedback_{dv}")
"""

FB_P2 = """# ── Part 2 — the 50 Mpc feedback variants on the ISM grid (view V7): one track per variant (its own quenched population
#    under the same rule), the observed galaxies, and how far each variant's track sits from the detections ──
from simbanator.plotting import view_ism_grid
P2_GROUPS = []
print(f"the 50 Mpc variants under the cuts (quenched, log M* > {MASS_MIN:g}):")
for v in VARIANTS:
    g, _ = anchor_sample(CAT[CAT["box"].astype(str).str.strip() == v], rule=RULE, mass_min=MASS_MIN, z_max=Z_MAX, age_min=AGE_MIN,
                         dusty_cut=DUSTY_CUT, floor=FLOOR, he=HE, ssfr_floor=SSFR_FLOOR)
    if not len(g):
        print(f"  {v:10s} no quenched galaxy in the catalogue cache (is the variant's ladder in ism_prediction_catalogue?)"); continue
    print(f"  {v:10s} N = {len(g):4d} over {g['snap'].nunique():2d} anchors; satellites {100 * (1 - g['central'].mean()):.0f} %; medians: "
          f"log M* {g['log_mstar'].median():.2f}, age {g['age'].median():.2f} Gyr, log sSFR {g['lssfr'].median():.2f}, "
          f"log f_dust {g['lfd'].median():.2f}, log f_H2 {g['lfh2'].median():.2f}, kappa_gas {g['kappa_gas'].median():.2f}")
    if len(g) >= P2_MIN_GAL:
        P2_GROUPS.append((v, ism_columns(g, he=HE), dict(color=VARIANT_COLORS.get(v, "0.3"), lw=2.8, label=f"{BOX_LABEL.get(v, v)} (N = {len(g)})")))
if not P2_GROUPS:
    print("nothing to draw: the variant catalogues are not in the catalogue cache")
else:
    _grid2 = [[tuple(p) for p in row] for row in P2_GRID]
    P2_OUT = view_ism_grid(P2_GROUPS, obs=obs.ism_observations(), grid=_grid2, nbins=P2_NBIN, nmin=P2_NMIN, outdir=OUT,
                           stem="q3_variants_m50")
    O = P2_OUT["rows"][P2_OUT["rows"]["kind"] == "obs_vs_track"]
    names = [n for n, _, _ in P2_GROUPS]
    print(f"\\nmeasured - track [dex] over the detections inside each track's x range (median, N): the variant closest to 0 puts "
          "its quenched galaxies where the data are")
    print(f"  {'panel':14s} " + " ".join(f"{n:>18s}" for n in names))
    for pan in sorted(set(O["panel"])):
        cells = []
        for n in names:
            d = O[(O["panel"] == pan) & (O["track"] == n)]["offset_dex"]
            cells.append(f"{d.median():+6.2f} (N={len(d):2d})" if len(d) else f"{'-':>13s}")
        print(f"  {pan:14s} " + " ".join(f"{c:>18s}" for c in cells))
    for lab, ys in (("dust panels", "fdust"), ("H2 panels", "fh2")):
        cells = []
        for n in names:
            d = O[O["panel"].astype(str).str.endswith("_" + ys) & (O["track"] == n)]["offset_dex"]
            cells.append(f"{d.abs().median():6.2f} (N={len(d):2d})" if len(d) else f"{'-':>13s}")
        print(f"  {'median |offset| ' + lab:>32s} " + " ".join(f"{c:>18s}" for c in cells))
"""

FB_P3 = """# ── Part 3 — the mergers (G2: histories.mergers.branch_mergers on the star-ID links; every progenitor, mu at the satellite's
#    peak mass; fragments re-accreted by the primary are not mergers): after the MERGER_AFTER event, galaxies with and
#    without a major / minor merger, the change of the dust, H2 and D/G from that event to the anchor, and the tracks
#    aligned on the first such merger ──
from simbanator.histories.mergers import branch_mergers
GRID3 = np.arange(P3_LO, P3_HI + 1e-9, P3_STEP)
_tcol = {"sft": "t_sft", "qt": "t_qt"}[MERGER_AFTER]
M3 = []
for box in [b for b in MERGER_BOXES if b in RUNS]:
    F, R = RUNS[box]
    for r in F[F["uniq"]].itertuples():
        s = R[r.ridx]
        t0 = getattr(r, _tcol)
        rec = dict(box=box, snap=r.snap, gal_id=r.gal_id, ridx=r.ridx, qmode=r.qmode, grp_peel=getattr(r, "grp_peel", None),
                   t0=t0, n_major=0, n_minor=0, t_first=np.nan, kind_first="")
        for q in MERGER_QS:
            a, b = getattr(r, f"{q}_{MERGER_AFTER}", np.nan), getattr(r, f"{q}_anc", np.nan)
            rec[f"d_{q}"] = b - a
        if np.isfinite(t0):
            M = branch_mergers(box, s["snap"], s["cat_idx"], mu_minor=MU_MINOR, mu_major=MU_MAJOR)
            M = M[M["kind"].isin(["major", "minor"])]
            tm = np.array([dict(zip(np.asarray(s["snap"], int), np.asarray(s["t"], float))).get(int(x), np.nan) for x in M["snap"]])
            post = np.isfinite(tm) & (tm > t0)
            rec["n_major"] = int((post & (M["kind"] == "major").to_numpy()).sum())
            rec["n_minor"] = int((post & (M["kind"] == "minor").to_numpy()).sum())
            if post.any():
                j = int(np.argmin(np.where(post, tm, np.inf)))
                rec["t_first"], rec["kind_first"] = float(tm[j]), str(M["kind"].iloc[j])
        M3.append(rec)
    print(f"{box}: mergers read on {int(F['uniq'].sum())} galaxies")
M3 = pd.DataFrame(M3)
if len(M3):
    M3["merged"] = (M3["n_major"] + M3["n_minor"]) > 0
    M3.to_csv(os.path.join(OUT, "q3_mergers_post_quench.csv"), index=False)
    print(f"\\nafter {MERGER_AFTER.upper()}: {int(M3['merged'].sum())} of {int(np.isfinite(M3['t0']).sum())} galaxies with an event had a "
          f"major / minor merger ({int((M3['n_major'] > 0).sum())} with a major)")
    for dv, D in DIVS.items():
        col = D["col"]
        print(f"\\n{dv}: the change from {MERGER_AFTER.upper()} to the anchor, merged vs not (median, N; Mann-Whitney p, AUC = P(merged > not))")
        fig, axs = plt.subplots(len(D["order"]), len(MERGER_QS), figsize=(4.8 * len(MERGER_QS), 3.6 * len(D["order"])), squeeze=False)
        for gi, g in enumerate(D["order"]):
            G = M3[(M3[col] == g) & np.isfinite(M3["t0"])]
            for qi, q in enumerate(MERGER_QS):
                ax = axs[gi][qi]
                a, b = G.loc[G["merged"], f"d_{q}"].dropna(), G.loc[~G["merged"], f"d_{q}"].dropna()
                auc, p, na, nb = mw_auc(G[f"d_{q}"], G["merged"])
                print(f"  {g:14s} d{q:5s}: merged {a.median():+.2f} (N {len(a)})  not {b.median():+.2f} (N {len(b)});  p = {p:.2g}, AUC = {auc:.2f}")
                bins = np.linspace(-3, 2, 26)
                if len(b):
                    ax.hist(b, bins=bins, density=True, color="0.6", alpha=0.6, label=f"no merger ({len(b)})")
                if len(a):
                    ax.hist(a, bins=bins, density=True, histtype="step", lw=2.4, color=D["colors"][g], label=f"merger ({len(a)})")
                ax.axvline(0, c="k", lw=0.8)
                ax.set_xlabel(rf"$\\Delta$ {BRANCH_QUANTITIES.get(q, q)}  ({MERGER_AFTER.upper()} $\\to$ anchor)")
                if qi == 0:
                    ax.set_ylabel(f"{D['names'][g]}\\nPDF")
                    ax.legend(frameon=False)
        fig.tight_layout(); paper_save(fig, f"mergers_delta_{dv}"); plt.show()
    # the tracks aligned on the first post-event merger (merged galaxies), major and minor apart
    fig, axs = plt.subplots(1, len(MERGER_QS), figsize=(4.8 * len(MERGER_QS), 3.8), squeeze=False)
    for qi, q in enumerate(MERGER_QS):
        ax = axs[0][qi]
        for kind, col_ in (("major", "#b2182b"), ("minor", "#2166ac")):
            S = M3[(M3["kind_first"] == kind)]
            A = np.array([regrid(np.asarray(RUNS[r.box][1][r.ridx]["t"], float) - r.t_first, RUNS[r.box][1][r.ridx][q], GRID3)
                          for r in S.itertuples()]) if len(S) else np.zeros((0, len(GRID3)))
            if not len(A):
                continue
            n = np.sum(np.isfinite(A), axis=0)
            with np.errstate(all="ignore"):
                med, lo, hi = (np.where(n >= NMIN, np.nanpercentile(A, p_, axis=0), np.nan) for p_ in (50, 25, 75))
            ax.plot(GRID3, med, color=col_, lw=2.4, label=f"first merger {kind} ({len(S)})")
            ax.fill_between(GRID3, lo, hi, color=col_, alpha=0.15, lw=0)
        ax.axvline(0, ls="--", c="k", lw=1)
        ax.set_xlabel(r"$t - t_{\\rm merger}$ [Gyr]"); ax.set_ylabel(BRANCH_QUANTITIES.get(q, q))
        if qi == 0:
            ax.legend(frameon=False)
    fig.tight_layout(); paper_save(fig, "mergers_aligned"); plt.show()
"""


def feedback():
    knobs_src, kn0, _ = extract_knobs(FB_KNOBS, "feedback")
    spec = [("md", FB_INTRO), ("code", knobs_src), ("code", FB_SETUP),
            ("md", "## Part 1 — the feedback around the quenching event (view V10)"), ("code", FB_P1),
            ("md", "## Part 2 — the 50 Mpc feedback variants (view V7)"), ("code", FB_P2),
            ("md", "## Part 3 — the mergers after the quenching (G2 star-ID links)"), ("code", FB_P3)]
    return spec, [], kn0


def assemble(spec, edits, section):
    knobs, real = [], []
    for piece in spec:
        if piece[0] == "knobs_code":
            s, kn, _ = extract_knobs(piece[1], piece[2])
            knobs += kn
            real.append(("code", s))
        else:
            real.append(piece)
    nb, kn2, _ = build(real, NBS, edits=edits)
    return nb, knobs + kn2.get(section, [])


def main():
    sections = {}
    for name, fn in (("nox", nox), ("feedback", feedback)):
        spec, edits, kn0 = fn()
        nb, kn = assemble(spec, edits, name)
        kn = kn0 + kn
        names = [k for k, _, _ in kn]
        dup = {k for k in names if names.count(k) > 1}
        assert not dup, f"[{name}] knobs defined twice: {dup}"
        sections[name] = kn
        save(nb, OUT / f"{name}.ipynb")
        print(f"{name}: {len(nb['cells'])} cells; [{name}] {len(kn)} knobs")
    write_params(OUT / "params.toml", sections, header=(
        "# Knobs of the Q3 notebooks (G8): each notebook reads its own section (simbanator.io.params.load). Values carried\n"
        "# over from the source notebooks on 2026-12-01; tune them here, never in the cells. TOML has no null: \"None\" = None."))


if __name__ == "__main__":
    main()
