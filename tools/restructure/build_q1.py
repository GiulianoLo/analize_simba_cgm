"""Step 7, Q1 (projects/q1_environment): the environment and the assembly history of the quenched galaxies (2026-12-01).

    python tools/restructure/build_q1.py          # writes projects/q1_environment/environment.ipynb + params.toml

User decisions 2026-12-01 (process map Q1):
- the environment parts of residual_dust_quenching are mined into ONE notebook on the shared products: V.3 (§7b-7h,
  CGM reservoir + satellites by halo mass), Part 8 (§7i central / satellite, §7L infall, §7N overdensity), V.9 §8
  setup + 8a (SHMR residual) + 8b (matched twins), 8c / 8d (the ordering env -> AGN -> quench, the halo mass around
  the triggers) and §8h's central / N_sat part. §8e-8g (generic event stacks) are views V1 / V11; §8i goes to Q5,
  §8j-8n to Q3;
- the mergers are G2's star-ID mergers (histories.mergers.branch_mergers), not merger_tracking's search-sphere
  companions (merger_tracking.ipynb is deleted in step 8);
- quench_mode_vs_sigma_gas Part 4a (the novel-sample restriction) is the branch pass's de-duplication (``uniq``).
The measures were lifted in G5 (histories.environment); the code that is used once stays in the notebook. New cells
are written here (no source cell is copied whole: the sources live on residual_dust's own progenitor index).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from nbsplit import build, save, write_params, extract_knobs  # noqa: E402

OUT = ROOT / "projects" / "q1_environment"

INTRO = """# Q1 — the environment and the assembly history of the quenched galaxies

**The question (Q1).** Where do the quenched galaxies live and how were they assembled: are the fast quenchers (SIMBA's
fast mode, $\\log \\tau_q/t_{\\rm QT}$ < `FAST_CUT`) the ones that fell into groups, sit in under-massive halos for their
stars, or merged before they quenched?

The division is the live one, **the quenching mode** (fast / slow from the G3 critical points); every figure compares
the two at the critical points (ignition, jet, SFT, QT, anchor) or on a clock aligned on a trigger.

- **Part 1 — the environment at the critical points**, one column per halo-mass bin of the anchor: the central
  fraction, the satellites and their gas / dust, the satellite-corrected CGM, its temperature, the local overdensity.
- **Part 2 — did quenching start on infall?** The infall time (the first persistent satellite phase in a halo above
  `INFALL_LOGMH`) against the SFT.
- **Part 3 — the mass degeneracy**: the offset from the stellar-to-halo-mass ridge, and matched fast / slow twins at
  fixed ($M_\\star$, $M_{\\rm halo}$) with the partial correlations.
- **Part 4 — the ordering env -> AGN -> quench**: stacks aligned on the AGN ignition, the infall and the QT; the
  lead-lag distributions; the halo mass at the triggers; the backsplash count.
- **Part 5 — the mergers** (G2: star-ID links, every progenitor): major / minor mergers around the SFT.

Inputs: `anchor_histories` + `critical_points` (view V1's branch pass), `environment_histories` (G5, built by
`sbatch projects/pipeline/jobs/submit_environment_histories.sh <box>`), `starid_links` (Part 5),
`ism_prediction_catalogue` (the sample). A box without `environment_histories` is skipped (and said).

**What changed against residual_dust_quenching** (mined 2026-12-01; the section numbers are that notebook's):
- every box, every anchor of the catalogue ladder (one row per galaxy: the branch pass's `uniq`, which is also
  quench_mode Part 4a's novel-sample restriction), not the z = 0 sample of m100 alone;
- the chains are the star-ID `anchor_histories`, the events G3's `critical_points` (D1); the stages are G3's
  (ignition = the first radiative state, not §8c's half-peak BHAR; no sf_peak / z0 stage: the anchor);
- §7N's overdensity is **not reproduced on purpose**: it folded 69 % of the volume (box `BOX x 1000` "kpc/h" against
  h-less positions); the product uses the catalogue's own box;
- §8b's `E_AGN` driver is not carried (no integrated AGN energy on the branch pass); nor §8b's `R_gas/R_*` (no
  size ratio: caesar half-mass radii of few-particle galaxies are not an observer's size);
- §8h's DTM is Q2's and its dust split Q4's: only the central fraction and N_sat stay, on the fast / slow split;
- the figures follow the paper style (no titles, full run names, the numbers printed).
"""

KNOBS = """# ── the knobs of this notebook (moved to params.toml [environment] by the builder) ──
# the runs (each needs anchor_histories + critical_points + environment_histories)
BOXES = ["cis100", "cis50", "cis25", "cis50nox"]
# THE SAMPLE (view V1, the m25 quenched rule on the catalogue cache; Q4's values)
MASS_FLOOR = 10.0
PASSIVE_FACTOR = 0.2
NGAS_MIN = 50
NSTAR_MIN = 500
DUST_TO_H2_MIN = 1e-15
# log M* strictly above this
MASS_MIN = 10.25
# anchors at or below this redshift (None = every anchor)
Z_MAX = None
# no age cut: Q1 asks where every quenched galaxy lives (Q4 cuts at 1.5 Gyr)
AGE_MIN = None
DUSTY_CUT = -4.0
FLOOR = -6.5
SSFR_FLOOR = 1e-19
HE = 1.36
JET_LOGMBH = 7.5
JET_FEDD = 0.2
XRAY_FGAS_MAX = 0.2
W_FULL = 0.999
# drop the chains critical_points flags broken
DROP_BROKEN = True
# Gyr, an event is read at the nearest snapshot within this
TOL = 0.4
# THE DIVISION: fast quencher = log10(tau_q / t_QT) below this
FAST_CUT = -1.25
QMODE_COLORS = {"fast": "#7b3294", "slow": "#a6761d"}
# the halo-mass bins of the anchor, log10 M_halo [Msun] (residual_dust §7 HMASS_BIN_EDGES)
HM_EDGES = [11.5, 12.0, 13.0, 14.5, 99.0]
HM_LABELS = ["11.5-12", "12-13", "13-14.5", ">=14.5"]
# the critical points of Parts 1 / 3
EPOCHS = ["ign", "jet", "sft", "qt", "anc"]
# Part 1: the environment quantities at the critical points (histories.environment.ENV_QUANTITIES); the ones in
# P1_FRACTIONS are 0/1 indicators drawn as fractions with their Beta band
P1_QS = ["cen", "nsat", "lmsat_gas", "lmsat_dust", "lmcgm", "lfcgm", "ltcgm", "lod", "lsign", "dcen"]
P1_FRACTIONS = ["cen"]
# a point needs this many galaxies
NMIN = 5
NBOOT = 300
SEED = 22
# Part 2: infall = the first persistent satellite phase in a halo above this (residual_dust §7L CLUSTER_LOGMH)
INFALL_LOGMH = 13.0
# snapshots the satellite phase must last (§7L SAT_PERSIST)
INFALL_PERSIST = 2
# Gyr: |t_SFT - t_infall| below this = "quenching starts on entry" (§7L SYNC_TOL_GYR)
SYNC_TOL = 0.5
# Part 3: the event the masses are read at (§8a / §8b ANCHOR), the twin tolerance (§8b TOL_STD)
P3_EVENT = "qt"
TWIN_TOL = 0.6
# Part 4: the clock window [Gyr], its step, the quantities stacked (branch + environment series)
P4_LO = -2.0
P4_HI = 2.0
P4_STEP = 0.25
P4_QS = ["lssfr", "lmdot", "lmhalo", "cen", "nsat"]
# Part 5: the runs with star-ID links (cis50 / cis50nox chains are caesar progen: no links); the mass ratios
# (histories.mergers defaults) and the window before the SFT [Gyr]
MERGER_BOXES = ["cis25"]
MU_MINOR = 0.1
MU_MAJOR = 0.25
MERGER_PRE = 2.0
PAPER_DPI = 300
PAPER_RC = {"font.size": 15, "axes.labelsize": 17, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 12, "pdf.fonttype": 42}
"""

SETUP = """# ── setup: the knobs (params.toml [environment]), the sample, the branch pass with the environment, the division ──
from simbanator.io import params
globals().update(params.load("q1_environment", "environment"))
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, fisher_exact, wilcoxon, ks_2samp
from simbanator import stats
from simbanator.histories import branch_pass
from simbanator.histories.branches import TRACKED, FEEDBACK
from simbanator.histories.events import regrid, EVENTS
from simbanator.histories.branches import read_at
from simbanator.histories.environment import (ENV_QUANTITIES, attach_environment, shmr_residual, matched_twins)
from simbanator.io import output_dir, products
from simbanator.io.tables import read_table
from simbanator.plotting import save_figure
from simbanator.plotting.division import RUN_NAME, EPOCH_LABEL, QLABEL
from simbanator.selection import anchor_sample

OUT = str(output_dir("box_resolution", "q1_environment"))
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update(PAPER_RC)
QMODES = ["fast", "slow"]
QNAME = {"fast": rf"fast ($\\log \\tau_q/t_{{\\rm QT}} < {FAST_CUT:g}$)", "slow": "slow"}
_LAB = {**QLABEL, **ENV_QUANTITIES, "cen": "central fraction"}


def qlab(q):
    return _LAB.get(q, q)


def save(fig, stem):
    save_figure(fig, stem, OUT, prefix="q1_", dpi=PAPER_DPI)


# the sample (view V1): the quenched anchors of the catalogue cache
CAT = read_table(products.require("ism_prediction_catalogue")).to_pandas()
QM, _tolls = anchor_sample(CAT, rule=dict(mass_floor=MASS_FLOOR, passive_factor=PASSIVE_FACTOR, ngas_min=NGAS_MIN,
                                          nstar_min=NSTAR_MIN, dust_to_h2_min=DUST_TO_H2_MIN),
                           mass_min=MASS_MIN, z_max=Z_MAX, age_min=AGE_MIN, dusty_cut=DUSTY_CUT, floor=FLOOR, he=HE,
                           ssfr_floor=SSFR_FLOOR)
print(f"QM: {len(QM)} quenched anchors (" + ", ".join(f"{c}: -{n}" for c, n in _tolls) + ")")

# the branch pass of every box (V1) + the environment series (G5) on the same chains
B = {}
for box in BOXES:
    st = {n: products.check(n, box=box) for n in ("anchor_histories", "critical_points", "environment_histories")}
    miss = [n for n, s in st.items() if s["status"] == "missing"]
    if miss:
        print(f"{box:9s} SKIPPED: missing " + ", ".join(miss))
        continue
    F, R = branch_pass(box, sample=QM, hist_file=st["anchor_histories"]["path"],
                       events=pd.read_csv(st["critical_points"]["path"]),
                       quantities=tuple(dict.fromkeys(TRACKED + FEEDBACK)), epochs=tuple(EPOCHS),
                       drop_broken=DROP_BROKEN, carry=["z", "age", "log_mstar", "lfd", "central"], he=HE, floor=FLOOR,
                       ssfr_floor=SSFR_FLOOR, passive_factor=PASSIVE_FACTOR, mass_floor=MASS_FLOOR, tol=TOL,
                       gate=XRAY_FGAS_MAX, jet_logmbh=JET_LOGMBH, jet_fedd=JET_FEDD, w_full=W_FULL)
    if not len(F):
        continue
    F, R = attach_environment(F, R, box, env_file=st["environment_histories"]["path"],
                              quantities=tuple(dict.fromkeys(P1_QS + ["lmhalo"])), epochs=tuple(EPOCHS), tol=TOL,
                              logmh_min=INFALL_LOGMH, persist=INFALL_PERSIST)
    F = F[F["uniq"]].reset_index(drop=True)            # one row per galaxy (also quench_mode Part 4a's novel sample)
    F["qmode"] = np.where(~np.isfinite(F["ltauq"]), None, np.where(F["ltauq"] < FAST_CUT, "fast", "slow"))
    F["hbin"] = np.digitize(F["lmhalo_anc"].to_numpy(float), HM_EDGES) - 1
    F.loc[~np.isfinite(F["lmhalo_anc"]) | (F["hbin"] >= len(HM_LABELS)), "hbin"] = -1
    B[box] = (F, R)
    print(f"{box:9s} {len(F):5d} galaxies: fast {int((F['qmode'] == 'fast').sum())}, slow {int((F['qmode'] == 'slow').sum())},"
          f" no event {int(F['qmode'].isna().sum())};  halo bins " + ", ".join(
              f"{l} {int((F['hbin'] == k).sum())}" for k, l in enumerate(HM_LABELS)))
BOXES_OK = list(B)
"""

PART1 = """# ── Part 1 — the environment at the critical points, fast vs slow, one column per halo-mass bin of the anchor
#    (residual_dust §7b-7h V.3, §7i V.5, §7N V.7). A fraction (P1_FRACTIONS) is the mean with its Beta band, every
#    other quantity the median with its bootstrap band; a point needs NMIN galaxies. ──
def point(v, frac=False):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < NMIN:
        return np.nan, np.nan, np.nan, len(v)
    if frac:
        p, lo, hi = stats.beta_interval(int(np.sum(v > 0.5)), len(v))
        return p, p - lo, hi - p, len(v)
    rng = np.random.default_rng(SEED)
    bs = np.array([np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(NBOOT)])
    m = float(np.median(v))
    return m, m - np.percentile(bs, 16), np.percentile(bs, 84) - m, len(v)


P1_ROWS = []
for box in BOXES_OK:
    F, _ = B[box]
    cols = [(k, l) for k, l in enumerate(HM_LABELS) if ((F["hbin"] == k) & F["qmode"].notna()).sum() >= 2 * NMIN]
    if not cols:
        print(f"{box}: no halo-mass bin with {2 * NMIN} galaxies")
        continue
    fig, axs = plt.subplots(len(P1_QS), len(cols), figsize=(4.6 * len(cols) + 1.2, 2.9 * len(P1_QS)), squeeze=False,
                            sharex=True, sharey="row")
    xs = np.arange(len(EPOCHS))
    for ci, (k, lab) in enumerate(cols):
        for ri, q in enumerate(P1_QS):
            ax = axs[ri][ci]
            for j, g in enumerate(QMODES):
                m = (F["hbin"] == k) & (F["qmode"] == g)
                P = [point(F.loc[m, f"{q}_{ep}"], q in P1_FRACTIONS) if f"{q}_{ep}" in F else (np.nan,) * 3 + (0,)
                     for ep in EPOCHS]
                y, lo, hi, n = (np.array(c) for c in zip(*P))
                ax.errorbar(xs + (j - 0.5) * 0.14, y, yerr=[lo, hi], ls="-", marker="o", ms=6, capsize=3, lw=1.6,
                            color=QMODE_COLORS[g], label=f"{QNAME[g]}" if (ri == 0 and ci == 0) else None)
                for ep, yy, nn in zip(EPOCHS, y, n):
                    P1_ROWS.append(dict(box=box, hbin=lab, q=q, epoch=ep, qmode=g, y=yy, n=int(nn)))
            if q in P1_FRACTIONS:
                ax.set_ylim(-0.03, 1.05)
            if ci == 0:
                ax.set_ylabel(qlab(q))
            ax.tick_params(direction="in", top=True, right=True)
        axs[0][ci].text(0.03, 0.96, rf"$\\log M_{{\\rm halo}}$ {lab}", transform=axs[0][ci].transAxes, va="top")
        axs[-1][ci].set_xticks(xs); axs[-1][ci].set_xticklabels([EPOCH_LABEL.get(e, e) for e in EPOCHS], rotation=20)
    axs[0][0].legend(loc="lower left", frameon=False)
    axs[0][-1].text(0.97, 0.96, RUN_NAME.get(box, box), transform=axs[0][-1].transAxes, ha="right", va="top")
    fig.tight_layout()
    save(fig, f"env_at_events_{box}")
    plt.show()

P1 = pd.DataFrame(P1_ROWS)
P1.to_csv(os.path.join(OUT, "q1_env_at_events.csv"), index=False)
# the test per event, every halo bin together: Mann-Whitney fast vs slow (Fisher for the fractions)
print(f"fast vs slow at each critical point, all halo masses (p: Mann-Whitney, Fisher for {P1_FRACTIONS}):")
for box in BOXES_OK:
    F, _ = B[box]
    print(f"  {RUN_NAME.get(box, box)}")
    for q in P1_QS:
        cells = []
        for ep in EPOCHS:
            c = f"{q}_{ep}"
            a, b = (F.loc[F["qmode"] == g, c].dropna().to_numpy(float) if c in F else np.zeros(0) for g in QMODES)
            if min(len(a), len(b)) < NMIN:
                cells.append(f"{'-':>22s}"); continue
            if q in P1_FRACTIONS:
                p = fisher_exact([[int((a > 0.5).sum()), int((a <= 0.5).sum())], [int((b > 0.5).sum()), int((b <= 0.5).sum())]])[1]
                cells.append(f"{a.mean():6.2f} {b.mean():6.2f} p={p:7.1g}")
            else:
                cells.append(f"{np.median(a):6.2f} {np.median(b):6.2f} p={mannwhitneyu(a, b).pvalue:7.1g}")
        print(f"    {q:11s} " + " ".join(cells))
print("    (columns: " + ", ".join(EPOCHS) + "; each = fast, slow, p)")
"""

PART2 = """# ── Part 2 — did quenching start on infall? (residual_dust §7L V.6) t_infall = the first persistent satellite phase in a
#    halo above INFALL_LOGMH (histories.environment.infall_time, set by attach_environment) against the SFT / QT ──
fig, axs = plt.subplots(len(BOXES_OK), 3, figsize=(17, 4.6 * len(BOXES_OK)), squeeze=False)
for bi, box in enumerate(BOXES_OK):
    F, R = B[box]
    ti, ts, tq = (F[c].to_numpy(float) for c in ("t_infall", "t_sft", "t_qt"))
    has = np.isfinite(ti)
    IND = {"ever infell": has, "infall before QT": has & (ti <= tq), "infall before SFT": has & (ti <= ts),
           f"sync (< {SYNC_TOL:g} Gyr)": has & (np.abs(ts - ti) < SYNC_TOL)}
    mf, ms = (F["qmode"] == "fast").to_numpy(), (F["qmode"] == "slow").to_numpy()
    print(f"{RUN_NAME.get(box, box)}: infall in a halo > 10^{INFALL_LOGMH:g}, {INFALL_PERSIST} snapshots  (fast N = {mf.sum()}, slow N = {ms.sum()})")
    for name, ind in IND.items():
        a, c = int((ind & mf).sum()), int((ind & ms).sum())
        p = fisher_exact([[a, mf.sum() - a], [c, ms.sum() - c]])[1] if mf.sum() and ms.sum() else np.nan
        print(f"  {name:22s} fast {a / max(mf.sum(), 1):5.2f}  slow {c / max(ms.sum(), 1):5.2f}  Fisher p = {p:.2g}")
    d = F["dt_sft_infall"].to_numpy(float)
    df, ds = d[mf & np.isfinite(d)], d[ms & np.isfinite(d)]
    if min(len(df), len(ds)) > 2:
        print(f"  median t_SFT - t_infall: fast {np.median(df):+.2f}, slow {np.median(ds):+.2f} Gyr (KS p = {ks_2samp(df, ds).pvalue:.2g})")
    # backsplash: galaxies central again after their infall (the assigned halo mass falls back)
    nrev = sum(1 for i in np.flatnonzero(has) if np.any(np.asarray(R[F["ridx"].iloc[i]]["cen"])[R[F["ridx"].iloc[i]]["t"] > ti[i]] == 1.0))
    print(f"  backsplash: {nrev} / {int(has.sum())} central again at least once after t_infall")
    ax = axs[bi]
    for g, m in (("fast", mf), ("slow", ms)):
        mm = m & has
        ax[0].scatter(ti[mm], ts[mm], s=20, color=QMODE_COLORS[g], alpha=0.6, label=f"{QNAME[g]} ({mm.sum()})")
    lim = [0, np.nanmax(F["t_anchor"])]
    ax[0].plot(lim, lim, "k--", lw=1); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    ax[0].set_xlabel(r"$t_{\\rm infall}$ [Gyr]"); ax[0].set_ylabel(r"$t_{\\rm SFT}$ [Gyr]"); ax[0].legend(frameon=False)
    ax[0].text(0.97, 0.04, RUN_NAME.get(box, box), transform=ax[0].transAxes, ha="right")
    bins = np.linspace(-6, 6, 25)
    for g, v in (("fast", df), ("slow", ds)):
        if len(v):
            ax[1].hist(v, bins=bins, color=QMODE_COLORS[g], alpha=0.5, density=True)
    ax[1].axvline(0, c="k", lw=1); ax[1].axvspan(0, SYNC_TOL, color="0.85")
    ax[1].set_xlabel(r"$t_{\\rm SFT} - t_{\\rm infall}$ [Gyr]"); ax[1].set_ylabel("PDF")
    x = np.arange(len(IND))
    for j, (g, m) in enumerate((("fast", mf), ("slow", ms))):
        ax[2].bar(x + (j - 0.5) * 0.36, [ind[m].mean() if m.sum() else np.nan for ind in IND.values()], 0.36, color=QMODE_COLORS[g])
    ax[2].set_xticks(x); ax[2].set_xticklabels([n.replace(" ", "\\n", 1) for n in IND]); ax[2].set_ylim(0, 1.05)
    ax[2].set_ylabel("fraction")
fig.tight_layout()
save(fig, "infall")
plt.show()
"""

PART3 = """# ── Part 3 — the M*-M_halo degeneracy (residual_dust V.9: §8 setup, 8a, 8b). dlmh_<event> = the offset from the
#    running-median SHMR ridge in redshift bins (attach_environment -> histories.environment.shmr_residual) ──
P3_DRIVERS = {"lmdot": r"$\\log \\dot M_{\\rm BH}$", "lfd": r"$\\log M_{\\rm dust}/M_\\star$", "lfh2": r"$\\log M_{\\rm H_2}/M_\\star$",
              "lod": r"$\\log (1+\\delta)$"}   # no size ratio (user 2026-12-01: caesar half-mass sizes of few-particle galaxies)
ev = P3_EVENT
for box in BOXES_OK:
    F, _ = B[box]
    if f"dlmh_{ev}" not in F:
        print(f"{box}: no SHMR residual at {ev}"); continue
    mf, ms = (F["qmode"] == "fast").to_numpy(), (F["qmode"] == "slow").to_numpy()
    x, y, d = (F[f"{c}_{ev}"].to_numpy(float) for c in ("lms", "lmhalo", "dlmh"))
    print(f"\\n{RUN_NAME.get(box, box)} at {EPOCH_LABEL.get(ev, ev)}:")
    for e in EPOCHS:
        if f"dlmh_{e}" in F:
            a, b = (F.loc[F["qmode"] == g, f"dlmh_{e}"].dropna() for g in QMODES)
            if min(len(a), len(b)) > 2:
                print(f"  dlog M_halo at {e:4s}: fast {a.median():+.3f}  slow {b.median():+.3f}  MW p = {mannwhitneyu(a, b).pvalue:.2g}")
    # §8a: the plane with its ridges, the residual, the residual against the BH feeding and the environment
    _R = B[box][1]
    zev = np.array([read_at(_R[ri]["t"], _R[ri]["z"], te, TOL) if np.isfinite(te) else np.nan
                    for ri, te in zip(F["ridx"].to_numpy(int), F[EVENTS[ev][0]].to_numpy(float))])
    _, ridge = shmr_residual(x, y, zev)           # the ridge attach_environment built dlmh on (redshift at the event)
    fig, ax = plt.subplots(1, 4, figsize=(22, 5))
    for zlo, zhi, mids, meds in sorted(ridge.values(), key=lambda t: t[0]):
        ax[0].plot(mids, meds, "--", lw=1.6, color="0.3")
    for g, m in (("fast", mf), ("slow", ms)):
        ax[0].scatter(x[m], y[m], s=14, color=QMODE_COLORS[g], alpha=0.6, label=QNAME[g])
        v = d[m & np.isfinite(d)]
        if len(v):
            ax[1].hist(v, bins=20, color=QMODE_COLORS[g], alpha=0.5, density=True)
        for axi, q in ((ax[2], "lmdot"), (ax[3], "lod")):
            yy = F[f"{q}_{ev}"].to_numpy(float) if f"{q}_{ev}" in F else np.full(len(F), np.nan)
            axi.scatter(d[m], yy[m], s=12, color=QMODE_COLORS[g], alpha=0.5)
            ok = m & np.isfinite(d) & np.isfinite(yy)
            if ok.sum() >= 12:
                e_ = np.nanpercentile(d[ok], np.linspace(0, 100, 7))
                cx = 0.5 * (e_[:-1] + e_[1:]); k_ = np.clip(np.digitize(d[ok], e_) - 1, 0, 5)
                axi.plot(cx, [np.median(yy[ok][k_ == j]) if (k_ == j).any() else np.nan for j in range(6)], "-o",
                         color=QMODE_COLORS[g], lw=2.2)
    ax[0].set_xlabel(r"$\\log M_\\star$"); ax[0].set_ylabel(r"$\\log M_{\\rm halo}$"); ax[0].legend(frameon=False)
    ax[0].text(0.97, 0.04, RUN_NAME.get(box, box), transform=ax[0].transAxes, ha="right")
    ax[1].axvline(0, ls=":", c="k"); ax[1].set_xlabel(r"$\\Delta \\log M_{\\rm halo}$ at fixed $M_\\star$"); ax[1].set_ylabel("PDF")
    for axi, q in ((ax[2], "lmdot"), (ax[3], "lod")):
        axi.axvline(0, ls=":", c="k"); axi.set_xlabel(r"$\\Delta \\log M_{\\rm halo}$"); axi.set_ylabel(qlab(q) if q != "lmdot" else P3_DRIVERS[q])
    fig.tight_layout()
    save(fig, f"shmr_residual_{box}")
    plt.show()
    # §8b: every fast galaxy matched to its nearest slow twin in the standardised (log M*, log M_halo) plane
    ia, ib, dist = matched_twins(x, y, mf, ms, tol_std=TWIN_TOL)
    print(f"  {len(ia)} fast <-> slow twins (of {int((mf & np.isfinite(x) & np.isfinite(y)).sum())} fast; tolerance {TWIN_TOL:g} std)"
          + (f", median mass mismatch {np.median(np.hypot(x[ia] - x[ib], y[ia] - y[ib])):.3f} dex" if len(ia) else ""))
    if len(ia) >= 3:
        fig, axs = plt.subplots(1, len(P3_DRIVERS), figsize=(3.6 * len(P3_DRIVERS), 3.8))
        for axi, (q, lab) in zip(axs, P3_DRIVERS.items()):
            c = f"{q}_{ev}"
            if c not in F:
                axi.set_visible(False); continue
            v = F[c].to_numpy(float); diff = v[ia] - v[ib]; diff = diff[np.isfinite(diff)]
            if len(diff) < 3:
                axi.set_visible(False); continue
            axi.hist(diff, bins=15, color="0.6", edgecolor="k"); axi.axvline(0, ls=":", c="k")
            axi.axvline(np.median(diff), c="#d7191c", lw=2); axi.set_xlabel(f"{lab}: fast - slow twin")
            try:
                p = wilcoxon(diff).pvalue
            except ValueError:
                p = np.nan
            print(f"    twin difference {q:6s}: median {np.median(diff):+.3f}  Wilcoxon p = {p:.2g}  (N = {len(diff)})")
        fig.tight_layout()
        save(fig, f"matched_twins_{box}")
        plt.show()
    # does each driver predict "fast" once both masses are regressed out?
    fast01 = np.where(mf, 1.0, np.where(ms, 0.0, np.nan))
    for q in P3_DRIVERS:
        if f"{q}_{ev}" in F:
            r, n = stats.partial_corr(fast01, F[f"{q}_{ev}"].to_numpy(float), [x, y])
            print(f"    partial r(fast, {q:6s} | log M*, log M_halo) = {r:+.3f}  (N = {n})")
"""

PART4 = """# ── Part 4 — the ordering env -> AGN -> quench (residual_dust §8c, §8d, §8h's central / N_sat): every quantity of
#    P4_QS on clocks aligned on the AGN ignition (G3's t_ign), the infall (t_infall) and the QT; median per group with
#    the 25-75 % band of the galaxies; the halo mass also per galaxy relative to its value at the trigger ──
GRID = np.arange(P4_LO, P4_HI + 1e-9, P4_STEP)
CLOCKS = [("t_ign", r"t - t_{\\rm ign}"), ("t_infall", r"t - t_{\\rm infall}"), ("t_qt", r"t - t_{\\rm QT}")]


def stack(F, R, q, tcol, rel=False):
    out = np.full((len(F), len(GRID)), np.nan)
    for i, (te, ri) in enumerate(zip(F[tcol].to_numpy(float), F["ridx"].to_numpy(int))):
        if np.isfinite(te):
            t, y = np.asarray(R[ri]["t"], float), np.asarray(R[ri][q], float)
            out[i] = regrid(t - te, y, GRID)
            if rel:                                   # each galaxy relative to its own value at the trigger
                out[i] -= regrid(t - te, y, [0.0])[0]
    return out


P4_ROWS = []
for box in BOXES_OK:
    F, R = B[box]
    qs = [q for q in P4_QS if q in R[0]] + (["lmhalo_rel"] if "lmhalo" in R[0] else [])
    fig, axs = plt.subplots(len(qs), len(CLOCKS), figsize=(5.2 * len(CLOCKS), 2.8 * len(qs)), squeeze=False, sharex=True, sharey="row")
    for ci, (tcol, tl) in enumerate(CLOCKS):
        for ri, q in enumerate(qs):
            ax = axs[ri][ci]
            for g in QMODES:
                m = (F["qmode"] == g).to_numpy()
                A = stack(F[m], R, q.replace("_rel", ""), tcol, rel=q.endswith("_rel"))
                n = np.sum(np.isfinite(A), axis=0)
                with np.errstate(all="ignore"):
                    med, lo, hi = (np.where(n >= NMIN, np.nanpercentile(A, p, axis=0), np.nan) for p in (50, 25, 75))
                ax.plot(GRID, med, color=QMODE_COLORS[g], lw=2.2, label=f"{QNAME[g]}" if ri == 0 and ci == 0 else None)
                ax.fill_between(GRID, lo, hi, color=QMODE_COLORS[g], alpha=0.15, lw=0)
                P4_ROWS += [dict(box=box, clock=tcol, q=q, qmode=g, t=t_, y=y_, n=int(n_)) for t_, y_, n_ in zip(GRID, med, n)]
            ax.axvline(0, ls="--", c="k", lw=1)
            if q.endswith("_rel"):
                ax.axhline(0, ls=":", c="0.5")
            if ci == 0:
                ax.set_ylabel(r"$\\Delta \\log M_{\\rm halo}$ (rel. trigger)" if q == "lmhalo_rel" else qlab(q))
            ax.tick_params(direction="in", top=True, right=True)
        axs[-1][ci].set_xlabel(f"${tl}$ [Gyr]")
    axs[0][0].legend(frameon=False, loc="lower left")
    axs[0][-1].text(0.97, 0.94, RUN_NAME.get(box, box), transform=axs[0][-1].transAxes, ha="right", va="top")
    fig.tight_layout()
    save(fig, f"event_stacks_{box}")
    plt.show()
    # the lead-lag: t_QT - t_ign (> 0: the AGN leads the quench), t_ign - t_infall (> 0: the infall leads the AGN)
    lag_q, lag_e = F["t_qt"] - F["t_ign"], F["t_ign"] - F["t_infall"]
    print(f"\\n{RUN_NAME.get(box, box)}: the lead-lag [Gyr], median fast / slow (N), Mann-Whitney p")
    for name, L in (("t_QT - t_ign", lag_q), ("t_ign - t_infall", lag_e)):
        a, b = (L[F["qmode"] == g].dropna() for g in QMODES)
        if min(len(a), len(b)) > 2:
            print(f"  {name:17s} fast {a.median():+.2f} ({len(a)})  slow {b.median():+.2f} ({len(b)})  p = {mannwhitneyu(a, b).pvalue:.2g}")
    # by SHMR branch at QT (is it the under-massive halos?)
    if "dlmh_qt" in F:
        br = np.where(F["dlmh_qt"] < 0, "under-massive halo", np.where(F["dlmh_qt"] >= 0, "over-massive halo", ""))
        for g in QMODES:
            for b_ in ("under-massive halo", "over-massive halo"):
                v = lag_q[(F["qmode"] == g) & (br == b_)].dropna()
                if len(v):
                    print(f"    t_QT - t_ign, {g} / {b_:18s}: {v.median():+.2f}  (N = {len(v)})")
    # the halo mass AT each trigger
    for tcol, _ in CLOCKS[:2]:
        vals = {g: stack(F[F["qmode"] == g], R, "lmhalo", tcol)[:, np.argmin(np.abs(GRID))] for g in QMODES}
        a, b = (v[np.isfinite(v)] for v in vals.values())
        if min(len(a), len(b)) > 2:
            print(f"  log M_halo at {tcol}: fast {np.median(a):.2f} ({len(a)})  slow {np.median(b):.2f} ({len(b)})  p = {mannwhitneyu(a, b).pvalue:.2g}")
pd.DataFrame(P4_ROWS).to_csv(os.path.join(OUT, "q1_event_stacks.csv"), index=False)
"""

PART5 = """# ── Part 5 — the mergers (G2: histories.mergers.branch_mergers on the star-ID links; every progenitor, mu at the
#    satellite's peak mass; fragments re-accreted by the primary are not mergers). Per galaxy: major / minor mergers in
#    the MERGER_PRE Gyr before the SFT, after it, and in the whole branch; fast vs slow. ──
from simbanator.histories.mergers import branch_mergers
M_ROWS, EV_ROWS = [], []
for box in [b for b in MERGER_BOXES if b in BOXES_OK]:
    F, R = B[box]
    for i, r in enumerate(F.itertuples()):
        s = R[r.ridx]
        M = branch_mergers(box, s["snap"], s["cat_idx"], mu_minor=MU_MINOR, mu_major=MU_MAJOR)
        tsnap = dict(zip(np.asarray(s["snap"], int), np.asarray(s["t"], float)))
        M = M[M["kind"].isin(["major", "minor"])]
        tm = np.array([tsnap.get(int(x), np.nan) for x in M["snap"]])
        rel = tm - r.t_sft
        for k, kind in enumerate(M["kind"]):
            EV_ROWS.append(dict(box=box, snap=r.snap, gal_id=r.gal_id, qmode=r.qmode, kind=kind, mu=float(M["mu"].iloc[k]),
                                t=tm[k], t_rel_sft=rel[k]))
        row = dict(box=box, snap=r.snap, gal_id=r.gal_id, qmode=r.qmode)
        for kind in ("major", "minor"):
            sel = (M["kind"] == kind).to_numpy()
            row[f"n_{kind}"] = int(sel.sum())
            row[f"n_{kind}_pre"] = int((sel & (rel >= -MERGER_PRE) & (rel < 0)).sum()) if np.isfinite(r.t_sft) else np.nan
            row[f"n_{kind}_post"] = int((sel & (rel >= 0)).sum()) if np.isfinite(r.t_sft) else np.nan
        M_ROWS.append(row)
    print(f"{box}: mergers read for {len(F)} galaxies")
MG = pd.DataFrame(M_ROWS); MEV = pd.DataFrame(EV_ROWS)
MG.to_csv(os.path.join(OUT, "q1_mergers_per_galaxy.csv"), index=False)
MEV.to_csv(os.path.join(OUT, "q1_merger_events.csv"), index=False)
if len(MG):
    print(f"\\nthe fraction with >= 1 merger (Fisher p), fast vs slow; 'pre' = the {MERGER_PRE:g} Gyr before the SFT")
    for box, g in MG.groupby("box"):
        print(f"  {RUN_NAME.get(box, box)}")
        for c in ("n_major_pre", "n_minor_pre", "n_major_post", "n_minor_post", "n_major", "n_minor"):
            a, b = (g.loc[g["qmode"] == q_, c].dropna().to_numpy() for q_ in QMODES)
            if min(len(a), len(b)) < NMIN:
                continue
            ka, kb = int((a > 0).sum()), int((b > 0).sum())
            p = fisher_exact([[ka, len(a) - ka], [kb, len(b) - kb]])[1]
            print(f"    {c:13s} fast {ka / len(a):5.2f} ({len(a)})  slow {kb / len(b):5.2f} ({len(b)})  p = {p:.2g}")
if len(MEV):
    boxes = list(dict.fromkeys(MEV["box"]))
    fig, axs = plt.subplots(1, 2 * len(boxes), figsize=(6.0 * 2 * len(boxes), 4.6), squeeze=False)
    for bi, box in enumerate(boxes):
        E = MEV[MEV["box"] == box]; G = MG[MG["box"] == box]
        bins = np.arange(-6.0, 6.01, 0.5)
        for g in QMODES:
            ng = max(int((G["qmode"] == g).sum()), 1)
            for kind, ls in (("major", "-"), ("minor", "--")):
                v = E.loc[(E["qmode"] == g) & (E["kind"] == kind), "t_rel_sft"].dropna()
                h, _ = np.histogram(v, bins)
                axs[0][2 * bi].step(bins[:-1], h / ng / np.diff(bins), where="post", color=QMODE_COLORS[g], ls=ls,
                                    lw=2, label=f"{g}, {kind}")
            v = E.loc[E["qmode"] == g, "mu"].dropna()
            if len(v):
                axs[0][2 * bi + 1].hist(np.log10(v), bins=np.linspace(-1, 0, 11), color=QMODE_COLORS[g], alpha=0.5, density=True)
        axs[0][2 * bi].axvline(0, c="k", lw=1)
        axs[0][2 * bi].set_xlabel(r"$t_{\\rm merger} - t_{\\rm SFT}$ [Gyr]"); axs[0][2 * bi].set_ylabel(r"mergers per galaxy per Gyr")
        axs[0][2 * bi].legend(frameon=False); axs[0][2 * bi].text(0.03, 0.94, RUN_NAME.get(box, box), transform=axs[0][2 * bi].transAxes, va="top")
        axs[0][2 * bi + 1].axvline(np.log10(MU_MAJOR), c="k", ls=":"); axs[0][2 * bi + 1].set_xlabel(r"$\\log \\mu$"); axs[0][2 * bi + 1].set_ylabel("PDF")
    fig.tight_layout()
    save(fig, "mergers")
    plt.show()
"""

P1_MD = "## Part 1 — the environment at the critical points"
P2_MD = "## Part 2 — did quenching start on infall?"
P3_MD = "## Part 3 — the mass degeneracy: the SHMR residual and matched twins"
P4_MD = "## Part 4 — the ordering env -> AGN -> quench, and the halo mass around the triggers"
P5_MD = "## Part 5 — the mergers (G2 star-ID links)"


def main():
    src, knobs, kept = extract_knobs(KNOBS, "environment")
    spec = [("md", INTRO), ("code", src), ("code", SETUP), ("md", P1_MD), ("code", PART1), ("md", P2_MD), ("code", PART2),
            ("md", P3_MD), ("code", PART3), ("md", P4_MD), ("code", PART4), ("md", P5_MD), ("code", PART5)]
    template = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    nb, _, _ = build(spec, {"t": template})
    save(nb, OUT / "environment.ipynb")
    write_params(OUT / "params.toml", {"environment": knobs}, header=(
        "# Knobs of the Q1 notebook (G8): environment.ipynb reads [environment] (simbanator.io.params.load).\n"
        "# Values carried over from residual_dust_quenching / starburst_vs_aging on 2026-12-01; tune them here,\n"
        "# never in the cells. TOML has no null: \"None\" = None."))
    print(f"environment: {len(nb['cells'])} cells; [environment] {len(knobs)} knobs"
          + (f"; kept in code: {kept}" if kept else ""))


if __name__ == "__main__":
    main()
