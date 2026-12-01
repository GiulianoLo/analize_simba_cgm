"""Step 7, Q2 (projects/q2_scaling): scaling relations between the stellar and ISM properties of the quenched galaxies
at their evolutionary points (2026-12-01).

    python tools/restructure/build_q2.py     # writes projects/q2_scaling/{scaling,m25_resolved}.ipynb + params.toml

User decisions 2026-12-01 (process map Q2):
- two notebooks: ``scaling`` (catalogue / branch level, every box) and ``m25_resolved`` (the m25 particle products);
- the shared views are drawn under the two live divisions, the quenching mode (fast / slow from the G3 critical
  points) and the Q4 peel (read from ``peel_labels``), a knob ``DIVISIONS`` drops either;
- quench_mode_vs_sigma_gas Parts 6-7 are NOT mined (coupling-split, or on the profile cache with the face-on frame
  bug); git keeps them.

scaling       V7 (the ISM grid, paper_ism_prediction Part 2), V11 (the quench clock, ks_tracks Part 5), starburst Part
              3b (the f_dust-age track with the critical points, copied, one figure per division), agn_states Parts 17
              + 18 (copied: one snapshot binned by age x the observed dust; matched pairs), residual_dust IV.4 (the
              dust survival ledger, rewritten on the branch pass)
m25_resolved  ks_tracks Part 4b-4 summary (the K-S plane; Part 4a, the join that WRITES ks_tracks, is pipeline work and
              stays in ks_tracks until the pipeline takes it; the AGN coupling scheme is replaced by the two divisions),
              V5 (the m25 close-up, starburst Part 7), V6 (the critical-point sequences, paper_figures Part 5), the
              conventions of ks_tracks
"""
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from nbsplit import build, save, write_params, extract_knobs  # noqa: E402

SRC = {"sba": ROOT / "starburst_vs_aging.ipynb", "agn": ROOT / "agn_states_dusty_vs_pure.ipynb",
       "ks": ROOT / "ks_tracks_quenched_m25.ipynb"}
OUT = ROOT / "projects" / "q2_scaling"
NBS = {k: json.load(open(p)) for k, p in SRC.items()}


def src(nb, i):
    return "".join(NBS[nb]["cells"][i]["source"])


def edited(s, *pairs, count=1):
    for old, new in pairs:
        assert s.count(old) == count, f"{s.count(old)} matches for {old[:70]!r}"
        s = s.replace(old, new)
    return s


# ════════════════════════════════════════ scaling.ipynb ════════════════════════════════════════
SC_INTRO = """# Q2 — scaling relations at the evolutionary points (catalogue level, every box)

**The question (Q2).** How do the stellar and ISM properties of the quenched galaxies scale with each other at the
points of their evolution — the departure from the main sequence (SFT), the quenching (QT), the anchor — and against
age, mass and the dust-to-gas ratio?

The groups are the two live divisions (D4: a figure is divided only when it names one; `DIVISIONS`):
- **the quenching mode** — fast (`log tau_q / t_QT` < `FAST_CUT`) vs slow, from the G3 `critical_points`;
- **the peel** (Q4) — dusty QGs vs dust-poor QGs, read from the `peel_labels` product (the_split writes it).

| part | what | was |
|---|---|---|
| 1 | the ISM grid: M_dust/M*, M_gas/M* against age and sSFR (no Sigma_e: `V7_GRID`), with the observed galaxies (view V7) | paper_ism_prediction_boxes Part 2 (+ noxray 10, paper_figures 6, paper_xray 5b) |
| 2 | the groups on the quench clock: timing, AGN, dust, kinematics, extent (view V11) | ks_tracks Part 5 (+ paper_figures Part 2) |
| 3 | the track in the f_dust-age (and kappa-f_dust) plane with the critical points on it | starburst_vs_aging Part 3b |
| 4 | one snapshot, every galaxy once: age bins x the observed dust, the AGN histories behind them | agn_states_dusty_vs_pure Part 17 |
| 5 | matched pairs at the same age, mass, gas and metallicity: destruction, resupply or noise? | agn_states_dusty_vs_pure Part 18 |
| 6 | how much dust survives quenching (threshold-free ledger, transition fractions, what controls it) | residual_dust_quenching IV.4 (§3j) |

Inputs: `anchor_histories` + `critical_points` (view V1's branch pass), `ism_prediction_catalogue`, `peel_labels`.
Parts 3-5 are the source cells (their outputs are the sources' last runs); Parts 4-5 read the `anchor_histories`
groups directly, as agn_states did after the Q4 switch (its old `ism_prediction_histories` is gone).
"""

SC_KNOBS = """# ── the knobs of this notebook (moved to params.toml [scaling] by the builder) ──
BOXES = ["cis100", "cis50", "cis25", "cis50nox"]
BOX_LABEL = {"cis100": "m100n1024", "cis50": "m50n512", "cis25": "m25n512", "cis50nox": "m50n512 s50nox (X-ray off)"}
# THE SAMPLE (view V1: the m25 quenched rule on the catalogue cache)
MASS_FLOOR = 10.0
PASSIVE_FACTOR = 0.2
NGAS_MIN = 50
NSTAR_MIN = 500
DUST_TO_H2_MIN = 1e-15
MASS_MIN = 10.25
# anchors at or below this redshift (None = every anchor)
Z_MAX = None
# no age cut here (Q4 cuts at 1.5 Gyr): the scaling relations run over the whole quenched population
AGE_MIN = None
DUSTY_CUT = -4.0
FLOOR = -6.5
SSFR_FLOOR = 1e-19
HE = 1.36
JET_LOGMBH = 7.5
JET_FEDD = 0.2
XRAY_FGAS_MAX = 0.2
W_FULL = 0.999
ETA_RAD = 0.1
DROP_BROKEN = True
TOL = 0.4
# THE DIVISIONS drawn (D4): "qmode" (fast / slow) and "peel" (the Q4 product)
DIVISIONS = ["qmode", "peel"]
FAST_CUT = -1.25
QMODE_COLORS = {"fast": "#7b3294", "slow": "#a6761d"}
PEEL_GROUPS = ["dusty QGs", "dust-poor QGs"]
PEEL_COLORS = {"dusty QGs": "#d7191c", "dust-poor QGs": "#2c7bb6"}
# the clock of the tracks (Part 3) [Gyr]
TG_LO = -3.0
TG_HI = 4.0
TG_STEP = 0.25
PAPER_DPI = 300
PAPER_RC = {"font.size": 18, "axes.labelsize": 21, "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 15, "pdf.fonttype": 42}
# Part 1 (V7): the boxes drawn (one figure per box and division); the gas row ("fgas" = whole-galaxy gas, "fh2")
V7_BOXES = ["cis100", "cis50", "cis25"]
V7_GAS_ROW = "fgas"
# the panels: rows x (abscissa, ordinate) of plotting.ism_grid.ISM_AXES. NO Sigma_e column (2026-12-01, user): the
# simulated R_e is 0.75 x the 3-D stellar half-mass radius of a few-particle galaxy (m100 / m50), the observed one a
# projected half-light size; one axis cannot hold both. Add ["sigma_e", "fdust"] back to a row to draw it anyway.
V7_GRID = [[["age", "fdust"], ["ssfr", "fdust"]], [["age", "fh2"], ["ssfr", "fh2"]]]
# Part 2 (V11): the boxes and the figures (histories.quench_clock V11_FIGURES names)
V11_BOXES = ["cis100", "cis50", "cis25"]
V11_FIGURES = ["timing", "agn", "dust", "kinematics", "extent"]
# Part 3: the divisions the f_dust-age planes are drawn for
P3B_DIVISIONS = ["qmode", "peel"]
# agn_states Part 0's log floors of the tracks (a dormant BH lands on them, it is not dropped) and its zero-dust floor
P9_FLOOR = -8.5
FEDD_FLOOR = 1e-6
MDOT_FLOOR = 1e-7
FGAS_FLOOR = 1e-3
# Part 6: the events of the ledger (the sSFR peak `pk` = branch_pass t_pk), the e-folding fit window after QT [Gyr]
P6_EVENTS = ["pk", "sft", "qt", "anc"]
P6_FIT_WINDOW = 6.0
P6_FIT_NMIN = 4
NMIN = 5
"""

SC_SETUP = """# ── setup: the knobs, the sample, the branch pass of every box, the two divisions ──
from simbanator.io import params
globals().update(params.load("q2_scaling", "scaling"))
import os
import warnings
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, mannwhitneyu
from scipy import stats as sst
from simbanator import agn, obs
from simbanator.histories import branch_pass
from simbanator.histories.branches import TRACKED, FEEDBACK, BRANCH_QUANTITIES, tracks, clock_grid
from simbanator.histories.quench_clock import V11_QUANTITIES
from simbanator.io import output_dir, products
from simbanator.io.tables import read_table
from simbanator.plotting import save_figure
from simbanator.selection import anchor_sample, ism_columns, quenched_sample
from simbanator.stats import mw_auc

OUT = str(output_dir("box_resolution", "q2_scaling"))
os.makedirs(OUT, exist_ok=True)
KEY = ["box", "snap", "gal_id"]
TG = clock_grid(TG_LO, TG_HI, TG_STEP)
HIST_FILE = str(products.path("anchor_histories", box="{box}"))     # agn_states Parts 17-18 read its groups directly
P1_TRK = list(dict.fromkeys(TRACKED + FEEDBACK + V11_QUANTITIES))
P1_LAB = dict(BRANCH_QUANTITIES)


def paper_save(fig, stem):
    save_figure(fig, stem, OUT, prefix="q2_", dpi=PAPER_DPI)


def agn_states(mstar, mgas, mbh, fedd):
    \"\"\"agn_states_dusty_vs_pure Part 0's wrapper: the four exclusive AGN states with this notebook's constants.\"\"\"
    S, D, X = agn.agn_states(mstar, mgas, mbh, fedd, gate=XRAY_FGAS_MAX, jet_logmbh=JET_LOGMBH, jet_fedd=JET_FEDD,
                             w_full=W_FULL, eta=ETA_RAD)
    return S, {k: D[k] for k in ("nobh", "pjet", "fjrich", "quasar", "lowmbh")}, X


CAT = read_table(products.require("ism_prediction_catalogue")).to_pandas()
for _c in ("snap", "gal_id"):
    CAT[_c] = CAT[_c].astype(int)
QM, _tolls = anchor_sample(CAT, rule=dict(mass_floor=MASS_FLOOR, passive_factor=PASSIVE_FACTOR, ngas_min=NGAS_MIN,
                                          nstar_min=NSTAR_MIN, dust_to_h2_min=DUST_TO_H2_MIN),
                           mass_min=MASS_MIN, z_max=Z_MAX, age_min=AGE_MIN, dusty_cut=DUSTY_CUT, floor=FLOOR, he=HE,
                           ssfr_floor=SSFR_FLOOR)
print(f"QM: {len(QM)} quenched anchors (" + ", ".join(f"{c}: -{n}" for c, n in _tolls) + ")")

# the peel (Q4): one label per branch row of the_split's branch pass
_pst = products.check("peel_labels")
PEEL = pd.read_csv(_pst["path"])[KEY + ["grp_peel"]] if _pst["status"] != "missing" else None
if PEEL is None and "peel" in DIVISIONS:
    print(f"peel_labels missing ({_pst['path']}): run projects/q4_dgr_split/the_split.ipynb with WRITE_PEEL_LABELS = true;"
          " the peel division is skipped")
DIVS = {}
if "qmode" in DIVISIONS:
    DIVS["qmode"] = dict(col="qmode", order=["fast", "slow"], colors=QMODE_COLORS,
                         names={"fast": rf"fast quenchers ($\\log \\tau_q/t_{{\\rm QT}} < {FAST_CUT:g}$)", "slow": "slow quenchers"},
                         short={"fast": "fast", "slow": "slow"})
if "peel" in DIVISIONS and PEEL is not None:
    DIVS["peel"] = dict(col="grp_peel", order=list(PEEL_GROUPS), colors=PEEL_COLORS, names={g: g for g in PEEL_GROUPS},
                        short={g: g.split()[0] for g in PEEL_GROUPS})

RUNS, B1 = {}, {}
for box in BOXES:
    st = {n: products.check(n, box=box) for n in ("anchor_histories", "critical_points")}
    if any(s["status"] == "missing" for s in st.values()):
        print(f"{box:9s} SKIPPED: " + ", ".join(f"{n} missing" for n, s in st.items() if s["status"] == "missing"))
        continue
    F, R = branch_pass(box, sample=QM, hist_file=st["anchor_histories"]["path"],
                       events=pd.read_csv(st["critical_points"]["path"]), quantities=tuple(P1_TRK),
                       epochs=("ign", "jet", "sft", "x1", "qt", "anc"), drop_broken=DROP_BROKEN,
                       carry=["z", "age", "log_mstar", "lfd", "lfh2", "lssfr", "log_mbh", "central", "kz_cat"],
                       he=HE, floor=FLOOR, ssfr_floor=SSFR_FLOOR, passive_factor=PASSIVE_FACTOR, mass_floor=MASS_FLOOR,
                       tol=TOL, gate=XRAY_FGAS_MAX, jet_logmbh=JET_LOGMBH, jet_fedd=JET_FEDD, w_full=W_FULL)
    if not len(F):
        continue
    F["qmode"] = np.where(~np.isfinite(F["ltauq"]), None, np.where(F["ltauq"] < FAST_CUT, "fast", "slow"))
    if PEEL is not None:
        F = F.merge(PEEL[PEEL["box"] == box], on=KEY, how="left")
        F["grp_peel"] = F["grp_peel"].where(F["grp_peel"].isin(PEEL_GROUPS), None)
    RUNS[box] = (F, R)
    print(f"{box:9s} {len(F):5d} branch rows ({int(F['uniq'].sum())} galaxies): fast {int((F['qmode'] == 'fast').sum())}, "
          f"slow {int((F['qmode'] == 'slow').sum())}" + (f"; peel " + ", ".join(f"{g} {int((F['grp_peel'] == g).sum())}"
                                                                                 for g in PEEL_GROUPS) if PEEL is not None else ""))
BOXES_OK = list(RUNS)
print("divisions drawn:", list(DIVS))
"""

SC_P1 = """# ── Part 1 — view V7: the ISM grid of each division's sides, one figure per box (the catalogue rows of the anchors) ──
from simbanator.plotting import view_ism_grid
OBS7 = obs.ism_observations()
V7_OUT = {}
for dv, D in DIVS.items():
    for box in [b for b in V7_BOXES if b in RUNS]:
        F, _ = RUNS[box]
        groups = []
        for g in D["order"]:
            rows = F.loc[F[D["col"]] == g, KEY]
            fr = ism_columns(CAT.merge(rows, on=KEY, how="inner"), he=HE)
            groups.append((D["names"][g], fr, dict(color=D["colors"][g], label=f"{D['names'][g]} (N = {len(fr)})")))
        print(f"\\n{dv} / {BOX_LABEL.get(box, box)}: " + ", ".join(f"{n} {len(f)}" for n, f, _ in groups))
        V7_OUT[(dv, box)] = view_ism_grid(groups, obs=OBS7, grid=[[tuple(p) for p in row] for row in V7_GRID], gas_row=V7_GAS_ROW, outdir=OUT, stem=f"q2_ism_grid_{dv}_{box}")
"""

SC_P2 = """# ── Part 2 — view V11: the groups on the quench clock (timing, AGN, dust, kinematics, extent), every box ──
from simbanator.plotting import view_quench_clock
V11_OUT = {}
for dv, D in DIVS.items():
    runs = {b: RUNS[b] for b in V11_BOXES if b in RUNS}
    V11_OUT[dv] = view_quench_clock(runs, D["col"], figures=tuple(V11_FIGURES), order=D["order"], names=D["names"],
                                    colors=D["colors"], outdir=OUT, stem=f"q2_quench_clock_{dv}")
"""

SC_P3_SHIM = """# ── Part 3 setup — starburst_vs_aging Part 1's layout for its Part 3b: B1[box] = dict(F, T[q]["sft"]) on the clock TG,
#    and use_division() sets the cell's group names (GK / GLAB / GSH / GCOL) and F["grp"] for one division ──
BOXES_P3 = [b for b in BOXES if b != "cis50nox"]          # the X-ray-on resolutions (Part 3b's BOXES)
_BX1 = [b for b in BOXES_P3 if b in RUNS]


class _Tracks(dict):
    \"\"\"T[q]["sft"]: quantity q of every branch row on the SFT clock TG, built on first use (any tracked q).\"\"\"
    def __init__(self, F, R):
        super().__init__(); self.F, self.R = F, R

    def __missing__(self, q):
        self[q] = {"sft": tracks(self.F, self.R, q, clock="sft", grid=TG)}
        return self[q]


for box in _BX1:
    F, R = RUNS[box]
    B1[box] = dict(F=F, R=R, T=_Tracks(F, R))


def use_division(dv):
    global GK, GLAB, GSH, GCOL
    D = DIVS[dv]
    GK, GLAB, GSH, GCOL = list(D["order"]), dict(D["names"]), dict(D["short"]), dict(D["colors"])
    for box in _BX1:
        B1[box]["F"]["grp"] = B1[box]["F"][D["col"]].where(B1[box]["F"][D["col"]].isin(GK), "")
    print(f"division {dv}: groups {GK}")
"""

SC_P6 = """# ── Part 6 — how much dust survives quenching? (residual_dust IV.4, threshold-free, rewritten on the branch pass) ──
# M_dust along each branch = 10^(lfd + lms) (zero dust stored at FLOOR -> 0); the peak = the branch maximum up to the QT;
# the ledger reads M_dust / peak and log M_dust/M* at P6_EVENTS (pk = the sSFR peak before the SFT); the transition
# fractions are log D_QT/D_SFT and log D_anc/D_QT; the e-folding time is a log-linear fit of M_dust over the
# P6_FIT_WINDOW Gyr after the QT (snapshots with dust only: the galaxies that reach zero dust are counted apart);
# the drivers: a standardised OLS of log D_anc/D_QT on log M*, log tau_q, the build time t_QT - t_pk and log D_peak
# (p-values from the t distribution: no statsmodels on the cluster kernel).
P6_ROWS = []
for box in BOXES_OK:
    F, R = RUNS[box]
    for r in F[F["uniq"]].itertuples():
        s = R[r.ridx]
        t, lfd, lms = (np.asarray(s[k], float) for k in ("t", "lfd", "lms"))
        md = np.where(lfd > FLOOR + 1e-6, 10.0 ** (lfd + lms), 0.0)
        pre = t <= (r.t_qt if np.isfinite(r.t_qt) else t[-1])
        dpk = float(np.nanmax(md[pre])) if pre.any() else np.nan
        rec = dict(box=box, snap=r.snap, gal_id=r.gal_id, qmode=r.qmode, grp_peel=getattr(r, "grp_peel", None),
                   log_mstar=r.log_mstar, tau_q=r.tau_q, t_qt=r.t_qt, t_pk=r.t_pk, ldpeak=np.log10(dpk) if dpk > 0 else np.nan)
        for ev in P6_EVENTS:
            te = {"pk": r.t_pk, "sft": r.t_sft, "qt": r.t_qt, "anc": t[-1]}[ev]
            j = int(np.argmin(np.abs(t - te))) if np.isfinite(te) else -1
            ok = j >= 0 and abs(t[j] - te) <= TOL
            rec[f"dret_{ev}"] = md[j] / dpk if ok and dpk > 0 else np.nan
            rec[f"lfd_{ev}"] = lfd[j] if ok else np.nan
            rec[f"md_{ev}"] = md[j] if ok else np.nan
        post = np.isfinite(r.t_qt) & (t >= r.t_qt) & (t <= r.t_qt + P6_FIT_WINDOW)
        rec["zero_after_qt"] = bool(np.any(md[post] == 0)) if np.any(post) else False
        ok = post & (md > 0)
        rec["tau_decay"] = np.nan
        if ok.sum() >= P6_FIT_NMIN:
            sl = np.polyfit(t[ok] - r.t_qt, np.log10(md[ok]), 1)[0]
            if sl < 0:
                rec["tau_decay"] = -np.log10(np.e) / sl
        P6_ROWS.append(rec)
L6 = pd.DataFrame(P6_ROWS)
with np.errstate(divide="ignore", invalid="ignore"):
    L6["s_quench"] = np.log10(L6["md_qt"] / L6["md_sft"])
    L6["s_post"] = np.log10(L6["md_anc"] / L6["md_qt"])
L6.to_csv(os.path.join(OUT, "q2_dust_survival.csv"), index=False)
print(f"dust survival: {len(L6)} galaxies -> {os.path.join(OUT, 'q2_dust_survival.csv')}")

for dv, D in DIVS.items():
    col = "qmode" if dv == "qmode" else "grp_peel"
    # the staircase: M_dust / peak (top) and log M_dust/M* (bottom) through the events, one column per box
    fig, axs = plt.subplots(2, len(BOXES_OK), figsize=(5.2 * len(BOXES_OK), 8.4), squeeze=False, sharex=True, sharey="row")
    xi = np.arange(len(P6_EVENTS))
    for bi, box in enumerate(BOXES_OK):
        G = L6[L6["box"] == box]
        for row, pre_ in ((0, "dret"), (1, "lfd")):
            ax = axs[row][bi]
            for g in D["order"]:
                h = G[G[col] == g]
                if len(h) < NMIN:
                    continue
                A = h[[f"{pre_}_{e}" for e in P6_EVENTS]].to_numpy(float)
                med, q1, q3 = (np.nanpercentile(A, p, axis=0) for p in (50, 25, 75))
                ax.plot(xi, med, "o-", color=D["colors"][g], lw=2.4, label=f"{D['names'][g]} ({len(h)})")
                ax.fill_between(xi, q1, q3, color=D["colors"][g], alpha=0.18, lw=0)
            ax.set_xticks(xi); ax.set_xticklabels(["sSFR peak" if e == "pk" else e.upper() if e != "anc" else "anchor" for e in P6_EVENTS])
            if bi == 0:
                ax.set_ylabel(r"$M_{\\rm dust}/M_{\\rm dust,peak}$" if row == 0 else r"$\\log M_{\\rm dust}/M_\\star$")
        axs[0][bi].text(0.97, 0.95, BOX_LABEL.get(box, box), transform=axs[0][bi].transAxes, ha="right", va="top")
    axs[0][0].set_ylim(0, 1.05); axs[0][0].legend(frameon=False, loc="lower left")
    fig.tight_layout(); paper_save(fig, f"dust_survival_staircase_{dv}"); plt.show()
    # the transition fractions + the e-folding time
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, c, lab in ((axs[0], "s_quench", r"$\\log D_{\\rm QT}/D_{\\rm SFT}$"), (axs[1], "s_post", r"$\\log D_{\\rm anc}/D_{\\rm QT}$"),
                       (axs[2], "tau_decay", r"$\\tau_{\\rm decay}$ after QT [Gyr]")):
        for g in D["order"]:
            v = L6.loc[L6[col] == g, c].to_numpy(float); v = v[np.isfinite(v)]
            if c == "tau_decay":
                v = v[v < 20]
            if len(v):
                ax.hist(v, bins=30, color=D["colors"][g], alpha=0.5, density=True, label=f"{D['short'][g]} (median {np.median(v):.2f})")
                ax.axvline(np.median(v), color=D["colors"][g], ls="--")
        ax.set_xlabel(lab); ax.legend(frameon=False)
    axs[0].set_ylabel("PDF")
    fig.tight_layout(); paper_save(fig, f"dust_survival_fractions_{dv}"); plt.show()
    print(f"\\n{dv}: median transition fractions [dex] (0 = nothing lost, -1 = 90 % lost) and the e-folding time [Gyr]")
    for box in BOXES_OK:
        G = L6[L6["box"] == box]
        print(f"  {BOX_LABEL.get(box, box):28s} " + "  ".join(
            f"{D['short'][g]}: SFT->QT {G.loc[G[col] == g, 's_quench'].median():+.2f}, QT->anc {G.loc[G[col] == g, 's_post'].median():+.2f}, "
            f"tau {G.loc[G[col] == g, 'tau_decay'].median():.2f} (zero dust after QT {100 * G.loc[G[col] == g, 'zero_after_qt'].mean():.0f} %)"
            for g in D["order"]))

# what controls the post-quench survival: standardised OLS per box
print("\\nwhat controls log D_anc/D_QT: standardised OLS (beta per +1 sd; t-test p)")
for box in BOXES_OK:
    G = L6[L6["box"] == box]
    X = {"log M*": G["log_mstar"], "log tau_q": np.log10(G["tau_q"].where(G["tau_q"] > 0)), "t_QT - t_pk": G["t_qt"] - G["t_pk"],
         "log D_peak": G["ldpeak"]}
    P = np.column_stack([np.asarray(v, float) for v in X.values()]); Y = G["s_post"].to_numpy(float)
    ok = np.isfinite(Y) & np.all(np.isfinite(P), axis=1)
    if ok.sum() < 3 * P.shape[1]:
        print(f"  {box}: N = {int(ok.sum())}, too few"); continue
    Z = (P[ok] - P[ok].mean(0)) / P[ok].std(0); A = np.column_stack([np.ones(ok.sum()), Z])
    beta, *_ = np.linalg.lstsq(A, Y[ok], rcond=None)
    res = Y[ok] - A @ beta; dof = ok.sum() - A.shape[1]
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * (res @ res) / dof)
    pv = 2 * sst.t.sf(np.abs(beta / se), dof)
    r2 = 1 - (res @ res) / np.sum((Y[ok] - Y[ok].mean()) ** 2)
    print(f"  {BOX_LABEL.get(box, box)} (N = {int(ok.sum())}, R2 = {r2:.2f}): " + ", ".join(
        f"{k} {b:+.3f} (p {p:.1g})" for k, b, p in sorted(zip(X, beta[1:], pv[1:]), key=lambda t: -abs(t[1]))))
"""


def scaling():
    p3b, kn3b, _ = extract_knobs(src("sba", 13), "scaling")
    p3b = edited(p3b, ('_C3B = PFC if "PFC" in globals() else GCOL      # the paper colours (Part 2), the peel\'s own red and blue',
                       "_C3B = GCOL                                    # the division's colours (use_division)"),
                 ("P3B_BOXES = [b for b in BOXES if b in _BX1]", "P3B_BOXES = list(_BX1)"),
                 ('paper_save(fig, f"ba_plane_{P3B_Y}_{P3B_X}")', 'paper_save(fig, f"plane_{P3B_Y}_{P3B_X}_{DIV}")'))
    p3b = edited(p3b, ('f"ba_plane_{P3B_Y}_{P3B_X}.csv"', 'f"q2_plane_{P3B_Y}_{P3B_X}_{DIV}.csv"'), count=2)
    p3b = ("# ── Part 3 — starburst_vs_aging Part 3b, once per division (P3B_DIVISIONS) ──\n"
           "for DIV in [d for d in P3B_DIVISIONS if d in DIVS]:\n    use_division(DIV)\n" + textwrap.indent(p3b, "    "))
    sc_knobs, kn0, _ = extract_knobs(SC_KNOBS, "scaling")
    spec = [("md", SC_INTRO), ("code", sc_knobs), ("code", SC_SETUP),
            ("md", "## Part 1 — the ISM grid (view V7)"), ("code", SC_P1),
            ("md", "## Part 2 — the groups on the quench clock (view V11)"), ("code", SC_P2),
            ("knobs", "sba", 12, 12, "scaling"), ("code", SC_P3_SHIM), ("code", p3b),
            ("knobs", "agn", 28, 29, "scaling"),
            ("knobs", "agn", 30, 31, "scaling"),
            ("md", "## Part 6 — how much dust survives quenching? (threshold-free)\n\nresidual_dust_quenching IV.4 (§3j) "
                   "rewritten on the branch pass: the ledger M_dust/M_dust,peak and M_dust/M* at the sSFR peak, SFT, QT and "
                   "the anchor; the transition fractions; the post-QT e-folding time; a standardised OLS of what sets the "
                   "survival. Deviations: no halo-mass bins (the halo mass is Q1's, `environment_histories`), no z = 0 stage "
                   "(the anchor), every box; the fit uses the snapshots with dust (zero-dust galaxies counted apart)."),
            ("code", SC_P6)]
    nb, kn, _ = build(spec, NBS)
    return nb, kn0 + kn3b + kn.get("scaling", [])


# ════════════════════════════════════════ m25_resolved.ipynb ════════════════════════════════════════
M25_INTRO = """# Q2 — the m25 resolved products: the K-S plane, the close-up, the critical-point sequences

The particle-level side of Q2, on the m25 RT sample (`powderday_selection`) and its reduced particle files
(projects/pipeline `m25_reduced`): the Kennicutt-Schmidt plane through the quenching, the core / outskirt of each
galaxy at its critical points, and the sequences of rotation, age and ISM from event to event. The groups are the two
live divisions (`DIVISIONS`): the quenching mode (fast / slow, G3 `critical_points` of cis25) and the Q4 peel
(`peel_labels`).

| part | what | was |
|---|---|---|
| 1 | the K-S plane: the observed points, Figure 0 (the galaxies alone), Figures 1-8 (average tracks per binning scheme), the depletion clock, Figure 3 (the fair comparison), the summary | ks_tracks_quenched_m25 Part 4b-4 summary |
| 2 | the m25 close-up: the zones at the critical points, the radial anatomy, the K-S plane per side (view V5) | starburst_vs_aging Part 7 (+ agn_states 13, dusty_qgs 5, noxray 7) |
| 3 | the critical-point sequences: rotation, age, ISM in the core and the outskirt (view V6) | paper_figures Part 5 (+ noxray 8, paper_xray 4) |

**What changed in Part 1** (copied from ks_tracks): it READS the `ks_tracks` product (Part 4a, the join that writes
it, is pipeline work and stays in ks_tracks until the pipeline takes it); the AGN coupling-class scheme and Figure 2's
classes are replaced by the two divisions (`qmode`, `peel` schemes; Figure 2 fast vs slow); the figures and tables go
to `output/box_resolution/q2_scaling/m25_resolved/`.
"""

M25_KNOBS = """# ── the knobs of this notebook (moved to params.toml [m25_resolved] by the builder) ──
SIM_NAME = "cis25"
DIVISIONS = ["qmode", "peel"]
FAST_CUT = -1.25
QMODE_COLORS = {"fast": "#7b3294", "slow": "#a6761d"}
PEEL_GROUPS = ["dusty QGs", "dust-poor QGs"]
PEEL_COLORS = {"dusty QGs": "#d7191c", "dust-poor QGs": "#2c7bb6"}
# ks_tracks Part 0: the stages drawn on the K-S plane, the relations, the apertures, the observed redshift
STAGES_DRAW = ["sft", "qt", "end"]
STAGES_PLOT = ["sf_peak", "sft", "qt", "post_quench", "gas_min", "anchor"]
END_STAGES = ["anchor", "end"]
RELATIONS_DRAW = ["B08"]
RELATIONS_FAINT = ["K98"]
FIDUCIAL_AP = "R50_H2"
FIDUCIAL_SFR = "sfr100"
Z_OBS = 0.37
STAGE_LABEL = {"sf_peak": "sSFR peak", "ssfr_min": "sSFR min", "sft": "SFT (quench start)", "qt": "QT (quench end)", "post_quench": "post-quench", "gas_min": "H$_2$ trough", "anchor": "anchor", "end": "track end", "agn_ign": "AGN ignition", "jet_on": "jet-mode onset"}
STAGE_MARKER = {"sf_peak": "*", "ssfr_min": "x", "sft": "^", "qt": "s", "post_quench": "D", "gas_min": "v", "anchor": "o", "end": "o"}
STAGE_COLOR = {"sf_peak": "#1b9e77", "sft": "#e6ab02", "qt": "#d95f02", "post_quench": "#a6761d", "gas_min": "#7570b3", "anchor": "#1f1f1f", "end": "#1f1f1f", "ssfr_min": "0.5"}
AP_TITLE = {"ap1kpc": "$r<1$ kpc", "ap3kpc": "$r<3.2$ kpc", "ap10kpc": "$r<10$ kpc", "R50_H2": "$r<R_{50}({\\\\rm H_2})$", "R50_star": "$r<R_{50}(\\\\star)$", "R50_SFR": "$r<R_{50}({\\\\rm SFR})$"}
# the branch pass of cis25 (V5 prints tau_q and the burst per side)
DROP_BROKEN = True
"""

M25_SETUP = """# ── setup: the knobs, the ks_tracks product, the two divisions of the m25 sample ──
from simbanator.io import params
globals().update(params.load("q2_scaling", "m25_resolved"))
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from astropy.table import Table, join
from simbanator import obs
from simbanator.histories import branch_pass
from simbanator.io import output_dir, data_file, products
from simbanator.io.tables import as_str, write_table, read_table
from simbanator.particles import ks as pks
from simbanator.particles import resolved as RV
from simbanator.plotting import figures as pf
from simbanator.plotting import save_figure

OUT = str(output_dir("box_resolution", "q2_scaling", "m25_resolved"))
FIGDIR = KSOUT = OUT                                  # ks_tracks Part 4 wrote to plots/ks_tracks_<tag> and ks_tracks_<tag>
os.makedirs(OUT, exist_ok=True)
HE_FACTOR = pks.HE_FACTOR
AP_LABELS = list(pks.AP_LABELS)
OBS_CSV = str(data_file("almac11/ks_table.csv"))
END_DEF = r"track end = the anchor, or the last snapshot with $M_{\\rm H_2}/M_\\star > 10^{-4}$ when the anchor holds no H$_2$"
TRACKS = read_table(products.require("ks_tracks", sim=SIM_NAME))
print(f"ks_tracks: {len(TRACKS)} rows ({products.path('ks_tracks', sim=SIM_NAME)})")

# the divisions of the m25 anchors, keyed both ways: (anchor snap, gal_id) for the views, "<snap>_<gal_id>" for Part 1
_ev = pd.read_csv(products.require("critical_points", box=SIM_NAME))
with np.errstate(divide="ignore", invalid="ignore"):
    _lt = np.log10(_ev["tau_q"] / _ev["t_qt"])
_ev["qmode"] = np.where(~np.isfinite(_lt), None, np.where(_lt < FAST_CUT, "fast", "slow"))
LAB = _ev[["snap", "gal_id", "qmode"]].copy()
_pst = products.check("peel_labels")
if _pst["status"] != "missing":
    _p = pd.read_csv(_pst["path"])
    _p = _p[_p["box"] == SIM_NAME][["snap", "gal_id", "grp_peel"]]
    LAB = LAB.merge(_p, on=["snap", "gal_id"], how="left")
    LAB["grp_peel"] = LAB["grp_peel"].where(LAB["grp_peel"].isin(PEEL_GROUPS), None)
else:
    LAB["grp_peel"] = None
    print("peel_labels missing: the peel division is skipped (the_split.ipynb, WRITE_PEEL_LABELS = true)")
_gk = [f"{int(s)}_{int(g)}" for s, g in zip(LAB["snap"], LAB["gal_id"])]
QMODE_OF = dict(zip(_gk, LAB["qmode"].fillna("")))
PEEL_OF = dict(zip(_gk, LAB["grp_peel"].fillna("")))
DIVS = {}
if "qmode" in DIVISIONS:
    DIVS["qmode"] = dict(col="qmode", order=["fast", "slow"], colors=QMODE_COLORS,
                         names={"fast": "fast quenchers", "slow": "slow quenchers"})
if "peel" in DIVISIONS and LAB["grp_peel"].notna().any():
    DIVS["peel"] = dict(col="grp_peel", order=list(PEEL_GROUPS), colors=PEEL_COLORS, names={g: g for g in PEEL_GROUPS})
print("m25 anchors: " + ", ".join(f"{c}: " + str(LAB[c].value_counts().to_dict()) for c in ("qmode", "grp_peel")))
"""

KS21_EDITS = [
    ('        agn_class=as_str(_A["agn_class"])))',
     '        qmode=np.array([QMODE_OF.get(g, "") for g in np.asarray(_A["gkey"]).astype(str)]),\n'
     '        grp_peel=np.array([PEEL_OF.get(g, "") for g in np.asarray(_A["gkey"]).astype(str)])))'),
    ('      f"AGN classes: {dict(zip(*np.unique(ANCHOR_PROPS[\'agn_class\'], return_counts=True)))}")',
     '      f"quench modes: {dict(zip(*np.unique(ANCHOR_PROPS[\'qmode\'], return_counts=True)))}; "\n'
     '      f"peel: {dict(zip(*np.unique(ANCHOR_PROPS[\'grp_peel\'], return_counts=True)))}")'),
    ('    "agn":     dict(col="agn_class", categories=["weak", "intermediate", "strong"],\n'
     '                    title=CLASS_TITLE,                                    # KS_AGN_CLASSIFIER (cell 1)\n'
     '                    label="coupling"),',
     '    "qmode":   dict(col="qmode", categories=["fast", "slow"], cat_labels=["fast quenchers", "slow quenchers"],\n'
     '                    colors=[QMODE_COLORS["fast"], QMODE_COLORS["slow"]],\n'
     '                    title=rf"quenching mode (fast: $\\log \\tau_q/t_{{\\rm QT}} < {FAST_CUT:g}$)", label="mode"),\n'
     '    "peel":    dict(col="grp_peel", categories=list(PEEL_GROUPS), colors=[PEEL_COLORS[g] for g in PEEL_GROUPS],\n'
     '                    title="the peel (Q4: peel_labels)", label="peel group"),'),
]
KS23_EDITS = [
    ('# (below / on / above the band at the track end: where do the galaxies that END below, on, or above the relation come from?), then the\n'
     '# AGN coupling class of KS_AGN_CLASSIFIER (galaxies without a detected quench event, agn_class = no_event, are\n'
     '# not binned there).',
     '# (below / on / above the band at the track end: where do the galaxies that END below, on, or above the relation come from?), then the\n'
     '# two divisions: the quenching mode (fast / slow) and the Q4 peel (a galaxy without a label is not binned there).'),
    ('SCHEMES_PLOT = ("sfr", "mstar", "fdust", "sigdust", "sigh2", "fh2", "ksreg", "agn")',
     'SCHEMES_PLOT = ("sfr", "mstar", "fdust", "sigdust", "sigh2", "fh2", "ksreg") + tuple(d for d in ("qmode", "peel") if d in DIVS)'),
]
KS24_EDITS = [
    ("# ── Figure 2 — depletion clock: t_dep(H2) vs time since QT, by AGN coupling class ──",
     "# ── Figure 2 — depletion clock: t_dep(H2) vs time since QT, fast vs slow quenchers ──"),
    ('_stg, _cls = as_str(T["stage"]), as_str(T["agn_class"])',
     '_stg = as_str(T["stage"])\n_cls = np.array([QMODE_OF.get(g, "") for g in np.asarray(T["gkey"]).astype(str)])'),
    ('CLASSES = [("weak", "#1b9e77"), ("intermediate", "#7570b3"), ("strong", "#d95f02")]',
     'CLASSES = [(g, QMODE_COLORS[g]) for g in ("fast", "slow")]'),
    ('label=f"median, {cname} coupling (N={int(m.sum())})")', 'label=f"median, {cname} quenchers (N={int(m.sum())})")'),
]

KS38_EDITS = [
    (", and the AGN coupling class (`KS_AGN_CLASSIFIER` → column `agn_class_<tag>` of the selection table, refreshed on "
     "every load of the epochs cache; `no_event` galaxies are left out of that scheme).",
     ", and the two divisions (the quenching mode, fast / slow from the G3 critical points; the Q4 peel from "
     "`peel_labels`; an unlabelled galaxy is left out of that scheme)."),
    ("(`agn_classifier_windows.fits`, times relative to SFT)",
     "(times relative to SFT; in projects/pipeline `m25_reduced` they are G3's t_ign / t_jet)"),
]

M25_V5 = """# ── Part 2 — view V5: the m25 close-up under each division (the zones at the critical points, the radial anatomy, the
#    K-S plane per side); the labels are the RT quenched anchors of powderday_selection ──
from simbanator.plotting import view_closeup
_S = read_table(products.require("powderday_selection", sim=SIM_NAME)).to_pandas()
V5_LAB = _S[_S["pop"].astype(str).str.strip() == "Q"][["snap", "gal_id"]].astype(int).merge(LAB, on=["snap", "gal_id"], how="left")
_st = {n: products.check(n, box=SIM_NAME) for n in ("anchor_histories", "critical_points")}
F25, R25 = branch_pass(SIM_NAME, sample=None, hist_file=_st["anchor_histories"]["path"], events=_ev, drop_broken=DROP_BROKEN,
                       verbose=False)
print(f"V5 labels: {len(V5_LAB)} RT quenched anchors; " + "; ".join(f"{dv}: " + str(V5_LAB[D['col']].value_counts().to_dict()) for dv, D in DIVS.items()))
V5_OUT = {dv: view_closeup(V5_LAB, D["col"], box=SIM_NAME, F=F25, R=R25, order=D["order"], names=D["names"], colors=D["colors"],
                           outdir=OUT, stem=f"q2_closeup_{dv}") for dv, D in DIVS.items()}
"""

M25_V6 = """# ── Part 3 — view V6: the critical-point sequences (rotation, age, ISM; core and outskirt) of each division ──
from simbanator.plotting import view_sequence_grid
K6 = RV.zone_stages(SIM_NAME)
BANDS6 = RV.almac11_bands()
V6_OUT = {dv: view_sequence_grid(K6, RV.label_map(V5_LAB, D["col"]), line_names=D["names"], line_order=D["order"],
                                 line_colors=D["colors"], bands=BANDS6, box=SIM_NAME, outdir=OUT, stem=f"q2_sequence_{dv}")
          for dv, D in DIVS.items()}
"""


def m25_resolved():
    ks_knobs, kn0, _ = extract_knobs(M25_KNOBS, "m25_resolved")
    edits = ([("ks", 38, o, n) for o, n in KS38_EDITS] + [("ks", 21, o, n) for o, n in KS21_EDITS] + [("ks", 23, o, n) for o, n in KS23_EDITS]
             + [("ks", 24, o, n) for o, n in KS24_EDITS])
    spec = [("md", M25_INTRO), ("code", ks_knobs), ("code", M25_SETUP),
            ("md", "## Part 1 — the Kennicutt-Schmidt plane (ks_tracks Part 4b onwards)"),
            ("knobs", "ks", 18, 18, "m25_resolved"),
            ("knobs", "ks", 20, 27, "m25_resolved"),
            ("md", "## Part 2 — the m25 close-up (view V5)"), ("code", M25_V5),
            ("md", "## Part 3 — the critical-point sequences (view V6)"), ("code", M25_V6),
            ("knobs", "ks", 38, 38, "m25_resolved")]
    nb, kn, _ = build(spec, NBS, edits=edits)
    return nb, kn0 + kn.get("m25_resolved", [])


def main():
    sections = {}
    for name, fn in (("scaling", scaling), ("m25_resolved", m25_resolved)):
        nb, kn = fn()
        names = [k for k, _, _ in kn]
        dup = {k for k in names if names.count(k) > 1}
        assert not dup, f"[{name}] knobs defined twice: {dup}"
        sections[name] = kn
        save(nb, OUT / f"{name}.ipynb")
        print(f"{name}: {len(nb['cells'])} cells; [{name}] {len(kn)} knobs")
    write_params(OUT / "params.toml", sections, header=(
        "# Knobs of the Q2 notebooks (G8): each notebook reads its own section (simbanator.io.params.load). Values carried\n"
        "# over from the source notebooks on 2026-12-01; tune them here, never in the cells. TOML has no null: \"None\" = None."))


if __name__ == "__main__":
    main()
