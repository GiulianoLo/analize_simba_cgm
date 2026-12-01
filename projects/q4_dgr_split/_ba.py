"""Shared setup of the Q4 notebooks split from starburst_vs_aging (Parts 0 + 1, restructure step 7, 2026-12-01).

The knobs live in ``params.toml [common]`` (read here) and each notebook's own section. Every notebook starts with::

    from simbanator.io import params
    globals().update(params.load("q4_dgr_split", "<notebook>"))
    from _ba import *
    B1, FR, _BX1 = branch_state()          # Part 1: the branch pass of every box (view V1)

Changes against starburst_vs_aging Parts 0-1:
- Part 1 is the library's branch pass (view V1: ``selection.anchor_sample`` -> ``histories.branch_pass`` +
  ``window_stats`` + ``tracks``) on the shared products ``anchor_histories`` (star-ID chains, the kinematics on the
  same chain) and ``critical_points`` (G3: THE event times, D1). The old inputs (``ism_prediction_histories``, the
  ``agn_states_kin_histories`` sidecar joined by value, the SFT / QT of the old ``ism_prediction`` event table) are gone, and
  so is P1_FALLBACK: without kinematics Sigma_H2 is NaN, never silently f_H2.
- ``B1[box]`` keeps the notebook's layout: ``F`` (one row per branch: the events, every tracked quantity at every
  epoch, the window statistics), ``T[q][clock]`` (the tracks on the clock ``TG``), ``R`` (the raw series, one per
  row of ``F``, ``F["ridx"]``). ``FR`` = every box's ``F``.
- The environment variables (XRAY_FGAS_MAX, BA_NBOOT, BA_TEST, ...) are knobs in params.toml.
- Everything is written to ``output/box_resolution/q4_dgr_split`` (``OUT``), not burst_aging.
"""
import os
import warnings
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from astropy.table import Table
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu, spearmanr, gaussian_kde
from simbanator import agn
from simbanator.histories import branch_pass, window_stats
from simbanator.histories.branches import tracks, clock_grid
from simbanator.histories.events import regrid
from simbanator.io import output_dir, data_file, products, params
from simbanator.io.registry import tree_links_for
from simbanator.io.tables import read_table, as_str
from simbanator.obs import RELATIONS, relation_y
from simbanator.particles.ks import HE_FACTOR
from simbanator.plotting import save_figure
from simbanator.selection import anchor_sample
from simbanator.stats import (mw_auc, median_band, beta_interval, n_modes, critical_bandwidth, silverman_test, kde_dip,
                              cell_rank, scaled_kde, kaplan_meier, km_quantiles, log_rank, kde_levels)

globals().update(params.load("q4_dgr_split", "common", show=False))

OUT = str(output_dir("box_resolution", "q4_dgr_split"))     # everything the Q4 notebooks write
os.makedirs(OUT, exist_ok=True)
CACHE_FITS = str(products.path("ism_prediction_catalogue"))  # every galaxy log M* > 9.5 per (box, anchor)

BOXES_ALL = BOXES + [NOX_BOX]               # the drawing order of every figure: the control is the LAST column
KEY = ["box", "snap", "gal_id"]

POPS = {"dusty": dict(color="#d7191c", lw=2.4, label=rf"dusty QG  ($\log M_{{\rm dust}}/M_\star \geq {DUSTY_CUT:g}$)"),
        "pure":  dict(color="#2c7bb6", lw=2.2, label=rf"dust-poor QG  ($< {DUSTY_CUT:g}$)")}

# ── THE TWO GROUPS.  Named here so every part uses the same colours; Part 2 is what assigns them. ──
GK   = ["burst", "aging"]
GCOL = {"burst": "#d95f02", "aging": "#7570b3"}
GLAB = {"burst": r"starburst  (compact H$_2$ at $t_{\rm jet}$)", "aging": r"aging  (diffuse H$_2$ at $t_{\rm jet}$)"}
GSH  = {"burst": "starburst", "aging": "aging"}
GLAB0, GSH0 = dict(GLAB), dict(GSH)         # the defaults Part 2 restores whenever P2_LABELS is None

# ── kappa_rot(gas) against the isotropic null: s_iso(N) = sqrt(4/45 / 0.6 N) = 0.385 / sqrt(N) ──
KAPPA_ISO, KAPPA_VARF, KAPPA_WEFF = 1.0 / 3.0, 4.0 / 45.0, 0.6
KAPPA_C  = float(np.sqrt(KAPPA_VARF / KAPPA_WEFF))      # 0.385
sig_iso  = lambda n: KAPPA_C / np.sqrt(np.where(np.asarray(n, float) > 0, np.asarray(n, float), np.nan))
kappa_z  = lambda k, n: (np.asarray(k, float) - KAPPA_ISO) / sig_iso(n)

MDOT_PER_MBH = 1.26e38 / (ETA_RAD * 8.98755e20) / 1.98892e33 * 3.15576e7   # Msun/yr per Msun of BH at f_Edd = 1

# ── the clock and the figure style ──
TG = clock_grid(TG_LO, TG_HI, TG_STEP)      # THE CLOCK: t - t_event [Gyr] (starburst_vs_aging's np.arange(-3, 4.001, 0.25))
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 9,
                     "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "axes.titleweight": "bold", "pdf.fonttype": 42})
# THE PAPER FIGURES draw inside plt.rc_context(PAPER_RC): larger, no titles, the real run names, no diagnostic text
PAPER_RC = {"font.size": 18, "axes.labelsize": 21, "xtick.labelsize": 18, "ytick.labelsize": 18,
            "legend.fontsize": 17, "axes.titlesize": 18, "axes.grid": False}


def paper_save(fig, stem):
    save_figure(fig, stem, OUT, dpi=PAPER_DPI)


def frac_band(k, n, z=1.0, prior=None):
    """(k/n, lo, hi): the observed fraction and its Beta-posterior credible band at +-z (68 % for z = 1)."""
    return beta_interval(k, n, z=z, prior=prior or BETA_PRIOR)


wilson = frac_band        # the earlier cells call it by this name; the band it returns is the Beta one


def _nmode(x, h, ngrid=None):
    """The number of modes of the Gaussian KDE of x at bandwidth h."""
    return n_modes(x, h, KDE_NGRID if ngrid is None else ngrid)


def _hcrit(x, k=1, lo=None, hi=None, it=40):
    """Silverman's critical bandwidth: the SMALLEST h whose KDE has at most k modes."""
    return critical_bandwidth(x, k, lo=lo, hi=hi, iterations=it, ngrid=KDE_NGRID)


def _silverman(x, k=1, nboot=None, seed=SEED, nmin=20):
    """Silverman's bootstrap p for H0 = 'at most k modes'."""
    return silverman_test(x, k, nboot=200 if nboot is None else nboot, seed=seed, nmin=nmin, ngrid=KDE_NGRID)


def _dip(x, bw=None):
    """The KDE and the interior minimum between its two highest maxima; (nan, ...) with one mode."""
    return kde_dip(x, bw=bw, ngrid=KDE_NGRID)


def _cellrank(D, col, ctrl=None, q=None):
    """`col` ranked INSIDE a cell of the control quantiles (fixed epoch and mass); NaN in cells of < 4 rows."""
    ctrl = CTRL_COLS if ctrl is None else ctrl
    return cell_rank(D[col].to_numpy(float), [D[c].to_numpy(float) for c in ctrl if c in D.columns],
                     q=CTRL_Q if q is None else q)


def _auc_ctrl(D, col, m1, ctrl=None):
    """AUC of `col` toward m1 on the within-cell rank: the same statistic at fixed epoch and mass."""
    return mw_auc(_cellrank(D, col, ctrl), np.asarray(m1, bool))


def med_band(A, nmin=None, seed=SEED, nboot=None, grid=None):
    """A (n_gal, n_t) stack -> the median track, its bootstrap 16-84 band and the per-epoch finite count."""
    return median_band(A, nmin=NMIN if nmin is None else nmin, nboot=NBOOT if nboot is None else nboot, seed=seed,
                       n_columns=len(TG if grid is None else grid))


def to_grid(trel, y, grid=None):
    """One galaxy's track interpolated onto the clock; nothing is extrapolated past the sampled range."""
    return regrid(trel, y, TG if grid is None else grid)


def agn_states(mstar, mgas, mbh, fedd):
    """The four exclusive AGN states of an (n_t, n_gal) history block (agn.agn_states with these constants)."""
    S, D, X = agn.agn_states(mstar, mgas, mbh, fedd, gate=XRAY_FGAS_MAX, jet_logmbh=JET_LOGMBH, jet_fedd=JET_FEDD,
                             w_full=W_FULL, eta=ETA_RAD)
    return S, {k: D[k] for k in ("nobh", "big", "gate", "jet")}, X


# ── Part 1's vocabulary (the quantities, the clocks, the events, their labels) ──
EPOCHS = ["jet", "sft", "x1", "qt", "anc"]    # the five POINTS every tracked quantity is read at
PK_EPOCH = "pk"
P1_EV = {"jet": "t_jet", "x1": "t_x1", "gate": "t_gate", "big": "t_big", "ign": "t_ign", "acc": "t_acc",
         "sft": "t_sft", "qt": "t_qt", "anc": "t_anchor", "first": "t_first"}
P1_LAB = {"lsig_h2": r"$\log \Sigma_{\rm H_2}$  [$M_\odot$ kpc$^{-2}$]", "lsig_gas": r"$\log \Sigma_{\rm gas}$",
          "lr_gas": r"$\log R_{50,\rm gas}$  [kpc]",
          "comp": r"$-\log R_{50,\rm gas}/R_{50,\star}$", "kappa_gas": r"$\kappa_{\rm rot}$(gas)",
          "kz": r"$(\kappa_{\rm gas}-1/3)/s_{\rm iso}$", "lfgas": r"$\log M_{\rm gas}/M_\star$",
          "lfd": r"$\log M_{\rm dust}/M_\star$", "lfh2": r"$\log M_{\rm H_2}/M_\star$",
          "lssfr": r"$\log$ sSFR  [yr$^{-1}$]", "lms": r"$\log M_\star$", "xr": "X-ray channel on",
          "age": r"mass-weighted stellar age  [Gyr]", "lmdot": r"$\log \dot{M}_{\rm BH}$  [$M_\odot$ yr$^{-1}$]",
          "ldh2": r"$\log M_{\rm dust}/M_{\rm H_2}$", "ldg": r"$\log M_{\rm dust}/M_{\rm gas}$   (D/G)",
          "ldtm": r"$\log M_{\rm dust}/M_{\rm metals}$   (D/M)"}
_EVTEX = {"jet": r"t_{\rm jet}", "x1": r"t_{\rm x1}", "gate": r"t_{\rm gate}", "big": r"t_{\rm bigBH}",
          "ign": r"t_{\rm ign}", "acc": r"t_{\rm acc}", "sft": r"t_{\rm SFT}", "qt": r"t_{\rm QT}",
          "anc": r"t_{\rm anchor}", "first": r"t_{\rm first}"}
_wl = lambda k, o: P1_EV.get(k, k) + (f" {o:+.2f} Gyr" if o else "")
_wt = lambda k, o: _EVTEX.get(k, k) + (f" {o:+.2f}" if o else "")
WIN_LAB = f"{_wl(P1_WIN[0], P1_WOFF[0])} -> {_wl(P1_WIN[1], P1_WOFF[1])}"        # for prints
WIN_TEX = f"$[{_wt(P1_WIN[0], P1_WOFF[0])},\\, {_wt(P1_WIN[1], P1_WOFF[1])}]$"    # for axis labels

# ── THE SAMPLE: the m25 quenched rule on the catalogue cache, plus the mass / redshift / age cuts (view V1) ──
CAT = read_table(products.require("ism_prediction_catalogue")).to_pandas()
QM, _TOLLS = anchor_sample(CAT, rule=dict(mass_floor=MASS_FLOOR, passive_factor=PASSIVE_FACTOR, ngas_min=NGAS_MIN,
                                          nstar_min=NSTAR_MIN, dust_to_h2_min=DUST_TO_H2_MIN),
                           mass_min=MASS_MIN, z_max=Z_MAX, age_min=AGE_MIN, age_max=AGE_MAX, dusty_cut=DUSTY_CUT,
                           floor=FLOOR, he=HE, ssfr_floor=SSFR_FLOOR)


def branch_state(boxes=None, verbose=True):
    """starburst_vs_aging Part 1 on the library (view V1) -> ``(B1, FR, boxes used)``.

    ``B1[box] = dict(F, T, R)``: ``F`` the branch rows (events of ``critical_points``, every ``P1_TRK`` quantity at
    ``EPOCHS``, the ``P1_WIN`` / ``P1_WOFF`` window statistics, ``gid`` / ``uniq`` / ``ridx``), ``T[q][clock]`` the
    tracks on ``TG`` for every ``P1_CLOCKS``, ``R`` the raw series. A box without both products is skipped (and said).
    """
    boxes = BOXES_ALL if boxes is None else boxes
    B1, FR, used = {}, [], []
    for b in boxes:
        st = {n: products.check(n, box=b) for n in ("anchor_histories", "critical_points")}
        if any(s["status"] == "missing" for s in st.values()):
            print(f"{b:9s} SKIPPED: " + ", ".join(f"{n} missing ({s['path']})" for n, s in st.items()
                                                    if s["status"] == "missing"))
            continue
        ev = pd.read_csv(st["critical_points"]["path"])
        F, R = branch_pass(b, sample=QM, hist_file=st["anchor_histories"]["path"], events=ev, quantities=P1_TRK,
                           epochs=EPOCHS, drop_broken=P1_DROP_BROKEN, verbose=verbose,
                           carry=["z", "age", "log_mstar", "log_mbh", "lfd", "lfh2", "lfgas", "lssfr", "pop",
                                  "kz_cat", "central"],
                           he=HE, floor=FLOOR, ssfr_floor=SSFR_FLOOR, zdust=P1_ZDUST, passive_factor=PASSIVE_FACTOR,
                           mass_floor=MASS_FLOOR, tol=P1_TOL, burst=P1_BURST, peak_window=P1_PKW, nmin=P1_NMIN,
                           gate=XRAY_FGAS_MAX, jet_logmbh=JET_LOGMBH, jet_fedd=JET_FEDD, w_full=W_FULL)
        if not len(F):
            print(f"{b}: no branch survived the pass")
            continue
        F = pd.concat([F, window_stats(F, R, win=tuple(P1_WIN), off=tuple(P1_WOFF), pkq=P1_PKQ, mnq=P1_MNQ)], axis=1)
        T = {q: {c: tracks(F, R, q, clock=c, grid=TG) for c in P1_CLOCKS} for q in P1_TRK}
        B1[b] = dict(F=F, T=T, R=R)
        FR.append(F)
        used.append(b)
    FR = pd.concat(FR, ignore_index=True) if FR else pd.DataFrame()
    if verbose and len(FR):
        print(f"\n{len(FR)} branch rows, {int(FR['uniq'].sum())} unique galaxies;  the five POINT epochs {EPOCHS} "
              f"(nearest snapshot within {P1_TOL:g} Gyr), the window {WIN_LAB}, tracks on {P1_CLOCKS}")
    return B1, FR, used


# ── THE PEEL (Part 1 of the_split): its knobs are in [common] so every Q4 notebook peels the same way ──
P1B_FLOORS = {"lfd": FLOOR, "lssfr": float(np.log10(SSFR_FLOOR))}   # a pile-up AT A KNOWN FLOOR is censoring, not a
                         # population: zero dust is stored at FLOOR and zero SFR at SSFR_FLOOR
_CTX = {"sft": r"t-t_{\rm SFT}", "jet": r"t-t_{\rm jet}", "x1": r"t-t_{\rm x1}", "qt": r"t-t_{\rm QT}"}
P1D_NAMES = tuple(P1D_NAMES)
P1D_COL = dict(zip(P1D_NAMES, ["#d7191c", "#2166ac", "#9970ab"]))
_G3 = list(P1D_NAMES)


def peel_knobs():
    """The [common] P1B_* / P1D_* knobs as :func:`simbanator.selection.peel.peel` keywords."""
    return dict(on=P1D_ON, clock=P1B_CLOCK, uniq=P1B_UNIQ, nmin=P1B_NMIN, nper=P1B_NPER, ylim=tuple(P1B_YLIM),
                bw=P1B_BW, prom=P1B_PROM, deep=P1B_DEEP, floors=P1B_FLOORS, t0=P1D_T0, ny=P1D_NY, bright=P1D_BRIGHT,
                mincell=P1D_MINCELL, mingal=P1D_MINGAL, bridge=P1D_BRIDGE, nhit=P1D_NHIT, fhit=P1D_FHIT,
                pure=P1D_PURE, regions=P1D_REG, calibrate=P1D_CAL, names=P1D_NAMES)


def run_peel(B1, boxes):
    """THE PEEL of ``boxes`` (selection.peel with the [common] knobs) -> the library result; the membership is
    written into every ``B1[box]["F"]["grp_peel"]`` (the anchors of one galaxy inherit it through ``gid``)."""
    from simbanator.selection import peel as _P
    if P1B_CLOCK not in P1_CLOCKS:
        raise KeyError(f"P1B_CLOCK = {P1B_CLOCK!r} is not one of the clocks Part 1 built: {P1_CLOCKS}")
    if P1D_ON not in P1_TRK:
        raise KeyError(f"P1D_ON = {P1D_ON!r} is not tracked.  P1_TRK = {P1_TRK}")
    trk = {b: B1[b]["T"][P1D_ON][P1B_CLOCK] for b in boxes}
    uq = {b: B1[b]["F"]["uniq"].to_numpy(bool) for b in boxes}
    res = _P.peel({b: (trk[b][uq[b]] if P1B_UNIQ else trk[b]) for b in boxes}, TG, ypool=list(trk.values()),
                  **peel_knobs())
    for b in boxes:
        B1[b]["F"]["grp_peel"] = (_P.peel_labels(B1[b]["F"], res["boxes"][b]["grp"]) if P1B_UNIQ
                                  else res["boxes"][b]["grp"])
    return res


def peel_table(B1, boxes):
    """The ``peel_labels`` product rows: every branch row of ``boxes`` (box, snap, gal_id, gid, uniq, grp_peel)."""
    return pd.concat([B1[b]["F"][KEY + ["gid", "uniq", "grp_peel"]] for b in boxes], ignore_index=True)


print("THE SAMPLE: the m25 quenched rule on the catalogue cache, then "
      + ", ".join(l for l, _ in _TOLLS) + f"  ->  {len(QM)} anchor rows"
      + ("  (" + ", ".join(f"{l}: -{n}" for l, n in _TOLLS if n) + ")" if any(n for _, n in _TOLLS) else ""))
print("  per box: " + ", ".join(f"{b} {int((QM['box'] == b).sum())}" for b in BOXES_ALL if (QM['box'] == b).any())
      + f";  the dust label at log M_dust/M* = {DUSTY_CUT:g}: dusty {int((QM['pop'] == 'dusty').sum())}, "
        f"dust-poor {int((QM['pop'] == 'pure').sum())} (an observable, never the division)")
print(f"  X-ray gate f_gas < {XRAY_FGAS_MAX:g}; bootstrap NBOOT = {NBOOT};  output -> {OUT}")

# the cells use Part 0's underscore names too (_G3, _CTX, _EVTEX, _silverman, _dip, _cellrank, _auc_ctrl ...):
# a star import skips them unless they are listed
__all__ = [n for n in dir() if not n.startswith("__")]
