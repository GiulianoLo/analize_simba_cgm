"""Shared setup of origin.ipynb's last two parts: agn_states_dusty_vs_pure Parts 0 and 2a, restructure step 7
(2026-12-01).

The knobs live in ``params.toml [origin_agn]`` (read here, WITHOUT [common]: agn_states_dusty_vs_pure's own sample —
AGE_MIN 3 Gyr, DUSTY_CUT -4, P9_FLOOR -8.5 — differs from both starburst_vs_aging's and dusty_qgs_kappa_selection's).
origin.ipynb switches to it with::

    globals().update(params.load("q4_dgr_split", "origin_agn", common=False))
    from _agn import *

which REPLACES the kinematic parts' QM / CAT / CLS / POPS / DUSTY_CUT / ... in the notebook (the cells after it are
agn_states' own). What is the same: the sample (Part 0), the integrals and the three routes of Part 2a, line by line.

What changed (the shared products, as in _ba.py / _kap.py):
- the main branches are ``anchor_histories`` (G4), not ``ism_prediction_histories``;
- t_SFT / t_QT / tau_q (and Part 16's parent population, ``CLS``) are the G3 ``critical_points`` (D1), not
  the old ``ism_prediction`` event table; broken chains are dropped when DROP_BROKEN;
- Part 2a's records carry ``f_x_post`` (the X-ray duty fraction since t_SFT, dusty_qgs_kappa_selection Part 3's
  definition): Part 35 took that axis from Part 28's frames, built on Part 22's dose engine — both deleted with the
  dose x extent division;
- the environment variables XRAY_FGAS_MAX / AGN_NBOOT / P7_FEDD_ACT are knobs; everything is written to
  ``output/box_resolution/q4_dgr_split`` (``OUT``).
"""
import os
import warnings
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from astropy.table import Table
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu, spearmanr
from simbanator import agn
from simbanator.histories.events import regrid
from simbanator.io import output_dir, data_file, products, params
from simbanator.io.products import need
from simbanator.io.tables import read_table, as_str
from simbanator.obs import RELATIONS, relation_y
from simbanator.particles.ks import HE_FACTOR
from simbanator.plotting import save_figure
from simbanator.plotting.figures import count_histogram_behind
from simbanator.selection import quenched_sample
from simbanator.stats import mw_auc, median_band, auc_per_column, wilson

globals().update(params.load("q4_dgr_split", "origin_agn", show=False, common=False))

OUT = str(output_dir("box_resolution", "q4_dgr_split"))     # everything the Q4 notebooks write
os.makedirs(OUT, exist_ok=True)
CACHE_FITS = str(products.path("ism_prediction_catalogue"))  # every galaxy with log M* > 9.5 per (box, anchor)
HIST_FILE = str(products.path("anchor_histories", box="{box}"))     # G4: the main branches
KEY = ["box", "snap", "gal_id"]

POPS = {"dusty": dict(color="#d7191c", lw=2.6, ls="-",  label=rf"dusty QG  ($\log M_{{\rm dust}}/M_\star \geq {DUSTY_CUT:g}$)"),
        "pure":  dict(color="#2c7bb6", lw=2.2, ls="-",  label=rf"pure QG  ($\log M_{{\rm dust}}/M_\star < {DUSTY_CUT:g}$)")}

# ── the AGN states (Part 0) ──
MDOT_PER_MBH = 1.26e38 / (ETA_RAD * 8.98755e20) / 1.98892e33 * 3.15576e7   # Msun/yr per Msun of BH at f_Edd = 1
STATES = [("radiative", "#9467bd", r"radiative — accreting, no jets"),
          ("choked",    "#2ca02c", rf"X-ray choked — jets, $f_{{\rm gas}} \geq {XRAY_FGAS_MAX:g}$"),
          ("xray",      "#1f77b4", rf"X-ray on — full jets $+$ $f_{{\rm gas}} < {XRAY_FGAS_MAX:g}$"),
          ("dormant",   "0.55",    r"dormant — $\dot M_{\rm BH} = 0$")]
SKEYS  = [s for s, _, _ in STATES]
SCOL   = {s: c for s, c, _ in STATES}
SLAB   = {s: l for s, _, l in STATES}

TG = np.arange(TG_LO, TG_HI + 1e-3, TG_STEP)   # the SFT clock [Gyr] (Part 0's np.arange(-3, 4.001, 0.25))
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 9, "xtick.labelsize": 9.5,
                     "ytick.labelsize": 9.5, "axes.titleweight": "bold", "pdf.fonttype": 42})


def paper_save(fig, stem):
    save_figure(fig, stem, OUT, dpi=PAPER_DPI)


def med_band(A, stat="median", seed=11):
    """A (n_gal, n_t) stack -> the central track, its bootstrap 16-84 band and the per-epoch finite count; epochs under NMIN are blanked."""
    return median_band(A, nmin=NMIN, nboot=NBOOT, seed=seed, stat=stat, n_columns=len(TG))


def count_bg(ax, counts_by_pop, styles=None, headroom=2.8):
    """The source count per epoch drawn as a histogram BEHIND the tracks (one twin axis, every series on the same scale)."""
    st = styles if styles is not None else globals().get("GRPS", POPS)
    return count_histogram_behind(ax, TG, counts_by_pop, {p: st[p]["color"] for p in counts_by_pop}, headroom=headroom)


def to_grid(trel, y):
    """One galaxy's track interpolated onto TG; nothing is extrapolated past the sampled range."""
    return regrid(trel, y, TG)


def agn_states(mstar, mgas, mbh, fedd):
    """The four exclusive AGN states of an (n_t, n_gal) history block (agn.agn_states with these constants)."""
    S, D, X = agn.agn_states(mstar, mgas, mbh, fedd, gate=XRAY_FGAS_MAX, jet_logmbh=JET_LOGMBH, jet_fedd=JET_FEDD, w_full=W_FULL, eta=ETA_RAD)
    return S, {k: D[k] for k in ("nobh", "pjet", "fjrich", "quasar", "lowmbh")}, X


# ── THE SAMPLE (Part 0): the catalogue cache -> the quenched rule -> the mass / redshift / age cuts -> the dust split ──
CAT = read_table(need(CACHE_FITS, "paper_ism_prediction_boxes Part 1")).to_pandas()
_quenched, _ = quenched_sample(CAT["mstar"], CAT["sfr"], CAT["t_H_gyr"].to_numpy(float) * 1e9, ngas=CAT["ngas"], nstar=CAT["nstar"],
                               mdust=CAT["mdust"], mh2=CAT["mh2"], mass_floor=MASS_FLOOR, passive_factor=PASSIVE_FACTOR,
                               ngas_min=NGAS_MIN, nstar_min=NSTAR_MIN, dust_to_h2_min=DUST_TO_H2_MIN)
QM = CAT[_quenched].copy()
with np.errstate(divide="ignore", invalid="ignore"):
    _ms = np.where(QM["mstar"].to_numpy(float) > 0, QM["mstar"].to_numpy(float), np.nan)
    QM["log_mstar"] = np.log10(_ms)
    _fd = QM["mdust"].to_numpy(float) / _ms
    QM["lfd"]   = np.where(_fd > 0, np.log10(np.where(_fd > 0, _fd, 1.0)), P9_FLOOR)       # zero dust at the floor, never dropped
    QM["lfgas"] = np.log10(np.where(QM["mgas"].to_numpy(float) > 0, QM["mgas"].to_numpy(float) / _ms, np.nan))
    QM["lfh2"]  = np.log10(np.where(QM["mh2"].to_numpy(float) > 0, HE * QM["mh2"].to_numpy(float) / _ms, np.nan))
    QM["lssfr"] = np.log10(np.clip(np.maximum(QM["sfr"].to_numpy(float), 0.0) / _ms, SSFR_FLOOR, None))
    QM["re"]    = R_PROJ_OVER_3D * QM["r_half_star"].to_numpy(float)
    QM["lsig"]  = np.log10(np.where(QM["re"] > 0, 0.5 * _ms / (np.pi * QM["re"] ** 2), np.nan))
    _mbh = QM["mbh"].to_numpy(float)
    QM["log_mbh"] = np.where(_mbh > 0, np.log10(np.where(_mbh > 0, _mbh, 1.0)), np.nan)

_n_before = len(QM)
_cuts = [(f"log M* > {MASS_MIN:g}", QM["log_mstar"].to_numpy(float) > MASS_MIN)]
if Z_MAX is not None:
    _cuts.append((f"z <= {Z_MAX:g}", QM["z"].to_numpy(float) <= float(Z_MAX) + 1e-9))
if AGE_MIN is not None:
    _cuts.append((f"age >= {AGE_MIN:g} Gyr", QM["age"].to_numpy(float) >= float(AGE_MIN)))
if AGE_MAX is not None:
    _cuts.append((f"age <= {AGE_MAX:g} Gyr", QM["age"].to_numpy(float) <= float(AGE_MAX)))
_keep, _drop = np.ones(len(QM), bool), []
for _lab, _m in _cuts:                                    # each cut's own toll, in the order it is applied
    _drop.append((_lab, int((_keep & ~_m).sum())))
    _keep &= _m
QM = QM[_keep].reset_index(drop=True)
QM["pop"] = np.where(QM["lfd"].to_numpy(float) >= DUSTY_CUT, "dusty", "pure")


def read_events(boxes):
    """The G3 critical points of ``boxes`` (box, snap, gal_id, t_sft, t_qt, tau_q, ...), broken chains dropped when
    DROP_BROKEN: the role the old ism_prediction event table played (Part 16's parent population too)."""
    out = []
    for b in boxes:
        st = products.check("critical_points", box=b)
        if st["status"] == "missing":
            print(f"{b}: critical_points missing ({st['path']}) — no SFT / QT for this box")
            continue
        ev = pd.read_csv(st["path"])
        if DROP_BROKEN and "broken" in ev.columns:
            ev = ev[~ev["broken"].astype(bool)]
        out.append(ev)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=KEY + ["t_sft", "t_qt", "tau_q"])


CLS = read_events(BOXES + [NOX_BOX])      # every box with events, as the old class table
CLS_COLS = ["t_sft", "t_qt", "tau_q"]
QM = QM.merge(CLS[KEY + CLS_COLS], on=KEY, how="left")    # left join: a branch without events keeps NaN

print("THE SAMPLE (agn_states_dusty_vs_pure Part 0): the m25 quenched rule on the catalogue cache, then "
      + ", ".join(l for l, _ in _cuts) + f"  ->  {_n_before} -> {len(QM)} rows"
      + ("  (" + ", ".join(f"{l}: -{n}" for l, n in _drop if n) + ")" if any(n for _, n in _drop) else ""))
print("  per box: " + ", ".join(f"{b} {int((QM['box'] == b).sum())}" for b in BOXES if (QM['box'] == b).any())
      + f";  the dust split at log M_dust/M* = {DUSTY_CUT:g}: dusty {int((QM['pop'] == 'dusty').sum())}, "
      f"pure {int((QM['pop'] == 'pure').sum())};  t_SFT from critical_points on {int(np.isfinite(QM['t_sft']).sum())} rows")
print(f"  X-ray gate f_gas < {XRAY_FGAS_MAX:g}; full jet at w_jet >= {W_FULL:g}; output -> {OUT}")

HAVE_MD, HAVE_MH2, BOXES_OK, CHAIN_COV = {}, {}, [], {}
for _b in BOXES:
    _p = HIST_FILE.format(box=_b)
    if not os.path.exists(_p):
        print(f"{_b}: {_p} missing — projects/pipeline/jobs/build_anchor_histories_job.py builds it (cluster); skipped")
        continue
    with h5py.File(_p, "r") as _f:
        _g0 = _f[next(iter(_f))]
        HAVE_MD[_b], HAVE_MH2[_b] = "mdust" in _g0, "mh2" in _g0
        _sub, _nh = QM[QM["box"] == _b], 0
        for _a, _Sa in _sub.groupby("snap"):
            _k = f"snap{int(_a):03d}"
            if _k in _f:
                _ids = set(int(_v) for _v in _f[_k]["gal_ids"][:])
                _nh += int(sum(int(_x) in _ids for _x in _Sa["gal_id"]))
        CHAIN_COV[_b] = (_nh, len(_sub))
    BOXES_OK.append(_b)
print("the sample on the anchor_histories chains: "
      + ", ".join(f"{b} {CHAIN_COV[b][0]}/{CHAIN_COV[b][1]} ({100 * CHAIN_COV[b][0] / max(1, CHAIN_COV[b][1]):.0f} %)"
                  for b in BOXES_OK))

# ── Part 2a: the AGN history integrated in time, and THE THREE ROUTES ──
CATS = [("never armed",            "#7b3294", "the channel never fired"),
        ("under-dosed",            "#b07aa1", f"it fired for less than {PF_EX:g} Gyr"),
        ("dosed, then quiet",      "#4daf4a", f"dosed, then off for >= {PF_TQ:g} Gyr"),
        ("dosed and still firing", "#d7191c", "dosed, firing now, dusty anyway")]
CCOL = {c: k for c, k, _ in CATS}
ROUTES = [("dusty, dosed & firing",   "#d7191c", 2.7, "-",  "dusty — dosed and STILL FIRING (the unexplained residual)"),
          ("dusty, timing-explained", "#f0a860", 2.4, "-",  "dusty — never armed, under-dosed or gone quiet (the timing explains it)"),
          ("dust-poor",               "#2c7bb6", 2.2, "-",  rf"dust-poor  ($\log M_{{\rm dust}}/M_\star < {DUSTY_CUT:g}$)")]
GRPS = {g: dict(color=c, lw=lw, ls=ls, label=lab) for g, c, lw, ls, lab in ROUTES}
G3   = list(GRPS)
GSHORT = {G3[0]: "firing", G3[1]: "timing", G3[2]: "dust-poor"}      # the short tags the printed tables use
GPAIRS = [(G3[0], G3[2]), (G3[1], G3[2]), (G3[0], G3[1])]


def route_cat(d):
    """The four-way AGN-timing category of a DOSE frame: never armed / under-dosed / dosed-then-quiet / dosed and still firing."""
    never = np.asarray(d["n_x"], int) == 0
    ex, tq = np.asarray(d["e_x"], float), np.asarray(d["t_quiet"], float)
    return np.where(never, CATS[0][0], np.where(ex < PF_EX, CATS[1][0], np.where(tq >= PF_TQ, CATS[2][0], CATS[3][0])))


def route_grp(d):
    """The three routes: of the DUSTY galaxies, which ones the AGN timing accounts for and which ones it does not."""
    dusty = np.asarray(d["lfd"], float) >= DUSTY_CUT
    return np.where(dusty & (np.asarray(d["cat"]) == CATS[3][0]), G3[0], np.where(dusty, G3[1], G3[2]))


p7log = lambda v: np.log10(np.where(np.asarray(v, float) > 0, np.asarray(v, float), np.nan))


def dose_frame():
    """Part 2a's pass -> ``(DOSE_ALL, DOSE)``: one record per galaxy-anchor of the sample (the accretion and coupling
    integrals, the clocks, the anchor metallicity, ``f_x_post``) with its route; DOSE = the P7_ZMAX subset. Also writes
    agn_states_dose_vs_dust_galaxies.csv."""
    P7S = QM[QM["box"].isin(BOXES_OK) & np.isfinite(QM["lfd"])].copy()
    p7rows, p7_nochain = [], {b: 0 for b in BOXES_OK}
    for b in BOXES_OK:
        sub = P7S[P7S["box"] == b]
        want = {(int(s), int(i)): r for (s, i), r in zip(zip(sub["snap"], sub["gal_id"]), sub.to_dict("records"))}
        seen = set()
        with h5py.File(HIST_FILE.format(box=b), "r") as f:
            for grpname in f:
                a = int(grpname.replace("snap", ""))
                if not any(k[0] == a for k in want):
                    continue
                gh = f[grpname]
                t = gh["t_yr"][:] / 1e9; order = np.argsort(t); t = t[order]
                if len(t) < 2:
                    continue
                ms7, mg7, mbh7, fedd7 = (gh[c][:][order] for c in ("mstar", "mgas", "mbh", "fedd"))
                zg7 = gh["zgas"][:][order] if "zgas" in gh else None
                S7, _, X7 = agn_states(ms7, mg7, mbh7, fedd7)
                dtw  = np.gradient(t)
                xr   = np.nan_to_num(S7["xray"]) > 0.5
                jt   = xr | (np.nan_to_num(S7["choked"]) > 0.5)
                wj   = np.nan_to_num(X7["wjet"])
                mdot = np.nan_to_num(X7["mdot"])
                act  = X7["exist"] & np.isfinite(fedd7) & (fedd7 >= P7_FEDD_ACT)
                for j, gid in enumerate(gh["gal_ids"][:]):
                    key = (a, int(gid))
                    if key not in want:
                        continue
                    r, ex = want[key], X7["exist"][:, j]
                    if not ex.any():
                        continue
                    t_anc = float(t[ex][-1])
                    k_anc = int(np.flatnonzero(ex)[-1])
                    if P7_WINDOW is None:
                        t0 = -np.inf
                    elif isinstance(P7_WINDOW, str):
                        t0 = float(r.get("t_sft", np.nan))
                        t0 = t0 if np.isfinite(t0) else -np.inf
                    else:
                        t0 = t_anc - float(P7_WINDOW)
                    win = ex & (t >= t0)
                    if not win.any():
                        continue
                    xj, aj, jj = xr[:, j] & win, act[:, j] & win, jt[:, j] & win
                    mdj, wjj = mdot[:, j], wj[:, j]

                    def ig(m, w=None):
                        return float(np.sum(dtw[m] * (1.0 if w is None else w[m]))) if m.any() else 0.0

                    e_x, e_x_act = ig(xj), ig(xj & aj)
                    fed_x = fedd7[xj, j]; fed_x = fed_x[np.isfinite(fed_x)]
                    # the X-ray duty fraction since t_SFT over the whole branch (dusty_qgs_kappa_selection Part 3's f_x_post),
                    # Part 35's dose axis — it took it from Part 28 / Part 22, both deleted
                    t_sft = float(r.get("t_sft", np.nan))
                    post = ex & (t >= t_sft) if np.isfinite(t_sft) else np.zeros(len(t), bool)
                    xall = xr[:, j] & ex
                    seen.add(key)
                    p7rows.append(dict(
                        box=b, snap=a, gal_id=int(gid), z=float(r["z"]), pop=r["pop"], lfd=float(r["lfd"]), lfh2=float(r["lfh2"]),
                        age=float(r["age"]), log_mstar=float(r["log_mstar"]), log_mbh=float(r["log_mbh"]), lfgas=float(r["lfgas"]),
                        m_acc=1e9 * ig(win, mdj), m_acc_x=1e9 * ig(xj, mdj), m_acc_jet=1e9 * ig(jj, mdj),
                        k_energy=1e9 * ig(win, wjj * mdj),
                        k_time=ig(win, wjj), k_time_act=ig(aj, wjj),
                        e_x=e_x, e_x_act=e_x_act, f_dead_x=(e_x - e_x_act) / e_x if e_x > 0 else np.nan,
                        fedd_x_med=float(np.median(fed_x)) if len(fed_x) else np.nan,
                        t_anchor=t_anc, t_last_x=float(t[xj][-1]) if xj.any() else np.nan,
                        t_quiet=t_anc - float(t[xj][-1]) if xj.any() else np.nan,
                        t_since_acc=t_anc - float(t[aj][-1]) if aj.any() else np.nan,
                        n_x=int(xj.sum()), n_snap=int(win.sum()), f_x=float(xj.sum() / max(1, win.sum())),
                        f_x_post=float(np.sum(dtw[xall & post]) / np.sum(dtw[post])) if post.any() else np.nan,
                        t_span=t_anc - float(t[win][0]), dt_samp=float(np.median(np.diff(t))),
                        mbh_start=float(mbh7[win, j][0]) if np.isfinite(mbh7[win, j][0]) else np.nan,
                        zgas=float(zg7[k_anc, j]) if (zg7 is not None and np.isfinite(zg7[k_anc, j])) else np.nan))
        p7_nochain[b] = len(want) - len(seen)

    DOSE_ALL = pd.DataFrame(p7rows)
    if not len(DOSE_ALL):
        print("Part 2a: none of the selected anchors has a main-branch chain — nothing to integrate, and no routes.")
        return DOSE_ALL, DOSE_ALL
    for src, dst in (("m_acc", "lm_acc"), ("m_acc_x", "lm_acc_x"), ("m_acc_jet", "lm_acc_jet"), ("k_energy", "lk_energy")):
        DOSE_ALL[dst] = p7log(DOSE_ALL[src])
    DOSE_ALL["dusty"] = DOSE_ALL["lfd"].to_numpy(float) >= DUSTY_CUT
    DOSE_ALL["never"] = DOSE_ALL["n_x"].to_numpy(int) == 0
    DOSE_ALL["cat"]   = route_cat(DOSE_ALL)
    DOSE_ALL["grp"]   = route_grp(DOSE_ALL)
    DOSE = (DOSE_ALL if P7_ZMAX is None else DOSE_ALL[DOSE_ALL["z"] <= P7_ZMAX + 1e-9]).reset_index(drop=True)
    _w = ("the whole tracked branch" if P7_WINDOW is None else
          ("since t_SFT" if isinstance(P7_WINDOW, str) else f"the last {float(P7_WINDOW):g} Gyr before the anchor"))
    print(f"Part 2a — the AGN history integrated over {_w}, X-ray gate {XRAY_FGAS_MAX:g}, accretion floor f_Edd = {P7_FEDD_ACT:g}: "
          f"{len(DOSE_ALL)} galaxy-anchors (" + ", ".join(f"{b} {int((DOSE_ALL['box'] == b).sum())}" for b in BOXES_OK)
          + (" ; without a chain: " + ", ".join(f"{b} {n}" for b, n in p7_nochain.items() if n) if any(p7_nochain.values()) else "")
          + f"); DOSE = {len(DOSE)} rows")
    print(f"  the three routes (dust split at {DUSTY_CUT:g}; 'fully dosed' = E_x >= {PF_EX:g} Gyr, 'still firing' = t_quiet < {PF_TQ:g} Gyr):")
    for b in BOXES_OK:
        G_ = DOSE_ALL[DOSE_ALL["box"] == b]
        print(f"  {BOX_LABEL[b]}: {len(G_)} anchors — " + ", ".join(f"{g} {int((G_['grp'] == g).sum())}" for g in G3))
    DOSE_ALL.to_csv(os.path.join(OUT, "agn_states_dose_vs_dust_galaxies.csv"), index=False)
    return DOSE_ALL, DOSE


__all__ = [n for n in dir() if not n.startswith("__")]
