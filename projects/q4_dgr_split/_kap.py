"""Shared setup of origin.ipynb's kinematic parts: dusty_qgs_kappa_selection Parts 0, 2 (the rule) and 3 (the branch
pass), restructure step 7 (2026-12-01).

The knobs live in ``params.toml [origin]`` (read here, WITHOUT [common]: this is dusty_qgs_kappa_selection's own sample,
not starburst_vs_aging's, so its DUSTY_CUT / P9_FLOOR / NMIN / NBOOT are its own). The notebook starts with::

    from simbanator.io import params
    globals().update(params.load("q4_dgr_split", "origin", common=False))
    from _kap import *
    H = branch_state()                 # Part 3: H[box] = dict(F, T)

What is the same as the notebook: the sample (Part 0, the m25 quenched rule + the mass / redshift / age cuts), the
kinematic rule (Part 2: rotating = (kappa_gas - 1/3)/s_iso(N_gas) > ROT_SIG, ANDed with log M* > ROT_MASS when set),
``KCLS_OF``, and Part 3's ``_pass3`` line by line (the same records, the same tracks on the SFT and the X-ray clocks).

What changed (the shared products, as in _ba.py / view V1):
- the main branches are ``anchor_histories`` (G4: star-ID chains in m25 / m100, caesar progen in m50 / m50nox; the
  layout of the old ``ism_prediction_histories``, one group snapNNN per anchor), not ``ism_prediction_histories``;
- the kinematics and radii come from the SAME groups (V1 moved them onto the chain): the ``agn_states_kin_histories``
  sidecar, walked separately over caesar progen and joined by (snap, gal_id), is gone, and with it the catalogue walk
  (``_catcfg3`` / ``_read3`` / ``_kinbuild3``, P3_KIN_BUILD, P3_CATDIR). ``_kinread3`` keeps its name and its return
  layout, so Parts 14-16 read the kinematics exactly as before;
- t_SFT / t_QT / tau_q are the G3 ``critical_points`` (D1), not the old ``ism_prediction`` event table; broken chains are
  dropped when DROP_BROKEN (= starburst_vs_aging's P1_DROP_BROKEN);
- the environment variables XRAY_FGAS_MAX / AGN_NBOOT are knobs; everything is written to
  ``output/box_resolution/q4_dgr_split`` (``OUT``).
"""
import os
import time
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
from simbanator.particles import grains
from simbanator.particles.ks import HE_FACTOR
from simbanator.plotting import save_figure
from simbanator.selection import quenched_sample
from simbanator.stats import mw_auc, median_band, wilson, weighted_quantile, time_weighted_mean

globals().update(params.load("q4_dgr_split", "origin", show=False, common=False))

OUT = str(output_dir("box_resolution", "q4_dgr_split"))     # everything the Q4 notebooks write
os.makedirs(OUT, exist_ok=True)
CACHE_FITS = str(products.path("ism_prediction_catalogue"))  # every galaxy with log M* > 9.5 per (box, anchor)
HIST_FILE = str(products.path("anchor_histories", box="{box}"))     # G4: the main branches + the kinematics on them
EVENTS_FILE = str(products.path("critical_points", box="{box}"))    # G3: t_SFT / t_QT / tau_q (and the AGN events)
KEY = ["box", "snap", "gal_id"]

POPS = {"dusty": dict(color="#d7191c", lw=2.6, ls="-", label=rf"dusty QG  ($\log M_{{\rm dust}}/M_\star \geq {DUSTY_CUT:g}$)"),
        "pure":  dict(color="#2c7bb6", lw=2.2, ls="-", label=rf"dust-poor QG  ($\log M_{{\rm dust}}/M_\star < {DUSTY_CUT:g}$)")}

# ── kappa_rot(gas) against the isotropic null: s_iso(N) = sqrt(4/45 / 0.6 N) = 0.385 / sqrt(N) (Part 0) ──
KAPPA_ISO  = 1.0 / 3.0                                  # the isotropic expectation
KAPPA_VARF, KAPPA_WEFF = 4.0 / 45.0, 0.6                # Var(v_phi^2/v^2) for a uniform direction, and N_eff / N
KAPPA_C    = float(np.sqrt(KAPPA_VARF / KAPPA_WEFF))    # s_iso(N) = KAPPA_C / sqrt(N) = 0.385 / sqrt(N)

sig_iso   = lambda n: KAPPA_C / np.sqrt(np.where(np.asarray(n, float) > 0, np.asarray(n, float), np.nan))
kappa_cut = lambda n, sig=None: KAPPA_ISO + (ROT_SIG if sig is None else sig) * sig_iso(n)
kappa_z   = lambda k, n: (np.asarray(k, float) - KAPPA_ISO) / sig_iso(n)     # the significance above isotropy


def rot_rule(kz, log_mstar=None, sig=None, mcut="default"):
    """THE SELECTION, for any set of rows and in one place: the kinematic significance above ROT_SIG and, when the mass axis
    is on, log M* above ROT_MASS."""
    m = np.asarray(kz, float) > (ROT_SIG if sig is None else float(sig))
    mc = ROT_MASS if mcut == "default" else mcut
    if mc is not None:
        m = m & (np.asarray(log_mstar, float) > float(mc))
    return m


_MTXT = "" if ROT_MASS is None else rf"  and  $\log M_\star > {ROT_MASS:g}$"
KCLS = {"rot": dict(color="#b2182b", lw=2.6, ls="-",  short="rotating" + ("" if ROT_MASS is None else ", massive"),
                    label=rf"rotating gas  ($\kappa_{{\rm gas}} > 1/3 + {ROT_SIG:g}\,s_{{\rm iso}}(N_{{\rm gas}})$)" + _MTXT),
        "iso": dict(color="#2166ac", lw=2.4, ls="-",
                    short="not resolved as rotating" if ROT_MASS is None else "the rest",
                    label=(rf"no resolved rotation  ($\kappa_{{\rm gas}} \leq 1/3 + {ROT_SIG:g}\,s_{{\rm iso}}$)"
                           if ROT_MASS is None else
                           rf"the rest  (no resolved rotation, or $\log M_\star \leq {ROT_MASS:g}$)"))}
KC = list(KCLS)                                          # ["rot", "iso"], the drawing order

# ── the AGN states (Part 0) ──
MDOT_PER_MBH = 1.26e38 / (ETA_RAD * 8.98755e20) / 1.98892e33 * 3.15576e7   # Msun/yr per Msun of BH at f_Edd = 1
STATES = [("radiative", "#9467bd", r"radiative — accreting, no jets"),
          ("choked",    "#2ca02c", rf"X-ray choked — jets, $f_{{\rm gas}} \geq {XRAY_FGAS_MAX:g}$"),
          ("xray",      "#1f77b4", rf"X-ray on — full jets $+$ $f_{{\rm gas}} < {XRAY_FGAS_MAX:g}$"),
          ("dormant",   "0.55",    r"dormant — $\dot M_{\rm BH} = 0$")]
SKEYS  = [s for s, _, _ in STATES]
SCOL   = {s: c for s, c, _ in STATES}
SLAB   = {s: l for s, _, l in STATES}

# ── the clock and the estimator settings ──
TG = np.arange(TG_LO, TG_HI + 1e-3, TG_STEP)   # THE CLOCK: t - t_SFT (and t - t_x1) [Gyr] (Part 0's np.arange(-3, 4.001, 0.25))
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 9, "xtick.labelsize": 9.5,
                     "ytick.labelsize": 9.5, "axes.titleweight": "bold", "pdf.fonttype": 42})


def paper_save(fig, stem):
    save_figure(fig, stem, OUT, dpi=PAPER_DPI)


def med_band(A, nmin=None, seed=11, nboot=None):
    """A (n_gal, n_t) stack -> the median track, its bootstrap 16-84 band and the per-epoch finite count; epochs under nmin blanked."""
    return median_band(A, nmin=NMIN if nmin is None else nmin, nboot=NBOOT if nboot is None else nboot, seed=seed, n_columns=len(TG))


def to_grid(trel, y, grid=None):
    """One galaxy's track interpolated onto the clock; nothing is extrapolated past the sampled range."""
    return regrid(trel, y, TG if grid is None else grid)


def agn_states(mstar, mgas, mbh, fedd):
    """The four exclusive AGN states of an (n_t, n_gal) history block (agn.agn_states with these constants)."""
    S, D, X = agn.agn_states(mstar, mgas, mbh, fedd, gate=XRAY_FGAS_MAX, jet_logmbh=JET_LOGMBH, jet_fedd=JET_FEDD, w_full=W_FULL, eta=ETA_RAD)
    return S, {k: D[k] for k in ("nobh", "big", "gate", "jet")}, X


# ── THE SAMPLE (Part 0): the catalogue cache -> the quenched rule -> the mass / redshift / age cuts -> the dust LABEL ──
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
    QM["lngas"] = np.log10(np.where(QM[NGAS_COL].to_numpy(float) > 0, QM[NGAS_COL].to_numpy(float), np.nan))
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
    DROP_BROKEN: the role the old ism_prediction event table played (its SFT / QT / tau_q)."""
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


CLS = read_events(BOXES + [NOX_BOX])
CLS_COLS = ["t_sft", "t_qt", "tau_q"]
QM = QM.merge(CLS[KEY + CLS_COLS], on=KEY, how="left")    # left join: a branch without events keeps NaN

# ── THE KINEMATIC RULE (Part 2) on every row of the sample ──
_kv, _nv = QM[KAPPA_COL].to_numpy(float), QM[NGAS_COL].to_numpy(float)
QM["s_iso"] = sig_iso(_nv)
QM["kz"]    = kappa_z(_kv, _nv)
QM["k_cut"] = kappa_cut(_nv, ROT_SIG)
_rot = rot_rule(QM["kz"], QM["log_mstar"])
QM["rot"]  = _rot
QM["kcls"] = np.where(_rot, "rot", "iso")
QM["kappa_z_cat"] = QM["kz"]
KROT = {(b_, int(s_), int(g_)): bool(r_) for b_, s_, g_, r_ in zip(QM["box"], QM["snap"], QM["gal_id"], QM["rot"])}
KCLS_OF = {k: ("rot" if v else "iso") for k, v in KROT.items()}      # THE lookup every later part joins on


def kcls_of(box, snaps, gal_ids):
    """Part 2's class of any (box, snap, gal_id) rows; None where the row is not in the sample."""
    return np.array([KCLS_OF.get((box, int(s), int(g))) for s, g in zip(np.asarray(snaps), np.asarray(gal_ids))], dtype=object)


print("THE SAMPLE (dusty_qgs_kappa_selection Part 0): the m25 quenched rule on the catalogue cache, then "
      + ", ".join(l for l, _ in _cuts) + f"  ->  {_n_before} -> {len(QM)} rows"
      + ("  (" + ", ".join(f"{l}: -{n}" for l, n in _drop if n) + ")" if any(n for _, n in _drop) else ""))
print("  per box: " + ", ".join(f"{b} {int((QM['box'] == b).sum())}" for b in BOXES if (QM['box'] == b).any())
      + f";  the dust LABEL at log M_dust/M* = {DUSTY_CUT:g}: dusty {int((QM['pop'] == 'dusty').sum())}, "
      f"dust-poor {int((QM['pop'] == 'pure').sum())}")
print(f"  THE RULE (Part 2): rotating = kappa_gas > 1/3 + {ROT_SIG:g} s_iso(N_gas)"
      + (f" AND log M* > {ROT_MASS:g}" if ROT_MASS is not None else "")
      + f":  rotating {int(QM['rot'].sum())} / not {int((~QM['rot']).sum())};  "
      f"t_SFT from critical_points on {int(np.isfinite(QM['t_sft']).sum())} rows")
print(f"  X-ray gate f_gas < {XRAY_FGAS_MAX:g}; bootstrap NBOOT = {NBOOT};  output -> {OUT}")

# ── which boxes have the histories product, and how much of the sample it covers ──
HAVE_MD, HAVE_MH2, HAVE_Z, BOXES_OK, CHAIN_COV = {}, {}, {}, [], {}
for _b in BOXES:
    _p = HIST_FILE.format(box=_b)
    if not os.path.exists(_p):
        print(f"{_b}: {_p} missing — projects/pipeline/jobs/build_anchor_histories_job.py builds it (cluster); skipped")
        continue
    with h5py.File(_p, "r") as _f:
        _g0 = _f[next(iter(_f))]
        HAVE_MD[_b], HAVE_MH2[_b], HAVE_Z[_b] = "mdust" in _g0, "mh2" in _g0, "zgas" in _g0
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

# ── Part 3: the branch pass ──
P3_LAB = {"kappa_gas": r"$\kappa_{\rm rot}$(gas)", "comp": r"$-\log\,R_{50}({\rm gas})/R_{50}(\star)$",
          "lr_gas": r"$\log R_{50}({\rm gas})$  [kpc]", "lfd": r"$\log M_{\rm dust}/M_\star$", "ldtm": r"$\log M_{\rm dust}/(M_{\rm dust} + Z M_{\rm gas})$",
          "lz": r"$\log Z_{\rm gas}$", "lfgas": r"$\log M_{\rm gas}/M_\star$", "lfh2": r"$\log 1.36\,M_{\rm H_2}/M_\star$",
          "lssfr": r"$\log$ sSFR [yr$^{-1}$]", "lms": r"$\log M_\star$", "xr": "X-ray channel on",
          "fgas": r"$M_{\rm gas}/M_\star$", "lr_star": r"$\log R_{50}(\star)$  [kpc]",
          "lsig_star": r"$\log \Sigma_\star$  [$M_\odot$ kpc$^{-2}$]",
          "lsig_gas": r"$\log \Sigma_{\rm gas}$  [$M_\odot$ kpc$^{-2}$]",
          "lsig_h2": r"$\log \Sigma_{\rm H_2}$  [$M_\odot$ kpc$^{-2}$]"}
KIN_COLS = ("kappa_gas", "kappa_star", "r_gas", "r_star", "mhi", "ngas")   # the old sidecar's columns
P3_KIN_FILE = HIST_FILE     # where the kinematics are now (Part 4b names it in a message): the histories file itself


def _kinread3(box):
    """{anchor: {col: (n_snap, n_gal)}, "snaps", "gal_ids"} — the kinematics of every anchor's chain, read from the
    anchor_histories groups themselves (the layout of the old agn_states_kin_histories sidecar, so Parts 3 and 14-16
    match them on (snap, gal_id) exactly as before; here the match is the identity). Radii in physical kpc."""
    kp = HIST_FILE.format(box=box)
    if not os.path.exists(kp):
        return {}
    out = {}
    with h5py.File(kp, "r") as f:
        for k in f:
            if not k.startswith("snap"):
                continue
            g = f[k]
            out[int(k[4:])] = {c: g[c][:] for c in ("snaps", "gal_ids") + KIN_COLS if c in g}
    return out


def _pass3(box):
    """One box's chains -> (the per-galaxy frame, the gridded tracks on both clocks). Only Part 0's sample enters."""
    sub = QM[QM["box"] == box]
    want = {(int(s), int(i)): r for (s, i), r in zip(zip(sub["snap"], sub["gal_id"]), sub.to_dict("records"))}
    rows, T = [], {c: {"sft": [], "x1": []} for c in P3_TRK}
    KIN = _kinread3(box)
    with h5py.File(HIST_FILE.format(box=box), "r") as f:
        for gname in f:
            a = int(gname.replace("snap", ""))
            if not any(k[0] == a for k in want):
                continue
            gh = f[gname]
            t = gh["t_yr"][:] / 1e9; o = np.argsort(t); t = t[o]
            if len(t) < 3:
                continue
            ms, sfr, mg, mbh, fedd = (gh[c][:][o] for c in ("mstar", "sfr", "mgas", "mbh", "fedd"))
            md = gh["mdust"][:][o] if "mdust" in gh else np.full_like(ms, np.nan)
            mh = gh["mh2"][:][o] if "mh2" in gh else np.full_like(ms, np.nan)
            zg = gh["zgas"][:][o] if "zgas" in gh else np.full_like(ms, np.nan)
            S, D, X = agn_states(ms, mg, mbh, fedd)
            dtw = np.gradient(t)
            # matched on the snapshot numbers and the galaxy ids THEMSELVES, never on the array order
            _sh = np.asarray(gh["snaps"][:]).astype(int)[o] if "snaps" in gh else None
            _gid_h = np.asarray(gh["gal_ids"][:]).astype(np.int64)
            _K, kin = KIN.get(a), {}
            if _K is not None and _sh is not None:
                _rs = {int(v): i for i, v in enumerate(np.asarray(_K["snaps"]).astype(int))}
                _ri = {int(v): j for j, v in enumerate(np.asarray(_K["gal_ids"]).astype(np.int64))}
                _row = np.array([_rs.get(int(v), -1) for v in _sh]); _col = np.array([_ri.get(int(v), -1) for v in _gid_h])
                _mr, _mc = _row >= 0, _col >= 0
                for _cc in ("kappa_gas", "r_gas", "r_star", "ngas"):
                    if _cc in _K and _mr.any() and _mc.any():
                        _B = np.full((len(_sh), len(_gid_h)), np.nan)
                        _B[np.ix_(_mr, _mc)] = np.asarray(_K[_cc], float)[np.ix_(_row[_mr], _col[_mc])]
                        kin[_cc] = _B
            _nan2 = np.full_like(ms, np.nan)
            _kg, _rg, _rs2 = kin.get("kappa_gas", _nan2), kin.get("r_gas", _nan2), kin.get("r_star", _nan2)
            xray = np.nan_to_num(S["xray"]) > 0.5
            gate = np.nan_to_num(D["gate"]) > 0.5
            big  = np.nan_to_num(D["big"]) > 0.5
            jet  = np.nan_to_num(D["jet"]) > 0.5
            for j, gid in enumerate(gh["gal_ids"][:]):
                key = (a, int(gid))
                if key not in want:
                    continue
                r, ex = want[key], X["exist"][:, j]
                if ex.sum() < 3:
                    continue
                ka = int(np.flatnonzero(ex)[-1]); t_anc = float(t[ka])
                xj = xray[:, j] & ex
                first = lambda m: float(t[m][0]) if m.any() else np.nan
                t_x1, t_sft = first(xj), float(r.get("t_sft", np.nan))
                with np.errstate(all="ignore"):
                    den = np.where(ex, ms[:, j], np.nan)
                    met = zg[:, j] * mg[:, j]                                  # the metal mass in the gas phase
                    # the dust ratios are FLOORED at 10^P9_FLOOR, exactly as Part 0 floors the anchor value
                    v = {"lfd":   np.log10(np.where(ex, np.clip(md[:, j] / den, 10 ** P9_FLOOR, None), np.nan)),
                         "ldtm":  np.log10(np.where((met > 0) & ex, np.clip(md[:, j] / (md[:, j] + met), 10 ** P9_FLOOR, None), np.nan)),
                         "lz":    np.log10(np.where((zg[:, j] > 0) & ex, zg[:, j], np.nan)),
                         "lfgas": np.log10(np.where((mg[:, j] > 0) & ex, mg[:, j] / den, np.nan)),
                         "lfh2":  np.log10(np.where((mh[:, j] > 0) & ex, HE * mh[:, j] / den, np.nan)),
                         "lssfr": np.log10(np.where(ex, np.clip(np.maximum(sfr[:, j], 0.0) / den, SSFR_FLOOR, None), np.nan)),
                         "lms":   np.log10(np.where(ex, ms[:, j], np.nan)),
                         "xr":    np.where(ex, xj.astype(float), np.nan),
                         "fgas":  np.where(ex, X["fgas"][:, j], np.nan),
                         "kappa_gas": np.where(ex, _kg[:, j], np.nan),
                         "comp":  -np.log10(np.where((_rg[:, j] > 0) & (_rs2[:, j] > 0) & ex, _rg[:, j] / _rs2[:, j], np.nan)),
                         "lr_gas": np.log10(np.where((_rg[:, j] > 0) & ex, _rg[:, j], np.nan)),
                         "lr_star": np.log10(np.where((_rs2[:, j] > 0) & ex, _rs2[:, j], np.nan)),
                         "lsig_star": np.log10(np.where((_rs2[:, j] > 0) & ex, 0.5 * ms[:, j] / (np.pi * _rs2[:, j] ** 2), np.nan)),
                         "lsig_gas": np.log10(np.where((_rg[:, j] > 0) & (mg[:, j] > 0) & ex,
                                                       0.5 * mg[:, j] / (np.pi * _rg[:, j] ** 2), np.nan)),
                         "lsig_h2": np.log10(np.where((_rg[:, j] > 0) & (mh[:, j] > 0) & ex,
                                                      0.5 * HE * mh[:, j] / (np.pi * _rg[:, j] ** 2), np.nan))}
                for c in P3_TRK:
                    T[c]["sft"].append(to_grid(t - t_sft, v[c]) if np.isfinite(t_sft) else np.full(len(TG), np.nan))
                    T[c]["x1"].append(to_grid(t - t_x1, v[c]) if np.isfinite(t_x1) else np.full(len(TG), np.nan))
                rec = dict(box=box, snap=a, gal_id=int(gid), z=float(r["z"]), pop=r["pop"], lfd=float(r["lfd"]),
                           lfgas=float(r["lfgas"]), lfh2=float(r["lfh2"]), lssfr=float(r["lssfr"]), age=float(r["age"]),
                           log_mstar=float(r["log_mstar"]), log_mbh=float(r["log_mbh"]), kappa=float(r[KAPPA_COL]),
                           ngas=float(r[NGAS_COL]), kz=float(r["kz"]), rot=bool(r["rot"]), kcls=str(r["kcls"]),
                           central=float(r["central"]) if "central" in r else np.nan,
                           t_anchor=t_anc, t_sft=t_sft, t_qt=float(r.get("t_qt", np.nan)), t_span=t_anc - float(t[ex][0]),
                           t_x1=t_x1, t_gate=first(gate[:, j] & ex), t_big=first(big[:, j] & ex), t_jet=first(jet[:, j] & ex),
                           t_quiet=t_anc - float(t[xj][-1]) if xj.any() else np.nan,
                           e_x=float(np.sum(dtw[xj])), n_x=int(xj.sum()), f_x=float(np.sum(dtw[xj]) / np.sum(dtw[ex])),
                           zgas_anchor=float(zg[ka, j]) if np.isfinite(zg[ka, j]) else np.nan,
                           lz_anchor=float(np.log10(zg[ka, j])) if np.isfinite(zg[ka, j]) and zg[ka, j] > 0 else np.nan)
                post = ex & (t >= t_sft) if np.isfinite(t_sft) else np.zeros(len(t), bool)
                rec["f_x_post"] = float(np.sum(dtw[xj & post]) / np.sum(dtw[post])) if post.any() else np.nan
                rec["t_post"] = float(t_anc - t_sft) if np.isfinite(t_sft) else np.nan
                for c in ("lfd", "ldtm"):                              # the post-truncation dust budget, on the native sampling
                    pre = ex & np.isfinite(t_sft) & (t - t_sft >= P3_PRE[0]) & (t - t_sft <= P3_PRE[1])
                    y = v[c]
                    b0 = float(np.nanmedian(y[pre])) if pre.any() and np.isfinite(y[pre]).any() else np.nan
                    yp = y[post] if post.any() else np.array([])
                    yp = yp[np.isfinite(yp)]
                    rec[f"{c}_pre"] = b0
                    rec[f"{c}_min"] = float(np.min(yp)) if len(yp) else np.nan
                    rec[f"{c}_end"] = float(yp[-1]) if len(yp) else np.nan
                    rec[f"{c}_net"] = rec[f"{c}_end"] - b0
                    rec[f"{c}_reb"] = rec[f"{c}_end"] - rec[f"{c}_min"] if len(yp) else np.nan
                rows.append(rec)
    F = pd.DataFrame(rows)
    T = {c: {k: np.asarray(v, float).reshape(len(F), len(TG)) for k, v in d.items()} for c, d in T.items()}
    return F, T


def branch_state(boxes=None):
    """Part 3's pass over every box (the channel-off box added for Part 4) -> ``H[box] = dict(F, T)``; ``F`` one row per
    branch of the sample, ``T[q]["sft" | "x1"]`` the tracks on the two clocks. Also writes kappa_branch_galaxies.csv."""
    bx = list(BOXES_OK if boxes is None else boxes)
    if os.path.exists(HIST_FILE.format(box=NOX_BOX)) and NOX_BOX not in bx:
        bx.append(NOX_BOX)                      # the counterfactual box: carried through the same pass
    H = {}
    for b in bx:
        t0 = time.time()
        F, T = _pass3(b)
        if not len(F):
            print(f"  [{b}] no chain of Part 0's sample is in anchor_histories — skipped")
            continue
        H[b] = dict(F=F, T=T)
        nx = int(np.isfinite(F["t_x1"]).sum())
        nk = int(np.isfinite(T["kappa_gas"]["sft"]).any(axis=1).sum()) if "kappa_gas" in T else 0
        print(f"  [{b}] {len(F)} chains ({time.time() - t0:.0f} s): {int(F['rot'].sum())} rotating / {int((~F['rot']).sum())} not, "
              f"{int(np.isfinite(F['t_sft']).sum())} with an SFT, {nx} with a first X-ray firing"
              + (f", {len(F) - nx} never fire the channel" if len(F) - nx else "")
              + f";  {nk} of them ({100 * nk / max(len(F), 1):.0f} %) carry the kinematic branch")
    FR3 = pd.concat([H[b]["F"] for b in H], ignore_index=True) if H else pd.DataFrame()
    if len(FR3):
        FR3.to_csv(os.path.join(OUT, "kappa_branch_galaxies.csv"), index=False)
        print(f"  the per-galaxy branch record -> {os.path.join(OUT, 'kappa_branch_galaxies.csv')}")
    return H


# the cells use underscore names too (_kinread3): a star import skips them unless they are listed
__all__ = [n for n in dir() if not n.startswith("__")]


def _catcfg3(box):
    """(catalogue directory, file format) of ``box`` from config/simulations.json (simbanator.io.simba.Simulation): the
    source's Part 3 helper of the same name, which also walked candidate directories, went with the catalogue walk;
    origin Part 5 (kappa Part 13) uses it for the halo potential. Fix a wrong path in config/simulations.json."""
    from simbanator.io.simba import Simulation
    s = Simulation(box)
    return s.catalog_dir, s.file_format
