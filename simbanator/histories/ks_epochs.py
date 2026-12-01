"""The critical epochs of the m25 RT sample on the shared histories (ks_tracks_quenched_m25 Part 1, step 7).

One row per (anchor, galaxy, stage): the snapshot and the catalogue index (``gx``) of the main progenitor at that
epoch (the reduced particle file the measurements read), the epoch times and the catalogue values there. The stages
are :data:`events.STAGES_KS`; the recipe is :func:`events.build_stage_records` (the same finder, last event), now on
the star-ID chains of ``anchor_histories`` (G4) instead of the per-anchor caesar-progen histories + progenitor index:

    rows, check = stage_epochs(hist_file, selection_table, events=critical_points_frame)

Changes against Part 1 (2026-12-01):
- the chains are ``anchor_histories``' (``cat_idx`` = gx), not ``history_anchor_<tag>`` + ``progenitors_anchor_<tag>``;
- ``agn_ign`` / ``jet_on`` are G3's ``t_ign`` (first radiative state) / ``t_jet`` (SIMBA's jet criterion first met)
  from ``critical_points``, as in view V10, not Part 2d's ignition at half the pre-QT peak BHAR / first ungated
  w_jet >= 0.5 (``agn_classifier_windows`` is a rejected-classifier product); as before they hang on the SFT
  (undefined without one) and get the nearest history row (none beyond the anchor);
- ``check``: SFT / QT of the recipe against ``critical_points`` (same finder and defaults: must agree) and against
  the selection table.
"""
import numpy as np

from .events import STAGES_KS, STAGES_BH, FH2_MIN_END, build_stage_records, find_quenching_times, nearest_row

__all__ = ["HIST_KEYS", "stage_epochs", "postsft_rows"]

HIST_KEYS = {"mstar_cat": "mstar", "sfr_cat": "sfr", "mh2_cat": "mh2", "mgas_cat": "mgas", "mdust_cat": "mdust",
             "r50star_cat": "r_star", "r50gas_cat": "r_gas", "ngas_cat": "ngas", "nstar_cat": "nstar"}
"""Epoch column -> anchor_histories column (Part 1's ``_HIST_KEYS`` on the caesar datasets; radii physical kpc)."""

_P_KEYS = {"masses.stellar": "mstar", "sfr": "sfr", "masses.gas": "mgas", "masses.H2": "mh2"}


def _s(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def stage_epochs(hist_file, sel, events=None, include_sf=True, fh2_min=FH2_MIN_END, stages=STAGES_KS,
                 age_of_z_gyr=None, agn_class_col="agn_class", anchor_z=None):
    """-> (rows, check). ``sel``: the selection table (``selection.rt_sample``: snap, z_snap, z_target, gal_id, pop,
    log_mstar, t_qt, agn_class, xstr_quench and, for SF rows, ssfr / mh2 / mdust / ngas / nstar); ``events``: the
    ``critical_points`` frame of the box (gives the BH stages and the SFT / QT check; None = no BH stages).
    The rows' ``anchor_z`` is the target redshift of the anchor as in Part 1 (``anchor_z`` = {snap: z_target}, else
    the table's ``z_target``); ``z`` the snapshot's."""
    import h5py
    if age_of_z_gyr is None:
        from astropy.cosmology import Planck15
        age_of_z_gyr = lambda z: Planck15.age(z).value              # noqa: E731
    snaps_sel = np.asarray(sel["snap"], int)
    pop = np.array([_s(p) for p in sel["pop"]])
    ev = {}
    if events is not None:
        for r in events.to_dict("records"):
            ev[(int(r["snap"]), int(r["gal_id"]))] = r
    rows, chk = [], dict(n_q=0, cp_pairs=0, cp_dmax_gyr=0.0, cp_nfin=0, sel_dmax_gyr=0.0, sel_nfin=0, n_bh=0,
                         missing=[])
    with h5py.File(hist_file, "r") as f:
        for a in sorted(set(snaps_sel.tolist())):
            inA = snaps_sel == a
            q, sf = sel[inA & (pop == "Q")], sel[inA & (pop == "SF")]
            ztgt = (float(anchor_z[a]) if anchor_z and a in anchor_z
                    else float(sel["z_target"][inA][0]) if "z_target" in sel.colnames else np.nan)
            zsnap = (float(sel["z_snap"][inA][0]) if "z_snap" in sel.colnames
                     else float(f[f"snap{a:03d}"]["z"][0]) if f"snap{a:03d}" in f else np.nan)
            if len(q):
                g = f[f"snap{a:03d}"]
                t = g["t_yr"][:]
                if t[0] < t[-1]:
                    raise ValueError(f"snap{a:03d}: anchor_histories rows must run from the anchor backwards")
                z = g["z"][:]
                hs = g["snaps"][:].astype(int)
                ids = g["gal_ids"][:].astype(int)
                c2 = {int(x): j for j, x in enumerate(ids)}
                miss = [int(x) for x in q["gal_id"] if int(x) not in c2]
                if miss:
                    chk["missing"] += [(a, m) for m in miss]
                    raise KeyError(f"snap{a:03d}: {len(miss)} selected galaxies absent from {hist_file}: {miss[:10]}")
                cols = np.array([c2[int(x)] for x in q["gal_id"]], int)
                P = {pk: g[hk][:] for pk, hk in _P_KEYS.items() if hk in g}
                cidx = g["cat_idx"][:]
                hv = {k: (g[hk][:] if hk in g else None) for k, hk in HIST_KEYS.items()}
                recs = build_stage_records(P, t, z, ids, cols, find_quenching_times, age_of_z_gyr=age_of_z_gyr,
                                           stages=[s for s in stages if s not in STAGES_BH], fh2_min=fh2_min)
                for rec in recs:                                          # the BH stages from G3, on the SFT
                    e = ev.get((a, int(rec["gid"])), {})
                    for st, col in zip(STAGES_BH, ("t_ign", "t_jet")):
                        te = float(e.get(col, np.nan)) * 1e9
                        tt = te if (np.isfinite(rec["t_sft"]) and np.isfinite(te)) else np.nan
                        rec["t_%s" % st] = tt
                        rec["row_%s" % st] = nearest_row(t, tt, t_anchor=float(t[0]))
                    chk["n_bh"] += any(rec["row_%s" % st] >= 0 for st in STAGES_BH)
                    if e:
                        for k in ("t_sft", "t_qt"):
                            x, y = rec[k] / 1e9, float(e[k])
                            if np.isfinite(x) and np.isfinite(y):
                                chk["cp_pairs"] += 1
                                chk["cp_dmax_gyr"] = max(chk["cp_dmax_gyr"], abs(x - y))
                            elif np.isfinite(x) != np.isfinite(y):
                                chk["cp_nfin"] += 1
                for rec, qrow in zip(recs, q):
                    chk["n_q"] += 1
                    x, y = rec["t_qt"] / 1e9, float(qrow["t_qt"]) if "t_qt" in qrow.colnames else np.nan
                    if np.isfinite(x) and np.isfinite(y):
                        chk["sel_dmax_gyr"] = max(chk["sel_dmax_gyr"], abs(x - y))
                    elif np.isfinite(x) != np.isfinite(y):
                        chk["sel_nfin"] += 1
                    j = rec["col"]
                    for st in stages:
                        row = int(rec["row_%s" % st])
                        tdef = rec["t_%s" % st]
                        if row < 0 and not np.isfinite(tdef):
                            continue
                        gx = cidx[row, j] if row >= 0 else np.nan
                        gx = int(gx) if np.isfinite(gx) and gx >= 0 else -1
                        tst = float(t[row]) / 1e9 if row >= 0 else np.nan
                        d = dict(anchor_z=ztgt, anchor_snap=int(a), gal_id=int(rec["gid"]), pop="Q", stage=st,
                                 row=row, snap=int(hs[row]) if row >= 0 else -1, gx=gx,
                                 z=float(z[row]) if row >= 0 else np.nan, t_stage_gyr=tst,
                                 t_def_gyr=tdef / 1e9 if np.isfinite(tdef) else np.nan,
                                 dt_from_qt_gyr=(tst - rec["t_qt"] / 1e9) if (np.isfinite(tst) and np.isfinite(rec["t_qt"])) else np.nan,
                                 t_sft_gyr=rec["t_sft"] / 1e9, t_qt_gyr=rec["t_qt"] / 1e9, tau_q_gyr=rec["tau_q"] / 1e9,
                                 z_qt=rec["z_qt"], n_events=int(rec["n_events"]), end_is_anchor=bool(rec["end_is_anchor"]),
                                 fh2_anchor=float(rec["fh2_anchor"]), agn_class=_s(qrow[agn_class_col]),
                                 xstr_quench=float(qrow["xstr_quench"]), log_mstar_anchor=float(qrow["log_mstar"]))
                        for k, v in hv.items():
                            d[k] = float(v[row, j]) if (row >= 0 and v is not None) else np.nan
                        rows.append(d)
            if include_sf and len(sf):
                ta = float(age_of_z_gyr(zsnap)) if np.isfinite(zsnap) else np.nan
                for r in sf:
                    ms = 10.0 ** float(r["log_mstar"])
                    rows.append(dict(anchor_z=ztgt, anchor_snap=int(a), gal_id=int(r["gal_id"]), pop="SF", stage="anchor",
                                     row=0, snap=int(a), gx=int(r["gal_id"]), z=zsnap, t_stage_gyr=ta, t_def_gyr=ta,
                                     dt_from_qt_gyr=np.nan, t_sft_gyr=np.nan, t_qt_gyr=np.nan, tau_q_gyr=np.nan,
                                     z_qt=np.nan, n_events=0, end_is_anchor=True, fh2_anchor=np.nan, agn_class="SF",
                                     xstr_quench=np.nan, log_mstar_anchor=float(r["log_mstar"]), mstar_cat=ms,
                                     sfr_cat=float(r["ssfr"]) * ms, mh2_cat=float(r["mh2"]), mgas_cat=np.nan,
                                     mdust_cat=float(r["mdust"]), r50star_cat=np.nan, r50gas_cat=np.nan,
                                     ngas_cat=float(r["ngas"]), nstar_cat=float(r["nstar"])))
    return rows, chk


def postsft_rows(hist_file, sel, events, pre_gyr=0.5):
    """Every main-branch snapshot of each quenched galaxy from ``t_SFT - pre_gyr`` to its anchor (Part 2b) -> list of
    dicts anchor_snap, gal_id, snap, gx, z, t_gyr, t_sft_gyr, t_qt_gyr, dt_sft_gyr. SFT / QT are ``critical_points``'
    (Part 2b re-ran the finder: the same times on the same chain); snapshots without a catalogue entry are skipped."""
    import h5py
    snaps_sel = np.asarray(sel["snap"], int)
    pop = np.array([_s(p) for p in sel["pop"]])
    ev = {(int(r["snap"]), int(r["gal_id"])): r for r in events.to_dict("records")}
    out = []
    with h5py.File(hist_file, "r") as f:
        for a in sorted(set(snaps_sel[pop == "Q"].tolist())):
            g = f[f"snap{a:03d}"]
            t = g["t_yr"][:] / 1e9
            z = g["z"][:]
            hs = g["snaps"][:].astype(int)
            c2 = {int(x): j for j, x in enumerate(g["gal_ids"][:].astype(int))}
            cidx = g["cat_idx"][:]
            for gid in np.asarray(sel["gal_id"][(snaps_sel == a) & (pop == "Q")], int):
                e, j = ev.get((a, int(gid))), c2.get(int(gid))
                if e is None or j is None or not np.isfinite(e["t_sft"]):
                    continue
                tsft, tqt = float(e["t_sft"]), float(e["t_qt"])
                for row in np.flatnonzero((t >= tsft - pre_gyr) & (t <= t[0] + 1e-9)):
                    gx = cidx[row, j]
                    if not np.isfinite(gx) or int(gx) < 0:
                        continue
                    out.append(dict(anchor_snap=int(a), gal_id=int(gid), snap=int(hs[row]), gx=int(gx), z=float(z[row]),
                                    t_gyr=float(t[row]), t_sft_gyr=tsft, t_qt_gyr=tqt, dt_sft_gyr=float(t[row] - tsft)))
    return out
