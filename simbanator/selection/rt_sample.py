"""The m25 RT sample (powderday_flux_quenched_m25 Parts 2-3) rebuilt on the star-ID anchor histories.

The old Part 2 tracked each anchor on its own caesar-progen history (``history_anchor`` + ``bh_history_anchor``)
and found SFT / QT with its own quench finder. Here the same sample comes from the shared products:

- the quenched rows: :func:`quenched_sample` at the anchor row of ``anchor_histories`` (G4, star-ID chains);
- the events: ``critical_points`` (G3, D1: SFR = 0 snapshots dropped) - ``t_sft`` / ``t_qt`` are its LAST event;
- the AGN quantities: the BH series on the same chains (D2: an f_Edd = 0 BH is dormant);
- the star-forming controls: the catalogue cache (``ism_prediction_catalogue``), mass-matched as before.

The galaxies are the same as the old table (checked 2026-12-01: 266 / 266 quenched rows at all ten anchors), so
the RT products built on it stay valid; only the event and AGN columns move with the chains and D1 / D2.

The three AGN classifiers (``quench_window``, ``pre_jet``, ``pre_threshold``) are the coupling-class division that
was tested and REJECTED (2026-11-27). Their columns are kept because the analyses still draw one comparison panel
of them; they are not a default split of anything (D4).
"""
import numpy as np

from . import quenched_sample, sf_controls, M25_RULE
from ..agn import xray_coupling, pre_event_mean, onset_category

__all__ = ["CLASSIFIERS", "RT_COLUMNS", "window_mean", "coupling_classes", "rt_sample", "sf_pool"]

GYR = 1e9
CLASSIFIERS = {"quench_window": "qw", "pre_jet": "pj", "pre_threshold": "pt"}    # name -> column tag
RT_COLUMNS = ["snap", "z_snap", "z_target", "gal_id", "pop", "log_mstar", "ssfr", "ngas", "nstar", "t_sft", "t_qt",
              "tau_q", "tau_q_over_tH", "z_qt", "xstr_quench", "agn_class", "agn_class_qw", "agn_class_pj",
              "agn_class_pt", "w_pre", "agn_onset", "t_onset_sft", "mdust", "mh2", "dust_to_h2", "match_gal_id",
              "dlogm_match"]


def window_mean(t_yr, x, t0_yr, t1_yr):
    """Mean of ``x`` over ``[t0, t1]``; when no finite snapshot falls inside, the finite one nearest ``t0``
    (old Part 2 ``coupling_quench_window``). NaN without finite values or without the window."""
    if not (np.isfinite(t0_yr) and np.isfinite(t1_yr)):
        return np.nan
    t, x = np.asarray(t_yr, float), np.asarray(x, float)
    o = np.argsort(t); t, x = t[o], x[o]
    fin = np.isfinite(x)
    win = (t >= t0_yr) & (t <= t1_yr) & fin
    if not win.any() and fin.any():
        j = np.where(fin)[0]
        win = np.zeros_like(fin); win[j[np.argmin(np.abs(t[j] - t0_yr))]] = True
    return float(np.nanmean(x[win])) if win.any() else np.nan


def coupling_classes(xstr, w_pre, has_event, thresholds=(0.10, 0.50), eps=1e-6):
    """The three (rejected) coupling classifiers of ONE anchor -> {tag: label array}.

    ``qw``: strong = fully coupled through [SFT, QT] (xstr >= 1 - eps), weak = bottom tercile of the rest;
    ``pj``: terciles of ``w_pre`` (strong = top third; ties at a degenerate edge go to strong);
    ``pt``: weak < thresholds[0] <= intermediate < thresholds[1] <= strong.
    No finite value -> ``no_AGN``; no quench event -> ``no_event`` (old Part 2 ``agn_class_labels``).
    """
    xstr, w_pre, has_event = (np.asarray(v) for v in (xstr, w_pre, has_event))
    n = len(xstr)
    out = {}
    for tag in ("qw", "pj", "pt"):
        v = xstr if tag == "qw" else w_pre
        bx = np.isfinite(v)
        strong = np.zeros(n, bool); weak = np.zeros(n, bool)
        if tag == "qw":
            strong = bx & (v >= 1.0 - eps)
            rest = bx & ~strong
            if rest.sum() >= 3:
                weak = rest & (v <= float(np.nanquantile(v[rest], 1.0 / 3.0)))
        elif tag == "pj":
            if bx.sum() >= 3:
                lo, hi = (float(q) for q in np.nanquantile(v[bx], [1.0 / 3.0, 2.0 / 3.0]))
                strong = bx & (v >= hi); weak = bx & (v <= lo) & ~strong
        else:
            strong = bx & (v >= thresholds[1]); weak = bx & (v < thresholds[0])
        lab = np.array(["unclassified"] * n, dtype=object)
        lab[~bx] = "no_AGN"
        lab[bx & ~strong & ~weak] = "intermediate"
        lab[weak] = "weak"
        lab[strong] = "strong"
        lab[~has_event.astype(bool)] = "no_event"
        out[tag] = lab
    return out


def sf_pool(cat, box, snap, t_hubble_yr, rule=None):
    """The star-forming candidates at one anchor from the catalogue cache -> ``(log M*, eligible, columns)``,
    arrays indexed by the caesar galaxy index (old Part 2 ``sf_control_for_anchor``: log M* > floor,
    sSFR >= passive_factor / t_H, ngas >= ngas_min, nstar >= nstar_min, M_dust >= dust_to_h2_min x M_H2)."""
    rule = dict(M25_RULE if rule is None else rule)
    b = np.asarray(cat["box"]).astype(str)
    rows = cat[(b == box) & (np.asarray(cat["snap"]) == int(snap))]
    gid = np.asarray(rows["gal_id"], int)
    n = int(gid.max()) + 1 if len(gid) else 0
    col = {}
    for k in ("mstar", "sfr", "ngas", "nstar", "mdust", "mh2"):
        a = np.full(n, np.nan); a[gid] = np.asarray(rows[k], float); col[k] = a
    with np.errstate(all="ignore"):
        lm = np.log10(np.where(col["mstar"] > 0, col["mstar"], np.nan))
        ss = np.where(col["mstar"] > 0, col["sfr"] / col["mstar"], np.nan)
        ok = ((lm > rule["mass_floor"]) & (ss >= rule["passive_factor"] / t_hubble_yr)
              & (col["ngas"] >= rule["ngas_min"]) & (col["nstar"] >= rule["nstar_min"])
              & (col["mdust"] >= rule["dust_to_h2_min"] * col["mh2"]))
    col["ssfr"] = ss
    return lm, ok, col


def rt_sample(hist_file, events, anchors, cat=None, box="cis25", rule=None, sf_ratio=1, xcoup=None,
              pre_window_gyr=1.0, onset_thr=0.5, thresholds=(0.10, 0.50), classifier="pre_threshold",
              age_of_z_gyr=None):
    """The RT selection table (old Parts 2-3) -> ``(rows, stats)``, two lists of dicts.

    ``hist_file``: the ``anchor_histories`` file of ``box``; ``events``: the ``critical_points`` table (DataFrame);
    ``anchors``: ``{z_target: snap}``; ``cat``: the catalogue cache for the SF controls (None: no controls);
    ``rule``: :func:`quenched_sample` keywords (default the m25 rule); ``xcoup``: :func:`agn.xray_coupling` keywords
    (gate, jet_logmbh, jet_fedd); ``classifier`` fills ``agn_class`` (the other two stay in ``agn_class_<tag>``).
    Times in yr like the old table; ``tau_q_over_tH`` = tau_q / ``age_of_z_gyr``(z_qt) (the old Part 2 passed
    Planck15's age; None -> the cosmic time of QT on the history grid, ~1e-4 off Planck15).
    """
    import h5py
    rule = dict(M25_RULE if rule is None else rule)
    xcoup = dict(xcoup or {})
    if classifier not in CLASSIFIERS:
        raise ValueError(f"classifier={classifier!r}: use one of {list(CLASSIFIERS)}")
    ev = events[np.asarray(events["box"]).astype(str) == box] if "box" in events else events
    ev = {(int(s), int(g)): r for s, g, r in zip(ev["snap"], ev["gal_id"], ev.to_dict("records"))}
    rows, stats = [], []
    with h5py.File(hist_file, "r") as f:
        for zt, snap in anchors.items():
            key = f"snap{int(snap):03d}"
            if key not in f:
                print(f"[{key}] not in {hist_file} -> skipped")
                continue
            g = f[key]
            snaps = np.asarray(g["snaps"][:], int)
            r0 = int(np.where(snaps == int(snap))[0][0])
            H = {k: np.asarray(g[k][:], float) for k in ("mstar", "sfr", "mgas", "mdust", "mh2", "ngas", "nstar",
                                                       "mbh", "fedd", "t_yr", "z")}
            gids = np.asarray(g["gal_ids"][:], int)
            t = H["t_yr"]                                  # cosmic time per row [yr]
            zsnap = float(H["z"][r0])
            m, cuts = quenched_sample(H["mstar"][r0], H["sfr"][r0], t[r0], ngas=H["ngas"][r0], nstar=H["nstar"][r0],
                                      mdust=H["mdust"][r0], mh2=H["mh2"][r0], **rule)
            cols = np.where(m)[0]
            x, _, w = xray_coupling(H["mbh"], H["fedd"], H["mgas"], H["mstar"], missing_bh="nan", **xcoup)
            o = np.argsort(t)
            n = len(cols)
            rec = dict(t_sft=np.full(n, np.nan), t_qt=np.full(n, np.nan), xstr=np.full(n, np.nan),
                       w_pre=np.full(n, np.nan), t_onset=np.full(n, np.nan))
            onset = np.array(["no_event"] * n, dtype=object)
            for i, c in enumerate(cols):
                e = ev.get((int(snap), int(gids[c])))
                ts = float(e["t_sft"]) * GYR if e is not None else np.nan
                tq = float(e["t_qt"]) * GYR if e is not None else np.nan
                rec["t_sft"][i], rec["t_qt"][i] = ts, tq
                if not (np.isfinite(ts) and np.isfinite(tq)):
                    continue
                rec["xstr"][i] = window_mean(t, x[:, c], ts, tq)
                rec["w_pre"][i] = pre_event_mean(t, w[:, c], ts, pre_window_gyr * GYR)[0]
                xc = x[o, c]
                j = np.where(np.isfinite(xc) & (xc >= onset_thr))[0]
                rec["t_onset"][i] = t[o][j[0]] if len(j) else np.nan
                onset[i] = onset_category(rec["t_onset"][i], ts, tq, has_data=bool(np.isfinite(xc).any()))
            has_ev = np.isfinite(rec["t_sft"]) & np.isfinite(rec["t_qt"])
            labs = coupling_classes(rec["xstr"], rec["w_pre"], has_ev, thresholds)
            if not np.isfinite(x).any():                    # no BH series at all: the old 'unclassified'
                labs = {k: np.where(has_ev, "unclassified", "no_event").astype(object) for k in labs}
            tz = np.argsort(t)
            q_lm = []
            for i, c in enumerate(cols):
                ms, sf = H["mstar"][r0, c], H["sfr"][r0, c]
                zq = float(np.interp(rec["t_qt"][i], t[tz], H["z"][tz])) if np.isfinite(rec["t_qt"][i]) else np.nan
                t_h = float(age_of_z_gyr(zq)) * GYR if (age_of_z_gyr is not None and np.isfinite(zq)) else rec["t_qt"][i]
                md, mh2 = H["mdust"][r0, c], H["mh2"][r0, c]
                ts, tq = rec["t_sft"][i], rec["t_qt"][i]
                tau = tq - ts
                lm = float(np.log10(ms)) if ms > 0 else np.nan
                q_lm.append(lm)
                rows.append(dict(
                    snap=int(snap), z_snap=zsnap, z_target=float(zt), gal_id=int(gids[c]), pop="Q",
                    log_mstar=lm, ssfr=float(sf / ms) if ms > 0 else np.nan,
                    ngas=int(H["ngas"][r0, c]), nstar=int(H["nstar"][r0, c]),
                    t_sft=ts, t_qt=tq, tau_q=tau, tau_q_over_tH=tau / t_h if np.isfinite(tau) else np.nan, z_qt=zq,
                    xstr_quench=float(rec["xstr"][i]), agn_class=str(labs[CLASSIFIERS[classifier]][i]),
                    agn_class_qw=str(labs["qw"][i]), agn_class_pj=str(labs["pj"][i]), agn_class_pt=str(labs["pt"][i]),
                    w_pre=float(rec["w_pre"][i]), agn_onset=str(onset[i]),
                    t_onset_sft=float((rec["t_onset"][i] - ts) / GYR),
                    mdust=float(md), mh2=float(mh2),
                    dust_to_h2=float(md / mh2) if (np.isfinite(md) and np.isfinite(mh2) and mh2 > 0) else np.nan,
                    match_gal_id=-1, dlogm_match=np.nan))
            sf = []
            n_pool = 0
            if cat is not None:
                lm_all, ok, C = sf_pool(cat, box, snap, t[r0], rule)
                n_pool = int(ok.sum())
                for ci, qg, dl in sf_controls(lm_all, ok, gids[cols], np.asarray(q_lm), ratio=sf_ratio):
                    sf.append(ci)
                    rows.append(dict(
                        snap=int(snap), z_snap=zsnap, z_target=float(zt), gal_id=int(ci), pop="SF",
                        log_mstar=float(lm_all[ci]), ssfr=float(C["ssfr"][ci]),
                        ngas=int(C["ngas"][ci]), nstar=int(C["nstar"][ci]),
                        t_sft=np.nan, t_qt=np.nan, tau_q=np.nan, tau_q_over_tH=np.nan, z_qt=np.nan,
                        xstr_quench=np.nan, agn_class="star_forming", agn_class_qw="star_forming",
                        agn_class_pj="star_forming", agn_class_pt="star_forming", w_pre=np.nan,
                        agn_onset="star_forming", t_onset_sft=np.nan,
                        mdust=float(C["mdust"][ci]), mh2=float(C["mh2"][ci]),
                        dust_to_h2=float(C["mdust"][ci] / C["mh2"][ci]) if C["mh2"][ci] > 0 else np.nan,
                        match_gal_id=int(qg), dlogm_match=float(dl)))
            lab = labs[CLASSIFIERS[classifier]]
            ng0 = H["ngas"][r0]
            stats.append(dict(
                z_target=float(zt), snap=int(snap), z_snap=round(zsnap, 4),
                pool=int(np.isfinite(H["mstar"][r0]).sum()), with_any_gas=int((ng0 > 0).sum()),
                gas_gt20=int(cuts["ngas"].sum()), massive=int(cuts["massive"].sum()),
                passive=int(cuts["passive"].sum()), star_ge20=int(cuts["nstar"].sum()),
                dust_h2_ok=int(cuts["dust/H2"].sum()), selected=n, with_event=int(has_ev.sum()),
                strong=int((lab == "strong").sum()), weak=int((lab == "weak").sum()),
                intermediate=int((lab == "intermediate").sum()), no_AGN=int((lab == "no_AGN").sum()),
                no_event=int((lab == "no_event").sum()), unclassified=int((lab == "unclassified").sum()),
                sf_pool=n_pool, sf_matched=len(sf), classifier=classifier))
    return rows, stats
