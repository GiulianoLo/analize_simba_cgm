"""The post-quenching dust ledger: where the dust of a quenched galaxy comes from after the QT (Q1 environment Part 5,
Q3 dust_origin). A catalogue-level budget along every main branch, step by step from the QT (nearest snapshot within
``tol``) to the anchor. M_dust = 10^(lfd + lms) (the ``floor`` -> 0), M_gas = 10^(lfgas + lms). At each step k:

- reservoir: R_k = min(M_dust) over QT..k, the most pre-QT dust that can still be there (dust that left and came back
  is counted as new: an UPPER bound on the reservoir);
- a positive step dM_dust > 0 is new dust, given in this order (each channel at its maximum):
  merger = min(dM_dust, the dust of the satellites merged at k, read at k-1; star-ID links),
  cgm    = min(the rest, dM_gas,acc x DGR_CGM(k-1)), dM_gas,acc = the net gas gain minus the satellites' gas,
           DGR_CGM = (halo dust - the members' dust) / (halo gas - the members' gas) of the parent halo
           (environment_histories; for a satellite the halo's central is not subtracted: an upper bound),
  stars  = min(the rest, ``dust_yield`` x the stellar mass formed in the step),
  growth = what is left (grain growth on the metals in the ISM: a LOWER bound);
- the dust above R_k is split in the proportions of the cumulative gains, so at every step
  M_dust = reservoir + merger + cgm + stars + growth, exactly.

Net changes between snapshots only: inflow and loss within a step cancel (no particle IDs).

- :func:`env_raw`         the parent-halo dust / gas columns on every branch's snapshots
- :func:`satellite_mass`  the dust / gas / stars of every merging satellite at snap - 1
- :func:`formed_mass`     the stellar mass formed in each step
- :func:`budget`          the ledger of one branch
- :func:`branch_mergers_table` the mergers of every branch of a run around its QT (star-ID links) + satellite masses
- :func:`ledger_rows`     the whole pass over a run -> per-galaxy rows at the anchor, rows at t_QT + dt, the curves
"""
import numpy as np
import pandas as pd

__all__ = ["CHANNELS", "CHANNEL_LABELS", "ENV_COLUMNS", "env_raw", "satellite_mass", "formed_mass", "budget",
           "branch_mergers_table", "ledger_rows"]

CHANNELS = ["reservoir", "merger", "cgm", "stars", "growth"]
CHANNEL_LABELS = {"reservoir": "pre-QT reservoir", "merger": "mergers", "cgm": "CGM accretion",
                  "stars": "stellar production", "growth": "grain growth"}
ENV_COLUMNS = ("halo_mdust", "msat_dust", "halo_mgas", "mgal_gas_halo", "is_central")


def env_raw(env_file, F, R):
    """The parent-halo dust / gas columns (:data:`ENV_COLUMNS`) on each branch's snapshots -> {ridx: {column: array}}.
    ``env_file`` = the run's environment_histories HDF5 (None -> {})."""
    import h5py
    out = {}
    if env_file is None:
        return out
    with h5py.File(env_file, "r") as f:
        cache = {}
        for r in F[["snap", "gal_id", "ridx"]].itertuples(index=False):
            gk = f"snap{int(r.snap):03d}"
            if gk not in f:
                continue
            if gk not in cache:
                g = f[gk]
                cache[gk] = (g["snaps"][:].astype(int), {int(v): j for j, v in enumerate(g["gal_ids"][:])},
                             {c: g[c][:] for c in ENV_COLUMNS if c in g})
            snaps, col, E = cache[gk]
            j = col.get(int(r.gal_id))
            if j is None:
                continue
            pos = {s: k for k, s in enumerate(snaps)}
            rows = np.array([pos.get(int(s), -1) for s in R[int(r.ridx)]["snap"]])
            out[int(r.ridx)] = {c: (np.where(rows >= 0, E[c][np.clip(rows, 0, None), j], np.nan) if c in E
                                    else np.full(len(rows), np.nan)) for c in ENV_COLUMNS}
    return out


def satellite_mass(box, MR):
    """Dust, gas and stars of every merging satellite at snap - 1 (one catalogue read per snapshot) -> MR + md, mg, ms."""
    from simbanator.io.catalogs import catalog_path, read_galaxy_columns
    MR = MR.copy(); MR["md"] = np.nan; MR["mg"] = np.nan; MR["ms"] = np.nan
    for s, g in MR.groupby("snap"):
        c = read_galaxy_columns(catalog_path(box, int(s) - 1), {"md": "masses.dust", "mg": "masses.gas",
                                                                  "ms": "masses.stellar"},
                                index=g["sat_prev"].to_numpy(int))
        MR.loc[g.index, "md"], MR.loc[g.index, "mg"], MR.loc[g.index, "ms"] = c["md"], c["mg"], c["ms"]
    return MR


def formed_mass(t, sfr, ms, s_mrg):
    """Stellar mass formed in each step k-1 -> k: max(trapezoid of the SFR, dM* - the merging satellites' stars, 0).
    t in Gyr, sfr in Msun/yr."""
    out = np.zeros(len(t))
    out[1:] = np.maximum.reduce([0.5 * (sfr[1:] + sfr[:-1]) * np.diff(t) * 1e9, ms[1:] - ms[:-1] - s_mrg[1:],
                                 np.zeros(len(t) - 1)])
    return out


def budget(t, md, mg, dgr, d_mrg, g_mrg, mform, dust_yield, trig=None):
    """The ledger of one branch from its first entry (the QT) -> {channel: array}, every array on t. trig (bool on t):
    the steps whose stars are merger-triggered; their part of the stellar channel is also given as stars_mm (a subset
    of stars, not a channel of its own)."""
    n = len(t)
    trig = np.zeros(n, bool) if trig is None else trig
    out = {c: np.zeros(n) for c in CHANNELS + ["stars_mm"]}
    gain = dict(merger=0.0, cgm=0.0, stars=0.0, growth=0.0)
    g_mm = 0.0
    R = md[0]
    out["reservoir"][0] = R
    for k in range(1, n):
        dD = md[k] - md[k - 1]
        R = min(R, md[k])
        if dD > 0:
            m = min(dD, d_mrg[k])
            dg = max(mg[k] - mg[k - 1] - g_mrg[k], 0.0)
            c = min(dD - m, dg * (dgr[k - 1] if np.isfinite(dgr[k - 1]) else 0.0))
            st = min(dD - m - c, dust_yield * mform[k])
            gain["merger"] += m; gain["cgm"] += c; gain["stars"] += st; gain["growth"] += dD - m - c - st
            g_mm += st if trig[k] else 0.0
        new, tot = md[k] - R, sum(gain.values())
        out["reservoir"][k] = R
        for c in gain:
            out[c][k] = new * gain[c] / tot if tot > 0 else 0.0
        out["stars_mm"][k] = new * g_mm / tot if tot > 0 else 0.0
    return out


def branch_mergers_table(box, F, R, *, kinds, mu_minor, mu_major, lo, pre_sft, tol, clock="qt"):
    """The mergers of ``kinds`` on every branch with a ``clock`` event (t_<clock> in F), from
    min(t_<clock> + lo, t_SFT - pre_sft) on (star-ID links),
    with the satellites' dust / gas / stars at snap - 1 -> one DataFrame (ridx, gal_id, anc, snap, sat_prev, kind, mu,
    md, mg, ms, + the branch_mergers columns)."""
    from simbanator.histories.mergers import branch_mergers, _LinkCache
    ok_q = np.isfinite(F[f"t_{clock}"].to_numpy(float))
    MR = []
    lcache = _LinkCache(box)                     # every links file read once for the whole run
    for r in F[ok_q].itertuples():
        s = R[r.ridx]
        t = np.asarray(s["t"], float)
        te = getattr(r, f"t_{clock}")
        t0 = min(te + lo, r.t_sft - pre_sft) if np.isfinite(r.t_sft) else te + lo
        w = t >= t0 - tol
        M = branch_mergers(box, np.asarray(s["snap"], int)[w], np.asarray(s["cat_idx"], float)[w],
                           mu_minor=mu_minor, mu_major=mu_major, cache=lcache)
        M = M[M["kind"].isin(kinds)]
        if len(M):
            MR.append(M.assign(ridx=r.ridx, gal_id=r.gal_id, anc=r.snap))
    if not MR:
        return pd.DataFrame(columns=["snap", "sat_prev", "kind", "mu", "ridx", "gal_id", "anc", "md", "mg", "ms"])
    return satellite_mass(box, pd.concat(MR, ignore_index=True))


def ledger_rows(F, R, *, labels, ER, MR, dts, tgrid, dust_yield, floor, tol, trig_kinds=("major",), trig_dt=1.0,
                extra=None, clock="qt"):
    """The ledger of every branch of one run with a ``clock`` event (t_<clock> in F: "qt" by default, "sft" starts
    the ledger at the star-formation truncation, so the reservoir is the dust there and dt counts from the SFT).

    labels : array on F's rows, the group of each galaxy (None / NaN = skipped, counted as 'no_label')
    ER     : :func:`env_raw` output ({} = no CGM channel)
    MR     : :func:`branch_mergers_table` output (None = the run has no star-ID links: no merger channel)
    dts    : the times after the QT at which the ledger is read (linear between the snapshots, the channels still
             sum to M_dust; a galaxy enters only if its branch reaches t_QT + dt)
    tgrid  : the QT clock of the curves
    extra  : {column: array on F's rows} copied into every row (e.g. the environment class)

    -> (per-galaxy rows at the anchor, rows at t_QT + dt, curves {label: [(md_qt, D on tgrid, {channel: on tgrid})]},
        skip counts). Every M_dust channel is in m_<channel>, its share at the anchor in f_<channel>; lfd_dt = log f_dust
    at t_QT + dt."""
    extra = extra or {}
    has_mrg = MR is not None
    MR = MR if has_mrg else pd.DataFrame(columns=["snap", "ridx", "kind", "md", "mg", "ms"])
    chans = CHANNELS + ["stars_mm"]
    tev = F[f"t_{clock}"].to_numpy(float)
    ok_q = np.isfinite(tev)
    rows_g, rows_t, curves = [], [], {}
    nskip = dict(no_qt=int((~ok_q).sum()), no_label=0, no_dust_qt=0, short=0, no_env=0)
    for i, r in enumerate(F.itertuples()):
        if not ok_q[i]:
            continue
        lab = labels[i]
        if lab is None or (isinstance(lab, float) and not np.isfinite(lab)):
            nskip["no_label"] += 1; continue
        s = R[r.ridx]
        t, lfd, lms, lfg = (np.asarray(s[k], float) for k in ("t", "lfd", "lms", "lfgas"))
        snaps = np.asarray(s["snap"], int)
        jq = int(np.argmin(np.abs(t - tev[i])))
        keep = (np.arange(len(t)) >= jq) & np.isfinite(lms) & np.isfinite(lfd)
        if abs(t[jq] - tev[i]) > tol or keep.sum() < 2:
            nskip["short"] += 1; continue
        md = np.where(lfd > floor + 1e-6, 10.0 ** (lfd + lms), 0.0)[keep]
        if md[0] <= 0:
            nskip["no_dust_qt"] += 1; continue
        mg = np.where(np.isfinite(lfg), 10.0 ** (lfg + lms), 0.0)[keep]
        E = ER.get(int(r.ridx))
        if E is None:
            nskip["no_env"] += 1
            dgr = np.full(keep.sum(), np.nan)
        else:
            own = np.where(E["is_central"] > 0.5, np.where(lfd > floor + 1e-6, 10.0 ** (lfd + lms), 0.0), 0.0)
            with np.errstate(all="ignore"):
                cd = np.clip(E["halo_mdust"] - E["msat_dust"] - own, 0, None)
                cg = np.clip(E["halo_mgas"] - E["mgal_gas_halo"], 0, None)
                dgr = np.where(cg > 0, cd / cg, np.nan)[keep]
        m_here = MR[MR["ridx"] == r.ridx] if len(MR) else MR
        sk = snaps[keep]
        d_mrg = np.array([np.nansum(m_here.loc[m_here["snap"] == x, "md"]) for x in sk])
        g_mrg = np.array([np.nansum(m_here.loc[m_here["snap"] == x, "mg"]) for x in sk])
        s_mrg = np.array([np.nansum(m_here.loc[m_here["snap"] == x, "ms"]) for x in sk])
        d_mrg[0] = g_mrg[0] = s_mrg[0] = 0.0
        msk = 10.0 ** lms[keep]
        sfr = 10.0 ** np.asarray(s["lssfr"], float)[keep] * msk
        tm = (m_here.loc[m_here["kind"].isin(trig_kinds), "snap"].map(dict(zip(snaps, t))).dropna().to_numpy(float)
              if len(m_here) else np.zeros(0))
        dtm = t[keep][:, None] - tm[None, :]
        trig = ((dtm >= 0) & (dtm <= trig_dt)).any(axis=1) if len(tm) else np.zeros(keep.sum(), bool)
        mform = formed_mass(t[keep], np.nan_to_num(sfr), msk, s_mrg)
        L = budget(t[keep], md, mg, dgr, d_mrg, g_mrg, mform, dust_yield, trig)
        x = t[keep] - tev[i]
        Dg = np.interp(tgrid, x, md, left=np.nan, right=np.nan)
        Cg = {c: np.interp(tgrid, x, L[c], left=np.nan, right=np.nan) for c in chans}
        Cg["stars_other"] = Cg["stars"] - Cg["stars_mm"]
        curves.setdefault(lab, []).append((md[0], Dg, Cg))
        ex = {k: v[i] for k, v in extra.items()}
        key = dict(snap=r.snap, gal_id=r.gal_id, ridx=r.ridx, group=lab, **ex)
        lfd_k = lfd[keep]
        for dt in dts:
            if x[-1] < dt - 1e-6:
                continue
            rows_t.append(dict(key, dt=dt, md=float(np.interp(dt, x, md)), lfd_dt=float(np.interp(dt, x, lfd_k)),
                               **{f"m_{c}": float(np.interp(dt, x, L[c])) for c in chans}))
        rows_g.append(dict(key, merger_links=has_mrg, mform_post=float(mform[1:].sum()),
                           mform_mm=float(mform[1:][trig[1:]].sum()), dt_anc=float(x[-1]), md_qt=md[0], md_anc=md[-1],
                           md_min=float(md.min()), lfd_anc=float(lfd_k[-1]),
                           n_mrg_post=int((m_here["snap"] > snaps[jq]).sum()) if len(m_here) else 0,
                           mrg_dust_post=float(d_mrg[1:].sum()),
                           **{f"f_{c}": (L[c][-1] / md[-1] if md[-1] > 0 else np.nan) for c in chans},
                           **{f"m_{c}": L[c][-1] for c in chans}))
    return pd.DataFrame(rows_g), pd.DataFrame(rows_t), curves, nskip
