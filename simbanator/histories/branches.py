"""View V1 (process map, step 7): the branch pass, one function for every analysis.

starburst_vs_aging Part 1 (the canonical member of V1), out of the notebook. One pass per box over the
anchor histories (``anchor_histories``, G4: masses, BH, metals, ages AND the kinematics / sizes on the same
star-ID chain) gives, for the branches the caller selects:

- ``F``: one row per branch: the event times of the ``critical_points`` product (G3, never recomputed
  here), every tracked quantity read at each event (``<q>_<event>``), the burst diagnostics, and the
  sample's own columns carried along;
- ``R``: the raw snapshot series of each row (``F["ridx"]`` is its index), every tracked quantity plus
  ``t``, ``z``, ``snap``, ``q`` (the quenched flag at that snapshot) and ``cat_idx`` (the catalogue index
  the chain sits on, NaN where the histories file has none: what names a particle cutout, view V4).

What a notebook used to bake into Part 1 with knobs is computed from ``F`` / ``R`` on request:
:func:`window_stats` (the ``_pk`` / ``_mn`` / ``_w0`` / ``_w1`` / ``_dw`` window and the compactification C)
and :func:`tracks` (a quantity on an event clock). Nothing re-opens an HDF5 file after the pass.

The division is never decided here (D4): a label is a column the caller merges onto ``F``.
"""
import numpy as np

from .events import EVENTS, regrid

__all__ = ["BRANCH_QUANTITIES", "BRANCH_DEFAULTS", "TRACKED", "EPOCHS", "derived_quantities", "branch_pass",
           "read_at", "window_stats", "tracks", "clock_grid", "FEEDBACK"]

BRANCH_QUANTITIES = {
    "lms":       r"$\log M_\star$",
    "lfd":       r"$\log M_{\rm dust}/M_\star$  (floored at ``floor``: zero dust is a value)",
    "lfh2":      r"$\log 1.36\,M_{\rm H_2}/M_\star$",
    "lfgas":     r"$\log M_{\rm gas}/M_\star$",
    "lssfr":     r"$\log$ sSFR [yr$^{-1}$] (clipped at ``ssfr_floor``)",
    "lsig_gas":  r"$\log \Sigma_{\rm gas} = \log 0.5 M_{\rm gas}/\pi R_{50,\rm gas}^2$  [$M_\odot$ kpc$^{-2}$]",
    "lsig_h2":   r"$\log \Sigma_{\rm H_2} = \log 0.5\cdot 1.36 M_{\rm H_2}/\pi R_{50,\rm gas}^2$ (no H2 radius in caesar)",
    "lsig_star": r"$\log \Sigma_\star = \log 0.5 M_\star/\pi R_{50,\star}^2$",
    "lsig_dust": r"$\log \Sigma_{\rm dust} = \log 0.5 M_{\rm dust}/\pi R_{50,\rm gas}^2$ (NaN at zero dust)",
    "lsig_sfr":  r"$\log \Sigma_{\rm SFR} = \log 0.5\,{\rm SFR}/\pi R_{50,\rm gas}^2$  [$M_\odot$ yr$^{-1}$ kpc$^{-2}$] (NaN at SFR = 0)",
    "lr_gas":    r"$\log R_{50,\rm gas}$  [physical kpc]",
    "lr_star":   r"$\log R_{50,\star}$  [physical kpc]",
    "comp":      r"$-\log R_{50,\rm gas}/R_{50,\star}$",
    "kappa_gas": r"$\kappa_{\rm rot}$(gas)",
    "kappa_star": r"$\kappa_{\rm rot}(\star)$",
    "bt_star":   r"stellar B/T (caesar; NaN in anchor histories built before V11)",
    "kz":        r"$(\kappa_{\rm gas}-1/3)/s_{\rm iso}(N_{\rm gas})$",
    "ldh2":      r"$\log M_{\rm dust}/1.36 M_{\rm H_2}$",
    "ldg":       r"$\log M_{\rm dust}/M_{\rm gas}$",
    "ldtm":      r"$\log M_{\rm dust}/M_{\rm metals}$  (budget Z M_gas + M_dust unless ``zdust``)",
    "lz":        r"$\log Z_{\rm gas}$",
    "age":       r"mass-weighted stellar age [Gyr]",
    "lmdot":     r"$\log \dot M_{\rm BH}$ [$M_\odot$ yr$^{-1}$]",
    "xr":        "X-ray channel on (SIMBA's own branch)",
    "wjet":      r"$w_{\rm jet}$: SIMBA's jet weight (0 below the jet mass or without accretion)",
    "xcoup":     r"$x_{\rm coup} = w_{\rm jet}\,[f_{\rm gas} < {\rm gate}]$: the gated coupling",
    "lmbh":      r"$\log M_{\rm BH}$ [$M_\odot$]",
    "lbhs":      r"$\log M_{\rm BH}/M_\star$",
    "lfedd":     r"$\log f_{\rm Edd}$ (floored at ``fedd_floor``)",
}
"""Every per-snapshot quantity :func:`derived_quantities` makes -> its definition."""

TRACKED = ("lsig_h2", "lsig_gas", "lr_gas", "comp", "kappa_gas", "kz", "lfgas", "lfd", "lfh2", "ldh2",
           "ldg", "ldtm", "lssfr", "lms", "age", "lmdot", "xr")
"""starburst_vs_aging's P1_TRK: the default quantities read at the events and kept in the series."""

FEEDBACK = ("wjet", "xcoup", "lfgas", "lfedd", "lmdot", "lmbh")
"""V10's quantities: the jet weight, the gated coupling, SIMBA's gas gate, the Eddington ratio, the accretion rate and
the BH mass (give them to :func:`branch_pass` with ``quantities=TRACKED + FEEDBACK``)."""

EPOCHS = ("jet", "sft", "x1", "qt", "anc")
"""The events every tracked quantity is read at by default (keys of :data:`events.EVENTS`)."""

BRANCH_DEFAULTS = dict(he=1.36, floor=-6.5, ssfr_floor=1e-19, zdust=False, passive_factor=0.2, mass_floor=10.0,
                       tol=0.4, burst=1.0, peak_window=3.0, nmin=3)
"""starburst_vs_aging Part 0/1 values (HE, FLOOR, SSFR_FLOOR, P1_ZDUST, PASSIVE_FACTOR, MASS_FLOOR, P1_TOL,
P1_BURST, P1_PKW, P1_NMIN)."""

_HIST_COLS = ("mstar", "sfr", "mgas", "mbh", "fedd", "mdust", "mh2", "age", "zgas",
              "kappa_gas", "kappa_star", "bt_star", "r_gas", "r_star", "ngas")


def derived_quantities(t_gyr, H, he=1.36, floor=-6.5, ssfr_floor=1e-19, zdust=False, passive_factor=0.2,
                       mass_floor=10.0, fedd_floor=1e-5, **agn_kw):
    """Every :data:`BRANCH_QUANTITIES` of one ``(n_t, n_gal)`` history block, rows in time order.

    ``H``: ``{column: (n_t, n_gal)}`` as the anchor histories store them (a missing column is NaN, so a
    file without the kinematics gives NaN sizes, kappa and densities: there is no silent fallback).
    ``agn_kw`` go to :func:`simbanator.agn.agn_states`. The feedback quantities (:data:`FEEDBACK`): ``wjet`` (the jet
    weight, 0 for a non-accreting BH), ``xcoup`` (w_jet x [f_gas < gate]), ``lmbh``, ``lfedd`` (log f_Edd floored at
    ``fedd_floor``, so a dormant BH sits on the floor instead of leaving the median; Part 2d's P2D_FEDD_FLOOR). Returns ``(V, qflag, exist, ssfr)``: ``qflag`` is the
    catalogue's sSFR rule and mass floor at each snapshot (no particle-count cuts).
    """
    from ..agn import agn_states, XRAY_FGAS_MAX
    from ..particles.kinematics import kappa_significance
    t_gyr = np.asarray(t_gyr, float)
    shape = np.shape(H["mstar"])
    B = {k: (np.asarray(H[k], float) if H.get(k) is not None else np.full(shape, np.nan)) for k in _HIST_COLS}
    S, D, X = agn_states(B["mstar"], B["mgas"], B["mbh"], B["fedd"], **agn_kw)
    ex = X["exist"]
    V = {}
    with np.errstate(all="ignore"):
        ms = np.where(ex, B["mstar"], np.nan)
        ssfr = np.where(ex, np.maximum(B["sfr"], 0.0) / ms, np.nan)
        RG, RS, MH2, MG, MD = B["r_gas"], B["r_star"], B["mh2"], B["mgas"], B["mdust"]
        V["lms"] = np.log10(ms)
        V["lfd"] = np.log10(np.clip(MD / ms, 10 ** floor, None))
        V["lfh2"] = np.log10(np.where(MH2 > 0, he * MH2 / ms, np.nan))
        V["lfgas"] = np.log10(np.where(MG > 0, MG / ms, np.nan))
        V["lssfr"] = np.log10(np.clip(ssfr, ssfr_floor, None))
        V["lsig_gas"] = np.log10(np.where(RG > 0, 0.5 * MG / (np.pi * RG ** 2), np.nan))
        V["lsig_h2"] = np.log10(np.where((RG > 0) & (MH2 > 0), 0.5 * he * MH2 / (np.pi * RG ** 2), np.nan))
        V["lsig_star"] = np.log10(np.where(RS > 0, 0.5 * ms / (np.pi * RS ** 2), np.nan))
        V["lsig_dust"] = np.log10(np.where((RG > 0) & (MD > 0), 0.5 * MD / (np.pi * RG ** 2), np.nan))
        sfr = np.where(ex, B["sfr"], np.nan)
        V["lsig_sfr"] = np.log10(np.where((RG > 0) & (sfr > 0), 0.5 * sfr / (np.pi * RG ** 2), np.nan))
        V["lr_gas"] = np.log10(np.where(RG > 0, RG, np.nan))
        V["lr_star"] = np.log10(np.where(RS > 0, RS, np.nan))
        V["comp"] = -np.log10(np.where((RG > 0) & (RS > 0), RG / RS, np.nan))
        V["ldh2"] = np.log10(np.where((MD > 0) & (MH2 > 0), MD / (he * np.where(MH2 > 0, MH2, np.nan)), np.nan))
        V["ldg"] = np.log10(np.where((MD > 0) & (MG > 0), MD / np.where(MG > 0, MG, np.nan), np.nan))
        mz = np.where((B["zgas"] > 0) & (MG > 0), B["zgas"] * MG, np.nan)
        mzt = mz if zdust else mz + np.where(MD > 0, MD, 0.0)
        V["ldtm"] = np.log10(np.where((MD > 0) & (mzt > 0), MD / np.where(mzt > 0, mzt, np.nan), np.nan))
        V["lz"] = np.log10(np.where((B["zgas"] > 0) & ex, B["zgas"], np.nan))
        V["age"] = np.where(ex, B["age"], np.nan)
        V["lmdot"] = np.log10(np.where(X["mdot"] > 0, X["mdot"], np.nan))
        V["kappa_gas"] = np.where(ex, B["kappa_gas"], np.nan)
        V["kappa_star"] = np.where(ex, B["kappa_star"], np.nan)
        V["bt_star"] = np.where(ex, B["bt_star"], np.nan)
        V["kz"] = kappa_significance(B["kappa_gas"], B["ngas"])
        V["xr"] = S["xray"]
        # V10: the feedback itself (the D2 convention: a non-accreting BH has w_jet = 0)
        gate = agn_kw.get("gate", XRAY_FGAS_MAX)
        V["wjet"] = X["wjet"]
        V["xcoup"] = np.where(ex & np.isfinite(X["fgas"]), X["wjet"] * (X["fgas"] < gate), np.nan)
        bh = ex & np.isfinite(B["mbh"]) & (B["mbh"] > 0)
        V["lmbh"] = np.log10(np.where(bh, B["mbh"], np.nan))
        V["lbhs"] = V["lmbh"] - V["lms"]
        V["lfedd"] = np.log10(np.where(bh & np.isfinite(B["fedd"]), np.clip(B["fedd"], fedd_floor, None), np.nan))
        qflag = (ssfr < passive_factor / (t_gyr[:, None] * 1e9)) & (V["lms"] > mass_floor) & ex
    return V, qflag, ex, ssfr


def read_at(t, y, te, tol):
    """``y`` at the sample nearest ``te``, only if one lies within ``tol`` of it (NaN otherwise)."""
    if not np.isfinite(te) or not len(t):
        return np.nan
    i = int(np.argmin(np.abs(t - te)))
    return float(y[i]) if abs(t[i] - te) <= tol and np.isfinite(y[i]) else np.nan


def branch_pass(box, sample=None, hist_file=None, events=None, quantities=TRACKED, epochs=EPOCHS,
                drop_broken=True, carry=None, verbose=True, **kw):
    """THE branch pass of one box -> ``(F, R)`` (see the module docstring).

    ``sample``: a DataFrame with ``snap``, ``gal_id`` (and optionally ``box``) — the branches to keep
    (None = every branch of the events table); its other columns are carried onto ``F`` (``carry``
    restricts them). ``hist_file`` / ``events``: the anchor histories path and the critical-points
    table (default: the registry products of ``box``). ``drop_broken``: drop the branches flagged
    ``broken`` (the main progenitor jumped to another object). ``kw``: :data:`BRANCH_DEFAULTS` and the
    AGN knobs of :func:`simbanator.agn.agn_states` (``gate``, ``jet_logmbh``, ``jet_fedd``, ``w_full``).

    ``F`` gets ``ridx`` (its row in ``R``) and the de-duplication columns ``gid`` / ``uniq``
    (:func:`events.dedup_branches`, latest anchor kept, applied after the sample and the broken cut).
    """
    import h5py
    import pandas as pd
    from ..io import products
    from .events import dedup_branches

    o = dict(BRANCH_DEFAULTS)
    o.update({k: v for k, v in kw.items() if k in BRANCH_DEFAULTS})
    agn_kw = {k: v for k, v in kw.items() if k not in BRANCH_DEFAULTS}
    dq_kw = {k: o[k] for k in ("he", "floor", "ssfr_floor", "zdust", "passive_factor", "mass_floor")}
    hist_file = hist_file or products.require("anchor_histories", box=box)
    if events is None:
        events = pd.read_csv(products.require("critical_points", box=box))
    ev = events[events["box"] == box] if "box" in events else events
    ev = ev.assign(snap=ev["snap"].astype(int), gal_id=ev["gal_id"].astype(int))
    if sample is not None:
        smp = sample[sample["box"] == box] if "box" in sample else sample
        cols = [c for c in smp.columns if c not in ev.columns or c in ("snap", "gal_id")]
        if carry is not None:
            cols = ["snap", "gal_id"] + [c for c in carry if c in cols and c not in ("snap", "gal_id")]
        smp = smp[cols].assign(snap=smp["snap"].astype(int), gal_id=smp["gal_id"].astype(int))
        ev = ev.merge(smp, on=["snap", "gal_id"], how="inner")
    if "box" not in ev:
        ev.insert(0, "box", box)
    quantities = list(quantities)
    pk_t = {e: EVENTS[e][0] for e in epochs}
    _trapz = getattr(np, "trapezoid", None) or np.trapz

    rows, R, no_hist = [], [], 0
    with h5py.File(hist_file, "r") as f:
        for a, Ea in ev.groupby("snap"):
            gk = f"snap{int(a):03d}"
            if gk not in f:
                no_hist += len(Ea)
                continue
            g = f[gk]
            srt = np.argsort(g["t_yr"][:])                     # written from the anchor backwards
            t = g["t_yr"][:][srt] / 1e9
            snaps = g["snaps"][:][srt].astype(int)
            zs = g["z"][:][srt] if "z" in g else np.full(len(t), np.nan)
            ids = g["gal_ids"][:].astype(int)
            H = {k: (g[k][:][srt] if k in g else None) for k in _HIST_COLS}
            cidx = g["cat_idx"][:][srt] if "cat_idx" in g else None    # the chain's catalogue index (names a cutout)
            V, qflag, ex, ssfr = derived_quantities(t, H, **dq_kw, **agn_kw)
            col = {int(gid): j for j, gid in enumerate(ids)}
            sfr = np.asarray(H["sfr"], float)
            ms = np.where(ex, np.asarray(H["mstar"], float), np.nan)
            for r0 in Ea.to_dict("records"):
                j = col.get(int(r0["gal_id"]))
                if j is None:
                    no_hist += 1
                    continue
                e = ex[:, j]
                if e.sum() < o["nmin"]:
                    continue
                te_, k_ = t[e], np.flatnonzero(e)
                r = dict(r0)
                r["ltauq"] = (float(np.log10(r["tau_q"] / r["t_qt"]))
                              if r["tau_q"] > 0 and r["t_qt"] > 0 else np.nan)
                r["t_post"] = r["t_anchor"] - r["t_sft"]
                r["lag_x1"] = r["t_x1"] - r["t_jet"]
                r["lag_sft"] = r["t_sft"] - r["t_jet"]
                r["tq_span"] = r["t_qt"] - r["t_sft"]
                for q in quantities:
                    y = V[q][e, j]
                    for ep in epochs:
                        r[f"{q}_{ep}"] = (float(y[-1]) if ep == "anc" and np.isfinite(y[-1])
                                          else read_at(te_, y, r[pk_t[ep]], o["tol"]))
                # the burst: mass formed in the last `burst` Gyr before the SFT over M* there (the branch's own
                # SFR, so a merger cannot fake it), and the sSFR peak in the `peak_window` Gyr before the SFT
                r["f_burst"] = r["b_ssfr"] = r["t_pk"] = np.nan
                if np.isfinite(r["t_sft"]):
                    w = e & (t >= r["t_sft"] - o["burst"]) & (t <= r["t_sft"])
                    m_sft = read_at(te_, ms[e, j], r["t_sft"], o["tol"])
                    if w.sum() >= 2 and np.isfinite(m_sft) and m_sft > 0:
                        r["f_burst"] = float(_trapz(np.nan_to_num(sfr[w, j]), t[w] * 1e9) / m_sft)
                    pw = e & (t >= r["t_sft"] - o["peak_window"]) & (t <= r["t_sft"]) & np.isfinite(ssfr[:, j])
                    if pw.any():
                        ip = np.flatnonzero(pw)[int(np.argmax(ssfr[pw, j]))]
                        r["b_ssfr"] = float(np.log10(max(ssfr[ip, j], o["ssfr_floor"])))
                        r["t_pk"] = float(t[ip])
                rows.append(r)
                R.append(dict(t=te_.copy(), z=zs[e].copy(), snap=snaps[e].copy(), q=qflag[e, j].copy(),
                              cat_idx=(np.asarray(cidx[e, j], float).copy() if cidx is not None
                                       else np.full(int(e.sum()), np.nan)),
                              **{q: V[q][e, j].copy() for q in quantities}))
    if not rows:
        return pd.DataFrame(), []
    F = pd.DataFrame(rows)
    n_brk = int(F["broken"].sum())
    if drop_broken and n_brk:
        keep = np.flatnonzero(~F["broken"].to_numpy(bool))
        F, R = F.iloc[keep], [R[i] for i in keep]
    F = dedup_branches(F.reset_index(drop=True), by=("box",))
    F["ridx"] = np.arange(len(F))
    if verbose:
        print(f"{box:9s} {len(F):5d} branches -> {int(F['uniq'].sum()):5d} galaxies;  broken chains "
              f"{n_brk} ({'dropped' if drop_broken else 'kept, flagged'});  sample rows without a history: {no_hist}")
        miss = [q for q in quantities if q in ("lsig_h2", "lr_gas", "kappa_gas", "comp")
                and not any(np.isfinite(s[q]).any() for s in R)]
        if miss:
            print(f"  [{box}] NO KINEMATICS in {hist_file}: {miss} are NaN everywhere — rebuild the anchor "
                  "histories (build_anchor_histories_job.py now reads kappa / radii on the chain)")
    return F, R


def window_stats(F, R, win=("sft", "qt"), off=(0.0, 0.5), quantities=None, pkq="lsig_h2", mnq="lr_gas"):
    """The window statistics of starburst_vs_aging Part 1, per row of ``F`` (same index).

    ``win``: two event keys, ``off``: an offset [Gyr] on each end; the ends are sorted and the one
    written FIRST is the opening end ``<q>_w0`` is read at. An interval shorter than one snapshot is
    bracketed by the snapshots around it (``win_brack``). Columns: ``t_w0`` / ``t_w1`` / ``w_win`` /
    ``n_win`` / ``win_brack``; per quantity ``<q>_pk`` (max), ``<q>_mn`` (min), ``<q>_w0`` / ``<q>_w1``
    (first / last finite value walking from the opening end), ``<q>_dw`` = w1 - w0; ``t_peak`` /
    ``dt_peak`` (when ``pkq`` peaks, absolute and from t_SFT), ``t_min`` / ``dt_min`` (``mnq``'s minimum);
    the compactification ``comp_c`` = ``<mnq>_w0 - <mnq>_mn`` (>= 0 by construction), its null over an
    equally long stretch ending at the opening end ``comp_c0`` (``n_win0`` snapshots), the excess
    ``comp_cx``; ``t_feed`` = the window width, ``lt_feed``, ``lfeed_n`` = log t_feed / t_QT.
    """
    import pandas as pd
    quantities = list(quantities or [k for k in R[0] if k not in ("t", "z", "snap", "q")] if len(R) else [])
    for q in (pkq, mnq):
        if q not in quantities:
            quantities.append(q)
    c0, c1 = EVENTS[win[0]][0], EVENTS[win[1]][0]
    out = []
    for (_, r), s in zip(F.iterrows(), (R[i] for i in F["ridx"])):
        t = s["t"]
        o = dict(t_w0=r[c0] + off[0], t_w1=r[c1] + off[1], n_win=0, w_win=np.nan, win_brack=False,
                 n_win0=0, comp_c0=np.nan, t_peak=np.nan, dt_peak=np.nan, t_min=np.nan, dt_min=np.nan)
        wm, iwj = np.zeros(len(t), bool), np.array([], int)
        if np.isfinite(o["t_w0"]) and np.isfinite(o["t_w1"]):
            lo, hi = sorted((o["t_w0"], o["t_w1"]))
            o["w_win"] = float(hi - lo)
            wm = (t >= lo) & (t <= hi)
            if not wm.any():
                k = np.arange(len(t))
                b, a = k[t <= lo], k[t >= hi]
                i0 = int(b[-1]) if len(b) else 0
                i1 = int(a[0]) if len(a) else len(t) - 1
                wm = np.zeros(len(t), bool)
                wm[min(i0, i1):max(i0, i1) + 1] = True
                o["win_brack"] = True
            o["n_win"] = int(wm.sum())
            iw = np.flatnonzero(wm)
            if len(iw):
                iwj = iw if o["t_w0"] <= o["t_w1"] else iw[::-1]
                pos = int(iwj[0])
                p0 = max(0, pos - o["n_win"] + 1)
                if pos - p0 >= 1:
                    yn = s[mnq][p0:pos + 1]
                    f0 = np.flatnonzero(np.isfinite(yn))
                    o["n_win0"] = int(pos - p0 + 1)
                    if len(f0):
                        o["comp_c0"] = float(yn[f0[0]] - np.nanmin(yn))
        for q in quantities:
            y = s[q]
            yw = np.where(wm & np.isfinite(y), y, np.nan)
            anyw = bool(np.isfinite(yw).any())
            o[f"{q}_pk"] = float(np.nanmax(yw)) if anyw else np.nan
            o[f"{q}_mn"] = float(np.nanmin(yw)) if anyw else np.nan
            fj = np.flatnonzero(np.isfinite(y[iwj])) if len(iwj) else np.array([], int)
            o[f"{q}_w0"] = float(y[iwj[fj[0]]]) if len(fj) else np.nan
            o[f"{q}_w1"] = float(y[iwj[fj[-1]]]) if len(fj) else np.nan
            o[f"{q}_dw"] = o[f"{q}_w1"] - o[f"{q}_w0"]
            if q == pkq and anyw:
                ip = int(np.nanargmax(yw))
                o["t_peak"], o["dt_peak"] = float(t[ip]), float(t[ip] - r["t_sft"])
            if q == mnq and anyw:
                im = int(np.nanargmin(yw))
                o["t_min"], o["dt_min"] = float(t[im]), float(t[im] - r["t_sft"])
        o["t_feed"] = o["w_win"]
        tf, tq = o["t_feed"], r["t_qt"]
        o["lfeed_n"] = np.log10(tf / tq) if np.isfinite(tf) and tf > 0 and tq > 0 else np.nan
        o["lt_feed"] = np.log10(tf) if np.isfinite(tf) and tf > 0 else np.nan
        o["comp_c"] = o[f"{mnq}_w0"] - o[f"{mnq}_mn"]
        o["comp_cx"] = o["comp_c"] - o["comp_c0"]
        out.append(o)
    return pd.DataFrame(out, index=F.index)


def clock_grid(lo=-3.0, hi=4.0, step=0.25):
    """The event clock of starburst_vs_aging (TG): ``t - t_event`` [Gyr] from ``lo`` to ``hi``."""
    return np.arange(lo, hi + 1e-3, step)


def tracks(F, R, q, clock="sft", grid=None, nmin=3):
    """``(len(F), len(grid))``: quantity ``q`` of every row on the clock ``t - t_<clock>`` (no extrapolation;
    a row without that event is NaN)."""
    grid = clock_grid() if grid is None else np.asarray(grid, float)
    col = EVENTS[clock][0]
    out = np.full((len(F), len(grid)), np.nan)
    for i, (te, ri) in enumerate(zip(F[col].to_numpy(float), F["ridx"].to_numpy(int))):
        if np.isfinite(te):
            out[i] = regrid(R[ri]["t"] - te, R[ri][q], grid, nmin=nmin)
    return out
