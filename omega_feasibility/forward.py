"""Forward tracking: the OMEGA analogues followed to z = 0, and their critical points.

1. match   for every OMEGA galaxy, the K_MATCH nearest resolved analogues at its snapshot in
           (log M*, log SFR10, 12+log(O/H)), distances in units of the OMEGA errors (floored)
2. build   every resolved z~8/7/6 analogue is followed along its main branch to z = 0 (catalogue
           columns only, each catalogue read once); a branch ends when the galaxy stops being the
           main progenitor of anything (it merged into a larger galaxy)
3. events  on each track: sSFR peak, SFT, QT, post-QT H2 minimum (histories.events.build_stage_records),
           AGN ignition and jet-mode onset (simbanator.agn), see config.EVENTS

Products (output/<sim>/omega_feasibility/): omega_matches.csv, omega_forward_tracks.npz,
omega_forward_events.csv. Figure (output/omega_feasibility/figures/): omega_d_events.

    python -m omega_feasibility.forward --sims cis25 cis100            # build + summary + figure
    python -m omega_feasibility.forward --no-build                     # summary + figure only
"""
import argparse
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omega_feasibility import config as C  # noqa: E402
from omega_feasibility import build_catalogue as bc  # noqa: E402
from omega_feasibility import analyse as an  # noqa: E402
from simbanator.io.catalogs import read_galaxy_columns  # noqa: E402
from simbanator.histories.events import build_stage_records, find_quenching_times, _peak_time  # noqa: E402
from simbanator import agn  # noqa: E402

FWD_COLS = {"mstar": "masses.stellar", "sfr": "sfr", "mgas": "masses.gas", "mh2": "masses.H2",
            "mbh": "masses.bh", "fedd": "bh_fedd", "mdot": "bhmdot", "z_sfr": "metallicities.sfr_weighted",
            "central": "central"}
EV_LABEL = {"agn_ign": "AGN ignition", "jet_on": "jet onset", "sf_peak": "SFR peak", "sft": "SFT",
            "qt": "QT", "gas_min": r"H$_2$ minimum"}
EV_COLOR = dict(zip(C.EVENTS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
EV_MARK = dict(zip(C.EVENTS, ["o", "s", "^", "v", "D", "P"]))


# ─────────────────────────────────────────────────────────────────────────────
# 1. matching
# ─────────────────────────────────────────────────────────────────────────────

def match(h, obs, sim):
    """K_MATCH nearest resolved analogues of every OMEGA galaxy -> one row per (OMEGA id, analogue)."""
    dims = [("log_mstar", "logMstar"), ("log_sfr10", "logSFR"), ("oh12_sfr", "OH12")]
    rows = []
    for _, p in obs[obs.zt > 0].iterrows():
        g = h[(h.z_target == p.zt) & h.sf_central & h.resolved]
        d2 = np.zeros(len(g)); used = []
        for xs, xo in dims:
            if not np.isfinite(p[xo]):
                continue
            e = np.nanmean([p.get(f"{xo}_errp", np.nan), p.get(f"{xo}_errm", np.nan)])
            e = max(e if np.isfinite(e) else 0.0, C.MATCH_ERR_FLOOR)
            d2 = d2 + ((g[xs].to_numpy(float) - p[xo]) / e) ** 2
            used.append(xo)
        ok = np.isfinite(d2)
        order = np.argsort(np.where(ok, d2, np.inf))[:C.K_MATCH]
        for rank, i in enumerate(order):
            if not ok[i]:
                continue
            r = g.iloc[i]
            rows.append(dict(sim=sim, omega_id=p.id, z_obs=p.z, zt=int(p.zt), rank=rank, galaxy_id=int(r.galaxy_id),
                             distance=float(np.sqrt(d2[i])), match_dims="+".join(used),
                             log_mstar=r.log_mstar, log_sfr10=r.log_sfr10, oh12_sfr=r.oh12_sfr,
                             d_log_mstar=r.log_mstar - p.logMstar, d_log_sfr=r.log_sfr10 - p.logSFR,
                             d_oh12=r.oh12_sfr - p.OH12))
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 2. forward walk
# ─────────────────────────────────────────────────────────────────────────────

def walk_forward(s, starts):
    """Main-branch descendants of ``starts = {snap: galaxy ids}`` up to FORWARD_SNAP_MAX.

    Returns dict(snaps, z, anchor_snap (n_gal), anchor_id (n_gal), data={col: (n_snap, n_gal)}).
    Row r is snapshot snaps[r]; NaN before a galaxy's start and after its branch ends.
    """
    snap0 = min(starts)
    snaps = np.arange(snap0, C.FORWARD_SNAP_MAX + 1)
    a_snap = np.concatenate([[sn] * len(ids) for sn, ids in sorted(starts.items())]).astype(int)
    a_id = np.concatenate([np.asarray(ids, int) for _, ids in sorted(starts.items())])
    n = len(a_id)
    data = {k: np.full((len(snaps), n), np.nan) for k in list(FWD_COLS) + ["gid"]}
    zz = np.full(len(snaps), np.nan)
    idx = np.full(n, np.nan)
    t0 = time.time()
    for r, sn in enumerate(snaps):
        cat = s.get_caesar_file(int(sn))
        cols = read_galaxy_columns(cat, FWD_COLS); cols.pop("_missing")
        with h5py.File(cat, "r") as f:
            zz[r] = float(f["simulation_attributes"].attrs["redshift"])
        ngal = len(cols["mstar"])
        if r > 0:  # step sn-1 -> sn: the descendant of i is the most massive galaxy whose main progenitor is i
            prog = bc.progenitors(s, int(sn))
            desc = np.full(int(np.nanmax(np.r_[idx[np.isfinite(idx)], 0])) + 1, -1)
            if prog is not None:
                o = np.argsort(cols["mstar"]); o = o[prog[o] >= 0]
                pr, orr = prog[o][::-1], o[::-1]
                uq, first = np.unique(pr, return_index=True)
                keep = uq < len(desc)
                desc[uq[keep]] = orr[first[keep]]
            else:
                print(f"  [{s.name}] no merger links into snap {sn}: every branch ends at {sn - 1}", flush=True)
            ok = np.isfinite(idx)
            nxt = np.full(n, np.nan)
            d = desc[idx[ok].astype(int)]
            nxt[np.where(ok)[0][d >= 0]] = d[d >= 0]
            idx = nxt
        new = a_snap == sn
        idx[new] = a_id[new]
        ok = np.isfinite(idx) & (idx < ngal)
        ii = idx[ok].astype(int)
        for k in FWD_COLS:
            data[k][r, ok] = np.asarray(cols[k], float)[ii]
        data["gid"][r, ok] = ii
        if (sn - snap0) % 20 == 19 or sn == snaps[-1]:
            print(f"  [{s.name}] snap {sn} (z = {zz[r]:.2f}): {int(ok.sum())}/{n} branches alive, {time.time() - t0:.0f} s", flush=True)
    return dict(snaps=snaps, z=zz, anchor_snap=a_snap, anchor_id=a_id, data=data)


# ─────────────────────────────────────────────────────────────────────────────
# 3. events
# ─────────────────────────────────────────────────────────────────────────────

def events(W, cosmo):
    """Critical points of every forward track -> one row per tracked analogue."""
    t_yr = cosmo.age(W["z"]).value * 1e9
    age = lambda z: cosmo.age(z).value
    D = W["data"]
    rows = []
    for j in range(len(W["anchor_id"])):
        alive = np.isfinite(D["gid"][:, j])
        rr = np.where(alive)[0]
        rec = dict(anchor_snap=int(W["anchor_snap"][j]), galaxy_id=int(W["anchor_id"][j]))
        r0, r1 = rr[0], rr[-1]
        rec.update(end_snap=int(W["snaps"][r1]), z_end=float(W["z"][r1]),
                   to_z0=bool(W["snaps"][r1] == C.FORWARD_SNAP_MAX),
                   log_mstar_end=float(np.log10(D["mstar"][r1, j])) if D["mstar"][r1, j] > 0 else np.nan,
                   central_end=bool(D["central"][r1, j] > 0))
        seg = slice(r0, r1 + 1)
        rows_rev = np.arange(r1, r0 - 1, -1)          # row 0 = anchor (latest) for the stage builder
        P = {"masses.stellar": D["mstar"][rows_rev, j][:, None], "sfr": D["sfr"][rows_rev, j][:, None],
             "masses.gas": D["mgas"][rows_rev, j][:, None], "masses.H2": D["mh2"][rows_rev, j][:, None]}
        st = build_stage_records(P, t_yr[rows_rev], W["z"][rows_rev], [rec["galaxy_id"]], [0], find_quenching_times,
                                 age_of_z_gyr=age, stages=["sf_peak", "sft", "qt", "gas_min"],
                                 gas_key="masses.H2")[0]
        for k in ("n_events", "tau_q", "tau_q_over_tH"):
            rec[k] = st[k]
        for e in ("sft", "qt", "gas_min"):
            rec[f"t_{e}"] = st[f"t_{e}"]
        t = t_yr[seg]
        # SF peak = peak of the SFR itself (the library's sf_peak is the sSFR peak, which on a track starting at
        # z~6-8 sits on the first snapshot: kept as t_ssfr_peak). Same helper: 3-snapshot running median, max.
        rec["t_ssfr_peak"] = st["t_sf_peak"] / 1e9 if np.isfinite(st["t_sf_peak"]) else np.nan
        sfr_seg = D["sfr"][seg, j]
        rec["t_sf_peak"] = _peak_time(sfr_seg, np.isfinite(sfr_seg) & (sfr_seg > 0), t)
        t_end = rec["t_qt"] if np.isfinite(rec["t_qt"]) else t[-1]
        rec["t_agn_ign"] = agn.ignition_time(t, D["mdot"][seg, j], t_end, frac=C.AGN_IGN_FRAC)
        w = agn.jet_weight(D["mbh"][seg, j], D["fedd"][seg, j])
        rec["t_jet_on"] = agn.threshold_onset(t, w, C.JET_ON_W)
        for e in C.EVENTS:
            tt = rec[f"t_{e}"]
            rec[f"z_{e}"] = float(np.interp(tt, t_yr, W["z"])) if np.isfinite(tt) else np.nan   # t_yr ascends with the rows
            rec[f"t_{e}"] = tt / 1e9 if np.isfinite(tt) else np.nan       # Gyr
        rows.append(rec)
    return pd.DataFrame(rows)


def build(sim, obs):
    s = bc.simulation(sim)
    od = C.out_dir(sim)
    h = an.load(sim)["highz"]
    m = match(h, obs, sim)
    bc.write_table(m, os.path.join(od, "omega_matches"))
    res = h[h.sf_central & h.resolved]
    starts = {C.HIGHZ_SNAPS[zt]: res.loc[res.z_target == zt, "galaxy_id"].to_numpy() for zt in C.HIGHZ_SNAPS}
    print(f"== {sim}: following {sum(len(v) for v in starts.values())} resolved analogues to snap {C.FORWARD_SNAP_MAX}", flush=True)
    W = walk_forward(s, starts)
    np.savez(os.path.join(od, "omega_forward_tracks.npz"), snaps=W["snaps"], z=W["z"], anchor_snap=W["anchor_snap"],
             anchor_id=W["anchor_id"], **{f"d_{k}": v for k, v in W["data"].items()})
    cosmo, _ = bc.sim_cosmology(s.get_caesar_file(C.FORWARD_SNAP_MAX))
    ev = events(W, cosmo)
    ev.insert(0, "sim", sim)
    zmap = {sn: zt for zt, sn in C.HIGHZ_SNAPS.items()}
    ev.insert(1, "zt", ev.anchor_snap.map(zmap))
    bc.write_table(ev, os.path.join(od, "omega_forward_events"))
    return m, ev


# ─────────────────────────────────────────────────────────────────────────────
# summary + figure
# ─────────────────────────────────────────────────────────────────────────────

def load(sim):
    d = C.out_dir(sim)
    m, ev = an._read(os.path.join(d, "omega_matches")), an._read(os.path.join(d, "omega_forward_events"))
    return m, ev


def matched_events(m, ev):
    """The events of the matched analogues: one row per (OMEGA id, analogue)."""
    key = ["zt", "galaxy_id"]
    return m.merge(ev, on=["sim"] + key, how="left")


def summary(sims=None):
    """Per box and OMEGA galaxy (plus 'all resolved'): match quality, fates and the event redshifts."""
    rows = []
    for sim in sims or list(C.SIMS):
        m, ev = load(sim)
        if m is None or ev is None:
            continue
        me = matched_events(m, ev)
        groups = [(str(i), g) for i, g in me.groupby("omega_id", sort=False)] + [("all resolved", ev)]
        for name, g in groups:
            r = dict(sim=sim, run=C.SIMS[sim], group=name, n=len(g),
                     median_distance=float(g.distance.median()) if "distance" in g else np.nan,
                     f_to_z0=float(g.to_z0.mean()), f_merged=float(1 - g.to_z0.mean()),
                     f_qt=float(np.isfinite(g.t_qt).mean()),
                     med_log_mstar_end=float(g.log_mstar_end.median()))
            for e in C.EVENTS:
                v = g[f"z_{e}"].to_numpy(float); v = v[np.isfinite(v)]
                r[f"f_{e}"] = len(v) / max(len(g), 1)
                r[f"z_{e}_med"] = float(np.median(v)) if len(v) else np.nan
                r[f"z_{e}_16"] = float(np.percentile(v, 16)) if len(v) else np.nan
                r[f"z_{e}_84"] = float(np.percentile(v, 84)) if len(v) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def fig_events(obs, sims=None, outdir=None):
    """Timeline: per OMEGA galaxy (rows) the median cosmic time of each critical point of its analogues
    with the 16-84 % range; the bottom row is every resolved analogue. One panel per box."""
    import matplotlib.pyplot as plt
    from astropy.cosmology import FlatLambdaCDM
    from simbanator.plotting.figures import PAPER_RC, save_figure
    cosmo = FlatLambdaCDM(H0=68, Om0=0.3, Ob0=0.048)   # SIMBA's; only used for the redshift axis and z_obs
    sims = [s for s in (sims or list(C.SIMS)) if all(x is not None for x in load(s))]
    o = obs[obs.zt > 0].sort_values("z", ascending=False)
    names = [str(i) for i in o.id] + ["all resolved"]
    with plt.rc_context(PAPER_RC):
        fig, axs = plt.subplots(1, len(sims), figsize=(8.0 * len(sims), 0.62 * len(names) + 2.6), sharey=True, squeeze=False)
        for ax, sim in zip(axs[0], sims):
            m, ev = load(sim)
            me = matched_events(m, ev)
            for yi, name in enumerate(names):
                g = ev if name == "all resolved" else me[me.omega_id.astype(str) == name]
                for k, e in enumerate(C.EVENTS):
                    v = g[f"t_{e}"].to_numpy(float); v = v[np.isfinite(v)]
                    if not len(v):
                        continue
                    y = yi + (k - (len(C.EVENTS) - 1) / 2) * 0.11
                    q = np.percentile(v, [16, 50, 84])
                    ax.errorbar(q[1], y, xerr=[[q[1] - q[0]], [q[2] - q[1]]], fmt=EV_MARK[e], ms=7, color=EV_COLOR[e],
                                mec="white", mew=0.8, elinewidth=1.4, capsize=0,
                                label=EV_LABEL[e] if (yi == 0 and ax is axs[0, 0]) else None)
                if name != "all resolved":
                    zo = float(o.loc[o.id.astype(str) == name, "z"].iloc[0])
                    ax.plot(cosmo.age(zo).value, yi, marker="|", ms=16, mew=2.2, color=an.INK)
            ax.axhline(len(names) - 1.5, color=an.MUTED, lw=0.8)
            ax.set_xlim(0, cosmo.age(0).value)
            ax.set_xlabel("cosmic time [Gyr]")
            top = ax.secondary_xaxis("top", functions=(lambda t: t, lambda t: t))
            zt = [6, 3, 2, 1, 0.5, 0]
            top.set_xticks([cosmo.age(z).value for z in zt]); top.set_xticklabels([str(z) for z in zt])
            top.set_xlabel("redshift")
            ax.text(0.98, 0.02, C.SIMS[sim], transform=ax.transAxes, ha="right", va="bottom", fontsize=17)
        axs[0, 0].set_yticks(range(len(names))); axs[0, 0].set_yticklabels(["OMEGA " + n if n != "all resolved" else n for n in names])
        axs[0, 0].invert_yaxis()
        fig.legend(loc="lower center", ncol=len(C.EVENTS), frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=15)
        fig.tight_layout()
        return save_figure(fig, "omega_d_events", os.path.join(outdir or C.combined_dir(), "figures"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=list(C.SIMS))
    ap.add_argument("--no-build", action="store_true")
    a = ap.parse_args(argv)
    obs = an.load_obs()
    if not a.no_build:
        for sim in a.sims:
            build(sim, obs)
    S = summary(a.sims)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print(S.round(3).to_string(index=False))
    S.to_csv(os.path.join(C.combined_dir(), "forward_summary.csv"), index=False)
    fig_events(obs, a.sims)


if __name__ == "__main__":
    main()
