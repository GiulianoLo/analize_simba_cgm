"""forward_epochs: OMEGA-like galaxies selected at several epochs, followed forward, ISM measured against the bulk.

The aim is not to find OMEGA in SIMBA. It is to see how the ISM of galaxies that are, for their own epoch, what the
OMEGA galaxies are at z~6-8, evolves relative to the rest of the population.

Epochs (EPOCHS; snapshots from the headers, identical in m25n512 and m100n1024):
    z8-6   026 / 030 / 036   the OMEGA box cohort of forward_cohorts (absolute +-2 sigma box, N/O + 0.33 dex)
    z4     051 (z 3.963)  |  z2  078 (2.025)  |  z1  105 (0.993)  |  z0.5  125 (0.490)
           the RELATIVE box: star-forming centrals (>= 30 stars, sSFR >= 0.2/t_H) whose offsets from the bulk of their
           own snapshot lie inside the REL_Q percentile range of the z8-6 cohort's offsets from the bulk at 026/030/036:
               lnd   log n(> M*)  cumulative comoving number density, centrals with >= 30 stars ranked by M* [cMpc^-3]
               dms   log SFR - median log SFR at fixed M* over the pool                (main-sequence offset)
               dmzr  12+log(O/H) - median at fixed M* over the pool                     (MZR offset; true, SFR-weighted)
               dno   log N/O - median log N/O at fixed 12+log(O/H) over the pool        (N/O excess; true, SFR-weighted)
           "at fixed x" = running median over the REL_K rank neighbours in x (rank_median).
           The same box is applied at 026/030/036 as a consistency check (overlap with the absolute cohort, in the md).
    control  per epoch, N_CTRL mass-matched draws (|d log M*| < 0.1 dex, widened 0.2 / 0.3, reuse allowed only when
             the non-cohort pool is empty) from the same pool at the same snapshot, cohort members excluded.

Residuals ("with respect to the bulk"): at every snapshot, every quantity of every surviving member minus the running
median (REF_K rank neighbours in log M*) of the same quantity over REF_POP at that snapshot. So a residual of 0 is a
typical galaxy of the same stellar mass at the same time; the trend of the whole population drops out.

Stages:
    bulk     (cluster, SLURM array over contiguous snapshot chunks 026 -> 151)
             every galaxy of the snapshot: catalogue columns; for galaxies with >= 30 stars the particle quantities of
             forward_cohorts.particles_snapshot (SFR10/100, true O/H, C/O, N/O, SFR- and mass-weighted); star-ID links
             from the previous snapshot (desc / main / second)    -> output/<sim>/omega_feasibility/forward_epochs_bulk/
    select   cohorts + controls                                   -> forward_epochs_members.csv, _ctrl.npz, _box.json
    tracks   main-descendant walk from the stored links, per-snapshot quantities + residuals -> forward_epochs_tracks.npz
    stats    -> output/omega_feasibility/forward_epochs.md, forward_epochs_<sim>_residuals.csv
    figure   -> output/omega_feasibility/figures/fig_forward_epochs.{pdf,png}

    sbatch --array=0-15%4 omega_feasibility/submit_forward_epochs.sh bulk     # ~1 h
    sbatch omega_feasibility/submit_forward_epochs.sh post                    # select tracks stats figure, minutes
"""
import argparse
import json
import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import sys
import time

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omega_feasibility import config as C  # noqa: E402
from omega_feasibility.make_statement_figure_v2 import sim_paths, HE_FACTOR  # noqa: E402
from omega_feasibility import forward_cohorts as FC  # noqa: E402
from omega_feasibility.forward_cohorts import (od, cd, save_npz, save_text, save_csv, cosmology, pctl, boot_ci,  # noqa: E402
                                               snapshot_path, galaxy_star_ids, starid_links, _retry, read_snapshot,
                                               particles_snapshot, WALK_COLS, PART_Q, NOT_STARTED)

# ─────────────────────────────────────────────────────────────────────────────
# knobs
# ─────────────────────────────────────────────────────────────────────────────
EPOCHS = {"z8-6": (26, 30, 36), "z4": (51,), "z2": (78,), "z1": (105,), "z0.5": (125,)}
TEMPLATE = "z8-6"                      # the epoch whose cohort defines the relative box (the absolute OMEGA box)
EPOCH_LABEL = {"z8-6": "8-6", "z4": "4", "z2": "2", "z1": "1", "z0.5": "0.5"}
SNAP_FIRST, SNAP_END = 26, C.FORWARD_SNAP_MAX
N_STAR_POOL = C.N_STAR_MIN             # 30
SF_FACTOR = FC.SF_FACTOR               # 0.2 / t_H
MS_SFR = "sfr"                         # main-sequence offset from caesar's instantaneous SFR ("sfr10": star ages, quantised)
REL_DIMS = ("lnd", "dms", "dmzr", "dno")
REL_Q = (2.5, 97.5)                    # percentile range of the template offsets = the relative box
REL_K = 40                             # rank neighbours of the selection relations (MS, MZR, N/O-O/H)
BOX_MPC_H = {"cis25": 25.0, "cis100": 100.0}
N_CTRL = 20
CTRL_DM = (0.1, 0.2, 0.3)
REF_POP = "central"                    # residual reference: "central" (all centrals >= 30 stars) | "central_sf"
REF_K = 50                             # rank neighbours in log M* of the residual reference
ABUND = "hybrid"                       # O/H, N/O, C/O: "hybrid" = SFR-weighted SF gas, else mass-weighted (forward_cohorts)
FLOOR = {"ssfr": 10 ** -12.5, "f_h2": FC.FLOOR["f_h2"], "f_dust": FC.FLOOR["f_dust"]}
NMIN_TRACK = 5
FADE_PERSIST = 3                       # snapshots in a row inside the control band = the offset has faded
DT_GYR = (0.0, 0.5, 1.0, 2.0, 4.0)
N_BOOT = 500                           # per-snapshot bootstrap of the cohort median (the md tables use C.N_BOOT)

RESID_Q = ["ssfr", "oh12", "logNO", "logCO", "f_h2", "f_dust", "dgr"]
Q_LOG = {"ssfr": True, "f_h2": True, "f_dust": True, "dgr": True, "oh12": False, "logNO": False, "logCO": False}
Q_PLAIN = {"ssfr": "log sSFR", "oh12": "12+log(O/H) true", "logNO": "log N/O true", "logCO": "log C/O true",
           "f_h2": "log M_H2/M* (x1.36)", "f_dust": "log M_dust/M*", "dgr": "log M_dust/M_H2 (x1.36)"}
Q_TEX = {"ssfr": r"$\Delta\log\,{\rm sSFR}$", "oh12": r"$\Delta\,12+\log({\rm O/H})$", "logNO": r"$\Delta\log({\rm N/O})$",
         "logCO": r"$\Delta\log({\rm C/O})$", "f_h2": r"$\Delta\log\,f_{\rm H_2}$", "f_dust": r"$\Delta\log\,f_{\rm dust}$",
         "dgr": r"$\Delta\log\,{\rm DGR}$"}
FIG_Q = ["ssfr", "oh12", "logNO", "f_h2", "f_dust"]

BULK_CAT = dict(WALK_COLS)


def bulk_dir(root, sim):
    d = os.path.join(od(root, sim), "forward_epochs_bulk")
    os.makedirs(d, exist_ok=True)
    return d


def all_snaps():
    return np.arange(SNAP_FIRST, SNAP_END + 1)


# ─────────────────────────────────────────────────────────────────────────────
# bulk (cluster)
# ─────────────────────────────────────────────────────────────────────────────

def bulk_snapshot(root, prefix, sim, sn, prev_ids):
    cat, snp = sim_paths(root, sim, prefix), snapshot_path(root, sim, prefix)
    path = cat(sn)
    cols, attrs, _ = _retry(read_snapshot, path, "")
    cosmo, h = cosmology(attrs)
    z = float(attrs["redshift"]); t = cosmo.age(z).value
    cur_ids = _retry(galaxy_star_ids, path, snp(sn))
    out = {f"c_{k}": v.astype(np.float32) for k, v in cols.items()}
    n = len(cols["mstar"])
    gids = np.where(cols["nstar"] >= N_STAR_POOL)[0].astype(np.int64)
    P = _retry(particles_snapshot, sim, sn, gids)
    for k in PART_Q:
        v = np.full(n, np.nan, np.float32); v[gids] = P[k]; out[f"p_{k}"] = v
    if prev_ids is not None:
        desc, main, second, dfrac = starid_links(prev_ids, cur_ids)
        out.update(desc=desc.astype(np.int32), main=main.astype(np.int32), second=second.astype(np.int32),
                   desc_frac=dfrac.astype(np.float32))
    return out, dict(z=z, t_gyr=t, tH=t * 1e9, h=h), cur_ids


def bulk(root, prefix, sim, ntasks=1, task=0):
    """Contiguous chunks, so the star IDs of the previous snapshot are read once per chunk only."""
    sn_all = all_snaps()
    chunk = np.array_split(sn_all, ntasks)[task]
    d = bulk_dir(root, sim)
    prev_ids = None
    for i, sn in enumerate(chunk):
        p = os.path.join(d, f"snap_{sn:03d}.npz")
        if os.path.exists(p):
            print(f"  [{sim}] bulk {sn:03d}: exists, skipped", flush=True)
            prev_ids = None
            continue
        t0 = time.time()
        if prev_ids is None and sn > SNAP_FIRST:
            prev_ids = _retry(galaxy_star_ids, sim_paths(root, sim, prefix)(sn - 1), snapshot_path(root, sim, prefix)(sn - 1))
        out, meta, cur = bulk_snapshot(root, prefix, sim, sn, prev_ids)
        save_npz(p, **out, **{k: np.float64(v) for k, v in meta.items()})
        prev_ids = cur
        print(f"  [{sim}] bulk {sn:03d} z={meta['z']:.3f}: {len(out['c_mstar'])} galaxies, "
              f"{int(np.isfinite(out['p_sfr10']).sum())} with particles, {time.time() - t0:.0f} s", flush=True)


def load_bulk(root, sim, sn):
    B = dict(np.load(os.path.join(bulk_dir(root, sim), f"snap_{int(sn):03d}.npz")))
    for k in ("z", "t_gyr", "tH", "h"):
        B[k] = float(B[k])
    return B


def check_bulk(root, sim):
    miss = [int(s) for s in all_snaps() if not os.path.exists(os.path.join(bulk_dir(root, sim), f"snap_{s:03d}.npz"))]
    if miss:
        sys.exit(f"[{sim}] bulk files missing for {len(miss)} snapshots (first {miss[:8]}): run the bulk array")


# ─────────────────────────────────────────────────────────────────────────────
# relations and coordinates
# ─────────────────────────────────────────────────────────────────────────────

def rank_median(xr, yr, xq, k):
    """Median of y over the k rank neighbours in x (a window of k reference galaxies centred on each query)."""
    xr, yr, xq = np.asarray(xr, float), np.asarray(yr, float), np.asarray(xq, float)
    ok = np.isfinite(xr) & np.isfinite(yr)
    xs, ys = xr[ok], yr[ok]
    out = np.full(len(xq), np.nan)
    n = len(xs)
    if n < max(5, k // 4):
        return out
    o = np.argsort(xs); xs, ys = xs[o], ys[o]
    k = min(k, n)
    W = np.median(np.lib.stride_tricks.sliding_window_view(ys, k), axis=1)
    g = np.isfinite(xq)
    p = np.searchsorted(xs, xq[g])
    lo = np.clip(p - k // 2, 0, n - k)
    out[g] = W[lo]
    return out


def abund(B, a):
    if ABUND == "sfr":
        return B[f"p_{a}_sfr"].astype(float)
    if ABUND == "mw":
        return B[f"p_{a}_mw"].astype(float)
    return np.where(B["p_n_sfgas"] > 0, B[f"p_{a}_sfr"], B[f"p_{a}_mw"]).astype(float)


def snapshot_table(B, sim):
    """Every galaxy of a bulk snapshot with the selection coordinates (NaN outside the pool)."""
    ms = B["c_mstar"].astype(float)
    sfr = (B["c_sfr"] if MS_SFR == "sfr" else B["p_sfr10"]).astype(float)
    with np.errstate(all="ignore"):
        lms = np.log10(np.where(ms > 0, ms, np.nan))
        ssfr_th = B["c_sfr"].astype(float) / ms * B["tH"]
        lsfr = np.log10(np.where(sfr > 0, sfr, np.nan))
    cen = (B["c_central"] > 0) & (B["c_nstar"] >= N_STAR_POOL)
    pool = cen & (ssfr_th >= SF_FACTOR) & np.isfinite(lms)
    df = pd.DataFrame(dict(galaxy_id=np.arange(len(ms)), log_mstar=lms, lsfr=lsfr, ssfr_th=ssfr_th,
                           oh12_sfr=B["p_oh12_sfr"].astype(float), logNO_sfr=B["p_logNO_sfr"].astype(float),
                           logCO_sfr=B["p_logCO_sfr"].astype(float), nstar=B["c_nstar"], central=cen, pool=pool))
    # cumulative comoving number density among centrals >= 30 stars
    V = (BOX_MPC_H[sim] / B["h"]) ** 3
    rank = np.full(len(ms), np.nan)
    ic = np.where(cen & np.isfinite(lms))[0]
    rank[ic[np.argsort(-lms[ic], kind="stable")]] = np.arange(1, len(ic) + 1)
    df["lnd"] = np.log10(rank / V)
    P = df[pool]
    df["dms"] = df.lsfr - rank_median(P.log_mstar, P.lsfr, df.log_mstar, REL_K)
    df["dmzr"] = df.oh12_sfr - rank_median(P.log_mstar, P.oh12_sfr, df.log_mstar, REL_K)
    df["dno"] = df.logNO_sfr - rank_median(P.oh12_sfr, P.logNO_sfr, df.oh12_sfr, REL_K)
    for c in REL_DIMS:
        df.loc[~pool, c] = np.nan
    df["z"] = B["z"]; df["t_gyr"] = B["t_gyr"]
    return df


# ─────────────────────────────────────────────────────────────────────────────
# select
# ─────────────────────────────────────────────────────────────────────────────

def draw_controls(P, coh, rng):
    """N_CTRL draws, per cohort member one pool galaxy of the same snapshot within CTRL_DM (cohort excluded)."""
    ctrl = np.full((N_CTRL, len(coh)), -1, np.int64)
    dm = np.full((N_CTRL, len(coh)), np.nan)
    lm = P.log_mstar.to_numpy(); sn = P.snap.to_numpy(); inc = P.in_cohort.to_numpy()
    for k in range(N_CTRL):
        taken = set()
        for jj in rng.permutation(len(coh)):
            i = coh[jj]
            cand = np.where((sn == sn[i]) & ~inc)[0]
            dd = np.abs(lm[cand] - lm[i])
            x = None
            for reuse in (False, True):
                for tol in CTRL_DM:
                    c = [int(y) for y, e in zip(cand, dd) if e < tol and (reuse or y not in taken)]
                    if c:
                        x = int(rng.choice(c)); break
                if x is not None:
                    break
            if x is None and len(cand):
                x = int(cand[np.argmin(dd)])
            if x is not None:
                ctrl[k, jj] = x; taken.add(x); dm[k, jj] = lm[x] - lm[i]
    return ctrl, dm


def select(root, sim, rng):
    check_bulk(root, sim)
    tabs = {}
    for e, snaps in EPOCHS.items():
        for sn in snaps:
            t = snapshot_table(load_bulk(root, sim, sn), sim)
            t["snap"] = sn
            tabs[sn] = t
    # template: the absolute-box cohort of forward_cohorts at 026/030/036
    fm = pd.read_csv(os.path.join(od(root, sim), "forward_cohorts_members.csv"))
    fm = fm[fm.in_omega.astype(bool)]
    tpl = pd.concat([tabs[int(s)].iloc[g.galaxy_id.to_numpy(int)] for s, g in fm.groupby("snap")])
    n_tpl_pool = int(tpl.pool.sum())
    tpl = tpl[tpl.pool]
    box = {c: [float(v) for v in np.nanpercentile(tpl[c], REL_Q)] for c in REL_DIMS}
    tpl_stats = {c: [float(v) for v in pctl(tpl[c], (5, 16, 50, 84, 95))] for c in REL_DIMS}
    rows, ctrl_out, info_ep, off = [], {}, {}, 0
    for e, snaps in EPOCHS.items():
        P = pd.concat([tabs[s][tabs[s].pool] for s in snaps]).reset_index(drop=True)
        inb = np.ones(len(P), bool)
        single = {}
        for c in REL_DIMS:
            m = (P[c] >= box[c][0]).to_numpy() & (P[c] <= box[c][1]).to_numpy()
            single[c] = float(m.mean()) if len(m) else np.nan
            inb &= m
        P["in_rel"] = inb
        key = set(zip(fm.snap.astype(int), fm.galaxy_id.astype(int)))
        P["in_abs"] = [(int(s), int(g)) in key for s, g in zip(P.snap, P.galaxy_id)]
        P["in_cohort"] = P.in_abs if e == TEMPLATE else P.in_rel
        coh = np.where(P.in_cohort)[0]
        ctrl, dm = draw_controls(P, coh, rng)
        keep = np.unique(np.r_[coh, ctrl[ctrl >= 0]]).astype(np.int64)
        # pool row -> member-table row (the epochs are stacked, `off` rows before this one)
        to_mem = np.full(len(P), -1, np.int64); to_mem[keep] = off + np.arange(len(keep))
        Pk = P.iloc[keep].copy()
        Pk["epoch"] = e
        Pk["role"] = np.where(Pk.in_cohort, "cohort", "control")
        ctrl_out[e] = np.where(ctrl >= 0, to_mem[np.maximum(ctrl, 0)], -1)
        ctrl_out[f"{e}_cohort"] = to_mem[coh]
        rows.append(Pk)
        off += len(keep)
        info_ep[e] = dict(snaps=list(snaps), z=[float(tabs[s].z.iloc[0]) for s in snaps], n_pool=int(len(P)),
                          n_cohort=int(len(coh)), n_rel=int(inb.sum()), n_abs=int(P.in_abs.sum()),
                          n_rel_and_abs=int((P.in_rel & P.in_abs).sum()), pass_single=single,
                          ctrl_unique=int(len(np.unique(ctrl[ctrl >= 0]))),
                          ctrl_dlogm_abs_median=float(np.nanmedian(np.abs(dm))) if np.isfinite(dm).any() else None,
                          ctrl_dlogm_mean=float(np.nanmean(dm)) if np.isfinite(dm).any() else None,
                          ctrl_unmatched=int((ctrl < 0).sum()),
                          cohort_logm=[float(v) for v in pctl(P.log_mstar[coh])],
                          pool_logm=[float(v) for v in pctl(P.log_mstar)])
        print(f"  [{sim}] {e}: pool {len(P)}, cohort {len(coh)} (relative box {inb.sum()}, absolute {P.in_abs.sum()}), "
              f"control unique {info_ep[e]['ctrl_unique']}", flush=True)
    mem = pd.concat(rows).reset_index(drop=True)
    cols = ["epoch", "role", "snap", "z", "t_gyr", "galaxy_id", "log_mstar", "lsfr", "ssfr_th", "oh12_sfr", "logNO_sfr",
            "logCO_sfr", "nstar", *REL_DIMS, "in_rel", "in_abs", "in_cohort"]
    d = od(root, sim)
    save_csv(mem[cols], os.path.join(d, "forward_epochs_members.csv"))
    save_npz(os.path.join(d, "forward_epochs_ctrl.npz"), **ctrl_out)
    info = dict(rel_dims=list(REL_DIMS), rel_q=list(REL_Q), rel_k=REL_K, ms_sfr=MS_SFR, box=box,
                template=dict(n=len(fm), n_in_pool=n_tpl_pool, percentiles_5_16_50_84_95=tpl_stats), epochs=info_ep)
    save_text(os.path.join(d, "forward_epochs_box.json"), json.dumps(info, indent=1))
    print(f"   relative box {json.dumps(box)}", flush=True)


def load_members(root, sim):
    d = od(root, sim)
    mem = pd.read_csv(os.path.join(d, "forward_epochs_members.csv"))
    ctrl = dict(np.load(os.path.join(d, "forward_epochs_ctrl.npz")))
    info = json.load(open(os.path.join(d, "forward_epochs_box.json")))
    return mem, ctrl, info


# ─────────────────────────────────────────────────────────────────────────────
# tracks: walk over the stored links + residuals against the bulk
# ─────────────────────────────────────────────────────────────────────────────

def galaxy_quantities(B):
    """Per galaxy of a bulk snapshot: the RESID_Q values (log where Q_LOG; floors applied) + log M*."""
    g = lambda k: B[f"c_{k}"].astype(float)  # noqa: E731
    ms = g("mstar"); mh2 = g("mh2") * HE_FACTOR
    with np.errstate(all="ignore"):
        V = {"ssfr": g("sfr") / ms, "f_h2": mh2 / ms, "f_dust": g("mdust") / ms,
             "dgr": np.where(mh2 > 0, g("mdust") / mh2, np.nan)}
        for k in ("ssfr", "f_h2", "f_dust"):
            V[k] = np.log10(np.maximum(V[k], FLOOR[k]))
        V["dgr"] = np.log10(np.where(V["dgr"] > 0, V["dgr"], np.nan))
        for a in ("oh12", "logNO", "logCO"):
            V[a] = abund(B, a)
        V["log_mstar"] = np.log10(np.where(ms > 0, ms, np.nan))
    ok = np.isfinite(V["log_mstar"])
    for k in V:
        V[k][~ok] = np.nan
    return V


def ref_mask(B):
    m = (B["c_central"] > 0) & (B["c_nstar"] >= N_STAR_POOL)
    if REF_POP == "central_sf":
        with np.errstate(all="ignore"):
            m &= B["c_sfr"] / B["c_mstar"] * B["tH"] >= SF_FACTOR
    return m


def tracks(root, sim):
    check_bulk(root, sim)
    mem, _, _ = load_members(root, sim)
    snaps = all_snaps()
    ns, n = len(snaps), len(mem)
    a_snap, a_id = mem.snap.to_numpy(int), mem.galaxy_id.to_numpy(int)
    status = np.full((ns, n), NOT_STARTED, np.int8)
    gid = np.full((ns, n), -1, np.int32)
    names = ["log_mstar", *RESID_Q]
    V = {k: np.full((ns, n), np.nan, np.float32) for k in names}
    R = {k: np.full((ns, n), np.nan, np.float32) for k in RESID_Q}
    central = np.zeros((ns, n), bool)
    sf = np.zeros((ns, n), bool)
    zz, tt = np.full(ns, np.nan), np.full(ns, np.nan)
    idx = np.full(n, -1, np.int64); alive = np.zeros(n, bool); dead = np.zeros(n, np.int8)
    t0 = time.time()
    for r, sn in enumerate(snaps):
        B = load_bulk(root, sim, sn)
        zz[r], tt[r] = B["z"], B["t_gyr"]
        if r > 0 and alive.any():
            desc, main = B["desc"].astype(np.int64), B["main"].astype(np.int64)
            j = np.where(alive)[0]
            dj = desc[idx[j]]
            cont = (dj >= 0) & (main[np.maximum(dj, 0)] == idx[j])
            mg = (dj >= 0) & ~cont
            idx[j[cont]] = dj[cont]
            dead[j[mg]] = 4; dead[j[~cont & ~mg]] = 5
            alive[j[~cont]] = False
        new = a_snap == sn
        idx[new] = a_id[new]; alive[new] = True
        ii = idx[alive]
        Q = galaxy_quantities(B)
        rm = ref_mask(B)
        for k in names:
            V[k][r, alive] = Q[k][ii]
        for k in RESID_Q:
            ref = rank_median(Q["log_mstar"][rm], Q[k][rm], Q["log_mstar"][ii], REF_K)
            R[k][r, alive] = Q[k][ii] - ref
        gid[r, alive] = ii
        central[r, alive] = B["c_central"][ii] > 0
        with np.errstate(all="ignore"):
            sf[r, alive] = B["c_sfr"][ii] / B["c_mstar"][ii] * B["tH"] >= SF_FACTOR
        status[r, alive] = 0
        status[r, dead == 4] = 4; status[r, dead == 5] = 5
        if r % 20 == 0 or sn == snaps[-1]:
            print(f"  [{sim}] tracks {sn:03d} z={zz[r]:.2f}: {alive.sum()}/{n} alive, merged {(dead == 4).sum()}, "
                  f"lost {(dead == 5).sum()}  {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(od(root, sim), "forward_epochs_tracks.npz")
    save_npz(p, snaps=snaps, z=zz, t_gyr=tt, status=status, gid=gid, central=central, sf=sf,
             **{f"v_{k}": v for k, v in V.items()}, **{f"r_{k}": v for k, v in R.items()})
    print(f"  -> {p}", flush=True)


def load_tracks(root, sim):
    return dict(np.load(os.path.join(od(root, sim), "forward_epochs_tracks.npz")))


# ─────────────────────────────────────────────────────────────────────────────
# stats
# ─────────────────────────────────────────────────────────────────────────────

def dedup(T, r0, idx):
    """A branch selected at 026 and again (as its own descendant) at 030 or 036 is counted once (the earliest)."""
    keep = []
    for j in idx[np.argsort(r0[idx], kind="stable")]:
        rj = r0[j]; g = T["gid"][rj, j]
        if not any(r0[i] < rj and T["status"][rj, i] == 0 and T["gid"][rj, i] == g for i in keep):
            keep.append(j)
    return np.array(sorted(keep), int)


def _med(x):
    x = x[np.isfinite(x)]
    return np.median(x) if len(x) >= NMIN_TRACK else np.nan


def groups(T, mem, ctrl):
    row = {int(s): i for i, s in enumerate(T["snaps"])}
    r0 = np.array([row[int(s)] for s in mem.snap])
    G = {}
    for e in EPOCHS:
        coh = dedup(T, r0, ctrl[f"{e}_cohort"])
        dr = [dedup(T, r0, c[c >= 0]) for c in ctrl[e]] if e in ctrl and ctrl[e].size else []
        G[e] = dict(cohort=coh, control=dr, n_raw=len(ctrl[f"{e}_cohort"]))
    return G, r0


def series(T, G, rng):
    """Per epoch, quantity and snapshot: cohort median residual + bootstrap 16-84, control per-draw medians."""
    ns = len(T["snaps"])
    alive = T["status"] == 0
    out = {}
    for e, g in G.items():
        S = {}
        for k in RESID_Q:
            X = np.where(alive, T[f"r_{k}"], np.nan)
            c_med = np.full(ns, np.nan); c_lo = np.full(ns, np.nan); c_hi = np.full(ns, np.nan); n_c = np.zeros(ns, int)
            k_med = np.full((ns, 3), np.nan)
            for r in range(ns):
                x = X[r, g["cohort"]]; x = x[np.isfinite(x)]
                n_c[r] = len(x)
                if len(x) >= NMIN_TRACK:
                    c_med[r] = np.median(x)
                    b = np.median(rng.choice(x, (N_BOOT, len(x))), axis=1)
                    c_lo[r], c_hi[r] = np.percentile(b, [16, 84])
                if g["control"]:
                    m = np.array([_med(X[r, d]) for d in g["control"]])
                    if np.isfinite(m).sum() >= 3:
                        k_med[r] = np.nanpercentile(m, [16, 50, 84])
            S[k] = dict(med=c_med, lo=c_lo, hi=c_hi, n=n_c, ctrl=k_med)
        # quiescent fraction among the surviving branches; merged / lost among the started ones
        for nm, ids in (("cohort", [g["cohort"]]), ("control", g["control"])):
            fq, fm, fl = [], [], []
            for d in ids:
                st = T["status"][:, d]; started = st >= 0
                al = st == 0
                with np.errstate(all="ignore"):
                    fq.append(np.where(al.sum(1) >= NMIN_TRACK, (al & ~T["sf"][:, d]).sum(1) / al.sum(1), np.nan))
                    fm.append((st == 4).sum(1) / np.maximum(started.sum(1), 1))
                    fl.append((st == 5).sum(1) / np.maximum(started.sum(1), 1))
            S[f"fq_{nm}"] = np.array(fq); S[f"fmerge_{nm}"] = np.array(fm); S[f"flost_{nm}"] = np.array(fl)
        out[e] = S
    return out


def t_sel(T, e):
    row = {int(s): i for i, s in enumerate(T["snaps"])}
    return float(T["t_gyr"][row[max(EPOCHS[e])]]), row[max(EPOCHS[e])]


def fade_time(T, S, e):
    """Delta t after the (last) selection snapshot at which the cohort median enters the control 16-84 band and stays
    there FADE_PERSIST snapshots; 0 = no offset at selection; inf = never (within the track)."""
    ts, rs = t_sel(T, e)
    med, lo, hi = S["med"][rs:], S["ctrl"][rs:, 0], S["ctrl"][rs:, 2]
    ok = np.isfinite(med) & np.isfinite(lo)
    inside = ok & (med >= lo) & (med <= hi)
    for i in range(len(med) - FADE_PERSIST + 1):
        if ok[i] and inside[i:i + FADE_PERSIST].all():
            return float(T["t_gyr"][rs + i] - ts)
    return np.inf


def compute(root, sim, rng):
    mem, ctrl, info = load_members(root, sim)
    T = load_tracks(root, sim)
    G, r0 = groups(T, mem, ctrl)
    S = series(T, G, rng)
    tab = []
    for e, g in G.items():
        ts, rs = t_sel(T, e)
        for dt in DT_GYR:
            r = int(np.argmin(np.abs(T["t_gyr"] - (ts + dt))))
            if T["t_gyr"][r] < ts + dt - 0.3:
                continue
            for k in RESID_Q:
                X = np.where(T["status"][r] == 0, T[f"r_{k}"][r], np.nan)
                a = X[g["cohort"]]; a = a[np.isfinite(a)]
                cd_ = [X[d][np.isfinite(X[d])] for d in g["control"]]
                cd_ = [c for c in cd_ if len(c) >= NMIN_TRACK]
                if len(a) < NMIN_TRACK or not cd_:
                    continue
                po, pc, dd, ci = boot_ci(np.median, a, cd_, rng, nboot=C.N_BOOT)
                tab.append(dict(sim=sim, epoch=e, dt_gyr=dt, snap=int(T["snaps"][r]), z=float(T["z"][r]), quantity=k,
                                n_cohort=len(a), cohort=po, control=pc, diff=dd, ci16=ci[0], ci84=ci[1], ci2_5=ci[2],
                                ci97_5=ci[3]))
    fade = {e: {k: fade_time(T, S[e][k], e) for k in RESID_Q} for e in G}
    return dict(sim=sim, mem=mem, T=T, G=G, S=S, tab=pd.DataFrame(tab), fade=fade, info=info, r0=r0)


def _f(x, d=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{d}f}"


def write_md(R, root):
    sim, info, T, G, S = R["sim"], R["info"], R["T"], R["G"], R["S"]
    run = C.SIMS[sim]
    L = [f"# OMEGA-like cohorts at five epochs, followed forward ({run})", "",
         "Generated by `omega_feasibility/forward_epochs.py` (stats). Residual = member minus the running median "
         f"({REF_K} rank neighbours in log M*) of {REF_POP.replace('_', ' ')} galaxies with >= {N_STAR_POOL} stars at the "
         f"same snapshot. Abundances: {ABUND} (SFR-weighted star-forming gas where it exists, else mass-weighted). "
         f"Floors: sSFR {FLOOR['ssfr']:.1e}/yr, f_H2 {FLOOR['f_h2']:.0e}, f_dust {FLOOR['f_dust']:.1e}.", "",
         "## Selection", "",
         f"z8-6 = the absolute OMEGA box cohort of forward_cohorts ({info['template']['n']} galaxies, "
         f"{info['template']['n_in_pool']} in the pool here). The other epochs use the relative box = the "
         f"{REL_Q[0]:g}-{REL_Q[1]:g} percentile range of the z8-6 cohort's offsets from the bulk of its own snapshot. "
         f"MS offset from caesar `{MS_SFR}`; relations = running medians over {REL_K} rank neighbours of the pool.", "",
         "| coordinate | template 5 / 16 / 50 / 84 / 95 % | relative box |", "|---|---|---|"]
    lab = {"lnd": "log n(>M*) [cMpc^-3]", "dms": "d MS [dex]", "dmzr": "d MZR [dex]", "dno": "d N/O at fixed O/H [dex]"}
    for c in REL_DIMS:
        p = info["template"]["percentiles_5_16_50_84_95"][c]
        L.append(f"| {lab[c]} | {' / '.join(f'{v:+.2f}' for v in p)} | {info['box'][c][0]:+.2f} .. {info['box'][c][1]:+.2f} |")
    L += ["", "| epoch | snaps (z) | pool | cohort (after dedup) | relative box | absolute box | both | pass each coordinate alone "
          "(lnd / dms / dmzr / dno) | cohort log M* 16/50/84 | control: unique, median abs dlogM* |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for e, ie in info["epochs"].items():
        ps = ie["pass_single"]
        L.append(f"| {e} | {', '.join(f'{s:03d} ({z:.2f})' for s, z in zip(ie['snaps'], ie['z']))} | {ie['n_pool']} | "
                 f"{ie['n_cohort']} ({len(G[e]['cohort'])}) | {ie['n_rel']} | {ie['n_abs']} | {ie['n_rel_and_abs']} | "
                 f"{' / '.join(f'{ps[c]:.2f}' for c in REL_DIMS)} | {' / '.join(f'{v:.2f}' for v in ie['cohort_logm'])} | "
                 f"{ie['ctrl_unique']}, {ie['ctrl_dlogm_abs_median'] if ie['ctrl_dlogm_abs_median'] is None else round(ie['ctrl_dlogm_abs_median'], 3)} |")
    ie = info["epochs"][TEMPLATE]
    L += ["", f"Consistency: at 026/030/036 the relative box holds {ie['n_rel']} pool galaxies, {ie['n_rel_and_abs']} of the "
          f"{ie['n_abs']} absolute-box ones.", ""]
    # residual tables
    L += ["## Cohort minus control, median residual [dex]", "",
          "Bootstrap 68 % (95 %) of the difference; control = 20 mass-matched draws. dt after the (last) selection snapshot.", ""]
    tab = R["tab"]
    for k in RESID_Q:
        L += [f"### {Q_PLAIN[k]}", "", "| epoch | " + " | ".join(f"dt = {dt:g} Gyr" for dt in DT_GYR) + " |",
              "|---|" + "---|" * len(DT_GYR)]
        for e in EPOCHS:
            cells = []
            for dt in DT_GYR:
                x = tab[(tab.epoch == e) & (tab.quantity == k) & (tab.dt_gyr == dt)] if len(tab) else tab
                if not len(x):
                    cells.append("—"); continue
                x = x.iloc[0]
                sig = "**" if (x.ci2_5 > 0 or x.ci97_5 < 0) else ""
                cells.append(f"{sig}{_f(x['diff'])}{sig} [{_f(x.ci16)}, {_f(x.ci84)}] (coh {_f(x.cohort)}, n {int(x.n_cohort)})")
            L.append(f"| {e} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["Bold: the 95 % interval excludes 0.", "", "## Fade time [Gyr]", "",
          f"First dt at which the cohort median residual enters the control 16-84 band and stays {FADE_PERSIST} snapshots; "
          "0 = no offset at selection; inf = never.", "",
          "| epoch | " + " | ".join(Q_PLAIN[k] for k in RESID_Q) + " |", "|---|" + "---|" * len(RESID_Q)]
    for e in EPOCHS:
        L.append(f"| {e} | " + " | ".join("inf" if not np.isfinite(R['fade'][e][k]) else f"{R['fade'][e][k]:.2f}"
                                          for k in RESID_Q) + " |")
    L += ["", "## Fate", "", "| epoch | dt [Gyr] | quiescent among surviving (cohort / control median) | merged | lost |",
          "|---|---|---|---|---|"]
    for e in EPOCHS:
        ts, rs = t_sel(T, e)
        for dt in DT_GYR[1:] + ("z=0",):
            r = len(T["snaps"]) - 1 if dt == "z=0" else int(np.argmin(np.abs(T["t_gyr"] - (ts + dt))))
            if dt != "z=0" and T["t_gyr"][r] < ts + dt - 0.3:
                continue
            s = S[e]
            f = lambda nm: f"{s[f'{nm}_cohort'][0, r]:.2f} / {np.nanmedian(s[f'{nm}_control'][:, r]) if len(s[f'{nm}_control']) else np.nan:.2f}"  # noqa: E731
            L.append(f"| {e} | {dt} | {f('fq')} | {f('fmerge')} | {f('flost')} |")
    L.append("")
    return "\n".join(L)


# ─────────────────────────────────────────────────────────────────────────────
# figure
# ─────────────────────────────────────────────────────────────────────────────

CM = 1 / 2.54
COH_COL = "#D55E00"
CTRL_COL = "#b0b0b0"


def fig(R, root, usetex):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator, MaxNLocator
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from omega_feasibility import make_statement_figure as V1
    T, S = R["T"], R["S"]
    t, z = T["t_gyr"], T["z"]
    eps = list(EPOCHS)
    rows = ["fq"] + FIG_Q
    outdir = os.path.join(cd(root), "figures"); os.makedirs(outdir, exist_ok=True)
    ylab = {"fq": r"$f_{\rm quiescent}$", **Q_TEX}
    with plt.rc_context(V1.rc(usetex)):
        f = plt.figure(figsize=(16.0 * CM, 17.0 * CM), layout="constrained")
        f.get_layout_engine().set(w_pad=1 / 25.4, h_pad=1 / 25.4, wspace=0.0, hspace=0.0)
        axs = f.subplots(len(rows), len(eps), sharey="row", sharex="col")
        for j, e in enumerate(eps):
            ts, rs = t_sel(T, e)
            t0 = float(t[min(np.where(T["snaps"] == s)[0][0] for s in EPOCHS[e])])
            rr = slice(min(np.where(T["snaps"] == s)[0][0] for s in EPOCHS[e]), None)
            for i, q in enumerate(rows):
                ax = axs[i, j]
                if q == "fq":
                    c = S[e]["fq_cohort"][0]; k = S[e]["fq_control"]
                    if len(k):
                        ax.fill_between(t[rr], np.nanpercentile(k, 16, axis=0)[rr], np.nanpercentile(k, 84, axis=0)[rr],
                                        color=CTRL_COL, lw=0, alpha=0.7)
                    ax.plot(t[rr], c[rr], color=COH_COL)
                    ax.set_ylim(0, 1)
                else:
                    s = S[e][q]
                    ax.axhline(0, color="k", lw=0.5, ls=(0, (2, 1.5)))
                    ax.fill_between(t[rr], s["ctrl"][rr, 0], s["ctrl"][rr, 2], color=CTRL_COL, lw=0, alpha=0.7)
                    ax.plot(t[rr], s["ctrl"][rr, 1], color="#7f7f7f", lw=0.7)
                    ax.fill_between(t[rr], s["lo"][rr], s["hi"][rr], color=COH_COL, lw=0, alpha=0.3)
                    ax.plot(t[rr], s["med"][rr], color=COH_COL)
                ax.set_xlim(t0 - 0.05, t[-1])
                ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
                if j == 0:
                    ax.set_ylabel(ylab[q])
                if i == len(rows) - 1:
                    ax.set_xlabel(r"$t$ [Gyr]")
                if i == 0:
                    tw = ax.twiny(); tw.set_xlim(ax.get_xlim())
                    zt = [v for v in (8, 6, 4, 3, 2, 1, 0.5, 0.2, 0) if np.interp(v, z[::-1], t[::-1]) >= t0 - 0.05]
                    zt = zt[::2] if len(zt) > 4 else zt
                    tw.xaxis.set_major_locator(FixedLocator(np.interp(zt, z[::-1], t[::-1])))
                    tw.xaxis.set_minor_locator(NullLocator())
                    tw.set_xticklabels([f"{v:g}" for v in zt])
                    tw.tick_params(axis="x", which="both", direction="in", labelsize=7)
                    tw.set_xlabel(rf"$z$  (selected at $z\approx{EPOCH_LABEL[e]}$)", fontsize=7.5, labelpad=2)
                    ax.tick_params(axis="x", which="both", top=False)
        h = [Line2D([], [], color=COH_COL), Patch(color=CTRL_COL)]
        axs[0, 0].legend(h, ["OMEGA-like", "mass-matched control"], loc="upper left", fontsize=6.5)
        axs[-1, 0].text(0.04, 0.06, C.SIMS[R["sim"]], transform=axs[-1, 0].transAxes, fontsize=6.5)
        for ext in ("pdf", "png"):
            p = os.path.join(outdir, f"fig_forward_epochs.{ext}")
            f.savefig(p, dpi=300)
            print(f"  -> {p}", flush=True)
        plt.close(f)


# ─────────────────────────────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", required=True, choices=["bulk", "select", "tracks", "stats", "figure"])
    ap.add_argument("--root", default=C.REPO)
    ap.add_argument("--path-prefix", default="")
    ap.add_argument("--sims", nargs="+", default=["cis25"])
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    a = ap.parse_args(argv)
    if a.path_prefix:
        os.environ["OMEGA_PATH_PREFIX"] = a.path_prefix    # build_catalogue.simulation (particles_snapshot) uses it
    rng = np.random.default_rng(C.SEED)
    for sim in a.sims:
        if "bulk" in a.stage:
            bulk(a.root, a.path_prefix, sim, a.ntasks, a.task)
        if "select" in a.stage:
            select(a.root, sim, rng)
        if "tracks" in a.stage:
            tracks(a.root, sim)
        if "stats" in a.stage or "figure" in a.stage:
            R = compute(a.root, sim, rng)
            if "stats" in a.stage:
                save_csv(R["tab"], os.path.join(cd(a.root), f"forward_epochs_{sim}_residuals.csv"))
                p = os.path.join(cd(a.root), "forward_epochs.md")
                save_text(p, write_md(R, a.root))
                print(f"  -> {p}", flush=True)
            if "figure" in a.stage:
                from omega_feasibility import make_statement_figure as V1
                fig(R, a.root, V1.tex_ok())


if __name__ == "__main__":
    main()
