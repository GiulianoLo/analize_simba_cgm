"""forward_cohorts: OMEGA-like galaxies selected at z~6-8, followed forward, classified at every snapshot.

The v2 tracks (make_statement_figure_v2) are grouped by the fate at z~0.4, i.e. they condition on survival to a
quiescent descendant. Here the selection is made at z_sel and the galaxies are followed forward by the main
descendant; the state of every member is recorded at every snapshot (mutually exclusive, fractions sum to 1).

Cohorts (selected at the z~8/7/6 snapshots 026/030/036; existing code untouched, only imported):
    omega    the OMEGA parameter-space box: star-forming centrals inside [min - k err, max + k err] (BOX_K = 2) of the
             nine OMEGA galaxies, pooled over z~6-8, in log M*, log SFR10, 12+log(O/H) (true SFR-weighted gas) and
             log N/O (true SFR-weighted gas + NO_CAL, the OMEGA - SIMBA N/O offset at fixed O/H of fig v1 panel b;
             OMEGA's N/O upper limits only raise the upper edge). Pool: centrals, >= 30 stars, sSFR >= 0.2/t_H
    control  N_CTRL mass-matched draws from the same pool (omega members excluded), per member the same snapshot
             and |d log M*| < 0.1 dex (widened to 0.2, 0.3 when empty), without replacement within a draw
    all      the whole pool
    knn      reference only: the K_MATCH-nearest set of forward.py (omega_matches.csv)
    massive  (cis100 only) pool members with log M* >= MASSIVE_LOGM: the resolved massive end at z~6-8

States (codes): 0 star-forming (sSFR >= SF_FACTOR / t_H), 1 quiescent dispersion-dominated (kappa_rot(*) <= KAPPA_DISK),
2 quiescent disky (kappa_rot(*) > KAPPA_DISK; caesar rotation.stellar_kappa_rot, the starburst_vs_aging Part 9 convention,
a fixed cut at every snapshot), 3 quiescent unclassified (< N_CLASS star particles), 4 merged (second progenitor
of a galaxy at the next snapshot, absorbing), 5 lost (neither main nor second progenitor of anything, absorbing).

Stages:
    select     cohorts                         -> output/<sim>/omega_feasibility/forward_cohorts_members.csv (+ _ctrl.npy, _box.json)
    walk       main-descendant walk 026 -> 151, catalogue columns only     -> forward_cohorts_tracks.npz
    particles  (cluster, SLURM array) SFR10/SFR100 from star ages, true O/H, C/O, N/O of the members' gas, per snapshot
                                               -> forward_cohorts_particles/snap_NNN.npz
    collect    the per-snapshot particle files -> forward_cohorts_particles.npz
    stats      -> output/omega_feasibility/forward_cohorts.md (+ forward_cohorts_<sim>_quantities.csv, _fractions.csv)
    figure     -> output/omega_feasibility/figures/fig_forward_cohorts.{pdf,png}, fig_forward_cohorts_ism.{pdf,png}

    python -m omega_feasibility.forward_cohorts --stage select walk stats figure --root <repo> --path-prefix <mount>
    sbatch omega_feasibility/submit_forward_cohorts.sh           # walk cis100 + particles cis25 on the cluster

--root: the repository copy holding output/ and config/ (e.g. the gvfs mount of the cluster repo).
--path-prefix: prepended to the catalogue paths of config/simulations.json (e.g. the gvfs mount of /mnt/home's host).
"""
import argparse
import json
import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")   # login nodes: NFS without locks (errno 37); all reads here
import shutil
import sys
import tempfile
import time

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omega_feasibility import config as C  # noqa: E402
from omega_feasibility.make_statement_figure_v2 import sim_paths, alma_load, HE_FACTOR  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# knobs
# ─────────────────────────────────────────────────────────────────────────────
SEL_SNAPS = dict(C.HIGHZ_SNAPS)        # z target -> selection snapshot (026 / 030 / 036)
SNAP_END = C.FORWARD_SNAP_MAX          # walk to z = 0
SNAP_Z04 = C.LOWZ_SNAP                 # 129, z = 0.406: figures and the "z~0.4" statistics stop here
N_STAR_POOL = C.N_STAR_MIN             # 30 star particles
SF_FACTOR, SF_FACTOR_CHECK = 0.2, 0.1  # star-forming: sSFR >= SF_FACTOR / t_H
BOX_K = 2.0                            # box edges: OMEGA min - BOX_K err, max + BOX_K err (user, 2026-11-19)
BOX_ERR_FLOOR = C.MATCH_ERR_FLOOR      # 0.1 dex
NO_CAL = 0.33                          # dex added to SIMBA's true N/O: OMEGA - SIMBA at fixed O/H (fig v1 panel b)
N_CTRL = 20
CTRL_DM = (0.1, 0.2, 0.3)              # dex: mass-matching tolerance, widened in this order
N_CLASS, N_CLASS_CHECK = 100, 50       # star particles for a meaningful kappa_rot(*) (isotropic noise ~0.385/sqrt(N): 0.04 at 100)
KAPPA_DISK = 0.5                       # "disky" = kappa_rot(*) above this (starburst_vs_aging P9_KSTAR; user, 2026-11-19)
KAPPA_ALT = (0.45, 0.40)               # checks (P9_KALT)
EPS_CKPC_H = {"cis25": 0.25, "cis100": 0.5}   # minimum Plummer-equivalent softening (Dave+19), comoving kpc/h
R20_MIN_EPS = 2.8                      # r20 >= 2.8 eps: forces Newtonian (cubic spline); caesar radii are kpccm
C_NMIN, C_WIN_MAX = 30, 25             # per-snapshot C median: >= C_NMIN galaxies, window grown to +-C_WIN_MAX snapshots
DT_GYR = (0.5, 1.0, 2.0, 4.0)
MASSIVE_LOGM = 9.5
NMIN_TRACK = 5                         # medians drawn / tabulated where a state holds >= this many members
N_BOOT = C.N_BOOT
FLOOR = {"f_h2": 10 ** -4.0, "f_dust": 10 ** -9.5}

STATES = ["sf", "qc", "qd", "qu", "merged", "lost"]
S_LABEL = {"sf": "star-forming", "qc": "quiescent dispersion-dom.", "qd": "quiescent disky", "qu": "quiescent unclassified",
           "merged": "merged", "lost": "lost"}
NOT_STARTED = -1

WALK_COLS = {  # our name -> galaxy_data path
    "mstar": "dicts/masses.stellar", "sfr": "sfr", "sfr_100": "sfr_100", "mh2": "dicts/masses.H2",
    "mhi": "dicts/masses.HI", "mdust": "dicts/masses.dust", "mgas": "dicts/masses.gas",
    "z_sfr": "dicts/metallicities.sfr_weighted", "nstar": "nstar", "central": "central",
    "r20": "dicts/radii.stellar_r20", "r80": "dicts/radii.stellar_r80",
    "kappa_star": "dicts/rotation.stellar_kappa_rot",
}
PART_Q = ["sfr10", "sfr100", "n_sfgas", "oh12_sfr", "logCO_sfr", "logNO_sfr", "oh12_mw", "logCO_mw", "logNO_mw"]
QUANT_LABEL = {
    "log_mstar": "log M*", "ssfr": "sSFR [1/yr]", "burst": "SFR/SFR100 (caesar inst./100 Myr)",
    "burst_p": "SFR10/SFR100 (star ages)", "f_h2": "M_H2/M* (x1.36 He)", "f_dust": "M_dust/M*",
    "dgr_h2": "M_dust/M_H2 (x1.36, ALMA convention)", "dgr_cold": "M_dust/(M_HI+M_H2) (x1.36)",
    "oh12": "12+log(O/H) (Z-scaled, caesar)", "oh12_p": "12+log(O/H) true", "logCO_p": "log C/O true",
    "logNO_p": "log N/O true",
}


# ─────────────────────────────────────────────────────────────────────────────
# small helpers
# ─────────────────────────────────────────────────────────────────────────────

def od(root, sim):
    d = os.path.join(root, "output", sim, "omega_feasibility")
    os.makedirs(d, exist_ok=True)
    return d


def cd(root):
    d = os.path.join(root, "output", "omega_feasibility")
    os.makedirs(d, exist_ok=True)
    return d


def _copy_in(tmp, path):
    shutil.copyfile(tmp, path + ".partial"); os.replace(path + ".partial", path); os.remove(tmp)


def save_npz(path, **arrs):
    """Compressed npz via a local temp file (gvfs refuses some flush patterns)."""
    fd, tmp = tempfile.mkstemp(suffix=".npz"); os.close(fd)
    np.savez_compressed(tmp, **arrs)
    _copy_in(tmp, path)


def save_text(path, text):
    fd, tmp = tempfile.mkstemp(suffix=os.path.splitext(path)[1]); os.close(fd)
    with open(tmp, "w") as f:
        f.write(text)
    _copy_in(tmp, path)


def save_csv(df, path):
    fd, tmp = tempfile.mkstemp(suffix=".csv"); os.close(fd)
    df.to_csv(tmp, index=False)
    _copy_in(tmp, path)


def cosmology(attrs):
    from astropy.cosmology import FlatLambdaCDM
    h = float(attrs["hubble_constant"])
    return FlatLambdaCDM(H0=100 * h, Om0=float(attrs["omega_matter"]), Ob0=float(attrs["omega_baryon"])), h


def wilson(k, n, z=1.0):
    """Wilson score interval (z = 1: 68 %)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(all="ignore"):
        p = k / n
        den = 1 + z ** 2 / n
        c = (p + z ** 2 / (2 * n)) / den
        h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return p, c - h, c + h


def pctl(v, q=(16, 50, 84)):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return np.percentile(v, q) if len(v) else np.full(len(q), np.nan)


# ─────────────────────────────────────────────────────────────────────────────
# select
# ─────────────────────────────────────────────────────────────────────────────

def _tH_of_snap(root, prefix, sim, snaps):
    cat = sim_paths(root, sim, prefix)
    out = {}
    for sn in snaps:
        with h5py.File(cat(sn), "r") as f:
            a = f["simulation_attributes"].attrs
            cosmo, _ = cosmology(a)
            out[sn] = cosmo.age(float(a["redshift"])).value * 1e9
    return out


def omega_box(obs, k=BOX_K):
    """Edges of the OMEGA box: min - k err, max + k err over the nine galaxies (errors floored)."""
    o = obs.copy()
    lim = o["logNO_limit"].fillna("").astype(str).str.strip() != ""
    dims = {"log_mstar": "logMstar", "lsfr10": "logSFR_Ha", "oh12_sfr": "OH12_direct", "logNO_cal": "logNO"}
    box = {}
    for s, c in dims.items():
        src = o[~lim] if c == "logNO" else o
        src = src[np.isfinite(src[c])]
        em = src[f"{c}_errm"].fillna(BOX_ERR_FLOOR).clip(lower=BOX_ERR_FLOOR)
        ep = src[f"{c}_errp"].fillna(BOX_ERR_FLOOR).clip(lower=BOX_ERR_FLOOR)
        lo, hi = float((src[c] - k * em).min()), float((src[c] + k * ep).max())
        if c == "logNO" and lim.any():
            hi = max(hi, float(o.loc[lim, "logNO"].max()))
        box[s] = (lo, hi)
    return box


def select(root, prefix, sim, rng):
    d = od(root, sim)
    hz = pd.read_csv(os.path.join(d, "omega_highz.csv"))
    obs = pd.read_csv(os.path.join(root, os.path.basename(C.OBS_CSV)))
    tH = _tH_of_snap(root, prefix, sim, sorted(SEL_SNAPS.values()))
    hz = hz[hz.snap.isin(list(SEL_SNAPS.values()))].copy()
    hz["tH"] = hz.snap.map(tH)
    with np.errstate(all="ignore"):
        hz["lsfr10"] = np.log10(hz.sfr10.where(hz.sfr10 > 0))
        hz["ssfr_th"] = hz.sfr / hz.mstar * hz.tH
    hz["logNO_cal"] = hz.logNO_sfr + NO_CAL
    pool = hz[hz.central.astype(bool) & (hz.nstar >= N_STAR_POOL) & (hz.ssfr_th >= SF_FACTOR)].copy()
    box = omega_box(obs)
    inb = np.ones(len(pool), bool)
    for s, (lo, hi) in box.items():
        inb &= (pool[s] >= lo).to_numpy() & (pool[s] <= hi).to_numpy()
    pool["in_omega"] = inb
    mp = os.path.join(d, "omega_matches.csv")
    if os.path.exists(mp):
        m = pd.read_csv(mp)
        knn = set(zip(m.zt.astype(int), m.galaxy_id.astype(int)))
        pool["in_knn"] = [(int(z), int(g)) in knn for z, g in zip(pool.z_target, pool.galaxy_id)]
    else:
        pool["in_knn"] = False
    pool["in_massive"] = pool.log_mstar >= MASSIVE_LOGM
    pool = pool.sort_values(["snap", "galaxy_id"]).reset_index(drop=True)
    # control draws: indices into pool rows
    om = np.where(pool.in_omega)[0]
    ctrl = np.full((N_CTRL, len(om)), -1, int)
    dm_used = np.full((N_CTRL, len(om)), np.nan)
    for k in range(N_CTRL):
        taken = set()
        for j, i in enumerate(rng.permutation(om)):
            jj = int(np.where(om == i)[0][0])
            cand = np.where((pool.snap == pool.snap[i]) & ~pool.in_omega)[0]
            dmc = np.abs(pool.log_mstar.to_numpy()[cand] - pool.log_mstar[i])
            x = None
            # 1) unused within the tolerances; 2) reuse allowed (the top of the mass range has few non-box centrals);
            # 3) the nearest in M* (any distance). The md reports the unique galaxies and |dlogM*|.
            for reuse in (False, True):
                for tol in CTRL_DM:
                    c = [int(y) for y, dd in zip(cand, dmc) if dd < tol and (reuse or y not in taken)]
                    if c:
                        x = int(rng.choice(c)); break
                if x is not None:
                    break
            if x is None and len(cand):
                x = int(cand[np.argmin(dmc)])
            if x is not None:
                ctrl[k, jj] = x; taken.add(x)
                dm_used[k, jj] = pool.log_mstar[x] - pool.log_mstar[i]
    keep = ["sim", "run", "snap", "z_target", "z", "galaxy_id", "log_mstar", "lsfr10", "oh12_sfr", "logNO_sfr",
            "logNO_cal", "logCO_sfr", "nstar", "n_young10", "ssfr_th", "in_omega", "in_knn", "in_massive"]
    save_csv(pool[keep], os.path.join(d, "forward_cohorts_members.csv"))
    fd_, tmp = tempfile.mkstemp(suffix=".npy"); os.close(fd_)
    np.save(tmp, ctrl); _copy_in(tmp, os.path.join(d, "forward_cohorts_ctrl.npy"))
    info = dict(box={k: list(v) for k, v in box.items()}, box_k=BOX_K, no_cal=NO_CAL, n_ctrl=N_CTRL,
                ctrl_unmatched=int((ctrl < 0).sum()), ctrl_dlogm_abs_median=float(np.nanmedian(np.abs(dm_used))),
                ctrl_dlogm_abs_max=float(np.nanmax(np.abs(dm_used))) if np.isfinite(dm_used).any() else None,
                ctrl_dlogm_mean=float(np.nanmean(dm_used)),
                ctrl_frac_over_0p1=float(np.nanmean(np.abs(dm_used) >= 0.1)),
                ctrl_unique_per_draw=float(np.mean([len(np.unique(c[c >= 0])) for c in ctrl])),
                ctrl_unique_total=int(len(np.unique(ctrl[ctrl >= 0]))),
                nonbox_pool_above_8p8={int(z): int(((pool.z_target == z) & ~pool.in_omega & (pool.log_mstar > 8.8)).sum())
                                       for z in SEL_SNAPS},
                box_above_8p8={int(z): int(((pool.z_target == z) & pool.in_omega & (pool.log_mstar > 8.8)).sum())
                               for z in SEL_SNAPS})
    save_text(os.path.join(d, "forward_cohorts_box.json"), json.dumps(info, indent=1))
    tab = pool.groupby("z_target").agg(all=("galaxy_id", "size"), omega=("in_omega", "sum"), knn=("in_knn", "sum"),
                                       massive=("in_massive", "sum"))
    print(f"== {sim} cohorts (pool: central, >= {N_STAR_POOL} stars, sSFR >= {SF_FACTOR}/t_H)\n{tab}\n"
          f"   box {json.dumps(info['box'])}\n   control: {N_CTRL} draws, unmatched {info['ctrl_unmatched']}, "
          f"median |dlogM| {info['ctrl_dlogm_abs_median']:.3f}", flush=True)
    return pool, ctrl


def load_members(root, sim):
    d = od(root, sim)
    mem = pd.read_csv(os.path.join(d, "forward_cohorts_members.csv"))
    ctrl = np.load(os.path.join(d, "forward_cohorts_ctrl.npy"))
    return mem, ctrl


# ─────────────────────────────────────────────────────────────────────────────
# walk
# ─────────────────────────────────────────────────────────────────────────────

def read_snapshot(path, side):
    """Catalogue columns, attributes and the progenitor links (catalogue tree_data or the progen_links sidecar)."""
    with h5py.File(path, "r") as f:
        g = f["galaxy_data"]
        n = len(g["sfr"])
        cols = {k: (g[v][:].astype(float) if v in g else np.full(n, np.nan)) for k, v in WALK_COLS.items()}
        attrs = dict(f["simulation_attributes"].attrs)
        prog = f["tree_data/progen_galaxy_star"][:] if "tree_data/progen_galaxy_star" in f else None
    if prog is None and os.path.exists(side):
        with h5py.File(side, "r") as f:
            prog = f["tree_data/progen_galaxy_star"][:]
    if prog is not None:
        prog = np.asarray(prog, np.int64)
        prog = prog[:, None] if prog.ndim == 1 else prog
    return cols, attrs, prog


def _first_by_mass(link, mstar, nprev):
    """For every galaxy index at the previous snapshot, the most massive galaxy now that lists it in ``link``."""
    out = np.full(nprev, -1, np.int64)
    o = np.argsort(mstar)[::-1]
    o = o[(link[o] >= 0) & (link[o] < nprev)]
    uq, first = np.unique(link[o], return_index=True)
    out[uq] = o[first]
    return out


def snapshot_path(root, sim, prefix):
    cfg = json.load(open(os.path.join(root, "config", "simulations.json")))["simulations"][sim]
    run = C.SIMS[sim]
    return lambda snap: prefix + os.path.join(cfg["data_dir"], f"snap_{run}_{int(snap):03d}.hdf5")


def galaxy_star_ids(cat_path, snap_path):
    """ParticleIDs of every star particle in a galaxy (sorted) + the owning galaxy index; n galaxies."""
    with h5py.File(cat_path, "r") as f:
        g = f["galaxy_data"]
        s, e, fl = g["slist_start"][:].astype(np.int64), g["slist_end"][:].astype(np.int64), g["lists/slist"][:].astype(np.int64)
    own = np.repeat(np.arange(len(s)), e - s)
    pos = np.concatenate([np.arange(a, b) for a, b in zip(s, e)]) if (e - s).sum() else np.empty(0, np.int64)
    with h5py.File(snap_path, "r") as f:
        ids = f["PartType4/ParticleIDs"][:]
    gi = ids[fl[pos]]
    o = np.argsort(gi)
    return gi[o], own[o], len(s)


def starid_links(prev, cur):
    """One step from star-particle IDs. prev / cur = (sorted ids, owner, n galaxies).
    Returns desc (n_prev: the galaxy now holding most of its stars, -1 none), main (n_cur: largest contributor),
    second (n_cur: second-largest contributor), desc_frac (n_prev: fraction of its stars in desc)."""
    i0, o0, n0 = prev
    i1, o1, n1 = cur
    p = np.searchsorted(i0, i1); p = np.minimum(p, max(len(i0) - 1, 0))
    hit = (i0[p] == i1) if len(i0) else np.zeros(len(i1), bool)
    a, b = o1[hit], o0[p[hit]]                      # (current galaxy, previous galaxy) per shared star
    key, cnt = np.unique(a * n0 + b, return_counts=True)
    ka, kb = key // n0, key % n0
    main = np.full(n1, -1, np.int64); second = np.full(n1, -1, np.int64)
    o = np.lexsort((-cnt, ka))                      # per current galaxy, contributions in descending order
    ka_o, kb_o = ka[o], kb[o]
    first = np.r_[True, ka_o[1:] != ka_o[:-1]]
    main[ka_o[first]] = kb_o[first]
    sec = np.r_[False, (~first[1:]) & first[:-1]]   # the entry right after each first
    second[ka_o[sec]] = kb_o[sec]
    desc = np.full(n0, -1, np.int64); dfrac = np.zeros(n0)
    o = np.lexsort((-cnt, kb))
    kb_o, ka_o, c_o = kb[o], ka[o], cnt[o]
    first = np.r_[True, kb_o[1:] != kb_o[:-1]]
    desc[kb_o[first]] = ka_o[first]
    nst0 = np.bincount(o0, minlength=n0)
    dfrac[kb_o[first]] = c_o[first] / np.maximum(nst0[kb_o[first]], 1)
    return desc, main, second, dfrac


def _retry(fn, *a, tries=8, wait=30):
    """Mount hiccups (gvfs: EIO / EACCES for a minute or two) are retried before giving up."""
    for k in range(tries):
        try:
            return fn(*a)
        except OSError as e:
            if k == tries - 1:
                raise
            print(f"  read failed ({e.__class__.__name__}: {str(e)[:120]}), retry {k + 1}/{tries - 1} in {wait} s",
                  flush=True)
            time.sleep(wait)


CKPT_EVERY = 5
WALK_STATE = ["prev_ids", "agree_n", "agree_ok", "data", "gid", "status", "merge_host", "merge_snap", "merge_host_mstar",
              "merge_last_mstar", "zz", "tt", "tH", "hh", "q_rows", "q_C", "q_n", "q_r20ok", "q_ssfr", "z04", "idx",
              "alive", "dead", "nprev", "two_links"]


def walk(root, prefix, sim, links="starid"):
    """links = "starid": descendants from star-particle IDs (default; the m25 sidecars break ~6 % of satellite
    links per step, checked 2026-11-19); "catalogue": the catalogue / sidecar tree_data, as forward.py."""
    mem, _ = load_members(root, sim)
    d = od(root, sim)
    cat = sim_paths(root, sim, prefix)
    snp = snapshot_path(root, sim, prefix)
    side_dir = os.path.join(root, "output", sim, "progen_links")
    prev_ids = None
    agree_n = agree_ok = 0
    a_snap, a_id = mem.snap.to_numpy(int), mem.galaxy_id.to_numpy(int)
    snaps = np.arange(a_snap.min(), SNAP_END + 1)
    n, ns = len(mem), len(snaps)
    data = {k: np.full((ns, n), np.nan, np.float32) for k in WALK_COLS}
    gid = np.full((ns, n), -1, np.int32)
    status = np.full((ns, n), NOT_STARTED, np.int8)
    merge_host = np.full(n, -1, np.int64); merge_snap = np.full(n, -1, np.int64)
    merge_host_mstar = np.full(n, np.nan); merge_last_mstar = np.full(n, np.nan)
    zz, tt, tH, hh = (np.full(ns, np.nan) for _ in range(4))
    q_rows, q_C, q_n, q_r20ok, q_ssfr = [], [], [], [], []
    z04 = None
    idx = np.full(n, -1, np.int64)
    alive = np.zeros(n, bool)
    dead = np.zeros(n, np.int8)       # 0 never ended, 4 merged, 5 lost
    nprev, two_links = None, True
    # checkpoint / resume (a walk over the mount takes ~1.5 h)
    import pickle
    ck = os.path.join(d, f"forward_cohorts_walk_ckpt_{links}.pkl")
    r_start = 0
    if os.path.exists(ck):
        with open(ck, "rb") as f:
            S = pickle.load(f)
        if S["n"] == n and S["links"] == links and S["ns"] == ns:
            r_start = S["r"] + 1
            (prev_ids, agree_n, agree_ok, data, gid, status, merge_host, merge_snap, merge_host_mstar, merge_last_mstar,
             zz, tt, tH, hh, q_rows, q_C, q_n, q_r20ok, q_ssfr, z04, idx, alive, dead, nprev, two_links) = \
                [S[k] for k in WALK_STATE]
            print(f"  [{sim}] resuming the walk after snap {snaps[S['r']]:03d}", flush=True)
    t0 = time.time()
    for r, sn in enumerate(snaps):
        if r < r_start:
            continue
        path = cat(sn)
        cols, attrs, prog = _retry(read_snapshot, path, os.path.join(side_dir, os.path.basename(path)))
        cosmo, h = cosmology(attrs)
        zz[r] = float(attrs["redshift"]); tt[r] = cosmo.age(zz[r]).value; tH[r] = tt[r] * 1e9; hh[r] = h
        ms = cols["mstar"]
        if links == "starid":
            cur_ids = _retry(galaxy_star_ids, path, snp(sn))
        if r > 0 and alive.any() and links == "starid":
            desc, main_, second_, _ = starid_links(prev_ids, cur_ids)
            j = np.where(alive)[0]
            dj = desc[idx[j]]
            cont = (dj >= 0) & (main_[np.maximum(dj, 0)] == idx[j])
            mg = (dj >= 0) & ~cont
            # agreement of the catalogue / sidecar main link with the star-ID one, for the members' continuations
            if prog is not None:
                pc = prog[:, 0]
                cs = np.zeros(len(j), bool)
                ok_d = dj >= 0
                cs[ok_d] = pc[dj[ok_d]] == idx[j][ok_d]
                agree_n += int(cont.sum()); agree_ok += int((cs & cont).sum())
            idx[j[cont]] = dj[cont]
            ended = j[~cont]
            dead[j[mg]] = 4; dead[j[~cont & ~mg]] = 5
            merge_snap[ended] = sn
            merge_host[j[mg]] = dj[mg]
            merge_host_mstar[j[mg]] = ms[dj[mg]]
            merge_last_mstar[ended] = data["mstar"][r - 1, ended]
            alive[ended] = False
        elif r > 0 and alive.any():
            if prog is None:
                print(f"  [{sim}] no progenitor links into snap {sn}: alive branches -> lost", flush=True)
                desc = np.full(nprev, -1); host = np.full(nprev, -1)
            else:
                desc = _first_by_mass(prog[:, 0], ms, nprev)
                if prog.shape[1] > 1:
                    host = _first_by_mass(prog[:, 1], ms, nprev)
                else:
                    host = np.full(nprev, -1); two_links = False
            j = np.where(alive)[0]
            dj = desc[idx[j]]
            cont = dj >= 0
            idx[j[cont]] = dj[cont]
            ended = j[~cont]
            hj = host[idx[ended]]
            mg = hj >= 0 if two_links else np.ones(len(ended), bool)
            dead[ended[mg]] = 4; dead[ended[~mg]] = 5
            merge_snap[ended] = sn
            merge_host[ended[mg]] = hj[mg]
            merge_host_mstar[ended[mg]] = ms[hj[mg]]
            merge_last_mstar[ended] = data["mstar"][r - 1, ended]
            alive[ended] = False
        new = a_snap == sn
        idx[new] = a_id[new]; alive[new] = True
        ii = idx[alive]
        for k in WALK_COLS:
            data[k][r, alive] = cols[k][ii]
        gid[r, alive] = ii
        status[r, alive] = 0
        status[r, dead == 4] = 4; status[r, dead == 5] = 5
        # every quiescent central of the snapshot (the C split) and the z~0.4 table (selection-matched comparison)
        with np.errstate(all="ignore"):
            ssfr_th = cols["sfr"] / ms * tH[r]
            Cc = cols["r80"] / cols["r20"]
        eps = EPS_CKPC_H[sim] / h
        qm = (cols["central"] > 0) & (ms > 0) & ~(ssfr_th >= SF_FACTOR) & (cols["nstar"] >= N_CLASS_CHECK)
        q_rows.append(np.full(qm.sum(), r)); q_C.append(Cc[qm]); q_n.append(cols["nstar"][qm])
        q_r20ok.append(cols["r20"][qm] >= R20_MIN_EPS * eps); q_ssfr.append(ssfr_th[qm])
        if sn == SNAP_Z04:
            cm = (cols["central"] > 0) & (cols["nstar"] >= N_STAR_POOL)
            z04 = {f"z04_{k}": cols[k][cm] for k in ("mstar", "sfr", "mh2", "mdust", "nstar", "r20", "r80")}
            z04["z04_ssfr_th"] = ssfr_th[cm]
        nprev = len(ms)
        if links == "starid":
            prev_ids = cur_ids
        if r % 10 == 0 or sn == snaps[-1]:
            print(f"  [{sim}] snap {sn:03d} z={zz[r]:.2f}: {alive.sum()}/{n} alive, merged {(dead == 4).sum()}, "
                  f"lost {(dead == 5).sum()}  {time.time() - t0:.0f} s", flush=True)
        if r % CKPT_EVERY == CKPT_EVERY - 1 and sn != snaps[-1]:
            loc = locals()
            S = {k: loc[k] for k in WALK_STATE}
            S.update(n=n, ns=ns, links=links, r=r)
            fd_, tmp = tempfile.mkstemp(suffix=".pkl"); os.close(fd_)
            with open(tmp, "wb") as f:
                pickle.dump(S, f, protocol=4)
            _copy_in(tmp, ck)
    path = os.path.join(d, "forward_cohorts_tracks.npz")
    if links == "starid" and agree_n:
        print(f"  [{sim}] catalogue/sidecar main link agrees with the star-ID continuation in {agree_ok}/{agree_n} "
              f"member steps ({agree_ok / agree_n:.4f})", flush=True)
    save_npz(path, snaps=snaps, z=zz, t_gyr=tt, tH=tH, h=hh, status=status, gid=gid, two_links=two_links,
             links=links, link_agree=np.array([agree_ok, agree_n]),
             merge_host=merge_host, merge_snap=merge_snap, merge_host_mstar=merge_host_mstar,
             merge_last_mstar=merge_last_mstar,
             q_row=np.concatenate(q_rows), q_C=np.concatenate(q_C), q_nstar=np.concatenate(q_n),
             q_r20ok=np.concatenate(q_r20ok), q_ssfr_th=np.concatenate(q_ssfr),
             **{f"d_{k}": v for k, v in data.items()}, **(z04 or {}))
    print(f"  -> {path}", flush=True)
    if os.path.exists(ck):
        os.remove(ck)


def load_tracks(root, sim):
    T = dict(np.load(os.path.join(od(root, sim), "forward_cohorts_tracks.npz")))
    T["sim"] = sim
    pp = os.path.join(od(root, sim), "forward_cohorts_particles.npz")
    if os.path.exists(pp):
        P = dict(np.load(pp))
        for k in PART_Q:
            T[f"p_{k}"] = P[k]
    return T


# ─────────────────────────────────────────────────────────────────────────────
# particles (cluster): SFR10 / SFR100 and the true gas-phase abundances of the members, per snapshot
# ─────────────────────────────────────────────────────────────────────────────

def particles_snapshot(sim, snap, gids):
    """Per galaxy of ``gids`` (catalogue indices at ``snap``): PART_Q. SFR-weighted = star-forming gas only;
    mass-weighted = every gas particle caesar assigns to the galaxy (quiescent galaxies have no star-forming gas)."""
    from omega_feasibility import build_catalogue as bc
    from simbanator.io.catalogs import make_a_to_t
    s = bc.simulation(sim)
    path = s.get_caesar_file(int(snap))
    with h5py.File(path, "r") as f:
        g = f["galaxy_data"]
        L = {k: (g[f"{k}_start"][:].astype(np.int64), g[f"{k}_end"][:].astype(np.int64), g[f"lists/{k}"][:].astype(np.int64))
             for k in ("slist", "glist")}
    cosmo, z = bc.sim_cosmology(path)
    t_now = cosmo.age(z).value * 1e3
    a_to_t = make_a_to_t(cosmo, a_min=0.01)
    snapf = s.get_snapshot_file(int(snap))
    ng = len(gids)
    out = {k: np.full(ng, np.nan) for k in PART_Q}
    st, en, fl = L["slist"]
    sidx, sown = bc.members(st[gids], en[gids], fl)
    o = np.argsort(sidx); sidx, sown = sidx[o], sown[o]
    with h5py.File(snapf, "r") as f:
        aform = bc.read_rows(f["PartType4/StellarFormationTime"], sidx)
        mst = bc.read_rows(f["PartType4/Masses"], sidx).astype(float) * 1e10 / cosmo.h
    age = t_now - a_to_t(aform) * 1e3
    for T_ in (10.0, 100.0):
        y = age < T_
        out[f"sfr{int(T_)}"] = np.bincount(sown[y], weights=mst[y], minlength=ng) / (T_ * 1e6)
    st, en, fl = L["glist"]
    gidx, gown = bc.members(st[gids], en[gids], fl)
    o = np.argsort(gidx); gidx, gown = gidx[o], gown[o]
    mc = list(C.METAL_COLS.values())
    with h5py.File(snapf, "r") as f:
        gsfr = bc.read_rows(f["PartType0/StarFormationRate"], gidx).astype(float)
        met = bc.read_rows(f["PartType0/Metallicity"], gidx, cols=mc).astype(float)
        mg = bc.read_rows(f["PartType0/Masses"], gidx).astype(float) * 1e10 / cosmo.h
    X = {k: met[:, i] for i, k in enumerate(C.METAL_COLS)}
    xh = 1.0 - X["Z"] - X["He"]
    nh, no, nc, nn = (xh / C.ATOMIC_MASS["H"], X["O"] / C.ATOMIC_MASS["O"], X["C"] / C.ATOMIC_MASS["C"],
                      X["N"] / C.ATOMIC_MASS["N"])
    sf = gsfr > 0
    out["n_sfgas"] = np.bincount(gown[sf], minlength=ng).astype(float)
    for tag, w, msk in (("sfr", gsfr, sf), ("mw", mg, np.ones(len(gidx), bool))):
        S = {k: np.bincount(gown[msk], weights=(w * v)[msk], minlength=ng)
             for k, v in (("H", nh), ("O", no), ("C", nc), ("N", nn))}
        with np.errstate(all="ignore"):
            out[f"oh12_{tag}"] = 12 + np.where((S["O"] > 0) & (S["H"] > 0), np.log10(S["O"] / S["H"]), np.nan)
            out[f"logCO_{tag}"] = np.where((S["C"] > 0) & (S["O"] > 0), np.log10(S["C"] / S["O"]), np.nan)
            out[f"logNO_{tag}"] = np.where((S["N"] > 0) & (S["O"] > 0), np.log10(S["N"] / S["O"]), np.nan)
    return out


def particles(root, sim, snaps_todo, last=SNAP_Z04):
    T = load_tracks(root, sim)
    pdir = os.path.join(od(root, sim), "forward_cohorts_particles")
    os.makedirs(pdir, exist_ok=True)
    row = {int(s): i for i, s in enumerate(T["snaps"])}
    for sn in snaps_todo:
        if sn not in row or sn > last:
            continue
        p = os.path.join(pdir, f"snap_{sn:03d}.npz")
        if os.path.exists(p):
            print(f"  [{sim}] snap {sn:03d}: exists, skipped", flush=True)
            continue
        r = row[sn]
        al = np.where(T["status"][r] == 0)[0]
        gids = np.unique(T["gid"][r, al]).astype(np.int64)
        t0 = time.time()
        out = particles_snapshot(sim, sn, gids)
        save_npz(p, gids=gids, **out)
        print(f"  [{sim}] snap {sn:03d}: {len(gids)} galaxies, {time.time() - t0:.0f} s", flush=True)


def collect(root, sim):
    T = load_tracks(root, sim)
    pdir = os.path.join(od(root, sim), "forward_cohorts_particles")
    ns, n = T["status"].shape
    P = {k: np.full((ns, n), np.nan, np.float32) for k in PART_Q}
    got = []
    for r, sn in enumerate(T["snaps"]):
        p = os.path.join(pdir, f"snap_{int(sn):03d}.npz")
        if not os.path.exists(p):
            continue
        q = dict(np.load(p))
        al = np.where(T["status"][r] == 0)[0]
        pos = np.searchsorted(q["gids"], T["gid"][r, al])
        ok = (pos < len(q["gids"])) & (q["gids"][np.minimum(pos, len(q["gids"]) - 1)] == T["gid"][r, al])
        for k in PART_Q:
            P[k][r, al[ok]] = q[k][pos[ok]]
        got.append(int(sn))
    save_npz(os.path.join(od(root, sim), "forward_cohorts_particles.npz"), snaps_done=np.array(got), **P)
    print(f"  [{sim}] particles collected for {len(got)} snapshots ({got[:1]}..{got[-1:]})", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# states
# ─────────────────────────────────────────────────────────────────────────────

def classify(T, sf_factor=SF_FACTOR, n_class=N_CLASS, kcut=KAPPA_DISK):
    """(n_snap, n_member) state codes 0..5, NOT_STARTED before the selection snapshot."""
    st = T["status"]
    alive = st == 0
    ms, sfr = T["d_mstar"].astype(float), T["d_sfr"].astype(float)
    with np.errstate(all="ignore"):
        ssfr_th = sfr / ms * T["tH"][:, None]
    q = alive & ~(ssfr_th >= sf_factor)
    k, ok = shape_arrays(T, n_class)
    code = np.full(st.shape, NOT_STARTED, np.int8)
    code[alive & ~q] = 0
    code[q & ok & (k <= kcut)] = 1
    code[q & ok & (k > kcut)] = 2
    code[q & ~ok] = 3
    code[st == 4] = 4
    code[st == 5] = 5
    return code


VARIANTS = {  # name -> classify kwargs
    "baseline": dict(),
    "sSFR 0.1/t_H": dict(sf_factor=SF_FACTOR_CHECK),
    **{f"kappa* > {kc:g}": dict(kcut=kc) for kc in KAPPA_ALT},
    "N_class 50": dict(n_class=N_CLASS_CHECK),
}


def cohorts(mem, ctrl, sim):
    """name -> list of member-index arrays (one per draw; a single array for a plain cohort)."""
    out = {"omega": [np.where(mem.in_omega)[0]], "control": [c[c >= 0] for c in ctrl],
           "all": [np.arange(len(mem))], "knn": [np.where(mem.in_knn)[0]]}
    if sim == "cis100":
        out["massive"] = [np.where(mem.in_massive)[0]]
    return out


COHORT_LABEL = {"omega": "OMEGA-like (2$\\sigma$ box)", "control": "mass-matched control", "all": "all star-forming",
                "knn": "OMEGA k-NN set (ref.)", "massive": "massive end"}
COHORT_PLAIN = {"omega": "OMEGA-like (2 sigma box)", "control": "mass-matched control (20 draws)",
                "all": "all star-forming centrals", "knn": "k-NN set A (reference)", "massive": "massive end"}


# ─────────────────────────────────────────────────────────────────────────────
# statistics
# ─────────────────────────────────────────────────────────────────────────────

def start_rows(T, mem):
    row = {int(s): i for i, s in enumerate(T["snaps"])}
    return np.array([row[int(s)] for s in mem.snap])


def dt_rows(T, r0, dt):
    """Row nearest t_sel + dt for every member (NaN-safe: -1 beyond the last snapshot)."""
    t = T["t_gyr"]
    tgt = t[r0] + dt
    r = np.abs(t[None, :] - tgt[:, None]).argmin(1)
    r[tgt > t[-1] + 0.05] = -1
    return r


def state_at(code, rows, idx):
    """Codes of members ``idx`` at their own rows."""
    rr = rows[idx]
    v = np.full(len(idx), -9, int)
    ok = rr >= 0
    v[ok] = code[rr[ok], idx[ok]]
    return v


def fractions(v):
    n = np.sum(v >= 0)
    return {s: (int(np.sum(v == k)), int(n)) for k, s in enumerate(STATES)}


def frac_table(code, rows, groups, rng, nboot=N_BOOT):
    """State fractions of every cohort at the given per-member rows + OMEGA - control differences."""
    out = {}
    for name, draws in groups.items():
        if name == "control":
            per = np.array([[fractions(state_at(code, rows, dr))[s][0] / max(fractions(state_at(code, rows, dr))[s][1], 1)
                             for s in STATES] for dr in draws])
            nd = int(np.median([np.sum(state_at(code, rows, dr) >= 0) for dr in draws]))
            f = per.mean(0)
            _, lo, hi = wilson(f * nd, nd)
            out[name] = {s: (f[k], lo[k], hi[k], nd, per[:, k].std()) for k, s in enumerate(STATES)}
        else:
            fr = fractions(state_at(code, rows, draws[0]))
            out[name] = {s: (*wilson(*fr[s]), fr[s][1], np.nan) for s in STATES}
    # differences: OMEGA - control, bootstrap over OMEGA members and over (draw, members)
    om = groups["omega"][0]; ctrl = groups["control"]
    vo = state_at(code, rows, om); vc = [state_at(code, rows, dr) for dr in ctrl]
    vo = vo[vo >= 0]; vc = [v[v >= 0] for v in vc]
    diffs = np.zeros((nboot, len(STATES) + 1))
    for b in range(nboot):
        a = rng.choice(vo, len(vo)); c = vc[rng.integers(len(vc))]; c = rng.choice(c, len(c))
        for k in range(len(STATES)):
            diffs[b, k] = np.mean(a == k) - np.mean(c == k)
        diffs[b, -1] = np.mean(np.isin(a, (1, 2, 3))) - np.mean(np.isin(c, (1, 2, 3)))
    point = [out["omega"][s][0] - out["control"][s][0] for s in STATES]
    point.append(sum(out["omega"][s][0] for s in ("qc", "qd", "qu")) - sum(out["control"][s][0] for s in ("qc", "qd", "qu")))
    out["diff"] = {s: (point[k], *np.percentile(diffs[:, k], [16, 84, 2.5, 97.5])) for k, s in enumerate(STATES + ["q_all"])}
    return out


def first_quench(code, T, r0, idx, r_end, persist=1):
    """Time from selection to the first quiescent snapshot (persist: that many consecutive quiescent snapshots);
    event flag 1 = quenched, 0 = censored (merged / lost / end of window)."""
    t = T["t_gyr"]
    tq, ev = np.full(len(idx), np.nan), np.zeros(len(idx), int)
    for j, m in enumerate(idx):
        s = code[r0[m]:r_end + 1, m]
        qq = np.isin(s, (1, 2, 3)); gone = np.isin(s, (4, 5))
        if persist > 1:
            qq = np.array([qq[i:i + persist].all() and len(qq[i:i + persist]) == persist for i in range(len(qq))])
        iq = np.argmax(qq) if qq.any() else None
        ig = np.argmax(gone) if gone.any() else None
        if iq is not None and (ig is None or iq < ig):
            tq[j], ev[j] = t[r0[m] + iq] - t[r0[m]], 1
        else:
            k = ig if ig is not None else len(s) - 1
            tq[j] = t[r0[m] + k] - t[r0[m]]
    return tq, ev


def km_median(tq, ev):
    o = np.argsort(tq); tq, ev = tq[o], ev[o]
    S, n = 1.0, len(tq)
    for i in range(len(tq)):
        if ev[i]:
            S *= 1 - 1 / (n - i)
            if S <= 0.5:
                return tq[i]
    return np.inf


def cum_incidence(tq, ev, dt):
    return float(np.mean((ev == 1) & (tq <= dt + 1e-9)))


def episodes(code, T, r0, idx, r_end, persist=1):
    """Transitions per member: n quench (SF->Q), n rejuvenation (Q->SF), Gyr in Q, Gyr in SF, Q at z>3 / z>4."""
    t = T["t_gyr"]; z = T["z"]
    dt_row = np.r_[np.diff(t), 0.0]
    out = []
    for m in idx:
        rr = np.arange(r0[m], r_end + 1)
        s = code[rr, m]
        al = s <= 3
        rr, s = rr[al], s[al]
        q = np.isin(s, (1, 2, 3)).astype(int)
        if persist > 1 and len(q) > 2:
            # runs shorter than `persist` take the value of the preceding run
            q2 = q.copy()
            i = 0
            while i < len(q2):
                j = i
                while j < len(q2) and q2[j] == q2[i]:
                    j += 1
                if j - i < persist and i > 0:
                    q2[i:j] = q2[i - 1]
                i = j
            q = q2
        d = np.diff(q)
        out.append(dict(n_quench=int(np.sum(d == 1)), n_rejuv=int(np.sum(d == -1)),
                        t_q=float(np.sum(dt_row[rr] * q)), t_sf=float(np.sum(dt_row[rr] * (1 - q))),
                        q_z3=bool(np.any(q & (z[rr] > 3))), q_z4=bool(np.any(q & (z[rr] > 4))),
                        ever_q=bool(q.any())))
    return pd.DataFrame(out)


def quantities(T, mem):
    """Per-snapshot member quantities (n_snap, n_member)."""
    g = lambda k: T[f"d_{k}"].astype(float)  # noqa: E731
    ms = g("mstar"); mh2 = g("mh2") * HE_FACTOR
    with np.errstate(all="ignore"):
        Q = {"log_mstar": np.log10(ms), "ssfr": g("sfr") / ms,
             "burst": np.where(g("sfr_100") > 0, g("sfr") / g("sfr_100"), np.nan),
             "f_h2": mh2 / ms, "f_dust": g("mdust") / ms,
             "dgr_h2": np.where(mh2 > 0, g("mdust") / mh2, np.nan),
             "dgr_cold": np.where(g("mhi") + g("mh2") > 0, g("mdust") / ((g("mhi") + g("mh2")) * HE_FACTOR), np.nan),
             "oh12": np.where(g("z_sfr") > 0, 8.69 + np.log10(g("z_sfr") / 0.0134), np.nan)}
        if "p_sfr10" in T:
            Q["burst_p"] = np.where(T["p_sfr100"] > 0, T["p_sfr10"] / T["p_sfr100"], np.nan)
            sfg = T["p_n_sfgas"] > 0
            for a in ("oh12", "logCO", "logNO"):
                # SFR-weighted star-forming gas where it exists, else every gas particle of the galaxy (mass-weighted)
                Q[f"{a}_p"] = np.where(sfg, T[f"p_{a}_sfr"], T[f"p_{a}_mw"])
    for k in Q:
        Q[k][T["status"] != 0] = np.nan
    return Q


STATE_GROUPS = {"all": (0, 1, 2, 3), "sf": (0,), "q": (1, 2, 3), "qc": (1,), "qd": (2,), "qu": (3,)}


def quantity_table(Q, code, groups, T):
    rows = []
    for name, draws in groups.items():
        idx = np.concatenate(draws)
        for r in range(len(T["snaps"])):
            c = code[r, idx]
            for sg, codes in STATE_GROUPS.items():
                m = np.isin(c, codes)
                nn = int(m.sum()) / len(draws)
                rec = dict(cohort=name, snap=int(T["snaps"][r]), z=float(T["z"][r]), t_gyr=float(T["t_gyr"][r]),
                           state=sg, n=nn)
                for k, v in Q.items():
                    x = v[r, idx][m]
                    p = pctl(x) if nn >= 1 else np.full(3, np.nan)
                    rec[f"{k}_p16"], rec[f"{k}_p50"], rec[f"{k}_p84"] = p
                    if k == "f_dust":
                        xf = x[np.isfinite(x)]
                        rec["f_dust_zero_frac"] = float(np.mean(xf <= 0)) if len(xf) else np.nan
                rows.append(rec)
    return pd.DataFrame(rows)


def stacked_fractions(code, groups, T):
    """Fraction of started members in each state, per snapshot (control: mean over draws)."""
    out = {}
    for name, draws in groups.items():
        F = []
        for dr in draws:
            c = code[:, dr]
            started = (c != NOT_STARTED).sum(1)
            F.append(np.stack([(c == k).sum(1) / np.maximum(started, 1) for k in range(len(STATES))], 1))
        out[name] = (np.mean(F, 0), (code[:, draws[0]] != NOT_STARTED).sum(1))
    return out


def alma_matched(T, root):
    """SIMBA z~0.41 quiescent centrals (sSFR < 0.2/t_H, >= 30 stars) inside the ALMA sample's M* range."""
    a = pd.read_csv(os.path.join(root, "ALMAC11_sed_ism_modeling_results.csv"))
    lm = np.log10(a["Mstar[Msun]"].to_numpy(float))
    lo, hi = float(np.nanmin(lm)), float(np.nanmax(lm))
    with np.errstate(all="ignore"):
        lms = np.log10(T["z04_mstar"])
        m = (T["z04_ssfr_th"] < SF_FACTOR) & (lms >= lo) & (lms <= hi)
        f_h2 = T["z04_mh2"][m] * HE_FACTOR / T["z04_mstar"][m]
        f_d = T["z04_mdust"][m] / T["z04_mstar"][m]
    return dict(logm_range=(lo, hi), n=int(m.sum()), f_h2=pctl(f_h2), f_dust=pctl(f_d),
                f_dust_zero=float(np.mean(f_d <= 0)) if m.sum() else np.nan)


def boot_ci(stat, a, c_draws, rng, nboot=N_BOOT):
    """Point estimate (OMEGA, control mean over draws, difference) + bootstrap 68 / 95 % of the difference."""
    po = stat(a); pc = np.mean([stat(c) for c in c_draws])
    d = []
    for _ in range(nboot):
        x = rng.choice(a, len(a)); c = c_draws[rng.integers(len(c_draws))]; y = rng.choice(c, len(c))
        d.append(stat(x) - stat(y))
    d = np.array(d); d = d[np.isfinite(d)]
    return po, pc, po - pc, (np.percentile(d, [16, 84, 2.5, 97.5]) if len(d) else np.full(4, np.nan))


def dedup(T, r0, idx):
    """Pooled over z_sel, a branch selected at z~8 and again (as its own descendant) at z~7 or 6 is counted once:
    the earliest selection within the cohort is kept. Repeats at the same snapshot (control reuse) are kept."""
    idx = np.asarray(idx)
    keep = []
    for j in idx[np.argsort(r0[idx], kind="stable")]:
        rj = r0[j]; g = T["gid"][rj, j]
        if not any(r0[i] < rj and T["status"][rj, i] == 0 and T["gid"][rj, i] == g for i in keep):
            keep.append(j)
    return np.array(sorted(keep), int)


def shape_arrays(T, n_class=N_CLASS):
    """kappa_rot(*) and the 'meaningful' mask (>= n_class star particles), every snapshot x member."""
    k = T["d_kappa_star"].astype(float)
    ok = (T["d_nstar"] >= n_class) & np.isfinite(k)
    return k, ok


def quench_rows(code, r0, idx, r_end, persist=1, every=False):
    """Row of the first quenching (first of `persist` consecutive quiescent snapshots, before any merger) per member;
    every=True: all SF -> Q transitions (pairs (member, row))."""
    out = []
    for m in idx:
        s = code[r0[m]:r_end + 1, m]
        alive = s <= 3
        if not alive.all():
            s = s[:np.argmin(alive)]
        q = np.isin(s, (1, 2, 3))
        if persist > 1:
            q = np.array([q[i:i + persist].all() and len(q[i:i + persist]) == persist for i in range(len(q))])
        starts = [i for i in range(1, len(q)) if q[i] and not q[i - 1]]   # selection snapshot is always SF
        if every:
            out += [(m, r0[m] + i) for i in starts]
        else:
            out.append((m, r0[m] + starts[0]) if starts else (m, -1))
    return out


def shape_at(pairs, T, K, ok, kcut=KAPPA_DISK):
    """At each (member, row): class at the row (1 dispersion-dominated, 2 disky, 3 unclassified) and kappa_rot(*)
    there, and the same at the previous snapshot (the last star-forming one)."""
    rec = []
    for m, r in pairs:
        if r < 0:
            continue
        row = dict(member=m, row=r, z=float(T["z"][r]), t=float(T["t_gyr"][r]))
        for tag, rr in (("q", r), ("pre", r - 1)):
            good = bool(ok[rr, m])
            row[f"cls_{tag}"] = (2 if K[rr, m] > kcut else 1) if good else 3
            row[f"k_{tag}"] = float(K[rr, m]) if good else np.nan
        rec.append(row)
    return pd.DataFrame(rec, columns=["member", "row", "z", "t", "cls_q", "k_q", "cls_pre", "k_pre"])


def quench_shape(T, code, G, r0, r_end, rng):
    """Disky or not AT QUENCHING (not at a fixed epoch): per cohort and definition, OMEGA - control."""
    K, ok = shape_arrays(T)
    res = {}
    for persist in (1, 2):
        for every in (False, True):
            key = (persist, "every event" if every else "first quenching")
            per = {nm: [shape_at(quench_rows(code, r0, dr, r_end, persist, every), T, K, ok) for dr in draws]
                   for nm, draws in G.items()}
            out = {}
            for tag in ("q", "pre"):
                cls = {nm: [d[f"cls_{tag}"].to_numpy() for d in v] for nm, v in per.items()}
                lc = {nm: [d[f"k_{tag}"].to_numpy() for d in v] for nm, v in per.items()}
                sel = lambda x: x[np.isin(x, (1, 2))]  # noqa: E731
                share = lambda x: np.mean(x == 2) if len(x) else np.nan  # noqa: E731  (disky share)
                med = lambda x: np.nanmedian(x) if np.isfinite(x).any() else np.nan  # noqa: E731
                row = {}
                for nm in G:
                    c_all = np.concatenate(cls[nm]); l_all = np.concatenate(lc[nm])
                    nd = len(G[nm])
                    k1, n12 = int(np.sum(c_all == 2)) / nd, int(np.sum(np.isin(c_all, (1, 2)))) / nd
                    p, lo, hi = wilson(k1, n12) if n12 > 0 else (np.nan,) * 3
                    row[nm] = dict(n_events=len(c_all) / nd, n_cls=n12, f_uncls=float(np.mean(c_all == 3)) if len(c_all) else np.nan,
                                   share=(p, lo, hi), lc=pctl(l_all))
                row["d_share"] = boot_ci(share, sel(cls["omega"][0]), [sel(x) for x in cls["control"]], rng)
                row["d_lc"] = boot_ci(med, lc["omega"][0], lc["control"], rng)
                row["d_share_all"] = boot_ci(share, sel(cls["omega"][0]), [sel(cls["all"][0])], rng, nboot=1000)
                out[tag] = row
            # by quenching redshift (first quenching, baseline only)
            if persist == 1 and not every:
                zb = {}
                for nm in ("omega", "control", "all"):
                    d = pd.concat(per[nm])
                    nd = len(G[nm])
                    for lab, (z0, z1) in (("z > 2", (2, 99)), ("1 < z < 2", (1, 2)), ("z < 1", (0, 1))):
                        x = d[(d.z > z0) & (d.z <= z1)].cls_q.to_numpy()
                        k, n12 = np.sum(x == 2) / nd, np.sum(np.isin(x, (1, 2))) / nd
                        zb[(nm, lab)] = (k, n12, wilson(k, n12)[0] if n12 > 0 else np.nan)
                out["zbins"] = zb
            res[key] = out
    return res


def compute(root, sim, rng):
    mem, ctrl = load_members(root, sim)
    T = load_tracks(root, sim)
    r0 = start_rows(T, mem)
    G0 = cohorts(mem, ctrl, sim)
    G = {k: [dedup(T, r0, dr) for dr in v] for k, v in G0.items()}
    n_dup = {k: (float(np.mean([len(x) for x in G0[k]])), float(np.mean([len(x) for x in G[k]]))) for k in G}
    row = {int(s): i for i, s in enumerate(T["snaps"])}
    r04, rz0 = row[SNAP_Z04], row[SNAP_END]
    codes = {v: classify(T, **kw) for v, kw in VARIANTS.items()}
    code = codes["baseline"]
    R = dict(sim=sim, mem=mem, T=T, G=G, codes=codes, r0=r0, r04=r04, n_dup=n_dup)
    # state tables at dt and at z~0.4 / z = 0
    eval_rows = {f"dt = {dt:g} Gyr": dt_rows(T, r0, dt) for dt in DT_GYR}
    eval_rows["z = 0.41"] = np.full(len(mem), r04)
    eval_rows["z = 0"] = np.full(len(mem), rz0)
    R["eval_rows"] = eval_rows
    R["tables"] = {v: {k: frac_table(codes[v], rr, G, rng, nboot=N_BOOT if v == "baseline" else 500)
                       for k, rr in eval_rows.items()} for v in codes}
    # time to first quenching (to z~0.41 and to z = 0), Kaplan-Meier median, bootstrap
    R["tq"] = {}
    for horizon, r_end in (("z = 0.41", r04), ("z = 0", rz0)):
        for persist in (1, 2):
            res = {}
            per_group = {}
            for name, draws in G.items():
                per_group[name] = [first_quench(code, T, r0, dr, r_end, persist) for dr in draws]
            for name, lst in per_group.items():
                meds = []
                for _ in range(N_BOOT if name != "all" else 300):
                    tq, ev = lst[rng.integers(len(lst))]
                    i = rng.integers(0, len(tq), len(tq))
                    meds.append(km_median(tq[i], ev[i]))
                meds = np.array(meds)
                pt = np.median([km_median(*x) for x in lst])
                ci = {dt: np.mean([cum_incidence(*x, dt) for x in lst]) for dt in DT_GYR}
                res[name] = dict(median=pt, p16=np.percentile(meds, 16), p84=np.percentile(meds, 84),
                                 p2=np.percentile(meds, 2.5), p97=np.percentile(meds, 97.5),
                                 f_inf=float(np.mean(~np.isfinite(meds))), cif=ci,
                                 n=int(np.median([len(x[0]) for x in lst])),
                                 f_quenched=float(np.mean([x[1].mean() for x in lst])))
            R["tq"][(horizon, persist)] = res
    # transitions
    R["ep"] = {}
    for persist in (1, 2):
        for name, draws in G.items():
            E = pd.concat([episodes(code, T, r0, dr, r04, persist).assign(draw=k) for k, dr in enumerate(draws)])
            R["ep"][(name, persist)] = E
    # disky or not at z~0.41 and z = 0 (reference)
    R["cd"] = {}
    for lab, rr in (("z = 0.41", r04), ("z = 0", rz0)):
        for v in ("baseline", *[f"kappa* > {kc:g}" for kc in KAPPA_ALT], "N_class 50"):
            c = codes[v]
            vo = c[rr, G["omega"][0]]; vcs = [c[rr, dr] for dr in G["control"]]
            sel = lambda x: x[np.isin(x, (1, 2))]  # noqa: E731
            fcomp = lambda x: np.mean(x == 2) if len(x) else np.nan  # noqa: E731  (disky share)
            a1 = boot_ci(fcomp, sel(vo), [sel(x) for x in vcs], rng)
            # among every started member (merged / SF count in the denominator)
            a2 = boot_ci(lambda x: np.mean(x == 1), vo, vcs, rng)
            a3 = boot_ci(lambda x: np.mean(x == 2), vo, vcs, rng)
            R["cd"][(lab, v)] = dict(disky_share=a1, f_qc=a2, f_qd=a3, n_cls_omega=int(len(sel(vo))),
                                     n_cls_ctrl=float(np.mean([len(sel(x)) for x in vcs])),
                                     n_cls_all=int(np.isin(c[rr, G["all"][0]], (1, 2)).sum()),
                                     f_comp_all=float(np.mean(c[rr, G["all"][0]][np.isin(c[rr, G["all"][0]], (1, 2))] == 2)))
    # morphology at the moment of quenching (the headline disky statistic)
    R["qshape"] = quench_shape(T, code, G, r0, rz0, rng)
    R["sim"] = sim
    R["sfh"] = sfh_compute(R, root, rng)
    # quantities
    Q = quantities(T, mem)
    R["Q"] = Q
    R["qtab"] = quantity_table(Q, code, G, T)
    R["stack"] = stacked_fractions(code, G, T)
    R["alma"] = alma_matched(T, root) if "z04_mstar" in T else None
    R["box"] = json.load(open(os.path.join(od(root, sim), "forward_cohorts_box.json")))
    R["lost_total"] = {name: float(np.mean([np.mean(code[-1, dr] == 5) for dr in draws])) for name, draws in G.items()}
    R["merged_total"] = {name: float(np.mean([np.mean(code[r04, dr] == 4) for dr in draws])) for name, draws in G.items()}
    sat = (T["d_central"] == 0) & (T["status"] == 0)
    R["sat_frac_z04"] = {name: float(np.mean([sat[r04, dr].sum() / max((T["status"][r04, dr] == 0).sum(), 1)
                                              for dr in draws])) for name, draws in G.items()}
    return R


# ─────────────────────────────────────────────────────────────────────────────
# markdown
# ─────────────────────────────────────────────────────────────────────────────

def _f(x, d=2):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def _pm(p, lo, hi):
    return f"{p:.2f} [{lo:.2f}, {hi:.2f}]" if np.isfinite(p) else "--"


def _noise(lo68, hi68, lo95, hi95):
    if lo95 > 0 or hi95 < 0:
        return "**beyond 95 %**"
    if lo68 > 0 or hi68 < 0:
        return "beyond 68 % only"
    return "within noise"


def write_md(R_all, root):
    L = ["# Forward cohorts: OMEGA-like galaxies selected at z~6-8, followed to z = 0", "",
         "Generated by `omega_feasibility/forward_cohorts.py --stage stats` (definitions in its docstring). "
         "Intervals: Wilson 68 % for fractions; bootstrap (2000; members, and for the control the draw too) for "
         "differences and medians. Cosmic time from each run's own cosmology.", ""]
    for sim, R in R_all.items():
        mem, G, T = R["mem"], R["G"], R["T"]
        run = C.SIMS[sim]
        L += [f"## {run}", "", "### Cohorts", ""]
        tab = mem.groupby("z_target").agg(all=("galaxy_id", "size"), omega=("in_omega", "sum"), knn=("in_knn", "sum"),
                                          massive=("in_massive", "sum")).sort_index(ascending=False)
        L += ["| z_sel (snapshot) | OMEGA box | control (per draw) | all | k-NN set A | massive (log M* >= 9.5) |",
              "|---|---|---|---|---|---|"]
        for zt, r in tab.iterrows():
            L.append(f"| {zt} ({SEL_SNAPS[zt]:03d}) | {r.omega} | {r.omega} | {r['all']} | {r.knn} | {r.massive} |")
        L.append(f"| pooled | {tab.omega.sum()} | {tab.omega.sum()} | {tab['all'].sum()} | {tab.knn.sum()} | {tab.massive.sum()} |")
        b = R["box"]
        lk = str(T.get("links", "catalogue")); ag = T.get("link_agree", np.array([0, 0]))
        L += ["", "Pooled cohorts count every branch once (a z~8 member whose descendant is selected again at z~7 / 6 is "
              "kept at its earliest selection): N before -> after = " +
              ", ".join(f"{k} {a_:.0f} -> {b_:.0f}" for k, (a_, b_) in R["n_dup"].items()) + ".",
              f"Descendant links: {lk}" + (f"; the catalogue / sidecar main link agrees with the star-ID continuation "
                                            f"in {ag[0]}/{ag[1]} member steps ({ag[0] / max(ag[1], 1):.4f})"
                                            if lk == "starid" and ag[1] else "") + "."]
        L += ["", f"Box (±{b['box_k']:g}σ, errors floored at {BOX_ERR_FLOOR} dex; N/O = true + {b['no_cal']:+.2f} dex): " +
              ", ".join(f"{k} [{v[0]:.2f}, {v[1]:.2f}]" for k, v in b["box"].items()) + ".",
              f"Control: {b['n_ctrl']} draws, unmatched slots {b['ctrl_unmatched']}, median |Δlog M*| "
              f"{b['ctrl_dlogm_abs_median']:.3f} dex (mean Δ {b['ctrl_dlogm_mean']:+.3f}, max |Δ| "
              f"{_f(b['ctrl_dlogm_abs_max'], 3)}; {b['ctrl_frac_over_0p1']:.2f} of the slots off by >= 0.1 dex); "
              f"{b['ctrl_unique_per_draw']:.1f} unique galaxies per draw, {b['ctrl_unique_total']} over all draws. "
              f"Star-forming centrals above log M* = 8.8 inside / outside the box: "
              + ", ".join(f"z~{z} {b['box_above_8p8'][str(z)]}/{b['nonbox_pool_above_8p8'][str(z)]}"
                          for z in sorted(SEL_SNAPS, reverse=True))
              + " — the OMEGA box holds nearly every massive star-forming central, so at the top of the mass range the "
              "control reuses the few others (with replacement) and falls back to the nearest mass.",
              f"Absorbing states by z = 0.41: merged {', '.join(f'{k} {v:.2f}' for k, v in R['merged_total'].items())}; "
              f"lost by z = 0: {', '.join(f'{k} {v:.3f}' for k, v in R['lost_total'].items())}"
              + ("" if bool(T["two_links"]) else " (catalogue stores one progenitor only: merged and lost not separable)") + ".",
              f"Satellite fraction of the alive members at z = 0.41 (classified SF/Q as any other): "
              f"{', '.join(f'{k} {v:.2f}' for k, v in R['sat_frac_z04'].items())}.", ""]
        # C thresholds
        # the morphology axis: kappa_rot(*) of the quiescent members (all cohort) through time
        K_, ok_ = shape_arrays(T)
        c_ = R["codes"]["baseline"]; ia = G["all"][0]
        L += [f"### Morphology: kappa_rot(*) (caesar rotation.stellar_kappa_rot), disky = kappa* > {KAPPA_DISK:g}", "",
              f"A fixed cut at every snapshot (the starburst_vs_aging Part 9 convention; checks at "
              f"{', '.join(f'{k:g}' for k in KAPPA_ALT)}); unclassified = fewer than {N_CLASS} star particles "
              f"(isotropic noise on kappa ~0.385/sqrt(N) = 0.04 at 100). Quiescent members of the 'all' cohort:", "",
              "| z | N quiescent | unclassified | kappa* 16 / 50 / 84 % | f(kappa* > 0.5 / 0.45 / 0.40) |", "|---|---|---|---|---|"]
        for zz in (4.0, 3.0, 2.0, 1.5, 1.0, 0.7, 0.41, 0.0):
            r = int(np.abs(T["z"] - zz).argmin())
            qm = np.isin(c_[r, ia], (1, 2, 3)); km = K_[r, ia][qm & ok_[r, ia]]
            L.append(f"| {T['z'][r]:.2f} | {int(qm.sum())} | {int((c_[r, ia] == 3).sum())} | " +
                     (" / ".join(f"{v:.2f}" for v in np.percentile(km, [16, 50, 84])) if len(km) else "--") + " | " +
                     (" / ".join(f"{np.mean(km > kc):.2f}" for kc in (KAPPA_DISK, *KAPPA_ALT)) if len(km) else "--") + " |")
        L.append("")
        # state fractions
        L += ["### State fractions after selection (baseline)", "",
              "Per cohort: fraction [Wilson 68 %] of the members started; control = mean over the draws, "
              "Wilson at the per-draw size. Δ = OMEGA − control, bootstrap 68 % and 95 %.", ""]
        names = [k for k in G if k != "knn"] + ["knn"]
        for key, tb in R["tables"]["baseline"].items():
            L += [f"**{key}**", "", "| cohort | N | " + " | ".join(S_LABEL[s] for s in STATES) + " |",
                  "|---|---|" + "---|" * len(STATES)]
            for nm in names:
                L.append(f"| {COHORT_PLAIN[nm]} | {tb[nm][STATES[0]][3]} | " +
                         " | ".join(_pm(*tb[nm][s][:3]) for s in STATES) + " |")
            dd = tb["diff"]
            L.append("| Δ OMEGA − control | | " + " | ".join(
                f"{dd[s][0]:+.2f} (68 % [{dd[s][1]:+.2f}, {dd[s][2]:+.2f}]; 95 % [{dd[s][3]:+.2f}, {dd[s][4]:+.2f}]) "
                f"{_noise(*dd[s][1:])}" for s in STATES) + " |")
            q = dd["q_all"]
            L += ["", f"Quiescent (dispersion-dominated + disky + unclassified): Δ = {q[0]:+.2f} (68 % [{q[1]:+.2f}, {q[2]:+.2f}], "
                  f"95 % [{q[3]:+.2f}, {q[4]:+.2f}]) — {_noise(*q[1:])}.", ""]
        # checks
        L += ["### Checks: quiescent fraction (all three quiescent states) under the alternative definitions", "",
              "| variant | " + " | ".join(R["tables"]["baseline"]) + " |", "|---|" + "---|" * len(R["tables"]["baseline"])]
        for v, tabs in R["tables"].items():
            cells = []
            for key, tb in tabs.items():
                qo = sum(tb["omega"][s][0] for s in ("qc", "qd", "qu")); qc = sum(tb["control"][s][0] for s in ("qc", "qd", "qu"))
                qa = sum(tb["all"][s][0] for s in ("qc", "qd", "qu"))
                cells.append(f"{qo:.2f} / {qc:.2f} / {qa:.2f} (Δ {tb['diff']['q_all'][0]:+.2f})")
            L.append(f"| {v} | " + " | ".join(cells) + " |")
        L += ["", "Cells: OMEGA / control / all (Δ = OMEGA − control).", ""]
        # time to first quenching
        L += ["### Time to the first quenching (Kaplan–Meier median, Gyr after selection)", "",
              "Merged / lost = censored. ∞ = fewer than half the cohort quenches before the horizon. "
              "CIF = fraction quenched (before merging) by Δt.", ""]
        for (hz, persist), res in R["tq"].items():
            L += [f"**horizon {hz}, quiescent for >= {persist} snapshot(s)**", "",
                  "| cohort | N | median [68 %] | 95 % | boot. ∞ frac | " + " | ".join(f"CIF {d:g} Gyr" for d in DT_GYR) +
                  " | ever quenched |", "|---|---|---|---|---|" + "---|" * len(DT_GYR) + "---|"]
            for nm in names:
                x = res[nm]
                L.append(f"| {COHORT_PLAIN[nm]} | {x['n']} | {_f(x['median'])} [{_f(x['p16'])}, {_f(x['p84'])}] | "
                         f"[{_f(x['p2'])}, {_f(x['p97'])}] | {x['f_inf']:.2f} | " +
                         " | ".join(f"{x['cif'][d]:.2f}" for d in DT_GYR) + f" | {x['f_quenched']:.2f} |")
            L.append("")
        # transitions
        L += ["### Transitions to z = 0.41 (rejuvenation = quiescent → star-forming)", "",
              "| cohort | persistence | quench events / member | rejuv. events / member | rejuv. rate [1/Gyr in Q] | "
              "quench rate [1/Gyr in SF] | f(rejuvenated ≥1 | ever Q) | f(Q at z>4) | f(Q at z>3) | Gyr in Q (median, ever-Q) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for (nm, persist), E in R["ep"].items():
            eq = E[E.ever_q]
            L.append(f"| {COHORT_PLAIN[nm]} | {persist} | {E.n_quench.mean():.2f} | {E.n_rejuv.mean():.2f} | "
                     f"{_f(E.n_rejuv.sum() / max(E.t_q.sum(), 1e-9))} | {_f(E.n_quench.sum() / max(E.t_sf.sum(), 1e-9))} | "
                     f"{_f((eq.n_rejuv > 0).mean() if len(eq) else np.nan)} | {E.q_z4.mean():.3f} | {E.q_z3.mean():.3f} | "
                     f"{_f(eq.t_q.median() if len(eq) else np.nan)} |")
        L.append("")
        # disky or not
        L += ["### Disky or not at the moment of quenching (OMEGA − control)", "",
              f"The morphology is read when each galaxy quenches, not at a fixed epoch: kappa_rot(*) at the first "
              f"quiescent snapshot (`at quenching`) and at the last star-forming one before it (`before`); disky = "
              f"kappa* > {KAPPA_DISK:g}. Window: selection to z = 0, before any merger. "
              "`every event` counts each star-forming → quiescent transition (re-quenching after rejuvenation too). "
              "Δ: bootstrap 68 % / 95 %; control = mean over the draws.", "",
              "| definition | when | N quenching (OMEGA / control / all) | unclassified | disky share OMEGA / control / all "
              "[Wilson 68 %] | Δ share OMEGA − control | median kappa* OMEGA / control / all | Δ median |",
              "|---|---|---|---|---|---|---|---|"]
        for (persist, kind), out in R["qshape"].items():
            for tag, lab in (("q", "at quenching"), ("pre", "before (last SF)")):
                x = out[tag]
                o, c_, al = x["omega"], x["control"], x["all"]
                ds, dl = x["d_share"], x["d_lc"]
                L.append(f"| {kind}, >= {persist} snap | {lab} | {o['n_cls']:.0f} / {c_['n_cls']:.1f} / {al['n_cls']:.0f} | "
                         f"{o['f_uncls']:.2f} / {c_['f_uncls']:.2f} / {al['f_uncls']:.2f} | "
                         f"{_pm(*o['share'])} / {_pm(*c_['share'])} / {_pm(*al['share'])} | "
                         f"{ds[2]:+.2f} [{ds[3][0]:+.2f}, {ds[3][1]:+.2f}] [{ds[3][2]:+.2f}, {ds[3][3]:+.2f}] {_noise(*ds[3])} | "
                         f"{_f(o['lc'][1])} / {_f(c_['lc'][1])} / {_f(al['lc'][1])} | "
                         f"{dl[2]:+.2f} [{dl[3][0]:+.2f}, {dl[3][1]:+.2f}] {_noise(*dl[3])} |")
        zb = R["qshape"][(1, "first quenching")]["zbins"]
        L += ["", "First quenching (>= 1 snapshot), disky share by the redshift of quenching "
              "(N classified per cohort; control per draw):", "",
              "| cohort | z > 2 | 1 < z < 2 | z < 1 |", "|---|---|---|---|"]
        for nm in ("omega", "control", "all"):
            L.append(f"| {COHORT_PLAIN[nm]} | " + " | ".join(
                f"{_f(zb[(nm, lab)][2])} (N = {zb[(nm, lab)][1]:.1f})" for lab in ("z > 2", "1 < z < 2", "z < 1")) + " |")
        L.append("")
        L += ["### Disky or not at fixed epochs (the state of the descendant then; for reference)", "",
              "disky share = disky / (disky + dispersion-dominated) among the classified quiescent members; "
              "f_qc, f_qd = fraction of all started members.", "",
              "| epoch | variant | N classified (OMEGA / control per draw / all) | disky share OMEGA / control / all | Δ [68 %] [95 %] | "
              "Δ f_qc [68 %] | Δ f_qd [68 %] |", "|---|---|---|---|---|---|---|"]
        for (lab, v), x in R["cd"].items():
            a, b2, c2 = x["disky_share"], x["f_qc"], x["f_qd"]
            L.append(f"| {lab} | {v} | {x['n_cls_omega']} / {x['n_cls_ctrl']:.1f} / {x['n_cls_all']} | "
                     f"{_f(a[0])} / {_f(a[1])} / {_f(x['f_comp_all'])} | {a[2]:+.2f} [{a[3][0]:+.2f}, {a[3][1]:+.2f}] "
                     f"[{a[3][2]:+.2f}, {a[3][3]:+.2f}] {_noise(*a[3])} | {b2[2]:+.2f} [{b2[3][0]:+.2f}, {b2[3][1]:+.2f}] | "
                     f"{c2[2]:+.2f} [{c2[3][0]:+.2f}, {c2[3][1]:+.2f}] |")
        L.append("")
        # quantities at the evaluation epochs
        L += ["### Quantities by current state (median [16, 84 %])", "",
              "Per snapshot in `forward_cohorts_" + sim + "_quantities.csv`; here at the snapshot nearest the cosmic time "
              "t_sel(z = 7.05) + Δt and at z = 0.41."]
        if "burst_p" not in R["Q"]:
            L.append("Particle quantities (SFR10/SFR100, true O/H, C/O, N/O) not yet available: run the particles "
                     "stage on the cluster, then `--stage collect stats`.")
        L.append("")
        qt = R["qtab"]
        t7 = float(T["t_gyr"][int(np.argmin(np.abs(T["z"] - 7.05)))])
        for lab, tq in [(f"Δt = {d:g} Gyr", t7 + d) for d in DT_GYR] + [("z = 0.41", float(T["t_gyr"][R["r04"]]))]:
            sn = int(T["snaps"][int(np.argmin(np.abs(T["t_gyr"] - tq)))])
            sub = qt[(qt.snap == sn) & qt.cohort.isin(["omega", "control"]) & qt.state.isin(["sf", "q", "qc", "qd"])]
            ks = [k for k in QUANT_LABEL if f"{k}_p50" in qt]
            L += [f"**{lab} (snapshot {sn:03d}, z = {float(T['z'][T['snaps'] == sn][0]):.2f})**", "",
                  "| cohort | state | N | " + " | ".join(QUANT_LABEL[k] for k in ks) + " |", "|---|---|---|" + "---|" * len(ks)]
            for _, r in sub.iterrows():
                if r.n < 1:
                    continue
                cells = []
                for k in ks:
                    p = (r[f"{k}_p16"], r[f"{k}_p50"], r[f"{k}_p84"])
                    lg = k in ("ssfr", "f_h2", "f_dust", "dgr_h2", "dgr_cold", "burst", "burst_p")
                    cells.append(_fmt_q(p, lg))
                L.append(f"| {r.cohort} | {r.state} | {r.n:.1f} | " + " | ".join(cells) + " |")
            L.append("")
        if R["alma"]:
            a = R["alma"]
            L += ["### ALMA vs the selection-matched SIMBA comparison at z = 0.41", "",
                  f"SIMBA: centrals with >= 30 stars, sSFR < 0.2/t_H, log M* in the ALMA range "
                  f"[{a['logm_range'][0]:.2f}, {a['logm_range'][1]:.2f}]: N = {a['n']}; "
                  f"M_H2/M* = {_fmt_q(a['f_h2'], True)}, M_dust/M* = {_fmt_q(a['f_dust'], True)} "
                  f"(zero dust in {a['f_dust_zero']:.2f}).", ""]
    for sim, R in R_all.items():
        L += [f"## {C.SIMS[sim]}: star formation histories", ""] + write_sfh_md(R["sfh"])
    L += verdict(R_all)
    return "\n".join(L) + "\n"


def _fmt_q(p, log):
    p = np.asarray(p, float)
    if not np.isfinite(p[1]):
        return "--"
    if log:
        with np.errstate(divide="ignore"):
            lp = np.log10(np.where(p > 0, p, np.nan))
        # zeros (no dust / no H2 / SFR = 0) have no log: written "zero"
        s = lambda x: "zero" if not np.isfinite(x) else f"{x:.2f}"  # noqa: E731
        mid = "zero" if not np.isfinite(lp[1]) else f"10^{lp[1]:.2f}"
        return f"{mid} [{s(lp[0])}, {s(lp[2])}]"
    return f"{p[1]:.2f} [{p[0]:.2f}, {p[2]:.2f}]"


def verdict(R_all):
    """Data-driven verdict + caption from the baseline numbers of the m25n512 cohorts."""
    sim = "cis25" if "cis25" in R_all else list(R_all)[0]
    R = R_all[sim]
    tb = R["tables"]["baseline"]
    qsum = lambda t, nm: sum(t[nm][s][0] for s in ("qc", "qd", "qu"))  # noqa: E731
    k4, k04 = "dt = 4 Gyr", "z = 0.41"
    tq = R["tq"][("z = 0.41", 1)]
    cd = R["cd"][("z = 0.41", "baseline")]
    ep = R["ep"][("omega", 1)]; epc = R["ep"][("control", 1)]
    d04 = tb[k04]["diff"]
    n_om = tb[k04]["omega"]["sf"][3]
    L = ["## Verdict", ""]
    L.append(f"1. SIMBA ({C.SIMS[sim]}) selects {n_om} OMEGA-like galaxies at z~6-8; none is quiescent at selection and "
             f"{1 - tb['dt = 1 Gyr']['omega']['sf'][0] - tb['dt = 1 Gyr']['omega']['merged'][0]:.2f} are quiescent 1 Gyr later.")
    L.append(f"2. By z = 0.41: OMEGA-like {tb[k04]['omega']['sf'][0]:.2f} star-forming / {qsum(tb[k04], 'omega'):.2f} "
             f"quiescent / {tb[k04]['omega']['merged'][0]:.2f} merged, against the control's "
             f"{tb[k04]['control']['sf'][0]:.2f} / {qsum(tb[k04], 'control'):.2f} / {tb[k04]['control']['merged'][0]:.2f}; "
             f"Δ quiescent {d04['q_all'][0]:+.2f} ({_noise(*d04['q_all'][1:])}), Δ merged {d04['merged'][0]:+.2f} "
             f"({_noise(*d04['merged'][1:])}).")
    L.append(f"3. First quenching (KM median): OMEGA-like {_f(tq['omega']['median'])} Gyr "
             f"[{_f(tq['omega']['p16'])}, {_f(tq['omega']['p84'])}], control {_f(tq['control']['median'])} Gyr "
             f"[{_f(tq['control']['p16'])}, {_f(tq['control']['p84'])}], all {_f(tq['all']['median'])} Gyr.")
    qs = R["qshape"][(1, "first quenching")]["q"]; qs2 = R["qshape"][(2, "first quenching")]["q"]
    ds, dl = qs["d_share"], qs["d_lc"]
    L.append(f"4. Morphology at the moment of quenching (kappa* > {KAPPA_DISK:g}): disky share OMEGA-like {_f(qs['omega']['share'][0])} "
             f"(N = {qs['omega']['n_cls']:.0f}), control {_f(qs['control']['share'][0])}, all {_f(qs['all']['share'][0])}; "
             f"Δ = {ds[2]:+.2f} [68 %: {ds[3][0]:+.2f}, {ds[3][1]:+.2f}] — {_noise(*ds[3])}; median kappa* Δ = "
             f"{dl[2]:+.2f} ({_noise(*dl[3])}). Persistent quenching (>= 2 snapshots): Δ share = "
             f"{qs2['d_share'][2]:+.2f} ({_noise(*qs2['d_share'][3])}).")
    L.append(f"5. Rejuvenation (per member, to z = 0.41): OMEGA-like {ep.n_rejuv.mean():.2f}, control "
             f"{epc.n_rejuv.mean():.2f}; quiescent episodes at z > 4 in {ep.q_z4.mean():.2f} / {epc.q_z4.mean():.2f} of the "
             f"members (SIMBA's counterpart of mini-quenching).")
    L += ["", "_The verdict lines are generated from the numbers above; read them with the noise flags._", "",
          "## Suggested caption", ""]
    L.append(f"Galaxies selected in {C.SIMS[sim]} at $z\\approx6$--8 inside the parameter space of the OMEGA sample "
             f"(N = {n_om}; stellar mass, SFR$_{{10}}$, O/H and calibrated N/O within $2\\sigma$ of the OMEGA galaxies), a "
             f"mass-matched control (20 draws) and all star-forming centrals, followed forward by their main "
             f"descendant and classified at every snapshot. By $z=0.41$, "
             f"{qsum(tb[k04], 'omega') * 100:.0f}\\,\\% of the OMEGA-like galaxies are quiescent and "
             f"{tb[k04]['omega']['merged'][0] * 100:.0f}\\,\\% have merged into a more massive branch, against "
             f"{qsum(tb[k04], 'control') * 100:.0f}\\,\\% and {tb[k04]['control']['merged'][0] * 100:.0f}\\,\\% for the "
             f"control; the median time to the first quenching is {_f(tq['omega']['median'], 1)} Gyr against "
             f"{_f(tq['control']['median'], 1)} Gyr, and at the moment of quenching "
             f"{qs['omega']['share'][0] * 100:.0f}\\,\\% of the OMEGA-like galaxies are disky "
             f"($\\kappa_{{\\rm rot}}^\\star>{KAPPA_DISK:g}$) against "
             f"{qs['control']['share'][0] * 100:.0f}\\,\\% of the control.")
    return L


# ─────────────────────────────────────────────────────────────────────────────
# figures
# ─────────────────────────────────────────────────────────────────────────────
CM = 1 / 2.54
FIGSIZE = (16.0 * CM, 6.0 * CM)
S_COL = {"sf": "#d9d9d9", "qc": "#0072B2", "qd": "#CC79A7", "qu": "#ffffff", "lost": "#000000", "merged": "#4d4d4d"}
STACK_ORDER = ["sf", "qc", "qd", "qu", "lost", "merged"]
LINE_COL = {"sf": "#8c8c8c", "qc": "#0072B2", "qd": "#CC79A7"}
LINE_LS = {"sf": "-", "qc": "-", "qd": (0, (4, 1.6))}
CTRL_COL = "#b0b0b0"
ALMA_COL = "#009E73"
Z_TOP = [6, 3, 2, 1, 0.7, 0.5]
Z_TOP_ISM = [6, 3, 2, 1, 0.7, 0.5, 0.3]
Z_RIGHT_ISM = 0.3            # the ISM figure runs to z = 0.3: the ALMA points sit at z = 0.33-0.43


def _time_axis(ax, T, top_labels=True, z_right=None, z_top=None):
    from matplotlib.ticker import FixedLocator, NullLocator
    t, z = T["t_gyr"], T["z"]
    r04 = int(np.where(T["snaps"] == SNAP_Z04)[0][0])
    t_right = t[r04] + 0.15 if z_right is None else float(np.interp(z_right, z[::-1], t[::-1])) + 0.1
    ax.set_xlim(t[0] - 0.05, t_right)
    tw = ax.twiny(); tw.set_xlim(ax.get_xlim())
    z_top = Z_TOP if z_top is None else z_top
    tz = np.interp(z_top, z[::-1], t[::-1])
    tw.xaxis.set_major_locator(FixedLocator(tz)); tw.xaxis.set_minor_locator(NullLocator())
    tw.set_xticklabels([f"{v:g}" for v in z_top] if top_labels else [])
    tw.tick_params(axis="x", which="both", direction="in", labelsize=7)
    ax.tick_params(axis="x", which="both", top=False)
    return tw


def fig(R_all, root, usetex):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    from omega_feasibility import make_statement_figure as V1
    sim = "cis25"
    R = R_all[sim]
    T = R["T"]; t = T["t_gyr"]; z = T["z"]
    r04 = R["r04"]; rr = slice(0, r04 + 1)
    outdir = os.path.join(cd(root), "figures"); os.makedirs(outdir, exist_ok=True)
    t_sel = [float(t[np.where(T["snaps"] == s)[0][0]]) for s in sorted(SEL_SNAPS.values())]
    bf = (lambda s: rf"\textbf{{{s}}}") if usetex else (lambda s: rf"$\mathbf{{{s}}}$")
    lab = {"omega": "OMEGA-like", "control": "mass-matched control", "all": "all star-forming"}
    with plt.rc_context(V1.rc(usetex)):
        # ── figure 1: state fractions
        f = plt.figure(figsize=FIGSIZE, layout="constrained")
        f.get_layout_engine().set(w_pad=1 / 25.4, h_pad=1 / 25.4, wspace=0.01)
        axs = f.subplots(1, 4, gridspec_kw={"width_ratios": (1, 1, 1, 0.62)}, sharey=False)
        for i, nm in enumerate(("omega", "control", "all")):
            ax = axs[i]
            F, nstart = R["stack"][nm]
            F = F[rr]; tt = t[rr]
            ok = nstart[rr] > 0
            base = np.zeros(ok.sum())
            for s in STACK_ORDER:
                k = STATES.index(s)
                top = base + F[ok, k]
                if s == "qu":
                    ax.fill_between(tt[ok], base, top, facecolor="white", edgecolor="#7f7f7f", hatch="//////", lw=0)
                else:
                    ax.fill_between(tt[ok], base, top, color=S_COL[s], lw=0)
                base = top
            for ts in t_sel:
                ax.axvline(ts, color="k", lw=0.6, ls=(0, (2, 1.5)), zorder=5)
            ax.set_ylim(0, 1)
            tw = _time_axis(ax, T)
            if i == 1:
                tw.set_xlabel("redshift", labelpad=2)
            if i == 0:
                ax.set_ylabel("fraction of the cohort")
            else:
                ax.set_yticklabels([])
            if i == 1:
                ax.set_xlabel("cosmic time [Gyr]")
            n = R["tables"]["baseline"]["z = 0.41"][nm]["sf"][3]
            ax.text(0.96, 0.04, f"{bf('(' + 'abc'[i] + ')')} {lab[nm]}\n$N={n}$" + (" per draw" if nm == "control" else ""),
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
                    bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.85), linespacing=1.0, zorder=6)
        axs[3].axis("off")
        hs = [Patch(fc=S_COL["merged"], label="merged"), Patch(fc=S_COL["lost"], label="lost"),
              Patch(fc="white", ec="#7f7f7f", hatch="//////", label="quiescent,\nunclassified"),
              Patch(fc=S_COL["qd"], label=rf"quiescent disky ($\kappa_\star>{KAPPA_DISK:g}$)"),
              Patch(fc=S_COL["qc"], label=rf"quiescent, $\kappa_\star\leq{KAPPA_DISK:g}$"),
              Patch(fc=S_COL["sf"], label="star-forming"),
              Line2D([], [], color="k", lw=0.6, ls=(0, (2, 1.5)), label=r"$z_{\rm sel}$")]
        axs[3].legend(handles=hs, loc="center left", fontsize=6.5, handlelength=1.4, borderaxespad=0,
                      title=C.SIMS[sim], title_fontsize=6.5, alignment="left")
        for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
            f.savefig(os.path.join(outdir, f"fig_forward_cohorts.{ext}"), **kw)
        plt.close(f)

        # ── figure 2: ISM tracks by current state
        f = plt.figure(figsize=FIGSIZE, layout="constrained")
        f.get_layout_engine().set(w_pad=1 / 25.4, h_pad=1 / 25.4, wspace=0.02)
        axs = f.subplots(1, 3, gridspec_kw={"width_ratios": (1, 1, 0.5)})
        Q, code, G = R["Q"], R["codes"]["baseline"], R["G"]
        alma = alma_load(root)
        t_alma = np.interp(alma.z.to_numpy(float), z[::-1], t[::-1])
        am = R["alma"]
        for i, (q, ylab) in enumerate((("f_h2", r"$M_{\rm H_2}/M_\star$"), ("f_dust", r"$M_{\rm dust}/M_\star$"))):
            ax = axs[i]; fl = FLOOR[q]
            ax.set_yscale("log")
            # control: every alive member, pooled over draws
            ic = np.concatenate(G["control"])
            vc = np.maximum(Q[q][:, ic], fl)
            alive_c = code[:, ic] <= 3
            mc = np.array([np.nanmedian(vc[r][alive_c[r]]) if alive_c[r].sum() >= NMIN_TRACK * len(G["control"]) else np.nan
                           for r in range(len(t))])
            ax.plot(t[rr], mc[rr], color=CTRL_COL, lw=0.7, zorder=2, label="control (all states)")
            io = G["omega"][0]
            vo = np.maximum(Q[q][:, io], fl)
            for s in ("sf", "qc", "qd"):
                k = STATES.index(s)
                m = code[:, io] == k
                med = np.array([np.nanmedian(vo[r][m[r]]) if m[r].sum() >= NMIN_TRACK else np.nan for r in range(len(t))])
                ax.plot(t[rr], med[rr], color=LINE_COL[s], ls=LINE_LS[s], lw=1.3, zorder=4, label=f"OMEGA-like, {S_LABEL[s]}")
            ax.errorbar(t_alma, np.maximum(alma[q].to_numpy(float), fl), yerr=[alma[f"{q}_dn"], alma[f"{q}_up"]], fmt="D",
                        ms=2.4, mfc=ALMA_COL, mec="k", mew=0.3, ecolor=ALMA_COL, elinewidth=0.5, capsize=0, zorder=8,
                        label="ALMA")
            if am and am["n"] > 0:
                p = np.maximum(am[q], fl)
                tz = float(t[r04])           # the SIMBA epoch, z = 0.41
                ax.errorbar([tz], [p[1]], yerr=[[p[1] - p[0]], [p[2] - p[1]]], fmt="s", ms=3.2, mfc="white", mec="k",
                            mew=0.7, ecolor="k", elinewidth=0.7, capsize=1.2, zorder=9,
                            label=f"SIMBA QGs, ALMA $M_\\star$ ($N={am['n']}$)")
            for ts in t_sel:
                ax.axvline(ts, color="k", lw=0.5, ls=(0, (2, 1.5)), zorder=1)
            tw = _time_axis(ax, T, z_right=Z_RIGHT_ISM, z_top=Z_TOP_ISM)
            tw.set_xlabel("redshift", labelpad=2)
            ax.set_xlabel("cosmic time [Gyr]")
            ax.set_ylabel(ylab)
            ax.text(0.04, 0.96, bf("(" + "ab"[i] + ")"), transform=ax.transAxes, ha="left", va="top", fontsize=8)
        h, l = axs[0].get_legend_handles_labels()
        axs[2].axis("off")
        axs[2].legend(h, l, loc="center left", fontsize=6.2, handlelength=1.8, borderaxespad=0, title=C.SIMS[sim],
                      title_fontsize=6.5, alignment="left")
        for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
            f.savefig(os.path.join(outdir, f"fig_forward_cohorts_ism.{ext}"), **kw)
        plt.close(f)
    print(f"  -> {outdir}/fig_forward_cohorts{{,_ism}}.{{pdf,png}}", flush=True)
    fig_sfh(R, R["sfh"], root, usetex)


# ─────────────────────────────────────────────────────────────────────────────
# star formation histories by class
# ─────────────────────────────────────────────────────────────────────────────
SFH_KAPPA = 0.36           # quenched classes split by kappa* at the first persistent quenching: kappa* >= 0.36 = B/T <= 0.95
                           # (the loosest rung of the starburst_vs_aging Part 16 ladder; > KAPPA_DISK is ~empty in m25)
SFH_PERSIST = 2            # the quenching the split is read at: >= 2 consecutive quiescent snapshots
SFH_DT_BIN = 0.1           # Gyr: archaeological SFH bins
SFH_CLASSES = ["sf", "q_lo", "q_hi", "merged"]
SFH_LABEL = {"sf": "star-forming at $z=0.41$", "q_lo": rf"quenched, $\kappa_\star<{SFH_KAPPA:g}$",
             "q_hi": rf"quenched, $\kappa_\star\geq{SFH_KAPPA:g}$", "merged": "merged before $z=0.41$"}
SFH_PLAIN = {"sf": "star-forming at z=0.41", "q_lo": f"quenched, kappa* < {SFH_KAPPA:g} at quenching",
             "q_hi": f"quenched, kappa* >= {SFH_KAPPA:g} at quenching", "merged": "merged before z=0.41"}
SFH_YLIM = {"main": (3e-3, 2e1), "arch": (3e-3, 3e0)}   # 1/Gyr; below = a handful of galaxies, or none
SFH_COL = {"sf": "#9a9a9a", "q_lo": "#0072B2", "q_hi": "#CC79A7", "merged": "#4d4d4d"}
SFH_LS = {"sf": "-", "q_lo": "-", "q_hi": (0, (4, 1.6)), "merged": (0, (1.2, 1.2))}


def sfh_classes(T, code, r0, r04):
    """Per member: class at z~0.41 (sf / q_lo / q_hi / q_uncls / merged / lost), the row of the first persistent
    quenching (-1 none) and kappa* there; the reference row of its stars (z~0.41, or the last row before it merged)."""
    K, ok = shape_arrays(T)
    n = code.shape[1]
    qr = dict(quench_rows(code, r0, np.arange(n), code.shape[0] - 1, SFH_PERSIST))
    cls = np.full(n, "other", dtype="U8"); kq = np.full(n, np.nan); rq = np.full(n, -1)
    rref = np.full(n, -1)
    for m in range(n):
        c = code[r04, m]
        alive_rows = np.where(code[:, m] <= 3)[0]
        rref[m] = r04 if c <= 3 else (alive_rows[alive_rows <= r04].max() if (alive_rows <= r04).any() else -1)
        rq[m] = qr.get(m, -1) if qr.get(m, -1) <= r04 else -1
        if rq[m] >= 0 and ok[rq[m], m]:
            kq[m] = K[rq[m], m]
        if c == 0:
            cls[m] = "sf"
        elif c in (1, 2, 3):
            cls[m] = ("q_hi" if kq[m] >= SFH_KAPPA else "q_lo") if np.isfinite(kq[m]) else "q_uncls"
        elif c == 4:
            cls[m] = "merged"
        elif c == 5:
            cls[m] = "lost"
    return cls, rq, kq, rref


def sfh_arch(root, sim):
    """(cluster) Archaeological SFH of every member: mass formed per SFH_DT_BIN of cosmic time by all the star particles
    in the galaxy at its reference row (z~0.41, or the last snapshot before it merged). Current masses (SIMBA stores no
    initial masses): old stars are under-weighted by their mass loss (~30-40 % for > 5 Gyr)."""
    from omega_feasibility import build_catalogue as bc
    from simbanator.io.catalogs import make_a_to_t
    T = load_tracks(root, sim); mem, _ = load_members(root, sim)
    code = classify(T); r0 = start_rows(T, mem)
    r04 = int(np.where(T["snaps"] == SNAP_Z04)[0][0])
    _, _, _, rref = sfh_classes(T, code, r0, r04)
    s = bc.simulation(sim)
    edges = np.arange(0.0, 14.0 + SFH_DT_BIN, SFH_DT_BIN)
    H = np.zeros((len(mem), len(edges) - 1)); mref = np.full(len(mem), np.nan)
    t0 = time.time()
    for r in np.unique(rref[rref >= 0]):
        sn = int(T["snaps"][r]); mm = np.where(rref == r)[0]
        # several members can sit on the same galaxy (a branch selected at z~8 and again at z~7 / 6): read each once
        gids, inv = np.unique(T["gid"][r, mm].astype(np.int64), return_inverse=True)
        path = s.get_caesar_file(sn)
        with h5py.File(path, "r") as f:
            g = f["galaxy_data"]
            st, en, fl = g["slist_start"][:].astype(np.int64), g["slist_end"][:].astype(np.int64), g["lists/slist"][:].astype(np.int64)
        cosmo, _z = bc.sim_cosmology(path)
        a_to_t = make_a_to_t(cosmo, a_min=0.01)
        sidx, sown = bc.members(st[gids], en[gids], fl)
        o = np.argsort(sidx); sidx, sown = sidx[o], sown[o]
        _retry_open = lambda: h5py.File(s.get_snapshot_file(sn), "r")  # noqa: E731
        with _retry_open() as f:
            aform = bc.read_rows(f["PartType4/StellarFormationTime"], sidx)
            mst = bc.read_rows(f["PartType4/Masses"], sidx).astype(float) * 1e10 / cosmo.h
        tf = a_to_t(aform)                      # Gyr
        b = np.clip(np.digitize(tf, edges) - 1, 0, len(edges) - 2)
        Hu = np.zeros((len(gids), len(edges) - 1))
        np.add.at(Hu, (sown, b), mst)
        H[mm] = Hu[inv]
        mref[mm] = np.bincount(sown, weights=mst, minlength=len(gids))[inv]
        print(f"  [{sim}] sfh_arch snap {sn:03d}: {len(mm)} members ({len(gids)} galaxies), {len(sidx)} stars, "
              f"{time.time() - t0:.0f} s", flush=True)
    save_npz(os.path.join(od(root, sim), "forward_cohorts_sfh_arch.npz"), edges=edges, mass_formed=H, mstar_ref=mref,
             rref=rref)


def _boot_mean(Vs, rng, nboot=300):
    """Column-wise nanmean over members + bootstrap 68 % band. Vs: list of (n_member, n_t) arrays, one per draw (the
    control) or one (a plain cohort); the bootstrap picks a draw, then resamples its members."""
    V = np.concatenate(Vs)
    if len(V) == 0:
        return (np.full(V.shape[1], np.nan),) * 3 + (np.zeros(V.shape[1], int),)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmean(V, 0)
            bs = []
            for _ in range(nboot):
                X = Vs[rng.integers(len(Vs))]
                bs.append(np.nanmean(X[rng.integers(0, len(X), len(X))], 0) if len(X) else np.full(V.shape[1], np.nan))
            lo, hi = np.nanpercentile(np.array(bs), [16, 84], 0)
    return m, lo, hi, np.isfinite(V).sum(0) / len(Vs)


def sfh_compute(R, root, rng):
    """Mean SFHs per cohort x class: main branch (catalogue SFR along the track), archaeological (if built), and the
    main-branch SFR / its peak aligned on the first persistent quenching."""
    T, G, r0, r04 = R["T"], R["G"], R["r0"], R["r04"]
    code = R["codes"]["baseline"]
    cls, rq, kq, rref = sfh_classes(T, code, r0, r04)
    sfr = T["d_sfr"].astype(float).copy(); sfr[code > 3] = np.nan; sfr[code == NOT_STARTED] = np.nan
    t = T["t_gyr"]
    # every SFH is normalised by the galaxy's stellar mass at its reference row (z~0.41, or the last row before it
    # merged): the fraction of that mass formed per Gyr, so that the means are shapes, not the few most massive galaxies
    n_m = code.shape[1]
    mref = np.array([T["d_mstar"][rref[m], m] if rref[m] >= 0 else np.nan for m in range(n_m)], float)
    sfr_n = sfr / mref[None, :] * 1e9          # 1/Gyr
    ap = os.path.join(od(root, R["sim"]), "forward_cohorts_sfh_arch.npz")
    A = dict(np.load(ap)) if os.path.exists(ap) else None
    tq_grid = np.arange(-4.0, 3.01, 0.25)
    out = dict(cls=cls, rq=rq, kq=kq, t=t, tq_grid=tq_grid, arch=A is not None, main={}, arch_m={}, al={}, n={}, t50={},
               tpeak={})
    if A is not None:
        tc = 0.5 * (A["edges"][1:] + A["edges"][:-1]); out["t_arch"] = tc
        sfr_a = A["mass_formed"] / (SFH_DT_BIN * A["mstar_ref"][:, None])     # 1/Gyr
        # bins that end after the galaxy's reference epoch (after it merged, or the partial last bin) are undefined,
        # not zero star formation: masked, so the means at late times hold only galaxies that still exist
        t_ref = np.where(rref >= 0, t[np.maximum(rref, 0)], np.nan)
        sfr_a = np.where(A["edges"][1:][None, :] <= t_ref[:, None] + 1e-9, sfr_a, np.nan)
        cum = np.cumsum(A["mass_formed"], 1); tot = cum[:, -1]
        t50_all = np.array([np.interp(0.5, cum[i] / tot[i], A["edges"][1:]) if tot[i] > 0 else np.nan
                            for i in range(len(tot))])
    # aligned: main-branch SFR / own peak on t - t_q (interpolated onto tq_grid)
    al = np.full((code.shape[1], len(tq_grid)), np.nan)
    for m in np.where(rq >= 0)[0]:
        ok = np.isfinite(sfr[:, m])
        if ok.sum() < 3:
            continue
        pk = np.nanmax(sfr[:, m])
        if not pk > 0:
            continue
        x = t[ok] - t[rq[m]]
        al[m] = np.interp(tq_grid, x, sfr[ok, m] / pk, left=np.nan, right=np.nan)
    for nm, draws in G.items():
        if nm == "knn":
            continue
        idx_all = np.concatenate(draws)
        for c in SFH_CLASSES:
            mm = idx_all[cls[idx_all] == c]
            per = [dr[cls[dr] == c] for dr in draws]
            out["n"][(nm, c)] = len(mm) / len(draws)
            out["main"][(nm, c)] = _boot_mean([sfr_n[:, x].T for x in per], rng)
            if c in ("q_lo", "q_hi"):
                out["al"][(nm, c)] = _boot_mean([al[x] for x in per], rng)
            # the main-branch SFR peak time of each member
            tp = [t[np.nanargmax(sfr[:, m])] for m in mm if np.isfinite(sfr[:, m]).any()]
            out["tpeak"][(nm, c)] = pctl(tp)
            if A is not None:
                out["arch_m"][(nm, c)] = _boot_mean([sfr_a[x] for x in per], rng)
                out["t50"][(nm, c)] = pctl(t50_all[mm])
    # OMEGA - control: t50 of the quenched (both kappa classes together)
    if A is not None:
        isq = np.isin(cls, ("q_lo", "q_hi")) & np.isfinite(t50_all)
        sel_q = lambda dr: t50_all[dr[isq[dr]]]  # noqa: E731
        out["d_t50_q"] = boot_ci(np.nanmedian, sel_q(G["omega"][0]), [sel_q(dr) for dr in G["control"]], rng)
    return out


def write_sfh_md(S):
    L = ["### Star formation histories by class", "",
         f"Classes by the state at z = 0.41; the quenched split by kappa* at the first persistent quenching (>= "
         f"{SFH_PERSIST} snapshots): kappa* >= {SFH_KAPPA:g} = B/T <= 0.95 in the starburst_vs_aging reading (the "
         f"kappa* > {KAPPA_DISK:g} class is ~empty in m25). Main branch = the catalogue SFR along the main branch "
         f"(in-situ); every SFH is normalised by the galaxy's M* at its reference epoch (z = 0.41, or the last snapshot "
         f"before it merged), so the means are shapes [1/Gyr]; archaeological = every star in the galaxy at z = 0.41 (or at its last snapshot before merging), "
         f"by formation time, current masses." + ("" if S["arch"] else " Archaeological SFHs not built yet "
                                                   "(`--stage sfh_arch` on the cluster)."), "",
         "| cohort | class | N | t of the main-branch SFR peak [Gyr] | t50 archaeological [Gyr] |", "|---|---|---|---|---|"]
    for (nm, c), n in S["n"].items():
        L.append(f"| {COHORT_PLAIN[nm]} | {SFH_PLAIN[c]} | {n:.1f} | {_fmt_q(S['tpeak'][(nm, c)], False)} | "
                 + (_fmt_q(S["t50"][(nm, c)], False) if S["arch"] else "--") + " |")
    if S["arch"] and "d_t50_q" in S:
        d = S["d_t50_q"]
        L += ["", f"Quenched (both kappa classes), median t50: OMEGA-like {_f(d[0])} Gyr, control {_f(d[1])} Gyr; "
              f"Δ = {d[2]:+.2f} [68 %: {d[3][0]:+.2f}, {d[3][1]:+.2f}; 95 %: {d[3][2]:+.2f}, {d[3][3]:+.2f}] — {_noise(*d[3])}."]
    L.append("")
    return L


def fig_sfh(R, S, root, usetex):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from omega_feasibility import make_statement_figure as V1
    T = R["T"]; t = S["t"]; r04 = R["r04"]
    rows = ["main"] + (["arch"] if S["arch"] else []) + ["al"]
    ylab = {"main": "main branch\n" + r"SFR$/M_\star^{\rm ref}$ [Gyr$^{-1}$]",
            "arch": "from star ages\n" + r"SFR$/M_\star^{\rm ref}$ [Gyr$^{-1}$]",
            "al": "main branch\n" + r"SFR / its peak"}
    bf = (lambda s: rf"\textbf{{{s}}}") if usetex else (lambda s: rf"$\mathbf{{{s}}}$")
    lab = {"omega": "OMEGA-like", "control": "mass-matched control", "all": "all star-forming"}
    t_sel = [float(t[np.where(T["snaps"] == s)[0][0]]) for s in sorted(SEL_SNAPS.values())]
    with plt.rc_context(V1.rc(usetex)):
        f = plt.figure(figsize=(16.0 * CM, (5.2 * len(rows) + 1.0) * CM), layout="constrained")
        f.get_layout_engine().set(w_pad=1 / 25.4, h_pad=1 / 25.4, hspace=0.02, wspace=0.02)
        axs = np.atleast_2d(f.subplots(len(rows), 3, sharey="row"))
        k = 0
        for i, row in enumerate(rows):
            for j, nm in enumerate(("omega", "control", "all")):
                ax = axs[i, j]
                for c in SFH_CLASSES:
                    if row == "al" and c not in ("q_lo", "q_hi"):
                        continue
                    if row == "main":
                        x = t; m, lo, hi, nn = S["main"][(nm, c)]
                    elif row == "arch":
                        x = S["t_arch"]; m, lo, hi, nn = S["arch_m"][(nm, c)]
                    else:
                        x = S["tq_grid"]; m, lo, hi, nn = S["al"][(nm, c)]
                    nmin = NMIN_TRACK
                    good = nn >= nmin
                    if row == "main":
                        good &= x <= t[r04] + 1e-6
                    if not good.any():
                        continue
                    ax.fill_between(x[good], lo[good], hi[good], color=SFH_COL[c], alpha=0.18, lw=0)
                    ax.plot(x[good], m[good], color=SFH_COL[c], ls=SFH_LS[c], lw=1.2,
                            label=f"{SFH_LABEL[c]}")
                if row in ("main", "arch"):
                    ax.set_yscale("log")
                    ax.set_ylim(*SFH_YLIM[row])
                    ax.set_xlim(0.0, float(t[r04]) + 0.2)
                    for ts in t_sel:
                        ax.axvline(ts, color="k", lw=0.5, ls=(0, (2, 1.5)))
                    ax.set_xlabel("cosmic time [Gyr]")
                else:
                    ax.axvline(0, color="k", lw=0.5, ls=(0, (2, 1.5)))
                    ax.set_xlabel(r"$t - t_{\rm quench}$ [Gyr]")
                if j == 0:
                    ax.set_ylabel(ylab[row])
                ax.text(0.04, 0.95, bf("(" + "abcdefghi"[k] + ")") + (f" {lab[nm]}" if i == 0 else ""),
                        transform=ax.transAxes, ha="left", va="top", fontsize=7, zorder=10,
                        bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
                k += 1
        hs = [Line2D([], [], color=SFH_COL[c], ls=SFH_LS[c], lw=1.2,
                     label=f"{SFH_LABEL[c]}") for c in SFH_CLASSES]
        f.legend(handles=hs, loc="outside lower center", ncols=4, fontsize=6.5, title=C.SIMS[R["sim"]] +
                 r" (mean, 68 \% bootstrap band)" if usetex else C.SIMS[R["sim"]] + " (mean, 68 % bootstrap band)",
                 title_fontsize=6.5)
        outdir = os.path.join(cd(root), "figures")
        for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
            f.savefig(os.path.join(outdir, f"fig_forward_cohorts_sfh.{ext}"), **kw)
        plt.close(f)
    print(f"  -> {outdir}/fig_forward_cohorts_sfh.{{pdf,png}}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# selection figure: the OMEGA box in parameter space, true and measured from the modelled lines (m25n512)
# ─────────────────────────────────────────────────────────────────────────────
SEL_FIGSIZE = (16.0 * CM, 11.4 * CM)
SEL_SFR = "log_sfr_ha"     # Kennicutt & Evans 2012 (log C = 41.27); "log_sfr_ha_bpass" = the grid's own low-Z constant


def selection_data(root, sim="cis25"):
    mem, _ = load_members(root, sim)
    L = pd.read_csv(os.path.join(od(root, sim), "omega_lines.csv"))
    keep = ["z_target", "galaxy_id", SEL_SFR, "oh12_te", "logNO_opt", "logNO_uv", "logCO_icf1"]
    g = mem.merge(L[keep], on=["z_target", "galaxy_id"], how="left")
    # N/O measured with the method OMEGA uses at that redshift (config.NO_METHOD_ZSPLIT; NO_method is blank)
    zsel = g.z.to_numpy(float)
    g["logNO_line"] = np.where(zsel < C.NO_METHOD_ZSPLIT, g.logNO_opt, g.logNO_uv)
    g["no_method"] = np.where(zsel < C.NO_METHOD_ZSPLIT, "optical", "uv")
    obs = pd.read_csv(os.path.join(root, os.path.basename(C.OBS_CSV)))
    obs["is_lim"] = obs["logNO_limit"].fillna("").astype(str).str.strip() != ""
    return g, obs


def selection_notes(g, obs, box):
    """Where the selected galaxies land once measured from their lines, against OMEGA's ranges."""
    s = g[g.in_omega]
    rng_obs = lambda c: (obs[c].min(), obs[c].max())  # noqa: E731
    det = obs[~obs.is_lim]
    out = {"n_pool": len(g), "n_sel": len(s), "n_sel_z": s.groupby("z_target").size().to_dict(),
           "n_sel_with_lines": int(np.isfinite(s[SEL_SFR]).sum())}
    pairs = [("SFR", "lsfr10", SEL_SFR, "logSFR_Ha"), ("O/H", "oh12_sfr", "oh12_te", "OH12_direct"),
             ("N/O", "logNO_sfr", "logNO_line", "logNO")]
    for lab, t, m, o in pairs:
        d = (s[m] - s[t]).to_numpy(float); d = d[np.isfinite(d)]
        lo, hi = rng_obs(o) if o != "logNO" else (det[o].min(), det[o].max())
        v = s[m].to_numpy(float); v = v[np.isfinite(v)]
        out[lab] = dict(meas_minus_true=pctl(d), meas=pctl(v), true=pctl(s[t]), omega_range=(lo, hi),
                        f_in_omega_range=float(np.mean((v >= lo) & (v <= hi))) if len(v) else np.nan,
                        omega_med=float(np.nanmedian(det[o] if o == "logNO" else obs[o])))
    return out


def fig_selection(root, usetex, sim="cis25"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    from omega_feasibility import make_statement_figure as V1
    g, obs = selection_data(root, sim)
    box = json.load(open(os.path.join(od(root, sim), "forward_cohorts_box.json")))["box"]
    notes = selection_notes(g, obs, box)
    pool, sel = g[~g.in_omega], g[g.in_omega]
    bf = (lambda s: rf"\textbf{{{s}}}") if usetex else (lambda s: rf"$\mathbf{{{s}}}$")
    cols = [  # (x true, y true, x line, y line, xlabel, ylabel top, ylabel bottom, box keys, obs x, obs y)
        ("log_mstar", "lsfr10", "log_mstar", SEL_SFR, r"$\log M_\star\ [{\rm M_\odot}]$",
         r"$\log {\rm SFR}_{10}\ [{\rm M_\odot\,yr^{-1}}]$", r"$\log {\rm SFR}({\rm H\alpha})\ [{\rm M_\odot\,yr^{-1}}]$",
         ("log_mstar", "lsfr10"), "logMstar", "logSFR_Ha"),
        ("log_mstar", "oh12_sfr", "log_mstar", "oh12_te", r"$\log M_\star\ [{\rm M_\odot}]$",
         r"$12+\log({\rm O/H})$, true", r"$12+\log({\rm O/H})_{T_e}$", ("log_mstar", "oh12_sfr"), "logMstar", "OH12_direct"),
        ("oh12_sfr", "logNO_cal", "oh12_te", "logNO_line", None,
         rf"$\log({{\rm N/O}})$, true ${NO_CAL:+.2f}$", r"$\log({\rm N/O})$, lines", ("oh12_sfr", "logNO_cal"),
         "OH12_direct", "logNO"),
    ]
    xl_bottom = [r"$\log M_\star\ [{\rm M_\odot}]$", r"$\log M_\star\ [{\rm M_\odot}]$", r"$12+\log({\rm O/H})_{T_e}$"]
    xl_top = [r"$\log M_\star\ [{\rm M_\odot}]$", r"$\log M_\star\ [{\rm M_\odot}]$", r"$12+\log({\rm O/H})$, true"]

    def draw_obs(ax, ox, oy):
        o = obs[np.isfinite(obs[ox]) & np.isfinite(obs[oy])]
        det = o[~o.is_lim] if oy == "logNO" else o
        ax.errorbar(det[ox], det[oy], xerr=[det[f"{ox}_errm"].fillna(0), det[f"{ox}_errp"].fillna(0)],
                    yerr=[det[f"{oy}_errm"].fillna(0), det[f"{oy}_errp"].fillna(0)], fmt="D", ms=3.6,
                    mfc="white", mec=V1.VERM, mew=0.9, ecolor=V1.VERM, elinewidth=0.6, capsize=0, zorder=7)
        if oy == "logNO":
            lim = o[o.is_lim]
            for _, p in lim.iterrows():
                ax.annotate("", xy=(p[ox], p[oy] - 0.17), xytext=(p[ox], p[oy]),
                            arrowprops=dict(arrowstyle="-|>", color=V1.VERM, lw=0.7, mutation_scale=5), zorder=7)
                ax.plot(p[ox], p[oy], "D", ms=3.6, mfc="white", mec=V1.VERM, mew=0.9, zorder=8)

    def draw_sim(ax, x, y):
        ax.scatter(pool[x], pool[y], s=2.5, c="#c4c4c4", lw=0, zorder=1, rasterized=True)
        for zt in (6, 7, 8):
            s = sel[sel.z_target == zt]
            ax.scatter(s[x], s[y], s=9, marker=V1.Z_MARK[zt], facecolor=V1.Z_COL[zt], edgecolor="white", lw=0.25,
                       zorder=4)

    with plt.rc_context(V1.rc(usetex)):
        f = plt.figure(figsize=SEL_FIGSIZE, layout="constrained")
        f.get_layout_engine().set(w_pad=1 / 25.4, h_pad=1 / 25.4, hspace=0.03, wspace=0.03)
        axs = f.subplots(2, 3)
        lims = {}
        for c, (xt, yt, xm, ym, _, ylt, ylb, bk, ox, oy) in enumerate(cols):
            for r, (x, y, ylab, xlab) in enumerate(((xt, yt, ylt, xl_top[c]), (xm, ym, ylb, xl_bottom[c]))):
                ax = axs[r, c]
                draw_sim(ax, x, y)
                draw_obs(ax, ox, oy)
                if r == 0:
                    (x0, x1), (y0, y1) = box[bk[0]], box[bk[1]]
                    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="k", lw=0.7, ls=(0, (3, 1.5)),
                                           zorder=6))
                ax.set_xlabel(xlab); ax.set_ylabel(ylab)
                ax.text(0.04, 0.95, bf("(" + "abcdef"[3 * r + c] + ")"), transform=ax.transAxes, ha="left", va="top",
                        fontsize=8)
            # same axis ranges in both rows of a column (true and measured on one footing)
            xs = np.concatenate([g[xt], g[xm], obs[ox]]); ys = np.concatenate([g[yt], g[ym], obs[oy]])
            xs, ys = xs[np.isfinite(xs)], ys[np.isfinite(ys)]
            xr = np.percentile(xs, [0.5, 99.8])
            # the SFR column: the pool's low-Halpha tail (bursty, few young particles) is cut at its 5th percentile
            yr = np.percentile(ys, [5 if c == 0 else 0.5, 99.8])
            pad = lambda a: (a[0] - 0.08 * np.ptp(a), a[1] + 0.08 * np.ptp(a))  # noqa: E731
            for r in (0, 1):
                axs[r, c].set_xlim(*pad(xr)); axs[r, c].set_ylim(*pad(yr))
            lims[c] = (pad(xr), pad(yr))
        axs[0, 0].text(0.96, 0.05, "SIMBA, true", transform=axs[0, 0].transAxes, ha="right", va="bottom", fontsize=7)
        axs[1, 0].text(0.96, 0.05, "SIMBA, from its lines", transform=axs[1, 0].transAxes, ha="right", va="bottom",
                       fontsize=7)
        hs = [Line2D([], [], ls="", marker="o", ms=2.2, mfc="#c4c4c4", mec="none",
                     label=f"{C.SIMS[sim]} star-forming centrals"),
              *[Line2D([], [], ls="", marker=V1.Z_MARK[zt], ms=3.4, mfc=V1.Z_COL[zt], mec="white", mew=0.3,
                       label=rf"OMEGA-like, $z\approx{zt}$ ($N={int((sel.z_target == zt).sum())}$)") for zt in (8, 7, 6)],
              Line2D([], [], ls="", marker="D", ms=3.4, mfc="white", mec=V1.VERM, mew=0.9, label="OMEGA"),
              Line2D([], [], color="k", lw=0.7, ls=(0, (3, 1.5)), label=r"selection box ($2\sigma$)")]
        f.legend(handles=hs, loc="outside lower center", ncols=3, fontsize=6.5, handletextpad=0.3, columnspacing=1.2,
                 labelspacing=0.25)
        outdir = os.path.join(cd(root), "figures"); os.makedirs(outdir, exist_ok=True)
        for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
            f.savefig(os.path.join(outdir, f"fig_forward_selection.{ext}"), **kw)
        plt.close(f)
    # notes
    n = notes
    L = ["# fig_forward_selection: the OMEGA-like selection in parameter space (m25n512)", "",
         f"Pool: {n['n_pool']} star-forming centrals (>= 30 stars, sSFR >= 0.2/t_H) at z = 7.96 / 7.05 / 5.93; "
         f"selected (±2σ box): {n['n_sel']} ({n['n_sel_z']}); with modelled lines: {n['n_sel_with_lines']}.",
         "Top row: the quantities the selection uses (true SFR10 from star ages, SFR-weighted gas O/H, N/O + "
         f"{NO_CAL:+.2f} dex); dashed = the box projected onto the panel (the other two dimensions also cut, so grey "
         "points inside a rectangle can be outside the box).",
         f"Bottom row: the same galaxies measured from their Synthesizer lines as OMEGA measures (lines.py, reference-U "
         f"grid): SFR = {SEL_SFR} (Kennicutt & Evans 2012, log C = 41.27); direct-Te O/H; N/O from [NII]/[OII] at "
         f"z < {C.NO_METHOD_ZSPLIT} and from NIV]+NIII]/OIII] above (OMEGA's NO_method is blank). No N/O calibration in "
         "the bottom row. Panels (a)/(d): y cut at the pool's 5th percentile (the low-Halpha tail of bursty, "
         "barely resolved galaxies continues below).", "",
         "| quantity | selected, true: median [16, 84] | selected, from lines | lines − true | OMEGA range (detections) | "
         "f(selected, lines) inside OMEGA range |", "|---|---|---|---|---|---|"]
    for lab in ("SFR", "O/H", "N/O"):
        q = n[lab]
        L.append(f"| {lab} | {_fmt_q(q['true'], False)} | {_fmt_q(q['meas'], False)} | "
                 f"{_fmt_q(q['meas_minus_true'], False)} | [{q['omega_range'][0]:.2f}, {q['omega_range'][1]:.2f}] "
                 f"(median {q['omega_med']:.2f}) | {q['f_in_omega_range']:.2f} |")
    p = os.path.join(cd(root), "figures", "fig_forward_selection_notes.md")
    save_text(p, "\n".join(L) + "\n")
    print("\n".join(L), flush=True)
    print(f"  -> {outdir}/fig_forward_selection.{{pdf,png}}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", required=True,
                    choices=["select", "walk", "sfh_arch", "particles", "collect", "stats", "figure", "selfig"])
    ap.add_argument("--root", default=C.REPO)
    ap.add_argument("--path-prefix", default="")
    ap.add_argument("--sims", nargs="+", default=["cis25"])
    ap.add_argument("--snaps", nargs="+", type=int, default=None, help="particles: snapshots to do (default: all)")
    ap.add_argument("--ntasks", type=int, default=1, help="particles: split the snapshots over this many array tasks")
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--links", default="starid", choices=["starid", "catalogue"], help="walk: descendant links")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(C.SEED)
    for sim in a.sims:
        if "select" in a.stage:
            select(a.root, a.path_prefix, sim, rng)
        if "walk" in a.stage:
            walk(a.root, a.path_prefix, sim, a.links)
        if "sfh_arch" in a.stage:
            sfh_arch(a.root, sim)
        if "particles" in a.stage:
            T = load_tracks(a.root, sim)
            sn = [int(s) for s in T["snaps"] if s <= SNAP_Z04] if a.snaps is None else a.snaps
            particles(a.root, sim, sn[a.task::a.ntasks])
        if "collect" in a.stage:
            collect(a.root, sim)
    if "selfig" in a.stage:
        from omega_feasibility import make_statement_figure as V1
        fig_selection(a.root, V1.tex_ok())
    if "stats" in a.stage or "figure" in a.stage:
        R_all = {sim: compute(a.root, sim, rng) for sim in a.sims}
        if "stats" in a.stage:
            for sim, R in R_all.items():
                save_csv(R["qtab"], os.path.join(cd(a.root), f"forward_cohorts_{sim}_quantities.csv"))
                rows = []
                for nm, (F, ns) in R["stack"].items():
                    for r in range(len(R["T"]["snaps"])):
                        rows.append(dict(cohort=nm, snap=int(R["T"]["snaps"][r]), z=float(R["T"]["z"][r]),
                                         t_gyr=float(R["T"]["t_gyr"][r]), n_started=int(ns[r]),
                                         **{f"f_{s}": float(F[r, k]) for k, s in enumerate(STATES)}))
                save_csv(pd.DataFrame(rows), os.path.join(cd(a.root), f"forward_cohorts_{sim}_fractions.csv"))
            p = os.path.join(cd(a.root), "forward_cohorts.md")
            save_text(p, write_md(R_all, a.root))
            print(f"  -> {p}", flush=True)
        if "figure" in a.stage:
            from omega_feasibility import make_statement_figure as V1
            fig(R_all, a.root, V1.tex_ok())


if __name__ == "__main__":
    main()
