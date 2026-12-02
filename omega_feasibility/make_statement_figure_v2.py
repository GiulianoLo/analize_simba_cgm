"""fig_omega_evolution: what SIMBA adds between OMEGA (z~6-8) and the ALMA quiescent galaxies (z~0.4).

Stages (run in this order; v1, make_statement_figure.py, is untouched):

    build   per-snapshot ISM quantities along the main branches that build_catalogue / forward.py already traced
            (omega_tracks.npz = backward from the z~0.4 quiescent centrals, omega_forward_tracks.npz = forward from
            the resolved z~6-8 analogues). Reads only catalogue columns (caesar), every snapshot from TRACK_SNAP_MIN
            to LOWZ_SNAP. -> output/<sim>/omega_feasibility/omega_evolution_tracks.npz
    check   Step 0 go / no-go: N per class per snapshot, completeness of the backward progenitors, Cliff's delta
            (compact vs disky) with bootstrap 68 % intervals per quantity per snapshot, z_div, the ALMA column mapping.
            -> output/omega_feasibility/evolution_check.md (+ printed)
    figure  the three-panel figure (after the go / no-go).

    python -m omega_feasibility.make_statement_figure_v2 --stage build --root <repo> [--sims cis100 cis25]
    python -m omega_feasibility.make_statement_figure_v2 --stage check --root <repo>

--root: the repository copy that holds output/ and config/simulations.json (e.g. the gvfs mount of the cluster repo).
--path-prefix: prepended to the catalogue paths of config/simulations.json (e.g. the gvfs mount of /mnt/home).

Quantities (all from the caesar catalogue, the same columns as build_catalogue.CAT_COLS):
    f_H2   = M_H2 / M*        caesar masses.H2 = 0.76 m_gas f_H2 (hydrogen only, no helium); see HE_FACTOR
    f_dust = M_dust / M*      caesar masses.dust
    DGR    = M_dust / M_H2    the ALMA convention (logDGR = log M_dust / M_mol in the ALMA table)
    OH12   = 12 + log(O/H) from the SFR-weighted metallicity, histories.properties.gas_oh12 (Z-scaled, Asplund+09);
             at the three z~6-8 snapshots the per-particle true O/H (oh12_sfr) exists and is compared in `check`
    sSFR   = SFR / M*         caesar sfr (instantaneous gas SFR)
    burst  = SFR / SFR_100    caesar sfr over sfr_100 (the archaeological SFR10 exists only at z~6-8)
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omega_feasibility import config as C  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# knobs
# ─────────────────────────────────────────────────────────────────────────────
EVO_COLS = {  # our name -> caesar galaxy_data path (dicts/ or top level)
    "mstar": "dicts/masses.stellar", "mh2": "dicts/masses.H2", "mdust": "dicts/masses.dust",
    "mgas": "dicts/masses.gas", "sfr": "sfr", "sfr_100": "sfr_100", "z_sfr": "dicts/metallicities.sfr_weighted",
    "nstar": "nstar", "central": "central",
}
QUANTS = ["f_h2", "f_dust", "dgr", "oh12", "ssfr", "burst"]
Q_LABEL = {"f_h2": "M_H2/M*", "f_dust": "M_dust/M*", "dgr": "M_dust/M_H2", "oh12": "12+log(O/H)",
           "ssfr": "sSFR", "burst": "SFR/SFR100"}
HE_FACTOR = 1.36           # multiply SIMBA's M_H2 by this: the ALMA M_mol uses an alpha_CO that includes He (user, 2026-11-19)
DELTA_MEDIUM = 0.33        # |Cliff's delta| of a "medium" effect (Romano+06)
COMPLETE_FRAC = C.RES_FRACTION   # a backward class is complete at a snapshot when >= this fraction has a progenitor
NMIN_CLASS = 10            # fewer galaxies per class than this: no delta
N_BOOT_CHECK = 1000
ALMA_CSV = "ALMAC11_sed_ism_modeling_results.csv"


def sim_paths(root, sim, prefix=""):
    cfg = json.load(open(os.path.join(root, "config", "simulations.json")))["simulations"][sim]
    cat = cfg.get("catalog_dir") or os.path.join(cfg["data_dir"], "Groups")
    return lambda snap: prefix + os.path.join(cat, cfg["file_format"].format(snap=int(snap)))


def read_cat(path):
    with h5py.File(path, "r") as f:
        g = f["galaxy_data"]
        out = {k: (g[v][:].astype(float) if v in g else np.full(len(g["sfr"]), np.nan)) for k, v in EVO_COLS.items()}
        out["_z"] = float(f["simulation_attributes"].attrs["redshift"])
    return out


def save_npz(path, **arrs):
    """np.savez to a local temp file, then copy (gvfs refuses some flush patterns)."""
    fd, tmp = tempfile.mkstemp(suffix=".npz"); os.close(fd)
    np.savez(tmp, **arrs)
    shutil.copyfile(tmp, path + ".partial"); os.replace(path + ".partial", path); os.remove(tmp)


# ─────────────────────────────────────────────────────────────────────────────
# build
# ─────────────────────────────────────────────────────────────────────────────

def build(sim, root, prefix):
    od = os.path.join(root, "output", sim, "omega_feasibility")
    B = dict(np.load(os.path.join(od, "omega_tracks.npz")))
    F = dict(np.load(os.path.join(od, "omega_forward_tracks.npz")))
    snaps = np.arange(C.TRACK_SNAP_MIN, C.LOWZ_SNAP + 1)
    b_row = {int(s): i for i, s in enumerate(B["snaps"])}
    f_row = {int(s): i for i, s in enumerate(F["snaps"])}
    nb, nf = B["gid"].shape[1], F["d_gid"].shape[1]
    out = {f"b_{k}": np.full((len(snaps), nb), np.nan) for k in EVO_COLS}
    out.update({f"f_{k}": np.full((len(snaps), nf), np.nan) for k in EVO_COLS})
    zz = np.full(len(snaps), np.nan)
    cat = sim_paths(root, sim, prefix)
    t0 = time.time()
    for r, sn in enumerate(snaps):
        c = read_cat(cat(sn)); zz[r] = c.pop("_z")
        for tag, gid in (("b", B["gid"][b_row[sn]] if sn in b_row else None),
                         ("f", F["d_gid"][f_row[sn]] if sn in f_row else None)):
            if gid is None:
                continue
            ok = np.isfinite(gid); ii = gid[ok].astype(int)
            for k, v in c.items():
                out[f"{tag}_{k}"][r, ok] = v[ii]
        if r % 10 == 0 or sn == snaps[-1]:
            print(f"  [{sim}] snap {sn:03d} z={zz[r]:.2f}  {time.time() - t0:.0f} s", flush=True)
    path = os.path.join(od, "omega_evolution_tracks.npz")
    save_npz(path, snaps=snaps, z=zz, b_ids=B["ids"], b_qclass=B["qclass"], f_anchor_snap=F["anchor_snap"],
             f_anchor_id=F["anchor_id"], f_gid129=F["d_gid"][f_row[C.LOWZ_SNAP]], **out)
    print(f"  -> {path}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# derived quantities, classes
# ─────────────────────────────────────────────────────────────────────────────

def quantities(E, tag):
    g = lambda k: E[f"{tag}_{k}"]  # noqa: E731
    ms = g("mstar"); mh2 = g("mh2") * HE_FACTOR
    with np.errstate(all="ignore"):
        q = {"f_h2": mh2 / ms, "f_dust": g("mdust") / ms, "dgr": np.where(mh2 > 0, g("mdust") / mh2, np.nan),
             "oh12": np.where(g("z_sfr") > 0, 8.69 + np.log10(g("z_sfr") / 0.0134), np.nan),
             "ssfr": g("sfr") / ms, "burst": np.where(g("sfr_100") > 0, g("sfr") / g("sfr_100"), np.nan)}
    for k in q:
        q[k][~(ms > 0)] = np.nan
    return q


def load_all(root, sim):
    od = os.path.join(root, "output", sim, "omega_feasibility")
    E = dict(np.load(os.path.join(od, "omega_evolution_tracks.npz")))
    low = pd.read_csv(os.path.join(od, "omega_lowz.csv")).set_index("galaxy_id")
    hz = pd.read_csv(os.path.join(od, "omega_highz.csv"))
    m = pd.read_csv(os.path.join(od, "omega_matches.csv"))
    # fate of every forward track at z~0.4: the class of its main descendant at LOWZ_SNAP
    t_h = None
    from astropy.cosmology import FlatLambdaCDM
    t_h = FlatLambdaCDM(H0=68, Om0=0.3, Ob0=0.048).age(float(low.z.iloc[0])).value * 1e9
    g129 = E["f_gid129"]
    fate = np.full(len(g129), "merged", dtype="U8")
    ok = np.isfinite(g129)
    d = low.loc[g129[ok].astype(int)]
    ssfr = (d.sfr / d.mstar).to_numpy()
    f = np.where(d.qclass.fillna("").to_numpy() != "", d.qclass.fillna("").to_numpy(),
                 np.where(~d.central.to_numpy(), "sat", np.where(ssfr >= C.Q_PASSIVE_FACTOR / t_h, "sf", "q_low")))
    fate[ok] = f
    return E, low, hz, m, fate


# ─────────────────────────────────────────────────────────────────────────────
# Cliff's delta
# ─────────────────────────────────────────────────────────────────────────────

def cliffs(a, b):
    """P(a > b) - P(a < b), ties counted half, via sorting (O(n log n))."""
    bs = np.sort(b)
    lo = np.searchsorted(bs, a, "left"); hi = np.searchsorted(bs, a, "right")
    return float((lo.sum() - (len(b) - hi).sum()) / (len(a) * len(b)))


def cliffs_boot(a, b, rng, n=N_BOOT_CHECK):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < NMIN_CLASS or len(b) < NMIN_CLASS:
        return np.nan, np.nan, np.nan, len(a), len(b)
    d = cliffs(a, b)
    bs = [cliffs(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]) for _ in range(n)]
    lo, hi = np.percentile(bs, [16, 84])
    return d, lo, hi, len(a), len(b)


def z_div(z, d):
    """Highest redshift below which |delta| > DELTA_MEDIUM at every snapshot (scan up from the lowest z)."""
    o = np.argsort(z)
    zd = np.nan
    for i in o:
        if np.isfinite(d[i]) and abs(d[i]) > DELTA_MEDIUM:
            zd = z[i]
        else:
            break
    return zd


# ─────────────────────────────────────────────────────────────────────────────
# check (Step 0)
# ─────────────────────────────────────────────────────────────────────────────

def check(root, sims, out_md):
    rng = np.random.default_rng(C.SEED)
    L = ["# fig_omega_evolution: Step 0 (data and go / no-go)", ""]
    say = lambda s="": (L.append(s), print(s))  # noqa: E731
    say(f"HE_FACTOR = {HE_FACTOR} (SIMBA M_H2 = caesar masses.H2 x this); |delta| threshold {DELTA_MEDIUM}; "
        f"bootstrap {N_BOOT_CHECK}; backward class complete when >= {COMPLETE_FRAC:.0%} have a progenitor with "
        f">= {C.N_STAR_MIN} star particles")
    res = {}
    for sim in sims:
        E, low, hz, m, fate = load_all(root, sim)
        z = E["z"]; snaps = E["snaps"]
        run = C.SIMS[sim]
        say(); say(f"## {run}")
        # ---- backward
        cls = E["b_qclass"]
        nst = E["b_nstar"]
        has = np.isfinite(E["b_mstar"]) & (nst >= C.N_STAR_MIN)
        qb = quantities(E, "b")
        say(); say(f"### backward: main progenitors of the z~{z[-1]:.2f} quiescent centrals "
                   f"({(cls == 'compact').sum()} compact + {(cls == 'disky').sum()} disky)")
        comp = {c: has[:, cls == c].mean(1) for c in ("compact", "disky")}
        first_complete = {c: z[np.where(comp[c] >= COMPLETE_FRAC)[0][0]] if (comp[c] >= COMPLETE_FRAC).any() else np.nan
                          for c in comp}
        # complete from the lowest z upward, continuously
        zc = {}
        for c in comp:
            okc = comp[c] >= COMPLETE_FRAC
            k = len(okc) - 1
            while k >= 0 and okc[k]:
                k -= 1
            zc[c] = z[k + 1] if k + 1 < len(z) else np.nan
        say(f"complete (>= {COMPLETE_FRAC:.0%} with a resolved progenitor, continuously from z~0.4) up to: "
            f"compact z = {zc['compact']:.2f}, disky z = {zc['disky']:.2f}")
        # ---- forward
        fa = E["f_anchor_snap"]; fid = E["f_anchor_id"]
        zmap = {sn: zt for zt, sn in C.HIGHZ_SNAPS.items()}
        mm = m[m.sim == sim]
        matched = np.zeros(len(fid), bool)
        for zt, sn in C.HIGHZ_SNAPS.items():
            ids = set(mm.loc[mm.zt == zt, "galaxy_id"])
            matched |= (fa == sn) & np.isin(fid, list(ids))
        qf = quantities(E, "f")
        say(); say("### forward: resolved z~6-8 star-forming analogues, fate of the main descendant at z~0.4")
        rows = []
        for lab, sel in (("all resolved", np.ones(len(fid), bool)), ("matched to OMEGA (K=10, M*+SFR10+O/H)", matched)):
            for zt, sn in C.HIGHZ_SNAPS.items():
                s = sel & (fa == sn)
                u, cts = np.unique(fate[s], return_counts=True)
                cc = dict(zip(u, cts))
                rows.append(dict(sample=lab, z=zt, N=int(s.sum()), compact=cc.get("compact", 0), disky=cc.get("disky", 0),
                                 sf=cc.get("sf", 0), q_lowmass=cc.get("q_low", 0), satellite=cc.get("sat", 0),
                                 merged=cc.get("merged", 0)))
        say(pd.DataFrame(rows).to_markdown(index=False))
        say("(merged = the branch ends before z~0.4; satellite = descendant is a satellite; q_lowmass = quiescent central "
            "below log M* 10; sf = central with sSFR >= 0.2/t_H)")
        # ---- N per class per snapshot (every 10th snapshot + the key ones), completeness
        say(); say("### N per class per snapshot (b = backward with >= 30 stars / class size; f = forward alive, all resolved)")
        key = sorted(set(list(range(0, len(snaps), 8)) + [len(snaps) - 1] +
                         [int(np.where(snaps == sn)[0][0]) for sn in C.HIGHZ_SNAPS.values()]))
        t = []
        for r in key:
            t.append(dict(snap=int(snaps[r]), z=round(float(z[r]), 2),
                          b_compact=f"{has[r, cls == 'compact'].sum()}/{(cls == 'compact').sum()}",
                          b_disky=f"{has[r, cls == 'disky'].sum()}/{(cls == 'disky').sum()}",
                          b_complete="yes" if min(comp['compact'][r], comp['disky'][r]) >= COMPLETE_FRAC else "NO",
                          f_compact=int(np.isfinite(E['f_mstar'][r, fate == 'compact']).sum()),
                          f_disky=int(np.isfinite(E['f_mstar'][r, fate == 'disky']).sum()),
                          f_sf=int(np.isfinite(E['f_mstar'][r, fate == 'sf']).sum())))
        say(pd.DataFrame(t).to_markdown(index=False))
        # ---- Cliff's delta per quantity per snapshot
        D = {}
        for tag, q, ca, cb in (("backward", qb, has & (cls == "compact")[None], has & (cls == "disky")[None]),
                               ("forward", qf, np.isfinite(E["f_mstar"]) & (fate == "compact")[None],
                                np.isfinite(E["f_mstar"]) & (fate == "disky")[None])):
            D[tag] = {}
            for k in QUANTS:
                arr = np.array([cliffs_boot(q[k][r][ca[r]], q[k][r][cb[r]], rng) for r in range(len(snaps))])
                D[tag][k] = arr
        say(); say("### Cliff's delta (compact vs disky; > 0 = compact higher), 68 % bootstrap, selected snapshots")
        for tag in D:
            t = []
            for r in key:
                row = dict(z=round(float(z[r]), 2))
                for k in QUANTS:
                    d, lo, hi, na, nb_ = D[tag][k][r]
                    row[Q_LABEL[k]] = "" if not np.isfinite(d) else f"{d:+.2f} [{lo:+.2f},{hi:+.2f}]"
                row["n_c/n_d (f_H2)"] = f"{int(D[tag]['f_h2'][r][3])}/{int(D[tag]['f_h2'][r][4])}"
                t.append(row)
            say(); say(f"**{tag}**"); say(pd.DataFrame(t).to_markdown(index=False))
            zd = {Q_LABEL[k]: z_div(z, D[tag][k][:, 0]) for k in QUANTS}
            mx = {Q_LABEL[k]: np.nanmax(np.abs(D[tag][k][:, 0])) for k in QUANTS}
            say("z_div: " + ", ".join(f"{k} {v:.2f}" if np.isfinite(v) else f"{k} none" for k, v in zd.items()))
            say("max |delta| over all snapshots: " + ", ".join(f"{k} {v:.2f}" for k, v in mx.items()))
        # ---- Z-scaled vs true O/H at z~6-8
        say(); say("### O/H proxy check (z~6-8 resolved SF centrals): gas_oh12(Z_sfr) - true per-particle oh12_sfr")
        for zt in C.HIGHZ_SNAPS:
            h = hz[(hz.z_target == zt) & hz.resolved & hz.central & (hz.sfr > 0)]
            dd = (h.oh12_caesar - h.oh12_sfr).dropna()
            say(f"- z~{zt}: N={len(dd)}, median {dd.median():+.3f}, 16-84 % {dd.quantile(.16):+.3f}..{dd.quantile(.84):+.3f}")
        res[sim] = dict(D=D, z=z)
    with open(out_md, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"-> {out_md}")
    return res


# ─────────────────────────────────────────────────────────────────────────────
# figure
# ─────────────────────────────────────────────────────────────────────────────
CM = 1 / 2.54
FIGSIZE = (16.0 * CM, 6.0 * CM)
WIDTHS = (1.25, 1.25, 0.9)
# Okabe-Ito
COL = {"compact": "#0072B2", "disky": "#CC79A7"}
LS = {"compact": "-", "disky": (0, (4, 1.6))}
GREY, GREY_LIGHT, INK = "#5f5f5f", "#a8a8a8", "#111111"
OMEGA_BAND, ALMA_BAND, OMEGA_TICK = "#f9d9b3", "#cde7dc", "#D55E00"
ALMA_COL = "#009E73"
Z_LIM = (12.0, 0.3)
Z_TICKS = [0.3, 1, 2, 3, 4, 6, 8, 12]
T_TICKS = [0.5, 1, 2, 4, 6, 8, 10]          # Gyr (Planck18)
MEGATRON_ZMIN = 8.5
OMEGA_Z = (6.0, 8.0)
ALMA_Z = (0.33, 0.435)
SMOOTH_DELTA = 5           # z_div: running median of delta(z) over this many snapshots
TE_XMAX = 0.8              # panel (c) x cut [dex]
FLOOR = {"f_h2": 10 ** -4.0, "f_dust": 10 ** -9.5}   # values at / below are drawn at the floor (zeros included)


def delta_table(q, ca, cb, rng, nboot=N_BOOT_CHECK):
    return {k: np.array([cliffs_boot(q[k][r][ca[r]], q[k][r][cb[r]], rng, nboot) for r in range(q[k].shape[0])])
            for k in QUANTS}


def z_div_peak(z, d, w=SMOOTH_DELTA):
    """Highest z of the continuous run of |delta_smooth| > DELTA_MEDIUM (same sign) that holds the peak |delta_smooth|."""
    n = len(d); ds = np.full(n, np.nan)
    for i in range(n):
        v = d[max(0, i - w // 2):i + w // 2 + 1]
        v = v[np.isfinite(v)]
        ds[i] = np.median(v) if len(v) >= max(1, w // 2 + 1) else np.nan
    if not np.isfinite(ds).any() or np.nanmax(np.abs(ds)) <= DELTA_MEDIUM:
        return np.nan, np.nan, ds
    p = int(np.nanargmax(np.abs(ds))); sg = np.sign(ds[p])
    o = np.argsort(z)                          # ascending z
    pos = int(np.where(o == p)[0][0])
    hi = pos
    while hi + 1 < len(o) and np.isfinite(ds[o[hi + 1]]) and ds[o[hi + 1]] * sg > DELTA_MEDIUM:
        hi += 1
    lo = pos
    while lo - 1 >= 0 and np.isfinite(ds[o[lo - 1]]) and ds[o[lo - 1]] * sg > DELTA_MEDIUM:
        lo -= 1
    return float(z[o[hi]]), float(z[o[lo]]), ds


def pct(v, floor=None):
    v = v[np.isfinite(v)]
    if not len(v):
        return np.full(3, np.nan)
    p = np.percentile(v, [16, 50, 84])
    return np.maximum(p, floor) if floor else p


def alma_load(root):
    a = pd.read_csv(os.path.join(root, ALMA_CSV))
    ms, ems = a["Mstar[Msun]"].to_numpy(float), np.log(10) * a["logMstar_err"].to_numpy(float)
    out = pd.DataFrame({"id": a["ID"], "z": a["z"].astype(float)})
    for k, col in (("f_h2", "M_mol [Msun]"), ("f_dust", "M_dust [Msun]")):
        m, e = a[col].to_numpy(float), a[col.replace(" [", "_err [")].to_numpy(float)
        r = m / ms
        er = r * np.sqrt((e / m) ** 2 + ems ** 2)
        out[k] = r
        out[f"{k}_up"] = er
        out[f"{k}_dn"] = np.minimum(er, 0.9 * r)          # lower bar capped at -1 dex
        out[f"{k}_capped"] = er >= 0.9 * r
    return out


def fig(root, sim, outdir, usetex):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, LogLocator
    from astropy.cosmology import Planck18
    from omega_feasibility import make_statement_figure as V1

    rng = np.random.default_rng(C.SEED)
    E, low, hz, m, fate = load_all(root, sim)
    z = E["z"]; cls = E["b_qclass"]
    has = np.isfinite(E["b_mstar"]) & (E["b_nstar"] >= C.N_STAR_MIN)
    qb, qf = quantities(E, "b"), quantities(E, "f")
    cm = {c: has & (cls == c)[None] for c in ("compact", "disky")}
    comp = {c: has[:, cls == c].mean(1) for c in cm}
    okc = np.minimum(comp["compact"], comp["disky"]) >= COMPLETE_FRAC
    k = len(okc) - 1
    while k >= 0 and okc[k]:
        k -= 1
    z_complete = float(z[k + 1])
    D = delta_table(qb, cm["compact"], cm["disky"], rng)
    zdiv = {q: z_div_peak(z, D[q][:, 0]) for q in QUANTS}
    alive_f = np.isfinite(E["f_mstar"])
    n_cls = {c: cm[c].sum(1) for c in cm}
    # prediction: every resolved z~6-8 analogue at its own snapshot
    arow = {int(s): i for i, s in enumerate(E["snaps"])}
    rows = np.array([arow[int(s)] for s in E["f_anchor_snap"]])
    pred = {q: qf[q][rows, np.arange(len(rows))] for q in ("f_h2", "f_dust", "dgr")}
    alma = alma_load(root)
    obs = pd.read_csv(os.path.join(root, os.path.basename(C.OBS_CSV)))
    notes = dict(sim=sim, run=C.SIMS[sim], z=z, n_cls=n_cls, comp=comp, z_complete=z_complete, D=D, zdiv=zdiv,
                 pred=pred, anchor_snap=E["f_anchor_snap"], fate=fate, alma=alma, obs_z=obs["z"].to_numpy(float))

    fwd = lambda x: np.log10(1 + np.asarray(x, float))  # noqa: E731
    inv = lambda y: 10 ** np.asarray(y, float) - 1       # noqa: E731
    t_of_z = lambda zz: Planck18.age(zz).value          # noqa: E731
    zgrid = np.logspace(np.log10(0.2), np.log10(20), 4000)
    z_of_t = lambda t: np.interp(t, t_of_z(zgrid)[::-1], zgrid[::-1])  # noqa: E731

    def xaxis(ax, top_labels):
        ax.set_xscale("function", functions=(fwd, inv))
        ax.set_xlim(*Z_LIM)
        ax.xaxis.set_major_locator(FixedLocator(Z_TICKS))
        ax.xaxis.set_minor_locator(FixedLocator([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.5, 2.5, 5, 7, 9, 10, 11]))
        ax.set_xticklabels([f"{t:g}" for t in Z_TICKS])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="both", top=False)
        tw = ax.twiny()
        tw.set_xscale("function", functions=(fwd, inv)); tw.set_xlim(*Z_LIM)
        tw.xaxis.set_major_locator(FixedLocator(z_of_t(np.array(T_TICKS))))
        tw.xaxis.set_minor_locator(NullLocator())
        tw.tick_params(axis="x", which="both", direction="in")
        if top_labels:
            tw.set_xticklabels([f"{t:g}" for t in T_TICKS])
            tw.set_xlabel("cosmic time [Gyr]", labelpad=2)
        else:
            tw.set_xticklabels([])
        ax.set_xlabel("redshift")
        return tw

    def panel_track(ax, q, ylab, letter, top_labels):
        tw = xaxis(ax, top_labels)
        ax.set_yscale("log")
        fl = FLOOR[q]
        ax.axvspan(*OMEGA_Z, color=OMEGA_BAND, lw=0, zorder=0)
        ax.axvspan(*ALMA_Z, color=ALMA_BAND, lw=0, zorder=0)
        for c in ("compact", "disky"):
            P = np.array([pct(qb[q][r][cm[c][r]], fl) if n_cls[c][r] >= NMIN_CLASS else np.full(3, np.nan)
                          for r in range(len(z))])
            notes[f"track_{q}_{c}"] = P
            ok = np.isfinite(P[:, 1])
            inc = ok & (z > z_complete + 1e-6); good = ok & (z <= z_complete + 1e-6)
            # incomplete part grey (joined to the complete part at z_complete)
            j = inc.copy()
            if good.any():
                j[np.where(good)[0][0]] = True
            ax.fill_between(z[j], P[j, 0], P[j, 2], color=GREY_LIGHT, alpha=0.22, lw=0, zorder=1)
            ax.plot(z[j], P[j, 1], color=GREY_LIGHT, ls=LS[c], lw=1.1, zorder=3)
            ax.fill_between(z[good], P[good, 0], P[good, 2], color=COL[c], alpha=0.2, lw=0, zorder=1)
            ax.plot(z[good], P[good, 1], color=COL[c], ls=LS[c], lw=1.3, zorder=4,
                    label=f"{c} quiescent")
        # still star-forming at z~0.4 (forward analogues): median only
        sf = alive_f & (fate == "sf")[None]
        Ps = np.array([np.nanmedian(np.maximum(qf[q][r][sf[r]], fl)) if sf[r].sum() >= NMIN_CLASS else np.nan
                       for r in range(len(z))])
        notes[f"track_{q}_sf"] = Ps
        ax.plot(z, Ps, color=GREY, ls=(0, (1, 1.2)), lw=0.8, zorder=2, label="star-forming")
        # prediction box at the OMEGA epoch
        pv = pct(pred[q], fl)
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((OMEGA_Z[0], pv[0]), OMEGA_Z[1] - OMEGA_Z[0], pv[2] - pv[0], fill=False, ec=INK,
                               lw=0.6, zorder=6))
        # OMEGA redshifts: ticks on the bottom axis
        for zz in notes["obs_z"]:
            ax.plot([zz, zz], [0, 0.045], transform=ax.get_xaxis_transform(), color=OMEGA_TICK, lw=0.8, zorder=7,
                    clip_on=False)
        # ALMA
        a = alma
        y = np.maximum(a[q].to_numpy(float), fl)
        ax.errorbar(a.z, y, yerr=[a[f"{q}_dn"], a[f"{q}_up"]], fmt="D", ms=2.4, mfc=ALMA_COL, mec=INK, mew=0.3,
                    ecolor=ALMA_COL, elinewidth=0.5, capsize=0, zorder=8, label="ALMA")
        # divergence marker
        zd = zdiv[q][0]
        if np.isfinite(zd):
            ax.plot([zd, zd], [0.06, 0.16], transform=ax.get_xaxis_transform(), color=INK, lw=0.8, zorder=7)
            ax.text(inv(fwd(zd) - 0.012), 0.11, "tracks\nseparate", transform=ax.get_xaxis_transform(), ha="left",
                    va="center", fontsize=6, color=INK, linespacing=0.9)
        ax.set_ylabel(ylab)
        ax.text(0.97, 0.965, letter, transform=ax.transAxes, ha="right", va="top", fontsize=9)
        return tw, pv

    with plt.rc_context(V1.rc(usetex)):
        f = plt.figure(figsize=FIGSIZE, layout="constrained")
        f.get_layout_engine().set(w_pad=1 / 25.4, h_pad=1 / 25.4, wspace=0.02)
        axa, axb, axc = f.subplots(1, 3, gridspec_kw={"width_ratios": WIDTHS})
        bf = (lambda s: rf"\textbf{{{s}}}") if usetex else (lambda s: rf"$\mathbf{{{s}}}$")
        twa, pva = panel_track(axa, "f_h2", r"$M_{\rm H_2}/M_\star$", bf("(a)"), True)
        twb, pvb = panel_track(axb, "f_dust", r"$M_{\rm dust}/M_\star$", bf("(b)"), False)
        notes["ylim"] = {}
        for ax, q in ((axa, "f_h2"), (axb, "f_dust")):
            vals = [notes[f"track_{q}_{c}"][:, i] for c in ("compact", "disky") for i in (0, 2)]
            vals += [alma[q].to_numpy(float), notes[f"track_{q}_sf"]]
            v = np.concatenate([np.ravel(x) for x in vals]); v = v[np.isfinite(v) & (v > FLOOR[q] * 1.01)]
            lo, hi = np.log10(v.min()), np.log10(v.max())
            head = {"f_h2": 1.9, "f_dust": 1.2}[q]          # room for the coverage bars / band labels
            yl = (10 ** (np.floor((lo - 0.1) * 2) / 2), 10 ** (np.ceil((hi + head) * 2) / 2))
            ax.set_ylim(*yl); notes["ylim"][q] = yl
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
        # coverage bars (panel a): MEGATRON ends before the OMEGA band; SIMBA from its first resolved snapshot
        z_first = float(z[np.isfinite(E["f_mstar"]).any(1)][0])
        notes["z_first"] = z_first
        for zz0, zz1, yf, lab, xt, ha in ((Z_LIM[0], MEGATRON_ZMIN, 0.945, r"MEGATRON ($z>8.5$)", Z_LIM[0], "left"),
                                          (z_first, Z_LIM[1], 0.80, "SIMBA (this work)", 0.33, "right")):
            axa.plot([zz0, zz1], [yf, yf], transform=axa.get_xaxis_transform(), color=GREY, lw=1.6,
                     solid_capstyle="butt", zorder=9)
            axa.text(xt if ha == "right" else 11.5, yf + (0.015 if ha == "right" else -0.025), lab,
                     transform=axa.get_xaxis_transform(), ha=ha, va="bottom" if ha == "right" else "top",
                     fontsize=6.5, color=GREY)
        # band labels: above panel (b) (its top axis carries no tick labels)
        import matplotlib.transforms as mtr
        xm = inv((fwd(OMEGA_Z[0]) + fwd(OMEGA_Z[1])) / 2)
        axb.text(xm, 1.02, "OMEGA (JWST)", transform=axb.get_xaxis_transform(), ha="center", va="bottom",
                 fontsize=6.5, color="#b5651d")
        axb.text(1.0, 1.10, "ALMA (Lorenzon+25b)", transform=axb.transAxes, ha="right", va="bottom", fontsize=6.5,
                 color="#2f7f62")
        arrow = r"$\rightarrow$"
        axb.text(OMEGA_Z[1] + 0.3, pvb[2] * 10 ** 0.35, f"prediction {arrow} NOEMA/ALMA\n(project A)", fontsize=6,
                 ha="left", va="bottom", color=INK, linespacing=0.95)
        axa.text(OMEGA_Z[1] + 0.3, pva[2] * 10 ** 0.12, "prediction", fontsize=6, ha="left", va="bottom", color=INK)
        h, l = axa.get_legend_handles_labels()
        from matplotlib.lines import Line2D
        h.append(Line2D([], [], color=GREY_LIGHT, lw=1.1)); l.append("incomplete")
        axb.legend(h, l, loc="lower left", fontsize=6.5, handlelength=1.8, borderaxespad=0.4,
                   title=r"fate at $z\approx0.4$:", title_fontsize=6.5, alignment="left")
        # (c)
        g, _obs, nodes, _meta = V1.load(sim)
        vu_p = os.path.join(C.out_dir(sim), "omega_lines_variedU_strom_med.csv")
        vu = pd.read_csv(vu_p) if os.path.exists(vu_p) else None
        panel_c(axc, g, nodes, vu, usetex, notes, rng, bf("(c)"), V1)
        os.makedirs(outdir, exist_ok=True)
        f.savefig(os.path.join(outdir, "fig_omega_evolution.pdf"))
        f.savefig(os.path.join(outdir, "fig_omega_evolution.png"), dpi=300)
        plt.close(f)
    return notes


def panel_c(ax, g, nodes, vu, usetex, notes, rng, letter, V1):
    x = g["oh12_hb_std"].to_numpy(float); d = (g["oh12_te"] - g["oh12_hb"]).to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(d); x, d = x[ok], d[ok]
    ylim = (-0.45, 0.16)
    inx = x <= TE_XMAX
    ax.scatter(np.minimum(x[inx], TE_XMAX), np.clip(d[inx], ylim[0] + 0.01, None), s=2.5, color="#d0d0d0", lw=0,
               zorder=1)
    out = ~inx
    for xx, dd in zip(x[out], d[out]):
        ax.annotate("", xy=(TE_XMAX, np.clip(dd, *ylim)), xytext=(TE_XMAX - 0.05, np.clip(dd, *ylim)),
                    arrowprops=dict(arrowstyle="-|>", lw=0.5, color=GREY_LIGHT, mutation_scale=4), zorder=1)
    edges, counts = V1.equal_count_bins(x)
    r = V1.running(x, d, edges)
    ax.fill_between(r[:, 0], r[:, 1], r[:, 3], color=V1.BLUE_LIGHT, alpha=0.6, lw=0, zorder=2)
    ax.plot(r[:, 0], r[:, 2], color=V1.BLUE_DARK, lw=1.3, zorder=4)
    med = float(np.median(d)); mb, mci = V1.boot_median(d, rng)
    notes.update(c_n=int(len(d)), c_median=mb, c_median_ci=mci.tolist(), c_n_out=int(out.sum()),
                 c_edges=edges.tolist(), c_counts=counts.tolist())
    from matplotlib.lines import Line2D
    hh = [Line2D([], [], color=V1.BLUE_DARK, lw=1.3)]; ll = [f"ref $U$ ${mb:+.2f}$"]
    if vu is not None:
        mm = g[["z_target", "galaxy_id", "oh12_hb", "oh12_hb_std"]].merge(vu, on=["z_target", "galaxy_id"],
                                                                          suffixes=("_ref", ""))
        for c in ("oh12_hb", "oh12_hb_std"):
            if c not in mm:
                mm[c] = mm[c + "_ref"]
        xv, dv = mm["oh12_hb_std"].to_numpy(float), (mm["oh12_te"] - mm["oh12_hb"]).to_numpy(float)
        okv = np.isfinite(xv) & np.isfinite(dv)
        rv = V1.running(xv[okv], dv[okv], V1.equal_count_bins(xv[okv])[0])
        ax.plot(rv[:, 0], rv[:, 2], color=INK, lw=1.0, ls=(0, (3, 1, 1, 1)), zorder=5)
        mv, mvci = V1.boot_median(dv[okv], rng)
        notes.update(c_vu_median=mv, c_vu_median_ci=mvci.tolist(), c_vu_n=int(okv.sum()))
        hh.append(Line2D([], [], color=INK, lw=1.0, ls=(0, (3, 1, 1, 1)))); ll.append(f"varied $U$ ${mv:+.2f}$")
    ax.legend(hh, ll, loc="upper left", fontsize=6.5, handlelength=1.8, borderaxespad=0.4,
              title="median", title_fontsize=6.5, alignment="left")
    ax.axhline(0, color=INK, lw=0.5, zorder=0)
    if len(nodes):
        nd = (nodes["oh12_te"] - nodes["oh12_in_gas"]).to_numpy(float)
        node = float(np.median(nd[np.isfinite(nd)])); notes["c_node"] = node
        ax.axhline(node, color=GREY, lw=0.8, ls=(0, (4, 2)), zorder=0)
        ax.text(0.97, node - 0.012, r"single H\,\textsc{ii} region" if usetex else "single HII region",
                transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=6.5, color=GREY, zorder=6,
                bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.8))
    ax.set_xlim(0, TE_XMAX); ax.set_ylim(*ylim)
    ax.set_xlabel(r"$\sigma$(O/H) [dex]")
    ax.set_ylabel(r"O/H($T_e$) $-$ O/H(true) [dex]")
    ax.text(0.97, 0.965, letter, transform=ax.transAxes, ha="right", va="top", fontsize=9)


def write_fig_notes(n, path):
    z = n["z"]; run = n["run"]
    f2 = lambda v: f"{v:+.2f}"  # noqa: E731
    L = [f"# fig_omega_evolution: the numbers behind the figure ({run})", "",
         f"SIMBA M_H2 = caesar masses.H2 x {HE_FACTOR} (helium added: the ALMA M_mol uses an alpha_CO that includes He). "
         "Tracks = main progenitors of the z~0.41 quiescent centrals (median, 16-84 %), galaxies with >= "
         f"{C.N_STAR_MIN} star particles, drawn where a class has >= {NMIN_CLASS}; grey where < {COMPLETE_FRAC:.0%} of a "
         f"class has such a progenitor (z > {n['z_complete']:.2f}). Values <= the floor (zeros included) are drawn "
         f"at the floor: {FLOOR}. Complete range z <= {n['z_complete']:.2f}; first resolved SIMBA snapshot "
         f"z = {n['z_first']:.2f}.", ""]
    L += ["## N per class per snapshot (backward, >= 30 stars) and completeness", "",
          "| snap | z | compact | disky | compl. compact | compl. disky | forward SF alive |", "|---|---|---|---|---|---|---|"]
    sf_alive = None
    for r in range(len(z)):
        L.append(f"| {r + C.TRACK_SNAP_MIN:03d} | {z[r]:.2f} | {n['n_cls']['compact'][r]} | {n['n_cls']['disky'][r]} | "
                 f"{n['comp']['compact'][r]:.2f} | {n['comp']['disky'][r]:.2f} | "
                 f"{'yes' if z[r] <= n['z_complete'] + 1e-6 else 'NO'} |")
    L += ["", "(last column: inside the complete range)", "",
          "## Cliff's delta, compact vs disky (backward; > 0 = compact higher), 68 % bootstrap", ""]
    sel = [r for r in range(len(z)) if r % 6 == 0 or r == len(z) - 1]
    L.append("| z | " + " | ".join(Q_LABEL[q] for q in QUANTS) + " |")
    L.append("|---" * (len(QUANTS) + 1) + "|")
    for r in sel:
        cells = []
        for q in QUANTS:
            d, lo, hi, _, _ = n["D"][q][r]
            cells.append("" if not np.isfinite(d) else f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        L.append(f"| {z[r]:.2f} | " + " | ".join(cells) + " |")
    L += ["", f"z_div = highest z of the continuous run of |delta| > {DELTA_MEDIUM} (running median over "
          f"{SMOOTH_DELTA} snapshots, same sign) that holds the peak; the run's lower end in brackets:", ""]
    for q in QUANTS:
        zh, zl, ds = n["zdiv"][q]
        L.append(f"- {Q_LABEL[q]}: " + (f"z_div = {zh:.2f} (run down to z = {zl:.2f}; peak smoothed delta "
                                         f"{ds[np.nanargmax(np.abs(ds))]:+.2f})" if np.isfinite(zh) else
                                         f"none (max |smoothed delta| {np.nanmax(np.abs(ds)):.2f})")
                 + (" [inside the incomplete range]" if np.isfinite(zh) and zh > n["z_complete"] else ""))
    L += ["", "## SIMBA prediction at z~6-8 (every resolved star-forming central, at its own snapshot)", ""]
    for q, lab in (("f_h2", "M_H2/M* (x1.36 He)"), ("f_dust", "M_dust/M*"), ("dgr", "M_dust/M_H2")):
        v = n["pred"][q]
        for zt, sn in list(C.HIGHZ_SNAPS.items()) + [("6-8", None)]:
            s = np.ones(len(v), bool) if sn is None else n["anchor_snap"] == sn
            p = np.percentile(v[s][np.isfinite(v[s])], [16, 50, 84])
            L.append(f"- {lab}, z~{zt} (N={int(np.isfinite(v[s]).sum())}): median {p[1]:.3g} (log {np.log10(p[1]):+.2f}), "
                     f"16-84 % {p[0]:.3g}..{p[2]:.3g} (log {np.log10(p[0]):+.2f}..{np.log10(p[2]):+.2f})")
    L += ["", "## ALMA points vs the SIMBA bands at z~0.41 (snapshot 129)", ""]
    a = n["alma"]
    for q in ("f_h2", "f_dust"):
        for c in ("compact", "disky"):
            P = n[f"track_{q}_{c}"][-1]
            ins = (a[q] >= P[0]) & (a[q] <= P[2])
            L.append(f"- {Q_LABEL[q]}, {c} band [{P[0]:.3g}, {P[2]:.3g}] (median {P[1]:.3g}): "
                     f"{int(ins.sum())}/{len(a)} ALMA points inside; ALMA median {np.median(a[q]):.3g} "
                     f"(offset {np.log10(np.median(a[q]) / P[1]):+.2f} dex from the SIMBA median)")
    capped = {q: list(a.id[a[f"{q}_capped"]]) for q in ("f_h2", "f_dust")}
    L += ["", f"ALMA: all {len(a)} rows of {ALMA_CSV} (no upper-limit flag in the file, no compact/disky class: one marker). "
          f"Lower error bars capped at -1 dex where the error >= 90 % of the value: {capped}.", "",
          "## Panel (c)", "",
          f"- N = {n['c_n']} resolved star-forming centrals at z~6-8; median Delta(O/H) ref U {f2(n['c_median'])} "
          f"(68 % {f2(n['c_median_ci'][0])}..{f2(n['c_median_ci'][1])})"
          + (f"; varied U {f2(n['c_vu_median'])} (68 % {f2(n['c_vu_median_ci'][0])}..{f2(n['c_vu_median_ci'][1])}), "
             f"N = {n['c_vu_n']}" if "c_vu_median" in n else "; varied U not available")
          + f"; single H II region {f2(n.get('c_node', np.nan))}; {n['c_n_out']} galaxies beyond sigma = {TE_XMAX} "
            "(edge arrows)", "",
          f"y ranges: {n['ylim']}", "", "## Suggested caption", "", n.get("caption", ""), ""]
    txt = "\n".join(L)
    with open(path, "w") as fh:
        fh.write(txt)
    return txt


def caption(n):
    pf = {q: np.percentile(n["pred"][q][np.isfinite(n["pred"][q])], [16, 50, 84]) for q in ("f_h2", "f_dust")}
    zd = n["zdiv"]
    tex = {"f_h2": r"$M_{\rm H_2}/M_\star$", "f_dust": r"$M_{\rm dust}/M_\star$"}
    zs = [f"{tex[q]} below $z\\approx{zd[q][0]:.1f}$" for q in ("f_h2", "f_dust") if np.isfinite(zd[q][0])]
    return (f"SIMBA ({n['run']}) follows the progenitors of $z\\approx0.4$ compact (solid) and disky (dashed) quiescent "
            f"galaxies from the OMEGA epoch to the ALMA epoch, the $\\sim$9 Gyr that zoom simulations of the first Gyr do "
            f"not reach; the two populations are indistinguishable in their ISM at $z\\approx6$--8 and separate only "
            f"later ({', '.join(zs) if zs else 'no medium effect'}). "
            f"For OMEGA-like galaxies SIMBA predicts $M_{{\\rm H_2}}/M_\\star={pf['f_h2'][1]:.2f}$ "
            f"({pf['f_h2'][0]:.2f}--{pf['f_h2'][2]:.2f}) and $M_{{\\rm dust}}/M_\\star=10^{{{np.log10(pf['f_dust'][1]):.1f}}}$ "
            f"($10^{{{np.log10(pf['f_dust'][0]):.1f}}}$--$10^{{{np.log10(pf['f_dust'][2]):.1f}}}$), the target of the "
            f"proposed NOEMA/ALMA programme (open boxes). (c) Mixing H\\,\\textsc{{ii}} regions of different metallicity "
            f"biases direct-$T_e$ O/H low by {n['c_median']:+.2f} dex (reference $U$)"
            + (f" and {n['c_vu_median']:+.2f} dex (varied $U$)" if "c_vu_median" in n else "")
            + f", against {n.get('c_node', np.nan):+.2f} dex for a single H\\,\\textsc{{ii}} region.")


def alma_mapping(root):
    a = pd.read_csv(os.path.join(root, ALMA_CSV))
    cols = ["ID", "z", "log(Mstar/Msol)", "logMstar_err", "Mstar[Msun]", "M_mol [Msun]", "M_mol_err [Msun]",
            "M_dust [Msun]", "M_dust_err [Msun]", "logDGR", "logDGR_err", "Dust_Fraction", "f_H2", "logReff", "sSFR"]
    print(a[cols].to_string())
    return a


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["build", "check", "alma", "figure"])
    ap.add_argument("--root", default=C.REPO)
    ap.add_argument("--path-prefix", default="", help="prepended to catalogue paths (gvfs mount of /mnt/home)")
    ap.add_argument("--sims", nargs="+", default=["cis25"])
    ap.add_argument("--outdir", default=None, help="figure stage; default <root>/output/omega_feasibility/figures")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    if a.stage == "build":
        for sim in a.sims:
            build(sim, root, a.path_prefix)
    elif a.stage == "check":
        check(root, a.sims, os.path.join(root, "output", "omega_feasibility", "evolution_check.md"))
    elif a.stage == "alma":
        alma_mapping(root)
    else:
        C.REPO = root
        C.OBS_CSV = os.path.join(root, os.path.basename(C.OBS_CSV))
        from omega_feasibility.make_statement_figure import tex_ok
        out = a.outdir or os.path.join(root, "output", "omega_feasibility", "figures")
        n = fig(root, a.sims[0], out, tex_ok())
        n["caption"] = caption(n)
        print(write_fig_notes(n, os.path.join(out, "figure_v2_notes.md")))
        print(f"wrote {out}/fig_omega_evolution.{{pdf,png}} and figure_v2_notes.md")


if __name__ == "__main__":
    main()
