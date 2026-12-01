"""Environment and assembly measures along the branches (process map G5, question Q1).

Lifted from residual_dust_quenching Part 8 (§7a satellites, §7i central / satellite, §7L cluster infall, §7N local
overdensity), §7b (the catalogue CGM proxies) and V.9 (§8 setup + §8b: the SHMR residual, matched twins). There
they lived on the notebook's own progenitor index and were kept in memory (``t_infall``, ``overdens`` were never
written); here they are a product on the SAME chain as the anchor histories:

- :func:`snapshot_environment`: one caesar catalogue -> every galaxy's environment (halo membership, central flag,
  satellite counts and ISM, parent-halo properties, the distance to the halo's central, the local overdensity);
- :func:`environment_histories`: that, read along every chain of an ``anchor_histories`` file (its ``cat_idx``),
  each catalogue opened once -> the ``environment_histories`` product (same layout: one group ``snapNNN`` per
  anchor, ``(n_snap, n_gal)`` per column);
- :func:`attach_environment`: the environment series onto the branch pass (view V1's ``F`` / ``R``), read at the
  events like every other branch quantity, plus the infall time and the SHMR residual at each event;
- the measures themselves: :func:`infall_time`, :func:`cgm_masses`, :func:`shmr_residual`, :func:`matched_twins`
  (the partial correlation is :func:`simbanator.stats.partial_corr`).

Two definitions are deliberate:

- the central of a halo is its most massive galaxy in stars (residual_dust §7a, ``is_central``); caesar's own
  flag is kept beside it as ``caesar_central``;
- the overdensity uses the catalogue's own periodic box (``simulation_attributes/boxsize``, comoving kpc, the units
  of ``galaxy_data/pos``). residual_dust §7N took the box as ``BOX x 1000`` "kpc/h" while the positions are
  h-less kpc (m100: box 147 059, not 100 000): every galaxy beyond 100 000 kpc in any coordinate (69 % of the
  volume) was folded on top of the others by the periodic wrap, so the neighbour counts mixed unrelated regions,
  and the "2 Mpc/h" sphere was 2 comoving Mpc (the box-mean normalisation cancels the h^3, the folding does not).
  Its overdensities are not reproduced on purpose.
"""
import numpy as np

__all__ = ["ENVIRONMENT_COLUMNS", "HALO_COLUMNS", "ENV_DEFAULTS", "ENV_QUANTITIES", "ENV_TRACKED",
           "snapshot_environment", "environment_histories", "write_environment_histories", "env_quantities",
           "infall_time", "cgm_masses", "shmr_residual", "matched_twins", "attach_environment"]

HALO_COLUMNS = {
    "mhalo": "masses.total", "m200c": "virial_quantities.m200c", "r200c": "virial_quantities.r200c",
    "halo_mgas": "masses.gas", "halo_mstar": "masses.stellar", "halo_mhi": "masses.HI", "halo_mh2": "masses.H2",
    "halo_mdust": "masses.dust", "halo_z": "metallicities.mass_weighted",
    "t_cgm": "temperatures.mass_weighted_cgm", "t_vir": "virial_quantities.temperature",
}
"""Parent-halo column -> caesar ``halo_data`` dataset (§7b's HALO_KEYS + m200c / r200c)."""

ENVIRONMENT_COLUMNS = {
    "is_central": "1 = the most massive galaxy (stars) of its parent halo, 0 = a satellite (§7a / §7i)",
    "caesar_central": "caesar's own central flag (galaxy_data/central)",
    "n_memb": "galaxies in the parent halo", "n_sat": "n_memb - 1",
    "msat_gas": "gas of the other member galaxies [Msun] (all members minus the central, >= 0)",
    "msat_dust": "dust of the other members [Msun]", "msat_hi": "HI of the other members [Msun]",
    "msat_h2": "H2 of the other members [Msun]",
    "mgal_gas_halo": "gas of every member galaxy, central included [Msun] (§7b's satellite-corrected CGM)",
    "d_cen": "distance to the halo's central galaxy [physical kpc] (0 for the central)",
    "d_cen_r200": "d_cen / R200c",
    "overdens": "1 + delta: tracer galaxies within the sphere over the box mean (§7N, counts-in-sphere)",
    "sigma_n": "Sigma_N / mean: the N-th nearest tracer neighbour density over the box mean (§7N)",
    **{k: f"parent halo {v} (caesar halo_data)" for k, v in HALO_COLUMNS.items()},
}
"""Every column of :func:`snapshot_environment` / the ``environment_histories`` product -> its definition."""

ENV_DEFAULTS = dict(sphere_r_mpc_h=2.0, k_nn=5, tracer_mstar_min=1e9, logmh_min=13.0, persist=2, sync_tol_gyr=0.5)
"""residual_dust Part 8 values: SPHERE_R, NEIGH_K, NEIGH_MSTAR_MIN (§7N); CLUSTER_LOGMH, SAT_PERSIST, SYNC_TOL_GYR
(§7L)."""

ENV_QUANTITIES = {
    "cen": "1 = central of its halo (most massive in stars), 0 = satellite",
    "nsat": "satellites in the halo (n_memb - 1)",
    "lmhalo": r"$\log M_{\rm halo}$ (caesar masses.total of the parent halo) [$M_\odot$]",
    "lm200": r"$\log M_{200c}$ [$M_\odot$]",
    "lod": r"$\log (1+\delta)$ (counts in a sphere)",
    "lsign": r"$\log \Sigma_N/\bar n$",
    "dcen": r"$d_{\rm cen}/R_{200c}$",
    "lmsat_gas": r"$\log M_{\rm gas}$ of the satellites [$M_\odot$]",
    "lmsat_dust": r"$\log M_{\rm dust}$ of the satellites [$M_\odot$]",
    "lmcgm": r"$\log M_{\rm CGM}$ = halo gas - all member ISM [$M_\odot$] (satellite-corrected, §7b)",
    "lfcgm": r"$\log M_{\rm CGM}/M_{\rm halo}$",
    "ltcgm": r"$\log T_{\rm CGM}$ [K]",
}
"""The per-snapshot environment quantities :func:`env_quantities` makes from the product's columns."""

ENV_TRACKED = ("cen", "nsat", "lmhalo", "lod", "lsign", "dcen", "lmcgm")
"""The default quantities :func:`attach_environment` reads at the events."""

_GAL = {"star": "masses.stellar", "gas": "masses.gas", "dust": "masses.dust", "HI": "masses.HI", "H2": "masses.H2"}


def _periodic_dist(a, b, L):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float))
    d = np.minimum(d, L - d)
    return np.sqrt((d ** 2).sum(axis=-1))


def snapshot_environment(cat_path, index=None, sphere_r_mpc_h=2.0, k_nn=5, tracer_mstar_min=1e9,
                         halo_columns=None, query=None):
    """The environment of the galaxies of one caesar catalogue -> ``{column: array}`` (:data:`ENVIRONMENT_COLUMNS`).

    ``index``: catalogue indices to return (NaN where out of range); None = every galaxy. The halo membership and
    the satellite sums use every galaxy of the catalogue; the overdensity uses the tracers (M* >=
    ``tracer_mstar_min``) in a periodic tree over the catalogue's own box, a sphere of ``sphere_r_mpc_h`` comoving
    Mpc/h and the ``k_nn``-th neighbour, self excluded (§7N). ``query``: catalogue indices whose overdensity is
    measured (default: ``index``, or every galaxy); the others stay NaN.
    """
    import h5py
    from scipy.spatial import cKDTree
    from ..io.catalogs import dataset
    halo_columns = halo_columns or HALO_COLUMNS
    with h5py.File(cat_path, "r") as f:
        att = f["simulation_attributes"].attrs
        L, h, a = float(att["boxsize"]), float(att["hubble_constant"]), float(att["scale_factor"])
        parent = np.asarray(f["galaxy_data/parent_halo_index"][:], np.int64) if "galaxy_data/parent_halo_index" in f \
            else np.zeros(0, np.int64)
        n = len(parent)
        arr = {k: dataset(f, v) for k, v in _GAL.items()}
        pos = dataset(f, "pos") if n else np.zeros((0, 3))
        ccen = dataset(f, "central")
        halo = {k: dataset(f, v, group="halo_data") for k, v in halo_columns.items()}
        for k, v in halo_columns.items():           # comoving radii -> physical
            p = f"halo_data/dicts/{v}"
            if halo[k] is not None and p in f:
                u = f[p].attrs.get("unit", "")
                if (u.decode() if isinstance(u, bytes) else str(u)) == "kpccm":
                    halo[k] = halo[k] * a
    out = {k: np.full(n, np.nan) for k in ENVIRONMENT_COLUMNS}
    if n:
        out["caesar_central"] = ccen.astype(float) if ccen is not None else np.full(n, np.nan)
        valid = parent >= 0
        if valid.any():
            nhalo = int(parent[valid].max()) + 1
            cnt = np.bincount(parent[valid], minlength=nhalo)
            sums = {c: (np.bincount(parent[valid], weights=arr[c][valid], minlength=nhalo) if arr[c] is not None else None)
                    for c in _GAL}
            key = "star" if arr["star"] is not None else "gas"     # most massive in stars (fallback gas) per halo
            gv = np.flatnonzero(valid)
            order = gv[np.argsort(arr[key][gv], kind="stable")]
            central = np.full(nhalo, -1, np.int64)
            central[parent[order]] = order                        # ascending order: the last write wins
            g = gv; hh = parent[g]; c = central[hh]
            out["n_memb"][g] = cnt[hh]; out["n_sat"][g] = cnt[hh] - 1
            out["is_central"][g] = (g == c).astype(float)
            if sums["gas"] is not None:
                out["msat_gas"][g] = np.maximum(sums["gas"][hh] - arr["gas"][c], 0.0)
                out["mgal_gas_halo"][g] = sums["gas"][hh]
            for col, k in (("msat_dust", "dust"), ("msat_hi", "HI"), ("msat_h2", "H2")):
                if sums[k] is not None:
                    out[col][g] = np.maximum(sums[k][hh] - arr[k][c], 0.0)
            out["d_cen"][g] = _periodic_dist(pos[g], pos[c], L) * a
            for k, v in halo.items():
                if v is not None:
                    ok = hh < len(v)
                    out[k][g[ok]] = v[hh[ok]]
            with np.errstate(all="ignore"):
                out["d_cen_r200"] = out["d_cen"] / out["r200c"]
        # local overdensity: tracers above the mass floor, periodic tree on the catalogue's box (comoving kpc)
        R = sphere_r_mpc_h * 1000.0 / h
        tracer = (arr["star"] >= tracer_mstar_min) if arr["star"] is not None else np.zeros(n, bool)
        if tracer.sum() >= k_nn + 2:
            gp = np.clip(np.mod(pos, L), 0.0, L * (1 - 1e-12))
            tree = cKDTree(gp[tracer], boxsize=L)
            nmean = tracer.sum() / L ** 3
            fin = np.all(np.isfinite(gp), axis=1)
            if query is not None or index is not None:             # query only the galaxies asked for
                ix = np.asarray(query if query is not None else index, float)
                ix = ix[np.isfinite(ix) & (ix >= 0) & (ix < n)].astype(int)
                fin &= np.isin(np.arange(n), ix)
            q = np.flatnonzero(fin)
            cnt = np.array([len(v) for v in tree.query_ball_point(gp[q], R)]) - tracer[q].astype(int)
            out["overdens"][q] = cnt / (nmean * 4.0 / 3.0 * np.pi * R ** 3)
            dd, _ = tree.query(gp[q], k=k_nn + 1)
            dd = np.where(dd > 0, dd, np.inf)                      # drop self (d = 0)
            dd = np.sort(dd, axis=1)[:, :k_nn]
            dk = dd[:, -1]
            ok = np.isfinite(dk) & (dk > 0)
            out["sigma_n"][q[ok]] = (k_nn / (4.0 / 3.0 * np.pi * dk[ok] ** 3)) / nmean
    if index is None:
        return out
    idx = np.asarray(index, float)
    ok = np.isfinite(idx) & (idx >= 0) & (idx < n)
    ii = idx[ok].astype(int)
    res = {}
    for k, v in out.items():
        r = np.full(len(idx), np.nan)
        r[ok] = v[ii]
        res[k] = r
    return res


def environment_histories(sb, hist_file, anchors=None, verbose=True, **kw):
    """:func:`snapshot_environment` along every chain of an ``anchor_histories`` file (its ``cat_idx``).

    Each catalogue is opened once for all anchors. ``anchors``: the anchor snapshots to do (default: every group
    of the file); ``kw``: :func:`snapshot_environment` knobs. Returns ``{anchor: dict(ids, snaps, z, end_snap,
    tree_links, data={column: (n_snap, n_gal)})}`` in the file's row order (anchor backwards), for
    :func:`write_environment_histories`. A file without ``cat_idx`` (built before view V1) raises.
    """
    import os
    import time as _time
    import h5py
    with h5py.File(hist_file, "r") as f:
        keys = [k for k in f if k.startswith("snap") and (anchors is None or int(k[4:]) in set(map(int, anchors)))]
        src = {}
        for k in keys:
            g = f[k]
            if "cat_idx" not in g:
                raise KeyError(f"{hist_file}:{k} has no cat_idx: rebuild the anchor histories (view V1 or later)")
            src[int(k[4:])] = dict(ids=g["gal_ids"][:], snaps=g["snaps"][:].astype(int), z=g["z"][:],
                                   cat_idx=g["cat_idx"][:], end_snap=g.attrs.get("end_snap"),
                                   tree_links=g.attrs.get("tree_links"))
    state = {a: dict(ids=s["ids"], snaps=s["snaps"], z=s["z"], end_snap=s["end_snap"], tree_links=s["tree_links"],
                     data={c: np.full(s["cat_idx"].shape, np.nan) for c in ENVIRONMENT_COLUMNS}) for a, s in src.items()}
    every = sorted({int(x) for s in src.values() for x in s["snaps"]}, reverse=True)
    t0 = _time.time()
    for n_done, snap in enumerate(every):
        p = sb.get_caesar_file(snap)
        if not os.path.exists(p):
            if verbose:
                print(f"    snap {snap}: no catalogue, NaN")
            continue
        here = {a: np.flatnonzero(s["snaps"] == snap) for a, s in src.items()}
        here = {a: r[0] for a, r in here.items() if len(r)}
        if not here:
            continue
        want = np.unique(np.concatenate([src[a]["cat_idx"][r] for a, r in here.items()]))
        env = snapshot_environment(p, index=None, query=want[np.isfinite(want)], **kw)
        nn = len(env["n_memb"])
        for a, r in here.items():
            s = src[a]
            idx = s["cat_idx"][r]
            ok = np.isfinite(idx) & (idx >= 0) & (idx < nn)
            ii = idx[ok].astype(int)
            for c in ENVIRONMENT_COLUMNS:
                state[a]["data"][c][r, ok] = env[c][ii]
        if verbose and (n_done % 10 == 9 or n_done == len(every) - 1):
            print(f"    {n_done + 1}/{len(every)} snapshots done (snap {snap}), {_time.time() - t0:5.0f} s", flush=True)
    return state


def write_environment_histories(path, state, cosmology=None, overwrite=True):
    """Write :func:`environment_histories` state: the ``anchor_histories`` layout (one group ``snapNNN`` per anchor,
    ``snaps``, ``z``, ``t_yr``, ``gal_ids``, one ``(n_snap, n_gal)`` dataset per column)."""
    from .properties import write_anchor_histories
    st = {a: {k: v for k, v in s.items() if v is not None} for a, s in state.items()}
    return write_anchor_histories(path, st, cosmology=cosmology, overwrite=overwrite)


def env_quantities(E, mgas_central=None):
    """The product's columns (``E[col]``, arrays of any shape) -> :data:`ENV_QUANTITIES`. ``mgas_central`` (the
    galaxy's own gas, e.g. anchor_histories ``mgas``) is not needed: the satellite-corrected CGM subtracts every
    member's ISM."""
    def lg(v):
        v = np.asarray(v, float)
        with np.errstate(all="ignore"):
            return np.where(v > 0, np.log10(v), np.nan)
    cgm = cgm_masses(E["halo_mgas"], E["mgal_gas_halo"], E["mhalo"])
    return {"cen": np.asarray(E["is_central"], float), "nsat": np.asarray(E["n_sat"], float),
            "lmhalo": lg(E["mhalo"]), "lm200": lg(E["m200c"]), "lod": lg(E["overdens"]), "lsign": lg(E["sigma_n"]),
            "dcen": np.asarray(E["d_cen_r200"], float), "lmsat_gas": lg(E["msat_gas"]),
            "lmsat_dust": lg(E["msat_dust"]), "lmcgm": lg(cgm["M_CGM_sub"]), "lfcgm": lg(cgm["fCGM_sub_halo"]),
            "ltcgm": lg(E["t_cgm"])}


def cgm_masses(halo_mgas, mgal_gas_halo=None, mhalo=None, mgas_central=None, halo_cold=None, cold_central=None):
    """The catalogue CGM proxies of §7b -> dict.

    ``M_CGM`` = halo gas - the central's ISM (needs ``mgas_central``; counts the satellites' ISM as CGM);
    ``M_CGM_sub`` = halo gas - every member's ISM (``mgal_gas_halo``, satellite-corrected); ``M_CGM_cold`` = halo
    HI + H2 - the central's (``halo_cold``, ``cold_central``); fractions of the halo mass and the satellite share.
    Every mass clipped at 0, NaN where an input is missing.
    """
    hg = np.asarray(halo_mgas, float)
    nan = np.full(hg.shape, np.nan)
    with np.errstate(all="ignore"):
        raw = np.clip(hg - np.asarray(mgas_central, float), 0, None) if mgas_central is not None else nan
        sub = np.clip(hg - np.asarray(mgal_gas_halo, float), 0, None) if mgal_gas_halo is not None else nan
        cold = (np.clip(np.asarray(halo_cold, float) - np.nan_to_num(np.asarray(cold_central, float)), 0, None)
                if halo_cold is not None and cold_central is not None else nan)
        mh = np.asarray(mhalo, float) if mhalo is not None else nan
        return dict(M_CGM=raw, M_CGM_sub=sub, M_CGM_cold=cold,
                    fCGM_halo=np.where(mh > 0, raw / mh, np.nan), fCGM_sub_halo=np.where(mh > 0, sub / mh, np.nan),
                    fsat_ISM=np.where(raw > 0, (raw - sub) / raw, np.nan),
                    fcold_CGM=np.where(raw > 0, cold / raw, np.nan),
                    fbaryon_gas=np.where(mh > 0, hg / mh, np.nan))


def infall_time(t, is_central, log_mhalo, logmh_min=13.0, persist=2):
    """The infall time of each branch (§7L): the first time, forward in cosmic time, the galaxy is a satellite in a
    halo above ``logmh_min`` and stays one for ``persist`` consecutive finite snapshots.

    ``t`` (n_snap,) times in any order; ``is_central`` / ``log_mhalo`` (n_snap,) or (n_snap, n_branch). Snapshots
    where either is NaN are skipped (they neither break nor extend a run). Returns a float or (n_branch,) array,
    NaN where the galaxy never fell in.
    """
    t = np.asarray(t, float)
    cen, lmh = np.asarray(is_central, float), np.asarray(log_mhalo, float)
    one = cen.ndim == 1
    cen, lmh = np.atleast_2d(cen.T).T, np.atleast_2d(lmh.T).T
    out = np.full(cen.shape[1], np.nan)
    for j in range(cen.shape[1]):
        cond = (cen[:, j] == 0) & (lmh[:, j] >= logmh_min)
        idx = np.flatnonzero(np.isfinite(cen[:, j]) & np.isfinite(lmh[:, j]))
        idx = idx[np.argsort(t[idx], kind="stable")]
        run = 0
        for k, i in enumerate(idx):
            run = run + 1 if cond[i] else 0
            if run >= persist:
                out[j] = t[idx[k - persist + 1]]
                break
    return float(out[0]) if one else out


def shmr_residual(log_mstar, log_mhalo, z, nzbins=3, nmbins=7, nmin=10):
    """Delta log M_halo at fixed log M* (V.9 §8 setup): the residual about the running-median SHMR ridge, built in
    anchor-redshift bins -> ``(residuals, ridge)`` (:func:`simbanator.stats.ridge_residual`; §8's 7 mass bins)."""
    from ..stats import ridge_residual
    return ridge_residual(log_mstar, log_mhalo, z, nzbins=nzbins, nxbins=nmbins, nmin=nmin)


def matched_twins(x, y, a, b, tol_std=0.6):
    """Each galaxy of group ``a`` matched to its nearest one of group ``b`` in the standardised (x, y) plane
    (V.9 §8b; with replacement) -> ``(ia, ib, distance)``, pairs farther than ``tol_std`` (None: no cap) dropped.
    The plane is standardised over every row with finite x and y."""
    from scipy.spatial import cKDTree
    x, y = np.asarray(x, float), np.asarray(y, float)
    mg = np.isfinite(x) & np.isfinite(y)
    mu = np.array([np.nanmean(x[mg]), np.nanmean(y[mg])]); sd = np.array([np.nanstd(x[mg]), np.nanstd(y[mg])])
    Z = np.column_stack(((x - mu[0]) / sd[0], (y - mu[1]) / sd[1]))
    ia = np.flatnonzero(np.asarray(a, bool) & mg); ib = np.flatnonzero(np.asarray(b, bool) & mg)
    if not len(ia) or not len(ib):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    dist, j = cKDTree(Z[ib]).query(Z[ia], k=1)
    keep = np.isfinite(dist) & (dist <= (tol_std if tol_std else np.inf))
    return ia[keep], ib[j[keep]], dist[keep]


def attach_environment(F, R, box, env_file=None, quantities=ENV_TRACKED, epochs=None, tol=0.4, shmr=True,
                       **kw):
    """The environment onto view V1's branch pass, in place -> ``(F, R)``.

    Every ``R[i]`` gets the :func:`env_quantities` series on its own snapshots (NaN where the product has none);
    ``F`` gets ``<q>_<event>`` for ``quantities`` x ``epochs`` (default: the branch pass's :data:`branches.EPOCHS`,
    read like every branch quantity), ``t_infall`` (:func:`infall_time`, ``logmh_min`` / ``persist`` in ``kw``),
    ``dt_sft_infall`` = t_SFT - t_infall [Gyr] and, with ``shmr`` and ``lms_<event>`` in ``F``, ``dlmh_<event>``
    (:func:`shmr_residual` over the rows of ``F``, ridge in the event's redshift). ``env_file``: default the
    registry's ``environment_histories`` of ``box``.
    """
    import h5py
    from ..io import products
    from .branches import EPOCHS, read_at
    from .events import EVENTS
    o = dict(ENV_DEFAULTS); o.update(kw)
    epochs = tuple(epochs or EPOCHS)
    env_file = env_file or products.require("environment_histories", box=box)
    quantities = list(quantities)
    cols = list(ENVIRONMENT_COLUMNS)
    vals = {f"{q}_{ep}": np.full(len(F), np.nan) for q in quantities for ep in epochs}
    zev = {ep: np.full(len(F), np.nan) for ep in epochs}
    t_inf = np.full(len(F), np.nan)
    with h5py.File(env_file, "r") as f:
        cache = {}
        for i, r in enumerate(F[["snap", "gal_id", "ridx"]].itertuples(index=False)):
            gk = f"snap{int(r.snap):03d}"
            if gk not in f:
                continue
            if gk not in cache:
                g = f[gk]
                cache[gk] = (g["snaps"][:].astype(int), {int(v): j for j, v in enumerate(g["gal_ids"][:])},
                             {c: g[c][:] for c in cols if c in g})
            snaps, col, E = cache[gk]
            j = col.get(int(r.gal_id))
            ser = R[int(r.ridx)]
            rs = np.asarray(ser["snap"], int)
            pos = {s: k for k, s in enumerate(snaps)}
            rows = np.array([pos.get(int(s), -1) for s in rs])
            Ej = {c: np.where(rows >= 0, E[c][np.clip(rows, 0, None), j] if j is not None else np.nan, np.nan)
                  if c in E else np.full(len(rs), np.nan) for c in cols}
            V = env_quantities(Ej)
            for q in quantities:
                ser[q] = V[q]
            t = np.asarray(ser["t"], float)
            for ep in epochs:
                te = F[EVENTS[ep][0]].iloc[i] if EVENTS[ep][0] in F else np.nan
                if ep == "anc":
                    te = t[-1] if len(t) else np.nan
                for q in quantities:
                    vals[f"{q}_{ep}"][i] = read_at(t, V[q], te, tol)
                zev[ep][i] = read_at(t, np.asarray(ser["z"], float), te, tol)
            t_inf[i] = infall_time(t, V["cen"], V["lmhalo"], o["logmh_min"], o["persist"])
    for k, v in vals.items():
        F[k] = v
    F["t_infall"] = t_inf
    F["dt_sft_infall"] = F["t_sft"] - t_inf if "t_sft" in F else np.nan
    if shmr and "lmhalo" in quantities:
        for ep in epochs:
            if f"lms_{ep}" in F:
                F[f"dlmh_{ep}"] = shmr_residual(F[f"lms_{ep}"].to_numpy(float), F[f"lmhalo_{ep}"].to_numpy(float),
                                                zev[ep])[0]
    return F, R
