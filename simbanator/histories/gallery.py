"""View V4 (process map, step 7): a gallery's epochs - where each chosen galaxy is at each column of the picture.

starburst_vs_aging Part 8 (the canonical member; dusty_qgs_kappa_selection Part 8 and agn_states_dusty_vs_pure
Part 24, its older copies, merged into it), out of the notebook. User decision 2026-11-28: the gallery is GENERIC,
the caller picks the galaxies (any display, any grouping); the rendering is :mod:`simbanator.plotting.gallery`.

- :func:`gallery_epochs`      per galaxy of V1's branch pass (``F``, ``R``) and per column (the SF peak, the critical
                              points, z = 0): the snapshot of its OWN chain and its catalogue index there (the
                              chain's ``cat_idx``: what names a reduced cutout), no two columns of a row on one
                              snapshot (a colliding point is stepped forward, Part 8's rule);
- :func:`z0_descendants`      the z = 0 galaxy each anchor ends up in (the lowest-index z = 0 galaxy whose main branch
                              passes through it, walked on the run's default links);
- :func:`formation_redshifts` z_form three ways (the chain's first snapshot, the mass-weighted age, half-mass);
- :func:`windows` / :func:`pick_pairs` / :func:`distinct_rows`: optional pickers (Part 8's windows, its "pairs"
                              order, its no-shared-history rule) - the caller may also just name the rows;
- :func:`chain_frames`        a MOVIE's frames: every snapshot of one galaxy's chain with its catalogue index (the
                              time-GIF of agn_feedback_view section 9, rendered by :mod:`simbanator.plotting.movie`);
- :func:`descendant_chains`   a movie's forward leg: the snapshots after the anchor on its z = 0 descendant's main
                              branch (``chain_frames(after=...)`` appends them, so a movie can reach z = 0);
- :func:`cutout_plan`         the reduced-particle plan for the (snap, gx) of a gallery (or a movie) that have no
                              cutout yet.

Deviations from Part 8:
- the (snap, gx) of a critical point is read on the star-ID chain of the anchor histories (``cat_idx``), not on
  the ``kappa_m25_branch_ids`` map (caesar progen); the z = 0 descendant walks the run's default links too;
- the pickers "median" / "random" / "res" + P8_MATCH (seeded partners) are not ported: a ranking is a sort the
  caller does, and :func:`pick_pairs` is the "pairs" order Part 8 ran with;
- the event times are V1's (the G3 critical points, D1).
"""
import numpy as np

__all__ = ["GALLERY_STAGES", "STAGE_TIME", "gallery_epochs", "z0_descendants", "formation_redshifts", "windows",
           "pick_pairs", "distinct_rows", "chain_frames", "descendant_chains", "chain_mergers", "merger_rank", "cutout_path",
           "cutout_plan"]

GALLERY_STAGES = ("sfr_peak", "jet_on", "sft", "qt", "anchor", "z0")
"""Part 8's P8_STAGES: the columns, in time order (any subset in any order is valid)."""

STAGE_TIME = {"jet_on": "t_jet", "sft": "t_sft", "qt": "t_qt", "anchor": "t_anchor", "agn_ign": "t_ign",
              "x_ray": "t_x1"}
"""Column -> the ``F`` event time it sits at (``sfr_peak`` and ``z0`` are computed)."""


def _series(R, ri):
    s = R[int(ri)]
    o = np.argsort(np.asarray(s["snap"], int))
    return s, o


def _peak_time(F_row, s, o, kind):
    """The SF peak of one branch: ``"sfr_max"`` (max SFR over the chain), ``"ssfr_max"`` or ``"ssfr_pre"`` (F's t_pk)."""
    if kind == "ssfr_pre":
        return float(F_row.get("t_pk", np.nan))
    if "lssfr" not in s:
        return np.nan
    with np.errstate(all="ignore"):
        y = np.asarray(s["lssfr"], float)[o]
        if kind == "sfr_max":
            if "lms" not in s:
                return np.nan
            y = y + np.asarray(s["lms"], float)[o]               # log SFR = log sSFR + log M*
    t = np.asarray(s["t"], float)[o]
    return float(t[int(np.nanargmax(y))]) if np.isfinite(y).any() else np.nan


def gallery_epochs(F, R, stages=GALLERY_STAGES, sfpeak="sfr_max", descendants=None, z0snap=None):
    """Where every row of ``F`` is at every column -> long DataFrame ``snap, gal_id`` (the anchor = the row's key),
    ``stage, t, esnap, gx`` (the epoch's snapshot and the catalogue index there), ``moved`` (stepped off a
    collision).

    Each event time goes to the nearest snapshot of the galaxy's own chain; in the galaxy's time order a point
    that lands on or before the previous one's snapshot is pushed forward to the next one, and if that runs off
    the end of the chain they are pushed back from the anchor (Part 8's rule: no picture twice in a row). ``z0``
    needs ``descendants`` (:func:`z0_descendants`) and ``z0snap``; a galaxy without a descendant has no row there.
    A point whose snapshot has no catalogue index on the chain (a skipped, blended snapshot) gets ``gx = -1``.
    """
    import pandas as pd
    rows = []
    for _, r in F.iterrows():
        key = (int(r["snap"]), int(r["gal_id"]))
        s, o = _series(R, r["ridx"])
        tt, ss = np.asarray(s["t"], float)[o], np.asarray(s["snap"], int)[o]
        ci = np.asarray(s.get("cat_idx", np.full(len(o), np.nan)), float)[o]
        if not len(tt):
            continue
        tv = {}
        for st in stages:
            if st == "sfr_peak":
                tv[st] = _peak_time(r, s, o, sfpeak)
            elif st in STAGE_TIME:
                tv[st] = float(r.get(STAGE_TIME[st], np.nan))
        order = sorted([st for st, v in tv.items() if np.isfinite(v)], key=lambda st: tv[st])
        raw = {st: int(np.argmin(np.abs(tt - tv[st]))) for st in order}
        ix, top = dict(raw), len(ss) - 1
        for a, b in zip(order[:-1], order[1:]):
            ix[b] = max(ix[b], ix[a] + 1)
        if order and ix[order[-1]] > top:
            ix[order[-1]] = top
            for a, b in zip(order[-2::-1], order[::-1][:-1]):
                ix[a] = min(ix[a], ix[b] - 1)
        for st in order:
            i = int(np.clip(ix[st], 0, top))
            rows.append(dict(snap=key[0], gal_id=key[1], stage=st, t=tv[st], esnap=int(ss[i]),
                             gx=int(ci[i]) if np.isfinite(ci[i]) else -1, moved=bool(i != raw[st])))
        if "z0" in stages and descendants is not None and z0snap is not None and descendants.get(key) is not None:
            rows.append(dict(snap=key[0], gal_id=key[1], stage="z0", t=np.nan, esnap=int(z0snap),
                             gx=int(descendants[key]), moved=False))
    E = pd.DataFrame(rows, columns=["snap", "gal_id", "stage", "t", "esnap", "gx", "moved"])
    E.attrs.update(stages=tuple(stages), sfpeak=sfpeak, z0snap=z0snap)
    return E


def _walk_z0(sb, lo, z0snap, links, read, verbose):
    """Every z0snap galaxy's main branch walked down to ``lo`` (:func:`properties.trace_main_branches` on
    :func:`links.main_progenitor_steps`, the run's default links) -> ``(branch, {snap: row})``."""
    import h5py
    from .links import main_progenitor_steps
    from .properties import trace_main_branches
    with h5py.File(sb.get_caesar_file(int(z0snap)), "r") as f:
        n0 = int(f["galaxy_data/dicts/masses.stellar"].shape[0])
    T = trace_main_branches({int(z0snap): np.arange(n0)}, int(z0snap), int(lo), read,
                            lambda s: None if s <= int(lo) else main_progenitor_steps(sb, s, links=links),
                            verbose=verbose, keep_index=True)
    br = T[int(z0snap)]
    return br, {int(s): i for i, s in enumerate(br["snaps"])}


def _descendant_column(br, row, a, g):
    """The column of ``br`` (a z0 galaxy) whose main branch passes through galaxy ``g`` at snapshot ``a``: the
    LOWEST index (= most massive) one, or None."""
    if a not in row:
        return None
    idx = br["data"]["cat_idx"][row[a]]
    hit = np.flatnonzero(np.isfinite(idx) & (idx == g))
    return int(hit[0]) if len(hit) else None                     # ids are sorted: the lowest index first


def z0_descendants(sb, keys, z0snap, links=None, verbose=False):
    """``{(anchor snap, gal_id): index at z0snap or None}``: every z0 galaxy's main branch is walked down
    (:func:`properties.trace_main_branches` on :func:`links.main_progenitor_steps`, the run's default links), and
    at each anchor snapshot the descendant of a key is the LOWEST-index (= most massive) z0 galaxy whose branch
    passes through it. None = no branch does (merged into a bigger galaxy as the minor partner, or lost)."""
    import os
    import h5py
    keys = [(int(a), int(g)) for a, g in keys]
    if not keys:
        return {}

    def _cols(s):
        p = sb.get_caesar_file(s)
        n = 0
        if os.path.exists(p):
            with h5py.File(p, "r") as f:
                n = int(f["galaxy_data/GroupID"].shape[0]) if "galaxy_data/GroupID" in f else (
                    int(f["galaxy_data/dicts/masses.stellar"].shape[0]) if "galaxy_data/dicts/masses.stellar" in f else 0)
        return {"_n": np.zeros(n)}, np.nan

    br, row = _walk_z0(sb, min(a for a, _ in keys), z0snap, links, _cols, verbose)
    out = {}
    for a, g in keys:
        j = _descendant_column(br, row, a, g)
        out[(a, g)] = None if j is None else int(br["ids"][j])
    return out


def descendant_chains(sb, keys, z0snap, links=None, derived=None, verbose=False):
    """The FORWARD leg of a movie: ``{(anchor snap, gal_id): DataFrame or None}``, every snapshot AFTER the anchor
    on the main branch of its z = 0 descendant (:func:`z0_descendants`' rule: the lowest-index z0snap galaxy whose
    main branch passes through the anchor galaxy; same links as the anchor histories, so the two legs are one chain).

    Columns ``esnap, gx, t, z`` (t = Planck15 age [Gyr], the anchor histories' clock) + every
    :func:`branches.derived_quantities` series (``derived`` = its knobs: he, floor, ssfr_floor, gate, ...), read from
    the catalogues on the same columns as the anchor histories (:data:`properties.ANCHOR_HISTORY_COLUMNS`), in time
    order. None = no descendant (merged into a bigger galaxy as the minor partner, or lost): the movie stops at the
    anchor. Each catalogue between the earliest anchor and z0snap is read once for all keys.
    """
    import os
    import pandas as pd
    from .properties import ANCHOR_HISTORY_COLUMNS, read_history_columns, _default_cosmo
    from .branches import derived_quantities
    keys = [(int(a), int(g)) for a, g in keys]
    if not keys:
        return {}

    def _read(s):
        p = sb.get_caesar_file(s)
        if not os.path.exists(p):
            return {k: np.zeros(0) for k in ANCHOR_HISTORY_COLUMNS}, np.nan
        cols, z, _ = read_history_columns(p)
        return cols, z

    br, row = _walk_z0(sb, min(a for a, _ in keys), z0snap, links, _read, verbose)
    snaps, zs = np.asarray(br["snaps"], int), np.asarray(br["z"], float)
    out = {}
    for a, g in keys:
        j = _descendant_column(br, row, a, g)
        if j is None:
            out[(a, g)] = None
            continue
        ci = br["data"]["cat_idx"][:, j]
        m = (snaps > a) & np.isfinite(ci)
        o = np.flatnonzero(m)[np.argsort(snaps[m])]                  # time order
        zz = zs[o]
        tt = np.asarray(_default_cosmo.age(zz).value, float)
        H = {k: br["data"][k][o, j][:, None] for k in ANCHOR_HISTORY_COLUMNS if k in br["data"]}
        V = derived_quantities(tt, H, **(derived or {}))[0] if len(o) else {}
        df = pd.DataFrame(dict(esnap=snaps[o], gx=ci[o].astype(int), t=tt, z=zz,
                               **{q: np.asarray(v, float)[:, 0] for q, v in V.items()}))
        df.attrs.update(z0_gal=int(br["ids"][j]), z0snap=int(z0snap))
        out[(a, g)] = df
    return out


def _z_of_t(t, tt, zz):
    if not np.isfinite(t):
        return np.nan
    ok = np.isfinite(tt) & np.isfinite(zz)
    if ok.sum() >= 2 and tt[ok].min() <= t <= tt[ok].max():
        o = np.argsort(tt[ok])
        return float(np.interp(t, tt[ok][o], zz[ok][o]))
    from astropy.cosmology import Planck15, z_at_value
    import astropy.units as u
    return float(z_at_value(Planck15.age, max(t, 0.05) * u.Gyr, zmax=30.0))


def formation_redshifts(F, R, age_col="age_anc"):
    """Per row of ``F`` -> DataFrame ``zform_first`` (the chain's first snapshot), ``zform_age`` (the redshift of
    t_anchor - the mass-weighted age ``age_col``), ``zform_half`` (the branch first at half its last M*), same index."""
    import pandas as pd
    out = []
    for _, r in F.iterrows():
        s, o = _series(R, r["ridx"])
        tt, zz = np.asarray(s["t"], float)[o], np.asarray(s["z"], float)[o]
        zf = float(zz[np.isfinite(zz)][0]) if np.isfinite(zz).any() else np.nan
        age = float(r.get(age_col, np.nan))
        za = _z_of_t(float(r["t_anchor"]) - age, tt, zz) if np.isfinite(age) else np.nan
        zh = np.nan
        if "lms" in s:
            lm = np.asarray(s["lms"], float)[o]
            if np.isfinite(lm).sum() >= 2 and np.isfinite(lm[-1]):
                half = lm[-1] - np.log10(2.0)
                hit = np.flatnonzero(np.isfinite(lm) & (lm >= half))
                if len(hit):
                    i = int(hit[0])
                    th = (tt[i] if i == 0 or not np.isfinite(lm[i - 1]) else
                          float(np.interp(half, [lm[i - 1], lm[i]], [tt[i - 1], tt[i]])))
                    zh = _z_of_t(th, tt, zz)
        out.append(dict(zform_first=zf, zform_age=za, zform_half=zh))
    return pd.DataFrame(out, index=F.index)


# ── optional pickers ─────────────────────────────────────────────────────────────────────────────

def windows(df, verbose=True, **ranges):
    """Rows of ``df`` inside every window ``col=(lo, hi)`` (None = no bound; a missing value fails a window) ->
    ``(the rows, [(col, rows it removed)])``."""
    keep, tolls = np.ones(len(df), bool), []
    for c, rng in ranges.items():
        if rng is None or all(v is None for v in rng):
            continue
        v = df[c].to_numpy(float)
        m = np.isfinite(v)
        if rng[0] is not None:
            m &= v >= float(rng[0])
        if rng[1] is not None:
            m &= v <= float(rng[1])
        tolls.append((c, int((keep & ~m).sum())))
        keep &= m
    if verbose:
        print(f"  windows: {len(df)} -> {int(keep.sum())}" + "".join(f";  {c}: -{n}" for c, n in tolls if n))
    return df[keep], tolls


def _live(E, key):
    """The (snap, gx) a galaxy's columns draw."""
    d = E[(E["snap"] == key[0]) & (E["gal_id"] == key[1]) & (E["gx"] >= 0)]
    return set(zip(d["esnap"].astype(int), d["gx"].astype(int)))


def distinct_rows(keys, E):
    """``keys`` with every galaxy whose columns share a (snapshot, index) with one already kept dropped (the same
    object twice under two anchors), in order -> (kept, dropped)."""
    kept, used, drop = [], set(), []
    for k in keys:
        lv = _live(E, k)
        if lv & used:
            drop.append(k)
            continue
        kept.append(k)
        used |= lv
    return kept, drop


def pick_pairs(A, B, E, n=2, skip=0, cols=("lms", "age", "z"), tol=(0.25, 0.75, 0.15)):
    """Part 8's "pairs" order: every (A row, B row) pair ranked by ``sum |d col| / tol`` (None tol = the axis is
    not used) at the observation, the ``n`` tightest taken (after ``skip``), no galaxy twice and no two drawn
    galaxies sharing a (snapshot, index) of their columns (``E`` = :func:`gallery_epochs`). ``A`` / ``B`` need
    ``snap``, ``gal_id`` and ``cols`` -> DataFrame ``a_snap, a_gal, b_snap, b_gal, dist, d_<col>, inside``."""
    import pandas as pd
    D = np.zeros((len(A), len(B)))
    for c, t in zip(cols, tol):
        if t:
            D = D + np.abs(A[c].to_numpy(float)[:, None] - B[c].to_numpy(float)[None, :]) / float(t)
    D = np.where(np.isfinite(D), D, np.inf)
    ka = list(zip(A["snap"].astype(int), A["gal_id"].astype(int)))
    kb = list(zip(B["snap"].astype(int), B["gal_id"].astype(int)))
    rows, ua, ub, live = [], set(), set(), set()
    for f in np.argsort(D, axis=None):
        if len(rows) >= n + skip or not np.isfinite(D.flat[f]):
            break
        i, j = np.unravel_index(f, D.shape)
        if ka[i] in ua or kb[j] in ub:
            continue
        la, lb = _live(E, ka[i]), _live(E, kb[j])
        if (la & lb) or (la & live) or (lb & live):
            continue
        ua.add(ka[i]); ub.add(kb[j]); live |= la | lb
        d = {f"d_{c}": float(B[c].iloc[j]) - float(A[c].iloc[i]) for c in cols}
        rows.append(dict(a_snap=ka[i][0], a_gal=ka[i][1], b_snap=kb[j][0], b_gal=kb[j][1], dist=float(D[i, j]), **d,
                         inside=all((not t) or abs(d[f"d_{c}"]) <= t for c, t in zip(cols, tol))))
    return pd.DataFrame(rows[skip:])


def chain_frames(F, R, key, quantities=None, every=1, t_range=None, keep_events=True, after=None):
    """One galaxy's chain as the frames of a movie -> DataFrame ``snap, gal_id`` (the anchor = ``key``), ``stage``
    (= "movie", for :func:`cutout_plan`), ``esnap, gx, t, z`` (every snapshot of its own chain that has a catalogue
    index, in time order), ``event`` (the ``STAGE_TIME`` events whose nearest chain snapshot this is, "+"-joined) and
    the ``quantities`` of its series (default: every tracked one).

    ``every`` keeps every n-th snapshot (the first and the last always, and with ``keep_events`` every event
    snapshot); ``t_range`` = (t_lo, t_hi) [Gyr], either None. ``.attrs["events"]`` = {stage: event time}.
    ``after``: the forward leg (one value of :func:`descendant_chains`), appended after the anchor before thinning;
    column ``leg`` = "history" (the anchor histories, up to the anchor) or "descendant" (after it).
    """
    import pandas as pd
    key = (int(key[0]), int(key[1]))
    m = (F["snap"].astype(int) == key[0]) & (F["gal_id"].astype(int) == key[1])
    if not m.any():
        raise KeyError(f"{key} is not a branch row of F")
    r = F[m].iloc[0]
    s, o = _series(R, r["ridx"])
    tt, ss = np.asarray(s["t"], float)[o], np.asarray(s["snap"], int)[o]
    zz = np.asarray(s.get("z", np.full(len(o), np.nan)), float)[o]
    ci = np.asarray(s.get("cat_idx", np.full(len(o), np.nan)), float)[o]
    skip = {"t", "z", "snap", "q", "cat_idx"}
    qs = [q for q in (quantities or [k for k in s if k not in skip]) if q in s]
    qv = {q: np.asarray(s[q], float)[o] for q in qs}
    leg = np.full(len(tt), "history", object)
    n_after = 0
    if after is not None and len(after):
        A = after[after["esnap"].astype(int) > (int(ss.max()) if len(ss) else -1)]
        n_after = int(len(A))
        tt = np.concatenate([tt, A["t"].to_numpy(float)])
        ss = np.concatenate([ss, A["esnap"].to_numpy(int)])
        zz = np.concatenate([zz, A["z"].to_numpy(float)])
        ci = np.concatenate([ci, A["gx"].to_numpy(float)])
        leg = np.concatenate([leg, np.full(n_after, "descendant", object)])
        qv = {q: np.concatenate([v, A[q].to_numpy(float) if q in A else np.full(n_after, np.nan)])
              for q, v in qv.items()}
    ev = {st: float(r[c]) for st, c in STAGE_TIME.items() if c in r and np.isfinite(r[c])}
    tag = {}
    if len(tt):
        for st, tv in ev.items():
            tag.setdefault(int(np.argmin(np.abs(tt - tv))), []).append(st)
    ok = np.isfinite(ci)
    if t_range is not None:
        if t_range[0] is not None:
            ok &= tt >= float(t_range[0])
        if t_range[1] is not None:
            ok &= tt <= float(t_range[1])
    idx = np.flatnonzero(ok)
    if len(idx) and int(every) > 1:
        keep = set(idx[::int(every)].tolist()) | {int(idx[0]), int(idx[-1])}
        if keep_events:
            keep |= {i for i in tag if ok[i]}
        idx = np.array(sorted(keep), int)
    rows = [dict(snap=key[0], gal_id=key[1], stage="movie", esnap=int(ss[i]), gx=int(ci[i]), t=float(tt[i]),
                 z=float(zz[i]), event="+".join(tag.get(int(i), [])), leg=str(leg[i]),
                 **{q: float(qv[q][i]) for q in qs}) for i in idx]
    out = pd.DataFrame(rows, columns=["snap", "gal_id", "stage", "esnap", "gx", "t", "z", "event", "leg", *qs])
    out.attrs.update(events=ev, key=key, n_chain=int(len(tt)), n_indexed=int(np.isfinite(ci).sum()), n_after=n_after)
    return out


def chain_mergers(frames, sim, mu_minor=0.1, mu_major=0.25, kinds=("major", "minor"), cache=None, **kw):
    """The mergers completed along a movie's chain (:func:`chain_frames`, UNTHINNED: a merger is read on the pair
    ``esnap - 1 -> esnap`` of every frame, so a thinned chain misses the mergers between its frames) -> DataFrame
    ``esnap, t, z, kind, mu, sat`` (``sat`` = the satellite's index at ``esnap - 1``) (time order), from the star-ID links (:func:`histories.mergers.branch_mergers`; fragments
    re-accreted by the primary are not mergers). ``kinds``: which to keep (add "accretion" for mu < ``mu_minor``).
    ``cache``: a shared ``_LinkCache`` (each links file read once over many chains)."""
    import pandas as pd
    from .mergers import branch_mergers, _LinkCache
    cols = ["esnap", "t", "z", "kind", "mu", "sat"]
    if not len(frames):
        return pd.DataFrame(columns=cols)
    cache = cache or _LinkCache(sim)
    M = branch_mergers(sim, frames["esnap"].to_numpy(int), frames["gx"].to_numpy(float), mu_minor=mu_minor,
                       mu_major=mu_major, cache=cache, **kw)
    M = M[M["kind"].isin(list(kinds))]
    tz = {int(s): (float(t), float(z)) for s, t, z in zip(frames["esnap"], frames["t"], frames["z"])}
    out = pd.DataFrame(dict(esnap=M["snap"].astype(int).to_numpy(), t=[tz[int(s)][0] for s in M["snap"]],
                            z=[tz[int(s)][1] for s in M["snap"]], kind=M["kind"].astype(str).to_numpy(),
                            mu=M["mu"].astype(float).to_numpy(), sat=M["sat_prev"].astype(int).to_numpy()),
                       columns=cols)
    return out.sort_values("t", ignore_index=True)


def merger_rank(F, R, sim, mu_minor=0.1, mu_major=0.25, t_range=None, uniq=True, verbose=True):
    """Every galaxy of the branch pass ranked by its mergers along its own chain up to the anchor -> DataFrame
    ``snap, gal_id, n_major, n_minor, n_mergers, t_mergers`` (most mergers first, ties: more majors first).

    ``t_range`` = (t_lo, t_hi) [Gyr] counts only the mergers inside it; ``uniq``: one row per galaxy (``F["uniq"]``).
    The links files are read once for the whole sample."""
    import pandas as pd
    from .mergers import _LinkCache
    cache = _LinkCache(sim)
    rows = []
    FF = F[F["uniq"].astype(bool)] if (uniq and "uniq" in F) else F
    for r in FF.itertuples():
        fr = chain_frames(F, R, (r.snap, r.gal_id))
        M = chain_mergers(fr, sim, mu_minor=mu_minor, mu_major=mu_major, cache=cache)
        if t_range is not None:
            lo, hi = t_range
            M = M[((M["t"] >= float(lo)) if lo is not None else True) & ((M["t"] <= float(hi)) if hi is not None else True)]
        nM, nm = int((M["kind"] == "major").sum()), int((M["kind"] == "minor").sum())
        rows.append(dict(snap=int(r.snap), gal_id=int(r.gal_id), n_major=nM, n_minor=nm, n_mergers=nM + nm,
                         t_mergers=" ".join(f"{t:.2f}{'M' if k == 'major' else 'm'}" for t, k in zip(M["t"], M["kind"]))))
    out = pd.DataFrame(rows, columns=["snap", "gal_id", "n_major", "n_minor", "n_mergers", "t_mergers"])
    out = out.sort_values(["n_mergers", "n_major"], ascending=False, ignore_index=True)
    if verbose and len(out):
        print(f"mergers (mu >= {mu_minor:g}; major >= {mu_major:g}) on {len(out)} chains: median {out['n_mergers'].median():g}, "
              f"max {out['n_mergers'].max()}; {int((out['n_major'] > 0).sum())} with a major")
    return out


def cutout_path(reduced_dir, snap, gx, prefix="m25n512"):
    """The reduced cutout of (snap, gx): ``<dir>/snap_NNN/<prefix>_snapNNN_galGGGGGG.h5`` (= ReducedRender.epoch_path,
    without importing the renderer)."""
    import os
    return os.path.join(str(reduced_dir), "snap_%03d" % int(snap), "%s_snap%03d_gal%06d.h5" % (prefix, int(snap), int(gx)))


def cutout_plan(E, path, reduced_dir, prefix, sim, stages=("z0",), rmax_kpc=100.0, note=""):
    """Write the reduced-particle plan (``build_reduced_particles_job.py`` format) for every (esnap, gx) of ``E`` at
    ``stages`` whose cutout is not on disk -> the list of them (nothing written when none is missing)."""
    import os
    import h5py
    want = sorted({(int(s), int(g)) for s, g, st in zip(E["esnap"], E["gx"], E["stage"]) if st in stages and g >= 0})
    miss = [sg for sg in want if not os.path.exists(cutout_path(reduced_dir, *sg, prefix))]
    if miss:
        with h5py.File(path, "w") as f:
            f.attrs["sim_name"] = sim
            f.attrs["note"] = note or f"gallery cutouts of {'/'.join(stages)}"
            f.attrs["rmax_kpc"] = float(rmax_kpc)
            f.create_dataset("entry_snap", data=np.array([s for s, _ in miss], np.int32))
            f.create_dataset("entry_gx", data=np.array([g for _, g in miss], np.int64))
    return miss
