"""Merger-tree links from star-particle IDs (gap G1 of the process map).

Caesar's ``tree_data/progen_galaxy_star`` (and the ``progen_links`` sidecars of cis25) keep only the
two largest progenitors and mislink ~6 % of satellites per step (the second contributor taken as the
main one; lesson 2026-11). Here the links come straight from the star particles: every galaxy at
snapshot ``s`` is matched to the galaxies at ``s - 1`` that hold the same star ParticleIDs, and EVERY
contributor is kept, with its count of shared stars. The main progenitor, the descendant and the
mergers (:mod:`.mergers`, :func:`~simbanator.histories.mergers.starid_mergers`) are all read from
that one table.

One file per snapshot pair, registry product ``starid_links``::

    {sim}/starid_links/links_{snap:03d}.hdf5     (pair snap-1 -> snap)
      contrib/cur, contrib/prev, contrib/n   every (galaxy at snap, galaxy at snap-1, shared stars)
      cur/main, cur/second                   largest / second-largest contributor at snap-1 (-1 none)
      cur/nstar, cur/mstar                   stars in the galaxy, catalogue stellar mass
      prev/desc, prev/desc_frac              galaxy at snap holding most of its stars, and that fraction
      prev/nstar, prev/mstar

Written by ``build_starid_links_job.py`` (cluster or local; h5py + numpy only, no caesar).
Read with :func:`read_links` / :func:`progenitor_links`.
"""
import os

import h5py
import numpy as np

STARS = "PartType4/ParticleIDs"


# ── one catalogue: the star IDs of every galaxy ─────────────────────────────────────────────

def galaxy_star_ids(cat_path, snap_path):
    """The star ParticleIDs held by each galaxy of a caesar catalogue.

    Returns ``(ids, owner, n_gal)``: the IDs sorted, the owning galaxy index of each, and the number
    of galaxies. The catalogue stores members as snapshot positions (``lists/slist`` between
    ``slist_start`` and ``slist_end``), so the snapshot's ``PartType4/ParticleIDs`` is needed too.
    """
    with h5py.File(cat_path, "r") as f:
        if "galaxy_data/slist_start" not in f:         # an early catalogue with no galaxy yet: no group at all
            z = np.empty(0, np.int64)
            return z, z, 0
        g = f["galaxy_data"]
        s = g["slist_start"][:].astype(np.int64)
        e = g["slist_end"][:].astype(np.int64)
        fl = g["lists/slist"][:].astype(np.int64) if "lists/slist" in g else np.empty(0, np.int64)
    n = len(s)
    if not len(fl):
        z = np.empty(0, np.int64)
        return z, z, n
    ln = np.maximum(e - s, 0)
    own = np.repeat(np.arange(n), ln)
    # positions s[k] .. e[k]-1 for every galaxy k, without a Python loop
    off = np.repeat(s - np.r_[0, np.cumsum(ln)[:-1]], ln)
    pos = np.arange(int(ln.sum()), dtype=np.int64) + off
    with h5py.File(snap_path, "r") as f:
        ids = f[STARS][:]
    gi = np.asarray(ids[fl[pos]], np.int64)
    o = np.argsort(gi, kind="stable")
    return gi[o], own[o], n


# ── one step: every shared-star pair ───────────────────────────────────────────────────────

def starid_contributions(prev, cur):
    """Every (galaxy now, galaxy before, shared stars) pair between two snapshots.

    ``prev`` / ``cur`` are :func:`galaxy_star_ids` results for snapshots ``s - 1`` and ``s``.
    Returns ``(c_cur, c_prev, c_n)`` sorted by current galaxy, then by descending count.
    """
    i0, o0, n0 = prev
    i1, o1, _ = cur
    if len(i0) == 0 or len(i1) == 0:
        z = np.empty(0, np.int64)
        return z, z, z
    p = np.minimum(np.searchsorted(i0, i1), len(i0) - 1)
    hit = i0[p] == i1
    a, b = o1[hit], o0[p[hit]]
    key, cnt = np.unique(a * np.int64(n0) + b, return_counts=True)
    ka, kb = key // n0, key % n0
    o = np.lexsort((-cnt, ka))
    return ka[o], kb[o], cnt[o].astype(np.int64)


def links_from_contributions(c_cur, c_prev, c_n, n_prev, n_cur, nstar_prev):
    """Main / second progenitor of each current galaxy, and the descendant of each previous one.

    Returns ``dict(main, second, desc, desc_frac)``: ``main`` / ``second`` (length ``n_cur``) are the
    largest / second-largest contributors by shared stars, ``desc`` (length ``n_prev``) the galaxy that
    holds most of a previous galaxy's stars and ``desc_frac`` that share of its stars (-1 / 0: none).
    """
    main = np.full(n_cur, -1, np.int64)
    second = np.full(n_cur, -1, np.int64)
    if len(c_cur):
        first = np.r_[True, c_cur[1:] != c_cur[:-1]]           # input is sorted by (cur, -n)
        main[c_cur[first]] = c_prev[first]
        sec = np.r_[False, (~first[1:]) & first[:-1]]
        second[c_cur[sec]] = c_prev[sec]
    desc = np.full(n_prev, -1, np.int64)
    dfrac = np.zeros(n_prev)
    if len(c_cur):
        o = np.lexsort((-c_n, c_prev))
        kb, ka, cn = c_prev[o], c_cur[o], c_n[o]
        first = np.r_[True, kb[1:] != kb[:-1]]
        desc[kb[first]] = ka[first]
        dfrac[kb[first]] = cn[first] / np.maximum(np.asarray(nstar_prev)[kb[first]], 1)
    return dict(main=main, second=second, desc=desc, desc_frac=dfrac)


def build_links(prev, cur, mstar_prev=None, mstar_cur=None):
    """Everything one links file holds, from two :func:`galaxy_star_ids` results (see the module doc)."""
    n0, n1 = prev[2], cur[2]
    nst0 = np.bincount(prev[1], minlength=n0)
    nst1 = np.bincount(cur[1], minlength=n1)
    c_cur, c_prev, c_n = starid_contributions(prev, cur)
    L = links_from_contributions(c_cur, c_prev, c_n, n0, n1, nst0)
    nan0, nan1 = np.full(n0, np.nan), np.full(n1, np.nan)
    return {"contrib/cur": c_cur, "contrib/prev": c_prev, "contrib/n": c_n,
            "cur/main": L["main"], "cur/second": L["second"], "cur/nstar": nst1,
            "cur/mstar": nan1 if mstar_cur is None else np.asarray(mstar_cur, float),
            "prev/desc": L["desc"], "prev/desc_frac": L["desc_frac"], "prev/nstar": nst0,
            "prev/mstar": nan0 if mstar_prev is None else np.asarray(mstar_prev, float)}


# ── files ──────────────────────────────────────────────────────────────────────────────────

def links_path(sim, snap):
    """The ``starid_links`` file of the pair ``snap - 1 -> snap`` (registry product)."""
    from ..io import products
    return products.path("starid_links", sim=sim, snap=f"{int(snap):03d}")


def write_links(path, L, snap, redshift=np.nan):
    """Write one :func:`build_links` dict to ``path`` and stamp it."""
    from ..io import products
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    tmp = str(path) + ".part"
    with h5py.File(tmp, "w") as f:
        for k, v in L.items():
            f.create_dataset(k, data=v, compression="gzip", compression_opts=1)
        f.attrs["snap"] = int(snap)
        f.attrs["snap_prev"] = int(snap) - 1
        f.attrs["redshift"] = float(redshift)
    os.replace(tmp, str(path))
    products.stamp(path, "starid_links")
    return path


def read_links(sim, snap, parts=None):
    """One links file as a dict (``parts``: the keys to read; default all). FileNotFoundError names the job."""
    from ..io import products
    p = products.require("starid_links", sim=sim, snap=f"{int(snap):03d}")
    with h5py.File(p, "r") as f:
        keys = parts or [f"{g}/{k}" for g in f for k in f[g]]
        return {k: f[k][:] for k in keys}


def nonreciprocal(L):
    """Galaxies at ``snap`` whose main progenitor descends mainly into ANOTHER galaxy (a non-reciprocal link).

    ``L``: one links file (:func:`read_links`; needs ``cur/main`` and ``prev/desc``). A healthy main link is
    reciprocal (P is G's main progenitor and G is P's main descendant). The typical failure is a satellite
    that caesar merged into its host for a snapshot: its stars were inside the host, so its "main progenitor"
    is the host, whose main descendant is the host. Returns a boolean array over the galaxies at ``snap``
    (False where there is no progenitor).
    """
    main = np.asarray(L["cur/main"], np.int64)
    desc = np.asarray(L["prev/desc"], np.int64)
    has = main >= 0
    out = np.zeros(len(main), bool)
    out[has] = desc[main[has]] != np.arange(len(main))[has]
    return out


# ── skip links: the non-reciprocal steps matched further back ────────────────────────────────

SKIP_KMAX = 3
"""Snapshots searched back for a flagged galaxy's own progenitor (s-2 ... s-SKIP_KMAX)."""


def skip_links(snap, cur, star_ids_at, flagged, kmax=SKIP_KMAX):
    """For each ``flagged`` galaxy at ``snap`` (non-reciprocal main link), its own progenitor further back.

    ``cur``: :func:`galaxy_star_ids` at ``snap``; ``star_ids_at(s)``: the same at an earlier snapshot, or None
    when that snapshot has no catalogue / particle file. For k = 2 .. ``kmax`` the galaxy C at ``snap - k``
    holding most of G's stars is accepted when the link is reciprocal over the k steps (most of C's stars
    that are in a galaxy at ``snap`` are in G): a satellite still inside its host fails (the host's stars go
    to the host), G's own progenitor in a blended near-equal pair passes.

    Returns a dict of arrays over the flagged galaxies: ``gal``; ``k`` (snapshots back; -1 = tested up to
    ``kmax`` without a reciprocal match: G is born at ``snap``, the branch ends; 0 = not testable, the
    earlier snapshots are missing, the one-step link is kept); ``prog`` (index at ``snap - k``, -1 if none);
    ``n_shared``; ``frac`` (= n_shared / G's stars).
    """
    gal = np.asarray(flagged, np.int64)
    k_out = np.zeros(len(gal), np.int64)
    prog = np.full(len(gal), -1, np.int64)
    nsh = np.zeros(len(gal), np.int64)
    frac = np.zeros(len(gal))
    nst = np.bincount(cur[1], minlength=cur[2])
    todo = np.ones(len(gal), bool)
    for k in range(2, int(kmax) + 1):
        if not todo.any():
            break
        prev = star_ids_at(int(snap) - k)
        if prev is None:                              # not testable to kmax (missing snapshots): keep the one-step link
            k_out[todo] = 0
            todo[:] = False
            break
        c_cur, c_prev, c_n = starid_contributions(prev, cur)
        L = links_from_contributions(c_cur, c_prev, c_n, prev[2], cur[2], np.bincount(prev[1], minlength=prev[2]))
        for i in np.where(todo)[0]:
            g = gal[i]
            C = int(L["main"][g])
            if C >= 0 and int(L["desc"][C]) == g:
                n = int(c_n[(c_cur == g) & (c_prev == C)].sum())
                k_out[i], prog[i], nsh[i] = k, C, n
                frac[i] = n / max(nst[g], 1)
                todo[i] = False
            else:
                k_out[i] = -1                         # tested at this k, no reciprocal match (yet)
    return dict(gal=gal, k=k_out, prog=prog, n_shared=nsh, frac=frac)


def skip_path(sim, snap):
    """The ``starid_skip_links`` file of ``snap`` (registry product)."""
    from ..io import products
    return products.path("starid_skip_links", sim=sim, snap=f"{int(snap):03d}")


def write_skips(path, S, snap, kmax=SKIP_KMAX):
    """Write one :func:`skip_links` dict (an empty one too: the file says the snapshot was processed)."""
    from ..io import products
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    tmp = str(path) + ".part"
    with h5py.File(tmp, "w") as f:
        for k, v in S.items():
            f.create_dataset(k, data=v)
        f.attrs["snap"] = int(snap)
        f.attrs["kmax"] = int(kmax)
    os.replace(tmp, str(path))
    products.stamp(path, "starid_skip_links", kmax=int(kmax))
    return path


def read_skips(sim, snap):
    """``{galaxy at snap: (k, index at snap - k)}`` of one skip-links file (FileNotFoundError names the job)."""
    from ..io import products
    p = products.require("starid_skip_links", sim=sim, snap=f"{int(snap):03d}")
    with h5py.File(p, "r") as f:
        return {int(g): (int(k), int(q)) for g, k, q in zip(f["gal"][:], f["k"][:], f["prog"][:])}


def main_progenitor_steps(sb, snap, links=None):
    """The walk's step at ``snap``: ``(main, skips)``.

    ``main``: index at ``snap - 1`` of every galaxy's main progenitor (-1 none; None when ``snap - 1`` has no
    links / catalogue); ``skips``: ``{galaxy: (k, index at snap - k)}`` for ``links="starid_skip"`` (the
    non-reciprocal steps; k = -1 ends the branch, k = 0 keeps the one-step link), else ``{}``.
    """
    from ..io.registry import tree_links_for
    links = links or tree_links_for(getattr(sb, "name", ""))
    p = progenitor_links(sb, snap, links=links)
    main = None if p is None else p[:, 0]
    if links != "starid_skip" or main is None:
        return main, {}
    return main, {g: kq for g, kq in read_skips(sb.name, snap).items() if kq[0] != 0}


def starid_floor(sim, hi):
    """The lowest snapshot a star-ID walk from ``hi`` reaches: the links files ``hi, hi-1, ...`` exist down to it.

    A run whose earliest particle files are missing (m25: no snapshots 10-18) has no links below them,
    so a main branch on star-ID links ends here (user decision 2026-11-28: stop, do not switch links).
    """
    s = int(hi)
    while links_path(sim, s).exists():
        s -= 1
    return s


def progenitor_links(sb, snap, links=None):
    """``(n_gal, 2)`` catalogue index at ``snap - 1`` of the main and second progenitor of every galaxy at ``snap``.

    ``links`` = ``"starid"`` (the default of :func:`registry.tree_links_for` for this run; reads
    ``starid_links``) or ``"progen"`` (caesar's ``tree_data/progen_galaxy_star`` in the catalogue or
    its ``progen_links`` sidecar). Returns None when ``snap - 1`` has no catalogue, or (``"progen"``) no tree file; a missing
    ``starid_links`` file raises, naming the job (no silent fall-back to the other links).
    """
    from ..io.registry import tree_links_for
    links = links or tree_links_for(getattr(sb, "name", ""))
    if links in ("starid", "starid_skip"):           # starid_skip: the same one-step links (+ skips in the walk)
        if not os.path.exists(sb.get_caesar_file(int(snap) - 1)):
            return None                                # first catalogue of the run: no progenitors
        L = read_links(sb.name, snap, parts=["cur/main", "cur/second"])
        return np.stack([L["cur/main"], L["cur/second"]], axis=1).astype(np.int64)
    if links != "progen":
        raise ValueError(f"links must be 'starid', 'starid_skip' or 'progen', not {links!r}")
    from .trees import progen_tree_file
    tf = progen_tree_file(sb, snap)
    if tf is None:
        return None
    with h5py.File(tf, "r") as f:
        p = np.asarray(f["tree_data/progen_galaxy_star"][:], np.int64)
    return p[:, None] if p.ndim == 1 else p
