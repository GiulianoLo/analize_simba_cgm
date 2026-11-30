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
    if links == "starid":
        if not os.path.exists(sb.get_caesar_file(int(snap) - 1)):
            return None                                # first catalogue of the run: no progenitors
        L = read_links(sb.name, snap, parts=["cur/main", "cur/second"])
        return np.stack([L["cur/main"], L["cur/second"]], axis=1).astype(np.int64)
    if links != "progen":
        raise ValueError(f"links must be 'starid' or 'progen', not {links!r}")
    from .trees import progen_tree_file
    tf = progen_tree_file(sb, snap)
    if tf is None:
        return None
    with h5py.File(tf, "r") as f:
        p = np.asarray(f["tree_data/progen_galaxy_star"][:], np.int64)
    return p[:, None] if p.ndim == 1 else p
