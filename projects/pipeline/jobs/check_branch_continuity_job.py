#!/usr/bin/env python
"""Do the traced main branches move continuously through space? (registry product ``branch_continuity``)

For every chain of a box's anchor histories (the same galaxies, the same snapshot range: the file's
``end_snap``), the branch is walked again with each galaxy's position, velocity and size, and every step is
compared with the displacement its own velocity predicts (:mod:`simbanator.histories.continuity`): a JUMP is
a step off that line by more than ``max(--floor-kpc, --k-rhalf x r_half)`` (physical), a BREAK a chain that
stops while still more massive than ``--break-mstar``. Where both exist (cis25, cis100) the branches are
walked on BOTH links, star-ID and caesar progen: the same galaxies, so the two jump rates compare directly
whatever the thresholds; cis50 / cis50nox only have progen.

Writes ``continuity_<box>_<links>_chains.csv`` (one row per chain) and ``..._jumps.csv`` (one row per
flagged step, with the catalogue indices on both sides) to ``output/box_resolution/histories/`` (or
``--out``), and prints the summary. Needs h5py / numpy / pandas / astropy; runs on the cluster
(``submit_branch_continuity.sh``) or locally::

    python projects/pipeline/jobs/check_branch_continuity_job.py cis25
    python projects/pipeline/jobs/check_branch_continuity_job.py cis100 --links starid --anchors 134
"""
import argparse
import time
from pathlib import Path

import h5py
import numpy as np

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # the repository root: the simbanator beside this job wins over an installed one
from simbanator.histories.continuity import continuity_table, step_residuals, trace_posvel
from simbanator.io import products
from simbanator.io.registry import tree_links_for
from simbanator.io.simba import Simulation


def read_traced(hist):
    """The anchors, gal_ids and end snapshots of an anchor-histories file."""
    anchors, end = {}, {}
    with h5py.File(hist, "r") as f:
        for k in f:
            if not k.startswith("snap"):
                continue
            a = int(k[4:])
            anchors[a] = f[k]["gal_ids"][:].astype(np.int64)
            end[a] = int(f[k].attrs["end_snap"]) if "end_snap" in f[k].attrs else int(f[k]["snaps"][-1])
    return anchors, end


def summary(chains, state, boxsize, links):
    print(f"  links = {links}:")
    print(f"    {'anchor':>6s} {'chains':>6s} {'jumped':>7s} {'cen':>6s} {'sat':>6s} {'broken':>7s} {'offtrk':>7s}"
          f"   step resid p50 / p90 / p99 [kpc]")
    for a in sorted(state):
        c = chains[chains.anchor == a]
        if not len(c):
            continue
        R = step_residuals(state[a], boxsize)["resid"]
        q = np.nanpercentile(R, [50, 90, 99]) if np.isfinite(R).any() else [np.nan] * 3
        j = c.n_jump > 0
        cen, sat = c.central == 1, c.central == 0
        print(f"    {a:6d} {len(c):6d} {j.mean():7.1%} {j[cen].mean() if cen.any() else np.nan:6.1%} "
              f"{j[sat].mean() if sat.any() else np.nan:6.1%} {c.broken.mean():7.1%} {(c.n_offtrack > 0).mean():7.1%}"
              f"   {q[0]:6.1f} / {q[1]:6.1f} / {q[2]:7.1f}")
    j = chains.n_jump > 0
    print(f"    ALL    {len(chains):6d} {j.mean():7.1%} {j[chains.central == 1].mean():6.1%} "
          f"{j[chains.central == 0].mean():6.1%} {chains.broken.mean():7.1%} {(chains.n_offtrack > 0).mean():7.1%}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("box")
    ap.add_argument("--hist", default=None, help="anchor-histories file (default: the registry product)")
    ap.add_argument("--links", default=None, help="comma-separated: starid,starid_skip,progen (default: the box's links + progen)")
    ap.add_argument("--anchors", default=None, help="comma-separated anchor snapshots (default: all in the file)")
    ap.add_argument("--floor-kpc", type=float, default=30.0, help="jump threshold floor [physical kpc]")
    ap.add_argument("--k-rhalf", type=float, default=5.0, help="jump threshold in stellar half-mass radii")
    ap.add_argument("--break-mstar", type=float, default=1e9, help="a chain stopping above this M* is a break")
    ap.add_argument("--dlogm-min", type=float, default=0.3,
                    help="a step off the line is a mislink only if |dlog M*| >= this (else off-track)")
    ap.add_argument("--out", default=None, help="output directory (default: next to the anchor histories)")
    a = ap.parse_args(argv)

    sb = Simulation(a.box)
    hist = Path(a.hist) if a.hist else products.require("anchor_histories", box=a.box)
    anchors, end = read_traced(hist)
    if a.anchors:
        keep = {int(s) for s in a.anchors.split(",")}
        anchors = {s: v for s, v in anchors.items() if s in keep}
    kinds = a.links.split(",") if a.links else ([tree_links_for(a.box), "progen"] if tree_links_for(a.box) != "progen"
                                                else ["progen"])
    out = Path(a.out) if a.out else Path(hist).parent
    out.mkdir(parents=True, exist_ok=True)
    knobs = dict(floor_kpc=a.floor_kpc, k_rhalf=a.k_rhalf, break_mstar=a.break_mstar, dlogm_min=a.dlogm_min)
    print(f"[{a.box}] {sum(len(v) for v in anchors.values())} chains at anchors {sorted(anchors)} "
          f"(from {hist.name}); links {kinds}; jump = resid > max({a.floor_kpc:g} kpc, {a.k_rhalf:g} r_half) "
          f"and |dlog M*| >= {a.dlogm_min:g}",
          flush=True)
    for links in kinds:
        t0 = time.time()
        state, boxsize = trace_posvel(sb, anchors, {s: end[s] for s in anchors}, links=links, verbose=False)
        chains, jumps = continuity_table(state, boxsize, **knobs)
        chains.insert(0, "links", links); jumps.insert(0, "links", links)
        chains.insert(0, "box", a.box); jumps.insert(0, "box", a.box)
        pc, pj = out / f"continuity_{a.box}_{links}_chains.csv", out / f"continuity_{a.box}_{links}_jumps.csv"
        chains.to_csv(pc, index=False); jumps.to_csv(pj, index=False)
        for p in (pc, pj):
            products.stamp(p, "branch_continuity", tree_links=links, hist=str(hist), **knobs)
        summary(chains, state, boxsize, links)
        print(f"    -> {pc.name}, {pj.name} ({int(jumps.mislink.sum())} mislinked steps, "
              f"{int((~jumps.mislink).sum())} off-track; {time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
