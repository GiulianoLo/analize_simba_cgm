#!/usr/bin/env python
"""Skip links over the non-reciprocal star-ID main links of one run (registry product ``starid_skip_links``).

A main link G(s) -> P(s-1) is non-reciprocal when P's stars mostly go to another galaxy at s
(:func:`simbanator.histories.links.nonreciprocal`): a satellite that caesar merged into its host for a
snapshot, or a near-equal pair blended into one object. For every such G the job looks 2..``--kmax``
snapshots back for G's own progenitor, accepting the galaxy that holds most of G's stars only when the link
is reciprocal over the k steps (:func:`simbanator.histories.links.skip_links`); it writes
``output/<sim>/starid_links/skip_<s>.hdf5`` next to the links files (an empty file when nothing is flagged),
which the walk uses with ``links="starid_skip"``. Finished files are skipped, so a killed run resumes.

Needs the star-ID links of the run (build_starid_links_job.py) and the particle files of s - kmax .. s.
h5py + numpy only; runs on the cluster (``submit_starid_skip_links.sh``) or locally::

    python projects/pipeline/jobs/build_starid_skip_links_job.py cis25
    python projects/pipeline/jobs/build_starid_skip_links_job.py cis100 --ntasks 4 --task 0
"""
import argparse
import os
import sys
import time

import numpy as np

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # the repository root: the simbanator beside this job wins over an installed one
from simbanator.histories.links import (SKIP_KMAX, galaxy_star_ids, links_path, nonreciprocal, read_links,
                                        skip_links, skip_path, write_skips)
from simbanator.io.simba import Simulation


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sim")
    ap.add_argument("--kmax", type=int, default=SKIP_KMAX, help="snapshots searched back (2..kmax)")
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    sb = Simulation(a.sim)
    snaps = [s for s in range(0, 1000) if links_path(a.sim, s).exists()]
    if not snaps:
        sys.exit(f"{a.sim}: no starid_links files (build_starid_links_job.py first)")
    mine = np.array_split(np.array(snaps, int), max(a.ntasks, 1))[a.task]
    print(f"[{a.sim}] {len(snaps)} links files; task {a.task}/{a.ntasks}: {len(mine)} snapshots; "
          f"kmax = {a.kmax}", flush=True)

    cache = {}                                     # snapshot -> galaxy_star_ids (only the last kmax + 1 kept)

    def star_ids_at(s):
        if s in cache:
            return cache[s]
        cat, snp = sb.get_catalog_file(s), sb.get_snapshot_file(s)
        val = galaxy_star_ids(cat, snp) if (os.path.exists(cat) and os.path.exists(snp)) else None
        cache[s] = val
        return val

    n_tot = dict(flagged=0, relinked=0, born=0, untested=0)
    for s in mine:
        s = int(s)
        out = skip_path(a.sim, s)
        if out.exists() and not a.overwrite:
            print(f"  {s:03d}: exists, skipped", flush=True)
            continue
        t0 = time.time()
        for old in [k for k in cache if k < s - a.kmax or k > s]:
            del cache[old]
        flagged = np.where(nonreciprocal(read_links(a.sim, s, parts=["cur/main", "prev/desc"])))[0]
        if len(flagged):
            cur = star_ids_at(s)
            if cur is None:
                print(f"  {s:03d}: no particle file, {len(flagged)} flagged links untested", flush=True)
                S = dict(gal=flagged, k=np.zeros(len(flagged), np.int64), prog=np.full(len(flagged), -1, np.int64),
                         n_shared=np.zeros(len(flagged), np.int64), frac=np.zeros(len(flagged)))
            else:
                S = skip_links(s, cur, star_ids_at, flagged, kmax=a.kmax)
        else:
            e = np.empty(0, np.int64)
            S = dict(gal=e, k=e, prog=e, n_shared=e, frac=np.empty(0))
        write_skips(out, S, s, kmax=a.kmax)
        k = S["k"]
        n_tot["flagged"] += len(k); n_tot["relinked"] += int((k > 0).sum())
        n_tot["born"] += int((k < 0).sum()); n_tot["untested"] += int((k == 0).sum())
        print(f"  {s:03d}: {len(k)} non-reciprocal -> {int((k == 2).sum())} at k=2, "
              f"{int((k > 2).sum())} further back, {int((k < 0).sum())} born here, {int((k == 0).sum())} untested "
              f"({time.time() - t0:.0f} s)", flush=True)
    print(f"[{a.sim}] task {a.task}: {n_tot['flagged']} flagged links: {n_tot['relinked']} re-linked, "
          f"{n_tot['born']} born, {n_tot['untested']} untested", flush=True)


if __name__ == "__main__":
    main()
