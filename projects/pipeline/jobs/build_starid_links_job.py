#!/usr/bin/env python
"""Build the star-ID merger-tree links of one run (registry product ``starid_links``; process map G1).

For every snapshot pair ``s - 1 -> s`` in the range, the galaxies of the two caesar catalogues are
matched by the ParticleIDs of their star particles (:mod:`simbanator.histories.links`), and one file
``output/<sim>/starid_links/links_<s>.hdf5`` is written with every contributor, the main / second
progenitor and the descendant. Finished files are skipped, so a killed run resumes.

Needs h5py + numpy only (no caesar). It runs on the cluster (``submit_starid_links.sh``) or locally,
as long as config/simulations.json points at readable catalogues and snapshots::

    python projects/pipeline/jobs/build_starid_links_job.py cis25                 # every pair the run has
    python projects/pipeline/jobs/build_starid_links_job.py cis25 --hi 151 --lo 100
    python projects/pipeline/jobs/build_starid_links_job.py cis25 --ntasks 4 --task 0   # one chunk of a SLURM array
"""
import argparse
import os
import sys
import time

import h5py
import numpy as np

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # the repository root: the simbanator beside this job wins over an installed one
from simbanator.histories.links import build_links, galaxy_star_ids, links_path, write_links
from simbanator.io.simba import Simulation


def _catalogue_mass_z(path):
    with h5py.File(path, "r") as f:
        ms = "galaxy_data/dicts/masses.stellar"         # absent in an early catalogue with no galaxy
        m = f[ms][:].astype(float) if ms in f else np.empty(0)
        z = float(f["simulation_attributes"].attrs.get("redshift", np.nan)) if "simulation_attributes" in f else np.nan
    return m, z


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sim")
    ap.add_argument("--hi", type=int, default=None, help="last snapshot (default: the latest catalogue)")
    ap.add_argument("--lo", type=int, default=None, help="first snapshot of a pair (default: the earliest catalogue)")
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    sb = Simulation(a.sim)
    have = [s for s in range(0, 1000) if os.path.exists(sb.get_catalog_file(s))]
    if not have:
        sys.exit(f"{a.sim}: no catalogue found under {sb.catalog_dir}")
    hi = a.hi if a.hi is not None else max(have)
    lo = a.lo if a.lo is not None else min(have)
    # the pairs s-1 -> s with both catalogues AND both snapshots (the star IDs live in the snapshot);
    # chunks are contiguous so each chunk reads a catalogue once
    snap_ok = {s for s in have if os.path.exists(sb.get_snapshot_file(s))}
    pairs = [s for s in range(lo + 1, hi + 1) if s in have and s - 1 in have]
    nosnap = [s for s in pairs if s not in snap_ok or s - 1 not in snap_ok]
    pairs = [s for s in pairs if s not in nosnap]
    if nosnap:
        print(f"[{a.sim}] {len(nosnap)} pairs skipped, a snapshot is missing (no star IDs): "
              f"{nosnap[0] - 1}->{nosnap[0]} .. {nosnap[-1] - 1}->{nosnap[-1]}", flush=True)
    if not pairs:
        sys.exit(f"{a.sim}: no pair with both snapshots under {sb.data_dir} — star-ID links need the particle files")
    mine = np.array_split(np.array(pairs, int), max(a.ntasks, 1))[a.task]
    print(f"[{a.sim}] {len(pairs)} pairs in {lo}..{hi}; task {a.task}/{a.ntasks}: {len(mine)} pairs", flush=True)

    prev = None                                   # (snap, star ids, mstar) of the previous snapshot
    for s in mine:
        out = links_path(a.sim, s)
        if out.exists() and not a.overwrite:
            print(f"  {s:03d}: exists, skipped", flush=True)
            prev = None
            continue
        t0 = time.time()
        if prev is None or prev[0] != s - 1:
            cat0 = sb.get_catalog_file(s - 1)
            prev = (s - 1, galaxy_star_ids(cat0, sb.get_snapshot_file(s - 1)), _catalogue_mass_z(cat0)[0])
        cat1 = sb.get_catalog_file(s)
        cur_ids = galaxy_star_ids(cat1, sb.get_snapshot_file(s))
        m1, z1 = _catalogue_mass_z(cat1)
        L = build_links(prev[1], cur_ids, mstar_prev=prev[2], mstar_cur=m1)
        write_links(out, L, s, redshift=z1)
        n_main = int((L["cur/main"] >= 0).sum())
        print(f"  {s:03d} (z = {z1:.3f}): {cur_ids[2]} galaxies, {n_main} with a progenitor, "
              f"{len(L['contrib/n'])} contributor pairs, {time.time() - t0:.0f} s", flush=True)
        prev = (s, cur_ids, m1)


if __name__ == "__main__":
    main()
