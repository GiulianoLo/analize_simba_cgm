#!/usr/bin/env python
"""Build the anchor histories of one box (registry product ``anchor_histories``; process map G4).

For every anchor snapshot of the shared ladder (``ANCHOR_END_SNAP``), the main branch of each sample
galaxy is followed back to the anchor's end snapshot, reading each caesar catalogue once
(:func:`simbanator.histories.properties.anchor_histories`), on the star-ID links (G1) by default.
This is paper_ism_prediction_boxes Part 6a's build_histories, out of the notebook.

The sample (which galaxies at which anchor):
  * default: the m25 quenched rule (selection.quenched_sample, the Part 0 values below) on the catalogue
    cache ``ism_prediction_catalogue`` — the galaxies Part 6a built;
  * ``--galaxies file.csv``: any table with ``box``, ``snap``, ``gal_id`` (catalogue index).

Links: ``registry.tree_links_for(box)`` — star-ID for cis25 / cis100, caesar progen for cis50 / cis50nox
(no particle files there). On star-ID links an anchor whose ladder goes below the earliest links file ends
there instead (cis25: snapshot 19, its particle files start there); the file records end_snap per anchor.

An anchor whose ladder has a missing catalogue is reported and skipped. Needs h5py + numpy + pandas +
astropy (no caesar); the star-ID links must exist (build_starid_links_job.py). Runs on the cluster
(``submit_anchor_histories.sh``) or locally, as long as config/simulations.json points at the catalogues::

    python projects/pipeline/jobs/build_anchor_histories_job.py cis25
    python projects/pipeline/jobs/build_anchor_histories_job.py cis25 --anchors 134,125 --out /tmp/h.hdf5
    python projects/pipeline/jobs/build_anchor_histories_job.py cis25 --links progen          # caesar progen (the old files)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # the repository root: the simbanator beside this job wins over an installed one
from simbanator.histories.properties import ANCHOR_END_SNAP, anchor_histories, ladder_missing, write_anchor_histories
from simbanator.io import products
from simbanator.io.registry import tree_links_for
from simbanator.io.simba import Simulation
from simbanator.io.tables import read_table
from simbanator.selection import quenched_sample

# the m25 quenched rule of paper_ism_prediction_boxes Part 0 (its values on 2026-10-22, the cluster copy)
SAMPLE = dict(mass_floor=10.0, passive_factor=0.2, ngas_min=21, nstar_min=20, dust_to_h2_min=0.0)


def default_sample(box):
    """The Part 0/1 sample Q of one box: the quenched rule on the catalogue cache -> (snap, gal_id) rows."""
    C = read_table(products.require("ism_prediction_catalogue")).to_pandas()
    C = C[C["box"] == box]
    ok, _ = quenched_sample(C["mstar"], C["sfr"], C["t_H_gyr"].to_numpy(float) * 1e9, ngas=C["ngas"],
                            nstar=C["nstar"], mdust=C["mdust"], mh2=C["mh2"], **SAMPLE)
    return C.loc[np.asarray(ok, bool), ["snap", "gal_id"]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("box")
    ap.add_argument("--anchors", default=None, help="comma-separated anchor snapshots (default: the ladder)")
    ap.add_argument("--galaxies", default=None, help="CSV with box, snap, gal_id (default: the quenched rule)")
    ap.add_argument("--links", default=None, choices=("starid", "starid_skip", "progen"),
                    help="progenitor links (default: registry.tree_links_for(box): progen for cis50 / cis50nox)")
    ap.add_argument("--out", default=None, help="output HDF5 (default: the registry path)")
    ap.add_argument("--keep", action="store_true", help="keep anchor groups already in the file")
    a = ap.parse_args(argv)

    sb = Simulation(a.box)
    a.links = a.links or tree_links_for(a.box)
    G = pd.read_csv(a.galaxies) if a.galaxies else default_sample(a.box)
    if "box" in G:
        G = G[G["box"] == a.box]
    want = [int(s) for s in a.anchors.split(",")] if a.anchors else sorted(ANCHOR_END_SNAP)
    out = Path(a.out) if a.out else products.path("anchor_histories", box=a.box)
    done = set()
    if a.keep and out.exists():
        import h5py
        with h5py.File(out, "r") as f:
            done = {int(k[4:]) for k in f if k.startswith("snap")}
    anchors = {}
    for s in want:
        ids = np.sort(G.loc[G["snap"] == s, "gal_id"].to_numpy(np.int64))
        if not len(ids) or s in done:
            continue
        if s not in ANCHOR_END_SNAP:
            print(f"  anchor {s}: not on the ladder (ANCHOR_END_SNAP) — skipped"); continue
        miss = ladder_missing(sb, s, ANCHOR_END_SNAP[s])
        if miss:
            print(f"  anchor {s}: ladder incomplete, {len(miss)} catalogues missing ({miss[0]}-{miss[-1]}) — skipped")
            continue
        anchors[s] = ids
    if not anchors:
        print(f"[{a.box}] nothing to build"); return
    print(f"[{a.box}] anchors {sorted(anchors)}: {sum(len(v) for v in anchors.values())} galaxies, links = {a.links}",
          flush=True)
    t0 = time.time()
    state, absent = anchor_histories(sb, anchors, links=a.links)
    for k, ss in absent.items():
        print(f"    '{k}' absent from {len(ss)} catalogues ({min(ss)}-{max(ss)}): NaN there")
    if out.exists() and not a.keep:
        out.unlink()                                   # a rebuild starts from an empty file
    write_anchor_histories(out, state, overwrite=True)
    products.stamp(out, "anchor_histories", tree_links=a.links, sample=a.galaxies or SAMPLE,
                   end_snap={int(k): int(v["end_snap"]) for k, v in state.items()})
    for s, st in sorted(state.items()):
        frac = np.isfinite(st["data"]["mstar"]).mean(axis=1)
        print(f"    anchor {s}: {len(st['ids'])} chains x {len(st['z'])} snapshots; alive at z = 2 / 4: "
              f"{np.interp(2.0, st['z'], frac):.2f} / {np.interp(4.0, st['z'], frac):.2f}")
    print(f"  -> {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
