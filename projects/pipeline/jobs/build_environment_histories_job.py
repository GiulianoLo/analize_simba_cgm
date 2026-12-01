#!/usr/bin/env python
"""Build the environment histories of one box (registry product ``environment_histories``; process map G5).

For every anchor group of the box's ``anchor_histories`` file, the environment of each chain at every snapshot
(:func:`simbanator.histories.environment.environment_histories`), read on the chain's own catalogue index
(``cat_idx``, so the same links as the histories): central / satellite (the most massive galaxy in stars of the
parent halo, and caesar's own flag), halo members and the satellites' gas / dust / HI / H2, the parent halo's
masses, T_CGM, T_vir, R200c, the distance to the central, the local overdensity 1+delta (counts in a sphere of
2 cMpc/h) and Sigma_N (5th neighbour), tracers M* >= 1e9 in the catalogue's own periodic box.

This is residual_dust_quenching Part 8 (§7a / §7i / §7L / §7N) and §7b, out of the notebook and onto the
star-ID chains. Each catalogue is opened once. Needs h5py + numpy + scipy + astropy (no caesar). Runs on the
cluster (``submit_environment_histories.sh``) or locally, as long as config/simulations.json points at the
catalogues::

    python projects/pipeline/jobs/build_environment_histories_job.py cis25
    python projects/pipeline/jobs/build_environment_histories_job.py cis25 --anchors 134,125 --out /tmp/env.hdf5
    python projects/pipeline/jobs/build_environment_histories_job.py cis100 --sphere 3.0 --knn 10
"""
import argparse
import time
from pathlib import Path

import numpy as np

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # the repository root: the simbanator beside this job wins over an installed one
from simbanator.histories.environment import ENV_DEFAULTS, environment_histories, write_environment_histories
from simbanator.io import products
from simbanator.io.simba import Simulation


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("box")
    ap.add_argument("--anchors", default=None, help="comma-separated anchor snapshots (default: every group)")
    ap.add_argument("--hist", default=None, help="anchor histories file (default: the registry path)")
    ap.add_argument("--out", default=None, help="output HDF5 (default: the registry path)")
    ap.add_argument("--sphere", type=float, default=ENV_DEFAULTS["sphere_r_mpc_h"], help="sphere radius [cMpc/h]")
    ap.add_argument("--knn", type=int, default=ENV_DEFAULTS["k_nn"], help="N of the N-th neighbour density")
    ap.add_argument("--tracer-min", type=float, default=ENV_DEFAULTS["tracer_mstar_min"],
                    help="tracer stellar-mass floor [Msun]")
    a = ap.parse_args(argv)

    sb = Simulation(a.box)
    hist = Path(a.hist) if a.hist else products.require("anchor_histories", box=a.box)
    out = Path(a.out) if a.out else products.path("environment_histories", box=a.box)
    anchors = [int(s) for s in a.anchors.split(",")] if a.anchors else None
    kw = dict(sphere_r_mpc_h=a.sphere, k_nn=a.knn, tracer_mstar_min=a.tracer_min)
    print(f"[{a.box}] {hist} -> {out}  ({kw})", flush=True)
    t0 = time.time()
    state = environment_histories(sb, hist, anchors=anchors, **kw)
    if out.exists() and anchors is None:
        out.unlink()                                   # a full rebuild starts from an empty file
    write_environment_histories(out, state, overwrite=True)
    links = {str(s.get("tree_links")) for s in state.values()}
    products.stamp(out, "environment_histories", tree_links=links.pop() if len(links) == 1 else sorted(links),
                   anchor_histories=str(hist), **kw)
    for s, st in sorted(state.items()):
        D = st["data"]
        cen = D["is_central"][0]
        agree = np.nanmean(D["is_central"] == D["caesar_central"]) if np.isfinite(D["caesar_central"]).any() else np.nan
        print(f"    anchor {s}: {len(st['ids'])} chains x {len(st['snaps'])} snapshots; at the anchor "
              f"central {np.nanmean(cen):.2f}, median log(1+delta) {np.nanmedian(np.log10(D['overdens'][0])):+.2f}; "
              f"filled {np.isfinite(D['n_memb']).mean():.2f}; is_central = caesar flag on {agree:.3f}")
    print(f"  -> {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
