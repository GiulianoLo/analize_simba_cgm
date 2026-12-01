#!/usr/bin/env python
"""Build THE critical-points table of one box (registry product ``critical_points``; process map G3).

Reads the anchor histories (``anchor_histories_<box>.hdf5``, build_anchor_histories_job.py; an older
``ism_prediction_histories`` file through --hist) and writes, per anchor branch,
the event times of :data:`simbanator.histories.events.EVENTS` (AGN onsets from SIMBA's own feedback
branches, SFT / QT from the quench finder, the anchor), the broken-chain flag and the de-duplication
fingerprint. Every analysis reads its events from this table; the recipe is starburst_vs_aging Part 1.

Needs h5py + numpy + pandas + scipy (no caesar). Runs on the cluster (``submit_critical_points.sh``)
or locally, wherever the histories file is readable::

    python projects/pipeline/jobs/build_critical_points_job.py cis25
    python projects/pipeline/jobs/build_critical_points_job.py cis50nox --gate 0.6      # a different X-ray gate (stamped)
    python projects/pipeline/jobs/build_critical_points_job.py cis25 --hist /path/to/ism_prediction_histories_cis25.hdf5 --out x.csv
"""
import argparse
from pathlib import Path

import numpy as np

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # the repository root: the simbanator beside this job wins over an installed one
from simbanator.agn import JET_FEDD, JET_LOGMBH, W_FULL, XRAY_FGAS_MAX
from simbanator.histories.events import CRITICAL_POINT_DEFAULTS as DEF, events_table
from simbanator.io import products
from simbanator.io.registry import CONVENTIONS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("box")
    ap.add_argument("--hist", default=None, help="histories file (default: the registry path)")
    ap.add_argument("--out", default=None, help="output CSV (default: the registry path)")
    ap.add_argument("--gate", type=float, default=XRAY_FGAS_MAX, help="X-ray gate on M_gas/M_*")
    ap.add_argument("--jet-logmbh", type=float, default=JET_LOGMBH)
    ap.add_argument("--jet-fedd", type=float, default=JET_FEDD)
    ap.add_argument("--w-full", type=float, default=W_FULL)
    ap.add_argument("--smooth-window", type=int, default=CONVENTIONS["smooth_window"])
    ap.add_argument("--jump-dex", type=float, default=DEF["jump_dex"])
    ap.add_argument("--nmin", type=int, default=DEF["nmin"])
    a = ap.parse_args(argv)

    hist = Path(a.hist) if a.hist else products.require("anchor_histories", box=a.box)
    out = Path(a.out) if a.out else products.path("critical_points", box=a.box)
    out.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(smooth_window=a.smooth_window, keep_zero=CONVENTIONS["keep_zero"], nmin=a.nmin,
              jump_dex=a.jump_dex, gate=a.gate, jet_logmbh=a.jet_logmbh, jet_fedd=a.jet_fedd, w_full=a.w_full)
    T = events_table(hist, box=a.box, **kw)
    T.to_csv(out, index=False)
    products.stamp(out, "critical_points", source=str(hist), **kw)
    print(f"[{a.box}] {len(T)} branches over {T['snap'].nunique() if len(T) else 0} anchors -> {out}")
    for c in ("t_jet", "t_x1", "t_sft", "t_qt"):
        print(f"  {c:7s} defined on {np.isfinite(T[c]).mean() * 100:5.1f} %" if len(T) else "")
    if len(T):
        print(f"  broken chains: {int(T['broken'].sum())} ({T['broken'].mean() * 100:.1f} %)")


if __name__ == "__main__":
    main()
