#!/usr/bin/env python
"""How many star-ID main links are NON-RECIPROCAL? (sizing the satellite-blended-into-host problem)

A main link G(s) -> P(s-1) is non-reciprocal when P's stars mostly go to ANOTHER galaxy at s
(:func:`simbanator.histories.links.nonreciprocal`). The typical case: a satellite that caesar merged into its
host for a snapshot, so its "main progenitor" is the host; the walk then follows the host back. Only the
links files are read (plus each catalogue's ``central`` flag).

Prints and writes (``output/box_resolution/histories/`` or ``--out``):
  * ``nonreciprocal_<box>_snaps.csv`` - per snapshot, galaxies above ``--mmin`` with a progenitor: how many
    links are non-reciprocal, how many of those have a progenitor ``>= --host-ratio`` times more massive
    (the host pattern), centrals / satellites;
  * ``nonreciprocal_<box>_chains.csv`` - for every chain of the box's anchor histories (walked again on the
    links alone): the number of non-reciprocal steps and the first one; when the continuity check's
    ``continuity_<box>_starid_chains.csv`` exists, its jump flag is added and the two are cross-tabulated.

    python projects/pipeline/jobs/count_nonreciprocal_links_job.py cis100
    python projects/pipeline/jobs/count_nonreciprocal_links_job.py cis25 --mmin 1e8
"""
import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # the repository root: the simbanator beside this job wins over an installed one
from simbanator.histories.links import links_path, nonreciprocal, read_links
from simbanator.io import products
from simbanator.io.paths import output_dir
from simbanator.io.simba import Simulation


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("box")
    ap.add_argument("--mmin", type=float, default=1e9, help="count galaxies above this M* [Msun] (at snapshot s)")
    ap.add_argument("--host-ratio", type=float, default=3.0, help="'host pattern': M*(progenitor) / M*(galaxy) >= this")
    ap.add_argument("--hist", default=None, help="anchor-histories file (default: the registry product, if any)")
    ap.add_argument("--out", default=None, help="output folder (default: output/box_resolution/histories)")
    a = ap.parse_args(argv)

    sb = Simulation(a.box)
    snaps = sorted(s for s in range(0, 1000) if links_path(a.box, s).exists())
    if not snaps:
        raise SystemExit(f"{a.box}: no starid_links files (build_starid_links_job.py)")
    out = Path(a.out) if a.out else output_dir("box_resolution", "histories", create=True)
    print(f"[{a.box}] {len(snaps)} links files ({snaps[0]}-{snaps[-1]}); M* >= {a.mmin:.1e}, "
          f"host pattern = progenitor >= {a.host_ratio:g} x the galaxy", flush=True)

    rows, NR, MAIN = [], {}, {}
    for s in snaps:
        L = read_links(a.box, s, parts=["cur/main", "prev/desc", "cur/mstar", "prev/mstar"])
        nr = nonreciprocal(L)
        NR[s], MAIN[s] = nr, np.asarray(L["cur/main"], np.int64)
        main, m1, m0 = L["cur/main"], L["cur/mstar"], L["prev/mstar"]
        has = main >= 0
        big = has & (m1 >= a.mmin)
        ratio = np.full(len(main), np.nan)
        ratio[has] = m0[main[has]] / m1[has]
        host = nr & (ratio >= a.host_ratio)
        cat = sb.get_caesar_file(s)
        cen = None
        if os.path.exists(cat):
            with h5py.File(cat, "r") as f:
                if "galaxy_data/central" in f:
                    cen = f["galaxy_data/central"][:].astype(bool)
        if cen is None or len(cen) != len(main):
            cen = np.full(len(main), False); sat = np.full(len(main), False)
        else:
            sat = ~cen
        with h5py.File(links_path(a.box, s), "r") as f:
            z = float(f.attrs.get("redshift", np.nan)) if "redshift" in f.attrs else np.nan
        rows.append(dict(snap=s, z=z, n=int(big.sum()), n_nonrec=int((nr & big).sum()),
                         n_host=int((host & big).sum()), n_sat=int((big & sat).sum()),
                         n_nonrec_sat=int((nr & big & sat).sum()), n_cen=int((big & cen).sum()),
                         n_nonrec_cen=int((nr & big & cen).sum())))
    S = pd.DataFrame(rows)
    S.to_csv(out / f"nonreciprocal_{a.box}_snaps.csv", index=False)
    tot = S[["n", "n_nonrec", "n_host", "n_sat", "n_nonrec_sat", "n_cen", "n_nonrec_cen"]].sum()
    pct = lambda x, n: f"{100 * x / n:.2f} %" if n else "-"
    print(f"  all steps: {int(tot.n_nonrec)} of {int(tot.n)} main links non-reciprocal ({pct(tot.n_nonrec, tot.n)}); "
          f"host pattern {int(tot.n_host)} ({pct(tot.n_host, tot.n)})")
    print(f"    satellites {pct(tot.n_nonrec_sat, tot.n_sat)} of {int(tot.n_sat)}, "
          f"centrals {pct(tot.n_nonrec_cen, tot.n_cen)} of {int(tot.n_cen)}")
    S["zbin"] = pd.cut(S["z"], [-0.01, 0.5, 1, 2, 3, 5, 20])
    g = S.groupby("zbin", observed=True)[["n", "n_nonrec", "n_host", "n_sat", "n_nonrec_sat"]].sum()
    print("    by redshift:   z bin        links  non-rec   host   sat non-rec")
    for zb, r in g.iterrows():
        print(f"                   {str(zb):12s} {int(r.n):6d}  {pct(r.n_nonrec, r.n):>7s}  "
              f"{pct(r.n_host, r.n):>6s}  {pct(r.n_nonrec_sat, r.n_sat):>7s}")

    # the anchor-histories chains, walked again on the links alone
    hist = Path(a.hist) if a.hist else products.path("anchor_histories", box=a.box)
    if not hist.exists():
        print(f"  no anchor histories at {hist}: chains skipped"); return
    crow = []
    with h5py.File(hist, "r") as f:
        for k in f:
            if not k.startswith("snap"):
                continue
            A = int(k[4:])
            end = int(f[k].attrs["end_snap"]) if "end_snap" in f[k].attrs else int(f[k]["snaps"][-1])
            idx = f[k]["gal_ids"][:].astype(np.int64)
            gid = idx.copy()
            n_nr = np.zeros(len(idx), int); first = np.full(len(idx), -1)
            for s in range(A, end, -1):            # step s -> s-1
                if s not in NR:
                    break
                ok = idx >= 0
                hit = np.zeros(len(idx), bool)
                hit[ok] = NR[s][idx[ok]]
                n_nr += hit
                first = np.where(hit & (first < 0), s, first)
                nxt = np.full(len(idx), -1)
                nxt[ok] = MAIN[s][idx[ok]]
                idx = nxt
            crow += [dict(anchor=A, gal_id=int(g_), n_nonrec=int(n), first_nonrec_snap=int(fs))
                     for g_, n, fs in zip(gid, n_nr, first)]
    C = pd.DataFrame(crow)
    print(f"  anchor-histories chains: {int((C.n_nonrec > 0).sum())} of {len(C)} cross a non-reciprocal step "
          f"({pct((C.n_nonrec > 0).sum(), len(C))})")
    cont = out / f"continuity_{a.box}_starid_chains.csv"
    if not cont.exists():
        cont = hist.parent / f"continuity_{a.box}_starid_chains.csv"
    if cont.exists():
        K = pd.read_csv(cont)[["anchor", "gal_id", "n_jump", "central"]]
        C = C.merge(K, on=["anchor", "gal_id"], how="left")
        nr, jp = C.n_nonrec > 0, C.n_jump > 0
        print(f"  vs the continuity check ({cont.name}): jumped & non-rec {int((nr & jp).sum())}, "
              f"jumped only {int((~nr & jp).sum())}, non-rec only {int((nr & ~jp).sum())}, neither {int((~nr & ~jp).sum())}")
    C.to_csv(out / f"nonreciprocal_{a.box}_chains.csv", index=False)
    print(f"  -> nonreciprocal_{a.box}_snaps.csv, nonreciprocal_{a.box}_chains.csv in {out}")


if __name__ == "__main__":
    main()
