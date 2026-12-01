#!/usr/bin/env python
"""The tracks of every galaxy that starts in one volume, followed back in time (QC of the merger-tree links).

Galaxies that sit together at the starting snapshot share the large-scale flow, so their main branches run
back as a bundle; a mislinked branch leaves it. Every galaxy above ``--mmin`` inside a sphere of radius
``--radius`` (comoving Mpc) at ``--snap`` - centred on galaxy ``--around`` or on ``--center x,y,z`` - is
followed back on each kind of links asked for (one row per kind, the same galaxies, the same axes):
left the projected comoving tracks (unwrapped across the periodic box), right one coordinate against cosmic
time. Tracks that pass the continuity check (:mod:`histories.continuity`) are blue, the ones that fail it
orange with x at the flagged steps. On star-ID links each galaxy's major mergers (and with ``--mergers minor`` its minor ones, dotted) are circled and the galaxy that merged in
is drawn dashed back from the snapshot before the merger (fragments - clumps of the galaxy itself that caesar
split off for a few snapshots - are not mergers); a jump AT a merger can be legitimate (going back, the main
progenitor switches to the other galaxy of a near-equal pair).

    python projects/pipeline/jobs/plot_volume_tracks.py cis25 --snap 134 --around 0 --radius 1.5
    python projects/pipeline/jobs/plot_volume_tracks.py cis25 --snap 116 --around 51 --links starid,progen
    python projects/pipeline/jobs/plot_volume_tracks.py cis100 --snap 100 --center 50.2,61.0,12.3 --radius 2 --mmin 3e9
"""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.cosmology import Planck15

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # the repository root: the simbanator beside this job wins over an installed one
from simbanator.histories.continuity import continuity_table, trace_posvel
from simbanator.histories.links import starid_floor
from simbanator.histories.properties import ANCHOR_END_SNAP
from simbanator.io.paths import output_dir
from simbanator.io.registry import tree_links_for
from simbanator.io.simba import Simulation
from simbanator.plotting.figures import paper_style, save_figure

RUN_NAME = {"cis25": "m25n512", "cis50": "m50n512", "cis100": "m100n1024", "cis50nox": "m50n512 (no X-ray)"}
INK, C_OK, C_BAD, C_MRG = "#0b0b0b", "#257de0", "#f47230", "#00b894"   # ink; categorical slots 1, 2, 3
AXES = {"x": 0, "y": 1, "z": 2}


def select_volume(cat, centre, radius, mmin, max_gal):
    """Catalogue indices of the galaxies above ``mmin`` within ``radius`` [ckpc] of ``centre`` (most massive
    first, at most ``max_gal``), with the box size."""
    with h5py.File(cat, "r") as f:
        box = float(f["simulation_attributes"].attrs["boxsize"])
        pos = f["galaxy_data/pos"][:].astype(float)
        ms = f["galaxy_data/dicts/masses.stellar"][:].astype(float)
    d = pos - centre
    d -= box * np.round(d / box)
    r = np.linalg.norm(d, axis=1)
    sel = np.where((r <= radius) & (ms >= mmin))[0]
    return sel[np.argsort(-ms[sel])][:max_gal], box


def unwrap_about(X, ref, box):
    """Positions ``X`` (n_snap, n_gal, 3) moved to the periodic image nearest ``ref`` (3,)."""
    d = X - ref
    return ref + d - box * np.round(d / box)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("box")
    ap.add_argument("--snap", type=int, required=True, help="starting snapshot (the volume is chosen there)")
    ap.add_argument("--around", type=int, default=None, help="centre on this galaxy (catalogue index at --snap)")
    ap.add_argument("--center", default=None, help="or centre on x,y,z [comoving Mpc]")
    ap.add_argument("--radius", type=float, default=1.0, help="sphere radius [comoving Mpc]")
    ap.add_argument("--mmin", type=float, default=1e9, help="stellar-mass floor [Msun]")
    ap.add_argument("--max-gal", type=int, default=60, help="at most this many galaxies (most massive first)")
    ap.add_argument("--links", default=None, help="comma-separated starid,starid_skip,progen (default: the box's links + progen)")
    ap.add_argument("--end", type=int, default=None, help="earliest snapshot (default: the ladder's end / the links floor)")
    ap.add_argument("--mergers", default="major", choices=("major", "minor"),
                    help="mergers drawn (star-ID links): major only, or major + minor")
    ap.add_argument("--mu-major", type=float, default=0.25, help="major merger: mass ratio at least this")
    ap.add_argument("--mu-minor", type=float, default=0.1, help="minor merger: mass ratio at least this (below: accretion)")
    ap.add_argument("--proj", default="xy", help="projected axes of the left panels, e.g. xy / xz / yz")
    ap.add_argument("--out", default=None, help="output folder (default: output/<box>/plots/galaxy_tracks)")
    a = ap.parse_args(argv)

    sb = Simulation(a.box)
    A = int(a.snap)
    kinds = a.links.split(",") if a.links else ([tree_links_for(a.box), "progen"] if tree_links_for(a.box) != "progen"
                                                else ["progen"])
    end = a.end if a.end is not None else ANCHOR_END_SNAP.get(A, max(A - 60, 0))
    if "starid" in kinds or "starid_skip" in kinds:    # the same snapshot range for every kind of links
        end = max(end, starid_floor(a.box, A))
    cat = sb.get_caesar_file(A)
    if a.around is not None:
        with h5py.File(cat, "r") as f:
            centre = f["galaxy_data/pos"][a.around].astype(float)
        tag = f"g{a.around}"
    elif a.center:
        centre = np.array([float(v) for v in a.center.split(",")]) * 1e3
        tag = "c" + "_".join(f"{v:.1f}" for v in centre / 1e3)
    else:
        ap.error("give --around or --center")
    gals, box = select_volume(cat, centre, a.radius * 1e3, a.mmin, a.max_gal)
    if not len(gals):
        ap.error("no galaxy in that volume above --mmin")

    runs = []
    for links in kinds:
        state, _ = trace_posvel(sb, {A: gals}, {A: end}, links=links, verbose=False)
        st = state[A]
        chains, jumps = continuity_table({A: st}, box)
        jumps = jumps[jumps.mislink]                   # off-track steps (same mass: pericentres) are not errors
        mergers = []                                   # (galaxy column, snapshot, satellite, kind) per merger (star-ID only)
        if links in ("starid", "starid_skip"):
            from simbanator.histories.mergers import _LinkCache, branch_mergers
            cache = _LinkCache(a.box)
            snaps = np.asarray(st["snaps"])
            for j in range(len(st["ids"])):
                M = branch_mergers(a.box, snaps[:-1], st["data"]["idx"][:-1, j], mu_minor=a.mu_minor,
                                   mu_major=a.mu_major, cache=cache)
                kinds_shown = ("major", "minor") if a.mergers == "minor" else ("major",)
                M = M[M["kind"].isin(kinds_shown)]   # fragments (clumps of the galaxy itself) are never mergers
                mergers += [(j, int(s), int(k), kd) for s, k, kd in zip(M["snap"], M["sat_prev"], M["kind"])]
            # the merged galaxies themselves, each followed back from the snapshot before its merger
            sat_anchor = {}
            for _, s_m, k, _ in mergers:
                if s_m - 1 >= end:
                    sat_anchor.setdefault(s_m - 1, []).append(k)
            sat_state = (trace_posvel(sb, sat_anchor, {s: end for s in sat_anchor}, links=links, verbose=False)[0]
                         if sat_anchor else {})
            mergers = [(j, s_m, k, kd, sat_state.get(s_m - 1)) for j, s_m, k, kd in mergers]
        runs.append((links, st, chains, jumps, mergers))
        print(f"  {links:6s}: {len(gals)} galaxies, {int((chains.n_jump > 0).sum())} with a jump "
              f"({len(jumps)} flagged steps), {int(chains.broken.sum())} broken"
              + (f", {sum(m[3] == 'major' for m in mergers)} major / {sum(m[3] == 'minor' for m in mergers)} minor "
                 f"mergers drawn" if links in ("starid", "starid_skip") else ""))

    p0, p1 = AXES[a.proj[0]], AXES[a.proj[1]]
    with paper_style():
        fig, axs = plt.subplots(len(runs), 2, figsize=(16, 7.0 * len(runs)), squeeze=False,
                                gridspec_kw=dict(wspace=0.25, hspace=0.22))
        for row, (links, st, chains, jumps, mergers) in enumerate(runs):
            ax, bx = axs[row]
            d = st["data"]
            X = unwrap_about(np.stack([d["x"], d["y"], d["z"]], -1), centre, box) * 1e-3    # cMpc
            t = Planck15.age(np.asarray(st["z"], float)).value
            bad = {int(g) for g in chains.loc[chains.n_jump > 0, "gal_id"]}
            order = sorted(range(len(st["ids"])), key=lambda j: int(st["ids"][j]) in bad)   # jumped on top
            for j in order:
                is_bad = int(st["ids"][j]) in bad
                c, lw, zo = (C_BAD, 2.2, 4) if is_bad else (C_OK, 1.2, 2)
                ok = np.isfinite(X[:, j]).all(1)
                ax.plot(X[ok, j, p0], X[ok, j, p1], "-", color=c, lw=lw, alpha=0.9, zorder=zo)
                bx.plot(t[ok], X[ok, j, p0], "-", color=c, lw=lw, alpha=0.9, zorder=zo)
            # the starting volume: the galaxies where they were selected, and the sphere
            ax.plot(X[0, :, p0], X[0, :, p1], "o", color=INK, ms=5, zorder=6)
            ax.add_patch(plt.Circle((centre[p0] * 1e-3, centre[p1] * 1e-3), a.radius, fill=False, ec=INK,
                                    lw=1.2, ls="--", zorder=5))
            for _, r in jumps.iterrows():
                j = int(np.where(st["ids"] == r.gal_id)[0][0])
                i = int(np.where(np.asarray(st["snaps"]) == r.snap)[0][0])
                for k in (i, i + 1):                  # both ends of the flagged step
                    if np.isfinite(X[k, j]).all():
                        ax.plot(X[k, j, p0], X[k, j, p1], "x", color=INK, ms=11, mew=2.2, zorder=7)
                        bx.plot(t[k], X[k, j, p0], "x", color=INK, ms=11, mew=2.2, zorder=7)

            for j, s_m, k_sat, kd, sst in mergers:    # the merger: circled on the galaxy's track, the satellite dashed
                ls_, ms_, lw_ = ("--", 12, 1.6) if kd == "major" else (":", 8, 1.4)
                r = np.where(np.asarray(st["snaps"]) == s_m)[0]
                if not len(r) or not np.isfinite(X[r[0], j]).all():
                    continue
                ax.plot(X[r[0], j, p0], X[r[0], j, p1], "o", ms=ms_, mfc="none", mec=INK, mew=1.8, zorder=7)
                bx.plot(t[r[0]], X[r[0], j, p0], "o", ms=ms_, mfc="none", mec=INK, mew=1.8, zorder=7)
                if sst is None:
                    continue
                q = int(np.where(sst["ids"] == k_sat)[0][0])
                ds = sst["data"]
                Y = unwrap_about(np.stack([ds["x"][:, q], ds["y"][:, q], ds["z"][:, q]], -1), X[r[0], j] * 1e3, box) * 1e-3
                Y = np.vstack([X[r[0], j][None], Y])  # joined to the galaxy at the merger snapshot
                ts = np.r_[t[r[0]], Planck15.age(np.asarray(sst["z"], float)).value]
                ok = np.isfinite(Y).all(1)
                ax.plot(Y[ok, p0], Y[ok, p1], ls_, color=C_MRG, lw=lw_, zorder=3)
                bx.plot(ts[ok], Y[ok, p0], ls_, color=C_MRG, lw=lw_, zorder=3)

            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xlabel(f"{a.proj[0]} [cMpc]"); ax.set_ylabel(f"{a.proj[1]} [cMpc]")
            bx.set_xlabel("cosmic time [Gyr]"); bx.set_ylabel(f"{a.proj[0]} [cMpc]")
            zt = [z for z in (0, 0.5, 1, 2, 3, 4, 6) if min(st["z"]) - 0.05 <= z <= max(st["z"])]
            tz = bx.secondary_xaxis("top", functions=(lambda v: v, lambda v: v))
            tz.set_xticks(Planck15.age(zt).value); tz.set_xticklabels([f"{z:g}" for z in zt])
            if row == 0:
                tz.set_xlabel("z")
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            bx.spines["right"].set_visible(False)
            bx.grid(alpha=0.25, lw=0.6)
            h = [plt.Line2D([], [], color=C_OK, lw=1.6, label="continuous"),
                 plt.Line2D([], [], color=C_BAD, lw=2.2, label="link jump"),
                 plt.Line2D([], [], color=INK, marker="o", ls="none", ms=5, label=f"z = {st['z'][0]:.2f}")]
            if any(m[3] == "major" for m in mergers):
                h.append(plt.Line2D([], [], color=C_MRG, lw=1.6, ls="--", marker="o", mfc="none", mec=INK, ms=12,
                                    mew=1.8, label=f"major merger (mu >= {a.mu_major:g})"))
            if any(m[3] == "minor" for m in mergers):
                h.append(plt.Line2D([], [], color=C_MRG, lw=1.4, ls=":", marker="o", mfc="none", mec=INK, ms=8,
                                    mew=1.8, label=f"minor merger ({a.mu_minor:g} <= mu < {a.mu_major:g})"))
            ax.legend(handles=h, loc="best", fontsize=14, frameon=False,
                      title=f"{RUN_NAME.get(a.box, a.box)}, " + {"starid": "star-ID", "starid_skip": "star-ID + skip",
                                                                   "progen": "caesar progen"}[links] + " links",
                      title_fontsize=15)

        out = Path(a.out) if a.out else output_dir(a.box, "plots", "galaxy_tracks", create=True)
        save_figure(fig, f"volume_tracks_{a.box}_{A:03d}_{tag}_r{a.radius:g}_{'-'.join(kinds)}", outdir=str(out))
    print(f"  {RUN_NAME.get(a.box, a.box)} snapshot {A}: {len(gals)} galaxies with M* >= {a.mmin:.1e} within "
          f"{a.radius:g} cMpc of {np.round(centre / 1e3, 2).tolist()} cMpc; snapshots {end}-{A}")


if __name__ == "__main__":
    main()
