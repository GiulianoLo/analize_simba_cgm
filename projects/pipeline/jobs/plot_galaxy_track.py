#!/usr/bin/env python
"""The spatial track of one galaxy and its satellites across redshift (QC of the merger-tree links).

Left: the projected comoving tracks (unwrapped across the periodic box) of the galaxy's main branch, of the
satellites of its halo at the anchor (more massive than ``--sat-mmin``) and of the galaxies that merged into
it along the branch (star-ID links only: :func:`histories.mergers.branch_mergers`, peak mass above
``--sat-mmin``), every one followed back on the same links. Right: each satellite's physical distance from
the galaxy against cosmic time (infall, pericentres, the merger). A step that fails the continuity check
(:mod:`histories.continuity`) is marked x: a mislinked branch shows as a jump on both panels.

Runs on the cluster or locally (h5py / numpy / pandas / astropy / matplotlib)::

    python projects/pipeline/jobs/plot_galaxy_track.py cis25 --snap 134 --gal 0
    python projects/pipeline/jobs/plot_galaxy_track.py cis25 --snap 116 --gal 51 --links progen      # the same galaxy, caesar links
    python projects/pipeline/jobs/plot_galaxy_track.py cis100 --snap 134 --gal 12 --proj xz --max-sat 8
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
INK, C_SAT, C_MRG = "#0b0b0b", "#257de0", "#f47230"     # text ink; categorical slots 1 and 2
AXES = {"x": 0, "y": 1, "z": 2}


def anchor_members(cat, gal, sat_mmin, max_sat):
    """The satellites of ``gal``'s halo at the anchor (most massive first), ``gal``'s mass and central flag."""
    with h5py.File(cat, "r") as f:
        g = f["galaxy_data"]
        halo, cen = g["parent_halo_index"][:], g["central"][:].astype(bool)
        ms = g["dicts/masses.stellar"][:].astype(float)
    sel = np.where((halo == halo[gal]) & ~cen & (ms >= sat_mmin) & (np.arange(len(ms)) != gal))[0]
    sel = sel[np.argsort(-ms[sel])][:max_sat]
    return sel, ms[gal], bool(cen[gal])


def unwrap(xyz, box):
    """A track (rows newest first, NaN where missing) made continuous across the periodic boundary."""
    out = xyz.copy()
    last = None
    for i in range(len(out)):
        if not np.isfinite(out[i]).all():
            continue
        if last is not None:
            out[i] = last + (out[i] - last) - box * np.round((out[i] - last) / box)
        last = out[i]
    return out


def column(st, j):
    """Track ``j`` of a traced state: (snaps, z, xyz (n, 3) comoving kpc, idx)."""
    d = st["data"]
    return (np.asarray(st["snaps"]), np.asarray(st["z"], float),
            np.stack([d["x"][:, j], d["y"][:, j], d["z"][:, j]], -1), d["idx"][:, j])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("box")
    ap.add_argument("--snap", type=int, required=True, help="anchor snapshot")
    ap.add_argument("--gal", type=int, required=True, help="catalogue index of the galaxy at the anchor")
    ap.add_argument("--links", default=None, choices=("starid", "starid_skip", "progen"), help="default: tree_links_for(box)")
    ap.add_argument("--end", type=int, default=None, help="earliest snapshot (default: the ladder's end / the links floor)")
    ap.add_argument("--sat-mmin", type=float, default=1e9, help="satellite stellar-mass floor [Msun]")
    ap.add_argument("--max-sat", type=int, default=10, help="at most this many satellites of each kind")
    ap.add_argument("--no-mergers", action="store_true", help="do not add the galaxies that merged in")
    ap.add_argument("--proj", default="xy", help="projected axes, e.g. xy / xz / yz")
    ap.add_argument("--out", default=None, help="output folder (default: output/<box>/plots/galaxy_tracks)")
    a = ap.parse_args(argv)

    sb = Simulation(a.box)
    links = a.links or tree_links_for(a.box)
    A = int(a.snap)
    end = a.end if a.end is not None else ANCHOR_END_SNAP.get(A, max(A - 60, 0))
    if links in ("starid", "starid_skip"):
        end = max(end, starid_floor(a.box, A))
    sats, m_gal, is_cen = anchor_members(sb.get_caesar_file(A), a.gal, a.sat_mmin, a.max_sat)
    if not is_cen:
        print(f"  note: galaxy {a.gal} is a satellite at snapshot {A}; its 'satellites' are the other members of its halo")

    # pass 1: the galaxy and its satellites at the anchor
    state, box = trace_posvel(sb, {A: np.r_[a.gal, sats]}, {A: end}, links=links, verbose=False)
    st = state[A]
    jg = int(np.where(st["ids"] == a.gal)[0][0])
    snaps, zs, Xg, idx_g = column(st, jg)

    # pass 2: what merged into the main branch (star-ID links only), each followed back from just before the merger
    merged = []
    if links in ("starid", "starid_skip") and not a.no_mergers:
        from simbanator.histories.mergers import branch_mergers
        M = branch_mergers(a.box, snaps[:-1], idx_g[:-1], mu_minor=0.0, mu_major=0.25)   # the last step has no links below
        M = M[(M["kind"] != "fragment") & (M["m_sat"] >= a.sat_mmin) & (M["snap"] - 1 >= end)]
        M = M.sort_values("m_sat", ascending=False)       # fragments = clumps of the galaxy itself, not mergers
        M = M.head(a.max_sat)
        if len(M):
            anchors = {}
            for s, i in zip(M["snap"].astype(int) - 1, M["sat_prev"].astype(int)):
                anchors.setdefault(int(s), []).append(i)
            mstate, _ = trace_posvel(sb, anchors, {s: end for s in anchors}, links=links, verbose=False)
            for s, i, msat, mu in zip(M["snap"].astype(int) - 1, M["sat_prev"].astype(int), M["m_sat"], M["mu"]):
                ms = mstate[s]
                merged.append((ms, int(np.where(ms["ids"] == i)[0][0]), msat, mu))

    # continuity flags of every track
    flags = {}
    def _jumps(stt, key):
        _, J = continuity_table({0: stt}, box)
        flags[key] = J[J.mislink]                      # off-track steps (same mass: pericentres) are not errors

    _jumps(st, "anchor")
    for k, (ms, j, _, _) in enumerate(merged):
        _jumps(ms, f"m{k}")

    # the figure
    p0, p1 = AXES[a.proj[0]], AXES[a.proj[1]]
    Ug = unwrap(Xg, box)
    cen_of = {int(s): (u, z) for s, u, z in zip(snaps, Ug, zs)}     # the galaxy's (unwrapped) position per snapshot
    t_of = lambda z: Planck15.age(np.asarray(z, float)).value

    def rel_track(stt, j):
        """(snaps, z, positions unwrapped next to the galaxy, physical distance from it) of track j."""
        s_, z_, X_, _ = column(stt, j)
        U = np.full_like(X_, np.nan)
        dist = np.full(len(s_), np.nan)
        for r, s in enumerate(s_):
            if not np.isfinite(X_[r]).all() or int(s) not in cen_of:
                continue
            c, z = cen_of[int(s)]
            dx = X_[r] - c
            dx -= box * np.round(dx / box)
            U[r] = c + dx
            dist[r] = np.linalg.norm(dx) / (1 + z)
        return s_, z_, U, dist

    with paper_style():
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 7.2), gridspec_kw=dict(wspace=0.28))
        kpc2mpc = 1e-3

        def draw(U, dist, z_, color, lw, ms_, label, end_marker=None):
            ok = np.isfinite(U).all(1)
            ax.plot(U[ok, p0] * kpc2mpc, U[ok, p1] * kpc2mpc, "-", color=color, lw=lw, zorder=2, label=label)
            ax.plot(U[ok, p0] * kpc2mpc, U[ok, p1] * kpc2mpc, "o", color=color, ms=ms_, mec="white", mew=0.6, zorder=3)
            if dist is not None:
                okd = np.isfinite(dist)
                bx.plot(t_of(z_[okd]), dist[okd], "-", color=color, lw=lw, label=label)
            if end_marker is not None and ok.any():
                r = np.where(ok)[0][0]                  # newest point: where the satellite merged
                ax.plot(U[r, p0] * kpc2mpc, U[r, p1] * kpc2mpc, "o", ms=11, mfc="none", mec=color, mew=2, zorder=4)
                if dist is not None and np.isfinite(dist[r]):
                    bx.plot(t_of(z_[r]), dist[r], "o", ms=11, mfc="none", mec=color, mew=2)

        first = True
        for j in range(len(st["ids"])):
            if j == jg:
                continue
            _, z_, U, dist = rel_track(st, j)
            draw(U, dist, z_, C_SAT, 1.6, 4, f"satellite at z = {zs[0]:.2f}" if first else None)
            first = False
        first = True
        for ms, j, _, _ in merged:
            _, z_, U, dist = rel_track(ms, j)
            draw(U, dist, z_, C_MRG, 1.6, 4, "merged into the galaxy" if first else None, end_marker=True)
            first = False
        okg = np.isfinite(Ug).all(1)
        ax.plot(Ug[okg, p0] * kpc2mpc, Ug[okg, p1] * kpc2mpc, "-", color=INK, lw=2.6, zorder=5, label="galaxy")
        ax.plot(Ug[okg, p0] * kpc2mpc, Ug[okg, p1] * kpc2mpc, "o", color=INK, ms=5, mec="white", mew=0.6, zorder=6)

        # a few redshifts along the galaxy's own track; a label whose box would overlap an earlier one is dropped
        ax.set_aspect("equal", adjustable="datalim")
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        boxes = []
        for zt in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
            if not (zs[okg].min() - 0.05 <= zt <= zs[okg].max()):
                continue
            r = np.where(okg)[0][np.argmin(np.abs(zs[okg] - zt))]
            t = ax.annotate(f"z = {zs[r]:.1f}", (Ug[r, p0] * kpc2mpc, Ug[r, p1] * kpc2mpc), xytext=(8, 8),
                            textcoords="offset points", fontsize=15, color=INK, zorder=7)
            bb = t.get_window_extent(rend).expanded(1.05, 1.1)
            if any(bb.overlaps(b) for b in boxes):
                t.remove()
            else:
                boxes.append(bb)

        # continuity jumps: the later snapshot of the flagged step, on whichever track it belongs to
        def mark(J, stt, is_main_state):
            for _, r in J.iterrows():
                j = int(np.where(stt["ids"] == r.gal_id)[0][0])
                s_, z_, U, dist = rel_track(stt, j) if not (is_main_state and j == jg) else (snaps, zs, Ug, None)
                row = np.where(np.asarray(s_) == r.snap)[0]
                if not len(row) or not np.isfinite(U[row[0]]).all():
                    continue
                ax.plot(U[row[0], p0] * kpc2mpc, U[row[0], p1] * kpc2mpc, "x", color=INK, ms=13, mew=2.5, zorder=8)
                if dist is not None and np.isfinite(dist[row[0]]):
                    bx.plot(t_of(z_[row[0]]), dist[row[0]], "x", color=INK, ms=13, mew=2.5)

        mark(flags["anchor"], st, True)
        for k, (ms, _, _, _) in enumerate(merged):
            mark(flags[f"m{k}"], ms, False)
        n_jump = sum(len(J) for J in flags.values())
        if n_jump:
            ax.plot([], [], "x", color=INK, ms=13, mew=2.5, label="link jump")

        ax.set_xlabel(f"{a.proj[0]} [cMpc]"); ax.set_ylabel(f"{a.proj[1]} [cMpc]")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(loc="best", fontsize=14, frameon=False, title=RUN_NAME.get(a.box, a.box), title_fontsize=15)
        bx.set_yscale("log")
        bx.set_xlabel("cosmic time [Gyr]"); bx.set_ylabel("distance from the galaxy [kpc]")
        tz = bx.secondary_xaxis("top", functions=(lambda t: t, lambda t: t))
        zt = [z for z in (0, 0.5, 1, 2, 3, 4, 6) if zs.min() - 0.05 <= z <= zs.max()]
        tz.set_xticks(t_of(zt)); tz.set_xticklabels([f"{z:g}" for z in zt]); tz.set_xlabel("z")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        bx.spines["right"].set_visible(False)
        bx.grid(alpha=0.25, lw=0.6)

        out = Path(a.out) if a.out else output_dir(a.box, "plots", "galaxy_tracks", create=True)
        stem = f"galaxy_track_{a.box}_{A:03d}_{a.gal}_{links}"
        save_figure(fig, stem, outdir=str(out))
    print(f"  {RUN_NAME.get(a.box, a.box)} galaxy {a.gal} at snapshot {A} (z = {zs[0]:.2f}, log M* = {np.log10(m_gal):.2f}, "
          f"{'central' if is_cen else 'satellite'})")
    print(f"  {len(sats)} satellites at the anchor, {len(merged)} merged galaxies, {n_jump} flagged steps "
          f"(snapshots {end}-{A}, {links} links)")


if __name__ == "__main__":
    main()
