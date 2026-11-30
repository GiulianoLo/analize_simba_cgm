"""View V4: a gallery - the galaxies the caller picks, rendered at each column (numbers: :mod:`simbanator.histories.gallery`).

starburst_vs_aging Part 8, out of the notebook. :func:`view_gallery` takes the ROWS (any galaxies, any grouping, in
drawing order) and their epochs (:func:`histories.gallery_epochs`), renders every panel once from the reduced
particle cutouts (``ReducedRender``), and draws one grid per figure: the stars + gas + dust composite, then one
physical map per ``maps`` field on a shared colour scale (the gas velocity field as streamlines on ``stream_on``).
Every panel carries its z and dust ratio, the galaxy's own half-mass radius as a circle, and the ISM/CGM boundary
(the member gas contour). Optional: every panel as its own file (``singles``) with one table describing them.
Every Part 8 knob is a keyword (:data:`GALLERY_DEFAULTS`, the P8_* values of 2026-10-12).
"""
import os

import numpy as np

from .division import RUN_NAME

__all__ = ["GALLERY_DEFAULTS", "MAPDEF", "STAGE_TITLE", "ROW_NUMBERS", "render_cell", "grid_white_points",
           "view_gallery"]

GALLERY_DEFAULTS = dict(
    size_kpc=35.0, fs=3.3, panel_in=4.4, label_ls=1.25, side="right", margin=0.21, wspace=0.015, xsize=400,
    members=False, spos="faceon", frame="H2_L", frame_rmax=4.0, frame_members=True, frame_stage=None,
    chan=("star", "gas", "dust"), dyn=(1.5, 2.4, 2.4), pmax=99.9, stretch="dyn",
    rgb_scale={"star": "panel", "gas": "grid", "dust": "grid"}, tau=0.0,
    maps=("gas", "dust", "H2", "temp"), cmap={}, pct=(2.0, 99.5), mapdyn=4.0,
    stream=True, stream_on=("H2",), ngrid=8, stream_density=0.55, stream_source="slab", stream_depth=2.0,
    stream_bulk="members", stream_weight="m_gas", stream_lw=0.7, stream_arrow=0.8,
    cbar_len=0.46, cbar_h=0.26, cbar_gap=0.30, cbar_pad=9,
    r50mark="baryon", r50mark_pos="corner", r50mark_members=True, r50mark_2d=True, r50mark_col="#ffd54f",
    r50mark_fill=0.30, r50mark_lw=1.6,
    ismedge="members", ismedge_enc=0.95, ismedge_sm=2.0, ismedge_on=None, ismedge_col="#00e5ff", ismedge_lw=1.1,
    ismedge_ls=(0, (5, 3)),
    dgr="dh2", he=1.36, soft=("z0",), singles=True, singles_fmt=("png",), singles_raw=True, singles_decor=True,
    singles_title=False, dpi=200)
"""Part 8's knobs (P8_SIZE, P8_FS, ..., P8_SINGLES_TITLE), by their lower-case names without the prefix."""

MAPDEF = {
    "dust": ("sigma", r"\Sigma_{\rm dust}", r"M_\odot\,{\rm kpc^{-2}}", True, "magma", False),
    "H2": ("sigma", r"\Sigma_{\rm H_2}", r"M_\odot\,{\rm kpc^{-2}}", True, "viridis", False),
    "HI": ("sigma", r"\Sigma_{\rm HI}", r"M_\odot\,{\rm kpc^{-2}}", True, "cividis", False),
    "gas": ("sigma", r"\Sigma_{\rm gas}", r"M_\odot\,{\rm kpc^{-2}}", True, "bone", False),
    "star": ("sigma", r"\Sigma_\star", r"M_\odot\,{\rm kpc^{-2}}", True, "afmhot", False),
    "sfr": ("sigma", r"\Sigma_{\rm SFR}", r"M_\odot\,{\rm yr^{-1}\,kpc^{-2}}", True, "inferno", False),
    "temp": ("weighted", r"\langle T \rangle_M", r"{\rm K}", True, "inferno", False),
    "zgas": ("weighted", r"\langle Z_{\rm gas} \rangle_M", "", True, "cubehelix", False),
    "vlos": ("weighted", r"\langle v_{\rm los} \rangle_M", r"{\rm km\,s^{-1}}", False, "RdBu_r", True),
}
"""Part 8's P8_MAPDEF: field -> (kind, label, unit, log?, cmap, symmetric?)."""

STAGE_TITLE = {"jet_on": "Jet start", "sft": "Quenching", "qt": "Quenched", "anchor": "Observed", "agn_ign": "ignition",
               "sfr_peak": "SF peak", "sf_peak": "SF peak", "z0": "Today ($z = 0$)", "x_ray": "X-ray"}

ROW_NUMBERS = (("lms", r"$\log M_\star = $", "log M* =", ""), ("age", r"age $= $", "age =", " Gyr"),
               ("zform", r"$z_{\rm form} = $", "z_form =", ""),
               ("lfd", r"$\log M_{\rm dust}/M_\star = $", "log Mdust/M* =", ""),
               ("kappa_gas", r"$\kappa_{\rm rot}$(gas) $= $", "kappa_rot(gas) =", ""),
               ("kappa_star", r"$\kappa_{\rm rot}^\star = $", "kappa_rot* =", ""))
"""The row-label numbers: (column of ``rows``, figure label, plain label, unit); Part 8's six."""

_R50COMP = {"baryon": (("star", "m_star"), ("gas", "m_gas")), "star": (("star", "m_star"),),
            "gas": (("gas", "m_gas"),), "H2": (("gas", "m_H2"),), "dust": (("gas", "m_dust"),)}
_R50LAB = {"baryon": r"$R_{50}^{\rm bar}$", "star": r"$R_{50}^\star$", "gas": r"$R_{50}^{\rm gas}$",
           "H2": r"$R_{50}^{\rm H_2}$", "dust": r"$R_{50}^{\rm dust}$"}


# ── one panel ─────────────────────────────────────────────────────────────────────────────────────

def _stream(rr, ext, o):
    """The velocity field behind the streamlines (gas of ``stream_source``, the ``stream_bulk`` velocity subtracted)
    -> ((X, Y, VX, VY, den), (n used, n in frame))."""
    g = rr.parts.get("gas", {})
    if "pos" not in g or "vel" not in g:
        return None, (0, 0)
    sp = o["spos"]
    xyz, vel = rr.project("gas", sp), rr.project("gas", sp, what="vel")
    w = np.asarray(g.get(o["stream_weight"], g.get("m_gas")), float)
    inframe = (np.abs(xyz[:, 0]) <= ext) & (np.abs(xyz[:, 1]) <= ext)
    memb = np.asarray(g["member"], bool) if "member" in g else np.ones(len(w), bool)
    src = o["stream_source"]
    keep = (memb if src == "members" else (np.abs(xyz[:, 2]) <= float(o["stream_depth"])) if src == "slab"
            else np.ones(len(w), bool))
    keep &= np.isfinite(w) & (w > 0) & np.all(np.isfinite(vel), axis=1)
    v0 = None
    if o["stream_bulk"] == "members":
        mm = memb & np.isfinite(w) & (w > 0)
        if mm.sum() >= 5:
            v0 = np.average(vel[mm], axis=0, weights=w[mm])
        elif "star" in rr.parts and "vel" in rr.parts["star"]:
            sv = rr.project("star", sp, what="vel")
            sw = np.asarray(rr.parts["star"]["m_star"], float)
            sm = (np.asarray(rr.parts["star"]["member"], bool) if "member" in rr.parts["star"]
                  else np.ones(len(sw), bool)) & (sw > 0)
            if sm.sum() >= 5:
                v0 = np.average(sv[sm], axis=0, weights=sw[sm])
    if v0 is None:
        v0 = np.average(vel[keep], axis=0, weights=w[keep]) if keep.sum() else np.zeros(3)
    saved = rr.parts["gas"]
    rr.parts["gas"] = {k: np.asarray(v)[keep] for k, v in saved.items()}
    try:
        X, Y, VX, VY, den = rr.velocity_field(ex=ext, spos=sp, weight=o["stream_weight"], ngrid=o["ngrid"],
                                              subtract_bulk=False)
    finally:
        rr.parts["gas"] = saved
    VX = np.where(den > 0, VX - v0[0], 0.0)
    VY = np.where(den > 0, VY - v0[1], 0.0)
    return (X, Y, VX, VY, den), (int(np.sum(keep & inframe)), int(np.sum(inframe)))


def _member_map(rr, ext, o):
    """The projected member gas (the ISM is a member list, so its edge is a shape)."""
    g = rr.parts.get("gas", {})
    if "pos" not in g or not len(g["pos"]):
        return None
    memb = np.asarray(g["member"], bool) if "member" in g else np.ones(len(g["pos"]), bool)
    if int(memb.sum()) < 8:
        return None
    saved = rr.parts["gas"]
    rr.parts["gas"] = {k: np.asarray(v)[memb] for k, v in saved.items()}
    try:
        return rr.sigma_map("gas", ex=ext, spos=o["spos"], xsize=o["xsize"])[0]
    finally:
        rr.parts["gas"] = saved


def _r50(rr, o):
    """The half-mass radius of ``r50mark`` in the drawn frame (projected with ``r50mark_2d``, members only with
    ``r50mark_members``)."""
    if not o["r50mark"]:
        return np.nan
    rs, ws = [], []
    for cp, ky in _R50COMP.get(o["r50mark"], ()):
        g = rr.parts.get(cp, {})
        if ky not in g or "pos" not in g:
            continue
        m = np.asarray(g[ky], float)
        keep = np.isfinite(m) & (m > 0)
        if o["r50mark_members"] and "member" in g:
            keep &= np.asarray(g["member"], bool)
        if not keep.any():
            continue
        xyz = rr.project(cp, o["spos"])[keep]
        rs.append(np.hypot(xyz[:, 0], xyz[:, 1]) if o["r50mark_2d"] else np.sqrt(np.sum(xyz ** 2, axis=1)))
        ws.append(m[keep])
    if not rs:
        return np.nan
    r, w = np.concatenate(rs), np.concatenate(ws)
    i = np.argsort(r)
    c = np.cumsum(w[i])
    if not c[-1] > 0:
        return np.nan
    return float(r[i][min(int(np.searchsorted(c, 0.5 * c[-1])), len(c) - 1)])


def _enc_level(m, enc):
    v = np.asarray(m, float).ravel()
    v = v[np.isfinite(v) & (v > 0)]
    if v.size < 16:
        return None
    v = np.sort(v)[::-1]
    c = np.cumsum(v)
    return float(v[min(int(np.searchsorted(c, float(enc) * c[-1])), v.size - 1)])


def render_cell(rr, ext, **opts):
    """Everything one panel draws, from one open ``ReducedRender`` -> dict (z, ext, rgb, chan, map_<f>, vel, ism, r50,
    tot = the frame's totals, memb = the catalogue galaxy's)."""
    o = dict(GALLERY_DEFAULTS, **opts)
    sp, xs = o["spos"], o["xsize"]
    cell = dict(z=rr.redshift, ext=[-ext, ext, -ext, ext],
                rgb=rr.rgb(ex=ext, spos=sp, channels=o["chan"], dyn=o["dyn"], pmax=o["pmax"], stretch=o["stretch"],
                           tau_max=o["tau"], xsize=xs)[0],
                tot=rr.totals(ex=ext, spos=sp), memb=rr.totals(ex=None, spos=sp, members=True))
    if o["stretch"] == "dyn":
        cell["chan"] = {}
        for cn in o["chan"]:
            try:
                cell["chan"][cn] = rr.sigma_map(cn, ex=ext, spos=sp, xsize=xs)[0]
            except Exception:
                pass
    for f in o["maps"]:
        cell[f"map_{f}"] = (rr.sigma_map(f, ex=ext, spos=sp, xsize=xs)[0] if MAPDEF[f][0] == "sigma"
                            else rr.weighted_map(f, ex=ext, spos=sp, xsize=xs)[0])
    if o["stream"]:
        cell["vel"], cell["vel_n"] = _stream(rr, ext, o)
    if o["ismedge"] == "members":
        cell["ism"] = _member_map(rr, ext, o)
    cell["r50"] = _r50(rr, o)
    return cell


def grid_white_points(cells, cmaps, **opts):
    """Re-paint the composites with ``rgb_scale``'s white point per channel ("grid" = the ``pmax`` percentile over
    every panel, "panel" = its own), ``dyn`` decades below it, Screen-blended -> {channel: grid top}."""
    import matplotlib.cm as cm
    o = dict(GALLERY_DEFAULTS, **opts)
    chan = tuple(o["chan"])
    sc = {c: o["rgb_scale"] for c in chan} if isinstance(o["rgb_scale"], str) else \
        {c: o["rgb_scale"].get(c, "panel") for c in chan}
    cs = [c for c in cells if c is not None and "chan" in c]
    if o["stretch"] != "dyn" or not cs or not any(v == "grid" for v in sc.values()):
        return {}
    dyn = [float(o["dyn"])] * len(chan) if np.isscalar(o["dyn"]) else \
        [float(d) for d in o["dyn"]] + [3.5] * max(0, len(chan) - len(o["dyn"]))
    top = {}
    for cn in chan:
        pos = np.concatenate([c["chan"][cn][np.isfinite(c["chan"][cn]) & (c["chan"][cn] > 0)].ravel()
                              for c in cs if cn in c["chan"]] or [np.array([])])
        top[cn] = float(np.percentile(pos, o["pmax"])) if pos.size else np.nan
    for c in cs:
        out = None
        for k, cn in enumerate(chan):
            if cn not in c["chan"]:
                continue
            m = c["chan"][cn]
            if sc[cn] == "grid":
                hi = top[cn]
            else:
                p = m[np.isfinite(m) & (m > 0)]
                hi = float(np.percentile(p, o["pmax"])) if p.size else np.nan
            if not (np.isfinite(hi) and hi > 0):
                continue
            lo = hi / 10.0 ** dyn[k]
            with np.errstate(divide="ignore", invalid="ignore"):
                im = np.clip(np.log10(np.clip(np.nan_to_num(m, nan=0.0), lo, hi) / lo) / dyn[k], 0.0, 1.0)
            rgba = cmaps.get(cn, cm.Greys_r)(im)
            out = rgba if out is None else np.concatenate([1.0 - (1.0 - out[..., :3]) * (1.0 - rgba[..., :3]),
                                                           np.ones_like(rgba[..., 3:])], axis=-1)
        if out is not None:
            c["rgb"] = out
    top["_scale"] = sc
    top["_dyn"] = tuple(dyn[:len(chan)])
    return top


# ── the view ──────────────────────────────────────────────────────────────────────────────────────

def _slug(s):
    import re
    return re.sub(r"[^A-Za-z0-9]+", "-", str(s)).strip("-").lower() or "row"


def view_gallery(rows, epochs, reduced_dir, prefix="m25n512", stages=None, numbers=ROW_NUMBERS, box="cis25",
                 outdir=None, stem="gallery", show=True, verbose=True, **opts):
    """View V4: the galaxies ``rows`` at the columns ``stages`` -> dict(cells, panels, singles, figs).

    ``rows``: a DataFrame in drawing order, one row per galaxy: ``snap`` / ``gal_id`` (its anchor = the key of
    ``epochs``), ``label`` (the row's name, coloured), ``color``, optional ``group`` (the file-name tag of the
    singles, default the label) and the ``numbers`` columns written beside the row (:data:`ROW_NUMBERS`; a
    missing column prints n/a). ``epochs``: :func:`histories.gallery_epochs` (``esnap``, ``gx`` per stage).
    ``stages``: the columns (default ``epochs.attrs["stages"]``). A stage in ``soft`` (default z0) may lack its
    cutout (an empty panel naming it); any other missing cutout drops the row. ``opts``: :data:`GALLERY_DEFAULTS`.
    ``outdir``: the grids (``<stem>_rgb_<box>``, ``<stem>_<map>_<box>``), ``<stem>_<box>.csv`` (one row per panel)
    and, with ``singles``, ``<stem>_singles_<box>/`` (every panel alone + ``<stem>_singles_<box>.csv``).
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    import matplotlib.patheffects as pe
    from .figures import save_figure
    from .rendering import ReducedRender
    from ..histories.gallery import cutout_path

    o = dict(GALLERY_DEFAULTS, **{k: v for k, v in opts.items() if k in GALLERY_DEFAULTS})
    bad = set(opts) - set(GALLERY_DEFAULTS)
    if bad:
        raise TypeError(f"view_gallery: unknown options {sorted(bad)}")
    stages = list(stages or epochs.attrs.get("stages") or sorted(set(epochs["stage"])))
    fs = lambda v: float(v) * float(o["fs"])
    EXT = 0.5 * float(o["size_kpc"])
    run = RUN_NAME.get(box, box)
    EP = {((int(a), int(g)), s): (int(sn), int(x)) for a, g, s, sn, x
          in zip(epochs["snap"], epochs["gal_id"], epochs["stage"], epochs["esnap"], epochs["gx"])}

    # ── the rows that can be drawn ──
    REP = []
    for _, r in rows.iterrows():
        key = (int(r["snap"]), int(r["gal_id"]))
        chain, why = {}, ""
        for s in stages:
            sg = EP.get((key, s))
            ok = sg is not None and sg[1] >= 0 and os.path.exists(cutout_path(reduced_dir, *sg, prefix))
            if not ok and s not in o["soft"]:
                why = f"{s}: " + ("no epoch" if sg is None else f"no cutout (snap {sg[0]}, gal {sg[1]})")
                break
            chain[s] = sg if ok else None
        if why:
            if verbose:
                print(f"  V4: {key} not drawn — {why}")
            continue
        d = dict(r)
        d.update(key=key, chain=chain, label=str(r.get("label", key)), color=r.get("color", "0.3"),
                 group=_slug(r.get("group", r.get("label", "row"))))
        REP.append(d)
    if not REP:
        print("V4: nothing to draw — no row has a cutout at every non-soft column.")
        return dict(cells={}, panels=pd.DataFrame(), singles=pd.DataFrame(), figs={})
    if verbose:
        print(f"V4 {run}: {len(REP)} galaxies x {len(stages)} columns ({', '.join(stages)}), {o['spos']}, "
              f"{'catalogue members only' if o['members'] else 'the whole cutout'}, {2 * EXT:g} kpc a side.")

    # ── the renders: one file open per panel ──
    CELL, PAN, frames, warned = {}, [], [], False
    for i, r in enumerate(REP):
        rowframe = None
        fst = o["frame_stage"]
        if fst and o["frame"] != "stellar" and r["chain"].get(fst) is not None:
            rf = ReducedRender.from_epoch(reduced_dir, *r["chain"][fst], prefix, members_only=o["members"],
                                          frame=o["frame"], frame_rmax=o["frame_rmax"], frame_members=o["frame_members"])
            if rf.frame != "stellar":
                rowframe = (rf.evecs.copy(), dict(rf.frame_info))
            del rf
        for s in stages:
            base = dict(row=i, label=r["label"], group=r["group"], stage=s, anchor_snap=r["key"][0],
                        gal_id=r["key"][1], ext_kpc=EXT)
            if r["chain"][s] is None:
                CELL[(i, s)] = None
                wt = EP.get((r["key"], s))
                PAN.append(dict(base, snap=wt[0] if wt else -1, gx=wt[1] if wt else -1, z=np.nan, drawn=False,
                                why="cutout not built" if wt else "no epoch (no descendant)"))
                continue
            sn, gx = r["chain"][s]
            rr = ReducedRender.from_epoch(reduced_dir, sn, gx, prefix, members_only=o["members"], frame=o["frame"],
                                          frame_rmax=o["frame_rmax"], frame_members=o["frame_members"])
            own = dict(getattr(rr, "frame_info", {}))
            if rowframe is not None:
                rr.set_evecs(rowframe[0], label=f"{o['frame']}@{fst}", info=rowframe[1])
                own = dict(rr.frame_info, own_coherence=own.get("coherence", np.nan), own_n=own.get("n_used", 0))
            frames.append((r["label"], r["key"], s, own))
            if np.isfinite(rr.rmax_kpc) and EXT > rr.rmax_kpc and not warned:
                print(f"  NOTE the half-width {EXT:g} kpc runs past the cutout's rmax_kpc = {rr.rmax_kpc:g}: empty corners.")
                warned = True
            c = render_cell(rr, EXT, **o)
            CELL[(i, s)] = c
            row = dict(base, snap=sn, gx=gx, z=rr.redshift, drawn=True, why="",
                       loaded="members" if o["members"] else "region", r50_kpc=c.get("r50", np.nan),
                       r50_of=o["r50mark"] or "", stream_n_used=c.get("vel_n", (0, 0))[0],
                       stream_n_in_frame=c.get("vel_n", (0, 0))[1])
            row.update({f"frame_{k}": v for k, v in c["tot"].items()})
            row.update({f"member_{k}": v for k, v in c["memb"].items()})
            PAN.append(row)
    cells = [c for c in CELL.values() if c is not None]
    tops = grid_white_points(cells, ReducedRender.CHANNEL_CMAPS, **o)
    if verbose and tops:
        print("  composite white points: " + ", ".join(
            (f"{k} grid {tops[k]:.2e} Msun/kpc^2" if tops["_scale"][k] == "grid" else f"{k} per panel")
            for k in o["chan"]) + f" ({o['pmax']:g}th percentile, {tops['_dyn']} decades)")
        if o["stream"] and cells and "vel_n" in cells[0]:
            nu = [c["vel_n"] for c in cells]
            print(f"  streamlines: {o['stream_weight']}-weighted gas velocity ({o['stream_source']}"
                  + (f" +-{o['stream_depth']:g} kpc" if o["stream_source"] == "slab" else "")
                  + f"), {o['stream_bulk']} bulk subtracted; {min(n for n, _ in nu)}-{max(n for n, _ in nu)} particles per panel")
        if o["r50mark"]:
            rv = [c["r50"] for c in cells if np.isfinite(c.get("r50", np.nan))]
            print(f"  amber circle = the {'projected ' if o['r50mark_2d'] else '3D '}half-mass radius of the member "
                  f"{o['r50mark']} at that epoch" + (f" ({min(rv):.1f}-{max(rv):.1f} kpc)" if rv else "")
                  + "; white bar (first column) = the kpc ruler"
                  + (f"; dashed contour = the member gas enclosing {100 * o['ismedge_enc']:.0f} % (ISM/CGM edge)"
                     if o["ismedge"] == "members" else ""))
        nfb = sum(1 for *_, fi in frames if fi.get("frame") == "stellar")
        print(f"  frame {o['frame']}" + (f" at {o['frame_stage']} per row" if o["frame_stage"] else "")
              + f": {len(frames) - nfb} of {len(frames)} panels" + (f", {nfb} fell back to the stellar frame" if nfb else ""))

    dglab = r"\delta_{\rm DGR}" if o["dgr"] == "dh2" else r"\delta_{\rm DG}"
    edgewarn = [False]

    def _dg(cell):
        md = float(cell["memb"].get("m_dust", np.nan))
        de = float(cell["memb"].get("m_H2" if o["dgr"] == "dh2" else "m_gas", np.nan)) * (o["he"] if o["dgr"] == "dh2" else 1.0)
        return (md / de if (np.isfinite(md) and np.isfinite(de) and md > 0 and de > 0) else np.nan), de

    def _ismedge(ax, cell, which):
        if not o["ismedge"] or (o["ismedge_on"] is not None and which not in o["ismedge_on"]):
            return
        if isinstance(o["ismedge"], (int, float)) and not isinstance(o["ismedge"], bool):
            ax.add_patch(plt.Circle((0.0, 0.0), float(o["ismedge"]), fill=False, color=o["ismedge_col"],
                                    lw=o["ismedge_lw"], ls=o["ismedge_ls"], zorder=6))
            return
        m = cell.get("ism")
        if m is None:
            return
        try:
            from scipy.ndimage import gaussian_filter
            ms = gaussian_filter(np.where(np.isfinite(m), m, 0.0), float(o["ismedge_sm"]))
        except Exception:
            ms = np.where(np.isfinite(m), m, 0.0)
        lv = _enc_level(ms, o["ismedge_enc"])
        if lv is None:
            return
        inn = ms >= lv
        if (inn[0].any() or inn[-1].any() or inn[:, 0].any() or inn[:, -1].any()) and not edgewarn[0]:
            print(f"  NOTE the ISM contour runs off the {2 * EXT:g} kpc frame: the boundary is outside the picture.")
            edgewarn[0] = True
        ax.contour(ms, levels=[lv], extent=cell["ext"], origin="lower", colors=[o["ismedge_col"]],
                   linewidths=o["ismedge_lw"], linestyles=[o["ismedge_ls"]], zorder=6)

    def _decor(ax, cell, s, fg, bg, ruler=False, title=False, text=True):
        if text:
            dg, de = _dg(cell)
            ann = f"$z = {cell['z']:.2f}$" + (f"\n${dglab} = {np.log10(dg):.2f}$" if np.isfinite(dg) else
                                             ("\nno H$_2$" if o["dgr"] == "dh2" else "\nno gas")
                                             if (np.isfinite(de) and de <= 0) else "")
            ax.text(0.03, 0.97, ann, transform=ax.transAxes, ha="left", va="top", linespacing=1.5, fontsize=fs(8.5),
                    color="0.1", zorder=12, bbox=dict(boxstyle="round,pad=0.32", facecolor="white", alpha=0.82,
                                                      edgecolor="none"))
        rp = float(cell.get("r50", np.nan))
        if text and o["r50mark"] and np.isfinite(rp) and rp > 0:
            pad = 0.055 * 2 * EXT
            ctr = (o["r50mark_pos"] == "centre") or (2 * rp > 0.80 * 2 * EXT)
            cxy = (0.0, 0.0) if ctr else (EXT - pad - rp, -EXT + pad + rp)
            ax.add_patch(plt.Circle(cxy, rp, lw=o["r50mark_lw"], zorder=11, edgecolor=o["r50mark_col"],
                                    ls="-" if not ctr else (0, (6, 3)),
                                    facecolor=mcolors.to_rgba(o["r50mark_col"], 0.0 if ctr else float(o["r50mark_fill"]))))
            lab = _R50LAB.get(o["r50mark"], r"$R_{50}$") + f" $= {rp:.1f}$ kpc"
            ytx = 0.045 if ctr else 0.5 + (cxy[1] + rp) / (2 * EXT) + 0.012
            ax.text(0.955, ytx, lab, transform=ax.transAxes, color=o["r50mark_col"], ha="right", va="bottom",
                    fontsize=fs(8), zorder=12, path_effects=[pe.withStroke(linewidth=2.2, foreground=bg)])
        if title:
            ax.set_title(STAGE_TITLE.get(s, s), fontsize=fs(12))
        if ruler and text:
            bar = 5.0 if EXT <= 25 else (10.0 if EXT <= 60 else 25.0)
            fb = bar / (2 * EXT)
            ax.plot([0.06, 0.06 + fb], [0.065, 0.065], "-", transform=ax.transAxes, color=fg, lw=2.6, zorder=12,
                    path_effects=[pe.withStroke(linewidth=4.2, foreground=bg)])
            ax.text(0.06 + 0.5 * fb, 0.105, f"{bar:.0f} kpc", transform=ax.transAxes, color=fg, ha="center",
                    va="bottom", fontsize=fs(8), zorder=12, path_effects=[pe.withStroke(linewidth=2.2, foreground=bg)])

    def _nums(r, plain=False):
        out = []
        for col, lab, plab, unit in numbers:
            v = r.get(col, np.nan)
            v = f"{float(v):.2f}" if (v is not None and np.isfinite(float(v))) else "n/a"
            out.append(f"{plab} {v}{unit}" if plain else f"{lab} {v}{unit}")
        return out

    SNG, figs = [], {}
    sdir = os.path.join(outdir, f"{stem}_singles_{box}") if outdir else None

    def _singles(draw, which, meta, cbar=None, cbar_label=None, fg="w", bg="k"):
        if not (o["singles"] and sdir):
            return
        os.makedirs(sdir, exist_ok=True)
        cbf = ""
        if cbar is not None:
            cbf = f"cbar_{which}"
            fig = plt.figure(figsize=(float(o["panel_in"]) * 1.6, float(o["cbar_h"]) + 0.05))
            cax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
            cb = fig.colorbar(cbar, cax=cax, orientation="horizontal")
            cb.ax.tick_params(labelsize=fs(9.5), length=3.5, pad=2.5)
            cb.outline.set_linewidth(0.8)
            cax.set_title(cbar_label, fontsize=fs(11), pad=float(o["cbar_pad"]))
            for ext in o["singles_fmt"]:
                fig.savefig(os.path.join(sdir, f"{cbf}.{ext}"), dpi=o["dpi"], bbox_inches="tight")
            plt.close(fig)
        pix = {(p["row"], p["stage"]): p for p in PAN}
        n = 0
        for i, r in enumerate(REP):
            for j, s in enumerate(stages):
                cell = CELL[(i, s)]
                st = f"{which}_{r['group']}_a{int(r['key'][0]):03d}_g{int(r['key'][1]):06d}_{j}{s}"
                w = pix.get((i, s), {})
                row = dict(figure=which, file="", file_raw="", file_cbar=f"{cbf}.{o['singles_fmt'][0]}" if cbf else "",
                           group=r["group"], label=r["label"], color=r["color"], anchor_snap=r["key"][0],
                           gal_id=r["key"][1], column=j, stage=s, stage_label=STAGE_TITLE.get(s, s).replace("$", ""),
                           row_text="; ".join(_nums(r, plain=True)))
                row.update({f"gal_{c}": r.get(c, np.nan) for c, *_ in numbers})
                row.update({k: v for k, v in w.items() if k not in row and k != "row"})
                row.update(side_kpc=2 * EXT, pixels=o["xsize"], spos=o["spos"], frame=o["frame"],
                           frame_stage=o["frame_stage"] or "", members_only=o["members"])
                row.update({f"scale_{k}": getattr(v, "name", v) for k, v in meta.items()})
                if cell is None:
                    SNG.append(row)
                    continue
                dg, _ = _dg(cell)
                row[f"panel_log_{o['dgr']}"] = np.log10(dg) if np.isfinite(dg) else np.nan
                fig = plt.figure(figsize=(float(o["panel_in"]), float(o["panel_in"])))
                ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
                ax.set_xticks([]); ax.set_yticks([])
                for sp_ in ax.spines.values():
                    sp_.set_color(r["color"]); sp_.set_linewidth(2.0)
                draw(ax, cell, r, s)
                _decor(ax, cell, s, fg, bg, ruler=True, title=o["singles_title"], text=o["singles_decor"])
                for ext in o["singles_fmt"]:
                    fig.savefig(os.path.join(sdir, f"{st}.{ext}"), dpi=o["dpi"], bbox_inches="tight")
                plt.close(fig)
                row["file"] = f"{st}.{o['singles_fmt'][0]}"
                if o["singles_raw"]:
                    if which == "rgb":
                        plt.imsave(os.path.join(sdir, f"{st}_raw.png"),
                                   np.clip(np.nan_to_num(np.asarray(cell["rgb"], float), nan=0.0), 0.0, 1.0), origin="lower")
                    else:
                        m = cell[f"map_{which}"]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            d = np.log10(np.where(m > 0, m, np.nan)) if meta["log"] else np.asarray(m, float)
                        plt.imsave(os.path.join(sdir, f"{st}_raw.png"), np.where(np.isfinite(d), d, meta["vmin"]),
                                   origin="lower", cmap=meta["cmap"], vmin=meta["vmin"], vmax=meta["vmax"])
                    row["file_raw"] = f"{st}_raw.png"
                SNG.append(row)
                n += 1
        if verbose:
            print(f"  singles: {n} {which} panels -> {sdir}")

    def _grid(draw, fname, which, meta, cbar=None, cbar_label=None, fg="w", bg="k"):
        cbtick = (fs(9.5) + 6.0) / 72.0
        cblab = (fs(11.0) + float(o["cbar_pad"]) + 5.0) / 72.0
        cbin = (float(o["cbar_gap"]) + float(o["cbar_h"]) + cbtick + cblab) if cbar is not None else 0.0
        pin, mg = float(o["panel_in"]), float(o["margin"])
        fig, axs = plt.subplots(len(REP), len(stages), figsize=(pin * len(stages) / (1 - mg),
                                                                1.12 * pin * len(REP) + 0.9 + cbin), squeeze=False)
        fh = float(fig.get_figheight())
        for i, r in enumerate(REP):
            for j, s in enumerate(stages):
                ax = axs[i][j]
                cell = CELL[(i, s)]
                ax.set_xticks([]); ax.set_yticks([])
                for sp_ in ax.spines.values():
                    sp_.set_color(r["color"]); sp_.set_linewidth(2.0)
                if cell is None:
                    wt = EP.get((r["key"], s))
                    ax.set_facecolor("0.12"); ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
                    ax.text(0.5, 0.5, (f"cutout not built yet\nsnap {wt[0]}, gal {wt[1]}\n(run the plan)" if wt
                                       else "no $z = 0$ descendant\n(merged into a\nlarger galaxy)" if s == "z0"
                                       else "no epoch"),
                            transform=ax.transAxes, ha="center", va="center", fontsize=fs(9), color="0.75", linespacing=1.5)
                    if i == 0:
                        ax.set_title(STAGE_TITLE.get(s, s), fontsize=fs(12))
                    continue
                draw(ax, cell, r, s)
                _decor(ax, cell, s, fg, bg, ruler=(j == 0), title=(i == 0))
        right = o["side"] == "right"
        fig.tight_layout(rect=(0 if right else mg, cbin / fh, 1 - mg if right else 1, 0.985), pad=0.6)
        fig.subplots_adjust(wspace=o["wspace"], hspace=o["wspace"])
        tl = lambda nl, f, ls: nl * float(f) * float(ls) / (72.0 * fh)
        for i, r in enumerate(REP):
            bb = (axs[i][-1] if right else axs[i][0]).get_position()
            x, ha = (bb.x1 + 0.012, "left") if right else (bb.x0 - 0.012, "right")
            y = bb.y0 + 0.5 * bb.height
            nm = _nums(r)
            lab = r["label"].replace(" $+$ ", "\n")
            hl, hn, hg = tl(lab.count("\n") + 1, fs(12), 1.15), tl(len(nm), fs(9), o["label_ls"]), tl(0.35, fs(12), 1.0)
            top = y + 0.5 * (hl + hg + hn)
            fig.text(x, top, lab, ha=ha, va="top", fontsize=fs(12), color=r["color"], linespacing=1.15, fontweight="bold")
            fig.text(x, top - hl - hg, "\n".join(nm), ha=ha, va="top", fontsize=fs(9), color="0.2",
                     linespacing=float(o["label_ls"]))
        if cbar is not None:
            bot = min(axs[-1][j].get_position().y0 for j in range(len(stages)))
            cby = max(cbtick / fh, bot - (float(o["cbar_gap"]) + cblab + float(o["cbar_h"])) / fh)
            cax = fig.add_axes([0.5 - 0.5 * float(o["cbar_len"]), cby, float(o["cbar_len"]), float(o["cbar_h"]) / fh])
            cb = fig.colorbar(cbar, cax=cax, orientation="horizontal")
            cb.ax.tick_params(labelsize=fs(9.5), length=3.5, pad=2.5)
            cb.outline.set_linewidth(0.8)
            cax.set_title(cbar_label, fontsize=fs(11), pad=float(o["cbar_pad"]))
        figs[which] = fig
        if outdir:
            save_figure(fig, fname, outdir=outdir, dpi=o["dpi"], verbose=verbose)
        if show:
            plt.show()
        _singles(draw, which, meta, cbar=cbar, cbar_label=cbar_label, fg=fg, bg=bg)

    # ── FIGURE 1: the composite ──
    def _drawrgb(ax, cell, r, s):
        ax.imshow(cell["rgb"], extent=cell["ext"], origin="lower")
        _ismedge(ax, cell, "rgb")
        if r is REP[0] and s == stages[0]:
            for k, nm in enumerate(o["chan"]):
                ax.text(0.965, 0.955 - 0.08 * k, nm, transform=ax.transAxes, ha="right", va="top", fontsize=fs(9.5),
                        weight="bold", color=ReducedRender.CHANNEL_CMAPS.get(nm, cm.Greys_r)(0.88),
                        path_effects=[pe.withStroke(linewidth=2.2, foreground="k")])

    _grid(_drawrgb, f"{stem}_rgb_{box}", "rgb",
          dict(channels=" + ".join(o["chan"]), stretch=o["stretch"], dyn_dex=str(tuple(np.atleast_1d(o["dyn"]))),
               pmax=o["pmax"], tau_max=o["tau"],
               **{f"{c}_scale": tops.get("_scale", {}).get(c, "panel") for c in o["chan"]},
               **{f"{c}_white_Msun_kpc2": tops.get(c, np.nan) for c in o["chan"]}))

    # ── FIGURE 2+: the physical maps, one per field, shared colour scale, streamlines on stream_on ──
    for f in o["maps"]:
        kind, lab, unit, lg, cmap, sym = MAPDEF[f]
        cmap = o["cmap"].get(f, cmap)
        allv = np.concatenate([c[f"map_{f}"].ravel() for c in cells])
        allv = allv[np.isfinite(allv)]
        if lg:
            allv = allv[allv > 0]
        if not len(allv):
            print(f"  the {f} maps are empty everywhere — figure skipped")
            continue
        if sym:
            q = float(np.percentile(np.abs(allv), o["pct"][1]))
            vmn, vmx = -q, q
        else:
            vmn, vmx = float(np.percentile(allv, o["pct"][0])), float(np.percentile(allv, o["pct"][1]))
            if lg:
                vmn, vmx = np.log10(vmn), np.log10(vmx)
                if o["mapdyn"] is not None:
                    vmn = max(vmn, vmx - float(o["mapdyn"]))
        cbl = "$" + (r"\log\," if lg else "") + lab + "$" + ("  [$" + unit + "$]" if unit else "")
        sm = cm.ScalarMappable(norm=mcolors.Normalize(vmn, vmx), cmap=cmap)

        def _draw(ax, cell, r, s, _f=f, _lg=lg, _c=cmap, _lo=vmn, _hi=vmx):
            ax.set_facecolor(plt.get_cmap(_c)(0.0))
            m = cell[f"map_{_f}"]
            with np.errstate(divide="ignore", invalid="ignore"):
                d = np.log10(np.where(m > 0, m, np.nan)) if _lg else np.where(np.isfinite(m), m, np.nan)
            ax.imshow(d, extent=cell["ext"], origin="lower", vmin=_lo, vmax=_hi, cmap=_c)
            if o["stream"] and _f in o["stream_on"] and cell.get("vel") is not None:
                X, Y, VX, VY, _ = cell["vel"]
                if np.any(np.hypot(VX, VY) > 0):
                    ax.streamplot(X, Y, VX, VY, color="w", density=o["stream_density"], linewidth=o["stream_lw"],
                                  arrowsize=o["stream_arrow"], zorder=4)
            _ismedge(ax, cell, _f)
            ax.set_xlim(cell["ext"][0], cell["ext"][1]); ax.set_ylim(cell["ext"][2], cell["ext"][3])

        _grid(_draw, f"{stem}_{f}_{box}", f, dict(quantity=lab, unit=unit, log=bool(lg), vmin=vmn, vmax=vmx, cmap=cmap,
                                                 label=cbl), cbar=sm, cbar_label=cbl)

    P, S = pd.DataFrame(PAN), pd.DataFrame(SNG)
    if outdir:
        P.to_csv(os.path.join(outdir, f"{stem}_{box}.csv"), index=False)
        if len(S):
            S.to_csv(os.path.join(sdir, f"{stem}_singles_{box}.csv"), index=False)
        if verbose:
            print(f"  panels -> {os.path.join(outdir, f'{stem}_{box}.csv')}" + (f";  singles table -> {sdir}" if len(S) else ""))
    return dict(cells=CELL, panels=P, singles=S, figs=figs, rows=REP)
