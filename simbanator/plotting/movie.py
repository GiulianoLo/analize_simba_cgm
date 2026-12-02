"""A galaxy's movie: one galaxy rendered at every snapshot of its own chain, as a GIF (agn_feedback_view section 9).

agn_feedback_view section 9 ("Feedback across snapshots") loaded a full snapshot + catalogue with yt per frame and
oriented each frame on its own spin, so a movie of a hundred snapshots meant a hundred box loads and a picture that
jumped. User decision 2026-11-28: an EFFICIENT time-GIF of one galaxy. This is it:

- the frames are the snapshots of the galaxy's star-ID chain (:func:`simbanator.histories.chain_frames` on V1's
  branch pass), each read from its REDUCED particle cutout (``ReducedRender``: one small HDF5 file per frame, no
  snapshot, no catalogue) - a missing cutout drops that frame, and :func:`histories.cutout_plan` writes the plan that
  builds them (one array task per snapshot);
- ONE orientation for the whole movie (``frame_at``: the spin of one frame imposed on every frame, so the camera is
  fixed and the galaxy turns, grows and loses its gas in front of it), and ONE colour scale per field (the
  ``pct`` / ``pmax`` percentile over every frame), so a fading ISM fades instead of being re-stretched to white;
- the fields: ``rgb`` (stars + gas + dust, Screen-blended, the gallery's composite), any map of
  :data:`simbanator.plotting.gallery.MAPDEF` (``dust``, ``H2``, ``temp``, ...) and ``vr`` - the mass-weighted RADIAL
  velocity of the gas about the centre, the bulk motion of the member gas removed (+ = outflow), section 4's
  ``vr`` map, which is where a jet shows;
- under the images a timeline strip: the chain's own quantities (``strip``) against cosmic time, the critical points
  (V1's events) as vertical lines, and a cursor at the frame;
- the figure is built ONCE and only its images and the cursor are updated per frame (``FuncAnimation`` +
  ``PillowWriter``), so drawing costs one render per field per frame and nothing else.

:func:`render_frames` reads and renders (the slow part, cacheable), :func:`view_movie` scales and draws.
"""
import os

import numpy as np

from .gallery import MAPDEF, STAGE_TITLE, GALLERY_DEFAULTS, grid_white_points
from .division import RUN_NAME

__all__ = ["MOVIE_DEFAULTS", "views", "STRIP_LABELS", "radial_velocity", "render_frames", "movie_scales", "view_movie",
           "find_ffmpeg"]

MOVIE_DEFAULTS = dict(
    size_kpc=60.0, xsize=320, spos=("faceon", "edgeon"), members=False,
    frame="H2_L", frame_rmax=4.0, frame_members=True, frame_at="anchor",
    fields=("star", "gas", "dust"), chan=("star", "gas", "dust"), dyn=(1.5, 2.4, 2.4), pmax=99.9, rgb_scale="grid",
    pct=(2.0, 99.5), mapdyn=4.0, cmap={}, vr_bulk="members", vr_pct=99.0, vr_max=None,
    strip=("lssfr", "lfd"), events=("jet_on", "sft", "qt"), fps=4, dpi=110, panel_in=3.4, strip_in=1.6, fs=1.0,
    ruler_kpc=10.0, mergers=True, fmt=("gif",), gif_dither=True, mp4_profile="baseline", ffmpeg=None, frames_png=False)
"""The movie's knobs. ``frame_at``: "anchor" (the anchor snapshot's spin, or the last frame before it), "first", an event name of the chain
(``jet_on`` / ``sft`` / ``qt``: its snapshot), an ``esnap``, or None (each frame its own spin: the jumpy original).
``rgb_scale``: "grid" (one white point per channel over the movie) or "panel" (per frame), or a dict per channel.
``vr_max`` [km/s]: the symmetric cap of the vr map (None = the ``vr_pct`` percentile of |vr| over the movie).
``spos``: one view ("faceon" / "edgeon") or several, one ROW of panels each, every view in the same camera and on the
same colour scale per field (so the face-on and edge-on maps are directly comparable). ``fields``: the columns.
``mergers``: the chain's mergers (``frames.attrs["mergers"]``, :func:`histories.chain_mergers`) as triangles on the
strip (filled = major) and named on the frame where they complete.
``fmt``: "gif" and/or "mp4" (needs ffmpeg); ``frames_png`` also writes every frame as a PNG.
``gif_dither``: a GIF holds 256 colours per frame, shared by every panel and the strip, so smooth gradients are cut
into flat bands with hard edges (a "contour plot" look); True = each frame gets its own adaptive palette and is
Floyd-Steinberg dithered onto it (:class:`DitheredGifWriter`), False = matplotlib's PillowWriter as is.
``mp4_profile``: the H.264 profile of the mp4 - "baseline" (plays everywhere, incl. players without a High-profile
decoder), "main" or "high" (ffmpeg's default; smallest file, not every player decodes it); always yuv420p, even
dimensions, and the index at the front of the file (+faststart) so it starts playing before it is fully loaded.
``ffmpeg``: the ffmpeg executable (a path or a name); None = searched (:func:`find_ffmpeg`)."""

STRIP_LABELS = {"lssfr": r"$\log\,{\rm sSFR}$", "lfd": r"$\log\,M_{\rm dust}/M_\star$", "lfh2": r"$\log\,M_{\rm H_2}/M_\star$",
                "lfgas": r"$\log\,M_{\rm gas}/M_\star$", "lms": r"$\log\,M_\star$", "kappa_gas": r"$\kappa_{\rm rot}$(gas)",
                "ldh2": r"$\log\,M_{\rm dust}/M_{\rm H_2}$", "lmdot": r"$\log\,\dot M_{\rm BH}$", "xr": "X-ray on"}
"""Axis labels of the timeline strip (a quantity without one is labelled by its name)."""

VIEW_TITLE = {"faceon": "face-on", "edgeon": "edge-on"}


def views(spos):
    """``spos`` (one view or several) -> the tuple of views, one row of the movie each."""
    v = (spos,) if isinstance(spos, str) else tuple(spos)
    for x in v:
        if x not in VIEW_TITLE:
            raise ValueError(f"spos {x!r}: one of {sorted(VIEW_TITLE)}")
    return v


_VR = ("vr", r"\langle v_r \rangle_M", r"{\rm km\,s^{-1}}", False, "RdBu_r", True)


def _dither(img, colors=256):
    """One RGB(A) frame -> a "P" image: an adaptive (median-cut) palette of ``colors``, then Floyd-Steinberg dithering
    onto it (Pillow dithers only when quantizing to a GIVEN palette, hence the two passes)."""
    from PIL import Image
    rgb = img.convert("RGB")
    mc = getattr(getattr(Image, "Quantize", Image), "MEDIANCUT", 0)
    fs = getattr(getattr(Image, "Dither", Image), "FLOYDSTEINBERG", 3)
    pal = rgb.quantize(colors=int(colors), method=mc)
    return rgb.quantize(palette=pal, dither=fs)


def _gif_writer(fps, dither=True):
    """matplotlib's PillowWriter, its frames dithered (``dither``) before the GIF is written."""
    from matplotlib.animation import PillowWriter

    class DitheredGifWriter(PillowWriter):
        def finish(self):
            fr = [_dither(f) for f in self._frames]
            fr[0].save(self.outfile, save_all=True, append_images=fr[1:], duration=int(1000 / self.fps), loop=0,
                       optimize=False)

    return DitheredGifWriter(fps=fps) if dither else PillowWriter(fps=fps)


def find_ffmpeg(ffmpeg=None):
    """The ffmpeg executable for the mp4s, or None, + the places looked at. A Jupyter kernel started from a conda env
    that is not activated does not have the env's ``bin/`` on its PATH, so matplotlib's own check (``shutil.which`` on
    ``rcParams["animation.ffmpeg_path"]``) misses an ffmpeg that is installed. Looked at in order: ``ffmpeg`` (the
    knob), matplotlib's rcParams, the PATH, the kernel's own env (``sys.prefix/bin``), ``$CONDA_PREFIX/bin``,
    the imageio-ffmpeg binary. The hit is set as matplotlib's ``animation.ffmpeg_path``."""
    import shutil
    import sys
    import matplotlib as mpl
    tried, cands = [], []
    if ffmpeg:
        cands.append(str(ffmpeg))
    cands += [mpl.rcParams.get("animation.ffmpeg_path") or "ffmpeg", "ffmpeg",
              os.path.join(sys.prefix, "bin", "ffmpeg"), os.path.join(os.path.dirname(sys.executable), "ffmpeg")]
    if os.environ.get("CONDA_PREFIX"):
        cands.append(os.path.join(os.environ["CONDA_PREFIX"], "bin", "ffmpeg"))
    try:
        import imageio_ffmpeg
        cands.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        tried.append("imageio_ffmpeg (not importable)")
    note, tried = tried, []
    for c in dict.fromkeys(cands):
        tried.append(c)
        hit = shutil.which(os.path.expanduser(c))
        if hit:
            mpl.rcParams["animation.ffmpeg_path"] = hit
            return hit, tried
    return None, tried + note


def _mp4_args(profile="baseline"):
    """ffmpeg output arguments of a widely playable H.264 mp4 (``mp4_profile``; None = ffmpeg's default)."""
    a = ["-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart"]
    return a + (["-profile:v", str(profile)] if profile else [])


def radial_velocity(rr, bulk="members"):
    """Per gas particle of an open ``ReducedRender``: the radial velocity about the centre [km/s], + = outflow, with
    the member gas's mass-weighted velocity (``bulk="members"``; the member stars if it has fewer than 5 gas
    particles) or the whole loaded gas's (``"all"``) removed. NaN where a position or velocity is missing."""
    g = rr.parts.get("gas", {})
    if "pos" not in g or "vel" not in g or not len(g["pos"]):
        return np.zeros(0)
    pos, vel = np.asarray(g["pos"], float), np.asarray(g["vel"], float)
    w = np.asarray(g.get("m_gas", np.ones(len(pos))), float)
    ok = np.isfinite(w) & (w > 0) & np.all(np.isfinite(vel), axis=1)
    v0 = None
    if bulk == "members":
        mm = ok & (np.asarray(g["member"], bool) if "member" in g else np.ones(len(w), bool))
        if mm.sum() >= 5:
            v0 = np.average(vel[mm], axis=0, weights=w[mm])
        elif "star" in rr.parts and "vel" in rr.parts["star"]:
            s = rr.parts["star"]
            sw = np.asarray(s["m_star"], float)
            sm = (np.asarray(s["member"], bool) if "member" in s else np.ones(len(sw), bool)) & (sw > 0)
            if sm.sum() >= 5:
                v0 = np.average(np.asarray(s["vel"], float)[sm], axis=0, weights=sw[sm])
    if v0 is None:
        v0 = np.average(vel[ok], axis=0, weights=w[ok]) if ok.any() else np.zeros(3)
    r = np.linalg.norm(pos, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sum((vel - v0) * pos, axis=1) / np.where(r > 0, r, np.nan)


def _frame_ref(frames, frame_at):
    """The row of ``frames`` whose spin orients the movie, or None (each frame its own)."""
    if frame_at is None or not len(frames):
        return None
    if frame_at == "anchor":                     # the anchor's snapshot (a movie may run past it to z = 0); not
        es = frames["esnap"].to_numpy(int)       # drawn: the last frame before it, else the first after it
        an = frames["snap"].to_numpy(int)
        before = np.flatnonzero(es <= an)
        return frames.iloc[int(before[-1])] if len(before) else frames.iloc[0]
    if frame_at == "first":
        return frames.iloc[0]
    if isinstance(frame_at, str):
        hit = frames[frames["event"].astype(str).str.split("+").apply(lambda e: frame_at in e)]
        if len(hit):
            return hit.iloc[0]
        ev = frames.attrs.get("events", {})
        if frame_at not in ev:
            raise KeyError(f"frame_at = {frame_at!r}: not an event of this chain (events: {sorted(ev)})")
        return frames.iloc[int(np.argmin(np.abs(frames["t"].to_numpy(float) - ev[frame_at])))]   # its snapshot
        # has no cutout: the drawn frame nearest in time
    hit = frames[frames["esnap"].astype(int) == int(frame_at)]
    if not len(hit):
        raise KeyError(f"frame_at = {frame_at}: not a snapshot of the movie")
    return hit.iloc[0]


def render_frames(frames, reduced_dir, prefix="m25n512", renderer=None, verbose=True, **opts):
    """Read and render every frame of ``frames`` (:func:`histories.chain_frames`) -> (cells, info).

    ``cells``: one dict per frame row (None when its cutout is missing): ``z``, ``ext`` and, per view ``v`` of
    ``spos``, ``chan@v`` (the composite's channel maps), ``map_<field>@v`` (float32 images), ``vr_n@v`` (gas
    particles in the frame). ``info``: the frame the
    movie is oriented in and the missing frames. ``renderer`` = the ``ReducedRender`` class (default; a stand-in for
    tests). ``opts``: :data:`MOVIE_DEFAULTS`.
    """
    from ..histories.gallery import cutout_path
    o = dict(MOVIE_DEFAULTS, **{k: v for k, v in opts.items() if k in MOVIE_DEFAULTS})
    bad = set(opts) - set(MOVIE_DEFAULTS)
    if bad:
        raise TypeError(f"render_frames: unknown options {sorted(bad)}")
    if renderer is None:
        from .rendering import ReducedRender as renderer
    ext, VW, xs = 0.5 * float(o["size_kpc"]), views(o["spos"]), int(o["xsize"])
    fields = list(o["fields"])
    for f in fields:
        if f not in ("rgb", "vr") and f not in MAPDEF:
            raise KeyError(f"field {f!r}: 'rgb', 'vr' or one of {sorted(MAPDEF)}")
    have = [os.path.exists(cutout_path(reduced_dir, sn, gx, prefix)) for sn, gx in zip(frames["esnap"], frames["gx"])]
    missing = [(int(sn), int(gx)) for sn, gx, h in zip(frames["esnap"], frames["gx"], have) if not h]

    # ONE orientation: the spin of the reference frame, imposed on every frame
    evecs, finfo = None, dict(frame="own", note="each frame oriented on its own spin")
    drawn = frames[np.asarray(have, bool)]
    drawn.attrs = dict(frames.attrs)
    ref = _frame_ref(drawn, o["frame_at"]) if any(have) else None
    if ref is not None and o["frame"] != "stellar":
        rf = renderer.from_epoch(reduced_dir, int(ref["esnap"]), int(ref["gx"]), prefix, members_only=o["members"],
                                 frame=o["frame"], frame_rmax=o["frame_rmax"], frame_members=o["frame_members"])
        evecs = np.array(rf.evecs, float)
        finfo = dict(getattr(rf, "frame_info", {}), at_snap=int(ref["esnap"]), at=o["frame_at"])
        del rf
    elif ref is not None:
        finfo = dict(frame="stellar", note="each frame's stored stellar principal frame")

    cells = []
    for (sn, gx), h in zip(zip(frames["esnap"].astype(int), frames["gx"].astype(int)), have):
        if not h:
            cells.append(None)
            continue
        kw = dict(members_only=o["members"])
        if evecs is None and o["frame"] != "stellar":
            kw.update(frame=o["frame"], frame_rmax=o["frame_rmax"], frame_members=o["frame_members"])
        rr = renderer.from_epoch(reduced_dir, sn, gx, prefix, **kw)
        if evecs is not None:
            rr.set_evecs(evecs, label=f"{o['frame']}@{finfo.get('at_snap')}", info=finfo)
        c = dict(z=float(rr.redshift), ext=[-ext, ext, -ext, ext], esnap=sn, gx=gx)
        vr = radial_velocity(rr, bulk=o["vr_bulk"]) if "vr" in fields else None
        for sp in VW:                                 # one row per view, keys "<what>@<view>"
            if "rgb" in fields:
                c[f"chan@{sp}"] = {}
                for cn in o["chan"]:
                    try:
                        c[f"chan@{sp}"][cn] = np.asarray(rr.sigma_map(cn, ex=ext, spos=sp, xsize=xs)[0], np.float32)
                    except Exception:
                        pass
            for f in fields:
                if f == "rgb":
                    continue
                if f == "vr":
                    c[f"map_vr@{sp}"] = (np.asarray(rr.weighted_map(np.nan_to_num(vr), ex=ext, spos=sp, xsize=xs)[0],
                                                    np.float32) if len(vr) else np.full((xs, xs), np.nan, np.float32))
                    xyz = rr.project("gas", sp) if len(vr) else np.zeros((0, 3))
                    c[f"vr_n@{sp}"] = int(np.sum((np.abs(xyz[:, 0]) <= ext) & (np.abs(xyz[:, 1]) <= ext)))
                elif MAPDEF[f][0] == "sigma":
                    c[f"map_{f}@{sp}"] = np.asarray(rr.sigma_map(f, ex=ext, spos=sp, xsize=xs)[0], np.float32)
                else:
                    c[f"map_{f}@{sp}"] = np.asarray(rr.weighted_map(f, ex=ext, spos=sp, xsize=xs)[0], np.float32)
        cells.append(c)
        del rr
    info = dict(frame=finfo, missing=missing, n_frames=len(frames), n_drawn=sum(c is not None for c in cells))
    if verbose:
        print(f"movie: {info['n_drawn']} of {len(frames)} frames rendered ({', '.join(fields)}; {2 * ext:g} kpc, "
              f"{' + '.join(VW)}, "
              f"{'members' if o['members'] else 'the whole cutout'})"
              + (f"; {len(missing)} without a cutout (histories.cutout_plan builds them)" if missing else ""))
        print("  orientation: " + (f"{o['frame']} of snapshot {finfo['at_snap']} ({o['frame_at']}), imposed on every frame"
                                   + (f", coherence {finfo['coherence']:.2f}" if np.isfinite(finfo.get('coherence', np.nan))
                                      else "") if "at_snap" in finfo else finfo.get("note", "")))
    return cells, info


def movie_scales(cells, cmaps=None, **opts):
    """ONE colour scale per field over every frame and every view -> {field: (vmin, vmax, log?, cmap, label)}; the
    composites are painted in place (``rgb@<view>``, ``rgb_scale``)."""
    o = dict(MOVIE_DEFAULTS, **{k: v for k, v in opts.items() if k in MOVIE_DEFAULTS})
    cs = [c for c in cells if c is not None]
    out = {}
    VW = views(o["spos"])
    if "rgb" in o["fields"] and cs:
        sc = o["rgb_scale"]
        sc = {c: sc for c in o["chan"]} if isinstance(sc, str) else {c: sc.get(c, "panel") for c in o["chan"]}
        g = dict(GALLERY_DEFAULTS, chan=tuple(o["chan"]), dyn=o["dyn"], pmax=o["pmax"], stretch="dyn")
        g.pop("rgb_scale")
        P = [(c, v, dict(chan=c.pop(f"chan@{v}", {}))) for c in cs for v in VW]   # one composite per frame and view
        if any(v == "grid" for v in sc.values()):                               # "grid": over every frame AND view
            tops = grid_white_points([p for _, _, p in P], cmaps or {}, rgb_scale=sc, **g)
        else:                                   # every channel per panel: each panel is its own "grid"
            tops = {}
            for _, _, p in P:
                grid_white_points([p], cmaps or {}, rgb_scale={k: "grid" for k in sc}, **g)
        xs = o["xsize"]
        for c, v, p in P:
            c[f"rgb@{v}"] = np.asarray(p.get("rgb", np.zeros((xs, xs, 4))), np.float32)
        out["rgb"] = (None, None, False, None, " + ".join(o["chan"]), tops)
    for f in o["fields"]:
        if f == "rgb":
            continue
        kind, lab, unit, lg, cmap, sym = _VR if f == "vr" else MAPDEF[f]
        cmap = o["cmap"].get(f, cmap)
        v = np.concatenate([c[f"map_{f}@{w}"].ravel() for c in cs for w in VW]) if cs else np.array([])
        v = v[np.isfinite(v)]
        if lg:
            v = v[v > 0]
        if f == "vr":
            v = v[v != 0]
        if not len(v):
            out[f] = (0.0, 1.0, lg, cmap, lab, unit)
            continue
        if sym:
            q = (float(o["vr_max"]) if (f == "vr" and o["vr_max"]) else
                 float(np.percentile(np.abs(v), o["vr_pct"] if f == "vr" else o["pct"][1])))
            out[f] = (-q, q, False, cmap, lab, unit)
        else:
            lo, hi = float(np.percentile(v, o["pct"][0])), float(np.percentile(v, o["pct"][1]))
            if lg:
                lo, hi = np.log10(lo), np.log10(hi)
                if o["mapdyn"] is not None:
                    lo = max(lo, hi - float(o["mapdyn"]))
            out[f] = (lo, hi, lg, cmap, lab, unit)
    return out


def view_movie(frames, cells, outdir=None, stem="movie", box="cis25", label=None, info=None, cmaps=None,
               show=False, verbose=True, **opts):
    """Draw the movie: one ROW of panels per view (``spos``: face-on, edge-on), one COLUMN per field (``fields``),
    over the timeline strip, updated frame by frame.

    ``frames`` / ``cells``: :func:`histories.chain_frames` and :func:`render_frames` (frames without a cell are left
    out); ``frames.attrs["mergers"]`` (optional, :func:`histories.chain_mergers`) marks the mergers. ``label``: the
    galaxy's name (title line). ``cmaps``: the composite's channel colormaps (default
    ``ReducedRender.CHANNEL_CMAPS``). Writes ``<stem>_<box>.gif`` (``fmt``; + ``.mp4`` with ffmpeg) and, with
    ``frames_png``, ``<stem>_<box>_frames/frame_NNN.png`` -> dict(paths, table = one row per drawn frame, scales).
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.animation import FuncAnimation, FFMpegWriter

    o = dict(MOVIE_DEFAULTS, **{k: v for k, v in opts.items() if k in MOVIE_DEFAULTS})
    bad = set(opts) - set(MOVIE_DEFAULTS)
    if bad:
        raise TypeError(f"view_movie: unknown options {sorted(bad)}")
    if cmaps is None:
        try:
            from .rendering import ReducedRender
            cmaps = ReducedRender.CHANNEL_CMAPS
        except Exception:
            cmaps = {}
    keep = [i for i, c in enumerate(cells) if c is not None]
    if not keep:
        print("movie: no frame has a cutout - nothing drawn")
        return dict(paths=[], table=pd.DataFrame(), scales={})
    Fr = frames.iloc[keep].reset_index(drop=True)
    C = [cells[i] for i in keep]
    S = movie_scales(C, cmaps=cmaps, **o)
    fs = lambda v: float(v) * float(o["fs"])
    fields, VW = list(o["fields"]), views(o["spos"])
    strip = [q for q in (o["strip"] or ()) if q in frames.columns]
    nf, nv, pin, hd = len(fields), len(VW), float(o["panel_in"]), 0.95      # hd: the header band [inch]
    sh = float(o["strip_in"]) + 0.55 if strip else 0.1                   # the strip + its axis labels [inch]
    rh = pin * (1.0 - 0.008 * nf)                                         # one row of panels [inch]
    H = nv * rh + hd + sh
    fig = plt.figure(figsize=(pin * nf, H), facecolor="k")
    img_top = 1.0 - hd / H
    ims, grid = {}, {}
    for r, v in enumerate(VW):
        bottom = (sh + (nv - 1 - r) * rh) / H
        for j, f in enumerate(fields):
            ax = fig.add_axes([j / nf + 0.004, bottom + 0.004 / H, 1.0 / nf - 0.008, rh / H - 0.008 / H])
            ax.set_facecolor("k"); ax.set_xticks([]); ax.set_yticks([])
            e = C[0]["ext"]
            if f == "rgb":
                ims[(f, v)] = ax.imshow(C[0][f"rgb@{v}"], extent=e, origin="lower")
            else:
                lo, hi, lg, cmap, lab, unit = S[f]
                ims[(f, v)] = ax.imshow(np.full(np.shape(C[0][f"map_{f}@{v}"]), np.nan), extent=e, origin="lower",
                                        vmin=lo, vmax=hi, cmap=cmap)
                ax.set_facecolor("k" if f == "vr" else plt.get_cmap(cmap)(0.0))   # vr: no gas = black, not 0 km/s
            for s_ in ax.spines.values():
                s_.set_edgecolor("0.4")
            grid[(r, j)] = ax
        if nv > 1:                                        # the row's view, bottom-left of its first panel
            grid[(r, 0)].text(0.03, 0.03, VIEW_TITLE[v], transform=grid[(r, 0)].transAxes, ha="left", va="bottom",
                              color="w", fontsize=fs(9), path_effects=[pe.withStroke(linewidth=2.2, foreground="k")])
    for j, f in enumerate(fields):                        # the column titles + colour bars, once, over the top row
        if f == "rgb":
            ttl = " + ".join(o["chan"])
        else:
            lo, hi, lg, cmap, lab, unit = S[f]
            ttl = "$" + (r"\log\," if lg else "") + lab + "$" + (f" [${unit}$]" if unit else "")
            cb = fig.add_axes([j / nf + 0.03, img_top + 0.10 / H, 1.0 / nf - 0.06, 0.10 / H])
            sm = plt.cm.ScalarMappable(norm=plt.Normalize(lo, hi), cmap=cmap)
            cbar = fig.colorbar(sm, cax=cb, orientation="horizontal")
            cbar.ax.tick_params(colors="w", labelsize=fs(7), length=2, pad=1)
            cbar.outline.set_edgecolor("w")
        fig.text((j + 0.5) / nf, img_top + 0.47 / H, ttl, ha="center", va="bottom", color="w", fontsize=fs(9))
    a00, a0n = grid[(0, 0)], grid[(0, nf - 1)]
    if o["ruler_kpc"]:
        e = C[0]["ext"]
        x0, y0 = e[0] + 0.07 * (e[1] - e[0]), e[2] + 0.07 * (e[3] - e[2])
        if nv > 1:
            x0 = e[1] - 0.07 * (e[1] - e[0]) - float(o["ruler_kpc"])    # bottom-right: the view label is bottom-left
        a00.plot([x0, x0 + float(o["ruler_kpc"])], [y0, y0], color="w", lw=2.2)
        a00.text(x0 + 0.5 * float(o["ruler_kpc"]), y0 + 0.025 * (e[3] - e[2]), f"{o['ruler_kpc']:g} kpc", color="w",
                 ha="center", va="bottom", fontsize=fs(8), path_effects=[pe.withStroke(linewidth=2, foreground="k")])
    stamp = a00.text(0.03, 0.97, "", transform=a00.transAxes, ha="left", va="top", color="w", fontsize=fs(9),
                     path_effects=[pe.withStroke(linewidth=2.2, foreground="k")])
    evtxt = a0n.text(0.97, 0.97, "", transform=a0n.transAxes, ha="right", va="top", color="#ffd54f",
                     fontsize=fs(9.5), weight="bold", path_effects=[pe.withStroke(linewidth=2.2, foreground="k")])
    fig.text(0.5, 1.0 - 0.06 / H, (label or "") + f"   {RUN_NAME.get(box, box)}", ha="center", va="top", color="w",
             fontsize=fs(10))

    # the mergers: each named on the first drawn frame at or after it
    MG = frames.attrs.get("mergers") if o["mergers"] else None
    mtxt = [""] * len(C)
    if MG is not None and len(MG):
        tdraw = Fr["t"].to_numpy(float)
        for m in MG.itertuples():
            k = int(np.searchsorted(tdraw, float(m.t) - 1e-6))
            if k < len(C):
                mtxt[k] = (mtxt[k] + "  " if mtxt[k] else "") + f"{m.kind} merger 1:{1.0 / max(float(m.mu), 1e-3):.0f}"

    cursor = None
    if strip:
        axs = fig.add_axes([0.07, 0.45 / H, 0.86 - 0.05 * max(0, len(strip) - 2), float(o["strip_in"]) / H - 0.12 / H])
        axs.set_facecolor("k")
        cols = ["#9ecae1", "#fdae6b", "#a1d99b", "#bcbddc"]
        tt_all = frames["t"].to_numpy(float)
        tw = [axs] + [axs.twinx() for _ in strip[1:]]
        for k, (q, a) in enumerate(zip(strip, tw)):
            y = frames[q].to_numpy(float)
            a.plot(tt_all, y, "-", color=cols[k % 4], lw=1.6)
            a.plot(Fr["t"], Fr[q], "o", ms=2.2, color=cols[k % 4])
            a.set_ylabel(STRIP_LABELS.get(q, q), color=cols[k % 4], fontsize=fs(8))
            a.tick_params(colors="w", labelsize=fs(7)); a.tick_params(axis="y", colors=cols[k % 4])
            if k >= 2:
                a.spines["right"].set_position(("axes", 1.0 + 0.07 * (k - 1)))
            for s_ in a.spines.values():
                s_.set_edgecolor("0.5")
        ev = frames.attrs.get("events", {})
        for st in (o["events"] or ()):
            if st in ev:
                axs.axvline(ev[st], color="0.75", lw=0.9, ls="--")
                axs.text(ev[st], 1.02, STAGE_TITLE.get(st, st), transform=axs.get_xaxis_transform(), color="0.85",
                         ha="center", va="bottom", fontsize=fs(7))
        if MG is not None and len(MG):                   # filled = major, open = minor, along the bottom of the strip
            for kind, fc in (("major", "#ff7043"), ("minor", "none")):
                mm = MG[MG["kind"] == kind]
                if len(mm):
                    axs.plot(mm["t"], np.full(len(mm), 0.06), "^", transform=axs.get_xaxis_transform(), ms=fs(6),
                             mfc=fc, mec="#ff7043", mew=1.1, ls="none", clip_on=False)
        axs.set_xlabel("cosmic time [Gyr]" + (r"   ($\blacktriangle$ major,  $\triangle$ minor merger)"
                                              if MG is not None and len(MG) else ""), color="w", fontsize=fs(8))
        axs.set_xlim(np.nanmin(tt_all) - 0.05, np.nanmax(tt_all) + 0.05)
        cursor = axs.axvline(Fr["t"].iloc[0], color="w", lw=1.6)

    def _set(i):
        c = C[i]
        for (f, v), im in ims.items():
            if f == "rgb":
                im.set_data(c[f"rgb@{v}"])
                continue
            m = c[f"map_{f}@{v}"]
            lg = S[f][2]
            with np.errstate(divide="ignore", invalid="ignore"):
                d = np.log10(np.where(m > 0, m, np.nan)) if lg else np.where(np.isfinite(m), m, np.nan)
            if f == "vr":
                d = np.where(d != 0, d, np.nan)
            im.set_data(d)
        r = Fr.iloc[i]
        stamp.set_text(f"z = {r['z']:.2f}   t = {r['t']:.2f} Gyr\nsnap {int(r['esnap'])}")
        evtxt.set_text("\n".join(x for x in ("  ".join(STAGE_TITLE.get(e, e) for e in str(r["event"]).split("+") if e),
                                             mtxt[i]) if x))
        if cursor is not None:
            cursor.set_xdata([r["t"], r["t"]])
        return list(ims.values()) + [stamp, evtxt] + ([cursor] if cursor is not None else [])

    paths = []
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        if o["frames_png"]:
            fdir = os.path.join(outdir, f"{stem}_{box}_frames")
            os.makedirs(fdir, exist_ok=True)
            for i in range(len(C)):
                _set(i)
                fig.savefig(os.path.join(fdir, f"frame_{i:03d}.png"), dpi=o["dpi"], facecolor="k")
            paths.append(fdir)
        ani = FuncAnimation(fig, _set, frames=len(C), blit=False)
        for fmt in o["fmt"]:
            p = os.path.join(outdir, f"{stem}_{box}.{fmt}")
            if fmt == "gif":
                ani.save(p, writer=_gif_writer(o["fps"], o["gif_dither"]), dpi=o["dpi"],
                         savefig_kwargs=dict(facecolor="k"))
            elif fmt == "mp4":
                exe, tried = find_ffmpeg(o["ffmpeg"])
                if exe is None:
                    print("  mp4 skipped: no ffmpeg found; looked at " + ", ".join(tried)
                          + ' - set the view knob ffmpeg = "/path/to/ffmpeg"')
                    continue
                ani.save(p, writer=FFMpegWriter(fps=o["fps"], codec="h264", extra_args=_mp4_args(o["mp4_profile"])),
                         dpi=o["dpi"], savefig_kwargs=dict(facecolor="k"))
            else:
                raise ValueError(f"fmt {fmt!r}: gif | mp4")
            paths.append(p)
    _set(len(C) - 1)
    T = Fr.drop(columns=[c for c in ("stage",) if c in Fr.columns]).copy()
    for f in fields:
        if f == "rgb":
            continue
        for v in VW:
            m = [c[f"map_{f}@{v}"] for c in C]
            T[f"has_{f}" + (f"_{v}" if nv > 1 else "")] = [bool(np.isfinite(x).any() and np.nanmax(np.abs(x)) > 0)
                                                           for x in m]
    if "vr" in fields:
        T["vr_n_gas"] = [c.get(f"vr_n@{VW[0]}", 0) for c in C]
    T["merger"] = mtxt
    if outdir:
        T.to_csv(os.path.join(outdir, f"{stem}_{box}.csv"), index=False)
        paths.append(os.path.join(outdir, f"{stem}_{box}.csv"))
    if verbose:
        sc = ", ".join(f"{f} {S[f][0]:.2g}..{S[f][1]:.2g}" + (" (log)" if S[f][2] else "") for f in fields if f != "rgb")
        print(f"movie {label or ''}: {len(C)} frames x {' + '.join(VW)}, t = {Fr['t'].min():.2f}-{Fr['t'].max():.2f} Gyr "
              f"(z = {Fr['z'].max():.2f}-{Fr['z'].min():.2f}), {o['fps']} frames/s; one scale per field: {sc}"
              + (f"; {len(MG)} mergers marked" if MG is not None and len(MG) else ""))
        for p in paths:
            print(f"  -> {p}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return dict(paths=paths, table=T, scales=S, fig=fig)
