"""View V8: the quenched tracks on the K-S plane, split into columns and binned into lines (numbers:
:mod:`simbanator.particles.resolved`, the V8 section).

paper_figures_quenched_m25 Part 3 (the A_V test: the mass-limited quenched galaxies binned by their anchor A_V,
one column per class), with paper_xray Section 2 (a column below ``split_min`` galaxies drawn unsplit) and
Section 6 (no binning, the end-point regions against the observed galaxies) merged. The split is the caller's (D4):
``columns`` / ``lines`` are :func:`particles.resolved.label_map` dicts over the SAME galaxies; ``values`` (e.g. the
anchor A_V of :func:`photometry.attenuation.anchor_av`) makes the lines itself (:func:`particles.resolved.value_bins`)
and adds its ECDF row.

Deviations from Part 3: the stage markers are V3's (SFT square, QT diamond, end circle; Part 3: triangle, square,
circle); the legend and the caption are printed / drawn compactly (paper style: no titles, the run name in full);
the region counts of Section 6 are printed, not written in the panels.
"""
import numpy as np

from ..particles import resolved as RV
from .division import RUN_NAME, SIDE_COLORS
from .resolved import STAGE_MARKER, STAGE_LABEL, OBS_COLOR, OBS_EDGE

__all__ = ["LINE_COLORS", "draw_ks_tracks", "draw_value_ecdf", "view_ks_plane"]

LINE_COLORS = ("#2c7bb6", "#fdae61", "#d7191c", "#7b3294")
"""Part 3's AV_COLORS: the colour of each value bin, low to high."""

SF_CLOUD = "0.6"


def draw_ks_tracks(ax, Q, keys, color, stages=RV.V8_STAGES, individual=True, nmin=4):
    """The quenched tracks of the galaxies ``keys`` (rows of :func:`particles.resolved.ks_table`, Q, in ``stages``):
    every galaxy's own track thin (``individual``), the stage-median track thick (open marker + arrow = an upper
    limit, :func:`plotting.figures.draw_median_track`). Returns the medians."""
    from .figures import draw_median_track
    T = Q[Q["key"].isin(set(keys))]
    if individual:
        rank = {s: i for i, s in enumerate(stages)}
        for _, d in T.groupby("gkey", sort=True):
            d = d.iloc[np.argsort([rank[s] for s in d["stage"]], kind="stable")]
            x, y = d["x"].to_numpy(float), d["y"].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 2:
                ax.plot(x[ok], y[ok], "-", color=color, lw=0.7, alpha=0.35, zorder=3)
    if not len(keys):
        return []
    return draw_median_track(ax, T, color, list(stages), STAGE_MARKER, ("end", "anchor"), xcol="x", ycol="y", nmin=nmin,
                             ul_col="ul")


def draw_value_ecdf(ax, v, color, label, sf=None, edges=None, line_colors=LINE_COLORS, nmin=4, xlabel=None,
                    log=True):
    """The ECDF of ``v`` (median marked), the star-forming controls ``sf`` dashed, the bin ``edges`` dotted with the
    bins shaded in their line colours."""
    from .. import stats
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v):
        x, F = stats.ecdf(v)
        ax.step(np.r_[x[0], x], np.r_[0, F], where="post", color=color, lw=2.0, zorder=4, label=f"{label} (N={len(v)})")
        ax.plot([np.median(v)], [0.5], marker="|", ms=12, mew=2.0, color=color, zorder=5)
    sv = np.asarray(sf if sf is not None else [], float)
    sv = sv[np.isfinite(sv)]
    if len(sv) >= nmin:
        xs, Fs = stats.ecdf(sv)
        ax.step(np.r_[xs[0], xs], np.r_[0, Fs], where="post", color="0.5", lw=1.2, ls="--", zorder=3,
                label=f"star-forming controls (N={len(sv)})")
    return v, sv


def view_ks_plane(K, columns, lines=None, values=None, edges=None, nbins=3, value_label=r"$A_V$ at the anchor [mag]",
                  value_log=True, column_order=None, column_names=None, column_colors=None, line_order=None,
                  line_names=None, line_colors=None, all_column=True, all_name="all", split_min=None, rows=None,
                  stages=RV.V8_STAGES, sf_mass=None, rel="B08", faint=("K98",), tdep=(0.1, 1.0, 10.0),
                  obs="almac11/ks_table.csv", obs_alpha=0.35, individual=True, regions=False, ref=None,
                  xlim=(-0.5, 3.6), ylim=(-4.6, 1.1), box="cis25", stem="ks_plane", outdir=None, show=True,
                  verbose=True, **kw):
    """View V8: the quenched K-S tracks of ``K`` (:func:`particles.resolved.ks_table`) in one panel column per value
    of ``columns`` (+ a first column pooling them, ``all_column``), one track per line -> dict(tables, figs).

    ``lines``: a label map of the line of every galaxy; or ``values`` ({key: value} over the galaxies AND the
    star-forming controls) binned by ``edges`` (None = ``nbins`` quantiles of the sample: the same edges in every
    column), which also draws the ECDF row. Neither = one track per column in the column colour (Section 6).
    ``split_min``: a column with fewer galaxies is drawn unsplit (Section 2). ``rows``: [(z_lo, z_hi, name)] of
    anchor redshift (None = one row). ``sf_mass``: (lo, hi) of the star-forming cloud (None = every control).
    ``obs``: the ALMA-C11 K-S table (data file; None = none), drawn at ``obs_alpha``. ``regions``: print where each
    column's tracks end w.r.t. ``rel`` (the K-S notebook's rule) next to the observed galaxies. ``ref``: the
    column the others are tested against (None = every pair). ``kw``: :data:`particles.resolved.V8_DEFAULTS`.

    Tables: ``sample`` (one row per galaxy: column, line, value), ``edges``, ``medians``
    (:func:`particles.resolved.ks_stage_medians`), ``tests``, ``regions``.
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from .figures import panel_grid, equalise_rows, save_figure, quiet_legend
    from ..obs import draw_ks_relations, overlay_ks_observations, relation
    from ..particles.ks import ks_region
    from ..io.paths import data_file
    o = dict(RV.V8_DEFAULTS, **{k: v for k, v in kw.items() if k in RV.V8_DEFAULTS})
    T, F = {}, {}
    run = RUN_NAME.get(box, box)

    def _save(fig, name):
        F[name] = fig
        if outdir is not None:
            save_figure(fig, name, outdir=outdir, verbose=verbose)
        if show:
            plt.show()

    if lines is None and values is not None:
        lines, edges = RV.value_bins(values, list(columns), edges, nbins)
    if lines is not None:
        columns = {k: c for k, c in columns.items() if k in lines}     # a galaxy needs a line to be drawn
    T["edges"] = edges
    cv = ([None] if all_column else []) + RV._column_order(columns, column_order)
    lv = [] if lines is None else [v for v, _ in RV.group_order(lines, line_order)]
    cname = {c: all_name if c is None else (column_names or {}).get(c, str(c)) for c in cv}
    ccol = {c: "0.3" if c is None else (column_colors or {}).get(c, SIDE_COLORS[i % len(SIDE_COLORS)])
            for i, c in enumerate(cv)}
    if edges is not None and line_names is None:
        e = np.asarray(edges, float)
        line_names = {0: rf"$\leq {e[0]:.2f}$", len(e): rf"$> {e[-1]:.2f}$",
                      **{k: rf"${e[k - 1]:.2f}$-${e[k]:.2f}$" for k in range(1, len(e))}}
    lname = {l_: (line_names or {}).get(l_, str(l_)) for l_ in lv}
    lcol = {l_: (line_colors or {}).get(l_, LINE_COLORS[i % len(LINE_COLORS)]) for i, l_ in enumerate(lv)}
    az = dict(zip(K["key"], K["anchor_z"].astype(float)))
    lm = dict(zip(K["key"], K["log_mstar_anchor"].astype(float)))
    T["sample"] = pd.DataFrame([dict(snap=k[0], gal_id=k[1], column=c, line=None if lines is None else lines[k],
                                     value=np.nan if values is None else values.get(k, np.nan),
                                     anchor_z=az.get(k, np.nan), log_mstar=lm.get(k, np.nan)) for k, c in columns.items()])
    T["medians"] = M = RV.ks_stage_medians(K, columns, lines, stages=stages, column_order=column_order,
                                           line_order=line_order, all_column=all_column, split_min=split_min,
                                           rows=rows, **o)
    Q = K[(K["pop"] == "Q") & K["stage"].isin(stages)]
    SF = K[K["pop"] == "SF"]
    if sf_mass is not None:
        sm = SF["log_mstar_anchor"].to_numpy(float)
        SF = SF[(sm > sf_mass[0]) & (sm < sf_mass[1])]
    OBS = None
    if obs is not None:
        OBS = pd.read_csv(data_file(obs) if isinstance(obs, str) else obs)
        OBS = OBS[OBS["co_det"].astype(bool) & np.isfinite(OBS["logSigmaH2"])].reset_index(drop=True)

    # ── the figure: one K-S row per redshift row, + the value ECDF row ──
    zrows = rows or [(-np.inf, np.inf, None)]
    ecdf = values is not None and lines is not None
    fig, axs = panel_grid(len(zrows) + int(ecdf), [""] * len(cv), height=4.6, width=4.9)
    for i, (zlo, zhi, zname) in enumerate(zrows):
        S_ = SF[(SF["anchor_z"].astype(float) > zlo) & (SF["anchor_z"].astype(float) <= zhi)]
        for j, c in enumerate(cv):
            ax = axs[i, j]
            ax.scatter(S_["x"], S_["y"], s=7, c=SF_CLOUD, alpha=0.3, lw=0, zorder=2)
            n_col = len(RV.ks_panel_keys(columns, lines, c, None, (zlo, zhi), az))
            split = lines is not None and (c is None or split_min is None or n_col >= split_min)
            hs = []
            for l_ in (lv if split else [None]):
                ks = RV.ks_panel_keys(columns, lines, c, l_, (zlo, zhi), az)
                col = lcol[l_] if l_ is not None else ccol[c]
                draw_ks_tracks(ax, Q, ks, col, stages=stages, individual=individual, nmin=o["nmin"])
                hs.append((Line2D([], [], color=col, lw=2.2, marker="o", mec="k", ms=6),
                           f"{lname[l_] if l_ is not None else ('all, unsplit' if lines is not None else cname[c])}  (N={len(ks)})"))
            draw_ks_relations(ax, xlim, reference=(rel,), faint=tuple(faint), tdep_lines_gyr=tdep)
            if OBS is not None:
                overlay_ks_observations(ax, OBS, ylim, color=OBS_COLOR, edge=OBS_EDGE, alpha=obs_alpha)
            ax.set_xlim(*xlim); ax.set_ylim(*ylim)
            ax.set_xlabel(r"$\log\,\Sigma_{\rm H_2}$ [M$_\odot$ pc$^{-2}$]", fontsize=12)
            if j == 0:
                ax.set_ylabel(r"$\log\,\Sigma_{\rm SFR}$ [M$_\odot$ yr$^{-1}$ kpc$^{-2}$]", fontsize=12)
            ax.legend([h for h, _ in hs], [l for _, l in hs], loc="lower right", frameon=False, fontsize=8.5,
                      handlelength=1.8)
            if i == 0:
                ax.text(0.0, 1.02, f"{cname[c]} (N={n_col})" + (f", {zname}" if zname else ""), transform=ax.transAxes,
                        ha="left", va="bottom", fontsize=11, color="0.2")
            elif zname:
                ax.text(0.0, 1.02, zname, transform=ax.transAxes, ha="left", va="bottom", fontsize=10, color="0.3")
    if ecdf:
        vsf = [values.get(k, np.nan) for k in SF["key"]]
        allv = np.array([values.get(k, np.nan) for k in columns], float)
        allv = allv[np.isfinite(allv)]
        vsf_f = np.asarray(vsf, float)[np.isfinite(vsf)]
        pos = allv[allv > 0]
        xlo = max(1e-3, 0.5 * pos.min()) if (value_log and len(pos)) else (allv.min() if len(allv) else 0.0)
        xhi = 1.5 * max(allv.max() if len(allv) else 0.0, vsf_f.max() if len(vsf_f) else 0.0)
        e = np.asarray(edges, float)
        for j, c in enumerate(cv):
            ax = axs[-1, j]
            v = [values.get(k, np.nan) for k, x in columns.items() if c is None or x == c]
            draw_value_ecdf(ax, v, ccol[c] if c is not None else "k", cname[c], sf=vsf, nmin=o["nmin"])
            for x_ in e:
                ax.axvline(x_, color="0.4", lw=0.8, ls=":")
            for k, l_ in enumerate(lv):
                ax.axvspan(e[k - 1] if k else xlo, e[k] if k < len(e) else xhi, color=lcol[l_], alpha=0.08, lw=0, zorder=0)
            if value_log:
                ax.set_xscale("log")
            ax.set_xlim(xlo, xhi)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel(value_label, fontsize=12)
            if j == 0:
                ax.set_ylabel("cumulative fraction", fontsize=12)
            quiet_legend(ax, loc="lower right")
    items = [(Line2D([], [], marker=STAGE_MARKER.get(st, "o"), ls="", ms=8, mfc="0.4",
                     mec="k" if st in ("end", "anchor") else "none"), STAGE_LABEL.get(st, st)) for st in stages]
    items += [(Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec="0.4", mew=1.4), "upper limit (SFR = 0 at the floor)"),
              (Line2D([], [], marker="o", ls="", ms=5, mfc=SF_CLOUD, mec="none"), "star-forming controls"),
              (Line2D([], [], color=relation(rel)["color"], lw=1.4, ls=relation(rel)["ls"]), relation(rel)["label"])]
    if OBS is not None:
        items.append((Line2D([], [], marker="o", ls="", ms=8, mfc=OBS_COLOR, mec=OBS_EDGE), r"ALMA-C11, $z\approx0.4$"))
    fig.legend([h for h, _ in items], [l for _, l in items], loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=len(items), frameon=False, fontsize=10)
    fig.text(0.0, 1.0, run, fontsize=12, color="0.2", ha="left", va="bottom")
    equalise_rows(fig, axs, frame=all_column)
    _save(fig, f"{stem}_{box}")

    # ── the numbers ──
    if values is not None:
        T["tests"] = RV.column_tests(values, columns, ref=ref, column_order=column_order, nmin=o["nmin"])
    if regions:
        parts = []
        if all_column:
            parts.append(RV.ks_regions(K, {k: "_all" for k in columns}, rel=rel, censored="floor",
                                       names={"_all": all_name}).assign(group=None))
        parts.append(RV.ks_regions(K, columns, rel=rel, order=RV._column_order(columns, column_order), names=cname,
                                   censored="floor"))
        R = pd.concat(parts, ignore_index=True)
        if OBS is not None:
            ro, _ = ks_region(OBS["logSigmaH2"].to_numpy(float), OBS["logSigmaSFR"].to_numpy(float), np.zeros(len(OBS), bool), ref=rel)
            R = pd.concat([R, pd.DataFrame([dict(group="obs", name="ALMA-C11", n=len(OBS), below=int((ro == "below").sum()),
                                                 within=int((ro == "within").sum()), above=int((ro == "above").sum()),
                                                 censored=int((ro == "undef").sum()))])], ignore_index=True)
        T["regions"] = R
    if verbose:
        S = T["sample"]
        print(f"V8 {run}: {len(S)} quenched galaxies with a track in {len(cv) - int(all_column)} columns"
              + (f", {len(lv)} lines" if lv else "") + (f" (value bins: edges {np.round(np.asarray(edges, float), 3)})"
                                                         if edges is not None else ""))
        if lv:
            print(f"    {'column':>14s} " + " ".join(f"{str(lname[l_]).replace('$', '')[:12]:>12s}" for l_ in lv)
                  + f" {'N':>4s}" + (f" {'med value':>9s}" if values is not None else "") + f" {'med logM*':>9s}")
            for c in cv:
                d = S if c is None else S[S["column"] == c]
                print(f"    {cname[c][:14]:>14s} " + " ".join(f"{int((d['line'] == l_).sum()):12d}" for l_ in lv)
                      + f" {len(d):4d}" + (f" {np.nanmedian(d['value']):9.3f}" if values is not None else "")
                      + f" {np.nanmedian(d['log_mstar']):9.2f}")
            print("    per line, all columns: median log M* " + ", ".join(
                f"{np.nanmedian(S.loc[S['line'] == l_, 'log_mstar']):.2f}" for l_ in lv) + "; median anchor z " + ", ".join(
                f"{np.nanmedian(S.loc[S['line'] == l_, 'anchor_z']):.2f}" for l_ in lv) + " (the mass / epoch confound per bin)")
        for _, r in T.get("tests", pd.DataFrame()).iterrows():
            print(f"    values, {cname.get(r['a'], r['a'])} vs {cname.get(r['b'], r['b'])}: KS p = {r['p_ks']:.2g}, "
                  f"Mann-Whitney p = {r['p_mw']:.2g} (medians {r['med_a']:.3f} / {r['med_b']:.3f}, N = {r['n_a']} / {r['n_b']})")
        print(f"    stage medians over the uncensored galaxies (>= {o['nmin']}; else the all-rows median with SFR = 0 at "
              "the one-particle floor = an upper limit, open marker); log Sigma_SFR per stage:")
        P = M.assign(val=np.where(np.isfinite(M["y"]), M["y"], M["y_all"]),
                     column=[cname.get(c, c) for c in M["column"]], line=[lname.get(l_, "all") for l_ in M["line"]])
        print(P.pivot_table(index=["z_row", "column", "line"], columns="stage", values="val", aggfunc="first", sort=False)
              .reindex(columns=list(stages)).round(2).to_string())
        if regions:
            print(f"    track ends w.r.t. {relation(rel)['label']} +- {float(relation(rel)['sig']):g} dex (a censored SFR "
                  "counts as below when its floor is already below the band, else censored):")
            for _, r in T["regions"].iterrows():
                tot = max(r["below"] + r["within"] + r["above"], 1)
                print(f"      {str(r['name']):>14s} N={r['n']:4d}  below {r['below']:4d}  on {r['within']:4d}  above {r['above']:4d}"
                      f"  censored {r['censored']:4d}   below {100 * r['below'] / tot:3.0f} %")
            if OBS is not None:
                print(f"      ({int(OBS['sigma_is_ll'].astype(bool).sum())} of the {len(OBS)} observed galaxies are unresolved:"
                      " both Sigma lower limits along a slope-1 arrow)")
    return dict(tables=T, figs=F)
