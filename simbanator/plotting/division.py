"""View V2: the division picture, drawn (the numbers come from :mod:`simbanator.histories.division`).

:func:`view_division` is the one call a notebook makes: Fig 1 (one column per box: the fan on the quenching clock
and the quantity against the division's own axis), then Fig 2 (the sides at the critical points and the walked
dust-gas plane) and Fig 3 (the rejuvenation test) for each box in ``detail``. Paper style (no titles, the run
names in full, the diagnostics printed, not written in the panels). The pieces (``draw_*``) take an axis and a
table, so a notebook can rearrange them.
"""
import numpy as np

from ..histories import division as DV

__all__ = ["RUN_NAME", "QLABEL", "EPOCH_LABEL", "EPOCH_MARKER", "SIDE_COLORS", "draw_fan", "draw_axis_profile",
           "draw_event_points", "draw_plane_walk", "draw_rejuvenation", "view_division"]

RUN_NAME = {"cis100": "m100n1024", "cis50": "m50n512", "cis50nox": "m50n512 (no X-ray)", "cis25": "m25n512"}
"""The full run name of each box key, for the panels."""

QLABEL = {
    "ldh2": r"$\log\, M_{\rm dust}/1.36\,M_{\rm H_2}$",
    "lfd": r"$\log\, M_{\rm dust}/M_\star$",
    "ldg": r"$\log\, M_{\rm dust}/M_{\rm gas}$",
    "ldtm": r"$\log\, M_{\rm dust}/M_{\rm metals}$",
    "lsig_h2": r"$\log\, \Sigma_{\rm H_2}$  [$M_\odot$ kpc$^{-2}$]",
    "lsig_dust": r"$\log\, \Sigma_{\rm dust}$  [$M_\odot$ kpc$^{-2}$]",
    "lsig_sfr": r"$\log\, \Sigma_{\rm SFR}$  [$M_\odot$ yr$^{-1}$ kpc$^{-2}$]",
    "lsig_gas": r"$\log\, \Sigma_{\rm gas}$  [$M_\odot$ kpc$^{-2}$]",
    "kz": r"$(\kappa_{\rm gas} - 1/3)\,/\,s_{\rm iso}(N_{\rm gas})$",
    "kz_cat": r"$(\kappa_{\rm gas} - 1/3)\,/\,s_{\rm iso}(N_{\rm gas})$",
    "kappa_gas": r"$\kappa_{\rm rot}$(gas)",
    "comp": r"$-\log\, R_{50,\rm gas}/R_{50,\star}$",
    "lms": r"$\log\, M_\star$",
    "lssfr": r"$\log$ sSFR  [yr$^{-1}$]",
    "ltauq": r"$\log\, \tau_q / t_{\rm QT}$",
}
"""Axis labels of the quantities the view draws (``<q>_<event>`` columns use the label of ``q``)."""

EPOCH_LABEL = {"ign": "ignition", "jet": "jet", "x1": "X-ray", "sft": "SFT", "qt": "QT", "anc": "anchor"}
EPOCH_MARKER = {"ign": "^", "jet": "v", "x1": "P", "sft": "s", "qt": "D", "anc": "o"}
SIDE_COLORS = ("#b2182b", "#2166ac", "#4d9221", "#762a83", "#e08214")
"""Part 6's KCLS colours (selected = red, the rest = blue), then more for labels with more sides."""


def _qlab(c):
    base = c.rsplit("_", 1)[0] if c.rsplit("_", 1)[-1] in DV.EVENTS else c
    return QLABEL.get(c, QLABEL.get(base, c))


def _colors(groups, colors=None):
    colors = colors or {}
    return {v: colors.get(v, SIDE_COLORS[i % len(SIDE_COLORS)]) for i, v in enumerate(groups)}


def draw_fan(ax, fan, colors=None, clock="qt"):
    """Fig 1 (a) from :func:`division.division_fan`: one median curve + band per side, the event at x = 0."""
    groups = list(dict.fromkeys(fan["group"]))
    col = _colors(groups, colors)
    for v in groups:
        d = fan[fan["group"] == v]
        ax.fill_between(d["x"], d["lo"], d["hi"], color=col[v], alpha=0.18, lw=0, zorder=3)
        ax.plot(d["x"], d["y"], "-", color=col[v], lw=2.8, zorder=4, label=f"{d['name'].iloc[0]}  ({d['n_gal'].iloc[0]})")
    ax.axvline(0, color="k", lw=1.4, ls=":")
    ax.set_xlabel(rf"$t - t_{{\rm {EPOCH_LABEL.get(clock, clock)}}}$   [Gyr]")
    ax.grid(alpha=0.22, lw=0.5)


def draw_axis_profile(ax, prof, cut=None, clip=None, colors=None):
    """Fig 1 (b) from :func:`division.axis_profile`: one binned line per side, the division's cut vertical."""
    sides = list(dict.fromkeys(prof["side"]))
    col = {s: (colors or {}).get(s, SIDE_COLORS[i % len(SIDE_COLORS)] if len(sides) > 1 else "k")
           for i, s in enumerate(sides)}
    for s in sides:
        d = prof[prof["side"] == s]
        ax.errorbar(d["x"], d["y"], yerr=d["err"], marker="o", ms=6.5, lw=2.2, capsize=3, color=col[s],
                    label=f"{s}  ({d['n_side'].iloc[0]})")
    if cut is not None:
        ax.axvline(cut, color="k", lw=1.6, ls="--")
    if clip is not None:
        ax.set_xlim(*clip)
    ax.grid(alpha=0.22, lw=0.5)


def draw_event_points(ax, pts, q, colors=None):
    """Fig 2 (a) / (b) from :func:`division.event_points`: quantity ``q`` at each critical point, per side."""
    d0 = pts[pts["q"] == q]
    eps = list(dict.fromkeys(d0["epoch"]))
    groups = list(dict.fromkeys(d0["group"]))
    col = _colors(groups, colors)
    off = np.linspace(-0.09, 0.09, len(groups)) if len(groups) > 1 else [0.0]
    for k, v in enumerate(groups):
        d = d0[d0["group"] == v].set_index("epoch").reindex(eps)
        ax.errorbar(np.arange(len(eps)) + off[k], d["y"], yerr=d["err"], ls="none", marker="o", ms=8, capsize=3.5,
                    lw=2.0, color=col[v], label=str(d["name"].dropna().iloc[0]) if d["name"].notna().any() else str(v))
    ax.set_xticks(range(len(eps)))
    ax.set_xticklabels([EPOCH_LABEL.get(e, e) for e in eps])
    ax.set_xlim(-0.5, len(eps) - 0.5)
    if "qt" in eps:
        ax.axvline(eps.index("qt"), color="k", lw=1.2, ls=":")
    ax.set_ylabel(_qlab(q))
    ax.grid(alpha=0.22, lw=0.5, axis="y")
    ax.margins(y=0.14)


def draw_plane_walk(ax, F, walk, x, y, label, scatter_epochs=DV.STAGE_EPOCHS, colors=None, unique=True):
    """Fig 2 (c) from :func:`division.plane_walk`: every critical point of every galaxy as a faint scatter, the
    two walked tracks over it (common bins only, marker size shrinking with time, arrows forward), and the line
    of constant dust-to-gas through the tracks. Returns the number of scatter points per side."""
    F = F[F["uniq"].to_numpy(bool)] if (unique and "uniq" in F) else F
    groups = list(dict.fromkeys(walk["group"]))
    col = _colors(groups, colors)
    nsc = {}
    for v, m, _ in DV.split_groups(F, label, order=groups):
        xs = np.concatenate([F.loc[m, f"{x}_{e}"].to_numpy(float) for e in scatter_epochs if f"{x}_{e}" in F])
        ys = np.concatenate([F.loc[m, f"{y}_{e}"].to_numpy(float) for e in scatter_epochs if f"{y}_{e}" in F])
        ok = np.isfinite(xs) & np.isfinite(ys)
        nsc[v] = int(ok.sum())
        ax.scatter(xs[ok], ys[ok], s=12, color=col[v], alpha=0.30, lw=0, zorder=1, rasterized=True)
    W = walk[walk["common"]]
    if len(W):
        gx = np.linspace(W["x"].min() - 0.15, W["x"].max() + 0.15, 8)
        off = float(np.median(W["y"] - W["x"]))
        ax.plot(gx, gx + off, ls=(0, (5, 4)), color="0.72", lw=1.1, zorder=0)
    for v in groups:
        d = W[W["group"] == v].sort_values("bin")
        if not len(d):
            continue
        xx, yy = d["x"].to_numpy(), d["y"].to_numpy()
        ax.plot(xx, yy, "-", color=col[v], lw=2.2, alpha=0.9, zorder=3)
        ax.scatter(xx, yy, s=np.linspace(150, 45, len(xx)), color=col[v], edgecolor="k", lw=0.6, zorder=4,
                   label=f"{d['name'].iloc[0]}")
        for i in range(len(xx) - 1):
            ax.annotate("", xy=(xx[i + 1], yy[i + 1]), xytext=(xx[i], yy[i]), zorder=3,
                        arrowprops=dict(arrowstyle="-|>", color=col[v], lw=1.5, alpha=0.9))
    ax.set_xlabel(_qlab(x))
    ax.set_ylabel(_qlab(y))
    ax.grid(alpha=0.22, lw=0.5)
    return nsc


def draw_rejuvenation(axs, W, edges, x, y, colors=None):
    """Fig 3 from :func:`division.rejuvenation_walk`: one panel per sSFR bin, each side stepped through the critical
    points (arrow heads at the midpoints), ONE constant-dust-to-gas line shared by every panel."""
    groups = list(dict.fromkeys(W["group"]))
    col = _colors(groups, colors)
    ok = np.isfinite(W["x"]) & np.isfinite(W["y"])
    if ok.sum() >= 2:
        gx = np.linspace(W.loc[ok, "x"].min() - 0.35, W.loc[ok, "x"].max() + 0.35, 8)
        off = float(np.median(W.loc[ok, "y"] - W.loc[ok, "x"]))
    else:
        gx, off = np.linspace(0, 1, 8), 0.0
    pe = np.concatenate([[-np.inf], edges, [np.inf]])
    for k, ax in enumerate(axs):
        ax.plot(gx, gx + off, ls=(0, (5, 4)), color="0.72", lw=1.1, zorder=0)
        for gi, v in enumerate(groups):
            d = W[(W["panel"] == k) & (W["group"] == v) & np.isfinite(W["x"]) & np.isfinite(W["y"])]
            xx, yy = d["x"].to_numpy(), d["y"].to_numpy()
            if len(d) >= 2:
                ax.plot(xx, yy, "-", color=col[v], lw=2.2, alpha=0.85, zorder=4)
                for i in range(len(d) - 1):
                    ax.annotate("", xy=(0.5 * (xx[i] + xx[i + 1]), 0.5 * (yy[i] + yy[i + 1])), xytext=(xx[i], yy[i]),
                                zorder=5, arrowprops=dict(arrowstyle="-|>", color=col[v], lw=1.6, alpha=0.9,
                                                          mutation_scale=16, shrinkA=6, shrinkB=0))
            for (_, r) in d.iterrows():
                ax.errorbar(r["x"], r["y"], xerr=r["ex"], yerr=r["ey"], marker=EPOCH_MARKER.get(r["epoch"], "o"), ms=11,
                            color=col[v], mec="k", mew=0.7, capsize=3, lw=1.5, zorder=6)
        lo = "" if not np.isfinite(pe[k]) else f"{pe[k]:.2f} < "
        hi = "" if not np.isfinite(pe[k + 1]) else rf" $\leq$ {pe[k + 1]:.2f}"
        ax.text(0.97, 0.04, lo + r"$\log$ sSFR$_{\rm anchor}$" + hi, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=10)
        ax.set_xlabel(_qlab(x))
        ax.grid(alpha=0.22, lw=0.5)
    axs[0].set_ylabel(_qlab(y))


def view_division(runs, label, q="ldh2", clock="qt", axis=None, cut=None, by=None, clip=(-25.0, 25.0),
                  stage_quantities=("lsig_h2", "kz"), plane=("lsig_h2", "lsig_dust"), detail=None, order=None,
                  names=None, colors=None, outdir=None, stem="division", show=True, verbose=True, **kw):
    """View V2: the division picture for every box in ``runs`` -> dict(tables=..., figs=...).

    ``runs``: ``{box: (F, R)}`` from :func:`histories.branch_pass` run with ``quantities=V2_QUANTITIES``, in
    column order. ``label``: the division, a column of every ``F`` (D4: the caller merges it on). ``q``: the
    quantity of the fan (Fig 1 a) and of the axis panel (``<q>_anc``). ``axis`` / ``cut`` / ``by``: Fig 1 (b),
    the quantity against the division's own continuous column (e.g. ``"kz_cat"``, cut 5.0) with an optional
    second split (``("lms_anc", 10.5)`` or a column); ``axis=None`` draws Fig 1 with the fan row only.
    ``stage_quantities``: Fig 2 (a, b). ``plane``: the ``(x, y)`` of Fig 2 (c) and Fig 3 (``("lsig_h2",
    "lsig_sfr")`` = the K-S plane). ``detail``: the boxes Figs 2-3 are drawn for (default: every box).
    ``outdir``: save each figure there (``<stem>_boxes``, ``<stem>_split_<box>``, ``<stem>_ssfr_<box>``).
    ``kw``: :data:`division.V2_DEFAULTS`, ``grid`` (the fan clock), ``edges`` (Fig 2 c), ``sedges`` (Fig 3).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from .figures import save_figure

    o = {k: v for k, v in kw.items() if k in DV.V2_DEFAULTS}
    boxes = list(runs)
    detail = boxes if detail is None else [b for b in detail if b in runs]
    T = {"fan": {}, "profile": {}, "summary": {}, "points": {}, "walk": {}, "rejuv": {}}
    figs = {}

    def _save(fig, name):
        if outdir is not None:
            save_figure(fig, name, outdir=outdir, verbose=verbose)
        if show:
            plt.show()

    # ── FIG 1: one column per box ──
    nrow = 2 if axis is not None else 1
    fig, axs = plt.subplots(nrow, len(boxes), figsize=(5.5 * len(boxes), 4.6 * nrow), sharey="row", squeeze=False,
                            constrained_layout=True)
    for j, b in enumerate(boxes):
        F, R = runs[b]
        T["fan"][b] = fan = DV.division_fan(F, R, label, q=q, clock=clock, grid=kw.get("grid"), order=order,
                                           names=names, **o)
        draw_fan(axs[0, j], fan, colors, clock=clock)
        axs[0, j].text(0.97, 0.96, RUN_NAME.get(b, b), transform=axs[0, j].transAxes, ha="right", va="top", fontsize=12)
        if j == 0:
            axs[0, j].set_ylabel(_qlab(q))
            axs[0, j].legend(frameon=False, fontsize=10, loc="lower left")
        S = DV.division_summary(F, label, q=f"{q}_anc", axis=axis, by=by[0] if isinstance(by, tuple) else by,
                                order=order, names=names, nmin=o.get("nmin", 8))
        T["summary"][b] = S
        if axis is not None:
            T["profile"][b] = prof = DV.axis_profile(F, axis, q=f"{q}_anc", by=by, clip=clip, **o)
            draw_axis_profile(axs[1, j], prof, cut=cut, clip=clip)
            axs[1, j].set_xlabel(_qlab(axis))
            if j == 0:
                axs[1, j].set_ylabel("median " + _qlab(q))
                axs[1, j].legend(frameon=False, fontsize=10, loc="upper left")
        if verbose:
            sd = S["sides"]
            print(f"V2 {RUN_NAME.get(b, b):10s} {S['n_rows']:5d} galaxies:  " + ",  ".join(f"{s['name']} {s['n']}" for s in sd)
                  + f";  {q}_anc gap {S['gap']:+.2f} dex" + (f" ({sd[0]['median']:.2f} vs {sd[1]['median']:.2f})"
                                                             if len(sd) >= 2 else "")
                  + (f";  rho({axis}, {q}) {S['rho_axis']:+.2f}" if axis is not None else "")
                  + (f",  rho({by[0] if isinstance(by, tuple) else by}, {q}) {S['rho_by']:+.2f}"
                     if by is not None else ""))
    figs["boxes"] = fig
    _save(fig, f"{stem}_boxes")

    # ── FIGS 2-3, per box in `detail` ──
    x, y = plane
    for b in detail:
        F, R = runs[b]
        T["points"][b] = pts = DV.event_points(F, label, quantities=stage_quantities, order=order, names=names, **o)
        T["walk"][b] = walk = DV.plane_walk(F, R, label, x=x, y=y, clock=clock,
                                            edges=kw.get("edges", DV.TQT_EDGES), order=order, names=names, **o)
        fig = plt.figure(figsize=(14.6, 7.6), constrained_layout=True)
        gs = fig.add_gridspec(len(stage_quantities), 2, width_ratios=[1.0, 1.25])
        for p, sq in enumerate(stage_quantities):
            ax = fig.add_subplot(gs[p, 0])
            draw_event_points(ax, pts, sq, colors)
            if p == 0:
                ax.legend(frameon=False, fontsize=10, loc="best")
        ax = fig.add_subplot(gs[:, 1])
        nsc = draw_plane_walk(ax, F, walk, x, y, label, colors=colors)
        ax.text(0.97, 0.04, RUN_NAME.get(b, b), transform=ax.transAxes, ha="right", va="bottom", fontsize=12)
        figs[f"split_{b}"] = fig
        if verbose:
            Wc = walk[walk["common"]]
            print(f"V2 {RUN_NAME.get(b, b)} Fig 2 (c): {len(Wc) // max(1, Wc['group'].nunique())} common bins of "
                  f"t - t_{clock}; scatter points per side {nsc};  N galaxies per bin:")
            for v, d in Wc.groupby("group", sort=False):
                print(f"    {d['name'].iloc[0]:14s} " + "  ".join(f"{t:+.2f}: {n}" for t, n in zip(d["t_mid"], d["n"])))
        _save(fig, f"{stem}_split_{b}")

        W, ed, pan = DV.rejuvenation_walk(F, label, x=x, y=y, edges=kw.get("sedges"), order=order, names=names, **o)
        T["rejuv"][b] = (W, ed, pan)
        npan = len(ed) + 1
        fig, axs = plt.subplots(1, npan, figsize=(5.0 * npan, 5.0), sharex=True, sharey=True, constrained_layout=True)
        axs = np.atleast_1d(axs)
        draw_rejuvenation(axs, W, ed, x, y, colors)
        groups = list(dict.fromkeys(W["group"]))
        cl = _colors(groups, colors)
        h = [Line2D([], [], color=cl[v], lw=2.2, marker="o", ms=8, mec="k", mew=0.6,
                    label=str(W.loc[W["group"] == v, "name"].iloc[0])) for v in groups]
        h += [Line2D([], [], ls=(0, (5, 4)), color="0.72", lw=1.1, label="constant dust-to-gas")]
        axs[0].legend(handles=h, frameon=False, fontsize=9.5, loc="upper left")
        eps = list(dict.fromkeys(W["epoch"]))
        axs[-1].legend(handles=[Line2D([], [], ls="", marker=EPOCH_MARKER.get(e, "o"), ms=8, mfc="0.6", mec="k", mew=0.5,
                                       label=EPOCH_LABEL.get(e, e)) for e in eps],
                       frameon=False, fontsize=9, loc="upper left", ncol=1)
        figs[f"ssfr_{b}"] = fig
        if verbose:
            print(f"V2 {RUN_NAME.get(b, b)} Fig 3: sSFR panel edges {np.round(ed, 2).tolist()}; galaxies per panel "
                  f"{[int((pan == k).sum()) for k in range(npan)]} ({int((pan < 0).sum())} without an anchor sSFR); "
                  f"{y} - {x} of the median galaxy (= the log dust-to-gas for the default plane), N in brackets:")
            for k in range(npan):
                for v in groups:
                    d = W[(W["panel"] == k) & (W["group"] == v) & np.isfinite(W["x"]) & np.isfinite(W["y"])]
                    nm = W.loc[W["group"] == v, "name"].iloc[0]
                    print(f"    panel {chr(97 + k)}  {nm:14s}: " + (",  ".join(
                        f"{EPOCH_LABEL.get(r['epoch'], r['epoch'])} {r['y'] - r['x']:+.2f} ({r['n']})" for _, r in d.iterrows())
                        if len(d) else f"nothing above N = {o.get('nmin3', DV.V2_DEFAULTS['nmin3'])}"))
        _save(fig, f"{stem}_ssfr_{b}")
    return dict(tables=T, figs=figs)
