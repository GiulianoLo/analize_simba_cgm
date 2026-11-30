"""View V10: the feedback around the quenching event per side of a division, drawn (numbers:
:mod:`simbanator.histories.feedback`, the tracks :func:`simbanator.histories.division.division_fan`).

Per box, one figure: (a) the ladder of G3's critical points on the ``t - t_SFT`` clock per side; then one panel per
feedback quantity: the median galaxy of each side on the clock (thin, V2's fan) and the side-median value AT the
side-median critical points (markers joined in event order, Part 2d's "coupling at the critical points"); with
two sides named (``a``, ``b``) a strip under each panel marks the clock bins where they differ (Mann-Whitney). Then
one scorecard figure over the boxes (side a minus side b, bootstrap 16-84 %). Paper style: no titles, run names
in full, the numbers printed.
"""
import numpy as np

from ..histories import division as DV
from ..histories import feedback as FB
from .division import RUN_NAME, SIDE_COLORS

__all__ = ["EVENT_MARKER", "EVENT_LABEL", "FEEDBACK_LABEL", "draw_ladder", "draw_feedback_panel", "view_feedback"]

EVENT_MARKER = {"first": "|", "acc": "<", "ign": "*", "big": "D", "jet": "^", "sft": "s", "gate": "v", "x1": "X",
                "qt": "o", "anc": "P"}
EVENT_LABEL = {"first": "first", "acc": "accretion", "ign": "ignition", "big": r"$M_{\rm BH} > 10^{7.5}$",
               "jet": "jet criterion", "sft": "SFT", "gate": "gas gate", "x1": "X-ray on", "qt": "QT", "anc": "anchor"}
EVENT_PLAIN = dict(EVENT_LABEL, big="M_BH > 1e7.5")
FEEDBACK_LABEL = {
    "wjet": (r"$w_{\rm jet}$", (-0.03, 1.03)),
    "xcoup": (r"$x_{\rm coup} = w_{\rm jet}\,[f_{\rm gas} < {\rm gate}]$", (-0.03, 1.03)),
    "lfgas": (r"$\log\, M_{\rm gas}/M_\star$", None),
    "lfedd": (r"$\log f_{\rm Edd}$", None),
    "lmdot": (r"$\log \dot M_{\rm BH}$  [$M_\odot$ yr$^{-1}$]", None),
    "lmbh": (r"$\log M_{\rm BH}$  [$M_\odot$]", None),
}


def draw_ladder(ax, L, colors, xlim):
    """(a): per side and event the median delay (marker), 16-84 % (thick) and 5-95 % (thin)."""
    groups = list(dict.fromkeys(L["group"]))
    events = list(dict.fromkeys(L["event"]))
    off = np.linspace(-0.25, 0.25, len(groups)) if len(groups) > 1 else [0.0]
    for gi, v in enumerate(groups):
        for ki, ev in enumerate(events):
            r = L[(L["group"] == v) & (L["event"] == ev)].iloc[0]
            if not np.isfinite(r.p50):
                continue
            y = ki + off[gi]
            ax.plot([max(r.p5, xlim[0]), min(r.p95, xlim[1])], [y, y], "-", color=colors[v], lw=0.9, alpha=0.7)
            ax.plot([max(r.p16, xlim[0]), min(r.p84, xlim[1])], [y, y], "-", color=colors[v], lw=3.2,
                    solid_capstyle="butt")
            ax.plot(np.clip(r.p50, *xlim), y, EVENT_MARKER.get(ev, "o"), ms=12 if ev == "ign" else 8, color=colors[v],
                    mec="k", mew=0.6, zorder=5)
    ax.set_yticks(range(len(events)))
    ax.set_yticklabels([EVENT_LABEL.get(e, e) for e in events], fontsize=11)
    ax.set_ylim(len(events) + 1.7, -0.5)                   # room below the anchor row for the legend
    ax.axvline(0, color="k", lw=1.0)
    ax.set_xlim(*xlim)
    ax.grid(axis="y", lw=0.4, alpha=0.4)


def draw_feedback_panel(ax, fan, pts, colors, ylim=None, strip=None, bars=False):
    """One quantity: the side fans (thin, band where ``band``), the values at the critical points (markers joined)
    and the significance strip (``strip``: :func:`histories.feedback.clock_contrast`)."""
    for v in dict.fromkeys(fan["group"]):
        d = fan[fan["group"] == v]
        ax.plot(d["x"], d["y"], "-", color=colors[v], lw=1.3, alpha=0.6)
        ax.fill_between(d["x"], d["lo"], d["hi"], color=colors[v], alpha=0.10, lw=0)
        e = pts[(pts["group"] == v) & np.isfinite(pts["t"])].sort_values("t", kind="stable")   # joined in time order
        ax.plot(e["t"], e["y"], "-", color=colors[v], lw=2.4, zorder=5)
        for _, r in e.iterrows():
            ax.errorbar(r.t, r.y, yerr=[[r.y - r.lo], [r.hi - r.y]] if bars else None, fmt=EVENT_MARKER.get(r.event, "o"),
                        ms=11 if r.event == "ign" else 7.5, color=colors[v], mec="k", mew=0.6, elinewidth=1.0,
                        capsize=2, zorder=6)
    if strip is not None:
        for _, r in strip.iterrows():
            if np.isfinite(r.p) and r.p < 0.05:
                c = "k" if r.p < 1e-3 else ("0.5" if r.p < 0.01 else "0.8")
                ax.fill_between([r.lo, r.hi], 0.0, 0.035, color=c, lw=0, transform=ax.get_xaxis_transform())
    ax.axvline(0, color="k", lw=1.0)
    if ylim is not None:
        ax.set_ylim(*ylim)


def view_feedback(runs, label, a=None, b=None, quantities=("wjet", "xcoup", "lfgas", "lfedd"),
                  events=FB.V10_EVENTS, clock="sft", grid=None, xlim=(-2.5, 2.5), order=None, names=None, colors=None,
                  windows=FB.SCORE_WINDOWS, columns=FB.SCORE_COLUMNS, mean_quantities=FB.MEAN_QUANTITIES, bars=False,
                  outdir=None, stem="feedback", show=True, verbose=True, **kw):
    """View V10 for every box in ``runs`` -> dict(tables=..., figs=...).

    ``runs``: ``{box: (F, R)}`` from :func:`histories.branch_pass` with ``quantities=TRACKED + FEEDBACK`` and
    ``epochs`` covering ``events`` (V10_EVENTS). ``label``: the division, a column of every ``F`` (D4). ``a`` / ``b``:
    two sides to contrast (the strip and the scorecard; None = no contrast). ``grid``: the fan clock (default
    ``-2.5..2.5`` in 0.25 Gyr, Part 2d's). ``mean_quantities``: drawn as the side MEAN (fan and markers; the 0/1-like
    w_jet and x_coup), the rest as the median. ``bars``: the 16-84 % galaxy spread on the event markers. ``kw``: :data:`histories.feedback.V10_DEFAULTS` (+ V2's fan knobs).
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from .figures import save_figure
    o = {**FB.V10_DEFAULTS, **{k: v for k, v in kw.items() if k in FB.V10_DEFAULTS}}
    grid = np.arange(-2.5, 2.51, 0.25) if grid is None else np.asarray(grid, float)
    T = {"ladder": {}, "fan": {}, "points": {}, "strip": {}, "score": {}}
    figs = {}

    def _save(fig, name):
        figs[name] = fig
        if outdir is not None:
            save_figure(fig, name, outdir=outdir, verbose=verbose)
        if show:
            plt.show()

    for box, (F, R) in runs.items():
        run = RUN_NAME.get(box, box)
        sides = DV.split_groups(DV._rows(F, True), label, order, names)
        cl = {v: (colors or {}).get(v, SIDE_COLORS[i % len(SIDE_COLORS)]) for i, (v, _, _) in enumerate(sides)}
        L = T["ladder"][box] = FB.event_ladder(F, label, events, clock, order=order, names=names)
        nq = len(quantities)
        fig, axs = plt.subplots(1, nq + 1, figsize=(4.2 * (nq + 1), 4.6), squeeze=False, constrained_layout=True)
        draw_ladder(axs[0, 0], L, cl, xlim)
        axs[0, 0].set_xlabel(rf"$t - t_{{\rm {clock.upper()}}}$ [Gyr]", fontsize=12)
        for j, q in enumerate(quantities):
            ax = axs[0, j + 1]
            st_ = "mean" if q in mean_quantities else "median"
            fan = DV.division_fan(F, R, label, q=q, clock=clock, grid=grid, order=order, names=names,
                                  nmin=o["nmin"], nboot=o["nboot"], stat=st_)
            pts = FB.event_track(F, label, q, events, clock, order=order, names=names, nmin=o["nmin"], stat=st_)
            st = FB.clock_contrast(F, R, label, a, b, q, clock, nmin=o["nmin"]) if a is not None else None
            T["fan"][(box, q)], T["points"][(box, q)] = fan, pts
            if st is not None:
                T["strip"][(box, q)] = st
            lab, yl = FEEDBACK_LABEL.get(q, (q, None))
            draw_feedback_panel(ax, fan, pts, cl, yl, st, bars=bars)
            ax.set_xlim(*xlim)
            ax.set_ylabel(("mean " if st_ == "mean" else "") + lab, fontsize=12)
            ax.set_xlabel(rf"$t - t_{{\rm {clock.upper()}}}$ [Gyr]", fontsize=12)
        axs[0, 0].legend(handles=[Line2D([], [], color=cl[v], lw=3, label=f"{nm} ({int(m.sum())})") for v, m, nm in sides],
                         frameon=False, fontsize=9.5, loc="lower left", title=run, title_fontsize=10)
        if verbose:
            print(f"V10 {run}: delays t_event - t_{clock.upper()} [Gyr], median [16, 84] (defined % | before %):")
            print(f"  {'event':>14s}  " + " | ".join(f"{nm[:22]:>30s}" for _, _, nm in sides))
            for ev in events:
                cells = []
                for v, _, _ in sides:
                    r = L[(L.group == v) & (L.event == ev)].iloc[0]
                    cells.append(f"{r.p50:+5.2f} [{r.p16:+5.2f},{r.p84:+5.2f}] ({100 * r.defined:3.0f}|{100 * r.before:3.0f})"
                                 if np.isfinite(r.p50) else f"{'-':>30s}")
                print(f"  {EVENT_PLAIN.get(ev, ev):>14s}  " + " | ".join(f"{c:>30s}" for c in cells))
        _save(fig, f"{stem}_{box}")
        if a is not None:
            T["score"][box] = FB.side_contrasts(F, R, label, a, b, windows, columns, clock, **o)

    if a is not None and T["score"]:
        S = pd.concat([d.assign(box=bx) for bx, d in T["score"].items()], ignore_index=True)
        mets = list(dict.fromkeys(S["metric"]))
        boxes = list(T["score"])
        fig, axs = plt.subplots(1, len(mets), figsize=(2.9 * len(mets), 0.55 * len(boxes) + 1.6), squeeze=False,
                                sharey=True, constrained_layout=True)
        yp = np.arange(len(boxes))[::-1]
        for j, mt in enumerate(mets):
            ax = axs[0, j]
            for y, bx in zip(yp, boxes):
                r = S[(S.box == bx) & (S.metric == mt)].iloc[0]
                ax.plot([r.lo, r.hi], [y, y], "-", color="0.3", lw=2)
                ax.plot(r["diff"], y, "o", color="0.3", mec="k", ms=7)
            ax.axvline(0, color="k", lw=0.8, ls=":")
            ax.set_xlabel(mt, fontsize=10.5)
            ax.set_yticks(yp)
            ax.set_yticklabels([RUN_NAME.get(bx, bx) for bx in boxes], fontsize=10.5)
        if verbose:
            an = dict((v, nm) for v, _, nm in DV.split_groups(DV._rows(next(iter(runs.values()))[0], True), label, order, names))
            print(f"V10 scorecard: {an.get(a, a)} minus {an.get(b, b)}, median difference [bootstrap 16, 84]:")
            print(S.pivot(index="metric", columns="box", values="diff").reindex(mets).round(3).to_string())
        T["score_all"] = S
        _save(fig, f"{stem}_score")
    return dict(tables=T, figs=figs)
