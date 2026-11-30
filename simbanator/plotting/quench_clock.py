"""View V11: the groups of a division followed on the quench clock, drawn (numbers:
:mod:`simbanator.histories.quench_clock`).

ks_tracks_quenched_m25 Part 5 + its presentation figures (5c = paper_figures Part 2). Per box, one figure per entry of
``figures``: rows = panels, columns = anchor-redshift ranges (all anchors first, thin frame), every row on common
limits so the columns compare. A panel is one of

- ``("clock", q)``          ``q`` on ``t - t_QT``: the median galaxy of each group, 16-84 % of the galaxies shaded; the
                            comparison sample (``controls``) as a grey dashed median + band (no clock: their anchor);
- ``("ecdf", spec)``        the ECDF of one value per galaxy (:func:`quench_clock.values_at`: ``"q@end"``,
                            ``"q@qt"``, ``"log:tau_q"``, an ``F`` column); ``q@...`` draws the controls' ``q`` dashed;
- ``("plane", x, y)``       the median track of each group in the ``(x, y)`` plane on the clock (dots every 0.5 Gyr), the
                            medians at SFT / QT / track end, every galaxy at its track end, the controls as grey dots;
- ``("composition", by)``   the fractions of the second label ``by`` inside each group (Part 5's AGN-class bars).

Paper style (no titles, the run names in full, the numbers printed). Part 5's region names, colours and order are
:data:`KS_REGIONS` (``names`` / ``colors`` / ``order`` of the call) for the K-S label.
"""
import numpy as np

from ..histories import quench_clock as QC
from ..histories import division as DV
from .division import RUN_NAME, SIDE_COLORS

__all__ = ["V11_FIGURES", "V11_LABEL", "KS_REGIONS", "prepare", "draw_clock", "draw_ecdf", "draw_plane",
           "draw_composition", "view_quench_clock"]

V11_LABEL = {
    "lfd": r"$\log\, M_{\rm dust}/M_\star$", "ldg": r"$\log\, M_{\rm dust}/M_{\rm gas}$",
    "age": "mass-weighted stellar age [Gyr]", "kappa_gas": r"$\kappa_{\rm rot}$ (gas)",
    "kappa_star": r"$\kappa_{\rm rot}$ (stars)", "bt_star": "B/T (stars)",
    "lfh2": r"$\log\, 1.36\,M_{\rm H_2}/M_\star$", "lr_gas": r"$\log\, R_{50,\rm gas}$ [kpc]",
    "comp": r"$-\log\, R_{50,\rm gas}/R_{50,\star}$", "lfedd": r"$\log f_{\rm Edd}$ (floor $10^{-5}$)",
    "lbhs": r"$\log\, M_{\rm BH}/M_\star$", "lms": r"$\log\, M_\star$", "lfgas": r"$\log\, M_{\rm gas}/M_\star$",
    "z_qt": r"$z_{\rm QT}$", "log:tau_q": r"$\log\, \tau_{\rm q}$ [Gyr]", "t_decline": r"$t_{\rm QT} - t_{\rm sSFR\,peak}$ [Gyr]",
    "dt_end": r"$t_{\rm end} - t_{\rm QT}$ [Gyr]",
}
"""Axis label of a quantity / spec (``q@end`` adds "at the track end")."""

_BOUNDED = {"kappa_gas": (0, 1), "kappa_star": (0, 1), "bt_star": (0, 1)}

V11_FIGURES = {
    "timing": [("ecdf", "z_qt"), ("ecdf", "log:tau_q"), ("ecdf", "t_decline"), ("ecdf", "dt_end")],
    "agn": [("composition", None), ("clock", "lfedd"), ("clock", "lbhs")],
    "dust": [("plane", "age", "lfd"), ("clock", "lfd"), ("clock", "ldg"), ("ecdf", "ldg@end")],
    "kinematics": [("clock", "kappa_gas"), ("ecdf", "kappa_gas@end"), ("clock", "bt_star"), ("ecdf", "bt_star@end")],
    "extent": [("clock", "lfh2"), ("clock", "lr_gas"), ("clock", "comp")],
}
"""Part 5's Figures 4-8 and the presentation figures 5c (= paper_figures Part 2 A / B / C): ``timing`` = Fig 4,
``agn`` = Fig 5 / figure A (the composition row needs ``by``, else it is dropped), ``dust`` = Fig 6 / figure B,
``kinematics`` = Fig 7 / figure C, ``extent`` = Fig 8 (a-c; its particle R50(H2) rows belong to V8 / V9)."""

KS_REGIONS = dict(order=["below", "within", "above"],
                  names={"below": "below B08", "within": "on B08", "above": "above B08"},
                  colors={"below": "#2166ac", "within": "#4dac26", "above": "#d6604d"})
"""Part 5's REGION_GROUPS / REGION_SHORT / REGION_COLOR for the K-S region label (``undef`` left out)."""

C_CTRL = "0.5"
_STAGE_MARKER = {"sft": "^", "qt": "s", "end": "o"}
_STAGE_LABEL = {"sft": "SFT", "qt": "QT", "end": "track end"}


def prepare(F, R, end_q="lfh2", end_floor=-4.0):
    """``F`` ready for V11: ``z_anc``, the track end (:func:`quench_clock.track_end`), ``z_qt`` (the redshift at t_QT,
    interpolated on the branch) and ``t_decline`` (``t_qt - t_pk``, V1's sSFR peak before the SFT)."""
    F = QC.track_end(QC.add_anchor_z(F, R), R, q=end_q, floor=end_floor)
    zq = []
    for tq, ri in zip(F["t_qt"].to_numpy(float), F["ridx"].to_numpy(int)):
        t, z = R[ri]["t"], R[ri]["z"]
        zq.append(float(np.interp(tq, t, z)) if np.isfinite(tq) and len(t) and t[0] <= tq <= t[-1] else np.nan)
    F["z_qt"] = zq
    F["t_decline"] = F["t_qt"] - F["t_pk"] if "t_pk" in F else np.nan
    return F


def _lab(spec):
    if "@" in spec:
        q, at = spec.split("@", 1)
        return V11_LABEL.get(q, q) + (" at the track end" if at == "end" else f" at {at.upper()}")
    return V11_LABEL.get(spec, spec)


def _ctrl(controls, zlo, zhi, q):
    if controls is None or q not in controls:
        return np.zeros(0)
    z = controls["z"].to_numpy(float)
    v = controls[q].to_numpy(float)[(z > zlo) & (z <= zhi)]
    return v[np.isfinite(v)]


def draw_clock(ax, fan, colors, ctrl=None, nmin=4, legend=False):
    """A ``("clock", q)`` panel from :func:`quench_clock.clock_fan`; ``ctrl``: the controls' values (grey band)."""
    for g in dict.fromkeys(fan["group"]):
        d = fan[fan["group"] == g]
        ok = np.isfinite(d["y"].to_numpy(float))
        if not ok.any():
            continue
        ax.fill_between(d["x"][ok], d["lo"][ok], d["hi"][ok], color=colors[g], alpha=0.13, lw=0, zorder=2)
        ax.plot(d["x"][ok], d["y"][ok], color=colors[g], lw=2.2, zorder=4, label=f"{d['name'].iloc[0]} ({d['n_gal'].iloc[0]})")
    if ctrl is not None and len(ctrl) >= nmin:
        ax.axhspan(np.percentile(ctrl, 16), np.percentile(ctrl, 84), color=C_CTRL, alpha=0.13, lw=0, zorder=0)
        ax.axhline(np.median(ctrl), color=C_CTRL, lw=1.0, ls="--", zorder=1, label=f"controls ({len(ctrl)})")
    ax.axvline(0, color="0.5", lw=0.8, ls=":")
    ax.set_xlabel(r"$t - t_{\rm QT}$ [Gyr]")
    ax._auto_y = True
    if legend:
        ax.legend(frameon=False, fontsize=8)


def draw_ecdf(ax, F, label, values, colors, order=None, names=None, ctrl=None, nmin=4, legend=False):
    """A ``("ecdf", spec)`` panel: one ECDF per group (median tick at F = 0.5), the controls dashed."""
    from ..stats import ecdf
    v = np.asarray(values, float)
    for g, m, nm in DV.split_groups(F, label, order, names):
        x = v[m & np.isfinite(v)]
        if len(x) < nmin:
            continue
        xs, cf = ecdf(x)
        ax.step(np.r_[xs[0], xs], np.r_[0, cf], where="post", color=colors[g], lw=2.0, zorder=4, label=f"{nm} ({len(x)})")
        ax.plot([np.median(x)], [0.5], marker="|", ms=12, mew=2.0, color=colors[g], zorder=5)
    if ctrl is not None and len(ctrl) >= nmin:
        xs, cf = ecdf(ctrl)
        ax.step(np.r_[xs[0], xs], np.r_[0, cf], where="post", color=C_CTRL, lw=1.2, ls="--", zorder=3,
                label=f"controls ({len(ctrl)})")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("cumulative fraction")
    if legend:
        ax.legend(frameon=False, fontsize=8, loc="lower right")


def draw_plane(ax, F, R, label, x, y, colors, order=None, names=None, ctrl=None, grid=None, legend=False, **kw):
    """A ``("plane", x, y)`` panel (Part 5's Figure 6 a / figure B top row) -> ``(track, stages)``."""
    grid = QC.CLOCK_GRID if grid is None else np.asarray(grid, float)
    T, S = QC.plane_track(F, R, label, x, y, grid=grid, order=order, names=names, **kw)
    vx, vy = QC.values_at(F, R, f"{x}@end"), QC.values_at(F, R, f"{y}@end")
    if ctrl is not None and len(ctrl[0]):
        ax.scatter(ctrl[0], ctrl[1], s=7, c=C_CTRL, alpha=0.35, lw=0, zorder=1, label=f"controls ({len(ctrl[0])})")
    tick = np.isin(np.round(grid, 3), np.round(np.arange(grid[0], grid[-1] + 1e-6, 0.5), 3))
    for g, m, nm in DV.split_groups(F, label, order, names):
        c = colors[g]
        ax.scatter(vx[m], vy[m], s=9, c=[c], alpha=0.45, lw=0, zorder=2)
        d = T[T["group"] == g]
        ok = np.isfinite(d["x"].to_numpy(float)) & np.isfinite(d["y"].to_numpy(float))
        if ok.sum() >= 2:
            ax.plot(d["x"][ok], d["y"][ok], color=c, lw=2.2, zorder=4, label=f"{nm} ({int(m.sum())})")
            ax.scatter(d["x"][ok & tick], d["y"][ok & tick], s=12, c=[c], zorder=5)
        for r in S[S["group"] == g].itertuples():
            if np.isfinite(r.x):
                ax.scatter(r.x, r.y, s=90 if r.epoch == "end" else 58, marker=_STAGE_MARKER.get(r.epoch, "D"), c=[c],
                           edgecolors="k", linewidths=0.9, zorder=6)
    ax.set_xlabel(_lab(x))
    ax.set_ylabel(_lab(y))
    if legend:
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    return T, S


def draw_composition(ax, C, colors, by_colors=None, legend=False):
    """A ``("composition", by)`` panel from :func:`quench_clock.composition`: one stacked bar per group."""
    if not len(C):
        return
    groups = list(dict.fromkeys(C["group"]))
    vals = list(dict.fromkeys(C["value"]))
    bc = {v: (by_colors or {}).get(v, plt_cycle(i)) for i, v in enumerate(vals)}
    for k, g in enumerate(groups):
        d = C[C["group"] == g].set_index("value")
        left = 0.0
        for v in vals:
            f = float(d.loc[v, "fraction"]) if np.isfinite(d.loc[v, "fraction"]) else 0.0
            ax.barh(k, f, left=left, color=bc[v], edgecolor="white", lw=0.6, height=0.62, label=str(v) if k == 0 else None)
            if f >= 0.08:
                ax.text(left + f / 2, k, f"{100 * f:.0f}%", ha="center", va="center", fontsize=7.5, color="white")
            left += f
        ax.text(1.02, k, f"N={int(d['n_group'].iloc[0])}", va="center", fontsize=8)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([C[C["group"] == g]["name"].iloc[0] for g in groups], fontsize=8.5)
    for k, g in enumerate(groups):
        ax.get_yticklabels()[k].set_color(colors[g])
    ax.set_xlim(0, 1.2)
    ax.set_ylim(len(groups) - 0.45, -0.55)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel("fraction of the group")
    ax.tick_params(axis="y", length=0)
    if legend:
        ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=min(4, len(vals)), bbox_to_anchor=(0, -0.55))


def plt_cycle(i):
    import matplotlib.pyplot as plt
    return plt.rcParams["axes.prop_cycle"].by_key()["color"][i % 10]


def view_quench_clock(runs, label, figures=("timing", "agn", "dust", "kinematics", "extent"), by=None, by_colors=None,
                      controls=None, columns=QC.Z_COLUMNS, order=None, names=None, colors=None, grid=None, pairs=None,
                      unique=False, outdir=None, stem="quench_clock", show=True, verbose=True, **kw):
    """View V11 for every box in ``runs`` -> dict(tables=..., figs=...).

    ``runs``: ``{box: (F, R)}`` from :func:`histories.branch_pass` with ``quantities`` covering
    :data:`quench_clock.V11_QUANTITIES` and ``epochs`` containing ``sft``, ``qt``; ``F`` through :func:`prepare`
    (done here when ``z_anc`` is missing). ``label``: the groups, a column of every ``F`` (D4). ``figures``: names of
    :data:`V11_FIGURES` or ``{name: [panels]}``. ``by``: the second label of the composition panels. ``controls``:
    ``{box: DataFrame}`` from :func:`quench_clock.control_values` (needs a ``z`` column). ``pairs``: the group pairs of
    the KS tests (default every pair). ``kw``: :data:`quench_clock.V11_DEFAULTS`.
    Tables: ``fan[(box, fig, q)]``, ``plane[(box, fig)]``, ``composition[box]``, ``summary[box]`` (Part 5's region
    properties: every ecdf spec of the figures + the clock quantities at the track end).
    """
    import matplotlib.pyplot as plt
    from .figures import panel_grid, equalise_rows, save_figure
    o = {**QC.V11_DEFAULTS, **{k: v for k, v in kw.items() if k in QC.V11_DEFAULTS}}
    figs_spec = {f: V11_FIGURES[f] for f in figures} if not isinstance(figures, dict) else dict(figures)
    T = {"fan": {}, "plane": {}, "composition": {}, "summary": {}}
    figs = {}
    for box, (F, R) in runs.items():
        run = RUN_NAME.get(box, box)
        if "z_anc" not in F or "iend" not in F:
            F = prepare(F, R)
        F = DV._rows(F, unique)
        sides = DV.split_groups(F, label, order, names)
        cl = {g: (colors or {}).get(g, SIDE_COLORS[i % len(SIDE_COLORS)]) for i, (g, _, _) in enumerate(sides)}
        ctl = (controls or {}).get(box)
        cols = QC.column_masks(F, columns)
        specs = []
        for fname, panels in figs_spec.items():
            panels = [p for p in panels if not (p[0] == "composition" and (p[1] or by) is None)]
            if not panels:
                continue
            fig, axs = panel_grid(len(panels), [nm if j else f"{run}, {nm}" for j, (_, _, nm, _) in enumerate(cols)],
                                  height=3.2, width=4.4)
            for i, p in enumerate(panels):
                for j, (lo, hi, cn, cm) in enumerate(cols):
                    ax, Fc, first = axs[i, j], F[cm], j == 0
                    if p[0] == "clock":
                        q = p[1]
                        fan = QC.clock_fan(Fc, R, label, q, grid=grid, order=order, names=names, **o)
                        T["fan"][(box, fname, q, cn)] = fan
                        draw_clock(ax, fan, cl, _ctrl(ctl, lo, hi, q), o["nmin_ecdf"], legend=first)
                        ax.set_ylabel(_lab(q))
                        if q in _BOUNDED:
                            ax.set_ylim(*_BOUNDED[q])
                            ax._auto_y = False
                        specs.append(f"{q}@end")
                    elif p[0] == "ecdf":
                        spec = p[1]
                        base = spec.split("@", 1)[0] if "@" in spec else None
                        draw_ecdf(ax, Fc, label, QC.values_at(Fc, R, spec), cl, order, names,
                                  _ctrl(ctl, lo, hi, base) if base else None, o["nmin_ecdf"], legend=first)
                        ax.set_xlabel(_lab(spec))
                        if base in _BOUNDED:
                            ax.set_xlim(*_BOUNDED[base])
                        specs.append(spec)
                    elif p[0] == "plane":
                        x, y = p[1], p[2]
                        cx = None
                        if ctl is not None and x in ctl and y in ctl:                # the pairs with both finite
                            zc = ctl["z"].to_numpy(float)
                            mm = (zc > lo) & (zc <= hi)
                            a, b = ctl[x].to_numpy(float)[mm], ctl[y].to_numpy(float)[mm]
                            ok = np.isfinite(a) & np.isfinite(b)
                            cx = (a[ok], b[ok])
                        T["plane"][(box, fname, cn)] = draw_plane(ax, Fc, R, label, x, y, cl, order, names, cx, grid,
                                                                  legend=first, **o)
                    elif p[0] == "composition":
                        C = QC.composition(Fc, label, p[1] or by, order, names)
                        T["composition"][(box, cn)] = C
                        draw_composition(ax, C, cl, by_colors, legend=first)
            equalise_rows(fig, axs)
            figs[f"{stem}_{fname}_{box}"] = fig
            if outdir is not None:
                save_figure(fig, f"{stem}_{fname}_{box}", outdir=outdir, verbose=verbose)
            if show:
                plt.show()
        specs = list(dict.fromkeys(specs))
        S = T["summary"][box] = QC.group_summary(F, R, label, specs, columns, by, pairs, order, names)
        if verbose:
            show_ = [s for s in specs if s in ("z_qt", "log:tau_q", "dt_end", "lfd@end", "age@end", "kappa_gas@end",
                                               "ldg@end", "lfh2@end")] or specs[:8]
            print(f"V11 {run}: medians per column and group (N), KS p of the first pair")
            print(f"  {'column':>16s} {'group':>12s} {'N':>4s} {'noclk':>5s} " + " ".join(f"{s[:13]:>13s}" for s in show_))
            for r in S.to_dict("records"):
                print(f"  {str(r['column']).replace('$', '')[:16]:>16s} {str(r['name'])[:12]:>12s} {r['n']:4d} "
                      f"{r['n_no_clock']:5d} " + " ".join(f"{r[s + '_med']:13.2f}" for s in show_))
            pc = [c for c in S.columns if "_p_" in c]
            if pc:
                key = pc[0].split("_p_", 1)[1]
                for cn in dict.fromkeys(S["column"]):
                    r = S[S["column"] == cn].iloc[0]
                    print(f"  {str(cn).replace('$', '')[:16]:>16s} {'p ' + key[:10]:>12s} {'':4s} {'':5s} "
                          + " ".join(f"{r[s + '_p_' + key]:13.2g}" for s in show_))
    return dict(tables=T, figs=figs)
