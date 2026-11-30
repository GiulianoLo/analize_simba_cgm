"""View V6: the critical-point sequences of a division, as a grid (numbers: :mod:`simbanator.particles.resolved`).

paper_figures_quenched_m25 Part 5 (the canonical member; noxray_analogues Part 8 and paper_xray_classes Section 4,
its copies, merged), out of the notebook. Part 5 drew it for the AGN coupling classes x A_V bins (a division the
user rejected, 2026-11-27); here the LINES and the COLUMNS are any two splits the caller gives (D4). The figures:

- A  ``<stem>_kappa_age_<comp>``: per zone and column, each line's median track in the (zone stellar age, kappa) plane
     through the critical points;
- B  three sequence figures on a categorical axis (rotation; sSFR, age + the elapsed time of each interval; dust and
     H2), lines side by side with their bootstrap bars, one y range per quantity, the ALMA-C11 ranges as bands;
- C  ``<stem>_intervals``: the paired change of kappa (and the elapsed time) over each interval.
Paper style: no titles, the diagnostics printed; the zone is the row's frame colour + a tag in the first column.
"""
import numpy as np

from ..particles import resolved as RV
from .division import RUN_NAME, SIDE_COLORS

__all__ = ["SEQ_FIGS", "ZONE_COLOR", "ZONE_TAG", "STAGE_SHORT", "STAGE_MARKER", "draw_seq_panel", "view_sequence_grid"]

SEQ_FIGS = (("kinematics_sequence", (("kappa_H2", r"$\kappa_{\rm rot}^{\rm H_2}$", "kappa"),
                                     ("kappa_star", r"$\kappa_{\rm rot}^{\star}$", "kappa_zoom")), False),
            ("stellar_sequence", (("ssfr", r"sSFR [yr$^{-1}$]", "log"), ("age_mw_gyr", "stellar age [Gyr]", "lin")), True),
            ("ism_sequence", (("fdust", r"$M_{\rm dust}/M_\star$", "log"), ("fH2", r"$M_{\rm H_2}/M_\star$", "log")), False))
"""Part 5's P5_SEQ_FIGS: (stem, [(column, label, kind)], the elapsed-time row)."""

ZONE_COLOR = {"ap3kpc": "#0f4c81", "ann10kpc": "#8c6d31"}
ZONE_TAG = {"ap3kpc": "CORE\n$r<3.2$ kpc", "ann10kpc": "OUTSKIRT\n$3.2<r<10$ kpc"}
ZONE_NAME = {"ap3kpc": "core, $r<3.2$ kpc", "ann10kpc": "outskirt, $3.2<r<10$ kpc"}
STAGE_SHORT = {"agn_ign": "ignition", "jet_on": "jet on", "sft": "SFT", "qt": "QT", "end": "end"}
STAGE_MARKER = {"agn_ign": "*", "jet_on": "D", "sft": "^", "qt": "s", "end": "o"}
LINE_COLORS = ("#2c7bb6", "#fdae61", "#d7191c", "#7b3294", "#1a9641")
OBS_COLOR = "#e7298a"


def _zone_frame(ax, zone, tag=False, fs=11.5):
    c = ZONE_COLOR.get(zone)
    if c is None:
        return
    for sp in ax.spines.values():
        sp.set_color(c)
        sp.set_linewidth(1.6)
    ax.tick_params(color=c)
    if tag:
        ax.text(-0.42, 0.5, ZONE_TAG.get(zone, zone), transform=ax.transAxes, rotation=90, ha="center", va="center",
                fontsize=fs, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", facecolor=c, edgecolor="none"))


def draw_seq_panel(ax, xs, groups, res, band=None, zero=None):
    """One sequence panel: ``res[(group, i)] = (median, lo, hi, n)``; groups ``[(key, colour, name)]`` side by side."""
    ng = len(groups)
    for gi, (key, color, name) in enumerate(groups):
        off = (gi - (ng - 1) / 2) * 0.18
        xx, yy, lo, hi = [], [], [], []
        for i in range(len(xs)):
            m, l, h, _ = res.get((key, i), (np.nan,) * 4)
            if np.isfinite(m):
                xx.append(i + off); yy.append(m); lo.append(m - l); hi.append(h - m)
        if xx:
            ax.errorbar(xx, yy, yerr=np.array([lo, hi]), color=color, lw=2.2, elinewidth=1.4, capsize=3, marker="o", ms=6.5,
                        mec="k", mew=0.6, zorder=5, label=name)
    if band is not None and np.all(np.isfinite(band)):
        ax.axhspan(band[0], band[1], color=OBS_COLOR, alpha=0.13, lw=0, zorder=0)
        for b in band:
            ax.axhline(b, color=OBS_COLOR, lw=0.8, ls=":", alpha=0.7, zorder=1)
    if zero is not None:
        ax.axhline(zero, color="0.3", lw=1.0, ls="--", zorder=1)
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs)
    ax.tick_params(direction="in", top=True, right=True)


def _colm(col, c_):
    """Rows of the column value ``c_`` (None = the single all-galaxies column)."""
    return col.isna().to_numpy() if c_ is None else (col.to_numpy(dtype=object) == c_)


def _row_limits(vals, kind, band=None):
    vals = np.asarray([v for v in vals if np.isfinite(v)], float)
    if kind == "kappa":
        return (-0.02, 1.02)
    if band is not None and np.all(np.isfinite(band)) and kind == "log":
        vals = np.append(vals, band)
    if not vals.size:
        return None
    if kind == "log":
        vals = vals[vals > 0]
        return (vals.min() / 1.8, vals.max() * 1.8) if vals.size else None
    lo, hi = vals.min(), vals.max()
    if kind == "lin" and band is not None and np.all(np.isfinite(band)):
        top = max(hi, band[0] * 1.15)
        hi = band[1] if band[1] <= 1.4 * top else top
    pad = 0.08 * (hi - lo if hi > lo else 1.0)
    if kind == "kappa_zoom":
        return (max(-0.02, lo - pad), min(1.02, hi + pad))
    return (max(0.0, lo - pad) if lo >= 0 else lo - pad, hi + pad)


def view_sequence_grid(K, lines, columns=None, line_names=None, column_names=None, line_order=None, column_order=None,
                       line_colors=None, figs=("A", "B", "C"), seq_figs=SEQ_FIGS, components=RV.V6_COMPONENTS,
                       kappa_line=0.3, ssfr_line=1e-11, dt_norm="end", bands=None, box="cis25", stem="sequence",
                       outdir=None, show=True, verbose=True, **kw):
    """View V6: the sequences of ``K`` (:func:`particles.resolved.zone_stages`) for the split ``lines`` (the groups
    drawn side by side) x ``columns`` (one panel column each; None = one) -> dict(tables, figs).

    ``lines`` / ``columns``: :func:`particles.resolved.label_map` dicts {(anchor snap, gal_id): value} over the SAME
    galaxies (the sample); ``*_names`` / ``*_order`` / ``line_colors`` per value. Figure A puts the columns' values on
    the lines (Part 5: A_V bins as lines, classes as columns, the B / C roles swapped); pass the maps the other way
    round for the other grammar. ``bands``: :func:`particles.resolved.almac11_bands` (None = none). ``kw``:
    :data:`particles.resolved.V6_DEFAULTS`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from .figures import save_figure
    o = {k: v for k, v in kw.items() if k in RV.V6_DEFAULTS}
    stages = list(K.attrs.get("stages", RV.SEQ_STAGES))
    zones = [z if isinstance(z, str) else z[0] for z in K.attrs.get("zones", RV.ZONES)]
    lv = [v for v, _ in RV.group_order(lines, line_order)]
    cv = RV._column_order(columns, column_order)
    lname = {v: (line_names or {}).get(v, str(v)) for v in lv}
    cname = {v: (column_names or {}).get(v, "all" if v is None else str(v)) for v in cv}
    lcol = {v: (line_colors or {}).get(v, SIDE_COLORS[i % len(SIDE_COLORS)]) for i, v in enumerate(lv)}
    groups = [(v, lcol[v], lname[v]) for v in lv]
    n_of = lambda l_, c_: sum(1 for k in lines if lines[k] == l_ and (columns is None or columns.get(k) == c_))
    T, F = {}, {}
    run = RUN_NAME.get(box, box)

    def _save(fig, name):
        F[name] = fig
        if outdir is not None:
            save_figure(fig, name, outdir=outdir, verbose=verbose)
        if show:
            plt.show()

    def _header(ax, c_):
        ax.text(0.0, 1.02, f"{cname[c_]}  (N = {sum(n_of(l_, c_) for l_ in lv)})\n"
                + " $\\cdot$ ".join(f"{lname[l_]} {n_of(l_, c_)}" for l_ in lv),
                transform=ax.transAxes, ha="left", va="bottom", fontsize=10.5, color="0.2", linespacing=1.15)

    xs = [STAGE_SHORT.get(s, s) for s in stages]
    ivs = list(zip(stages[:-1], stages[1:]))
    xsC = [f"{STAGE_SHORT.get(a, a)}\n$\\rightarrow$ {STAGE_SHORT.get(b, b)}" for a, b in ivs]

    # ── A: the (age, kappa) plane; the columns' values are the lines here ──
    if "A" in figs and columns is not None:
        acol = {v: (line_colors or {}).get(("col", v), LINE_COLORS[i % len(LINE_COLORS)]) for i, v in enumerate(cv)}
        T["kappa_age"] = []
        for cn, kc, klab in components:
            A = RV.kappa_age_tracks(K, columns, lines, kcol=kc, stages=stages, zones=zones, line_order=cv,
                                    column_order=lv, **o)
            T["kappa_age"].append(A.assign(component=cn))
            fig, axs = plt.subplots(len(zones), len(lv), figsize=(4.4 * len(lv), 3.4 * len(zones)), squeeze=False,
                                    sharex=True, sharey=True, constrained_layout=True)
            for i, z in enumerate(zones):
                for j, l_ in enumerate(lv):
                    ax = axs[i, j]
                    for c_ in cv:
                        d = A[(A["zone"] == z) & (A["column"] == l_) & (A["line"] == c_) & np.isfinite(A["kappa"])]
                        if len(d) >= 2:
                            ax.plot(d["age_gyr"], d["kappa"], "-", color=acol[c_], lw=2.2, alpha=0.9, zorder=6)
                        for _, r in d.iterrows():
                            ax.scatter(r["age_gyr"], r["kappa"], s=110 if r["stage"] == "end" else 70,
                                       marker=STAGE_MARKER.get(r["stage"], "o"), c=[acol[c_]],
                                       edgecolors="k" if r["stage"] == "end" else "none", linewidths=0.9, zorder=7)
                    ax.axhline(kappa_line, color="0.3", lw=1.0, ls="--", zorder=1)
                    ax.set_ylim(-0.02, 1.02)
                    ax.tick_params(direction="in", top=True, right=True)
                    _zone_frame(ax, z, tag=False)
                    if i == 0:
                        ax.text(0.0, 1.02, f"{lname[l_]} (N={sum(n_of(l_, c_) for c_ in cv)})", transform=ax.transAxes,
                                ha="left", va="bottom", fontsize=11, color="0.25")
                    if j == 0:
                        ax.set_ylabel(f"{ZONE_NAME.get(z, z)}\n{klab}", fontsize=12)
                    if i == len(zones) - 1:
                        ax.set_xlabel("stellar age of the zone [Gyr]", fontsize=12)
                    ax.legend([Line2D([], [], color=acol[c_], lw=2.2, marker="o", mec="k", ms=6) for c_ in cv],
                              [f"{cname[c_]}  (N={n_of(l_, c_)})" for c_ in cv], loc="upper right", frameon=False,
                              fontsize=8.5, handlelength=1.8)
            axs[0, -1].text(0.97, 0.04, run, transform=axs[0, -1].transAxes, ha="right", va="bottom", fontsize=11)
            _save(fig, f"{stem}_kappa_age_{cn}_{box}")
        if verbose:
            print(f"V6 (A) {run}: the median track per column value in the (zone age, kappa) plane, "
                  + " -> ".join(xs) + f" (markers per stage; >= {o.get('nmin', RV.V6_DEFAULTS['nmin'])} galaxies "
                  f"with a value); dashed = kappa {kappa_line:g} (rotation / pressure support)")

    # ── B: the sequence figures ──
    if "B" in figs:
        allq = [q for _, qs, _ in seq_figs for q in qs]
        T["sequences"] = S = RV.sequence_grid(K, lines, columns, quantities=allq, stages=stages, zones=zones,
                                              line_order=lv, column_order=cv, **o)
        DT = RV.interval_changes(K, lines, columns, quantities=("t_gyr",), stages=stages, zones=zones[:1], norm=dt_norm,
                                 line_order=lv, column_order=cv, **o) if ivs else None
        T["dt"] = DT
        for fstem, quants, dt_row in seq_figs:
            rows = [(z, c, lab, kind) for c, lab, kind in quants for z in zones]
            nrow = len(rows) + (1 if (dt_row and ivs) else 0)
            fig, axs = plt.subplots(nrow, len(cv), figsize=(4.6 * len(cv) + 1.2, 2.7 * nrow + 0.6), squeeze=False)
            lims = {}
            for j, c_ in enumerate(cv):
                for i, (z, q, lab, kind) in enumerate(rows):
                    ax = axs[i, j]
                    d = S[(S["zone"] == z) & (S["quantity"] == q) & (_colm(S["column"], c_))]
                    res = {(r["line"], stages.index(r["stage"])): (r["median"], r["lo16"], r["hi84"], r["n"])
                           for _, r in d.iterrows()}
                    draw_seq_panel(ax, xs, groups, res, band=(bands or {}).get(q),
                                   zero=kappa_line if kind.startswith("kappa") else (ssfr_line if q == "ssfr" else None))
                    if kind == "log":
                        ax.set_yscale("log")
                    lims.setdefault(q, []).extend(list(d["lo16"]) + list(d["hi84"]))
                    _zone_frame(ax, z, tag=(j == 0))
                    if j == 0:
                        ax.set_ylabel(lab, fontsize=13)
                    else:
                        ax.tick_params(labelleft=False)
                    if i == 0:
                        _header(ax, c_)
                    if i < len(rows) - 1:                       # the stage axis is labelled once, under its last row
                        ax.tick_params(labelbottom=False)
                if dt_row and ivs:
                    ax = axs[len(rows), j]
                    d = DT[_colm(DT["column"], c_)]
                    res = {(r["line"], [f"{a}->{b}" for a, b in ivs].index(r["interval"])):
                           (r["median"], r["lo16"], r["hi84"], r["n_paired"]) for _, r in d.iterrows()}
                    draw_seq_panel(ax, xsC, groups, res, zero=0.0)
                    if j == 0:
                        ax.set_ylabel(r"$\Delta t\,/\,t_{\rm cosmic}$" if dt_norm else r"$\Delta t$ [Gyr]", fontsize=13)
                    else:
                        ax.tick_params(labelleft=False)
            for i, (z, q, lab, kind) in enumerate(rows):
                lim = _row_limits(lims.get(q, []), kind, (bands or {}).get(q))
                if lim is not None:
                    for ax in axs[i]:
                        ax.set_ylim(*lim)
            if dt_row and ivs:                                  # the elapsed-time row: one y range across the columns
                lo_ = min(ax.get_ylim()[0] for ax in axs[len(rows)])
                hi_ = max(ax.get_ylim()[1] for ax in axs[len(rows)])
                for ax in axs[len(rows)]:
                    ax.set_ylim(lo_, hi_)
            fig.legend([Line2D([], [], color=c, lw=2.2, marker="o", mec="k", mew=0.6, ms=6.5) for _, c, _ in groups],
                       [n for _, _, n in groups], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(groups),
                       frameon=False, fontsize=11.5)
            fig.text(0.0, 1.0, run, fontsize=12, color="0.2", ha="left", va="bottom")
            fig.tight_layout()
            _save(fig, f"{stem}_{fstem}_{box}")
        if verbose:
            print(f"V6 (B) {run}: per line the median galaxy at each critical point, galaxy-bootstrap 16-84 % "
                  f"(>= {o.get('nmin', RV.V6_DEFAULTS['nmin'])} with a value); one y range per quantity; dashed = kappa "
                  f"{kappa_line:g} / sSFR {ssfr_line:g}" + ("; shaded = the ALMA-C11 detections (min-max)" if bands else "")
                  + (f"; the dt row = the elapsed time of each interval paired per galaxy / t_cosmic at its {dt_norm}"
                     if dt_norm else "") + "; a negative dt = the canonical order inverted.")
            core = RV.sequence_grid(K, lines, None, quantities=("kappa_H2", "fdust", "age_mw_gyr"), stages=stages,
                                    zones=zones[:1], line_order=lv, **o)
            print(f"    {zones[0]}, all columns pooled, median galaxy (N):")
            for q, d in core.groupby("quantity", sort=False):
                print(f"      {q:>10s} " + "  ||  ".join(
                    f"{STAGE_SHORT.get(st, st)}: " + " | ".join(f"{lname[r['line']][:8]} {r['median']:.3g} ({r['n']})"
                                                               for _, r in e.iterrows())
                    for st, e in d.groupby("stage", sort=False)))

    # ── C: the paired changes over the intervals ──
    if "C" in figs and ivs:
        crow = [(z, kc, "$\\Delta$" + klab) for _, kc, klab in components for z in zones] + [(zones[0], "t_gyr", "$\\Delta t$ [Gyr]")]
        T["intervals"] = I = RV.interval_changes(K, lines, columns, quantities=tuple(dict.fromkeys(
            [kc for _, kc, _ in components] + ["t_gyr", "age_mw_gyr"])), stages=stages, zones=zones, line_order=lv,
            column_order=cv, **o)
        fig, axs = plt.subplots(len(crow), len(cv), figsize=(4.6 * len(cv) + 1.2, 2.7 * len(crow) + 0.6), squeeze=False,
                                sharex=True, sharey="row")
        for j, c_ in enumerate(cv):
            for i, (z, q, lab) in enumerate(crow):
                ax = axs[i, j]
                d = I[(I["zone"] == z) & (I["quantity"] == q) & (_colm(I["column"], c_))]
                res = {(r["line"], [f"{a}->{b}" for a, b in ivs].index(r["interval"])):
                       (r["median"], r["lo16"], r["hi84"], r["n_paired"]) for _, r in d.iterrows()}
                draw_seq_panel(ax, xsC, groups, res, zero=0.0)
                if q != "t_gyr":
                    _zone_frame(ax, z, tag=(j == 0))
                if j == 0:
                    ax.set_ylabel(lab, fontsize=13)
                else:
                    ax.tick_params(labelleft=False)
                if i == 0:
                    _header(ax, c_)
        fig.legend([Line2D([], [], color=c, lw=2.2, marker="o", mec="k", mew=0.6, ms=6.5) for _, c, _ in groups],
                   [n for _, _, n in groups], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(groups), frameon=False,
                   fontsize=11.5)
        fig.text(0.0, 1.0, run, fontsize=12, color="0.2", ha="left", va="bottom")
        fig.tight_layout()
        _save(fig, f"{stem}_intervals_{box}")
        if verbose:
            print(f"V6 (C) {run}: the paired change per interval (both epochs measured), median [boot 16, 84] (N), "
                  "all columns pooled per line:")
            pooled = RV.interval_changes(K, lines, None, quantities=("kappa_H2", "kappa_star", "t_gyr"), stages=stages,
                                         zones=zones, line_order=lv, **o)
            for (z, q), d in pooled.groupby(["zone", "quantity"], sort=False):
                if q == "t_gyr" and z != zones[0]:
                    continue
                print(f"    {q:>10s} {z:8s} " + "  ||  ".join(
                    f"{iv}: " + " | ".join(f"{lname[r['line']][:8]} {r['median']:+.2f} [{r['lo16']:+.2f},{r['hi84']:+.2f}] "
                                          f"({r['n_paired']})" for _, r in e.iterrows())
                    for iv, e in d.groupby("interval", sort=False)))
    return dict(tables=T, figs=F)
