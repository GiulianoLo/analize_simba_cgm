"""View V9: dust and rotation across the annuli, per side of a division, drawn (numbers: :mod:`simbanator.particles.resolved`).

paper_figures_quenched_m25 Part 4 (paper_xray_classes_m25 Section 3 merged), for ANY division (D4; Part 4 drew the
rejected AGN coupling classes, Section 3 the rejected X-ray classes):

- figure D (``"age"``): A_V, M_dust/M* and Sigma_dust of each projected annulus against the stellar age of the SAME
  annulus, one colour per annulus, one column per side (+ the star-forming controls);
- figure E (``"ladder"``): the core / outskirt / 10-32 kpc ladder per side (zones down y, quantity along x), the
  per-galaxy core - outskirt contrast printed;
- figure F (``"profiles"``): the four disjoint annuli along x, one panel per quantity, one line per side + the SF
  controls, once per mass sample.

Paper style: no titles, the run name in full, the diagnostics printed. Every table is returned.
"""
import numpy as np

from ..particles import resolved as RV
from .division import RUN_NAME
from .resolved import PROFILE_LABEL, SF_COLOR, _colors, draw_profile

__all__ = ["ANNULUS_COLORS", "view_radial", "draw_age_tracks", "draw_ladder"]

ANNULUS_COLORS = ("#440154", "#3b528b", "#21918c", "#5ec962", "#fde725")
"""The annuli inside -> out (viridis, Part 4b's ANN_COLOR)."""


def _fmt(log):
    return (lambda v: f"{v:.3g}") if log else (lambda v: f"{v:.2f}")


def draw_age_tracks(ax, D, q, group, colors, log=True):
    """One panel of figure D: the running median of ``q`` against the annulus age, one line per annulus."""
    d = D[(D["quantity"] == q) & (D["group"] == group)]
    for a in dict.fromkeys(d["annulus"]):
        e = d[d["annulus"] == a]
        ax.plot(e["x"], e["med"], color=colors[a], lw=2.0, zorder=4)
        ax.fill_between(e["x"], e["lo"], e["hi"], color=colors[a], alpha=0.14, lw=0, zorder=2)
    if log:
        ax.set_yscale("log")


def draw_ladder(ax, E, q, colors, log=True, kappa_line=None):
    """One panel of figure E: per side the zone medians down the y axis (core on top) with their bands."""
    d = E[E["quantity"] == q]
    zones = list(dict.fromkeys(d["zone"]))
    groups = list(dict.fromkeys(d["group"]))
    yp = np.arange(len(zones), dtype=float)
    for gi, v in enumerate(groups):
        e = d[d["group"] == v].set_index("zone").loc[zones]
        x, lo, hi = (e[c].to_numpy(float) for c in ("med", "lo", "hi"))
        ok = np.isfinite(x)
        if ok.sum() < 2:
            continue
        y = yp + (gi - (len(groups) - 1) / 2) * 0.16
        ax.errorbar(x[ok], y[ok], xerr=np.array([x - lo, hi - x])[:, ok], color=colors[v], marker="o", ms=5,
                    lw=1.7, capsize=0, elinewidth=1.1, zorder=4)
    if log:
        ax.set_xscale("log")
    if kappa_line is not None:
        ax.axvline(kappa_line, color="0.6", lw=0.9, ls=":", zorder=1)
    ax.set_ylim(len(zones) - 0.5, -0.5)
    ax.set_yticks(yp)


def view_radial(labels, label, box="cis25", order=None, names=None, colors=None, figs=("age", "ladder", "profiles"),
                profiles=RV.V9_PROFILES, age_quantities=RV.V9_AGE_QUANTITIES, ladder_quantities=RV.V9_LADDER_QUANTITIES,
                zones=RV.V9_ZONES, annuli=RV.ANNULI, mass=None, mass_samples=None, sf_controls=True,
                ladder_sf=False, nstar_min=20, ngas_min=10, av_join="inner", boot_order="gkey", paths=None,
                outdir=None, stem="radial", show=True, verbose=True):
    """View V9: the division ``label`` of the table ``labels`` (``snap`` = the anchor, ``gal_id``) across the
    projected annuli of ``box`` -> dict(tables=..., figs=...).

    ``mass``: (lo, hi) anchor log M* window applied to every figure (Part 4's P4_MASS_RANGE; None = all);
    ``mass_samples``: ``[(tag, (lo, hi))]`` -> one figure F per sample (Part 4d: ``[("mgt10p25", (10.25, inf)),
    ("mlt10p25", (-inf, 10.25))]``; None = one figure). The masses are :func:`particles.resolved.anchor_values`.
    ``sf_controls``: the m25 star-forming controls as a grey group in D and F (``ladder_sf`` also in E; Part 4c drew
    the quenched sides only). ``av_join="inner"`` = Part 4's sample (rows with an RT A_V); ``boot_order="gkey"``
    = Part 4's bootstrap draws. ``paths``: product-file overrides as in :func:`particles.resolved.annulus_table`
    (+ ``"powderday_selection"``). Bootstrap settings: :data:`particles.resolved.V9_PROFILE_DEFAULTS`,
    ``V9_AGE_DEFAULTS``, ``V9_LADDER_DEFAULTS``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from .figures import save_figure
    paths = dict(paths or {})
    run = RUN_NAME.get(box, box)
    keys = RV.label_map(labels, label)
    sides = RV.group_order(keys, order, names)
    cl = _colors([v for v, _ in sides], colors)
    nm = dict(sides, **{RV.SF_GROUP: "star-forming controls"})
    sfk = RV.sf_control_keys(box, path=paths.get("powderday_selection")) if sf_controls else set()
    if sfk & set(keys):
        print(f"  V9: WARNING {len(sfk & set(keys))} labelled anchors are also star-forming controls; they are drawn "
              "in their side (label the quenched anchors only)")
    lm = RV.anchor_values(box, path=paths.get("powderday_selection")) if (mass or mass_samples) else {}
    inm = lambda k, r: r is None or (r[0] < lm.get(k, np.nan) < r[1])
    keys = {k: v for k, v in keys.items() if inm(k, mass)}
    sfk = {k for k in sfk if inm(k, mass) and k not in keys}
    T, F = {}, {}

    def _save(fig, name):
        F[name] = fig
        if outdir is not None:
            save_figure(fig, name, outdir=outdir, verbose=verbose)
        if show:
            plt.show()

    rf_kw = dict(nstar_min=nstar_min, ngas_min=ngas_min, av_join=av_join, paths=paths, verbose=verbose)
    groups = ([RV.SF_GROUP] if sfk else []) + [v for v, _ in sides]
    ncount = lambda v, ks, sk: (len(sk) if v == RV.SF_GROUP else sum(1 for x in ks.values() if x == v))
    if verbose:
        print(f"V9 {run}: " + ",  ".join(f"{nm[v]} {ncount(v, keys, sfk)}" for v in groups)
              + (f"  (anchor log M* in {mass})" if mass else ""))
    RF = RV.annulus_table(box, annuli=annuli, **rf_kw) if ("age" in figs or "profiles" in figs) else None
    T["annulus"] = RF

    # ── D: the annulus age clock ──
    if "age" in figs:
        T["age"] = D = RV.age_tracks(RF, keys, sfk, quantities=age_quantities, annuli=annuli, order=order, names=names)
        acol = {a: ANNULUS_COLORS[i % len(ANNULUS_COLORS)] for i, (a, _) in enumerate(annuli)}
        nq = len(age_quantities)
        fig, axs = plt.subplots(nq, len(groups), figsize=(3.6 * len(groups), 2.8 * nq), squeeze=False, sharex=True,
                                sharey="row", constrained_layout=True)
        for i, (q, log) in enumerate(age_quantities):
            for j, v in enumerate(groups):
                ax = axs[i, j]
                draw_age_tracks(ax, D, q, v, acol, log=log)
                if i == 0:
                    ax.text(0.03, 0.97, nm[v], transform=ax.transAxes, ha="left", va="top", fontsize=11,
                            color=cl[v] if v != RV.SF_GROUP else "0.3")
                if j == 0:
                    ax.set_ylabel(PROFILE_LABEL.get(q, (q,))[0], fontsize=12)
                if i == nq - 1:
                    ax.set_xlabel("stellar age of the annulus [Gyr]", fontsize=12)
        axs[min(1, nq - 1), 0].legend(handles=[Line2D([], [], color=acol[a], lw=2, label=f"{al} kpc") for a, al in annuli],
                                      frameon=False, fontsize=9, loc="lower right", title="annulus", title_fontsize=9)
        fig.text(0.995, 1.0, run, ha="right", va="bottom", fontsize=11)
        if verbose:
            print(f"V9 (D) {run}: galaxies behind each track (max over the age bins; no track below "
                  f"2 x {RV.V9_AGE_DEFAULTS['nmin']} galaxies):")
            for q, _ in age_quantities:
                d = D[D["quantity"] == q]
                print(f"  {q:>9s}  " + " | ".join(
                    f"{nm[v][:12]:>12s} " + " ".join(f"{int(d[(d.group == v) & (d.annulus == a)].n_gal.max()) if ((d.group == v) & (d.annulus == a)).any() else 0:3d}"
                                                      for a, _ in annuli) for v in groups))
        _save(fig, f"{stem}_age_{box}")

    # ── E: the radial ladder ──
    if "ladder" in figs:
        RZ = RV.annulus_table(box, annuli=zones, **dict(rf_kw, verbose=False))
        T["ladder"] = E = RV.zone_ladder(RZ, keys, sfk if ladder_sf else (), quantities=ladder_quantities, zones=zones,
                                         order=order, names=names)
        nq = len(ladder_quantities)
        fig, axs = plt.subplots(1, nq, figsize=(2.7 * nq, 0.7 * len(zones) + 1.9), squeeze=False)
        eg = list(dict.fromkeys(E["group"]))
        for j, (q, log) in enumerate(ladder_quantities):
            ax = axs[0, j]
            draw_ladder(ax, E, q, cl, log=log, kappa_line=0.5 if q.startswith("kappa") else None)
            ax.set_xlabel(PROFILE_LABEL.get(q, (q,))[0], fontsize=12)
            ax.set_yticklabels([zl.replace(" ", "\n", 1) + " kpc" for _, zl in zones] if j == 0 else [], fontsize=10)
        fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.88))
        fig.legend(handles=[Line2D([], [], color=cl[v], marker="o", ms=5, lw=1.7, label=nm[v]) for v in eg],
                   loc="upper left", bbox_to_anchor=(axs[0, 0].get_position().x0, 0.995), ncol=len(eg), frameon=False,
                   fontsize=10, borderaxespad=0.0)
        fig.text(0.995, 0.995, run, ha="right", va="top", fontsize=11)
        if verbose:
            za, zb = zones[0][1], zones[1][1]
            print(f"V9 (E) {run}: median galaxy [bootstrap 16, 84] (N) per zone | {za} - {zb} per galaxy "
                  "(dex for the log quantities); kappa: dotted = rotation-supported 0.5")
            for q, log in ladder_quantities:
                f = _fmt(log)
                print(f"  {q}:")
                for v in eg:
                    e = E[(E.quantity == q) & (E.group == v)].set_index("zone")
                    cells = [f"{f(r.med)} [{f(r.lo)},{f(r.hi)}] ({int(r.n_gal):3d})" if np.isfinite(r.med) else f"{'-':>22s}"
                             for _, r in e.iterrows()]
                    r0 = e.iloc[0]
                    ctr = (f"{r0.contrast_med:+.2f} [{r0.contrast_lo:+.2f},{r0.contrast_hi:+.2f}] ({int(r0.n_contrast)})"
                           if np.isfinite(r0.contrast_med) else "-")
                    print(f"    {nm[v][:16]:>16s}  " + " | ".join(cells) + f" | {ctr}")
        _save(fig, f"{stem}_ladder_{box}")

    # ── F: the radial trend, one figure per mass sample ──
    if "profiles" in figs:
        out = []
        for tag, rng in (mass_samples or [("all", None)]):
            ks = {k: v for k, v in keys.items() if inm(k, rng)}
            sk = {k for k in sfk if inm(k, rng)}
            P = RV.radial_profiles(RF, ks, sk, quantities=profiles, annuli=annuli, order=order, names=names,
                                   boot_order=boot_order, **RV.V9_PROFILE_DEFAULTS).assign(sample=tag)
            out.append(P)
            qs = [q for q in profiles if q in set(P["quantity"])]
            nc = (len(qs) + 1) // 2
            fig, axs = plt.subplots(2, nc, figsize=(3.6 * nc, 7.3), squeeze=False, constrained_layout=True)
            for i, q in enumerate(qs):
                ax = axs[i // nc, i % nc]
                draw_profile(ax, P, q, cl)
                if i // nc == 1:
                    ax.set_xlabel("annulus [kpc]", fontsize=12)
            for i in range(len(qs), 2 * nc):
                axs[i // nc, i % nc].axis("off")
            pg = ([RV.SF_GROUP] if sk else []) + [v for v, _ in sides]
            axs[0, 0].legend(handles=[Line2D([], [], color=cl[v], marker="o", ms=4.5, mec="k", mew=0.4,
                                             lw=1.3 if v == RV.SF_GROUP else 1.9,
                                             label=f"{nm[v]} ({ncount(v, ks, sk)})") for v in pg],
                             frameon=False, fontsize=9, title=None)
            msg = run if rng is None else f"{run}, " + (rf"$\log M_\star > {rng[0]:g}$" if not np.isfinite(rng[1]) else
                                                        rf"$\log M_\star < {rng[1]:g}$" if not np.isfinite(rng[0]) else
                                                        rf"${rng[0]:g} < \log M_\star < {rng[1]:g}$")
            axs[0, 0].get_legend().set_title(msg, prop=dict(size=9.5))
            axs[0, 0].get_legend()._legend_box.align = "left"
            if verbose:
                a0 = annuli[0][1]
                print(f"V9 (F) {run} [{tag}]: innermost annulus ({a0} kpc), median galaxy [bootstrap 16, 84] (N); "
                      f"dropped = a zero mass / no value; kappa: dashed 1/3 isotropic, dotted 0.5 rotation-supported")
                for q in qs:
                    f = _fmt(PROFILE_LABEL.get(q, ("", "lin"))[1] == "log")
                    cells = []
                    for v in pg:
                        r = P[(P.quantity == q) & (P.group == v)].iloc[0]
                        cells.append(f"{nm[v][:10]:>10s} " + (f"{f(r.med)} [{f(r.lo)},{f(r.hi)}] ({int(r.n_gal)}, -{int(r.n_dropped)})"
                                                              if np.isfinite(r.med) else f"- ({int(r.n_gal)})"))
                    print(f"  {q:>10s}  " + " | ".join(cells))
            _save(fig, f"{stem}_profiles_{tag}_{box}")
        import pandas as pd
        T["profiles"] = pd.concat(out, ignore_index=True)
    return dict(tables=T, figs=F)
