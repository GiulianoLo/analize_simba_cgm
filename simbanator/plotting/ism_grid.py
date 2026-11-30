"""View V7: the ISM grid - the expensive ISM fractions against the cheap observables, one track per group.

paper_ism_prediction_boxes Part 2 (the canonical member; noxray Part 10, paper_figures Part 6 and paper_xray Section 5b,
its copies, merged), out of the notebook. Rows = M_dust/M* and M_H2/M* (or the whole-galaxy M_gas/M*), columns = the
stellar age, Sigma_e and sSFR; per group the running median in equal-count x bins with its bootstrap 16-84 % band,
reference tracks (e.g. the m25 particle sample) dotted underneath, the observed galaxies coloured by A_V, and every
detected value compared with each track at its x (printed + the ``obs_vs_track`` rows).

The groups are the caller's (D4): boxes, classes, the sides of a division - any ``(name, frame, style)``; the frames
hold the raw columns of :func:`simbanator.selection.ism_columns` (``age``, ``sig_e``, ``ssfr``, ``fdust``, ``fh2``,
``fgas``). The observations: :func:`simbanator.obs.ism_observations`.
"""
import numpy as np

from .figures import to_plot_space, from_plot_space, draw_track

__all__ = ["ISM_AXES", "ISM_GRID", "ISM_DEFAULTS", "ism_track", "view_ism_grid"]

ISM_AXES = {
    "av": dict(raw="av", log=True, lim=(2e-3, 4.0), label=r"$A_V$ [mag]", short="A_V"),
    "sigma_e": dict(raw="sig_e", log=True, lim=(1.5e8, 5e10), label=r"$\Sigma_{\rm e} = M_\star\,/\,2\pi R_{\rm e}^2$  [M$_\odot$ kpc$^{-2}$]",
                    short="Sigma_e"),
    "age": dict(raw="age", log=False, lim=(0.3, 8.8), label="stellar age  [Gyr]", short="age"),
    "ssfr": dict(raw="ssfr", log=True, floor=1e-13, lim=(6e-14, 4e-10), cens="ssfr_censor", label=r"sSFR  [yr$^{-1}$]", short="sSFR"),
    "re": dict(raw="re", obs_raw="re_kpc", log=True, lim=(0.4, 40.0), label=r"$R_{\rm e}$  [kpc]", short="R_e"),
    "fdust": dict(raw="fdust", log=True, lim=(2e-6, 6e-3), cens="fdust_censor", label=r"$M_{\rm dust}\,/\,M_\star$", short="M_dust/M*"),
    "fh2": dict(raw="fh2", log=True, lim=(2e-4, 6e-1), cens="fh2_censor", label=r"$M_{\rm H_2}\,/\,M_\star$", short="M_H2/M*"),
}
"""Part 2's AXES: key -> (raw column, log, limits, floor, censor column, label). The observations use ``obs_raw`` when
given. ``gas_row="fgas"`` makes the fh2 row show the simulation's whole-galaxy gas (obs keep their alpha_CO H2)."""

ISM_GRID = ((("age", "fdust"), ("sigma_e", "fdust"), ("ssfr", "fdust")), (("age", "fh2"), ("sigma_e", "fh2"), ("ssfr", "fh2")))
"""Part 2's GRID (figure H). Figure G of paper_figures Part 6 is ``((("age", "sigma_e"),),)``."""

ISM_DEFAULTS = dict(nbins=6, nmin=30, nmin_small=5, nboot=500, seed=0)
"""Part 2's NBIN_X, NMIN_X, the small-sample fallback, NBOOT and the seed of its ``run_track``."""


def ism_track(frame, xs, ys, nbins=6, nmin=30, nmin_small=5, nboot=500, seed=0, sim=True):
    """The running median of one plane in plot space -> (track DataFrame x/y/lo/hi/n, the x and y plot-space arrays)."""
    from ..stats import running_median
    xr = xs["raw"] if sim else xs.get("obs_raw", xs["raw"])
    yr = ys.get("sim_raw", ys["raw"]) if sim else ys.get("obs_raw", ys["raw"])
    x, y = to_plot_space(xs, frame[xr]), to_plot_space(ys, frame[yr])
    return running_median(x, y, nbins=nbins, nmin=nmin, nboot=nboot, seed=seed, nmin_small=nmin_small), x, y


def view_ism_grid(groups, refs=(), obs=None, grid=ISM_GRID, gas_row="fgas", colour="av", clim=(0.0, 1.4),
                  cmap=("YlGnBu", 0.2, 1.0), points_max=0, axes=None, outdir=None, stem="ism_grid", show=True,
                  verbose=True, **kw):
    """View V7: the ISM grid of ``groups`` -> dict(rows=DataFrame, fig=...).

    ``groups``: ``[(name, frame, style)]`` (style: color, ls, lw, marker, band, label); ``refs``: the same with an
    optional 4th item ``dict(nbins=, nmin=)`` (drawn dotted-style, no band, under the groups; Part 2's m25 reference
    used nbins 4, nmin 3). ``obs``: :func:`obs.ism_observations` (None = none). ``gas_row``: "fgas" = the H2 row shows
    the simulation's M_gas/M* against the observed alpha_CO H2 (Part 2's SIM_GAS_ROW), "fh2" = 1.36 M_H2/M*.
    ``points_max``: a group with at most this many galaxies is also drawn as points (paper_xray 5b). ``axes``: overrides
    of :data:`ISM_AXES`. ``kw``: :data:`ISM_DEFAULTS`. Rows: ``kind`` (model_track / reference / obs_vs_track),
    ``panel``, ``sample``, ``n_gal_group``, ``x``, ``y``, ``y_lo16``, ``y_hi84``, ``n_gal`` in linear units.
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    from scipy.stats import spearmanr
    from .figures import save_figure
    from ..obs import draw_observed_points
    o = dict(ISM_DEFAULTS, **{k: v for k, v in kw.items() if k in ISM_DEFAULTS})
    AX = {k: dict(v) for k, v in ISM_AXES.items()}
    for k, v in (axes or {}).items():
        AX.setdefault(k, {}).update(v)
    if gas_row == "fgas":
        AX["fh2"].update(sim_raw="fgas", label=r"$M_{\rm H_2}/M_\star$ (obs)   $M_{\rm gas}/M_\star$ (sim)",
                         short="M_gas/M* (sim; obs M_H2/M*)")
    cm0 = plt.get_cmap(cmap[0])
    CM = LinearSegmentedColormap.from_list(cmap[0] + "_ism", cm0(np.linspace(cmap[1], cmap[2], 256)))
    NORM = Normalize(*clim)
    cof = lambda v: CM(NORM(float(v))) if np.isfinite(v) else "white"
    O = None
    if obs is not None and len(obs):
        O = obs.copy()
        for key, spec in AX.items():
            r = spec.get("obs_raw", spec["raw"])
            if r in O:
                O[f"_p_{key}"] = to_plot_space(spec, O[r])
    rows = []
    nr, nc = len(grid), max(len(r) for r in grid)
    fig = plt.figure(figsize=(4.9 * nc + 1.6, 4.1 * nr + 2.0))
    outer = fig.add_gridspec(2, 1, height_ratios=[4.1 * nr, 1.3], hspace=0.16)     # the panels, then the legend band
    gs = outer[0].subgridspec(nr, nc, hspace=0.10, wspace=0.08)
    axs = [[fig.add_subplot(gs[i, j]) for j in range(len(grid[i]))] for i in range(nr)]
    lax = fig.add_subplot(outer[1])
    lax.axis("off")
    ngal = {}
    for i, row in enumerate(grid):
        for j, (xk, yk) in enumerate(row):
            ax, xs, ys = axs[i][j], AX[xk], AX[yk]
            pan = f"{xk}_{yk}"
            ax.set_xscale("log" if xs["log"] else "linear"); ax.set_yscale("log" if ys["log"] else "linear")
            ax.set_xlim(*xs["lim"]); ax.set_ylim(*ys["lim"])
            for rf in refs:
                name, frame, st = rf[:3]
                b = dict(o, **(rf[3] if len(rf) > 3 else {}))
                tr, x, y = ism_track(frame, xs, ys, b["nbins"], b["nmin"], b["nmin_small"], b["nboot"], b["seed"])
                ng = int((np.isfinite(x) & np.isfinite(y)).sum())
                if len(tr):
                    draw_track(ax, tr, xs, ys, st.get("color", "0.1"), lw=st.get("lw", 2.2), ls=st.get("ls", (0, (1.2, 1.6))),
                               band=False, zorder=3)
                    ngal[name] = max(ngal.get(name, 0), ng)
                for _, r in tr.iterrows():
                    rows.append(dict(kind="reference", panel=pan, sample=name, n_gal_group=ng, x=float(from_plot_space(xs, r["x"])),
                                     y=float(from_plot_space(ys, r["y"])), y_lo16=float(from_plot_space(ys, r["lo"])),
                                     y_hi84=float(from_plot_space(ys, r["hi"])), n_gal=int(r["n"])))
            tracks = {}
            for name, frame, st in groups:
                tr, x, y = ism_track(frame, xs, ys, o["nbins"], o["nmin"], o["nmin_small"], o["nboot"], o["seed"])
                ok = np.isfinite(x) & np.isfinite(y)
                ng = int(ok.sum())
                rho = spearmanr(x[ok], y[ok]) if ng >= 5 else (np.nan, np.nan)
                if verbose:
                    print(f"  {pan:14s} {name:24s} {ng:4d} galaxies, {len(tr)} track points"
                          + (f"; {ys['short']} {from_plot_space(ys, tr['y'].min()):.3g}-{from_plot_space(ys, tr['y'].max()):.3g} over "
                             f"{xs['short']} {from_plot_space(xs, tr['x'].min()):.3g}-{from_plot_space(xs, tr['x'].max()):.3g}" if len(tr) else "")
                          + f"; Spearman = {rho[0]:+.2f} (p = {rho[1]:.2g})")
                if len(tr):
                    tracks[name] = tr
                    ngal[name] = max(ngal.get(name, 0), ng)
                    draw_track(ax, tr, xs, ys, st.get("color", "k"), lw=st.get("lw", 2.8), ls=st.get("ls", "-"),
                               marker=st.get("marker"), band=st.get("band", True), zorder=4)
                    for _, r in tr.iterrows():
                        rows.append(dict(kind="model_track", panel=pan, sample=name, n_gal_group=ng,
                                         x=float(from_plot_space(xs, r["x"])), y=float(from_plot_space(ys, r["y"])),
                                         y_lo16=float(from_plot_space(ys, r["lo"])), y_hi84=float(from_plot_space(ys, r["hi"])),
                                         n_gal=int(r["n"])))
                if points_max and 0 < ng <= points_max:
                    ax.scatter(from_plot_space(xs, x[ok]), from_plot_space(ys, y[ok]), s=22, c=[st.get("color", "k")],
                               edgecolors="white", linewidths=0.5, alpha=0.85, zorder=4)
            if O is not None:
                draw_observed_points(ax, O, f"_p_{xk}", f"_p_{yk}", to_x=lambda v, s=xs: from_plot_space(s, v),
                                     to_y=lambda v, s=ys: from_plot_space(s, v), color_of=lambda r: cof(r.get(colour, np.nan)),
                                     xcens=xs.get("cens"), ycens=ys.get("cens"))
                if ys.get("cens"):
                    for name, tr in tracks.items():
                        D = O[(O[ys["cens"]] == "det") & np.isfinite(O[f"_p_{xk}"]) & np.isfinite(O[f"_p_{yk}"])
                              & O[f"_p_{xk}"].between(tr["x"].min(), tr["x"].max())]
                        if len(D) >= 3:
                            yt = np.interp(D[f"_p_{xk}"].to_numpy(float), tr["x"].to_numpy(float), tr["y"].to_numpy(float))
                            d = D[f"_p_{yk}"].to_numpy(float) - yt
                            if verbose:
                                print(f"    measured - {name} track over the {len(D)} detections inside its {xs['short']} range: "
                                      f"median {np.median(d):+.2f} dex, 16-84 % [{np.percentile(d, 16):+.2f}, {np.percentile(d, 84):+.2f}]")
                            for (_, r), t, dd in zip(D.iterrows(), yt, d):
                                rows.append(dict(kind="obs_vs_track", panel=pan, sample=r["sample"], id=r["id"], track=name,
                                                 x=float(from_plot_space(xs, r[f"_p_{xk}"])), y=float(from_plot_space(ys, r[f"_p_{yk}"])),
                                                 y_track=float(from_plot_space(ys, t)), offset_dex=float(dd)))
            last, first = (i == nr - 1), (j == 0)
            ax.set_xlabel(xs["label"] if last else "", fontsize=13)
            ax.set_ylabel(ys["label"] if first else "", fontsize=13)
            ax.tick_params(direction="in", top=True, right=True, which="both", labelsize=11, labelbottom=last, labelleft=first)
            for axis, spec in ((ax.yaxis, ys), (ax.xaxis, xs)):
                if spec["log"] and spec["lim"][0] >= 0.1 and spec["lim"][1] < 1e4:
                    axis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    flat = [a for row in axs for a in row]
    if O is not None:
        sm = plt.cm.ScalarMappable(cmap=CM, norm=NORM)
        sm.set_array([])
        cb = fig.colorbar(sm, ax=flat, pad=0.012, extend="max", fraction=0.02, aspect=40)
        cb.set_label(AX.get(colour, {}).get("label", colour) + " of the observed galaxies", fontsize=12)
    h = [Line2D([], [], color=st.get("color", "k"), lw=st.get("lw", 2.8), ls=st.get("ls", "-"), marker=st.get("marker"), ms=7,
                mec="k", mew=0.6, label=f"{st.get('label', name)} (N={ngal.get(name, 0)})") for name, _, st in groups if ngal.get(name)]
    h += [Line2D([], [], color=rf[2].get("color", "0.1"), lw=rf[2].get("lw", 2.2), ls=rf[2].get("ls", (0, (1.2, 1.6))),
                 label=f"{rf[2].get('label', rf[0])} (N={ngal.get(rf[0], 0)})") for rf in refs if ngal.get(rf[0])]
    if O is not None:
        for smp, d in O.groupby("sample", sort=False):
            r = d.iloc[0]
            h.append(Line2D([], [], marker=r["marker"], ls="", ms=np.sqrt(r["size"]) * 0.9, mfc=cof(np.nanmedian(d[colour])),
                            mec=r["edge"], mew=1.2, label=f"{smp} (N={len(d)})"))
    lax.legend(handles=h, loc="lower center", ncol=min(4, len(h)), frameon=False, fontsize=10.5)
    if verbose:
        print("  definitions: tracks = running median in <= {nbins} equal-count x bins of >= {nmin} galaxies (fewer than "
              "{n2}: 4 bins of >= {ns}), band = bootstrap 16-84 %; observed: arrows = upper limits, colour = {c}"
              .format(nbins=o["nbins"], nmin=o["nmin"], n2=2 * o["nmin"], ns=min(o["nmin"], o["nmin_small"]), c=colour)
              + ("; the H2 row: the simulation's whole-galaxy M_gas/M* against the observed alpha_CO H2 (He incl.)"
                 if gas_row == "fgas" else "; the H2 row: 1.36 x the catalogue H2 over M*"))
    if outdir is not None:
        save_figure(fig, stem, outdir=outdir, verbose=verbose)
    if show:
        plt.show()
    return dict(rows=pd.DataFrame(rows), fig=fig)
