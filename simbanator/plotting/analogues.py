"""VIEW A1 — simulated analogues against observed galaxies (one survey per notebook).

``view_analogues(targets, analogues, observed, read, ...)`` draws, for any number of targets:
  'sanity'  the matched properties of the analogues vs the observed value (+ consensus range);
  'sed'     per target the rest-frame stacks per group, placed at the target's redshift (observed-frame
            F_nu), with the CIGALE best model and the photometry; AGN-on twins as extra lines;
  'dust'    the analogue dust masses vs the observed one;
  'av'      the RT A_V of a dusty / dust-free pair vs the observed A_V.
With few targets (<= ``strip_max``) the strips are one panel per target split by group (cis100 /
cis25), with more they are one strip across the targets (almac11; ``hollow`` targets = controls).
Paper style: no titles, numbers printed. The compute lives in ``simbanator.obs.analogues``.
"""
import os

import numpy as np

from ..obs.analogues import group_summary, sed_ratio, stack_group
from ..photometry.attenuation import nulnu_to_fnu_factor

__all__ = ["ANALOGUE_COLORS", "draw_sed_panel", "draw_group_strip", "draw_target_strip", "draw_property_row",
           "view_analogues"]

ANALOGUE_COLORS = {"AGN": "#E69F00", "no_AGN": "#0072B2", "all": "#0072B2", "obs": "k"}
_GROUP_LABEL = {"AGN": "AGN hosts", "no_AGN": "non-AGN hosts", "all": "analogues"}


def _save(fig, outdir, stem, formats=("png", "pdf"), dpi=200):
    if outdir is None:
        return
    os.makedirs(outdir, exist_ok=True)
    for ext in formats:
        fig.savefig(os.path.join(outdir, f"{stem}.{ext}"), dpi=dpi, bbox_inches="tight")


def draw_sed_panel(ax, z, grid, layers, observed=None, show_gal_only=False, max_indiv=40, rng=None,
                   xlim=(0.2, 1000), rest_axis=True):
    """``layers`` = list of dicts ``stack`` (from stack_group), ``color``, ``label``, ``ls`` ('-'),
    ``band`` (True), ``indiv`` (True). Rest-frame nu L_nu -> observed F_nu at ``z``."""
    wobs, fac = nulnu_to_fnu_factor(grid, z)
    rng = rng or np.random.default_rng(7)
    for L in layers:
        S = L["stack"]
        if S is None:
            continue
        c = L["color"]
        if L.get("indiv", True) and max_indiv:
            idx = np.arange(len(S["curves"]))
            if idx.size > max_indiv:
                idx = rng.choice(idx, max_indiv, replace=False)
            for cv in S["curves"][idx]:
                ax.plot(wobs, cv * fac, color=c, lw=0.6, alpha=0.15)
        if L.get("band", True):
            ax.fill_between(wobs, S["lo"] * fac, S["hi"] * fac, color=c, alpha=0.28, lw=0)
        ax.plot(wobs, S["med"] * fac, color=c, lw=2, ls=L.get("ls", "-"), label=L["label"])
    ylim = None
    if observed is not None:
        O = observed
        if O.get("model_wl") is not None:
            ax.plot(O["model_wl"], O["model_tot"], color="k", lw=1.6, label="CIGALE best model")
            if show_gal_only:
                ax.plot(O["model_wl"], O["model_gal"], color="k", lw=1.4, ls="--", label="CIGALE without the AGN")
        e = np.asarray(O["phot_e"], float)
        ax.errorbar(O["phot_wl"], O["phot_f"], yerr=None if not np.isfinite(e).any() else np.abs(e), fmt="o", ms=6,
                    mfc="w", mec="k", ecolor="k", elinewidth=1, capsize=2, zorder=5, label="observed photometry")
        fin = np.asarray(O["phot_f"], float)
        fin = fin[np.isfinite(fin) & (fin > 0)]
        if fin.size:
            ylim = (fin.min() / 3e2, fin.max() * 3e2)
    ax.set(xscale="log", yscale="log", xlim=xlim, xlabel=r"observed-frame wavelength [$\mu$m]", ylabel=r"$F_\nu$ [mJy]")
    if ylim:
        ax.set_ylim(*ylim)
    if rest_axis:
        axt = ax.secondary_xaxis("top", functions=(lambda x, _z=z: x / (1 + _z), lambda x, _z=z: x * (1 + _z)))
        axt.set_xlabel(r"rest-frame wavelength [$\mu$m]")
    ax.grid(alpha=0.2, which="both", lw=0.5)
    ax.legend(loc="lower center", fontsize=9, frameon=False)


def draw_group_strip(ax, summaries, obs=None, colors=ANALOGUE_COLORS, rng=None, jitter=0.16):
    """Groups side by side with the observed point in the middle. ``summaries`` = group_summary output;
    ``obs`` = dict(value, err, upper) or None."""
    rng = rng or np.random.default_rng(4)
    xs = np.arange(len(summaries), dtype=float)
    if obs is not None and len(summaries) == 2:
        xs = np.array([0.0, 1.0])
    for x0, s in zip(xs, summaries):
        y, c = s["values"], colors.get(s["group"], "0.4")
        ax.plot(x0 + rng.uniform(-jitter, jitter, y.size), y, "o", ms=4.5, color=c, alpha=0.45, mec="none")
        if y.size:
            ax.hlines(s["med"], x0 - 0.24, x0 + 0.24, color=c, lw=2.5)
            ax.vlines(x0 - 0.24, s["p16"], s["p84"], color=c, lw=1.2)
    ticks, labels = list(xs), [_GROUP_LABEL.get(s["group"], s["group"]).replace(" ", "\n", 1) for s in summaries]
    if obs is not None and np.isfinite(obs.get("value", np.nan)):
        xo = 0.5 if len(summaries) == 2 else xs[-1] + 1
        if obs.get("upper"):
            ax.errorbar(xo, obs["value"], yerr=[[0.0], [0.0]], uplims=True, fmt="s", ms=9, color="k", capsize=4)
        else:
            ax.errorbar(xo, obs["value"], yerr=obs.get("err"), fmt="s", ms=9, color="k", capsize=4)
        ticks.append(xo)
        labels.append("observed")
    ax.set(xticks=ticks, xticklabels=labels, xlim=(min(ticks) - 0.5, max(ticks) + 0.5))
    ax.grid(alpha=0.2, axis="y", lw=0.5)


def draw_target_strip(ax, values, obs, hollow=(), color="#0072B2", rng=None):
    """One column per target: the analogue values (``{tid: array}``), their median, the observed value
    (``{tid: float}``; hollow marker for ``hollow`` targets = controls)."""
    from matplotlib.lines import Line2D
    rng = rng or np.random.default_rng(4)
    tids = list(values)
    for x, tid in enumerate(tids):
        y = np.asarray(values[tid], float)
        y = y[np.isfinite(y)]
        ax.plot(np.full(y.size, x) + rng.uniform(-0.15, 0.15, y.size), y, "o", ms=3, color=color, alpha=0.4, mec="none")
        if y.size:
            ax.hlines(np.median(y), x - 0.25, x + 0.25, color=color, lw=2)
        if np.isfinite(obs.get(tid, np.nan)):
            st = dict(mfc="none", mec="k", mew=1.3) if tid in hollow else dict(mfc="k", mec="k", mew=0.8)
            ax.plot(x, obs[tid], "s", ms=7, color="k", **st)
    ax.set(xticks=range(len(tids)), xticklabels=tids)
    ax.tick_params(axis="x", rotation=60)
    ax.grid(alpha=0.2, axis="y", lw=0.5)
    ax.legend(handles=[Line2D([], [], ls="none", marker="s", ms=6, mfc="k", mec="k", label="observed (target)"),
                       Line2D([], [], ls="none", marker="s", ms=6, mfc="none", mec="k", mew=1.3, label="observed (control)")],
              frameon=False, fontsize=9, loc="best")


def draw_property_row(axes, A, target, props, ranges=None, pool=None, by="AGN_CLASS", colors=ANALOGUE_COLORS):
    """One row of histograms: the analogues (and the ``pool`` they came from) per matched property;
    ``props`` = [(column, xlabel, target key)], ``ranges`` = {target key: (lo, hi)} (+ '<key>_alt')."""
    from ..io.tables import as_str
    ranges = ranges or {}
    lab = as_str(A[by]) if by in A.colnames else None
    for ax, (col, xlabel, tkey) in zip(axes, props):
        x = np.asarray(A[col], float)
        obs_val, alt = float(target.get(tkey, np.nan)), ranges.get(f"{tkey}_alt")
        ref = np.asarray(pool[col], float) if pool is not None else x
        vals = [v for v in (np.nanmin(ref), np.nanmax(ref), obs_val, alt) if v is not None and np.isfinite(v)]
        lo, hi = min(vals), max(vals)
        pad = 0.06 * (hi - lo) if hi > lo else 0.1
        bins = np.linspace(lo - pad, hi + pad, 25)
        ax.hist(ref, bins=bins, color="0.85", label="pool" if pool is not None else "all analogues")
        if lab is not None and pool is None:
            for g in ("no_AGN", "AGN"):
                ax.hist(x[lab == g], bins=bins, histtype="step", lw=1.8, color=colors[g], label=_GROUP_LABEL[g])
        elif pool is not None:
            ax.hist(x, bins=bins, color=colors["no_AGN"], alpha=0.75, label="analogues")
        if tkey in ranges and ranges[tkey] is not None:
            ax.axvspan(*ranges[tkey], color="k", alpha=0.12, lw=0, label="observed range")
        if np.isfinite(obs_val):
            ax.axvline(obs_val, color="k", lw=1.6, label="observed")
        if alt is not None:
            ax.axvline(alt, color="k", lw=1.4, ls=":", label="alternative solution")
        ax.axvline(float(np.nanmedian(x)), color="crimson", lw=1.4, ls="--", label="analogue median")
        ax.set_xlabel(xlabel)


def view_analogues(targets, analogues, observed, read, *, grid, figures=("sanity", "sed", "dust", "av"),
                   by="AGN_CLASS", groups=("no_AGN", "AGN"), colors=ANALOGUE_COLORS, rescale=(False,),
                   twins=None, av_pair=None, obs_dust=None, obs_av=None, obs_ranges=None, pool=None,
                   props=None, snap=None, hollow=(), strip_max=4, max_indiv=40, outdir=None, prefix="",
                   name=lambda tid: tid, show=True, verbose=True):
    """The analogue figures of one survey.

    targets   {tid: dict(z, logm, age_gyr, agn (bool, draws CIGALE without the AGN), ...)}
    analogues {tid: Table} with ``by``, LOG_MSTAR, LOG_MDUST, SNAPSHOT / GROUPID_SNAPSHOT (or ``snap=`` +
              ``gid_col`` via the table having GROUPID_SNAPSHOT; cis25: rename gal_id first)
    observed  {tid: observed_sed(...)}; ``read`` = the dust-on SED reader (obs.analogues.sed_reader)
    twins     {label: (reader, ls)} drawn for the AGN group only (AGN-on runs of the same galaxies)
    av_pair   (read_dusty, read_free) for 'av'; obs_dust / obs_av = {tid: dict(value, err, upper)}
    rescale   iterable of bools: mass-rescale to the target's logm (one figure each)
    Returns dict of the summaries (Tables) and the stacks."""
    import matplotlib.pyplot as plt
    from astropy.table import Table
    out = dict(stacks={}, ratios={})
    tids = [t for t in targets if t in analogues]
    few = len(tids) <= strip_max
    obs_ranges = obs_ranges or {}

    if "sanity" in figures:
        props = props or [("LOG_MSTAR", r"$\log\,M_\star\,[M_\odot]$", "logm"), ("AGE_STAR", "mass-weighted age [Gyr]", "age_gyr")]
        fig, axes = plt.subplots(len(tids), len(props), figsize=(4.4 * len(props), 3.6 * len(tids)), squeeze=False)
        for i, tid in enumerate(tids):
            draw_property_row(axes[i], analogues[tid], targets[tid], props, obs_ranges.get(tid), pool=pool, by=by, colors=colors)
            axes[i, 0].set_ylabel(f"{name(tid)}\nN")
            if verbose:
                for col, _, tkey in props:
                    x = np.asarray(analogues[tid][col], float)
                    print(f"{tid} {col:9s}: obs {float(targets[tid].get(tkey, np.nan)):6.2f} | analogue median "
                          f"{np.nanmedian(x):6.2f} (N={x.size})")
        axes[0, -1].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        _save(fig, outdir, f"{prefix}analogue_property_sanity")
        plt.show() if show else plt.close(fig)

    if "sed" in figures:
        for rs in rescale:
            for tid in tids:
                if tid not in observed:
                    continue
                T, A = targets[tid], analogues[tid]
                lt = T["logm"] if rs else None
                lab = np.asarray([str(x) for x in A[by]])
                layers = []
                for g in groups:
                    G = A[lab == g]
                    S = stack_group(G, read, grid, logm_target=lt, snap=snap) if len(G) else None
                    out["stacks"][(tid, g, rs)] = S
                    if S is None:
                        continue
                    los = "" if S["n"] == S["n_gal"] else f" x {S['n'] // max(S['n_gal'], 1)} los"
                    layers.append(dict(stack=S, color=colors.get(g, "0.4"),
                                       label=f"SIMBA {_GROUP_LABEL.get(g, g)} (N={S['n_gal']}{los})"))
                    if verbose and S["n_missing"]:
                        print(f"  [{tid}/{g}] {S['n_missing']}/{len(G)} without a complete RT (skipped)")
                    if g == "AGN":
                        for tl, (tread, ls) in (twins or {}).items():
                            SA = stack_group(G, tread, grid, logm_target=lt, snap=snap)
                            if SA is None:
                                continue
                            layers.append(dict(stack=SA, color=colors.get(g), ls=ls, band=False, indiv=False,
                                               label=f"SIMBA AGN hosts, AGN-on {tl} (N={SA['n_gal']})"))
                            out["ratios"][(tid, tl, rs)] = r = sed_ratio(SA, S, grid)
                            if verbose:
                                print(f"  [{tid}] {tl} / AGN-off: " + "  ".join(f"{w:g} um {v:.3f}" for w, v in r.items()))
                fig, ax = plt.subplots(figsize=(9, 6.5))
                draw_sed_panel(ax, T["z"], grid, layers, observed[tid], show_gal_only=bool(T.get("agn")), max_indiv=max_indiv)
                fig.tight_layout()
                _save(fig, outdir, f"{prefix}sed_analogues_{tid}{'_massrescaled' if rs else ''}")
                plt.show() if show else plt.close(fig)

    for key, col, ylabel, obs_vals in (("dust", "LOG_MDUST", r"$\log\,M_{\rm dust}\,[M_\odot]$", obs_dust),
                                       ("av", "AV_RT", r"$A_V$ [mag]", obs_av)):
        if key not in figures:
            continue
        if key == "av":
            if av_pair is None:
                continue
            from ..obs.analogues import av_of_pair
            for tid in tids:
                A = analogues[tid]
                A["AV_RT"] = [np.nan if (v := av_of_pair(*av_pair, snap if snap is not None else r["SNAPSHOT"],
                                                          r["GROUPID_SNAPSHOT"])) is None else v for r in A]
                if verbose:
                    print(f"{tid}: {int(np.isnan(np.asarray(A['AV_RT'], float)).sum())} analogue(s) without the RT pair")
        obs_vals = obs_vals or {}
        rows = []
        if few:
            fig, axes = plt.subplots(1, len(tids), figsize=(5.5 * len(tids), 5), sharey=True, squeeze=False)
            for ax, tid in zip(axes[0], tids):
                S = group_summary(analogues[tid], col, by=by, groups=groups, target=tid)
                draw_group_strip(ax, S, obs_vals.get(tid), colors)
                ax.text(0.03, 0.97, name(tid), transform=ax.transAxes, va="top", fontsize=11)
                rows += S
            axes[0, 0].set_ylabel(ylabel)
        else:
            fig, ax = plt.subplots(figsize=(max(9, 0.5 * len(tids)), 5))
            draw_target_strip(ax, {t: analogues[t][col] for t in tids},
                              {t: (obs_vals.get(t) or {}).get("value", np.nan) for t in tids}, hollow=hollow)
            ax.set_ylabel(ylabel)
            for tid in tids:
                rows += group_summary(analogues[tid], col, by=None, target=tid)
        fig.tight_layout()
        _save(fig, outdir, f"{prefix}{'dust_mass' if key == 'dust' else 'av'}_analogues")
        plt.show() if show else plt.close(fig)
        tab = Table([{k: v for k, v in r.items() if k != "values"} for r in rows])
        out[key] = tab
        if verbose:
            tab.pprint(max_width=-1, max_lines=-1)
            for tid in tids:
                o = obs_vals.get(tid)
                if o:
                    print(f"observed {tid}: {o['value']:.2f}" + (" (upper limit)" if o.get("upper") else
                                                                 f" +/- {o.get('err', np.nan):.2f}"))
    return out
