"""Views V3 + V5: a division in the resolved (particle-level) products, drawn (numbers: :mod:`simbanator.particles.resolved`).

V5 (:func:`view_closeup`, starburst_vs_aging Part 7) = :func:`view_sequences` (the critical points in the core /
outskirt zones) + :func:`view_resolved` with the close-up settings.

:func:`view_resolved` is the one call a notebook makes: (A) the radial anatomy per annulus and (B) the K-S plane
with the ALMA-C11 quiescent galaxies, then (C) printed: the offset from the reference relation at each critical
point, tau_q and the burst before the SFT per side. Paper style (no titles, the run name in full, the
diagnostics printed). The pieces (``draw_*``) take an axis and a table, so a notebook can rearrange them.
"""
import numpy as np

from ..particles import resolved as RV
from .division import RUN_NAME, SIDE_COLORS

__all__ = ["PROFILE_LABEL", "STAGE_MARKER", "STAGE_LABEL", "draw_profile", "draw_ks_walk", "view_resolved",
           "draw_sequences", "view_sequences", "view_closeup"]

PROFILE_LABEL = {
    "A_V": (r"$A_V$ [mag]", "log"),
    "fdust_ap": (r"$M_{\rm dust}/M_\star$", "log"),
    "fH2_ap": (r"$M_{\rm H_2}/M_\star$", "log"),
    "fgas_ap": (r"$M_{\rm gas}/M_\star$", "log"),
    "sig_dust": (r"$\Sigma_{\rm dust}$ [M$_\odot$ kpc$^{-2}$]", "log"),
    "ssfr_ap": (r"sSFR [yr$^{-1}$]", "log"),
    "dh2_ann": (r"$M_{\rm dust}/M_{\rm H_2}$", "log"),
    "age_ap": ("stellar age [Gyr]", "lin"),
    "kappa_gas": (r"$\kappa_{\rm rot}^{\rm gas}$", "kappa"),
    "kappa_H2": (r"$\kappa_{\rm rot}^{\rm H_2}$", "kappa"),
    "kappa_star": (r"$\kappa_{\rm rot}^{\star}$", "kappa"),
}
"""Each radial-anatomy panel -> (axis label, kind: log / lin / kappa)."""

STAGE_MARKER = {"sf_peak": "*", "agn_ign": "^", "jet_on": "v", "sft": "s", "qt": "D", "end": "o", "anchor": "o",
                "gas_min": "X"}
STAGE_LABEL = {"sf_peak": "SF peak", "agn_ign": "ignition", "jet_on": "jet", "sft": "SFT", "qt": "QT",
               "post_quench": "post-q", "gas_min": "gas min", "anchor": "anchor", "end": "end"}
SF_COLOR = "0.62"
OBS_COLOR, OBS_EDGE = "#e7298a", "#3b0f2a"


def _colors(values, colors=None):
    colors = dict(colors or {})
    out = {RV.SF_GROUP: colors.get(RV.SF_GROUP, SF_COLOR)}
    for i, v in enumerate([v for v in values if v != RV.SF_GROUP]):
        out[v] = colors.get(v, SIDE_COLORS[i % len(SIDE_COLORS)])
    return out


def draw_profile(ax, P, q, colors, ssfr_min=None):
    """One radial-anatomy panel: per group the median galaxy per annulus and its bootstrap band (the SF controls
    thinner). Returns ``{group: max N}``."""
    d = P[P["quantity"] == q]
    groups = list(dict.fromkeys(d["group"]))
    nmax = {}
    for gi, v in enumerate(groups):
        e = d[d["group"] == v]
        x = np.arange(len(e)) + (gi - (len(groups) - 1) / 2) * 0.075
        m, lo, hi = (e[c].to_numpy(float) for c in ("med", "lo", "hi"))
        ok = np.isfinite(m)
        nmax[v] = int(e["n_gal"].max()) if len(e) else 0
        if ok.any():
            sf = v == RV.SF_GROUP
            ax.fill_between(x[ok], lo[ok], hi[ok], color=colors[v], alpha=0.15, lw=0)
            ax.plot(x[ok], m[ok], "o-", color=colors[v], ms=4.5, mec="k", mew=0.4, lw=1.3 if sf else 1.9)
    lab, kind = PROFILE_LABEL.get(q, (q, "lin"))
    if kind == "log":
        ax.set_yscale("log")
    if q == "ssfr_ap" and ssfr_min:                      # the floor a dead annulus sits on
        ax.axhline(ssfr_min, color="0.45", lw=0.9, ls=":")
        ax.set_ylim(bottom=0.55 * ssfr_min)
    if kind == "kappa":                                  # isotropic (1/3) and rotation-supported (0.5)
        ax.axhline(1 / 3, color="0.3", lw=1.0, ls="--")
        ax.axhline(0.5, color="0.3", lw=0.8, ls=":")
        ax.set_ylim(0, 1)
    if len(d):
        xl = list(dict.fromkeys(d["x_label"]))
        ax.set_xticks(np.arange(len(xl)))
        ax.set_xticklabels(xl, fontsize=10)
    ax.set_ylabel(lab, fontsize=12)
    ax.grid(alpha=0.25, lw=0.5)
    return nmax


def _clip(ann, ax):
    """An annotation arrow clipped to the axes (a stage median outside the frame must not draw past it)."""
    if getattr(ann, "arrow_patch", None) is not None:
        ann.arrow_patch.set_clip_path(ax.patch)
    return ann


def _limit_arrow(ax, x, y, c, alpha, shrink):
    _clip(ax.annotate("", xy=(x + 0.22, y + 0.22), xytext=(x, y), zorder=6, annotation_clip=False,
                      arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, alpha=alpha, mutation_scale=9, shrinkA=shrink,
                                      shrinkB=0)), ax)


def draw_ks_walk(ax, W, colors, overlay=True):
    """(B): per group the stage medians joined in time order (arrows at the midpoints), the other representation
    faded and dashed; a slope-1 lower-limit arrow where more than half of a stage's galaxies are unresolved on the
    observed representation."""
    obs_main = W.attrs.get("main") == "observed"
    if "x" not in W:
        return
    for v in dict.fromkeys(W["group"]):
        d = W[(W["group"] == v) & np.isfinite(W["x"].to_numpy(float))]
        if not len(d):
            continue
        c = colors[v]
        mx, my = d["x"].to_numpy(float), d["y"].to_numpy(float)
        for st, x_, y_, fu in zip(d["stage"], mx, my, d["f_unres"]):
            ax.scatter(x_, y_, s=200 if st == "sf_peak" else 110, marker=STAGE_MARKER.get(st, "o"), c=c,
                       edgecolors="k", linewidths=0.8, zorder=6)
            if obs_main and fu > 0.5:
                _limit_arrow(ax, x_, y_, c, 0.9, 7)
        if len(d) >= 2:
            ax.plot(mx, my, "-", color=c, lw=2.6, zorder=5)
            for i in range(len(d) - 1):
                _clip(ax.annotate("", xy=(0.5 * (mx[i] + mx[i + 1]), 0.5 * (my[i] + my[i + 1])), xytext=(mx[i], my[i]),
                                  zorder=5, annotation_clip=False,
                                  arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6, alpha=0.9, mutation_scale=16, shrinkA=6,
                                                  shrinkB=0)), ax)
            if overlay:
                ox, oy = d["x_alt"].to_numpy(float), d["y_alt"].to_numpy(float)
                ok = np.isfinite(ox) & np.isfinite(oy)
                ax.plot(ox[ok], oy[ok], "--", color=c, lw=1.2, alpha=0.45, zorder=3)
                ax.scatter(ox[ok], oy[ok], s=26, marker="o", c=c, alpha=0.45, lw=0, zorder=3)
                if not obs_main:
                    for xo, yo, fu in zip(ox, oy, d["f_unres"]):
                        if np.isfinite(xo) and fu > 0.5:
                            _limit_arrow(ax, xo, yo, c, 0.45, 3)


def view_resolved(labels, label, box="cis25", F=None, R=None, order=None, names=None, colors=None,
                  quantities=RV.PROFILE_QUANTITIES, stages=RV.KS_STAGES, aperture="R50_H2", sfr="logSigmaSFR",
                  cls="_pt", rel="B08", beam_kpc=3.8, uv_min_kpc=1.6, main="intrinsic", overlay=True, tail=True,
                  xlim=(0.0, 4.0), ylim=(-3.2, 2.0), obs="almac11/ks_table.csv", sf_cloud=False, sf_controls=True,
                  nstar_min=20, sfr_col="sfr100", ssfr_min=1e-13, tail_extra=None, galaxy_tracks=False, faint=(),
                  regions=False, paths=None, outdir=None, stem="resolved", show=True, verbose=True, **kw):
    """View V3: the division ``label`` of the table ``labels`` (``snap`` = the anchor, ``gal_id``) in the resolved
    products of ``box`` -> dict(tables=..., figs=...).

    (A) the radial anatomy (``quantities``, :data:`particles.resolved.PROFILE_QUANTITIES`) with the m25 star-forming
    controls (``sf_controls``); (B) the K-S plane in ``aperture`` through ``stages``, the solid track ``main``
    ("intrinsic" | "observed", the two-tier ``beam_kpc`` / ``uv_min_kpc`` rule), the other faded (``overlay``),
    the galaxies larger than the beam (``tail``, with the columns of ``tail_extra`` printed), the ALMA-C11 table
    ``obs`` (a data file; None = no observations), one relation ``rel``; (C) printed: the offsets from ``rel``,
    and, with V1's ``F`` / ``R`` of the same box, tau_q and the burst before the SFT per side. ``paths``:
    product-file overrides (``{name: file}``, as in :func:`particles.resolved.annulus_table`; ``"ks_tracks"`` and
    ``"powderday_selection"`` too). ``galaxy_tracks``: every galaxy's own intrinsic track, thin, under the medians;
    ``faint``: more relations drawn faintly (e.g. ``("K98",)``); ``regions``: count where each side's tracks end
    w.r.t. ``rel`` (V5). ``kw``: :data:`particles.resolved.V3_DEFAULTS`.
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from .figures import save_figure
    from ..obs import relation, draw_relation, overlay_ks_observations
    o = {k: v for k, v in kw.items() if k in RV.V3_DEFAULTS}
    paths = dict(paths or {})
    keys = RV.label_map(labels, label)
    sides = RV.group_order(keys, order, names)
    cl = _colors([v for v, _ in sides], colors)
    nm = dict(sides)
    T, figs = {}, {}
    run = RUN_NAME.get(box, box)

    def _save(fig, name):
        if outdir is not None:
            save_figure(fig, name, outdir=outdir, verbose=verbose)
        if show:
            plt.show()

    if verbose:
        print(f"V3 {run}: {len(keys)} labelled anchors: " + ",  ".join(
            f"{n} {sum(1 for x in keys.values() if x == v)}" for v, n in sides))

    # ── (A) the radial anatomy ──
    RF = RV.annulus_table(box, sfr_col=sfr_col, nstar_min=nstar_min, ssfr_min=ssfr_min, paths=paths, verbose=verbose)
    sfk = RV.sf_control_keys(box, path=paths.get("powderday_selection")) if sf_controls else set()
    both = sfk & set(keys)
    if both:
        print(f"  V3 (A): WARNING {len(both)} labelled anchors are also star-forming controls; they are drawn in their "
              "side, not in the controls (label the quenched anchors only)")
    T["annulus"] = RF
    T["profiles"] = P = RV.radial_profiles(RF, keys, sfk, quantities=quantities, order=order, names=names, **o)
    qs = list(dict.fromkeys(P["quantity"]))
    nc = (len(qs) + 1) // 2
    fig, axs = plt.subplots(2, nc, figsize=(3.6 * nc, 7.3), squeeze=False, constrained_layout=True)
    nmax = {}
    for i, q in enumerate(qs):
        ax = axs[i // nc, i % nc]
        for k, n in draw_profile(ax, P, q, cl, ssfr_min=RF.attrs.get("ssfr_min")).items():
            nmax[k] = max(nmax.get(k, 0), n)
        if i // nc == 1:
            ax.set_xlabel("annulus [kpc]", fontsize=12)
    for i in range(len(qs), 2 * nc):
        axs[i // nc, i % nc].axis("off")
    pn = dict(nm, **{RV.SF_GROUP: "star-forming controls"})
    order_a = ([RV.SF_GROUP] if sfk else []) + [v for v, _ in sides]
    axs[0, 0].legend(handles=[Line2D([], [], color=cl[v], marker="o", ms=4.5, mec="k", mew=0.4,
                                     lw=1.3 if v == RV.SF_GROUP else 1.9, label=pn[v]) for v in order_a],
                     frameon=False, fontsize=9)
    axs[0, -1].text(0.97, 0.96, run, transform=axs[0, -1].transAxes, ha="right", va="top", fontsize=11)
    figs["profiles"] = fig
    if verbose:
        print(f"V3 (A) {run}: N galaxies (max over annuli) " + ",  ".join(f"{pn[v]} {nmax.get(v, 0)}" for v in order_a)
              + f"; each galaxy = its sightline median, band = bootstrap 16-84 % of the median ({len(RF)} rows).")
        if "ssfr_ap" in qs:
            print(f"    sSFR = {RF.attrs.get('sfr_col')} of the annulus over its M*; dotted = the {ssfr_min:g} floor "
                  f"(no SF). kappa panels: dashed = isotropic 1/3, dotted = rotation-supported 0.5.")
    _save(fig, f"{stem}_profiles_{box}")

    # ── (B) the K-S plane ──
    K = RV.ks_table(box, aperture=aperture, sfr=sfr, cls=cls, beam_kpc=beam_kpc, uv_min_kpc=uv_min_kpc,
                    path=paths.get("ks_tracks"))
    T["ks"] = K
    T["walk"] = W = RV.ks_walk(K, keys, stages=stages, main=main, order=order, names=names, **o)
    has_beam = bool(beam_kpc) and aperture == "R50_H2"
    fig, ax = plt.subplots(figsize=(9.6, 7.0), constrained_layout=True)
    xs = np.linspace(xlim[0] - 1.0, xlim[1] + 1.0, 60)
    h_rel = draw_relation(ax, rel, xs, lw=1.5)
    h_faint = [draw_relation(ax, k, xs, band=False, lw=0.9, alpha=0.55) for k in faint]
    if sf_cloud:
        m = (K["pop"] == "SF") & np.isfinite(K["x"]) & np.isfinite(K["y"])
        ax.scatter(K.loc[m, "x"], K.loc[m, "y"], s=7, c="0.72", alpha=0.30, lw=0, zorder=1, rasterized=True)
    if galaxy_tracks:                                     # every galaxy's own track, thin, in stage order
        gg = np.array([keys.get(k) for k in K["key"]], dtype=object)
        for v, _ in sides:
            m = (K["pop"].to_numpy() == "Q") & np.array([x is not None and x == v for x in gg], bool) & K["stage"].isin(stages).to_numpy()
            for _, d in K[m].groupby("gkey"):
                d = d.iloc[np.argsort([list(stages).index(s_) for s_ in d["stage"]])]
                ok = np.isfinite(d["x"].to_numpy(float)) & np.isfinite(d["y"].to_numpy(float))
                if ok.sum() >= 2:
                    ax.plot(d["x"].to_numpy(float)[ok], d["y"].to_numpy(float)[ok], "-", color=cl[v], lw=0.8, alpha=0.4, zorder=3)
    draw_ks_walk(ax, W, cl, overlay=overlay and has_beam)
    TL = None
    if tail and has_beam:
        T["tail"] = TL = RV.ks_tail(K, keys, beam_kpc=beam_kpc, extra=tail_extra)
        for _, r in TL.iterrows():
            yt = r["y_obs"] if np.isfinite(r["y_obs"]) else ylim[0] + 0.15          # no SF: parked on the floor
            ax.scatter(r["x_obs"], yt, s=75, marker="P", c=cl.get(r["group"], "0.5") if r["group"] is not None else "0.5",
                       edgecolors="k", linewidths=0.7, zorder=7)
    hh = []
    OB = None
    if obs:
        from ..io.paths import data_file
        p = paths.get("obs") or str(data_file(obs))
        try:
            OB = pd.read_csv(p)
            OB = OB[OB["co_det"].astype(bool) & np.isfinite(OB["logSigmaH2"])].reset_index(drop=True)
            hh += overlay_ks_observations(ax, OB, ylim, color=OBS_COLOR, edge=OBS_EDGE)
        except FileNotFoundError:
            print(f"  V3 (B): {p} missing — the observed points are skipped")
    obs_main = W.attrs.get("main") == "observed"
    hl = [Line2D([], [], color=cl[v], lw=2.4, label=n) for v, n in sides]
    hl += [Line2D([], [], ls="", marker=STAGE_MARKER.get(s, "o"), ms=8, mfc="0.55", mec="k", label=STAGE_LABEL.get(s, s))
           for s in stages]
    hl += [Line2D([], [], color=h_rel[0].get_color(), lw=1.5, ls=h_rel[0].get_linestyle(), label=h_rel[1])]
    for h, lab in h_faint:
        h.set_label(lab + " (reference)")
        hl.append(h)
    if sf_cloud:
        hl.append(Line2D([], [], ls="", marker="o", ms=5, mfc="0.65", mec="none", label="m25 star-forming controls"))
    if has_beam:
        solid = dict(lw=2.0, ls="-", alpha=1.0, ms=6, mec="k")
        faded = dict(lw=1.2, ls="--", alpha=0.5, ms=4, mec="none")
        hl += [Line2D([], [], color="0.4", marker="o", label="as ALMA-C11 would measure it",
                      **(solid if obs_main else faded))]
        if overlay or not obs_main:
            hl += [Line2D([], [], color="0.4", marker="o", label=r"intrinsic: $R = R_{50}({\rm H_2})$",
                          **(faded if obs_main else solid))]
        if tail:
            hl += [Line2D([], [], ls="", marker="P", ms=8, mfc="0.6", mec="k",
                          label=rf"$R_{{50}}({{\rm H_2}}) > {beam_kpc:g}$ kpc")]
    for h, lab in hh:
        h.set_label(lab)
        hl.append(h)
    ax.legend(handles=hl, loc="upper left", frameon=False, fontsize=8.5, ncol=2)
    ax.set_xlabel(r"$\log(\Sigma_{\rm H_2}/M_\odot\,{\rm pc}^{-2})$", fontsize=13)
    ax.set_ylabel(r"$\log(\Sigma_{\rm SFR}/M_\odot\,{\rm yr}^{-1}\,{\rm kpc}^{-2})$", fontsize=13)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.tick_params(direction="in", top=True, right=True)
    ax.grid(alpha=0.15, lw=0.6)
    ax.text(0.97, 0.04, run, transform=ax.transAxes, ha="right", va="bottom", fontsize=12)
    figs["ks"] = fig
    if verbose:
        rule = ((f"R = R50 if >= {uv_min_kpc:g} kpc (uv fit), else the {beam_kpc:g} kpc limit" if uv_min_kpc
                 else f"R = max(R50, {beam_kpc:g} kpc)") if has_beam else "no beam")
        print(f"V3 (B) {run}: aperture {aperture} (0.5 M / pi R^2, x1.36 He), {sfr}; solid = {W.attrs.get('main')}, "
              f"faded = the other; beam rule: {rule}. Stage medians (N galaxies):")
        for v, n in sides:
            d = W[(W["group"] == v)]
            print(f"    {n:28s} " + "  ".join(
                f"{STAGE_LABEL.get(r['stage'], r['stage'])} ({r['n_gal']})" + (
                    f" {r['x_int']:.2f},{r['y_int']:.2f}" if np.isfinite(r.get("x_int", np.nan)) else " n/a")
                for _, r in d.iterrows()))
        if has_beam:
            print("    at 'end', log Sigma_H2 observed | intrinsic; unresolved fraction; median R50(H2):")
            for v, n in sides:
                e = W[(W["group"] == v) & (W["stage"] == "end")]
                if len(e) and np.isfinite(e["x"].iloc[0] if "x" in e else np.nan):
                    r = e.iloc[0]
                    print(f"      {n:28s} {r['x_obs']:5.2f} | {r['x_int']:5.2f};  {100 * r['f_unres']:3.0f} % unresolved;  "
                          f"R50 {r['r50']:.2f} kpc  (N={r['n_gal']})")
        if TL is not None:
            print(f"    larger than the beam at 'end' (R50(H2) > {beam_kpc:g} kpc): {len(TL)} of {TL.attrs['n_end']} "
                  "anchor rows" + (":" if len(TL) else ""))
            xc = [c for c in (tail_extra.columns if tail_extra is not None else []) if c not in ("snap", "gal_id")]
            for _, r in TL.iterrows():
                print(f"      {r['gkey']:>10s}  {nm.get(r['group'], 'unlabelled'):28s} R50 {r['r50']:5.2f} kpc  "
                      + "".join(f"{c} {r[c]:+.2f}  " for c in xc)
                      + f"log Sigma_H2 {r['x_obs']:.2f}  log Sigma_SFR "
                      + (f"{r['y_obs']:.2f}" if np.isfinite(r["y_obs"]) else "no SF"))
        if OB is not None:
            print(f"    observed: ALMA-C11 QGs with CO detections, N = {len(OB)} (open = unresolved, Sigma lower limits)")
    _save(fig, f"{stem}_ks_{box}")

    # ── (C) printed: the offsets, tau_q, the burst ──
    T["offsets"] = OF = RV.ks_offsets(K, keys, rel=rel, stages=stages, order=order, names=names, **o)
    if verbose:
        R_ = relation(rel)
        print(f"V3 (C) {run}: offset from {rel} at each critical point (median galaxy, censored SFRs dropped, intrinsic "
              f"apertures; above = a burst, below = a dying disc, +-{R_['sig']:.2f} dex = the relation's scatter):")
        for v, n in sides:
            d = OF[OF["group"] == v]
            print(f"    {n:28s} " + "  ".join(f"{STAGE_LABEL.get(s, s)} {m:+.2f}" if np.isfinite(m) else f"{STAGE_LABEL.get(s, s)} n/a"
                                            for s, m in zip(d["stage"], d["med"])))
    if regions:
        T["regions"] = RG = RV.ks_regions(K, keys, rel=rel, order=order, names=names)
        if verbose:
            print(f"V3 (C) {run}: where the tracks end w.r.t. {rel} +- {relation(rel)['sig']:g} dex ({aperture}):")
            for _, r in RG.iterrows():
                print(f"    {r['name']:28s} N={r['n']:3d}: below {r['below']}, on {r['within']}, above {r['above']}, "
                      f"censored/undefined {r['censored']}")
    if F is not None:
        FF = F.copy()
        FF["_grp"] = [keys.get((int(s), int(g))) for s, g in zip(FF["snap"], FF["gal_id"])]
        if R is not None:
            FF["burst"] = RV.burst_contrast(FF, R)
        T["branches"] = FF[FF["_grp"].notna()]
        if verbose:
            print("    tau_q [Gyr], median per side: " + ",  ".join(
                f"{n} {np.nanmedian(FF.loc[FF['_grp'] == v, 'tau_q']):.2f} (N={int((FF['_grp'] == v).sum())})" for v, n in sides))
            if "burst" in FF:
                print("    the burst before SFT (peak log sSFR in the last Gyr minus the median of the 3 Gyr before, dex): "
                      + ",  ".join(f"{n} {np.nanmedian(FF.loc[FF['_grp'] == v, 'burst']):+.2f}" for v, n in sides))
    return dict(tables=T, figs=figs)


SEQ_TICK = {"agn_ign": "ign.", "jet_on": "jet", "sft": "SFT", "qt": "QT", "end": "end"}


def draw_sequences(axs, S, zones, quantities, stages, colors, bands=None, dusty_cut=-4.0, obs_age_like=False, fs=1.0):
    """V5 (A): ``axs[zone, quantity]``, per side the median galaxy at each stage with its bootstrap 16-84 % as error
    bars; the ALMA-C11 ranges (``bands``) as shaded bands (hatched on the age axis: the observed age is CIGALE's onset
    age, not mass-weighted, unless ``obs_age_like``)."""
    bands = bands or {}
    groups = list(dict.fromkeys(S["group"]))
    for zi, (zone, zlab) in enumerate(zones):
        for qi, (col, lab, kind) in enumerate(quantities):
            ax = axs[zi, qi]
            for gi, v in enumerate(groups):
                off = (gi - (len(groups) - 1) / 2) * 0.16
                d = S[(S["zone"] == zone) & (S["quantity"] == col) & (S["group"] == v)].set_index("stage").reindex(stages)
                x = np.arange(len(stages)) + off
                m, lo, hi = (d[c].to_numpy(float) for c in ("med", "lo", "hi"))
                ok = np.isfinite(m)
                if ok.any():
                    ax.errorbar(x[ok], m[ok], yerr=np.array([m[ok] - lo[ok], hi[ok] - m[ok]]), color=colors[v], lw=2.2,
                                elinewidth=1.3, capsize=2.5, marker="o", ms=5.5, mec="k", mew=0.5, ls="-", zorder=5,
                                label=str(d["name"].dropna().iloc[0]) if (zi == 0 and qi == 0) else None)
            if col in bands and np.all(np.isfinite(bands[col])):
                hatch = (col == "age_mw_gyr") and not obs_age_like
                ax.axhspan(bands[col][0], bands[col][1], facecolor=OBS_COLOR, alpha=0.12, lw=0, zorder=0,
                           hatch="///" if hatch else None, edgecolor=OBS_COLOR)
            if kind == "log":
                ax.set_yscale("log")
            if kind == "kappa":
                ax.axhline(1 / 3, color="0.3", lw=1.0, ls="--")
                ax.set_ylim(0, 1)
            if col == "ssfr":
                ax.axhline(1e-11, color="0.3", lw=0.9, ls="--")
            if col == "fdust" and dusty_cut is not None:
                ax.axhline(10 ** dusty_cut, color="0.4", lw=0.9, ls=":")
            ax.set_xlim(-0.6, len(stages) - 0.4)
            ax.set_xticks(range(len(stages)))
            ax.set_xticklabels([SEQ_TICK.get(s, s) for s in stages], fontsize=10 * fs)
            ax.set_ylabel((zlab + "\n" if qi == 0 else "") + lab, fontsize=11 * fs)
            ax.grid(alpha=0.25, lw=0.5)


def view_sequences(labels, label, box="cis25", order=None, names=None, colors=None, quantities=RV.SEQ_QUANTITIES,
                   zones=RV.ZONES, stages=RV.SEQ_STAGES, cls="_pt", sfr_col="sfr100", ssfr_floor=1e-19, nstar_min=20,
                   obs="almac11/almac11_gas_dust.csv", dusty_cut=-4.0, obs_age_like=False, paths=None, outdir=None,
                   stem="closeup", show=True, verbose=True, **kw):
    """View V5 (A): the division at the critical points in the core / outskirt spherical zones of the K-S products
    -> dict(tables=dict(zones=K, sequences=S), figs=...). ``kw``: :data:`particles.resolved.SEQ_DEFAULTS`."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from .figures import save_figure
    o = {k: v for k, v in kw.items() if k in RV.SEQ_DEFAULTS}
    keys = RV.label_map(labels, label)
    sides = RV.group_order(keys, order, names)
    cl = _colors([v for v, _ in sides], colors)
    run = RUN_NAME.get(box, box)
    K = RV.zone_stages(box, stages=stages, zones=zones, cls=cls, sfr_col=sfr_col, ssfr_floor=ssfr_floor,
                       nstar_min=nstar_min, paths=paths)
    stg = list(K.attrs["stages"])
    S = RV.stage_sequences(K, keys, quantities=quantities, stages=stg, zones=zones, order=order, names=names, **o)
    from ..io.paths import data_file
    B = RV.almac11_bands(str(data_file(obs))) if obs else {}
    fig, axs = plt.subplots(len(zones), len(quantities), figsize=(3.3 * len(quantities), 3.7 * len(zones)), squeeze=False)
    draw_sequences(axs, S, zones, quantities, stg, cl, bands=B, dusty_cut=dusty_cut, obs_age_like=obs_age_like)
    axs[0, 0].legend(frameon=False, fontsize=9, loc="best")
    if B:
        axs[0, min(2, len(quantities) - 1)].legend(handles=[Line2D([], [], color=OBS_COLOR, lw=6, alpha=0.25)],
                                                   labels=["ALMA-C11 detections (min-max)"], frameon=False, fontsize=9)
    axs[0, -1].text(0.97, 0.96, run, transform=axs[0, -1].transAxes, ha="right", va="top", fontsize=11)
    fig.tight_layout()
    if verbose:
        lab = {k: n for k, n in sides}
        inn = K[K["key"].isin(list(keys))]
        print(f"V5 (A) {run}: {inn['gkey'].nunique()} labelled galaxies in the K-S tracks; critical points "
              + " -> ".join(stg) + ";  " + ", ".join(
                  f"{lab[v]} {inn[[keys.get(k) == v for k in inn['key']]]['gkey'].nunique()}" for v, _ in sides))
        print("    median galaxy + bootstrap 16-84 %; zones = the spherical zones of ks_stage_kinematics, the ISM from the "
              "projected apertures (outskirt = ap10kpc - ap3kpc); dashed = kappa 1/3 / sSFR 1e-11, dotted = the dusty cut"
              + ("; shaded = the ALMA-C11 detections (min-max), hatched on age: CIGALE ONSET age, not mass-weighted" if B else ""))
        print("    READ IT AS TIMING: sides apart already at ignition = a property the galaxy had; apart only at QT / end = "
              "made during the quenching.")
    if outdir is not None:
        save_figure(fig, f"{stem}_sequences_{box}", outdir=outdir, verbose=verbose)
    if show:
        plt.show()
    return dict(tables=dict(zones=K, sequences=S, bands=B), figs=dict(sequences=fig))


def view_closeup(labels, label, box="cis25", F=None, R=None, order=None, names=None, colors=None, paths=None,
                 outdir=None, stem="closeup", show=True, verbose=True, **kw):
    """View V5: the m25 close-up of a division (starburst_vs_aging Part 7) = (A) :func:`view_sequences`, then (B) the
    radial anatomy and (C) the K-S plane of :func:`view_resolved` with V5's settings: SFT -> QT -> end, no beam, no
    ALMA-C11 points, the SF cloud, every galaxy's own track, K98 faint, the end regions counted, nmin 3.
    ``kw`` go to :func:`view_resolved` (they override those settings); ``seq_kw``: a dict for :func:`view_sequences`."""
    seq_kw = kw.pop("seq_kw", {})
    a = view_sequences(labels, label, box=box, order=order, names=names, colors=colors, paths=paths, outdir=outdir,
                       stem=stem, show=show, verbose=verbose, **seq_kw)
    v5 = dict(stages=("sft", "qt", "end"), beam_kpc=None, obs=None, sf_cloud=True, galaxy_tracks=True, faint=("K98",),
              regions=True, nmin=3, xlim=(-0.5, 3.6), ylim=(-4.6, 1.1),
              quantities=("A_V", "fdust_ap", "fH2_ap", "age_ap", "kappa_H2", "kappa_star"))
    v5.update(kw)
    b = view_resolved(labels, label, box=box, F=F, R=R, order=order, names=names, colors=colors, paths=paths,
                      outdir=outdir, stem=stem, show=show, verbose=verbose, **v5)
    return dict(tables=dict(a["tables"], **b["tables"]), figs=dict(a["figs"], **b["figs"]))
