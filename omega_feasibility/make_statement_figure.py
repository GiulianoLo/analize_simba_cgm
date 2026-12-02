"""The two-panel OMEGA x SIMBA figure of the research statement (16.0 x 5.6 cm, full text width).

    (a) the direct-Te O/H bias from metallicity mixing: Delta(O/H) = 12+log(O/H)_Te (summed mock spectrum) minus the
        true Hbeta-weighted 12+log(O/H), against the Hbeta-weighted O/H spread of the emitting (< LINE_AGE_MAX_MYR) stars
    (b) log(N/O) vs 12+log(O/H): SIMBA (true SFR-weighted gas, 68 / 95 % KDE; line-measured medians dashed) vs OMEGA

Pure reads of the products of build_catalogue / lines.py (no analysis code is changed). Writes to
output/omega_feasibility/figures/ (or --outdir): fig_omega_simba.pdf (vector), fig_omega_simba.png (300 dpi) and
figure_notes.md (every number behind the figure, also printed).

    python -m omega_feasibility.make_statement_figure [--sim cis25] [--root <repo copy>] [--outdir DIR]
                                                      [--preliminary auto|yes|no] [--varied-u CSV]

--varied-u: an optional table (z_target, galaxy_id, oh12_te) of the same galaxies measured on a varied-U grid; its
running median is overplotted in (a) as "varied U". The optional stack file data/rai_rb_2026_stack.csv (columns
OH12, OH12_errp, OH12_errm, logNO, logNO_errp, logNO_errm) is drawn in (b) when it exists.
"""
import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omega_feasibility import config as C  # noqa: E402

CM = 1 / 2.54
FIGSIZE = (16.0 * CM, 5.6 * CM)
# Okabe-Ito: SIMBA blue family, OMEGA vermilion, references grey
BLUE_DARK, BLUE, BLUE_LIGHT, SKY = "#0b4f8a", "#0072B2", "#9cc3e3", "#56B4E9"
KDE68, KDE95 = "#92bfe3", "#d6e7f5"      # the SIMBA contours: light enough for text on top
VERM = "#D55E00"
GREY, GREY_LIGHT, INK = "#5f5f5f", "#9a9a9a", "#111111"
Z_MARK = {8: "^", 7: "s", 6: "o"}                      # panel (a): one marker per redshift
Z_COL = {8: SKY, 7: BLUE, 6: BLUE_DARK}
NO_MARK = {"optical": "o", "uv": "s"}                  # panel (b): one marker per N/O method
NO_LABEL = {"optical": r"[N\,\textsc{ii}]/[O\,\textsc{ii}]", "uv": r"N\,\textsc{iv}]/N\,\textsc{iii}]"}
NO_LINE_COL = {"optical": "logNO_opt", "uv": "logNO_uv"}
NO_LS = {"optical": (0, (4, 2)), "uv": (0, (4, 1.5, 1, 1.5))}
ARROW_DEX = 0.15
BIN_NMIN = 10          # running medians: every bin holds >= this many galaxies
BIN_TARGET = 36        # aim for ~this many per bin (equal-count bins)
OFF_HALF, OFF_NMIN = 0.25, 5   # N/O offset at fixed O/H: SIMBA median within +-OFF_HALF dex of the OMEGA O/H


def rc(usetex):
    r = {"font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45,
         "ytick.minor.width": 0.45, "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.6,
         "ytick.minor.size": 1.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
         "ytick.right": True, "xtick.minor.visible": True, "ytick.minor.visible": True, "axes.grid": False,
         "lines.linewidth": 1.0, "patch.linewidth": 0.6, "savefig.bbox": None,   # exact 16.0 x 5.6 cm page: constrained layout, 1 mm pads
         "pdf.fonttype": 42, "legend.frameon": False, "legend.handlelength": 1.8, "legend.borderaxespad": 0.3,
         "legend.labelspacing": 0.25, "legend.handletextpad": 0.5}
    if usetex:
        r.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
                  "text.latex.preamble": r"\usepackage{amsmath}"})
    else:
        r.update({"text.usetex": False, "mathtext.fontset": "cm", "font.family": "serif",
                  "font.serif": ["CMU Serif", "DejaVu Serif"]})
    return r


def tex_ok():
    return all(shutil.which(t) for t in ("latex", "dvipng", "gs"))


def T(s, usetex):
    """\\textsc / \\textit are LaTeX-only: plain fallbacks for mathtext."""
    if usetex:
        return s
    return (s.replace(r"\textsc{iv}", "IV").replace(r"\textsc{iii}", "III").replace(r"\textsc{ii}", "II")
             .replace(r"\,", " ").replace(r"\textit{", "{"))


# ─────────────────────────────────────────────────────────────────────────────
# data
# ─────────────────────────────────────────────────────────────────────────────

def load(sim):
    from omega_feasibility import lines as L
    h = L.load(sim)
    if h is None:
        sys.exit(f"no line products for {sim} under {C.out_dir(sim)} (run submit_lines.sh steps 1-3)")
    meta = L.load_meta()
    obs = L.load_obs(meta)
    gt = os.path.join(C.combined_dir(), "omega_lines_gridtest.csv")
    nodes = pd.read_csv(gt) if os.path.exists(gt) else pd.DataFrame()
    return h[h.sf_central & h.resolved].copy(), obs, nodes, meta


def equal_count_bins(x, nmin=BIN_NMIN, target=BIN_TARGET, nmax=8):
    x = np.sort(x[np.isfinite(x)])
    nb = int(np.clip(len(x) // target, 1, nmax))
    while nb > 1:
        e = np.quantile(x, np.linspace(0, 1, nb + 1))
        c = np.histogram(x, e)[0]
        if c.min() >= nmin and np.all(np.diff(e) > 0):
            return e, c
        nb -= 1
    e = np.array([x[0], x[-1]])
    return e, np.array([len(x)])


def running(x, y, edges):
    """median x, 16 / 50 / 84 % of y per bin (the last edge inclusive)."""
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    out = []
    for i in range(len(edges) - 1):
        s = b == i
        out.append((np.median(x[s]), *np.percentile(y[s], [16, 50, 84]), int(s.sum())) if s.sum() else
                   (np.nan,) * 4 + (0,))
    return np.array(out)


def boot_slope(x, y, rng, n=C.N_BOOT):
    p = np.polyfit(x, y, 1)
    bs = np.empty((n, 2))
    for k in range(n):
        i = rng.integers(0, len(x), len(x))
        bs[k] = np.polyfit(x[i], y[i], 1)
    return p, np.percentile(bs, [16, 84], axis=0)


def boot_median(v, rng, n=C.N_BOOT):
    bs = np.median(v[rng.integers(0, len(v), (n, len(v)))], axis=1)
    return float(np.median(v)), np.percentile(bs, [16, 84])


def offsets(xs, ys, px, py):
    """per OMEGA point: obs minus the SIMBA median within +-OFF_HALF dex in O/H (NaN when < OFF_NMIN analogues)."""
    o = np.full(len(px), np.nan)
    for j, (a, b) in enumerate(zip(px, py)):
        s = np.isfinite(xs) & np.isfinite(ys) & (np.abs(xs - a) <= OFF_HALF)
        if s.sum() >= OFF_NMIN and np.isfinite(b):
            o[j] = b - np.median(ys[s])
    return o


def boot_offset(xs, ys, px, py, rng, n=C.N_BOOT):
    """median over the OMEGA detections of their offsets; bootstrap = resample the analogues and the detections."""
    o = offsets(xs, ys, px, py)
    ok = np.isfinite(o)
    med = float(np.median(o[ok])) if ok.any() else np.nan
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(xs), len(xs)); j = rng.integers(0, len(px), len(px))
        ob = offsets(xs[i], ys[i], px[j], py[j])
        if np.isfinite(ob).any():
            bs.append(np.nanmedian(ob))
    return med, (np.percentile(bs, [16, 84]) if bs else np.full(2, np.nan)), o


# ─────────────────────────────────────────────────────────────────────────────
# panels
# ─────────────────────────────────────────────────────────────────────────────

def panel_a(ax, g, nodes, vu, prelim, usetex, notes, rng):
    x = g["oh12_hb_std"].to_numpy(float)
    d = (g["oh12_te"] - g["oh12_hb"]).to_numpy(float)
    zt = g["z_target"].to_numpy(int)
    ok = np.isfinite(x) & np.isfinite(d)
    x, d, zt = x[ok], d[ok], zt[ok]
    ylim = (-0.45, 0.15)   # the strip above Delta = 0 holds no galaxy: the legend and the median go there
    lo_y = d < ylim[0]
    for z in sorted(set(zt), reverse=True):
        s = zt == z
        ax.scatter(x[s], np.clip(d[s], ylim[0] + 0.012, None), s=5, marker=Z_MARK.get(z, "o"), lw=0.3,
                   facecolor=Z_COL.get(z, BLUE), edgecolor="none", alpha=0.45, zorder=2,
                   label=rf"$z\approx{z}$")
    edges, counts = equal_count_bins(x)
    r = running(x, d, edges)
    ax.fill_between(r[:, 0], r[:, 1], r[:, 3], color=BLUE_LIGHT, alpha=0.55, lw=0, zorder=1)
    ax.plot(r[:, 0], r[:, 2], color=BLUE_DARK, lw=1.4, zorder=4, label="running median")
    if vu is not None:
        # the same galaxies; truth and spread of the varied-U run itself when it has them (its Hbeta weights move with U)
        m = g[["z_target", "galaxy_id", "oh12_hb", "oh12_hb_std"]].merge(vu, on=["z_target", "galaxy_id"],
                                                                         suffixes=("_ref", ""))
        for c in ("oh12_hb", "oh12_hb_std"):
            if c not in m:
                m[c] = m[c + "_ref"]
        xv, dv = m["oh12_hb_std"].to_numpy(float), (m["oh12_te"] - m["oh12_hb"]).to_numpy(float)
        okv = np.isfinite(xv) & np.isfinite(dv)
        rv = running(xv[okv], dv[okv], equal_count_bins(xv[okv])[0])
        ax.plot(rv[:, 0], rv[:, 2], color=INK, lw=1.1, ls=(0, (3, 1, 1, 1)), zorder=5)
        # labelled at its end (the legend strip is full)
        ax.text(rv[-1, 0] + 0.02, rv[-1, 2], "varied $U$", ha="left", va="center", fontsize=7.5, color=INK, zorder=6)
        pv, civ = boot_slope(xv[okv], dv[okv], rng)
        mv, mciv = boot_median(dv[okv], rng)
        notes.update(a_varied_u_median=mv, a_varied_u_median_ci=mciv.tolist(), a_varied_u_slope=float(pv[0]),
                     a_varied_u_slope_ci=civ[:, 0].tolist(), a_varied_u_n=int(okv.sum()),
                     a_varied_u_logU=float(np.nanmedian(m["logU_hb"])) if "logU_hb" in m else np.nan)
    ax.axhline(0, color=INK, lw=0.5, zorder=0)
    node = np.nan
    if len(nodes):
        nd = (nodes["oh12_te"] - nodes["oh12_in_gas"]).to_numpy(float)
        node = float(np.median(nd[np.isfinite(nd)]))
        ax.axhline(node, color=GREY, lw=0.8, ls=(0, (4, 2)), zorder=0)
        ax.text(0.98, node + 0.012, r"single H\,\textsc{ii} region (grid)" if usetex else "single HII region (grid)",
                transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7.5, color=GREY)
    med = float(np.median(d)); p16, p84 = np.percentile(d, [16, 84])
    ax.text(0.97, 0.875, rf"median ${med:+.2f}$ dex (16--84\,\%: ${p16:+.2f}$, ${p84:+.2f}$)"
            if usetex else rf"median ${med:+.2f}$ dex (16–84 %: ${p16:+.2f}$, ${p84:+.2f}$)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK)
    ax.set_xlim(0, max(0.05, np.ceil(np.nanmax(x) * 20 + 0.5) / 20))
    ax.set_ylim(*ylim)
    ax.set_xlabel(r"$\sigma[12+\log({\rm O/H})]$ of the emitting gas [dex]")
    ax.set_ylabel(r"$\Delta\,12+\log({\rm O/H})_{T_e}$ [dex]")
    from matplotlib.patches import Patch
    hs, ls = ax.get_legend_handles_labels()
    i = ls.index("running median")      # line + band: in the caption (no room in the strip)
    hs.pop(i); ls.pop(i)
    from matplotlib.legend_handler import HandlerTuple
    leg = ax.legend(hs, ls, loc="upper right", ncol=len(hs), markerscale=1.8, handlelength=0.9, columnspacing=0.9,
                    handletextpad=0.2, borderaxespad=0.3, handler_map={tuple: HandlerTuple(ndivide=1, pad=0)})
    for lh in leg.legend_handles:
        if hasattr(lh, "set_alpha") and not isinstance(lh, Patch):
            lh.set_alpha(0.9)
    lab = r"\textbf{(a)}" if usetex else r"$\mathbf{(a)}$"
    if prelim:
        lab += r"\ \ preliminary ($z\approx6$)" if usetex else r"  preliminary ($z\approx6$)"
    ax.text(0.03, 0.96, lab, transform=ax.transAxes, ha="left", va="top", fontsize=9)
    p, ci = boot_slope(x, d, rng)
    mb, mci = boot_median(d, rng)
    notes.update(a_n=int(len(d)), a_z={int(z): int((zt == z).sum()) for z in sorted(set(zt))},
                 a_edges=edges.tolist(), a_counts=counts.tolist(), a_median=mb, a_median_ci=mci.tolist(),
                 a_p16=float(p16), a_p84=float(p84), a_slope=float(p[0]), a_slope_ci=ci[:, 0].tolist(),
                 a_intercept=float(p[1]), a_node_median=node, a_n_below_ylim=int(lo_y.sum()),
                 a_n_above_ylim=int((d > ylim[1]).sum()), a_xmax=float(np.nanmax(x)), a_running=r.tolist())


def panel_b(ax, g, obs, usetex, notes, rng, stack):
    from simbanator.stats import kde_levels
    xs, ys = g["oh12_sfr"].to_numpy(float), g["logNO_sfr"].to_numpy(float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs_k, ys_k = xs[ok], ys[ok]
    o = obs[np.isfinite(obs["logNO"]) & np.isfinite(obs["OH12"])].copy()
    det, lim = o[~o.logNO_upper], o[o.logNO_upper]
    # ranges from the OMEGA points (error bars and arrows included) + 0.1 dex; widened to the solar lines when they
    # lie within 0.5 dex of the data so the references are on the plot
    xlo = np.nanmin(o.OH12 - o.OH12_errm.fillna(0)) - 0.1
    xhi = np.nanmax(o.OH12 + o.OH12_errp.fillna(0)) + 0.1
    ylo = min(np.nanmin(det.logNO - det.logNO_errm.fillna(0)) if len(det) else np.inf,
              np.nanmin(lim.logNO) - ARROW_DEX - 0.03 if len(lim) else np.inf) - 0.1
    yhi = np.nanmax(o.logNO + o.logNO_errp.fillna(0)) + 0.1
    # ... and the bulk of SIMBA: its true 2.5-97.5 % in O/H, 16 % in N/O, and the line-measured medians
    curves = {}
    xt = g["oh12_te"].to_numpy(float)
    for m in ("optical", "uv"):
        yl = g[NO_LINE_COL[m]].to_numpy(float)
        k = np.isfinite(xt) & np.isfinite(yl)
        curves[m] = running(xt[k], yl[k], equal_count_bins(xt[k])[0])
    used = [m for m in ("optical", "uv") if (o.NO_method_eff == m).any()]
    xlo = min(xlo, np.percentile(xs_k, 2.5) - 0.1, *[np.nanmin(curves[m][:, 0]) - 0.05 for m in used])
    xhi = max(xhi, np.percentile(xs_k, 97.5) + 0.1)
    ylo = min(ylo, np.percentile(ys_k, 16) - 0.1, *[np.nanmin(curves[m][:, 2]) - 0.1 for m in used])
    ylo -= 0.2    # room for the SIMBA legend under the line-measured medians
    sx, sy = C.SOLAR["OH12"], C.SOLAR["logNO"]
    if xhi < sx <= xhi + 0.5:
        xhi = sx + 0.06
    if ylo - 0.5 <= sy < ylo:
        ylo = sy - 0.06
    if yhi < sy <= yhi + 0.5:
        yhi = sy + 0.06
    # SIMBA: KDE of the true SFR-weighted values, 95 % and 68 %
    X, Y, Z, lev = kde_levels(xs_k, ys_k, (xlo - 1, xhi + 1), (ylo - 1, yhi + 1), [0.95, 0.68], n=240)
    l95, l68 = lev[0], lev[1]
    ax.contourf(X, Y, Z, [l95, l68], colors=[KDE95], zorder=1)
    ax.contourf(X, Y, Z, [l68, Z.max() * 1.01], colors=[KDE68], zorder=1)
    ax.contour(X, Y, Z, [l95, l68], colors=[BLUE_DARK], linewidths=0.4, zorder=1)
    # SIMBA: line-measured medians (Te O/H, the N/O method of the OMEGA galaxies)
    methods = used
    line_h = []
    for m in methods:
        r = curves[m]
        line_h += ax.plot(r[:, 0], r[:, 2], color=BLUE_DARK, lw=1.1, ls=NO_LS[m], zorder=3)
    # OMEGA
    for m in methods:
        dm, lm = det[det.NO_method_eff == m], lim[lim.NO_method_eff == m]
        if len(dm):
            ax.errorbar(dm.OH12, dm.logNO, xerr=[dm.OH12_errm, dm.OH12_errp], yerr=[dm.logNO_errm, dm.logNO_errp],
                        fmt=NO_MARK[m], ms=4.2, mfc=VERM, mec=INK, mew=0.4, ecolor=VERM, elinewidth=0.8, capsize=0,
                        zorder=6, label=T(NO_LABEL[m], usetex))
        for _, p in lm.iterrows():
            ax.annotate("", xy=(p.OH12, p.logNO - ARROW_DEX), xytext=(p.OH12, p.logNO),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=VERM, lw=0.8,
                                        shrinkA=0, shrinkB=0), zorder=5)
            ax.plot(p.OH12, p.logNO, NO_MARK[m], ms=4.2, mfc="white", mec=VERM, mew=0.8, zorder=6)
            if np.isfinite(p.OH12_errm):
                ax.plot([p.OH12 - p.OH12_errm, p.OH12 + p.OH12_errp], [p.logNO] * 2, color=VERM, lw=0.8, zorder=5)
    if len(lim):
        ax.plot([], [], NO_MARK[lim.NO_method_eff.iloc[0]], ms=4.2, mfc="white", mec=VERM, mew=0.8,
                label="upper limit")
    if stack is not None and len(stack):
        ax.errorbar(stack.OH12, stack.logNO, xerr=[stack.OH12_errm, stack.OH12_errp],
                    yerr=[stack.logNO_errm, stack.logNO_errp], fmt="D", ms=6.5, mfc="none", mec=INK, mew=0.9,
                    ecolor=INK, elinewidth=0.7, zorder=7, label="Rai \\& R-B 26 stacks" if usetex else "Rai & R-B 26 stacks")
    # solar
    ax.axvline(sx, color=GREY_LIGHT, lw=0.6, ls=(0, (1, 1.5)), zorder=0)
    ax.axhline(sy, color=GREY_LIGHT, lw=0.6, ls=(0, (1, 1.5)), zorder=0)
    ax.text(sx - 0.015, ylo + 0.02 * (yhi - ylo), r"(O/H)$_\odot$", rotation=90, ha="right", va="bottom",
            fontsize=6.5, color=GREY)
    ax.text(sx - 0.02, sy - 0.015, r"(N/O)$_\odot$", ha="right", va="top", fontsize=6.5, color=GREY)
    # the offsets at fixed O/H (detections only), true and line-measured
    px, py = det.OH12.to_numpy(float), det.logNO.to_numpy(float)
    off_t, ci_t, per_t = boot_offset(xs, ys, px, py, rng)
    per_l = np.full(len(det), np.nan); off_l, ci_l = np.nan, np.full(2, np.nan)
    if len(det):
        # line-measured: each detection against SIMBA's line N/O of its own method, at the line (Te) O/H
        def line_off(ix, jx):
            out = np.full(len(jx), np.nan)
            for k, j in enumerate(jx):
                yl = g[NO_LINE_COL[det.NO_method_eff.iloc[j]]].to_numpy(float)
                out[k] = offsets(xt[ix], yl[ix], px[j:j + 1], py[j:j + 1])[0]
            return out
        allg = np.arange(len(g)); alld = np.arange(len(det))
        per_l = line_off(allg, alld)
        off_l = float(np.nanmedian(per_l)) if np.isfinite(per_l).any() else np.nan
        bs = []
        for _ in range(C.N_BOOT // 4):     # slower (per-method look-ups): a quarter of the draws
            v = line_off(rng.integers(0, len(g), len(g)), rng.integers(0, len(det), len(det)))
            if np.isfinite(v).any():
                bs.append(np.nanmedian(v))
        ci_l = np.percentile(bs, [16, 84]) if bs else ci_l
    # the bracket: from SIMBA's true median at the detections' median O/H, up by the median offset
    if np.isfinite(off_t):
        xm = float(np.median(px))
        s = np.abs(xs - xm) <= OFF_HALF
        ysim = float(np.nanmedian(ys[s]))
        y1 = ysim + off_t
        xb = xm + 0.02 * (xhi - xlo)
        ax.annotate("", xy=(xb, y1), xytext=(xb, ysim),
                    arrowprops=dict(arrowstyle="|-|,widthA=0.25,widthB=0.25", color=INK, lw=0.7, shrinkA=0,
                                    shrinkB=0), zorder=8)
        ax.plot(xm, ysim, marker="_", ms=6, mew=1.0, color=BLUE_DARK, zorder=8)
        # the SIMBA number right of the bracket (over the KDE fill, no data there); the MEGATRON note left of it
        ax.text(xb + 0.03, 0.5 * (ysim + y1) - 0.01, rf"SIMBA ${off_t:.2f}$ dex short", ha="left", va="center",
                fontsize=7.5, color=INK, zorder=8)
        ax.text(xm - 0.022, sy - 0.035,
                r"\textit{MEGATRON:}" "\n" r"\textit{0.3--0.7 dex short}" "\n" r"\textit{(Rai \& R-B 26)}" if usetex
                else "MEGATRON:\n0.3–0.7 dex short\n(Rai & R-B 26)", linespacing=1.05, ha="right", va="top", fontsize=7.5,
                color=GREY, style="italic", zorder=8)
        notes.update(b_bracket_x=xm, b_bracket_simba=ysim)
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
    ax.set_xlabel(r"$12+\log({\rm O/H})$")
    ax.set_ylabel(r"$\log({\rm N/O})$")
    from matplotlib.patches import Patch
    hs, ls = ax.get_legend_handles_labels()
    from matplotlib.legend_handler import HandlerTuple
    leg_o = ax.legend(hs, ls, loc="upper right", ncol=1, title="OMEGA", borderaxespad=0.3)
    leg_o.get_title().set_color(VERM); leg_o.get_title().set_fontsize(7.5)
    ax.add_artist(leg_o)
    hs2 = [(Patch(facecolor=KDE68, edgecolor=BLUE_DARK, lw=0.4), Patch(facecolor=KDE95, edgecolor=BLUE_DARK, lw=0.4)),
           tuple(line_h)]
    ls2 = [r"SIMBA, true" if usetex else "SIMBA, true",
           "SIMBA, lines" + (" (opt., UV)" if len(line_h) == 2 else "")]
    ax.legend(hs2, ls2, loc="lower left", ncol=1, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
              borderaxespad=0.3, handlelength=3.4)
    ax.text(0.03, 0.96, r"\textbf{(b)}" if usetex else r"$\mathbf{(b)}$", transform=ax.transAxes, ha="left",
            va="top", fontsize=9)
    # out of range?
    xr, yr = (xlo, xhi), (ylo, yhi)
    outside = [int(i) for i, p in o.iterrows() if not (xr[0] <= p.OH12 <= xr[1] and yr[0] <= p.logNO <= yr[1])]
    notes.update(b_n_simba=int(ok.sum()), b_z={int(z): int((g.z_target[ok] == z).sum()) for z in sorted(set(g.z_target))},
                 b_n_det=int(len(det)), b_n_lim=int(len(lim)), b_ids_det=det["id"].tolist(), b_ids_lim=lim["id"].tolist(),
                 b_methods_det=det.NO_method_eff.tolist(), b_methods_lim=lim.NO_method_eff.tolist(),
                 b_method_from_column=bool((o.NO_method != "").any()),
                 b_off_true=off_t, b_off_true_ci=list(map(float, ci_t)), b_off_true_per=per_t.tolist(),
                 b_off_line=off_l, b_off_line_ci=list(map(float, ci_l)), b_off_line_per=per_l.tolist(),
                 b_xlim=[float(xlo), float(xhi)], b_ylim=[float(ylo), float(yhi)], b_outside=outside,
                 b_omega_z=o["z"].round(2).tolist(), b_stack=stack is not None,
                 b_simba_off_range=int(((xs_k < xlo) | (xs_k > xhi) | (ys_k < ylo) | (ys_k > yhi)).sum()))


# ─────────────────────────────────────────────────────────────────────────────

def write_notes(n, sim, path, prelim):
    run = C.SIMS[sim]
    f = lambda v: f"{v:+.3f}"  # noqa: E731
    ci = lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]"  # noqa: E731
    L = [f"# fig_omega_simba: the numbers behind the figure ({run})", "",
         f"preliminary flag: {prelim}", "",
         "## Panel (a): direct-Te O/H bias from metallicity mixing",
         f"- sample: resolved star-forming centrals of {run} (>= {C.N_STAR_MIN} stars, >= {C.N_YOUNG_MIN} stars younger "
         f"than {C.T_YOUNG_MYR:.0f} Myr), emitting stars < {C.LINE_AGE_MAX_MYR:.0f} Myr; N = {n['a_n']} "
         f"({', '.join(f'z~{z}: {k}' for z, k in n['a_z'].items())})",
         f"- running-median bins (equal count, each >= {BIN_NMIN}): edges "
         f"{', '.join(f'{e:.3f}' for e in n['a_edges'])}; counts {n['a_counts']}",
         f"- median Delta(O/H) = {f(n['a_median'])} dex (bootstrap 68 % {ci(n['a_median_ci'])}); "
         f"16-84 % of the galaxies {f(n['a_p16'])} .. {f(n['a_p84'])}",
         f"- linear fit Delta = a + b sigma: b = {f(n['a_slope'])} (bootstrap 68 % {ci(n['a_slope_ci'])}), "
         f"a = {f(n['a_intercept'])}",
         f"- grid single-age, single-Z nodes (dashed line): median {f(n['a_node_median'])} dex",
         f"- off the y range [-0.45, 0.15]: {n['a_n_below_ylim']} below (drawn at the bottom edge), "
         f"{n['a_n_above_ylim']} above; x max {n['a_xmax']:.3f}",
         "- varied-U (dash-dot line): " + (
             f"N = {n['a_varied_u_n']}, median Hbeta-weighted log U {n['a_varied_u_logU']:+.2f}; median Delta "
             f"{f(n['a_varied_u_median'])} (bootstrap 68 % {ci(n['a_varied_u_median_ci'])}), slope "
             f"{f(n['a_varied_u_slope'])} (bootstrap 68 % {ci(n['a_varied_u_slope_ci'])}). The full check (validation, "
             "control run, U brackets, the varied grid's own single nodes) is varied_u_check.md (varied_u.py)"
             if "a_varied_u_median" in n else "not available (ref grid only, log U ~ -2.2 nearly fixed)"), "",
         "## Panel (b): N/O vs O/H",
         f"- SIMBA: {n['b_n_simba']} resolved star-forming centrals of {run} at z~6-8 pooled "
         f"({', '.join(f'z~{z}: {k}' for z, k in n['b_z'].items())}); KDE of the true SFR-weighted gas "
         "(oh12_sfr, logNO_sfr); dashed = running median of the line-measured values (Te O/H; N/O with each OMEGA "
         "galaxy's method)",
         f"- OMEGA: {n['b_n_det']} detections (ids {n['b_ids_det']}, methods {n['b_methods_det']}), {n['b_n_lim']} "
         f"upper limits (ids {n['b_ids_lim']}, methods {n['b_methods_lim']}); redshifts {n['b_omega_z']}",
         "- N/O method: " + ("from the NO_method column" if n["b_method_from_column"] else
                             f"NO_method column is blank: assigned by redshift (optical below z = {C.NO_METHOD_ZSPLIT}, "
                             "UV above), config.NO_METHOD_ZSPLIT"),
         f"- median N/O offset OMEGA - SIMBA at fixed O/H (+-{OFF_HALF} dex, detections only):",
         f"  - true:          {f(n['b_off_true'])} dex (bootstrap 68 % {ci(n['b_off_true_ci'])}); per detection "
         f"{[round(v, 3) for v in n['b_off_true_per']]}",
         f"  - line-measured: {f(n['b_off_line'])} dex (bootstrap 68 % {ci(n['b_off_line_ci'])}); per detection "
         f"{[round(v, 3) for v in n['b_off_line_per']]}",
         "  (bootstrap resamples both the SIMBA analogues and the OMEGA detections; with 3 detections the interval is "
         "dominated by which detections are drawn)",
         f"- plotted range x {n['b_xlim'][0]:.2f} .. {n['b_xlim'][1]:.2f}, y {n['b_ylim'][0]:.2f} .. "
         f"{n['b_ylim'][1]:.2f}; OMEGA points outside: {n['b_outside'] or 'none'}; SIMBA analogues outside (true values): "
         f"{n['b_simba_off_range']} of {n['b_n_simba']} (the 95 % contour is cut at the bottom edge)",
         "- Rai & Roberts-Borsani 2026 stacks: " + ("plotted" if n["b_stack"] else
                                                     "data/rai_rb_2026_stack.csv not found, not plotted"),
         "- MEGATRON 0.3-0.7 dex: text only (quoted from Rai & R-B 26), no MEGATRON data drawn", "",
         "## Suggested caption", "",
         n["caption"], ""]
    txt = "\n".join(L)
    with open(path, "w") as fh:
        fh.write(txt)
    return txt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="cis25", choices=list(C.SIMS))
    ap.add_argument("--root", default=None, help="repository copy to read output/ from (default: this repo)")
    ap.add_argument("--outdir", default=None, help="default: output/omega_feasibility/figures under --root")
    ap.add_argument("--preliminary", default="auto", choices=["auto", "yes", "no"],
                    help="auto: yes when only the z~6 snapshot has lines")
    ap.add_argument("--varied-u", default="auto", help="CSV of varied_u.py; auto: output/<sim>/omega_feasibility/"
                    "omega_lines_variedU_strom_med.csv if it exists; none: off")
    ap.add_argument("--stack", default=None, help="default: <root>/data/rai_rb_2026_stack.csv")
    a = ap.parse_args(argv)
    if a.root:
        C.REPO = os.path.abspath(a.root)
        if "OMEGA_OBS_CSV" not in os.environ:
            C.OBS_CSV = os.path.join(C.REPO, os.path.basename(C.OBS_CSV))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g, obs, nodes, meta = load(a.sim)
    zs = sorted(set(g.z_target[np.isfinite(g.oh12_te)]))
    prelim = (zs == [6]) if a.preliminary == "auto" else (a.preliminary == "yes")
    stack_p = a.stack or os.path.join(C.REPO, "data", "rai_rb_2026_stack.csv")
    stack = pd.read_csv(stack_p) if os.path.exists(stack_p) else None
    vu_p = (os.path.join(C.out_dir(a.sim), "omega_lines_variedU_strom_med.csv") if a.varied_u == "auto" else
            None if a.varied_u == "none" else a.varied_u)
    vu = pd.read_csv(vu_p) if vu_p and os.path.exists(vu_p) else None
    usetex = tex_ok()
    rng = np.random.default_rng(C.SEED)
    notes = dict(usetex=usetex)
    with plt.rc_context(rc(usetex)):
        fig, (axa, axb) = plt.subplots(1, 2, figsize=FIGSIZE, layout="constrained")
        fig.get_layout_engine().set(w_pad=1 / 25.4, h_pad=1 / 25.4, wspace=0.03)
        panel_a(axa, g, nodes, vu, prelim, usetex, notes, rng)
        panel_b(axb, g, obs, usetex, notes, rng, stack)
        out = a.outdir or os.path.join(C.combined_dir(), "figures")
        os.makedirs(out, exist_ok=True)
        fig.savefig(os.path.join(out, "fig_omega_simba.pdf"))
        fig.savefig(os.path.join(out, "fig_omega_simba.png"), dpi=300)
        plt.close(fig)
    run = C.SIMS[a.sim]
    zl = "/".join(str(z) for z in sorted(notes["a_z"], reverse=True))
    notes["caption"] = (
        f"(a) Direct-$T_e$ O/H measured on the summed mock spectra of {notes['a_n']} resolved star-forming SIMBA "
        f"({run}) galaxies at $z\\approx{zl}$, minus their true H$\\beta$-weighted O/H, against the O/H spread of the "
        f"emitting gas: mixing H\\,\\textsc{{ii}} regions of different metallicity biases the measurement low by a "
        f"median {notes['a_median']:+.2f} dex (16--84\\,\\%: {notes['a_p16']:+.2f} to {notes['a_p84']:+.2f}), "
        f"growing by {notes['a_slope']:+.2f} dex per dex of spread, against {notes['a_node_median']:+.2f} dex for a "
        f"single H\\,\\textsc{{ii}} region. (b) OMEGA's N/O detections lie {notes['b_off_true']:+.2f} dex above "
        f"SIMBA's true gas-phase N/O at fixed O/H ({notes['b_off_line']:+.2f} dex when SIMBA is measured from its "
        f"mock lines with the same method), so the deficit is in the model's nitrogen yields, not in the "
        f"measurement.")
    txt = write_notes(notes, a.sim, os.path.join(out, "figure_notes.md"), prelim)
    print(txt)
    print(f"(usetex={usetex}) wrote {out}/fig_omega_simba.{{pdf,png}} and figure_notes.md")


if __name__ == "__main__":
    main()
