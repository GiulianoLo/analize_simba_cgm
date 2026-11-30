"""View V2 (process map, step 7): the division picture - the two sides of a division, the gas left, the dust.

dusty_qgs_kappa_selection Part 6 (the canonical member; agn_states_dusty_vs_pure Part 22 merged into it, Part 33
deleted), out of the notebook and onto the branch pass of V1 (``F, R`` from :func:`branches.branch_pass`). Every
function takes the DIVISION as a column of ``F`` the caller supplies (D4: no default division); the drawing is
in :mod:`simbanator.plotting.division`. The numbers each figure is made of:

- :func:`division_fan`       Fig 1 (a): a quantity on each galaxy's own event clock (default ``t - t_QT``), the
                             median galaxy of each side with its bootstrap band;
- :func:`axis_profile`       Fig 1 (b): the quantity against a continuous axis (the division's own, e.g. the
                             kappa significance) in equal-count bins, one line per side of an optional second split;
- :func:`event_points`       Fig 2 (a, b): quantities read at the critical points, per side;
- :func:`plane_walk`         Fig 2 (c): a plane (default Sigma_dust - Sigma_H2) walked in bins of the event clock;
- :func:`rejuvenation_walk`  Fig 3: the same plane stepped through the critical points, one panel per bin of the
                             galaxy's sSFR at the anchor (a property of the galaxy, so a track stays in its panel);
- :func:`division_summary`   the printed numbers (counts, the gap between the sides, the two correlations).

Deviations from Part 6 (user decision 2026-11-30: Figs 2-3 on the branch pass, every box):
- Figs 2-3 read the galaxy-wide catalogue quantities of the anchor histories (Sigma_H2 and Sigma_dust inside
  R50 of the gas, kappa_gas of the whole galaxy), not the 3 kpc core of the m25 KS-track products; the core
  versions belong to V3 (the resolved products).
- the kappa significance is walked through the events itself (``kz_<event>``): no ``kappa_z_H2`` substitute.
- Fig 2 (c) bins every snapshot of the branch (one median per galaxy per bin), not only the stage rows.
- Fig 3's panels use the catalogue sSFR at the anchor (``lssfr_anc``, clipped at ``ssfr_floor``: a galaxy with
  SFR = 0 sits at the floor and lands in the lowest panel, as Part 6 put its undetected galaxies there).
- the dust ratio ``ldh2`` is ``M_dust / 1.36 M_H2`` (V1's definition); Part 6's ``dh2`` had no 1.36 (+0.134 dex).
- rows are one per galaxy (``F["uniq"]``, the latest anchor of each de-duplicated branch), as in Part 6.
"""
import numpy as np

from .branches import TRACKED, tracks
from .events import EVENTS

__all__ = ["V2_QUANTITIES", "V2_DEFAULTS", "TQT_EDGES", "split_groups", "boot_point", "division_fan",
           "axis_profile", "event_points", "plane_walk", "rejuvenation_walk", "division_summary"]

V2_QUANTITIES = tuple(TRACKED) + ("lsig_dust", "lsig_sfr")
"""The quantities to give :func:`branches.branch_pass` for every V2 figure (V1's TRACKED + the two densities)."""

V2_DEFAULTS = dict(nmin=8, nmin3=5, nboot=300, seed=22, nbins=6)
"""Part 6's P6_NMIN, P6_NMIN3, P6_NBOOT, its bootstrap seed and P6_GBINS."""

TQT_EDGES = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0)
"""Part 6's P6_TQT: the bins of ``t - t_QT`` [Gyr] Fig 2 (c) walks the plane in."""

PLANE_EPOCHS = ("jet", "sft", "qt", "anc")
"""Part 6's P6_SSTAGE (jet_on -> sft -> qt -> anchor), the critical points Fig 3 steps through."""

STAGE_EPOCHS = ("ign", "jet", "sft", "qt", "anc")
"""Part 6's P6_STAGES (agn_ign, jet_on, sft, qt, anchor): the critical points of Fig 2 (a, b)."""


def split_groups(F, label, order=None, names=None):
    """The sides of a division -> ``[(value, mask, name)]``.

    ``label``: a column of ``F`` (bool, int or str) or an array of len(F). A missing value (NaN / None) puts a row
    in no side. ``order``: the values in drawing order (default: True before False for a bool label, else
    sorted). ``names``: value -> display name (default ``True -> "selected"``, ``False -> "the rest"``, else
    ``str(value)``).
    """
    import pandas as pd
    lab = F[label] if isinstance(label, str) else pd.Series(np.asarray(label, dtype=object), index=F.index)
    known = lab.notna().to_numpy()
    vals = list(pd.unique(lab[known]))
    if order is None:
        if set(vals) <= {True, False}:
            order = [True, False]
        else:
            order = sorted(vals, key=str)
    nm = {True: "selected", False: "the rest"}
    nm.update(names or {})
    out = []
    for v in order:
        m = known & (lab.to_numpy(dtype=object) == v)
        out.append((v, m, nm.get(v, str(v))))
    return out


def boot_point(v, nmin=8, nboot=300, seed=22):
    """One bin of per-galaxy values -> ``(median, half the 16-84 % bootstrap width, N)`` (NaN below ``nmin``).

    Part 6's ``_pt6``, draw for draw (a fresh generator per call, one resample per iteration)."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < nmin:
        return np.nan, np.nan, len(v)
    rng = np.random.default_rng(seed)
    bs = np.array([np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(nboot)])
    return float(np.median(v)), float(0.5 * (np.percentile(bs, 84) - np.percentile(bs, 16))), len(v)


def _rows(F, unique):
    return F[F["uniq"].to_numpy(bool)] if (unique and "uniq" in F) else F


def division_fan(F, R, label, q="ldh2", clock="qt", grid=None, unique=True, track_nmin=3, order=None, names=None,
                 stat="median", **kw):
    """Fig 1 (a): ``q`` on the clock ``t - t_<clock>`` per side of the division -> DataFrame
    (``group``, ``name``, ``x``, ``y``, ``lo``, ``hi``, ``n``, ``n_gal``): the median galaxy and the 16-84 %
    bootstrap band over GALAXIES (blank where fewer than ``nmin`` contribute). ``grid`` default: Part 6's
    P6_TG, -2..2 Gyr in 0.2 Gyr steps. ``stat="mean"``: the mean galaxy instead (V10's 0/1-like quantities).
    ``kw``: :data:`V2_DEFAULTS`."""
    import pandas as pd
    from ..stats import median_band
    o = {**V2_DEFAULTS, **kw}
    grid = np.arange(-2.0, 2.01, 0.2) if grid is None else np.asarray(grid, float)
    F = _rows(F, unique)
    T = tracks(F, R, q, clock=clock, grid=grid, nmin=track_nmin)
    out = []
    for v, m, nm in split_groups(F, label, order, names):
        cen, lo, hi, n = median_band(T[m], nmin=o["nmin"], nboot=o["nboot"], seed=o["seed"], n_columns=len(grid),
                                     stat=stat)
        out.append(pd.DataFrame(dict(group=[v] * len(grid), name=nm, x=grid, y=cen, lo=lo, hi=hi, n=n,
                                     n_gal=int(m.sum()))))
    return pd.concat(out, ignore_index=True)


def axis_profile(F, axis, q="ldh2_anc", by=None, clip=None, unique=True, **kw):
    """Fig 1 (b): ``q`` against the continuous column ``axis`` in equal-count bins -> DataFrame
    (``side``, ``x``, ``y``, ``err``, ``n``, ``n_side``, ``nbins``).

    ``by``: None (one line, every galaxy), ``(column, threshold)`` (one line per side of a cut, e.g.
    ``("lms_anc", 10.5)`` = the mass axis of the kappa rule) or a label column (one line per side). Each line
    gets ``clip(n // nmin, 2, nbins)`` bins of its own (Part 6: a bin the box cannot fill draws nothing);
    ``clip``: the axis is clipped to this range for BINNING and drawing only (Part 6's P6_ZLIM), never for a cut.
    """
    import pandas as pd
    o = {**V2_DEFAULTS, **kw}
    F = _rows(F, unique)
    x = F[axis].to_numpy(float)
    y = F[q].to_numpy(float)
    xc = np.clip(x, *clip) if clip is not None else x
    if by is None:
        sides = [("every galaxy", np.ones(len(F), bool))]
    elif isinstance(by, tuple):
        col, thr = by
        b = F[col].to_numpy(float)
        sides = [(f"{col} > {thr:g}", b > thr), (f"{col} <= {thr:g}", b <= thr)]
    else:
        sides = [(nm, m) for _, m, nm in split_groups(F, by)]
    rows = []
    for nm, sel in sides:
        gm = np.asarray(sel, bool) & np.isfinite(x) & np.isfinite(y)
        if gm.sum() < o["nmin"]:
            continue
        nb = int(np.clip(int(gm.sum()) // o["nmin"], 2, o["nbins"]))
        e = np.nanquantile(xc[gm], np.linspace(0, 1, nb + 1))
        e[0] -= 1e-9
        for i in range(nb):
            m = gm & (xc > e[i]) & (xc <= e[i + 1])
            c, s, n = boot_point(y[m], o["nmin"], o["nboot"], o["seed"])
            if np.isfinite(c):
                rows.append(dict(side=nm, x=float(np.nanmedian(xc[m])), y=c, err=s, n=n, n_side=int(gm.sum()),
                                 nbins=nb))
    return pd.DataFrame(rows, columns=["side", "x", "y", "err", "n", "n_side", "nbins"])


def event_points(F, label, quantities=("lsig_h2", "kz"), epochs=STAGE_EPOCHS, unique=True, order=None, names=None,
                 **kw):
    """Fig 2 (a, b): every ``<q>_<epoch>`` column of ``F`` per side -> DataFrame (``group``, ``name``, ``q``,
    ``epoch``, ``y``, ``err``, ``n``). An epoch whose column is missing (``branch_pass`` was not asked for it) is
    left out; a point with fewer than ``nmin`` galaxies is NaN."""
    import pandas as pd
    o = {**V2_DEFAULTS, **kw}
    F = _rows(F, unique)
    rows = []
    for v, m, nm in split_groups(F, label, order, names):
        for q in quantities:
            for ep in epochs:
                col = f"{q}_{ep}"
                if col not in F:
                    continue
                c, s, n = boot_point(F.loc[m, col].to_numpy(float), o["nmin"], o["nboot"], o["seed"])
                rows.append(dict(group=v, name=nm, q=q, epoch=ep, y=c, err=s, n=n))
    return pd.DataFrame(rows, columns=["group", "name", "q", "epoch", "y", "err", "n"])


def plane_walk(F, R, label, x="lsig_h2", y="lsig_dust", clock="qt", edges=TQT_EDGES, unique=True, order=None,
               names=None, **kw):
    """Fig 2 (c): the ``(x, y)`` plane walked in bins of ``t - t_<clock>`` -> DataFrame (``group``, ``name``,
    ``bin``, ``t_lo``, ``t_hi``, ``t_mid``, ``x``, ``y``, ``n``, ``common``).

    Inside a bin each galaxy gives ONE point (the median of its snapshots there), then the side's median over
    galaxies; a bin needs ``nmin`` galaxies. ``common``: the bin is filled for every side (Part 6 draws only
    those, or the tracks are not comparable)."""
    import pandas as pd
    o = {**V2_DEFAULTS, **kw}
    F = _rows(F, unique)
    edges = np.asarray(edges, float)
    tcol = EVENTS[clock][0]
    for c in (x, y):
        if not R or c not in R[0]:
            raise KeyError(f"plane_walk: {c!r} is not in the series - run branch_pass(..., quantities=V2_QUANTITIES)")
    nb = len(edges) - 1
    per = {}                                       # ridx -> (nb, 2) per-galaxy medians
    for te, ri in zip(F[tcol].to_numpy(float), F["ridx"].to_numpy(int)):
        P = np.full((nb, 2), np.nan)
        if np.isfinite(te):
            s = R[ri]
            dt, xv, yv = s["t"] - te, np.asarray(s[x], float), np.asarray(s[y], float)
            ib = np.searchsorted(edges, dt, side="left") - 1          # bins are (lo, hi]
            ok = np.isfinite(xv) & np.isfinite(yv) & (ib >= 0) & (ib < nb)
            for b in np.unique(ib[ok]):
                k = ok & (ib == b)
                P[b] = np.median(xv[k]), np.median(yv[k])
        per[ri] = P
    rows = []
    for v, m, nm in split_groups(F, label, order, names):
        P = np.array([per[ri] for ri in F["ridx"].to_numpy(int)[m]]).reshape(-1, nb, 2)
        for b in range(nb):
            ok = np.isfinite(P[:, b, 0]) & np.isfinite(P[:, b, 1])
            n = int(ok.sum())
            xm, ym = (float(np.median(P[ok, b, 0])), float(np.median(P[ok, b, 1]))) if n >= o["nmin"] else (np.nan,
                                                                                                            np.nan)
            rows.append(dict(group=v, name=nm, bin=b, t_lo=edges[b], t_hi=edges[b + 1],
                             t_mid=0.5 * (edges[b] + edges[b + 1]), x=xm, y=ym, n=n))
    W = pd.DataFrame(rows)
    filled = W.assign(f=np.isfinite(W["x"])).groupby("bin")["f"].all()
    W["common"] = W["bin"].map(filled).astype(bool)
    return W


def rejuvenation_walk(F, label, x="lsig_h2", y="lsig_dust", epochs=PLANE_EPOCHS, panel_by="lssfr_anc", edges=None,
                      floor=np.log10(1e-19), unique=True, order=None, names=None, **kw):
    """Fig 3: the ``(x, y)`` plane stepped through the critical points, one panel per bin of ``panel_by`` (the
    galaxy's sSFR at the anchor) -> ``(W, edges, panel)``.

    ``W``: DataFrame (``panel``, ``group``, ``name``, ``epoch``, ``x``, ``y``, ``ex``, ``ey``, ``n``), a point
    needing ``nmin3`` galaxies with both coordinates. ``edges``: the inner panel edges (default: the terciles of
    the galaxies ABOVE ``floor``, so the edges stay finite whatever fraction never formed a star; those at the
    floor fall in the lowest panel). ``panel``: the panel of every row of the (unique) frame, -1 = no value."""
    import pandas as pd
    o = {**V2_DEFAULTS, **kw}
    F = _rows(F, unique)
    p = F[panel_by].to_numpy(float)
    det = np.isfinite(p) & (p > floor + 1e-9)
    if edges is None:
        edges = np.nanquantile(p[det], [1 / 3, 2 / 3]) if det.sum() >= 3 else np.array([])
    edges = np.atleast_1d(np.asarray(edges, float))
    has = np.isfinite(p)
    panel = np.where(has, np.digitize(np.where(has, p, 0.0), edges), -1)
    rows = []
    for k in range(len(edges) + 1):
        for v, m, nm in split_groups(F, label, order, names):
            for ep in epochs:
                cx, cy = f"{x}_{ep}", f"{y}_{ep}"
                if cx not in F or cy not in F:
                    continue
                sel = m & (panel == k)
                xv, yv = F.loc[sel, cx].to_numpy(float), F.loc[sel, cy].to_numpy(float)
                both = np.isfinite(xv) & np.isfinite(yv)
                mx, sx, n = boot_point(xv[both], o["nmin3"], o["nboot"], o["seed"])
                my, sy, _ = boot_point(yv[both], o["nmin3"], o["nboot"], o["seed"])
                rows.append(dict(panel=k, group=v, name=nm, epoch=ep, x=mx, y=my, ex=sx, ey=sy, n=n))
    W = pd.DataFrame(rows, columns=["panel", "group", "name", "epoch", "x", "y", "ex", "ey", "n"])
    return W, edges, panel


def division_summary(F, label, q="ldh2_anc", axis=None, by=None, unique=True, order=None, names=None, nmin=8):
    """The numbers Part 6 printed for one box -> dict: ``n`` per side, the median ``q`` per side and the gap
    (first side minus second), Spearman rho of ``q`` with ``axis`` and with ``by`` (a column name) over every
    galaxy with both values. With ``axis`` given every number uses only the galaxies that have it (Part 6)."""
    from ..stats import spearman
    F = _rows(F, unique)
    y = F[q].to_numpy(float)
    if axis is not None:
        y = np.where(np.isfinite(F[axis].to_numpy(float)), y, np.nan)
    out = dict(n_rows=len(F), sides=[])
    for v, m, nm in split_groups(F, label, order, names):
        ok = m & np.isfinite(y)
        out["sides"].append(dict(group=v, name=nm, n=int(m.sum()), n_q=int(ok.sum()),
                                 median=float(np.median(y[ok])) if ok.sum() >= nmin else np.nan))
    s = out["sides"]
    out["gap"] = s[0]["median"] - s[1]["median"] if len(s) >= 2 else np.nan
    for key, col in (("rho_axis", axis), ("rho_by", by)):
        out[key] = spearman(F[col].to_numpy(float), y)[0] if col is not None else np.nan
    return out
