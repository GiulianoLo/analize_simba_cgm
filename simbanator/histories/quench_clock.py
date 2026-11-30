"""View V11 (process map, step 7): the groups of a division followed on the quench clock.

ks_tracks_quenched_m25 Part 5 (the canonical member: "who ends up below, on, or above the K-S relation?") and
paper_figures_quenched_m25 Part 2 (its presentation figures, merged), out of the notebooks and onto the branch pass
of V1 (``F, R`` from :func:`branches.branch_pass`). Part 5 followed the three K-S regions of the track end; here the
groups are ANY label column of ``F`` (D4: the K-S region is one label, read from ``ks_galaxies``), in every box. The
numbers (the drawing is in :mod:`simbanator.plotting.quench_clock`):

- :func:`add_anchor_z` / :func:`track_end`  the columns Part 5 needed on ``F``: the anchor redshift (the panel
                           columns are anchor-redshift ranges) and the TRACK END (the anchor, or the last snapshot
                           with H2 when the anchor holds none), with its time on the clock;
- :func:`column_masks`     the panel columns: rows with anchor z in ``(lo, hi]``;
- :func:`clock_fan`        a quantity on ``t - t_<clock>`` per group: the median galaxy and the 16-84 % SPREAD of the
                           galaxies (Part 5's band; ``band="boot"`` gives V2's bootstrap band of the median);
- :func:`values_at`        a quantity at an event, at the track end, or an ``F`` column, one value per row;
- :func:`group_tests`      per group N and median of one value, two-sample KS p-values between pairs of groups;
- :func:`composition`      the fractions of a second label inside each group (Part 5's AGN-class bars);
- :func:`plane_track`      the median track of the groups in a plane (default dust fraction vs stellar age) on the
                           clock, with the medians at the critical points;
- :func:`control_values`   the comparison sample (Part 5's SF controls) from catalogue rows, in the same quantities;
- :func:`group_summary`    Part 5's ``ks_region_properties`` table: per column and group, sizes, composition,
                           medians and the KS p-values.

Deviations from Part 5:
- the chains are V1's (star-ID links) and the events G3's (D1 quench finder): t_QT and tau_q move for some
  galaxies, so the curves are not cell-identical (checked for consistency, docs/restructure_plan.md);
- the histories are ``anchor_histories`` (catalogue quantities on the chain), not ``ks_track_histories``; the stellar
  B/T needs anchor histories built after 2026-11-30 (``bt_star``; NaN before), the BH columns are there;
- the sSFR peak is V1's ``t_pk`` (the peak in the ``peak_window`` Gyr before the SFT), not Part 1's ``sf_peak`` stage;
- the face-on member R50(H2) at the stages (Part 5's Figure 8 d, e) comes from the K-S particle products: it is
  V8's / V9's (``particles.resolved``), not ported here;
- ``unique`` defaults to False: each anchor galaxy is a row, as in Part 5 (a galaxy selected at two anchors is two
  points of its life); ``unique=True`` keeps one row per de-duplicated branch (V2 / V10).
"""
import numpy as np

from .branches import tracks
from .division import split_groups, _rows
from .events import EVENTS

__all__ = ["V11_DEFAULTS", "V11_QUANTITIES", "Z_COLUMNS", "CLOCK_GRID", "add_anchor_z", "track_end", "column_masks",
           "clock_fan", "values_at", "group_tests", "composition", "plane_track", "control_values", "group_summary"]

V11_DEFAULTS = dict(nmin=5, nmin_ecdf=4, track_nmin=3, nboot=300, seed=22)
"""Part 5's NMIN_GRID (galaxies for a clock median), NMIN_ECDF (for an ECDF or a KS sample); the regrid minimum of
V1's :func:`branches.tracks`; the bootstrap of ``band="boot"``."""

V11_QUANTITIES = ("lfd", "ldg", "age", "kappa_gas", "kappa_star", "bt_star", "lfh2", "lr_gas", "comp", "lfedd",
                  "lbhs", "lms")
"""The quantities to give :func:`branches.branch_pass` for every V11 figure (Part 5's Figures 5-8 + 5c)."""

Z_COLUMNS = ((-1.0, 99.0, r"all anchors"), (0.0, 0.55, r"$z\leq0.5$"), (0.55, 1.05, r"$0.7\leq z\leq1$"),
             (1.05, 2.5, r"$1.15\leq z\leq2$"))
"""Part 5c's PRES_COLS: all anchors first, then the three anchor-redshift ranges of the m25 ladder (lo, hi]."""

CLOCK_GRID = np.arange(-2.0, 3.001, 0.25)
"""Part 5's DT_GRID: ``t - t_QT`` [Gyr]."""


def add_anchor_z(F, R):
    """``F`` with ``z_anc``: the redshift of each branch's anchor (the last snapshot of its series)."""
    F = F.copy()
    F["z_anc"] = [float(R[ri]["z"][-1]) if len(R[ri]["z"]) else np.nan for ri in F["ridx"].to_numpy(int)]
    return F


def track_end(F, R, q="lfh2", floor=-4.0, clock="qt"):
    """``F`` with the TRACK END: ``iend`` (its index in the series), ``t_end``, ``end_snap``, ``dt_end`` (``t_end -
    t_<clock>``) and ``end_is_anchor``.

    The end is the anchor, or, when the anchor's ``q`` is not above ``floor``, the last snapshot where it is (Part 1's
    "the last snapshot with M_H2/M* > 1e-4 when the anchor holds no H2"; ``lfh2`` carries the 1.36 He factor). A
    branch that never has ``q`` above ``floor`` ends at the anchor."""
    F = F.copy()
    iend, tend, send = [], [], []
    for ri in F["ridx"].to_numpy(int):
        s = R[ri]
        n = len(s["t"])
        y = np.asarray(s[q], float) if q in s else np.full(n, np.nan)
        above = np.flatnonzero(np.isfinite(y) & (y > floor))
        i = n - 1 if (not len(above) or above[-1] == n - 1) else int(above[-1])
        iend.append(i)
        tend.append(float(s["t"][i]) if n else np.nan)
        send.append(int(s["snap"][i]) if n else -1)
    F["iend"] = np.asarray(iend, int)
    F["t_end"] = np.asarray(tend, float)
    F["end_snap"] = np.asarray(send, int)
    F["end_is_anchor"] = [i == len(R[ri]["t"]) - 1 for i, ri in zip(F["iend"], F["ridx"].to_numpy(int))]
    F["dt_end"] = F["t_end"] - F[EVENTS[clock][0]].to_numpy(float)
    return F


def column_masks(F, columns=Z_COLUMNS):
    """``[(lo, hi, name, mask)]``: the rows of ``F`` with ``z_anc`` in ``(lo, hi]`` (run :func:`add_anchor_z`)."""
    z = F["z_anc"].to_numpy(float)
    return [(lo, hi, nm, (z > lo) & (z <= hi)) for lo, hi, nm in columns]


def clock_fan(F, R, label, q, clock="qt", grid=None, band="spread", order=None, names=None, unique=False, **kw):
    """``q`` on ``t - t_<clock>`` per group -> DataFrame ``group, name, x, y, lo, hi, n, n_gal``.

    ``band="spread"``: the median galaxy and the 16-84 % of the galaxies at each grid point (Part 5's band);
    ``band="boot"``: the bootstrap band of the median (V2's :func:`division.division_fan`). A point needs ``nmin``
    galaxies. Rows without the clock event are left out (Part 5: no clock, no curve)."""
    import pandas as pd
    from ..stats import grid_stats, median_band
    o = {**V11_DEFAULTS, **kw}
    grid = CLOCK_GRID if grid is None else np.asarray(grid, float)
    F = _rows(F, unique)
    T = tracks(F, R, q, clock=clock, grid=grid, nmin=o["track_nmin"])
    has = np.isfinite(F[EVENTS[clock][0]].to_numpy(float))
    out = []
    for v, m, nm in split_groups(F, label, order, names):
        A = T[m & has]
        if band == "boot":
            y, lo, hi, n = median_band(A, nmin=o["nmin"], nboot=o["nboot"], seed=o["seed"], n_columns=len(grid))
        else:
            st = grid_stats(A if len(A) else np.full((1, len(grid)), np.nan), o["nmin"])
            y, lo, hi, n = st["med"], st["p16"], st["p84"], st["n"] if len(A) else np.zeros(len(grid), int)
        out.append(pd.DataFrame(dict(group=[v] * len(grid), name=nm, x=grid, y=y, lo=lo, hi=hi, n=n,
                                     n_gal=int((m & has).sum()))))
    return pd.concat(out, ignore_index=True)


def values_at(F, R, spec):
    """One value per row of ``F`` -> float array. ``spec``: ``"q@end"`` (``q`` at the track end, run
    :func:`track_end`), ``"q@<event>"`` (the ``<q>_<event>`` column of the branch pass), ``"log:<col>"`` (log10 of a
    positive ``F`` column) or an ``F`` column."""
    if "@" in spec:
        q, at = spec.split("@", 1)
        if at == "end":
            return np.array([float(np.asarray(R[ri][q], float)[i]) if q in R[ri] else np.nan
                             for ri, i in zip(F["ridx"].to_numpy(int), F["iend"].to_numpy(int))])
        return F[f"{q}_{at}"].to_numpy(float)
    if spec.startswith("log:"):
        v = F[spec[4:]].to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(v > 0, np.log10(np.where(v > 0, v, 1.0)), np.nan)
    return F[spec].to_numpy(float)


def group_tests(F, label, values, pairs=None, order=None, names=None, nmin=4):
    """Per group the ``n`` and ``median`` of ``values`` (aligned with ``F``), and the two-sample KS p-value of each pair
    -> ``(groups, tests)`` DataFrames. ``pairs``: ``[(a, b)]`` group values (default: every pair, in group order); a
    sample below ``nmin`` gives p = NaN (Part 5's ``ks_p``)."""
    import itertools
    import pandas as pd
    from scipy.stats import ks_2samp
    v = np.asarray(values, float)
    sides = split_groups(F, label, order, names)
    samp, rows = {}, []
    for g, m, nm in sides:
        x = v[m & np.isfinite(v)]
        samp[g] = x
        rows.append(dict(group=g, name=nm, n=len(x), median=float(np.median(x)) if len(x) else np.nan))
    pairs = list(itertools.combinations([g for g, _, _ in sides], 2)) if pairs is None else pairs
    tests = []
    for a, b in pairs:
        xa, xb = samp.get(a, np.zeros(0)), samp.get(b, np.zeros(0))
        p = float(ks_2samp(xa, xb).pvalue) if len(xa) >= nmin and len(xb) >= nmin else np.nan
        tests.append(dict(a=a, b=b, n_a=len(xa), n_b=len(xb), p=p))
    return pd.DataFrame(rows), pd.DataFrame(tests, columns=["a", "b", "n_a", "n_b", "p"])


def composition(F, label, by, order=None, names=None, by_order=None):
    """The fractions of the values of ``by`` (a second label) inside each group -> DataFrame ``group, name, value, n,
    n_group, fraction`` (a missing ``by`` counts in the group total under the value ``None``)."""
    import pandas as pd
    b = F[by].to_numpy(dtype=object)
    vals = by_order or sorted({x for x in b if x is not None and x == x}, key=str)
    rows = []
    for g, m, nm in split_groups(F, label, order, names):
        n = int(m.sum())
        for x in vals:
            k = int((m & (b == x)).sum())
            rows.append(dict(group=g, name=nm, value=x, n=k, n_group=n, fraction=k / n if n else np.nan))
    return pd.DataFrame(rows, columns=["group", "name", "value", "n", "n_group", "fraction"])


def plane_track(F, R, label, x="age", y="lfd", clock="qt", grid=None, epochs=("sft", "qt", "end"), order=None,
                names=None, unique=False, **kw):
    """The groups in the ``(x, y)`` plane -> ``(track, stages)``.

    ``track``: per group and grid point the median ``x`` and median ``y`` of the galaxies on the clock (Part 5's
    Figure 6 a: the two medians taken separately, then joined), ``n`` = the smaller of the two counts.
    ``stages``: per group and epoch the medians of ``x`` and ``y`` over the galaxies with both (``"end"`` = the track
    end of :func:`track_end`, else ``<q>_<event>`` columns; ``nmin_ecdf`` galaxies needed)."""
    import pandas as pd
    o = {**V11_DEFAULTS, **kw}
    fx = clock_fan(F, R, label, x, clock, grid, order=order, names=names, unique=unique, **o)
    fy = clock_fan(F, R, label, y, clock, grid, order=order, names=names, unique=unique, **o)
    T = fx[["group", "name", "x"]].rename(columns={"x": "dt"}).assign(
        x=fx["y"].to_numpy(), y=fy["y"].to_numpy(), n=np.minimum(fx["n"].to_numpy(), fy["n"].to_numpy()))
    G = _rows(F, unique)
    rows = []
    for ep in epochs:
        try:
            vx, vy = values_at(G, R, f"{x}@{ep}"), values_at(G, R, f"{y}@{ep}")
        except KeyError:
            continue
        for g, m, nm in split_groups(G, label, order, names):
            ok = m & np.isfinite(vx) & np.isfinite(vy)
            big = ok.sum() >= o["nmin_ecdf"]
            rows.append(dict(group=g, name=nm, epoch=ep, x=float(np.median(vx[ok])) if big else np.nan,
                             y=float(np.median(vy[ok])) if big else np.nan, n=int(ok.sum())))
    return T, pd.DataFrame(rows, columns=["group", "name", "epoch", "x", "y", "n"])


def control_values(cat, quantities=V11_QUANTITIES, **kw):
    """The comparison rows (Part 5's mass-matched SF controls, at their anchor) in the branch-pass quantities ->
    DataFrame with the catalogue's ``box, snap, gal_id, z`` and one column per quantity.

    ``cat``: ``ism_prediction_catalogue`` rows (the caller picks them). The quantities are V1's
    :func:`branches.derived_quantities` of the catalogue row (``r_half_*`` are the same physical radii as the anchor
    histories'); the catalogue has no gas metallicity (``lz``, ``ldtm`` NaN) and no B/T (``bt_star`` NaN unless
    the rows carry it). ``kw``: :data:`branches.BRANCH_DEFAULTS` / AGN knobs, as for the branch pass."""
    import pandas as pd
    from .branches import derived_quantities, BRANCH_DEFAULTS
    pass_only = ("tol", "burst", "peak_window", "nmin")                 # branch-pass knobs, not quantity knobs
    dq = {k: v for k, v in {**BRANCH_DEFAULTS, **kw}.items() if k not in pass_only}
    col = {"mstar": "mstar", "sfr": "sfr", "mgas": "mgas", "mbh": "mbh", "fedd": "fedd", "mdust": "mdust", "mh2": "mh2",
           "age": "age", "zgas": "zgas", "kappa_gas": "kappa_gas", "kappa_star": "kappa_star", "bt_star": "bt_star",
           "r_gas": "r_half_gas", "r_star": "r_half_star", "ngas": "ngas"}
    H = {k: (np.asarray(cat[c], float)[None, :] if c in cat else None) for k, c in col.items()}
    t = np.asarray(cat["t_H_gyr"], float)
    V, _, _, _ = derived_quantities(t, H, **dq)
    out = pd.DataFrame({c: np.asarray(cat[c]) for c in ("box", "snap", "gal_id", "z") if c in cat})
    for q in quantities:
        out[q] = V[q][0] if q in V else np.nan
    return out


def group_summary(F, R, label, specs, columns=Z_COLUMNS, by=None, pairs=None, order=None, names=None, unique=False,
                  nmin=4):
    """Part 5's ``ks_region_properties``: one row per (column, group) -> DataFrame ``z_lo, z_hi, column, group, name,
    n, n_no_clock``, ``f_<value>`` of ``by`` (if given), and for every ``spec`` of ``specs`` (see :func:`values_at`)
    ``<spec>_med``, ``<spec>_n`` and ``<spec>_p_<a>_<b>`` (the KS p-value of each pair, on every row of the column)."""
    import pandas as pd
    F = _rows(F, unique)
    vals = {s: values_at(F, R, s) for s in specs}
    has = np.isfinite(F["t_qt"].to_numpy(float))
    rows = []
    for lo, hi, cn, cm in column_masks(F, columns):
        Fc = F[cm]
        block = []
        for g, m, nm in split_groups(Fc, label, order, names):
            r = dict(z_lo=lo, z_hi=hi, column=cn, group=g, name=nm, n=int(m.sum()), n_no_clock=int((m & ~has[cm]).sum()))
            if by is not None:
                Cg = composition(Fc, label, by, order, names)
                for val, fr in zip(Cg.loc[Cg["group"] == g, "value"], Cg.loc[Cg["group"] == g, "fraction"]):
                    r[f"f_{val}"] = fr
            block.append(r)
        for s, v in vals.items():
            G, Tt = group_tests(Fc, label, v[cm], pairs, order, names, nmin)
            for r, gr in zip(block, G.itertuples()):
                r[f"{s}_med"], r[f"{s}_n"] = gr.median, gr.n
                for t in Tt.itertuples():
                    r[f"{s}_p_{t.a}_{t.b}"] = t.p
        rows += block
    return pd.DataFrame(rows)
