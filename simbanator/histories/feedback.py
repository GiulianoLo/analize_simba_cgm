"""View V10 (process map, step 7): the feedback around the quenching event, for any division.

powderday_flux_quenched_m25 Part 2d (the canonical member; its Part 2e, paper_figures Part 1 and paper_xray Section 1
merged into it), out of the notebook and onto the branch pass of V1 (``F, R`` from :func:`branches.branch_pass` with
``quantities=TRACKED + FEEDBACK``). Part 2d drew the sequence of feedback events and the feedback tracks to choose an
AGN classifier; that classifier was rejected (2026-11-27), so here the division is the caller's (D4) and the
classifier is one possible label. The numbers (the drawing is in :mod:`simbanator.plotting.feedback`):

- :func:`event_ladder`     the critical points of G3 on the clock ``t - t_<clock>`` per side: the 5 / 16 / 50 / 84 / 95 %
                           of the delay, the fraction of the side where the event exists, the fraction before the clock;
- :func:`event_track`      a quantity AT the critical points per side: the side-median delay and the side-median value
                           with its 16-84 % galaxy spread (Part 2d's "coupling at the critical points");
- :func:`clock_contrast`   per clock bin the two-sample test of a quantity between two sides (Part 2d's strip): each
                           galaxy contributes its mean over the bin;
- :func:`side_contrasts`   the scorecard: side a minus side b medians of window means of any quantity and of any
                           ``F`` column (confounds: mass, tau_q, ...), with a bootstrap within each side.
The tracks themselves are V2's :func:`division.division_fan` on the same clock.

Deviations from Part 2d:
- the events are G3's (``critical_points``): ``ign`` = the first radiative state, ``jet`` = SIMBA's jet criterion
  first met, ``gate`` = f_gas first below the gate, not Part 2d's ignition at half the pre-QT peak BHAR, its first
  ungated w_jet >= 0.5, and its "gate closing for good";
- the chains are V1's (star-ID links, D1 events, every box), not the m25 notebook's RESULTS;
- w_jet follows D2 (a non-accreting BH has w_jet = 0); Part 2d's x_coup had w_jet = 1 there;
- the six selection rules, their threshold sweeps and the purity against the jet onset are not ported: they
  were the classifier choice. A rule is now a label column the caller makes (e.g. on ``wjet`` windows from
  :func:`branches.window_stats`).
"""
import numpy as np

from .branches import tracks
from .division import split_groups, _rows
from .events import EVENTS

__all__ = ["V10_EVENTS", "V10_DEFAULTS", "CLOCK_EDGES", "MEAN_QUANTITIES", "event_ladder", "event_track", "clock_contrast",
           "bin_means", "side_contrasts"]

V10_EVENTS = ("ign", "big", "jet", "sft", "gate", "x1", "qt", "anc")
"""Part 2d's ladder in G3's events: ignition, the jet BH mass, the jet criterion, SFT, the gate, the X-ray channel
(new), QT, the anchor."""

V10_DEFAULTS = dict(nmin=5, nboot=300, seed=2026, band_min=15)
"""Part 2d's minimum per point (5), P2D_NBOOT, its bootstrap seed and P2D_BAND_MIN (galaxies for a band)."""

MEAN_QUANTITIES = ("wjet", "xcoup")
"""Quantities that are 0 or 1 for most galaxies at most times: their side MEAN is drawn (the speed-weighted fraction
in jet mode / coupled), since the median only steps from 0 to 1 (Part 2d drew medians)."""

CLOCK_EDGES = np.arange(-2.5, 2.51, 0.25)
"""Part 2d's P2D_CLOCK_BINS: the bins of ``t - t_SFT`` [Gyr] of the strip and the window means."""


def _delay(F, ev, clock):
    return F[EVENTS[ev][0]].to_numpy(float) - F[EVENTS[clock][0]].to_numpy(float)


def event_ladder(F, label, events=V10_EVENTS, clock="sft", unique=True, order=None, names=None, nmin=3):
    """Per side and event, the delay ``t_<event> - t_<clock>`` [Gyr] -> DataFrame ``group, name, event, n_side,
    defined, before, p5, p16, p50, p84, p95`` (``defined`` = the fraction of the side where the event exists,
    ``before`` = the fraction of those where it precedes the clock event; percentiles NaN below ``nmin``)."""
    import pandas as pd
    F = _rows(F, unique)
    rows = []
    for v, m, nm in split_groups(F, label, order, names):
        for ev in events:
            d = _delay(F, ev, clock)[m]
            f = np.isfinite(d)
            p = np.percentile(d[f], [5, 16, 50, 84, 95]) if f.sum() >= nmin else [np.nan] * 5
            rows.append(dict(group=v, name=nm, event=ev, n_side=int(m.sum()), defined=float(f.mean()) if m.any() else np.nan,
                             before=float((d[f] < 0).mean()) if f.any() else np.nan,
                             **dict(zip(("p5", "p16", "p50", "p84", "p95"), map(float, p)))))
    return pd.DataFrame(rows)


def event_track(F, label, q, events=V10_EVENTS, clock="sft", unique=True, order=None, names=None, nmin=5,
                stat="median"):
    """``q`` AT the critical points per side -> DataFrame ``group, name, event, t, y, lo, hi, n``: ``t`` the side-median
    delay from the clock event, ``y`` the side-median ``<q>_<event>`` and its 16-84 % spread over galaxies (needs
    ``branch_pass(..., epochs=events)``; an event without its column is skipped, a point below ``nmin`` is NaN).
    ``stat="mean"``: ``y`` is the side mean (the delay stays the median)."""
    import pandas as pd
    F = _rows(F, unique)
    rows = []
    for v, m, nm in split_groups(F, label, order, names):
        for ev in events:
            col = f"{q}_{ev}"
            if col not in F:
                continue
            y = F.loc[m, col].to_numpy(float)
            d = _delay(F, ev, clock)[m]
            ok = np.isfinite(y) & np.isfinite(d)
            if ok.sum() < nmin:
                rows.append(dict(group=v, name=nm, event=ev, t=np.nan, y=np.nan, lo=np.nan, hi=np.nan, n=int(ok.sum())))
                continue
            yc = np.mean(y[ok]) if stat == "mean" else np.median(y[ok])
            rows.append(dict(group=v, name=nm, event=ev, t=float(np.median(d[ok])), y=float(yc),
                             lo=float(np.percentile(y[ok], 16)), hi=float(np.percentile(y[ok], 84)), n=int(ok.sum())))
    return pd.DataFrame(rows)


def bin_means(F, R, q, lo, hi, clock="sft"):
    """Per row of ``F`` the mean of ``q`` over its own snapshots with ``lo <= t - t_<clock> < hi`` (NaN without one)."""
    col = EVENTS[clock][0]
    out = np.full(len(F), np.nan)
    for i, (te, ri) in enumerate(zip(F[col].to_numpy(float), F["ridx"].to_numpy(int))):
        if not np.isfinite(te):
            continue
        dt, y = R[ri]["t"] - te, np.asarray(R[ri][q], float)
        m = (dt >= lo) & (dt < hi) & np.isfinite(y)
        if m.any():
            out[i] = float(np.mean(y[m]))
    return out


def clock_contrast(F, R, label, a, b, q, clock="sft", edges=CLOCK_EDGES, unique=True, nmin=5):
    """Per bin of ``t - t_<clock>``: side ``a`` against side ``b`` in ``q`` -> DataFrame ``lo, hi, n_a, n_b, med_a,
    med_b, p`` (Mann-Whitney, two-sided; NaN when a side has fewer than ``nmin`` galaxies in the bin)."""
    import pandas as pd
    from scipy.stats import mannwhitneyu
    F = _rows(F, unique)
    lab = F[label].to_numpy(dtype=object)
    ma, mb = lab == a, lab == b
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        v = bin_means(F, R, q, lo, hi, clock)
        xa, xb = v[ma & np.isfinite(v)], v[mb & np.isfinite(v)]
        p = mannwhitneyu(xa, xb).pvalue if len(xa) >= nmin and len(xb) >= nmin else np.nan
        rows.append(dict(lo=lo, hi=hi, n_a=len(xa), n_b=len(xb), med_a=np.median(xa) if len(xa) else np.nan,
                         med_b=np.median(xb) if len(xb) else np.nan, p=p))
    return pd.DataFrame(rows)


SCORE_WINDOWS = (("wjet", (-1.0, 0.0)), ("wjet", (0.0, 0.5)), ("lfgas", (-1.0, 0.0)))
"""Part 2d's scorecard windows: w_jet before SFT [SFT-1, SFT), after it [SFT, SFT+0.5), the pre-SFT gas fraction
(its dlfg_pre, here the mean of log f_gas instead of the log of the mean f_gas)."""

SCORE_COLUMNS = ("lms_anc", "tau_q", "t_post")
"""Part 2d's confounds read on ``F``: log M* at the anchor (Part 2d: at the anchor too), tau_q, the time since the
SFT (its dclock was the time since QT)."""


def side_contrasts(F, R, label, a, b, windows=SCORE_WINDOWS, columns=SCORE_COLUMNS, clock="sft", unique=True,
                   **kw):
    """The scorecard of side ``a`` against side ``b`` -> DataFrame ``metric, n_a, n_b, diff, lo, hi``: the difference
    of the side medians of each window mean (``(q, (lo, hi))`` on the clock) and of each ``F`` column, with the
    16-84 % of a bootstrap that resamples within each side (Part 2d's ``_p2d_score``; ``kw``: :data:`V10_DEFAULTS`)."""
    import pandas as pd
    o = {**V10_DEFAULTS, **kw}
    F = _rows(F, unique)
    lab = F[label].to_numpy(dtype=object)
    ia, ib = np.flatnonzero(lab == a), np.flatnonzero(lab == b)
    vals = {f"{q}[{lo:+g},{hi:+g})": bin_means(F, R, q, lo, hi, clock) for q, (lo, hi) in windows}
    vals.update({c: F[c].to_numpy(float) for c in columns if c in F})

    def dmed(v, xa, xb):
        x, y = v[xa], v[xb]
        x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        return np.median(x) - np.median(y) if len(x) and len(y) else np.nan

    rng = np.random.default_rng(o["seed"])
    draws = [(rng.choice(ia, len(ia)), rng.choice(ib, len(ib))) for _ in range(o["nboot"])] \
        if len(ia) >= o["nmin"] and len(ib) >= o["nmin"] else []
    rows = []
    for k, v in vals.items():
        bs = [dmed(v, xa, xb) for xa, xb in draws]
        ok = len(draws) > 0
        rows.append(dict(metric=k, n_a=len(ia), n_b=len(ib), diff=dmed(v, ia, ib) if ok else np.nan,
                         lo=np.nanpercentile(bs, 16) if ok else np.nan, hi=np.nanpercentile(bs, 84) if ok else np.nan))
    return pd.DataFrame(rows)
