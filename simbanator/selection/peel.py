"""The peel: THE selection of the dusty / dust-poor quenched galaxies (starburst_vs_aging Part 1b, Q4).

A map of one quantity (``on``, log M_dust/M* by default) against an event clock (``clock``, the jet
activation by default) is built from every galaxy's track. Each epoch column is a KDE scaled to its own
peak; a column with enough galaxies may have a VALLEY between its two highest modes. Then:

- STAGE 1: the most populated connected blob of BRIGHT cells ABOVE the valley; every track that spends at
  least ``nhit`` epochs inside it is group 1 (``names[0]``, the dusty QGs).
- STAGE 2: the same map WITHOUT group 1's tracks; the most populated bright blob BELOW the valley (cells
  already taken excluded) gives group 2 (``names[1]``, the dust-poor QGs).
- STAGE 3: every other track that exists after ``t0`` is group 3 (``names[2]``, the intermediates).
  A track that qualifies for both regions is a crosser: with ``pure`` it goes to the intermediates.

``calibrate`` names the boxes the two regions are FOUND on (pooled); the same cells are then peeled off
every box, so a small box is only asked whether its galaxies fall in them. ``regions`` replaces the search
by two hand-given rectangles ``(t_lo, t_hi, y_lo, y_hi)``.

A line-by-line port of the notebook cell (the knob names map one to one: ``P1B_*`` / ``P1D_*`` ->
:data:`PEEL_DEFAULTS`); the figures stay in ``projects/q4_dgr_split/the_split.ipynb``. Every project reads the
result through the ``peel_labels`` product, never by re-running the peel.

- :func:`peel`            the regions and the three groups of every box -> :class:`dict` (see its docstring)
- :func:`peel_labels`     the membership on every branch row (anchors of one galaxy share its ``gid``)
- :func:`restrictiveness` the group sizes under other ``bright`` / ``nhit`` settings (the P1D_SCAN table)
- the stage functions (``col_modes``, ``stage_dens``, ``bright_cells``, ``pick_region``, ``find_regions``,
  ``assign`` ...) for figures that redraw a stage
"""
import numpy as np

__all__ = ["PEEL_DEFAULTS", "peel_config", "map_grid", "col_modes", "label_cc", "stage_dens", "bright_cells",
           "stage_cnt", "side_mask", "pick_region", "rect_mask", "fill_gaps", "hits", "inside", "find_regions",
           "assign", "peel", "peel_labels", "restrictiveness"]

PEEL_DEFAULTS = dict(
    on="lfd",            # P1D_ON: the quantity whose map is peeled
    clock="jet",         # P1B_CLOCK: the event the abscissa is zeroed on
    uniq=True,           # P1B_UNIQ: galaxies (the de-duplicated rows), not anchors
    nmin=3,              # P1B_NMIN: an epoch column is used only with this many galaxies
    nper=50,             # P1B_NPER: ... and its valley is trusted only with this many
    ylim=(1, 99),        # P1B_YLIM: percentile range of the y axis over every epoch of the boxes peeled
    bw=0.5,              # P1B_BW: KDE bandwidth per column, x Scott's rule
    prom=0.15,           # P1B_PROM: a peak stands this far above the column's lowest point
    deep=0.75,           # P1B_DEEP: two peaks are two modes only if the valley falls below this x the lower one
    floors=None,         # P1B_FLOORS: {quantity: censoring floor}; None = {"lfd": -6.5, "lssfr": log10(1e-19)}
    t0=0.0,              # P1D_T0: regions are looked for only after this point on the clock [Gyr]
    ny=60,               # P1D_NY: the cells of the map
    bright=0.6,          # P1D_BRIGHT: a cell is bright within this fraction of the peak of its own side
    mincell=3,           # P1D_MINCELL: a blob smaller than this is not a region
    mingal=10,           # P1D_MINGAL: a region fewer tracks enter is dropped
    bridge=1,            # P1D_BRIDGE: epochs of gap a region may jump
    nhit=3,              # P1D_NHIT: epochs a track spends inside a region to belong to it
    fhit=0.0,            # P1D_FHIT: and this fraction of its epochs inside the region's window (0 = off)
    pure=True,           # P1D_PURE: a track in both regions belongs to neither
    regions=None,        # P1D_REG: None = found; or [(t_lo, t_hi, y_lo, y_hi), (t_lo, t_hi, y_lo, y_hi)]
    calibrate=("cis100", "cis50"),   # P1D_CAL: the boxes the regions are found on, pooled (None = each box)
    names=("dusty QGs", "dust-poor QGs", "intermediate"),   # P1D_NAMES: upper, lower, neither
)
"""starburst_vs_aging Part 1b's knob values (cluster copy, 2026-10-12 run)."""


def peel_config(**kw):
    """:data:`PEEL_DEFAULTS` updated with ``kw`` (unknown keys raise); ``floors`` filled in."""
    bad = set(kw) - set(PEEL_DEFAULTS)
    if bad:
        raise KeyError(f"unknown peel knob(s): {sorted(bad)}")
    c = dict(PEEL_DEFAULTS, **kw)
    if c["floors"] is None:
        c["floors"] = {"lfd": -6.5, "lssfr": float(np.log10(1e-19))}
    c["names"] = tuple(c["names"])
    return c


def map_grid(tracks, ylim=(1, 99), ny=60):
    """(edges, centres) of the y axis: the ``ylim`` percentiles of every finite value in ``tracks`` (a list
    of (n, n_t) arrays), cut into ``ny`` cells."""
    pool = np.concatenate([np.asarray(a, float).ravel() for a in tracks])
    pool = pool[np.isfinite(pool)]
    lo, hi = np.nanpercentile(pool, ylim)
    ye = np.linspace(lo, hi, ny + 1)
    return ye, 0.5 * (ye[1:] + ye[:-1])


def _at_floor(q, v, tol, floors):
    f = floors.get(q)
    return f is not None and abs(v - f) <= tol


def col_modes(y, gy, q, c):
    """The modes of one column, the valley between the two highest and its depth as a fraction of the lower
    peak -> (modes, valley, depth). A peak stands ``prom`` above the column floor and never sits on a known
    censoring floor; two peaks are two modes only if the valley falls to ``deep`` of the lower one."""
    if y is None:
        return [], np.nan, 1.0
    pk = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1
    pk = pk[y[pk] - y.min() >= c["prom"]]
    tol = 3.0 * float(gy[1] - gy[0])
    pk = np.array([i for i in pk if not _at_floor(q, gy[i], tol, c["floors"])], int)
    if len(pk) < 2:
        return [float(gy[i]) for i in pk], np.nan, 1.0
    a, b = sorted(pk[np.argsort(y[pk])[-2:]])
    lo = a + int(np.argmin(y[a:b + 1]))
    if y[lo] > c["deep"] * min(y[a], y[b]):
        return [float(gy[i]) for i in pk], np.nan, 1.0
    return [float(gy[i]) for i in pk], float(gy[lo]), float(y[lo] / min(y[a], y[b]))


def label_cc(mask):
    """Connected components of a boolean mask, 4-connectivity (scipy, or a flood fill without it)."""
    try:
        from scipy.ndimage import label as _lab
        return _lab(mask)[0]
    except Exception:
        out = np.zeros(mask.shape, int)
        cur = 0
        for s0 in range(mask.shape[0]):
            for s1 in range(mask.shape[1]):
                if mask[s0, s1] and not out[s0, s1]:
                    cur += 1
                    stack = [(s0, s1)]
                    while stack:
                        a, b = stack.pop()
                        if not (0 <= a < mask.shape[0] and 0 <= b < mask.shape[1]):
                            continue
                        if out[a, b] or not mask[a, b]:
                            continue
                        out[a, b] = cur
                        stack += [(a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)]
        return out


def stage_dens(A, rows, gy, c, q=None):
    """The per-column KDE (scaled to its peak) of the rows still in play, the per-column valley (only where
    ``nper`` galaxies are) and the counts -> (D (ny, nt), valley (nt,), n (nt,))."""
    from ..stats import scaled_kde
    nt = A.shape[1]
    D = np.full((len(gy), nt), np.nan)
    spl, n = np.full(nt, np.nan), np.zeros(nt, int)
    for j in range(nt):
        v = A[rows, j]
        v = v[np.isfinite(v)]
        n[j] = len(v)
        if len(v) >= max(5, c["nmin"]):
            y = scaled_kde(v, gy, bw_factor=c["bw"])
            if y is not None:
                D[:, j] = y
                if n[j] >= max(c["nmin"], c["nper"]):
                    spl[j] = col_modes(y, gy, c["on"] if q is None else q, c)[1]
    return D, spl, n


def bright_cells(D, spl, gy, thr):
    """Bright cells side by side of each column's valley: within ``thr`` of the peak OF ITS OWN SIDE; the
    valley row itself is never bright, so the two sides cannot connect through it."""
    B = np.zeros(D.shape, bool)
    for j in range(D.shape[1]):
        col = D[:, j]
        if not np.isfinite(col).any() or np.nanmax(col) <= 0:
            continue
        if np.isfinite(spl[j]):
            k = int(np.argmin(np.abs(gy - spl[j])))
            for sl in (slice(0, k), slice(k + 1, None)):
                seg = col[sl]
                if np.isfinite(seg).any() and np.nanmax(seg) > 0:
                    B[sl, j] = np.nan_to_num(seg) >= thr * np.nanmax(seg)
        else:
            B[:, j] = np.nan_to_num(col) >= thr * np.nanmax(col)
    return B


def stage_cnt(A, rows, ye):
    """The galaxies per cell (absolute, so a region that empties looks empty)."""
    C = np.zeros((len(ye) - 1, A.shape[1]))
    for j in range(A.shape[1]):
        v = A[rows, j]
        v = v[np.isfinite(v)]
        C[:, j] = np.histogram(v, bins=ye)[0]
    return C


def side_mask(spl, gy, side):
    """Cells above ("high") / below ("low") each column's valley; a column without one is all "low"."""
    M = np.zeros((len(gy), len(spl)), bool)
    for j in range(len(spl)):
        if np.isfinite(spl[j]):
            M[:, j] = gy > spl[j] if side == "high" else gy < spl[j]
        elif side == "low":
            M[:, j] = True
    return M


def pick_region(B, cnt, tg, c, taken=None):
    """The MOST POPULATED connected blob of bright cells after ``t0`` (connectivity on a mask dilated by
    ``bridge`` epochs along the clock; the cells themselves unchanged); None when none is big enough."""
    m = B.copy()
    m[:, np.asarray(tg) < c["t0"]] = False
    if taken is not None:
        m &= ~taken
    mb = m.copy()
    for s in range(1, int(c["bridge"]) + 1):
        mb[:, s:] |= m[:, :-s]
        mb[:, :-s] |= m[:, s:]
    lab = np.where(m, label_cc(mb), 0)
    best, bmask = -1.0, None
    for u in range(1, int(lab.max()) + 1):
        mm = lab == u
        if mm.sum() < c["mincell"]:
            continue
        mass = float(cnt[mm].sum())
        if mass > best:
            best, bmask = mass, mm
    return bmask


def rect_mask(rect, gy, tg):
    """A hand-given (t_lo, t_hi, y_lo, y_hi) as a mask on the map."""
    t0, t1, y0, y1 = rect
    tg = np.asarray(tg)
    M = np.zeros((len(gy), len(tg)), bool)
    M[np.ix_((gy >= y0) & (gy <= y1), (tg >= t0) & (tg <= t1))] = True
    return M


def fill_gaps(M, bridge):
    """Every column the bridging jumped is filled across the y-range its two neighbours span (a region graded
    at +1.0 and +1.5 Gyr is one region, not stripes)."""
    if M is None or not M.any():
        return M
    out = M.copy()
    cols = np.flatnonzero(M.any(axis=0))
    for a, b in zip(cols[:-1], cols[1:]):
        if 1 < b - a <= int(bridge) + 1:
            lo = min(np.flatnonzero(M[:, a]).min(), np.flatnonzero(M[:, b]).min())
            hi = max(np.flatnonzero(M[:, a]).max(), np.flatnonzero(M[:, b]).max())
            for j in range(a + 1, b):
                out[lo:hi + 1, j] = True
    return out


def hits(A, mask, ye):
    """Epochs each track spends inside ``mask``."""
    n = np.zeros(len(A), int)
    for j in range(A.shape[1]):
        v = A[:, j]
        ok = np.isfinite(v)
        if not ok.any():
            continue
        ib = np.clip(np.digitize(v[ok], ye) - 1, 0, len(ye) - 2)
        n[np.flatnonzero(ok)] += mask[ib, j].astype(int)
    return n


def inside(A, M, ye, c, nhit=None, fhit=None):
    """Tracks IN region ``M``: >= ``nhit`` epochs inside, and >= ``fhit`` of their epochs within the region's
    own columns (0 = off)."""
    nhit = c["nhit"] if nhit is None else nhit
    fhit = c["fhit"] if fhit is None else fhit
    if M is None:
        return np.zeros(len(A), bool)
    n = hits(A, M, ye)
    ok = n >= nhit
    if fhit > 0:
        cols = M.any(axis=0)
        have = np.isfinite(A[:, cols]).sum(axis=1)
        ok &= n >= fhit * np.maximum(have, 1)
    return ok


def find_regions(A, tg, ye, yc, c, thr=None, nhit=None):
    """The two regions peeled in order off ``A`` -> ([mask_high | None, mask_low | None], notes)."""
    thr = c["bright"] if thr is None else thr
    masks, note, rows = [], [], np.ones(len(A), bool)
    taken = np.zeros((len(yc), len(tg)), bool)
    for k, side in enumerate(("high", "low")):
        D, spl, _ = stage_dens(A, rows, yc, c)
        C = stage_cnt(A, rows, ye)
        B = bright_cells(D, spl, yc, thr)
        if c["regions"] is not None:
            M = rect_mask(c["regions"][k], yc, tg)
        elif k == 0:
            M = pick_region(B & side_mask(spl, yc, "high"), C, tg, c) if np.isfinite(spl).any() else None
            if M is None:
                note.append("no bright region above a valley — the most populated bright blob instead")
                M = pick_region(B, C, tg, c)
            M = fill_gaps(M, c["bridge"])
        else:
            M = fill_gaps(pick_region(B & side_mask(spl, yc, "low"), C, tg, c, taken=taken), c["bridge"])
        if M is None:
            masks.append(None)
            continue
        n_in = int((inside(A, M, ye, c, nhit) & rows).sum())
        if n_in < c["mingal"]:
            note.append(f"the {side} region holds only {n_in} tracks (< mingal) — dropped")
            masks.append(None)
            continue
        taken = taken | M
        rows = rows & ~(inside(A, M, ye, c, nhit) & rows)
        masks.append(M)
    return masks, note


def assign(A, masks, tg, ye, c, nhit=None, fhit=None, pure=None):
    """The three groups -> (labels (object array, "" = no track after t0), overlap high->low, low->high,
    crossers). The two overlaps are measured BEFORE the purity rule."""
    pure = c["pure"] if pure is None else pure
    G = c["names"]
    has = np.isfinite(A[:, np.asarray(tg) >= c["t0"]]).any(axis=1)
    inh = inside(A, masks[0], ye, c, nhit, fhit)
    inl = inside(A, masks[1], ye, c, nhit, fhit)
    xo = float(np.mean(inl[inh])) if inh.any() and masks[1] is not None else np.nan
    xo2 = float(np.mean(inh[inl])) if inl.any() and masks[0] is not None else np.nan
    both = inh & inl
    grp = np.array([""] * len(A), dtype=object)
    if pure:
        grp[inh & ~both] = G[0]
        grp[inl & ~both] = G[1]
    else:
        grp[inl] = G[1]
        grp[inh] = G[0]
    grp[(grp == "") & has] = G[2]
    return grp, xo, xo2, int(both.sum())


def peel(tracks, tg, ypool=None, **kw):
    """THE PEEL of every box.

    ``tracks``: {box: (n_rows, len(tg)) array of the peeled quantity on the clock}, one row per galaxy
    (the caller passes the de-duplicated rows when ``uniq``); ``tg``: the clock grid; ``ypool``: the arrays
    whose ``ylim`` percentiles set the map's y range (default ``tracks``; the notebook used every branch row,
    anchors included); ``kw``: :data:`PEEL_DEFAULTS` overrides.

    Returns a dict: ``config``, ``ye`` / ``yc`` (the map's y edges / centres), ``calibrated_on`` (list, empty
    when each box finds its own), ``masks`` / ``notes`` of the calibration, and ``boxes`` = {box: dict(A,
    grp, masks, notes, overlap, overlap_back, crossers, stages)}; ``stages`` = three dicts (dens, n, mask,
    rows): the map still in play at each stage, as the notebook draws it.
    """
    c = peel_config(**kw)
    tg = np.asarray(tg, float)
    boxes = list(tracks)
    ye, yc = map_grid(list(ypool) if ypool is not None else [tracks[b] for b in boxes], c["ylim"], c["ny"])
    cal = [b for b in (c["calibrate"] or []) if b in tracks]
    out = dict(config=c, ye=ye, yc=yc, calibrated_on=cal, masks=None, notes=[], boxes={})
    if cal:
        out["masks"], out["notes"] = find_regions(np.vstack([tracks[b] for b in cal]), tg, ye, yc, c)
    for b in boxes:
        A = np.asarray(tracks[b], float)
        masks, note = (out["masks"], list(out["notes"])) if cal else find_regions(A, tg, ye, yc, c)
        grp, xo, xo2, nb = assign(A, masks, tg, ye, c)
        rows, st = np.ones(len(A), bool), []
        for k in range(2):
            D, _, n = stage_dens(A, rows, yc, c)
            st.append(dict(dens=D, n=n, mask=masks[k], rows=rows.copy()))
            rows = rows & (grp != c["names"][k])
        D, _, n = stage_dens(A, rows, yc, c)
        st.append(dict(dens=D, n=n, mask=None, rows=rows.copy()))
        out["boxes"][b] = dict(A=A, grp=grp, masks=masks, notes=note, overlap=xo, overlap_back=xo2, crossers=nb,
                               stages=st)
    return out


def peel_labels(F, grp, uniq_col="uniq", gid_col="gid", label="grp_peel"):
    """The membership on EVERY branch row of one box's ``F``: ``grp`` is in the order of ``F[uniq]``; an
    anchor of the same galaxy inherits it through ``gid``. -> object array (``""`` = unlabelled)."""
    u = F[uniq_col].to_numpy(bool)
    m = dict(zip(F[gid_col].to_numpy()[u], grp))
    return np.array([m.get(g, "") for g in F[gid_col].to_numpy()], dtype=object)


def restrictiveness(A, tg, ye, yc, c=None, thresholds=(0.45, 0.6, 0.75), nhits=(2, 3, 4)):
    """The P1D_SCAN table: the group sizes on ``A`` (the calibration pool) under other ``bright`` / ``nhit``
    values (the configured pair always included) -> list of dicts (bright, nhit, n per group, crossers,
    overlap, current)."""
    c = peel_config() if c is None else c
    rows = []
    for thr in sorted(set(thresholds) | {c["bright"]}):
        mk, _ = find_regions(A, tg, ye, yc, c, thr=thr)
        for nh in sorted(set(nhits) | {c["nhit"]}):
            g, x, _, nb = assign(A, mk, tg, ye, c, nhit=nh)
            rows.append(dict(bright=thr, nhit=nh, **{n: int((g == n).sum()) for n in c["names"]}, crossers=nb,
                             overlap=x, current=bool(thr == c["bright"] and nh == c["nhit"])))
    return rows
