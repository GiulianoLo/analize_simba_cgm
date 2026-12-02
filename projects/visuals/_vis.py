"""Shared setup of the visuals notebooks (projects/visuals, restructure step 7, 2026-12-01).

``gallery`` and ``galaxy_movie`` both draw galaxies of the m25 quenched sample on their own star-ID chains, so both
start from the same branch pass (view V1) and the same labels:

- :func:`branch_rows`: starburst_vs_aging Part 0 + Part 1 on the library for ONE box - ``selection.anchor_sample``
  on ``ism_prediction_catalogue`` with the [common] knobs (the Q4 sample: the same values as
  projects/q4_dgr_split/params.toml [common], so a galaxy here is the galaxy the peel labelled), then
  ``histories.branch_pass`` on ``anchor_histories`` + ``critical_points``. Adds the columns a gallery row needs:
  ``group`` (the Q4 peel, ``peel_labels``; "" when the peel did not place it or the product is missing), ``lms``,
  ``ngas`` / ``nstar`` / ``kappa_gas`` / ``kappa_star`` / ``lssfr`` at the anchor (the catalogue's), and the three
  formation redshifts (``histories.formation_redshifts``).
- :func:`jet_window` / :func:`pair_candidates` (qg_pair_movies): a chain from ``pre`` snapshots before the jet
  activation to the anchor, and every anchor of a redshift window classified disky / spheroidal (the catalogue's
  stellar kappa_rot) with its mergers inside that window.
"""
import numpy as np

__all__ = ["branch_rows", "peel_map", "group_style", "jet_window", "pair_candidates"]


def peel_map(box, verbose=True):
    """``{(anchor snap, gal_id): peel group}`` of ``peel_labels`` for ``box`` ({} when the product is missing)."""
    import pandas as pd
    from simbanator.io import products
    st = products.check("peel_labels")
    if st["status"] == "missing":
        if verbose:
            print("peel_labels missing: no galaxy has a group (projects/q4_dgr_split/the_split.ipynb with "
                  "WRITE_PEEL_LABELS = true writes it); name the galaxies by hand (PICK) meanwhile")
        return {}
    p = pd.read_csv(st["path"])
    p = p[p["box"].astype(str).str.strip() == box]
    return {(int(s), int(g)): str(c) for s, g, c in zip(p["snap"], p["gal_id"], p["grp_peel"])}


def group_style(groups, colors, labels=None):
    """{group: (colour, label)} for the drawn groups (a group without a colour gets grey)."""
    labels = labels or {}
    return {g: (colors.get(g, "0.5"), labels.get(g, g)) for g in groups}


def branch_rows(box, knobs, quantities=("lms", "lssfr", "lfd", "lfh2", "kappa_gas", "age"), verbose=True):
    """V1's branch pass of ``box`` on the [common] sample -> ``(F, R, CAT)``; ``F`` gains the gallery columns
    (module docstring). ``knobs``: the [common] dict (params.load)."""
    import pandas as pd
    from simbanator.io import products
    from simbanator.io.tables import read_table
    from simbanator.selection import anchor_sample
    from simbanator.histories import branch_pass, formation_redshifts
    k = knobs
    CAT = read_table(products.require("ism_prediction_catalogue")).to_pandas()
    CAT["box"] = CAT["box"].astype(str).str.strip()
    QM, tolls = anchor_sample(CAT, rule=dict(mass_floor=k["MASS_FLOOR"], passive_factor=k["PASSIVE_FACTOR"],
                                             ngas_min=k["NGAS_MIN"], nstar_min=k["NSTAR_MIN"],
                                             dust_to_h2_min=k["DUST_TO_H2_MIN"]),
                              mass_min=k["MASS_MIN"], z_max=k["Z_MAX"], age_min=k["AGE_MIN"], age_max=k["AGE_MAX"],
                              dusty_cut=k["DUSTY_CUT"], floor=k["FLOOR"], he=k["HE"], ssfr_floor=k["SSFR_FLOOR"])
    QM = QM[QM["box"] == box]
    if verbose:
        print(f"the sample ({box}): {len(QM)} quenched anchors (the Q4 rule: "
              + ", ".join(f"{l}: -{n}" for l, n in tolls if n) + ")")
    F, R = branch_pass(box, sample=QM, quantities=list(quantities), drop_broken=k["P1_DROP_BROKEN"], verbose=verbose,
                       carry=["z", "age", "log_mstar", "lfd", "lssfr", "kz_cat", "ngas", "nstar", "kappa_gas",
                              "kappa_star", "pop"],
                       he=k["HE"], floor=k["FLOOR"], ssfr_floor=k["SSFR_FLOOR"], passive_factor=k["PASSIVE_FACTOR"],
                       mass_floor=k["MASS_FLOOR"], tol=k["P1_TOL"], burst=k["P1_BURST"], peak_window=k["P1_PKW"],
                       nmin=k["P1_NMIN"], gate=k["XRAY_FGAS_MAX"], jet_logmbh=k["JET_LOGMBH"], jet_fedd=k["JET_FEDD"],
                       w_full=k["W_FULL"])
    if not len(F):
        raise RuntimeError(f"{box}: no branch survived the pass")
    F = F.reset_index(drop=True)
    F["lms"] = F["log_mstar"]
    pm = peel_map(box, verbose=verbose)
    F["group"] = [pm.get((int(s), int(g)), "") for s, g in zip(F["snap"], F["gal_id"])]
    F = pd.concat([F, formation_redshifts(F, R, age_col="age")], axis=1)
    if verbose:
        n = F["uniq"].to_numpy(bool)
        print(f"{len(F)} branch rows, {int(n.sum())} galaxies; peel groups: "
              + (", ".join(f"{g} {int(((F['group'] == g) & n).sum())}" for g in sorted(set(F["group"])) if g)
                 or "none (peel_labels missing)"))
    return F, R, CAT


def gas_end_leg(after, lfgas_min=-np.inf):
    """The forward leg (one value of ``histories.gallery.descendant_chains``) cut at the first snapshot with NO gas,
    that snapshot kept (the movie's last frame): no gas = the catalogue's M_gas = 0 (``lfgas`` NaN) or, with a finite
    ``lfgas_min``, log M_gas/M* below it. ``attrs["gas_end"]`` = that snapshot (None: gas to the end of the leg)."""
    if after is None or not len(after):
        return after
    lf = after["lfgas"].to_numpy(float) if "lfgas" in after else np.full(len(after), np.nan)
    gone = np.flatnonzero(~np.isfinite(lf) | (lf < float(lfgas_min)))
    out = after.iloc[: int(gone[0]) + 1] if len(gone) else after
    out = out.copy()
    out.attrs = dict(after.attrs, gas_end=int(after["esnap"].iloc[gone[0]]) if len(gone) else None)
    return out


def jet_window(F, R, key, pre=3, quantities=(), after=None):
    """The chain of ``key`` from ``pre`` chain snapshots before the jet activation (the snapshot nearest ``t_jet``)
    to the anchor, every snapshot kept -> ``chain_frames`` DataFrame (``attrs`` kept, + ``i_jet``), or None when
    the chain has no jet activation. ``after``: a forward leg past the anchor (e.g. :func:`gas_end_leg`), appended."""
    from simbanator.histories import gallery as G
    fr = G.chain_frames(F, R, key, quantities=list(quantities), after=after)
    tj = fr.attrs["events"].get("jet_on")
    if tj is None or not len(fr):
        return None
    ij = int(np.argmin(np.abs(fr["t"].to_numpy(float) - tj)))
    i0 = max(0, ij - int(pre))
    out = fr.iloc[i0:].reset_index(drop=True)
    out.attrs = dict(fr.attrs, i_jet=ij - i0, pre=int(pre), pre_short=int(pre) - (ij - i0))
    return out


def pair_candidates(F, R, box, z_range=(0.7, 1.2), disk_min=0.4, spheroid_max=0.3, morph="kappa_star", pre=3,
                    mu_minor=0.1, mu_major=0.25, verbose=True):
    """Every anchor of ``F`` with its redshift in ``z_range`` and a clear morphology -> DataFrame, one row per anchor:
    ``snap, gal_id, gid, z, lms, lfd, group`` (the Q4 peel), ``morph`` (the catalogue's ``morph`` column at the
    anchor), ``cls`` ("disky" >= ``disk_min``, "spheroidal" <= ``spheroid_max``), ``t_start, t_jet, t_anchor,
    n_frames`` (the :func:`jet_window`), ``n_major, n_minor, mergers`` (the mergers completed inside that window on
    the star-ID links, ``histories.chain_mergers``). Anchors without a jet activation are dropped (counted)."""
    import pandas as pd
    from simbanator.histories import gallery as G
    from simbanator.histories.mergers import _LinkCache
    z = F["z"].to_numpy(float)
    m = F[morph].to_numpy(float)
    sel = (z >= z_range[0]) & (z <= z_range[1]) & np.isfinite(m) & ((m >= disk_min) | (m <= spheroid_max))
    cache, rows, nojet = _LinkCache(box), [], 0
    for r in F[sel].itertuples():
        key = (int(r.snap), int(r.gal_id))
        fr = jet_window(F, R, key, pre=pre)
        if fr is None:
            nojet += 1
            continue
        M = G.chain_mergers(fr, box, mu_minor=mu_minor, mu_major=mu_major, cache=cache)
        rows.append(dict(snap=key[0], gal_id=key[1], gid=getattr(r, "gid", -1), z=float(r.z), lms=float(r.lms),
                         lfd=float(r.lfd), group=str(r.group), morph=float(getattr(r, morph)),
                         cls="disky" if getattr(r, morph) >= disk_min else "spheroidal",
                         t_start=float(fr["t"].iloc[0]), t_jet=float(fr.attrs["events"]["jet_on"]),
                         t_anchor=float(fr["t"].iloc[-1]), n_frames=len(fr), pre_short=fr.attrs["pre_short"],
                         n_major=int((M["kind"] == "major").sum()), n_minor=int((M["kind"] == "minor").sum()),
                         mergers=" ".join(f"{t:.2f}{'M' if k == 'major' else 'm'}" for t, k in zip(M["t"], M["kind"]))))
    out = pd.DataFrame(rows)
    if verbose:
        print(f"anchors at z {z_range[0]}-{z_range[1]} with {morph} >= {disk_min} (disky) or <= {spheroid_max} "
              f"(spheroidal): {int(sel.sum())}; {nojet} without a jet activation dropped; "
              + (", ".join(f"{c} {int((out['cls'] == c).sum())}" for c in ("disky", "spheroidal")) if len(out) else "none left"))
    return out
