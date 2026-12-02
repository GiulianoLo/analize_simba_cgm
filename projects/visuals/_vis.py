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
"""
import numpy as np

__all__ = ["branch_rows", "peel_map", "group_style"]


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
