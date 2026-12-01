"""Generic sample rules and the dust label.

The candidate divisions of the quenched population (coupling class, X-ray class, kappa_gas, peel, ...)
belong to projects/divisions, not here.

- :func:`quenched_sample`  the quenched selection (the m25 rule by default) -> mask + the individual cuts
- :func:`anchor_sample`    view V1: the quenched rule on the catalogue cache + mass / redshift / age cuts,
                           with the anchor quantities and the dust label as columns
- :func:`dust_label`       dusty / dust-poor on log M_dust/M* at a threshold
- :func:`dusty_from_av`    1 / 0 / -1 (not measured) from an attenuation
- :func:`mass_bins`        bin index of log M* on fixed edges
- :func:`sf_controls`      star-forming partners matched in stellar mass to a quenched sample
- :func:`rt_sample`        the m25 RT selection table on anchor_histories + critical_points (module rt_sample)
- module ``analogues``      analogues of observed targets in a (log M*, age) box (the RT campaigns' selection):
                           caesar_arrays / select_analogues / analogue_union / write_union
"""
import numpy as np

__all__ = ["M25_RULE", "quenched_sample", "anchor_sample", "dust_label", "dusty_from_av", "mass_bins", "sf_controls", "ism_columns"]

# The m25 rule (powderday_flux_quenched_m25 Part 2, paper_ism_prediction_boxes Part 1).
M25_RULE = dict(mass_floor=10.0, passive_factor=0.2, ngas_min=21, nstar_min=20, dust_to_h2_min=1e-4)


def quenched_sample(mstar, sfr, t_hubble_yr, ngas=None, nstar=None, mdust=None, mh2=None, central=None,
                    mass_floor=10.0, passive_factor=0.2, ngas_min=21, nstar_min=20, dust_to_h2_min=1e-4,
                    centrals_only=False):
    """The quenched selection at one epoch -> ``(mask, {cut name: mask})``.

    Cuts: ``massive`` (log M* > ``mass_floor``), ``passive`` (sSFR < ``passive_factor`` / t_H, the QT
    threshold of the quench finder), ``ngas`` / ``nstar`` (at least that many particles), ``dust/H2``
    (``M_dust >= dust_to_h2_min x M_H2``, written as a product so M_H2 = 0 rows pass) and, with
    ``centrals_only``, ``central``. A cut whose input is None is skipped (it passes everything).
    The defaults are the m25 rule; the older residual_dust / quench_mode samples used
    ``mass_floor=9.5, ngas_min=5 / 10`` and no dust/H2 cut.
    """
    mstar = np.asarray(mstar, float); sfr = np.asarray(sfr, float)
    with np.errstate(all="ignore"):
        ssfr = np.where(mstar > 0, sfr / mstar, np.nan)
        lm = np.log10(np.where(mstar > 0, mstar, np.nan))
    cuts = {"massive": lm > mass_floor, "passive": ssfr < passive_factor / np.asarray(t_hubble_yr, float)}
    if ngas is not None and ngas_min is not None:
        cuts["ngas"] = np.asarray(ngas, float) >= ngas_min
    if nstar is not None and nstar_min is not None:
        cuts["nstar"] = np.asarray(nstar, float) >= nstar_min
    if mdust is not None and mh2 is not None and dust_to_h2_min is not None:
        with np.errstate(all="ignore"):
            cuts["dust/H2"] = np.asarray(mdust, float) >= dust_to_h2_min * np.asarray(mh2, float)
    if centrals_only and central is not None:
        cuts["central"] = np.asarray(central, float) > 0
    mask = np.ones(len(mstar), bool)
    for m in cuts.values():
        mask &= m
    return mask, cuts


def anchor_sample(cat, rule=None, mass_min=None, z_max=None, age_min=None, age_max=None, dusty_cut=-4.0,
                  floor=-6.5, he=1.36, ssfr_floor=1e-19):
    """View V1 (starburst_vs_aging Part 0): the quenched anchors of a catalogue table -> ``(QM, tolls)``.

    ``cat``: the ``ism_prediction_catalogue`` rows (``mstar``, ``sfr``, ``t_H_gyr``, ``ngas``, ``nstar``,
    ``mdust``, ``mh2``, ``mgas``, ``mbh``, ``kappa_gas``, ``z``, ``age`` ...). ``rule``: the
    :func:`quenched_sample` keywords (default :data:`M25_RULE`). Then, in this order: log M* >
    ``mass_min``, z <= ``z_max``, age >= ``age_min``, age <= ``age_max`` (None skips a cut).
    Adds ``log_mstar``, ``lfd`` (zero dust at ``floor``, never dropped), ``lfgas``, ``lfh2`` (x ``he``),
    ``lssfr``, ``log_mbh``, ``kz_cat`` (kappa_gas in isotropic sigmas) and ``pop`` = the dust LABEL
    (``"dusty"`` at lfd >= ``dusty_cut``, else ``"pure"``): an observable, not a division.
    ``tolls``: ``[(cut, rows it removed)]`` after the quenched rule, for the printout.
    """
    from ..particles.kinematics import kappa_significance
    rule = dict(M25_RULE if rule is None else rule)
    ok, _ = quenched_sample(cat["mstar"], cat["sfr"], np.asarray(cat["t_H_gyr"], float) * 1e9, ngas=cat["ngas"],
                            nstar=cat["nstar"], mdust=cat["mdust"], mh2=cat["mh2"], **rule)
    Q = cat[ok].copy()
    col = lambda c: Q[c].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ms = np.where(col("mstar") > 0, col("mstar"), np.nan)
        Q["log_mstar"] = np.log10(ms)
        fd = col("mdust") / ms
        Q["lfd"] = np.where(fd > 0, np.log10(np.where(fd > 0, fd, 1.0)), floor)
        Q["lfgas"] = np.log10(np.where(col("mgas") > 0, col("mgas") / ms, np.nan))
        Q["lfh2"] = np.log10(np.where(col("mh2") > 0, he * col("mh2") / ms, np.nan))
        Q["lssfr"] = np.log10(np.clip(np.maximum(col("sfr"), 0.0) / ms, ssfr_floor, None))
        mbh = col("mbh") if "mbh" in Q else np.full(len(Q), np.nan)
        Q["log_mbh"] = np.where(mbh > 0, np.log10(np.where(mbh > 0, mbh, 1.0)), np.nan)
        if "kappa_gas" in Q:
            Q["kz_cat"] = kappa_significance(col("kappa_gas"), col("ngas"))
    cuts = []
    if mass_min is not None:
        cuts.append((f"log M* > {mass_min:g}", col("log_mstar") > mass_min))
    if z_max is not None:
        cuts.append((f"z <= {z_max:g}", col("z") <= float(z_max) + 1e-9))
    if age_min is not None:
        cuts.append((f"age >= {age_min:g} Gyr", col("age") >= float(age_min)))
    if age_max is not None:
        cuts.append((f"age <= {age_max:g} Gyr", col("age") <= float(age_max)))
    keep, tolls = np.ones(len(Q), bool), []
    for lab, m in cuts:
        tolls.append((lab, int((keep & ~m).sum())))
        keep &= m
    Q = Q[keep].reset_index(drop=True)
    Q["pop"] = np.where(Q["lfd"].to_numpy(float) >= dusty_cut, "dusty", "pure")
    return Q, tolls


def dust_label(mdust, mstar, log_threshold=-5.0):
    """``(dusty, dust_poor)`` masks on log10(M_dust/M*) > threshold; galaxies with an undefined fraction are in neither."""
    with np.errstate(all="ignore"):
        f = np.where(np.asarray(mstar, float) > 0, np.asarray(mdust, float) / np.asarray(mstar, float), np.nan)
    ok = np.isfinite(f)
    dusty = ok & (f > 10.0 ** log_threshold)
    return dusty, ok & ~dusty


def dusty_from_av(av, threshold=0.1):
    """1 where A_V > threshold, 0 where it is not, -1 where A_V is not measured (NaN)."""
    av = np.asarray(av, float)
    return np.where(np.isnan(av), -1, (av > threshold).astype(int))


def mass_bins(log_mstar, edges):
    """Bin index of each log M* on ``edges`` (``[lo, hi)``), -1 outside or NaN."""
    lm = np.asarray(log_mstar, float)
    b = np.full(len(lm), -1, int)
    for k in range(len(edges) - 1):
        b[(lm >= edges[k]) & (lm < edges[k + 1])] = k
    return b


def sf_controls(log_mstar, eligible, quenched_ids, quenched_logm, ratio=1):
    """Star-forming partners for a quenched sample: for each quenched galaxy (most massive first) the ``ratio``
    eligible galaxies nearest in log M*, without replacement.

    ``log_mstar`` / ``eligible`` run over the whole catalogue (``eligible``: the star-forming cuts);
    galaxies already in ``quenched_ids`` are never picked. Returns a list of
    ``(control index, matched quenched id, Δlog M*)``.
    """
    lm = np.asarray(log_mstar, float)
    cand = np.where(np.asarray(eligible, bool) & ~np.isin(np.arange(len(lm)), np.asarray(quenched_ids, int)))[0]
    taken, out = set(), []
    qlm = np.asarray(quenched_logm, float)
    for qi in np.argsort(qlm)[::-1]:
        if not np.isfinite(qlm[qi]):
            continue
        for _ in range(ratio):
            free = np.array([c for c in cand if c not in taken], int)
            if not free.size:
                break
            c = int(free[np.argmin(np.abs(lm[free] - qlm[qi]))])
            taken.add(c)
            out.append((c, int(np.asarray(quenched_ids)[qi]), float(lm[c] - qlm[qi])))
    return out


def ism_columns(cat, he=1.36, sfr_col="sfr", mstar_col="mstar", r_proj=0.75):
    """View V7 (paper_ism_prediction_boxes Part 1 ``derive``): the ISM-grid axes of catalogue rows -> a copy with
    ``log_mstar`` (whole galaxy), ``fdust`` = M_dust / M*, ``fh2`` = he x M_H2 / M*, ``fgas`` = M_gas / M*, ``ssfr`` =
    max(``sfr_col``, 0) / M* (zero kept: drawn at the floor), ``re`` = ``r_proj`` x the 3-D stellar half-mass radius
    [kpc, physical], ``sig_e`` = 0.5 M* / pi re^2. ``mstar_col`` is the M* behind the ratios ("mstar" | "mstar_30").
    Zero dust / H2 stay zero (dropped on a log axis, never floored). The jet-mode proxy of ``derive`` is not ported
    (the AGN-state division was rejected, 2026-11-27)."""
    G = cat.copy()
    ms = G[mstar_col].to_numpy(float)
    ms = np.where(ms > 0, ms, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        G["log_mstar"] = np.log10(G["mstar"].to_numpy(float))
        G["fdust"] = G["mdust"].to_numpy(float) / ms
        G["fh2"] = he * G["mh2"].to_numpy(float) / ms
        G["fgas"] = G["mgas"].to_numpy(float) / ms
        G["ssfr"] = np.maximum(G[sfr_col].to_numpy(float), 0.0) / ms
        G["re"] = r_proj * G["r_half_star"].to_numpy(float)
        G["sig_e"] = np.where(G["re"] > 0, 0.5 * ms / (np.pi * G["re"] ** 2), np.nan)
    return G


# the m25 RT sample on the shared products (imported last: it uses the functions above)
from .rt_sample import rt_sample  # noqa: E402
from . import analogues  # noqa: E402
__all__ += ["rt_sample", "analogues"]
