"""View V3 (process map, step 7): a division in the resolved (particle-level) products.

dusty_qgs_kappa_selection Part 7 (the canonical member; agn_states_dusty_vs_pure Part 23, its copy for the
dose x geometry groups, merged into it), out of the notebook. It asks of the m25 resolved products what V2 asks
of the catalogue histories: does the division show in what a telescope would see? The numbers each figure is
made of (the drawing is in :mod:`simbanator.plotting.resolved`):

- :func:`annulus_table`   the per-(galaxy, sightline, annulus) quantities of the radial anatomy, from
                          ``annulus_ism_truth`` + ``aperture_truth`` (+ ``annulus_av_allincl``, ``annulus_kinematics``
                          when they exist);
- :func:`radial_profiles` (A): per side and annulus the median galaxy (each galaxy = the median over its
                          sightlines) with its bootstrap 16-84 % band, plus the star-forming controls;
- :func:`ks_table`        the K-S rows of ``ks_tracks`` in one aperture, with the beam-matched ("as ALMA-C11 would
                          measure it") coordinates of :func:`beam_match` and the core dust density ``lsig_dust``;
- :func:`ks_walk`         (B): per side the stage medians, intrinsic and as observed, the unresolved fraction;
- :func:`ks_tail`         (B): the quenched galaxies larger than the beam at ``end``, one row each;
- :func:`ks_offsets`      (C): the offset from the reference relation at each critical point;
- :func:`burst_contrast`  (C): the burst before the SFT on the branch pass of V1 (``F``, ``R``).

View V5 (starburst_vs_aging Part 7, the m25 close-up; dusty_qgs Part 5, agn_states Part 13, noxray Part 7 merged) adds
the critical-point sequences in the spherical zones (the table V6 reuses) and the K-S end regions:

- :func:`zone_stages`      one row per (galaxy, critical point, core / outskirt zone): kappa and age of
                           ``ks_stage_kinematics``, f_dust / f_H2 / sSFR from the tracks' apertures;
- :func:`stage_sequences`  per side, zone and stage the median galaxy (bootstrap seed 5, nmin 3: Part 7's ``_bmed7``);
- :func:`almac11_bands`    the ALMA-C11 detection ranges drawn as bands;
- :func:`ks_regions`       where each side's tracks end w.r.t. the relation (below / on / above / censored).
V5's radial profiles and K-S plane are V3's functions (its bootstrap draws one stream per cell, not Part 7's one
shared stream: the medians are identical, the 16-84 % bands differ by up to 0.2 dex).

View V6 (paper_figures Part 5; noxray Part 8, paper_xray Section 4 merged), on the same :func:`zone_stages` table
(``ssfr_floor=1e-13`` there) and for ANY two splits (lines x columns; Part 5 drew the rejected AGN classes x A_V bins):
:func:`sequence_grid` (B), :func:`interval_changes` (C, paired per galaxy, optional Delta t / t_cosmic),
:func:`kappa_age_tracks` (A), bootstrap :data:`V6_DEFAULTS` (Part 5's NMIN_BIN 4, NBOOT 500, seed 0).

View V8 (paper_figures Part 3, the A_V test on the K-S plane; paper_xray Sections 2 and 6 merged), on :func:`ks_table`
for ANY split into columns, optionally binned by a value (lines; Part 3: anchor A_V terciles, the same edges in every
column): :func:`ks_sample` (the quenched galaxies with a track), :func:`value_bins`, :func:`ks_stage_medians` (the
stage medians per panel and line, Part 3's ``paper_ks_av_bins.csv``), :func:`column_tests`, and :func:`ks_regions`
with ``censored="floor"`` (Section 6's end-point regions).

View V9 (paper_figures Part 4, dust and rotation across the annuli; paper_xray Section 3 merged), on
:func:`annulus_table` (``av_join="inner"``) for ANY division (Part 4 drew the rejected AGN coupling classes, Section 3
the rejected X-ray classes): :func:`radial_profiles` with :data:`V9_PROFILES` (figure F; the mass samples are the
caller's filter of the keys, :func:`anchor_values`), :func:`age_tracks` (figure D, the quantity against the age of
the same annulus) and :func:`zone_ladder` (figure E, core / outskirt / 10-32 kpc + the per-galaxy contrast).

The division is the caller's (D4): a table with ``snap`` (the ANCHOR snapshot), ``gal_id`` (the catalogue index
there) and one label column, for any set of anchors; the resolved tables are keyed on exactly that pair. Labels
come with the same semantics as :func:`simbanator.histories.division.split_groups` (bool / int / str; a missing
value = in no side).

Deviations from Part 7:
- the division is a table, not Part 6's chains: the caller computes the label on whichever anchors it wants
  (Part 7's ``P7_ALLANCH`` = label every anchor row of the resolved sample, e.g. the catalogue rule on every
  quenched anchor; ``False`` = pass only one row per galaxy);
- the burst (C) is read on V1's branch pass (``lssfr``, star-ID chains, D1 events), not Part 6's ``_CH6``;
- the mass-weighted ``f_x_post`` column of Part 7's A7 (carried, never used) is not computed here.
The resolved products themselves are those of the m25 notebooks (powderday_flux_quenched_m25 Parts 7e / 8,
ks_tracks_quenched_m25 Part 4): their stages are THEIR epochs (``ks_track_epochs``, flagged D1), not the G3
critical points; a rebuild on ``critical_points`` changes the stage times, not this code.
"""
import numpy as np

__all__ = ["V3_DEFAULTS", "ANNULI", "KS_STAGES", "PROFILE_QUANTITIES", "label_map", "group_order", "boot_band",
           "annulus_table", "sf_control_keys", "radial_profiles", "beam_match", "ks_table", "ks_walk", "ks_tail",
           "ks_offsets", "burst_contrast", "ZONES", "SEQ_STAGES", "SEQ_QUANTITIES", "SEQ_DEFAULTS",
           "zone_stages", "stage_sequences", "almac11_bands", "ks_regions", "V6_DEFAULTS", "V6_COMPONENTS",
           "sequence_grid", "interval_changes", "kappa_age_tracks", "V8_STAGES", "V8_DEFAULTS", "ks_sample",
           "value_bins", "ks_panel_keys", "ks_stage_medians", "column_tests", "V9_PROFILES", "V9_PROFILE_DEFAULTS",
           "V9_AGE_QUANTITIES", "V9_AGE_DEFAULTS", "V9_ZONES", "V9_LADDER_QUANTITIES", "V9_LADDER_DEFAULTS",
           "anchor_values", "age_tracks", "zone_ladder"]

V3_DEFAULTS = dict(nmin=5, nboot=300, seed=23)
"""Part 7's P7_NMIN, Part 6's P6_NBOOT and the bootstrap seed of Part 7's ``_gband7``."""

ANNULI = (("ap1kpc", "0-1"), ("ann3kpc", "1-3.2"), ("ann10kpc", "3.2-10"), ("ann32kpc", "10-32"))
"""Part 7's P7_ANNULI: the aperture label of the annulus tables -> its range in kpc."""

KS_STAGES = ("jet_on", "sft", "qt", "end")
"""Part 7's P7_KS_STG: the stages of the K-S track ('end' = the last snapshot still holding H2)."""

PROFILE_QUANTITIES = ("A_V", "fdust_ap", "fH2_ap", "ssfr_ap", "dh2_ann", "age_ap", "kappa_H2", "kappa_star")
"""The radial-anatomy panels, in Part 7's order (a column missing from the table is skipped)."""

SF_GROUP = "sf"
"""The group value of the star-forming controls in the profile tables."""

_K4 = ["snap", "gal_id", "incl", "aperture"]


def label_map(labels, label):
    """``{(snap, gal_id): value}`` of a label table (``snap``, ``gal_id`` and the column ``label``); missing values
    (NaN / None) are left out. Two rows of one key with different values raise."""
    out = {}
    for s, g, v in zip(labels["snap"].to_numpy(), labels["gal_id"].to_numpy(), labels[label].to_numpy(dtype=object)):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            continue
        k = (int(s), int(g))
        if k in out and out[k] != v:
            raise ValueError(f"label {label!r}: anchor {k} has two values ({out[k]!r}, {v!r})")
        out[k] = v
    return out


def group_order(keys, order=None, names=None):
    """The sides of a label map -> ``[(value, name)]`` in drawing order (True before False for a bool label, else
    sorted; ``names`` as in :func:`histories.division.split_groups`)."""
    vals = list(dict.fromkeys(keys.values()))
    if order is None:
        order = [True, False] if set(vals) <= {True, False} else sorted(vals, key=str)
    nm = {True: "selected", False: "the rest"}
    nm.update(names or {})
    return [(v, nm.get(v, str(v))) for v in order]


def boot_band(vals, nmin=5, nboot=300, seed=23):
    """Per-galaxy values -> ``(median, 16 %, 84 % of the bootstrapped median, N)``; NaN below ``nmin`` (Part 7's
    ``_gband7``: the same seed for every call)."""
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if len(v) < nmin:
        return np.nan, np.nan, np.nan, len(v)
    rng = np.random.default_rng(seed)
    bs = np.median(v[rng.integers(0, len(v), (nboot, len(v)))], axis=1)
    return float(np.median(v)), float(np.percentile(bs, 16)), float(np.percentile(bs, 84)), len(v)


# ── (A) the radial anatomy ─────────────────────────────────────────────────────────────────────────

def _frame(path, cols):
    from ..io.tables import read_table, to_frame
    t = read_table(str(path))
    cols = t.colnames if cols is None else [c for c in cols if c in t.colnames]
    return to_frame(t, cols, string_cols=("incl", "aperture"))


def _optional(name, **tags):
    """The path of a product when its file exists, else None."""
    from ..io import products
    p = products.path(name, **tags)
    return p if p.exists() else None


def annulus_table(box="cis25", sfr_col="sfr100", nstar_min=20, ssfr_min=1e-13, annuli=ANNULI, paths=None,
                  ngas_min=10, av_join="left", verbose=True):
    """The radial anatomy, one row per (anchor snap, gal_id, sightline, annulus).

    Joins ``annulus_ism_truth`` (M_dust, M_H2, M_gas) and ``aperture_truth`` (M*, N*, age, ``sfr_col``), then
    ``annulus_av_allincl`` (A_V) and ``annulus_kinematics`` (kappa per zone) when their files exist. Derived:
    ``fdust_ap`` / ``fH2_ap`` (over the annulus M*, which needs >= ``nstar_min`` star particles, Part 7e's
    floor), ``dh2_ann`` = M_dust / M_H2, ``age_ap`` [Gyr], ``ssfr_ap`` = the annulus SFR over its M*, clipped
    at ``ssfr_min`` (a dead annulus sits on the floor). ``paths``: ``{product name: file}`` overrides.
    V9 adds ``fgas_ap`` (M_gas over the annulus M*), ``sig_dust`` (Sigma_dust, NaN below ``ngas_min`` gas
    particles, m25 8c's floor), ``kappa_gas`` and ``gkey`` (``"<snap>_<gal_id>"``, the galaxy key of the m25
    notebooks; its string order is the order their bootstraps drew in). ``av_join="inner"`` keeps only the rows
    with an RT A_V row (paper_figures Part 4: one sample for every panel); ``"left"`` keeps them all (V3).
    """
    paths = dict(paths or {})
    pth = lambda n, opt=False: paths.get(n) or (_optional(n, sim=box) if opt else None)
    from ..io import products
    ann = paths.get("annulus_ism_truth") or products.require("annulus_ism_truth", sim=box)
    apt = paths.get("aperture_truth") or products.require("aperture_truth", sim=box)
    av, kin = pth("annulus_av_allincl", True), pth("annulus_kinematics", True)
    from ..io.tables import read_table
    apcols = read_table(str(apt)).colnames
    sfr = sfr_col if sfr_col in apcols else None
    if sfr is None and verbose:
        print(f"  V3 (A): {sfr_col!r} is not in {apt} — the sSFR panel is skipped")
    RF = _frame(ann, _K4 + ["M_dust", "M_H2", "M_gas", "ngas", "Sigma_dust"]).merge(
        _frame(apt, _K4 + ["nstar_ap", "mstar", "age_m_star_myr"] + ([sfr] if sfr else [])), on=_K4, how="inner")
    if av is not None:
        RF = RF.merge(_frame(av, _K4 + ["A_V"]), on=_K4, how=av_join)
    RF = RF[RF["aperture"].isin([a for a, _ in annuli])].reset_index(drop=True)
    if kin is not None:
        RF = RF.merge(_frame(kin, ["snap", "gal_id", "aperture", "kappa_gas", "kappa_H2", "kappa_star"]),
                      on=["snap", "gal_id", "aperture"], how="left")
    if verbose:
        for f, n in ((av, "A_V (annulus_av_allincl)"), (kin, "kappa (annulus_kinematics)")):
            if f is None:
                print(f"  V3 (A): {n} missing — panel skipped")
    f64 = lambda c: RF[c].to_numpy(float)
    ms = np.where(f64("nstar_ap") >= nstar_min, f64("mstar"), np.nan)
    with np.errstate(all="ignore"):
        for c, num in (("fdust_ap", "M_dust"), ("fH2_ap", "M_H2"), ("fgas_ap", "M_gas")):
            v = f64(num)
            RF[c] = np.where(np.isfinite(v) & (v > 0) & (ms > 0), v / ms, np.nan)
        mh, md = f64("M_H2"), f64("M_dust")
        RF["dh2_ann"] = np.where((mh > 0) & (md > 0), md / np.where(mh > 0, mh, np.nan), np.nan)
        RF["age_ap"] = np.where(np.isfinite(ms), f64("age_m_star_myr") / 1e3, np.nan)
        if sfr:
            sv = f64(sfr)
            RF["ssfr_ap"] = np.where(np.isfinite(sv) & (ms > 0), np.clip(sv / np.where(ms > 0, ms, np.nan), ssfr_min, None),
                                     np.nan)
        if "A_V" in RF.columns:
            a = f64("A_V")
            RF["A_V"] = np.where(np.isfinite(a) & (a > 0), a, np.nan)
        if "Sigma_dust" in RF.columns:
            sg = f64("Sigma_dust")
            ok = (f64("ngas") >= ngas_min) if "ngas" in RF.columns else np.ones(len(RF), bool)
            RF["sig_dust"] = np.where(ok & np.isfinite(sg) & (sg > 0), sg, np.nan)
    RF["gkey"] = [f"{int(s)}_{int(g)}" for s, g in zip(RF["snap"], RF["gal_id"])]
    RF.attrs.update(sfr_col=sfr, ssfr_min=ssfr_min, annuli=tuple(annuli), box=box, ngas_min=ngas_min)
    return RF


def sf_control_keys(box="cis25", path=None, variant=""):
    """The ``(snap, gal_id)`` of the star-forming controls of the m25 sample (``powderday_selection``, pop SF);
    an empty set when the file is missing."""
    from ..io import products
    p = path or _optional("powderday_selection", sim=box, variant=variant)
    if p is None:
        return set()
    S = _frame(p, ["snap", "gal_id", "pop"])
    return {(int(s), int(g)) for s, g, q in zip(S["snap"], S["gal_id"], S["pop"]) if q == "SF"}


def radial_profiles(RF, keys, sf_keys=(), quantities=PROFILE_QUANTITIES, annuli=None, order=None, names=None,
                    sf_name="star-forming controls", boot_order="numeric", **kw):
    """(A): per side of the division (+ the SF controls) and annulus, the median galaxy -> a long DataFrame
    ``quantity, group, name, x (aperture), x_label, n_gal, med, lo, hi``.

    ``keys``: :func:`label_map` of the division; ``sf_keys``: the controls (group :data:`SF_GROUP`, drawn first).
    Each galaxy contributes the median over its sightlines; the band is the bootstrap 16-84 % of the group
    median (:func:`boot_band`). ``kw``: :data:`V3_DEFAULTS`. ``n_dropped`` = galaxies of the group with a row
    in the annulus but no finite value (a zero mass is dropped, never floored). ``boot_order``: the order of the
    galaxies in the bootstrap draw, ``"numeric"`` ((snap, gal_id), Part 7) or ``"gkey"`` (the string key, paper_figures
    Part 4d); it moves the 16-84 % band by the bootstrap noise only, never the median.
    """
    import pandas as pd
    o = dict(V3_DEFAULTS, **{k: v for k, v in kw.items() if k in V3_DEFAULTS})
    annuli = annuli or RF.attrs.get("annuli", ANNULI)
    sf_keys = set(sf_keys)
    grp = np.array([keys.get((int(s), int(g)), SF_GROUP if (int(s), int(g)) in sf_keys else None)
                    for s, g in zip(RF["snap"], RF["gal_id"])], dtype=object)
    sides = ([(SF_GROUP, sf_name)] if sf_keys else []) + group_order(keys, order, names)
    rows = []
    for q in quantities:
        if q not in RF.columns:
            continue
        val = RF[q].to_numpy(float)
        for v, nm in sides:
            ing = np.array([g is not None and g == v for g in grp], bool)
            for a, alab in annuli:
                mr = ing & (RF["aperture"].to_numpy() == a)
                m = mr & np.isfinite(val)
                by = ([RF["gkey"].to_numpy()[m]] if boot_order == "gkey"
                      else [RF["snap"].to_numpy()[m], RF["gal_id"].to_numpy()[m]])
                per = pd.Series(val[m]).groupby(by).median()
                c, lo, hi, n = boot_band(per.to_numpy(), o["nmin"], o["nboot"], o["seed"])
                n_row = len(set(zip(RF["snap"].to_numpy()[mr], RF["gal_id"].to_numpy()[mr])))
                rows.append(dict(quantity=q, group=v, name=nm, x=a, x_label=alab, n_gal=n, n_dropped=n_row - n,
                                 med=c, lo=lo, hi=hi))
    return pd.DataFrame(rows)


# ── (B) the K-S plane ──────────────────────────────────────────────────────────────────────────────

def beam_match(m_h2_tot, sfr_tot, r50, beam_kpc=3.8, uv_min_kpc=1.6, he=1.36):
    """Where ALMA-C11 would put a galaxy -> ``(log Sigma_H2 [Msun/pc^2], log Sigma_SFR [Msun/yr/kpc^2],
    unresolved)``, both ``0.5 M / pi R^2``.

    Two-tier rule (Part 7, 2026-09-04): a uv-plane fit measures below the beam, so a galaxy with R50(H2) >=
    ``uv_min_kpc`` keeps its own size; below it the fit fails and the source gets the ``beam_kpc`` limit (its
    Sigma become lower limits). ``uv_min_kpc=None``: the one-tier rule R = max(R50, beam). ``beam_kpc=None``: no
    beam at all (R = R50, nothing unresolved).
    """
    r50 = np.asarray(r50, float)
    if beam_kpc and uv_min_kpc:
        R = np.where(r50 >= uv_min_kpc, r50, beam_kpc)
        unres = np.isfinite(r50) & (r50 < uv_min_kpc)
    elif beam_kpc:
        R = np.maximum(r50, beam_kpc)
        unres = np.isfinite(r50) & (r50 < beam_kpc)
    else:
        R, unres = r50, np.zeros(len(r50), bool)
    mh, sf = np.asarray(m_h2_tot, float), np.asarray(sfr_tot, float)
    with np.errstate(all="ignore"):
        x = np.where((mh > 0) & (R > 0), np.log10(he * 0.5 * mh / (np.pi * R ** 2) / 1e6), np.nan)
        y = np.where((sf > 0) & (R > 0), np.log10(0.5 * sf / (np.pi * R ** 2)), np.nan)
    return x, y, unres


_SFR_TOT = {"logSigmaSFR": "sfr100_tot", "logSigmaSFR_sfr25": "sfr25_tot", "logSigmaSFR_inst": "sfr_inst_tot"}


def ks_table(box="cis25", aperture="R50_H2", sfr="logSigmaSFR", cls="_pt", beam_kpc=3.8, uv_min_kpc=1.6, he=1.36,
             path=None):
    """The rows of ``ks_tracks`` (run tag ``cls``) in one aperture -> DataFrame with ``x`` / ``y`` (intrinsic
    log Sigma_H2 / ``sfr``), ``x_obs`` / ``y_obs`` / ``unres`` (:func:`beam_match`; the observed convention is
    defined on the half-mass aperture, so for any other aperture they equal the intrinsic ones), ``lsig_dust``
    (log M_dust / area [Msun/pc^2]: the core dust of V2's Figs 2-3 when ``aperture="ap3kpc"``), ``ul`` (the
    SFR is an upper limit), ``key = (anchor_snap, gal_id)``.
    """
    from ..io import products
    p = path or products.require("ks_tracks", sim=box, cls=cls)
    T = _frame(p, None)
    for c in ("ap_label", "pop", "stage", "gkey"):
        T[c] = T[c].astype(str)
    T = T[T["ap_label"] == aperture].reset_index(drop=True)
    T["x"], T["y"] = T["logSigmaH2"].astype(float), T[sfr].astype(float)
    ulc = {"logSigmaSFR": "is_ul", "logSigmaSFR_sfr25": "is_ul_sfr25", "logSigmaSFR_inst": "is_ul_inst"}.get(sfr, "is_ul")
    T["ul"] = T[ulc].astype(bool)
    if aperture == "R50_H2" and beam_kpc:
        T["x_obs"], T["y_obs"], T["unres"] = beam_match(T["m_H2_tot"], T[_SFR_TOT.get(sfr, "sfr100_tot")], T["r50_H2"],
                                                        beam_kpc, uv_min_kpc, he)
    else:
        T["x_obs"], T["y_obs"], T["unres"] = T["x"], T["y"], False
    with np.errstate(all="ignore"):
        md, ar = T["m_dust"].to_numpy(float), T["area_kpc2"].to_numpy(float)
        T["lsig_dust"] = np.where((md > 0) & (ar > 0), np.log10(md / np.where(ar > 0, ar, np.nan) / 1e6), np.nan)
    T["key"] = list(zip(T["anchor_snap"].astype(int), T["gal_id"].astype(int)))
    T.attrs.update(aperture=aperture, sfr=sfr, beam_kpc=beam_kpc, uv_min_kpc=uv_min_kpc, box=box)
    return T


def _groups(T, keys):
    return np.array([keys.get(k) for k in T["key"]], dtype=object)


def ks_walk(T, keys, stages=KS_STAGES, main="intrinsic", x="x", y="y", order=None, names=None, **kw):
    """(B): per side and stage, the median galaxy -> DataFrame ``group, name, stage, n_gal, x, y`` (the solid
    track, ``main`` = "intrinsic" | "observed") and ``x_alt, y_alt`` (the other representation, NaN below nmin),
    ``x_int, y_int, x_obs, y_obs`` (each by name), ``f_unres``, ``r50``. Quenched rows, censored SFRs dropped.
    ``x`` / ``y``: the intrinsic columns (e.g. ``"lsig_dust"`` for the core dust plane; the observed pair is
    then the same columns)."""
    import pandas as pd
    o = dict(V3_DEFAULTS, **{k: v for k, v in kw.items() if k in V3_DEFAULTS})
    obs = main == "observed" and T.attrs.get("beam_kpc")
    xo, yo = ("x_obs", "y_obs") if (x, y) == ("x", "y") else (x, y)
    XI, YI, XO, YO = (T[c].to_numpy(float) for c in (x, y, xo, yo))
    XM, YM, XA, YA = (XO, YO, XI, YI) if obs else (XI, YI, XO, YO)
    g, pop, stg = _groups(T, keys), T["pop"].to_numpy(), T["stage"].to_numpy()
    ul, unres, r50 = T["ul"].to_numpy(bool), T["unres"].to_numpy(bool), T["r50_H2"].to_numpy(float)
    rows = []
    for v, nm in group_order(keys, order, names):
        base = (pop == "Q") & np.array([gg is not None and gg == v for gg in g], bool) & ~ul
        for st in stages:
            m = base & (stg == st) & np.isfinite(XM) & np.isfinite(YM)
            if m.sum() < o["nmin"]:
                rows.append(dict(group=v, name=nm, stage=st, n_gal=int(m.sum())))
                continue
            ma = base & (stg == st) & np.isfinite(XA) & np.isfinite(YA)
            xa, ya = (float(np.median(XA[ma])), float(np.median(YA[ma]))) if ma.sum() >= o["nmin"] else (np.nan, np.nan)
            xm, ym = float(np.median(XM[m])), float(np.median(YM[m]))
            r = dict(group=v, name=nm, stage=st, n_gal=int(m.sum()), x=xm, y=ym, x_alt=xa, y_alt=ya,
                     f_unres=float(np.mean(unres[m])), r50=float(np.median(r50[m])))
            r.update(x_int=xa if obs else xm, y_int=ya if obs else ym, x_obs=xm if obs else xa, y_obs=ym if obs else ya)
            rows.append(r)
    W = pd.DataFrame(rows)
    W.attrs.update(main="observed" if obs else "intrinsic")
    return W


def ks_tail(T, keys, beam_kpc=3.8, stage="end", extra=None):
    """(B): every quenched row at ``stage`` larger than the beam (R50(H2) > ``beam_kpc``) with a finite observed
    Sigma_H2 -> DataFrame ``gkey, group, r50, x_obs, y_obs`` (y NaN = no SF), largest first; ``extra``: a
    DataFrame with ``snap``, ``gal_id`` and columns to carry (e.g. kappa_H2, the division's axis)."""
    g = _groups(T, keys)
    r50 = T["r50_H2"].to_numpy(float)
    m = ((T["pop"].to_numpy() == "Q") & (T["stage"].to_numpy() == stage) & np.isfinite(r50) & (r50 > beam_kpc)
         & np.isfinite(T["x_obs"].to_numpy(float)))
    D = T.loc[m, ["anchor_snap", "gal_id", "gkey", "r50_H2", "x_obs", "y_obs"]].rename(columns={"r50_H2": "r50"})
    D["group"] = g[m]
    if extra is not None:
        D = D.merge(extra.rename(columns={"snap": "anchor_snap"}), on=["anchor_snap", "gal_id"], how="left")
    D = D.sort_values("r50", ascending=False).reset_index(drop=True)
    D.attrs.update(n_end=int(((T["pop"].to_numpy() == "Q") & (T["stage"].to_numpy() == stage) & np.isfinite(r50)).sum()))
    return D


def ks_offsets(T, keys, rel="B08", stages=KS_STAGES, order=None, names=None, **kw):
    """(C): the offset of the intrinsic K-S point from relation ``rel`` (dex), per side and stage -> DataFrame
    ``group, name, stage, n_gal, med, lo, hi`` (:func:`boot_band`; quenched rows, censored SFRs dropped). Above =
    a burst, below = a dying disc."""
    import pandas as pd
    from ..obs import relation
    o = dict(V3_DEFAULTS, **{k: v for k, v in kw.items() if k in V3_DEFAULTS})
    R = relation(rel)
    x, y = T["x"].to_numpy(float), T["y"].to_numpy(float)
    off = y - (R["A"] + R["N"] * x)
    g, pop, stg, ul = _groups(T, keys), T["pop"].to_numpy(), T["stage"].to_numpy(), T["ul"].to_numpy(bool)
    rows = []
    for v, nm in group_order(keys, order, names):
        ing = np.array([gg is not None and gg == v for gg in g], bool)
        for st in stages:
            m = ing & (pop == "Q") & (stg == st) & ~ul & np.isfinite(off)
            c, lo, hi, n = boot_band(off[m], o["nmin"], o["nboot"], o["seed"])
            rows.append(dict(group=v, name=nm, stage=st, n_gal=n, med=c, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def burst_contrast(F, R, late=1.0, base=3.0, q="lssfr"):
    """(C): the burst before the SFT, per row of V1's ``F`` -> array: the peak of ``q`` in ``(t_SFT - late,
    t_SFT]`` minus its median in ``(t_SFT - late - base, t_SFT - late]`` (needs >= 2 and >= 3 snapshots)."""
    out = np.full(len(F), np.nan)
    for i, (ts, ri) in enumerate(zip(F["t_sft"].to_numpy(float), F["ridx"].to_numpy(int))):
        if not np.isfinite(ts):
            continue
        t, v = R[ri]["t"], np.asarray(R[ri][q], float)
        lt = (t > ts - late) & (t <= ts)
        bs = (t > ts - late - base) & (t <= ts - late)
        if lt.sum() >= 2 and bs.sum() >= 3:
            with np.errstate(all="ignore"):
                out[i] = float(np.nanmax(v[lt]) - np.nanmedian(v[bs]))
    return out


# ── V5 (A): the critical-point sequences in the spherical zones (starburst_vs_aging Part 7 A; table shared with V6) ──

ZONES = (("ap3kpc", "core, $r < 3.2$ kpc"), ("ann10kpc", "outskirt, 3.2-10 kpc"))
"""The two spherical zones of the K-S products (ks_stage_kinematics) and their labels."""

SEQ_STAGES = ("agn_ign", "jet_on", "sft", "qt", "end")
"""The critical points of the sequences (V5's P7_STAGES_ALL); stages absent from the K-S products are dropped."""

SEQ_QUANTITIES = (("kappa_H2", r"$\kappa_{\rm rot}^{\rm H_2}$", "kappa"), ("kappa_star", r"$\kappa_{\rm rot}^{\star}$", "kappa"),
                  ("ssfr", r"sSFR [yr$^{-1}$]", "log"), ("age_mw_gyr", "stellar age [Gyr]", "lin"),
                  ("fdust", r"$M_{\rm dust}/M_\star$", "log"), ("fH2", r"$M_{\rm H_2}/M_\star$", "log"))
"""(column, axis label, kind) of the sequence panels (V5's P7_QUANT)."""

SEQ_DEFAULTS = dict(nmin=3, nboot=400, seed=5)
"""V5's P7_NMIN, P7_NBOOT and the bootstrap seed of its ``_bmed7``."""


def zone_stages(box="cis25", stages=SEQ_STAGES, zones=ZONES, cls="_pt", sfr_col="sfr100", ssfr_floor=1e-19,
                nstar_min=20, how="inner", paths=None):
    """One row per (quenched galaxy, critical point, spherical zone) of the K-S products -> DataFrame ``gkey, key,
    stage, zone, snap, gx`` + the zone kinematics of ``ks_stage_kinematics`` (``kappa_H2``, ``kappa_star``,
    ``kappa_gas``, ``age_mw_gyr``, ``n_H2``, ``n_star``, ``t_obs_gyr`` ...), ``t_gyr`` (the event time) + the zone ISM from the tracks' projected
    apertures (core = ap3kpc, outskirt = ap10kpc - ap3kpc): ``fdust``, ``fH2`` (NaN when zero, never floored),
    ``ssfr`` (``sfr_col`` over M*, floored at ``ssfr_floor``), each needing >= ``nstar_min`` star particles.

    ``how="inner"``: only epochs with zone kinematics (Part 7's join). ``paths``: ``{"ks_tracks": .., "ks_stage_kinematics": ..}``.
    """
    import pandas as pd
    from ..io import products
    paths = dict(paths or {})
    T = _frame(paths.get("ks_tracks") or products.require("ks_tracks", sim=box, cls=cls), None)
    for c in ("stage", "pop", "ap_label", "gkey"):
        T[c] = T[c].astype(str)
    have = [s for s in stages if s in set(T.loc[T["pop"] == "Q", "stage"])]
    q = T[(T["pop"] == "Q") & T["stage"].isin(have)]
    EP = q[["gkey", "stage", "snap", "gx", "t_stage_gyr"]].astype({"snap": int, "gx": int}).drop_duplicates(["gkey", "stage"])
    EP = EP.rename(columns={"t_stage_gyr": "t_gyr"})                     # the event's own cosmic time (V6's elapsed times)
    KIN = _frame(paths.get("ks_stage_kinematics") or products.require("ks_stage_kinematics", sim=box), None)
    KIN["zone"] = KIN["zone"].astype(str)
    KIN = KIN.astype({"snap": int, "gx": int})
    zn = [z for z, _ in zones]
    K = EP.merge(KIN[KIN["zone"].isin(zn)], on=["snap", "gx"], how=how)
    m = q[q["ap_label"].isin(["ap3kpc", "ap10kpc"])].drop_duplicates(["gkey", "stage", "ap_label"])
    pv = m.pivot_table(index=["gkey", "stage"], columns="ap_label", values=["m_dust", "m_H2", sfr_col, "m_star", "n_star"],
                       aggfunc="first")
    ism = []
    for (gk, st), r in pv.iterrows():
        for zone, sel in (("ap3kpc", lambda c: r[(c, "ap3kpc")]), ("ann10kpc", lambda c: r[(c, "ap10kpc")] - r[(c, "ap3kpc")])):
            if zone not in zn:
                continue
            ms, ns = sel("m_star"), sel("n_star")
            ok = np.isfinite(ms) and ms > 0 and ns >= nstar_min
            d = dict(gkey=gk, stage=st, zone=zone)
            for c, num in (("fdust", "m_dust"), ("fH2", "m_H2")):
                v = sel(num)
                d[c] = (v / ms) if (ok and np.isfinite(v) and v > 0) else np.nan
            v = sel(sfr_col)
            d["ssfr"] = max(v / ms, ssfr_floor) if (ok and np.isfinite(v) and v >= 0) else np.nan
            ism.append(d)
    K = K.merge(pd.DataFrame(ism, columns=["gkey", "stage", "zone", "fdust", "fH2", "ssfr"]),
                on=["gkey", "stage", "zone"], how="left")
    K["key"] = [tuple(int(v) for v in g.split("_")) for g in K["gkey"]]
    K.attrs.update(stages=tuple(have), zones=tuple(zones), box=box, sfr_col=sfr_col, ssfr_floor=ssfr_floor)
    return K


def stage_sequences(K, keys, quantities=SEQ_QUANTITIES, stages=None, zones=None, order=None, names=None, **kw):
    """(V5 A): per side, zone, quantity and stage the median galaxy with its bootstrap 16-84 % -> DataFrame
    ``zone, quantity, group, name, stage, n_gal, med, lo, hi`` (:func:`boot_band`, :data:`SEQ_DEFAULTS`)."""
    import pandas as pd
    o = dict(SEQ_DEFAULTS, **{k: v for k, v in kw.items() if k in SEQ_DEFAULTS})
    stages = list(stages or K.attrs.get("stages", SEQ_STAGES))
    zones = [z if isinstance(z, str) else z[0] for z in (zones or K.attrs.get("zones", ZONES))]
    g = np.array([keys.get(k) for k in K["key"]], dtype=object)
    rows = []
    for zone in zones:
        for q in [q if isinstance(q, str) else q[0] for q in quantities]:
            for v, nm in group_order(keys, order, names):
                ing = np.array([x is not None and x == v for x in g], bool)
                for st in stages:
                    sel = ing & (K["zone"].to_numpy() == zone) & (K["stage"].to_numpy() == st)
                    c, lo, hi, n = boot_band(K.loc[sel, q].to_numpy(float), o["nmin"], o["nboot"], o["seed"])
                    rows.append(dict(zone=zone, quantity=q, group=v, name=nm, stage=st, n_gal=n, med=c, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def almac11_bands(path=None, he=1.36):
    """The ALMA-C11 ranges drawn as bands on the sequences -> ``{column: (min, max)}``: the dust detections give
    ``age_mw_gyr`` (CIGALE ONSET age, not mass-weighted), ``fdust``, ``ssfr``; the CO detections ``fH2`` (MH2_fid / he)."""
    import pandas as pd
    from ..io.paths import data_file
    p = path or data_file("almac11/almac11_gas_dust.csv")
    try:
        o = pd.read_csv(p)
    except FileNotFoundError:
        return {}
    B = {}
    d = o[o["det_dust"].astype(bool)]
    if len(d):
        B["age_mw_gyr"] = (float((10 ** d["logage"] / 1e9).min()), float((10 ** d["logage"] / 1e9).max()))
        fd = 10 ** (d["logMdust"] - d["logMstar"])
        B["fdust"] = (float(fd.min()), float(fd.max()))
        ss = d["SFR"] / 10 ** d["logMstar"]
        B["ssfr"] = (float(ss.min()), float(ss.max()))
    c = o[o["det_co"].astype(bool)]
    if len(c):
        fh = c["MH2_fid"] / he / 10 ** c["logMstar"]
        B["fH2"] = (float(fh.min()), float(fh.max()))
    return B


def ks_regions(T, keys, rel="B08", stage="end", order=None, names=None, censored="apart"):
    """Where each side's tracks end w.r.t. relation ``rel`` +- its scatter -> DataFrame ``group, name, n, below,
    within, above, censored`` (``n`` = galaxies with a track; censored = an upper-limit SFR or no Sigma).
    ``censored="floor"``: the K-S notebook's rule (:func:`particles.ks.ks_region`, V8): an upper-limit SFR whose
    one-particle floor is already below the band counts as below; ``"apart"`` (V5): every upper limit is censored."""
    import pandas as pd
    from ..obs import relation, relation_y
    band = float(relation(rel)["sig"])
    g = _groups(T, keys)
    pop, stg, ul = T["pop"].to_numpy(), T["stage"].to_numpy(), T["ul"].to_numpy(bool)
    x, y = T["x"].to_numpy(float), T["y"].to_numpy(float)
    rows = []
    for v, nm in group_order(keys, order, names):
        ing = (pop == "Q") & np.array([gg is not None and gg == v for gg in g], bool)
        me = ing & (stg == stage)
        with np.errstate(invalid="ignore"):
            off = y[me] - relation_y(rel, x[me])
        fin = np.isfinite(off) & ~ul[me]
        if censored == "floor":
            fin |= np.isfinite(off) & ul[me] & (off < -band)
        rows.append(dict(group=v, name=nm, n=int(T.loc[ing, "gkey"].nunique()), below=int((fin & (off < -band)).sum()),
                         within=int((fin & (np.abs(off) <= band)).sum()), above=int((fin & (off > band)).sum()),
                         censored=int((~fin).sum())))
    return pd.DataFrame(rows)


# ── V6: the critical-point sequences of a division, as a grid (paper_figures_quenched_m25 Part 5) ──

V6_DEFAULTS = dict(nmin=4, nboot=500, seed=0)
"""paper_figures Part 5's NMIN_BIN, P5_NBOOT and the seed of its ``_bmed`` (stats.bootstrap_median)."""

V6_COMPONENTS = (("H2", "kappa_H2", r"$\kappa_{\rm rot}^{\rm H_2}$"), ("star", "kappa_star", r"$\kappa_{\rm rot}^{\star}$"))
"""Part 5's P5_COMPONENTS: (name, kappa column, label)."""


def _members(K, lines, columns, lv, cv):
    """Rows of K whose galaxy is on line ``lv`` and in column ``cv`` (columns None = every galaxy of ``lines``)."""
    ok = [(k in lines and lines[k] == lv and (columns is None or columns.get(k) == cv)) for k in K["key"]]
    return np.asarray(ok, bool)


def _column_order(columns, order=None):
    if columns is None:
        return [None]
    vals = list(dict.fromkeys(columns.values()))
    return list(order) if order is not None else sorted(vals, key=str)


def sequence_grid(K, lines, columns=None, quantities=SEQ_QUANTITIES, stages=None, zones=None, line_order=None,
                  column_order=None, **kw):
    """V6 (B): per zone, quantity, column, line and stage the median galaxy with its bootstrap 16-84 % -> DataFrame
    ``zone, quantity, column, line, stage, n_line, n, median, lo16, hi84`` (Part 5's SEQ_ROWS). ``lines`` /
    ``columns``: :func:`label_map` of the two splits (``columns`` None = one column of every galaxy)."""
    import pandas as pd
    o = dict(V6_DEFAULTS, **{k: v for k, v in kw.items() if k in V6_DEFAULTS})
    stages = list(stages or K.attrs.get("stages", SEQ_STAGES))
    zones = [z if isinstance(z, str) else z[0] for z in (zones or K.attrs.get("zones", ZONES))]
    lo_ = [v for v, _ in group_order(lines, line_order)]
    rows = []
    for zone in zones:
        Kz = K[K["zone"] == zone]
        for q in [q if isinstance(q, str) else q[0] for q in quantities]:
            for cv in _column_order(columns, column_order):
                for lv in lo_:
                    mem = _members(Kz, lines, columns, lv, cv)
                    n_line = sum(1 for k in lines if lines[k] == lv and (columns is None or columns.get(k) == cv))
                    for st in stages:
                        v = Kz.loc[mem & (Kz["stage"].to_numpy() == st), q].to_numpy(float)
                        m, l, h, n = boot_band(v, o["nmin"], o["nboot"], o["seed"])
                        rows.append(dict(zone=zone, quantity=q, column=cv, line=lv, stage=st, n_line=n_line, n=n,
                                         median=m, lo16=l, hi84=h))
    return pd.DataFrame(rows)


def interval_changes(K, lines, columns=None, quantities=("kappa_H2", "kappa_star", "t_gyr"), stages=None, zones=None,
                     norm=None, t_anchor=None, line_order=None, column_order=None, **kw):
    """V6 (C): the paired per-galaxy change ``q(b) - q(a)`` over each interval between consecutive critical points
    (both epochs measured), its median and bootstrap 16-84 % per zone / column / line -> DataFrame ``zone, quantity,
    interval, column, line, n_line, n_paired, median, lo16, hi84, frac_negative``. ``norm``: divide by the cosmic time
    at the "end" / "start" of the interval or the galaxy's "anchor" (``t_anchor`` = {key: t})."""
    import pandas as pd
    o = dict(V6_DEFAULTS, **{k: v for k, v in kw.items() if k in V6_DEFAULTS})
    stages = list(stages or K.attrs.get("stages", SEQ_STAGES))
    zones = [z if isinstance(z, str) else z[0] for z in (zones or K.attrs.get("zones", ZONES))]
    ivs = list(zip(stages[:-1], stages[1:]))
    lo_ = [v for v, _ in group_order(lines, line_order)]
    rows = []
    for zone in zones:
        Kz = K[K["zone"] == zone]
        for q in quantities:
            for cv in _column_order(columns, column_order):
                for lv in lo_:
                    R = Kz[_members(Kz, lines, columns, lv, cv)]
                    n_line = sum(1 for k in lines if lines[k] == lv and (columns is None or columns.get(k) == cv))
                    for a, b in ivs:
                        ra = R[R["stage"] == a].set_index("gkey")
                        rb = R[R["stage"] == b].set_index("gkey")
                        j = ra.index.intersection(rb.index)
                        d = rb.loc[j, q].to_numpy(float) - ra.loc[j, q].to_numpy(float) if len(j) else np.zeros(0)
                        if norm == "end" and len(j):
                            d = d / rb.loc[j, "t_gyr"].to_numpy(float)
                        elif norm == "start" and len(j):
                            d = d / ra.loc[j, "t_gyr"].to_numpy(float)
                        elif norm == "anchor" and len(j):
                            d = d / np.array([(t_anchor or {}).get(k, np.nan) for k in rb.loc[j, "key"]], float)
                        m, l, h, n = boot_band(d, o["nmin"], o["nboot"], o["seed"])
                        rows.append(dict(zone=zone, quantity=q if norm is None else f"{q}_norm_{norm}", interval=f"{a}->{b}",
                                         column=cv, line=lv, n_line=n_line, n_paired=n, median=m, lo16=l, hi84=h,
                                         frac_negative=float(np.mean(d < 0)) if len(d) else np.nan))
    return pd.DataFrame(rows)


def kappa_age_tracks(K, lines, columns=None, kcol="kappa_H2", stages=None, zones=None, line_order=None,
                     column_order=None, **kw):
    """V6 (A): per zone, column and line the median track in the (zone stellar age, kappa) plane through the critical
    points -> DataFrame ``zone, column, line, n_gal, stage, n_with_epoch, n_measured, age_gyr, t_gyr, kappa,
    kappa_boot16, kappa_boot84, kappa16, kappa84`` (Part 5's P5_ROWS_CSV; NaN below nmin)."""
    import pandas as pd
    o = dict(V6_DEFAULTS, **{k: v for k, v in kw.items() if k in V6_DEFAULTS})
    stages = list(stages or K.attrs.get("stages", SEQ_STAGES))
    zones = [z if isinstance(z, str) else z[0] for z in (zones or K.attrs.get("zones", ZONES))]
    lo_ = [v for v, _ in group_order(lines, line_order)]
    rows = []
    for zone in zones:
        Kz = K[K["zone"] == zone]
        for cv in _column_order(columns, column_order):
            for lv in lo_:
                R = Kz[_members(Kz, lines, columns, lv, cv)]
                n_gal = sum(1 for k in lines if lines[k] == lv and (columns is None or columns.get(k) == cv))
                for st in stages:
                    a = R[R["stage"] == st]
                    r = a[np.isfinite(a[kcol].to_numpy(float)) & np.isfinite(a["age_mw_gyr"].to_numpy(float))]
                    d = dict(zone=zone, column=cv, line=lv, component=kcol, n_gal=n_gal, stage=st, n_with_epoch=len(a),
                             n_measured=len(r), age_gyr=np.nan, t_gyr=np.nan, kappa=np.nan, kappa_boot16=np.nan,
                             kappa_boot84=np.nan, kappa16=np.nan, kappa84=np.nan)
                    if len(r) >= o["nmin"]:
                        km = boot_band(r[kcol].to_numpy(float), o["nmin"], o["nboot"], o["seed"])
                        kv = r[kcol].to_numpy(float)
                        d.update(age_gyr=float(np.median(r["age_mw_gyr"])), kappa=km[0], kappa_boot16=km[1],
                                 kappa_boot84=km[2], kappa16=float(np.percentile(kv, 16)), kappa84=float(np.percentile(kv, 84)),
                                 t_gyr=float(np.median(r["t_gyr"])))
                    rows.append(d)
    return pd.DataFrame(rows)


# ── V8: the A_V test on the K-S plane (paper_figures_quenched_m25 Part 3; paper_xray Sections 2 and 6) ──

V8_STAGES = ("sft", "qt", "end")
"""Part 3's STAGES_DRAW: the quench start, the quench end, the track end."""

V8_DEFAULTS = dict(nmin=4)
"""Part 3's NMIN_BIN: uncensored galaxies needed for a stage median (else the all-rows median, an upper limit)."""


def ks_sample(K, mass=None, need_clock=True):
    """One row per quenched galaxy of :func:`ks_table` -> DataFrame ``snap`` (the ANCHOR snapshot), ``gal_id``,
    ``gkey``, ``anchor_z``, ``log_mstar`` (the selection's catalogue mass at the anchor), ``has_clock`` (the K-S
    notebook found its quench event: the galaxy has an ``sft`` row = ks_galaxies' ``has_clock``), ``agn_class``
    (the K-S run's own label; never used here). ``mass`` = (lo, hi), both exclusive; ``need_clock`` keeps only the
    galaxies with a track. The label table of V8: add a column and pass it through :func:`label_map`."""
    q = K[K["pop"] == "Q"]
    clock = set(q.loc[q["stage"] == "sft", "gkey"])
    S = (q.drop_duplicates("gkey")[["anchor_snap", "gal_id", "gkey", "anchor_z", "log_mstar_anchor", "agn_class"]]
         .rename(columns={"anchor_snap": "snap", "log_mstar_anchor": "log_mstar"}).reset_index(drop=True))
    S["snap"], S["gal_id"] = S["snap"].astype(int), S["gal_id"].astype(int)
    S["agn_class"] = S["agn_class"].astype(str)
    S["has_clock"] = S["gkey"].isin(clock)
    if mass is not None:
        lm = S["log_mstar"].to_numpy(float)
        S = S[(lm > mass[0]) & (lm < mass[1])]
    if need_clock:
        S = S[S["has_clock"]]
    return S.reset_index(drop=True)


def value_bins(values, keys, edges=None, nbins=3):
    """Bin the galaxies ``keys`` by ``values`` ({key: value}) -> ``({key: bin 0..}, edges)``. ``edges`` None =
    the quantiles of the keys' finite values (``nbins`` equal-count bins: Part 3's terciles, the same edges for
    every column); a galaxy without a finite value gets no bin. Bin k = (edge[k-1], edge[k]] (Part 3's
    ``searchsorted(side="right")``: a value equal to an edge goes up)."""
    ks = [k for k in keys if np.isfinite(values.get(k, np.nan))]
    v = np.array([values[k] for k in ks], float)
    e = (np.quantile(v, np.arange(1, nbins) / nbins) if edges is None else np.asarray(edges, float))
    return {k: int(b) for k, b in zip(ks, np.searchsorted(e, v, side="right"))}, e


def ks_panel_keys(columns, lines=None, cv=None, lv=None, zr=None, anchor_z=None):
    """The galaxies of one panel: column ``cv`` (None = every column) and line ``lv`` (None = every line), anchor z
    in ``zr`` = (lo, hi] (None = every anchor). With ``lines`` a galaxy needs a line to be in any panel."""
    out = []
    for k, c in columns.items():
        if cv is not None and c != cv:
            continue
        if lines is not None and (k not in lines or (lv is not None and lines[k] != lv)):
            continue
        if zr is not None and not (zr[0] < anchor_z.get(k, np.nan) <= zr[1]):
            continue
        out.append(k)
    return out


def ks_stage_medians(K, columns, lines=None, stages=V8_STAGES, column_order=None, line_order=None, all_column=True,
                     split_min=None, rows=None, **kw):
    """Per row x column x line the stage medians of the quenched tracks of :func:`ks_table` -> DataFrame ``z_row,
    column, line, n_gal, stage, n_uncensored, n_censored, x, y, x_all, y_all`` (``x`` / ``y`` over the uncensored
    rows, >= nmin; ``x_all`` / ``y_all`` over every finite row with the censored SFRs at their one-particle floor =
    an upper limit on the median: :func:`plotting.figures.stage_medians`). ``columns`` / ``lines``:
    :func:`label_map` dicts (``lines`` None = one track per column); ``all_column``: a first column (value None)
    pooling every column; ``split_min``: a column with fewer galaxies is not split into lines (line None =
    Section 2's unsplit class); ``rows``: [(z_lo, z_hi, name)] anchor-redshift rows (None = one row, every anchor).
    ``kw``: :data:`V8_DEFAULTS`."""
    import pandas as pd
    from ..plotting.figures import stage_medians
    o = dict(V8_DEFAULTS, **{k: v for k, v in kw.items() if k in V8_DEFAULTS})
    Q = K[(K["pop"] == "Q") & K["stage"].isin(stages)]
    az = dict(zip(K["key"], K["anchor_z"].astype(float)))
    cv = ([None] if all_column else []) + _column_order(columns, column_order)
    lv = [None] if lines is None else [v for v, _ in group_order(lines, line_order)]
    out = []
    for zlo, zhi, zname in (rows or [(-np.inf, np.inf, "all")]):
        for c in cv:
            split = lines is not None and (c is None or split_min is None
                                           or len(ks_panel_keys(columns, lines, c, None, (zlo, zhi), az)) >= split_min)
            for l_ in (lv if split else [None]):
                ks = set(ks_panel_keys(columns, lines, c, l_, (zlo, zhi), az))
                T = Q[Q["key"].isin(ks)]
                for m in stage_medians(T, stages, xcol="x", ycol="y", nmin=o["nmin"], ul_col="ul"):
                    out.append(dict(z_row=zname, column=c, line=l_, n_gal=len(ks), stage=m["stage"], n_uncensored=m["n"],
                                    n_censored=m["n_ul"], x=m.get("x", np.nan), y=m.get("y", np.nan),
                                    x_all=m.get("x_all", np.nan), y_all=m.get("y_all", np.nan)))
    return pd.DataFrame(out)


def column_tests(values, columns, ref=None, column_order=None, nmin=4):
    """Two-sample tests of ``values`` between the columns -> DataFrame ``a, b, n_a, n_b, med_a, med_b, p_ks,
    p_mw`` (Kolmogorov-Smirnov and Mann-Whitney); ``ref`` None = every pair, else each column against ``ref``.
    Pairs with fewer than ``nmin`` finite values on a side are skipped."""
    import pandas as pd
    from itertools import combinations
    from scipy.stats import ks_2samp, mannwhitneyu
    cv = _column_order(columns, column_order)
    val = {c: np.array([values.get(k, np.nan) for k, x in columns.items() if x == c], float) for c in cv}
    val = {c: v[np.isfinite(v)] for c, v in val.items()}
    pairs = list(combinations(cv, 2)) if ref is None else [(c, ref) for c in cv if c != ref]
    rows = []
    for a, b in pairs:
        va, vb = val[a], val[b]
        if len(va) >= nmin and len(vb) >= nmin:
            rows.append(dict(a=a, b=b, n_a=len(va), n_b=len(vb), med_a=float(np.median(va)), med_b=float(np.median(vb)),
                             p_ks=float(ks_2samp(va, vb).pvalue), p_mw=float(mannwhitneyu(va, vb).pvalue)))
    return pd.DataFrame(rows)


# ── V9: dust and rotation across the annuli (paper_figures_quenched_m25 Part 4; paper_xray Section 3 merged) ──

V9_PROFILES = ("A_V", "fdust_ap", "fgas_ap", "fH2_ap", "age_ap", "kappa_gas", "kappa_H2", "kappa_star")
"""Figure F's panels (Part 4d's F_QUANT), in its order: the 2 x 4 grid."""

V9_PROFILE_DEFAULTS = dict(nmin=4, nboot=500, seed=0)
"""Part 4d's F_NMIN, F_NBOOT and the seed of its ``grouped_bootstrap_median``."""

V9_AGE_QUANTITIES = (("A_V", True), ("fdust_ap", True), ("sig_dust", True))
"""Figure D's rows: (column, median in dex). Part 4b's Y4."""

V9_AGE_DEFAULTS = dict(nbins=5, nmin=10, nboot=500, seed=0)
"""Part 4b's N_AGE_BINS, NMIN_TRACK, NBOOT_TRACK."""

V9_ZONES = (("ap3kpc", "core 0-3.2"), ("ann10kpc", "outskirt 3.2-10"), ("ann32kpc", "10-32"))
"""Figure E's zones down the y axis, inside -> out (Part 4c's E_ZONES; the contrast = first minus second)."""

V9_LADDER_QUANTITIES = (("A_V", True), ("fdust_ap", True), ("sig_dust", True), ("age_ap", False), ("kappa_gas", False))
"""Figure E's panels (Part 4c's Q4 with KIN_VAR = kappa_gas): (column, median in dex)."""

V9_LADDER_DEFAULTS = dict(nboot=1000, seed=0, nmin=1)
"""Part 4c's ``gboot`` (``grouped_bootstrap_median`` defaults)."""


def anchor_values(box="cis25", column="log_mstar", path=None, variant=""):
    """``{(anchor snap, gal_id): value}`` of one column of the m25 sample table (``powderday_selection``): the
    anchor stellar mass by default, which Part 4 used to split its mass samples."""
    from ..io import products
    p = path or products.require("powderday_selection", sim=box, variant=variant)
    S = _frame(p, ["snap", "gal_id", column])
    return {(int(s), int(g)): float(v) for s, g, v in zip(S["snap"], S["gal_id"], S[column])}


def _groups_of(RF, keys, sf_keys=(), order=None, names=None, sf_name="star-forming controls"):
    """(group per row, [(value, name)] with the SF controls first)."""
    sf_keys = set(sf_keys)
    grp = np.array([keys.get((int(s), int(g)), SF_GROUP if (int(s), int(g)) in sf_keys else None)
                    for s, g in zip(RF["snap"], RF["gal_id"])], dtype=object)
    sides = ([(SF_GROUP, sf_name)] if sf_keys else []) + group_order(keys, order, names)
    return grp, sides


def _logv(v, log):
    v = np.asarray(v, float)
    if not log:
        return v
    with np.errstate(all="ignore"):
        return np.where(np.isfinite(v) & (v > 0), np.log10(v), np.nan)


def age_tracks(RF, keys, sf_keys=(), quantities=V9_AGE_QUANTITIES, x="age_ap", annuli=None, order=None, names=None,
               sf_name="star-forming controls", **kw):
    """Figure D: per group (+ the SF controls), annulus and quantity, the running median of the quantity against
    the stellar age of the SAME annulus -> DataFrame ``quantity, group, name, annulus, x_label, x, med, lo, hi,
    n_gal, n_rows``.

    Rows are (galaxy, sightline, annulus): equal-count bins in ``x`` over the rows, the band a bootstrap over
    galaxies (all rows of a galaxy together; :func:`stats.running_median` with ``keys`` = ``gkey``). A log
    quantity is binned in dex and returned linear. No track below ``2 * nmin`` galaxies. ``kw``:
    :data:`V9_AGE_DEFAULTS`.
    """
    import pandas as pd
    from .. import stats
    o = dict(V9_AGE_DEFAULTS, **{k: v for k, v in kw.items() if k in V9_AGE_DEFAULTS})
    annuli = annuli or RF.attrs.get("annuli", ANNULI)
    grp, sides = _groups_of(RF, keys, sf_keys, order, names, sf_name)
    xv, ap, gk = RF[x].to_numpy(float), RF["aperture"].to_numpy(), RF["gkey"].to_numpy()
    rows = []
    for q, log in quantities:
        if q not in RF.columns:
            continue
        yv = _logv(RF[q], log)
        back = (lambda v: 10 ** np.asarray(v, float)) if log else (lambda v: np.asarray(v, float))
        for v, nm in sides:
            ing = np.array([g is not None and g == v for g in grp], bool) & np.isfinite(xv)
            for a, alab in annuli:
                m = ing & (ap == a) & np.isfinite(yv)
                tr = stats.running_median(xv[m], yv[m], nbins=o["nbins"], nmin=o["nmin"], nboot=o["nboot"],
                                          seed=o["seed"], keys=gk[m])
                for _, r in tr.iterrows():
                    rows.append(dict(quantity=q, group=v, name=nm, annulus=a, x_label=alab, x=r.x, med=float(back(r.y)),
                                     lo=float(back(r.lo)), hi=float(back(r.hi)), n_gal=int(r.n_gal), n_rows=int(r.n)))
    cols = ["quantity", "group", "name", "annulus", "x_label", "x", "med", "lo", "hi", "n_gal", "n_rows"]
    return pd.DataFrame(rows, columns=cols)


def zone_ladder(RF, keys, sf_keys=(), quantities=V9_LADDER_QUANTITIES, zones=V9_ZONES, contrast=(0, 1), order=None,
                names=None, sf_name="star-forming controls", **kw):
    """Figure E: per group, quantity and zone the median galaxy (each galaxy = the median of its sightlines) with
    its bootstrap 16-84 %, and the per-galaxy contrast zone ``contrast[0]`` minus zone ``contrast[1]`` (dex for a
    log quantity) -> DataFrame ``quantity, group, name, zone, x_label, med, lo, hi, n_gal, contrast_med,
    contrast_lo, contrast_hi, n_contrast, contrast_unit`` (the contrast repeated on every zone row).

    ``RF`` must hold the zones' apertures (:func:`annulus_table` with ``annuli=zones``). Part 4c drew the quenched
    classes only: pass ``sf_keys=()`` for that. ``kw``: :data:`V9_LADDER_DEFAULTS`.
    """
    import pandas as pd
    from .. import stats
    o = dict(V9_LADDER_DEFAULTS, **{k: v for k, v in kw.items() if k in V9_LADDER_DEFAULTS})
    gb = lambda vals, k: stats.grouped_bootstrap_median(vals, k, n=o["nboot"], seed=o["seed"], nmin=o["nmin"])
    grp, sides = _groups_of(RF, keys, sf_keys, order, names, sf_name)
    ap, gk = RF["aperture"].to_numpy(), RF["gkey"].to_numpy()
    za, zb = zones[contrast[0]][0], zones[contrast[1]][0]
    rows = []
    for q, log in quantities:
        if q not in RF.columns:
            continue
        vv = _logv(RF[q], log)
        back = (lambda v: 10 ** np.asarray(v, float)) if log else (lambda v: np.asarray(v, float))
        for v, nm in sides:
            ing = np.array([g is not None and g == v for g in grp], bool)
            pts = {z: gb(vv[ing & (ap == z)], gk[ing & (ap == z)]) for z, _ in zones}
            per = {}
            for z in (za, zb):
                m = ing & (ap == z) & np.isfinite(vv)
                s = pd.Series(vv[m]).groupby(gk[m]).median()
                per[z] = dict(zip(s.index, s.to_numpy()))
            both = sorted(set(per[za]) & set(per[zb]))
            d = np.array([per[za][g] - per[zb][g] for g in both])
            dm = gb(d, np.arange(len(d))) if len(d) else (np.nan, np.nan, np.nan, 0)
            for z, zlab in zones:
                med, lo, hi, n = pts[z]
                rows.append(dict(quantity=q, group=v, name=nm, zone=z, x_label=zlab, med=float(back(med)),
                                 lo=float(back(lo)), hi=float(back(hi)), n_gal=int(n), contrast_med=dm[0],
                                 contrast_lo=dm[1], contrast_hi=dm[2], n_contrast=int(dm[3]),
                                 contrast_unit="dex" if log else "native"))
    return pd.DataFrame(rows)
