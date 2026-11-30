"""A1 — simulated analogues of observed galaxies: observed side, mock SED stacks, group summaries, A_V.

Shared by the analogue notebooks, which stay separate, one per survey (user decision 2026-11-28):
``analogues_specphot_almac11`` (canonical; ALMA-C11 + CEERS), ``analogues_specphot_cis100`` and
``analogues_specphot_cis25`` (CEERS 719 / 2962). Each notebook keeps its own targets, selection and
survey-specific parts (torus inclination, AGN necessity, CIGALE-of-the-mocks); the drawing is
``simbanator.plotting.analogues.view_analogues``.

An SED READER is ``read(snap, gid) -> (wav_rest_um, nuLnu)`` or None (RT not complete), with
``nuLnu`` of shape ``(n_wav,)`` for ``sightline='mean'`` / an index, ``(n_los, n_wav)`` for
``'all'``. Build one with :func:`sed_reader` on a RESOLVER ``(snap, gid) -> path | None``:
:func:`tree_resolver` (one run tree), :func:`map_resolver` (an RT source map, e.g. the one
``rt.campaign.Plan.write`` makes) or :func:`dict_resolver` (``{(snap, gid): tree root}``, the cis100
AGN-off map).

Stacks are always taken in REST-FRAME nu L_nu on a rest grid; the observed-frame F_nu is a fixed
per-wavelength factor (``photometry.attenuation.nulnu_to_fnu_factor``) applied at plot time, so the
medians and percentiles are the same in either variable. Deviations from the notebooks:
- cis25 stacked on an observed-frame grid; here its rest grid = the observed one / (1 + z) (the same
  curves, sampled at shifted points);
- cis25 Part 2 took ``HAS_SED`` = the file exists; every reader here needs the Peeled SEDs
  (``sed_is_complete``) unless ``complete_only=False``;
- cis100's ``stack`` skipped a galaxy on OSError only; here an incomplete RT is skipped and counted.
"""
import os

import numpy as np

from ..rt.outputs import on_log_grid, sed_is_complete, tree_rtout_path

__all__ = [
    "CEERS_BANDS", "ALMAC11_BEST_BANDS", "observed_sed", "almac11_logmdust",
    "tree_resolver", "map_resolver", "dict_resolver", "sed_reader",
    "stack_group", "sed_ratio", "group_summary", "av_of_pair", "lbol_only_class", "analogue_census",
]

# Pivot wavelengths [µm, observed frame] of the CEERS bands in the CIGALE observations.fits.
CEERS_BANDS = {
    "cfht.megacam.u": 0.381, "cfht.megacam.g": 0.487, "cfht.megacam.r": 0.625,
    "cfht.megacam.i": 0.770, "cfht.megacam.z": 0.888,
    "hst.acs.wfc.F606W": 0.592, "hst.acs.wfc.F814W": 0.805,
    "hst.wfc3.ir.F125W": 1.248, "hst.wfc3.ir.F160W": 1.537,
    "cfht.wircam.J": 1.253, "cfht.wircam.H": 1.631, "cfht.wircam.Ks": 2.146,
    "spitzer.irac.I1": 3.55, "spitzer.irac.I2": 4.49, "spitzer.irac.I3": 5.73, "spitzer.irac.I4": 7.87,
    "jwst.miri.F770W": 7.70, "jwst.miri.F1000W": 10.0, "jwst.miri.F1280W": 12.8,
    "jwst.miri.F1500W": 15.0, "jwst.miri.F1800W": 18.0, "jwst.miri.F2100W": 21.0,
}

# The ALMA-C11 CSV carries CIGALE best-model fluxes (no errors) in these columns.
ALMAC11_BEST_BANDS = {
    "best.MCam_u": 0.381, "best.subaru.suprime.IB427": 0.426, "best.SUBARU_B": 0.446,
    "best.subaru.suprime.IB464": 0.464, "best.MCam_g": 0.487, "best.subaru.suprime.V": 0.548,
    "best.subaru.suprime.r": 0.629, "best.SUBARU_i": 0.768,
    "best.vista.vircam.J": 1.254, "best.vista.vircam.H": 1.646, "best.vista.vircam.Ks": 2.149,
    "best.IRAC1": 3.557, "best.IRAC2": 4.504, "best.IRAC3": 5.738, "best.IRAC4": 7.927,
    "best.MIPS1": 23.68, "best.PACS_green": 100.0, "best.PSW": 250.0, "best.ALMA6": 1250.0,
}


# ═════════════════════════════════════════════════════════════════════════════
# Observed side
# ═════════════════════════════════════════════════════════════════════════════

def observed_sed(best_model=None, observations=None, obs_id=None, bands=CEERS_BANDS, row=None,
                 row_bands=ALMAC11_BEST_BANDS):
    """One observed galaxy -> dict ``model_wl, model_tot, model_gal`` (the CIGALE best model, None
    without ``best_model``) and ``phot_wl, phot_f, phot_e`` (observed frame, µm / mJy).

    Photometry from ``observations`` (a CIGALE observations FITS, with errors) for ``obs_id``, or else
    from a table ``row`` of best-model fluxes (``row_bands``; errors NaN, non-positive kept out)."""
    from . import read_cigale_best_model, read_observed_photometry
    out = dict(model_wl=None, model_tot=None, model_gal=None)
    if best_model is not None:
        out["model_wl"], out["model_tot"], out["model_gal"] = read_cigale_best_model(best_model)
    if observations is not None:
        out["phot_wl"], out["phot_f"], out["phot_e"] = read_observed_photometry(observations, str(obs_id), bands)
    elif row is not None:
        wl = np.array(list(row_bands.values()), float)
        f = np.array([float(row[b]) for b in row_bands], float)
        out["phot_wl"], out["phot_f"], out["phot_e"] = wl, f, np.full(wl.size, np.nan)
    else:
        raise ValueError("observed_sed needs observations= (+ obs_id) or row=")
    return out


def almac11_logmdust(row, raw="M_dust [Msun]", sc="Mdust_sc"):
    """The adopted ALMA-C11 dust mass -> ``(log M_dust, source)``: the raw column when it agrees with
    the self-consistent one within 0.3-3x, else ``Mdust_sc`` (almac11 Part 5)."""
    r, s = (float(row.get(k, np.nan)) if hasattr(row, "get") else float(row[k]) for k in (raw, sc))
    if np.isfinite(r) and np.isfinite(s) and 0.3 < r / s < 3:
        v, src = r, "raw"
    else:
        v, src = s, "sc"
    return (float(np.log10(v)) if np.isfinite(v) and v > 0 else np.nan), src


# ═════════════════════════════════════════════════════════════════════════════
# SED readers
# ═════════════════════════════════════════════════════════════════════════════

def tree_resolver(sed_out, tag, complete_only=True):
    """``(snap, gid) -> path`` in one run tree; None when the RT is not complete (or missing)."""
    def resolve(snap, gid):
        p = tree_rtout_path(sed_out, tag, snap, gid)
        ok = sed_is_complete(p) if complete_only else os.path.exists(p)
        return p if ok else None
    return resolve


def dict_resolver(roots, tag=None, complete_only=True):
    """``roots`` = {(snap, gid): ``sed_out/tag`` root holding ``powderday_sed_out``, or the
    ``powderday_sed_out`` dir itself}; a galaxy not in the map -> None."""
    from ..rt.outputs import rtout_path
    def resolve(snap, gid):
        root = roots.get((int(snap), int(gid)))
        if root is None:
            return None
        d = root if os.path.basename(os.path.normpath(root)) == "powderday_sed_out" else \
            os.path.join(root, "powderday_sed_out")
        p = rtout_path(d, snap, gid)
        ok = sed_is_complete(p) if complete_only else os.path.exists(p)
        return p if ok else None
    return resolve


def map_resolver(source_map, arm=None, path_map=None):
    """From an RT source map (columns ARM, SNAPSHOT, GROUPID_SNAPSHOT, RTOUT_PATH, COMPLETE): the
    COMPLETE rows of ``arm`` (all arms when None). ``path_map(path)`` rewrites the stored path (e.g. a
    cluster path read through a mount)."""
    from ..io.tables import as_str
    arms = as_str(source_map["ARM"])
    paths = as_str(source_map["RTOUT_PATH"])
    m = {}
    for a, s, g, p, c in zip(arms, source_map["SNAPSHOT"], source_map["GROUPID_SNAPSHOT"], paths, source_map["COMPLETE"]):
        if bool(c) and (arm is None or a == arm):
            m[(int(s), int(g))] = path_map(p) if path_map else p
    return lambda snap, gid: m.get((int(snap), int(gid)))


def sed_reader(resolve, aperture=-1, sightline="mean", read=None):
    """A cached ``read(snap, gid) -> (wav_rest, nuLnu) | None``. ``read`` = the file reader
    (default ``rt.outputs.read_rt_sed``, needs hyperion; tests pass their own)."""
    if read is None:
        from ..rt.outputs import read_rt_sed as read
    cache = {}

    def reader(snap, gid):
        key = (int(snap), int(gid))
        if key not in cache:
            p = resolve(*key)
            cache[key] = None if p is None else read(p, aperture=aperture, sightline=sightline)
        return cache[key]
    reader.cache = cache
    return reader


# ═════════════════════════════════════════════════════════════════════════════
# Stacks and summaries
# ═════════════════════════════════════════════════════════════════════════════

def stack_group(rows, read, grid, logm_target=None, snap_col="SNAPSHOT", gid_col="GROUPID_SNAPSHOT",
                mass_col="LOG_MSTAR", snap=None):
    """Median and 16-84 % band of the rest-frame nu L_nu of a group on ``grid`` -> dict ``med, lo, hi,
    curves, n`` (curves), ``n_gal``, ``n_missing``; None when no galaxy has an SED.

    Each SED is multiplied by ``10**(logm_target - log M*)`` when ``logm_target`` is given. A reader
    returning ``(n_los, n_wav)`` contributes one curve per sightline. ``snap`` fixes the snapshot when
    the rows carry none (the cis25 anchor table)."""
    curves, n_gal, n_missing = [], 0, 0
    for r in rows:
        s = snap if snap is not None else r[snap_col]
        out = read(int(s), int(r[gid_col]))
        if out is None:
            n_missing += 1
            continue
        wl, val = out
        scale = 10.0 ** (logm_target - float(r[mass_col])) if logm_target is not None else 1.0
        n_gal += 1
        for v in np.atleast_2d(val):
            curves.append(on_log_grid(wl, v * scale, grid))
    if not curves:
        return None
    C = np.asarray(curves)
    return dict(med=np.nanmedian(C, axis=0), lo=np.nanpercentile(C, 16, axis=0), hi=np.nanpercentile(C, 84, axis=0),
                curves=C, n=len(C), n_gal=n_gal, n_missing=n_missing)


def sed_ratio(stack_a, stack_b, grid, probes_um=(1.0, 5.0, 10.0, 20.0, 100.0)):
    """Median of stack a over stack b at rest-frame probe wavelengths -> {wl: ratio} (cis100 Part 5's AGN-on / AGN-off)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = stack_a["med"] / stack_b["med"]
    return {w: float(r[int(np.argmin(np.abs(np.asarray(grid) - w)))]) for w in probes_um}


def group_summary(table, col, by="AGN_CLASS", groups=("no_AGN", "AGN"), target=None, ndigits=None):
    """Per group the finite values of ``col`` -> list of dicts ``target, group, N, med, p16, p84`` (+ the values)."""
    from ..io.tables import as_str
    labels = as_str(table[by]) if by is not None else np.full(len(table), "all")
    out = []
    for g in (groups if by is not None else ("all",)):
        y = np.asarray(table[col], float)[labels == g]
        y = y[np.isfinite(y)]
        row = dict(target=target, group=g, N=int(y.size), values=y)
        if y.size:
            row.update(med=float(np.median(y)), p16=float(np.percentile(y, 16)), p84=float(np.percentile(y, 84)))
        else:
            row.update(med=np.nan, p16=np.nan, p84=np.nan)
        if ndigits is not None:
            for k in ("med", "p16", "p84"):
                row[k] = round(row[k], ndigits)
        out.append(row)
    return out


def av_of_pair(read_dusty, read_free, snap, gid, window_um=np.linspace(0.54, 0.56, 25)):
    """A_V = -2.5 log10(F_dusty / F_free) in the rest-frame V window, None when either RT is missing
    (cis100 Part 6b; read the pair with the same sightline convention)."""
    from ..photometry.attenuation import av_in_window
    a, b = read_dusty(snap, gid), read_free(snap, gid)
    if a is None or b is None:
        return None
    return av_in_window(a, b, window_um)


def lbol_only_class(table, lbol_min=1e43, lbol_col="LBOL"):
    """The L_bol-only AGN class (no Eddington-ratio gate) -> array 'AGN' / 'no_AGN' (cis100 Part 4)."""
    return np.where(np.nan_to_num(np.asarray(table[lbol_col], float)) >= lbol_min, "AGN", "no_AGN")


def analogue_census(table, target, keys=(("LOG_MSTAR", "logm"), ("AGE_STAR", "age_gyr")), by="AGN_CLASS"):
    """Observed value vs analogue median (all and per group) for each matched property -> list of dicts."""
    from ..io.tables import as_str
    lab = as_str(table[by]) if by in table.colnames else None
    out = []
    for col, tkey in keys:
        x = np.asarray(table[col], float)
        row = dict(prop=col, obs=float(target.get(tkey, np.nan)), med=float(np.nanmedian(x)) if x.size else np.nan, N=len(x))
        if lab is not None:
            for g in np.unique(lab):
                row[f"med_{g}"] = float(np.nanmedian(x[lab == g]))
        out.append(row)
    return out
