"""Simulated analogues of observed galaxies, picked in a box around each target (the RT campaigns' selection).

``analogues_specphot_almac11_rt`` Part 2 (canonical) and ``analogues_specphot_cis100_rt_agn`` Part 2 (the same
cuts without the age widening and the AGN fallback), 2026-12-01:

    c = caesar_arrays(sim, snap)                               # cached per snapshot by the caller
    A, info = select_analogues(c, target, t_hubble_yr=tH, max_per_group=20,
                               agn_min=5, min_analogues=5, widen_step=0.5, dage_max=3.5)
    U, M = analogue_union({tid: A, ...})                       # dedup on (snap, gid) + the target map

Cuts, in order: |log M* - logm| <= dlogm, |age_mw - age| <= dage, sSFR < passive_factor / t_H, ngas >=
ngas_min and nstar >= nstar_min. The AGN class is ``f_Edd >= fedd_min & L_bol >= lbol_min`` with
L_bol = eps_rad Mdot c^2; when fewer than ``agn_min`` selected galaxies pass it, that target uses the L_bol-only
gate (``AGN_GATE``). When fewer than ``min_analogues`` pass, the age window widens by ``widen_step`` up to
``dage_max``. Each class keeps its ``max_per_group`` nearest members in the (dlogm, dage)-scaled distance.

``agn_min = 0, min_analogues = 0`` (the defaults) is the cis100_rt_agn selection exactly. Its tables now carry
three more columns (IS_AGN_LBOL, AGN_GATE, TARGET_ID); every column it had is unchanged.
"""
import numpy as np

__all__ = ["CAESAR_FIELDS", "caesar_arrays", "select_analogues", "analogue_union", "write_union"]

CAESAR_FIELDS = dict(gid="GroupID", ms="dicts/masses.stellar", age="dicts/ages.mass_weighted",
                     md="dicts/masses.dust", mgas="dicts/masses.gas", sfr="sfr", ngas="ngas", nstar="nstar",
                     cen="central", fedd="bh_fedd", mdot="bhmdot", r50s="dicts/radii.stellar_half_mass")
_INT = {"gid", "ngas", "nstar", "cen"}


def caesar_arrays(sim, snap, eps_rad=0.1, fedd_min=0.02, lbol_min=1e43):
    """One caesar catalogue -> dict of arrays (``CAESAR_FIELDS`` + lm, ssfr, lbol [erg/s], agn, agn_lbol)."""
    import h5py
    import astropy.units as u
    from astropy import constants as const
    with h5py.File(sim.get_caesar_file(int(snap)), "r") as f:
        d = f["galaxy_data"]
        c = {k: np.asarray(d[v][:], int if k in _INT else float) for k, v in CAESAR_FIELDS.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        c["lm"] = np.log10(np.where(c["ms"] > 0, c["ms"], np.nan))
        c["ssfr"] = c["sfr"] / c["ms"]
        c["lbol"] = (eps_rad * (c["mdot"] * u.Msun / u.yr) * const.c ** 2).to(u.erg / u.s).value
    c["agn"] = (np.nan_to_num(c["fedd"]) >= fedd_min) & (np.nan_to_num(c["lbol"]) >= lbol_min)
    c["agn_lbol"] = np.nan_to_num(c["lbol"]) >= lbol_min
    return c


def select_analogues(c, target, *, t_hubble_yr, tid="", passive_factor=0.2, ngas_min=21, nstar_min=20,
                     max_per_group=None, agn_min=0, min_analogues=0, widen_step=0.5, dage_max=None,
                     verbose=True):
    """The analogues of one target -> ``(Table or None, info)``.

    ``target``: snap, z_snap, logm, age_gyr, dlogm, dage_gyr. ``info``: dage_used, gate, the cut counts. None
    when nothing passes even after the widening (the target is skipped)."""
    from astropy.table import Table
    m_m = np.abs(c["lm"] - target["logm"]) <= target["dlogm"]
    m_q = c["ssfr"] < passive_factor / t_hubble_yr
    m_r = (c["ngas"] >= ngas_min) & (c["nstar"] >= nstar_min)
    dage = target["dage_gyr"]
    while True:
        m_a = np.abs(c["age"] - target["age_gyr"]) <= dage
        sel = m_m & m_a & m_q & m_r
        if dage_max is None or int(sel.sum()) >= min_analogues or dage >= dage_max:
            break
        dage = min(dage + widen_step, dage_max)
    if verbose and dage != target["dage_gyr"]:
        oldest = np.nanmax(np.where(m_q & m_r, c["age"], np.nan))
        print(f"  !! {tid}: age window widened ±{target['dage_gyr']:.2f} -> ±{dage:.2f} Gyr (target age "
              f"{target['age_gyr']:.2f} Gyr, t_H={t_hubble_yr / 1e9:.2f} Gyr, oldest quiescent+resolved "
              f"analogue {oldest:.2f} Gyr)")

    n_strict = int((sel & c["agn"]).sum())
    if n_strict >= agn_min:
        agn_cls, gate = c["agn"], "fedd+lbol"
    else:
        agn_cls, gate = c["agn_lbol"], "lbol-only"
        if verbose:
            print(f"  !! {tid}: only {n_strict} strict-AGN in window -> falling back to the L_bol-only gate")

    dist = np.sqrt(((c["lm"] - target["logm"]) / target["dlogm"]) ** 2
                   + ((c["age"] - target["age_gyr"]) / dage) ** 2)
    keep = np.zeros(sel.size, bool)
    for cls_mask in (sel & agn_cls, sel & ~agn_cls):
        ii = np.where(cls_mask)[0]
        if max_per_group is not None and ii.size > max_per_group:
            ii = ii[np.argsort(dist[ii])[:max_per_group]]
        keep[ii] = True
    info = dict(dage_used=dage, gate=gate, n_mass=int(m_m.sum()), n_age=int((m_m & m_a).sum()),
                n_quiescent=int((m_m & m_a & m_q).sum()), n_resolved=int(sel.sum()),
                n_agn=int((sel & agn_cls).sum()), n_kept=int(keep.sum()),
                n_kept_agn=int((keep & agn_cls).sum()))
    if verbose:
        print(f"── {tid}  snap {target['snap']} (z={target['z_snap']:.4f})  logM*={target['logm']:.2f}"
              f"±{target['dlogm']:.2f}, age={target['age_gyr']:.2f}±{dage:.2f} Gyr ──")
        print(f"  mass {info['n_mass']:5d} | +age {info['n_age']:5d} | +quiescent {info['n_quiescent']:5d} | "
              f"+resolution {info['n_resolved']:5d}  -> AGN[{gate}] {info['n_agn']} | "
              f"non-AGN {info['n_resolved'] - info['n_agn']}")
        print(f"  staged (cap {max_per_group}/class): {info['n_kept']}  -> AGN {info['n_kept_agn']} | "
              f"non-AGN {info['n_kept'] - info['n_kept_agn']}")
    n = int(keep.sum())
    if n == 0:
        return None, info
    md = c["md"][keep]
    A = Table(dict(SNAPSHOT=np.full(n, target["snap"]), GROUPID_SNAPSHOT=c["gid"][keep],
                   REDSHIFT=np.full(n, target["z_snap"]),
                   LOG_MSTAR=c["lm"][keep], AGE_STAR=c["age"][keep], SSFR=c["ssfr"][keep],
                   MGAS=c["mgas"][keep], MDUST=md, LOG_MDUST=np.log10(np.where(md > 0, md, np.nan)),
                   NGAS=c["ngas"][keep], NSTAR=c["nstar"][keep], CENTRAL=c["cen"][keep],
                   FEDD=c["fedd"][keep], LBOL=c["lbol"][keep],
                   IS_AGN=c["agn"][keep], IS_AGN_LBOL=c["agn_lbol"][keep],
                   R50_STAR=c["r50s"][keep], DIST_MATCH=dist[keep]))
    A["AGN_CLASS"] = np.where(agn_cls[keep], "AGN", "no_AGN")       # gate-dependent class
    A["AGN_GATE"] = np.full(n, gate)
    A["TARGET_ID"] = np.full(n, str(tid))
    A.sort("GROUPID_SNAPSHOT")
    return A, info


def analogue_union(selected):
    """{tid: Table} -> ``(U, M)``: U = one row per (snap, gid) with AGN_ANY (an AGN analogue of ANY target) and
    the arm flags RUN_*; M = the target <-> galaxy map (TARGET_ID, SNAPSHOT, GROUPID_SNAPSHOT, AGN_CLASS,
    DIST_MATCH). The first target to list a galaxy supplies its row."""
    from astropy.table import Table
    union, members = {}, []
    for tid, A in selected.items():
        for r in A:
            key = (int(r["SNAPSHOT"]), int(r["GROUPID_SNAPSHOT"]))
            members.append((tid, key[0], key[1], str(r["AGN_CLASS"]), float(r["DIST_MATCH"])))
            if key not in union:
                union[key] = dict(row=dict(zip(r.colnames, r)), agn_any=False)
            union[key]["agn_any"] |= (str(r["AGN_CLASS"]) == "AGN")
    U = Table(rows=[(k[0], k[1], float(v["row"]["LOG_MSTAR"]), float(v["row"]["AGE_STAR"]),
                     float(v["row"]["SSFR"]), float(v["row"]["FEDD"]), float(v["row"]["LBOL"]),
                     bool(v["row"]["IS_AGN"]), bool(v["row"]["IS_AGN_LBOL"]), bool(v["agn_any"]),
                     True, True, v["agn_any"], v["agn_any"], v["agn_any"])
                    for k, v in sorted(union.items())],
              names=("SNAPSHOT", "GROUPID_SNAPSHOT", "LOG_MSTAR", "AGE_STAR", "SSFR", "FEDD", "LBOL",
                     "IS_AGN", "IS_AGN_LBOL", "AGN_ANY",
                     "RUN_DUST_ON", "RUN_DUST_OFF", "RUN_I90", "RUN_I60", "RUN_I30"))
    M = Table(rows=members, names=("TARGET_ID", "SNAPSHOT", "GROUPID_SNAPSHOT", "AGN_CLASS", "DIST_MATCH"))
    return U, M


def write_union(U, M, path):
    """``rt_union.fits``: HDU 1 = UNION, HDU 2 = MEMBERS."""
    from astropy.io import fits
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.table_to_hdu(U), fits.table_to_hdu(M)])
    hdul[1].name, hdul[2].name = "UNION", "MEMBERS"
    hdul.writeto(path, overwrite=True)
    return path
