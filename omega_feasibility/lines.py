"""OMEGA feasibility: Synthesizer nebular lines of the z~8/7/6 analogues -> SFR and abundances measured from lines.

The comparison in analyse.py sets SIMBA's *true* SFR10 and gas-phase number ratios against OMEGA's Halpha SFR and
direct-Te abundances. This module puts SIMBA on OMEGA's side of the comparison: nebular lines of the young star
particles from a Cloudy grid (Synthesizer), then the same measurements an observer makes. Method, checks and the
known biases: LINES.md.

  1. lines (Synthesizer env): per particle younger than LINE_AGE_MAX_MYR (omega_stars.h5 from build_catalogue
     --stages stars) the intrinsic line luminosities of LINE_GRID (fesc = 0, no dust), the particle placed on the grid
     at its own O/H, its C and N lines scaled to its own C/O and N/O (LINE_RESCALE_CN). Summed per galaxy, measured
     with PyNeb (config: SFR(Ha) two calibrations, ne, Te, O/H, C/O with ICF = 1 and ICF(log U), N/O optical and UV).
     The "true" reference is the Hbeta-weighted number ratio of the same particles.
     -> output/<sim>/omega_feasibility/omega_lines.csv, omega_lines_meta.json
        output/omega_feasibility/omega_lines_gridtest.csv (the measurements on the grid's own nodes)
  2. figures (pd39): the OMEGA planes in line quantities, the line-minus-truth offsets
     -> output/omega_feasibility/{lines_numbers.json, lines_tables.md, figures/omega_e_lines, omega_f_line_bias}

    python -m omega_feasibility.lines --stage lines --sims cis25 cis100      # Synthesizer env
    python -m omega_feasibility.lines --stage figures                        # pd39
"""
import argparse
import json
import os
import sys
import time
import warnings

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omega_feasibility import config as C  # noqa: E402  (config has no simbanator import)

# our key -> line id of the grid (Cloudy c23 labels)
LINES = {
    "Ha": "H 1 6562.80A", "Hb": "H 1 4861.32A",
    "O3_4363": "O 3 4363.21A", "O3_4959": "O 3 4958.91A", "O3_5007": "O 3 5006.84A",
    "O2_3726": "O 2 3726.03A", "O2_3729": "O 2 3728.81A",
    "O3_1661": "O 3 1660.81A", "O3_1666": "O 3 1666.15A",
    "C3_1907": "C 3 1906.68A", "C3_1909": "C 3 1908.73A",
    "N2_6584": "N 2 6583.45A", "N3_1750": "N 3 1749.67A", "N4_1486": "N 4 1486.50A",
    "S2_6716": "S 2 6716.44A", "S2_6731": "S 2 6730.82A",
    "Ne3_3869": "Ne 3 3868.76A", "He2_1640": "He 2 1640.41A",
}
ELEMENT = {k: k.split("_")[0].rstrip("0123456789") for k in LINES}   # O3_4363 -> O, Ne3_3869 -> Ne, ...
ELEMENT.update(Ha="H", Hb="H")


def _log(v):
    with np.errstate(all="ignore"):
        return np.where(np.asarray(v, float) > 0, np.log10(np.asarray(v, float)), np.nan)


def meta_path(sim):
    return os.path.join(C.out_dir(sim), "omega_lines_meta.json")


# ─────────────────────────────────────────────────────────────────────────────
# particle abundances (same conversion as build_catalogue: number ratios, X_H = 1 - Z - Y; gas-phase metals)
# ─────────────────────────────────────────────────────────────────────────────

def particle_numbers(met):
    """met = (N, 5) mass fractions Z, He, C, N, O -> number densities per unit mass n_H, n_C, n_N, n_O."""
    X = {k: met[:, i].astype(float) for i, k in enumerate(C.METAL_COLS)}
    return {"H": (1.0 - X["Z"] - X["He"]) / C.ATOMIC_MASS["H"], "C": X["C"] / C.ATOMIC_MASS["C"],
            "N": X["N"] / C.ATOMIC_MASS["N"], "O": X["O"] / C.ATOMIC_MASS["O"]}


# ─────────────────────────────────────────────────────────────────────────────
# the grid: its own abundance pattern, its ionisation parameter
# ─────────────────────────────────────────────────────────────────────────────

def grid_info(grid_file):
    with h5py.File(grid_file, "r") as f:
        a = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f["CloudyParams"].attrs.items()}
        ver = f.attrs.get("synthesizer_version", "")
    return a, ver.decode() if isinstance(ver, bytes) else str(ver)


def check_grid_oh(grid_file):
    """Grids written by Synthesizer < 0.10 handed Cloudy the TOTAL abundances (see LINES.md): warn on a mismatch."""
    _, ver = grid_info(grid_file)
    try:
        major, minor = (int(x) for x in ver.split(".")[:2])
    except ValueError:
        return ver
    old = (major, minor) < (0, 10)
    if old and C.LINE_GRID_OH == "gas":
        warnings.warn(f"grid built with Synthesizer {ver}: its Cloudy runs used the TOTAL abundances; "
                      "set LINE_GRID_OH = 'total' (the Te method otherwise reads ~+0.13 dex high on its nodes)")
    if not old and C.LINE_GRID_OH == "total":
        warnings.warn(f"grid built with Synthesizer {ver}: its Cloudy runs used the DEPLETED abundances; "
                      "LINE_GRID_OH = 'gas' is the consistent choice")
    return ver


def grid_pattern(grid_file, n=400, which=None):
    """log Z -> log O/H, log C/O, log N/O of the grid's Cloudy models: "gas" (after depletion) or "total"
    (which, default LINE_GRID_OH), from the reference pattern, scalings and depletion stored in CloudyParams."""
    from synthesizer.abundances import Abundances, depletion_models, reference_abundance_patterns
    which = which or C.LINE_GRID_OH
    a, _ = grid_info(grid_file)
    with h5py.File(grid_file, "r") as f:
        zg = f["axes/metallicities"][:]
    ref = getattr(reference_abundance_patterns, str(a.get("reference_abundance", "GalacticConcordance")))
    scal = {k.split(".", 1)[1]: str(v) for k, v in a.items() if k.startswith("abundance_scalings.")} or None
    dname = str(a.get("depletion_model", "None"))
    dep = None if dname in ("None", "", "none") else getattr(depletion_models, dname)(scale=float(a.get("depletion_scale", 1.0)))
    alpha = float(a.get("alpha_enhancement", a.get("alpha", 0.0)))
    logz = np.linspace(np.log10(zg.min()), np.log10(zg.max()), n)
    out = np.empty((n, 3))
    for i, lz in enumerate(logz):
        ab = Abundances(metallicity=10 ** lz, reference=ref, abundances=scal, depletion_model=dep, alpha=alpha)
        g = ab.gas if which == "gas" else ab.total
        out[i] = (12 + g["O"], g["C"] - g["O"], g["N"] - g["O"])
    return dict(logZ=logz, oh12=out[:, 0], logCO=out[:, 1], logNO=out[:, 2], params=a, which=which)


def grid_metallicity(nums, logZ_total, pat):
    """Grid metallicity of each particle: the grid's O/H equal to the particle's ("OH") or its total Z ("Z")."""
    if C.LINE_Z_MATCH == "Z":
        return np.clip(logZ_total, pat["logZ"][0], pat["logZ"][-1])
    oh = 12 + _log(nums["O"] / nums["H"])
    lz = np.interp(oh, pat["oh12"], pat["logZ"])            # oh12 rises monotonically with Z on the grid
    return np.where(np.isfinite(oh), lz, pat["logZ"][0])


def grid_logU(grid_file):
    """(log age [yr], log Z) -> log U of the grid's Cloudy model: "ref" model U = U_ref (Q/Q_ref)^(1/3) (Q = the
    specific HI-ionising photon rate of the incident spectrum), "fixed" -> U_ref."""
    from scipy.interpolate import RegularGridInterpolator
    a, _ = grid_info(grid_file)
    with h5py.File(grid_file, "r") as f:
        la, lzg = np.log10(f["axes/ages"][:]), np.log10(f["axes/metallicities"][:])
        lq = f["log10_specific_ionising_luminosity/HI"][:]
    lu_ref = np.log10(float(a.get("reference_ionisation_parameter", a.get("ionisation_parameter", 0.01))))
    if str(a.get("ionisation_parameter_model", "ref")) != "ref":
        return lambda lage, lz: np.full(np.broadcast(lage, lz).shape, lu_ref)
    q_ref = RegularGridInterpolator((la, lzg), lq)([[np.log10(float(a["reference_age"])),
                                                    np.log10(float(a["reference_metallicity"]))]])[0]
    rgi = RegularGridInterpolator((la, lzg), lu_ref + (lq - q_ref) / 3.0)

    def f(lage, lz):
        pts = np.column_stack([np.clip(np.ravel(lage), la[0], la[-1]), np.clip(np.ravel(lz), lzg[0], lzg[-1])])
        return rgi(pts).reshape(np.shape(lage))
    return f


# ─────────────────────────────────────────────────────────────────────────────
# Synthesizer: per-particle intrinsic nebular lines
# ─────────────────────────────────────────────────────────────────────────────

def load_grid():
    from synthesizer.grid import Grid
    kw = {"grid_dir": C.LINE_GRID_DIR} if C.LINE_GRID_DIR else {}
    return Grid(C.LINE_GRID, **kw)   # NebularLineEmission needs the wavelength axis: keep the spectra


def particle_lines(grid, mass, age_myr, logZ, nthreads=1, ids=None, per_particle=True):
    """(N, len(ids)) intrinsic line luminosities [erg/s] of each particle (NebularLineEmission, fesc = 0); ids = grid
    line ids (default: LINES, in that order); per_particle=False -> (len(ids),), the sum over the particles."""
    from unyt import Msun, yr
    from synthesizer.particle import Stars
    from synthesizer.emission_models import NebularLineEmission
    want = list(LINES.values()) if ids is None else list(ids)
    if len(mass) == 0:
        return np.zeros((0, len(want))) if per_particle else np.zeros(len(want))
    st = Stars(initial_masses=np.asarray(mass, float) * Msun, ages=np.clip(np.asarray(age_myr, float), 1e-3, None) * 1e6 * yr,
               metallicities=10 ** np.asarray(logZ, float), fesc=0.0)
    model = NebularLineEmission(grid=grid, per_particle=per_particle)
    st.get_lines(want, model, verbose=False, nthreads=nthreads)
    pl = (st.particle_lines if per_particle else st.lines)[model.label]
    got = [str(i) for i in pl.line_ids]
    lum = pl.luminosity
    lum = lum.to("erg/s") if hasattr(lum, "to") else lum   # 1.x returns L_sun-scaled unyt arrays: never trust the default
    L = np.asarray(lum, float)
    shape = (len(mass), len(got)) if per_particle else (len(got),)
    if L.shape != shape:
        raise ValueError(f"line array {L.shape}, expected {shape}")
    return L[..., [got.index(i) for i in want]]


def cn_factors(nums, lz, pat):
    """Per particle (C/O)_SIMBA / (C/O)_grid and (N/O)_SIMBA / (N/O)_grid at its grid metallicity lz: the factors
    of its C and N lines (LINE_RESCALE_CN; ones when off)."""
    if not C.LINE_RESCALE_CN:
        return np.ones(len(lz)), np.ones(len(lz))
    co_g = np.interp(lz, pat["logZ"], pat["logCO"]); no_g = np.interp(lz, pat["logZ"], pat["logNO"])
    with np.errstate(all="ignore"):
        fC = np.nan_to_num(10 ** (_log(nums["C"] / nums["O"]) - co_g)); fN = np.nan_to_num(10 ** (_log(nums["N"] / nums["O"]) - no_g))
    return fC, fN


def line_element(line_id):
    """Grid line id 'C 3 1906.68A' -> 'C' (the element whose abundance the line scales with)."""
    return str(line_id).split()[0]


# ─────────────────────────────────────────────────────────────────────────────
# PyNeb: the observer's measurements
# ─────────────────────────────────────────────────────────────────────────────

_ATOMS = {}


def atoms():
    if not _ATOMS:
        import pyneb as pn
        pn.log_.level = 0
        for el, ion in (("O", 2), ("O", 3), ("C", 3), ("N", 2), ("N", 3), ("N", 4), ("S", 2)):
            _ATOMS[f"{el}{ion}"] = pn.Atom(el, ion)
        # OIII]1661,1666 come from the 5S2 level: the default 5-level O III data do not have it
        pn.atomicData.setDataFile("o_iii_atom_FFT04.dat"); pn.atomicData.setDataFile("o_iii_coll_AK99.dat")
        _ATOMS["O3uv"] = pn.Atom("O", 3, NLevels=6)
        pn.atomicData.resetDataFileDict()
    return _ATOMS


def t2_from_t3(t3):
    """Te(O+) / 1e4 K from Te(O2+) / 1e4 K."""
    if C.LINE_T2 == "izotov06":   # Izotov+06, intermediate metallicity branch
        return -0.744 + t3 * (2.338 - 0.610 * t3)
    return 0.7 * t3 + 0.3         # Campbell+86 / Garnett 92


def diagnostics(L):
    """L = {key: (ngal,) intrinsic luminosities} -> the line-based measurements of each galaxy."""
    A = atoms()
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hb = L["Hb"]
        ok = (hb > 0) & (L["O3_4363"] > 0) & (L["O3_5007"] > 0)
        o3 = L["O3_4959"] + L["O3_5007"]; o2 = L["O2_3726"] + L["O2_3729"]
        r_te = np.where(ok, o3 / L["O3_4363"], np.nan)
        r_ne = np.where(L["S2_6716"] > 0, L["S2_6731"] / L["S2_6716"], np.nan)
        ne = np.full(len(hb), C.LINE_NE_CM3)
        te = np.full(len(hb), np.nan)
        for _ in range(3):   # Te <-> ne
            te = np.atleast_1d(A["O3"].getTemDen(r_te, den=ne, to_eval="(L(4959)+L(5007))/L(4363)")).astype(float)
            n_new = np.atleast_1d(A["S2"].getTemDen(r_ne, tem=np.where(np.isfinite(te), te, 1.5e4),
                                                    to_eval="L(6731)/L(6716)")).astype(float)
            ne = np.where(np.isfinite(n_new) & (n_new > 0), n_new, C.LINE_NE_CM3)
        te2 = t2_from_t3(te / 1e4) * 1e4
        hbn = lambda v: np.where(hb > 0, 100 * v / hb, np.nan)  # noqa: E731
        ab = lambda atom, r, t, expr: np.atleast_1d(A[atom].getIonAbundance(  # noqa: E731
            int_ratio=r, tem=t, den=ne, to_eval=expr, Hbeta=100)).astype(float)
        op = ab("O2", hbn(o2), te2, "L(3726)+L(3729)")
        opp = ab("O3", hbn(o3), te, "L(4959)+L(5007)")
        opp_uv = ab("O3uv", hbn(L["O3_1661"] + L["O3_1666"]), te, "L(1661)+L(1666)")
        cpp = ab("C3", hbn(L["C3_1907"] + L["C3_1909"]), te, "L(1907)+L(1909)")
        n_p = ab("N2", hbn(L["N2_6584"]), te2, "L(6584)")
        n_pp = ab("N3", hbn(L["N3_1750"]), te, "L(1750)")          # the single 1749.67 component (see config)
        n_ppp = ab("N4", hbn(L["N4_1486"]), te, "L(1486)")
        out = dict(
            ne_s2=ne, te_o3=te, te_o2=te2, te4_o3=te / 1e4,
            oh12_te=12 + _log(op + opp),
            logCO_icf1=_log(cpp / opp_uv),
            logNO_opt=_log(n_p / op * C.LINE_ICF_N),
            logNO_uv=_log((n_pp + n_ppp) / opp_uv * C.LINE_ICF_N),
            log_O32=_log(L["O3_5007"] / o2), log_R3=_log(L["O3_5007"] / hb), log_R23=_log((o3 + o2) / hb),
            log_Ne3O2=_log(L["Ne3_3869"] / o2), log_HaHb=_log(L["Ha"] / hb),
            log_sfr_ha=_log(L["Ha"]) - C.HA_SFR_LOGC,
        )
    return out


def icf_c(logU, coeffs, urange=None):
    """log ICF(C) = polyval(coeffs, log U), log U clipped to the calibration range urange (no extrapolation of the
    polynomial); coeffs None -> 0 (ICF = 1)."""
    lu = np.asarray(logU, float)
    if coeffs is None:
        return np.zeros_like(lu)
    return np.polyval(coeffs, np.clip(lu, *urange) if urange is not None else lu)


# ─────────────────────────────────────────────────────────────────────────────
# calibrations on the grid itself: the nodes test, ICF(C)(log U), the low-Z BPASS Halpha calibration
# ─────────────────────────────────────────────────────────────────────────────

def grid_nodes_test(grid, max_age_myr=10.0, zmin=1e-4, zmax=0.014):
    """Every grid node (age <= max_age_myr, zmin <= Z <= zmax) as a single particle through the whole chain.

    Returns one row per node: the measurements, the grid's input O/H (gas and total), C/O, N/O and log U.
    """
    gf = grid.grid_filename
    with h5py.File(gf, "r") as f:
        ages, zs = f["axes/ages"][:], f["axes/metallicities"][:]
    A, Z = np.meshgrid(ages[ages <= max_age_myr * 1e6], zs[(zs >= zmin) & (zs <= zmax)], indexing="ij")
    A, Z = A.ravel(), Z.ravel()
    Lp = particle_lines(grid, np.full(len(A), 1e5), A / 1e6, np.log10(Z))
    d = pd.DataFrame(diagnostics({k: Lp[:, j] for j, k in enumerate(LINES)}))
    d.insert(0, "logZ", np.log10(Z)); d.insert(0, "age_myr", A / 1e6)
    d["logU"] = grid_logU(gf)(np.log10(A), np.log10(Z))
    for which in ("gas", "total"):
        p = grid_pattern(gf, which=which)
        d[f"oh12_in_{which}"] = np.interp(d.logZ, p["logZ"], p["oh12"])
    pat = grid_pattern(gf)   # the C/O, N/O of the LINE_GRID_OH pattern (the ones the C/N rescaling uses)
    d["logCO_in"] = np.interp(d.logZ, pat["logZ"], pat["logCO"]); d["logNO_in"] = np.interp(d.logZ, pat["logZ"], pat["logNO"])
    return d


def calibrate_icf_c(nodes, deg=2):
    """Grid-calibrated ICF(C)(log U) in the manner of Berg+19: log [(C/O)_in / (C2+/O2+)_lines] vs log U."""
    if C.LINE_ICF_C_COEFFS is not None:
        return list(map(float, C.LINE_ICF_C_COEFFS)), "config", (list(C.LINE_ICF_C_URANGE) if C.LINE_ICF_C_URANGE else None)
    ok = np.isfinite(nodes.logU) & np.isfinite(nodes.logCO_icf1)
    c = np.polyfit(nodes.logU[ok], (nodes.logCO_in - nodes.logCO_icf1)[ok], deg)
    return [float(v) for v in c], "grid", [float(nodes.logU[ok].min()), float(nodes.logU[ok].max())]


def ha_calibration(grid, Z=None, age_myr=None, n=2000):
    """log [L(Ha) / SFR] [erg/s per Msun/yr] of a constant SFR on the grid at metallicity Z over age_myr."""
    Z = Z or C.HA_SFR_LOWZ_Z; age_myr = age_myr or C.HA_SFR_LOWZ_AGE_MYR
    ages = (np.arange(n) + 0.5) * age_myr / n
    Lp = particle_lines(grid, np.full(n, 1e5), ages, np.full(n, np.log10(Z)))
    sfr = n * 1e5 / (age_myr * 1e6)
    return float(np.log10(Lp[:, list(LINES).index("Ha")].sum() / sfr))


# ─────────────────────────────────────────────────────────────────────────────
# stage lines
# ─────────────────────────────────────────────────────────────────────────────

def build_snapshot(grid, pat, logU_fn, meta, g, sim, nthreads=1):
    t0 = time.time()
    gid, age, mass, met = g["galaxy_id"][:], g["age_myr"][:], g["mass"][:], g["met"][:]
    at = dict(g.attrs)
    nums = particle_numbers(met)
    lz = grid_metallicity(nums, _log(met[:, 0]), pat)
    Lp = particle_lines(grid, mass, age, lz, nthreads=nthreads)
    if C.LINE_RESCALE_CN and len(mass):
        fC, fN = cn_factors(nums, lz, pat)
        for j, k in enumerate(LINES):
            if ELEMENT[k] == "C":
                Lp[:, j] *= fC
            elif ELEMENT[k] == "N":
                Lp[:, j] *= fN
    ug, inv = np.unique(gid, return_inverse=True)
    bc = lambda w: np.bincount(inv, weights=w, minlength=len(ug))  # noqa: E731
    L = {k: bc(Lp[:, j]) for j, k in enumerate(LINES)}
    df = pd.DataFrame({"sim": sim, "run": C.SIMS[sim], "snap": int(at["snap"]), "z_target": int(at["z_target"]),
                       "z": float(at["z"]), "galaxy_id": ug,
                       "n_line_particles": np.bincount(inv, minlength=len(ug)),
                       "n_young10_line": bc((age < C.T_YOUNG_MYR).astype(float)).astype(int)})
    for k, v in L.items():
        df[f"logL_{k}"] = _log(v)
    for k, v in diagnostics(L).items():
        df[k] = v
    df["log_sfr_ha_bpass"] = df["logL_Ha"] - meta["ha_logc_bpass"]
    # the truth the lines should recover: Hbeta-weighted number ratios and log U of the same particles
    w = Lp[:, list(LINES).index("Hb")]
    with np.errstate(all="ignore"):
        S = {e: bc(w * nums[e]) for e in ("H", "C", "N", "O")}
        df["oh12_hb"] = 12 + _log(S["O"] / S["H"]); df["logCO_hb"] = _log(S["C"] / S["O"]); df["logNO_hb"] = _log(S["N"] / S["O"])
        W = bc(w)
        df["logZgrid_hb"] = _log(bc(w * 10 ** lz) / W)
        lu = logU_fn(np.log10(np.clip(age, 1e-3, None) * 1e6), lz)
        df["logU_hb"] = bc(w * lu) / W
        # the spread of the emitting gas in O/H: the Te method reads a luminosity-weighted mixture (LINES.md)
        oh_p = 12 + _log(nums["O"] / nums["H"]); okp = np.isfinite(oh_p)
        m1 = bc(np.where(okp, w * oh_p, 0)) / W; m2 = bc(np.where(okp, w * oh_p ** 2, 0)) / W
        df["oh12_hb_std"] = np.sqrt(np.clip(m2 - m1 ** 2, 0, None))
    df["logCO_icfU"] = df["logCO_icf1"] + icf_c(df["logU_hb"].to_numpy(), meta["icf_c_coeffs"], meta.get("icf_c_logU_range"))
    print(f"  [{sim} {int(at['snap']):03d}] {len(mass)} particles, {len(ug)} galaxies, {time.time() - t0:.0f} s", flush=True)
    return df


def grid_products(grid):
    """The grid-level calibrations, once per run: nodes test, ICF(C)(log U), the low-Z BPASS Halpha constant."""
    ver = check_grid_oh(grid.grid_filename)
    nodes = grid_nodes_test(grid)
    coeffs, src, urange = calibrate_icf_c(nodes)
    nodes["logCO_icfU"] = nodes["logCO_icf1"] + icf_c(nodes["logU"].to_numpy(), coeffs, urange)
    meta = dict(grid=C.LINE_GRID, grid_synthesizer_version=ver, line_grid_oh=C.LINE_GRID_OH, z_match=C.LINE_Z_MATCH,
                rescale_cn=C.LINE_RESCALE_CN, t2=C.LINE_T2, age_max_myr=C.LINE_AGE_MAX_MYR,
                ha_logc=C.HA_SFR_LOGC, ha_logc_bpass=ha_calibration(grid), ha_lowz_Z=C.HA_SFR_LOWZ_Z,
                ha_lowz_age_myr=C.HA_SFR_LOWZ_AGE_MYR, icf_c_coeffs=coeffs, icf_c_source=src, icf_c_logU_range=urange, icf_n=C.LINE_ICF_N)
    nodes.to_csv(os.path.join(C.combined_dir(), "omega_lines_gridtest.csv"), index=False)
    print(f"  grid {C.LINE_GRID} (Synthesizer {ver}): log L(Ha)/SFR at Z={C.HA_SFR_LOWZ_Z} = {meta['ha_logc_bpass']:.3f}; "
          f"log ICF(C) = polyval({np.round(coeffs, 4).tolist()}, log U) [{src}, log U clipped to {urange}]", flush=True)
    return meta


def build(sim, nthreads=1, grid=None, meta=None):
    src = os.path.join(C.out_dir(sim), "omega_stars.h5")
    if not os.path.exists(src):
        raise FileNotFoundError(f"{src}: run build_catalogue --stages stars first (pd39)")
    grid = grid or load_grid()
    meta = meta or grid_products(grid)
    pat = grid_pattern(grid.grid_filename)
    logU_fn = grid_logU(grid.grid_filename)
    with h5py.File(src, "r") as f:
        df = pd.concat([build_snapshot(grid, pat, logU_fn, meta, f[k], sim, nthreads) for k in sorted(f)], ignore_index=True)
    base = os.path.join(C.out_dir(sim), "omega_lines")
    df.to_csv(base + ".csv", index=False)
    try:
        df.to_parquet(base + ".parquet", index=False)
    except Exception:
        pass
    with open(meta_path(sim), "w") as f:
        json.dump(meta, f, indent=1)
    print("  ->", base + ".csv", "+ omega_lines_meta.json", flush=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# stage figures (pd39: needs analyse / simbanator)
# ─────────────────────────────────────────────────────────────────────────────

_opt = lambda o: o["NO_method_eff"].eq("optical")  # noqa: E731
_uv = lambda o: o["NO_method_eff"].eq("uv")  # noqa: E731
# (SIMBA x, SIMBA y, OMEGA x, OMEGA y, options)
LINE_PLANES = [
    ("log_mstar", "log_sfr_ha", "logMstar", "logSFR", dict(label="SFR_Ha_KE12-logMstar", title="KE12")),
    ("log_mstar", "log_sfr_ha_bpass", "logMstar", "logSFR", dict(label="SFR_Ha_BPASS-logMstar", title="BPASS low Z")),
    ("log_mstar", "oh12_te", "logMstar", "OH12", dict(label="OH12_Te-logMstar")),
    ("oh12_te", "logCO_icf1", "OH12", "logCO", dict(label="CO_icf1-OH12", title="ICF = 1")),
    ("oh12_te", "logCO_icfU", "OH12", "logCO", dict(label="CO_icfU-OH12", title="ICF(log U)")),
    ("oh12_te", "logNO_opt", "OH12", "logNO", dict(label="NO_opt-OH12", mask=_opt, title="[N II]/[O II]")),
    ("oh12_te", "logNO_uv", "OH12", "logNO", dict(label="NO_uv-OH12", mask=_uv, title="N III] + N IV]")),
    ("log_O32", "log_R3", "logO32", "logR3", dict(label="R3-O32")),
    ("log_mstar", "te4_o3", "logMstar", "Te", dict(label="Te-logMstar")),
    ("log_mstar", "logU_hb", "logMstar", "logU", dict(label="logU-logMstar")),
]
LINE_LABEL = {"log_sfr_ha": r"$\log {\rm SFR(H\alpha)}\ [M_\odot\,{\rm yr^{-1}}]$",
              "log_sfr_ha_bpass": r"$\log {\rm SFR(H\alpha)}\ [M_\odot\,{\rm yr^{-1}}]$",
              "oh12_te": r"$12+\log({\rm O/H})_{T_e}$",
              "logCO_icf1": r"$\log({\rm C/O})$", "logCO_icfU": r"$\log({\rm C/O})$",
              "logNO_opt": r"$\log({\rm N/O})$", "logNO_uv": r"$\log({\rm N/O})$",
              "log_O32": r"$\log\,[{\rm O\,III}]5007/[{\rm O\,II}]3727$",
              "log_R3": r"$\log\,[{\rm O\,III}]5007/{\rm H}\beta$", "te4_o3": r"$T_e({\rm O^{2+}})\ [10^4\,{\rm K}]$",
              "logU_hb": r"$\log U$"}
# (line quantity, its truth, label of the offset)
BIAS = [("log_sfr_ha", "log_sfr10", r"$\log{\rm SFR(H\alpha)_{KE12}} - \log{\rm SFR_{10}}$"),
        ("log_sfr_ha_bpass", "log_sfr10", r"$\log{\rm SFR(H\alpha)_{BPASS}} - \log{\rm SFR_{10}}$"),
        ("oh12_te", "oh12_hb", r"$\Delta\,12+\log({\rm O/H})_{T_e}$"),
        ("oh12_te", "oh12_hb_std", r"$\Delta\,12+\log({\rm O/H})_{T_e}$"),   # vs the O/H spread: mixing bias
        ("logCO_icf1", "logCO_hb", r"$\Delta\log({\rm C/O})$, ICF = 1"),
        ("logCO_icfU", "logCO_hb", r"$\Delta\log({\rm C/O})$, ICF($\log U$)"),
        ("logNO_opt", "logNO_hb", r"$\Delta\log({\rm N/O})$, [N II]/[O II]"),
        ("logNO_uv", "logNO_hb", r"$\Delta\log({\rm N/O})$, N III] + N IV]")]
TRUTH_OF = {"oh12_hb_std": "oh12_hb"}   # the offset of that panel is against the O/H truth, x is the spread


def load(sim):
    """The high-z catalogue (analyse.load) with the line columns merged on (z_target, galaxy_id)."""
    from omega_feasibility import analyse as an
    h = an.load(sim)["highz"]
    li = an._read(os.path.join(C.out_dir(sim), "omega_lines"))
    if h is None or li is None:
        return None
    keep = [c for c in li.columns if c not in ("sim", "run", "snap", "z")]
    return h.merge(li[keep], on=["z_target", "galaxy_id"], how="left")


def load_meta():
    for s in C.SIMS:
        if os.path.exists(meta_path(s)):
            with open(meta_path(s)) as f:
                return json.load(f)
    return {}


def load_obs(meta=None):
    """analyse.load_obs + O32, R3, Te(4363), log U of the OMEGA table (logs, with their errors), the O32 lower
    limits, and the N/O method of each galaxy (NO_method column; blank -> by redshift, NO_METHOD_ZSPLIT)."""
    from omega_feasibility import analyse as an
    o = an.load_obs()
    if not os.path.exists(C.OBS_CSV) or not len(o):
        return o
    raw = pd.read_csv(C.OBS_CSV)
    num = lambda c: pd.to_numeric(raw[c], errors="coerce").to_numpy(float) if c in raw else np.full(len(raw), np.nan)  # noqa: E731
    for ours, col, lg in (("logO32", "O32", True), ("logR3", "R3", True), ("Te", "Te_4363_1e4K", False), ("logU", "logU", False)):
        v, ep, em = num(col), num(f"{col}_errp"), num(f"{col}_errm")
        if lg:
            o[ours] = _log(v); o[f"{ours}_errp"] = _log(v + ep) - _log(v); o[f"{ours}_errm"] = _log(v) - _log(v - em)
        else:
            o[ours] = v; o[f"{ours}_errp"] = ep; o[f"{ours}_errm"] = em
    o["logO32_lower"] = raw["O32_limit"].astype(str).str.strip().eq(">").to_numpy() if "O32_limit" in raw else False
    meth = (raw["NO_method"].astype(str).str.strip().str.lower() if "NO_method" in raw else pd.Series([""] * len(raw)))
    meth = meth.where(meth.isin(["optical", "uv"]), "")
    o["NO_method"] = meth.to_numpy()
    o["NO_method_eff"] = np.where(meth != "", meth, np.where(o["z"] < C.NO_METHOD_ZSPLIT, "optical", "uv"))
    if C.OBS_CO_APPLY_ICF and meta and meta.get("icf_c_coeffs") is not None:
        ok = np.isfinite(o["logU"])
        o.loc[ok, "logCO"] = o.loc[ok, "logCO"] + icf_c(o.loc[ok, "logU"].to_numpy(), meta["icf_c_coeffs"], meta.get("icf_c_logU_range"))
    return o


def compute():
    from omega_feasibility import analyse as an
    H = {s: h for s in C.SIMS if (h := load(s)) is not None}
    meta = load_meta()
    obs = load_obs(meta)
    print(f"boxes with lines: {list(H)}; grid {meta.get('grid')} (Synthesizer {meta.get('grid_synthesizer_version')}), "
          f"BPASS low-Z Ha constant {meta.get('ha_logc_bpass')}")
    ov = an.overlap(H, obs, planes=LINE_PLANES) if len(obs) and H else pd.DataFrame()
    summ = pd.DataFrame()
    if len(ov):
        g = ov.groupby(["sim", "plane"])
        summ = pd.DataFrame({"n_points": g.inside.apply(lambda v: int(v.notna().sum())),
                             "n_inside": g.inside.apply(lambda v: int((v == True).sum())),  # noqa: E712
                             "n_limits": g.limit.apply(lambda v: int((v != "").sum())),
                             "n_inside_detections": g.apply(lambda d: int(((d.inside == True) & (d.limit == "")).sum())),  # noqa: E712
                             "median_offset_obs_minus_simba": g.offset_y.median()}).reset_index()
    brows = []
    for s, h in H.items():
        for zt in C.HIGHZ_SNAPS:
            g = h[(h.z_target == zt) & h.sf_central & h.resolved]
            for q, t, _ in BIAS:
                if t in TRUTH_OF:
                    continue
                d = (g[q] - g[t]).to_numpy(float); d = d[np.isfinite(d)]
                p = np.percentile(d, [16, 50, 84]) if len(d) else np.full(3, np.nan)
                brows.append(dict(sim=s, run=C.SIMS[s], zt=zt, quantity=q, truth=t, n=len(d),
                                  p16=p[0], median=p[1], p84=p[2]))
    gt = os.path.join(C.combined_dir(), "omega_lines_gridtest.csv")
    nodes = pd.read_csv(gt) if os.path.exists(gt) else pd.DataFrame()
    return dict(H=H, obs=obs, ov=ov, summ=summ, bias=pd.DataFrame(brows), meta=meta, nodes=nodes)


def node_summary(nodes):
    """The measurements on the grid's own nodes (single age, single Z): medians and ranges of line - input."""
    if not len(nodes):
        return pd.DataFrame()
    rows = []
    for q, t in (("oh12_te", "oh12_in_gas"), ("oh12_te", "oh12_in_total"), ("logCO_icf1", "logCO_in"),
                 ("logCO_icfU", "logCO_in"), ("logNO_opt", "logNO_in"), ("logNO_uv", "logNO_in")):
        d = (nodes[q] - nodes[t]).to_numpy(float); d = d[np.isfinite(d)]
        rows.append(dict(quantity=q, truth=t, n_nodes=len(d), min=d.min() if len(d) else np.nan,
                         median=np.median(d) if len(d) else np.nan, max=d.max() if len(d) else np.nan))
    return pd.DataFrame(rows)


def write_outputs(R):
    from omega_feasibility import analyse as an
    out = C.combined_dir()
    ns = node_summary(R["nodes"])
    numbers = dict(meta=R["meta"], overlap_summary=R["summ"].to_dict("records"), overlap_points=R["ov"].to_dict("records"),
                   bias=R["bias"].to_dict("records"), grid_nodes=ns.to_dict("records"),
                   obs_no_method=R["obs"][["id", "z", "NO_method", "NO_method_eff"]].to_dict("records") if len(R["obs"]) else [])
    with open(os.path.join(out, "lines_numbers.json"), "w") as f:
        json.dump(numbers, f, indent=1, default=lambda v: None if (isinstance(v, float) and not np.isfinite(v)) else
                  (v.item() if hasattr(v, "item") else str(v)))
    m = R["meta"]
    md = ["# OMEGA feasibility: line-based quantities (Synthesizer)", "",
          f"grid `{m.get('grid')}` (Synthesizer {m.get('grid_synthesizer_version')}), LINE_GRID_OH = {m.get('line_grid_oh')}; "
          f"Halpha: KE12 log C = {m.get('ha_logc')}, BPASS low Z (Z = {m.get('ha_lowz_Z')}, {m.get('ha_lowz_age_myr')} Myr) "
          f"log C = {m.get('ha_logc_bpass')}; log ICF(C) = polyval({m.get('icf_c_coeffs')}, log U) [{m.get('icf_c_source')}; "
          f"log U clipped to {m.get('icf_c_logU_range')}]",
          "", "## The chain on the grid's own nodes (line minus input)", an._md(ns.round(3)) if len(ns) else "(none)",
          "", "## Overlap in line quantities (resolved analogues, 95 % KDE; limits censored, no offsets for limits)",
          an._md(R["summ"]) if len(R["summ"]) else "(none)",
          "", "## Line minus truth (resolved star-forming centrals; 16 / 50 / 84 %)", an._md(R["bias"].round(3))]
    with open(os.path.join(out, "lines_tables.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("->", os.path.join(out, "lines_numbers.json"), "+ lines_tables.md")
    return "\n".join(md)


def fig_lines(H, obs, outdir):
    from omega_feasibility import analyse as an
    return an.fig_overlap(H, obs, outdir, planes=LINE_PLANES, name="omega_e_lines", labels=LINE_LABEL, ncols=5)


def fig_bias(H, outdir):
    """Line minus truth vs the truth, per box (resolved star-forming centrals of the three snapshots); the fourth
    panel is the O/H offset against the Hbeta-weighted O/H spread of the emitting particles (the mixing bias)."""
    import matplotlib.pyplot as plt
    from omega_feasibility import analyse as an
    from simbanator.plotting.figures import PAPER_RC, save_figure
    xlab = {"log_sfr10": r"$\log {\rm SFR_{10}}\ [M_\odot\,{\rm yr^{-1}}]$", "oh12_hb": r"$12+\log({\rm O/H})$ (true)",
            "oh12_hb_std": r"$\sigma[12+\log({\rm O/H})]$ (emitting gas)",
            "logCO_hb": r"$\log({\rm C/O})$ (true)", "logNO_hb": r"$\log({\rm N/O})$ (true)"}
    with plt.rc_context(PAPER_RC):
        fig, axs = plt.subplots(2, 4, figsize=(26, 12))
        for ax, (q, t, lab) in zip(axs.ravel(), BIAS):
            for sim, h in H.items():
                g = h[h.sf_central & h.resolved]
                x, d = g[t].to_numpy(float), (g[q] - g[TRUTH_OF.get(t, t)]).to_numpy(float)
                ok = np.isfinite(x) & np.isfinite(d)
                ax.scatter(x[ok], d[ok], s=14, color=an.COL[sim], marker=an.MRK[sim], alpha=0.5, lw=0, label=C.SIMS[sim])
                if ok.sum() >= 10:
                    e = np.quantile(x[ok], np.linspace(0, 1, 7))
                    b = np.clip(np.digitize(x[ok], e[1:-1]), 0, 5)
                    m = [np.median(d[ok][b == i]) if (b == i).sum() >= 3 else np.nan for i in range(6)]
                    ax.plot([np.median(x[ok][b == i]) for i in range(6)], m, color=an.COL[sim], lw=2.5, ls=an.LS[sim])
            ax.axhline(0, color=an.INK, lw=1)
            ax.set_xlabel(xlab[t]); ax.set_ylabel(lab)
        axs[0, 0].legend(loc="best", frameon=False, markerscale=2.5)
        fig.tight_layout()
        return save_figure(fig, "omega_f_line_bias", os.path.join(outdir, "figures"))


def make_figures(R):
    out = C.combined_dir()
    fig_lines(R["H"], R["obs"], out)
    fig_bias(R["H"], out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["lines", "figures"], required=True)
    ap.add_argument("--sims", nargs="+", default=list(C.SIMS))
    ap.add_argument("--nthreads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = ap.parse_args(argv)
    if a.stage == "lines":
        grid = load_grid()
        meta = grid_products(grid)
        for s in a.sims:
            print(f"== {s} ({C.SIMS[s]})", flush=True)
            build(s, a.nthreads, grid=grid, meta=meta)
    else:
        R = compute()
        print(write_outputs(R))
        make_figures(R)


if __name__ == "__main__":
    main()
