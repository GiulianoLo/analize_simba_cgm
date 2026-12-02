"""OMEGA feasibility: the Synthesizer spectra of the z~8/7/6 analogues, and what an observer measures off them.

lines.py gives the line luminosities. This module builds the whole intrinsic spectrum of each galaxy and measures it
the way a NIRSpec observer would. Method and caveats: LINES.md, "The spectra".

  1. spectra (Synthesizer env): input = every star particle (omega_stars_all.h5, build_catalogue --stages allstars).
     Per galaxy:
       - stellar continuum = grid "transmitted", nebular continuum = grid "nebular_continuum" (all stars, fesc = 0);
       - lines = every grid line in SPEC_LAM_RANGE, from the particles younger than LINE_AGE_MAX_MYR, the C and N lines
         rescaled to the particle's own C/O and N/O (exactly as lines.py, so the line luminosities are identical).
     Lines are stored apart from the continuum. They are added back as Gaussians (SPEC_SIGMA_KMS + resolution R)
     whenever a spectrum is drawn.
     Measurements of every galaxy: M_UV, beta, EW0 of the strong lines, xi_ion, the Balmer jump, the nebular-continuum
     fraction, and the [OIII]4363 / [NII]6584 blending at SPEC_R_BLEND.
     -> output/<sim>/omega_feasibility/omega_spectra.h5 (arrays of the SPEC_STORE galaxies), omega_spectra.csv
  2. figures (pd39): the stacked rest-frame spectra, the observed-frame spectra of each OMEGA galaxy's analogues,
     the measured quantities against M* and M_UV
     -> output/omega_feasibility/{spectra_numbers.json, spectra_tables.md,
        figures/omega_g_spectra, omega_h_analogue_spectra, omega_i_spec_quantities}

    python -m omega_feasibility.spectra --stage spectra --sims cis25 cis100      # Synthesizer env
    python -m omega_feasibility.spectra --stage figures                          # pd39
"""
import argparse
import json
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omega_feasibility import config as C  # noqa: E402  (config has no simbanator import)
from omega_feasibility import lines as LN  # noqa: E402  (lines imports synthesizer lazily)

C_AA = 2.99792458e18     # speed of light [Angstrom / s]
C_KMS = 2.99792458e5
PC_CM = 3.0856775814913673e18
LYA = 1215.67
LYA_ID = "H 1 1215.67A"
CASE_B_HA = 1.36e-12     # erg per ionising photon in Halpha (case B, 10^4 K; Leitherer & Heckman 1995)
SIMBA_COSMO = dict(H0=68.0, Om0=0.3, Ob0=0.048)   # the catalogue's simulation_attributes (build_catalogue.sim_cosmology)

# rest-frame equivalent widths: name -> the grid lines summed
EW_LINES = {
    "Ha": ["H 1 6562.80A"], "Hb": ["H 1 4861.32A"], "O3_5007": ["O 3 5006.84A"],
    "O3Hb": ["O 3 4958.91A", "O 3 5006.84A", "H 1 4861.32A"], "O3_4363": ["O 3 4363.21A"],
    "O2_3727": ["O 2 3726.03A", "O 2 3728.81A"], "C3_1908": ["C 3 1906.68A", "C 3 1908.73A"],
    "He2_1640": ["He 2 1640.41A"],
}
EW_HALF = 50.0           # Angstrom: the continuum under a line = median continuum L_lambda within +-EW_HALF
# blending: the faint auroral / [NII] line and what lies within +-1 FWHM of it at resolution R
BLEND = {"O3_4363": "O 3 4363.21A", "N2_6584": "N 2 6583.45A"}
# Calzetti et al. (1994) UV windows for beta (Angstrom)
BETA_WINDOWS = [(1268, 1284), (1309, 1316), (1342, 1371), (1407, 1515), (1562, 1583), (1677, 1740),
                (1760, 1833), (1866, 1890), (1930, 1950), (2400, 2580)]
UV_WINDOW = (1450.0, 1550.0)
BJ_BLUE, BJ_RED = (3500.0, 3640.0), (3700.0, 3800.0)   # Balmer jump: <L_nu> of the continuum, either side of 3646


def spec_path(sim):
    return os.path.join(C.out_dir(sim), "omega_spectra.h5")


def meas_path(sim):
    return os.path.join(C.out_dir(sim), "omega_spectra.csv")


# ─────────────────────────────────────────────────────────────────────────────
# pure numpy: measurements and rendering (both stages)
# ─────────────────────────────────────────────────────────────────────────────

def lnu_to_llam(lam, lnu):
    return lnu * C_AA / lam ** 2


def _win(lam, lo, hi):
    return (lam >= lo) & (lam <= hi)


def fwhm_aa(lam0, R, sigma_kms=None):
    """FWHM [Angstrom] of a line at lam0: instrument resolution R in quadrature with the intrinsic dispersion."""
    s = C.SPEC_SIGMA_KMS if sigma_kms is None else sigma_kms
    return lam0 * np.sqrt((1.0 / R) ** 2 + (2.3548 * s / C_KMS) ** 2)


def blend_ratio(line_lam, L, target, R, line_ids):
    """Flux of the other lines inside +-1 FWHM of the target line over the target's own flux there (Gaussians)."""
    from scipy.special import erf
    i = line_ids.index(target)
    lo, hi = line_lam[i] - fwhm_aa(line_lam[i], R), line_lam[i] + fwhm_aa(line_lam[i], R)
    sig = fwhm_aa(line_lam, R) / 2.3548
    frac = 0.5 * (erf((hi - line_lam) / (np.sqrt(2) * sig)) - erf((lo - line_lam) / (np.sqrt(2) * sig)))
    w = L * frac
    return float((w.sum() - w[i]) / w[i]) if w[i] > 0 else np.nan


def measure(lam, ls, ln, line_lam, L, line_ids):
    """One galaxy: lam [A], stellar / nebular continuum L_nu [erg/s/Hz], line luminosities L [erg/s] -> dict."""
    cont = ls + ln
    cl = lnu_to_llam(lam, cont)
    out = {}
    with np.errstate(all="ignore"):
        uv = _win(lam, *UV_WINDOW)
        l1500 = cont[uv].mean()
        out["log_lnu1500"] = np.log10(l1500) if l1500 > 0 else np.nan
        out["muv"] = -2.5 * np.log10(l1500 / (4 * np.pi * (10 * PC_CM) ** 2)) - 48.60 if l1500 > 0 else np.nan
        bw = np.zeros(lam.size, bool)
        for lo, hi in BETA_WINDOWS:
            bw |= _win(lam, lo, hi)
        bw &= cl > 0
        out["beta"] = float(np.polyfit(np.log10(lam[bw]), np.log10(cl[bw]), 1)[0]) if bw.sum() > 10 else np.nan
        idx = {k: i for i, k in enumerate(line_ids)}
        for name, ids in EW_LINES.items():
            ew = 0.0
            for lid in ids:
                c0 = np.median(cl[_win(lam, line_lam[idx[lid]] - EW_HALF, line_lam[idx[lid]] + EW_HALF)])
                ew += L[idx[lid]] / c0 if c0 > 0 else np.nan
            out[f"ew_{name}"] = ew
            out[f"log_ew_{name}"] = np.log10(ew) if ew > 0 else np.nan
        lha = L[idx["H 1 6562.80A"]]
        out["log_xi_ion"] = np.log10(lha / CASE_B_HA) - np.log10(l1500) if (lha > 0 and l1500 > 0) else np.nan
        b, r = cont[_win(lam, *BJ_BLUE)].mean(), cont[_win(lam, *BJ_RED)].mean()
        out["log_bj"] = np.log10(b / r) if (b > 0 and r > 0) else np.nan
        out["f_neb_1500"] = ln[uv].sum() / cont[uv].sum() if cont[uv].sum() > 0 else np.nan
        w5 = _win(lam, 4950.0, 5050.0)
        out["f_neb_5000"] = ln[w5].sum() / cont[w5].sum() if cont[w5].sum() > 0 else np.nan
        for name, lid in BLEND.items():
            for R in C.SPEC_R_BLEND:
                out[f"blend_{name}_R{int(R)}"] = blend_ratio(line_lam, L, lid, R, line_ids)
    return out


def render(lam_out, lam, lnu, line_lam, L, R, sigma_kms=None, igm=True, line_ids=None):
    """Rest-frame L_lambda [erg/s/A] on lam_out of n galaxies at resolution R -> (continuum, lines), each (n, len(lam_out)).

    lnu (n, nlam) continuum L_nu on lam; L (n, nlines) line luminosities. The continuum is smoothed with a Gaussian of
    FWHM lam / R (on a uniform ln(lambda) grid); each line is a Gaussian of fwhm_aa(lam_j, R, sigma_kms). igm: no flux
    blueward of Lyalpha, no Lyalpha line (the z > 6 IGM)."""
    from scipy.ndimage import gaussian_filter1d
    lnu, L = np.atleast_2d(lnu).astype(float), np.atleast_2d(L).astype(float)   # stored float32: L_lambda overflows it
    step = np.min(np.diff(np.log(lam)))
    u = np.arange(np.log(lam[0]), np.log(lam[-1]), step)
    cl = lnu_to_llam(lam, lnu)
    cu = np.vstack([np.interp(u, np.log(lam), c) for c in cl])
    cu = gaussian_filter1d(cu, (1.0 / (2.3548 * R)) / step, axis=1, mode="nearest")
    cont = np.vstack([np.interp(np.log(lam_out), u, c) for c in cu])
    keep = (line_lam > lam_out[0] - 50) & (line_lam < lam_out[-1] + 50)
    if igm and line_ids is not None:
        keep &= np.array([i != LYA_ID for i in line_ids])
    sig = fwhm_aa(line_lam[keep], R, sigma_kms) / 2.3548
    P = np.exp(-0.5 * ((lam_out[None, :] - line_lam[keep, None]) / sig[:, None]) ** 2) / (np.sqrt(2 * np.pi) * sig[:, None])
    lines = L[:, keep] @ P
    if igm:
        cont[:, lam_out < LYA] = 0.0; lines[:, lam_out < LYA] = 0.0
    return cont, lines


def calzetti_k(lam_aa):
    """Calzetti et al. (2000) k(lambda), R_V = 4.05 (extrapolated linearly in 1/lambda below 0.12 um)."""
    x = np.asarray(lam_aa, float) / 1e4
    k = np.where(x >= 0.63, 2.659 * (-1.857 + 1.040 / x) + 4.05,
                 2.659 * (-2.156 + 1.509 / x - 0.198 / x ** 2 + 0.011 / x ** 3) + 4.05)
    return np.clip(k, 0, None)


# ─────────────────────────────────────────────────────────────────────────────
# stage spectra (Synthesizer env)
# ─────────────────────────────────────────────────────────────────────────────

def load_spec_grid():
    from synthesizer.grid import Grid
    from unyt import angstrom
    lo, hi = C.SPEC_LAM_RANGE
    kw = {"grid_dir": C.LINE_GRID_DIR} if C.LINE_GRID_DIR else {}
    return Grid(C.LINE_GRID, lam_lims=(lo * angstrom, hi * angstrom), **kw)


def _bool(v):
    v = pd.Series(v)
    return v.to_numpy(bool) if v.dtype == bool else v.astype(str).str.strip().str.lower().isin(["true", "1"]).to_numpy()


def store_pairs(sim):
    """(z_target, galaxy_id) whose arrays are stored: resolved star-forming centrals + forward-matched analogues."""
    if C.SPEC_STORE == "all":
        return None
    d = C.out_dir(sim)
    h = pd.read_csv(os.path.join(d, "omega_highz.csv"), usecols=["z_target", "galaxy_id", "central", "sfr", "resolved"],
                    low_memory=False)
    sel = _bool(h.central) & (pd.to_numeric(h.sfr, errors="coerce") > 0).to_numpy() & _bool(h.resolved)
    pairs = set(zip(h.z_target[sel].astype(int), h.galaxy_id[sel].astype(int)))
    mp = os.path.join(d, "omega_matches.csv")
    if os.path.exists(mp):
        m = pd.read_csv(mp, usecols=["zt", "galaxy_id"])
        pairs |= set(zip(m.zt.astype(int), m.galaxy_id.astype(int)))
    return pairs


def build_snapshot(grid, pat, line_ids, line_lam, g, sim, pairs, nthreads=1):
    from unyt import Msun, yr
    from synthesizer.particle import Stars
    from synthesizer.emission_models import NebularContinuumEmission, TransmittedEmission
    t0 = time.time()
    at = dict(g.attrs); zt = int(at["z_target"])
    gid, age, mass, met = g["galaxy_id"][:], g["age_myr"][:].astype(float), g["mass"][:].astype(float), g["met"][:]
    nums = LN.particle_numbers(met)
    lz = LN.grid_metallicity(nums, LN._log(met[:, 0]), pat)
    fC, fN = LN.cn_factors(nums, lz, pat)
    el = np.array([LN.line_element(i) for i in line_ids])
    m_tr, m_nc = TransmittedEmission(grid=grid, fesc=0.0), NebularContinuumEmission(grid=grid)
    lam = np.asarray(grid.lam, float)
    order = np.argsort(gid, kind="stable")
    ug, first = np.unique(gid[order], return_index=True)
    bounds = np.r_[first, len(order)]
    rows, keep_ids, S, N, LL = [], [], [], [], []
    young = age < C.LINE_AGE_MAX_MYR
    for k, gal in enumerate(ug):
        ii = order[bounds[k]:bounds[k + 1]]
        st = Stars(initial_masses=mass[ii] * Msun, ages=np.clip(age[ii], 1e-3, None) * 1e6 * yr,
                   metallicities=10 ** lz[ii], fesc=0.0)
        st.get_spectra(m_tr, verbose=False, nthreads=nthreads); st.get_spectra(m_nc, verbose=False, nthreads=nthreads)
        ls = np.asarray(st.spectra[m_tr.label].lnu.to("erg/s/Hz"), float)
        ln = np.asarray(st.spectra[m_nc.label].lnu.to("erg/s/Hz"), float)
        jj = ii[young[ii]]
        L = np.zeros(len(line_ids))
        if len(jj):   # the young particles, three times: plain masses, x fC (C lines), x fN (N lines)
            for w, sel in ((1.0, ~np.isin(el, ["C", "N"])), (fC[jj], el == "C"), (fN[jj], el == "N")):
                if sel.any():
                    L[sel] = LN.particle_lines(grid, mass[jj] * w, age[jj], lz[jj], ids=np.asarray(line_ids)[sel],
                                               per_particle=False)
        r = dict(galaxy_id=int(gal), n_star_all=len(ii), n_star_young=len(jj),
                 log_mstar_star=np.log10(mass[ii].sum()), logL_Ha=LN._log(L[line_ids.index("H 1 6562.80A")]).item())
        r.update(measure(lam, ls, ln, line_lam, L, line_ids))
        rows.append(r)
        if pairs is None or (zt, int(gal)) in pairs:
            keep_ids.append(int(gal)); S.append(ls); N.append(ln); LL.append(L)
    df = pd.DataFrame(rows)
    df.insert(0, "z", float(at["z"])); df.insert(0, "z_target", zt); df.insert(0, "snap", int(at["snap"]))
    df.insert(0, "run", C.SIMS[sim]); df.insert(0, "sim", sim)
    arr = dict(galaxy_id=np.array(keep_ids, np.int64), cont_star=np.array(S, np.float32).reshape(-1, lam.size),
               cont_neb=np.array(N, np.float32).reshape(-1, lam.size), line_lum=np.array(LL, float).reshape(-1, len(line_ids)),
               attrs=dict(snap=int(at["snap"]), z_target=zt, z=float(at["z"])))
    print(f"  [{sim} {int(at['snap']):03d}] {len(ug)} galaxies measured, {len(keep_ids)} spectra stored, "
          f"{time.time() - t0:.0f} s", flush=True)
    return df, arr


def build(sim, nthreads=1, grid=None):
    src = os.path.join(C.out_dir(sim), "omega_stars_all.h5")
    if not os.path.exists(src):
        raise FileNotFoundError(f"{src}: run build_catalogue --stages allstars first (pd39)")
    grid = grid or load_spec_grid()
    pat = LN.grid_pattern(grid.grid_filename)
    lo, hi = C.SPEC_LAM_RANGE
    ids_all, lam_all = [str(i) for i in grid.available_lines], np.asarray(grid.line_lams, float)
    sel = (lam_all > lo) & (lam_all < hi)
    line_ids, line_lam = [i for i, s in zip(ids_all, sel) if s], lam_all[sel]
    miss = [i for v in EW_LINES.values() for i in v if i not in line_ids] + [i for i in BLEND.values() if i not in line_ids]
    if miss:
        raise ValueError(f"lines missing from the grid in {C.SPEC_LAM_RANGE}: {miss}")
    pairs = store_pairs(sim)
    dfs = []
    with h5py.File(src, "r") as f, h5py.File(spec_path(sim), "w") as o:
        o["lam"] = np.asarray(grid.lam, float); o["line_lam"] = line_lam
        o["line_ids"] = np.array(line_ids, dtype="S")
        o.attrs.update(grid=C.LINE_GRID, sigma_kms=C.SPEC_SIGMA_KMS, age_max_myr=C.LINE_AGE_MAX_MYR,
                       rescale_cn=C.LINE_RESCALE_CN, store=C.SPEC_STORE, units="lam [A]; cont_* L_nu [erg/s/Hz]; line_lum [erg/s]")
        for k in sorted(f):
            df, arr = build_snapshot(grid, pat, line_ids, line_lam, f[k], sim, pairs, nthreads)
            dfs.append(df)
            gg = o.create_group(k); gg.attrs.update(arr.pop("attrs"))
            for n, v in arr.items():
                gg.create_dataset(n, data=v, compression="gzip")
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(meas_path(sim), index=False)
    print("  ->", spec_path(sim), "+", meas_path(sim), flush=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# stage figures (pd39)
# ─────────────────────────────────────────────────────────────────────────────

def load(sim):
    """lines.load (the high-z catalogue + line columns) with the spectrum measurements merged on."""
    h = LN.load(sim)
    if h is None or not os.path.exists(meas_path(sim)):
        return None
    m = pd.read_csv(meas_path(sim))
    keep = [c for c in m.columns if c not in ("sim", "run", "snap", "z", "logL_Ha")]
    return h.merge(m[keep].rename(columns={"log_mstar_star": "log_mstar_spec"}), on=["z_target", "galaxy_id"], how="left")


def load_spectra(sim):
    """{zt: dict(galaxy_id, cont_star, cont_neb, line_lum, z)} + lam, line_lam, line_ids."""
    if not os.path.exists(spec_path(sim)):
        return None
    with h5py.File(spec_path(sim), "r") as f:
        out = dict(lam=f["lam"][:], line_lam=f["line_lam"][:], line_ids=[i.decode() for i in f["line_ids"][:]], snaps={})
        for k in f:
            if isinstance(f[k], h5py.Group):
                g = f[k]
                out["snaps"][int(g.attrs["z_target"])] = dict(z=float(g.attrs["z"]), **{n: g[n][:] for n in g})
    return out


def load_obs(meta=None):
    """lines.load_obs + MUV, AV of the OMEGA table; MUV_corr = MUV - A_1500 (Calzetti, SPEC_CONT_AV_FACTOR x AV)."""
    o = LN.load_obs(meta)
    if not os.path.exists(C.OBS_CSV) or not len(o):
        return o
    raw = pd.read_csv(C.OBS_CSV)
    num = lambda c: pd.to_numeric(raw[c], errors="coerce").to_numpy(float) if c in raw else np.full(len(raw), np.nan)  # noqa: E731
    o["MUV"], o["AV"] = num("MUV"), num("AV")
    a1500 = calzetti_k(1500.0) / 4.05 * C.SPEC_CONT_AV_FACTOR * np.nan_to_num(o["AV"].to_numpy(float))
    o["MUV_corr"] = o["MUV"] - a1500
    o["MUV_corr_errp"], o["MUV_corr_errm"] = num("MUV_errp"), num("MUV_errm")
    return o


def _matches(sim):
    p = os.path.join(C.out_dir(sim), "omega_matches.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def _sel(H, sim):
    h = H[sim]
    return h[h.sf_central & h.resolved]


def compute():
    from omega_feasibility import analyse as an
    H = {s: h for s in C.SIMS if (h := load(s)) is not None}
    SP = {s: sp for s in H if (sp := load_spectra(s)) is not None}
    meta = LN.load_meta()
    obs = load_obs(meta)
    print(f"boxes with spectra: {list(H)}")
    qs = ["muv", "beta", "log_ew_Ha", "log_ew_Hb", "log_ew_O3Hb", "log_ew_O3_4363", "log_ew_C3_1908", "log_xi_ion",
          "log_bj", "f_neb_1500", "f_neb_5000"] + [f"blend_{n}_R{int(R)}" for n in BLEND for R in C.SPEC_R_BLEND]
    rows, chk = [], []
    for s, h in H.items():
        for zt in C.HIGHZ_SNAPS:
            g = h[(h.z_target == zt) & h.sf_central & h.resolved]
            for q in qs:
                v = g[q].to_numpy(float); v = v[np.isfinite(v)]
                p = np.percentile(v, [16, 50, 84]) if len(v) else np.full(3, np.nan)
                rows.append(dict(sim=s, run=C.SIMS[s], zt=zt, quantity=q, n=len(v), p16=p[0], median=p[1], p84=p[2]))
        # the spectrum stage must reproduce the line stage's Halpha (same particles, same grid)
        m = pd.read_csv(meas_path(s), usecols=["z_target", "galaxy_id", "logL_Ha"]).merge(
            h[["z_target", "galaxy_id", "logL_Ha"]], on=["z_target", "galaxy_id"], suffixes=("_spec", "_lines"))
        d = (m.logL_Ha_spec - m.logL_Ha_lines).abs(); d = d[np.isfinite(d)]
        chk.append(dict(sim=s, n=len(d), max_abs_dlogL_Ha=float(d.max()) if len(d) else np.nan))
    planes = [("log_mstar", "muv", "logMstar", "MUV_corr", dict(label="MUV-logMstar"))]
    ov = an.overlap(H, obs, planes=planes) if len(obs) and H and "MUV_corr" in obs else pd.DataFrame()
    return dict(H=H, SP=SP, obs=obs, meta=meta, summ=pd.DataFrame(rows), check=pd.DataFrame(chk), ov=ov)


def write_outputs(R):
    from omega_feasibility import analyse as an
    out = C.combined_dir()
    ovs = pd.DataFrame()
    if len(R["ov"]):
        g = R["ov"].groupby(["sim", "plane"])
        ovs = pd.DataFrame({"n_points": g.inside.apply(lambda v: int(v.notna().sum())),
                            "n_inside": g.inside.apply(lambda v: int((v == True).sum())),  # noqa: E712
                            "median_offset_obs_minus_simba": g.offset_y.median()}).reset_index()
    numbers = dict(knobs=dict(sigma_kms=C.SPEC_SIGMA_KMS, R=C.SPEC_R, R_blend=list(C.SPEC_R_BLEND),
                              cont_av_factor=C.SPEC_CONT_AV_FACTOR, lam_range=list(C.SPEC_LAM_RANGE)),
                   check_Ha=R["check"].to_dict("records"), quantities=R["summ"].to_dict("records"),
                   overlap_summary=ovs.to_dict("records"), overlap_points=R["ov"].to_dict("records"))
    with open(os.path.join(out, "spectra_numbers.json"), "w") as f:
        json.dump(numbers, f, indent=1, default=lambda v: None if (isinstance(v, float) and not np.isfinite(v)) else
                  (v.item() if hasattr(v, "item") else str(v)))
    md = ["# OMEGA feasibility: the Synthesizer spectra (intrinsic, resolved star-forming centrals)", "",
          f"grid `{C.LINE_GRID}`; lines {C.SPEC_SIGMA_KMS:g} km/s + R; blending at R = {list(C.SPEC_R_BLEND)}; "
          f"OMEGA MUV dust-corrected with Calzetti, A_1500 = {calzetti_k(1500.0) / 4.05:.2f} x {C.SPEC_CONT_AV_FACTOR:g} x AV",
          "", "## Check: Halpha of the spectrum stage vs the line stage (must be ~0)", an._md(R["check"]),
          "", "## M_UV vs M* against OMEGA (95 % KDE)", an._md(ovs) if len(ovs) else "(none)",
          "", "## Measured off the spectra (16 / 50 / 84 %)", an._md(R["summ"].round(3))]
    with open(os.path.join(out, "spectra_tables.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("->", os.path.join(out, "spectra_numbers.json"), "+ spectra_tables.md")
    return "\n".join(md)


# zoom windows of figure g (rest Angstrom) and the lines labelled in them
ZOOMS = [((1620, 1930), {"He II": 1640.4, "O III]": 1663.5, "N III]": 1750, "C III]": 1907.7}),
         ((3600, 3990), {"[O II]": 3727.4, "H9": 3835.4, "[Ne III]": 3868.8, "H8": 3889}),
         ((4300, 4400), {r"H$\gamma$": 4340.5, "[O III]": 4363.2}),
         ((4820, 5030), {r"H$\beta$": 4861.3, "[O III]": 4958.9, "[O III] ": 5006.8}),
         ((6520, 6760), {r"H$\alpha$": 6562.8, "[N II]": 6583.5, "[S II]": 6724})]
LABELS = {"muv": r"$M_{\rm UV}$ (intrinsic)", "beta": r"$\beta$ (intrinsic)",
          "log_ew_Ha": r"$\log {\rm EW_0(H\alpha)}\ [\AA]$", "log_ew_O3Hb": r"$\log {\rm EW_0([O\,III]+H\beta)}\ [\AA]$",
          "log_ew_Hb": r"$\log {\rm EW_0(H\beta)}\ [\AA]$", "log_xi_ion": r"$\log \xi_{\rm ion}\ [{\rm Hz\,erg^{-1}}]$",
          "log_bj": r"$\log$ Balmer jump $(f_\nu^{3500-3640}/f_\nu^{3700-3800})$",
          "log_ew_O3_4363": r"$\log {\rm EW_0([O\,III]4363)}\ [\AA]$", "f_neb_1500": r"$f_{\rm neb}(1500\,\AA)$"}
SPEC_PLANES = [("log_mstar", "muv", "logMstar", "MUV_corr", {}), ("muv", "beta", "-", "-", {}),
               ("muv", "log_xi_ion", "-", "-", {}), ("log_mstar", "log_ew_O3Hb", "-", "-", {}),
               ("log_mstar", "log_ew_Ha", "-", "-", {}), ("log_ew_Hb", "log_bj", "-", "-", {}),
               ("log_mstar", "log_ew_O3_4363", "-", "-", {}), ("log_ew_Hb", "f_neb_1500", "-", "-", {})]


def _stack_rest(SP, H, sim, lam_out, R):
    """Every stored resolved star-forming central of the box (three snapshots): rest-frame continuum + lines."""
    sp = SP[sim]; C_, Ls = [], []
    h = _sel(H, sim)
    for zt, d in sp["snaps"].items():
        ok = np.isin(d["galaxy_id"], h.galaxy_id[h.z_target == zt].to_numpy())
        if ok.any():
            c, l = render(lam_out, sp["lam"], d["cont_star"][ok] + d["cont_neb"][ok], sp["line_lam"], d["line_lum"][ok], R,
                          line_ids=sp["line_ids"])
            C_.append(c); Ls.append(l)
    return (np.vstack(C_), np.vstack(Ls)) if C_ else (None, None)


def fig_spectra(H, SP, outdir):
    """The stacked rest-frame spectrum of each box: top, the whole range (normalised at 1500 A, median and 16-84 %);
    bottom, five line windows as total / continuum (lines read as equivalent widths)."""
    import matplotlib.pyplot as plt
    from omega_feasibility import analyse as an
    from simbanator.plotting.figures import PAPER_RC, save_figure
    R = C.SPEC_R
    full = np.exp(np.arange(np.log(1250.0), np.log(7000.0), 1.0 / (3 * R)))
    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(30, 13))
        gs = fig.add_gridspec(2, 5, height_ratios=[1.15, 1])
        ax0 = fig.add_subplot(gs[0, :])
        axz = [fig.add_subplot(gs[1, k]) for k in range(len(ZOOMS))]
        for sim in SP:
            c, l = _stack_rest(SP, H, sim, full, R)
            if c is None:
                continue
            t = c + l
            norm = np.median(t[:, (full > UV_WINDOW[0]) & (full < UV_WINDOW[1])], axis=1)[:, None]
            p16, p50, p84 = np.percentile(t / norm, [16, 50, 84], axis=0)
            ax0.fill_between(full, p16, p84, color=an.COL[sim], alpha=0.2, lw=0)
            ax0.plot(full, p50, color=an.COL[sim], lw=1.4, ls=an.LS[sim], label=f"{C.SIMS[sim]} (N = {len(t)})")
            for ax, ((lo, hi), _) in zip(axz, ZOOMS):
                w = np.exp(np.arange(np.log(lo), np.log(hi), 1.0 / (6 * R)))
                cz, lz_ = _stack_rest(SP, H, sim, w, R)
                p16, p50, p84 = np.percentile((cz + lz_) / cz, [16, 50, 84], axis=0)
                ax.fill_between(w, p16, p84, color=an.COL[sim], alpha=0.2, lw=0)
                ax.plot(w, p50, color=an.COL[sim], lw=1.6, ls=an.LS[sim])
        for k, (ax, ((lo, hi), lab)) in enumerate(zip(axz, ZOOMS)):
            if ax.get_ylim()[1] > 5:   # strong lines: log; the UV window (lines ~2x continuum) stays linear
                ax.set_yscale("log")
            ax.set_xlim(lo, hi)
            ymax = ax.get_ylim()[1]
            for name, x in lab.items():
                if name:
                    ax.text(x, ymax, name.strip(), rotation=90, ha="center", va="top", fontsize=15, color=an.MUTED)
            ax.set_xlabel(r"$\lambda_{\rm rest}\ [\AA]$")
            if k == 0:
                ax.set_ylabel(r"$f_\lambda / f_\lambda^{\rm cont}$")
        ax0.set_yscale("log"); ax0.set_xscale("log"); ax0.set_xlim(full[0], full[-1])
        ax0.set_xticks([1500, 2000, 3000, 4000, 5000, 6000, 7000]); ax0.set_xticklabels(["1500", "2000", "3000", "4000", "5000", "6000", "7000"])
        ax0.set_xlabel(r"$\lambda_{\rm rest}\ [\AA]$"); ax0.set_ylabel(r"$f_\lambda / f_\lambda(1500\,\AA)$")
        ax0.legend(loc="upper right", frameon=False)
        fig.tight_layout()
        return save_figure(fig, "omega_g_spectra", os.path.join(outdir, "figures"))


def analogue_spectra(SP, sim, matches, oid, z_obs, av, lam_obs_um, R):
    """Median observed-frame f_lambda [erg/s/cm2/A] of the analogues of OMEGA galaxy oid, placed at z_obs, with
    Calzetti AV on the lines and SPEC_CONT_AV_FACTOR x AV on the continuum -> (median, p16, p84, n)."""
    from astropy.cosmology import FlatLambdaCDM
    sp = SP[sim]
    mm = matches[matches.omega_id == oid]
    if not len(mm):
        return None
    zt = int(mm.zt.iloc[0]); d = sp["snaps"].get(zt)
    if d is None:
        return None
    ok = np.isin(d["galaxy_id"], mm.galaxy_id.to_numpy())
    if not ok.any():
        return None
    lam_rest = lam_obs_um * 1e4 / (1 + z_obs)
    c, l = render(lam_rest, sp["lam"], d["cont_star"][ok] + d["cont_neb"][ok], sp["line_lam"], d["line_lum"][ok], R,
                  line_ids=sp["line_ids"])
    av = float(av) if np.isfinite(av) else 0.0
    k = calzetti_k(lam_rest) / 4.05
    t = c * 10 ** (-0.4 * k * av * C.SPEC_CONT_AV_FACTOR) + l * 10 ** (-0.4 * k * av)
    dl = FlatLambdaCDM(**SIMBA_COSMO).luminosity_distance(z_obs).to("cm").value
    f = t / (4 * np.pi * dl ** 2 * (1 + z_obs))
    p16, p50, p84 = np.percentile(f, [16, 50, 84], axis=0)
    return p50, p16, p84, int(ok.sum())


def fig_analogue_spectra(SP, obs, outdir):
    """Per OMEGA galaxy: the median spectrum of its forward-matched analogues (each box), observed frame at the OMEGA
    redshift, NIRSpec range, resolution SPEC_R, the OMEGA AV applied."""
    import matplotlib.pyplot as plt
    from omega_feasibility import analyse as an
    from simbanator.plotting.figures import PAPER_RC, save_figure
    M = {s: m for s in SP if (m := _matches(s)) is not None}
    o = obs[obs.zt > 0].sort_values("z").reset_index(drop=True)
    if not M or not len(o):
        print("no matches / observations: figure h skipped"); return None
    lam_um = np.exp(np.arange(np.log(0.75), np.log(5.3), 1.0 / (3 * C.SPEC_R)))
    nc = 3; nr = -(-len(o) // nc)
    with plt.rc_context(PAPER_RC):
        fig, axs = plt.subplots(nr, nc, figsize=(10 * nc, 4.6 * nr), squeeze=False, sharex=True)
        for ax in axs.ravel()[len(o):]:
            ax.set_visible(False)
        for ax, (_, p) in zip(axs.ravel(), o.iterrows()):
            meds = []
            for sim, m in M.items():
                r = analogue_spectra(SP, sim, m, p.id, p.z, p.get("AV", np.nan), lam_um, C.SPEC_R)
                if r is None:
                    continue
                ax.fill_between(lam_um, r[1] / 1e-20, r[2] / 1e-20, color=an.COL[sim], alpha=0.2, lw=0)
                ax.plot(lam_um, r[0] / 1e-20, color=an.COL[sim], lw=1.0, ls=an.LS[sim], label=f"{C.SIMS[sim]} ({r[3]})")
                meds.append(r[0][r[0] > 0] / 1e-20)
            ax.set_yscale("log")
            if meds:   # floor at a third of the faint continuum (the IGM trough is 0)
                ax.set_ylim(np.percentile(np.concatenate(meds), 2) / 3, None)
            ax.text(0.02, 0.95, f"{p.id}  z = {p.z:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=17)
        for ax in axs[-1]:
            ax.set_xlabel(r"$\lambda_{\rm obs}\ [\mu{\rm m}]$")
        for ax in axs[:, 0]:
            ax.set_ylabel(r"$f_\lambda\ [10^{-20}\,{\rm erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}]$")
        axs[0, 0].legend(loc="upper right", frameon=False)
        fig.tight_layout()
        return save_figure(fig, "omega_h_analogue_spectra", os.path.join(outdir, "figures"))


def fig_quantities(H, obs, outdir):
    from omega_feasibility import analyse as an
    return an.fig_overlap(H, obs, outdir, planes=SPEC_PLANES, name="omega_i_spec_quantities",
                          labels={**LN.LINE_LABEL, **LABELS, "log_mstar": r"$\log M_\star\ [M_\odot]$"}, ncols=4)


def make_figures(R):
    out = C.combined_dir()
    fig_spectra(R["H"], R["SP"], out)
    fig_analogue_spectra(R["SP"], R["obs"], out)
    fig_quantities(R["H"], R["obs"], out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["spectra", "figures"], required=True)
    ap.add_argument("--sims", nargs="+", default=list(C.SIMS))
    ap.add_argument("--nthreads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = ap.parse_args(argv)
    if a.stage == "spectra":
        grid = load_spec_grid()
        for s in a.sims:
            print(f"== {s} ({C.SIMS[s]})", flush=True)
            build(s, a.nthreads, grid=grid)
    else:
        R = compute()
        print(write_outputs(R))
        make_figures(R)


if __name__ == "__main__":
    main()
