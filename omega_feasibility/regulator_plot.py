"""fig_regulator: SIMBA's gas-regulator prediction, Delta log(O/H)_FMR vs log M_H2/M*, with the OMEGA galaxies as bands.

Pure reads of the existing products (nothing upstream is modified):
    output/<sim>/omega_feasibility/omega_highz.csv              catalogue (M*, M_H2, SFR10, SFR100, flags)
    output/<sim>/omega_feasibility/omega_lines.csv              Synthesizer lines, ref-U grid (O/H_Te, SFR(Ha))
    output/<sim>/omega_feasibility/omega_lines_variedU.csv      varied-U check (run = strom_med)
    output/<sim>/omega_feasibility/omega_spectra.csv            EW0(Hb)
    output/<sim>/omega_feasibility/omega_matches.csv            the K = 10 OMEGA analogues per OMEGA galaxy
    omega_obs_z6-8.csv                                          OMEGA (repo root)
    data/obs_fmr_reference.csv                                  the observed high-z FMR/MZR (user-supplied; required
                                                                for the OMEGA offsets, never typed in here)

Stages:
    check   Steps 1-2: sample, definitions, SIMBA's own FMR fit (pooled and per z, both Ha calibrations, varied U),
            burst indicators. -> output/omega_feasibility/regulator_check.md (+ printed)
    figure  Steps 3-4 + the figure (after the user's OK on `check`).

    python -m omega_feasibility.regulator_plot --stage check --root <repo>

Definitions:
    x      = log10(HE_FACTOR * M_H2 / M*), M_H2 = caesar masses.H2 (hydrogen only), HE_FACTOR = 1.36 as for the ALMA
             comparison (make_statement_figure_v2).
    O/H    = 12+log(O/H)_Te of the summed Synthesizer lines (ref-U grid); varied U = run "strom_med".
    SFR    = SFR(Ha), log C = 41.27 (KE12) and 41.80 (BPASS low Z): log_sfr_ha, log_sfr_ha_bpass.
    M*     = caesar stellar mass (true).
    burst  = SFR10/SFR100 (true, archaeological) and EW0(Hb) [A] from spectra.py.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omega_feasibility import config as C  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# knobs
# ─────────────────────────────────────────────────────────────────────────────
SIM = "cis25"
HE_FACTOR = 1.36            # same convention as the ALMA comparison (alpha_CO includes He)
SF_FACTOR = C.Q_PASSIVE_FACTOR   # star-forming: sSFR(caesar) >= this / t_H(z)
CENTRALS_ONLY = True        # the FMR population: resolved star-forming centrals (as in v2)
FMR_POLY_DEG = 2            # Mannucci+10: 12+log(O/H) = poly(mu_alpha)
ALPHA_GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)
VARIED_U_RUN = "strom_med"
OBS_FMR_CSV = "data/obs_fmr_reference.csv"
CALIBS = {"KE12": "log_sfr_ha", "BPASS": "log_sfr_ha_bpass"}


# ─────────────────────────────────────────────────────────────────────────────
# load
# ─────────────────────────────────────────────────────────────────────────────

def _md(df):
    """DataFrame -> markdown table; plain pipe table when tabulate is missing (cluster synth venv)."""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        cols = [str(c) for c in df.columns]
        rows = [["" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r] for r in df.itertuples(index=False)]
        out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
        out += ["| " + " | ".join(r) + " |" for r in rows]
        return "\n".join(out)


def t_hubble_yr(z):
    from astropy.cosmology import FlatLambdaCDM
    return FlatLambdaCDM(H0=68, Om0=0.3, Ob0=0.048).age(np.asarray(z, float)).value * 1e9


def load(root, sim=SIM):
    od = os.path.join(root, "output", sim, "omega_feasibility")
    key = ["z_target", "galaxy_id"]
    hz = pd.read_csv(os.path.join(od, "omega_highz.csv"))
    li = pd.read_csv(os.path.join(od, "omega_lines.csv"))
    sp = pd.read_csv(os.path.join(od, "omega_spectra.csv"))
    vu = pd.read_csv(os.path.join(od, "omega_lines_variedU.csv"))
    vu = vu[vu.run == VARIED_U_RUN][key + ["oh12_te"]].rename(columns={"oh12_te": "oh12_te_vu"})
    m = pd.read_csv(os.path.join(od, "omega_matches.csv"))
    d = (hz.merge(li[key + ["oh12_te", "oh12_hb", "log_sfr_ha", "log_sfr_ha_bpass", "n_line_particles"]],
                  on=key, how="left")
           .merge(sp[key + ["ew_Hb", "log_ew_Hb"]], on=key, how="left")
           .merge(vu, on=key, how="left"))
    d["x"] = np.log10(HE_FACTOR * d.mh2.where(d.mh2 > 0) / d.mstar)
    d["burst"] = d.sfr10 / d.sfr100.where(d.sfr100 > 0)
    d["log_burst"] = np.log10(d.burst.where(d.burst > 0))
    d["sf"] = d.sfr / d.mstar >= SF_FACTOR / t_hubble_yr(d.z)
    d["pop"] = d.resolved & d.sf & (d.central if CENTRALS_ONLY else True)
    d["obs_ok"] = np.isfinite(d.oh12_te) & np.isfinite(d.log_sfr_ha) & np.isfinite(d.x)
    am = m[m.sim == sim][["zt", "galaxy_id", "omega_id"]].rename(columns={"zt": "z_target"})
    d = d.merge(am.groupby(key).omega_id.apply(lambda s: ",".join(map(str, sorted(set(s))))).rename("omega_ids")
                .reset_index(), on=key, how="left")
    d["analogue"] = d.omega_ids.notna()
    obs = pd.read_csv(os.path.join(root, os.path.basename(C.OBS_CSV)))
    return d, m[m.sim == sim], obs


# ─────────────────────────────────────────────────────────────────────────────
# FMR (Mannucci+10 form and plane)
# ─────────────────────────────────────────────────────────────────────────────

def _robust_sigma(r):
    r = r[np.isfinite(r)]
    return 1.4826 * np.median(np.abs(r - np.median(r)))


def fit_fmr(lm, ls, oh, deg=FMR_POLY_DEG):
    """alpha minimising the rms of the poly(mu_alpha) fit. Returns dict(alpha, coef, rms, mad, curve)."""
    best = None
    for a in ALPHA_GRID:
        mu = lm - a * ls
        c = np.polyfit(mu, oh, deg)
        r = oh - np.polyval(c, mu)
        s = np.sqrt(np.mean(r ** 2))
        if best is None or s < best["rms"]:
            best = dict(alpha=float(a), coef=c, rms=float(s), mad=float(_robust_sigma(r)))
    # rms(alpha) profile: width of the minimum
    prof = []
    for a in ALPHA_GRID:
        mu = lm - a * ls
        prof.append(np.sqrt(np.mean((oh - np.polyval(np.polyfit(mu, oh, deg), mu)) ** 2)))
    best["rms_alpha0"] = float(prof[0])
    best["alpha_1pc"] = (float(ALPHA_GRID[np.array(prof) <= 1.01 * best["rms"]].min()),
                         float(ALPHA_GRID[np.array(prof) <= 1.01 * best["rms"]].max()))
    return best


def fit_plane(lm, ls, oh):
    A = np.c_[np.ones_like(lm), lm, ls]
    c, *_ = np.linalg.lstsq(A, oh, rcond=None)
    r = oh - A @ c
    return dict(coef=c, rms=float(np.sqrt(np.mean(r ** 2))), mad=float(_robust_sigma(r)))


def fmr_predict(f, lm, ls):
    return np.polyval(f["coef"], lm - f["alpha"] * ls)


def spearman(a, b):
    from scipy.stats import spearmanr
    ok = np.isfinite(a) & np.isfinite(b)
    r, p = spearmanr(a[ok], b[ok])
    return float(r), float(p), int(ok.sum())


# ─────────────────────────────────────────────────────────────────────────────
# check (Steps 1-2)
# ─────────────────────────────────────────────────────────────────────────────

def check(root, out_md):
    d, m, obs = load(root)
    L = []
    say = lambda s="": (L.append(s), print(s))  # noqa: E731
    f2 = lambda v: f"{v:+.2f}"  # noqa: E731
    say(f"# Regulator plot: Step 1-2 check ({C.SIMS[SIM]})"); say()
    say("## Sample"); say()
    say(f"- resolved = >= {C.NSTAR_MIN if hasattr(C, 'NSTAR_MIN') else 30} star particles and >= {C.N_YOUNG_MIN} "
        f"younger than {C.T_YOUNG_MYR:.0f} Myr; star-forming = sSFR >= {SF_FACTOR}/t_H; "
        f"{'centrals only' if CENTRALS_ONLY else 'centrals + satellites'}.")
    say("- analogues = the union of the K = 10 nearest resolved galaxies per OMEGA galaxy (omega_matches.csv: "
        "log M*, log SFR10, true O/H), at the snapshot nearest its z.")
    rows = []
    for zt in sorted(d.z_target.unique(), reverse=True):
        h = d[d.z_target == zt]
        a = h[h.analogue]
        rows.append({"z": zt, "z_snap": round(h.z.iloc[0], 2), "resolved": int(h.resolved.sum()),
                     "resolved SF (all)": int((h.resolved & h.sf).sum()),
                     "FMR pop (SF centrals)": int(h["pop"].sum()), "FMR pop with lines": int((h["pop"] & h.obs_ok).sum()),
                     "OMEGA gals": int(m[m.zt == zt].omega_id.nunique()), "analogue pairs": int((m.zt == zt).sum()),
                     "unique analogues": len(a), "  of which SF central": int(a["pop"].sum()),
                     "  with lines + H2": int((a.obs_ok).sum())})
    T = pd.DataFrame(rows)
    T.loc[len(T)] = ["all", "", *T.iloc[:, 2:].sum().astype(int)]
    say(); say(_md(T)); say()
    nonpop = d[d.analogue & ~d["pop"]]
    if len(nonpop):
        say(f"- analogues outside the FMR population: {len(nonpop)} "
            f"({int((~nonpop.central).sum())} satellites, {int((~nonpop.sf).sum())} below the sSFR cut); they keep "
            "their FMR offset (the FMR is evaluated at their M*, SFR).")
    zero_h2 = d[d.analogue & ~(d.mh2 > 0)]
    say(f"- analogues with M_H2 = 0: {len(zero_h2)}.")

    P = d[d["pop"] & d.obs_ok].copy()
    A = d[d.analogue & d.obs_ok].copy()
    say(); say("## Quantities (pooled FMR population / analogues: median, 16-84 %)"); say()
    q = lambda s: f"{s.median():.2f} ({s.quantile(.16):.2f} .. {s.quantile(.84):.2f})"  # noqa: E731
    say(_md(pd.DataFrame([{"quantity": k, "FMR pop": q(P[c]), "analogues": q(A[c])} for k, c in (
        ("log M* [Msun]", "log_mstar"), ("x = log 1.36 M_H2/M*", "x"), ("f_gas (caesar)", "f_gas"),
        ("12+log(O/H)_Te ref U", "oh12_te"), ("12+log(O/H)_Te varied U", "oh12_te_vu"),
        ("true 12+log(O/H) (Hb-weighted)", "oh12_hb"), ("log SFR(Ha) KE12", "log_sfr_ha"),
        ("log SFR(Ha) BPASS", "log_sfr_ha_bpass"), ("log SFR10 (true)", None),
        ("SFR10/SFR100", "burst"), ("EW0(Hb) [A]", "ew_Hb"))
        if c is not None] + [{"quantity": "log SFR10 (true)", "FMR pop": q(np.log10(P.sfr10)),
                              "analogues": q(np.log10(A.sfr10))}])))
    say()
    say(f"- x uses M_H2 = caesar masses.H2 x {HE_FACTOR} (helium included, the ALMA alpha_CO convention).")
    say(f"- log SFR_BPASS - log SFR_KE12 = {np.nanmedian(d.log_sfr_ha_bpass - d.log_sfr_ha):+.3f} for every galaxy "
        f"(std {np.nanstd(d.log_sfr_ha_bpass - d.log_sfr_ha):.1e}): one constant. In SIMBA's own FMR the shift is "
        "absorbed by the intercept, so alpha, the scatter and every SIMBA Delta(O/H) are identical under the two "
        "calibrations; the calibration matters only where OMEGA's SFR(Ha) meets the observed FMR.")

    say(); say("## Burst indicators"); say()
    for lab, S in (("FMR pop", P), ("analogues", A)):
        r, p, n = spearman(np.log10(S.ew_Hb.where(S.ew_Hb > 0)).to_numpy(), S.log_burst.to_numpy())
        r2, p2, _ = spearman(S.ew_Hb.to_numpy(), S.sfr.to_numpy() / S.mstar.to_numpy())
        say(f"- {lab}: Spearman(EW0 Hb, SFR10/SFR100) = {r:+.2f} (p = {p:.1e}, N = {n}); "
            f"Spearman(EW0 Hb, sSFR) = {r2:+.2f}; EW0(Hb) = 0 in {int((S.ew_Hb <= 0).sum())}, "
            f"missing in {int(S.ew_Hb.isna().sum())}.")

    say(); say("## SIMBA's FMR: 12+log(O/H)_Te = poly_2(mu_alpha), mu_alpha = log M* - alpha log SFR(Ha)"); say()
    rows = []
    fits = {}
    for oh_col, ohlab in (("oh12_te", "ref U"), ("oh12_te_vu", "varied U")):
        for cal, sc in CALIBS.items():
            for zt in ["6-8", 8, 7, 6]:
                S = P if zt == "6-8" else P[P.z_target == zt]
                S = S[np.isfinite(S[oh_col])]
                f = fit_fmr(S.log_mstar.to_numpy(), S[sc].to_numpy(), S[oh_col].to_numpy())
                pl = fit_plane(S.log_mstar.to_numpy(), S[sc].to_numpy(), S[oh_col].to_numpy())
                fits[(ohlab, cal, zt)] = f
                rows.append({"O/H": ohlab, "SFR": cal, "z": zt, "N": len(S), "alpha": f["alpha"],
                             "alpha (rms within 1 %)": f"{f['alpha_1pc'][0]:.2f}-{f['alpha_1pc'][1]:.2f}",
                             "c2, c1, c0": ", ".join(f"{c:.4g}" for c in f["coef"]),
                             "rms": round(f["rms"], 3), "MAD-sigma": round(f["mad"], 3),
                             "rms (alpha=0, MZR)": round(f["rms_alpha0"], 3),
                             "plane: c0 + a logM + b logSFR": ", ".join(f"{c:.3f}" for c in pl["coef"]),
                             "plane rms": round(pl["rms"], 3)})
    say(_md(pd.DataFrame(rows))); say()

    # offsets of the analogues relative to the pooled ref-U KE12 FMR
    f = fits[("ref U", "KE12", "6-8")]
    for S in (P, A):
        S["dOH"] = S.oh12_te - fmr_predict(f, S.log_mstar.to_numpy(), S.log_sfr_ha.to_numpy())
    say("## Delta log(O/H)_FMR (pooled ref-U FMR)"); say()
    for lab, S in (("FMR pop", P), ("analogues", A)):
        say(f"- {lab}: median {f2(S.dOH.median())}, 16-84 % {f2(S.dOH.quantile(.16))} .. {f2(S.dOH.quantile(.84))}, "
            f"x range {S.x.min():.2f} .. {S.x.max():.2f}")
    for lab, S in (("FMR pop", P), ("analogues", A)):
        b = np.polyfit(S.x, S.dOH, 1)[0]
        r, p, n = spearman(S.x.to_numpy(), S.dOH.to_numpy())
        say(f"- preview, {lab}: OLS slope b = {b:+.3f} dex/dex, Spearman {r:+.2f} (p = {p:.1e}, N = {n}) "
            "(Step 3 adds Theil-Sen, bootstrap, halves, jackknife)")
    say(); say("## OMEGA side"); say()
    obs_fmr = os.path.join(root, OBS_FMR_CSV)
    if os.path.exists(obs_fmr):
        say(f"- observed relation: {OBS_FMR_CSV} found ({len(pd.read_csv(obs_fmr))} rows).")
    else:
        say(f"- {OBS_FMR_CSV} is missing: the OMEGA offsets wait for the user's observed FMR/MZR (not typed in here).")
    say(f"- OMEGA galaxies: {len(obs)} (IDs {', '.join(map(str, obs.msaid))}), z {obs.z.min():.2f}-{obs.z.max():.2f}, "
        f"log M* {obs.logMstar.min():.2f}-{obs.logMstar.max():.2f}, 12+log(O/H)_direct "
        f"{obs.OH12_direct.min():.2f}-{obs.OH12_direct.max():.2f}, log SFR(Ha) {obs.logSFR_Ha.min():.2f}-"
        f"{obs.logSFR_Ha.max():.2f}.")
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    with open(out_md, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"-> {out_md}")
    return d, fits


# ─────────────────────────────────────────────────────────────────────────────
# Steps 2-4 (user decisions 2026-11-19): headline y = MZR offset with O/H_Te; b on the 223; OMEGA vs Curti+24
# ─────────────────────────────────────────────────────────────────────────────
N_BOOT = 4000
N_MC = 20000
SEED = 20261119
MSTAR_WINDOW = 0.3          # dex: the per-OMEGA M_H2 prediction uses the 223 within +-this of its log M*
HALF_SPLIT = "ew_Hb"        # burst / lull halves: split at the median of this, within each z; check: "burst"
R_RETURN = 0.41             # Chabrier instantaneous return fraction (Vincenzo+16 order of magnitude; enters only the band)
ETA_RANGE = (3.0, 20.0)     # mass loading spanned by the regulator band (SIMBA's eta at log M* 8-9 is O(10))
KACC_RANGE = (0.1, 1.0)     # eps = k_acc * M_gas/M*: gas-accumulation term, k_acc = 1/(sSFR t_acc), sSFR t_acc ~ 1-10


def split_normal(rng, mu, ep, em, n):
    u = rng.standard_normal(n)
    ep = 0.0 if not np.isfinite(ep) else ep
    em = ep if not np.isfinite(em) else em
    return mu + np.where(u > 0, u * ep, u * em)


def theil_sen(x, y):
    from scipy.stats import theilslopes
    b, a, *_ = theilslopes(y, x)
    return a, b


def ols(x, y):
    b, a = np.polyfit(x, y, 1)
    return a, b


def slope_stats(x, y, rng, n_boot=N_BOOT, n_boot_ts=None):
    """OLS + Theil-Sen with bootstrap 68 % on b, jackknife range, scatter about OLS."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]; n = len(x)
    out = {"N": n}
    for nm, fn in (("ols", ols), ("ts", theil_sen)):
        a, b = fn(x, y)
        nb = n_boot if (nm == "ols" or n_boot_ts is None) else n_boot_ts
        bb = np.empty(nb)
        for i in range(nb):
            j = rng.integers(0, n, n)
            bb[i] = fn(x[j], y[j])[1]
        out[nm] = dict(a=a, b=b, lo=np.percentile(bb, 16), hi=np.percentile(bb, 84), sig=0.5 * np.diff(np.percentile(bb, [16, 84]))[0],
                       p_pos=float(np.mean(bb >= 0)), boot=bb)
    jk = np.array([ols(np.delete(x, i), np.delete(y, i))[1] for i in range(n)])
    out["jk"] = (jk.min(), jk.max())
    out["jk_infl"] = np.argsort(-np.abs(jk - out["ols"]["b"]))[:3]
    out["scatter"] = float(np.std(y - (out["ols"]["a"] + out["ols"]["b"] * x), ddof=2))
    r, p, _ = spearman(x, y)
    out["rho"], out["p"] = r, p
    return out


def fmt_b(s, k="ols"):
    v = s[k]
    return f"{v['b']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]"


def mzr_fit(lm, oh):
    c = np.polyfit(lm, oh, 1)
    return c, float(np.std(oh - np.polyval(c, lm), ddof=2))


def load_ref(root):
    r = pd.read_csv(os.path.join(root, OBS_FMR_CSV))
    return r.set_index("name")


def omega_offsets(obs, ref, rng):
    """Delta log(O/H) of each OMEGA galaxy from Curti+24, MC: split-normal O/H and M*, normal coefficients."""
    c = ref.loc["curti24_mzr"]
    rows, draws = [], {}
    for _, g in obs.iterrows():
        oh = split_normal(rng, g.OH12_direct, g.OH12_direct_errp, g.OH12_direct_errm, N_MC)
        lm = split_normal(rng, g.logMstar, g.logMstar_errp, g.logMstar_errm, N_MC)
        c0 = rng.normal(c.c0, c.c0_err, N_MC); c1 = rng.normal(c.c1, c.c1_err, N_MC)
        dd = oh - (c0 + c1 * (lm - c.m_pivot))
        p = np.percentile(dd, [16, 50, 84])
        nominal = g.OH12_direct - (c.c0 + c.c1 * (g.logMstar - c.m_pivot))
        rows.append(dict(id=int(g.msaid), z=g.z, logM=g.logMstar, oh=g.OH12_direct, d_nom=nominal, d16=p[0], d50=p[1],
                         d84=p[2], sig=0.5 * (p[2] - p[0])))
        draws[int(g.msaid)] = (dd, lm)
    return pd.DataFrame(rows), draws


def predict_x(P, rel, d_draws, lm_draws, logM_obs, rng):
    """p(x | Delta_obs) over the 223 within +-MSTAR_WINDOW of log M*_obs: prior = their x, likelihood =
    N(Delta_obs; a + b x_i, sigma_int) averaged over the OMEGA MC draws. Returns quantiles of x and log M_mol."""
    w_in = np.abs(P.log_mstar.to_numpy() - logM_obs) <= MSTAR_WINDOW
    xi = P.x.to_numpy()[w_in]
    a, b, s = rel["a"], rel["b"], rel["scatter"]
    sub = rng.choice(len(d_draws), 2000, replace=False)
    mu = a + b * xi
    L = np.exp(-0.5 * ((d_draws[sub][:, None] - mu[None, :]) / s) ** 2).mean(0)
    w = L / L.sum()
    # resample x with the weights, combine with the OMEGA M* draws
    k = rng.choice(len(xi), N_MC, p=w)
    xs = xi[k]
    lmm = xs + lm_draws[:N_MC]
    q = lambda v: np.percentile(v, [16, 50, 84])  # noqa: E731
    prior = q(xi)
    n_eff = 1.0 / np.sum(w ** 2)
    return dict(N=int(w_in.sum()), n_eff=float(n_eff), x=q(xs), prior=prior, logMmol=q(lmm),
                logMH2=q(lmm - np.log10(HE_FACTOR)))


def ref_curves(xg, x_med):
    """Delta log Z of the closed box and of the equilibrium regulator, relative to x_med; mu from M_gas = M_mol."""
    g = 10 ** xg; g0 = 10 ** x_med
    mu, mu0 = g / (1 + g), g0 / (1 + g0)
    cb = np.log10(np.log(1 / mu)) - np.log10(np.log(1 / mu0))
    band = []
    for eta in np.linspace(*ETA_RANGE, 9):
        for k in np.geomspace(*KACC_RANGE, 9):
            band.append(-np.log10(1 + eta - R_RETURN + k * g) + np.log10(1 + eta - R_RETURN + k * g0))
    band = np.array(band)
    return cb, band.min(0), band.max(0)


def analyse(root):
    rng = np.random.default_rng(SEED)
    d, m, obs = load(root)
    P = d[d["pop"] & d.obs_ok].copy()
    A = P[P.analogue].copy()
    R = {"N_pop": len(P), "N_ana": len(A), "N_z": P.groupby("z_target").size().to_dict()}
    lm = P.log_mstar.to_numpy()
    # headline: MZR offset, O/H_Te ref U
    c, s = mzr_fit(lm, P.oh12_te.to_numpy()); R["mzr"] = dict(coef=c, scatter=s)
    P["dOH"] = P.oh12_te - np.polyval(c, P.log_mstar); A["dOH"] = P.loc[A.index, "dOH"]
    R["mzr_z"] = {zt: mzr_fit(P.log_mstar[P.z_target == zt].to_numpy(), P.oh12_te[P.z_target == zt].to_numpy())
                  for zt in (8, 7, 6)}
    R["dOH_z"] = P.groupby("z_target").dOH.median().to_dict()
    H = slope_stats(P.x, P.dOH, rng); R["head"] = H
    rel = dict(a=H["ols"]["a"], b=H["ols"]["b"], scatter=H["scatter"])
    R["head_jk_ids"] = P.iloc[H["jk_infl"]][["z_target", "galaxy_id", "x", "dOH"]]
    # leave-one-z-out
    R["lozo"] = {zt: ols(P.x[P.z_target != zt], P.dOH[P.z_target != zt])[1] for zt in (8, 7, 6)}
    R["per_z"] = {zt: slope_stats(P.x[P.z_target == zt], P.dOH[P.z_target == zt], rng, 1000) for zt in (8, 7, 6)}
    # analogues: own slope + mean offset from the 223 relation
    R["ana"] = slope_stats(A.x, A.dOH, rng)
    off = A.dOH - (rel["a"] + rel["b"] * A.x)
    bo = [off.to_numpy()[rng.integers(0, len(off), len(off))].mean() for _ in range(N_BOOT)]
    R["ana_off"] = (off.mean(), np.std(bo))
    # burst / lull halves (split at the per-z median)
    R["halves"] = {}
    for key in (HALF_SPLIT, "burst"):
        hi = P.groupby("z_target")[key].transform(lambda v: v > v.median())
        for lab, sel in (("burst", hi), ("lull", ~hi)):
            S = P[sel]
            R["halves"][(key, lab)] = dict(st=slope_stats(S.x, S.dOH, rng, 1000), x=S.x.median(), d=S.dOH.median(),
                                           N=len(S))
    # checks
    def chk(oh_col, form="mzr", sfr_col="log_sfr_ha"):
        S = P[np.isfinite(P[oh_col])]
        if form == "mzr":
            cc, _ = mzr_fit(S.log_mstar.to_numpy(), S[oh_col].to_numpy())
            dd = S[oh_col] - np.polyval(cc, S.log_mstar)
        else:
            f = fit_fmr(S.log_mstar.to_numpy(), S[sfr_col].to_numpy(), S[oh_col].to_numpy())
            dd = S[oh_col] - fmr_predict(f, S.log_mstar.to_numpy(), S[sfr_col].to_numpy())
        return slope_stats(S.x, dd, rng, 1000)
    R["checks"] = {
        "(a) FMR offset, SFR(Ha) KE12": chk("oh12_te", "fmr", "log_sfr_ha"),
        "(a) FMR offset, SFR(Ha) BPASS": chk("oh12_te", "fmr", "log_sfr_ha_bpass"),
        "(b) true O/H, Hb-weighted emitting particles": chk("oh12_hb"),
        "(b) true O/H, SFR-weighted gas": chk("oh12_sfr"),
        "(c) varied-U O/H_Te": chk("oh12_te_vu"),
    }
    # OMEGA
    ref = load_ref(root)
    O, draws = omega_offsets(obs, ref, rng)
    preds = []
    for _, g in O.iterrows():
        dd, lmd = draws[int(g.id)]
        p = predict_x(P, rel, dd, lmd, g.logM, rng)
        an = A[A.omega_ids.fillna("").str.split(",").apply(lambda l: str(int(g.id)) in l)]
        an_x = an.x.median()
        preds.append(dict(id=int(g.id), N_window=p["N"], n_eff=p["n_eff"], x16=p["x"][0], x50=p["x"][1], x84=p["x"][2],
                          prior16=p["prior"][0], prior50=p["prior"][1], prior84=p["prior"][2],
                          Mmol16=p["logMmol"][0], Mmol50=p["logMmol"][1], Mmol84=p["logMmol"][2],
                          MH2_50=p["logMH2"][1], N_ana=len(an), ana_x=an_x, ana_dOH=an.dOH.median(),
                          ana_inside=bool(p["x"][0] <= an_x <= p["x"][2])))
    O = O.merge(pd.DataFrame(preds), on="id")
    R["omega"] = O
    R["ref"] = ref
    # reference curves
    R["x_med_ana"] = float(A.x.median())
    R["x_med_pop"] = float(P.x.median())
    R["gas_ratio"] = float(np.median(P.mgas / (HE_FACTOR * P.mh2)))
    R["x_span"] = (float(P.x.quantile(.16)), float(P.x.quantile(.84)))
    return d, P, A, R, rel


def write_notes(R, path, figname):
    L = []
    say = L.append
    H, c = R["head"], R["mzr"]["coef"]
    O = R["omega"]
    ref = R["ref"].loc["curti24_mzr"]
    say("# fig_regulator: notes"); say("")
    say(f"Figure: `{figname}`. Script: `omega_feasibility/regulator_plot.py --stage figure` (pure reads). "
        "Step 1-2 check: `regulator_check.md`."); say("")
    say("## Sample and definitions"); say("")
    say(f"- m25n512, z~8/7/6 (snapshots z = 7.96, 7.05, 5.93). Resolved star-forming centrals: >= {C.N_STAR_MIN} stars, "
        f">= {C.N_YOUNG_MIN} younger than {C.T_YOUNG_MYR:.0f} Myr, sSFR >= {SF_FACTOR}/t_H. N = {R['N_pop']} "
        f"({', '.join(f'z~{k}: {v}' for k, v in sorted(R['N_z'].items(), reverse=True))}).")
    say(f"- OMEGA analogues: the union of the K = 10 nearest per OMEGA galaxy (log M*, log SFR10, true O/H), "
        f"N = {R['N_ana']} unique, all inside the 223.")
    say(f"- x = log(1.36 M_H2/M*): caesar masses.H2 (hydrogen only) x {HE_FACTOR}, i.e. helium included, as the "
        "ALMA alpha_CO convention. M* = true caesar stellar mass.")
    say("- y = Delta log(O/H)_MZR: 12+log(O/H)_Te of the summed Synthesizer lines (ref-U grid) minus SIMBA's own "
        f"linear MZR fitted on the {R['N_pop']}: 12+log(O/H) = {c[1]:.3f} + {c[0]:.3f} log M*, scatter "
        f"{R['mzr']['scatter']:.3f} dex. Per z: " + "; ".join(
            f"z~{k} slope {v[0][0]:.3f}, scatter {v[1]:.3f}" for k, v in R["mzr_z"].items())
        + ". Median pooled offset per z: " + ", ".join(f"z~{k} {v:+.3f}" for k, v in sorted(R['dOH_z'].items(), reverse=True)) + ".")
    say("- A fixed-M* offset (MZR, not FMR) is the headline because it does not need OMEGA's unconfirmed Halpha "
        "constant, and because SIMBA's FMR SFR term is unconstrained (alpha anywhere in 0-1 within 1 % of the minimum "
        "rms; regulator_check.md).")
    say("- Both offsets are relative to their own reference (SIMBA to its own MZR, OMEGA to Curti+24), so SIMBA's "
        "0.2-0.3 dex metal-richness relative to OMEGA, and the T_e mixing bias common to all SIMBA galaxies, cancel.")
    say(f"- OMEGA offsets: OMEGA 12+log(O/H)_direct minus Curti+24 (A&A 684, A75, JADES 3<z<10): 12+log(O/H) = "
        f"{ref.c0} (+-{ref.c0_err}) + {ref.c1} (+-{ref.c1_err}) log(M*/1e8 Msun). Monte Carlo ({N_MC} draws): O/H and "
        "M* as split normals of their asymmetric errors, coefficients as normals. **IMF of the Curti+24 masses: to "
        "verify (Chabrier assumed).** The local Curti+20 FMR check is pending its coefficients (not used).")
    say("- Burst indicator: EW0(Hb) from spectra.py; SFR10/SFR100 as the check "
        "(Spearman +0.69 with EW0(Hb) on the 223).")
    say("")
    say("## The slope b (Delta log(O/H) = a + b x)"); say("")
    rows = [dict(fit="**headline**: 223, O/H_Te ref U, MZR offset", N=H["N"], b_OLS=fmt_b(H), b_TheilSen=fmt_b(H, "ts"),
                 rho=f"{H['rho']:+.2f} (p={H['p']:.2g})", scatter=f"{H['scatter']:.3f}")]
    for k, v in R["per_z"].items():
        rows.append(dict(fit=f"223, z~{k} only", N=v["N"], b_OLS=fmt_b(v), b_TheilSen=fmt_b(v, "ts"),
                         rho=f"{v['rho']:+.2f} (p={v['p']:.2g})", scatter=f"{v['scatter']:.3f}"))
    a = R["ana"]
    rows.append(dict(fit="45 analogues, own fit", N=a["N"], b_OLS=fmt_b(a), b_TheilSen=fmt_b(a, "ts"),
                     rho=f"{a['rho']:+.2f} (p={a['p']:.2g})", scatter=f"{a['scatter']:.3f}"))
    for (key, lab), v in R["halves"].items():
        st = v["st"]
        rows.append(dict(fit=f"{lab} half (split at per-z median {'EW0(Hb)' if key == 'ew_Hb' else 'SFR10/SFR100'})",
                         N=st["N"], b_OLS=fmt_b(st), b_TheilSen=fmt_b(st, "ts"),
                         rho=f"{st['rho']:+.2f} (p={st['p']:.2g})", scatter=f"{st['scatter']:.3f}"))
    for k, v in R["checks"].items():
        rows.append(dict(fit=f"check {k}", N=v["N"], b_OLS=fmt_b(v), b_TheilSen=fmt_b(v, "ts"),
                         rho=f"{v['rho']:+.2f} (p={v['p']:.2g})", scatter=f"{v['scatter']:.3f}"))
    say(_md(pd.DataFrame(rows))); say("")
    say(f"- Brackets: bootstrap 68 % ({N_BOOT} resamples for the headline, 1000 otherwise). "
        f"Headline P(b >= 0) under the bootstrap = {H['ols']['p_pos']:.3f}.")
    say(f"- Jackknife (leave-one-out) range of the headline OLS b: {H['jk'][0]:+.3f} .. {H['jk'][1]:+.3f}; "
        "leave-one-z-out: " + ", ".join(f"without z~{k} {v:+.3f}" for k, v in R["lozo"].items()) + ".")
    say(f"- The 45 analogues' mean offset from the 223 relation: {R['ana_off'][0]:+.3f} +- {R['ana_off'][1]:.3f} dex.")
    for key in (HALF_SPLIT, "burst"):
        bu, lu = R["halves"][(key, "burst")], R["halves"][(key, "lull")]
        say(f"- Halves by {'EW0(Hb)' if key == 'ew_Hb' else 'SFR10/SFR100'}: burst median x {bu['x']:+.2f}, Delta "
            f"{bu['d']:+.3f}; lull median x {lu['x']:+.2f}, Delta {lu['d']:+.3f}.")
    say("- FMR check (a): KE12 and BPASS give the same b by construction (one constant shift of log SFR, absorbed by "
        "SIMBA's own FMR intercept).")
    xs0, xs1 = R["x_span"]
    say(f"- **What b means for OMEGA.** Across the 16-84 % range of x in the 223 ({xs0:+.2f} to {xs1:+.2f}), the SIMBA "
        f"relation moves Delta(O/H) by only {abs(H['ols']['b']) * (xs1 - xs0):.2f} dex, against a "
        f"{H['scatter']:.2f} dex scatter and an OMEGA spread of {O.d50.min():+.2f} to {O.d50.max():+.2f} dex. In SIMBA, "
        "the molecular gas fraction does not set the metallicity offset; a gas measurement of the OMEGA galaxies "
        "tests that directly (a steep gas-O/H relation in OMEGA would contradict SIMBA's regulator).")
    say(f"- (Reference curves, not plotted.) The SIMBA median relation lies inside the regulator band over {100 * R['in_band']:.0f} % of the x range; "
        f"the closed box (slope ~{R['cb_slope']:.1f}) is excluded by the data.")
    say("")
    say("## Prediction per OMEGA galaxy"); say("")
    say(f"p(x | Delta_obs) over the 223 within +-{MSTAR_WINDOW} dex of the OMEGA log M*: prior = their x values, "
        "likelihood = N(Delta_obs; a + b x, sigma_int) with the headline OLS a, b and its scatter, averaged over the "
        "OMEGA Delta draws (Curti+24 + errors). M_mol = 10^x M*_OMEGA (helium included; M_H2 = M_mol / 1.36), with "
        "the OMEGA M* errors. 'prior' = x of the window with no O/H information. 'analogues' = median x of its K = 10 "
        "matched analogues, and whether it falls in the predicted 16-84 %.")
    say("")
    T = pd.DataFrame({
        "ID": O.id, "z": O.z.round(2), "log M*": O.logM, "Delta(O/H) [16,50,84]": [
            f"{r.d50:+.2f} ({r.d16:+.2f}, {r.d84:+.2f})" for r in O.itertuples()],
        "N window": O.N_window, "N_eff": O.n_eff.round(0).astype(int),
        "log M_mol/M* [16,50,84]": [f"{r.x50:+.2f} ({r.x16:+.2f}, {r.x84:+.2f})" for r in O.itertuples()],
        "prior": [f"{r.prior50:+.2f} ({r.prior16:+.2f}, {r.prior84:+.2f})" for r in O.itertuples()],
        "log M_mol [Msun] [16,50,84]": [f"{r.Mmol50:.2f} ({r.Mmol16:.2f}, {r.Mmol84:.2f})" for r in O.itertuples()],
        "log M_H2 (no He)": O.MH2_50.round(2),
        "analogues: median x, in range": [f"{r.ana_x:+.2f}, {'yes' if r.ana_inside else 'no'}" for r in O.itertuples()],
    })
    say(_md(T)); say("")
    sh = (O.x50 - O.prior50).abs().max()
    say(f"- The O/H offset moves the predicted x from the mass-window prior by at most {sh:.2f} dex (N_eff ~ N: the "
        "likelihood is almost flat). The prediction for the proposal is therefore SIMBA's M_mol/M* at the OMEGA mass; "
        "the O/H offset adds essentially no information, which is the result itself (b ~ 0).")
    nin = int(O.ana_inside.sum())
    say(f"- Analogues: {nin}/{len(O)} OMEGA galaxies have their K = 10 analogues' median x inside the predicted "
        f"16-84 %. The analogues are matched on SFR10 too, so they sit at higher x than the mass window (pooled "
        f"analogue median x {R['x_med_ana']:+.2f} vs {R['x_med_pop']:+.2f} for the 223). Outside the range: "
        + ", ".join(f"ID {r.id} ({'high' if r.ana_x > r.x84 else 'low'} side)" for r in O.itertuples()
                    if not r.ana_inside) + ".")
    say("")
    say("## Reference curves (illustrative, not fits)"); say("")
    say(f"Both are normalised to Delta = 0 at the analogues' median x = {R['x_med_ana']:+.2f}, and both use the gas "
        f"fraction mu = M_gas/(M_gas + M*) with M_gas = M_mol (the x-axis quantity; SIMBA's total caesar gas is a median {R['gas_ratio']:.1f}x M_mol in the "
        "223; using it would shift both curves along x).")
    say("- Closed box: Z = y_eff ln(1/mu). The yield cancels in Delta log Z, so no y is needed.")
    say(f"- Equilibrium regulator (Lilly+13 / Dave+12 form): Z_eq = y / (1 + eta - R + eps), eps = k_acc M_gas/M* "
        f"(gas accumulation, k_acc = 1/(sSFR t_acc)); band spans eta = {ETA_RANGE[0]:g}-{ETA_RANGE[1]:g}, "
        f"k_acc = {KACC_RANGE[0]:g}-{KACC_RANGE[1]:g}, R = {R_RETURN} (Chabrier instantaneous return). y cancels in "
        "Delta log Z; the absolute level is not used.")
    say("")
    say("## Caveats"); say("")
    say("- SIMBA's star formation is smooth and each galaxy has few young particles (median ~7): the burst/lull "
        "colouring shows trends only, and the young-particle shot noise inflates the line O/H scatter (0.19 dex vs "
        "0.09 dex for the SFR-weighted gas O/H; check (b)).")
    say("- The T_e mixing bias cancels between the two sides only if OMEGA's integrated spectra mix HII regions the "
        "way SIMBA's do.")
    say("- The reference curves are illustrative guides for the eye.")
    say("- Curti+24 stellar-mass IMF: to verify (Chabrier assumed). OMEGA M* is SED-based, SIMBA's is true.")
    say("- The prediction is bounded by SIMBA's x distribution at the OMEGA mass: where |b| x the x range is small "
        "compared with the scatter, the O/H offset barely moves it from the prior (compare the two columns).")
    say("")
    say("## Suggested caption"); say("")
    say(R["caption"])
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"-> {path}")


def figure(root, outdir, usetex):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from omega_feasibility import make_statement_figure as V1
    usetex = usetex and V1.tex_ok()
    d, P, A, R, rel = analyse(root)
    O = R["omega"]
    os.makedirs(outdir, exist_ok=True)
    INK, GREY = V1.INK, V1.GREY
    ORANGE = "#E69F00"   # Okabe-Ito
    BLUE = "#0072B2"
    x_lo = np.floor((P.x.min() - 0.05) * 10) / 10; x_hi = np.ceil((P.x.max() + 0.05) * 10) / 10
    xg = np.linspace(x_lo, x_hi, 200)
    rng = np.random.default_rng(SEED + 1)
    # median relation + 68 % band of the headline OLS (bootstrap of the line)
    xs, ys = P.x.to_numpy(), P.dOH.to_numpy()
    lines = np.empty((N_BOOT, len(xg)))
    for i in range(N_BOOT):
        j = rng.integers(0, len(xs), len(xs))
        a, b = ols(xs[j], ys[j]); lines[i] = a + b * xg
    lo, med, hi = np.percentile(lines, [16, 50, 84], axis=0)
    cb, rb_lo, rb_hi = ref_curves(xg, R["x_med_ana"])
    H = R["head"]
    R["in_band"] = float(np.mean((med >= rb_lo) & (med <= rb_hi)))
    R["cb_slope"] = float(np.polyfit(xg, cb, 1)[0])
    nsig = abs(H["ols"]["b"]) / H["ols"]["sig"]
    bstr = rf"$b = {H['ols']['b']:+.2f} \pm {H['ols']['sig']:.2f}$"
    R["caption"] = (
        f"Offset from the mass-metallicity relation at fixed M* against the molecular gas fraction. Blue: the "
        f"{R['N_pop']} resolved star-forming SIMBA (m25n512) galaxies at z~6-8 measured from their mock nebular "
        f"spectra (direct T_e), shown as the region holding 68 % (dark) and 95 % (light) of them, and their "
        f"relation (line, 68 % bootstrap band): b = {H['ols']['b']:+.2f} +- {H['ols']['sig']:.2f} "
        f"({nsig:.1f} sigma; Theil-Sen {H['ts']['b']:+.2f}), {H['scatter']:.2f} dex scatter. Orange: the nine OMEGA "
        f"galaxies (offsets from Curti+24; points with 16-84 % ranges in the side panel, their span of "
        f"{O.d50.min():+.2f} to {O.d50.max():+.2f} dex hatched across the main panel): their gas fractions are "
        f"unknown, and measuring M_H2 with NOEMA/ALMA places them on the x axis.")
    with plt.rc_context(V1.rc(usetex)):
        f = plt.figure(figsize=(8.0 / 2.54, 6.5 / 2.54), layout="constrained")
        gs = f.add_gridspec(1, 2, width_ratios=[1, 0.13], wspace=0.0)
        ax = f.add_subplot(gs[0])
        axo = f.add_subplot(gs[1], sharey=ax)
        ylo = min(P.dOH.min(), O.d16.min()) - 0.04
        yhi = max(P.dOH.max(), O.d84.max()) + 0.04
        # OMEGA: the span of the nine medians, hatched (x unknown -> the full width)
        ax.axhspan(O.d50.min(), O.d50.max(), facecolor="none", edgecolor=ORANGE, hatch="////", lw=0.6,
                   alpha=0.35, zorder=0)
        ax.axhline(0, color=GREY, lw=0.6, ls="--", zorder=1)
        # SIMBA: the regions holding 68 / 95 % of the galaxies (Gaussian KDE)
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(np.vstack([xs, ys]))
        yg = np.linspace(ylo, yhi, 200)
        XX, YY = np.meshgrid(xg, yg)
        Z = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
        lv = np.percentile(kde(np.vstack([xs, ys])), [5, 32])   # density thresholds enclosing 95 / 68 %
        ax.contourf(XX, YY, Z, levels=[lv[0], Z.max() * 1.01], colors=[BLUE], alpha=0.15, zorder=2)
        ax.contourf(XX, YY, Z, levels=[lv[1], Z.max() * 1.01], colors=[BLUE], alpha=0.20, zorder=2.1)
        ax.contour(XX, YY, Z, levels=lv, colors=BLUE, linewidths=0.5, zorder=2.5)
        # SIMBA relation
        ax.fill_between(xg, lo, hi, color=BLUE, alpha=0.35, lw=0, zorder=4)
        ax.plot(xg, med, color=BLUE, lw=1.2, zorder=4.5)
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(ylo, yhi)
        ax.set_xlabel(r"$\log\,M_{\rm H_2}/M_\star$")
        ax.set_ylabel(r"$\Delta\log({\rm O/H})_{\rm MZR}$ [dex]")
        # OMEGA side panel: the nine galaxies, x unknown
        Os = O.sort_values("d50").reset_index(drop=True)
        xo = np.linspace(0.2, 0.8, len(Os))
        axo.errorbar(xo, Os.d50, yerr=[Os.d50 - Os.d16, Os.d84 - Os.d50], fmt="o", ms=3, color=ORANGE,
                     mec=INK, mew=0.3, elinewidth=0.7, capsize=0, zorder=5)
        axo.axhline(0, color=GREY, lw=0.6, ls="--", zorder=1)
        axo.set_xlim(0, 1)
        axo.set_xticks([0.5]); axo.set_xticklabels(["?"])
        axo.tick_params(axis="y", labelleft=False)
        axo.tick_params(axis="x", which="minor", bottom=False, top=False)
        # labels
        ax.text(0.97, 0.975, bstr, transform=ax.transAxes, fontsize=7.5, color=BLUE, ha="right", va="top", zorder=8)
        ax.text(0.03, 0.975, "SIMBA", transform=ax.transAxes, fontsize=7.5, color=BLUE, ha="left", va="top",
                zorder=8)
        ax.text(x_lo + 0.03 * (x_hi - x_lo), O.d50.min() + 0.01, "OMEGA", fontsize=7.5, color="#9a5f00", ha="left",
                va="bottom", zorder=8, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        f.savefig(os.path.join(outdir, "fig_regulator.pdf"))
        f.savefig(os.path.join(outdir, "fig_regulator.png"), dpi=300)
        plt.close(f)
    print(f"-> {outdir}/fig_regulator.{{pdf,png}}")
    return R


def _label_curves(ax, xg, cb, rb_lo, rb_hi, INK, GREY, ylo, yhi):
    # closed box: label where it is inside the axes, near the left end
    ok = np.where((cb > ylo + 0.05 * (yhi - ylo)) & (cb < yhi - 0.08 * (yhi - ylo)))[0]
    if len(ok):
        i = ok[min(len(ok) - 1, int(0.12 * len(xg)))]
        ax.text(xg[i], cb[i], " closed box", fontsize=6, color=INK, ha="left", va="bottom", zorder=8)
    ax.text(xg[2], rb_hi[2] + 0.01, "regulator", fontsize=6, color=GREY, ha="left", va="bottom", zorder=8)


# ─────────────────────────────────────────────────────────────────────────────
# Extension: b(z) with TRUE gas-phase O/H (forward_epochs bulk files), ALMA QGs on the z~0.4 plane
# ─────────────────────────────────────────────────────────────────────────────
BZ_EPOCHS = {  # label -> (z_nominal, {sim: preferred snapshot}); a missing file falls back to the nearest available
    "8": (8.0, {"cis25": 26}), "7": (7.0, {"cis25": 30}), "6": (6.0, {"cis25": 36}),
    "4": (4.0, {"cis25": 51, "cis100": 51}), "3": (3.0, {"cis100": 62, "cis25": 62}),
    "2": (2.0, {"cis100": 78}), "1": (1.0, {"cis100": 105}), "0.4": (0.4, {"cis100": C.LOWZ_SNAP}),
}
BZ_SIM_FOR_ZMAX4 = "cis25"      # m25n512 at z >= 4, m100n1024 at z <= 4 (both at z~4 as the overlap check)
BZ_FALLBACK = "cis25"           # used at z < 4 while the m100n1024 bulk files are missing (stated in the notes)
BZ_FALLBACK_DZ = 0.06           # a fallback snapshot must lie within this of the nominal epoch z
BZ_MIN_SFGAS = 1                # true O/H needs star-forming gas (p_n_sfgas >= this)
BZ_REL_K = 40                   # rank neighbours of the running MZR (forward_epochs.REL_K)
EW4363_MIN = 2.0                # A: proposed reliability threshold of [OIII]4363 (EW0) for a T_e O/H
OBS_SLOPES_CSV = "data/obs_gas_metallicity_slopes.csv"
ALMA_CSV = "ALMAC11_sed_ism_modeling_results.csv"


def bulk_path(root, sim, snap):
    return os.path.join(root, "output", sim, "omega_feasibility", "forward_epochs_bulk", f"snap_{int(snap):03d}.npz")


def bulk_table(root, sim, snap):
    from omega_feasibility import forward_epochs as FE
    B = dict(np.load(bulk_path(root, sim, snap)))
    t = FE.snapshot_table(B, sim)
    ms = B["c_mstar"].astype(float)
    with np.errstate(all="ignore"):
        t["x"] = np.log10(HE_FACTOR * np.where(B["c_mh2"] > 0, B["c_mh2"], np.nan) / ms)
    t["n_sfgas"] = B["p_n_sfgas"]
    t["ok"] = t.pool & (t.n_sfgas >= BZ_MIN_SFGAS) & np.isfinite(t.oh12_sfr) & np.isfinite(t.x)
    P = t[t.ok]
    t["dOH"] = t.oh12_sfr - FE.rank_median(P.log_mstar, P.oh12_sfr, t.log_mstar, BZ_REL_K)
    t["snap"] = snap
    return t


def pick_snap(root, sim, snap, zt):
    if os.path.exists(bulk_path(root, sim, snap)):
        return snap
    d = os.path.dirname(bulk_path(root, sim, snap))
    if not os.path.isdir(d):
        return None
    have = sorted(int(f[5:8]) for f in os.listdir(d) if f.startswith("snap_"))
    best = None
    for s_ in sorted(have, key=lambda s_: abs(s_ - snap))[:4]:
        z = float(np.load(bulk_path(root, sim, s_))["z"])
        if abs(z - zt) <= BZ_FALLBACK_DZ and (best is None or abs(z - zt) < best[1]):
            best = (s_, abs(z - zt))
    return best[0] if best else None


def omega_like_dms_box(root, tabs8_6):
    """2.5-97.5 % range of the main-sequence offset (log SFR at fixed M*, forward_epochs.dms) of the forward_cohorts
    OMEGA-box members at 026/030/036: the sSFR-at-fixed-M* percentile box of forward_epochs, dms only."""
    from omega_feasibility import forward_epochs as FE
    fm = pd.read_csv(os.path.join(root, "output", "cis25", "omega_feasibility", "forward_cohorts_members.csv"))
    fm = fm[fm.in_omega.astype(bool)]
    tpl = pd.concat([tabs8_6[int(sn)].set_index("galaxy_id").loc[g.galaxy_id.to_numpy(int)] for sn, g in fm.groupby("snap")])
    tpl = tpl[tpl.pool]
    return [float(v) for v in np.nanpercentile(tpl.dms, FE.REL_Q)], len(tpl)


def bz(root, outdir, usetex):
    rng = np.random.default_rng(SEED + 7)
    rows, tabs, used = [], {}, {}
    for lab, (zt, prefs) in BZ_EPOCHS.items():
        for sim, sn in prefs.items():
            s_ = pick_snap(root, sim, sn, zt)
            if s_ is None:
                used[(lab, sim)] = None
                continue
            tabs[(lab, sim)] = bulk_table(root, sim, s_)
            used[(lab, sim)] = s_
        # fallback for the m100 epochs while its bulk is missing
        if all(used.get((lab, s)) is None for s in prefs) and BZ_FALLBACK not in prefs:
            s_ = pick_snap(root, BZ_FALLBACK, list(prefs.values())[0], zt)
            if s_ is not None:
                tabs[(lab, BZ_FALLBACK)] = bulk_table(root, BZ_FALLBACK, s_)
                used[(lab, BZ_FALLBACK)] = s_
    t86 = {used[(l, "cis25")]: tabs[(l, "cis25")] for l in ("8", "7", "6") if (l, "cis25") in tabs}
    box, n_tpl = omega_like_dms_box(root, t86)
    for (lab, sim), t in tabs.items():
        P = t[t.ok]
        for samp, S in (("all SF centrals", P), ("OMEGA-like (dms box)", P[(P.dms >= box[0]) & (P.dms <= box[1])])):
            if len(S) < 10:
                continue
            st = slope_stats(S.x, S.dOH, rng, 2000, n_boot_ts=200)
            bb = st["ols"]["boot"]
            rows.append(dict(epoch=lab, sim=sim, run=C.SIMS[sim], snap=used[(lab, sim)], z=float(t.z.iloc[0]),
                             t_gyr=float(t.t_gyr.iloc[0]), sample=samp, N=st["N"], b=st["ols"]["b"], b16=st["ols"]["lo"],
                             b84=st["ols"]["hi"], b_ts=st["ts"]["b"], b_ts16=st["ts"]["lo"], b_ts84=st["ts"]["hi"],
                             sigma=st["scatter"], rho=st["rho"], p=st["p"], x16=S.x.quantile(.16), x84=S.x.quantile(.84),
                             logM50=S.log_mstar.median(), _boot=bb))
    Bz = pd.DataFrame(rows).sort_values(["sample", "z"], ascending=[True, False]).reset_index(drop=True)
    return Bz, tabs, used, box, n_tpl


def ew4363_fraction(root):
    sp = pd.read_csv(os.path.join(root, "output", SIM, "omega_feasibility", "omega_spectra.csv"))
    d, *_ = load(root)
    P = d[d["pop"] & d.obs_ok][["z_target", "galaxy_id"]].merge(sp, on=["z_target", "galaxy_id"])
    return {int(zt): (float((g.ew_O3_4363 >= EW4363_MIN).mean()), len(g), float(g.ew_O3_4363.median()))
            for zt, g in P.groupby("z_target")}


def headline_bz(Bz):
    """Headline track: m25n512 at z >= 4, m100n1024 at z <= 4 (the fallback where m100 is missing)."""
    A = Bz[Bz["sample"] == "all SF centrals"]
    keep = []
    for lab in BZ_EPOCHS:
        e = A[A.epoch == lab]
        if not len(e):
            continue
        zt = BZ_EPOCHS[lab][0]
        pref = BZ_SIM_FOR_ZMAX4 if zt > 4 else "cis100"
        keep.append(e[e.sim == pref].index[0] if (e.sim == pref).any() else e.index[0])
    return A.loc[keep].sort_values("z", ascending=False)


def bz_figure(Bz, outdir, usetex, obs_slopes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from omega_feasibility import make_statement_figure as V1
    from astropy.cosmology import FlatLambdaCDM
    cosmo = FlatLambdaCDM(H0=68, Om0=0.3, Ob0=0.048)
    usetex = usetex and V1.tex_ok()
    BLUE, VERM, ORANGE, INK, GREY = "#0072B2", "#D55E00", "#E69F00", V1.INK, V1.GREY
    fwd = lambda z: np.log10(1 + np.asarray(z, float))  # noqa: E731
    inv = lambda y: 10 ** np.asarray(y, float) - 1      # noqa: E731
    with plt.rc_context(V1.rc(usetex)):
        f = plt.figure(figsize=(8.0 / 2.54, 5.0 / 2.54), layout="constrained")
        ax = f.add_subplot(111)
        ax.set_xscale("function", functions=(fwd, inv))
        ax.axvspan(6.0, 8.3, color=ORANGE, alpha=0.15, lw=0, zorder=0)
        ax.text(7.1, 0.03, "OMEGA", transform=ax.get_xaxis_transform(), fontsize=6.5, color="#9a5f00", ha="center",
                va="bottom")
        ax.axhline(0, color=GREY, lw=0.6, ls="--", zorder=1)
        H = headline_bz(Bz)
        ax.fill_between(H.z, H.b16, H.b84, color=BLUE, alpha=0.2, lw=0, zorder=2)
        ax.plot(H.z, H.b, color=BLUE, lw=0.9, zorder=3)
        sty = {("all SF centrals", "cis25"): dict(marker="o", mfc=BLUE, mec=BLUE),
               ("all SF centrals", "cis100"): dict(marker="s", mfc=BLUE, mec=BLUE),
               ("OMEGA-like (dms box)", "cis25"): dict(marker="o", mfc="white", mec=VERM),
               ("OMEGA-like (dms box)", "cis100"): dict(marker="s", mfc="white", mec=VERM)}
        dz = {"all SF centrals": 0.0, "OMEGA-like (dms box)": 0.04}
        for (samp, sim), g in Bz.groupby(["sample", "sim"]):
            zz = inv(fwd(g.z) + dz[samp])
            ax.errorbar(zz, g.b, yerr=[g.b - g.b16, g.b84 - g.b], ls="none", ms=3.2, mew=0.6, elinewidth=0.6,
                        capsize=0, color=sty[(samp, sim)]["mec"], zorder=4, label=f"{C.SIMS[sim]}, {samp.split(' (')[0]}",
                        **sty[(samp, sim)])
        if obs_slopes is not None:
            for r in obs_slopes.itertuples():
                ax.errorbar([r.z], [r.b], yerr=[[r.b_errm], [r.b_errp]], marker="D", ms=3.2, color=INK, mfc=INK,
                            ls="none", elinewidth=0.6, zorder=5)
                ax.text(r.z, r.b, f" {r.ref}", fontsize=5.5, color=INK, va="center")
        ax.set_xlim(0.3, 9.0)
        ax.set_xticks([0.5, 1, 2, 3, 4, 6, 8]); ax.set_xticklabels(["0.5", "1", "2", "3", "4", "6", "8"])
        ax.minorticks_off(); ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_xlabel(r"$z$")
        ax.set_ylabel(r"slope $b$ [dex dex$^{-1}$]")
        zg = np.logspace(-2, 1.4, 4000); tg = cosmo.age(zg).value
        t_of_z = lambda z: np.interp(np.asarray(z, float), zg, tg)              # noqa: E731
        z_of_t = lambda t: np.interp(np.asarray(t, float), tg[::-1], zg[::-1])  # noqa: E731
        top = ax.secondary_xaxis("top", functions=(t_of_z, z_of_t))
        top.set_xticks([0.7, 1, 2, 3, 5, 8]); top.set_xticklabels(["0.7", "1", "2", "3", "5", "8"])
        top.minorticks_off()
        top.set_xlabel("cosmic time [Gyr]", fontsize=8)
        ax.set_ylim(top=0.025)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=5.5, handlelength=1.0)
        f.savefig(os.path.join(outdir, "fig_regulator_bz.pdf"))
        f.savefig(os.path.join(outdir, "fig_regulator_bz.png"), dpi=300)
        plt.close(f)
    print(f"-> {outdir}/fig_regulator_bz.{{pdf,png}}")


def z04_figure(t, sim, root, outdir, usetex):
    """The main plane at z~0.4 with TRUE O/H, the ALMA QGs as ticks on the bottom axis (x only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from omega_feasibility import make_statement_figure as V1
    usetex = usetex and V1.tex_ok()
    BLUE, VERM, INK, GREY = "#0072B2", "#D55E00", V1.INK, V1.GREY
    rng = np.random.default_rng(SEED + 3)
    P = t[t.ok]
    a = pd.read_csv(os.path.join(root, ALMA_CSV))
    a["qg"] = ~a.ID.astype(str).str.startswith("ctrl")
    a["x"] = np.log10(a["M_mol [Msun]"]) - a["log(Mstar/Msol)"]
    st = slope_stats(P.x, P.dOH, rng, 2000, n_boot_ts=200)
    xg = np.linspace(min(P.x.quantile(.005), a.x.min()) - 0.1, max(P.x.quantile(.995), a.x.max()) + 0.1, 200)
    lines = np.array([(lambda j: np.polyval(np.polyfit(P.x.to_numpy()[j], P.dOH.to_numpy()[j], 1), xg))(
        rng.integers(0, len(P), len(P))) for _ in range(2000)])
    lo, med, hi = np.percentile(lines, [16, 50, 84], 0)
    # SIMBA quiescent centrals at the same snapshot, for the x comparison (their O/H is not used)
    q = t[(t.central) & (t.ssfr_th < SF_FACTOR) & np.isfinite(t.x) & (t.log_mstar >= 10.3)]
    with plt.rc_context(V1.rc(usetex)):
        f = plt.figure(figsize=(8.0 / 2.54, 6.5 / 2.54), layout="constrained")
        ax = f.add_subplot(111)
        ax.axhline(0, color=GREY, lw=0.6, ls="--", zorder=1)
        ax.scatter(P.x, P.dOH, s=2.5, color=BLUE, alpha=0.25, lw=0, zorder=2, rasterized=True)
        ax.fill_between(xg, lo, hi, color=BLUE, alpha=0.25, lw=0, zorder=3)
        ax.plot(xg, med, color=BLUE, lw=1.0, zorder=3.5)
        ylo, yhi = P.dOH.quantile(.002) - 0.05, P.dOH.quantile(.998) + 0.1
        ax.set_ylim(ylo, yhi); ax.set_xlim(xg[0], xg[-1])
        # ALMA QGs: ticks along the bottom axis
        tr = ax.get_xaxis_transform()
        for r in a[a.qg].itertuples():
            ax.plot([r.x, r.x], [0, 0.075], transform=tr, color=VERM, lw=1.0, zorder=6, solid_capstyle="butt")
        qa = a[a.qg]
        ax.text(qa.x.median(), 0.09, f"ALMA QGs ({len(qa)}): off the equilibrium branch", transform=tr, fontsize=6,
                color=VERM, ha="center", va="bottom", zorder=6)
        ax.text(0.97, 0.975, rf"$b = {st['ols']['b']:+.2f} \pm {st['ols']['sig']:.2f}$", transform=ax.transAxes,
                fontsize=7.5, color=BLUE, ha="right", va="top")
        ax.set_xlabel(r"$\log\,M_{\rm H_2}/M_\star$")
        ax.set_ylabel(r"$\Delta\log({\rm O/H})_{\rm MZR}$ [dex] (true)")
        f.savefig(os.path.join(outdir, "fig_regulator_z04.pdf"))
        f.savefig(os.path.join(outdir, "fig_regulator_z04.png"), dpi=300)
        plt.close(f)
    print(f"-> {outdir}/fig_regulator_z04.{{pdf,png}}")
    return dict(st=st, N=len(P), alma=a, q=q, snap=int(t.snap.iloc[0]), z=float(t.z.iloc[0]), sim=sim,
                sf_x=(P.x.quantile(.16), P.x.median(), P.x.quantile(.84)))


def bz_notes(root, Bz, used, box, n_tpl, ew, Z4, path):
    L = []
    say = L.append
    obs_p = os.path.join(root, OBS_SLOPES_CSV)
    say("# fig_regulator_bz: b(z) with true gas-phase O/H"); say("")
    say("## Definitions"); say("")
    say("- Files: output/<sim>/omega_feasibility/forward_epochs_bulk/snap_NNN.npz (forward_epochs --stage bulk).")
    say(f"- Sample per epoch: centrals with >= {C.N_STAR_MIN} stars, sSFR >= {SF_FACTOR}/t_H (forward_epochs pool), "
        f">= {BZ_MIN_SFGAS} star-forming gas particle, M_H2 > 0. No young-particle cut (the bulk files do not store "
        "n_young), so at z~6-8 the sample is larger than the 223 of the headline.")
    say("- O/H: TRUE gas-phase, SFR-weighted over the star-forming gas (p_oh12_sfr). Delta = O/H minus the running "
        f"median at fixed M* ({BZ_REL_K} rank neighbours; non-parametric so the curved low-z MZR does not leak into b).")
    say(f"- x = log(1.36 M_H2/M*) as in the headline.")
    say(f"- OMEGA-like (check): pool galaxies whose main-sequence offset dms (log SFR - median at fixed M*, "
        f"forward_epochs) lies in the 2.5-97.5 % range of the forward_cohorts OMEGA-box members at 026/030/036 "
        f"(N = {n_tpl}): dms in [{box[0]:+.2f}, {box[1]:+.2f}] dex.")
    miss = sorted({s for (l, s), v in used.items() if v is None})
    say("- Snapshots used: " + "; ".join(f"z~{l} {C.SIMS[s]} {v:03d}" for (l, s), v in used.items() if v is not None)
        + ".")
    if miss:
        say(f"- **Missing: {', '.join(C.SIMS[s] for s in miss)} bulk files** (forward_epochs bulk has only been run for "
            f"m25n512). Until they exist, z <= 3 uses m25n512 ({BZ_FALLBACK}) and the z~4 overlap check is not "
            "possible. To add m100n1024: run forward_epochs --stage bulk --sims cis100 for the snapshots "
            f"{sorted({v[1]['cis100'] for v in BZ_EPOCHS.values() if 'cis100' in v[1]})} (a few hours, heavy: "
            "m100 particle reads).")
    say("")
    say("## b(z)"); say("")
    T = Bz.drop(columns="_boot").copy()
    T["b [16,84]"] = [f"{r.b:+.3f} [{r.b16:+.3f}, {r.b84:+.3f}]" for r in T.itertuples()]
    T["Theil-Sen [16,84]"] = [f"{r.b_ts:+.3f} [{r.b_ts16:+.3f}, {r.b_ts84:+.3f}]" for r in T.itertuples()]
    say(_md(T[["sample", "epoch", "run", "snap", "z", "t_gyr", "N", "logM50", "b [16,84]", "Theil-Sen [16,84]", "sigma",
           "rho", "p"]].round(3))); say("")
    H = headline_bz(Bz)
    # significance of change: adjacent differences from the bootstraps
    say("### Does b change with z?"); say("")
    zs, bs, ss = H.z.to_numpy(), H.b.to_numpy(), 0.5 * (H.b84 - H.b16).to_numpy()
    w = 1 / ss ** 2
    c, cov = np.polyfit(np.log10(1 + zs), bs, 1, w=np.sqrt(w), cov="unscaled")
    chi2 = float(np.sum(w * (bs - np.average(bs, weights=w)) ** 2))
    from scipy.stats import chi2 as CH
    say(f"- Weighted mean b = {np.average(bs, weights=w):+.3f}; chi2 of a constant b = {chi2:.1f} for {len(bs) - 1} "
        f"dof (p = {CH.sf(chi2, len(bs) - 1):.2g}).")
    say(f"- Linear trend in log(1+z): db/dlog(1+z) = {c[0]:+.3f} +- {np.sqrt(cov[0, 0]):.3f} "
        f"({abs(c[0]) / np.sqrt(cov[0, 0]):.1f} sigma); positive = b less negative (weaker dilution) at high z.")
    bo = H["_boot"].to_dict()
    adj = []
    idx = list(H.index)
    for i, j in zip(idx[:-1], idx[1:]):
        db = bo[j] - bo[i]
        adj.append((H.loc[i, "epoch"], H.loc[j, "epoch"], H.loc[j, "b"] - H.loc[i, "b"], np.std(db)))
    for a_, b_, d_, s_ in adj:
        say(f"  - z~{a_} -> z~{b_}: Delta b = {d_:+.3f} +- {s_:.3f} ({abs(d_) / s_:.1f} sigma)")
    k = int(np.argmax([abs(d_) / s_ for *_, d_, s_ in adj]))
    say(f"- Largest change: between z~{adj[k][0]} and z~{adj[k][1]} ({abs(adj[k][2]) / adj[k][3]:.1f} sigma).")
    say("- Across all epochs sigma(z) of the relation: " + ", ".join(f"z~{r.epoch} {r.sigma:.3f}" for r in H.itertuples())
        + " dex.")
    say("- Direction: no monotonic trend (the log(1+z) slope is consistent with zero); b is negative at every epoch "
        "(more gas, lower O/H at fixed M*), steepest at z~7-8 and z~1-0.4, shallowest at z~2. The scatter sigma(z) "
        "grows steadily from 0.07 dex at z>=6 to 0.16 dex at z~0.4.")
    say("- **Mass caveat.** Every epoch here is m25n512 (median log M* 8.0-8.6): b(z) is a dwarf-galaxy track. Low-z "
        "observed slopes (and the ALMA QGs at log M* ~ 10.9) refer to log M* >= 9.5-10 galaxies, which need the "
        "m100n1024 bulk files before any comparison.")
    say("- The OMEGA-like (dms-box) sample is steeper than the full pool at most epochs (z~2-1 most clearly), i.e. the "
        "high-sSFR side of the main sequence dilutes more strongly; at z~6-8 the two agree within ~2 sigma.")
    say("")
    say("## Measured T_e O/H: where [OIII]4363 is reliable"); say("")
    say(f"- Proposed threshold: EW0([OIII]4363) >= {EW4363_MIN:g} A (intrinsic, no dust; roughly the depth of the "
        "OMEGA/JADES 4363 detections). Fraction of the headline sample above it: "
        + ", ".join(f"z~{k}: {v[0]:.0%} of {v[1]} (median EW0 {v[2]:.1f} A)" for k, v in sorted(ew.items(), reverse=True))
        + ".")
    say("- Below z~6 there are no mock spectra (lines.py / spectra.py were run at z~8/7/6 only), so b(z) uses true O/H "
        "everywhere, as asked, and the T_e and strong-line checks at z <= 3 need the line + spectra stages on those "
        "snapshots (cluster; not cheap: build_catalogue stars/allstars + lines + spectra per snapshot). Not done.")
    say("")
    say("## Observed gas-metallicity slopes"); say("")
    if os.path.exists(obs_p):
        say(f"- {OBS_SLOPES_CSV}: plotted (black diamonds).")
    else:
        say(f"- {OBS_SLOPES_CSV} not provided: no observed slopes plotted or compared (none typed in).")
    say("")
    say(f"## z~0.4 plane with the ALMA QGs (fig_regulator_z04, {C.SIMS[Z4['sim']]} snapshot {Z4['snap']:03d}, "
        f"z = {Z4['z']:.3f})"); say("")
    a = Z4["alma"]; qa = a[a.qg]
    say(f"- SIMBA SF centrals: N = {Z4['N']}, b = {Z4['st']['ols']['b']:+.3f} [{Z4['st']['ols']['lo']:+.3f}, "
        f"{Z4['st']['ols']['hi']:+.3f}], x 16/50/84 % = " + " / ".join(f"{v:+.2f}" for v in Z4["sf_x"]) + ".")
    say(f"- ALMA QGs (hc*, jw*; N = {len(qa)}): log M_mol/M* (M_mol includes He, as x) 16/50/84 % = "
        + " / ".join(f"{v:+.2f}" for v in qa.x.quantile([.16, .5, .84])) + "; drawn as ticks on the bottom axis "
        "(x only: the 12+log(O/H) column of the ALMA table is not a gas-phase measurement, per the user, and is not "
        f"used). The {int((~a.qg).sum())} ctrl rows are left out.")
    if len(Z4["q"]):
        say(f"- For reference, SIMBA quiescent centrals with log M* >= 10.3 at the same snapshot (N = {len(Z4['q'])}): "
            "x median " + f"{Z4['q'].x.median():+.2f}" + " (M_H2 > 0 only).")
    say("- 'Off the equilibrium branch': the QGs are not star-forming, so the regulator relation (fitted on SF "
        "centrals) does not describe them; their x is shown only to place their gas reservoirs against the branch.")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"-> {path}")


def bz_stage(root, out, usetex):
    figdir = os.path.join(out, "figures"); os.makedirs(figdir, exist_ok=True)
    Bz, tabs, used, box, n_tpl = bz(root, figdir, usetex)
    obs_p = os.path.join(root, OBS_SLOPES_CSV)
    bz_figure(Bz, figdir, usetex, pd.read_csv(obs_p) if os.path.exists(obs_p) else None)
    ew = ew4363_fraction(root)
    k04 = ("0.4", "cis100") if ("0.4", "cis100") in tabs else ("0.4", BZ_FALLBACK)
    Z4 = z04_figure(tabs[k04], k04[1], root, figdir, usetex)
    Bz.drop(columns="_boot").to_csv(os.path.join(out, "regulator_bz.csv"), index=False)
    bz_notes(root, Bz, used, box, n_tpl, ew, Z4, os.path.join(out, "regulator_bz_notes.md"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["check", "figure", "bz"])
    ap.add_argument("--root", default=C.REPO)
    ap.add_argument("--outdir", default=None, help="default <root>/output/omega_feasibility")
    ap.add_argument("--no-tex", action="store_true")
    a = ap.parse_args(argv)
    out = a.outdir or os.path.join(a.root, "output", "omega_feasibility")
    if a.stage == "check":
        check(a.root, os.path.join(out, "regulator_check.md"))
    elif a.stage == "bz":
        bz_stage(a.root, out, not a.no_tex)
    else:
        R = figure(a.root, os.path.join(out, "figures"), not a.no_tex)
        write_notes(R, os.path.join(out, "regulator_notes.md"), "figures/fig_regulator.pdf")


if __name__ == "__main__":
    main()
