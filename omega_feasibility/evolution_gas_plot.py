"""evolution_gas_plot: the OMEGA-like cohort followed forward, gas fraction + abundances + fate on one cosmic-time axis.

Pure reads (nothing is recomputed from the simulation): the forward_cohorts products of cis25 (members, control draws,
tracks, collected particle abundances), the forward_epochs bulk files (every galaxy of every snapshot with its true
gas-phase O/H, C/O, N/O: the reference for the fixed-O/H and fixed-M* checks), the ALMA table and one catalogue header
(the run's cosmology, for the redshift axis beyond the tracked snapshots).

Cohort, states and members are forward_cohorts' own (imported, not re-implemented): OMEGA-like = the 2 sigma box, pooled
over z_sel = 8/7/6 with every branch counted once at its earliest selection (dedup, N = 41); star-forming = sSFR >=
0.2/t_H; quenched = dispersion-dominated + disky + unclassified; merged / lost absorbing. Quantities are
forward_cohorts.quantities(): M_H2/M* with M_H2 = caesar masses.H2 x 1.36; true O/H, C/O, N/O = SFR-weighted star-forming
gas where the galaxy has any, else mass-weighted over all its gas.

    python -m omega_feasibility.evolution_gas_plot --root <repo> [--path-prefix <mount of the catalogue host>]

-> output/omega_feasibility/figures/fig_omega_evolution_gas.{pdf,png} + fig_omega_evolution_gas_notes.md
"""
import argparse
import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import shutil
import sys
import tempfile

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omega_feasibility import config as C  # noqa: E402
from omega_feasibility import forward_cohorts as FC  # noqa: E402
from omega_feasibility.make_statement_figure_v2 import sim_paths  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# knobs
# ─────────────────────────────────────────────────────────────────────────────
SIM = "cis25"
NMIN = 3                      # a branch is drawn / tabulated at a snapshot only with >= NMIN members (control: per draw)
K_NN = 10                     # fixed-O/H and fixed-M* checks: the K_NN nearest star-forming pool galaxies
Y_LO, Y_HI = -3.5, 0.6        # top panel, log M_H2/M*
T_LIM = (0.45, 15.0)          # Gyr (0.45: more room for the z~6-8 strip)
Z_TOP = [10, 8, 6, 4, 3, 2, 1, 0.5]
T_TICKS = [0.5, 1, 2, 5, 10]
MEGATRON_ZMIN = 8.5
OMEGA_Z = (6.0, 8.0)
ALMA_CSV = "ALMAC11_sed_ism_modeling_results.csv"
ALMA_DX = 1.06                # the ALMA star sits at t(last snapshot) x ALMA_DX, just right of the track ends
MID_REF = "branch"            # middle panel reference: "branch" (cohort SF median) or "fixed_oh" (K_NN SF pool at same O/H)
CTRL_LINES = "auto"           # "auto": drawn unless the control medians lie within CTRL_TOL dex of the OMEGA-like
                              # medians at >= 90 % of the snapshots, for both branches; True / False force it
CTRL_TOL = 0.15
RAI_RB_CSV = "data/rai_rb26_burst_lull.csv"   # Rai & Roberts-Borsani (2026) lull / bursty composites per sample
                              # (OMEGA, MEGATRON) and quantity; Δ = lull - bursty, errors = the two opposite sides in
                              # quadrature (none when the source gives none). Missing file = left out
RAI_RB_DT = {"OMEGA": 3}      # Myr: OMEGA composites used (SFR-excess Δt; the N/O contrast nearly vanishes at 20 Myr)
EW_LULL, EW_BURST = 100.0, 150.0   # A: Rai & Roberts-Borsani EW0(Hb) bins, lull < EW_LULL, burst >= EW_BURST
EW_NMIN = 10                  # below this many galaxies in a bin, the per-z median EW0(Hb) split is reported as well
SIMBA_NO_MOCK, SIMBA_CO_MOCK = "logNO_uv", "logCO_icfU"   # observers' methods (UV N/O, ICF(U) C/O)
SIMBA_NO_TRUE, SIMBA_CO_TRUE = "logNO_sfr", "logCO_sfr"
ALIVE = (0, 1, 2, 3)          # every surviving member, whatever its state
K_RUN = 31                    # fixed-O/H / fixed-M* check on the 223: running median of N/O (C/O) over the K_RUN
                              # galaxies nearest in O/H (M*); K_MATCH burst galaxies nearest in O/H per lull galaxy
K_MATCH = 3
STRAT_W = {"oh": 0.1, "m": 0.25}   # dex: bin widths of the stratified estimator (O/H, M*); a bin counts with >= 3 + 3
FATE_COL = {"sf": "#0072B2", "q": "#D55E00", "merged": "#9a9a9a"}   # individual tracks, by the state at Z_COLOUR
STRIP_POS = (0.14, 0.38, 0.62, 0.86)   # strip markers, fraction of the strip width (log time), STRIP_MARKERS order
STRIP_FIXED = "fixed O/H (3-NN match)"   # the SIMBA fixed-O/H marker in the strip (EW bins, mock lines)
Z_COLOUR = 0.41               # tracks coloured by the state at the snapshot nearest this z
Z_COLOUR_LAB = "0.4"          # as written in the legend
DRAW_MERGERS = False          # False: galaxies that merge before z = 0.41 get no individual track (the median keeps them)
LB_SMOOTH = 5                 # middle panel: running median over this many snapshots (raw values in the notes)
LB_NBOOT = 500                # bootstrap of the per-snapshot lull - burst split (whole set resampled, split redone)
STRIP_SAMPLES = [("OMEGA", "o", True), ("SIMBA", "o", False), ("MEGATRON", "s", False)]   # name, marker, filled
STRIP_MARKERS = [("OMEGA", "o", True, "OMEGA"), ("SIMBA", "o", False, "SIMBA"),          # strip key, marker, filled,
                 ("SIMBA_fixedOH", "D", False, "SIMBA, fixed O/H"), ("MEGATRON", "s", False, "MEGATRON")]   # legend
STRIP_MS = 6.0
TQ_DT = (0.5, 1.0)            # Gyr after the first quiescent snapshot, for the jump-timing table
# layout (research statement, full page width)
FIGSIZE = (7.0, 5.0)          # in
HEIGHTS = (3, 2, 0.8)
FS = 9.0                      # base font size (labels FS + 0.5)
TRACK_LW, TRACK_ALPHA = 0.6, 0.5
LEG_T = 1.0                   # Gyr: left edge of the top-panel legend
MID_YLIM = (-0.2, 0.75)       # widened automatically if a marker, error bar or band does not fit
MID_YTICKS = (0, 0.25, 0.5)
LB_BAND_ALPHA = 0.15
LB_IN_STRIP = True            # middle-panel lines start with the tracks (inside the strip, behind the markers)
FATE_LAB_T = {"sf": (1.2, 2.5), "q": (4.0, 7.0), "merged": (4.0, 7.0)}   # Gyr windows for the in-place fate labels

COL = {"sf": "#0072B2", "q": "#D55E00", "merged": "#a6a6a6", "lost": "#4d4d4d"}
COL_AB = {"no": "#3b3b3b", "co": "#AA3377"}   # middle panel: quenched N/O (dark grey + band), C/O (wine); both solid
ALMA_COL = "#009E73"
COH_COL, TRACK_COL = "#1f1f1f", "#c4c4c4"   # cohort median / individual tracks (states only in the fate strip)
INK, MUTED = "#222222", "#6b6b6b"
BAND = {"megatron": "#e9e9e9", "omega": "#fbf1c0"}
Q_CODES, SF_CODES = (1, 2, 3), (0,)


# ─────────────────────────────────────────────────────────────────────────────
# data
# ─────────────────────────────────────────────────────────────────────────────

def load(root, prefix):
    mem, ctrl = FC.load_members(root, SIM)
    T = FC.load_tracks(root, SIM)
    if "p_logNO_sfr" not in T:
        sys.exit("forward_cohorts_particles.npz missing: the abundances need the particles + collect stages")
    r0 = FC.start_rows(T, mem)
    G0 = FC.cohorts(mem, ctrl, SIM)
    G = {k: [FC.dedup(T, r0, d) for d in G0[k]] for k in ("omega", "control")}
    code = FC.classify(T)
    Q = FC.quantities(T, mem)
    row = {int(s): i for i, s in enumerate(T["snaps"])}
    r04 = row[FC.SNAP_Z04]
    p = sim_paths(root, SIM, prefix)(FC.SNAP_Z04)
    try:
        with h5py.File(p, "r") as f:
            attrs = dict(f["simulation_attributes"].attrs)
    except OSError as e:
        sys.exit(f"cannot read the catalogue header for the run cosmology ({p}): {e}; pass --path-prefix")
    cosmo, _ = FC.cosmology(attrs)
    dt_chk = float(np.abs(cosmo.age(T["z"]).value - T["t_gyr"]).max())
    return dict(mem=mem, T=T, r0=r0, G=G, G0=G0, code=code, Q=Q, r04=r04, cosmo=cosmo, dt_chk=dt_chk,
                done=set(int(s) for s in np.load(os.path.join(FC.od(root, SIM), "forward_cohorts_particles.npz"))["snaps_done"]))


_BULK = {}


def bulk_ref(root, sn):
    """Star-forming pool of the whole box at snapshot sn (centrals, >= 30 stars, sSFR >= 0.2/t_H), with the same
    abundance rule as forward_cohorts.quantities()."""
    if sn in _BULK:
        return _BULK[sn]
    p = os.path.join(FC.od(root, SIM), "forward_epochs_bulk", f"snap_{sn:03d}.npz")
    if not os.path.exists(p):
        _BULK[sn] = None
        return None
    B = dict(np.load(p))
    ms = B["c_mstar"].astype(float)
    with np.errstate(all="ignore"):
        ssfr_th = B["c_sfr"] / ms * float(B["tH"])
    sfg = B["p_n_sfgas"] > 0
    ab = {a: np.where(sfg, B[f"p_{a}_sfr"], B[f"p_{a}_mw"]).astype(float) for a in ("oh12", "logCO", "logNO")}
    ok = ((B["c_central"] == 1) & (B["c_nstar"] >= FC.N_STAR_POOL) & (ssfr_th >= FC.SF_FACTOR)
          & np.isfinite(ab["oh12"]) & np.isfinite(ab["logNO"]) & np.isfinite(ab["logCO"]))
    _BULK[sn] = dict(oh=ab["oh12"][ok], no=ab["logNO"][ok], co=ab["logCO"][ok], lm=np.log10(ms[ok]), n=int(ok.sum()))
    return _BULK[sn]


def knn_delta(x, no, co, ref, key):
    """N/O and C/O minus the median of the K_NN reference galaxies nearest in `key` (oh or lm); + median |dx|."""
    out = np.full((len(x), 3), np.nan)
    if ref is None or ref["n"] < K_NN:
        return out
    for i, v in enumerate(x):
        if not np.isfinite(v):
            continue
        j = np.argsort(np.abs(ref[key] - v))[:K_NN]
        out[i] = no[i] - np.median(ref["no"][j]), co[i] - np.median(ref["co"][j]), np.median(np.abs(ref[key][j] - v))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# statistics
# ─────────────────────────────────────────────────────────────────────────────

def lin_pct_log(v):
    """16/50/84 % of a linear quantity with zeros included (forward_cohorts.pctl), then log10 (zero -> -inf)."""
    p = FC.pctl(v)
    with np.errstate(divide="ignore"):
        return np.log10(p)


def branch_tracks(D, draws, codes):
    """Per snapshot: N (mean per draw), log M_H2/M* 16/50/84 % (zeros included), zero-gas fraction."""
    T, code, Q = D["T"], D["code"], D["Q"]
    idx = np.concatenate(draws); nd = len(draws)
    ns = len(T["snaps"])
    n = np.zeros(ns); P = np.full((ns, 3), np.nan); fz = np.full(ns, np.nan)
    for r in range(ns):
        m = np.isin(code[r, idx], codes)
        n[r] = m.sum() / nd
        v = Q["f_h2"][r, idx][m]; v = v[np.isfinite(v)]
        if len(v):
            fz[r] = np.mean(v <= 0)
        if n[r] >= NMIN and len(v):
            P[r] = lin_pct_log(v)
    return n, P, fz


def abundance_offsets(D, root, draws):
    """Per snapshot, the quenched branch's Delta log(N/O), Delta log(C/O): against the cohort's own star-forming median
    (the panel), against the K_NN SF pool galaxies at the same true O/H, and at the same M*."""
    T, code, Q = D["T"], D["code"], D["Q"]
    idx = np.concatenate(draws); nd = len(draws)
    rows = []
    for r, sn in enumerate(T["snaps"]):
        sn = int(sn)
        if sn not in D["done"]:
            continue
        c = code[r, idx]
        no, co, oh, lm = (Q[k][r, idx] for k in ("logNO_p", "logCO_p", "oh12_p", "log_mstar"))
        fin = np.isfinite(no) & np.isfinite(co)
        msf, mq = np.isin(c, SF_CODES) & fin, np.isin(c, Q_CODES) & fin
        rec = dict(snap=sn, z=float(T["z"][r]), t=float(T["t_gyr"][r]), n_sf=msf.sum() / nd, n_q=mq.sum() / nd)
        if rec["n_sf"] >= NMIN:
            rec["no_sf"], rec["co_sf"] = np.median(no[msf]), np.median(co[msf])
            # spread of the star-forming branch about its own median
            rec["sfno_16"], rec["sfno_84"] = np.percentile(no[msf] - rec["no_sf"], [16, 84])
            rec["sfco_16"], rec["sfco_84"] = np.percentile(co[msf] - rec["co_sf"], [16, 84])
        if rec["n_sf"] >= NMIN and rec["n_q"] >= NMIN:
            dno, dco = no[mq] - rec["no_sf"], co[mq] - rec["co_sf"]
            rec.update(zip(("dno_16", "dno_50", "dno_84"), np.percentile(dno, [16, 50, 84])))
            rec.update(zip(("dco_16", "dco_50", "dco_84"), np.percentile(dco, [16, 50, 84])))
            rec["no_q"], rec["co_q"], rec["oh_q"], rec["oh_sf"] = (np.median(no[mq]), np.median(co[mq]),
                                                                   np.median(oh[mq]), np.median(oh[msf]))
            rec["f_q_mw"] = float(np.mean(T["p_n_sfgas"][r, idx][mq] <= 0))   # quenched values from all gas (no SF gas)
            ref = bulk_ref(root, sn)
            if ref is not None:
                rec["n_ref"] = ref["n"]
                for tag, key, x in (("oh", "oh", oh), ("m", "lm", lm)):
                    k = knn_delta(x[mq], no[mq], co[mq], ref, key)
                    rec.update(zip((f"dno_{tag}_16", f"dno_{tag}_50", f"dno_{tag}_84"), np.nanpercentile(k[:, 0], [16, 50, 84])))
                    rec.update(zip((f"dco_{tag}_16", f"dco_{tag}_50", f"dco_{tag}_84"), np.nanpercentile(k[:, 1], [16, 50, 84])))
                    rec[f"dx_{tag}"] = np.nanmedian(k[:, 2])
                    # the cohort's own SF branch against the same reference (should sit near 0)
                    ks = knn_delta(x[msf], no[msf], co[msf], ref, key)
                    rec[f"dno_{tag}_sf"], rec[f"dco_{tag}_sf"] = np.nanmedian(ks[:, 0]), np.nanmedian(ks[:, 1])
        rows.append(rec)
    return pd.DataFrame(rows)


def jump_timing(D, root, draws):
    """N/O of each member at the last SF snapshot before its first quench, at the first quiescent one, and TQ_DT Gyr
    after (nearest snapshot, only while the galaxy is alive; merged later = dropped at that stage)."""
    T, code, Q = D["T"], D["code"], D["Q"]
    t = T["t_gyr"]; r04 = D["r04"]
    stages = ["last SF", "first Q"] + [f"+{d:g} Gyr" for d in TQ_DT]
    rec = []
    for k, dr in enumerate(draws):
        for m, rq in FC.quench_rows(code, D["r0"], dr, r04, persist=1):
            if rq < 0:
                continue
            rr = [rq - 1, rq] + [int(np.abs(t - (t[rq] + d)).argmin()) for d in TQ_DT]
            tgt = [t[rq - 1], t[rq]] + [t[rq] + d for d in TQ_DT]
            for st, r, tt in zip(stages, rr, tgt):
                if (r > r04 or code[r, m] > 3 or abs(t[r] - tt) > 0.15 or int(T["snaps"][r]) not in D["done"]):
                    continue
                no, co, oh, lm = (float(Q[q][r, m]) for q in ("logNO_p", "logCO_p", "oh12_p", "log_mstar"))
                ref = bulk_ref(root, int(T["snaps"][r]))
                ko = knn_delta(np.array([oh]), np.array([no]), np.array([co]), ref, "oh")[0]
                rec.append(dict(draw=k, member=m, stage=st, t_q=float(t[rq]), z_q=float(T["z"][rq]),
                                state=int(code[r, m]), no=no, co=co, oh=oh, dno_oh=ko[0], dco_oh=ko[1]))
    J = pd.DataFrame(rec)
    if not len(J):
        return J, None
    pre = {(r.draw, r.member): (r.no, r.co) for r in J[J.stage == "last SF"].itertuples()}
    J["dno_pair"] = [r.no - pre.get((r.draw, r.member), (np.nan, np.nan))[0] for r in J.itertuples()]
    J["dco_pair"] = [r.co - pre.get((r.draw, r.member), (np.nan, np.nan))[1] for r in J.itertuples()]
    nd = len(draws)
    S = J.groupby("stage", sort=False).agg(N=("no", lambda x: np.isfinite(x).sum() / nd), no=("no", "median"),
                                           dno_pair=("dno_pair", "median"), dno_oh=("dno_oh", "median"),
                                           co=("co", "median"), dco_pair=("dco_pair", "median"),
                                           dco_oh=("dco_oh", "median"),
                                           f_still_q=("state", lambda s: np.mean(np.isin(s, Q_CODES))))
    return J, S.reindex(stages)


def fractions_at(D, draws, rows):
    """forward_cohorts' state fractions at per-member rows (control: mean over draws)."""
    per = []
    for dr in draws:
        v = FC.state_at(D["code"], rows, dr)
        n = np.sum(v >= 0)
        per.append([np.sum(v == k) / max(n, 1) for k in range(len(FC.STATES))])
    return dict(zip(FC.STATES, np.mean(per, 0)))


def parse_md(path):
    """The baseline fraction rows (OMEGA-like) and the M_H2/M* medians (omega sf / q) of forward_cohorts.md (m25n512)."""
    txt = open(path).read()
    s = txt[txt.index("## m25n512"):]
    s = s[:s.index("## m25n512: star")] if "## m25n512: star" in s else s
    fr, qu = {}, {}
    fsec = s[s.index("### State fractions after selection (baseline)"):s.index("### Checks")]
    for blk in fsec.split("**")[1::2]:
        body = fsec.split(f"**{blk}**")[1]
        line = [ln for ln in body.splitlines() if ln.startswith("| OMEGA-like (2 sigma box) |")][0]
        cells = [c.strip() for c in line.strip("|").split("|")]
        fr[blk.replace("dt", "Δt")] = {st: float(cells[2 + k].split()[0]) for k, st in enumerate(FC.STATES)}
    qsec = s[s.index("### Quantities by current state"):]
    qsec = qsec[:qsec.index("### ALMA")] if "### ALMA" in qsec else qsec
    parts = qsec.split("\n**")[1:]
    for p in parts:
        head = p.split("**")[0]
        sn = int(head.split("snapshot ")[1].split(",")[0])
        lines = p.splitlines()
        hdr = [ln for ln in lines if ln.startswith("| cohort | state |")][0]
        cols = [c.strip() for c in hdr.strip("|").split("|")]
        j = cols.index("M_H2/M* (x1.36 He)")
        for ln in lines:
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if len(cells) == len(cols) and cells[0] == "omega" and cells[1] in ("sf", "q"):
                v = cells[j].split()[0]
                qu[(sn, cells[1])] = (-np.inf if v == "zero" else float(v.replace("10^", "")), float(cells[2]))
    return fr, qu


# ─────────────────────────────────────────────────────────────────────────────
# figure
# ─────────────────────────────────────────────────────────────────────────────

def rai_load(root):
    """{sample: {quantity: (Δ, err_up, err_dn)}} with Δ = lull - bursty; err_up = sqrt(up_lull^2 + dn_burst^2),
    err_dn = sqrt(dn_lull^2 + up_burst^2) (NaN when the source gives no errors); '_raw' / '_binning' / '_source' per
    sample. None if the file is absent."""
    p = os.path.join(root, RAI_RB_CSV)
    if not os.path.exists(p):
        return None
    t = pd.read_csv(p)
    out = {}
    for smp, ts in t.groupby("sample", sort=False):
        if smp in RAI_RB_DT:
            ts = ts[ts.dt_myr == RAI_RB_DT[smp]]
        o = {"_raw": ts, "_binning": "; ".join(sorted(set(ts.binning.astype(str)))),
             "_source": "; ".join(sorted(set(ts.source.astype(str))))}
        for q, g in ts.groupby("quantity"):
            L, B = g[g.composite == "lull"].iloc[0], g[g.composite == "bursty"].iloc[0]
            o[q] = (L.value - B.value, float(np.hypot(L.err_up, B.err_dn)), float(np.hypot(L.err_dn, B.err_up)))
        out[smp] = o
    return out


def strip_points(R):
    """(sample, ratio) -> (Δ, err_up, err_dn) for the OMEGA-strip markers; SIMBA = the mock-line value."""
    pts = {}
    for smp, _, _ in STRIP_SAMPLES:
        for q, key in (("no", "logNO"), ("co", "logCO")):
            if smp == "SIMBA":
                pts[(smp, q)] = R["slb"]["pooled"][f"{q}_mock"]
                pts[("SIMBA_fixedOH", q)] = R["slb"]["fixed"]["EW0(Hb) bins"]["rows"][STRIP_FIXED][f"{q}_mock"]
            elif R["rai"] and smp in R["rai"] and key in R["rai"][smp]:
                pts[(smp, q)] = R["rai"][smp][key]
    return pts


def simba_lull_burst(root, rng, nboot=2000):
    """SIMBA's own lull - burst at z~6-8: the resolved star-forming centrals with mock spectra (regulator_plot's
    headline sample, pop & obs_ok), split by EW0(Hb) into Rai & Roberts-Borsani's bins. Δ = median(lull) -
    median(burst), bootstrap 68 % (each bin resampled). Mock-line (observers' methods) and true abundances."""
    from omega_feasibility import regulator_plot as RP
    d, _, _ = RP.load(root)
    P = d[d["pop"] & d.obs_ok]
    li = pd.read_csv(os.path.join(FC.od(root, SIM), "omega_lines.csv"))[["z_target", "galaxy_id", SIMBA_NO_MOCK,
                                                                         SIMBA_CO_MOCK]]
    P = P.merge(li, on=["z_target", "galaxy_id"], how="left")
    cols = {"no_mock": SIMBA_NO_MOCK, "co_mock": SIMBA_CO_MOCK, "no_true": SIMBA_NO_TRUE, "co_true": SIMBA_CO_TRUE,
            "oh_te": "oh12_te", "oh_true": "oh12_sfr"}

    def delta(L, B):
        o = {}
        for k, c in cols.items():
            a, b = L[c].dropna().to_numpy(float), B[c].dropna().to_numpy(float)
            if len(a) < 2 or len(b) < 2:
                o[k] = (np.nan, np.nan, np.nan); continue
            v = np.median(a) - np.median(b)
            bs = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(nboot)]
            lo, hi = np.percentile(bs, [16, 84])
            o[k] = (float(v), float(hi - v), float(v - lo))
        return o

    lull, burst = P.ew_Hb < EW_LULL, P.ew_Hb >= EW_BURST
    out = dict(N=len(P), n_z=P.groupby("z_target").size().to_dict(),
               n_bins={zt: (int((g.ew_Hb < EW_LULL).sum()), int(((g.ew_Hb >= EW_LULL) & (g.ew_Hb < EW_BURST)).sum()),
                            int((g.ew_Hb >= EW_BURST).sum()), float(g.ew_Hb.median()))
                       for zt, g in P.groupby("z_target")},
               n_pool=(int(lull.sum()), int((~lull & ~burst).sum()), int(burst.sum())),
               f_z8=(float((P[lull].z_target == 8).mean()), float((P[burst].z_target == 8).mean())),
               pooled=delta(P[lull], P[burst]),
               per_z={zt: delta(g[g.ew_Hb < EW_LULL], g[g.ew_Hb >= EW_BURST]) for zt, g in P.groupby("z_target")})
    # the forward clock's split (no EW forward): per-z median SFR10/SFR100 (true, star ages) on the same galaxies
    lowb = P.groupby("z_target").burst.transform("median") > P.burst
    out["ratio_split"] = delta(P[lowb & P.burst.notna()], P[~lowb & P.burst.notna()])
    # median split within each z (always reported as a check; the fallback when a bin has < EW_NMIN galaxies)
    below = P.groupby("z_target").ew_Hb.transform("median") > P.ew_Hb
    out["median_split"] = delta(P[below], P[~below])
    out["small_bin"] = bool(min(out["n_pool"][0], out["n_pool"][2]) < EW_NMIN or
                            any(min(v[0], v[2]) < EW_NMIN for v in out["n_bins"].values()))
    out["fixed"] = fixed_controls(P, {"EW0(Hb) bins": (lull, burst), "SFR10/SFR100 per-z median split":
                                      (lowb & P.burst.notna(), ~lowb & P.burst.notna())}, rng, nboot)
    return out


def fixed_controls(P, splits, rng, nboot):
    """Lull - burst on the 223 as plotted, at fixed O/H and at fixed M*. Two estimators each: (i) residuals from the
    running median of the ratio over the K_RUN galaxies of the whole 223 nearest in x, then median(lull) -
    median(burst) of the residuals; (ii) each lull galaxy minus the median of its K_MATCH nearest burst galaxies in x,
    median over the lull galaxies. x = O/H on the same footing as the ratio (Te O/H for the mock lines, true O/H for
    the true values) or log M*. Bootstrap 68 %."""
    P = P.copy()
    P["lm"] = np.log10(P.mstar.astype(float))
    Y = {"no_mock": (SIMBA_NO_MOCK, "oh12_te"), "co_mock": (SIMBA_CO_MOCK, "oh12_te"),
         "no_true": (SIMBA_NO_TRUE, "oh12_sfr"), "co_true": (SIMBA_CO_TRUE, "oh12_sfr")}

    def run_resid(y, x):
        r = np.full(len(y), np.nan)
        ok = np.isfinite(y) & np.isfinite(x)
        xo, yo = x[ok], y[ok]
        for i in np.where(ok)[0]:
            j = np.argsort(np.abs(xo - x[i]))[:K_RUN]
            r[i] = y[i] - np.median(yo[j])
        return r

    def boot2(a, b):
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        v = np.median(a) - np.median(b)
        bs = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(nboot)]
        lo, hi = np.percentile(bs, [16, 84])
        return (float(v), float(hi - v), float(v - lo))

    def match(yl, xl, yb, xb):
        okb = np.isfinite(yb) & np.isfinite(xb); yb, xb = yb[okb], xb[okb]
        ii = [i for i in range(len(yl)) if np.isfinite(yl[i]) and np.isfinite(xl[i])]
        nn = [np.argsort(np.abs(xb - xl[i]))[:K_MATCH] for i in ii]
        d = np.array([yl[i] - np.median(yb[j]) for i, j in zip(ii, nn)])
        dist = np.array([np.median(np.abs(xb[j] - xl[i])) for i, j in zip(ii, nn)])
        v = np.median(d)
        bs = [np.median(rng.choice(d, len(d))) for _ in range(nboot)]
        lo, hi = np.percentile(bs, [16, 84])
        return (float(v), float(hi - v), float(v - lo)), (float(np.median(dist)), float(np.mean(dist > 0.2)))

    def strat(yl, xl, yb, xb, w):
        """lull - burst within x bins of width w holding >= 3 of each, weighted by the lull count; + covered fraction."""
        edges = np.arange(np.floor(np.nanmin(np.r_[xl, xb]) / w) * w, np.nanmax(np.r_[xl, xb]) + w, w)

        def one(yl, xl, yb, xb):
            num = den = 0.0
            for a, b in zip(edges[:-1], edges[1:]):
                il = np.isfinite(yl) & (xl >= a) & (xl < b); ib = np.isfinite(yb) & (xb >= a) & (xb < b)
                if il.sum() >= 3 and ib.sum() >= 3:
                    num += il.sum() * (np.median(yl[il]) - np.median(yb[ib])); den += il.sum()
            return (num / den if den else np.nan), den / max(np.isfinite(yl).sum(), 1)
        v, cov = one(yl, xl, yb, xb)
        bs = []
        for _ in range(nboot // 4):
            i, j = rng.integers(0, len(yl), len(yl)), rng.integers(0, len(yb), len(yb))
            bs.append(one(yl[i], xl[i], yb[j], xb[j])[0])
        lo, hi = np.nanpercentile(bs, [16, 84])
        return (float(v), float(hi - v), float(v - lo)), float(cov)

    res = {}
    for k, (yc, xo) in Y.items():
        y = P[yc].to_numpy(float)
        P[f"r_oh_{k}"] = run_resid(y, P[xo].to_numpy(float))
        P[f"r_m_{k}"] = run_resid(y, P.lm.to_numpy(float))
    for name, (mL, mB) in splits.items():
        L, B = P[mL], P[mB]
        bins = {lab: dict(N=len(g), lm=float(g.lm.median()), oh_true=float(g.oh12_sfr.median()),
                          oh_te=float(g.oh12_te.median()), ew=float(g.ew_Hb.median()), z8=float((g.z_target == 8).mean()))
                for lab, g in (("lull", L), ("burst", B))}
        rows, dist, cover = {}, {}, {}
        for k, (yc, xo) in Y.items():
            for tag, xc in (("O/H", xo), ("M*", "lm")):
                key = f"fixed {tag} (stratified, {STRAT_W['oh' if tag == 'O/H' else 'm']:g} dex bins)"
                rows.setdefault(key, {})[k], cover[(key, k)] = strat(
                    L[yc].to_numpy(float), L[xc].to_numpy(float), B[yc].to_numpy(float), B[xc].to_numpy(float),
                    STRAT_W["oh" if tag == "O/H" else "m"])
            if k in ("no_mock", "no_true"):
                dist[f"O/H {k[3:]}"] = match(L[yc].to_numpy(float), L[xo].to_numpy(float), B[yc].to_numpy(float),
                                             B[xo].to_numpy(float))[1]
                dist[f"M* {k[3:]}"] = match(L[yc].to_numpy(float), L.lm.to_numpy(float), B[yc].to_numpy(float),
                                            B.lm.to_numpy(float))[1]
            rows.setdefault("as plotted", {})[k] = boot2(L[yc].to_numpy(float), B[yc].to_numpy(float))
            rows.setdefault("fixed O/H (running median)", {})[k] = boot2(L[f"r_oh_{k}"].to_numpy(), B[f"r_oh_{k}"].to_numpy())
            rows.setdefault(f"fixed O/H ({K_MATCH}-NN match)", {})[k] = match(
                L[yc].to_numpy(float), L[xo].to_numpy(float), B[yc].to_numpy(float), B[xo].to_numpy(float))[0]
            rows.setdefault("fixed M* (running median)", {})[k] = boot2(L[f"r_m_{k}"].to_numpy(), B[f"r_m_{k}"].to_numpy())
            rows.setdefault(f"fixed M* ({K_MATCH}-NN match)", {})[k] = match(
                L[yc].to_numpy(float), L.lm.to_numpy(float), B[yc].to_numpy(float), B.lm.to_numpy(float))[0]
        res[name] = dict(bins=bins, rows=rows, dist=dist, cover=cover)
    return res


def indiv_tracks(D):
    """Every OMEGA-like member from its selection to its last surviving snapshot (<= z = 0.41): rows, log M_H2/M*
    (zero gas -> -inf), and whether the track ends in a merger."""
    T, code, Q, r04 = D["T"], D["code"], D["Q"], D["r04"]
    out = []
    for m in D["G"]["omega"][0]:
        r0 = D["r0"][m]
        alive = np.isin(code[r0:r04 + 1, m], ALIVE)
        n = int(np.argmin(alive)) if not alive.all() else len(alive)
        rows = np.arange(r0, r0 + n)
        with np.errstate(divide="ignore"):
            y = np.log10(Q["f_h2"][rows, m])
        rz = int(np.abs(T["z"] - Z_COLOUR).argmin())
        cz, c04 = int(code[rz, m]), int(code[r04, m])
        fate = "sf" if cz == 0 else ("q" if cz in Q_CODES else ("merged" if cz == 4 else "lost"))
        out.append(dict(m=m, rows=rows, y=y, merged=bool(n < len(alive) and code[r0 + n, m] == 4), fate=fate,
                        survives=c04 in ALIVE, z_col=float(T["z"][rz])))
    return out


def lull_burst_track(D, draws, rng, nboot=LB_NBOOT):
    """At every snapshot with particle abundances: the surviving members split at the median SFR10/SFR100 (true, from
    star ages; SFR100 = 0 counts as 0 = lull; ties broken at random), Δ = median(lull half) - median(burst half) of
    true log N/O and log C/O. Bootstrap: the whole set resampled and the split redone. Control: pooled over draws."""
    T, code, Q = D["T"], D["code"], D["Q"]
    idx = np.concatenate(draws); nd = len(draws)
    with np.errstate(all="ignore"):
        b_all = np.where(T["p_sfr100"] > 0, T["p_sfr10"] / T["p_sfr100"], np.where(T["p_sfr100"] == 0, 0.0, np.nan))
    rows = []

    def split(b, no, co):
        o = np.lexsort((rng.random(len(b)), b))
        h = len(b) // 2
        lo_, hi_ = o[:h], o[-h:]
        return (np.median(no[lo_]) - np.median(no[hi_]), np.median(co[lo_]) - np.median(co[hi_]))

    for r, sn in enumerate(T["snaps"]):
        if int(sn) not in D["done"]:
            continue
        al = np.isin(code[r, idx], ALIVE)
        b, no, co = b_all[r, idx][al], Q["logNO_p"][r, idx][al], Q["logCO_p"][r, idx][al]
        ok = np.isfinite(b) & np.isfinite(no) & np.isfinite(co)
        b, no, co = b[ok], no[ok], co[ok]
        rec = dict(snap=int(sn), z=float(T["z"][r]), t=float(T["t_gyr"][r]), n=len(b) / nd,
                   f_dead=float(np.mean(b == 0)) if len(b) else np.nan,
                   b_med=float(np.median(b)) if len(b) else np.nan)
        if len(b) // 2 >= NMIN * nd:
            rec["dno"], rec["dco"] = split(b, no, co)
            bs = np.array([split(b[j], no[j], co[j]) for j in (rng.integers(0, len(b), len(b)) for _ in range(nboot))])
            rec["dno_16"], rec["dno_84"] = np.percentile(bs[:, 0], [16, 84])
            rec["dco_16"], rec["dco_84"] = np.percentile(bs[:, 1], [16, 84])
        rows.append(rec)
    return pd.DataFrame(rows)


def figure(D, R, outdir, usetex):
    """The research-statement layout: full page width, no explanatory text inside the panels (the caption carries it;
    see the notes' 'Suggested caption')."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullLocator, NullFormatter
    from omega_feasibility import make_statement_figure as V1
    T = D["T"]; t = T["t_gyr"]; r04 = D["r04"]
    cosmo = D["cosmo"]
    t_of = lambda zz: float(cosmo.age(zz).value)  # noqa: E731
    rc = V1.rc(usetex)
    rc.update({"xtick.top": False, "ytick.right": False, "font.size": FS, "axes.labelsize": FS + 0.5,
               "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS - 0.5, "axes.linewidth": 0.6,
               "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK,
               "ytick.labelcolor": INK, "savefig.bbox": None, "legend.frameon": False})
    with plt.rc_context(rc):
        f = plt.figure(figsize=FIGSIZE, layout="constrained")
        f.get_layout_engine().set(w_pad=1 / 25.4, h_pad=1 / 25.4, hspace=0.0)
        ax, axm, axs = f.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": HEIGHTS})
        x_meg = t_of(MEGATRON_ZMIN)
        x0, x1 = t_of(OMEGA_Z[1]), t_of(OMEGA_Z[0])
        for a in (ax, axm, axs):
            a.spines[["top", "right"]].set_visible(False)
            a.set_xscale("log")
            for lo, hi, c in ((T_LIM[0], x_meg, BAND["megatron"]), (x0, x1, BAND["omega"])):
                a.axvspan(lo, hi, color=c, lw=0, zorder=0)
        ax.set_xlim(*T_LIM)
        # ── top: individual tracks (survivors to z = 0.41, coloured by their state there), cohort median + band
        zo = {"merged": 1.4, "sf": 1.5, "q": 1.6}
        for tr in R["indiv"]:
            if not DRAW_MERGERS and not tr["survives"]:
                continue
            c = FATE_COL.get(tr["fate"], TRACK_COL); tt, y = t[tr["rows"]], tr["y"]
            fin = np.isfinite(y)
            i = 0
            while i < len(y):       # finite runs as lines; a zero-gas snapshot = a small triangle at the bottom edge
                if not fin[i]:
                    if i == 0 or fin[i - 1]:
                        ax.plot(tt[i], Y_LO + 0.07, marker="v", ms=3.2, color=c, mew=0, zorder=zo[tr["fate"]] + 0.05,
                                clip_on=False)
                    i += 1; continue
                j = i
                while j < len(y) and fin[j]:
                    j += 1
                ax.plot(tt[i:j], y[i:j], color=c, lw=TRACK_LW, alpha=TRACK_ALPHA, zorder=zo.get(tr["fate"], 1.5))
                i = j
            if DRAW_MERGERS and tr["merged"] and fin[-1]:
                ax.plot(tt[-1], y[-1], "o", ms=1.8, color=c, mew=0, zorder=1.45)
        n, P, _ = R["coh"]["omega"]
        ok = np.isfinite(P[:, 1]); ok[r04 + 1:] = False
        lo = np.where(np.isfinite(P[:, 0]), P[:, 0], Y_LO - 5)
        ax.fill_between(t[ok], lo[ok], P[ok, 2], color=COH_COL, alpha=0.16, lw=0, zorder=2)
        ax.plot(t[ok], P[ok, 1], color=COH_COL, lw=1.8, zorder=4)
        if R["ctrl_draw"]:
            _, Pc, _ = R["coh"]["control"]
            okc = np.isfinite(Pc[:, 1]); okc[r04 + 1:] = False
            ax.plot(t[okc], Pc[okc, 1], color=COH_COL, lw=0.8, ls=(0, (3, 2)), zorder=3)
        s = R["sel"]
        ax.errorbar([s["t"]], [s["p"][1]], yerr=[[s["p"][1] - s["p"][0]], [s["p"][2] - s["p"][1]]], fmt="o", ms=5,
                    mfc="white", mec=COH_COL, mew=1.0, ecolor=COH_COL, elinewidth=0.8, capsize=0, zorder=6)
        a_ = R["alma"]; ta = t[r04] * ALMA_DX
        ax.errorbar([ta], [a_["p"][1]], yerr=[[a_["p"][1] - a_["p"][0]], [a_["p"][2] - a_["p"][1]]], fmt="*",
                    ms=10, mfc=ALMA_COL, mec=INK, mew=0.5, ecolor=ALMA_COL, elinewidth=0.9, capsize=0, zorder=7)
        ax.text(ta * 1.065, a_["p"][1], "ALMA QGs", fontsize=FS - 0.5, color=ALMA_COL, ha="left", va="center",
                zorder=7)
        hand = [Line2D([], [], color=FATE_COL["sf"], lw=1.1), Line2D([], [], color=FATE_COL["q"], lw=1.1)]
        labs = [f"star-forming at $z = {Z_COLOUR_LAB}$", f"quenched at $z = {Z_COLOUR_LAB}$"]
        if R["ctrl_draw"]:
            hand.append(Line2D([], [], color=COH_COL, lw=0.8, ls=(0, (3, 2)))); labs.append("mass-matched control")
        xa = (np.log10(LEG_T) - np.log10(T_LIM[0])) / np.log10(T_LIM[1] / T_LIM[0])
        ax.legend(hand, labs, loc="lower left", bbox_to_anchor=(xa, 0.06), borderaxespad=0, handlelength=2.0,
                  labelspacing=0.3)
        # strip labels: bottom of the top panel, where the strips hold no data
        ax.text(np.sqrt(T_LIM[0] * x_meg), Y_LO + 0.12, "MEGATRON", fontsize=FS - 1, color=MUTED, ha="center",
                va="bottom", rotation=90)
        ax.text(np.sqrt(x0 * x1), Y_LO + 0.12, "OMEGA", fontsize=FS - 1, color="#8a6d00", ha="center", va="bottom",
                rotation=90)
        ax.set_ylim(Y_LO, Y_HI)
        ax.set_ylabel(r"$\log\,M_{\rm H_2}/M_\star$")
        tw = ax.twiny(); tw.set_xscale("log"); tw.set_xlim(ax.get_xlim())
        tw.xaxis.set_major_locator(FixedLocator([t_of(zz) for zz in Z_TOP])); tw.xaxis.set_minor_locator(NullLocator())
        tw.set_xticklabels([f"{zz:g}" for zz in Z_TOP])
        tw.spines[["right", "left", "bottom", "top"]].set_visible(False)
        tw.tick_params(axis="x", which="both", top=True, direction="out", length=2.5, color=MUTED, pad=1.5)
        tw.set_xlabel("redshift", labelpad=3)
        # ── middle: lull - burst through time (the cohort split at its median SFR10/SFR100 at every snapshot)
        A = R["lb"]["omega"]
        A = A[np.isfinite(A.get("dno", pd.Series(np.nan, index=A.index))) & (A.snap <= FC.SNAP_Z04)].copy()
        cs = ["dno", "dno_16", "dno_84", "dco", "dco_16", "dco_84"]
        A[cs] = A[cs].rolling(LB_SMOOTH, center=True, min_periods=LB_SMOOTH // 2 + 1).median()
        if not LB_IN_STRIP:
            A = A[A.t >= x1 * 1.04]     # z 6-8 left to the strip markers
        axm.axhline(0, color=MUTED, lw=0.5, zorder=2)
        axm.fill_between(A.t, A.dno_16, A.dno_84, color=COL_AB["no"], alpha=LB_BAND_ALPHA, lw=0, zorder=3)
        axm.fill_between(A.t, A.dco_16, A.dco_84, color=COL_AB["co"], alpha=LB_BAND_ALPHA, lw=0, zorder=3)
        axm.plot(A.t, A.dno, color=COL_AB["no"], lw=1.2, zorder=4)
        axm.plot(A.t, A.dco, color=COL_AB["co"], lw=1.2, zorder=4)
        # the OMEGA strip: lull - burst at z~6-8, four markers spread across the strip; C/O at its N/O partner's x
        lw_ = np.log10(x1 / x0)
        ext = [np.nanmin(A[["dno_16", "dco_16"]].to_numpy()), np.nanmax(A[["dno_84", "dco_84"]].to_numpy())]
        for j, (key, mk, filled, _) in enumerate(STRIP_MARKERS):
            xc = x0 * 10 ** (lw_ * STRIP_POS[j])
            for q in ("no", "co"):
                if (key, q) not in R["strip"]:
                    continue
                v, up, dn = R["strip"][(key, q)]
                ye = None if not (np.isfinite(up) and np.isfinite(dn)) else [[dn], [up]]
                axm.errorbar([xc], [v], yerr=ye, fmt=mk, ms=STRIP_MS * (0.85 if mk == "D" else 1),
                             mfc=COL_AB[q] if filled else "white", mec=COL_AB[q], mew=0.9, ecolor=COL_AB[q],
                             elinewidth=0.6, capsize=0, zorder=7)
                ext += [v - (dn if np.isfinite(dn) else 0), v + (up if np.isfinite(up) else 0)]
        yl = (min(MID_YLIM[0], np.floor((min(ext) - 0.03) * 20) / 20), max(MID_YLIM[1], np.ceil((max(ext) + 0.03) * 20) / 20))
        R["mid_ylim_used"] = (yl, (float(min(ext)), float(max(ext))))
        axm.set_ylim(*yl); axm.set_yticks(MID_YTICKS); axm.set_yticklabels([f"{v:g}" for v in MID_YTICKS])
        axm.yaxis.set_minor_locator(NullLocator())
        hand = [Line2D([], [], ls="none", marker=mk, ms=STRIP_MS * (0.85 if mk == "D" else 1), mfc=INK if filled else "white",
                       mec=INK, mew=0.9) for _, mk, filled, _ in STRIP_MARKERS]
        axm.legend(hand, [lab for *_, lab in STRIP_MARKERS], loc="upper right", ncol=len(hand), borderaxespad=0.1,
                   handletextpad=0.2, columnspacing=1.0, handlelength=1.0)
        lt = A.t.iloc[-1] * 1.04
        y_no, y_co = float(A["dno"].iloc[-6:].mean()), float(A["dco"].iloc[-6:].mean())
        gap = 0.08 * (yl[1] - yl[0])
        if abs(y_no - y_co) < 2 * gap:
            mid = (y_no + y_co) / 2; sg = 1 if y_co >= y_no else -1
            y_no, y_co = mid - sg * gap, mid + sg * gap
        axm.text(lt, y_no, "N/O", color=COL_AB["no"], fontsize=FS - 0.5, ha="left", va="center")
        axm.text(lt, y_co, "C/O", color=COL_AB["co"], fontsize=FS - 0.5, ha="left", va="center")
        axm.set_ylabel(r"$\Delta\log({\rm X/O})$" + "\n" + (r"{\footnotesize lull $-$ burst}" if usetex
                                                             else r"lull $-$ burst"), linespacing=1.1)
        # ── bottom: fate, labelled in place
        F, nstart = R["stack"]
        ok = (nstart > 0) & (np.arange(len(t)) <= r04)
        layers = [("sf", F[:, 0]), ("q", F[:, 1] + F[:, 2] + F[:, 3]), ("merged", F[:, 4])]
        if R["lost_any"]:
            layers.append(("lost", F[:, 5]))
        base = np.zeros(ok.sum()); lay = {}
        for nm, v in layers:
            axs.fill_between(t[ok], base, base + v[ok], color=COL[nm], lw=0, alpha=0.85 if nm != "merged" else 1,
                             zorder=2)
            lay[nm] = (base.copy(), base + v[ok])
            base = base + v[ok]
        tk = t[ok]
        for nm, lab, tc, (ta_lo, ta_hi) in (("sf", "star-forming", "white", FATE_LAB_T["sf"]),
                                            ("q", "quenched", "white", FATE_LAB_T["q"]),
                                            ("merged", "merged", INK, FATE_LAB_T["merged"])):
            b0, b1 = lay[nm]
            w = (tk >= ta_lo) & (tk <= ta_hi)
            i = np.where(w)[0][np.argmax((b1 - b0)[w])]        # where the layer is thickest inside the window
            axs.text(tk[i], (b0[i] + b1[i]) / 2, lab, fontsize=FS - 1, color=tc, ha="center", va="center", zorder=3)
        axs.set_ylim(0, 1); axs.set_yticks([0, 1]); axs.set_yticklabels(["0", "1"])
        axs.yaxis.set_minor_locator(NullLocator())
        axs.set_ylabel("fraction", fontsize=FS - 1, labelpad=4)
        axs.xaxis.set_major_locator(FixedLocator(T_TICKS)); axs.xaxis.set_minor_formatter(NullFormatter())
        axs.set_xticklabels([f"{v:g}" for v in T_TICKS])
        axs.set_xlabel("cosmic time [Gyr]")
        for a in (ax, axm):
            a.tick_params(axis="x", which="both", labelbottom=False)
        f.align_ylabels([ax, axm, axs])
        os.makedirs(outdir, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            for ext_, kw in (("pdf", {}), ("png", {"dpi": 300})):
                p = os.path.join(tmp, f"fig_omega_evolution_gas.{ext_}")
                f.savefig(p, **kw)
                shutil.copyfile(p, os.path.join(outdir, os.path.basename(p)))
        plt.close(f)
    print(f"-> {outdir}/fig_omega_evolution_gas.{{pdf,png}}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# compute + notes
# ─────────────────────────────────────────────────────────────────────────────

def f2(x, d=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–" if x is None or np.isnan(x) else ("zero" if x < 0 else "inf")
    return f"{x:+.{d}f}" if d else f"{x:.0f}"


def md_table(df, cols, heads=None):
    heads = heads or cols
    out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(str(getattr(r, c)) for c in cols) + " |")
    return out


def compute(root, prefix):
    D = load(root, prefix)
    T, G, code, Q, r04 = D["T"], D["G"], D["code"], D["Q"], D["r04"]
    t = T["t_gyr"]
    R = dict()
    R["tr"] = {nm: {"sf": branch_tracks(D, G[nm], SF_CODES), "q": branch_tracks(D, G[nm], Q_CODES)}
               for nm in ("omega", "control")}
    # selection point: the deduplicated members at their own selection snapshot
    om = G["omega"][0]
    v = np.array([Q["f_h2"][D["r0"][m], m] for m in om])
    ts = t[D["r0"][om]]
    R["sel"] = dict(p=lin_pct_log(v), t=float(np.median(ts)), t_lo=float(ts.min()), t_hi=float(ts.max()), n=len(om),
                    f_zero=float(np.mean(v <= 0)),
                    n_box=int(D["mem"].in_omega.sum()),
                    p_box=lin_pct_log(np.array([Q["f_h2"][D["r0"][m], m] for m in np.where(D["mem"].in_omega)[0]])))
    # ALMA (hc*, jw*): log M_mol/M*, M_mol includes He
    a = pd.read_csv(os.path.join(root, ALMA_CSV))
    qg = ~a.ID.astype(str).str.startswith("ctrl")
    x = (np.log10(a["M_mol [Msun]"]) - a["log(Mstar/Msol)"])[qg].to_numpy(float)
    lm_all = np.log10(a["Mstar[Msun]"].to_numpy(float))
    R["alma"] = dict(p=np.percentile(x, [16, 50, 84]), n=int(qg.sum()), n_ctrl=int((~qg).sum()), x=x,
                     lm_q=a["log(Mstar/Msol)"][qg].to_numpy(float), lm_range=(float(np.nanmin(lm_all)), float(np.nanmax(lm_all))))
    R["alma_matched"] = FC.alma_matched(T, root)
    # the quenched descendants at z = 0.41
    c04 = code[r04, om]; qm = om[np.isin(c04, Q_CODES)]
    lo, hi = R["alma"]["lm_range"]
    lmq = Q["log_mstar"][r04, qm]; inr = (lmq >= lo) & (lmq <= hi)
    R["q04"] = dict(lm=lmq, f_h2=Q["f_h2"][r04, qm], inr=inr)
    # abundances
    R["ab"] = {nm: abundance_offsets(D, root, G[nm]) for nm in ("omega", "control")}
    R["jump"] = {nm: jump_timing(D, root, G[nm]) for nm in ("omega", "control")}
    # fate
    F, nstart = FC.stacked_fractions(code, {"omega": G["omega"]}, T)["omega"]
    R["stack"] = (F, nstart)
    R["lost_any"] = bool(np.any(F[: r04 + 1, 5] > 0))
    # fractions vs the forward_cohorts tables
    ev = {f"Δt = {dt:g} Gyr": FC.dt_rows(T, D["r0"], dt) for dt in FC.DT_GYR}
    ev["z = 0.41"] = np.full(len(D["mem"]), r04)
    R["frac"] = {k: fractions_at(D, G["omega"], rows) for k, rows in ev.items()}
    R["frac_ctrl"] = {k: fractions_at(D, G["control"], rows) for k, rows in ev.items()}
    try:
        R["md"] = parse_md(os.path.join(FC.cd(root), "forward_cohorts.md"))
    except (OSError, ValueError, IndexError) as e:
        R["md"] = None; R["md_err"] = str(e)
    # the cohort as one: every surviving member, and the individual tracks
    R["coh"] = {nm: branch_tracks(D, G[nm], ALIVE) for nm in ("omega", "control")}
    R["indiv"] = indiv_tracks(D)
    rng_lb = np.random.default_rng(C.SEED + 7)
    G_all = [FC.dedup(T, D["r0"], d) for d in D["G0"]["all"]]
    R["lb"] = {"omega": lull_burst_track(D, G["omega"], rng_lb), "control": lull_burst_track(D, G["control"], rng_lb),
               "all": lull_burst_track(D, G_all, rng_lb, nboot=200)}
    # control line: overlap test on the cohort medians
    ov = {}
    for b in ("cohort",):
        Po, Pc = R["coh"]["omega"][1][: r04 + 1], R["coh"]["control"][1][: r04 + 1]
        both = np.isfinite(Po[:, 1]) & np.isfinite(Pc[:, 1])
        inside = (Pc[both, 1] >= Po[both, 0] - 1e-9) & (Pc[both, 1] <= Po[both, 2] + 1e-9)
        d = Pc[both, 1] - Po[both, 1]; d = d[np.isfinite(d)]
        close = np.abs(Pc[both, 1] - Po[both, 1]) <= CTRL_TOL      # -inf - -inf -> nan -> False
        ov[b] = dict(n=int(both.sum()), f_inside=float(inside.mean()) if both.any() else np.nan,
                     f_close=float(close.mean()) if both.any() else np.nan,
                     med_d=float(np.median(d)) if len(d) else np.nan, max_d=float(np.max(np.abs(d))) if len(d) else np.nan)
    R["ctrl_overlap"] = ov
    R["ctrl_draw"] = (CTRL_LINES if isinstance(CTRL_LINES, bool)
                      else not all(ov[b]["f_close"] >= 0.9 for b in ov))
    R["rai"] = rai_load(root)
    R["slb"] = simba_lull_burst(root, np.random.default_rng(C.SEED))
    R["strip"] = strip_points(R)
    return D, R


def notes(D, R, path, fig_rel):
    T, r04 = D["T"], D["r04"]; t = T["t_gyr"]
    L = []
    say = L.append
    say("# fig_omega_evolution_gas: notes"); say("")
    say(f"Generated by `omega_feasibility/evolution_gas_plot.py` (pure reads) -> `{fig_rel}`. {C.SIMS[SIM]}. "
        f"Cosmic time from the run's own cosmology ({D['cosmo'].name or 'FlatLambdaCDM'}: H0 = {D['cosmo'].H0.value:g}, "
        f"Om0 = {D['cosmo'].Om0:g}; read from the catalogue header; max |t - t_tracks| = {D['dt_chk']:.1e} Gyr). "
        "Every member sits at its own snapshot's cosmic time (no Δt stacking).")
    say("")
    say("## Definitions")
    say(f"- Cohort: OMEGA-like (2σ box), pooled z_sel = 8/7/6, each branch once at its earliest selection: "
        f"N = {len(D['G']['omega'][0])} (box members before dedup: {R['sel']['n_box']}). Control: 20 mass-matched draws, "
        f"deduplicated per draw ({np.mean([len(d) for d in D['G']['control']]):.0f} per draw).")
    say("- States: forward_cohorts.classify (baseline). star-forming = sSFR >= 0.2/t_H; quenched = dispersion-dominated "
        "+ disky + unclassified; merged / lost absorbing. Fate strip denominator = members started.")
    say(f"- Branches drawn where >= {NMIN} members hold the state (control: per draw). Percentiles of M_H2/M* include "
        "M_H2 = 0 (as -inf in log); a band reaching -inf is clipped at the axis.")
    say("- M_H2/M* = caesar masses.H2 x 1.36 / M*, the forward_cohorts.md column 'M_H2/M* (x1.36 He)'.")
    say("- Abundances: forward_cohorts' 'log N/O true' / 'log C/O true' (SFR-weighted star-forming gas, else "
        "mass-weighted over all the galaxy's gas); no +0.33 dex N calibration.")
    s = R["sel"]
    say(f"- Selection point: the {s['n']} deduplicated members at their own selection snapshot; median t = "
        f"{s['t']:.2f} Gyr (selection times span {s['t_lo']:.2f}-{s['t_hi']:.2f}; no x bar drawn); log M_H2/M* 16/50/84 % = "
        + " / ".join(f2(v) for v in s["p"]) + f" (zero gas {s['f_zero']:.2f}). All {s['n_box']} box members before "
        "dedup: " + " / ".join(f2(v) for v in s["p_box"]) + ".")
    a = R["alma"]
    say(f"- ALMA QGs: {ALMA_CSV}, rows hc*/jw* (N = {a['n']}; the {a['n_ctrl']} ctrl rows left out), log M_mol/M* "
        f"(M_mol includes He) 16/50/84 % = " + " / ".join(f2(v) for v in a["p"]) + f", drawn at t(z = 0.41) x "
        f"{ALMA_DX} (just right of the track ends). The 12+log(O/H) column is not used.")
    say("- MEGATRON shading = time coverage only (z > 8.5); no MEGATRON data are drawn.")
    say("")
    # ── checks: N per state
    say("## Check 1: N per state per snapshot (OMEGA-like) and the zero-gas fraction"); say("")
    n_sf, _, fz_sf = R["tr"]["omega"]["sf"]; n_q, _, fz_q = R["tr"]["omega"]["q"]
    F, nst = R["stack"]
    om = D["G"]["omega"][0]; code = D["code"]
    rows = []
    for r in range(r04 + 1):
        if nst[r] == 0:
            continue
        c = code[r, om]
        rows.append(dict(snap=f"{int(T['snaps'][r]):03d}", z=f"{T['z'][r]:.2f}", t=f"{t[r]:.2f}", started=int(nst[r]),
                         sf=int(np.sum(c == 0)), q=int(np.isin(c, Q_CODES).sum()), merged=int(np.sum(c == 4)),
                         lost=int(np.sum(c == 5)),
                         z_sf="–" if not np.isfinite(fz_sf[r]) else f"{fz_sf[r]:.2f}",
                         z_q="–" if not np.isfinite(fz_q[r]) else f"{fz_q[r]:.2f}"))
    L += md_table(pd.DataFrame(rows), ["snap", "z", "t", "started", "sf", "q", "merged", "lost", "z_sf", "z_q"],
                  ["snap", "z", "t [Gyr]", "started", "SF", "Q", "merged", "lost", "f(M_H2=0) SF", "f(M_H2=0) Q"])
    say("")
    # ── fractions vs forward_cohorts.md
    say("## Check 2: fractions vs forward_cohorts.md (baseline, OMEGA-like)"); say("")
    say("| epoch | SF | Q (all three) | merged | lost | forward_cohorts.md SF / Q / merged / lost | match |")
    say("|---|---|---|---|---|---|---|")
    mism = []
    for k, fr in R["frac"].items():
        q = fr["qc"] + fr["qd"] + fr["qu"]
        ref = R["md"][0].get(k) if R["md"] else None
        if ref:
            rq = ref["qc"] + ref["qd"] + ref["qu"]
            ok = all(abs(fr[s_] - ref[s_]) <= 0.006 for s_ in FC.STATES)
            if not ok:
                mism.append(k)
            rs = f"{ref['sf']:.2f} / {rq:.2f} / {ref['merged']:.2f} / {ref['lost']:.2f}"
        else:
            ok, rs = False, "not found"
            mism.append(k)
        say(f"| {k} | {fr['sf']:.2f} | {q:.2f} | {fr['merged']:.2f} | {fr['lost']:.2f} | {rs} | {'yes' if ok else 'NO'} |")
    say("")
    say("Per-state match to the md's two decimals (each of SF, qc, qd, qu, merged, lost). "
        + ("All match." if not mism else f"MISMATCH at {', '.join(mism)}.")
        + " Note the md's verdict line quotes Q = 0.27 at z = 0.41: its table has qc 0.24 + qu 0.02 = 0.26 (rounding of "
        "0.244 + 0.024 = 0.268); the unrounded value is "
        f"{R['frac']['z = 0.41']['qc'] + R['frac']['z = 0.41']['qd'] + R['frac']['z = 0.41']['qu']:.3f}.")
    say("")
    # ── quantities vs md
    say("## Check 3: median log M_H2/M* per state vs forward_cohorts.md 'Quantities by current state'"); say("")
    say("| snap | z | state | N here | N md | median here | median md | match |"); say("|---|---|---|---|---|---|---|---|")
    row = {int(s_): i for i, s_ in enumerate(T["snaps"])}
    qmism = []
    for sn in (44, 55, 71, 94, 129):
        r = row[sn]
        for b in ("sf", "q"):
            n, P, _ = R["tr"]["omega"][b]
            # the md tabulates every state with >= 1 member; recompute without the NMIN cut for the comparison
            c = code[r, om]; m = np.isin(c, SF_CODES if b == "sf" else Q_CODES)
            vv = D["Q"]["f_h2"][r, om][m]
            med = lin_pct_log(vv)[1] if m.sum() else np.nan
            ref = R["md"][1].get((sn, b)) if R["md"] else None
            if ref is None and m.sum() == 0:
                continue
            ok = ref is not None and ((np.isinf(med) and np.isinf(ref[0])) or abs(med - ref[0]) <= 0.006) and \
                abs(m.sum() - ref[1]) < 0.01
            if not ok:
                qmism.append((sn, b))
            say(f"| {sn:03d} | {T['z'][r]:.2f} | {b} | {int(m.sum())} | {ref[1] if ref else '–'} | {f2(med)} | "
                f"{f2(ref[0]) if ref else '–'} | {'yes' if ok else 'NO'} |")
    say("")
    say("All match." if not qmism else f"MISMATCH at {qmism}.")
    say("")
    # ── ALMA comparison
    q4 = R["q04"]; lo, hi = a["lm_range"]
    am = R["alma_matched"]
    fq = q4["f_h2"]
    with np.errstate(divide="ignore"):
        lf = np.log10(fq)
    say("## Check 4: like for like at z = 0.41"); say("")
    say(f"- ALMA M* range (all {a['n'] + a['n_ctrl']} rows, as forward_cohorts.alma_matched): log M* {lo:.2f}-{hi:.2f}; "
        f"the {a['n']} QGs alone: {a['lm_q'].min():.2f}-{a['lm_q'].max():.2f} (median {np.median(a['lm_q']):.2f}).")
    say(f"- OMEGA-like quenched descendants at z = 0.41: N = {len(fq)}, log M* 16/50/84 % = "
        + " / ".join(f"{v:.2f}" for v in np.percentile(q4['lm'], [16, 50, 84]))
        + f"; inside the ALMA range: {int(q4['inr'].sum())} of {len(fq)}"
        + (f" (their log M_H2/M*: " + ", ".join(f2(v) for v in np.sort(lf[q4['inr']])) + ")" if q4["inr"].any() else "")
        + ". The cohort's quenched descendants are mostly lighter than the ALMA QGs.")
    say(f"- For reference (forward_cohorts.alma_matched, recomputed here): every SIMBA quiescent central with >= 30 stars "
        f"in the ALMA range at z = 0.41: N = {am['n']}, M_H2/M* = 10^{np.log10(am['f_h2'][1]):.2f} "
        f"[{np.log10(am['f_h2'][0]) if am['f_h2'][0] > 0 else -np.inf:.2f}, {np.log10(am['f_h2'][2]):.2f}] "
        "(forward_cohorts.md: 10^-2.20 [-3.24, -1.96]).")
    Pq = R["tr"]["omega"]["q"][1][r04]; Ps = R["tr"]["omega"]["sf"][1][r04]
    R["off_q"] = a["p"][1] - Pq[1]; R["off_sf"] = a["p"][1] - Ps[1]
    R["off_inr"] = a["p"][1] - np.log10(am["f_h2"][1])
    say(f"- Median offset ALMA QGs - SIMBA quenched branch (OMEGA-like) at z = 0.41: {R['off_q']:+.2f} dex "
        f"(ALMA {a['p'][1]:+.2f}, SIMBA quenched {Pq[1]:+.2f} [{f2(Pq[0])}, {f2(Pq[2])}]); against the star-forming "
        f"branch ({Ps[1]:+.2f}): {R['off_sf']:+.2f} dex; against the mass-matched SIMBA QGs: {R['off_inr']:+.2f} dex. "
        + ("ALMA sits between the two branches." if Pq[1] < a["p"][1] < Ps[1] else
           "ALMA does NOT sit between the two branches."))
    say("")
    # ── control lines
    ov = R["ctrl_overlap"]
    say("## Control lines (optional)"); say("")
    for b in ov:
        say(f"- {b}: {ov[b]['n']} snapshots with both medians; control median inside the OMEGA 16-84 % band at "
            f"{ov[b]['f_inside']:.2f} of them, within {CTRL_TOL} dex of the OMEGA median at {ov[b]['f_close']:.2f}; median Δ(control - OMEGA) {ov[b]['med_d']:+.2f} dex, max |Δ| "
            f"{ov[b]['max_d']:.2f}.")
    say("- Drawn (thin dashed): the medians do not overlap everywhere." if R["ctrl_draw"] else
        f"- Left out: the control cohort median lies within {CTRL_TOL} dex of the OMEGA-like one at >= 90 % of the "
        "snapshots.")
    say("")
    # ── the cohort as one (top panel)
    nC, PC, fzC = R["coh"]["omega"]
    say("## Top panel: the cohort as one evolving population"); say("")
    say(f"Median and 16-84 % of log M_H2/M* over every surviving member (any state; zero gas included as -inf), drawn "
        f"where >= {NMIN} survive ({sum(tr['merged'] for tr in R['indiv'])} of the {len(R['indiv'])} merge by z = 0.41; "
        "they count in the median until they merge). Individual tracks: see below.")
    say("")
    say("| snap | z | t [Gyr] | N alive | log M_H2/M* 16 / 50 / 84 % | f(M_H2 = 0) |"); say("|---|---|---|---|---|---|")
    row = {int(s_): i for i, s_ in enumerate(T["snaps"])}
    for sn in (26, 30, 36, 44, 55, 71, 94, 105, 116, 129):
        r = row[sn]
        say(f"| {sn:03d} | {T['z'][r]:.2f} | {t[r]:.2f} | {nC[r]:.0f} | " + " / ".join(f2(v) for v in PC[r]) +
            f" | {fzC[r]:.2f} |")
    with np.errstate(divide="ignore"):
        y04 = np.log10(D["Q"]["f_h2"][r04, D["G"]["omega"][0]])
    y04 = y04[np.isin(D["code"][r04, D["G"]["omega"][0]], ALIVE)]
    R["off_coh"] = a["p"][1] - PC[r04, 1]
    R["alma_rank"] = float(np.mean(y04 < a["p"][1]))
    say("")
    say(f"- ALMA QGs vs the cohort at z = 0.41: ALMA median {a['p'][1]:+.2f}; cohort median {PC[r04, 1]:+.2f} "
        f"[{f2(PC[r04, 0])}, {f2(PC[r04, 2])}] (N = {len(y04)}) -> offset {R['off_coh']:+.2f} dex; "
        f"{R['alma_rank']:.0%} of the surviving members lie below the ALMA median. (By state: star-forming "
        f"{R['tr']['omega']['sf'][1][r04, 1]:+.2f}, quenched {R['tr']['omega']['q'][1][r04, 1]:+.2f}.)")
    omq = D["G"]["omega"][0][np.isin(D["code"][r04, D["G"]["omega"][0]], Q_CODES)]
    with np.errstate(divide="ignore"):
        yq = np.log10(D["Q"]["f_h2"][r04, omq])
    R["q_vs_alma"] = (float(lin_pct_log(D["Q"]["f_h2"][r04, omq])[1]), float(np.mean(yq < a["p"][0])), len(yq))
    say(f"- Quenched survivors at z = 0.41 (N = {len(yq)}): median log M_H2/M* {R['q_vs_alma'][0]:+.2f} against the "
        f"ALMA QG median {a['p'][1]:+.2f} ({a['p'][1] - R['q_vs_alma'][0]:+.2f} dex); {R['q_vs_alma'][1]:.0%} "
        f"({int(np.sum(yq < a['p'][0]))}/{len(yq)}) lie below the ALMA 16th percentile ({a['p'][0]:+.2f}; zero gas "
        f"counts as below). Individual values: " + ", ".join(f2(v) for v in np.sort(yq)) + ".")
    zc = R["indiv"][0]["z_col"]
    surv = [tr for tr in R["indiv"] if tr["survives"]]
    say(f"- Individual tracks: only the {len(surv)} galaxies that survive (do not merge) to z = 0.41"
        + ("" if not DRAW_MERGERS else " plus the mergers") + f", coloured by their state at z = {zc:.2f} (snapshot "
        f"nearest z = {Z_COLOUR:g}): {sum(tr['fate'] == 'sf' for tr in surv)} star-forming (blue), "
        f"{sum(tr['fate'] == 'q' for tr in surv)} quenched (orange). The cohort median and band still use every "
        "surviving member at each snapshot, mergers included until they merge. A snapshot with M_H2 = 0 ends the "
        "line with a small triangle at the bottom edge (the line restarts if the gas comes back).")
    say("")
    # ── lull - burst through time (middle panel)
    say("## Middle panel: lull - burst through time"); say("")
    say("At every snapshot the surviving OMEGA-like members are split in two halves at their median SFR10/SFR100 "
        "(true, from star ages; SFR100 = 0 counts as the lowest ratio, ties broken at random): Δ = median(lull half) - "
        f"median(burst half) of TRUE log N/O and log C/O (forward_cohorts' 'true' columns). Drawn where each half holds "
        f">= {NMIN}; bands = bootstrap 68 %; the figure draws a {LB_SMOOTH}-snapshot running median of these, from "
        f"z = {OMEGA_Z[0]:g} on (z 6-8 is shown by the strip markers); the table is raw ({LB_NBOOT} resamplings of the whole set, split redone). EW0(Hb) exists "
        "only at z 6-8, hence the SFR10/SFR100 split forward. f_dead = fraction with SFR100 = 0: at late times the "
        "lull half is largely quiescent galaxies, so the late-time contrast mixes lulls with quenching.")
    say("")
    lb = {k: v[v.snap <= FC.SNAP_Z04] for k, v in R["lb"].items()}
    say("| snap | z | N | f_dead | ΔN/O OMEGA-like | ΔC/O OMEGA-like | ΔN/O all SF centrals | ΔC/O all |")
    say("|---|---|---|---|---|---|---|---|")
    la = lb["all"].set_index("snap")
    fr_ = lambda r, k: (f"{r[k]:+.2f} [{r[k + '_16']:+.2f}, {r[k + '_84']:+.2f}]"  # noqa: E731
                         if k in r and np.isfinite(r[k]) else "–")
    for _, r in lb["omega"].iterrows():
        if int(r.snap) % 6 and int(r.snap) not in (26, 30, 36, 129):
            continue
        ra = la.loc[int(r.snap)] if int(r.snap) in la.index else {}
        say(f"| {int(r.snap):03d} | {r.z:.2f} | {r.n:.0f} | {r.f_dead:.2f} | {fr_(r, 'dno')} | {fr_(r, 'dco')} | "
            f"{fr_(ra, 'dno') if len(ra) else '–'} | {fr_(ra, 'dco') if len(ra) else '–'} |")
    say("")
    say("Median over the snapshots in each epoch (OMEGA-like / control / all SF centrals):")
    say("")
    say("| epoch | ΔN/O | ΔC/O |"); say("|---|---|---|")
    R["lb_sum"] = {}
    for lab, (z0, z1) in (("z 6-8", (5.5, 8.5)), ("z 4-6", (4, 5.5)), ("z 2-4", (2, 4)), ("z 1-2", (1, 2)),
                          ("z 0.41-1", (0.4, 1))):
        cells = []
        for k in ("dno", "dco"):
            vals = []
            for nm in ("omega", "control", "all"):
                x = lb[nm]; x = x[(x.z >= z0) & (x.z < z1)]
                vals.append(np.nanmedian(x[k]) if k in x and np.isfinite(x[k]).any() else np.nan)
            R["lb_sum"][(lab, k)] = vals
            cells.append(" / ".join(f2(v) for v in vals))
        say(f"| {lab} | {cells[0]} | {cells[1]} |")
    say("")
    sl = R["slb"]
    fm2 = lambda x: f"{x[0]:+.2f} (+{x[1]:.2f}/-{x[2]:.2f})"  # noqa: E731
    say(f"- Bridge to the strip (z 6-8, the {sl['N']} galaxies with mock spectra, true values): EW0(Hb) bins "
        f"ΔN/O {fm2(sl['pooled']['no_true'])}, ΔC/O {fm2(sl['pooled']['co_true'])}; per-z median SFR10/SFR100 split "
        f"(the forward clock's split) ΔN/O {fm2(sl['ratio_split']['no_true'])}, ΔC/O {fm2(sl['ratio_split']['co_true'])}"
        f"; mock lines with the ratio split: ΔN/O {fm2(sl['ratio_split']['no_mock'])}. A median split is milder than "
        "the EW extremes (it keeps the middle), so the forward line starts below the SIMBA strip marker by "
        "construction.")
    say("")
    # ── check: is the z 6-8 lull - burst N/O contrast an O/H (or M*) effect?
    say("## Check: the z≈6-8 lull - burst contrast at fixed O/H and at fixed M* (notes only)"); say("")
    say(f"The {sl['N']} galaxies of the strip. Fixed O/H / M*: (running median) residuals from the running median "
        f"N/O (C/O) of the {K_RUN} galaxies of the whole {sl['N']} nearest in O/H (M*), then lull - burst of the "
        f"residual medians; ({K_MATCH}-NN match) each lull galaxy minus the median of its {K_MATCH} nearest burst "
        "galaxies in O/H (M*). O/H on the same footing as the ratio: Te O/H for the mock lines, true O/H for the true "
        "values. Bootstrap 68 %.")
    say("")
    for name, F in sl["fixed"].items():
        b = F["bins"]
        say(f"**{name}**"); say("")
        say("| bin | N | median log M* | median 12+log(O/H) true | median 12+log(O/H) Te | median EW0(Hb) [A] | "
            "fraction at z~8 |")
        say("|---|---|---|---|---|---|---|")
        for lab in ("lull", "burst"):
            x = b[lab]
            say(f"| {lab} | {x['N']} | {x['lm']:.2f} | {x['oh_true']:.2f} | {x['oh_te']:.2f} | {x['ew']:.0f} | "
                f"{x['z8']:.2f} |")
        say(f"| lull - burst | | {b['lull']['lm'] - b['burst']['lm']:+.2f} | "
            f"{b['lull']['oh_true'] - b['burst']['oh_true']:+.2f} | {b['lull']['oh_te'] - b['burst']['oh_te']:+.2f} | | |")
        say("")
        say("| lull - burst | ΔN/O mock | ΔC/O mock | ΔN/O true | ΔC/O true |"); say("|---|---|---|---|---|")
        for v, o in F["rows"].items():
            say(f"| {v} | {fm2(o['no_mock'])} | {fm2(o['co_mock'])} | {fm2(o['no_true'])} | {fm2(o['co_true'])} |")
        say("")
        say(f"{K_MATCH}-NN match distances (median |Δx| of the matched burst galaxies; fraction of lull galaxies matched "
            "worse than 0.2 dex): " + "; ".join(f"{k}: {v[0]:.2f} dex, {v[1]:.0%}" for k, v in F["dist"].items())
            + ". The matches are close, so the NN match is the primary estimate. The running-median residual is biased "
            "when the two bins sit at different x (lulls dominate at high M* / O/H, bursts at low): each bin then "
            "sets the local median where it dominates and its own residuals shrink toward zero (shown, not used). "
            "Stratified = within "
            "x bins holding >= 3 of each, weighted by the lull count; fraction of lull galaxies covered: "
            + ", ".join(f"{kk[0].split(' (')[0]} {kk[1]} {v:.0%}" for kk, v in F["cover"].items() if kk[1].startswith("no")) + ".")
        say("")
        r = F["rows"]
        nnO, nnM = f"fixed O/H ({K_MATCH}-NN match)", f"fixed M* ({K_MATCH}-NN match)"
        stO = [k for k in r if k.startswith("fixed O/H (stratified")][0]
        stM = [k for k in r if k.startswith("fixed M* (stratified")][0]
        fr_ = lambda row, q: r[row][q][0] / r["as plotted"][q][0]  # noqa: E731
        R.setdefault("fixed_frac", {})[name] = {q: (fr_(nnO, q), fr_(stO, q), fr_("fixed O/H (running median)", q),
                                                    fr_(nnM, q), fr_(stM, q)) for q in ("no_mock", "no_true")}
        for q, lab in (("no_mock", "mock-line"), ("no_true", "true")):
            a_, b_, c_, d_, e_ = R["fixed_frac"][name][q]
            say(f"- **At fixed O/H, {a_:.0%} of the {lab} ΔN/O survives** ({r['as plotted'][q][0]:+.2f} -> "
                f"{r[nnO][q][0]:+.2f}, NN match; stratified {b_:.0%}; running median {c_:.0%}, not used). At fixed "
                f"M*: {d_:.0%} (NN), {e_:.0%} (stratified).")
        say("")
    say("")
    # ── abundances
    say("## Checks (not plotted): quenched - star-forming Δlog(N/O), Δlog(C/O)"); say("")
    say(f"Panel (middle) = {'against the cohort star-forming median at the same snapshot' if MID_REF == 'branch' else 'at fixed O/H (K_NN SF pool)'}. "
        f"Fixed O/H / fixed M*: each quenched member minus the median of the {K_NN} star-forming galaxies of the whole "
        f"{C.SIMS[SIM]} box at the same snapshot (centrals, >= 30 stars, sSFR >= 0.2/t_H; forward_epochs bulk files) "
        "nearest in true O/H / in log M*; then the median over the quenched members. 'SF@' = the cohort's own star-forming "
        "members against the same reference (should be ~0). dx = median |Δ(O/H)| or |Δlog M*| of the neighbours. "
        "f_mw = fraction of the quenched members with no star-forming gas (abundance from all their gas).")
    say("")
    for nm in ("omega", "control"):
        A = R["ab"][nm]
        A = A[np.isfinite(A.get("dno_50", pd.Series(np.nan, index=A.index)))]
        say(f"**{FC.COHORT_PLAIN[nm]}** ({len(A)} snapshots with >= {NMIN} SF and >= {NMIN} quenched members"
            + (", per draw" if nm == "control" else "") + ")"); say("")
        say("| snap | z | N_Q | ΔN/O branch | ΔN/O @O/H | ΔN/O @M* | ΔC/O branch | ΔC/O @O/H | ΔC/O @M* | SF@O/H N/O, C/O | "
            "O/H Q / SF | dx O/H | f_mw |")
        say("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in A.itertuples():
            g = lambda k: getattr(r, k, np.nan)  # noqa: E731
            say(f"| {r.snap:03d} | {r.z:.2f} | {r.n_q:.1f} | {f2(r.dno_50)} | {f2(g('dno_oh_50'))} | {f2(g('dno_m_50'))} | "
                f"{f2(r.dco_50)} | {f2(g('dco_oh_50'))} | {f2(g('dco_m_50'))} | {f2(g('dno_oh_sf'))}, {f2(g('dco_oh_sf'))} | "
                f"{r.oh_q:.2f} / {r.oh_sf:.2f} | {g('dx_oh'):.3f} | {r.f_q_mw:.2f} |")
        say("")
        s_ = {}
        for k in ("dno_50", "dno_oh_50", "dno_m_50", "dco_50", "dco_oh_50", "dco_m_50"):
            v = A[k].to_numpy(float) if k in A else np.array([np.nan])
            s_[k] = (np.nanmedian(v), np.nanmedian(v[A.z.to_numpy() < 1.0]) if (A.z < 1).any() else np.nan)
        R[f"ab_sum_{nm}"] = s_
        Af = R["ab"][nm]; Af = Af[np.isfinite(Af.get("sfno_16", pd.Series(np.nan, index=Af.index)))]
        say(f"Star-forming branch spread about its own median (the blue band of the middle panel; median over the "
            f"{len(Af)} snapshots with >= {NMIN} SF members, z < 1 in brackets): N/O 16/84 % = "
            f"{f2(Af.sfno_16.median())} / {f2(Af.sfno_84.median())} ({f2(Af[Af.z < 1].sfno_16.median())} / "
            f"{f2(Af[Af.z < 1].sfno_84.median())}); C/O {f2(Af.sfco_16.median())} / {f2(Af.sfco_84.median())} "
            f"({f2(Af[Af.z < 1].sfco_16.median())} / {f2(Af[Af.z < 1].sfco_84.median())}).")
        say("")
        say(f"Median over the snapshots (all / z < 1): ΔN/O branch {f2(s_['dno_50'][0])} / {f2(s_['dno_50'][1])}, "
            f"@O/H {f2(s_['dno_oh_50'][0])} / {f2(s_['dno_oh_50'][1])}, @M* {f2(s_['dno_m_50'][0])} / {f2(s_['dno_m_50'][1])}; "
            f"ΔC/O branch {f2(s_['dco_50'][0])} / {f2(s_['dco_50'][1])}, @O/H {f2(s_['dco_oh_50'][0])} / "
            f"{f2(s_['dco_oh_50'][1])}, @M* {f2(s_['dco_m_50'][0])} / {f2(s_['dco_m_50'][1])}.")
        say("")
    so, sc = R["ab_sum_omega"], R["ab_sum_control"]
    frac_left = so["dno_oh_50"][0] / so["dno_50"][0] if so["dno_50"][0] else np.nan
    R["frac_left"] = frac_left
    gone = abs(so["dno_oh_50"][0]) < 0.5 * abs(so["dno_50"][0])
    say(f"**Fixed-O/H verdict.** The N/O jump against the branch ({f2(so['dno_50'][0])} dex, median over the snapshots) "
        f"is {f2(so['dno_oh_50'][0])} dex at fixed O/H and {f2(so['dno_m_50'][0])} at fixed M*: "
        + ("it largely DISAPPEARS at fixed O/H (the panel should switch to MID_REF = 'fixed_oh')." if gone else
           "it does NOT disappear at fixed O/H (it is not the quenched galaxies' higher O/H moving them along the "
           "N/O-O/H relation), so the panel keeps the branch reference.")
        + f" C/O: {f2(so['dco_50'][0])} against the branch, {f2(so['dco_oh_50'][0])} at fixed O/H, "
        f"{f2(so['dco_m_50'][0])} at fixed M*.")
    say("")
    # ── timing
    say("## When the jump appears (first quenching, before any merger; nearest snapshot to t_q + Δt, alive only)"); say("")
    for nm in ("omega", "control"):
        J, S = R["jump"][nm]
        say(f"**{FC.COHORT_PLAIN[nm]}**" + (" (N per draw)" if nm == "control" else "")); say("")
        if S is None:
            say("no quenching events"); say(""); continue
        say("| stage | N | log N/O | Δ vs last SF (paired) | ΔN/O @O/H | log C/O | ΔC/O paired | ΔC/O @O/H | still Q |")
        say("|---|---|---|---|---|---|---|---|---|")
        for st, r in S.iterrows():
            say(f"| {st} | {r.N:.1f} | {r.no:.2f} | {f2(r.dno_pair)} | {f2(r.dno_oh)} | {r.co:.2f} | {f2(r.dco_pair)} | "
                f"{f2(r.dco_oh)} | {r.f_still_q:.2f} |")
        if nm == "omega":
            zq = J[J.stage == "first Q"].z_q
            say(""); say(f"First quenching at z 16/50/84 % = " + " / ".join(f"{v:.2f}" for v in np.percentile(zq, [16, 50, 84]))
                         + f" (N = {len(zq)}).")
        say("")
    So, Sc = R["jump"]["omega"][1], R["jump"]["control"][1]
    R["S"] = (So, Sc)
    say("")
    # ── Rai & Roberts-Borsani
    say("## The OMEGA strip: lull - burst at z~6-8 (OMEGA, MEGATRON, SIMBA)")
    say("")
    say("Middle panel, inside the yellow strip: four markers spread across the strip, left to right OMEGA (filled "
        "circle), SIMBA (open circle, mock lines), SIMBA at fixed O/H (open diamond), MEGATRON (open square); N/O dark "
        "grey, C/O magenta at the same x. Marker-shape legend upper right; no text labels in the panel.")
    say("")
    yl, (emin, emax) = R["mid_ylim_used"]
    say(f"- Middle-panel y-range: {yl[0]:+.2f} to {yl[1]:+.2f} (requested {MID_YLIM[0]:+.2f} to {MID_YLIM[1]:+.2f}); "
        f"the drawn markers, error bars and smoothed bands span {emin:+.3f} to {emax:+.3f} -> "
        + ("everything fits in the requested range." if (yl == MID_YLIM or tuple(yl) == tuple(MID_YLIM))
           else "the range was WIDENED to fit."))
    say("")
    say("**Values plotted in the strip (lull - burst, Δ = lull - bursty; errors = 68 %):**")
    say("")
    say("| marker | sample | ΔlogN/O | ΔlogC/O | how |")
    say("|---|---|---|---|---|")
    how = {"OMEGA": "Rai & Roberts-Borsani (2026) Table 5, SFR-excess Δt = 3 Myr composites; errors in quadrature",
           "SIMBA": f"{R['slb']['N']} m25n512 SF centrals z≈6-8, EW0(Hb) < {EW_LULL:g} / >= {EW_BURST:g} A, mock lines "
                    "(UV N/O, ICF(U) C/O), bootstrap",
           "SIMBA_fixedOH": f"same, {STRIP_FIXED} on Te O/H",
           "MEGATRON": "Rai & Roberts-Borsani (2026), EW0(Hb) bins; no errors, no C/O given"}
    shape = {"o": "circle", "D": "diamond", "s": "square"}
    fv = lambda k, q: ("–" if (k, q) not in R["strip"] else  # noqa: E731
                       f"{R['strip'][(k, q)][0]:+.2f}" + (f" (+{R['strip'][(k, q)][1]:.2f}/−{R['strip'][(k, q)][2]:.2f})"
                                                          if np.isfinite(R["strip"][(k, q)][1]) else " (no error)"))
    for key, mk, filled, lab in STRIP_MARKERS:
        say(f"| {'filled' if filled else 'open'} {shape[mk]} | {lab} | {fv(key, 'no')} | {fv(key, 'co')} | {how[key]} |")
    say("")
    say("**Binning differs:** OMEGA's composites are binned by SFR excess (Δt = 3 Myr, Rai & Roberts-Borsani Table 5); "
        f"MEGATRON's and SIMBA's by EW0(Hb) (lull < {EW_LULL:g} A, burst >= {EW_BURST:g} A).")
    say("")
    rb = R["rai"] or {}
    for smp in ("OMEGA", "MEGATRON"):
        if smp not in rb:
            say(f"- {smp}: not in {RAI_RB_CSV}: left out."); continue
        o = rb[smp]
        say(f"- **{smp}** ({o['_binning']}; `{RAI_RB_CSV}`, {o['_source']}):")
        for q, lab in (("logNO", "log N/O"), ("logCO", "log C/O"), ("oh12", "12+log(O/H)")):
            if q not in o:
                if q == "logCO" and smp == "MEGATRON":
                    say("  - log C/O: not given in the available part of the paper: left out.")
                continue
            raw = o["_raw"][o["_raw"].quantity == q].set_index("composite")
            e = lambda c, k: (f"{raw.loc[c, k]:.2f}" if np.isfinite(raw.loc[c, k]) else "–")  # noqa: E731
            say(f"  - {lab}: lull {raw.loc['lull', 'value']:+.2f} (+{e('lull', 'err_up')}/-{e('lull', 'err_dn')}), "
                f"bursty {raw.loc['bursty', 'value']:+.2f} (+{e('bursty', 'err_up')}/-{e('bursty', 'err_dn')}) -> "
                f"Δ = {o[q][0]:+.2f}" + (f" (+{o[q][1]:.2f}/-{o[q][2]:.2f})" if np.isfinite(o[q][1]) else
                                        " (no errors given)") + (" (notes only, not plotted)" if q == "oh12" else ""))
    say("- OMEGA errors = the two opposite sides in quadrature (upper = sqrt(up_lull^2 + dn_bursty^2)); C/O lower "
        "error sqrt(0.06^2 + 0.06^2) = 0.085, quoted as 0.09 elsewhere.")
    say("- OMEGA caveats: binned medians of stacked composites, NOT at fixed O/H (the lull composite is "
        + (f"{rb['OMEGA']['oh12'][0]:+.2f}" if "OMEGA" in rb and "oh12" in rb["OMEGA"] else "richer")
        + " dex richer in O/H); N/O from the UV lines (N IV], N III]); the N/O contrast nearly vanishes at Δt = 20 Myr.")
    sl = R["slb"]
    say(f"- **SIMBA** ({C.SIMS[SIM]}): the {sl['N']} resolved star-forming centrals at z≈8/7/6 with mock spectra "
        f"(regulator_plot headline sample; per z {sl['n_z']}). Δ = median(lull) - median(burst), bootstrap 68 %.")
    say(f"  - N per bin, pooled: lull {sl['n_pool'][0]}, between {sl['n_pool'][1]}, burst {sl['n_pool'][2]} "
        f"(fraction at z~8: lull {sl['f_z8'][0]:.2f}, burst {sl['f_z8'][1]:.2f}"
        + (": the burst bin leans to higher z" if sl['f_z8'][1] > sl['f_z8'][0] + 0.05 else "") + "). Per z "
        "(lull / between / burst, median EW0(Hb)): " + "; ".join(f"z~{zt}: {a}/{b}/{c} ({m:.0f} A)" for zt, (a, b, c, m)
                                                             in sl["n_bins"].items()) + ". "
        + (f"A bin has < {EW_NMIN} galaxies: see the median split." if sl["small_bin"] else
           f"Every bin has >= {EW_NMIN} galaxies; the per-z median split is given as a check only."))
    fm = lambda x: f"{x[0]:+.2f} (+{x[1]:.2f}/-{x[2]:.2f})"  # noqa: E731
    say("")
    say("| SIMBA lull - burst | ΔN/O mock (UV) | ΔC/O mock (ICF U) | ΔN/O true | ΔC/O true | ΔO/H Te | ΔO/H true |")
    say("|---|---|---|---|---|---|---|")
    for lab, o in [("pooled, EW bins (plotted: mock)", sl["pooled"])] + \
                  [(f"z~{zt}, EW bins", v) for zt, v in sl["per_z"].items()] + [("per-z median EW split", sl["median_split"])]:
        say(f"| {lab} | {fm(o['no_mock'])} | {fm(o['co_mock'])} | {fm(o['no_true'])} | {fm(o['co_true'])} | "
            f"{fm(o['oh_te'])} | {fm(o['oh_true'])} |")
    po = sl["pooled"]
    say("")
    say(f"- SIMBA true vs mock: ΔN/O mock - true = {po['no_mock'][0] - po['no_true'][0]:+.2f} dex, ΔC/O mock - true = "
        f"{po['co_mock'][0] - po['co_true'][0]:+.2f} dex (the line methods "
        + ("amplify" if abs(po['no_mock'][0]) > abs(po['no_true'][0]) else "damp") + " the N/O contrast).")
    if "OMEGA" in rb:
        so = R["ab_sum_omega"]
        rb = rb["OMEGA"]
        say(f"- For comparison, SIMBA's quenched - star-forming offset (median over the snapshots): N/O "
            f"{so['dno_50'][0]:+.2f} dex against the branch, {so['dno_oh_50'][0]:+.2f} at fixed O/H; C/O "
            f"{so['dco_50'][0]:+.2f} / {so['dco_oh_50'][0]:+.2f}. Note the different clocks: OMEGA's lull is ~3 Myr "
            "after the last burst, SIMBA's jump builds over 0.5-1 Gyr after quenching (timing table above), and SIMBA's "
            "jump is in a quenched galaxy at z < 2.5, not a lull at z = 6-8.")
    say("")
    # ── caption
    fr = R["frac"]["z = 0.41"]
    say("## Suggested caption"); say("")
    nC, PC, _ = R["coh"]["omega"]
    s0 = R["sel"]["p"][1]
    lbs = R["lb_sum"]
    surv = [tr for tr in R["indiv"] if tr["survives"]]
    nsf, nq = sum(tr["fate"] == "sf" for tr in surv), sum(tr["fate"] == "q" for tr in surv)
    st = R["strip"]
    g = lambda k, q: f"{st[(k, q)][0]:+.2f}"  # noqa: E731
    say(f"**The OMEGA-like galaxies followed forward in SIMBA.** Galaxies in SIMBA's {C.SIMS[SIM]} box that match "
        f"OMEGA's selection at z = 6-8 (yellow band; N = {len(D['G']['omega'][0])}) are followed to z = 0.4, well "
        f"beyond z = 8.5, where the MEGATRON zoom simulations stop (grey band). *Top:* molecular gas fraction "
        f"log M_H2/M*. Thick black line and grey band: median and 16-84 % of the cohort (every member still alive at "
        f"that time); open circle: the cohort at selection (median and 16-84 %). Thin lines: the {len(surv)} galaxies that "
        f"survive without merging to z = 0.4, coloured by their state there (blue: star-forming, {nsf}; orange: "
        f"quenched, {nq}); triangles on the bottom edge mark snapshots with no molecular gas. Dashed: a stellar-mass-"
        f"matched control sample. The gas fraction falls from {s0:+.1f} dex at selection to {PC[r04, 1]:+.1f} at "
        f"z = 0.4; the star marks the median (16-84 %) of the ALMA quiescent galaxies (ALMA QGs), {R['off_coh']:+.1f} "
        f"dex above the cohort median. *Middle:* N/O (dark grey) and C/O (magenta) contrast between galaxies in a lull "
        f"and in a burst of star formation, Δlog(X/O) = lull − burst. Inside the yellow band, z ≈ 6-8: OMEGA "
        f"(filled circle; Rai & Roberts-Borsani 2026, SFR-excess composites), SIMBA from mock emission lines (open "
        f"circle; EW0(Hβ) < {EW_LULL:g} Å vs ≥ {EW_BURST:g} Å), the same at fixed O/H (open diamond) and MEGATRON "
        f"(open square, N/O only). Lines and bands (bootstrap 68 %): the SIMBA cohort, from its selection on, split "
        f"at its median SFR10/SFR100 at each snapshot. SIMBA reproduces OMEGA's N/O contrast at z ≈ 6-8 "
        f"({g('SIMBA', 'no')} vs {g('OMEGA', 'no')} dex; {g('SIMBA_fixedOH', 'no')} at fixed O/H), and it fades "
        f"to {f2(lbs[('z 4-6', 'dno')][0])} dex at z = 4-6 and {f2(lbs[('z 1-2', 'dno')][0])} at z = 1-2. "
        f"*Bottom:* fraction of the cohort that is star-forming, quenched or merged; {fr['merged']:.0%} have merged "
        "by z = 0.4.")
    say("")
    say("Removed from the panels (now in the caption above): 'OMEGA-like cohort (N = 41)', 'selection', "
        "'19 survivors, state at z≈1' (now z = 0.4), 'SIMBA cohort, split at the median SFR10/SFR100', "
        "'lull − burst, z≈6–8', 'SIMBA at fixed O/H', '(zoom)', the rotated sample names in the strip, the "
        "selection point's horizontal bar (it spanned the selection times "
        f"{R['sel']['t_lo']:.2f}-{R['sel']['t_hi']:.2f} Gyr; the marker sits at the median, {R['sel']['t']:.2f} Gyr).")
    say("")
    FC.save_text(path, "\n".join(L) + "\n")
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=C.REPO)
    ap.add_argument("--path-prefix", default="")
    ap.add_argument("--outdir", default=None, help="default: <root>/output/omega_feasibility/figures")
    ap.add_argument("--no-tex", action="store_true")
    a = ap.parse_args(argv)
    from omega_feasibility import make_statement_figure as V1
    outdir = a.outdir or os.path.join(FC.cd(a.root), "figures")
    D, R = compute(a.root, a.path_prefix)
    figure(D, R, outdir, V1.tex_ok() and not a.no_tex)
    L = notes(D, R, os.path.join(outdir, "fig_omega_evolution_gas_notes.md"), "figures/fig_omega_evolution_gas.pdf")
    print("\n".join(L))


if __name__ == "__main__":
    main()
