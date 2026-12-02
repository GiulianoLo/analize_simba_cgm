"""Robustness of the direct-Te O/H mixing bias to the ionisation parameter: the varied-U grid (data-service
release 240, plane-parallel, axes age x Z x n_H x U) with a per-particle U.

lines.py puts every particle on the "ref" grid, whose U is fixed by its age and Z (U ~ Q^1/3, log U ~ -2.2 for
SIMBA's young stars). Here each particle gets its own U from the volume-averaged U of a Stromgren sphere
(Gutkin+16, eq. 3 with Q the particle's HI-ionising photon rate):

    U_p = (3 alpha_B^(2/3) / 4c) * (3 Q_p eps^2 n_H / 4 pi)^(1/3),     Q_p = m_p * q(age, Z)   [q per Msun, grid]

at n_H = REF_NH (the ref grid's 316 cm^-3, interpolated between the 10^2 and 10^3 nodes). The filling factor eps is
one number per run, calibrated so that the median over galaxies of the Hbeta-weighted log U equals a target: OMEGA's
median log U ("strom_med"), and its 16th / 84th percentiles ("strom_p16", "strom_p84") as brackets. Runs:

    ref_check   the ref grid through THIS script's interpolation: must reproduce omega_lines.csv (validation)
    control     the varied grid at the ref model's own U per particle: the plane-parallel geometry plus the 1-dex U
                node spacing, before any change of U
    strom_*     the varied grid at the Stromgren U (above)

and the single-node test of the varied grid (ages <= 10 Myr, Z 1e-4 - 0.014, n_H = REF_NH) at log U = -3, -2, -1 and
at each run's median log U: the "single H II region" bias at that U.

The line interpolation is Synthesizer's own scheme, reimplemented with h5py so that the 8 GB of spectra are never
read: cloud-in-cell (multilinear) weights in log10 of every axis (all axes are "log_on_read"), clamped at the edges,
on the grid's tabulated line luminosities, weighted by the particle's initial mass. ref_check verifies it.

Outputs (output/<sim>/omega_feasibility/ or --outdir):
    omega_lines_variedU.csv          per galaxy and run: oh12_te, oh12_hb, oh12_hb_std, logU_hb, logL_Hb, ...
    omega_lines_variedU_<run>.csv    z_target, galaxy_id, oh12_te, oh12_hb, oh12_hb_std (make_statement_figure --varied-u)
    varied_u_check.md                the comparison, also printed

    python -m omega_feasibility.varied_u [--sim cis25] [--zt 6] [--root <repo copy>] [--outdir DIR] [--grid FILE]

Needs the Synthesizer env (synthesizer.abundances for the grid's O/H pattern; pyneb), like lines.py --stage lines.
"""
import argparse
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omega_feasibility import config as C  # noqa: E402
from omega_feasibility import lines as L  # noqa: E402

VGRID = "bpass-2.2.1-bin_chabrier03-0.1_300.0_cloudy-c23.01-sps_varied_ionisation_parameter_hydrogen_density_planeparallel"
REF_NH = 316.23            # cm^-3: the ref grid's density
ALPHA_B = 2.59e-13         # cm^3 s^-1, case B at 1e4 K
C_CGS = 2.998e10
NODE_LOGU = (-3.0, -2.0, -1.0)


def grid_dir():
    return C.LINE_GRID_DIR or os.environ.get("SYNTHESIZER_GRID_DIR") or os.path.expanduser("~/.local/share/Synthesizer/grids")


class GridLines:
    """The tabulated line luminosities of a grid file (LINES only) and its axes in log10, plus log q_HI(age, Z)."""

    def __init__(self, path):
        t0 = time.time()
        self.path = path
        with h5py.File(path, "r") as f:
            self.axes = [a.decode() if isinstance(a, bytes) else str(a) for a in f.attrs["axes"]]
            self.lax = [np.log10(f["axes"][a][:]) for a in self.axes]
            ids = [i.decode() if isinstance(i, bytes) else str(i) for i in f["lines/id"][:]]
            want = [ids.index(v) for v in L.LINES.values()]
            lum = f["lines/luminosity"][...]                    # (..., n_lines): ~100 MB for the varied grid
            self.lum = np.ascontiguousarray(lum[..., want])
            lq = f["log10_specific_ionising_luminosity/HI"][...]
            # the varied grid repeats the incident q_HI(age, Z) at every (n_H, U) node: check, then take one
            while lq.ndim > 2:
                if np.nanmax(np.abs(lq - lq[..., :1])) > 1e-6:
                    raise ValueError("q_HI differs between the n_H / U nodes")
                lq = lq[..., 0]
            self.lq = lq
            self.lq_axes = [np.log10(f["axes"][a][:]) for a in ("ages", "metallicities")]
            self.failures = f["failures"][...] if "failures" in f else None
        print(f"  grid {os.path.basename(path)}: axes {self.axes} {self.lum.shape[:-1]}, {time.time() - t0:.0f} s", flush=True)

    def interp(self, coords, mass):
        """coords = {axis: log10 value per particle}; -> (N, len(LINES)) line luminosities, mass-weighted."""
        n = len(mass)
        idx, frac = [], []
        for a, ax in zip(self.axes, self.lax):
            x = np.clip(np.asarray(coords[a], float), ax[0], ax[-1])
            i = np.clip(np.searchsorted(ax, x, side="right") - 1, 0, len(ax) - 2)
            idx.append(i); frac.append((x - ax[i]) / (ax[i + 1] - ax[i]))
        out = np.zeros((n, self.lum.shape[-1]))
        d = len(self.axes)
        for corner in range(2 ** d):
            w = np.ones(n); ii = []
            for k in range(d):
                b = (corner >> k) & 1
                w = w * (frac[k] if b else 1 - frac[k]); ii.append(idx[k] + b)
            out += w[:, None] * self.lum[tuple(ii)]
        return out * np.asarray(mass, float)[:, None]

    def logq(self, lage, lz):
        from scipy.interpolate import RegularGridInterpolator
        la, lzg = self.lq_axes
        rgi = RegularGridInterpolator((la, lzg), self.lq)
        return rgi(np.column_stack([np.clip(lage, la[0], la[-1]), np.clip(lz, lzg[0], lzg[-1])]))


def stromgren_logU(logQ, log_eps, nh=REF_NH):
    return np.log10(3 * ALPHA_B ** (2 / 3) / (4 * C_CGS)) + (logQ + 2 * log_eps + np.log10(3 * nh / (4 * np.pi))) / 3


def galaxies(gid, Lp, nums, lu):
    """Per galaxy: summed lines -> diagnostics (lines.diagnostics), Hbeta-weighted truth, spread, log U."""
    ug, inv = np.unique(gid, return_inverse=True)
    bc = lambda w: np.bincount(inv, weights=w, minlength=len(ug))  # noqa: E731
    Ls = {k: bc(Lp[:, j]) for j, k in enumerate(L.LINES)}
    df = pd.DataFrame({"galaxy_id": ug})
    for k, v in L.diagnostics(Ls).items():
        df[k] = v
    df["logL_Hb"] = L._log(Ls["Hb"])
    w = Lp[:, list(L.LINES).index("Hb")]
    with np.errstate(all="ignore"):
        S = {e: bc(w * nums[e]) for e in ("H", "O")}
        W = bc(w)
        df["oh12_hb"] = 12 + L._log(S["O"] / S["H"])
        oh_p = 12 + L._log(nums["O"] / nums["H"]); ok = np.isfinite(oh_p)
        m1 = bc(np.where(ok, w * oh_p, 0)) / W; m2 = bc(np.where(ok, w * oh_p ** 2, 0)) / W
        df["oh12_hb_std"] = np.sqrt(np.clip(m2 - m1 ** 2, 0, None))
        df["logU_hb"] = bc(w * lu) / W
    return df


def run_lines(G, parts, lu=None, nh=REF_NH):
    """Particle lines on grid G (ref: 2 axes; varied: + n_H, U) with the C/N rescaling of lines.py."""
    co = {"ages": parts["lage"], "metallicities": parts["lz"]}
    if "ionisation_parameters" in G.axes:
        co["ionisation_parameters"] = lu
        co["hydrogen_densities"] = np.full(len(lu), np.log10(nh))
    Lp = G.interp(co, parts["mass"])
    if C.LINE_RESCALE_CN:
        for j, k in enumerate(L.LINES):
            if L.ELEMENT[k] == "C":
                Lp[:, j] *= parts["fC"]
            elif L.ELEMENT[k] == "N":
                Lp[:, j] *= parts["fN"]
    return Lp


def node_test(G, pat, logU, nh=REF_NH, max_age_myr=10.0, zmin=1e-4, zmax=0.014):
    """lines.grid_nodes_test on the varied grid at one U: median and range of oh12_te - grid input O/H (gas)."""
    la, lzg = G.lq_axes
    A, Z = np.meshgrid(la[la <= np.log10(max_age_myr * 1e6)], lzg[(lzg >= np.log10(zmin)) & (lzg <= np.log10(zmax))],
                       indexing="ij")
    A, Z = A.ravel(), Z.ravel()
    co = {"ages": A, "metallicities": Z, "ionisation_parameters": np.full(len(A), logU),
          "hydrogen_densities": np.full(len(A), np.log10(nh))}
    Lp = G.interp(co, np.ones(len(A)))
    d = L.diagnostics({k: Lp[:, j] for j, k in enumerate(L.LINES)})
    dd = d["oh12_te"] - np.interp(Z, pat["logZ"], pat["oh12"])
    dd = dd[np.isfinite(dd)]
    return dict(logU=float(logU), n=int(len(dd)), median=float(np.median(dd)), min=float(dd.min()), max=float(dd.max()))


def stats(df, rng):
    from omega_feasibility.make_statement_figure import boot_median, boot_slope
    x, d = df["oh12_hb_std"].to_numpy(float), (df["oh12_te"] - df["oh12_hb"]).to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(d)
    x, d = x[ok], d[ok]
    m, mci = boot_median(d, rng)
    p, ci = boot_slope(x, d, rng)
    return dict(n=int(ok.sum()), median=m, median_ci=mci.tolist(), p16=float(np.percentile(d, 16)),
                p84=float(np.percentile(d, 84)), slope=float(p[0]), slope_ci=ci[:, 0].tolist(), intercept=float(p[1]),
                logU_med=float(np.nanmedian(df["logU_hb"])), logU_p16=float(np.nanpercentile(df["logU_hb"], 16)),
                logU_p84=float(np.nanpercentile(df["logU_hb"], 84)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="cis25", choices=list(C.SIMS))
    ap.add_argument("--zt", type=int, nargs="+", default=[6])
    ap.add_argument("--root", default=None)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--grid", default=None, help="varied-U grid file (default: <grid dir>/VGRID.hdf5)")
    a = ap.parse_args(argv)
    if a.root:
        C.REPO = os.path.abspath(a.root)
        if "OMEGA_OBS_CSV" not in os.environ:
            C.OBS_CSV = os.path.join(C.REPO, os.path.basename(C.OBS_CSV))
    gref = os.path.join(grid_dir(), C.LINE_GRID + ".hdf5")
    gvar = a.grid or os.path.join(grid_dir(), VGRID + ".hdf5")
    out = a.outdir or C.out_dir(a.sim)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(C.SEED)

    # OMEGA's log U: the targets of the calibration
    obs = pd.read_csv(C.OBS_CSV)
    ou = pd.to_numeric(obs["logU"], errors="coerce").dropna().to_numpy()
    targets = {"strom_med": float(np.median(ou)), "strom_p16": float(np.percentile(ou, 16)),
               "strom_p84": float(np.percentile(ou, 84))}

    # particles of the chosen snapshots, and the sample of the figure (resolved star-forming centrals)
    d = C.out_dir(a.sim) if not a.root else os.path.join(C.REPO, "output", a.sim, "omega_feasibility")
    hz = pd.read_csv(os.path.join(d, "omega_highz.csv"), usecols=["z_target", "galaxy_id", "central", "sfr", "resolved"])
    ref_lines = pd.read_csv(os.path.join(d, "omega_lines.csv"))
    pat = L.grid_pattern(gref)
    if np.abs(L.grid_pattern(gvar)["oh12"] - pat["oh12"]).max() > 1e-6:
        sys.exit("the two grids have different Cloudy abundance patterns: the comparison would mix two effects")
    logU_ref = L.grid_logU(gref)
    Gr, Gv = GridLines(gref), GridLines(gvar)
    if Gv.failures is not None:
        sel = np.ix_(np.arange(Gv.failures.shape[0]), np.arange(Gv.failures.shape[1]),
                     np.where(np.isin(Gv.lax[Gv.axes.index("hydrogen_densities")], [2.0, 3.0]))[0],
                     np.where(Gv.lax[Gv.axes.index("ionisation_parameters")] >= -4)[0])
        nf = int(np.count_nonzero(Gv.failures[sel]))
    else:
        nf = -1
    rows, parts_all = [], []
    with h5py.File(os.path.join(d, "omega_stars.h5"), "r") as f:
        for k in sorted(f):
            g = f[k]
            if int(g.attrs["z_target"]) not in a.zt:
                continue
            met, age, mass = g["met"][:], g["age_myr"][:], g["mass"][:]
            nums = L.particle_numbers(met)
            lz = L.grid_metallicity(nums, L._log(met[:, 0]), pat)
            lage = np.log10(np.clip(age, 1e-3, None) * 1e6)
            fC, fN = L.cn_factors(nums, lz, pat)
            parts = dict(lage=lage, lz=lz, mass=mass, fC=fC, fN=fN)
            gid = g["galaxy_id"][:]
            zt = int(g.attrs["z_target"])
            lu_ref = logU_ref(lage, lz)
            logQ = np.log10(np.asarray(mass, float)) + Gv.logq(lage, lz)
            res = {}
            res["ref_check"] = galaxies(gid, run_lines(Gr, parts), nums, lu_ref)
            res["control"] = galaxies(gid, run_lines(Gv, parts, lu=np.clip(lu_ref, -4, -1)), nums, lu_ref)
            sf = hz[(hz.z_target == zt) & hz.central.astype(bool) & (hz.sfr > 0) & hz.resolved]
            for name, tgt in targets.items():
                le = 0.0
                for _ in range(4):   # U shifts the Hbeta weights a little: iterate the calibration
                    lu = np.clip(stromgren_logU(logQ, le), -4, -1)
                    df = galaxies(gid, run_lines(Gv, parts, lu=lu), nums, lu)
                    med = np.nanmedian(df[df.galaxy_id.isin(sf.galaxy_id)]["logU_hb"])
                    le += 1.5 * (tgt - med)          # log U = const + (2/3) log eps
                lu = np.clip(stromgren_logU(logQ, le), -4, -1)
                df = galaxies(gid, run_lines(Gv, parts, lu=lu), nums, lu)
                df.attrs.update(log_eps=float(le), clipped=float(np.mean((stromgren_logU(logQ, le) < -4) |
                                                                          (stromgren_logU(logQ, le) > -1))))
                res[name] = df
            for name, df in res.items():
                df.insert(0, "run", name); df.insert(0, "z_target", zt)
                df["sf_resolved"] = df.galaxy_id.isin(sf.galaxy_id)
                df["log_eps"] = df.attrs.get("log_eps", np.nan); df["frac_particles_clipped"] = df.attrs.get("clipped", np.nan)
                rows.append(df)
            print(f"  [{a.sim} z~{zt}] {len(mass)} particles, {len(np.unique(gid))} galaxies", flush=True)
    T = pd.concat(rows, ignore_index=True)
    T.to_csv(os.path.join(out, "omega_lines_variedU.csv"), index=False)
    for name in T.run.unique():
        T[T.run == name][["z_target", "galaxy_id", "oh12_te", "oh12_hb", "oh12_hb_std", "logU_hb"]].to_csv(
            os.path.join(out, f"omega_lines_variedU_{name}.csv"), index=False)

    # validation: ref_check vs lines.py (same galaxies)
    rc = T[T.run == "ref_check"].merge(ref_lines[["z_target", "galaxy_id", "oh12_te", "logL_Hb", "oh12_hb", "logU_hb"]],
                                       on=["z_target", "galaxy_id"], suffixes=("", "_lines"))
    dv = {c: float(np.nanmax(np.abs(rc[c] - rc[c + "_lines"]))) for c in ("oh12_te", "logL_Hb", "oh12_hb", "logU_hb")}

    S = {name: stats(T[(T.run == name) & T.sf_resolved], rng) for name in T.run.unique()}
    nodes = [node_test(Gv, pat, u) for u in NODE_LOGU]
    nodes += [node_test(Gv, pat, S[n]["logU_med"]) for n in ("control", *targets)]
    ref_nodes = os.path.join(C.REPO, "output", "omega_feasibility", "omega_lines_gridtest.csv")
    rn = pd.read_csv(ref_nodes) if os.path.exists(ref_nodes) else None
    rn_med = float(np.nanmedian(rn.oh12_te - rn.oh12_in_gas)) if rn is not None else np.nan

    f3 = lambda v: f"{v:+.3f}"  # noqa: E731
    ci = lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]"  # noqa: E731
    lines = [f"# Varied-U check of the Te O/H mixing bias ({C.SIMS[a.sim]}, z~{a.zt})", "",
             f"ref grid `{C.LINE_GRID}` (spherical, ref U model); varied grid `{os.path.basename(gvar)}` "
             f"(plane-parallel, log U nodes {np.round(Gv.lax[Gv.axes.index('ionisation_parameters')], 2).tolist()}, "
             f"log n_H nodes {np.round(Gv.lax[Gv.axes.index('hydrogen_densities')], 2).tolist()}); n_H = {REF_NH} cm^-3. "
             f"Failed Cloudy models at n_H = 1e2, 1e3: {nf}.", "",
             f"U prescription: Stromgren volume average (Gutkin+16), U_p ~ (Q_p eps^2 n_H)^(1/3), Q_p = m_p q_HI(age, Z); "
             f"eps calibrated per run so that the median Hbeta-weighted log U of the galaxies = the target. OMEGA log U: "
             f"N = {len(ou)}, median {targets['strom_med']:+.2f}, 16 % {targets['strom_p16']:+.2f}, 84 % {targets['strom_p84']:+.2f}.", "",
             "## Validation (this script's interpolation on the ref grid vs omega_lines.csv, all galaxies)",
             "max |difference|: " + ", ".join(f"{k} {v:.2e}" for k, v in dv.items()), "",
             "## Delta(O/H) = O/H_Te - O/H_true(Hbeta) of the resolved star-forming centrals",
             "| run | N | median log U (16-84 %) | log eps | particles clipped | median Delta (68 % boot) | 16-84 % | slope vs sigma (68 % boot) |",
             "|---|---|---|---|---|---|---|---|"]
    for name, s in S.items():
        sub = T[(T.run == name) & T.sf_resolved]
        lines.append(f"| {name} | {s['n']} | {s['logU_med']:+.2f} ({s['logU_p16']:+.2f}, {s['logU_p84']:+.2f}) | "
                     f"{sub.log_eps.iloc[0]:+.2f} | {100 * sub.frac_particles_clipped.iloc[0]:.0f} % | "
                     f"{f3(s['median'])} {ci(s['median_ci'])} | {f3(s['p16'])} .. {f3(s['p84'])} | "
                     f"{f3(s['slope'])} {ci(s['slope_ci'])} |"
                     if name.startswith("strom") else
                     f"| {name} | {s['n']} | {s['logU_med']:+.2f} ({s['logU_p16']:+.2f}, {s['logU_p84']:+.2f}) | - | - | "
                     f"{f3(s['median'])} {ci(s['median_ci'])} | {f3(s['p16'])} .. {f3(s['p84'])} | "
                     f"{f3(s['slope'])} {ci(s['slope_ci'])} |")
    lines += ["", "## Single nodes of the varied grid (ages <= 10 Myr, Z 1e-4 - 0.014): oh12_te - input O/H (gas)",
              f"ref grid nodes (lines.py): median {f3(rn_med)}", "| log U | n | median | min | max |", "|---|---|---|---|---|"]
    lines += [f"| {r['logU']:+.2f} | {r['n']} | {f3(r['median'])} | {f3(r['min'])} | {f3(r['max'])} |" for r in nodes]
    txt = "\n".join(lines) + "\n"
    with open(os.path.join(out, "varied_u_check.md"), "w") as fh:
        fh.write(txt)
    print(txt)
    print("->", out)


if __name__ == "__main__":
    main()
