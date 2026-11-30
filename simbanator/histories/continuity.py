"""Are the traced main branches continuous through space? (QC of the progenitor links.)

A main branch walked on wrong links jumps to another galaxy: between two snapshots its position moves by
far more than its own velocity can carry it. For every step ``s -> s-1`` of every chain this compares the
observed displacement with the one its peculiar velocity predicts,

    dx_pred = 0.5 (v_s + v_{s-1}) * dt / a_mid        (comoving; v physical km/s, dt = t(s) - t(s-1))
    resid   = a_mid * | minimage(x_s - x_{s-1}) - dx_pred |      (physical kpc)

and flags a JUMP when ``resid > max(floor_kpc, k_rhalf * r_half)`` (r_half = the larger stellar half-mass
radius of the two, physical). A correctly linked satellite in a cluster can still move off its straight
line (acceleration ~ v^2 / r over ~0.1-0.2 Gyr), so the thresholds are knobs and the residuals are kept:
the same galaxies walked on two kinds of links (star-ID vs caesar progen) give the comparison that does not
depend on them. A BREAK is a chain that stops (no progenitor) before its end snapshot while still massive
(``M* >= break_mstar``): a galaxy that size does not form in one step.

Catalogue units (caesar): ``pos`` / ``radii`` comoving kpc, ``vel`` physical km/s, ``boxsize`` comoving kpc.
"""
import h5py
import numpy as np

KM_PER_KPC = 3.0856775814913673e16
S_PER_GYR = 3.15576e16

POSVEL_COLUMNS = ("idx", "x", "y", "z", "vx", "vy", "vz", "rhalf", "mstar", "central")


def read_posvel(cat_path):
    """One catalogue -> (``{column: array}`` with the :data:`POSVEL_COLUMNS`, redshift, box size [ckpc])."""
    with h5py.File(cat_path, "r") as f:
        att = f["simulation_attributes"].attrs
        z, box = float(att["redshift"]), float(att["boxsize"])
        if "galaxy_data/pos" not in f:                       # an early catalogue with no galaxy
            return {k: np.empty(0) for k in POSVEL_COLUMNS}, z, box
        g = f["galaxy_data"]
        for k, u in (("pos", "kpccm"), ("vel", "km/s"), ("dicts/radii.stellar_half_mass", "kpccm")):
            unit = g[k].attrs.get("unit", u)
            unit = unit.decode() if isinstance(unit, bytes) else unit
            if unit != u:
                raise ValueError(f"{cat_path}: galaxy_data/{k} in {unit!r}, expected {u!r}")
        pos, vel = g["pos"][:].astype(float), g["vel"][:].astype(float)
        n = len(pos)
        cols = dict(idx=np.arange(n, dtype=float), x=pos[:, 0], y=pos[:, 1], z=pos[:, 2],
                    vx=vel[:, 0], vy=vel[:, 1], vz=vel[:, 2],
                    rhalf=g["dicts/radii.stellar_half_mass"][:].astype(float),
                    mstar=g["dicts/masses.stellar"][:].astype(float),
                    central=g["central"][:].astype(float) if "central" in g else np.full(n, np.nan))
    return cols, z, box


def trace_posvel(sb, anchors, end_snap, links=None, verbose=True):
    """The main branches of ``anchors`` (``{snap: catalogue indices}``) with position / velocity / size.

    Same walk as :func:`.properties.anchor_histories` (``end_snap``: ``{anchor: last snapshot}``).
    Returns ``(state, boxsize)``.
    """
    from .properties import trace_main_branches
    from .trees import main_progenitors
    hi, lo = max(anchors), min(end_snap[a] for a in anchors)
    box = {}

    def _read(s):
        cols, z, b = read_posvel(sb.get_caesar_file(s))
        box[s] = b
        return cols, z

    prog = lambda s: None if s <= lo else main_progenitors(sb, s, links=links)
    state = trace_main_branches({int(a): np.asarray(v, np.int64) for a, v in anchors.items()}, hi, lo, _read, prog,
                                end_snap=end_snap, verbose=verbose)
    return state, float(np.median(list(box.values())))


def step_residuals(st, boxsize, cosmology=None):
    """Per step (rows ``i -> i+1``, i.e. snapshot ``snaps[i] -> snaps[i+1]``) and per chain:
    ``resid`` [physical kpc], ``travel`` = |dx_pred| [physical kpc], ``rhalf`` [physical kpc, the larger of
    the two], ``dlogm`` = log10 M*(s) - log10 M*(s-1). Arrays ``(n_snap - 1, n_gal)``, NaN where either end is
    missing."""
    if cosmology is None:
        from astropy.cosmology import Planck15 as cosmology
    d = st["data"]
    z = np.asarray(st["z"], float)
    a = 1.0 / (1.0 + z)
    t = cosmology.age(z).value                                    # Gyr, decreasing down the rows
    a_mid = 0.5 * (a[:-1] + a[1:])[:, None]
    dt = ((t[:-1] - t[1:]) * S_PER_GYR)[:, None]                  # s, > 0
    X = np.stack([d["x"], d["y"], d["z"]], -1)                    # (n_snap, n_gal, 3) comoving kpc
    V = np.stack([d["vx"], d["vy"], d["vz"]], -1)
    dx = X[:-1] - X[1:]
    dx -= boxsize * np.round(dx / boxsize)                        # minimum image (periodic box)
    pred = 0.5 * (V[:-1] + V[1:]) * dt[..., None] / KM_PER_KPC / a_mid[..., None]
    resid = a_mid * np.linalg.norm(dx - pred, axis=-1)
    travel = a_mid * np.linalg.norm(pred, axis=-1)
    rh = d["rhalf"] * a[:, None]
    rhalf = np.fmax(rh[:-1], rh[1:])
    with np.errstate(divide="ignore", invalid="ignore"):
        dlogm = np.log10(d["mstar"][:-1]) - np.log10(d["mstar"][1:])
    return dict(resid=resid, travel=travel, rhalf=rhalf, dlogm=dlogm)


def continuity_table(state, boxsize, floor_kpc=30.0, k_rhalf=5.0, break_mstar=1e9, cosmology=None):
    """One row per chain and one per flagged step.

    Returns ``(chains, jumps)`` (pandas): chains = anchor, gal_id, central (at the anchor), mstar (anchor),
    n_step, n_jump, first_jump_snap, max_resid_kpc, max_resid_over_thr, broken, break_snap, mstar_at_break;
    jumps = anchor, gal_id, snap (the later snapshot of the step), idx / idx_prev (catalogue index at snap /
    snap - 1), resid_kpc, travel_kpc, rhalf_kpc, thr_kpc,
    dlogm.
    """
    import pandas as pd
    chains, jumps = [], []
    for a, st in sorted(state.items()):
        d, snaps = st["data"], np.asarray(st["snaps"])
        if len(snaps) < 2:
            continue
        R = step_residuals(st, boxsize, cosmology)
        thr = np.fmax(floor_kpc, k_rhalf * np.nan_to_num(R["rhalf"], nan=0.0))
        ok = np.isfinite(R["resid"])
        jump = ok & (R["resid"] > thr)
        with np.errstate(invalid="ignore"):
            over = np.where(ok, R["resid"] / thr, np.nan)
        alive = np.isfinite(d["mstar"])
        for j, gid in enumerate(st["ids"]):
            rows = np.where(alive[:, j])[0]
            last = rows.max() if len(rows) else -1
            broken = 0 <= last < len(snaps) - 1 and d["mstar"][last, j] >= break_mstar
            js = np.where(jump[:, j])[0]
            chains.append(dict(anchor=int(a), gal_id=int(gid), central=d["central"][0, j], mstar=d["mstar"][0, j],
                               n_step=int(ok[:, j].sum()), n_jump=len(js),
                               first_jump_snap=int(snaps[js[0]]) if len(js) else -1,
                               max_resid_kpc=np.nanmax(R["resid"][:, j]) if ok[:, j].any() else np.nan,
                               max_resid_over_thr=np.nanmax(over[:, j]) if ok[:, j].any() else np.nan,
                               broken=bool(broken), break_snap=int(snaps[last]) if broken else -1,
                               mstar_at_break=d["mstar"][last, j] if broken else np.nan))
            for i in js:
                jumps.append(dict(anchor=int(a), gal_id=int(gid), snap=int(snaps[i]),
                                  idx=int(d["idx"][i, j]), idx_prev=int(d["idx"][i + 1, j]), resid_kpc=R["resid"][i, j],
                                  travel_kpc=R["travel"][i, j], rhalf_kpc=R["rhalf"][i, j], thr_kpc=thr[i, j],
                                  dlogm=R["dlogm"][i, j]))
    cols_j = ["anchor", "gal_id", "snap", "idx", "idx_prev", "resid_kpc", "travel_kpc", "rhalf_kpc", "thr_kpc", "dlogm"]
    return pd.DataFrame(chains), pd.DataFrame(jumps, columns=cols_j)
