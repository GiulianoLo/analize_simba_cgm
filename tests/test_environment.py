"""G5: histories.environment against residual_dust_quenching Part 8 / §7b / V.9 (verbatim, on toy catalogues)."""
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

from simbanator.histories import environment as EN
from simbanator.histories import branches as BR
from simbanator.histories.events import events_table

H, BOXKPC = 0.68, 36764.70588235294          # m25n512: boxsize in h-less comoving kpc (= galaxy_data/pos units)


def _catalogue(path, seed, z=0.5, n=400, nhalo=60):
    rng = np.random.default_rng(seed)
    hpos = rng.uniform(0, BOXKPC, (nhalo, 3))
    parent = rng.integers(-1, nhalo, n)
    parent[:nhalo] = np.arange(nhalo)                       # every halo has a galaxy
    pos = np.where(parent[:, None] >= 0, hpos[np.clip(parent, 0, None)] + rng.normal(0, 300, (n, 3)),
                   rng.uniform(0, BOXKPC, (n, 3)))
    pos[:5] = [[10, 10, 10], [BOXKPC - 20, 15, 12], [5, BOXKPC - 3, 8], [BOXKPC - 1, BOXKPC - 1, 3], [30, 25, 40]]
    pos = np.mod(pos, BOXKPC)                               # caesar positions live inside the box
    ms = 10 ** rng.uniform(8, 11.5, n)
    a = 1 / (1 + z)
    with h5py.File(path, "w") as f:
        s = f.create_group("simulation_attributes")
        s.attrs.update(boxsize=BOXKPC, hubble_constant=H, redshift=z, scale_factor=a)
        g = f.create_group("galaxy_data"); d = g.create_group("dicts")
        g["parent_halo_index"] = parent
        g["pos"] = pos.astype(np.float32); g["pos"].attrs["unit"] = "kpccm"
        g["central"] = rng.random(n) < 0.5
        for k, scale in (("stellar", 1), ("gas", 0.3), ("dust", 1e-3), ("HI", 0.1), ("H2", 0.05)):
            d[f"masses.{k}"] = ms * scale * rng.uniform(0.2, 2, n)
        hd = f.create_group("halo_data").create_group("dicts")
        hm = 10 ** rng.uniform(11, 14.5, nhalo)
        for k, v in (("masses.total", hm), ("virial_quantities.m200c", 0.8 * hm), ("masses.gas", 0.1 * hm),
                     ("masses.stellar", 0.02 * hm), ("masses.HI", 1e-3 * hm), ("masses.H2", 5e-4 * hm),
                     ("masses.dust", 1e-5 * hm), ("metallicities.mass_weighted", np.full(nhalo, 0.01)),
                     ("temperatures.mass_weighted_cgm", 10 ** rng.uniform(5, 7, nhalo)),
                     ("virial_quantities.temperature", 10 ** rng.uniform(5, 7, nhalo))):
            hd[k] = v
        hd["virial_quantities.r200c"] = 300 * (hm / 1e12) ** (1 / 3) / a
        hd["virial_quantities.r200c"].attrs["unit"] = "kpccm"
    return path


# ── residual_dust_quenching, verbatim (but for the reader and the box fix in 7N) ─────────────────────

def _old_7a(path, gxs):
    with h5py.File(path, "r") as f:
        parent = np.asarray(f["galaxy_data/parent_halo_index"][:], dtype=np.int64)
        arr = {c: np.asarray(f[f"galaxy_data/dicts/masses.{p}"][:], dtype=np.float64)
               for c, p in dict(star="stellar", gas="gas", dust="dust", HI="HI", H2="H2").items()}
    valid = parent >= 0
    nhalo = int(parent[valid].max()) + 1
    cnt = np.bincount(parent[valid], minlength=nhalo)
    sums = {c: np.bincount(parent[valid], weights=arr[c][valid], minlength=nhalo) for c in arr}
    gv = np.where(valid)[0]
    order = gv[np.argsort(arr["star"][gv], kind="stable")]
    central = np.full(nhalo, -1, dtype=np.int64)
    central[parent[order]] = order
    S = {k: np.full(len(gxs), np.nan) for k in ("Nmemb", "Nsat", "is_central", "Msat_gas", "Msat_dust", "Msat_HI",
                                                "Msat_H2", "Mgal_gas_halo")}
    for i, gx in enumerate(gxs):
        h = parent[gx]
        if h < 0:
            continue
        c = central[h]
        S["Nmemb"][i] = cnt[h]; S["Nsat"][i] = cnt[h] - 1; S["is_central"][i] = float(gx == c)
        S["Msat_gas"][i] = max(sums["gas"][h] - arr["gas"][c], 0.0); S["Mgal_gas_halo"][i] = sums["gas"][h]
        S["Msat_dust"][i] = max(sums["dust"][h] - arr["dust"][c], 0.0)
        S["Msat_HI"][i] = max(sums["HI"][h] - arr["HI"][c], 0.0)
        S["Msat_H2"][i] = max(sums["H2"][h] - arr["H2"][c], 0.0)
    return S


def _old_7n(path, gxs, NEIGH_K=5, SPHERE_R=2.0, NEIGH_MSTAR_MIN=1e9):
    with h5py.File(path, "r") as f:
        gpos_raw = np.asarray(f["galaxy_data/pos"][:], dtype=np.float64)
        gms = np.asarray(f["galaxy_data/dicts/masses.stellar"][:], dtype=np.float64)
    _L = BOXKPC                       # the fix: the catalogue's box (the notebook used BOX x 1000 "kpc/h")
    R = SPHERE_R * 1000.0 / H         # the fix: Mpc/h -> h-less comoving kpc
    gpos = np.clip(np.mod(gpos_raw, _L), 0.0, _L * (1 - 1e-12))
    tracer = gms >= NEIGH_MSTAR_MIN
    tree = cKDTree(gpos[tracer], boxsize=_L)
    nmean = tracer.sum() / _L ** 3
    Vsph = 4.0 / 3.0 * np.pi * R ** 3
    od, sn = np.full(len(gxs), np.nan), np.full(len(gxs), np.nan)
    for i, gx in enumerate(gxs):
        p = gpos[gx]
        cnt = len(tree.query_ball_point(p, R)) - (1 if tracer[gx] else 0)
        od[i] = cnt / (nmean * Vsph)
        dd, _ = tree.query(p, k=NEIGH_K + 1)
        dd = dd[dd > 0][:NEIGH_K]
        if len(dd) == NEIGH_K and dd[-1] > 0:
            sn[i] = (NEIGH_K / (4.0 / 3.0 * np.pi * dd[-1] ** 3)) / nmean
    return od, sn


def _old_infall(cen_full, mh_full, t_cosmic_yr, CLUSTER_LOGMH=13.0, SAT_PERSIST=2):
    nrec = cen_full.shape[0]
    t_infall = np.full(nrec, np.nan)
    for ri in range(nrec):
        cond = (cen_full[ri] == 0) & (mh_full[ri] >= CLUSTER_LOGMH)
        fin = np.isfinite(cen_full[ri]) & np.isfinite(mh_full[ri])
        idx = np.where(fin)[0]
        idx = idx[np.argsort(t_cosmic_yr[idx])]
        run = 0
        for k, j in enumerate(idx):
            run = run + 1 if cond[j] else 0
            if run >= SAT_PERSIST:
                t_infall[ri] = t_cosmic_yr[idx[k - SAT_PERSIST + 1]]
                break
    return t_infall


def _old_shmr(logMstar, logMhalo, z_anchor, nzbins=3, nmbins=7, nmin=10):
    res, ridge = np.full(logMstar.shape, np.nan), {}
    g = np.isfinite(logMstar) & np.isfinite(logMhalo) & np.isfinite(z_anchor)
    if np.nanmax(z_anchor[g]) - np.nanmin(z_anchor[g]) < 0.05:
        nzbins = 1
    zed = np.nanquantile(z_anchor[g], np.linspace(0, 1, nzbins + 1)); zed[-1] += 1e-9
    for k in range(nzbins):
        inz = g & (z_anchor >= zed[k]) & (z_anchor < zed[k + 1])
        if inz.sum() < nmin:
            continue
        med = np.nanquantile(logMstar[inz], np.linspace(0, 1, nmbins + 1))
        mids, meds = [], []
        for b in range(nmbins):
            inb = inz & (logMstar >= med[b]) & (logMstar <= med[b + 1])
            if inb.sum() >= 5:
                mids.append(np.median(logMstar[inb])); meds.append(np.median(logMhalo[inb]))
        if len(mids) < 3:
            continue
        res[inz] = logMhalo[inz] - np.interp(logMstar[inz], mids, meds)
    return res


# ── the tests ───────────────────────────────────────────────────────────────────────────────────────

def test_snapshot_environment_matches_part8(tmp_path):
    p = _catalogue(tmp_path / "c.hdf5", 1)
    gxs = np.arange(400)
    E = EN.snapshot_environment(p)
    S = _old_7a(p, gxs)
    for new, old in (("n_memb", "Nmemb"), ("n_sat", "Nsat"), ("is_central", "is_central"), ("msat_gas", "Msat_gas"),
                     ("msat_dust", "Msat_dust"), ("msat_hi", "Msat_HI"), ("msat_h2", "Msat_H2"),
                     ("mgal_gas_halo", "Mgal_gas_halo")):
        np.testing.assert_array_equal(E[new], S[old], err_msg=new)
    od, sn = _old_7n(p, gxs)
    np.testing.assert_allclose(E["overdens"], od, rtol=1e-12)
    np.testing.assert_allclose(E["sigma_n"], sn, rtol=1e-12)
    assert np.isfinite(E["overdens"]).all() and (E["is_central"][E["n_memb"] == 1] == 1).all()
    # the halo columns, and the distance to the central (physical kpc, periodic, 0 for the central)
    with h5py.File(p, "r") as f:
        parent = f["galaxy_data/parent_halo_index"][:]
        mt = f["halo_data/dicts/masses.total"][:]
    ok = parent >= 0
    np.testing.assert_array_equal(E["mhalo"][ok], mt[parent[ok]])
    assert np.isnan(E["mhalo"][~ok]).all() and np.isnan(E["is_central"][~ok]).all()
    assert (E["d_cen"][E["is_central"] == 1] == 0).all() and (E["d_cen"][ok] < BOXKPC / 2).all()
    # index= picks rows; out of range / NaN -> NaN
    sub = EN.snapshot_environment(p, index=np.array([3, np.nan, 9999, 0]))
    assert sub["n_memb"][0] == E["n_memb"][3] and np.isnan(sub["n_memb"][1:3]).all()


def test_old_7n_box_bug_changes_the_answer(tmp_path):
    """Why §7N is not reproduced: BOX x 1000 'kpc/h' vs h-less positions folds galaxies and scales the mean."""
    p = _catalogue(tmp_path / "c.hdf5", 2)
    E = EN.snapshot_environment(p)
    with h5py.File(p, "r") as f:
        gpos = np.asarray(f["galaxy_data/pos"][:], float); gms = f["galaxy_data/dicts/masses.stellar"][:]
    L = 25.0 * 1000.0                                       # the notebook's _L for m25 (BOX = 25)
    gp = np.clip(np.mod(gpos, L), 0, L * (1 - 1e-12)); tr = gms >= 1e9
    tree = cKDTree(gp[tr], boxsize=L)
    old = np.array([len(tree.query_ball_point(gp[i], 2000.0)) - tr[i] for i in range(len(gp))]) / (
        tr.sum() / L ** 3 * 4 / 3 * np.pi * 2000.0 ** 3)
    folded = (gpos >= L).any(axis=1)                         # 1 - h^3 = 69 % of the volume
    assert 0.5 < folded.mean() < 0.85
    differ = ~np.isclose(old, E["overdens"])
    assert differ[folded].mean() > 0.2                       # the folded galaxies get wrong neighbours (toy: sparse)


def test_infall_shmr_twins_match_part8_v9():
    rng = np.random.default_rng(4)
    ns, nb = 30, 50
    t = np.sort(rng.uniform(1, 13, ns))[::-1] * 1e9               # newest first, like the histories
    cen = (rng.random((ns, nb)) < 0.5).astype(float)
    cen[rng.random((ns, nb)) < 0.1] = np.nan
    lmh = rng.uniform(12, 14.5, (ns, nb)); lmh[rng.random((ns, nb)) < 0.05] = np.nan
    np.testing.assert_array_equal(EN.infall_time(t, cen, lmh), _old_infall(cen.T, lmh.T, t))
    assert EN.infall_time(t, cen[:, 0], lmh[:, 0]) == _old_infall(cen[:, :1].T, lmh[:, :1].T, t)[0] or \
        np.isnan(EN.infall_time(t, cen[:, 0], lmh[:, 0]))
    lms = rng.uniform(10, 11.8, 300); lmhh = 12 + 1.5 * (lms - 10) + rng.normal(0, 0.3, 300); z = rng.uniform(0, 2, 300)
    np.testing.assert_array_equal(EN.shmr_residual(lms, lmhh, z)[0], _old_shmr(lms, lmhh, z))
    # §8b twins, verbatim
    is_fast = rng.random(300) < 0.3; is_slow = ~is_fast
    xb, yb = lms, lmhh
    mg = np.isfinite(xb) & np.isfinite(yb)
    mu = np.array([np.nanmean(xb[mg]), np.nanmean(yb[mg])]); sd = np.array([np.nanstd(xb[mg]), np.nanstd(yb[mg])])
    Z = np.column_stack(((xb - mu[0]) / sd[0], (yb - mu[1]) / sd[1]))
    fast_idx = np.where(is_fast & mg)[0]; slow_idx = np.where(is_slow & mg)[0]
    dist, j = cKDTree(Z[slow_idx]).query(Z[fast_idx], k=1)
    keep = np.isfinite(dist) & (dist <= 0.6)
    ia, ib, d = EN.matched_twins(xb, yb, is_fast, is_slow, 0.6)
    np.testing.assert_array_equal(ia, fast_idx[keep]); np.testing.assert_array_equal(ib, slow_idx[j[keep]])


def test_cgm_masses_match_7b():
    hg, mg, mh, mgh = np.array([1e11, 5e10, 2e10]), np.array([1e10, 6e10, 1e9]), np.array([1e13, 1e12, 0]), \
        np.array([2e10, 7e10, 3e9])
    C = EN.cgm_masses(hg, mgh, mh, mgas_central=mg)
    np.testing.assert_array_equal(C["M_CGM"], np.clip(hg - mg, 0, None))
    np.testing.assert_array_equal(C["M_CGM_sub"], np.clip(hg - mgh, 0, None))
    assert np.isnan(C["fCGM_halo"][2]) and C["fsat_ISM"][0] == pytest.approx((9e10 - 8e10) / 9e10)


class _Sim:
    def __init__(self, files):
        self.files = files

    def get_caesar_file(self, snap):
        return str(self.files.get(snap, "/nonexistent"))


def test_environment_histories_and_attach(tmp_path):
    snaps = np.arange(134, 124, -1)                              # anchor first, like the job
    files = {int(s): _catalogue(tmp_path / f"c{s}.hdf5", int(s), z=0.1 * (134 - s)) for s in snaps if s != 130}
    ng = 3
    cat_idx = np.array([[i, 10 + i, 20 + i] for i in range(len(snaps))], float)
    cat_idx[5, 1] = np.nan                                       # a skipped snapshot on the chain
    t = np.linspace(13.0, 9.0, len(snaps))
    hp = tmp_path / "hist.hdf5"
    with h5py.File(hp, "w") as f:
        g = f.create_group("snap134")
        g["snaps"], g["z"], g["t_yr"], g["gal_ids"] = snaps, 0.1 * (134 - snaps), t * 1e9, np.array([4, 5, 6])
        g["cat_idx"] = cat_idx
        sfr = np.vstack([np.where(t < 11, 5.0, 1e-4)] * ng).T
        for k, v in dict(mstar=np.full((len(snaps), ng), 3e10), sfr=sfr, mgas=np.full((len(snaps), ng), 3e9),
                         mbh=np.full((len(snaps), ng), 1e8), fedd=np.full((len(snaps), ng), 0.01),
                         mdust=np.full((len(snaps), ng), 3e6), mh2=np.full((len(snaps), ng), 3e8),
                         zgas=np.full((len(snaps), ng), 0.02), age=np.vstack([t] * ng).T).items():
            g[k] = v
        g.attrs["tree_links"] = "starid_skip"
    st = EN.environment_histories(_Sim(files), hp, verbose=False)
    D = st[134]["data"]
    for r, s in enumerate(snaps):
        if s == 130:
            assert np.isnan(D["n_memb"][r]).all()
            continue
        E = EN.snapshot_environment(files[int(s)], index=cat_idx[r])
        for c in EN.ENVIRONMENT_COLUMNS:
            np.testing.assert_array_equal(D[c][r], E[c], err_msg=f"{c} snap {s}")
    assert np.isnan(D["overdens"][5, 1])
    ep = tmp_path / "env.hdf5"
    EN.write_environment_histories(ep, st)
    with h5py.File(ep, "r") as f:
        assert f["snap134"].attrs["tree_links"] == "starid_skip" and f["snap134/overdens"].shape == (len(snaps), ng)
    # onto the branch pass
    ev = events_table(hp, box="toy")
    F, R = BR.branch_pass("toy", hist_file=hp, events=ev, verbose=False)
    F, R = EN.attach_environment(F, R, "toy", env_file=ep)
    for i, r in F.iterrows():
        j = [4, 5, 6].index(int(r["gal_id"]))
        ser = R[int(r["ridx"])]
        k = np.flatnonzero(snaps == int(ser["snap"][-1]))[0]
        assert ser["lmhalo"][-1] == pytest.approx(np.log10(D["mhalo"][k, j]))
        assert r["lod_anc"] == pytest.approx(np.log10(D["overdens"][k, j]))
        assert r["cen_anc"] == D["is_central"][k, j]
    assert {"t_infall", "dt_sft_infall"} <= set(F.columns)
