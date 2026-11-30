"""A1: the analogue view against the notebooks' own code, on synthetic SEDs (no hyperion)."""
import os

import h5py
import matplotlib
import numpy as np
import pytest
from astropy.table import Table

matplotlib.use("Agg")

from simbanator.obs import analogues as oa
from simbanator.rt.outputs import on_log_grid, stack_seds, tree_rtout_path


def _sed(snap, gid, nlos=4):
    wl = np.geomspace(0.05, 3000, 500)
    base = (1 + 0.1 * gid) * 1e43 * (wl / 1.0) ** 0.5 * np.exp(-wl / 200)
    return wl, np.array([base * (1 + 0.01 * k) for k in range(nlos)])


def _table(n=8):
    rng = np.random.default_rng(1)
    return Table(dict(SNAPSHOT=np.full(n, 91), GROUPID_SNAPSHOT=np.arange(n),
                      LOG_MSTAR=10 + rng.normal(0, 0.2, n), LOG_MDUST=rng.normal(7, 0.3, n),
                      AGN_CLASS=np.where(np.arange(n) % 3 == 0, "AGN", "no_AGN")))


def test_stack_matches_cis100_part5():
    GRID = np.geomspace(0.1, 500.0, 300)
    A = _table()
    mean_read = lambda s, g: (lambda w, v: (w, v.mean(axis=0)))(*_sed(s, g))
    # cis100 Part 5 `stack` (verbatim but for the reader)
    def stack_old(A_group, logm_target=None):
        curves = []
        for r in A_group:
            wl, nuLnu = mean_read(r["SNAPSHOT"], r["GROUPID_SNAPSHOT"])
            if logm_target is not None:
                nuLnu = nuLnu * 10.0 ** (logm_target - float(r["LOG_MSTAR"]))
            with np.errstate(invalid="ignore", divide="ignore"):
                lg = np.interp(np.log10(GRID), np.log10(wl), np.log10(nuLnu), left=np.nan, right=np.nan)
            curves.append(10 ** lg)
        C = np.asarray(curves)
        return dict(med=np.nanmedian(C, axis=0), lo=np.nanpercentile(C, 16, axis=0), hi=np.nanpercentile(C, 84, axis=0))
    for lt in (None, 10.3):
        old, new = stack_old(A, lt), oa.stack_group(A, mean_read, GRID, logm_target=lt)
        for k in ("med", "lo", "hi"):
            np.testing.assert_allclose(new[k], old[k], rtol=1e-12)
        assert new["n_gal"] == len(A) and new["n"] == len(A)


def test_stack_matches_cis25_part4_per_sightline():
    from astropy.cosmology import Planck13
    import astropy.units as u
    from astropy import constants as const
    from simbanator.photometry.attenuation import nulnu_to_fnu_factor
    z, GRID_OBS = 1.266, np.geomspace(0.3, 1000.0, 300)
    A = _table()
    A.rename_column("GROUPID_SNAPSHOT", "gal_id")
    def stack_old(A_group, logm_target):   # cis25 Part 4 `stack`
        dl = Planck13.luminosity_distance(z).to(u.cm)
        curves = []
        for r in A_group:
            wav_rest, nuLnu = _sed(105, r["gal_id"])
            wl_obs = wav_rest * (1.0 + z)
            nu = (const.c / (wl_obs * u.micron)).to(u.Hz).value
            scale = 10.0 ** (logm_target - float(r["LOG_MSTAR"]))
            for v in nuLnu:
                fnu = (v * u.erg / u.s / (4 * np.pi * dl ** 2)).to(u.mJy * u.Hz).value / nu * scale
                lg = np.interp(np.log10(GRID_OBS), np.log10(wl_obs), np.log10(fnu), left=np.nan, right=np.nan)
                curves.append(10 ** lg)
        return np.nanmedian(np.asarray(curves), axis=0)
    grid_rest = GRID_OBS / (1 + z)
    new = oa.stack_group(A, lambda s, g: _sed(s, g), grid_rest, logm_target=10.92, snap=105, gid_col="gal_id")
    _, fac = nulnu_to_fnu_factor(grid_rest, z)
    np.testing.assert_allclose(new["med"] * fac, stack_old(A, 10.92), rtol=1e-6)
    assert new["n"] == 4 * len(A) and new["n_gal"] == len(A)


def test_stack_matches_almac11_part2_and_missing():
    GRID = np.geomspace(0.08, 1500.0, 400)
    A = _table()
    read = lambda s, g: None if g == 5 else (lambda w, v: (w, v.mean(axis=0)))(*_sed(s, g))
    old = stack_seds([read(r["SNAPSHOT"], r["GROUPID_SNAPSHOT"]) for r in A if read(91, r["GROUPID_SNAPSHOT"])], GRID)
    new = oa.stack_group(A, read, GRID)
    np.testing.assert_allclose(new["med"], old["med"])
    assert new["n_missing"] == 1 and new["n_gal"] == len(A) - 1


def test_group_summary_matches_part6_and_almac11_dust():
    A = _table()
    S = oa.group_summary(A, "LOG_MDUST", groups=("no_AGN", "AGN"), target="719", ndigits=2)
    y = np.asarray(A["LOG_MDUST"])[np.asarray(A["AGN_CLASS"]) == "AGN"]
    assert S[1]["N"] == y.size and S[1]["med"] == round(float(np.median(y)), 2)
    assert S[1]["p16"] == round(float(np.percentile(y, 16)), 2)
    assert oa.almac11_logmdust({"M_dust [Msun]": 1e8, "Mdust_sc": 2e8}) == (8.0, "raw")
    assert oa.almac11_logmdust({"M_dust [Msun]": 1e9, "Mdust_sc": 1e8}) == (8.0, "sc")


def _write_sed(path, complete=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        if complete:
            f.create_group("Peeled/g/seds")


def test_resolvers(tmp_path):
    sed = str(tmp_path)
    _write_sed(tree_rtout_path(sed, "on", 91, 1))
    _write_sed(tree_rtout_path(sed, "on", 91, 2), complete=False)
    r = oa.tree_resolver(sed, "on")
    assert r(91, 1) and r(91, 2) is None and oa.tree_resolver(sed, "on", complete_only=False)(91, 2)
    d = oa.dict_resolver({(91, 1): os.path.join(sed, "on")})
    assert d(91, 1) == r(91, 1) and d(91, 3) is None
    smap = Table(dict(ARM=["dust_on", "dust_on", "dust_off"], SNAPSHOT=[91, 91, 91], GROUPID_SNAPSHOT=[1, 2, 1],
                      RTOUT_PATH=["/a", "/b", "/c"], COMPLETE=[True, False, True]))
    m = oa.map_resolver(smap, "dust_on", path_map=lambda p: "/mnt" + p)
    assert m(91, 1) == "/mnt/a" and m(91, 2) is None
    calls = []
    reader = oa.sed_reader(m, read=lambda p, aperture, sightline: calls.append(p) or ("w", "v"))
    reader(91, 1); reader(91, 1)
    assert calls == ["/mnt/a"] and reader(91, 2) is None


def test_av_of_pair():
    wl = np.geomspace(0.1, 10, 200)
    free = (wl, np.ones_like(wl))
    dusty = (wl, np.full_like(wl, 10 ** (-0.4 * 0.3)))
    assert oa.av_of_pair(lambda s, g: dusty, lambda s, g: free, 1, 1) == pytest.approx(0.3)
    assert oa.av_of_pair(lambda s, g: None, lambda s, g: free, 1, 1) is None


def test_view_analogues_runs(tmp_path):
    A = _table()
    targets = {"719": dict(z=1.463, logm=10.29, age_gyr=2.65, agn=False), "2962": dict(z=1.266, logm=10.68, age_gyr=3.3, agn=True)}
    for t in (A,):
        t["AGE_STAR"] = np.linspace(2, 3.5, len(t))
    wl = np.array([0.5, 1.0, 3.6]); obs = dict(model_wl=wl, model_tot=wl, model_gal=wl * 0.5, phot_wl=wl,
                                               phot_f=np.array([1e-3, 2e-3, 3e-3]), phot_e=np.full(3, 1e-4))
    read = lambda s, g: (lambda w, v: (w, v.mean(axis=0)))(*_sed(s, g))
    free = lambda s, g: (lambda w, v: (w, 1.3 * v.mean(axis=0)))(*_sed(s, g))
    from simbanator.plotting.analogues import view_analogues
    out = view_analogues(targets, {"719": A.copy(), "2962": A.copy()}, {"719": obs, "2962": obs}, read,
                         grid=np.geomspace(0.1, 500, 300), twins={"Hopkins": (free, ":")}, av_pair=(read, free),
                         obs_dust={"719": dict(value=6.74, upper=True)}, rescale=(False, True),
                         outdir=str(tmp_path), show=False, verbose=False)
    assert len(out["dust"]) == 4 and np.allclose(out["av"]["med"], -2.5 * np.log10(1 / 1.3))
    assert out["ratios"][("2962", "Hopkins", False)][10.0] == pytest.approx(1.3)
    assert os.path.exists(tmp_path / "sed_analogues_2962_massrescaled.png")
    # many targets -> the target strip
    many = {f"hc{i}": dict(z=0.4, logm=10.5, age_gyr=3) for i in range(6)}
    out = view_analogues(many, {t: A.copy() for t in many}, {}, read, grid=np.geomspace(0.1, 500, 50),
                         figures=("dust",), hollow=("hc5",), obs_dust={"hc1": dict(value=7.0)}, show=False, verbose=False)
    assert len(out["dust"]) == 6
