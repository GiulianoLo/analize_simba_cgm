"""selection.analogues: the RT campaigns' analogue selection (almac11_rt / cis100_rt_agn Part 2)."""
import numpy as np

from simbanator.selection.analogues import select_analogues, analogue_union


def _cat(n=200, seed=1):
    rng = np.random.default_rng(seed)
    lm = rng.uniform(10.0, 11.0, n)
    c = dict(gid=np.arange(n), ms=10 ** lm, lm=lm, age=rng.uniform(1.0, 5.0, n), md=rng.uniform(0, 1e7, n),
             mgas=rng.uniform(1e8, 1e9, n), ngas=rng.integers(0, 100, n), nstar=rng.integers(10, 100, n),
             cen=rng.integers(0, 2, n), fedd=rng.uniform(0, 0.05, n), r50s=np.ones(n))
    c["sfr"] = np.where(rng.random(n) < 0.7, 0.0, 10.0)
    c["ssfr"] = c["sfr"] / c["ms"]
    c["lbol"] = rng.uniform(1e42, 1e44, n)
    c["mdot"] = np.zeros(n)
    c["agn"] = (c["fedd"] >= 0.02) & (c["lbol"] >= 1e43)
    c["agn_lbol"] = c["lbol"] >= 1e43
    return c


T = dict(snap=91, z_snap=1.4584, logm=10.5, age_gyr=2.5, dlogm=0.3, dage_gyr=0.5)


def test_cuts_cap_and_class():
    c = _cat()
    A, info = select_analogues(c, T, t_hubble_yr=4e9, max_per_group=3, verbose=False)
    sel = ((np.abs(c["lm"] - 10.5) <= 0.3) & (np.abs(c["age"] - 2.5) <= 0.5) & (c["ssfr"] < 0.2 / 4e9)
           & (c["ngas"] >= 21) & (c["nstar"] >= 20))
    assert info["n_resolved"] == sel.sum() and info["gate"] == "fedd+lbol" and info["dage_used"] == 0.5
    assert set(A["GROUPID_SNAPSHOT"]) <= set(c["gid"][sel])
    for cls in ("AGN", "no_AGN"):
        assert (A["AGN_CLASS"] == cls).sum() <= 3
    assert list(A["GROUPID_SNAPSHOT"]) == sorted(A["GROUPID_SNAPSHOT"])


def test_widening_and_fallback():
    c = _cat()
    narrow = dict(T, dage_gyr=0.01)
    A0, i0 = select_analogues(c, narrow, t_hubble_yr=4e9, verbose=False)          # no widening by default
    A1, i1 = select_analogues(c, narrow, t_hubble_yr=4e9, min_analogues=5, dage_max=3.5, verbose=False)
    assert i0["dage_used"] == 0.01 and i1["dage_used"] > 0.01 and i1["n_resolved"] >= 5
    _, i2 = select_analogues(c, T, t_hubble_yr=4e9, agn_min=10 ** 6, verbose=False)
    assert i2["gate"] == "lbol-only"


def test_union_dedups_and_flags_agn_any():
    c = _cat()
    A, _ = select_analogues(c, T, t_hubble_yr=4e9, tid="a", verbose=False)
    B = A.copy()
    B["TARGET_ID"] = "b"
    B["AGN_CLASS"] = "AGN"
    U, M = analogue_union({"a": A, "b": B})
    assert len(U) == len(A) and len(M) == 2 * len(A) and U["AGN_ANY"].all()
