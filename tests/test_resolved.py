"""View V3 (particles.resolved): the beam rule, the label join, the profiles and the K-S walk on toy tables."""
import numpy as np
import pandas as pd
import pytest

from simbanator.particles import resolved as RV


def test_beam_match_two_tier():
    m, sfr, r = np.array([1e9, 1e9, 1e9]), np.array([1.0, 1.0, 0.0]), np.array([1.0, 2.0, 5.0])
    x, y, un = RV.beam_match(m, sfr, r, beam_kpc=3.8, uv_min_kpc=1.6, he=1.36)
    R = np.array([3.8, 2.0, 5.0])                      # below the uv floor -> the beam limit
    assert np.allclose(x, np.log10(1.36 * 0.5 * 1e9 / (np.pi * R ** 2) / 1e6))
    assert np.allclose(y[:2], np.log10(0.5 / (np.pi * R[:2] ** 2))) and np.isnan(y[2])
    assert un.tolist() == [True, False, False]
    _, _, un1 = RV.beam_match(m, sfr, r, beam_kpc=3.8, uv_min_kpc=None)
    assert un1.tolist() == [True, True, False]


def test_label_map_conflict_and_missing():
    L = pd.DataFrame(dict(snap=[1, 1, 2], gal_id=[0, 1, 0], lab=[True, None, False]))
    assert RV.label_map(L, "lab") == {(1, 0): True, (2, 0): False}
    with pytest.raises(ValueError):
        RV.label_map(pd.DataFrame(dict(snap=[1, 1], gal_id=[0, 0], lab=[True, False])), "lab")


def test_radial_profiles_sightline_median_then_group():
    rows = []
    for g, base in ((0, 1.0), (1, 2.0), (2, 3.0)):
        for incl, v in (("a", base), ("b", base + 10)):          # galaxy value = median of its 2 sightlines
            rows.append(dict(snap=5, gal_id=g, incl=incl, aperture="ap1kpc", q=v))
    RF = pd.DataFrame(rows)
    P = RV.radial_profiles(RF, {(5, 0): True, (5, 1): True, (5, 2): False}, quantities=("q",),
                           annuli=(("ap1kpc", "0-1"),), nmin=2)
    t = P[P["group"] == True].iloc[0]
    assert t["n_gal"] == 2 and np.isclose(t["med"], np.median([6.0, 7.0]))
    assert np.isnan(P[P["group"] == False].iloc[0]["med"])      # one galaxy < nmin


def test_ks_walk_drops_censored_and_reads_both_representations():
    n = 6
    T = pd.DataFrame(dict(pop=["Q"] * n, stage=["end"] * n, key=[(1, i) for i in range(n)],
                          x=np.arange(n, dtype=float), y=np.zeros(n), x_obs=np.arange(n) - 1.0, y_obs=np.ones(n),
                          ul=[False] * 5 + [True], unres=[True, True, False, False, False, False], r50=np.ones(n),
                          r50_H2=np.ones(n)))
    T.attrs["beam_kpc"] = 3.8
    W = RV.ks_walk(T, {(1, i): True for i in range(n)}, stages=("end",), nmin=3)
    r = W.iloc[0]
    assert r["n_gal"] == 5 and r["x_int"] == 2.0 and r["x_obs"] == 1.0 and np.isclose(r["f_unres"], 0.4)
    Wo = RV.ks_walk(T, {(1, i): True for i in range(n)}, stages=("end",), main="observed", nmin=3)
    assert Wo.iloc[0]["x"] == 1.0 and Wo.iloc[0]["x_int"] == 2.0


def test_stage_sequences_and_ks_regions():
    K = pd.DataFrame(dict(key=[(1, i) for i in range(6)] * 2, zone=["ap3kpc"] * 12, stage=["sft"] * 6 + ["end"] * 6,
                          fdust=np.r_[np.arange(6.0), np.arange(6.0) / 10]))
    keys = {(1, i): (i < 3) for i in range(6)}
    S = RV.stage_sequences(K, keys, quantities=("fdust",), stages=("sft", "end"), zones=("ap3kpc",), nmin=3)
    r = S[(S["group"] == True) & (S["stage"] == "sft")].iloc[0]
    assert r["n_gal"] == 3 and r["med"] == 1.0
    from simbanator.obs import relation_y
    x = np.full(4, 2.0)
    y = relation_y("B08", x) + np.array([-1.0, 0.0, 1.0, 0.0])
    T = pd.DataFrame(dict(key=[(1, i) for i in range(4)], gkey=[f"1_{i}" for i in range(4)], pop="Q", stage="end", x=x, y=y,
                          ul=[False, False, False, True]))
    R = RV.ks_regions(T, {(1, i): True for i in range(4)})
    assert R.iloc[0][["n", "below", "within", "above", "censored"]].tolist() == [4, 1, 1, 1, 1]


def test_v6_grid_and_intervals():
    rows = []
    for i in range(8):
        for j, st in enumerate(("sft", "qt", "end")):
            rows.append(dict(key=(1, i), gkey=f"1_{i}", zone="ap3kpc", stage=st, t_gyr=1.0 + j + 0.1 * i,
                             kappa_H2=0.8 - 0.2 * j, age_mw_gyr=1.0 + j))
    K = pd.DataFrame(rows)
    K.attrs.update(stages=("sft", "qt", "end"), zones=(("ap3kpc", "core"),))
    lines = {(1, i): ("a" if i < 4 else "b") for i in range(8)}
    cols = {(1, i): i % 2 for i in range(8)}
    S = RV.sequence_grid(K, lines, cols, quantities=("kappa_H2",), nmin=2)
    r = S[(S.line == "a") & (S.column == 0) & (S.stage == "qt")].iloc[0]
    assert (r.n_line, r.n) == (2, 2) and np.isclose(r["median"], 0.6)
    I = RV.interval_changes(K, lines, None, quantities=("kappa_H2", "t_gyr"), nmin=2)
    d = I[(I.quantity == "kappa_H2") & (I.line == "a") & (I.interval == "sft->qt")].iloc[0]
    assert d.n_paired == 4 and np.isclose(d["median"], -0.2) and d.frac_negative == 1.0
    A = RV.kappa_age_tracks(K, cols, lines, nmin=2)
    assert np.isclose(A[(A.column == "a") & (A.line == 0) & (A.stage == "end")].iloc[0].age_gyr, 3.0)
