"""View V8: the quenched K-S tracks per column, binned into lines (particles.resolved V8 + plotting.ks_plane)."""
import numpy as np
import pandas as pd

from simbanator.particles import resolved as RV


def _K(n=12, seed=1):
    """A synthetic ks_table: n quenched galaxies (sft / qt / end, the last 2 without a clock) + 4 SF controls."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        stages = ("sf_peak", "end") if i >= n - 2 else ("sft", "qt", "end")
        for j, st in enumerate(stages):
            rows.append(dict(anchor_snap=100, gal_id=i, gkey=f"100_{i}", pop="Q", stage=st, anchor_z=0.5 + 0.1 * (i % 3),
                             log_mstar_anchor=10.4 + 0.05 * i, agn_class="weak", x=2.0 - 0.5 * j + rng.normal(0, 0.1),
                             y=0.5 - 1.0 * j + rng.normal(0, 0.1), ul=(st == "end" and i % 4 == 0)))
    for i in range(4):
        rows.append(dict(anchor_snap=100, gal_id=100 + i, gkey=f"100_{100 + i}", pop="SF", stage="anchor", anchor_z=0.5,
                         log_mstar_anchor=10.6, agn_class="no_event", x=2.5, y=0.0, ul=False))
    K = pd.DataFrame(rows)
    K["key"] = list(zip(K["anchor_snap"], K["gal_id"]))
    return K


def test_ks_sample_clock_and_mass():
    K = _K()
    S = RV.ks_sample(K)
    assert len(S) == 10 and S["has_clock"].all()
    assert len(RV.ks_sample(K, need_clock=False)) == 12
    S2 = RV.ks_sample(K, mass=(10.5, 11.0))
    assert (S2["log_mstar"] > 10.5).all() and (S2["log_mstar"] < 11.0).all()


def test_value_bins_edges_side_right_and_missing():
    vals = {(1, i): float(i) for i in range(9)}
    vals[(1, 9)] = np.nan
    b, e = RV.value_bins(vals, list(vals), nbins=3)
    assert (1, 9) not in b
    assert np.allclose(e, np.quantile(np.arange(9.0), [1 / 3, 2 / 3]))
    b2, _ = RV.value_bins(vals, list(vals), edges=(2.0, 5.0))
    assert b2[(1, 2)] == 1 and b2[(1, 5)] == 2 and b2[(1, 1)] == 0      # an edge value goes up


def test_stage_medians_columns_lines_split_min():
    K = _K()
    S = RV.ks_sample(K)
    cols = {k: ("a" if k[1] < 7 else "b") for k in zip(S["snap"], S["gal_id"])}
    lines = {k: k[1] % 2 for k in cols}
    M = RV.ks_stage_medians(K, cols, lines, split_min=4, nmin=2)
    assert set(M["column"].dropna()) == {"a", "b"} and M["column"].isna().any()      # the pooled column first
    assert set(M.loc[M["column"] == "b", "line"].map(str)) == {"None"}               # 3 galaxies < split_min: unsplit
    assert set(M.loc[M["column"] == "a", "line"]) == {0, 1}
    pooled = M[M["column"].isna() & (M["line"] == 0) & (M["stage"] == "sft")].iloc[0]
    ks = [k for k in cols if lines[k] == 0]
    q = K[(K["stage"] == "sft") & K["key"].isin(ks)]
    assert pooled["n_gal"] == len(ks) and np.isclose(pooled["y"], np.median(q["y"]))


def test_ks_regions_floor_rule():
    K = _K()
    keys = {k: "g" for k in set(K.loc[K["pop"] == "Q", "key"])}
    K.loc[(K["stage"] == "end") & K["ul"], "y"] = -9.0                  # censored, floor far below the band
    apart = RV.ks_regions(K, keys).iloc[0]
    floor = RV.ks_regions(K, keys, censored="floor").iloc[0]
    n_ul = int((K["stage"].eq("end") & K["ul"]).sum())
    assert floor["below"] == apart["below"] + n_ul and floor["censored"] == apart["censored"] - n_ul


def test_view_runs_headless():
    import matplotlib
    matplotlib.use("Agg")
    from simbanator.plotting import view_ks_plane
    K = _K()
    S = RV.ks_sample(K)
    cols = {k: ("a" if k[1] < 6 else "b") for k in zip(S["snap"], S["gal_id"])}
    vals = {k: 0.01 * (k[1] + 1) for k in K["key"]}
    out = view_ks_plane(K, cols, values=vals, obs=None, regions=True, show=False, verbose=True, nmin=2)
    T = out["tables"]
    assert len(T["edges"]) == 2 and len(T["sample"]) == 10 and len(T["regions"]) == 3
    assert {"a", "b"} <= set(T["tests"]["a"]) | set(T["tests"]["b"]) or T["tests"].empty
