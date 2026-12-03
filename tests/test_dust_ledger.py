import numpy as np
import pandas as pd

from simbanator.histories.dust_ledger import CHANNELS, budget, formed_mass, ledger_rows


def _branch(n=8, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(5.0, 8.5, n)
    md = 1e6 * np.exp(np.cumsum(rng.normal(0, 0.5, n)))
    mg = 1e9 * np.exp(np.cumsum(rng.normal(0, 0.3, n)))
    return t, md, mg


def test_budget_sums_to_dust():
    for seed in range(20):
        t, md, mg = _branch(seed=seed)
        n = len(t)
        L = budget(t, md, mg, np.full(n, 1e-3), np.full(n, 2e5), np.full(n, 1e7), np.full(n, 1e8), 0.0045,
                   trig=np.arange(n) % 2 == 0)
        tot = sum(L[c] for c in CHANNELS)
        assert np.allclose(tot, md, rtol=1e-10)
        assert np.all(np.diff(L["reservoir"]) <= 0)
        assert np.all(L["reservoir"] <= md + 1e-6)
        assert np.all(L["stars_mm"] <= L["stars"] + 1e-6)


def test_budget_channel_order():
    t = np.array([0.0, 1.0])
    md = np.array([1.0, 11.0])                    # +10 of new dust
    mg = np.array([100.0, 200.0])                 # +100 gas, 20 of it from the satellites -> 80 accreted
    L = budget(t, md, mg, np.array([0.01, 0.01]), np.array([0.0, 3.0]), np.array([0.0, 20.0]),
               np.array([0.0, 400.0]), 0.005)
    assert L["reservoir"][1] == 1.0
    assert np.isclose(L["merger"][1], 3.0)        # the satellites' dust first
    assert np.isclose(L["cgm"][1], 0.8)           # 80 x 0.01
    assert np.isclose(L["stars"][1], 2.0)         # 0.005 x 400
    assert np.isclose(L["growth"][1], 10 - 3 - 0.8 - 2.0)


def test_formed_mass_floor():
    t = np.array([0.0, 1.0, 2.0])
    out = formed_mass(t, np.zeros(3), np.array([1e10, 0.9e10, 1.2e10]), np.array([0.0, 0.0, 1e9]))
    assert out[0] == 0 and out[1] == 0 and np.isclose(out[2], 2e9)


def test_ledger_rows_groups_and_dt():
    t, md, mg = _branch(n=10, seed=3)
    lms = np.full(10, 10.5)
    R = [dict(t=t, snap=np.arange(100, 110), lfd=np.log10(md) - lms, lms=lms, lfgas=np.log10(mg) - lms,
              lssfr=np.full(10, -11.0))] * 2
    F = pd.DataFrame(dict(snap=[109, 109], gal_id=[1, 2], ridx=[0, 1], t_qt=[t[2], np.nan], t_sft=[t[0], np.nan]))
    G, T, C, sk = ledger_rows(F, R, labels=np.array(["dusty QGs", None], object), ER={}, MR=None, dts=[0.5, 1.0, 99.0],
                              tgrid=np.arange(0, 3, 0.5), dust_yield=0.0045, floor=-6.5, tol=0.4,
                              extra=dict(env=np.array(["field", "group"], object)))
    assert len(G) == 1 and G["group"].iloc[0] == "dusty QGs" and G["env"].iloc[0] == "field"
    assert sk["no_qt"] == 1
    assert sorted(T["dt"]) == [0.5, 1.0]
    assert np.allclose(T[[f"m_{c}" for c in CHANNELS]].sum(axis=1), T["md"], rtol=1e-10)
    assert np.isclose(G["f_merger"].iloc[0], 0.0) and np.isclose(G["f_cgm"].iloc[0], 0.0)
    assert list(C) == ["dusty QGs"]
