"""View V10 (histories.feedback) on synthetic branches with known event delays."""
import numpy as np
import pandas as pd

from simbanator.histories import feedback as FB
from simbanator.histories.division import division_fan


def _toy(n=40):
    rng = np.random.default_rng(3)
    rows, R = [], []
    for i in range(n):
        side = "early" if i % 2 else "late"
        t_sft = 8.0 + rng.uniform(-0.2, 0.2)
        t_jet = t_sft - (1.0 if side == "early" else -0.2)
        t = np.arange(5.0, 11.0, 0.1)
        w = (t >= t_jet).astype(float)
        R.append(dict(t=t, wjet=w, lfgas=np.where(t < t_sft, 0.0, -1.0) + (0.3 if side == "late" else 0.0)))
        rows.append(dict(t_sft=t_sft, t_jet=t_jet, t_qt=t_sft + 0.3, t_anchor=10.9, t_ign=np.nan if i < 4 else t_jet - 0.5,
                         side=side, uniq=True, ridx=i, tau_q=0.3 + (0.2 if side == "early" else 0.0),
                         wjet_jet=1.0, wjet_sft=float(t_sft >= t_jet)))
    return pd.DataFrame(rows), R


def test_ladder_delays_and_fractions():
    F, R = _toy()
    L = FB.event_ladder(F, "side", events=("ign", "jet", "sft"), order=["early", "late"])
    e = L[(L.group == "early") & (L.event == "jet")].iloc[0]
    l = L[(L.group == "late") & (L.event == "jet")].iloc[0]
    assert np.isclose(e.p50, -1.0) and np.isclose(l.p50, 0.2) and e.before == 1.0 and l.before == 0.0
    assert L[(L.group == "late") & (L.event == "ign")].iloc[0].defined == 18 / 20


def test_event_track_and_contrasts():
    F, R = _toy()
    P = FB.event_track(F, "side", "wjet", events=("jet", "sft"), order=["early", "late"])
    assert P[(P.group == "early") & (P.event == "sft")].y.iloc[0] == 1.0
    assert P[(P.group == "late") & (P.event == "sft")].y.iloc[0] == 0.0
    S = FB.side_contrasts(F, R, "side", "early", "late", windows=(("wjet", (-0.5, 0.0)), ("lfgas", (-1.0, 0.0))),
                          columns=("tau_q",), nboot=50)
    d = dict(zip(S.metric, S["diff"]))
    assert np.isclose(d["wjet[-0.5,+0)"], 1.0) and np.isclose(d["lfgas[-1,+0)"], -0.3) and np.isclose(d["tau_q"], 0.2)
    C = FB.clock_contrast(F, R, "side", "early", "late", "wjet", edges=np.array([-1.0, -0.5, 0.0, 0.5]))
    assert C.p.iloc[1] < 1e-3 and C.n_a.iloc[1] == 20


def test_fan_mean_stat():
    F, R = _toy()
    fm = division_fan(F, R, "side", q="wjet", clock="sft", grid=np.array([-0.5, 0.5]), stat="mean", nmin=5, nboot=20)
    assert fm[fm.group == "early"].y.tolist() == [1.0, 1.0]
