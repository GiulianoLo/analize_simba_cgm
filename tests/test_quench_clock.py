"""View V11 (histories.quench_clock + plotting.quench_clock) on synthetic branches with known group values."""
import numpy as np
import pandas as pd

from simbanator.histories import quench_clock as QC


def _toy(n=40):
    """Two groups on the QT clock: 'hi' has lfd = -3, 'lo' has lfd = -4 (plus a ramp in time); half of 'lo' loses its
    H2 1 Gyr before the anchor (track end before it); anchors at z = 0.3 and 1.5 alternate."""
    rows, R = [], []
    for i in range(n):
        g = "hi" if i % 2 else "lo"
        t_qt = 8.0 + 0.01 * i
        t = np.arange(5.0, 11.0, 0.1)
        z_anc = 0.3 if (i // 2) % 2 else 1.5
        z = np.linspace(4.0, z_anc, len(t))
        lfh2 = np.full(len(t), -2.0)
        if g == "lo" and i % 4 == 0:
            lfh2[t > 9.95] = np.nan                                         # no H2 at the anchor -> end earlier
        lfd = (-3.0 if g == "hi" else -4.0) + 0.1 * (t - t_qt)
        R.append(dict(t=t, z=z, snap=np.arange(len(t)), lfh2=lfh2, lfd=lfd, age=t - 4.0, ldg=lfd + 1.0))
        rows.append(dict(snap=100 + i % 3, gal_id=i, t_sft=t_qt - 0.5, t_qt=t_qt, t_anchor=t[-1], tau_q=0.5,
                         t_pk=t_qt - 2.0, uniq=True, ridx=i, grp=g, cls="a" if i < n // 2 else "b",
                         lfd_qt=(-3.0 if g == "hi" else -4.0), age_qt=t_qt - 4.0, lfd_sft=-3.5, age_sft=t_qt - 4.5))
    return pd.DataFrame(rows), R


def test_track_end_and_anchor_z():
    F, R = _toy()
    F = QC.track_end(QC.add_anchor_z(F, R), R)
    lost = (F["grp"] == "lo") & (F["gal_id"] % 4 == 0)
    assert (~F.loc[lost, "end_is_anchor"]).all() and F.loc[~lost, "end_is_anchor"].all()
    assert np.allclose(F.loc[lost, "t_end"], 9.9) and np.allclose(F.loc[~lost, "t_end"], R[0]["t"][-1])
    assert set(np.round(F["z_anc"], 2)) == {0.3, 1.5}
    assert [m.sum() for *_, m in QC.column_masks(F)] == [40, 20, 0, 20]


def test_clock_fan_spread_and_values():
    F, R = _toy()
    F = QC.track_end(QC.add_anchor_z(F, R), R)
    fan = QC.clock_fan(F, R, "grp", "lfd", grid=np.array([0.0, 1.0]), order=["hi", "lo"])
    hi = fan[fan.group == "hi"]
    assert np.allclose(hi.y, [-3.0, -2.9], atol=1e-6) and (hi.n == 20).all() and (hi.lo <= hi.y).all()
    v = QC.values_at(F, R, "lfd@end")
    assert np.isfinite(v).all()
    assert np.allclose(QC.values_at(F, R, "lfd@qt"), F["lfd_qt"]) and np.allclose(QC.values_at(F, R, "log:tau_q"),
                                                                                    np.log10(0.5))


def test_group_tests_composition_summary():
    F, R = _toy()
    F = QC.track_end(QC.add_anchor_z(F, R), R)
    G, T = QC.group_tests(F, "grp", F["lfd_qt"], order=["hi", "lo"])
    assert G.set_index("group").loc["hi", "median"] == -3.0 and T.p.iloc[0] < 1e-6
    C = QC.composition(F, "grp", "cls", order=["hi", "lo"])
    assert np.isclose(C.groupby("group")["fraction"].sum(), 1.0).all()
    S = QC.group_summary(F, R, "grp", ["lfd@qt", "lfd@end"], by="cls", order=["hi", "lo"])
    assert len(S) == 8 and "lfd@qt_p_hi_lo" in S and S["f_a"].dropna().between(0, 1).all() and S["f_a"].isna().sum() == 2
    assert S[(S.column == "all anchors") & (S.group == "hi")]["lfd@qt_med"].iloc[0] == -3.0


def test_plane_track_and_stages():
    F, R = _toy()
    F = QC.track_end(QC.add_anchor_z(F, R), R)
    T, S = QC.plane_track(F, R, "grp", "age", "lfd", grid=np.array([0.0]), order=["hi", "lo"])
    r = T[T.group == "hi"].iloc[0]
    assert np.isclose(r.y, -3.0) and np.isclose(r.x, np.median(F.loc[F.grp == "hi", "t_qt"] - 4.0), atol=0.06)
    assert set(S.epoch) == {"sft", "qt", "end"}


def test_control_values_match_branch_quantities():
    cat = pd.DataFrame(dict(box="cis25", snap=134, gal_id=[1, 2], z=0.3, mstar=[1e10, 2e10], sfr=[1.0, 0.0],
                            mgas=[1e9, 1e8], mdust=[1e7, 0.0], mh2=[1e8, 0.0], mbh=[1e7, 1e8], fedd=[0.01, 0.0],
                            age=[3.0, 6.0], kappa_gas=[0.5, 0.2], kappa_star=[0.4, 0.2], r_half_gas=[2.0, 1.0],
                            r_half_star=[1.5, 1.0], ngas=[100, 30], t_H_gyr=10.0))
    C = QC.control_values(cat, ("lfd", "ldg", "lfh2", "kappa_gas", "lbhs", "bt_star"))
    assert np.isclose(C.lfd.iloc[0], -3.0) and np.isclose(C.ldg.iloc[0], -2.0) and np.isclose(C.lbhs.iloc[1], np.log10(5e-3))
    assert np.isclose(C.lfd.iloc[1], -6.5) and np.isnan(C.lfh2.iloc[1]) and C.bt_star.isna().all()


def test_view_runs_headless(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from simbanator.plotting.quench_clock import view_quench_clock, prepare
    F, R = _toy()
    F = prepare(F, R)
    out = view_quench_clock({"cis25": (F, R)}, "grp", figures={"t": [("clock", "lfd"), ("ecdf", "lfd@end"),
                                                                     ("plane", "age", "lfd"), ("composition", "cls")]},
                            order=["hi", "lo"], show=False, verbose=False, outdir=str(tmp_path))
    assert "quench_clock_t_cis25" in out["figs"] and len(out["tables"]["summary"]["cis25"]) == 8
