"""View V2: the division picture (histories.division + plotting.division) on synthetic branch-pass output."""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from simbanator.histories import division as DV
from simbanator.histories import branches as BR

EPS = ("ign", "jet", "sft", "qt", "anc")


@pytest.fixture
def fr():
    """60 galaxies (+ 1 duplicate chain): 20 selected, 40 the rest, t_QT = 6 Gyr. After t_QT the dust ratio of
    the selected stays at -2, the rest falls to -3; Sigma_H2 = 7 throughout; Sigma_dust = Sigma_H2 + ldh2."""
    rng = np.random.default_rng(0)
    n = 61
    t = np.linspace(1.0, 10.0, 46)
    sel = np.r_[np.ones(20, bool), np.zeros(41, bool)]
    rows, R = [], []
    for i in range(n):
        ld = np.where(t < 6.0, -1.5, -2.0 if sel[i] else -3.0) + 0.01 * rng.standard_normal(len(t))
        sh = np.full(len(t), 7.0) + 0.01 * rng.standard_normal(len(t))
        R.append(dict(t=t, ldh2=ld, lsig_h2=sh, lsig_dust=sh + ld))
        r = dict(box="toy", snap=134, gal_id=i, ridx=i, uniq=i < 60, t_qt=6.0, sel=bool(sel[i]),
                 kz_cat=(8.0 if sel[i] else 1.0) + rng.standard_normal(), lms_anc=10.0 + rng.random(),
                 lssfr_anc=-19.0 if i % 10 == 0 else -11.0 - rng.random())
        for ep, te in zip(EPS, (3.0, 4.0, 5.0, 6.0, 10.0)):
            k = int(np.argmin(abs(t - te)))
            r[f"ldh2_{ep}"], r[f"lsig_h2_{ep}"], r[f"lsig_dust_{ep}"] = ld[k], sh[k], sh[k] + ld[k]
            r[f"kz_{ep}"] = r["kz_cat"]
        rows.append(r)
    return pd.DataFrame(rows), R


def _pt6(v, nmin=8, nboot=300):
    """dusty_qgs_kappa_selection Part 6, verbatim."""
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < nmin:
        return np.nan, np.nan, len(v)
    rng = np.random.default_rng(22)
    bs = np.array([np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(nboot)])
    return float(np.median(v)), float(0.5 * (np.percentile(bs, 84) - np.percentile(bs, 16))), len(v)


def test_split_groups_order_and_missing():
    F = pd.DataFrame(dict(lab=[True, False, None, True]))
    g = DV.split_groups(F, "lab")
    assert [v for v, _, _ in g] == [True, False] and [nm for _, _, nm in g] == ["selected", "the rest"]
    assert g[0][1].tolist() == [True, False, False, True] and g[1][1].tolist() == [False, True, False, False]
    g = DV.split_groups(pd.DataFrame(dict(m=["fast", "slow", "fast"])), "m", names={"fast": "fast quenchers"})
    assert [nm for _, _, nm in g] == ["fast quenchers", "slow"]


def test_boot_point_is_part6():
    v = np.random.default_rng(3).normal(size=37)
    assert DV.boot_point(v) == _pt6(v)
    assert np.isnan(DV.boot_point(v[:5])[0])


def test_axis_profile_is_part6():
    """Fig 1 (b) binning against Part 6's inline loop (ROT_MASS on, P6_ZLIM clip)."""
    rng = np.random.default_rng(5)
    F = pd.DataFrame(dict(kz=rng.normal(3, 20, 300), d=rng.normal(-2.5, 0.6, 300), lm=rng.uniform(10, 11.5, 300),
                          uniq=True))
    F.loc[::17, "d"] = np.nan
    prof = DV.axis_profile(F, "kz", q="d", by=("lm", 10.5), clip=(-25, 25))
    g, u, l = F["kz"].to_numpy(), F["d"].to_numpy(), F["lm"].to_numpy()
    gx = np.clip(g, -25, 25)
    for side, sel in ((f"lm > 10.5", l > 10.5), (f"lm <= 10.5", l <= 10.5)):
        gm = sel & np.isfinite(g) & np.isfinite(u)
        nb = int(np.clip(int(gm.sum()) // 8, 2, 6))
        q = np.nanquantile(gx[gm], np.linspace(0, 1, nb + 1)); q[0] -= 1e-9
        ref = []
        for i in range(nb):
            m = gm & (gx > q[i]) & (gx <= q[i + 1])
            c, s, n = _pt6(u[m])
            ref.append((float(np.nanmedian(gx[m])), c, s))
        got = prof[prof["side"] == side][["x", "y", "err"]].to_numpy()
        np.testing.assert_array_equal(got, np.array(ref))


def test_fan_separates_after_qt(fr):
    F, R = fr
    fan = DV.division_fan(F, R, "sel", q="ldh2")
    a, b = fan[fan["group"] == True], fan[fan["group"] == False]
    assert a["n_gal"].iloc[0] == 20 and b["n_gal"].iloc[0] == 40           # the duplicate chain is dropped
    before, after = a["x"] < -0.3, a["x"] > 0.3
    np.testing.assert_allclose(a.loc[before, "y"], -1.5, atol=0.02)
    np.testing.assert_allclose(b.loc[before.to_numpy(), "y"].to_numpy(), -1.5, atol=0.02)
    np.testing.assert_allclose(a.loc[after, "y"], -2.0, atol=0.02)
    np.testing.assert_allclose(b.loc[after.to_numpy(), "y"].to_numpy(), -3.0, atol=0.02)


def test_event_points_and_summary(fr):
    F, _ = fr
    P = DV.event_points(F, "sel", quantities=("lsig_h2", "ldh2"))
    assert set(P["epoch"]) == set(EPS) and (P.loc[P["group"] == True, "n"] == 20).all()
    y = P[(P["q"] == "ldh2") & (P["epoch"] == "anc")].set_index("group")["y"]
    assert y[True] == pytest.approx(-2.0, abs=0.02) and y[False] == pytest.approx(-3.0, abs=0.02)
    S = DV.division_summary(F, "sel", q="ldh2_anc", axis="kz_cat", by="lms_anc")
    assert S["gap"] == pytest.approx(1.0, abs=0.03) and S["rho_axis"] > 0.5 and [s["n"] for s in S["sides"]] == [20, 40]


def test_plane_walk_per_galaxy_then_median(fr):
    F, R = fr
    W = DV.plane_walk(F, R, "sel")
    assert W["common"].all() and len(W) == 2 * (len(DV.TQT_EDGES) - 1)
    last = W[W["bin"] == len(DV.TQT_EDGES) - 2].set_index("group")
    assert last.loc[True, "n"] == 20
    assert last.loc[True, "y"] - last.loc[True, "x"] == pytest.approx(-2.0, abs=0.02)
    assert last.loc[False, "y"] - last.loc[False, "x"] == pytest.approx(-3.0, abs=0.02)
    with pytest.raises(KeyError, match="V2_QUANTITIES"):
        DV.plane_walk(F, [{k: v for k, v in r.items() if k != "lsig_dust"} for r in R], "sel")


def test_rejuvenation_panels(fr):
    F, _ = fr
    W, ed, pan = DV.rejuvenation_walk(F, "sel")
    Fu = F[F["uniq"]]
    det = Fu["lssfr_anc"].to_numpy() > -18.9
    np.testing.assert_allclose(ed, np.quantile(Fu["lssfr_anc"].to_numpy()[det], [1 / 3, 2 / 3]))
    assert (pan[~det] == 0).all() and set(pan) == {0, 1, 2}
    assert set(W["epoch"]) == set(DV.PLANE_EPOCHS)


def test_lsig_dust_definition():
    t = np.linspace(1, 10, 5)
    H = dict(mstar=np.full((5, 1), 1e10), sfr=np.full((5, 1), 1.0), mgas=np.full((5, 1), 1e9),
             mbh=np.full((5, 1), 1e7), fedd=np.full((5, 1), 0.1), mdust=np.full((5, 1), 1e6),
             mh2=np.full((5, 1), 1e8), r_gas=np.full((5, 1), 3.0))
    V, *_ = BR.derived_quantities(t, H)
    np.testing.assert_allclose(V["lsig_dust"], V["lsig_h2"] + V["ldh2"])
    np.testing.assert_allclose(V["lsig_sfr"], np.log10(0.5 * 1.0 / (np.pi * 9.0)))


def test_view_division_smoke(fr, tmp_path):
    from simbanator.plotting import view_division
    F, R = fr
    out = view_division({"toy": (F, R), "toy2": (F, R)}, "sel", axis="kz_cat", cut=5.0, by=("lms_anc", 10.5),
                        stage_quantities=("lsig_h2", "kz"), detail=["toy"], outdir=str(tmp_path), show=False,
                        verbose=True)
    assert set(out["figs"]) == {"boxes", "split_toy", "ssfr_toy"}
    assert (tmp_path / "division_boxes.png").exists()
