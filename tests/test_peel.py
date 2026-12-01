"""The peel (selection.peel, starburst_vs_aging Part 1b) on synthetic tracks.

The exact equivalence with the notebook cell was checked on the cluster products (docs/restructure_plan.md, Q4);
these tests pin the behaviour on a map whose answer is known."""
import numpy as np
import pandas as pd
import pytest

from simbanator.selection import peel as P

TG = np.arange(-3.0, 4.001, 0.25)


def _box(n_hi, n_lo, n_mid, seed=0):
    """Tracks of log M_dust/M* on the jet clock: an upper population that stays at -3, a lower one that falls
    to -5.5, and intermediates that cross from the upper to the lower level at +1.5 Gyr."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_hi):
        rows.append(-3.0 + 0.15 * rng.standard_normal(len(TG)))
    for _ in range(n_lo):
        rows.append(np.where(TG < 0, -3.0, -5.5) + 0.15 * rng.standard_normal(len(TG)))
    for _ in range(n_mid):
        rows.append(np.where(TG < 1.5, -3.0, -5.5) + 0.15 * rng.standard_normal(len(TG)))
    return np.asarray(rows)


def test_config():
    c = P.peel_config(bright=0.7)
    assert c["bright"] == 0.7 and c["nhit"] == P.PEEL_DEFAULTS["nhit"]
    assert c["floors"]["lfd"] == -6.5
    with pytest.raises(KeyError):
        P.peel_config(brightness=0.7)


def test_two_populations_found_and_calibrated():
    trk = {"big": _box(120, 120, 0, seed=1), "small": _box(15, 15, 0, seed=2)}
    res = P.peel(trk, TG, calibrate=("big",), nper=30)
    assert res["calibrated_on"] == ["big"]
    g = res["boxes"]["big"]["grp"]
    hi, lo, mid = res["config"]["names"]
    assert (g[:120] == hi).mean() > 0.9 and (g[120:] == lo).mean() > 0.9
    # the small box is peeled with the SAME cells
    assert all(np.array_equal(a, b) for a, b in zip(res["boxes"]["small"]["masks"], res["masks"]))
    gs = res["boxes"]["small"]["grp"]
    assert (gs[:15] == hi).mean() > 0.8 and (gs[15:] == lo).mean() > 0.8
    # three stages, the last one holds only what neither region took
    st = res["boxes"]["big"]["stages"]
    assert len(st) == 3 and st[2]["mask"] is None
    assert np.array_equal(st[2]["rows"], (g != hi) & (g != lo))


def test_crossers_go_to_the_intermediates_when_pure():
    trk = {"b": _box(100, 100, 60, seed=3)}
    pure = P.peel(trk, TG, calibrate=None, nper=30)["boxes"]["b"]
    mixed = P.peel(trk, TG, calibrate=None, nper=30, pure=False)["boxes"]["b"]
    hi, lo, mid = P.PEEL_DEFAULTS["names"]
    assert pure["crossers"] > 0
    assert (pure["grp"] == mid).sum() > (mixed["grp"] == mid).sum()


def test_labels_inherited_by_anchors():
    F = pd.DataFrame(dict(gid=["a", "b", "a", "c"], uniq=[True, True, False, True]))
    lab = P.peel_labels(F, np.array(["x", "y", "z"], dtype=object))
    assert list(lab) == ["x", "y", "x", "z"]


def test_rows_without_a_track_after_t0_are_unlabelled():
    A = _box(40, 40, 0, seed=4)
    A[0, TG >= 0] = np.nan
    res = P.peel({"b": A}, TG, calibrate=None, nper=30)
    assert res["boxes"]["b"]["grp"][0] == ""


def test_hand_regions_and_restrictiveness():
    A = _box(80, 80, 0, seed=5)
    res = P.peel({"b": A}, TG, calibrate=None, regions=[(0.0, 4.0, -3.5, -2.5), (0.0, 4.0, -6.0, -5.0)])
    hi, lo, _ = P.PEEL_DEFAULTS["names"]
    assert (res["boxes"]["b"]["grp"][:80] == hi).all() and (res["boxes"]["b"]["grp"][80:] == lo).all()
    rows = P.restrictiveness(A, TG, res["ye"], res["yc"], P.peel_config(nper=30))
    assert sum(r["current"] for r in rows) == 1 and len(rows) == 9
