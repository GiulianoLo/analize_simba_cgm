"""View V4 (histories.gallery): epochs on a branch's own chain, the collision rule, the pickers."""
import numpy as np
import pandas as pd

from simbanator.histories import gallery as G


def _toy(t_events, n=10):
    t = np.arange(n, dtype=float)
    R = [dict(t=t, z=10.0 - t, snap=np.arange(100, 100 + n), cat_idx=np.arange(n) + 0.0,
              lssfr=np.r_[np.full(n - 3, -10.0), -9.0, -11.0, -12.0], lms=np.full(n, 10.0))]
    F = pd.DataFrame([dict(snap=100 + n - 1, gal_id=7, ridx=0, **t_events)])
    return F, R


def test_epochs_nearest_snapshot_and_sfr_peak():
    F, R = _toy(dict(t_jet=2.2, t_sft=4.9, t_qt=6.1, t_anchor=9.0))
    E = G.gallery_epochs(F, R, stages=("sfr_peak", "jet_on", "sft", "qt", "anchor")).set_index("stage")
    assert E.loc["jet_on", "esnap"] == 102 and E.loc["sft", "esnap"] == 105 and E.loc["qt", "esnap"] == 106
    assert E.loc["sfr_peak", "esnap"] == 107                      # max SFR on the chain
    assert (E["gx"] == E["esnap"] - 100).all() and not E["moved"].any()


def test_collisions_pushed_forward_then_back_from_the_end():
    F, R = _toy(dict(t_jet=5.0, t_sft=5.1, t_qt=5.2, t_anchor=9.0))
    E = G.gallery_epochs(F, R, stages=("jet_on", "sft", "qt", "anchor")).set_index("stage")
    assert E["esnap"].tolist() == [105, 106, 107, 109] and E.loc["qt", "moved"]
    F, R = _toy(dict(t_jet=8.9, t_sft=9.0, t_qt=9.0, t_anchor=9.0))
    E = G.gallery_epochs(F, R, stages=("jet_on", "sft", "qt", "anchor")).set_index("stage")
    assert sorted(E["esnap"]) == [106, 107, 108, 109]             # no two columns on one snapshot


def test_z0_row_from_descendants_and_skipped_index():
    F, R = _toy(dict(t_jet=2.0, t_sft=4.0, t_qt=6.0, t_anchor=9.0))
    R[0]["cat_idx"][4] = np.nan                                   # a blended, skipped snapshot
    E = G.gallery_epochs(F, R, stages=("sft", "anchor", "z0"), descendants={(109, 7): 3}, z0snap=151).set_index("stage")
    assert E.loc["sft", "gx"] == -1 and E.loc["z0", "esnap"] == 151 and E.loc["z0", "gx"] == 3


def test_pickers():
    E = pd.DataFrame(dict(snap=[1, 1, 2, 2], gal_id=[1, 2, 3, 4], stage="anchor", esnap=[5, 5, 5, 6], gx=[9, 9, 8, 7]))
    kept, drop = G.distinct_rows([(1, 1), (1, 2), (2, 3)], E)
    assert kept == [(1, 1), (2, 3)] and drop == [(1, 2)]
    A = pd.DataFrame(dict(snap=[1, 1], gal_id=[1, 2], lms=[10.0, 10.0], age=[2.0, 2.0], z=[0.5, 0.5]))
    B = pd.DataFrame(dict(snap=[2, 2], gal_id=[3, 4], lms=[10.1, 11.0], age=[2.0, 2.0], z=[0.5, 0.5]))
    P = G.pick_pairs(A, B, E, n=2)
    assert (P.iloc[0]["b_gal"], P.iloc[0]["inside"]) == (3, True)
    assert len(P) == 1                     # A's second galaxy shares the cutout (5, 9): the same object, refused
    W, tolls = G.windows(A.assign(lms=[10.0, np.nan]), lms=(9.5, None), verbose=False)
    assert len(W) == 1 and tolls == [("lms", 1)]
