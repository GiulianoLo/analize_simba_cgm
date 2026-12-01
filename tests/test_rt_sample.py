"""selection.rt_sample: the m25 RT selection on anchor_histories + critical_points (toy products)."""
import h5py
import numpy as np
import pandas as pd
from astropy.table import Table

from simbanator.selection.rt_sample import rt_sample, coupling_classes, window_mean, RT_COLUMNS


def _toy(tmp_path):
    nt, ng = 6, 4
    t = np.linspace(8e9, 3e9, nt)                     # row 0 = the anchor (latest)
    z = np.linspace(0.5, 2.0, nt)
    H = dict(mstar=np.full((nt, ng), 3e10), sfr=np.full((nt, ng), 1e-3), mgas=np.full((nt, ng), 1e9),
             mdust=np.full((nt, ng), 1e6), mh2=np.full((nt, ng), 1e8), ngas=np.full((nt, ng), 50.0),
             nstar=np.full((nt, ng), 500.0), mbh=np.full((nt, ng), 1e8), fedd=np.full((nt, ng), 1e-3),
             t_yr=t, z=z)
    H["sfr"][0, 3] = 10.0                              # galaxy 3: star forming at the anchor -> not selected
    H["fedd"][:, 1] = 0.5                              # galaxy 1: radiative -> w_jet = 0
    f = tmp_path / "ah.hdf5"
    with h5py.File(f, "w") as h:
        g = h.create_group("snap100")
        for k, v in H.items():
            g[k] = v
        g["snaps"] = np.arange(100, 100 - nt, -1)
        g["gal_ids"] = np.array([0, 1, 2, 3])
    ev = pd.DataFrame(dict(box="cis25", snap=100, gal_id=[0, 1, 2], t_sft=[5.0, 5.0, np.nan], t_qt=[6.0, 6.0, np.nan]))
    cat = Table(dict(box=["cis25"] * 5, snap=[100] * 5, gal_id=[0, 1, 2, 3, 4],
                     mstar=[3e10, 3e10, 3e10, 2.9e10, 1e11], sfr=[1e-3, 1e-3, 1e-3, 10.0, 50.0],
                     ngas=[50] * 5, nstar=[500] * 5, mdust=[1e6] * 5, mh2=[1e8] * 5))
    return f, ev, cat


def test_rt_sample_rows(tmp_path):
    f, ev, cat = _toy(tmp_path)
    rows, stats = rt_sample(f, ev, {0.5: 100}, cat=cat, xcoup=dict(gate=0.2), thresholds=(0.1, 0.5))
    T = pd.DataFrame(rows)
    assert list(T.columns) == RT_COLUMNS
    q, sf = T[T["pop"] == "Q"], T[T["pop"] == "SF"]
    assert list(q["gal_id"]) == [0, 1, 2]
    assert q.set_index("gal_id").loc[2, "agn_class"] == "no_event"
    assert q.set_index("gal_id").loc[0, "agn_class_pt"] == "strong"    # w_jet = 1, f_gas = 0.03 < gate
    assert q.set_index("gal_id").loc[1, "agn_class_pt"] == "weak"      # f_Edd = 0.5 -> w_jet = 0
    assert np.isclose(q.set_index("gal_id").loc[0, "tau_q"], 1e9)
    # one control per quenched galaxy, nearest in mass first, never a quenched one
    assert sorted(sf["gal_id"]) == [3, 4] and len(sf) == 2
    assert stats[0]["selected"] == 3 and stats[0]["with_event"] == 2


def test_window_mean_falls_back_to_nearest():
    t = np.array([1.0, 2.0, 3.0]) * 1e9
    assert window_mean(t, [1.0, 2.0, 3.0], 1.9e9, 3.1e9) == 2.5
    assert window_mean(t, [1.0, 2.0, 3.0], 2.4e9, 2.5e9) == 2.0       # empty window -> nearest t0
    assert np.isnan(window_mean(t, [1.0, 2.0, 3.0], np.nan, 3e9))


def test_coupling_classes_saturated_clump():
    x = np.array([1.0, 1.0, 0.1, 0.2, 0.3, np.nan])
    lab = coupling_classes(x, x, np.array([1, 1, 1, 1, 1, 1], bool))
    assert list(lab["qw"][:2]) == ["strong", "strong"] and lab["qw"][2] == "weak" and lab["qw"][5] == "no_AGN"
