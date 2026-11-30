"""View V1: the branch pass (histories.branches) and the anchor sample, on a toy history file."""
import h5py
import numpy as np
import pandas as pd
import pytest

from simbanator.histories import branches as BR
from simbanator.histories.events import events_table
from simbanator.histories.properties import read_history_columns
from simbanator.selection import anchor_sample

NT = 40


@pytest.fixture
def hist(tmp_path):
    """One anchor (snap 134), two branches: a disc that quenches at ~6 Gyr, and a short-lived one."""
    t = np.linspace(1.0, 10.0, NT)                        # Gyr, ascending; written newest first like the job
    ms = np.vstack([1e10 * (1 + t / 10), 1e10 * np.ones(NT)]).T
    sfr = np.vstack([np.where(t < 6, 5.0, 1e-3), np.full(NT, 2.0)]).T
    ms[:30, 1] = np.nan                                   # branch 1 exists only over the last 10 snapshots
    sfr[:30, 1] = np.nan
    r_gas = np.vstack([np.where(t < 6, 5.0, 2.0), np.full(NT, 3.0)]).T
    H = dict(mstar=ms, sfr=sfr, mgas=0.1 * ms, mbh=np.full((NT, 2), 1e8), fedd=np.full((NT, 2), 0.01),
             mdust=1e-4 * ms, mh2=0.01 * ms, zgas=np.full((NT, 2), 0.02), age=np.vstack([t, t]).T,
             kappa_gas=np.full((NT, 2), 0.6), r_gas=r_gas, r_star=np.full((NT, 2), 2.0), ngas=np.full((NT, 2), 400.0))
    p = tmp_path / "hist.hdf5"
    with h5py.File(p, "w") as f:
        g = f.create_group("snap134")
        g["t_yr"] = t[::-1] * 1e9; g["z"] = np.linspace(0, 5, NT); g["snaps"] = np.arange(134, 134 - NT, -1)
        g["gal_ids"] = np.array([3, 7])
        for k, v in H.items():
            g[k] = v[::-1]
    return p, t


def test_derived_quantities_definitions(hist):
    p, t = hist
    with h5py.File(p, "r") as f:
        g = f["snap134"]; o = np.argsort(g["t_yr"][:])
        H = {k: g[k][:][o] for k in g if k not in ("t_yr", "z", "snaps", "gal_ids")}
    V, q, ex, _ = BR.derived_quantities(t, H)
    np.testing.assert_allclose(V["lfd"][ex], -4.0)
    np.testing.assert_allclose(V["lsig_h2"][-1, 0], np.log10(0.5 * 1.36 * H["mh2"][-1, 0] / (np.pi * 4.0)))
    np.testing.assert_allclose(V["comp"][-1, 0], -np.log10(2.0 / 2.0))
    np.testing.assert_allclose(V["kz"][0, 0], (0.6 - 1 / 3) / (0.385 / 20.0), rtol=1e-3)
    assert q[-1, 0] and not q[0, 0] and not ex[:30, 1].any()
    assert set(V) == set(BR.BRANCH_QUANTITIES)


def test_branch_pass_window_and_tracks(hist):
    p, t = hist
    ev = events_table(p, box="toy")
    assert ev["gal_id"].tolist() == [3, 7]
    sample = pd.DataFrame(dict(box=["toy", "toy"], snap=[134, 134], gal_id=[3, 99], z=[0.0, 0.0]))
    F, R = BR.branch_pass("toy", sample=sample, hist_file=p, events=ev, verbose=False)
    assert len(F) == 1 and F["gal_id"].iloc[0] == 3 and F["ridx"].tolist() == [0] and F["uniq"].all()
    r = F.iloc[0]
    assert 5.5 < r["t_sft"] < 6.5 and np.isfinite(r["lr_gas_sft"]) and r["lfd_anc"] == pytest.approx(-4.0)
    np.testing.assert_array_equal(R[0]["t"], t)
    W = BR.window_stats(F, R, win=("jet", "sft"), off=(0.0, 0.0))
    w = W.iloc[0]
    assert w["comp_c"] >= 0 and w["lr_gas_pk"] == pytest.approx(np.log10(5.0))
    assert w["t_feed"] == pytest.approx(r["t_sft"] - r["t_jet"]) and w["n_win"] >= 1
    T = BR.tracks(F, R, "lfd", clock="sft")
    assert T.shape == (1, len(BR.clock_grid())) and np.nanmax(np.abs(T + 4.0)) < 1e-12


def test_read_history_columns_physical_radii(tmp_path):
    p = tmp_path / "cat.hdf5"
    with h5py.File(p, "w") as f:
        f.create_group("simulation_attributes").attrs["redshift"] = 1.0
        f["galaxy_data/dicts/masses.stellar"] = np.array([1e10, 2e10])
        d = f.create_dataset("galaxy_data/dicts/radii.gas_half_mass", data=np.array([4.0, 8.0]))
        d.attrs["unit"] = b"kpccm"
    cols, z, miss = read_history_columns(p, {"mstar": "galaxy_data/dicts/masses.stellar",
                                             "r_gas": "galaxy_data/dicts/radii.gas_half_mass"})
    np.testing.assert_allclose(cols["r_gas"], [2.0, 4.0])
    np.testing.assert_allclose(cols["mstar"], [1e10, 2e10])


def test_anchor_sample_cuts_and_label():
    cat = pd.DataFrame(dict(mstar=[3e10, 3e10, 1.5e10, 3e10], sfr=[1e-3, 10.0, 1e-3, 1e-3], t_H_gyr=[10.0] * 4,
                            ngas=[100] * 4, nstar=[1000] * 4, mdust=[3e7, 3e10 * 1e-5, 1e5, 3e7], mh2=[1e8] * 4,
                            mgas=[1e9] * 4, mbh=[1e8] * 4, kappa_gas=[0.5] * 4, z=[0.0] * 4, age=[5.0, 5.0, 5.0, 1.0]))
    Q, tolls = anchor_sample(cat, mass_min=10.25, age_min=1.5)
    assert len(Q) == 1 and Q["pop"].tolist() == ["dusty"] and Q["lfd"].iloc[0] == pytest.approx(-3.0)
    assert dict(tolls) == {"log M* > 10.25": 1, "age >= 1.5 Gyr": 1}
