"""histories.events.critical_points / dedup_branches / events_table (G3) and build_critical_points_job, on a toy block.

Three branches on 31 snapshots, t = 1..10 Gyr (written newest-first, as the histories files are):

    gal 10  M* 10^10.5, sSFR 1e-9.3 until 6 Gyr then falling 1 dex per 0.5 Gyr; M_BH crosses 10^7.5 at 4 Gyr,
            f_Edd 0.5 -> 0.1 at 5 Gyr (jet) -> 0.01 at 6.5 Gyr (full-speed jet); f_gas 0.5 -> 0.1 at 6 Gyr (gate)
            => t_ign 1, t_big 4, t_jet 5, t_gate 6, t_x1 6.5, SFT/QT around 6
    gal 11  exists on 2 snapshots only -> dropped (nmin = 3)
    gal 12  log M* falls 1 dex in one step at 7 Gyr -> broken; no BH -> no AGN event
"""
import json
import subprocess
import pathlib
import sys

import h5py
import numpy as np
import pandas as pd

from simbanator.histories.events import EVENTS, critical_points, dedup_branches, events_table

T = np.linspace(1.0, 10.0, 31)
N = len(T)


def _block():
    H = {k: np.full((N, 3), np.nan) for k in ("mstar", "sfr", "mgas", "mbh", "fedd")}
    H["mstar"][:, 0] = 10 ** 10.5
    lss = np.where(T < 6.0, -9.3, -9.3 - 2.0 * (T - 6.0))
    H["sfr"][:, 0] = 10 ** (10.5 + np.maximum(lss, -14))
    H["mgas"][:, 0] = np.where(T < 6.0, 0.5, 0.1) * 10 ** 10.5
    H["mbh"][:, 0] = np.where(T < 4.0, 10 ** 7.0, 10 ** 8.0)
    H["fedd"][:, 0] = np.where(T < 5.0, 0.5, np.where(T < 6.5, 0.1, 0.01))
    H["mstar"][-2:, 1] = 1e10; H["sfr"][-2:, 1] = 1.0; H["mgas"][-2:, 1] = 1e9
    H["mstar"][:, 2] = np.where(T < 7.0, 10 ** 11.0, 10 ** 10.0); H["sfr"][:, 2] = 1.0; H["mgas"][:, 2] = 1e9
    return H


def _newest_first(H):
    return T[::-1] * 1e9, {k: v[::-1] for k, v in H.items()}


def test_events_on_the_toy_block():
    t_yr, H = _newest_first(_block())
    F = critical_points(t_yr, H, [10, 11, 12])
    assert list(F["gal_id"]) == [10, 12]                      # 11 has two snapshots
    r = F.set_index("gal_id").loc[10]
    assert np.isclose(r.t_first, 1.0) and np.isclose(r.t_anchor, 10.0)
    assert np.isclose(r.t_ign, 1.0) and np.isclose(r.t_acc, 1.0)
    assert np.isclose(r.t_big, T[T >= 4.0][0]) and np.isclose(r.t_jet, T[T >= 5.0][0])
    assert np.isclose(r.t_gate, T[T >= 6.0][0]) and np.isclose(r.t_x1, T[T >= 6.5][0])
    assert 5.0 < r.t_sft <= r.t_qt < 8.0 and np.isclose(r.tau_q, r.t_qt - r.t_sft)
    assert not r.broken
    b = F.set_index("gal_id").loc[12]
    assert b.broken and np.isclose(b.lms_jump, -1.0) and np.isclose(b.t_jump, T[T >= 7.0][0])
    assert all(np.isnan(b[EVENTS[k][0]]) for k in ("jet", "x1", "big", "ign", "acc"))


def test_gate_is_a_knob():
    t_yr, H = _newest_first(_block())
    F = critical_points(t_yr, H, [10, 11, 12], gate=0.6)      # f_gas 0.5 is already below 0.6
    r = F.set_index("gal_id").loc[10]
    assert np.isclose(r.t_gate, 1.0) and np.isclose(r.t_x1, T[T >= 6.5][0])


def test_dedup_keeps_the_latest_anchor():
    t_yr, H = _newest_first(_block())
    a = critical_points(t_yr, H, [10, 11, 12]).assign(box="toy", snap=100)
    b = critical_points(t_yr[1:], {k: v[1:] for k, v in H.items()}, [10, 11, 12]).assign(box="toy", snap=99)
    d = dedup_branches(pd.concat([a, b], ignore_index=True))
    assert d.groupby("gal_id")["uniq"].sum().tolist() == [1, 1]
    assert (d.loc[d.uniq, "snap"] == 100).all()


def test_table_and_job(tmp_path):
    t_yr, H = _newest_first(_block())
    hf = tmp_path / "hist.hdf5"
    with h5py.File(hf, "w") as f:
        g = f.create_group("snap100")
        g["t_yr"] = t_yr; g["gal_ids"] = np.array([10, 11, 12])
        for k, v in H.items():
            g[k] = v
    E = events_table(hf, box="toy")
    assert list(E.columns[:3]) == ["box", "snap", "gal_id"] and len(E) == 2
    out = tmp_path / "cp.csv"
    subprocess.run([sys.executable, str(pathlib.Path(__file__).parents[1] / "projects/pipeline/jobs/build_critical_points_job.py"), "toy", "--hist", str(hf), "--out", str(out),
                    "--gate", "0.6"], check=True, capture_output=True)
    J = pd.read_csv(out)
    assert np.allclose(J["t_jet"], E["t_jet"], equal_nan=True)
    stamp = json.load(open(str(out) + ".prov.json"))
    assert stamp["product"] == "critical_points" and stamp["gate"] == 0.6 and stamp["keep_zero"] is False
    assert stamp["smooth_window"] == 1
