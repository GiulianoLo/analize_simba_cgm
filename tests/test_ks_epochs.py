"""histories.ks_epochs (ks_tracks Part 1 / 2b on anchor_histories) + particles.cutouts plan files."""
import h5py
import numpy as np
import pandas as pd
from astropy.table import Table

from simbanator.histories import stage_epochs, postsft_rows, quench_event
from simbanator.particles.cutouts import write_reduced_plan, read_reduced_plan


def _toy(path, a=110):
    t = np.linspace(13.0, 1.0, 60)                   # Gyr, anchor first
    nt, ng = len(t), 2
    ms = np.full((nt, ng), 3e10)
    ssfr = np.where(t[:, None] > 8.0, 1e-12, 3e-10) * np.ones((1, ng))   # quenched at ~8 Gyr
    sfr = ssfr * ms
    mh2 = np.where(t[:, None] > 9.0, 1e5, 1e9) * np.ones((1, ng))
    cidx = np.tile(np.arange(nt)[:, None] + 10, (1, ng)).astype(float)
    cidx[-5:, 1] = np.nan                            # the chain of galaxy 2 starts late
    with h5py.File(path, "w") as f:
        g = f.create_group(f"snap{a:03d}")
        g["t_yr"] = t * 1e9
        g["z"] = np.linspace(0.6, 6.0, nt)
        g["snaps"] = a - np.arange(nt)
        g["gal_ids"] = np.array([3, 7])
        for k, v in dict(mstar=ms, sfr=sfr, mgas=mh2 * 2, mh2=mh2, mdust=mh2 * 1e-2, cat_idx=cidx,
                         r_star=np.ones((nt, ng)), r_gas=np.ones((nt, ng)), ngas=np.full((nt, ng), 50.0),
                         nstar=np.full((nt, ng), 50.0)).items():
            g[k] = v
    ev = []
    for j, gid in enumerate((3, 7)):
        e = quench_event(t * 1e9, ms[:, j], sfr[:, j])
        ev.append(dict(snap=a, gal_id=gid, t_sft=e["t_sft"] / 1e9, t_qt=e["t_qt"] / 1e9, t_ign=5.0, t_jet=np.nan))
    sel = Table(dict(snap=[a, a, a], z_snap=[0.6] * 3, z_target=[0.7] * 3, gal_id=[3, 7, 99], pop=["Q", "Q", "SF"],
                     log_mstar=[10.5, 10.5, 10.4], t_qt=[ev[0]["t_qt"], ev[1]["t_qt"], np.nan],
                     agn_class=["weak", "strong", "star_forming"], xstr_quench=[0.1, 0.2, np.nan],
                     ssfr=[1e-12, 1e-12, 1e-10], mh2=[1e5, 1e5, 1e9], mdust=[1e3, 1e3, 1e7], ngas=[50, 50, 80],
                     nstar=[50, 50, 80]))
    return pd.DataFrame(ev), sel


def test_stage_epochs_on_the_chains(tmp_path):
    hf = tmp_path / "h.hdf5"
    ev, sel = _toy(hf)
    rows, chk = stage_epochs(hf, sel, events=ev)
    T = Table(rows=rows)
    assert chk["cp_nfin"] == 0 and chk["cp_dmax_gyr"] < 1e-9 and chk["n_q"] == 2
    anc = T[(T["stage"] == "anchor") & (T["pop"] == "Q")]
    assert list(anc["gx"]) == [10, 10] and set(anc["anchor_z"]) == {0.7}
    ign = T[T["stage"] == "agn_ign"]
    assert len(ign) == 2 and np.allclose(ign["t_stage_gyr"], 5.0, atol=0.15)
    assert not (T["stage"] == "jet_on").any()                  # t_jet NaN -> undefined
    sf = T[T["pop"] == "SF"]
    assert len(sf) == 1 and sf["gx"][0] == 99 and sf["z"][0] == 0.6
    end = T[(T["stage"] == "end") & (T["pop"] == "Q")]
    assert not end["end_is_anchor"].any() and (end["t_stage_gyr"] <= 9.0 + 0.25).all()


def test_postsft_rows_and_plan(tmp_path):
    hf = tmp_path / "h.hdf5"
    ev, sel = _toy(hf)
    rows = postsft_rows(hf, sel, ev, pre_gyr=0.5)
    assert rows and all(r["dt_sft_gyr"] >= -0.5 - 1e-9 for r in rows) and all(r["gx"] >= 10 for r in rows)
    pairs = sorted({(r["snap"], r["gx"]) for r in rows})
    p = tmp_path / "plans" / "plan.hdf5"
    write_reduced_plan(p, "cis25", pairs, "toy", provenance=dict(stage=["x"] * len(pairs), gx=[g for _, g in pairs]),
                       rmax_kpc=100.0)
    assert read_reduced_plan(p) == pairs and not (tmp_path / "plans" / "plan.hdf5.part").exists()
    with h5py.File(p, "r") as f:
        assert f.attrs["sim_name"] == "cis25" and f.attrs["rmax_kpc"] == 100.0 and "stage" in f["map"]
