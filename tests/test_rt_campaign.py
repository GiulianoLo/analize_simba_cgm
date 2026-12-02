"""R1: the RT campaign view on a synthetic tree (no powderday, no caesar)."""
import os

import h5py
import numpy as np
import pytest

from simbanator.rt import MASTERS_DIR
from simbanator.rt import campaign as rc
from simbanator.rt.outputs import tree_rtout_path


def _sed(path, complete=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        if complete:
            f.create_group("Peeled/group_00001/seds")


def _arms(old_root):
    return {
        "dust_on": rc.arm("dust_on", reuse=[lambda k: ("old_off", old_root) if k[1] < 3 else None]),
        "dust_off": rc.arm("dust_off"),
        "nenkova_i90": rc.arm("nenkova_i90", who="agn", reuse=[("old_nenkova", old_root)]),
        "agn_hopkins": rc.arm("agn_hopkins", tag="old_hop", who="agn", stage=False, root=old_root),
    }


KEYS = [(91, 1), (91, 2), (91, 5), (96, 4)]
AGN = [(91, 2), (96, 4)]


def test_plan_statuses(tmp_path):
    sed, old = str(tmp_path / "sed"), str(tmp_path / "old")
    _sed(tree_rtout_path(old, "old_off", 91, 1))                 # reused
    _sed(tree_rtout_path(old, "old_off", 91, 2), complete=False)  # crashed: not reused
    _sed(tree_rtout_path(sed, "dust_off", 96, 4))                # own tree done
    _sed(tree_rtout_path(old, "old_nenkova", 96, 4))
    _sed(tree_rtout_path(old, "old_hop", 91, 2))                 # existing arm: done / pending
    P = rc.plan_runs(_arms(old), KEYS, sed, subsets={"agn": AGN})
    st = {(r["ARM"], r["SNAPSHOT"], r["GROUPID_SNAPSHOT"]): r["STATUS"] for r in P.rows}
    assert st[("dust_on", 91, 1)] == "reused" and st[("dust_on", 91, 2)] == "to_run"
    assert st[("dust_off", 96, 4)] == "done" and st[("dust_off", 91, 1)] == "to_run"
    assert ("nenkova_i90", 91, 1) not in st and st[("nenkova_i90", 96, 4)] == "reused"
    assert st[("agn_hopkins", 91, 2)] == "done" and st[("agn_hopkins", 96, 4)] == "pending"
    assert P.run["dust_on"] == [(91, 2), (91, 5), (96, 4)] and P.run["agn_hopkins"] == []
    assert P.cost() == pytest.approx(3 * 1.0 + 3 * 0.2 + 1 * 2.0)
    assert len(P.table("reused")) == 2 and len(P.table()) == len(P.rows) == 4 + 4 + 2 + 2
    with pytest.raises(KeyError):
        rc.plan_runs(_arms(old), KEYS, sed)                      # 'agn' subset missing


class _StubMakeSED:
    def __init__(self, sim, nnodes, model_run_name, hydro_dir_base, selection_file, output_dir, run_tag):
        self.base = os.path.join(output_dir, run_tag, "powderday_sed_out")

    def selection_gals(self, snaps, galaxyID):
        self.sel = list(zip(snaps.tolist(), galaxyID.tolist()))

    def create_master(self, where, subset, radius=None, partition=None, prefix=None, paramf=None, snaps_to_run=None):
        for s in sorted({k[0] for k in self.sel}):
            d = os.path.join(self.base, f"snap_{s:03d}")
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, "parameters_master.py"), "w").write(open(os.path.join(MASTERS_DIR, paramf)).read())
            np.savetxt(os.path.join(d, "ids.txt"), [g for t, g in self.sel if t == s], fmt="%i")
            open(os.path.join(d, f"master.snap{s}.job"), "w").write("#!/bin/bash\n")


def test_stage_verify_submit(tmp_path):
    sed, old = str(tmp_path / "sed"), str(tmp_path / "old")
    P = rc.plan_runs(_arms(old), KEYS, sed, subsets={"agn": AGN})
    with pytest.raises(RuntimeError):
        rc.stage_arms(None, P, None, sed_out=sed, hydro_dir_base="", prefix="m", partition="x", makesed=_StubMakeSED)
    pf = rc.Preflight()
    staged = rc.stage_arms(None, P, pf, sed_out=sed, hydro_dir_base="", prefix="m", partition="x",
                           makesed=_StubMakeSED)
    assert set(staged) == {"dust_on", "dust_off", "nenkova_i90"}
    ok, rows = rc.verify_staged(P, sed, verbose=False)
    assert ok and all(r["ok"] for r in rows)
    cmds = rc.submit_commands(P, sed)
    assert cmds[0].endswith("sbatch master.snap91.job") and "dust_off" in cmds[0]   # cheapest arm first
    assert any("submit_all_snaps.sh" in c and "old_hop" in c for c in cmds)       # the pending existing tree
    # a wrong master in a staged dir is caught
    pm = os.path.join(sed, "dust_off", "powderday_sed_out", "snap_091", "parameters_master.py")
    open(pm, "w").write(open(os.path.join(MASTERS_DIR, "parameters_master.py")).read())
    ok, rows = rc.verify_staged(P, sed, verbose=False)
    assert not ok and [r["bad"] for r in rows if not r["ok"]] == [["dust_grid_type"]]


def test_preflight_masters_and_homogeneity(tmp_path):
    arms = {a: rc.arm(a) for a in ("dust_on", "dust_off", "agn_hopkins", "nenkova_i90", "nenkova_i60", "nenkova_i30")}
    pf = rc.Preflight()
    rc.check_masters(arms, MASTERS_DIR, pf)
    rc.check_arm_homogeneity(pf.masters, pf)
    assert pf.ok, pf.fails
    # the multiscale_figure section-4 mistake: dust_off run with the dust-on master
    bad = {"dust_off": rc.arm("dust_off", paramf="parameters_master.py")}
    pf = rc.Preflight()
    rc.check_masters(bad, MASTERS_DIR, pf)
    assert not pf.ok and "dust_grid_type" in pf.fails[0]
    # AGN-on vs AGN-off: only BH keys may differ
    pf = rc.Preflight()
    rc.check_masters({"dust_on": arms["dust_on"], "agn_hopkins": arms["agn_hopkins"]}, MASTERS_DIR, pf)
    rc.check_arm_homogeneity(pf.masters, pf, allowed=rc.BH_KEYS)
    assert pf.ok, pf.fails


def test_bh_field_check_and_front_end(tmp_path):
    good = "".join(f'add_field(("bh","{n}"))\n' for n in rc.BH_FIELDS)
    assert rc.check_bh_fields(good)[0]
    assert not rc.check_bh_fields(good + "add_field((\"bh','sed\"))")[0]
    s = tmp_path / "setup.sh"
    s.write_text('export PD_FRONT_END=\\"/opt/pd/pd_front_end.py\\"\n')
    assert rc.powderday_front_end(str(s)) == ("/opt/pd/pd_front_end.py", "/opt/pd")
    assert rc.powderday_front_end(str(tmp_path / "none.sh")) == (None, None)
    real = os.path.join(MASTERS_DIR, "cosmology_setup_all_cluster.cis.sh")
    assert rc.powderday_front_end(real)[0] is not None


class _FakeSim:
    def __init__(self, root, has_snapshot):
        self.root, self.has_snapshot = root, has_snapshot

    def get_caesar_file(self, s):
        p = self.root / f"cat_{s:03d}.hdf5"
        p.touch()
        return str(p)

    def get_snapshot_file(self, s):
        return str(self.root / ("snap.hdf5" if self.has_snapshot else "missing.hdf5"))


@pytest.mark.parametrize("has_snapshot", [True, False])
def test_cutouts_without_bh_fail_only_without_the_snapshot(tmp_path, has_snapshot):
    """Old cutouts without PartType5 are re-extracted from the snapshot (warn); without it they are a FAIL."""
    (tmp_path / "snap.hdf5").touch()
    cdir = tmp_path / "cuts" / "snap_091"
    cdir.mkdir(parents=True)
    with h5py.File(cdir / "m100n1024_snap091_gal000001.h5", "w") as f:
        f.create_group("PartType0")
    pf = rc.Preflight()
    rc.check_snapshots(_FakeSim(tmp_path, has_snapshot), [91], pf, hydro_dir_base=str(tmp_path / "cuts"),
                       prefix="m100n1024", need_bh=True)
    assert (len(pf.fails) == 0) == has_snapshot
    assert (len(pf.warns) == 1) == has_snapshot


def test_keys_roundtrip_and_galaxies_set(tmp_path):
    """The rt_keys product (a visuals notebook writes it) and CAMPAIGN = galaxies: own tree first, then the m25
    campaign's tree of the same tag."""
    p = str(tmp_path / "tables" / "rt_keys_x.csv")
    assert rc.write_keys(p, [(105, 3), (105, 3), (134, 9)], note="a set\nof two", label=["a", "b", "c"]) == 2
    keys, df = rc.read_keys(p)
    assert keys == [(105, 3), (134, 9)] and list(df["label"]) == ["a", "c"]
    own, camp = str(tmp_path / "sed_x"), str(tmp_path / "sed_quenched_regions")
    _sed(tree_rtout_path(camp, "dusty_simdust", 105, 3))          # in the m25 campaign: reused
    _sed(tree_rtout_path(own, "nodust_1e-12", 134, 9))            # the set's own run: done
    arms = {"dust_on": rc.arm("dust_on", tag="dusty_simdust", reuse=[("dusty_simdust", camp)]),
            "dust_off": rc.arm("dust_off", tag="nodust_1e-12", reuse=[("nodust_1e-12", camp)])}
    P = rc.plan_runs(arms, keys, own)
    st = {(r["ARM"], r["SNAPSHOT"]): r["STATUS"] for r in P.rows}
    assert st == {("dust_on", 105): "reused", ("dust_on", 134): "to_run", ("dust_off", 105): "to_run",
                  ("dust_off", 134): "done"}
    assert arms["dust_off"]["paramf"] == "parameters_master-nodust.py"   # multiscale section 4's bug cannot recur
